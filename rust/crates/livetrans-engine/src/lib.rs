//! Process boundary between LiveTrans' Rust application and native inference.
//!
//! The first production slice deliberately wraps only the existing whisper.cpp
//! bridge ABI 2.  The bridge library is never unloaded in-process: one worker
//! owns one model, and replacing a model replaces the worker process.

use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use serde::{Deserialize, Serialize};

pub const BRIDGE_ABI: i32 = 2;
pub const DEFAULT_THREADS: u32 = 4;
pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(180);
const MAX_PCM_SAMPLES: usize = 16_000 * 60;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Backend {
    Cpu,
    Vulkan,
}

impl std::fmt::Display for Backend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Cpu => "cpu",
            Self::Vulkan => "vulkan",
        })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Segment {
    pub text: String,
    pub start_ms: f64,
    pub end_ms: f64,
    pub no_speech_probability: Option<f64>,
    pub avg_log_probability: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct LoadedInfo {
    pub backend: Backend,
    pub device: Option<String>,
    pub load_ms: u64,
    pub abi_version: i32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DecodedInfo {
    pub decode_ms: u64,
    pub segments: Vec<Segment>,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
enum WorkerRequest {
    Load {
        library: String,
        model: String,
        backend: Backend,
    },
    Decode {
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        pcm: Vec<f32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        binary_samples: Option<usize>,
        #[serde(default = "default_threads")]
        threads: u32,
        #[serde(default)]
        prompt: Option<String>,
        #[serde(default)]
        beam_size: Option<u32>,
        #[serde(default)]
        length_penalty: Option<f32>,
        #[serde(default)]
        log_prob_threshold: Option<f32>,
        #[serde(default)]
        no_speech_threshold: Option<f32>,
    },
    Shutdown,
}

fn default_threads() -> u32 {
    DEFAULT_THREADS
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum WorkerResponse {
    Loaded {
        #[serde(default)]
        binary_pcm: bool,
        backend: Backend,
        device: Option<String>,
        load_ms: u64,
        abi_version: i32,
    },
    Decoded {
        decode_ms: u64,
        segments: Vec<Segment>,
    },
    Error {
        code: String,
        message: String,
    },
    Bye,
}

#[derive(Debug)]
pub enum EngineError {
    Io(io::Error),
    Protocol(String),
    Worker {
        code: String,
        message: String,
    },
    Timeout {
        operation: &'static str,
        timeout: Duration,
    },
    Disconnected {
        operation: &'static str,
    },
}

impl std::fmt::Display for EngineError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(error) => write!(f, "worker I/O error: {error}"),
            Self::Protocol(message) => write!(f, "worker protocol error: {message}"),
            Self::Worker { code, message } => {
                write!(f, "worker rejected request ({code}): {message}")
            }
            Self::Timeout { operation, timeout } => {
                write!(
                    f,
                    "worker {operation} timed out after {} ms; worker was terminated",
                    timeout.as_millis()
                )
            }
            Self::Disconnected { operation } => {
                write!(f, "worker exited before answering {operation}")
            }
        }
    }
}

impl std::error::Error for EngineError {}

impl From<io::Error> for EngineError {
    fn from(value: io::Error) -> Self {
        Self::Io(value)
    }
}

/// Parent-side handle for an isolated whisper.cpp worker process.
///
/// All operations are synchronous because one worker owns one model and is
/// consumed by one supervisor lane.  A timed-out operation terminates the
/// worker; callers must spawn a new supervisor to recover.
pub struct WhisperSupervisor {
    worker_exe: PathBuf,
    child: Child,
    stdin: Option<ChildStdin>,
    responses: Receiver<io::Result<String>>,
    reader: Option<JoinHandle<()>>,
    timeout: Duration,
    loaded: Option<LoadedInfo>,
    binary_pcm: bool,
}

impl WhisperSupervisor {
    pub fn spawn(worker_exe: impl AsRef<Path>, timeout: Duration) -> Result<Self, EngineError> {
        Self::spawn_with_stderr(worker_exe, timeout, Stdio::inherit())
    }

    pub fn spawn_with_stderr(
        worker_exe: impl AsRef<Path>,
        timeout: Duration,
        stderr: Stdio,
    ) -> Result<Self, EngineError> {
        let worker_exe = worker_exe.as_ref().to_path_buf();
        let mut worker = Command::new(&worker_exe);
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            worker.creation_flags(0x08000000); // CREATE_NO_WINDOW for the desktop supervisor
        }
        let mut child = worker
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(stderr)
            .spawn()?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| EngineError::Protocol("worker stdin unavailable".into()))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| EngineError::Protocol("worker stdout unavailable".into()))?;
        let (tx, responses) = mpsc::channel();
        let reader = thread::Builder::new()
            .name("livetrans-worker-stdout".into())
            .spawn(move || read_worker_lines(stdout, tx))
            .map_err(EngineError::Io)?;
        Ok(Self {
            worker_exe,
            child,
            stdin: Some(stdin),
            responses,
            reader: Some(reader),
            timeout,
            loaded: None,
            binary_pcm: false,
        })
    }

    pub fn load(
        &mut self,
        library: impl AsRef<Path>,
        model: impl AsRef<Path>,
        backend: Backend,
    ) -> Result<LoadedInfo, EngineError> {
        if self.loaded.is_some() {
            return Err(EngineError::Protocol(
                "this worker already owns a model".into(),
            ));
        }
        let library = path_text(library.as_ref())?;
        let model = path_text(model.as_ref())?;
        self.send(&WorkerRequest::Load {
            library,
            model,
            backend,
        })?;
        match self.receive("load")? {
            WorkerResponse::Loaded {
                binary_pcm,
                backend,
                device,
                load_ms,
                abi_version,
            } => {
                if abi_version != BRIDGE_ABI {
                    return Err(EngineError::Protocol(format!(
                        "unexpected bridge ABI {abi_version}"
                    )));
                }
                let info = LoadedInfo {
                    backend,
                    device,
                    load_ms,
                    abi_version,
                };
                self.binary_pcm = binary_pcm;
                self.loaded = Some(info.clone());
                Ok(info)
            }
            other => Err(EngineError::Protocol(format!(
                "unexpected load response: {other:?}"
            ))),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn decode(
        &mut self,
        pcm: &[f32],
        threads: u32,
        prompt: Option<&str>,
        beam_size: Option<u32>,
        length_penalty: Option<f32>,
        log_prob_threshold: Option<f32>,
        no_speech_threshold: Option<f32>,
    ) -> Result<DecodedInfo, EngineError> {
        if self.loaded.is_none() {
            return Err(EngineError::Protocol("decode requested before load".into()));
        }
        if pcm.is_empty() || pcm.len() > MAX_PCM_SAMPLES || !pcm.iter().all(|v| v.is_finite()) {
            return Err(EngineError::Protocol("invalid PCM input".into()));
        }
        // The two ends of this local pipe share the same CPU byte order.
        // Keep JSON-only requests for workers predating binary PCM.
        self.send(&WorkerRequest::Decode {
            pcm: if self.binary_pcm {
                Vec::new()
            } else {
                pcm.to_vec()
            },
            binary_samples: self.binary_pcm.then_some(pcm.len()),
            threads,
            prompt: prompt.map(str::to_owned),
            beam_size,
            length_penalty,
            log_prob_threshold,
            no_speech_threshold,
        })?;
        if self.binary_pcm {
            self.stdin
                .as_mut()
                .ok_or_else(|| EngineError::Protocol("worker stdin is closed".into()))?
                .write_all(bytemuck::cast_slice(pcm))?;
        }
        match self.receive("decode")? {
            WorkerResponse::Decoded {
                decode_ms,
                segments,
            } => Ok(DecodedInfo {
                decode_ms,
                segments,
            }),
            other => Err(EngineError::Protocol(format!(
                "unexpected decode response: {other:?}"
            ))),
        }
    }

    pub fn loaded(&self) -> Option<&LoadedInfo> {
        self.loaded.as_ref()
    }

    pub fn is_running(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(None))
    }

    /// Terminate an in-flight operation.  The supervisor cannot be reused.
    pub fn terminate(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        self.stdin.take();
        if let Some(reader) = self.reader.take() {
            let _ = reader.join();
        }
    }

    pub fn shutdown(mut self) -> Result<(), EngineError> {
        if self.is_running() {
            let sent = self.send(&WorkerRequest::Shutdown);
            if sent.is_ok() {
                let timeout = self.timeout;
                if let Ok(Ok(line)) = self.responses.recv_timeout(timeout) {
                    let parsed = serde_json::from_str::<WorkerResponse>(&line)
                        .map_err(|error| EngineError::Protocol(error.to_string()));
                    if !matches!(parsed, Ok(WorkerResponse::Bye)) {
                        self.terminate();
                        return parsed.map(|_| ());
                    }
                } else {
                    self.terminate();
                }
            }
        }
        self.stdin.take();
        let _ = self.child.wait();
        if let Some(reader) = self.reader.take() {
            let _ = reader.join();
        }
        Ok(())
    }

    pub fn worker_executable(&self) -> &Path {
        &self.worker_exe
    }

    fn send(&mut self, request: &WorkerRequest) -> Result<(), EngineError> {
        let stdin = self
            .stdin
            .as_mut()
            .ok_or_else(|| EngineError::Protocol("worker stdin is closed".into()))?;
        let mut line = serde_json::to_string(request)
            .map_err(|error| EngineError::Protocol(error.to_string()))?;
        line.push('\n');
        stdin.write_all(line.as_bytes()).map_err(EngineError::Io)?;
        stdin.flush().map_err(EngineError::Io)
    }

    fn receive(&mut self, operation: &'static str) -> Result<WorkerResponse, EngineError> {
        let line = match self.responses.recv_timeout(self.timeout) {
            Ok(Ok(line)) => line,
            Ok(Err(error)) => return Err(EngineError::Io(error)),
            Err(RecvTimeoutError::Timeout) => {
                self.terminate();
                return Err(EngineError::Timeout {
                    operation,
                    timeout: self.timeout,
                });
            }
            Err(RecvTimeoutError::Disconnected) => {
                return Err(EngineError::Disconnected { operation });
            }
        };
        let response: WorkerResponse = serde_json::from_str(&line).map_err(|error| {
            EngineError::Protocol(format!("invalid worker JSON: {error}; line={line:?}"))
        })?;
        match response {
            WorkerResponse::Error { code, message } => Err(EngineError::Worker { code, message }),
            other => Ok(other),
        }
    }
}

impl Drop for WhisperSupervisor {
    fn drop(&mut self) {
        if matches!(self.child.try_wait(), Ok(None)) {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
        self.stdin.take();
        if let Some(reader) = self.reader.take() {
            let _ = reader.join();
        }
    }
}

fn read_worker_lines(stdout: ChildStdout, tx: mpsc::Sender<io::Result<String>>) {
    let mut reader = BufReader::new(stdout);
    loop {
        let mut line = String::new();
        match reader.read_line(&mut line) {
            Ok(0) => break,
            Ok(_) => {
                if tx.send(Ok(line)).is_err() {
                    break;
                }
            }
            Err(error) => {
                let _ = tx.send(Err(error));
                break;
            }
        }
    }
}

fn path_text(path: &Path) -> Result<String, EngineError> {
    let canonical = std::fs::canonicalize(path).map_err(|error| {
        EngineError::Protocol(format!("cannot resolve {}: {error}", path.display()))
    })?;
    let text = canonical.to_string_lossy();
    Ok(text.strip_prefix(r"\\?\").unwrap_or(&text).to_owned())
}

// -------------------------------------------------------------------------
// Worker-side implementation.  Kept here so the wire types have one owner.
// -------------------------------------------------------------------------

fn read_pcm(input: &mut impl Read, buffer: &mut Vec<f32>, samples: usize) -> io::Result<()> {
    if !(1..=MAX_PCM_SAMPLES).contains(&samples) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid PCM length",
        ));
    }
    buffer.resize(samples, 0.0);
    input.read_exact(bytemuck::cast_slice_mut(buffer))
}

pub fn run_worker() -> anyhow::Result<()> {
    use anyhow::Context;

    let stdin = io::stdin();
    let mut stdout = io::stdout().lock();
    let mut state = None;
    let mut input = stdin.lock();
    let mut line = String::new();
    let mut samples = Vec::new();
    loop {
        line.clear();
        if input.read_line(&mut line).context("read worker stdin")? == 0 {
            break;
        }
        if line.trim().is_empty() {
            continue;
        }
        let response = match serde_json::from_str::<WorkerRequest>(&line) {
            Err(error) => WorkerResponse::Error {
                code: "invalid_request".into(),
                message: error.to_string(),
            },
            Ok(WorkerRequest::Shutdown) => {
                write_response(&mut stdout, &WorkerResponse::Bye)?;
                break;
            }
            Ok(WorkerRequest::Load {
                library,
                model,
                backend,
            }) => {
                if state.is_some() {
                    WorkerResponse::Error {
                        code: "already_loaded".into(),
                        message: "one worker process owns exactly one model".into(),
                    }
                } else {
                    match NativeModel::load(Path::new(&library), Path::new(&model), backend) {
                        Ok(model) => {
                            let info = WorkerResponse::Loaded {
                                binary_pcm: true,
                                backend: model.backend,
                                device: model.device.clone(),
                                load_ms: model.load_ms,
                                abi_version: BRIDGE_ABI,
                            };
                            state = Some(model);
                            info
                        }
                        Err(error) => {
                            let response = WorkerResponse::Error {
                                code: "load_failed".into(),
                                message: format!("{error:#}"),
                            };
                            write_response(&mut stdout, &response)?;
                            // A partially loaded native backend is never reused.
                            break;
                        }
                    }
                }
            }
            Ok(WorkerRequest::Decode {
                pcm,
                binary_samples,
                threads,
                prompt,
                beam_size,
                length_penalty,
                log_prob_threshold,
                no_speech_threshold,
            }) => {
                let audio = if let Some(n) = binary_samples {
                    read_pcm(&mut input, &mut samples, n).context("read PCM payload")?;
                    &samples
                } else {
                    &pcm
                };
                match state.as_mut() {
                    None => WorkerResponse::Error {
                        code: "not_loaded".into(),
                        message: "load a model before decoding".into(),
                    },
                    Some(model) => match model.decode(
                        audio,
                        threads,
                        prompt.as_deref(),
                        beam_size,
                        length_penalty,
                        log_prob_threshold,
                        no_speech_threshold,
                    ) {
                        Ok((decode_ms, segments)) => WorkerResponse::Decoded {
                            decode_ms,
                            segments,
                        },
                        Err(error) => WorkerResponse::Error {
                            code: "decode_failed".into(),
                            message: format!("{error:#}"),
                        },
                    },
                }
            }
        };
        if matches!(
            response,
            WorkerResponse::Loaded { .. }
                | WorkerResponse::Decoded { .. }
                | WorkerResponse::Error { .. }
        ) {
            write_response(&mut stdout, &response)?;
        }
    }
    Ok(())
}

fn write_response(
    stdout: &mut io::StdoutLock<'_>,
    response: &WorkerResponse,
) -> anyhow::Result<()> {
    serde_json::to_writer(&mut *stdout, response)?;
    stdout.write_all(b"\n")?;
    stdout.flush()?;
    Ok(())
}

use std::ffi::{CStr, CString, c_char, c_void};
use std::time::Instant;

struct NativeModel {
    // Deliberately never unload the bridge DLL.  Explicit native teardown has
    // crashed during backend unload; process exit is the ownership boundary.
    library: std::mem::ManuallyDrop<libloading::Library>,
    context: *mut c_void,
    backend: Backend,
    device: Option<String>,
    load_ms: u64,
}

impl NativeModel {
    fn load(library_path: &Path, model_path: &Path, backend: Backend) -> anyhow::Result<Self> {
        use anyhow::{Context, ensure};
        ensure!(
            model_path.is_file(),
            "model file does not exist: {}",
            model_path.display()
        );
        ensure!(
            library_path.is_file(),
            "bridge library does not exist: {}",
            library_path.display()
        );

        #[cfg(target_os = "windows")]
        if let Some(parent) = library_path.parent() {
            let old = std::env::var_os("PATH").unwrap_or_default();
            let mut paths = vec![parent.to_path_buf()];
            paths.extend(std::env::split_paths(&old));
            let joined = std::env::join_paths(paths).context("join DLL search path")?;
            // single-threaded worker, before any DLL is loaded.
            unsafe { std::env::set_var("PATH", joined) };
        }

        let library = unsafe { libloading::Library::new(library_path) }
            .with_context(|| format!("load native bridge {}", library_path.display()))?;
        let abi_fn = unsafe { library.get::<unsafe extern "C" fn() -> i32>(b"es_abi_version\0") }?;
        let abi = unsafe { abi_fn() };
        ensure!(
            abi == BRIDGE_ABI,
            "unsupported native bridge ABI {abi}; expected {BRIDGE_ABI}"
        );
        let model_text = model_path.to_string_lossy();
        let model_text = model_text.strip_prefix(r"\\?\").unwrap_or(&model_text);
        let model_c = CString::new(model_text).context("model path contains NUL")?;

        let started = Instant::now();
        let (context, device) = match backend {
            Backend::Cpu => {
                let open = unsafe {
                    library
                        .get::<unsafe extern "C" fn(*const c_char) -> *mut c_void>(b"es_open_cpu\0")
                }?;
                let context = unsafe { open(model_c.as_ptr()) };
                ensure!(
                    !context.is_null(),
                    "whisper.cpp CPU bridge failed to initialize model"
                );
                (context, None)
            }
            Backend::Vulkan => {
                let count =
                    unsafe { library.get::<unsafe extern "C" fn() -> i32>(b"es_device_count\0") }
                        .context("bridge has no Vulkan inventory")?;
                let count = unsafe { count() };
                ensure!(count > 0, "no Vulkan compute device reported by bridge");
                let inventory = unsafe {
                    library.get::<unsafe extern "C" fn() -> *const c_char>(b"es_vulkan_inventory\0")
                };
                let device = match inventory {
                    Ok(inventory) => {
                        let pointer = unsafe { inventory() };
                        if pointer.is_null() {
                            None
                        } else {
                            let raw = unsafe { CStr::from_ptr(pointer) }
                                .to_string_lossy()
                                .into_owned();
                            serde_json::from_str::<serde_json::Value>(&raw)
                                .ok()
                                .and_then(|value| {
                                    value
                                        .get("devices")?
                                        .as_array()?
                                        .first()?
                                        .get("name")?
                                        .as_str()
                                        .map(str::to_owned)
                                })
                        }
                    }
                    Err(_) => None,
                };
                let open = unsafe {
                    library.get::<unsafe extern "C" fn(*const c_char, i32) -> *mut c_void>(
                        b"es_open\0",
                    )
                }
                .context("bridge has no Vulkan open entry")?;
                let context = unsafe { open(model_c.as_ptr(), 0) };
                ensure!(
                    !context.is_null(),
                    "Vulkan GPU initialization failed; refusing to claim GPU success"
                );
                (
                    context,
                    device.or_else(|| Some("Vulkan compute device 0".into())),
                )
            }
        };
        let load_ms = started.elapsed().as_millis() as u64;
        Ok(Self {
            library: std::mem::ManuallyDrop::new(library),
            context,
            backend,
            device,
            load_ms,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn decode(
        &mut self,
        pcm: &[f32],
        threads: u32,
        prompt: Option<&str>,
        beam_size: Option<u32>,
        length_penalty: Option<f32>,
        log_prob_threshold: Option<f32>,
        no_speech_threshold: Option<f32>,
    ) -> anyhow::Result<(u64, Vec<Segment>)> {
        use anyhow::{Context, ensure};
        ensure!(!pcm.is_empty(), "PCM input is empty");
        ensure!(pcm.len() <= MAX_PCM_SAMPLES, "PCM input exceeds 60 seconds");
        ensure!(
            pcm.iter().all(|sample| sample.is_finite()),
            "PCM contains a non-finite sample"
        );
        ensure!((1..=16).contains(&threads), "threads must be in 1..=16");
        let count: i32 = pcm
            .len()
            .try_into()
            .context("PCM length does not fit bridge ABI")?;
        let prompt_c = match prompt {
            Some(text) => Some(CString::new(text).context("prompt contains NUL")?),
            None => None,
        };
        let prompt_pointer = prompt_c
            .as_ref()
            .map_or(std::ptr::null(), |value| value.as_ptr());
        let started = Instant::now();
        let count = if let Ok(decode) = unsafe {
            self.library.get::<unsafe extern "C" fn(
                *mut c_void,
                *const f32,
                i32,
                i32,
                *const c_char,
                i32,
                f32,
                f32,
                f32,
            ) -> i32>(b"es_decode_v2\0")
        } {
            let beam = beam_size.unwrap_or(5).max(1).min(i32::MAX as u32) as i32;
            unsafe {
                decode(
                    self.context,
                    pcm.as_ptr(),
                    count,
                    threads as i32,
                    prompt_pointer,
                    beam,
                    length_penalty.unwrap_or(1.0),
                    log_prob_threshold.unwrap_or(-1.0),
                    no_speech_threshold.unwrap_or(0.6),
                )
            }
        } else {
            let decode = unsafe {
                self.library.get::<unsafe extern "C" fn(
                    *mut c_void,
                    *const f32,
                    i32,
                    i32,
                    *const c_char,
                ) -> i32>(b"es_decode\0")
            }?;
            unsafe {
                decode(
                    self.context,
                    pcm.as_ptr(),
                    count,
                    threads as i32,
                    prompt_pointer,
                )
            }
        };
        ensure!(
            count >= 0,
            "native bridge decode failed with status {count}"
        );

        let text = unsafe {
            self.library
                .get::<unsafe extern "C" fn(*mut c_void, i32) -> *const c_char>(b"es_text\0")
        }?;
        let start = unsafe {
            self.library
                .get::<unsafe extern "C" fn(*mut c_void, i32) -> f64>(b"es_start\0")
        }
        .ok();
        let end = unsafe {
            self.library
                .get::<unsafe extern "C" fn(*mut c_void, i32) -> f64>(b"es_end\0")
        }
        .ok();
        let no_speech = unsafe {
            self.library
                .get::<unsafe extern "C" fn(*mut c_void, i32) -> f64>(b"es_no_speech\0")
        }
        .ok();
        let logprob = unsafe {
            self.library
                .get::<unsafe extern "C" fn(*mut c_void, i32) -> f64>(b"es_logprob\0")
        }
        .ok();
        let mut segments = Vec::with_capacity(count as usize);
        for index in 0..count {
            let pointer = unsafe { text(self.context, index) };
            let segment_text = if pointer.is_null() {
                String::new()
            } else {
                unsafe { CStr::from_ptr(pointer) }
                    .to_string_lossy()
                    .into_owned()
            };
            segments.push(Segment {
                text: segment_text,
                // Bridge ABI 2 returns seconds (`t0`/`t1` are centiseconds / 100).
                // The Rust protocol uses milliseconds everywhere.
                start_ms: start
                    .as_ref()
                    .map_or(0.0, |call| unsafe { call(self.context, index) } * 1000.0),
                end_ms: end
                    .as_ref()
                    .map_or(0.0, |call| unsafe { call(self.context, index) } * 1000.0),
                no_speech_probability: no_speech
                    .as_ref()
                    .map(|call| unsafe { call(self.context, index) }),
                avg_log_probability: logprob
                    .as_ref()
                    .map(|call| unsafe { call(self.context, index) }),
            });
        }
        Ok((started.elapsed().as_millis() as u64, segments))
    }
}

impl Drop for NativeModel {
    fn drop(&mut self) {
        if let Ok(close) = unsafe {
            self.library
                .get::<unsafe extern "C" fn(*mut c_void)>(b"es_close\0")
        } {
            // SAFETY: context was returned by this library's open function and
            // is closed exactly once.  The Library itself stays loaded because
            // `library` is ManuallyDrop; process termination reclaims it.
            unsafe { close(self.context) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binary_pcm_consumes_exactly_one_window_with_no_rounding() {
        let pcm = [f32::from_bits(0x3f000a0d), -0.5, 0.0, 1.0];
        let mut bytes = bytemuck::cast_slice::<_, u8>(&pcm).to_vec();
        bytes.extend_from_slice(b"{\"op\":\"shutdown\"}\n");
        let mut input = bytes.as_slice();
        let mut samples = vec![0.0; 100];
        read_pcm(&mut input, &mut samples, pcm.len()).unwrap();
        assert_eq!(samples, pcm);
        assert_eq!(input, b"{\"op\":\"shutdown\"}\n");
        assert!(read_pcm(&mut input, &mut samples, MAX_PCM_SAMPLES + 1).is_err());
        assert!(read_pcm(&mut input, &mut samples, 0).is_err());
        assert!(read_pcm(&mut input, &mut samples, 10).is_err());
    }

    #[test]
    fn older_workers_keep_the_json_transport() {
        let reply: WorkerResponse = serde_json::from_str(
            r#"{"kind":"loaded","backend":"cpu","device":null,"load_ms":15,"abi_version":2}"#,
        )
        .unwrap();
        assert!(matches!(
            reply,
            WorkerResponse::Loaded {
                binary_pcm: false,
                ..
            }
        ));
    }
}
