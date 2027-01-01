//! Isolated Rust translation worker and its parent-side supervisor.
//!
//! CTranslate2's native translation call runs in a separate LiveTrans worker
//! process, just like whisper.cpp inference. The UI process can discard a
//! timed-out or crashed worker without leaving a partially initialized native
//! backend or translation model resident in the application process.

use std::io::{self, BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::{
    MODEL_NAME, OpusMtTranslator, TranslationFailure, TranslationOutput, TranslationRequestError,
};

pub const DEFAULT_TRANSLATION_THREADS: usize = 4;
pub const DEFAULT_TRANSLATION_TIMEOUT: Duration = Duration::from_secs(120);

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoadedTranslationInfo {
    pub model_name: String,
    pub threads: usize,
    pub load_ms: u64,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
enum WorkerRequest {
    Load {
        model_dir: String,
        #[serde(default = "default_threads")]
        threads: usize,
    },
    Translate {
        source_language: String,
        target_language: String,
        text: String,
        #[serde(default)]
        context: Vec<String>,
        #[serde(default)]
        provisional: bool,
    },
    Shutdown,
}

fn default_threads() -> usize {
    DEFAULT_TRANSLATION_THREADS
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum WorkerResponse {
    Loaded {
        model_name: String,
        threads: usize,
        load_ms: u64,
    },
    Translated {
        text: String,
        score: Option<f32>,
        source_pieces: usize,
        inference_ms: f64,
    },
    Partial {
        text: String,
    },
    Error {
        code: String,
        message: String,
    },
    Bye,
}

#[derive(Debug)]
pub enum TranslationWorkerError {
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

impl std::fmt::Display for TranslationWorkerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(error) => write!(f, "translation worker I/O error: {error}"),
            Self::Protocol(message) => write!(f, "translation worker protocol error: {message}"),
            Self::Worker { code, message } => {
                write!(f, "translation worker rejected request ({code}): {message}")
            }
            Self::Timeout { operation, timeout } => write!(
                f,
                "translation worker {operation} timed out after {} ms; worker was terminated",
                timeout.as_millis()
            ),
            Self::Disconnected { operation } => {
                write!(f, "translation worker exited before answering {operation}")
            }
        }
    }
}

impl std::error::Error for TranslationWorkerError {}

impl From<io::Error> for TranslationWorkerError {
    fn from(value: io::Error) -> Self {
        Self::Io(value)
    }
}

/// Parent-side handle for one isolated Opus-MT translation worker process.
///
/// The worker owns at most one loaded model. All calls are synchronous because
/// a supervisor is intended to be owned by one Rust async-task lane. A timed
/// out or malformed worker is terminated; callers recover by spawning a new
/// supervisor.
pub struct TranslationSupervisor {
    worker_exe: PathBuf,
    child: Child,
    stdin: Option<ChildStdin>,
    responses: Receiver<io::Result<String>>,
    reader: Option<JoinHandle<()>>,
    timeout: Duration,
    loaded: Option<LoadedTranslationInfo>,
}

impl TranslationSupervisor {
    pub fn spawn(
        worker_exe: impl AsRef<Path>,
        timeout: Duration,
    ) -> Result<Self, TranslationWorkerError> {
        Self::spawn_with_stderr(worker_exe, timeout, Stdio::inherit())
    }

    pub fn spawn_with_stderr(
        worker_exe: impl AsRef<Path>,
        timeout: Duration,
        stderr: Stdio,
    ) -> Result<Self, TranslationWorkerError> {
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
            .ok_or_else(|| TranslationWorkerError::Protocol("worker stdin unavailable".into()))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| TranslationWorkerError::Protocol("worker stdout unavailable".into()))?;
        let (tx, responses) = mpsc::channel();
        let reader = thread::Builder::new()
            .name("livetrans-translation-stdout".into())
            .spawn(move || read_worker_lines(stdout, tx))
            .map_err(TranslationWorkerError::Io)?;
        Ok(Self {
            worker_exe,
            child,
            stdin: Some(stdin),
            responses,
            reader: Some(reader),
            timeout,
            loaded: None,
        })
    }

    pub fn load(
        &mut self,
        model_dir: impl AsRef<Path>,
        threads: usize,
    ) -> Result<LoadedTranslationInfo, TranslationWorkerError> {
        if self.loaded.is_some() {
            return Err(TranslationWorkerError::Protocol(
                "this worker already owns a model".into(),
            ));
        }
        let model_dir = canonical_path_text(model_dir.as_ref())?;
        self.send(&WorkerRequest::Load { model_dir, threads })?;
        match self.receive("load")? {
            WorkerResponse::Loaded {
                model_name,
                threads,
                load_ms,
            } => {
                if model_name != MODEL_NAME {
                    self.terminate();
                    return Err(TranslationWorkerError::Protocol(format!(
                        "unexpected translation model {model_name:?}"
                    )));
                }
                let info = LoadedTranslationInfo {
                    model_name,
                    threads,
                    load_ms,
                };
                self.loaded = Some(info.clone());
                Ok(info)
            }
            other => {
                self.terminate();
                Err(TranslationWorkerError::Protocol(format!(
                    "unexpected load response: {other:?}"
                )))
            }
        }
    }

    pub fn translate(
        &mut self,
        source_language: &str,
        target_language: &str,
        text: &str,
    ) -> Result<TranslationOutput, TranslationWorkerError> {
        self.translate_with_context(source_language, target_language, text, &[] as &[&str])
    }

    /// Send recent source utterances alongside the text so the worker can apply
    /// the pinned contextual evidence rules. Older clients omit `context` and
    /// keep the existing no-context behavior.
    pub fn translate_with_context<S: AsRef<str>>(
        &mut self,
        source_language: &str,
        target_language: &str,
        text: &str,
        context: &[S],
    ) -> Result<TranslationOutput, TranslationWorkerError> {
        if self.loaded.is_none() {
            return Err(TranslationWorkerError::Protocol(
                "translate requested before load".into(),
            ));
        }
        self.send(&WorkerRequest::Translate {
            source_language: source_language.to_owned(),
            target_language: target_language.to_owned(),
            text: text.to_owned(),
            context: context
                .iter()
                .map(|item| item.as_ref().to_owned())
                .collect(),
            provisional: false,
        })?;
        match self.receive("translate")? {
            WorkerResponse::Translated {
                text,
                score,
                source_pieces,
                inference_ms,
            } => Ok(TranslationOutput {
                text,
                score,
                source_pieces,
                inference_ms,
            }),
            other => {
                self.terminate();
                Err(TranslationWorkerError::Protocol(format!(
                    "unexpected translate response: {other:?}"
                )))
            }
        }
    }

    /// Translate a live provisional caption while forwarding the worker's
    /// token-boundary partial translations. Beam-1 token callbacks preserve
    /// the original worker's provisional behaviour; finals continue to use the
    /// non-streaming beam-4 path.
    pub fn translate_provisional_with_context<S: AsRef<str>>(
        &mut self,
        source_language: &str,
        target_language: &str,
        text: &str,
        context: &[S],
        on_partial: &mut (dyn FnMut(&str) + Send),
    ) -> Result<TranslationOutput, TranslationWorkerError> {
        if self.loaded.is_none() {
            return Err(TranslationWorkerError::Protocol(
                "translate requested before load".into(),
            ));
        }
        self.send(&WorkerRequest::Translate {
            source_language: source_language.to_owned(),
            target_language: target_language.to_owned(),
            text: text.to_owned(),
            context: context
                .iter()
                .map(|item| item.as_ref().to_owned())
                .collect(),
            provisional: true,
        })?;
        loop {
            match self.receive("translate")? {
                WorkerResponse::Partial { text } => on_partial(&text),
                WorkerResponse::Translated {
                    text,
                    score,
                    source_pieces,
                    inference_ms,
                } => {
                    return Ok(TranslationOutput {
                        text,
                        score,
                        source_pieces,
                        inference_ms,
                    });
                }
                other => {
                    self.terminate();
                    return Err(TranslationWorkerError::Protocol(format!(
                        "unexpected translate response: {other:?}"
                    )));
                }
            }
        }
    }

    pub fn loaded(&self) -> Option<&LoadedTranslationInfo> {
        self.loaded.as_ref()
    }

    pub fn is_running(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(None))
    }

    pub fn worker_executable(&self) -> &Path {
        &self.worker_exe
    }

    /// Kill an in-flight operation and reap the child. The supervisor cannot be
    /// reused after this call.
    pub fn terminate(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        self.stdin.take();
        if let Some(reader) = self.reader.take() {
            let _ = reader.join();
        }
    }

    pub fn shutdown(mut self) -> Result<(), TranslationWorkerError> {
        if self.is_running() {
            self.send(&WorkerRequest::Shutdown)?;
            match self.responses.recv_timeout(self.timeout) {
                Ok(Ok(line)) => {
                    let parsed = serde_json::from_str::<WorkerResponse>(&line)
                        .map_err(|error| TranslationWorkerError::Protocol(error.to_string()));
                    if !matches!(parsed, Ok(WorkerResponse::Bye)) {
                        self.terminate();
                        return parsed.map(|_| ());
                    }
                }
                Ok(Err(error)) => {
                    self.terminate();
                    return Err(TranslationWorkerError::Io(error));
                }
                Err(RecvTimeoutError::Timeout) => {
                    self.terminate();
                    return Err(TranslationWorkerError::Timeout {
                        operation: "shutdown",
                        timeout: self.timeout,
                    });
                }
                Err(RecvTimeoutError::Disconnected) => {
                    self.terminate();
                    return Err(TranslationWorkerError::Disconnected {
                        operation: "shutdown",
                    });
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

    fn send(&mut self, request: &WorkerRequest) -> Result<(), TranslationWorkerError> {
        let stdin = self
            .stdin
            .as_mut()
            .ok_or_else(|| TranslationWorkerError::Protocol("worker stdin is closed".into()))?;
        let mut line = serde_json::to_string(request)
            .map_err(|error| TranslationWorkerError::Protocol(error.to_string()))?;
        line.push('\n');
        stdin
            .write_all(line.as_bytes())
            .map_err(TranslationWorkerError::Io)?;
        stdin.flush().map_err(TranslationWorkerError::Io)
    }

    fn receive(
        &mut self,
        operation: &'static str,
    ) -> Result<WorkerResponse, TranslationWorkerError> {
        let line = match self.responses.recv_timeout(self.timeout) {
            Ok(Ok(line)) => line,
            Ok(Err(error)) => return Err(TranslationWorkerError::Io(error)),
            Err(RecvTimeoutError::Timeout) => {
                self.terminate();
                return Err(TranslationWorkerError::Timeout {
                    operation,
                    timeout: self.timeout,
                });
            }
            Err(RecvTimeoutError::Disconnected) => {
                return Err(TranslationWorkerError::Disconnected { operation });
            }
        };
        let response = match parse_response(&line) {
            Ok(response) => response,
            Err(error) => {
                self.terminate();
                return Err(error);
            }
        };
        match response {
            WorkerResponse::Error { code, message } => {
                Err(TranslationWorkerError::Worker { code, message })
            }
            other => Ok(other),
        }
    }
}

fn parse_response(line: &str) -> Result<WorkerResponse, TranslationWorkerError> {
    serde_json::from_str(line).map_err(|error| {
        TranslationWorkerError::Protocol(format!("invalid worker JSON: {error}; line={line:?}"))
    })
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

fn canonical_path_text(path: &Path) -> Result<String, TranslationWorkerError> {
    let canonical = std::fs::canonicalize(path).map_err(|error| {
        TranslationWorkerError::Protocol(format!(
            "cannot resolve translation model directory {}: {error}",
            path.display()
        ))
    })?;
    let text = canonical.to_string_lossy();
    Ok(text.strip_prefix(r"\\?\").unwrap_or(&text).to_owned())
}

impl Drop for TranslationSupervisor {
    fn drop(&mut self) {
        if matches!(self.child.try_wait(), Ok(None)) {
            let _ = self.child.kill();
        }
        let _ = self.child.wait();
        self.stdin.take();
        if let Some(reader) = self.reader.take() {
            let _ = reader.join();
        }
    }
}

struct LoadedTranslator {
    translator: OpusMtTranslator,
}

// -------------------------------------------------------------------------
// Worker-side implementation. Kept here so the wire types have one owner.
// -------------------------------------------------------------------------

// This function only runs inside the single-model worker process. On Windows
// native SentencePiece and CT2 open narrow filenames. Resolve a Unicode parent
// with Rust's wide path APIs and give both libraries an ASCII relative path.
fn load_worker_model(dir: &Path, threads: usize) -> anyhow::Result<OpusMtTranslator> {
    if cfg!(windows) && !dir.as_os_str().is_ascii() {
        std::env::set_current_dir(dir)?;
        return OpusMtTranslator::load(Path::new("."), threads);
    }
    OpusMtTranslator::load(dir, threads)
}

pub fn run_worker() -> anyhow::Result<()> {
    use anyhow::Context;

    let stdin = io::stdin();
    let mut stdout = io::stdout();
    let mut state: Option<LoadedTranslator> = None;
    for line in stdin.lock().lines() {
        let line = line.context("read translation worker stdin")?;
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
            Ok(WorkerRequest::Load { model_dir, threads }) => {
                if state.is_some() {
                    WorkerResponse::Error {
                        code: "already_loaded".into(),
                        message: "one worker process owns exactly one translation model".into(),
                    }
                } else {
                    let started = Instant::now();
                    match load_worker_model(Path::new(&model_dir), threads) {
                        Ok(translator) => {
                            let load_ms = started.elapsed().as_millis() as u64;
                            let info = WorkerResponse::Loaded {
                                model_name: MODEL_NAME.to_owned(),
                                threads,
                                load_ms,
                            };
                            state = Some(LoadedTranslator { translator });
                            info
                        }
                        Err(error) => {
                            let response = WorkerResponse::Error {
                                code: "load_failed".into(),
                                message: format!("{error:#}"),
                            };
                            write_response(&mut stdout, &response)?;
                            // A partially initialized native translator is never reused.
                            break;
                        }
                    }
                }
            }
            Ok(WorkerRequest::Translate {
                source_language,
                target_language,
                text,
                context,
                provisional,
            }) => match state.as_ref() {
                None => WorkerResponse::Error {
                    code: "not_loaded".into(),
                    message: "load a translation model before translating".into(),
                },
                Some(loaded) => {
                    let result = if provisional {
                        let mut forward_partial = |partial: &str| {
                            let _ = write_response(
                                &mut stdout,
                                &WorkerResponse::Partial {
                                    text: partial.to_owned(),
                                },
                            );
                        };
                        loaded.translator.translate_provisional_with_context(
                            &source_language,
                            &target_language,
                            &text,
                            &context,
                            &mut forward_partial,
                        )
                    } else {
                        loaded.translator.translate_with_context(
                            &source_language,
                            &target_language,
                            &text,
                            &context,
                        )
                    };
                    match result {
                        Ok(output) => WorkerResponse::Translated {
                            text: output.text,
                            score: output.score,
                            source_pieces: output.source_pieces,
                            inference_ms: output.inference_ms,
                        },
                        Err(failure) => {
                            let code = match &failure {
                                TranslationFailure::Request(error) => match error {
                                    TranslationRequestError::UnsupportedSourceLanguage(_)
                                    | TranslationRequestError::UnsupportedTargetLanguage(_) => {
                                        "unsupported_language"
                                    }
                                    TranslationRequestError::EmptyText => "empty_text",
                                    TranslationRequestError::TextTooLong { .. } => "text_too_long",
                                    TranslationRequestError::InvalidText(_) => "invalid_text",
                                },
                                TranslationFailure::Engine(_) => "translation_failed",
                            };
                            WorkerResponse::Error {
                                code: code.into(),
                                message: failure.to_string(),
                            }
                        }
                    }
                }
            },
        };
        if !matches!(response, WorkerResponse::Bye) {
            write_response(&mut stdout, &response)?;
        }
    }
    Ok(())
}

fn write_response(stdout: &mut impl Write, response: &WorkerResponse) -> anyhow::Result<()> {
    serde_json::to_writer(&mut *stdout, response)?;
    stdout.write_all(b"\n")?;
    stdout.flush()?;
    Ok(())
}
