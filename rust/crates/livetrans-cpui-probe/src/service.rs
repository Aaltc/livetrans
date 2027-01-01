//! Desktop command ownership. Blocking model loads never run on the CPUI thread.
use super::RecognitionModel;
use livetrans_audio::AudioSource;
use livetrans_engine::Backend;
use livetrans_live::{LiveEvent, LiveSession, LiveSessionConfig, LiveSpeakerConfig};
use livetrans_pipeline::{PipelineConfig, SileroVadPipelineConfig, VadConfig};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender, TryRecvError};
use std::sync::{Arc, Weak};
use std::time::Duration;

pub enum Command {
    ConfigureHistory(PathBuf, bool),
    Remember(bool),
    ListHistory,
    ReadHistory(i64),
    DeleteHistory(i64),
    ClearHistory,
    Export(PathBuf, String),
    Clear,
    Prepare(Weak<()>, Box<StartPlan>),
    Release,
    Start(Box<StartPlan>),
    Pause,
    Resume,
    Source(AudioSource),
    Stop,
    Shutdown,
}
pub enum Event {
    HistoryList(Vec<i64>),
    HistoryRead(i64, Vec<livetrans_core::Caption>),
    Exported,
    Closed,
    Prepared(Weak<()>, Result<Backend, String>),
    Started(Backend),
    Meter(u64, u16),
    Live(LiveEvent),
    Error(String),
}

pub struct Service {
    meter_visible: Arc<AtomicBool>,
    worker: Option<std::thread::JoinHandle<()>>,
    commands: SyncSender<Command>,
    pub events: Receiver<Event>,
}

// Only wake the desktop when a bar or the displayed whole second changes.
// Mirror the seven samples accepted by the UI, including the trailing zeros
// needed to clear the meter. A full queue must not advance this state.
#[derive(Default)]
struct MeterDisplay {
    samples: u64,
    levels: [u16; 7],
}

impl MeterDisplay {
    fn changed(&self, samples: u64, level: u16) -> bool {
        samples != self.samples
            && (samples / 16_000 != self.samples / 16_000 || self.levels != [level; 7])
    }

    fn sent(&mut self, samples: u64, level: u16) {
        self.samples = samples;
        self.levels.rotate_left(1);
        self.levels[6] = level;
    }
}

impl Service {
    #[cfg(test)]
    pub(crate) fn feed() -> (Self, SyncSender<Event>) {
        let (commands, _) = mpsc::sync_channel(16);
        let (tx, events) = mpsc::sync_channel(256);
        (
            Self {
                commands,
                events,
                meter_visible: Arc::new(AtomicBool::new(true)),
                worker: None,
            },
            tx,
        )
    }
    /// Test feed that keeps the command receiver alive so tests can observe
    /// which `Source` requests the UI actually dispatched.
    #[cfg(test)]
    pub(crate) fn feed_with_commands()
    -> (Self, SyncSender<Event>, std::sync::mpsc::Receiver<Command>) {
        let (commands, commands_rx) = mpsc::sync_channel(16);
        let (tx, events) = mpsc::sync_channel(256);
        (
            Self {
                commands,
                events,
                meter_visible: Arc::new(AtomicBool::new(true)),
                worker: None,
            },
            tx,
            commands_rx,
        )
    }
    pub fn spawn(waker: cpui::Waker) -> Self {
        let (commands, rx) = mpsc::sync_channel(16);
        let (tx, events) = mpsc::sync_channel(256);
        let meter_visible = Arc::new(AtomicBool::new(true));
        let draw_meter = Arc::clone(&meter_visible);
        let worker = std::thread::Builder::new()
            .name("livetrans-desktop-service".into())
            .spawn(move || {
                let emit = |event| {
                    match tx.try_send(event) {
                        Ok(()) => {}
                        Err(mpsc::TrySendError::Full(event)) => {
                            // The UI must drain the bounded queue before we block.
                            waker.wake();
                            if tx.send(event).is_err() {
                                return false;
                            }
                        }
                        Err(mpsc::TrySendError::Disconnected(_)) => return false,
                    }
                    waker.wake();
                    true
                };
                let mut session: Option<LiveSession> = None;
                let mut prepared = None;
                let mut archive: Option<super::documents::Archive> = None;
                let mut shutdown = false;
                let mut last_meter = std::time::Instant::now();
                let mut meter = MeterDisplay::default();
                loop {
                    // Only live sessions produce asynchronous events to drain.
                    let command = if session.is_some() {
                        rx.recv_timeout(Duration::from_millis(10))
                    } else {
                        rx.recv().map_err(|_| mpsc::RecvTimeoutError::Disconnected)
                    };
                    match command {
                        Ok(Command::Clear) if session.is_none() => {
                            if let Some(a) = &mut archive {
                                let _ = a.apply(&LiveEvent::ResultsCleared);
                            }
                            let _ = emit(Event::Live(LiveEvent::ResultsCleared));
                        }
                        Ok(Command::ConfigureHistory(root, remember)) => {
                            archive = Some(super::documents::Archive::new(root, remember));
                            if let Some(a) = &archive {
                                match a.store.sessions() {
                                    Ok(ids) => {
                                        let _ = emit(Event::HistoryList(ids));
                                    }
                                    Err(e) => {
                                        let _ =
                                            emit(Event::Error(format!("历史记录读取失败：{e:#}")));
                                    }
                                }
                            }
                        }
                        Ok(Command::Remember(remember)) => {
                            if let Some(a) = &mut archive {
                                a.remember = remember;
                            }
                        }
                        Ok(Command::ListHistory) => {
                            if let Some(a) = &archive {
                                match a.store.sessions() {
                                    Ok(ids) => {
                                        let _ = emit(Event::HistoryList(ids));
                                    }
                                    Err(e) => {
                                        let _ =
                                            emit(Event::Error(format!("历史记录读取失败：{e:#}")));
                                    }
                                }
                            }
                        }
                        Ok(Command::ReadHistory(id)) => {
                            if let Some(a) = &archive {
                                match a.store.read(id) {
                                    Ok(cues) => {
                                        let _ = emit(Event::HistoryRead(id, cues));
                                    }
                                    Err(e) => {
                                        let _ =
                                            emit(Event::Error(format!("历史记录读取失败：{e:#}")));
                                    }
                                }
                            }
                        }
                        Ok(Command::DeleteHistory(id)) => {
                            if let Some(a) = &archive {
                                match a.store.delete(id).and_then(|_| a.store.sessions()) {
                                    Ok(ids) => {
                                        let _ = emit(Event::HistoryList(ids));
                                    }
                                    Err(e) => {
                                        let _ = emit(Event::Error(format!("记录删除失败：{e:#}")));
                                    }
                                }
                            }
                        }
                        Ok(Command::ClearHistory) => {
                            if let Some(a) = &archive {
                                match a.store.clear().and_then(|_| a.store.sessions()) {
                                    Ok(ids) => {
                                        let _ = emit(Event::HistoryList(ids));
                                    }
                                    Err(e) => {
                                        let _ = emit(Event::Error(format!(
                                            "部分历史记录无法删除：{e:#}"
                                        )));
                                    }
                                }
                            }
                        }
                        Ok(Command::Export(path, text)) => {
                            use std::io::Write;
                            let saved = std::fs::File::create(path).and_then(|mut f| {
                                f.write_all(text.as_bytes())?;
                                f.sync_all()
                            });
                            let _ = emit(match saved {
                                Ok(()) => Event::Exported,
                                Err(e) => {
                                    Event::Error(format!("导出失败，请选择可写入的目录：{e}"))
                                }
                            });
                        }
                        Ok(Command::Release) => drop(prepared.take()),
                        Ok(Command::Prepare(ticket, plan)) if session.is_none() && !shutdown => {
                            drop(prepared.take());
                            if ticket.strong_count() == 0 {
                                continue;
                            }
                            let result = plan
                                .run(|cfg| LiveSession::prepare(cfg).map_err(|e| e.to_string()));
                            if ticket.strong_count() == 0 {
                                continue;
                            }
                            let status = result.map(|(pending, backend)| {
                                prepared = Some((ticket.clone(), pending, backend));
                                backend
                            });
                            if !emit(Event::Prepared(ticket, status)) {
                                break;
                            }
                        }
                        Ok(Command::Start(config)) if session.is_none() && !shutdown => {
                            if let Some(a) = &mut archive {
                                let id = std::time::SystemTime::now()
                                    .duration_since(std::time::UNIX_EPOCH)
                                    .map(|d| d.as_micros() as i64)
                                    .unwrap_or(0);
                                a.begin(id);
                            }
                            let source = config.primary.source;
                            let loaded = match prepared.take() {
                                Some((ticket, pending, backend)) if ticket.strong_count() != 0 => {
                                    Ok((pending, backend))
                                }
                                _ => config.run(|cfg| {
                                    LiveSession::prepare(cfg).map_err(|e| e.to_string())
                                }),
                            };
                            // Capture is independent of GPU selection. A denied audio
                            // device should never trigger a second model load.
                            match loaded.and_then(|(pending, backend)| {
                                pending
                                    .activate(source)
                                    .map(|live| (live, backend))
                                    .map_err(|e| e.to_string())
                            }) {
                                Ok((live, backend)) => {
                                    last_meter = std::time::Instant::now();
                                    meter = MeterDisplay::default();
                                    session = Some(live);
                                    if !emit(Event::Started(backend)) {
                                        shutdown = true;
                                        if let Some(live) = &session {
                                            let _ = live.request_stop();
                                        }
                                    }
                                }
                                Err(error) => {
                                    if !emit(Event::Error(error.to_string())) {
                                        break;
                                    }
                                }
                            }
                        }
                        Ok(command) => {
                            if matches!(command, Command::Shutdown) {
                                shutdown = true;
                            }
                            if let Some(live) = &session {
                                let result = match command {
                                    Command::Pause => live.request_pause(),
                                    Command::Clear => live.request_clear(),
                                    Command::Resume => live.request_resume(),
                                    Command::Source(source) => live.request_source(source),
                                    Command::Stop | Command::Shutdown => live.request_stop(),
                                    _ => Ok(()),
                                };
                                if let Err(error) = result {
                                    let _ = emit(Event::Error(error.to_string()));
                                }
                            }
                        }
                        Err(mpsc::RecvTimeoutError::Disconnected) => {
                            shutdown = true;
                            if let Some(live) = &session {
                                let _ = live.request_stop();
                            }
                        }
                        Err(mpsc::RecvTimeoutError::Timeout) => {}
                    }
                    let mut finished = false;
                    if let Some(live) = &session {
                        // Meter frames may be skipped. Never hold up caption or stop events.
                        if draw_meter.load(Ordering::Relaxed)
                            && last_meter.elapsed() >= Duration::from_millis(120)
                        {
                            last_meter = std::time::Instant::now();
                            let m = live.streaming_metrics();
                            if meter.changed(m.samples_received, m.level_q16)
                                && tx
                                    .try_send(Event::Meter(m.samples_received, m.level_q16))
                                    .is_ok()
                            {
                                meter.sent(m.samples_received, m.level_q16);
                                waker.wake();
                            }
                        }
                        loop {
                            match live.try_recv() {
                                Ok(event) => {
                                    // Make confirmed translations drawable before history I/O.
                                    // Still archive them if the window closed during delivery.
                                    let sent_early = archive.is_some()
                                        && matches!(&event, LiveEvent::Update(u)
                                            if u.captions.iter().any(|c| c.translation.is_some()));
                                    if sent_early && !emit(Event::Live(event.clone())) {
                                        shutdown = true;
                                    }
                                    if let Some(a) = &mut archive {
                                        match a.apply(&event) {
                                            Ok(true) => {
                                                if let Ok(ids) = a.store.sessions() {
                                                    let _ = emit(Event::HistoryList(ids));
                                                }
                                            }
                                            Err(error) => {
                                                let _ = emit(Event::Error(error));
                                            }
                                            _ => {}
                                        }
                                    }
                                    finished = matches!(event, LiveEvent::Stopped { .. });
                                    if !sent_early && !emit(Event::Live(event)) {
                                        shutdown = true;
                                    }
                                    if finished {
                                        break;
                                    }
                                }
                                Err(TryRecvError::Empty) => break,
                                Err(TryRecvError::Disconnected) => {
                                    let _ = emit(Event::Error("实时会话事件通道已关闭".into()));
                                    finished = true;
                                    break;
                                }
                            }
                        }
                    }
                    if finished && let Some(mut live) = session.take() {
                        let _ = live.stop();
                    }
                    if shutdown && session.is_none() {
                        drop(prepared.take());
                        let _ = emit(Event::Closed);
                        break;
                    }
                }
            })
            .expect("spawn desktop service");
        Self {
            commands,
            events,
            worker: Some(worker),
            meter_visible,
        }
    }
    pub(super) fn set_meter_visible(&self, visible: bool) {
        self.meter_visible.store(visible, Ordering::Relaxed);
    }
    pub fn send(&self, command: Command) -> Result<(), String> {
        self.commands
            .try_send(command)
            .map_err(|e| format!("桌面服务命令失败：{e}"))
    }
    pub fn is_finished(&self) -> bool {
        self.worker
            .as_ref()
            .is_none_or(|worker| worker.is_finished())
    }
}
impl Drop for Service {
    fn drop(&mut self) {
        let Some(worker) = self.worker.take() else {
            return;
        };
        let mut shutdown = Some(Command::Shutdown);
        while !worker.is_finished() {
            if let Some(command) = shutdown.take()
                && let Err(mpsc::TrySendError::Full(command)) = self.commands.try_send(command)
            {
                shutdown = Some(command);
            }
            // The worker may be blocked on this bounded queue. Drain while joining.
            let _ = self.events.recv_timeout(Duration::from_millis(10));
        }
        let _ = worker.join();
    }
}

fn override_path(name: &str) -> Option<PathBuf> {
    std::env::var_os(name)
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
}

pub(super) fn pinned_model() -> Option<PathBuf> {
    override_path("LIVETRANS_CT2_MODEL_DIR").or_else(|| override_path("LIVETRANS_CT2_GGML_PATH"))
}

pub(super) fn portable(root: &Path) -> bool {
    root.join("runtime/portable.json").is_file()
}

// Build paths on the UI thread, but load at most one model at a time on
// the service thread. Only automatic selection may retry a failed GPU load.
pub(super) struct StartPlan {
    pub primary: LiveSessionConfig,
    fallback: Option<LiveSessionConfig>,
}

impl StartPlan {
    fn new(primary: LiveSessionConfig, fallback: Option<LiveSessionConfig>) -> Self {
        Self { primary, fallback }
    }
    pub(super) fn run<T>(
        self,
        mut open: impl FnMut(LiveSessionConfig) -> Result<T, String>,
    ) -> Result<(T, Backend), String> {
        let backend = self.primary.pipeline.backend;
        match open(self.primary) {
            Ok(session) => Ok((session, backend)),
            Err(error) if backend == Backend::Vulkan => {
                if let Some(cpu) = self.fallback {
                    return open(cpu)
                        .map(|session| (session, Backend::Cpu))
                        .map_err(|e| format!("GPU 启动失败：{error}。CPU 启动失败：{e}"));
                }
                Err(format!(
                    "GPU (Vulkan) 启动失败，请检查显卡驱动或切换到 CPU (CT2)。{error}"
                ))
            }
            Err(error) => Err(error),
        }
    }
}

pub(super) fn plan(
    root: &Path,
    workers: &Path,
    model: RecognitionModel,
    source: super::AudioSource,
    threads: u32,
) -> Result<StartPlan, String> {
    let build = |choice| config(root, workers, model, source, threads, choice);
    // Legacy explicit CT2 paths still pin a compatible model for diagnostics.
    if pinned_model().is_some()
        || std::env::var("LIVETRANS_ASR_RUNTIME")
            .is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "ct2" | "ct2-cpu"))
    {
        return build(Backend::Cpu).map(|cfg| StartPlan::new(cfg, None));
    }
    let gpu = build(Backend::Vulkan);
    if !portable(root) {
        return gpu.map(development_plan);
    }
    let cpu = build(Backend::Cpu);
    match (gpu, cpu) {
        (Ok(cfg), cpu) => Ok(StartPlan::new(cfg, cpu.ok())),
        (Err(_), Ok(cpu)) => Ok(StartPlan::new(cpu, None)),
        (Err(g), Err(c)) => Err(format!("GPU 配置错误：{g}。CPU 配置错误：{c}")),
    }
}

// Development workspaces may only ship the separate whisper.cpp CPU DLL.
fn development_plan(primary: LiveSessionConfig) -> StartPlan {
    let mut cpu = primary.clone();
    #[cfg(target_arch = "x86_64")]
    let portable = !std::is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let portable = false;
    let filename = if portable {
        "echosub_whisper_cpu_portable.dll"
    } else {
        "echosub_whisper_cpu.dll"
    };
    cpu.pipeline.asr_library.set_file_name(filename);
    cpu.pipeline.backend = Backend::Cpu;
    let fallback =
        primary.pipeline.backend == Backend::Vulkan && cpu.pipeline.asr_library.is_file();
    StartPlan::new(primary, fallback.then_some(cpu))
}

/// Resolve only declared resources, never implicitly borrow an old workspace.
pub fn config(
    root: &Path,
    workers: &Path,
    model: RecognitionModel,
    source: super::AudioSource,
    threads: u32,
    device: Backend,
) -> Result<LiveSessionConfig, String> {
    let spec = match model {
        RecognitionModel::Base => livetrans_core::WhisperModelId::Base.spec(),
        RecognitionModel::Large => livetrans_core::WhisperModelId::Ultra.spec(),
    };
    let extension = if cfg!(windows) { ".exe" } else { "" };
    let library = if cfg!(windows) {
        "echosub_whisper.dll"
    } else {
        "libechosub_whisper.so"
    };
    let packaged = portable(root);
    let packaged_workers = root.join("runtime/bin");
    let workers = if packaged {
        packaged_workers.as_path()
    } else {
        workers
    };
    let asr_worker = workers.join(format!("livetrans-whisper-worker{extension}"));
    let translation_worker = workers.join(format!("livetrans-translation-worker{extension}"));
    let asr_library = root.join("models/whisper-vulkan").join(library);
    let asr_model = super::model_catalog::path(root, spec);
    let asr_runtime = std::env::var("LIVETRANS_ASR_RUNTIME")
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase();
    let default_ct2 = device == Backend::Cpu && matches!(asr_runtime.as_str(), "" | "whisper-cpp");
    let ct2_dir_override = override_path("LIVETRANS_CT2_MODEL_DIR");
    let ct2_ggml_override = override_path("LIVETRANS_CT2_GGML_PATH").or_else(|| {
        (ct2_dir_override.is_none()
            && (default_ct2
                || (packaged && matches!(asr_runtime.as_str(), "ct2-cpu" | "ct2"))
                || std::env::var("LIVETRANS_CT2_USE_SELECTED_MODEL").as_deref() == Ok("1")))
        .then(|| asr_model.clone())
    });
    // Automatic fallback uses the same selected GGML weights.
    let asr_runtime = if default_ct2 {
        String::from("ct2-cpu")
    } else {
        asr_runtime
    };
    let ct2_model_dir = match asr_runtime.as_str() {
        "" | "whisper-cpp" => {
            if ct2_dir_override.is_some() || ct2_ggml_override.is_some() {
                return Err(
                    "已设置 LIVETRANS_CT2_MODEL_DIR 或 LIVETRANS_CT2_GGML_PATH，但未选择 LIVETRANS_ASR_RUNTIME=ct2-cpu。"
                        .into(),
                );
            }
            for path in [&asr_worker, &asr_library, &asr_model] {
                if !path.is_file() {
                    return Err(format!("缺少运行资源：{}", path.display()));
                }
            }
            None
        }
        "ct2-cpu" | "ct2" => match (&ct2_dir_override, &ct2_ggml_override) {
            (None, None) => {
                return Err(
                        "LIVETRANS_ASR_RUNTIME=ct2-cpu 需要 LIVETRANS_CT2_MODEL_DIR 指向已经物化的 CTranslate2 Whisper 目录，或 LIVETRANS_CT2_GGML_PATH 指向经验证的共享 FP16 GGML 模型。"
                            .into(),
                    );
            }
            (Some(_), Some(_)) => {
                return Err(
                        "LIVETRANS_CT2_MODEL_DIR 与 LIVETRANS_CT2_GGML_PATH 不能同时设置；CT2 CPU 同一时刻只加载一个模型。"
                            .into(),
                    );
            }
            (Some(model_dir), None) => {
                if !model_dir.is_dir() {
                    return Err(format!(
                        "CTranslate2 CPU 模型目录不存在：{}",
                        model_dir.display()
                    ));
                }
                Some(model_dir.clone())
            }
            (None, Some(ggml_path)) => {
                if !ggml_path.is_file() {
                    return Err(format!(
                        "共享 FP16 GGML 模型不存在：{}",
                        ggml_path.display()
                    ));
                }
                None
            }
        },
        other => {
            return Err(format!(
                "不支持的 LIVETRANS_ASR_RUNTIME：{other}；可选 whisper-cpp 或 ct2-cpu。"
            ));
        }
    };
    if !translation_worker.is_file() {
        return Err(format!("缺少运行资源：{}", translation_worker.display()));
    }
    let translation = root.join("models/opus-mt-en-zh");
    for name in [
        "model.bin",
        "config.json",
        "shared_vocabulary.json",
        "source.spm",
        "target.spm",
    ] {
        if !translation.join(name).is_file() {
            return Err(format!(
                "缺少翻译资源：{}",
                translation.join(name).display()
            ));
        }
    }
    let mut pipeline = PipelineConfig::new(
        &asr_worker,
        &translation_worker,
        &asr_library,
        &asr_model,
        translation,
    );
    let ct2_ggml = match asr_runtime.as_str() {
        "ct2-cpu" | "ct2" => ct2_ggml_override.clone(),
        _ => None,
    };
    pipeline.backend = if ct2_model_dir.is_some() || ct2_ggml.is_some() {
        Backend::Cpu
    } else {
        Backend::Vulkan
    };
    if ct2_model_dir.is_some() || ct2_ggml.is_some() {
        let beam_size = match std::env::var("LIVETRANS_CT2_BEAM_SIZE") {
            Ok(value) if !value.trim().is_empty() => value
                .trim()
                .parse::<usize>()
                .map_err(|error| format!("LIVETRANS_CT2_BEAM_SIZE 无效：{error}"))?,
            _ => 2,
        };
        pipeline = if let Some(model_dir) = ct2_model_dir {
            pipeline.with_ct2_cpu_asr(model_dir, beam_size)
        } else if let Some(ggml_path) = ct2_ggml {
            pipeline.with_ct2_cpu_asr_shared_ggml(ggml_path, beam_size)
        } else {
            unreachable!("one CT2 model source was validated above")
        };
    }
    pipeline.asr_threads = threads;
    // Keep CPU headroom for audio capture and recognition during live previews.
    pipeline.translation_threads = 2;
    pipeline.initial_prompt = Some(livetrans_pipeline::ORIGINAL_WHISPER_PROMPT.to_owned());
    let mut session = LiveSessionConfig::new(
        pipeline,
        match source {
            super::AudioSource::System => AudioSource::System,
            super::AudioSource::Microphone => AudioSource::Microphone,
        },
    );
    if let Some(vad) = resolve_vad_config(
        root,
        std::env::var_os("LIVETRANS_VAD_ORT")
            .filter(|value| !value.is_empty())
            .map(PathBuf::from),
        std::env::var_os("LIVETRANS_VAD_MODEL")
            .filter(|value| !value.is_empty())
            .map(PathBuf::from),
    )? {
        session = session.with_silero_vad(vad);
    }
    if let Some(speaker) = resolve_speaker_config(
        root,
        std::env::var_os("LIVETRANS_SHERPA_LIB")
            .filter(|value| !value.is_empty())
            .map(PathBuf::from),
        std::env::var_os("LIVETRANS_SHERPA_ORT")
            .filter(|value| !value.is_empty())
            .map(PathBuf::from),
        std::env::var_os("LIVETRANS_SPEAKER_MODEL")
            .filter(|value| !value.is_empty())
            .map(PathBuf::from),
        // CAM++ extracts short windows. A separate multithreaded ORT pool
        // competes with ASR and translation between those windows.
        1,
    )? {
        session = session.with_speaker(speaker);
    }
    if session.pipeline.cpu_asr.is_some()
        && std::env::var("LIVETRANS_CT2_MEETING").map_or(packaged, |v| v == "1")
    {
        if packaged && model == RecognitionModel::Large && pinned_model().is_none() {
            let base =
                super::model_catalog::path(root, livetrans_core::WhisperModelId::Base.spec());
            if base.is_file() {
                session.pipeline.cpu_preview_model = Some(base);
            }
        }
        session
            .enable_ct2_meeting()
            .map_err(|err| err.to_string())?;
    }
    if let Some(gate) = &mut session.silero_vad {
        // Ten Silero windows leave time for a full endpoint decode and MT.
        // Preserve the 200 ms audio tail. If loopback callbacks stop entirely,
        // allow two more windows for delivery jitter on the wall clock.
        gate.vad.min_silence_ms = 320;
        session.streaming.endpoint_silence_ms = u64::from(gate.vad.min_silence_ms) + 64;
    }
    Ok(session)
}

/// Resolve the explicit Silero v6 gate inputs without borrowing another
/// workspace. Environment overrides are supplied by the caller for testability.
///
/// `Ok(None)` is the compatibility path: neither a model nor an ONNX Runtime
/// library was requested or found. When one side exists without the other this
/// is an error, not a silent downgrade to the energy gate.
pub fn resolve_vad_config(
    root: &Path,
    runtime_override: Option<PathBuf>,
    model_override: Option<PathBuf>,
) -> Result<Option<SileroVadPipelineConfig>, String> {
    let candidate_model = root.join("assets/silero_vad_v6.onnx");
    let model = model_override.or_else(|| candidate_model.is_file().then_some(candidate_model));

    let runtime_candidates = if cfg!(windows) {
        vec![
            root.join("onnxruntime.dll"),
            root.join("runtime/onnxruntime.dll"),
            root.join("runtime/venv/Lib/site-packages/onnxruntime/capi/onnxruntime.dll"),
        ]
    } else if cfg!(target_os = "macos") {
        vec![
            root.join("libonnxruntime.dylib"),
            root.join("runtime/libonnxruntime.dylib"),
        ]
    } else {
        vec![
            root.join("libonnxruntime.so"),
            root.join("runtime/libonnxruntime.so"),
        ]
    };
    let runtime = runtime_override.or_else(|| {
        runtime_candidates
            .into_iter()
            .find(|candidate| candidate.is_file())
    });

    match (runtime, model) {
        (None, None) => Ok(None),
        (Some(runtime_dll), Some(model_path)) => {
            if !runtime_dll.is_file() {
                return Err(format!(
                    "缺少 Silero VAD 的 ONNX Runtime：{}。请设置 LIVETRANS_VAD_ORT。",
                    runtime_dll.display()
                ));
            }
            if !model_path.is_file() {
                return Err(format!(
                    "缺少 Silero VAD 模型：{}。请放置 assets/silero_vad_v6.onnx 或设置 LIVETRANS_VAD_MODEL。",
                    model_path.display()
                ));
            }
            Ok(Some(SileroVadPipelineConfig {
                runtime_dll,
                model_path,
                intra_op_threads: 1,
                vad: VadConfig::default(),
            }))
        }
        (None, Some(model_path)) => Err(format!(
            "已找到 Silero VAD 模型但缺少 ONNX Runtime（{}）。请设置 LIVETRANS_VAD_ORT，不能在未提示的情况下退回能量门。",
            model_path.display()
        )),
        (Some(runtime_dll), None) => Err(format!(
            "已找到 ONNX Runtime（{}）但缺少 Silero VAD 模型。请放置 assets/silero_vad_v6.onnx 或设置 LIVETRANS_VAD_MODEL。",
            runtime_dll.display()
        )),
    }
}

/// Resolve the optional native CAM++ speaker tracker. A complete installation
/// enables anonymous speaker labels; an absent installation keeps the existing
/// single-speaker behaviour. Partial or explicitly configured-but-missing
/// resources are errors so the desktop never silently loses speaker tracking.
pub fn resolve_speaker_config(
    root: &Path,
    library_override: Option<PathBuf>,
    runtime_override: Option<PathBuf>,
    model_override: Option<PathBuf>,
    threads: u32,
) -> Result<Option<LiveSpeakerConfig>, String> {
    const MODEL_NAME: &str = "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx";
    let library_name = if cfg!(windows) {
        "sherpa-onnx-c-api.dll"
    } else if cfg!(target_os = "macos") {
        "libsherpa-onnx-c-api.dylib"
    } else {
        "libsherpa-onnx-c-api.so"
    };
    let runtime_name = if cfg!(windows) {
        "onnxruntime.dll"
    } else if cfg!(target_os = "macos") {
        "libonnxruntime.dylib"
    } else {
        "libonnxruntime.so"
    };
    let default_model = root.join("models/speaker").join(MODEL_NAME);
    let default_library = root.join("models/speaker").join(library_name);
    let explicit =
        library_override.is_some() || runtime_override.is_some() || model_override.is_some();
    let requested = explicit || default_model.is_file() || default_library.is_file();
    if !requested {
        return Ok(None);
    }

    let library_candidates = [
        root.join("models/speaker").join(library_name),
        root.join("runtime").join(library_name),
        root.join(library_name),
    ];
    let runtime_candidates = [
        root.join("models/speaker").join(runtime_name),
        root.join("runtime").join(runtime_name),
        root.join(runtime_name),
        root.join("runtime/venv/Lib/site-packages/onnxruntime/capi")
            .join(runtime_name),
    ];
    let library = library_override.or_else(|| {
        library_candidates
            .into_iter()
            .find(|candidate| candidate.is_file())
    });
    let runtime = runtime_override.or_else(|| {
        runtime_candidates
            .into_iter()
            .find(|candidate| candidate.is_file())
    });
    let model = model_override.or_else(|| default_model.is_file().then_some(default_model));

    let (Some(library), Some(runtime), Some(model)) = (library, runtime, model) else {
        return Err(format!(
            "说话人分析资源配置不完整。需要 sherpa-onnx 原生库、ONNX Runtime 与 CAM++ 模型 {}；请设置 LIVETRANS_SHERPA_LIB、LIVETRANS_SHERPA_ORT、LIVETRANS_SPEAKER_MODEL，不能在使用部分资源时静默退回无说话人模式。",
            MODEL_NAME
        ));
    };
    for (label, path) in [
        ("sherpa-onnx 原生库", &library),
        ("ONNX Runtime", &runtime),
        ("CAM++ 模型", &model),
    ] {
        if !path.is_file() {
            return Err(format!("缺少说话人分析资源（{label}）：{}", path.display()));
        }
    }
    Ok(Some(
        LiveSpeakerConfig::new(library, runtime, model).with_threads(threads.clamp(1, 4) as usize),
    ))
}

pub fn resource_root() -> PathBuf {
    std::env::var_os("LIVETRANS_RESOURCE_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            std::env::current_exe()
                .ok()
                .and_then(|p| p.parent().map(Path::to_path_buf))
                .unwrap_or_default()
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn silent_meter_keeps_the_clock_and_clears_every_old_bar() {
        let mut meter = MeterDisplay::default();
        assert!(!meter.changed(1920, 0));
        assert!(meter.changed(1920, 100));
        meter.sent(1920, 100);
        for i in 2..=8 {
            assert!(meter.changed(1920 * i, 0));
            meter.sent(1920 * i, 0);
        }
        assert!(!meter.changed(15999, 0));
        assert!(meter.changed(16000, 0));
        meter.sent(16000, 0);
        assert!(!meter.changed(17920, 0));
        assert!(meter.changed(17920, 123));
    }

    #[test]
    fn real_saved_native_srt_matches_original_history_contract() {
        let Some(path) = std::env::var_os("LIVETRANS_NATIVE_EXPORT_PATH") else {
            return;
        };
        let root =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../evidence/cpu-session-desktop");
        let store = livetrans_core::HistoryStore::new(root);
        let ids = store.sessions().unwrap();
        assert_eq!(ids.len(), 1, "isolated desktop session");
        let cues = store.read(ids[0]).unwrap();
        let expected =
            livetrans_core::export_captions(&cues, livetrans_core::CaptionMode::Translation, true);
        assert!(!expected.is_empty());
        let actual = std::fs::read(&path).unwrap();
        assert_eq!(
            actual,
            expected.as_bytes(),
            "native chosen path must contain exact original-format Chinese SRT"
        );
        let report = serde_json::json!({"passed":true,"sourcePath":PathBuf::from(path),"historyId":ids[0],"cues":cues.len(),"bytes":actual.len(),"format":"SRT","mode":"translation","scope":"real user-assisted native save; exact comparison with original history/export contract"});
        std::fs::write(
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../evidence/native-export-verified.json"),
            serde_json::to_vec_pretty(&report).unwrap(),
        )
        .unwrap();
    }
    #[test]
    fn dropping_a_service_drains_saturated_events_before_joining() {
        let root =
            std::env::temp_dir().join(format!("livetrans-service-drop-{}", std::process::id()));
        let id = 1_800_000_000_000_007;
        let store = livetrans_core::HistoryStore::new(&root);
        store
            .record(id, &[livetrans_core::Caption::new(0, 1, "x", "en", "")])
            .unwrap();
        let service = Service::spawn(cpui::Waker::new(|| {}));
        service.send(Command::ConfigureHistory(root, true)).unwrap();
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        for _ in 0..270 {
            while service.send(Command::ReadHistory(id)).is_err() {
                assert!(
                    std::time::Instant::now() < deadline,
                    "fixture producer stalled before queue saturation"
                );
                std::thread::yield_now();
            }
        }
        drop(service);
        store.clear().unwrap();
    }
    #[test]
    fn documents_service_reads_exports_deletes_and_joins_without_a_ui_event_loop() {
        let root =
            std::env::temp_dir().join(format!("livetrans-doc-service-{}", std::process::id()));
        let store = livetrans_core::HistoryStore::new(&root);
        let id = 1_800_000_000_000_005;
        store
            .record(
                id,
                &[livetrans_core::Caption::new(
                    100,
                    900,
                    "Hello.",
                    "en",
                    "你好。",
                )],
            )
            .unwrap();
        let service = Service::spawn(cpui::Waker::new(|| {}));
        service
            .send(Command::ConfigureHistory(root.clone(), true))
            .unwrap();
        assert!(
            matches!(service.events.recv_timeout(Duration::from_secs(5)).unwrap(),Event::HistoryList(ids) if ids==vec![id])
        );
        service.send(Command::ReadHistory(id)).unwrap();
        let Event::HistoryRead(read_id, cues) =
            service.events.recv_timeout(Duration::from_secs(5)).unwrap()
        else {
            panic!("read response")
        };
        assert_eq!(read_id, id);
        let text = livetrans_core::export_captions(&cues, livetrans_core::CaptionMode::Both, true);
        assert_eq!(text, "1\n00:00:00,100 --> 00:00:00,900\nHello.\n你好。");
        let output = root.join("LiveTrans.srt");
        service
            .send(Command::Export(output.clone(), text.clone()))
            .unwrap();
        assert!(matches!(
            service.events.recv_timeout(Duration::from_secs(5)).unwrap(),
            Event::Exported
        ));
        assert_eq!(std::fs::read_to_string(&output).unwrap(), text);
        service.send(Command::Clear).unwrap();
        assert!(matches!(
            service.events.recv_timeout(Duration::from_secs(5)).unwrap(),
            Event::Live(LiveEvent::ResultsCleared)
        ));
        assert_eq!(
            store.sessions().unwrap(),
            vec![id],
            "clearing idle subtitles preserves saved history"
        );
        service.send(Command::DeleteHistory(id)).unwrap();
        assert!(
            matches!(service.events.recv_timeout(Duration::from_secs(5)).unwrap(),Event::HistoryList(ids) if ids.is_empty())
        );
        service.send(Command::Shutdown).unwrap();
        assert!(matches!(
            service.events.recv_timeout(Duration::from_secs(5)).unwrap(),
            Event::Closed
        ));
        drop(service);
        assert!(
            output.is_file(),
            "history deletion must preserve exported files"
        );
        std::fs::remove_file(output).unwrap();
    }
    #[test]
    fn real_desktop_service_routes_live_audio_pause_resume_and_stop() {
        if std::env::var("LIVETRANS_RUN_DESKTOP_SERVICE").as_deref() != Ok("1") {
            return;
        }
        let root = PathBuf::from(
            std::env::var_os("LIVETRANS_RESOURCE_ROOT").expect("explicit model root"),
        );
        let workers =
            PathBuf::from(std::env::var_os("LIVETRANS_WORKER_DIR").expect("explicit worker root"));
        let service = Service::spawn(cpui::Waker::new(|| {}));
        let mut config = config(
            &root,
            &workers,
            RecognitionModel::Base,
            super::super::AudioSource::System,
            4,
            Backend::Vulkan,
        )
        .unwrap();
        let force_gpu_failure = std::env::var("LIVETRANS_TEST_GPU_FAILURE").as_deref() == Ok("1");
        let expect_ct2 = std::env::var("LIVETRANS_EXPECT_CT2").as_deref() == Ok("1");
        assert!(
            !(force_gpu_failure && expect_ct2),
            "CT2 is a separate explicit CPU runtime, not a GPU-failure fallback"
        );
        assert_eq!(
            config.pipeline.cpu_asr.is_some(),
            expect_ct2,
            "LIVETRANS_EXPECT_CT2 must match the runtime selected by config()"
        );
        if force_gpu_failure {
            config.pipeline.asr_library = config
                .pipeline
                .asr_library
                .with_file_name("livetrans-test-missing-vulkan.dll");
        }
        let recording_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../evidence")
            .join(format!(
                "live-documents-{}-{}",
                if force_gpu_failure { "cpu" } else { "gpu" },
                std::process::id()
            ));
        service
            .send(Command::ConfigureHistory(recording_root.clone(), true))
            .unwrap();
        let restart_config = config.clone();
        service
            .send(Command::Start(Box::new(development_plan(config))))
            .unwrap();
        let started = std::time::Instant::now();
        let mut captions = Vec::new();
        let mut paused = false;
        let mut pause_requested = false;
        let mut resumed = false;
        let mut microphone_seen = false;
        let mut system_restored = false;
        let mut actual_backend = None;
        let mut stop_sent = false;
        let mut stopped = false;
        let mut cleared = false;
        let mut post_clear_finals = 0usize;
        let mut speaker_events = Vec::new();
        while started.elapsed() < Duration::from_secs(150) {
            if started.elapsed() > Duration::from_secs(25)
                && system_restored
                && resumed
                && post_clear_finals > 0
                && !stop_sent
            {
                service.send(Command::Stop).unwrap();
                stop_sent = true;
            }
            match service.events.recv_timeout(Duration::from_secs(1)) {
                Ok(Event::Live(LiveEvent::Update(update))) => {
                    eprintln!(
                        "desktop gate: {} ms, decode={} ms, finals={}",
                        started.elapsed().as_millis(),
                        update.asr_decode_ms,
                        update.captions.len()
                    );
                    for caption in &update.captions {
                        eprintln!(
                            "desktop gate caption: {} => {:?}",
                            caption.source, caption.translation
                        );
                    }
                    let new_finals = update.captions.len();
                    captions.extend(update.captions);
                    if cleared {
                        post_clear_finals += new_finals;
                    }
                    if new_finals > 0 && !pause_requested {
                        service.send(Command::Pause).unwrap();
                        pause_requested = true;
                    }
                }
                Ok(Event::Live(LiveEvent::Speaker(update))) => {
                    eprintln!(
                        "desktop gate speaker: S{} initial={} score={:.3} boundary={} ms",
                        update.speaker_id + 1,
                        update.initial,
                        update.score,
                        update.boundary_ms
                    );
                    speaker_events.push(update);
                }
                Ok(Event::Live(LiveEvent::StreamState {
                    state: livetrans_audio::CaptureRunState::Paused,
                    ..
                })) => {
                    eprintln!(
                        "desktop gate: paused at {} ms",
                        started.elapsed().as_millis()
                    );
                    paused = true;
                    service.send(Command::Clear).unwrap();
                }
                Ok(Event::Live(LiveEvent::ResultsCleared)) => {
                    cleared = true;
                    service.send(Command::Resume).unwrap();
                }
                Ok(Event::Live(LiveEvent::StreamState {
                    state: livetrans_audio::CaptureRunState::Running,
                    ..
                })) if paused && !resumed => {
                    eprintln!(
                        "desktop gate: resumed at {} ms",
                        started.elapsed().as_millis()
                    );
                    resumed = true;
                    service
                        .send(Command::Source(AudioSource::Microphone))
                        .unwrap();
                }
                Ok(Event::Live(LiveEvent::StreamStarted { descriptor, .. })) => {
                    eprintln!(
                        "desktop gate: source {:?} at {} ms",
                        descriptor.source,
                        started.elapsed().as_millis()
                    );
                    match descriptor.source {
                        AudioSource::Microphone => {
                            microphone_seen = true;
                            service.send(Command::Source(AudioSource::System)).unwrap();
                        }
                        AudioSource::System if microphone_seen => system_restored = true,
                        _ => {}
                    }
                }
                Ok(Event::Started(backend)) => {
                    eprintln!(
                        "desktop gate: ready backend={backend:?} at {} ms",
                        started.elapsed().as_millis()
                    );
                    actual_backend = Some(backend);
                }
                Ok(Event::Live(LiveEvent::Stopped { .. })) => {
                    stopped = true;
                    break;
                }
                Ok(Event::Error(error)) => panic!("service failed: {error}"),
                Ok(Event::Live(LiveEvent::Error { stage, message })) => {
                    panic!("{stage}: {message}")
                }
                _ => {}
            }
        }
        assert!(
            paused && resumed && stopped,
            "real lifecycle incomplete: paused={paused}, resumed={resumed}, stopped={stopped}"
        );
        assert!(
            microphone_seen && system_restored,
            "real source switch incomplete"
        );
        assert!(cleared, "clear barrier missing");
        assert_eq!(
            actual_backend,
            Some(if force_gpu_failure || expect_ct2 {
                Backend::Cpu
            } else {
                Backend::Vulkan
            })
        );
        assert!(
            captions
                .iter()
                .any(|c| c.source.to_lowercase().contains("good morning")),
            "reference playback not recognized"
        );
        assert!(
            captions.iter().any(|c| c
                .translation
                .as_ref()
                .is_some_and(|t| t.chars().any(|v| ('\u{4e00}'..='\u{9fff}').contains(&v)))),
            "real Chinese translation missing"
        );
        if std::env::var("LIVETRANS_EXPECT_SPEAKER").as_deref() == Ok("1") {
            assert!(
                !speaker_events.is_empty(),
                "real CAM++ speaker analysis produced no events"
            );
            assert!(
                captions.iter().any(|c| c.speaker_id.is_some()),
                "speaker events were not attached to live captions"
            );
        }
        service.send(Command::ListHistory).unwrap();
        let Event::HistoryList(ids) = service
            .events
            .recv_timeout(Duration::from_secs(10))
            .unwrap()
        else {
            panic!("history list missing")
        };
        assert_eq!(ids.len(), 1, "one nonempty session recorded at stop");
        service.send(Command::ReadHistory(ids[0])).unwrap();
        let Event::HistoryRead(_, saved) = service
            .events
            .recv_timeout(Duration::from_secs(10))
            .unwrap()
        else {
            panic!("history read missing")
        };
        assert!(!saved.is_empty());
        assert!(
            saved
                .iter()
                .all(|c| c.end >= c.start && !c.source.is_empty())
        );
        for (mode, srt, name) in [
            (livetrans_core::CaptionMode::Both, false, "LiveTrans.txt"),
            (
                livetrans_core::CaptionMode::Translation,
                true,
                "LiveTrans.srt",
            ),
        ] {
            let text = livetrans_core::export_captions(&saved, mode, srt);
            assert!(!text.is_empty());
            let path = recording_root.join(name);
            service
                .send(Command::Export(path.clone(), text.clone()))
                .unwrap();
            assert!(matches!(
                service
                    .events
                    .recv_timeout(Duration::from_secs(10))
                    .unwrap(),
                Event::Exported
            ));
            assert_eq!(std::fs::read_to_string(path).unwrap(), text);
        }
        // Quit with a newly active session, not only an idle service. Closed
        // follows the final Stopped event and joining both inference workers.
        service
            .send(Command::Start(Box::new(development_plan(restart_config))))
            .unwrap();
        let exit_deadline = std::time::Instant::now() + Duration::from_secs(60);
        let mut exiting = false;
        let mut closed = false;
        let mut exit_stopped = false;
        while std::time::Instant::now() < exit_deadline {
            match service.events.recv_timeout(Duration::from_secs(1)) {
                Ok(Event::Started(_)) => {
                    service.send(Command::Shutdown).unwrap();
                    exiting = true;
                }
                Ok(Event::Live(LiveEvent::Stopped { .. })) => exit_stopped = true,
                Ok(Event::Closed) => {
                    closed = true;
                    break;
                }
                Ok(Event::Error(e)) => panic!("active shutdown: {e}"),
                _ => {}
            }
        }
        assert!(
            exiting && closed && exit_stopped,
            "active shutdown incomplete"
        );
        drop(service);
        let asr_runtime = if expect_ct2 {
            "ctranslate2-cpu"
        } else if force_gpu_failure {
            "whisper.cpp-cpu-fallback"
        } else {
            "whisper.cpp-vulkan"
        };
        let report = serde_json::json!({"passed":true,"backend":actual_backend,"asrRuntime":asr_runtime,"forcedGpuFailure":force_gpu_failure,"ct2Expected":expect_ct2,"microphoneSeen":microphone_seen,"systemRestored":system_restored,"paused":paused,"resumed":resumed,"stopped":stopped,"cleared":cleared,"speakerEvents":speaker_events,"historyId":ids[0],"historyCues":saved.iter().map(livetrans_core::Caption::to_json).collect::<Vec<_>>(),"exportRoot":recording_root,"activeShutdownClosed":closed,"captions":captions,"wallMs":started.elapsed().as_millis(),"scope":"real desktop service and WASAPI/ASR/translation/history/export/shutdown, not native CPUI window interaction"});
        let filename = if expect_ct2 {
            "desktop-service-ct2-ggml-real.json"
        } else if force_gpu_failure {
            "desktop-service-cpu-fallback-real.json"
        } else {
            "desktop-service-real.json"
        };
        let output = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../evidence")
            .join(filename);
        std::fs::write(output, serde_json::to_vec_pretty(&report).unwrap()).unwrap();
    }
    #[test]
    fn automatic_backend_uses_gpu_then_ct2_for_the_same_model() {
        let Some(root) = std::env::var_os("LIVETRANS_TEST_CT2_ROOT") else {
            return;
        };
        let root = PathBuf::from(root);
        for model in [RecognitionModel::Base, RecognitionModel::Large] {
            let make = || plan(&root, &root, model, super::super::AudioSource::System, 4).unwrap();
            let mut order = Vec::new();
            let model_path = make().primary.pipeline.asr_model;
            let (_, backend) = make()
                .run(|cfg| {
                    order.push(cfg.pipeline.backend);
                    assert_eq!(cfg.pipeline.asr_model, model_path);
                    if cfg.pipeline.backend == Backend::Vulkan {
                        return Err("no device".into());
                    }
                    assert!(cfg.streaming.ct2_meeting && cfg.pipeline.cpu_asr.is_some());
                    Ok(())
                })
                .unwrap();
            assert_eq!(order, [Backend::Vulkan, Backend::Cpu]);
            assert_eq!(backend, Backend::Cpu);
            let (_, backend) = make().run(|_| Ok(())).unwrap();
            assert_eq!(backend, Backend::Vulkan);
        }
    }

    #[test]
    fn configured_ct2_desktop_uses_selected_model() {
        let Some(root) = std::env::var_os("LIVETRANS_TEST_CT2_ROOT") else {
            return;
        };
        let root = PathBuf::from(root);
        let workers = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/release");
        for (model, name) in [
            (RecognitionModel::Base, "ggml-base.bin"),
            (RecognitionModel::Large, "ggml-large-v3-turbo.bin"),
        ] {
            let session = config(
                &root,
                &workers,
                model,
                super::super::AudioSource::System,
                4,
                Backend::Cpu,
            )
            .unwrap();
            assert_eq!(session.pipeline.backend, Backend::Cpu);
            assert_eq!(session.speaker.as_ref().unwrap().threads, 1);
            assert_eq!(session.pipeline.asr_threads, 4);
            assert_eq!(session.pipeline.translation_threads, 2);
            let vad = &session.silero_vad.as_ref().unwrap().vad;
            assert_eq!(vad.min_silence_ms, 320);
            assert_eq!(vad.pad_ms, 200);
            assert_eq!(session.streaming.endpoint_silence_ms, 384);
            if portable(&root) && pinned_model().is_none() {
                assert_eq!(
                    session.pipeline.cpu_preview_model.is_some(),
                    model == RecognitionModel::Large
                );
            }
            let expected = root.join("models").join(model.full_name()).join(name);
            assert_eq!(
                session.pipeline.cpu_asr.unwrap().model_source,
                livetrans_pipeline::CpuAsrModelSource::SharedGgml(expected.clone())
            );
            eprintln!("CT2 {model:?} {}", expected.display());
        }
    }

    #[test]
    fn missing_resources_are_explicit_without_workspace_fallback() {
        let root = std::env::temp_dir().join(format!("livetrans-missing-{}", std::process::id()));
        let error = config(
            &root,
            &root,
            RecognitionModel::Base,
            super::super::AudioSource::System,
            4,
            Backend::Vulkan,
        )
        .expect_err("missing resources must fail");
        assert!(error.contains("livetrans-whisper-worker"));
    }

    #[test]
    fn vad_resolution_is_opt_in_and_rejects_incomplete_resources() {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "livetrans-vad-resolve-{}-{unique}",
            std::process::id()
        ));
        assert!(
            resolve_vad_config(&root, None, None).unwrap().is_none(),
            "no VAD resources keeps the established energy gate"
        );

        let model = root.join("assets/silero_vad_v6.onnx");
        let runtime = if cfg!(windows) {
            root.join("runtime/onnxruntime.dll")
        } else if cfg!(target_os = "macos") {
            root.join("runtime/libonnxruntime.dylib")
        } else {
            root.join("runtime/libonnxruntime.so")
        };
        std::fs::create_dir_all(model.parent().unwrap()).unwrap();
        std::fs::write(&model, b"stub model for path resolution").unwrap();
        let partial = resolve_vad_config(&root, None, None).unwrap_err();
        assert!(
            partial.contains("ONNX Runtime") && partial.contains("LIVETRANS_VAD_ORT"),
            "a model without runtime must not silently downgrade: {partial}"
        );

        std::fs::create_dir_all(runtime.parent().unwrap()).unwrap();
        std::fs::write(&runtime, b"stub runtime for path resolution").unwrap();
        let resolved = resolve_vad_config(&root, None, None)
            .unwrap()
            .expect("both resources present enables Silero");
        assert_eq!(resolved.runtime_dll, runtime);
        assert_eq!(resolved.model_path, model);
        assert_eq!(resolved.intra_op_threads, 1);

        let missing = root.join("explicit-missing-onnxruntime.dll");
        let error = resolve_vad_config(&root, Some(missing.clone()), None).unwrap_err();
        assert!(
            error.contains("ONNX Runtime") && error.contains(&missing.display().to_string()),
            "explicit missing override must fail explicitly: {error}"
        );
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn speaker_resolution_is_opt_in_and_rejects_incomplete_resources() {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "livetrans-speaker-resolve-{}-{unique}",
            std::process::id()
        ));
        assert!(
            resolve_speaker_config(&root, None, None, None, 4)
                .unwrap()
                .is_none(),
            "nothing installed keeps the established one-speaker mode"
        );
        let directory = root.join("models/speaker");
        let library = directory.join(if cfg!(windows) {
            "sherpa-onnx-c-api.dll"
        } else if cfg!(target_os = "macos") {
            "libsherpa-onnx-c-api.dylib"
        } else {
            "libsherpa-onnx-c-api.so"
        });
        let runtime = directory.join(if cfg!(windows) {
            "onnxruntime.dll"
        } else if cfg!(target_os = "macos") {
            "libonnxruntime.dylib"
        } else {
            "libonnxruntime.so"
        });
        let model = directory.join("3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx");
        std::fs::create_dir_all(&directory).unwrap();
        std::fs::write(&model, b"stub CAM++ for path resolution").unwrap();
        let partial = resolve_speaker_config(&root, None, None, None, 4).unwrap_err();
        assert!(
            partial.contains("LIVETRANS_SHERPA_LIB")
                && partial.contains("不能在使用部分资源时静默"),
            "a model without native libraries must fail explicitly: {partial}"
        );
        std::fs::write(&library, b"stub sherpa library").unwrap();
        let still_partial = resolve_speaker_config(&root, None, None, None, 4).unwrap_err();
        assert!(still_partial.contains("ONNX Runtime"));
        std::fs::write(&runtime, b"stub runtime").unwrap();
        let resolved = resolve_speaker_config(&root, None, None, None, 8)
            .unwrap()
            .expect("complete native speaker resources");
        assert_eq!(resolved.library_path, library);
        assert_eq!(resolved.onnxruntime_path, runtime);
        assert_eq!(resolved.model_path, model);
        assert_eq!(
            resolved.threads, 4,
            "thread count matches the original clamp"
        );

        let missing = root.join("explicit-missing-sherpa.dll");
        let error =
            resolve_speaker_config(&root, Some(missing.clone()), None, None, 4).unwrap_err();
        assert!(error.contains(&missing.display().to_string()));
        std::fs::remove_dir_all(root).unwrap();
    }
}
