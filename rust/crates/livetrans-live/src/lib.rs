//! Continuous audio-to-caption session boundary.
//!
//! `LiveSession` owns one `AudioRuntime` and one `IncrementalCaptionPipeline`
//! on a dedicated Rust thread. Capture events are translated into a bounded
//! UI-facing event stream; commands are serialized. This is the first bridge
//! between the verified audio and inference boundaries. Callers can opt into
//! the Rust-owned Silero v6 gate through [`LiveSessionConfig::silero_vad`];
//! the energy gate remains the compatibility default.

mod subtitles;
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fmt;
use std::fs::File;
use std::io::Write;
use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender, SyncSender, TryRecvError};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};
use subtitles::LiveTranslator;

use livetrans_audio::{
    AudioEvent, AudioRuntime, AudioSource, CaptureDescriptor, CaptureRunState,
    DEFAULT_CAPACITY_SAMPLES, DEFAULT_EVENT_CAPACITY, DEFAULT_POLL_INTERVAL, RuntimeMetrics,
};
use livetrans_pipeline::{
    IncrementalCaptionPipeline, PipelineConfig, ProcessedCaption, SileroVadPipelineConfig,
    StreamingConfig, StreamingMetrics, StreamingUpdate, TranslationStatus,
};
use livetrans_speaker::{SpeakerChange, SpeakerDiarizer, SpeakerDiarizerConfig, SpeakerEmbedder};
use serde::Serialize;

pub const DEFAULT_LIVE_EVENT_CAPACITY: usize = 512;
pub const DEFAULT_TICK_INTERVAL_MS: u64 = 25;
const COMMAND_TIMEOUT: Duration = Duration::from_secs(60);

/// Serializable final caption delivered to the UI/state layer.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct LiveCaption {
    pub id: u64,
    pub start_ms: i64,
    pub end_ms: i64,
    pub source: String,
    pub translation: Option<String>,
    pub translation_error: Option<String>,
    pub translation_cached: bool,
    pub no_speech_probability: Option<f64>,
    pub avg_log_probability: Option<f64>,
    /// Anonymous session-local speaker index resolved from the diarizer history.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub speaker_id: Option<usize>,
}

impl From<ProcessedCaption> for LiveCaption {
    fn from(value: ProcessedCaption) -> Self {
        let translation = value
            .translation
            .as_ref()
            .map(|output| output.text.trim())
            .filter(|text| !text.is_empty())
            .map(str::to_owned);
        Self {
            id: value.id,
            start_ms: value.caption.start,
            end_ms: value.caption.end,
            source: value.caption.source,
            translation,
            translation_error: value.translation_error,
            translation_cached: value.translation_cached,
            no_speech_probability: value.no_speech_probability,
            avg_log_probability: value.avg_log_probability,
            speaker_id: None,
        }
    }
}

/// Live delivery pairs the current unfinished line with its translation.
/// Confirmed captions and their same-ID patches travel separately.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct LiveUpdate {
    pub stream_id: u64,
    pub transcript: String,
    pub partial: String,
    /// Provisionally translated unfinished preview, filled in place by the
    /// asynchronous translation owner. `partial_revision` advances whenever
    /// the preview text changes or is retracted; consumers discard answers for
    /// older revisions.
    pub partial_translation: String,
    pub partial_translation_status: TranslationStatus,
    pub partial_revision: u64,
    /// Audio-time window of the unfinished preview. It uses the finalized
    /// caption timeline, so the UI can show a real clock while the draft is
    /// still changing instead of a placeholder at zero.
    pub partial_start_ms: i64,
    pub partial_end_ms: i64,
    pub decoded: bool,
    pub asr_decode_ms: u64,
    pub buffered_audio_ms: f64,
    /// Cumulative audio captured since the session started, in milliseconds
    /// (16 kHz mono samples / 16). Dart exposes the same clock as
    /// `live.stats.capturedMs` and `Session._changed` hands it to
    /// `captions.scheduler.updateAudioClock(...)`. Lanes without metrics (test
    /// doubles) report 0, matching a fresh scheduler clock.
    pub captured_audio_ms: f64,
    pub captions: Vec<LiveCaption>,
    /// Speaker active at the partial update, matching the original live state.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub current_speaker_id: Option<usize>,
}

impl From<StreamingUpdate> for LiveUpdate {
    fn from(value: StreamingUpdate) -> Self {
        Self {
            stream_id: value.stream_id,
            transcript: value.transcript,
            partial: value.partial,
            partial_translation: value.partial_translation,
            partial_translation_status: value.partial_translation_status,
            partial_revision: value.partial_revision,
            partial_start_ms: value.partial_start_ms,
            partial_end_ms: value.partial_end_ms,
            decoded: value.decoded,
            asr_decode_ms: value.asr_decode_ms,
            buffered_audio_ms: value.buffered_audio_ms,
            captured_audio_ms: 0.0,
            // Revisions keep the original caption id; CPUI upserts by that id.
            // Treating them as ordinary caption entries makes an asynchronously
            // arriving translation flow through the same live state/UI path.
            captions: value
                .captions
                .into_iter()
                .chain(value.revised_captions)
                .map(LiveCaption::from)
                .collect(),
            current_speaker_id: None,
        }
    }
}

/// Serializable speaker decision on the live event stream. Identifiers are
/// zero-based and anonymous within one session (`S1` in the original UI).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct LiveSpeakerUpdate {
    pub stream_id: u64,
    pub initial: bool,
    pub speaker_id: usize,
    pub previous_speaker_id: Option<usize>,
    pub score: f64,
    pub boundary_sample: i64,
    pub boundary_ms: i64,
    pub window_end_sample: i64,
    pub window_end_ms: i64,
}

impl LiveSpeakerUpdate {
    fn from_change(stream_id: u64, change: SpeakerChange) -> Self {
        Self {
            stream_id,
            initial: change.initial,
            speaker_id: change.speaker_id,
            previous_speaker_id: change.previous_speaker_id,
            score: change.score,
            boundary_sample: change.boundary_sample,
            boundary_ms: change.boundary_sample / 16,
            window_end_sample: change.window_end_sample,
            window_end_ms: change.window_end_sample / 16,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum LiveEvent {
    /// Ordered barrier: earlier queued results have been consumed before this.
    ResultsCleared,
    StreamStarted {
        stream_id: u64,
        descriptor: CaptureDescriptor,
    },
    StreamState {
        stream_id: u64,
        state: CaptureRunState,
    },
    Speaker(LiveSpeakerUpdate),
    Update(LiveUpdate),
    AudioGap {
        stream_id: u64,
        expected_sample: u64,
        actual_sample: u64,
        missing_samples: u64,
    },
    Error {
        stage: String,
        message: String,
    },
    Stopped {
        reason: String,
    },
}

/// Explicit opt-in for the Rust-owned CAM++ diarizer. Native sherpa-onnx and
/// its matching ONNX Runtime remain supplied resources, just like the other
/// mature inference engines used at the Rust boundary.
#[derive(Debug, Clone)]
pub struct LiveSpeakerConfig {
    pub library_path: PathBuf,
    pub onnxruntime_path: PathBuf,
    pub model_path: PathBuf,
    pub threads: usize,
    pub diarizer: SpeakerDiarizerConfig,
}

impl LiveSpeakerConfig {
    pub fn new(
        library_path: impl Into<PathBuf>,
        onnxruntime_path: impl Into<PathBuf>,
        model_path: impl Into<PathBuf>,
    ) -> Self {
        Self {
            library_path: library_path.into(),
            onnxruntime_path: onnxruntime_path.into(),
            model_path: model_path.into(),
            threads: 1,
            diarizer: SpeakerDiarizerConfig::default(),
        }
    }

    pub fn with_threads(mut self, threads: usize) -> Self {
        self.threads = threads;
        self
    }

    pub fn with_diarizer(mut self, diarizer: SpeakerDiarizerConfig) -> Self {
        self.diarizer = diarizer;
        self
    }
}

/// Configuration for one resident audio + recognition + translation session.
#[derive(Debug, Clone)]
pub struct LiveSessionConfig {
    pub pipeline: PipelineConfig,
    pub streaming: StreamingConfig,
    /// Optional Rust-owned Silero v6 speech gate. `None` preserves the
    /// established energy-gated lane; callers with explicit runtime/model
    /// resources opt in through [`Self::with_silero_vad`].
    pub silero_vad: Option<SileroVadPipelineConfig>,
    /// Optional Rust-owned CAM++ speaker tracker on the same contiguous PCM.
    /// `None` keeps the original lightweight session without speaker work.
    pub speaker: Option<LiveSpeakerConfig>,
    pub source: AudioSource,
    /// Diagnostic-only capture tap. When set, the live worker appends every
    /// captured stream as raw little-endian f32 (16 kHz mono) plus a JSONL
    /// index of chunk offsets and wall-clock times. This is the exact PCM the
    /// session machine sees and is never read by production code.
    pub pcm_dump_dir: Option<PathBuf>,
    pub capture_capacity_samples: usize,
    pub audio_event_capacity: usize,
    pub live_event_capacity: usize,
    pub poll_interval: Duration,
    pub tick_interval_ms: u64,
}

impl LiveSessionConfig {
    pub fn new(pipeline: PipelineConfig, source: AudioSource) -> Self {
        Self {
            pipeline,
            streaming: StreamingConfig::default(),
            silero_vad: None,
            speaker: None,
            source,
            pcm_dump_dir: None,
            capture_capacity_samples: DEFAULT_CAPACITY_SAMPLES,
            audio_event_capacity: DEFAULT_EVENT_CAPACITY,
            live_event_capacity: DEFAULT_LIVE_EVENT_CAPACITY,
            poll_interval: DEFAULT_POLL_INTERVAL,
            tick_interval_ms: DEFAULT_TICK_INTERVAL_MS,
        }
    }

    /// Tune an explicitly selected CT2 + Silero session for quiet, conversational
    /// audio. Apply after attaching the VAD and optional CAM++ tracker.
    pub fn enable_ct2_meeting(&mut self) -> Result<(), LiveSessionError> {
        if self.pipeline.cpu_asr.is_none() {
            return Err(LiveSessionError::InvalidConfiguration(
                "CT2 meeting mode requires the CT2 CPU backend".into(),
            ));
        }
        let gate = self.silero_vad.as_mut().ok_or_else(|| {
            LiveSessionError::InvalidConfiguration("CT2 meeting mode requires Silero VAD".into())
        })?;
        gate.vad.threshold = 0.30;
        gate.vad.negative_threshold = None;
        gate.vad.min_silence_ms = 600;
        gate.vad.pre_roll_ms = Some(300);
        self.pipeline
            .initial_prompt
            .get_or_insert_with(|| livetrans_pipeline::ORIGINAL_WHISPER_PROMPT.to_owned());
        self.streaming.ct2_meeting = true;
        if let Some(speaker) = self.speaker.as_mut() {
            speaker.diarizer.threshold = Self::MEETING_SPEAKER_THRESHOLD;
        }
        Ok(())
    }

    /// Reuse identities across short and acoustically different voice windows.
    pub const MEETING_SPEAKER_THRESHOLD: f64 = 0.30;

    /// Use the verified Silero v6 gate instead of the energy threshold.
    pub fn with_silero_vad(mut self, vad: SileroVadPipelineConfig) -> Self {
        self.silero_vad = Some(vad);
        self
    }

    /// Enable anonymous speaker tracking with an explicitly supplied native
    /// CAM++ model/runtime pair.
    pub fn with_speaker(mut self, speaker: LiveSpeakerConfig) -> Self {
        self.speaker = Some(speaker);
        self
    }
}

#[derive(Debug)]
pub enum LiveSessionError {
    InvalidConfiguration(String),
    Start(String),
    WorkerThread,
    CommandTimeout(&'static str),
    EventChannelClosed,
    CommandRejected(String),
}

impl fmt::Display for LiveSessionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfiguration(reason) => {
                write!(formatter, "invalid live session configuration: {reason}")
            }
            Self::Start(message) => formatter.write_str(message),
            Self::WorkerThread => formatter.write_str("live session worker thread is unavailable"),
            Self::CommandTimeout(command) => {
                write!(formatter, "{command} timed out waiting for live session")
            }
            Self::EventChannelClosed => formatter.write_str("live session event channel is closed"),
            Self::CommandRejected(message) => formatter.write_str(message),
        }
    }
}

impl std::error::Error for LiveSessionError {}

/// Handle to one live session thread. Drop performs a blocking graceful stop.
pub struct LiveSession {
    commands: Sender<LiveCommand>,
    events: Receiver<LiveEvent>,
    worker: Option<JoinHandle<()>>,
    deferred: RefCell<VecDeque<LiveEvent>>,
    streaming_metrics: Arc<Mutex<StreamingMetrics>>,
}

/// A loaded caption pipeline whose worker is parked before audio capture.
/// The activation sender must be dropped before the session joins its worker.
pub struct PreparedSession {
    activate: Sender<AudioSource>,
    ready: Receiver<Result<(), String>>,
    session: LiveSession,
}

impl PreparedSession {
    /// Start capture on the current source, which may have changed since loading.
    pub fn activate(self, source: AudioSource) -> Result<LiveSession, LiveSessionError> {
        self.activate
            .send(source)
            .map_err(|_| LiveSessionError::WorkerThread)?;
        self.ready
            .recv()
            .map_err(|_| LiveSessionError::WorkerThread)?
            .map_err(LiveSessionError::Start)?;
        Ok(self.session)
    }
}

enum LiveCommand {
    Clear,
    Pause(SyncSender<std::result::Result<(), String>>),
    Resume(SyncSender<std::result::Result<(), String>>),
    Switch {
        source: AudioSource,
        ack: SyncSender<std::result::Result<(), String>>,
    },
    Stop,
}

impl LiveSession {
    /// A snapshot of the pipeline's cumulative counters for this session.
    ///
    /// A single blocking decode can cross several periodic/endpoint checks
    /// before the worker returns a visible update. The counters therefore
    /// report actual decode work, not only the last decode recorded in the
    /// most recent `LiveUpdate`.
    pub fn streaming_metrics(&self) -> StreamingMetrics {
        self.streaming_metrics
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    /// Clear displayed/session results while retaining the current ASR utterance.
    pub fn request_clear(&self) -> Result<(), LiveSessionError> {
        self.commands
            .send(LiveCommand::Clear)
            .map_err(|_| LiveSessionError::WorkerThread)
    }
    /// Enqueue commands without blocking a desktop service's event-draining loop.
    pub fn request_pause(&self) -> Result<(), LiveSessionError> {
        let (ack, _) = mpsc::sync_channel(1);
        self.commands
            .send(LiveCommand::Pause(ack))
            .map_err(|_| LiveSessionError::WorkerThread)
    }
    pub fn request_resume(&self) -> Result<(), LiveSessionError> {
        let (ack, _) = mpsc::sync_channel(1);
        self.commands
            .send(LiveCommand::Resume(ack))
            .map_err(|_| LiveSessionError::WorkerThread)
    }
    pub fn request_source(&self, source: AudioSource) -> Result<(), LiveSessionError> {
        let (ack, _) = mpsc::sync_channel(1);
        self.commands
            .send(LiveCommand::Switch { source, ack })
            .map_err(|_| LiveSessionError::WorkerThread)
    }
    pub fn request_stop(&self) -> Result<(), LiveSessionError> {
        self.commands
            .send(LiveCommand::Stop)
            .map_err(|_| LiveSessionError::WorkerThread)
    }
    fn validate(config: &LiveSessionConfig) -> Result<(), LiveSessionError> {
        if config.capture_capacity_samples == 0
            || config.audio_event_capacity == 0
            || config.live_event_capacity == 0
            || config.poll_interval.is_zero()
            || config.tick_interval_ms == 0
        {
            return Err(LiveSessionError::InvalidConfiguration(
                "capacities, poll interval and tick interval must be positive".into(),
            ));
        }
        if let Some(speaker) = &config.speaker {
            let errors = speaker.diarizer.validate();
            if !errors.is_empty() {
                return Err(LiveSessionError::InvalidConfiguration(format!(
                    "invalid speaker diarizer configuration: {}",
                    errors.join("; ")
                )));
            }
        }
        Ok(())
    }

    pub fn start(config: LiveSessionConfig) -> Result<Self, LiveSessionError> {
        let source = config.source;
        Self::prepare(config)?.activate(source)
    }

    /// Initialize all native workers on their owning thread, without starting WASAPI.
    pub fn prepare(mut config: LiveSessionConfig) -> Result<PreparedSession, LiveSessionError> {
        Self::validate(&config)?;
        let (activate, request) = mpsc::channel();
        let (commands, command_rx) = mpsc::channel();
        let (event_tx, event_rx) = mpsc::sync_channel(config.live_event_capacity);
        let (ready_tx, ready_rx) = mpsc::sync_channel(1);
        let streaming_metrics = Arc::new(Mutex::new(StreamingMetrics::default()));
        let worker_metrics = Arc::clone(&streaming_metrics);
        let worker = thread::Builder::new()
            .name("livetrans-live-session".into())
            .spawn(move || {
                let machine = match start_machine(&config) {
                    Ok(parts) => parts,
                    Err(error) => {
                        let _ = ready_tx.send(Err(error));
                        return;
                    }
                };
                let _ = ready_tx.send(Ok(()));
                let Ok(source) = request.recv() else {
                    let (machine, translator) = machine;
                    drop(translator);
                    let _ = machine.lane.shutdown();
                    return;
                };
                config.source = source;
                run_worker(
                    config,
                    command_rx,
                    event_tx,
                    ready_tx,
                    worker_metrics,
                    machine,
                )
            })
            .map_err(|error| LiveSessionError::Start(format!("spawn live session: {error}")))?;
        match ready_rx.recv() {
            Ok(Ok(())) => Ok(PreparedSession {
                activate,
                ready: ready_rx,
                session: Self {
                    commands,
                    events: event_rx,
                    worker: Some(worker),
                    deferred: RefCell::new(VecDeque::new()),
                    streaming_metrics,
                },
            }),
            Ok(Err(message)) => {
                let _ = worker.join();
                Err(LiveSessionError::Start(message))
            }
            Err(_) => {
                let _ = worker.join();
                Err(LiveSessionError::WorkerThread)
            }
        }
    }

    pub fn try_recv(&self) -> std::result::Result<LiveEvent, TryRecvError> {
        if let Some(event) = self.deferred.borrow_mut().pop_front() {
            return Ok(event);
        }
        self.events.try_recv()
    }

    pub fn recv_timeout(
        &self,
        timeout: Duration,
    ) -> std::result::Result<LiveEvent, RecvTimeoutError> {
        if let Some(event) = self.deferred.borrow_mut().pop_front() {
            return Ok(event);
        }
        self.events.recv_timeout(timeout)
    }

    pub fn pause(&self) -> Result<(), LiveSessionError> {
        self.command(LiveCommand::Pause, "pause")
    }

    pub fn resume(&self) -> Result<(), LiveSessionError> {
        self.command(LiveCommand::Resume, "resume")
    }

    pub fn switch_source(&self, source: AudioSource) -> Result<(), LiveSessionError> {
        let (ack, response) = mpsc::sync_channel(1);
        self.commands
            .send(LiveCommand::Switch { source, ack })
            .map_err(|_| LiveSessionError::WorkerThread)?;
        response
            .recv_timeout(COMMAND_TIMEOUT)
            .map_err(|_| LiveSessionError::CommandTimeout("switch audio source"))?
            .map_err(LiveSessionError::CommandRejected)
    }

    fn command(
        &self,
        make: impl FnOnce(SyncSender<std::result::Result<(), String>>) -> LiveCommand,
        label: &'static str,
    ) -> Result<(), LiveSessionError> {
        let (ack, response) = mpsc::sync_channel(1);
        self.commands
            .send(make(ack))
            .map_err(|_| LiveSessionError::WorkerThread)?;
        response
            .recv_timeout(COMMAND_TIMEOUT)
            .map_err(|_| LiveSessionError::CommandTimeout(label))?
            .map_err(LiveSessionError::CommandRejected)
    }

    /// Stop capture, finalize the last utterance and release both workers.
    /// While joining, already-published events are moved into an internal
    /// deferred queue so a full bounded event channel cannot block the worker.
    /// The complete ordered stream remains readable afterward through
    /// `try_recv` and `recv_timeout`; no UI or finalization event is discarded.
    pub fn stop(&mut self) -> Result<(), LiveSessionError> {
        let Some(worker) = self.worker.take() else {
            return Ok(());
        };
        let _ = self.commands.send(LiveCommand::Stop);
        let mut deferred = self.deferred.borrow_mut();
        loop {
            match self.events.recv_timeout(Duration::from_millis(2)) {
                Ok(event) => deferred.push_back(event),
                Err(RecvTimeoutError::Timeout) if worker.is_finished() => break,
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => break,
            }
        }
        let joined = worker.join().map_err(|_| LiveSessionError::WorkerThread);
        while let Ok(event) = self.events.try_recv() {
            deferred.push_back(event);
        }
        joined
    }
}

impl Drop for LiveSession {
    fn drop(&mut self) {
        let _ = self.stop();
    }
}

trait CaptionLane {
    fn speaker_boundary(&mut self, _at: i64) {}
    fn push_pcm(
        &mut self,
        stream_id: u64,
        pcm: &[f32],
        at_ms: u64,
    ) -> Result<StreamingUpdate, String>;
    fn push_deferred(
        &mut self,
        stream_id: u64,
        pcm: &[f32],
        at_ms: u64,
    ) -> Result<StreamingUpdate, String> {
        self.push_pcm(stream_id, pcm, at_ms)
    }
    fn tick(&mut self, stream_id: u64, at_ms: u64) -> Result<StreamingUpdate, String>;
    fn finish_stream(&mut self, stream_id: u64, at_ms: u64) -> Result<StreamingUpdate, String>;
    /// Cumulative counters when this lane is backed by the real pipeline.
    /// Test doubles can keep the default (no snapshot).
    fn metrics(&self) -> Option<StreamingMetrics> {
        None
    }
    /// Intermediate preview updates queued while the last blocking lane call
    /// ran. The machine emits them before the call's returned update.
    fn take_queued_updates(&mut self) -> Vec<StreamingUpdate> {
        Vec::new()
    }
    fn shutdown(self: Box<Self>) -> Result<(), String>;
}

impl CaptionLane for IncrementalCaptionPipeline {
    fn speaker_boundary(&mut self, at: i64) {
        self.note_speaker_boundary(at);
    }
    fn push_pcm(
        &mut self,
        stream_id: u64,
        pcm: &[f32],
        at_ms: u64,
    ) -> Result<StreamingUpdate, String> {
        IncrementalCaptionPipeline::push_pcm(self, stream_id, pcm, at_ms)
            .map_err(|error| error.to_string())
    }

    fn push_deferred(
        &mut self,
        stream_id: u64,
        pcm: &[f32],
        at_ms: u64,
    ) -> Result<StreamingUpdate, String> {
        self.push_pcm_with_defer(stream_id, pcm, at_ms, true)
            .map_err(|error| error.to_string())
    }

    fn tick(&mut self, _stream_id: u64, at_ms: u64) -> Result<StreamingUpdate, String> {
        IncrementalCaptionPipeline::tick(self, at_ms).map_err(|error| error.to_string())
    }

    fn finish_stream(&mut self, stream_id: u64, at_ms: u64) -> Result<StreamingUpdate, String> {
        IncrementalCaptionPipeline::finish_stream(self, stream_id, at_ms)
            .map_err(|error| error.to_string())
    }

    fn metrics(&self) -> Option<StreamingMetrics> {
        Some(IncrementalCaptionPipeline::metrics(self).clone())
    }

    fn take_queued_updates(&mut self) -> Vec<StreamingUpdate> {
        IncrementalCaptionPipeline::take_queued_updates(self)
    }

    fn shutdown(self: Box<Self>) -> Result<(), String> {
        (*self).shutdown().map_err(|error| error.to_string())
    }
}

impl<T: CaptionLane + ?Sized> CaptionLane for Box<T> {
    fn speaker_boundary(&mut self, at: i64) {
        (**self).speaker_boundary(at);
    }
    fn push_pcm(
        &mut self,
        stream_id: u64,
        pcm: &[f32],
        at_ms: u64,
    ) -> Result<StreamingUpdate, String> {
        (**self).push_pcm(stream_id, pcm, at_ms)
    }

    fn push_deferred(
        &mut self,
        stream_id: u64,
        pcm: &[f32],
        at_ms: u64,
    ) -> Result<StreamingUpdate, String> {
        (**self).push_deferred(stream_id, pcm, at_ms)
    }

    fn tick(&mut self, stream_id: u64, at_ms: u64) -> Result<StreamingUpdate, String> {
        (**self).tick(stream_id, at_ms)
    }

    fn finish_stream(&mut self, stream_id: u64, at_ms: u64) -> Result<StreamingUpdate, String> {
        (**self).finish_stream(stream_id, at_ms)
    }

    fn metrics(&self) -> Option<StreamingMetrics> {
        (**self).metrics()
    }

    fn take_queued_updates(&mut self) -> Vec<StreamingUpdate> {
        (**self).take_queued_updates()
    }

    fn shutdown(self: Box<Self>) -> Result<(), String> {
        (*self).shutdown()
    }
}

trait SpeakerLane {
    fn push_pcm(&mut self, stream_id: u64, start_sample: u64, pcm: &[f32]) -> Vec<SpeakerChange>;
}

/// Adapts the synchronous Rust diarizer to the live PCM feed. Sample clocks
/// are per capture stream; `on_discontinuity` drops partial windows while
/// retaining anonymous speaker identities, matching the original tracker.
struct CampplusSpeakerLane {
    diarizer: SpeakerDiarizer<SpeakerEmbedder>,
    last_stream: Option<u64>,
}

impl CampplusSpeakerLane {
    fn new(embedder: SpeakerEmbedder, config: SpeakerDiarizerConfig) -> Self {
        Self {
            diarizer: SpeakerDiarizer::new(embedder, config),
            last_stream: None,
        }
    }
}

impl SpeakerLane for CampplusSpeakerLane {
    fn push_pcm(&mut self, stream_id: u64, start_sample: u64, pcm: &[f32]) -> Vec<SpeakerChange> {
        let first_sample = start_sample as i64;
        if self.last_stream != Some(stream_id) {
            self.diarizer.on_discontinuity(first_sample);
            self.last_stream = Some(stream_id);
        }
        self.diarizer.add_audio(pcm, first_sample, true);
        self.diarizer.take_changes()
    }
}

#[derive(Debug, Clone)]
struct SpeakerMark {
    speaker_id: usize,
    initial: bool,
    boundary_ms: i64,
}

struct LiveMachine<L: CaptionLane> {
    lane: L,
    speaker: Option<Box<dyn SpeakerLane>>,
    speaker_history: VecDeque<SpeakerMark>,
    pending_speakers: BTreeMap<u64, usize>,
    current_speaker: Option<usize>,
    speaker_stream: Option<u64>,
    speaker_origin_ms: Option<i64>,
    active_stream: Option<u64>,
    expected_next_sample: Option<u64>,
    paused: bool,
    tick_interval_ms: u64,
    last_tick_at_ms: u64,
    last_visible_partial_translation: (String, TranslationStatus, u64),
}

impl<L: CaptionLane> LiveMachine<L> {
    fn new(lane: L, tick_interval_ms: u64) -> Self {
        Self {
            lane,
            speaker: None,
            speaker_history: VecDeque::new(),
            pending_speakers: BTreeMap::new(),
            current_speaker: None,
            speaker_stream: None,
            speaker_origin_ms: None,
            active_stream: None,
            expected_next_sample: None,
            paused: false,
            tick_interval_ms,
            last_tick_at_ms: 0,
            last_visible_partial_translation: (String::new(), TranslationStatus::Idle, 0),
        }
    }

    fn with_speaker(mut self, speaker: Option<Box<dyn SpeakerLane>>) -> Self {
        self.speaker = speaker;
        self
    }

    // Preserve the identity active at the left edge, even across long silences.
    // Two minutes covers several maximum ASR windows. The count bound also
    // handles bursts of coincident marks from a faulty tracker.
    fn remember_speaker(&mut self, mark: SpeakerMark) {
        const KEEP_MS: i64 = 120_000;
        const MAX_MARKS: usize = 512;
        let cutoff = mark.boundary_ms.saturating_sub(KEEP_MS);
        self.current_speaker = Some(mark.speaker_id);
        while self.speaker_history.len() >= MAX_MARKS
            || self
                .speaker_history
                .get(1)
                .is_some_and(|next| next.boundary_ms <= cutoff)
        {
            self.speaker_history.pop_front();
        }
        self.speaker_history.push_back(mark);
    }

    fn speaker_for_range(&self, start_ms: i64, end_ms: i64) -> Option<usize> {
        if self.speaker_history.is_empty() {
            return self.current_speaker;
        }
        let range_end = if end_ms > start_ms {
            end_ms
        } else {
            start_ms + 1
        };
        let first = &self.speaker_history[0];
        let mut best_speaker = first.speaker_id;
        let mut best_overlap = -1_i64;
        for (index, change) in self.speaker_history.iter().enumerate() {
            let span_start = if change.initial {
                0
            } else {
                change.boundary_ms
            };
            let next_start = self
                .speaker_history
                .get(index + 1)
                .map(|next| next.boundary_ms);
            let span_end = match next_start {
                None => range_end,
                Some(next) if next > span_start => next,
                Some(_) => span_start + 1,
            };
            let overlap = range_end.min(span_end) - start_ms.max(span_start);
            if overlap > best_overlap {
                best_overlap = overlap;
                best_speaker = change.speaker_id;
            }
        }
        Some(best_speaker)
    }

    fn visible(&mut self, update: StreamingUpdate) -> Option<LiveEvent> {
        let partial_translation = (
            update.partial_translation.clone(),
            update.partial_translation_status,
            update.partial_revision,
        );
        // An empty Idle revision is the reset shape produced after every
        // utterance. It is only a companion of the decoded/final update that
        // caused it, never a reason to publish an Update on its own.
        let partial_changed = partial_translation != self.last_visible_partial_translation
            && (partial_translation.1 != TranslationStatus::Idle
                || !partial_translation.0.is_empty());
        if !(update.decoded
            || !update.captions.is_empty()
            || !update.revised_captions.is_empty()
            || partial_changed)
        {
            return None;
        }
        self.last_visible_partial_translation = partial_translation;
        let new_captions = update.captions.len();
        let mut visible: LiveUpdate = update.into();
        if let Some(metrics) = self.lane.metrics() {
            visible.captured_audio_ms = metrics.samples_received as f64 / 16.0;
        }
        if self.speaker.is_some() {
            visible.current_speaker_id = self.current_speaker;
            for (index, caption) in visible.captions.iter_mut().enumerate() {
                // A translation may arrive after its original interval has
                // been evicted. Never relabel it with the oldest remaining ID.
                let previous = self.pending_speakers.remove(&caption.id);
                let expired = self
                    .speaker_history
                    .front()
                    .is_some_and(|first| !first.initial && caption.start_ms < first.boundary_ms);
                caption.speaker_id = if expired {
                    previous
                } else {
                    self.speaker_for_range(caption.start_ms, caption.end_ms)
                };
                if index < new_captions
                    && caption.translation.is_none()
                    && caption.translation_error.is_none()
                    && let Some(speaker) = caption.speaker_id
                {
                    // Protect against a missing completion as well as normal
                    // queue backpressure. IDs increase for new captions.
                    if self.pending_speakers.len() >= DEFAULT_LIVE_EVENT_CAPACITY {
                        self.pending_speakers.pop_first();
                    }
                    self.pending_speakers.insert(caption.id, speaker);
                }
            }
        }
        Some(LiveEvent::Update(visible))
    }

    /// Emit any intermediate updates the lane queued during a blocking call,
    /// then the call's own result. The preview translation therefore reaches
    /// listeners before finalization replaces the draft.
    fn visible_updates(&mut self, update: StreamingUpdate) -> Vec<LiveEvent> {
        let mut events = Vec::new();
        for queued in self.lane.take_queued_updates() {
            if let Some(event) = self.visible(queued) {
                events.push(event);
            }
        }
        if let Some(event) = self.visible(update) {
            events.push(event);
        }
        events
    }

    fn observe_speakers(
        &mut self,
        stream_id: u64,
        start_sample: u64,
        pcm: &[f32],
        now_ms: u64,
    ) -> Vec<LiveEvent> {
        if self.speaker_stream != Some(stream_id) {
            self.speaker_stream = Some(stream_id);
            let chunk_end_ms =
                ((u128::from(start_sample) + pcm.len() as u128) * 1000 / 16_000) as i64;
            self.speaker_origin_ms = Some(now_ms as i64 - chunk_end_ms);
        }
        let origin = self.speaker_origin_ms.unwrap_or(now_ms as i64);
        let Some(speaker) = self.speaker.as_mut() else {
            return Vec::new();
        };
        let changes = speaker.push_pcm(stream_id, start_sample, pcm);
        let mut events = Vec::with_capacity(changes.len());
        for change in changes {
            let boundary_ms = origin.saturating_add(change.boundary_sample / 16);
            if !change.initial {
                self.lane.speaker_boundary(boundary_ms);
            }
            self.remember_speaker(SpeakerMark {
                speaker_id: change.speaker_id,
                initial: change.initial,
                boundary_ms,
            });
            let mut update = LiveSpeakerUpdate::from_change(stream_id, change);
            // Live captions use the session's monotonic millisecond clock, not
            // the per-stream sample clock used by the original Flutter state.
            update.boundary_ms = boundary_ms;
            update.window_end_ms = update.window_end_ms.saturating_add(origin);
            events.push(LiveEvent::Speaker(update));
        }
        events
    }

    // Capture may accumulate multiple turns during a slow decode. Deliver
    // each completed batch before blocking on the next endpoint. Preserve
    // the original end clock, sample indices and VAD window phase.
    fn deliver_capture(
        &mut self,
        event: AudioEvent,
        now_ms: u64,
        meeting: bool,
        defer: bool,
        mut emit: impl FnMut(Vec<LiveEvent>) -> bool,
    ) -> Result<bool, String> {
        const BLOCK: usize = 512 * 16;
        if meeting
            && let AudioEvent::Pcm {
                stream_id,
                start_sample,
                ref samples,
            } = event
            && samples.len() > BLOCK
        {
            for (i, chunk) in samples.chunks(BLOCK).enumerate() {
                let offset = i * BLOCK;
                let remaining = samples.len() - offset - chunk.len();
                let batch = AudioEvent::Pcm {
                    stream_id,
                    start_sample: start_sample.saturating_add(offset as u64),
                    samples: chunk.to_vec(),
                };
                // No speculative work while draining an old capture batch.
                let end = now_ms.saturating_sub((remaining / 16) as u64);
                if !emit(self.handle_capture(batch, end, true)?) {
                    return Ok(false);
                }
            }
            return Ok(true);
        }
        Ok(emit(self.handle_capture(event, now_ms, defer)?))
    }

    #[cfg(test)]
    fn handle_audio_event(
        &mut self,
        event: AudioEvent,
        now_ms: u64,
    ) -> Result<Vec<LiveEvent>, String> {
        self.handle_capture(event, now_ms, false)
    }

    fn handle_capture(
        &mut self,
        event: AudioEvent,
        now_ms: u64,
        defer: bool,
    ) -> Result<Vec<LiveEvent>, String> {
        let mut events = Vec::new();
        match event {
            AudioEvent::Started {
                stream_id,
                descriptor,
            } => {
                if let Some(previous) = self.active_stream
                    && previous != stream_id
                {
                    let finished = self.lane.finish_stream(previous, now_ms)?;
                    events.extend(self.visible_updates(finished));
                }
                self.active_stream = Some(stream_id);
                self.expected_next_sample = Some(0);
                self.paused = false;
                self.last_tick_at_ms = now_ms;
                events.push(LiveEvent::StreamStarted {
                    stream_id,
                    descriptor,
                });
            }
            AudioEvent::Pcm {
                stream_id,
                start_sample,
                samples,
            } => {
                if self.active_stream != Some(stream_id) {
                    // A state/start notification can be dropped when the capture
                    // queue is saturated. Adopt the newest PCM stream rather than
                    // stretching the previous device timeline.
                    if let Some(previous) = self.active_stream {
                        let finished = self.lane.finish_stream(previous, now_ms)?;
                        events.extend(self.visible_updates(finished));
                    }
                    self.active_stream = Some(stream_id);
                    self.expected_next_sample = None;
                    self.paused = false;
                    self.last_tick_at_ms = now_ms;
                }
                if let Some(expected) = self.expected_next_sample {
                    if start_sample > expected {
                        let missing_samples = start_sample - expected;
                        events.push(LiveEvent::AudioGap {
                            stream_id,
                            expected_sample: expected,
                            actual_sample: start_sample,
                            missing_samples,
                        });
                        // Lost samples break continuity. Finalize what was
                        // decoded before the gap and never stitch across it.
                        let finished = self.lane.finish_stream(stream_id, now_ms)?;
                        events.extend(self.visible_updates(finished));
                    } else if start_sample < expected {
                        events.push(LiveEvent::AudioGap {
                            stream_id,
                            expected_sample: expected,
                            actual_sample: start_sample,
                            missing_samples: 0,
                        });
                        return Ok(events);
                    }
                }
                if samples.is_empty() {
                    return Ok(events);
                }
                events.extend(self.observe_speakers(stream_id, start_sample, &samples, now_ms));
                self.expected_next_sample = Some(start_sample.saturating_add(samples.len() as u64));
                self.last_tick_at_ms = now_ms;
                let update = if defer {
                    self.lane.push_deferred(stream_id, &samples, now_ms)?
                } else {
                    self.lane.push_pcm(stream_id, &samples, now_ms)?
                };
                events.extend(self.visible_updates(update));
            }
            AudioEvent::StateChanged { stream_id, state } => {
                events.push(LiveEvent::StreamState { stream_id, state });
                match state {
                    CaptureRunState::Recovering => {
                        // Finish exactly once at the discontinuity. The runtime
                        // will announce a new stream id when the selected
                        // endpoint is available again; identity/translation
                        // state stays alive across the reconnect.
                        self.paused = true;
                        if let Some(active) = self.active_stream.take() {
                            let finished = self.lane.finish_stream(active, now_ms)?;
                            events.extend(self.visible_updates(finished));
                        }
                    }
                    CaptureRunState::Paused | CaptureRunState::Faulted => {
                        self.paused = true;
                        // A recovery emits Recovering first and has already
                        // finalized this stream.  The terminal Faulted (or a
                        // pause acknowledgement while reconnecting) must not
                        // finalize the same stream a second time.
                        if self.active_stream == Some(stream_id) {
                            let finished = self.lane.finish_stream(stream_id, now_ms)?;
                            events.extend(self.visible_updates(finished));
                        }
                    }
                    CaptureRunState::Running => self.paused = false,
                    CaptureRunState::Stopped | CaptureRunState::Starting => {}
                }
            }
        }
        Ok(events)
    }

    fn tick(&mut self, now_ms: u64) -> Result<Vec<LiveEvent>, String> {
        if self.paused || self.active_stream.is_none() {
            return Ok(Vec::new());
        }
        if now_ms.saturating_sub(self.last_tick_at_ms) < self.tick_interval_ms {
            return Ok(Vec::new());
        }
        self.last_tick_at_ms = now_ms;
        let stream_id = self.active_stream.expect("checked active stream");
        let update = self.lane.tick(stream_id, now_ms)?;
        Ok(self.visible_updates(update))
    }

    fn finish(&mut self, now_ms: u64) -> Result<Vec<LiveEvent>, String> {
        let Some(stream_id) = self.active_stream else {
            return Ok(Vec::new());
        };
        let update = self.lane.finish_stream(stream_id, now_ms)?;
        Ok(self.visible_updates(update))
    }

    fn finish_queued(
        &mut self,
        pending: impl Iterator<Item = AudioEvent>,
        now_ms: u64,
        mut emit: impl FnMut(Vec<LiveEvent>) -> bool,
    ) -> Result<(), String> {
        for event in pending {
            let updates = self.handle_capture(event, now_ms, true)?;
            if !emit(updates) {
                return Err("event consumer disconnected while draining capture".into());
            }
        }
        let final_update = self.finish(now_ms)?;
        if !emit(final_update) {
            return Err("event consumer disconnected while finalizing".into());
        }
        Ok(())
    }
}

fn now_ms(started: Instant) -> u64 {
    u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX)
}

fn publish(events: &subtitles::InputSender, pending: Vec<LiveEvent>) -> bool {
    pending.into_iter().all(|event| events.send(event).is_ok())
}

fn fail_start(
    lane: Box<dyn CaptionLane>,
    message: String,
    ready: &SyncSender<std::result::Result<(), String>>,
) {
    let _ = lane.shutdown();
    let _ = ready.send(Err(message));
}

type SessionMachine = LiveMachine<Box<dyn CaptionLane>>;
fn start_machine(config: &LiveSessionConfig) -> Result<(SessionMachine, LiveTranslator), String> {
    let started = match config.silero_vad.clone() {
        Some(vad) => IncrementalCaptionPipeline::start_with_silero_vad(
            config.pipeline.clone(),
            config.streaming.clone(),
            vad,
        ),
        None => {
            IncrementalCaptionPipeline::start(config.pipeline.clone(), config.streaming.clone())
        }
    };
    let mut pipeline = match started {
        Ok(pipeline) => pipeline,
        Err(error) => {
            let mode = if config.silero_vad.is_some() {
                " with Silero VAD"
            } else {
                ""
            };
            return Err(format!("start Rust caption pipeline{mode}: {error}"));
        }
    };
    pipeline
        .prepare_live_decoder()
        .map_err(|e| format!("prepare live decoder: {e}"))?;
    let owner = pipeline
        .take_live_translator()
        .ok_or("missing live translation worker")?;
    let translator = LiveTranslator {
        owner,
        full_preview: pipeline.prefers_full_live_translation(),
    };
    let lane: Box<dyn CaptionLane> = Box::new(pipeline);
    let speaker: Option<Box<dyn SpeakerLane>> = match config.speaker.as_ref() {
        Some(speaker) => match SpeakerEmbedder::load(
            &speaker.library_path,
            &speaker.onnxruntime_path,
            &speaker.model_path,
            speaker.threads,
        ) {
            Ok(embedder) => Some(Box::new(CampplusSpeakerLane::new(
                embedder,
                speaker.diarizer.clone(),
            ))),
            Err(error) => {
                drop(translator);
                let _ = lane.shutdown();
                return Err(format!("start Rust CAM++ speaker diarizer: {error:#}"));
            }
        },
        None => None,
    };
    Ok((
        LiveMachine::new(lane, config.tick_interval_ms).with_speaker(speaker),
        translator,
    ))
}

/// Real-time 16 kHz mono replay for diagnostics. Exercise the same session
/// machine without opening a device. Include PCM accumulated during inference
/// in the next event, just as the capture queue coalesces unread samples.
pub fn replay_pcm(
    config: &LiveSessionConfig,
    pcm: &[f32],
    ready: impl FnOnce(),
    mut emit: impl FnMut(LiveEvent),
) -> Result<StreamingMetrics, String> {
    LiveSession::validate(config).map_err(|e| e.to_string())?;
    if pcm.is_empty() || pcm.iter().any(|sample| !sample.is_finite()) {
        return Err("replay requires non-empty finite PCM".into());
    }
    // Keep the callback on its caller's thread. The recognizer owns native
    // resources on its own thread, exactly as for a live capture session.
    thread::scope(|scope| {
        let (start, started) = mpsc::sync_channel(1);
        let (output, input) = subtitles::channel(config.live_event_capacity);
        let (signal, gate) = mpsc::channel();
        let worker = scope.spawn(move || -> Result<StreamingMetrics, String> {
            let (mut machine, owner) = start_machine(config)?;
            start
                .send(owner)
                .map_err(|_| "caption consumer disconnected")?;
            gate.recv().map_err(|_| "replay cancelled")?;
            let result = replay_recognition(&mut machine, config, pcm, output);
            // The translation owner must release its last supervisor reference.
            let _ = gate.recv();
            machine.lane.shutdown()?;
            result
        });
        let mut hits = 0;
        if let Ok(owner) = started.recv() {
            ready();
            let _ = signal.send(());
            hits = subtitles::dispatch(owner, input, |event| {
                emit(event);
                true
            });
            let _ = signal.send(());
        }
        let mut metrics = worker.join().map_err(|_| "replay recognizer panicked")??;
        record_cache_hits(&mut metrics, hits);
        Ok(metrics)
    })
}

fn record_cache_hits(metrics: &mut StreamingMetrics, hits: u64) {
    metrics.translation_cache_hits = hits;
    metrics.translation_requests = metrics.finalized_captions.saturating_sub(hits);
}

fn replay_recognition(
    machine: &mut SessionMachine,
    config: &LiveSessionConfig,
    pcm: &[f32],
    output: subtitles::InputSender,
) -> Result<StreamingMetrics, String> {
    let clock = Instant::now();

    let mut offset = 0;
    while offset < pcm.len() {
        let next = (offset + 320).min(pcm.len());
        let due = Duration::from_secs_f64(next as f64 / 16_000.0);
        thread::sleep(due.saturating_sub(clock.elapsed()));
        let now = now_ms(clock);
        let end = replay_end(next, pcm.len(), now);
        let event = AudioEvent::Pcm {
            stream_id: 1,
            start_sample: offset as u64,
            samples: pcm[offset..end].to_vec(),
        };
        machine.deliver_capture(event, now, config.streaming.ct2_meeting, false, |updates| {
            publish(&output, updates)
        })?;
        offset = end;
    }
    for update in machine.finish(now_ms(clock))? {
        output
            .send(update)
            .map_err(|_| "caption consumer disconnected")?;
    }
    machine
        .lane
        .metrics()
        .ok_or_else(|| "missing replay metrics".to_owned())
}

fn replay_end(next: usize, total: usize, elapsed_ms: u64) -> usize {
    let available = elapsed_ms.saturating_mul(16);
    usize::try_from(available)
        .unwrap_or(usize::MAX)
        .clamp(next, total)
}

/// Diagnostic capture tap for real sessions. Only active when the caller sets
/// `LiveSessionConfig::pcm_dump_dir`; production sessions leave it `None`.
struct PcmDump {
    dir: PathBuf,
    events: File,
    index: File,
    streams: HashMap<u64, File>,
}

impl PcmDump {
    fn open(dir: &std::path::Path) -> std::io::Result<Self> {
        std::fs::create_dir_all(dir)?;
        Ok(Self {
            dir: dir.to_path_buf(),
            events: File::create(dir.join("events.jsonl"))?,
            index: File::create(dir.join("pcm-index.jsonl"))?,
            streams: HashMap::new(),
        })
    }

    fn record(&mut self, event: &AudioEvent, now_ms: u64) {
        let result = match event {
            AudioEvent::Started {
                stream_id,
                descriptor,
            } => serde_json::to_value(descriptor)
                .map_err(std::io::Error::other)
                .and_then(|descriptor| {
                    writeln!(
                        self.events,
                        "{{\"wallMs\":{now_ms},\"event\":\"started\",\"streamId\":{stream_id},\"descriptor\":{descriptor}}}"
                    )
                }),
            AudioEvent::StateChanged { stream_id, state } => writeln!(
                self.events,
                "{{\"wallMs\":{now_ms},\"event\":\"state\",\"streamId\":{stream_id},\"state\":\"{state:?}\"}}"
            ),
            AudioEvent::Pcm {
                stream_id,
                start_sample,
                samples,
            } => (|| {
                let file = match self.streams.entry(*stream_id) {
                    std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
                    std::collections::hash_map::Entry::Vacant(entry) => {
                        entry.insert(File::create(self.dir.join(format!("stream-{stream_id}.f32le")))?)
                    }
                };
                for sample in samples {
                    file.write_all(&sample.to_le_bytes())?;
                }
                writeln!(
                    self.index,
                    "{{\"wallMs\":{now_ms},\"streamId\":{stream_id},\"startSample\":{start_sample},\"samples\":{}}}",
                    samples.len()
                )
            })(),
        };
        if let Err(error) = result {
            eprintln!("[live] diagnostic PCM dump failed: {error}");
        }
    }
}

fn run_worker(
    config: LiveSessionConfig,
    commands: Receiver<LiveCommand>,
    events: SyncSender<LiveEvent>,
    ready: SyncSender<std::result::Result<(), String>>,
    streaming_metrics: Arc<Mutex<StreamingMetrics>>,
    (mut machine, translator): (SessionMachine, LiveTranslator),
) {
    let mut runtime = match AudioRuntime::start_with_options(
        config.source,
        config.capture_capacity_samples,
        config.audio_event_capacity,
        config.poll_interval,
    ) {
        Ok(runtime) => runtime,
        Err(error) => {
            drop(translator);
            fail_start(
                machine.lane,
                format!("start Rust audio runtime: {error:#}"),
                &ready,
            );
            return;
        }
    };
    let mut pcm_dump = match config
        .pcm_dump_dir
        .as_deref()
        .map(PcmDump::open)
        .transpose()
    {
        Ok(dump) => dump,
        Err(error) => {
            let _ = runtime.stop();
            drop(translator);
            fail_start(
                machine.lane,
                format!("open diagnostic PCM dump: {error}"),
                &ready,
            );
            return;
        }
    };
    let ui = events;
    let (events, input) = subtitles::channel(config.live_event_capacity);
    let sink = ui.clone();
    let delivery = match thread::Builder::new()
        .name("livetrans-subtitles".into())
        .spawn(move || subtitles::dispatch(translator, input, |event| sink.send(event).is_ok()))
    {
        Ok(worker) => worker,
        Err(error) => {
            let _ = runtime.stop();
            fail_start(
                machine.lane,
                format!("start subtitle delivery: {error}"),
                &ready,
            );
            return;
        }
    };
    publish_streaming_metrics(&streaming_metrics, &machine.lane);
    let origin = Instant::now();
    if ready.send(Ok(())).is_err() {
        let _ = runtime.stop();
        drop(events);
        let _ = delivery.join();
        let _ = machine.lane.shutdown();
        return;
    }

    let mut stop_reason = "requested".to_string();
    loop {
        let mut stop = false;
        match commands.try_recv() {
            Ok(LiveCommand::Clear) => {
                if events.send(LiveEvent::ResultsCleared).is_err() {
                    break;
                }
            }
            Ok(LiveCommand::Pause(ack)) => {
                let result = runtime.pause().map_err(|error| format!("{error:#}"));
                if let Err(message) = &result {
                    let _ = events.send(LiveEvent::Error {
                        stage: "pause".into(),
                        message: message.clone(),
                    });
                }
                let _ = ack.send(result);
            }
            Ok(LiveCommand::Resume(ack)) => {
                let result = runtime.resume().map_err(|error| format!("{error:#}"));
                if let Err(message) = &result {
                    let _ = events.send(LiveEvent::Error {
                        stage: "resume".into(),
                        message: message.clone(),
                    });
                }
                let _ = ack.send(result);
            }
            Ok(LiveCommand::Switch { source, ack }) => {
                let result = runtime
                    .switch_source(source)
                    .map_err(|error| format!("{error:#}"));
                if let Err(message) = &result {
                    let _ = events.send(LiveEvent::Error {
                        stage: "switch_source".into(),
                        message: message.clone(),
                    });
                }
                let _ = ack.send(result);
            }
            Ok(LiveCommand::Stop) | Err(TryRecvError::Disconnected) => stop = true,
            Err(TryRecvError::Empty) => {}
        }
        if stop {
            break;
        }

        let now = now_ms(origin);
        let wait = config
            .poll_interval
            .min(Duration::from_millis(config.tick_interval_ms));
        match runtime.recv_timeout(wait) {
            Ok(event) => {
                if let Some(dump) = pcm_dump.as_mut() {
                    dump.record(&event, now);
                }
                let faulted = matches!(
                    event,
                    AudioEvent::StateChanged {
                        state: CaptureRunState::Faulted | CaptureRunState::Stopped,
                        ..
                    }
                );
                // Avoid blocking on obsolete previews after an expensive endpoint.
                // The lane still feeds every PCM sample to VAD and commits endpoints.
                let defer = config
                    .streaming
                    .defer_queued_draft(runtime.pending_samples());
                match machine.deliver_capture(
                    event,
                    now,
                    config.streaming.ct2_meeting,
                    defer,
                    |batch| publish(&events, batch),
                ) {
                    Ok(connected) => {
                        publish_streaming_metrics(&streaming_metrics, &machine.lane);
                        if !connected {
                            stop_reason = "event consumer disconnected".into();
                            break;
                        }
                        if faulted {
                            let status = runtime.status();
                            let detail = status.last_error.unwrap_or_else(|| {
                                format!("audio capture entered {:?}", status.state)
                            });
                            let _ = events.send(LiveEvent::Error {
                                stage: "audio".into(),
                                message: detail,
                            });
                            stop_reason = "audio capture faulted".into();
                            break;
                        }
                    }
                    Err(error) => {
                        let _ = events.send(LiveEvent::Error {
                            stage: "caption_pipeline".into(),
                            message: error.clone(),
                        });
                        stop_reason = format!("caption pipeline failed: {error}");
                        break;
                    }
                }
            }
            Err(RecvTimeoutError::Timeout) => match machine.tick(now) {
                Ok(pending) => {
                    publish_streaming_metrics(&streaming_metrics, &machine.lane);
                    if !publish(&events, pending) {
                        stop_reason = "event consumer disconnected".into();
                        break;
                    }
                }
                Err(error) => {
                    let _ = events.send(LiveEvent::Error {
                        stage: "caption_pipeline".into(),
                        message: error.clone(),
                    });
                    stop_reason = format!("caption pipeline failed: {error}");
                    break;
                }
            },
            Err(RecvTimeoutError::Disconnected) => {
                stop_reason = "audio runtime ended".into();
                break;
            }
        }
    }

    let mut drained_audio_events = match runtime.stop_capture_draining() {
        Ok(events) => events,
        Err(error) => {
            let _ = events.send(LiveEvent::Error {
                stage: "audio_shutdown".into(),
                message: format!("{error:#}"),
            });
            Vec::new()
        }
    };
    let now = now_ms(origin);
    drained_audio_events.extend(std::iter::from_fn(|| runtime.try_recv().ok()));
    if let Some(dump) = pcm_dump.as_mut() {
        for event in &drained_audio_events {
            dump.record(event, now);
        }
    }
    match machine.finish_queued(drained_audio_events.into_iter(), now, |pending| {
        publish(&events, pending)
    }) {
        Ok(()) => {}
        Err(error) => {
            let _ = events.send(LiveEvent::Error {
                stage: "caption_finalize".into(),
                message: error,
            });
        }
    }
    publish_streaming_metrics(&streaming_metrics, &machine.lane);
    drop(events);
    let events = ui;
    match delivery.join() {
        Ok(hits) => record_cache_hits(
            &mut streaming_metrics.lock().unwrap_or_else(|p| p.into_inner()),
            hits,
        ),
        Err(_) => {
            let _ = events.send(LiveEvent::Error {
                stage: "subtitles".into(),
                message: "subtitle delivery failed".into(),
            });
        }
    }
    if let Err(error) = machine.lane.shutdown() {
        let _ = events.send(LiveEvent::Error {
            stage: "worker_shutdown".into(),
            message: error,
        });
    }
    let _ = events.send(LiveEvent::Stopped {
        reason: stop_reason,
    });
}

fn publish_streaming_metrics(shared: &Arc<Mutex<StreamingMetrics>>, lane: &dyn CaptionLane) {
    let Some(snapshot) = lane.metrics() else {
        return;
    };
    *shared
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner()) = snapshot;
}

/// Latest audio counters are intentionally exposed through a command-free
/// probe helper for diagnostics; the live event stream is the UI source.
pub fn encode_event(event: &LiveEvent) -> Result<String, serde_json::Error> {
    serde_json::to_string(event)
}

/// Summarizes a completed capture runtime for diagnostic reports.
pub fn metric_snapshot(metrics: &RuntimeMetrics) -> serde_json::Value {
    serde_json::to_value(metrics).unwrap_or(serde_json::Value::Null)
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use livetrans_core::Caption;
    use livetrans_translation::TranslationOutput;

    use super::*;

    #[test]
    fn paced_replay_catches_up_without_skipping_the_tail() {
        assert_eq!(replay_end(320, 189_600, 20), 320);
        assert_eq!(replay_end(640, 189_600, 1_200), 19_200);
        assert_eq!(replay_end(19_520, 189_600, 14_000), 189_600);
        assert_eq!(replay_end(321, 321, 20), 321);
    }

    struct FakeLane {
        calls: Arc<Mutex<Vec<String>>>,
        announce: bool,
    }

    impl FakeLane {
        fn visible(&self, stream_id: u64) -> StreamingUpdate {
            if self.announce {
                StreamingUpdate {
                    stream_id,
                    transcript: "fake transcript".into(),
                    partial: "fake partial".into(),
                    decoded: true,
                    asr_decode_ms: 12,
                    buffered_audio_ms: 100.0,
                    ..StreamingUpdate::default()
                }
            } else {
                StreamingUpdate {
                    stream_id,
                    ..StreamingUpdate::default()
                }
            }
        }
    }

    impl CaptionLane for FakeLane {
        fn push_pcm(
            &mut self,
            stream_id: u64,
            pcm: &[f32],
            at_ms: u64,
        ) -> Result<StreamingUpdate, String> {
            self.calls
                .lock()
                .unwrap()
                .push(format!("push:{stream_id}:{at_ms}:{}", pcm.len()));
            Ok(self.visible(stream_id))
        }

        fn tick(&mut self, stream_id: u64, at_ms: u64) -> Result<StreamingUpdate, String> {
            self.calls
                .lock()
                .unwrap()
                .push(format!("tick:{stream_id}:{at_ms}"));
            Ok(self.visible(stream_id))
        }

        fn finish_stream(&mut self, stream_id: u64, at_ms: u64) -> Result<StreamingUpdate, String> {
            self.calls
                .lock()
                .unwrap()
                .push(format!("finish:{stream_id}:{at_ms}"));
            Ok(self.visible(stream_id))
        }

        fn shutdown(self: Box<Self>) -> Result<(), String> {
            self.calls.lock().unwrap().push("shutdown".into());
            Ok(())
        }
    }

    fn machine() -> (LiveMachine<FakeLane>, Arc<Mutex<Vec<String>>>) {
        let calls = Arc::new(Mutex::new(Vec::new()));
        let machine = LiveMachine::new(
            FakeLane {
                calls: Arc::clone(&calls),
                announce: true,
            },
            50,
        );
        (machine, calls)
    }

    fn descriptor() -> CaptureDescriptor {
        CaptureDescriptor {
            source: AudioSource::System,
            device_name: "test loopback".into(),
            host_sample_rate: 48_000,
            host_channels: 2,
            sample_format: "f32".into(),
            output_sample_rate: 16_000,
            output_channels: 1,
        }
    }

    #[test]
    fn coalesced_meeting_publishes_in_order_without_losing_a_partial_block() {
        let (mut machine, calls) = machine();
        machine.handle_audio_event(started(1), 0).unwrap();
        let mut seen = Vec::new();
        assert!(
            machine
                .deliver_capture(pcm(1, 0, 16416), 1026, true, false, |updates| {
                    assert!(
                        !updates
                            .iter()
                            .any(|event| matches!(event, LiveEvent::AudioGap { .. }))
                    );
                    seen.push(calls.lock().unwrap().last().unwrap().clone());
                    true
                })
                .unwrap()
        );
        assert_eq!(
            seen,
            ["push:1:512:8192", "push:1:1024:8192", "push:1:1026:32"]
        );
        assert_eq!(machine.expected_next_sample, Some(16416));
        assert!(
            !machine
                .deliver_capture(pcm(1, 16416, 16384), 2050, true, true, |_| false)
                .unwrap()
        );
        assert_eq!(machine.expected_next_sample, Some(24608));
    }

    #[test]
    fn stopping_consumes_queued_capture_tail_before_finalizing() {
        let (mut machine, calls) = machine();
        machine.handle_audio_event(started(1), 0).unwrap();
        machine.handle_audio_event(pcm(1, 0, 1600), 100).unwrap();
        calls.lock().unwrap().clear();
        let mut events = Vec::new();
        machine
            .finish_queued(
                [pcm(1, 1600, 800), pcm(1, 2400, 800)].into_iter(),
                2000,
                |batch| {
                    events.extend(batch);
                    true
                },
            )
            .unwrap();
        assert_eq!(
            *calls.lock().unwrap(),
            vec!["push:1:2000:800", "push:1:2000:800", "finish:1:2000"]
        );
        assert_eq!(events.len(), 3);
    }

    fn started(stream_id: u64) -> AudioEvent {
        AudioEvent::Started {
            stream_id,
            descriptor: descriptor(),
        }
    }

    fn pcm(stream_id: u64, start_sample: u64, frames: usize) -> AudioEvent {
        AudioEvent::Pcm {
            stream_id,
            start_sample,
            samples: vec![0.05; frames],
        }
    }

    #[test]
    fn pcm_updates_are_published_and_gaps_split_utterances() {
        let (mut machine, calls) = machine();
        let started_events = machine.handle_audio_event(started(1), 10).unwrap();
        assert!(matches!(
            started_events.as_slice(),
            [LiveEvent::StreamStarted { stream_id: 1, .. }]
        ));
        let events = machine.handle_audio_event(pcm(1, 0, 1600), 1000).unwrap();
        assert!(matches!(
            events.as_slice(),
            [LiveEvent::Update(LiveUpdate {
                stream_id: 1,
                decoded: true,
                ..
            })]
        ));
        let events = machine
            .handle_audio_event(pcm(1, 3200, 1600), 2000)
            .unwrap();
        assert_eq!(events.len(), 3);
        assert!(matches!(
            &events[0],
            LiveEvent::AudioGap {
                stream_id: 1,
                expected_sample: 1600,
                actual_sample: 3200,
                missing_samples: 1600,
            }
        ));
        assert!(matches!(events[1], LiveEvent::Update(_)));
        assert!(matches!(events[2], LiveEvent::Update(_)));
        assert_eq!(
            *calls.lock().unwrap(),
            vec!["push:1:1000:1600", "finish:1:2000", "push:1:2000:1600"]
        );
    }

    #[test]
    fn duplicate_and_overlapping_samples_are_not_recognized_twice() {
        let (mut machine, calls) = machine();
        machine.handle_audio_event(started(1), 10).unwrap();
        machine.handle_audio_event(pcm(1, 0, 1600), 1000).unwrap();
        calls.lock().unwrap().clear();
        let duplicate = machine.handle_audio_event(pcm(1, 800, 800), 1100).unwrap();
        assert!(matches!(
            duplicate.as_slice(),
            [LiveEvent::AudioGap {
                expected_sample: 1600,
                actual_sample: 800,
                missing_samples: 0,
                ..
            }]
        ));
        assert!(calls.lock().unwrap().is_empty());
        let next = machine.handle_audio_event(pcm(1, 1600, 800), 1200).unwrap();
        assert!(matches!(next.as_slice(), [LiveEvent::Update(_)]));
        assert_eq!(*calls.lock().unwrap(), vec!["push:1:1200:800"]);
    }

    #[test]
    fn pause_finalizes_and_suppresses_ticks_until_resume() {
        let (mut machine, calls) = machine();
        machine.handle_audio_event(started(1), 10).unwrap();
        machine.handle_audio_event(pcm(1, 0, 1600), 1000).unwrap();
        calls.lock().unwrap().clear();
        let paused = machine
            .handle_audio_event(
                AudioEvent::StateChanged {
                    stream_id: 1,
                    state: CaptureRunState::Paused,
                },
                1200,
            )
            .unwrap();
        assert_eq!(paused.len(), 2);
        assert!(matches!(
            paused[0],
            LiveEvent::StreamState {
                stream_id: 1,
                state: CaptureRunState::Paused
            }
        ));
        assert!(matches!(paused[1], LiveEvent::Update(_)));
        assert!(machine.tick(5000).unwrap().is_empty());
        assert_eq!(*calls.lock().unwrap(), vec!["finish:1:1200"]);
        machine
            .handle_audio_event(
                AudioEvent::StateChanged {
                    stream_id: 1,
                    state: CaptureRunState::Running,
                },
                5200,
            )
            .unwrap();
        let tick = machine.tick(6000).unwrap();
        assert!(matches!(tick.as_slice(), [LiveEvent::Update(_)]));
        assert_eq!(*calls.lock().unwrap(), vec!["finish:1:1200", "tick:1:6000"]);
    }

    #[test]
    fn ticks_are_rate_limited_and_silent_lanes_do_not_emit_updates() {
        let calls = Arc::new(Mutex::new(Vec::new()));
        let mut silent = LiveMachine::new(
            FakeLane {
                calls: Arc::clone(&calls),
                announce: false,
            },
            50,
        );
        silent.handle_audio_event(started(1), 10).unwrap();
        assert!(
            silent
                .handle_audio_event(pcm(1, 0, 800), 1000)
                .unwrap()
                .is_empty()
        );
        assert!(silent.tick(1040).unwrap().is_empty());
        assert!(silent.tick(1050).unwrap().is_empty());
        assert_eq!(
            *calls.lock().unwrap(),
            vec!["push:1:1000:800", "tick:1:1050"]
        );
    }

    #[test]
    fn switching_sources_finalizes_old_stream_before_new_one_starts() {
        let (mut machine, calls) = machine();
        machine.handle_audio_event(started(1), 10).unwrap();
        machine.handle_audio_event(pcm(1, 0, 1600), 1000).unwrap();
        calls.lock().unwrap().clear();
        let switched = machine.handle_audio_event(started(2), 1400).unwrap();
        assert!(matches!(switched[0], LiveEvent::Update(_)));
        assert!(matches!(
            switched[1],
            LiveEvent::StreamStarted { stream_id: 2, .. }
        ));
        assert_eq!(*calls.lock().unwrap(), vec!["finish:1:1400"]);
        machine.handle_audio_event(pcm(2, 0, 800), 1500).unwrap();
        assert_eq!(
            *calls.lock().unwrap(),
            vec!["finish:1:1400", "push:2:1500:800"]
        );
    }

    #[test]
    fn recovering_stream_finalizes_once_and_a_returning_device_uses_a_fresh_stream() {
        let (mut machine, calls) = machine();
        machine.handle_audio_event(started(1), 10).unwrap();
        machine.handle_audio_event(pcm(1, 0, 1600), 1000).unwrap();
        calls.lock().unwrap().clear();

        let recovering = machine
            .handle_audio_event(
                AudioEvent::StateChanged {
                    stream_id: 1,
                    state: CaptureRunState::Recovering,
                },
                2000,
            )
            .unwrap();
        assert!(matches!(
            recovering.first(),
            Some(LiveEvent::StreamState {
                stream_id: 1,
                state: CaptureRunState::Recovering
            })
        ));
        assert_eq!(*calls.lock().unwrap(), vec!["finish:1:2000"]);
        assert!(machine.tick(10_000).unwrap().is_empty());

        // In the success path the runtime announces a new stream id.  The
        // same worker/session continues and accepts that stream from sample 0.
        machine.handle_audio_event(started(2), 4000).unwrap();
        let update = machine.handle_audio_event(pcm(2, 0, 800), 4100).unwrap();
        assert!(matches!(update.as_slice(), [LiveEvent::Update(_)]));
        assert_eq!(
            *calls.lock().unwrap(),
            vec!["finish:1:2000", "push:2:4100:800"]
        );
    }

    #[test]
    fn terminal_failure_after_recovery_does_not_double_finalize() {
        let (mut machine, calls) = machine();
        machine.handle_audio_event(started(1), 10).unwrap();
        machine.handle_audio_event(pcm(1, 0, 1600), 1000).unwrap();
        calls.lock().unwrap().clear();
        machine
            .handle_audio_event(
                AudioEvent::StateChanged {
                    stream_id: 1,
                    state: CaptureRunState::Recovering,
                },
                2000,
            )
            .unwrap();
        let faulted = machine
            .handle_audio_event(
                AudioEvent::StateChanged {
                    stream_id: 1,
                    state: CaptureRunState::Faulted,
                },
                2100,
            )
            .unwrap();
        assert!(matches!(
            faulted.as_slice(),
            [LiveEvent::StreamState {
                stream_id: 1,
                state: CaptureRunState::Faulted
            }]
        ));
        assert_eq!(*calls.lock().unwrap(), vec!["finish:1:2000"]);
    }

    #[test]
    fn pause_acknowledgement_during_recovery_does_not_double_finalize() {
        let (mut machine, calls) = machine();
        machine.handle_audio_event(started(1), 10).unwrap();
        machine.handle_audio_event(pcm(1, 0, 800), 100).unwrap();
        calls.lock().unwrap().clear();
        machine
            .handle_audio_event(
                AudioEvent::StateChanged {
                    stream_id: 1,
                    state: CaptureRunState::Recovering,
                },
                2000,
            )
            .unwrap();
        let paused = machine
            .handle_audio_event(
                AudioEvent::StateChanged {
                    stream_id: 1,
                    state: CaptureRunState::Paused,
                },
                2020,
            )
            .unwrap();
        assert!(matches!(
            paused.as_slice(),
            [LiveEvent::StreamState {
                stream_id: 1,
                state: CaptureRunState::Paused
            }]
        ));
        assert_eq!(*calls.lock().unwrap(), vec!["finish:1:2000"]);
    }

    #[test]
    fn audio_gap_without_state_change_splits_on_same_stream() {
        let (mut machine, calls) = machine();
        machine.handle_audio_event(started(1), 10).unwrap();
        machine.handle_audio_event(pcm(1, 0, 800), 500).unwrap();
        calls.lock().unwrap().clear();
        let events = machine.handle_audio_event(pcm(1, 1600, 800), 1800).unwrap();
        assert!(matches!(
            &events[0],
            LiveEvent::AudioGap {
                missing_samples: 800,
                ..
            }
        ));
        assert_eq!(
            calls.lock().unwrap().as_slice(),
            ["finish:1:1800", "push:1:1800:800"]
        );
    }

    #[test]
    fn final_caption_dto_preserves_identity_translation_and_failure() {
        let caption = Caption::new(100, 1300, "Good morning everyone.", "en", "");
        let processed = ProcessedCaption {
            id: 7,
            caption,
            translation: Some(TranslationOutput {
                text: "大家早安。".into(),
                score: Some(-0.25),
                source_pieces: 4,
                inference_ms: 123.5,
            }),
            translation_error: None,
            translation_cached: false,
            no_speech_probability: Some(0.01),
            avg_log_probability: Some(-0.2),
        };
        let update = LiveUpdate::from(StreamingUpdate {
            stream_id: 3,
            transcript: "Good morning everyone.".into(),
            partial: String::new(),
            partial_translation: String::new(),
            partial_translation_status: TranslationStatus::Idle,
            partial_revision: 0,
            partial_start_ms: 0,
            partial_end_ms: 0,
            captions: vec![processed],
            revised_captions: Vec::new(),
            decoded: true,
            asr_decode_ms: 321,
            buffered_audio_ms: 1250.0,
        });
        assert_eq!(update.captions.len(), 1);
        assert_eq!(update.captions[0].id, 7);
        assert_eq!(update.captions[0].start_ms, 100);
        assert_eq!(update.captions[0].end_ms, 1300);
        assert_eq!(update.captions[0].source, "Good morning everyone.");
        assert_eq!(
            update.captions[0].translation.as_deref(),
            Some("大家早安。")
        );
        assert!(!update.captions[0].translation_cached);
        let json = serde_json::to_value(LiveEvent::Update(update)).unwrap();
        assert_eq!(json["event"], "update");
        assert_eq!(json["captions"][0]["id"], 7);
    }

    #[test]
    fn preview_audio_window_reaches_live_update_and_serialized_event() {
        let source = StreamingUpdate {
            stream_id: 1,
            partial: "Welcome to".into(),
            partial_start_ms: 1_100,
            partial_end_ms: 1_600,
            decoded: true,
            ..StreamingUpdate::default()
        };
        let update = LiveUpdate::from(source.clone());
        assert_eq!(update.partial_start_ms, 1_100);
        assert_eq!(update.partial_end_ms, 1_600);
        let json = serde_json::to_value(&update).unwrap();
        assert_eq!(json["partial_start_ms"], 1_100);
        assert_eq!(json["partial_end_ms"], 1_600);

        let (mut machine, _) = machine();
        let event = machine.visible(source).expect("decoded update is visible");
        match event {
            LiveEvent::Update(visible) => {
                assert_eq!(visible.partial_start_ms, 1_100);
                assert_eq!(visible.partial_end_ms, 1_600);
            }
            other => panic!("expected update, got {other:?}"),
        }
    }

    #[test]
    fn invalid_session_configuration_is_rejected_without_spawning_workers() {
        let pipeline = PipelineConfig::new(
            "missing-worker",
            "missing-translation-worker",
            "missing-library",
            "missing-model",
            "missing-translation-model",
        );
        let mut config = LiveSessionConfig::new(pipeline, AudioSource::System);
        config.live_event_capacity = 0;
        let error = LiveSession::start(config)
            .err()
            .expect("invalid config must fail");
        assert!(matches!(error, LiveSessionError::InvalidConfiguration(_)));
    }

    #[test]
    fn ct2_meeting_mode_is_explicit_and_configures_real_session_inputs() {
        let pipeline = PipelineConfig::new("asr", "mt", "dll", "model", "opus");
        let mut config = LiveSessionConfig::new(pipeline.clone(), AudioSource::System);
        assert!(config.enable_ct2_meeting().is_err());
        config.pipeline = pipeline.with_ct2_cpu_asr_shared_ggml("base.bin", 2);
        assert!(config.enable_ct2_meeting().is_err());
        config = config
            .with_silero_vad(SileroVadPipelineConfig {
                runtime_dll: "ort".into(),
                model_path: "silero".into(),
                intra_op_threads: 1,
                vad: livetrans_pipeline::VadConfig::default(),
            })
            .with_speaker(LiveSpeakerConfig::new("sherpa", "ort", "model"));
        assert!(!config.streaming.ct2_meeting);
        config.enable_ct2_meeting().unwrap();
        assert!(
            config
                .pipeline
                .initial_prompt
                .as_deref()
                .is_some_and(|p| p.starts_with("English speech transcription")
                    && p.contains("Use natural sentence boundaries"))
        );
        config.pipeline.initial_prompt = Some("Customer glossary".to_string());
        config.enable_ct2_meeting().unwrap();
        assert_eq!(
            config.pipeline.initial_prompt.as_deref(),
            Some("Customer glossary")
        );
        let vad = config.silero_vad.unwrap().vad;
        assert_eq!(vad.min_silence_ms, 600);
        assert_eq!(vad.pre_roll_ms, Some(300));
        assert_eq!(vad.min_speech_ms, 250);
        assert_eq!(vad.threshold, 0.30);
        assert_eq!(config.speaker.unwrap().diarizer.threshold, 0.30);
        assert!(config.streaming.ct2_meeting);
        assert!(!config.streaming.adaptive_streaming);
    }

    #[test]
    fn energy_gate_is_default_and_silero_is_explicit() {
        let pipeline = PipelineConfig::new(
            "missing-worker",
            "missing-translation-worker",
            "missing-library",
            "missing-model",
            "missing-translation-model",
        );
        let config = LiveSessionConfig::new(pipeline, AudioSource::System);
        assert!(config.silero_vad.is_none());
        let config = config.with_silero_vad(SileroVadPipelineConfig {
            runtime_dll: "missing-onnxruntime.dll".into(),
            model_path: "missing-silero_vad_v6.onnx".into(),
            intra_op_threads: 1,
            vad: livetrans_pipeline::VadConfig::default(),
        });
        assert!(config.silero_vad.is_some());
        let error = LiveSession::start(config)
            .err()
            .expect("missing explicit VAD runtime must fail startup");
        assert!(
            matches!(error, LiveSessionError::Start(ref message) if message.contains("Silero VAD")),
            "unexpected startup error: {error}"
        );
    }

    #[test]
    fn stop_drains_saturated_event_channel_without_losing_ordered_events() {
        let (commands, command_rx) = mpsc::channel::<LiveCommand>();
        let (event_tx, event_rx) = mpsc::sync_channel::<LiveEvent>(2);
        let (ready_tx, ready_rx) = mpsc::sync_channel(1);
        let worker = thread::spawn(move || {
            ready_tx.send(()).unwrap();
            for reason in ["one", "two", "three"] {
                event_tx
                    .send(LiveEvent::Stopped {
                        reason: reason.to_string(),
                    })
                    .unwrap();
            }
            assert!(matches!(command_rx.recv(), Ok(LiveCommand::Stop)));
        });
        ready_rx.recv().unwrap();
        thread::sleep(Duration::from_millis(10));
        let mut session = LiveSession {
            commands,
            events: event_rx,
            worker: Some(worker),
            deferred: RefCell::new(VecDeque::new()),
            streaming_metrics: Arc::new(Mutex::new(StreamingMetrics::default())),
        };
        session.stop().unwrap();
        for expected in ["one", "two", "three"] {
            match session
                .recv_timeout(Duration::from_secs(1))
                .expect("drained event must stay readable")
            {
                LiveEvent::Stopped { reason } => assert_eq!(reason, expected),
                other => panic!("unexpected drained event: {other:?}"),
            }
        }
        assert!(matches!(
            session.try_recv(),
            Err(TryRecvError::Disconnected)
        ));
    }

    #[test]
    fn cumulative_streaming_metrics_are_published_from_capable_lanes() {
        struct MetricsLane(StreamingMetrics);

        impl CaptionLane for MetricsLane {
            fn push_pcm(
                &mut self,
                _stream_id: u64,
                _pcm: &[f32],
                _at_ms: u64,
            ) -> Result<StreamingUpdate, String> {
                unreachable!("metrics publication test does not push audio")
            }

            fn tick(&mut self, _stream_id: u64, _at_ms: u64) -> Result<StreamingUpdate, String> {
                unreachable!("metrics publication test does not tick")
            }

            fn finish_stream(
                &mut self,
                _stream_id: u64,
                _at_ms: u64,
            ) -> Result<StreamingUpdate, String> {
                unreachable!("metrics publication test does not finish audio")
            }

            fn metrics(&self) -> Option<StreamingMetrics> {
                Some(self.0.clone())
            }

            fn shutdown(self: Box<Self>) -> Result<(), String> {
                Ok(())
            }
        }

        let shared = Arc::new(Mutex::new(StreamingMetrics::default()));
        let expected = StreamingMetrics {
            decodes: 5,
            decode_ms_total: 27_100,
            endpoint_flushes: 4,
            finalized_captions: 4,
            translation_requests: 4,
            ..StreamingMetrics::default()
        };
        publish_streaming_metrics(&shared, &MetricsLane(expected.clone()));
        assert_eq!(*shared.lock().unwrap(), expected);

        // Test doubles without real counters must not erase an existing snapshot.
        publish_streaming_metrics(
            &shared,
            &FakeLane {
                calls: Arc::new(Mutex::new(Vec::new())),
                announce: false,
            },
        );
        assert_eq!(*shared.lock().unwrap(), expected);
    }

    struct ScriptedSpeaker {
        scripts: std::collections::VecDeque<Vec<SpeakerChange>>,
        pushes: Arc<Mutex<Vec<(u64, u64, usize)>>>,
    }

    impl SpeakerLane for ScriptedSpeaker {
        fn push_pcm(
            &mut self,
            stream_id: u64,
            start_sample: u64,
            pcm: &[f32],
        ) -> Vec<SpeakerChange> {
            self.pushes
                .lock()
                .unwrap()
                .push((stream_id, start_sample, pcm.len()));
            self.scripts.pop_front().unwrap_or_default()
        }
    }

    struct CaptionedLane;

    impl CaptionLane for CaptionedLane {
        fn push_pcm(
            &mut self,
            stream_id: u64,
            _pcm: &[f32],
            _at_ms: u64,
        ) -> Result<StreamingUpdate, String> {
            let processed = ProcessedCaption {
                id: 1,
                caption: Caption::new(0, 3000, "Two speakers.", "en", ""),
                translation: None,
                translation_error: None,
                translation_cached: false,
                no_speech_probability: None,
                avg_log_probability: None,
            };
            Ok(StreamingUpdate {
                stream_id,
                transcript: "Two speakers.".into(),
                partial: "Two speakers.".into(),
                partial_translation: String::new(),
                partial_translation_status: TranslationStatus::Idle,
                partial_revision: 0,
                partial_start_ms: 0,
                partial_end_ms: 0,
                captions: vec![processed],
                revised_captions: Vec::new(),
                decoded: true,
                asr_decode_ms: 3,
                buffered_audio_ms: 3000.0,
            })
        }

        fn tick(&mut self, stream_id: u64, at_ms: u64) -> Result<StreamingUpdate, String> {
            self.push_pcm(stream_id, &[], at_ms)
        }

        fn finish_stream(&mut self, stream_id: u64, at_ms: u64) -> Result<StreamingUpdate, String> {
            self.push_pcm(stream_id, &[], at_ms)
        }

        fn shutdown(self: Box<Self>) -> Result<(), String> {
            Ok(())
        }
    }

    fn speaker_change(initial: bool, speaker_id: usize, boundary_sample: i64) -> SpeakerChange {
        SpeakerChange {
            boundary_sample,
            speaker_id,
            window_end_sample: boundary_sample,
            initial,
            score: if initial { 1.0 } else { 0.91 },
            previous_speaker_id: (!initial).then_some(speaker_id.saturating_sub(1)),
        }
    }

    #[test]
    fn speaker_tracker_receives_only_contiguous_pcm_and_annotates_captions() {
        let pushes = Arc::new(Mutex::new(Vec::new()));
        let speaker = ScriptedSpeaker {
            pushes: Arc::clone(&pushes),
            scripts: [
                vec![speaker_change(true, 0, 1_600)],
                vec![speaker_change(false, 1, 3_200)],
            ]
            .into_iter()
            .collect(),
        };
        let mut machine = LiveMachine::new(CaptionedLane, 50).with_speaker(Some(Box::new(speaker)));
        machine.handle_audio_event(started(1), 0).unwrap();
        let first: Vec<_> = machine
            .handle_audio_event(pcm(1, 0, 1_600), 1_000)
            .unwrap()
            .into_iter()
            .filter_map(|event| match event {
                LiveEvent::Speaker(update) => Some(update),
                _ => None,
            })
            .collect();
        assert_eq!(first.len(), 1);
        assert!(first[0].initial);
        assert_eq!(first[0].speaker_id, 0);
        // The first chunk ends at wall ms 1000, so sample 1600 maps to 1000.
        assert_eq!(first[0].boundary_ms, 1_000);
        let duplicate = machine.handle_audio_event(pcm(1, 800, 800), 1_100).unwrap();
        assert!(matches!(duplicate.as_slice(), [LiveEvent::AudioGap { .. }]));
        assert_eq!(pushes.lock().unwrap().len(), 1);
        let events = machine
            .handle_audio_event(pcm(1, 3_200, 1_600), 2_000)
            .unwrap();
        assert_eq!(
            *pushes.lock().unwrap(),
            vec![(1, 0, 1_600), (1, 3_200, 1_600)]
        );
        let speaker_update = events
            .iter()
            .find_map(|event| match event {
                LiveEvent::Speaker(update) => Some(update),
                _ => None,
            })
            .expect("second speaker decision must be emitted");
        assert_eq!(speaker_update.speaker_id, 1);
        assert_eq!(speaker_update.previous_speaker_id, Some(0));
        // The first chunk anchored sample zero at wall 900. Boundary 3200
        // samples / 16 = 200 ms therefore maps to wall time 1100.
        assert_eq!(speaker_update.boundary_ms, 1_100);
        let update = events
            .iter()
            .rev()
            .find_map(|event| match event {
                LiveEvent::Update(update) => Some(update),
                _ => None,
            })
            .expect("caption update must follow the speaker decision");
        assert_eq!(update.current_speaker_id, Some(1));
        // [0,3000) overlaps S0 for 1100ms and S1 for 1900ms -> S1.
        assert_eq!(update.captions[0].speaker_id, Some(1));
        let json = serde_json::to_value(LiveEvent::Speaker(speaker_update.clone())).unwrap();
        assert_eq!(json["event"], "speaker");
        assert_eq!(json["speaker_id"], 1);
        assert_eq!(json["boundary_ms"], 1_100);
    }

    #[test]
    fn long_dialog_keeps_only_recent_speaker_changes_and_the_left_anchor() {
        let mut machine = LiveMachine::new(CaptionedLane, 50);
        for i in 0..100_000_i64 {
            machine.remember_speaker(SpeakerMark {
                speaker_id: (i % 3) as usize,
                initial: i == 0,
                boundary_ms: i * 1_000,
            });
        }
        // An entire day of changes still needs only a bounded recent timeline.
        assert!(machine.speaker_history.len() <= 122);
        assert_eq!(machine.speaker_for_range(99_879_100, 99_879_950), Some(0));
        assert_eq!(machine.speaker_for_range(99_998_900, 99_999_550), Some(0));
        // A burst of duplicate or very close timestamps cannot grow it either.
        for i in 0..10_000 {
            machine.remember_speaker(SpeakerMark {
                speaker_id: i % 2,
                initial: false,
                boundary_ms: 100_000_000,
            });
        }
        assert!(machine.speaker_history.len() <= 512);
    }

    #[test]
    fn delayed_translation_retains_speaker_after_timeline_eviction() {
        let mut machine =
            LiveMachine::new(CaptionedLane, 50).with_speaker(Some(Box::new(ScriptedSpeaker {
                scripts: Default::default(),
                pushes: Default::default(),
            })));
        machine.remember_speaker(SpeakerMark {
            speaker_id: 3,
            initial: true,
            boundary_ms: 100,
        });
        let mut update = machine.lane.tick(1, 3000).unwrap();
        let LiveEvent::Update(first) = machine.visible(update.clone()).unwrap() else {
            panic!()
        };
        assert_eq!(first.captions[0].speaker_id, Some(3));
        for i in 1..500 {
            machine.remember_speaker(SpeakerMark {
                speaker_id: 7,
                initial: false,
                boundary_ms: i * 1000 + 3000,
            });
        }
        let mut revision = update.captions.pop().unwrap();
        revision.translation_error = Some("worker stopped".into());
        update.revised_captions.push(revision);
        let LiveEvent::Update(late) = machine.visible(update).unwrap() else {
            panic!()
        };
        assert_eq!(late.captions[0].speaker_id, Some(3));
        assert!(machine.pending_speakers.is_empty());
    }

    #[test]
    fn invalid_speaker_config_is_rejected_before_starting_workers() {
        let pipeline = PipelineConfig::new(
            "missing-worker",
            "missing-translation-worker",
            "missing-library",
            "missing-model",
            "missing-translation-model",
        );
        let diarizer = SpeakerDiarizerConfig {
            threshold: 0.0,
            ..Default::default()
        };
        let speaker =
            LiveSpeakerConfig::new("missing-sherpa.dll", "missing-ort.dll", "missing.onnx")
                .with_diarizer(diarizer);
        let error = LiveSession::start(
            LiveSessionConfig::new(pipeline, AudioSource::System).with_speaker(speaker),
        )
        .err()
        .expect("invalid diarizer config must fail before spawn");
        assert!(matches!(error, LiveSessionError::InvalidConfiguration(_)));
    }

    #[test]
    fn partial_translation_changes_are_published_once_even_without_a_decode() {
        struct ScriptedLane(std::collections::VecDeque<StreamingUpdate>);

        impl CaptionLane for ScriptedLane {
            fn push_pcm(
                &mut self,
                _stream_id: u64,
                _pcm: &[f32],
                _at_ms: u64,
            ) -> Result<StreamingUpdate, String> {
                unreachable!("this test only advances through ticks")
            }

            fn tick(&mut self, _stream_id: u64, _at_ms: u64) -> Result<StreamingUpdate, String> {
                Ok(self.0.pop_front().expect("scripted tick update"))
            }

            fn finish_stream(
                &mut self,
                _stream_id: u64,
                _at_ms: u64,
            ) -> Result<StreamingUpdate, String> {
                unreachable!("this test never finishes a stream")
            }

            fn shutdown(self: Box<Self>) -> Result<(), String> {
                Ok(())
            }
        }

        let partial_update =
            |translation: &str, status: TranslationStatus, revision: u64| StreamingUpdate {
                stream_id: 1,
                partial: "Hello".into(),
                partial_translation: translation.into(),
                partial_translation_status: status,
                partial_revision: revision,
                ..StreamingUpdate::default()
            };
        let lane = ScriptedLane(
            [
                StreamingUpdate {
                    stream_id: 1,
                    partial_translation_status: TranslationStatus::Idle,
                    partial_revision: 1,
                    ..StreamingUpdate::default()
                },
                partial_update("", TranslationStatus::Pending, 1),
                partial_update("", TranslationStatus::Pending, 1),
                partial_update("你好", TranslationStatus::Translated, 1),
                partial_update("你好", TranslationStatus::Translated, 1),
                partial_update("", TranslationStatus::Pending, 2),
            ]
            .into_iter()
            .collect(),
        );
        let mut machine = LiveMachine::new(lane, 50);
        machine.handle_audio_event(started(1), 0).unwrap();

        assert!(machine.tick(900).unwrap().is_empty());
        let pending = machine.tick(1_000).unwrap();
        assert!(matches!(
            pending.as_slice(),
            [LiveEvent::Update(update)]
                if update.partial_translation.is_empty()
                    && update.partial_translation_status == TranslationStatus::Pending
        ));
        assert!(machine.tick(1_100).unwrap().is_empty());
        let translated = machine.tick(1_200).unwrap();
        assert!(matches!(
            translated.as_slice(),
            [LiveEvent::Update(update)]
                if update.partial_translation == "你好"
                    && update.partial_translation_status == TranslationStatus::Translated
                    && update.partial_revision == 1
        ));
        assert!(machine.tick(1_300).unwrap().is_empty());
        let revised = machine.tick(1_400).unwrap();
        assert!(matches!(
            revised.as_slice(),
            [LiveEvent::Update(update)]
                if update.partial_translation.is_empty()
                    && update.partial_translation_status == TranslationStatus::Pending
                    && update.partial_revision == 2
        ));
    }

    #[test]
    fn queued_translated_preview_is_published_before_the_update_replacing_it() {
        struct QueuedLane {
            queued: Vec<StreamingUpdate>,
            next: Option<StreamingUpdate>,
        }

        impl CaptionLane for QueuedLane {
            fn push_pcm(
                &mut self,
                _stream_id: u64,
                _pcm: &[f32],
                _at_ms: u64,
            ) -> Result<StreamingUpdate, String> {
                unreachable!("this test only advances through ticks")
            }

            fn tick(&mut self, _stream_id: u64, _at_ms: u64) -> Result<StreamingUpdate, String> {
                Ok(self.next.take().expect("scripted tick update"))
            }

            fn finish_stream(
                &mut self,
                _stream_id: u64,
                _at_ms: u64,
            ) -> Result<StreamingUpdate, String> {
                unreachable!("this test never finishes a stream")
            }

            fn take_queued_updates(&mut self) -> Vec<StreamingUpdate> {
                std::mem::take(&mut self.queued)
            }

            fn shutdown(self: Box<Self>) -> Result<(), String> {
                Ok(())
            }
        }

        let preview = StreamingUpdate {
            stream_id: 1,
            partial: "Hello".into(),
            partial_translation: "你好".into(),
            partial_translation_status: TranslationStatus::Translated,
            partial_revision: 1,
            ..StreamingUpdate::default()
        };
        let replacement = StreamingUpdate {
            stream_id: 1,
            decoded: true,
            partial: "Hello there".into(),
            partial_translation_status: TranslationStatus::Pending,
            partial_revision: 2,
            ..StreamingUpdate::default()
        };
        let lane = QueuedLane {
            queued: vec![preview],
            next: Some(replacement),
        };
        let mut machine = LiveMachine::new(lane, 50);
        machine.handle_audio_event(started(1), 0).unwrap();

        let events = machine.tick(1_000).unwrap();
        match events.as_slice() {
            [LiveEvent::Update(first), LiveEvent::Update(second)] => {
                assert_eq!(first.partial, "Hello");
                assert_eq!(first.partial_translation, "你好");
                assert_eq!(
                    first.partial_translation_status,
                    TranslationStatus::Translated
                );
                assert_eq!(first.partial_revision, 1);
                assert_eq!(second.partial, "Hello there");
                assert_eq!(second.partial_translation, "");
                assert_eq!(
                    second.partial_translation_status,
                    TranslationStatus::Pending
                );
                assert_eq!(second.partial_revision, 2);
                assert!(second.decoded);
            }
            other => panic!("expected preview then replacement, got {other:?}"),
        }
    }

    #[test]
    fn queued_partial_translation_tokens_are_published_in_order_before_the_replacement() {
        struct QueuedLane {
            queued: Vec<StreamingUpdate>,
            next: Option<StreamingUpdate>,
        }

        impl CaptionLane for QueuedLane {
            fn push_pcm(
                &mut self,
                _stream_id: u64,
                _pcm: &[f32],
                _at_ms: u64,
            ) -> Result<StreamingUpdate, String> {
                unreachable!("this test only advances through ticks")
            }

            fn tick(&mut self, _stream_id: u64, _at_ms: u64) -> Result<StreamingUpdate, String> {
                Ok(self.next.take().expect("scripted tick update"))
            }

            fn finish_stream(
                &mut self,
                _stream_id: u64,
                _at_ms: u64,
            ) -> Result<StreamingUpdate, String> {
                unreachable!("this test never finishes a stream")
            }

            fn take_queued_updates(&mut self) -> Vec<StreamingUpdate> {
                std::mem::take(&mut self.queued)
            }

            fn shutdown(self: Box<Self>) -> Result<(), String> {
                Ok(())
            }
        }

        let token = |translation: &str, status: TranslationStatus| StreamingUpdate {
            stream_id: 1,
            partial: "Hello".into(),
            partial_translation: translation.into(),
            partial_translation_status: status,
            partial_revision: 1,
            ..StreamingUpdate::default()
        };
        let replacement = StreamingUpdate {
            stream_id: 1,
            decoded: true,
            partial: "Hello there".into(),
            partial_translation_status: TranslationStatus::Pending,
            partial_revision: 2,
            ..StreamingUpdate::default()
        };
        let lane = QueuedLane {
            queued: vec![
                token("你", TranslationStatus::Pending),
                token("你好", TranslationStatus::Pending),
                token("你好。", TranslationStatus::Translated),
            ],
            next: Some(replacement),
        };
        let mut machine = LiveMachine::new(lane, 50);
        machine.handle_audio_event(started(1), 0).unwrap();

        let events = machine.tick(1_000).unwrap();
        match events.as_slice() {
            [
                LiveEvent::Update(first),
                LiveEvent::Update(second),
                LiveEvent::Update(third),
                LiveEvent::Update(last),
            ] => {
                assert_eq!(first.partial_translation, "你");
                assert_eq!(first.partial_translation_status, TranslationStatus::Pending);
                assert_eq!(first.partial, "Hello");
                assert_eq!(second.partial_translation, "你好");
                assert_eq!(
                    second.partial_translation_status,
                    TranslationStatus::Pending
                );
                assert_eq!(third.partial_translation, "你好。");
                assert_eq!(
                    third.partial_translation_status,
                    TranslationStatus::Translated
                );
                assert_eq!(third.partial, "Hello");
                assert_eq!(last.partial, "Hello there");
                assert!(last.decoded);
                assert_eq!(last.partial_translation, "");
                assert_eq!(last.partial_translation_status, TranslationStatus::Pending);
                assert_eq!(last.partial_revision, 2);
            }
            other => panic!("expected token snapshots then replacement, got {other:?}"),
        }
    }
}
