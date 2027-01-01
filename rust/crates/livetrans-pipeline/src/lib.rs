//! Rust-owned composition of the isolated inference boundaries.
//!
//! This crate deliberately sits above `livetrans-engine` and
//! `livetrans-translation`: each child supervisor owns exactly one native
//! backend process, and this layer owns the lifecycle, caption normalization,
//! ordered English→Simplified-Chinese fill-in, and a bounded session cache.
//! It consumes 16 kHz mono f32 PCM already produced by the audio boundary.
//! Streaming VAD, partial captions, scheduling and persistence are later
//! production waves and are not claimed by this slice.

use std::collections::{HashMap, VecDeque};
use std::fmt;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use livetrans_core::{
    Caption, DEFAULT_TRANSLATION_MAX_PENDING, PipelineMetrics, TranslationAdmission,
    TranslationJob, TranslationJobLedger,
};
pub use livetrans_core::{SemanticSegmenter, TranslationStatus};
pub use livetrans_cpu_asr::whisper_text_guard::INITIAL_PROMPT as ORIGINAL_WHISPER_PROMPT;
use livetrans_cpu_asr::{CpuAsrConfig, CpuWhisperAsr, GatedPass};
use livetrans_engine::{Backend, DecodedInfo, EngineError, LoadedInfo, Segment, WhisperSupervisor};
use livetrans_translation::TranslationOutput;
use livetrans_translation::worker::{
    LoadedTranslationInfo, TranslationSupervisor, TranslationWorkerError,
};
pub use livetrans_vad::VadConfig;
use livetrans_vad::VadError;

mod incremental;
pub use incremental::{IncrementalCommitPolicy, IncrementalUpdate, StableCaption};
mod streaming;
pub mod translation_owner;
pub use streaming::{
    DEFAULT_DECODE_INTERVAL_MS, DEFAULT_ENDPOINT_SILENCE_MS, DEFAULT_ENERGY_THRESHOLD,
    DEFAULT_MAX_UTTERANCE_MS, DEFAULT_MIN_DECODE_AUDIO_MS, IncrementalCaptionPipeline,
    SileroVadPipelineConfig, StreamingConfig, StreamingMetrics, StreamingUpdate,
};
use translation_owner::{
    TranslationCompletion, TranslationOwner, TranslationOwnerStats, TranslationTicket,
};

pub const SAMPLE_RATE_HZ: u32 = 16_000;
pub const SOURCE_LANGUAGE: &str = "en";
pub const TARGET_LANGUAGE: &str = "zh-CN";
pub const CAPTION_LANGUAGE: &str = "en";
pub const MAX_ASR_THREADS: u32 = 16;
pub const MAX_TRANSLATION_THREADS: usize = 8;
/// The original Dart session service keys each utterance together with the
/// three preceding final source utterances, each truncated to its last 512
/// UTF-16 code units.
pub const TRANSLATION_CONTEXT_SENTENCES: usize = livetrans_core::TRANSLATION_CONTEXT_LINES;
pub const TRANSLATION_CONTEXT_CHAR_LIMIT: usize = livetrans_core::TRANSLATION_CONTEXT_TAIL_UNITS;
/// LiveTrans v1.0.0's Dart translation service keeps 512 recently used
/// normalized-utterance entries. The worker has its own smaller native cache;
/// this is the session-level cache owned by the Rust pipeline.
pub const DEFAULT_TRANSLATION_CACHE_CAPACITY: usize = 512;

/// Paths and bounded runtime choices for one caption pipeline lane.
///
/// The ASR worker holds exactly one whisper.cpp model for its lifetime. The
/// translation worker is a separate process because CTranslate2/Opus-MT is a
/// different native engine; no alternate or online translation backend exists.
#[derive(Debug, Clone)]
pub struct PipelineConfig {
    pub asr_worker: PathBuf,
    pub translation_worker: PathBuf,
    pub asr_library: PathBuf,
    pub asr_model: PathBuf,
    pub translation_model_dir: PathBuf,
    pub backend: Backend,
    pub asr_threads: u32,
    pub translation_threads: usize,
    pub timeout: Duration,
    pub initial_prompt: Option<String>,
    pub translation_cache_capacity: usize,
    /// Explicit opt-in to the native CTranslate2 CPU backend using an already
    /// materialized CT2 Whisper directory. `None` keeps the whisper.cpp worker
    /// path unchanged. This does not convert LiveTrans' shared GGML snapshot.
    pub cpu_asr: Option<CpuAsrPipelineConfig>,
    /// Optional Base snapshot for short speculative CPU Large previews.
    /// It is never used for agreement, segmentation, or final recognition.
    pub cpu_preview_model: Option<PathBuf>,
}

/// CTranslate2 CPU ASR options for one pipeline lane. The lane owns the single
/// loaded model on its worker thread and drops it before a replacement starts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CpuAsrPipelineConfig {
    pub model_source: CpuAsrModelSource,
    pub beam_size: usize,
}

/// Input used to construct the single CPU CTranslate2 Whisper model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CpuAsrModelSource {
    /// A complete CTranslate2 model directory already on disk.
    MaterializedDirectory(PathBuf),
    /// A verified shared FP16 GGML snapshot. Weights are converted into a CT2
    /// model stream in memory when the lane starts; no cache is written.
    SharedGgml(PathBuf),
}

impl CpuAsrModelSource {
    fn path(&self) -> &std::path::Path {
        match self {
            Self::MaterializedDirectory(path) | Self::SharedGgml(path) => path,
        }
    }
}

/// Actual ASR provider behind a pipeline's diagnostic `LoadedInfo`. The legacy
/// `asr.backend` field remains `Cpu` for both CPU providers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum AsrRuntimeKind {
    WhisperCpp,
    Ct2Cpu,
}

impl fmt::Display for AsrRuntimeKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::WhisperCpp => "whisper.cpp",
            Self::Ct2Cpu => "ctranslate2-cpu",
        })
    }
}

impl PipelineConfig {
    pub fn new(
        asr_worker: impl Into<PathBuf>,
        translation_worker: impl Into<PathBuf>,
        asr_library: impl Into<PathBuf>,
        asr_model: impl Into<PathBuf>,
        translation_model_dir: impl Into<PathBuf>,
    ) -> Self {
        Self {
            asr_worker: asr_worker.into(),
            translation_worker: translation_worker.into(),
            asr_library: asr_library.into(),
            asr_model: asr_model.into(),
            translation_model_dir: translation_model_dir.into(),
            backend: Backend::Cpu,
            asr_threads: 4,
            translation_threads: 4,
            timeout: Duration::from_secs(180),
            initial_prompt: None,
            translation_cache_capacity: DEFAULT_TRANSLATION_CACHE_CAPACITY,
            cpu_asr: None,
            cpu_preview_model: None,
        }
    }

    /// Opt into CTranslate2 CPU Whisper for this lane. `model_dir` must be an
    /// already materialized CT2 model directory; no download or conversion is
    /// performed here.
    pub fn with_ct2_cpu_asr(mut self, model_dir: impl Into<PathBuf>, beam_size: usize) -> Self {
        self.cpu_asr = Some(CpuAsrPipelineConfig {
            model_source: CpuAsrModelSource::MaterializedDirectory(model_dir.into()),
            beam_size,
        });
        self
    }

    /// Opt into the same CTranslate2 CPU INT8 provider while loading directly
    /// from a verified shared FP16 GGML snapshot in memory. No materialized
    /// model directory or converted cache is created.
    pub fn with_ct2_cpu_asr_shared_ggml(
        mut self,
        ggml_path: impl Into<PathBuf>,
        beam_size: usize,
    ) -> Self {
        self.cpu_asr = Some(CpuAsrPipelineConfig {
            model_source: CpuAsrModelSource::SharedGgml(ggml_path.into()),
            beam_size,
        });
        self
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct PipelineInfo {
    pub asr: LoadedInfo,
    pub translator: LoadedTranslationInfo,
    pub asr_runtime: AsrRuntimeKind,
}

#[derive(Debug)]
pub enum PipelineError {
    InvalidConfiguration(String),
    EmptyAudio,
    InvalidPcm(&'static str),
    InvalidSegmentTiming {
        index: usize,
        start_ms: f64,
        end_ms: f64,
    },
    AsrSpawn(EngineError),
    AsrLoad(EngineError),
    AsrDecode(EngineError),
    CpuAsrLoad(String),
    CpuAsrDecode(String),
    Vad(VadError),
    TranslationOwnerSpawn(std::io::Error),
    TranslationSpawn(TranslationWorkerError),
    TranslationLoad(TranslationWorkerError),
    Shutdown {
        asr: Option<String>,
        translation: Option<String>,
    },
}

impl fmt::Display for PipelineError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfiguration(reason) => {
                write!(formatter, "invalid pipeline configuration: {reason}")
            }
            Self::EmptyAudio => formatter.write_str("cannot process empty audio"),
            Self::InvalidPcm(reason) => write!(formatter, "invalid PCM: {reason}"),
            Self::InvalidSegmentTiming {
                index,
                start_ms,
                end_ms,
            } => write!(
                formatter,
                "ASR segment {index} has invalid timing: {start_ms}..{end_ms} ms"
            ),
            Self::AsrSpawn(error) => write!(formatter, "failed to spawn ASR worker: {error}"),
            Self::AsrLoad(error) => write!(formatter, "failed to load whisper.cpp model: {error}"),
            Self::AsrDecode(error) => write!(formatter, "ASR decode failed: {error}"),
            Self::CpuAsrLoad(error) => {
                write!(formatter, "failed to load CTranslate2 CPU ASR: {error}")
            }
            Self::CpuAsrDecode(error) => {
                write!(formatter, "CTranslate2 CPU ASR decode failed: {error}")
            }
            Self::Vad(error) => write!(formatter, "Silero VAD failed: {error}"),
            Self::TranslationOwnerSpawn(error) => {
                write!(formatter, "failed to spawn translation owner: {error}")
            }
            Self::TranslationSpawn(error) => {
                write!(formatter, "failed to spawn translation worker: {error}")
            }
            Self::TranslationLoad(error) => {
                write!(formatter, "failed to load translation model: {error}")
            }
            Self::Shutdown { asr, translation } => {
                write!(formatter, "pipeline shutdown was incomplete")?;
                if let Some(error) = asr {
                    write!(formatter, "; ASR worker: {error}")?;
                }
                if let Some(error) = translation {
                    write!(formatter, "; translation worker: {error}")?;
                }
                Ok(())
            }
        }
    }
}

impl std::error::Error for PipelineError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::AsrSpawn(error) | Self::AsrLoad(error) | Self::AsrDecode(error) => Some(error),
            Self::Vad(error) => Some(error),
            Self::TranslationOwnerSpawn(error) => Some(error),
            Self::TranslationSpawn(error) | Self::TranslationLoad(error) => Some(error),
            _ => None,
        }
    }
}

/// A single finalized ASR result paired with its optional translation.
///
/// A rejected or failed translation keeps the English source and records the
/// error; it never discards the recognized speech and never invokes another
/// translator. `translation_cached` is true only when no worker request was
/// sent for this caption.
#[derive(Debug, Clone, PartialEq)]
pub struct ProcessedCaption {
    pub id: u64,
    pub caption: Caption,
    pub translation: Option<TranslationOutput>,
    pub translation_error: Option<String>,
    pub translation_cached: bool,
    pub no_speech_probability: Option<f64>,
    pub avg_log_probability: Option<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PipelineRun {
    pub audio_ms: f64,
    pub asr_decode_ms: u64,
    pub elapsed_ms: f64,
    pub translation_requests: usize,
    pub translation_cache_hits: usize,
    pub captions: Vec<ProcessedCaption>,
}

/// Session-level translation cache backed by the original
/// `TranslationJobLedger` (normalized utterance + provisional flag + bounded
/// history identity, true LRU cache, in-flight/queue bookkeeping and request
/// counters). `None` is the original `cacheCapacity == 0` bypass.
///
/// The pipeline's translation lane is synchronous (one worker request at a
/// time), so the ledger queue never holds more than the job just admitted.
struct TranslationCache {
    ledger: Option<TranslationJobLedger>,
}

fn cached_translation_output(text: String) -> TranslationOutput {
    TranslationOutput {
        text,
        score: None,
        source_pieces: 0,
        inference_ms: 0.0,
    }
}

impl TranslationCache {
    fn new(capacity: usize) -> Self {
        Self {
            ledger: (capacity > 0)
                .then(|| TranslationJobLedger::new(DEFAULT_TRANSLATION_MAX_PENDING, capacity)),
        }
    }

    /// Admit one final utterance, returning `None` when caching is disabled.
    fn admit(&mut self, source: &str, context: &[String]) -> Option<TranslationAdmission> {
        self.ledger
            .as_mut()
            .map(|ledger| ledger.admit(source, false, context))
    }

    /// Take the job just queued by `admit` (synchronous lane: always the next).
    fn begin(&mut self) -> Option<TranslationJob> {
        self.ledger.as_mut()?.begin_next()
    }

    fn complete(&mut self, key: &str, translation: &str) {
        if let Some(ledger) = self.ledger.as_mut() {
            ledger.complete(key, translation);
        }
    }

    fn fail(&mut self, key: &str) {
        if let Some(ledger) = self.ledger.as_mut() {
            ledger.fail(key);
        }
    }

    #[cfg(test)]
    fn get(&mut self, source: &str) -> Option<String> {
        self.get_with_context(source, &[])
    }

    #[cfg(test)]
    fn get_with_context(&mut self, source: &str, context: &[String]) -> Option<String> {
        match self.admit(source, context)? {
            TranslationAdmission::Cached(text) => Some(text),
            TranslationAdmission::Queued(_) => {
                if let Some(job) = self.begin() {
                    self.fail(&job.key);
                }
                None
            }
            _ => None,
        }
    }

    #[cfg(test)]
    fn insert(&mut self, source: String, output: TranslationOutput) {
        self.insert_with_context(&source, &[], output);
    }

    #[cfg(test)]
    fn insert_with_context(&mut self, source: &str, context: &[String], output: TranslationOutput) {
        if let Some(TranslationAdmission::Queued(_)) = self.admit(source, context)
            && let Some(job) = self.begin()
        {
            self.complete(&job.key, &output.text);
        }
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.ledger
            .as_ref()
            .map_or(0, TranslationJobLedger::cache_len)
    }
}

/// The ASR provider is chosen once when a lane starts. No fallback switches a
/// failed CPU lane to whisper.cpp (or the reverse), and both variants own at
/// most one loaded recognition model.
enum AsrRuntime {
    Whisper(Box<WhisperSupervisor>),
    Ct2(Box<CpuWhisperAsr>),
}

impl AsrRuntime {
    fn shutdown(self) -> Result<(), String> {
        match self {
            Self::Whisper(supervisor) => supervisor.shutdown().map_err(|error| error.to_string()),
            Self::Ct2(model) => {
                drop(model);
                Ok(())
            }
        }
    }
}

/// Current provisional translation of the unfinished preview. `revision`
/// advances whenever the partial text is retracted or changed, so a result for
/// an older draft can be discarded by the owner before it reaches the UI.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PartialTranslation {
    pub revision: u64,
    pub translation: String,
    pub status: TranslationStatus,
}

/// Result of one provisional request on the asynchronous owner.
struct PendingPartialTranslation {
    revision: u64,
    text: String,
}

/// Dart `RealtimePipeline._translationTick` retry gate.
///
/// A pending draft is submitted once per key; the 500 ms timer only delays a
/// *different* draft. A failed draft is not pending, so the same text is not
/// retried until a new revision arrives — matching the original pipeline.
fn should_attempt_partial_translation(
    status: TranslationStatus,
    last_key: Option<&str>,
    last_attempt_ms: Option<u64>,
    key: &str,
    at_ms: u64,
) -> bool {
    status == TranslationStatus::Pending
        && last_key != Some(key)
        && !last_attempt_ms.is_some_and(|last| at_ms.saturating_sub(last) < 500)
}

/// Owns one ASR backend and one translation supervisor for a serial lane.
pub struct CaptionPipeline {
    engine: AsrRuntime,
    /// Present in the original blocking lane. `start_async` moves the worker
    /// behind the shared mutex below so its background owner can call it.
    translator: Option<TranslationSupervisor>,
    shared_translator: Option<Arc<Mutex<TranslationSupervisor>>>,
    translation_owner: Option<TranslationOwner>,
    pending_translations: HashMap<u64, ProcessedCaption>,
    partial_translation: PartialTranslation,
    partial_text: String,
    pending_partial_translations: HashMap<u64, PendingPartialTranslation>,
    /// Token-boundary provisional snapshots produced while draining owner
    /// channels. The streaming layer turns each one into a preview update so
    /// text already translated before the next blocking decode is not lost.
    partial_snapshots: Vec<PartialTranslation>,
    last_partial_attempt_key: Option<String>,
    last_partial_attempt_ms: Option<u64>,
    info: PipelineInfo,
    translation_cache: TranslationCache,
    next_id: u64,
    asr_threads: u32,
    initial_prompt: Option<String>,
    recent_source_context: VecDeque<String>,
    /// Dart `RealtimePipeline.metrics` (`PipelineMetrics`, 512-sample bounded
    /// window per stage). The synchronous Rust lane records the stages that
    /// exist here: `asr`, `translationService` and `translationTotal`. The
    /// async queue / first-token / attempt stages are not applicable yet.
    metrics: PipelineMetrics,
}

impl CaptionPipeline {
    /// Spawn and load both isolated workers. If either side fails, the other
    /// supervisor is dropped/shut down before returning the error.
    pub fn start(config: PipelineConfig) -> Result<Self, PipelineError> {
        validate_config(&config)?;
        let (engine, asr, asr_runtime) = match &config.cpu_asr {
            Some(cpu) => {
                let started = Instant::now();
                let cpu_config = CpuAsrConfig {
                    threads: config.asr_threads as usize,
                    beam_size: cpu.beam_size,
                    initial_prompt: config.initial_prompt.clone(),
                };
                let model = match &cpu.model_source {
                    CpuAsrModelSource::MaterializedDirectory(path) => {
                        CpuWhisperAsr::load(path, cpu_config)
                    }
                    CpuAsrModelSource::SharedGgml(path) => {
                        CpuWhisperAsr::load_from_shared_ggml(path, cpu_config)
                    }
                }
                .map_err(|error| PipelineError::CpuAsrLoad(error.to_string()))?;
                let info = LoadedInfo {
                    backend: Backend::Cpu,
                    device: Some("CTranslate2 CPU INT8".into()),
                    load_ms: started.elapsed().as_millis() as u64,
                    abi_version: 0,
                };
                (
                    AsrRuntime::Ct2(Box::new(model)),
                    info,
                    AsrRuntimeKind::Ct2Cpu,
                )
            }
            None => {
                let mut engine = WhisperSupervisor::spawn(&config.asr_worker, config.timeout)
                    .map_err(PipelineError::AsrSpawn)?;
                let asr = match engine.load(&config.asr_library, &config.asr_model, config.backend)
                {
                    Ok(info) => info,
                    Err(error) => {
                        let _ = engine.shutdown();
                        return Err(PipelineError::AsrLoad(error));
                    }
                };
                (
                    AsrRuntime::Whisper(Box::new(engine)),
                    asr,
                    AsrRuntimeKind::WhisperCpp,
                )
            }
        };
        let mut translator =
            match TranslationSupervisor::spawn(&config.translation_worker, config.timeout) {
                Ok(supervisor) => supervisor,
                Err(error) => {
                    let _ = engine.shutdown();
                    return Err(PipelineError::TranslationSpawn(error));
                }
            };
        let translator_info =
            match translator.load(&config.translation_model_dir, config.translation_threads) {
                Ok(info) => info,
                Err(error) => {
                    let _ = translator.shutdown();
                    let _ = engine.shutdown();
                    return Err(PipelineError::TranslationLoad(error));
                }
            };
        Ok(Self {
            engine,
            translator: Some(translator),
            shared_translator: None,
            translation_owner: None,
            pending_translations: HashMap::new(),
            partial_translation: PartialTranslation::default(),
            partial_text: String::new(),
            pending_partial_translations: HashMap::new(),
            partial_snapshots: Vec::new(),
            last_partial_attempt_key: None,
            last_partial_attempt_ms: None,
            info: PipelineInfo {
                asr,
                translator: translator_info,
                asr_runtime,
            },
            translation_cache: TranslationCache::new(config.translation_cache_capacity),
            next_id: 1,
            asr_threads: config.asr_threads,
            initial_prompt: config.initial_prompt,
            recent_source_context: VecDeque::with_capacity(TRANSLATION_CONTEXT_SENTENCES),
            metrics: PipelineMetrics::new(),
        })
    }

    pub fn info(&self) -> &PipelineInfo {
        &self.info
    }

    /// Start the same ASR + Opus-MT lane, but move translation onto the
    /// asynchronous `TranslationOwner`. Final captions are returned
    /// immediately without a translation; callers collect later revisions
    /// from [`CaptionPipeline::drain_translation_updates`].
    pub fn start_async(config: PipelineConfig) -> Result<Self, PipelineError> {
        let mut pipeline = Self::start(config)?;
        let Some(ledger) = pipeline.translation_cache.ledger.take() else {
            return Err(PipelineError::InvalidConfiguration(
                "asynchronous translation requires a positive cache capacity".into(),
            ));
        };
        let supervisor = pipeline
            .translator
            .take()
            .expect("blocking translator exists after CaptionPipeline::start");
        let shared = Arc::new(Mutex::new(supervisor));
        let worker_supervisor = Arc::clone(&shared);
        let owner = TranslationOwner::spawn_streaming(
            ledger,
            move |text, context, provisional, on_partial| {
                let mut translator = worker_supervisor
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                if provisional {
                    translator
                        .translate_provisional_with_context(
                            SOURCE_LANGUAGE,
                            TARGET_LANGUAGE,
                            text,
                            context,
                            on_partial,
                        )
                        .map(|output| output.text)
                        .map_err(|error| error.to_string())
                } else {
                    translator
                        .translate_with_context(SOURCE_LANGUAGE, TARGET_LANGUAGE, text, context)
                        .map(|output| output.text)
                        .map_err(|error| error.to_string())
                }
            },
        )
        .map_err(PipelineError::TranslationOwnerSpawn)?;
        pipeline.shared_translator = Some(shared);
        pipeline.translation_owner = Some(owner);
        Ok(pipeline)
    }

    /// Whether this lane defers translations to its background owner.
    pub fn uses_async_translation(&self) -> bool {
        self.translation_owner.is_some()
    }

    /// Ledger/worker counters for the asynchronous translation owner.
    pub fn translation_owner_stats(&self) -> Option<TranslationOwnerStats> {
        self.translation_owner.as_ref().map(TranslationOwner::stats)
    }

    /// Snapshot of the visible provisional translation. The blocking lane
    /// never produces one and keeps the default Idle state.
    pub fn partial_translation(&self) -> PartialTranslation {
        self.partial_translation.clone()
    }

    /// Text of the unfinished preview the owner's provisional answer belongs
    /// to. A blocking decode can finish translation while the next hypothesis
    /// is already replacing this draft, so the lane captures the pair before
    /// advancing the revision.
    pub fn partial_text(&self) -> &str {
        &self.partial_text
    }

    /// Retract the preview draft. Advancing the revision makes any in-flight
    /// provisional answer stale; its token is removed from the waiter map, so
    /// the late completion is ignored when it is later drained.
    pub(crate) fn reset_partial_translation(&mut self) {
        self.partial_translation.revision = self.partial_translation.revision.saturating_add(1);
        self.partial_translation.translation.clear();
        self.partial_translation.status = TranslationStatus::Idle;
        self.partial_text.clear();
        self.pending_partial_translations.clear();
        self.partial_snapshots.clear();
        self.last_partial_attempt_key = None;
        self.last_partial_attempt_ms = None;
    }

    /// Advance the Dart-compatible provisional translation tick.
    ///
    /// The original pipeline checks its 500 ms timer: when the preview text
    /// differs from the last attempt it submits one provisional request, then
    /// copies a successful translation into the same preview while its
    /// revision still matches. A failed draft is not retried until the text
    /// changes. `at_ms` is the caller's monotonic clock.
    pub(crate) fn observe_partial_translation(&mut self, text: &str, at_ms: u64) {
        if text != self.partial_text {
            self.partial_translation.revision = self.partial_translation.revision.saturating_add(1);
            self.partial_text.clear();
            self.partial_text.push_str(text);
            self.partial_translation.translation.clear();
            self.partial_snapshots.clear();
            self.partial_translation.status =
                if self.translation_owner.is_some() && !text.trim().is_empty() {
                    TranslationStatus::Pending
                } else {
                    TranslationStatus::Idle
                };
        }
        if self.translation_owner.is_none() || self.partial_text.trim().is_empty() {
            return;
        }
        let key = format!(
            "{}|{}",
            self.partial_translation.revision, self.partial_text
        );
        if !should_attempt_partial_translation(
            self.partial_translation.status,
            self.last_partial_attempt_key.as_deref(),
            self.last_partial_attempt_ms,
            &key,
            at_ms,
        ) {
            return;
        }
        self.last_partial_attempt_key = Some(key);
        self.last_partial_attempt_ms = Some(at_ms);
        let context: Vec<String> = self.recent_source_context.iter().cloned().collect();
        let revision = self.partial_translation.revision;
        let text = self.partial_text.clone();
        let ticket = self
            .translation_owner
            .as_ref()
            .expect("provisional translation requires the asynchronous owner")
            .submit_provisional(&text, &context);
        match ticket {
            TranslationTicket::Cached(translated) => {
                if self.partial_translation.revision == revision && self.partial_text == text {
                    self.partial_translation.translation = translated;
                    self.partial_translation.status = TranslationStatus::Translated;
                }
            }
            TranslationTicket::Pending(token) => {
                self.pending_partial_translations
                    .insert(token, PendingPartialTranslation { revision, text });
            }
            TranslationTicket::QueueFull | TranslationTicket::Stopped => {
                if self.partial_translation.revision == revision {
                    self.partial_translation.translation.clear();
                    self.partial_translation.status = TranslationStatus::Failed;
                }
            }
            TranslationTicket::EmptyText => {}
        }
    }

    pub fn asr_runtime(&self) -> AsrRuntimeKind {
        self.info.asr_runtime
    }

    /// Bounded per-stage timing summaries, matching Dart
    /// `PipelineMetrics.record` (`asr` decode, translation service time and
    /// end-to-end segment translation time in the synchronous lane).
    pub fn pipeline_metrics(&self) -> &PipelineMetrics {
        &self.metrics
    }

    /// Decode one PCM window through the single provider chosen at startup.
    /// Used by both complete-window processing and the incremental lane so the
    /// provider choice and metrics cannot diverge.
    pub(crate) fn decode_asr(
        &mut self,
        pcm: &[f32],
        gated: Option<GatedPass>,
        speech_confirmed: bool,
    ) -> Result<DecodedInfo, PipelineError> {
        let gpu_draft = gated == Some(GatedPass::Draft) && self.info.asr.backend == Backend::Vulkan;
        // The stock multi-sentence instruction can suppress a short prefix.
        // Keep user prompts and restore full context on all longer passes.
        let prompt = self
            .initial_prompt
            .as_deref()
            .filter(|p| !gpu_draft || pcm.len() > 16_000 || *p != ORIGINAL_WHISPER_PROMPT);
        let decoded = match &mut self.engine {
            AsrRuntime::Whisper(engine) => engine
                .decode(
                    pcm,
                    self.asr_threads,
                    prompt,
                    // Spend the full beam on endpoints. A provisional decode
                    // will be replaced as soon as more speech arrives.
                    gpu_draft.then_some(2),
                    None,
                    None,
                    None,
                )
                .map_err(PipelineError::AsrDecode),
            AsrRuntime::Ct2(model) => {
                let transcript = if let Some(pass) = gated {
                    model.transcribe_window(pcm, SOURCE_LANGUAGE, pass, speech_confirmed)
                } else {
                    model.transcribe(pcm, Some(SOURCE_LANGUAGE))
                }
                .map_err(|error| PipelineError::CpuAsrDecode(error.to_string()))?;
                Ok(DecodedInfo {
                    decode_ms: transcript.elapsed_ms.round() as u64,
                    segments: transcript
                        .segments
                        .into_iter()
                        .map(|segment| Segment {
                            text: segment.text,
                            start_ms: f64::from(segment.start_seconds) * 1000.0,
                            end_ms: f64::from(segment.end_seconds) * 1000.0,
                            no_speech_probability: segment.no_speech_probability.map(f64::from),
                            avg_log_probability: segment.avg_log_probability.map(f64::from),
                        })
                        .collect(),
                })
            }
        }?;
        self.metrics
            .record("asr", decoded.decode_ms.min(i64::MAX as u64) as i64);
        Ok(decoded)
    }

    /// Translate one finalized streaming sentence and assign its caption id.
    /// Text that already has a real translation is reused from the bounded
    /// cache; no second model or online service is ever contacted.
    pub(crate) fn finalize_stream_caption(&mut self, stable: StableCaption) -> ProcessedCaption {
        self.caption_for_segment(TimedSegment {
            text: stable.text,
            start_ms: stable.start_ms,
            end_ms: stable.end_ms,
            no_speech_probability: stable.no_speech_probability,
            avg_log_probability: stable.avg_log_probability,
        })
        .0
    }

    /// Final streaming sentence for a lane started with
    /// [`CaptionPipeline::start_async`]. A cache miss returns the English
    /// caption immediately with an empty translation and registers its token;
    /// the translated copy arrives later from
    /// [`CaptionPipeline::drain_translation_updates`] with the same id.
    pub(crate) fn finalize_stream_caption_async(
        &mut self,
        stable: StableCaption,
    ) -> ProcessedCaption {
        let id = self.next_id;
        self.next_id = self.next_id.saturating_add(1);
        let context: Vec<String> = self.recent_source_context.iter().cloned().collect();
        // Dart `_appendFinal` reuses a finished draft when the final text is
        // identical (`identify` by caption id/text, no token streaming). The
        // preview is the next caption id, so this final would otherwise pay
        // for the same translation a second time.
        let reused_draft = (self.partial_translation.status == TranslationStatus::Translated
            && !self.partial_translation.translation.is_empty()
            && self.partial_text.trim() == stable.text.trim())
        .then(|| self.partial_translation.translation.clone());
        let ticket = if reused_draft.is_some() {
            TranslationTicket::EmptyText
        } else {
            self.translation_owner
                .as_ref()
                .expect("async caption requires CaptionPipeline::start_async")
                .submit(&stable.text, &context)
        };
        let mut translation = None;
        let mut translation_error = None;
        let mut translation_cached = false;
        let mut pending_token = None;
        if let Some(text) = reused_draft {
            translation_cached = true;
            translation = Some(cached_translation_output(text));
        } else {
            match ticket {
                TranslationTicket::Cached(text) => {
                    translation_cached = true;
                    translation = Some(cached_translation_output(text));
                }
                TranslationTicket::Pending(token) => pending_token = Some(token),
                TranslationTicket::EmptyText => {}
                TranslationTicket::QueueFull => {
                    translation_error = Some("translation queue is full".into());
                }
                TranslationTicket::Stopped => {
                    translation_error = Some("translation owner stopped".into());
                }
            }
        }
        if self.recent_source_context.len() == TRANSLATION_CONTEXT_SENTENCES {
            self.recent_source_context.pop_front();
        }
        self.recent_source_context.push_back(stable.text.clone());
        let translated_text = translation
            .as_ref()
            .map(|output| output.text.clone())
            .unwrap_or_default();
        let caption = Caption::new(
            stable.start_ms,
            stable.end_ms,
            stable.text,
            CAPTION_LANGUAGE,
            translated_text,
        );
        let processed = ProcessedCaption {
            id,
            caption,
            translation,
            translation_error,
            translation_cached,
            no_speech_probability: stable.no_speech_probability,
            avg_log_probability: stable.avg_log_probability,
        };
        if let Some(token) = pending_token {
            self.pending_translations.insert(token, processed.clone());
        }
        processed
    }

    /// Collect completed translations without blocking. Each item repeats the
    /// original caption id and source text so callers can replace the pending
    /// row in place. Requires a lane started with
    /// [`CaptionPipeline::start_async`]; the blocking lane returns an empty
    /// vector because it already fills translations before returning a caption.
    pub fn drain_translation_updates(&mut self) -> Vec<ProcessedCaption> {
        self.drain_partial_translation_tokens();
        let mut updates = Vec::new();
        loop {
            let completion = self
                .translation_owner
                .as_mut()
                .and_then(TranslationOwner::try_next);
            let Some(completion) = completion else {
                break;
            };
            if let Some(update) = self.apply_owner_completion(completion) {
                updates.push(update);
            }
        }
        updates
    }

    /// Apply every token-boundary provisional report currently queued by the
    /// owner. Draft tokens keep the Dart `pending` status until the complete
    /// provisional answer arrives; only a non-empty visible translation whose
    /// revision/text still matches the preview becomes a snapshot.
    fn drain_partial_translation_tokens(&mut self) {
        loop {
            let partial = self
                .translation_owner
                .as_mut()
                .and_then(TranslationOwner::try_next_partial);
            let Some(partial) = partial else {
                break;
            };
            let Some(pending) = self.pending_partial_translations.get(&partial.token) else {
                continue;
            };
            if pending.revision != self.partial_translation.revision
                || pending.text != self.partial_text
            {
                continue;
            }
            let text = partial.text.trim().to_owned();
            if text.is_empty() || self.partial_translation.translation == text {
                continue;
            }
            self.partial_translation.translation = text;
            self.partial_translation.status = TranslationStatus::Pending;
            self.partial_snapshots
                .push(self.partial_translation.clone());
        }
    }

    /// Take the provisional snapshots produced since the previous call.
    pub fn take_partial_translation_snapshots(&mut self) -> Vec<PartialTranslation> {
        std::mem::take(&mut self.partial_snapshots)
    }

    /// Route one owner completion to the final-caption waiter or to the
    /// provisional draft state. A stale provisional token is discarded.
    fn apply_owner_completion(
        &mut self,
        completion: TranslationCompletion,
    ) -> Option<ProcessedCaption> {
        if let Some(mut pending) = self.pending_translations.remove(&completion.token) {
            apply_translation_completion(&mut pending, completion.outcome);
            return Some(pending);
        }
        let provisional = self
            .pending_partial_translations
            .remove(&completion.token)?;
        if provisional.revision != self.partial_translation.revision
            || provisional.text != self.partial_text
        {
            return None;
        }
        match completion.outcome {
            Ok(translated) if !translated.trim().is_empty() => {
                self.partial_translation.translation = translated.trim().to_owned();
                self.partial_translation.status = TranslationStatus::Translated;
            }
            _ => {
                self.partial_translation.translation.clear();
                self.partial_translation.status = TranslationStatus::Failed;
            }
        }
        None
    }

    /// Wait for every pending final translation (bounded by `timeout`) and
    /// return the completed revisions. Used when a stream or session ends so
    /// the last sentence is not left untranslated merely because no more audio
    /// tick will arrive.
    pub fn wait_for_pending_translations(&mut self, timeout: Duration) -> Vec<ProcessedCaption> {
        let deadline = Instant::now() + timeout;
        let mut updates = self.drain_translation_updates();
        while !self.pending_translations.is_empty() {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                break;
            }
            let completion = self
                .translation_owner
                .as_mut()
                .and_then(|owner| owner.recv_timeout(remaining).ok());
            let Some(completion) = completion else {
                break;
            };
            if let Some(update) = self.apply_owner_completion(completion) {
                updates.push(update);
            }
            updates.extend(self.drain_translation_updates());
        }
        updates
    }

    /// Decode one complete 16 kHz mono f32 audio window and translate its
    /// non-empty segments in source order.
    pub fn process_pcm(&mut self, pcm: &[f32]) -> Result<PipelineRun, PipelineError> {
        if self.translation_owner.is_some() {
            return Err(PipelineError::InvalidConfiguration(
                "process_pcm requires the blocking CaptionPipeline::start lane".into(),
            ));
        }
        if pcm.is_empty() {
            return Err(PipelineError::EmptyAudio);
        }
        if pcm.iter().any(|sample| !sample.is_finite()) {
            return Err(PipelineError::InvalidPcm("samples must be finite"));
        }
        let started = Instant::now();
        let decoded = self.decode_asr(pcm, None, true)?;
        let segments = normalize_segments(&decoded.segments)?;
        let audio_ms = pcm.len() as f64 * 1000.0 / SAMPLE_RATE_HZ as f64;
        let mut run = PipelineRun {
            audio_ms,
            asr_decode_ms: decoded.decode_ms,
            elapsed_ms: 0.0,
            translation_requests: 0,
            translation_cache_hits: 0,
            captions: Vec::with_capacity(segments.len()),
        };
        for segment in segments {
            let (caption, translation_requested) = self.caption_for_segment(segment);
            if translation_requested {
                run.translation_requests += 1;
            } else if caption.translation_cached {
                run.translation_cache_hits += 1;
            }
            run.captions.push(caption);
        }
        run.elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
        Ok(run)
    }

    /// Assign an id and translate one segment. The boolean reports whether a
    /// worker request was needed (as opposed to a cache hit or cache bypass).
    fn caption_for_segment(&mut self, segment: TimedSegment) -> (ProcessedCaption, bool) {
        let segment_started = Instant::now();
        let id = self.next_id;
        self.next_id = self.next_id.saturating_add(1);
        let mut translation_error = None;
        let mut translation_cached = false;
        let mut translation_requested = false;
        let context: Vec<String> = self.recent_source_context.iter().cloned().collect();
        // One synchronous job per final utterance: admit through the original
        // ledger (cached / queued / empty), translate once, then complete the
        // same identity or fail it without caching.
        let mut pending_job: Option<TranslationJob> = None;
        let translation = match self.translation_cache.admit(&segment.text, &context) {
            Some(TranslationAdmission::Cached(text)) => {
                translation_cached = true;
                Some(cached_translation_output(text))
            }
            admitted => {
                if let Some(TranslationAdmission::Queued(_)) = admitted {
                    pending_job = self.translation_cache.begin();
                }
                translation_requested = true;
                let service_started = Instant::now();
                let outcome = self
                    .translator
                    .as_mut()
                    .expect("blocking translation lane requires CaptionPipeline::start")
                    .translate_with_context(
                        SOURCE_LANGUAGE,
                        TARGET_LANGUAGE,
                        &segment.text,
                        &context,
                    );
                self.metrics.record(
                    "translationService",
                    service_started.elapsed().as_millis().min(i64::MAX as u128) as i64,
                );
                match outcome {
                    Ok(output) => {
                        if let Some(job) = pending_job.as_ref() {
                            self.translation_cache.complete(&job.key, &output.text);
                        }
                        Some(output)
                    }
                    Err(error) => {
                        if let Some(job) = pending_job.as_ref() {
                            self.translation_cache.fail(&job.key);
                        }
                        translation_error = Some(error.to_string());
                        None
                    }
                }
            }
        };
        self.metrics.record(
            "translationTotal",
            segment_started.elapsed().as_millis().min(i64::MAX as u128) as i64,
        );
        if self.recent_source_context.len() == TRANSLATION_CONTEXT_SENTENCES {
            self.recent_source_context.pop_front();
        }
        self.recent_source_context.push_back(segment.text.clone());
        let translated_text = translation
            .as_ref()
            .map(|output| output.text.clone())
            .unwrap_or_default();
        let caption = Caption::new(
            segment.start_ms,
            segment.end_ms,
            segment.text,
            CAPTION_LANGUAGE,
            translated_text,
        );
        (
            ProcessedCaption {
                id,
                caption,
                translation,
                translation_error,
                translation_cached,
                no_speech_probability: segment.no_speech_probability,
                avg_log_probability: segment.avg_log_probability,
            },
            translation_requested,
        )
    }

    /// Gracefully stop both workers, always attempting the second shutdown.
    pub fn shutdown(mut self) -> Result<(), PipelineError> {
        let asr = self.engine.shutdown().err();
        let translation = if self.shared_translator.is_some() {
            if let Some(owner) = self.translation_owner.take() {
                let _ = owner.shutdown();
            }
            let supervisor = self
                .shared_translator
                .take()
                .and_then(|shared| Arc::try_unwrap(shared).ok())
                .map(|mutex| {
                    mutex
                        .into_inner()
                        .unwrap_or_else(|poisoned| poisoned.into_inner())
                });
            supervisor
                .map(|translator| translator.shutdown().err().map(|error| error.to_string()))
                .unwrap_or(None)
        } else {
            self.translator
                .take()
                .and_then(|translator| translator.shutdown().err().map(|error| error.to_string()))
        };
        if asr.is_none() && translation.is_none() {
            Ok(())
        } else {
            Err(PipelineError::Shutdown { asr, translation })
        }
    }
}

struct TimedSegment {
    text: String,
    start_ms: i64,
    end_ms: i64,
    no_speech_probability: Option<f64>,
    avg_log_probability: Option<f64>,
}

fn apply_translation_completion(pending: &mut ProcessedCaption, outcome: Result<String, String>) {
    match outcome {
        Ok(text) if !text.is_empty() => {
            pending.caption.translation = text.clone();
            pending.translation = Some(cached_translation_output(text));
            pending.translation_error = None;
        }
        Ok(_) => {
            pending.caption.translation.clear();
            pending.translation = None;
            pending.translation_error = Some("translation returned empty text".into());
        }
        Err(error) => {
            pending.caption.translation.clear();
            pending.translation = None;
            pending.translation_error = Some(error);
        }
    }
}

fn validate_segment_timing(index: usize, segment: &Segment) -> Result<(), PipelineError> {
    if !finite_timestamp(segment.start_ms)
        || !finite_timestamp(segment.end_ms)
        || segment.end_ms < segment.start_ms
    {
        return Err(PipelineError::InvalidSegmentTiming {
            index,
            start_ms: segment.start_ms,
            end_ms: segment.end_ms,
        });
    }
    Ok(())
}

fn normalize_segments(segments: &[Segment]) -> Result<Vec<TimedSegment>, PipelineError> {
    let mut normalized = Vec::with_capacity(segments.len());
    for (index, segment) in segments.iter().enumerate() {
        let text = segment.text.trim();
        if text.is_empty() {
            continue;
        }
        validate_segment_timing(index, segment)?;
        normalized.push(TimedSegment {
            text: text.to_owned(),
            start_ms: segment.start_ms.round() as i64,
            end_ms: segment.end_ms.round() as i64,
            no_speech_probability: segment.no_speech_probability,
            avg_log_probability: segment.avg_log_probability,
        });
    }
    // whisper.cpp normally emits chronological segments. Keep that order
    // stable, but normalize an out-of-order future backend before assigning
    // caption ids, so a translation always follows its own source segment.
    normalized.sort_by_key(|segment| segment.start_ms);
    Ok(normalized)
}

fn finite_timestamp(value: f64) -> bool {
    value.is_finite() && (0.0..=9_000_000_000_000_000.0).contains(&value)
}

fn validate_config(config: &PipelineConfig) -> Result<(), PipelineError> {
    if config.asr_threads == 0 || config.asr_threads > MAX_ASR_THREADS {
        return Err(PipelineError::InvalidConfiguration(format!(
            "ASR threads must be in 1..={MAX_ASR_THREADS}"
        )));
    }
    if config.translation_threads == 0 || config.translation_threads > MAX_TRANSLATION_THREADS {
        return Err(PipelineError::InvalidConfiguration(format!(
            "translation threads must be in 1..={MAX_TRANSLATION_THREADS}"
        )));
    }
    if config.timeout.is_zero() {
        return Err(PipelineError::InvalidConfiguration(
            "worker timeout must be greater than zero".into(),
        ));
    }
    if let Some(cpu) = &config.cpu_asr {
        if config.backend != Backend::Cpu {
            return Err(PipelineError::InvalidConfiguration(
                "CTranslate2 CPU ASR requires backend Cpu; Vulkan is only valid for whisper.cpp"
                    .into(),
            ));
        }
        if cpu.beam_size == 0 {
            return Err(PipelineError::InvalidConfiguration(
                "CPU ASR beam size must be at least 1".into(),
            ));
        }
        if cpu.model_source.path().as_os_str().is_empty() {
            return Err(PipelineError::InvalidConfiguration(
                "CPU ASR model path must not be empty".into(),
            ));
        }
    }
    Ok(())
}

/// Decode a PCM16 or float32 uncompressed mono 16 kHz WAV for integration
/// checks. Production audio arrives directly from `livetrans-audio`.
pub fn read_pcm_wav(path: &std::path::Path) -> anyhow::Result<Vec<f32>> {
    use anyhow::{Context, bail, ensure};
    let mut reader =
        hound::WavReader::open(path).with_context(|| format!("open {}", path.display()))?;
    let spec = reader.spec();
    ensure!(spec.channels == 1, "pipeline check requires mono WAV");
    ensure!(
        spec.sample_rate == SAMPLE_RATE_HZ,
        "pipeline check requires 16 kHz WAV"
    );
    match (spec.sample_format, spec.bits_per_sample) {
        (hound::SampleFormat::Int, 16) => reader
            .samples::<i16>()
            .map(|sample| sample.map(|value| value as f32 / 32768.0))
            .collect::<std::result::Result<Vec<_>, _>>()
            .context("read PCM16 WAV"),
        (hound::SampleFormat::Float, 32) => reader
            .samples::<f32>()
            .collect::<std::result::Result<Vec<_>, _>>()
            .context("read float32 WAV"),
        format => bail!("unsupported WAV format for pipeline check: {format:?}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use livetrans_translation::worker::DEFAULT_TRANSLATION_THREADS;

    fn config() -> PipelineConfig {
        let mut config = PipelineConfig::new(
            "asr-worker.exe",
            "translation-worker.exe",
            "engine.dll",
            "model.bin",
            "translation-model",
        );
        config.timeout = Duration::from_secs(30);
        config
    }

    #[test]
    fn configuration_defaults_match_existing_bounds() {
        let config = PipelineConfig::new("a", "b", "c", "d", "e");
        assert_eq!(config.asr_threads, 4);
        assert_eq!(config.translation_threads, DEFAULT_TRANSLATION_THREADS);
        assert_eq!(
            config.translation_cache_capacity,
            DEFAULT_TRANSLATION_CACHE_CAPACITY
        );
        assert_eq!(config.timeout, Duration::from_secs(180));
        assert_eq!(config.backend, Backend::Cpu);
        assert_eq!(config.initial_prompt, None);
    }

    #[test]
    fn invalid_thread_counts_are_rejected() {
        let mut too_many = config();
        too_many.asr_threads = 17;
        assert!(matches!(
            validate_config(&too_many),
            Err(PipelineError::InvalidConfiguration(_))
        ));
        let mut zero = config();
        zero.translation_threads = 0;
        assert!(matches!(
            validate_config(&zero),
            Err(PipelineError::InvalidConfiguration(_))
        ));
        let mut no_timeout = config();
        no_timeout.timeout = Duration::ZERO;
        assert!(matches!(
            validate_config(&no_timeout),
            Err(PipelineError::InvalidConfiguration(_))
        ));
    }

    #[test]
    fn ct2_cpu_is_opt_in_and_validates_options() {
        let default = config();
        assert_eq!(default.cpu_asr, None);
        assert_eq!(default.backend, Backend::Cpu);

        let valid = config().with_ct2_cpu_asr("materialized-ct2-model", 2);
        assert!(validate_config(&valid).is_ok());

        let mut vulkan = valid.clone();
        vulkan.backend = Backend::Vulkan;
        assert!(matches!(
            validate_config(&vulkan),
            Err(PipelineError::InvalidConfiguration(_))
        ));

        let mut prompted = valid.clone();
        prompted.initial_prompt = Some("domain vocabulary".into());
        assert!(validate_config(&prompted).is_ok());

        let mut zero_beam = valid.clone();
        zero_beam.cpu_asr.as_mut().expect("cpu config").beam_size = 0;
        assert!(matches!(
            validate_config(&zero_beam),
            Err(PipelineError::InvalidConfiguration(_))
        ));

        let mut empty_dir = valid;
        empty_dir.cpu_asr.as_mut().expect("cpu config").model_source =
            CpuAsrModelSource::MaterializedDirectory(PathBuf::new());
        assert!(matches!(
            validate_config(&empty_dir),
            Err(PipelineError::InvalidConfiguration(_))
        ));
    }

    #[test]
    fn segments_are_trimmed_and_non_empty_only() {
        let segments = vec![
            Segment {
                text: "  Hello world. ".into(),
                start_ms: 10.4,
                end_ms: 1050.6,
                no_speech_probability: Some(0.01),
                avg_log_probability: None,
            },
            Segment {
                text: " \n\t".into(),
                start_ms: 2000.0,
                end_ms: 9999.0,
                no_speech_probability: None,
                avg_log_probability: None,
            },
        ];
        let output = normalize_segments(&segments).expect("valid segments");
        assert_eq!(output.len(), 1);
        assert_eq!(output[0].text, "Hello world.");
        assert_eq!(output[0].start_ms, 10);
        assert_eq!(output[0].end_ms, 1051);
    }

    #[test]
    fn invalid_timestamps_are_rejected_without_panicking() {
        for (start, end) in [(f64::NAN, 1.0), (0.0, f64::INFINITY), (5.0, 4.0)] {
            let segments = [Segment {
                text: "A sentence.".into(),
                start_ms: start,
                end_ms: end,
                no_speech_probability: None,
                avg_log_probability: None,
            }];
            assert!(matches!(
                normalize_segments(&segments),
                Err(PipelineError::InvalidSegmentTiming { .. })
            ));
        }
    }

    #[test]
    fn cache_is_bounded_and_never_returns_evicted_entries() {
        let make = |text: &str| TranslationOutput {
            text: text.into(),
            score: None,
            source_pieces: 1,
            inference_ms: 1.0,
        };
        let mut cache = TranslationCache::new(2);
        cache.insert("one".into(), make("一"));
        cache.insert("two".into(), make("二"));
        assert_eq!(cache.get("one").as_deref(), Some("一"));
        cache.insert("three".into(), make("三"));
        // A hit refreshes recency (true LRU), unlike the previous FIFO cache.
        assert!(cache.get("two").is_none());
        assert!(cache.get("one").is_some());
        assert!(cache.get("three").is_some());
        // Dart normalizes whitespace only: case and terminal punctuation select
        // distinct entries, exactly as in `translation_request_key`.
        cache.insert("Good morning, everyone!".into(), make("大家早上好。"));
        assert_eq!(
            cache.get("  Good morning,   everyone!  ").as_deref(),
            Some("大家早上好。")
        );
        assert!(cache.get("Good morning, everyone").is_none());
        assert!(cache.get("good morning, everyone!").is_none());
        // A case/punctuation variant is its own bounded-LRU entry.
        cache.insert("GOOD MORNING, EVERYONE".into(), make("早上好。"));
        assert_eq!(
            cache.get("Good morning, everyone!").as_deref(),
            Some("大家早上好。")
        );
        assert_eq!(
            cache.get("GOOD MORNING, EVERYONE").as_deref(),
            Some("早上好。")
        );
        assert_eq!(cache.len(), 2);
        let mut disabled = TranslationCache::new(0);
        disabled.insert("one".into(), make("一"));
        assert!(disabled.get("one").is_none());
    }

    #[test]
    fn default_translation_cache_matches_original_session_capacity() {
        assert_eq!(DEFAULT_TRANSLATION_CACHE_CAPACITY, 512);
        let mut cache = TranslationCache::new(DEFAULT_TRANSLATION_CACHE_CAPACITY);
        let make = |text: &str| TranslationOutput {
            text: text.into(),
            score: None,
            source_pieces: 1,
            inference_ms: 1.0,
        };
        for index in 0..DEFAULT_TRANSLATION_CACHE_CAPACITY {
            cache.insert(format!("sentence {index}"), make(&format!("译文{index}")));
        }
        // Touch the oldest entry, add one more, and verify true LRU eviction.
        assert!(cache.get("sentence 0").is_some());
        cache.insert("sentence 512".into(), make("译文512"));
        assert!(cache.get("sentence 1").is_none());
        assert!(cache.get("sentence 0").is_some());
        assert!(cache.get("sentence 512").is_some());
        assert_eq!(cache.len(), DEFAULT_TRANSLATION_CACHE_CAPACITY);
    }

    #[test]
    fn cache_separates_contexts_and_retains_both_evidence_translations() {
        let make = |text: &str| TranslationOutput {
            text: text.into(),
            score: None,
            source_pieces: 0,
            inference_ms: 0.0,
        };
        let mut cache = TranslationCache::new(4);
        let cheering = vec!["You can win this race!".to_owned()];
        let annoyed = vec!["That is ridiculous.".to_owned()];
        cache.insert_with_context("Come on!", &cheering, make("加油"));
        cache.insert_with_context("Come on!", &annoyed, make("拜托"));
        assert_eq!(
            cache.get_with_context("Come on!", &cheering).as_deref(),
            Some("加油")
        );
        assert_eq!(
            cache.get_with_context("Come on!", &annoyed).as_deref(),
            Some("拜托")
        );
        assert!(cache.get_with_context("Come on!", &[]).is_none());
        // A different case is a different request, even with identical context.
        cache.insert_with_context("come on", &cheering, make("来吧"));
        assert_eq!(cache.len(), 3);
        assert_eq!(
            cache.get_with_context("Come on!", &cheering).as_deref(),
            Some("加油")
        );
        assert_eq!(
            cache.get_with_context("come on", &cheering).as_deref(),
            Some("来吧")
        );
        // Only the three most recent rows affect a cache key; older rows are ignored.
        let long_context = vec![
            "first".to_owned(),
            "second".to_owned(),
            "third".to_owned(),
            "fourth".to_owned(),
        ];
        let changed_oldest = vec![
            "unrelated".to_owned(),
            "second".to_owned(),
            "third".to_owned(),
            "fourth".to_owned(),
        ];
        assert_eq!(
            livetrans_core::bounded_translation_history(&long_context),
            livetrans_core::bounded_translation_history(&changed_oldest)
        );
        // Long preceding sentences contribute only their final 512 UTF-16 units.
        let suffix = "ending ".repeat(100);
        let first = format!("{}{suffix}", "a".repeat(300));
        let second = format!("{}{suffix}", "different".repeat(100));
        assert_eq!(
            livetrans_core::translation_context_tail(&first),
            livetrans_core::translation_context_tail(&second)
        );
        assert!(
            livetrans_core::translation_context_tail(&first)
                .encode_utf16()
                .count()
                <= TRANSLATION_CONTEXT_CHAR_LIMIT
        );
    }

    #[test]
    fn async_completion_updates_the_same_caption_and_preserves_failure() {
        let mut pending = ProcessedCaption {
            id: 7,
            caption: Caption::new(100, 1300, "Good morning everyone.", "en", ""),
            translation: None,
            translation_error: None,
            translation_cached: false,
            no_speech_probability: None,
            avg_log_probability: None,
        };
        apply_translation_completion(&mut pending, Ok("大家早安。".into()));
        assert_eq!(pending.translation.as_ref().unwrap().text, "大家早安。");
        assert_eq!(pending.caption.translation, "大家早安。");
        assert!(pending.translation_error.is_none());
        assert!(!pending.translation_cached);

        apply_translation_completion(&mut pending, Err("worker exited".into()));
        assert!(pending.translation.is_none());
        assert!(pending.caption.translation.is_empty());
        assert_eq!(pending.translation_error.as_deref(), Some("worker exited"));
    }

    #[test]
    fn a_failed_provisional_draft_is_not_retried_until_its_revision_changes() {
        let key = "4|Good morning";
        assert!(should_attempt_partial_translation(
            TranslationStatus::Pending,
            None,
            None,
            key,
            1_000
        ));
        assert!(!should_attempt_partial_translation(
            TranslationStatus::Pending,
            Some(key),
            Some(1_000),
            key,
            5_000
        ));
        // A new draft is throttled for 500 ms, then allowed even if the old
        // request had been submitted.
        assert!(!should_attempt_partial_translation(
            TranslationStatus::Pending,
            Some(key),
            Some(1_000),
            "5|Good morning everyone",
            1_499
        ));
        assert!(should_attempt_partial_translation(
            TranslationStatus::Pending,
            Some(key),
            Some(1_000),
            "5|Good morning everyone",
            1_500
        ));
        // Dart marks the failed draft `failed` and keeps the same attempt key;
        // ticks with unchanged text do not submit another request.
        assert!(!should_attempt_partial_translation(
            TranslationStatus::Failed,
            Some(key),
            Some(1_000),
            key,
            10_000
        ));
        assert!(!should_attempt_partial_translation(
            TranslationStatus::Idle,
            None,
            None,
            key,
            1_000
        ));
    }
}
