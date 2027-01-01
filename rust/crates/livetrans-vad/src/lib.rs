//! Rust-owned streaming Silero VAD v6 boundary and speech gating.
//!
//! ONNX Runtime remains the permitted third-party native inference engine.
//! The recurrent pre-processing, gate, endpointing and padding logic live here
//! in Rust, matching the latest LiveTrans `assets/silero_vad.py` contract.

use std::collections::VecDeque;
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use ort::environment::Environment;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::Tensor;
use serde::Serialize;

pub const SAMPLE_RATE: usize = 16_000;
pub const WINDOW_SAMPLES: usize = 512;
pub const CONTEXT_SAMPLES: usize = 64;
pub const WINDOW_MS: usize = WINDOW_SAMPLES * 1000 / SAMPLE_RATE;
pub const STATE_SIZE: usize = 128;

/// Errors from loading the native runtime/model or running the gate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VadError {
    InvalidConfig(&'static str),
    ModelNotFound(PathBuf),
    RuntimeUnavailable(String),
    Session(String),
    Model(String),
    InvalidWindow(usize),
}

impl fmt::Display for VadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(message) => write!(f, "invalid VAD gate configuration: {message}"),
            Self::ModelNotFound(path) => {
                write!(f, "Silero VAD model not found: {}", path.display())
            }
            Self::RuntimeUnavailable(message) => write!(f, "ONNX Runtime unavailable: {message}"),
            Self::Session(message) => write!(f, "ONNX Runtime session failed: {message}"),
            Self::Model(message) => write!(f, "Silero VAD inference failed: {message}"),
            Self::InvalidWindow(size) => {
                write!(
                    f,
                    "Silero VAD requires {WINDOW_SAMPLES} samples, got {size}"
                )
            }
        }
    }
}

impl std::error::Error for VadError {}

/// A probability source for one stream. The native implementation below owns
/// the Silero context and recurrent tensors; tests can supply a deterministic
/// model without ONNX Runtime.
pub trait ProbabilityModel {
    fn reset(&mut self);
    fn probability(&mut self, window: &[f32; WINDOW_SAMPLES]) -> Result<f32, VadError>;
}

static ORT_ENVIRONMENT: OnceLock<Result<Environment, String>> = OnceLock::new();

fn runtime_environment(runtime_dll: &Path) -> Result<&'static Environment, VadError> {
    let initialized = ORT_ENVIRONMENT.get_or_init(|| {
        if !runtime_dll.is_file() {
            return Err(format!("DLL not found: {}", runtime_dll.display()));
        }
        let builder = ort::init_from(runtime_dll).map_err(|error| error.to_string())?;
        builder.build().map_err(|error| error.to_string())
    });
    initialized
        .as_ref()
        .map_err(|message| VadError::RuntimeUnavailable(message.clone()))
}

/// Stateful Silero VAD v6 ONNX model for one 16 kHz mono stream.
///
/// Each 512-sample window is prefixed with the previous 64 samples. The model
/// returns `speech_probs`, `hn`, `cn`; `reset` zeroes the context and both
/// recurrent states. Loading is explicit so the application controls runtime
/// and model paths rather than letting a dependency download binaries.
pub struct SileroVadModel {
    session: Session,
    context: [f32; CONTEXT_SAMPLES],
    hidden: [f32; STATE_SIZE],
    cell: [f32; STATE_SIZE],
}

impl SileroVadModel {
    pub fn load(
        runtime_dll: &Path,
        model_path: &Path,
        intra_op_threads: usize,
    ) -> Result<Self, VadError> {
        if !model_path.is_file() {
            return Err(VadError::ModelNotFound(model_path.to_path_buf()));
        }
        let environment = runtime_environment(runtime_dll)?;
        let mut builder = Session::builder(environment)
            .map_err(|error| VadError::Session(error.to_string()))?
            .with_intra_threads(intra_op_threads.max(1))
            .map_err(|error| VadError::Session(error.to_string()))?
            .with_inter_threads(1)
            .map_err(|error| VadError::Session(error.to_string()))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|error| VadError::Session(error.to_string()))?;
        let session = builder
            .commit_from_file(model_path)
            .map_err(|error| VadError::Session(error.to_string()))?;
        let inputs: Vec<&str> = session
            .inputs()
            .iter()
            .map(|outlet| outlet.name())
            .collect();
        for required in ["input", "h", "c"] {
            if !inputs.contains(&required) {
                return Err(VadError::Model(format!(
                    "unsupported Silero VAD input layout: missing {required}; got {inputs:?}"
                )));
            }
        }
        let outputs: Vec<&str> = session
            .outputs()
            .iter()
            .map(|outlet| outlet.name())
            .collect();
        for required in ["speech_probs", "hn", "cn"] {
            if !outputs.contains(&required) {
                return Err(VadError::Model(format!(
                    "unsupported Silero VAD output layout: missing {required}; got {outputs:?}"
                )));
            }
        }
        Ok(Self {
            session,
            context: [0.0; CONTEXT_SAMPLES],
            hidden: [0.0; STATE_SIZE],
            cell: [0.0; STATE_SIZE],
        })
    }

    pub fn context(&self) -> &[f32; CONTEXT_SAMPLES] {
        &self.context
    }

    pub fn hidden(&self) -> &[f32; STATE_SIZE] {
        &self.hidden
    }

    pub fn cell(&self) -> &[f32; STATE_SIZE] {
        &self.cell
    }
}

impl ProbabilityModel for SileroVadModel {
    fn reset(&mut self) {
        self.context = [0.0; CONTEXT_SAMPLES];
        self.hidden = [0.0; STATE_SIZE];
        self.cell = [0.0; STATE_SIZE];
    }

    fn probability(&mut self, window: &[f32; WINDOW_SAMPLES]) -> Result<f32, VadError> {
        let mut input = [0.0f32; CONTEXT_SAMPLES + WINDOW_SAMPLES];
        input[..CONTEXT_SAMPLES].copy_from_slice(&self.context);
        input[CONTEXT_SAMPLES..].copy_from_slice(window);

        let result = (|| -> Result<(f32, [f32; STATE_SIZE], [f32; STATE_SIZE]), VadError> {
            let outputs = self
                .session
                .run(ort::inputs![
                    "input" => Tensor::from_array(([1usize, CONTEXT_SAMPLES + WINDOW_SAMPLES], input.to_vec()))
                        .map_err(|error| VadError::Model(error.to_string()))?,
                    "h" => Tensor::from_array(([1usize, 1usize, STATE_SIZE], self.hidden.to_vec()))
                        .map_err(|error| VadError::Model(error.to_string()))?,
                    "c" => Tensor::from_array(([1usize, 1usize, STATE_SIZE], self.cell.to_vec()))
                        .map_err(|error| VadError::Model(error.to_string()))?,
                ])
                .map_err(|error| VadError::Model(error.to_string()))?;

            let (_, probability) = outputs
                .get("speech_probs")
                .ok_or_else(|| VadError::Model("missing speech_probs output".to_string()))?
                .try_extract_tensor::<f32>()
                .map_err(|error| VadError::Model(error.to_string()))?;
            let probability = *probability
                .first()
                .ok_or_else(|| VadError::Model("empty speech_probs output".to_string()))?;
            let (_, hidden) = outputs
                .get("hn")
                .ok_or_else(|| VadError::Model("missing hn output".to_string()))?
                .try_extract_tensor::<f32>()
                .map_err(|error| VadError::Model(error.to_string()))?;
            let (_, cell) = outputs
                .get("cn")
                .ok_or_else(|| VadError::Model("missing cn output".to_string()))?
                .try_extract_tensor::<f32>()
                .map_err(|error| VadError::Model(error.to_string()))?;
            if hidden.len() != STATE_SIZE || cell.len() != STATE_SIZE {
                return Err(VadError::Model(format!(
                    "unexpected recurrent state shape: hn={} cn={}",
                    hidden.len(),
                    cell.len()
                )));
            }
            let mut next_hidden = [0.0f32; STATE_SIZE];
            let mut next_cell = [0.0f32; STATE_SIZE];
            next_hidden.copy_from_slice(hidden);
            next_cell.copy_from_slice(cell);
            Ok((probability, next_hidden, next_cell))
        })();

        let (probability, next_hidden, next_cell) = result?;
        // Match the Python contract: context retains the latest input window,
        // not the context prefix used for this inference.
        self.context
            .copy_from_slice(&window[WINDOW_SAMPLES - CONTEXT_SAMPLES..]);
        self.hidden = next_hidden;
        self.cell = next_cell;
        Ok(if probability.is_finite() {
            probability.clamp(0.0, 1.0)
        } else {
            0.0
        })
    }
}

/// Thresholds and timing used by the latest LiveTrans speech gate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VadConfig {
    pub threshold: f32,
    pub negative_threshold: Option<f32>,
    pub min_speech_ms: u32,
    pub min_silence_ms: u32,
    pub pad_ms: u32,
    pub pre_roll_ms: Option<u32>,
}

impl Default for VadConfig {
    fn default() -> Self {
        Self {
            threshold: 0.5,
            negative_threshold: None,
            min_speech_ms: 250,
            min_silence_ms: 500,
            pad_ms: 200,
            pre_roll_ms: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum GateState {
    Idle,
    Candidate,
    Speaking,
}

/// Audio released by the gate plus its transition and timing metadata.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct VadUpdate {
    pub audio: Vec<f32>,
    pub speech_active: bool,
    pub speech_started: bool,
    pub speech_ended: bool,
    pub speech_detected: bool,
    pub probability: f32,
    pub speech_ms: u64,
    pub silence_ms: u64,
    pub trim_tail_samples: usize,
}

#[derive(Debug, Default)]
struct WindowResult {
    audio: Option<Vec<f32>>,
    started: bool,
    ended: bool,
    detected: bool,
    trim_tail_samples: usize,
}

/// Hysteresis and duration gate releasing only confirmed speech plus padding.
///
/// The implementation preserves the latest LiveTrans Python state machine:
/// candidate speech is withheld until `min_speech_ms`; hysteresis-band
/// probabilities hold the current state; at endpoint the caller receives the
/// number of surplus trailing samples to trim beyond `pad_ms`.
pub struct SpeechGate<M: ProbabilityModel> {
    model: M,
    config: VadConfig,
    negative_threshold: f32,
    min_speech_samples: usize,
    min_silence_samples: usize,
    pad_samples: usize,
    pre_roll_samples: usize,
    state: GateState,
    pending_input: VecDeque<f32>,
    pre_roll: Vec<f32>,
    recent: Vec<f32>,
    candidate: Vec<f32>,
    candidate_samples: usize,
    silence_samples: usize,
    meeting_endpoint: bool,
    quiet_samples: usize,
    speech_samples: usize,
    last_probability: f32,
}

impl<M: ProbabilityModel> SpeechGate<M> {
    pub fn new(model: M, config: VadConfig) -> Result<Self, VadError> {
        if !(config.threshold.is_finite() && config.threshold > 0.0 && config.threshold < 1.0) {
            return Err(VadError::InvalidConfig("threshold must be in (0, 1)"));
        }
        let negative_threshold = config.negative_threshold.unwrap_or(config.threshold - 0.15);
        if !(negative_threshold.is_finite()
            && negative_threshold >= 0.0
            && negative_threshold < config.threshold)
        {
            return Err(VadError::InvalidConfig(
                "negative_threshold must be >= 0 and below threshold",
            ));
        }
        if config.min_speech_ms < WINDOW_MS as u32 || config.min_silence_ms < WINDOW_MS as u32 {
            return Err(VadError::InvalidConfig(
                "min_speech_ms and min_silence_ms must be at least one VAD window",
            ));
        }
        if config.pad_ms > config.min_silence_ms {
            return Err(VadError::InvalidConfig(
                "pad_ms must be within 0..=min_silence_ms",
            ));
        }
        let pre_roll_ms = config.pre_roll_ms.unwrap_or(config.pad_ms);
        let window_samples = WINDOW_SAMPLES;
        Ok(Self {
            model,
            config,
            negative_threshold,
            min_speech_samples: config.min_speech_ms as usize * SAMPLE_RATE / 1000,
            min_silence_samples: config.min_silence_ms as usize * SAMPLE_RATE / 1000,
            pad_samples: config.pad_ms as usize * SAMPLE_RATE / 1000,
            pre_roll_samples: pre_roll_ms as usize * SAMPLE_RATE / 1000,
            state: GateState::Idle,
            pending_input: VecDeque::with_capacity(window_samples),
            pre_roll: Vec::new(),
            recent: Vec::new(),
            candidate: Vec::new(),
            candidate_samples: 0,
            silence_samples: 0,
            meeting_endpoint: false,
            quiet_samples: 0,
            speech_samples: 0,
            last_probability: 0.0,
        })
    }

    /// Permit a confirmed quiet tail to close before the normal 600 ms
    /// meeting timeout. Never shorten the actual speech or either padding.
    pub fn enable_meeting_endpoint(&mut self) {
        self.meeting_endpoint = self.config.min_silence_ms == 600;
    }

    pub fn reset(&mut self) {
        self.quiet_samples = 0;
        self.model.reset();
        self.state = GateState::Idle;
        self.pending_input.clear();
        self.pre_roll.clear();
        self.recent.clear();
        self.candidate.clear();
        self.candidate_samples = 0;
        self.silence_samples = 0;
        self.speech_samples = 0;
        self.last_probability = 0.0;
    }

    pub fn state(&self) -> GateState {
        self.state
    }

    pub fn speech_active(&self) -> bool {
        matches!(self.state, GateState::Candidate | GateState::Speaking)
    }

    pub fn triggered(&self) -> bool {
        self.state == GateState::Speaking
    }

    pub fn last_probability(&self) -> f32 {
        self.last_probability
    }

    pub fn config(&self) -> &VadConfig {
        &self.config
    }

    pub fn pending_input_len(&self) -> usize {
        self.pending_input.len()
    }

    pub fn model(&self) -> &M {
        &self.model
    }

    pub fn model_mut(&mut self) -> &mut M {
        &mut self.model
    }

    fn remember_recent(&mut self, audio: &[f32]) {
        if self.pre_roll_samples == 0 || audio.is_empty() {
            self.recent.clear();
            return;
        }
        append_tail(&mut self.recent, audio, self.pre_roll_samples);
    }

    fn remember_pre_roll(&mut self, audio: &[f32]) {
        if self.pre_roll_samples == 0 {
            self.pre_roll.clear();
            return;
        }
        append_tail(&mut self.pre_roll, audio, self.pre_roll_samples);
    }

    fn process_window(
        &mut self,
        window: &[f32; WINDOW_SAMPLES],
        valid_samples: usize,
    ) -> Result<WindowResult, VadError> {
        let probability = self.model.probability(window)?;
        let probability = if probability.is_finite() {
            probability.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.last_probability = probability;
        let audio = window[..valid_samples].to_vec();
        if !audio.is_empty() {
            self.remember_recent(&audio);
        }
        let positive = probability >= self.config.threshold;
        let negative = probability < self.negative_threshold;
        let mut result = WindowResult::default();

        if self.state == GateState::Idle {
            if positive {
                self.state = GateState::Candidate;
                self.candidate = audio;
                self.candidate_samples = self.candidate.len();
                result.detected = true;
            } else {
                self.remember_pre_roll(&audio);
            }
            return Ok(result);
        }

        if self.state == GateState::Candidate {
            if negative {
                // A short burst is not speech; it can still become pre-roll
                // for a later, real onset.
                // The negative window that rejected the candidate also
                // belongs to the input timeline. Reuse the contiguous tail,
                // including this window, so a fast second onset cannot splice
                // stale audio into the first syllable of the next turn.
                self.candidate.clear();
                self.candidate_samples = 0;
                self.pre_roll.clone_from(&self.recent);
                self.state = GateState::Idle;
                return Ok(result);
            }
            self.candidate.extend_from_slice(&audio);
            self.candidate_samples += valid_samples;
            result.detected = true;
            if self.candidate_samples >= self.min_speech_samples {
                self.state = GateState::Speaking;
                let mut released = Vec::with_capacity(self.pre_roll.len() + self.candidate.len());
                released.extend_from_slice(&self.pre_roll);
                released.extend_from_slice(&self.candidate);
                let confirmed_samples = self.candidate_samples;
                self.candidate.clear();
                self.candidate_samples = 0;
                self.pre_roll.clear();
                self.silence_samples = 0;
                self.quiet_samples = 0;
                self.speech_samples = confirmed_samples;
                result.audio = Some(released);
                result.started = true;
                result.detected = true;
            }
            return Ok(result);
        }

        // Speaking
        if positive {
            self.silence_samples = 0;
            self.speech_samples += valid_samples;
        } else if negative {
            self.silence_samples += valid_samples;
        }
        // A probability in the hysteresis band holds the state, and the audio
        // still belongs to the utterance so transition words are not clipped.
        result.audio = Some(audio);
        result.detected = true;
        if self.meeting_endpoint {
            self.quiet_samples =
                if negative && probability < 0.025 && window.iter().all(|v| v.abs() < 0.01) {
                    self.quiet_samples + valid_samples
                } else {
                    0
                };
        }
        let quiet_end = self.quiet_samples >= 8 * WINDOW_SAMPLES
            && self.silence_samples >= 16 * WINDOW_SAMPLES
            && self.silence_samples >= self.pad_samples + self.pre_roll_samples;
        if negative && (self.silence_samples >= self.min_silence_samples || quiet_end) {
            self.state = GateState::Idle;
            self.pre_roll = if self.pre_roll_samples > 0 {
                self.recent.clone()
            } else {
                Vec::new()
            };
            result.ended = true;
            result.trim_tail_samples = self.silence_samples.saturating_sub(self.pad_samples);
        }
        Ok(result)
    }

    fn update(
        &self,
        audio: Vec<f32>,
        started: bool,
        ended: bool,
        detected: bool,
        trim_tail_samples: usize,
    ) -> VadUpdate {
        VadUpdate {
            audio,
            speech_active: self.speech_active(),
            speech_started: started,
            speech_ended: ended,
            speech_detected: detected,
            probability: self.last_probability,
            speech_ms: (self.speech_samples * 1000 / SAMPLE_RATE) as u64,
            silence_ms: (self.silence_samples * 1000 / SAMPLE_RATE) as u64,
            trim_tail_samples,
        }
    }

    /// Feed arbitrary PCM blocks. Samples are buffered until one complete
    /// 32 ms window is available; emitted audio is concatenated in order.
    pub fn process(&mut self, pcm: &[f32]) -> Result<VadUpdate, VadError> {
        self.pending_input.extend(pcm.iter().copied());
        let mut audio = Vec::new();
        let mut started = false;
        let mut ended = false;
        let mut detected = false;
        let mut trim = 0;
        while self.pending_input.len() >= WINDOW_SAMPLES {
            let mut window = [0.0f32; WINDOW_SAMPLES];
            for slot in &mut window {
                *slot = self
                    .pending_input
                    .pop_front()
                    .expect("length checked above");
            }
            let result = self.process_window(&window, WINDOW_SAMPLES)?;
            if let Some(chunk) = result.audio {
                audio.extend(chunk);
            }
            started |= result.started;
            ended |= result.ended;
            detected |= result.detected;
            if result.ended {
                trim = result.trim_tail_samples;
            }
        }
        Ok(self.update(audio, started, ended, detected, trim))
    }

    /// Classify the final partial input window, padding only inference input.
    /// Only the valid samples can enter the emitted audio/pre-roll.
    pub fn flush(&mut self) -> Result<VadUpdate, VadError> {
        let valid = self.pending_input.len();
        if valid == 0 {
            return Ok(self.update(Vec::new(), false, false, false, 0));
        }
        let mut window = [0.0f32; WINDOW_SAMPLES];
        for slot in &mut window[..valid] {
            *slot = self
                .pending_input
                .pop_front()
                .expect("valid samples present");
        }
        let result = self.process_window(&window, valid)?;
        Ok(self.update(
            result.audio.unwrap_or_default(),
            result.started,
            result.ended,
            result.detected,
            result.trim_tail_samples,
        ))
    }
}

fn append_tail(destination: &mut Vec<f32>, audio: &[f32], maximum: usize) {
    if audio.len() >= maximum {
        destination.clear();
        destination.extend_from_slice(&audio[audio.len() - maximum..]);
        return;
    }
    let overflow = destination
        .len()
        .saturating_add(audio.len())
        .saturating_sub(maximum);
    let remove = overflow.min(destination.len());
    if remove > 0 {
        destination.drain(..remove);
    }
    destination.extend_from_slice(audio);
}
