//! Single-lane incremental captions over a caller-fed 16 kHz PCM stream.
//!
//! The lane keeps both native workers resident. The default lane uses a light
//! energy gate to avoid decoding silence; callers can instead use
//! [`IncrementalCaptionPipeline::start_with_silero_vad`], which constructs a
//! Rust-owned Silero v6 gate and releases confirmed speech plus padding.
//! The live path forwards one revisable suffix separately from locked
//! captions. A pause or a window boundary flushes the remaining speech.

mod cadence;
mod continuation;
mod sentences;
use continuation::Continuation;
mod window;

use cadence::{Cadence, MAX_WINDOW};
use livetrans_core::{SemanticSegmenter, SubtitleBuffer};
use livetrans_engine::Segment;
use livetrans_vad::{
    ProbabilityModel, SileroVadModel, SpeechGate, VadConfig, VadError, VadUpdate, WINDOW_SAMPLES,
};
use serde::Serialize;
use window::Window;

use super::{
    CaptionPipeline, IncrementalCommitPolicy, IncrementalUpdate, PipelineConfig, PipelineError,
    ProcessedCaption, SAMPLE_RATE_HZ, StableCaption, TranslationStatus,
};

pub const DEFAULT_DECODE_INTERVAL_MS: u64 = 750;
pub const DEFAULT_MIN_DECODE_AUDIO_MS: u64 = 800;
pub const DEFAULT_ENDPOINT_SILENCE_MS: u64 = 800;
pub const DEFAULT_MAX_UTTERANCE_MS: u64 = 12_000;
pub const DEFAULT_ENERGY_THRESHOLD: f32 = 0.008;

/// Optional neural activity gate for [`IncrementalCaptionPipeline`].
///
/// The runtime DLL and model are explicit inputs: onnxruntime is never
/// downloaded and the VAD model is not shared with the whisper.cpp ASR model.
#[derive(Debug, Clone)]
pub struct SileroVadPipelineConfig {
    pub runtime_dll: std::path::PathBuf,
    pub model_path: std::path::PathBuf,
    pub intra_op_threads: usize,
    pub vad: VadConfig,
}

trait SpeechWindowGate {
    fn feed_pcm(&mut self, pcm: &[f32]) -> Result<VadUpdate, VadError>;
    fn flush_pending(&mut self) -> Result<VadUpdate, VadError>;
    fn pending_samples(&self) -> usize;
    fn reset_gate(&mut self);
    fn enable_meeting_endpoint(&mut self) {}
}

impl<M: ProbabilityModel> SpeechWindowGate for SpeechGate<M> {
    fn feed_pcm(&mut self, pcm: &[f32]) -> Result<VadUpdate, VadError> {
        SpeechGate::process(self, pcm)
    }

    fn flush_pending(&mut self) -> Result<VadUpdate, VadError> {
        SpeechGate::flush(self)
    }

    fn pending_samples(&self) -> usize {
        self.pending_input_len()
    }

    fn enable_meeting_endpoint(&mut self) {
        SpeechGate::enable_meeting_endpoint(self);
    }
    fn reset_gate(&mut self) {
        SpeechGate::reset(self);
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct StreamingConfig {
    /// Opt into the Python worker's sample clock, rolling window and timed
    /// stable prefix. Requires Silero. Overrides fixed draft and window bounds.
    pub adaptive_streaming: bool,
    /// Keep Silero state between turns and trim silence across VAD frames.
    pub ct2_meeting: bool,
    pub decode_interval_ms: u64,
    pub min_decode_audio_ms: u64,
    pub endpoint_silence_ms: u64,
    pub max_utterance_ms: u64,
    /// Per-chunk RMS threshold for the compatibility default lane. When the
    /// caller opts into [`IncrementalCaptionPipeline::start_with_silero_vad`],
    /// the neural gate replaces this energy gate rather than running both.
    pub energy_threshold: f32,
}

impl StreamingConfig {
    /// Keep the capture queue within half a second before scheduling a preview.
    pub fn defer_queued_draft(&self, pending_samples: usize) -> bool {
        (self.adaptive_streaming || self.ct2_meeting)
            && pending_samples > SAMPLE_RATE_HZ as usize / 2
    }
}

impl Default for StreamingConfig {
    fn default() -> Self {
        Self {
            adaptive_streaming: false,
            ct2_meeting: false,
            decode_interval_ms: DEFAULT_DECODE_INTERVAL_MS,
            min_decode_audio_ms: DEFAULT_MIN_DECODE_AUDIO_MS,
            endpoint_silence_ms: DEFAULT_ENDPOINT_SILENCE_MS,
            max_utterance_ms: DEFAULT_MAX_UTTERANCE_MS,
            energy_threshold: DEFAULT_ENERGY_THRESHOLD,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct StreamingUpdate {
    pub stream_id: u64,
    pub transcript: String,
    pub partial: String,
    pub captions: Vec<ProcessedCaption>,
    /// Translated copies of earlier pending captions. Every entry repeats the
    /// original caption id and source text and replaces the pending row in
    /// place; it is never a second caption. Empty on the blocking lane.
    pub revised_captions: Vec<ProcessedCaption>,
    pub decoded: bool,
    pub asr_decode_ms: u64,
    pub buffered_audio_ms: f64,
    /// Translation of the current unfinished preview (`partial`) and the
    /// revision it belongs to. An async owner fills the same draft in place
    /// while its text still matches; a changed or retracted preview advances
    /// `partial_revision` and makes older answers stale.
    pub partial_translation: String,
    pub partial_translation_status: TranslationStatus,
    pub partial_revision: u64,
    /// Audio-time window of the unfinished preview, on the same timeline as
    /// finalized captions. Both are zero when `partial` is empty. A preview
    /// held in the semantic buffer starts at that sentence's audio time;
    /// otherwise it starts where the previous final caption ended.
    pub partial_start_ms: i64,
    pub partial_end_ms: i64,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize)]
pub struct StreamingMetrics {
    pub chunks_received: u64,
    pub samples_received: u64,
    /// RMS of the latest input block (at most 100 ms), for the desktop meter.
    #[serde(skip)]
    pub level_q16: u16,
    pub silent_chunks_skipped: u64,
    pub decodes: u64,
    pub decode_ms_total: u64,
    pub endpoint_flushes: u64,
    pub max_window_flushes: u64,
    pub finalized_captions: u64,
    pub translation_requests: u64,
    pub translation_cache_hits: u64,
}

/// Owns one resident ASR worker, one resident translation worker and the
/// utterance/commit state for a single audio source.
pub struct IncrementalCaptionPipeline {
    pipeline: CaptionPipeline,
    streaming: StreamingConfig,
    commit: SemanticCommitPolicy,
    cadence: Option<Cadence>,
    // Desktop uses the same sample clock but keeps its overlapping
    // windows, speaker boundaries and sentence-level commits.
    live_cadence: Option<Cadence>,
    opening_model: Option<Box<super::CpuWhisperAsr>>,
    turbo: bool,
    preview_budget: Option<PreviewBudget>,
    recent_spacing: RecentSpacing,
    window: Window,
    continuation: Option<Continuation>,
    buffer: Vec<f32>,
    last_segments: Vec<Segment>,
    agreed_prefix: Option<Segment>,
    sentences: sentences::Sentences,
    current_stream: Option<u64>,
    speech_seen: bool,
    last_speaker_boundary: Option<i64>,
    utterance_start_ms: u64,
    last_speech_at_ms: u64,
    last_decode_at_ms: Option<u64>,
    last_partial_speech_ms: u64,
    // Silero's voiced clock continues across an artificial window cut.
    window_speech_origin_ms: u64,
    partial_start_ms: i64,
    partial_end_ms: i64,
    /// Audio-time origin for the neural lane. After a blocking decode, capture
    /// chunks can arrive several seconds late; their submission timestamp is
    /// not a caption timestamp. Anchor the first contiguous chunk once and
    /// advance neural window time by actual captured samples instead.
    neural_timeline_origin_ms: Option<u64>,
    neural_timeline_samples: u64,
    /// `None` preserves the original energy-gated lane. `Some` is only created
    /// through the explicit Silero entry point below.
    neural_gate: Option<Box<dyn SpeechWindowGate>>,
    metrics: StreamingMetrics,
    /// Draft updates produced while processing a blocking decode. They are
    /// delivered before the decode's main result so a provisional translation
    /// that became ready mid-decode can still reach the UI before the final
    /// replaces the draft.
    queued_updates: std::collections::VecDeque<StreamingUpdate>,
}

impl IncrementalCaptionPipeline {
    pub fn start(
        pipeline: PipelineConfig,
        streaming: StreamingConfig,
    ) -> Result<Self, PipelineError> {
        Self::start_with_gate(pipeline, streaming, None)
    }

    /// Start an incremental lane whose ASR scheduling is gated by the Rust
    /// Silero VAD boundary instead of chunk RMS energy. This is opt-in so the
    /// established energy-gated lane remains unchanged for existing callers.
    pub fn start_with_silero_vad(
        pipeline: PipelineConfig,
        streaming: StreamingConfig,
        vad: SileroVadPipelineConfig,
    ) -> Result<Self, PipelineError> {
        validate_streaming_config(&streaming)?;
        let model = SileroVadModel::load(&vad.runtime_dll, &vad.model_path, vad.intra_op_threads)
            .map_err(PipelineError::Vad)?;
        let gate = SpeechGate::new(model, vad.vad).map_err(PipelineError::Vad)?;
        Self::start_with_gate(pipeline, streaming, Some(Box::new(gate)))
    }

    fn start_with_gate(
        pipeline: PipelineConfig,
        streaming: StreamingConfig,
        mut neural_gate: Option<Box<dyn SpeechWindowGate>>,
    ) -> Result<Self, PipelineError> {
        validate_streaming_config(&streaming)?;
        if streaming.ct2_meeting && (neural_gate.is_none() || pipeline.cpu_asr.is_none()) {
            return Err(PipelineError::InvalidConfiguration(
                "CT2 meeting mode requires CT2 and Silero".into(),
            ));
        }
        if streaming.adaptive_streaming && neural_gate.is_none() {
            return Err(PipelineError::InvalidConfiguration(
                "adaptive streaming requires Silero VAD".into(),
            ));
        }
        let turbo = pipeline
            .asr_model
            .to_string_lossy()
            .contains("large-v3-turbo");
        let opening_path = pipeline.cpu_preview_model.clone();
        let pipeline = CaptionPipeline::start_async(pipeline)?;
        let cadence = streaming.adaptive_streaming.then(|| {
            Cadence::new(
                pipeline.info().asr.backend == livetrans_engine::Backend::Cpu,
                turbo,
            )
        });
        let preview_budget = (streaming.ct2_meeting
            && neural_gate.is_some()
            && matches!(&pipeline.engine, super::AsrRuntime::Ct2(model) if model.uses_turbo_meeting_defaults()))
        .then(PreviewBudget::default);
        if preview_budget.is_some()
            && let Some(gate) = neural_gate.as_mut()
        {
            gate.enable_meeting_endpoint();
        }
        // Optional and local only. Missing/invalid Base must not prevent
        // the selected Large model from starting or change its final output.
        let opening_model = opening_path
            .filter(|_| preview_budget.is_some())
            .and_then(|path| {
                super::CpuWhisperAsr::load_from_shared_ggml(
                    path,
                    super::CpuAsrConfig {
                        threads: pipeline.asr_threads as usize,
                        beam_size: 2,
                        initial_prompt: None,
                    },
                )
                .ok()
                .map(Box::new)
            });
        Ok(Self {
            pipeline,
            opening_model,
            preview_budget,
            recent_spacing: RecentSpacing::default(),
            cadence,
            live_cadence: None,
            turbo,
            window: Window::default(),
            continuation: None,
            streaming,
            commit: SemanticCommitPolicy::new(),
            buffer: Vec::new(),
            last_segments: Vec::new(),
            agreed_prefix: None,
            sentences: sentences::Sentences::default(),
            current_stream: None,
            speech_seen: false,
            last_speaker_boundary: None,
            utterance_start_ms: 0,
            last_speech_at_ms: 0,
            last_decode_at_ms: None,
            last_partial_speech_ms: 0,
            window_speech_origin_ms: 0,
            partial_start_ms: 0,
            partial_end_ms: 0,
            neural_timeline_origin_ms: None,
            neural_timeline_samples: 0,
            neural_gate,
            metrics: StreamingMetrics::default(),
            queued_updates: std::collections::VecDeque::new(),
        })
    }

    /// Run the first expensive Large Vulkan dispatch during model preparation.
    /// Synthetic silence stays outside the VAD, caption history and audio clock.
    pub fn prepare_live_decoder(&mut self) -> Result<(), PipelineError> {
        if self.turbo
            && self.info().asr.backend == livetrans_engine::Backend::Vulkan
            && let super::AsrRuntime::Whisper(engine) = &mut self.pipeline.engine
        {
            engine
                .decode(
                    &[0.0; 4096],
                    self.pipeline.asr_threads,
                    None,
                    Some(2),
                    None,
                    None,
                    None,
                )
                .map_err(PipelineError::AsrDecode)?;
        }
        Ok(())
    }

    /// Transfer translation scheduling to the live event loop before any PCM.
    /// Drop this owner before shutting down the lane so the supervisor can exit.
    pub fn take_live_translator(&mut self) -> Option<super::TranslationOwner> {
        if self.metrics.chunks_received != 0 {
            return None;
        }
        let owner = self.pipeline.translation_owner.take()?;
        if self.neural_gate.is_some() && self.cadence.is_none() && self.revisable_window() {
            let clock = Cadence::live(
                self.info().asr.backend == livetrans_engine::Backend::Cpu,
                self.turbo,
            );
            self.live_cadence = Some(if self.opening_model.is_some() {
                clock.with_base_opening()
            } else {
                clock
            });
        }
        Some(owner)
    }

    /// Large CT2 live drafts are spaced far enough apart to run the
    /// full translation search without blocking the recognition thread.
    pub fn prefers_full_live_translation(&self) -> bool {
        self.live_cadence.is_some() && self.preview_budget.is_some()
    }

    pub fn info(&self) -> &super::PipelineInfo {
        self.pipeline.info()
    }

    pub fn config(&self) -> &StreamingConfig {
        &self.streaming
    }

    pub fn metrics(&self) -> &StreamingMetrics {
        &self.metrics
    }

    /// Intermediate updates produced while a blocking push/tick/finish ran.
    /// Callers emit these before the update returned by that call.
    pub fn take_queued_updates(&mut self) -> Vec<StreamingUpdate> {
        self.queued_updates.drain(..).collect()
    }

    /// Whether this lane routes PCM through the optional Silero VAD gate.
    pub fn uses_silero_vad(&self) -> bool {
        self.neural_gate.is_some()
    }

    /// Feed one contiguous capture chunk and its monotonic arrival time.
    /// Callers must feed the same stream id until the source changes; a new
    /// id flushes the old utterance before any sample from the new source is
    /// accepted. Samples are 16 kHz mono f32 as produced by `AudioRuntime`.
    pub fn push_pcm(
        &mut self,
        stream_id: u64,
        pcm: &[f32],
        at_ms: u64,
    ) -> Result<StreamingUpdate, PipelineError> {
        self.push_pcm_with_defer(stream_id, pcm, at_ms, false)
    }

    /// Skip only intermediate adaptive drafts when draining queued capture.
    /// Real endpoints, the safety cap and explicit finish still decode.
    pub fn push_pcm_with_defer(
        &mut self,
        stream_id: u64,
        pcm: &[f32],
        at_ms: u64,
        defer_decode: bool,
    ) -> Result<StreamingUpdate, PipelineError> {
        self.metrics.chunks_received += 1;
        self.metrics.samples_received += pcm.len() as u64;
        self.metrics.level_q16 = (rms(&pcm[pcm.len().saturating_sub(1600)..]).clamp(0., 1.)
            * u16::MAX as f32)
            .round() as u16;
        let mut update = StreamingUpdate {
            stream_id,
            ..StreamingUpdate::default()
        };
        self.drain_translation_state(&mut update);
        self.sync_partial_translation(&mut update);
        if pcm.is_empty() {
            return Ok(update);
        }
        if pcm.iter().any(|sample| !sample.is_finite()) {
            return Err(PipelineError::InvalidPcm("samples must be finite"));
        }

        if self.current_stream != Some(stream_id) {
            if self.current_stream.is_some() {
                // The old stream's scheduler owns all of its buffered audio.
                // For the neural gate, classify its final partial window and
                // include that (trimmed) tail before finalizing the utterance.
                self.finish_active_utterance(at_ms, &mut update)?;
            } else {
                self.reset_utterance();
            }
            self.last_speaker_boundary = None;
            self.neural_timeline_origin_ms = None;
            self.neural_timeline_samples = 0;
            self.recent_spacing = RecentSpacing::default();
            if let Some(budget) = &mut self.preview_budget {
                *budget = PreviewBudget::default();
            }
            self.current_stream = Some(stream_id);
        }

        if self.neural_gate.is_some() {
            return self.push_pcm_neural(pcm, at_ms, update, defer_decode);
        }

        let energy = rms(pcm);
        let voiced = energy >= self.streaming.energy_threshold;
        if voiced {
            if !self.speech_seen {
                let chunk_ms =
                    (pcm.len() as f64 * 1000.0 / f64::from(SAMPLE_RATE_HZ)).round() as u64;
                self.utterance_start_ms = at_ms.saturating_sub(chunk_ms);
            }
            self.speech_seen = true;
            self.last_speech_at_ms = at_ms;
        } else if !self.speech_seen {
            self.metrics.silent_chunks_skipped += 1;
            self.sync_partial_translation(&mut update);
            return Ok(update);
        }
        self.buffer.extend_from_slice(pcm);
        update.buffered_audio_ms = self.buffer_audio_ms();

        let silence_ms = at_ms.saturating_sub(self.last_speech_at_ms);
        let due = self
            .last_decode_at_ms
            .is_none_or(|last| at_ms.saturating_sub(last) >= self.streaming.decode_interval_ms);
        if self.speech_seen
            && silence_ms >= self.streaming.endpoint_silence_ms
            && self.buffer_audio_ms() >= f64::from(self.streaming.min_decode_audio_ms as u32)
        {
            self.metrics.endpoint_flushes += 1;
            self.finish_utterance(at_ms, false, false, &mut update)?;
        } else if self.buffer_audio_ms() >= self.streaming.max_utterance_ms as f64 {
            self.metrics.max_window_flushes += 1;
            self.finish_utterance(at_ms, false, false, &mut update)?;
            self.reset_neural_gate();
        } else if due && self.buffer_audio_ms() >= self.streaming.min_decode_audio_ms as f64 {
            self.decode_and_observe(at_ms, &mut update)?;
        }
        update.buffered_audio_ms = self.buffer_audio_ms();
        self.sync_partial_translation(&mut update);
        Ok(update)
    }

    /// Advance scheduling while no new capture frames arrived.
    ///
    /// WASAPI loopback may suspend callbacks when no endpoint client is
    /// playing. A live service still needs to finalize an utterance after the
    /// endpoint silence interval. This method never adds samples; it only
    /// performs the same due/endpoint checks as `push_pcm` against the existing
    /// utterance buffer. `at_ms` must use the same monotonic clock as
    /// `push_pcm`.
    pub fn tick(&mut self, at_ms: u64) -> Result<StreamingUpdate, PipelineError> {
        let mut update = StreamingUpdate {
            stream_id: self.current_stream.unwrap_or_default(),
            ..StreamingUpdate::default()
        };
        self.drain_translation_state(&mut update);
        self.sync_partial_translation(&mut update);
        if !self.speech_seen {
            self.advance_held(at_ms as i64, &mut update);
            return Ok(update);
        }
        update.buffered_audio_ms = self.buffer_audio_ms();
        let silence_ms = at_ms.saturating_sub(self.last_speech_at_ms);
        let due = self
            .last_decode_at_ms
            .is_none_or(|last| at_ms.saturating_sub(last) >= self.streaming.decode_interval_ms);
        let neural_ct2 = self.neural_gate.is_some()
            && self.pipeline.asr_runtime() == super::AsrRuntimeKind::Ct2Cpu;
        if silence_ms >= self.streaming.endpoint_silence_ms
            && (self.cadence.is_some()
                || neural_ct2
                || self.window_speech_origin_ms != 0
                || self.buffer_audio_ms() >= self.streaming.min_decode_audio_ms as f64)
        {
            if self.neural_gate.is_some() {
                self.flush_neural_into_buffer(at_ms, &mut update)?;
            }
            self.metrics.endpoint_flushes += 1;
            self.finish_utterance(at_ms, false, false, &mut update)?;
            self.reset_neural_gate();
        } else if self.cadence.is_some() {
            // Wall-clock ticks never release fresh samples for an adaptive draft.
            return Ok(update);
        } else if self.buffer_audio_ms() >= self.streaming.max_utterance_ms as f64 {
            if self.neural_gate.is_some() {
                self.flush_neural_into_buffer(at_ms, &mut update)?;
            }
            self.metrics.max_window_flushes += 1;
            self.finish_utterance(at_ms, false, false, &mut update)?;
            self.reset_neural_gate();
        } else if !neural_ct2
            && due
            && self.buffer_audio_ms() >= self.streaming.min_decode_audio_ms as f64
        {
            self.decode_and_observe(at_ms, &mut update)?;
        }
        update.buffered_audio_ms = self.buffer_audio_ms();
        self.sync_partial_translation(&mut update);
        Ok(update)
    }

    /// Explicitly end the current stream/utterance at a pause or stop.
    pub fn finish_stream(
        &mut self,
        stream_id: u64,
        at_ms: u64,
    ) -> Result<StreamingUpdate, PipelineError> {
        let mut update = StreamingUpdate {
            stream_id,
            ..StreamingUpdate::default()
        };
        self.drain_translation_state(&mut update);
        self.sync_partial_translation(&mut update);
        if self.current_stream == Some(stream_id) {
            self.finish_active_utterance(at_ms, &mut update)?;
            self.neural_timeline_origin_ms = None;
            self.neural_timeline_samples = 0;
        }
        update.revised_captions.extend(
            self.pipeline
                .wait_for_pending_translations(std::time::Duration::from_secs(5)),
        );
        self.queue_partial_snapshots(stream_id);
        self.sync_partial_translation(&mut update);
        Ok(update)
    }

    fn finish_active_utterance(
        &mut self,
        at_ms: u64,
        update: &mut StreamingUpdate,
    ) -> Result<(), PipelineError> {
        self.flush_neural_into_buffer(at_ms, update)?;
        if self.speech_seen {
            self.finish_utterance(at_ms, false, true, update)?;
        } else {
            if !self.commit.buffer.is_empty() {
                self.commit.utterance_offset_ms = 0;
                let finished = self.commit.finish(&[])?;
                self.emit_captions(finished.finalized, update);
            }
            self.reset_utterance();
        }
        self.reset_neural_gate();
        Ok(())
    }

    pub fn shutdown(mut self) -> Result<(), PipelineError> {
        self.reset_utterance();
        self.pipeline.shutdown()
    }

    fn reset_utterance(&mut self) {
        self.reset_utterance_inner(false);
    }

    /// Reset the utterance scheduler while retaining the semantic buffer's
    /// cross-utterance tail (Dart resets its worker counters after an endpoint
    /// but deliberately does not clear `_subtitleBuffer`).
    fn reset_utterance_keeping_tail(&mut self) {
        self.reset_utterance_inner(true);
    }

    fn reset_utterance_inner(&mut self, keep_semantic_tail: bool) {
        self.buffer.clear();
        self.continuation = None;
        self.last_segments.clear();
        self.agreed_prefix = None;
        self.sentences = sentences::Sentences::default();
        if let Some(cadence) = self.cadence.as_mut().or(self.live_cadence.as_mut()) {
            cadence.reset();
            self.window = Window::default();
        }
        if !keep_semantic_tail {
            self.commit.reset();
        }
        self.speech_seen = false;
        self.utterance_start_ms = 0;
        self.last_speech_at_ms = 0;
        self.last_decode_at_ms = None;
        self.last_partial_speech_ms = 0;
        self.window_speech_origin_ms = 0;
        self.partial_start_ms = 0;
        self.partial_end_ms = 0;
        self.pipeline.reset_partial_translation();
    }

    fn reset_neural_gate(&mut self) {
        if let Some(gate) = self.neural_gate.as_deref_mut() {
            gate.reset_gate();
        }
    }

    /// The adaptive worker counts all released samples, then removes excess
    /// endpoint silence from the accumulated window (including older chunks).
    fn record_neural_update(&mut self, vad: &VadUpdate, at_ms: u64) {
        if self.cadence.is_some() && vad.speech_started && self.speech_seen {
            self.reset_utterance_keeping_tail();
        }
        if !self.speech_seen
            && (vad.speech_started || (self.cadence.is_some() && !vad.audio.is_empty()))
        {
            self.utterance_start_ms = at_ms.saturating_sub(released_duration_ms(vad.audio.len()));
            self.speech_seen = true;
        }
        if !self.speech_seen {
            return;
        }
        if vad.speech_active {
            self.last_speech_at_ms = at_ms;
        }
        if let Some(cadence) = self.cadence.as_mut().or(self.live_cadence.as_mut()) {
            let trim = if vad.speech_ended {
                vad.trim_tail_samples
            } else {
                0
            };
            cadence.consume(&mut self.buffer, &vad.audio, trim);
        } else if self.streaming.ct2_meeting {
            self.buffer.extend_from_slice(&vad.audio);
            if vad.speech_ended {
                self.buffer
                    .truncate(self.buffer.len().saturating_sub(vad.trim_tail_samples));
            }
        } else {
            self.buffer.extend_from_slice(trimmed_vad_audio(vad));
        }
    }

    fn flush_neural_into_buffer(
        &mut self,
        at_ms: u64,
        _update: &mut StreamingUpdate,
    ) -> Result<(), PipelineError> {
        if let Some(gate) = self.neural_gate.as_deref_mut() {
            let flushed = gate.flush_pending().map_err(PipelineError::Vad)?;
            self.record_neural_update(&flushed, at_ms);
        }
        Ok(())
    }

    /// Speaker changes use the same absolute clock as the caption buffer.
    pub fn note_speaker_boundary(&mut self, at: i64) {
        self.last_speaker_boundary = Some(at);
    }

    fn advance_held(&mut self, now: i64, update: &mut StreamingUpdate) {
        if !self.commit.cross_utterance_tail {
            return;
        }
        let changed = self
            .last_speaker_boundary
            .is_some_and(|at| at >= self.commit.buffer.end_ms() && at <= now);
        if self.speech_seen && (!self.streaming.ct2_meeting || !changed) {
            return;
        }
        let released = self.commit.advance_pause(now, changed);
        if released.is_empty() {
            return;
        }
        self.emit_captions(released, update);
        self.pipeline.reset_partial_translation();
        self.show_held(now as u64, update);
        self.sync_partial_translation(update);
    }

    fn show_held(&mut self, at_ms: u64, update: &mut StreamingUpdate) {
        update.partial = self.commit.buffer.text().to_owned();
        (self.partial_start_ms, self.partial_end_ms) = if update.partial.is_empty() {
            (0, 0)
        } else {
            (self.commit.buffer.start_ms(), self.commit.buffer.end_ms())
        };
        update.partial_start_ms = self.partial_start_ms;
        update.partial_end_ms = self.partial_end_ms;
        if !update.partial.is_empty() {
            self.pipeline
                .observe_partial_translation(&update.partial, at_ms);
        }
    }

    fn push_pcm_neural(
        &mut self,
        pcm: &[f32],
        at_ms: u64,
        mut update: StreamingUpdate,
        defer_decode: bool,
    ) -> Result<StreamingUpdate, PipelineError> {
        // The audio runtime coalesces unread PCM (up to several seconds after a
        // blocking ASR call). A single `SpeechGate::process` may therefore span
        // several Silero windows and several speaking -> idle -> speaking
        // transitions; its aggregate `speech_ended` bit is not permission to
        // finish all of that audio as one utterance. Advance the gate by one
        // fixed Silero window at a time and act on each real transition.
        let total_samples = pcm.len();
        let chunk_start_sample = self.neural_timeline_samples;
        if self.neural_timeline_origin_ms.is_none() {
            self.neural_timeline_origin_ms = Some(neural_timeline_origin_ms(at_ms, total_samples));
        }
        let timeline_origin_ms = self
            .neural_timeline_origin_ms
            .expect("origin was initialized for the first neural chunk");
        self.neural_timeline_samples = self
            .neural_timeline_samples
            .saturating_add(total_samples as u64);
        let mut processed_samples = 0usize;
        let mut saw_speech = false;
        let mut speech_ms = 0;
        let mut silence_ms = 0;
        while processed_samples < total_samples {
            let gate = self
                .neural_gate
                .as_deref_mut()
                .expect("neural branch requires a gate");
            // Stop exactly at the next inference boundary. Otherwise resetting
            // Silero could discard the start of the following utterance.
            let width = if self.cadence.is_some() || self.streaming.ct2_meeting {
                WINDOW_SAMPLES - gate.pending_samples()
            } else {
                WINDOW_SAMPLES
            };
            let end = (processed_samples + width).min(total_samples);
            let window_at_ms =
                neural_window_end_ms(timeline_origin_ms, chunk_start_sample + end as u64);
            let vad = gate
                .feed_pcm(&pcm[processed_samples..end])
                .map_err(PipelineError::Vad)?;
            processed_samples = end;
            if std::env::var_os("LIVETRANS_TRACE_PIPELINE").is_some()
                && (vad.speech_started || vad.speech_ended)
            {
                eprintln!(
                    "[pipeline-trace] vad at_ms={} window_ms={} started={} ended={} active={} buffer_ms={:.0}",
                    at_ms,
                    window_at_ms,
                    vad.speech_started,
                    vad.speech_ended,
                    vad.speech_active,
                    self.buffer_audio_ms()
                );
            }
            // Only an onset keeps the current utterance open. A window that
            // closed it cannot also be treated as the start of another one.
            self.advance_held(window_at_ms as i64, &mut update);
            self.record_neural_update(&vad, window_at_ms);
            if self.cadence.is_some() && vad.speech_active && self.speech_seen {
                // Inactivity ticks run on the arrival clock. The sample clock
                // can lag after a WASAPI pause or a blocking decode.
                self.last_speech_at_ms = at_ms;
            }
            speech_ms = vad.speech_ms.saturating_sub(self.window_speech_origin_ms);
            silence_ms = vad.silence_ms;
            if !self.speech_seen {
                continue;
            }
            saw_speech = true;
            update.buffered_audio_ms = self.buffer_audio_ms();
            if vad.speech_ended {
                self.metrics.endpoint_flushes += 1;
                self.finish_utterance(at_ms, false, false, &mut update)?;
                if self.cadence.is_some() && !self.streaming.ct2_meeting {
                    // Worker.begin resets the recurrent VAD after every endpoint.
                    self.reset_neural_gate();
                }
                continue;
            }

            // Endpoint and max-window decisions remain grounded in audio
            // duration. Periodic partial decoding is intentionally deferred
            // until every window in this submitted chunk has crossed the VAD.
            // A blocking decode may have let several seconds of PCM coalesce;
            // decoding as soon as the first 800 ms window is seen would spend a
            // full decode on a partial hypothesis that a later window in the
            // same chunk is about to finalize anyway.
            let at_limit = if self.cadence.is_some() {
                self.buffer.len() >= MAX_WINDOW
            } else {
                self.buffer_audio_ms() >= self.streaming.max_utterance_ms as f64
            };
            if at_limit {
                self.metrics.max_window_flushes += 1;
                if self.cadence.is_some() {
                    self.finish_utterance(at_ms, false, false, &mut update)?;
                    self.reset_neural_gate();
                } else {
                    self.roll_window(at_ms, vad.speech_ms, &mut update)?;
                    speech_ms = vad.speech_ms.saturating_sub(self.window_speech_origin_ms);
                }
            }
        }
        // Issue at most one draft after handling every endpoint in the chunk.
        let ct2 = self.pipeline.asr_runtime() == super::AsrRuntimeKind::Ct2Cpu;
        // A blocking final may already have consumed more than the queue
        // budget inside this coalesced chunk. Publish the final now and
        // inspect the next chunk before starting another speculative decode.
        let defer_decode = defer_decode
            || (self.streaming.ct2_meeting && update.decoded && update.asr_decode_ms > 500);
        let due = if let Some(clock) = &self.live_cadence {
            // Keep VAD endpoints and catch-up work ahead of speculative
            // passes. The interval learns actual wall time including IPC.
            // Do not queue a near-duplicate Large CPU pass immediately
            // before the mandatory full-window decode.
            let wait_for_boundary = self.preview_budget.is_some()
                && clock.near_boundary(
                    self.buffer.len(),
                    self.streaming.max_utterance_ms,
                    self.agreed_prefix.is_some()
                        && self.sentences.end_ms == 0
                        && self.continuation.is_none(),
                );
            clock.due(
                self.buffer.len(),
                defer_decode || silence_ms >= 96 || wait_for_boundary,
            )
        } else if let Some(cadence) = &self.cadence {
            // Do not block a pending Silero endpoint with an extra CT2 draft.
            let trailing_silence = ct2 && silence_ms >= 96;
            let enough_speech = !self.streaming.ct2_meeting
                || meeting_partial_due(speech_ms, silence_ms, self.last_partial_speech_ms, true);
            enough_speech && cadence.due(self.buffer.len(), defer_decode || trailing_silence)
        } else {
            let voiced = if self.info().asr.backend == livetrans_engine::Backend::Vulkan {
                // Keep the initial response fast. Later turns can include
                // pre-roll, so avoid sending a mostly silent / truncated
                // prefix to the GPU. Final decodes never use this guard.
                (self.metrics.decodes == 0 || self.buffer.len() >= 1100 * 16)
                    && vulkan_preview_due(speech_ms, silence_ms, self.last_partial_speech_ms)
            } else if !ct2 {
                true
            } else if self.preview_budget.is_some() {
                turbo_partial_due(speech_ms, silence_ms, self.last_partial_speech_ms)
            } else if self.streaming.ct2_meeting {
                meeting_partial_due(speech_ms, silence_ms, self.last_partial_speech_ms, false)
            } else {
                ct2_partial_due(speech_ms, silence_ms, self.last_partial_speech_ms)
            };
            voiced
                && !(self.streaming.ct2_meeting && defer_decode)
                && self.last_decode_at_ms.is_none_or(|last| {
                    at_ms.saturating_sub(last) >= self.streaming.decode_interval_ms
                })
                && self.buffer_audio_ms() >= self.streaming.min_decode_audio_ms as f64
        };
        let within_budget = self.live_cadence.is_some()
            || self.preview_budget.as_ref().is_none_or(|budget| {
                budget.allows(speech_ms.saturating_sub(self.last_partial_speech_ms))
            });
        if self.speech_seen && due && within_budget {
            self.decode_and_observe(at_ms, &mut update)?;
            self.last_partial_speech_ms = speech_ms;
        }
        update.buffered_audio_ms = self.buffer_audio_ms();
        if !saw_speech {
            self.metrics.silent_chunks_skipped += 1;
        }
        Ok(update)
    }

    // A model window is not a VAD endpoint. Preserve recurrent state,
    // unclassified samples and every sample after the chosen boundary.
    fn roll_window(
        &mut self,
        at_ms: u64,
        voiced_ms: u64,
        update: &mut StreamingUpdate,
    ) -> Result<(), PipelineError> {
        let start = self.utterance_start_ms;
        let committed = if self.commit.buffer.is_not_empty() {
            self.commit.buffer.start_ms()
        } else {
            self.commit.last_end_ms.unwrap_or_default()
        };
        let floor = (committed.max(self.sentences.end_ms).max(0) as u64).saturating_sub(start);
        let mut cut = continuation_cut(&self.buffer, floor);
        // The first sound after a low-energy cut may still be part of a
        // word. Reconcile this brief shared audio before sending it to MT.
        let overlap = cut < self.buffer.len()
            && (self.info().asr.backend == livetrans_engine::Backend::Vulkan
                || (self.streaming.ct2_meeting
                    && self.pipeline.shared_translator.is_some()
                    && !self.pipeline.uses_async_translation()));
        let mut tail = if overlap {
            self.buffer[cut..].to_vec()
        } else {
            self.buffer.split_off(cut)
        };
        self.finish_utterance(at_ms, overlap, false, update)?;
        if overlap && self.continuation.is_none() {
            cut += tail.len();
            tail.clear();
        }
        let retained_ms = released_duration_ms(tail.len());
        if std::env::var_os("LIVETRANS_TRACE_PIPELINE").is_some() {
            eprintln!(
                "[pipeline-trace] rollover start_ms={start} cut_samples={cut} retained_samples={}",
                tail.len()
            );
        }
        self.buffer.extend_from_slice(&tail);
        self.utterance_start_ms = start + released_duration_ms(cut);
        self.speech_seen = true;
        self.last_speech_at_ms = at_ms;
        self.window_speech_origin_ms = voiced_ms.saturating_sub(retained_ms);
        Ok(())
    }

    fn buffer_audio_ms(&self) -> f64 {
        self.buffer.len() as f64 * 1000.0 / f64::from(SAMPLE_RATE_HZ)
    }

    fn decode_buffered(
        &mut self,
        pass: super::GatedPass,
    ) -> Result<(Vec<Segment>, u64), PipelineError> {
        let started = std::time::Instant::now();
        let mut decoded = self.pipeline.decode_asr(
            &self.buffer,
            self.neural_gate.as_ref().map(|_| pass),
            self.speech_seen,
        )?;
        // Vulkan timestamps may include the worker's synthetic silence.
        if (self.cadence.is_some() || self.info().asr.backend == livetrans_engine::Backend::Vulkan)
            && self.pipeline.asr_runtime() == super::AsrRuntimeKind::WhisperCpp
        {
            window::bound_whisper_timestamps(&mut decoded.segments, self.buffer.len())?;
        }
        if let Some(cadence) = self.cadence.as_mut().or(self.live_cadence.as_mut()) {
            decoded.decode_ms = started.elapsed().as_millis() as u64;
            cadence.record(decoded.decode_ms);
        }
        if std::env::var_os("LIVETRANS_TRACE_PIPELINE").is_some() {
            eprintln!(
                "[pipeline-trace] decode samples={} reported_ms={} wall_ms={}",
                self.buffer.len(),
                decoded.decode_ms,
                started.elapsed().as_millis()
            );
        }
        if let Some(budget) = &mut self.preview_budget {
            budget.record(
                pass,
                released_duration_ms(self.buffer.len()),
                started.elapsed().as_millis() as u64,
            );
        }
        self.metrics.decodes += 1;
        self.metrics.decode_ms_total += decoded.decode_ms;
        Ok((decoded.segments, decoded.decode_ms))
    }

    // A revisable decode replaces the current line. Committed text is
    // aligned by word before exposing the next unfinished suffix.
    fn revisable_window(&self) -> bool {
        self.streaming.ct2_meeting
            || (self.neural_gate.is_some()
                && self.cadence.is_none()
                && self.info().asr.backend == livetrans_engine::Backend::Vulkan)
    }

    fn decode_and_observe(
        &mut self,
        at_ms: u64,
        update: &mut StreamingUpdate,
    ) -> Result<(), PipelineError> {
        let pass = if self.streaming.ct2_meeting {
            super::GatedPass::MeetingDraft
        } else {
            super::GatedPass::Draft
        };
        // last_decode_at_ms also tracks the preceding turn's endpoint.
        // Keep short speculative passes off the Large CPU path on every
        // turn. Once Large has observed this window, never revert to Base.
        if self.last_segments.is_empty()
            && !self.commit.cross_utterance_tail
            && self.continuation.is_none()
            && self.buffer.len() <= 3_600 * 16
            && let Some(model) = &self.opening_model
            && let Some(clock) = &mut self.live_cadence
        {
            let start = std::time::Instant::now();
            let result = model.transcribe_window(&self.buffer, super::SOURCE_LANGUAGE, pass, true);
            let ms = start.elapsed().as_millis() as u64;
            self.metrics.decodes += 1;
            self.metrics.decode_ms_total += ms;
            clock.record(ms);
            self.last_decode_at_ms = Some(at_ms);
            // This tentative text bypasses the commit buffer entirely.
            if let Ok(draft) = result
                && !draft.text.trim().is_empty()
            {
                update.decoded = true;
                update.asr_decode_ms = ms;
                update.partial = draft.text;
                update.partial_start_ms = self.utterance_start_ms as i64;
                update.partial_end_ms = update.partial_start_ms + self.buffer.len() as i64 / 16;
            }
            return Ok(());
        }
        let (mut segments, decode_ms) = self.decode_buffered(pass)?;
        if self.live_cadence.is_some()
            && (segments.iter().all(|s| s.text.trim().is_empty())
                || continuation::looping_onset(&segments, self.buffer.len()))
        {
            // Keep the last useful source on screen. A blank retry must
            // not replace a growing line with a shorter fallback prefix.
            self.last_decode_at_ms = Some(at_ms);
            return Ok(());
        }
        self.commit.utterance_offset_ms = self.utterance_start_ms as i64;
        let processed_end_ms = self.utterance_start_ms as i64
            + self.window.offset_ms().round() as i64
            + (self.buffer.len() as i64 * 1000 / i64::from(SAMPLE_RATE_HZ));
        let mut observed = if self.revisable_window() {
            if segments.iter().any(|s| !s.text.trim().is_empty()) {
                self.agreed_prefix = continuation::agreement(&self.last_segments, &segments);
            } else if let Some(confirmed) = &self.agreed_prefix {
                segments = vec![confirmed.clone()];
            }
            self.commit.meeting_preview(&segments)?
        } else if let Some(cadence) = &self.cadence {
            let stable = self
                .window
                .observe(&mut self.buffer, &mut segments, cadence.lookahead)?;
            self.commit.observe_worker(&segments, Some(stable))?
        } else {
            self.commit.observe(&segments)?
        };
        let (mut partial_start_ms, mut partial_end_ms) =
            self.commit.partial_window_ms(&observed, processed_end_ms);
        if self.revisable_window()
            && !self.commit.cross_utterance_tail
            && self.pipeline.shared_translator.is_some()
            && !self.pipeline.uses_async_translation()
        {
            let agreed = self
                .agreed_prefix
                .as_ref()
                .map_or(0, |s| s.text.split_whitespace().count());
            while let Some(mut sentence) = self.sentences.observe(
                &observed.transcript,
                agreed,
                self.utterance_start_ms as i64,
                processed_end_ms,
                self.continuation.is_none(),
            ) {
                if let Some(join) = self.continuation.take() {
                    sentence.text = join.join(&sentence.text);
                    sentence.start_ms = join.pending.start_ms;
                }
                observed.finalized.push(sentence);
            }
            // Translation sees only the open suffix. A re-decode contains
            // the full utterance, including already committed captions.
            let preview = if self.prefers_full_live_translation() {
                sentences::onset_preview(&observed.transcript, self.buffer.len())
            } else {
                &observed.transcript
            };
            observed.partial = self.sentences.pending(preview);
            partial_start_ms = partial_start_ms.max(self.sentences.end_ms);
            partial_end_ms = partial_end_ms.max(processed_end_ms);
        }
        if let Some(join) = &self.continuation {
            observed.partial = join.preview(&observed.partial);
            partial_start_ms = join.pending.start_ms;
            partial_end_ms = processed_end_ms.max(join.pending.end_ms);
        }
        if self.prefers_full_live_translation() {
            let visible = sentences::readable_draft(&observed.partial).len();
            observed.partial.truncate(visible);
        }
        self.last_segments = segments;
        self.last_decode_at_ms = Some(at_ms);
        update.decoded = true;
        update.asr_decode_ms = decode_ms;
        update.transcript = observed.transcript;
        update.partial = observed.partial;
        // Translation runs concurrently with the blocking decode. Drain the
        // owner again before committing the new captions so a draft that
        // finished while the ASR worker was busy can be matched and reused by
        // the final that arrives in this same update.
        let draft_was_pending = update.partial_translation_status == TranslationStatus::Pending
            && update.partial_revision != 0;
        let previous_preview = self.pipeline.partial_text().to_owned();
        self.drain_translation_state(update);
        // A partial decode is about to replace the preview with a new
        // hypothesis. Deliver a translation that arrived during the blocking
        // decode as its own update first, while its revision and text still
        // match, instead of dropping it together with the old draft.
        if draft_was_pending
            && !previous_preview.is_empty()
            && previous_preview != update.partial
            && self.pipeline.partial_translation().status == TranslationStatus::Translated
        {
            self.queue_translated_preview(update);
        }
        self.emit_captions(observed.finalized, update);
        self.pipeline
            .observe_partial_translation(&update.partial, at_ms);
        self.partial_start_ms = partial_start_ms;
        self.partial_end_ms = partial_end_ms;
        update.partial_start_ms = partial_start_ms;
        update.partial_end_ms = partial_end_ms;
        self.sync_partial_translation(update);
        Ok(())
    }

    fn finish_utterance(
        &mut self,
        at_ms: u64,
        overlap: bool,
        terminal: bool,
        update: &mut StreamingUpdate,
    ) -> Result<(), PipelineError> {
        if !self.speech_seen {
            self.reset_utterance();
            return Ok(());
        }
        let uses_neural_gate = self.neural_gate.is_some();
        let decoded_now = !self.buffer.is_empty();
        if std::env::var_os("LIVETRANS_TRACE_PIPELINE").is_some() {
            eprintln!(
                "[pipeline-trace] finish at_ms={} decode_again={} buffer_samples={} decodes_so_far={}",
                at_ms,
                decoded_now,
                self.buffer.len(),
                self.metrics.decodes
            );
        }
        self.commit.utterance_offset_ms = self.utterance_start_ms as i64;
        if decoded_now {
            let pass = if self.streaming.ct2_meeting {
                super::GatedPass::MeetingEndpoint
            } else {
                super::GatedPass::Endpoint
            };
            let (mut segments, decode_ms) = self.decode_buffered(pass)?;
            if self.preview_budget.is_some() {
                for segment in &mut segments {
                    self.recent_spacing.observe(&mut segment.text);
                }
            }
            if self.revisable_window()
                && segments.iter().all(|s| s.text.trim().is_empty())
                && let Some(confirmed) = self.agreed_prefix.take()
            {
                segments = vec![confirmed];
            }
            self.window.restore_clock(&mut segments);
            update.decoded = true;
            update.asr_decode_ms = decode_ms;
            self.last_segments = segments;
        }
        self.sentences
            .trim_final(&mut self.last_segments, self.utterance_start_ms as i64);
        let mut finished = if self.revisable_window() {
            self.commit
                .meeting_endpoint(&self.last_segments, terminal)?
        } else if terminal {
            self.commit.finish(&self.last_segments)?
        } else {
            self.commit.endpoint(&self.last_segments)?
        };
        if (overlap || self.continuation.is_some()) && self.commit.cross_utterance_tail {
            finished
                .finalized
                .extend(self.commit.advance_pause(self.commit.buffer.end_ms(), true));
        }
        if let Some(join) = self.continuation.take() {
            if let Some(first) = finished.finalized.first_mut() {
                first.text = join.join(&first.text);
                first.start_ms = join.pending.start_ms;
                first.end_ms = first.end_ms.max(join.pending.end_ms);
            } else {
                finished.finalized.push(join.pending);
            }
        }
        let next = if overlap {
            Continuation::hold(&mut finished.finalized)
        } else {
            None
        };
        update.transcript = finished.transcript;
        update.partial.clear();
        update.partial_start_ms = 0;
        update.partial_end_ms = 0;
        // The final decode blocks this lane just like a partial decode. Pick
        // up a provisional translation that completed during that time before
        // emitting the final caption, so its draft can be reused in place.
        let draft_was_pending = update.partial_translation_status == TranslationStatus::Pending
            && update.partial_revision != 0;
        self.drain_translation_state(update);
        // Finalization resets the draft below. If the provisional answer is
        // ready but the final text differs from the draft (so it cannot be
        // reused), still deliver the completed draft as its own update before
        // the final replaces it.
        if draft_was_pending
            && !self.pipeline.partial_text().is_empty()
            && self.pipeline.partial_translation().status == TranslationStatus::Translated
        {
            self.queue_translated_preview(update);
        }
        self.emit_captions(finished.finalized, update);
        if terminal {
            self.reset_utterance();
        } else {
            self.reset_utterance_keeping_tail();
            if let Some(join) = next {
                update.partial = join.pending.text.clone();
                self.partial_start_ms = join.pending.start_ms;
                self.partial_end_ms = join.pending.end_ms;
                update.partial_start_ms = self.partial_start_ms;
                update.partial_end_ms = self.partial_end_ms;
                self.pipeline
                    .observe_partial_translation(&update.partial, at_ms);
                self.continuation = Some(join);
            } else if self.commit.cross_utterance_tail {
                self.show_held(at_ms, update);
            }
        }
        // An endpoint/max-window decode also spent the same blocking budget as
        // a periodic partial decode. Keep the neural lane's cadence clock across
        // the utterance reset so another partial decode is not launched
        // immediately for audio already seen in this catch-up frame.
        if uses_neural_gate && decoded_now {
            self.last_decode_at_ms = Some(at_ms);
        }
        self.sync_partial_translation(update);
        Ok(())
    }

    fn emit_captions(&mut self, stable: Vec<StableCaption>, update: &mut StreamingUpdate) {
        for caption in stable.into_iter().flat_map(continuation::translation_parts) {
            let processed = if self.pipeline.shared_translator.is_some()
                && !self.pipeline.uses_async_translation()
            {
                // Only recognition and caption IDs belong to this thread.
                let id = self.pipeline.next_id;
                self.pipeline.next_id = id.saturating_add(1);
                ProcessedCaption {
                    id,
                    caption: livetrans_core::Caption::new(
                        caption.start_ms,
                        caption.end_ms,
                        caption.text,
                        super::CAPTION_LANGUAGE,
                        "",
                    ),
                    translation: None,
                    translation_error: None,
                    translation_cached: false,
                    no_speech_probability: caption.no_speech_probability,
                    avg_log_probability: caption.avg_log_probability,
                }
            } else if self.pipeline.uses_async_translation() {
                self.pipeline.finalize_stream_caption_async(caption)
            } else {
                self.pipeline.finalize_stream_caption(caption)
            };
            if processed.translation_cached {
                self.metrics.translation_cache_hits += 1;
            } else {
                self.metrics.translation_requests += 1;
            }
            self.metrics.finalized_captions += 1;
            update.captions.push(processed);
        }
    }

    fn sync_partial_translation(&self, update: &mut StreamingUpdate) {
        let state = self.pipeline.partial_translation();
        update.partial_translation = state.translation;
        update.partial_translation_status = state.status;
        update.partial_revision = state.revision;
    }

    fn drain_translation_state(&mut self, update: &mut StreamingUpdate) {
        update
            .revised_captions
            .extend(self.pipeline.drain_translation_updates());
        self.queue_partial_snapshots(update.stream_id);
    }

    fn queue_partial_snapshots(&mut self, stream_id: u64) {
        let snapshots = self.pipeline.take_partial_translation_snapshots();
        if snapshots.is_empty() {
            return;
        }
        let partial = self.pipeline.partial_text().to_owned();
        for state in snapshots {
            self.queued_updates.push_back(StreamingUpdate {
                stream_id,
                // A token-boundary draft belongs to the old partial text; it
                // must not carry the transcript of a decode that is about to
                // replace that draft.
                transcript: String::new(),
                partial: partial.clone(),
                partial_translation: state.translation,
                partial_translation_status: state.status,
                partial_revision: state.revision,
                partial_start_ms: self.partial_start_ms,
                partial_end_ms: self.partial_end_ms,
                ..StreamingUpdate::default()
            });
        }
    }

    fn queue_translated_preview(&mut self, update: &StreamingUpdate) {
        let state = self.pipeline.partial_translation();
        let preview = StreamingUpdate {
            stream_id: update.stream_id,
            // This is a non-decoding update carrying the old draft; it must
            // not leak the transcript of the decode that is about to replace
            // that draft.
            transcript: String::new(),
            partial: self.pipeline.partial_text().to_owned(),
            partial_translation: state.translation,
            partial_translation_status: state.status,
            partial_revision: state.revision,
            partial_start_ms: self.partial_start_ms,
            partial_end_ms: self.partial_end_ms,
            ..StreamingUpdate::default()
        };
        self.queued_updates.push_back(preview);
    }
}

/// Character-stable prefix plus the original semantic subtitle buffer.
///
/// `IncrementalCommitPolicy` finds the leading characters shared by two
/// consecutive hypotheses. Instead of waiting only for complete sentences,
/// every newly stable slice is appended to the ported `SubtitleBuffer` (the
/// Dart `SubtitleBuffer.ingest/tick/flush` owner). The buffer decides when a
/// subtitle is safe to translate: grammar, enough words, a pause or an
/// endpoint. This is the streaming pipeline's entry point for the semantic
/// rules; callers do not need to call `SemanticSegmenter` separately.
///
/// This is not yet the full Dart `RealtimePipeline` pump: the worker-side
/// stable-prefix normalisation, paragraph breaks, cross-utterance carry and
/// provisional translation state are reproduced here. The audio backlog and
/// timeline buffer are separate ports, and decoding is still synchronous.
#[derive(Debug, Default)]
struct SemanticCommitPolicy {
    policy: IncrementalCommitPolicy,
    buffer: SubtitleBuffer,
    /// Transcript characters already handed to `buffer`. The policy's own
    /// sentence counter is deliberately not used here, because a sentence may
    /// be translated before its terminal punctuation becomes stable.
    fed_chars: usize,
    /// Characters already confirmed by an emitted final or a paragraph cut.
    /// This is the Dart `_lockedWorkerChars` analogue: it lets a later
    /// hypothesis change case, punctuation or a number word without spending
    /// the already-confirmed semantic prefix.
    locked_chars: usize,
    /// End of the last slice offered to the buffer, used to start the next one.
    last_end_ms: Option<i64>,
    /// The transcript of the previous hypothesis, used for the Dart paragraph
    /// rule "a boundary is actionable once the same prefix survives another
    /// snapshot" even when it is longer than the character-stable prefix.
    previous_transcript: Vec<char>,
    /// Absolute audio time corresponding to local segment time zero for the
    /// utterance currently being observed. Buffer timestamps stay absolute so
    /// an unfinished tail can carry across endpoints without shifting.
    utterance_offset_ms: i64,
    /// Dart `_crossUtteranceTail`: the buffer still holds a fragment from the
    /// previous endpoint. Paragraph scanning stays off until it drains.
    cross_utterance_tail: bool,
    carry_text: String,
    carry_start_ms: i64,
    carry_end_ms: i64,
    /// Absolute time range and probabilities that produced a buffered tail
    /// carried across an endpoint. `carry_text` and timestamps alone cannot
    /// recover these once the decoder resets for the next utterance.
    carry_confidence: Option<ConfidenceSpan>,
}

#[derive(Debug, Clone, Copy)]
struct ConfidenceSpan {
    start_ms: i64,
    end_ms: i64,
    no_speech_probability: Option<f64>,
    avg_log_probability: Option<f64>,
}

/// Normalize segment probabilities to the same absolute clock as
/// `observed.stable_start_ms`/`stable_end_ms` (which add `utterance_offset_ms`).
fn confidence_spans(segments: &[Segment], offset_ms: i64) -> Vec<ConfidenceSpan> {
    let Ok(timed) = super::normalize_segments(segments) else {
        return Vec::new();
    };
    timed
        .into_iter()
        .map(|segment| ConfidenceSpan {
            start_ms: segment.start_ms.saturating_add(offset_ms),
            end_ms: segment.end_ms.saturating_add(offset_ms),
            no_speech_probability: segment.no_speech_probability,
            avg_log_probability: segment.avg_log_probability,
        })
        .collect()
}

fn span_covers_caption(span: &ConfidenceSpan, start_ms: i64, end_ms: i64) -> bool {
    if end_ms > start_ms {
        span.end_ms > start_ms && span.start_ms < end_ms
    } else {
        span.start_ms <= start_ms && start_ms <= span.end_ms
    }
}

/// This mirrors `sentences_in_range` in `incremental.rs`: no-speech comes from
/// the first segment covering the caption, average log-prob from the last.
/// Semantic buffering can combine or split sentences after that computation,
/// so reapply the same rule to each final caption's absolute time window.
fn attach_confidence(released: &mut [StableCaption], spans: &[ConfidenceSpan]) {
    for caption in released {
        let start_ms = caption.start_ms;
        let end_ms = caption.end_ms.max(start_ms);
        let first = spans
            .iter()
            .find(|span| span_covers_caption(span, start_ms, end_ms))
            .or_else(|| spans.iter().find(|span| span.start_ms >= start_ms));
        let last = spans
            .iter()
            .rev()
            .find(|span| span_covers_caption(span, start_ms, end_ms))
            .or_else(|| spans.iter().rev().find(|span| span.end_ms <= end_ms));
        caption.no_speech_probability = first.and_then(|span| span.no_speech_probability);
        caption.avg_log_probability = last.and_then(|span| span.avg_log_probability);
    }
}

fn confidence_for_window(
    spans: &[ConfidenceSpan],
    start_ms: i64,
    end_ms: i64,
) -> Option<ConfidenceSpan> {
    let first = spans
        .iter()
        .find(|span| span_covers_caption(span, start_ms, end_ms));
    let last = spans
        .iter()
        .rev()
        .find(|span| span_covers_caption(span, start_ms, end_ms));
    first.or(last).map(|_| ConfidenceSpan {
        start_ms,
        end_ms: end_ms.max(start_ms),
        no_speech_probability: first.and_then(|span| span.no_speech_probability),
        avg_log_probability: last.and_then(|span| span.avg_log_probability),
    })
}

impl SemanticCommitPolicy {
    fn new() -> Self {
        Self::default()
    }

    fn reset(&mut self) {
        self.policy.reset();
        self.buffer.clear();
        self.fed_chars = 0;
        self.locked_chars = 0;
        self.last_end_ms = None;
        self.previous_transcript.clear();
        self.utterance_offset_ms = 0;
        self.cross_utterance_tail = false;
        self.carry_text.clear();
        self.carry_start_ms = 0;
        self.carry_end_ms = 0;
        self.carry_confidence = None;
    }

    /// The provisional paragraph is timed exactly like Dart's RealtimePipeline:
    /// while the semantic buffer holds it, start at the buffer's first item;
    /// before the buffer has received it, start after the previous finalized
    /// paragraph. Its end is the audio processed so far, not wall time (paused
    /// capture must not make the preview grow).
    fn partial_window_ms(&self, observed: &IncrementalUpdate, processed_end_ms: i64) -> (i64, i64) {
        if observed.partial.trim().is_empty() {
            return (0, 0);
        }
        let start_ms = if self.buffer.is_not_empty() {
            self.buffer.start_ms()
        } else {
            self.last_end_ms.unwrap_or(observed.stable_start_ms)
        };
        (start_ms, processed_end_ms.max(start_ms))
    }

    fn observe(&mut self, segments: &[Segment]) -> Result<IncrementalUpdate, PipelineError> {
        self.observe_worker(segments, None)
    }

    // CT2 returns one hypothesis per VAD window. Two matching drafts can
    // still be revised at the endpoint, including the first word. Never feed
    // provisional characters to the semantic buffer or lock a prefix here.
    fn meeting_preview(&self, segments: &[Segment]) -> Result<IncrementalUpdate, PipelineError> {
        let mut draft =
            IncrementalCommitPolicy::default().observe_with_prefix(segments, Some(0))?;
        draft.stable_start_ms = self.utterance_offset_ms;
        draft.stable_end_ms = self.utterance_offset_ms;
        if self.cross_utterance_tail {
            draft.partial = livetrans_core::merge_subtitle_text(self.buffer.text(), &draft.partial);
        }
        Ok(draft)
    }

    // Only a confirmed decode can enter the original paragraph segmenter.
    // A Silero endpoint may leave a clause for the next utterance.
    fn meeting_endpoint(
        &mut self,
        segments: &[Segment],
        terminal: bool,
    ) -> Result<IncrementalUpdate, PipelineError> {
        let mut result = self.endpoint_with_policy(segments, true)?;
        if terminal && self.cross_utterance_tail {
            result
                .finalized
                .extend(self.advance_pause(self.buffer.end_ms(), true));
        }
        Ok(result)
    }

    fn advance_pause(&mut self, now: i64, force: bool) -> Vec<StableCaption> {
        if !self.cross_utterance_tail {
            return Vec::new();
        }
        let mut out = Self::release(self.buffer.tick(now, false, false, force));
        if out.is_empty() {
            return out;
        }
        if let Some(c) = self.carry_confidence {
            attach_confidence(&mut out, &[c]);
        }
        if self.buffer.is_empty() {
            self.reset();
        } else {
            self.carry_text = self.buffer.text().to_owned();
            self.carry_start_ms = self.buffer.start_ms();
            self.carry_end_ms = self.buffer.end_ms();
        }
        out
    }

    // Characters fed to the subtitle buffer are still unpublished. A later
    // paragraph break replaces that buffer, so start at the last published
    // boundary and include its pending prefix in both drafts and endpoints.
    fn paragraph_cursor(&self) -> usize {
        if self.buffer.is_not_empty() {
            self.locked_chars.min(self.fed_chars)
        } else {
            self.fed_chars
        }
    }

    fn observe_worker(
        &mut self,
        segments: &[Segment],
        stable: Option<usize>,
    ) -> Result<IncrementalUpdate, PipelineError> {
        let mut observed = self.policy.observe_with_prefix(segments, stable)?;
        if observed.transcript.is_empty() && self.buffer.is_not_empty() {
            // An empty retry supplies no replacement for words already
            // confirmed by prior decodes. Never promote an unconfirmed draft.
            observed.partial = self.buffer.text().to_owned();
            return Ok(observed);
        }
        let base = self.utterance_offset_ms;
        let mut confidence = confidence_spans(segments, base);
        if self.cross_utterance_tail
            && let Some(carry) = self.carry_confidence
        {
            confidence.insert(0, carry);
        }
        observed.stable_start_ms += base;
        observed.stable_end_ms += base;
        let chars = observed.transcript.chars().collect::<Vec<_>>();
        // Repeated text can release a paragraph before the worker confirms
        // any complete segment. Its empty prefix has no timing information.
        // Use the actual hypothesis span just for paragraph interpolation.
        let paragraph_span = if stable == Some(0) && !self.cross_utterance_tail {
            confidence
                .first()
                .zip(confidence.last())
                .map(|(first, last)| (first.start_ms, last.end_ms))
        } else {
            None
        }
        .unwrap_or((observed.stable_start_ms, observed.stable_end_ms));
        let mut stable = observed.stable_chars.min(chars.len());
        if let Some(at) =
            normalized_word_prefix(&self.previous_transcript, self.locked_chars, &chars)
        {
            if self.fed_chars == self.locked_chars {
                self.fed_chars = at;
            }
            self.locked_chars = at;
            stable = stable.max(at).max(self.fed_chars).min(chars.len());
        }
        let mut released = Vec::new();
        if self.buffer.is_not_empty()
            && self.fed_chars > 0
            && self.previous_transcript.len() >= self.fed_chars
        {
            let same_prefix = chars.len() >= self.fed_chars
                && chars[..self.fed_chars]
                    .iter()
                    .eq(self.previous_transcript[..self.fed_chars].iter());
            let split_word = chars.len() > self.fed_chars
                && chars[self.fed_chars].is_ascii_alphanumeric()
                && self.previous_transcript[self.fed_chars - 1].is_ascii_alphanumeric();
            if !same_prefix || split_word {
                // A stable ASR prefix is still provisional until the semantic
                // buffer publishes it. Rebuild the buffered tail from the last
                // locked character when a backend revises it or continues the
                // last word (Dart realtime_pipeline.dart:485–508).
                self.buffer.clear();
                if self.cross_utterance_tail && !self.carry_text.is_empty() {
                    let _ = self.buffer.ingest(
                        &self.carry_text,
                        self.carry_start_ms,
                        self.carry_end_ms,
                        self.carry_end_ms,
                        false,
                    );
                }
                self.fed_chars = self.locked_chars.min(chars.len());
            }
        }
        // The Dart worker's stableChars is clamped to at least _emittedChars;
        // our common-prefix measure can be shorter after punctuation edits.
        stable = stable.max(self.fed_chars).min(chars.len());
        // The original RealtimePipeline can close a paragraph before a whole
        // sentence has become character-stable: a boundary reported by
        // `SemanticSegmenter.paragraphBreaks` is actionable when it already
        // sits inside the stable prefix, or when the same prefix survived in
        // the previous hypothesis (and is not just a bare numeric label).
        let mut paragraph_start_ms = if self.buffer.is_not_empty() {
            self.buffer.start_ms()
        } else {
            self.last_end_ms.unwrap_or(paragraph_span.0)
        };
        let mut cursor = self.paragraph_cursor();
        while !self.cross_utterance_tail && cursor < chars.len() {
            let tail: String = chars[cursor..].iter().collect();
            let breaks = SemanticSegmenter::paragraph_breaks(&tail);
            let Some(&first_break) = breaks.first() else {
                break;
            };
            let break_chars = tail[..first_break].chars().count();
            let cut = cursor + break_chars;
            if cut > stable && !self.previous_transcript.starts_with(&chars[..cut]) {
                break;
            }
            let source = chars[cursor..cut]
                .iter()
                .collect::<String>()
                .trim()
                .to_owned();
            if source.is_empty() {
                break;
            }
            if cut > stable
                && source
                    .chars()
                    .all(|c| c.is_ascii_digit() || c.is_ascii_whitespace() || ".,!?".contains(c))
            {
                break;
            }
            let delta = paragraph_span.1.saturating_sub(paragraph_start_ms);
            let tail_chars = tail.chars().count().max(1);
            let end_ms = if delta > 0 {
                paragraph_start_ms
                    + (delta as f64 * break_chars as f64 / tail_chars as f64).round() as i64
            } else {
                paragraph_start_ms
            };
            // Dart clears the buffer before emitting a paragraph break: this
            // boundary is stronger than the wait ceilings inside the buffer.
            self.buffer.clear();
            released.push(StableCaption {
                text: source,
                start_ms: paragraph_start_ms,
                end_ms: end_ms.max(paragraph_start_ms),
                no_speech_probability: None,
                avg_log_probability: None,
            });
            cursor = cut;
            self.fed_chars = cut;
            self.locked_chars = cut;
            paragraph_start_ms = end_ms.max(paragraph_start_ms);
            self.last_end_ms = Some(paragraph_start_ms);
        }
        let feed_start = released.len();
        if stable > self.fed_chars {
            let added = chars[self.fed_chars..stable].iter().collect::<String>();
            let trimmed = added.trim();
            if !trimmed.is_empty() {
                let start_ms = self
                    .last_end_ms
                    .unwrap_or(observed.stable_start_ms.min(observed.stable_end_ms));
                let end_ms = observed.stable_end_ms.max(start_ms);
                released.extend(Self::release(
                    self.buffer.ingest(trimmed, start_ms, end_ms, end_ms, false),
                ));
                self.last_end_ms = Some(end_ms);
            }
            self.fed_chars = stable;
        }
        let now_ms = observed
            .stable_end_ms
            .max(self.last_end_ms.unwrap_or(observed.stable_end_ms));
        released.extend(Self::release(self.buffer.tick(now_ms, false, false, false)));
        for caption in &released[feed_start..] {
            let needle = caption.text.chars().collect::<Vec<_>>();
            if needle.is_empty() {
                continue;
            }
            let from = self.locked_chars.min(chars.len());
            if let Some(offset) = find_chars(&chars[from..], &needle) {
                self.locked_chars = from + offset + needle.len();
            }
        }
        if self.buffer.is_empty() && released.len() > feed_start {
            // Normalizing a joined subtitle can prevent exact substring
            // lookup. All fed characters were spent, not the mutable suffix.
            self.locked_chars = self.fed_chars;
        }
        if self.cross_utterance_tail && released.len() > feed_start {
            let tail = self.buffer.text().chars().collect::<Vec<_>>();
            let at = if tail.is_empty() {
                Some(self.fed_chars)
            } else {
                last_index_of_chars(&chars, &tail)
            };
            self.locked_chars = at.unwrap_or(self.fed_chars);
            self.cross_utterance_tail = false;
            self.carry_text.clear();
            self.carry_confidence = None;
        }
        if self.buffer.is_empty() {
            self.cross_utterance_tail = false;
            self.carry_text.clear();
            self.carry_confidence = None;
        }
        attach_confidence(&mut released, &confidence);
        observed.finalized = released;
        // The sentence detector and the subtitle buffer release at different
        // boundaries. Only the latter owns what the user has already seen.
        let tail = chars[self.paragraph_cursor().min(chars.len())..]
            .iter()
            .collect::<String>();
        observed.partial = if self.cross_utterance_tail {
            livetrans_core::merge_subtitle_text(&self.carry_text, &tail)
        } else {
            tail.trim().to_owned()
        };
        self.previous_transcript = chars;
        Ok(observed)
    }

    /// Apply the final snapshot of a natural endpoint without forcing the
    /// semantic buffer to flush. An unfinished fragment stays in the buffer,
    /// becomes `_crossUtteranceTail`, and is carried into the next utterance
    /// (Dart `realtime_pipeline.dart:581–653`). Returns only the captions that
    /// actually became final at this endpoint; the caller must keep this
    /// policy's buffer for the next utterance instead of calling `reset`.
    fn endpoint(&mut self, segments: &[Segment]) -> Result<IncrementalUpdate, PipelineError> {
        self.endpoint_with_policy(segments, false)
    }

    fn endpoint_with_policy(
        &mut self,
        segments: &[Segment],
        meeting: bool,
    ) -> Result<IncrementalUpdate, PipelineError> {
        let base = self.utterance_offset_ms;
        let mut confidence = confidence_spans(segments, base);
        if self.cross_utterance_tail
            && let Some(carry) = self.carry_confidence
        {
            confidence.insert(0, carry);
        }
        let mut observed = self.policy.finish(segments)?;
        observed.stable_start_ms += base;
        observed.stable_end_ms += base;
        let chars = observed.transcript.chars().collect::<Vec<_>>();
        if let Some(at) =
            normalized_word_prefix(&self.previous_transcript, self.locked_chars, &chars)
        {
            if self.fed_chars == self.locked_chars {
                self.fed_chars = at;
            }
            self.locked_chars = at;
        }
        let mut released = Vec::new();
        // A blank endpoint still has to drain the confirmed buffer.
        if !chars.is_empty()
            && self.buffer.is_not_empty()
            && self.fed_chars > 0
            && self.previous_transcript.len() >= self.fed_chars
        {
            let same_prefix = chars.len() >= self.fed_chars
                && chars[..self.fed_chars]
                    .iter()
                    .eq(self.previous_transcript[..self.fed_chars].iter());
            let split_word = chars.len() > self.fed_chars
                && chars[self.fed_chars].is_ascii_alphanumeric()
                && self.previous_transcript[self.fed_chars - 1].is_ascii_alphanumeric();
            if !same_prefix || split_word {
                self.buffer.clear();
                if self.cross_utterance_tail && !self.carry_text.is_empty() {
                    let _ = self.buffer.ingest(
                        &self.carry_text,
                        self.carry_start_ms,
                        self.carry_end_ms,
                        self.carry_end_ms,
                        false,
                    );
                }
                self.fed_chars = self.locked_chars.min(chars.len());
            }
        }
        let mut paragraph_start_ms = if self.buffer.is_not_empty() {
            self.buffer.start_ms()
        } else {
            self.last_end_ms.unwrap_or(observed.stable_start_ms)
        };
        let mut cursor = self.paragraph_cursor();
        // A carried tail suppresses paragraph scanning until the buffer
        // drains (Dart `while (!_crossUtteranceTail && cursor < raw.length)`).
        while !self.cross_utterance_tail && cursor < chars.len() {
            let tail: String = chars[cursor..].iter().collect();
            let breaks = SemanticSegmenter::paragraph_breaks(&tail);
            let Some(first_break) = breaks.into_iter().find(|&at| {
                if !meeting {
                    return true;
                }
                let left = tail[..at].trim_end();
                let right = tail[at..].trim_start();
                if !sentences::allow_break(left, right) {
                    return false;
                }
                // Keep a short dependent clause with its predicate. A real
                // sentence stop and the subtitle word budget still win.
                if left.ends_with(['.', '?', '!'])
                    || ![
                        "because ",
                        "although ",
                        "though ",
                        "unless ",
                        "whereas ",
                        "while ",
                    ]
                    .iter()
                    .any(|prefix| right.starts_with(prefix))
                {
                    return true;
                }
                let sentence_end = SemanticSegmenter::sentence_ends(&tail, "en")
                    .into_iter()
                    .find(|&end| end > at)
                    .unwrap_or(tail.len());
                tail[..sentence_end].split_whitespace().count() as i64
                    > self.buffer.effective_max_words()
            }) else {
                break;
            };
            let break_chars = tail[..first_break].chars().count();
            let cut = cursor + break_chars;
            let source = chars[cursor..cut]
                .iter()
                .collect::<String>()
                .trim()
                .to_owned();
            if source.is_empty() {
                break;
            }
            // At an endpoint there is no stability gate and a numeric label is
            // accepted: the decode result itself is the final snapshot.
            let delta = observed.stable_end_ms.saturating_sub(paragraph_start_ms);
            let tail_chars = tail.chars().count().max(1);
            let end_ms = if delta > 0 {
                paragraph_start_ms
                    + (delta as f64 * break_chars as f64 / tail_chars as f64).round() as i64
            } else {
                paragraph_start_ms
            };
            self.buffer.clear();
            released.push(StableCaption {
                text: source,
                start_ms: paragraph_start_ms,
                end_ms: end_ms.max(paragraph_start_ms),
                no_speech_probability: None,
                avg_log_probability: None,
            });
            cursor = cut;
            self.fed_chars = cut;
            self.locked_chars = cut;
            paragraph_start_ms = end_ms.max(paragraph_start_ms);
            self.last_end_ms = Some(paragraph_start_ms);
        }
        let feed_start = released.len();
        let end_ms = observed.stable_end_ms.max(self.last_end_ms.unwrap_or(0));
        if self.fed_chars < chars.len() {
            let added = chars[self.fed_chars..].iter().collect::<String>();
            let trimmed = added.trim();
            if !trimmed.is_empty() {
                let start_ms = self
                    .last_end_ms
                    .unwrap_or(observed.stable_start_ms.min(observed.stable_end_ms));
                released.extend(Self::release(
                    self.buffer.ingest(trimmed, start_ms, end_ms, end_ms, true),
                ));
                self.last_end_ms = Some(end_ms);
            } else {
                released.extend(Self::release(self.buffer.tick(end_ms, false, true, false)));
            }
            self.fed_chars = chars.len();
        } else if !self.buffer.is_empty() {
            released.extend(Self::release(self.buffer.tick(end_ms, false, true, false)));
        }
        for caption in &released[feed_start..] {
            let needle = caption.text.chars().collect::<Vec<_>>();
            if needle.is_empty() {
                continue;
            }
            let from = self.locked_chars.min(chars.len());
            if let Some(offset) = find_chars(&chars[from..], &needle) {
                self.locked_chars = from + offset + needle.len();
            }
        }
        if self.cross_utterance_tail && released.len() > feed_start {
            let tail = self.buffer.text().chars().collect::<Vec<_>>();
            let at = if tail.is_empty() {
                Some(chars.len())
            } else {
                last_index_of_chars(&chars, &tail)
            };
            self.locked_chars = at.unwrap_or(self.fed_chars);
            self.cross_utterance_tail = false;
            self.carry_text.clear();
            self.carry_confidence = None;
        }
        if self.buffer.is_empty() {
            self.cross_utterance_tail = false;
            self.carry_text.clear();
            self.carry_confidence = None;
        }
        if self.buffer.is_not_empty() {
            self.cross_utterance_tail = true;
            self.carry_text = self.buffer.text().to_owned();
            self.carry_start_ms = self.buffer.start_ms();
            self.carry_end_ms = self.buffer.end_ms();
            self.carry_confidence =
                confidence_for_window(&confidence, self.carry_start_ms, self.carry_end_ms);
        }
        // The Dart driver resets these per-utterance worker counters after an
        // endpoint but deliberately leaves `_subtitleBuffer` and the carry
        // fields alive.
        self.fed_chars = 0;
        self.locked_chars = 0;
        self.previous_transcript.clear();
        self.last_end_ms = None;
        attach_confidence(&mut released, &confidence);
        observed.finalized = released;
        observed.partial.clear();
        Ok(observed)
    }

    fn finish(&mut self, segments: &[Segment]) -> Result<IncrementalUpdate, PipelineError> {
        let mut observed = self.policy.finish(segments)?;
        let base = self.utterance_offset_ms;
        let mut confidence = confidence_spans(segments, base);
        if self.cross_utterance_tail
            && let Some(carry) = self.carry_confidence
        {
            confidence.insert(0, carry);
        }
        observed.stable_start_ms += base;
        observed.stable_end_ms += base;
        let chars = observed.transcript.chars().collect::<Vec<_>>();
        let mut released = Vec::new();
        let mut end_ms = observed.stable_end_ms.max(self.last_end_ms.unwrap_or(0));
        if self.fed_chars > chars.len() {
            // The final snapshot no longer has the previously stable prefix.
            // Keep the buffered text (already shown as partial-backed draft)
            // and flush it rather than dropping speech.
            self.fed_chars = chars.len();
        }
        if self.fed_chars < chars.len() {
            let added = chars[self.fed_chars..].iter().collect::<String>();
            let trimmed = added.trim();
            if !trimmed.is_empty() {
                let start_ms = self
                    .last_end_ms
                    .unwrap_or(observed.stable_start_ms.min(observed.stable_end_ms));
                released.extend(Self::release(
                    self.buffer.ingest(trimmed, start_ms, end_ms, end_ms, true),
                ));
                self.last_end_ms = Some(end_ms);
            }
            self.fed_chars = chars.len();
        } else if !self.buffer.is_empty() {
            // No new text arrived, but an endpoint still closes a short held
            // fragment immediately.
            released.extend(Self::release(self.buffer.tick(end_ms, false, true, false)));
        }
        end_ms = end_ms.max(self.buffer.end_ms());
        released.extend(Self::release(self.buffer.flush(end_ms)));
        self.buffer.clear();
        self.fed_chars = 0;
        self.locked_chars = 0;
        self.last_end_ms = None;
        self.previous_transcript.clear();
        self.utterance_offset_ms = 0;
        self.cross_utterance_tail = false;
        self.carry_text.clear();
        self.carry_start_ms = 0;
        self.carry_end_ms = 0;
        self.carry_confidence = None;
        attach_confidence(&mut released, &confidence);
        observed.finalized = released;
        Ok(observed)
    }

    fn release(emitted: Vec<livetrans_core::BufferedSubtitle>) -> Vec<StableCaption> {
        emitted
            .into_iter()
            .map(|subtitle| StableCaption {
                text: subtitle.text,
                start_ms: subtitle.start_ms,
                end_ms: subtitle.end_ms.max(subtitle.start_ms),
                no_speech_probability: None,
                avg_log_probability: None,
            })
            .collect()
    }
}

/// Word-level rescue for a locked confirmed prefix, analogous to the Dart
/// `_lockedWorkerChars` normalization. It ignores case/punctuation and maps
/// the number words one..nine/zero to digits so "Good morning." followed by
/// "good morning!" (or "three" → "3") keeps the already published prefix.
fn normalized_word_prefix(
    previous: &[char],
    locked_chars: usize,
    current: &[char],
) -> Option<usize> {
    if locked_chars == 0 || previous.is_empty() {
        return None;
    }
    let prefix = &previous[..locked_chars.min(previous.len())];
    let old_words = word_spans(prefix);
    let new_words = word_spans(current);
    if old_words.is_empty() || new_words.len() < old_words.len() {
        return None;
    }
    for (index, &(start, end)) in old_words.iter().enumerate() {
        let (new_start, new_end) = new_words[index];
        if number_word_key(&prefix[start..end]) != number_word_key(&current[new_start..new_end]) {
            return None;
        }
    }
    Some(if old_words.len() < new_words.len() {
        new_words[old_words.len()].0
    } else {
        current.len()
    })
}

/// Matches Dart's `[A-Za-z0-9]+(?:'[A-Za-z]+)?` word tokenization on chars.
fn word_spans(chars: &[char]) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let mut index = 0;
    while index < chars.len() {
        if chars[index].is_ascii_alphanumeric() {
            let start = index;
            index += 1;
            while index < chars.len() && chars[index].is_ascii_alphanumeric() {
                index += 1;
            }
            if index + 1 < chars.len()
                && chars[index] == '\''
                && chars[index + 1].is_ascii_alphabetic()
            {
                index += 2;
                while index < chars.len() && chars[index].is_ascii_alphabetic() {
                    index += 1;
                }
            }
            spans.push((start, index));
        } else {
            index += 1;
        }
    }
    spans
}

fn number_word_key(chars: &[char]) -> String {
    let lower = chars
        .iter()
        .map(|c| c.to_ascii_lowercase())
        .collect::<String>();
    match lower.as_str() {
        "one" => "1".into(),
        "two" => "2".into(),
        "three" => "3".into(),
        "four" => "4".into(),
        "five" => "5".into(),
        "six" => "6".into(),
        "seven" => "7".into(),
        "eight" => "8".into(),
        "nine" => "9".into(),
        "zero" => "0".into(),
        _ => lower,
    }
}

fn find_chars(haystack: &[char], needle: &[char]) -> Option<usize> {
    if needle.is_empty() {
        return Some(0);
    }
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

fn last_index_of_chars(haystack: &[char], needle: &[char]) -> Option<usize> {
    if needle.is_empty() {
        return Some(haystack.len());
    }
    haystack
        .windows(needle.len())
        .rposition(|window| window == needle)
}

// A CT2 partial is a full re-encode. Avoid spending one on trailing silence
// or on a short phrase already close to its endpoint. Only new voiced audio
// earns another partial, independent of how long the previous decode blocked.
fn ct2_partial_due(speech_ms: u64, silence_ms: u64, last_partial_ms: u64) -> bool {
    silence_ms == 0 && speech_ms >= 2400 && speech_ms.saturating_sub(last_partial_ms) >= 1500
}

// Restore a missing space after two independent earlier turns or the same
// four-word sequence with an explicit split. Remember the raw hypothesis,
// never a correction, to avoid self-reinforcing changes to proper names.
#[derive(Default)]
struct RecentSpacing(std::collections::VecDeque<Vec<String>>);

impl RecentSpacing {
    fn observe(&mut self, text: &mut String) {
        fn title(w: &str) -> bool {
            w.len() >= 3
                && w.as_bytes()[0].is_ascii_uppercase()
                && w.as_bytes()[1..].iter().all(u8::is_ascii_lowercase)
        }
        let raw: Vec<_> = text
            .split_whitespace()
            .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric()).to_owned())
            .collect();
        let mut insertions = Vec::new();
        for (offset, _) in text.match_indices(|c: char| c.is_ascii_uppercase()) {
            let left = text[..offset]
                .rsplit(|c: char| !c.is_alphanumeric())
                .next()
                .unwrap_or_default();
            let right = text[offset..]
                .split(|c: char| !c.is_alphanumeric())
                .next()
                .unwrap_or_default();
            if title(left) && title(right) && {
                let mut context = text[..offset - left.len()].split_whitespace().rev();
                let preceding = (context.next(), context.next());
                let mut votes = 0;
                self.0.iter().any(|turn| {
                    if let (Some(b), Some(a)) = preceding
                        && turn.windows(4).any(|w| {
                            w[0].eq_ignore_ascii_case(a)
                                && w[1].eq_ignore_ascii_case(b)
                                && w[2] == left
                                && w[3] == right
                        })
                    {
                        return true;
                    }
                    votes += usize::from(turn.windows(2).any(|w| w[0] == left && w[1] == right));
                    votes >= 2
                })
            } {
                insertions.push(offset);
            }
        }
        for offset in insertions.into_iter().rev() {
            text.insert(offset, ' ');
        }
        if self.0.len() == 12 {
            self.0.pop_front();
        }
        self.0.push_back(raw);
    }
}

// Learn pressure across utterances. Normalize by the actual encoder span
// (including synthetic padding) so a short interjection alone cannot put
// an otherwise fast CPU into permanent backoff. Never gate an endpoint.
#[derive(Default)]
struct PreviewBudget {
    pressured: bool,
    draft_ms: u64,
    cooling_down: bool,
}

impl PreviewBudget {
    fn record(&mut self, pass: super::GatedPass, audio_ms: u64, cost_ms: u64) {
        let pad = match pass {
            super::GatedPass::MeetingDraft => 1500,
            super::GatedPass::MeetingEndpoint => 4000,
            _ => return,
        };
        // A draft and its endpoint both encode the whole window. If their
        // combined cost consumed the audio plus the typical closing pause,
        // give one following short turn to the final decoder. A slow
        // draft alone must never permanently disable previews.
        if pass == super::GatedPass::MeetingDraft {
            self.draft_ms = self.draft_ms.saturating_add(cost_ms);
        } else {
            self.cooling_down = self.draft_ms > 0
                && self.draft_ms.saturating_add(cost_ms) > audio_ms.saturating_add(400);
            self.draft_ms = 0;
        }
        let span = audio_ms.saturating_add(pad);
        // Hysteresis avoids oscillation at the real-time limit.
        let cost = cost_ms.saturating_mul(100);
        // Synthetic padding is not incoming speech. A short turn can
        // consume the entire time budget despite a low padded ratio.
        let close_to_realtime = pass == super::GatedPass::MeetingEndpoint
            && cost >= audio_ms.max(2500).saturating_mul(80);
        if close_to_realtime || cost >= span.saturating_mul(50) {
            self.pressured = true;
        } else if cost <= span.saturating_mul(42) {
            self.pressured = false;
        }
    }

    fn allows(&self, new_speech_ms: u64) -> bool {
        (!self.pressured && !self.cooling_down) || new_speech_ms >= 6500
    }
}

// A Vulkan preview re-encodes the accumulated utterance. Keep the first
// preview on the configured clock, then require new speech. Endpoints are
// processed before this check, even when a pause arrives during decoding.
fn vulkan_preview_due(speech_ms: u64, silence_ms: u64, last: u64) -> bool {
    silence_ms < 96 && (last == 0 || speech_ms.saturating_sub(last) >= 1280)
}

// Show the first meeting preview earlier, but avoid re-encoding the full
// window on every short interjection or once speech has already stopped.
fn turbo_partial_due(speech_ms: u64, silence_ms: u64, last: u64) -> bool {
    // The first preview only needs a short window. Later previews re-encode
    // the entire turn and can block a pending endpoint for over a second.
    let required = if last == 0 { 1152 } else { 4200 };
    silence_ms == 0 && speech_ms.saturating_sub(last) >= required
}

fn meeting_partial_due(
    speech_ms: u64,
    silence_ms: u64,
    last_partial_ms: u64,
    adaptive: bool,
) -> bool {
    // The leading 300 ms of pre-roll is often silence. Count only voiced
    // frames. Adaptive sessions additionally respect the learned CPU interval.
    let (first, step) = if adaptive { (800, 1200) } else { (960, 3000) };
    let required = if last_partial_ms == 0 { first } else { step };
    silence_ms == 0 && speech_ms.saturating_sub(last_partial_ms) >= required
}

/// Look for a sustained low-energy interval, not a zero crossing inside
/// a voiced syllable. Search only the last 1.6 s and keep at least 480 ms
/// for the next decode. GPU windows replay that context for comparison.
fn continuation_cut(audio: &[f32], published_ms: u64) -> usize {
    const BLOCK: usize = 4 * 16;
    const WIDTH: usize = 96 / 4;
    let floor = published_ms.saturating_mul(16).min(audio.len() as u64) as usize;
    let begin = audio
        .len()
        .saturating_sub(1600 * 16)
        .max(floor)
        .max(audio.len() / 2)
        .next_multiple_of(BLOCK);
    let end = audio.len().saturating_sub(480 * 16);
    if begin > end || begin < WIDTH / 2 * BLOCK {
        return audio.len();
    }
    let mut sum = 0.0;
    let mut ring = [0.0; WIDTH];
    let mut best = f64::INFINITY;
    let mut cut = audio.len();
    let from = begin - WIDTH / 2 * BLOCK;
    for (index, block) in audio[from..end + WIDTH / 2 * BLOCK]
        .as_chunks::<BLOCK>()
        .0
        .iter()
        .enumerate()
    {
        let power = block.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>();
        let slot = &mut ring[index % WIDTH];
        sum += power - *slot;
        *slot = power;
        if index + 1 >= WIDTH && sum <= best {
            best = sum;
            cut = from + (index + 1 - WIDTH / 2) * BLOCK;
        }
    }
    cut
}

fn rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let power = samples
        .iter()
        .map(|sample| f64::from(*sample) * f64::from(*sample))
        .sum::<f64>()
        / samples.len() as f64;
    power.sqrt() as f32
}

fn released_duration_ms(samples: usize) -> u64 {
    released_duration_ms_u64(samples as u64)
}

fn released_duration_ms_u64(samples: u64) -> u64 {
    (samples as f64 * 1000.0 / f64::from(SAMPLE_RATE_HZ)).round() as u64
}

/// Anchor the start of a contiguous neural stream so the end of its first
/// submitted chunk lands at `at_ms`.
fn neural_timeline_origin_ms(at_ms: u64, first_chunk_samples: usize) -> u64 {
    at_ms.saturating_sub(released_duration_ms(first_chunk_samples))
}

/// End timestamp of the Silero window ending at the given absolute sample
/// position in the stream. It advances with captured audio rather than with
/// queueing or decoder latency.
fn neural_window_end_ms(timeline_origin_ms: u64, absolute_end_sample: u64) -> u64 {
    timeline_origin_ms.saturating_add(released_duration_ms_u64(absolute_end_sample))
}

/// Slice a VAD release down to the part that belongs to the utterance.
/// `trim_tail_samples` is meaningful only on the end transition; on ordinary
/// speaking windows the gate's padding is intentional audio and must be kept.
fn trimmed_vad_audio(vad: &VadUpdate) -> &[f32] {
    let trim = if vad.speech_ended {
        vad.trim_tail_samples.min(vad.audio.len())
    } else {
        0
    };
    &vad.audio[..vad.audio.len() - trim]
}

pub(crate) fn validate_streaming_config(config: &StreamingConfig) -> Result<(), PipelineError> {
    if config.decode_interval_ms == 0
        || config.min_decode_audio_ms == 0
        || config.endpoint_silence_ms == 0
        || config.max_utterance_ms == 0
    {
        return Err(PipelineError::InvalidConfiguration(
            "streaming timing bounds must be greater than zero".into(),
        ));
    }
    if config.min_decode_audio_ms > config.max_utterance_ms {
        return Err(PipelineError::InvalidConfiguration(
            "minimum decode audio cannot exceed max utterance length".into(),
        ));
    }
    if !config.energy_threshold.is_finite() || config.energy_threshold < 0.0 {
        return Err(PipelineError::InvalidConfiguration(
            "energy threshold must be finite and non-negative".into(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spacing_requires_two_recent_uncorrected_mentions() {
        let mut history = RecentSpacing::default();
        let mut name = String::from("Meet NorthPoint, please.");
        history.observe(&mut "At North Point.".to_string());
        history.observe(&mut name);
        assert_eq!(name, "Meet NorthPoint, please.");
        history.observe(&mut "From North Point today.".to_string());
        history.observe(&mut name);
        assert_eq!(name, "Meet North Point, please.");
        for _ in 0..12 {
            history.observe(&mut "NorthPoint".to_string());
        }
        let mut next = String::from("Call NorthPoint later.");
        history.observe(&mut next);
        assert_eq!(next, "Call NorthPoint later.");
    }

    #[test]
    fn large_preview_pressure_recovers_and_long_turns_still_progress() {
        use super::super::GatedPass::*;
        let mut budget = PreviewBudget::default();
        assert!(budget.allows(1400));
        budget.record(MeetingDraft, 1600, 1550);
        assert!(!budget.allows(5000));
        assert!(budget.allows(6500));
        budget.record(MeetingEndpoint, 4000, 3700);
        assert!(!budget.allows(1400));
        budget.record(MeetingEndpoint, 4000, 3100);
        assert!(budget.allows(1400));
        budget.record(MeetingEndpoint, 4000, 4600);
        assert!(!budget.allows(1400));
    }

    #[test]
    fn adaptive_drafts_obey_each_profile_and_ignore_arrival_time() {
        for (cpu, turbo, first, step, ahead) in [
            (true, false, 8000, 16000, 0.45),
            (true, true, 8000, 16000, 0.45),
            (false, true, 8000, 12800, 0.45),
            (false, false, 4800, 9600, 0.35),
        ] {
            let mut cadence = Cadence::new(cpu, turbo);
            assert_eq!(cadence.lookahead, ahead);
            let mut pcm = Vec::new();
            cadence.consume(&mut pcm, &vec![1.; first - 1], 0);
            assert!(!cadence.due(pcm.len(), false));
            cadence.consume(&mut pcm, &[1.], 0);
            assert!(!cadence.due(pcm.len(), true));
            assert!(cadence.due(pcm.len(), false));
            cadence.record(1);
            assert_eq!(cadence.step, step);
            cadence.consume(&mut pcm, &vec![1.; step - 1], 0);
            assert!(!cadence.due(pcm.len(), false));
            cadence.consume(&mut pcm, &[1.], 0);
            assert!(cadence.due(pcm.len(), false));
        }
    }

    #[test]
    fn slow_decode_backoff_survives_reset_then_decays_to_baseline() {
        let mut cadence = Cadence::new(true, false);
        cadence.record(10_000);
        assert_eq!(cadence.step, 20_800);
        cadence.reset();
        assert_eq!(cadence.step, 20_800);
        assert!(!cadence.due(8000, false));
        cadence.record(200);
        assert_eq!(cadence.step, 19_360);
        for _ in 0..100 {
            cadence.record(10);
        }
        assert_eq!(cadence.step, 16_000);
    }

    #[test]
    fn adaptive_endpoint_trims_prior_windows_and_clamps_to_empty() {
        let mut cadence = Cadence::new(true, false);
        let mut pcm = vec![1.; 8000];
        cadence.consume(&mut pcm, &[0.; 512], 4800);
        assert_eq!(pcm, vec![1.; 3712]);
        cadence.consume(&mut pcm, &[0.; 512], 4800);
        assert!(pcm.is_empty());
        assert!(!cadence.due(0, false));
    }

    #[test]
    fn worker_prefix_overrides_character_agreement_without_splitting_unicode() {
        let mut commit = SemanticCommitPolicy::new();
        let segments = [
            Segment {
                text: "Welcome 🌍.".into(),
                start_ms: 0.,
                end_ms: 600.,
                no_speech_probability: None,
                avg_log_probability: None,
            },
            Segment {
                text: "More words".into(),
                start_ms: 620.,
                end_ms: 1100.,
                no_speech_probability: None,
                avg_log_probability: None,
            },
        ];
        let draft = commit.observe_worker(&segments, Some(0)).unwrap();
        assert_eq!(draft.stable_chars, 0);
        assert_eq!(draft.partial, "Welcome 🌍. More words");
        // A repeated paragraph can publish before the worker locks a
        // whole segment. The preview must not show that paragraph twice.
        let repeated = commit.observe_worker(&segments, Some(0)).unwrap();
        assert_eq!(repeated.stable_chars, 0);
        assert_eq!(repeated.finalized[0].text, "Welcome 🌍.");
        assert_eq!(repeated.partial, "More words");
        let stable = commit.observe_worker(&segments, Some(10)).unwrap();
        assert_eq!(stable.stable_end_ms, 600);
        assert_eq!(stable.partial, "More words");
    }

    #[test]
    fn ct2_partials_require_new_speech_and_skip_endpoint_silence() {
        assert!(!ct2_partial_due(2300, 0, 0));
        assert!(ct2_partial_due(2400, 0, 0));
        assert!(!ct2_partial_due(2400, 0, 2400));
        assert!(!ct2_partial_due(3800, 0, 2400));
        assert!(!ct2_partial_due(3900, 32, 2400));
        assert!(ct2_partial_due(3900, 0, 2400));
    }

    #[test]
    fn defaults_are_bounded_and_reasonably_responsive() {
        let config = StreamingConfig::default();
        validate_streaming_config(&config).unwrap();
        assert_eq!(config.decode_interval_ms, 750);
        assert_eq!(config.min_decode_audio_ms, 800);
        assert_eq!(config.endpoint_silence_ms, 800);
        assert_eq!(config.max_utterance_ms, DEFAULT_MAX_UTTERANCE_MS);
        assert!(config.max_utterance_ms > config.min_decode_audio_ms);
    }

    #[test]
    fn bad_streaming_bounds_are_rejected() {
        let zero = StreamingConfig {
            decode_interval_ms: 0,
            ..StreamingConfig::default()
        };
        assert!(matches!(
            validate_streaming_config(&zero),
            Err(PipelineError::InvalidConfiguration(_))
        ));
        let mut inverted = StreamingConfig::default();
        inverted.min_decode_audio_ms = inverted.max_utterance_ms + 1;
        assert!(validate_streaming_config(&inverted).is_err());
        let nan = StreamingConfig {
            energy_threshold: f32::NAN,
            ..StreamingConfig::default()
        };
        assert!(validate_streaming_config(&nan).is_err());
    }

    #[test]
    fn energy_gate_distinguishes_silence_from_voice_level_signal() {
        let silence = vec![0.0_f32; 1600];
        let voiced = (0..1600)
            .map(|index| (index as f32 * 0.11).sin() * 0.2)
            .collect::<Vec<_>>();
        assert_eq!(rms(&silence), 0.0);
        assert!(rms(&voiced) > DEFAULT_ENERGY_THRESHOLD);
    }

    fn release(audio: &[f32], active: bool, ended: bool, trim: usize) -> VadUpdate {
        VadUpdate {
            audio: audio.to_vec(),
            speech_active: active,
            speech_started: false,
            speech_ended: ended,
            speech_detected: true,
            probability: 0.9,
            speech_ms: 320,
            silence_ms: 0,
            trim_tail_samples: trim,
        }
    }

    #[test]
    fn released_audio_is_trimmed_only_on_the_end_transition() {
        let audio = vec![0.1, 0.2, 0.3, 0.4, 0.5];
        let speaking = release(&audio, true, false, 2);
        assert_eq!(trimmed_vad_audio(&speaking), audio.as_slice());

        let ended = release(&audio, false, true, 2);
        assert_eq!(trimmed_vad_audio(&ended), &audio[..3]);

        // Corrupt or rounding-oversized metadata cannot panic or remove audio
        // beyond the slice returned with this transition.
        let oversized_trim = release(&audio, false, true, usize::MAX);
        assert!(trimmed_vad_audio(&oversized_trim).is_empty());
    }

    #[test]
    fn onset_timestamp_uses_released_audio_duration_for_both_whole_and_partial_windows() {
        assert_eq!(released_duration_ms(0), 0);
        assert_eq!(released_duration_ms(512), 32);
        assert_eq!(released_duration_ms(16_000), 1_000);
        assert_eq!(released_duration_ms(7_200), 450);
        // A sub-window remainder is rounded to the closest millisecond rather
        // than truncating the onset to an earlier 32 ms boundary.
        assert_eq!(released_duration_ms(1), 0);
        assert_eq!(released_duration_ms(8), 1);
    }

    #[test]
    fn coalesced_neural_frames_map_each_window_to_its_audio_end_time() {
        // Three full 32 ms windows and one partial window arriving together at
        // 100 ms: timestamps progress within the frame rather than all sharing
        // the arrival time of its final sample.
        let origin = neural_timeline_origin_ms(100, 1600);
        assert_eq!(origin, 0);
        assert_eq!(neural_window_end_ms(origin, 512), 32);
        assert_eq!(neural_window_end_ms(origin, 1024), 64);
        assert_eq!(neural_window_end_ms(origin, 1536), 96);
        assert_eq!(neural_window_end_ms(origin, 1600), 100);

        // A catch-up frame can cover several seconds after a blocking decode.
        let late_origin = neural_timeline_origin_ms(10_000, 16_000);
        assert_eq!(late_origin, 9_000);
        assert_eq!(neural_window_end_ms(late_origin, 512), 9_032);
        assert_eq!(neural_window_end_ms(late_origin, 16_000), 10_000);
        // Subsequent late chunks keep advancing from captured samples instead
        // of from their much later processing timestamp.
        assert_eq!(neural_window_end_ms(late_origin, 32_000), 11_000);
        assert_eq!(neural_window_end_ms(late_origin, 48_000), 12_000);
        // A short wall-clock origin saturates rather than wrapping.
        let origin = neural_timeline_origin_ms(100, 16_000);
        assert_eq!(origin, 0);
        assert_eq!(neural_window_end_ms(origin, 512), 32);
    }

    fn long_segment(text: &str, end_ms: f64) -> [Segment; 1] {
        [Segment {
            text: text.into(),
            start_ms: 0.,
            end_ms,
            no_speech_probability: Some(0.03),
            avg_log_probability: Some(-0.15),
        }]
    }

    #[test]
    fn rollover_finds_a_pause_without_spending_or_repeating_pcm() {
        let mut audio = vec![0.15; 12_000 * 16];
        audio[10_780 * 16..10_920 * 16].fill(0.002);
        // A brief stop inside a word must not beat a sustained quiet interval.
        audio[11_320 * 16..11_330 * 16].fill(0.);
        let cut = continuation_cut(&audio, 0);
        assert!((10_820 * 16..=10_880 * 16).contains(&cut));
        assert_eq!(cut % 16, 0);
        let mut first = audio.clone();
        let tail = first.split_off(cut);
        assert_eq!([first, tail].concat(), audio);
        assert!(continuation_cut(&audio, 11_100) >= 11_100 * 16);
        assert_eq!(continuation_cut(&audio, 12_000), audio.len());
        assert_eq!(continuation_cut(&audio[..800], 0), 800);
    }

    #[test]
    fn rollover_clock_does_not_drift_across_a_long_meeting() {
        let mut audio = vec![0.2; 12_000 * 16];
        let mut start_ms = 0;
        for n in 0..600 {
            let valley = (10_700 + n % 600) * 16;
            audio[valley..valley + 1600].fill(0.001);
            let cut = continuation_cut(&audio, 0);
            assert!((valley..valley + 1600).contains(&cut));
            let next = start_ms + released_duration_ms(cut);
            assert_eq!(
                next + released_duration_ms(audio.len() - cut),
                start_ms + 12_000
            );
            start_ms = next;
            audio[valley..valley + 1600].fill(0.2);
        }
    }

    #[test]
    fn long_turn_retains_buffered_words_at_late_paragraph_break() {
        for endpoint in [false, true] {
            let mut commit = SemanticCommitPolicy::new();
            let prefix = "The revised budget for our regional development project";
            let sentence =
                format!("{prefix} includes the travel costs for the entire engineering team.");
            let next = "We also need the signed agreement.";
            let first = long_segment(prefix, 2800.);
            for _ in 0..2 {
                assert!(commit.observe(&first).unwrap().finalized.is_empty());
            }
            assert_eq!(commit.buffer.text(), prefix);
            let full = long_segment(&format!("{sentence} {next}"), 9500.);
            let mut rows = Vec::new();
            if !endpoint {
                for _ in 0..2 {
                    rows.extend(commit.observe(&full).unwrap().finalized);
                }
            }
            rows.extend(commit.endpoint(&full).unwrap().finalized);
            rows.extend(commit.advance_pause(15000, true));
            assert_eq!(
                rows.iter()
                    .map(|c| c.text.as_str())
                    .collect::<Vec<_>>()
                    .join(" "),
                format!("{sentence} {next}"),
                "endpoint={endpoint}"
            );
            assert!(
                rows.windows(2)
                    .all(|pair| pair[0].end_ms <= pair[1].start_ms)
            );
        }
    }

    #[test]
    fn long_turn_preview_only_contains_unpublished_words() {
        let mut commit = SemanticCommitPolicy::new();
        let text = "When I arrived at the station, I saw my friend";
        let segments = long_segment(text, 3100.);
        commit.observe(&segments).unwrap();
        let second = commit.observe(&segments).unwrap();
        assert_eq!(second.finalized[0].text, "When I arrived at the station,");
        assert_eq!(second.partial, "I saw my friend");
    }

    #[test]
    fn long_turn_empty_decode_cannot_erase_a_stable_unpublished_prefix() {
        let mut commit = SemanticCommitPolicy::new();
        let prefix = "The revised budget for our regional development project";
        let draft = long_segment(prefix, 2800.);
        for _ in 0..2 {
            commit.observe(&draft).unwrap();
        }
        assert_eq!(commit.buffer.text(), prefix);
        assert_eq!(commit.observe(&[]).unwrap().partial, prefix);
        let mut rows = commit.endpoint(&[]).unwrap().finalized;
        rows.extend(commit.advance_pause(14000, false));
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].text, prefix);
        assert_eq!((rows[0].start_ms, rows[0].end_ms), (0, 2800));
        assert!(commit.finish(&[]).unwrap().finalized.is_empty());
    }

    #[test]
    fn long_turn_preview_keeps_held_words_across_windows() {
        let mut commit = SemanticCommitPolicy::new();
        let prefix = "I think we should";
        let first = long_segment(prefix, 2800.);
        assert!(commit.endpoint(&first).unwrap().finalized.is_empty());
        assert!(commit.cross_utterance_tail);
        commit.utterance_offset_ms = 3200;
        let next = long_segment("include the transport costs.", 1600.);
        let draft = commit.observe(&next).unwrap();
        assert_eq!(
            draft.partial,
            format!("{prefix} include the transport costs.")
        );
        let final_rows = commit.endpoint(&next).unwrap().finalized;
        assert_eq!(final_rows.len(), 1);
        assert_eq!(final_rows[0].text, draft.partial);
    }

    #[test]
    fn semantic_commit_holds_an_unpunctuated_fragment_until_it_can_form_a_sentence() {
        let mut commit = SemanticCommitPolicy::new();
        let first_segments = [Segment {
            text: "Hello there".into(),
            start_ms: 100.0,
            end_ms: 900.0,
            no_speech_probability: None,
            avg_log_probability: None,
        }];
        // The first hypothesis has no confirmed prefix yet; the second one
        // shares "Hello there" and hands it to the semantic buffer. With no
        // terminator it stays there instead of becoming a translated caption.
        let first = commit.observe(&first_segments).unwrap();
        assert!(first.finalized.is_empty());
        let second = commit.observe(&first_segments).unwrap();
        assert!(second.finalized.is_empty());
        assert!(commit.buffer.text().contains("Hello there"));
        assert_eq!(commit.buffer.start_ms(), 100);

        let continued = [Segment {
            text: "Hello there How are you doing today?".into(),
            start_ms: 100.0,
            end_ms: 2100.0,
            no_speech_probability: None,
            avg_log_probability: None,
        }];
        // A changed tail only confirms the old 11 characters again.
        let third = commit.observe(&continued).unwrap();
        assert!(third.finalized.is_empty());
        // A second identical extended hypothesis confirms the new tail; the
        // buffer now sees a grammatical sentence and releases the whole text.
        let fourth = commit.observe(&continued).unwrap();
        assert_eq!(fourth.finalized.len(), 1);
        let emitted = &fourth.finalized[0];
        assert!(emitted.text.contains("Hello there"));
        assert!(emitted.text.contains("How are you doing today?"));
        assert_eq!(emitted.start_ms, 100);
        assert!(emitted.end_ms >= 2100);
        assert!(commit.buffer.is_empty());
    }

    #[test]
    fn semantic_commit_releases_buffered_text_at_an_endpoint_and_reset_clears_it() {
        let mut commit = SemanticCommitPolicy::new();
        let held = [Segment {
            text: "a short fragment".into(),
            start_ms: 50.0,
            end_ms: 450.0,
            no_speech_probability: None,
            avg_log_probability: None,
        }];
        let _ = commit.observe(&held).unwrap();
        let second = commit.observe(&held).unwrap();
        assert!(second.finalized.is_empty());
        assert!(commit.buffer.is_not_empty());

        // No new stable text at the endpoint still closes the held fragment.
        let ended = commit.finish(&held).unwrap();
        assert_eq!(ended.finalized.len(), 1);
        assert!(ended.finalized[0].text.contains("a short fragment"));
        assert_eq!(ended.finalized[0].start_ms, 50);
        assert!(commit.buffer.is_empty());

        let leftover = [Segment {
            text: "leftover".into(),
            start_ms: 1000.0,
            end_ms: 1200.0,
            no_speech_probability: None,
            avg_log_probability: None,
        }];
        let _ = commit.observe(&leftover).unwrap();
        let _ = commit.observe(&leftover).unwrap();
        assert!(!commit.buffer.is_empty());
        commit.reset();
        assert!(commit.buffer.is_empty());
        assert_eq!(commit.fed_chars, 0);
    }

    #[test]
    fn semantic_preview_window_uses_utterance_then_previous_final_and_clears() {
        let mut commit = SemanticCommitPolicy::new();
        commit.utterance_offset_ms = 1_000;
        let sentence = [Segment {
            text: "Hello there.".into(),
            start_ms: 100.0,
            end_ms: 900.0,
            no_speech_probability: None,
            avg_log_probability: None,
        }];

        // Before the semantic buffer has received the text, the preview starts
        // at the current utterance clock (not wall time).
        let first = commit.observe(&sentence).unwrap();
        assert!(!first.partial.is_empty());
        assert_eq!(commit.partial_window_ms(&first, 1_300), (1_000, 1_300));
        let empty = IncrementalUpdate::default();
        assert_eq!(commit.partial_window_ms(&empty, 1_300), (0, 0));

        // The confirmed sentence releases; the draft disappears and its end
        // becomes the start anchor for the next unfinished sentence.
        let second = commit.observe(&sentence).unwrap();
        assert!(second.partial.is_empty());
        assert_eq!(second.finalized.len(), 1);
        assert_eq!(commit.partial_window_ms(&second, 1_900), (0, 0));
        assert_eq!(commit.last_end_ms, Some(1_900));

        let continuation = [Segment {
            text: "Hello there. Welcome to".into(),
            start_ms: 100.0,
            end_ms: 1_500.0,
            no_speech_probability: None,
            avg_log_probability: None,
        }];
        let third = commit.observe(&continuation).unwrap();
        assert_eq!(third.partial, "Welcome to");
        assert_eq!(commit.partial_window_ms(&third, 2_500), (1_900, 2_500));

        // A zero partial cannot leak the old window into the final update.
        let mut finished = commit.finish(&continuation).unwrap();
        finished.partial.clear();
        assert_eq!(commit.partial_window_ms(&finished, 2_500), (0, 0));
    }

    #[test]
    fn semantic_commit_observes_two_consecutive_confirmed_hypotheses() {
        let mut commit = SemanticCommitPolicy::new();
        let segments = [Segment {
            text: "Hello there.".into(),
            start_ms: 0.0,
            end_ms: 900.0,
            no_speech_probability: None,
            avg_log_probability: None,
        }];
        let first = commit.observe(&segments).unwrap();
        assert!(first.finalized.is_empty());
        assert_eq!(first.stable_chars, 0);
        let second = commit.observe(&segments).unwrap();
        assert_eq!(second.stable_chars, "Hello there.".chars().count());
        assert_eq!(second.finalized.len(), 1);
        assert_eq!(second.finalized[0].text, "Hello there.");
        assert!(commit.buffer.is_empty());
        let finished = commit.finish(&segments).unwrap();
        assert!(finished.finalized.is_empty());
        assert_eq!(commit.fed_chars, 0);
        assert!(commit.last_end_ms.is_none());
    }

    #[test]
    fn semantic_commit_preserves_segment_confidence_on_released_captions() {
        let mut commit = SemanticCommitPolicy::new();
        let segments = [Segment {
            text: "Hello there.".into(),
            start_ms: 100.0,
            end_ms: 900.0,
            no_speech_probability: Some(0.125),
            avg_log_probability: Some(-0.75),
        }];
        let first = commit.observe(&segments).unwrap();
        assert!(first.finalized.is_empty());
        let second = commit.observe(&segments).unwrap();
        assert_eq!(second.finalized.len(), 1);
        assert_eq!(second.finalized[0].no_speech_probability, Some(0.125));
        assert_eq!(second.finalized[0].avg_log_probability, Some(-0.75));
    }

    #[test]
    fn semantic_commit_confidence_uses_first_no_speech_and_last_average_on_finish() {
        let mut commit = SemanticCommitPolicy::new();
        let segments = [
            Segment {
                text: "We should start now".into(),
                start_ms: 100.0,
                end_ms: 900.0,
                no_speech_probability: Some(0.11),
                avg_log_probability: Some(-0.9),
            },
            Segment {
                text: "and keep going".into(),
                start_ms: 900.0,
                end_ms: 1_800.0,
                no_speech_probability: Some(0.22),
                avg_log_probability: Some(-0.6),
            },
        ];
        let finished = commit.finish(&segments).unwrap();
        assert_eq!(finished.finalized.len(), 1);
        assert_eq!(finished.finalized[0].no_speech_probability, Some(0.11));
        assert_eq!(finished.finalized[0].avg_log_probability, Some(-0.6));
    }

    #[test]
    fn semantic_commit_confidence_survives_carried_endpoint_tail() {
        let mut commit = SemanticCommitPolicy::new();
        let first = [Segment {
            text: "I think we should".into(),
            start_ms: 300.0,
            end_ms: 900.0,
            no_speech_probability: Some(0.1),
            avg_log_probability: Some(-0.4),
        }];
        commit.utterance_offset_ms = 10_000;
        let _ = commit.observe(&first).unwrap();
        let _ = commit.observe(&first).unwrap();
        let ended = commit.endpoint(&first).unwrap();
        assert!(ended.finalized.is_empty());
        assert!(commit.cross_utterance_tail);

        let next = [Segment {
            text: "go there now.".into(),
            start_ms: 100.0,
            end_ms: 1_500.0,
            no_speech_probability: Some(0.2),
            avg_log_probability: Some(-0.8),
        }];
        commit.utterance_offset_ms = 11_000;
        let _ = commit.observe(&next).unwrap();
        let second_next = commit.observe(&next).unwrap();
        assert_eq!(second_next.finalized.len(), 1);
        assert_eq!(second_next.finalized[0].no_speech_probability, Some(0.1));
        assert_eq!(second_next.finalized[0].avg_log_probability, Some(-0.8));
    }

    #[test]
    fn meeting_drafts_preserve_held_clause_and_merge_only_exact_overlap() {
        let mut commit = SemanticCommitPolicy::new();
        let mut segment = Segment {
            text: "I think we should".into(),
            start_ms: 0.,
            end_ms: 900.,
            no_speech_probability: None,
            avg_log_probability: None,
        };
        let pending = commit.endpoint(std::slice::from_ref(&segment)).unwrap();
        assert!(pending.finalized.is_empty());
        segment.text = "we should approve the budget.".into();
        commit.utterance_offset_ms = 1500;
        let preview = commit
            .meeting_preview(std::slice::from_ref(&segment))
            .unwrap();
        assert_eq!(preview.partial, "I think we should approve the budget.");
        assert_eq!(commit.buffer.text(), "I think we should");
        let finished = commit.endpoint(&[segment]).unwrap();
        assert_eq!(finished.finalized.len(), 1);
        assert_eq!(
            finished.finalized[0].text,
            "I think we should approve the budget."
        );
    }

    #[test]
    fn meeting_keeps_short_attached_reason_with_predicate() {
        let mut commit = SemanticCommitPolicy::new();
        let segment = Segment {
            text: "We will meet tomorrow because of the delay. Is that clear?".into(),
            start_ms: 0.,
            end_ms: 3600.,
            no_speech_probability: None,
            avg_log_probability: None,
        };
        let result = commit.meeting_endpoint(&[segment], true).unwrap();
        assert_eq!(
            result
                .finalized
                .iter()
                .map(|c| c.text.as_str())
                .collect::<Vec<_>>(),
            [
                "We will meet tomorrow because of the delay.",
                "Is that clear?"
            ]
        );
    }

    #[test]
    fn meeting_spacing_uses_matching_phrase_but_not_unrelated_brand() {
        let mut history = RecentSpacing::default();
        history.observe(&mut "The cost of North Point fell.".into());
        let mut other = String::from("Buy NorthPoint.");
        history.observe(&mut other);
        assert_eq!(other, "Buy NorthPoint.");
        let mut same = String::from("The cost of NorthPoint rose.");
        history.observe(&mut same);
        assert_eq!(same, "The cost of North Point rose.");
    }

    #[test]
    fn meeting_combined_draft_and_final_cost_recovers_after_one_turn() {
        use super::super::GatedPass::*;
        let mut b = PreviewBudget::default();
        b.record(MeetingDraft, 2700, 2000);
        b.record(MeetingEndpoint, 3800, 2900);
        assert!(!b.allows(2000));
        assert!(b.allows(6500));
        b.record(MeetingEndpoint, 3800, 2900);
        assert!(b.allows(2000));
    }

    #[test]
    fn meeting_avoids_reencoding_short_turns_at_real_time_limit() {
        let mut b = PreviewBudget::default();
        b.record(super::super::GatedPass::MeetingEndpoint, 3600, 3250);
        assert!(!b.allows(1600));
        assert!(b.allows(6500));
    }

    #[test]
    fn accelerated_two_hour_meeting_revisions_keep_ids_and_intervals_separate() {
        let mut commit = SemanticCommitPolicy::new();
        let mut last_end = 0;
        let mut total = 0;
        for i in 0..1800 {
            let base = 4000 * i;
            commit.utterance_offset_ms = base;
            let mut seg = Segment {
                text: "I think we should".into(),
                start_ms: 0.,
                end_ms: 900.,
                avg_log_probability: Some(-0.3),
                no_speech_probability: None,
            };
            assert!(
                commit
                    .meeting_endpoint(std::slice::from_ref(&seg), false)
                    .unwrap()
                    .finalized
                    .is_empty()
            );
            assert!(commit.advance_pause(base + 1150, false).is_empty());
            let changed = i % 3 == 0;
            let mut rows = commit.advance_pause(base + 1400, changed);
            assert_eq!(rows.len(), usize::from(changed));
            commit.utterance_offset_ms = base + 1600;
            seg.text = "we should cancel it.".into();
            let draft = commit.meeting_preview(std::slice::from_ref(&seg)).unwrap();
            assert_eq!(draft.partial.starts_with("I think"), !changed);
            seg.text = if changed {
                format!("Please review item {i}.")
            } else {
                format!("we should review item {i}.")
            };
            rows.extend(commit.meeting_endpoint(&[seg], true).unwrap().finalized);
            assert_eq!(rows.len(), 1 + usize::from(changed));
            let expected = if changed {
                format!("Please review item {i}.")
            } else {
                format!("I think we should review item {i}.")
            };
            assert_eq!(rows.last().unwrap().text, expected);
            for row in rows {
                assert!(row.start_ms >= last_end && row.end_ms > row.start_ms);
                last_end = row.end_ms;
                total += 1;
            }
            assert!(!commit.cross_utterance_tail);
        }
        assert_eq!(total, 2400);
        assert_eq!(last_end, 7198500);
    }

    #[test]
    fn meeting_pause_holds_until_timeout_speaker_change_or_stop() {
        for (now, changed, stop) in [
            (6000, false, false),
            (1100, true, false),
            (900, false, true),
        ] {
            let mut commit = SemanticCommitPolicy::new();
            let segment = Segment {
                text: "I think we should".into(),
                start_ms: 0.,
                end_ms: 900.,
                no_speech_probability: None,
                avg_log_probability: Some(-0.25),
            };
            let mut captions = commit.meeting_endpoint(&[segment], stop).unwrap().finalized;
            if !stop {
                assert!(captions.is_empty());
                assert!(commit.advance_pause(1000, false).is_empty());
                captions = commit.advance_pause(now, changed);
            }
            assert_eq!(captions.len(), 1);
            assert_eq!(captions[0].text, "I think we should");
            assert_eq!(captions[0].avg_log_probability, Some(-0.25));
            assert!(commit.advance_pause(7000, true).is_empty());
            assert!(commit.buffer.is_empty());
        }
    }

    #[test]
    fn meeting_drafts_do_not_lock_a_revised_prefix_or_cross_turns() {
        let mut commit = SemanticCommitPolicy::new();
        commit.utterance_offset_ms = 6_400;
        let mut segment = Segment {
            text: "My names are different.".into(),
            start_ms: 0.0,
            end_ms: 1800.0,
            no_speech_probability: Some(0.12),
            avg_log_probability: Some(-0.6),
        };
        for _ in 0..2 {
            let draft = commit
                .meeting_preview(std::slice::from_ref(&segment))
                .unwrap();
            assert_eq!(draft.partial, segment.text);
            assert!(draft.finalized.is_empty());
            assert_eq!(commit.partial_window_ms(&draft, 8200), (6400, 8200));
        }
        segment.text = "My name's Adam".into();
        let turn = commit.finish(std::slice::from_ref(&segment)).unwrap();
        assert_eq!(turn.finalized.len(), 1);
        assert_eq!(turn.finalized[0].text, segment.text);
        assert!(commit.buffer.is_empty());
        assert!(!commit.cross_utterance_tail);
    }

    #[test]
    fn meeting_backlog_defers_only_until_half_a_second_remains() {
        let mut config = StreamingConfig::default();
        assert!(!config.defer_queued_draft(16_000));
        config.ct2_meeting = true;
        assert!(!config.defer_queued_draft(8_000));
        assert!(config.defer_queued_draft(8_001));
        config.ct2_meeting = false;
        config.adaptive_streaming = true;
        assert!(config.defer_queued_draft(8_001));
    }

    #[test]
    fn vulkan_avoids_redecoding_a_pause_or_a_short_extension() {
        assert!(vulkan_preview_due(640, 0, 0));
        assert!(!vulkan_preview_due(1920, 96, 640));
        assert!(!vulkan_preview_due(1919, 0, 640));
        assert!(vulkan_preview_due(1920, 0, 640));
    }

    #[test]
    fn meeting_preview_needs_new_voiced_audio() {
        assert!(!turbo_partial_due(1151, 0, 0));
        assert!(turbo_partial_due(1152, 0, 0));
        assert!(!turbo_partial_due(1280, 32, 0));
        assert!(!turbo_partial_due(4400, 0, 1280));
        assert!(turbo_partial_due(5480, 0, 1280));
        for (adaptive, first, step) in [(false, 960, 3000), (true, 800, 1200)] {
            assert!(!meeting_partial_due(first - 1, 0, 0, adaptive));
            assert!(meeting_partial_due(first, 0, 0, adaptive));
            assert!(!meeting_partial_due(first + step - 1, 0, first, adaptive));
            assert!(!meeting_partial_due(first + step, 32, first, adaptive));
            assert!(meeting_partial_due(first + step, 0, first, adaptive));
        }
    }

    #[test]
    fn worker_paragraph_uses_audio_when_no_whole_segment_is_stable() {
        let mut commit = SemanticCommitPolicy::new();
        commit.utterance_offset_ms = 49_528;
        let segments = [Segment {
            text: "I am the marketing expert. You are the market.".into(),
            start_ms: 120.0,
            end_ms: 4_500.0,
            no_speech_probability: Some(0.1),
            avg_log_probability: Some(-0.4),
        }];
        let first = commit.observe_worker(&segments, Some(0)).unwrap();
        assert!(first.finalized.is_empty());
        let second = commit.observe_worker(&segments, Some(0)).unwrap();
        let paragraph = &second.finalized[0];
        assert_eq!(paragraph.text, "I am the marketing expert.");
        assert_eq!(paragraph.start_ms, 49_648);
        assert!(paragraph.end_ms > paragraph.start_ms);
        assert!(paragraph.end_ms < 54_028);
        assert_eq!(paragraph.avg_log_probability, Some(-0.4));
    }

    #[test]
    fn semantic_commit_closes_a_paragraph_break_inside_the_stable_prefix() {
        let mut commit = SemanticCommitPolicy::new();
        let segments = [Segment {
            text: "When I arrived at the station, I saw my friend".into(),
            start_ms: 1_000.0,
            end_ms: 5_000.0,
            no_speech_probability: None,
            avg_log_probability: None,
        }];
        let first = commit.observe(&segments).unwrap();
        assert!(first.finalized.is_empty());
        let second = commit.observe(&segments).unwrap();
        assert!(!second.finalized.is_empty());
        assert_eq!(second.finalized[0].text, "When I arrived at the station,");
        assert_eq!(second.finalized[0].start_ms, 1_000);
        assert!(second.finalized[0].end_ms > 1_000);
        assert!(second.finalized[0].end_ms < 5_000);
        assert_eq!(second.finalized.len(), 1);
        assert!(commit.buffer.text().contains("I saw my friend"));
        assert_eq!(
            commit.fed_chars,
            "When I arrived at the station, I saw my friend"
                .chars()
                .count()
        );
        let finished = commit.finish(&segments).unwrap();
        assert!(finished.finalized.iter().any(|caption| {
            caption.text.contains("I saw my friend") && caption.end_ms >= 5_000
        }));
        assert!(commit.buffer.is_empty());
    }

    #[test]
    fn semantic_commit_keeps_locked_prefix_across_case_and_number_word_revisions() {
        let mut commit = SemanticCommitPolicy::new();
        let spoken = [Segment {
            text: "I have three apples.".into(),
            start_ms: 0.0,
            end_ms: 1_500.0,
            no_speech_probability: None,
            avg_log_probability: None,
        }];
        let first = commit.observe(&spoken).unwrap();
        assert!(first.finalized.is_empty());
        let second = commit.observe(&spoken).unwrap();
        assert_eq!(second.finalized.len(), 1);
        assert_eq!(second.finalized[0].text, "I have three apples.");
        let locked = "I have three apples.".chars().count();
        assert_eq!(commit.locked_chars, locked);
        assert_eq!(commit.fed_chars, locked);

        let revised = [Segment {
            text: "i have 3 apples!".into(),
            start_ms: 0.0,
            end_ms: 1_500.0,
            no_speech_probability: None,
            avg_log_probability: None,
        }];
        let third = commit.observe(&revised).unwrap();
        assert!(third.finalized.is_empty());
        assert_eq!(commit.fed_chars, "i have 3 apples!".chars().count());
        assert_eq!(commit.locked_chars, commit.fed_chars);
        assert!(commit.buffer.is_empty());

        let fourth = commit.observe(&revised).unwrap();
        assert!(fourth.finalized.is_empty());
        assert_eq!(commit.locked_chars, commit.fed_chars);
    }

    #[test]
    fn semantic_commit_rebuilds_buffer_from_locked_prefix_after_an_asr_revision() {
        let mut commit = SemanticCommitPolicy::new();
        let first = [Segment {
            text: "Hello there".into(),
            start_ms: 0.0,
            end_ms: 800.0,
            no_speech_probability: None,
            avg_log_probability: None,
        }];
        assert!(commit.observe(&first).unwrap().finalized.is_empty());
        let second = commit.observe(&first).unwrap();
        assert!(second.finalized.is_empty());
        assert!(commit.buffer.text().contains("Hello there"));
        assert_eq!(commit.fed_chars, "Hello there".chars().count());
        assert_eq!(commit.locked_chars, 0);

        let revised = [Segment {
            text: "Hello thxre".into(),
            start_ms: 0.0,
            end_ms: 800.0,
            no_speech_probability: None,
            avg_log_probability: None,
        }];
        let third = commit.observe(&revised).unwrap();
        assert!(third.finalized.is_empty());
        // The old buffer was rebuilt from the shared "Hello th" prefix rather
        // than leaving the first seven characters unfed.
        assert!(commit.buffer.text().contains("Hello th"));
        assert!(commit.fed_chars >= "Hello th".chars().count());
        let finished = commit.finish(&revised).unwrap();
        assert!(
            finished
                .finalized
                .iter()
                .any(|caption| caption.text.replace(' ', "") == "Hellothxre"),
            "finalized={:?}",
            finished
                .finalized
                .iter()
                .map(|caption| caption.text.clone())
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn semantic_commit_carries_an_unfinished_endpoint_tail_into_the_next_utterance() {
        let mut commit = SemanticCommitPolicy::new();
        let first = [Segment {
            text: "I think we should".into(),
            start_ms: 300.0,
            end_ms: 900.0,
            no_speech_probability: None,
            avg_log_probability: None,
        }];
        commit.utterance_offset_ms = 10_000;
        let _ = commit.observe(&first).unwrap();
        let _ = commit.observe(&first).unwrap();
        let ended = commit.endpoint(&first).unwrap();
        assert!(
            ended.finalized.is_empty(),
            "a fragment without a sentence ending stays in the buffer: {:?}",
            ended
                .finalized
                .iter()
                .map(|c| c.text.clone())
                .collect::<Vec<_>>()
        );
        assert!(commit.cross_utterance_tail);
        assert!(commit.buffer.is_not_empty());
        // The buffer keeps absolute timestamps from the first endpoint.
        assert_eq!(commit.buffer.start_ms(), 10_300);
        assert_eq!(commit.buffer.end_ms(), 10_900);
        assert_eq!(commit.carry_text, commit.buffer.text());
        assert_eq!(commit.carry_start_ms, 10_300);
        assert_eq!(commit.carry_end_ms, 10_900);
        assert_eq!(commit.fed_chars, 0);
        assert_eq!(commit.locked_chars, 0);

        let next = [Segment {
            text: "go there now.".into(),
            start_ms: 100.0,
            end_ms: 1_500.0,
            no_speech_probability: None,
            avg_log_probability: None,
        }];
        commit.utterance_offset_ms = 11_000;
        let first_next = commit.observe(&next).unwrap();
        assert!(first_next.finalized.is_empty());
        assert!(commit.buffer.text().contains("I think we should"));
        let second_next = commit.observe(&next).unwrap();
        assert_eq!(second_next.finalized.len(), 1);
        let carried = &second_next.finalized[0];
        assert!(
            carried.text.contains("I think we should") && carried.text.contains("go there now."),
            "carried text={:?}",
            carried.text
        );
        assert_eq!(carried.start_ms, 10_300);
        assert!(carried.end_ms >= 12_500, "end_ms={}", carried.end_ms);
        assert!(!commit.cross_utterance_tail);
        assert!(commit.carry_text.is_empty());
        assert!(commit.buffer.is_empty());
    }

    #[test]
    fn terminal_finish_flushes_a_tail_left_by_a_previous_endpoint() {
        let mut commit = SemanticCommitPolicy::new();
        let fragment = [Segment {
            text: "a short fragment".into(),
            start_ms: 50.0,
            end_ms: 450.0,
            no_speech_probability: None,
            avg_log_probability: None,
        }];
        let _ = commit.observe(&fragment).unwrap();
        let _ = commit.observe(&fragment).unwrap();
        let _ = commit.endpoint(&fragment).unwrap();
        assert!(commit.cross_utterance_tail);
        commit.utterance_offset_ms = 5_000;
        let finished = commit.finish(&[]).unwrap();
        assert!(
            finished
                .finalized
                .iter()
                .any(|caption| caption.text.contains("a short fragment")),
            "finalized={:?}",
            finished
                .finalized
                .iter()
                .map(|caption| caption.text.clone())
                .collect::<Vec<_>>()
        );
        assert!(commit.buffer.is_empty());
        assert!(!commit.cross_utterance_tail);
        assert!(commit.carry_text.is_empty());
    }
}
