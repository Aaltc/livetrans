//! Native Rust boundary for offline CTranslate2 Whisper inference on CPU.
//!
//! This crate accepts either an already materialized CTranslate2 model
//! directory or one of the verified shared FP16 GGML snapshots. The latter is
//! converted to a CT2 `WhisperSpec` stream entirely in memory, with no model
//! cache or temporary directory.

use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use ct2rs::{ComputeType, Config, Device, Whisper, WhisperOptions};
use serde::Serialize;

use whisper_text_guard::{
    BASE_PROFILE, ModelProfile, ULTRA_PROFILE, assess_text, compression_ratio, profile_for_model,
};

pub mod ggml_memory;
pub mod whisper_text_guard;
pub use ggml_memory::{SharedGgmlMaterialization, materialize_shared_ggml};

const REQUIRED_FILES: [&str; 4] = [
    "model.bin",
    "config.json",
    "tokenizer.json",
    "preprocessor_config.json",
];
const DEFAULT_THREADS: usize = 4;
const MAX_THREADS: usize = 64;
const DEFAULT_BEAM_SIZE: usize = 1;

/// User-selectable CPU decoding settings. Model weights and language choice
/// remain explicit arguments at the call site.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CpuAsrConfig {
    pub threads: usize,
    pub beam_size: usize,
    /// Optional text prepended as Whisper `<|startofprev|>` prompt tokens.
    /// `None` preserves the previous no-prompt decoding path.
    pub initial_prompt: Option<String>,
}

impl Default for CpuAsrConfig {
    fn default() -> Self {
        Self {
            threads: DEFAULT_THREADS,
            beam_size: DEFAULT_BEAM_SIZE,
            initial_prompt: None,
        }
    }
}

impl CpuAsrConfig {
    fn validate(&self) -> Result<()> {
        if self.threads == 0 || self.threads > MAX_THREADS {
            bail!(
                "CPU ASR threads must be in 1..={MAX_THREADS}, got {}",
                self.threads
            );
        }
        if self.beam_size == 0 {
            bail!("CPU ASR beam size must be at least 1");
        }
        Ok(())
    }
}

/// Drafts never retry. A meeting endpoint may also recover one uncovered turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GatedPass {
    Draft,
    /// Shorter provisional encoding for the live meeting lane only.
    MeetingDraft,
    Endpoint,
    /// Explicit meeting mode. Review only speech-confirmed windows.
    MeetingEndpoint,
}

/// Plain transcription output detached from CT2 tokenizer allocations.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct CpuAsrSegment {
    /// Zero-based 30-second chunk index from ct2rs.
    pub index: usize,
    pub text: String,
    pub start_seconds: f32,
    pub end_seconds: f32,
    /// Raw CTranslate2 no-speech probability, when the backend returned it.
    pub no_speech_probability: Option<f32>,
    /// Mean per-token log probability of the selected hypothesis.
    pub avg_log_probability: Option<f32>,
}

/// Result of a synchronous CPU transcription request.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct CpuAsrTranscript {
    pub text: String,
    pub segments: Vec<CpuAsrSegment>,
    pub elapsed_ms: f64,
}

/// A loaded CTranslate2 Whisper model pinned to the CPU device.
///
/// At most one model is held by this instance. It is synchronous and `Send +
/// Sync` is intentionally not asserted here; callers should own it on a single
/// worker thread and drop it before loading the next model.
pub struct CpuWhisperAsr {
    model: Whisper,
    sampling_rate: usize,
    chunk_samples: usize,
    shared_layout: Option<&'static str>,
    profile: Option<ModelProfile>,
    config: CpuAsrConfig,
}

impl CpuWhisperAsr {
    /// Based on the loaded weights, independent of the user-selected file name.
    pub fn uses_turbo_meeting_defaults(&self) -> bool {
        self.shared_layout == Some("large-v3-turbo")
            && self
                .config
                .initial_prompt
                .as_deref()
                .is_none_or(|p| p.trim() == whisper_text_guard::INITIAL_PROMPT)
    }

    /// Loads a materialized CT2 Whisper directory. The directory must hold
    /// `model.bin`, `config.json`, `tokenizer.json` and
    /// `preprocessor_config.json` (the latter includes feature size and is not
    /// interchangeable between Base and Turbo).
    pub fn load(model_dir: impl AsRef<Path>, config: CpuAsrConfig) -> Result<Self> {
        config.validate()?;
        let model_dir = model_dir.as_ref();
        if !model_dir.is_dir() {
            bail!(
                "CPU ASR model directory does not exist: {}",
                model_dir.display()
            );
        }
        for name in REQUIRED_FILES {
            let path = model_dir.join(name);
            if !path.is_file() {
                bail!(
                    "CPU ASR model directory is incomplete: missing {} in {}",
                    name,
                    model_dir.display()
                );
            }
        }

        let runtime = Config {
            device: Device::CPU,
            compute_type: ComputeType::INT8,
            num_threads_per_replica: config.threads,
            ..Config::default()
        };

        let model = Whisper::new(model_dir, runtime).with_context(|| {
            format!(
                "failed to load CTranslate2 Whisper model from {}",
                model_dir.display()
            )
        })?;
        let sampling_rate = model.sampling_rate();
        let chunk_samples = model.n_samples();
        if sampling_rate != 16_000 {
            bail!("CPU ASR model requires {sampling_rate} Hz, expected 16000 Hz");
        }
        if chunk_samples == 0 {
            bail!("CPU ASR model reported an invalid chunk size");
        }
        let profile = profile_for_model(model_dir).ok();

        Ok(Self {
            model,
            sampling_rate,
            chunk_samples,
            shared_layout: None,
            profile,
            config,
        })
    }

    /// Loads one of LiveTrans's verified shared FP16 GGML snapshots on CPU
    /// without modifying the source file or writing a model cache.
    ///
    /// Supported sources are the pinned Whisper Base (80 mel bins) and
    /// large-v3-turbo (128 mel bins) architectures. The conversion reads the
    /// source read-only, constructs a CT2 `WhisperSpec` model stream in RAM,
    /// and registers the stream and pinned metadata with CTranslate2's
    /// in-memory model reader. Once loading returns, no converted file remains
    /// on disk.
    pub fn load_from_shared_ggml(
        ggml_path: impl AsRef<Path>,
        config: CpuAsrConfig,
    ) -> Result<Self> {
        config.validate()?;
        let source_path = ggml_path.as_ref();
        let materialized = materialize_shared_ggml(source_path).with_context(|| {
            format!(
                "failed to convert shared GGML model {} for CPU inference",
                source_path.display()
            )
        })?;
        let profile = match materialized.layout_name {
            "base" => Some(BASE_PROFILE),
            "large-v3-turbo" => Some(ULTRA_PROFILE),
            _ => None,
        };
        let runtime = Config {
            device: Device::CPU,
            compute_type: ComputeType::INT8,
            num_threads_per_replica: config.threads,
            ..Config::default()
        };
        let files = materialized.model_metadata_files();
        let model = Whisper::from_owned_memory(
            materialized.model_bin,
            &files,
            materialized.tokenizer_json,
            materialized.preprocessor_json,
            runtime,
        )
        .with_context(|| {
            format!(
                "failed to initialize CTranslate2 {} model in memory from {}",
                materialized.layout_name,
                source_path.display()
            )
        })?;
        let sampling_rate = model.sampling_rate();
        let chunk_samples = model.n_samples();
        if sampling_rate != 16_000 {
            bail!("CPU ASR model requires {sampling_rate} Hz, expected 16000 Hz");
        }
        if chunk_samples == 0 {
            bail!("CPU ASR model reported an invalid chunk size");
        }
        Ok(Self {
            model,
            sampling_rate,
            chunk_samples,
            shared_layout: Some(materialized.layout_name),
            profile,
            config,
        })
    }

    pub fn config(&self) -> &CpuAsrConfig {
        &self.config
    }

    pub fn sampling_rate(&self) -> usize {
        self.sampling_rate
    }

    pub fn chunk_samples(&self) -> usize {
        self.chunk_samples
    }

    /// Transcribes normalized 16 kHz mono PCM synchronously. `language` is a
    /// Whisper language code such as `"en"`; `None` asks the model to detect
    /// it. Empty input returns an empty transcript without calling the model.
    ///
    /// ct2rs feeds independent 30-second chunks. Unlike faster-whisper, this
    /// boundary currently has no VAD conditioning, sliding-window carry-over,
    /// temperature fallback or probability filters.
    pub fn transcribe(&self, samples: &[f32], language: Option<&str>) -> Result<CpuAsrTranscript> {
        self.transcribe_inner(samples, language, None, true)
    }

    /// The Silero boundary already provides one contiguous utterance.
    pub fn transcribe_utterance(
        &self,
        samples: &[f32],
        language: &str,
    ) -> Result<CpuAsrTranscript> {
        self.transcribe_gated(samples, language, true)
    }

    /// Use the worker's latched speech state, including on the last frame
    /// where the live VAD signal has already gone inactive.
    pub fn transcribe_gated(
        &self,
        samples: &[f32],
        language: &str,
        speech_confirmed: bool,
    ) -> Result<CpuAsrTranscript> {
        self.transcribe_window(samples, language, GatedPass::Endpoint, speech_confirmed)
    }

    /// Decode a Silero window. Only endpoints can request a review.
    pub fn transcribe_window(
        &self,
        samples: &[f32],
        language: &str,
        pass: GatedPass,
        speech_confirmed: bool,
    ) -> Result<CpuAsrTranscript> {
        self.transcribe_inner(samples, Some(language), Some(pass), speech_confirmed)
    }

    fn transcribe_inner(
        &self,
        samples: &[f32],
        language: Option<&str>,
        pass: Option<GatedPass>,
        speech_confirmed: bool,
    ) -> Result<CpuAsrTranscript> {
        if samples.is_empty() {
            return Ok(CpuAsrTranscript {
                text: String::new(),
                segments: Vec::new(),
                elapsed_ms: 0.0,
            });
        }
        if samples.iter().any(|sample| !sample.is_finite()) {
            bail!("CPU ASR input contains non-finite samples");
        }

        let started = Instant::now();
        let bounded =
            pass.is_some() && self.shared_layout.is_some() && samples.len() < self.chunk_samples;
        let turbo = bounded && self.shared_layout == Some("large-v3-turbo");
        let mut options = decoding_options(self.config.beam_size, turbo);
        if bounded && !turbo {
            // Match the original Base profile without banning repeated words.
            options.repetition_penalty = BASE_PROFILE.repetition_penalty;
        }
        let initial_prompt = meeting_prompt(
            self.config.initial_prompt.as_deref(),
            bounded && speech_confirmed && pass == Some(GatedPass::MeetingEndpoint),
            samples.len(),
        );
        let meeting =
            bounded && !turbo && speech_confirmed && pass == Some(GatedPass::MeetingEndpoint);
        let stock = whisper_text_guard::INITIAL_PROMPT;
        // A user-provided prompt always wins. Never synthesize replacements for it.
        let allow_review = meeting && initial_prompt.is_none_or(|p| p.trim() == stock);
        // The original transcription prompt can suppress an entire short turn.
        // Keep the same encoder state and try plain decoding only if the
        // normal final guard would otherwise discard confirmed speech.
        let stock_endpoint = bounded
            && speech_confirmed
            && pass == Some(GatedPass::MeetingEndpoint)
            && initial_prompt.is_some_and(|p| p.trim() == stock);
        let rejected = |seg: &ct2rs::Segment| {
            seg.text.trim().is_empty()
                || self.profile.is_some_and(|profile| {
                    assess_text(
                        &seg.text,
                        &profile,
                        seg.avg_log_probability.map(f64::from),
                        seg.no_speech_probability.map(f64::from),
                        compression_ratio(&seg.text),
                        true,
                    )
                    .0
                    .is_none()
                })
        };
        let short = allow_review && samples.len() <= 19_200;
        let review = allow_review && samples.len() > 19_200 && samples.len() <= 128_000;
        let turbo_review = turbo
            && pass == Some(GatedPass::MeetingEndpoint)
            && speech_confirmed
            && initial_prompt.is_none_or(|p| p.trim() == stock)
            && (40_000..=160_000).contains(&samples.len());
        let mut raw =
            if bounded && matches!(pass, Some(GatedPass::Draft | GatedPass::MeetingDraft)) {
                let preview = turbo
                    && pass == Some(GatedPass::MeetingDraft)
                    && initial_prompt.is_none_or(|p| p.trim() == stock);
                let opening = !turbo
                    && pass == Some(GatedPass::MeetingDraft)
                    && speech_confirmed
                    && samples.len() <= 16_000
                    && initial_prompt.is_none_or(|p| p.trim() == stock);
                let padding = if opening || preview { 150 } else { 400 };
                // Keep all recorded frames. Reduce only the synthetic tail on
                // previews. Finals always realign and decode the complete window.
                self.model.generate_draft(
                    samples,
                    language,
                    &options,
                    utterance_frames(samples.len(), padding),
                    !opening && (!turbo || preview),
                    if opening { None } else { initial_prompt },
                )
            } else if review || turbo_review || stock_endpoint {
                let mut coverage = options.clone();
                coverage.length_penalty = 1.0;
                coverage.repetition_penalty = ULTRA_PROFILE.repetition_penalty;
                let alternate_prompt = if initial_prompt.is_some() {
                    None
                } else {
                    Some(stock)
                };
                self.model.generate_reviewed(
                    samples,
                    language,
                    &options,
                    utterance_frames(samples.len(), 400),
                    initial_prompt,
                    ct2rs::WhisperReview {
                        timestamps: !turbo,
                        alternate: &|first| {
                            if stock_endpoint && rejected(first) {
                                Some((&options, None))
                            } else if turbo_review {
                                match turbo_review_kind(first, samples.len()) {
                                    Some(TurboReview::Coverage) => {
                                        Some((&coverage, initial_prompt))
                                    }
                                    Some(TurboReview::Context) => {
                                        Some((&options, alternate_prompt))
                                    }
                                    None => None,
                                }
                            } else {
                                (review && needs_review(first))
                                    .then_some((&options, alternate_prompt))
                            }
                        },
                        prefer_alternate: &|first, second| {
                            if stock_endpoint && rejected(first) {
                                !rejected(second)
                            } else if turbo {
                                turbo_prefer_review(first, second)
                            } else {
                                prefer_review(first, second)
                            }
                        },
                    },
                )
            } else if bounded {
                let frames = utterance_frames(samples.len(), 400);
                self.model.generate_segments_with_frames_and_initial_prompt(
                    samples,
                    language,
                    &options,
                    frames,
                    !turbo,
                    initial_prompt,
                )
            } else if initial_prompt.is_some() {
                self.model.generate_segments_with_initial_prompt(
                    samples,
                    language,
                    &options,
                    initial_prompt,
                )
            } else {
                self.model.generate_segments(samples, language, &options)
            }
            .context("CTranslate2 CPU ASR inference failed")?;

        let duration = samples.len() as f32 / self.sampling_rate as f32;
        // A sparse decode may have missed a turn even after beam review.
        // Only reconsider a weak, speech-confirmed endpoint. Never splice
        // competing transcripts or feed provisional text back into the model.
        if turbo_review
            && let [first] = raw.as_slice()
            && !rejected(first)
            && let Some(range) = recovery_window(samples, first)
        {
            let pcm = &samples[range.clone()];
            let recovered = self.model.generate_segments_with_frames_and_initial_prompt(
                pcm,
                language,
                &options,
                utterance_frames(pcm.len(), 400),
                false,
                None,
            );
            // A failed optional pass must not lose the first valid result.
            if let Ok(mut other) = recovered
                && let [candidate] = other.as_mut_slice()
                && !rejected(candidate)
                && prefer_recovery(first, candidate)
            {
                let offset = range.start as f32 / self.sampling_rate as f32;
                candidate.start += offset;
                candidate.end = (candidate.end + offset).min(duration);
                if candidate.start < candidate.end {
                    raw = other;
                }
            }
        }
        let retry = bounded
            && !turbo
            && matches!(pass, Some(GatedPass::Endpoint | GatedPass::MeetingEndpoint))
            && speech_confirmed
            && raw.first().is_some_and(|s| {
                if short {
                    s.no_speech_probability
                        .is_some_and(|p| p < BASE_PROFILE.reject_no_speech_prob)
                } else {
                    !(review && needs_review(s)) && retry_candidate(s)
                }
            });
        // Only a short, speech-confirmed preview can use a repeated prefix.
        // The endpoint always decodes the original PCM and keeps real repeats.
        if turbo
            && pass == Some(GatedPass::MeetingDraft)
            && speech_confirmed
            && initial_prompt.is_none_or(|p| p.trim() == stock)
            && let [draft] = raw.as_mut_slice()
            && let Some(prefix) = meeting_loop_prefix(&draft.text, duration)
        {
            draft.text = prefix;
        }
        let mut segments = self.accept_segments(raw, duration, speech_confirmed);
        if turbo
            && pass == Some(GatedPass::MeetingDraft)
            && initial_prompt.is_none_or(|p| p.trim() == stock)
        {
            // A short provisional window sometimes finishes in a phrase loop.
            // Withhold that unstable hypothesis, never edit repeated final words.
            segments.retain(|s| {
                !unstable_draft(&s.text)
                    && !(duration <= 2.0 && initial_prompt.is_some() && preview_echo(&s.text))
            });
        }
        if retry && segments.is_empty() && short {
            segments = self.padded_turn(samples, language, &options)?;
        } else if retry && segments.is_empty() {
            // Re-decode the same audio once with a shorter tail and no timestamp
            // tokens. Drop the stock instruction on retry, retaining custom context.
            let context = initial_prompt.filter(|p| p.trim() != whisper_text_guard::INITIAL_PROMPT);
            let alternate = self
                .model
                .generate_segments_with_frames_and_initial_prompt(
                    samples,
                    language,
                    &options,
                    utterance_frames(samples.len(), 200),
                    false,
                    context,
                )
                .context("CTranslate2 CPU endpoint retry failed")?;
            segments = self.accept_segments(alternate, duration, speech_confirmed);
        }
        if allow_review
            && let [last] = segments.as_slice()
            && let Some(offset) = residual_audio(samples, last.end_seconds)
        {
            let tail = self.padded_turn(&samples[offset..], language, &options)?;
            if let [candidate] = tail.as_slice()
                && new_turn(&last.text, candidate)
            {
                let mut extra = candidate.clone();
                let origin = offset as f32 / self.sampling_rate as f32;
                extra.start_seconds = (extra.start_seconds + origin).max(last.end_seconds);
                extra.end_seconds = (extra.end_seconds + origin).min(duration);
                extra.index = last.index + 1;
                if extra.start_seconds < extra.end_seconds {
                    segments.push(extra);
                }
            }
        }
        let text = segments
            .iter()
            .map(|segment| segment.text.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
        Ok(CpuAsrTranscript {
            text,
            segments,
            elapsed_ms,
        })
    }

    fn padded_turn(
        &self,
        samples: &[f32],
        language: Option<&str>,
        options: &WhisperOptions,
    ) -> Result<Vec<CpuAsrSegment>> {
        let duration = samples.len() as f32 / self.sampling_rate as f32;
        let mut padded = vec![0.; LEAD_SAMPLES];
        padded.extend_from_slice(samples);
        let mut raw = self
            .model
            .generate_segments_with_frames_and_initial_prompt(
                &padded,
                language,
                options,
                utterance_frames(padded.len(), 400),
                true,
                None,
            )
            .context("CT2 meeting turn decode failed")?;
        raw.retain(|s| {
            s.no_speech_probability
                .is_some_and(|p| p < BASE_PROFILE.no_speech_threshold)
        });
        for segment in &mut raw {
            remove_leading_pad(segment, duration);
        }
        Ok(self.accept_segments(raw, duration, true))
    }

    fn accept_segments(
        &self,
        raw: Vec<ct2rs::Segment>,
        duration: f32,
        speech_confirmed: bool,
    ) -> Vec<CpuAsrSegment> {
        let mut segments: Vec<CpuAsrSegment> = raw
            .into_iter()
            .map(|segment| CpuAsrSegment {
                index: segment.id,
                text: segment.text.trim().to_owned(),
                start_seconds: segment.start.clamp(0.0, duration),
                end_seconds: segment.end.clamp(0.0, duration),
                no_speech_probability: segment.no_speech_probability,
                avg_log_probability: segment.avg_log_probability,
            })
            .filter(|segment| !segment.text.is_empty())
            .collect();
        if let Some(profile) = self.profile {
            // The original worker runs WhisperGuard before joining accepted
            // segments, including its confidence gates. ct2rs now exposes
            // CTranslate2's no-speech and length-normalized average token log
            // probabilities. The remaining gate is computed from decoded text
            // exactly as faster-whisper's get_compression_ratio does.
            segments.retain_mut(|segment| {
                let ratio = compression_ratio(&segment.text);
                let (cleaned, _reason) = assess_text(
                    &segment.text,
                    &profile,
                    segment.avg_log_probability.map(f64::from),
                    segment.no_speech_probability.map(f64::from),
                    ratio,
                    speech_confirmed,
                );
                match cleaned {
                    Some(text) => {
                        segment.text = text;
                        true
                    }
                    None => false,
                }
            });
        }
        segments
    }
}

// A timestamped hypothesis can stop after the first of two similar turns.
// Only examine audio not covered by its last alignment. Limit the additional
// work to one short, non-recursive pass with energy in both halves.
fn residual_audio(samples: &[f32], end: f32) -> Option<usize> {
    if !end.is_finite() || end < 0.5 {
        return None;
    }
    let offset = (end * 16_000.).round() as usize;
    let suffix = samples.get(offset..)?;
    if !(16_000..=64_000).contains(&suffix.len()) {
        return None;
    }
    let mean_power = |x: &[f32]| x.iter().map(|s| s * s).sum::<f32>() / x.len() as f32;
    let floor = (mean_power(samples) * 0.16).max(0.002_f32.powi(2));
    let active = |x: &[f32]| {
        x.as_chunks::<320>()
            .0
            .iter()
            .filter(|w| mean_power(&w[..]) > floor)
            .count()
    };
    let (first, last) = suffix.split_at(suffix.len() / 2);
    (active(first) >= 6 && active(last) >= 6).then_some(offset)
}

fn new_turn(previous: &str, next: &CpuAsrSegment) -> bool {
    if !next
        .avg_log_probability
        .is_some_and(|p| p.is_finite() && p >= BASE_PROFILE.log_prob_threshold)
        || !next.no_speech_probability.is_some_and(|p| p < 0.45)
    {
        return false;
    }
    let a = review_words(previous);
    let b = review_words(&next.text);
    // An exact repeated boundary may be a decoder echo. Preserve similar
    // replies (including a repeated noun) when their openings are distinct.
    // A residual pass lacks its own VAD onset. Require a phrase here.
    // Standalone short replies still use the normal VAD endpoint.
    b.len() >= 3 && !(1..=a.len().min(b.len())).any(|n| a[a.len() - n..] == b[..n])
}

// Short interjections have little left context. Move the onset away from
// the feature boundary only on a rejected final, never on a draft.
const LEAD_SAMPLES: usize = 1_920;
fn remove_leading_pad(segment: &mut ct2rs::Segment, duration: f32) {
    let lead = LEAD_SAMPLES as f32 / 16_000.;
    segment.start = (segment.start - lead).clamp(0., duration);
    segment.end = (segment.end - lead).clamp(0., duration);
    if segment.end <= segment.start {
        // Single-token DTW can collapse to a point. The VAD span remains valid.
        segment.start = 0.;
        segment.end = duration;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TurboReview {
    Coverage,
    Context,
}

// Short, uncertain output over sustained VAD speech may have lost one
// side of an exchange. Avoid a second encoder pass or a second alignment.
fn turbo_review_kind(first: &ct2rs::Segment, samples: usize) -> Option<TurboReview> {
    let avg = first.avg_log_probability?;
    let words = first.text.split_whitespace().count();
    if !(-0.9..-0.32).contains(&avg)
        || words < 3
        || !first
            .no_speech_probability
            .is_some_and(|p| p < ULTRA_PROFILE.no_speech_threshold)
    {
        return None;
    }
    if words * 8000 < samples {
        Some(TurboReview::Coverage)
    } else if words * 6000 <= samples {
        Some(TurboReview::Context)
    } else {
        None
    }
}

// Consider a space at a visible internal capital, never an arbitrary
// resegmentation such as "nowhere" -> "now here".
fn compound_boundary(word: &str) -> bool {
    word.as_bytes()
        .windows(2)
        .any(|pair| pair[0].is_ascii_lowercase() && pair[1].is_ascii_uppercase())
}

// Compare whole hypotheses. Keep every lexical item, including names,
// negations and numbers. Only allow a contraction of an existing auxiliary
// or a split already marked by a change of case in the original.
fn equivalent_boundaries(original: &str, candidate: &[String]) -> bool {
    let mut left = original
        .split_whitespace()
        .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric()))
        .filter(|w| !w.is_empty())
        .peekable();
    let mut right = candidate.iter().peekable();
    let mut changed = false;
    while let Some(word) = left.next() {
        let Some(next) = right.next() else {
            return false;
        };
        if word.eq_ignore_ascii_case(next) {
            continue;
        }
        if compound_boundary(word)
            && next.len() >= 2
            && let Some((prefix, suffix)) = word.split_at_checked(next.len())
            && prefix.eq_ignore_ascii_case(next)
            && prefix.ends_with(|c: char| c.is_ascii_lowercase())
            && suffix.starts_with(|c: char| c.is_ascii_uppercase())
            && suffix.len() >= 2
            && right.next_if(|s| suffix.eq_ignore_ascii_case(s)).is_some()
        {
            changed = true;
            continue;
        }
        let Some(aux) = left.next() else { return false };
        let ending = match aux.to_ascii_lowercase().as_str() {
            "am" if word.eq_ignore_ascii_case("i") => "'m",
            "are" => "'re",
            "is" => "'s",
            _ => return false,
        };
        if !next
            .strip_suffix(ending)
            .is_some_and(|w| w.eq_ignore_ascii_case(word))
        {
            return false;
        }
        changed = true;
    }
    changed && right.next().is_none()
}

fn turbo_prefer_review(first: &ct2rs::Segment, candidate: &ct2rs::Segment) -> bool {
    let (Some(a), Some(b), Some(ns)) = (
        first.avg_log_probability,
        candidate.avg_log_probability,
        candidate.no_speech_probability,
    ) else {
        return false;
    };
    if !(a.is_finite() && b.is_finite() && b > a + 0.02 && ns < ULTRA_PROFILE.no_speech_threshold)
        || assess_text(
            &candidate.text,
            &ULTRA_PROFILE,
            Some(b.into()),
            Some(ns.into()),
            compression_ratio(&candidate.text),
            true,
        )
        .0
        .is_none()
    {
        return false;
    }
    let left = review_words(&first.text);
    let right = review_words(&candidate.text);
    let n = left.len();
    let m = right.len();
    if n >= 4
        && b > a + 0.04
        && !repeats_phrase(&right, 1)
        && equivalent_boundaries(&first.text, &right)
    {
        return true;
    }
    // No splicing. Keep every existing word in order, require stronger
    // evidence for an entire extra phrase and reject generated loops.
    n >= 3
        && m > n
        && m <= n + 12
        && (m <= n + 3 || b > a + 0.10)
        && common_words(&left, &right) == n
        && !repeats_phrase(&right, 1)
}

// Long turns with a poor score and few words per second are prone to
// losing a speaker. Shift only low-energy context at both edges. Keep
// 30 ms before the first audible sample and 150 ms after the last.
fn recovery_window(samples: &[f32], first: &ct2rs::Segment) -> Option<std::ops::Range<usize>> {
    let words = first.text.split_whitespace().count();
    if !(64_000..=128_000).contains(&samples.len())
        || !(3..=24).contains(&words)
        || words * 6400 > samples.len()
        || !(-1.05..-0.44).contains(&first.avg_log_probability?)
        || !(0.0..0.15).contains(&first.no_speech_probability?)
    {
        return None;
    }
    let audible = |v: &f32| v.abs() > 0.003;
    let start = samples
        .iter()
        .position(audible)?
        .saturating_sub(480)
        .min(4800);
    let end = (samples.iter().rposition(audible)? + 1 + 2400).min(samples.len());
    if start < 640 || end <= start + 48000 || samples.len() - end > 4800 {
        return None;
    }
    // Reject brief isolated sounds and long quiet stretches.
    let active = samples[start..end]
        .as_chunks::<320>()
        .0
        .iter()
        .filter(|chunk| chunk.iter().any(|v| v.abs() > 0.012))
        .count();
    (active * 640 >= end - start).then_some(start..end)
}

fn prefer_recovery(first: &ct2rs::Segment, candidate: &ct2rs::Segment) -> bool {
    let (Some(a), Some(b), Some(ns)) = (
        first.avg_log_probability,
        candidate.avg_log_probability,
        candidate.no_speech_probability,
    ) else {
        return false;
    };
    let old = review_words(&first.text);
    let new = review_words(&candidate.text);
    if !(b.is_finite() && b > a + 0.09 && b > -0.65 && (0.0..0.15).contains(&ns))
        || new.len() < old.len() + 3
        || new.len() > old.len() + 14
        || repeats_phrase(&new, 1)
    {
        return false;
    }
    // Do not change a number, polarity or direction for a better score.
    let protected = |words: &[String]| {
        words
            .iter()
            .filter(|w| {
                w.chars().any(|c| c.is_numeric())
                    || w.ends_with("n't")
                    || matches!(
                        w.as_str(),
                        "not"
                            | "never"
                            | "no"
                            | "none"
                            | "without"
                            | "before"
                            | "after"
                            | "zero"
                            | "one"
                            | "two"
                            | "three"
                            | "four"
                            | "five"
                            | "six"
                            | "seven"
                            | "eight"
                            | "nine"
                            | "ten"
                    )
            })
            .cloned()
            .collect::<Vec<_>>()
    };
    if protected(&old) != protected(&new) {
        return false;
    }
    let shared = common_words(&old, &new);
    if shared == old.len() {
        return true;
    }
    // A masked last word directly before a speaker change may be wrong.
    // Require a strong gain, three matching predecessors and an actual
    // sentence boundary in BOTH results. Preserve the rest in order.
    if shared + 1 != old.len() || b <= a + 0.13 {
        return false;
    }
    let tokens = |text: &str| {
        text.split_whitespace()
            .filter(|w| w.chars().any(char::is_alphanumeric))
            .map(str::to_owned)
            .collect::<Vec<_>>()
    };
    let left = tokens(&first.text);
    let right = tokens(&candidate.text);
    let boundary = |word: &str| {
        word.ends_with(['.', '!', '?'])
            && word
                .trim_end_matches(['.', '!', '?'])
                .bytes()
                .all(|v| v.is_ascii_lowercase())
    };
    (3..old.len()).any(|i| {
        old[..i] == new[..i]
            && old[i] != new[i]
            && boundary(&left[i])
            && boundary(&right[i])
            && common_words(&old[i + 1..], &new[i + 1..]) == old.len() - i - 1
    })
}

// Filter implausibly fast decoder loops. A complete short
// cycle plus another full copy must account for the whole tail. Keep the
// normal confidence checks, and never use this as a second ASR observation.
fn meeting_loop_prefix(text: &str, seconds: f32) -> Option<String> {
    if seconds <= 2.0
        && let Some(prefix) = repeated_preview_prefix(text)
    {
        return Some(prefix);
    }
    if seconds > 4.2 {
        return None;
    }
    let raw: Vec<_> = text.split_whitespace().collect();
    if raw.len() as f32 <= seconds * 6.0 {
        return None;
    }
    let words: Vec<_> = raw
        .iter()
        .map(|w| {
            w.trim_end_matches([',', '.', '?', '!'])
                .to_ascii_lowercase()
        })
        .collect();
    // The model may repeat the noun phrase without its leading article.
    for start in 0..=usize::from(matches!(words.first()?.as_str(), "the" | "a" | "an")) {
        let tail = &words[start..];
        for n in 4..=(tail.len() / 2).min(16) {
            if tail[n..] == tail[..tail.len() - n]
                && tail[..n]
                    .iter()
                    .all(|w| w.chars().any(char::is_alphanumeric))
                && tail[..n]
                    .iter()
                    .collect::<std::collections::HashSet<_>>()
                    .len()
                    >= 4
            {
                return Some(raw[..start + n].join(" ").trim_end_matches(',').to_owned());
            }
        }
    }
    None
}

fn repeated_preview_prefix(text: &str) -> Option<String> {
    let words = review_words(text);
    let original: Vec<_> = text.split_whitespace().collect();
    if original.len() != words.len() {
        return None;
    }
    for width in 3..=(words.len() / 2).min(8) {
        if words[width..] == words[..words.len() - width]
            && words[..width]
                .iter()
                .collect::<std::collections::HashSet<_>>()
                .len()
                >= 3
        {
            return Some(original[..width].join(" ").trim_end_matches(',').to_owned());
        }
    }
    None
}

// A very short preview may append a comma-separated fragment from the
// stock instructions. Withhold it until the independent endpoint pass.
fn preview_echo(text: &str) -> bool {
    let Some((_, suffix)) = text.rsplit_once([',', ';', ':']) else {
        return false;
    };
    let tail = review_words(suffix);
    tail.len() >= 2
        && whisper_text_guard::INITIAL_PROMPT
            .split([',', ';', ':', '.'])
            .any(|phrase| review_words(phrase) == tail)
}

fn unstable_draft(text: &str) -> bool {
    let words = review_words(text);
    repeats_phrase(&words, 3)
        || words.windows(3).any(|w| w[0] == w[1] && w[1] == w[2])
        || words.windows(3).enumerate().any(|(i, phrase)| {
            words[i + 3..]
                .windows(3)
                .take(5)
                .any(|other| other == phrase)
        })
}

fn repeats_phrase(words: &[String], min_width: usize) -> bool {
    (min_width..=words.len() / 2).any(|width| {
        words
            .windows(2 * width)
            .any(|pair| pair[..width] == pair[width..])
    })
}

// Beyond the original 4.2 s paragraph budget, a window can span several
// turns. Stock context can invent connective words or complete the wrong
// speaker's sentence. Use it on previews and for context review of a long
// final, preserving the plain acoustic first pass on those windows.
fn meeting_prompt(prompt: Option<&str>, confirmed_endpoint: bool, samples: usize) -> Option<&str> {
    const PARAGRAPH_SAMPLES: usize = 4200 * 16;
    prompt.filter(|p| {
        !confirmed_endpoint
            || samples <= PARAGRAPH_SAMPLES
            || p.trim() != whisper_text_guard::INITIAL_PROMPT
    })
}

fn needs_review(s: &ct2rs::Segment) -> bool {
    // Reserve the second decoder pass for uncertain multi-word turns.
    // Very weak text is a poor anchor for comparison. Keep the existing
    // no-timestamp retry for rejected speech instead of spending both.
    let Some(avg) = s.avg_log_probability else {
        return false;
    };
    let silence_conflict = s
        .no_speech_probability
        .is_some_and(|ns| ns >= BASE_PROFILE.reject_no_speech_prob);
    (BASE_PROFILE.reject_avg_logprob..-0.55).contains(&avg)
        && (avg >= -0.90 || silence_conflict)
        && s.text.split_whitespace().count() >= 4
}

fn accepted_for_review(s: &ct2rs::Segment) -> bool {
    assess_text(
        &s.text,
        &BASE_PROFILE,
        s.avg_log_probability.map(f64::from),
        s.no_speech_probability.map(f64::from),
        compression_ratio(&s.text),
        true,
    )
    .0
    .is_some()
}

fn review_words(text: &str) -> Vec<String> {
    text.split_whitespace()
        .map(|word| {
            word.trim_matches(|c: char| !c.is_alphanumeric())
                .to_ascii_lowercase()
        })
        .filter(|word| !word.is_empty())
        .collect()
}

// Ordered agreement tolerates a missing word inside a turn. Count each
// occurrence only once, and never splice words from competing hypotheses.
fn common_words(a: &[String], b: &[String]) -> usize {
    let mut row = vec![0; b.len() + 1];
    for left in a {
        let mut prev = 0;
        for (i, right) in b.iter().enumerate() {
            let old = row[i + 1];
            row[i + 1] = if left == right {
                prev + 1
            } else {
                old.max(row[i])
            };
            prev = old;
        }
    }
    row[b.len()]
}

fn prefer_review(first: &ct2rs::Segment, second: &ct2rs::Segment) -> bool {
    let (Some(a), Some(b), Some(ns)) = (
        first.avg_log_probability,
        second.avg_log_probability,
        second.no_speech_probability,
    ) else {
        return false;
    };
    if !b.is_finite()
        || !ns.is_finite()
        || ns >= BASE_PROFILE.no_speech_threshold
        || !accepted_for_review(second)
    {
        return false;
    }
    let original = review_words(&first.text);
    let alternative = review_words(&second.text);
    let n = original.len();
    let m = alternative.len();
    let shared = common_words(&original, &alternative);
    if shared < 3 || shared * 2 < n.min(m) || m > n * 2 + 2 {
        return false;
    }
    if !accepted_for_review(first) {
        return b > a && m * 2 >= n;
    }
    // Preserve the first result when context drops a phrase or simply
    // generates a much longer completion. An isolated contraction is fine.
    if m + 1 < n || m > n + 3 || (m < n && shared == m) {
        return false;
    }
    b > a + 0.02 && shared * 2 >= n.max(m)
}

fn retry_candidate(segment: &ct2rs::Segment) -> bool {
    !segment.text.trim().is_empty()
        && segment
            .no_speech_probability
            .is_some_and(|p| p < BASE_PROFILE.no_speech_threshold)
}

fn decoding_options(beam_size: usize, turbo_utterance: bool) -> WhisperOptions {
    let mut options = WhisperOptions {
        beam_size,
        ..WhisperOptions::default()
    };
    if turbo_utterance {
        // Short Turbo spans can repeat a complete phrase. Prefer the most
        // probable beam without rewarding length. Never trim repeated text
        // after recognition: it may represent real speech.
        options.length_penalty = 0.0;
        options.repetition_penalty = 1.2;
    }
    options
}

fn utterance_frames(samples: usize, padding: usize) -> usize {
    // Use a 10 ms hop and pad to the encoder stride. The first pass uses four seconds.
    // Shorter padding encouraged loops on sub-second Base and Turbo spans.
    (samples.div_ceil(160) + padding)
        .next_multiple_of(2)
        .min(3000)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_preview_detects_a_trailing_instruction_fragment() {
        assert!(preview_echo("I am the marketing, adverbial clauses."));
        assert!(!preview_echo("Let's discuss adverbial clauses."));
        assert!(!preview_echo(
            "I am the marketing, sales and planning lead."
        ));
    }

    #[test]
    fn meeting_onset_recovers_only_an_exact_implausibly_fast_cycle() {
        let clause = "When the call ends, we need to check that";
        let repeated = format!("{clause}. {clause}. When the call");
        assert_eq!(
            meeting_loop_prefix(&repeated, 2.5).as_deref(),
            Some("When the call ends, we need to check that.")
        );
        assert_eq!(meeting_loop_prefix(&repeated, 5.0), None);
        assert_eq!(
            meeting_loop_prefix("We can do this. We can do this.", 2.5),
            None
        );
        assert_eq!(
            meeting_loop_prefix("We can do this. We can do this differently.", 1.3),
            None
        );
        assert_eq!(
            meeting_loop_prefix("The new plan for our new plan for our new plan for", 1.4)
                .as_deref(),
            Some("The new plan for our")
        );
        assert_eq!(
            meeting_loop_prefix("Yes yes yes yes yes yes yes yes", 1.0),
            None
        );
    }

    #[test]
    fn preview_only_compresses_an_unbroken_word_cycle() {
        assert_eq!(
            repeated_preview_prefix("We agree today, we agree today, we").as_deref(),
            Some("We agree today")
        );
        for text in [
            "We agree today.",
            "yes yes yes yes yes yes",
            "go go go go",
            "We agree today, we agree today but",
            "Yes, yes. We agree.",
        ] {
            assert_eq!(repeated_preview_prefix(text), None);
        }
    }

    #[test]
    fn residual_speech_requires_energy_without_echoing_the_boundary() {
        let mut audio = vec![0.02; 64_000];
        assert_eq!(residual_audio(&audio, 2.), Some(32_000));
        assert_eq!(residual_audio(&audio, 3.1), None);
        assert_eq!(residual_audio(&audio, f32::NAN), None);
        audio[48_000..].fill(0.);
        assert_eq!(residual_audio(&audio, 2.), None);
        audio.fill(0.00001);
        assert_eq!(residual_audio(&audio, 2.), None);
        let mut turn = CpuAsrSegment {
            index: 0,
            text: "The editor is here".into(),
            start_seconds: 0.,
            end_seconds: 1.,
            no_speech_probability: Some(0.2),
            avg_log_probability: Some(-0.7),
        };
        assert!(!new_turn("I am the editor.", &turn));
        turn.text = "You're the editor?".into();
        assert!(new_turn("I am the editor.", &turn));
        turn.text = "And we plan".into();
        assert!(!new_turn("The proposal and", &turn));
        turn.text = "We plan".into();
        assert!(!new_turn("The proposal and", &turn));
        turn.text = "We plan to start tomorrow.".into();
        turn.no_speech_probability = Some(0.75);
        assert!(!new_turn("I am the editor.", &turn));
    }

    fn hypothesis(text: &str, avg: f32, ns: f32) -> ct2rs::Segment {
        ct2rs::Segment {
            id: 0,
            start: 0.,
            end: 0.,
            text: text.into(),
            words: None,
            no_speech_probability: Some(ns),
            avg_log_probability: Some(avg),
        }
    }

    #[test]
    fn recovery_keeps_anchors_and_requires_speech_on_a_new_frame_grid() {
        let first = hypothesis("We need the file. Please start now.", -0.62, 0.02);
        let mut samples = vec![0.03; 80000];
        samples[..3200].fill(0.);
        samples[76800..].fill(0.);
        assert_eq!(recovery_window(&samples, &first), Some(2720..79200));
        samples.fill(0.);
        assert_eq!(recovery_window(&samples, &first), None);
        assert!(prefer_recovery(
            &first,
            &hypothesis(
                "We need the files. I agree with you. Please start now.",
                -0.31,
                0.02
            )
        ));
        for alt in [
            "We need the files. I disagree with you. Please stop now.",
            "We need the file. Do not leave. Please start now.",
            "We need the file. Bring 40 copies. Please start now.",
            "We need the file. Ready ready ready. Please start now.",
            "We need the file. Please start now.",
        ] {
            assert!(!prefer_recovery(&first, &hypothesis(alt, -0.31, 0.02)));
        }
    }

    #[test]
    fn preview_loop_guard_preserves_short_repetitions_and_distinct_turns() {
        assert!(unstable_draft("We have the forms, forms, forms."));
        assert!(unstable_draft("Please read the note, um, please read the"));
        assert!(!unstable_draft("Yes, yes. We agree."));
        for text in [
            "Yes, yes.",
            "We agree. We agree.",
            "We agree to meet. We agree to vote.",
        ] {
            assert!(!repeats_phrase(&review_words(text), 3));
        }
        assert!(repeats_phrase(
            &review_words("Next, are we ready? Are we ready?"),
            3
        ));
    }

    #[test]
    fn turbo_reviews_only_uncertain_speech_and_routes_sparse_windows() {
        let mut first = hypothesis("We need a vote.", -0.45, 0.04);
        assert_eq!(
            turbo_review_kind(&first, 64000),
            Some(TurboReview::Coverage)
        );
        assert_eq!(turbo_review_kind(&first, 30000), Some(TurboReview::Context));
        assert_eq!(turbo_review_kind(&first, 16000), None);
        first.avg_log_probability = Some(-0.13);
        assert_eq!(turbo_review_kind(&first, 64000), None);
        first.avg_log_probability = Some(-0.45);
        first.no_speech_probability = Some(0.91);
        assert_eq!(turbo_review_kind(&first, 64000), None);
        assert_eq!(
            turbo_review_kind(&hypothesis("All right", -0.5, 0.01), 64000),
            None
        );
    }

    #[test]
    fn boundary_review_preserves_names_numbers_and_negations() {
        let first = hypothesis("The plan is from NorthPoint in May.", -0.38, 0.01);
        assert!(turbo_prefer_review(
            &first,
            &hypothesis("The plan's from North Point in May.", -0.31, 0.01)
        ));
        for alt in [
            "The plan's from North Point in June.",
            "The plan's not from North Point in May.",
            "The plan's from North Point in May 2.",
            "The plan's from North Po int in May.",
        ] {
            assert!(!turbo_prefer_review(&first, &hypothesis(alt, -0.27, 0.01)));
        }
        assert!(!turbo_prefer_review(
            &first,
            &hypothesis("The plan's from North Point in May.", -0.36, 0.01)
        ));
        assert!(!equivalent_boundaries(
            "I am nowhere near ready",
            &review_words("I'm now here near ready")
        ));
        assert!(equivalent_boundaries(
            "We are ready and I am here",
            &review_words("We're ready and I'm here")
        ));
    }

    #[test]
    fn turbo_review_requires_improved_confidence_and_complete_ordered_agreement() {
        let first = hypothesis("We need a vote.", -0.45, 0.01);
        assert!(turbo_prefer_review(
            &first,
            &hypothesis("We need a final vote.", -0.38, 0.01)
        ));
        assert!(turbo_prefer_review(
            &first,
            &hypothesis("Did you check the count? We need a vote.", -0.26, 0.01)
        ));
        for (text, avg, ns) in [
            ("We need a final vote.", -0.53, 0.01),
            ("Did you check the count? We need a vote.", -0.41, 0.01),
            ("We need a final vote.", -0.21, 0.89),
            ("We need a final vote.", f32::NAN, 0.01),
            ("We need a vote. We need a vote.", -0.2, 0.01),
            ("We need a final count.", -0.2, 0.01),
            ("A vote is what we need.", -0.2, 0.01),
            ("We need a vote.", -0.2, 0.01),
            (
                "We need a vote to find out just how many people will be coming to our meeting next week.",
                -0.2,
                0.01,
            ),
        ] {
            assert!(
                !turbo_prefer_review(&first, &hypothesis(text, avg, ns)),
                "{text}"
            );
        }
    }

    #[test]
    fn meeting_prompt_preserves_custom_input_and_drafts() {
        let original = Some(whisper_text_guard::INITIAL_PROMPT);
        assert_eq!(meeting_prompt(original, true, 67200), original);
        assert_eq!(meeting_prompt(original, true, 67201), None);
        assert_eq!(meeting_prompt(original, false, 96000), original);
        assert_eq!(meeting_prompt(Some("custom"), true, 96000), Some("custom"));
    }

    #[test]
    fn meeting_review_requires_evidence_and_rejects_shortened_or_unrelated_text() {
        let a = hypothesis("I have the notes. Who is going next?", -0.72, 0.20);
        assert!(needs_review(&a));
        assert!(!needs_review(&hypothesis(&a.text, -1.2, 0.3)));
        assert!(!prefer_review(
            &a,
            &hypothesis("I have the notes. Who going next?", -0.32, 0.1)
        ));
        assert!(!prefer_review(
            &a,
            &hypothesis(
                "I have the notes. Who is going next on the list?",
                -0.719,
                0.1
            )
        ));
        assert!(!needs_review(&hypothesis(&a.text, -0.25, 0.1)));
        assert!(prefer_review(
            &a,
            &hypothesis(
                "I have the notes. Who is going next on the list?",
                -0.60,
                0.10
            )
        ));
        for b in [
            hypothesis("Who is going next?", -0.2, 0.05),
            hypothesis(
                "Whole panels of new material completely unrelated to this recording",
                -0.2,
                0.05,
            ),
            hypothesis(
                "I have the notes. Who is going next on the list?",
                -0.55,
                0.92,
            ),
            hypothesis(
                "I have the notes. Who is going next on the list?",
                -1.42,
                0.05,
            ),
            hypothesis(
                "I have the notes. Who is going next next next next next next next next?",
                -0.5,
                0.1,
            ),
        ] {
            assert!(!prefer_review(&a, &b), "{b:?}");
        }
        assert!(prefer_review(
            &hypothesis("We have five people in the room", -0.8, 0.89),
            &hypothesis("Five people in the room", -0.6, 0.22)
        ));
        assert!(!prefer_review(
            &a,
            &hypothesis("I have a short question about the work", -0.23, 0.03)
        ));
    }

    #[test]
    fn short_retry_uses_original_clock_even_if_word_alignment_collapses() {
        let mut s = hypothesis("yes", -0.7, 0.1);
        s.start = 0.42;
        s.end = 0.65;
        remove_leading_pad(&mut s, 0.5);
        assert!((s.start - 0.30).abs() < 0.001);
        assert_eq!(s.end, 0.5);
        s.start = 0.5;
        s.end = 0.5;
        remove_leading_pad(&mut s, 0.75);
        assert_eq!((s.start, s.end), (0., 0.75));
    }

    #[test]
    fn short_turbo_options_do_not_change_beam_or_block_repeated_words() {
        let normal = decoding_options(3, false);
        let turbo = decoding_options(3, true);
        assert_eq!(
            normal.length_penalty,
            WhisperOptions::default().length_penalty
        );
        assert_eq!(
            normal.repetition_penalty,
            WhisperOptions::default().repetition_penalty
        );
        assert_eq!(turbo.beam_size, 3);
        assert_eq!(turbo.no_repeat_ngram_size, 0);
        assert_eq!(turbo.max_length, normal.max_length);
        assert!(turbo.repetition_penalty > normal.repetition_penalty);
    }

    #[test]
    fn utterance_padding_keeps_all_frames_and_the_encoder_stride() {
        for samples in [1, 159, 160, 161, 12_345, 192_000, 447_999, 479_999, 480_000] {
            let frames = utterance_frames(samples, 400);
            assert!(frames.is_multiple_of(2));
            assert!(frames >= samples.div_ceil(160));
            assert!(frames <= 3000);
        }
        assert_eq!(utterance_frames(8192, 400), 452);
        assert_eq!(utterance_frames(16_000, 400), 500);
        assert_eq!(utterance_frames(480_000, 400), 3000);
    }

    #[test]
    fn retry_requires_speech_evidence_and_a_nonempty_hypothesis() {
        let mut candidate = ct2rs::Segment {
            id: 0,
            text: "a partial result".to_owned(),
            start: 0.0,
            end: 1.0,
            words: None,
            avg_log_probability: Some(-1.4),
            no_speech_probability: Some(0.1),
        };
        assert!(retry_candidate(&candidate));
        for score in [
            None,
            Some(f32::NAN),
            Some(BASE_PROFILE.no_speech_threshold),
            Some(0.98),
        ] {
            candidate.no_speech_probability = score;
            assert!(!retry_candidate(&candidate));
        }
        candidate.no_speech_probability = Some(0.1);
        candidate.text = "  ".to_owned();
        assert!(!retry_candidate(&candidate));
    }

    #[test]
    fn invalid_config_is_rejected_before_touching_disk() {
        let missing = std::env::temp_dir().join("livetrans-no-such-cpu-asr-model");
        for config in [
            CpuAsrConfig {
                threads: 0,
                ..CpuAsrConfig::default()
            },
            CpuAsrConfig {
                threads: MAX_THREADS + 1,
                ..CpuAsrConfig::default()
            },
            CpuAsrConfig {
                beam_size: 0,
                ..CpuAsrConfig::default()
            },
        ] {
            let error = match CpuWhisperAsr::load(&missing, config) {
                Err(error) => error,
                Ok(_) => panic!("invalid config unexpectedly loaded a model"),
            };
            assert!(error.to_string().contains("CPU ASR"), "{error:#}");
        }
    }

    #[test]
    fn missing_model_directory_has_actionable_error() {
        let missing = std::env::temp_dir().join("livetrans-no-such-cpu-asr-model");
        let error = match CpuWhisperAsr::load(missing, CpuAsrConfig::default()) {
            Err(error) => error,
            Ok(_) => panic!("missing directory unexpectedly loaded a model"),
        };
        assert!(error.to_string().contains("does not exist"), "{error:#}");
    }
}
