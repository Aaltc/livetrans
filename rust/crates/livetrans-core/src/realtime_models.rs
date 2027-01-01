//! Rust port of Dart `lib/models/realtime_models.dart` (LocalWhisper phase 3).
//!
//! Pure data models: no Flutter, FFI, file or network dependencies. The Dart
//! `copyWith` helpers are represented by Rust struct-update syntax, which gives
//! the same "replace only the named fields" semantics without boilerplate.
//! `RealtimeResult` and `TranslationStatus` were previously defined as a subset
//! inside `live_captions.rs`; they now live here with every Dart field so the
//! serializer/timestamp contract is available to all hosts.

use serde::Serialize;
use std::fmt;

/// Coarse controller-level realtime page state. The pipeline itself only runs
/// or stops; the controller owns these states.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RealtimeState {
    #[default]
    Idle,
    LoadingModel,
    Ready,
    Listening,
    Processing,
    Paused,
    Stopping,
    Error,
}

impl RealtimeState {
    /// All states in Dart enum order.
    pub const ALL: [Self; 8] = [
        Self::Idle,
        Self::LoadingModel,
        Self::Ready,
        Self::Listening,
        Self::Processing,
        Self::Paused,
        Self::Stopping,
        Self::Error,
    ];
}

/// State of translating one final caption. Recognition text never rolls back;
/// the translation is appended to the same result id in the background.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TranslationStatus {
    /// Translation was not requested for this session.
    #[default]
    Idle,
    /// Queued for the bounded CPU translation worker.
    Pending,
    /// Translation was safely written back to the final result.
    Translated,
    /// The engine errored or timed out; the source text is still complete.
    Failed,
    /// The queue was full or the session stopped before completion.
    Skipped,
}

/// Realtime pipeline configuration (Dart `RealtimeConfig`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RealtimeConfig {
    /// Speech window / forced chunk length in seconds, range 2..=15.
    pub window_seconds: f64,
    /// Base incremental recognition interval in seconds, range 0.5..=5.
    pub update_interval_seconds: f64,
    /// Overlap between adjacent chunks in seconds, range 0..=5 and strictly
    /// less than `window_seconds`.
    pub overlap_seconds: f64,
    /// Hard cap on one chunk in seconds, range 2..=15.
    pub max_segment_seconds: f64,
    /// Whether VAD segmentation is enabled; `false` uses fixed windows.
    pub vad_enabled: bool,
    /// VAD speech start threshold, range 0.1..=0.9.
    pub vad_threshold: f64,
    /// Shortest speech in milliseconds (50..=2000); shorter fragments do not
    /// trigger inference.
    pub vad_min_speech_ms: i64,
    /// Silence required to end speech in milliseconds (100..=3000).
    pub vad_min_silence_ms: i64,
    /// Padding kept before speech start / after speech end in milliseconds
    /// (0..=1000).
    pub vad_speech_pad_ms: i64,
}

impl RealtimeConfig {
    /// Defaults: 5 s window, 2 s update interval, 1 s overlap, 15 s max segment,
    /// VAD enabled with a 0.5 threshold.
    pub const fn new() -> Self {
        Self {
            window_seconds: 5.0,
            update_interval_seconds: 2.0,
            overlap_seconds: 1.0,
            max_segment_seconds: 15.0,
            vad_enabled: true,
            vad_threshold: 0.5,
            vad_min_speech_ms: 250,
            vad_min_silence_ms: 500,
            vad_speech_pad_ms: 200,
        }
    }

    /// Dart `RealtimeConfig.defaults`.
    pub const DEFAULTS: Self = Self::new();

    /// Effective window in seconds: `min(windowSeconds, maxSegmentSeconds)`.
    pub fn effective_window_seconds(&self) -> f64 {
        if self.window_seconds < self.max_segment_seconds {
            self.window_seconds
        } else {
            self.max_segment_seconds
        }
    }

    /// Validate the configuration; an empty vector means valid. The error
    /// strings and their order follow the Dart implementation.
    pub fn validate(&self) -> Vec<String> {
        let mut errors = Vec::new();
        if !in_range(self.window_seconds, 2.0, 15.0) {
            errors.push(format!(
                "windowSeconds 必须在 2..15 之间（当前 {}）",
                self.window_seconds
            ));
        }
        if !in_range(self.update_interval_seconds, 0.5, 5.0) {
            errors.push(format!(
                "updateIntervalSeconds 必须在 0.5..5 之间（当前 {}）",
                self.update_interval_seconds
            ));
        }
        if !in_range(self.overlap_seconds, 0.0, 5.0) {
            errors.push(format!(
                "overlapSeconds 必须在 0..5 之间（当前 {}）",
                self.overlap_seconds
            ));
        }
        if is_finite(self.overlap_seconds)
            && is_finite(self.window_seconds)
            && self.overlap_seconds >= self.window_seconds
        {
            errors.push(format!(
                "overlapSeconds 必须小于 windowSeconds（当前 {} >= {}）",
                self.overlap_seconds, self.window_seconds
            ));
        }
        if !in_range(self.max_segment_seconds, 2.0, 15.0) {
            errors.push(format!(
                "maxSegmentSeconds 必须在 2..15 之间（当前 {}）",
                self.max_segment_seconds
            ));
        }
        if !in_range(self.vad_threshold, 0.1, 0.9) {
            errors.push(format!(
                "vadThreshold 必须在 0.1..0.9 之间（当前 {}）",
                self.vad_threshold
            ));
        }
        if !(50..=2000).contains(&self.vad_min_speech_ms) {
            errors.push(format!(
                "vadMinSpeechMs 必须在 50..2000 之间（当前 {}）",
                self.vad_min_speech_ms
            ));
        }
        if !(100..=3000).contains(&self.vad_min_silence_ms) {
            errors.push(format!(
                "vadMinSilenceMs 必须在 100..3000 之间（当前 {}）",
                self.vad_min_silence_ms
            ));
        }
        if !(0..=1000).contains(&self.vad_speech_pad_ms) {
            errors.push(format!(
                "vadSpeechPadMs 必须在 0..1000 之间（当前 {}）",
                self.vad_speech_pad_ms
            ));
        }
        errors
    }
}

impl Default for RealtimeConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Display for RealtimeConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "RealtimeConfig(window={}s, interval={}s, overlap={}s, maxSegment={}s, vad={}, threshold={}, minSpeech={}ms, minSilence={}ms, pad={}ms)",
            dart_number(self.window_seconds),
            dart_number(self.update_interval_seconds),
            dart_number(self.overlap_seconds),
            dart_number(self.max_segment_seconds),
            self.vad_enabled,
            dart_number(self.vad_threshold),
            self.vad_min_speech_ms,
            self.vad_min_silence_ms,
            self.vad_speech_pad_ms
        )
    }
}

/// One realtime recognition result (Partial or Final).
///
/// `start_ms`/`end_ms` are always the audio window's positions on the capture
/// timeline in milliseconds, even if text deduplication kept only the tail of
/// the window. `text` is deduplicated text; a final result is never empty.
#[derive(Debug, Clone, PartialEq)]
pub struct RealtimeResult {
    /// Chunk-unique id, e.g. `rt-1`; a partial and its final share the id.
    pub id: String,
    pub text: String,
    /// Simplified Chinese translation, empty until translation completes.
    pub translation: String,
    pub translation_status: TranslationStatus,
    pub start_ms: i64,
    pub end_ms: i64,
    /// Fixed English recognition; kept for snapshot/export compatibility.
    pub language_code: String,
    pub is_final: bool,
    pub segment_count: i64,
    pub audio_ms: i64,
    pub elapsed_ms: i64,
    pub avg_log_prob: Option<f64>,
    pub no_speech_prob: Option<f64>,
    pub speaker_id: Option<i64>,
}

impl Default for RealtimeResult {
    fn default() -> Self {
        Self {
            id: String::new(),
            text: String::new(),
            translation: String::new(),
            translation_status: TranslationStatus::Idle,
            start_ms: 0,
            end_ms: 0,
            language_code: "en".to_owned(),
            is_final: false,
            segment_count: 0,
            audio_ms: 0,
            elapsed_ms: 0,
            avg_log_prob: None,
            no_speech_prob: None,
            speaker_id: None,
        }
    }
}

impl RealtimeResult {
    /// Partial-shaped convenience constructor (Dart tests' `_result`).
    pub fn new(id: impl Into<String>, text: impl Into<String>, start_ms: i64, end_ms: i64) -> Self {
        Self {
            id: id.into(),
            text: text.into(),
            start_ms,
            end_ms,
            ..Self::default()
        }
    }

    /// Convenience constructor for a final result (Dart tests' `_finalResult`).
    pub fn final_result(
        id: impl Into<String>,
        text: impl Into<String>,
        translation_status: TranslationStatus,
        translation: impl Into<String>,
        start_ms: i64,
        end_ms: i64,
    ) -> Self {
        Self {
            id: id.into(),
            text: text.into(),
            translation: translation.into(),
            translation_status,
            start_ms,
            end_ms,
            is_final: true,
            ..Self::default()
        }
    }

    /// Display timestamp `mm:ss.S–mm:ss.S` (U+2013 en dash).
    pub fn timestamp_label(&self) -> String {
        format!(
            "{}\u{2013}{}",
            Self::format_timestamp_ms(self.start_ms),
            Self::format_timestamp_ms(self.end_ms)
        )
    }

    /// Format milliseconds as `mm:ss.S`, rounding to the nearest tenth.
    /// Negative values are clamped to zero.
    pub fn format_timestamp_ms(ms: i64) -> String {
        let safe = ms.max(0);
        let total_tenths = (safe + 50) / 100;
        let minutes = total_tenths / 600;
        let seconds = (total_tenths % 600) / 10;
        let tenths = total_tenths % 10;
        format!("{minutes:02}:{seconds:02}.{tenths}")
    }
}

impl fmt::Display for RealtimeResult {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "RealtimeResult({}, {}, {}..{} ms, lang={}, text=\"{}\", translation=\"{}\")",
            self.id,
            if self.is_final { "final" } else { "partial" },
            self.start_ms,
            self.end_ms,
            self.language_code,
            self.text,
            self.translation
        )
    }
}

/// Immutable snapshot of realtime pipeline statistics (Dart `RealtimeStats`).
///
/// Field meanings follow the Dart doc comments: `captured_ms` is derived from
/// received frame samples (excluding gaps/pauses), `finalized_audio_ms` is the
/// non-overlapping union of completed final windows, and the rate fields are
/// `lastInferenceMs / lastWindowAudioMs`, `totalInferenceMs / processed window
/// audio` and `totalInferenceMs / capturedMs` respectively.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RealtimeStats {
    pub captured_ms: i64,
    pub finalized_audio_ms: i64,
    pub backlog_ms: i64,
    pub buffer_ms: i64,
    pub dropped_audio_ms: i64,
    pub discontinuity_count: i64,
    pub inference_count: i64,
    pub final_count: i64,
    pub partial_count: i64,
    pub skipped_incremental: i64,
    pub pending_final_tasks: i64,
    pub pending_incremental_tasks: i64,
    pub is_inferencing: bool,
    pub last_inference_ms: i64,
    pub last_window_audio_ms: i64,
    pub last_rtf: f64,
    pub average_rtf: f64,
    pub effective_rtf: f64,
    pub total_inference_ms: i64,
    pub throttle_factor: f64,
}

impl Default for RealtimeStats {
    fn default() -> Self {
        Self {
            captured_ms: 0,
            finalized_audio_ms: 0,
            backlog_ms: 0,
            buffer_ms: 0,
            dropped_audio_ms: 0,
            discontinuity_count: 0,
            inference_count: 0,
            final_count: 0,
            partial_count: 0,
            skipped_incremental: 0,
            pending_final_tasks: 0,
            pending_incremental_tasks: 0,
            is_inferencing: false,
            last_inference_ms: 0,
            last_window_audio_ms: 0,
            last_rtf: 0.0,
            average_rtf: 0.0,
            effective_rtf: 0.0,
            total_inference_ms: 0,
            throttle_factor: 1.0,
        }
    }
}

impl RealtimeStats {
    /// Dart `isThrottled`: `throttleFactor > 1 + 1e-9`.
    pub fn is_throttled(&self) -> bool {
        self.throttle_factor > 1.0 + 1e-9
    }

    /// Dart `hasPendingWork`: inference active or queued final/incremental work.
    pub fn has_pending_work(&self) -> bool {
        self.is_inferencing || self.pending_final_tasks > 0 || self.pending_incremental_tasks > 0
    }
}

impl fmt::Display for RealtimeStats {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "RealtimeStats(captured={}ms, finalized={}ms, backlog={}ms, buffer={}ms, dropped={}ms, disc={}, inf={}, final={}, partial={}, skipped={}, pendingFinal={}, pendingInc={}, inflight={}, totalInf={}ms, lastRtf={:.2}, avgRtf={:.2}, effRtf={:.2}, throttle={})",
            self.captured_ms,
            self.finalized_audio_ms,
            self.backlog_ms,
            self.buffer_ms,
            self.dropped_audio_ms,
            self.discontinuity_count,
            self.inference_count,
            self.final_count,
            self.partial_count,
            self.skipped_incremental,
            self.pending_final_tasks,
            self.pending_incremental_tasks,
            self.is_inferencing,
            self.total_inference_ms,
            self.last_rtf,
            self.average_rtf,
            self.effective_rtf,
            dart_number(self.throttle_factor)
        )
    }
}

fn is_finite(value: f64) -> bool {
    !value.is_nan() && value.is_finite()
}

fn in_range(value: f64, min: f64, max: f64) -> bool {
    is_finite(value) && value >= min && value <= max
}

/// Dart's `double.toString()` prints an integral double with a trailing `.0`.
fn dart_number(value: f64) -> String {
    if value.is_finite() && value.fract() == 0.0 {
        format!("{value:.1}")
    } else {
        format!("{value}")
    }
}
