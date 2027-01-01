//! Legacy single-window transcription result types and the Python worker's
//! `EngineInfo` snapshot (`lib/models/transcription_result.dart` and
//! `lib/models/engine_info.dart`).
//!
//! These mirror the data contract used by the original file transcription
//! path; the Rust streaming pipeline has its own `StreamingUpdate` types.

use std::fmt;
use std::time::Duration;

/// One Whisper segment with timestamps relative to the supplied PCM window.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TranscriptionSegment {
    pub start_ms: i64,
    pub end_ms: i64,
    pub text: String,
}

impl TranscriptionSegment {
    pub fn new(start_ms: i64, end_ms: i64, text: impl Into<String>) -> Self {
        Self {
            start_ms,
            end_ms,
            text: text.into(),
        }
    }
}

/// Result of transcribing one PCM window or file.
///
/// Field meanings follow `lw_transcribe_result` in
/// `native/include/localwhisper.h`; unknown quality scores stay `None` rather
/// than being replaced with a certainty value.
#[derive(Debug, Clone, PartialEq)]
pub struct TranscriptionResult {
    pub text: String,
    pub language_code: String,
    pub segment_count: usize,
    pub segments: Vec<TranscriptionSegment>,
    pub audio_duration: Duration,
    pub elapsed: Duration,
    pub cancelled: bool,
    pub avg_log_prob: Option<f64>,
    pub no_speech_prob: Option<f64>,
}

impl Default for TranscriptionResult {
    fn default() -> Self {
        Self {
            text: String::new(),
            language_code: String::new(),
            segment_count: 0,
            segments: Vec::new(),
            audio_duration: Duration::ZERO,
            elapsed: Duration::ZERO,
            cancelled: false,
            avg_log_prob: None,
            no_speech_prob: None,
        }
    }
}

impl TranscriptionResult {
    /// Construct the Dart `const TranscriptionResult(text: ...)` equivalent;
    /// every other field keeps its default.
    pub fn new(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            ..Self::default()
        }
    }

    pub fn is_empty(&self) -> bool {
        self.text.trim().is_empty()
    }

    /// Recognition is fixed to English, so the display language is always
    /// English regardless of `language_code`.
    pub fn language_label(&self) -> &'static str {
        "英语"
    }
}

/// Dart's `Duration.toString()` shape (`0:00:01.500000`).
fn dart_duration_string(duration: Duration) -> String {
    let micros = duration.as_micros();
    let hours = micros / 3_600_000_000;
    let minutes = (micros / 60_000_000) % 60;
    let seconds = (micros / 1_000_000) % 60;
    let subsecond = micros % 1_000_000;
    format!("{hours}:{minutes:02}:{seconds:02}.{subsecond:06}")
}

impl fmt::Display for TranscriptionResult {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Dart String.length counts UTF-16 code units, not scalar values.
        let text_units = self.text.encode_utf16().count();
        write!(
            formatter,
            "TranscriptionResult(text: {text_units} chars, language: {}, segments: {}, audio: {}, elapsed: {}, cancelled: {})",
            self.language_code,
            self.segment_count,
            dart_duration_string(self.audio_duration),
            dart_duration_string(self.elapsed),
            self.cancelled
        )
    }
}

/// Version and runtime information reported by the original transcription
/// worker (`lib/models/engine_info.dart`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineInfo {
    pub version: String,
    pub runtime: String,
    pub script_path: String,
}

impl EngineInfo {
    pub fn new(
        version: impl Into<String>,
        runtime: impl Into<String>,
        script_path: impl Into<String>,
    ) -> Self {
        Self {
            version: version.into(),
            runtime: runtime.into(),
            script_path: script_path.into(),
        }
    }
}

impl fmt::Display for EngineInfo {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "EngineInfo(version: {}, runtime: {}, script: {})",
            self.version, self.runtime, self.script_path
        )
    }
}
