use anyhow::{Context, Result, bail};
use serde_json::Value;

use crate::caption_post::CaptionPostProcessor;
use crate::preferences::CaptionMode;

/// A history/export caption.  The five persisted fields match the original
/// Dart JSON tuple `[start, end, source, language, translation]` byte for byte.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Caption {
    pub start: i64,
    pub end: i64,
    pub source: String,
    pub language: String,
    pub translation: String,
}

impl Caption {
    pub fn new(
        start: i64,
        end: i64,
        source: impl Into<String>,
        language: impl Into<String>,
        translation: impl Into<String>,
    ) -> Self {
        Self {
            start,
            end,
            source: source.into(),
            language: language.into(),
            translation: translation.into(),
        }
    }

    pub fn to_json(&self) -> Value {
        Value::Array(vec![
            Value::from(self.start),
            Value::from(self.end),
            Value::from(self.source.clone()),
            Value::from(self.language.clone()),
            Value::from(self.translation.clone()),
        ])
    }

    pub fn from_json(value: &Value) -> Result<Self> {
        let data = value
            .as_array()
            .context("caption history entry must be a five-element array")?;
        if data.len() != 5 {
            bail!(
                "caption history entry must contain five elements, got {}",
                data.len()
            );
        }
        let number = |index: usize, name: &str| -> Result<i64> {
            data[index]
                .as_i64()
                .with_context(|| format!("caption {name} must be an integer"))
        };
        let text = |index: usize, name: &str| -> Result<String> {
            data[index]
                .as_str()
                .map(str::to_owned)
                .with_context(|| format!("caption {name} must be a string"))
        };
        Ok(Self {
            start: number(0, "start")?,
            end: number(1, "end")?,
            source: text(2, "source")?,
            language: text(3, "language")?,
            translation: text(4, "translation")?,
        })
    }

    /// Export uses the raw persisted transcript, never display-only overlays.
    pub fn raw_text(&self, mode: CaptionMode) -> String {
        let mut parts = Vec::with_capacity(2);
        if mode == CaptionMode::Both && !self.source.is_empty() {
            parts.push(self.source.as_str());
        }
        if !self.translation.is_empty() {
            parts.push(self.translation.as_str());
        }
        parts.join("\n")
    }

    /// Dart `displaySource`: screen-only normalization; the stored caption and
    /// every export keep `source` untouched.
    pub fn display_source(&self) -> String {
        CaptionPostProcessor::display(&self.source, false)
    }

    /// Dart `displayTranslation`: screen-only normalization for Chinese text.
    pub fn display_translation(&self) -> String {
        CaptionPostProcessor::display(&self.translation, true)
    }

    /// Dart `text(CaptionMode)`: display-only source/translation joined by LF,
    /// skipping empty lines (including an empty translation).
    pub fn display_text(&self, mode: CaptionMode) -> String {
        let mut parts = Vec::with_capacity(2);
        if mode == CaptionMode::Both {
            let source = self.display_source();
            if !source.is_empty() {
                parts.push(source);
            }
        }
        let translation = self.display_translation();
        if !translation.is_empty() {
            parts.push(translation);
        }
        parts.join("\n")
    }
}

fn clock(milliseconds: i64) -> String {
    let hours = milliseconds / 3_600_000;
    let minutes = (milliseconds / 60_000).rem_euclid(60);
    let seconds = (milliseconds / 1_000).rem_euclid(60);
    let millis = milliseconds.rem_euclid(1_000);
    format!("{hours:02}:{minutes:02}:{seconds:02},{millis:03}")
}

/// Collapse every run of CR/LF characters to one LF.
fn normalize_line_breaks(text: &str) -> String {
    let mut output = String::with_capacity(text.len());
    let mut in_break = false;
    for character in text.chars() {
        if character == '\r' || character == '\n' {
            if !in_break {
                output.push('\n');
                in_break = true;
            }
        } else {
            in_break = false;
            output.push(character);
        }
    }
    output
}

/// Rust port of Dart `exportCaptions`.  It keeps the same raw/trimming rules,
/// SRT timestamp math and overlapping-cue normalization.  Line endings are LF
/// on every platform.
pub fn export_captions(cues: &[Caption], mode: CaptionMode, srt: bool) -> String {
    let mut output = String::new();
    let mut index = 0_i64;
    let mut cursor = 0_i64;
    for cue in cues {
        let text = cue.raw_text(mode).trim().to_owned();
        if text.is_empty() {
            continue;
        }
        if srt {
            let begin = if cue.start < cursor {
                cursor
            } else {
                cue.start
            };
            cursor = if cue.end <= begin {
                begin.saturating_add(1)
            } else {
                cue.end
            };
            if index > 0 {
                output.push('\n');
            }
            index += 1;
            output.push_str(&index.to_string());
            output.push('\n');
            output.push_str(&format!("{} --> {}\n", clock(begin), clock(cursor)));
        }
        output.push_str(&normalize_line_breaks(&text));
        output.push('\n');
    }
    let target_length = output.trim_end().len();
    output.truncate(target_length);
    output
}
