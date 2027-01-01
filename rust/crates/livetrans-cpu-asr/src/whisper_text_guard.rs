//! Rust port of the original Flutter worker's `assets/whisper_text_guard.py`.
//!
//! The guard only filters or tidies text produced by Whisper. It never
//! rewrites meaning and never invents a replacement sentence. The Python
//! implementation is intentionally independent from the inference backend so
//! its policy can be checked without loading a model; this module follows the
//! same boundary.

use std::io::Write;
use std::path::Path;

use anyhow::{Result, bail};
use flate2::Compression;
use flate2::write::ZlibEncoder;

/// Shared built-in prompt for both supported English Whisper models.
pub const INITIAL_PROMPT: &str = concat!(
    "English speech transcription with accurate spelling, proper capitalization, ",
    "natural punctuation, and complete, coherent sentences. Preserve grammatical ",
    "structures, relative clauses, adverbial clauses, fixed expressions, and ",
    "meaningful phrases. Use natural sentence boundaries and maintain contextual ",
    "continuity. Accurately transcribe spoken English without adding unrelated, ",
    "inferred, or invented content."
);

/// Per-model decoding and confidence thresholds from the original policy.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ModelProfile {
    pub name: &'static str,
    pub beam_size: usize,
    pub best_of: usize,
    pub patience: f32,
    pub length_penalty: f32,
    pub repetition_penalty: f32,
    pub no_repeat_ngram_size: usize,
    pub compression_ratio_threshold: f32,
    pub log_prob_threshold: f32,
    pub no_speech_threshold: f32,
    pub hallucination_silence_threshold: f32,
    pub reject_avg_logprob: f32,
    pub confident_avg_logprob: f32,
    pub reject_no_speech_prob: f32,
    pub blacklist_no_speech_prob: f32,
    pub blacklist_avg_logprob: f32,
}

pub const BASE_PROFILE: ModelProfile = ModelProfile {
    name: "base",
    beam_size: 5,
    best_of: 5,
    patience: 1.0,
    length_penalty: 1.0,
    repetition_penalty: 1.10,
    no_repeat_ngram_size: 3,
    compression_ratio_threshold: 2.0,
    log_prob_threshold: -1.0,
    no_speech_threshold: 0.55,
    hallucination_silence_threshold: 0.35,
    reject_avg_logprob: -1.10,
    confident_avg_logprob: -0.45,
    reject_no_speech_prob: 0.72,
    blacklist_no_speech_prob: 0.38,
    blacklist_avg_logprob: -0.55,
};

pub const ULTRA_PROFILE: ModelProfile = ModelProfile {
    name: "ultra",
    beam_size: 5,
    best_of: 5,
    patience: 1.0,
    length_penalty: 1.05,
    repetition_penalty: 1.05,
    no_repeat_ngram_size: 3,
    compression_ratio_threshold: 2.3,
    log_prob_threshold: -1.1,
    no_speech_threshold: 0.60,
    hallucination_silence_threshold: 0.45,
    reject_avg_logprob: -1.20,
    confident_avg_logprob: -0.50,
    reject_no_speech_prob: 0.82,
    blacklist_no_speech_prob: 0.42,
    blacklist_avg_logprob: -0.65,
};

/// Resolves one of the two official model directory names to its profile.
///
/// Unknown folders are never treated as a third downloadable model.
pub fn profile_for_model(model_dir: impl AsRef<Path>) -> Result<ModelProfile> {
    let model_dir = model_dir.as_ref();
    let name = model_dir
        .file_name()
        .and_then(|part| part.to_str())
        .unwrap_or_default()
        .to_lowercase();
    if name == "faster-whisper-large-v3-turbo" || name == "ultra" {
        return Ok(ULTRA_PROFILE);
    }
    if name == "faster-whisper-base" || name == "base" {
        return Ok(BASE_PROFILE);
    }
    bail!("不支持的 Whisper 模型：{name}")
}

/// Known stock Whisper hallucinations. Membership alone never deletes text.
pub const BLACKLIST: &[&str] = &[
    "thank you",
    "thanks for watching",
    "thank you very much",
    "thank you for watching",
    "thanks for watching and see you next time",
    "please subscribe",
    "please like and subscribe",
    "like and subscribe",
    "see you next time",
    "see you in the next video",
    "subtitles by",
    "transcribed by",
    "amara.org",
    "www.youtube.com",
];

const EMPHATIC_WORDS: &[&str] = &[
    "no", "yes", "yeah", "please", "wait", "stop", "go", "come", "very", "really", "oh", "hey",
    "wow", "ha", "thank",
];

fn translate_apostrophes(text: &str) -> String {
    text.chars()
        .map(|ch| match ch {
            '\u{2019}' | '\u{2018}' | '\u{02bc}' => '\'',
            _ => ch,
        })
        .collect()
}

fn collapse_space(text: &str) -> String {
    text.replace('\u{00a0}', " ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn words(text: &str) -> Vec<String> {
    let translated = translate_apostrophes(text).to_lowercase();
    let chars: Vec<char> = translated.chars().collect();
    let mut result = Vec::new();
    let mut index = 0;
    while index < chars.len() {
        if chars[index].is_ascii_alphanumeric() {
            let mut word = String::new();
            while index < chars.len() {
                let current = chars[index];
                let apostrophe_inside = current == '\''
                    && index + 1 < chars.len()
                    && chars[index + 1].is_ascii_alphanumeric();
                if current.is_ascii_alphanumeric() || apostrophe_inside {
                    word.push(current);
                    index += 1;
                } else {
                    break;
                }
            }
            result.push(word);
        } else {
            index += 1;
        }
    }
    result
}

fn normal(text: &str) -> String {
    words(text).join(" ")
}

fn prompt_echo(text: &str) -> bool {
    let text_words = words(text);
    if text_words.is_empty() {
        return false;
    }
    let prompt_words = words(INITIAL_PROMPT);
    let mut previous = vec![0usize; prompt_words.len() + 1];
    let mut longest = 0usize;
    for word in &text_words {
        let mut current = vec![0usize; prompt_words.len() + 1];
        for (index, prompt_word) in prompt_words.iter().enumerate() {
            if word == prompt_word {
                current[index + 1] = previous[index] + 1;
                longest = longest.max(current[index + 1]);
            }
        }
        previous = current;
    }
    if longest < 6 {
        return false;
    }
    if longest == text_words.len() {
        return true;
    }
    if text_words[..longest] == prompt_words[..longest] {
        return true;
    }
    longest >= 10 && longest * 5 >= text_words.len() * 3
}

fn blacklist_hits(text: &str) -> usize {
    let normalized = normal(text);
    if normalized.is_empty() {
        return 0;
    }
    if BLACKLIST.contains(&normalized.as_str()) {
        return 1;
    }
    let tokens: Vec<&str> = normalized.split(' ').collect();
    let mut hits = 0;
    for phrase in BLACKLIST {
        let pattern: Vec<&str> = phrase.split(' ').collect();
        let mut index = 0;
        while index + pattern.len() <= tokens.len() {
            if tokens[index..index + pattern.len()] == pattern[..] {
                hits += 1;
                index += pattern.len();
            } else {
                index += 1;
            }
        }
    }
    hits
}

fn split_sentences(text: &str) -> Vec<String> {
    let chars: Vec<char> = translate_apostrophes(text).chars().collect();
    let mut sentences = Vec::new();
    let mut start = 0usize;
    let mut index = 0usize;
    while index < chars.len() {
        if !matches!(chars[index], '.' | '!' | '?' | '…') {
            index += 1;
            continue;
        }
        let mut end = index + 1;
        while end < chars.len() && matches!(chars[end], '.' | '!' | '?' | '…') {
            end += 1;
        }
        let mut next = end;
        while next < chars.len() && chars[next].is_whitespace() {
            next += 1;
        }
        if next > end || end == chars.len() {
            let part: String = chars[start..index].iter().collect();
            let normalized = normal(&part);
            if !normalized.is_empty() {
                sentences.push(normalized);
            }
            start = next;
            index = next;
        } else {
            index = end;
        }
    }
    if start < chars.len() {
        let part: String = chars[start..].iter().collect();
        let normalized = normal(&part);
        if !normalized.is_empty() {
            sentences.push(normalized);
        }
    }
    sentences
}

fn is_emphatic(word: &str) -> bool {
    EMPHATIC_WORDS.contains(&word)
}

fn loop_reason(text: &str, uncertain: bool) -> Option<&'static str> {
    let text_words = words(text);
    if text_words.is_empty() {
        return Some("无意义字符");
    }
    let mut run = 1usize;
    for pair in text_words.windows(2) {
        if pair[1] == pair[0] {
            run += 1;
            if run >= 4 && (run >= 6 || uncertain || !is_emphatic(&pair[1])) {
                return Some("重复单词");
            }
        } else {
            run = 1;
        }
    }
    let size = text_words.len();
    for width in 2..=(size / 3).min(11) {
        for start in 0..=size - width * 3 {
            let phrase = &text_words[start..start + width];
            if text_words[start + width..start + 2 * width] == *phrase
                && text_words[start + 2 * width..start + 3 * width] == *phrase
            {
                return Some("循环短语");
            }
        }
    }
    let sentences = split_sentences(text);
    for pair in sentences.windows(2) {
        if pair[0] == pair[1] && pair[1].split(' ').count() >= 4 {
            return Some("重复句子");
        }
    }
    let letters = text.chars().filter(|ch| ch.is_alphanumeric()).count();
    let visible = text.chars().filter(|ch| !ch.is_whitespace()).count();
    if visible == 0 || letters == 0 {
        return Some("无意义标点");
    }
    if visible >= 4 && letters * 3 < visible {
        return Some("异常标点");
    }
    if has_stretched_letter(text) {
        return Some("无意义字符");
    }
    None
}

fn has_stretched_letter(text: &str) -> bool {
    let mut previous = None;
    let mut run = 0usize;
    for ch in text.chars() {
        if ch.is_ascii_alphabetic() {
            let lowered = ch.to_ascii_lowercase();
            if previous == Some(lowered) {
                run += 1;
            } else {
                previous = Some(lowered);
                run = 1;
            }
            if run >= 8 {
                return true;
            }
        } else {
            previous = None;
            run = 0;
        }
    }
    false
}

fn clean_surface(text: &str) -> String {
    let translated = translate_apostrophes(text);
    let collapsed = collapse_space(&translated);
    let mut tightened = String::with_capacity(collapsed.len());
    for ch in collapsed.chars() {
        if matches!(ch, ',' | '.' | ';' | ':' | '!' | '?') {
            while tightened.ends_with(' ') {
                tightened.pop();
            }
        }
        tightened.push(ch);
    }
    let chars: Vec<char> = tightened.chars().collect();
    let mut cleaned = String::with_capacity(tightened.len());
    let mut index = 0;
    while index < chars.len() {
        let ch = chars[index];
        if matches!(ch, ',' | ';' | ':') {
            cleaned.push(ch);
            index += 1;
            while index < chars.len() && chars[index] == ch {
                index += 1;
            }
        } else if matches!(ch, '.' | '!' | '?') {
            let start = index;
            index += 1;
            while index < chars.len() && chars[index] == ch {
                index += 1;
            }
            let count = index - start;
            cleaned.push(ch);
            if count < 3 {
                for _ in 1..count {
                    cleaned.push(ch);
                }
            }
        } else {
            cleaned.push(ch);
            index += 1;
        }
    }
    cleaned.trim().to_string()
}

fn is_latin_alphabetic(ch: char) -> bool {
    ch.is_ascii_alphabetic()
        || matches!(
            ch as u32,
            0x00c0..=0x02af
                | 0x1d00..=0x1dbf
                | 0x1e00..=0x1eff
                | 0x2071
                | 0x207f
                | 0x2090..=0x209c
                | 0x2102
                | 0x2107
                | 0x210a..=0x2113
                | 0x2115
                | 0x2119..=0x211d
                | 0x2124
                | 0x2126
                | 0x2128
                | 0x212a..=0x212d
                | 0x212f..=0x2139
                | 0x213c..=0x213f
                | 0x2145..=0x2149
                | 0x214e
                | 0x2c60..=0x2c7f
                | 0xa722..=0xa7ff
                | 0xab30..=0xab6f
                | 0xfb00..=0xfb06
                | 0xff21..=0xff3a
                | 0xff41..=0xff5a
        )
}

fn has_non_latin_letters(text: &str) -> bool {
    text.chars()
        .any(|ch| ch.is_alphabetic() && !is_latin_alphabetic(ch))
}

fn confidence_ok(
    profile: &ModelProfile,
    avg_logprob: Option<f64>,
    no_speech_prob: Option<f64>,
    compression_ratio: Option<f64>,
) -> (bool, Option<&'static str>) {
    if let Some(ratio) = compression_ratio
        && ratio > f64::from(profile.compression_ratio_threshold)
    {
        return (false, Some("压缩比异常"));
    }
    if let Some(logprob) = avg_logprob
        && logprob < f64::from(profile.reject_avg_logprob)
    {
        return (false, Some("识别置信度过低"));
    }
    if let Some(no_speech) = no_speech_prob
        && no_speech >= f64::from(profile.reject_no_speech_prob)
        && avg_logprob
            .map(|value| value < f64::from(profile.confident_avg_logprob))
            .unwrap_or(true)
    {
        return (false, Some("静音概率过高"));
    }
    (true, None)
}

fn finite(value: Option<f64>) -> Option<f64> {
    value.filter(|value| value.is_finite())
}

/// The input `faster-whisper` computes for its compression-ratio gate:
/// UTF-8 length divided by the length of its default-level zlib stream.
pub fn compression_ratio(text: &str) -> Option<f64> {
    let bytes = text.as_bytes();
    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
    encoder.write_all(bytes).ok()?;
    let compressed = encoder.finish().ok()?;
    Some(bytes.len() as f64 / compressed.len() as f64)
}

/// Assesses one Whisper segment; `None` text plus a reason means rejection.
pub fn assess_text(
    text: &str,
    profile: &ModelProfile,
    avg_logprob: Option<f64>,
    no_speech_prob: Option<f64>,
    compression_ratio: Option<f64>,
    speech_active: bool,
) -> (Option<String>, Option<&'static str>) {
    let avg_logprob = finite(avg_logprob);
    let no_speech_prob = finite(no_speech_prob);
    let compression_ratio = finite(compression_ratio);
    if !speech_active {
        return (None, Some("VAD 未检测到有效语音"));
    }
    let cleaned = clean_surface(text);
    if cleaned.is_empty() {
        return (None, Some("空文本"));
    }
    if has_non_latin_letters(&cleaned) {
        return (None, Some("非英语文本"));
    }
    if prompt_echo(&cleaned) {
        return (None, Some("提示词回显"));
    }
    let uncertain = avg_logprob
        .map(|value| value < f64::from(profile.confident_avg_logprob))
        .unwrap_or(false)
        || no_speech_prob
            .map(|value| value >= f64::from(profile.blacklist_no_speech_prob))
            .unwrap_or(false)
        || compression_ratio
            .map(|value| value > f64::from(profile.compression_ratio_threshold))
            .unwrap_or(false);
    if let Some(reason) = loop_reason(&cleaned, uncertain) {
        return (None, Some(reason));
    }
    let hits = blacklist_hits(&cleaned);
    if hits > 0 {
        let low_no_speech = no_speech_prob
            .map(|value| value >= f64::from(profile.blacklist_no_speech_prob))
            .unwrap_or(false);
        let weak = avg_logprob
            .map(|value| value <= f64::from(profile.blacklist_avg_logprob))
            .unwrap_or(false);
        if hits >= 2 || low_no_speech || weak {
            return (None, Some("常见静音幻觉"));
        }
    }
    let (ok, reason) = confidence_ok(profile, avg_logprob, no_speech_prob, compression_ratio);
    if !ok {
        return (None, reason);
    }
    (Some(cleaned), None)
}

#[derive(Clone, Debug, PartialEq)]
pub struct GuardSegment {
    pub text: String,
    pub avg_logprob: Option<f64>,
    pub no_speech_prob: Option<f64>,
    pub compression_ratio: Option<f64>,
}

impl GuardSegment {
    pub fn text_only(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            avg_logprob: None,
            no_speech_prob: None,
            compression_ratio: None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DroppedSegment {
    pub text: String,
    pub reason: String,
}

/// Stateless-policy adapter with a small per-utterance diagnostics record.
#[derive(Clone, Debug)]
pub struct WhisperGuard {
    pub profile: ModelProfile,
    last_dropped: Vec<DroppedSegment>,
}

impl WhisperGuard {
    pub fn new(profile: ModelProfile) -> Self {
        Self {
            profile,
            last_dropped: Vec::new(),
        }
    }

    pub fn reset(&mut self) {
        self.last_dropped.clear();
    }

    pub fn last_dropped(&self) -> &[DroppedSegment] {
        &self.last_dropped
    }

    pub fn filter_segments(
        &mut self,
        segments: &[GuardSegment],
        speech_active: bool,
    ) -> Vec<GuardSegment> {
        let mut accepted = Vec::new();
        self.last_dropped.clear();
        for raw in segments {
            let (result, reason) = assess_text(
                &raw.text,
                &self.profile,
                raw.avg_logprob,
                raw.no_speech_prob,
                raw.compression_ratio,
                speech_active,
            );
            match result {
                Some(text) => {
                    let mut item = raw.clone();
                    item.text = text;
                    accepted.push(item);
                }
                None => self.last_dropped.push(DroppedSegment {
                    text: raw.text.clone(),
                    reason: reason.unwrap_or("过滤").to_owned(),
                }),
            }
        }
        accepted
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn guard_text(text: &str, profile: &ModelProfile) -> (Option<String>, Option<&'static str>) {
        assess_text(text, profile, Some(-0.1), Some(0.05), None, true)
    }

    #[test]
    fn prompt_and_profiles_match_the_original_policy() {
        assert!(INITIAL_PROMPT.starts_with("English speech transcription with accurate spelling"));
        assert!(!INITIAL_PROMPT.to_lowercase().contains("thank you"));
        assert_eq!(
            profile_for_model("C:\\models\\faster-whisper-base").unwrap(),
            BASE_PROFILE
        );
        assert_eq!(
            profile_for_model("C:/models/faster-whisper-large-v3-turbo").unwrap(),
            ULTRA_PROFILE
        );
        assert_eq!(profile_for_model("ultra").unwrap(), ULTRA_PROFILE);
        for removed in [
            "faster-whisper-tiny",
            "faster-whisper-small",
            "faster-whisper-medium",
            "faster-whisper-large-v3",
            "opus-mt-en-zh",
            "faster-whisper-base-copy",
        ] {
            assert!(profile_for_model(removed).is_err());
        }
        for profile in [BASE_PROFILE, ULTRA_PROFILE] {
            assert_eq!(profile.beam_size, 5);
            assert_eq!(profile.best_of, 5);
            assert_eq!(profile.no_repeat_ngram_size, 3);
        }
        assert_ne!(
            BASE_PROFILE.repetition_penalty,
            ULTRA_PROFILE.repetition_penalty
        );
        assert_ne!(
            BASE_PROFILE.log_prob_threshold,
            ULTRA_PROFILE.log_prob_threshold
        );
    }

    #[test]
    fn confidence_and_silence_gates_match_the_original_boundaries() {
        let base = BASE_PROFILE;
        assert_eq!(
            assess_text("Good morning.", &base, None, None, None, false),
            (None, Some("VAD 未检测到有效语音"))
        );
        assert_eq!(
            assess_text("Good morning.", &base, Some(-1.5), Some(0.1), None, true),
            (None, Some("识别置信度过低"))
        );
        assert_eq!(
            assess_text("Good morning.", &base, Some(-0.8), Some(0.9), None, true),
            (None, Some("静音概率过高"))
        );
        assert_eq!(
            assess_text("Good morning.", &base, Some(-0.1), None, Some(3.5), true),
            (None, Some("压缩比异常"))
        );
        assert_eq!(
            assess_text(
                "Good morning.",
                &base,
                Some(f64::NAN),
                Some(f64::INFINITY),
                None,
                true
            ),
            (Some("Good morning.".into()), None)
        );
    }

    #[test]
    fn compression_ratio_matches_python_zlib_byte_lengths() {
        for (text, expected) in [
            ("Good morning.", 13.0 / 21.0),
            (
                "The meeting starts at nine. The meeting starts at nine.",
                55.0 / 39.0,
            ),
            ("Thank you.", 10.0 / 18.0),
            ("", 0.0),
        ] {
            let ratio = compression_ratio(text).expect("zlib compression succeeded");
            assert!(
                (ratio - expected).abs() < 1e-12,
                "{text:?}: {ratio} != {expected}"
            );
        }
    }

    #[test]
    fn compression_ratio_marks_highly_repetitive_text_uncertain() {
        let text = "ha ".repeat(40);
        let ratio = compression_ratio(&text).expect("zlib compression succeeded");
        assert!(ratio > f64::from(BASE_PROFILE.compression_ratio_threshold));
        assert_eq!(
            confidence_ok(&BASE_PROFILE, None, None, Some(ratio)),
            (false, Some("压缩比异常"))
        );
        assert_eq!(
            confidence_ok(&ULTRA_PROFILE, None, None, Some(ratio)),
            (false, Some("压缩比异常"))
        );
        // Sounding repetitive is not sufficient to reach the ratio gate:
        // the loop policy runs first and already rejects this text.
        assert_eq!(
            assess_text(&text, &BASE_PROFILE, None, None, Some(ratio), true).1,
            Some("重复单词")
        );
    }

    #[test]
    fn confident_speech_and_conditional_blacklist_match_the_original() {
        let base = BASE_PROFILE;
        assert_eq!(
            assess_text("Thank you.", &base, Some(-0.2), Some(0.05), None, true),
            (Some("Thank you.".into()), None)
        );
        assert_eq!(
            assess_text("Thank you.", &base, Some(-0.8), Some(0.2), None, true),
            (None, Some("常见静音幻觉"))
        );
        assert_eq!(
            assess_text(
                "Thank you. Please subscribe. See you next time.",
                &base,
                Some(-0.1),
                Some(0.05),
                None,
                true
            ),
            (None, Some("常见静音幻觉"))
        );
    }

    #[test]
    fn prompt_echo_non_english_and_garbage_are_rejected() {
        let base = BASE_PROFILE;
        assert_eq!(
            assess_text(
                "English speech transcription with accurate spelling.",
                &base,
                Some(-0.1),
                None,
                None,
                true
            ),
            (None, Some("提示词回显"))
        );
        assert_eq!(
            assess_text(
                "Use natural sentence boundaries and maintain contextual continuity.",
                &base,
                Some(-0.1),
                None,
                None,
                true
            ),
            (None, Some("提示词回显"))
        );
        for text in [
            "Today we studied complete, coherent sentences in class.",
            "Please use complete coherent sentences in your report.",
            "The teacher explained relative clauses and adverbial clauses.",
            "The teacher explained relative clauses, adverbial clauses, fixed expressions, and meaningful phrases.",
        ] {
            assert_eq!(guard_text(text, &base), (Some(text.to_owned()), None));
        }
        for text in ["你好，世界。", "Привет, мир.", "こんにちは世界。"] {
            assert_eq!(guard_text(text, &base).1, Some("非英语文本"));
        }
        for text in ["...", "!!!", "Sooooooooooo!", "a a a a"] {
            assert!(guard_text(text, &base).0.is_none());
        }
    }

    #[test]
    fn loop_detection_keeps_confident_emphasis() {
        let base = BASE_PROFILE;
        for text in [
            "No no no no no no.",
            "This is a test this is a test this is a test.",
            "The meeting starts at nine. The meeting starts at nine.",
        ] {
            assert!(guard_text(text, &base).0.is_none(), "{text}");
        }
        assert_eq!(
            guard_text("No, no, no, no!", &base).0.as_deref(),
            Some("No, no, no, no!")
        );
        assert_eq!(
            guard_text("Tracking.", &base).0.as_deref(),
            Some("Tracking.")
        );
    }

    #[test]
    fn repeated_blacklisted_phrase_is_a_loop_even_when_confident() {
        let base = BASE_PROFILE;
        for text in [
            "Thank you. Thank you.",
            "Thank you very much. Thank you very much.",
            "See you next time. See you next time.",
        ] {
            let (result, reason) = guard_text(text, &base);
            assert!(result.is_none());
            assert!(matches!(reason, Some("常见静音幻觉") | Some("重复句子")));
        }
        assert_eq!(
            guard_text("Thank you very much.", &base),
            (Some("Thank you very much.".into()), None)
        );
    }

    #[test]
    fn guard_cleans_longest_safe_surface_and_records_drops() {
        let mut guard = WhisperGuard::new(BASE_PROFILE);
        let accepted = guard.filter_segments(
            &[
                GuardSegment {
                    text: "  We   discussed  budgets , costs ; and timing !!!  ".into(),
                    avg_logprob: Some(-0.1),
                    no_speech_prob: Some(0.05),
                    compression_ratio: Some(1.2),
                },
                GuardSegment {
                    text: "Thank you.".into(),
                    avg_logprob: Some(-0.9),
                    no_speech_prob: Some(0.1),
                    compression_ratio: Some(1.0),
                },
            ],
            true,
        );
        assert_eq!(accepted.len(), 1);
        assert_eq!(accepted[0].text, "We discussed budgets, costs; and timing!");
        assert_eq!(guard.last_dropped().len(), 1);
        assert_eq!(guard.last_dropped()[0].reason, "常见静音幻觉");
        guard.reset();
        assert!(guard.last_dropped().is_empty());
    }
}
