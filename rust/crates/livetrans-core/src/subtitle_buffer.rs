//! Rule-based semantic subtitle buffer.
//!
//! One-to-one port of `lib/services/subtitle_buffer.dart`.
//!
//! # Offset conventions
//!
//! Dart strings are indexed by UTF-16 code units and the original timing math
//! depends on that: a split point's share of the utterance duration is
//! `prefix.length / text.length`, where both lengths count UTF-16 code units.
//! The Rust port keeps that convention for every ratio and boundary
//! calculation (see `encode_utf16().count()` below). Regex offsets used inside
//! this file are UTF-8 byte offsets and are never exposed in the public API.
//!
//! # Clock
//!
//! [`SubtitleBuffer`] is synchronous and clock-injected: callers pass `now_ms`,
//! start/end timestamps, exactly like the Dart class. All timestamps are
//! milliseconds.
//!
//! # English semantics
//!
//! The Dart buffer delegates its grammar checks to `SemanticSegmenter`. This
//! module calls the shared `crate::semantic_segmenter` implementation directly
//! with `language: "en"`, so the two modules cannot drift. The Dart
//! `_englishComplete` reads `withoutLast.last` for a one-token transitive verb
//! (for example `"Stop."`), which throws `StateError`; the Rust port treats
//! that case as "not complete" instead of panicking.

use std::collections::HashSet;
use std::sync::LazyLock;

use regex::{Match, Regex};

/// Compiles one of the fixed regexes used by this port.
fn compile(pattern: &str) -> Regex {
    Regex::new(pattern).expect("subtitle_buffer regex must compile")
}

/// Body of the ECMAScript `\s` character class, as accepted by the Rust
/// `regex` crate.
///
/// Dart's `RegExp` follows ECMAScript, whose whitespace differs slightly from
/// the Unicode `White_Space` property used by Rust's `\s` (it adds U+FEFF and
/// omits U+0085). Building the class explicitly keeps the port exact.
const ECMA_WS: &str = r"\t\n\x0B\f\r \u{00A0}\u{1680}\u{2000}-\u{200A}\u{2028}\u{2029}\u{202F}\u{205F}\u{3000}\u{FEFF}";

/// Dart `String.trim()`: Unicode `White_Space` plus the BOM.
fn trim_dart(s: &str) -> &str {
    s.trim_matches(|c: char| c.is_whitespace() || c == '\u{FEFF}')
}

/// Dart `String.trimLeft()`.
fn trim_start_dart(s: &str) -> &str {
    s.trim_start_matches(|c: char| c.is_whitespace() || c == '\u{FEFF}')
}

/// Dart `String.trimRight()`.
fn trim_end_dart(s: &str) -> &str {
    s.trim_end_matches(|c: char| c.is_whitespace() || c == '\u{FEFF}')
}

/// Every word token exactly as Dart's `_wordPattern` recognizes it.
static WORD_PATTERN: LazyLock<Regex> =
    LazyLock::new(|| compile(r"[A-Za-z0-9]+(?:['’][A-Za-z0-9]+)*"));

/// Complete-sentence punctuation including the Dart closing characters.
static TERMINAL_PATTERN: LazyLock<Regex> = LazyLock::new(|| compile(r#"[.!?…]+["'”’»」』)\]]*$"#));

/// The narrower terminal punctuation used only when re-joining fragments.
static SIMPLE_TERMINAL_PATTERN: LazyLock<Regex> =
    LazyLock::new(|| compile(r#"[.!?…]+["'”’)\]]*$"#));

static RIGHT_LEAD_PUNCT: LazyLock<Regex> = LazyLock::new(|| compile(r"^[,.;:!?]+"));
static LEADING_JOIN: LazyLock<Regex> = LazyLock::new(|| compile(&format!("^[{ECMA_WS},.;:!?]+")));
static LOWERCASE_START: LazyLock<Regex> = LazyLock::new(|| compile(r"^[a-z]"));
static WHITESPACE_RUN: LazyLock<Regex> = LazyLock::new(|| compile(&format!("[{ECMA_WS}]+")));
static WHITESPACE_BEFORE_PUNCT: LazyLock<Regex> =
    LazyLock::new(|| compile(&format!("[{ECMA_WS}]+([,.;:!?])")));

/// Dart's `\b` is the ECMAScript (ASCII word character) word boundary.
static NEXT_UTTERANCE: LazyLock<Regex> = LazyLock::new(|| {
    compile(r"^(?:This|That|I|We|You|They|He|She|It|However|Meanwhile|So|But)(?-u:\b)")
});
static TRAILING_DISCOURSE_PUNCT: LazyLock<Regex> = LazyLock::new(|| compile(r"[,.!?]+$"));
static CONVERSATIONAL: LazyLock<Regex> = LazyLock::new(|| {
    compile(
        r"(?i)^(?:no|yes|thanks|thank you|thank you very much|okay|ok|sure|hello(?: world)?|hi|sorry|good morning|good night)[.!?]*$",
    )
});
static ENDPOINT_HEAD: LazyLock<Regex> =
    LazyLock::new(|| compile(r"(?i)^(?:good morning|thank you|yes|no|hello|thanks)[.!?]*$"));
static TRAILING_BUDGET_SEPARATOR: LazyLock<Regex> = LazyLock::new(|| compile(r"[,;:]+$"));
static LOWER_WORD_PATTERN: LazyLock<Regex> = LazyLock::new(|| compile(r"[a-z]+(?:'[a-z]+)?"));

fn word_count(text: &str) -> usize {
    WORD_PATTERN.find_iter(text).count()
}

fn normal_word(token: &str) -> String {
    token.to_lowercase()
}

/// True when every code point in `value` is the same character.
fn all_same_char(value: &str) -> bool {
    let mut chars = value.chars();
    match chars.next() {
        Some(first) => chars.all(|c| c == first),
        None => true,
    }
}

/// Collapses a run of `target` characters to one character when the run has at
/// least `min_run` characters; shorter runs are copied unchanged. This is the
/// backreference-free equivalent of Dart's `([,;:])\1+` and
/// `([.!?])\1{2,}` replacements.
fn collapse_repeated(text: &str, targets: &[char], min_run: usize) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if targets.contains(&c) {
            let mut run = 1usize;
            while chars.peek() == Some(&c) {
                chars.next();
                run += 1;
            }
            if run >= min_run {
                out.push(c);
            } else {
                for _ in 0..run {
                    out.push(c);
                }
            }
        } else {
            out.push(c);
        }
    }
    out
}

fn tidy_surface(text: &str) -> String {
    let collapsed = WHITESPACE_RUN.replace_all(text, " ");
    let mut value = trim_dart(&collapsed).to_string();
    if value.is_empty() {
        return String::new();
    }
    value = WHITESPACE_BEFORE_PUNCT
        .replace_all(&value, "$1")
        .into_owned();
    value = collapse_repeated(&value, &[',', ';', ':'], 2);
    value = collapse_repeated(&value, &['.', '!', '?'], 3);
    trim_dart(&value).to_string()
}

/// Merge a newly confirmed ASR fragment into a held fragment.
///
/// Conservative and deterministic, as in Dart: only exact overlap at the join
/// and duplicate boundary punctuation are removed. No words are invented,
/// paraphrased or reordered.
pub fn merge_subtitle_text(left: &str, right: &str) -> String {
    let mut a = tidy_surface(left);
    let mut b = tidy_surface(right);
    if a.is_empty() {
        return b;
    }
    if b.is_empty() {
        return a;
    }

    // A repeated punctuation token at the join is an ASR artifact.
    if let Some(lead) = RIGHT_LEAD_PUNCT.find(&b) {
        let right_lead = lead.as_str();
        let left_last = a.chars().last().expect("a is non-empty");
        let strips_punctuation = ".,;:!?".contains(left_last)
            || (right_lead.chars().count() > 1 && all_same_char(right_lead));
        if strips_punctuation {
            b = trim_start_dart(&b[lead.end()..]).to_string();
            if b.is_empty() {
                return a;
            }
        }
    }

    let aw: Vec<String> = WORD_PATTERN
        .find_iter(&a)
        .map(|m| normal_word(m.as_str()))
        .collect();
    let bw: Vec<String> = WORD_PATTERN
        .find_iter(&b)
        .map(|m| normal_word(m.as_str()))
        .collect();
    let max_overlap = 12usize.min(aw.len()).min(bw.len());
    let mut overlap_removed = false;
    for count in (1..=max_overlap).rev() {
        if aw[aw.len() - count..] != bw[..count] {
            continue;
        }
        let matches_right: Vec<Match<'_>> = WORD_PATTERN.find_iter(&b).collect();
        let overlap_end = matches_right[count - 1].end();
        b = b[overlap_end..].to_string();
        b = LEADING_JOIN.replace(&b, "").into_owned();
        b = trim_dart(&b).to_string();
        overlap_removed = true;
        break;
    }
    if b.is_empty() {
        return a;
    }

    // Dropping an overlap can expose a second copy of the closing punctuation.
    if let Some(lead) = RIGHT_LEAD_PUNCT.find(&b) {
        let leading = lead.as_str();
        let left_last = a.chars().last().expect("a is non-empty");
        if ".,;:!?".contains(left_last) || all_same_char(leading) {
            b = trim_start_dart(&b[lead.end()..]).to_string();
            if b.is_empty() {
                return a;
            }
        }
    }

    if overlap_removed && SIMPLE_TERMINAL_PATTERN.is_match(&a) && LOWERCASE_START.is_match(&b) {
        // The recognized overlap proves that the next fragment continues the
        // same clause; a premature full stop at the join is an artifact.
        a = SIMPLE_TERMINAL_PATTERN.replace(&a, "").into_owned();
    }

    let first = b.chars().next().expect("b is non-empty");
    let attach = ",.;:!?".contains(first)
        || a.ends_with('(')
        || a.ends_with('“')
        || a.ends_with('"')
        || a.ends_with('—')
        || a.ends_with('-');
    let joined = if attach {
        format!("{a}{b}")
    } else {
        format!("{a} {b}")
    };
    tidy_surface(&joined)
}

/// A confirmed, immutable subtitle emitted by [`SubtitleBuffer`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BufferedSubtitle {
    pub text: String,
    pub start_ms: i64,
    pub end_ms: i64,
    /// Diagnostics only: `grammar`, `pause`, `endpoint`, `wordBudget`,
    /// `maxWait`, `idleTimeout`, `clause` or `flush`.
    pub reason: String,
}

impl BufferedSubtitle {
    pub fn new(
        text: impl Into<String>,
        start_ms: i64,
        end_ms: i64,
        reason: impl Into<String>,
    ) -> Self {
        Self {
            text: text.into(),
            start_ms,
            end_ms,
            reason: reason.into(),
        }
    }
}

/// Rule-based semantic subtitle buffer shared by Base and Ultra.
///
/// Combines grammar, punctuation, pause length, speech rate and hard upper
/// bounds. It never calls a model to complete or rewrite text.
#[derive(Debug, Clone)]
pub struct SubtitleBuffer {
    pub base_max_wait_ms: i64,
    pub max_words: i64,

    text: String,
    start_ms: Option<i64>,
    end_ms: i64,
    last_speech_ms: i64,
    rate: f64,
    /// Mutable diagnostics, as in the Dart class.
    pub last_reason: String,
    pub last_dropped: String,
}

impl Default for SubtitleBuffer {
    fn default() -> Self {
        Self::new()
    }
}

impl SubtitleBuffer {
    pub const DEFAULT_BASE_MAX_WAIT_MS: i64 = 4200;
    pub const DEFAULT_MAX_WORDS: i64 = 24;

    /// Same defaults as the Dart constructor: `baseMaxWaitMs: 4200`,
    /// `maxWords: 24`.
    pub fn new() -> Self {
        Self::with_limits(Self::DEFAULT_BASE_MAX_WAIT_MS, Self::DEFAULT_MAX_WORDS)
    }

    /// Positional equivalent of `SubtitleBuffer(baseMaxWaitMs: ..., maxWords: ...)`.
    pub fn with_limits(base_max_wait_ms: i64, max_words: i64) -> Self {
        Self {
            base_max_wait_ms,
            max_words,
            text: String::new(),
            start_ms: None,
            end_ms: 0,
            last_speech_ms: 0,
            rate: 2.2,
            last_reason: String::new(),
            last_dropped: String::new(),
        }
    }

    pub fn text(&self) -> &str {
        &self.text
    }

    pub fn is_empty(&self) -> bool {
        self.text.is_empty()
    }

    pub fn is_not_empty(&self) -> bool {
        !self.text.is_empty()
    }

    pub fn start_ms(&self) -> i64 {
        self.start_ms.unwrap_or(0)
    }

    pub fn end_ms(&self) -> i64 {
        self.end_ms
    }

    pub fn words_per_second(&self) -> f64 {
        self.rate
    }

    pub fn pending_words(&self) -> usize {
        word_count(&self.text)
    }

    /// Wait ceiling, narrowed by the measured articulation speed.
    pub fn max_wait_ms(&self) -> i64 {
        let speed_adjustment = (2.05 - self.rate).clamp(-0.8, 1.35);
        let value = (self.base_max_wait_ms as f64 + speed_adjustment * 650.0).round() as i64;
        value.clamp(3300, 5200)
    }

    pub fn pause_commit_ms(&self) -> i64 {
        let value = (570.0 - (self.rate - 2.0) * 85.0).round() as i64;
        value.clamp(330, 700)
    }

    pub fn effective_max_words(&self) -> i64 {
        let value = (self.max_words as f64 + (self.rate - 2.2) * 2.0).round() as i64;
        value.clamp(self.max_words - 2, self.max_words + 4)
    }

    pub fn buffered_for_ms(&self) -> i64 {
        match self.start_ms {
            Some(start) => self.end_ms - start,
            None => 0,
        }
    }

    pub fn clear(&mut self) {
        self.text.clear();
        self.start_ms = None;
        self.end_ms = 0;
        self.last_speech_ms = 0;
        self.rate = 2.2;
        self.last_reason.clear();
        self.last_dropped.clear();
    }

    /// Add confirmed text which is a suffix of the previous raw worker text.
    ///
    /// Returns zero or more complete subtitles; more than one can be released
    /// when several complete sentences became available at once.
    ///
    /// Positional equivalent of Dart's
    /// `ingest(confirmed, startMs:, endMs:, nowMs:, endpoint:)`.
    pub fn ingest(
        &mut self,
        confirmed: &str,
        start_ms: i64,
        end_ms: i64,
        now_ms: i64,
        endpoint: bool,
    ) -> Vec<BufferedSubtitle> {
        let mut out: Vec<BufferedSubtitle> = Vec::new();
        if !self.text.is_empty()
            && start_ms - self.end_ms > 1500
            && NEXT_UTTERANCE.is_match(trim_start_dart(confirmed))
        {
            out.extend(self.drain(start_ms, false, true, false));
        }

        let added = tidy_surface(confirmed);
        if !added.is_empty() {
            self.last_speech_ms = now_ms;
            if self.text.is_empty() {
                self.text = added;
                self.start_ms = Some(start_ms);
                self.end_ms = end_ms.max(start_ms);
            } else {
                let merged = merge_subtitle_text(&self.text, &added);
                if merged == self.text {
                    self.last_dropped = added;
                    self.end_ms = self.end_ms.max(end_ms);
                } else {
                    self.text = merged;
                    self.end_ms = self.end_ms.max(end_ms);
                    let added_words = word_count(&added).max(1) as f64;
                    let seconds = (end_ms - start_ms).clamp(250, 30000) as f64 / 1000.0;
                    let observed = (added_words / seconds).clamp(0.65, 4.8);
                    self.rate = self.rate * 0.78 + observed * 0.22;
                }
            }
        }
        if endpoint {
            self.last_speech_ms = now_ms;
        }
        out.extend(self.drain(now_ms, !endpoint, false, endpoint));
        out
    }

    /// Engine clock tick (including silent frames after an endpoint).
    ///
    /// Positional equivalent of Dart's
    /// `tick(nowMs:, speechActive:, endpoint:, force:)`.
    pub fn tick(
        &mut self,
        now_ms: i64,
        speech_active: bool,
        endpoint: bool,
        force: bool,
    ) -> Vec<BufferedSubtitle> {
        if speech_active || endpoint {
            self.last_speech_ms = now_ms;
        }
        self.drain(now_ms, speech_active, force, endpoint)
    }

    /// Release every held word (used when recording is explicitly stopped).
    pub fn flush(&mut self, now_ms: i64) -> Vec<BufferedSubtitle> {
        self.drain(now_ms, false, true, false)
    }

    fn drain(
        &mut self,
        now_ms: i64,
        speech_active: bool,
        force: bool,
        at_endpoint: bool,
    ) -> Vec<BufferedSubtitle> {
        let mut out: Vec<BufferedSubtitle> = Vec::new();
        if self.text.is_empty() {
            return out;
        }

        let mut guard = 0usize;
        while !self.text.is_empty() && guard < 16 {
            guard += 1;
            if word_count(&self.text) == 0 {
                self.text.clear();
                self.start_ms = None;
                break;
            }

            let start = self.start_ms.unwrap_or(now_ms);
            let end = if self.end_ms < start {
                start
            } else {
                self.end_ms
            };
            let words = word_count(&self.text);
            let terminal = TERMINAL_PATTERN.is_match(&self.text);
            let grammatical =
                crate::semantic_segmenter::SemanticSegmenter::is_grammatically_complete(
                    &self.text, "en",
                );
            let unfinished = ends_unfinished(&self.text);
            let within_budget = words as i64 <= self.effective_max_words();
            let elapsed = now_ms - start;
            let pause = now_ms - self.last_speech_ms;
            let wait_due = elapsed >= self.max_wait_ms();
            let word_due = words as i64 >= self.effective_max_words();
            let mut reason = "";

            if force {
                reason = "flush";
            } else if terminal && grammatical && !unfinished && within_budget {
                reason = "grammar";
            } else if word_due || wait_due {
                reason = if wait_due && !speech_active {
                    "idleTimeout"
                } else if word_due {
                    "wordBudget"
                } else {
                    "maxWait"
                };
            } else if !at_endpoint
                && !speech_active
                && pause >= self.pause_commit_ms()
                && !unfinished
                && ((terminal && words as i64 <= self.effective_max_words()) || grammatical)
            {
                reason = "pause";
            } else if at_endpoint {
                let conversational = CONVERSATIONAL.is_match(&self.text);
                let discourse_intro = {
                    let without_trailing = TRAILING_DISCOURSE_PUNCT.replace(&self.text, "");
                    crate::semantic_segmenter::SemanticSegmenter::is_discourse_intro(
                        &without_trailing,
                    )
                };
                if grammatical || conversational || discourse_intro {
                    reason = "endpoint";
                } else {
                    let ends = crate::semantic_segmenter::SemanticSegmenter::sentence_ends(
                        &self.text, "en",
                    );
                    let Some(&first_end) = ends.first() else {
                        break;
                    };
                    if first_end >= self.text.len() {
                        break;
                    }
                    let head = trim_dart(&self.text[..first_end]).to_string();
                    if !crate::semantic_segmenter::SemanticSegmenter::is_grammatically_complete(
                        &head, "en",
                    ) && !ENDPOINT_HEAD.is_match(&head)
                    {
                        break;
                    }
                    // Dart offsets and `String.length` count UTF-16 code units;
                    // convert the byte boundary before using it in the timing
                    // ratio.
                    let head_utf16 = self.text[..first_end].encode_utf16().count();
                    let total_utf16 = self.text.encode_utf16().count();
                    let boundary = start
                        + ((end - start) as f64 * head_utf16 as f64 / total_utf16 as f64).round()
                            as i64;
                    emit(
                        &mut out,
                        &mut self.last_reason,
                        &head,
                        start,
                        boundary,
                        "endpoint",
                    );
                    let rest = self.text[first_end..].to_string();
                    self.text = trim_start_dart(&rest).to_string();
                    self.start_ms = Some(boundary);
                    continue;
                }
            }

            // A confirmed independent clause can go to MT while speech continues.
            if reason.is_empty()
                && !at_endpoint
                && words >= 4
                && let Some(cut) =
                    crate::semantic_segmenter::SemanticSegmenter::preview_end(&self.text, "en")
            {
                let part = trim_dart(&self.text[..cut]).to_string();
                if word_count(&part) >= 3
                    && !ends_unfinished(&part)
                    && crate::semantic_segmenter::SemanticSegmenter::is_grammatically_complete(
                        &part, "en",
                    )
                {
                    let part_utf16 = self.text[..cut].encode_utf16().count();
                    let total_utf16 = self.text.encode_utf16().count();
                    let boundary = start
                        + ((end - start) as f64 * part_utf16 as f64 / total_utf16 as f64).round()
                            as i64;
                    emit(
                        &mut out,
                        &mut self.last_reason,
                        &part,
                        start,
                        boundary,
                        "clause",
                    );
                    let rest = self.text[cut..].to_string();
                    self.text = trim_start_dart(&rest).to_string();
                    self.start_ms = if self.text.is_empty() {
                        None
                    } else {
                        Some(boundary)
                    };
                    continue;
                }
            }
            if reason.is_empty() {
                break;
            }

            if reason == "flush" {
                emit(
                    &mut out,
                    &mut self.last_reason,
                    &self.text,
                    start,
                    end,
                    "flush",
                );
                self.text.clear();
                self.start_ms = None;
                break;
            }

            // Prefer to end on a complete sentence. If the pending buffer is
            // already grammatically complete and within budget, release it all:
            // adjacent complete sentences are useful translation context.
            if within_budget && grammatical && !unfinished {
                emit(
                    &mut out,
                    &mut self.last_reason,
                    &self.text,
                    start,
                    end,
                    reason,
                );
                self.text.clear();
                self.start_ms = None;
                break;
            }

            let prefix = self.safe_release_prefix(&self.text, reason, within_budget);
            if prefix.is_empty() {
                break;
            }
            let total_utf16 = self.text.encode_utf16().count();
            let prefix_utf16 = prefix.encode_utf16().count();
            if prefix_utf16 >= total_utf16 {
                emit(
                    &mut out,
                    &mut self.last_reason,
                    &self.text,
                    start,
                    end,
                    reason,
                );
                self.text.clear();
                self.start_ms = None;
                break;
            }
            // The prefix and its retained suffix share a single boundary.
            // Giving the prefix the entire span also double-counts speaker time.
            let fraction = prefix_utf16 as f64 / total_utf16 as f64;
            let boundary =
                (start + ((end - start) as f64 * fraction).round() as i64).clamp(start, end);
            emit(
                &mut out,
                &mut self.last_reason,
                &prefix,
                start,
                boundary,
                reason,
            );
            let rest = self.text[prefix.len()..].to_string();
            self.text = trim_dart(&rest).to_string();
            if self.text.is_empty() {
                self.start_ms = None;
                break;
            }
            self.start_ms = Some(boundary);
            self.last_speech_ms = now_ms;
            // A prefix that exceeded a hard budget is drained immediately;
            // otherwise let later evidence decide when the rest is complete.
            if reason == "grammar" || reason == "pause" {
                break;
            }
        }
        out
    }

    fn safe_release_prefix(&self, text: &str, reason: &str, within_budget: bool) -> String {
        let limits_words = self.effective_max_words();

        // If the whole buffer is not a good unit (usually because its final
        // sentence is still dangling), the first grammatically complete
        // sentence is the natural immutable boundary.
        for end in crate::semantic_segmenter::SemanticSegmenter::sentence_ends(text, "en") {
            let prefix = trim_dart(&text[..end]);
            if prefix.is_empty() {
                continue;
            }
            if word_count(prefix) as i64 <= limits_words
                && crate::semantic_segmenter::SemanticSegmenter::is_grammatically_complete(
                    prefix, "en",
                )
                && !ends_unfinished(prefix)
            {
                return prefix.to_string();
            }
        }

        // An overlong complete sentence is split only at a boundary which the
        // semantic segmenter proves to be a complete clause.
        if reason != "grammar" {
            let breaks = crate::semantic_segmenter::SemanticSegmenter::clause_breaks(text, "en");
            for &end in breaks.iter().rev() {
                let prefix = trim_dart(&text[..end]);
                if prefix.is_empty() {
                    continue;
                }
                let words = word_count(prefix) as i64;
                if words >= 3
                    && words <= limits_words
                    && !ends_unfinished(prefix)
                    && crate::semantic_segmenter::SemanticSegmenter::is_grammatically_complete(
                        prefix, "en",
                    )
                {
                    return prefix.to_string();
                }
            }
        }
        if within_budget {
            return text.to_string();
        }

        // A hard timeout stays a hard limit even for a punctuation-free
        // clause. Cut only between existing words; prefer a boundary that
        // does not leave an article/auxiliary dangling.
        let words: Vec<Match<'_>> = WORD_PATTERN.find_iter(text).collect();
        let mut fitting_fallback: Option<&str> = None;
        let largest = limits_words.min(words.len() as i64);
        let mut count = largest;
        while count >= 1 {
            let index = count as usize;
            let boundary = if index < words.len() {
                words[index].start()
            } else {
                text.len()
            };
            let prefix = trim_end_dart(&text[..boundary]);
            if !prefix.is_empty() {
                if fitting_fallback.is_none() {
                    fitting_fallback = Some(prefix);
                }
                if !ends_unfinished(prefix)
                    && crate::semantic_segmenter::SemanticSegmenter::is_grammatically_complete(
                        prefix, "en",
                    )
                {
                    return prefix.to_string();
                }
            }
            count -= 1;
        }
        if reason == "endpoint" || reason == "idleTimeout" {
            fitting_fallback.unwrap_or(text).to_string()
        } else {
            String::new()
        }
    }
}

/// Apply the surface cleanup, drop empty/wordless output and append one item.
fn emit(
    out: &mut Vec<BufferedSubtitle>,
    last_reason: &mut String,
    value: &str,
    start_ms: i64,
    end_ms: i64,
    reason: &str,
) {
    let mut text = tidy_surface(value);
    // A hard timeout cannot wait for an ASR comma/semicolon. Removing only the
    // dangling separator is surface cleanup, not content creation.
    if !matches!(
        reason,
        "clause" | "grammar" | "pause" | "endpoint" | "flush"
    ) {
        let stripped = TRAILING_BUDGET_SEPARATOR.replace(&text, "").into_owned();
        text = trim_end_dart(&stripped).to_string();
    }
    if text.is_empty() || word_count(&text) == 0 {
        return;
    }
    *last_reason = reason.to_string();
    out.push(BufferedSubtitle {
        text,
        start_ms,
        end_ms: end_ms.max(start_ms),
        reason: reason.to_string(),
    });
}

/// The Dart `_endsUnfinished` word list. It differs from the semantic
/// segmenter's `_dangling` list only by its final `then`.
const UNFINISHED_WORDS: &str = "
    a an the of to in on at for with by from about into onto over under
    between among through during without within against upon toward towards
    after before since until till than as and but or so yet nor if unless
    although though while whereas because when whenever where wherever
    whether that which who whom whose this these those my your his her its
    our their some any each every no another other such very too more most
    less least is are was were am be been being have has had do does did
    will would shall should can could may might must not then
";

static UNFINISHED_SET: LazyLock<HashSet<&'static str>> =
    LazyLock::new(|| words_to_set(UNFINISHED_WORDS));

fn words_to_set(source: &'static str) -> HashSet<&'static str> {
    source.split_whitespace().collect()
}

fn ends_unfinished(text: &str) -> bool {
    let lowered = text.to_lowercase();
    let words: Vec<&str> = LOWER_WORD_PATTERN
        .find_iter(&lowered)
        .map(|m| m.as_str())
        .collect();
    if words.is_empty() {
        return true;
    }
    let tail = *words.last().expect("words is non-empty");
    if tail.ends_with("n't") {
        return true;
    }
    if matches!(tail, "it's" | "that's" | "there's") {
        return true;
    }
    UNFINISHED_SET.contains(tail)
}
