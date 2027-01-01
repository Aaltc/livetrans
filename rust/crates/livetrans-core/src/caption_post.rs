//! Display-only caption post-processing.
//!
//! Direct port of the original Flutter `lib/services/caption_post_processor.dart`.
//! It never modifies stored captions: recognition, translation, history and
//! export keep the raw pair; only rendered captions pass through these rules.

use std::sync::LazyLock;

use regex::{Captures, Regex};

/// Display-only normalization rules from Dart `CaptionPostProcessor`.
pub struct CaptionPostProcessor;

struct Patterns {
    i_am: Regex,
    i_aint: Regex,
    pronoun_aint: Regex,
    aint: Regex,
    had: Regex,
    has: Regex,
    possessive: Regex,
    eg: Regex,
    ie: Regex,
    currency: Regex,
    initials: Regex,
    no_number: Regex,
    percent: Regex,
    apostrophe: Regex,
    unsupported: Regex,
    whitespace: Regex,
    spaces: Regex,
    spaces_before_punctuation: Regex,
    commas: Regex,
    questions: Regex,
    english_after_punctuation: Regex,
}

fn compile(pattern: &str) -> Regex {
    Regex::new(pattern).expect("caption display patterns are static and valid")
}

impl Patterns {
    fn new() -> Self {
        Self {
            i_am: compile(r"(?i)\b(I)'m\b"),
            i_aint: compile(r"(?i)\bI ain't\b"),
            pronoun_aint: compile(r"(?i)\b(you|we|they) ain't\b"),
            aint: compile(r"(?i)\bain't\b"),
            had: compile(r"(?i)\b([A-Za-z]+)'d (been|gone|seen|done|known|taken|made|eaten)\b"),
            has: compile(r"(?i)\b(it|he|she|that|there)'s (been|gone|done)\b"),
            possessive: compile(
                r"(?i)\b([A-Za-z]+)'s (book|car|house|name|phone|opinion|decision|plan)\b",
            ),
            eg: compile(r"(?i)\be\.g\."),
            ie: compile(r"(?i)\bi\.e\."),
            currency: compile(r"([$€£])([0-9]+(?:\.[0-9]+)?)"),
            initials: compile(r"\b(?:[A-Za-z]\.){2,}(?:[A-Za-z]\b)?"),
            no_number: compile(r"(?i)\bNo\.\s*([0-9])"),
            percent: compile(r"([0-9]+(?:\.[0-9]+)?)\s*[%％]"),
            apostrophe: compile(r"(?i)\b([a-z]+)'([a-z]+)\b"),
            unsupported: compile(r"[^\p{L}\p{M}\p{N}\s,?]"),
            whitespace: compile(r"\s+"),
            spaces: compile(r" +"),
            spaces_before_punctuation: compile(r" +([,?])"),
            commas: compile(r",+"),
            questions: compile(r"\?+"),
            english_after_punctuation: compile(r"([,?])([\p{L}\p{N}])"),
        }
    }
}

static PATTERNS: LazyLock<Patterns> = LazyLock::new(Patterns::new);

const CONTRACTIONS: [(&str, &str); 15] = [
    ("won't", "will not"),
    ("can't", "cannot"),
    ("shan't", "shall not"),
    ("let's", "let us"),
    ("it's", "it is"),
    ("that's", "that is"),
    ("there's", "there is"),
    ("what's", "what is"),
    ("who's", "who is"),
    ("he's", "he is"),
    ("she's", "she is"),
    ("where's", "where is"),
    ("here's", "here is"),
    ("how's", "how is"),
    ("i'm", "I am"),
];

/// Approximation of Unicode `\w` used by Dart's `\b` in the digit-adjacent
/// lookarounds (Dart follows ECMAScript: `\d` is ASCII, `\b` is Unicode).
fn is_word(character: char) -> bool {
    character.is_alphanumeric() || character == '_'
}

fn is_cjk(character: char) -> bool {
    ('\u{3400}'..='\u{9fff}').contains(&character)
}

/// `(?<=\d),(?=\d{3}\b)` with Dart's ASCII `\d` and `\b`.
fn strip_thousands_commas(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut output = String::with_capacity(text.len());
    for (index, &character) in chars.iter().enumerate() {
        let drop = character == ','
            && index > 0
            && chars[index - 1].is_ascii_digit()
            && index + 3 < chars.len()
            && chars[index + 1].is_ascii_digit()
            && chars[index + 2].is_ascii_digit()
            && chars[index + 3].is_ascii_digit()
            && (index + 4 == chars.len() || !is_word(chars[index + 4]));
        if !drop {
            output.push(character);
        }
    }
    output
}

fn replace_decimal_points(text: &str, replacement: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut output = String::with_capacity(text.len());
    for (index, &character) in chars.iter().enumerate() {
        if character == '.'
            && index > 0
            && chars[index - 1].is_ascii_digit()
            && chars
                .get(index + 1)
                .is_some_and(|next| next.is_ascii_digit())
        {
            output.push_str(replacement);
        } else {
            output.push(character);
        }
    }
    output
}

fn replace_time_colons(text: &str, replacement: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut output = String::with_capacity(text.len());
    for (index, &character) in chars.iter().enumerate() {
        if character == ':'
            && index > 0
            && chars[index - 1].is_ascii_digit()
            && index + 2 < chars.len()
            && chars[index + 1].is_ascii_digit()
            && chars[index + 2].is_ascii_digit()
            && (index + 3 == chars.len() || !is_word(chars[index + 3]))
        {
            output.push_str(replacement);
        } else {
            output.push(character);
        }
    }
    output
}

fn replace_range_dashes(text: &str, replacement: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut output = String::with_capacity(text.len());
    for (index, &character) in chars.iter().enumerate() {
        if (character == '-' || character == '\u{2013}')
            && index > 0
            && chars[index - 1].is_ascii_digit()
            && chars
                .get(index + 1)
                .is_some_and(|next| next.is_ascii_digit())
        {
            output.push_str(replacement);
        } else {
            output.push(character);
        }
    }
    output
}

fn replace_negative_signs(text: &str, replacement: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut output = String::with_capacity(text.len());
    for (index, &character) in chars.iter().enumerate() {
        let preceded_by_letter_or_digit =
            index > 0 && (chars[index - 1].is_alphabetic() || chars[index - 1].is_ascii_digit());
        if (character == '-' || character == '\u{2212}')
            && !preceded_by_letter_or_digit
            && chars
                .get(index + 1)
                .is_some_and(|next| next.is_ascii_digit())
        {
            output.push_str(replacement);
        } else {
            output.push(character);
        }
    }
    output
}

/// `(?<=[\d\u3400-\u9fff]) +(?=[\u3400-\u9fff])` removes the whole space run.
fn collapse_cjk_spaces(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut output = String::with_capacity(text.len());
    let mut index = 0;
    while index < chars.len() {
        if chars[index] == ' ' {
            let start = index;
            while index < chars.len() && chars[index] == ' ' {
                index += 1;
            }
            let previous_ok =
                start > 0 && (chars[start - 1].is_ascii_digit() || is_cjk(chars[start - 1]));
            let next_ok = index < chars.len() && is_cjk(chars[index]);
            if !(previous_ok && next_ok) {
                output.extend(&chars[start..index]);
            }
        } else {
            output.push(chars[index]);
            index += 1;
        }
    }
    output
}

/// `(?<=[，？]) +` removes the whole space run after those two characters.
fn trim_spaces_after_cjk_punctuation(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut output = String::with_capacity(text.len());
    let mut index = 0;
    while index < chars.len() {
        if chars[index] == ' ' {
            let start = index;
            while index < chars.len() && chars[index] == ' ' {
                index += 1;
            }
            if start > 0 && matches!(chars[start - 1], '，' | '？') {
                continue;
            }
            output.extend(&chars[start..index]);
        } else {
            output.push(chars[index]);
            index += 1;
        }
    }
    output
}

fn expand_contraction(captures: &Captures<'_>) -> String {
    let word = &captures[0];
    let lower = word.to_ascii_lowercase();
    let stem = &captures[1];
    let second = &captures[2];
    let tail = match second.to_ascii_lowercase().as_str() {
        "ll" => Some("will"),
        "ve" => Some("have"),
        "re" => Some("are"),
        "d" => Some("would"),
        _ => None,
    };
    let value = match CONTRACTIONS
        .iter()
        .find(|(contraction, _)| *contraction == lower)
    {
        Some((_, expansion)) => (*expansion).to_owned(),
        None => {
            if lower.ends_with("n't") {
                let mut truncated = stem.to_owned();
                truncated.pop();
                format!("{truncated} not")
            } else if let Some(tail) = tail {
                format!("{stem} {tail}")
            } else {
                format!("{stem} {second}")
            }
        }
    };
    let mut characters = value.chars();
    match characters.next() {
        Some(first) if word.chars().next().is_some_and(|c| c.is_ascii_uppercase()) => {
            format!("{}{}", first.to_ascii_uppercase(), characters.as_str())
        }
        _ => value,
    }
}

impl CaptionPostProcessor {
    /// Port of Dart `CaptionPostProcessor.display(raw, chinese: ...)`.
    pub fn display(raw: &str, chinese: bool) -> String {
        if raw.is_empty() {
            return String::new();
        }
        let patterns = &*PATTERNS;
        let mut text = raw.replace('’', "'").replace('，', ",").replace('？', "?");
        text = patterns.i_am.replace_all(&text, "I am").into_owned();
        text = patterns.i_aint.replace_all(&text, "I am not").into_owned();
        text = patterns
            .pronoun_aint
            .replace_all(&text, "${1} are not")
            .into_owned();
        text = patterns.aint.replace_all(&text, "is not").into_owned();
        text = patterns
            .had
            .replace_all(&text, "${1} had ${2}")
            .into_owned();
        text = patterns
            .has
            .replace_all(&text, "${1} has ${2}")
            .into_owned();
        text = patterns
            .possessive
            .replace_all(&text, "${2} of ${1}")
            .into_owned();
        text = patterns.eg.replace_all(&text, "for example").into_owned();
        text = patterns.ie.replace_all(&text, "that is").into_owned();
        text = patterns
            .currency
            .replace_all(&text, |captures: &Captures<'_>| {
                let unit = match &captures[1] {
                    "$" => "dollars",
                    "€" => "euros",
                    _ => "pounds",
                };
                format!("{} {unit}", &captures[2])
            })
            .into_owned();
        text = patterns
            .initials
            .replace_all(&text, |captures: &Captures<'_>| {
                captures[0].replace('.', "")
            })
            .into_owned();
        let number_prefix = if chinese { "编号" } else { "Number " };
        text = patterns
            .no_number
            .replace_all(&text, |captures: &Captures<'_>| {
                format!("{number_prefix}{}", &captures[1])
            })
            .into_owned();
        text = strip_thousands_commas(&text);
        let percent_prefix = if chinese { "百分之" } else { "" };
        let percent_suffix = if chinese { "" } else { " percent" };
        text = patterns
            .percent
            .replace_all(&text, |captures: &Captures<'_>| {
                format!("{percent_prefix}{}{percent_suffix}", &captures[1])
            })
            .into_owned();
        text = replace_decimal_points(&text, if chinese { "点" } else { " point " });
        text = replace_time_colons(&text, if chinese { "时" } else { " " });
        text = replace_range_dashes(&text, if chinese { "至" } else { " to " });
        text = replace_negative_signs(&text, if chinese { "负" } else { "minus " });
        text = text.replace('&', if chinese { "和" } else { " and " });
        text = patterns
            .apostrophe
            .replace_all(&text, expand_contraction)
            .into_owned();
        text = patterns.unsupported.replace_all(&text, " ").into_owned();
        text = patterns.whitespace.replace_all(&text, " ").into_owned();
        text = patterns
            .spaces_before_punctuation
            .replace_all(&text, "${1}")
            .into_owned();
        text = patterns.commas.replace_all(&text, ",").into_owned();
        text = patterns.questions.replace_all(&text, "?").into_owned();
        if chinese {
            text = text.replace(',', "，").replace('?', "？");
            text = collapse_cjk_spaces(&text);
            text = trim_spaces_after_cjk_punctuation(&text);
            text.trim().to_owned()
        } else {
            text = patterns
                .english_after_punctuation
                .replace_all(&text, "${1} ${2}")
                .into_owned();
            text = text.replace(',', "");
            text = patterns.spaces.replace_all(&text, " ").into_owned();
            text.trim().to_owned()
        }
    }

    /// Port of Dart `CaptionPostProcessor.readingMs`.
    pub fn reading_ms(english: &str, chinese: &str) -> i64 {
        let english_seconds = english.chars().count() as f64 / 20.0;
        let chinese_units: f64 = chinese
            .chars()
            .map(|character| if character.is_ascii() { 0.5 } else { 1.0 })
            .sum();
        let chinese_seconds = chinese_units / 9.0;
        ((english_seconds.max(chinese_seconds) * 1000.0).ceil()).max(1000.0) as i64
    }
}
