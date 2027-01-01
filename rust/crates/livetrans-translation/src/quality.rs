//! Deterministic translation evidence and candidate selection.
//!
//! This module is a Rust port of LiveTrans' original `translation_quality.py`.
//! The dictionaries are evidence for ranking the same Opus-MT beam — they are
//! never injected into the model prompt or applied as blind global replacements.

use std::collections::{BTreeSet, HashMap};
use std::fmt;
use std::fs;
use std::path::Path;
use std::sync::LazyLock;
use std::time::Instant;

use anyhow::{Context, Result, anyhow};
use regex::{Regex, RegexBuilder};
use serde_json::Value;

mod casefold_data;
use casefold_data::{CASEFOLD_OVERRIDES, PYTHON_15_1_UNCHANGED};

const PHRASES: &[(&str, &str)] = &[
    ("no", "不"),
    ("no, thanks", "不用了，谢谢"),
    ("no thanks", "不用了，谢谢"),
    ("no, thank you", "不用了，谢谢"),
    ("no thank you", "不用了，谢谢"),
    ("no way", "不可能"),
    ("no problem", "没问题"),
    ("not yet", "还没有"),
    ("of course not", "当然不"),
    ("no doubt", "毫无疑问"),
    ("no worries", "没关系"),
    ("my bad", "我的错"),
    ("it depends", "看情况"),
    ("what's up?", "怎么了？"),
    ("what's up", "怎么了？"),
    ("take your time", "慢慢来"),
    ("give me a break", "饶了我吧"),
    ("it's up to you", "由你决定"),
    ("thank you", "谢谢"),
    ("thank you very much", "非常感谢"),
    ("i don't know", "我不知道"),
    ("i do not know", "我不知道"),
    ("i don't think so", "我不这么认为"),
    ("i don't agree", "我不同意"),
    ("i disagree", "我不同意"),
    ("i can't", "我做不到"),
    ("i'm not sure", "我不确定"),
    ("you're welcome", "不客气"),
    ("be right back", "马上回来"),
    ("brb", "马上回来"),
    ("idk", "我不知道"),
    ("good game", "打得好"),
    ("gg", "打得好"),
    ("well played", "打得漂亮"),
    ("game over", "游戏结束"),
    ("frame rate", "帧率"),
    ("respawn point", "重生点"),
    ("source code", "源代码"),
    ("machine learning", "机器学习"),
    ("live stream", "直播"),
    ("post credit scene", "片尾彩蛋"),
    ("good morning", "早上好"),
];

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct TermReference {
    pub source: String,
    pub target: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum QualityFlag {
    Length,
    Name,
    Negation,
    NumberLabel,
    Numbers,
    Pronoun,
    Prompt,
    Repeat,
    Terminology,
    Unit,
    Untranslated,
    Unrelated,
}

impl QualityFlag {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Length => "length",
            Self::Name => "name",
            Self::Negation => "negation",
            Self::NumberLabel => "number_label",
            Self::Numbers => "numbers",
            Self::Pronoun => "pronoun",
            Self::Prompt => "prompt",
            Self::Repeat => "repeat",
            Self::Terminology => "terminology",
            Self::Unit => "unit",
            Self::Untranslated => "untranslated",
            Self::Unrelated => "unrelated",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QualitySelection {
    pub text: String,
    pub flags: Vec<QualityFlag>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QualityError {
    EmptyTranslation,
    PromptEcho,
}

impl fmt::Display for QualityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyTranslation => write!(f, "翻译结果为空"),
            Self::PromptEcho => write!(f, "检测到翻译提示词回显"),
        }
    }
}

impl std::error::Error for QualityError {}

/// Python's Unicode default `str.casefold()`.
///
/// `to_lowercase` handles the ordinary cased mappings; the generated override
/// table covers the remaining full case-folding expansions from Python 3.13's
/// Unicode 15.1 data. Scalars that Rust's newer tables lowercase but Python
/// 3.13 does not yet know are kept verbatim to preserve the reference output.
pub(crate) fn casefold(text: &str) -> String {
    let mut folded = String::with_capacity(text.len());
    for ch in text.chars() {
        if PYTHON_15_1_UNCHANGED.binary_search(&ch).is_ok() {
            folded.push(ch);
            continue;
        }
        for lowered in ch.to_lowercase() {
            if let Ok(index) =
                CASEFOLD_OVERRIDES.binary_search_by_key(&lowered, |&(candidate, _)| candidate)
            {
                folded.push_str(CASEFOLD_OVERRIDES[index].1);
            } else {
                folded.push(lowered);
            }
        }
    }
    folded
}

pub fn normalize(text: &str) -> String {
    let spaced = casefold(&text.replace('’', "'"))
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    spaced.trim_end_matches(['.', '!', '。', '！']).to_owned()
}

struct ContextRule {
    phrase: &'static str,
    patterns: &'static [(&'static str, &'static str)],
}

/// Order is significant: the last matching rule is the default (empty pattern).
const CONTEXT_RULES: &[ContextRule] = &[
    ContextRule {
        phrase: "come on",
        patterns: &[
            (
                r"\b(win|race|score|goal|finish line|team|you can do it)\b",
                "加油",
            ),
            ("", "拜托"),
        ],
    },
    ContextRule {
        phrase: "i see",
        patterns: &[
            (
                r"\b(see it|visible|eyes|look through|can you see)\b",
                "我看到了",
            ),
            ("", "我明白了"),
        ],
    },
    ContextRule {
        phrase: "i'm down",
        patterns: &[
            (r"\b(sad|depressed|mood|feeling low)\b", "我心情不好"),
            (r"\b(revive|shot|medic|sniper)\b", "我倒地了"),
            ("", "算我一个"),
        ],
    },
    ContextRule {
        phrase: "i don't buy it",
        patterns: &[
            (r"\b(price|shop|store|expensive|purchase)\b", "我不买"),
            ("", "我不相信"),
        ],
    },
    ContextRule {
        phrase: "you got it",
        patterns: &[
            (r"\b(could you|can you|would you|please)\b", "没问题"),
            ("", "明白了"),
        ],
    },
    ContextRule {
        phrase: "that's it",
        patterns: &[
            (
                r"\b(finish|last|questions|anything else|end|wrap up)\b",
                "到此为止",
            ),
            ("", "就是这样"),
        ],
    },
    ContextRule {
        phrase: "never mind",
        patterns: &[(r"\b(sorry|apologize)\b", "没关系"), ("", "算了")],
    },
    ContextRule {
        phrase: "hold on",
        patterns: &[(r"\b(rope|cliff|falling)\b", "抓紧"), ("", "等一下")],
    },
    ContextRule {
        phrase: "the bank",
        patterns: &[
            (r"\b(river|stream|lake)\b", "岸边"),
            (r"\b(loan|money|account)\b", "银行"),
            ("", ""),
        ],
    },
    ContextRule {
        phrase: "the mouse",
        patterns: &[
            (r"\b(click|keyboard|computer)\b", "鼠标"),
            (r"\b(cat|cheese)\b", "老鼠"),
            ("", ""),
        ],
    },
];

#[derive(Debug, Clone)]
pub struct TranslationEvidence {
    terms: HashMap<String, String>,
    memory: HashMap<String, String>,
    largest: usize,
}

impl TranslationEvidence {
    /// Load the same pinned evidence that ships with the original application,
    /// without depending on the current working directory at runtime.
    pub fn builtin() -> Result<Self> {
        Self::from_json(
            include_str!("../../../../assets/cedict_terms.json"),
            include_str!("../../../../assets/conversation.json"),
        )
    }

    /// Load the pinned lexicon files used by the original translator.
    pub fn load_assets(assets_dir: &Path) -> Result<Self> {
        let terms_value: Value = read_json(assets_dir, "cedict_terms.json")?;
        let conversation_value: Value = read_json(assets_dir, "conversation.json")?;
        Self::from_values(terms_value, conversation_value)
    }

    fn from_json(terms_json: &str, conversation_json: &str) -> Result<Self> {
        let terms_value: Value =
            serde_json::from_str(terms_json).context("解析内置 cedict_terms.json 失败")?;
        let conversation_value: Value =
            serde_json::from_str(conversation_json).context("解析内置 conversation.json 失败")?;
        Self::from_values(terms_value, conversation_value)
    }

    fn from_values(terms_value: Value, conversation_value: Value) -> Result<Self> {
        let terms = parse_string_entries(terms_value.get("entries"), "cedict_terms.json")?;
        let mut memory = parse_conversation_entries(conversation_value.get("entries"))?;
        memory.extend(
            PHRASES
                .iter()
                .map(|(source, target)| ((*source).to_owned(), (*target).to_owned())),
        );
        let largest = terms
            .keys()
            .map(|term| term.split_whitespace().count())
            .max()
            .unwrap_or(1);
        Ok(Self {
            terms,
            memory,
            largest,
        })
    }

    pub fn term_count(&self) -> usize {
        self.terms.len()
    }

    pub fn memory_count(&self) -> usize {
        self.memory.len()
    }

    /// Look up direct evidence and bounded terminological references.
    ///
    /// `deadline` is passed explicitly so tests can verify the soft time budget
    /// without flaky wall-clock assertions.
    pub fn lookup<S: AsRef<str>>(
        &self,
        text: &str,
        context: &[S],
        deadline: Instant,
    ) -> (Option<String>, Vec<TermReference>) {
        if Instant::now() > deadline || text.chars().count() > 8192 {
            return (None, Vec::new());
        }
        let en = normalize(text);
        let trimmed = text.trim().trim_end_matches(['.', '!']);
        if let Some(captures) = number_regex().captures(trimmed) {
            let label = captures
                .get(1)
                .map(|m| m.as_str().to_lowercase())
                .unwrap_or_default();
            let label = match label.as_str() {
                "room" => "房间",
                "seat" => "座位",
                "bus" => "公交车",
                "flight" => "航班",
                "table" => "桌",
                "gate" => "登机口",
                "platform" => "站台",
                "order" => "订单",
                "ticket" => "票",
                "case" => "案件",
                _ => "",
            };
            return (Some(format!("{}号{label}", &captures[2])), Vec::new());
        }
        if en == "no?" {
            return (Some("不吗？".to_owned()), Vec::new());
        }
        if let Some(rule) = CONTEXT_RULES.iter().find(|rule| rule.phrase == en) {
            for previous in context.iter().rev().take(3) {
                for (pattern, target) in rule.patterns {
                    if !pattern.is_empty()
                        && RegexBuilder::new(pattern)
                            .case_insensitive(true)
                            .build()
                            .map(|re| re.is_match(previous.as_ref()))
                            .unwrap_or(false)
                    {
                        return (Some((*target).to_owned()), Vec::new());
                    }
                }
            }
            for (pattern, target) in rule.patterns {
                if pattern.is_empty() && !target.is_empty() {
                    return (Some((*target).to_owned()), Vec::new());
                }
            }
        }
        if let Some(target) = self.memory.get(&en) {
            return (Some(target.clone()), Vec::new());
        }
        if en.contains(' ')
            && let Some(target) = self.terms.get(&en)
        {
            return (Some(target.clone()), Vec::new());
        }

        let words: Vec<&str> = word_regex().find_iter(&en).map(|m| m.as_str()).collect();
        let mut refs = Vec::new();
        let mut index = 0;
        while index < words.len() && refs.len() < 3 {
            if Instant::now() > deadline {
                return (None, Vec::new());
            }
            let upper = self.largest.min(words.len() - index);
            let mut matched = false;
            for count in (1..=upper).rev() {
                let term = words[index..index + count].join(" ");
                if let Some(target) = self.terms.get(&term) {
                    refs.push(TermReference {
                        source: term,
                        target: target.clone(),
                    });
                    index += count;
                    matched = true;
                    break;
                }
            }
            if !matched {
                index += 1;
            }
        }
        (None, refs)
    }
}

fn read_json(dir: &Path, file: &str) -> Result<Value> {
    let path = dir.join(file);
    let body = fs::read_to_string(&path)
        .with_context(|| format!("无法读取翻译证据文件 {}", path.display()))?;
    serde_json::from_str(&body)
        .with_context(|| format!("翻译证据文件不是有效 JSON：{}", path.display()))
}

fn parse_string_entries(entries: Option<&Value>, name: &str) -> Result<HashMap<String, String>> {
    let entries = entries
        .and_then(Value::as_object)
        .ok_or_else(|| anyhow!("{name} 缺少 entries 对象"))?;
    let mut parsed = HashMap::with_capacity(entries.len());
    for (key, value) in entries {
        if let Some(target) = value.as_str() {
            parsed.insert(key.clone(), target.to_owned());
        }
    }
    Ok(parsed)
}

fn parse_conversation_entries(entries: Option<&Value>) -> Result<HashMap<String, String>> {
    let entries = entries
        .and_then(Value::as_object)
        .ok_or_else(|| anyhow!("conversation.json 缺少 entries 对象"))?;
    let mut parsed = HashMap::with_capacity(entries.len());
    for (key, value) in entries {
        if let Some(target) = value.get("zh").and_then(Value::as_str) {
            parsed.insert(key.clone(), target.to_owned());
        }
    }
    Ok(parsed)
}

fn number_regex() -> &'static Regex {
    static NUMBER: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)\A(?:(room|seat|bus|flight|table|gate|platform|order|ticket|case)\s+)?no\.\s*(\d+[a-z]?)\z")
            .expect("number regex")
    });
    &NUMBER
}

fn word_regex() -> &'static Regex {
    static WORDS: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[a-z0-9]+").expect("word regex"));
    &WORDS
}

/// Signals for ranking the same beam. Uncertain cases keep the model's choice.
pub fn issues(text: &str, zh: &str, refs: &[TermReference]) -> BTreeSet<QualityFlag> {
    static NEGATIVE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)\b(?:no|not|never|cannot|neither|nobody|nothing|without)\b|n['’]t\b")
            .expect("negative regex")
    });
    static NUMBERS: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"\d+(?:\.\d+)?").expect("numbers regex"));
    static UNITS_US: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"(?i)\d\s*([a-z]+)\b").expect("unit regex"));
    static NAMES: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)\b(?:Windows|Android|iPhone|Linux|OpenAI|GitHub|YouTube|CUDA|Vulkan|NVIDIA|AMD|Intel|USB|CPU|GPU)\b")
            .expect("names regex")
    });
    static UNTRANSLATED_LATIN: LazyLock<Regex> = LazyLock::new(|| {
        // Python's explicit `[a-zA-Z]` is ASCII-only; a case-insensitive
        // Unicode class would also accept folds such as Kelvin `K` and `ſ`.
        Regex::new(r"\b[a-zA-Z]{2,}(?:\s+[a-zA-Z]{2,}){2,}\b").expect("untranslated regex")
    });
    static PROMPT: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)>>.*?<<|initial_prompt|english speech transcription|你是一名专业的英译中")
            .expect("prompt regex")
    });
    static UNRELATED: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"字幕由|感谢观看|请订阅|字幕组").expect("unrelated regex"));
    static EN_UNRELATED: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)subtitles|watching|subscribe").expect("english unrelated regex")
    });
    static NEGATIVE_ZH: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"不|没|无|别|未|莫|非|免|休想|禁止|拒绝|从来没有").expect("negative zh regex")
    });
    static NO_LABEL: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"号").expect("label regex"));

    let mut flags = BTreeSet::new();
    let en = normalize(text);

    let negative_in_english = NEGATIVE.find_iter(text).any(|hit| {
        if !hit.as_str().eq_ignore_ascii_case("no") {
            return true;
        }
        let after = &text[hit.end()..];
        !no_followed_by_number_label(after)
    });
    if negative_in_english
        && !matches!(en.as_str(), "never mind" | "no doubt" | "no worries")
        && !number_regex().is_match(&en)
        && !NEGATIVE_ZH.is_match(zh)
    {
        flags.insert(QualityFlag::Negation);
    }
    if (en == "no" && NO_LABEL.is_match(zh))
        || (number_regex().is_match(&en) && !NO_LABEL.is_match(zh))
    {
        flags.insert(QualityFlag::NumberLabel);
    }
    let source_numbers: Vec<&str> = NUMBERS.find_iter(text).map(|m| m.as_str()).collect();
    let target_numbers: Vec<&str> = NUMBERS.find_iter(zh).map(|m| m.as_str()).collect();
    if source_numbers != target_numbers {
        flags.insert(QualityFlag::Numbers);
    }
    for capture in UNITS_US.captures_iter(&en) {
        let unit = capture.get(1).map(|m| m.as_str()).unwrap_or_default();
        let unit_patterns: &[(&str, &str)] = &[
            ("kg", "公斤|千克|kg"),
            ("km", "公里|千米|km"),
            ("ms", "毫秒|ms"),
            ("seconds", "秒"),
            ("hours", "小时|钟头"),
            ("minutes", "分钟|分"),
            ("gb", r"GB|吉字节"),
        ];
        if let Some((_, pattern)) = unit_patterns.iter().find(|(name, _)| *name == unit)
            && !RegexBuilder::new(pattern)
                .case_insensitive(true)
                .build()
                .map(|re| re.is_match(zh))
                .unwrap_or(false)
        {
            flags.insert(QualityFlag::Unit);
        }
    }
    if NAMES
        .find_iter(text)
        .any(|name| !zh.to_lowercase().contains(&name.as_str().to_lowercase()))
    {
        flags.insert(QualityFlag::Name);
    }
    if refs.iter().any(|reference| !zh.contains(&reference.target)) {
        flags.insert(QualityFlag::Terminology);
    }
    if has_triple_repeat(&zh.chars().take(512).collect::<String>()) {
        flags.insert(QualityFlag::Repeat);
    }
    let zh_length = zh.chars().count() as i64;
    let text_length = text.chars().count() as i64;
    if zh_length > 24.max(text_length * 2) || zh_length * 12 < text_length {
        flags.insert(QualityFlag::Length);
    }
    if UNTRANSLATED_LATIN.is_match(zh) || en == normalize(zh) {
        flags.insert(QualityFlag::Untranslated);
    }
    if PROMPT.is_match(zh) {
        flags.insert(QualityFlag::Prompt);
    }
    if UNRELATED.is_match(zh) && !EN_UNRELATED.is_match(&en) {
        flags.insert(QualityFlag::Unrelated);
    }
    if (en.starts_with("he ") && zh.starts_with('她'))
        || (en.starts_with("she ") && zh.starts_with('他'))
    {
        flags.insert(QualityFlag::Pronoun);
    }
    flags
}

fn no_followed_by_number_label(rest: &str) -> bool {
    let mut chars = rest.chars();
    if chars.next() != Some('.') {
        return false;
    }
    let remaining: String = chars.collect();
    let trimmed = remaining.trim_start();
    // Python's `re` treats `\d` as a Unicode decimal digit (Nd), including
    // full-width digits but not every character with a numeric property.
    static LEADING_DECIMAL_DIGIT: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"\A\d").expect("decimal digit regex"));
    LEADING_DECIMAL_DIGIT.is_match(trimmed)
}

fn has_triple_repeat(text: &str) -> bool {
    let chars: Vec<char> = text.chars().collect();
    let length = chars.len();
    for span in 4..=length / 3 {
        for start in 0..=length - span * 3 {
            let first = &chars[start..start + span];
            // Python's `.` excludes U+000A by default. Carriage returns and
            // Unicode separators were already matched by the original regex.
            if first.contains(&'\n') {
                continue;
            }
            if first == &chars[start + span..start + span * 2]
                && first == &chars[start + span * 2..start + span * 3]
            {
                return true;
            }
        }
    }
    false
}

/// Pick an alternative only when its warning set is a strict subset of the
/// current best. More warnings can never win; a prompt echo is rejected.
pub fn select<I, T>(
    text: &str,
    candidates: I,
    refs: &[TermReference],
) -> std::result::Result<QualitySelection, QualityError>
where
    I: IntoIterator<Item = T>,
    T: AsRef<str>,
{
    let ranked: Vec<(BTreeSet<QualityFlag>, String)> = candidates
        .into_iter()
        .map(|candidate| candidate.as_ref().to_owned())
        .filter(|candidate| !candidate.is_empty())
        .map(|candidate| (issues(text, &candidate, refs), candidate))
        .collect();
    let Some((mut best, mut result)) = ranked.first().cloned() else {
        return Err(QualityError::EmptyTranslation);
    };
    for (flags, value) in ranked.iter().skip(1) {
        if flags.is_subset(&best) && flags != &best {
            best = flags.clone();
            result = value.clone();
        }
    }
    if best.contains(&QualityFlag::Prompt) {
        return Err(QualityError::PromptEcho);
    }
    let mut flags: Vec<QualityFlag> = best.into_iter().collect();
    flags.sort_by_key(|flag| flag.as_str());
    Ok(QualitySelection {
        text: result,
        flags,
    })
}

#[cfg(test)]
mod tests {
    use super::casefold;

    #[test]
    fn casefold_matches_python_unicode_15_1_for_every_scalar() {
        // Python 3.13 exhaustive digest: FNV-1a over
        // chr(code).casefold().encode("utf-8") + b"\n" for every Unicode scalar.
        const PYTHON_EXHAUSTIVE_DIGEST: u64 = 0xb6348c964e1c7250;

        let mut digest = 0xcbf29ce484222325_u64;
        for code in 0..=0x10ffff {
            let Some(ch) = char::from_u32(code) else {
                continue;
            };
            for byte in casefold(&ch.to_string())
                .bytes()
                .chain(std::iter::once(b'\n'))
            {
                digest ^= u64::from(byte);
                digest = digest.wrapping_mul(0x100000001b3);
            }
        }
        assert_eq!(digest, PYTHON_EXHAUSTIVE_DIGEST);
    }
}
