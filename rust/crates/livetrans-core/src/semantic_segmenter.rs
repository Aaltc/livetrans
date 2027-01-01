//! Rule-based clause and sentence analysis shared by caption locking and
//! translation scheduling.
//!
//! This is a direct port of the original Flutter
//! `lib/services/semantic_segmenter.dart`. It never calls a language model:
//! closed-class word lists, punctuation and script-specific predicate endings
//! decide whether a fragment is a self-contained clause or still waiting for
//! its head, object or predicate.
//!
//! # Offsets
//!
//! Every offset accepted or returned by this module is a **UTF-8 byte offset**
//! into the `&str` passed by the caller. Dart's original API used UTF-16
//! code-unit offsets; the two coincide for ASCII text and differ for other
//! text. All returned ranges are valid Rust string-slice boundaries, so
//! `&text[unit.start..unit.end] == unit.text` and `&text[..end]` is the prefix
//! ending at `end`. Callers needing the Dart number for a prefix can use
//! `text[..offset].encode_utf16().count()`.
//!
//! # Regex portability
//!
//! Dart's `RegExp` follows ECMAScript rules. The port uses the `regex` crate
//! and reproduces the ECMAScript details that matter:
//!
//! * `\d` is ASCII (`[0-9]`), and `\b` is an ASCII word boundary: Dart's
//!   default regex is non-Unicode, so its `\b` does not treat non-ASCII
//!   letters as word characters. Those boundaries are written `(?-u:\b)`.
//! * `\s` follows ECMAScript's whitespace set (Unicode `White_Space` without
//!   U+0085, plus U+FEFF) through an explicit character class.
//! * Dart VM `trim()`, `trimLeft()` and `trimRight()` remove Unicode
//!   `White_Space` plus U+FEFF; the helpers below do the same.
//! * Lookbehind and lookahead are not supported by the `regex` crate. Each
//!   occurrence is rewritten: `_hardStop`'s `\.(?=\s|$)` is checked after a
//!   candidate match, the clause-conjunction lookbehind `(?<![A-Za-z'])`
//!   becomes a check of the preceding character, the `paragraphText`
//!   thousands-separator lookarounds become a character scan, and
//!   `isComplete`'s trailing-dot lookbehinds become a suffix check.
//! * Case-insensitive patterns use the `regex` crate's Unicode simple case
//!   folding; Dart's default `RegExp` is non-Unicode ECMAScript. The patterns
//!   here contain only ASCII letters, so this can differ only for exotic
//!   compatibility characters that canonicalise to ASCII letters.
//!
//! # One difference from Dart
//!
//! Dart's `_englishComplete` reads `withoutLast.last` when the only token is
//! a transitive verb (for example `"make"` passed to `isGrammaticallyComplete`).
//! `withoutLast` is empty there and Dart throws `StateError: No element`. The
//! port treats that case as "not complete" (the value the surrounding rule
//! intends when there is no previous token) and returns `false` instead of
//! panicking.

use std::collections::{BTreeSet, HashSet};
use std::sync::LazyLock;

use regex::{Regex, RegexBuilder};

/// One independently translatable piece of a transcript.
///
/// `start` and `end` are UTF-8 byte offsets (exclusive end) into the string
/// the units were built from, and `&original[start..end] == text`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SemanticUnit {
    pub text: String,
    pub start: usize,
    pub end: usize,
}

impl SemanticUnit {
    pub const fn new(text: String, start: usize, end: usize) -> Self {
        Self { text, start, end }
    }
}

/// Lightweight, rule-based clause and sentence analysis.
///
/// Every function is an associated function, mirroring the original Dart
/// `abstract final class`. `language` is a language hint (`"en"`, `"ja"`,
/// `"zh"`, or a tag starting with one of those); pass `""` to auto-detect
/// from the text, just like the Dart default `language = ''`.
pub struct SemanticSegmenter;

// ---------------------------------------------------------------- word lists

const ABBREVIATIONS: &[&str] = &[
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "eg", "ie", "fig", "dept",
    "inc", "ltd", "co", "corp", "approx", "est", "vol", "ch", "pp", "gen", "col", "lt", "cmdr",
    "sgt", "capt", "rev", "hon", "phd", "md", "gov", "pres", "ave", "blvd", "rd",
];

const FINITE_WORDS: &str = "am welcome is are was were be been being have has had do does did will would shall should can could may might must need dare ought not go goes went gone come comes came get gets got gotten make makes made take takes took taken give gives gave given see sees saw seen look looks looked want wants wanted like likes liked love loves loved hate hates hated know knows knew known think thinks thought say says said tell tells told ask asks asked feel feels felt find finds found leave leaves left keep keeps kept let put puts write writes wrote written read reads meet meets met call calls called seem seems seemed work works worked use uses used try tries tried start starts started stop stops stopped help helps helped talk talks talked turn turns turned show shows showed shown hear hears heard play plays played run runs ran move moves moved believe believes believed bring brings brought happen happens happened stand stands stood sit sits sat lose loses lost pay pays paid understand understands understood remember remembers remembered forget forgets forgot forgotten mean means meant agree agrees agreed realize realizes realized arrive arrives arrived buy buys bought eat eats ate eaten drink drinks drank drive drives drove driven choose chooses chose chosen open opens opened close closes closed finish finishes finished wait waits waited watch watches watched sleep sleeps slept walk walks walked stay stays stayed continue continues continued explain explains explained describe describes described develop develops developed create creates created build builds built provide provides provided follow follows followed decide decides decided hope hopes hoped wish wishes wished plan plans planned prepare prepares prepared teach teaches taught learn learns learned study studies studied live lives lived die dies died pass passes passed reach reaches reached return returns returned visit visits visited send sends sent spend spends spent win wins won wear wears wore worn carry carries carried catch catches caught hold holds held begin begins began begun end ends ended change changes changed grow grows grew grown offer offers offered appear appears appeared include includes included consider considers considered expect expects expected suggest suggests suggested allow allows allowed require requires required report reports reported become becomes became cover covers covered improve improves improved increase increases increased reduce reduces reduced avoid avoids avoided enjoy enjoys enjoyed check checks checked discuss discusses discussed share shares shared save saves saved load loads loaded install installs installed update updates updated delete deletes deleted download downloads downloaded upload uploads uploaded test tests tested fix fixes fixed add adds added remove removes removed select selects selected click clicks clicked press presses pressed search searches searched print prints printed thank thanks thanked";

const DANGLING: &str = "a an the of to in on at for with by from about into onto over under between among through during without within against upon toward towards after before since until till than as and but or so yet nor if unless although though while whereas because when whenever where wherever whether that which who whom whose this these those my your his her its our their some any each every no another other such very too more most less least is are was were am be been being have has had do does did will would shall should can could may might must not";

const TRANSITIVE: &str = "make makes made take takes took taken give gives gave given bring brings brought put puts keep keeps kept find finds found see sees saw seen get gets got gotten need needs needed want wants wanted like likes liked love loves loved hate hates hated know knows knew known think thinks thought believe believes believed tell tells told show shows showed shown ask asks asked call calls called help helps helped try tries tried use uses used buy buys bought pay pays paid send sends sent read reads write writes wrote written open opens opened close closes closed start starts started stop stops stopped finish finishes finished enjoy enjoys enjoyed avoid avoids avoided decide decides decided sell sells sold build builds built create creates created hold holds held carry carries carried catch catches caught choose chooses chose chosen drive drives drove driven eat eats ate eaten drink drinks drank forget forgets forgot forgotten remember remembers remembered understand understands understood watch watches watched wear wears wore won win wins lose loses lost mean means meant feel feels felt hear hears heard visit visits visited meet meets met thank thanks thanked become becomes became discuss discusses discussed describe describes described explain explains explained include includes included consider considers considered expect expects expected suggest suggests suggested allow allows allowed require requires required report reports reported improve improves improved increase increases increased reduce reduces reduced check checks checked share shares shared save saves saved load loads loaded install installs installed update updates updated delete deletes deleted download downloads downloaded upload uploads uploaded test tests tested fix fixes fixed add adds added remove removes removed select selects selected click clicks clicked press presses pressed search searches searched print prints printed offer offers offered provide provides provided follow follows followed prepare prepares prepared teach teaches taught learn learns learned study studies studied pass passes passed reach reaches reached spend spends spent begin begins began end ends ended cover covers covered";

static FINITE: LazyLock<HashSet<&'static str>> =
    LazyLock::new(|| FINITE_WORDS.split(' ').collect());
static DANGLING_SET: LazyLock<HashSet<&'static str>> =
    LazyLock::new(|| DANGLING.split(' ').collect());
static TRANSITIVE_SET: LazyLock<HashSet<&'static str>> =
    LazyLock::new(|| TRANSITIVE.split(' ').collect());

const ENERS: &[&str] = &[
    "hello",
    "hi",
    "hey",
    "thanks",
    "thank you",
    "yes",
    "no",
    "okay",
    "ok",
    "sure",
    "right",
    "well",
    "sorry",
    "please",
    "goodbye",
    "bye",
    "welcome",
    "congratulations",
    "good morning",
    "good afternoon",
    "good evening",
    "good night",
    "good luck",
    "see you",
    "excuse me",
    "of course",
];

const DETERMINERS: &[&str] = &[
    "a", "an", "the", "this", "that", "these", "those", "my", "your", "his", "her", "its", "our",
    "their", "some", "any", "each", "every", "another",
];

const RELATIVES: &[&str] = &["who", "whom", "whose", "which", "that"];

const WH_OBJECT_CLAUSE: &[&str] = &["what", "whatever", "whoever", "whichever"];

const SUBJECT_PRONOUNS: &[&str] = &["i", "you", "he", "she", "it", "we", "they"];

const EN_SUBORDINATORS: &[&str] = &[
    "because",
    "although",
    "though",
    "while",
    "if",
    "unless",
    "since",
    "when",
    "whenever",
    "whereas",
    "however",
    "therefore",
    "then",
    "as",
];

const EN_COORDINATORS: &[&str] = &["and", "but", "or", "so", "yet", "nor"];

const EN_RELATIVE: &[&str] = &["which", "who", "whom", "whose", "that"];

const EN_CLAUSE_STARTS: &[&str] = &[
    "i", "you", "he", "she", "it", "we", "they", "there", "this", "that", "these", "those", "the",
    "a", "an", "my", "your", "his", "her", "its", "our", "their", "some", "any", "each", "every",
    "no", "another", "not", "is", "are", "was", "were", "am", "be", "been", "being", "have", "has",
    "had", "do", "does", "did", "will", "would", "shall", "should", "can", "could", "may", "might",
    "must", "then", "now", "also", "just", "still", "instead", "finally", "first", "next",
    "perhaps", "maybe",
];

const JA_BAD_SUFFIXES: &[&str] = &[
    "けど",
    "けれど",
    "けれども",
    "のに",
    "ので",
    "ながら",
    "たり",
    "から",
    "まで",
    "より",
    "など",
    "ほど",
    "くらい",
    "ばかり",
    "って",
];

const ZH_DANGLING_SUFFIXES: &[&str] = &[
    "的", "地", "得", "和", "与", "及", "或", "但", "但是", "而", "而且", "并且", "并", "且",
    "因为", "所以", "如果", "虽然", "尽管", "然后", "于是", "在", "从", "对", "对于", "关于", "把",
    "被", "向", "给", "跟", "为", "为了", "到", "至", "以及", "或者", "还是", "让", "使", "令",
    "将", "将会", "就", "还", "也", "都", "才", "很", "更", "最", "太", "不", "没", "别", "能",
    "会", "要", "想", "可", "可以", "应该", "通过", "按照", "随着", "由于", "比如", "例如",
];

// ------------------------------------------------------------ shared helpers

#[derive(Clone, Copy, PartialEq, Eq)]
enum Lang {
    En,
    Ja,
    Zh,
}

fn language_for(language: &str, text: &str) -> Lang {
    let lowered = language.to_lowercase();
    if lowered.starts_with("ja") {
        return Lang::Ja;
    }
    if lowered.starts_with("zh") {
        return Lang::Zh;
    }
    if lowered.starts_with("en") {
        return Lang::En;
    }
    if text
        .chars()
        .any(|character| ('\u{3040}'..='\u{30ff}').contains(&character))
    {
        return Lang::Ja;
    }
    if text
        .chars()
        .any(|character| ('\u{3400}'..='\u{9fff}').contains(&character))
    {
        return Lang::Zh;
    }
    Lang::En
}

/// Unicode `White_Space` plus U+FEFF, the set removed by Dart VM trimming.
fn is_dart_whitespace(character: char) -> bool {
    character.is_whitespace() || character == '\u{feff}'
}

fn trim_dart(text: &str) -> &str {
    text.trim_matches(is_dart_whitespace)
}

fn trim_start_dart(text: &str) -> &str {
    text.trim_start_matches(is_dart_whitespace)
}

fn trim_end_dart(text: &str) -> &str {
    text.trim_end_matches(is_dart_whitespace)
}

/// The ECMAScript `\s` set: Unicode `White_Space` without U+0085 NEXT LINE,
/// plus U+FEFF ZERO WIDTH NO-BREAK SPACE. Dart's `RegExp(r'\s')` uses it.
fn is_ecmascript_whitespace(character: char) -> bool {
    matches!(
        character,
        '\u{0009}'..='\u{000d}'
            | '\u{0020}'
            | '\u{00a0}'
            | '\u{1680}'
            | '\u{2000}'..='\u{200a}'
            | '\u{2028}'
            | '\u{2029}'
            | '\u{202f}'
            | '\u{205f}'
            | '\u{3000}'
            | '\u{feff}'
    )
}

/// Character-class body equivalent to [`is_ecmascript_whitespace`], for use
/// inside `[...]` in the regexes below.
const ECMA_WS_CLASS: &str = r"\x09\x0A\x0B\x0C\x0D\x20\x{00A0}\x{1680}\x{2000}-\x{200A}\x{2028}\x{2029}\x{202F}\x{205F}\x{3000}\x{FEFF}";

/// Replaces the `§` placeholder in a pattern with [`ECMA_WS_CLASS`].
fn with_ws_class(pattern: &str) -> String {
    pattern.replace('§', ECMA_WS_CLASS)
}

fn is_ascii_word(character: char) -> bool {
    character.is_ascii_alphanumeric() || character == '_'
}

/// `_closing` from the Dart source.
fn is_closing(character: char) -> bool {
    matches!(
        character,
        '"' | '\'' | ')' | ']' | '”' | '’' | '」' | '』' | '）'
    )
}

// ------------------------------------------------------------------ patterns

struct Patterns {
    discourse: Regex,
    discourse_break_word: Regex,
    introducer: Regex,
    finite_tail: Regex,
    discourse_clause_after: Regex,
    whitespace_run: Regex,
    hard_stop: Regex,
    expansion_nt: Regex,
    expansion_re: Regex,
    expansion_ve: Regex,
    expansion_ll: Regex,
    expansion_d: Regex,
    expansion_m: Regex,
    expansion_s: Regex,
    ascii_words: Regex,
    ascii_words_apostrophe: Regex,
    terminal_end: Regex,
    japanese_endings: Regex,
    japanese_polite_endings: Regex,
    english_punctuation: Regex,
    japanese_punctuation: Regex,
    chinese_punctuation: Regex,
    english_conjunctions: Regex,
    japanese_conjunctions: Regex,
    chinese_conjunctions: Regex,
    chinese_starters: Regex,
}

fn compile(pattern: &str) -> Regex {
    Regex::new(pattern).expect("semantic segmenter patterns are static and valid")
}

impl Patterns {
    fn new() -> Self {
        let ci = |pattern: &str| {
            RegexBuilder::new(pattern)
                .case_insensitive(true)
                .build()
                .expect("semantic segmenter patterns are static and valid")
        };
        Self {
            discourse: ci(
                r"(?-u:\b)(?:on the other hand|for example|in addition|for number (?:[0-9]+|one|two|three|four|five)|so|but|however|therefore|although|though|because|meanwhile|instead|first|secondly|finally)(?-u:\b)",
            ),
            discourse_break_word: ci(
                r"^(?:however|therefore|meanwhile|instead|first|secondly|finally|for example|in addition|on the other hand)$",
            ),
            introducer: ci(&with_ws_class(
                r"^(?:for number (?:[0-9]+|one|two|three|four|five)|for example|in addition|on the other hand|first|secondly|finally|however|therefore|meanwhile)[§]*,?$",
            )),
            finite_tail: ci(&with_ws_class(
                r"^(?:that|this|it|i|you|we|they|he|she)[§]+(?:might|may|can|could|will|would|should|is|are|was|were|have|has|do|did)(?-u:\b)",
            )),
            discourse_clause_after: ci(&with_ws_class(
                r"^[§]*,?[§]*(?:I|you|we|they|he|she|it|the|this|that)(?-u:\b)",
            )),
            whitespace_run: compile(&with_ws_class(r"[§]+")),
            hard_stop: compile(r#"(?:[。！？!?…]+|\.)["'”’」』）)\]]*"#),
            expansion_nt: ci("n't"),
            expansion_re: ci("'re"),
            expansion_ve: ci("'ve"),
            expansion_ll: ci("'ll"),
            expansion_d: ci("'d"),
            expansion_m: ci("'m"),
            expansion_s: ci(
                r"(?-u:\b)(?:it|that|what|he|she|there|here|who|where|how|when)'s(?-u:\b)",
            ),
            ascii_words: compile(r"[A-Za-z]+"),
            ascii_words_apostrophe: compile(r"[A-Za-z']+"),
            terminal_end: compile(r#"[.!?…]+["'”’»」』)\]]*$"#),
            japanese_endings: compile(r"[るうくぐすつぬぶむた い てばしみきりぎび]$"),
            japanese_polite_endings: compile(
                r"(です|ます|でした|ました|ません|だ|だった|ない|なかった|ましょう|ください)$",
            ),
            english_punctuation: compile("[,;:—–]"),
            japanese_punctuation: compile("[、，,；;：:—–]"),
            chinese_punctuation: compile("[，,；;：:—–]"),
            english_conjunctions: ci(
                r"(?:and|but|or|so|yet|nor|because|although|though|while|if|unless|since|when|whereas|however|therefore|then)(?-u:\b)",
            ),
            japanese_conjunctions: compile(
                "(?:しかし|でも|だから|それで|そして|また|ところが|ただし|つまり|一方|次に|その後)",
            ),
            chinese_conjunctions: compile(
                "(?:但是|但|不过|然而|所以|因此|于是|然后|而且|并且|因为|由于|如果|虽然|尽管|只要|只有|无论|不管|即使|要是|同时|此外|另外|当然|其实|例如|比如|首先|其次|最后|也就是说)",
            ),
            chinese_starters: compile(
                "^(?:但是|但|不过|然而|所以|因此|于是|然后|而且|并且|而|因为|由于|如果|虽然|尽管|当|只要|只有|无论|不管|即使|要是|同时|此外|另外|当然|其实|例如|比如|首先|其次|最后|也就是|我|你|他|她|它|我们|你们|他们|她们|大家|这|那|其|正|就|也|还|又|再|已经|曾经|先|后来)",
            ),
        }
    }
}

static PATTERNS: LazyLock<Patterns> = LazyLock::new(Patterns::new);

// ------------------------------------------------------------ private helpers

/// Port of `_abbreviated(text, dot)`. `dot` is a byte index at an ASCII `.`.
fn abbreviated(text: &str, dot: usize) -> bool {
    let before = &text[..dot];
    // A separator can be a multi-byte scalar (e.g. an emoji or em dash).
    let word = before
        .rsplit(|c: char| !c.is_ascii_alphabetic())
        .next()
        .unwrap_or_default();
    if word.is_empty() {
        return false;
    }
    if word.eq_ignore_ascii_case("no") {
        let after = trim_start_matches_ecmascript(&text[dot + 1..]);
        if after
            .chars()
            .next()
            .is_some_and(|character| character.is_ascii_digit())
        {
            return true;
        }
    }
    // Initials ("J. K.", "U.S.") and known abbreviations never end a sentence.
    if word.len() == 1 && word == word.to_ascii_uppercase().as_str() {
        return true;
    }
    ABBREVIATIONS.contains(&word.to_ascii_lowercase().as_str())
}

fn trim_start_matches_ecmascript(text: &str) -> &str {
    text.trim_start_matches(is_ecmascript_whitespace)
}

/// Port of `_expand`: contractions become separate words so the finite-verb
/// scan below sees them. The replacement for a listed pronoun + `'s` is the
/// literal `" is"` (it replaces the whole match, pronoun included), exactly as
/// in the Dart source.
fn expand(text: &str) -> String {
    let patterns = &*PATTERNS;
    let mut output = patterns.expansion_nt.replace_all(text, " not").into_owned();
    output = patterns
        .expansion_re
        .replace_all(&output, " are")
        .into_owned();
    output = patterns
        .expansion_ve
        .replace_all(&output, " have")
        .into_owned();
    output = patterns
        .expansion_ll
        .replace_all(&output, " will")
        .into_owned();
    output = patterns
        .expansion_d
        .replace_all(&output, " would")
        .into_owned();
    output = patterns
        .expansion_m
        .replace_all(&output, " am")
        .into_owned();
    patterns
        .expansion_s
        .replace_all(&output, " is")
        .into_owned()
}

fn is_finite_token(token: &str) -> bool {
    if FINITE.contains(token) {
        return true;
    }
    if token.len() > 4
        && token.ends_with("ed")
        && !matches!(
            token,
            "red" | "bed" | "need" | "seed" | "feed" | "speed" | "hundred" | "indeed"
        )
    {
        return true;
    }
    if token.ends_with('s') && token.len() > 3 {
        let base = &token[..token.len() - 1];
        if FINITE.contains(base) {
            return true;
        }
        if token.ends_with("es") && FINITE.contains(&token[..token.len() - 2]) {
            return true;
        }
        if let Some(stem) = token.strip_suffix("ies") {
            let plural_base = format!("{stem}y");
            if FINITE.contains(plural_base.as_str()) {
                return true;
            }
        }
    }
    false
}

fn finite_present(tokens: &[&str]) -> bool {
    tokens.iter().any(|token| is_finite_token(token))
}

/// A subject followed only by a relative predicate ("The man who lives next
/// door") still has no main verb. Once the relative clause contains a second
/// finite verb ("...is a doctor"), or the main clause already had a predicate
/// before the relative pronoun, the fragment is complete.
fn orphan_relative_clause(tokens: &[&str]) -> bool {
    let Some(index) = tokens.iter().position(|token| RELATIVES.contains(token)) else {
        return false;
    };
    if index == 0 {
        return false;
    }
    if finite_present(&tokens[..index]) {
        return false;
    }
    tokens[index + 1..]
        .iter()
        .filter(|token| is_finite_token(token))
        .count()
        < 2
}

/// Port of `_englishComplete(core)`.
fn english_complete(core: &str) -> bool {
    let patterns = &*PATTERNS;
    let expanded = expand(core).to_lowercase();
    let tokens: Vec<&str> = patterns
        .ascii_words
        .find_iter(&expanded)
        .map(|matched| matched.as_str())
        .collect();
    if tokens.is_empty() {
        return false;
    }
    let joined = tokens.join(" ");
    if ENERS.contains(&joined.as_str()) {
        return true;
    }
    let last = tokens[tokens.len() - 1];
    if DANGLING_SET.contains(last) {
        return false;
    }
    if orphan_relative_clause(&tokens) {
        return false;
    }
    // "the show", "a test" and similar nouns are not dangling transitive
    // verbs. A determiner immediately before the final word is strong enough
    // evidence that it heads a noun phrase.
    let determined_noun = tokens.len() > 1 && DETERMINERS.contains(&tokens[tokens.len() - 2]);
    if TRANSITIVE_SET.contains(last) && !determined_noun {
        // A transitive verb at the apparent end is normally a reason to wait.
        // Two common English patterns put its object in front of it and are
        // complete sentences, however: a free relative object ("That is what
        // we need.") and an object relative with its pronoun or marker omitted
        // ("This is the book I bought.").
        let without_last = &tokens[..tokens.len() - 1];
        // Dart evaluates `withoutLast.last` unconditionally here and throws
        // StateError when `tokens.len() == 1`. Treat the empty case as "no
        // object relative" (incomplete) instead of panicking.
        let Some(&previous) = without_last.last() else {
            return false;
        };
        let has_wh_object = without_last
            .iter()
            .any(|token| WH_OBJECT_CLAUSE.contains(token))
            && finite_present(without_last);
        let has_object_relative =
            SUBJECT_PRONOUNS.contains(&previous) && finite_present(&tokens[..tokens.len() - 2]);
        if !has_wh_object && !has_object_relative {
            return false;
        }
    }
    if finite_present(&tokens) {
        return true;
    }
    // A closed verb list cannot contain every English verb. Once a structurally
    // safe clause already ends in terminal punctuation, trust that sentence
    // boundary rather than holding arbitrary complete speech until the timeout.
    patterns.terminal_end.is_match(trim_dart(core))
}

/// Port of `_japaneseComplete(core)`.
fn japanese_complete(core: &str) -> bool {
    if core.is_empty() {
        return false;
    }
    let Some(last) = core.chars().next_back() else {
        return false;
    };
    if "はをにへともやの".contains(last) {
        return false;
    }
    for suffix in JA_BAD_SUFFIXES {
        if core.ends_with(*suffix) {
            return false;
        }
    }
    let patterns = &*PATTERNS;
    if patterns.japanese_endings.is_match(core) {
        return true;
    }
    patterns.japanese_polite_endings.is_match(core)
}

/// Port of `_chineseComplete(core)`. Dart measures `core.length` in UTF-16
/// code units, so a single astral character has length 2 there; `encode_utf16`
/// keeps that behaviour.
fn chinese_complete(core: &str) -> bool {
    if core.encode_utf16().count() < 2 {
        return false;
    }
    for suffix in ZH_DANGLING_SUFFIXES {
        if core.ends_with(*suffix) {
            return false;
        }
    }
    true
}

/// Port of `_core(prefix)`.
///
/// The Dart regexes are `[,\s;:—–、，；：]+$`, then `["'”’」』）)\]]+$`, then
/// `trimRight()`. Trimming those trailing sets one after another is equivalent.
fn core_text(prefix: &str) -> &str {
    let without_trailing_punctuation = prefix.trim_end_matches(|character: char| {
        matches!(
            character,
            ',' | ';' | ':' | '—' | '–' | '、' | '，' | '；' | '：'
        ) || is_ecmascript_whitespace(character)
    });
    let without_closing = without_trailing_punctuation.trim_end_matches(|character: char| {
        matches!(
            character,
            '"' | '\'' | '”' | '’' | '」' | '』' | '）' | ')' | ']'
        )
    });
    trim_end_dart(without_closing)
}

fn clause_complete(prefix: &str, lang: Lang) -> bool {
    let core = core_text(prefix);
    if core.is_empty() {
        return false;
    }
    match lang {
        Lang::En => english_complete(core),
        Lang::Ja => japanese_complete(core),
        Lang::Zh => chinese_complete(core),
    }
}

/// Port of `_safeAfter(text, end, lang)`. The clause conjunction lookbehind
/// `(?<![A-Za-z'])` from `clauseBreaks` is evaluated by the caller before this
/// function is reached.
fn safe_after(text: &str, end: usize, lang: Lang) -> bool {
    let patterns = &*PATTERNS;
    let rest = trim_start_dart(&text[end..]);
    if rest.is_empty() {
        return false;
    }
    match lang {
        Lang::En => {
            let Some(first) = patterns
                .ascii_words_apostrophe
                .find(rest)
                .map(|matched| matched.as_str())
            else {
                return true;
            };
            if first != first.to_lowercase().as_str() {
                // A new capitalised clause.
                return true;
            }
            let lower = first.to_lowercase();
            if EN_RELATIVE.contains(&lower.as_str()) {
                return false;
            }
            if EN_SUBORDINATORS.contains(&lower.as_str()) {
                let after = trim_start_dart(&rest[first.len()..]);
                return !after.is_empty()
                    && !after
                        .chars()
                        .next()
                        .is_some_and(|character| character.is_ascii_digit());
            }
            if EN_COORDINATORS.contains(&lower.as_str()) {
                let after = trim_start_dart(&rest[first.len()..]);
                let Some(next) = patterns
                    .ascii_words_apostrophe
                    .find(after)
                    .map(|matched| matched.as_str())
                else {
                    return false;
                };
                if next == next.to_uppercase().as_str() {
                    return true;
                }
                let next_lower = next.to_lowercase();
                return EN_CLAUSE_STARTS.contains(&next_lower.as_str()) || next_lower == "that";
            }
            false
        }
        Lang::Ja => !rest
            .chars()
            .next()
            .is_some_and(|character| "をにへともの".contains(character)),
        Lang::Zh => patterns.chinese_starters.is_match(rest),
    }
}

/// `RegExp(r'[。！？!?]$|(?<![A-Za-z])\.$|(?<=[A-Za-z]{2})\.$')` without
/// lookbehind. A final `.` is authoritative unless exactly one ASCII letter
/// immediately precedes it.
fn ends_with_authoritative_stop(trimmed: &str) -> bool {
    let mut characters = trimmed.chars().rev();
    match characters.next() {
        Some('。' | '！' | '？' | '!' | '?') => true,
        Some('.') => match characters.next() {
            None => true,
            Some(previous) => {
                !previous.is_ascii_alphabetic()
                    || characters
                        .next()
                        .is_some_and(|character| character.is_ascii_alphabetic())
            }
        },
        _ => false,
    }
}

// --------------------------------------------------------------- public API

impl SemanticSegmenter {
    /// Whether the trimmed text is a discourse introducer, e.g. `"However,"`,
    /// `"For example"`, `"On the other hand"`, `"for number 3"`.
    pub fn is_discourse_intro(text: &str) -> bool {
        PATTERNS.introducer.is_match(trim_dart(text))
    }

    /// Offsets in the original ASR snapshot. No audio-batch or word-count
    /// cuts. Mirrors Dart `paragraphBreaks`.
    pub fn paragraph_breaks(text: &str) -> Vec<usize> {
        let patterns = &*PATTERNS;
        let mut candidates: BTreeSet<usize> = Self::sentence_ends(text, "en").into_iter().collect();
        let clauses: HashSet<usize> = Self::clause_breaks(text, "en").into_iter().collect();
        for (comma_start, _) in text.match_indices(',') {
            let comma_end = comma_start + 1;
            if comma_start > 0
                && comma_end < text.len()
                && text[..comma_start]
                    .chars()
                    .next_back()
                    .is_some_and(|character| character.is_ascii_digit())
                && text[comma_end..]
                    .chars()
                    .next()
                    .is_some_and(|character| character.is_ascii_digit())
            {
                continue;
            }
            let previous = candidates
                .range(..comma_start)
                .next_back()
                .copied()
                .unwrap_or(0);
            let head = trim_dart(&text[previous..comma_start]);
            let tail = trim_start_dart(&text[comma_end..]);
            let finite_tail = patterns.finite_tail.is_match(tail);
            if patterns.introducer.is_match(head)
                || clauses.contains(&comma_end)
                || (finite_tail && Self::is_grammatically_complete(head, "en"))
            {
                candidates.insert(comma_end);
            }
        }
        for matched in patterns.discourse.find_iter(text) {
            if matched.start() == 0 {
                continue;
            }
            let left = trim_end_dart(&text[..matched.start()]);
            if Self::is_grammatically_complete(left, "en")
                && clauses.contains(&matched.start())
                && patterns.whitespace_run.split(left).count() >= 4
            {
                candidates.insert(matched.start());
            }
            // A discourse adverb introduces a new utterance only after a
            // closed predicate. "so much", "first book" and subordinate
            // attachments stay.
            if patterns.discourse_break_word.is_match(matched.as_str())
                && Self::is_grammatically_complete(left, "en")
                && patterns
                    .discourse_clause_after
                    .is_match(&text[matched.end()..])
            {
                candidates.insert(matched.start());
            }
        }
        candidates
            .into_iter()
            .filter(|&candidate| candidate > 0 && !trim_dart(&text[candidate..]).is_empty())
            .collect()
    }

    /// Port of `paragraphText`: removes thousands separators, turns remaining
    /// commas into spaces, collapses whitespace runs and trims.
    pub fn paragraph_text(text: &str) -> String {
        let characters: Vec<char> = text.chars().collect();
        let mut without_thousands_separators = String::with_capacity(text.len());
        for (index, &character) in characters.iter().enumerate() {
            // Dart: replaceAll(RegExp(r'(?<=\d),(?=\d{3}\b)'), '') with ASCII
            // \d and ASCII \b.
            let thousands_separator = character == ','
                && index > 0
                && characters[index - 1].is_ascii_digit()
                && index + 3 < characters.len()
                && characters[index + 1].is_ascii_digit()
                && characters[index + 2].is_ascii_digit()
                && characters[index + 3].is_ascii_digit()
                && (index + 4 == characters.len() || !is_ascii_word(characters[index + 4]));
            if !thousands_separator {
                without_thousands_separators.push(character);
            }
        }
        let spaced = without_thousands_separators.replace(',', " ");
        let collapsed = PATTERNS.whitespace_run.replace_all(&spaced, " ");
        trim_dart(collapsed.as_ref()).to_owned()
    }

    /// End offsets (exclusive) of complete sentences in `text`. Terminal
    /// punctuation plus an abbreviation filter, the same contract caption
    /// locking always relied on. `language` is accepted for API parity with
    /// Dart but, as there, is not used by this function.
    pub fn sentence_ends(text: &str, _language: &str) -> Vec<usize> {
        let patterns = &*PATTERNS;
        let mut ends = Vec::new();
        for matched in patterns.hard_stop.find_iter(text) {
            let value = matched.as_str();
            if value.starts_with('.') {
                // Dart: \.(?=\s|$). The candidate rewrite matches a dot plus
                // any following closing characters; an actual match can only
                // be a single dot directly followed by ECMAScript whitespace
                // or the end of input.
                if value != "." {
                    continue;
                }
                let next = text[matched.end()..].chars().next();
                if !(next.is_none() || next.is_some_and(is_ecmascript_whitespace)) {
                    continue;
                }
                if abbreviated(text, matched.start()) {
                    continue;
                }
            }
            ends.push(matched.end());
        }
        ends
    }

    /// End offsets of natural clause boundaries that pass the completeness and
    /// attachment checks. These are the only places a long sentence may be
    /// translated early or split for subtitles.
    pub fn clause_breaks(text: &str, language: &str) -> Vec<usize> {
        let patterns = &*PATTERNS;
        let trimmed = trim_end_dart(text);
        let lang = language_for(language, trimmed);
        let mut ends: BTreeSet<usize> = BTreeSet::new();
        let punctuation = match lang {
            Lang::En => &patterns.english_punctuation,
            Lang::Ja => &patterns.japanese_punctuation,
            Lang::Zh => &patterns.chinese_punctuation,
        };
        for matched in punctuation.find_iter(trimmed) {
            let mut end = matched.end();
            for character in trimmed[matched.end()..].chars() {
                if is_closing(character) {
                    end += character.len_utf8();
                } else {
                    break;
                }
            }
            if end < trimmed.len() {
                ends.insert(end);
            }
        }
        match lang {
            Lang::En => {
                for matched in patterns.english_conjunctions.find_iter(trimmed) {
                    // Dart: (?<![A-Za-z'])(?:and|but|...)\b
                    let preceded_by_letter_or_apostrophe = trimmed[..matched.start()]
                        .chars()
                        .next_back()
                        .is_some_and(|character| {
                            character.is_ascii_alphabetic() || character == '\''
                        });
                    if !preceded_by_letter_or_apostrophe && matched.start() > 0 {
                        ends.insert(matched.start());
                    }
                }
            }
            Lang::Ja => {
                for matched in patterns.japanese_conjunctions.find_iter(trimmed) {
                    if matched.start() > 0 {
                        ends.insert(matched.start());
                    }
                }
            }
            Lang::Zh => {
                for matched in patterns.chinese_conjunctions.find_iter(trimmed) {
                    if matched.start() > 0 {
                        ends.insert(matched.start());
                    }
                }
            }
        }
        let mut result = Vec::new();
        for end in ends {
            if end == 0 || end >= trimmed.len() {
                continue;
            }
            if !safe_after(trimmed, end, lang) {
                continue;
            }
            if !clause_complete(&trimmed[..end], lang) {
                continue;
            }
            result.push(end);
        }
        result
    }

    /// Whether `text` is a self-contained clause/sentence on its own.
    pub fn is_complete(text: &str, language: &str) -> bool {
        let trimmed = trim_dart(text);
        if trimmed.is_empty() {
            return false;
        }
        if ends_with_authoritative_stop(trimmed) {
            return true;
        }
        clause_complete(trimmed, language_for(language, trimmed))
    }

    /// Grammar-only completeness check for subtitle buffering.
    ///
    /// Unlike [`Self::is_complete`], terminal punctuation is not a shortcut:
    /// the same lightweight clause rules decide whether the fragment has a
    /// self-contained predicate and does not end in a dangling word.
    pub fn is_grammatically_complete(text: &str, language: &str) -> bool {
        let trimmed = trim_dart(text);
        if trimmed.is_empty() {
            return false;
        }
        clause_complete(trimmed, language_for(language, trimmed))
    }

    /// Safe sentence or clause boundary, independent of available display
    /// width. Returns `None` when there is no boundary before the end.
    pub fn preview_end(text: &str, language: &str) -> Option<usize> {
        let value = trim_end_dart(text);
        if let Some(end) = Self::sentence_ends(value, language)
            .into_iter()
            .rfind(|&index| index < value.len())
        {
            return Some(end);
        }
        Self::clause_breaks(value, language)
            .into_iter()
            .rfind(|&index| index < value.len())
    }

    /// Sentence-then-clause segmentation into trimmed translatable units with
    /// byte offsets into `text`.
    pub fn units(text: &str, language: &str) -> Vec<SemanticUnit> {
        let mut result = Vec::new();
        let mut start = 0;
        let mut sentence_ends: BTreeSet<usize> =
            Self::sentence_ends(text, language).into_iter().collect();
        sentence_ends.insert(text.len());
        for end in sentence_ends {
            let segment = &text[start..end];
            let mut clause_ends: BTreeSet<usize> =
                Self::clause_breaks(segment, language).into_iter().collect();
            clause_ends.insert(segment.len());
            let mut left = 0;
            for right in clause_ends {
                let piece = trim_dart(&segment[left..right]);
                if !piece.is_empty() {
                    let relative = left
                        + segment[left..]
                            .find(piece)
                            .expect("a trimmed piece occurs inside its own segment");
                    let offset = start + relative;
                    result.push(SemanticUnit {
                        text: piece.to_owned(),
                        start: offset,
                        end: offset + piece.len(),
                    });
                }
                left = right;
            }
            start = end;
        }
        result
    }
}
