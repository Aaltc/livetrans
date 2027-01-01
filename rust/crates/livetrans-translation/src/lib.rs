//! Rust-owned boundary for LiveTrans' fixed offline English → Simplified Chinese
//! translation engine.
//!
//! CTranslate2 and SentencePiece remain the mature native third-party engines.
//! This crate owns request validation, model-file validation, the pinned target
//! language prefix, inference options, output cleanup and an explicit error
//! contract for unsupported translation directions.
//!
//! The original dictionary/conversation evidence, optional read-only phrase
//! memory and quality flag/selection rules are first-party logic implemented in
//! Rust, including the final translation path's three neural hypotheses and the
//! provisional streaming token callback.

use std::path::Path;

use anyhow::{Context, Result, anyhow, bail};
use ct2rs::{
    ComputeType, Config, Device, GenerationStepResult, Tokenizer, TranslationOptions, Translator,
};
use regex::Regex;
use sentencepiece::SentencePieceProcessor;
use std::sync::{LazyLock, Mutex};

pub mod memory;
pub mod quality;
pub mod worker;

pub const MODEL_NAME: &str = "Helsinki-NLP/opus-mt-en-zh";
pub const TARGET_LANGUAGE_TOKEN: &str = ">>cmn_Hans<<";
pub const REQUIRED_FILES: [&str; 6] = [
    "model.bin",
    "config.json",
    "shared_vocabulary.json",
    "source.spm",
    "target.spm",
    "LICENSE",
];
pub const MAX_SOURCE_PIECES: usize = 500;

/// A validated, normalized request for the one supported translation task.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TranslationRequest {
    pub source_language: &'static str,
    pub target_language: &'static str,
    pub text: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TranslationRequestError {
    UnsupportedSourceLanguage(String),
    UnsupportedTargetLanguage(String),
    EmptyText,
    TextTooLong { pieces: usize, maximum: usize },
    InvalidText(String),
}

impl std::fmt::Display for TranslationRequestError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnsupportedSourceLanguage(language) => write!(
                f,
                "仅支持英语到简体中文的翻译任务：源语言必须为英语（收到 {language:?}）"
            ),
            Self::UnsupportedTargetLanguage(language) => write!(
                f,
                "仅支持英语到简体中文的翻译任务：目标语言必须为简体中文（收到 {language:?}）"
            ),
            Self::EmptyText => write!(f, "翻译文本不能为空"),
            Self::TextTooLong { pieces, maximum } => write!(
                f,
                "待翻译文本过长，无法作为单个语义片段翻译（{pieces} 个词片，上限 {maximum}）"
            ),
            Self::InvalidText(reason) => write!(f, "翻译请求无效：{reason}"),
        }
    }
}

impl std::error::Error for TranslationRequestError {}

pub fn normalize_source_language(value: &str) -> Result<(), TranslationRequestError> {
    let language = value.trim().to_lowercase().replace('_', "-");
    if matches!(language.as_str(), "en" | "en-us" | "en-gb") {
        Ok(())
    } else {
        Err(TranslationRequestError::UnsupportedSourceLanguage(
            value.to_owned(),
        ))
    }
}

pub fn normalize_target_language(value: &str) -> Result<(), TranslationRequestError> {
    let language = value.trim().to_lowercase().replace('_', "-");
    if matches!(
        language.as_str(),
        "zh" | "zh-cn" | "zh-hans" | "cmn-hans" | "zho-hans"
    ) {
        Ok(())
    } else {
        Err(TranslationRequestError::UnsupportedTargetLanguage(
            value.to_owned(),
        ))
    }
}

// A whole caption made up of spelled letters carries data that a free-form
// translation can silently drop. Require at least one multi-letter spelling,
// refuse words, initials mixed with ordinary text, numbers and model codes.
fn spelled_letters(text: &str) -> Option<String> {
    let mut longest = 0;
    for group in text.split_whitespace() {
        let body = group.trim_end_matches(['.', ',', '?', '!']);
        let mut count = 0;
        for letter in body.split('-') {
            if letter.len() != 1 || !letter.as_bytes()[0].is_ascii_uppercase() {
                return None;
            }
            count += 1;
        }
        if count < 2 {
            return None;
        }
        longest = longest.max(count);
    }
    (longest >= 3).then(|| format!("拼写为 {text}"))
}

pub fn normalize_text(value: &str) -> Result<String, TranslationRequestError> {
    let text = value.split_whitespace().collect::<Vec<_>>().join(" ");
    if text.is_empty() {
        Err(TranslationRequestError::EmptyText)
    } else {
        Ok(text)
    }
}

pub fn prepare_request(
    source_language: &str,
    target_language: &str,
    text: &str,
) -> Result<TranslationRequest, TranslationRequestError> {
    normalize_source_language(source_language)?;
    normalize_target_language(target_language)?;
    Ok(TranslationRequest {
        source_language: "en",
        target_language: "zh-CN",
        text: normalize_text(text)?,
    })
}

/// Our tokenizer mirrors the original worker: source pieces are sent exactly as
/// emitted by source.spm (without adding a synthetic trailing EOS token).
struct SourceTargetSp {
    source: SentencePieceProcessor,
    target: SentencePieceProcessor,
}

impl SourceTargetSp {
    fn load(model_dir: &Path) -> Result<Self> {
        Ok(Self {
            source: SentencePieceProcessor::open(model_dir.join("source.spm"))
                .context("无法加载翻译分词模型 source.spm")?,
            target: SentencePieceProcessor::open(model_dir.join("target.spm"))
                .context("无法加载目标语言分词器 target.spm")?,
        })
    }
}

impl Tokenizer for SourceTargetSp {
    fn encode(&self, input: &str) -> Result<Vec<String>> {
        let pieces = self.source.encode(input)?;
        Ok(pieces.iter().map(|piece| piece.piece.to_string()).collect())
    }

    fn decode(&self, tokens: Vec<String>) -> Result<String> {
        self.target
            .decode_pieces(&tokens)
            .map_err(anyhow::Error::new)
            .context("无法解码译文词片")
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct TranslationOutput {
    pub text: String,
    pub score: Option<f32>,
    pub source_pieces: usize,
    pub inference_ms: f64,
}

/// Loads one CPU INT8 Opus-MT model. No GPU or networked translation fallback
/// exists in this boundary.
pub struct OpusMtTranslator {
    translator: Translator<SourceTargetSp>,
    tokenizer: SourceTargetSp,
    threads: usize,
    evidence: quality::TranslationEvidence,
    memory: Mutex<memory::TranslationMemory>,
}

impl OpusMtTranslator {
    pub fn load(model_dir: impl AsRef<Path>, threads: usize) -> Result<Self> {
        let model_dir = model_dir.as_ref();
        Self::load_with_memory(
            model_dir,
            threads,
            model_dir.join("translation-memory.sqlite"),
        )
    }

    /// Load the pinned model while allowing an explicit optional phrase-memory
    /// database. The default path is the original model-directory sidecar;
    /// callers can inject a read-only copy for auditing or deterministic tests.
    pub fn load_with_memory(
        model_dir: impl AsRef<Path>,
        threads: usize,
        memory_path: impl AsRef<Path>,
    ) -> Result<Self> {
        let model_dir = model_dir.as_ref();
        validate_model_files(model_dir)?;
        if !(1..=8).contains(&threads) {
            bail!("翻译线程数必须在 1 到 8 之间");
        }

        let tokenizer = SourceTargetSp::load(model_dir)?;
        let config = Config {
            device: Device::CPU,
            compute_type: ComputeType::INT8_FLOAT32,
            num_threads_per_replica: threads,
            ..Config::default()
        };
        let translator = Translator::with_tokenizer(model_dir, tokenizer, &config)
            .with_context(|| format!("无法加载 Opus-MT CPU INT8 模型：{}", model_dir.display()))?;
        // The original engine always carries its pinned dictionary/conversation
        // evidence. Embedding it keeps the Rust boundary independent of cwd and
        // avoids touching model/download management.
        let evidence =
            quality::TranslationEvidence::builtin().context("无法加载内置翻译证据词表")?;
        let memory = memory::TranslationMemory::open(memory_path);
        Ok(Self {
            translator,
            tokenizer: SourceTargetSp::load(model_dir)?,
            threads,
            evidence,
            memory: Mutex::new(memory),
        })
    }

    pub fn threads(&self) -> usize {
        self.threads
    }

    pub fn memory_enabled(&self) -> bool {
        self.memory
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .is_enabled()
    }

    /// Translate one English utterance to Simplified Chinese. Direction checking
    /// happens before tokenization; unsupported requests error and never invoke
    /// another model or online service.
    pub fn translate(
        &self,
        source_language: &str,
        target_language: &str,
        text: &str,
    ) -> Result<TranslationOutput, TranslationFailure> {
        self.translate_with_context(source_language, target_language, text, &[] as &[&str])
    }

    /// Translate with recent source utterances used only by the original
    /// contextual evidence rules. A high-confidence direct evidence match
    /// bypasses CTranslate2; otherwise the same single Opus-MT model runs.
    pub fn translate_with_context<S: AsRef<str>>(
        &self,
        source_language: &str,
        target_language: &str,
        text: &str,
        context: &[S],
    ) -> Result<TranslationOutput, TranslationFailure> {
        let request = prepare_request(source_language, target_language, text)
            .map_err(TranslationFailure::Request)?;
        self.translate_prepared_with_context(request, context)
            .map_err(TranslationFailure::Engine)
    }

    /// Streaming variant used for live provisional captions. It mirrors the
    /// original Opus-MT worker's callback path: beam size 1 (required by
    /// CTranslate2 for token callbacks), the same 25 ms emission cadence, and
    /// an always-emitted last step. The normal final translation path above
    /// stays on beam 4 without callbacks.
    pub fn translate_provisional_with_context<S: AsRef<str>>(
        &self,
        source_language: &str,
        target_language: &str,
        text: &str,
        context: &[S],
        on_partial: &mut (dyn FnMut(&str) + Send),
    ) -> Result<TranslationOutput, TranslationFailure> {
        let request = prepare_request(source_language, target_language, text)
            .map_err(TranslationFailure::Request)?;
        self.translate_prepared_provisional_with_context(request, context, on_partial)
            .map_err(TranslationFailure::Engine)
    }

    pub fn translate_prepared(
        &self,
        request: TranslationRequest,
    ) -> Result<TranslationOutput, anyhow::Error> {
        self.translate_prepared_with_context(request, &[] as &[&str])
    }

    pub fn translate_prepared_with_context<S: AsRef<str>>(
        &self,
        request: TranslationRequest,
        context: &[S],
    ) -> Result<TranslationOutput, anyhow::Error> {
        let started = std::time::Instant::now();
        if let Some(output) = self.direct_evidence_translation(&request.text, context, started) {
            return Ok(output);
        }
        let source_pieces = self.tokenizer.encode(&request.text)?;
        if source_pieces.is_empty() {
            return Err(anyhow!("翻译文本无法分词"));
        }
        if source_pieces.len() > MAX_SOURCE_PIECES {
            return Err(anyhow!("待翻译文本过长（超过 {MAX_SOURCE_PIECES} 个词片）"));
        }

        // CTranslate2 requires &[Vec<String>] for source prefixes: source prefix
        // for this model is the fixed Simplified Chinese target-language token.
        let prefixes = vec![vec![TARGET_LANGUAGE_TOKEN.to_owned()]];
        let sources = [request.text.as_str()];
        let options = TranslationOptions::<String, String> {
            beam_size: 4,
            num_hypotheses: 3,
            max_input_length: 512,
            max_decoding_length: 512,
            repetition_penalty: 1.05,
            no_repeat_ngram_size: 3,
            return_scores: true,
            ..TranslationOptions::default()
        };
        let started = std::time::Instant::now();
        let results = self
            .translator
            .translate_batch_with_source_prefix_hypotheses(&sources, &prefixes, &options, None)?;
        let inference_ms = started.elapsed().as_secs_f64() * 1000.0;
        let hypotheses = results
            .into_iter()
            .next()
            .ok_or_else(|| anyhow!("翻译引擎没有返回结果"))?;
        let candidates: Vec<(String, Option<f32>)> = hypotheses
            .into_iter()
            .map(|(raw, score)| (clean_translation(&raw), score))
            .filter(|(text, _)| !text.is_empty())
            .collect();
        if candidates.is_empty() {
            return Err(anyhow!("翻译引擎返回了空译文"));
        }
        let (_, references) = self.evidence.lookup(
            &request.text,
            context,
            std::time::Instant::now() + std::time::Duration::from_millis(10),
        );
        let selection = quality::select(
            &request.text,
            candidates.iter().map(|(text, _)| text.as_str()),
            &references,
        )
        .map_err(|error| anyhow!(error))?;
        if std::env::var_os("LIVETRANS_TRANSLATION_TRACE_CANDIDATES").is_some() {
            eprintln!(
                "[translation-candidates] source={:?} candidates={:?} selected={:?}",
                request.text,
                candidates.iter().map(|(text, _)| text).collect::<Vec<_>>(),
                selection.text
            );
        }
        let score = candidates
            .iter()
            .find(|(text, _)| text == &selection.text)
            .and_then(|(_, score)| *score)
            .or_else(|| candidates.first().and_then(|(_, score)| *score));
        Ok(TranslationOutput {
            text: preserve_quantity(&request.text, context, selection.text),
            score,
            source_pieces: source_pieces.len(),
            inference_ms,
        })
    }

    pub fn translate_prepared_provisional_with_context<S: AsRef<str>>(
        &self,
        request: TranslationRequest,
        context: &[S],
        on_partial: &mut (dyn FnMut(&str) + Send),
    ) -> Result<TranslationOutput, anyhow::Error> {
        let started = std::time::Instant::now();
        if let Some(output) = self.direct_evidence_translation(&request.text, context, started) {
            return Ok(output);
        }
        let source_pieces = self.tokenizer.encode(&request.text)?;
        if source_pieces.is_empty() {
            return Err(anyhow!("翻译文本无法分词"));
        }
        if source_pieces.len() > MAX_SOURCE_PIECES {
            return Err(anyhow!("待翻译文本过长（超过 {MAX_SOURCE_PIECES} 个词片）"));
        }
        let prefixes = vec![vec![TARGET_LANGUAGE_TOKEN.to_owned()]];
        let sources = vec![request.text.as_str()];
        let options = TranslationOptions::<String, String> {
            beam_size: 1,
            num_hypotheses: 1,
            max_input_length: 512,
            max_decoding_length: 512,
            repetition_penalty: 1.05,
            no_repeat_ngram_size: 3,
            return_scores: true,
            ..TranslationOptions::default()
        };
        let mut generated: Vec<String> = Vec::new();
        let mut last_emitted: Option<std::time::Instant> = None;
        let recent: Vec<&str> = context.iter().rev().take(3).map(AsRef::as_ref).collect();
        let mut on_step = |step: GenerationStepResult| -> anyhow::Result<()> {
            generated.push(step.token);
            let now = std::time::Instant::now();
            if step.is_last
                || last_emitted.is_none_or(|previous| {
                    now.duration_since(previous) >= std::time::Duration::from_millis(25)
                })
            {
                let raw = self.tokenizer.decode(generated.clone())?;
                on_partial(&preserve_quantity(
                    &request.text,
                    &recent,
                    clean_translation(&raw),
                ));
                last_emitted = Some(now);
            }
            Ok(())
        };
        let started = std::time::Instant::now();
        let results = self.translator.translate_batch_with_source_prefix(
            &sources,
            &prefixes,
            &options,
            Some(&mut on_step),
        )?;
        let inference_ms = started.elapsed().as_secs_f64() * 1000.0;
        let (raw, score) = results
            .into_iter()
            .next()
            .ok_or_else(|| anyhow!("翻译引擎没有返回结果"))?;
        let text = preserve_quantity(&request.text, context, clean_translation(&raw));
        if text.is_empty() {
            return Err(anyhow!("翻译引擎返回了空译文"));
        }
        Ok(TranslationOutput {
            text,
            score,
            source_pieces: source_pieces.len(),
            inference_ms,
        })
    }

    fn direct_evidence_translation<S: AsRef<str>>(
        &self,
        text: &str,
        context: &[S],
        started: std::time::Instant,
    ) -> Option<TranslationOutput> {
        let evidence_deadline = started + std::time::Duration::from_millis(10);
        let total_deadline = started + std::time::Duration::from_millis(20);
        let (mut direct, references) = self.evidence.lookup(text, context, evidence_deadline);
        if direct.is_none() && std::time::Instant::now() < total_deadline {
            direct = self
                .memory
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .lookup(text, total_deadline);
        }
        // Keep explicit translation evidence ahead of automatic formatting.
        if direct.is_none()
            && let Some(spelling) = spelled_letters(text)
        {
            return Some(TranslationOutput {
                text: spelling,
                score: None,
                source_pieces: 0,
                inference_ms: started.elapsed().as_secs_f64() * 1000.0,
            });
        }
        let direct = direct?;
        // Evidence never overrides a flagged candidate. This mirrors the
        // original worker's `select(text, [direct], refs)` guard.
        let selection = quality::select(text, [direct], &references).ok()?;
        if !selection.flags.is_empty() || std::time::Instant::now() > total_deadline {
            return None;
        }
        Some(TranslationOutput {
            text: selection.text,
            score: None,
            source_pieces: 0,
            inference_ms: started.elapsed().as_secs_f64() * 1000.0,
        })
    }
}

#[derive(Debug)]
pub enum TranslationFailure {
    Request(TranslationRequestError),
    Engine(anyhow::Error),
}

impl std::fmt::Display for TranslationFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Request(error) => error.fmt(f),
            Self::Engine(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for TranslationFailure {}

pub fn validate_model_files(model_dir: &Path) -> Result<()> {
    for name in REQUIRED_FILES {
        let path = model_dir.join(name);
        if !path.is_file() {
            bail!("翻译模型缺少 {name}");
        }
        if path.metadata()?.len() == 0 {
            bail!("翻译模型文件为空：{name}");
        }
    }
    let config_text = std::fs::read_to_string(model_dir.join("config.json"))
        .context("无法读取翻译模型 config.json")?;
    let _: serde_json::Value =
        serde_json::from_str(&config_text).context("翻译模型 config.json 不是有效 JSON")?;
    let vocabulary = std::fs::read_to_string(model_dir.join("shared_vocabulary.json"))
        .context("无法读取翻译模型词表")?;
    if !vocabulary.contains(&format!("\"{TARGET_LANGUAGE_TOKEN}\"")) {
        bail!("翻译模型词表缺少简体中文目标语言标记");
    }
    Ok(())
}

// Only a single, explicit count or identifier with a matching target
// noun is safe to reconcile. Never rewrite dates, decimals, multiple
// quantities or ambiguous units by sequence position.
fn preserve_quantity<S: AsRef<str>>(source: &str, context: &[S], text: String) -> String {
    if !source.bytes().any(|b| b.is_ascii_digit()) {
        return text;
    }
    static SRC: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)(?:^|\s)(?:(order|invoice)\s+([0-9]{3,12})(?:[?!.,]?$|\s)|([0-9]{3,12})\s+(units|orders|dollars)\b)").unwrap()
    });
    static ZH: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(concat!(
            r"(?:第?([0-9]+(?: [0-9]{3})*(?:\.[0-9]+)?)(?:[(（][0-9]{1,4}[）)])?",
            r"(号命令|号令|年的命令|号订单|号发票|份订单|笔订单|个单位|单位|美元|订单|发票)",
            r"|(命令)([0-9]+(?:\.[0-9]+)?))"
        ))
        .unwrap()
    });
    let Some(src) = SRC.captures(source) else {
        return text;
    };
    let number = src.get(2).or_else(|| src.get(3)).unwrap().as_str();
    if source.chars().filter(|c| c.is_numeric()).count() != number.len() {
        return text;
    }
    let Some(zh) = ZH.captures(&text) else {
        return text;
    };
    let span = zh.get(0).unwrap();
    if text[..span.start()].contains(char::is_numeric)
        || text[span.end()..].contains(char::is_numeric)
        || text[..span.start()].ends_with(['.', '-', '负', '+', '至', '，', ',', '/'])
    {
        return text;
    }
    let unit = src
        .get(1)
        .or_else(|| src.get(4))
        .unwrap()
        .as_str()
        .to_ascii_lowercase();
    let suffix = zh.get(2).or_else(|| zh.get(3)).unwrap().as_str();
    let amount = zh.get(1).or_else(|| zh.get(4)).unwrap().as_str();
    if text[span.end()..].starts_with(|c: char| c.is_ascii_alphanumeric()) {
        return text;
    }
    let replacement = match (unit.as_str(), suffix) {
        ("order", "号命令" | "号令" | "号订单" | "年的命令" | "命令") => {
            let words = |s: &str| {
                s.split(|c: char| !c.is_ascii_alphabetic()).any(|w| {
                    [
                        "invoice",
                        "invoices",
                        "supplier",
                        "shipment",
                        "procurement",
                        "purchase",
                    ]
                    .iter()
                    .any(|term| w.eq_ignore_ascii_case(term))
                })
            };
            let trade = words(source) || context.iter().rev().take(3).any(|s| words(s.as_ref()));
            let legal = |s: &str| {
                s.split(|c: char| !c.is_ascii_alphabetic()).any(|w| {
                    matches!(
                        w.to_ascii_lowercase().as_str(),
                        "court"
                            | "executive"
                            | "military"
                            | "judicial"
                            | "judge"
                            | "decree"
                            | "government"
                    )
                })
            };
            if !trade || legal(source) || context.iter().rev().take(3).any(|s| legal(s.as_ref())) {
                return text;
            }
            format!("{number}号订单")
        }
        ("invoice", "号发票" | "发票") => format!("{number}{suffix}"),
        ("orders", "份订单" | "笔订单" | "订单" | "号订单") => format!("{number}份订单"),
        ("units", "个单位" | "单位") => format!("{number}{suffix}"),
        ("dollars", "美元") if !amount.contains('.') => format!("{number}美元"),
        _ => return text,
    };
    if amount == number
        && !span.as_str().contains(['(', '（'])
        && !matches!(suffix, "号命令" | "号令" | "年的命令" | "命令")
    {
        return text;
    }
    // Only normalize grouping, a spurious decimal appended to the
    // same ID, or a single wrong digit in an otherwise matching count.
    let digits = amount.replace(' ', "");
    let repeated_digit = digits.len() == number.len() + 1
        && digits.as_bytes().windows(2).enumerate().any(|(i, pair)| {
            pair[0] == pair[1] && digits[..i] == number[..i] && digits[i + 1..] == number[i..]
        });
    if digits != number
        && !repeated_digit
        && !(digits
            .strip_prefix(number)
            .is_some_and(|s| s.starts_with('.'))
            && matches!(unit.as_str(), "invoice" | "order"))
        && (digits.len() != number.len()
            || digits.contains('.')
            || digits
                .bytes()
                .zip(number.bytes())
                .filter(|(a, b)| a != b)
                .count()
                != 1)
    {
        return text;
    }
    format!(
        "{}{}{}",
        &text[..span.start()],
        replacement,
        &text[span.end()..]
    )
}

static RE_LANGUAGE_TOKEN: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^\s*(?:>>[^<>]+<<\s*)+").expect("valid language-token regex"));
static RE_HAN_PERIOD: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?P<han>\p{Han})\s*\.(?P<after>\s|$)").expect("valid Han-period regex")
});
static RE_SPACE_BEFORE_CJK: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\s+([，。！？；：、）》】」』])").expect("valid punctuation-space regex")
});
static RE_SPACE_AFTER_CJK: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?P<p>[，。！？；：])\s+(?P<h>\p{Han})").expect("valid punctuation-space regex")
});
static RE_SPACE_AFTER_HAN_PUNCT: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\s*([，。！？；：、])\s*").expect("valid Han punctuation regex"));

/// Clean a raw decoded target sentence using the same punctuation policy as the
/// original worker. Rules only run on the translated text; they never delete
/// semantic content.
pub fn clean_translation(raw: &str) -> String {
    let without_prefix = RE_LANGUAGE_TOKEN.replace(raw, "");
    let mut text = without_prefix.trim().to_owned();
    if text.is_empty() {
        return text;
    }
    let has_han = text.chars().any(is_han);
    text = remove_spaces_around_han(&text);
    if has_han {
        text = normalize_chinese_punctuation(&text);
        text = RE_HAN_PERIOD
            .replace_all(&text, "${han}。${after}")
            .into_owned();
    }
    text = RE_SPACE_BEFORE_CJK.replace_all(&text, "$1").into_owned();
    text = RE_SPACE_AFTER_CJK
        .replace_all(&text, "${p}${h}")
        .into_owned();
    if has_han {
        text = RE_SPACE_AFTER_HAN_PUNCT
            .replace_all(&text, "$1")
            .into_owned();
    }
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn remove_spaces_around_han(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut result = String::with_capacity(text.len());
    let mut previous: Option<char> = None;
    let mut index = 0;
    while index < chars.len() {
        let ch = chars[index];
        if ch.is_whitespace() {
            let start = index;
            while index < chars.len() && chars[index].is_whitespace() {
                index += 1;
            }
            let next = chars.get(index).copied();
            let joins_cjk = matches!((previous, next), (Some(left), Some(right))
                if (is_han(left) || left.is_ascii_digit())
                    && (is_han(right) || right.is_ascii_digit())
                    && (is_han(left) || is_han(right)));
            if !joins_cjk {
                result.extend(&chars[start..index]);
            }
        } else {
            result.push(ch);
            previous = Some(ch);
            index += 1;
        }
    }
    result
}

fn is_han(ch: char) -> bool {
    matches!(ch as u32, 0x3400..=0x4dbf | 0x4e00..=0x9fff | 0xf900..=0xfaff)
}

fn normalize_chinese_punctuation(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut result = String::with_capacity(text.len());
    for (index, &ch) in chars.iter().enumerate() {
        if ch == ':' {
            let before_digit = index > 0 && chars[index - 1].is_ascii_digit();
            let after_digit = chars.get(index + 1).is_some_and(|c| c.is_ascii_digit());
            result.push(if before_digit && after_digit {
                ':'
            } else {
                '：'
            });
        } else {
            result.push(match ch {
                ',' => '，',
                '?' => '？',
                '!' => '！',
                ';' => '；',
                _ => ch,
            });
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_quantity_is_grounded_and_other_numeric_context_is_preserved() {
        let fix = |s, z: &str| preserve_quantity(s, &["Check the invoice."], z.into());
        assert_eq!(
            fix("Please check order 7654.", "请查命令7654.5"),
            "请查7654号订单"
        );
        assert_eq!(
            fix("Please check order 7654.", "请查7654(17)号命令"),
            "请查7654号订单"
        );
        assert_eq!(
            fix("We need 1500 units.", "需要15500个单位"),
            "需要1500个单位"
        );
        assert_eq!(
            fix("We need 1500 units.", "需要75500个单位"),
            "需要75500个单位"
        );
        assert_eq!(
            preserve_quantity(
                "Order 1234.",
                &["The judge requested the invoice."],
                "1234号命令".into()
            ),
            "1234号命令"
        );
        assert_eq!(
            fix("We need 1177 units.", "需要1 777个单位"),
            "需要1177个单位"
        );
        assert_eq!(
            fix(
                "They reviewed 1160 orders today.",
                "审查了1160(1998)号订单。"
            ),
            "审查了1160份订单。"
        );
        assert_eq!(
            fix("Do not approve order 1004.", "不要批准第1004.10号命令"),
            "不要批准1004号订单"
        );
        assert_eq!(
            fix("Please check invoice 0724.", "请检查0724.10号发票"),
            "请检查0724号发票"
        );
        for (src, zh) in [
            ("The court order 1004.", "第1004号命令"),
            ("It was 20.500 dollars.", "20.50美元"),
            ("We need 100 units and 200 units.", "100和200个单位"),
            ("The budget is 1560 dollars.", "1560.78美元"),
            ("Order 123 on 2026/03/01.", "第123号命令"),
            ("He bought 120 units.", "他买了3批120个单位"),
        ] {
            assert_eq!(fix(src, zh), zh);
        }
        assert_eq!(
            preserve_quantity(
                "Order 1054.",
                &["Court proceedings."],
                "第1054号命令".into()
            ),
            "第1054号命令"
        );
    }

    #[test]
    fn only_english_to_simplified_chinese_is_accepted() {
        for source in ["en", " EN-us ", "en_GB"] {
            assert!(normalize_source_language(source).is_ok());
        }
        for target in ["zh", "ZH-CN", "zh_hans", "cmn-Hans"] {
            assert!(normalize_target_language(target).is_ok());
        }
        assert!(matches!(
            normalize_source_language("fr"),
            Err(TranslationRequestError::UnsupportedSourceLanguage(_))
        ));
        assert!(matches!(
            normalize_target_language("en"),
            Err(TranslationRequestError::UnsupportedTargetLanguage(_))
        ));
        let request = prepare_request("en-US", "zh_hans", "  Hello \n world ").unwrap();
        assert_eq!(request.text, "Hello world");
        assert_eq!(request.source_language, "en");
        assert_eq!(request.target_language, "zh-CN");
        assert_eq!(
            normalize_text(" \t\n "),
            Err(TranslationRequestError::EmptyText)
        );
    }

    #[test]
    fn spelled_captions_keep_all_letter_groups_and_punctuation() {
        assert_eq!(
            spelled_letters("S-T-E. V-E.").as_deref(),
            Some("拼写为 S-T-E. V-E.")
        );
        assert_eq!(
            spelled_letters("C-A-R-L?").as_deref(),
            Some("拼写为 C-A-R-L?")
        );
        for other in [
            "",
            "A-B",
            "V-2-X",
            "X--Y-Z",
            "a-b-c",
            "A-BC-D",
            "I said R-E-D.",
            "A-B-C and D-E-F",
            "USB-C",
            "中文",
        ] {
            assert_eq!(spelled_letters(other), None, "{other}");
        }
    }

    #[test]
    fn translation_cleanup_matches_original_punctuation_policy() {
        assert_eq!(
            clean_translation(">>cmn_Hans<< 大家 好 ， 世界 !"),
            "大家好，世界！"
        );
        assert_eq!(
            clean_translation("今天 我们 在 12:30 开会 ."),
            "今天我们在12:30开会。"
        );
        assert_eq!(clean_translation("价格是 3.14 元"), "价格是3.14元");
        assert_eq!(clean_translation("  Hello   world  "), "Hello world");
        assert_eq!(clean_translation(">>cmn_Hans<<"), "");
    }

    #[test]
    fn required_files_are_checked_with_specific_reasons() {
        let dir = std::env::temp_dir().join("livetrans_translation_missing_model_probe");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let error = validate_model_files(&dir).unwrap_err().to_string();
        assert!(error.contains("翻译模型缺少 model.bin"), "{error}");
        std::fs::write(dir.join("model.bin"), b"x").unwrap();
        let error = validate_model_files(&dir).unwrap_err().to_string();
        assert!(error.contains("config.json"), "{error}");
        let _ = std::fs::remove_dir_all(dir);
    }
}
