//! Pure request-admission bookkeeping ported from `lib/services/translation_service.dart`.
//!
//! The Dart `OpusMtTranslationService` keeps an LRU text cache, coalesces equal
//! in-flight requests under a JSON key (normalized text + provisional flag +
//! bounded context), and limits its waiting queue to `maxPending`. The Rust
//! translation crate currently exposes a synchronous native worker; this module
//! preserves the Dart admission, deduplication, queue and LRU rules as a pure
//! ledger that an asynchronous owner can drive.

use std::collections::{HashMap, VecDeque};

use serde_json::Value;

/// Dart `OpusMtTranslationService.maxPending` default.
pub const DEFAULT_TRANSLATION_MAX_PENDING: usize = 32;
/// Dart `OpusMtTranslationService.maxCacheEntries` default.
pub const DEFAULT_TRANSLATION_MAX_CACHE_ENTRIES: usize = 512;
/// Only the last three context lines participate in a request.
pub const TRANSLATION_CONTEXT_LINES: usize = 3;
/// Each context line keeps only its last 512 UTF-16 code units.
pub const TRANSLATION_CONTEXT_TAIL_UNITS: usize = 512;
/// Dart `EngineException('翻译文本为空')`.
pub const EMPTY_TRANSLATION_TEXT: &str = "翻译文本为空";
/// Dart `EngineException('翻译队列已满，请稍后重试')`.
pub const TRANSLATION_QUEUE_FULL: &str = "翻译队列已满，请稍后重试";
/// Detail attached to the Dart queue-full exception.
pub const TRANSLATION_QUEUE_FULL_DETAIL: &str = "CPU 翻译引擎仍在处理之前的字幕。";

/// Dart `_normalizeText`: `value.replaceAll(RegExp(r'\s+'), ' ').trim()`.
pub fn normalize_translation_text(value: &str) -> String {
    value.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Dart `line.length > 512 ? line.substring(line.length - 512) : line`.
///
/// Dart string indices are UTF-16 code units. A cut through a surrogate pair
/// cannot occur for the even limit of 512 (walking back from a pair boundary
/// in two-unit steps stays on pair boundaries); `from_utf16_lossy` is still a
/// defensive conversion that never panics.
pub fn translation_context_tail(line: &str) -> String {
    let units: Vec<u16> = line.encode_utf16().collect();
    if units.len() <= TRANSLATION_CONTEXT_TAIL_UNITS {
        line.to_owned()
    } else {
        String::from_utf16_lossy(&units[units.len() - TRANSLATION_CONTEXT_TAIL_UNITS..])
    }
}

/// Last up to three context lines, each keeping its last 512 UTF-16 units.
pub fn bounded_translation_history<S: AsRef<str>>(context: &[S]) -> Vec<String> {
    let start = context.len().saturating_sub(TRANSLATION_CONTEXT_LINES);
    context[start..]
        .iter()
        .map(|line| translation_context_tail(line.as_ref()))
        .collect()
}

/// Dart `jsonEncode([normalized, provisional, ...boundedHistory])`.
pub fn translation_request_key(
    normalized_text: &str,
    provisional: bool,
    history: &[String],
) -> String {
    let mut parts = Vec::with_capacity(history.len() + 2);
    parts.push(Value::String(normalized_text.to_owned()));
    parts.push(Value::Bool(provisional));
    parts.extend(history.iter().cloned().map(Value::String));
    serde_json::to_string(&Value::Array(parts))
        .expect("serializing an array of strings and one boolean cannot fail")
}

/// One queued translation request (Dart `_TranslationJob` without the Future/listener state).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TranslationJob {
    /// Deduplication/cache key: `translation_request_key(normalized, provisional, history)`.
    pub key: String,
    /// Normalized source text (`normalize_translation_text`).
    pub text: String,
    pub provisional: bool,
    /// Bounded source context lines (`bounded_translation_history`).
    pub history: Vec<String>,
}

/// Result of attempting to admit a translation request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TranslationAdmission {
    /// The text is empty after whitespace normalization (Dart throws `翻译文本为空`).
    EmptyText,
    /// The LRU cache had this key; the value is returned and the entry becomes most recent.
    Cached(String),
    /// An equal request is already queued or executing. Dart attaches the caller's
    /// partial listener to that job and shares its future; a Rust owner can look up
    /// the owned future/listener registry by `key`.
    Pending { key: String },
    /// Dart throws the queue-full exception; nothing was queued and `text` is unused.
    QueueFull,
    /// A fresh job was appended to the waiting queue and marked in flight.
    Queued(TranslationJob),
}

/// Pure port of the Dart service's `_cache` / `_inFlight` / `_queue` bookkeeping.
///
/// Typical driver loop:
/// 1. `admit(text, provisional, context)` for each incoming request.
/// 2. `begin_next()` before each serial worker call (Dart `_drain` pops one job).
/// 3. `complete(&key, translation)` on success or `fail(&key)` on error.
#[derive(Debug, Clone)]
pub struct TranslationJobLedger {
    max_pending: usize,
    max_cache_entries: usize,
    /// Oldest entry first; newest (most recently used/inserted) at the back.
    cache: VecDeque<(String, String)>,
    /// Keys queued or executing (Dart's `_inFlight` map keys).
    in_flight: HashMap<String, ()>,
    queue: VecDeque<TranslationJob>,
    cache_hits: usize,
    request_count: usize,
}

impl TranslationJobLedger {
    /// Mirrors `OpusMtTranslationService(maxPending:, maxCacheEntries:)`; both must be positive.
    pub fn new(max_pending: usize, max_cache_entries: usize) -> Self {
        assert!(max_pending > 0, "max_pending must be positive");
        assert!(max_cache_entries > 0, "max_cache_entries must be positive");
        Self {
            max_pending,
            max_cache_entries,
            cache: VecDeque::new(),
            in_flight: HashMap::new(),
            queue: VecDeque::new(),
            cache_hits: 0,
            request_count: 0,
        }
    }

    /// Dart defaults: `maxPending = 32`, `maxCacheEntries = 512`.
    pub fn with_defaults() -> Self {
        Self::new(
            DEFAULT_TRANSLATION_MAX_PENDING,
            DEFAULT_TRANSLATION_MAX_CACHE_ENTRIES,
        )
    }

    /// Dart `translate` admission part: normalize, hit cache, join in-flight, or queue.
    ///
    /// The order matches Dart: cache and in-flight checks run before the queue-capacity
    /// check, so a duplicate still joins (or hits) when the waiting queue is full.
    pub fn admit(
        &mut self,
        text: &str,
        provisional: bool,
        context: &[String],
    ) -> TranslationAdmission {
        let normalized = normalize_translation_text(text);
        if normalized.is_empty() {
            return TranslationAdmission::EmptyText;
        }
        let history = bounded_translation_history(context);
        let key = translation_request_key(&normalized, provisional, &history);
        if let Some(value) = self.cache_get_touch(&key) {
            self.cache_hits += 1;
            return TranslationAdmission::Cached(value);
        }
        if self.in_flight.contains_key(&key) {
            return TranslationAdmission::Pending { key };
        }
        if self.queue.len() >= self.max_pending {
            return TranslationAdmission::QueueFull;
        }
        self.in_flight.insert(key.clone(), ());
        let job = TranslationJob {
            key,
            text: normalized,
            provisional,
            history,
        };
        self.queue.push_back(job.clone());
        TranslationAdmission::Queued(job)
    }

    /// Pop the next serial job and count a worker request (Dart `_queue.removeFirst()`
    /// followed by `_requestCount++`). The key stays in flight until completion/failure.
    pub fn begin_next(&mut self) -> Option<TranslationJob> {
        let job = self.queue.pop_front()?;
        self.request_count += 1;
        Some(job)
    }

    /// Worker success: leave the in-flight set and remember the translation in the
    /// bounded LRU (Dart `_inFlight.remove`, `_remember`).
    pub fn complete(&mut self, key: &str, translation: &str) {
        self.in_flight.remove(key);
        self.remember(key, translation);
    }

    /// Worker failure: leave the in-flight set without caching (Dart removes the key,
    /// completes with an error and restarts its worker; the waiting queue is kept).
    pub fn fail(&mut self, key: &str) {
        self.in_flight.remove(key);
    }

    fn cache_get_touch(&mut self, key: &str) -> Option<String> {
        let index = self.cache.iter().position(|(entry, _)| entry == key)?;
        let entry = self.cache.remove(index)?;
        let value = entry.1.clone();
        self.cache.push_back(entry);
        Some(value)
    }

    fn remember(&mut self, key: &str, translation: &str) {
        if let Some(index) = self.cache.iter().position(|(entry, _)| entry == key) {
            self.cache.remove(index);
        }
        self.cache
            .push_back((key.to_owned(), translation.to_owned()));
        while self.cache.len() > self.max_cache_entries {
            self.cache.pop_front();
        }
    }

    pub fn queue_len(&self) -> usize {
        self.queue.len()
    }

    pub fn in_flight_len(&self) -> usize {
        self.in_flight.len()
    }

    pub fn cache_len(&self) -> usize {
        self.cache.len()
    }

    pub fn cache_hits(&self) -> usize {
        self.cache_hits
    }

    pub fn request_count(&self) -> usize {
        self.request_count
    }

    pub fn max_pending(&self) -> usize {
        self.max_pending
    }

    pub fn max_cache_entries(&self) -> usize {
        self.max_cache_entries
    }
}
