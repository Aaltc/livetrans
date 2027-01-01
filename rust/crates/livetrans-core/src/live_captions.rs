//! Rust port of Dart `lib/state/live_captions.dart`.
//!
//! The original owns the shared session paragraphs for the main transcript and
//! the floating viewport: incremental partials go into a private draft, final
//! captions are committed, and publishes are coalesced.  The Dart version uses
//! `Timer`; this port models the same single pending timer as `publish_due_ms`
//! so callers can drive it from their own event loop (no hidden thread).

use std::collections::HashMap;
use std::time::Instant;

use crate::caption::Caption;
use crate::caption_post::CaptionPostProcessor;
use crate::caption_scheduler::CaptionScheduler;
use crate::preferences::CaptionMode;
pub use crate::realtime_models::{RealtimeResult, TranslationStatus};

/// Dart `CaptionAsrStatus`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CaptionAsrStatus {
    Recognizing,
    #[default]
    Confirmed,
}

// `RealtimeResult` and `TranslationStatus` used to be a limited subset here.
// They are now defined in `realtime_models.rs` with all Dart fields and are
// re-exported here so existing `live_captions` imports keep working.

/// One live paragraph.  Mirrors Dart `Caption`'s live-only metadata (segment
/// id, revision, ASR status, speaker, translation status) in addition to the
/// five persisted fields used by history and export.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LiveCue {
    pub segment_id: String,
    pub revision: i64,
    pub asr_status: CaptionAsrStatus,
    pub speaker_id: Option<i64>,
    pub start: i64,
    pub end: i64,
    pub source: String,
    pub language: String,
    pub translation: String,
    pub translation_status: TranslationStatus,
}

impl LiveCue {
    pub fn is_complete(&self) -> bool {
        self.asr_status == CaptionAsrStatus::Confirmed
    }

    /// The raw persisted view (`Caption.toJson` fields only).
    pub fn as_caption(&self) -> Caption {
        Caption::new(
            self.start,
            self.end,
            self.source.clone(),
            self.language.clone(),
            self.translation.clone(),
        )
    }

    /// Dart `Caption.displaySource`: screen-only normalization.
    pub fn display_source(&self) -> String {
        CaptionPostProcessor::display(&self.source, false)
    }

    /// Dart `Caption.displayTranslation`: screen-only normalization.
    pub fn display_translation(&self) -> String {
        CaptionPostProcessor::display(&self.translation, true)
    }

    /// Dart `Caption.text(mode)`: display-only text, skipping empty lines.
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

/// Dart record `({Caption? previous, Caption? current})`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CaptionPair<'a> {
    pub previous: Option<&'a LiveCue>,
    pub current: Option<&'a LiveCue>,
}

/// Rust port of Dart `LiveCaptions` (`lib/state/live_captions.dart`).
///
/// The Dart class uses a `Timer` for its 40 ms publish coalescing.  Here
/// `request_publish` only records the deadline (`publish_due_ms`); a caller
/// with its own event loop calls [`LiveCaptions::publish_if_due`] or the
/// unconditional [`LiveCaptions::publish`] at the appropriate moment.
pub struct LiveCaptions {
    notify: Box<dyn FnMut()>,
    now_ms: Box<dyn FnMut() -> i64>,
    pub committed: Vec<LiveCue>,
    pub rows: Vec<LiveCue>,
    pub generation: u64,
    pub version: u64,
    pub changed_indices: Vec<usize>,
    pub scheduler: CaptionScheduler,
    index: HashMap<String, usize>,
    /// Insertion-ordered like a Dart `Map<String, Caption>`.
    dirty: Vec<(String, LiveCue)>,
    pub preview: Option<LiveCue>,
    draft: Option<LiveCue>,
    revision: i64,
    last_publish_ms: Option<i64>,
    publish_due_ms: Option<i64>,
}

impl Default for LiveCaptions {
    fn default() -> Self {
        Self::new()
    }
}

impl LiveCaptions {
    /// Uses the monotonic stopwatch clock and a no-op notification callback.
    pub fn new() -> Self {
        let started = Instant::now();
        Self::with_clock(move || started.elapsed().as_millis() as i64)
    }

    pub fn with_clock(clock: impl FnMut() -> i64 + 'static) -> Self {
        Self::with_notify_and_clock(|| {}, clock)
    }

    pub fn with_notify_and_clock(
        notify: impl FnMut() + 'static,
        clock: impl FnMut() -> i64 + 'static,
    ) -> Self {
        Self {
            notify: Box::new(notify),
            now_ms: Box::new(clock),
            committed: Vec::new(),
            rows: Vec::new(),
            generation: 0,
            version: 0,
            changed_indices: Vec::new(),
            scheduler: CaptionScheduler::new(),
            index: HashMap::new(),
            dirty: Vec::new(),
            preview: None,
            draft: None,
            revision: 0,
            last_publish_ms: None,
            publish_due_ms: None,
        }
    }

    fn now_ms(&mut self) -> i64 {
        (self.now_ms)()
    }

    /// Pending publish deadline, or `None` when no timer is armed.
    pub fn publish_due_ms(&self) -> Option<i64> {
        self.publish_due_ms
    }

    /// The private draft (Dart `_draft`) is not exposed for mutation.
    pub fn draft(&self) -> Option<&LiveCue> {
        self.draft.as_ref()
    }

    fn request_publish(&mut self) {
        if self.publish_due_ms.is_some() {
            return;
        }
        let now = self.now_ms();
        // Dart: delay = 40ms - (now - lastPublish); negative -> zero.
        let due = match self.last_publish_ms {
            Some(last) => now.max(last.saturating_add(40)),
            None => now,
        };
        self.publish_due_ms = Some(due);
    }

    /// Dart `partial(RealtimeResult? result)`.
    pub fn partial(&mut self, result: Option<&RealtimeResult>) {
        let Some(result) = result else {
            self.retract_draft();
            return;
        };
        if result.text.trim().is_empty() {
            self.retract_draft();
            return;
        }
        if self.index.contains_key(&result.id) {
            return;
        }
        let old = self.draft.clone();
        let translated = if result.translation.is_empty()
            && old.as_ref().is_some_and(|cue| cue.segment_id == result.id)
            && result.translation_status == TranslationStatus::Pending
        {
            old.as_ref()
                .map(|cue| cue.translation.clone())
                .unwrap_or_default()
        } else {
            result.translation.clone()
        };
        if let Some(old) = &old
            && old.segment_id == result.id
            && old.source == result.text
            && old.translation == translated
            && old.translation_status == result.translation_status
        {
            return;
        }
        self.revision += 1;
        let revision = self.revision;
        self.draft = Some(LiveCue {
            segment_id: result.id.clone(),
            revision,
            asr_status: CaptionAsrStatus::Recognizing,
            speaker_id: result.speaker_id,
            start: result.start_ms,
            end: result.end_ms,
            source: result.text.clone(),
            language: result.language_code.clone(),
            translation: translated,
            translation_status: result.translation_status,
        });
        self.request_publish();
    }

    fn retract_draft(&mut self) {
        let old = self.draft.clone().or_else(|| self.preview.clone());
        let Some(old) = old else { return };
        if !self.index.contains_key(&old.segment_id) {
            // An explicit ASR retraction empties only the active binding. Keep
            // its ID/slot so the previous paragraph is never demoted.
            if old.source.is_empty() && old.translation.is_empty() {
                return;
            }
            self.revision += 1;
            let revision = self.revision;
            self.draft = Some(LiveCue {
                segment_id: old.segment_id,
                revision,
                asr_status: CaptionAsrStatus::Recognizing,
                speaker_id: None,
                start: old.start,
                end: old.end,
                source: String::new(),
                language: old.language,
                translation: String::new(),
                translation_status: TranslationStatus::Pending,
            });
            self.request_publish();
        } else if self.draft.is_some() || self.preview.is_some() {
            self.draft = None;
            self.request_publish();
        }
    }

    /// Dart `finalResult(RealtimeResult result)`.
    pub fn final_result(&mut self, result: &RealtimeResult) {
        let source = result.text.trim().to_owned();
        if source.is_empty() {
            return;
        }
        let index = self.index.get(&result.id).copied();
        let old = index.and_then(|i| self.committed.get(i)).cloned();
        let matching = old.as_ref().or_else(|| {
            self.draft
                .as_ref()
                .filter(|cue| cue.segment_id == result.id)
        });
        let translated = if result.translation.is_empty()
            && result.translation_status == TranslationStatus::Pending
        {
            // A committed ID can promote a shorter clause after a transition.
            // Never show the old, longer draft's translation under that clause.
            matching
                .filter(|cue| {
                    cue.source == source
                        && (cue.is_complete()
                            || cue.translation_status == TranslationStatus::Translated)
                })
                .map(|cue| cue.translation.clone())
                .unwrap_or_default()
        } else {
            result.translation.clone()
        };
        if let Some(old) = &old
            && old.source == source
            && old.translation == translated
            && old.translation_status == result.translation_status
            && old.end == result.end_ms
        {
            return;
        }
        // A late translation may revise a much older row. All drafts and
        // commits share the publish clock, so never rewind it to that row.
        self.revision += 1;
        let revision = self.revision;
        let cue = LiveCue {
            segment_id: result.id.clone(),
            revision,
            asr_status: CaptionAsrStatus::Confirmed,
            speaker_id: result.speaker_id,
            start: result.start_ms,
            end: result.end_ms,
            source,
            language: result.language_code.clone(),
            translation: translated,
            translation_status: result.translation_status,
        };
        match index {
            None => {
                self.index.insert(result.id.clone(), self.committed.len());
                self.committed.push(cue.clone());
            }
            Some(i) => {
                self.committed[i] = cue.clone();
            }
        }
        if self
            .draft
            .as_ref()
            .is_some_and(|draft| draft.segment_id == result.id)
        {
            self.draft = None;
        }
        self.set_dirty(&result.id, cue);
        self.request_publish();
    }

    fn set_dirty(&mut self, id: &str, cue: LiveCue) {
        if let Some((_, existing)) = self.dirty.iter_mut().find(|(key, _)| key == id) {
            *existing = cue;
        } else {
            self.dirty.push((id.to_owned(), cue));
        }
    }

    /// Dart `publish({bool visibilityChanged = false})`.
    pub fn publish_with_visibility(&mut self, visibility_changed: bool) {
        self.publish_due_ms = None;
        let mut changed = visibility_changed;
        self.changed_indices.clear();
        let dirty = std::mem::take(&mut self.dirty);
        for (id, cue) in dirty {
            let Some(&index) = self.index.get(&id) else {
                continue;
            };
            if index == self.rows.len() {
                self.rows.push(cue.clone());
            } else if let Some(slot) = self.rows.get_mut(index) {
                *slot = cue.clone();
            } else {
                continue;
            }
            self.changed_indices.push(index);
            self.scheduler.upsert(&cue.segment_id, cue.as_caption());
            changed = true;
        }
        while self.scheduler.backlog() > 0 {
            self.scheduler.advance();
        }
        // Dart uses `identical(preview, _draft)`. Every `_draft` assignment
        // creates a Caption with a new monotonically increasing revision, so
        // comparing that revision is an equivalent identity test here.
        let preview_revision = self.preview.as_ref().map(|cue| cue.revision);
        let draft_revision = self.draft.as_ref().map(|cue| cue.revision);
        if preview_revision != draft_revision {
            self.preview = self.draft.clone();
            changed = true;
        }
        if changed {
            self.version += 1;
            self.last_publish_ms = Some(self.now_ms());
            (self.notify)();
        }
    }

    pub fn publish(&mut self) {
        self.publish_with_visibility(false);
    }

    /// Fires the pending publish when `now_ms` has reached its deadline.
    /// Returns whether the publish ran.
    pub fn publish_if_due(&mut self, now_ms: i64) -> bool {
        if self.publish_due_ms.is_some_and(|due| now_ms >= due) {
            self.publish();
            true
        } else {
            false
        }
    }

    /// Dart `overlay(CaptionMode mode)`.
    pub fn overlay(&self) -> CaptionPair<'_> {
        let current = self.preview.as_ref().or_else(|| self.rows.last());
        let previous = if self.preview.is_some() {
            self.rows.last()
        } else if self.rows.len() > 1 {
            self.rows.get(self.rows.len() - 2)
        } else {
            None
        };
        let previous = if previous.map(|cue| &cue.segment_id) == current.map(|cue| &cue.segment_id)
        {
            None
        } else {
            previous
        };
        CaptionPair { previous, current }
    }

    /// Dart `finish()`.
    pub fn finish(&mut self) {
        self.publish();
    }

    /// Dart `reset()`: starts a new session; the revision counter is kept.
    pub fn reset(&mut self) {
        self.generation += 1;
        self.version += 1;
        self.changed_indices.clear();
        self.publish_due_ms = None;
        self.last_publish_ms = None;
        self.draft = None;
        self.preview = None;
        self.index.clear();
        self.dirty.clear();
        self.committed.clear();
        self.rows.clear();
        self.scheduler.clear();
    }
}
