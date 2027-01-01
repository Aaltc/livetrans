//! Ordered caption display state, ported from Dart
//! `lib/services/caption_scheduler.dart`.
//!
//! The original keeps this state separate from transcript history and model
//! workers: audio timestamps measure lag; a late translation only revises its
//! own cue and never resets its first-displayed time.

use std::collections::HashMap;
use std::time::Instant;

use crate::caption::Caption;

type Clock = Box<dyn FnMut() -> i64>;

/// Per-segment display bookkeeping (Dart `CaptionScheduleRecord`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CaptionScheduleRecord {
    pub recognition_completed_ms: i64,
    pub translation_completed_ms: Option<i64>,
    pub displayed_at_ms: Option<i64>,
    pub display_duration_ms: Option<i64>,
    pub minimum_reading_ms: i64,
    pub sync_deviation_ms: i64,
}

impl CaptionScheduleRecord {
    pub fn new(recognition_completed_ms: i64) -> Self {
        Self {
            recognition_completed_ms,
            translation_completed_ms: None,
            displayed_at_ms: None,
            display_duration_ms: None,
            minimum_reading_ms: 1000,
            sync_deviation_ms: 0,
        }
    }
}

/// Rust port of Dart `CaptionScheduler`.
pub struct CaptionScheduler {
    now_ms: Clock,
    pub records: HashMap<String, CaptionScheduleRecord>,
    order: Vec<String>,
    cues: HashMap<String, Caption>,
    position: usize,
    pub audio_clock_ms: i64,
    pub sync_deviation_ms: i64,
}

impl Default for CaptionScheduler {
    fn default() -> Self {
        Self::new()
    }
}

impl CaptionScheduler {
    /// Uses a monotonic stopwatch starting now, like the Dart default clock.
    pub fn new() -> Self {
        let started = Instant::now();
        Self::with_clock(move || started.elapsed().as_millis() as i64)
    }

    pub fn with_clock(clock: impl FnMut() -> i64 + 'static) -> Self {
        Self {
            now_ms: Box::new(clock),
            records: HashMap::new(),
            order: Vec::new(),
            cues: HashMap::new(),
            position: 0,
            audio_clock_ms: 0,
            sync_deviation_ms: 0,
        }
    }

    fn now_ms(&mut self) -> i64 {
        (self.now_ms)()
    }

    /// Dart `backlog` getter: pending cues behind the current one.
    pub fn backlog(&self) -> usize {
        (self.order.len() as i64 - self.position as i64 - 1).clamp(0, self.order.len() as i64)
            as usize
    }

    pub fn current(&self) -> Option<&Caption> {
        self.order
            .get(self.position)
            .and_then(|id| self.cues.get(id))
    }

    pub fn next(&self) -> Option<&Caption> {
        if self.backlog() > 0 {
            self.order
                .get(self.position + 1)
                .and_then(|id| self.cues.get(id))
        } else {
            None
        }
    }

    pub fn previous(&self) -> Option<&Caption> {
        if self.position > 0 {
            self.order
                .get(self.position - 1)
                .and_then(|id| self.cues.get(id))
        } else {
            None
        }
    }

    pub fn current_id(&self) -> Option<&str> {
        self.order.get(self.position).map(String::as_str)
    }

    /// Inserts or revises a cue in place. The original Dart signature is
    /// `upsert(Caption cue)` keyed by `cue.segmentId`; Rust's `Caption` has no
    /// segment id so the caller passes the same key explicitly.
    pub fn upsert(&mut self, id: &str, cue: Caption) {
        if !self.records.contains_key(id) {
            let now = self.now_ms();
            self.records
                .insert(id.to_owned(), CaptionScheduleRecord::new(now));
        }
        if !cue.translation.is_empty()
            && self
                .records
                .get(id)
                .is_some_and(|record| record.translation_completed_ms.is_none())
        {
            let now = self.now_ms();
            if let Some(record) = self.records.get_mut(id) {
                record.translation_completed_ms = Some(now);
            }
        }
        if !self.cues.contains_key(id) {
            self.order.push(id.to_owned());
        }
        if cue.end > self.audio_clock_ms {
            self.audio_clock_ms = cue.end;
        }
        self.cues.insert(id.to_owned(), cue);
        let current_end = self.current().map_or(self.audio_clock_ms, |cue| cue.end);
        self.sync_deviation_ms = self.audio_clock_ms - current_end;
    }

    /// Moves to the next queued cue. Returns `false` when nothing is queued.
    pub fn advance(&mut self) -> bool {
        if self.backlog() == 0 {
            return false;
        }
        let Some(current_id) = self.order.get(self.position).cloned() else {
            return false;
        };
        let now = self.now_ms();
        if let Some(record) = self.records.get_mut(&current_id)
            && let Some(displayed_at) = record.displayed_at_ms
        {
            record.display_duration_ms = Some(now - displayed_at);
        }
        self.position += 1;
        if let Some(current) = self.current() {
            self.sync_deviation_ms = self.audio_clock_ms - current.end;
        }
        true
    }

    pub fn update_audio_clock(&mut self, captured_ms: i64) {
        self.audio_clock_ms = captured_ms;
        let current_end = self.current().map_or(captured_ms, |cue| cue.end);
        self.sync_deviation_ms = (self.audio_clock_ms - current_end).clamp(0, 1 << 31);
    }

    pub fn displayed(&mut self, id: &str, reading_ms: i64) {
        if !self.records.contains_key(id) {
            return;
        }
        let now = self.now_ms();
        let sync_deviation_ms = self.sync_deviation_ms;
        if let Some(record) = self.records.get_mut(id) {
            record.displayed_at_ms.get_or_insert(now);
            record.minimum_reading_ms = reading_ms;
            record.sync_deviation_ms = sync_deviation_ms;
        }
    }

    /// Bounded catch-up: never flash a page or drop unseen content.
    pub fn dwell_ms(&self, reading_ms: i64) -> i64 {
        let speed = if self.sync_deviation_ms > 3000 {
            1.25
        } else if self.sync_deviation_ms > 2000 {
            1.15
        } else if self.sync_deviation_ms > 1000 {
            1.05
        } else {
            1.0
        };
        ((reading_ms as f64 / speed).ceil() as i64).clamp(1000, 3_600_000)
    }

    pub fn clear(&mut self) {
        self.order.clear();
        self.cues.clear();
        self.records.clear();
        self.position = 0;
        self.audio_clock_ms = 0;
        self.sync_deviation_ms = 0;
    }
}
