//! Bounded, contiguous PCM ring buffer indexed by absolute 16 kHz mono sample
//! position, ported from Dart `lib/services/audio_timeline_buffer.dart`.
//!
//! The buffer retains `[base_sample, base_sample + len())`. Appends must be
//! contiguous; the caller resets on a source discontinuity. Overflow drops the
//! oldest samples and is reported rather than silently shifting the timeline.

use std::fmt;

pub const AUDIO_TIMELINE_SAMPLE_RATE: i64 = 16_000;
pub const AUDIO_TIMELINE_DEFAULT_CAPACITY_SAMPLES: usize = 320_000;

/// Absolute sample position to milliseconds (nearest, half away from zero).
pub fn samples_to_ms(samples: i64) -> i64 {
    (samples as f64 * 1000.0 / AUDIO_TIMELINE_SAMPLE_RATE as f64).round() as i64
}

/// Milliseconds to 16 kHz samples (nearest, half away from zero).
pub fn ms_to_samples(ms: f64) -> i64 {
    (ms * AUDIO_TIMELINE_SAMPLE_RATE as f64 / 1000.0).round() as i64
}

/// Returned instead of Dart's `ArgumentError` for a non-contiguous append.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NonContiguousAppend {
    pub start_sample: i64,
    pub expected_end_sample: i64,
}

impl fmt::Display for NonContiguousAppend {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "Non-contiguous append (startSample={}, expected endSample={})",
            self.start_sample, self.expected_end_sample
        )
    }
}

impl std::error::Error for NonContiguousAppend {}

/// Bounded PCM timeline ring buffer.
#[derive(Debug, Clone)]
pub struct AudioTimelineBuffer {
    capacity: usize,
    ring: Vec<f32>,
    base: i64,
    start: usize,
    length: usize,
    dropped_samples: u64,
}

impl Default for AudioTimelineBuffer {
    fn default() -> Self {
        Self::new(AUDIO_TIMELINE_DEFAULT_CAPACITY_SAMPLES)
    }
}

impl AudioTimelineBuffer {
    pub fn new(capacity_samples: usize) -> Self {
        assert!(capacity_samples > 0, "capacitySamples must be positive");
        Self {
            capacity: capacity_samples,
            ring: vec![0.0; capacity_samples],
            base: 0,
            start: 0,
            length: 0,
            dropped_samples: 0,
        }
    }

    /// `max(2 * maxSegment + 2 * window, minimum)` seconds, at least 1 sample.
    pub fn capacity_for(
        max_segment_seconds: f64,
        window_seconds: f64,
        minimum_seconds: f64,
    ) -> usize {
        let suggested = 2.0 * max_segment_seconds + 2.0 * window_seconds;
        let seconds = if suggested > minimum_seconds {
            suggested
        } else {
            minimum_seconds
        };
        ms_to_samples(seconds * 1000.0).max(1) as usize
    }

    pub fn capacity_samples(&self) -> usize {
        self.capacity
    }

    pub fn capacity_ms(&self) -> i64 {
        samples_to_ms(self.capacity as i64)
    }

    pub fn base_sample(&self) -> i64 {
        self.base
    }

    pub fn end_sample(&self) -> i64 {
        self.base + self.length as i64
    }

    pub fn len(&self) -> usize {
        self.length
    }

    pub fn is_empty(&self) -> bool {
        self.length == 0
    }

    pub fn length_ms(&self) -> i64 {
        samples_to_ms(self.length as i64)
    }

    pub fn dropped_samples(&self) -> u64 {
        self.dropped_samples
    }

    pub fn reset(&mut self, new_base_sample: i64) {
        self.base = new_base_sample;
        self.start = 0;
        self.length = 0;
    }

    /// Clears the samples while keeping the current end as the new base.
    pub fn clear(&mut self) {
        self.reset(self.end_sample());
    }

    pub fn reset_stats(&mut self) {
        self.dropped_samples = 0;
    }

    /// Appends contiguous samples starting at `start_sample`; returns how many
    /// oldest samples were dropped (including stale input within this batch).
    pub fn append(
        &mut self,
        samples: &[f32],
        start_sample: i64,
    ) -> Result<usize, NonContiguousAppend> {
        let n = samples.len();
        if n == 0 {
            return Ok(0);
        }
        if self.length == 0 {
            self.base = start_sample;
            self.start = 0;
        } else if start_sample != self.end_sample() {
            return Err(NonContiguousAppend {
                start_sample,
                expected_end_sample: self.end_sample(),
            });
        }

        let mut dropped: u64 = 0;
        let mut skip = 0usize;
        if n >= self.capacity {
            skip = n - self.capacity;
            dropped += self.length as u64 + skip as u64;
            self.length = 0;
            self.start = 0;
            self.base = start_sample + skip as i64;
        } else {
            let overflow = (self.length + n).saturating_sub(self.capacity);
            if overflow > 0 {
                self.start = (self.start + overflow) % self.capacity;
                self.length -= overflow;
                self.base += overflow as i64;
                dropped += overflow as u64;
            }
        }

        let write_count = n - skip;
        let position = (self.start + self.length) % self.capacity;
        let first_chunk = write_count.min(self.capacity - position);
        self.ring[position..position + first_chunk]
            .copy_from_slice(&samples[skip..skip + first_chunk]);
        if first_chunk < write_count {
            let second_chunk = write_count - first_chunk;
            self.ring[..second_chunk]
                .copy_from_slice(&samples[skip + first_chunk..skip + write_count]);
        }
        self.length += write_count;
        self.dropped_samples += dropped;
        Ok(dropped as usize)
    }

    /// Discards samples with absolute positions below `min_keep_sample`.
    pub fn trim_before(&mut self, min_keep_sample: i64) -> usize {
        if self.length == 0 || min_keep_sample <= self.base {
            return 0;
        }
        if min_keep_sample >= self.end_sample() {
            let dropped = self.length;
            self.base = self.end_sample();
            self.start = 0;
            self.length = 0;
            self.dropped_samples += dropped as u64;
            return dropped;
        }
        let drop = (min_keep_sample - self.base) as usize;
        self.start = (self.start + drop) % self.capacity;
        self.length -= drop;
        self.base = min_keep_sample;
        self.dropped_samples += drop as u64;
        drop
    }

    /// Returns a copy of `[start_sample, end_sample)` clamped to the retained
    /// range; an unavailable or inverted interval returns an empty vector.
    pub fn extract(&self, start_sample: i64, end_sample: i64) -> Vec<f32> {
        let from = start_sample.max(self.base);
        let to = end_sample.min(self.end_sample());
        if to <= from || self.length == 0 {
            return Vec::new();
        }
        let count = (to - from) as usize;
        let mut output = vec![0.0; count];
        let offset = (from - self.base) as usize;
        let position = (self.start + offset) % self.capacity;
        let first_chunk = count.min(self.capacity - position);
        output[..first_chunk].copy_from_slice(&self.ring[position..position + first_chunk]);
        if first_chunk < count {
            output[first_chunk..].copy_from_slice(&self.ring[..count - first_chunk]);
        }
        output
    }

    pub fn snapshot(&self) -> Vec<f32> {
        self.extract(self.base, self.end_sample())
    }
}

impl fmt::Display for AudioTimelineBuffer {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "AudioTimelineBuffer(base={}, end={}, length={}, capacity={}, dropped={})",
            self.base,
            self.end_sample(),
            self.length,
            self.capacity,
            self.dropped_samples
        )
    }
}
