//! Rust port of Dart `CaptionHeightIndex`
//! (`lib/services/caption_stream.dart:11-76`).
//!
//! Compact height metadata for the floating caption viewport: only measured
//! row heights live here, never subtitle text. Prefix sums and anchor lookup
//! are O(log n) with amortized O(log n) appends, matching the original's
//! Fenwick tree. A width/font change calls [`CaptionHeightIndex::reset_estimate`]
//! to replace every measured height in linear time.
//!
//! The Flutter `CaptionStream` viewport itself measures text with
//! `TextPainter` and paints with Canvas; that UI layer has no direct native
//! equivalent here. This module is the pure numeric core it exposes.

/// One-based Fenwick tree plus the parallel `values` heights (index zero based).
#[derive(Debug, Clone, PartialEq)]
pub struct CaptionHeightIndex {
    /// Measured/estimated height of each row (Dart's public `values`).
    pub values: Vec<f64>,
    /// Fenwick tree stored one-based; index 0 is unused.
    tree: Vec<f64>,
}

impl Default for CaptionHeightIndex {
    fn default() -> Self {
        Self::new()
    }
}

impl CaptionHeightIndex {
    /// Empty index with the same initial 16-slot capacity as Dart.
    pub fn new() -> Self {
        Self {
            values: Vec::new(),
            tree: vec![0.0; 16],
        }
    }

    /// Sum of the first `count` values. `count == values.len()` is `total`.
    pub fn prefix(&self, count: usize) -> f64 {
        debug_assert!(count <= self.values.len());
        let mut sum = 0.0;
        let mut i = count.min(self.values.len());
        while i > 0 {
            sum += self.tree[i];
            i -= i.isolate_lowest_one();
        }
        sum
    }

    /// Sum of every row height.
    pub fn total(&self) -> f64 {
        self.prefix(self.values.len())
    }

    fn add(&mut self, at: usize, delta: f64) {
        let mut i = at + 1;
        while i < self.tree.len() {
            self.tree[i] += delta;
            i += i.isolate_lowest_one();
        }
    }

    /// Append one estimated/measured height. Past the initial 16 slots the
    /// tree doubles and is rebuilt from `values`, exactly like Dart.
    pub fn append(&mut self, height: f64) {
        let at = self.values.len();
        self.values.push(height);
        if self.values.len() >= self.tree.len() {
            self.tree = vec![0.0; self.tree.len() * 2];
            for i in 0..self.values.len() {
                let value = self.values[i];
                self.add(i, value);
            }
        } else {
            self.add(at, height);
        }
    }

    /// Replace all measured heights with one uniform estimate in O(n): used
    /// when a width/font change invalidates every layout at once.
    pub fn reset_estimate(&mut self, height: f64) {
        self.values.fill(height);
        let n = self.values.len();
        for i in 1..self.tree.len() {
            let low = i.isolate_lowest_one();
            let covered = i.min(n) - (i - low).min(n);
            self.tree[i] = covered as f64 * height;
        }
    }

    /// Replace one measured height and update its prefix path.
    pub fn set(&mut self, index: usize, value: f64) {
        let delta = value - self.values[index];
        self.values[index] = value;
        self.add(index, delta);
    }

    /// First row index at (or immediately before) `offset`, clamped to the
    /// last row. Empty indexes and offsets past the end return the last row
    /// (or zero when empty), mirroring Dart's `at`.
    pub fn at(&self, offset: f64) -> usize {
        let mut index = 0usize;
        let mut sum = 0.0;
        let mut bit = self.tree.len() >> 1;
        while bit > 0 {
            let next = index + bit;
            if next <= self.values.len() && sum + self.tree[next] <= offset {
                index = next;
                sum += self.tree[next];
            }
            bit >>= 1;
        }
        index.min(self.values.len().saturating_sub(1))
    }

    /// Drop every height and restore the initial capacity.
    pub fn clear(&mut self) {
        self.values.clear();
        self.tree = vec![0.0; 16];
    }
}
