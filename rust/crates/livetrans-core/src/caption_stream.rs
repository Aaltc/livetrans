//! Rust port of the viewport state machine in Dart `CaptionStream`
//! (`lib/services/caption_stream.dart:78-284`).
//!
//! The Dart class owns Flutter `TextPainter` paragraphs (`OverlayParagraphContainer`)
//! and paints a clipped `Canvas`.  This port keeps the part that decides *which*
//! paragraph a viewport needs, how tall it is assumed to be, which rows are
//! measured and retained, and how scrolling anchors the visible range.  Actual
//! paragraph painting stays with the host through [`CaptionParagraphMeasurer`].
//!
//! The host owns its paragraph objects (keyed by `segment_id`); `CaptionStream`
//! keeps a parallel set of ids that are still in its layout cache so tests and
//! callers can verify eviction.  A `measure` call receives clones of the cue;
//! the only mutable host state involved is the measurer.

use std::collections::{HashMap, HashSet};

use crate::caption_height_index::CaptionHeightIndex;
use crate::caption_metrics::{
    CAPTION_BOTTOM, CAPTION_HEADER, CAPTION_PADDING, CaptionWindowMetrics,
};
use crate::live_captions::LiveCue;
use crate::preferences::{CaptionMode, DesktopPreferences};

/// Host text measurement for one live paragraph.  Return the paragraph's
/// content height in logical pixels *without* the inter-row gap
/// (`font_size * 0.5`), mirroring `OverlayParagraphContainer.height`.
///
/// A closure `FnMut(&LiveCue, width, font_size, mode) -> f64` implements this
/// trait directly.
pub trait CaptionParagraphMeasurer {
    fn paragraph_height(
        &mut self,
        cue: &LiveCue,
        width: f64,
        font_size: i32,
        mode: CaptionMode,
    ) -> f64;
}

impl<F> CaptionParagraphMeasurer for F
where
    F: FnMut(&LiveCue, f64, i32, CaptionMode) -> f64,
{
    fn paragraph_height(
        &mut self,
        cue: &LiveCue,
        width: f64,
        font_size: i32,
        mode: CaptionMode,
    ) -> f64 {
        self(cue, width, font_size, mode)
    }
}

/// A virtual viewport, not another subtitle queue.  Stable ids key the layout
/// cache; only visible paragraphs and a small overscan are retained.
///
/// Differences from the Dart class are limited to language and UI harness:
/// `bind` takes owned rows/preview, and `paint`/`raster`/`dispose` are replaced
/// by [`CaptionStream::visible_positions`], host painting and
/// [`CaptionStream::dispose`] (which resets heights and metadata).
#[derive(Debug)]
pub struct CaptionStream {
    rows: Vec<LiveCue>,
    preview: Option<LiveCue>,
    generation: i64,
    version: i64,
    /// Visible-for-API height metadata (Dart's public `heights`).
    pub heights: CaptionHeightIndex,
    /// Ids of the host paragraphs that are currently retained.
    cache: HashSet<String>,
    measured: HashMap<usize, i64>,
    style: Option<(f64, i32, CaptionMode)>,
    /// Scroll offset in logical pixels; positive scrolls toward newer content.
    pub offset: f64,
    /// Content viewport height (`availableHeight - header - bottom`).
    pub viewport: f64,
    width: f64,
    gap: f64,
    estimate: f64,
    /// Whether new content should keep the viewport pinned to the bottom.
    pub following: bool,
    visible_start: usize,
    visible_end: usize,
}

impl Default for CaptionStream {
    fn default() -> Self {
        Self::new()
    }
}

impl CaptionStream {
    /// Initial `CaptionStream()` state: no rows, offset zero, following true,
    /// estimates of 80 px and the original 1 px width/viewport placeholders.
    pub fn new() -> Self {
        Self {
            rows: Vec::new(),
            preview: None,
            generation: -1,
            version: -1,
            heights: CaptionHeightIndex::new(),
            cache: HashSet::new(),
            measured: HashMap::new(),
            style: None,
            offset: 0.0,
            viewport: 1.0,
            width: 1.0,
            gap: 0.0,
            estimate: 80.0,
            following: true,
            visible_start: 0,
            visible_end: 0,
        }
    }

    /// Number of committed rows plus the optional preview.
    pub fn len(&self) -> usize {
        self.rows.len() + usize::from(self.preview.is_some())
    }

    /// True when there are neither committed rows nor a preview.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Committed rows as last passed to [`CaptionStream::bind`].
    pub fn rows(&self) -> &[LiveCue] {
        &self.rows
    }

    /// Active draft paragraph, if any.
    pub fn preview(&self) -> Option<&LiveCue> {
        self.preview.as_ref()
    }

    /// Ids of the host paragraphs that are currently retained.
    pub fn cached_layouts(&self) -> usize {
        self.cache.len()
    }

    /// First visible row index (inclusive).
    pub fn visible_start(&self) -> usize {
        self.visible_start
    }

    /// One past the last visible row index.
    pub fn visible_end(&self) -> usize {
        self.visible_end
    }

    /// Dart `visibleIds`: layout-cache ids for the rows in the visible range.
    pub fn visible_ids(&self) -> Vec<&str> {
        (self.visible_start..self.visible_end)
            .map(|index| self.item(index).segment_id.as_str())
            .collect()
    }

    /// Dart `item(index)`: rows first, then the preview.
    pub fn item(&self, index: usize) -> &LiveCue {
        if index < self.rows.len() {
            &self.rows[index]
        } else {
            self.preview
                .as_ref()
                .expect("CaptionStream index outside rows and preview")
        }
    }

    /// Maximum scroll offset.  Empty streams (and content shorter than the
    /// viewport) cannot scroll.
    pub fn max_scroll(&self) -> f64 {
        if self.is_empty() {
            return 0.0;
        }
        (self.heights.total() - self.gap - self.viewport).max(0.0)
    }

    /// Row index at the current scroll offset (the anchor row).
    pub fn first_visible(&self) -> usize {
        if self.is_empty() {
            0
        } else {
            self.heights.at(self.offset)
        }
    }

    /// Distance scrolled into the anchor row.
    pub fn anchor_offset(&self) -> f64 {
        if self.is_empty() {
            0.0
        } else {
            self.offset - self.heights.prefix(self.first_visible())
        }
    }

    /// Segment id of the anchor row; `None` when empty.
    pub fn anchor_id(&self) -> Option<&str> {
        if self.is_empty() {
            None
        } else {
            Some(self.item(self.first_visible()).segment_id.as_str())
        }
    }

    /// Dart `bind`: adopt the published rows/preview, grow missing height
    /// estimates, shrink metadata after a retraction, and drop measurements of
    /// changed/promoted/demoted rows.  `changes` lists row indices whose
    /// revision changed in this `version`.
    pub fn bind(
        &mut self,
        rows: Vec<LiveCue>,
        preview: Option<LiveCue>,
        generation: i64,
        version: i64,
        changes: &[usize],
    ) {
        if self.generation != generation || rows.len() < self.rows.len() {
            self.heights.clear();
            self.measured.clear();
            self.cache.clear();
            self.offset = 0.0;
            self.following = true;
        }
        let previous_preview_index = if self.preview.is_some() && !self.heights.values.is_empty() {
            Some(self.heights.values.len() - 1)
        } else {
            None
        };
        self.rows = rows;
        self.preview = preview;
        self.generation = generation;
        let length = self.len();
        // A preview may become a committed row without changing its index or id.
        while self.heights.values.len() < length {
            let estimate = self.estimate;
            self.heights.append(estimate);
        }
        if self.heights.values.len() > length {
            // Explicit draft retraction / session clear is uncommon; rebuild metadata.
            let old: Vec<f64> = self.heights.values.iter().take(length).copied().collect();
            self.heights.clear();
            for height in old {
                self.heights.append(height);
            }
            self.measured.retain(|index, _| *index < length);
        }
        if self.version != version {
            for index in changes {
                self.measured.remove(index);
            }
            self.version = version;
        }
        if let Some(index) = previous_preview_index {
            self.measured.remove(&index);
        }
        if self.preview.is_some() {
            self.measured.remove(&(length - 1));
        }
    }

    /// Dart `scroll`: positive distance browses toward newer content.  The
    /// viewport is independent of the main transcript's scroll position.
    pub fn scroll(&mut self, delta: f64) {
        if self.is_empty() {
            return;
        }
        let maximum = self.max_scroll();
        self.offset = (self.offset + delta).max(0.0).min(maximum);
        self.following = self.offset >= maximum - 1.0;
    }

    /// Dart `CaptionStream.requiredHeight`: the smallest window height that
    /// still fits the two-row minimum for the current font size and caption
    /// mode. `width` is accepted for signature parity; the Dart expression
    /// derives the height from the rows and metrics alone.
    pub fn required_height(_width: f64, prefs: &DesktopPreferences) -> f64 {
        CaptionWindowMetrics::new(prefs.size, prefs.mode).minimum_height()
    }

    /// Dart `CaptionStream.preferredHeight`: the remembered `height` is a
    /// request, clamped by [`CaptionWindowMetrics::fit`] to whole caption
    /// rows within the minimum and maximum row budgets.
    pub fn preferred_height(&self, _width: f64, prefs: &DesktopPreferences) -> f64 {
        CaptionWindowMetrics::new(prefs.size, prefs.mode).fit(prefs.height)
    }

    /// Dart `layout`: recompute the visible range and measured heights for the
    /// current width, available height, font size, caption mode and host
    /// measurer.  Call after [`CaptionStream::bind`].
    pub fn layout(
        &mut self,
        width: f64,
        available_height: f64,
        font_size: i32,
        mode: CaptionMode,
        measurer: &mut dyn CaptionParagraphMeasurer,
    ) {
        let length = self.len();
        debug_assert_eq!(self.heights.values.len(), length);
        self.width = (width - CAPTION_PADDING * 2.0).max(1.0);
        self.viewport = (available_height - CAPTION_HEADER - CAPTION_BOTTOM).max(1.0);
        self.gap = f64::from(font_size) * 0.5;
        let anchor = self.first_visible();
        let inner = self.anchor_offset();
        let style = (self.width, font_size, mode);
        if self.style != Some(style) {
            self.style = Some(style);
            // The Dart probe is an empty paragraph laid out at `_width` with the
            // current preferences: its height plus `_gap` is exactly `step`.
            self.estimate = CaptionWindowMetrics::new(font_size, mode).step;
            self.measured.clear();
            self.heights.reset_estimate(self.estimate);
            if !self.following && length > 0 {
                let clamped = anchor.min(length - 1);
                self.offset = self.heights.prefix(clamped) + inner;
            }
        }

        let mut used: HashSet<String> = HashSet::new();
        if length == 0 {
            self.visible_start = 0;
            self.visible_end = 0;
            self.offset = 0.0;
        } else if self.following {
            self.visible_end = length;
            self.visible_start = length;
            let mut covered = 0.0;
            while self.visible_start > 0 && covered < self.viewport + self.estimate {
                self.visible_start -= 1;
                let index = self.visible_start;
                self.measure_row(index, font_size, mode, &mut used, measurer);
                covered += self.heights.values[self.visible_start];
            }
            // A single tall paragraph can fill the entire destination. Retain
            // enough preceding rows for the departing screen during a glide,
            // plus the usual two rows of overscan for rapid updates.
            let screen_rows = (self.viewport / self.estimate.max(1.)).ceil() as usize;
            let extra = screen_rows.saturating_sub(length - self.visible_start);
            for _ in 0..2 + extra {
                if self.visible_start == 0 {
                    break;
                }
                self.visible_start -= 1;
                let index = self.visible_start;
                self.measure_row(index, font_size, mode, &mut used, measurer);
            }
            self.offset = self.max_scroll();
        } else {
            self.visible_start = anchor.min(length - 1);
            // Measure preceding paragraphs before scrolling into them.  Otherwise
            // an estimated short row would jump to the top of a long history row.
            for index in self.visible_start.saturating_sub(2)..self.visible_start {
                self.measure_row(index, font_size, mode, &mut used, measurer);
            }
            self.offset = (self.heights.prefix(self.visible_start) + inner)
                .max(0.0)
                .min(self.max_scroll());
            self.visible_start = self.heights.at(self.offset);
            self.visible_end = self.visible_start;
            let mut covered = self.heights.prefix(self.visible_start) - self.offset;
            while self.visible_end < length && covered < self.viewport + self.estimate {
                let index = self.visible_end;
                self.measure_row(index, font_size, mode, &mut used, measurer);
                covered += self.heights.values[self.visible_end];
                self.visible_end += 1;
            }
        }
        self.cache.retain(|id| used.contains(id));
    }

    /// Lay out the host measurer for row `index` and adopt its height when the
    /// revision changed or the previous height differs by more than 0.01 px.
    fn measure_row(
        &mut self,
        index: usize,
        font_size: i32,
        mode: CaptionMode,
        used: &mut HashSet<String>,
        measurer: &mut dyn CaptionParagraphMeasurer,
    ) {
        let cue = self.item(index).clone();
        self.cache.insert(cue.segment_id.clone());
        used.insert(cue.segment_id.clone());
        let content = measurer.paragraph_height(&cue, self.width, font_size, mode);
        let known_revision = self.measured.get(&index) == Some(&cue.revision);
        let known_height = (self.heights.values[index] - content - self.gap).abs() <= 0.01;
        if !known_revision || !known_height {
            self.heights.set(index, content + self.gap);
            self.measured.insert(index, cue.revision);
        }
    }

    /// Where the host should paint each visible paragraph: `(row index, top)`
    /// in stream coordinates.  The rows are clipped to the viewport rectangle
    /// `(CAPTION_PADDING, CAPTION_HEADER, width, viewport)`, exactly like Dart's
    /// `paint` loop before each `paintVisible` call.
    pub fn visible_positions(&self) -> Vec<(usize, f64)> {
        let mut positions = Vec::new();
        if self.is_empty() {
            return positions;
        }
        let mut top = CAPTION_HEADER + self.heights.prefix(self.visible_start) - self.offset;
        let limit = CAPTION_HEADER + self.viewport;
        for (offset, height) in self.heights.values[self.visible_start..self.visible_end]
            .iter()
            .enumerate()
        {
            if top >= limit {
                break;
            }
            positions.push((self.visible_start + offset, top));
            top += height;
        }
        positions
    }

    /// Dart `dispose`: forget measurements and cached layout ids.  The host is
    /// responsible for releasing its own paragraph objects for `cachedLayouts`
    /// ids before/after calling this.
    pub fn dispose(&mut self) {
        self.cache.clear();
        self.measured.clear();
        self.heights.clear();
    }
}
