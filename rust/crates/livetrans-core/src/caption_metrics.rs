//! Rust port of the pure caption-window metrics and caption text shadow helpers
//! (`lib/services/caption_window_metrics.dart` and `lib/services/caption_text_style.dart`).
//!
//! Flutter measures the two single-line text styles with `TextPainter`.  With an
//! explicit `TextStyle.height` the line height is exactly `fontSize * height`
//! logical pixels, so the default constructor reproduces that measurement.  A host
//! with a different text stack can supply its own measured line heights through
//! [`CaptionWindowMetrics::from_line_heights`].

use crate::preferences::CaptionMode;

/// Original `captionHeader`: the floating window's title-bar height.
pub const CAPTION_HEADER: f64 = 40.0;
/// Original `captionPadding`: horizontal padding on both sides.
pub const CAPTION_PADDING: f64 = 20.0;
/// Original `captionBottom`: bottom padding below the caption viewport.
pub const CAPTION_BOTTOM: f64 = 12.0;

/// Line height multiplier from `caption_window_metrics.dart`'s `TextStyle`.
pub const CAPTION_LINE_HEIGHT: f64 = 1.24;

/// A bilingual row is one English/Chinese pair; a Chinese row is one line.
/// The default/minimum viewport holds two rows in either layout.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CaptionWindowMetrics {
    /// Height of one complete row (Chinese line, gap and, in `Both` mode, the
    /// smaller English line plus its trailing spacing gap).
    pub step: f64,
    /// Header + bottom padding minus the inter-row gap.
    pub chrome: f64,
}

impl CaptionWindowMetrics {
    /// Metrics derived from a host measurement of the two single-line heights.
    /// `chinese_line` is the measured height at `font_size`; `english_line` is
    /// measured at the same selected size. The English height is ignored
    /// in `Translation` mode, exactly like the Dart layout.
    pub fn from_line_heights(
        font_size: i32,
        mode: CaptionMode,
        chinese_line: f64,
        english_line: f64,
    ) -> Self {
        let size = f64::from(font_size);
        let gap = size * 0.5;
        let english_part = if mode == CaptionMode::Both {
            english_line + size * 0.16
        } else {
            0.0
        };
        Self {
            step: chinese_line + gap + english_part,
            chrome: CAPTION_HEADER + CAPTION_BOTTOM - gap,
        }
    }

    /// Metrics with Flutter's deterministic line height (`fontSize * 1.24`).
    /// The Dart constructor caches by `(fontSize, mode)`; this value type is
    /// cheap to copy and equal for equal inputs.
    pub fn new(font_size: i32, mode: CaptionMode) -> Self {
        let size = f64::from(font_size);
        Self::from_line_heights(
            font_size,
            mode,
            size * CAPTION_LINE_HEIGHT,
            size * CAPTION_LINE_HEIGHT,
        )
    }

    /// Dart `heightForRows`: at least two rows are always reserved.
    pub fn height_for_rows(&self, rows: i32) -> f64 {
        self.chrome + f64::from(rows.max(2)) * self.step
    }

    /// Dart getter `minimumHeight`.
    pub fn minimum_height(&self) -> f64 {
        self.height_for_rows(2)
    }

    /// Dart `rowsForHeight`: nearest whole row count, never below two.
    pub fn rows_for_height(&self, height: f64) -> i32 {
        (((height - self.chrome) / self.step).round() as i32).max(2)
    }

    /// Dart `fit`: the window height snapped to whole rows.
    pub fn fit(&self, height: f64) -> f64 {
        self.height_for_rows(self.rows_for_height(height))
    }
}

/// One contrasting outline shadow of the selected caption fill color.
/// `color` is the contrast color as `0xRRGGBB`; `alpha` is the original
/// `withValues(alpha: .92)` opacity (kept fractional instead of quantized).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CaptionShadow {
    pub dx: f64,
    pub dy: f64,
    pub blur_radius: f64,
    pub color: u32,
    pub alpha: f64,
}

/// WCAG relative luminance of an ARGB color, as Dart `Color.computeLuminance`
/// computes it (alpha is ignored).
pub fn caption_color_luminance(value: u32) -> f64 {
    fn linearize(channel: u32) -> f64 {
        let normalized = f64::from(channel & 0xff) / 255.0;
        if normalized <= 0.03928 {
            normalized / 12.92
        } else {
            ((normalized + 0.055) / 1.055).powf(2.4)
        }
    }
    let r = linearize(value >> 16);
    let g = linearize(value >> 8);
    let b = linearize(value);
    0.2126 * r + 0.7152 * g + 0.0722 * b
}

/// Dart `captionTextShadows`: keep the exact selected fill and add a
/// contrasting four-direction outline for either theme.
pub fn caption_text_shadows(value: u32) -> [CaptionShadow; 4] {
    let contrast = if caption_color_luminance(value) > 0.45 {
        0x000000
    } else {
        0xffffff
    };
    [
        CaptionShadow {
            dx: -1.0,
            dy: 0.0,
            blur_radius: 1.0,
            color: contrast,
            alpha: 0.92,
        },
        CaptionShadow {
            dx: 1.0,
            dy: 0.0,
            blur_radius: 1.0,
            color: contrast,
            alpha: 0.92,
        },
        CaptionShadow {
            dx: 0.0,
            dy: -1.0,
            blur_radius: 1.0,
            color: contrast,
            alpha: 0.92,
        },
        CaptionShadow {
            dx: 0.0,
            dy: 1.0,
            blur_radius: 1.0,
            color: contrast,
            alpha: 0.92,
        },
    ]
}
