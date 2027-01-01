//! Line breaking used by CPUI's ordinary (untracked) text layout.
//!
//! The overlay measures captions before CPUI paints them to size its
//! `CaptionStream` viewport. CPUI 0.4.3 keeps its wrapper private, so this
//! mirrors its `wrap.rs` path exactly: ICU line-break opportunities, trailing
//! blanks that do not count toward the width, punctuation that may not start
//! a line, grapheme-safe splitting of over-wide units, tab stops, and the
//! full-width punctuation squeeze across unit seams.
//!
//! Adapted from CPUI 0.4.3 `src/wrap.rs` (Apache-2.0,
//! https://github.com/DEEIX-AI/cpui). Measurements are supplied by the caller
//! so the caller can use the same font and glyph advances as paint time.

use std::ops::Range;

use icu_segmenter::LineSegmenter;
use icu_segmenter::iterators::LineBreakIterator;
use icu_segmenter::options::LineBreakOptions;
use icu_segmenter::scaffold::Utf8;
use unicode_segmentation::{GraphemeCursor, UnicodeSegmentation};

/// The rules without Thai/Lao/Khmer/Myanmar dictionaries, matching CPUI's
/// build with `word-break` disabled (its default).
const RULES: icu_segmenter::LineSegmenterBorrowed<'static> =
    LineSegmenter::new_for_non_complex_scripts(LineBreakOptions::default());

/// What a line may end in without counting toward its width.
const BLANK: [char; 2] = [' ', '\t'];

fn breaks(paragraph: &str) -> LineBreakIterator<'static, '_, Utf8> {
    RULES.segment_str(paragraph)
}

/// Byte ranges of the unbreakable units of `paragraph`, each with trailing
/// spaces, offset by `base`.
fn units(text: &str, base: usize) -> impl Iterator<Item = Range<usize>> + '_ {
    let mut start = 0;
    breaks(text).filter(|&at| at > 0).map(move |at| {
        let unit = base + start..base + at;
        start = at;
        unit
    })
}

/// `range` without its trailing spaces and tabs.
fn trim_end(text: &str, range: Range<usize>) -> Range<usize> {
    range.start..range.start + text[range].trim_end_matches(BLANK).len()
}

/// Characters that may not begin a line: closing brackets and quotes, the
/// punctuation that follows what it closes, small kana and combining marks.
fn no_break_before(c: char) -> bool {
    matches!(c,
        ')' | ']' | '}' | '\u{00BB}' | '\u{203A}' | '\u{2019}' | '\u{201D}'
        | '\u{3001}'..='\u{3002}' | '\u{3005}'
        | '\u{3009}' | '\u{300B}' | '\u{300D}' | '\u{300F}' | '\u{3011}'
        | '\u{3015}' | '\u{3017}' | '\u{3019}' | '\u{301B}'
        | '\u{301C}' | '\u{301E}'..='\u{301F}'
        | '\u{3041}' | '\u{3043}' | '\u{3045}' | '\u{3047}' | '\u{3049}'
        | '\u{3063}' | '\u{3083}' | '\u{3085}' | '\u{3087}' | '\u{308E}'
        | '\u{3095}'..='\u{3096}' | '\u{309B}'..='\u{309E}'
        | '\u{30A1}' | '\u{30A3}' | '\u{30A5}' | '\u{30A7}' | '\u{30A9}'
        | '\u{30C3}' | '\u{30E3}' | '\u{30E5}' | '\u{30E7}' | '\u{30EE}'
        | '\u{30F5}'..='\u{30F6}' | '\u{30FB}'..='\u{30FC}'
        | '\u{30FD}'..='\u{30FE}'
        | '\u{FF01}' | '\u{FF09}' | '\u{FF0C}'..='\u{FF0E}'
        | '\u{FF1A}'..='\u{FF1B}' | '\u{FF1F}'
        | '\u{FF3D}' | '\u{FF5D}'
        | '\u{FF61}' | '\u{FF63}'..='\u{FF65}'
    )
}

/// The end of the first grapheme of `range` that shows ink, if one does.
fn first_ink(text: &str, range: Range<usize>) -> Option<usize> {
    text[range.clone()]
        .grapheme_indices(true)
        .find(|(_, g)| !g.trim().is_empty())
        .map(|(at, g)| range.start + at + g.len())
}

/// Moves a break at `at` back over marks that may not begin a line, so they
/// stay with the character they close. Never moves before `least`.
fn break_before_marks(text: &str, least: usize, at: usize) -> usize {
    let mut cursor = GraphemeCursor::new(at, text.len(), true);
    let mut cut = at;
    while cut > least && text[cut..].chars().next().is_some_and(no_break_before) {
        match cursor.prev_boundary(text, 0) {
            Ok(Some(prev)) if prev >= least => cut = prev,
            _ => break,
        }
    }
    cut
}

/// Whether a punctuation glyph may be squeezed against its neighbour.
/// This is `cpui_render::squeezable` re-exported by CPUI for `wrap::joint`.
fn squeezable(c: char) -> bool {
    matches!(c as u32,
        0x2018..=0x201F | 0x3001..=0x303F | 0xFF01..=0xFF0F | 0xFF1A..=0xFF1F
        | 0xFF3B..=0xFF3D | 0xFF5B..=0xFF65
    )
}

/// How much wider (usually negative) adjacent runs are together than apart.
fn joint(
    text: &str,
    a: Range<usize>,
    b: Range<usize>,
    measure: &mut impl FnMut(&str) -> f32,
) -> f32 {
    let (Some(p), Some(n)) = (
        text[a.clone()].chars().next_back(),
        text[b.clone()].chars().next(),
    ) else {
        return 0.0;
    };
    if !squeezable(p) || !squeezable(n) {
        return 0.0;
    }
    let (from, to) = (a.end - p.len_utf8(), b.start + n.len_utf8());
    let whole = measure(&text[from..to]);
    whole - measure(&text[from..a.end]) - measure(&text[b.start..to])
}

/// Counts lines using CPUI's exact untracked wrapping rules. `measure`
/// receives a slice of the original text, so shaping and kerning are the same
/// as paint time. Width is in the same logical-pixel unit as `measure`.
pub(crate) fn line_count(text: &str, width: f32, mut measure: impl FnMut(&str) -> f32) -> usize {
    wrap_lines(text, width.max(1.0), &mut measure, |_| {})
}

/// Calls `line` with each line's trimmed byte range. Ported from CPUI 0.4.3
/// `wrap_lines` with `trim = true` and no line cap; its `whole_line` tracked
/// path and `glued` extension are unreachable for ordinary label text.
pub(super) fn wrap_lines(
    text: &str,
    width: f32,
    width_of: &mut impl FnMut(&str) -> f32,
    mut line: impl FnMut(Range<usize>),
) -> usize {
    let mut lines = 0;
    let mut emit = |range: Range<usize>| {
        line(trim_end(text, range));
        lines += 1;
    };
    let mut base = 0;
    for paragraph in text.split('\n') {
        let end = base + paragraph.len();
        let (mut start, mut used, mut ink) = (base, 0.0f32, false);
        let mut prev: Option<Range<usize>> = None;
        // A tab reaches a stop from the start of its line, so with one, text
        // is measured from `anchor`, `anchored` from that start.
        let tabbed = width.is_finite() && paragraph.contains('\t');
        let (mut anchor, mut anchored) = (base, 0.0f32);
        let mut units = units(paragraph, base);
        for unit in units.by_ref() {
            let trimmed = trim_end(text, unit.clone());
            let alone = width_of(&text[trimmed.clone()]);
            let mut visible = alone;
            let mut seam = prev
                .replace(unit.clone())
                .map_or(0.0, |prev| joint(text, prev, unit.clone(), width_of));
            if tabbed && !trimmed.is_empty() {
                let end = anchored + width_of(&text[anchor..trimmed.end]);
                (visible, seam) = (end - used, 0.0);
            }
            // Blanks alone, such as a tab after another, hang at line end.
            if ink && !trimmed.is_empty() && used + seam + visible > width {
                emit(start..unit.start);
                (start, used, ink, seam, visible) = (unit.start, 0.0, false, 0.0, alone);
                (anchor, anchored) = (start, 0.0);
            }
            if !ink && visible > 0.0 && used + visible > width {
                // Too wide alone: split by grapheme, keeping the indent with
                // the first character.
                for (at, g) in text[unit.clone()].grapheme_indices(true) {
                    let at = unit.start + at;
                    let w = width_of(&text[at..at + g.len()]);
                    let visible = !g.trim().is_empty();
                    if ink && visible && used + w > width {
                        // A mark that may not start a line moves the break
                        // back with what it closes and comes down with it.
                        let least = first_ink(text, start..at).unwrap_or(at);
                        let cut = break_before_marks(text, least, at);
                        emit(start..cut);
                        let moved = cut..at;
                        (start, used) = (cut, width_of(&text[moved.clone()]));
                        ink = first_ink(text, moved).is_some();
                    }
                    used += w;
                    ink |= visible;
                }
                (anchor, anchored) = (start, 0.0);
                continue;
            }
            let full = if tabbed {
                anchored + width_of(&text[anchor..unit.end]) - used
            } else if trimmed == unit {
                visible
            } else {
                width_of(&text[unit.clone()])
            };
            used += full + seam;
            ink |= visible > 0.0;
            if tabbed && text[..unit.end].ends_with('\t') {
                (anchor, anchored) = (unit.end, used);
            }
        }
        emit(start..end);
        base = end + 1;
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every character (including spaces) is 10 pixels wide.
    fn w(s: &str) -> f32 {
        s.chars().count() as f32 * 10.0
    }

    fn lines(text: &str, width: f32) -> Vec<&str> {
        let mut out = Vec::new();
        wrap_lines(text, width, &mut w, |r| out.push(&text[r]));
        out
    }

    #[test]
    fn follows_unicode_breaks_and_keeps_closing_marks_with_their_character() {
        assert_eq!(lines("用 Rust 写CPU合成", 100.0), ["用 Rust 写", "CPU合成"]);
        assert_eq!(lines("你好吗，世界", 30.0), ["你好", "吗，世", "界"]);
        assert_eq!(lines("一二「三四」", 30.0), ["一二", "「三", "四」"]);
        assert_eq!(
            lines("first line\nsecond line", 1000.0),
            ["first line", "second line"]
        );
        assert_eq!(lines("a\n\nb", 1000.0), ["a", "", "b"]);
    }

    #[test]
    fn splits_overwide_units_by_grapheme_and_moves_closing_marks_back() {
        assert_eq!(lines("abcdefgh", 30.0), ["abc", "def", "gh"]);
        assert_eq!(
            lines("extraordinarily", 40.0),
            ["extr", "aord", "inar", "ily"]
        );
        assert_eq!(lines("aaaaaaaa）", 80.0), ["aaaaaaa", "a）"]);
        assert_eq!(lines("aaaaaa）」", 60.0), ["aaaaa", "a）」"]);
        assert_eq!(lines("a)", 5.0), ["a", ")"]);
        assert_eq!(lines("    hiya", 60.0), ["    hi", "ya"]);
        let emoji = "👍🏽👍🏽👍🏽";
        assert!(
            lines(emoji, 10.0)
                .iter()
                .all(|l| l.graphemes(true).count() <= 1)
        );
    }

    #[test]
    fn blank_runs_hang_and_punctuation_squeezes_across_units() {
        assert_eq!(lines("hello world foo", 120.0), ["hello world", "foo"]);
        assert_eq!(lines("hello world foo", 50.0), ["hello", "world", "foo"]);
        assert_eq!(lines("    hiya", 80.0), ["    hiya"]);
        assert_eq!(lines("  ", 100.0), [""]);
        let squeezed = |s: &str| w(s) - s.matches("）（").count() as f32 * 5.0;
        let text = "甲）（乙";
        let mut out = Vec::new();
        wrap_lines(text, 35.0, &mut { squeezed }, |r| out.push(&text[r]));
        assert_eq!(out, [text]);
        let mut out = Vec::new();
        wrap_lines(text, 30.0, &mut { squeezed }, |r| out.push(&text[r]));
        assert_eq!(out, ["甲）", "（乙"]);
    }

    #[test]
    fn tabs_measure_to_stops_from_the_line_start() {
        let tabbed = |s: &str| {
            let past = |x: f32, c| match c {
                '\t' => ((x / 40.0).floor() + 1.0) * 40.0,
                _ => x + 10.0,
            };
            s.chars().fold(0.0, past)
        };
        let text = "x \ty";
        let mut out = Vec::new();
        wrap_lines(text, 50.0, &mut { tabbed }, |r| out.push(&text[r]));
        assert_eq!(out, [text]);
        let text = "x y\t\tz";
        let mut out = Vec::new();
        wrap_lines(text, 30.0, &mut { tabbed }, |r| out.push(&text[r]));
        assert_eq!(out, ["x y", "z"]);
    }

    #[test]
    fn real_harmonyos_font_keeps_cjk_closing_punctuation_off_the_next_line() {
        let fonts = crate::FontSystem::new(&crate::embedded_fonts()).expect("embedded fonts");
        let font = crate::Font::ui(17.0).weight(crate::FontWeight(500));
        let text = "你好吗，世界";
        let width = fonts.measure(font, "你好吗");
        let mut out = Vec::new();
        wrap_lines(text, width, &mut |s| fonts.measure(font, s), |r| {
            out.push(&text[r])
        });
        assert_eq!(out, ["你好", "吗，世", "界"]);
    }
}
