//! Caption timing constants and the sentence-boundary scanner ported from
//! `lib/models/caption_timing.dart`.
//!
//! The Dart `captionBoundary` regular expression is
//! `(?:[。！？!?…]+|\.(?=\s|$))["'”’」』）)]*`. Rust's `regex` crate does not
//! support lookahead, so the dot-with-following-whitespace-or-end alternative
//! is implemented by a small scanner. Offsets are UTF-8 byte offsets in Rust
//! (Dart uses UTF-16 code units).

use std::ops::Range;
use std::time::Duration;

/// Timing constants exposed under the Dart class's name.
pub struct CaptionTiming;

impl CaptionTiming {
    pub const REFRESH: Duration = Duration::from_millis(200);
    pub const STABLE: Duration = Duration::from_millis(400);
    pub const SILENCE_MS: i64 = 600;
    pub const MINIMUM_DWELL: Duration = Duration::from_millis(1500);
    pub const IDLE: Duration = Duration::from_secs(5);
}

/// `true` for the closing punctuation accepted by the Dart regex's trailing
/// `["'”’」』）)]*` group.
fn is_caption_closer(ch: char) -> bool {
    matches!(ch, '"' | '\'' | '”' | '’' | '」' | '』' | '）' | ')')
}

/// `true` for the sentence-ending punctuation of the first alternative.
fn is_caption_end_punctuation(ch: char) -> bool {
    matches!(ch, '。' | '！' | '？' | '!' | '?' | '…')
}

/// All sentence boundaries in `text`, as byte ranges. Equivalent to
/// `captionBoundary.allMatches(text)` in Dart.
///
/// A boundary is a maximal run of `。！？!?…`, or a single `.` immediately
/// followed by whitespace or the end of the string, followed by any number of
/// closing quotes or brackets. The character after the dot is only checked,
/// not consumed. Matches are non-overlapping and returned in ascending order.
pub fn caption_boundary_ranges(text: &str) -> Vec<Range<usize>> {
    let mut result = Vec::new();
    let mut cursor = 0;
    while cursor < text.len() {
        let Some((relative, ch)) = text[cursor..].char_indices().next() else {
            break;
        };
        let start = cursor + relative;
        let after = start + ch.len_utf8();

        let boundary_end = if is_caption_end_punctuation(ch) {
            let mut end = after;
            while let Some(next) = text[end..].chars().next() {
                if is_caption_end_punctuation(next) {
                    end += next.len_utf8();
                } else {
                    break;
                }
            }
            Some(end)
        } else if ch == '.' {
            let next = text[after..].chars().next();
            if next.is_none_or(char::is_whitespace) {
                Some(after)
            } else {
                None
            }
        } else {
            None
        };

        if let Some(mut end) = boundary_end {
            while let Some(next) = text[end..].chars().next() {
                if is_caption_closer(next) {
                    end += next.len_utf8();
                } else {
                    break;
                }
            }
            result.push(start..end);
            cursor = end;
        } else {
            cursor = after;
        }
    }
    result
}

/// The first sentence boundary at or after byte offset `from`, if any.
///
/// `from` is expected to lie on a UTF-8 character boundary (as with all Rust
/// string slicing). Returned ranges use byte offsets into `text`.
pub fn caption_boundary_after(text: &str, from: usize) -> Option<Range<usize>> {
    caption_boundary_ranges(&text[from..])
        .into_iter()
        .next()
        .map(|range| (range.start + from)..(range.end + from))
}
