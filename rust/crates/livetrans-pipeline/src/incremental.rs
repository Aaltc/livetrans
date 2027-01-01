//! Stable-prefix caption commitment for incremental decoding.
//!
//! Whisper's hypothesis for a live utterance is allowed to change while more
//! audio arrives.  Committing the newest transcript immediately would leak
//! unstable words and punctuation into the translation worker.  This module
//! keeps the text that two consecutive hypotheses agree on, then exposes only
//! complete sentences from that stable prefix as final captions.  Timestamps
//! come from the whisper segment(s) covering each sentence.

use livetrans_engine::Segment;

use super::{PipelineError, TimedSegment, normalize_segments};

#[derive(Debug, Clone, PartialEq)]
pub struct StableCaption {
    pub text: String,
    pub start_ms: i64,
    pub end_ms: i64,
    pub no_speech_probability: Option<f64>,
    pub avg_log_probability: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct IncrementalUpdate {
    /// Full latest ASR hypothesis for the current utterance.
    pub transcript: String,
    /// The not-yet-final tail of the latest hypothesis.
    pub partial: String,
    /// Complete sentences that became stable on this update.
    pub finalized: Vec<StableCaption>,
    /// Number of leading characters shared by this and the previous hypothesis.
    /// This is the character-stable prefix consumed by the semantic streaming
    /// buffer before a complete sentence has been confirmed.
    pub stable_chars: usize,
    /// Timestamp range of the segment spans covering `stable_chars`.
    pub stable_start_ms: i64,
    pub stable_end_ms: i64,
}

#[derive(Debug, Default)]
pub struct IncrementalCommitPolicy {
    previous: Vec<char>,
    has_previous: bool,
    committed_chars: usize,
    committed_text: String,
}

#[derive(Debug, Clone)]
struct TextSpan {
    start_char: usize,
    end_char: usize,
    start_ms: i64,
    end_ms: i64,
    no_speech_probability: Option<f64>,
    avg_log_probability: Option<f64>,
}

impl IncrementalCommitPolicy {
    pub fn new() -> Self {
        Self::default()
    }

    /// Forget all utterance-local state after an endpoint or source switch.
    pub fn reset(&mut self) {
        self.previous.clear();
        self.has_previous = false;
        self.committed_chars = 0;
        self.committed_text.clear();
    }

    /// Observe a non-final decode. Only text shared by the previous and
    /// current hypotheses is eligible for commitment, and only through the
    /// last complete sentence boundary.
    pub fn observe(&mut self, segments: &[Segment]) -> Result<IncrementalUpdate, PipelineError> {
        self.observe_with_prefix(segments, None)
    }

    pub(crate) fn observe_with_prefix(
        &mut self,
        segments: &[Segment],
        worker_stable: Option<usize>,
    ) -> Result<IncrementalUpdate, PipelineError> {
        let timed = normalize_segments(segments)?;
        let (transcript, spans) = join_timed_segments(&timed);
        let current = transcript.chars().collect::<Vec<_>>();
        let stable = if let Some(confirmed) = worker_stable {
            confirmed.min(current.len())
        } else if self.has_previous {
            common_prefix_len(&self.previous, &current)
        } else {
            0
        };

        let mut finalized = Vec::new();
        let prefix_is_intact = self.prefix_is_intact(&current);
        if prefix_is_intact && stable > self.committed_chars {
            let ends = complete_sentence_ends(&current, self.committed_chars, stable);
            if let Some(end) = ends.last().copied()
                && end > self.committed_chars
            {
                finalized = sentences_in_range(&current, &spans, self.committed_chars, end);
                self.committed_chars = end;
                self.committed_text = current[..end].iter().collect();
            }
        }

        let partial = if prefix_is_intact && self.committed_chars <= current.len() {
            current[self.committed_chars..]
                .iter()
                .collect::<String>()
                .trim()
                .to_owned()
        } else {
            transcript.clone()
        };
        self.previous = current;
        self.has_previous = true;
        let (stable_start_ms, stable_end_ms) = span_time_range(&spans, stable);
        Ok(IncrementalUpdate {
            transcript,
            partial,
            finalized,
            stable_chars: stable,
            stable_start_ms,
            stable_end_ms,
        })
    }

    /// End the utterance using its last audio snapshot. Everything not
    /// already committed becomes final, even when Whisper produced no
    /// terminal punctuation for the tail. State is reset for the next
    /// utterance after this call.
    pub fn finish(&mut self, segments: &[Segment]) -> Result<IncrementalUpdate, PipelineError> {
        let timed = normalize_segments(segments)?;
        let (transcript, spans) = join_timed_segments(&timed);
        let current = transcript.chars().collect::<Vec<_>>();
        let prefix_is_intact = self.prefix_is_intact(&current);
        let start = if prefix_is_intact {
            self.committed_chars
        } else {
            0
        };
        let mut finalized = if start < current.len() {
            sentences_in_range(&current, &spans, start, current.len())
        } else {
            Vec::new()
        };
        if !prefix_is_intact && !self.committed_text.is_empty() {
            // Whisper may revise punctuation-only details in the prefix after
            // a sentence was committed (for example "morning," becomes
            // "morning"). The text no longer shares the old prefix, but that
            // audio was already translated and shown. Suppress only the
            // already-committed occurrences (as a multiset, so a genuinely
            // repeated "Thank you." later in the same utterance still gets
            // emitted).
            let mut already_committed = committed_sentence_keys(&self.committed_text);
            finalized.retain(|caption| {
                let key = sentence_dedupe_key(&caption.text);
                if let Some((_, remaining)) = already_committed
                    .iter_mut()
                    .find(|(committed, remaining)| *committed == key && *remaining > 0)
                {
                    *remaining -= 1;
                    false
                } else {
                    true
                }
            });
        }
        self.reset();
        let (stable_start_ms, stable_end_ms) = span_time_range(&spans, current.len());
        Ok(IncrementalUpdate {
            transcript,
            partial: String::new(),
            finalized,
            stable_chars: current.len(),
            stable_start_ms,
            stable_end_ms,
        })
    }

    fn prefix_is_intact(&self, current: &[char]) -> bool {
        self.committed_chars <= current.len()
            && current[..self.committed_chars].iter().eq(self
                .committed_text
                .chars()
                .collect::<Vec<_>>()
                .iter())
    }
}

fn join_timed_segments(segments: &[TimedSegment]) -> (String, Vec<TextSpan>) {
    let mut transcript = String::new();
    let mut spans = Vec::new();
    let mut cursor = 0usize;
    for segment in segments {
        let text = segment
            .text
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        let length = text.chars().count();
        if length == 0 {
            continue;
        }
        if !transcript.is_empty() {
            transcript.push(' ');
            cursor += 1;
        }
        let start_char = cursor;
        transcript.push_str(&text);
        cursor += length;
        spans.push(TextSpan {
            start_char,
            end_char: cursor,
            start_ms: segment.start_ms,
            end_ms: segment.end_ms,
            no_speech_probability: segment.no_speech_probability,
            avg_log_probability: segment.avg_log_probability,
        });
    }
    (transcript, spans)
}

fn common_prefix_len(left: &[char], right: &[char]) -> usize {
    left.iter().zip(right).take_while(|(a, b)| a == b).count()
}

fn span_time_range(spans: &[TextSpan], char_count: usize) -> (i64, i64) {
    let first = spans.iter().find(|span| span.start_char < char_count);
    let last = spans.iter().rev().find(|span| span.start_char < char_count);
    match (first, last) {
        (Some(first), Some(last)) => (first.start_ms, last.end_ms),
        _ => (0, 0),
    }
}

fn sentence_dedupe_key(text: &str) -> String {
    text.chars()
        .filter(|character| character.is_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect()
}

fn committed_sentence_keys(committed_text: &str) -> Vec<(String, usize)> {
    let chars = committed_text.chars().collect::<Vec<_>>();
    let mut boundaries = complete_sentence_ends(&chars, 0, chars.len());
    if boundaries.last().copied() != Some(chars.len()) {
        boundaries.push(chars.len());
    }
    let mut counts: Vec<(String, usize)> = Vec::new();
    let mut start = 0;
    for end in boundaries {
        let key = sentence_dedupe_key(&chars[start..end].iter().collect::<String>());
        if !key.is_empty() {
            if let Some((_, count)) = counts.iter_mut().find(|(existing, _)| *existing == key) {
                *count += 1;
            } else {
                counts.push((key, 1));
            }
        }
        start = end;
    }
    counts
}

fn sentences_in_range(
    chars: &[char],
    spans: &[TextSpan],
    start: usize,
    end: usize,
) -> Vec<StableCaption> {
    let mut result = Vec::new();
    let mut cursor = start;
    for boundary in complete_sentence_ends(chars, start, end)
        .into_iter()
        .chain(std::iter::once(end))
    {
        if boundary <= cursor {
            continue;
        }
        let text = chars[cursor..boundary]
            .iter()
            .collect::<String>()
            .trim()
            .to_owned();
        let text_start = cursor + (text.chars().count() - text.trim_start().chars().count());
        let text_end = text_start + text.trim().chars().count();
        if text.is_empty() {
            cursor = boundary;
            continue;
        }
        let covering = spans
            .iter()
            .filter(|span| span.end_char > text_start && span.start_char < text_end)
            .collect::<Vec<_>>();
        let first = covering.first().copied();
        let last = covering.last().copied();
        result.push(StableCaption {
            text,
            start_ms: first.map(|span| span.start_ms).unwrap_or_default(),
            end_ms: last.map(|span| span.end_ms).unwrap_or_default(),
            no_speech_probability: first.and_then(|span| span.no_speech_probability),
            avg_log_probability: last.and_then(|span| span.avg_log_probability),
        });
        cursor = boundary;
    }
    result
}

/// Exclusive end positions of complete sentences in `chars[start..end]`.
///
/// An ASCII ellipsis is deliberately not a sentence boundary here. Whisper
/// and CTranslate2 frequently emit `...` at the end of an incomplete live
/// hypothesis (for example `Today we will review...`). Committing that as a
/// final caption splits the utterance and sends a truncated fragment to
/// translation before the next decode has a chance to finish the sentence.
/// Keep it in the stable partial until a real terminator arrives or
/// [`IncrementalCommitPolicy::finish`] flushes the utterance.
fn complete_sentence_ends(chars: &[char], start: usize, end: usize) -> Vec<usize> {
    let end = end.min(chars.len());
    let mut result = Vec::new();
    let mut index = start;
    while index < end {
        if !matches!(chars[index], '.' | '!' | '?') {
            index += 1;
            continue;
        }
        let run_start = index;
        let mut after = index + 1;
        while after < end && matches!(chars[after], '.' | '!' | '?') {
            after += 1;
        }
        let mut boundary = after;
        while boundary < end && matches!(chars[boundary], '"' | '\'' | '”' | '’' | ')' | ']') {
            boundary += 1;
        }
        let followed_by_break = boundary == end || chars[boundary].is_whitespace();
        let all_dots = chars[run_start..after].iter().all(|ch| *ch == '.');
        let ellipsis = all_dots && after - run_start >= 2;
        let abbreviation = all_dots && is_abbreviation_before(chars, run_start);
        if followed_by_break && !abbreviation && !ellipsis {
            result.push(boundary);
            index = boundary;
        } else {
            index = after;
        }
    }
    result
}

fn is_abbreviation_before(chars: &[char], period: usize) -> bool {
    let mut begin = period;
    while begin > 0
        && (chars[begin - 1].is_alphanumeric() || matches!(chars[begin - 1], '.' | '\'' | '’'))
    {
        begin -= 1;
    }
    let token = chars[begin..period]
        .iter()
        .collect::<String>()
        .to_lowercase();
    if token.is_empty() {
        return false;
    }
    const ABBREVIATIONS: &[&str] = &[
        "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "inc", "ltd", "no", "fig",
        "eq", "dept", "est", "e.g", "i.e", "u.s", "u.k", "a.m", "p.m",
    ];
    token.chars().count() == 1 || token.contains('.') || ABBREVIATIONS.contains(&token.as_str())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn segment(text: &str, start: f64, end: f64) -> Segment {
        Segment {
            text: text.into(),
            start_ms: start,
            end_ms: end,
            no_speech_probability: Some(0.01),
            avg_log_probability: Some(-0.2),
        }
    }

    #[test]
    fn only_confirmed_complete_sentences_are_committed() {
        let mut policy = IncrementalCommitPolicy::new();
        let first = policy
            .observe(&[segment("Good morning, everyone.", 0.0, 800.0)])
            .unwrap();
        assert!(first.finalized.is_empty());
        assert_eq!(first.partial, "Good morning, everyone.");

        let revised = policy
            .observe(&[segment("Good morning, everyone!", 0.0, 1500.0)])
            .unwrap();
        assert!(revised.finalized.is_empty());

        let broken = policy
            .observe(&[
                segment("Good morning everyone.", 0.0, 2000.0),
                segment("Welcome to", 2000.0, 3000.0),
            ])
            .unwrap();
        assert!(broken.finalized.is_empty());

        let stable = policy
            .observe(&[
                segment("Good morning everyone. Welcome to", 0.0, 2000.0),
                segment("the meeting.", 2000.0, 3500.0),
            ])
            .unwrap();
        assert_eq!(stable.finalized.len(), 1);
        assert_eq!(stable.finalized[0].text, "Good morning everyone.");
        assert_eq!(stable.finalized[0].start_ms, 0);
        assert_eq!(stable.finalized[0].end_ms, 2000);
        assert_eq!(stable.partial, "Welcome to the meeting.");

        let finished = policy
            .finish(&[
                segment("Good morning everyone. Welcome to", 0.0, 2000.0),
                segment("the meeting.", 2000.0, 3500.0),
            ])
            .unwrap();
        assert_eq!(finished.finalized.len(), 1);
        assert_eq!(finished.finalized[0].text, "Welcome to the meeting.");
        assert_eq!(finished.finalized[0].start_ms, 0);
        assert_eq!(finished.finalized[0].end_ms, 3500);
        assert_eq!(finished.partial, "");
    }

    #[test]
    fn end_of_utterance_commits_even_without_terminal_punctuation() {
        let mut policy = IncrementalCommitPolicy::new();
        assert!(
            policy
                .observe(&[segment("Please wait for", 0.0, 700.0)])
                .unwrap()
                .finalized
                .is_empty()
        );
        let finished = policy
            .finish(&[segment("Please wait for the signal", 0.0, 1100.0)])
            .unwrap();
        assert_eq!(finished.finalized.len(), 1);
        assert_eq!(finished.finalized[0].text, "Please wait for the signal");
    }

    #[test]
    fn terminal_runs_opening_closers_and_abbreviations_are_handled() {
        let chars = "\"Dr. Smith\" arrived! Really?! Yes."
            .chars()
            .collect::<Vec<_>>();
        let ends = complete_sentence_ends(&chars, 0, chars.len());
        assert_eq!(ends.len(), 3);
        assert_eq!(
            chars[..ends[0]].iter().collect::<String>(),
            "\"Dr. Smith\" arrived!"
        );
        assert_eq!(
            chars[ends[0]..ends[1]].iter().collect::<String>(),
            " Really?!"
        );
        assert_eq!(chars[ends[1]..ends[2]].iter().collect::<String>(), " Yes.");
    }

    #[test]
    fn ellipsis_remains_partial_until_a_complete_sentence_or_endpoint() {
        let chars = "Today we will review... the budget. Really?"
            .chars()
            .collect::<Vec<_>>();
        let ends = complete_sentence_ends(&chars, 0, chars.len());
        let sentences = ends
            .into_iter()
            .scan(0, |start, end| {
                let text = chars[*start..end].iter().collect::<String>();
                *start = end;
                Some(text)
            })
            .collect::<Vec<_>>();
        assert_eq!(
            sentences,
            ["Today we will review... the budget.", " Really?"]
        );

        let mut policy = IncrementalCommitPolicy::new();
        let fragment = [segment("Today we will review...", 0.0, 1300.0)];
        let first = policy.observe(&fragment).unwrap();
        assert!(first.finalized.is_empty());
        assert_eq!(first.partial, "Today we will review...");
        let repeated_fragment = policy.observe(&fragment).unwrap();
        assert!(
            repeated_fragment.finalized.is_empty(),
            "two hypotheses agreeing on a truncated tail must not finalize it"
        );
        assert_eq!(repeated_fragment.partial, "Today we will review...");

        let expanded = [segment(
            "Today we will review the budget and discuss our next product release. Please",
            0.0,
            3200.0,
        )];
        let growing = policy.observe(&expanded).unwrap();
        assert!(growing.finalized.is_empty());
        let confirmed = policy.observe(&expanded).unwrap();
        assert_eq!(confirmed.finalized.len(), 1);
        assert_eq!(
            confirmed.finalized[0].text,
            "Today we will review the budget and discuss our next product release."
        );
        assert_eq!(confirmed.partial, "Please");
    }

    #[test]
    fn finish_flushes_a_deferred_ellipsis_tail() {
        let mut policy = IncrementalCommitPolicy::new();
        let fragment = [segment("Today we will review...", 0.0, 1300.0)];
        policy.observe(&fragment).unwrap();
        let repeated = policy.observe(&fragment).unwrap();
        assert!(repeated.finalized.is_empty());
        let finished = policy.finish(&fragment).unwrap();
        assert_eq!(finished.finalized.len(), 1);
        assert_eq!(finished.finalized[0].text, "Today we will review...");
    }

    #[test]
    fn reset_forgets_previous_utterance_and_resumes() {
        let mut policy = IncrementalCommitPolicy::new();
        policy
            .finish(&[segment("First utterance.", 0.0, 1000.0)])
            .unwrap();
        let update = policy
            .observe(&[segment("Second utterance", 0.0, 500.0)])
            .unwrap();
        assert!(update.finalized.is_empty());
        assert_eq!(update.partial, "Second utterance");
        let done = policy
            .finish(&[segment("Second utterance.", 0.0, 800.0)])
            .unwrap();
        assert_eq!(done.finalized[0].text, "Second utterance.");
    }

    #[test]
    fn punctuation_revision_does_not_reemit_an_already_committed_sentence() {
        let mut policy = IncrementalCommitPolicy::new();
        assert!(
            policy
                .observe(&[segment("Good morning, everyone.", 0.0, 800.0)])
                .unwrap()
                .finalized
                .is_empty()
        );
        let committed = policy
            .observe(&[segment("Good morning, everyone.", 0.0, 800.0)])
            .unwrap();
        assert_eq!(committed.finalized.len(), 1);
        assert_eq!(committed.finalized[0].text, "Good morning, everyone.");

        let revised = policy
            .observe(&[
                segment("Good morning everyone.", 0.0, 1200.0),
                segment("Welcome to the quarterly planning meeting.", 1200.0, 3000.0),
            ])
            .unwrap();
        assert!(revised.finalized.is_empty());
        let finished = policy
            .finish(&[
                segment("Good morning everyone.", 0.0, 1200.0),
                segment("Welcome to the quarterly planning meeting.", 1200.0, 3000.0),
                segment("Today we will review the budget.", 3000.0, 5000.0),
                segment("Please share your questions at the end.", 5000.0, 6500.0),
            ])
            .unwrap();
        let texts = finished
            .finalized
            .iter()
            .map(|caption| caption.text.as_str())
            .collect::<Vec<_>>();
        assert_eq!(
            texts,
            [
                "Welcome to the quarterly planning meeting.",
                "Today we will review the budget.",
                "Please share your questions at the end.",
            ]
        );
        assert!(texts.iter().all(|text| !text.contains("Good morning")));
    }

    #[test]
    fn punctuation_revision_keeps_genuinely_repeated_sentences() {
        let mut policy = IncrementalCommitPolicy::new();
        policy
            .observe(&[segment("Thank you.", 0.0, 500.0)])
            .unwrap();
        let committed = policy
            .observe(&[segment("Thank you.", 0.0, 500.0)])
            .unwrap();
        assert_eq!(committed.finalized.len(), 1);
        let finished = policy
            .finish(&[
                segment("Thank you!", 0.0, 500.0),
                segment("Thank you!", 500.0, 1000.0),
                segment("Thank you!", 1000.0, 1500.0),
            ])
            .unwrap();
        assert_eq!(finished.finalized.len(), 2);
        assert!(
            finished
                .finalized
                .iter()
                .all(|caption| caption.text == "Thank you!")
        );
    }
}
