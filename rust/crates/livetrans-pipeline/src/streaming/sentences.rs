//! Early, immutable sentences inside one revisable ASR window.
use super::{Segment, SemanticSegmenter, StableCaption, SubtitleBuffer};

#[derive(Default)]
pub(super) struct Sentences {
    published: Vec<String>,
    pub(super) end_ms: i64,
}

fn key(s: &str) -> String {
    s.trim_matches(|c: char| !c.is_alphanumeric())
        .to_ascii_lowercase()
}

// Temporal verbs also occur in the transitive-verb list ("start a
// project"). Only accept the intransitive reading when a new subject
// and finite verb follow. Whisper may omit the comma in continuous speech.
fn opening_time_clause(words: &[&str]) -> Option<usize> {
    if !matches!(
        key(words.first()?).as_str(),
        "before" | "after" | "when" | "once" | "until" | "while"
    ) {
        return None;
    }
    (4..=words.len().saturating_sub(3).min(12)).find(|&n| {
        matches!(
            key(words[n - 1]).as_str(),
            "starts"
                | "started"
                | "begins"
                | "began"
                | "ends"
                | "ended"
                | "finishes"
                | "finished"
                | "closes"
                | "closed"
                | "opens"
                | "opened"
        ) && matches!(
            key(words[n]).as_str(),
            "we" | "they" | "i" | "you" | "he" | "she" | "it"
        ) && matches!(
            key(words[n + 1]).as_str(),
            "will"
                | "would"
                | "can"
                | "could"
                | "should"
                | "must"
                | "may"
                | "need"
                | "needs"
                | "have"
                | "has"
                | "are"
                | "is"
                | "am"
                | "want"
                | "plan"
        )
    })
}

// A transition belongs to the following line. Do not detach a manner
// adverb ("however you like") or a quoted word from its own clause.
pub(super) fn allow_break(left: &str, right: &str) -> bool {
    if SemanticSegmenter::is_discourse_intro(left.trim()) {
        return false;
    }
    // A deadline belongs to the predicate it qualifies. Detaching
    // "before the end of ..." can cause the translator to drop it
    // in favor of the next coordinated verb.
    if !left.trim_end().ends_with(['.', '?', '!']) {
        let mut words = right.split_whitespace().map(key);
        if matches!(
            words.next().as_deref(),
            Some("before" | "by" | "after" | "until")
        ) && words.next().as_deref() == Some("the")
            && matches!(
                words.next().as_deref(),
                Some("end" | "beginning" | "start" | "middle")
            )
            && words.next().as_deref() == Some("of")
        {
            return false;
        }
    }
    let mut tail = right.split_whitespace();
    if !tail.next().is_some_and(|word| key(word) == "however") {
        return true;
    }
    let last = left
        .split_whitespace()
        .next_back()
        .map(key)
        .unwrap_or_default();
    if matches!(last.as_str(), "word" | "term" | "say" | "spell" | "called") {
        return false;
    }
    let Some(first) = tail.next() else {
        return true;
    };
    let first = key(first);
    if matches!(
        first.as_str(),
        "much"
            | "many"
            | "hard"
            | "difficult"
            | "long"
            | "well"
            | "fast"
            | "good"
            | "far"
            | "small"
            | "large"
    ) {
        return false;
    }
    if matches!(first.as_str(), "you" | "they" | "we" | "i" | "he" | "she") {
        return tail.next().is_some_and(|v| {
            !matches!(
                key(v).as_str(),
                "like"
                    | "likes"
                    | "want"
                    | "wants"
                    | "wish"
                    | "wishes"
                    | "prefer"
                    | "prefers"
                    | "choose"
                    | "chooses"
                    | "please"
            )
        });
    }
    true
}

fn transition(words: &[&str]) -> Option<usize> {
    (3..words.len()).find(|&i| {
        let marker = key(words[i]);
        let strong = matches!(
            marker.as_str(),
            "however"
                | "therefore"
                | "nevertheless"
                | "meanwhile"
                | "moreover"
                | "furthermore"
                | "nonetheless"
                | "consequently"
                | "otherwise"
        );
        let paired = matches!(marker.as_str(), "but" | "yet" | "so" | "instead")
            && words.len() >= i + 3
            && matches!(
                key(words[i + 1]).as_str(),
                "we" | "they" | "it" | "this" | "that" | "i" | "you" | "he" | "she" | "the"
            );
        if !strong && !paired {
            return false;
        }
        let left = words[..i].join(" ");
        allow_break(&left, &words[i..].join(" ")) && SemanticSegmenter::is_complete(&left, "en")
    })
}

// A rapid partial echo can include a divergent last word. Only clip
// the visible preview. Never use this evidence to decide what to commit.
pub(super) fn onset_preview(text: &str, samples: usize) -> &str {
    if samples > 4200 * 16 {
        return text;
    }
    let words: Vec<_> = text.split_whitespace().collect();
    if words.len() * 16000 <= samples * 6 {
        return text;
    }
    for n in 6..=words.len().saturating_sub(6).min(16) {
        if words[..6]
            .iter()
            .zip(&words[n..])
            .all(|(a, b)| a.eq_ignore_ascii_case(b))
        {
            return prefix(text, n);
        }
    }
    text
}

fn prefix(text: &str, n: usize) -> &str {
    let mut rest = text;
    for _ in 0..n {
        let trimmed = rest.trim_start();
        let Some(at) = trimmed.find(char::is_whitespace) else {
            return text;
        };
        rest = &trimmed[at..];
    }
    &text[..text.len() - rest.len()]
}

// Present one readable draft to both languages. Never edit the source
// used by agreement, continuation alignment or the final pass.
pub(super) fn readable_draft(text: &str) -> &str {
    let words: Vec<_> = text.split_whitespace().collect();
    let len = words.len();
    if len < 4 {
        return text;
    }
    let prefix = |n| prefix(text, n);
    // Avoid translating a predicted second clause that will be moved to
    // another row on confirmation. Keep the delay bounded to a short tail.
    if let Some(n) = opening_time_clause(&words).or_else(|| transition(&words))
        && len - n <= 7
    {
        return prefix(n);
    }
    let mut end = len;
    if len > 5
        && key(words[len - 2]) == "and"
        && matches!(key(words[len - 1]).as_str(), "all" | "every" | "each")
    {
        end -= 2;
    }
    if words[len - 1].ends_with(['-', '…']) {
        end -= 1;
    }
    while end > 3 && len - end < 4 {
        if !matches!(
            key(words[end - 1]).as_str(),
            "a" | "an"
                | "the"
                | "our"
                | "their"
                | "your"
                | "its"
                | "my"
                | "his"
                | "her"
                | "of"
                | "for"
                | "from"
                | "with"
                | "at"
                | "in"
                | "to"
                | "near"
                | "and"
                | "that"
                | "or"
                | "but"
                | "so"
                | "before"
                | "after"
                | "because"
                | "while"
        ) {
            break;
        }
        end -= 1;
    }
    // A rushed clause after a connector can rewrite the entire first
    // translation. Wait only for its first few words, never hide a negation.
    for n in (8..end).rev().take(10) {
        if matches!(
            key(words[n]).as_str(),
            "and" | "but" | "so" | "where" | "because"
        ) && words[n..].iter().all(|w| {
            !w.chars().any(char::is_numeric)
                && !matches!(key(w).as_str(), "no" | "not" | "never")
                && !w.contains("n't")
        }) && (SemanticSegmenter::is_grammatically_complete(prefix(n), "en")
            || (n >= 12 && key(words[n]) == "and"))
        {
            return prefix(n);
        }
    }
    // A second finite clause is especially unstable at a clipped
    // infinitive ("... that we intend to pro-"). Keep the noun phrase.
    if len >= 9 && key(words[len - 2]) == "to" {
        for n in (5..len - 2).rev().take(4) {
            if matches!(key(words[n]).as_str(), "that" | "which" | "where")
                && matches!(key(words[n + 1]).as_str(), "we" | "they" | "you" | "i")
                && words[n + 2..].iter().all(|w| {
                    w.chars().all(|c| c.is_ascii_alphabetic() || c == '-')
                        && !matches!(key(w).as_str(), "no" | "not" | "never")
                })
            {
                return prefix(n);
            }
        }
    }
    if end == len { text } else { prefix(end) }
}

impl Sentences {
    pub(super) fn pending(&self, text: &str) -> String {
        let words = text.split_whitespace().collect::<Vec<_>>();
        words[self.consumed(&words, true)..].join(" ")
    }

    // Earlier punctuation, spelling and even word count can change. Re-locate
    // the boundary in this decode instead of reusing an old byte position.
    fn consumed(&self, words: &[&str], preview: bool) -> usize {
        let n = self.published.len();
        if n == 0 {
            return 0;
        }
        let keys: Vec<_> = words.iter().take(n + 13).map(|w| key(w)).collect();
        if keys.starts_with(&self.published) {
            return n;
        }
        // First look near the real boundary. A far-away exact match can
        // be an intentional repetition of the previous sentence. Only
        // visual previews may fall back to a displaced long anchor.
        for (min_size, radius) in [(2, 4), (4, 12)] {
            if radius > 4 && !preview {
                break;
            }
            for size in (min_size..=n.min(5)).rev() {
                let anchor = &self.published[n - size..];
                if let Some(at) = keys
                    .windows(size)
                    .enumerate()
                    .filter(|(i, w)| *w == anchor && (i + size).abs_diff(n) <= radius)
                    .map(|(i, _)| i + size)
                    .min_by_key(|end| end.abs_diff(n))
                {
                    return at;
                }
            }
        }
        n.min(words.len())
    }

    pub(super) fn observe(
        &mut self,
        text: &str,
        agreed: usize,
        start: i64,
        end: i64,
        allow_opening: bool,
    ) -> Option<StableCaption> {
        let words: Vec<_> = text.split_whitespace().collect();
        let from = self.consumed(&words, false);
        let remaining = &words[from..];
        let begin = start.max(self.end_ms);
        let elapsed = end - begin;
        if remaining.len() < 3 || elapsed < 700 {
            return None;
        }
        let tail = remaining.join(" ");
        let stable = agreed.saturating_sub(from);
        let due = elapsed >= SubtitleBuffer::DEFAULT_BASE_MAX_WAIT_MS - 200;
        let count = |at: usize| tail[..at].split_whitespace().count();
        // Match RealtimePipeline: a candidate is not a commit until its
        // left side survives another ASR snapshot. Numeric labels need an
        // endpoint, as the first decode often confuses "4." with "For".
        let safe = |n: usize| {
            n > 0
                && n < remaining.len()
                && n <= stable
                && remaining[..n]
                    .iter()
                    .any(|word| word.chars().any(char::is_alphabetic))
        };
        let legal = |n: usize| allow_break(&remaining[..n].join(" "), &remaining[n..].join(" "));
        let marker = transition(remaining);
        let n = SemanticSegmenter::paragraph_breaks(&tail)
            .into_iter()
            .map(count)
            .chain(marker)
            .filter(|&n| safe(n) && legal(n))
            .min()
            .or_else(|| {
                if allow_opening
                    && from == 0
                    && elapsed >= 2400
                    && let Some(n) = opening_time_clause(remaining)
                    && safe(n)
                {
                    return Some(n);
                }
                if !due {
                    return None;
                }
                // Long, punctuation-free turns: prefer a connector after a
                // complete thought. Leave the last words for the next pass.
                let limit = remaining.len().saturating_sub(2).min(22);
                let ready = |n: usize| {
                    safe(n)
                        && legal(n)
                        && SemanticSegmenter::is_grammatically_complete(
                            &remaining[..n].join(" "),
                            "en",
                        )
                };
                (6..=limit)
                    .find(|&n| {
                        matches!(
                            remaining[n],
                            "and"
                                | "but"
                                | "because"
                                | "where"
                                | "before"
                                | "while"
                                | "when"
                                | "so"
                        ) && ready(n)
                    })
                    .or_else(|| {
                        (6..=limit).rev().find(|&n| {
                            // A prefix can pass the verb test and still end
                            // on an adjective. Require a phrase boundary too.
                            matches!(
                                remaining[n],
                                "for" | "from" | "with" | "during" | "near" | "after" | "at" | "in"
                            ) && ready(n)
                        })
                    })
                    .or_else(|| {
                        (7..=limit).rev().find(|&n| {
                            // A long attached phrase can lack its own finite
                            // verb. Use a conjunction instead of splitting a word.
                            matches!(
                                remaining[n],
                                "and" | "before" | "after" | "where" | "when" | "but" | "so"
                            ) && safe(n)
                                && legal(n)
                        })
                    })
            })?;
        let boundary = begin + elapsed * n as i64 / remaining.len() as i64;
        self.published = words[..from + n].iter().map(|w| key(w)).collect();
        self.end_ms = boundary;
        Some(StableCaption {
            text: remaining[..n].join(" "),
            start_ms: begin,
            end_ms: boundary,
            no_speech_probability: None,
            avg_log_probability: None,
        })
    }

    pub(super) fn trim_final(&self, segments: &mut Vec<Segment>, origin: i64) {
        if self.published.is_empty() {
            return;
        }
        let words: Vec<_> = segments
            .iter()
            .flat_map(|s| s.text.split_whitespace())
            .collect();
        let mut skip = self.consumed(&words, false);
        let earliest = (self.end_ms - origin).max(0) as f64;
        segments.retain_mut(|s| {
            let n = s.text.split_whitespace().count();
            if n <= skip {
                skip -= n;
                return false;
            }
            if skip > 0 {
                s.text = s
                    .text
                    .split_whitespace()
                    .skip(skip)
                    .collect::<Vec<_>>()
                    .join(" ");
                skip = 0;
            }
            s.start_ms = s.start_ms.max(earliest);
            s.end_ms = s.end_ms.max(s.start_ms);
            true
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn segment(text: &str) -> Segment {
        Segment {
            text: text.into(),
            start_ms: 0.,
            end_ms: 8500.,
            avg_log_probability: None,
            no_speech_probability: None,
        }
    }
    #[test]
    fn divergent_onset_echo_is_only_clipped_on_a_fast_preview() {
        let phrase = "After the call ends, we will begin the review.";
        let text = format!("{phrase} After the call ends, we will begin again.");
        assert_eq!(onset_preview(&text, 2400 * 16), phrase);
        assert_eq!(onset_preview(&text, 5000 * 16), text);
        assert_eq!(
            readable_draft("for the entire engineering team and all"),
            "for the entire engineering team"
        );
    }

    #[test]
    fn readable_draft_does_not_change_raw_agreement_or_hide_a_complete_object() {
        for (raw, expected) in [
            ("The revised budget for our", "The revised budget"),
            (
                "The revised budget for our team",
                "The revised budget for our team",
            ),
            (
                "They have approved the new schedule and the fi-",
                "They have approved the new schedule",
            ),
            (
                "Before the meeting starts, we need to check",
                "Before the meeting starts,",
            ),
            (
                "They received the new copy of the",
                "They received the new copy",
            ),
            ("The budget is 4.5", "The budget is 4.5"),
            (
                "We can book a room at the hotel and not pay",
                "We can book a room at the hotel and not pay",
            ),
            ("Do not go", "Do not go"),
            (
                "We are sending more parts that we need to rep-",
                "We are sending more parts",
            ),
            (
                "We are sending more parts that we need to repair tomorrow",
                "We are sending more parts that we need to repair tomorrow",
            ),
        ] {
            assert_eq!(readable_draft(raw), expected);
        }
    }

    #[test]
    fn agreement_publishes_once_and_endpoint_keeps_the_repeated_next_sentence() {
        let mut s = Sentences::default();
        let input = "Please send the updated report. We will review it.";
        assert!(s.observe(input, 0, 1000, 3000, true).is_none());
        let first = s.observe(input, 5, 1000, 4400, true).unwrap();
        assert_eq!(first.text, "Please send the updated report.");
        assert!(s.observe(input, 9, 1000, 4800, true).is_none());
        let mut final_pass = vec![
            segment("Please also send the updated report."),
            segment("Please send the updated report. We will review it."),
        ];
        s.trim_final(&mut final_pass, 1000);
        assert_eq!(final_pass.len(), 1);
        assert_eq!(final_pass[0].text, input);
        assert_eq!(final_pass[0].start_ms as i64 + 1000, first.end_ms);
    }
    #[test]
    fn incomplete_word_or_dangling_phrase_cannot_trigger_translation() {
        let mut s = Sentences::default();
        for input in [
            "We expect to",
            "We expect to recei",
            "We expect to receive the report.",
        ] {
            assert!(s.observe(input, 10, 0, 1800, true).is_none());
        }
        assert_eq!(
            s.observe(
                "We expect to receive the report. How are you?",
                6,
                0,
                3400,
                true
            )
            .unwrap()
            .text,
            "We expect to receive the report."
        );
    }
    #[test]
    fn opening_time_clause_waits_for_confirmation() {
        for text in [
            "Before the meeting starts, we need to confirm that everyone has received the updated version",
            "Before the meeting starts we need to confirm that everyone has received the updated version",
            "After the session ends they will share the minutes with us",
        ] {
            let mut s = Sentences::default();
            assert!(s.observe(text, 0, 0, 4736, false).is_none());
            assert!(s.observe(text, 0, 0, 4736, true).is_none());
            let first = s.observe(text, 4, 0, 4736, true).unwrap();
            assert_eq!(first.text.split_whitespace().count(), 4);
            let mut full = vec![segment(text)];
            s.trim_final(&mut full, 0);
            assert_eq!(format!("{} {}", first.text, full[0].text), text);
        }
    }

    #[test]
    fn no_opening_cut_inside_an_object_or_at_the_moving_edge() {
        for text in [
            "Before the meeting starts we need",
            "Before the meeting starts we need to confirm the date",
            "Before the update we need to check the items",
            "When our team starts the new project we need more resources",
            "The new project starts we should",
        ] {
            let mut s = Sentences::default();
            let time = if text.ends_with("date") { 2000 } else { 4736 };
            assert!(s.observe(text, 0, 0, time, true).is_none(), "{text}");
        }
    }

    #[test]
    fn keep_deadline_and_relocate_a_shifted_long_prefix() {
        let mut s = Sentences::default();
        let head =
            "where we expect to install the first production line before the end of September";
        let text = format!("{head} and train the local engineers");
        let n = head.split_whitespace().count();
        assert_eq!(s.observe(&text, n, 0, 5500, true).unwrap().text, head);
        let shifted = format!("as you can see there is a port {text}");
        assert_eq!(s.pending(&shifted), "and train the local engineers");
        assert!(allow_break(
            "We agreed.",
            "Before the end of June we must finish"
        ));
        assert!(allow_break("We agree", "before we begin"));
    }

    #[test]
    fn timeout_preserves_noun_phrases() {
        let mut s = Sentences::default();
        let text = "We have received the updated version of the project schedule";
        assert!(s.observe(text, 9, 0, 5000, true).is_none());
        let next = format!("{text} and we will review it");
        assert_eq!(s.observe(&next, 10, 0, 5900, true).unwrap().text, text);
    }

    #[test]
    fn transition_locks_only_the_left_side_and_survives_a_revised_prefix() {
        let mut s = Sentences::default();
        let input = "The project is ready HOWEVER";
        assert!(s.observe(input, 0, 0, 1950, false).is_none());
        let first = s.observe(input, 4, 0, 1950, false).unwrap();
        assert_eq!(first.text, "The project is ready");
        let next =
            "The new project is ready. However, we still need more time therefore we should wait.";
        assert!(s.pending(next).starts_with("However, we"));
        let second = s.observe(next, 11, 0, 3800, false).unwrap();
        assert_eq!(s.pending(next), "therefore we should wait.");
        assert_eq!(second.text, "However, we still need more time");
        assert_eq!(second.start_ms, first.end_ms);
        let mut rows = vec![segment(next)];
        s.trim_final(&mut rows, 0);
        assert_eq!(rows[0].text, "therefore we should wait.");
    }

    #[test]
    fn keywords_are_words_not_quoted_tokens_or_manner_adverbs() {
        for text in [
            "We have to however",
            "The team is ready howev",
            "We discussed the word however today",
            "You can arrange the files however you like",
            "The team is ready however difficult it may be",
            "We have enough time howeverly",
        ] {
            assert!(
                Sentences::default()
                    .observe(text, 3, 0, 2300, false)
                    .is_none(),
                "{text}"
            );
        }
        for text in [
            "We are ready however we need more time",
            "We are ready. However, we need more time",
            "We are ready therefore we can begin",
            "We are ready but we should wait",
        ] {
            assert_eq!(
                Sentences::default()
                    .observe(text, 3, 0, 2300, true)
                    .unwrap()
                    .text
                    .trim_end_matches('.'),
                "We are ready"
            );
        }
    }

    #[test]
    fn even_after_timeout_unconfirmed_and_numeric_prefixes_remain_revisable() {
        let mut s = Sentences::default();
        assert!(
            s.observe("We are ready however we need more time", 2, 0, 5300, true)
                .is_none()
        );
        assert!(
            s.observe("4. We need more time", 3, 0, 5300, true)
                .is_none()
        );
    }

    #[test]
    fn continuous_turn_can_release_a_clause_before_the_window_limit() {
        let mut s = Sentences::default();
        let text = "We received the signed agreement from the customer and we will review the final documents tomorrow";
        let first = s.observe(text, 10, 0, 4500, true).unwrap();
        assert!(first.text.ends_with("customer"));
        let mut rows = vec![segment(text)];
        s.trim_final(&mut rows, 0);
        assert_eq!(format!("{} {}", first.text, rows[0].text), text);
    }
}
