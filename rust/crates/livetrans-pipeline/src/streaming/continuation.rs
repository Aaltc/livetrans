//! Reconcile the small amount of audio heard on both sides of a live window.
//! Only unpublished words are revisable. One join is consumed by one final.
use super::{Segment, StableCaption, number_word_key, word_spans};

fn word_body(word: &str) -> &str {
    word.trim_end_matches(['.', ',', '!', '?', ':', ';'])
}

// A short first decode can loop on a fragment ("the project, the
// project, the proj, ..."). Never apply this test to the endpoint.
pub(super) fn looping_onset(segments: &[Segment], samples: usize) -> bool {
    if samples >= 16_000 {
        return false;
    }
    let words = segments
        .iter()
        .flat_map(|s| s.text.split_whitespace())
        .map(word_body)
        .collect::<Vec<_>>();
    words.len() >= 6
        && words.len() * 16_000 > samples * 8
        && words
            .windows(4)
            .any(|w| w[0].eq_ignore_ascii_case(w[2]) && w[1].eq_ignore_ascii_case(w[3]))
}

/// Only use independently repeated, complete words as insurance against
/// a blank retry. A nonempty endpoint always supersedes this estimate.
pub(super) fn agreement(previous: &[Segment], current: &[Segment]) -> Option<Segment> {
    let mut old = previous.iter().flat_map(|s| s.text.split_whitespace());
    let mut prefix = Vec::new();
    let mut end = 0.;
    'outer: for s in current {
        for word in s.text.split_whitespace() {
            if !old.next().is_some_and(|w| {
                // A period often turns into a comma before "however".
                // Preserve internal punctuation, numbers and clipped words.
                let body = word_body(w);
                !body.is_empty() && body.eq_ignore_ascii_case(word_body(word))
            }) {
                break 'outer;
            }
            prefix.push(word);
            end = s.end_ms;
        }
    }
    if prefix.len() < 3 {
        return None;
    }
    let mut segment = current.first()?.clone();
    segment.text = prefix.join(" ");
    segment.end_ms = end;
    Some(segment)
}

#[derive(Debug)]
pub(super) struct Continuation {
    pub(super) pending: StableCaption,
}

impl Continuation {
    pub(super) fn hold(rows: &mut Vec<StableCaption>) -> Option<Self> {
        let mut pending = rows.pop()?;
        // Keep a short phrase in the live preview. Avoid holding a whole
        // multi-clause window until the next endpoint.
        let chars: Vec<_> = pending.text.chars().collect();
        let words = word_spans(&chars);
        if words.len() > 12 {
            let pivot = (words.len() - 10..=words.len() - 5)
                .rev()
                .find(|&i| {
                    let (a, b) = words[i];
                    matches!(
                        number_word_key(&chars[a..b]).as_str(),
                        "and"
                            | "so"
                            | "where"
                            | "when"
                            | "before"
                            | "after"
                            | "because"
                            | "while"
                            | "but"
                            | "which"
                    )
                })
                .unwrap_or(words.len() - 7);
            let cut = words[pivot].0;
            let mut first = pending.clone();
            first.text = chars[..cut]
                .iter()
                .collect::<String>()
                .trim_end()
                .to_owned();
            first.end_ms = first.start_ms
                + (first.end_ms - first.start_ms) * pivot as i64 / words.len() as i64;
            pending.text = chars[cut..].iter().collect();
            pending.start_ms = first.end_ms;
            rows.push(first);
        }
        Some(Self { pending })
    }

    // Only for an open preview. A short new window sometimes invents
    // a lead-in before recognizing the carried phrase. A long matching
    // anchor can reconnect the draft beyond the normal endpoint range.
    pub(super) fn preview(&self, right: &str) -> String {
        let joined = self.join(right);
        let old: Vec<_> = self
            .pending
            .text
            .split_whitespace()
            .map(word_body)
            .collect();
        if old.len() < 4 {
            return joined;
        }
        let incoming: Vec<_> = right.split_whitespace().collect();
        for n in (4..=old.len().min(10)).rev() {
            let anchor = &old[old.len() - n..];
            if let Some(at) = incoming.windows(n).take(13).position(|chunk| {
                chunk
                    .iter()
                    .zip(anchor)
                    .all(|(a, b)| !b.is_empty() && word_body(a).eq_ignore_ascii_case(b))
            }) {
                if at == 0 {
                    return joined;
                }
                let mut prefix = self
                    .pending
                    .text
                    .split_whitespace()
                    .take(old.len() - n)
                    .collect::<Vec<_>>();
                prefix.extend_from_slice(&incoming[at..]);
                return prefix.join(" ");
            }
        }
        joined
    }

    pub(super) fn join(&self, right: &str) -> String {
        let left = &self.pending.text;
        if right.trim().is_empty() {
            return left.clone();
        }
        let a: Vec<_> = left.chars().collect();
        let b: Vec<_> = right.chars().collect();
        let aw = word_spans(&a);
        let bw = word_spans(&b);
        let keys = |text: &[char], spans: &[(usize, usize)]| {
            spans
                .iter()
                .map(|&(s, e)| number_word_key(&text[s..e]))
                .collect::<Vec<_>>()
        };
        let old = keys(&a, &aw);
        let new = keys(&b, &bw);
        let mut best = None;
        // A clipped word or two can be wrong at the end of the old
        // hypothesis. The new window has right context for those words.
        for i in old.len().saturating_sub(10)..old.len() {
            for j in 0..new.len().min(5) {
                let n = old[i..]
                    .iter()
                    .zip(&new[j..])
                    .take_while(|(x, y)| x == y)
                    .count();
                let trailing = old.len() - i - n;
                if n == 0
                    || trailing > 2
                    || (n == 1 && (j != 0 || trailing != 0 || old[i].len() < 3))
                {
                    continue;
                }
                if trailing > 0 && j + n == new.len() {
                    // A short re-decode ending mid-anchor is not evidence
                    // against a longer, already visible suffix.
                    return left.clone();
                }
                if j > 0 && n < 3 {
                    continue;
                }
                let score = (n, std::cmp::Reverse(j), i);
                best = Some(best.map_or(score, |prev| std::cmp::max(prev, score)));
            }
        }
        if let Some((_, std::cmp::Reverse(j), i)) = best {
            let prefix: String = a[..aw[i].0].iter().collect();
            let suffix: String = b[if j == 0 { 0 } else { bw[j].0 }..].iter().collect();
            return format!("{} {}", prefix.trim_end(), suffix)
                .trim()
                .to_owned();
        }
        format!("{} {}", left.trim_end(), right.trim_start())
    }
}

/// A whole long sentence can cause OPUS to return only its final clause.
/// Split before caption IDs are issued so the live view, MT and export agree.
pub(super) fn translation_parts(mut caption: StableCaption) -> impl Iterator<Item = StableCaption> {
    let mut first = None;
    let n = caption.text.split_whitespace().count();
    if n >= 19 {
        let split = caption
            .text
            .split_whitespace()
            .enumerate()
            .filter(|(i, word)| {
                *i >= 6
                    && n - i >= 6
                    && matches!(
                        *word,
                        "and"
                            | "but"
                            | "where"
                            | "which"
                            | "while"
                            | "because"
                            | "although"
                            | "before"
                            | "after"
                            | "when"
                            | "so"
                    )
            })
            .min_by_key(|(i, word)| {
                (
                    matches!(*word, "before" | "after" | "when"),
                    i.abs_diff(n / 2),
                )
            });
        if let Some((i, _)) = split {
            let mut head = caption.clone();
            head.text = caption
                .text
                .split_whitespace()
                .take(i)
                .collect::<Vec<_>>()
                .join(" ");
            head.end_ms = head.start_ms + (head.end_ms - head.start_ms) * i as i64 / n as i64;
            caption.text = caption
                .text
                .split_whitespace()
                .skip(i)
                .collect::<Vec<_>>()
                .join(" ");
            caption.start_ms = head.end_ms;
            first = Some(head);
        }
    }
    first.into_iter().chain(std::iter::once(caption))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn hold(text: &str) -> Continuation {
        let mut rows = vec![StableCaption {
            text: text.into(),
            start_ms: 7000,
            end_ms: 12000,
            no_speech_probability: None,
            avg_log_probability: None,
        }];
        Continuation::hold(&mut rows).unwrap()
    }
    #[test]
    fn extended_anchor_is_preview_only() {
        let c = hold("where we expect to install.");
        let fragment = "As you can see there is a support where we expect to install the line";
        assert_eq!(c.preview(fragment), "where we expect to install the line");
        assert_eq!(
            c.preview("... where we expect to install the line"),
            "where we expect to install the line"
        );
        assert!(c.join(fragment).contains("support"));
        assert!(
            c.preview("this is a different line")
                .ends_with("different line")
        );
    }
    #[test]
    fn blank_retry_uses_only_the_repeated_whole_words() {
        let segment = |text: &str| Segment {
            text: text.into(),
            start_ms: 0.,
            end_ms: 2000.,
            avg_log_probability: None,
            no_speech_probability: None,
        };
        let old = [segment("Our new production schedule")];
        let new = [segment("our new production scheduling changes")];
        assert_eq!(agreement(&old, &new).unwrap().text, "our new production");
        let prev = [segment("We finished the report.")];
        let next = [segment("We finished the report, however")];
        assert_eq!(
            agreement(&prev, &next).unwrap().text,
            "We finished the report,"
        );
        assert_eq!(
            agreement(&prev, &[segment("We finished the report-")])
                .unwrap()
                .text,
            "We finished the"
        );
        let looped = [segment("The project, the project, the proj, the proj, the")];
        assert!(looping_onset(&looped, 8192));
        assert!(!looping_onset(&looped, 32000));
        assert!(!looping_onset(&[segment("Go go go")], 8192));
        assert!(agreement(&[], &new).is_none());
        assert!(agreement(&old, &[segment("Our other project")]).is_none());
    }

    #[test]
    fn translation_split_preserves_words_time_and_repetitions() {
        let text = "where we expect to install the first production line before the end of September and train the local engineers to operate the new equipment";
        let mut row = hold("test").pending;
        row.text = text.to_owned();
        let parts = translation_parts(row).collect::<Vec<_>>();
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[0].end_ms, parts[1].start_ms);
        assert!(parts[1].text.starts_with("and train"));
        assert_eq!(format!("{} {}", parts[0].text, parts[1].text), text);
        assert_eq!(
            translation_parts(hold("yes yes and yes").pending).count(),
            1
        );
        assert_eq!(
            hold("we will discuss this tomorrow").join("discuss this"),
            "we will discuss this tomorrow"
        );
    }

    #[test]
    fn overlapping_final_repairs_a_clipped_word() {
        let c = hold("where we plan to present the financials.");
        assert_eq!(
            c.join("plan to present the final report."),
            "where we plan to present the final report."
        );
        assert_eq!(c.join(""), c.pending.text);
    }
    #[test]
    fn ignores_a_bad_onset_only_with_matching_context() {
        let c = hold("near the airport where we expect to install.");
        assert_eq!(
            c.join("We have a report where we expect to install the equipment."),
            "near the airport where we expect to install the equipment."
        );
        assert_eq!(
            c.join("New speaker here."),
            "near the airport where we expect to install. New speaker here."
        );
    }
    #[test]
    fn repeated_words_inside_either_window_survive_the_join() {
        assert_eq!(
            hold("it was very very good").join("very good and good again"),
            "it was very very good and good again"
        );
        assert_eq!(hold("I").join("I agree"), "I I agree");
        assert_eq!(
            hold("flight three to Paris").join("Flight 3 to Paris leaves soon."),
            "Flight 3 to Paris leaves soon."
        );
    }
}
