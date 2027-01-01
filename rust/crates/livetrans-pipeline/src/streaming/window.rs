//! Keep immutable segments on the original utterance clock while Whisper
//! re-decodes only the mutable suffix (Worker._consider_stable_prefix).
use crate::{PipelineError, validate_segment_timing};
use livetrans_engine::Segment;

#[derive(Debug, Default)]
pub(super) struct Window {
    candidate: Option<(String, String, String)>,
    committed: Vec<Segment>,
    offset_ms: f64,
}

/// whisper.cpp can return timestamps up to the padded 30 s encoder input.
/// Neither drafts nor endpoint captions may extend past the actual window.
pub(super) fn bound_whisper_timestamps(
    segments: &mut [Segment],
    samples: usize,
) -> Result<(), PipelineError> {
    let end = samples as f64 / 16.0;
    for (index, segment) in segments.iter_mut().enumerate() {
        if segment.text.trim().is_empty() {
            continue;
        }
        validate_segment_timing(index, segment)?;
        segment.start_ms = segment.start_ms.min(end);
        segment.end_ms = segment.end_ms.min(end);
    }
    Ok(())
}

fn terminal(text: &str) -> bool {
    text.trim_end()
        .trim_end_matches(['"', '\'', '”', '’', ')', ']', '}'])
        .ends_with(['.', '!', '?', '…'])
}

fn substantial(text: &str) -> bool {
    text.split_whitespace().nth(1).is_some()
}

impl Window {
    pub(super) fn offset_ms(&self) -> f64 {
        self.offset_ms
    }

    fn commit_count(&mut self, segments: &[Segment], cutoff: f64) -> usize {
        let candidate = segments
            .first()
            .filter(|s| {
                segments.len() >= 2
                    && s.end_ms > s.start_ms
                    && s.end_ms / 1000.0 <= cutoff
                    && (terminal(&s.text) || substantial(&s.text))
            })
            .map(|s| {
                // Decimal formatting rounds the actual binary float to nearest,
                // ties to even, like round(seconds, 2) in the Python worker.
                (
                    format!("{:.2}", s.start_ms / 1000.0),
                    format!("{:.2}", s.end_ms / 1000.0),
                    s.text.clone(),
                )
            });
        if candidate.is_none() || candidate != self.candidate {
            self.candidate = candidate;
            return 0;
        }
        self.candidate = None;
        let leading = &segments[..segments.len() - 1];
        leading
            .iter()
            .take_while(|s| s.end_ms / 1000.0 <= cutoff && terminal(&s.text))
            .count()
            .max(1)
    }

    pub(super) fn observe(
        &mut self,
        audio: &mut Vec<f32>,
        segments: &mut Vec<Segment>,
        lookahead: f64,
    ) -> Result<usize, PipelineError> {
        // An empty second segment cannot confirm the first one. Validate
        // *all* timestamps before mutating either the candidate or the PCM.
        for (i, segment) in segments.iter_mut().enumerate() {
            segment.text = segment
                .text
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ");
            if !segment.text.is_empty() {
                validate_segment_timing(i, segment)?;
            }
        }
        segments.retain(|s| !s.text.is_empty());
        segments.sort_by(|a, b| a.start_ms.total_cmp(&b.start_ms));
        let cutoff = audio.len() as f64 / 16_000.0 - lookahead;
        let count = self.commit_count(segments, cutoff);
        let trim_ms = if count == 0 {
            0.0
        } else {
            segments[count - 1].end_ms
        };
        self.restore_clock(segments);
        if count > 0 {
            let trim = ((trim_ms / 1000.0 * 16_000.0) as usize).min(audio.len());
            audio.drain(..trim);
            self.offset_ms += trim_ms;
            self.committed
                .extend_from_slice(&segments[self.committed.len()..][..count]);
        }
        // Internal caption indices count Unicode scalar values, not UTF-16.
        Ok(self
            .committed
            .iter()
            .flat_map(|s| s.text.split_whitespace())
            .map(|word| word.chars().count() + 1)
            .sum::<usize>()
            .saturating_sub(1))
    }

    pub(super) fn restore_clock(&self, segments: &mut Vec<Segment>) {
        if self.committed.is_empty() {
            return;
        }
        for segment in segments.iter_mut() {
            segment.start_ms += self.offset_ms;
            segment.end_ms += self.offset_ms;
        }
        segments.splice(..0, self.committed.iter().cloned());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn segment(text: &str, start_ms: f64, end_ms: f64) -> Segment {
        Segment {
            text: text.into(),
            start_ms,
            end_ms,
            no_speech_probability: Some(0.1),
            avg_log_probability: Some(-0.2),
        }
    }

    #[test]
    fn padded_whisper_times_do_not_extend_past_real_audio_or_hide_invalid_ranges() {
        let mut segments = [
            segment("First.", 40., 600.),
            segment("Next.", 610., 30_000.),
            segment("Later.", 2000., 30_000.),
        ];
        bound_whisper_timestamps(&mut segments, 24_000).unwrap();
        assert_eq!(segments[0].end_ms, 600.);
        assert_eq!((segments[1].start_ms, segments[1].end_ms), (610., 1500.));
        assert_eq!((segments[2].start_ms, segments[2].end_ms), (1500., 1500.));
        let mut bad = [segment("Oops", 4000., 3000.)];
        assert!(bound_whisper_timestamps(&mut bad, 24_000).is_err());
    }

    #[test]
    fn empty_or_malformed_segments_do_not_spend_the_audio() {
        let mut window = Window::default();
        let mut audio = vec![0.; 16_000];
        let first = segment("Hello.", 0., 400.);
        for _ in 0..2 {
            let mut draft = vec![first.clone(), segment("   ", 500., 700.)];
            assert_eq!(window.observe(&mut audio, &mut draft, 0.45).unwrap(), 0);
        }
        let mut draft = vec![first.clone(), segment("more", 500., 700.)];
        assert_eq!(window.observe(&mut audio, &mut draft, 0.45).unwrap(), 0);
        draft[1].end_ms = 300.;
        assert!(matches!(
            window.observe(&mut audio, &mut draft, 0.45),
            Err(PipelineError::InvalidSegmentTiming { index: 1, .. })
        ));
        assert_eq!(audio.len(), 16_000);
        assert_eq!(window.offset_ms(), 0.);
    }

    #[test]
    fn lookahead_and_two_matching_timed_candidates_are_required() {
        let mut window = Window::default();
        let mut audio = vec![1.; 16_000];
        let draft = |end| vec![segment("Hi!”", 0., end), segment("next", end, 900.)];
        for end in [580., 580., 500., 530.] {
            assert_eq!(
                window.observe(&mut audio, &mut draft(end), 0.45).unwrap(),
                0
            );
        }
        assert_eq!(
            window.observe(&mut audio, &mut draft(531.), 0.45).unwrap(),
            4
        );
        assert_eq!(audio.len(), 16_000 - 8496);
        let mut tail = vec![segment("final", 10., 200.)];
        window.restore_clock(&mut tail);
        assert_eq!(tail[0].text, "Hi!”");
        assert_eq!(tail[0].avg_log_probability, Some(-0.2));
        assert_eq!((tail[1].start_ms, tail[1].end_ms), (541., 731.));
    }

    #[test]
    fn nonterminal_requires_two_words_and_never_takes_the_next_sentence() {
        let mut window = Window::default();
        let mut audio = vec![1.; 48_000];
        let draft = |text| {
            vec![
                segment(text, 0., 500.),
                segment("Two.", 500., 1000.),
                segment("tail", 1000., 1200.),
            ]
        };
        for text in ["One", "One", "🌍 here", "🌍 there"] {
            assert_eq!(
                window.observe(&mut audio, &mut draft(text), 0.35).unwrap(),
                0
            );
        }
        assert_eq!(
            window
                .observe(&mut audio, &mut draft("🌍 there"), 0.35)
                .unwrap(),
            7
        );
        assert_eq!(audio.len(), 40_000);
        for expected in [7, 17] {
            assert_eq!(
                window
                    .observe(&mut audio, &mut draft("One."), 0.35)
                    .unwrap(),
                expected
            );
        }
        assert_eq!(audio.len(), 24_000);
        let mut final_segments = vec![];
        window.restore_clock(&mut final_segments);
        assert_eq!(final_segments.len(), 3);
        assert_eq!(final_segments[2].end_ms, 1500.);
    }
}
