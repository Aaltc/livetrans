//! Contract tests ported from `test/services/subtitle_buffer_test.dart`.
//!
//! The Dart file also has a `semantic completeness` group whose four tests
//! call `SemanticSegmenter.isGrammaticallyComplete` directly. That API belongs
//! to the separate `semantic_segmenter` port and is not part of
//! `subtitle_buffer`'s public API, so those cases are not repeated here. The
//! first 16 tests below are the three ASR-joining tests and all thirteen
//! `SubtitleBuffer` tests, unchanged in intent.

use livetrans_core::{BufferedSubtitle, SubtitleBuffer, merge_subtitle_text};

fn texts(out: &[BufferedSubtitle]) -> Vec<&str> {
    out.iter().map(|item| item.text.as_str()).collect()
}

fn single(out: Vec<BufferedSubtitle>) -> BufferedSubtitle {
    assert_eq!(out.len(), 1, "expected exactly one subtitle");
    out.into_iter().next().expect("length was checked")
}

#[test]
fn joins_overlapping_words_without_duplicating_them() {
    assert_eq!(
        merge_subtitle_text("I think that", "that is right."),
        "I think that is right."
    );
    assert_eq!(
        merge_subtitle_text("We want to go to the park.", "to the park and play."),
        "We want to go to the park and play."
    );
}

#[test]
fn removes_only_boundary_duplicate_punctuation_and_whitespace() {
    assert_eq!(
        merge_subtitle_text("We are done.", ".. Next one."),
        "We are done. Next one."
    );
    assert_eq!(
        merge_subtitle_text("Did you hear that?!", "!! Absolutely!"),
        "Did you hear that?! Absolutely!"
    );
    assert_eq!(
        merge_subtitle_text("  Hello ,  ", " world !!! "),
        "Hello, world!"
    );
}

#[test]
fn does_not_rewrite_genuine_emphasis_inside_a_held_clause() {
    assert_eq!(
        merge_subtitle_text("I said no, no", "no problem at all."),
        "I said no, no problem at all."
    );
}

#[test]
fn merges_fragments_and_emits_one_semantically_complete_sentence() {
    let mut buffer = SubtitleBuffer::new();
    assert!(
        buffer
            .ingest("I think we should", 0, 900, 900, false)
            .is_empty()
    );
    assert_eq!(buffer.text(), "I think we should");

    let out = buffer.ingest(" wait until tomorrow.", 900, 1800, 1800, false);
    assert_eq!(texts(&out), vec!["I think we should wait until tomorrow."]);
    assert_eq!(out[0].reason.as_str(), "grammar");
    assert_eq!(out[0].start_ms, 0);
    assert_eq!(out[0].end_ms, 1800);
    assert!(buffer.is_empty());
}

#[test]
fn does_not_split_inside_a_relative_clause_at_a_pause() {
    let mut buffer = SubtitleBuffer::new();
    assert!(
        buffer
            .ingest("The man who lives next door", 0, 1500, 1500, false)
            .is_empty()
    );
    assert!(
        buffer.tick(3500, false, false, false).is_empty(),
        "a natural pause must not split off a bare subject"
    );
    let out = buffer.ingest(" is a doctor.", 3600, 4400, 4400, false);
    assert_eq!(
        texts(&out),
        vec!["The man who lives next door is a doctor."]
    );
}

#[test]
fn keeps_a_genuine_short_independent_utterance() {
    let mut buffer = SubtitleBuffer::new();
    let out = buffer.ingest("Hello.", 100, 500, 500, false);
    assert_eq!(texts(&out), vec!["Hello."]);
    assert_eq!(out[0].reason.as_str(), "grammar");
}

#[test]
fn commits_a_sentence_ending_in_a_transitive_verb_without_waiting() {
    for sentence in [
        "That is what we need.",
        "I know what you mean.",
        "This is the book I bought.",
    ] {
        let mut buffer = SubtitleBuffer::new();
        let out = buffer.ingest(sentence, 0, 900, 900, false);
        assert_eq!(texts(&out), vec![sentence], "sentence: {sentence}");
        assert_eq!(out[0].reason.as_str(), "grammar", "sentence: {sentence}");
        assert!(buffer.is_empty(), "sentence: {sentence}");
    }
}

#[test]
fn still_retains_a_transitive_verb_whose_object_has_not_arrived() {
    let mut buffer = SubtitleBuffer::new();
    assert!(buffer.ingest("Please show", 0, 600, 600, false).is_empty());
    assert!(buffer.tick(1400, false, false, false).is_empty());
    let out = buffer.ingest(" me the report.", 1500, 2100, 2100, false);
    assert_eq!(texts(&out), vec!["Please show me the report."]);
}

#[test]
fn waits_with_a_dangling_word_then_enforces_a_finite_max_wait() {
    let mut buffer = SubtitleBuffer::new();
    assert!((3300..=5200).contains(&buffer.max_wait_ms()));
    assert!(buffer.ingest("I want to", 0, 800, 800, false).is_empty());
    assert!(buffer.tick(3000, false, false, false).is_empty());
    let wait = buffer.max_wait_ms() + 1;
    let out = buffer.tick(wait, false, false, false);
    assert_eq!(texts(&out), vec!["I want to"]);
    assert_eq!(out[0].reason.as_str(), "idleTimeout");
    assert!(buffer.is_empty());
}

#[test]
fn uses_a_natural_pause_for_grammatical_text_without_punctuation() {
    let mut buffer = SubtitleBuffer::new();
    assert!(
        buffer
            .ingest("We should leave now", 0, 1000, 1000, false)
            .is_empty()
    );
    assert!(buffer.tick(1200, false, false, false).is_empty());
    let out = buffer.tick(2200, false, false, false);
    assert_eq!(texts(&out), vec!["We should leave now"]);
    assert_eq!(out[0].reason.as_str(), "pause");
}

#[test]
fn translates_the_complete_prefix_early_and_keeps_the_tail_through_a_pause() {
    let mut buffer = SubtitleBuffer::new();
    let utterance = "We should leave now, but first let's check the door";
    let first = single(buffer.ingest(utterance, 0, 2000, 2000, false));
    assert_eq!(first.text, "We should leave now,");
    let tail = single(buffer.tick(2800, false, false, false));
    assert_eq!(format!("{} {}", first.text, tail.text), utterance);
    assert_eq!(first.end_ms, tail.start_ms);
    assert!(buffer.is_empty());
}

#[test]
fn a_vad_endpoint_drains_every_remaining_word_without_bleeding() {
    let utterance = "We should leave now, but first let's check the door";
    let mut buffer = SubtitleBuffer::new();
    let endpoint_out = buffer.ingest(utterance, 0, 2000, 2400, true);
    assert_eq!(texts(&endpoint_out), vec![utterance]);
    assert_eq!(endpoint_out[0].reason.as_str(), "endpoint");
    assert!(buffer.is_empty());

    let mut mixed = SubtitleBuffer::new();
    let mixed_out = mixed.ingest("Good morning. Please show", 0, 1500, 1500, true);
    assert_eq!(texts(&mixed_out), vec!["Good morning."]);
    assert_eq!(mixed.text(), "Please show");
    let flushed = mixed.flush(1600);
    assert_eq!(single(flushed).text, "Please show");
    assert!(mixed_out.iter().all(|item| item.reason == "endpoint"));
    assert!(mixed.is_empty());
}

#[test]
fn endpoint_releases_a_welcome_sentence_without_terminal_punctuation() {
    let mut buffer = SubtitleBuffer::new();
    let out = buffer.ingest(
        "Welcome to the quarterly planning meeting",
        0,
        2_000,
        2_000,
        true,
    );
    assert_eq!(
        texts(&out),
        vec!["Welcome to the quarterly planning meeting"]
    );
    assert_eq!(out[0].reason.as_str(), "endpoint");
    assert!(buffer.is_empty());
}

#[test]
fn releases_an_unprovable_tail_at_vad_endpoint_instead_of_bleeding() {
    let mut buffer = SubtitleBuffer::new();
    assert!(buffer.ingest("I want to", 0, 800, 800, false).is_empty());
    let endpoint_out = buffer.ingest("", 800, 800, 1600, true);
    assert!(endpoint_out.is_empty());
    assert_eq!(buffer.text(), "I want to");

    let next = buffer.ingest("This is a later sentence.", 5000, 6000, 6000, false);
    assert_eq!(texts(&next), vec!["I want to", "This is a later sentence."]);
}

#[test]
fn word_budget_does_not_finalize_a_fragment_before_its_object_arrives() {
    let mut buffer = SubtitleBuffer::with_limits(4200, 8);
    assert!(
        buffer
            .ingest("I just suggest you try to read", 0, 1000, 1000, false)
            .is_empty()
    );
    let rows = buffer.ingest("some books in English.", 1000, 2000, 2000, true);
    assert_eq!(
        texts(&rows).join(" "),
        "I just suggest you try to read some books in English."
    );
}

#[test]
fn explicit_flush_releases_held_text_and_resets_timestamps() {
    let mut buffer = SubtitleBuffer::new();
    assert!(
        buffer
            .ingest("not finished yet because", 100, 500, 500, false)
            .is_empty()
    );
    let out = buffer.flush(700);
    assert_eq!(texts(&out), vec!["not finished yet because"]);
    assert_eq!(out[0].reason.as_str(), "flush");
    assert!(buffer.is_empty());
    assert_eq!(buffer.buffered_for_ms(), 0);
}

#[test]
fn empty_and_punctuation_only_arrivals_never_create_subtitles() {
    let mut buffer = SubtitleBuffer::new();
    assert!(buffer.ingest("   ", 0, 100, 100, true).is_empty());
    assert!(buffer.ingest("...", 100, 200, 200, true).is_empty());
    assert!(buffer.is_empty());
}

#[test]
fn hard_budget_split_does_not_assign_the_next_turns_time_to_the_prefix() {
    let mut buffer = SubtitleBuffer::new();
    let mut parts = buffer.ingest(
        "My name's Adam Diggard, we're here because of real reaction. We have.",
        6742,
        11362,
        11362,
        true,
    );
    parts.extend(buffer.flush(11362));
    assert_eq!(parts.len(), 2);
    assert_eq!(parts[0].start_ms, 6742);
    assert_eq!(parts[0].end_ms, parts[1].start_ms);
    assert!(parts[0].end_ms < 11362);
    assert_eq!(parts[1].end_ms, 11362);
}
