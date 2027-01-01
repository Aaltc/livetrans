//! Contract tests ported from the original Flutter
//! `test/semantic_segmenter_test.dart`.
//!
//! The Dart tests asserted UTF-16 code-unit offsets. The Rust port returns
//! UTF-8 byte offsets into the input `&str`: ASCII expectations are unchanged
//! and the Japanese sentence expectation uses the byte lengths of the same
//! prefixes. The extra tests below cover public API surface that the Dart
//! suite exercised only indirectly (discourse introducers, paragraph cleanup
//! and byte-offset round trips).

use livetrans_core::{SemanticSegmenter, SemanticUnit};

const COMPLEX: &str = "When I arrived at the station, I realized that I had left my ticket at home, so I had to call my brother.";
const JAPANESE: &str = "今日は晴れです。明日は雨です。";

fn texts(units: &[SemanticUnit]) -> Vec<&str> {
    units.iter().map(|unit| unit.text.as_str()).collect()
}

#[test]
fn terminal_punctuation_and_abbreviations() {
    assert_eq!(
        SemanticSegmenter::sentence_ends("Hold. Next", "en"),
        vec![5]
    );
    assert_eq!(SemanticSegmenter::sentence_ends("First.", "en"), vec![6]);
    assert_eq!(SemanticSegmenter::sentence_ends("Done 0.", "en"), vec![7]);
    assert_eq!(SemanticSegmenter::sentence_ends("old.", "en"), vec![4]);
    assert_eq!(
        SemanticSegmenter::sentence_ends("Dr. Smith arrived. He sat.", "en"),
        vec![
            "Dr. Smith arrived.".len(),
            "Dr. Smith arrived. He sat.".len(),
        ]
    );
    assert_eq!(
        SemanticSegmenter::sentence_ends("Wait... what?", "en"),
        vec![7, 13]
    );
    // Dart: [8, 15] UTF-16 code units. UTF-8 bytes: 24 and 45.
    let japanese_ends = SemanticSegmenter::sentence_ends(JAPANESE, "ja");
    assert_eq!(japanese_ends, vec![24, 45]);
    assert_eq!(&JAPANESE[..japanese_ends[0]], "今日は晴れです。");
    assert_eq!(&JAPANESE[..japanese_ends[1]], JAPANESE);
}

#[test]
fn subordinate_clause_and_coordinated_clause_are_natural_breaks() {
    let breaks = SemanticSegmenter::clause_breaks(COMPLEX, "en");
    assert!(breaks.contains(&"When I arrived at the station,".len()));
    assert!(breaks.contains(&COMPLEX.find(" so I had").unwrap()));
    let preview = SemanticSegmenter::preview_end(COMPLEX, "en");
    assert!(preview.is_some());
    let preview = preview.unwrap();
    assert!(preview < COMPLEX.len());
    let head = COMPLEX[..preview].trim_end();
    assert!(head.ends_with("at home,"));
}

#[test]
fn relative_clauses_lists_and_verb_object_pairs_are_never_split() {
    assert_eq!(
        SemanticSegmenter::clause_breaks(
            "The book that I bought, which was expensive, is interesting.",
            "en",
        ),
        Vec::<usize>::new()
    );
    assert_eq!(
        SemanticSegmenter::clause_breaks("I like apples, bananas, and oranges.", "en"),
        Vec::<usize>::new()
    );
    assert_eq!(
        SemanticSegmenter::clause_breaks(
            "Please send the report to the manager who is responsible for the project.",
            "en",
        ),
        Vec::<usize>::new()
    );
    assert_eq!(
        SemanticSegmenter::clause_breaks(
            "We need to finish, because the deadline is tomorrow.",
            "en",
        ),
        Vec::<usize>::new()
    );
}

#[test]
fn coordinated_clauses_with_their_own_subject_are_breakable() {
    let sentence = "Our team worked late, and we still missed the deadline.";
    let breaks = SemanticSegmenter::clause_breaks(sentence, "en");
    let heads: Vec<&str> = breaks
        .iter()
        .map(|&end| sentence[..end].trim_end())
        .collect();
    assert!(heads.contains(&"Our team worked late,"));
}

#[test]
fn short_sentences_wait_and_long_sentences_cut_at_a_complete_clause() {
    assert_eq!(
        SemanticSegmenter::preview_end("We meet at nine.", "en"),
        None
    );
    assert_eq!(SemanticSegmenter::preview_end("Hold. Next", "en"), Some(5));
    assert_eq!(
        texts(&SemanticSegmenter::units("Hold. Next", "en")),
        vec!["Hold.", "Next"]
    );

    let long = "Although the weather was terrible and the roads were icy, the volunteers kept working through the night to make sure that every family had water and electricity.";
    let pieces = SemanticSegmenter::units(long, "en");
    assert!(pieces.len() > 1);
    let joined = texts(&pieces).join(" ");
    assert!(joined.contains("the volunteers kept working"));
    for piece in &pieces {
        assert!(!piece.text.is_empty());
        assert!(!piece.text.to_lowercase().ends_with(" the"));
    }
}

#[test]
fn japanese_particles_and_chinese_dangling_words_block_a_break() {
    assert_eq!(
        SemanticSegmenter::clause_breaks("美しい花は、とても香りが良いです。", "ja"),
        Vec::<usize>::new()
    );
    let ja = SemanticSegmenter::clause_breaks("駅に着いたとき、私は友達に会いました。", "ja");
    assert!(!ja.is_empty());
    assert_eq!(
        SemanticSegmenter::clause_breaks("我喜欢苹果，香蕉和橘子。", "zh"),
        Vec::<usize>::new()
    );
    let zh = SemanticSegmenter::clause_breaks("因为下雨了，所以我们没有去公园。", "zh");
    assert!(!zh.is_empty());
    assert_eq!(
        SemanticSegmenter::clause_breaks("我和朋友，一起去了公园。", "zh"),
        Vec::<usize>::new()
    );
}

#[test]
fn discourse_introducers_are_whole_phrases() {
    assert!(SemanticSegmenter::is_discourse_intro("However,"));
    assert!(SemanticSegmenter::is_discourse_intro("  For example  "));
    assert!(SemanticSegmenter::is_discourse_intro("On the other hand,"));
    assert!(SemanticSegmenter::is_discourse_intro("for number 3"));
    assert!(SemanticSegmenter::is_discourse_intro("for number one"));
    assert!(!SemanticSegmenter::is_discourse_intro(
        "however, I disagree"
    ));
    // Dart's introducer accepts `for number \d+` (any digits), while bare
    // "so" is a discourse word but not an introducer.
    assert!(SemanticSegmenter::is_discourse_intro("for number 6"));
    assert!(!SemanticSegmenter::is_discourse_intro("so"));
}

#[test]
fn paragraph_text_removes_thousands_separators_and_normalizes_commas() {
    assert_eq!(
        SemanticSegmenter::paragraph_text("We paid 1,234 dollars, then left."),
        "We paid 1234 dollars then left."
    );
    assert_eq!(
        SemanticSegmenter::paragraph_text("  1,234,567  "),
        "1234567"
    );
    assert_eq!(SemanticSegmenter::paragraph_text("a, b,  c"), "a b c");
}

#[test]
fn paragraph_breaks_returns_sentence_candidate_before_the_end() {
    let text = "Hello world. This is a test.";
    assert_eq!(SemanticSegmenter::paragraph_breaks(text), vec![12]);
}

#[test]
fn grammar_only_completeness_does_not_trust_terminal_punctuation() {
    assert!(SemanticSegmenter::is_complete("I want to.", "en"));
    assert!(!SemanticSegmenter::is_grammatically_complete(
        "I want to.",
        "en"
    ));
    assert!(SemanticSegmenter::is_grammatically_complete("Hello.", "en"));
    assert!(SemanticSegmenter::is_complete("Hello", "en"));
    assert!(SemanticSegmenter::is_grammatically_complete("Hello", "en"));
    assert!(!SemanticSegmenter::is_complete("   ", "en"));
    assert_eq!(
        SemanticSegmenter::sentence_ends("No. 5 is ready.", "en"),
        vec![15]
    );
}

#[test]
fn lone_transitive_verb_is_incomplete_instead_of_panicking() {
    // Dart raises StateError here (`withoutLast.last` on an empty list); the
    // Rust port documents this single divergence and returns false.
    assert!(!SemanticSegmenter::is_grammatically_complete("make", "en"));
    assert!(!SemanticSegmenter::is_complete("make", "en"));
}

#[test]
fn welcome_to_phrase_is_a_complete_imperative_without_terminal_punctuation() {
    // ASR often drops the final period at a natural endpoint.  "Welcome" is
    // an imperative verb (not a finite-verb form), so it needs an explicit
    // entry in the closed verb list; otherwise this complete sentence is held
    // and merged with the following utterance by the carry logic.
    assert!(SemanticSegmenter::is_grammatically_complete(
        "Welcome to the quarterly planning meeting",
        "en",
    ));
}

#[test]
fn units_use_byte_offsets_that_slice_the_original() {
    let units = SemanticSegmenter::units(JAPANESE, "");
    assert_eq!(texts(&units), vec!["今日は晴れです。", "明日は雨です。"]);
    assert_eq!(units.len(), 2);
    assert_eq!((units[0].start, units[0].end), (0, 24));
    assert_eq!((units[1].start, units[1].end), (24, 45));
    for unit in &units {
        assert_eq!(&JAPANESE[unit.start..unit.end], unit.text.as_str());
        assert_eq!(unit.end - unit.start, unit.text.len());
    }

    let ascii = SemanticSegmenter::units("Hold. Next", "en");
    assert_eq!(ascii.len(), 2);
    assert_eq!(&ascii[0], &SemanticUnit::new("Hold.".to_owned(), 0, 5));
    assert_eq!(&ascii[1], &SemanticUnit::new("Next".to_owned(), 6, 10));
}
