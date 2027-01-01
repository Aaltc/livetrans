//! Contract tests ported from the original Flutter
//! `test/services/caption_post_processor_test.dart`.
//!
//! Display normalization must never leak into stored captions or exports.

use livetrans_core::{Caption, CaptionMode, CaptionPostProcessor, export_captions};
use serde_json::json;

#[test]
fn screen_punctuation_is_normalized_only_after_translation() {
    let source = "I can't buy U.S. stocks，at 3.75%—really？";
    let translation = "“我买不了”美国股票,利率3.75%……真的吗?";
    let mut cue = Caption::new(0, 1000, source, "en", translation);
    assert_eq!(
        cue.display_text(CaptionMode::Both),
        "I cannot buy US stocks at 3 point 75 percent really?\n我买不了美国股票，利率百分之3点75真的吗？"
    );
    assert_eq!(cue.to_json(), json!([0, 1000, source, "en", translation]));
    assert_eq!(cue.source, source);
    assert_eq!(cue.translation, translation);
    assert_eq!(
        export_captions(std::slice::from_ref(&cue), CaptionMode::Both, false),
        format!("{source}\n{translation}")
    );
    cue.translation = "不，谢谢！".to_owned();
    assert_eq!(cue.display_text(CaptionMode::Translation), "不，谢谢");
    assert_eq!(
        export_captions(std::slice::from_ref(&cue), CaptionMode::Translation, false),
        "不，谢谢！"
    );
}

#[test]
fn hyphens_and_symbols_do_not_glue_english_words() {
    let cue = Caption::new(
        0,
        2000,
        "No. 302: well-known, don't...stop! (now)",
        "en",
        "",
    );
    assert_eq!(
        cue.display_source(),
        "Number 302 well known do not stop now"
    );
}

#[test]
fn wide_and_narrow_surfaces_keep_the_unchanged_long_cue() {
    let source = "A very long phrase ".repeat(10);
    let translation = "我们准备好了".repeat(15);
    let cue = Caption::new(0, 4000, source.clone(), "en", translation.clone());
    let text = cue.display_text(CaptionMode::Both);
    assert_eq!(text.split('\n').count(), 2);
    assert_eq!(cue.display_source(), source.trim());
    assert_eq!(cue.display_translation(), translation);
    assert_eq!(cue.source, source);
    assert_eq!(cue.translation, translation);
    // Display normalization trims source, but exports always keep the raw text.
    assert_eq!(
        export_captions(std::slice::from_ref(&cue), CaptionMode::Both, false),
        format!("{}\n{}", source, translation)
    );
}

#[test]
fn reading_time_follows_slower_language_with_one_second_floor() {
    assert_eq!(CaptionPostProcessor::reading_ms("Yes", "好"), 1000);
    assert_eq!(
        CaptionPostProcessor::reading_ms(&"A".repeat(60), &"中".repeat(18)),
        3000
    );
    assert_eq!(CaptionPostProcessor::reading_ms("", &"中".repeat(36)), 4000);
}

#[test]
fn contractions_and_possessives_match_the_dart_rules() {
    assert_eq!(
        CaptionPostProcessor::display(
            "He'd gone. She's done. They're ready. We've won. You'll see. I'd like it.",
            false
        ),
        "He had gone She has done They are ready We have won You will see I would like it"
    );
    assert_eq!(
        CaptionPostProcessor::display("Don't stop. He isn't here. It's fine.", false),
        "Do not stop He is not here It is fine"
    );
    assert_eq!(
        CaptionPostProcessor::display("John's book is here.", false),
        "book of John is here"
    );
    assert_eq!(
        CaptionPostProcessor::display("e.g. this, i.e. that", false),
        "for example this that is that"
    );
    assert_eq!(CaptionPostProcessor::display("word's", false), "word s");
}

#[test]
fn numbers_currency_and_punctuation_follow_the_dart_rules() {
    assert_eq!(
        CaptionPostProcessor::display("$3.50 and €2 and £7", false),
        "3 point 50 dollars and 2 euros and 7 pounds"
    );
    assert_eq!(
        CaptionPostProcessor::display("1,234,567 and 12:30 and 10-20", false),
        "1234567 and 12 30 and 10 to 20"
    );
    assert_eq!(
        CaptionPostProcessor::display("1,234,567 and 12:30 and 10-20", true),
        "1234567 and 12时30 and 10至20"
    );
    assert_eq!(
        CaptionPostProcessor::display("-5 & U.S. stocks", false),
        "minus 5 and US stocks"
    );
    assert_eq!(
        CaptionPostProcessor::display("-5 & U.S. stocks", true),
        "负5和 US stocks"
    );
    assert_eq!(
        CaptionPostProcessor::display("Hello 😀 world!!  ", false),
        "Hello world"
    );
    assert_eq!(
        CaptionPostProcessor::display("Hello... world — okay", false),
        "Hello world okay"
    );
    assert_eq!(CaptionPostProcessor::display("", false), "");
    assert_eq!(CaptionPostProcessor::display("", true), "");
    assert_eq!(
        CaptionPostProcessor::display("测试,测试 123 中文", true),
        "测试，测试 123中文"
    );
    assert_eq!(
        CaptionPostProcessor::display("“引用”，感叹！", true),
        "引用，感叹"
    );
    assert_eq!(CaptionPostProcessor::display("No. 7", true), "编号7");
    assert_eq!(CaptionPostProcessor::display("50％", true), "百分之50");
}
