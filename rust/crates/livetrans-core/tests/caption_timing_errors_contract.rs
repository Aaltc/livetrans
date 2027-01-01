use std::time::Duration;

use livetrans_core::{
    AppException, CaptionTiming, EngineException, FailureDescription, caption_boundary_after,
    caption_boundary_ranges, describe_failure, describe_unexpected_failure,
};

fn boundaries(text: &str) -> Vec<&str> {
    caption_boundary_ranges(text)
        .into_iter()
        .map(|range| &text[range])
        .collect()
}

#[test]
fn caption_timing_constants_match_dart() {
    assert_eq!(CaptionTiming::REFRESH, Duration::from_millis(200));
    assert_eq!(CaptionTiming::STABLE, Duration::from_millis(400));
    assert_eq!(CaptionTiming::SILENCE_MS, 600);
    assert_eq!(CaptionTiming::MINIMUM_DWELL, Duration::from_millis(1500));
    assert_eq!(CaptionTiming::IDLE, Duration::from_secs(5));
}

#[test]
fn caption_boundaries_match_question_and_exclamation_runs_and_closers() {
    assert_eq!(
        boundaries("Hello world. Next sentence! 第三句。最后？"),
        vec![".", "!", "。", "？"]
    );
    assert_eq!(boundaries("He said \"Hi!\" Then."), vec!["!\"", "."]);
    assert_eq!(boundaries("（真的吗？）"), vec!["？）"]);
    assert_eq!(boundaries("Wait…really?"), vec!["…", "?"]);
    assert_eq!(boundaries("…!!"), vec!["…!!"]);
    // Dart's dot alternative requires whitespace or end right after the dot,
    // so a dot before a closing quote is not a caption boundary.
    assert!(boundaries("Done.”").is_empty());
}

#[test]
fn dots_only_end_a_sentence_at_whitespace_or_end_of_input() {
    assert_eq!(boundaries("Pi is 3.14."), vec!["."]);
    assert_eq!(boundaries("a.b"), Vec::<&str>::new());
    assert_eq!(boundaries("a. b"), vec!["."]);
    assert_eq!(boundaries("Wait... yes"), vec!["."]);
    assert_eq!(boundaries("U.S.A"), Vec::<&str>::new());
    assert_eq!(boundaries("end."), vec!["."]);
    assert_eq!(boundaries("a.\tnext"), vec!["."]);
    assert_eq!(boundaries("a.\nnext"), vec!["."]);
    assert!(boundaries("").is_empty());
}

#[test]
fn caption_boundary_ranges_are_byte_offsets_and_after_uses_the_suffix() {
    let text = "你好。好";
    let ranges = caption_boundary_ranges(text);
    assert_eq!(ranges.len(), 1);
    assert_eq!(&text[ranges[0].clone()], "。");
    assert_eq!(ranges[0], 6..9);

    let text = "abc. def!";
    assert_eq!(caption_boundary_after(text, 0), Some(3..4));
    assert_eq!(caption_boundary_after(text, 4), Some(8..9));
    assert_eq!(caption_boundary_after(text, 9), None);
    assert_eq!(caption_boundary_after("abc", 0), None);
}

#[test]
fn app_exception_full_message_trims_detail_and_formats_display() {
    let simple = AppException::new("麦克风不可用");
    assert_eq!(simple.message, "麦克风不可用");
    assert_eq!(simple.detail, None);
    assert_eq!(simple.full_message(), "麦克风不可用");
    assert_eq!(simple.to_string(), "麦克风不可用");

    let detailed = AppException::with_detail("启动失败", "  code 5: access denied  ");
    assert_eq!(
        detailed.detail.as_deref(),
        Some("  code 5: access denied  ")
    );
    assert_eq!(detailed.full_message(), "启动失败：code 5: access denied");
    assert_eq!(detailed.to_string(), "启动失败：code 5: access denied");

    let blank = AppException {
        message: "启动失败".to_owned(),
        detail: Some("   ".to_owned()),
    };
    assert_eq!(blank.full_message(), "启动失败");

    let empty = AppException {
        message: "启动失败".to_owned(),
        detail: Some(String::new()),
    };
    assert_eq!(empty.full_message(), "启动失败");
}

#[test]
fn engine_exception_keeps_the_app_exception_presentation() {
    let error = EngineException::with_detail("模型加载失败", " model.bin ");
    assert_eq!(error.full_message(), "模型加载失败：model.bin");
    assert_eq!(error.to_string(), "模型加载失败：model.bin");
    assert_eq!(error.0.message, "模型加载失败");
}

#[test]
fn describe_failure_returns_message_and_trimmed_detail() {
    let error = AppException::with_detail("识别失败", " worker exited ");
    let described = describe_failure(&error);
    assert_eq!(
        described,
        FailureDescription {
            message: "识别失败".to_owned(),
            detail: "worker exited".to_owned(),
        }
    );

    let no_detail = describe_failure(&AppException::new("没有细节"));
    assert_eq!(no_detail.message, "没有细节");
    assert_eq!(no_detail.detail, "");

    let unexpected = describe_unexpected_failure(&"boom");
    assert_eq!(unexpected.message, "发生未预期的错误");
    assert_eq!(unexpected.detail, "boom");
}
