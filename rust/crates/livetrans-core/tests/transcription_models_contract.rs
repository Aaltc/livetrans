use std::time::Duration;

use livetrans_core::{CaptionColor, EngineInfo, TranscriptionResult, TranscriptionSegment};

#[test]
fn transcription_result_defaults_match_the_dart_const_constructor() {
    let result = TranscriptionResult::default();
    assert_eq!(result.text, "");
    assert_eq!(result.language_code, "");
    assert_eq!(result.segment_count, 0);
    assert!(result.segments.is_empty());
    assert_eq!(result.audio_duration, Duration::ZERO);
    assert_eq!(result.elapsed, Duration::ZERO);
    assert!(!result.cancelled);
    assert_eq!(result.avg_log_prob, None);
    assert_eq!(result.no_speech_prob, None);
    assert!(result.is_empty());
    assert_eq!(result.language_label(), "英语");

    assert_eq!(TranscriptionResult::new("hello"), result_new("hello"));
    assert!(TranscriptionResult::new("  \n ").is_empty());
}

fn result_new(text: &str) -> TranscriptionResult {
    TranscriptionResult {
        text: text.to_owned(),
        ..TranscriptionResult::default()
    }
}

#[test]
fn transcription_result_keeps_unknown_quality_scores_as_none() {
    let mut result = TranscriptionResult::new("hello");
    assert_eq!(result.avg_log_prob, None);
    assert_eq!(result.no_speech_prob, None);
    result.avg_log_prob = Some(-0.25);
    result.no_speech_prob = Some(0.0);
    assert_eq!(result.avg_log_prob, Some(-0.25));
    assert_eq!(result.no_speech_prob, Some(0.0));
}

#[test]
fn transcription_result_language_label_is_always_english() {
    let mut result = TranscriptionResult::new("bonjour");
    result.language_code = "fr".to_owned();
    assert_eq!(result.language_label(), "英语");
    result.language_code.clear();
    assert_eq!(result.language_label(), "英语");
}

#[test]
fn transcription_result_display_matches_dart_including_utf16_length_and_durations() {
    let result = TranscriptionResult {
        text: "hello 世界".to_owned(),
        language_code: "en".to_owned(),
        segment_count: 2,
        segments: vec![
            TranscriptionSegment::new(0, 300, "hello"),
            TranscriptionSegment::new(300, 1200, "world"),
        ],
        audio_duration: Duration::from_millis(1500),
        elapsed: Duration::from_millis(2250) + Duration::from_micros(45),
        cancelled: false,
        avg_log_prob: Some(-0.5),
        no_speech_prob: Some(0.01),
    };
    assert_eq!(
        result.to_string(),
        "TranscriptionResult(text: 8 chars, language: en, segments: 2, audio: 0:00:01.500000, elapsed: 0:00:02.250045, cancelled: false)"
    );

    let mut other = TranscriptionResult::new("😀");
    other.audio_duration = Duration::from_secs(3600 + 60 + 5);
    other.cancelled = true;
    assert_eq!(
        other.to_string(),
        "TranscriptionResult(text: 2 chars, language: , segments: 0, audio: 1:01:05.000000, elapsed: 0:00:00.000000, cancelled: true)"
    );
}

#[test]
fn transcription_segment_carries_relative_millisecond_bounds_and_text() {
    let segment = TranscriptionSegment::new(125, 875, " Hello. ");
    assert_eq!(segment.start_ms, 125);
    assert_eq!(segment.end_ms, 875);
    assert_eq!(segment.text, " Hello. ");
    assert_eq!(
        segment,
        TranscriptionSegment {
            start_ms: 125,
            end_ms: 875,
            text: " Hello. ".to_owned()
        }
    );
}

#[test]
fn engine_info_display_matches_dart() {
    let info = EngineInfo::new(
        "whisper.cpp v1.8.3",
        "faster-whisper-base GPU",
        r"C:\app\workers\transcribe.py",
    );
    assert_eq!(info.version, "whisper.cpp v1.8.3");
    assert_eq!(info.runtime, "faster-whisper-base GPU");
    assert_eq!(info.script_path, r"C:\app\workers\transcribe.py");
    assert_eq!(
        info.to_string(),
        r"EngineInfo(version: whisper.cpp v1.8.3, runtime: faster-whisper-base GPU, script: C:\app\workers\transcribe.py)"
    );
}

#[test]
fn caption_palette_labels_follow_the_dart_map_and_unknown_values_have_no_label() {
    assert_eq!(
        CaptionColor::ALLOWED.map(CaptionColor::label),
        [
            Some("白色"),
            Some("黑色"),
            Some("红色"),
            Some("橙色"),
            Some("黄色"),
            Some("绿色"),
            Some("蓝色"),
            Some("紫色"),
        ]
    );
    assert_eq!(CaptionColor(0xff123456).label(), None);
    assert_eq!(
        CaptionColor::from_preset(Some(0xff123456)),
        CaptionColor::BLACK
    );
    assert_eq!(CaptionColor::from_preset(None), CaptionColor::BLACK);
    assert_eq!(
        CaptionColor::from_preset(Some(0xff009b77)),
        CaptionColor::GREEN
    );
}
