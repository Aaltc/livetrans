//! Contract tests ported from Dart `test/models/realtime_models_test.dart`.

use livetrans_core::{
    RealtimeConfig, RealtimeResult, RealtimeState, RealtimeStats, TranslationStatus,
};

fn sample_result() -> RealtimeResult {
    RealtimeResult {
        id: "rt-1".into(),
        text: "hello world".into(),
        start_ms: 0,
        end_ms: 5000,
        language_code: "en".into(),
        is_final: true,
        segment_count: 1,
        audio_ms: 5000,
        elapsed_ms: 320,
        ..RealtimeResult::default()
    }
}

#[test]
fn realtime_state_exposes_the_controller_lifecycle_states() {
    assert_eq!(
        RealtimeState::ALL,
        [
            RealtimeState::Idle,
            RealtimeState::LoadingModel,
            RealtimeState::Ready,
            RealtimeState::Listening,
            RealtimeState::Processing,
            RealtimeState::Paused,
            RealtimeState::Stopping,
            RealtimeState::Error,
        ]
    );
    assert_eq!(RealtimeState::default(), RealtimeState::Idle);
}

#[test]
fn translation_status_keeps_every_dart_state() {
    assert_eq!(TranslationStatus::default(), TranslationStatus::Idle);
    let all = [
        TranslationStatus::Idle,
        TranslationStatus::Pending,
        TranslationStatus::Translated,
        TranslationStatus::Failed,
        TranslationStatus::Skipped,
    ];
    for (index, status) in all.iter().enumerate() {
        for (other_index, other) in all.iter().enumerate() {
            assert_eq!(index == other_index, status == other);
        }
    }
}

#[test]
fn config_defaults_match_the_design_contract() {
    let config = RealtimeConfig::DEFAULTS;
    assert_eq!(config, RealtimeConfig::default());
    assert_eq!(config.window_seconds, 5.0);
    assert_eq!(config.update_interval_seconds, 2.0);
    assert_eq!(config.overlap_seconds, 1.0);
    assert_eq!(config.max_segment_seconds, 15.0);
    assert!(config.vad_enabled);
    assert_eq!(config.vad_threshold, 0.5);
    assert_eq!(config.vad_min_speech_ms, 250);
    assert_eq!(config.vad_min_silence_ms, 500);
    assert_eq!(config.vad_speech_pad_ms, 200);
    assert!(config.validate().is_empty());
}

#[test]
fn effective_window_takes_the_smaller_of_window_and_max_segment() {
    assert_eq!(RealtimeConfig::default().effective_window_seconds(), 5.0);
    assert_eq!(
        RealtimeConfig {
            window_seconds: 15.0,
            max_segment_seconds: 6.0,
            ..RealtimeConfig::default()
        }
        .effective_window_seconds(),
        6.0
    );
    assert_eq!(
        RealtimeConfig {
            window_seconds: 3.0,
            max_segment_seconds: 15.0,
            ..RealtimeConfig::default()
        }
        .effective_window_seconds(),
        3.0
    );
    assert_eq!(
        RealtimeConfig {
            window_seconds: 4.0,
            max_segment_seconds: 4.0,
            ..RealtimeConfig::default()
        }
        .effective_window_seconds(),
        4.0
    );
}

#[test]
fn validate_accepts_boundary_values() {
    let lower = RealtimeConfig {
        window_seconds: 2.0,
        update_interval_seconds: 0.5,
        overlap_seconds: 0.0,
        max_segment_seconds: 15.0,
        vad_threshold: 0.1,
        vad_min_speech_ms: 50,
        vad_min_silence_ms: 100,
        vad_speech_pad_ms: 0,
        ..RealtimeConfig::default()
    };
    assert!(lower.validate().is_empty(), "{:?}", lower.validate());

    let upper = RealtimeConfig {
        window_seconds: 15.0,
        update_interval_seconds: 5.0,
        overlap_seconds: 5.0,
        max_segment_seconds: 15.0,
        vad_threshold: 0.9,
        vad_min_speech_ms: 2000,
        vad_min_silence_ms: 3000,
        vad_speech_pad_ms: 1000,
        ..RealtimeConfig::default()
    };
    assert!(upper.validate().is_empty(), "{:?}", upper.validate());
}

#[test]
fn validate_reports_every_out_of_range_field_in_dart_order() {
    let config = RealtimeConfig {
        window_seconds: 1.0,
        update_interval_seconds: 9.0,
        overlap_seconds: 2.0,
        max_segment_seconds: 20.0,
        vad_threshold: 0.0,
        vad_min_speech_ms: 10,
        vad_min_silence_ms: 4000,
        vad_speech_pad_ms: -1,
        ..RealtimeConfig::default()
    };
    let errors = config.validate();
    assert_eq!(errors.len(), 8, "{errors:?}");
    let joined = errors.join("\n");
    for name in [
        "windowSeconds",
        "updateIntervalSeconds",
        "overlapSeconds",
        "maxSegmentSeconds",
        "vadThreshold",
        "vadMinSpeechMs",
        "vadMinSilenceMs",
        "vadSpeechPadMs",
    ] {
        assert!(joined.contains(name), "missing {name}: {joined}");
    }
}

#[test]
fn validate_rejects_overlap_at_or_above_window_and_non_finite_values() {
    for overlap in [3.0, 4.0] {
        let errors = RealtimeConfig {
            window_seconds: 3.0,
            overlap_seconds: overlap,
            ..RealtimeConfig::default()
        }
        .validate()
        .join("\n");
        assert!(errors.contains("overlapSeconds"), "{errors}");
    }
    let errors = RealtimeConfig {
        window_seconds: f64::NAN,
        update_interval_seconds: f64::INFINITY,
        vad_threshold: f64::NEG_INFINITY,
        ..RealtimeConfig::default()
    }
    .validate();
    assert_eq!(errors.len(), 3, "{errors:?}");
    assert!(errors.join("\n").contains("windowSeconds"));
    assert!(errors.join("\n").contains("updateIntervalSeconds"));
    assert!(errors.join("\n").contains("vadThreshold"));
}

#[test]
fn config_update_replaces_only_the_named_fields_and_equality_covers_all_fields() {
    let base = RealtimeConfig::default();
    let changed = RealtimeConfig {
        window_seconds: 4.0,
        vad_enabled: false,
        vad_threshold: 0.6,
        ..base
    };
    assert_eq!(changed.window_seconds, 4.0);
    assert!(!changed.vad_enabled);
    assert_eq!(changed.vad_threshold, 0.6);
    assert_eq!(
        changed.update_interval_seconds,
        base.update_interval_seconds
    );
    assert_eq!(changed.overlap_seconds, base.overlap_seconds);
    assert_eq!(changed.max_segment_seconds, base.max_segment_seconds);
    assert_eq!(changed.vad_min_speech_ms, base.vad_min_speech_ms);
    assert_eq!(changed.vad_min_silence_ms, base.vad_min_silence_ms);
    assert_eq!(changed.vad_speech_pad_ms, base.vad_speech_pad_ms);
    assert_ne!(changed, base);
    assert_eq!(RealtimeConfig { ..base }, base);
    assert_ne!(
        RealtimeConfig {
            vad_min_silence_ms: 600,
            ..base
        },
        base
    );

    let text = base.to_string();
    for part in [
        "window=5.0s",
        "interval=2.0s",
        "overlap=1.0s",
        "maxSegment=15.0s",
        "vad=true",
    ] {
        assert!(text.contains(part), "missing {part}: {text}");
    }
}

#[test]
fn realtime_result_exposes_every_field_and_keeps_defaults() {
    let result = sample_result();
    assert_eq!(result.id, "rt-1");
    assert_eq!(result.text, "hello world");
    assert_eq!(result.translation, "");
    assert_eq!(result.translation_status, TranslationStatus::Idle);
    assert_eq!(result.start_ms, 0);
    assert_eq!(result.end_ms, 5000);
    assert_eq!(result.language_code, "en");
    assert!(result.is_final);
    assert_eq!(result.segment_count, 1);
    assert_eq!(result.audio_ms, 5000);
    assert_eq!(result.elapsed_ms, 320);
    assert_eq!(result.avg_log_prob, None);
    assert_eq!(result.no_speech_prob, None);
    assert_eq!(result.speaker_id, None);
}

#[test]
fn format_timestamp_ms_rounds_to_tenths_and_supports_long_recordings() {
    for (millis, expected) in [
        (0, "00:00.0"),
        (-5, "00:00.0"),
        (949, "00:00.9"),
        (950, "00:01.0"),
        (1234, "00:01.2"),
        (59949, "00:59.9"),
        (59999, "01:00.0"),
        (61234, "01:01.2"),
        (3600000, "60:00.0"),
    ] {
        assert_eq!(
            RealtimeResult::format_timestamp_ms(millis),
            expected,
            "{millis}"
        );
    }
}

#[test]
fn timestamp_label_joins_start_and_end_with_an_en_dash() {
    let result = sample_result();
    assert_eq!(result.timestamp_label(), "00:00.0–00:05.0");
    let shifted = RealtimeResult {
        id: "rt-2".into(),
        text: "x".into(),
        start_ms: 61234,
        end_ms: 63500,
        language_code: String::new(),
        is_final: false,
        ..RealtimeResult::default()
    };
    assert_eq!(shifted.timestamp_label(), "01:01.2–01:03.5");
    assert_eq!(shifted.timestamp_label().matches('–').count(), 1);
}

#[test]
fn result_update_keeps_unnamed_fields_and_equality_covers_every_field() {
    let result = sample_result();
    let partial = RealtimeResult {
        is_final: false,
        text: "hello".into(),
        end_ms: 2500,
        language_code: "en".into(),
        ..result.clone()
    };
    assert!(!partial.is_final);
    assert_eq!(partial.text, "hello");
    assert_eq!(partial.end_ms, 2500);
    assert_eq!(partial.language_code, "en");
    assert_eq!(partial.id, result.id);
    assert_eq!(partial.start_ms, result.start_ms);
    assert_eq!(partial.segment_count, result.segment_count);
    assert_eq!(partial.audio_ms, result.audio_ms);
    assert_eq!(partial.elapsed_ms, result.elapsed_ms);
    assert_eq!(RealtimeResult { ..result.clone() }, result);

    assert_eq!(result, sample_result());
    let variants = [
        RealtimeResult {
            text: "other".into(),
            ..result.clone()
        },
        RealtimeResult {
            id: "rt-2".into(),
            ..result.clone()
        },
        RealtimeResult {
            translation: "你好世界".into(),
            ..result.clone()
        },
        RealtimeResult {
            translation_status: TranslationStatus::Translated,
            ..result.clone()
        },
        RealtimeResult {
            start_ms: 1,
            ..result.clone()
        },
        RealtimeResult {
            end_ms: 1,
            ..result.clone()
        },
        RealtimeResult {
            language_code: "zh".into(),
            ..result.clone()
        },
        RealtimeResult {
            is_final: false,
            ..result.clone()
        },
        RealtimeResult {
            segment_count: 2,
            ..result.clone()
        },
        RealtimeResult {
            audio_ms: 1,
            ..result.clone()
        },
        RealtimeResult {
            elapsed_ms: 1,
            ..result.clone()
        },
        RealtimeResult {
            avg_log_prob: Some(-0.25),
            ..result.clone()
        },
        RealtimeResult {
            no_speech_prob: Some(0.1),
            ..result.clone()
        },
        RealtimeResult {
            speaker_id: Some(0),
            ..result.clone()
        },
    ];
    for variant in &variants {
        assert_ne!(variant, &result, "{variant}");
    }
    assert!(result.to_string().contains("rt-1"));
    assert!(result.to_string().contains("final"));
    let default = RealtimeResult::default();
    assert_eq!(default.language_code, "en");
    assert_eq!(default.translation_status, TranslationStatus::Idle);
    assert!(!default.is_final);
}

#[test]
fn realtime_stats_defaults_describe_an_idle_pipeline() {
    let stats = RealtimeStats::default();
    assert_eq!(stats.captured_ms, 0);
    assert_eq!(stats.finalized_audio_ms, 0);
    assert_eq!(stats.backlog_ms, 0);
    assert_eq!(stats.buffer_ms, 0);
    assert_eq!(stats.dropped_audio_ms, 0);
    assert_eq!(stats.discontinuity_count, 0);
    assert_eq!(stats.inference_count, 0);
    assert_eq!(stats.final_count, 0);
    assert_eq!(stats.partial_count, 0);
    assert_eq!(stats.skipped_incremental, 0);
    assert_eq!(stats.pending_final_tasks, 0);
    assert_eq!(stats.pending_incremental_tasks, 0);
    assert!(!stats.is_inferencing);
    assert_eq!(stats.last_inference_ms, 0);
    assert_eq!(stats.last_window_audio_ms, 0);
    assert_eq!(stats.last_rtf, 0.0);
    assert_eq!(stats.average_rtf, 0.0);
    assert_eq!(stats.effective_rtf, 0.0);
    assert_eq!(stats.total_inference_ms, 0);
    assert_eq!(stats.throttle_factor, 1.0);
    assert!(!stats.is_throttled());
    assert!(!stats.has_pending_work());
}

#[test]
fn stats_predicates_are_derived_from_their_fields() {
    for factor in [1.05, 1.5] {
        assert!(
            RealtimeStats {
                throttle_factor: factor,
                ..RealtimeStats::default()
            }
            .is_throttled()
        );
    }
    assert!(
        !RealtimeStats {
            throttle_factor: 1.0,
            ..RealtimeStats::default()
        }
        .is_throttled()
    );
    assert!(
        RealtimeStats {
            is_inferencing: true,
            ..RealtimeStats::default()
        }
        .has_pending_work()
    );
    assert!(
        RealtimeStats {
            pending_final_tasks: 1,
            ..RealtimeStats::default()
        }
        .has_pending_work()
    );
    assert!(
        RealtimeStats {
            pending_incremental_tasks: 1,
            ..RealtimeStats::default()
        }
        .has_pending_work()
    );
}

#[test]
fn stats_update_replaces_only_given_fields_and_equality_covers_all_fields() {
    let base = RealtimeStats {
        captured_ms: 3000,
        finalized_audio_ms: 2000,
        backlog_ms: 3000,
        buffer_ms: 3100,
        dropped_audio_ms: 100,
        discontinuity_count: 1,
        inference_count: 2,
        final_count: 1,
        partial_count: 1,
        skipped_incremental: 3,
        pending_final_tasks: 1,
        pending_incremental_tasks: 1,
        is_inferencing: true,
        last_inference_ms: 400,
        last_window_audio_ms: 3000,
        last_rtf: 0.5,
        average_rtf: 0.45,
        effective_rtf: 0.4,
        total_inference_ms: 800,
        throttle_factor: 1.5,
    };
    let next = RealtimeStats {
        is_inferencing: false,
        pending_incremental_tasks: 0,
        inference_count: 3,
        ..base
    };
    assert!(!next.is_inferencing);
    assert_eq!(next.pending_incremental_tasks, 0);
    assert_eq!(next.inference_count, 3);
    assert_eq!(next.captured_ms, 3000);
    assert_eq!(next.finalized_audio_ms, 2000);
    assert_eq!(next.skipped_incremental, 3);
    assert_eq!(next.throttle_factor, 1.5);
    assert_eq!(RealtimeStats { ..base }, base);

    assert_eq!(RealtimeStats::default(), RealtimeStats::default());
    assert_ne!(
        RealtimeStats {
            captured_ms: 1,
            ..RealtimeStats::default()
        },
        RealtimeStats::default()
    );
    assert_ne!(
        RealtimeStats {
            final_count: 1,
            ..RealtimeStats::default()
        },
        RealtimeStats::default()
    );
    assert_ne!(
        RealtimeStats {
            throttle_factor: 2.25,
            ..RealtimeStats::default()
        },
        RealtimeStats::default()
    );
    assert!(
        RealtimeStats::default()
            .to_string()
            .contains("RealtimeStats")
    );
}
