//! Ports of the AudioBacklog and PipelineMetrics cases from Flutter
//! `test/services/caption_scheduler_test.dart`.

use livetrans_core::{AudioBacklog, PipelineMetrics};

#[test]
fn disk_overflow_preserves_floating_point_pcm_and_fifo_order() {
    let mut backlog = AudioBacklog::new();
    for index in 0..200 {
        let value = index as f32 / 256.0;
        backlog.add(&[value, -value]).expect("append frame");
    }
    let directory = backlog
        .temporary_directory()
        .expect("temp directory exists")
        .to_path_buf();
    assert!(directory.join("audio.pcm").exists());
    for index in 0..200 {
        let value = index as f32 / 256.0;
        assert_eq!(
            backlog.remove_first().expect("remove frame"),
            vec![value, -value]
        );
    }
    assert!(backlog.is_empty());
    assert!(!backlog.is_not_empty());
    assert!(
        !directory.exists(),
        "the final removal clears the temp files"
    );
    backlog.add(&[0.25]).expect("append after clear");
    assert_eq!(backlog.remove_first().expect("remove frame"), vec![0.25]);
}

#[test]
fn percentile_includes_slow_queue_samples_and_retains_bounded_history() {
    let mut metrics = PipelineMetrics::new();
    assert_eq!(metrics.summary("missing"), None);
    for value in 1..=1000i64 {
        metrics.record("translationTotal", value);
    }
    let summary = metrics.summary("translationTotal").expect("summary");
    assert_eq!(summary.count, 512);
    assert_eq!(summary.p95_ms, 975);
    assert_eq!(summary.max_ms, 1000);
    assert_eq!(summary.mean_ms, 744.5);
    assert_eq!(metrics.sample_count("translationTotal"), 512);
    let missing = metrics.summary("missing");
    assert!(missing.is_none());
}
