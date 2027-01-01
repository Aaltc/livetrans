//! Contract tests ported from Flutter `test/services/caption_scheduler_test.dart`
//! (scheduler cases; the Dart file's AudioBacklog/PipelineMetrics cases belong
//! to those modules).

use std::cell::Cell;
use std::rc::Rc;

use livetrans_core::{Caption, CaptionScheduler};

fn clock() -> (Rc<Cell<i64>>, CaptionScheduler) {
    let now = Rc::new(Cell::new(0));
    let handle = now.clone();
    (now, CaptionScheduler::with_clock(move || handle.get()))
}

#[test]
fn same_id_translation_preserves_display_time_and_records_capture_lag() {
    let (now, mut queue) = clock();
    let first = Caption::new(0, 1000, "Hello", "en", "");
    queue.upsert("a", first);
    queue.displayed("a", 1000);
    now.set(400);
    queue.upsert("a", Caption::new(0, 1000, "Hello", "en", "你好"));
    queue.update_audio_clock(3500);
    let current = queue.current().cloned().expect("current cue");
    queue.displayed("a", 1000);
    assert_eq!(queue.records["a"].displayed_at_ms, Some(0));
    assert_eq!(queue.records["a"].translation_completed_ms, Some(400));
    assert_eq!(queue.records["a"].sync_deviation_ms, 2500);
    assert_eq!(current.translation, "你好");
    assert_eq!(queue.current().expect("current cue").translation, "你好");
    queue.upsert("b", Caption::new(1000, 2000, "Next", "en", ""));
    now.set(1200);
    assert!(queue.advance());
    assert_eq!(queue.records["a"].display_duration_ms, Some(1200));
    assert_eq!(queue.current().expect("current cue").source, "Next");
}

#[test]
fn late_translation_updates_in_place_and_backlog_never_loses_a_cue() {
    let mut queue = CaptionScheduler::with_clock(|| 0);
    for index in 0..1000i64 {
        queue.upsert(
            &index.to_string(),
            Caption::new(0, index * 1000, format!("Source {index}"), "en", ""),
        );
    }
    queue.upsert("0", Caption::new(0, 0, "Source 0", "en", "迟到译文"));
    assert_eq!(
        queue.current().expect("current cue").translation,
        "迟到译文"
    );
    assert_eq!(queue.backlog(), 999);
    assert_eq!(queue.dwell_ms(1000), 1000);
    assert_eq!(queue.dwell_ms(5000), 4000);
    for index in 1..1000i64 {
        assert!(queue.advance());
        assert_eq!(
            queue.current().expect("current cue").source,
            format!("Source {index}")
        );
    }
    assert!(!queue.advance());
    assert_eq!(queue.sync_deviation_ms, 0);
}

#[test]
fn neighbours_and_audio_clock_clamp_match_the_original() {
    let mut queue = CaptionScheduler::with_clock(|| 0);
    queue.upsert("a", Caption::new(0, 2000, "One", "en", ""));
    queue.upsert("b", Caption::new(2000, 2500, "Two", "en", ""));
    assert_eq!(queue.previous().map(|cue| cue.source.as_str()), None);
    assert_eq!(queue.current().map(|cue| cue.source.as_str()), Some("One"));
    assert_eq!(queue.next().map(|cue| cue.source.as_str()), Some("Two"));
    queue.update_audio_clock(1000);
    assert_eq!(queue.sync_deviation_ms, 0);
    queue.update_audio_clock(4500);
    // Dart: (4500 - 2000).clamp(0, 1 << 31) == 2500.
    assert_eq!(queue.sync_deviation_ms, 2500);
    // 2500 > 2000 selects speed 1.15: ceil(2000 / 1.15) == 1740.
    assert_eq!(queue.dwell_ms(2000), 1740);
    assert!(queue.advance());
    assert_eq!(queue.previous().map(|cue| cue.source.as_str()), Some("One"));
    assert_eq!(queue.next(), None);
    assert_eq!(queue.sync_deviation_ms, 2000);
    // 2000 > 1000 selects speed 1.05: ceil(1000 / 1.05) == 953, then Dart's
    // `.clamp(1000, 3600000)` raises the minimum dwell to 1000.
    assert_eq!(queue.dwell_ms(1000), 1000);
    queue.clear();
    assert_eq!(queue.current(), None);
    assert_eq!(queue.backlog(), 0);
    assert_eq!(queue.audio_clock_ms, 0);
    assert_eq!(queue.sync_deviation_ms, 0);
    assert!(queue.records.is_empty());
}
