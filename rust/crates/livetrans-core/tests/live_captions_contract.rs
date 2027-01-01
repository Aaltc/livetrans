//! Contract tests ported from Dart `test/state/live_captions_translation_test.dart`
//! and the `LiveCaptions` assertion in `test/services/streaming_paragraph_test.dart`.

use std::cell::Cell;
use std::rc::Rc;

use livetrans_core::{
    CaptionAsrStatus, CaptionMode, LiveCaptions, RealtimeResult, TranslationStatus,
};

fn with_clock(now: Rc<Cell<i64>>) -> LiveCaptions {
    LiveCaptions::with_clock(move || now.get())
}

fn revise(live: &mut LiveCaptions, text: &str) {
    live.partial(Some(&RealtimeResult {
        id: "b".into(),
        text: text.into(),
        translation: "当前译文".into(),
        translation_status: TranslationStatus::Translated,
        start_ms: 1000,
        end_ms: 2000,
        is_final: false,
        ..RealtimeResult::default()
    }));
    live.publish();
}

#[test]
fn a_displayed_draft_never_switches_back_to_an_already_read_final() {
    let now = Rc::new(Cell::new(0));
    let mut live = with_clock(now.clone());
    live.final_result(&RealtimeResult::final_result(
        "a",
        "First. ",
        TranslationStatus::Translated,
        "第一句",
        0,
        1000,
    ));
    live.publish();
    let _ = live.overlay();
    revise(&mut live, "Second");
    now.set(2000);
    assert_eq!(
        live.overlay().current.map(|cue| cue.segment_id.as_str()),
        Some("b")
    );
    for i in 0..10 {
        revise(&mut live, &format!("Second {i}"));
        assert_eq!(
            live.overlay().current.map(|cue| cue.segment_id.as_str()),
            Some("b")
        );
    }
    live.final_result(&RealtimeResult::final_result(
        "b",
        "Second 9",
        TranslationStatus::Translated,
        "当前译文",
        1000,
        2000,
    ));
    live.publish();
    assert_eq!(
        live.overlay().current.map(|cue| cue.segment_id.as_str()),
        live.rows.last().map(|cue| cue.segment_id.as_str())
    );
    assert_eq!(live.preview, None);
}

#[test]
fn incremental_pair_revises_the_same_preview_and_final_replaces_it_once() {
    let mut live = LiveCaptions::with_clock(|| 0);
    for i in 0..1000 {
        live.partial(Some(&RealtimeResult {
            id: "live-1".into(),
            text: format!("Thank you {i}"),
            translation: format!("谢谢你{i}"),
            translation_status: TranslationStatus::Translated,
            start_ms: 0,
            end_ms: i + 1,
            ..RealtimeResult::default()
        }));
        live.publish();
        assert_eq!(live.overlay().current, live.preview.as_ref());
    }
    assert!(live.rows.is_empty());
    assert!(live.committed.is_empty());
    assert!(live.scheduler.records.is_empty());
    let last = live.preview.clone().unwrap();
    live.final_result(&RealtimeResult {
        id: "live-1".into(),
        text: last.source.clone(),
        translation: last.translation.clone(),
        translation_status: TranslationStatus::Translated,
        start_ms: 0,
        end_ms: 1000,
        is_final: true,
        ..RealtimeResult::default()
    });
    live.publish();
    assert_eq!(live.preview, None);
    assert_eq!(live.rows.len(), 1);
    assert_eq!(live.overlay().current, live.rows.first());
    assert_eq!(live.committed.len(), 1);
}

fn put(live: &mut LiveCaptions, id: &str, source: &str, target: &str, start: i64) {
    live.final_result(&RealtimeResult::final_result(
        id,
        source,
        if target.is_empty() {
            TranslationStatus::Pending
        } else {
            TranslationStatus::Translated
        },
        target,
        start,
        start + 1000,
    ));
    live.publish();
}

#[test]
fn newest_paragraph_is_immediate_and_its_predecessor_is_preserved() {
    let now = Rc::new(Cell::new(0));
    let mut live = with_clock(now.clone());
    put(&mut live, "a", "First sentence.", "第一句。", 0);
    assert_eq!(live.overlay().current, live.rows.first());
    put(&mut live, "b", "An error.", "错误。", 1000);
    put(&mut live, "b", "A correction?", "修正了吗？", 1000);
    assert_eq!(live.rows.len(), 2);
    now.set(999);
    assert_eq!(live.overlay().current, live.rows.last());
    now.set(1001);
    assert_eq!(live.overlay().current, live.rows.last());
    let last = live.rows.last().unwrap();
    assert_eq!(
        last.display_text(CaptionMode::Both),
        "A correction?\n修正了吗？"
    );
    assert_eq!(live.rows.len(), 2);
    put(&mut live, "b", "A correction?", "已修正？", 1000);
    assert_eq!(
        live.overlay()
            .current
            .unwrap()
            .display_text(CaptionMode::Translation),
        "已修正？"
    );
    assert_eq!(live.committed.last().unwrap().source, "A correction?");
}

#[test]
fn chinese_never_exposes_pending_or_failed_english_raw_history_survives() {
    let mut live = LiveCaptions::with_clock(|| 0);
    for status in [TranslationStatus::Pending, TranslationStatus::Failed] {
        live.final_result(&RealtimeResult::final_result(
            "a", "Keep me.", status, "", 0, 1000,
        ));
        live.publish();
        assert_eq!(live.overlay().current, live.rows.first());
        let row = live.rows.first().unwrap();
        assert_eq!(row.display_text(CaptionMode::Translation), "");
        assert_eq!(row.display_text(CaptionMode::Both), "Keep me");
    }
    live.final_result(&RealtimeResult::final_result(
        "a",
        "Keep me.",
        TranslationStatus::Translated,
        "保留我。",
        0,
        1000,
    ));
    live.publish();
    let row = live.overlay().current.unwrap();
    assert_eq!(row.translation, "保留我。");
    assert_eq!(live.rows.len(), 1);
    assert_eq!(live.rows.first().unwrap().source, "Keep me.");
}

#[test]
fn both_surfaces_always_share_the_latest_id_and_previous_survives_pending_mt() {
    let mut live = LiveCaptions::with_clock(|| 0);
    live.final_result(&RealtimeResult::final_result(
        "a",
        "For number three",
        TranslationStatus::Translated,
        "第三个",
        0,
        1000,
    ));
    live.publish();
    for text in [
        "I suggest",
        "I suggest you read",
        "I suggest you read some books",
    ] {
        live.partial(Some(&RealtimeResult {
            id: "b".into(),
            text: text.into(),
            start_ms: 1000,
            end_ms: 2000,
            translation_status: TranslationStatus::Pending,
            ..RealtimeResult::default()
        }));
        live.publish();
        let pair = live.overlay();
        assert_eq!(pair.current, live.preview.as_ref());
        assert_eq!(
            pair.current.map(|cue| cue.asr_status),
            Some(CaptionAsrStatus::Recognizing)
        );
        assert_eq!(pair.previous, live.rows.last());
        assert_eq!(
            pair.previous.map(|cue| cue.translation.as_str()),
            Some("第三个")
        );
    }
    live.partial(Some(&RealtimeResult {
        id: "b".into(),
        text: "I suggest you read some books".into(),
        start_ms: 1000,
        end_ms: 2000,
        translation: "我建议你".into(),
        translation_status: TranslationStatus::Pending,
        ..RealtimeResult::default()
    }));
    live.publish();
    assert_eq!(
        live.overlay().current.map(|cue| cue.translation.as_str()),
        Some("我建议你")
    );
    live.partial(Some(&RealtimeResult {
        id: "b".into(),
        text: "I suggest you read some books".into(),
        start_ms: 1000,
        end_ms: 2000,
        translation: "我建议你读书".into(),
        translation_status: TranslationStatus::Translated,
        ..RealtimeResult::default()
    }));
    live.publish();
    assert_eq!(
        live.preview.as_ref().map(|cue| cue.translation.as_str()),
        Some("我建议你读书")
    );
}

#[test]
fn publish_timer_is_coalesced_at_forty_ms_and_updates_version_only_on_change() {
    let now = Rc::new(Cell::new(0));
    let mut live = with_clock(now.clone());

    live.final_result(&RealtimeResult::final_result(
        "a",
        "First.",
        TranslationStatus::Translated,
        "第一句",
        0,
        1000,
    ));
    assert_eq!(live.publish_due_ms(), Some(0));
    assert!(live.publish_if_due(0));
    assert_eq!(live.version, 1);
    assert_eq!(live.rows.len(), 1);

    // Nothing changed: publish() returns without bumping the version.
    live.publish();
    assert_eq!(live.version, 1);

    now.set(100);
    live.final_result(&RealtimeResult::final_result(
        "b",
        "Second.",
        TranslationStatus::Translated,
        "第二句",
        1000,
        2000,
    ));
    // Dart: 40ms - (100ms - 0ms) is negative, so the timer delay is zero:
    // the deadline is now, not now + 40ms.
    assert_eq!(live.publish_due_ms(), Some(100));
    // A later correction inside the same window keeps the first deadline.
    live.final_result(&RealtimeResult::final_result(
        "b",
        "Second corrected.",
        TranslationStatus::Translated,
        "第二句修正",
        1000,
        2000,
    ));
    assert_eq!(live.publish_due_ms(), Some(100));
    assert!(!live.publish_if_due(99));
    assert!(!live.publish_if_due(99));
    assert!(live.publish_if_due(100));
    assert_eq!(live.version, 2);
    assert_eq!(live.rows.len(), 2);
    assert_eq!(live.rows[1].source, "Second corrected.");
    assert_eq!(live.changed_indices, vec![1]);

    // Visibility-only reflow forces a publish and a new version.
    live.publish_with_visibility(true);
    assert_eq!(live.version, 3);
    assert!(live.changed_indices.is_empty());
}

#[test]
fn empty_partial_retraction_keeps_the_active_slot_and_does_not_loop() {
    let now = Rc::new(Cell::new(0));
    let mut live = with_clock(now.clone());
    live.partial(Some(&RealtimeResult {
        id: "b".into(),
        text: "Second".into(),
        translation: "当前译文".into(),
        translation_status: TranslationStatus::Translated,
        start_ms: 1000,
        end_ms: 2000,
        ..RealtimeResult::default()
    }));
    live.publish();
    let revision = live.preview.as_ref().unwrap().revision;

    // An explicit retraction while the segment is only a draft empties the
    // draft but keeps its id slot (the previous paragraph stays below it).
    live.partial(None);
    live.publish();
    let current = live.overlay().current.unwrap();
    assert_eq!(current.segment_id, "b");
    assert_eq!(current.source, "");
    assert_eq!(current.translation, "");
    assert_eq!(current.asr_status, CaptionAsrStatus::Recognizing);
    assert_eq!(current.translation_status, TranslationStatus::Pending);
    assert_eq!(current.revision, revision + 1);
    assert!(live.rows.is_empty());

    // Repeating the empty retraction is a no-op (no publish scheduled).
    live.partial(Some(&RealtimeResult::new("b", "   ", 1000, 2000)));
    assert_eq!(live.publish_due_ms(), None);
    assert_eq!(live.preview.as_ref().unwrap().revision, revision + 1);
}

#[test]
fn late_final_does_not_reuse_the_active_translation_revision() {
    let mut live = LiveCaptions::new();
    let mut first =
        RealtimeResult::final_result("1", "First.", TranslationStatus::Pending, "", 0, 1000);
    live.final_result(&first);
    let mut next = RealtimeResult {
        id: "2".into(),
        text: "Next item".into(),
        translation_status: TranslationStatus::Pending,
        ..Default::default()
    };
    live.partial(Some(&next));
    live.publish();
    next.translation = "下".into();
    live.partial(Some(&next));
    live.publish();
    first.translation = "第一句".into();
    first.translation_status = TranslationStatus::Translated;
    live.final_result(&first);
    live.publish();
    next.translation = "下一项".into();
    next.translation_status = TranslationStatus::Translated;
    live.partial(Some(&next));
    live.publish();
    assert_eq!(live.rows[0].translation, "第一句");
    assert_eq!(live.preview.as_ref().unwrap().translation, "下一项");
}

#[test]
fn final_after_retraction_commits_and_reset_clears_session() {
    let mut live = LiveCaptions::with_clock(|| 0);
    live.partial(Some(&RealtimeResult {
        id: "a".into(),
        text: "First draft".into(),
        start_ms: 0,
        end_ms: 1000,
        ..RealtimeResult::default()
    }));
    live.publish();
    live.partial(None);
    live.publish();
    live.final_result(&RealtimeResult::final_result(
        "a",
        "First final.",
        TranslationStatus::Translated,
        "第一句。",
        0,
        1000,
    ));
    live.publish();
    assert_eq!(live.rows.len(), 1);
    assert_eq!(live.committed.len(), 1);
    assert_eq!(live.rows[0].source, "First final.");
    assert_eq!(live.rows[0].translation, "第一句。");
    assert_eq!(live.rows[0].asr_status, CaptionAsrStatus::Confirmed);
    assert_eq!(live.preview, None);
    assert_eq!(live.scheduler.records.len(), 1);

    let generation = live.generation;
    let version = live.version;
    live.reset();
    assert!(live.rows.is_empty());
    assert!(live.committed.is_empty());
    assert_eq!(live.preview, None);
    assert_eq!(live.publish_due_ms(), None);
    assert!(live.scheduler.records.is_empty());
    assert_eq!(live.generation, generation + 1);
    assert_eq!(live.version, version + 1);
}

#[test]
fn a_transition_does_not_pin_the_whole_preview_translation_to_its_first_clause() {
    let mut live = LiveCaptions::with_clock(|| 0);
    revise(
        &mut live,
        "The report is ready however we still need approval",
    );
    put(&mut live, "b", "The report is ready", "", 1000);
    assert!(live.rows[0].translation.is_empty());
    put(&mut live, "b", "The report is ready", "报告已完成", 1000);
    put(
        &mut live,
        "c",
        "however we still need approval",
        "但仍需批准",
        2000,
    );
    assert_eq!(live.rows.len(), 2);
    assert_eq!(live.rows[0].translation, "报告已完成");
    assert_eq!(live.rows[1].translation, "但仍需批准");
}
