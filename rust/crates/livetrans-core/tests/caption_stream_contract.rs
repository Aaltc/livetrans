//! Contract tests for the Rust port of `caption_window_metrics.dart`,
//! `caption_text_style.dart` and the viewport state machine in
//! `caption_stream.dart`.  Rewritten from `test/services/overlay_line_layout_test.dart`
//! and the CaptionStream expectations used by `caption_group_window_test.dart`,
//! with a plain closure standing in for Flutter's TextPainter measurement.

use livetrans_core::{
    CAPTION_BOTTOM, CAPTION_HEADER, CAPTION_PADDING, CaptionAsrStatus, CaptionMode, CaptionStream,
    CaptionWindowMetrics, DesktopPreferences, LiveCue, TranslationStatus, caption_text_shadows,
};

fn cue(id: &str, revision: i64) -> LiveCue {
    LiveCue {
        segment_id: id.to_owned(),
        revision,
        asr_status: CaptionAsrStatus::Confirmed,
        speaker_id: None,
        start: 0,
        end: 1000,
        source: format!("source {id}"),
        language: "en".to_owned(),
        translation: format!("译文 {id}"),
        translation_status: TranslationStatus::Translated,
    }
}

#[test]
fn minimum_is_two_rows_at_every_size_and_mode() {
    for mode in [CaptionMode::Both, CaptionMode::Translation] {
        let mut previous = 0.0;
        for size in [24, 30, 36, 42] {
            let metrics = CaptionWindowMetrics::new(size, mode);
            assert!(metrics.minimum_height() > previous);
            assert_eq!(metrics.fit(0.0), metrics.height_for_rows(2));
            assert_eq!(
                metrics.fit(metrics.minimum_height() - 1000.0),
                metrics.minimum_height()
            );
            assert_eq!(metrics.rows_for_height(metrics.height_for_rows(17)), 17);
            for rows in 2..30 {
                assert_eq!(metrics.rows_for_height(metrics.height_for_rows(rows)), rows);
            }
            previous = metrics.minimum_height();
        }
    }
}

#[test]
fn required_and_preferred_height_follow_the_dart_window_helpers() {
    for mode in [CaptionMode::Both, CaptionMode::Translation] {
        for size in [24, 30, 36, 42] {
            let mut prefs = DesktopPreferences {
                size,
                mode,
                ..DesktopPreferences::default()
            };
            let metrics = CaptionWindowMetrics::new(size, mode);
            assert_eq!(
                CaptionStream::required_height(860.0, &prefs),
                metrics.minimum_height()
            );
            let stream = CaptionStream::new();
            for height in [0.0, 60.0, 152.0, 364.0, 4096.0] {
                prefs.height = height;
                assert_eq!(stream.preferred_height(860.0, &prefs), metrics.fit(height));
            }
        }
    }
}

#[test]
fn metrics_use_the_selected_size_for_both_languages() {
    // 30 px Both: Chinese and English lines 37.2 each, gap 15,
    // trailing English spacing 30*.16 = 4.8; chrome = 40+12-15 = 37.
    let both = CaptionWindowMetrics::new(30, CaptionMode::Both);
    assert!((both.step - 94.2).abs() < 1e-9);
    assert!((both.chrome - 37.0).abs() < 1e-9);
    assert!((both.minimum_height() - 225.4).abs() < 1e-9);
    assert_eq!(CAPTION_HEADER, 40.0);
    assert_eq!(CAPTION_PADDING, 20.0);
    assert_eq!(CAPTION_BOTTOM, 12.0);

    let chinese = CaptionWindowMetrics::new(30, CaptionMode::Translation);
    assert!((chinese.step - 52.2).abs() < 1e-9);
    assert!((chinese.minimum_height() - 141.4).abs() < 1e-9);

    // A host that measures its own fonts can supply the two single-line heights.
    let host = CaptionWindowMetrics::from_line_heights(30, CaptionMode::Both, 40.5, 31.25);
    assert!((host.step - 91.55).abs() < 1e-9);
    assert!((host.chrome - 37.0).abs() < 1e-9);
    assert_eq!(host.height_for_rows(1), host.height_for_rows(2));
    assert_eq!(host.fit(0.0), host.minimum_height());
}

#[test]
fn caption_shadows_use_a_contrasting_outline() {
    let on_white = caption_text_shadows(0xffffffff);
    assert_eq!(on_white[0].color, 0x000000);
    assert_eq!(
        on_white.iter().map(|s| (s.dx, s.dy)).collect::<Vec<_>>(),
        vec![(-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0)]
    );
    assert!(
        on_white
            .iter()
            .all(|s| s.blur_radius == 1.0 && s.alpha == 0.92)
    );

    let on_black = caption_text_shadows(0xff000000);
    assert!(on_black.iter().all(|s| s.color == 0xffffff));
    // The app accent green (0x009b77) is dark enough for a white outline; the
    // bright yellow (0xffc107) crosses the 0.45 luminance threshold.
    assert!(caption_text_shadows(0xff009b77)[0].color == 0xffffff);
    assert!(caption_text_shadows(0xffffc107)[0].color == 0x000000);
}

#[test]
fn bind_grows_estimates_and_scroll_switches_following() {
    let mut stream = CaptionStream::new();
    assert_eq!(stream.len(), 0);
    assert!(stream.is_empty());
    assert_eq!(stream.max_scroll(), 0.0);
    assert_eq!(stream.anchor_id(), None);

    stream.bind(vec![cue("a", 1), cue("b", 1)], None, 1, 1, &[]);
    assert_eq!(stream.len(), 2);
    assert_eq!(stream.heights.values, vec![80.0, 80.0]);
    assert_eq!(stream.max_scroll(), 159.0); // 160 - gap 0 - viewport 1
    assert_eq!(stream.first_visible(), 0);
    assert_eq!(stream.anchor_id(), Some("a"));

    stream.scroll(50.0);
    assert_eq!(stream.offset, 50.0);
    assert!(!stream.following);
    stream.scroll(1000.0);
    assert_eq!(stream.offset, 159.0);
    assert!(stream.following);
    stream.scroll(-1000.0);
    assert_eq!(stream.offset, 0.0);
    assert!(!stream.following);

    // The preview occupies one extra height slot; a new generation resets.
    stream.bind(vec![cue("a", 1), cue("b", 1)], Some(cue("2", 1)), 1, 2, &[]);
    assert_eq!(stream.len(), 3);
    assert_eq!(stream.heights.values, vec![80.0, 80.0, 80.0]);
    stream.bind(vec![cue("a", 1)], None, 2, 3, &[]);
    assert_eq!(stream.len(), 1);
    assert_eq!(stream.heights.values, vec![80.0]);
    assert_eq!(stream.offset, 0.0);
    assert!(stream.following);
}

#[test]
fn layout_measures_from_the_bottom_while_following() {
    let mut stream = CaptionStream::new();
    stream.bind(vec![cue("a", 1), cue("b", 1), cue("c", 1)], None, 1, 1, &[]);
    let mut measure = |cue: &LiveCue, _width: f64, _size: i32, _mode: CaptionMode| -> f64 {
        match cue.segment_id.as_str() {
            "a" => 20.0,
            "b" => 30.0,
            "c" => 40.0,
            _ => 10.0,
        }
    };
    stream.layout(500.0, 300.0, 30, CaptionMode::Both, &mut measure);
    // 30 px Both gap = 15; measured content + gap = 35/45/55.
    assert_eq!(stream.heights.values, vec![35.0, 45.0, 55.0]);
    assert_eq!(stream.visible_ids(), vec!["a", "b", "c"]);
    assert_eq!(stream.cached_layouts(), 3);
    assert_eq!(stream.offset, 0.0); // 135 total < 248 viewport: nothing to scroll
    assert_eq!(
        stream.visible_positions(),
        vec![(0, 40.0), (1, 75.0), (2, 120.0)]
    );
}

#[test]
fn scrolling_away_keeps_the_anchor_and_style_change_reestimates() {
    let mut stream = CaptionStream::new();
    stream.bind(vec![cue("a", 1), cue("b", 1), cue("c", 1)], None, 1, 1, &[]);
    let mut measure = |cue: &LiveCue, _width: f64, _size: i32, _mode: CaptionMode| -> f64 {
        match cue.segment_id.as_str() {
            "a" => 20.0,
            "b" => 30.0,
            "c" => 40.0,
            _ => 10.0,
        }
    };
    stream.layout(500.0, 120.0, 30, CaptionMode::Both, &mut measure);
    // viewport = 68, content total = 135, gap = 15 -> max scroll 52.
    assert_eq!(stream.max_scroll(), 52.0);
    assert_eq!(stream.offset, 52.0);
    assert!(stream.following);
    assert_eq!(stream.visible_ids(), vec!["a", "b", "c"]);

    stream.scroll(-20.0);
    assert_eq!(stream.offset, 32.0);
    assert!(!stream.following);
    stream.layout(500.0, 120.0, 30, CaptionMode::Both, &mut measure);
    assert_eq!(stream.offset, 32.0);
    assert_eq!(stream.visible_positions()[0], (0, 8.0));

    // A new size invalidates the old measurements and uses the new empty step as
    // the estimate while keeping the scrolled anchor distance.
    stream.layout(500.0, 120.0, 36, CaptionMode::Both, &mut measure);
    let new_gap = 18.0;
    assert_eq!(
        stream.heights.values,
        vec![20.0 + new_gap, 30.0 + new_gap, 40.0 + new_gap]
    );
    assert_eq!(stream.offset, 32.0);
    assert_eq!(stream.visible_start(), 0);
    assert_eq!(stream.visible_end(), 3);
}

#[test]
fn following_layout_retains_only_visible_rows_and_two_overscan() {
    let rows: Vec<LiveCue> = (0..50).map(|i| cue(&format!("r{i}"), 1)).collect();
    let mut stream = CaptionStream::new();
    stream.bind(rows, None, 3, 3, &[]);
    let mut measure = |_cue: &LiveCue, _width: f64, _size: i32, _mode: CaptionMode| -> f64 { 20.0 };
    stream.layout(500.0, 120.0, 30, CaptionMode::Both, &mut measure);
    let estimate = CaptionWindowMetrics::new(30, CaptionMode::Both).step;
    assert!((estimate - 94.2).abs() < 1e-9);
    assert_eq!(stream.visible_start(), 43);
    assert_eq!(stream.visible_end(), 50);
    assert_eq!(stream.cached_layouts(), 7);
    assert_eq!(stream.visible_positions().len(), 7);
    assert!((stream.heights.values[0] - estimate).abs() < 1e-9);
    assert_eq!(stream.heights.values[49], 35.0);
    assert_eq!(stream.offset, stream.max_scroll());

    // Scrolling up re-measures preceding rows; each measured height survives.
    stream.scroll(-40.0);
    stream.layout(500.0, 120.0, 30, CaptionMode::Both, &mut measure);
    assert!(!stream.following);
    // 40 px above the bottom anchors at row 46; the two preceding rows are
    // measured as overscan, so six host paragraphs stay cached.
    assert_eq!(stream.visible_start(), 46);
    assert_eq!(stream.visible_end(), 50);
    assert!(stream.offset < stream.max_scroll());
    assert_eq!(stream.cached_layouts(), 6);
}

#[test]
fn preview_promotion_and_retraction_keep_the_row_index_stable() {
    let mut stream = CaptionStream::new();
    let a = cue("a", 1);
    let preview = cue("2", 1);
    stream.bind(vec![a.clone()], None, 7, 1, &[]);
    let mut measure = |cue: &LiveCue, _width: f64, _size: i32, _mode: CaptionMode| -> f64 {
        if cue.segment_id == "2" { 31.0 } else { 20.0 }
    };
    stream.layout(500.0, 300.0, 30, CaptionMode::Both, &mut measure);
    assert_eq!(stream.heights.values, vec![35.0]);

    // Add the preview: it takes the next height slot.
    stream.bind(vec![a.clone()], Some(preview.clone()), 7, 2, &[]);
    assert_eq!(stream.len(), 2);
    stream.layout(500.0, 300.0, 30, CaptionMode::Both, &mut measure);
    assert_eq!(stream.heights.values, vec![35.0, 46.0]);
    assert_eq!(stream.visible_ids(), vec!["a", "2"]);

    // The same preview becomes a committed row at the same index and id: the
    // known height is retained and only its measurement is invalidated.
    stream.bind(vec![a.clone(), preview.clone()], None, 7, 3, &[]);
    assert_eq!(stream.len(), 2);
    assert_eq!(stream.heights.values, vec![35.0, 46.0]);
    assert!(stream.preview().is_none());
    stream.layout(500.0, 300.0, 30, CaptionMode::Both, &mut measure);

    // A retraction without a new row rebuilds metadata to the shorter length.
    stream.bind(vec![a.clone()], Some(preview.clone()), 7, 4, &[]);
    let before = stream.heights.values.len();
    assert_eq!(before, 2);
    stream.layout(500.0, 300.0, 30, CaptionMode::Both, &mut measure);
    assert_eq!(stream.heights.values, vec![35.0, 46.0]);
    stream.bind(vec![a.clone()], None, 7, 5, &[]);
    assert_eq!(stream.len(), 1);
    assert_eq!(stream.heights.values.len(), 1);
    assert_eq!(stream.heights.values[0], 35.0);
    stream.layout(500.0, 300.0, 30, CaptionMode::Both, &mut measure);
    assert_eq!(stream.visible_ids(), vec!["a"]);

    stream.dispose();
    assert_eq!(stream.cached_layouts(), 0);
    assert_eq!(stream.heights.values.len(), 0);
    assert_eq!(stream.len(), 1); // dispose clears layout metadata only
}
