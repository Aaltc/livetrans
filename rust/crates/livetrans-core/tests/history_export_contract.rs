use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;

use livetrans_core::{Caption, CaptionMode, HistoryStore, export_captions};
use serde_json::{Value, json};

struct TestDir(PathBuf);

impl Drop for TestDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn temp_root() -> (TestDir, PathBuf) {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let base = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/history-test-tmp");
    fs::create_dir_all(&base).expect("test root");
    let root = base.join(format!(
        "{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir_all(&root).expect("temporary directory");
    (TestDir(root.clone()), root)
}

fn sample() -> Vec<Caption> {
    vec![
        Caption::new(1_000, 2_000, "Hello\r\nworld\r\n", "en", "你好\n世界"),
        Caption::new(1_500, 1_500, "Again", "en", "再来"),
        Caption::new(3_723_004, 3_723_456, "Later", "en", "稍后"),
    ]
}

#[test]
fn caption_json_matches_the_five_field_live_trans_tuple() {
    let caption = Caption::new(1_000, 2_000, "Hello", "en", "你好");
    let json = caption.to_json();
    assert_eq!(json, json!([1_000, 2_000, "Hello", "en", "你好"]));
    assert_eq!(Caption::from_json(&json).expect("round trip"), caption);

    for invalid in [
        json!([1, 2, "Hello", "en"]),
        json!([1, 2, "Hello", "en", "你好", "extra"]),
        json!(["1", 2, "Hello", "en", "你好"]),
        json!([1, 2, "Hello", "en", 4]),
    ] {
        assert!(Caption::from_json(&invalid).is_err(), "{invalid}");
    }
}

#[test]
fn text_export_matches_live_trans_modes_and_line_endings() {
    let cues = sample();
    assert_eq!(
        export_captions(&cues, CaptionMode::Both, false),
        "Hello\nworld\n你好\n世界\nAgain\n再来\nLater\n稍后"
    );
    assert_eq!(
        export_captions(&cues, CaptionMode::Translation, false),
        "你好\n世界\n再来\n稍后"
    );

    let empty = [Caption::new(0, 10, " \r\n ", "en", "\t")];
    assert_eq!(export_captions(&empty, CaptionMode::Both, false), "");
    assert_eq!(export_captions(&empty, CaptionMode::Translation, true), "");
}

#[test]
fn srt_export_normalizes_overlaps_and_short_or_missing_translations() {
    let expected = concat!(
        "1\n",
        "00:00:01,000 --> 00:00:02,000\n",
        "Hello\nworld\n你好\n世界\n",
        "\n",
        "2\n",
        "00:00:02,000 --> 00:00:02,001\n",
        "Again\n再来\n",
        "\n",
        "3\n",
        "01:02:03,004 --> 01:02:03,456\n",
        "Later\n稍后"
    );
    assert_eq!(
        export_captions(&sample(), CaptionMode::Both, true),
        expected
    );

    let expected_translation = concat!(
        "1\n",
        "00:00:01,000 --> 00:00:02,000\n",
        "你好\n世界\n",
        "\n",
        "2\n",
        "00:00:02,000 --> 00:00:02,001\n",
        "再来\n",
        "\n",
        "3\n",
        "01:02:03,004 --> 01:02:03,456\n",
        "稍后"
    );
    assert_eq!(
        export_captions(&sample(), CaptionMode::Translation, true),
        expected_translation
    );

    let no_translation = [Caption::new(10, 20, "Pending", "en", "")];
    assert_eq!(
        export_captions(&no_translation, CaptionMode::Both, false),
        "Pending"
    );
    assert_eq!(
        export_captions(&no_translation, CaptionMode::Translation, false),
        ""
    );
}

#[test]
fn history_round_trip_is_exact_and_snapshots_are_sorted_newest_first() {
    let (_guard, root) = temp_root();
    let store = HistoryStore::new(&root);
    assert_eq!(
        store.sessions().expect("missing history is empty"),
        Vec::<i64>::new()
    );

    store
        .record(1_700_000_000_000_001, &sample())
        .expect("record first");
    store
        .record(1_700_000_000_000_002, &sample()[..1])
        .expect("record second");
    assert_eq!(
        store.sessions().expect("sessions"),
        vec![1_700_000_000_000_002, 1_700_000_000_000_001]
    );
    assert_eq!(store.read(1_700_000_000_000_001).expect("read"), sample());

    let path = root.join("history").join("1700000000000001.json");
    let on_disk: Value = serde_json::from_slice(&fs::read(&path).expect("file")).expect("json");
    assert_eq!(
        on_disk,
        json!([
            [1_000, 2_000, "Hello\r\nworld\r\n", "en", "你好\n世界"],
            [1_500, 1_500, "Again", "en", "再来"],
            [3_723_004, 3_723_456, "Later", "en", "稍后"]
        ])
    );
    assert!(!path.with_extension("json.tmp").exists());

    // Submission with no cues does not create an empty file or a new id.
    store
        .record(1_700_000_000_000_003, &[])
        .expect("empty record is a no-op");
    assert_eq!(store.sessions().expect("sessions").len(), 2);
}

#[test]
fn history_clears_only_owned_sessions_and_keeps_unrelated_files() {
    let (_guard, root) = temp_root();
    let store = HistoryStore::new(&root);
    store
        .record(1_700_000_000_000_001, &sample()[..1])
        .expect("record");
    store
        .record(1_700_000_000_000_002, &sample()[..1])
        .expect("record");
    let directory = root.join("history");
    let stale_temp = directory.join("1700000000000003.json.tmp");
    let notes = directory.join("notes.json");
    let short_name = directory.join("170000000000004.json");
    let session_directory = directory.join("1700000000000005.json");
    fs::write(&stale_temp, "[]").expect("stale temp");
    fs::write(&notes, "keep me").expect("unrelated note");
    fs::write(&short_name, "[]").expect("short name");
    fs::create_dir(&session_directory).expect("directory");
    fs::write(session_directory.join("keep"), "data").expect("keep directory content");

    assert_eq!(store.sessions().expect("only canonical files").len(), 2);
    store.clear().expect("clear");
    assert_eq!(store.sessions().expect("none left"), Vec::<i64>::new());
    assert!(!stale_temp.exists());
    assert!(notes.exists());
    assert!(short_name.exists());
    assert!(session_directory.join("keep").exists());

    store
        .record(1_700_000_000_000_004, &sample()[..1])
        .expect("record again");
    store.delete(1_700_000_000_000_004).expect("delete one");
    assert!(store.read(1_700_000_000_000_004).is_err());
}

#[test]
fn history_serializes_concurrent_records_without_leftover_temps() {
    let (_guard, root) = temp_root();
    let store = Arc::new(HistoryStore::new(&root));
    let mut workers = Vec::new();
    for index in 0..8_i64 {
        let store = Arc::clone(&store);
        workers.push(thread::spawn(move || {
            store
                .record(1_700_000_000_000_100 + index, &sample()[..1])
                .expect("concurrent record");
        }));
    }
    for worker in workers {
        worker.join().expect("worker");
    }
    assert_eq!(store.sessions().expect("sessions").len(), 8);
    for entry in fs::read_dir(root.join("history")).expect("history dir") {
        let name = entry.expect("entry").file_name();
        assert!(
            name.to_string_lossy().ends_with(".json"),
            "unexpected file {name:?}"
        );
    }
}
