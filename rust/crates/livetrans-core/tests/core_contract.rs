use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use livetrans_core::{
    AppSettings, AudioSourcePreference, CONFIG_FORMAT, CONFIG_VERSION, CaptionAlign, CaptionColor,
    CaptionMode, DEFAULT_OVERLAP_SECONDS, DEFAULT_THREADS, DEFAULT_UPDATE_INTERVAL_SECONDS,
    DEFAULT_WINDOW_SECONDS, DesktopPreferences, DesktopStore, DiagnosticLogger,
    SETTINGS_SCHEMA_VERSION, SettingsStore, VersionedConfig, WHISPER_MODELS, WhisperModelId,
};
use serde_json::{Value, json};

struct TestDir(PathBuf);

impl Drop for TestDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn temp_path(name: &str) -> (TestDir, PathBuf) {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/core-test-tmp");
    fs::create_dir_all(&root).expect("test root");
    let dir = root.join(format!(
        "{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir_all(&dir).expect("temporary directory");
    let path = dir.join(name);
    (TestDir(dir), path)
}

#[test]
fn defaults_and_pinned_model_inventory_match_the_reference() {
    let default = AppSettings::default();
    assert_eq!(default.threads, DEFAULT_THREADS);
    assert_eq!(default.window_seconds, DEFAULT_WINDOW_SECONDS);
    assert_eq!(
        default.update_interval_seconds,
        DEFAULT_UPDATE_INTERVAL_SECONDS
    );
    assert_eq!(default.overlap_seconds, DEFAULT_OVERLAP_SECONDS);
    assert_eq!(default.selected_model_id, WhisperModelId::Ultra);
    assert!(default.is_valid());
    assert_eq!(SETTINGS_SCHEMA_VERSION, "1.0.0");
    assert_eq!(WHISPER_MODELS.len(), 2);
    assert_eq!(WHISPER_MODELS[0].id, WhisperModelId::Base);
    assert_eq!(WHISPER_MODELS[0].file_name, "ggml-base.bin");
    assert_eq!(WHISPER_MODELS[0].size, 147_951_465);
    assert_eq!(
        WHISPER_MODELS[0].sha256,
        "60ed5bc3dd14eea856493d334349b405782ddcaf0028d4b5df4088345fba2efe"
    );
    assert_eq!(WHISPER_MODELS[1].id, WhisperModelId::Ultra);
    assert_eq!(WHISPER_MODELS[1].file_name, "ggml-large-v3-turbo.bin");
    assert_eq!(WHISPER_MODELS[1].size, 1_624_555_275);
    assert_eq!(
        WHISPER_MODELS[1].sha256,
        "1fc70f774d38eb169993ac391eea357ef47c88757ef72ee5943879b7e8e2bc69"
    );
    assert_eq!(WhisperModelId::from_persisted(" pro "), None);
    assert_eq!(WhisperModelId::from_persisted("small"), None);
    assert_eq!(
        WhisperModelId::from_persisted(" ultra "),
        Some(WhisperModelId::Ultra)
    );
    let encoded = AppSettings::default().canonical_json_string();
    assert!(encoded.contains("\"windowSeconds\":5.0"));
    assert!(encoded.contains("\"updateIntervalSeconds\":2.0"));
    assert!(encoded.contains("\"overlapSeconds\":1.0"));
    assert!(encoded.contains("\"selectedModelId\":\"ultra\""));
}

#[test]
fn original_combined_document_round_trips_without_mutating_unrelated_sections() {
    let (_dir, path) = temp_path("config/v1.0.0/settings.json");
    let original = r#"{"format":"EchoSub/settings/v1.0.0","version":"1.0.0","engine":{"schemaVersion":"1.0.0","threads":4,"windowSeconds":5.0,"updateIntervalSeconds":2.0,"overlapSeconds":1.0,"selectedModelId":"ultra"},"desktop":{"theme":2,"tray":true,"remember":true,"audioSource":"system","mode":0,"align":1,"size":30,"width":860,"height":0.0,"color":4294967295,"opacity":0.72,"bounds":[1,361,1225,778,742,1130,1075,190]}}"#;
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(&path, original).unwrap();
    let store = SettingsStore::new(&path);
    let loaded = store.load();
    assert!(loaded.warning.is_none());
    assert!(!loaded.needs_rewrite);
    assert_eq!(loaded.settings, AppSettings::default());

    let config = VersionedConfig::new(&path);
    let raw_desktop = config.read_section_value("desktop").unwrap();
    let prefs = DesktopPreferences::from_json(&raw_desktop);
    assert_eq!(prefs.theme, 2);
    assert_eq!(prefs.audio_source, AudioSourcePreference::System);
    assert_eq!(prefs.mode, CaptionMode::Both);
    assert_eq!(prefs.align, CaptionAlign::Center);
    assert_eq!(prefs.size, 30);
    assert_eq!(prefs.width, 860);
    assert_eq!(prefs.height, 0.0);
    assert_eq!(prefs.color, CaptionColor::WHITE);
    assert_eq!(prefs.opacity, 0.75);
    assert_eq!(prefs.bounds, vec![1, 361, 1225, 778, 742, 1130, 1075, 190]);
    let mut normalized = raw_desktop.clone();
    normalized.insert("opacity".into(), json!(0.75));
    assert_eq!(prefs.to_json(), Value::Object(normalized));

    let mut next = loaded.settings.clone();
    next.threads = 8;
    next.window_seconds = 12.0;
    next.overlap_seconds = 3.5;
    next.selected_model_id = WhisperModelId::Base;
    store.save(&next).unwrap();
    let after: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    assert_eq!(after["format"], CONFIG_FORMAT);
    assert_eq!(after["version"], CONFIG_VERSION);
    assert_eq!(after["engine"]["threads"], 8);
    assert_eq!(after["engine"]["windowSeconds"], 12.0);
    assert_eq!(after["engine"]["overlapSeconds"], 3.5);
    assert_eq!(after["engine"]["selectedModelId"], "base");
    assert_eq!(after["desktop"], Value::Object(raw_desktop));
    assert!(!path.with_file_name("settings.json.tmp").exists());
    assert_eq!(store.load().settings, next);
    assert!(!store.load().needs_rewrite);
    // A second save exercises atomic replacement of an existing target.
    next.threads = 6;
    store.save(&next).unwrap();
    assert_eq!(SettingsStore::new(&path).load().settings.threads, 6);
}

#[test]
fn settings_cleanup_is_individual_bounded_and_requests_rewrite() {
    let (_dir, path) = temp_path("settings.json");
    let input = json!({
        "format": CONFIG_FORMAT, "version": CONFIG_VERSION,
        "engine": {
            "schemaVersion": "1.0.0", "threads": 999.6,
            "windowSeconds": 1.0, "updateIntervalSeconds": 99,
            "overlapSeconds": 4.2, "selectedModelId": "small"
        }
    });
    fs::write(&path, serde_json::to_vec(&input).unwrap()).unwrap();
    let store = SettingsStore::new(&path);
    let loaded = store.load();
    assert!(loaded.warning.is_none());
    assert!(loaded.needs_rewrite);
    assert_eq!(loaded.settings.threads, 16);
    assert_eq!(loaded.settings.window_seconds, 2.0);
    assert_eq!(loaded.settings.update_interval_seconds, 5.0);
    assert_eq!(loaded.settings.overlap_seconds, 1.5);
    assert_eq!(loaded.settings.selected_model_id, WhisperModelId::Ultra);
    assert!(loaded.settings.is_valid());

    store.save(&loaded.settings).unwrap();
    let reloaded = store.load();
    assert!(!reloaded.needs_rewrite);
    assert_eq!(reloaded.settings, loaded.settings);
    let fixed: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    assert_eq!(fixed["engine"]["selectedModelId"], "ultra");
    assert_eq!(fixed["engine"]["overlapSeconds"], 1.5);
}

#[test]
fn wrong_schema_malformed_json_and_wrong_types_recover_without_panics() {
    let (_dir, path) = temp_path("settings.json");
    fs::write(&path, r#"{"format":"EchoSub/settings/v1.0.0","version":"1.0.0","engine":{"schemaVersion":"old","threads":1}}"#).unwrap();
    let store = SettingsStore::new(&path);
    let wrong_schema = store.load();
    assert_eq!(wrong_schema.settings, AppSettings::default());
    assert!(wrong_schema.needs_rewrite);

    fs::write(&path, "{ broken").unwrap();
    let malformed = store.load();
    assert_eq!(malformed.settings, AppSettings::default());
    assert_eq!(
        malformed.warning.as_deref(),
        Some("设置读取失败，已恢复默认设置。")
    );
    assert!(malformed.needs_rewrite);
    // Saving over malformed JSON rewrites a clean document rather than failing.
    store.save(&malformed.settings).unwrap();
    assert!(!store.load().needs_rewrite);

    let odd = json!({
        "format": CONFIG_FORMAT, "version": CONFIG_VERSION,
        "engine": {"schemaVersion": "1.0.0", "threads": "many", "windowSeconds": null,
            "updateIntervalSeconds": true, "overlapSeconds": [], "selectedModelId": 12}
    });
    fs::write(&path, serde_json::to_vec(&odd).unwrap()).unwrap();
    let loaded = store.load();
    assert_eq!(loaded.settings, AppSettings::default());
    assert!(loaded.needs_rewrite);
    // Unrecognized format is treated as absent data on read and save.
    fs::write(
        &path,
        r#"{"format":"something-else","engine":{"schemaVersion":"1.0.0","threads":1}}"#,
    )
    .unwrap();
    assert_eq!(store.load().settings, AppSettings::default());
    assert!(store.load().needs_rewrite);
}

#[test]
fn invalid_runtime_values_are_rejected_before_reaching_disk() {
    let (_dir, path) = temp_path("settings.json");
    let store = SettingsStore::new(&path);
    let settings = AppSettings {
        threads: 0,
        window_seconds: f64::NAN,
        update_interval_seconds: 0.1,
        overlap_seconds: 6.0,
        ..AppSettings::default()
    };
    let errors = settings.validate().unwrap_err();
    assert!(errors.iter().any(|e| e.contains("CPU 线程数")));
    assert!(errors.iter().any(|e| e.contains("识别窗口")));
    assert!(errors.iter().any(|e| e.contains("更新间隔")));
    assert!(errors.iter().any(|e| e.contains("重叠时长")));
    assert!(store.save(&settings).is_err());
    assert!(!path.exists());

    let settings = AppSettings {
        window_seconds: 3.0,
        overlap_seconds: 3.0,
        ..AppSettings::default()
    };
    assert_eq!(
        settings.validate().unwrap_err(),
        vec!["重叠时长必须小于识别窗口"]
    );
    assert!(!settings.is_valid());
}

#[test]
fn opacity_presets_round_trip_and_legacy_slider_values_snap_to_nearest() {
    for (value, expected) in [
        (-1.0, 0.0),
        (0.0, 0.0),
        (0.124, 0.0),
        (0.125, 0.25),
        (0.25, 0.25),
        (0.49, 0.25),
        (0.5, 0.75),
        (0.72, 0.75),
        (0.75, 0.75),
        (0.874, 0.75),
        (0.875, 1.0),
        (1.0, 1.0),
        (2.0, 1.0),
    ] {
        let data = json!({"opacity":value});
        let prefs = DesktopPreferences::from_json(data.as_object().unwrap());
        assert_eq!(prefs.opacity, expected, "input {value}");
        let raw = DesktopPreferences {
            opacity: value,
            ..DesktopPreferences::default()
        };
        assert_eq!(raw.to_json()["opacity"], expected);
    }
}

#[test]
fn preferences_are_lenient_private_to_caption_style_and_keep_routing() {
    let defaults = DesktopPreferences::default();
    assert_eq!(
        defaults.to_json(),
        json!({
            "theme":2,"tray":true,"remember":true,"audioSource":"system","mode":0,"align":0,
            "size":30,"width":860,"height":0.0,"color":4278190080u32,"opacity":0.75,"bounds":[]
        })
    );
    let data = json!({
        "theme": 9, "tray": false, "remember": "yes", "audioSource": "microphone",
        "mode": 1, "align": 1, "size": 25, "width": 2000, "height": 120.5,
        "color": 4278229879u32, "opacity": 2.5, "bounds": [1,2,3,4,5,6,7,8]
    });
    let mut prefs = DesktopPreferences::from_json(data.as_object().unwrap());
    assert_eq!(prefs.theme, 2); // out of range -> fallback, not clamp
    assert!(!prefs.tray);
    assert!(prefs.remember);
    assert_eq!(prefs.audio_source, AudioSourcePreference::Microphone);
    assert_eq!(prefs.mode, CaptionMode::Translation);
    assert_eq!(prefs.align, CaptionAlign::Center);
    assert_eq!(prefs.size, 30); // not a supported preset
    assert_eq!(prefs.width, 860);
    assert_eq!(prefs.height, 120.5);
    assert_eq!(prefs.color, CaptionColor(0xff009b77));
    assert_eq!(prefs.opacity, 1.0);
    assert_eq!(prefs.bounds, (1..=8).collect::<Vec<_>>());
    prefs.width = 1111;
    prefs.bounds = vec![10, 20, 30, 40, 50, 60, 70, 80];
    prefs.theme = 1;
    prefs.reset_caption_style();
    assert_eq!(prefs.mode, CaptionMode::Both);
    assert_eq!(prefs.size, 30);
    assert_eq!(prefs.opacity, 0.75);
    assert_eq!(prefs.color, CaptionColor::BLACK);
    assert_eq!(prefs.align, CaptionAlign::Left);
    assert_eq!(prefs.width, 1111);
    assert_eq!(prefs.audio_source, AudioSourcePreference::Microphone);
    assert_eq!(prefs.theme, 1);
    assert_eq!(prefs.bounds[0], 10);
    assert_eq!(prefs.height, 120.5);

    let invalid =
        json!({"height": -1, "opacity": "opaque", "bounds": [1,2,3,4,5,6,7,"x"], "color": 1234});
    let fallback = DesktopPreferences::from_json(invalid.as_object().unwrap());
    assert_eq!(fallback.height, 0.0);
    assert_eq!(fallback.opacity, 0.75);
    assert!(fallback.bounds.is_empty());
    assert_eq!(fallback.color, CaptionColor::BLACK);
}

#[test]
fn concurrent_writers_keep_both_sections_and_leave_no_temporary_file() {
    let (_dir, path) = temp_path("settings.json");
    let config = VersionedConfig::new(&path);
    let engine = AppSettings {
        threads: 7,
        selected_model_id: WhisperModelId::Base,
        ..AppSettings::default()
    }
    .to_json();
    let desktop = DesktopPreferences {
        audio_source: AudioSourcePreference::Microphone,
        mode: CaptionMode::Translation,
        ..DesktopPreferences::default()
    }
    .to_json();
    let mut joins = Vec::new();
    for i in 0..12 {
        let config = config.clone();
        let section = if i % 2 == 0 { "engine" } else { "desktop" };
        let value = if i % 2 == 0 {
            engine.clone()
        } else {
            desktop.clone()
        };
        joins.push(thread::spawn(move || config.save_section(section, &value)));
    }
    for join in joins {
        join.join().unwrap().unwrap();
    }
    let doc = config.read_document().unwrap();
    assert_eq!(doc["format"], CONFIG_FORMAT);
    assert_eq!(doc["engine"], engine);
    assert_eq!(doc["desktop"], desktop);
    assert!(!path.with_file_name("settings.json.tmp").exists());
}

#[test]
fn typed_desktop_store_loads_and_saves_without_disturbing_engine_or_its_own_fields() {
    let (_dir, path) = temp_path("settings.json");
    let settings = SettingsStore::new(&path);
    let engine = AppSettings {
        threads: 9,
        ..AppSettings::default()
    };
    settings.save(&engine).unwrap();
    let desktop = DesktopStore::new(&path);
    let absent = desktop.load();
    assert!(absent.needs_rewrite);
    assert_eq!(absent.preferences, DesktopPreferences::default());

    let mut preferences = DesktopPreferences {
        theme: 1,
        audio_source: AudioSourcePreference::Microphone,
        mode: CaptionMode::Translation,
        align: CaptionAlign::Center,
        color: CaptionColor::GREEN,
        size: 42,
        width: 1111,
        height: 96.5,
        opacity: 0.25,
        tray: false,
        remember: false,
        overlay_enabled: false,
        bounds: vec![9, 8, 7, 6, 5, 4, 3, 2],
    };
    desktop.save(&preferences).unwrap();
    assert_eq!(SettingsStore::new(&path).load().settings, engine);
    let loaded = desktop.load();
    assert!(!loaded.needs_rewrite);
    assert!(loaded.warning.is_none());
    assert_eq!(loaded.preferences, preferences);
    let value: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    assert_eq!(value["desktop"]["color"], u64::from(CaptionColor::GREEN.0));
    assert_eq!(value["desktop"]["height"], 96.5);
    assert_eq!(value["desktop"]["opacity"], 0.25);

    preferences.reset_caption_style();
    assert!(!preferences.overlay_enabled);
    desktop.save(&preferences).unwrap();
    assert_eq!(desktop.load().preferences, preferences);
    assert_eq!(SettingsStore::new(&path).load().settings, engine);
    assert!(
        desktop
            .config()
            .read_section("desktop")
            .unwrap()
            .get("audioSource")
            .is_some()
    );
}

#[test]
fn legacy_slider_snapshot_migrates_only_opacity_once() {
    let (_dir, path) = temp_path("settings.json");
    let snapshot = r#"{"format":"EchoSub/settings/v1.0.0","version":"1.0.0","engine":{"schemaVersion":"1.0.0","threads":4,"windowSeconds":5.0,"updateIntervalSeconds":2.0,"overlapSeconds":1.0,"selectedModelId":"ultra"},"desktop":{"theme":2,"tray":true,"remember":true,"audioSource":"system","mode":0,"align":1,"size":30,"width":860,"height":0.0,"color":4294967295,"opacity":0.72,"bounds":[1,361,1225,778,742,1130,1075,190]}}"#;
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(&path, snapshot).unwrap();
    let settings_store = SettingsStore::new(&path);
    let desktop_store = DesktopStore::new(&path);
    let settings = settings_store.load();
    let desktop = desktop_store.load();
    assert!(!settings.needs_rewrite);
    assert!(desktop.needs_rewrite);
    assert_eq!(desktop.preferences.opacity, 0.75);
    assert_eq!(settings.settings.threads, 4);
    assert_eq!(settings.settings.selected_model_id, WhisperModelId::Ultra);
    assert_eq!(desktop.preferences.align, CaptionAlign::Center);
    assert_eq!(desktop.preferences.color, CaptionColor::WHITE);
    assert_eq!(desktop.preferences.bounds.len(), 8);
    // Only the old slider value should change.
    desktop_store.save(&desktop.preferences).unwrap();
    settings_store.save(&settings.settings).unwrap();
    let after: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    let mut before: Value = serde_json::from_str(snapshot).unwrap();
    before["desktop"]["opacity"] = json!(0.75);
    assert_eq!(after, before);
    assert!(!settings_store.load().needs_rewrite);
    assert!(!desktop_store.load().needs_rewrite);
}

#[test]
fn diagnostic_logger_is_append_only_serial_and_never_panics_on_write_failure() {
    let (_dir, path) = temp_path("logs/echosub.log");
    let fixed = UNIX_EPOCH + Duration::from_millis(1_735_689_600_007);
    let clock: Arc<dyn Fn() -> SystemTime + Send + Sync> = Arc::new(move || fixed);
    let logger = DiagnosticLogger::with_clock(&path, clock);
    logger.log(
        "MODEL_LOAD",
        "load failed",
        Some("  detail line  "),
        Some("permission denied"),
        Some("trace: frame"),
    );
    logger.log("MODEL_LOAD", "second", None, None, None);
    let text = logger.read_all();
    assert_eq!(
        text,
        "[2025-01-01T00:00:00.007Z] [MODEL_LOAD] load failed\ndetail line\n错误：permission denied\ntrace: frame\n[2025-01-01T00:00:00.007Z] [MODEL_LOAD] second\n"
    );
    assert!(logger.last_write_error().is_none());

    let shared = DiagnosticLogger::new(&path);
    let mut joins = Vec::new();
    for thread_index in 0..4 {
        let logger = shared.clone();
        joins.push(thread::spawn(move || {
            for line in 0..25 {
                logger.log(
                    "CONCURRENT",
                    &format!("{thread_index}:{line}"),
                    None,
                    None,
                    None,
                );
            }
        }));
    }
    for join in joins {
        join.join().unwrap();
    }
    let all = shared.read_all();
    assert_eq!(all.lines().count(), 5 + 100);
    for thread_index in 0..4 {
        for line in 0..25 {
            assert!(all.contains(&format!("{thread_index}:{line}\n")));
        }
    }

    let (_dir2, impossible) = temp_path("occupied");
    fs::create_dir_all(&impossible).unwrap();
    let broken = DiagnosticLogger::new(&impossible);
    broken.log("X", "must not panic", None, None, None);
    assert!(broken.last_write_error().is_some());
    assert_eq!(broken.read_all(), "");
    let (_missing_dir, missing_path) = temp_path("missing.log");
    assert_eq!(DiagnosticLogger::new(&missing_path).read_all(), "");
}
