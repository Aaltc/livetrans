//! Real-settings integration for the CPUI shell. Unlike the original feasibility probe these
//! tests start from a config file, drive the same widgets users click, and reopen the file with
//! a fresh app instance.

use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use cpui_test::{Harness, Role, Setup};
use livetrans_core::{
    AudioSourcePreference, CaptionAlign, CaptionColor, CaptionMode, WhisperModelId,
};
use livetrans_cpui_probe::{
    MAIN_HEIGHT, MAIN_WIDTH, ProbeApp, RecognitionModel, dark_theme, embedded_fonts,
};

struct TestDirectory(PathBuf);

impl TestDirectory {
    fn new(name: &str) -> Self {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "livetrans-cpui-persistence-{name}-{}-{nonce}",
            std::process::id()
        ));
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn config(&self) -> PathBuf {
        self.0.join("config/v1.0.0/settings.json")
    }
}

impl Drop for TestDirectory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn harness(app: ProbeApp) -> Harness<ProbeApp> {
    Harness::with(
        Setup::new()
            .size(MAIN_WIDTH, MAIN_HEIGHT)
            .scale(1.0)
            .theme(dark_theme(14.0))
            .fonts(embedded_fonts()),
        app,
    )
}

#[test]
fn persistent_shell_changes_real_widgets_and_roundtrips_the_latest_config() {
    let temp = TestDirectory::new("roundtrip");
    let config = temp.config();
    let app = ProbeApp::open_desktop_config(&config);
    assert!(
        app.captions.is_empty(),
        "no simulated captions in the persistent shell"
    );
    assert_eq!(app.persistence_writes(), Some((1, 1)));
    assert!(app.persistence_error.is_none());

    let mut h = harness(app);
    h.click(Role::Button, "设置");
    h.click(Role::RadioButton, "Base");
    assert_eq!(h.app.model, RecognitionModel::Base);
    assert_eq!(h.app.selected_model(), WhisperModelId::Base);

    h.click(Role::ComboBox, "音频来源");
    h.click(Role::ListBoxOption, "系统麦克风");
    assert_eq!(h.app.prefs.audio_source, AudioSourcePreference::Microphone);

    h.click(Role::Button, "设置");
    h.click(Role::ComboBox, "应用主题");
    h.click(Role::ListBoxOption, "浅色");
    assert_eq!(h.app.prefs.theme, 1);
    h.frame();
    h.click(Role::ComboBox, "关闭主窗口");
    h.click(Role::ListBoxOption, "退出软件");
    assert!(!h.app.prefs.tray);

    h.click(Role::Button, "字幕样式");
    h.click(Role::ComboBox, "背景透明度");
    h.click(Role::ListBoxOption, "25%");
    h.click(Role::ComboBox, "字幕显示方式");
    h.click(Role::ListBoxOption, "汉语");
    h.click(Role::ComboBox, "字体颜色");
    h.click(Role::ListBoxOption, "红色");
    h.click(Role::ComboBox, "字体大小");
    h.click(Role::ListBoxOption, "特大");
    h.click(Role::ComboBox, "字幕对齐");
    h.click(Role::ListBoxOption, "居中对齐");
    assert_eq!(h.app.prefs.mode, CaptionMode::Translation);
    assert_eq!(h.app.prefs.color, CaptionColor::RED);
    assert_eq!(h.app.prefs.size, 42);
    assert_eq!(h.app.prefs.align, CaptionAlign::Center);
    assert_eq!(h.app.persistence_writes(), Some((9, 2)));
    assert!(h.app.persistence_error.is_none());
    drop(h);

    let reopened = ProbeApp::open_desktop_config(&config);
    assert_eq!(reopened.model, RecognitionModel::Base);
    assert_eq!(reopened.prefs.theme, 1);
    assert_eq!(
        reopened.prefs.audio_source,
        AudioSourcePreference::Microphone
    );
    assert!(!reopened.prefs.tray);
    assert_eq!(reopened.prefs.mode, CaptionMode::Translation);
    assert_eq!(reopened.prefs.opacity, 0.25);
    assert_eq!(reopened.prefs.color, CaptionColor::RED);
    assert_eq!(reopened.prefs.size, 42);
    assert_eq!(reopened.prefs.align, CaptionAlign::Center);
    assert_eq!(reopened.persistence_writes(), Some((0, 0)));
    assert!(reopened.persistence_warnings.is_empty());
    assert!(reopened.persistence_error.is_none());
    assert!(reopened.captions.is_empty());

    let document: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&config).unwrap()).unwrap();
    assert_eq!(document["format"], "EchoSub/settings/v1.0.0");
    assert_eq!(document["version"], "1.0.0");
    let desktop = document["desktop"].as_object().unwrap();
    let mut desktop_keys: Vec<&str> = desktop.keys().map(String::as_str).collect();
    desktop_keys.sort_unstable();
    assert_eq!(
        desktop_keys,
        [
            "align",
            "audioSource",
            "bounds",
            "color",
            "height",
            "mode",
            "opacity",
            "remember",
            "size",
            "theme",
            "tray",
            "width"
        ]
    );
    for removed in [
        "clickThrough",
        "maxLines",
        "lines",
        "uiFontSize",
        "fontSize",
        "uiOpacity",
    ] {
        assert!(
            !desktop.contains_key(removed),
            "EchoSub-only key leaked: {removed}"
        );
    }
    let engine = document["engine"].as_object().unwrap();
    assert_eq!(engine["selectedModelId"], "base");
    assert_eq!(engine["threads"], 4);
}

#[test]
fn persistent_shell_normalizes_legacy_sections_and_removes_unknown_desktop_keys() {
    let temp = TestDirectory::new("normalize");
    let config = temp.config();
    fs::create_dir_all(config.parent().unwrap()).unwrap();
    fs::write(
        &config,
        r#"{
          "format":"EchoSub/settings/v1.0.0",
          "version":"1.0.0",
          "unknownSection":{"must":"be dropped by the official writer"},
          "engine":{"schemaVersion":"1.0.0","threads":999,"selectedModelId":"small","windowSeconds":1,"updateIntervalSeconds":9,"overlapSeconds":99},
          "desktop":{"theme":0,"tray":false,"remember":false,"audioSource":"speaker","mode":99,"align":8,"size":50,"width":9999,"height":-4,"color":123,"opacity":9,"bounds":[1,2],"maxLines":4,"clickThrough":true}
        }"#,
    )
    .unwrap();

    let app = ProbeApp::open_desktop_config(&config);
    assert_eq!(app.persistence_writes(), Some((1, 1)));
    assert!(app.persistence_error.is_none());
    assert!(
        app.last_action
            .contains("已按 LiveTrans v1.0.0 规范化并保存")
    );
    assert_eq!(app.prefs.theme, 0);
    assert!(!app.prefs.tray);
    assert!(!app.prefs.remember);
    assert_eq!(app.prefs.audio_source, AudioSourcePreference::System);
    assert_eq!(app.prefs.mode, CaptionMode::Both);
    assert_eq!(app.prefs.align, CaptionAlign::Left);
    assert_eq!(app.prefs.size, 30);
    assert_eq!(app.prefs.width, 860);
    assert_eq!(app.prefs.height, 0.0);
    assert_eq!(app.prefs.color, CaptionColor::BLACK);
    assert_eq!(app.model, RecognitionModel::Large);

    let document: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&config).unwrap()).unwrap();
    assert!(document.get("unknownSection").is_none());
    assert!(document["desktop"].get("maxLines").is_none());
    assert!(document["desktop"].get("clickThrough").is_none());
    assert_eq!(document["engine"]["threads"], 16);
    assert_eq!(document["engine"]["selectedModelId"], "ultra");

    let reopened = ProbeApp::open_desktop_config(&config);
    assert_eq!(reopened.persistence_writes(), Some((0, 0)));
    assert_eq!(reopened.last_action, "等待操作");
}

#[test]
fn malformed_json_is_replaced_and_unwritable_destination_is_reported_without_panicking() {
    let temp = TestDirectory::new("malformed");
    let config = temp.config();
    fs::create_dir_all(config.parent().unwrap()).unwrap();
    fs::write(&config, "{ definitely not json").unwrap();
    let repaired = ProbeApp::open_desktop_config(&config);
    assert_eq!(repaired.persistence_writes(), Some((1, 1)));
    assert_eq!(repaired.persistence_warnings.len(), 2);
    assert!(
        repaired
            .persistence_warnings
            .iter()
            .all(|w| w.contains("恢复默认设置"))
    );
    assert!(repaired.persistence_error.is_none());
    let document: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&config).unwrap()).unwrap();
    assert_eq!(document["format"], "EchoSub/settings/v1.0.0");

    let blocked_root = temp.0.join("blocked");
    fs::write(
        &blocked_root,
        "this regular file prevents directory creation",
    )
    .unwrap();
    let blocked = ProbeApp::open_desktop_config(blocked_root.join("settings.json"));
    let error = blocked
        .persistence_error
        .as_ref()
        .expect("write failure must remain visible");
    assert!(error.contains("保存失败"), "unexpected error: {error}");
    assert!(blocked.last_action.contains("保存失败"));
    assert_eq!(blocked.persistence_writes(), Some((0, 0)));
}

#[test]
fn compact_desktop_keeps_controls_visible_and_shows_capture_clock() {
    let temp = TestDirectory::new("compact");
    let app = ProbeApp::open_desktop_config(temp.config());
    let h = Harness::with(Setup::new().size(620., 460.).fonts(embedded_fonts()), app);
    for label in ["悬浮字幕", "系统麦克风", "系统音频"] {
        assert!(h.find(Role::Button, label).is_none());
    }
    for label in ["开始识别", "复制字幕", "清空字幕", "导出字幕"] {
        let rect = h.find(Role::Button, label).unwrap().rect();
        assert!(
            rect.x >= 0. && rect.x + rect.w <= 620. && rect.y + rect.h <= 460.,
            "{label} {rect:?}"
        );
    }
    assert!(h.find(Role::Label, "00:00").is_some());
}

#[test]
fn desktop_settings_remember_overlay_and_history_across_restart() {
    let temp = TestDirectory::new("routing");
    let config = temp.config();
    let app = ProbeApp::open_desktop_config(&config);
    let mut h = harness(app);
    h.click(Role::Button, "历史");
    assert!(h.find(Role::Switch, "保存历史记录").is_none());
    assert!(h.find(Role::Button, "清空记录").is_none());
    h.click(Role::Button, "设置");
    h.click(Role::Switch, "悬浮字幕");
    h.click(Role::Switch, "保存历史记录");
    let doc: serde_json::Value = serde_json::from_slice(&fs::read(&config).unwrap()).unwrap();
    assert_eq!(doc["desktop"]["overlayEnabled"], false);
    assert_eq!(doc["desktop"]["remember"], false);
    let mut h = harness(ProbeApp::open_desktop_config(&config));
    h.click(Role::Button, "设置");
    h.click(Role::Switch, "悬浮字幕");
    let doc: serde_json::Value = serde_json::from_slice(&fs::read(&config).unwrap()).unwrap();
    assert_ne!(doc["desktop"]["overlayEnabled"], false);
    assert_eq!(doc["desktop"]["remember"], false);
}

#[test]
fn older_cpu_preference_cannot_disable_automatic_selection() {
    let temp = TestDirectory::new("legacy-device");
    let path = temp.config();
    let app = ProbeApp::open_desktop_config(&path);
    let mut doc: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    doc["desktop"]["recognitionDevice"] = serde_json::json!("cpu");
    fs::write(&path, doc.to_string()).unwrap();
    let mut h = harness(ProbeApp::open_desktop_config(&path));
    assert_eq!(h.app.prefs, app.prefs);
    h.click(Role::Button, "设置");
    assert!(h.find(Role::ComboBox, "识别设备").is_none());
    assert!(h.find(Role::Label, "识别设备").is_none());
}
