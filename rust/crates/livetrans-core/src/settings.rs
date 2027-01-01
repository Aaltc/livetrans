use std::path::PathBuf;

use anyhow::{Result, bail};
use serde_json::{Map, Value};

use crate::config::VersionedConfig;
use crate::model::{DEFAULT_WHISPER_MODEL, WhisperModelId};

pub const SETTINGS_SCHEMA_VERSION: &str = "1.0.0";
pub const DEFAULT_THREADS: i32 = 4;
pub const DEFAULT_WINDOW_SECONDS: f64 = 5.0;
pub const DEFAULT_UPDATE_INTERVAL_SECONDS: f64 = 2.0;
pub const DEFAULT_OVERLAP_SECONDS: f64 = 1.0;

pub const MIN_THREADS: i32 = 1;
pub const MAX_THREADS: i32 = 16;
pub const MIN_WINDOW_SECONDS: f64 = 2.0;
pub const MAX_WINDOW_SECONDS: f64 = 15.0;
pub const MIN_UPDATE_INTERVAL_SECONDS: f64 = 0.5;
pub const MAX_UPDATE_INTERVAL_SECONDS: f64 = 5.0;
pub const MIN_OVERLAP_SECONDS: f64 = 0.0;
pub const MAX_OVERLAP_SECONDS: f64 = 5.0;

#[derive(Debug, Clone, PartialEq)]
pub struct AppSettings {
    pub threads: i32,
    pub window_seconds: f64,
    pub update_interval_seconds: f64,
    pub overlap_seconds: f64,
    pub selected_model_id: WhisperModelId,
}

impl Default for AppSettings {
    fn default() -> Self {
        Self {
            threads: DEFAULT_THREADS,
            window_seconds: DEFAULT_WINDOW_SECONDS,
            update_interval_seconds: DEFAULT_UPDATE_INTERVAL_SECONDS,
            overlap_seconds: DEFAULT_OVERLAP_SECONDS,
            selected_model_id: DEFAULT_WHISPER_MODEL,
        }
    }
}

impl AppSettings {
    /// Mirrors `AppSettings.validate()` in the v1.0.0 reference implementation.
    pub fn validate(&self) -> std::result::Result<(), Vec<String>> {
        let mut errors = Vec::new();
        if !(MIN_THREADS..=MAX_THREADS).contains(&self.threads) {
            errors.push(format!("CPU 线程数需在 {MIN_THREADS}–{MAX_THREADS} 之间"));
        }
        if !self.window_seconds.is_finite()
            || self.window_seconds < MIN_WINDOW_SECONDS
            || self.window_seconds > MAX_WINDOW_SECONDS
        {
            errors.push(format!(
                "识别窗口需在 {}–{} 秒之间",
                format_seconds(MIN_WINDOW_SECONDS),
                format_seconds(MAX_WINDOW_SECONDS)
            ));
        }
        if !self.update_interval_seconds.is_finite()
            || self.update_interval_seconds < MIN_UPDATE_INTERVAL_SECONDS
            || self.update_interval_seconds > MAX_UPDATE_INTERVAL_SECONDS
        {
            errors.push(format!(
                "更新间隔需在 {}–{} 秒之间",
                format_seconds(MIN_UPDATE_INTERVAL_SECONDS),
                format_seconds(MAX_UPDATE_INTERVAL_SECONDS)
            ));
        }
        if !self.overlap_seconds.is_finite()
            || self.overlap_seconds < MIN_OVERLAP_SECONDS
            || self.overlap_seconds > MAX_OVERLAP_SECONDS
        {
            errors.push(format!(
                "重叠时长需在 {}–{} 秒之间",
                format_seconds(MIN_OVERLAP_SECONDS),
                format_seconds(MAX_OVERLAP_SECONDS)
            ));
        } else if self.overlap_seconds >= self.window_seconds {
            errors.push("重叠时长必须小于识别窗口".to_string());
        }
        if errors.is_empty() {
            Ok(())
        } else {
            Err(errors)
        }
    }

    pub fn is_valid(&self) -> bool {
        self.validate().is_ok()
    }

    /// Lenient, reference-compatible parser.  Invalid fields are clamped or
    /// reset individually; an unsupported schema reverts the whole section.
    pub fn from_json(json: &Map<String, Value>) -> Self {
        if json.get("schemaVersion").and_then(Value::as_str) != Some(SETTINGS_SCHEMA_VERSION) {
            return Self::default();
        }
        let threads = read_i32(
            json.get("threads"),
            DEFAULT_THREADS,
            MIN_THREADS,
            MAX_THREADS,
        );
        let window = read_f64(
            json.get("windowSeconds"),
            DEFAULT_WINDOW_SECONDS,
            MIN_WINDOW_SECONDS,
            MAX_WINDOW_SECONDS,
        );
        let interval = read_f64(
            json.get("updateIntervalSeconds"),
            DEFAULT_UPDATE_INTERVAL_SECONDS,
            MIN_UPDATE_INTERVAL_SECONDS,
            MAX_UPDATE_INTERVAL_SECONDS,
        );
        let raw_overlap = read_f64(
            json.get("overlapSeconds"),
            DEFAULT_OVERLAP_SECONDS,
            MIN_OVERLAP_SECONDS,
            MAX_OVERLAP_SECONDS,
        );
        let max_allowed_overlap = clamp(window - 0.5, 0.0, MAX_OVERLAP_SECONDS);
        let overlap = if raw_overlap > max_allowed_overlap {
            max_allowed_overlap
        } else {
            raw_overlap
        };
        let selected_model_id = json
            .get("selectedModelId")
            .and_then(Value::as_str)
            .and_then(WhisperModelId::from_persisted)
            .unwrap_or(DEFAULT_WHISPER_MODEL);
        Self {
            threads,
            window_seconds: window,
            update_interval_seconds: interval,
            overlap_seconds: overlap,
            selected_model_id,
        }
    }

    pub fn to_json(&self) -> Value {
        let mut object = Map::new();
        object.insert(
            "schemaVersion".to_string(),
            Value::String(SETTINGS_SCHEMA_VERSION.to_string()),
        );
        object.insert("threads".to_string(), Value::from(self.threads));
        object.insert(
            "windowSeconds".to_string(),
            number_value(self.window_seconds),
        );
        object.insert(
            "updateIntervalSeconds".to_string(),
            number_value(self.update_interval_seconds),
        );
        object.insert(
            "overlapSeconds".to_string(),
            number_value(self.overlap_seconds),
        );
        object.insert(
            "selectedModelId".to_string(),
            Value::String(self.selected_model_id.as_str().to_string()),
        );
        Value::Object(object)
    }

    pub fn canonical_json_string(&self) -> String {
        serde_json::to_string(&self.to_json()).expect("settings JSON is serializable")
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct SettingsLoadResult {
    pub settings: AppSettings,
    pub warning: Option<String>,
    /// True when the section was absent/unreadable or values needed cleanup;
    /// the controller should persist the canonical settings back to disk.
    pub needs_rewrite: bool,
}

impl SettingsLoadResult {
    pub fn has_warning(&self) -> bool {
        self.warning.is_some()
    }
}

#[derive(Debug, Clone)]
pub struct SettingsStore {
    config: VersionedConfig,
}

impl SettingsStore {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self {
            config: VersionedConfig::new(path),
        }
    }

    pub fn config(&self) -> &VersionedConfig {
        &self.config
    }

    pub fn load(&self) -> SettingsLoadResult {
        match self.config.read_section("engine") {
            Ok(section) => {
                let exists = !section.is_empty();
                let settings = AppSettings::from_json(&section);
                let canonical_matches = Value::Object(section) == settings.to_json();
                SettingsLoadResult {
                    needs_rewrite: !exists || !canonical_matches,
                    settings,
                    warning: None,
                }
            }
            Err(_) => SettingsLoadResult {
                settings: AppSettings::default(),
                warning: Some("设置读取失败，已恢复默认设置。".to_string()),
                needs_rewrite: true,
            },
        }
    }

    pub fn save(&self, settings: &AppSettings) -> Result<()> {
        if let Err(errors) = settings.validate() {
            let first = errors.first().cloned().unwrap_or_default();
            bail!("设置无效，无法保存：{first}");
        }
        self.config.save_section("engine", &settings.to_json())
    }
}

fn read_i32(value: Option<&Value>, fallback: i32, min: i32, max: i32) -> i32 {
    let Some(number) = value.and_then(Value::as_f64).filter(|v| v.is_finite()) else {
        return fallback;
    };
    (number.round() as i64).clamp(i64::from(min), i64::from(max)) as i32
}

fn read_f64(value: Option<&Value>, fallback: f64, min: f64, max: f64) -> f64 {
    let Some(number) = value.and_then(Value::as_f64).filter(|v| v.is_finite()) else {
        return fallback;
    };
    clamp(number, min, max)
}

fn clamp(value: f64, min: f64, max: f64) -> f64 {
    value.max(min).min(max)
}

fn number_value(value: f64) -> Value {
    // Keep double-typed fields as JSON floating-point values even when whole
    // (Dart encodes `5.0`, not `5`), so canonical comparison is stable.
    Value::from(value)
}

fn format_seconds(value: f64) -> String {
    if value == value.round() {
        format!("{value:.0}")
    } else {
        format!("{value:.1}")
    }
}
