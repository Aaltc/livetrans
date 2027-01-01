use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// Desktop/caption preferences from the v1.0.0 `Preferences` model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AudioSourcePreference {
    System,
    Microphone,
}

impl AudioSourcePreference {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::System => "system",
            Self::Microphone => "microphone",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CaptionMode {
    Both,
    Translation,
}

impl CaptionMode {
    pub const fn index(self) -> i32 {
        match self {
            Self::Both => 0,
            Self::Translation => 1,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CaptionAlign {
    Left,
    Center,
}

impl CaptionAlign {
    pub const fn index(self) -> i32 {
        match self {
            Self::Left => 0,
            Self::Center => 1,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CaptionColor(pub u32);

impl CaptionColor {
    pub const BLACK: Self = Self(0xff000000);
    pub const WHITE: Self = Self(0xffffffff);
    pub const RED: Self = Self(0xfff44336);
    pub const ORANGE: Self = Self(0xffff9800);
    pub const YELLOW: Self = Self(0xffffc107);
    pub const GREEN: Self = Self(0xff009b77);
    pub const BLUE: Self = Self(0xff2196f3);
    pub const PURPLE: Self = Self(0xff9c27b0);

    pub const ALLOWED: [Self; 8] = [
        Self::WHITE,
        Self::BLACK,
        Self::RED,
        Self::ORANGE,
        Self::YELLOW,
        Self::GREEN,
        Self::BLUE,
        Self::PURPLE,
    ];

    pub fn from_preset(value: Option<u32>) -> Self {
        value
            .filter(|candidate| Self::ALLOWED.iter().any(|item| item.0 == *candidate))
            .map(Self)
            .unwrap_or(Self::BLACK)
    }

    /// Chinese palette label from Dart `caption_palette.dart`; `None` for
    /// values outside the eight user-selectable colours.
    pub fn label(self) -> Option<&'static str> {
        match self {
            Self::WHITE => Some("白色"),
            Self::BLACK => Some("黑色"),
            Self::RED => Some("红色"),
            Self::ORANGE => Some("橙色"),
            Self::YELLOW => Some("黄色"),
            Self::GREEN => Some("绿色"),
            Self::BLUE => Some("蓝色"),
            Self::PURPLE => Some("紫色"),
            _ => None,
        }
    }
}

/// Owned preferences persisted under the `desktop` section.  The numeric
/// caption indices and field names remain byte-for-byte compatible with the
/// original Dart JSON contract.
#[derive(Debug, Clone, PartialEq)]
pub struct DesktopPreferences {
    pub theme: i32,
    pub color: CaptionColor,
    pub size: i32,
    pub width: i32,
    pub height: f64,
    pub opacity: f64,
    pub tray: bool,
    pub remember: bool,
    pub overlay_enabled: bool,
    pub audio_source: AudioSourcePreference,
    pub mode: CaptionMode,
    pub align: CaptionAlign,
    pub bounds: Vec<i32>,
}

impl Default for DesktopPreferences {
    fn default() -> Self {
        Self {
            theme: 2,
            color: CaptionColor::BLACK,
            size: 30,
            width: 860,
            height: 0.0,
            opacity: Self::DEFAULT_OPACITY,
            tray: true,
            remember: true,
            overlay_enabled: true,
            audio_source: AudioSourcePreference::System,
            mode: CaptionMode::Both,
            align: CaptionAlign::Left,
            bounds: Vec::new(),
        }
    }
}

impl DesktopPreferences {
    const DEFAULT_OPACITY: f64 = 0.75;
    pub const OPACITY_PRESETS: [(f64, &'static str); 4] =
        [(0.0, "0%"), (0.25, "25%"), (0.75, "75%"), (1.0, "100%")];

    // Legacy slider values snap to the nearest preset, preferring the
    // more opaque background when two presets are equally close.
    fn nearest_opacity(value: f64) -> f64 {
        if !value.is_finite() {
            return Self::DEFAULT_OPACITY;
        }
        let value = value.clamp(0.0, 1.0);
        Self::OPACITY_PRESETS
            .iter()
            .rev()
            .map(|&(level, _)| level)
            .min_by(|a, b| (a - value).abs().total_cmp(&(b - value).abs()))
            .unwrap_or(Self::DEFAULT_OPACITY)
    }

    /// Restores caption style defaults while keeping routing/window placement
    /// intact, matching the reference resetCaptionStyle behavior.
    pub fn reset_caption_style(&mut self) {
        let defaults = Self::default();
        self.mode = defaults.mode;
        self.size = defaults.size;
        self.opacity = defaults.opacity;
        self.color = defaults.color;
        self.align = defaults.align;
    }

    pub fn from_json(data: &Map<String, Value>) -> Self {
        let size = data
            .get("size")
            .and_then(Value::as_i64)
            .filter(|size| [24, 30, 36, 42].contains(size))
            .map_or(30, |size| size as i32);
        let height = data
            .get("height")
            .and_then(Value::as_f64)
            .filter(|height| height.is_finite() && (0.0..100_000.0).contains(height))
            .unwrap_or(0.0);
        let opacity = data
            .get("opacity")
            .and_then(Value::as_f64)
            .map(Self::nearest_opacity)
            .unwrap_or(Self::DEFAULT_OPACITY);
        let color = CaptionColor::from_preset(
            data.get("color")
                .and_then(Value::as_u64)
                .and_then(|value| u32::try_from(value).ok()),
        );
        let bounds = data
            .get("bounds")
            .and_then(Value::as_array)
            .and_then(|bounds| {
                let parsed: Vec<i32> = bounds
                    .iter()
                    .filter_map(Value::as_i64)
                    .filter(|value| value.saturating_abs() < 100_000)
                    .map(|value| value as i32)
                    .collect();
                (parsed.len() == 8 && parsed.len() == bounds.len()).then_some(parsed)
            })
            .unwrap_or_default();
        let microphone = data.get("audioSource").and_then(Value::as_str) == Some("microphone");
        let translation = data.get("mode").and_then(Value::as_i64)
            == Some(i64::from(CaptionMode::Translation.index()));
        let centered = bounded_i32(data.get("align"), 0, 0, 1) == 1;
        Self {
            theme: bounded_i32(data.get("theme"), 2, 0, 2),
            color,
            size,
            width: bounded_i32(data.get("width"), 860, 300, 1800),
            height,
            opacity,
            tray: data.get("tray").and_then(Value::as_bool).unwrap_or(true),
            overlay_enabled: data
                .get("overlayEnabled")
                .and_then(Value::as_bool)
                .unwrap_or(true),
            remember: data
                .get("remember")
                .and_then(Value::as_bool)
                .unwrap_or(true),
            audio_source: if microphone {
                AudioSourcePreference::Microphone
            } else {
                AudioSourcePreference::System
            },
            mode: if translation {
                CaptionMode::Translation
            } else {
                CaptionMode::Both
            },
            align: if centered {
                CaptionAlign::Center
            } else {
                CaptionAlign::Left
            },
            bounds,
        }
    }

    pub fn to_json(&self) -> Value {
        let mut object = Map::new();
        object.insert("theme".to_string(), Value::from(self.theme));
        object.insert("tray".to_string(), Value::from(self.tray));
        object.insert("remember".to_string(), Value::from(self.remember));
        // Keep pre-existing settings documents valid without a migration.
        // Only an explicit opt-out needs an extra key.
        if !self.overlay_enabled {
            object.insert("overlayEnabled".to_string(), Value::Bool(false));
        }
        object.insert(
            "audioSource".to_string(),
            Value::String(self.audio_source.as_str().to_string()),
        );
        object.insert("mode".to_string(), Value::from(self.mode.index()));
        object.insert("align".to_string(), Value::from(self.align.index()));
        object.insert("size".to_string(), Value::from(self.size));
        object.insert("width".to_string(), Value::from(self.width));
        object.insert("height".to_string(), number_value(self.height));
        object.insert("color".to_string(), Value::from(self.color.0));
        object.insert(
            "opacity".to_string(),
            number_value(Self::nearest_opacity(self.opacity)),
        );
        object.insert(
            "bounds".to_string(),
            Value::Array(self.bounds.iter().copied().map(Value::from).collect()),
        );
        Value::Object(object)
    }
}

fn bounded_i32(value: Option<&Value>, fallback: i32, min: i32, max: i32) -> i32 {
    match value.and_then(Value::as_i64) {
        Some(number) if number >= i64::from(min) && number <= i64::from(max) => number as i32,
        _ => fallback,
    }
}

fn number_value(value: f64) -> Value {
    Value::from(value)
}
