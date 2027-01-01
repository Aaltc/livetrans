use std::path::PathBuf;

use anyhow::Result;
use serde_json::Value;

use crate::config::VersionedConfig;
use crate::preferences::DesktopPreferences;

/// Result of reading the `desktop` section of the versioned config document.
#[derive(Debug, Clone, PartialEq)]
pub struct DesktopLoadResult {
    pub preferences: DesktopPreferences,
    pub warning: Option<String>,
    /// The section was absent, unreadable, or contained non-canonical values
    /// that were discarded by the lenient parser.
    pub needs_rewrite: bool,
}

/// Typed, persistence-facing wrapper for desktop/overlay preferences.
#[derive(Debug, Clone)]
pub struct DesktopStore {
    config: VersionedConfig,
}

impl DesktopStore {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self {
            config: VersionedConfig::new(path),
        }
    }

    pub fn config(&self) -> &VersionedConfig {
        &self.config
    }

    pub fn load(&self) -> DesktopLoadResult {
        match self.config.read_section("desktop") {
            Ok(section) => {
                let exists = !section.is_empty();
                let preferences = DesktopPreferences::from_json(&section);
                let canonical_matches = Value::Object(section) == preferences.to_json();
                DesktopLoadResult {
                    needs_rewrite: !exists || !canonical_matches,
                    preferences,
                    warning: None,
                }
            }
            Err(_) => DesktopLoadResult {
                preferences: DesktopPreferences::default(),
                warning: Some("桌面设置读取失败，已恢复默认设置。".to_string()),
                needs_rewrite: true,
            },
        }
    }

    pub fn save(&self, preferences: &DesktopPreferences) -> Result<()> {
        self.config.save_section("desktop", &preferences.to_json())
    }
}
