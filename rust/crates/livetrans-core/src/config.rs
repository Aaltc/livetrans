use std::collections::HashMap;
use std::ffi::OsString;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use anyhow::{Context, Result, anyhow, bail};
use serde_json::{Map, Value};

pub const CONFIG_FORMAT: &str = "EchoSub/settings/v1.0.0";
pub const CONFIG_VERSION: &str = "1.0.0";

type Gate = Arc<Mutex<()>>;

fn gate_for(path: &Path) -> Gate {
    static GATES: OnceLock<Mutex<HashMap<PathBuf, Gate>>> = OnceLock::new();
    let key = if cfg!(windows) {
        PathBuf::from(path.to_string_lossy().to_lowercase())
    } else {
        path.to_path_buf()
    };
    let map = GATES.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = map.lock().unwrap_or_else(|p| p.into_inner());
    Arc::clone(guard.entry(key).or_insert_with(|| Arc::new(Mutex::new(()))))
}

/// Four independent v1.0.0 sections live in one JSON document.  This store
/// keeps the exact on-disk `format`/`version` contract and serializes writers
/// that share a path, including separate `VersionedConfig` instances.
#[derive(Debug, Clone)]
pub struct VersionedConfig {
    path: PathBuf,
    gate: Gate,
}

impl VersionedConfig {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        let path = normalize_absolute(&path.into());
        let gate = gate_for(&path);
        Self { path, gate }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Read the whole document.  Missing files, wrong format and malformed
    /// JSON return `None` for reading; transient sharing violations are retried.
    fn read_document_unlocked(&self) -> Result<Option<Map<String, Value>>> {
        let mut last_error = None;
        for attempt in 0..5_u32 {
            match fs::read(&self.path) {
                Ok(bytes) => {
                    let value: Value = serde_json::from_slice(&bytes)
                        .with_context(|| format!("invalid JSON in {}", self.path.display()))?;
                    return Ok(match value {
                        Value::Object(map)
                            if map.get("format").and_then(Value::as_str) == Some(CONFIG_FORMAT) =>
                        {
                            Some(map)
                        }
                        _ => None,
                    });
                }
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
                Err(error) => last_error = Some(error),
            }
            if attempt < 4 {
                std::thread::sleep(Duration::from_millis(80 * u64::from(attempt + 1)));
            }
        }
        Err(anyhow!(
            "unable to read {}: {}",
            self.path.display(),
            last_error
                .map(|error| error.to_string())
                .unwrap_or_else(|| "unknown I/O error".to_string())
        ))
    }

    /// Returns the complete versioned document (including `format`, `version`
    /// and both sections), or an empty map when it is absent or has another
    /// format identifier.
    pub fn read_document(&self) -> Result<Map<String, Value>> {
        let _guard = self.gate.lock().unwrap_or_else(|p| p.into_inner());
        Ok(self.read_document_unlocked()?.unwrap_or_default())
    }

    /// Returns one named section as an object, or an empty map when absent.
    pub fn read_section(&self, name: &str) -> Result<Map<String, Value>> {
        Ok(self
            .read_document()?
            .get(name)
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default())
    }

    pub fn read_section_value(&self, name: &str) -> Result<Map<String, Value>> {
        self.read_section(name)
    }

    /// Writes `section = snapshot` atomically.  All other known sections are
    /// preserved, unknown keys are dropped exactly like the original Dart
    /// `save()` implementation, and malformed JSON is replaced by a clean file.
    pub fn save_section(&self, name: &str, snapshot: &Value) -> Result<()> {
        if !snapshot.is_object() {
            bail!("configuration section `{name}` must be a JSON object");
        }
        let _guard = self.gate.lock().unwrap_or_else(|p| p.into_inner());
        let previous = match self.read_document_unlocked() {
            Ok(value) => value.unwrap_or_default(),
            Err(error) if error.downcast_ref::<serde_json::Error>().is_some() => Map::new(),
            Err(error) => return Err(error),
        };
        let mut next = Map::new();
        next.insert(
            "format".to_string(),
            Value::String(CONFIG_FORMAT.to_string()),
        );
        next.insert(
            "version".to_string(),
            Value::String(CONFIG_VERSION.to_string()),
        );
        for preserved in ["engine", "desktop"] {
            if let Some(value @ Value::Object(_)) = previous.get(preserved) {
                next.insert(preserved.to_string(), value.clone());
            }
        }
        next.insert(name.to_string(), snapshot.clone());

        if let Some(parent) = self.path.parent() {
            fs::create_dir_all(parent)
                .with_context(|| format!("create configuration directory {}", parent.display()))?;
        }
        let mut temp_name: OsString = self.path.as_os_str().to_os_string();
        temp_name.push(".tmp");
        let temp_path = PathBuf::from(temp_name);
        let written = (|| -> Result<()> {
            let mut file = fs::File::create(&temp_path)
                .with_context(|| format!("create temporary settings {}", temp_path.display()))?;
            serde_json::to_writer(&mut file, &Value::Object(next))?;
            file.flush()?;
            file.sync_all()?;
            drop(file);
            let mut last_error = None;
            let mut replaced = false;
            for attempt in 0..5_u32 {
                match replace_file(&temp_path, &self.path) {
                    Ok(()) => {
                        replaced = true;
                        break;
                    }
                    Err(error) => last_error = Some(error),
                }
                if attempt < 4 {
                    std::thread::sleep(Duration::from_millis(80 * u64::from(attempt + 1)));
                }
            }
            if !replaced {
                return Err(last_error
                    .map(anyhow::Error::from)
                    .unwrap_or_else(|| anyhow!("atomic settings replacement failed")))
                .with_context(|| {
                    format!(
                        "replace settings {} with {}",
                        self.path.display(),
                        temp_path.display()
                    )
                });
            }
            Ok(())
        })();
        if written.is_err() {
            let _ = fs::remove_file(&temp_path);
        }
        written
    }

    pub fn file_exists(&self) -> bool {
        self.path.is_file()
    }
}

#[cfg(windows)]
pub(crate) fn replace_file(source: &Path, target: &Path) -> std::io::Result<()> {
    use std::os::windows::ffi::OsStrExt;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn MoveFileExW(
            lp_existing_file_name: *const u16,
            lp_new_file_name: *const u16,
            dw_flags: u32,
        ) -> i32;
    }

    let source: Vec<u16> = source.as_os_str().encode_wide().chain(Some(0)).collect();
    let target: Vec<u16> = target.as_os_str().encode_wide().chain(Some(0)).collect();
    let result = unsafe { MoveFileExW(source.as_ptr(), target.as_ptr(), 0x1 | 0x8) };
    if result == 0 {
        Err(std::io::Error::last_os_error())
    } else {
        Ok(())
    }
}

#[cfg(not(windows))]
pub(crate) fn replace_file(source: &Path, target: &Path) -> std::io::Result<()> {
    fs::rename(source, target)
}

fn normalize_absolute(path: &Path) -> PathBuf {
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map(|cwd| cwd.join(path))
            .unwrap_or_else(|_| path.to_path_buf())
    }
}
