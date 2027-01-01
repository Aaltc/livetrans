use std::ffi::OsString;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard};
use std::time::Duration;

use anyhow::{Context, Result, anyhow};
use serde_json::Value;

use crate::caption::Caption;
use crate::config::replace_file;

/// Versioned on-disk history owned by LiveTrans, rooted at the application data
/// directory (the parent of `config/v1.0.0/settings.json`).
///
/// Operations take a snapshot or serialize under one mutex, mirroring the
/// original `DesktopStore._historyWork` queue for synchronous Rust callers.
#[derive(Debug)]
pub struct HistoryStore {
    root: PathBuf,
    gate: Mutex<()>,
}

impl HistoryStore {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self {
            root: root.into(),
            gate: Mutex::new(()),
        }
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    fn directory(&self) -> PathBuf {
        self.root.join("history")
    }

    fn lock(&self) -> MutexGuard<'_, ()> {
        self.gate
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn session_path(&self, id: i64) -> PathBuf {
        self.directory().join(format!("{id}.json"))
    }

    /// The snapshot is taken at submission, before waiting for earlier work.
    /// An empty session is never written.
    pub fn record(&self, date_micros: i64, cues: &[Caption]) -> Result<()> {
        let payload = Value::Array(cues.iter().map(Caption::to_json).collect());
        let _guard = self.lock();
        if cues.is_empty() {
            return Ok(());
        }
        let directory = self.directory();
        fs::create_dir_all(&directory).with_context(|| {
            format!("create LiveTrans history directory {}", directory.display())
        })?;
        let path = self.session_path(date_micros);
        write_atomic(&path, &payload)
    }

    /// Numeric session ids from canonical 16-digit `*.json` filenames, newest
    /// first.  Temporary, unrelated, directory, and symlink entries are ignored.
    pub fn sessions(&self) -> Result<Vec<i64>> {
        let _guard = self.lock();
        let directory = self.directory();
        if !directory.is_dir() {
            return Ok(Vec::new());
        }
        let mut result = Vec::new();
        for entry in fs::read_dir(&directory)
            .with_context(|| format!("list LiveTrans history {}", directory.display()))?
        {
            let entry = entry?;
            if !entry.file_type()?.is_file() {
                continue;
            }
            let name = entry.file_name();
            let Some(name) = name.to_str() else {
                continue;
            };
            let Some(stem) = name.strip_suffix(".json") else {
                continue;
            };
            if stem.len() == 16
                && stem.bytes().all(|byte| byte.is_ascii_digit())
                && let Ok(id) = stem.parse::<i64>()
            {
                result.push(id);
            }
        }
        result.sort_unstable_by(|left, right| right.cmp(left));
        Ok(result)
    }

    pub fn read(&self, id: i64) -> Result<Vec<Caption>> {
        let _guard = self.lock();
        let path = self.session_path(id);
        let bytes = fs::read(&path)
            .with_context(|| format!("read LiveTrans history {}", path.display()))?;
        let value: Value = serde_json::from_slice(&bytes)
            .with_context(|| format!("decode LiveTrans history {}", path.display()))?;
        let entries = value
            .as_array()
            .with_context(|| format!("history {} must contain a JSON array", path.display()))?;
        entries
            .iter()
            .map(Caption::from_json)
            .collect::<Result<Vec<_>>>()
            .with_context(|| format!("parse LiveTrans history {}", path.display()))
    }

    pub fn delete(&self, id: i64) -> Result<()> {
        let _guard = self.lock();
        let path = self.session_path(id);
        fs::remove_file(&path)
            .with_context(|| format!("delete LiveTrans history {}", path.display()))
    }

    /// Remove only canonical session JSON and its stale temporary sibling.
    /// Unrelated notes, other config, and directories are never touched.
    pub fn clear(&self) -> Result<()> {
        let _guard = self.lock();
        let directory = self.directory();
        if !directory.is_dir() {
            return Ok(());
        }
        for entry in fs::read_dir(&directory)
            .with_context(|| format!("list LiveTrans history {}", directory.display()))?
        {
            let entry = entry?;
            if !entry.file_type()?.is_file() {
                continue;
            }
            let name = entry.file_name();
            let Some(name) = name.to_str() else {
                continue;
            };
            if is_owned_history_file(name) {
                fs::remove_file(entry.path()).with_context(|| {
                    format!("remove LiveTrans history {}", entry.path().display())
                })?;
            }
        }
        Ok(())
    }
}

fn is_owned_history_file(name: &str) -> bool {
    let stem = name
        .strip_suffix(".json.tmp")
        .or_else(|| name.strip_suffix(".json"));
    matches!(stem, Some(stem) if stem.len() == 16 && stem.bytes().all(|byte| byte.is_ascii_digit()))
}

fn write_atomic(target: &Path, value: &Value) -> Result<()> {
    let mut temp_name: OsString = target.as_os_str().to_os_string();
    temp_name.push(".tmp");
    let temp_path = PathBuf::from(temp_name);
    let written = (|| -> Result<()> {
        let mut file = fs::File::create(&temp_path)
            .with_context(|| format!("create temporary history {}", temp_path.display()))?;
        serde_json::to_writer(&mut file, value)?;
        file.flush()?;
        file.sync_all()?;
        drop(file);
        let mut last_error = None;
        for attempt in 0..5_u32 {
            match replace_file(&temp_path, target) {
                Ok(()) => return Ok(()),
                Err(error) => last_error = Some(error),
            }
            if attempt < 4 {
                std::thread::sleep(Duration::from_millis(80 * u64::from(attempt + 1)));
            }
        }
        Err(last_error
            .map(anyhow::Error::from)
            .unwrap_or_else(|| anyhow!("atomic history replacement failed")))
        .with_context(|| {
            format!(
                "replace history {} with {}",
                target.display(),
                temp_path.display()
            )
        })
    })();
    if written.is_err() {
        let _ = fs::remove_file(&temp_path);
    }
    written
}
