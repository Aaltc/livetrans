//! Read-only exact-phrase memory with the original worker's lookup contract.
//!
//! A missing, unreadable or malformed database disables only this optional
//! direct-evidence source. It never substitutes individual words and never
//! changes the one offline Opus-MT inference path.

use std::path::Path;
use std::time::{Duration, Instant};

use rusqlite::{Connection, OpenFlags};

use crate::quality::casefold;

/// Original memory lookup key: collapsed whitespace, trimmed, case-folded.
/// Unlike translation-quality normalization, terminal punctuation is retained.
pub fn memory_key(text: &str) -> String {
    casefold(&text.split_whitespace().collect::<Vec<_>>().join(" "))
}

pub struct TranslationMemory {
    connection: Option<Connection>,
    last_ms: f64,
}

impl TranslationMemory {
    pub fn open(path: impl AsRef<Path>) -> Self {
        let path = path.as_ref();
        let mut memory = Self {
            connection: None,
            last_ms: 0.0,
        };
        if !path.is_file() {
            return memory;
        }
        let Ok(connection) = Connection::open_with_flags(
            path,
            OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
        ) else {
            return memory;
        };
        if connection.busy_timeout(Duration::ZERO).is_err()
            || connection.pragma_update(None, "query_only", true).is_err()
        {
            return memory;
        }
        // SQLite opens a non-database file lazily. Probe the schema once so a
        // broken optional sidecar is reported as disabled at construction rather
        // than pretending to be a usable memory until the first lookup.
        if connection
            .query_row("SELECT count(*) FROM sqlite_master", [], |row| {
                row.get::<_, i64>(0)
            })
            .is_err()
        {
            return memory;
        }
        memory.connection = Some(connection);
        memory
    }

    pub fn is_enabled(&self) -> bool {
        self.connection.is_some()
    }

    pub fn last_ms(&self) -> f64 {
        self.last_ms
    }

    /// Exact phrase lookup bounded by `deadline` (the original uses 20 ms from
    /// the start of translation). SQLite progress interrupts long reads; a row
    /// completed only after the deadline is deliberately ignored.
    pub fn lookup(&mut self, text: &str, deadline: Instant) -> Option<String> {
        let started = Instant::now();
        let result = self.lookup_inner(text, deadline);
        self.last_ms = started.elapsed().as_secs_f64() * 1000.0;
        result
    }

    fn lookup_inner(&mut self, text: &str, deadline: Instant) -> Option<String> {
        let connection = self.connection.as_mut()?;
        connection
            .progress_handler(100, Some(move || Instant::now() > deadline))
            .ok()?;
        let key = memory_key(text);
        let result = connection
            .query_row("SELECT target FROM memory WHERE source=?", [key], |row| {
                row.get::<_, String>(0)
            })
            .ok()?;
        (Instant::now() <= deadline).then_some(result)
    }

    pub fn close(&mut self) {
        self.connection = None;
    }
}

impl std::fmt::Debug for TranslationMemory {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("TranslationMemory")
            .field("enabled", &self.is_enabled())
            .field("last_ms", &self.last_ms)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temporary_database() -> std::path::PathBuf {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock after epoch")
            .as_nanos();
        std::env::temp_dir().join(format!(
            "livetrans-memory-{}-{nonce}.sqlite",
            std::process::id()
        ))
    }

    fn database_with_phrase(path: &Path) {
        let connection = Connection::open(path).expect("create test database");
        connection
            .execute(
                "CREATE TABLE memory(source TEXT PRIMARY KEY, target TEXT)",
                [],
            )
            .expect("create memory table");
        connection
            .execute(
                "INSERT INTO memory VALUES (?,?)",
                ("break a leg", "祝你好运"),
            )
            .expect("insert phrase");
    }

    #[test]
    fn missing_and_unreadable_databases_are_disabled() {
        let missing = temporary_database();
        let mut memory = TranslationMemory::open(&missing);
        assert!(!memory.is_enabled());
        assert_eq!(
            memory.lookup("break a leg", Instant::now() + Duration::from_secs(1)),
            None
        );

        let invalid = temporary_database();
        fs::write(&invalid, b"not a sqlite database").expect("write invalid database");
        let mut memory = TranslationMemory::open(&invalid);
        assert!(!memory.is_enabled());
        assert_eq!(
            memory.lookup("break a leg", Instant::now() + Duration::from_secs(1)),
            None
        );
        let _ = fs::remove_file(invalid);
    }

    #[test]
    fn exact_phrase_only_with_original_normalization_and_deadline() {
        let path = temporary_database();
        database_with_phrase(&path);
        let mut memory = TranslationMemory::open(&path);
        assert!(memory.is_enabled());
        let found = memory.lookup("  Break A LEG ", Instant::now() + Duration::from_millis(20));
        assert_eq!(found.as_deref(), Some("祝你好运"));
        assert!(memory.last_ms() < 30.0, "lookup was {}", memory.last_ms());
        assert_eq!(
            memory.lookup(
                "I might break a leg",
                Instant::now() + Duration::from_millis(20)
            ),
            None
        );
        assert_eq!(
            memory.lookup("break a leg.", Instant::now() + Duration::from_millis(20)),
            None,
            "the exact-phrase key must retain terminal punctuation"
        );
        assert_eq!(
            memory.lookup("  Break A LEG ", Instant::now() - Duration::from_millis(1)),
            None,
            "an expired deadline cannot return even a hot row"
        );
        memory.close();
        assert!(!memory.is_enabled());
        let _ = fs::remove_file(path);
    }

    #[test]
    fn normalization_matches_the_original_trim_whitespace_casefold_contract() {
        assert_eq!(memory_key("  Break\t A\n LEG "), "break a leg");
        assert_eq!(memory_key("Straße!"), "strasse!");
        assert_eq!(memory_key("No."), "no.");
    }
}
