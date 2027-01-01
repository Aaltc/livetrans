use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

type Clock = Arc<dyn Fn() -> SystemTime + Send + Sync>;

#[derive(Debug, Default)]
struct State {
    last_write_error: Option<String>,
}

/// Serial, best-effort append-only diagnostic log.  A logging failure never
/// panics or prevents the model operation from reporting its own error; the
/// failure is retained in `last_write_error` for diagnostics.
#[derive(Clone)]
pub struct DiagnosticLogger {
    file_path: PathBuf,
    clock: Clock,
    state: Arc<Mutex<State>>,
}

impl std::fmt::Debug for DiagnosticLogger {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DiagnosticLogger")
            .field("file_path", &self.file_path)
            .finish_non_exhaustive()
    }
}

impl DiagnosticLogger {
    pub fn new(file_path: impl Into<PathBuf>) -> Self {
        Self::with_clock(file_path, Arc::new(SystemTime::now))
    }

    pub fn with_clock(file_path: impl Into<PathBuf>, clock: Clock) -> Self {
        Self {
            file_path: file_path.into(),
            clock,
            state: Arc::new(Mutex::new(State::default())),
        }
    }

    pub fn file_path(&self) -> &Path {
        &self.file_path
    }

    pub fn display_path(&self) -> String {
        self.file_path
            .components()
            .collect::<PathBuf>()
            .display()
            .to_string()
    }

    pub fn last_write_error(&self) -> Option<String> {
        self.state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .last_write_error
            .clone()
    }

    /// Format and append one entry.  `traces` is optional preformatted stack
    /// or diagnostic detail; no structured argument is ever evaluated twice.
    pub fn log(
        &self,
        category: &str,
        message: &str,
        detail: Option<&str>,
        error: Option<&str>,
        trace: Option<&str>,
    ) {
        let mut entry = format!(
            "[{}] [{}] {}\n",
            format_utc_rfc3339(self.clock.as_ref()()),
            category,
            message
        );
        if let Some(detail) = detail.map(str::trim).filter(|text| !text.is_empty()) {
            entry.push_str(detail);
            entry.push('\n');
        }
        if let Some(error) = error {
            entry.push_str("错误：");
            entry.push_str(error);
            entry.push('\n');
        }
        if let Some(trace) = trace {
            let trace = trace.trim_end();
            if !trace.is_empty() {
                entry.push_str(trace);
                entry.push('\n');
            }
        }
        let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let result = (|| -> std::io::Result<()> {
            if let Some(parent) = self.file_path.parent() {
                fs::create_dir_all(parent)?;
            }
            let mut file = OpenOptions::new()
                .create(true)
                .append(true)
                .open(&self.file_path)?;
            file.write_all(entry.as_bytes())?;
            file.flush()
        })();
        state.last_write_error = result.err().map(|error| error.to_string());
    }

    pub fn read_all(&self) -> String {
        let _state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        fs::read_to_string(&self.file_path).unwrap_or_default()
    }
}

/// UTC timestamp in the same ISO-8601 form as Dart's `toIso8601String()`.
pub fn format_utc_rfc3339(time: SystemTime) -> String {
    let duration = time.duration_since(UNIX_EPOCH).unwrap_or_default();
    let total_millis = duration.as_millis() as i64;
    let seconds = total_millis.div_euclid(1000);
    let millis = total_millis.rem_euclid(1000);
    let days = seconds.div_euclid(86_400);
    let second_of_day = seconds.rem_euclid(86_400);
    let (year, month, day) = civil_from_days(days);
    let hour = second_of_day / 3600;
    let minute = second_of_day % 3600 / 60;
    let second = second_of_day % 60;
    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}.{millis:03}Z")
}

fn civil_from_days(days_since_epoch: i64) -> (i64, i64, i64) {
    // Howard Hinnant's civil-from-days algorithm.
    let z = days_since_epoch + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let year = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = mp + if mp < 10 { 3 } else { -9 };
    (year + i64::from(month <= 2), month, day)
}

#[cfg(test)]
mod tests {
    use super::format_utc_rfc3339;
    use std::time::{Duration, UNIX_EPOCH};

    #[test]
    fn utc_timestamp_matches_iso8601_milliseconds() {
        assert_eq!(
            format_utc_rfc3339(UNIX_EPOCH + Duration::from_millis(1_735_689_600_007)),
            "2025-01-01T00:00:00.007Z"
        );
        assert_eq!(
            format_utc_rfc3339(UNIX_EPOCH + Duration::from_millis(1_735_689_600_000)),
            "2025-01-01T00:00:00.000Z"
        );
    }
}
