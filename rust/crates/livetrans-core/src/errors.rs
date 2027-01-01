//! User-facing error values ported from `lib/services/errors.dart`.
//!
//! Dart throws `AppException(message, detail: ...)` from application and engine
//! boundaries and passes the pair to UI through `describeFailure`. The Rust
//! core uses typed `Result` errors elsewhere; these values preserve the same
//! presentation contract for the desktop layer without changing those error
//! boundaries.

use std::fmt;

/// Application-level error: `message` is the Chinese user-facing summary and
/// `detail` keeps optional lower-level diagnostics for the smaller detail line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AppException {
    pub message: String,
    pub detail: Option<String>,
}

impl AppException {
    /// Construct the equivalent of `AppException(message)` (empty detail).
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            detail: None,
        }
    }

    /// Construct the equivalent of `AppException(message, detail: detail)`.
    pub fn with_detail(message: impl Into<String>, detail: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            detail: Some(detail.into()),
        }
    }

    /// `message` plus `：` and the trimmed detail when the detail is non-blank.
    ///
    /// Mirrors `AppException.fullMessage`: `detail?.trim()` decides both
    /// presence and emptiness, so `Some("   ")` is omitted, and the original
    /// whitespace of the detail is otherwise preserved only by trimming at the
    /// ends.
    pub fn full_message(&self) -> String {
        let extra = self.detail.as_deref().map(str::trim);
        match extra {
            Some(extra) if !extra.is_empty() => format!("{}：{extra}", self.message),
            _ => self.message.clone(),
        }
    }
}

impl fmt::Display for AppException {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.full_message())
    }
}

impl std::error::Error for AppException {}

/// Inference-engine error with the same user-facing shape as [`AppException`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineException(pub AppException);

impl EngineException {
    pub fn new(message: impl Into<String>) -> Self {
        Self(AppException::new(message))
    }

    pub fn with_detail(message: impl Into<String>, detail: impl Into<String>) -> Self {
        Self(AppException::with_detail(message, detail))
    }

    pub fn full_message(&self) -> String {
        self.0.full_message()
    }
}

impl fmt::Display for EngineException {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.full_message())
    }
}

impl std::error::Error for EngineException {}

/// The two pieces a UI shows for any failure.
///
/// Dart returns the record `(message: ..., detail: ...)`. Rust uses this
/// ordinary public struct with the same field names.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FailureDescription {
    pub message: String,
    pub detail: String,
}

impl FailureDescription {
    /// `describeFailure(error)` when the error is one of the application
    /// exception types: return its message and trimmed detail (`""` if none).
    pub fn from_app_exception(error: &AppException) -> Self {
        Self {
            message: error.message.clone(),
            detail: error
                .detail
                .as_deref()
                .map(str::trim)
                .unwrap_or("")
                .to_owned(),
        }
    }

    /// `describeFailure(error)` for an application-level exception.
    pub fn from_engine_exception(error: &EngineException) -> Self {
        Self::from_app_exception(&error.0)
    }
}

/// `describeFailure(error)` for an `AppException` (or `EngineException`).
pub fn describe_failure(error: &AppException) -> FailureDescription {
    FailureDescription::from_app_exception(error)
}

/// The fallback arm of `describeFailure` for any non-application error:
/// a fixed Chinese summary and the error's own display text as the detail.
pub fn describe_unexpected_failure(error: &dyn fmt::Display) -> FailureDescription {
    FailureDescription {
        message: "发生未预期的错误".to_owned(),
        detail: error.to_string(),
    }
}

/// Alias matching the Dart record helper's spelling for arbitrary errors.
pub fn describe_unknown_failure(error: &dyn fmt::Display) -> FailureDescription {
    describe_unexpected_failure(error)
}
