//! Pure Dart-compatible audio models and display helpers.
//!
//! Port of `lib/models/audio_models.dart` (plus the `AudioInputSource` labels from
//! `lib/models/audio_input_source.dart`). These types mirror the native audio ABI's
//! state and status snapshots but deliberately do not call into that ABI. The Rust
//! capture runtime keeps its own native types in `livetrans-audio`.

use std::fmt;
use std::sync::LazyLock;
use std::time::Duration;

use regex::Regex;

use crate::AudioSourcePreference;

/// Output sample rate of the normalized capture frames (16 kHz, mono, f32).
pub const AUDIO_OUTPUT_SAMPLE_RATE: u32 = 16_000;
pub const AUDIO_FRAME_FLAG_SILENCE: u32 = 0x1;
pub const AUDIO_FRAME_FLAG_PARTIAL: u32 = 0x2;
pub const AUDIO_FRAME_FLAG_DISCONTINUOUS: u32 = 0x4;
pub const AUDIO_FRAME_FLAG_START: u32 = 0x8;

static OPERATING_SYSTEM_BUILD: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?:Build\s+|10\.0\.)([0-9]+)").expect("the audio OS build regex is valid")
});

/// Native capture state (`lw_audio_state` in the Dart mirror).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AudioCaptureState {
    Uninitialized,
    Idle,
    Running,
    Paused,
    Error,
}

impl AudioCaptureState {
    pub const ALL: [Self; 5] = [
        Self::Uninitialized,
        Self::Idle,
        Self::Running,
        Self::Paused,
        Self::Error,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Self::Uninitialized => "uninitialized",
            Self::Idle => "idle",
            Self::Running => "running",
            Self::Paused => "paused",
            Self::Error => "error",
        }
    }

    pub const fn code(self) -> i32 {
        match self {
            Self::Uninitialized => 0,
            Self::Idle => 1,
            Self::Running => 2,
            Self::Paused => 3,
            Self::Error => 4,
        }
    }

    /// User-facing Chinese state name.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Uninitialized => "未初始化",
            Self::Idle => "空闲",
            Self::Running => "捕获中",
            Self::Paused => "已暂停",
            Self::Error => "错误",
        }
    }

    /// `None` or an unknown code falls back to `Uninitialized` like Dart.
    pub const fn from_code(code: Option<i32>) -> Self {
        match code {
            Some(1) => Self::Idle,
            Some(2) => Self::Running,
            Some(3) => Self::Paused,
            Some(4) => Self::Error,
            _ => Self::Uninitialized,
        }
    }
}

/// System-audio capture permission state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AudioPermissionState {
    NotRequired,
    Granted,
    Denied,
    Unknown,
}

impl AudioPermissionState {
    pub const ALL: [Self; 4] = [
        Self::NotRequired,
        Self::Granted,
        Self::Denied,
        Self::Unknown,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Self::NotRequired => "notRequired",
            Self::Granted => "granted",
            Self::Denied => "denied",
            Self::Unknown => "unknown",
        }
    }

    pub const fn code(self) -> i32 {
        match self {
            Self::NotRequired => 0,
            Self::Granted => 1,
            Self::Denied => 2,
            Self::Unknown => 3,
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::NotRequired => "无需授权",
            Self::Granted => "已授权",
            Self::Denied => "已拒绝",
            Self::Unknown => "未知",
        }
    }

    /// `None` or an unknown code falls back to `Unknown` like Dart.
    pub const fn from_code(code: Option<i32>) -> Self {
        match code {
            Some(0) => Self::NotRequired,
            Some(1) => Self::Granted,
            Some(2) => Self::Denied,
            _ => Self::Unknown,
        }
    }
}

/// Native frame delivery mode. The application's main path always pulls from a
/// ring buffer; `Callback` only mirrors native status for other consumers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AudioDeliveryMode {
    RingBuffer,
    Callback,
}

impl AudioDeliveryMode {
    pub const ALL: [Self; 2] = [Self::RingBuffer, Self::Callback];

    pub const fn name(self) -> &'static str {
        match self {
            Self::RingBuffer => "ringBuffer",
            Self::Callback => "callback",
        }
    }

    pub const fn code(self) -> i32 {
        match self {
            Self::RingBuffer => 0,
            Self::Callback => 1,
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::RingBuffer => "环形缓冲",
            Self::Callback => "帧回调",
        }
    }

    /// `None` or an unknown code falls back to `RingBuffer` like Dart.
    pub const fn from_code(code: Option<i32>) -> Self {
        match code {
            Some(1) => Self::Callback,
            _ => Self::RingBuffer,
        }
    }
}

/// Native audio library metadata (ABI, version, platform backend, library path).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AudioInfo {
    pub abi_version: u32,
    pub version: String,
    pub platform_name: String,
    pub library_path: String,
}

impl AudioInfo {
    pub fn new(
        abi_version: u32,
        version: impl Into<String>,
        platform_name: impl Into<String>,
        library_path: impl Into<String>,
    ) -> Self {
        Self {
            abi_version,
            version: version.into(),
            platform_name: platform_name.into(),
            library_path: library_path.into(),
        }
    }
}

impl fmt::Display for AudioInfo {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "AudioInfo(abi={}, version={}, platform={}, library={})",
            self.abi_version, self.version, self.platform_name, self.library_path
        )
    }
}

/// System playback output device (never a microphone/input device in Dart).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct AudioDevice {
    pub id: String,
    pub name: String,
    pub is_default: bool,
}

impl AudioDevice {
    pub fn new(id: impl Into<String>, name: impl Into<String>, is_default: bool) -> Self {
        Self {
            id: id.into(),
            name: name.into(),
            is_default,
        }
    }

    /// Interface display name: trimmed name, then trimmed id, then
    /// `未命名输出设备`.
    pub fn display_name(&self) -> String {
        let trimmed = self.name.trim();
        if !trimmed.is_empty() {
            return trimmed.to_owned();
        }
        let id_trimmed = self.id.trim();
        if id_trimmed.is_empty() {
            "未命名输出设备".to_owned()
        } else {
            id_trimmed.to_owned()
        }
    }
}

impl fmt::Display for AudioDevice {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "AudioDevice({}, {}, default={})",
            self.id, self.name, self.is_default
        )
    }
}

/// Unified PCM frame: 16 kHz, mono, float32.
#[derive(Debug, Clone, PartialEq)]
pub struct AudioFrame {
    pub samples: Vec<f32>,
    /// Usually 1600 (100 ms); a flushed remainder is shorter.
    pub sample_count: usize,
    /// Fixed to 1 by the normalized capture path.
    pub channels: u32,
    /// Fixed to 16000 by the normalized capture path.
    pub sample_rate: u32,
    /// `LW_AUDIO_FRAME_FLAG_*` bit set.
    pub flags: u32,
    /// Frame start on the captured (non-paused) timeline.
    pub timestamp: Duration,
    /// Frame index since `start()` (from 0).
    pub sequence: u64,
    /// Exact position on the 16 kHz output timeline, including ring overflows.
    pub first_sample: i64,
}

impl AudioFrame {
    pub fn new(samples: Vec<f32>) -> Self {
        Self {
            sample_count: samples.len(),
            samples,
            channels: 1,
            sample_rate: AUDIO_OUTPUT_SAMPLE_RATE,
            flags: 0,
            timestamp: Duration::ZERO,
            sequence: 0,
            first_sample: 0,
        }
    }

    pub const fn is_start(&self) -> bool {
        self.flags & AUDIO_FRAME_FLAG_START != 0
    }

    pub const fn is_discontinuous(&self) -> bool {
        self.flags & AUDIO_FRAME_FLAG_DISCONTINUOUS != 0
    }

    /// Pause/stop flushed a partial remainder frame.
    pub const fn is_partial(&self) -> bool {
        self.flags & AUDIO_FRAME_FLAG_PARTIAL != 0
    }

    /// The service derived that the whole frame is near-silent.
    pub const fn is_silence(&self) -> bool {
        self.flags & AUDIO_FRAME_FLAG_SILENCE != 0
    }

    /// Frame duration derived from `sample_count` and `sample_rate` (not from
    /// `samples.len()`), matching Dart's `Duration(microseconds: ...)`.
    pub fn duration(&self) -> Duration {
        if self.sample_rate == 0 {
            Duration::ZERO
        } else {
            let micros = (self.sample_count as f64 * 1_000_000.0 / self.sample_rate as f64).round();
            Duration::from_micros(micros.max(0.0) as u64)
        }
    }

    /// RMS over every sample in `samples` (empty frame returns 0).
    pub fn compute_rms(&self) -> f64 {
        if self.samples.is_empty() {
            return 0.0;
        }
        let sum: f64 = self
            .samples
            .iter()
            .map(|sample| f64::from(*sample) * f64::from(*sample))
            .sum();
        (sum / self.samples.len() as f64).sqrt()
    }

    /// Maximum absolute sample value (empty frame returns 0).
    pub fn compute_peak(&self) -> f64 {
        self.samples
            .iter()
            .map(|sample| f64::from(*sample).abs())
            .fold(0.0, f64::max)
    }
}

impl fmt::Display for AudioFrame {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "AudioFrame(seq={}, samples={}, ts={}ms, flags=0x{:x})",
            self.sequence,
            self.sample_count,
            self.timestamp.as_millis(),
            self.flags
        )
    }
}

/// Snapshot of one native `getStatus()` call (`lw_audio_status` semantics).
#[derive(Debug, Clone, PartialEq)]
pub struct AudioStatus {
    pub state: AudioCaptureState,
    pub initialized: bool,
    pub delivery_mode: AudioDeliveryMode,
    pub sample_rate: i32,
    pub channels: i32,
    pub sample_format: i32,
    pub is_paused: bool,
    pub is_running: bool,
    pub is_reconnecting: bool,
    pub device_change_count: i64,
    /// RMS of the most recent 100 ms output block (0 during silence/pause/reconnect).
    pub level_rms: f64,
    /// Peak of the most recent 100 ms output block.
    pub level_peak: f64,
    /// Emitted audio duration since `start()` in ms (kept after `stop()`).
    pub duration_ms: i64,
    pub samples_captured: i64,
    /// Callback-mode frame count (0 in ring-buffer mode).
    pub frames_emitted: i64,
    pub ring_buffer_samples: i64,
    pub ring_buffer_capacity: i64,
    pub input_sample_rate: i32,
    pub input_channels: i32,
    pub discontinuities: i64,
    pub dropped_input_frames: i64,
    pub dropped_samples: i64,
    /// Whether the currently captured device is the system default output.
    pub current_device_is_default: bool,
    pub has_error: bool,
    pub last_error: String,
}

impl AudioStatus {
    /// Safe snapshot used before the service is initialized.
    pub const UNINITIALIZED: Self = Self {
        state: AudioCaptureState::Uninitialized,
        initialized: false,
        delivery_mode: AudioDeliveryMode::RingBuffer,
        sample_rate: 16_000,
        channels: 1,
        sample_format: 1,
        is_paused: false,
        is_running: false,
        is_reconnecting: false,
        device_change_count: 0,
        level_rms: 0.0,
        level_peak: 0.0,
        duration_ms: 0,
        samples_captured: 0,
        frames_emitted: 0,
        ring_buffer_samples: 0,
        ring_buffer_capacity: 0,
        input_sample_rate: 0,
        input_channels: 0,
        discontinuities: 0,
        dropped_input_frames: 0,
        dropped_samples: 0,
        current_device_is_default: false,
        has_error: false,
        last_error: String::new(),
    };

    pub fn uninitialized() -> Self {
        Self::UNINITIALIZED.clone()
    }

    /// Error state that requires a reconnect.
    pub fn is_reconnecting_error(&self) -> bool {
        self.state == AudioCaptureState::Error && self.is_reconnecting
    }

    /// Capturing (running or paused).
    pub fn is_active(&self) -> bool {
        self.state == AudioCaptureState::Running || self.state == AudioCaptureState::Paused
    }

    /// Rust counterpart of Dart's named-argument `copyWith`. Each `Some` field
    /// replaces the corresponding snapshot field; `None` keeps the current one.
    pub fn copy_with(&self, patch: &AudioStatusPatch) -> Self {
        Self {
            state: patch.state.unwrap_or(self.state),
            initialized: patch.initialized.unwrap_or(self.initialized),
            delivery_mode: patch.delivery_mode.unwrap_or(self.delivery_mode),
            sample_rate: patch.sample_rate.unwrap_or(self.sample_rate),
            channels: patch.channels.unwrap_or(self.channels),
            sample_format: patch.sample_format.unwrap_or(self.sample_format),
            is_paused: patch.is_paused.unwrap_or(self.is_paused),
            is_running: patch.is_running.unwrap_or(self.is_running),
            is_reconnecting: patch.is_reconnecting.unwrap_or(self.is_reconnecting),
            device_change_count: patch
                .device_change_count
                .unwrap_or(self.device_change_count),
            level_rms: patch.level_rms.unwrap_or(self.level_rms),
            level_peak: patch.level_peak.unwrap_or(self.level_peak),
            duration_ms: patch.duration_ms.unwrap_or(self.duration_ms),
            samples_captured: patch.samples_captured.unwrap_or(self.samples_captured),
            frames_emitted: patch.frames_emitted.unwrap_or(self.frames_emitted),
            ring_buffer_samples: patch
                .ring_buffer_samples
                .unwrap_or(self.ring_buffer_samples),
            ring_buffer_capacity: patch
                .ring_buffer_capacity
                .unwrap_or(self.ring_buffer_capacity),
            input_sample_rate: patch.input_sample_rate.unwrap_or(self.input_sample_rate),
            input_channels: patch.input_channels.unwrap_or(self.input_channels),
            discontinuities: patch.discontinuities.unwrap_or(self.discontinuities),
            dropped_input_frames: patch
                .dropped_input_frames
                .unwrap_or(self.dropped_input_frames),
            dropped_samples: patch.dropped_samples.unwrap_or(self.dropped_samples),
            current_device_is_default: patch
                .current_device_is_default
                .unwrap_or(self.current_device_is_default),
            has_error: patch.has_error.unwrap_or(self.has_error),
            last_error: patch
                .last_error
                .clone()
                .unwrap_or_else(|| self.last_error.clone()),
        }
    }
}

impl Default for AudioStatus {
    fn default() -> Self {
        Self::uninitialized()
    }
}

/// Optional-field named-argument counterpart for `AudioStatus::copy_with`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct AudioStatusPatch {
    pub state: Option<AudioCaptureState>,
    pub initialized: Option<bool>,
    pub delivery_mode: Option<AudioDeliveryMode>,
    pub sample_rate: Option<i32>,
    pub channels: Option<i32>,
    pub sample_format: Option<i32>,
    pub is_paused: Option<bool>,
    pub is_running: Option<bool>,
    pub is_reconnecting: Option<bool>,
    pub device_change_count: Option<i64>,
    pub level_rms: Option<f64>,
    pub level_peak: Option<f64>,
    pub duration_ms: Option<i64>,
    pub samples_captured: Option<i64>,
    pub frames_emitted: Option<i64>,
    pub ring_buffer_samples: Option<i64>,
    pub ring_buffer_capacity: Option<i64>,
    pub input_sample_rate: Option<i32>,
    pub input_channels: Option<i32>,
    pub discontinuities: Option<i64>,
    pub dropped_input_frames: Option<i64>,
    pub dropped_samples: Option<i64>,
    pub current_device_is_default: Option<bool>,
    pub has_error: Option<bool>,
    pub last_error: Option<String>,
}

impl fmt::Display for AudioStatus {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "AudioStatus(state={}, running={}, paused={}, reconnecting={}, duration={}ms, rms={:?}, peak={:?}, dropped={}, error={})",
            self.state.name(),
            self.is_running,
            self.is_paused,
            self.is_reconnecting,
            self.duration_ms,
            self.level_rms,
            self.level_peak,
            self.dropped_samples,
            self.last_error
        )
    }
}

/// `HH:MM:SS` for a captured-duration label; negative values count as zero.
pub fn format_audio_duration(duration_ms: i64) -> String {
    let total_seconds = if duration_ms <= 0 {
        0
    } else {
        duration_ms / 1000
    };
    let hours = total_seconds / 3600;
    let minutes = (total_seconds % 3600) / 60;
    let seconds = total_seconds % 60;
    format!("{hours:02}:{minutes:02}:{seconds:02}")
}

/// Linear RMS/peak (0..1) to a one-decimal dBFS label; near-silence is `静音`.
pub fn format_audio_db(linear: f64) -> String {
    if !linear.is_finite() || linear <= 0.0000001 {
        return "静音".to_owned();
    }
    let db = 20.0 * linear.log10();
    if db < -99.9 {
        return "静音".to_owned();
    }
    format!("{db:.1} dB")
}

/// Map linear level to a 0..1 bar height with -60 dBFS as the floor and 0 dBFS
/// as the ceiling.
pub fn audio_level_to_unit(linear: f64) -> f64 {
    if !linear.is_finite() || linear <= 0.0000001 {
        return 0.0;
    }
    // 0.001 is exactly -60 dBFS; return early to avoid a tiny floating residual.
    if linear <= 0.001 {
        return 0.0;
    }
    let db = 20.0 * linear.log10();
    if db <= -60.0 {
        return 0.0;
    }
    ((db + 60.0) / 60.0).clamp(0.0, 1.0)
}

/// Map a raw `Platform.operatingSystem` value to a friendly name.
pub fn describe_audio_operating_system(operating_system: &str) -> String {
    match operating_system {
        "windows" => "Windows".to_owned(),
        "macos" => "macOS".to_owned(),
        "linux" => "Linux".to_owned(),
        other => {
            let trimmed = other.trim();
            if trimmed.is_empty() {
                "未知系统".to_owned()
            } else {
                trimmed.to_owned()
            }
        }
    }
}

/// Friendlier system name: Windows 11 reports a Windows 10 compatibility
/// version string on Dart, so builds >= 22000 are labelled Windows 11. Only
/// this label changes; callers keep the raw version string as secondary info.
pub fn describe_audio_operating_system_version(operating_system: &str, version: &str) -> String {
    if operating_system == "windows" {
        let build = OPERATING_SYSTEM_BUILD
            .captures(version)
            .and_then(|captures| captures.get(1))
            .and_then(|value| value.as_str().parse::<i64>().ok());
        if let Some(build) = build {
            if build >= 22_000 {
                return "Windows 11".to_owned();
            }
            return "Windows 10".to_owned();
        }
        return "Windows".to_owned();
    }
    describe_audio_operating_system(operating_system)
}

impl AudioSourcePreference {
    /// Chinese display label from `lib/models/audio_input_source.dart`.
    pub const fn label(self) -> &'static str {
        match self {
            Self::System => "系统音频",
            Self::Microphone => "系统麦克风",
        }
    }

    /// Dart `AudioInputSource.fromKey`: only the exact string `microphone`
    /// selects the microphone; every other value (including None) is system.
    pub fn from_key(value: Option<&str>) -> Self {
        if value == Some("microphone") {
            Self::Microphone
        } else {
            Self::System
        }
    }
}
