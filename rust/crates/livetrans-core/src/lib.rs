//! Shared first-party Rust core types for LiveTrans.
//!
//! This crate is the beginning of Wave 1: configuration, the supported model
//! inventory and diagnostics.  It deliberately contains no native inference
//! bindings and no production UI claims.

mod app_paths;
mod app_theme;
mod audio_backlog;
mod audio_models;
mod audio_timeline_buffer;
mod caption;
mod caption_height_index;
mod caption_metrics;
mod caption_post;
mod caption_scheduler;
mod caption_stream;
mod caption_timing;
mod config;
mod desktop_store;
mod diagnostics;
mod errors;
mod history;
mod live_captions;
mod model;
mod pipeline_metrics;
mod preferences;
mod realtime_models;
mod semantic_segmenter;
mod settings;
mod subtitle_buffer;
mod transcription_models;
mod translation_jobs;

pub use app_paths::{
    AUDIO_DLL_ENVIRONMENT_VARIABLE, AppPaths, AssetResolution, DllResolution, EnvironmentMap,
    MAX_ANCESTOR_DEPTH,
};
pub use app_theme::{
    ACCENT, AppColorScheme, AppTheme, CONTROL_RADIUS, DIALOG_RADIUS, FALLBACK, FAMILY,
    FOCUSED_FEEDBACK_ALPHA, HOVERED_FEEDBACK_ALPHA, PANEL_RADIUS, PRESSED_FEEDBACK_ALPHA,
    SELECTION_ALPHA, TOOLTIP_FONT_SIZE, TOOLTIP_PADDING_HORIZONTAL, TOOLTIP_PADDING_VERTICAL,
    TOOLTIP_WAIT_MS, feedback_alpha,
};
pub use audio_backlog::AudioBacklog;
pub use audio_models::{
    AUDIO_FRAME_FLAG_DISCONTINUOUS, AUDIO_FRAME_FLAG_PARTIAL, AUDIO_FRAME_FLAG_SILENCE,
    AUDIO_FRAME_FLAG_START, AUDIO_OUTPUT_SAMPLE_RATE, AudioCaptureState, AudioDeliveryMode,
    AudioDevice, AudioFrame, AudioInfo, AudioPermissionState, AudioStatus, AudioStatusPatch,
    audio_level_to_unit, describe_audio_operating_system, describe_audio_operating_system_version,
    format_audio_db, format_audio_duration,
};
pub use audio_timeline_buffer::{
    AUDIO_TIMELINE_DEFAULT_CAPACITY_SAMPLES, AUDIO_TIMELINE_SAMPLE_RATE, AudioTimelineBuffer,
    NonContiguousAppend, ms_to_samples, samples_to_ms,
};
pub use caption::{Caption, export_captions};
pub use caption_height_index::CaptionHeightIndex;
pub use caption_metrics::{
    CAPTION_BOTTOM, CAPTION_HEADER, CAPTION_LINE_HEIGHT, CAPTION_PADDING, CaptionShadow,
    CaptionWindowMetrics, caption_color_luminance, caption_text_shadows,
};
pub use caption_post::CaptionPostProcessor;
pub use caption_scheduler::{CaptionScheduleRecord, CaptionScheduler};
pub use caption_stream::{CaptionParagraphMeasurer, CaptionStream};
pub use caption_timing::{CaptionTiming, caption_boundary_after, caption_boundary_ranges};
pub use config::{CONFIG_FORMAT, CONFIG_VERSION, VersionedConfig};
pub use desktop_store::{DesktopLoadResult, DesktopStore};
pub use diagnostics::DiagnosticLogger;
pub use errors::{
    AppException, EngineException, FailureDescription, describe_failure,
    describe_unexpected_failure, describe_unknown_failure,
};
pub use history::HistoryStore;
pub use live_captions::{CaptionAsrStatus, CaptionPair, LiveCaptions, LiveCue};
pub use model::{DEFAULT_WHISPER_MODEL, WHISPER_MODELS, WhisperModelId, WhisperModelSpec};
pub use pipeline_metrics::{PIPELINE_METRICS_WINDOW, PipelineMetricSummary, PipelineMetrics};
pub use preferences::{
    AudioSourcePreference, CaptionAlign, CaptionColor, CaptionMode, DesktopPreferences,
};
pub use realtime_models::{
    RealtimeConfig, RealtimeResult, RealtimeState, RealtimeStats, TranslationStatus,
};
pub use semantic_segmenter::{SemanticSegmenter, SemanticUnit};
pub use settings::{
    AppSettings, DEFAULT_OVERLAP_SECONDS, DEFAULT_THREADS, DEFAULT_UPDATE_INTERVAL_SECONDS,
    DEFAULT_WINDOW_SECONDS, SETTINGS_SCHEMA_VERSION, SettingsLoadResult, SettingsStore,
};
pub use subtitle_buffer::{BufferedSubtitle, SubtitleBuffer, merge_subtitle_text};
pub use transcription_models::{EngineInfo, TranscriptionResult, TranscriptionSegment};
pub use translation_jobs::{
    DEFAULT_TRANSLATION_MAX_CACHE_ENTRIES, DEFAULT_TRANSLATION_MAX_PENDING, EMPTY_TRANSLATION_TEXT,
    TRANSLATION_CONTEXT_LINES, TRANSLATION_CONTEXT_TAIL_UNITS, TRANSLATION_QUEUE_FULL,
    TRANSLATION_QUEUE_FULL_DETAIL, TranslationAdmission, TranslationJob, TranslationJobLedger,
    bounded_translation_history, normalize_translation_text, translation_context_tail,
    translation_request_key,
};
