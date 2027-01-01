//! LiveTrans CPUI feasibility probe.
//!
//! This is deliberately a probe, not the production LiveTrans replacement. It exercises the
//! capabilities that the previous migration gate left unverified: the original HarmonyOS Sans
//! fonts and mixed CJK text, a custom-drawn title bar, light/dark themes, multiple UI states,
//! selectable transcript text, clipboard actions, and the transparent topmost click-through
//! floating-caption window. The same `ProbeApp` can be rendered off-screen or driven through
//! `cpui-test` without changing its UI code.

use std::path::{Path, PathBuf};
mod caption_motion;
mod caption_wrap;
mod documents;
mod model_catalog;
mod overlay_input;
mod platform;
mod service;
mod source_switch;
mod window_geometry;

use source_switch::{AudioSourceSwitch, SwitchStep};
use window_geometry::{LogicalRect, SavedRect};

use cpui::{
    Align, App, Appearance, Bitmap, Color, ColorStop, Context, FillRule, Font, FontSet, FontSpec,
    FontSystem, FontWeight, GradientShape, IconName, Key, Locale, Offscreen, Options, Painter,
    Rect, Sizing, Snapshot, Theme, Ui, Window,
};
use livetrans_core::{
    AppColorScheme, AppSettings, AppTheme, CAPTION_BOTTOM, CAPTION_HEADER, CONTROL_RADIUS, Caption,
    CaptionAsrStatus, CaptionPostProcessor, CaptionStream, CaptionWindowMetrics, DesktopStore,
    LiveCaptions, LiveCue, PANEL_RADIUS, RealtimeResult, SELECTION_ALPHA, SemanticSegmenter,
    SettingsStore, TranslationStatus, export_captions,
};
pub use livetrans_core::{
    AudioSourcePreference as AudioSource, CaptionAlign, CaptionColor, CaptionMode,
    DesktopPreferences, WhisperModelId,
};

pub const APP_VERSION: &str = env!("LIVETRANS_DESKTOP_VERSION");
pub const APP_TITLE: &str = "LiveTrans";
pub const MAIN_WIDTH: f32 = 1180.0;
pub const MAIN_HEIGHT: f32 = 760.0;
/// Initial desktop window size from the original `windows/runner/main.cpp`
/// (`Win32Window::Size(980, 710)` in logical pixels; CPUI's `Options::size` is
/// also logical). Offscreen evidence keeps the larger [`MAIN_WIDTH`] baseline.
pub const INITIAL_WINDOW_WIDTH: f32 = 980.0;
pub const INITIAL_WINDOW_HEIGHT: f32 = 710.0;
/// `win32_window.cpp::WM_GETMINMAXINFO` minimum track size (DIP, scaled there).
pub const INITIAL_WINDOW_MIN_WIDTH: f32 = 620.0;
pub const INITIAL_WINDOW_MIN_HEIGHT: f32 = 460.0;
pub const OVERLAY_WIDTH: f32 = 860.0;
pub const OVERLAY_HEIGHT: f32 = 152.0;
pub const ACCENT: u32 = 0x009b77;

/// Production-compatible settings document used by LiveTrans 1.0.0.
///
/// Set `LIVETRANS_CONFIG_PATH` for an isolated profile or automated verification. Otherwise
/// the Windows default is `%LOCALAPPDATA%\EchoSub\config\v1.0.0\settings.json`, the same file
/// already written by LiveTrans and its verified Rust settings core.
pub fn default_desktop_config_path() -> PathBuf {
    if let Some(explicit) =
        std::env::var_os("LIVETRANS_CONFIG_PATH").filter(|value| !value.is_empty())
    {
        return PathBuf::from(explicit);
    }
    let root = service::resource_root();
    if service::portable(&root) {
        return root.join("data/config/v1.0.0/settings.json");
    }
    let base = std::env::var_os("LOCALAPPDATA")
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));
    base.join("EchoSub")
        .join("config")
        .join("v1.0.0")
        .join("settings.json")
}

/// Verify the same packaged meeting pipeline as the GUI without opening an audio device.
pub fn verify_offline(model: RecognitionModel, wav: &Path) -> Result<String, String> {
    let root = service::resource_root();
    if !service::portable(&root) {
        return Err("Portable runtime not found".into());
    }
    let path = default_desktop_config_path();
    let threads = SettingsStore::new(path).load().settings.threads as u32;
    let plan = service::plan(&root, &root, model, AudioSource::System, threads)?;
    let pcm = livetrans_pipeline::read_pcm_wav(wav).map_err(|e| format!("{e:#}"))?;
    plan.run(|config| verify_session(model, config, &pcm))
        .map(|(report, _)| report)
}

fn verify_session(
    model: RecognitionModel,
    config: livetrans_live::LiveSessionConfig,
    pcm: &[f32],
) -> Result<String, String> {
    let runtime = if config.pipeline.backend == livetrans_engine::Backend::Vulkan
        && config.pipeline.cpu_asr.is_none()
    {
        "Vulkan GPU"
    } else if config.pipeline.cpu_asr.is_some() && config.streaming.ct2_meeting {
        "CT2 CPU"
    } else {
        return Err("Incomplete recognition configuration".into());
    };
    if config.silero_vad.is_none() || config.speaker.is_none() {
        return Err("Incomplete meeting configuration".into());
    }
    let mut translated = false;
    let mut text = String::new();
    let mut failure = None;
    let trace = std::env::var_os("LIVETRANS_TRACE_PIPELINE").is_some();
    let mut last_active = None;
    let clock = std::sync::OnceLock::new();
    let metrics = livetrans_live::replay_pcm(
        &config,
        pcm,
        || {
            clock.get_or_init(std::time::Instant::now);
        },
        |event| match event {
            livetrans_live::LiveEvent::Update(update) => {
                if trace && (!update.partial.is_empty() || !update.partial_translation.is_empty()) {
                    if update.partial.is_empty()
                        || update.partial_revision == 0
                        || (!update.partial_translation.is_empty() && !update.captions.is_empty())
                    {
                        failure = Some("Invalid current-line revision".into());
                    }
                    let kind = if update.partial_translation.is_empty() {
                        "draft"
                    } else if last_active.replace(update.partial_revision)
                        == Some(update.partial_revision)
                    {
                        "token"
                    } else {
                        "active"
                    };
                    if let Some(start) = clock.get() {
                        eprintln!(
                            "[{kind}] revision={} wall={} {:?} / {:?}",
                            update.partial_revision,
                            start.elapsed().as_millis(),
                            update.partial,
                            update.partial_translation
                        );
                    }
                }
                for cue in update.captions {
                    if trace && let Some(start) = clock.get() {
                        eprintln!(
                            "[subtitle] id={} end={} wall={} translated={}",
                            cue.id,
                            cue.end_ms,
                            start.elapsed().as_millis(),
                            cue.translation.is_some()
                        );
                    }
                    if let Some(message) = cue.translation_error {
                        failure = Some(message);
                    }
                    if let Some(translation) = cue.translation
                        && !translation.is_empty()
                    {
                        translated = true;
                        text.push_str(&format!("{} => {}\n", cue.source, translation));
                    }
                }
            }
            livetrans_live::LiveEvent::Error { message, .. } => failure = Some(message),
            _ => {}
        },
    )?;
    if let Some(message) = failure {
        return Err(message);
    }
    if !translated || metrics.samples_received != pcm.len() as u64 {
        return Err(format!("Incomplete replay: {metrics:?}"));
    }
    Ok(format!(
        "{APP_TITLE} {APP_VERSION} {model:?} {runtime} + Silero + CAM++ + OPUS-MT OK\n{metrics:?}\n{text}"
    ))
}

const FONT_REGULAR: &[u8] =
    include_bytes!("../../../../assets/fonts/HarmonyOS_Sans_SC_Regular.ttf");
const FONT_MEDIUM: &[u8] = include_bytes!("../../../../assets/fonts/HarmonyOS_Sans_SC_Medium.ttf");
const FONT_BOLD: &[u8] = include_bytes!("../../../../assets/fonts/HarmonyOS_Sans_SC_Bold.ttf");
const LOGO_PNG: &[u8] = include_bytes!("../../../../assets/echosub.png");
const WAVEFORM_PNG: &[u8] = include_bytes!("../../../../assets/live_waveform.png");

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Page {
    Live,
    History,
    Settings,
}

fn audio_label(source: AudioSource) -> &'static str {
    source_switch::source_label(source)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecognitionModel {
    Base,
    Large,
}

impl RecognitionModel {
    pub fn short_label(self) -> &'static str {
        match self {
            Self::Base => "Base",
            Self::Large => "Large",
        }
    }

    pub fn full_name(self) -> &'static str {
        match self {
            Self::Base => "faster-whisper-base",
            Self::Large => "faster-whisper-large-v3-turbo",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CaptionLine {
    pub source: String,
    pub translation: String,
    pub start_ms: i64,
}

impl CaptionLine {
    fn new(source: &str, translation: &str) -> Self {
        Self {
            source: source.to_owned(),
            translation: translation.to_owned(),
            start_ms: 0,
        }
    }

    fn at(mut self, start_ms: i64) -> Self {
        self.start_ms = start_ms;
        self
    }
}

/// One display row for the main transcript. The original builds these from
/// `Caption.lines(mode)` plus the live-only `start`/pending metadata; keeping
/// the small view here avoids changing exports, persistence or the overlay.
#[derive(Debug, Clone, PartialEq, Eq)]
struct LiveDisplayRow {
    segment_id: String,
    reserve_translation: bool,
    source: String,
    translation: String,
    start_ms: i64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlaybackState {
    Ready,
    Listening,
    Paused,
}

/// Engine readiness that can precede a running playback session in the
/// original `Session`. These states do not change the start/pause/stop
/// controls: they only feed the header and empty-state copy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LiveEngineState {
    Ready,
    Preparing,
    Unavailable,
}

#[derive(Debug)]
struct ProbePersistence {
    history_root: PathBuf,
    desktop: DesktopStore,
    engine: SettingsStore,
    engine_settings: AppSettings,
    desktop_writes: u64,
    engine_writes: u64,
}

/// Flattened monitor list: `(scale, bounds x/y/w/h, work area x/y/w/h)`.
type DisplaySignature = Vec<(f32, f32, f32, f32, f32, f32, f32, f32, f32)>;

/// The state used by both real CPUI windows and headless tests.
pub struct ProbeApp {
    pub page: Page,
    /// The actual LiveTrans desktop preferences persisted under `desktop`.
    pub prefs: DesktopPreferences,
    pub model: RecognitionModel,
    /// True while the separate Settings → 悬浮字幕 page is open.
    pub caption_settings_open: bool,
    pub playback: PlaybackState,
    pub captions: Vec<CaptionLine>,
    pub last_action: String,
    /// CPUI-clock deadline for the original 1.5s "copied" check mark.
    pub copy_feedback_until: Option<std::time::Duration>,
    pub overlay_requests: u32,
    pub overlay_position: Option<(f32, f32)>,
    /// The last logical rectangles CPUI reported for the main and floating
    /// windows. They become the persisted eight-integer `prefs.bounds` on
    /// close/exit, like `desktop_host.cpp::Save` did from the Win32 rects.
    window_main: Option<LogicalRect>,
    window_overlay: Option<LogicalRect>,
    window_main_scale: f32,
    window_overlay_scale: f32,
    /// False until the saved `bounds` were applied (or found absent) on a
    /// real main-window frame. Headless frames report no position and leave
    /// this pending.
    window_bounds_restored: bool,
    /// Last snapshot of the monitor list (`scale`, monitor bounds and work
    /// area). CPUI re-reads monitors when screens are connected, removed,
    /// rearranged or their work areas change; comparing the snapshot mirrors
    /// the original host's `WM_DISPLAYCHANGE` handling (re-clamp the main
    /// window, recentre the floating window, save the bounds).
    window_display: DisplaySignature,
    /// Set when a display change moved the logical overlay placement; the
    /// overlay window issues `set_window_position` on its next frame.
    overlay_needs_placement: bool,
    /// Geometry (main + optional floating window) last seen by the move/resize
    /// autosave. CPUI has no `WM_EXITSIZEMOVE` callback, so a change starts a
    /// 400 ms debounce and an unchanged geometry is persisted when it elapses.
    window_saved_geometry: Option<(LogicalRect, Option<LogicalRect>)>,
    window_save_due: Option<std::time::Instant>,
    /// Logical work areas of the monitors CPUI last reported. Used when a
    /// drag/resize settles to apply the overlay's `WM_EXITSIZEMOVE` clamp.
    window_work_areas: Vec<LogicalRect>,
    /// Off-screen tests have no native overlay window, so they can explicitly draw this branch.
    pub render_overlay: bool,
    persistence: Option<ProbePersistence>,
    service: Option<service::Service>,
    /// True while a start/pause/stop or source-switch request is in flight.
    pub service_busy: bool,
    meter: CaptureMeter,
    preload: Option<ModelLoad>,
    models: [model_catalog::Entry; 2],
    partial_translation: String,
    notice: Option<String>,
    /// Request queue and rollback state for audio source switching (Dart
    /// `Session._drainAudioSourceRequests`). Kept apart from `service_busy`,
    /// which also covers Start/Pause/Stop requests.
    source_switch: AudioSourceSwitch,
    partial: String,
    /// Shared session paragraphs (`LiveCaptions`, Dart `lib/state/live_captions.dart`):
    /// committed final rows plus the single active preview. Display and the floating
    /// overlay read state-aware text from here.
    live_captions: LiveCaptions,
    presentation: caption_motion::Presentation,
    transcript_motion: caption_motion::Transcript,
    transcript_offset: f32,
    /// Reserve the next display slot for the draft. A translation patch uses
    /// its existing (stream, caption) binding, never the newest slot.
    next_caption_id: u64,
    /// Overlay viewport state (Dart `CaptionStream`): binds the published rows and
    /// preview, keeps per-revision height measurements and selects the visible
    /// range for the floating window's scroll area. The main transcript keeps its
    /// own independent scroll position.
    overlay_stream: CaptionStream,
    overlay_scroll: caption_motion::OverlayScroll,
    overlay_drag: Option<overlay_input::Gesture>,
    overlay_revision: Option<(u64, u64, CaptionMode)>,
    // The same wrapped lines determine scroll height and painting.
    overlay_paragraphs: std::collections::HashMap<String, OverlayParagraph>,
    caption_indices: std::collections::HashMap<(u64, u64), (usize, u64)>,
    live_cues: Vec<Caption>,
    history_ids: Vec<i64>,
    history_current: Option<i64>,
    history_requested: Option<i64>,
    history_cues: Vec<Caption>,
    export_cues: Vec<Caption>,
    export_mode: CaptionMode,
    export_srt: bool,
    deleting: Option<i64>,
    exiting: bool,
    shutdown_sent: bool,
    service_closed: bool,
    /// Last engine/service failure shown above the current page.
    pub service_error: Option<String>,
    app_waker: Option<cpui::Waker>,
    tray: Option<platform::Tray>,
    tray_attempted: bool,
    hide_requested: bool,
    overlay_request: Option<bool>,
    overlay_start_pending: bool,
    /// Non-fatal problems encountered while loading or normalizing settings.
    pub persistence_warnings: Vec<String>,
    /// A save error is kept visible to the user and to diagnostics instead of being discarded.
    pub persistence_error: Option<String>,
    logo: Bitmap,
    waveform: Bitmap,
}

impl Default for ProbeApp {
    fn default() -> Self {
        Self::new()
    }
}

impl ProbeApp {
    pub fn new() -> Self {
        let captions = vec![
            CaptionLine::new("Good morning everyone.", "大家早上好。").at(0),
            CaptionLine::new(
                "Welcome to the quarterly planning meeting.",
                "欢迎参加季度规划会议。",
            )
            .at(4_200),
            CaptionLine::new(
                "Today we will review the budget and discuss our next product release.",
                "今天我们将审查预算，并讨论下一个产品发布。",
            )
            .at(9_800),
            CaptionLine::new(
                "Please share your questions at the end.",
                "请在最后分享您的问题。",
            )
            .at(17_600),
        ];
        Self {
            page: Page::Live,
            prefs: DesktopPreferences {
                overlay_enabled: false,
                ..DesktopPreferences::default()
            },
            model: RecognitionModel::Large,
            caption_settings_open: false,
            playback: PlaybackState::Ready,
            captions,
            last_action: "等待操作".to_owned(),
            copy_feedback_until: None,
            overlay_requests: 0,
            overlay_position: None,
            window_main: None,
            window_overlay: None,
            window_main_scale: 1.0,
            window_overlay_scale: 1.0,
            window_bounds_restored: false,
            window_display: Vec::new(),
            overlay_needs_placement: false,
            window_saved_geometry: None,
            window_save_due: None,
            window_work_areas: Vec::new(),
            render_overlay: false,
            persistence: None,
            service: None,
            service_busy: false,
            preload: None,
            meter: CaptureMeter::default(),
            models: Default::default(),
            partial_translation: String::new(),
            notice: None,
            source_switch: AudioSourceSwitch::new(AudioSource::System),
            partial: String::new(),
            live_captions: LiveCaptions::new(),
            presentation: Default::default(),
            transcript_motion: Default::default(),
            transcript_offset: 0.,
            next_caption_id: 1,
            overlay_stream: CaptionStream::new(),
            overlay_scroll: Default::default(),
            overlay_drag: None,
            overlay_revision: None,
            overlay_paragraphs: Default::default(),
            caption_indices: std::collections::HashMap::new(),
            live_cues: Vec::new(),
            history_ids: Vec::new(),
            history_current: None,
            history_requested: None,
            history_cues: Vec::new(),
            export_cues: Vec::new(),
            export_mode: CaptionMode::Both,
            export_srt: false,
            deleting: None,
            exiting: false,
            shutdown_sent: false,
            service_closed: false,
            service_error: None,
            app_waker: None,
            tray: None,
            tray_attempted: false,
            hide_requested: false,
            overlay_request: None,
            overlay_start_pending: false,
            persistence_warnings: Vec::new(),
            persistence_error: None,
            logo: Bitmap::from_png(LOGO_PNG).expect("embedded LiveTrans logo is a valid PNG"),
            waveform: Bitmap::from_png(WAVEFORM_PNG)
                .expect("embedded LiveTrans waveform is a valid PNG"),
        }
    }

    /// Open the CPUI shell against the same versioned settings document as LiveTrans 1.0.0.
    ///
    /// The shell starts without demo captions. The real inference/audio services have their own
    /// verified Rust boundaries and are wired into this shell incrementally; settings, model
    /// choice and overlay appearance already use the production-compatible persistence format.
    pub fn open_desktop_config(path: impl Into<PathBuf>) -> Self {
        let path = path.into();
        let desktop = DesktopStore::new(path.clone());
        let history_root = documents::history_root(&path);
        let engine = SettingsStore::new(path);
        let desktop_load = desktop.load();
        let engine_load = engine.load();
        let normalized = desktop_load.needs_rewrite || engine_load.needs_rewrite;
        let mut app = Self::new();
        app.prefs = desktop_load.preferences;
        app.overlay_start_pending = app.prefs.overlay_enabled;
        app.source_switch = AudioSourceSwitch::new(app.prefs.audio_source);
        app.model = match engine_load.settings.selected_model_id {
            WhisperModelId::Base => RecognitionModel::Base,
            WhisperModelId::Ultra => RecognitionModel::Large,
        };
        app.clear_live_state();
        app.last_action = "等待操作".to_owned();
        if let Some(warning) = &desktop_load.warning {
            app.persistence_warnings.push(warning.clone());
        }
        if let Some(warning) = &engine_load.warning {
            app.persistence_warnings.push(warning.clone());
        }
        let mut persistence = ProbePersistence {
            history_root,
            desktop,
            engine,
            engine_settings: engine_load.settings,
            desktop_writes: 0,
            engine_writes: 0,
        };
        // Neither store should silently replace malformed/legacy fields in memory only.
        // Normalize them on disk using the same atomic writer as all later edits.
        let mut initial_error = None;
        if desktop_load.needs_rewrite {
            match persistence.desktop.save(&app.prefs) {
                Ok(()) => persistence.desktop_writes += 1,
                Err(error) => initial_error = Some(("桌面设置", error)),
            }
        }
        if engine_load.needs_rewrite {
            match persistence.engine.save(&persistence.engine_settings) {
                Ok(()) => persistence.engine_writes += 1,
                Err(error) if initial_error.is_none() => initial_error = Some(("识别设置", error)),
                Err(_) => {}
            }
        }
        app.persistence = Some(persistence);
        if let Some((section, error)) = initial_error {
            app.record_persistence_error(section, &error);
        }
        if normalized && app.persistence_error.is_none() {
            app.last_action = "本地设置已载入（已按 LiveTrans v1.0.0 规范化并保存）".to_owned();
        }
        app
    }

    /// Number of successful writes to the desktop and engine sections of the config file.
    /// `None` for the original headless/demo probe (which deliberately has no persistence).
    pub fn persistence_writes(&self) -> Option<(u64, u64)> {
        self.persistence
            .as_ref()
            .map(|p| (p.desktop_writes, p.engine_writes))
    }

    fn record_persistence_error(&mut self, section: &str, error: &impl std::fmt::Display) {
        let detail = format!("{section}保存失败：{error:#}");
        self.persistence_error = Some(detail.clone());
        self.service_error = Some(detail.clone());
        self.last_action = format!("{}（{detail}）", self.last_action);
    }

    fn persist_desktop(&mut self) {
        let prefs = self.prefs.clone();
        let result = self
            .persistence
            .as_mut()
            .map(|p| match p.desktop.save(&prefs) {
                Ok(()) => {
                    p.desktop_writes += 1;
                    Ok(())
                }
                Err(error) => Err(error),
            });
        if let Some(Err(error)) = result {
            self.record_persistence_error("桌面设置", &error);
        }
    }

    fn select_model(&mut self, model: RecognitionModel) {
        if self.service.is_some() && (self.service_busy || self.playback != PlaybackState::Ready) {
            return;
        }
        let previous = self.model;
        self.model = model;
        self.last_action = format!("识别模型：{}", model.full_name());
        let result = self.persistence.as_mut().map(|p| {
            let id = match model {
                RecognitionModel::Base => WhisperModelId::Base,
                RecognitionModel::Large => WhisperModelId::Ultra,
            };
            p.engine_settings.selected_model_id = id;
            match p.engine.save(&p.engine_settings) {
                Ok(()) => {
                    p.engine_writes += 1;
                    Ok(())
                }
                Err(error) => Err(error),
            }
        });
        if let Some(Err(error)) = result {
            self.model = previous;
            let id = self.selected_model();
            if let Some(p) = &mut self.persistence {
                p.engine_settings.selected_model_id = id;
            }
            self.record_persistence_error("识别设置", &error);
        } else if previous != self.model {
            self.release_model();
            if let Some(waker) = &self.app_waker {
                waker.wake();
            }
        }
    }

    /// Matches LiveTrans `Preferences.theme`: 0 follows the system, 1 is light
    /// and 2 is dark.  CPUI itself understands all three appearances.
    pub fn appearance(&self) -> Appearance {
        match self.prefs.theme {
            1 => Appearance::Light,
            2 => Appearance::Dark,
            _ => Appearance::System,
        }
    }

    /// `Session.status == '异常'` and `live.isStarting` from the original.
    /// Paused/listening still win over these states for the empty-state title.
    fn live_engine_state(&self) -> LiveEngineState {
        if self.selected_model_busy() || self.preload.as_ref().is_some_and(|p| p.result.is_none()) {
            LiveEngineState::Preparing
        } else if self.service_error.is_some() || self.model_issue().is_some() {
            LiveEngineState::Unavailable
        } else if self.service_busy && self.playback == PlaybackState::Ready {
            LiveEngineState::Preparing
        } else {
            LiveEngineState::Ready
        }
    }

    /// The demo probe can always start its simulated session. The real
    /// desktop path receives the recorder only after its service is spawned.
    fn can_record(&self) -> bool {
        self.persistence.is_none() || self.service.is_some() && self.model_issue().is_none()
    }

    pub fn selected_model(&self) -> WhisperModelId {
        match self.model {
            RecognitionModel::Base => WhisperModelId::Base,
            RecognitionModel::Large => WhisperModelId::Ultra,
        }
    }

    pub fn transcript(&self) -> String {
        let mut out = String::new();
        for (i, line) in self.captions.iter().enumerate() {
            if i != 0 {
                out.push('\n');
            }
            out.push_str(&line.source);
            out.push('\n');
            out.push_str(&line.translation);
        }
        out
    }

    pub fn overlay_window() -> Window {
        Window::named("livetrans-floating-captions")
    }

    pub fn switch_page(&mut self, page: Page) {
        if self.page == Page::History && page != Page::History {
            self.history_current = None;
            self.history_requested = None;
            self.history_cues.clear();
        }
        if self.page != page {
            self.copy_feedback_until = None;
        }
        self.page = page;
        if let Some(service) = &self.service {
            service.set_meter_visible(page == Page::Live);
        }
        self.last_action = format!("切换到页面：{}", page_name(page));
        if matches!(page, Page::History | Page::Settings)
            && let Some(service) = &self.service
            && let Err(error) = service.send(service::Command::ListHistory)
        {
            self.last_action = error;
        }
    }

    pub fn copy_transcript(&mut self, ui: &mut Ui<'_>) -> bool {
        if self.captions.is_empty() && self.partial.is_empty() {
            self.last_action = "没有可复制的字幕".to_owned();
            return false;
        }
        if self.persistence.is_some() {
            let mut cues = self.live_cues.clone();
            if !self.partial.is_empty() {
                cues.push(Caption::new(
                    0,
                    0,
                    &self.partial,
                    "en",
                    &self.partial_translation,
                ));
            }
            let text = export_captions(&cues, self.prefs.mode, false);
            if text.is_empty() {
                self.last_action = "当前没有可复制的内容".into();
                return false;
            }
            ui.copy_text(text);
        } else {
            ui.copy_text(self.transcript());
        }
        self.last_action = format!("已复制 {} 条字幕（中英双语）", self.captions.len());
        self.copy_feedback_until = Some(ui.elapsed() + std::time::Duration::from_millis(1500));
        true
    }

    fn copy_feedback_active(&self, now: std::time::Duration) -> bool {
        self.copy_feedback_until.is_some_and(|until| now < until)
    }

    pub fn clear_captions(&mut self) {
        self.clear_live_state();
        if self.service.is_none() {
            self.playback = PlaybackState::Ready;
        }
        self.last_action = "已清空当前字幕".to_owned();
    }

    /// Drop all session paragraphs and the pending preview in every view. The
    /// demo rows in `new()` are also cleared; `open_desktop_config` starts
    /// without demo rows and the live start path resets before capture begins.
    fn clear_live_state(&mut self) {
        self.live_cues.clear();
        self.captions.clear();
        self.caption_indices.clear();
        self.partial.clear();
        self.partial_translation.clear();
        self.live_captions.reset();
        self.presentation = Default::default();
        self.transcript_motion = Default::default();
        self.transcript_offset = 0.;
        self.next_caption_id = 1;
        self.overlay_stream = CaptionStream::new();
        self.overlay_scroll = Default::default();
        self.overlay_revision = None;
        self.overlay_paragraphs.clear();
    }

    /// Restore the persisted main-window placement on the first frame that
    /// reports a real position, then remember the logical geometry CPUI
    /// reports for the save path. The physical-pixel `bounds` format stays
    /// compatible with LiveTrans 1.0.0: CPUI's logical units are divided by or
    /// multiplied with the monitor scale factor. Sizes are capped and the
    /// top-left corner clamped to the monitor work area, matching the original
    /// `desktop_host.cpp::Restore`.
    fn restore_and_track_window(&mut self, ui: &mut Ui<'_>) {
        if self.persistence.is_none() {
            return;
        }
        let (width, height) = ui.window_size();
        let Some((x, y)) = ui.window_position() else {
            return;
        };
        let monitor = ui.window_monitor();
        let scale = monitor
            .map_or_else(|| ui.scale_factor(), |monitor| monitor.scale)
            .max(f32::MIN_POSITIVE);
        if !self.window_bounds_restored {
            #[cfg(windows)]
            platform::install_taskbar_icon();
            if let Some(saved) = window_geometry::parse_bounds(&self.prefs.bounds) {
                if let Some(monitor) = monitor {
                    let area = monitor.work_area;
                    let work = LogicalRect::new(area.x, area.y, area.w, area.h);
                    let current = LogicalRect::new(x, y, width, height);
                    let target = window_geometry::restore_main(saved[0], scale, work, current);
                    if (target.x - x).abs() > 0.5 || (target.y - y).abs() > 0.5 {
                        ui.set_window_position(target.x, target.y);
                    }
                    if (target.w - width).abs() > 0.5 || (target.h - height).abs() > 0.5 {
                        ui.set_window_size(target.w, target.h);
                    }
                    if self.overlay_position.is_none() {
                        self.overlay_position = Some(window_geometry::overlay_position(
                            saved[1],
                            scale,
                            work,
                            overlay_size(&self.prefs),
                        ));
                    }
                    self.window_bounds_restored = true;
                }
            } else {
                self.window_bounds_restored = true;
            }
        }
        let current = LogicalRect::new(x, y, width, height);
        // `desktop_host.cpp` handles WM_DISPLAYCHANGE by calling Restore with
        // an empty bounds list: the main window keeps its current geometry and
        // is only re-clamped to its monitor's new work area, while the overlay
        // returns to bottom-centre (still 48 DIP above the bottom edge) and
        // the result is saved. The saved `bounds` are deliberately not
        // re-applied here. Use the monitor snapshot so a rearrangement of any
        // screen is noticed, like the global WM_DISPLAYCHANGE message.
        let signature: DisplaySignature = ui
            .monitors()
            .iter()
            .map(|monitor| {
                let bounds = monitor.bounds;
                let area = monitor.work_area;
                (
                    monitor.scale,
                    bounds.x,
                    bounds.y,
                    bounds.w,
                    bounds.h,
                    area.x,
                    area.y,
                    area.w,
                    area.h,
                )
            })
            .collect();
        self.window_work_areas = ui
            .monitors()
            .iter()
            .map(|monitor| {
                let area = monitor.work_area;
                LogicalRect::new(area.x, area.y, area.w, area.h)
            })
            .collect();
        let display_changed = !self.window_display.is_empty() && self.window_display != signature;
        self.window_display = signature;
        if self.window_bounds_restored
            && display_changed
            && let Some(monitor) = monitor
        {
            let area = monitor.work_area;
            let work = LogicalRect::new(area.x, area.y, area.w, area.h);
            let target = self.apply_display_change(current, scale, work);
            if (target.x - x).abs() > 0.5 || (target.y - y).abs() > 0.5 {
                ui.set_window_position(target.x, target.y);
            }
            if (target.w - width).abs() > 0.5 || (target.h - height).abs() > 0.5 {
                ui.set_window_size(target.w, target.h);
            }
            self.capture_window_bounds();
            if let Some(main) = self.window_main {
                self.window_saved_geometry = Some((main, self.window_overlay));
            }
            self.window_save_due = None;
            return;
        }
        self.window_main = Some(current);
        self.window_main_scale = scale;
        if self.advance_window_bounds_autosave(std::time::Instant::now()) {
            ui.request_repaint_after(std::time::Duration::from_millis(400));
        }
    }

    /// `desktop_host.cpp` saves the bounds in `WM_EXITSIZEMOVE` for the main
    /// window and the floating window. CPUI reports geometry but has no
    /// end-of-move notification, so schedule a save once the reported geometry
    /// has stayed unchanged for 400 ms. Changed geometry restarts the delay;
    /// the very first observed geometry only establishes the baseline (the
    /// original host did not save merely because the window appeared). Returns
    /// true when the caller should request a repaint at that deadline.
    fn advance_window_bounds_autosave(&mut self, now: std::time::Instant) -> bool {
        if self.persistence.is_none() {
            return false;
        }
        let Some(main) = self.window_main else {
            return false;
        };
        let geometry = (main, self.window_overlay);
        if self.window_saved_geometry.is_none() {
            self.window_saved_geometry = Some(geometry);
            return false;
        }
        if self.window_saved_geometry != Some(geometry) {
            self.window_saved_geometry = Some(geometry);
            self.window_save_due = Some(now + std::time::Duration::from_millis(400));
            return true;
        }
        if self.window_save_due.is_some_and(|due| now >= due) {
            self.window_save_due = None;
            // `OverlayProc` handles `WM_EXITSIZEMOVE` by running OverlayLayout
            // (size cap + position clamp inside the nearest monitor's work
            // area) before `Save()`. CPUI's overlay size is derived from the
            // saved caption preferences each frame, so only the position clamp
            // remains to apply here.
            self.settle_overlay_bounds();
            self.capture_window_bounds();
        }
        false
    }

    fn settle_overlay_bounds(&mut self) {
        let Some(overlay) = self.window_overlay else {
            return;
        };
        let Some(work) = window_geometry::work_area_for(overlay, &self.window_work_areas) else {
            return;
        };
        let settled = window_geometry::clamp_overlay(overlay, work);
        if settled == overlay {
            return;
        }
        self.window_overlay = Some(settled);
        self.overlay_position = Some((settled.x, settled.y));
        self.overlay_needs_placement = true;
        if let Some(main) = self.window_main {
            self.window_saved_geometry = Some((main, Some(settled)));
        }
    }

    /// The `WM_DISPLAYCHANGE` result for the given current main rectangle:
    /// clamp it (keeping its size when possible) to `work`, move an existing
    /// overlay to the bottom-centre default for its current size, and remember
    /// the new position so the overlay frame and the next save pick it up.
    fn apply_display_change(
        &mut self,
        current: LogicalRect,
        scale: f32,
        work: LogicalRect,
    ) -> LogicalRect {
        let empty = SavedRect {
            x: 0,
            y: 0,
            w: 0,
            h: 0,
        };
        let target = window_geometry::restore_main(empty, scale, work, current);
        let (overlay_width, overlay_height) = self
            .window_overlay
            .map_or_else(|| overlay_size(&self.prefs), |rect| (rect.w, rect.h));
        let (overlay_x, overlay_y) =
            window_geometry::overlay_position(empty, scale, work, (overlay_width, overlay_height));
        self.overlay_position = Some((overlay_x, overlay_y));
        if self.window_overlay.is_some() {
            self.window_overlay = Some(LogicalRect::new(
                overlay_x,
                overlay_y,
                overlay_width,
                overlay_height,
            ));
            self.overlay_needs_placement = true;
        }
        self.window_main = Some(target);
        self.window_main_scale = scale;
        target
    }

    /// Mirror `desktop_host.cpp::Save`: write `[main x,y,w,h, overlay x,y,w,h]`
    /// in physical pixels and persist only when the value changed. A hidden or
    /// not-yet-created overlay keeps its previous four stored integers.
    fn capture_window_bounds(&mut self) {
        if self.persistence.is_none() {
            return;
        }
        let Some(main) = self.window_main else {
            return;
        };
        let main = window_geometry::to_saved(main, self.window_main_scale);
        let overlay = match self.window_overlay {
            Some(rect) => window_geometry::to_saved(rect, self.window_overlay_scale),
            None => match window_geometry::parse_bounds(&self.prefs.bounds) {
                Some([_, saved]) => saved,
                None => SavedRect {
                    x: 0,
                    y: 0,
                    w: 0,
                    h: 0,
                },
            },
        };
        let bounds = window_geometry::encode_bounds(main, overlay);
        if self.prefs.bounds != bounds {
            self.prefs.bounds = bounds;
            self.persist_desktop();
        }
    }

    fn set_theme_mode(&mut self, ui: &mut Ui<'_>, theme_mode: i32, label: &str) {
        self.prefs.theme = theme_mode;
        ui.set_appearance(self.appearance());
        self.last_action = format!("应用主题：{label}");
        self.persist_desktop();
    }

    fn set_audio_source(&mut self, source: AudioSource) {
        if self.service.is_some() {
            let switching = self.source_switch.is_switching();
            if self.service_busy && !switching {
                return;
            }
            if self.playback != PlaybackState::Ready || switching {
                // Dart `Session.setAudioSource` updates the preference
                // optimistically and queues the latest request. A newer
                // selection while a switch is in flight must not be rejected.
                self.prefs.audio_source = source;
                let step = self.source_switch.select(source);
                self.apply_source_switch(step);
                self.service_busy = self.source_switch.is_switching();
                return;
            }
        }
        self.prefs.audio_source = source;
        self.last_action = format!("音频源：{}", audio_label(source));
        self.persist_desktop();
    }

    /// Carry out one transition of [`AudioSourceSwitch`]: persist a preference,
    /// show its status message and send a source request to the live worker.
    /// The caller sets `service_busy` from `source_switch.is_switching()`.
    fn apply_source_switch(&mut self, step: SwitchStep) {
        let had_preference = step.preference.is_some();
        if let Some(preference) = step.preference {
            self.prefs.audio_source = preference;
        }
        if let Some(message) = step.message {
            self.last_action = message;
        }
        if let Some(source) = step.send {
            let mapped = match source {
                AudioSource::System => livetrans_audio::AudioSource::System,
                AudioSource::Microphone => livetrans_audio::AudioSource::Microphone,
            };
            let result = self
                .service
                .as_ref()
                .map(|service| service.send(service::Command::Source(mapped)));
            match result {
                Some(Ok(())) => {}
                Some(Err(error)) => {
                    self.last_action = error;
                    self.source_switch.abort();
                }
                None => self.source_switch.abort(),
            }
        }
        if had_preference {
            self.persist_desktop();
        }
    }

    pub fn request_overlay(&mut self, ui: &mut Ui<'_>) {
        if ui.is_window_open(Self::overlay_window()) {
            self.last_action = "悬浮字幕预览已打开；请在预览窗口内关闭".to_owned();
            return;
        }
        let mut options = overlay_options_for(self.appearance(), 14.0);
        if let Some((x, y)) = self.overlay_position {
            options = options.position(x, y);
        } else if let Some(monitor) = ui.window_monitor() {
            let area = monitor.work_area;
            let (overlay_width, overlay_height) = overlay_size(&self.prefs);
            let x = area.x + ((area.w - overlay_width) / 2.0).max(0.0);
            let y = area.y + (area.h - overlay_height - 48.0).max(0.0);
            options = options.position(x, y);
            self.overlay_position = Some((x, y));
        }
        self.overlay_scroll = Default::default();
        ui.open_window(Self::overlay_window(), options);
        self.overlay_requests += 1;
        self.last_action = "已请求打开透明置顶悬浮字幕".to_owned();
    }

    fn title_bar(&mut self, ui: &mut Ui<'_>, theme: &Theme) {
        let (window_width, window_height) = ui.window_size();
        let header = workspace_header_metrics(window_width, window_height);
        ui.row()
            .w_fill()
            .h(header.header_height)
            .pl(header.left_padding)
            .pr(header.right_padding)
            .gap(2)
            .items_center()
            .bg(theme.surface)
            .border(1, theme.border)
            .drag_window()
            .children(|ui| {
                ui.image(&self.logo)
                    .size(header.logo_size, header.logo_size);
                if header.title_visible {
                    ui.text(APP_TITLE)
                        .font_weight(FontWeight(700))
                        .text_size(18)
                        .letter_spacing(-0.45);
                    ui.column().w(14).h(1);
                }
                for (page, label, tooltip, icon) in [
                    (Page::Live, "实时字幕", "实时字幕", IconName::MessageSquare),
                    (Page::History, "历史", "历史记录", IconName::History),
                    (Page::Settings, "设置", "设置", IconName::Settings),
                ] {
                    self.workspace_tab(ui, theme, page, label, tooltip, icon, &header);
                }
                ui.spacer();
                let (button_width, button_height) = window_button_metrics(&header);
                let (button_size, hover_fill) = ((button_width, button_height), theme.muted);
                let minimize =
                    window_button(ui, "最小化", IconName::Minus, button_size, hover_fill);
                if minimize.clicked()
                    || ui.key_pressed_on(&minimize, Key::Enter)
                    || ui.key_pressed_on(&minimize, Key::Space)
                {
                    ui.minimize_window();
                }
                let maximized = ui.window_maximized();
                let (max_tip, max_icon) = if maximized {
                    ("还原", IconName::Shrink)
                } else {
                    ("最大化", IconName::Expand)
                };
                let maximize = window_button(ui, max_tip, max_icon, button_size, hover_fill);
                if maximize.clicked()
                    || ui.key_pressed_on(&maximize, Key::Enter)
                    || ui.key_pressed_on(&maximize, Key::Space)
                {
                    ui.set_window_maximized(!maximized);
                }
                let close = window_button(
                    ui,
                    "关闭窗口",
                    IconName::Close,
                    button_size,
                    theme.danger.alpha(0.18),
                );
                if close.clicked()
                    || ui.key_pressed_on(&close, Key::Enter)
                    || ui.key_pressed_on(&close, Key::Space)
                {
                    if self.persistence.is_some() {
                        ui.request_close();
                    } else {
                        ui.quit();
                    }
                }
            });
    }

    /// A `workspace_header.dart` tab. CPUI's built-in buttons are too tall and
    /// rounded to reproduce Flutter's flat title-bar tabs, so the tab is a
    /// focusable, labelled canvas: it keeps the `Button` accessibility role
    /// and Enter/Space activation while drawing the same 14 px label,
    /// top-to-bottom accent wash, 2 px bottom indicator and optional icon.
    #[allow(clippy::too_many_arguments)]
    fn workspace_tab(
        &mut self,
        ui: &mut Ui<'_>,
        theme: &Theme,
        page: Page,
        label: &str,
        tooltip: &str,
        icon: IconName,
        header: &WorkspaceHeaderMetrics,
    ) {
        let active = self.page == page;
        let font = Font::ui(14.0).weight(FontWeight(if active { 500 } else { 400 }));
        let text_width = ui.font_system().measure(font, label);
        let icon_size = if page == Page::Settings { 18.0 } else { 19.0 };
        let content_width = text_width
            + if header.tab_icons_visible {
                icon_size + 8.0
            } else {
                0.0
            };
        let width = content_width + header.tab_padding * 2.0;
        let color = if active {
            theme.accent
        } else {
            theme.muted_foreground
        };
        let text_top = (header.header_height - 18.0) / 2.0;
        let tab = ui
            .canvas(width, header.header_height)
            .focusable()
            .keys(&[Key::Enter, Key::Space])
            .aria_role(cpui::accesskit::Role::Button)
            .aria_label(label)
            .paint(move |p| {
                let (canvas_width, canvas_height) = p.size();
                if active {
                    let fade = [
                        ColorStop::new(theme.accent.alpha(0.0), 0.0),
                        ColorStop::new(theme.accent.alpha(0.085), 1.0),
                    ];
                    p.fill_gradient(
                        Rect::new(0.0, 0.0, canvas_width, canvas_height),
                        0.0,
                        GradientShape::Linear(180.0),
                        &fade,
                    );
                    p.rect(
                        Rect::new(0.0, canvas_height - 2.0, canvas_width, 2.0),
                        theme.accent,
                    );
                }
                let mut x = (canvas_width - content_width) / 2.0;
                if header.tab_icons_visible {
                    p.icon(
                        icon,
                        Rect::new(x, (canvas_height - icon_size) / 2.0, icon_size, icon_size),
                        color,
                    );
                    x += icon_size + 8.0;
                }
                p.text(font, (x, text_top), label, color);
            });
        ui.tooltip(&tab, tooltip);
        if tab.clicked()
            || ui.key_pressed_on(&tab, Key::Enter)
            || ui.key_pressed_on(&tab, Key::Space)
        {
            self.switch_page(page);
        }
    }

    fn live_page(&mut self, ui: &mut Ui<'_>, theme: &Theme) {
        // The main reading surface and the floating overlay read the same
        // `LiveCaptions` state: published rows plus the single active preview.
        // Demo rows (and callers that never ran a session) fall back to the
        // legacy `CaptionLine` list so the seeded screens keep rendering.
        let live_display = self.live_display_rows();
        let frame_time = std::time::Instant::now();
        let desktop = self.persistence.is_some();
        let short = desktop && ui.window_size().1 < 590.;
        let roomy = !desktop || ui.window_size().1 >= 520.;
        let panel = ui.column().w_fill();
        let panel = if desktop {
            panel
                .h_fill()
                .px(if short { 12 } else { 18 })
                .py(if short { 6 } else { 12 })
                .gap(6)
        } else {
            panel.min_h(455).p(24).gap(16)
        };
        panel
            .rounded(12)
            .bg(theme.surface)
            .border(1, theme.border)
            .shadow(18.0, 4.0, theme.shadow)
            .children(|ui| {
                ui.row().w_fill().items_center().gap(8).children(|ui| {
                    if desktop {
                        self.live_status(ui);
                    } else {
                        ui.column().w(8).h(1);
                        let engine = self.live_engine_state();
                        let status = match self.playback {
                            PlaybackState::Ready => match engine {
                                LiveEngineState::Ready => "● 已就绪 · 等待开始",
                                LiveEngineState::Preparing => "● 正在准备识别",
                                LiveEngineState::Unavailable => "● 识别暂不可用",
                            },
                            PlaybackState::Listening => "● 正在聆听",
                            PlaybackState::Paused => "● 识别已暂停",
                        };
                        ui.text(status)
                            .font_weight(FontWeight(600))
                            .text_color(theme.accent)
                            .text_size(13);
                        ui.text("Vulkan GPU / CTranslate2 CPU")
                            .muted()
                            .text_size(12);
                    }
                    ui.spacer();
                    let copy_feedback = self.copy_feedback_active(ui.elapsed());
                    let copy_disabled = self.captions.is_empty() && self.partial.is_empty();
                    let copy_clicked = if copy_feedback {
                        let mut theme = ui.theme();
                        theme.foreground = theme.accent;
                        ui.with_theme(theme, |ui| {
                            ui.button("复制字幕")
                                .disabled(copy_disabled)
                                .icon(IconName::Check)
                                .large()
                                .ghost()
                                .icon_only()
                                .tooltip("复制字幕")
                                .clicked()
                        })
                    } else {
                        ui.button("复制字幕")
                            .disabled(copy_disabled)
                            .icon(IconName::Copy)
                            .large()
                            .ghost()
                            .icon_only()
                            .tooltip("复制字幕")
                            .clicked()
                    };
                    if copy_clicked {
                        self.copy_transcript(ui);
                    }
                    if ui
                        .button("导出字幕")
                        .disabled(self.persistence.is_some() && self.live_cues.is_empty())
                        .icon(IconName::Download)
                        .large()
                        .ghost()
                        .icon_only()
                        .tooltip("导出字幕")
                        .clicked()
                    {
                        self.open_export(ui, self.live_cues.clone(), self.prefs.mode);
                    }
                    if ui
                        .button("清空字幕")
                        .disabled(self.captions.is_empty() && self.partial.is_empty())
                        .icon(IconName::Trash)
                        .large()
                        .ghost()
                        .icon_only()
                        .tooltip("清空字幕")
                        .clicked()
                    {
                        ui.open_dialog("clear-live");
                    }
                });

                ui.separator();

                if live_display.is_empty() {
                    self.transcript_motion = Default::default();
                    self.transcript_offset = 0.;
                    let (empty_title, empty_hint) = live_empty_state_copy(
                        self.playback,
                        self.prefs.audio_source,
                        self.live_engine_state(),
                        self.can_record(),
                    );
                    ui.column()
                        .w_fill()
                        .h(if desktop { Sizing::FILL } else { 320.into() })
                        .items_center()
                        .justify_center()
                        .children(|ui| {
                            if roomy {
                                ui.image(&self.waveform).size(328, 144);
                            } else {
                                ui.image(&self.waveform).size(216, 86);
                            }
                            ui.column()
                                .w_fill()
                                .items_center()
                                .pt(if roomy { 14 } else { 6 })
                                .gap(10)
                                .children(|ui| {
                                    ui.text(empty_title)
                                        .font_weight(FontWeight(500))
                                        .text_color(theme.foreground)
                                        .text_size(18);
                                    if let Some(empty_hint) = empty_hint {
                                        ui.text(empty_hint)
                                            .text_color(theme.muted_foreground)
                                            .text_size(13);
                                    }
                                });
                        });
                } else {
                    let window_width = ui.window_size().0;
                    let compact = window_width < 720.0;
                    let list_padding = if window_width > 720.0 { 26.0 } else { 16.0 };
                    let (source_size, translation_size) = live_transcript_font_sizes(compact);
                    let caption_color = Color::hex(self.prefs.color.0);
                    let mode = self.prefs.mode;
                    let listening = self.playback == PlaybackState::Listening;
                    let limit = if self.persistence.is_some() {
                        live_display.len()
                    } else {
                        3
                    };
                    let visible = live_display
                        .iter()
                        .rev()
                        .take(limit)
                        .collect::<Vec<_>>()
                        .into_iter()
                        .rev()
                        .collect::<Vec<_>>();
                    let last_start_ms = live_display.last().map_or(0, |row| row.start_ms);
                    let rise = self.transcript_motion.shift(
                        ui,
                        frame_time,
                        &live_display,
                        self.live_captions.version,
                        compact,
                        mode,
                    );
                    let viewport = ui.stack().w_fill();
                    let viewport = if desktop { viewport.h_fill() } else { viewport };
                    viewport.children(|ui| {
                        let (_, area) = ui
                            .scroll()
                            .w_fill()
                            .h(if desktop { Sizing::FILL } else { 338.into() })
                            .stick_to_end()
                            .p(list_padding)
                            .children_with_response(|ui| {
                                let visible_count = visible.len();
                                for (index, row) in visible.iter().enumerate() {
                                    let bilingual =
                                        mode == CaptionMode::Both && !row.source.is_empty();
                                    let (en_alpha, zh_alpha) =
                                        self.presentation.opacity(&row.segment_id, frame_time);
                                    let is_current = listening && index + 1 == visible_count;
                                    let clock_width = live_transcript_clock_width(
                                        last_start_ms >= 3_600_000 || row.start_ms >= 3_600_000,
                                        compact,
                                    );
                                    let row_gap = if index + 1 < visible_count {
                                        if compact { 18.0 } else { 26.0 }
                                    } else {
                                        0.0
                                    };
                                    let clock_color = if is_current {
                                        theme.accent
                                    } else {
                                        theme.muted_foreground
                                    };
                                    ui.row()
                                        .w_fill()
                                        .items_start()
                                        .translate(0., rise)
                                        .pb(row_gap)
                                        .children(|ui| {
                                            ui.column()
                                                .w(clock_width)
                                                .pt(if bilingual { 2.0 } else { 5.0 })
                                                .tabular_nums(true)
                                                .children(|ui| {
                                                    ui.text(caption_clock(row.start_ms))
                                                        .text_size(12.0)
                                                        .line_height(18.0)
                                                        .text_color(clock_color);
                                                });
                                            ui.column().w_fill().gap(4.0).children(|ui| {
                                                if bilingual {
                                                    live_transcript_text(
                                                        ui,
                                                        &row.source,
                                                        source_size,
                                                        caption_color.alpha(en_alpha),
                                                    );
                                                }
                                                if !row.translation.is_empty() {
                                                    live_transcript_text(
                                                        ui,
                                                        &row.translation,
                                                        translation_size,
                                                        caption_color.alpha(zh_alpha),
                                                    );
                                                } else if bilingual && row.reserve_translation {
                                                    // Keep the English baseline and scroll extent stable while
                                                    // the first line of Chinese is in flight.
                                                    ui.column()
                                                        .h(translation_size * 1.5)
                                                        .children(|_| {});
                                                }
                                            });
                                        });
                                }
                            });
                        // A wheel glide starts with small steps. Snapping back on the first
                        // step cancels the glide, so only snap when returning to the live edge.
                        let metrics = ui.scroll_metrics(&area);
                        let at_end = ui.is_scrolled_to_end(&area);
                        let follows = at_end
                            || metrics.is_some_and(|m| {
                                m.offset > self.transcript_offset
                                    && live_transcript_follows(m.offset, m.max_offset())
                            });
                        self.transcript_offset = metrics.map_or(0., |m| m.offset);
                        let text_width = area.rect().w
                            - 2. * list_padding
                            - live_transcript_clock_width(last_start_ms >= 3_600_000, compact);
                        self.transcript_motion.viewport = (follows
                            && listening
                            && text_width > 1.
                            && metrics.is_some_and(|m| m.max_offset() > 0.))
                        .then_some((text_width, area.rect().h));
                        if follows {
                            if !at_end {
                                ui.scroll_to_end(&area);
                            }
                        } else if ui
                            .button("NEW")
                            .icon(IconName::ArrowDown)
                            .small()
                            .absolute()
                            .bottom(10.0)
                            .right(16.0)
                            .clicked()
                        {
                            ui.scroll_to_end(&area);
                        }
                    });
                }
            });

        if self.persistence.is_some() {
            self.real_live_controls(ui);
            return;
        }
        let listening = self.playback == PlaybackState::Listening;
        ui.row()
            .w_fill()
            .items_center()
            .justify_center()
            .gap(12)
            .children(|ui| {
                let start_text = if self.playback == PlaybackState::Paused {
                    "继续识别"
                } else {
                    "开始识别"
                };
                let start = ui
                    .button(start_text)
                    .icon(IconName::Play)
                    .primary()
                    .large()
                    .disabled(self.service.is_some() && (self.service_busy || listening));
                if start.clicked() {
                    if self.service.is_some() {
                        self.start_live();
                    } else {
                        self.playback = PlaybackState::Listening;
                        self.last_action = "探针状态：模拟开始识别（不连接音频）".to_owned();
                    }
                }
                if ui
                    .button("暂停")
                    .icon(IconName::Pause)
                    .outline()
                    .large()
                    .disabled(!listening || self.service_busy)
                    .clicked()
                {
                    if let Some(service) = &self.service {
                        self.service_busy = true;
                        if let Err(error) = service.send(service::Command::Pause) {
                            self.service_busy = false;
                            self.last_action = error;
                        }
                    } else {
                        self.playback = PlaybackState::Paused;
                        self.last_action = "探针状态：已暂停".to_owned();
                    }
                }
                if ui
                    .button("停止")
                    .icon(IconName::Stop)
                    .ghost()
                    .large()
                    .disabled(self.playback == PlaybackState::Ready)
                    .clicked()
                {
                    if let Some(service) = &self.service {
                        self.service_busy = true;
                        if let Err(error) = service.send(service::Command::Stop) {
                            self.last_action = error;
                            self.service_busy = false;
                        }
                    } else {
                        self.playback = PlaybackState::Ready;
                        self.last_action = "探针状态：已停止".to_owned();
                    }
                }
            });
        if self.persistence.is_none() {
            ui.text("CPUI 可行性探针：模拟字幕用于验证界面能力，不连接真实音频或推理引擎。")
                .muted()
                .text_size(12);
        }
        ui.text(&self.last_action).muted().text_size(12);
    }

    fn live_status(&self, ui: &mut Ui<'_>) {
        let active = self.playback != PlaybackState::Ready;
        let paused = self.playback == PlaybackState::Paused;
        let theme = ui.theme();
        let engine = self.live_engine_state();
        let status = if engine == LiveEngineState::Preparing && !active {
            "启动中"
        } else if paused {
            "已暂停"
        } else if active {
            "运行中"
        } else if engine == LiveEngineState::Unavailable {
            "异常"
        } else {
            "未运行"
        };
        const METER_WIDTH: f32 = 26.;
        const METER_HEIGHT: f32 = 14.;
        const GAP: f32 = 7.;
        ui.column().items_start().gap(1).children(|ui| {
            // The timer has its own row and cannot affect the meter's center.
            ui.row().items_center().gap(GAP).children(|ui| {
                let levels = self.meter.levels;
                let scale = ui.scale_factor().max(1.);
                let dot = if paused || self.service_busy || engine == LiveEngineState::Preparing {
                    Color::hex(0xf5a623)
                } else if engine == LiveEngineState::Unavailable {
                    theme.danger
                } else {
                    theme.border_strong
                };
                ui.canvas(METER_WIDTH, METER_HEIGHT).paint(move |p| {
                    if !active || paused {
                        p.rounded(
                            Rect::new((METER_WIDTH - 8.) / 2., (METER_HEIGHT - 8.) / 2., 8., 8.),
                            4.,
                            dot,
                        );
                        return;
                    }
                    // Snap the seven marks independently, leaving room for
                    // two clear pixels between neighbors at 100% scale.
                    let width = (2.2 * scale).floor();
                    let pitch = ((METER_WIDTH * scale).floor() - width) / (levels.len() - 1) as f32;
                    let limit = (METER_HEIGHT * scale).round();
                    for (i, level) in levels.into_iter().enumerate() {
                        let amplitude = (2. * (level as f32 / u16::MAX as f32).sqrt()).min(1.);
                        let peak = [0.35, 0.72, 0.48, 1., 0.54, 0.82, 0.38][i];
                        let h = (width + amplitude * peak * (limit - width)).round();
                        let x = (i as f32 * pitch).round() / scale;
                        let w = width / scale;
                        let h = h / scale;
                        p.rounded(
                            Rect::new(x, (METER_HEIGHT - h) / 2. - 0.5, w, h),
                            w / 2.,
                            theme.accent,
                        );
                    }
                });
                ui.text(status).font_weight(FontWeight(600)).text_size(13);
            });
            let clock = caption_clock(self.meter.elapsed_ms);
            let detail = match self.meter.backend.filter(|_| active) {
                Some(livetrans_engine::Backend::Vulkan) => format!("GPU·{clock}"),
                Some(livetrans_engine::Backend::Cpu) => format!("CPU·{clock}"),
                None => clock,
            };
            ui.row().pl(METER_WIDTH + GAP).children(|ui| {
                ui.text(detail).text_size(11).muted();
            });
        });
    }

    fn real_live_controls(&mut self, ui: &mut Ui<'_>) {
        let active = self.playback != PlaybackState::Ready;
        let paused = self.playback == PlaybackState::Paused;
        let (width, height) = ui.window_size();
        let compact = width < 760.;
        let disabled = self.service_busy || self.exiting || self.model_issue().is_some();
        ui.row()
            .w_fill()
            .h(if height < 590. { 68 } else { 92 })
            .justify_center()
            .items_center()
            .gap(10)
            .children(|ui| {
                if active {
                    if ui
                        .button(if paused { "继续" } else { "暂停" })
                        .large()
                        .outline()
                        .icon(if paused {
                            IconName::Play
                        } else {
                            IconName::Pause
                        })
                        .w(if compact { 88 } else { 108 })
                        .disabled(disabled)
                        .clicked()
                    {
                        if paused {
                            self.start_live();
                        } else if let Some(service) = &self.service {
                            match service.send(service::Command::Pause) {
                                Ok(()) => self.service_busy = true,
                                Err(e) => self.service_error = Some(e),
                            }
                        }
                    }
                    if ui
                        .button("停止")
                        .icon(IconName::Stop)
                        .large()
                        .danger()
                        .w(if compact { 88 } else { 108 })
                        .disabled(disabled)
                        .clicked()
                        && let Some(service) = &self.service
                    {
                        match service.send(service::Command::Stop) {
                            Ok(()) => self.service_busy = true,
                            Err(e) => self.service_error = Some(e),
                        }
                    }
                } else if ui
                    .button("开始识别")
                    .icon(IconName::Play)
                    .large()
                    .w(if compact { 154 } else { 178 })
                    .primary()
                    .disabled(disabled)
                    .clicked()
                {
                    self.start_live();
                }
            });
    }

    fn history_page(&mut self, ui: &mut Ui<'_>, theme: &Theme) {
        if self.persistence.is_some() {
            self.real_history_page(ui);
            return;
        }
        ui.row().w_fill().items_end().gap(12).children(|ui| {
            ui.column().gap(4).children(|ui| {
                ui.heading("历史记录");
                ui.text("本机记录 · 保留原文、译文与阅读模式").muted();
            });
            ui.spacer();
            ui.text("共 2 条记录").muted().text_size(12);
        });
        for (title, date, duration, excerpt, translation) in [
            (
                "季度规划会议",
                "今天 14:32",
                "12 分 18 秒",
                "Good morning everyone. Welcome to the quarterly planning meeting.",
                "大家早上好。欢迎参加季度规划会议。",
            ),
            (
                "产品周会",
                "昨天 10:05",
                "8 分 42 秒",
                "Today we will review the design and share the questions at the end.",
                "今天我们将回顾设计，并在最后分享问题。",
            ),
        ] {
            ui.column()
                .w_fill()
                .p(20)
                .gap(8)
                .rounded(12)
                .bg(theme.surface)
                .border(1, theme.border)
                .children(|ui| {
                    ui.row().w_fill().items_center().gap(10).children(|ui| {
                        ui.text(title).font_weight(FontWeight(600)).text_size(17);
                        ui.text(date).muted().text_size(12);
                        ui.text("·").muted();
                        ui.text(duration).muted().text_size(12);
                        ui.spacer();
                        if ui
                            .button(format!("复制「{title}」"))
                            .icon(IconName::Copy)
                            .small()
                            .ghost()
                            .clicked()
                        {
                            ui.copy_text(format!("{excerpt}\n{translation}"));
                            self.last_action = format!("已复制历史记录：{title}");
                        }
                    });
                    ui.text(excerpt).selectable().text_size(15);
                    ui.text(translation).selectable().muted().text_size(14);
                });
        }
        ui.text(
            "生产版历史读取/写入将直接兼容原版配置与历史数据；这里只验证 CPUI 列表、选择与复制。",
        )
        .muted()
        .text_size(12);
    }

    fn remember_overlay(&mut self, visible: bool) {
        self.overlay_start_pending = false;
        if self.prefs.overlay_enabled != visible {
            self.prefs.overlay_enabled = visible;
            self.persist_desktop();
        }
    }

    fn session_settings(&mut self, ui: &mut Ui<'_>) {
        ui.row().w_fill().items_center().gap(10).children(|ui| {
            ui.text("音频来源").text_size(14);
            ui.spacer();
            let mut source = self.prefs.audio_source;
            let options =
                [AudioSource::System, AudioSource::Microphone].map(|s| (s, audio_label(s)));
            let locked = self.exiting || (self.service_busy && !self.source_switch.is_switching());
            if settings_choice(ui, "音频来源", &mut source, &options, locked) {
                self.set_audio_source(source);
            }
        });
        if caption_style_entry(ui) {
            self.caption_settings_open = true;
            self.last_action = "打开字幕样式".to_owned();
        }
        ui.row()
            .w_fill()
            .min_h(40)
            .items_center()
            .gap(14)
            .children(|ui| {
                ui.text("悬浮字幕").text_size(14);
                ui.spacer();
                let mut visible = self.prefs.overlay_enabled;
                if settings_switch(ui, "悬浮字幕", &mut visible) {
                    self.remember_overlay(visible);
                    if self.persistence.is_none() && visible {
                        self.request_overlay(ui);
                    } else {
                        self.overlay_request = Some(visible);
                        if let Some(waker) = &self.app_waker {
                            waker.wake();
                        }
                    }
                }
            });
        ui.row()
            .w_fill()
            .min_h(40)
            .items_center()
            .gap(14)
            .children(|ui| {
                ui.text("保存历史记录").text_size(14);
                ui.spacer();
                if settings_switch(ui, "保存历史记录", &mut self.prefs.remember) {
                    self.persist_desktop();
                    self.document_command(service::Command::Remember(self.prefs.remember));
                }
            });
        ui.row().w_fill().min_h(40).items_center().children(|ui| {
            ui.text("清空历史记录").text_size(14);
            ui.spacer();
            let empty = self.history_ids.is_empty();
            let mut theme = ui.theme();
            theme.foreground = if empty {
                theme.muted_foreground
            } else {
                theme.danger
            };
            let clicked = ui.with_theme(theme, |ui| {
                ui.button("清空历史记录")
                    .icon(IconName::Trash)
                    .large()
                    .ghost()
                    .icon_only()
                    .tooltip(if empty {
                        "暂无历史记录"
                    } else {
                        "立即清空全部历史记录，无法撤销"
                    })
                    .disabled(empty)
                    .clicked()
            });
            if clicked {
                self.document_command(service::Command::ClearHistory);
            }
        });
    }

    fn settings_page(&mut self, ui: &mut Ui<'_>, theme: &Theme) {
        let mut theme_changed: Option<(i32, &'static str)> = None;
        if self.caption_settings_open {
            self.caption_settings_page(ui, theme);
            return;
        }
        // ReadingPanel paints a `surfaceContainer` card with an
        // `outlineVariant` border at 70% opacity; CPUI's generic `surface`
        // is `surface_container_low` from the app color scheme.
        let colors = AppTheme::new(theme.is_dark()).colors;
        let card_background = opaque_argb(colors.surface_container);
        let card_border = opaque_argb(colors.outline_variant).alpha(0.7);
        let (window_width, window_height) = ui.window_size();
        let header = workspace_header_metrics(window_width, window_height);
        let page_metrics = workspace_page_metrics(window_width, window_height, Page::Settings);
        let viewport_height = (window_height
            - header.header_height
            - page_metrics.top_padding
            - page_metrics.bottom_padding)
            .max(0.0);
        // `_General` is a SingleChildScrollView whose child is constrained to
        // the viewport's minimum height and uses `spaceBetween` to pin the
        // version label to the bottom. The leading Column keeps the two
        // ReadingPanel sections 14px apart (each section owns a bottom inset
        // in the original).
        ui.scroll().w_fill().h_fill().children(|ui| {
            ui.column()
                .w_fill()
                .min_h(viewport_height)
                .justify_between()
                .gap(14)
                .children(|ui| {
                    ui.column().w_fill().gap(14).children(|ui| {
                        ui.column()
                            .w_fill()
                            .pt(17)
                            .px(20)
                            .pb(12)
                            .gap(7)
                            .rounded(12)
                            .bg(card_background)
                            .border(1, card_border)
                            .children(|ui| {
                                ui.text("常规")
                                    .text_color(theme.accent)
                                    .font_weight(FontWeight(700))
                                    .text_size(15);
                                ui.row().w_fill().items_center().gap(10).children(|ui| {
                                    ui.text("应用主题").text_size(14);
                                    ui.spacer();
                                    if settings_choice(
                                        ui,
                                        "应用主题",
                                        &mut self.prefs.theme,
                                        &[(0, "跟随系统"), (1, "浅色"), (2, "深色")],
                                        false,
                                    ) {
                                        let label = match self.prefs.theme {
                                            0 => "跟随系统",
                                            1 => "浅色",
                                            _ => "深色",
                                        };
                                        theme_changed = Some((self.prefs.theme, label));
                                    }
                                });
                                ui.row().w_fill().items_center().gap(10).children(|ui| {
                                    ui.text("关闭主窗口").text_size(14);
                                    ui.spacer();
                                    if settings_choice(
                                        ui,
                                        "关闭主窗口",
                                        &mut self.prefs.tray,
                                        &[(true, "最小化至托盘"), (false, "退出软件")],
                                        false,
                                    ) {
                                        let label = if self.prefs.tray {
                                            "最小化至托盘"
                                        } else {
                                            "退出软件"
                                        };
                                        self.last_action = format!("关闭主窗口：{label}");
                                        self.persist_desktop();
                                    }
                                });
                                self.session_settings(ui);
                            });

                        ui.column()
                            .w_fill()
                            .pt(17)
                            .px(20)
                            .pb(12)
                            .gap(7)
                            .rounded(12)
                            .bg(card_background)
                            .border(1, card_border)
                            .children(|ui| {
                                if self.persistence.is_some() {
                                    self.model_options(ui);
                                    return;
                                }
                                ui.text("语音识别模型")
                                    .text_color(theme.accent)
                                    .font_weight(FontWeight(700))
                                    .text_size(15);
                                let mut choice = Some(self.model);
                                for model in [RecognitionModel::Base, RecognitionModel::Large] {
                                    model_row(ui, model, &mut choice, false, |_| {});
                                }
                                if let Some(model) = choice
                                    && model != self.model
                                {
                                    self.select_model(model);
                                }
                            });
                    });
                    // `Padding(vertical: 16)` + fontSize 11 + colorScheme.outline
                    // (mapped to CPUI's `border_strong`).
                    ui.row().w_fill().justify_center().py(16).children(|ui| {
                        ui.text(APP_VERSION)
                            .text_color(theme.border_strong)
                            .text_size(11);
                    });
                });
        });

        if let Some((mode, label)) = theme_changed {
            self.set_theme_mode(ui, mode, label);
        }
    }

    fn caption_settings_page(&mut self, ui: &mut Ui<'_>, theme: &Theme) {
        let mut go_back = false;
        let mut reset = false;
        ui.row().w_fill().items_center().gap(12).children(|ui| {
            if ui
                .button("返回设置")
                .icon(IconName::ArrowLeft)
                .ghost()
                .clicked()
            {
                go_back = true;
            }
            ui.heading("字幕样式");
            ui.spacer();
            if ui
                .button("恢复默认样式")
                .icon(IconName::RotateCcw)
                .outline()
                .clicked()
            {
                reset = true;
            }
        });
        // `settings.dart` keeps the back/title/reset row fixed, puts a 10px
        // gap below it, then gives `CaptionStyleControls` the remaining height
        // inside a scroll view. At short window sizes the preview and lower
        // controls must remain reachable instead of being clipped by the
        // workspace column.
        ui.column().w_fill().h(10.0);
        ui.scroll().w_fill().h_fill().children(|ui| {
            ui.column().w_fill().children(|ui| {
                let preview_width = ui.available_width();
                let preview_height = caption_style_preview_height(
                    caption_style_preview_is_compact(ui.window_size().0),
                );
                let (previous, current) = caption_style_preview_cues();
                let (window_width, window_height) =
                    caption_sample_size(ui.font_system(), &self.prefs, [&previous, &current]);
                let scale = caption_style_preview_scale(
                    preview_width,
                    preview_height,
                    window_width,
                    window_height,
                );
                let (shown_width, shown_height) = (window_width * scale, window_height * scale);
                let preview_left = ((preview_width - shown_width) / 2.0).max(0.0);
                let preview_top = ((preview_height - shown_height) / 2.0).max(0.0);
                let caption_font_size = self.prefs.size as f32;
                let preview_panel =
                    Color::hex(0x101116).alpha(self.prefs.opacity.clamp(1.0 / 255.0, 1.0) as f32);
                let preview_color = Color::hex(self.prefs.color.0);
                let preview_mode = self.prefs.mode;
                let preview_align = self.prefs.align;
                ui.stack()
                    .w_fill()
                    .h(preview_height)
                    .rounded(8)
                    .children(|ui| {
                        ui.canvas(Sizing::FILL, preview_height)
                            .aria_label("字幕样式预览")
                            .paint(paint_caption_style_landscape);
                        ui.stack()
                            .absolute()
                            .left(preview_left)
                            .top(preview_top)
                            .w(shown_width)
                            .h(shown_height)
                            .scale(scale)
                            .overflow_hidden()
                            .children(|ui| {
                                ui.column()
                                    .w(window_width)
                                    .h(window_height)
                                    .rounded(8)
                                    .bg(preview_panel)
                                    .px(SAMPLE_INSET_X)
                                    .py(SAMPLE_INSET_Y)
                                    .gap(caption_font_size * 0.5)
                                    .children(|ui| {
                                        for cue in [&previous, &current] {
                                            caption_style_preview_paragraph(
                                                ui,
                                                cue,
                                                self.prefs.size,
                                                preview_mode,
                                                preview_align,
                                                preview_color,
                                            );
                                        }
                                    });
                            });
                    });

                // `CaptionStyleControls` puts its own 14px gap between the
                // sample and the controls card. Keep it explicit so the
                // trailing 14px below the card is not doubled by a column gap.
                ui.column().w_fill().h(14.0);
                ui.column()
                    .w_fill()
                    .rounded(12)
                    .bg(theme.surface)
                    .border(1, theme.border)
                    .children(|ui| {
                        // Keep all style fields on the same right edge as the alignment menu.
                        ui.row()
                            .w_fill()
                            .min_h(59.0)
                            .items_center()
                            .px(22.0)
                            .py(4.0)
                            .gap(12.0)
                            .children(|ui| {
                                ui.icon(IconName::MessageSquare)
                                    .size(18.0)
                                    .text_color(theme.muted_foreground);
                                ui.text("字幕显示方式").text_size(14);
                                ui.spacer();
                                let mut mode = self.prefs.mode;
                                let modes = [
                                    (CaptionMode::Both, "双语"),
                                    (CaptionMode::Translation, "汉语"),
                                ];
                                if settings_choice(ui, "字幕显示方式", &mut mode, &modes, false)
                                {
                                    let label = if mode == CaptionMode::Both {
                                        "双语"
                                    } else {
                                        "汉语"
                                    };
                                    self.restyle_overlay(|prefs| prefs.mode = mode);
                                    self.last_action = format!("字幕显示方式：{label}");
                                    self.persist_desktop();
                                }
                            });
                        ui.separator();
                        ui.row()
                            .w_fill()
                            .min_h(59.0)
                            .items_center()
                            .px(22.0)
                            .py(4.0)
                            .gap(12.0)
                            .children(|ui| {
                                ui.icon(IconName::Droplet)
                                    .size(18.0)
                                    .text_color(theme.muted_foreground);
                                ui.text("背景透明度").text_size(14);
                                ui.spacer();
                                if settings_choice(
                                    ui,
                                    "背景透明度",
                                    &mut self.prefs.opacity,
                                    &DesktopPreferences::OPACITY_PRESETS,
                                    false,
                                ) {
                                    self.last_action =
                                        format!("背景透明度：{:.0}%", self.prefs.opacity * 100.0);
                                    self.persist_desktop();
                                }
                            });
                        ui.separator();
                        ui.row()
                            .w_fill()
                            .min_h(59.0)
                            .items_center()
                            .px(22.0)
                            .py(4.0)
                            .gap(12.0)
                            .children(|ui| {
                                ui.icon(IconName::Palette)
                                    .size(18.0)
                                    .text_color(theme.muted_foreground);
                                ui.text("字体颜色").text_size(14);
                                ui.spacer();
                                let color = self.prefs.color;
                                ui.canvas(18., 18.).paint(move |p| {
                                    p.rounded(Rect::new(0., 0., 18., 18.), 9., theme.border_strong);
                                    p.rounded(
                                        Rect::new(1., 1., 16., 16.),
                                        8.,
                                        Color::hex(color.0 & 0x00ff_ffff),
                                    );
                                });
                                let colors =
                                    CaptionColor::ALLOWED.map(|c| (c, caption_color_label(c)));
                                if settings_choice(
                                    ui,
                                    "字体颜色",
                                    &mut self.prefs.color,
                                    &colors,
                                    false,
                                ) {
                                    self.last_action = format!(
                                        "字体颜色：{}",
                                        caption_color_label(self.prefs.color)
                                    );
                                    self.persist_desktop();
                                }
                            });
                        ui.separator();
                        ui.row()
                            .w_fill()
                            .min_h(59.0)
                            .items_center()
                            .px(22.0)
                            .py(4.0)
                            .gap(12.0)
                            .children(|ui| {
                                ui.icon(IconName::Font)
                                    .size(18.0)
                                    .text_color(theme.muted_foreground);
                                ui.text("字体大小").text_size(14);
                                ui.spacer();
                                let sizes = [(24, "小"), (30, "中"), (36, "大"), (42, "特大")];
                                let mut size = self.prefs.size;
                                if settings_choice(ui, "字体大小", &mut size, &sizes, false) {
                                    let label = sizes.iter().find(|v| v.0 == size).unwrap().1;
                                    self.restyle_overlay(|prefs| prefs.size = size);
                                    self.last_action = format!("字体大小：{label}");
                                    self.persist_desktop();
                                }
                            });
                        ui.separator();
                        ui.row()
                            .w_fill()
                            .min_h(59.0)
                            .items_center()
                            .px(22.0)
                            .py(4.0)
                            .gap(12.0)
                            .children(|ui| {
                                ui.icon(if self.prefs.align == CaptionAlign::Center {
                                    IconName::AlignCenter
                                } else {
                                    IconName::AlignLeft
                                })
                                .size(18.0)
                                .text_color(theme.muted_foreground);
                                ui.text("字幕对齐").text_size(14);
                                ui.spacer();
                                if settings_choice(
                                    ui,
                                    "字幕对齐",
                                    &mut self.prefs.align,
                                    &[
                                        (CaptionAlign::Left, "左对齐"),
                                        (CaptionAlign::Center, "居中对齐"),
                                    ],
                                    false,
                                ) {
                                    self.last_action = format!(
                                        "字幕对齐：{}",
                                        if self.prefs.align == CaptionAlign::Center {
                                            "居中对齐"
                                        } else {
                                            "左对齐"
                                        }
                                    );
                                    self.persist_desktop();
                                }
                            });
                    });
                // `CaptionStyleControls` ends in SizedBox(height: 14).
                ui.column().w_fill().h(14.0);
            });
        });

        if reset {
            self.restyle_overlay(DesktopPreferences::reset_caption_style);
            self.last_action = "已恢复默认样式".to_owned();
            self.persist_desktop();
        }
        if go_back {
            self.caption_settings_open = false;
            self.last_action = "返回设置".to_owned();
        }
    }

    /// Screen rows for the main reading surface: Dart `LiveCaptions.rows`
    /// followed by its single preview when a session has produced state.
    /// Display normalization and translation-only hiding happen here; the raw
    /// `Caption`/`CaptionLine` fields remain what exports, copying and
    /// persistence use. Demo rows seeded by `new()` have no `LiveCaptions`
    /// state, so they fall back to the legacy list.
    fn live_display_rows(&self) -> Vec<LiveDisplayRow> {
        let source_for = |source: String| {
            if self.prefs.mode == CaptionMode::Both {
                source
            } else {
                String::new()
            }
        };
        if !self.live_captions.rows.is_empty() || self.live_captions.preview.is_some() {
            let mut rows = self
                .live_captions
                .rows
                .iter()
                .map(|cue| LiveDisplayRow {
                    segment_id: cue.segment_id.clone(),
                    reserve_translation: caption_motion::reserve_translation(cue),
                    source: source_for(cue.display_source()),
                    translation: cue.display_translation(),
                    start_ms: cue.start,
                })
                .collect::<Vec<_>>();
            if let Some(preview) = &self.live_captions.preview {
                rows.push(LiveDisplayRow {
                    segment_id: preview.segment_id.clone(),
                    reserve_translation: caption_motion::reserve_translation(preview),
                    source: source_for(preview.display_source()),
                    translation: preview.display_translation(),
                    start_ms: preview.start,
                });
            }
            // A pending translation has no visible content in Chinese-only
            // mode. Don't scroll the previous sentence away for a blank row.
            rows.retain(|row| !row.source.is_empty() || !row.translation.is_empty());
            return rows;
        }
        self.captions
            .iter()
            .map(|line| LiveDisplayRow {
                segment_id: String::new(),
                reserve_translation: false,
                source: source_for(line.source.clone()),
                translation: line.translation.clone(),
                start_ms: line.start_ms,
            })
            .collect()
    }

    /// Text for the floating overlay. The shared `LiveCaptions` state is
    /// authoritative once a session produces paragraphs (the preview while
    /// speech is arriving, otherwise the last published row). Demo rows and
    /// callers without live state keep using `captions`. Mirrors the original
    /// renderer, where translation-only hides the English line.
    fn overlay_lines(&self) -> (String, String) {
        let mode = self.prefs.mode;
        if let Some(cue) = self.live_captions.overlay().current {
            return (
                if mode == CaptionMode::Both {
                    cue.display_source()
                } else {
                    String::new()
                },
                cue.display_translation(),
            );
        }
        if let Some(line) = self.captions.last() {
            return (
                if mode == CaptionMode::Both {
                    line.source.clone()
                } else {
                    String::new()
                },
                line.translation.clone(),
            );
        }
        ("Waiting for speech…".to_owned(), "等待语音输入…".to_owned())
    }

    /// `desktop_host.cpp::WM_CLOSE` retries a failed tray installation once
    /// more (`if (tray_ && !installed_) Tray();`) before choosing between
    /// hiding, minimizing and exiting. CPUI's startup attempt may have failed
    /// (for example while the shell was restarting), so mirror that retry.
    fn tray_close_needs_install_retry(&self) -> bool {
        self.prefs.tray && self.tray.is_none()
    }

    fn overlay_ui(&mut self, ui: &mut Ui<'_>) {
        // The floating window is created from its own Options, so it does not
        // inherit the main window's theme. Resolve the saved preference here
        // too; this keeps the real overlay and the option tests in step.
        ui.set_appearance(self.appearance());
        // Track the real floating-window geometry for the Save path. CPUI
        // reports logical screen coordinates; the scale factor makes them
        // physical pixels again when `bounds` is persisted.
        if self.persistence.is_some()
            && let Some((x, y)) = ui.window_position()
        {
            let (current_width, current_height) = ui.window_size();
            self.window_overlay = Some(LogicalRect::new(x, y, current_width, current_height));
            self.window_overlay_scale = ui
                .window_monitor()
                .map_or_else(|| ui.scale_factor(), |monitor| monitor.scale);
        }
        self.overlay_input(ui);
        if self.persistence.is_some()
            && self.overlay_drag.is_none()
            && !self.overlay_needs_placement
        {
            if let Some(rect) = self.window_overlay {
                self.overlay_position = Some((rect.x, rect.y));
            }
            if self.advance_window_bounds_autosave(std::time::Instant::now()) {
                ui.request_repaint_after(std::time::Duration::from_millis(410));
            }
        }
        if self.overlay_needs_placement {
            if let Some((x, y)) = self.overlay_position {
                ui.set_window_position(x, y);
            }
            self.overlay_needs_placement = false;
        }
        // The original overlay is sized from the saved caption preferences:
        // width 300..=1800 logical px, and a height fitted to whole caption
        // rows by CaptionWindowMetrics (0 requests the minimum). Re-apply the
        // size every frame because size/mode can change while the preview is
        // open. The probe previously ignored both and stayed at 860 x 152.
        let (requested_width, requested_height) = overlay_size(&self.prefs);
        let (width, height) =
            ui.window_monitor()
                .map_or((requested_width, requested_height), |monitor| {
                    let area = monitor.work_area;
                    window_geometry::fit_overlay_size(
                        (requested_width, requested_height),
                        LogicalRect::new(area.x, area.y, area.w, area.h),
                    )
                });
        let current = ui.window_size();
        if (current.0 - width).abs() > 0.5 || (current.1 - height).abs() > 0.5 {
            ui.set_window_size(width, height);
        }
        // `paintCaption` returns before drawing the rounded background or the
        // close button when the window is at most 40 px wide or 12 px tall.
        // Use the bounds reported for this frame: the `set_window_size` above
        // takes effect on the next frame.
        if current.0 <= 40.0 || current.1 <= 12.0 {
            return;
        }
        let (width, height) = current;
        // Background, text colours and metrics follow the Dart renderer:
        // #101116 at the configured opacity (never fully zero so the Win32
        // hit-test still finds the window), round corners 8, English at
        // the selected size for both languages, weight 500 and a 0.16 x size gap.
        let panel = Color::hex(0x101116).alpha(self.prefs.opacity.clamp(1.0 / 255.0, 1.0) as f32);
        // `paintCaptionBackground` adds a one-step (1/255 alpha) eight-pixel
        // even-odd frame when opacity is exactly zero. Flutter uses this
        // transparent frame to keep the window's Win32 edge handles hit-
        // testable; CPUI already keeps event delivery by clamping the panel
        // alpha to 1/255, but the visible frame is part of the original
        // renderer too.
        let zero_opacity_edge = self.prefs.opacity == 0.0;
        let text_color = Color::hex(self.prefs.color.0);
        let size = self.prefs.size.clamp(16, 64) as f32;
        // Dart `OverlayParagraphContainer.layout` gives both `TextPainter`s the
        // full paragraph width (`minWidth == maxWidth`) and sets `textAlign` to
        // Center or Left. Centering the text *widgets* instead (the previous
        // `items_center` approach) only centers each paragraph as a block:
        // wrapped lines stayed left-aligned. Use CPUI's text alignment and fill
        // the available width so every wrapped line follows the preference.
        let text_align = caption_text_align(self.prefs.align);
        // Bind the same published state the main list reads to the viewport model.
        // Mouse motion, metering and resize frames do not change transcript data.
        let captions = &self.live_captions;
        let revision = (captions.generation, captions.version, self.prefs.mode);
        let changed = self.overlay_revision != Some(revision);
        if changed {
            if self.overlay_revision.is_some_and(|old| old.0 != revision.0) {
                self.overlay_scroll = Default::default();
                self.overlay_paragraphs.clear();
            }
            let visible = |cue: &&LiveCue| {
                (self.prefs.mode == CaptionMode::Both && !cue.source.trim().is_empty())
                    || !cue.translation.trim().is_empty()
            };
            let rows: Vec<_> = captions.rows.iter().filter(visible).cloned().collect();
            // Several translations can complete in one frame. Filtered row
            // indices may differ from the original transcript indices.
            let changes: Vec<_> = rows
                .iter()
                .zip(self.overlay_stream.rows())
                .enumerate()
                .filter_map(|(i, (new, old))| {
                    (new.segment_id != old.segment_id || new.revision != old.revision).then_some(i)
                })
                .collect();
            self.overlay_stream.bind(
                rows,
                captions.preview.as_ref().filter(visible).cloned(),
                revision.0 as i64,
                revision.1 as i64,
                &changes,
            );
            self.overlay_revision = Some(revision);
        }
        let viewport_height = (height - CAPTION_HEADER as f32 - CAPTION_BOTTOM as f32).max(1.0);
        let caption_width = (width - 40.0).max(1.0);
        let fonts = ui.font_system();
        let style = (width, height, self.prefs.size, self.prefs.mode);
        // On animation-only frames the same wrapped lines simply move. Avoid
        // cloning cues and rebuilding the measurement cache at refresh rate.
        if changed || !self.overlay_stream.following || !self.overlay_scroll.matches_layout(style) {
            let paragraphs = &mut self.overlay_paragraphs;
            self.overlay_stream.layout(
                f64::from(width),
                f64::from(height),
                self.prefs.size,
                self.prefs.mode,
                &mut |cue: &LiveCue, width, font_size, mode| {
                    let style = (width as f32, font_size, mode);
                    if let Some(p) = paragraphs.get(&cue.segment_id)
                        && p.revision == cue.revision
                        && p.style == style
                    {
                        return p.height;
                    }
                    let p = OverlayParagraph::from_cue(fonts, cue, style);
                    let height = p.height;
                    paragraphs.insert(cue.segment_id.clone(), p);
                    height
                },
            );
            let visible = self.overlay_stream.visible_ids();
            paragraphs.retain(|id, _| visible.contains(&id.as_str()));
        }

        // Layout owns the destination. Move every line together and let the
        // viewport clip both edges until the final, whole-line position.
        let frame_time = std::time::Instant::now();
        let positions = self.overlay_stream.visible_positions();
        let motion =
            self.overlay_scroll
                .update(ui.elapsed(), style, &self.overlay_stream, &positions);
        let mut lines = Vec::new();
        let demo;
        if self.overlay_stream.is_empty() && self.persistence.is_none() {
            let (source, translation) = self.overlay_lines();
            demo = OverlayParagraph::layout(
                fonts,
                (caption_width, self.prefs.size, self.prefs.mode),
                &source,
                &translation,
                false,
            );
            let top = (viewport_height - demo.height as f32).min(0.);
            demo.visible_lines(top, viewport_height, Some(motion), (1., 1.), &mut lines);
        } else {
            for (index, top) in positions {
                let id = &self.overlay_stream.item(index).segment_id;
                if let Some(p) = self.overlay_paragraphs.get(id) {
                    p.visible_lines(
                        (top - CAPTION_HEADER) as f32,
                        viewport_height,
                        self.overlay_stream.following.then_some(motion),
                        self.presentation.opacity(id, frame_time),
                        &mut lines,
                    );
                }
            }
        }
        if motion.shift != 0. {
            ui.request_repaint();
        }
        // The Dart caption renderer has none of the probe chrome: the window
        // itself is the rounded #101116 panel, captions start 40 px below the
        // top, use 20 px side insets (20 px left/right and 12 px bottom), and
        // the close control is visible only while the pointer is inside.
        let mut close = false;
        let show_close = ui
            .input()
            .pointer
            .is_some_and(|(x, y)| x >= 0. && x < current.0 && y >= 0. && y < current.1);
        ui.stack()
            .w_fill()
            .h_fill()
            .rounded(8)
            .bg(panel)
            .children(|ui| {
                ui.column().absolute().left(0.).top(0.).children(|ui| {
                    ui.canvas(current.0, current.1)
                        .track_pointer()
                        .paint(|_| {});
                });
                if zero_opacity_edge {
                    let (edge_width, edge_height) = (width, height);
                    ui.column().absolute().left(0.0).top(0.0).children(|ui| {
                        ui.canvas(edge_width, edge_height).paint(move |p| {
                            let mut edge = cpui::Path::new();
                            edge.move_to(0.0, 0.0)
                                .line_to(edge_width, 0.0)
                                .line_to(edge_width, edge_height)
                                .line_to(0.0, edge_height)
                                .close();
                            let inner = Rect::new(
                                8.0,
                                8.0,
                                (edge_width - 16.0).max(0.0),
                                (edge_height - 16.0).max(0.0),
                            );
                            edge.move_to(inner.x, inner.y)
                                .line_to(inner.x + inner.w, inner.y)
                                .line_to(inner.x + inner.w, inner.y + inner.h)
                                .line_to(inner.x, inner.y + inner.h)
                                .close();
                            p.fill_path(
                                &edge,
                                FillRule::EvenOdd,
                                Color::hex(0x000000).alpha(1.0 / 255.0),
                            );
                        });
                    });
                }
                ui.column()
                    .absolute()
                    .left(20.0)
                    .top(CAPTION_HEADER as f32)
                    .w(caption_width)
                    .h(viewport_height)
                    .overflow_hidden()
                    .children(|ui| {
                        for &(top, alpha, text) in &lines {
                            ui.column()
                                .absolute()
                                .top(top)
                                .left(0.)
                                .w(caption_width)
                                .h(size * 1.24)
                                .children(|ui| {
                                    floating_text(
                                        ui,
                                        text,
                                        size,
                                        text_color.alpha(alpha),
                                        text_align,
                                    );
                                });
                        }
                    });
                if !show_close {
                    return;
                }
                ui.row()
                    .absolute()
                    .top(8.0)
                    .right(8.0)
                    .w(26.0)
                    .h(26.0)
                    .children(|ui| {
                        // The original caption renderer draws its own 26 x 26 close
                        // button (`_paintClose` in `caption_renderer.dart`): a
                        // #101116 fill at 82% opacity with a 7 px radius, a 1.2 px
                        // #009b77 outline, and a #f2f2f6 X (1.9 px strokes, arms
                        // +/-5 around the centre). CPUI's ghost icon button had
                        // different padding, colours and size; paint the same shape
                        // here instead. It has no hover or pressed state in the
                        // original, so a static drawing is the faithful match.
                        let close_pressed = ui
                            .canvas(26.0, 26.0)
                            .focusable()
                            .keys(&[Key::Enter, Key::Space])
                            .aria_role(cpui::accesskit::Role::Button)
                            .aria_label("关闭悬浮字幕")
                            .rounded(7.0)
                            .paint(|p| {
                                let (width, height) = p.size();
                                // CPUI has filled rounded rectangles only (no
                                // stroke primitive in this version); a 1.2 px
                                // accent rounded rect under a 1.2 px inset fill
                                // gives the same visible outline width.
                                p.rounded(
                                    Rect::new(0.0, 0.0, width, height),
                                    7.0,
                                    Color::hex(0x009b77),
                                );
                                p.rounded(
                                    Rect::new(0.6, 0.6, width - 1.2, height - 1.2),
                                    6.4,
                                    Color::hex(0x101116).alpha(0.82),
                                );
                                let (cx, cy) = (width / 2.0, height / 2.0);
                                const ARM: f32 = 5.0;
                                const STROKE: f32 = 1.9;
                                let ink = Color::hex(0xf2f2f6);
                                p.line((cx - ARM, cy - ARM), (cx + ARM, cy + ARM), STROKE, ink);
                                p.line((cx + ARM, cy - ARM), (cx - ARM, cy + ARM), STROKE, ink);
                            });
                        close = close_pressed.clicked();
                    });
            });
        if close {
            self.capture_window_bounds();
            self.remember_overlay(false);
            ui.close_window();
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct WorkspaceHeaderMetrics {
    header_height: f32,
    logo_size: f32,
    left_padding: f32,
    right_padding: f32,
    tab_padding: f32,
    title_visible: bool,
    tab_icons_visible: bool,
    compact: bool,
    short: bool,
}

/// `workspace_header.dart` uses `MediaQuery.sizeOf(context)`: height < 590
/// compacts the title bar to 48 px and its logo to 42 px; width < 740 hides
/// tab icons; width < 660 also hides the product title, uses 12 px tab padding
/// and narrows the window-button gutters. CPUI's window size is logical.
fn workspace_header_metrics(window_width: f32, window_height: f32) -> WorkspaceHeaderMetrics {
    let compact = window_height < 590.0;
    let narrow = window_width < 740.0;
    let short = window_width < 660.0;
    WorkspaceHeaderMetrics {
        header_height: if compact { 48.0 } else { 62.0 },
        logo_size: if compact { 42.0 } else { 52.0 },
        left_padding: if short { 10.0 } else { 16.0 },
        right_padding: if short { 6.0 } else { 12.0 },
        tab_padding: if short {
            12.0
        } else if narrow {
            17.0
        } else {
            18.0
        },
        title_visible: !short,
        tab_icons_visible: !narrow,
        compact,
        short,
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct WorkspacePageMetrics {
    max_width: f32,
    horizontal_margin: f32,
    top_padding: f32,
    bottom_padding: f32,
}

/// `home_screen.dart`: the page area sits below the title bar in a centred
/// `ConstrainedBox(maxWidth: page == 0 ? 1320 : 1060)`, inside a padding whose
/// left/right margin is `(width * .035).clamp(18, 52)`, whose top is 24 (12
/// when the window is under 590 high), and whose bottom is 18 except on the
/// live page (0). The margin belongs to that outer constrained box.
fn workspace_page_metrics(
    window_width: f32,
    window_height: f32,
    page: Page,
) -> WorkspacePageMetrics {
    let live = page == Page::Live;
    let margin = (window_width * 0.035).clamp(18.0, 52.0);
    WorkspacePageMetrics {
        max_width: if live { 1320.0 } else { 1060.0 },
        horizontal_margin: margin,
        top_padding: if window_height < 590.0 { 12.0 } else { 24.0 },
        bottom_padding: if live { 0.0 } else { 18.0 },
    }
}

/// `IconButton.styleFrom(fixedSize: Size(short ? 34 : 40, compact ? 32 : 36))`
/// from `workspace_header.dart::systemButton`; unlike the title-bar tabs these
/// three controls are flat 4px icon buttons.
fn window_button_metrics(header: &WorkspaceHeaderMetrics) -> (f32, f32) {
    (
        if header.short { 34.0 } else { 40.0 },
        if header.compact { 32.0 } else { 36.0 },
    )
}

/// `workspace_header.dart::systemButton`: a 16px `WhisperIcon` centered in a
/// 34/40 × 32/36 px box with a 4px radius, `onSurfaceVariant` foreground and a
/// hover fill (`surfaceContainerHigh`, or `errorContainer` for close).
/// CPUI's built-in small button keeps its own 32px height and wider rounded
/// hit box, so this is a focusable/Btn-role canvas like `workspace_tab`.
/// Our portable theme has no Material `errorContainer` role: close hover uses
/// an 18%-alpha danger wash as an approximation; the normal hover is exact
/// (`Theme::muted` is mapped from `surfaceContainerHigh` by `app_color_theme`).
fn window_button(
    ui: &mut Ui<'_>,
    title: &str,
    icon: IconName,
    (width, height): (f32, f32),
    hover_fill: Color,
) -> cpui::Response {
    let response = ui
        .canvas(width, height)
        .rounded(4.0)
        .focusable()
        .keys(&[Key::Enter, Key::Space])
        .aria_role(cpui::accesskit::Role::Button)
        .aria_label(title)
        .paint(move |p| {
            if p.response().hovered() {
                p.rounded(Rect::new(0.0, 0.0, width, height), 4.0, hover_fill);
            }
            let icon_x = (width - 16.0) / 2.0;
            let icon_y = (height - 16.0) / 2.0;
            p.icon(
                icon,
                Rect::new(icon_x, icon_y, 16.0, 16.0),
                p.theme().muted_foreground,
            );
        });
    ui.tooltip(&response, title);
    response
}

/// Dart `caption_renderer.dart` sets each overlay `TextPainter.textAlign` from
/// the saved `CaptionAlign`; the text still fills the paragraph width so even
/// the last wrapped line of a centered paragraph is centered on its own.
fn caption_text_align(alignment: CaptionAlign) -> Align {
    if alignment == CaptionAlign::Center {
        Align::Center
    } else {
        Align::Start
    }
}

/// `caption_text_style.dart::captionTextShadows` keeps the selected fill and
/// paints a contrasting outline at four one-pixel offsets. Flutter's
/// `computeLuminance` threshold picks black for light fills and white for
/// dark ones; the shadow itself is 92% opaque.
fn caption_text_shadow_color(color: Color) -> Color {
    let linear = |value: f32| {
        if value <= 0.04045 {
            value / 12.92
        } else {
            ((value + 0.055) / 1.055).powf(2.4)
        }
    };
    let luminance = 0.2126 * linear(color.r) + 0.7152 * linear(color.g) + 0.0722 * linear(color.b);
    let contrast = if luminance > 0.45 {
        Color::hex(0x000000)
    } else {
        Color::hex(0xffffff)
    };
    contrast.alpha(0.92 * color.a)
}

/// Main-window transcript paragraph. Dart uses `fontSize/height 1.5`, no
/// explicit weight, the selected caption color, and four caption outline
/// shadows. CPUI's Text widget has no shadow style. Four absolute copies paint
/// the outline behind the in-flow text; their `GenericContainer` role keeps
/// them out of the accessibility tree so only the selectable label is read.
fn live_transcript_text(ui: &mut Ui<'_>, text: &str, size: f32, color: Color) {
    let line_height = size * 1.5;
    let shadow = caption_text_shadow_color(color);
    ui.stack().w_fill().children(|ui| {
        for (dx, dy) in [(-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0)] {
            ui.text(text)
                .absolute()
                .left(dx)
                .right(-dx)
                .top(dy)
                .aria_role(cpui::accesskit::Role::GenericContainer)
                .text_size(size)
                .line_height(line_height)
                .text_color(shadow);
        }
        ui.text(text)
            .selectable()
            .text_size(size)
            .line_height(line_height)
            .text_color(color);
    });
}

// Keep the original four-direction contrast outline even at zero panel opacity.
// Only the foreground is a label, so screen readers encounter each line once.
fn floating_text(ui: &mut Ui<'_>, text: &str, size: f32, color: Color, align: Align) {
    let shadow = caption_text_shadow_color(color);
    ui.stack().w_fill().children(|ui| {
        for (dx, dy) in [(-1., 0.), (1., 0.), (0., -1.), (0., 1.)] {
            ui.text(text)
                .absolute()
                .left(dx)
                .right(-dx)
                .top(dy)
                .aria_role(cpui::accesskit::Role::GenericContainer)
                .text_align(align)
                .font_weight(FontWeight(500))
                .text_color(shadow)
                .text_size(size)
                .line_height(size * 1.24);
        }
        ui.text(text)
            .w_fill()
            .text_align(align)
            .font_weight(FontWeight(500))
            .text_color(color)
            .text_size(size)
            .line_height(size * 1.24);
    });
}

/// `transcript.dart` uses 15px/20px on the regular window and 14px/17px when
/// the window is narrower than 720 logical pixels.
fn live_transcript_font_sizes(compact: bool) -> (f32, f32) {
    if compact { (14.0, 17.0) } else { (15.0, 20.0) }
}

/// `transcript.dart` reserves more room for the timestamp column once the
/// transcript reaches an hour, when `captionClock` starts emitting `hh:mm:ss`.
fn live_transcript_clock_width(has_hour: bool, compact: bool) -> f32 {
    if has_hour {
        81.0
    } else if compact {
        52.0
    } else {
        66.0
    }
}

/// When scrolling back down, resume following strictly within 22 logical pixels.
fn live_transcript_follows(offset: f32, max_offset: f32) -> bool {
    max_offset - offset < 22.0
}

/// `home_screen.dart` chooses the empty-state title from the playback state,
/// engine readiness, and whether the session can record. Paused and listening
/// still take precedence over an engine error or a pending start. The hint is
/// emitted only when recording is available.
fn live_empty_state_copy(
    playback: PlaybackState,
    source: AudioSource,
    engine: LiveEngineState,
    can_record: bool,
) -> (&'static str, Option<&'static str>) {
    let (listening, hint) = match source {
        AudioSource::Microphone => ("正在聆听系统麦克风", "开始识别系统麦克风的声音"),
        AudioSource::System => ("正在聆听系统声音", "开始识别电脑播放的声音"),
    };
    let title = match playback {
        PlaybackState::Listening => listening,
        PlaybackState::Paused => "识别已暂停",
        PlaybackState::Ready => match engine {
            LiveEngineState::Ready => "等待开始",
            LiveEngineState::Preparing => "正在准备识别",
            LiveEngineState::Unavailable => "识别暂不可用",
        },
    };
    (title, can_record.then_some(hint))
}

#[derive(Default)]
struct ModelLoad {
    // Dropping the only strong reference invalidates queued work and replies.
    ticket: std::sync::Arc<()>,
    result: Option<Result<livetrans_engine::Backend, String>>,
}

#[derive(Default)]
struct CaptureMeter {
    elapsed_ms: i64,
    backend: Option<livetrans_engine::Backend>,
    levels: [u16; 7],
}

impl CaptureMeter {
    fn push(&mut self, samples: u64, level: u16) {
        self.elapsed_ms = (samples / 16) as i64;
        self.levels.rotate_left(1);
        self.levels[6] = level;
    }
}

/// Same mm:ss / hh:mm:ss formatting as Dart captionClock.
fn caption_clock(ms: i64) -> String {
    let seconds = ms.max(0) / 1000;
    let hours = seconds / 3600;
    let minutes = (seconds / 60) % 60;
    let seconds = seconds % 60;
    if hours > 0 {
        format!("{hours:02}:{minutes:02}:{seconds:02}")
    } else {
        format!("{minutes:02}:{seconds:02}")
    }
}

/// `caption_style_controls.dart` switches its sample and controls to their
/// compact heights below the original 740px layout width.
fn caption_style_preview_is_compact(window_width: f32) -> bool {
    window_width < 740.0
}

fn caption_style_preview_height(compact: bool) -> f32 {
    if compact { 156.0 } else { 206.0 }
}

/// `_Sample.paint` fills 78% of the preview width and 80% of its height.
fn caption_style_preview_scale(
    preview_width: f32,
    preview_height: f32,
    window_width: f32,
    window_height: f32,
) -> f32 {
    ((preview_width * 0.78) / window_width).min((preview_height * 0.80) / window_height)
}

const SAMPLE_INSET_X: f32 = 20.0;
const SAMPLE_INSET_Y: f32 = 16.0;

/// Fit the complete sample before scaling the panel into the landscape.
/// A narrow or tall saved window must not crop or miniaturize the example.
fn caption_sample_size(
    fonts: &FontSystem,
    prefs: &DesktopPreferences,
    cues: [&LiveCue; 2],
) -> (f32, f32) {
    let size = prefs.size as f32;
    let measure = |text: &str, px| fonts.measure(Font::ui(px).weight(FontWeight(500)), text);
    let mut inner = prefs.width.clamp(560, 960) as f32 - 2.0 * SAMPLE_INSET_X;
    for cue in cues {
        if prefs.mode == CaptionMode::Both {
            inner = inner.max(measure(&cue.display_source(), size).ceil() + 2.0);
        }
        inner = inner.max(measure(&cue.display_translation(), size).ceil() + 2.0);
    }
    let content: f32 = cues
        .into_iter()
        .map(|cue| {
            caption_paragraph_height(fonts, cue, f64::from(inner), prefs.size, prefs.mode) as f32
        })
        .sum();
    (
        inner + 2.0 * SAMPLE_INSET_X,
        (content + size * 0.5).ceil() + 2.0 * SAMPLE_INSET_Y,
    )
}

/// The two preview captions hard-coded in `caption_style_controls.dart`'s
/// `_Sample` (a previous paragraph followed by the current paragraph).
fn caption_style_preview_cues() -> (LiveCue, LiveCue) {
    let cue = |segment_id: &str, source: &str, translation: &str| LiveCue {
        segment_id: segment_id.to_owned(),
        revision: 0,
        asr_status: CaptionAsrStatus::Confirmed,
        speaker_id: None,
        start: 0,
        end: 0,
        source: source.to_owned(),
        language: "en".to_owned(),
        translation: translation.to_owned(),
        translation_status: TranslationStatus::Translated,
    };
    (
        cue(
            "preview-previous",
            "The sunset is boundlessly dear",
            "夕阳无限好",
        ),
        cue(
            "preview-current",
            "Except that nightfall stands close by",
            "只是近黄昏",
        ),
    )
}

/// Use the same fixed size, line height and alignment as the live overlay.
fn caption_style_preview_paragraph(
    ui: &mut Ui<'_>,
    cue: &LiveCue,
    font_size: i32,
    mode: CaptionMode,
    align: CaptionAlign,
    color: Color,
) {
    let size = font_size as f32;
    let text_align = caption_text_align(align);
    ui.column().w_fill().gap(size * 0.16).children(|ui| {
        if mode == CaptionMode::Both {
            floating_text(ui, &cue.display_source(), size, color, text_align);
        }
        floating_text(ui, &cue.display_translation(), size, color, text_align);
    });
}

/// Sunset backdrop painted by `caption_style_controls.dart`'s private `_Landscape`.
/// The sky is a top-left to bottom-right `LinearGradient` with three stops; the
/// sun is a circle at `(0.93w, 0.27h)` with radius `0.12h`; four translucent
/// ridges are closed polygons whose y points the original passes as fractions
/// of the preview height. CPUI's painter only has an outlined `circle`, so the
/// sun is a rounded square with half the side as its radius.
fn paint_caption_style_landscape(painter: &mut Painter<'_>) {
    let (width, height) = painter.size();
    if width <= 0.0 || height <= 0.0 {
        return;
    }
    let sky = [
        ColorStop::new(Color::hex(0x686eb4), 0.0),
        ColorStop::new(Color::hex(0xabaadd), 0.5),
        ColorStop::new(Color::hex(0xf9bc9f), 1.0),
    ];
    painter.fill_gradient(
        Rect::new(0.0, 0.0, width, height),
        8.0,
        GradientShape::Linear(135.0),
        &sky,
    );

    let radius = height * 0.12;
    painter.rounded(
        Rect::new(
            width * 0.93 - radius,
            height * 0.27 - radius,
            radius * 2.0,
            radius * 2.0,
        ),
        radius,
        Color::hex(0xffebc5),
    );

    paint_caption_style_ridge(
        painter,
        0x8887ba,
        &[
            0.47, 0.27, 0.51, 0.38, 0.58, 0.37, 0.49, 0.27, 0.47, 0.51, 0.68, 0.43, 0.58, 0.42,
            0.28, 0.46, 0.34,
        ],
    );
    paint_caption_style_ridge(
        painter,
        0x555994,
        &[
            0.31, 0.47, 0.59, 0.55, 0.72, 0.62, 0.58, 0.73, 0.64, 0.52, 0.66, 0.57, 0.72, 0.55,
            0.43,
        ],
    );
    paint_caption_style_ridge(
        painter,
        0x383e72,
        &[
            0.52, 0.63, 0.68, 0.81, 0.73, 0.86, 0.74, 0.69, 0.79, 0.70, 0.61, 0.65, 0.48,
        ],
    );
    paint_caption_style_ridge(
        painter,
        0x222949,
        &[0.65, 0.77, 0.84, 0.89, 0.96, 0.88, 0.79, 0.86, 0.70, 0.64],
    );
}

fn paint_caption_style_ridge(painter: &mut Painter<'_>, color: u32, points: &[f32]) {
    let (width, height) = painter.size();
    let mut path = cpui::Path::new();
    path.move_to(0.0, height);
    let last = (points.len().saturating_sub(1)) as f32;
    for (index, point) in points.iter().enumerate() {
        path.line_to(width * index as f32 / last, height * point);
    }
    path.line_to(width, height).close();
    painter.fill_path(&path, FillRule::NonZero, Color::hex(color));
}

pub fn page_name(page: Page) -> &'static str {
    match page {
        Page::Live => "实时字幕",
        Page::History => "历史记录",
        Page::Settings => "设置",
    }
}

/// `desktop_host.cpp::Handle` reveals the main window after a failed
/// `TaskbarCreated` tray re-registration only while it is hidden. A visible
/// main window (including a minimized one, where `IsWindowVisible` stays true)
/// is not touched and no recovery error is posted.
fn tray_reinstall_failure_requires_recovery(main_visible: bool) -> bool {
    !main_visible
}

/// Counts lines with the host's real glyph advances and the same ICU rules,
/// punctuation handling and grapheme fallback CPUI uses when it paints text.
fn wrapped_line_count(text: &str, width: f32, measure: impl Fn(&str) -> f32) -> f32 {
    caption_wrap::line_count(text, width, measure) as f32
}

struct OverlayLine {
    top: f32,
    translation: bool,
    text: String,
}

struct OverlayParagraph {
    revision: i64,
    style: (f32, i32, CaptionMode),
    height: f64,
    lines: Vec<OverlayLine>,
}

impl OverlayParagraph {
    fn from_cue(fonts: &FontSystem, cue: &LiveCue, style: (f32, i32, CaptionMode)) -> Self {
        let mut paragraph = Self::layout(
            fonts,
            style,
            &cue.display_source(),
            &cue.display_translation(),
            caption_motion::reserve_translation(cue),
        );
        paragraph.revision = cue.revision;
        paragraph
    }

    fn layout(
        fonts: &FontSystem,
        style: (f32, i32, CaptionMode),
        source: &str,
        translation: &str,
        reserve: bool,
    ) -> Self {
        let (width, selected, mode) = style;
        let size = selected as f32;
        let font = Font::ui(size).weight(FontWeight(500));
        let line_height = size * 1.24;
        let mut top = 0.;
        let mut lines = Vec::new();
        let bilingual = mode == CaptionMode::Both && !source.trim().is_empty();
        for (is_translation, text) in [(false, source), (true, translation)] {
            if !is_translation && !bilingual {
                continue;
            }
            if is_translation && bilingual && (reserve || !text.trim().is_empty()) {
                top += size * 0.16;
            }
            if text.trim().is_empty() {
                if is_translation && reserve && bilingual {
                    top += line_height;
                }
                continue;
            }
            caption_wrap::wrap_lines(
                text,
                width.max(1.),
                &mut |s| fonts.measure(font, s),
                |range| {
                    lines.push(OverlayLine {
                        top,
                        translation: is_translation,
                        text: text[range].to_owned(),
                    });
                    top += line_height;
                },
            );
        }
        Self {
            revision: 0,
            style,
            height: f64::from(top.max(line_height)),
            lines,
        }
    }

    fn visible_lines<'a>(
        &'a self,
        top: f32,
        viewport: f32,
        motion: Option<caption_motion::OverlayFrame>,
        alpha: (f32, f32),
        out: &mut Vec<(f32, f32, &'a str)>,
    ) {
        let line_height = self.style.1 as f32 * 1.24;
        for line in &self.lines {
            let y = top + line.top + motion.map_or(0., |m| m.shift);
            if y >= viewport {
                break;
            }
            let edge = motion.map_or(1., |m| m.edge_alpha(y, line_height));
            if y + line_height <= 0. || edge <= 0. {
                continue;
            }
            out.push((
                y,
                edge * if line.translation { alpha.1 } else { alpha.0 },
                &line.text,
            ));
        }
    }
}

fn caption_paragraph_height(
    fonts: &FontSystem,
    cue: &LiveCue,
    width: f64,
    font_size: i32,
    mode: CaptionMode,
) -> f64 {
    OverlayParagraph::from_cue(fonts, cue, (width as f32, font_size, mode)).height
}

fn caption_color_label(color: CaptionColor) -> &'static str {
    match color.0 {
        0xffffffff => "白色",
        0xff000000 => "黑色",
        0xfff44336 => "红色",
        0xffff9800 => "橙色",
        0xffffc107 => "黄色",
        0xff009b77 => "绿色",
        0xff2196f3 => "蓝色",
        0xff9c27b0 => "紫色",
        _ => "黑色",
    }
}

impl ProbeApp {
    fn update_tray(&self, overlay: bool) {
        if let Some(tray) = &self.tray {
            tray.update(platform::TrayState {
                active: self.playback != PlaybackState::Ready,
                paused: self.playback == PlaybackState::Paused,
                busy: self.service_busy || self.exiting || self.model_issue().is_some(),
                overlay,
            });
        }
    }

    fn tray_transport(&mut self, command: platform::TrayCommand) {
        use platform::TrayCommand::{Pause, Toggle};
        if self.service_busy || self.exiting {
            return;
        }
        let request = match (command, self.playback) {
            (Toggle, PlaybackState::Ready) | (Pause, PlaybackState::Paused) => {
                return self.start_live();
            }
            (Toggle, _) => service::Command::Stop,
            (Pause, PlaybackState::Listening) => service::Command::Pause,
            _ => return,
        };
        if let Some(service) = &self.service {
            match service.send(request) {
                Ok(()) => self.service_busy = true,
                Err(error) => {
                    self.service_error = Some(error.clone());
                    self.last_action = error;
                }
            }
        }
    }

    fn start_plan(&self) -> Result<service::StartPlan, String> {
        let workers = std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(Path::to_path_buf))
            .unwrap_or_default();
        let threads = self
            .persistence
            .as_ref()
            .map(|p| p.engine_settings.threads as u32)
            .unwrap_or(4);
        service::plan(
            &service::resource_root(),
            &workers,
            self.model,
            self.prefs.audio_source,
            threads,
        )
    }

    fn release_model(&mut self) {
        if self.preload.take().is_some()
            && let Some(service) = &self.service
        {
            let _ = service.send(service::Command::Release);
        }
    }

    fn prepare_model(&mut self) {
        if self.exiting
            || self.service_busy
            || self.playback != PlaybackState::Ready
            || self.preload.is_some()
            || !self.model_ready()
        {
            return;
        }
        let Some(service) = &self.service else {
            return;
        };
        let mut pending = ModelLoad::default();
        let ticket = std::sync::Arc::downgrade(&pending.ticket);
        if let Err(e) = self
            .start_plan()
            .and_then(|cfg| service.send(service::Command::Prepare(ticket, Box::new(cfg))))
        {
            pending.result = Some(Err(e));
        }
        self.preload = Some(pending);
    }

    fn start_live(&mut self) {
        if self.service_busy || self.exiting || self.model_issue().is_some() {
            return;
        }
        let Some(service) = &self.service else {
            return;
        };
        let command = if self.playback == PlaybackState::Paused {
            Ok(service::Command::Resume)
        } else if self.playback != PlaybackState::Ready {
            return;
        } else {
            self.start_plan()
                .map(|config| service::Command::Start(Box::new(config)))
        };
        match command.and_then(|command| service.send(command)) {
            Ok(()) => {
                if self.playback == PlaybackState::Ready {
                    self.clear_live_state();
                    self.service_error = None;
                }
                self.service_busy = true;
                self.last_action = "正在启动识别".into();
            }
            Err(error) => {
                self.service_error = Some(error.clone());
                self.last_action = error
            }
        }
    }
    fn absorb_service(&mut self) {
        let events = self
            .service
            .as_ref()
            .map(|s| s.events.try_iter().collect::<Vec<_>>())
            .unwrap_or_default();
        for event in events {
            match event {
                service::Event::HistoryList(ids) => {
                    self.history_ids = ids;
                    self.history_requested = self
                        .history_requested
                        .filter(|id| self.history_ids.contains(id));
                    if self
                        .history_current
                        .is_some_and(|id| !self.history_ids.contains(&id))
                    {
                        self.history_current = None;
                        self.history_cues.clear();
                    }
                }
                service::Event::HistoryRead(id, cues) => {
                    if self.history_requested == Some(id) && self.history_ids.contains(&id) {
                        self.history_current = Some(id);
                        self.history_requested = None;
                        self.history_cues = cues;
                    }
                }
                service::Event::Exported => {
                    self.last_action = "已导出字幕".into();
                    self.notice = Some(self.last_action.clone());
                }
                service::Event::Meter(samples, level) => {
                    if self.playback == PlaybackState::Listening {
                        self.meter.push(samples, level);
                    }
                }
                service::Event::Closed => self.service_closed = true,
                service::Event::Prepared(ticket, result) => {
                    if ticket.strong_count() != 0
                        && let Some(load) = &mut self.preload
                    {
                        load.result = Some(result);
                    }
                }
                service::Event::Started(backend) => {
                    self.preload = None;
                    self.meter = CaptureMeter {
                        backend: Some(backend),
                        ..Default::default()
                    };
                    self.playback = PlaybackState::Listening;
                    self.service_busy = false;
                    self.last_action = format!("运行中 · {backend}");
                }
                service::Event::Error(error) => {
                    if self.playback == PlaybackState::Ready && self.service_busy {
                        self.preload = None;
                    }
                    self.service_busy = false;
                    self.service_error = Some(error.clone());
                    self.last_action = error;
                }
                service::Event::Live(event) => match event {
                    livetrans_live::LiveEvent::ResultsCleared => {
                        // A clear keeps the recognizer session and its ID counter.
                        let next = self.next_caption_id;
                        self.clear_captions();
                        self.next_caption_id = next;
                    }
                    livetrans_live::LiveEvent::Update(update) => {
                        // Dart `Session._changed` advances the reading-time
                        // scheduler with `live.stats.capturedMs` before it
                        // applies final results and the preview.
                        self.live_captions
                            .scheduler
                            .update_audio_clock(update.captured_audio_ms.round() as i64);
                        // A translation-only patch never owns the preview, including
                        // after a device switch or when its snapshot is empty.
                        let patch = !update.decoded
                            && !update.captions.is_empty()
                            && update.captions.iter().all(|c| {
                                self.caption_indices.contains_key(&(update.stream_id, c.id))
                            });
                        if !patch {
                            self.partial = update.partial.clone();
                            self.partial_translation = update.partial_translation.clone();
                        }
                        let mut next_id = self.next_caption_id;
                        for caption in update.captions {
                            let key = (update.stream_id, caption.id);
                            // Dart `RealtimePipeline._appendFinal` normalizes every final
                            // with `SemanticSegmenter.paragraphText` before it becomes a
                            // `RealtimeResult` (commas become spaces, thousands separators
                            // disappear, whitespace collapses). The Rust pipeline keeps
                            // emitting its final text verbatim, so apply the same mapping
                            // here, before the LiveCaptions/Legacy rows/export records are
                            // built. `caption.source` itself is not mutated.
                            let paragraph = SemanticSegmenter::paragraph_text(&caption.source);
                            if paragraph.is_empty() {
                                continue;
                            }
                            let existing = self.caption_indices.get(&key).copied();
                            let display_id = existing.map_or(next_id, |(_, id)| id);
                            let translation_status = if caption.translation.is_some() {
                                TranslationStatus::Translated
                            } else if caption.translation_error.is_some() {
                                TranslationStatus::Failed
                            } else {
                                TranslationStatus::Pending
                            };
                            // The live pipeline always trims translated text; None
                            // before translation and Some after the worker replies.
                            let result = RealtimeResult {
                                id: display_id.to_string(),
                                text: paragraph.clone(),
                                translation: caption.translation.clone().unwrap_or_default(),
                                translation_status,
                                start_ms: caption.start_ms,
                                end_ms: caption.end_ms,
                                language_code: "en".into(),
                                is_final: true,
                                speaker_id: caption.speaker_id.map(|id| id as i64),
                                ..RealtimeResult::default()
                            };
                            self.live_captions.final_result(&result);
                            let cue = Caption::new(
                                caption.start_ms,
                                caption.end_ms,
                                &paragraph,
                                "en",
                                caption.translation.as_deref().unwrap_or(""),
                            );
                            // Screen-only normalization (original Caption.displaySource /
                            // displayTranslation). `live_cues` above and all exports keep
                            // the raw caption pair.
                            let line = CaptionLine {
                                source: CaptionPostProcessor::display(&paragraph, false),
                                translation: CaptionPostProcessor::display(
                                    caption.translation.as_deref().unwrap_or(""),
                                    true,
                                ),
                                start_ms: caption.start_ms,
                            };
                            if let Some((index, _)) = existing {
                                self.captions[index] = line;
                                self.live_cues[index] = cue;
                            } else {
                                self.caption_indices
                                    .insert(key, (self.captions.len(), display_id));
                                next_id += 1;
                                self.captions.push(line);
                                self.live_cues.push(cue);
                            }
                            if let Some(error) = caption.translation_error {
                                self.last_action = format!("翻译失败：{error}");
                            }
                        }
                        let now = std::time::Instant::now();
                        if !patch && update.partial.trim().is_empty() {
                            // An explicit retraction ends the draft only; the draft
                            // slot is kept so a read final is never demoted and the
                            // previous paragraph stays below it.
                            self.presentation
                                .preview(&mut self.live_captions, None, now);
                        } else if !patch {
                            let preview = RealtimeResult {
                                id: next_id.to_string(),
                                // The Dart pipeline writes `paragraphText(preview)` into
                                // the partial before handing it to LiveCaptions: commas
                                // become spaces, thousands separators are removed and
                                // whitespace collapses while the sentence is still live.
                                // Keep `self.partial` raw; only the display preview is
                                // formatted, matching the original rendering path.
                                text: SemanticSegmenter::paragraph_text(&update.partial),
                                translation: update.partial_translation.clone(),
                                translation_status: update.partial_translation_status,
                                start_ms: update.partial_start_ms,
                                end_ms: update.partial_end_ms,
                                language_code: "en".into(),
                                is_final: false,
                                speaker_id: update.current_speaker_id.map(|id| id as i64),
                                ..RealtimeResult::default()
                            };
                            self.presentation
                                .preview(&mut self.live_captions, Some(preview), now);
                        }
                        self.next_caption_id = next_id;
                        self.presentation.publish(&mut self.live_captions, now);
                    }
                    livetrans_live::LiveEvent::StreamState { state, .. } => {
                        if !self.source_switch.is_switching() {
                            self.service_busy = false;
                        }
                        match state {
                            livetrans_audio::CaptureRunState::Paused => {
                                self.playback = PlaybackState::Paused
                            }
                            livetrans_audio::CaptureRunState::Running => {
                                self.playback = PlaybackState::Listening
                            }
                            _ => {}
                        }
                    }
                    livetrans_live::LiveEvent::Stopped { reason } => {
                        self.playback = PlaybackState::Ready;
                        self.source_switch.stopped();
                        self.meter = CaptureMeter::default();
                        self.service_busy = false;
                        self.partial.clear();
                        self.partial_translation.clear();
                        self.presentation = Default::default();
                        self.live_captions.finish();
                        self.last_action = format!("已停止：{reason}");
                    }
                    livetrans_live::LiveEvent::Error { stage, message } => {
                        self.service_error = Some(format!("{stage}: {message}"));
                        if stage == "switch_source" {
                            let step = self.source_switch.failed();
                            let has_message = step.message.is_some();
                            self.apply_source_switch(step);
                            if !has_message {
                                self.last_action = format!("{stage}: {message}");
                            }
                            self.service_busy = self.source_switch.is_switching();
                        } else {
                            self.service_busy = false;
                            self.last_action = format!("{stage}: {message}")
                        }
                    }
                    livetrans_live::LiveEvent::AudioGap {
                        missing_samples, ..
                    } => self.last_action = format!("音频缺口：{missing_samples} 个样本"),
                    livetrans_live::LiveEvent::Speaker(update) => {
                        self.last_action = format!(
                            "说话人 {}：S{}（{}）",
                            if update.initial { "识别" } else { "切换" },
                            update.speaker_id + 1,
                            update.boundary_ms
                        );
                    }
                    livetrans_live::LiveEvent::StreamStarted { descriptor, .. } => {
                        let actual = match descriptor.source {
                            livetrans_audio::AudioSource::System => AudioSource::System,
                            livetrans_audio::AudioSource::Microphone => AudioSource::Microphone,
                        };
                        let step = self.source_switch.succeeded(actual);
                        let had_preference = step.preference.is_some();
                        self.apply_source_switch(step);
                        self.service_busy = self.source_switch.is_switching();
                        if !had_preference {
                            // A confirmed switch has already set the preference
                            // optimistically; persist the confirmed result now.
                            self.persist_desktop();
                        }
                    }
                },
            }
        }
    }
}
impl App for ProbeApp {
    fn close_requested(&mut self, window: Window) -> bool {
        if window == Self::overlay_window() && !self.exiting {
            self.capture_window_bounds();
            self.remember_overlay(false);
        }
        if window != Window::MAIN || self.persistence.is_none() {
            return true;
        }
        self.capture_window_bounds();
        if self.service_closed {
            return true;
        }
        if self.tray_close_needs_install_retry()
            && let Some(waker) = self.app_waker.clone()
        {
            match platform::Tray::start(waker) {
                Ok(tray) => self.tray = Some(tray),
                Err(error) => self.last_action = error,
            }
        }
        // `desktop_host.cpp::WM_CLOSE`: hide when the tray icon is installed, else
        // minimize only while capture is active, else exit. `busy_` disables menu
        // commands but does not make a close-to-tray by itself.
        if self.prefs.tray && (self.tray.is_some() || self.playback != PlaybackState::Ready) {
            self.hide_requested = true;
            if let Some(waker) = &self.app_waker {
                waker.wake();
            }
        } else {
            self.begin_shutdown();
        }
        false
    }
    fn update(&mut self, app: &mut cpui::AppControl<'_>) {
        self.app_waker = Some(app.waker());
        if self.persistence.is_some()
            && self.service.is_none()
            && !self.exiting
            && !self.service_closed
        {
            self.check_selected(app.waker());
            self.service = Some(service::Service::spawn(app.waker()));
            if let (Some(service), Some(p)) = (&self.service, &self.persistence)
                && let Err(error) = service.send(service::Command::ConfigureHistory(
                    p.history_root.clone(),
                    self.prefs.remember,
                ))
            {
                self.last_action = error;
            }
        }
        self.absorb_service();
        self.prepare_model();
        if self.exiting
            && self
                .service
                .as_ref()
                .is_some_and(service::Service::is_finished)
        {
            self.service_closed = true;
        }
        if self.exiting
            && !self.shutdown_sent
            && let Some(service) = &self.service
        {
            match service.send(service::Command::Shutdown) {
                Ok(()) => self.shutdown_sent = true,
                Err(error) => {
                    self.last_action = error;
                    app.waker().wake();
                }
            }
        }
        if self.persistence.is_some() && !self.tray_attempted {
            self.tray_attempted = true;
            match platform::Tray::start(app.waker()) {
                Ok(tray) => self.tray = Some(tray),
                Err(error) => {
                    self.service_error = Some(error.clone());
                    self.last_action = error;
                }
            }
        }
        let tray_commands = self
            .tray
            .as_ref()
            .map(|t| t.events.try_iter().collect::<Vec<_>>())
            .unwrap_or_default();
        for command in tray_commands {
            match command {
                platform::TrayCommand::Open => {
                    self.hide_requested = false;
                    app.show_window(Window::MAIN);
                    app.focus_window(Window::MAIN);
                }
                platform::TrayCommand::Exit => self.begin_shutdown(),
                platform::TrayCommand::Toggle | platform::TrayCommand::Pause => {
                    self.tray_transport(command)
                }
                platform::TrayCommand::Overlay => {
                    let visible = self
                        .overlay_request
                        .unwrap_or_else(|| app.windows().contains(&Self::overlay_window()));
                    self.overlay_request = Some(!visible);
                }
                platform::TrayCommand::Unavailable => {
                    self.tray.take();
                    // `desktop_host.cpp::Handle`: after TaskbarCreated, if NIM_ADD
                    // fails and the main window is hidden, SW_SHOWMINNOACTIVE it
                    // and deliver exactly this error; a visible main window is
                    // left alone and no error is sent.
                    if tray_reinstall_failure_requires_recovery(app.is_window_visible(Window::MAIN))
                    {
                        app.show_window(Window::MAIN);
                        app.minimize_window(Window::MAIN);
                        self.last_action = "系统托盘已断开，请通过任务栏恢复主窗口".into();
                        self.service_error = Some(self.last_action.clone());
                    }
                }
            }
        }
        // AppControl queues native opens/closes until after update. The tray
        // thread must already see the requested state if the main view is hidden.
        let mut overlay_visible = app.windows().contains(&Self::overlay_window());
        if let Some(visible) = self.overlay_request.take()
            && !self.exiting
            && visible != overlay_visible
        {
            self.remember_overlay(visible);
            overlay_visible = visible;
            self.overlay_drag = None;
            self.overlay_scroll = Default::default();
            if !overlay_visible {
                self.capture_window_bounds();
                app.close_window(Self::overlay_window());
            } else {
                let (w, h) = overlay_size(&self.prefs);
                let mut options = overlay_options_for(self.appearance(), 14.0).size(w, h);
                if let Some((x, y)) = self.overlay_position {
                    options = options.position(x, y);
                }
                app.open_window(Self::overlay_window(), options);
            }
        }
        if self.hide_requested {
            self.hide_requested = false;
            if self.tray.is_some() {
                app.hide_window(Window::MAIN);
            } else {
                app.minimize_window(Window::MAIN);
            }
        }
        // Hidden meter frames must not wake the overlay or the settings page.
        // Caption and translation events have their own wake path.
        if let Some(service) = &self.service {
            service.set_meter_visible(
                self.page == Page::Live
                    && app.is_window_visible(Window::MAIN)
                    && !app.is_window_minimized(Window::MAIN),
            );
        }
        self.update_tray(overlay_visible);
        if self.service_closed || (app.windows().is_empty() && self.persistence.is_none()) {
            self.service.take();
            app.quit();
        }
    }

    fn ui(&mut self, ui: &mut Ui<'_>) {
        if self
            .copy_feedback_until
            .is_some_and(|until| ui.elapsed() >= until)
        {
            self.copy_feedback_until = None;
        }
        if let Some(until) = self.copy_feedback_until {
            ui.request_repaint_after(until.saturating_sub(ui.elapsed()));
        }
        if let Some(wait) = self
            .presentation
            .tick(&mut self.live_captions, std::time::Instant::now())
        {
            ui.request_repaint_after(wait);
        }
        if self.render_overlay || ui.window() == Self::overlay_window() {
            self.overlay_ui(ui);
            return;
        }
        if let Some(message) = self.notice.take() {
            ui.toast(message).success();
        }
        self.restore_and_track_window(ui);
        if self.persistence.is_some()
            && self.overlay_position.is_none()
            && let Some(monitor) = ui.window_monitor()
        {
            let area = monitor.work_area;
            let (overlay_width, overlay_height) = overlay_size(&self.prefs);
            self.overlay_position = Some((
                area.x + ((area.w - overlay_width) / 2.0).max(0.0),
                area.y + (area.h - overlay_height - 48.0).max(0.0),
            ));
        }
        // The first main frame establishes the monitor and restored bounds.
        // Queue this once, without initiating capture or reopening on repaint.
        if self.overlay_start_pending
            && !self.exiting
            && let Some(waker) = &self.app_waker
        {
            self.overlay_start_pending = false;
            self.overlay_request = Some(true);
            waker.wake();
        }
        ui.set_appearance(self.appearance());
        let theme = ui.theme();
        let (window_width, window_height) = ui.window_size();
        let page_metrics = workspace_page_metrics(window_width, window_height, self.page);
        ui.column()
            .fill()
            .w_fill()
            .bg(theme.background)
            .children(|ui| {
                self.title_bar(ui, &theme);
                let issue = if self.page == Page::Live {
                    self.model_issue()
                } else {
                    None
                };
                let checking = issue.is_some() && self.selected_model_busy();
                if let Some(error) = issue.as_ref().or(self.service_error.as_ref()).cloned() {
                    ui.row()
                        .w_fill()
                        .px(page_metrics.horizontal_margin)
                        .items_center()
                        .gap(10)
                        .children(|ui| {
                            ui.column().w_fill().children(|ui| {
                                ui.text(&error)
                                    .line_clamp(2)
                                    .text_size(13)
                                    .text_color(if checking {
                                        theme.muted_foreground
                                    } else {
                                        theme.danger
                                    })
                                    .tooltip(&error);
                            });
                            if self.page == Page::Live && ui.button("前往设置").ghost().clicked()
                            {
                                self.switch_page(Page::Settings);
                            }
                            if issue.is_none() && ui.button("关闭提示").ghost().clicked() {
                                self.service_error = None;
                            }
                        });
                }
                ui.column().w_fill().h_fill().items_center().children(|ui| {
                    ui.column()
                        .w_fill()
                        .h_fill()
                        .max_w(page_metrics.max_width)
                        .px(page_metrics.horizontal_margin)
                        .pt(page_metrics.top_padding)
                        .pb(page_metrics.bottom_padding)
                        .gap(if self.persistence.is_some() && self.page == Page::Live {
                            0
                        } else {
                            14
                        })
                        .children(|ui| match self.page {
                            Page::Live => self.live_page(ui, &theme),
                            Page::History => self.history_page(ui, &theme),
                            Page::Settings => self.settings_page(ui, &theme),
                        });
                });
            });
        self.document_dialogs(ui);
        if self.persistence.is_some() {
            self.model_log(ui);
        }
    }
}

/// Original LiveTrans uses the bundled HarmonyOS Sans SC family in three weights. CPUI keeps
/// its own platform fallbacks after these faces, so symbols and emoji still resolve.
pub fn embedded_fonts() -> FontSet {
    let mut fonts = FontSet::default();
    fonts.ui = vec![
        FontSpec::Bytes(FONT_REGULAR),
        FontSpec::Bytes(FONT_MEDIUM),
        FontSpec::Bytes(FONT_BOLD),
    ];
    fonts.mono = vec![FontSpec::Bytes(FONT_REGULAR)];
    fonts.cjk_language = Some("zh-CN".to_owned());
    fonts
}

pub fn light_theme(font_size: f32) -> Theme {
    app_color_theme(Theme::light(), &AppTheme::new(false).colors, font_size)
}

pub fn dark_theme(font_size: f32) -> Theme {
    app_color_theme(Theme::dark(), &AppTheme::new(true).colors, font_size)
}

/// One focusable target spans the label, the whitespace and the chevron.
fn caption_style_entry(ui: &mut Ui<'_>) -> bool {
    let label = "字幕样式";
    let row = ui
        .canvas(Sizing::FILL, 40.)
        .rounded(6.)
        .focusable()
        .keys(&[Key::Enter, Key::Space])
        .aria_role(cpui::accesskit::Role::Button)
        .aria_label(label)
        .paint(|p| {
            let (w, h) = p.size();
            let theme = *p.theme();
            if p.response().hovered() {
                p.rounded(Rect::new(0., 0., w, h), 6., theme.muted);
            }
            p.text(Font::ui(14.), (0., (h - 18.) / 2.), label, theme.foreground);
            p.icon(
                IconName::ChevronRight,
                Rect::new(w - 29., (h - 18.) / 2., 18., 18.),
                theme.muted_foreground,
            );
        });
    row.clicked() || ui.key_pressed_on(&row, Key::Enter) || ui.key_pressed_on(&row, Key::Space)
}

/// Both the name and the trailing radio select a model. Keep the middle
/// actions independent so downloading or cancelling never changes the choice.
fn model_row(
    ui: &mut Ui<'_>,
    model: RecognitionModel,
    choice: &mut Option<RecognitionModel>,
    locked: bool,
    details: impl FnOnce(&mut Ui<'_>),
) {
    ui.separator();
    ui.row().w_fill().items_center().gap(8).children(|ui| {
        let name = format!("{} ({})", model.short_label(), model.full_name());
        if ui.button(name).ghost().disabled(locked).clicked() {
            *choice = Some(model);
        }
        ui.spacer();
        details(ui);
        let mut theme = ui.theme();
        theme.font_size = 18.; // CPUI draws the radio at font size + 2 px.
        ui.with_theme(theme, |ui| {
            ui.radio(choice, Some(model), "")
                .aria_label(model.short_label())
                .disabled(locked);
        });
    });
}

fn settings_switch(ui: &mut Ui<'_>, label: &str, value: &mut bool) -> bool {
    ui.switch(value, "")
        .min_w(46)
        .min_h(36)
        .aria_label(label)
        .changed()
}

fn settings_choice<V: Clone + PartialEq>(
    ui: &mut Ui<'_>,
    label: &str,
    value: &mut V,
    choices: &[(V, &str)],
    locked: bool,
) -> bool {
    ui.with_theme(choice_select_theme(ui.theme()), |ui| {
        ui.select(value, choices)
            .w(152)
            .large()
            .aria_label(label)
            .disabled(locked)
            .changed()
    })
}

/// Flutter's `Choice` is a 40-pixel field with a 14-pixel label, 12-pixel side
/// padding and radius 6. CPUI's Large select has the 40-pixel height, but its
/// label is 15 pixels and its spacing is derived from the theme. Scope a
/// compatible theme to all settings selects so the longer choice is not
/// truncated.
fn choice_select_theme(mut theme: Theme) -> Theme {
    theme.font_size -= 1.0;
    theme.spacing = 12.0 * 14.0 / (2.25 * 12.0);
    theme.radius = 6.0;
    theme
}

/// CPUI `Color::hex` takes an opaque `0xRRGGBB`; `AppColorScheme` carries the
/// Dart `0xAARRGGBB` values. Every explicit app colour role is opaque (the
/// only transparent role is `surface_tint`, which is not mapped to a widget
/// colour), so the alpha byte is dropped here.
fn opaque_argb(rgb: u32) -> Color {
    Color::hex(rgb & 0x00ff_ffff)
}

/// Apply the portable `AppTheme.make(brightness)` roles to CPUI's widget
/// palette. The mapping follows the roles of the Flutter widgets the probe
/// replaces:
/// - scaffold background -> `surface_container_lowest`
/// - text/ink -> `on_surface`, secondary ink -> `on_surface_variant`
/// - cards/inputs (`surface`) -> `surface_container_low`
/// - subtle fills (`muted`) -> `surface_container_high`
/// - dividers and borders -> `outline_variant`, stronger lines -> `outline`
/// - buttons/selection -> `primary` (with CPUI's derived hover/active/ring)
/// - neutral buttons/badges -> `secondary_container` /
///   `on_secondary_container`
///
/// Material 3 derived roles that the Dart theme leaves to `ColorScheme.fromSeed`
/// (danger/success/warning/tooltip/inverse surface) keep CPUI's defaults.
fn app_color_theme(mut base: Theme, colors: &AppColorScheme, font_size: f32) -> Theme {
    let accent = opaque_argb(colors.primary);
    base = base.with_accent(accent).with_font_size(font_size);
    base.background = opaque_argb(colors.scaffold_background());
    base.foreground = opaque_argb(colors.ink());
    base.surface = opaque_argb(colors.surface_container_low);
    base.muted = opaque_argb(colors.surface_container_high);
    base.muted_foreground = opaque_argb(colors.on_surface_variant);
    base.border = opaque_argb(colors.outline_variant);
    base.border_strong = opaque_argb(colors.outline);
    base.accent_foreground = opaque_argb(colors.on_primary);
    base.secondary = opaque_argb(colors.secondary_container);
    base.secondary_foreground = opaque_argb(colors.on_secondary_container);
    base.selection = accent.alpha(SELECTION_ALPHA);
    base.radius = CONTROL_RADIUS as f32;
    base.radius_lg = PANEL_RADIUS as f32;
    base
}

/// Logical size of the floating captions window from the saved preferences,
/// mirroring `Session.resizeCaptionWindow` and
/// `CaptionStream.preferredHeight` in the original app: width is clamped to
/// 300..=1800 and height is fitted to whole caption rows by
/// `CaptionWindowMetrics` (0 requests the minimum height for the current
/// font size and display mode). The probe used to hard-code 860 x 152 and
/// ignored font size, mode, alignment, colour, opacity and both dimensions.
pub fn overlay_size(prefs: &DesktopPreferences) -> (f32, f32) {
    let width = prefs.width.clamp(300, 1800) as f32;
    let height = CaptionWindowMetrics::new(prefs.size, prefs.mode)
        .fit(prefs.height)
        .ceil() as f32;
    (width, height)
}

pub fn overlay_options() -> Options {
    let (width, height) = overlay_size(&DesktopPreferences::default());
    Options::new("LiveTrans · 悬浮字幕")
        .icon(app_icon())
        .size(width, height)
        .resizable(false)
        .decorations(false)
        .transparent(true)
        .always_on_top(true)
        .focused(false)
        .skip_taskbar(true)
}

/// Window options for the floating captions. It is a separate CPUI window,
/// so it needs its own copies of the saved appearance, the app's two themes,
/// and the bundled fonts; `Context::new` does not inherit them from the main
/// window.
pub fn overlay_options_for(appearance: Appearance, font_size: f32) -> Options {
    overlay_options()
        .appearance(appearance)
        .locale(Locale::zh_cn())
        .fonts(embedded_fonts())
        .themes(light_theme(font_size), dark_theme(font_size))
}

fn app_icon() -> Bitmap {
    Bitmap::from_png(platform::app_icon_png().expect("32px Windows icon"))
        .expect("embedded Windows app icon is PNG")
}

fn desktop_window_options(
    title: &str,
    appearance: Appearance,
    font_size: f32,
) -> Result<Options, String> {
    let icon = app_icon();
    Ok(Options::new(title)
        .size(INITIAL_WINDOW_WIDTH, INITIAL_WINDOW_HEIGHT)
        .min_size(INITIAL_WINDOW_MIN_WIDTH, INITIAL_WINDOW_MIN_HEIGHT)
        // `main.cpp` centres the first window on the primary monitor; CPUI
        // defaults to `centered == false` and no explicit position.
        .centered()
        .decorations(false)
        .appearance(appearance)
        .locale(Locale::zh_cn())
        .icon(icon)
        .fonts(embedded_fonts())
        .themes(light_theme(font_size), dark_theme(font_size)))
}

/// Options used by the original feasibility probe. The custom title bar is drawn by CPUI itself.
pub fn desktop_options(appearance: Appearance, font_size: f32) -> Result<Options, String> {
    desktop_window_options("LiveTrans · CPUI 可行性探针", appearance, font_size)
}

/// Options for the persistent CPUI shell that is incrementally replacing the original desktop.
pub fn desktop_shell_options(appearance: Appearance, font_size: f32) -> Result<Options, String> {
    desktop_window_options(APP_TITLE, appearance, font_size)
}

#[derive(Debug, Clone)]
pub struct RenderEvidence {
    pub file: &'static str,
    pub width: u32,
    pub height: u32,
    pub opaque: bool,
}

fn save_png(path: &Path, snapshot: &Snapshot, transparent: bool) -> Result<(), String> {
    let file = std::fs::File::create(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let writer = std::io::BufWriter::new(file);
    let mut encoder = png::Encoder::new(writer, snapshot.width, snapshot.height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header().map_err(|e| e.to_string())?;
    let mut rgba = Vec::with_capacity(snapshot.pixels.len() * 4);
    for &pixel in &snapshot.pixels {
        let alpha = if transparent {
            (pixel >> 24) as u8
        } else {
            0xff
        };
        rgba.extend_from_slice(&[(pixel >> 16) as u8, (pixel >> 8) as u8, pixel as u8, alpha]);
    }
    writer.write_image_data(&rgba).map_err(|e| e.to_string())?;
    Ok(())
}

fn render_case(
    directory: &Path,
    file: &'static str,
    app: &mut ProbeApp,
    (width, height): (f32, f32),
    scale: f32,
    theme: Theme,
    transparent: bool,
) -> Result<RenderEvidence, String> {
    let fonts = embedded_fonts();
    let mut target =
        Offscreen::with_fonts(width, height, scale, &fonts).map_err(|e| e.to_string())?;
    if transparent {
        target = target.transparent(true);
    }
    let mut ctx = Context::new(theme);
    ctx.frame(&mut target, app);
    let snapshot = target.snapshot();
    save_png(&directory.join(file), snapshot, transparent)?;
    Ok(RenderEvidence {
        file,
        width: snapshot.width,
        height: snapshot.height,
        opaque: !transparent,
    })
}

/// Render evidence through CPUI's own CPU renderer without relying on OS screenshots.
pub fn render_evidence(directory: &Path) -> Result<Vec<RenderEvidence>, String> {
    std::fs::create_dir_all(directory).map_err(|e| e.to_string())?;
    let mut evidence = Vec::new();

    let mut app = ProbeApp::new();
    app.page = Page::Live;
    app.prefs.theme = 1;
    evidence.push(render_case(
        directory,
        "live-light-1x.png",
        &mut app,
        (MAIN_WIDTH, MAIN_HEIGHT),
        1.0,
        light_theme(14.0),
        false,
    )?);

    let mut app = ProbeApp::new();
    app.page = Page::Live;
    app.prefs.theme = 1;
    evidence.push(render_case(
        directory,
        "live-light-125pct.png",
        &mut app,
        (MAIN_WIDTH, MAIN_HEIGHT),
        1.25,
        light_theme(14.0),
        false,
    )?);

    // Black text on a white page hides the white caption outline. Yellow
    // captions on the light page show the contrasting black outline the
    // original `captionTextShadows` paints behind the live transcript.
    let mut app = ProbeApp::new();
    app.page = Page::Live;
    app.prefs.theme = 1;
    app.prefs.color = CaptionColor::YELLOW;
    evidence.push(render_case(
        directory,
        "live-light-yellow-shadow-1x.png",
        &mut app,
        (MAIN_WIDTH, MAIN_HEIGHT),
        1.0,
        light_theme(14.0),
        false,
    )?);

    let mut app = ProbeApp::new();
    app.page = Page::Live;
    app.prefs.theme = 1;
    app.captions.clear();
    evidence.push(render_case(
        directory,
        "live-empty-ready-1x.png",
        &mut app,
        (MAIN_WIDTH, MAIN_HEIGHT),
        1.0,
        light_theme(14.0),
        false,
    )?);

    let mut app = ProbeApp::new();
    app.page = Page::Live;
    app.prefs.theme = 1;
    app.prefs.audio_source = AudioSource::Microphone;
    app.playback = PlaybackState::Listening;
    app.captions.clear();
    evidence.push(render_case(
        directory,
        "live-empty-listening-mic-1x.png",
        &mut app,
        (MAIN_WIDTH, MAIN_HEIGHT),
        1.0,
        light_theme(14.0),
        false,
    )?);

    let mut app = ProbeApp::new();
    app.page = Page::Live;
    app.prefs.theme = 1;
    app.playback = PlaybackState::Paused;
    app.captions.clear();
    evidence.push(render_case(
        directory,
        "live-empty-paused-1x.png",
        &mut app,
        (MAIN_WIDTH, MAIN_HEIGHT),
        1.0,
        light_theme(14.0),
        false,
    )?);

    let mut app = ProbeApp::new();
    app.page = Page::Live;
    app.prefs.theme = 1;
    app.service_busy = true;
    app.captions.clear();
    evidence.push(render_case(
        directory,
        "live-empty-preparing-1x.png",
        &mut app,
        (MAIN_WIDTH, MAIN_HEIGHT),
        1.0,
        light_theme(14.0),
        false,
    )?);

    let mut app = ProbeApp::new();
    app.page = Page::Live;
    app.prefs.theme = 1;
    app.service_error = Some("识别服务暂不可用（探针模拟）".to_owned());
    app.captions.clear();
    evidence.push(render_case(
        directory,
        "live-empty-unavailable-1x.png",
        &mut app,
        (MAIN_WIDTH, MAIN_HEIGHT),
        1.0,
        light_theme(14.0),
        false,
    )?);

    let mut app = ProbeApp::new();
    app.page = Page::Settings;
    evidence.push(render_case(
        directory,
        "settings-dark-150pct.png",
        &mut app,
        (MAIN_WIDTH, MAIN_HEIGHT),
        1.5,
        dark_theme(16.0),
        false,
    )?);

    let mut app = ProbeApp::new();
    app.page = Page::Settings;
    app.caption_settings_open = true;
    evidence.push(render_case(
        directory,
        "caption-settings-dark-150pct.png",
        &mut app,
        (MAIN_WIDTH, MAIN_HEIGHT),
        1.5,
        dark_theme(16.0),
        false,
    )?);

    let mut app = ProbeApp::new();
    app.render_overlay = true;
    let overlay_dimensions = overlay_size(&app.prefs);
    evidence.push(render_case(
        directory,
        "overlay-transparent.png",
        &mut app,
        overlay_dimensions,
        1.0,
        dark_theme(14.0),
        true,
    )?);

    // Center alignment must go through the text layout, not the column's
    // cross-axis alignment: the sample is long enough to wrap both languages.
    let mut app = ProbeApp::new();
    app.render_overlay = true;
    app.prefs.align = CaptionAlign::Center;
    app.captions = vec![CaptionLine::new(
        "Today we will review the budget and discuss our next product release with everyone.",
        "今天我们将审查预算，并和大家讨论下一个产品发布。",
    )];
    let centered_dimensions = overlay_size(&app.prefs);
    evidence.push(render_case(
        directory,
        "overlay-centered-transparent.png",
        &mut app,
        centered_dimensions,
        1.0,
        dark_theme(14.0),
        true,
    )?);

    // `paintCaptionBackground` special-cases an opacity of exactly zero: it
    // adds an eight-pixel even-odd frame at 1/255 alpha to preserve the
    // original window's Win32 edge hit-testing. This case makes the otherwise
    // almost invisible frame inspectable in an offscreen snapshot.
    let mut app = ProbeApp::new();
    app.render_overlay = true;
    app.prefs.opacity = 0.0;
    let zero_opacity_dimensions = overlay_size(&app.prefs);
    evidence.push(render_case(
        directory,
        "overlay-zero-opacity-transparent.png",
        &mut app,
        zero_opacity_dimensions,
        1.0,
        dark_theme(14.0),
        true,
    )?);

    // `paintCaption` returns before painting either the panel or close button
    // when the bounds are at most 40 px wide or 12 px tall.
    let mut app = ProbeApp::new();
    app.render_overlay = true;
    evidence.push(render_case(
        directory,
        "overlay-small-bounds-transparent.png",
        &mut app,
        (40.0, 12.0),
        1.0,
        dark_theme(14.0),
        true,
    )?);

    Ok(evidence)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Use a packaged runtime and real-time PCM. Time the first frame where
    /// every wrapped Chinese line of a final lies inside the overlay clip.
    #[test]
    #[ignore = "requires LIVETRANS_RESOURCE_ROOT and LIVETRANS_TEST_WAV"]
    fn rendered_finals() {
        use livetrans_live::LiveEvent;
        let root = service::resource_root();
        let wav = PathBuf::from(std::env::var_os("LIVETRANS_TEST_WAV").unwrap());
        let pcm = livetrans_pipeline::read_pcm_wav(&wav).unwrap();
        let model = match std::env::var("LIVETRANS_TEST_MODEL").as_deref() {
            Ok("large") => RecognitionModel::Large,
            _ => RecognitionModel::Base,
        };
        let plan = service::plan(&root, &root, model, AudioSource::System, 4).unwrap();
        let mut app = ProbeApp::new();
        app.clear_live_state();
        app.playback = PlaybackState::Listening;
        app.render_overlay = true;
        let (service, tx) = service::Service::feed();
        app.service = Some(service);
        if let Ok(width) = std::env::var("LIVETRANS_TEST_OVERLAY_WIDTH") {
            app.prefs.width = width.parse().unwrap();
        }
        let (w, h) = overlay_size(&app.prefs);
        eprintln!("[overlay] {w}x{h} size={}", app.prefs.size);
        let fonts = embedded_fonts();
        let mut target = Offscreen::with_fonts(w, h, 1., &fonts)
            .unwrap()
            .transparent(true);
        let mut ctx = Context::new(dark_theme(14.));
        ctx.frame(&mut target, &mut app);
        let mut count = 0;
        use std::time::{Duration, Instant};
        let clock = std::sync::Arc::new(std::sync::OnceLock::new());
        let origin = clock.clone();
        let (send, receive) = std::sync::mpsc::channel();
        let worker = std::thread::spawn(move || {
            plan.run(|config| {
                livetrans_live::replay_pcm(
                    &config,
                    &pcm,
                    || {
                        origin.get_or_init(Instant::now);
                    },
                    |event| {
                        if matches!(event, LiveEvent::Update(_) | LiveEvent::Error { .. }) {
                            let _ = send.send(event);
                        }
                    },
                )
            })
            .unwrap()
        });
        let mut pending = std::collections::BTreeMap::new();
        let mut wake = None;
        let mut frames = 0;
        let mut done = false;
        loop {
            let wait = wake.map_or(Duration::from_secs(120), |t: Instant| {
                t.saturating_duration_since(Instant::now())
            });
            let event = if done {
                if wake.is_none() {
                    break;
                }
                std::thread::sleep(wait);
                None
            } else {
                match receive.recv_timeout(wait) {
                    Ok(event) => Some(event),
                    Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                        done = true;
                        continue;
                    }
                    Err(_) => {
                        assert!(wake.is_some(), "audio replay stalled");
                        None
                    }
                }
            };
            if let Some(event) = event {
                if let LiveEvent::Error { message, .. } = event {
                    panic!("{message}");
                }
                if let LiveEvent::Update(ref update) = event {
                    for c in &update.captions {
                        if let Some(text) = &c.translation {
                            let expected = CaptionPostProcessor::display(text, true);
                            assert!(!expected.is_empty());
                            let ms = clock.get().unwrap().elapsed().as_millis();
                            eprintln!("[ready] id={} wall={ms}", c.id);
                            pending.insert(c.id.to_string(), (c.source.clone(), expected));
                        }
                    }
                }
                tx.send(service::Event::Live(event)).unwrap();
                app.absorb_service();
            }
            // Paint updates, fades and glides on the UI thread. The PCM and MT
            // workers continue independently while the viewport is scrolling.
            let start = Instant::now();
            let output = ctx.frame(&mut target, &mut app);
            frames += 1;
            wake = if output.repaint {
                Some(start + Duration::from_millis(16))
            } else {
                output.wake
            };
            if pending.is_empty() {
                continue;
            }
            let wall = clock.get().unwrap().elapsed().as_millis();
            let stream = &app.overlay_stream;
            let line_height = app.prefs.size as f32 * 1.24;
            let motion = app.overlay_scroll.painted_frame();
            for (i, top) in stream.visible_positions() {
                let row = stream.item(i);
                let id = &row.segment_id;
                let Some((source, expected)) = pending.get(id) else {
                    continue;
                };
                if row.translation_status != TranslationStatus::Translated
                    || row.display_translation() != *expected
                {
                    continue;
                }
                let p = &app.overlay_paragraphs[id];
                assert_eq!(row.revision, p.revision);
                let mut painted = Vec::new();
                p.visible_lines(
                    (top - CAPTION_HEADER) as f32,
                    stream.viewport as f32,
                    Some(motion),
                    app.presentation.opacity(id, Instant::now()),
                    &mut painted,
                );
                let mut translated = p.lines.iter().filter(|line| line.translation).peekable();
                if translated.peek().is_none()
                    || !translated.all(|line| {
                        let y = (top - CAPTION_HEADER) as f32 + line.top + motion.shift;
                        y >= -0.01
                            && y + line_height <= stream.viewport as f32 + 0.01
                            && painted.iter().any(|&(at, alpha, text)| {
                                at == y && alpha > 0. && text == line.text
                            })
                    })
                {
                    continue;
                }
                assert!(
                    app.live_display_rows()
                        .iter()
                        .any(|r| r.segment_id == *id && r.translation == *expected)
                );
                eprintln!("[frame] id={id} wall={wall} {source} => {expected}");
                count += 1;
                pending.remove(id);
            }
        }
        let (metrics, backend) = worker.join().unwrap();
        eprintln!(
            "[rendered] {model:?} {backend:?} {count} frames={frames} decodes={} decode_ms={}",
            metrics.decodes, metrics.decode_ms_total
        );
        assert!(pending.is_empty(), "incomplete on screen: {pending:?}");
        assert!(count > 0);
        assert_eq!(count, metrics.finalized_captions);
    }

    // Driven by windows_test.py in a separate process. The production tray
    // sends real commands to an isolated channel, never an audio device.
    #[cfg(windows)]
    #[test]
    fn native_tray_transport_fixture() {
        if std::env::var("LIVETRANS_TRAY_FIXTURE").as_deref() != Ok("1") {
            return;
        }
        use livetrans_audio::CaptureRunState;
        use livetrans_live::LiveEvent;
        use service::{Command, Event};
        let mut app = ProbeApp::new();
        let (service, tx, rx) = service::Service::feed_with_commands();
        app.service = Some(service);
        app.model = RecognitionModel::Base;
        app.tray = Some(platform::Tray::start(cpui::Waker::new(|| {})).unwrap());
        app.update_tray(false);
        for expected in ["start", "pause", "resume", "stop"] {
            let requested = app
                .tray
                .as_ref()
                .unwrap()
                .events
                .recv_timeout(std::time::Duration::from_secs(20))
                .unwrap();
            app.tray_transport(requested);
            assert!(app.service_busy, "{expected} {:?}", app.service_error);
            app.update_tray(false);
            // Busy requests may arrive after an old menu closes.
            app.tray_transport(platform::TrayCommand::Toggle);
            let ack = match (expected, rx.try_recv().unwrap()) {
                ("start", Command::Start(cfg)) => {
                    assert!(cfg.primary.pipeline.cpu_asr.is_some());
                    Event::Started(livetrans_engine::Backend::Cpu)
                }
                ("pause", Command::Pause) => Event::Live(LiveEvent::StreamState {
                    stream_id: 1,
                    state: CaptureRunState::Paused,
                }),
                ("resume", Command::Resume) => Event::Live(LiveEvent::StreamState {
                    stream_id: 1,
                    state: CaptureRunState::Running,
                }),
                ("stop", Command::Stop) => Event::Live(LiveEvent::Stopped {
                    reason: "test".into(),
                }),
                _ => panic!("unexpected transport command for {expected}"),
            };
            assert!(rx.try_recv().is_err());
            tx.send(ack).unwrap();
            app.absorb_service();
            app.update_tray(false);
            assert!(!app.service_busy);
            eprintln!("tray command {expected} acknowledged, {:?}", app.playback);
        }
        assert_eq!(app.playback, PlaybackState::Ready);
    }

    #[test]
    fn tray_transport_ignores_busy_pauses_and_stops_only_once() {
        let mut app = ProbeApp::new();
        let (service, _tx, rx) = service::Service::feed_with_commands();
        app.service = Some(service);
        app.tray_transport(platform::TrayCommand::Pause);
        assert!(rx.try_recv().is_err());
        app.playback = PlaybackState::Listening;
        app.tray_transport(platform::TrayCommand::Pause);
        app.tray_transport(platform::TrayCommand::Toggle);
        assert!(matches!(rx.try_recv(), Ok(service::Command::Pause)));
        assert!(rx.try_recv().is_err());
        app.service_busy = false;
        app.playback = PlaybackState::Paused;
        app.tray_transport(platform::TrayCommand::Pause);
        assert!(matches!(rx.try_recv(), Ok(service::Command::Resume)));
        app.service_busy = false;
        app.tray_transport(platform::TrayCommand::Toggle);
        assert!(matches!(rx.try_recv(), Ok(service::Command::Stop)));
    }

    #[test]
    fn production_model_error_links_to_log_and_recovery() {
        use cpui_test::{Harness, Role, Setup};
        let root = std::env::temp_dir().join(format!("livetrans-recovery-{}", std::process::id()));
        let mut app = ProbeApp::open_desktop_config(root.join("config/v1.0.0/settings.json"));
        app.models = model_catalog::missing_fixture();
        let mut h = Harness::with(Setup::new().size(620., 460.).fonts(embedded_fonts()), app);
        assert_eq!(h.app.live_engine_state(), LiveEngineState::Unavailable);
        h.click(Role::Button, "前往设置");
        assert_eq!(h.app.page, Page::Settings);
        assert!(h.find(Role::Button, "下载").is_some());
        // At minimum height, scroll past the four independent session settings.
        h.scroll_at((300., 300.), 0., 180.);
        h.frame();
        h.click(Role::Button, "查看日志");
        assert!(h.find(Role::Button, "关闭日志").is_some());
        h.click(Role::Button, "关闭日志");
    }

    #[test]
    fn production_settings_show_recheck_and_lock_model_while_listening() {
        use cpui_test::{Harness, Role, Setup};
        let root = std::env::temp_dir().join(format!("livetrans-model-ui-{}", std::process::id()));
        let mut app = ProbeApp::open_desktop_config(root.join("config/v1.0.0/settings.json"));
        app.page = Page::Settings;
        app.playback = PlaybackState::Listening;
        let mut h = Harness::with(Setup::new().size(980., 710.).fonts(embedded_fonts()), app);
        let before = h.app.model;
        assert!(h.find(Role::ComboBox, "识别设备").is_none());
        for label in ["Base", "Large"] {
            let radio = h.get(Role::RadioButton, label);
            assert!(radio.node.is_disabled());
            let control = radio.rect();
            h.click_at((control.x + control.w * 0.5, control.y + control.h * 0.5));
        }
        assert_eq!(h.app.model, before);
        assert!(h.find(Role::Button, "重新检测").is_some());
        assert!(
            h.find(Role::Label, "语音识别运行期间不可切换模型")
                .is_some()
        );
    }

    #[test]
    fn a_late_model_completion_cannot_mark_the_new_selection_loaded() {
        use std::sync::Arc;
        let mut app = ProbeApp::new();
        let (service, tx, requests) = service::Service::feed_with_commands();
        app.service = Some(service);
        app.model = RecognitionModel::Base;
        let first = ModelLoad::default();
        let stale = Arc::downgrade(&first.ticket);
        app.preload = Some(first);
        app.select_model(RecognitionModel::Large);
        assert!(matches!(requests.try_recv(), Ok(service::Command::Release)));
        assert_eq!(stale.strong_count(), 0);
        let second = ModelLoad::default();
        let current = Arc::downgrade(&second.ticket);
        app.preload = Some(second);
        tx.send(service::Event::Prepared(
            stale,
            Ok(livetrans_engine::Backend::Vulkan),
        ))
        .unwrap();
        app.absorb_service();
        assert!(app.preload.as_ref().unwrap().result.is_none());
        tx.send(service::Event::Prepared(
            current,
            Ok(livetrans_engine::Backend::Cpu),
        ))
        .unwrap();
        app.absorb_service();
        assert_eq!(
            app.preload.as_ref().unwrap().result,
            Some(Ok(livetrans_engine::Backend::Cpu))
        );
    }

    #[test]
    fn meter_left_aligns_the_backend_and_time_below_the_status() {
        use cpui_test::{Harness, Role, Setup};
        for (backend, label) in [
            (livetrans_engine::Backend::Vulkan, "GPU·00:00"),
            (livetrans_engine::Backend::Cpu, "CPU·00:00"),
        ] {
            let root =
                std::env::temp_dir().join(format!("livetrans-device-meter-{}", std::process::id()));
            let mut app = ProbeApp::open_desktop_config(root.join("config/v1.0.0/settings.json"));

            let (service, tx) = service::Service::feed();
            app.service = Some(service);
            tx.send(service::Event::Started(backend)).unwrap();
            app.absorb_service();
            let h = Harness::with(Setup::new().size(620., 460.).fonts(embedded_fonts()), app);
            let text = h.find(Role::Label, "运行中").unwrap().rect();
            let detail = h.find(Role::Label, label).unwrap().rect();
            assert!(detail.y >= text.y + text.h && (text.x - detail.x).abs() < 0.5);
            let mut meter = CaptureMeter::default();
            for i in 1..=9 {
                meter.push(16, i);
            }
            assert_eq!(meter.levels, [3, 4, 5, 6, 7, 8, 9]);
        }
    }
    #[test]
    fn production_desktop_meter_pause_and_bilingual_copy() {
        use cpui_test::{Harness, Role, Setup};
        let root = std::env::temp_dir().join(format!("livetrans-meter-{}", std::process::id()));
        let mut app = ProbeApp::open_desktop_config(root.join("config/v1.0.0/settings.json"));
        let (service, tx, commands) = service::Service::feed_with_commands();
        app.service = Some(service);
        tx.send(service::Event::Started(livetrans_engine::Backend::Cpu))
            .unwrap();
        tx.send(service::Event::Meter(3661 * 16000, 123)).unwrap();
        app.absorb_service();
        app.partial = "Hello".into();
        app.partial_translation = "你好".into();
        app.prefs.mode = CaptionMode::Both;
        let mut h = Harness::with(Setup::new().size(620., 460.).fonts(embedded_fonts()), app);
        assert!(h.find(Role::Label, "CPU·01:01:01").is_some());
        assert!(h.find(Role::Label, "运行中").is_some());
        assert!(h.find(Role::Label, "GPU").is_none());
        assert!(h.find(Role::Label, "运行中").unwrap().rect().y < 130.);
        assert!(h.find(Role::Label, "CPU·01:01:01").unwrap().rect().y < 130.);
        assert_eq!(
            h.click(Role::Button, "复制字幕").clipboard.as_deref(),
            Some("Hello\n你好")
        );
        h.click(Role::Button, "暂停");
        assert!(matches!(commands.try_recv(), Ok(service::Command::Pause)));
        h.app.playback = PlaybackState::Paused;
        h.app.service_busy = false;
        tx.send(service::Event::Meter(3663 * 16000, 999)).unwrap();
        h.app.absorb_service();
        h.frame();
        assert!(h.find(Role::Label, "CPU·01:01:01").is_some());
        assert!(h.find(Role::Label, "已暂停").is_some());
        h.click(Role::Button, "继续");
        assert!(matches!(commands.try_recv(), Ok(service::Command::Resume)));
        h.app.service_busy = false;
        h.frame();
        h.click(Role::Button, "停止");
        assert!(matches!(commands.try_recv(), Ok(service::Command::Stop)));
    }

    #[test]
    fn settings_clear_icon_alone_clears_once_and_preserves_both_switches() {
        use cpui_test::{Harness, Role, Setup};
        let root =
            std::env::temp_dir().join(format!("livetrans-settings-toggle-{}", std::process::id()));
        let mut app = ProbeApp::open_desktop_config(root.join("config/v1.0.0/settings.json"));
        let (service, tx, commands) = service::Service::feed_with_commands();
        app.service = Some(service);
        app.prefs.remember = true;
        let mut h = Harness::with(Setup::new().size(620., 460.).fonts(embedded_fonts()), app);
        h.click(Role::Button, "设置");
        assert!(matches!(
            commands.try_recv(),
            Ok(service::Command::ListHistory)
        ));
        tx.send(service::Event::HistoryList(vec![100])).unwrap();
        h.app.absorb_service();
        h.frame();
        h.click(Role::Switch, "保存历史记录");
        assert!(matches!(
            commands.try_recv(),
            Ok(service::Command::Remember(false))
        ));
        let visible = h.app.prefs.overlay_enabled;
        // Confirm the trash button remains reachable at minimum height.
        h.scroll_at((300., 350.), 0., 100.);
        h.frame();
        let rect = h.get(Role::Button, "清空历史记录").rect();
        assert!(rect.y > 0. && rect.y + rect.h <= 460.);
        h.click(Role::Label, "清空历史记录");
        assert!(commands.try_recv().is_err());
        h.click(Role::Button, "清空历史记录");
        assert!(h.find(Role::Button, "确认删除").is_none());
        assert!(matches!(
            commands.try_recv(),
            Ok(service::Command::ClearHistory)
        ));
        tx.send(service::Event::HistoryList(Vec::new())).unwrap();
        h.app.absorb_service();
        h.frame();
        let clear = h.find(Role::Button, "清空历史记录").unwrap().rect();
        h.click_at((clear.x + clear.w / 2., clear.y + clear.h / 2.));
        assert!(commands.try_recv().is_err());
        assert!(!h.app.prefs.remember);
        assert_eq!(h.app.prefs.overlay_enabled, visible);
    }

    #[test]
    fn production_desktop_render() {
        let Some(dir) = std::env::var_os("LIVETRANS_UI_EVIDENCE") else {
            return;
        };
        let dir = PathBuf::from(dir);
        std::fs::create_dir_all(&dir).unwrap();
        let root = std::env::temp_dir().join(format!("livetrans-render-{}", std::process::id()));
        let mut app = ProbeApp::open_desktop_config(root.join("config/v1.0.0/settings.json"));
        app.service = Some(service::Service::feed().0);
        app.prefs.theme = 1;
        let render = |app: &mut ProbeApp, name, size| {
            let theme = if app.prefs.theme == 1 {
                light_theme(14.)
            } else {
                dark_theme(14.)
            };
            render_case(&dir, name, app, size, 1., theme, false).unwrap();
        };
        render(&mut app, "desktop-compact.png", (620., 460.));
        app.playback = PlaybackState::Listening;
        app.meter.backend = Some(livetrans_engine::Backend::Vulkan);
        for i in 0..32 {
            app.meter
                .push(920000 + i * 1600, ((i * 1273) % 9000) as u16);
        }
        app.captions = vec![
            CaptionLine::new("Can everyone see the slides?", "大家能看到幻灯片吗？").at(2400),
            CaptionLine::new(
                "Yes, we can. Let's start with the timeline.",
                "可以。我们先看看时间安排吧。",
            )
            .at(5300),
        ];
        render(&mut app, "desktop-live.png", (980., 710.));
        render(&mut app, "desktop-live-compact.png", (620., 460.));
        app.meter.backend = Some(livetrans_engine::Backend::Cpu);
        app.meter.elapsed_ms = 3661000;
        app.prefs.theme = 2;
        render(&mut app, "desktop-live-cpu-dark.png", (620., 460.));
        app.prefs.theme = 1;
        for (name, scale) in [
            ("desktop-live-125.png", 1.25),
            ("desktop-live-150.png", 1.5),
            ("desktop-live-scale.png", 2.),
        ] {
            render_case(
                &dir,
                name,
                &mut app,
                (620., 460.),
                scale,
                light_theme(14.),
                false,
            )
            .unwrap();
        }
        app.meter.levels = [0; 7];
        render(&mut app, "desktop-live-quiet.png", (620., 460.));
        app.playback = PlaybackState::Ready;
        app.page = Page::History;
        app.history_ids = vec![1798250000000000, 1798240000000000, 1798230000000000];
        render(&mut app, "desktop-history.png", (760., 520.));
        app.history_current = Some(app.history_ids[0]);
        app.history_cues = vec![
            Caption::new(
                2400,
                5000,
                "Can everyone see the slides?",
                "en",
                "大家能看到幻灯片吗？",
            ),
            Caption::new(
                5300,
                8600,
                "Yes, we can. Let's start with the timeline.",
                "en",
                "可以。我们先看看时间安排吧。",
            ),
        ];
        render(&mut app, "desktop-detail.png", (620., 460.));
        app.page = Page::Settings;
        app.models = model_catalog::render_fixture();
        app.preload = Some(ModelLoad {
            result: Some(Ok(livetrans_engine::Backend::Vulkan)),
            ..Default::default()
        });
        render(&mut app, "desktop-settings.png", (980., 710.));
        app.caption_settings_open = true;
        app.prefs.color = CaptionColor::WHITE;
        render(&mut app, "desktop-style.png", (980., 710.));
        app.caption_settings_open = false;
        app.models = model_catalog::missing_fixture();
        app.prefs.theme = 2;
        render(&mut app, "desktop-settings-dark.png", (620., 460.));
        render(&mut app, "desktop-models-dark.png", (620., 760.));
    }

    #[test]
    fn production_history_has_no_demo_rows_and_stale_reads_cannot_reopen_a_closed_detail() {
        let root =
            std::env::temp_dir().join(format!("livetrans-history-ui-{}", std::process::id()));
        let mut app = ProbeApp::open_desktop_config(root.join("config/v1.0.0/settings.json"));
        app.page = Page::History;
        let mut h = cpui_test::Harness::with(
            cpui_test::Setup::new()
                .size(MAIN_WIDTH, MAIN_HEIGHT)
                .fonts(embedded_fonts()),
            app,
        );
        assert!(h.find(cpui_test::Role::Heading, "暂无历史记录").is_some());
        assert!(
            h.find(cpui_test::Role::Button, "复制「季度规划会议」")
                .is_none()
        );
        let (service, tx) = service::Service::feed();
        h.app.service = Some(service);
        h.app.history_ids = vec![1_800_000_000_000_006];
        tx.send(service::Event::HistoryRead(
            1_800_000_000_000_006,
            vec![Caption::new(0, 100, "stale", "en", "")],
        ))
        .unwrap();
        h.app.absorb_service();
        assert!(h.app.history_current.is_none());
        h.app.history_requested = Some(1_800_000_000_000_006);
        tx.send(service::Event::HistoryRead(
            1_800_000_000_000_006,
            vec![Caption::new(0, 100, "Hello", "en", "你好")],
        ))
        .unwrap();
        h.app.absorb_service();
        h.frame();
        let copied = h.click(cpui_test::Role::Button, "复制");
        assert_eq!(copied.clipboard.as_deref(), Some("Hello\n你好"));
        h.click(cpui_test::Role::Button, "返回");
        assert!(h.app.history_current.is_none());
    }

    #[test]
    fn export_dialog_keeps_original_modes_and_freezes_the_clicked_snapshot() {
        let root = std::env::temp_dir().join(format!("livetrans-export-ui-{}", std::process::id()));
        let mut app = ProbeApp::open_desktop_config(root.join("config/v1.0.0/settings.json"));
        app.live_cues = vec![Caption::new(10, 900, "Hello", "en", "你好")];
        app.captions = vec![CaptionLine::new("Hello", "你好")];
        let mut h = cpui_test::Harness::with(
            cpui_test::Setup::new()
                .size(MAIN_WIDTH, MAIN_HEIGHT)
                .fonts(embedded_fonts()),
            app,
        );
        h.click(cpui_test::Role::Button, "导出字幕");
        assert!(h.find(cpui_test::Role::Button, "TXT").is_some());
        assert!(h.find(cpui_test::Role::Button, "SRT").is_some());
        assert!(h.find(cpui_test::Role::Button, "双语").is_some());
        assert!(h.find(cpui_test::Role::Button, "汉语").is_some());
        h.app.live_cues.clear();
        h.click(cpui_test::Role::Button, "SRT");
        h.click(cpui_test::Role::Button, "汉语");
        assert_eq!(
            export_captions(&h.app.export_cues, h.app.export_mode, h.app.export_srt),
            "1\n00:00:00,010 --> 00:00:00,900\n你好"
        );
        h.click(cpui_test::Role::Button, "取消");
        assert!(h.find(cpui_test::Role::Button, "导出").is_none());
        h.app.live_cues = h.app.export_cues.clone();
        h.frame();
        h.click(cpui_test::Role::Button, "导出字幕");
        let output = h.click(cpui_test::Role::Button, "导出");
        assert!(
            output.file_dialog.is_some(),
            "export confirmation must request the native save dialog"
        );
    }

    #[test]
    fn closing_waits_for_service_completion_and_overlay_close_does_not_exit() {
        let root = std::env::temp_dir().join(format!("livetrans-exit-ui-{}", std::process::id()));
        let mut app = ProbeApp::open_desktop_config(root.join("config/v1.0.0/settings.json"));
        let (service, tx) = service::Service::feed();
        app.service = Some(service);
        app.prefs.tray = false;
        assert!(App::close_requested(&mut app, ProbeApp::overlay_window()));
        assert!(!app.exiting);
        assert!(!App::close_requested(&mut app, Window::MAIN));
        assert!(app.exiting);
        assert!(!app.service_closed);
        tx.send(service::Event::Live(livetrans_live::LiveEvent::Stopped {
            reason: "exit".into(),
        }))
        .unwrap();
        app.absorb_service();
        assert!(
            !app.service_closed,
            "Stopped alone is not service cleanup completion"
        );
        tx.send(service::Event::Closed).unwrap();
        app.absorb_service();
        assert!(App::close_requested(&mut app, Window::MAIN));
    }

    #[test]
    fn tray_close_matches_the_original_installed_and_active_conditions() {
        // busy_ is true during startup/stopping in the Flutter host, but WM_CLOSE
        // only checks `tray_ && installed_` and then `tray_ && active_`; busy alone
        // must not keep an inactive window alive.
        let idle_root =
            std::env::temp_dir().join(format!("livetrans-tray-close-idle-{}", std::process::id()));
        let mut idle = ProbeApp::open_desktop_config(idle_root.join("config/v1.0.0/settings.json"));
        idle.prefs.tray = true;
        idle.playback = PlaybackState::Ready;
        idle.service_busy = true;
        assert!(!App::close_requested(&mut idle, Window::MAIN));
        assert!(!idle.hide_requested);
        assert!(idle.exiting);

        // Tray preference on but no tray object (installation failed): an active
        // capture still hides by minimizing instead of exiting.
        let active_root = std::env::temp_dir().join(format!(
            "livetrans-tray-close-active-{}",
            std::process::id()
        ));
        let mut active =
            ProbeApp::open_desktop_config(active_root.join("config/v1.0.0/settings.json"));
        active.prefs.tray = true;
        active.playback = PlaybackState::Listening;
        assert!(!App::close_requested(&mut active, Window::MAIN));
        assert!(active.hide_requested);
        assert!(!active.exiting);
    }

    #[test]
    fn tray_close_retries_installation_only_when_the_preference_is_on() {
        let mut app = ProbeApp::new();
        app.tray = None;
        app.prefs.tray = true;
        assert!(app.tray_close_needs_install_retry());
        app.prefs.tray = false;
        assert!(!app.tray_close_needs_install_retry());
    }

    #[test]
    fn audio_preference_tracks_confirmed_capture_source_and_not_switch_errors() {
        let mut app = ProbeApp::new();
        let (service, tx) = service::Service::feed();
        app.service = Some(service);
        app.prefs.audio_source = AudioSource::System;
        app.service_busy = true;
        tx.send(service::Event::Live(livetrans_live::LiveEvent::Error {
            stage: "switch_source".into(),
            message: "device unavailable".into(),
        }))
        .unwrap();
        app.absorb_service();
        assert_eq!(app.prefs.audio_source, AudioSource::System);
        assert!(!app.service_busy);
        tx.send(service::Event::Live(
            livetrans_live::LiveEvent::StreamStarted {
                stream_id: 2,
                descriptor: livetrans_audio::CaptureDescriptor {
                    source: livetrans_audio::AudioSource::Microphone,
                    device_name: "confirmed microphone".into(),
                    host_sample_rate: 48_000,
                    host_channels: 1,
                    sample_format: "f32".into(),
                    output_sample_rate: 16_000,
                    output_channels: 1,
                },
            },
        ))
        .unwrap();
        app.absorb_service();
        assert_eq!(app.prefs.audio_source, AudioSource::Microphone);
    }

    fn switch_started(source: livetrans_audio::AudioSource) -> service::Event {
        service::Event::Live(livetrans_live::LiveEvent::StreamStarted {
            stream_id: 3,
            descriptor: livetrans_audio::CaptureDescriptor {
                source,
                device_name: "switch test device".into(),
                host_sample_rate: 48_000,
                host_channels: 1,
                sample_format: "f32".into(),
                output_sample_rate: 16_000,
                output_channels: 1,
            },
        })
    }

    #[test]
    fn source_switch_queues_the_latest_choice_and_skips_rollback_for_it() {
        let mut app = ProbeApp::new();
        let (service, tx, commands) = service::Service::feed_with_commands();
        app.service = Some(service);
        app.playback = PlaybackState::Listening;
        app.prefs.audio_source = AudioSource::System;

        app.set_audio_source(AudioSource::Microphone);
        assert_eq!(app.prefs.audio_source, AudioSource::Microphone);
        assert!(app.service_busy);
        assert_eq!(app.last_action, "正在切换音频源");
        assert!(matches!(
            commands.try_recv(),
            Ok(service::Command::Source(
                livetrans_audio::AudioSource::Microphone
            ))
        ));

        // A second selection while the microphone start is still awaited is
        // queued, not rejected, and becomes the optimistic preference.
        app.set_audio_source(AudioSource::System);
        assert_eq!(app.prefs.audio_source, AudioSource::System);
        assert!(app.service_busy);
        assert!(
            commands.try_recv().is_err(),
            "the request waits in the queue"
        );

        tx.send(service::Event::Live(livetrans_live::LiveEvent::Error {
            stage: "switch_source".into(),
            message: "no microphone".into(),
        }))
        .unwrap();
        app.absorb_service();
        assert!(
            app.service_busy,
            "the queued selection is attempted next instead of a rollback"
        );
        assert_eq!(app.last_action, "正在切换音频源");
        assert!(matches!(
            commands.try_recv(),
            Ok(service::Command::Source(
                livetrans_audio::AudioSource::System
            ))
        ));

        tx.send(switch_started(livetrans_audio::AudioSource::System))
            .unwrap();
        app.absorb_service();
        assert!(!app.service_busy);
        assert_eq!(app.prefs.audio_source, AudioSource::System);
        assert_eq!(app.source_switch.confirmed(), AudioSource::System);
    }

    #[test]
    fn source_switch_failure_restores_the_last_confirmed_source_through_events() {
        let mut app = ProbeApp::new();
        let (service, tx, commands) = service::Service::feed_with_commands();
        app.service = Some(service);
        app.playback = PlaybackState::Listening;
        app.set_audio_source(AudioSource::Microphone);
        assert!(app.service_busy);
        assert!(matches!(
            commands.try_recv(),
            Ok(service::Command::Source(
                livetrans_audio::AudioSource::Microphone
            ))
        ));

        tx.send(service::Event::Live(livetrans_live::LiveEvent::Error {
            stage: "switch_source".into(),
            message: "no microphone".into(),
        }))
        .unwrap();
        app.absorb_service();
        assert_eq!(app.prefs.audio_source, AudioSource::System);
        assert!(app.service_busy, "the fallback source is being restarted");
        assert_eq!(app.last_action, "切换到系统麦克风失败，正在恢复系统音频");
        assert!(matches!(
            commands.try_recv(),
            Ok(service::Command::Source(
                livetrans_audio::AudioSource::System
            ))
        ));

        tx.send(switch_started(livetrans_audio::AudioSource::System))
            .unwrap();
        app.absorb_service();
        assert!(!app.service_busy);
        assert_eq!(app.prefs.audio_source, AudioSource::System);
        assert_eq!(
            app.last_action,
            "切换到系统麦克风失败，已恢复为系统音频，请检查音频设备"
        );
        assert_eq!(app.source_switch.confirmed(), AudioSource::System);
    }

    #[test]
    fn long_turn_keeps_both_languages_while_final_translation_is_in_flight() {
        let root =
            std::env::temp_dir().join(format!("livetrans-long-render-{}", std::process::id()));
        let mut app = ProbeApp::open_desktop_config(root.join("config/v1.0.0/settings.json"));
        app.clear_captions();
        let (service, tx) = service::Service::feed();
        app.service = Some(service);
        let source = "The revised budget for our regional development project includes the travel costs for the entire engineering team and all the additional equipment that we need to purchase before the next customer meeting in London.";
        let translation = "区域开发项目修订后的预算包括整个工程团队的差旅费以及下次伦敦客户会议前需要采购的全部额外设备。";
        let send = |update| {
            tx.send(service::Event::Live(livetrans_live::LiveEvent::Update(
                update,
            )))
            .unwrap()
        };
        let draft = livetrans_live::LiveUpdate::from(livetrans_pipeline::StreamingUpdate {
            stream_id: 1,
            decoded: true,
            partial: source.into(),
            partial_translation: translation.into(),
            partial_translation_status: TranslationStatus::Translated,
            partial_end_ms: 11900,
            ..Default::default()
        });
        send(draft);
        app.absorb_service();
        let pair = app.overlay_lines();
        assert!(pair.0.contains("regional development") && pair.1.contains("工程团队"));
        let mut update = livetrans_live::LiveUpdate::from(livetrans_pipeline::StreamingUpdate {
            stream_id: 1,
            decoded: true,
            ..Default::default()
        });
        update.captions.push(livetrans_live::LiveCaption {
            id: 1,
            start_ms: 0,
            end_ms: 12000,
            source: source.into(),
            translation: None,
            translation_error: None,
            translation_cached: false,
            no_speech_probability: None,
            avg_log_probability: None,
            speaker_id: None,
        });
        send(update.clone());
        app.absorb_service();
        assert_eq!(app.overlay_lines(), pair);
        assert_eq!(app.live_display_rows()[0].translation, pair.1);
        update.decoded = false;
        update.captions[0].translation = Some(translation.into());
        send(update);
        app.absorb_service();
        assert_eq!(app.overlay_lines(), pair);
        assert_eq!(app.live_cues.len(), 1);
        assert_eq!(app.live_cues[0].source, source);
        assert_eq!(app.live_cues[0].translation, translation);
        if let Some(dir) = std::env::var_os("LIVETRANS_UI_EVIDENCE") {
            let dir = PathBuf::from(dir);
            std::fs::create_dir_all(&dir).unwrap();
            app.playback = PlaybackState::Listening;
            app.meter.backend = Some(livetrans_engine::Backend::Vulkan);
            app.meter.elapsed_ms = 12000;
            app.meter.levels = [10000; 7];
            render_case(
                &dir,
                "long-turn.png",
                &mut app,
                (980., 710.),
                1.,
                light_theme(14.),
                false,
            )
            .unwrap();
            app.render_overlay = true;
            app.prefs.width = 900;
            let size = overlay_size(&app.prefs);
            render_case(
                &dir,
                "long-overlay.png",
                &mut app,
                size,
                1.,
                light_theme(14.),
                true,
            )
            .unwrap();
            assert_eq!(app.overlay_stream.visible_ids(), vec!["1"]);
        }
    }

    #[test]
    fn late_translation_never_retracts_the_next_preview() {
        let mut app = ProbeApp::new();
        app.clear_captions();
        let (service, tx) = service::Service::feed();
        app.service = Some(service);
        let send = |update| {
            tx.send(service::Event::Live(livetrans_live::LiveEvent::Update(
                update,
            )))
            .unwrap()
        };
        let mut first = livetrans_live::LiveUpdate::from(livetrans_pipeline::StreamingUpdate {
            stream_id: 1,
            decoded: true,
            ..Default::default()
        });
        first.captions.push(livetrans_live::LiveCaption {
            id: 1,
            start_ms: 100,
            end_ms: 1100,
            source: "Good morning.".into(),
            translation: None,
            translation_error: None,
            translation_cached: false,
            no_speech_probability: None,
            avg_log_probability: None,
            speaker_id: Some(0),
        });
        send(first.clone());
        let next = livetrans_live::LiveUpdate::from(livetrans_pipeline::StreamingUpdate {
            stream_id: 1,
            decoded: true,
            partial: "Next item".into(),
            partial_start_ms: 1200,
            partial_end_ms: 1800,
            partial_revision: 2,
            partial_translation: "下一项".into(),
            partial_translation_status: TranslationStatus::Translated,
            ..Default::default()
        });
        send(next.clone());
        app.absorb_service();
        first.decoded = false;
        first.captions[0].translation = Some("早上好".into());
        send(first);
        app.absorb_service();
        assert_eq!(app.partial, "Next item");
        assert_eq!(app.partial_translation, "下一项");
        assert_eq!(app.captions.len(), 1);
        assert_eq!(app.live_cues[0].translation, "早上好");
        let current = app.live_captions.preview.as_ref().unwrap();
        assert_eq!(
            (current.segment_id.as_str(), current.translation.as_str()),
            ("2", "下一项")
        );
        assert_eq!(
            app.overlay_lines(),
            ("Next item".to_string(), "下一项".to_string())
        );
        tx.send(service::Event::Live(
            livetrans_live::LiveEvent::ResultsCleared,
        ))
        .unwrap();
        let mut resumed = next;
        resumed.stream_id = 7;
        send(resumed);
        app.absorb_service();
        assert!(app.captions.is_empty());
        assert_eq!(app.live_captions.preview.as_ref().unwrap().segment_id, "2");
    }

    #[test]
    fn matching_caption_numbers_from_different_streams_keep_separate_translations() {
        let mut app = ProbeApp::new();
        app.clear_captions();
        let (service, tx) = service::Service::feed();
        app.service = Some(service);
        let send = |stream_id, source: &str, translation: Option<&str>, decoded| {
            let mut update =
                livetrans_live::LiveUpdate::from(livetrans_pipeline::StreamingUpdate {
                    stream_id,
                    decoded,
                    ..Default::default()
                });
            update.captions.push(livetrans_live::LiveCaption {
                id: 1,
                start_ms: 0,
                end_ms: 1000,
                source: source.into(),
                translation: translation.map(str::to_owned),
                translation_error: None,
                translation_cached: false,
                no_speech_probability: None,
                avg_log_probability: None,
                speaker_id: None,
            });
            tx.send(service::Event::Live(livetrans_live::LiveEvent::Update(
                update,
            )))
            .unwrap();
        };
        send(1, "First", None, true);
        send(2, "Second", Some("第二句"), true);
        send(1, "First", Some("第一句"), false);
        app.absorb_service();
        let rows = app.live_display_rows();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].translation, "第一句");
        assert_eq!(rows[1].translation, "第二句");
        assert_eq!(app.overlay_lines().1, "第二句");
        assert_eq!(app.live_cues[0].translation, "第一句");
        assert_eq!(app.live_cues[1].translation, "第二句");
    }

    #[test]
    fn real_service_revisions_update_their_own_caption_and_preserve_english_on_error() {
        let mut app = ProbeApp::new();
        app.clear_captions();
        let (service, tx) = service::Service::feed();
        app.service = Some(service);
        for translation in [Some("早上好".to_owned()), None] {
            tx.send(service::Event::Live(livetrans_live::LiveEvent::Update(
                livetrans_live::LiveUpdate {
                    stream_id: 7,
                    transcript: String::new(),
                    partial: "Next sentence".into(),
                    partial_translation: String::new(),
                    partial_translation_status: Default::default(),
                    partial_revision: 0,
                    partial_start_ms: 0,
                    partial_end_ms: 0,
                    decoded: true,
                    asr_decode_ms: 1,
                    buffered_audio_ms: 0.,
                    captured_audio_ms: 0.,
                    captions: vec![livetrans_live::LiveCaption {
                        id: 1,
                        start_ms: 0,
                        end_ms: 1000,
                        source: "Good morning".into(),
                        translation,
                        translation_error: Some("offline error".into()),
                        translation_cached: false,
                        no_speech_probability: None,
                        avg_log_probability: None,
                        speaker_id: None,
                    }],
                    current_speaker_id: None,
                },
            )))
            .unwrap();
            app.absorb_service();
        }
        assert_eq!(app.captions.len(), 1);
        assert_eq!(app.captions[0].source, "Good morning");
        assert!(app.last_action.contains("offline error"));
        assert_eq!(app.partial, "Next sentence");
    }

    #[test]
    fn clear_live_captions_does_not_stop_capture_or_keep_old_partial() {
        let mut app = ProbeApp::new();
        let (service, _tx) = service::Service::feed();
        app.service = Some(service);
        app.playback = PlaybackState::Listening;
        app.partial = "old partial".into();
        app.clear_captions();
        assert_eq!(app.playback, PlaybackState::Listening);
        assert!(app.partial.is_empty());
        assert!(app.captions.is_empty());
    }

    #[test]
    fn overlay_reads_live_captions_state_and_respects_translation_only_mode() {
        let mut app = ProbeApp::new();
        // Demo rows have no LiveCaptions state yet; the overlay falls back to
        // the legacy rows so the off-screen evidence renders stay populated.
        assert_eq!(
            app.overlay_lines(),
            (
                "Please share your questions at the end.".to_owned(),
                "请在最后分享您的问题。".to_owned()
            )
        );
        app.clear_captions();
        let (service, tx) = service::Service::feed();
        app.service = Some(service);
        let caption = |id: u64, source: &str| livetrans_live::LiveCaption {
            id,
            start_ms: 0,
            end_ms: 1000,
            source: source.to_owned(),
            translation: None,
            translation_error: None,
            translation_cached: false,
            no_speech_probability: None,
            avg_log_probability: None,
            speaker_id: None,
        };
        let update = |captions, partial: &str, captured_ms: f64| {
            livetrans_live::LiveEvent::Update(livetrans_live::LiveUpdate {
                stream_id: 1,
                transcript: String::new(),
                partial: partial.to_owned(),
                partial_translation: String::new(),
                partial_translation_status: Default::default(),
                partial_revision: 0,
                partial_start_ms: 0,
                partial_end_ms: 0,
                decoded: true,
                asr_decode_ms: 1,
                buffered_audio_ms: 0.0,
                captured_audio_ms: captured_ms,
                captions,
                current_speaker_id: None,
            })
        };
        tx.send(service::Event::Live(update(
            vec![caption(1, "Good morning, everyone.")],
            "Welcome to",
            1350.0,
        )))
        .unwrap();
        app.absorb_service();
        assert_eq!(app.live_captions.rows.len(), 1);
        assert_eq!(app.live_captions.rows[0].source, "Good morning everyone.");
        // `captions` / display rows apply CaptionPostProcessor (which removes
        // sentence punctuation), while `live_cues` and the LiveCaptions row keep
        // the raw paragraph text with its period.
        assert_eq!(app.captions[0].source, "Good morning everyone");
        assert_eq!(app.live_cues[0].source, "Good morning everyone.");
        assert_eq!(app.live_captions.scheduler.audio_clock_ms, 1350);
        assert_eq!(app.live_captions.scheduler.sync_deviation_ms, 350);
        assert_eq!(
            app.live_captions
                .preview
                .as_ref()
                .map(|cue| cue.segment_id.as_str()),
            Some("2"),
            "the preview must use the id the next final caption will carry"
        );
        assert_eq!(app.overlay_lines(), ("Welcome to".into(), String::new()));
        assert_eq!(
            app.live_display_rows()
                .into_iter()
                .map(|row| (row.source, row.translation, row.start_ms))
                .collect::<Vec<_>>(),
            vec![
                ("Good morning everyone".to_owned(), String::new(), 0),
                ("Welcome to".to_owned(), String::new(), 0)
            ]
        );
        tx.send(service::Event::Live(update(
            vec![caption(2, "Welcome to the meeting.")],
            "",
            1200.0,
        )))
        .unwrap();
        app.absorb_service();
        assert_eq!(app.live_captions.scheduler.audio_clock_ms, 1200);
        assert_eq!(app.live_captions.scheduler.sync_deviation_ms, 200);
        // The predicted id let the final replace the draft without leaving a
        // duplicate row, and an empty partial retracted the preview.
        assert_eq!(app.live_captions.rows.len(), 2);
        assert!(app.live_captions.preview.is_none());
        assert_eq!(app.live_captions.rows[1].segment_id, "2");
        assert_eq!(
            app.overlay_lines(),
            ("Welcome to the meeting".into(), String::new())
        );
        assert_eq!(
            app.live_display_rows()
                .into_iter()
                .map(|row| (row.source, row.translation, row.start_ms))
                .collect::<Vec<_>>(),
            vec![
                ("Good morning everyone".to_owned(), String::new(), 0),
                ("Welcome to the meeting".to_owned(), String::new(), 0)
            ]
        );
        app.prefs.mode = CaptionMode::Translation;
        assert!(app.overlay_lines().0.is_empty());
        assert!(app.live_display_rows().is_empty());
        assert!(!app.live_captions.rows.is_empty());
    }

    #[test]
    fn preview_uses_semantic_paragraph_text_but_keeps_pipeline_partial_raw() {
        let mut app = ProbeApp::new();
        app.clear_captions();
        let (service, tx) = service::Service::feed();
        app.service = Some(service);
        tx.send(service::Event::Live(livetrans_live::LiveEvent::Update(
            livetrans_live::LiveUpdate {
                stream_id: 1,
                transcript: String::new(),
                partial: "Welcome, to   the  party".to_owned(),
                partial_translation: String::new(),
                partial_translation_status: Default::default(),
                partial_revision: 0,
                partial_start_ms: 1100,
                partial_end_ms: 1600,
                decoded: true,
                asr_decode_ms: 1,
                buffered_audio_ms: 0.0,
                captured_audio_ms: 10.0,
                captions: Vec::new(),
                current_speaker_id: None,
            },
        )))
        .unwrap();
        app.absorb_service();
        assert_eq!(app.partial, "Welcome, to   the  party");
        let preview = app.live_captions.preview.as_ref().expect("preview is live");
        assert_eq!(preview.segment_id, "1");
        assert_eq!(preview.source, "Welcome to the party");
        assert_eq!(preview.start, 1100);
        assert_eq!(preview.end, 1600);
        assert_eq!(
            app.live_display_rows()
                .last()
                .expect("preview is in display rows")
                .start_ms,
            1100
        );
        assert_eq!(
            app.overlay_lines(),
            ("Welcome to the party".to_owned(), String::new())
        );
    }

    #[test]
    fn probe_assets_decode() {
        let app = ProbeApp::new();
        assert_eq!(app.logo.size(), (1254, 1254));
        assert_eq!(app.waveform.size(), (1774, 887));
    }

    #[test]
    fn overlay_options_are_transparent_topmost_and_undecorated() {
        let options = overlay_options();
        assert!(options.transparent);
        assert!(options.always_on_top);
        assert!(!options.decorations);
        assert!(!options.focused);
        assert!(options.skip_taskbar);
        assert!(!options.resizable);
    }

    #[test]
    fn overlay_window_options_follow_the_saved_theme_and_embed_the_app_fonts() {
        let options = overlay_options_for(Appearance::Light, 14.0);
        assert!(options.transparent);
        assert!(options.always_on_top);
        assert!(!options.decorations);
        assert!(!options.focused);
        assert!(options.skip_taskbar);
        assert_eq!(options.appearance, Appearance::Light);
        assert!(!options.themes.0.is_dark());
        assert!(options.themes.1.is_dark());
        assert_eq!(options.locale, Locale::zh_cn());
        assert_eq!(options.fonts.ui.len(), embedded_fonts().ui.len());
        assert_eq!(options.fonts.cjk_language.as_deref(), Some("zh-CN"));
    }

    #[test]
    fn overlay_text_alignment_uses_the_paragraph_not_the_column() {
        // Dart sets TextPainter.textAlign to Center for CaptionAlign.center.
        // The Text widget still fills the paragraph width; otherwise wrapping
        // would center the block but leave its individual lines left-aligned.
        assert_eq!(caption_text_align(CaptionAlign::Center), Align::Center);
        assert_eq!(caption_text_align(CaptionAlign::Left), Align::Start);
    }

    #[test]
    fn live_transcript_font_sizes_match_the_original_width_thresholds() {
        assert_eq!(live_transcript_font_sizes(false), (15.0, 20.0));
        assert_eq!(live_transcript_font_sizes(true), (14.0, 17.0));
    }

    #[test]
    fn live_transcript_follow_uses_the_original_strict_22_pixel_threshold() {
        assert!(live_transcript_follows(1_000.0, 1_000.0));
        assert!(live_transcript_follows(999.0, 1_000.0));
        assert!(live_transcript_follows(978.001, 1_000.0));
        assert!(!live_transcript_follows(978.0, 1_000.0));
        assert!(!live_transcript_follows(900.0, 1_000.0));
        assert!(live_transcript_follows(0.0, 0.0));
    }

    #[test]
    fn live_empty_state_copy_matches_the_original_playback_and_audio_source() {
        assert_eq!(
            live_empty_state_copy(
                PlaybackState::Ready,
                AudioSource::System,
                LiveEngineState::Ready,
                true,
            ),
            ("等待开始", Some("开始识别电脑播放的声音"))
        );
        assert_eq!(
            live_empty_state_copy(
                PlaybackState::Ready,
                AudioSource::Microphone,
                LiveEngineState::Ready,
                true,
            ),
            ("等待开始", Some("开始识别系统麦克风的声音"))
        );
        assert_eq!(
            live_empty_state_copy(
                PlaybackState::Listening,
                AudioSource::System,
                LiveEngineState::Ready,
                true,
            ),
            ("正在聆听系统声音", Some("开始识别电脑播放的声音"))
        );
        assert_eq!(
            live_empty_state_copy(
                PlaybackState::Listening,
                AudioSource::Microphone,
                LiveEngineState::Ready,
                true,
            ),
            ("正在聆听系统麦克风", Some("开始识别系统麦克风的声音"))
        );
        assert_eq!(
            live_empty_state_copy(
                PlaybackState::Paused,
                AudioSource::System,
                LiveEngineState::Ready,
                true,
            ),
            ("识别已暂停", Some("开始识别电脑播放的声音"))
        );
        assert_eq!(
            live_empty_state_copy(
                PlaybackState::Paused,
                AudioSource::Microphone,
                LiveEngineState::Ready,
                true,
            ),
            ("识别已暂停", Some("开始识别系统麦克风的声音"))
        );
    }

    #[test]
    fn live_empty_state_handles_preparing_unavailable_and_no_recording_hint() {
        let copy = |playback, source, engine, can_record| {
            live_empty_state_copy(playback, source, engine, can_record)
        };
        let (system, microphone) = (AudioSource::System, AudioSource::Microphone);
        assert_eq!(
            copy(
                PlaybackState::Ready,
                system,
                LiveEngineState::Preparing,
                true
            ),
            ("正在准备识别", Some("开始识别电脑播放的声音"))
        );
        assert_eq!(
            copy(
                PlaybackState::Ready,
                microphone,
                LiveEngineState::Unavailable,
                true,
            ),
            ("识别暂不可用", Some("开始识别系统麦克风的声音"))
        );
        assert_eq!(
            copy(PlaybackState::Ready, system, LiveEngineState::Ready, false),
            ("等待开始", None)
        );
        // Paused and listening have priority over the engine state.
        assert_eq!(
            copy(
                PlaybackState::Paused,
                microphone,
                LiveEngineState::Unavailable,
                false,
            ),
            ("识别已暂停", None)
        );
        assert_eq!(
            copy(
                PlaybackState::Listening,
                system,
                LiveEngineState::Preparing,
                true,
            ),
            ("正在聆听系统声音", Some("开始识别电脑播放的声音"))
        );

        // The engine state is derived from the same error and pending-start
        // fields that drive the probe's real controls.
        let mut app = ProbeApp::new();
        app.service_busy = true;
        assert_eq!(app.live_engine_state(), LiveEngineState::Preparing);
        assert!(app.can_record());
        app.service_error = Some("模拟识别服务错误".to_owned());
        assert_eq!(app.live_engine_state(), LiveEngineState::Unavailable);
        app.playback = PlaybackState::Listening;
        assert_eq!(app.live_engine_state(), LiveEngineState::Unavailable);
        app.service_busy = false;
        app.service_error = None;
        app.playback = PlaybackState::Ready;
        assert_eq!(app.live_engine_state(), LiveEngineState::Ready);
    }

    #[test]
    fn transcript_clock_matches_dart_duration_format_and_demo_rows_keep_start_times() {
        assert_eq!(caption_clock(0), "00:00");
        assert_eq!(caption_clock(4_200), "00:04");
        assert_eq!(caption_clock(59_999), "00:59");
        assert_eq!(caption_clock(3_599_999), "59:59");
        assert_eq!(caption_clock(3_600_000), "01:00:00");
        assert_eq!(caption_clock(3_661_999), "01:01:01");
        assert_eq!(caption_clock(-1), "00:00");
        assert_eq!(live_transcript_clock_width(false, false), 66.0);
        assert_eq!(live_transcript_clock_width(false, true), 52.0);
        assert_eq!(live_transcript_clock_width(true, false), 81.0);
        assert_eq!(live_transcript_clock_width(true, true), 81.0);

        let app = ProbeApp::new();
        let rows = app.live_display_rows();
        assert_eq!(rows.len(), 4);
        assert_eq!(
            rows.iter().map(|row| row.start_ms).collect::<Vec<_>>(),
            vec![0, 4_200, 9_800, 17_600]
        );
        assert_eq!(rows[1].source, "Welcome to the quarterly planning meeting.");
        assert_eq!(rows[1].translation, "欢迎参加季度规划会议。");
    }

    #[test]
    fn caption_text_shadows_pick_the_contrasting_outline_for_the_selected_fill() {
        let black_shadow = Color::hex(0x000000).alpha(0.92);
        let white_shadow = Color::hex(0xffffff).alpha(0.92);
        assert_eq!(
            caption_text_shadow_color(Color::hex(0xffffff)),
            black_shadow
        );
        assert_eq!(
            caption_text_shadow_color(Color::hex(0x000000)),
            white_shadow
        );
        assert_eq!(
            caption_text_shadow_color(Color::hex(0xfacc15)),
            black_shadow
        );
        assert_eq!(
            caption_text_shadow_color(Color::hex(0x3b82f6)),
            white_shadow
        );
    }

    #[test]
    fn workspace_header_breakpoints_match_the_original_title_bar() {
        let regular = workspace_header_metrics(1180.0, 760.0);
        assert_eq!(regular.header_height, 62.0);
        assert_eq!(regular.logo_size, 52.0);
        assert_eq!(regular.tab_padding, 18.0);
        assert_eq!(regular.left_padding, 16.0);
        assert_eq!(regular.right_padding, 12.0);
        assert!(regular.title_visible && regular.tab_icons_visible);
        assert!(!regular.compact && !regular.short);

        let narrow = workspace_header_metrics(700.0, 600.0);
        assert_eq!(narrow.tab_padding, 17.0);
        assert!(narrow.title_visible);
        assert!(!narrow.tab_icons_visible);

        let short = workspace_header_metrics(650.0, 590.0);
        assert_eq!(short.tab_padding, 12.0);
        assert!(!short.title_visible);

        let compact = workspace_header_metrics(1180.0, 589.0);
        assert_eq!(compact.header_height, 48.0);
        assert_eq!(compact.logo_size, 42.0);
        assert_eq!(compact.tab_padding, 18.0);
        assert!(compact.compact && !compact.short);
    }

    #[test]
    fn workspace_pages_use_the_original_width_margin_and_vertical_padding() {
        let live = workspace_page_metrics(1180.0, 760.0, Page::Live);
        assert_eq!(live.max_width, 1320.0);
        assert_eq!(live.horizontal_margin, 41.3);
        assert_eq!(live.top_padding, 24.0);
        assert_eq!(live.bottom_padding, 0.0);

        let settings = workspace_page_metrics(1180.0, 760.0, Page::Settings);
        assert_eq!(settings.max_width, 1060.0);
        assert_eq!(settings.horizontal_margin, 41.3);
        assert_eq!(settings.top_padding, 24.0);
        assert_eq!(settings.bottom_padding, 18.0);
        let history = workspace_page_metrics(1180.0, 760.0, Page::History);
        assert_eq!(history, settings);

        assert_eq!(
            workspace_page_metrics(400.0, 500.0, Page::Live).horizontal_margin,
            18.0
        );
        assert_eq!(
            workspace_page_metrics(400.0, 500.0, Page::Live).top_padding,
            12.0
        );
        assert_eq!(
            workspace_page_metrics(2000.0, 760.0, Page::Settings).horizontal_margin,
            52.0
        );
        assert_eq!(
            workspace_page_metrics(700.0, 590.0, Page::Live).top_padding,
            24.0
        );
    }

    #[test]
    fn workspace_window_buttons_follow_compact_and_short_sizes() {
        let regular = workspace_header_metrics(1180.0, 760.0);
        assert_eq!(window_button_metrics(&regular), (40.0, 36.0));
        let compact = workspace_header_metrics(1180.0, 589.0);
        assert_eq!(window_button_metrics(&compact), (40.0, 32.0));
        let short = workspace_header_metrics(650.0, 760.0);
        assert_eq!(window_button_metrics(&short), (34.0, 36.0));
        let compact_short = workspace_header_metrics(650.0, 589.0);
        assert_eq!(window_button_metrics(&compact_short), (34.0, 32.0));
    }

    #[test]
    fn caption_style_preview_height_matches_the_original_two_sizes() {
        assert_eq!(caption_style_preview_height(false), 206.0);
        assert_eq!(caption_style_preview_height(true), 156.0);
        assert!(!caption_style_preview_is_compact(740.0));
        assert!(caption_style_preview_is_compact(739.0));
    }

    #[test]
    fn caption_style_preview_keeps_the_complete_sample_and_landscape_margins() {
        let (window_width, window_height) = overlay_size(&DesktopPreferences::default());
        let width_limited = caption_style_preview_scale(100.0, 206.0, window_width, window_height);
        assert_eq!(width_limited, 100.0 * 0.78 / window_width);
        let height_limited =
            caption_style_preview_scale(1000.0, 156.0, window_width, window_height);
        assert_eq!(height_limited, 156.0 * 0.80 / window_height);
        let (previous, current) = caption_style_preview_cues();
        assert_eq!(previous.segment_id, "preview-previous");
        assert_eq!(previous.source, "The sunset is boundlessly dear");
        assert_eq!(previous.translation, "夕阳无限好");
        assert_eq!(current.segment_id, "preview-current");
        assert_eq!(current.source, "Except that nightfall stands close by");
        assert_eq!(current.translation, "只是近黄昏");
    }

    #[test]
    fn caption_sample_keeps_both_paragraphs_inside_every_preview() {
        struct Check;
        impl App for Check {
            fn ui(&mut self, ui: &mut Ui<'_>) {
                let fonts = ui.font_system();
                let (a, b) = caption_style_preview_cues();
                for mode in [CaptionMode::Both, CaptionMode::Translation] {
                    for size in [24, 30, 36, 42] {
                        for (width, height) in [(300, 0.), (860, 208.), (1800, 980.)] {
                            let prefs = DesktopPreferences {
                                size,
                                mode,
                                width,
                                height,
                                ..Default::default()
                            };
                            let (w, h) = caption_sample_size(fonts, &prefs, [&a, &b]);
                            let inner = f64::from(w - 2.0 * SAMPLE_INSET_X);
                            let needed = caption_paragraph_height(fonts, &a, inner, size, mode)
                                + caption_paragraph_height(fonts, &b, inner, size, mode)
                                + f64::from(size) * 0.5;
                            assert!(needed <= f64::from(h - 2.0 * SAMPLE_INSET_Y));
                            for (pw, ph) in [(420., 156.), (978., 206.)] {
                                let scale = caption_style_preview_scale(pw, ph, w, h);
                                assert!(w * scale <= pw && h * scale <= ph);
                            }
                        }
                    }
                }
            }
        }
        let mut target = Offscreen::with_fonts(420., 156., 1., &embedded_fonts()).unwrap();
        Context::new(dark_theme(14.)).frame(&mut target, &mut Check);
    }

    fn check_fixed_overlay(app: &ProbeApp, expected_size: i32) {
        let stream = &app.overlay_stream;
        assert_eq!(app.prefs.size, expected_size);
        assert!(stream.following);
        assert_eq!(stream.offset, stream.max_scroll());
        let mut painted = Vec::new();
        for (index, top) in stream.visible_positions() {
            let cue = stream.item(index);
            let p = &app.overlay_paragraphs[&cue.segment_id];
            assert_eq!(p.style.1, expected_size);
            assert_eq!(p.revision, cue.revision);
            p.visible_lines(
                (top - CAPTION_HEADER) as f32,
                stream.viewport as f32,
                Some(Default::default()),
                (1., 1.),
                &mut painted,
            );
        }
        let line = expected_size as f32 * 1.24;
        let mut bottom = 0.;
        for &(y, _, _) in &painted {
            assert!(y + 0.01 >= bottom, "overlap at {y}, prior bottom {bottom}");
            bottom = y + line;
        }
        let current = &app.overlay_paragraphs[&stream.item(stream.len() - 1).segment_id];
        assert_eq!(
            painted.last().unwrap().2,
            current.lines.last().unwrap().text
        );
        assert!(bottom <= stream.viewport as f32 + 0.01);
        if stream.offset > 0. {
            assert!((bottom - stream.viewport as f32).abs() < 0.01);
        }
    }

    #[test]
    fn successive_wrapped_translations_scroll_at_the_selected_size() {
        let mut app = ProbeApp::new();
        app.clear_captions();
        app.render_overlay = true;
        app.prefs.size = 30;
        app.prefs.width = 610;
        app.prefs.color = CaptionColor::WHITE;
        let (w, h) = overlay_size(&app.prefs);
        let mut target = Offscreen::with_fonts(w, h, 1., &embedded_fonts())
            .unwrap()
            .transparent(true);
        let mut ctx = Context::new(dark_theme(14.));
        let first = RealtimeResult::final_result(
            "1",
            "The budget was approved.",
            TranslationStatus::Translated,
            "预算已经通过。",
            0,
            1200,
        );
        app.live_captions.final_result(&first);
        app.live_captions.publish();
        ctx.frame(&mut target, &mut app);
        let mut next = RealtimeResult::final_result(
            "2",
            "Please send the complete report to our entire project team before the meeting tomorrow.",
            TranslationStatus::Pending,
            "",
            1300,
            4200,
        );
        app.live_captions.final_result(&next);
        app.live_captions.publish();
        ctx.frame(&mut target, &mut app);
        next.translation_status = TranslationStatus::Translated;
        next.translation = "请在明天的会议开始之前，把完整的报告发给整个项目团队。".into();
        app.live_captions.final_result(&next);
        app.live_captions.publish();
        ctx.frame(&mut target, &mut app);
        if let Some(dir) = std::env::var_os("LIVETRANS_STYLE_EVIDENCE") {
            save_png(
                &PathBuf::from(dir).join("pair.png"),
                target.snapshot(),
                true,
            )
            .unwrap();
        }
        assert_eq!(app.live_captions.rows.len(), 2);
        check_fixed_overlay(&app, 30);
        assert!(app.overlay_stream.offset > 0.);
        assert!(app.overlay_paragraphs["2"].lines.len() >= 4);
        app.prefs.mode = CaptionMode::Translation;
        let (w, h) = overlay_size(&app.prefs);
        let mut zh = Offscreen::with_fonts(w, h, 1.25, &embedded_fonts())
            .unwrap()
            .transparent(true);
        ctx.frame(&mut zh, &mut app);
        check_fixed_overlay(&app, 30);
        let old_offset = app.overlay_stream.offset;
        if let Some(dir) = std::env::var_os("LIVETRANS_STYLE_EVIDENCE") {
            save_png(&PathBuf::from(dir).join("pair-zh.png"), zh.snapshot(), true).unwrap();
        }
        let mut third = next.clone();
        third.id = "3".into();
        third.translation = "请在会议结束之后，把修改后的预算发给项目的所有负责人。".into();
        app.live_captions.final_result(&third);
        app.live_captions.publish();
        ctx.frame(&mut zh, &mut app);
        assert_eq!(app.overlay_stream.len(), 3);
        assert!(app.overlay_stream.offset > old_offset);
        check_fixed_overlay(&app, 30);
        if let Some(dir) = std::env::var_os("LIVETRANS_STYLE_EVIDENCE") {
            save_png(
                &PathBuf::from(dir).join("two-long.png"),
                zh.snapshot(),
                true,
            )
            .unwrap();
        }
        app.overlay_stream.scroll(-1000.);
        ctx.frame(&mut zh, &mut app);
        assert!(!app.overlay_stream.following);
        assert_eq!(app.overlay_stream.first_visible(), 0);
    }

    #[test]
    fn caption_overlay_scrolls_long_turn_without_resizing_either_language() {
        let mut app = ProbeApp::new();
        app.clear_captions();
        app.render_overlay = true;
        app.prefs.size = 42;
        app.prefs.width = 300;
        app.prefs.align = CaptionAlign::Center;
        let (w, h) = overlay_size(&app.prefs);
        let mut target = Offscreen::with_fonts(w, h, 1.5, &embedded_fonts())
            .unwrap()
            .transparent(true);
        let mut ctx = Context::new(dark_theme(14.));
        let mut result = RealtimeResult {
            id: "1".into(),
            text: "Today we will review the budget and discuss our next product release with everyone.".into(),
            translation: "今天我们将审查预算，并和大家讨论下一个产品发布。".into(),
            translation_status: TranslationStatus::Translated,
            language_code: "en".into(),
            is_final: true,
            ..Default::default()
        };
        app.live_captions.final_result(&result);
        app.live_captions.publish();
        ctx.frame(&mut target, &mut app);
        check_fixed_overlay(&app, 42);
        let paragraph = &app.overlay_paragraphs["1"];
        assert!(
            paragraph
                .lines
                .iter()
                .filter(|line| line.translation)
                .count()
                > 2
        );
        assert!(
            paragraph
                .lines
                .iter()
                .filter(|line| !line.translation)
                .count()
                > 2
        );
        assert_eq!(app.prefs.size, 42);
        assert!(app.overlay_stream.max_scroll() > 0.);
        if let Some(dir) = std::env::var_os("LIVETRANS_STYLE_EVIDENCE") {
            save_png(
                &PathBuf::from(dir).join("long.png"),
                target.snapshot(),
                true,
            )
            .unwrap();
        }
        result.id = "2".into();
        result.text = "Thanks".into();
        result.translation = "谢谢".into();
        app.live_captions.final_result(&result);
        app.live_captions.publish();
        ctx.frame(&mut target, &mut app);
        check_fixed_overlay(&app, 42);
        if let Some(dir) = std::env::var_os("LIVETRANS_STYLE_EVIDENCE") {
            save_png(
                &PathBuf::from(dir).join("next.png"),
                target.snapshot(),
                true,
            )
            .unwrap();
        }
        app.overlay_stream.scroll(-10000.);
        ctx.frame(&mut target, &mut app);
        assert_eq!(app.overlay_stream.offset, 0.);
        if let Some(dir) = std::env::var_os("LIVETRANS_STYLE_EVIDENCE") {
            save_png(
                &PathBuf::from(dir).join("review.png"),
                target.snapshot(),
                true,
            )
            .unwrap();
        }
        assert_eq!(app.prefs.size, 42);
    }

    #[test]
    fn caption_preview_render_examples() {
        let Some(dir) = std::env::var_os("LIVETRANS_STYLE_EVIDENCE") else {
            return;
        };
        for (file, mode, opacity, width, size) in [
            ("compact.png", CaptionMode::Both, 0., 300, 42),
            ("translation.png", CaptionMode::Translation, 1., 1800, 36),
            ("saved.png", CaptionMode::Both, 0.75, 1113, 30),
        ] {
            let mut app = ProbeApp::new();
            app.page = Page::Settings;
            app.caption_settings_open = true;
            app.prefs.width = width;
            app.prefs.size = size;
            app.prefs.mode = mode;
            app.prefs.opacity = opacity;
            app.prefs.color = CaptionColor::WHITE;
            app.prefs.align = CaptionAlign::Center;
            let dimensions = if width == 300 {
                (680., 550.)
            } else {
                (980., 710.)
            };
            render_case(
                Path::new(&dir),
                file,
                &mut app,
                dimensions,
                1.,
                dark_theme(14.),
                false,
            )
            .unwrap();
        }
    }

    #[test]
    fn overlay_size_uses_saved_caption_preferences() {
        let mut prefs = DesktopPreferences {
            width: 100,
            ..DesktopPreferences::default()
        };
        assert_eq!(overlay_size(&prefs).0, 300.0, "width clamps to 300");
        prefs.width = 2400;
        assert_eq!(overlay_size(&prefs).0, 1800.0, "width clamps to 1800");
        prefs.width = 860;
        prefs.height = 0.0;
        let both = CaptionWindowMetrics::new(prefs.size, prefs.mode);
        assert_eq!(
            overlay_size(&prefs).1,
            both.fit(0.0).ceil() as f32,
            "zero height requests the minimum whole-row height"
        );
        prefs.height = 900.0;
        assert_eq!(
            overlay_size(&prefs).1,
            both.fit(900.0).ceil() as f32,
            "nonzero height fits to whole caption rows"
        );
        prefs.mode = CaptionMode::Translation;
        let translation_only = CaptionWindowMetrics::new(prefs.size, prefs.mode);
        // Translation-only rows are shorter, so the fit takes more whole rows.
        // The rounded heights themselves are not ordered (with the default
        // 30 px font Both fits 900 -> 884.8 and Translation -> 924.4).
        assert!(translation_only.rows_for_height(900.0) > both.rows_for_height(900.0));
        assert_ne!(translation_only.fit(900.0), both.fit(900.0));
        assert_eq!(
            overlay_size(&prefs).1,
            translation_only.fit(900.0).ceil() as f32,
            "display mode changes the fitted height"
        );
    }

    #[test]
    fn transcript_copy_and_clear() {
        let mut app = ProbeApp::new();
        let text = app.transcript();
        assert!(text.contains("Good morning everyone."));
        assert!(text.contains("大家早上好。"));
        app.clear_captions();
        assert!(app.captions.is_empty());
        assert_eq!(text.lines().count(), 8);
    }

    #[test]
    fn themes_apply_the_portable_app_color_scheme() {
        let light = light_theme(30.0);
        let light_colors = AppTheme::new(false).colors;
        assert_eq!(light.background, Color::hex(0xf3f4f8));
        assert_eq!(light.foreground, Color::hex(0x1d1e28));
        assert_eq!(light.surface, Color::hex(0xffffff));
        assert_eq!(light.muted, Color::hex(0xe5e6ef));
        assert_eq!(light.muted_foreground, Color::hex(0x616374));
        assert_eq!(light.border, Color::hex(0xdfe0ea));
        assert_eq!(light.border_strong, Color::hex(0x686a79));
        assert_eq!(light.accent, Color::hex(0x009b77));
        assert_eq!(light.accent_foreground, Color::hex(0xffffff));
        assert_eq!(light.secondary, Color::hex(0xdbf4ec));
        assert_eq!(light.secondary_foreground, Color::hex(0x1d1e28));
        assert_eq!(
            light.selection,
            opaque_argb(light_colors.primary).alpha(SELECTION_ALPHA)
        );
        assert_eq!(light.radius, CONTROL_RADIUS as f32);
        assert_eq!(light.radius_lg, PANEL_RADIUS as f32);
        assert_eq!(light.font_size, 30.0);

        let dark = dark_theme(24.0);
        assert_eq!(dark.background, Color::hex(0x121318));
        assert_eq!(dark.foreground, Color::hex(0xf2f2f6));
        assert_eq!(dark.surface, Color::hex(0x212229));
        assert_eq!(dark.muted, Color::hex(0x292a34));
        assert_eq!(dark.muted_foreground, Color::hex(0xb0b1bf));
        assert_eq!(dark.border, Color::hex(0x30313b));
        assert_eq!(dark.border_strong, Color::hex(0x9294a5));
        assert_eq!(dark.secondary, Color::hex(0x16463b));
        assert_eq!(dark.secondary_foreground, Color::hex(0xf2f2f6));
        assert_eq!(dark.font_size, 24.0);
        assert!(dark.is_dark());
        assert!(!light.is_dark());
    }

    #[test]
    fn wrapped_line_count_breaks_words_and_cjk_at_real_advances() {
        let width_in_chars = |text: &str| text.chars().count() as f32;
        assert_eq!(
            wrapped_line_count("one two three", 8.0, width_in_chars),
            2.0
        );
        assert_eq!(wrapped_line_count("one two", 8.0, width_in_chars), 1.0);
        assert_eq!(wrapped_line_count("一二三四", 2.0, width_in_chars), 2.0);
        assert_eq!(wrapped_line_count("one\n\ntwo", 10.0, width_in_chars), 3.0);
        assert_eq!(wrapped_line_count("  ", 10.0, width_in_chars), 1.0);
        // CPUI splits an over-wide unit by grapheme, never by splitting a
        // grapheme; pin that parity here at the call site.
        assert_eq!(
            wrapped_line_count("extraordinarily", 4.0, width_in_chars),
            4.0
        );
        assert_eq!(wrapped_line_count("你好吗，世界", 3.0, width_in_chars), 3.0);
    }

    #[test]
    fn window_geometry_is_saved_as_physical_bounds_and_reloaded() {
        let root =
            std::env::temp_dir().join(format!("livetrans-window-bounds-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let path = root.join("config/v1.0.0/settings.json");
        let mut app = ProbeApp::open_desktop_config(&path);
        let writes = app.persistence_writes().unwrap().0;
        app.window_main = Some(window_geometry::LogicalRect::new(
            120.0, 64.0, 1180.0, 760.0,
        ));
        app.window_main_scale = 1.25;
        app.window_overlay = Some(window_geometry::LogicalRect::new(
            420.0, 648.0, 860.0, 152.0,
        ));
        app.window_overlay_scale = 1.25;
        app.capture_window_bounds();
        assert_eq!(
            app.prefs.bounds,
            vec![150, 80, 1475, 950, 525, 810, 1075, 190]
        );
        assert_eq!(
            app.persistence_writes().unwrap().0,
            writes + 1,
            "persistence_error={:?}",
            app.persistence_error
        );
        app.capture_window_bounds();
        assert_eq!(app.persistence_writes().unwrap().0, writes + 1);
        let reopened = ProbeApp::open_desktop_config(&path);
        assert_eq!(reopened.prefs.bounds, app.prefs.bounds);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn display_change_reclamps_main_and_recentres_the_open_overlay() {
        let mut app = ProbeApp::new();
        app.window_main = Some(window_geometry::LogicalRect::new(
            2000.0, 200.0, 1180.0, 760.0,
        ));
        app.window_main_scale = 1.0;
        app.window_overlay = Some(window_geometry::LogicalRect::new(
            1200.0, 700.0, 860.0, 152.0,
        ));
        app.window_overlay_scale = 1.0;
        let work = window_geometry::LogicalRect::new(0.0, 0.0, 1600.0, 900.0);
        let target = app.apply_display_change(
            window_geometry::LogicalRect::new(2000.0, 200.0, 1180.0, 760.0),
            1.0,
            work,
        );
        // WM_DISPLAYCHANGE passes empty bounds to Restore: the current main
        // rectangle is only clamped, never reset to the persisted startup
        // rectangle. The overlay returns to bottom-centre for its own size.
        assert_eq!(
            target,
            window_geometry::LogicalRect::new(420.0, 140.0, 1180.0, 760.0)
        );
        assert_eq!(app.window_main, Some(target));
        assert_eq!(app.overlay_position, Some((370.0, 700.0)));
        assert_eq!(
            app.window_overlay,
            Some(window_geometry::LogicalRect::new(
                370.0, 700.0, 860.0, 152.0
            ))
        );
        assert!(app.overlay_needs_placement);

        let mut closed = ProbeApp::new();
        let closed_target = closed.apply_display_change(
            window_geometry::LogicalRect::new(0.0, 0.0, 1180.0, 760.0),
            1.0,
            work,
        );
        let (overlay_width, overlay_height) = overlay_size(&closed.prefs);
        assert_eq!(
            closed_target,
            window_geometry::LogicalRect::new(0.0, 0.0, 1180.0, 760.0)
        );
        assert_eq!(
            closed.overlay_position,
            Some((
                (1600.0 - overlay_width) / 2.0,
                900.0 - overlay_height - 48.0
            ))
        );
        assert!(closed.window_overlay.is_none());
        assert!(!closed.overlay_needs_placement);
    }

    #[test]
    fn settled_window_geometry_is_saved_after_a_400ms_debounce() {
        let root =
            std::env::temp_dir().join(format!("livetrans-window-autosave-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let path = root.join("config/v1.0.0/settings.json");
        let mut app = ProbeApp::open_desktop_config(&path);
        let writes = app.persistence_writes().unwrap().0;
        let start = std::time::Instant::now();
        app.window_main = Some(window_geometry::LogicalRect::new(
            100.0, 80.0, 1180.0, 760.0,
        ));
        app.window_main_scale = 1.0;
        assert!(
            !app.advance_window_bounds_autosave(start),
            "the first observed geometry only records the baseline"
        );
        assert!(app.window_save_due.is_none());
        assert_eq!(app.persistence_writes().unwrap().0, writes);

        app.window_main = Some(window_geometry::LogicalRect::new(
            140.0, 96.0, 1200.0, 800.0,
        ));
        assert!(app.advance_window_bounds_autosave(start + std::time::Duration::from_millis(100)));
        assert_eq!(
            app.window_save_due,
            Some(start + std::time::Duration::from_millis(500))
        );
        // Another move restarts the debounce: no save while the window is being dragged.
        app.window_main = Some(window_geometry::LogicalRect::new(
            160.0, 110.0, 1200.0, 800.0,
        ));
        assert!(app.advance_window_bounds_autosave(start + std::time::Duration::from_millis(250)));
        assert_eq!(
            app.window_save_due,
            Some(start + std::time::Duration::from_millis(650))
        );
        assert!(!app.advance_window_bounds_autosave(start + std::time::Duration::from_millis(600)));
        assert_eq!(app.persistence_writes().unwrap().0, writes);
        assert!(!app.advance_window_bounds_autosave(start + std::time::Duration::from_millis(650)));
        assert!(app.window_save_due.is_none());
        assert_eq!(app.prefs.bounds, vec![160, 110, 1200, 800, 0, 0, 0, 0]);
        assert_eq!(app.persistence_writes().unwrap().0, writes + 1);
        // Still unchanged: the deadline is consumed once.
        assert!(!app.advance_window_bounds_autosave(start + std::time::Duration::from_secs(5)));
        assert_eq!(app.persistence_writes().unwrap().0, writes + 1);
        assert_eq!(
            ProbeApp::open_desktop_config(&path).prefs.bounds,
            app.prefs.bounds
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn settled_overlay_drag_is_clamped_into_its_work_area_before_saving() {
        let root =
            std::env::temp_dir().join(format!("livetrans-overlay-settle-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let path = root.join("config/v1.0.0/settings.json");
        let mut app = ProbeApp::open_desktop_config(&path);
        let main = window_geometry::LogicalRect::new(100.0, 80.0, 1180.0, 760.0);
        let overlay = window_geometry::LogicalRect::new(1800.0, 200.0, 860.0, 152.0);
        app.window_main = Some(main);
        app.window_main_scale = 1.0;
        app.window_overlay = Some(overlay);
        app.window_overlay_scale = 1.0;
        app.window_work_areas = vec![window_geometry::LogicalRect::new(0.0, 0.0, 1920.0, 1040.0)];
        app.window_saved_geometry = Some((main, Some(overlay)));
        let start = std::time::Instant::now();
        app.window_save_due = Some(start);
        assert!(!app.advance_window_bounds_autosave(start));
        let settled = window_geometry::LogicalRect::new(1060.0, 200.0, 860.0, 152.0);
        assert_eq!(app.window_overlay, Some(settled));
        assert_eq!(app.overlay_position, Some((1060.0, 200.0)));
        assert!(app.overlay_needs_placement);
        assert_eq!(
            app.window_saved_geometry,
            Some((main, Some(settled))),
            "the clamped position is the new debounce baseline"
        );
        assert_eq!(
            app.prefs.bounds,
            vec![100, 80, 1180, 760, 1060, 200, 860, 152]
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn desktop_window_initial_options_match_the_original_flutter_host() {
        let options = desktop_options(Appearance::Light, 14.0).unwrap();
        assert_eq!(options.size, (980.0, 710.0));
        for shell in [
            desktop_shell_options(Appearance::Light, 14.0).unwrap(),
            overlay_options(),
        ] {
            assert_eq!(shell.icon.unwrap().size(), (32, 32));
        }
        assert_eq!(options.min_size, Some((620.0, 460.0)));
        assert!(options.centered && options.position.is_none());
        // The larger baseline remains for off-screen evidence renders only.
        assert_eq!((MAIN_WIDTH, MAIN_HEIGHT), (1180.0, 760.0));
    }

    #[test]
    fn tray_reinstall_failure_only_reveals_a_hidden_main_window() {
        assert!(tray_reinstall_failure_requires_recovery(false));
        assert!(!tray_reinstall_failure_requires_recovery(true));
    }

    #[test]
    fn copy_feedback_uses_the_original_1500ms_deadline() {
        let mut app = ProbeApp::new();
        let start = std::time::Duration::from_secs(10);
        app.copy_feedback_until = Some(start + std::time::Duration::from_millis(1500));
        assert!(app.copy_feedback_active(start));
        assert!(app.copy_feedback_active(start + std::time::Duration::from_millis(1499)));
        assert!(!app.copy_feedback_active(start + std::time::Duration::from_millis(1500)));
    }
}
