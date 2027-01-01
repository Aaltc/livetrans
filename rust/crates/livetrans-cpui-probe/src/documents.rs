use super::{CaptionMode, ProbeApp};
use cpui::{FileDialog, FileDialogOutcome, IconName, Ui};
use livetrans_core::{Caption, HistoryStore};
use livetrans_live::LiveEvent;
use std::collections::HashMap;
use std::path::PathBuf;

pub(super) fn history_root(path: &std::path::Path) -> PathBuf {
    let parent = path.parent().unwrap_or(std::path::Path::new("."));
    if parent.file_name().is_some_and(|n| n == "v1.0.0")
        && parent
            .parent()
            .and_then(|p| p.file_name())
            .is_some_and(|n| n == "config")
    {
        parent
            .parent()
            .and_then(|p| p.parent())
            .unwrap_or(parent)
            .to_path_buf()
    } else {
        parent.to_path_buf()
    }
}

impl ProbeApp {
    pub(super) fn document_command(&mut self, command: super::service::Command) {
        if let Some(service) = &self.service
            && let Err(error) = service.send(command)
        {
            self.last_action = error;
        }
    }
    pub(super) fn open_export(&mut self, ui: &mut Ui<'_>, cues: Vec<Caption>, mode: CaptionMode) {
        if cues.is_empty() {
            self.last_action = "没有可导出的内容".into();
            return;
        }
        self.export_mode = if cues.iter().any(|c| !c.translation.is_empty()) {
            mode
        } else {
            CaptionMode::Both
        };
        self.export_cues = cues;
        self.export_srt = false;
        ui.open_dialog("export-captions");
    }
    pub(super) fn document_dialogs(&mut self, ui: &mut Ui<'_>) {
        if ui
            .alert_dialog("clear-live", "清空当前字幕？")
            .description("已保存的历史记录会保留。")
            .cancel("取消")
            .confirm("确认删除")
            .confirmed()
        {
            if self.service.is_some()
                && (self.playback != super::PlaybackState::Ready || self.service_busy)
            {
                self.document_command(super::service::Command::Clear);
            } else {
                self.clear_captions();
            }
        }
        if ui
            .alert_dialog("delete-history", "删除这条记录？")
            .cancel("取消")
            .confirm("确认删除")
            .confirmed()
            && let Some(id) = self.deleting.take()
        {
            self.document_command(super::service::Command::DeleteHistory(id));
        }
        ui.dialog("export-captions")
            .title("导出字幕")
            .children(|ui| {
                ui.row().gap(10).children(|ui| {
                    for (srt, label) in [(false, "TXT"), (true, "SRT")] {
                        let b = ui.button(label);
                        let b = if self.export_srt == srt {
                            b.primary()
                        } else {
                            b.outline()
                        };
                        if b.clicked() {
                            self.export_srt = srt;
                        }
                    }
                });
                if self.export_cues.iter().any(|c| !c.translation.is_empty()) {
                    ui.row().gap(10).children(|ui| {
                        for (mode, label) in [
                            (CaptionMode::Both, "双语"),
                            (CaptionMode::Translation, "汉语"),
                        ] {
                            let b = ui.button(label);
                            let b = if self.export_mode == mode {
                                b.primary()
                            } else {
                                b.outline()
                            };
                            if b.clicked() {
                                self.export_mode = mode;
                            }
                        }
                    });
                }
                ui.row().justify_end().gap(10).children(|ui| {
                    if ui.button("取消").ghost().clicked() {
                        ui.close_dialog("export-captions");
                    }
                    if ui.button("导出").primary().clicked() {
                        ui.close_dialog("export-captions");
                        let extension = if self.export_srt { "srt" } else { "txt" };
                        ui.show_file_dialog(
                            "save-captions",
                            FileDialog::save_file().file_name(format!("LiveTrans.{extension}")),
                        );
                    }
                });
            });
        match ui.file_dialog_outcome("save-captions") {
            Some(FileDialogOutcome::Chosen([path])) => {
                let path = path.clone();
                let text = livetrans_core::export_captions(
                    &self.export_cues,
                    self.export_mode,
                    self.export_srt,
                );
                if text.is_empty() {
                    self.last_action = "没有可导出的内容".into();
                } else {
                    self.document_command(super::service::Command::Export(path, text));
                }
            }
            Some(FileDialogOutcome::Unavailable) => {
                self.last_action = "导出失败，请选择可写入的目录".into();
                self.service_error = Some(self.last_action.clone());
            }
            _ => {}
        }
    }
    pub(super) fn real_history_page(&mut self, ui: &mut Ui<'_>) {
        let theme = ui.theme();
        ui.column()
            .w_fill()
            .h_fill()
            .p(16)
            .gap(10)
            .rounded(12)
            .bg(theme.surface)
            .border(1, theme.border)
            .shadow(18., 4., theme.shadow)
            .children(|ui| {
                if let Some(id) = self.history_current {
                    ui.row().w_fill().items_center().gap(10).children(|ui| {
                        if ui
                            .button("返回")
                            .icon(IconName::ArrowLeft)
                            .ghost()
                            .clicked()
                        {
                            self.history_current = None;
                            self.copy_feedback_until = None;
                            self.history_requested = None;
                            self.history_cues.clear();
                        }
                        ui.text(super::platform::history_date(id));
                        ui.spacer();
                        let copied = self.copy_feedback_active(ui.elapsed());
                        if ui
                            .button("复制")
                            .icon(if copied {
                                IconName::Check
                            } else {
                                IconName::Copy
                            })
                            .icon_only()
                            .tooltip("复制")
                            .ghost()
                            .disabled(self.history_cues.is_empty())
                            .clicked()
                        {
                            let text = livetrans_core::export_captions(
                                &self.history_cues,
                                CaptionMode::Both,
                                false,
                            );
                            if text.is_empty() {
                                self.last_action = "当前没有可复制的内容".into();
                            } else {
                                ui.copy_text(text);
                                self.copy_feedback_until =
                                    Some(ui.elapsed() + std::time::Duration::from_millis(1500));
                            }
                        }
                        if ui
                            .button("导出")
                            .icon(IconName::Download)
                            .icon_only()
                            .tooltip("导出")
                            .ghost()
                            .disabled(self.history_cues.is_empty())
                            .clicked()
                        {
                            self.open_export(ui, self.history_cues.clone(), CaptionMode::Both);
                        }
                    });
                    ui.separator();
                    ui.scroll().h_fill().w_fill().children(|ui| {
                        for cue in &self.history_cues {
                            ui.column().w_fill().p(8).gap(5).children(|ui| {
                                ui.text(super::caption_clock(cue.start))
                                    .muted()
                                    .text_size(12);
                                ui.text(cue.display_source()).selectable().text_size(16);
                                if !cue.translation.is_empty() {
                                    ui.text(cue.display_translation())
                                        .selectable()
                                        .text_size(16)
                                        .text_color(theme.accent);
                                }
                            });
                        }
                    });
                } else if self.history_ids.is_empty() {
                    ui.column()
                        .w_fill()
                        .h_fill()
                        .gap(10)
                        .items_center()
                        .justify_center()
                        .children(|ui| {
                            ui.icon(IconName::History)
                                .size(38.)
                                .text_color(theme.accent);
                            ui.heading("暂无历史记录");
                            ui.text(if self.prefs.remember {
                                "结束识别后，字幕会自动保存在本机"
                            } else {
                                "在设置中开启「保存历史记录」后，将保存新的字幕"
                            })
                            .muted();
                        });
                } else {
                    ui.text(format!("共 {} 条记录", self.history_ids.len()))
                        .muted();
                    ui.separator();
                    ui.scroll().h_fill().w_fill().children(|ui| {
                        for id in self.history_ids.clone() {
                            ui.row()
                                .w_fill()
                                .py(6)
                                .items_center()
                                .gap(10)
                                .children(|ui| {
                                    if ui
                                        .button(super::platform::history_date(id))
                                        .icon(IconName::History)
                                        .large()
                                        .ghost()
                                        .clicked()
                                    {
                                        self.history_requested = Some(id);
                                        self.document_command(
                                            super::service::Command::ReadHistory(id),
                                        );
                                    }
                                    ui.spacer();
                                    if ui
                                        .button("删除记录")
                                        .icon(IconName::Trash)
                                        .icon_only()
                                        .tooltip("删除记录")
                                        .ghost()
                                        .clicked()
                                    {
                                        self.deleting = Some(id);
                                        ui.open_dialog("delete-history");
                                    }
                                });
                        }
                    });
                }
            });
    }
    pub(super) fn begin_shutdown(&mut self) {
        self.capture_window_bounds();
        if self.exiting {
            return;
        }
        self.exiting = true;
        if self.service.is_none() {
            self.service_closed = true;
        }
        if let Some(waker) = &self.app_waker {
            waker.wake();
        }
    }
}

pub(super) struct Archive {
    pub store: HistoryStore,
    pub remember: bool,
    started: Option<i64>,
    cues: Vec<Caption>,
    indices: HashMap<(u64, u64), usize>,
}
impl Archive {
    pub fn new(root: PathBuf, remember: bool) -> Self {
        Self {
            store: HistoryStore::new(root),
            remember,
            started: None,
            cues: Vec::new(),
            indices: HashMap::new(),
        }
    }
    pub fn begin(&mut self, id: i64) {
        self.started = Some(id);
        self.cues.clear();
        self.indices.clear();
    }
    pub fn apply(&mut self, event: &LiveEvent) -> Result<bool, String> {
        match event {
            LiveEvent::ResultsCleared => {
                self.cues.clear();
                self.indices.clear();
            }
            LiveEvent::Update(update) => {
                for caption in &update.captions {
                    let cue = Caption::new(
                        caption.start_ms,
                        caption.end_ms,
                        &caption.source,
                        "en",
                        caption.translation.as_deref().unwrap_or(""),
                    );
                    let key = (update.stream_id, caption.id);
                    if let Some(index) = self.indices.get(&key) {
                        self.cues[*index] = cue;
                    } else {
                        self.indices.insert(key, self.cues.len());
                        self.cues.push(cue);
                    }
                }
            }
            LiveEvent::Stopped { .. } => {
                if let Some(id) = self.started.take()
                    && self.remember
                    && !self.cues.is_empty()
                {
                    self.store
                        .record(id, &self.cues)
                        .map_err(|e| format!("历史记录写入失败，请检查磁盘空间：{e:#}"))?;
                    return Ok(true);
                }
            }
            _ => {}
        }
        Ok(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use livetrans_live::{LiveCaption, LiveUpdate};
    fn update(source: &str) -> LiveEvent {
        LiveEvent::Update(LiveUpdate {
            stream_id: 1,
            transcript: String::new(),
            partial: String::new(),
            partial_translation: String::new(),
            partial_translation_status: Default::default(),
            partial_revision: 0,
            partial_start_ms: 0,
            partial_end_ms: 0,
            decoded: true,
            asr_decode_ms: 1,
            buffered_audio_ms: 0.,
            captured_audio_ms: 0.,
            captions: vec![LiveCaption {
                id: 1,
                start_ms: 120,
                end_ms: 900,
                source: source.into(),
                translation: Some("你好".into()),
                translation_error: None,
                translation_cached: false,
                no_speech_probability: None,
                avg_log_probability: None,
                speaker_id: None,
            }],
            current_speaker_id: None,
        })
    }
    #[test]
    fn clear_barrier_keeps_saved_history_and_only_records_results_after_clear() {
        let root = std::env::temp_dir().join(format!("livetrans-clear-{}", std::process::id()));
        let mut archive = Archive::new(root, true);
        archive.begin(1_800_000_000_000_003);
        archive.apply(&update("old")).unwrap();
        archive.apply(&LiveEvent::ResultsCleared).unwrap();
        archive.apply(&update("new")).unwrap();
        archive
            .apply(&LiveEvent::Stopped {
                reason: "requested".into(),
            })
            .unwrap();
        let saved = archive.store.read(1_800_000_000_000_003).unwrap();
        assert_eq!(saved.len(), 1);
        assert_eq!(saved[0].source, "new");
        archive.begin(1_800_000_000_000_004);
        archive.apply(&update("cleared")).unwrap();
        archive.apply(&LiveEvent::ResultsCleared).unwrap();
        assert!(
            !archive
                .apply(&LiveEvent::Stopped {
                    reason: "exit".into()
                })
                .unwrap()
        );
        assert_eq!(
            archive.store.sessions().unwrap(),
            vec![1_800_000_000_000_003]
        );
        archive.store.clear().unwrap();
    }
    #[test]
    fn stop_records_final_revision_once_and_remember_off_preserves_existing_history() {
        let root = std::env::temp_dir().join(format!("livetrans-archive-{}", std::process::id()));
        let mut archive = Archive::new(root, true);
        archive.begin(1_800_000_000_000_001);
        archive.apply(&update("Hello")).unwrap();
        archive.apply(&update("Hello.")).unwrap();
        assert!(
            archive
                .apply(&LiveEvent::Stopped {
                    reason: "requested".into()
                })
                .unwrap()
        );
        let cues = archive.store.read(1_800_000_000_000_001).unwrap();
        assert_eq!(cues.len(), 1);
        assert_eq!(cues[0], Caption::new(120, 900, "Hello.", "en", "你好"));
        assert!(
            !archive
                .apply(&LiveEvent::Stopped {
                    reason: "duplicate".into()
                })
                .unwrap()
        );
        archive.begin(1_800_000_000_000_002);
        archive.apply(&update("Not saved")).unwrap();
        archive.remember = false;
        assert!(
            !archive
                .apply(&LiveEvent::Stopped {
                    reason: "shutdown".into()
                })
                .unwrap()
        );
        assert_eq!(
            archive.store.sessions().unwrap(),
            vec![1_800_000_000_000_001]
        );
        archive.store.clear().unwrap();
    }
}
