//! Model inventory and user-initiated transfers. No network access during discovery.
use super::{PlaybackState, ProbeApp, RecognitionModel, service};
use cpui::{IconName, Ui, Waker};
use livetrans_core::{WHISPER_MODELS, WhisperModelSpec};
use std::{
    fs::{self, File},
    io,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    thread::{self, JoinHandle},
    time::Duration,
};

pub(super) fn path(root: &Path, spec: &WhisperModelSpec) -> PathBuf {
    root.join("models")
        .join(spec.local_directory_name)
        .join(spec.file_name)
}

#[derive(Default, Clone, Debug, PartialEq)]
enum State {
    #[default]
    Unknown,
    Checking,
    Missing,
    Invalid,
    Ready,
    Downloading(u64),
    Verifying,
    Installing,
    Failed(String),
}
impl State {
    fn busy(&self) -> bool {
        matches!(
            self,
            Self::Checking | Self::Downloading(_) | Self::Verifying | Self::Installing
        )
    }
    fn label(&self, selected: bool, active: bool) -> &'static str {
        match self {
            Self::Checking | Self::Verifying => "正在校验",
            Self::Unknown => "待检测",
            Self::Missing if selected => "当前使用 · 文件缺失",
            Self::Missing => "未下载",
            Self::Invalid => "文件损坏",
            Self::Ready if selected && active => "当前使用 · 已加载",
            Self::Ready if selected => "当前使用 · 加载中",
            Self::Ready => "已就绪",
            Self::Downloading(_) => "下载中",
            Self::Installing => "正在安装",
            Self::Failed(_) => "操作失败",
        }
    }
}
#[derive(Default)]
pub(super) struct Entry {
    state: Arc<Mutex<State>>,
    log: Arc<Mutex<std::collections::VecDeque<String>>>,
    cancel: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
}
impl Drop for Entry {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Release);
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}
impl Entry {
    fn snapshot(&self) -> State {
        self.state.lock().unwrap().clone()
    }
    fn start(&mut self, spec: &'static WhisperModelSpec, download: bool, waker: Waker) {
        let previous = self.snapshot();
        if previous.busy() {
            return;
        }
        let dest = path(&service::resource_root(), spec);
        let shared = self.state.clone();
        let log = self.log.clone();
        self.cancel = Arc::default();
        let cancel = self.cancel.clone();
        *self.state.lock().unwrap() = if download {
            State::Downloading(0)
        } else {
            State::Checking
        };
        let worker = thread::Builder::new()
            .name(format!("model-{}", spec.home_label))
            .spawn(move || {
                let record = |message: String| {
                    let mut lines = log.lock().unwrap();
                    if lines.len() >= 24 {
                        lines.pop_front();
                    }
                    lines.push_back(message);
                };
                record(if download {
                    "准备下载".into()
                } else {
                    "开始检测".into()
                });
                let publish = |next: State| {
                    match &next {
                        State::Downloading(_) => {}
                        State::Failed(e) => record(e.clone()),
                        State::Ready => record("文件大小及 SHA-256 校验通过".into()),
                        _ => record(next.label(false, false).into()),
                    }
                    *shared.lock().unwrap() = next;
                    waker.wake();
                };
                let result = if download {
                    fetch(spec, &dest, &cancel, &publish).map(|()| State::Ready)
                } else {
                    inspect(spec, &dest, &cancel)
                };
                publish(match result {
                    Ok(state) => state,
                    Err(_) if cancel.load(Ordering::Acquire) => {
                        record("已取消".into());
                        previous
                    }
                    Err(e) => State::Failed(format!(
                        "{}失败，{e}",
                        if download { "下载" } else { "检测" }
                    )),
                });
            });
        match worker {
            Ok(worker) => self.worker = Some(worker),
            Err(e) => *self.state.lock().unwrap() = State::Failed(e.to_string()),
        }
    }
}

fn check_cancel(cancel: &AtomicBool) -> io::Result<()> {
    if cancel.load(Ordering::Acquire) {
        Err(io::Error::new(io::ErrorKind::Interrupted, "已取消"))
    } else {
        Ok(())
    }
}

#[cfg(windows)]
fn digest(mut file: File, cancel: &AtomicBool) -> io::Result<String> {
    use std::{io::Read, ptr::null_mut};
    use windows_sys::Win32::Security::Cryptography::*;
    struct Hash(BCRYPT_HASH_HANDLE);
    impl Drop for Hash {
        fn drop(&mut self) {
            // SAFETY: Created successfully below, exclusively owned until drop.
            unsafe {
                BCryptDestroyHash(self.0);
            }
        }
    }
    fn check(status: i32) -> io::Result<()> {
        if status < 0 {
            Err(io::Error::other(format!(
                "Windows SHA-256 校验错误 {status:#x}"
            )))
        } else {
            Ok(())
        }
    }
    let mut handle = null_mut();
    // SAFETY: Windows 10+ SHA-256 pseudo handle. CNG owns the hash buffer.
    check(unsafe {
        BCryptCreateHash(
            BCRYPT_SHA256_ALG_HANDLE,
            &mut handle,
            null_mut(),
            0,
            null_mut(),
            0,
            0,
        )
    })?;
    let hash = Hash(handle);
    let mut buffer = vec![0u8; 1024 * 1024];
    loop {
        check_cancel(cancel)?;
        let count = file.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        // SAFETY: The initialized prefix fits in u32 and is borrowed only for this call.
        check(unsafe { BCryptHashData(hash.0, buffer.as_ptr(), count as u32, 0) })?;
    }
    let mut bytes = [0u8; 32];
    // SAFETY: The output is exactly the length required by SHA-256.
    check(unsafe { BCryptFinishHash(hash.0, bytes.as_mut_ptr(), 32, 0) })?;
    Ok(bytes.iter().map(|b| format!("{b:02x}")).collect())
}
#[cfg(not(windows))]
fn digest(_file: File, _cancel: &AtomicBool) -> io::Result<String> {
    Err(io::Error::other("模型校验需要 Windows"))
}

fn inspect(spec: &WhisperModelSpec, dest: &Path, cancel: &AtomicBool) -> io::Result<State> {
    check_cancel(cancel)?;
    let file = match File::open(dest) {
        Ok(file) => file,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(State::Missing),
        Err(e) => return Err(e),
    };
    if file.metadata()?.len() != spec.size || digest(file, cancel)? != spec.sha256 {
        Ok(State::Invalid)
    } else {
        Ok(State::Ready)
    }
}

// The partial file is keyed by the pinned model digest. Keep it across
// interruptions, but never reuse a complete file that failed verification.
struct Staged(PathBuf);
fn install(
    spec: &WhisperModelSpec,
    temp: &Staged,
    dest: &Path,
    cancel: &AtomicBool,
    publish: &impl Fn(State),
) -> io::Result<()> {
    publish(State::Verifying);
    if inspect(spec, &temp.0, cancel)? != State::Ready {
        fs::remove_file(&temp.0)?;
        return Err(io::Error::other("文件大小或 SHA-256 不匹配，原文件已保留"));
    }
    check_cancel(cancel)?;
    publish(State::Installing);
    fs::rename(&temp.0, dest)
}

fn fetch(
    spec: &WhisperModelSpec,
    dest: &Path,
    cancel: &AtomicBool,
    publish: &impl Fn(State),
) -> io::Result<()> {
    check_cancel(cancel)?;
    if inspect(spec, dest, cancel)? == State::Ready {
        return Ok(());
    }
    fs::create_dir_all(
        dest.parent()
            .ok_or_else(|| io::Error::other("模型目录无效"))?,
    )?;
    fetch_staged(spec, dest, cancel, publish, |temp, file, offset| {
        transfer(spec, temp, file, offset, cancel, publish)
    })
}

fn fetch_staged(
    spec: &WhisperModelSpec,
    dest: &Path,
    cancel: &AtomicBool,
    publish: &impl Fn(State),
    mut transfer: impl FnMut(&Staged, File, u64) -> io::Result<()>,
) -> io::Result<()> {
    let lock = File::options()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(dest.with_extension("download.lock"))?;
    lock.try_lock()
        .map_err(|_| io::Error::other("另一个窗口正在下载该模型"))?;
    let temp = Staged(dest.with_extension(format!("{}.part", spec.sha256)));
    loop {
        check_cancel(cancel)?;
        let offset = match fs::symlink_metadata(&temp.0) {
            Ok(info) if !info.file_type().is_file() => {
                return Err(io::Error::other("模型暂存文件无效"));
            }
            Ok(info) if info.len() > spec.size => {
                fs::remove_file(&temp.0)?;
                0
            }
            Ok(info) => info.len(),
            Err(e) if e.kind() == io::ErrorKind::NotFound => 0,
            Err(e) => return Err(e),
        };
        if offset == spec.size {
            break;
        }
        let file = File::options().create(true).append(true).open(&temp.0)?;
        publish(State::Downloading(offset));
        match transfer(&temp, file, offset) {
            // An origin may ignore Range. Retry once from zero, never
            // concatenate a full response to the old partial download.
            Err(e) if offset > 0 && e.kind() == io::ErrorKind::Unsupported => {
                fs::remove_file(&temp.0)?;
            }
            Err(e) => return Err(e),
            Ok(()) => {
                if fs::metadata(&temp.0)?.len() < spec.size {
                    return Err(io::Error::other("文件不完整，请重试以继续下载"));
                }
                break;
            }
        }
    }
    install(spec, &temp, dest, cancel, publish)
}

fn transfer(
    spec: &WhisperModelSpec,
    temp: &Staged,
    file: File,
    offset: u64,
    cancel: &AtomicBool,
    publish: &impl Fn(State),
) -> io::Result<()> {
    #[cfg(windows)]
    let mut cmd = {
        use std::os::windows::process::CommandExt;
        let root = std::env::var_os("SystemRoot")
            .ok_or_else(|| io::Error::other("找不到 Windows 目录"))?;
        let mut cmd = Command::new(PathBuf::from(root).join("System32/curl.exe"));
        cmd.creation_flags(0x08000000);
        cmd
    };
    #[cfg(not(windows))]
    let mut cmd = Command::new("curl");
    let url = format!(
        "{}/resolve/{}/{}",
        spec.repository_url, spec.revision, spec.file_name
    );
    cmd.args([
        "--disable",
        "--proto",
        "=https",
        "--proto-redir",
        "=https",
        "--location",
        "--fail",
        "--silent",
        "--connect-timeout",
        "20",
        "--speed-limit",
        "1024",
        "--speed-time",
        "30",
        "--max-filesize",
    ])
    .arg((spec.size - offset).to_string());
    if offset > 0 {
        cmd.arg("--continue-at").arg(offset.to_string());
    }
    let mut child = cmd
        .arg(url)
        .stdin(Stdio::null())
        .stdout(file)
        .stderr(Stdio::null())
        .spawn()?;
    drop(cmd);
    loop {
        let status = check_cancel(cancel).and_then(|_| child.try_wait());
        match status {
            Ok(Some(exit)) if exit.success() => break,
            Ok(Some(exit)) if offset > 0 && matches!(exit.code(), Some(33 | 36)) => {
                return Err(io::Error::new(
                    io::ErrorKind::Unsupported,
                    "服务器不支持续传",
                ));
            }
            Ok(Some(exit)) => {
                return Err(io::Error::other(format!(
                    "请检查网络、代理和磁盘空间（curl {}）",
                    exit.code().unwrap_or(-1)
                )));
            }
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(e);
            }
            Ok(None) => {}
        }
        if let Ok(meta) = fs::metadata(&temp.0) {
            publish(State::Downloading(meta.len()));
        }
        thread::sleep(Duration::from_millis(160));
    }
    Ok(())
}

impl ProbeApp {
    pub(super) fn check_selected(&mut self, waker: Waker) {
        if let Some(i) = self.model_index()
            && self.models[i].snapshot() == State::Unknown
        {
            self.models[i].start(&WHISPER_MODELS[i], false, waker);
        }
    }
    fn model_index(&self) -> Option<usize> {
        if let Some(target) = service::pinned_model() {
            let root = service::resource_root();
            return WHISPER_MODELS
                .iter()
                .position(|spec| path(&root, spec) == target);
        }
        Some(usize::from(self.model == RecognitionModel::Large))
    }
    pub(super) fn model_ready(&self) -> bool {
        self.model_index()
            .is_none_or(|i| self.models[i].snapshot() == State::Ready)
    }

    pub(super) fn selected_model_busy(&self) -> bool {
        self.persistence.is_some()
            && self.playback == PlaybackState::Ready
            && self
                .model_index()
                .is_some_and(|i| self.models[i].snapshot().busy())
    }
    pub(super) fn model_issue(&self) -> Option<String> {
        if self.persistence.is_none() || self.playback != PlaybackState::Ready {
            return None;
        }
        let i = self.model_index()?;
        let name = WHISPER_MODELS[i].home_label;
        match self.models[i].snapshot() {
            State::Unknown | State::Ready => None,
            State::Invalid => Some(format!("{name} 模型文件损坏，请在设置中重新下载")),
            State::Missing => Some(format!("缺少 {name} 模型，请在设置中下载或切换模型")),
            State::Failed(e) => Some(format!("{name} 模型{e}")),
            other => Some(format!("{name} 模型{}", other.label(false, false))),
        }
    }
    pub(super) fn model_log(&self, ui: &mut Ui<'_>) {
        ui.dialog("model-log").title("模型日志").children(|ui| {
            ui.scroll().w_fill().h(220).children(|ui| {
                for (spec, entry) in WHISPER_MODELS.iter().zip(&self.models) {
                    ui.column().w_fill().p(8).gap(5).children(|ui| {
                        ui.text(spec.home_label).font_bold();
                        ui.text(path(&service::resource_root(), spec).display())
                            .selectable()
                            .muted()
                            .text_size(12);
                        let lines = entry.log.lock().unwrap().clone();
                        for line in lines {
                            ui.text(line).selectable().text_size(13);
                        }
                    });
                }
            });
            if ui.button("关闭日志").clicked() {
                ui.close_dialog("model-log");
            }
        });
    }
    pub(super) fn model_options(&mut self, ui: &mut Ui<'_>) {
        let theme = ui.theme();
        let running = self.service_busy || self.playback != PlaybackState::Ready;
        let pinned = service::pinned_model();
        let locked = running || pinned.is_some() || self.exiting;
        let busy = self.models.iter().any(|m| m.snapshot().busy());
        let mut refresh = false;
        ui.row().w_fill().items_center().children(|ui| {
            ui.text("语音识别模型")
                .text_color(theme.accent)
                .font_bold()
                .text_size(15);
            ui.spacer();
            refresh = ui
                .button("重新检测")
                .ghost()
                .icon(IconName::RotateCcw)
                .disabled(busy || self.exiting || running)
                .clicked();
            if ui.button("查看日志").ghost().clicked() {
                ui.open_dialog("model-log");
            }
        });
        if running {
            ui.text("语音识别运行期间不可切换模型")
                .muted()
                .text_size(12);
        }
        if let Some(target) = &pinned {
            let name = target.file_name().unwrap_or_default().to_string_lossy();
            ui.text(format!("CT2 启动参数已固定模型 · {name}"))
                .text_size(12)
                .muted()
                .truncate()
                .tooltip(target.display().to_string());
        }
        let current = pinned.as_ref().map_or(Some(self.model), |target| {
            [RecognitionModel::Base, RecognitionModel::Large]
                .into_iter()
                .zip(WHISPER_MODELS.iter())
                .find(|(_, spec)| *target == path(&service::resource_root(), spec))
                .map(|(model, _)| model)
        });
        let mut choice = current;
        for (i, model) in [RecognitionModel::Base, RecognitionModel::Large]
            .into_iter()
            .enumerate()
        {
            let spec = &WHISPER_MODELS[i];
            let selected = current == Some(model);
            if (refresh || self.models[i].snapshot() == State::Unknown) && !self.exiting {
                self.models[i].start(spec, false, ui.waker());
            }
            let state = self.models[i].snapshot();
            let load = self.preload.as_ref().and_then(|p| p.result.as_ref());
            let status = if selected && state == State::Ready && matches!(load, Some(Err(_))) {
                "当前使用 · 加载失败"
            } else {
                state.label(
                    selected,
                    self.playback != PlaybackState::Ready || matches!(load, Some(Ok(_))),
                )
            };
            let color = match state {
                State::Invalid | State::Failed(_) => theme.danger,
                State::Ready if selected => theme.accent,
                _ => theme.muted_foreground,
            };
            super::model_row(ui, model, &mut choice, locked, |ui| {
                ui.text(status).text_size(12).text_color(color);
                match &state {
                    State::Missing | State::Invalid => {
                        if ui
                            .button(if state == State::Invalid {
                                "重新下载"
                            } else {
                                "下载"
                            })
                            .small()
                            .outline()
                            .icon(IconName::Download)
                            .disabled(self.exiting || running && selected)
                            .clicked()
                        {
                            self.models[i].start(spec, true, ui.waker());
                        }
                    }
                    State::Downloading(_) | State::Verifying
                        if ui.button("取消下载").small().outline().clicked() =>
                    {
                        self.models[i].cancel.store(true, Ordering::Release);
                    }
                    _ => {}
                }
            });
            if let State::Downloading(bytes) = state {
                ui.progress(bytes as f64 / spec.size as f64).w_fill();
                ui.text(format!(
                    "{:.1} / {:.1} MB",
                    bytes as f64 / 1e6,
                    spec.size as f64 / 1e6
                ))
                .muted()
                .text_size(12);
            }
            if selected && let Some(Err(error)) = load {
                ui.text(error)
                    .text_color(theme.danger)
                    .text_size(12)
                    .line_clamp(2)
                    .tooltip(error);
            }
            if let State::Failed(error) = state {
                ui.text(error).text_color(theme.danger).text_size(12);
            }
        }
        if refresh {
            self.release_model();
        }
        if !locked
            && choice != current
            && let Some(model) = choice
        {
            self.select_model(model);
        }
    }
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;
    #[test]
    fn cancelled_or_corrupt_download_preserves_previous_model() {
        let root = std::env::temp_dir().join(format!("livetrans-stage-{}", std::process::id()));
        fs::create_dir_all(&root).unwrap();
        let dest = root.join("installed.bin");
        let mut spec = WHISPER_MODELS[0].clone();
        spec.size = 3;
        spec.sha256 = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
        let cancel = AtomicBool::new(false);
        fs::write(&dest, b"old").unwrap();
        let temp = Staged(root.join("staged.part"));
        for data in [b"ab".as_slice(), b"bad"] {
            fs::write(&temp.0, data).unwrap();
            assert!(install(&spec, &temp, &dest, &cancel, &|_| {}).is_err());
            assert_eq!(fs::read(&dest).unwrap(), b"old");
        }
        fs::write(&temp.0, b"abc").unwrap();
        cancel.store(true, Ordering::Release);
        assert!(install(&spec, &temp, &dest, &cancel, &|_| {}).is_err());
        assert_eq!(fs::read(&dest).unwrap(), b"old");
        cancel.store(false, Ordering::Release);
        install(&spec, &temp, &dest, &cancel, &|_| {}).unwrap();
        assert_eq!(fs::read(&dest).unwrap(), b"abc");
        assert!(!temp.0.exists());
        fs::remove_file(&dest).unwrap();
        assert_eq!(inspect(&spec, &dest, &cancel).unwrap(), State::Missing);
        fs::remove_dir(root).unwrap();
    }

    #[test]
    fn interrupted_transfer_resumes_and_handles_no_range_support() {
        use std::io::Write;
        let root = std::env::temp_dir().join(format!("livetrans-resume-{}", std::process::id()));
        fs::create_dir_all(&root).unwrap();
        let dest = root.join("installed.bin");
        let mut spec = WHISPER_MODELS[0].clone();
        spec.size = 3;
        spec.sha256 = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
        let cancel = AtomicBool::new(false);
        for supports_range in [true, false] {
            fs::write(&dest, b"old").unwrap();
            let first = fetch_staged(&spec, &dest, &cancel, &|_| {}, |_, mut file, offset| {
                assert_eq!(offset, 0);
                file.write_all(b"ab")?;
                Err(io::Error::other("模拟中断"))
            });
            assert!(first.is_err());
            assert_eq!(fs::read(&dest).unwrap(), b"old");
            let mut offsets = vec![];
            fetch_staged(&spec, &dest, &cancel, &|_| {}, |_, mut file, offset| {
                offsets.push(offset);
                if !supports_range && offset > 0 {
                    return Err(io::ErrorKind::Unsupported.into());
                }
                file.write_all(&b"abc"[offset as usize..])
            })
            .unwrap();
            assert_eq!(offsets, if supports_range { vec![2] } else { vec![2, 0] });
            assert_eq!(fs::read(&dest).unwrap(), b"abc");
        }
        fs::remove_file(dest.with_extension("download.lock")).unwrap();
        fs::remove_file(dest).unwrap();
        fs::remove_dir(root).unwrap();
    }

    #[test]
    fn local_model_inventory() {
        let Some(root) = std::env::var_os("LIVETRANS_TEST_MODEL_ROOT") else {
            return;
        };
        for spec in &WHISPER_MODELS {
            let file = path(Path::new(&root), spec);
            let state = inspect(spec, &file, &AtomicBool::new(false)).unwrap();
            eprintln!(
                "{} {} bytes SHA256 {} {state:?}",
                spec.file_name, spec.size, spec.sha256
            );
            assert_eq!(state, State::Ready);
        }
    }
}

#[cfg(test)]
pub(super) fn render_fixture() -> [Entry; 2] {
    let entries: [Entry; 2] = Default::default();
    for e in &entries {
        *e.state.lock().unwrap() = State::Ready;
    }
    entries
}

#[cfg(test)]
pub(super) fn missing_fixture() -> [Entry; 2] {
    let entries = render_fixture();
    *entries[1].state.lock().unwrap() = State::Missing;
    entries
}
