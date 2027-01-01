//! Necessary Windows interfaces; all tray/lifecycle policy remains Rust-owned.
#[derive(Clone, Copy, Default)]
pub(super) struct TrayState {
    pub active: bool,
    pub paused: bool,
    pub busy: bool,
    pub overlay: bool,
}
#[cfg(any(windows, test))]
impl TrayState {
    fn entries(self) -> [(usize, &'static str, bool); 4] {
        [
            (1, "打开主窗口", false),
            (
                2,
                if self.active {
                    "停止识别"
                } else {
                    "开始识别"
                },
                self.busy,
            ),
            (
                3,
                if self.paused {
                    "恢复识别"
                } else {
                    "暂停识别"
                },
                !self.active || self.busy,
            ),
            (
                4,
                if self.overlay {
                    "隐藏字幕"
                } else {
                    "显示字幕"
                },
                false,
            ),
        ]
    }
}

#[cfg(test)]
#[test]
fn tray_menu_tracks_recording_paused_busy_and_caption_states() {
    let mut state = TrayState::default();
    assert_eq!(
        state.entries(),
        [
            (1, "打开主窗口", false),
            (2, "开始识别", false),
            (3, "暂停识别", true),
            (4, "显示字幕", false)
        ]
    );
    state.active = true;
    state.overlay = true;
    assert_eq!(
        state.entries()[1..],
        [
            (2, "停止识别", false),
            (3, "暂停识别", false),
            (4, "隐藏字幕", false)
        ]
    );
    state.paused = true;
    assert_eq!(state.entries()[2], (3, "恢复识别", false));
    state.busy = true;
    assert_eq!(
        state.entries().map(|(_, _, disabled)| disabled),
        [false, true, true, false]
    );
}

#[derive(Debug)]
pub(super) enum TrayCommand {
    Open,
    Toggle,
    Pause,
    Overlay,
    Exit,
    Unavailable,
}

#[cfg(windows)]
pub(super) fn history_date(micros: i64) -> String {
    use windows_sys::Win32::{
        Foundation::{FILETIME, SYSTEMTIME},
        System::Time::{FileTimeToSystemTime, SystemTimeToTzSpecificLocalTimeEx},
    };
    let ticks = (i128::from(micros) + 11_644_473_600_000_000) * 10;
    if !(0..=i128::from(u64::MAX)).contains(&ticks) {
        return micros.to_string();
    }
    let ticks = ticks as u64;
    let file = FILETIME {
        dwLowDateTime: ticks as u32,
        dwHighDateTime: (ticks >> 32) as u32,
    };
    let mut utc = SYSTEMTIME::default();
    let mut local = SYSTEMTIME::default();
    // SAFETY: fixed-size initialized Windows structs; null selects the current system time zone.
    if unsafe { FileTimeToSystemTime(&file, &mut utc) } == 0
        || unsafe { SystemTimeToTzSpecificLocalTimeEx(std::ptr::null(), &utc, &mut local) } == 0
    {
        return micros.to_string();
    }
    format!(
        "{:04}-{:02}-{:02} {:02}:{:02}:{:02}",
        local.wYear, local.wMonth, local.wDay, local.wHour, local.wMinute, local.wSecond
    )
}
#[cfg(not(windows))]
pub(super) fn history_date(micros: i64) -> String {
    micros.to_string()
}

// The native shell uses the original Windows artwork. The in-app header
// intentionally uses a different, transparent speech-bubble logo.
pub(super) fn app_icon_png() -> Option<&'static [u8]> {
    let ico = include_bytes!("../../../../windows/runner/resources/app_icon.ico");
    let count = u16::from_le_bytes([ico[4], ico[5]]) as usize;
    let entry = ico
        .get(6..6 + 16 * count)?
        .as_chunks::<16>()
        .0
        .iter()
        .find(|entry| entry[0] == 32 && entry[1] == 32)?;
    let size = u32::from_le_bytes(entry[8..12].try_into().ok()?) as usize;
    let offset = u32::from_le_bytes(entry[12..16].try_into().ok()?) as usize;
    ico.get(offset..offset.checked_add(size)?)
}

#[cfg(windows)]
mod windows {
    use super::{TrayCommand, TrayState};
    use std::{
        cell::RefCell,
        sync::{Arc, Mutex, mpsc},
        thread::JoinHandle,
    };
    use windows_sys::Win32::{
        Foundation::*,
        System::LibraryLoader::GetModuleHandleW,
        UI::{Shell::*, WindowsAndMessaging::*},
    };
    const CALLBACK: u32 = WM_APP + 55;

    // Winit sets ICON_SMALL for Options::icon. Windows uses ICON_BIG for
    // task switching, so install the original resource there as well.
    pub(crate) fn install_taskbar_icon() {
        use windows_sys::Win32::System::Threading::GetCurrentThreadId;
        unsafe extern "system" fn visit(hwnd: HWND, _: LPARAM) -> i32 {
            let mut title = [0u16; 64];
            // SAFETY: EnumThreadWindows supplies our own thread's top-level windows.
            // The icon is shared by the module and must not be destroyed.
            unsafe {
                let len = GetWindowTextW(hwnd, title.as_mut_ptr(), title.len() as i32);
                if title[..len as usize]
                    .iter()
                    .copied()
                    .eq(super::super::APP_TITLE.encode_utf16())
                {
                    let icon =
                        LoadIconW(GetModuleHandleW(std::ptr::null()), 101usize as *const u16);
                    if !icon.is_null() {
                        SendMessageW(hwnd, WM_SETICON, ICON_BIG as usize, icon as isize);
                    }
                    return 0;
                }
            }
            1
        }
        // SAFETY: The callback borrows no caller data and runs synchronously.
        unsafe {
            EnumThreadWindows(GetCurrentThreadId(), Some(visit), 0);
        }
    }
    thread_local! {static CONTEXT:RefCell<Option<Context>>=const{RefCell::new(None)};}
    struct Context {
        events: mpsc::Sender<TrayCommand>,
        waker: cpui::Waker,
        state: Arc<Mutex<TrayState>>,
        icon: usize,
        taskbar: u32,
    }
    pub(crate) struct Tray {
        pub events: mpsc::Receiver<TrayCommand>,
        state: Arc<Mutex<TrayState>>,
        hwnd: usize,
        worker: Option<JoinHandle<()>>,
    }
    fn wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(Some(0)).collect()
    }
    fn emit(c: &Context, command: TrayCommand) {
        let _ = c.events.send(command);
        c.waker.wake();
    }
    fn icon_data(hwnd: HWND, icon: usize) -> NOTIFYICONDATAW {
        let mut data = NOTIFYICONDATAW {
            cbSize: std::mem::size_of::<NOTIFYICONDATAW>() as u32,
            hWnd: hwnd,
            uID: 1,
            uFlags: NIF_MESSAGE | NIF_ICON | NIF_TIP,
            uCallbackMessage: CALLBACK,
            hIcon: icon as HICON,
            ..Default::default()
        };
        let tip = wide("LiveTrans");
        data.szTip[..tip.len()].copy_from_slice(&tip);
        data
    }
    /// `desktop_host.cpp::Tray()` registers the icon with NIM_ADD and retries
    /// with NIM_MODIFY when that fails (for example while Explorer is still
    /// restoring the taskbar). Return whether either call succeeded.
    pub(super) fn notify_with_modify_fallback(mut notify: impl FnMut(u32) -> bool) -> bool {
        if notify(NIM_ADD) {
            return true;
        }
        notify(NIM_MODIFY)
    }
    /// Registers the real tray icon with the original NIM_ADD → NIM_MODIFY
    /// retry. Both failures lead to `TrayCommand::Unavailable`.
    fn register_tray_icon(hwnd: HWND, icon: usize) -> bool {
        // SAFETY: icon_data returns a fully initialized NOTIFYICONDATAW for the
        // tray window owned by this thread; each pointer is used only for the
        // duration of the Shell_NotifyIconW call.
        notify_with_modify_fallback(|message| unsafe {
            Shell_NotifyIconW(message, &icon_data(hwnd, icon)) != 0
        })
    }
    unsafe extern "system" fn procedure(
        hwnd: HWND,
        message: u32,
        wp: WPARAM,
        lp: LPARAM,
    ) -> LRESULT {
        // SAFETY: called by the owning thread's Windows message loop; handles belong to that thread.
        unsafe {
            if message == WM_CLOSE {
                DestroyWindow(hwnd);
                return 0;
            }
            if message == WM_DESTROY {
                let data = icon_data(hwnd, 0);
                Shell_NotifyIconW(NIM_DELETE, &data);
                PostQuitMessage(0);
                return 0;
            }
            CONTEXT.with(|slot| {
                let context = slot.borrow();
                let Some(c) = context.as_ref() else {
                    return;
                };
                if message == c.taskbar {
                    if !register_tray_icon(hwnd, c.icon) {
                        emit(c, TrayCommand::Unavailable);
                    }
                    return;
                }
                if message != CALLBACK {
                    return;
                }
                if lp as u32 == WM_LBUTTONUP {
                    emit(c, TrayCommand::Open);
                }
                if lp as u32 == WM_RBUTTONUP || lp as u32 == WM_CONTEXTMENU {
                    let state = *c.state.lock().unwrap_or_else(|e| e.into_inner());
                    let menu = CreatePopupMenu();
                    if menu.is_null() {
                        return;
                    }
                    let entries = state.entries();
                    for (id, label, disabled) in entries {
                        AppendMenuW(
                            menu,
                            if disabled { MF_GRAYED } else { MF_STRING },
                            id,
                            wide(label).as_ptr(),
                        );
                    }
                    AppendMenuW(menu, MF_SEPARATOR, 0, std::ptr::null());
                    AppendMenuW(menu, MF_STRING, 5, wide("退出软件").as_ptr());
                    let mut point = POINT::default();
                    GetCursorPos(&mut point);
                    SetForegroundWindow(hwnd);
                    let id = TrackPopupMenu(
                        menu,
                        TPM_RETURNCMD | TPM_RIGHTBUTTON,
                        point.x,
                        point.y,
                        0,
                        hwnd,
                        std::ptr::null(),
                    );
                    DestroyMenu(menu);
                    PostMessageW(hwnd, WM_NULL, 0, 0);
                    let command = match id {
                        1 => Some(TrayCommand::Open),
                        2 => Some(TrayCommand::Toggle),
                        3 => Some(TrayCommand::Pause),
                        4 => Some(TrayCommand::Overlay),
                        5 => Some(TrayCommand::Exit),
                        _ => None,
                    };
                    if let Some(command) = command {
                        emit(c, command);
                    }
                }
            });
            DefWindowProcW(hwnd, message, wp, lp)
        }
    }
    impl Tray {
        pub fn start(waker: cpui::Waker) -> Result<Self, String> {
            let (events, rx) = mpsc::channel();
            let (ready, ready_rx) = mpsc::sync_channel(1);
            let state = Arc::new(Mutex::new(TrayState::default()));
            let worker_state = state.clone();
            let worker = std::thread::Builder::new()
                .name("livetrans-tray".into())
                .spawn(move || {
                    // SAFETY: icon bytes are checked below; window/class/loop are owned by this thread,
                    // and each native handle is destroyed before thread return.
                    unsafe {
                        let Some(resource) = super::app_icon_png() else {
                            let _ = ready.send(Err("原版图标无效".into()));
                            return;
                        };
                        let icon = CreateIconFromResourceEx(
                            resource.as_ptr(),
                            resource.len() as u32,
                            1,
                            0x00030000,
                            32,
                            32,
                            LR_DEFAULTCOLOR,
                        );
                        if icon.is_null() {
                            let _ = ready.send(Err("系统托盘图标创建失败".into()));
                            return;
                        }
                        let instance = GetModuleHandleW(std::ptr::null());
                        let class = wide("LiveTransRustTray");
                        let wc = WNDCLASSW {
                            lpfnWndProc: Some(procedure),
                            hInstance: instance,
                            lpszClassName: class.as_ptr(),
                            ..Default::default()
                        };
                        RegisterClassW(&wc);
                        CONTEXT.with(|c| {
                            *c.borrow_mut() = Some(Context {
                                events,
                                waker,
                                state: worker_state,
                                icon: icon as usize,
                                taskbar: RegisterWindowMessageW(wide("TaskbarCreated").as_ptr()),
                            })
                        });
                        let hwnd = CreateWindowExW(
                            0,
                            class.as_ptr(),
                            wide("LiveTrans").as_ptr(),
                            0,
                            0,
                            0,
                            0,
                            0,
                            std::ptr::null_mut(),
                            std::ptr::null_mut(),
                            instance,
                            std::ptr::null(),
                        );
                        if hwnd.is_null() || !register_tray_icon(hwnd, icon as usize) {
                            if !hwnd.is_null() {
                                DestroyWindow(hwnd);
                            }
                            DestroyIcon(icon);
                            UnregisterClassW(class.as_ptr(), instance);
                            let _ = ready.send(Err(
                                "系统托盘不可用，识别时关闭窗口将最小化，空闲时将退出".into(),
                            ));
                            return;
                        }
                        if ready.send(Ok(hwnd as usize)).is_err() {
                            DestroyWindow(hwnd);
                        } else {
                            let mut message = MSG::default();
                            while GetMessageW(&mut message, std::ptr::null_mut(), 0, 0) > 0 {
                                TranslateMessage(&message);
                                DispatchMessageW(&message);
                            }
                        }
                        DestroyIcon(icon);
                        UnregisterClassW(class.as_ptr(), instance);
                        CONTEXT.with(|c| c.borrow_mut().take());
                    }
                })
                .map_err(|e| e.to_string())?;
            match ready_rx.recv() {
                Ok(Ok(hwnd)) => Ok(Self {
                    events: rx,
                    state,
                    hwnd,
                    worker: Some(worker),
                }),
                other => {
                    let _ = worker.join();
                    Err(match other {
                        Ok(Err(e)) => e,
                        _ => "系统托盘线程启动失败".into(),
                    })
                }
            }
        }
        pub fn update(&self, state: TrayState) {
            *self.state.lock().unwrap_or_else(|e| e.into_inner()) = state;
        }
    }
    impl Drop for Tray {
        fn drop(&mut self) {
            // SAFETY: hwnd belongs to our still-running tray thread; WM_CLOSE performs its cleanup.
            unsafe {
                PostMessageW(self.hwnd as HWND, WM_CLOSE, 0, 0);
            }
            if let Some(worker) = self.worker.take() {
                let _ = worker.join();
            }
        }
    }
}
#[cfg(windows)]
pub(super) use windows::{Tray, install_taskbar_icon};

#[cfg(all(test, windows))]
mod tests {
    use super::*;
    #[test]
    fn tray_registration_retries_with_modify_only_after_add_failed() {
        let mut calls = Vec::new();
        let registered = super::windows::notify_with_modify_fallback(|message| {
            calls.push(message);
            true
        });
        assert!(registered);
        assert_eq!(
            calls.len(),
            1,
            "NIM_MODIFY is not called after NIM_ADD succeeds"
        );

        let mut calls = Vec::new();
        let registered = super::windows::notify_with_modify_fallback(|message| {
            calls.push(message);
            calls.len() == 2
        });
        assert!(
            registered,
            "the NIM_MODIFY fallback can recover a failed NIM_ADD"
        );
        assert_eq!(calls.len(), 2);
        assert_ne!(calls[0], calls[1]);

        let mut calls = Vec::new();
        let registered = super::windows::notify_with_modify_fallback(|message| {
            calls.push(message);
            false
        });
        assert!(!registered);
        assert_eq!(calls.len(), 2);
    }
    #[test]
    fn real_windows_tray_releases_its_icon_window_and_thread() {
        if std::env::var("LIVETRANS_RUN_TRAY_TEST").as_deref() != Ok("1") {
            return;
        }
        for _ in 0..2 {
            let tray =
                Tray::start(cpui::Waker::new(|| {})).expect("native tray and original icon load");
            tray.update(TrayState {
                active: true,
                paused: false,
                busy: false,
                overlay: false,
            });
            drop(tray);
        }
    }
}
#[cfg(not(windows))]
pub(super) struct Tray {
    pub events: std::sync::mpsc::Receiver<TrayCommand>,
}
#[cfg(not(windows))]
impl Tray {
    pub fn start(_: cpui::Waker) -> Result<Self, String> {
        Err("系统托盘不可用".into())
    }
    pub fn update(&self, _: TrayState) {}
}
