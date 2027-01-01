//! Floating-caption interaction zones from desktop_host.cpp. All coordinates
//! here are logical pixels, including pointer deltas at non-100% Windows DPI.
use super::{CaptionWindowMetrics, DesktopPreferences, LogicalRect, ProbeApp, window_geometry};
use cpui::{CursorIcon, Ui};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Zone {
    Left,
    Right,
    Top,
    Bottom,
    Move,
    Text,
    Close,
}

fn zone(w: f32, h: f32, (x, y): (f32, f32)) -> Zone {
    if (8.0..=34.0).contains(&(w - x)) && (8.0..=34.0).contains(&y) {
        Zone::Close
    } else if x > w - 8. {
        Zone::Right
    } else if x < 8. {
        Zone::Left
    } else if y < 8. {
        Zone::Top
    } else if y > h - 8. {
        Zone::Bottom
    } else if y < 40. {
        Zone::Move
    } else {
        Zone::Text
    }
}

#[derive(Clone, Copy)]
pub(super) struct Gesture {
    target: Zone,
    start: LogicalRect,
    pointer: (f32, f32),
}

fn metrics(p: &DesktopPreferences) -> CaptionWindowMetrics {
    CaptionWindowMetrics::new(p.size, p.mode)
}

impl Gesture {
    fn resize(
        self,
        dx: f32,
        dy: f32,
        work: LogicalRect,
        prefs: &mut DesktopPreferences,
    ) -> LogicalRect {
        let mut target = self.start;
        match self.target {
            Zone::Left | Zone::Right => {
                let dw = if self.target == Zone::Left { -dx } else { dx };
                let maximum = work.w.clamp(1., 1800.).floor();
                target.w = (self.start.w + dw)
                    .round()
                    .clamp(maximum.min(300.), maximum);
                if self.target == Zone::Left {
                    target.x = self.start.right() - target.w;
                }
                prefs.width = (target.w as i32).max(300);
            }
            Zone::Top | Zone::Bottom => {
                let dh = if self.target == Zone::Top { -dy } else { dy };
                let geometry = metrics(prefs);
                let maximum =
                    ((f64::from(work.h) - geometry.chrome) / geometry.step).floor() as i32;
                let rows = geometry
                    .rows_for_height(f64::from(self.start.h + dh))
                    .min(maximum.max(2));
                prefs.height = geometry.height_for_rows(rows);
                target.h = prefs.height.ceil() as f32;
                if self.target == Zone::Top {
                    target.y = self.start.bottom() - target.h;
                }
            }
            _ => {}
        }
        window_geometry::clamp_overlay(target, work)
    }
}

impl ProbeApp {
    fn scroll_overlay(&mut self, delta: f64) {
        // Take over from the last drawn position, not the end of a glide.
        let shift = self.overlay_scroll.take_shift();
        self.overlay_stream.scroll(delta - f64::from(shift));
    }

    pub(super) fn restyle_overlay(&mut self, change: impl FnOnce(&mut DesktopPreferences)) {
        let rows = metrics(&self.prefs).rows_for_height(self.prefs.height);
        change(&mut self.prefs);
        self.prefs.height = metrics(&self.prefs).height_for_rows(rows);
    }

    pub(super) fn overlay_input(&mut self, ui: &mut Ui<'_>) {
        let (w, h) = ui.window_size();
        let (x, y) = ui.window_position().unwrap_or_default();
        let frame = pointer_frame(ui);
        let pointer = frame.press.or(ui.input().pointer);
        let current = pointer.map(|pt| zone(w, h, pt));
        let active = self.overlay_drag.map(|g| g.target).or(current);
        match active {
            Some(Zone::Left | Zone::Right) => ui.set_cursor(CursorIcon::ResizeHorizontal),
            Some(Zone::Top | Zone::Bottom) => ui.set_cursor(CursorIcon::ResizeVertical),
            Some(Zone::Close) => ui.set_cursor(CursorIcon::Pointer),
            _ => {}
        }
        let scroll = frame.wheel;
        if scroll != 0. {
            self.scroll_overlay(scroll);
        }
        if ui.input().pressed
            && let (Some(target), Some((px, py))) = (current, pointer)
        {
            self.overlay_drag = Some(Gesture {
                target,
                start: LogicalRect::new(x, y, w, h),
                pointer: (x + px, y + py),
            });
        }
        if frame
            .release
            .is_some_and(|pt| zone(w, h, pt) == Zone::Close)
            && self.overlay_drag.is_some_and(|g| g.target == Zone::Close)
        {
            self.overlay_drag = None;
            self.capture_window_bounds();
            ui.close_window();
            return;
        }
        let Some(mut g) = self.overlay_drag else {
            return;
        };
        if (ui.input().down || ui.input().released)
            && let Some((px, py)) = frame.motion
        {
            let (dx, dy) = (x + px - g.pointer.0, y + py - g.pointer.1);
            if dx != 0. || dy != 0. {
                match g.target {
                    Zone::Move => {
                        let pos = (g.start.x + dx, g.start.y + dy);
                        ui.set_window_position(pos.0, pos.1);
                        self.overlay_position = Some(pos);
                    }
                    Zone::Text => {
                        if dy != 0. {
                            self.scroll_overlay(-f64::from(dy));
                        }
                        g.pointer = (x + px, y + py);
                        self.overlay_drag = Some(g);
                    }
                    Zone::Close => {}
                    _ => {
                        let work = ui.window_monitor().map_or(
                            LogicalRect::new(0., 0., 1800., 2160.),
                            |m| {
                                let a = m.work_area;
                                LogicalRect::new(a.x, a.y, a.w, a.h)
                            },
                        );
                        let target = g.resize(dx, dy, work, &mut self.prefs);
                        if (x - target.x).abs() > 0.5 || (y - target.y).abs() > 0.5 {
                            ui.set_window_position(target.x, target.y);
                        }
                        self.overlay_position = Some((target.x, target.y));
                    }
                }
            }
        }
        if !ui.input().down || ui.input().released || ui.input().cancel {
            self.overlay_drag = None;
            if !matches!(g.target, Zone::Text | Zone::Close) {
                self.settle_overlay_bounds();
                self.capture_window_bounds();
                ui.request_repaint();
            }
        }
    }
}

#[derive(Default, Copy, Clone)]
struct PointerFrame {
    wheel: f64,
    press: Option<(f32, f32)>,
    release: Option<(f32, f32)>,
    motion: Option<(f32, f32)>,
}
fn portable(ui: &Ui<'_>) -> PointerFrame {
    PointerFrame {
        wheel: f64::from(ui.input().scroll),
        press: None,
        release: None,
        motion: ui.input().pointer,
    }
}
#[cfg(not(windows))]
fn pointer_frame(ui: &Ui<'_>) -> PointerFrame {
    portable(ui)
}

#[cfg(windows)]
fn pointer_frame(ui: &Ui<'_>) -> PointerFrame {
    use cpui::raw_window_handle::{HasWindowHandle, RawWindowHandle};
    use windows_sys::Win32::{
        Foundation::*,
        UI::{Shell::*, WindowsAndMessaging::*},
    };
    // One overlay per UI thread. Keep the original 72 DIP/notch delta, while
    // leaving event delivery to winit so it still requests a frame.
    // comctl32 v5 exports Set/RemoveWindowSubclass but not GetWindowSubclass.
    thread_local! {
        static ATTACHED: std::cell::Cell<HWND> = const { std::cell::Cell::new(std::ptr::null_mut()) };
        static FRAME: std::cell::Cell<PointerFrame> = std::cell::Cell::default();
    }
    fn overlay_style(style: u32) -> u32 {
        (style | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW) & !WS_EX_APPWINDOW
    }
    unsafe extern "system" fn caption(
        hwnd: HWND,
        msg: u32,
        wp: WPARAM,
        lp: LPARAM,
        id: usize,
        _data: usize,
    ) -> LRESULT {
        // SAFETY: comctl32 invokes this on the owner thread, with the current
        // window's parameters. No borrowed app pointers cross this boundary.
        unsafe {
            match msg {
                WM_MOUSEACTIVATE => return MA_NOACTIVATE as LRESULT,
                // winit reapplies its stored styles after first paint.
                WM_STYLECHANGING if wp as i32 == GWL_EXSTYLE && lp != 0 => {
                    let styles = &mut *(lp as *mut STYLESTRUCT);
                    styles.styleNew = overlay_style(styles.styleNew);
                    return 0;
                }
                WM_MOUSEWHEEL | WM_LBUTTONDOWN | WM_LBUTTONUP | WM_MOUSEMOVE => {
                    let mut frame = FRAME.get();
                    let point = (lp as i16 as f32, (lp >> 16) as i16 as f32);
                    match msg {
                        WM_MOUSEWHEEL => frame.wheel -= f64::from((wp >> 16) as i16) * 72. / 120.,
                        WM_LBUTTONUP => frame.release = Some(point),
                        WM_LBUTTONDOWN => {
                            frame.press = Some(point);
                            frame.motion = None;
                        }
                        // Capture and window placement also generate synthetic moves.
                        WM_MOUSEMOVE if wp & 1 != 0 => frame.motion = Some(point),
                        _ => {}
                    }
                    FRAME.set(frame);
                }
                WM_NCDESTROY => {
                    ATTACHED.set(std::ptr::null_mut());
                    FRAME.set(PointerFrame::default());
                    RemoveWindowSubclass(hwnd, Some(caption), id);
                }
                _ => {}
            }
            DefSubclassProc(hwnd, msg, wp, lp)
        }
    }
    let Ok(RawWindowHandle::Win32(raw)) = ui.window_handle().map(|h| h.as_raw()) else {
        return portable(ui);
    };
    let hwnd = raw.hwnd.get() as HWND;
    // SAFETY: the handle belongs to this live CPUI overlay on this thread.
    // Subclass identity is (caption, 1) and is discarded on WM_NCDESTROY.
    unsafe {
        if ATTACHED.get() != hwnd && SetWindowSubclass(hwnd, Some(caption), 1, 0) != 0 {
            ATTACHED.set(hwnd);
            let style = GetWindowLongW(hwnd, GWL_EXSTYLE) as u32;
            SetWindowLongW(hwnd, GWL_EXSTYLE, overlay_style(style) as i32);
        }
    }
    if ATTACHED.get() != hwnd {
        return portable(ui);
    }
    let mut frame = FRAME.take();
    let scale = ui.scale_factor();
    let logical = |(x, y): (f32, f32)| (x / scale, y / scale);
    frame.press = frame.press.map(logical);
    frame.release = frame.release.map(logical);
    frame.motion = frame.motion.map(logical);
    if frame.wheel == 0. {
        frame.wheel = f64::from(ui.input().scroll);
    }
    if ui.input().touch && frame.motion.is_none() {
        frame.motion = ui.input().pointer;
    }
    frame
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn hit_targets_match_native_priority_and_boundaries() {
        for (x, y, expected) in [
            (792., 8., Zone::Close),
            (766., 34., Zone::Close),
            (795., 3., Zone::Right),
            (4., 199., Zone::Left),
            (200., 7., Zone::Top),
            (20., 193., Zone::Bottom),
            (9., 39., Zone::Move),
            (9., 40., Zone::Text),
        ] {
            assert_eq!(zone(800., 200., (x, y)), expected);
        }
    }
    #[test]
    fn resize_preserves_opposite_edge_and_whole_rows() {
        let mut p = DesktopPreferences::default();
        let work = LogicalRect::new(0., 0., 1920., 1080.);
        let start = LogicalRect::new(200., 300., 800., metrics(&p).minimum_height().ceil() as f32);
        let mut g = Gesture {
            target: Zone::Top,
            start,
            pointer: (0., 0.),
        };
        let grown = g.resize(0., -90., work, &mut p);
        assert_eq!(grown.bottom(), start.bottom());
        assert_eq!(metrics(&p).rows_for_height(p.height), 3);
        g.target = Zone::Left;
        let small = g.resize(790., 0., work, &mut p);
        assert_eq!((small.right(), p.width), (start.right(), 300));
        g.target = Zone::Right;
        assert_eq!(g.resize(2400., 0., work, &mut p).w, 1800.);
    }
    #[test]
    fn font_mode_and_reset_keep_row_count() {
        let mut app = ProbeApp::new();
        app.prefs.height = metrics(&app.prefs).height_for_rows(5);
        app.restyle_overlay(|p| p.size = 42);
        assert_eq!(metrics(&app.prefs).rows_for_height(app.prefs.height), 5);
        app.restyle_overlay(|p| p.mode = super::super::CaptionMode::Translation);
        assert_eq!(metrics(&app.prefs).rows_for_height(app.prefs.height), 5);
        app.restyle_overlay(DesktopPreferences::reset_caption_style);
        assert_eq!(metrics(&app.prefs).rows_for_height(app.prefs.height), 5);
    }
}

#[cfg(test)]
mod interaction {
    use super::super::*;
    use cpui_test::{Harness, Role, Setup};
    fn row(n: i64) -> LiveCue {
        LiveCue {
            segment_id: n.to_string(),
            revision: 1,
            asr_status: CaptionAsrStatus::Confirmed,
            speaker_id: None,
            start: n * 1000,
            end: n * 1000 + 990,
            source: format!("Meeting update {n}"),
            language: "en".into(),
            translation: format!("会议进展 {n}"),
            translation_status: TranslationStatus::Translated,
        }
    }
    #[test]
    fn overlay_drag_wheel_anchor_and_hover_close() {
        let mut app = ProbeApp::new();
        app.clear_captions();
        app.render_overlay = true;
        app.prefs.width = 640;
        app.prefs.mode = CaptionMode::Both;
        app.prefs.color = CaptionColor(0xffffffff);
        app.live_captions.rows = (1..=20).map(row).collect();
        app.live_captions.version += 1;
        let (w, h) = overlay_size(&app.prefs);
        let mut ui = Harness::with(
            Setup::new().size(w, h).scale(1.25).fonts(embedded_fonts()),
            app,
        );
        ui.frame();
        assert!(ui.find(Role::Button, "关闭悬浮字幕").is_none());
        let y = ui.find(Role::Label, "会议进展 20").unwrap().rect().y;
        assert!(y > 40. && y < h);
        if let Some(dir) = std::env::var_os("LIVETRANS_UI_EVIDENCE") {
            save_png(
                &PathBuf::from(dir).join("overlay-follow.png"),
                ui.snapshot(),
                true,
            )
            .unwrap();
        }
        let bottom = ui.app.overlay_stream.offset;
        ui.move_to((210., 95.));
        assert!(ui.find(Role::Button, "关闭悬浮字幕").is_some());
        ui.drag_at((210., 95.), (210., 130.));
        assert!(!ui.app.overlay_stream.following);
        assert!((ui.app.overlay_stream.offset - bottom + 35.).abs() < 0.1);
        let before = ui.app.overlay_stream.offset;
        ui.scroll_at((100., 110.), 0., -72.);
        assert!((ui.app.overlay_stream.offset - before + 72.).abs() < 0.1);
        let anchor = ui.app.overlay_stream.anchor_id().unwrap().to_owned();
        ui.app.live_captions.rows.push(row(21));
        ui.app.live_captions.version += 1;
        ui.app.live_captions.changed_indices = vec![20];
        ui.frame();
        assert_eq!(ui.app.overlay_stream.anchor_id(), Some(anchor.as_str()));
        if let Some(dir) = std::env::var_os("LIVETRANS_UI_EVIDENCE") {
            save_png(
                &PathBuf::from(dir).join("overlay-review.png"),
                ui.snapshot(),
                true,
            )
            .unwrap();
        }
        ui.scroll_at((100., 110.), 0., 1200.);
        assert!(ui.app.overlay_stream.following);
        assert!(ui.find(Role::Label, "会议进展 21").is_some());
        ui.move_to((-1., -1.));
        assert!(ui.find(Role::Button, "关闭悬浮字幕").is_none());
    }
}
