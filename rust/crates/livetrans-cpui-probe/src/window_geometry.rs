//! Saved window placement for the real CPUI windows.
//!
//! The original Flutter host stores `bounds` as eight Win32 `GetWindowRect`
//! integers: `[main x, y, w, h, overlay x, y, w, h]` in physical pixels.
//! CPUI exposes positions and sizes in logical pixels (and sizes are content
//! sizes, not outer window rectangles), so this module keeps the persisted
//! format and converts with the active monitor scale factor. The clamping and
//! validity rules follow `windows/runner/desktop_host.cpp::Restore`:
//! use the saved rectangle only when `w >= 240 && h > 0`, cap both dimensions at
//! the monitor work area, and keep the top-left corner inside that work area.
//! Without a usable rectangle the window keeps its current geometry; an
//! unplaced overlay goes to the bottom centre of the work area with the
//! original 48 DIP margin.

/// A window rectangle in CPUI's logical screen coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LogicalRect {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

impl LogicalRect {
    pub const fn new(x: f32, y: f32, w: f32, h: f32) -> Self {
        Self { x, y, w, h }
    }

    pub fn right(self) -> f32 {
        self.x + self.w
    }

    pub fn bottom(self) -> f32 {
        self.y + self.h
    }
}

/// One persisted window rectangle, in physical pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SavedRect {
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
}

/// Minimum width accepted by `desktop_host.cpp::Restore` for a saved rectangle.
pub const MIN_VALID_WIDTH: i32 = 240;

/// Gap between the floating captions and the bottom of the work area (DIP).
pub const DEFAULT_OVERLAY_BOTTOM_GAP: f32 = 48.0;

fn usable_scale(scale: f32) -> f32 {
    if scale.is_finite() && scale > 0.0 {
        scale
    } else {
        1.0
    }
}

/// Splits the eight persisted integers into main and overlay rectangles.
/// Anything else is ignored, as in the Dart store and the native Restore.
pub fn parse_bounds(raw: &[i32]) -> Option<[SavedRect; 2]> {
    if raw.len() != 8 {
        return None;
    }
    Some([
        SavedRect {
            x: raw[0],
            y: raw[1],
            w: raw[2],
            h: raw[3],
        },
        SavedRect {
            x: raw[4],
            y: raw[5],
            w: raw[6],
            h: raw[7],
        },
    ])
}

/// Flattens the two rectangles into the persisted eight-integer shape.
pub fn encode_bounds(main: SavedRect, overlay: SavedRect) -> Vec<i32> {
    vec![
        main.x, main.y, main.w, main.h, overlay.x, overlay.y, overlay.w, overlay.h,
    ]
}

fn is_usable_saved(rect: SavedRect) -> bool {
    rect.w >= MIN_VALID_WIDTH && rect.h > 0
}

fn clamp_axis(value: f32, start: f32, size: f32, container: f32) -> f32 {
    let highest = (start + container - size).max(start);
    if value < start {
        start
    } else if value > highest {
        highest
    } else {
        value
    }
}

fn clamp_into(rect: LogicalRect, work: LogicalRect) -> LogicalRect {
    let w = rect.w.min(work.w).max(0.0);
    let h = rect.h.min(work.h).max(0.0);
    LogicalRect {
        x: clamp_axis(rect.x, work.x, w, work.w),
        y: clamp_axis(rect.y, work.y, h, work.h),
        w,
        h,
    }
}

/// The rectangle a saved main-window placement yields on the current monitor.
/// `current` is the live logical rectangle; it is kept when the saved values
/// are absent or too small. The returned rectangle is always clamped to
/// `work`, the logical work area of the monitor CPUI will place the window on.
pub fn restore_main(
    saved: SavedRect,
    scale: f32,
    work: LogicalRect,
    current: LogicalRect,
) -> LogicalRect {
    let scale = usable_scale(scale);
    let proposed = if is_usable_saved(saved) {
        LogicalRect {
            x: saved.x as f32 / scale,
            y: saved.y as f32 / scale,
            w: saved.w as f32 / scale,
            h: saved.h as f32 / scale,
        }
    } else {
        current
    };
    clamp_into(proposed, work)
}

/// Top-left corner for the floating caption window. A usable saved rectangle
/// wins (its size is still derived from `size`, the caption preferences);
/// otherwise the original bottom-centred default is returned. Both results are
/// kept inside `work`.
pub fn overlay_position(
    saved: SavedRect,
    scale: f32,
    work: LogicalRect,
    size: (f32, f32),
) -> (f32, f32) {
    let scale = usable_scale(scale);
    let w = size.0.min(work.w).max(0.0);
    let h = size.1.min(work.h).max(0.0);
    if is_usable_saved(saved) {
        (
            clamp_axis(saved.x as f32 / scale, work.x, w, work.w),
            clamp_axis(saved.y as f32 / scale, work.y, h, work.h),
        )
    } else {
        (
            work.x + ((work.w - w) / 2.0).max(0.0),
            work.y + (work.h - h - DEFAULT_OVERLAY_BOTTOM_GAP).max(0.0),
        )
    }
}

/// Converts the logical rectangle CPUI reports back into the physical pixel
/// integers the native host used to save. Values are rounded to the nearest
/// physical pixel, matching the `GetWindowRect`-based format closely enough for
/// a lossless round trip at the same scale.
pub fn to_saved(rect: LogicalRect, scale: f32) -> SavedRect {
    let scale = usable_scale(scale);
    SavedRect {
        x: (rect.x * scale).round() as i32,
        y: (rect.y * scale).round() as i32,
        w: (rect.w * scale).round() as i32,
        h: (rect.h * scale).round() as i32,
    }
}

fn intersection_area(a: LogicalRect, b: LogicalRect) -> f32 {
    let w = (a.right().min(b.right()) - a.x.max(b.x)).max(0.0);
    let h = (a.bottom().min(b.bottom()) - a.y.max(b.y)).max(0.0);
    w * h
}

fn center(rect: LogicalRect) -> (f32, f32) {
    (rect.x + rect.w / 2.0, rect.y + rect.h / 2.0)
}

fn center_distance_squared(a: LogicalRect, b: LogicalRect) -> f32 {
    let (ax, ay) = center(a);
    let (bx, by) = center(b);
    (ax - bx) * (ax - bx) + (ay - by) * (ay - by)
}

/// The work area used by the original `OverlayLayout`'s
/// `MonitorFromRect(&rect, MONITOR_DEFAULTTONEAREST)`: the monitor with the
/// largest intersection with `rect`, or (when no monitor overlaps it) the
/// monitor whose centre is nearest.
pub fn work_area_for(rect: LogicalRect, works: &[LogicalRect]) -> Option<LogicalRect> {
    let mut best: Option<(LogicalRect, f32)> = None;
    for work in works {
        let area = intersection_area(rect, *work);
        if best.is_none_or(|(_, best_area)| area > best_area) {
            best = Some((*work, area));
        }
    }
    match best {
        Some((work, area)) if area > 0.0 => Some(work),
        Some(_) => works.iter().copied().min_by(|a, b| {
            center_distance_squared(rect, *a).total_cmp(&center_distance_squared(rect, *b))
        }),
        None => None,
    }
}

/// The position clamp that `desktop_host.cpp`'s overlay `WM_EXITSIZEMOVE`
/// handler performs before saving: cap the size to the work area and keep the
/// rectangle fully inside it. In CPUI the overlay size is derived from caption
/// preferences every frame, so for a normally sized overlay only `x`/`y`
/// change here; this is the drag-end "snap back on screen" rule.
pub fn clamp_overlay(rect: LogicalRect, work: LogicalRect) -> LogicalRect {
    let w = rect.w.min(work.w).max(0.0);
    let h = rect.h.min(work.h).max(0.0);
    LogicalRect {
        x: clamp_axis(rect.x, work.x, w, work.w),
        y: clamp_axis(rect.y, work.y, h, work.h),
        w,
        h,
    }
}

/// `desktop_host.cpp::OverlayLayout` clamps the requested overlay width to the
/// monitor work area (`available_w`) and the fitted height to `available_h`.
/// The requested CPUI size is already derived from the caption preferences;
/// this caps that logical size for small or scaled monitors.
pub fn fit_overlay_size(size: (f32, f32), work: LogicalRect) -> (f32, f32) {
    (
        size.0.min(work.w.max(0.0)).max(0.0),
        size.1.min(work.h.max(0.0)).max(0.0),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn work() -> LogicalRect {
        LogicalRect::new(0.0, 0.0, 1920.0, 1040.0)
    }

    #[test]
    fn parse_and_encode_keep_main_then_overlay_in_eight_integers() {
        assert!(parse_bounds(&[]).is_none());
        assert!(parse_bounds(&[0; 7]).is_none());
        assert!(parse_bounds(&[0; 9]).is_none());
        let raw = [10, 20, 1180, 760, -300, 500, 860, 152];
        let [main, overlay] = parse_bounds(&raw).unwrap();
        assert_eq!(
            main,
            SavedRect {
                x: 10,
                y: 20,
                w: 1180,
                h: 760
            }
        );
        assert_eq!(
            overlay,
            SavedRect {
                x: -300,
                y: 500,
                w: 860,
                h: 152
            }
        );
        assert_eq!(encode_bounds(main, overlay), raw.to_vec());
    }

    #[test]
    fn restore_main_divides_by_the_monitor_scale_and_round_trips() {
        let saved = SavedRect {
            x: 150,
            y: 80,
            w: 1475,
            h: 950,
        };
        let rect = restore_main(
            saved,
            1.25,
            work(),
            LogicalRect::new(0.0, 0.0, 1180.0, 760.0),
        );
        assert_eq!(rect, LogicalRect::new(120.0, 64.0, 1180.0, 760.0));
        assert_eq!(to_saved(rect, 1.25), saved);
    }

    #[test]
    fn restore_main_clamps_wide_and_offscreen_rectangles_to_the_work_area() {
        let wide = restore_main(
            SavedRect {
                x: -900,
                y: 4000,
                w: 4000,
                h: 1400,
            },
            1.0,
            work(),
            LogicalRect::new(100.0, 100.0, 1180.0, 760.0),
        );
        assert_eq!(wide, LogicalRect::new(0.0, 0.0, 1920.0, 1040.0));
        let partial = restore_main(
            SavedRect {
                x: 1500,
                y: 900,
                w: 800,
                h: 500,
            },
            1.0,
            work(),
            LogicalRect::new(100.0, 100.0, 1180.0, 760.0),
        );
        assert_eq!(partial, LogicalRect::new(1120.0, 540.0, 800.0, 500.0));
    }

    #[test]
    fn restore_main_keeps_the_current_rectangle_when_saved_values_are_too_small() {
        let current = LogicalRect::new(100.0, 80.0, 1180.0, 760.0);
        for saved in [
            SavedRect {
                x: 0,
                y: 0,
                w: 239,
                h: 700,
            },
            SavedRect {
                x: 0,
                y: 0,
                w: 1180,
                h: 0,
            },
            SavedRect {
                x: 0,
                y: 0,
                w: 0,
                h: 0,
            },
        ] {
            assert_eq!(restore_main(saved, 1.0, work(), current), current);
        }
    }

    #[test]
    fn overlay_uses_a_saved_position_or_centres_above_the_bottom_margin() {
        let size = (860.0, 152.0);
        assert_eq!(
            overlay_position(
                SavedRect {
                    x: 0,
                    y: 0,
                    w: 0,
                    h: 0
                },
                1.0,
                work(),
                size
            ),
            (530.0, 840.0)
        );
        assert_eq!(
            overlay_position(
                SavedRect {
                    x: 3000,
                    y: -500,
                    w: 860,
                    h: 152
                },
                1.25,
                work(),
                size
            ),
            (1060.0, 0.0)
        );
        assert_eq!(
            overlay_position(
                SavedRect {
                    x: 100,
                    y: 200,
                    w: 860,
                    h: 152
                },
                1.25,
                work(),
                size
            ),
            (80.0, 160.0)
        );
    }

    #[test]
    fn overlay_size_is_capped_to_the_work_area_before_clamping() {
        let small = LogicalRect::new(10.0, 20.0, 400.0, 200.0);
        assert_eq!(
            overlay_position(
                SavedRect {
                    x: 900,
                    y: 900,
                    w: 860,
                    h: 152
                },
                1.0,
                small,
                (860.0, 300.0)
            ),
            (10.0, 20.0)
        );
    }

    #[test]
    fn clamp_overlay_moves_a_dragged_window_back_inside_the_work_area() {
        let work = LogicalRect::new(0.0, 0.0, 1920.0, 1040.0);
        assert_eq!(
            clamp_overlay(LogicalRect::new(-100.0, 995.0, 860.0, 152.0), work),
            LogicalRect::new(0.0, 888.0, 860.0, 152.0)
        );
        assert_eq!(
            clamp_overlay(LogicalRect::new(1800.0, -50.0, 860.0, 152.0), work),
            LogicalRect::new(1060.0, 0.0, 860.0, 152.0)
        );
        let inside = LogicalRect::new(300.0, 200.0, 860.0, 152.0);
        assert_eq!(clamp_overlay(inside, work), inside);
        assert_eq!(
            clamp_overlay(LogicalRect::new(0.0, 0.0, 3000.0, 2000.0), work),
            work
        );
    }

    #[test]
    fn work_area_for_prefers_the_monitor_with_the_largest_overlap_then_the_nearest() {
        let primary = LogicalRect::new(0.0, 0.0, 1920.0, 1040.0);
        let secondary = LogicalRect::new(1920.0, 0.0, 2560.0, 1400.0);
        let works = [primary, secondary];
        assert_eq!(
            work_area_for(LogicalRect::new(2000.0, 300.0, 860.0, 152.0), &works),
            Some(secondary)
        );
        assert_eq!(
            work_area_for(LogicalRect::new(1700.0, 300.0, 860.0, 152.0), &works),
            Some(secondary)
        );
        assert_eq!(
            work_area_for(LogicalRect::new(-500.0, -500.0, 100.0, 100.0), &works),
            Some(primary)
        );
        assert_eq!(work_area_for(primary, &[]), None);
    }

    #[test]
    fn overlay_size_fit_never_exceeds_the_monitor_work_area() {
        let small = LogicalRect::new(10.0, 20.0, 400.0, 200.0);
        assert_eq!(fit_overlay_size((860.0, 152.0), small), (400.0, 152.0));
        assert_eq!(fit_overlay_size((860.0, 300.0), small), (400.0, 200.0));
        assert_eq!(fit_overlay_size((860.0, 152.0), work()), (860.0, 152.0));
    }
}
