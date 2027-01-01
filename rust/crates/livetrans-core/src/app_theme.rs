//! Flutter `AppTheme` tokens from `lib/theme/app_theme.dart`.
//!
//! Flutter's `ThemeData`/widget themes are framework objects and do not have a
//! portable representation here. These are the concrete values the original
//! theme supplies: radii, font family and fallback order, the explicit
//! light/dark `ColorScheme` overrides and the state-feedback alphas.
//!
//! Colours are `0xAARRGGBB` `u32` values, the representation used elsewhere in
//! the core (`CaptionColor`). Seed-derived Material 3 tones that the Dart code
//! leaves to `ColorScheme.fromSeed` (`inverseSurface`, `onInverseSurface`, the
//! unused tonal roles) depend on Flutter's HCT algorithm and are not
//! reproduced here.

/// Radius of icon buttons, text buttons, outlined buttons and tooltips.
pub const CONTROL_RADIUS: f64 = 6.0;
/// Radius of the settings/main panels.
pub const PANEL_RADIUS: f64 = 8.0;
/// Radius of Material dialogs (`DialogThemeData.shape`).
pub const DIALOG_RADIUS: f64 = 12.0;
/// Primary font family. The CPUI host already embeds the same HarmonyOS Sans
/// SC fonts.
pub const FAMILY: &str = "HarmonyOS Sans SC";
/// Fallback families, in the original `fontFamilyFallback` order.
pub const FALLBACK: [&str; 4] = [
    "Yu Gothic UI",
    "Meiryo",
    "Microsoft YaHei UI",
    "Segoe UI Symbol",
];
/// Seed/accent colour (`ColorScheme.primary` and `.secondary` in both modes).
pub const ACCENT: u32 = 0xff009b77;

/// Overlay alpha used for pressed widgets.
pub const PRESSED_FEEDBACK_ALPHA: f32 = 0.16;
/// Overlay alpha used for focused widgets.
pub const FOCUSED_FEEDBACK_ALPHA: f32 = 0.12;
/// Overlay alpha used for hovered widgets.
pub const HOVERED_FEEDBACK_ALPHA: f32 = 0.08;
/// Text selection highlight alpha applied to the accent colour.
pub const SELECTION_ALPHA: f32 = 0.23;

/// Tooltip wait before showing, in milliseconds.
pub const TOOLTIP_WAIT_MS: u64 = 350;
/// Tooltip horizontal padding.
pub const TOOLTIP_PADDING_HORIZONTAL: f64 = 12.0;
/// Tooltip vertical padding.
pub const TOOLTIP_PADDING_VERTICAL: f64 = 8.0;
/// Tooltip text size.
pub const TOOLTIP_FONT_SIZE: f64 = 12.0;

/// The explicit light/dark `ColorScheme.copyWith` values of the original
/// theme. Field names mirror the Dart roles in snake_case.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AppColorScheme {
    pub primary: u32,
    pub on_primary: u32,
    pub primary_container: u32,
    pub on_primary_container: u32,
    pub secondary: u32,
    pub secondary_container: u32,
    pub on_secondary_container: u32,
    pub surface: u32,
    pub surface_container_lowest: u32,
    pub surface_container_low: u32,
    pub surface_container: u32,
    pub surface_container_high: u32,
    pub surface_container_highest: u32,
    pub on_surface: u32,
    pub on_surface_variant: u32,
    pub outline: u32,
    pub outline_variant: u32,
    pub surface_tint: u32,
}

impl AppColorScheme {
    /// Dark scheme (`Brightness.dark`).
    pub const fn dark() -> Self {
        Self {
            primary: ACCENT,
            on_primary: 0xffffffff,
            primary_container: 0xff103f36,
            on_primary_container: 0xff91efcf,
            secondary: ACCENT,
            secondary_container: 0xff16463b,
            on_secondary_container: 0xfff2f2f6,
            surface: 0xff16171d,
            surface_container_lowest: 0xff121318,
            surface_container_low: 0xff212229,
            surface_container: 0xff1b1c23,
            surface_container_high: 0xff292a34,
            surface_container_highest: 0xff353e3d,
            on_surface: 0xfff2f2f6,
            on_surface_variant: 0xffb0b1bf,
            outline: 0xff9294a5,
            outline_variant: 0xff30313b,
            surface_tint: 0x00000000,
        }
    }

    /// Light scheme (`Brightness.light`).
    pub const fn light() -> Self {
        Self {
            primary: ACCENT,
            on_primary: 0xffffffff,
            primary_container: 0xffdaf5ed,
            on_primary_container: 0xff00664f,
            secondary: ACCENT,
            secondary_container: 0xffdbf4ec,
            on_secondary_container: 0xff1d1e28,
            surface: 0xfff9f9fc,
            surface_container_lowest: 0xfff3f4f8,
            surface_container_low: 0xffffffff,
            surface_container: 0xffffffff,
            surface_container_high: 0xffe5e6ef,
            surface_container_highest: 0xffe3ebe9,
            on_surface: 0xff1d1e28,
            on_surface_variant: 0xff616374,
            outline: 0xff686a79,
            outline_variant: 0xffdfe0ea,
            surface_tint: 0x00000000,
        }
    }

    /// Pick the scheme for `dark` (`Brightness.dark` when true).
    pub const fn for_dark(dark: bool) -> Self {
        if dark { Self::dark() } else { Self::light() }
    }

    /// Main window/scaffold background: `ColorScheme.surfaceContainerLowest`.
    pub const fn scaffold_background(&self) -> u32 {
        self.surface_container_lowest
    }

    /// Primary text colour: `ColorScheme.onSurface` (the Dart `ink`).
    pub const fn ink(&self) -> u32 {
        self.on_surface
    }
}

/// Compact copy of the values `AppTheme.make(brightness)` overrides. The
/// Flutter widget-specific `ThemeData` objects are represented by the plain
/// constants above instead.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AppTheme {
    /// True for `Brightness.dark`.
    pub dark: bool,
    /// Explicit colour scheme roles for this brightness.
    pub colors: AppColorScheme,
}

impl AppTheme {
    /// Equivalent of `AppTheme.make(Brightness.dark)` /
    /// `AppTheme.make(Brightness.light)` for the portable values.
    pub const fn new(dark: bool) -> Self {
        Self {
            dark,
            colors: AppColorScheme::for_dark(dark),
        }
    }

    /// True if the original would be built from `Brightness.dark`.
    pub const fn is_dark(&self) -> bool {
        self.dark
    }

    /// Icon button / text button / outlined button corner radius.
    pub const fn control_radius(&self) -> f64 {
        CONTROL_RADIUS
    }

    /// Panel corner radius.
    pub const fn panel_radius(&self) -> f64 {
        PANEL_RADIUS
    }

    /// Dialog corner radius.
    pub const fn dialog_radius(&self) -> f64 {
        DIALOG_RADIUS
    }
}

/// `WidgetStateProperty<Color?>` feedback alpha used on the icon button and
/// text/filled button overlays. Disabled returns `None`; pressed wins over
/// focused, which wins over hovered; idle is also `None` (the seed overlay
/// stays in charge there).
pub fn feedback_alpha(disabled: bool, pressed: bool, focused: bool, hovered: bool) -> Option<f32> {
    if disabled {
        return None;
    }
    if pressed {
        return Some(PRESSED_FEEDBACK_ALPHA);
    }
    if focused {
        return Some(FOCUSED_FEEDBACK_ALPHA);
    }
    if hovered {
        return Some(HOVERED_FEEDBACK_ALPHA);
    }
    None
}
