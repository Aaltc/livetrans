//! Contract tests for `lib/theme/app_theme.dart` values (not run yet).

use livetrans_core::{
    ACCENT, AppColorScheme, AppTheme, CONTROL_RADIUS, DIALOG_RADIUS, FALLBACK, FAMILY,
    FOCUSED_FEEDBACK_ALPHA, HOVERED_FEEDBACK_ALPHA, PANEL_RADIUS, PRESSED_FEEDBACK_ALPHA,
    SELECTION_ALPHA, TOOLTIP_FONT_SIZE, TOOLTIP_PADDING_HORIZONTAL, TOOLTIP_PADDING_VERTICAL,
    TOOLTIP_WAIT_MS, feedback_alpha,
};

#[test]
fn theme_constants_match_the_dart_theme() {
    assert_eq!(CONTROL_RADIUS, 6.0);
    assert_eq!(PANEL_RADIUS, 8.0);
    assert_eq!(DIALOG_RADIUS, 12.0);
    assert_eq!(FAMILY, "HarmonyOS Sans SC");
    assert_eq!(
        FALLBACK,
        [
            "Yu Gothic UI",
            "Meiryo",
            "Microsoft YaHei UI",
            "Segoe UI Symbol"
        ]
    );
    assert_eq!(ACCENT, 0xff009b77);
    assert_eq!(PRESSED_FEEDBACK_ALPHA, 0.16);
    assert_eq!(FOCUSED_FEEDBACK_ALPHA, 0.12);
    assert_eq!(HOVERED_FEEDBACK_ALPHA, 0.08);
    assert_eq!(SELECTION_ALPHA, 0.23);
    assert_eq!(TOOLTIP_WAIT_MS, 350);
    assert_eq!(TOOLTIP_PADDING_HORIZONTAL, 12.0);
    assert_eq!(TOOLTIP_PADDING_VERTICAL, 8.0);
    assert_eq!(TOOLTIP_FONT_SIZE, 12.0);
}

#[test]
fn dark_scheme_matches_the_dart_copy_with_values() {
    let dark = AppColorScheme::dark();
    assert_eq!(dark.primary, ACCENT);
    assert_eq!(dark.on_primary, 0xffffffff);
    assert_eq!(dark.primary_container, 0xff103f36);
    assert_eq!(dark.on_primary_container, 0xff91efcf);
    assert_eq!(dark.secondary, ACCENT);
    assert_eq!(dark.secondary_container, 0xff16463b);
    assert_eq!(dark.on_secondary_container, 0xfff2f2f6);
    assert_eq!(dark.surface, 0xff16171d);
    assert_eq!(dark.surface_container_lowest, 0xff121318);
    assert_eq!(dark.surface_container_low, 0xff212229);
    assert_eq!(dark.surface_container, 0xff1b1c23);
    assert_eq!(dark.surface_container_high, 0xff292a34);
    assert_eq!(dark.surface_container_highest, 0xff353e3d);
    assert_eq!(dark.on_surface, 0xfff2f2f6);
    assert_eq!(dark.on_surface_variant, 0xffb0b1bf);
    assert_eq!(dark.outline, 0xff9294a5);
    assert_eq!(dark.outline_variant, 0xff30313b);
    assert_eq!(dark.surface_tint, 0x00000000);
    assert_eq!(dark.scaffold_background(), 0xff121318);
    assert_eq!(dark.ink(), 0xfff2f2f6);
}

#[test]
fn light_scheme_matches_the_dart_copy_with_values() {
    let light = AppColorScheme::light();
    assert_eq!(light.primary, ACCENT);
    assert_eq!(light.on_primary, 0xffffffff);
    assert_eq!(light.primary_container, 0xffdaf5ed);
    assert_eq!(light.on_primary_container, 0xff00664f);
    assert_eq!(light.secondary, ACCENT);
    assert_eq!(light.secondary_container, 0xffdbf4ec);
    assert_eq!(light.on_secondary_container, 0xff1d1e28);
    assert_eq!(light.surface, 0xfff9f9fc);
    assert_eq!(light.surface_container_lowest, 0xfff3f4f8);
    assert_eq!(light.surface_container_low, 0xffffffff);
    assert_eq!(light.surface_container, 0xffffffff);
    assert_eq!(light.surface_container_high, 0xffe5e6ef);
    assert_eq!(light.surface_container_highest, 0xffe3ebe9);
    assert_eq!(light.on_surface, 0xff1d1e28);
    assert_eq!(light.on_surface_variant, 0xff616374);
    assert_eq!(light.outline, 0xff686a79);
    assert_eq!(light.outline_variant, 0xffdfe0ea);
    assert_eq!(light.surface_tint, 0x00000000);
    assert_eq!(light.scaffold_background(), 0xfff3f4f8);
    assert_eq!(light.ink(), 0xff1d1e28);
    assert_ne!(AppColorScheme::dark(), light);
}

#[test]
fn theme_picks_scheme_by_brightness() {
    let dark = AppTheme::new(true);
    let light = AppTheme::new(false);
    assert!(dark.is_dark());
    assert!(!light.is_dark());
    assert_eq!(dark.colors, AppColorScheme::dark());
    assert_eq!(light.colors, AppColorScheme::light());
    assert_eq!(AppColorScheme::for_dark(true), AppColorScheme::dark());
    assert_eq!(AppColorScheme::for_dark(false), AppColorScheme::light());
    assert_eq!(dark.control_radius(), CONTROL_RADIUS);
    assert_eq!(dark.panel_radius(), PANEL_RADIUS);
    assert_eq!(light.dialog_radius(), DIALOG_RADIUS);
}

#[test]
fn feedback_alpha_follows_dart_state_precedence() {
    // WidgetState.disabled resolves to null / None first.
    assert_eq!(feedback_alpha(true, true, true, true), None);
    // Pressed .16, then focused .12, then hovered .08, otherwise null.
    assert_eq!(
        feedback_alpha(false, true, true, true),
        Some(PRESSED_FEEDBACK_ALPHA)
    );
    assert_eq!(
        feedback_alpha(false, false, true, true),
        Some(FOCUSED_FEEDBACK_ALPHA)
    );
    assert_eq!(
        feedback_alpha(false, false, false, true),
        Some(HOVERED_FEEDBACK_ALPHA)
    );
    assert_eq!(feedback_alpha(false, false, false, false), None);
}
