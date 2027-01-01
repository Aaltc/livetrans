# LiveTrans local CPUI 0.4.3 patch

This directory is the unmodified `cpui` crate from crates.io 0.4.3 except for
`src/ui/menu.rs` and `src/ui/select.rs`. It is wired through
`[patch.crates-io]` in the workspace `Cargo.toml` so the menu difference is
tracked in the workspace rather than edited in the Cargo registry cache.

The original Flutter `DropdownButton` marks its selected item through semantics
but paints no trailing check glyph. CPUI's `Select` always draws an accent check
on the current `ListBoxOption`. The patch adds `MenuRow::select_option` and
sets it only for `Select` rows. The visual check is skipped while the row keeps
`Role::ListBoxOption` and its `selected` accessibility state, and still selects
by pointer and keyboard as before. Regular `.checked(true)` menu checkboxes and
toggle items are unaffected.

The same `select_option` rows use Flutter Material's 48px touch height and 16px
horizontal inset. The dropdown panel uses the width that Flutter's
`_DropdownButtonState` derives for a `Choice` field (152px outer width → 126px
button + 16px start + 24px end margin → 166px), 8px vertical list padding and
an 8px radius. This is measured from the Flutter 3.x source and the CPUI probe
geometry test, not from a running Flutter screenshot.

Regression coverage:

`crates/livetrans-cpui-probe/tests/cpui_interaction.rs::select_popup_keeps_selection_semantics_without_the_cpui_check_glyph`

To refresh from a newer registry release, replace the directory and re-apply
these two small changes.
