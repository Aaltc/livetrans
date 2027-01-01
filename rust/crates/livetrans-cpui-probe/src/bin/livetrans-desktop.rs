//! Persistent CPUI desktop shell for the staged LiveTrans Rust rewrite.
//!
//! The shell already uses the real versioned settings stores. Audio, recognition, translation
//! and history services are being connected incrementally; this entry point does not present
//! demo captions as if they were a live session.

#![cfg_attr(windows, windows_subsystem = "windows")]

use livetrans_cpui_probe::{APP_VERSION, RecognitionModel, verify_offline};
use std::path::PathBuf;

use livetrans_cpui_probe::{ProbeApp, default_desktop_config_path, desktop_shell_options};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let config = match args.next().as_deref() {
        None => default_desktop_config_path(),
        Some("--version" | "-V") => {
            println!("LiveTrans {APP_VERSION}");
            return Ok(());
        }
        Some("--verify-offline") => {
            let model = match args.next().as_deref() {
                Some("base") => RecognitionModel::Base,
                Some("large") => RecognitionModel::Large,
                _ => return Err("Expected base or large".into()),
            };
            let wav = PathBuf::from(args.next().ok_or("Expected 16 kHz mono WAV")?);
            println!("{}", verify_offline(model, &wav)?);
            return Ok(());
        }
        Some("--config") => args
            .next()
            .map(PathBuf::from)
            .ok_or("--config requires a settings.json path")?,
        Some("--help") | Some("-h") => {
            println!(
                "LiveTrans {APP_VERSION}\n\n  livetrans-desktop [--config <settings.json>]\n\nUses the real LiveTrans DesktopPreferences/SettingsStore. Set LIVETRANS_CONFIG_PATH to select a profile by environment."
            );
            return Ok(());
        }
        Some(other) => return Err(format!("unknown argument: {other}").into()),
    };
    let app = ProbeApp::open_desktop_config(config);
    let options = desktop_shell_options(app.appearance(), 14.0).map_err(std::io::Error::other)?;
    cpui::run(options, app)?;
    Ok(())
}
