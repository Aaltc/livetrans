#![cfg(windows)]

use std::collections::{BTreeMap, HashSet};

use livetrans_core::AppPaths;

const ROOT: &str = r"C:\lw_audio_paths_unit";
const REPO: &str = r"C:\lw_audio_paths_unit\repo";
const EXE: &str = r"C:\lw_audio_paths_unit\repo\build\windows\x64\runner\Release\localwhisper.exe";
const APPDATA: &str = r"C:\lw_audio_paths_unit\appdata\LocalWhisper";
const AUDIO_NAME: &str = "localwhisper_audio.dll";
const EXE_DIR_DLL: &str =
    r"C:\lw_audio_paths_unit\repo\build\windows\x64\runner\Release\localwhisper_audio.dll";
const NATIVE_BIN_RELEASE_DLL: &str =
    r"C:\lw_audio_paths_unit\repo\native\build\bin\Release\localwhisper_audio.dll";
const NATIVE_BUILD_RELEASE_DLL: &str =
    r"C:\lw_audio_paths_unit\repo\native\build\Release\localwhisper_audio.dll";

fn make_paths(
    cwd: Option<&str>,
    executable: Option<&str>,
    files: &[&str],
    environment: &[(&str, &str)],
    audio_dll_file_name: Option<&str>,
) -> AppPaths {
    let files: HashSet<String> = files.iter().map(|path| (*path).to_owned()).collect();
    let environment: BTreeMap<String, String> = environment
        .iter()
        .map(|(key, value)| ((*key).to_owned(), (*value).to_owned()))
        .collect();
    AppPaths::new(
        cwd.unwrap_or(REPO).to_owned(),
        executable.unwrap_or(EXE).to_owned(),
        APPDATA.to_owned(),
    )
    .with_environment(environment)
    .with_file_exists(move |path| files.contains(path))
    .with_directory_exists(|_| false)
    .with_custom_audio_dll_file_name(audio_dll_file_name.unwrap_or(AUDIO_NAME))
}

#[test]
fn default_audio_dll_name_is_platform_specific_and_overridable() {
    let paths = make_paths(None, None, &[], &[], None);
    assert_eq!(paths.default_audio_dll_file_name(), AUDIO_NAME);
    let custom = make_paths(None, None, &[], &[], Some("custom_audio.dll"));
    assert_eq!(custom.default_audio_dll_file_name(), "custom_audio.dll");
}

#[test]
fn environment_override_wins_over_exe_directory_and_build_fallbacks() {
    let custom = r"C:\lw_audio_paths_unit\custom\my-audio.dll";
    let paths = make_paths(
        None,
        None,
        &[custom, EXE_DIR_DLL, NATIVE_BIN_RELEASE_DLL],
        &[("LOCALWHISPER_AUDIO_DLL", custom)],
        None,
    );
    let resolution = paths.resolve_audio_dll_path(&[]);
    assert!(resolution.found());
    assert_eq!(resolution.path.as_deref(), Some(custom));
    assert!(resolution.used_environment_override);
    assert_eq!(resolution.attempted, vec![custom.to_owned()]);
}

#[test]
fn missing_environment_override_reports_the_path_and_does_not_fall_back() {
    let missing = r"C:\lw_audio_paths_unit\custom\missing-audio.dll";
    let environment = format!("  {missing}  ");
    let paths = make_paths(
        None,
        None,
        &[EXE_DIR_DLL],
        &[("LOCALWHISPER_AUDIO_DLL", environment.as_str())],
        None,
    );
    let resolution = paths.resolve_audio_dll_path(&[]);
    assert!(!resolution.found());
    assert_eq!(resolution.path, None);
    assert!(resolution.used_environment_override);
    let error = resolution.error.as_deref().unwrap_or_default();
    assert!(error.contains("LOCALWHISPER_AUDIO_DLL"));
    assert!(error.contains(missing));
    assert_eq!(resolution.attempted, vec![missing.to_owned()]);
}

#[test]
fn relative_environment_override_resolves_against_the_current_directory() {
    let relative = r"native\build\bin\Release\localwhisper_audio.dll";
    let paths = make_paths(
        None,
        None,
        &[NATIVE_BIN_RELEASE_DLL],
        &[("LOCALWHISPER_AUDIO_DLL", relative)],
        None,
    );
    let resolution = paths.resolve_audio_dll_path(&[]);
    assert!(resolution.found());
    assert_eq!(resolution.path.as_deref(), Some(NATIVE_BIN_RELEASE_DLL));
}

#[test]
fn executable_directory_dll_beats_the_build_fallback() {
    let paths = make_paths(
        None,
        None,
        &[EXE_DIR_DLL, NATIVE_BIN_RELEASE_DLL],
        &[],
        None,
    );
    let resolution = paths.resolve_audio_dll_path(&[]);
    assert!(resolution.found());
    assert_eq!(resolution.path.as_deref(), Some(EXE_DIR_DLL));
    assert!(!resolution.used_environment_override);
}

#[test]
fn native_build_fallbacks_are_tried_in_order() {
    let bin_paths = make_paths(None, None, &[NATIVE_BIN_RELEASE_DLL], &[], None);
    assert_eq!(
        bin_paths.resolve_audio_dll_path(&[]).path.as_deref(),
        Some(NATIVE_BIN_RELEASE_DLL)
    );
    let build_paths = make_paths(None, None, &[NATIVE_BUILD_RELEASE_DLL], &[], None);
    assert_eq!(
        build_paths.resolve_audio_dll_path(&[]).path.as_deref(),
        Some(NATIVE_BUILD_RELEASE_DLL)
    );
}

#[test]
fn flutter_runner_fallback_searches_the_cwd_ancestors_for_an_unrelated_executable() {
    let paths = make_paths(
        None,
        Some(r"C:\lw_audio_paths_unit\elsewhere\app.exe"),
        &[EXE_DIR_DLL],
        &[],
        None,
    );
    let resolution = paths.resolve_audio_dll_path(&[]);
    assert!(resolution.found());
    assert_eq!(resolution.path.as_deref(), Some(EXE_DIR_DLL));
}

#[test]
fn missing_dll_lists_attempts_and_explains_the_build_hint() {
    let paths = make_paths(None, None, &[], &[], None);
    let resolution = paths.resolve_audio_dll_path(&[]);
    assert!(!resolution.found());
    assert!(!resolution.attempted.is_empty());
    assert_eq!(
        resolution.attempted.first().map(String::as_str),
        Some(EXE_DIR_DLL)
    );
    let error = resolution.error.as_deref().unwrap_or_default();
    assert!(error.contains("已尝试以下位置"));
    assert!(error.contains("LOCALWHISPER_AUDIO_DLL"));
    assert!(error.contains("localwhisper_audio"));
    assert!(!error.contains("LOCALWHISPER_DLL"));
}

#[test]
fn extra_candidates_are_appended_to_the_dll_search() {
    let extra = r"C:\lw_audio_paths_unit\extra\localwhisper_audio.dll";
    let paths = make_paths(None, None, &[extra], &[], None);
    let resolution = paths.resolve_audio_dll_path(&[extra.to_owned()]);
    assert!(resolution.found());
    assert_eq!(resolution.path.as_deref(), Some(extra));

    let none = make_paths(None, None, &[], &[], None);
    let missed = none.resolve_audio_dll_path(&[extra.to_owned()]);
    assert!(!missed.found());
    assert!(missed.attempted.contains(&extra.to_owned()));
}

#[test]
fn audio_dll_override_ignores_whitespace_and_other_environment_variables() {
    let blank = make_paths(None, None, &[], &[("LOCALWHISPER_AUDIO_DLL", "   ")], None);
    assert_eq!(blank.audio_dll_environment_override(), None);

    let explicit = r"C:\x\localwhisper_audio.dll";
    let overridden = make_paths(
        None,
        None,
        &[],
        &[("LOCALWHISPER_AUDIO_DLL", explicit)],
        None,
    );
    assert_eq!(
        overridden.audio_dll_environment_override().as_deref(),
        Some(explicit)
    );

    let legacy = make_paths(
        None,
        None,
        &[],
        &[(
            "LOCALWHISPER_DLL",
            r"C:\lw_audio_paths_unit\whisper-only.dll",
        )],
        None,
    );
    assert_eq!(legacy.audio_dll_environment_override(), None);
    assert!(!legacy.resolve_audio_dll_path(&[]).found());
}

#[test]
fn bundled_runtime_prefers_the_base_interpreter_and_never_guesses() {
    let executable = r"C:\lw_audio_paths_unit\bundle\EchoSub.exe";
    let base = r"C:\lw_audio_paths_unit\bundle\runtime\python\python.exe";
    let venv = r"C:\lw_audio_paths_unit\bundle\runtime\venv\Scripts\python.exe";
    let paths = make_paths(Some(ROOT), Some(executable), &[base, venv], &[], None);
    assert_eq!(paths.bundled_runtime_python().as_deref(), Some(base));

    let venv_only = make_paths(Some(ROOT), Some(executable), &[venv], &[], None);
    assert_eq!(venv_only.bundled_runtime_python().as_deref(), Some(venv));

    let absent = make_paths(Some(ROOT), Some(executable), &[], &[], None);
    assert_eq!(absent.bundled_runtime_python(), None);
}

#[test]
fn local_storage_and_settings_paths_follow_the_release_layout() {
    let environment = [("LOCALAPPDATA", r"C:\lw_audio_paths_unit\local")];
    let paths = make_paths(Some(REPO), None, &[], &environment, None);
    assert_eq!(
        paths.local_storage_directory(),
        r"C:\lw_audio_paths_unit\local\EchoSub"
    );
    assert_eq!(
        paths.settings_file_path(),
        r"C:\lw_audio_paths_unit\local\EchoSub\config\v1.0.0\settings.json"
    );
    assert_eq!(
        paths.model_directory(),
        r"C:\lw_audio_paths_unit\local\EchoSub\Models"
    );
    assert_eq!(
        paths.model_download_directory(),
        r"C:\lw_audio_paths_unit\local\EchoSub\Models\.downloads"
    );
    assert_eq!(
        paths.log_directory(),
        r"C:\lw_audio_paths_unit\local\EchoSub\Logs"
    );
    assert_eq!(
        paths.legacy_app_data_models_directory(),
        r"C:\lw_audio_paths_unit\appdata\LocalWhisper\models"
    );
    assert_eq!(
        paths.model_path_for("faster-whisper-base"),
        r"C:\lw_audio_paths_unit\local\EchoSub\Models\faster-whisper-base"
    );
}

#[test]
fn local_storage_falls_back_to_the_app_data_directory_without_localappdata() {
    let paths = make_paths(None, None, &[], &[], None);
    assert_eq!(paths.local_storage_directory(), APPDATA);
    assert_eq!(
        paths.settings_file_path(),
        r"C:\lw_audio_paths_unit\appdata\LocalWhisper\config\v1.0.0\settings.json"
    );
}

#[test]
fn app_data_directory_environment_fallbacks_match_the_dart_order() {
    let empty = BTreeMap::new();
    assert_eq!(
        AppPaths::resolve_app_data_directory(&empty, r"C:\cwd"),
        r"C:\cwd\.localwhisper"
    );
    let mut environment = BTreeMap::new();
    environment.insert("USERPROFILE".to_owned(), r"C:\Users\demo  ".to_owned());
    assert_eq!(
        AppPaths::resolve_app_data_directory(&environment, r"C:\cwd"),
        r"C:\Users\demo\AppData\Roaming\LocalWhisper"
    );
    environment.insert(
        "LOCALAPPDATA".to_owned(),
        r"C:\Users\demo\AppData\Local".to_owned(),
    );
    assert_eq!(
        AppPaths::resolve_app_data_directory(&environment, r"C:\cwd"),
        r"C:\Users\demo\AppData\Local\LocalWhisper"
    );
    environment.insert(
        "APPDATA".to_owned(),
        r"C:\Users\demo\AppData\Roaming".to_owned(),
    );
    assert_eq!(
        AppPaths::resolve_app_data_directory(&environment, r"C:\cwd"),
        r"C:\Users\demo\AppData\Roaming\LocalWhisper"
    );
}

#[test]
fn model_search_directories_include_root_ancestors_and_deduplicate() {
    let paths = make_paths(
        Some(r"C:\work\proj\sub"),
        Some(r"C:\tools\app.exe"),
        &[],
        &[],
        None,
    );
    let directories = paths.model_search_directories();
    assert_eq!(
        directories.first().map(String::as_str),
        Some(r"C:\lw_audio_paths_unit\appdata\LocalWhisper\Models")
    );
    for expected in [
        r"C:\work\proj\sub\models",
        r"C:\work\proj\models",
        r"C:\work\models",
        r"C:\models",
        r"C:\tools\models",
    ] {
        assert!(directories.iter().any(|item| item == expected));
    }
    let legacy = r"C:\lw_audio_paths_unit\appdata\LocalWhisper\models";
    // On Windows `_samePath` is case-insensitive: the legacy lowercase path is
    // the same directory as the first candidate `...\LocalWhisper\Models`, so
    // it must be deduplicated (present exactly once under a case-insensitive
    // comparison, and not as a separate lowercase entry).
    assert_eq!(
        directories
            .iter()
            .filter(|item| item.eq_ignore_ascii_case(legacy))
            .count(),
        1
    );
    assert!(
        !directories
            .iter()
            .any(|item| item.ends_with(r"\LocalWhisper\models"))
    );
}

#[test]
fn asset_resolution_uses_cwd_ancestors_then_executable_then_app_data() {
    let asset = "models/speaker/campplus.onnx";
    let found_at = r"C:\lw_audio_paths_unit\repo\models\speaker\campplus.onnx";
    let paths = make_paths(None, None, &[found_at], &[], None);
    let resolution = paths.resolve_asset_path(asset);
    assert!(resolution.found());
    assert_eq!(resolution.path.as_deref(), Some(found_at));
    assert_eq!(resolution.suggested_path, found_at);

    let missing = make_paths(None, None, &[], &[], None).resolve_asset_path(asset);
    assert!(!missing.found());
    assert_eq!(missing.suggested_path, found_at);
    assert!(missing.searched.contains(
        &r"C:\lw_audio_paths_unit\appdata\LocalWhisper\Models\speaker\campplus.onnx".to_owned()
    ));
}

#[test]
fn absolute_path_trims_resolves_relative_parts_and_normalizes_parent_segments() {
    let paths = make_paths(None, None, &[], &[], None);
    assert_eq!(paths.absolute_path(&format!("  {EXE}  ")), EXE);
    assert_eq!(
        paths.absolute_path(r"native\..\audio.dll"),
        r"C:\lw_audio_paths_unit\repo\audio.dll"
    );
}

#[test]
fn documents_directory_requires_an_existing_directory_and_a_profile() {
    let documents = r"C:\Users\demo\Documents";
    let paths = make_paths(None, None, &[], &[("USERPROFILE", r"C:\Users\demo")], None)
        .with_directory_exists(move |path| path == documents);
    assert_eq!(paths.documents_directory().as_deref(), Some(documents));
    let no_profile = make_paths(None, None, &[], &[], None);
    assert_eq!(no_profile.documents_directory(), None);
}
