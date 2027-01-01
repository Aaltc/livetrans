//! Runtime path resolution, ported from `lib/services/app_paths.dart`.
//!
//! Every environment value and existence probe is injectable so tests cover
//! the lookup order without touching the real installation. The normalization
//! follows the Windows `package:path` behaviour the Dart application used:
//! backslash separators, drive-letter roots, and ASCII case-insensitive path
//! comparison.

use std::collections::BTreeMap;
use std::path::{Component, Path};

pub const AUDIO_DLL_ENVIRONMENT_VARIABLE: &str = "LOCALWHISPER_AUDIO_DLL";
/// `AppPaths._ancestors` walks at most this many parent levels.
pub const MAX_ANCESTOR_DEPTH: usize = 10;

pub type EnvironmentMap = BTreeMap<String, String>;

/// Result of resolving the native audio library (`DllResolution`).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct DllResolution {
    /// Found absolute DLL path, or `None`.
    pub path: Option<String>,
    /// Candidate paths that were tried, in order.
    pub attempted: Vec<String>,
    /// Explanation when nothing was found.
    pub error: Option<String>,
    /// Whether `LOCALWHISPER_AUDIO_DLL` supplied the resolved path.
    pub used_environment_override: bool,
}

impl DllResolution {
    pub fn found(&self) -> bool {
        self.path.is_some()
    }
}

/// Result of resolving a non-ASR asset (`AssetResolution`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AssetResolution {
    pub path: Option<String>,
    /// Default expected location (`cwd/models/<asset>`).
    pub suggested_path: String,
    /// Paths searched in order.
    pub searched: Vec<String>,
}

impl AssetResolution {
    pub fn found(&self) -> bool {
        self.path.is_some()
    }
}

fn normalize_path(path: &str) -> String {
    let mut prefix: Option<String> = None;
    let mut absolute = false;
    let mut parts: Vec<String> = Vec::new();
    for component in Path::new(path).components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                if let Some(last) = parts.last()
                    && last.as_str() != ".."
                {
                    parts.pop();
                    continue;
                }
                if !absolute {
                    parts.push("..".to_owned());
                }
            }
            Component::RootDir => absolute = true,
            Component::Prefix(value) => {
                prefix = Some(value.as_os_str().to_string_lossy().into_owned());
            }
            Component::Normal(part) => parts.push(part.to_string_lossy().into_owned()),
        }
    }
    let mut result = String::new();
    if let Some(prefix) = prefix {
        result.push_str(&prefix);
        if absolute {
            result.push('\\');
        }
    } else if absolute {
        result.push('\\');
    }
    result.push_str(&parts.join("\\"));
    if result.is_empty() {
        ".".to_owned()
    } else {
        result
    }
}

fn join_path(base: &str, child: &str) -> String {
    if child.is_empty() {
        return base.to_owned();
    }
    Path::new(base).join(child).to_string_lossy().into_owned()
}

fn dirname(path: &str) -> String {
    let value = Path::new(path);
    match value.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.to_string_lossy().into_owned(),
        Some(_) => ".".to_owned(),
        None => value.to_string_lossy().into_owned(),
    }
}

fn basename(path: &str) -> String {
    Path::new(path)
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| path.to_owned())
}

fn same_path(left: &str, right: &str) -> bool {
    if cfg!(windows) {
        left.eq_ignore_ascii_case(right)
    } else {
        left == right
    }
}

/// Ancestor directories including the normalized path itself, with a depth cap.
fn ancestors(path: &str) -> Vec<String> {
    let mut current = normalize_path(path);
    let mut result = Vec::new();
    for _ in 0..=MAX_ANCESTOR_DEPTH {
        result.push(current.clone());
        let parent = dirname(&current);
        if parent == current {
            break;
        }
        current = parent;
    }
    result
}

fn push_unique_path(list: &mut Vec<String>, candidate: &str) {
    let normalized = normalize_path(candidate);
    if !list.iter().any(|item| same_path(item, &normalized)) {
        list.push(normalized);
    }
}

/// Application environment and path resolution (`AppPaths`).
pub struct AppPaths {
    current_directory: String,
    executable_path: String,
    app_data_directory: String,
    local_storage_directory: String,
    local_storage_explicit: bool,
    model_directory_override: Option<String>,
    environment: EnvironmentMap,
    file_exists: Box<dyn Fn(&str) -> bool>,
    directory_exists: Box<dyn Fn(&str) -> bool>,
    custom_audio_dll_file_name: Option<String>,
}

impl AppPaths {
    /// Build from explicit directories. Environment defaults to the process
    /// environment; the existence probes default to the real filesystem.
    /// Chain [`Self::with_environment`], [`Self::with_file_exists`] etc. in
    /// tests to make lookup deterministic.
    pub fn new(
        current_directory: impl Into<String>,
        executable_path: impl Into<String>,
        app_data_directory: impl Into<String>,
    ) -> Self {
        let current_directory = current_directory.into();
        let executable_path = executable_path.into();
        let app_data_directory = app_data_directory.into();
        let environment: EnvironmentMap = std::env::vars().collect();
        let local_storage_directory =
            Self::resolve_local_storage_directory(&environment, &app_data_directory);
        Self {
            current_directory,
            executable_path,
            app_data_directory,
            local_storage_directory,
            local_storage_explicit: false,
            model_directory_override: None,
            environment,
            file_exists: Box::new(|path| Path::new(path).exists()),
            directory_exists: Box::new(|path| Path::new(path).is_dir()),
            custom_audio_dll_file_name: None,
        }
    }

    /// Read the current process environment: cwd, executable and app data.
    pub fn system() -> Self {
        let environment: EnvironmentMap = std::env::vars().collect();
        let current_directory = std::env::current_dir()
            .map(|path| path.to_string_lossy().into_owned())
            .unwrap_or_else(|_| ".".to_owned());
        let executable_path = std::env::current_exe()
            .map(|path| path.to_string_lossy().into_owned())
            .unwrap_or_else(|_| current_directory.clone());
        let app_data_directory = Self::resolve_app_data_directory(&environment, &current_directory);
        Self::new(current_directory, executable_path, app_data_directory)
            .with_environment(environment)
    }

    pub fn with_environment(mut self, environment: EnvironmentMap) -> Self {
        self.environment = environment;
        if !self.local_storage_explicit {
            self.local_storage_directory =
                Self::resolve_local_storage_directory(&self.environment, &self.app_data_directory);
        }
        self
    }

    pub fn with_local_storage_directory(mut self, directory: impl Into<String>) -> Self {
        self.local_storage_directory = directory.into();
        self.local_storage_explicit = true;
        self
    }

    pub fn with_model_directory(mut self, directory: impl Into<String>) -> Self {
        self.model_directory_override = Some(directory.into());
        self
    }

    pub fn with_file_exists(mut self, predicate: impl Fn(&str) -> bool + 'static) -> Self {
        self.file_exists = Box::new(predicate);
        self
    }

    pub fn with_directory_exists(mut self, predicate: impl Fn(&str) -> bool + 'static) -> Self {
        self.directory_exists = Box::new(predicate);
        self
    }

    pub fn with_custom_audio_dll_file_name(mut self, file_name: impl Into<String>) -> Self {
        self.custom_audio_dll_file_name = Some(file_name.into());
        self
    }

    pub fn current_directory(&self) -> &str {
        &self.current_directory
    }

    pub fn executable_path(&self) -> &str {
        &self.executable_path
    }

    pub fn app_data_directory(&self) -> &str {
        &self.app_data_directory
    }

    /// Windows: `%LOCALAPPDATA%\EchoSub`, falling back to the legacy app data
    /// directory when `LOCALAPPDATA` is absent.
    pub fn local_storage_directory(&self) -> &str {
        &self.local_storage_directory
    }

    pub fn default_audio_dll_file_name(&self) -> String {
        if let Some(custom) = &self.custom_audio_dll_file_name {
            return custom.clone();
        }
        if cfg!(windows) {
            "localwhisper_audio.dll".to_owned()
        } else if cfg!(target_os = "macos") {
            "liblocalwhisper_audio.dylib".to_owned()
        } else {
            "liblocalwhisper_audio.so".to_owned()
        }
    }

    /// Current settings file (fresh release layout).
    pub fn settings_file_path(&self) -> String {
        join_path(
            &self.local_storage_directory,
            r"config\v1.0.0\settings.json",
        )
    }

    /// Windows default model storage: `%LOCALAPPDATA%\EchoSub\Models`.
    pub fn model_directory(&self) -> String {
        match &self.model_directory_override {
            Some(directory) => directory.clone(),
            None => join_path(&self.local_storage_directory, "Models"),
        }
    }

    /// Legacy model directory kept for compatible reads/cleanup.
    pub fn legacy_app_data_models_directory(&self) -> String {
        join_path(&self.app_data_directory, "models")
    }

    pub fn model_path_for(&self, local_directory_name: &str) -> String {
        join_path(&self.model_directory(), local_directory_name)
    }

    /// Compatibility alias: the model root now points at the local model store.
    pub fn app_data_models_directory(&self) -> String {
        self.model_directory()
    }

    pub fn model_download_directory(&self) -> String {
        join_path(&self.model_directory(), ".downloads")
    }

    pub fn log_directory(&self) -> String {
        join_path(&self.local_storage_directory, "Logs")
    }

    /// Directories considered when discovering models: local model store,
    /// `models/` among the cwd ancestors, among the executable ancestors, and
    /// the legacy `%APPDATA%\LocalWhisper\models`.
    pub fn model_search_directories(&self) -> Vec<String> {
        let mut result = Vec::new();
        push_unique_path(&mut result, &self.model_directory());
        for root in ancestors(&self.current_directory) {
            push_unique_path(&mut result, &join_path(&root, "models"));
        }
        for root in ancestors(&dirname(&self.executable_path)) {
            push_unique_path(&mut result, &join_path(&root, "models"));
        }
        push_unique_path(&mut result, &self.legacy_app_data_models_directory());
        result
    }

    /// Starting directory for export dialogs (`%USERPROFILE%\Documents`), or
    /// `None` when it cannot be resolved.
    pub fn documents_directory(&self) -> Option<String> {
        let profile = self.environment.get("USERPROFILE")?;
        let profile = profile.trim();
        if profile.is_empty() {
            return None;
        }
        let documents = join_path(profile, "Documents");
        (self.directory_exists.as_ref())(&documents).then_some(documents)
    }

    pub fn audio_dll_environment_override(&self) -> Option<String> {
        let raw = self.environment.get(AUDIO_DLL_ENVIRONMENT_VARIABLE)?;
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_owned())
        }
    }

    pub fn file_exists(&self, path: &str) -> bool {
        (self.file_exists.as_ref())(path)
    }

    /// Bundled Python: the relocatable base interpreter first, then the venv
    /// launcher. Returns `None` when neither exists (and never falls back to a
    /// development venv or system Python).
    pub fn bundled_runtime_python(&self) -> Option<String> {
        let runtime = join_path(&dirname(&self.executable_path), "runtime");
        let candidates: Vec<String> = if cfg!(windows) {
            vec![
                join_path(&join_path(&runtime, "python"), "python.exe"),
                join_path(
                    &join_path(&join_path(&runtime, "venv"), "Scripts"),
                    "python.exe",
                ),
            ]
        } else {
            vec![
                join_path(&join_path(&join_path(&runtime, "python"), "bin"), "python3"),
                join_path(&join_path(&join_path(&runtime, "python"), "bin"), "python"),
                join_path(&join_path(&join_path(&runtime, "venv"), "bin"), "python"),
            ]
        };
        for candidate in candidates {
            let normalized = normalize_path(&candidate);
            if (self.file_exists.as_ref())(&normalized) {
                return Some(normalized);
            }
        }
        None
    }

    /// Resolve a relative path against the cwd and normalize it.
    pub fn absolute_path(&self, path: &str) -> String {
        let trimmed = path.trim();
        if Path::new(trimmed).is_absolute() {
            normalize_path(trimmed)
        } else {
            normalize_path(&join_path(&self.current_directory, trimmed))
        }
    }

    /// Resolve the native audio library. Order: `LOCALWHISPER_AUDIO_DLL`
    /// (authoritative if present), executable directory / cwd, development and
    /// build fallbacks, then explicit `extra_candidates`.
    pub fn resolve_audio_dll_path(&self, extra_candidates: &[String]) -> DllResolution {
        let file_name = self.default_audio_dll_file_name();
        let override_value = self.audio_dll_environment_override();
        let hint = |name: &str| -> String {
            format!(
                "请先构建原生音频库（native/，目标 localwhisper_audio），或将 {name} 放到应用可执行文件同目录；开发环境也可设置环境变量 LOCALWHISPER_AUDIO_DLL 指向该库。"
            )
        };
        self.resolve_dll_path(
            &file_name,
            override_value.as_deref(),
            AUDIO_DLL_ENVIRONMENT_VARIABLE,
            extra_candidates,
            &hint,
        )
    }

    fn resolve_dll_path(
        &self,
        file_name: &str,
        override_value: Option<&str>,
        environment_variable: &str,
        extra_candidates: &[String],
        build_hint: &dyn Fn(&str) -> String,
    ) -> DllResolution {
        if let Some(override_value) = override_value {
            let absolute = self.absolute_path(override_value);
            if (self.file_exists.as_ref())(&absolute) {
                return DllResolution {
                    path: Some(absolute.clone()),
                    attempted: vec![absolute],
                    error: None,
                    used_environment_override: true,
                };
            }
            return DllResolution {
                path: None,
                error: Some(format!(
                    "环境变量 {environment_variable} 指向的文件不存在：{absolute}。请检查路径，或取消该环境变量让应用自动查找。"
                )),
                attempted: vec![absolute],
                used_environment_override: true,
            };
        }

        let mut attempted: Vec<String> = Vec::new();
        for candidate in self.dll_candidates(file_name, extra_candidates) {
            let normalized = normalize_path(&candidate);
            if attempted.iter().any(|item| same_path(item, &normalized)) {
                continue;
            }
            attempted.push(normalized.clone());
            if (self.file_exists.as_ref())(&normalized) {
                return DllResolution {
                    path: Some(normalized),
                    attempted,
                    error: None,
                    used_environment_override: false,
                };
            }
        }
        let error = dll_not_found_detail(&attempted, file_name, build_hint);
        DllResolution {
            path: None,
            attempted,
            error: Some(error),
            used_environment_override: false,
        }
    }

    /// Resolve a non-ASR asset (currently the optional speaker helper): cwd
    /// ancestors' `models/` → executable ancestors' `models/` → app-data
    /// models.
    pub fn resolve_asset_path(&self, file_name: &str) -> AssetResolution {
        let relative = file_name.strip_prefix("models/").unwrap_or(file_name);
        let suggested_path = normalize_path(&join_path(
            &join_path(&self.current_directory, "models"),
            relative,
        ));
        let mut searched: Vec<String> = Vec::new();
        let mut candidates = Vec::new();
        for root in ancestors(&self.current_directory) {
            candidates.push(join_path(&join_path(&root, "models"), relative));
        }
        for root in ancestors(&dirname(&self.executable_path)) {
            candidates.push(join_path(&join_path(&root, "models"), relative));
        }
        candidates.push(join_path(&self.app_data_models_directory(), relative));
        for candidate in candidates {
            let normalized = normalize_path(&candidate);
            if searched.iter().any(|item| same_path(item, &normalized)) {
                continue;
            }
            searched.push(normalized.clone());
            if (self.file_exists.as_ref())(&normalized) {
                return AssetResolution {
                    path: Some(normalized),
                    suggested_path,
                    searched,
                };
            }
        }
        AssetResolution {
            path: None,
            suggested_path,
            searched,
        }
    }

    fn dll_candidates(&self, name: &str, extra_candidates: &[String]) -> Vec<String> {
        let exe_dir = dirname(&self.executable_path);
        let mut candidates = vec![
            join_path(&exe_dir, name),
            join_path(&self.current_directory, name),
        ];
        let mut roots: Vec<String> = Vec::new();
        for root in ancestors(&self.current_directory) {
            push_unique_path(&mut roots, &root);
        }
        for root in ancestors(&exe_dir) {
            push_unique_path(&mut roots, &root);
        }
        for root in &roots {
            for relative in [
                r"native\build\bin\Release",
                r"native\build\bin\Debug",
                r"native\build\bin\RelWithDebInfo",
                r"native\build\Release",
                r"native\build\Debug",
                r"native\build\RelWithDebInfo",
                r"build\windows\x64\runner\Release",
                r"build\windows\x64\runner\Debug",
                r"build\windows\x64\runner\Profile",
            ] {
                candidates.push(join_path(&join_path(root, relative), name));
            }
        }
        candidates.extend(extra_candidates.iter().cloned());
        candidates
    }

    /// `%APPDATA%\LocalWhisper`, falling back through `LOCALAPPDATA`,
    /// `USERPROFILE`, then `<cwd>\.localwhisper`.
    pub fn resolve_app_data_directory(
        environment: &EnvironmentMap,
        current_directory: &str,
    ) -> String {
        if let Some(app_data) = environment.get("APPDATA") {
            let app_data = app_data.trim();
            if !app_data.is_empty() {
                return join_path(app_data, "LocalWhisper");
            }
        }
        if let Some(local_app_data) = environment.get("LOCALAPPDATA") {
            let local_app_data = local_app_data.trim();
            if !local_app_data.is_empty() {
                return join_path(local_app_data, "LocalWhisper");
            }
        }
        if let Some(profile) = environment.get("USERPROFILE") {
            let profile = profile.trim();
            if !profile.is_empty() {
                return join_path(
                    &join_path(&join_path(profile, "AppData"), "Roaming"),
                    "LocalWhisper",
                );
            }
        }
        join_path(current_directory, ".localwhisper")
    }

    /// `%LOCALAPPDATA%\EchoSub`, falling back to the legacy app-data path.
    pub fn resolve_local_storage_directory(
        environment: &EnvironmentMap,
        legacy_app_data_directory: &str,
    ) -> String {
        if let Some(local) = environment.get("LOCALAPPDATA") {
            let local = local.trim();
            if !local.is_empty() {
                return join_path(local, "EchoSub");
            }
        }
        legacy_app_data_directory.to_owned()
    }
}

fn dll_not_found_detail(
    attempted: &[String],
    file_name: &str,
    build_hint: &dyn Fn(&str) -> String,
) -> String {
    let shown = &attempted[..attempted.len().min(8)];
    let lines = shown
        .iter()
        .map(|path| format!("• {path}"))
        .collect::<Vec<_>>()
        .join("\n");
    let suffix = if attempted.len() > shown.len() {
        format!("\n… 共尝试 {} 个位置", attempted.len())
    } else {
        String::new()
    };
    let name = if attempted.is_empty() {
        file_name.to_owned()
    } else {
        basename(&attempted[0])
    };
    format!("已尝试以下位置：\n{lines}{suffix}\n\n{}", build_hint(&name))
}
