use std::fmt;

use serde::{Deserialize, Serialize};

/// The only two supported GGML Whisper models in LiveTrans 1.0.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum WhisperModelId {
    Base,
    Ultra,
}

impl WhisperModelId {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Base => "base",
            Self::Ultra => "ultra",
        }
    }

    /// Exact persisted-id lookup.  Legacy or unknown ids are not accepted.
    pub fn from_persisted(raw: &str) -> Option<Self> {
        match raw.trim() {
            "base" => Some(Self::Base),
            "ultra" => Some(Self::Ultra),
            _ => None,
        }
    }

    pub const fn spec(self) -> &'static WhisperModelSpec {
        match self {
            Self::Base => &WHISPER_MODELS[0],
            Self::Ultra => &WHISPER_MODELS[1],
        }
    }
}

impl fmt::Display for WhisperModelId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

pub const DEFAULT_WHISPER_MODEL: WhisperModelId = WhisperModelId::Ultra;

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct WhisperModelSpec {
    pub id: WhisperModelId,
    pub home_label: &'static str,
    pub display_name: &'static str,
    pub local_directory_name: &'static str,
    pub repository_url: &'static str,
    pub revision: &'static str,
    pub file_name: &'static str,
    pub size: u64,
    pub sha256: &'static str,
}

/// Pinned model inventory from `lib/models/whisper_models.dart` at the v1.0.0
/// baseline.  The hashes identify the actual GGML weights used by the native
/// whisper.cpp boundary, unlike the display-name prefix retained for UI parity.
pub const WHISPER_MODELS: [WhisperModelSpec; 2] = [
    WhisperModelSpec {
        id: WhisperModelId::Base,
        home_label: "Base",
        display_name: "faster-whisper-base",
        local_directory_name: "faster-whisper-base",
        repository_url: "https://huggingface.co/ggerganov/whisper.cpp",
        revision: "5359861c739e955e79d9a303bcbc70fb988958b1",
        file_name: "ggml-base.bin",
        size: 147_951_465,
        sha256: "60ed5bc3dd14eea856493d334349b405782ddcaf0028d4b5df4088345fba2efe",
    },
    WhisperModelSpec {
        id: WhisperModelId::Ultra,
        home_label: "Large",
        display_name: "faster-whisper-large-v3-turbo",
        local_directory_name: "faster-whisper-large-v3-turbo",
        repository_url: "https://huggingface.co/ggerganov/whisper.cpp",
        revision: "5359861c739e955e79d9a303bcbc70fb988958b1",
        file_name: "ggml-large-v3-turbo.bin",
        size: 1_624_555_275,
        sha256: "1fc70f774d38eb169993ac391eea357ef47c88757ef72ee5943879b7e8e2bc69",
    },
];
