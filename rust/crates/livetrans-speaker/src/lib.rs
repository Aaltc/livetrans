//! Rust-owned boundary for LiveTrans' CAM++ speaker embeddings.
//!
//! The mature sherpa-onnx C++ runtime owns the ONNX model, Kaldi fbank feature
//! extraction and CAM++ inference.  This crate owns argument and audio
//! validation, extractor/stream lifetimes, normalization, timing and the
//! JSON-lines worker protocol.  It deliberately loads sherpa-onnx dynamically:
//! the offline release must locate the native runtime explicitly rather than
//! silently reaching for a system installation.

use std::ffi::{CString, c_char};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, anyhow, bail};
use libloading::{Library, Symbol};
use serde_json::{Value, json};

mod diarizer;
pub use diarizer::{SpeakerChange, SpeakerDiarizer, SpeakerDiarizerConfig, SpeakerWindowEmbedder};

pub const SAMPLE_RATE: i32 = 16_000;
pub const MIN_WINDOW_SAMPLES: usize = 1_600;
pub const MAX_WINDOW_SAMPLES: usize = 48_000;
pub const EXPECTED_DIMENSION: usize = 192;

#[repr(C)]
struct ExtractorConfig {
    model: *const c_char,
    num_threads: i32,
    debug: i32,
    provider: *const c_char,
}

#[repr(C)]
struct SpeakerEmbeddingExtractor {
    _private: [u8; 0],
}

#[repr(C)]
struct OnlineStream {
    _private: [u8; 0],
}

type CreateExtractorFn =
    unsafe extern "C" fn(*const ExtractorConfig) -> *const SpeakerEmbeddingExtractor;
type DestroyExtractorFn = unsafe extern "C" fn(*const SpeakerEmbeddingExtractor);
type ExtractorDimFn = unsafe extern "C" fn(*const SpeakerEmbeddingExtractor) -> i32;
type CreateStreamFn = unsafe extern "C" fn(*const SpeakerEmbeddingExtractor) -> *const OnlineStream;
type IsReadyFn = unsafe extern "C" fn(*const SpeakerEmbeddingExtractor, *const OnlineStream) -> i32;
type ComputeEmbeddingFn =
    unsafe extern "C" fn(*const SpeakerEmbeddingExtractor, *const OnlineStream) -> *const f32;
type DestroyEmbeddingFn = unsafe extern "C" fn(*const f32);
type AcceptWaveformFn = unsafe extern "C" fn(*const OnlineStream, i32, *const f32, i32);
type InputFinishedFn = unsafe extern "C" fn(*const OnlineStream);
type DestroyStreamFn = unsafe extern "C" fn(*const OnlineStream);

struct SherpaApi {
    _library: Library,
    // Keep the ORT runtime alive for at least as long as the sherpa-onnx DLL
    // that depends on it. Windows resolves the dependency by module name, so
    // it must be loaded explicitly before the C API.
    _onnxruntime: Library,
    create_extractor: CreateExtractorFn,
    destroy_extractor: DestroyExtractorFn,
    extractor_dim: ExtractorDimFn,
    create_stream: CreateStreamFn,
    is_ready: IsReadyFn,
    compute_embedding: ComputeEmbeddingFn,
    destroy_embedding: DestroyEmbeddingFn,
    accept_waveform: AcceptWaveformFn,
    input_finished: InputFinishedFn,
    destroy_stream: DestroyStreamFn,
}

impl SherpaApi {
    fn load(path: &Path, onnxruntime_path: &Path) -> Result<Arc<Self>> {
        if !path.is_file() {
            bail!("找不到 sherpa-onnx C API 动态库：{}", path.display());
        }
        if !onnxruntime_path.is_file() {
            bail!(
                "找不到 sherpa-onnx 使用的 ONNX Runtime 动态库：{}",
                onnxruntime_path.display()
            );
        }
        // Load the matching ONNX Runtime first. Without this explicit load,
        // Windows may satisfy sherpa-onnx-c-api.dll's import from an unrelated
        // onnxruntime.dll on PATH/System32 (an older API level crashes).
        // SAFETY: the path was explicitly supplied by the deployment and the
        // library stays alive inside the returned SherpaApi.
        let onnxruntime = unsafe { Library::new(onnxruntime_path) }.with_context(|| {
            format!(
                "无法加载 sherpa-onnx 的 ONNX Runtime 动态库：{}",
                onnxruntime_path.display()
            )
        })?;
        // SAFETY: loading an explicitly supplied native library is the purpose
        // of this boundary. The allocation remains owned by `Library`, which
        // is kept alive together with every function pointer below.
        let library = unsafe { Library::new(path) }
            .with_context(|| format!("无法加载 sherpa-onnx C API 动态库：{}", path.display()))?;

        unsafe fn symbol<T: Copy>(library: &Library, name: &[u8]) -> Result<T> {
            // SAFETY: the caller only requests symbols from the documented
            // sherpa-onnx v2.0.4 C API with the exact C signature above.
            let value: Symbol<'_, T> = unsafe { library.get(name) }.with_context(|| {
                format!(
                    "sherpa-onnx 缺少所需 C API：{}",
                    String::from_utf8_lossy(name)
                )
            })?;
            Ok(*value)
        }

        let api = unsafe {
            Self {
                create_extractor: symbol(&library, b"SherpaOnnxCreateSpeakerEmbeddingExtractor\0")?,
                destroy_extractor: symbol(
                    &library,
                    b"SherpaOnnxDestroySpeakerEmbeddingExtractor\0",
                )?,
                extractor_dim: symbol(&library, b"SherpaOnnxSpeakerEmbeddingExtractorDim\0")?,
                create_stream: symbol(
                    &library,
                    b"SherpaOnnxSpeakerEmbeddingExtractorCreateStream\0",
                )?,
                is_ready: symbol(&library, b"SherpaOnnxSpeakerEmbeddingExtractorIsReady\0")?,
                compute_embedding: symbol(
                    &library,
                    b"SherpaOnnxSpeakerEmbeddingExtractorComputeEmbedding\0",
                )?,
                destroy_embedding: symbol(
                    &library,
                    b"SherpaOnnxSpeakerEmbeddingExtractorDestroyEmbedding\0",
                )?,
                accept_waveform: symbol(&library, b"SherpaOnnxOnlineStreamAcceptWaveform\0")?,
                input_finished: symbol(&library, b"SherpaOnnxOnlineStreamInputFinished\0")?,
                destroy_stream: symbol(&library, b"SherpaOnnxDestroyOnlineStream\0")?,
                _library: library,
                _onnxruntime: onnxruntime,
            }
        };
        Ok(Arc::new(api))
    }
}

struct StreamGuard<'a> {
    api: &'a SherpaApi,
    pointer: *const OnlineStream,
}

impl Drop for StreamGuard<'_> {
    fn drop(&mut self) {
        // SAFETY: this guard exclusively owns the stream returned by
        // SherpaOnnxSpeakerEmbeddingExtractorCreateStream.
        unsafe { (self.api.destroy_stream)(self.pointer) };
    }
}

/// Result of one embedding evaluation.
#[derive(Debug, Clone, PartialEq)]
pub struct EmbeddingOutput {
    /// L2-normalized 192-dimensional CAM++ embedding.
    pub embedding: Vec<f32>,
    /// End-to-end extractor time, including stream setup and inference.
    pub elapsed_ms: f64,
}

/// One loaded CAM++ extractor. It is intentionally loaded once and reused for
/// many short windows, matching the original resident CPU worker.
pub struct SpeakerEmbedder {
    api: Arc<SherpaApi>,
    extractor: *const SpeakerEmbeddingExtractor,
    dimension: usize,
}

// The C API object is immutable after creation and all mutable state belongs
// to freshly-created per-window streams. `embed` takes `&mut self` to serialize
// calls even if a future adapter shares the boundary across threads.
unsafe impl Send for SpeakerEmbedder {}

impl SpeakerEmbedder {
    pub fn load(
        library_path: impl AsRef<Path>,
        onnxruntime_path: impl AsRef<Path>,
        model_path: impl AsRef<Path>,
        threads: usize,
    ) -> Result<Self> {
        if !(1..=32).contains(&threads) {
            bail!("说话人分析线程数必须在 1 到 32 之间");
        }
        let model_path = model_path.as_ref();
        if !model_path.is_file() {
            bail!("找不到 CAM++ 说话人模型：{}", model_path.display());
        }
        if model_path.metadata()?.len() == 0 {
            bail!("CAM++ 说话人模型为空：{}", model_path.display());
        }

        let api = SherpaApi::load(library_path.as_ref(), onnxruntime_path.as_ref())?;
        let model = CString::new(
            model_path
                .to_str()
                .ok_or_else(|| anyhow!("CAM++ 模型路径不是有效 Unicode"))?,
        )
        .context("CAM++ 模型路径包含 NUL 字符")?;
        let provider = CString::new("cpu").expect("literal provider has no NUL");
        let config = ExtractorConfig {
            model: model.as_ptr(),
            num_threads: i32::try_from(threads).context("说话人线程数超出范围")?,
            debug: 0,
            provider: provider.as_ptr(),
        };
        // SAFETY: all pointers in `config` are valid for the duration of this
        // call. The returned handle is checked before it is wrapped.
        let extractor = unsafe { (api.create_extractor)(&config) };
        if extractor.is_null() {
            bail!(
                "无法加载 CAM++ 说话人模型（sherpa-onnx 返回空句柄）：{}",
                model_path.display()
            );
        }
        // SAFETY: `extractor` was just returned non-null by the matching API.
        let raw_dimension = unsafe { (api.extractor_dim)(extractor) };
        let Ok(dimension) = usize::try_from(raw_dimension) else {
            // SAFETY: on failure this function still exclusively owns the
            // extractor and must release it before returning.
            unsafe { (api.destroy_extractor)(extractor) };
            bail!("CAM++ 模型返回无效嵌入维度：{raw_dimension}");
        };
        if dimension == 0 {
            unsafe { (api.destroy_extractor)(extractor) };
            bail!("CAM++ 模型返回空嵌入维度");
        }
        Ok(Self {
            api,
            extractor,
            dimension,
        })
    }

    pub fn dimension(&self) -> usize {
        self.dimension
    }

    /// Embed one bounded 16 kHz mono float window. Bounds and finiteness are
    /// checked before entering C++; the returned vector is L2-normalized.
    pub fn embed(&mut self, samples: &[f32]) -> Result<EmbeddingOutput> {
        validate_window(samples)?;
        let started = Instant::now();
        // SAFETY: `self.extractor` is a live handle owned by this value.
        let stream_pointer = unsafe { (self.api.create_stream)(self.extractor) };
        if stream_pointer.is_null() {
            bail!("sherpa-onnx 无法为 CAM++ 创建音频流");
        }
        let stream = StreamGuard {
            api: &self.api,
            pointer: stream_pointer,
        };
        let sample_count = i32::try_from(samples.len()).context("说话人窗口样本数溢出")?;
        // SAFETY: the stream guard owns a live stream until this function
        // returns, and `samples` remains valid for the whole call.
        unsafe {
            (self.api.accept_waveform)(stream.pointer, SAMPLE_RATE, samples.as_ptr(), sample_count);
            (self.api.input_finished)(stream.pointer);
            if (self.api.is_ready)(self.extractor, stream.pointer) == 0 {
                bail!("embedding not ready");
            }
            let raw = (self.api.compute_embedding)(self.extractor, stream.pointer);
            if raw.is_null() {
                bail!("embedding not ready");
            }
            // Copy before freeing the native vector. `dimension` came from the
            // same extractor and remains fixed for its lifetime.
            let raw_embedding = std::slice::from_raw_parts(raw, self.dimension).to_vec();
            (self.api.destroy_embedding)(raw);
            let embedding = normalize_embedding(&raw_embedding)?;
            Ok(EmbeddingOutput {
                embedding,
                elapsed_ms: started.elapsed().as_secs_f64() * 1_000.0,
            })
        }
    }
}

impl Drop for SpeakerEmbedder {
    fn drop(&mut self) {
        // SAFETY: `extractor` is exclusively owned and was created by the
        // matching constructor.
        unsafe { (self.api.destroy_extractor)(self.extractor) };
    }
}

/// Mirrors the original worker's request bounds so invalid or non-finite audio
/// never reaches the native extractor.
pub fn validate_window(samples: &[f32]) -> Result<()> {
    if !(MIN_WINDOW_SAMPLES..=MAX_WINDOW_SAMPLES).contains(&samples.len()) {
        bail!("window out of range");
    }
    if samples.iter().any(|sample| !sample.is_finite()) {
        bail!("non-finite samples");
    }
    Ok(())
}

fn normalize_embedding(values: &[f32]) -> Result<Vec<f32>> {
    if values.is_empty() {
        bail!("empty embedding");
    }
    let norm = values
        .iter()
        .map(|value| f64::from(*value) * f64::from(*value))
        .sum::<f64>()
        .sqrt();
    if !norm.is_finite() || norm <= 0.0 {
        bail!("empty embedding");
    }
    let normalized: Vec<f32> = values
        .iter()
        .map(|value| (f64::from(*value) / norm) as f32)
        .collect();
    if normalized.iter().any(|value| !value.is_finite()) {
        bail!("empty embedding");
    }
    Ok(normalized)
}

/// Decode the original worker's JSON `pcm` field (little-endian float32 bytes,
/// standard base64). Returns protocol-compatible error text on invalid input.
pub fn decode_pcm(encoded: &str) -> Result<Vec<f32>> {
    use base64::Engine as _;
    let raw = base64::engine::general_purpose::STANDARD
        .decode(encoded)
        .context("invalid base64 pcm")?;
    if raw.len() % 4 != 0 {
        bail!("pcm must be float32");
    }
    Ok(raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|bytes| f32::from_le_bytes(*bytes))
        .collect())
}

fn rounded_f32(value: f32, decimals: i32) -> f64 {
    let scale = 10_f64.powi(decimals);
    (f64::from(value) * scale).round() / scale
}

/// Process one worker protocol line. Errors are reported in-band with the same
/// request id, matching `assets/speaker.py`; malformed input never kills the
/// resident extractor.
pub fn handle_request_line(embedder: &mut SpeakerEmbedder, line: &str) -> String {
    let parsed: std::result::Result<Value, _> = serde_json::from_str(line);
    let id = parsed
        .as_ref()
        .ok()
        .and_then(|value| value.get("id").cloned())
        .unwrap_or(Value::Null);
    let result = match parsed {
        Err(error) => Err(anyhow!("invalid request JSON: {error}")),
        Ok(request) => {
            let encoded = request.get("pcm").and_then(Value::as_str).unwrap_or("");
            decode_pcm(encoded).and_then(|samples| embedder.embed(&samples))
        }
    };
    let response = match result {
        Ok(output) => json!({
            "id": id,
            "embedding": output.embedding.iter().map(|v| rounded_f32(*v, 7)).collect::<Vec<_>>(),
            "ms": (output.elapsed_ms * 100.0).round() / 100.0,
        }),
        Err(error) => json!({"id": id, "error": error.to_string()}),
    };
    response.to_string()
}

pub mod worker {
    use std::io::{self, BufRead, BufWriter, Write};
    use std::path::Path;
    use std::time::Instant;

    use anyhow::{Context, Result};
    use serde_json::json;

    use super::{SpeakerEmbedder, handle_request_line};

    /// Run the resident stdin/stdout JSON-lines protocol used by LiveTrans for
    /// CAM++ embeddings. One line is emitted per request, strictly in order.
    pub fn run_worker(
        library: &Path,
        onnxruntime: &Path,
        model: &Path,
        threads: usize,
    ) -> Result<()> {
        let started = Instant::now();
        let mut embedder = SpeakerEmbedder::load(library, onnxruntime, model, threads)?;
        let ready = json!({
            "ready": true,
            "backend": "cpu",
            "dim": embedder.dimension(),
            "loadMs": started.elapsed().as_millis() as u64,
        });
        let mut stdout = BufWriter::new(io::stdout().lock());
        writeln!(stdout, "{ready}")?;
        stdout.flush()?;

        let stdin = io::stdin();
        for line in stdin.lock().lines() {
            let line = line.context("read speaker worker stdin")?;
            if line.trim().is_empty() {
                continue;
            }
            let response = handle_request_line(&mut embedder, line.trim());
            writeln!(stdout, "{response}")?;
            stdout.flush()?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn window_validation_matches_original_limits() {
        assert!(validate_window(&vec![0.0; MIN_WINDOW_SAMPLES]).is_ok());
        assert!(validate_window(&vec![0.0; MAX_WINDOW_SAMPLES]).is_ok());
        assert_eq!(
            validate_window(&vec![0.0; MIN_WINDOW_SAMPLES - 1])
                .unwrap_err()
                .to_string(),
            "window out of range"
        );
        assert_eq!(
            validate_window(&vec![0.0; MAX_WINDOW_SAMPLES + 1])
                .unwrap_err()
                .to_string(),
            "window out of range"
        );
        let mut samples = vec![0.0; MIN_WINDOW_SAMPLES];
        samples[100] = f32::NAN;
        assert_eq!(
            validate_window(&samples).unwrap_err().to_string(),
            "non-finite samples"
        );
        samples[100] = f32::INFINITY;
        assert_eq!(
            validate_window(&samples).unwrap_err().to_string(),
            "non-finite samples"
        );
    }

    #[test]
    fn normalization_rejects_empty_or_invalid_vectors() {
        assert_eq!(
            normalize_embedding(&[]).unwrap_err().to_string(),
            "empty embedding"
        );
        assert_eq!(
            normalize_embedding(&[0.0, 0.0]).unwrap_err().to_string(),
            "empty embedding"
        );
        assert_eq!(
            normalize_embedding(&[f32::NAN, 1.0])
                .unwrap_err()
                .to_string(),
            "empty embedding"
        );
        let normalized = normalize_embedding(&[3.0, 4.0]).unwrap();
        assert!((normalized[0] - 0.6).abs() < 1e-6);
        assert!((normalized[1] - 0.8).abs() < 1e-6);
        let norm = normalized
            .iter()
            .map(|v| f64::from(*v).powi(2))
            .sum::<f64>()
            .sqrt();
        assert!((norm - 1.0).abs() < 1e-6);
    }

    #[test]
    fn base64_float32_decoding_uses_little_endian_and_validates_shape() {
        use base64::Engine as _;
        let bytes: Vec<u8> = [0.25_f32, -1.5, 3.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let decoded = decode_pcm(&base64::engine::general_purpose::STANDARD.encode(bytes)).unwrap();
        assert_eq!(decoded, vec![0.25, -1.5, 3.0]);
        assert_eq!(
            decode_pcm("AA==").unwrap_err().to_string(),
            "pcm must be float32"
        );
        assert!(decode_pcm("not base64!").is_err());
    }
}
