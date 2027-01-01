//! In-memory conversion of the verified shared FP16 GGML Whisper snapshots to
//! CTranslate2's serialized model stream.
//!
//! The source file is opened read-only and is never modified. The returned
//! bytes are handed to `ct2rs::Whisper::from_owned_memory`; no temporary model cache
//! or second model directory is written.

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use anyhow::{Context, Result, anyhow, bail, ensure};
use serde::Deserialize;

const GGML_MAGIC: u32 = 0x6767_6d6c;
const CT2_MODEL_SPEC_MAGIC: u32 = 6;
const CT2_MODEL_SPEC_NAME: &str = "WhisperSpec";
const CT2_SPEC_VERSION: u32 = 3;

const BASE_LAYOUT_JSON: &str = include_str!("../../../../assets/cpu_model_layouts/base.json");
const TURBO_LAYOUT_JSON: &str =
    include_str!("../../../../assets/cpu_model_layouts/large-v3-turbo.json");
const BASE_CONFIG: &[u8] = include_bytes!("../../../../assets/cpu_model_layouts/base/config.json");
const BASE_TOKENIZER: &[u8] =
    include_bytes!("../../../../assets/cpu_model_layouts/base/tokenizer.json");
const BASE_VOCABULARY: &[u8] =
    include_bytes!("../../../../assets/cpu_model_layouts/base/vocabulary.txt");
const TURBO_CONFIG: &[u8] =
    include_bytes!("../../../../assets/cpu_model_layouts/large-v3-turbo/config.json");
const TURBO_TOKENIZER: &[u8] =
    include_bytes!("../../../../assets/cpu_model_layouts/large-v3-turbo/tokenizer.json");
const TURBO_VOCABULARY: &[u8] =
    include_bytes!("../../../../assets/cpu_model_layouts/large-v3-turbo/vocabulary.json");
const BASE_PREPROCESSOR: &str = r#"{
  "chunk_length": 30,
  "feature_extractor_type": "WhisperFeatureExtractor",
  "feature_size": 80,
  "hop_length": 160,
  "n_fft": 400,
  "n_samples": 480000,
  "nb_max_frames": 3000,
  "padding_side": "right",
  "padding_value": 0.0,
  "processor_class": "WhisperProcessor",
  "return_attention_mask": false,
  "sampling_rate": 16000
}"#;

#[derive(Debug, Deserialize)]
struct MemoryLayout {
    tensors: Vec<LayoutTensor>,
    aliases: Vec<[String; 2]>,
    #[serde(rename = "ggmlParams")]
    ggml_params: Vec<i32>,
}

#[derive(Debug, Deserialize)]
struct LayoutTensor {
    name: String,
    shape: Vec<u32>,
    #[serde(rename = "type")]
    ct2_type: u8,
    size: usize,
    scalar: Option<String>,
}

#[derive(Debug)]
struct GgmlTensor {
    offset: u64,
    size: usize,
    shape: Vec<usize>,
    fp32: bool,
}

#[derive(Debug)]
struct GgmlWeights {
    file: File,
    file_size: u64,
    params: [i32; 11],
    tensors: HashMap<String, GgmlTensor>,
}

impl GgmlWeights {
    fn open(path: &Path) -> Result<Self> {
        let mut file = File::open(path)
            .with_context(|| format!("failed to open shared GGML model {}", path.display()))?;
        let file_size = file.metadata()?.len();
        let mut cursor = 0_u64;

        let magic = read_u32_at(&mut file, &mut cursor)?;
        ensure!(
            magic == GGML_MAGIC,
            "not a Whisper GGML model (magic 0x{magic:08x})"
        );
        let mut params = [0_i32; 11];
        for value in &mut params {
            *value = read_i32_at(&mut file, &mut cursor)?;
        }
        ensure!(
            params[10] % 1000 == 1,
            "only the verified FP16 GGML model is supported (file type {})",
            params[10]
        );
        let n_mels = read_i32_at(&mut file, &mut cursor)?;
        let n_fft = read_i32_at(&mut file, &mut cursor)?;
        ensure!(
            n_mels == params[9] && n_fft > 0 && n_fft <= 1024,
            "invalid GGML mel layout ({n_mels} mels, {n_fft} FFT)"
        );
        let mel_bytes = 4_u64
            .checked_mul(n_mels as u64)
            .and_then(|v| v.checked_mul(n_fft as u64))
            .ok_or_else(|| anyhow!("GGML mel layout size overflow"))?;
        skip_exact(&mut file, &mut cursor, file_size, mel_bytes)?;
        let vocabulary_count = read_i32_at(&mut file, &mut cursor)?;
        ensure!(
            vocabulary_count >= 0,
            "negative GGML vocabulary count {vocabulary_count}"
        );
        for _ in 0..vocabulary_count {
            let length = read_i32_at(&mut file, &mut cursor)?;
            ensure!(length >= 0, "invalid GGML vocabulary entry length {length}");
            skip_exact(&mut file, &mut cursor, file_size, length as u64)?;
        }

        let mut tensors = HashMap::new();
        while cursor < file_size {
            let dims = read_i32_at(&mut file, &mut cursor)?;
            let name_length = read_i32_at(&mut file, &mut cursor)?;
            let kind = read_i32_at(&mut file, &mut cursor)?;
            ensure!(
                (1..=3).contains(&dims)
                    && name_length > 0
                    && name_length <= 256
                    && (0..=1).contains(&kind),
                "unsupported GGML tensor header at byte {cursor}"
            );
            let mut shape = Vec::with_capacity(dims as usize);
            for _ in 0..dims {
                let extent = read_i32_at(&mut file, &mut cursor)?;
                ensure!(extent > 0, "invalid GGML tensor dimension {extent}");
                shape.push(extent as usize);
            }
            shape.reverse();
            ensure!(
                cursor
                    .checked_add(name_length as u64)
                    .is_some_and(|end| end <= file_size),
                "truncated GGML tensor name"
            );
            let mut name_bytes = vec![0_u8; name_length as usize];
            file.read_exact(&mut name_bytes)?;
            cursor += name_length as u64;
            let name = std::str::from_utf8(&name_bytes)
                .context("GGML tensor name is not UTF-8")?
                .to_owned();
            let elements = shape.iter().try_fold(1_usize, |acc, value| {
                acc.checked_mul(*value)
                    .ok_or_else(|| anyhow!("GGML tensor size overflow"))
            })?;
            let size = elements
                .checked_mul(if kind == 0 { 4 } else { 2 })
                .ok_or_else(|| anyhow!("GGML tensor byte size overflow"))?;
            let end = cursor
                .checked_add(size as u64)
                .ok_or_else(|| anyhow!("GGML tensor offset overflow"))?;
            ensure!(
                end <= file_size && !tensors.contains_key(&name),
                "corrupt GGML tensor data for {name}"
            );
            tensors.insert(
                name,
                GgmlTensor {
                    offset: cursor,
                    size,
                    shape,
                    fp32: kind == 0,
                },
            );
            cursor = end;
        }
        ensure!(cursor == file_size, "unexpected trailing GGML bytes");
        Ok(Self {
            file,
            file_size,
            params,
            tensors,
        })
    }

    fn tensor(&self, name: &str) -> Result<&GgmlTensor> {
        self.tensors
            .get(name)
            .ok_or_else(|| anyhow!("GGML model is missing source tensor {name}"))
    }
}

fn read_u32_at(file: &mut File, cursor: &mut u64) -> Result<u32> {
    file.seek(SeekFrom::Start(*cursor))?;
    let mut bytes = [0_u8; 4];
    file.read_exact(&mut bytes)
        .context("truncated GGML header")?;
    *cursor += 4;
    Ok(u32::from_le_bytes(bytes))
}

fn read_i32_at(file: &mut File, cursor: &mut u64) -> Result<i32> {
    Ok(read_u32_at(file, cursor)? as i32)
}

fn skip_exact(file: &mut File, cursor: &mut u64, file_size: u64, amount: u64) -> Result<()> {
    let end = cursor
        .checked_add(amount)
        .ok_or_else(|| anyhow!("GGML header size overflow"))?;
    ensure!(end <= file_size, "truncated GGML header");
    file.seek(SeekFrom::Start(end))?;
    *cursor = end;
    Ok(())
}

/// Metadata and converted CT2 model bytes for one of the pinned shared models.
#[derive(Debug)]
pub struct SharedGgmlMaterialization {
    pub layout_name: &'static str,
    pub model_bin: Vec<u8>,
    pub config_json: &'static [u8],
    pub tokenizer_json: &'static [u8],
    pub vocabulary_name: &'static str,
    pub vocabulary_bytes: &'static [u8],
    pub preprocessor_json: &'static str,
    pub include_preprocessor_in_model_reader: bool,
    pub tensor_count: usize,
    pub copied_fp16_tensors: usize,
    pub converted_fp32_tensors: usize,
    pub synthesized_zero_tensors: usize,
}

impl SharedGgmlMaterialization {
    /// CTranslate2 model-reader files other than the serialized `model.bin`.
    pub fn model_metadata_files(&self) -> Vec<(&'static str, &'static [u8])> {
        let mut files = vec![
            ("config.json", self.config_json),
            ("tokenizer.json", self.tokenizer_json),
            (self.vocabulary_name, self.vocabulary_bytes),
        ];
        if self.include_preprocessor_in_model_reader {
            files.push((
                "preprocessor_config.json",
                self.preprocessor_json.as_bytes(),
            ));
        }
        files
    }
}

/// Opens a shared Base or large-v3-turbo GGML snapshot in read-only mode and
/// materializes a CT2 `WhisperSpec` model stream in RAM.
pub fn materialize_shared_ggml(path: impl AsRef<Path>) -> Result<SharedGgmlMaterialization> {
    let weights = GgmlWeights::open(path.as_ref())?;
    let base: MemoryLayout = serde_json::from_str(BASE_LAYOUT_JSON)?;
    let turbo: MemoryLayout = serde_json::from_str(TURBO_LAYOUT_JSON)?;
    if weights.params[..10] == base.ggml_params[..] {
        materialize_layout(&weights, &base, base_metadata())
    } else if weights.params[..10] == turbo.ggml_params[..] {
        materialize_layout(&weights, &turbo, turbo_metadata())
    } else {
        bail!(
            "shared GGML architecture {:?} does not match the pinned Base or large-v3-turbo CPU layout",
            &weights.params[..10]
        )
    }
}

struct EmbeddedMetadata {
    layout_name: &'static str,
    config_json: &'static [u8],
    tokenizer_json: &'static [u8],
    vocabulary_name: &'static str,
    vocabulary_bytes: &'static [u8],
    preprocessor_json: &'static str,
    include_preprocessor_in_model_reader: bool,
}

fn base_metadata() -> EmbeddedMetadata {
    EmbeddedMetadata {
        layout_name: "base",
        config_json: BASE_CONFIG,
        tokenizer_json: BASE_TOKENIZER,
        vocabulary_name: "vocabulary.txt",
        vocabulary_bytes: BASE_VOCABULARY,
        preprocessor_json: BASE_PREPROCESSOR,
        include_preprocessor_in_model_reader: false,
    }
}

fn turbo_metadata() -> EmbeddedMetadata {
    EmbeddedMetadata {
        layout_name: "large-v3-turbo",
        config_json: TURBO_CONFIG,
        tokenizer_json: TURBO_TOKENIZER,
        vocabulary_name: "vocabulary.json",
        vocabulary_bytes: TURBO_VOCABULARY,
        preprocessor_json: include_str!(
            "../../../../assets/cpu_model_layouts/large-v3-turbo/preprocessor_config.json"
        ),
        include_preprocessor_in_model_reader: true,
    }
}

fn materialize_layout(
    weights: &GgmlWeights,
    layout: &MemoryLayout,
    metadata: EmbeddedMetadata,
) -> Result<SharedGgmlMaterialization> {
    let estimated_size = layout
        .tensors
        .iter()
        // Include the packed name, rank, extents, type and byte count.
        // Growing the vector for the very last header can double its capacity.
        .try_fold(64_usize, |acc, item| {
            acc.checked_add(item.size)?
                .checked_add(9 + item.name.len() + 4 * item.shape.len())
        })
        .and_then(|size| {
            layout.aliases.iter().try_fold(size, |acc, [name, target]| {
                acc.checked_add(6 + name.len() + target.len())
            })
        })
        .ok_or_else(|| anyhow!("CT2 model stream size overflow"))?;
    let mut output = Vec::with_capacity(estimated_size);
    output.extend_from_slice(&CT2_MODEL_SPEC_MAGIC.to_le_bytes());
    push_packed_string(&mut output, CT2_MODEL_SPEC_NAME)?;
    output.extend_from_slice(&CT2_SPEC_VERSION.to_le_bytes());
    output.extend_from_slice(&(layout.tensors.len() as u32).to_le_bytes());
    let mut copied_fp16_tensors = 0_usize;
    let mut converted_fp32_tensors = 0_usize;
    let mut synthesized_zero_tensors = 0_usize;

    for item in &layout.tensors {
        ensure!(
            [1, 2, 4].contains(&item.ct2_type),
            "unsupported CT2 tensor type {} for {}",
            item.ct2_type,
            item.name
        );
        ensure!(
            item.shape.len() <= u8::MAX as usize,
            "CT2 tensor rank too high for {}",
            item.name
        );
        push_packed_string(&mut output, &item.name)?;
        output.push(item.shape.len() as u8);
        for extent in &item.shape {
            output.extend_from_slice(&extent.to_le_bytes());
        }
        output.extend_from_slice(&[item.ct2_type]);
        output.extend_from_slice(&(item.size as u32).to_le_bytes());

        if let Some(scalar) = &item.scalar {
            let decoded = decode_hex(scalar)?;
            ensure!(
                decoded.len() == item.size,
                "scalar size mismatch for {}",
                item.name
            );
            output.extend_from_slice(&decoded);
            continue;
        }
        ensure!(
            item.ct2_type == 4,
            "expected unchanged FP16 weight storage for {}",
            item.name
        );
        let parts = source_parts(&item.name)?;
        let start_length = output.len();
        let single_source = parts.len() == 1;
        for source in parts {
            match source {
                None => {
                    let zero_count = weights.params[2];
                    ensure!(
                        zero_count >= 0,
                        "invalid GGML head dimension {}",
                        zero_count
                    );
                    output.resize(output.len() + 2 * zero_count as usize, 0);
                    synthesized_zero_tensors += 1;
                }
                Some(source_name) => {
                    let source_tensor = weights.tensor(&source_name)?;
                    if single_source {
                        let expected_elements = item
                            .shape
                            .iter()
                            .try_fold(1_usize, |acc, value| acc.checked_mul(*value as usize))
                            .ok_or_else(|| anyhow!("CT2 tensor size overflow for {}", item.name))?;
                        let actual_elements = source_tensor
                            .shape
                            .iter()
                            .try_fold(1_usize, |acc, value| acc.checked_mul(*value))
                            .ok_or_else(|| {
                                anyhow!("GGML tensor size overflow for {source_name}")
                            })?;
                        ensure!(
                            expected_elements == actual_elements,
                            "tensor dimensions do not match: {}",
                            item.name
                        );
                    }
                    append_source_tensor(weights, source_tensor, &mut output)?;
                    if source_tensor.fp32 {
                        converted_fp32_tensors += 1;
                    } else {
                        copied_fp16_tensors += 1;
                    }
                }
            }
        }
        ensure!(
            output.len() - start_length == item.size,
            "tensor byte count mismatch for {}: expected {}, got {}",
            item.name,
            item.size,
            output.len() - start_length
        );
    }
    output.extend_from_slice(&(layout.aliases.len() as u32).to_le_bytes());
    for [alias, target] in &layout.aliases {
        push_packed_string(&mut output, alias)?;
        push_packed_string(&mut output, target)?;
    }
    Ok(SharedGgmlMaterialization {
        layout_name: metadata.layout_name,
        model_bin: output,
        config_json: metadata.config_json,
        tokenizer_json: metadata.tokenizer_json,
        vocabulary_name: metadata.vocabulary_name,
        vocabulary_bytes: metadata.vocabulary_bytes,
        preprocessor_json: metadata.preprocessor_json,
        include_preprocessor_in_model_reader: metadata.include_preprocessor_in_model_reader,
        tensor_count: layout.tensors.len(),
        copied_fp16_tensors,
        converted_fp32_tensors,
        synthesized_zero_tensors,
    })
}

fn append_source_tensor(
    weights: &GgmlWeights,
    tensor: &GgmlTensor,
    output: &mut Vec<u8>,
) -> Result<()> {
    let end = tensor
        .offset
        .checked_add(tensor.size as u64)
        .ok_or_else(|| anyhow!("GGML tensor range overflow"))?;
    ensure!(
        end <= weights.file_size,
        "GGML tensor extends past file end"
    );
    let mut file = weights.file.try_clone()?;
    file.seek(SeekFrom::Start(tensor.offset))?;
    if !tensor.fp32 {
        let old_len = output.len();
        output.resize(old_len + tensor.size, 0);
        file.read_exact(&mut output[old_len..])?;
        return Ok(());
    }
    ensure!(
        tensor.size.is_multiple_of(4),
        "invalid FP32 GGML tensor size"
    );
    let mut remaining = tensor.size / 4;
    let mut buffer = vec![0_u8; 16 * 1024];
    while remaining > 0 {
        let count = remaining.min(buffer.len() / 4);
        let bytes = &mut buffer[..count * 4];
        file.read_exact(bytes)?;
        for value in bytes.as_chunks::<4>().0 {
            let number = f32::from_le_bytes(*value);
            output.extend_from_slice(&half::f16::from_f32(number).to_le_bytes());
        }
        remaining -= count;
    }
    Ok(())
}

fn push_packed_string(output: &mut Vec<u8>, value: &str) -> Result<()> {
    let raw_length = value.len() + 1;
    ensure!(
        raw_length <= u16::MAX as usize,
        "packed string is too long for CT2"
    );
    output.extend_from_slice(&(raw_length as u16).to_le_bytes());
    output.extend_from_slice(value.as_bytes());
    output.push(0);
    Ok(())
}

fn decode_hex(value: &str) -> Result<Vec<u8>> {
    ensure!(value.len().is_multiple_of(2), "odd-length scalar hex value");
    let mut output = Vec::with_capacity(value.len() / 2);
    for pair in value.as_bytes().as_chunks::<2>().0 {
        let high = (pair[0] as char)
            .to_digit(16)
            .ok_or_else(|| anyhow!("invalid scalar hex digit"))?;
        let low = (pair[1] as char)
            .to_digit(16)
            .ok_or_else(|| anyhow!("invalid scalar hex digit"))?;
        output.push(((high << 4) | low) as u8);
    }
    Ok(output)
}

/// Maps a CT2 Whisper tensor name to the corresponding source GGML tensor
/// name(s). `None` is the deliberately absent Whisper key-projection bias.
fn source_parts(name: &str) -> Result<Vec<Option<String>>> {
    let special = match name {
        "decoder/embeddings/weight" => Some("decoder.token_embedding.weight"),
        "decoder/position_encodings/encodings" => Some("decoder.positional_embedding"),
        "encoder/position_encodings/encodings" => Some("encoder.positional_embedding"),
        _ => None,
    };
    if let Some(source) = special {
        return Ok(vec![Some(source.to_owned())]);
    }
    if let Some(source) = conv_source(name)? {
        return Ok(vec![Some(source)]);
    }
    if let Some(source) = layer_norm_output(name) {
        return Ok(vec![Some(source)]);
    }

    let parts: Vec<_> = name.split('/').collect();
    if parts.len() != 5 {
        bail!("unknown CT2 tensor: {name}");
    }
    let (system, layer_part, group, linear, suffix) =
        (parts[0], parts[1], parts[2], parts[3], parts[4]);
    if !matches!(system, "encoder" | "decoder") {
        bail!("unknown CT2 tensor: {name}");
    }
    let layer = layer_part
        .strip_prefix("layer_")
        .and_then(|digits| digits.parse::<usize>().ok())
        .ok_or_else(|| anyhow!("unknown CT2 tensor: {name}"))?;
    if !matches!(group, "self_attention" | "attention" | "ffn")
        || !matches!(linear, "layer_norm" | "linear_0" | "linear_1" | "linear_2")
        || !matches!(suffix, "weight" | "bias" | "gamma" | "beta")
    {
        bail!("unknown CT2 tensor: {name}");
    }
    let prefix = format!("{system}.blocks.{layer}.");
    let mapped_suffix = match suffix {
        "gamma" => "weight",
        "beta" => "bias",
        other => other,
    };
    let mapped_group = match group {
        "self_attention" => "attn",
        "attention" => "cross_attn",
        _ => "mlp",
    };
    if linear == "layer_norm" {
        return Ok(vec![Some(format!(
            "{prefix}{mapped_group}_ln.{mapped_suffix}"
        ))]);
    }
    let index = linear
        .as_bytes()
        .last()
        .and_then(|byte| (*byte as char).to_digit(10))
        .ok_or_else(|| anyhow!("unknown CT2 tensor: {name}"))?;
    if mapped_group == "mlp" {
        return Ok(vec![Some(format!(
            "{prefix}mlp.{}.{mapped_suffix}",
            index * 2
        ))]);
    }
    let projections: &[&str] = if mapped_group == "attn" {
        if index == 0 {
            &["query", "key", "value"]
        } else {
            &["out"]
        }
    } else if index == 0 {
        &["query"]
    } else if index == 1 {
        &["key", "value"]
    } else {
        &["out"]
    };
    Ok(projections
        .iter()
        .map(|projection| {
            if *projection == "key" && mapped_suffix == "bias" {
                None
            } else {
                Some(format!(
                    "{prefix}{mapped_group}.{projection}.{mapped_suffix}"
                ))
            }
        })
        .collect())
}

fn conv_source(name: &str) -> Result<Option<String>> {
    let parts: Vec<_> = name.split('/').collect();
    if parts.len() == 3
        && matches!(parts[0], "encoder" | "decoder")
        && matches!(parts[1], "conv1" | "conv2")
        && matches!(parts[2], "weight" | "bias")
    {
        return Ok(Some(format!("{}.{}.{}", parts[0], parts[1], parts[2])));
    }
    Ok(None)
}

fn layer_norm_output(name: &str) -> Option<String> {
    let (system, suffix) = match name {
        "encoder/layer_norm/gamma" => ("encoder", "ln_post.weight"),
        "encoder/layer_norm/beta" => ("encoder", "ln_post.bias"),
        "decoder/layer_norm/gamma" => ("decoder", "ln.weight"),
        "decoder/layer_norm/beta" => ("decoder", "ln.bias"),
        _ => return None,
    };
    Some(format!("{system}.{suffix}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn write_ggml(
        params: [i32; 11],
        tensors: &[(&str, Vec<i32>, i32, Vec<u8>)],
    ) -> std::path::PathBuf {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&GGML_MAGIC.to_le_bytes());
        for value in params {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        bytes.extend_from_slice(&params[9].to_le_bytes());
        bytes.extend_from_slice(&(512_i32).to_le_bytes());
        bytes.resize(bytes.len() + 4 * params[9] as usize * 512, 0);
        bytes.extend_from_slice(&0_i32.to_le_bytes()); // zero vocabulary entries
        for (name, dims, kind, data) in tensors {
            bytes.extend_from_slice(&(dims.len() as i32).to_le_bytes());
            bytes.extend_from_slice(&(name.len() as i32).to_le_bytes());
            bytes.extend_from_slice(&kind.to_le_bytes());
            for dim in dims {
                bytes.extend_from_slice(&dim.to_le_bytes());
            }
            bytes.extend_from_slice(name.as_bytes());
            bytes.extend_from_slice(data);
        }
        let path = std::env::temp_dir().join(format!(
            "livetrans-ggml-memory-test-{}-{:?}.bin",
            std::process::id(),
            std::thread::current().id()
        ));
        let mut file = File::create(&path).unwrap();
        file.write_all(&bytes).unwrap();
        path
    }

    #[test]
    fn maps_ct2_names_to_verified_ggml_sources() {
        assert_eq!(
            source_parts("decoder/embeddings/weight").unwrap(),
            vec![Some("decoder.token_embedding.weight".to_owned())]
        );
        assert_eq!(
            source_parts("encoder/conv1/weight").unwrap(),
            vec![Some("encoder.conv1.weight".to_owned())]
        );
        assert_eq!(
            source_parts("encoder/layer_norm/gamma").unwrap(),
            vec![Some("encoder.ln_post.weight".to_owned())]
        );
        assert_eq!(
            source_parts("decoder/layer_2/self_attention/linear_0/weight").unwrap(),
            vec![
                Some("decoder.blocks.2.attn.query.weight".to_owned()),
                Some("decoder.blocks.2.attn.key.weight".to_owned()),
                Some("decoder.blocks.2.attn.value.weight".to_owned()),
            ]
        );
        assert_eq!(
            source_parts("encoder/layer_1/self_attention/linear_0/bias").unwrap(),
            vec![
                Some("encoder.blocks.1.attn.query.bias".to_owned()),
                None,
                Some("encoder.blocks.1.attn.value.bias".to_owned()),
            ]
        );
        assert_eq!(
            source_parts("decoder/layer_0/ffn/linear_1/gamma").unwrap(),
            vec![Some("decoder.blocks.0.mlp.2.weight".to_owned())]
        );
        assert!(source_parts("unknown/tensor").is_err());
    }

    #[test]
    fn serializes_a_tiny_fp16_model_without_writing_a_cache() {
        let params = [7, 2, 2, 1, 1, 2, 2, 1, 1, 2, 1];
        let half_data: Vec<u8> = [1.0_f32, -2.0, 0.5, 3.0]
            .into_iter()
            .flat_map(|value| half::f16::from_f32(value).to_le_bytes())
            .collect();
        let path = write_ggml(
            params,
            &[("encoder.conv1.weight", vec![2, 2], 1, half_data.clone())],
        );
        let layout: MemoryLayout = serde_json::from_str(
            r#"{
            "tensors":[
                {"name":"encoder/conv1/weight","shape":[2,2],"type":4,"size":8,"scalar":null},
                {"name":"encoder/act","shape":[],"type":1,"size":1,"scalar":"03"}
            ],
            "aliases":[["decoder/projection/weight","decoder/embeddings/weight"]],
            "ggmlParams":[7,2,2,1,1,2,2,1,1,2]
        }"#,
        )
        .unwrap();
        let weights = GgmlWeights::open(&path).unwrap();
        let materialized = materialize_layout(&weights, &layout, base_metadata()).unwrap();
        let out = &materialized.model_bin;
        assert_eq!(&out[0..4], &6_u32.to_le_bytes());
        assert_eq!(&out[4..6], &12_u16.to_le_bytes());
        assert!(out[6..17] == *b"WhisperSpec");
        assert_eq!(out[17], 0);
        assert!(out.windows(8).any(|window| window == half_data.as_slice()));
        assert_eq!(materialized.tensor_count, 2);
        assert_eq!(materialized.copied_fp16_tensors, 1);
        assert_eq!(materialized.converted_fp32_tensors, 0);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn converts_fp32_source_values_to_fp16() {
        let params = [7, 2, 2, 1, 1, 2, 2, 1, 1, 2, 1];
        let values = [1.0_f32, -2.0, 0.5, 3.0];
        let f32_data: Vec<u8> = values
            .into_iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let path = write_ggml(
            params,
            &[("decoder.positional_embedding", vec![2, 2], 0, f32_data)],
        );
        let layout: MemoryLayout = serde_json::from_str(r#"{
            "tensors":[{"name":"decoder/position_encodings/encodings","shape":[2,2],"type":4,"size":8,"scalar":null}],
            "aliases":[],"ggmlParams":[7,2,2,1,1,2,2,1,1,2]
        }"#).unwrap();
        let weights = GgmlWeights::open(&path).unwrap();
        let materialized = materialize_layout(&weights, &layout, base_metadata()).unwrap();
        let expected: Vec<u8> = values
            .into_iter()
            .flat_map(|value| half::f16::from_f32(value).to_le_bytes())
            .collect();
        assert!(
            materialized
                .model_bin
                .windows(expected.len())
                .any(|window| window == expected.as_slice())
        );
        assert_eq!(materialized.copied_fp16_tensors, 0);
        assert_eq!(materialized.converted_fp32_tensors, 1);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn synthesizes_zero_key_bias_for_projection_group() {
        let params = [7, 2, 2, 1, 1, 2, 2, 1, 1, 2, 1];
        let query: Vec<u8> = [1.0_f32, 2.0]
            .into_iter()
            .flat_map(|value| half::f16::from_f32(value).to_le_bytes())
            .collect();
        let value: Vec<u8> = [3.0_f32, 4.0]
            .into_iter()
            .flat_map(|value| half::f16::from_f32(value).to_le_bytes())
            .collect();
        let path = write_ggml(
            params,
            &[
                (
                    "encoder.blocks.0.attn.query.bias",
                    vec![2],
                    1,
                    query.clone(),
                ),
                (
                    "encoder.blocks.0.attn.value.bias",
                    vec![2],
                    1,
                    value.clone(),
                ),
            ],
        );
        let layout: MemoryLayout = serde_json::from_str(r#"{
            "tensors":[{"name":"encoder/layer_0/self_attention/linear_0/bias","shape":[6],"type":4,"size":12,"scalar":null}],
            "aliases":[],"ggmlParams":[7,2,2,1,1,2,2,1,1,2]
        }"#).unwrap();
        let weights = GgmlWeights::open(&path).unwrap();
        let materialized = materialize_layout(&weights, &layout, base_metadata()).unwrap();
        let mut expected = query;
        expected.extend_from_slice(&[0_u8; 4]);
        expected.extend_from_slice(&value);
        assert!(
            materialized
                .model_bin
                .windows(expected.len())
                .any(|window| window == expected.as_slice())
        );
        assert_eq!(materialized.copied_fp16_tensors, 2);
        assert_eq!(materialized.synthesized_zero_tensors, 1);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn rejects_invalid_ggml_magic_and_truncated_tail() {
        let path = write_ggml([7, 2, 2, 1, 1, 2, 2, 1, 1, 2, 1], &[]);
        let mut bytes = std::fs::read(&path).unwrap();
        bytes[0..4].copy_from_slice(&0_u32.to_le_bytes());
        std::fs::write(&path, &bytes).unwrap();
        let error = GgmlWeights::open(&path).unwrap_err().to_string();
        assert!(error.contains("not a Whisper GGML"), "{error}");
        bytes[0..4].copy_from_slice(&GGML_MAGIC.to_le_bytes());
        bytes.pop();
        std::fs::write(&path, &bytes).unwrap();
        assert!(GgmlWeights::open(&path).is_err());
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn rejects_non_fp16_or_unknown_architecture() {
        let path = write_ggml([7, 2, 2, 1, 1, 2, 2, 1, 1, 2, 2], &[]);
        let error = GgmlWeights::open(&path).unwrap_err().to_string();
        assert!(error.contains("FP16"), "{error}");
        let _ = std::fs::remove_file(&path);
        let path = write_ggml([1, 2, 2, 1, 1, 2, 2, 1, 1, 2, 1], &[]);
        let error = materialize_shared_ggml(&path).unwrap_err().to_string();
        assert!(error.contains("does not match"), "{error}");
        let _ = std::fs::remove_file(path);
    }
}
