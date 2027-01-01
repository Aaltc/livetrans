// whisper.rs
//
// Copyright (c) 2023-2024 Junpei Kawamoto
//
// This software is released under the MIT License.
//
// http://opensource.org/licenses/mit-license.php

//! This module provides a speach transcriber.

use std::fmt::{Debug, Formatter};
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

use anyhow::{anyhow, Result};
mod window;

use mel_spec::mel::mel;
use ndarray::{Array2, Array3};
use serde::{Deserialize, Serialize};

pub use super::sys::WhisperOptions;
use super::tokenizers::hf;
use super::{sys, Config, Tokenizer};

/// Represents a transcribed word with detailed timing and probability.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Word {
    /// The transcribed word text.
    pub word: String,
    /// Start time in seconds relative to the audio start.
    pub start: f32,
    /// End time in seconds relative to the audio start.
    pub end: f32,
    /// Confidence probability score bounded between 0.0 and 1.0.
    pub probability: f32,
}

/// Represents a transcribed audio segment with start/end timestamps and word-level information.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Segment {
    /// Segment ID.
    pub id: usize,
    /// Text content of the segment.
    pub text: String,
    /// Start time in seconds relative to the audio start.
    pub start: f32,
    /// End time in seconds relative to the audio start.
    pub end: f32,
    /// Word-level alignment information.
    pub words: Option<Vec<Word>>,
    /// Mean per-token log probability for the selected hypothesis.
    ///
    /// CTranslate2 returns the hypothesis score normalized by
    /// `token_count^length_penalty`; LiveTrans converts it back to the mean
    /// token log probability used by the original Whisper confidence gates.
    pub avg_log_probability: Option<f32>,
    /// Probability of the no-speech token from CTranslate2's first decoder
    /// step, when requested.
    pub no_speech_probability: Option<f32>,
}

/// Decoder settings for one alternative on the existing encoder output.
type Alternate<'a> = (&'a WhisperOptions, Option<&'a str>);

/// Optional second decode for one utterance. Callbacks see text and confidence
/// before alignment. Only the selected token sequence is aligned.
pub struct WhisperReview<'a> {
    pub timestamps: bool,
    pub alternate: &'a dyn Fn(&Segment) -> Option<Alternate<'a>>,
    pub prefer_alternate: &'a dyn Fn(&Segment, &Segment) -> bool,
}

const PREPROCESSOR_CONFIG_FILE: &str = "preprocessor_config.json";

/// A speach transcriber using the Whisper speech recognition model published by OpenAI.
///
/// # Example
/// ```no_run
/// use ct2rs::Whisper;
///
/// # fn main() -> anyhow::Result<()>{
/// let whisper = Whisper::new("/path/to/model", Default::default())?;
///
/// let sampling_rate = whisper.sampling_rate();
/// // Sample the source audio at the sampling rates shown above.
/// // Each sample must be normalized to the range [-1, 1].
/// let samples = vec![];
///
/// let res = whisper.generate(&samples, None, false, &Default::default())?;
/// for r in res {
///     println!("{}", r);
/// }
/// # Ok(())
/// # }
/// ```
pub struct Whisper {
    whisper: sys::Whisper,
    tokenizer: hf::Tokenizer,
    config: PreprocessorConfig,
}

impl Whisper {
    /// Initializes the transcriber.
    ///
    /// # Arguments
    /// * `path` - A path to the directory containing the language model to be loaded.
    /// * `config` - A [`Config`] structure that specifies various settings
    ///   and configurations for the `Whisper`.
    ///
    /// # Returns
    /// Returns a `Result` that, if successful, contains the initialized `Whisper`. If an error
    /// occurs during initialization, the function will return an error wrapped in the `Result`.
    pub fn new<T: AsRef<Path>>(model_path: T, config: Config) -> Result<Self> {
        Ok(Self {
            whisper: sys::Whisper::new(&model_path, config)?,
            tokenizer: hf::Tokenizer::new(&model_path)?,
            config: PreprocessorConfig::read(model_path.as_ref().join(PREPROCESSOR_CONFIG_FILE))?,
        })
    }

    /// Initializes the transcriber from files already held in memory.
    ///
    /// `model_files` are the CTranslate2 model directory files (at least
    /// `model.bin` and `config.json`). `tokenizer_json` and
    /// `preprocessor_json` are the Hugging Face tokenizer and Whisper feature
    /// extractor configurations. LiveTrans adds this constructor to ct2rs
    /// 0.12.0 so converted shared GGML weights never need a temporary model
    /// directory on disk.
    pub fn from_memory(
        model_files: &[(&str, &[u8])],
        tokenizer_json: &[u8],
        preprocessor_json: &str,
        config: Config,
    ) -> Result<Self> {
        let mut reader = sys::ModelMemoryReader::new("livetrans-in-memory-whisper")?;
        for (name, content) in model_files {
            reader.register_file(name, content);
        }
        Self::from_reader(reader, tokenizer_json, preprocessor_json, config)
    }

    /// LiveTrans: release the serialized weights as soon as CT2's reader
    /// has copied them, before loading and quantizing the model.
    pub fn from_owned_memory(
        model_bin: Vec<u8>,
        metadata: &[(&str, &[u8])],
        tokenizer_json: &[u8],
        preprocessor_json: &str,
        config: Config,
    ) -> Result<Self> {
        let mut reader = sys::ModelMemoryReader::new("livetrans-in-memory-whisper")?;
        reader.register_file("model.bin", &model_bin);
        drop(model_bin);
        for (name, content) in metadata {
            reader.register_file(name, content);
        }
        Self::from_reader(reader, tokenizer_json, preprocessor_json, config)
    }

    fn from_reader(
        mut reader: sys::ModelMemoryReader,
        tokenizer_json: &[u8],
        preprocessor_json: &str,
        config: Config,
    ) -> Result<Self> {
        Ok(Self {
            whisper: sys::Whisper::new_from_memory(&mut reader, config)?,
            tokenizer: hf::Tokenizer::from_bytes(tokenizer_json)?,
            config: PreprocessorConfig::from_json(preprocessor_json)?,
        })
    }

    /// Transcribe the given samples.
    ///
    /// # Arguments
    /// * `samples` - Samples of the source audio. They must be sampled at the sampling rate
    ///   returned by [`sampling_rate`][Whisper::sampling_rate] method and normalized to the range
    ///   `[-1, 1]`. If the samples are longer than the maximum number of samples returned by
    ///   [`n_samples`][Whisper::n_samples] method, they will be processed in segments.
    /// * `language` - An optional language setting. It transcribes assuming the specified language.
    ///   If `None`, it uses Whisper's language detection.
    /// * `timestamp` - If `true`, the output will include timestamps.
    /// * `options` - Settings.
    ///
    /// # Returns
    /// Returns the first transcription for each audio chunk, or an error if transcription fails.
    /// Use [`generate_hypotheses`][Self::generate_hypotheses] to retrieve all candidates.
    pub fn generate(
        &self,
        samples: &[f32],
        language: Option<&str>,
        timestamp: bool,
        options: &WhisperOptions,
    ) -> Result<Vec<String>> {
        decode_first(
            self.generate_raw(samples, language, timestamp, options)?,
            |seq| self.tokenizer.decode(seq),
        )
    }

    /// Transcribe samples and return all hypotheses for each audio chunk.
    ///
    /// Arguments have the same meaning as in [`generate`][Self::generate]. The outer vector
    /// follows audio chunk order; each inner vector contains that chunk's decoded hypotheses
    /// in model order. Empty input returns an empty vector. Scores are not returned.
    pub fn generate_hypotheses(
        &self,
        samples: &[f32],
        language: Option<&str>,
        timestamp: bool,
        options: &WhisperOptions,
    ) -> Result<Vec<Vec<String>>> {
        decode_hypotheses(
            self.generate_raw(samples, language, timestamp, options)?,
            |seq| self.tokenizer.decode(seq),
        )
    }

    fn generate_raw(
        &self,
        samples: &[f32],
        language: Option<&str>,
        timestamp: bool,
        options: &WhisperOptions,
    ) -> Result<Vec<sys::WhisperGenerationResult>> {
        let (mut mel_spectrogram, num_chunks) = self.generate_mel_spectrogram(samples)?;
        if num_chunks == 0 {
            return Ok(Vec::new());
        }

        let shape = mel_spectrogram.shape().to_vec();
        let storage_view = sys::StorageView::new(
            &shape,
            mel_spectrogram.as_slice_mut().unwrap(),
            Default::default(),
        )?;

        let lang_token = self.detect_language_token(&storage_view, language)?;

        let prompt = self.generate_prompt(&lang_token, timestamp);

        self.whisper
            .generate(&storage_view, &vec![prompt; num_chunks], options)
    }

    /// Generate transcription segments for the given samples with detailed word-level and segment-level timelines.
    ///
    /// # Arguments
    /// * `samples` - Samples of the source audio. They must be sampled at the sampling rate
    ///   returned by [`sampling_rate`][Whisper::sampling_rate] method and normalized to the range
    ///   `[-1, 1]`. If the samples are longer than the maximum number of samples returned by
    ///   [`n_samples`][Whisper::n_samples] method, they will be processed in segments.
    /// * `language` - An optional language setting. It generates segments assuming the specified language.
    ///   If `None`, it uses Whisper's language detection.
    /// * `options` - Settings.
    ///
    /// # Returns
    /// Returns a `Result` containing a vector of transcribed `Segment`s if successful,
    /// or an error if the segment generation fails.
    pub fn generate_segments(
        &self,
        samples: &[f32],
        language: Option<&str>,
        options: &WhisperOptions,
    ) -> Result<Vec<Segment>> {
        self.generate_segments_with_frames(
            samples,
            language,
            options,
            self.config.nb_max_frames,
            true,
        )
    }

    /// LiveTrans: choose the trailing feature padding and timestamp prompt
    /// for a short utterance. DTW alignment runs with either prompt.
    /// CTranslate2 accepts shorter encoder inputs. Alignment must use the same
    /// number of frames, and the requested size must never truncate the audio.
    pub fn generate_segments_with_frames(
        &self,
        samples: &[f32],
        language: Option<&str>,
        options: &WhisperOptions,
        frames: usize,
        timestamps: bool,
    ) -> Result<Vec<Segment>> {
        self.generate_segments_with_frames_and_initial_prompt(
            samples,
            language,
            options,
            frames,
            timestamps,
            None,
        )
    }

    /// Generate segments with a `previous_tokens` prompt after
    /// `<|startofprev|>` and before `<|startoftranscript|>`. This mirrors
    /// faster-whisper's `initial_prompt` placement: the prompt is context for
    /// the decoder, not output text, and CTranslate2 excludes it from the
    /// generated sequences used for alignment below.
    pub fn generate_segments_with_frames_and_initial_prompt(
        &self,
        samples: &[f32],
        language: Option<&str>,
        options: &WhisperOptions,
        frames: usize,
        timestamps: bool,
        initial_prompt: Option<&str>,
    ) -> Result<Vec<Segment>> {
        self.decode_window(samples, language, options, frames, timestamps, initial_prompt, true, None)
    }

    /// Provisional text for a single VAD window. Use the observed PCM extent
    /// until the endpoint pass computes word-level DTW alignment.
    pub fn generate_draft(
        &self,
        samples: &[f32],
        language: Option<&str>,
        options: &WhisperOptions,
        frames: usize,
        timestamps: bool,
        initial_prompt: Option<&str>,
    ) -> Result<Vec<Segment>> {
        if samples.len() > self.config.n_samples || self.config.sampling_rate == 0 {
            return Err(anyhow!("invalid Whisper draft window"));
        }
        self.decode_window(samples, language, options, frames, timestamps, initial_prompt, false, None)
    }

    /// Reuse the encoder and run at most one extra decoder pass on a single
    /// gated window, without changing subsequent utterances.
    pub fn generate_reviewed(
        &self,
        samples: &[f32],
        language: Option<&str>,
        options: &WhisperOptions,
        frames: usize,
        initial_prompt: Option<&str>,
        review: WhisperReview<'_>,
    ) -> Result<Vec<Segment>> {
        if samples.len() > self.config.n_samples {
            return Err(anyhow!("expected one Whisper review window"));
        }
        self.decode_window(samples, language, options, frames, review.timestamps, initial_prompt, true, Some(review))
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_window(
        &self,
        samples: &[f32],
        language: Option<&str>,
        options: &WhisperOptions,
        frames: usize,
        timestamps: bool,
        initial_prompt: Option<&str>,
        align_words: bool,
        review: Option<WhisperReview<'_>>,
    ) -> Result<Vec<Segment>> {
        if self.config.hop_length == 0 {
            return Err(anyhow!("invalid Whisper hop length"));
        }
        let required = samples
            .len()
            .min(self.config.n_samples)
            .div_ceil(self.config.hop_length);
        if frames < 2 || frames < required || frames > self.config.nb_max_frames || frames % 2 != 0
        {
            return Err(anyhow!(
                "invalid Whisper frame count {frames} for {required} input frames"
            ));
        }
        let (mut mel_spectrogram, num_chunks) = self.mel_with_frames(samples, frames)?;
        if num_chunks == 0 {
            return Ok(Vec::new());
        }

        let shape = mel_spectrogram.shape().to_vec();
        let storage_view = sys::StorageView::new(
            &shape,
            mel_spectrogram.as_slice_mut().unwrap(),
            Default::default(),
        )?;

        let lang_token = self.detect_language_token(&storage_view, language)?;

        // Pass features through the encoder network to get encoder outputs
        let encoder_output = self.whisper.encode(&storage_view, false)?;

        let generate = |options: &WhisperOptions, initial_prompt: Option<&str>| -> Result<Vec<sys::WhisperGenerationResult>> {
            let mut generation_prompt: Vec<String> = self
                .generate_prompt(&lang_token, timestamps)
                .into_iter()
                .map(str::to_owned)
                .collect();
            if let Some(initial_prompt) = initial_prompt {
                let mut previous_tokens = self
                    .tokenizer
                    .encode_without_special_tokens(&format!(" {}", initial_prompt.trim()))?;
                let max_previous = (options.max_length / 2).saturating_sub(1);
                if max_previous > 0 && previous_tokens.len() > max_previous {
                    previous_tokens = previous_tokens.split_off(previous_tokens.len() - max_previous);
                }
                let mut prompted = Vec::with_capacity(previous_tokens.len() + generation_prompt.len() + 1);
                prompted.push("<|startofprev|>".to_owned());
                prompted.extend(previous_tokens);
                prompted.extend(generation_prompt);
                generation_prompt = prompted;
            }
            // Confidence gates are part of the original worker's contract. Ask
            // CTranslate2 for both values without mutating the caller's options.
            let mut scoring_options = options.clone();
            if frames < self.config.nb_max_frames {
                if self.config.sampling_rate == 0 {
                    return Err(anyhow!("invalid Whisper sampling rate"));
                }
                scoring_options.max_length = window::max_length(
                    samples.len(),
                    self.config.sampling_rate,
                    generation_prompt.len(),
                    options.max_length,
                );
            }
            scoring_options.return_scores = true;
            scoring_options.return_no_speech_prob = true;
            self.whisper.generate(
                &encoder_output,
                &vec![generation_prompt; num_chunks],
                &scoring_options,
            )
        };
        let mut gen_results = generate(options, initial_prompt)?;
        let mut length_penalty = options.length_penalty;

        let decode = |id, res: &sys::WhisperGenerationResult, start, end, words, penalty| -> Result<Segment> {
            let tokens = &res.sequences[0];
            let clean_tokens: Vec<String> = tokens
                .iter()
                .filter(|t| !is_special_token(t))
                .cloned()
                .collect();
            let chunk_text = self.tokenizer.decode(clean_tokens)?.trim().to_string();

            let avg_log_probability = res.scores.first().and_then(|score| {
                average_token_log_probability(
                    *score,
                    res.sequences_ids.first().map_or(0, Vec::len),
                    penalty,
                )
            });
            let no_speech_probability = res.no_speech_prob.is_finite().then_some(res.no_speech_prob);

            Ok(Segment {
                id, text: chunk_text, start, end, words, avg_log_probability, no_speech_probability,
            })
        };
        if !align_words {
            let result = gen_results.first().ok_or_else(|| anyhow!("missing draft result"))?;
            let duration = samples.len() as f32 / self.config.sampling_rate as f32;
            return Ok(vec![decode(0, result, 0.0, duration, None, length_penalty)?]);
        }

        if let Some(review) = review {
            let candidate = |results: &[sys::WhisperGenerationResult], penalty| {
                let result = results.first().ok_or_else(|| anyhow!("missing review result"))?;
                decode(0, result, 0.0, 0.0, None, penalty)
            };
            let first = candidate(&gen_results, length_penalty)?;
            if let Some((other, prompt)) = (review.alternate)(&first) {
                let alternate = generate(other, prompt)?;
                // Undo the length normalization of the beam that produced
                // each score, both here and on the final aligned segment.
                let second = candidate(&alternate, other.length_penalty)?;
                if (review.prefer_alternate)(&first, &second) {
                    length_penalty = other.length_penalty;
                    gen_results = alternate;
                }
            }
        }

        // CT2 alignment appends its own no-timestamps token.
        let prompt = self.generate_prompt(&lang_token, true);
        let start_seq: Vec<usize> = prompt
            .iter()
            .map(|t| {
                self.tokenizer
                    .token_to_id(t)
                    .map(|id| id as usize)
                    .unwrap_or(0)
            })
            .collect();

        let num_frames = vec![frames; num_chunks];
        let text_tokens: Vec<Vec<usize>> = gen_results
            .iter()
            .map(|res| res.sequences_ids[0].clone())
            .collect();

        // Run DTW alignments on the encoder output cross-attention weights
        let alignment_results = self.whisper.align(
            &encoder_output,
            &start_seq,
            &text_tokens,
            &num_frames,
            7, // median filter width
        )?;

        let mut segments = Vec::new();

        for (chunk_idx, (res, align_res)) in
            gen_results.iter().zip(alignment_results.iter()).enumerate()
        {
            let tokens = &res.sequences[0];
            let alignments = &align_res.alignments;
            let text_token_probs = &align_res.text_token_probs;

            let word_token_ranges = group_tokens_into_words(tokens);
            let chunk_words = process_word_timings(
                &word_token_ranges,
                alignments,
                text_token_probs,
                tokens.len(),
            );

            let chunk_offset =
                (chunk_idx * self.config.n_samples) as f32 / self.config.sampling_rate as f32;

            let mut final_words = Vec::new();
            for (range, mut word) in word_token_ranges.into_iter().zip(chunk_words.into_iter()) {
                let word_text = self.tokenizer.decode(tokens[range.clone()].to_vec())?;
                let clean_word_text = word_text.trim().to_string();
                if clean_word_text.is_empty() {
                    continue;
                }
                word.word = clean_word_text;
                word.start += chunk_offset;
                word.end += chunk_offset;
                final_words.push(word);
            }

            let seg_start = final_words.first().map(|w| w.start).unwrap_or(chunk_offset);
            let seg_end = final_words.last().map(|w| w.end).unwrap_or(chunk_offset);

            segments.push(decode(chunk_idx, res, seg_start, seg_end, Some(final_words), length_penalty)?);
        }

        Ok(segments)
    }

    /// Generate segments with an optional initial text prompt using the same
    /// full-window frame count and timestamp layout as `generate_segments`.
    pub fn generate_segments_with_initial_prompt(
        &self,
        samples: &[f32],
        language: Option<&str>,
        options: &WhisperOptions,
        initial_prompt: Option<&str>,
    ) -> Result<Vec<Segment>> {
        self.generate_segments_with_frames_and_initial_prompt(
            samples,
            language,
            options,
            self.config.nb_max_frames,
            true,
            initial_prompt,
        )
    }

    /// Returns the expected sampling rate.
    pub fn sampling_rate(&self) -> usize {
        self.config.sampling_rate
    }

    /// Max number of samples per batch.
    pub fn n_samples(&self) -> usize {
        self.config.n_samples
    }

    /// Returns `true` if this model is multilingual.
    #[inline]
    pub fn is_multilingual(&self) -> bool {
        self.whisper.is_multilingual()
    }

    /// Returns the number of languages supported.
    #[inline]
    pub fn num_languages(&self) -> usize {
        self.whisper.num_languages()
    }

    /// Number of batches in the work queue.
    #[inline]
    pub fn num_queued_batches(&self) -> usize {
        self.whisper.num_queued_batches()
    }

    /// Number of batches in the work queue or currently processed by a worker.
    #[inline]
    pub fn num_active_batches(&self) -> usize {
        self.whisper.num_active_batches()
    }

    /// Number of parallel replicas.
    #[inline]
    pub fn num_replicas(&self) -> usize {
        self.whisper.num_replicas()
    }

    /// Generates a log-mel spectrogram for the given audio samples.
    ///
    /// It partitions the samples into chunks and extracts log-mel features
    /// for each chunk.
    ///
    /// # Returns
    /// A tuple containing:
    /// - An `Array3<f32>` with the stacked log-mel spectrogram.
    /// - The number of chunks processed.
    fn generate_mel_spectrogram(&self, samples: &[f32]) -> Result<(Array3<f32>, usize)> {
        self.mel_with_frames(samples, self.config.nb_max_frames)
    }

    fn mel_with_frames(
        &self,
        samples: &[f32],
        frames: usize,
    ) -> Result<(Array3<f32>, usize)> {
        let cfg = &self.config;
        if cfg.mel_filters.nrows() != cfg.feature_size {
            return Err(anyhow!("invalid Whisper filter height"));
        }
        let features = window::extract(
            samples, cfg.n_samples, frames, cfg.n_fft, cfg.hop_length, &cfg.mel_filters,
        )?;
        let num_chunks = features.shape()[0];
        Ok((features, num_chunks))
    }

    /// Detects or formats the language token.
    ///
    /// If `language` is specified, it returns the formatted token (e.g. `<|en|>`).
    /// Otherwise, it runs the language detector on the given storage view.
    fn detect_language_token(
        &self,
        storage_view: &sys::StorageView,
        language: Option<&str>,
    ) -> Result<String> {
        let lang_token = match language {
            Some(lang) => {
                format!("<|{}|>", lang)
            }
            None => {
                let detection_result = self.whisper.detect_language(storage_view)?;
                detection_result
                    .into_iter()
                    .next()
                    .ok_or_else(|| anyhow!("failed to detect language"))?
                    .into_iter()
                    .next()
                    .ok_or_else(|| anyhow!("failed to detect language"))?
                    .language
            }
        };
        Ok(lang_token)
    }

    /// Generates the transcript prompt tokens.
    ///
    /// # Arguments
    /// * `lang_token` - The language token (e.g. `<|en|>`).
    /// * `timestamp` - If `true`, timestamps will be generated. Otherwise, adds `"<|notimestamps|>"`.
    fn generate_prompt<'a>(&self, lang_token: &'a str, timestamp: bool) -> Vec<&'a str> {
        let mut prompt = vec!["<|startoftranscript|>", lang_token, "<|transcribe|>"];
        if !timestamp {
            prompt.push("<|notimestamps|>");
        }
        prompt
    }
}

fn decode_first(
    results: Vec<sys::WhisperGenerationResult>,
    decode: impl Fn(Vec<String>) -> Result<String>,
) -> Result<Vec<String>> {
    results
        .into_iter()
        .map(|res| {
            let sequence = res
                .sequences
                .into_iter()
                .next()
                .ok_or_else(|| anyhow!("failed to transcribe samples"))?;
            decode(sequence)
        })
        .collect()
}

fn decode_hypotheses(
    results: Vec<sys::WhisperGenerationResult>,
    decode: impl Fn(Vec<String>) -> Result<String>,
) -> Result<Vec<Vec<String>>> {
    results
        .into_iter()
        .map(|res| res.sequences.into_iter().map(&decode).collect())
        .collect()
}

fn starts_new_word(token: &str) -> bool {
    // If the token starts with 'Ġ' (GPT-2/Whisper space representation)
    if token.starts_with('Ġ') {
        return true;
    }
    // If the token starts with ' ' (SentencePiece space representation)
    if token.starts_with(' ') {
        return true;
    }
    // If the token starts with a regular space
    if token.starts_with(' ') {
        return true;
    }
    // If the token is a punctuation/special character (excluding letters and digits)
    if let Some(first_char) = token.chars().next() {
        if first_char.is_ascii_punctuation() {
            return true;
        }
    }
    false
}

fn is_special_token(token: &str) -> bool {
    token.starts_with("<|") && token.ends_with("|>")
}

fn group_tokens_into_words(tokens: &[String]) -> Vec<std::ops::Range<usize>> {
    let mut word_ranges = Vec::new();
    let mut current_word_start = None;

    for (i, token) in tokens.iter().enumerate() {
        if is_special_token(token) {
            if let Some(start) = current_word_start {
                word_ranges.push(start..i);
                current_word_start = None;
            }
            continue;
        }

        if current_word_start.is_none() {
            current_word_start = Some(i);
        } else if starts_new_word(token) {
            if let Some(start) = current_word_start {
                word_ranges.push(start..i);
            }
            current_word_start = Some(i);
        }
    }

    if let Some(start) = current_word_start {
        word_ranges.push(start..tokens.len());
    }

    word_ranges
}

fn process_word_timings(
    word_token_ranges: &[std::ops::Range<usize>],
    alignments: &[sys::WhisperTokenAlignment],
    text_token_probs: &[f32],
    num_tokens: usize,
) -> Vec<Word> {
    if num_tokens == 0 || word_token_ranges.is_empty() {
        return Vec::new();
    }

    let mut token_start_frames = vec![-1i64; num_tokens];
    let mut token_end_frames = vec![-1i64; num_tokens];

    // First pass: extract from alignments
    for m in 0..num_tokens {
        let aligned_frames: Vec<i64> = alignments
            .iter()
            .filter(|a| a.token_x == m as i64)
            .map(|a| a.frame_x)
            .collect();
        if !aligned_frames.is_empty() {
            token_start_frames[m] = *aligned_frames.iter().min().unwrap();
            token_end_frames[m] = *aligned_frames.iter().max().unwrap() + 1;
        }
    }

    // Second pass: fill in missing/empty and enforce monotonicity
    let mut last_end = 0;
    for m in 0..num_tokens {
        if token_start_frames[m] == -1 {
            token_start_frames[m] = last_end;
            token_end_frames[m] = last_end;
        } else {
            if token_start_frames[m] < last_end {
                token_start_frames[m] = last_end;
            }
            if token_end_frames[m] < token_start_frames[m] {
                token_end_frames[m] = token_start_frames[m];
            }
        }
        last_end = token_end_frames[m];
    }

    // Convert token frames to words
    let mut words = Vec::new();
    for range in word_token_ranges {
        let u = range.start;
        let v = range.end - 1;

        let word_start_frame = token_start_frames[u];
        let word_end_frame = token_end_frames[v];

        // 50.0 is the downsampled temporal resolution constant of Whisper encoder output (1 frame = 20ms)
        let word_start_sec = word_start_frame as f32 / 50.0;
        let word_end_sec = word_end_frame as f32 / 50.0;

        // Confidence probability score as the arithmetic mean of token probabilities
        let sum_prob: f32 = text_token_probs[u..=v].iter().sum();
        let word_prob = sum_prob / (v - u + 1) as f32;

        words.push(Word {
            word: "".to_string(), // Text will be filled later by the caller
            start: word_start_sec,
            end: word_end_sec,
            probability: word_prob,
        });
    }

    // Apply Heuristic 2: Median-Based Duration Capping
    let mut durations: Vec<f32> = words
        .iter()
        .map(|w| w.end - w.start)
        .filter(|&d| d > 0.0)
        .collect();
    if !durations.is_empty() {
        durations.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let median_idx = durations.len() / 2;
        let mut d_median = durations[median_idx];
        if d_median > 0.7 {
            d_median = 0.7;
        }
        let d_max = 2.0 * d_median;
        for w in &mut words {
            let duration = w.end - w.start;
            if duration > d_max {
                w.end = w.start + d_max;
            }
        }
    }

    words
}

/// Undoes CTranslate2's `score / token_count^length_penalty` normalization so
/// callers receive the mean per-token log probability used by the
/// faster-whisper confidence thresholds.
fn average_token_log_probability(score: f32, tokens: usize, length_penalty: f32) -> Option<f32> {
    if tokens == 0 || !score.is_finite() || !length_penalty.is_finite() {
        return None;
    }
    let value = score * (tokens as f32).powf(length_penalty - 1.0);
    value.is_finite().then_some(value)
}

#[cfg(test)]
mod tests_grouping {
    use super::*;

    #[test]
    fn average_token_log_probability_undoes_length_normalization() {
        let mean = average_token_log_probability(-8.0, 4, 0.0).unwrap();
        assert!((mean + 2.0).abs() < f32::EPSILON);
        let already_mean = average_token_log_probability(-2.0, 4, 1.0).unwrap();
        assert!((already_mean + 2.0).abs() < f32::EPSILON);
        let general = average_token_log_probability(-8.0, 4, 2.0).unwrap();
        assert!((general + 1.0).abs() < f32::EPSILON);
        assert!(average_token_log_probability(-2.0, 0, 1.0).is_none());
        assert!(average_token_log_probability(f32::NAN, 4, 1.0).is_none());
        assert!(average_token_log_probability(-2.0, 4, f32::INFINITY).is_none());
    }

    #[test]
    fn test_decode_hypotheses() {
        let result = |sequences: Vec<Vec<&str>>| sys::WhisperGenerationResult {
            sequences: sequences
                .into_iter()
                .map(|seq| seq.into_iter().map(str::to_string).collect())
                .collect(),
            sequences_ids: vec![],
            scores: vec![],
            no_speech_prob: 0.0,
        };
        let decode = |seq: Vec<String>| {
            if seq == ["bad"] {
                Err(anyhow!("decode failed"))
            } else {
                Ok(seq.join(""))
            }
        };
        let results = vec![
            result(vec![vec!["a"], vec!["b"]]),
            result(vec![vec!["c"], vec!["d"]]),
        ];
        assert_eq!(
            decode_first(results.clone(), decode).unwrap(),
            vec!["a", "c"]
        );
        assert_eq!(
            decode_hypotheses(results, decode).unwrap(),
            vec![vec!["a", "b"], vec!["c", "d"]]
        );
        assert!(decode_first(vec![result(vec![])], decode).is_err());
        assert!(decode_first(vec![result(vec![vec!["bad"]])], decode).is_err());
        let results = vec![result(vec![vec!["a"], vec!["bad"]])];
        assert_eq!(decode_first(results.clone(), decode).unwrap(), vec!["a"]);
        assert!(decode_hypotheses(results, decode).is_err());
        assert!(decode_hypotheses(vec![], decode).unwrap().is_empty());
    }

    #[test]
    fn test_starts_new_word() {
        assert!(starts_new_word("ĠHello"));
        assert!(starts_new_word(" world"));
        assert!(starts_new_word(" "));
        assert!(starts_new_word("!"));
        assert!(!starts_new_word("llo"));
    }

    #[test]
    fn test_group_tokens_into_words() {
        let tokens = vec![
            "<|startoftranscript|>".to_string(),
            "<|en|>".to_string(),
            "<|transcribe|>".to_string(),
            "ĠHello".to_string(),
            "llo".to_string(),
            "Ġworld".to_string(),
            "!".to_string(),
        ];
        let ranges = group_tokens_into_words(&tokens);
        assert_eq!(ranges, vec![3..5, 5..6, 6..7]);
    }

    #[test]
    fn test_process_word_timings() {
        use crate::sys::WhisperTokenAlignment;

        let word_token_ranges = vec![0..2, 2..3]; // Two words: token 0..2, token 2..3
                                                  // Token 0 aligned to frames 10..15, Token 1 has no alignments, Token 2 aligned to frame 20..22
        let alignments = vec![
            WhisperTokenAlignment {
                token_x: 0,
                frame_x: 10,
            },
            WhisperTokenAlignment {
                token_x: 0,
                frame_x: 14,
            },
            WhisperTokenAlignment {
                token_x: 2,
                frame_x: 20,
            },
            WhisperTokenAlignment {
                token_x: 2,
                frame_x: 21,
            },
        ];
        let text_token_probs = vec![0.9, 0.8, 0.95];

        let words = process_word_timings(&word_token_ranges, &alignments, &text_token_probs, 3);
        assert_eq!(words.len(), 2);

        // Word 0 (tokens 0..1):
        // Token 0: starts at 10, ends at 15
        // Token 1: starts at last_end (15), ends at last_end (15)
        // Word 0: starts at 10 (0.2s), ends at 15 (0.3s)
        assert_eq!(words[0].start, 0.2);
        assert_eq!(words[0].end, 0.3);
        // Average probability: (0.9 + 0.8) / 2 = 0.85
        assert_eq!(words[0].probability, 0.85);

        // Word 1 (token 2):
        // Token 2: starts at 20, ends at 22
        // Word 1: starts at 20 (0.4s), ends at 22 (0.44s)
        assert_eq!(words[1].start, 0.4);
        assert_eq!(words[1].end, 0.44);
        assert_eq!(words[1].probability, 0.95);
    }
}

impl Debug for Whisper {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?}", self.whisper)
    }
}

#[derive(Debug)]
#[allow(dead_code)]
struct PreprocessorConfig {
    chunk_length: usize,
    feature_extractor_type: String,
    feature_size: usize,
    hop_length: usize,
    n_fft: usize,
    n_samples: usize,
    nb_max_frames: usize,
    padding_side: String,
    padding_value: f32,
    processor_class: String,
    return_attention_mask: bool,
    sampling_rate: usize,
    mel_filters: Array2<f64>,
}

impl PreprocessorConfig {
    fn read<T: AsRef<Path>>(path: T) -> Result<Self> {
        let file = File::open(path)?;
        let mut reader = BufReader::new(file);
        let mut json = String::new();
        reader.read_to_string(&mut json)?;
        Self::from_json(&json)
    }

    fn from_json(json: &str) -> Result<Self> {
        #[derive(Deserialize)]
        struct PreprocessorConfigAux {
            chunk_length: usize,
            feature_extractor_type: String,
            feature_size: usize,
            hop_length: usize,
            n_fft: usize,
            n_samples: usize,
            nb_max_frames: usize,
            padding_side: String,
            padding_value: f32,
            processor_class: String,
            return_attention_mask: bool,
            sampling_rate: usize,
            mel_filters: Option<Vec<Vec<f64>>>,
        }
        let aux: PreprocessorConfigAux = serde_json::from_str(json)?;

        let mel_filters = if let Some(mel_filters) = aux.mel_filters {
            let rows = mel_filters.len();
            let cols = mel_filters.first().map(|row| row.len()).unwrap_or_default();
            Array2::from_shape_vec((rows, cols), mel_filters.into_iter().flatten().collect())?
        } else {
            mel(
                aux.sampling_rate as f64,
                aux.n_fft,
                aux.feature_size,
                None,
                None,
                false,
                true,
            )
        };

        Ok(Self {
            chunk_length: aux.chunk_length,
            feature_extractor_type: aux.feature_extractor_type,
            feature_size: aux.feature_size,
            hop_length: aux.hop_length,
            n_fft: aux.n_fft,
            n_samples: aux.n_samples,
            nb_max_frames: aux.nb_max_frames,
            padding_side: aux.padding_side,
            padding_value: aux.padding_value,
            processor_class: aux.processor_class,
            return_attention_mask: aux.return_attention_mask,
            sampling_rate: aux.sampling_rate,
            mel_filters,
        })
    }
}

#[cfg(test)]
#[cfg(feature = "hub")]
mod tests {
    use crate::{download_model, Config, Device, Whisper};
    use std::path::Path;

    const MODEL_ID: &str = "jkawamoto/whisper-tiny-ct2";

    fn read_audio<T: AsRef<Path>>(path: T, sample_rate: usize) -> anyhow::Result<Vec<f32>> {
        use hound::WavReader;

        fn resample(samples: Vec<f32>, src_rate: usize, target_rate: usize) -> Vec<f32> {
            if src_rate == target_rate {
                return samples;
            }
            if src_rate > target_rate {
                let step = src_rate / target_rate;
                samples.into_iter().step_by(step).collect()
            } else {
                let factor = target_rate as f32 / src_rate as f32;
                let new_len = (samples.len() as f32 * factor) as usize;
                let mut resampled = Vec::with_capacity(new_len);
                for i in 0..new_len {
                    let src_idx = i as f32 / factor;
                    let idx_low = src_idx.floor() as usize;
                    let idx_high = (idx_low + 1).min(samples.len() - 1);
                    let weight = src_idx - idx_low as f32;
                    let val = samples[idx_low] * (1.0 - weight) + samples[idx_high] * weight;
                    resampled.push(val);
                }
                resampled
            }
        }

        let mut reader = WavReader::open(path)?;
        let spec = reader.spec();

        let max = 2_i32.pow((spec.bits_per_sample - 1) as u32) as f32;
        let samples = reader
            .samples::<i32>()
            .map(|s| s.unwrap() as f32 / max)
            .collect::<Vec<f32>>();

        if spec.channels == 1 {
            return Ok(resample(samples, spec.sample_rate as usize, sample_rate));
        }

        let mut mono = vec![];
        for chunk in samples.chunks(2) {
            if chunk.len() == 2 {
                mono.push((chunk[0] + chunk[1]) / 2.);
            }
        }

        Ok(resample(mono, spec.sample_rate as usize, sample_rate))
    }

    #[test]
    #[ignore]
    fn test_whisper_debug() {
        let model_path = download_model(MODEL_ID).unwrap();
        let w = Whisper::new(
            &model_path,
            Config {
                device: if cfg!(feature = "cuda") {
                    Device::CUDA
                } else {
                    Device::CPU
                },
                ..Default::default()
            },
        )
        .unwrap();

        assert!(format!("{:?}", w).contains(model_path.file_name().unwrap().to_str().unwrap()));
    }

    #[test]
    #[ignore]
    fn test_whisper_generate_hypotheses() {
        let model_path = download_model(MODEL_ID).unwrap();
        let w = Whisper::new(&model_path, Config::default()).unwrap();
        let options = super::WhisperOptions {
            beam_size: 2,
            num_hypotheses: 2,
            max_length: 16,
            ..Default::default()
        };

        assert!(w
            .generate_hypotheses(&[], Some("en"), false, &options)
            .unwrap()
            .is_empty());
        assert!(w
            .generate(&[], Some("en"), false, &options)
            .unwrap()
            .is_empty());

        let samples = vec![0.0; w.n_samples() + 1];
        let hypotheses = w
            .generate_hypotheses(&samples, Some("en"), false, &options)
            .unwrap();
        let first = w.generate(&samples, Some("en"), false, &options).unwrap();
        assert_eq!(hypotheses.len(), 2);
        assert!(hypotheses.iter().all(|chunk| chunk.len() == 2));
        assert_eq!(first.len(), 2);
    }

    #[test]
    #[ignore]
    fn test_whisper_generate_segments() {
        let model_path = download_model(MODEL_ID).unwrap();
        let w = Whisper::new(
            &model_path,
            Config {
                device: if cfg!(feature = "cuda") {
                    Device::CUDA
                } else {
                    Device::CPU
                },
                ..Default::default()
            },
        )
        .unwrap();

        let wav_path = std::path::Path::new("tests/assets/test.wav");
        if !wav_path.exists() {
            if let Some(parent) = wav_path.parent() {
                std::fs::create_dir_all(parent).expect("failed to create directory for wav file");
            }
            let url =
                "https://www.voiptroubleshooter.com/open_speech/american/OSR_us_000_0010_8k.wav";
            let response = ureq::get(url).call().expect("failed to download wav file");
            let mut out = std::fs::File::create(wav_path).expect("failed to create wav file");
            std::io::copy(&mut response.into_parts().1.into_reader(), &mut out)
                .expect("failed to write wav file");
        }

        let samples = read_audio(wav_path, w.sampling_rate()).unwrap();

        let segments = w
            .generate_segments(&samples, Some("en"), &Default::default())
            .unwrap();
        assert!(
            !segments.is_empty(),
            "Generated segments should not be empty"
        );

        for segment in &segments {
            println!(
                "Segment {}: [{:.2} - {:.2}]: {}",
                segment.id, segment.start, segment.end, segment.text
            );
            if let Some(words) = &segment.words {
                for word in words {
                    println!(
                        "  Word: '{}' [{:.2} - {:.2}] prob={:.3}",
                        word.word, word.start, word.end, word.probability
                    );
                    assert!(
                        word.start <= word.end,
                        "Word start time must be less than or equal to end time"
                    );
                    assert!(
                        word.probability >= 0.0 && word.probability <= 1.0,
                        "Word probability must be between 0.0 and 1.0"
                    );
                }
            }
        }
    }
}
