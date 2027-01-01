//! Rust port of LiveTrans' CAM++ streaming speaker tracker.
//!
//! This module owns the state machine; actual embedding inference remains
//! behind [`SpeakerWindowEmbedder`] (implemented by [`crate::SpeakerEmbedder`]
//! or by a caller-supplied test/provider closure). It is a synchronous port of
//! `lib/services/speaker_diarizer.dart`: `add_audio` processes every due hop in
//! order and returns the speaker changes emitted during that call.

use std::time::Instant;

use crate::SAMPLE_RATE;

/// Returns an L2-normalised speaker embedding for an active-speech window.
/// `None` represents either the original worker's null result or an embedding
/// failure; both count as one failed probe in the tracker.
pub trait SpeakerWindowEmbedder {
    fn embed_window(&mut self, pcm: &[f32]) -> Option<Vec<f32>>;
}

impl<F> SpeakerWindowEmbedder for F
where
    F: FnMut(&[f32]) -> Option<Vec<f32>>,
{
    fn embed_window(&mut self, pcm: &[f32]) -> Option<Vec<f32>> {
        self(pcm)
    }
}

impl SpeakerWindowEmbedder for crate::SpeakerEmbedder {
    fn embed_window(&mut self, pcm: &[f32]) -> Option<Vec<f32>> {
        self.embed(pcm).ok().map(|output| output.embedding)
    }
}

#[derive(Debug, Clone)]
pub struct SpeakerDiarizerConfig {
    pub window_seconds: f64,
    pub hop_seconds: f64,
    pub threshold: f64,
    pub confirm_windows: usize,
    pub max_speakers: usize,
    pub frame_ms: f64,
    pub energy_threshold: f64,
    pub min_speech_seconds: f64,
    pub active_fraction: f64,
    pub update_centroids: bool,
    pub max_consecutive_failures: usize,
    pub boundary_lead_ms: f64,
}

impl Default for SpeakerDiarizerConfig {
    fn default() -> Self {
        Self {
            window_seconds: 1.5,
            hop_seconds: 0.25,
            threshold: 0.52,
            confirm_windows: 2,
            max_speakers: 8,
            frame_ms: 10.0,
            energy_threshold: 0.008,
            min_speech_seconds: 0.5,
            active_fraction: 0.45,
            update_centroids: true,
            max_consecutive_failures: 3,
            boundary_lead_ms: 150.0,
        }
    }
}

impl SpeakerDiarizerConfig {
    pub fn window_samples(&self) -> usize {
        (self.window_seconds * f64::from(SAMPLE_RATE)).round() as usize
    }

    pub fn hop_samples(&self) -> usize {
        (((self.hop_seconds * f64::from(SAMPLE_RATE)).round()) as isize).max(1) as usize
    }

    pub fn frame_samples(&self) -> usize {
        (((self.frame_ms * f64::from(SAMPLE_RATE) / 1000.0).round()) as isize).max(1) as usize
    }

    pub fn min_speech_samples(&self) -> usize {
        (self.min_speech_seconds * f64::from(SAMPLE_RATE)).round() as usize
    }

    /// Mirrors `SpeakerDiarizerConfig.validate()` from the original Dart
    /// implementation, including its message text and allowed ranges.
    pub fn validate(&self) -> Vec<String> {
        let mut errors = Vec::new();
        if self.window_seconds < 0.4 || self.window_seconds > 4.0 {
            errors.push("speaker window must be 0.4-4 s".to_owned());
        }
        if self.hop_seconds < 0.05 || self.hop_seconds > self.window_seconds {
            errors.push("speaker hop must be 0.05 s to window".to_owned());
        }
        if self.threshold < 0.05 || self.threshold > 0.99 {
            errors.push("speaker threshold out of range".to_owned());
        }
        if self.confirm_windows < 1 || self.confirm_windows > 8 {
            errors.push("confirmWindows out of range".to_owned());
        }
        if self.max_speakers < 1 || self.max_speakers > 32 {
            errors.push("maxSpeakers out of range".to_owned());
        }
        if self.boundary_lead_ms < 0.0 || self.boundary_lead_ms > 1000.0 {
            errors.push("boundaryLeadMs out of range".to_owned());
        }
        errors
    }

    pub fn with_boundary_lead_ms(mut self, value: f64) -> Self {
        self.boundary_lead_ms = value;
        self
    }

    pub fn with_confirm_windows(mut self, value: usize) -> Self {
        self.confirm_windows = value;
        self
    }
}

/// One diarization decision. Samples use the pipeline's absolute 16 kHz clock.
#[derive(Debug, Clone, PartialEq)]
pub struct SpeakerChange {
    pub boundary_sample: i64,
    pub speaker_id: usize,
    pub window_end_sample: i64,
    pub initial: bool,
    pub score: f64,
    pub previous_speaker_id: Option<usize>,
}

impl std::fmt::Display for SpeakerChange {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "SpeakerChange({} -> S{} @{}s score={:.3})",
            if self.initial { "initial" } else { "switch" },
            self.speaker_id + 1,
            self.boundary_sample as f64 / f64::from(SAMPLE_RATE),
            self.score
        )
    }
}

/// Streaming CAM++ speaker tracker. Feed contiguous 16 kHz mono chunks through
/// [`Self::add_audio`] and drain emitted decisions with [`Self::take_changes`].
pub struct SpeakerDiarizer<E> {
    embedder: E,
    config: SpeakerDiarizerConfig,
    centroids: Vec<Vec<f64>>,
    sums: Vec<Vec<f64>>,
    counts: Vec<usize>,
    current_speaker: Option<usize>,
    pending_label: Option<usize>,
    pending_count: usize,
    pending_first_end: Option<i64>,
    audio: Vec<f32>,
    audio_start: i64,
    stream_start: Option<i64>,
    next_hop: i64,
    epoch: u64,
    changes: Vec<SpeakerChange>,
    embedding_count: usize,
    embedding_failures: usize,
    consecutive_failures: usize,
    total_embedding_ms: u64,
    ineligible_windows: usize,
    skipped_busy_windows: usize,
    switch_count: usize,
}

impl<E: SpeakerWindowEmbedder> SpeakerDiarizer<E> {
    pub fn new(embedder: E, config: SpeakerDiarizerConfig) -> Self {
        Self {
            embedder,
            config,
            centroids: Vec::new(),
            sums: Vec::new(),
            counts: Vec::new(),
            current_speaker: None,
            pending_label: None,
            pending_count: 0,
            pending_first_end: None,
            audio: Vec::new(),
            audio_start: 0,
            stream_start: None,
            next_hop: 0,
            epoch: 0,
            changes: Vec::new(),
            embedding_count: 0,
            embedding_failures: 0,
            consecutive_failures: 0,
            total_embedding_ms: 0,
            ineligible_windows: 0,
            skipped_busy_windows: 0,
            switch_count: 0,
        }
    }

    pub fn config(&self) -> &SpeakerDiarizerConfig {
        &self.config
    }

    pub fn current_speaker(&self) -> Option<usize> {
        self.current_speaker
    }

    pub fn speaker_count(&self) -> usize {
        self.centroids.len()
    }

    pub fn embedding_count(&self) -> usize {
        self.embedding_count
    }

    pub fn embedding_failures(&self) -> usize {
        self.embedding_failures
    }

    pub fn total_embedding_ms(&self) -> u64 {
        self.total_embedding_ms
    }

    pub fn ineligible_windows(&self) -> usize {
        self.ineligible_windows
    }

    /// Number of due windows skipped while an asynchronous embedding request
    /// was busy. The synchronous port executes back-to-back, so this remains 0.
    pub fn skipped_windows(&self) -> usize {
        self.skipped_busy_windows
    }

    pub fn switch_count(&self) -> usize {
        self.switch_count
    }

    pub fn is_disabled(&self) -> bool {
        self.consecutive_failures >= self.config.max_consecutive_failures
    }

    pub fn pending_windows(&self) -> usize {
        if self.pending_label.is_some() {
            self.pending_count
        } else {
            0
        }
    }

    /// Return and clear all speaker decisions emitted so far.
    pub fn take_changes(&mut self) -> Vec<SpeakerChange> {
        std::mem::take(&mut self.changes)
    }

    /// Feed the next contiguous chunk. `first_sample` is the absolute 128-bit
    /// Dart index; at 16 kHz one hour is 57.6 million samples and the i64 range
    /// is far larger than any practical live session.
    pub fn add_audio(&mut self, samples: &[f32], first_sample: i64, speech_active: bool) {
        if samples.is_empty() {
            return;
        }
        if self.stream_start.is_none() {
            self.stream_start = Some(first_sample);
            self.audio_start = first_sample;
            self.next_hop = first_sample + self.config.hop_samples() as i64;
        } else if self.audio_start + self.audio.len() as i64 != first_sample {
            self.on_discontinuity(first_sample);
        }
        self.audio.extend_from_slice(samples);
        let end = first_sample + samples.len() as i64;
        while self.next_hop <= end {
            let hop_end = self.next_hop;
            self.next_hop += self.config.hop_samples() as i64;
            self.evaluate_window(hop_end, speech_active);
        }
        self.trim();
    }

    /// Capture stream jumped (device switch, pause, overflow). Buffered audio
    /// and an unconfirmed decision are dropped; speaker identities survive.
    pub fn on_discontinuity(&mut self, new_base_sample: i64) {
        self.epoch += 1;
        self.audio.clear();
        self.audio_start = new_base_sample;
        self.stream_start = Some(new_base_sample);
        self.next_hop = new_base_sample + self.config.hop_samples() as i64;
        self.clear_pending();
    }

    fn trim(&mut self) {
        let Some(stream) = self.stream_start else {
            return;
        };
        let audio_end = self.audio_start + self.audio.len() as i64;
        let mut keep_from = self.next_hop - self.config.window_samples() as i64;
        if keep_from < stream {
            keep_from = stream;
        }
        if keep_from > audio_end {
            keep_from = audio_end;
        }
        let drop = keep_from - self.audio_start;
        if drop <= 0 {
            return;
        }
        if drop as usize >= self.audio.len() {
            self.audio.clear();
            self.audio_start = keep_from;
            return;
        }
        self.audio.drain(..drop as usize);
        self.audio_start += drop;
    }

    fn evaluate_window(&mut self, end_sample: i64, speech_active: bool) {
        let Some(stream) = self.stream_start else {
            return;
        };
        if !speech_active {
            self.ineligible_windows += 1;
            self.clear_pending();
            return;
        }
        if self.is_disabled() {
            return;
        }
        let start = stream.max(end_sample - self.config.window_samples() as i64);
        let from = start - self.audio_start;
        let to = end_sample - self.audio_start;
        if from < 0 || to < from || to as usize > self.audio.len() || to <= from {
            return;
        }
        let (from, to) = (from as usize, to as usize);
        let Some(span) = active_span(&self.audio[from..to], &self.config) else {
            self.ineligible_windows += 1;
            self.clear_pending();
            return;
        };
        let epoch = self.epoch;
        let watch = Instant::now();
        let value = self.embedder.embed_window(&span);
        self.total_embedding_ms += watch.elapsed().as_millis() as u64;
        if epoch != self.epoch {
            return;
        }
        self.accept_embedding(value, start, end_sample);
    }

    fn accept_embedding(&mut self, value: Option<Vec<f32>>, window_start: i64, window_end: i64) {
        let Some(value) = value else {
            self.record_failure();
            return;
        };
        if value.is_empty() {
            self.record_failure();
            return;
        }
        let mut norm = 0.0_f64;
        for &item in &value {
            if !item.is_finite() {
                self.record_failure();
                return;
            }
            let item = f64::from(item);
            norm += item * item;
        }
        if norm <= 1e-12 {
            self.record_failure();
            return;
        }
        let scale = 1.0 / norm.sqrt();
        let embedding: Vec<f64> = value.into_iter().map(|v| f64::from(v) * scale).collect();
        self.consecutive_failures = 0;
        self.embedding_count += 1;
        self.process_embedding(&embedding, window_start, window_end);
    }

    fn record_failure(&mut self) {
        self.embedding_failures += 1;
        self.consecutive_failures += 1;
        self.clear_pending();
    }

    fn process_embedding(&mut self, embedding: &[f64], window_start: i64, window_end: i64) {
        let (label, score) = if self.centroids.is_empty() {
            (self.add_cluster(embedding), 1.0)
        } else {
            let mut label = 0;
            let mut best = -2.0;
            for (index, centroid) in self.centroids.iter().enumerate() {
                let dim = centroid.len().min(embedding.len());
                let mut dot = 0.0;
                for k in 0..dim {
                    dot += centroid[k] * embedding[k];
                }
                if dot > best {
                    best = dot;
                    label = index;
                }
            }
            if best < self.config.threshold && self.centroids.len() < self.config.max_speakers {
                (self.add_cluster(embedding), 1.0)
            } else {
                if self.config.update_centroids && best >= self.config.threshold {
                    let sum = &mut self.sums[label];
                    let dim = sum.len().min(embedding.len());
                    for k in 0..dim {
                        sum[k] += embedding[k];
                    }
                    self.counts[label] += 1;
                    let squared_norm: f64 = sum.iter().map(|v| v * v).sum();
                    let inverse = if squared_norm > 0.0 {
                        1.0 / squared_norm.sqrt()
                    } else {
                        0.0
                    };
                    self.centroids[label] = sum.iter().map(|v| v * inverse).collect();
                }
                (label, best)
            }
        };

        let Some(current) = self.current_speaker else {
            self.current_speaker = Some(label);
            self.pending_label = None;
            self.pending_count = 0;
            self.pending_first_end = None;
            self.changes.push(SpeakerChange {
                boundary_sample: (window_start + window_end) / 2,
                speaker_id: label,
                window_end_sample: window_end,
                initial: true,
                score,
                previous_speaker_id: None,
            });
            return;
        };
        if label == current {
            self.clear_pending();
            return;
        }
        if score < self.config.threshold {
            return;
        }
        if self.pending_label == Some(label) {
            self.pending_count += 1;
        } else {
            self.pending_label = Some(label);
            self.pending_count = 1;
            self.pending_first_end = Some(window_end);
        }
        if self.pending_count >= self.config.confirm_windows {
            let boundary = self.pending_first_end.unwrap_or(window_end)
                - (self.config.window_samples() as i64) / 2;
            self.pending_label = None;
            self.pending_count = 0;
            self.pending_first_end = None;
            self.current_speaker = Some(label);
            self.switch_count += 1;
            self.changes.push(SpeakerChange {
                boundary_sample: boundary,
                speaker_id: label,
                window_end_sample: window_end,
                initial: false,
                score,
                previous_speaker_id: Some(current),
            });
        }
    }

    fn add_cluster(&mut self, embedding: &[f64]) -> usize {
        self.centroids.push(embedding.to_vec());
        self.sums.push(embedding.to_vec());
        self.counts.push(1);
        self.centroids.len() - 1
    }

    fn clear_pending(&mut self) {
        self.pending_label = None;
        self.pending_count = 0;
        self.pending_first_end = None;
    }
}

/// Trim a window to its active speech span using the original 10 ms frame RMS
/// gate. `None` means there is too little sustained speech for a probe.
fn active_span(audio: &[f32], config: &SpeakerDiarizerConfig) -> Option<Vec<f32>> {
    let frame = config.frame_samples();
    let frame_count = audio.len() / frame;
    if frame_count == 0 {
        return None;
    }
    let mut first_on: Option<usize> = None;
    let mut last_on = 0_usize;
    let mut on_count = 0_usize;
    let threshold_squared = config.energy_threshold * config.energy_threshold;
    for index in 0..frame_count {
        let base = index * frame;
        let sum: f64 = audio[base..base + frame]
            .iter()
            .map(|value| {
                let value = f64::from(*value);
                value * value
            })
            .sum();
        if sum / frame as f64 > threshold_squared {
            if first_on.is_none() {
                first_on = Some(index);
            }
            last_on = index;
            on_count += 1;
        }
    }
    let first_on = first_on?;
    let span_frames = last_on - first_on + 1;
    if span_frames * frame < config.min_speech_samples() {
        return None;
    }
    if on_count as f64 / (span_frames as f64) < config.active_fraction {
        return None;
    }
    let start = first_on * frame;
    let end = (last_on + 1) * frame;
    Some(audio[start..end].to_vec())
}
