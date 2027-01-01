//! Rust-owned capture policy for LiveTrans.
//!
//! CPAL is used only as the thin bridge to the operating system's native audio
//! API (WASAPI on Windows).  Queueing, channel downmix, streaming resampling,
//! source selection, counters and error isolation are first-party Rust code.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::{Context, Result, anyhow, ensure};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{Data, SampleFormat, Stream, StreamConfig};
use serde::{Deserialize, Serialize};

mod runtime;
pub use runtime::{
    AudioEvent, AudioRecoveryPolicy, AudioRuntime, CaptureRunState,
    DEFAULT_ENDPOINT_CHECK_INTERVAL, DEFAULT_EVENT_CAPACITY, DEFAULT_POLL_INTERVAL,
    DEFAULT_RECOVERY_INTERVAL, RuntimeMetrics, RuntimeStatus, samples_to_ms,
};

pub const OUTPUT_SAMPLE_RATE: u32 = 16_000;
/// Upper bound for unread PCM: five minutes of the normalized mono stream.
pub const DEFAULT_CAPACITY_SAMPLES: usize = 5 * 60 * OUTPUT_SAMPLE_RATE as usize;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AudioSource {
    System,
    Microphone,
}

impl AudioSource {
    pub fn key(self) -> &'static str {
        match self {
            Self::System => "system",
            Self::Microphone => "microphone",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CaptureDescriptor {
    pub source: AudioSource,
    pub device_name: String,
    pub host_sample_rate: u32,
    pub host_channels: u16,
    pub sample_format: String,
    pub output_sample_rate: u32,
    pub output_channels: u16,
}

#[derive(Debug, Clone, Serialize)]
pub struct CaptureStats {
    pub callbacks: u64,
    pub input_frames: u64,
    pub normalized_samples_produced: u64,
    pub samples_buffered: usize,
    pub dropped_samples: u64,
    pub non_finite_samples: u64,
    pub callback_errors: u64,
    pub sum_squares: f64,
    pub peak_absolute: f32,
    pub first_nonzero_ms: Option<f64>,
    pub last_callback_ms: Option<f64>,
    pub stream_error: Option<String>,
}

impl CaptureStats {
    fn new() -> Self {
        Self {
            callbacks: 0,
            input_frames: 0,
            normalized_samples_produced: 0,
            samples_buffered: 0,
            dropped_samples: 0,
            non_finite_samples: 0,
            callback_errors: 0,
            sum_squares: 0.0,
            peak_absolute: 0.0,
            first_nonzero_ms: None,
            last_callback_ms: None,
            stream_error: None,
        }
    }

    pub fn duration_ms(&self) -> f64 {
        self.normalized_samples_produced as f64 * 1000.0 / OUTPUT_SAMPLE_RATE as f64
    }

    pub fn rms(&self) -> f64 {
        if self.normalized_samples_produced == 0 {
            return 0.0;
        }
        (self.sum_squares / self.normalized_samples_produced as f64).sqrt()
    }
}

struct Shared {
    stats: CaptureStats,
    output: VecDeque<f32>,
    capacity: usize,
    resampler: Option<StreamingResampler>,
    first_callback: Option<Instant>,
    first_nonzero: Option<Instant>,
    last_callback: Option<Instant>,
}

/// Stateful linear interpolator from the endpoint's native rate to 16 kHz.
/// Its fractional cursor spans callbacks, so no per-callback edge copies or
/// discontinuities are introduced.  This is deliberately small and predictable
/// for live captions; the native audio contract requires 16 kHz mono float PCM.
struct StreamingResampler {
    ratio: f64,
    next_position: f64,
    source_index: u64,
    previous: Option<f32>,
}

impl StreamingResampler {
    fn new(host_rate: u32) -> Self {
        Self {
            ratio: host_rate as f64 / OUTPUT_SAMPLE_RATE as f64,
            next_position: 0.0,
            source_index: 0,
            previous: None,
        }
    }

    fn push(&mut self, mono: &[f32], mut emit: impl FnMut(f32)) {
        for &sample in mono {
            if let Some(previous) = self.previous {
                let left = (self.source_index - 1) as f64;
                while self.next_position <= self.source_index as f64 {
                    let fraction = (self.next_position - left) as f32;
                    emit(previous + (sample - previous) * fraction);
                    self.next_position += self.ratio;
                }
            }
            self.previous = Some(sample);
            self.source_index += 1;
        }
    }
}

/// Owns one running capture stream and its first-party normalization state.
pub struct AudioCapture {
    stream: Stream,
    shared: Arc<Mutex<Shared>>,
    signals: Arc<AtomicBool>,
    endpoint: cpal::Device,
    descriptor: CaptureDescriptor,
    started: Instant,
}

impl AudioCapture {
    pub fn start(source: AudioSource, capacity_samples: usize) -> Result<Self> {
        ensure!(capacity_samples > 0, "capture capacity must be positive");
        let host = cpal::default_host();
        // CPAL's Windows host exposes the selected output endpoint as an input
        // stream by enabling WASAPI loopback.  A microphone uses the default
        // capture endpoint instead.  Never silently swap the requested source.
        let device = match source {
            AudioSource::System => host.default_output_device().ok_or_else(|| {
                anyhow!("no default Windows audio output endpoint for system loopback")
            })?,
            AudioSource::Microphone => host
                .default_input_device()
                .ok_or_else(|| anyhow!("no default Windows microphone input endpoint"))?,
        };
        let device_name = device.name().unwrap_or_else(|_| "unknown".to_string());
        let supported = match source {
            AudioSource::System => device.default_output_config(),
            AudioSource::Microphone => device.default_input_config(),
        }
        .with_context(|| format!("query default format for {device_name}"))?;
        let sample_format = supported.sample_format();
        let sample_rate = supported.sample_rate().0;
        let channels = supported.channels();
        let config: StreamConfig = supported.into();
        ensure!(channels > 0, "audio endpoint reported zero channels");
        ensure!(sample_rate > 0, "audio endpoint reported zero sample rate");

        let shared = Arc::new(Mutex::new(Shared {
            stats: CaptureStats::new(),
            output: VecDeque::with_capacity(capacity_samples.min(OUTPUT_SAMPLE_RATE as usize)),
            capacity: capacity_samples,
            resampler: None,
            first_callback: None,
            first_nonzero: None,
            last_callback: None,
        }));
        let signals = Arc::new(AtomicBool::new(false));
        let data_shared = Arc::clone(&shared);
        let data_signals = Arc::clone(&signals);
        let error_shared = Arc::clone(&shared);
        let error_signals = Arc::clone(&signals);
        let callback = move |data: &Data, _: &cpal::InputCallbackInfo| {
            data_shared
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .ingest(data, channels, sample_rate, &data_signals);
        };
        let error_callback = move |error: cpal::StreamError| {
            error_signals.store(false, Ordering::Release);
            let mut state = error_shared
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            state.stats.callback_errors += 1;
            state.stats.stream_error = Some(error.to_string());
        };
        let stream = device
            .build_input_stream_raw(&config, sample_format, callback, error_callback, None)
            .with_context(|| {
                format!(
                    "open {} {} for {device_name}",
                    match source {
                        AudioSource::System => "system loopback",
                        AudioSource::Microphone => "microphone",
                    },
                    sample_format
                )
            })?;
        stream.play().context("start WASAPI capture stream")?;
        let started = Instant::now();
        signals.store(true, Ordering::Release);
        Ok(Self {
            stream,
            shared,
            signals,
            endpoint: device,
            descriptor: CaptureDescriptor {
                source,
                device_name,
                host_sample_rate: sample_rate,
                host_channels: channels,
                sample_format: format!("{sample_format:?}"),
                output_sample_rate: OUTPUT_SAMPLE_RATE,
                output_channels: 1,
            },
            started,
        })
    }

    pub fn descriptor(&self) -> &CaptureDescriptor {
        &self.descriptor
    }

    pub fn elapsed_ms(&self) -> f64 {
        self.started.elapsed().as_secs_f64() * 1000.0
    }

    pub fn is_healthy(&self) -> bool {
        self.signals.load(Ordering::Acquire)
    }

    /// The capture runtime only follows platform-default endpoints (there is
    /// no explicit device picker on the Rust boundary yet). CPAL's Windows
    /// `Device` equality compares WASAPI endpoint IDs, not display names, so
    /// two physical devices with the same label are still distinguished.
    ///
    /// Return a diagnostic reason when the default endpoint for this capture
    /// has changed or no longer exists. The stream itself may still be healthy:
    /// an endpoint can remain alive briefly after Windows changes the default.
    pub fn followed_endpoint_change(&self) -> Option<String> {
        let host = cpal::default_host();
        let current = match self.descriptor.source {
            AudioSource::System => host.default_output_device(),
            AudioSource::Microphone => host.default_input_device(),
        };
        let same_endpoint = current.as_ref().is_some_and(|device| {
            matches!(
                (self.endpoint.as_inner(), device.as_inner()),
                (
                    cpal::platform::DeviceInner::Wasapi(current),
                    cpal::platform::DeviceInner::Wasapi(other)
                ) if current == other
            )
        });
        match current {
            _ if same_endpoint => None,
            Some(device) => {
                let next_name = device
                    .name()
                    .unwrap_or_else(|_| "unknown endpoint".to_string());
                Some(format!(
                    "default {} endpoint changed from {} to {}",
                    match self.descriptor.source {
                        AudioSource::System => "output",
                        AudioSource::Microphone => "input",
                    },
                    self.descriptor.device_name,
                    next_name
                ))
            }
            None => Some(format!(
                "default {} endpoint is no longer available; waiting for a replacement",
                match self.descriptor.source {
                    AudioSource::System => "output",
                    AudioSource::Microphone => "input",
                }
            )),
        }
    }

    pub fn stats(&self) -> CaptureStats {
        let mut state = self
            .shared
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state.snapshot()
    }

    /// Take the normalized 16 kHz mono float PCM currently available.  Time
    /// advances monotonically with the speech clock, independent of UI work.
    pub fn drain_pcm(&self) -> Vec<f32> {
        let mut state = self
            .shared
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state.output.drain(..).collect()
    }

    pub fn pause(&mut self) -> Result<()> {
        self.stream.pause().context("pause capture stream")
    }

    pub fn resume(&mut self) -> Result<()> {
        self.stream.play().context("resume capture stream")
    }
}

impl Shared {
    fn ingest(&mut self, data: &Data, channels: u16, sample_rate: u32, signal: &AtomicBool) {
        if !signal.load(Ordering::Acquire) {
            return;
        }
        let now = Instant::now();
        if self.first_callback.is_none() {
            self.first_callback = Some(now);
        }
        self.last_callback = Some(now);
        self.stats.callbacks += 1;
        let channels = channels as usize;
        let format = data.sample_format();
        let samples = match format {
            SampleFormat::F32 => data
                .as_slice::<f32>()
                .map(|values| values.iter().map(|value| *value as f64).collect::<Vec<_>>()),
            SampleFormat::F64 => data.as_slice::<f64>().map(|values| values.to_vec()),
            SampleFormat::I16 => data
                .as_slice::<i16>()
                .map(|values| values.iter().map(|value| *value as f64 / 32768.0).collect()),
            SampleFormat::U16 => data.as_slice::<u16>().map(|values| {
                values
                    .iter()
                    .map(|value| (*value as f64 - 32768.0) / 32768.0)
                    .collect()
            }),
            SampleFormat::I32 => data.as_slice::<i32>().map(|values| {
                values
                    .iter()
                    .map(|value| *value as f64 / 2147483648.0)
                    .collect()
            }),
            SampleFormat::U32 => data.as_slice::<u32>().map(|values| {
                values
                    .iter()
                    .map(|value| (*value as f64 - 2147483648.0) / 2147483648.0)
                    .collect()
            }),
            other => {
                // No format guessing: endpoints that do not deliver a known
                // sample representation are explicit errors, not false audio.
                self.stats.callback_errors += 1;
                self.stats.stream_error =
                    Some(format!("unsupported capture sample format {other:?}"));
                signal.store(false, Ordering::Release);
                return;
            }
        };
        let Some(samples) = samples else {
            self.stats.callback_errors += 1;
            self.stats.stream_error = Some(format!(
                "CPAL raw buffer did not match reported format {format:?}"
            ));
            signal.store(false, Ordering::Release);
            return;
        };
        let (mono, non_finite) = downmix_interleaved(&samples, channels);
        self.stats.input_frames += mono.len() as u64;
        self.stats.non_finite_samples += non_finite;
        let mut resampler = match self.resampler.take() {
            Some(resampler)
                if (resampler.ratio * OUTPUT_SAMPLE_RATE as f64 - sample_rate as f64).abs()
                    < 0.5 =>
            {
                resampler
            }
            _ => StreamingResampler::new(sample_rate),
        };
        resampler.push(&mono, |value| {
            if !value.is_finite() {
                self.stats.non_finite_samples += 1;
                return;
            }
            self.stats.normalized_samples_produced += 1;
            self.stats.sum_squares += (value as f64) * (value as f64);
            self.stats.peak_absolute = self.stats.peak_absolute.max(value.abs());
            if self.first_nonzero.is_none() && value.abs() > 1e-7 {
                self.first_nonzero = Some(now);
                self.stats.first_nonzero_ms = Some(
                    self.first_nonzero
                        .and_then(|time| time.checked_duration_since(self.first_callback?))
                        .map_or(0.0, |duration| duration.as_secs_f64() * 1000.0),
                );
            }
            if self.output.len() == self.capacity {
                self.output.pop_front();
                self.stats.dropped_samples += 1;
            }
            self.output.push_back(value);
        });
        // Keep the streaming cursor across callbacks. Taking the resampler
        // out of `self` while the emitter borrows the queue avoids aliasing
        // and, more importantly, preserves continuity at callback edges.
        self.resampler = Some(resampler);
        self.stats.samples_buffered = self.output.len();
    }

    fn snapshot(&mut self) -> CaptureStats {
        let mut result = self.stats.clone();
        result.samples_buffered = self.output.len();
        result.first_nonzero_ms = match (self.first_callback, self.first_nonzero) {
            (Some(first), Some(signal)) => signal
                .checked_duration_since(first)
                .map(|duration| duration.as_secs_f64() * 1000.0),
            _ => None,
        };
        result.last_callback_ms = match (self.first_callback, self.last_callback) {
            (Some(first), Some(last)) => last
                .checked_duration_since(first)
                .map(|duration| duration.as_secs_f64() * 1000.0),
            _ => None,
        };
        result
    }
}

/// Downmix complete interleaved frames by averaging all channels.  A frame
/// containing a non-finite sample is replaced by silence instead of allowing
/// NaN/Inf to propagate into RMS, VAD, or the resampler; the count is surfaced
/// in probe statistics.  Trailing samples that do not form a complete frame
/// are deliberately ignored rather than shifting channel boundaries.
fn downmix_interleaved(samples: &[f64], channels: usize) -> (Vec<f32>, u64) {
    if channels == 0 {
        return (Vec::new(), 0);
    }
    let mut mono = Vec::with_capacity(samples.len() / channels);
    let mut non_finite = 0_u64;
    for frame in samples.chunks_exact(channels) {
        let mut sum = 0.0;
        let mut finite = true;
        for value in frame {
            if value.is_finite() {
                sum += value;
            } else {
                finite = false;
                non_finite += 1;
            }
        }
        mono.push(if finite {
            (sum / channels as f64) as f32
        } else {
            0.0
        });
    }
    (mono, non_finite)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stereo_downmix_preserves_common_signal_and_avoids_nan() {
        let (mono, invalid) = downmix_interleaved(&[0.5, 0.25, 1.0, -1.0, f64::NAN, 0.4, 0.3], 2);
        assert_eq!(invalid, 1);
        assert_eq!(mono, vec![0.375, 0.0, 0.0]);
    }

    #[test]
    fn streaming_resampler_48k_to_16k_keeps_duration_and_wave_shape() {
        let mut resampler = StreamingResampler::new(48_000);
        let mut output = Vec::new();
        let input: Vec<f32> = (0..48_000)
            .map(|index| (std::f32::consts::TAU * 440.0 * index as f32 / 48_000.0).sin())
            .collect();
        resampler.push(&input, |sample| output.push(sample));
        assert_eq!(output.len(), 16_000);
        assert!(output.iter().all(|sample| sample.is_finite()));
        assert!(output.iter().copied().fold(0.0_f32, f32::max) > 0.97);
    }

    #[test]
    fn cursor_survives_callback_boundaries_without_gaps_or_duplicate_time() {
        let mut resampler = StreamingResampler::new(44_100);
        let mut output = Vec::new();
        let input = vec![0.25_f32; 44_100];
        for chunk in input.chunks(441) {
            resampler.push(chunk, |sample| output.push(sample));
        }
        assert!(
            (15_999..=16_001).contains(&output.len()),
            "got {}",
            output.len()
        );
        assert!(output.iter().all(|sample| (*sample - 0.25).abs() < 1e-6));
    }

    #[test]
    fn resampler_accepts_native_16k_without_extra_interpolation() {
        let mut resampler = StreamingResampler::new(16_000);
        let mut output = Vec::new();
        resampler.push(&[0.1, 0.2, 0.3, 0.4], |sample| output.push(sample));
        // The streaming cursor emits the previous sample once the next one
        // provides an interpolation bracket; at a 1:1 ratio every original
        // sample is delivered exactly once with a one-sample trailing cursor.
        assert_eq!(output, vec![0.1, 0.2, 0.3, 0.4]);
    }
}
