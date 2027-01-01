//! Whisper preprocessing and decoder limits for independent CT2 audio chunks.
use anyhow::{Result, ensure};
use mel_spec::{mel::SparseMelFilterbank, stft::Spectrogram};
use ndarray::{Array2, Array3, s};

pub(super) fn extract(
    samples: &[f32],
    chunk_size: usize,
    frames: usize,
    fft: usize,
    hop: usize,
    filters: &Array2<f64>,
) -> Result<Array3<f32>> {
    ensure!(
        chunk_size > 0 && hop > 0 && fft >= 2,
        "invalid Whisper window"
    );
    let half = fft / 2;
    ensure!(filters.ncols() == half + 1, "invalid Whisper filter width");
    ensure!(
        samples.len().min(chunk_size) / hop <= frames,
        "insufficient Whisper frames"
    );

    let bands = filters.nrows();
    let mut out = Array3::zeros((samples.len().div_ceil(chunk_size), bands, frames));
    let bank = SparseMelFilterbank::from_dense(filters);
    // Supply a complete, centered window to each FFT. The stride between
    // windows is hop, not the FFT size, and no state crosses a chunk boundary.
    let mut stft = Spectrogram::new(fft, fft);
    let mut power = vec![0.; half + 1];
    let mut energies = vec![0.; bands];
    for (chunk, mut dest) in samples.chunks(chunk_size).zip(out.outer_iter_mut()) {
        let content = chunk.len() / hop;
        if content == 0 {
            continue;
        }
        // faster-whisper adds one hop of silence before reflect padding.
        let mut padded = Vec::with_capacity(chunk.len() + hop + fft);
        let period = 2 * (chunk.len() + hop - 1);
        let reflect = |i: usize| {
            let k = i % period;
            chunk.get(k.min(period - k)).copied().unwrap_or(0.)
        };
        padded.extend((1..=half).rev().map(reflect));
        padded.extend_from_slice(chunk);
        padded.resize(padded.len() + hop, 0.);
        padded.extend((chunk.len() + hop..chunk.len() + hop + half).map(reflect));

        // The extra frame participates in normalization, but the encoder
        // receives only content frames, followed by literal zero features.
        let mut peak = -10.0_f32;
        for i in 0..=content {
            let start = i * hop;
            let spectrum = stft
                .add(&padded[start..start + fft])
                .expect("complete FFT window");
            for (p, bin) in power.iter_mut().zip(spectrum.iter()) {
                *p = bin.norm_sqr();
            }
            bank.project_power_f64(&power, &mut energies);
            for (band, energy) in energies.iter().enumerate() {
                let log = energy.max(1e-10).log10() as f32;
                peak = peak.max(log);
                if i < content {
                    dest[[band, i]] = log;
                }
            }
        }
        dest.slice_mut(s![.., ..content])
            .mapv_inplace(|v| (v.max(peak - 8.) + 4.) / 4.);
    }
    Ok(out)
}

/// CT2 counts prefilled prompt tokens against its context limit. Derive the
/// total limit only after tokenization, leaving the initial prompt intact.
pub(super) fn max_length(samples: usize, rate: usize, prompt_len: usize, limit: usize) -> usize {
    // Allow ten tokens per second plus ten for timestamps and short phrases.
    let budget = samples.saturating_mul(10).div_ceil(rate) + 10;
    let prefilled = prompt_len.saturating_sub(1);
    limit.min(budget + budget.max(prefilled))
}
