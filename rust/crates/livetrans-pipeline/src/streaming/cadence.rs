//! Sample-based draft scheduling from Worker.feed / CppWorker._sync_device.
//! Counters belong to an utterance. The learned interval belongs to the model.
pub(super) const MAX_WINDOW: usize = 288_000;

#[derive(Debug)]
pub(super) struct Cadence {
    first: usize,
    baseline: usize,
    pub(super) lookahead: f64,
    pub(super) step: usize,
    since_decode: usize,
    decoded: bool,
}

impl Cadence {
    pub(super) fn new(cpu: bool, turbo: bool) -> Self {
        let (first, baseline, lookahead) = match (cpu, turbo) {
            (true, _) => (8000, 16000, 0.45),
            (false, true) => (8000, 12800, 0.45),
            (false, false) => (4800, 9600, 0.35),
        };
        Self {
            first,
            baseline,
            lookahead,
            step: baseline,
            since_decode: 0,
            decoded: false,
        }
    }

    pub(super) fn live(cpu: bool, turbo: bool) -> Self {
        // Count complete 32 ms Silero windows, including pre-roll. Very short
        // prefixes often produce either silence or a speculative completion.
        // Keep the first draft responsive. Later passes encode the entire
        // growing turn, so wait for 1.28–1.344 s of new samples. Endpoints
        // bypass this clock and always use the full model.
        let (first_windows, step_windows) = match (cpu, turbo) {
            (false, false) => (22, 40),
            (false, true) => (20, 42),
            (true, false) => (24, 40),
            (true, true) => (42, 34),
        };
        Self {
            first: first_windows * 512,
            baseline: step_windows * 512,
            step: step_windows * 512,
            ..Self::new(cpu, turbo)
        }
    }

    pub(super) fn with_base_opening(mut self) -> Self {
        // Keep the 768 ms and 2.4 s drafts lightweight on CPU Large.
        // The full model still owns every endpoint and longer windows.
        self.first = 24 * 512;
        self.baseline = 51 * 512;
        self.step = self.baseline;
        self
    }

    pub(super) fn reset(&mut self) {
        self.since_decode = 0;
        self.decoded = false;
    }

    pub(super) fn consume(&mut self, buffer: &mut Vec<f32>, released: &[f32], trim: usize) {
        self.since_decode += released.len();
        buffer.extend_from_slice(released);
        // Silence can span many releases. Trim the complete VAD window.
        buffer.truncate(buffer.len().saturating_sub(trim));
    }

    pub(super) fn due(&self, samples: usize, deferred: bool) -> bool {
        !deferred
            && if self.decoded {
                samples >= 1600 && self.since_decode >= self.step
            } else {
                samples >= self.first && self.since_decode >= 1600
            }
    }

    pub(super) fn near_boundary(&self, samples: usize, window_ms: u64, open_prefix: bool) -> bool {
        let audio_ms = samples as u64 / 16;
        // Leave room for the next word on the first timeout-driven break.
        // An earlier confirmed transition or a VAD endpoint bypasses this.
        let timeout = super::SubtitleBuffer::DEFAULT_BASE_MAX_WAIT_MS as u64;
        let approaching =
            open_prefix && (timeout.saturating_sub(600)..timeout + 160).contains(&audio_ms);
        // A long CPU pass can block the complete window for several seconds.
        // Reserve up to three quarters of the learned interval for the final.
        let reserve = (self.step as u64 * 3 / 64).clamp(600, 1400);
        approaching || audio_ms + reserve >= window_ms
    }

    pub(super) fn record(&mut self, elapsed_ms: u64) {
        // Match Python's two int() truncations and order of float operations.
        let target = ((elapsed_ms as f64 * 1.25) as usize).clamp(self.baseline / 16, 2000);
        self.step = (self.step as f64 * 0.7 + (target * 16) as f64 * 0.3) as usize;
        self.decoded = true;
        self.since_decode = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preview_window_and_update_period_are_independent() {
        for (mut clock, first, step) in [
            (Cadence::live(false, false), 704, 1280),
            (Cadence::live(false, true), 640, 1344),
            (Cadence::live(true, false), 768, 1280),
            (Cadence::live(true, true).with_base_opening(), 768, 1632),
        ] {
            let mut audio = Vec::new();
            clock.consume(&mut audio, &vec![0.; first * 16], 0);
            assert!(!clock.due(audio.len() - 1, false));
            assert!(clock.due(audio.len(), false));
            clock.record(60);
            clock.consume(&mut audio, &vec![0.; step * 16 - 512], 0);
            assert!(!clock.due(audio.len(), false));
            clock.consume(&mut audio, &[0.; 512], 0);
            assert!(!clock.due(audio.len(), true));
            assert!(clock.due(audio.len(), false));
            clock.reset();
            assert!(!clock.due(audio.len(), false));
        }
    }

    #[test]
    fn large_cpu_reserves_the_endpoint_and_only_waits_on_an_open_prefix() {
        let mut clock = Cadence::live(true, true);
        assert!(!clock.near_boundary(2560 * 16, 12000, true));
        assert!(clock.near_boundary(4096 * 16, 12000, true));
        assert!(!clock.near_boundary(4096 * 16, 12000, false));
        assert!(!clock.near_boundary(4416 * 16, 12000, true));
        assert!(!clock.near_boundary(10880 * 16, 12000, false));
        for _ in 0..5 {
            clock.record(3000);
        }
        assert!(clock.near_boundary(10880 * 16, 12000, false));
    }

    #[test]
    fn live_cpu_respects_backpressure_and_adapts_after_slow_passes() {
        let mut cadence = Cadence::live(true, true);
        let mut audio = Vec::new();
        cadence.consume(&mut audio, &[0.; 8192], 0);
        assert!(!cadence.due(audio.len(), false));
        cadence.consume(&mut audio, &[0.; 13312], 0);
        assert!(cadence.due(audio.len(), false));
        cadence.record(700);
        cadence.consume(&mut audio, &[0.; 17408], 0);
        assert!(audio.len() >= 2400 * 16);
        assert!(!cadence.due(audio.len(), true));
        assert!(cadence.due(audio.len(), false));
        cadence.record(2000);
        assert!(cadence.step > 17408);
    }
}
