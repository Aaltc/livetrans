use livetrans_vad::{GateState, ProbabilityModel, SpeechGate, VadConfig, VadError, WINDOW_SAMPLES};
use std::collections::VecDeque;

struct ScheduledModel {
    reset_calls: usize,
    scheduled: VecDeque<f32>,
}

impl ScheduledModel {
    fn new(schedule: &[f32]) -> Self {
        Self {
            reset_calls: 0,
            scheduled: schedule.iter().copied().collect(),
        }
    }
}

impl ProbabilityModel for ScheduledModel {
    fn reset(&mut self) {
        self.reset_calls += 1;
    }

    fn probability(&mut self, _window: &[f32; WINDOW_SAMPLES]) -> Result<f32, VadError> {
        Ok(self.scheduled.pop_front().unwrap_or(0.1))
    }
}

fn scheduled_gate(schedule: &[f32]) -> SpeechGate<ScheduledModel> {
    SpeechGate::new(ScheduledModel::new(schedule), VadConfig::default()).unwrap()
}

fn windows(samples_per_window: usize, count: usize) -> Vec<f32> {
    vec![0.25; samples_per_window * count]
}

fn tone(value: f32, count: usize) -> Vec<f32> {
    vec![value; WINDOW_SAMPLES * count]
}

// Defaults: 32 ms windows, threshold 0.5, negative threshold 0.35,
// min speech 250 ms (8 windows), min silence 500 ms (16 windows),
// pre-roll/pad 200 ms (100 ms = 3200 samples).

#[test]
fn silence_never_releases_audio_or_endpoint() {
    let mut gate = scheduled_gate(&[0.1; 20]);
    let update = gate.process(&windows(WINDOW_SAMPLES, 20)).unwrap();
    assert!(update.audio.is_empty());
    assert!(!update.speech_active);
    assert!(!update.speech_started);
    assert!(!update.speech_ended);
    assert!(!update.speech_detected);
    assert_eq!(gate.state(), GateState::Idle);
    assert_eq!(update.probability, 0.1);
    assert_eq!(update.speech_ms, 0);
    assert_eq!(update.silence_ms, 0);
}

#[test]
fn short_noise_below_min_speech_is_withheld() {
    let mut schedule = vec![0.9; 6];
    schedule.extend(vec![0.1; 15]);
    let mut gate = scheduled_gate(&schedule);
    let update = gate.process(&windows(WINDOW_SAMPLES, 21)).unwrap();
    assert!(update.audio.is_empty());
    assert!(!update.speech_started);
    assert!(!update.speech_ended);
    assert!(!update.speech_active);
    // Candidate windows are marked detected before they are rejected, matching
    // the original gate's aggregate update contract.
    assert!(update.speech_detected);
    assert_eq!(gate.state(), GateState::Idle);
}

#[test]
fn rejected_onset_preserves_every_pre_roll_sample() {
    let mut schedule = vec![0.1; 10];
    schedule.extend([0.9, 0.9, 0.1, 0.1]);
    schedule.extend([0.9; 8]);
    let mut gate = scheduled_gate(&schedule);
    let pcm: Vec<_> = (0..schedule.len() * WINDOW_SAMPLES)
        .map(|n| n as f32 / 16384.)
        .collect();
    let mut actual = Vec::new();
    for block in pcm.chunks(317) {
        actual.extend(gate.process(block).unwrap().audio);
    }
    let expected = &pcm[14 * WINDOW_SAMPLES - 3200..];
    assert_eq!(actual.len(), expected.len());
    assert_eq!(expected.iter().zip(actual).position(|(a, b)| *a != b), None);
}

#[test]
fn confirmation_releases_pre_roll_and_all_candidate_audio() {
    let mut schedule = vec![0.1; 10];
    schedule.extend(vec![0.9; 8]);
    schedule.extend(vec![0.1; 2]);
    let mut gate = scheduled_gate(&schedule);
    let mut audio = tone(0.1, 10);
    audio.extend(tone(0.9, 8));
    audio.extend(tone(0.1, 2));
    let update = gate.process(&audio).unwrap();
    assert!(update.speech_started);
    assert!(!update.speech_ended);
    assert!(update.speech_active);
    assert!(update.speech_detected);
    assert_eq!(gate.state(), GateState::Speaking);
    // 200 ms pre-roll + the 256 ms confirmation candidate + two trailing
    // windows which are still part of the confirmed utterance.
    assert_eq!(update.audio.len(), 3_200 + 10 * WINDOW_SAMPLES);
    assert!(update.audio[..3_200].iter().all(|&sample| sample == 0.1));
    assert!(
        update.audio[3_200..3_200 + 8 * WINDOW_SAMPLES]
            .iter()
            .all(|&sample| sample == 0.9)
    );
    assert!(
        update.audio[3_200 + 8 * WINDOW_SAMPLES..]
            .iter()
            .all(|&sample| sample == 0.1)
    );
    // speech_ms counts confirmed candidate samples at promotion, then
    // positive post-promotion windows; neither trailing negative window does.
    assert_eq!(update.speech_ms, 256);
    assert_eq!(update.silence_ms, 64);
    assert_eq!(update.probability, 0.1);
}

#[test]
fn short_pause_does_not_split_and_long_pause_has_exact_padding_trim() {
    let mut schedule = vec![0.1; 10];
    schedule.extend(vec![0.9; 30]);
    schedule.extend(vec![0.1; 10]);
    schedule.extend(vec![0.9; 12]);
    schedule.extend(vec![0.1; 20]);
    let mut gate = scheduled_gate(&schedule);
    let mut audio = tone(0.1, 10);
    audio.extend(tone(0.9, 30));
    audio.extend(tone(0.1, 10));
    audio.extend(tone(0.9, 12));
    audio.extend(tone(0.1, 20));
    let update = gate.process(&audio).unwrap();
    assert!(update.speech_started);
    assert!(update.speech_ended);
    assert!(!update.speech_active);
    assert_eq!(gate.state(), GateState::Idle);
    // The 64 ms short pause is followed by a 32 ms positive window which
    // resets the silence counter. Endpoint fires on the 16th of the final
    // negative windows; the remaining idle windows do not add to the counter.
    assert_eq!(update.silence_ms, 512);
    // Endpoint occurs on the 16th negative window. 512 ms trailing silence
    // minus 200 ms desired padding leaves 312 ms of surplus to trim.
    assert_eq!(update.trim_tail_samples, 4_992);
    // Emitted: pre-roll + 30 positive + 10 pause + 12 positive + 16 endpoint
    // windows. The four windows after endpoint are withheld in the idle state.
    assert_eq!(update.audio.len(), 3_200 + 68 * WINDOW_SAMPLES);
    assert!(update.audio[..3_200].iter().all(|&sample| sample == 0.1));
    assert!(
        update.audio[3_200..3_200 + 30 * WINDOW_SAMPLES]
            .iter()
            .all(|&sample| sample == 0.9)
    );
}

#[test]
fn hysteresis_band_holds_speaking_until_negative_probability() {
    let mut schedule = vec![0.9; 10];
    // 0.4 is below the start threshold but above the 0.35 negative threshold.
    schedule.extend(vec![0.4; 30]);
    let mut gate = scheduled_gate(&schedule);
    let held = gate.process(&windows(WINDOW_SAMPLES, 40)).unwrap();
    assert!(held.speech_active);
    assert!(!held.speech_ended);
    assert_eq!(held.silence_ms, 0);
    assert_eq!(held.audio.len(), 40 * WINDOW_SAMPLES);
    assert_eq!(held.probability, 0.4);

    let mut schedule = vec![0.9; 10];
    schedule.extend(vec![0.4; 4]);
    schedule.extend(vec![0.3; 16]);
    let mut gate = scheduled_gate(&schedule);
    let ended = gate.process(&windows(WINDOW_SAMPLES, 30)).unwrap();
    assert!(ended.speech_ended);
    assert_eq!(ended.silence_ms, 512);
    assert_eq!(ended.trim_tail_samples, 4_992);
}

#[test]
fn candidate_hysteresis_extends_candidate_instead_of_dropping() {
    let mut schedule = vec![0.1; 10];
    schedule.extend(vec![0.9; 3]);
    schedule.extend(vec![0.4; 5]);
    schedule.extend(vec![0.1; 2]);
    let mut gate = scheduled_gate(&schedule);
    let update = gate.process(&windows(WINDOW_SAMPLES, 20)).unwrap();
    // 3 positive + 5 hysteresis-band windows reach the eight-window minimum.
    assert!(update.speech_started);
    assert_eq!(gate.state(), GateState::Speaking);
    assert_eq!(update.audio.len(), 3_200 + 10 * WINDOW_SAMPLES);
    assert_eq!(update.silence_ms, 64);
}

#[test]
fn reset_returns_gate_and_model_to_silence() {
    let mut gate = scheduled_gate(&[0.9; 12]);
    // construction does not call reset on the supplied model
    assert_eq!(gate.model().reset_calls, 0);
    gate.process(&windows(WINDOW_SAMPLES, 12)).unwrap();
    assert_eq!(gate.state(), GateState::Speaking);
    gate.reset();
    assert_eq!(gate.state(), GateState::Idle);
    assert_eq!(gate.model().reset_calls, 1);
    assert_eq!(gate.pending_input_len(), 0);
    assert_eq!(gate.last_probability(), 0.0);
    let update = gate.process(&windows(WINDOW_SAMPLES, 4)).unwrap();
    assert!(update.audio.is_empty());
    assert!(!update.speech_active);
}

#[test]
fn flush_classifies_partial_window_without_inventing_samples() {
    let mut schedule = vec![0.1; 10];
    schedule.extend(vec![0.9; 8]);
    let mut gate = scheduled_gate(&schedule);
    gate.process(&tone(0.1, 10)).unwrap();
    let audio = tone(0.9, 8);
    let confirmed_samples = 7 * WINDOW_SAMPLES + 480;
    let before_flush = gate.process(&audio[..confirmed_samples]).unwrap();
    assert!(!before_flush.speech_started);
    assert_eq!(gate.pending_input_len(), 480);
    let update = gate.flush().unwrap();
    assert!(update.speech_started);
    assert_eq!(update.audio.len(), 3_200 + confirmed_samples);
    assert!(update.audio[..3_200].iter().all(|&sample| sample == 0.1));
    assert!(update.audio[3_200..].iter().all(|&sample| sample == 0.9));
    assert_eq!(gate.pending_input_len(), 0);
    // A second flush has nothing left to classify.
    let empty = gate.flush().unwrap();
    assert!(empty.audio.is_empty());
    assert!(!empty.speech_started);
}

#[test]
fn arbitrary_pcm_chunking_matches_single_process_call() {
    let mut schedule = vec![0.9; 30];
    schedule.extend(vec![0.1; 30]);
    let mut whole = scheduled_gate(&schedule);
    let all = windows(WINDOW_SAMPLES, 60);
    let whole_update = whole.process(&all).unwrap();

    let mut split = scheduled_gate(&schedule);
    let mut combined = Vec::new();
    let mut started = false;
    let mut ended = false;
    let mut offset = 0;
    let chunks = [1usize, 13, 498, 512, 777, 1024, 2048];
    let mut index = 0;
    while offset < all.len() {
        let size = chunks[index % chunks.len()].min(all.len() - offset);
        let update = split.process(&all[offset..offset + size]).unwrap();
        combined.extend(update.audio);
        started |= update.speech_started;
        ended |= update.speech_ended;
        offset += size;
        index += 1;
    }
    let flushed = split.flush().unwrap();
    combined.extend(flushed.audio);
    assert_eq!(combined, whole_update.audio);
    assert_eq!(started, whole_update.speech_started);
    assert_eq!(ended, whole_update.speech_ended);
    assert_eq!(split.state(), whole.state());
    assert_eq!(split.last_probability(), whole.last_probability());
}

#[test]
fn post_endpoint_pre_roll_comes_from_trailing_audio_of_previous_utterance() {
    let mut schedule = vec![0.9; 10];
    schedule.extend(vec![0.1; 16]); // endpoint on the 16th negative window
    schedule.extend(vec![0.9; 8]); // fresh candidate with retained pre-roll
    let mut gate = scheduled_gate(&schedule);
    let first = gate.process(&windows(WINDOW_SAMPLES, 26)).unwrap();
    assert!(first.speech_ended);
    let second = gate.process(&windows(WINDOW_SAMPLES, 8)).unwrap();
    assert!(second.speech_started);
    assert_eq!(second.audio.len(), 3_200 + 8 * WINDOW_SAMPLES);
}

#[test]
fn rejects_invalid_gate_configuration() {
    for threshold in [0.0, 1.0, f32::NAN] {
        let result = SpeechGate::new(
            ScheduledModel::new(&[]),
            VadConfig {
                threshold,
                ..VadConfig::default()
            },
        );
        assert!(matches!(result, Err(VadError::InvalidConfig(_))));
    }
    for negative_threshold in [0.5, 0.7, f32::NAN] {
        let result = SpeechGate::new(
            ScheduledModel::new(&[]),
            VadConfig {
                negative_threshold: Some(negative_threshold),
                ..VadConfig::default()
            },
        );
        assert!(matches!(result, Err(VadError::InvalidConfig(_))));
    }
    let result = SpeechGate::new(
        ScheduledModel::new(&[]),
        VadConfig {
            min_speech_ms: 31,
            ..VadConfig::default()
        },
    );
    assert!(matches!(result, Err(VadError::InvalidConfig(_))));
    let result = SpeechGate::new(
        ScheduledModel::new(&[]),
        VadConfig {
            pad_ms: 501,
            ..VadConfig::default()
        },
    );
    assert!(matches!(result, Err(VadError::InvalidConfig(_))));
}

#[test]
fn meeting_fast_close_keeps_pad_and_rejects_uncertain_silence() {
    for (prob, early) in [(0.005, true), (0.10, false)] {
        let mut schedule = vec![0.95; 8];
        schedule.extend([prob; 19]);
        let mut gate = SpeechGate::new(
            ScheduledModel::new(&schedule),
            VadConfig {
                min_silence_ms: 600,
                pre_roll_ms: Some(300),
                ..Default::default()
            },
        )
        .unwrap();
        gate.enable_meeting_endpoint();
        let speech = gate.process(&tone(0.2, 8)).unwrap();
        assert!(speech.speech_started);
        let first = gate.process(&tone(0., 16)).unwrap();
        assert_eq!(first.speech_ended, early);
        let trim = if early {
            first.trim_tail_samples
        } else {
            let tail = gate.process(&tone(0., 3)).unwrap();
            assert!(tail.speech_ended);
            tail.trim_tail_samples
        };
        assert_eq!((if early { 16 } else { 19 }) * WINDOW_SAMPLES - trim, 3200);
    }
}
