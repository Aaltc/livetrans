use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::rc::Rc;

use livetrans_speaker::{
    SAMPLE_RATE, SpeakerChange, SpeakerDiarizer, SpeakerDiarizerConfig, SpeakerWindowEmbedder,
};

fn config() -> SpeakerDiarizerConfig {
    SpeakerDiarizerConfig {
        window_seconds: 0.4,
        hop_seconds: 0.4,
        threshold: 0.5,
        confirm_windows: 2,
        max_speakers: 4,
        min_speech_seconds: 0.2,
        ..SpeakerDiarizerConfig::default()
    }
}

fn vector(x: f32, y: f32) -> Option<Vec<f32>> {
    Some(vec![x, y])
}

struct SequenceEmbedder {
    queued: VecDeque<Option<Vec<f32>>>,
    calls: Rc<Cell<usize>>,
}

impl SpeakerWindowEmbedder for SequenceEmbedder {
    fn embed_window(&mut self, _pcm: &[f32]) -> Option<Vec<f32>> {
        self.calls.set(self.calls.get() + 1);
        self.queued
            .pop_front()
            .expect("diarizer requested an embedding outside the scripted sequence")
    }
}

fn scripted(
    cfg: SpeakerDiarizerConfig,
    values: Vec<Option<Vec<f32>>>,
) -> (SpeakerDiarizer<SequenceEmbedder>, Rc<Cell<usize>>) {
    let calls = Rc::new(Cell::new(0));
    let embedder = SequenceEmbedder {
        queued: values.into(),
        calls: calls.clone(),
    };
    (SpeakerDiarizer::new(embedder, cfg), calls)
}

fn loud(seconds: f64) -> Vec<f32> {
    vec![0.1_f32; (seconds * f64::from(SAMPLE_RATE)).round() as usize]
}

struct Stream {
    next_sample: i64,
}

impl Stream {
    fn new() -> Self {
        Self { next_sample: 0 }
    }

    fn feed(
        &mut self,
        diarizer: &mut SpeakerDiarizer<impl SpeakerWindowEmbedder>,
        samples: &[f32],
        speech_active: bool,
    ) {
        diarizer.add_audio(samples, self.next_sample, speech_active);
        self.next_sample += samples.len() as i64;
    }

    fn feed_loud(
        &mut self,
        diarizer: &mut SpeakerDiarizer<impl SpeakerWindowEmbedder>,
        seconds: f64,
    ) {
        self.feed(diarizer, &loud(seconds), true);
    }
}

fn switch(boundary: i64, speaker: usize, end: i64, previous: usize) -> SpeakerChange {
    SpeakerChange {
        boundary_sample: boundary,
        speaker_id: speaker,
        window_end_sample: end,
        initial: false,
        score: 1.0,
        previous_speaker_id: Some(previous),
    }
}

#[test]
fn defaults_validation_and_window_conversions_match_the_original() {
    let defaults = SpeakerDiarizerConfig::default();
    assert_eq!(defaults.window_samples(), 24_000);
    assert_eq!(defaults.hop_samples(), 4_000);
    assert_eq!(defaults.frame_samples(), 160);
    assert_eq!(defaults.min_speech_samples(), 8_000);
    assert!(defaults.validate().is_empty());

    let invalid = SpeakerDiarizerConfig {
        window_seconds: 0.39,
        hop_seconds: 0.04,
        threshold: 0.01,
        confirm_windows: 9,
        max_speakers: 33,
        boundary_lead_ms: 1_001.0,
        ..defaults
    };
    let errors = invalid.validate();
    assert_eq!(errors.len(), 6);
    assert!(errors.contains(&"speaker window must be 0.4-4 s".to_owned()));
    assert!(errors.contains(&"speaker hop must be 0.05 s to window".to_owned()));
    assert!(errors.contains(&"speaker threshold out of range".to_owned()));
    assert!(errors.contains(&"confirmWindows out of range".to_owned()));
    assert!(errors.contains(&"maxSpeakers out of range".to_owned()));
    assert!(errors.contains(&"boundaryLeadMs out of range".to_owned()));
}

#[test]
fn first_window_emits_initial_speaker_and_energy_gate_trims_silence() {
    let observed = Rc::new(RefCell::new(Vec::new()));
    let sink = observed.clone();
    let mut diarizer = SpeakerDiarizer::new(
        move |pcm: &[f32]| -> Option<Vec<f32>> {
            sink.borrow_mut().push(pcm.len());
            vector(1.0, 0.0)
        },
        config(),
    );
    let mut audio = vec![0.0_f32; 1_600];
    audio.extend(vec![0.1_f32; 3_200]);
    audio.extend(vec![0.0_f32; 1_600]);
    let mut stream = Stream::new();
    stream.feed(&mut diarizer, &audio, true);

    assert_eq!(*observed.borrow(), vec![3_200]);
    assert_eq!(diarizer.embedding_count(), 1);
    assert_eq!(diarizer.current_speaker(), Some(0));
    assert_eq!(diarizer.speaker_count(), 1);
    assert_eq!(
        diarizer.take_changes(),
        vec![SpeakerChange {
            boundary_sample: 3_200,
            speaker_id: 0,
            window_end_sample: 6_400,
            initial: true,
            score: 1.0,
            previous_speaker_id: None,
        }]
    );
}

#[test]
fn new_speaker_requires_confirmation_and_keeps_first_pending_boundary() {
    let values: Vec<Option<Vec<f32>>> = vec![
        vector(1.0, 0.0),
        vector(1.0, 0.0),
        vector(0.0, 1.0),
        vector(1.0, 0.0),
        vector(0.0, 1.0),
        vector(0.0, 1.0),
    ];
    let (mut diarizer, calls) = scripted(config(), values);
    let mut stream = Stream::new();

    stream.feed_loud(&mut diarizer, 0.4);
    assert_eq!(diarizer.take_changes().len(), 1);
    stream.feed_loud(&mut diarizer, 0.4);
    assert!(diarizer.take_changes().is_empty());
    stream.feed_loud(&mut diarizer, 0.4);
    assert_eq!(diarizer.pending_windows(), 1);
    assert_eq!(diarizer.current_speaker(), Some(0));
    assert_eq!(diarizer.speaker_count(), 2);
    assert!(diarizer.take_changes().is_empty());
    stream.feed_loud(&mut diarizer, 0.4);
    assert_eq!(diarizer.pending_windows(), 0);
    assert_eq!(diarizer.current_speaker(), Some(0));
    stream.feed_loud(&mut diarizer, 0.4);
    assert_eq!(diarizer.pending_windows(), 1);
    assert!(diarizer.take_changes().is_empty());
    stream.feed_loud(&mut diarizer, 0.4);

    assert_eq!(diarizer.current_speaker(), Some(1));
    assert_eq!(diarizer.switch_count(), 1);
    assert_eq!(diarizer.pending_windows(), 0);
    assert_eq!(diarizer.take_changes(), vec![switch(28_800, 1, 38_400, 0)]);
    assert_eq!(calls.get(), 6);
}

#[test]
fn same_speaker_clears_candidate_and_another_speaker_can_win_back() {
    let values: Vec<Option<Vec<f32>>> = vec![
        vector(1.0, 0.0),
        vector(0.0, 1.0),
        vector(1.0, 0.0),
        vector(0.0, 1.0),
        vector(0.0, 1.0),
        vector(1.0, 0.0),
        vector(1.0, 0.0),
    ];
    let (mut diarizer, _) = scripted(config(), values);
    let mut stream = Stream::new();
    stream.feed_loud(&mut diarizer, 0.4);
    assert_eq!(diarizer.take_changes().len(), 1);
    stream.feed_loud(&mut diarizer, 0.4);
    assert_eq!(diarizer.pending_windows(), 1);
    stream.feed_loud(&mut diarizer, 0.4);
    assert_eq!(diarizer.pending_windows(), 0);
    assert_eq!(diarizer.current_speaker(), Some(0));
    assert!(diarizer.take_changes().is_empty());
    stream.feed_loud(&mut diarizer, 0.4);
    stream.feed_loud(&mut diarizer, 0.4);
    assert_eq!(diarizer.take_changes(), vec![switch(22_400, 1, 32_000, 0)]);
    assert_eq!(diarizer.current_speaker(), Some(1));
    stream.feed_loud(&mut diarizer, 0.4);
    stream.feed_loud(&mut diarizer, 0.4);
    assert_eq!(diarizer.current_speaker(), Some(0));
    assert_eq!(diarizer.take_changes(), vec![switch(35_200, 0, 44_800, 1)]);
    assert_eq!(diarizer.speaker_count(), 2);
    assert_eq!(diarizer.switch_count(), 2);
}

#[test]
fn a_below_threshold_resemblance_does_not_schedule_a_switch() {
    let cfg = SpeakerDiarizerConfig {
        threshold: 0.9,
        max_speakers: 2,
        ..config()
    };
    let values = vec![
        vector(1.0, 0.0),
        vector(0.0, 1.0),
        vector(0.0, 1.0),
        vector(0.8, 0.6),
        vector(0.8, 0.6),
        vector(0.8, 0.6),
    ];
    let (mut diarizer, _) = scripted(cfg, values);
    let mut stream = Stream::new();
    for _ in 0..3 {
        stream.feed_loud(&mut diarizer, 0.4);
    }
    let _ = diarizer.take_changes();
    assert_eq!(diarizer.current_speaker(), Some(1));
    for _ in 0..3 {
        stream.feed_loud(&mut diarizer, 0.4);
        assert_eq!(diarizer.pending_windows(), 0);
    }
    assert_eq!(diarizer.current_speaker(), Some(1));
    assert_eq!(diarizer.switch_count(), 1);
    assert_eq!(diarizer.speaker_count(), 2);
    assert!(diarizer.take_changes().is_empty());
}

#[test]
fn max_speakers_prevents_new_cluster_and_low_confidence_does_not_switch() {
    let cfg = SpeakerDiarizerConfig {
        max_speakers: 1,
        ..config()
    };
    let values = vec![
        vector(1.0, 0.0),
        vector(1.0, 0.0),
        vector(0.0, 1.0),
        vector(0.0, 1.0),
        vector(0.0, 1.0),
    ];
    let (mut diarizer, _) = scripted(cfg, values);
    let mut stream = Stream::new();
    for _ in 0..5 {
        stream.feed_loud(&mut diarizer, 0.4);
        assert_eq!(diarizer.pending_windows(), 0);
    }
    assert_eq!(diarizer.speaker_count(), 1);
    assert_eq!(diarizer.current_speaker(), Some(0));
    assert_eq!(diarizer.switch_count(), 0);
    assert_eq!(diarizer.embedding_count(), 5);
}

#[test]
fn silence_and_inactive_gate_skip_embedding_then_speech_recovers() {
    let values = vec![vector(1.0, 0.0), vector(0.0, 1.0), vector(0.0, 1.0)];
    let (mut diarizer, calls) = scripted(config(), values);
    let mut stream = Stream::new();
    stream.feed_loud(&mut diarizer, 0.4);
    assert_eq!(calls.get(), 1);
    assert_eq!(diarizer.take_changes().len(), 1);
    stream.feed(&mut diarizer, &loud(0.4), false);
    assert_eq!(calls.get(), 1);
    assert_eq!(diarizer.ineligible_windows(), 1);
    stream.feed(&mut diarizer, &vec![0.001_f32; 6_400], true);
    assert_eq!(calls.get(), 1);
    assert_eq!(diarizer.ineligible_windows(), 2);
    stream.feed_loud(&mut diarizer, 0.4);
    stream.feed_loud(&mut diarizer, 0.4);
    assert_eq!(calls.get(), 3);
    assert_eq!(diarizer.current_speaker(), Some(1));
    assert_eq!(diarizer.switch_count(), 1);
    assert_eq!(diarizer.take_changes(), vec![switch(22_400, 1, 32_000, 0)]);
}

#[test]
fn invalid_embeddings_count_as_failures_and_disable_after_the_limit() {
    let cfg = SpeakerDiarizerConfig {
        max_consecutive_failures: 2,
        ..config()
    };
    let (mut diarizer, calls) = scripted(cfg, vec![vector(1.0, 0.0), None, vector(0.0, 0.0)]);
    let mut stream = Stream::new();
    stream.feed_loud(&mut diarizer, 0.4);
    assert_eq!(diarizer.current_speaker(), Some(0));
    stream.feed_loud(&mut diarizer, 0.4);
    assert_eq!(diarizer.embedding_failures(), 1);
    assert!(!diarizer.is_disabled());
    stream.feed_loud(&mut diarizer, 0.4);
    assert_eq!(diarizer.embedding_failures(), 2);
    assert!(diarizer.is_disabled());
    assert_eq!(diarizer.current_speaker(), Some(0));
    for _ in 0..2 {
        stream.feed_loud(&mut diarizer, 0.4);
    }
    assert_eq!(calls.get(), 3);
    assert_eq!(diarizer.embedding_count(), 1);
}

#[test]
fn failed_probe_clears_pending_but_a_valid_embedding_recovers() {
    let values = vec![
        vector(1.0, 0.0),
        vector(0.0, 1.0),
        None,
        vector(0.0, 1.0),
        vector(0.0, 1.0),
    ];
    let cfg = SpeakerDiarizerConfig {
        max_consecutive_failures: 3,
        ..config()
    };
    let (mut diarizer, _) = scripted(cfg, values);
    let mut stream = Stream::new();
    stream.feed_loud(&mut diarizer, 0.4);
    assert_eq!(diarizer.embedding_count(), 1);
    assert_eq!(diarizer.take_changes().len(), 1);
    stream.feed_loud(&mut diarizer, 0.4);
    assert_eq!(diarizer.embedding_count(), 2);
    assert_eq!(diarizer.pending_windows(), 1);
    stream.feed_loud(&mut diarizer, 0.4);
    assert_eq!(diarizer.embedding_failures(), 1);
    assert_eq!(diarizer.pending_windows(), 0);
    stream.feed_loud(&mut diarizer, 0.4);
    assert_eq!(diarizer.embedding_count(), 3);
    assert_eq!(diarizer.pending_windows(), 1);
    stream.feed_loud(&mut diarizer, 0.4);
    assert_eq!(diarizer.current_speaker(), Some(1));
    assert_eq!(diarizer.embedding_failures(), 1);
    assert_eq!(diarizer.take_changes(), vec![switch(22_400, 1, 32_000, 0)]);
}

#[test]
fn discontinuity_drops_audio_and_pending_but_keeps_known_speakers() {
    let values = vec![
        vector(1.0, 0.0),
        vector(0.0, 1.0),
        vector(0.0, 1.0),
        vector(0.0, 1.0),
    ];
    let (mut diarizer, _) = scripted(config(), values);
    let mut stream = Stream::new();
    stream.feed_loud(&mut diarizer, 0.4);
    assert_eq!(diarizer.take_changes().len(), 1);
    stream.feed_loud(&mut diarizer, 0.4);
    assert_eq!(diarizer.pending_windows(), 1);

    // Same logical source resumes after a gap of 0.2 s.
    let resumed_at = stream.next_sample + 3_200;
    diarizer.add_audio(&loud(0.4), resumed_at, true);
    assert_eq!(diarizer.pending_windows(), 1);
    assert_eq!(diarizer.current_speaker(), Some(0));
    assert!(diarizer.take_changes().is_empty());
    diarizer.add_audio(&loud(0.4), resumed_at + 6_400, true);
    assert_eq!(diarizer.current_speaker(), Some(1));
    assert_eq!(diarizer.speaker_count(), 2);
    assert_eq!(diarizer.take_changes(), vec![switch(19_200, 1, 28_800, 0)]);
}
