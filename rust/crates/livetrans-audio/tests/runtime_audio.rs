//! Opt-in hardware integration test for the owned audio runtime.
//!
//! Run with `LIVETRANS_REAL_AUDIO_RUNTIME=1` on a Windows desktop with a
//! microphone.  Without the variable this is a normal (fast) green test so
//! headless CI and `cargo test --workspace` do not open capture devices.

use std::thread;
use std::time::{Duration, Instant};

use livetrans_audio::{
    AudioEvent, AudioRuntime, AudioSource, CaptureRunState, DEFAULT_CAPACITY_SAMPLES,
};

fn hardware_enabled() -> bool {
    std::env::var("LIVETRANS_REAL_AUDIO_RUNTIME").as_deref() == Ok("1")
}

fn drain_available(runtime: &AudioRuntime, expected: &mut u64, allow_pcm: bool) -> usize {
    let mut pcm_count = 0;
    loop {
        match runtime.try_recv() {
            Ok(AudioEvent::Pcm {
                stream_id,
                start_sample,
                samples,
            }) => {
                if !allow_pcm {
                    panic!("PCM arrived while capture should be quiet: stream={stream_id}");
                }
                assert!(
                    stream_id >= 1,
                    "PCM must belong to an explicitly started stream"
                );
                if stream_id == 1 {
                    assert_eq!(
                        start_sample, *expected,
                        "stream 1 offsets must be contiguous"
                    );
                    *expected += samples.len() as u64;
                }
                pcm_count += 1;
            }
            Ok(AudioEvent::Started { .. } | AudioEvent::StateChanged { .. }) => {}
            Err(std::sync::mpsc::TryRecvError::Empty) => break,
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                panic!("runtime event channel disconnected unexpectedly")
            }
        }
    }
    pcm_count
}

#[test]
fn real_microphone_pause_resume_switch_and_stop_keep_single_stream_ordering() {
    if !hardware_enabled() {
        eprintln!("skipped: set LIVETRANS_REAL_AUDIO_RUNTIME=1 to exercise WASAPI");
        return;
    }

    let runtime = AudioRuntime::start(AudioSource::Microphone, DEFAULT_CAPACITY_SAMPLES)
        .expect("open default microphone through Rust runtime");
    let initial = runtime.status();
    assert_eq!(initial.stream_id, 1);
    assert_eq!(initial.source, AudioSource::Microphone);
    assert_eq!(initial.state, CaptureRunState::Running);
    assert!(initial.healthy);

    let deadline = Instant::now() + Duration::from_secs(4);
    let mut saw_started = false;
    let mut next_stream_1_sample = 0_u64;
    let mut pcm_samples = 0_u64;
    while Instant::now() < deadline && (!saw_started || pcm_samples < 1_600) {
        match runtime.recv_timeout(Duration::from_millis(150)) {
            Ok(AudioEvent::Started {
                stream_id,
                descriptor,
            }) => {
                assert_eq!(stream_id, 1);
                assert_eq!(descriptor.source, AudioSource::Microphone);
                assert_eq!(descriptor.output_sample_rate, 16_000);
                assert_eq!(descriptor.output_channels, 1);
                saw_started = true;
            }
            Ok(AudioEvent::Pcm {
                stream_id,
                start_sample,
                samples,
            }) => {
                assert_eq!(stream_id, 1);
                assert_eq!(start_sample, next_stream_1_sample);
                next_stream_1_sample += samples.len() as u64;
                pcm_samples += samples.len() as u64;
            }
            Ok(AudioEvent::StateChanged { state, .. }) => {
                panic!("unexpected state before pause: {state:?}");
            }
            Err(error) => panic!("microphone produced no usable PCM: {error}"),
        }
    }
    assert!(saw_started, "Started event was not delivered");
    assert!(
        pcm_samples >= 1_600,
        "expected at least 100 ms of 16 kHz microphone PCM, got {pcm_samples}"
    );
    assert_eq!(
        runtime.metrics().delivered_samples,
        next_stream_1_sample,
        "metrics must match consumed PCM offsets"
    );

    runtime.pause().expect("pause capture");
    assert_eq!(runtime.status().state, CaptureRunState::Paused);
    assert!(
        runtime.status().healthy,
        "pause without a device error stays healthy"
    );

    // The acknowledgement is sent after the worker has drained the native
    // tail.  Allow any callback already in flight to settle, then require a
    // genuinely quiet stream while paused.
    thread::sleep(Duration::from_millis(160));
    drain_available(&runtime, &mut next_stream_1_sample, true);
    let paused_metrics = runtime.metrics();
    assert_eq!(paused_metrics.faults, 0);
    assert_eq!(
        paused_metrics.endpoint_changes, 0,
        "a stable default endpoint must survive periodic identity checks and pause"
    );
    assert_eq!(paused_metrics.backpressure_dropped_samples, 0);
    for _ in 0..4 {
        thread::sleep(Duration::from_millis(75));
        assert_eq!(
            drain_available(&runtime, &mut next_stream_1_sample, false),
            0,
            "paused stream must not keep emitting PCM"
        );
        assert_eq!(
            runtime.metrics().delivered_samples,
            paused_metrics.delivered_samples,
            "paused capture must not consume CPU producing queued audio"
        );
    }

    runtime.resume().expect("resume capture");
    assert_eq!(runtime.status().state, CaptureRunState::Running);
    assert!(runtime.status().healthy);
    let mut saw_resumed_pcm = false;
    let deadline = Instant::now() + Duration::from_secs(3);
    while Instant::now() < deadline && !saw_resumed_pcm {
        match runtime.recv_timeout(Duration::from_millis(150)) {
            Ok(AudioEvent::Pcm {
                stream_id,
                start_sample,
                samples,
            }) => {
                assert_eq!(stream_id, 1);
                assert_eq!(
                    start_sample, next_stream_1_sample,
                    "sample clock continues without overlap after resume"
                );
                next_stream_1_sample += samples.len() as u64;
                saw_resumed_pcm = true;
            }
            Ok(AudioEvent::StateChanged {
                stream_id,
                state: CaptureRunState::Running,
            }) => assert_eq!(stream_id, 1),
            Ok(AudioEvent::Started { .. }) => panic!("resume must not reopen the stream"),
            Ok(AudioEvent::StateChanged { .. }) => {}
            Err(error) => panic!("microphone did not resume delivering PCM: {error}"),
        }
    }
    assert!(saw_resumed_pcm, "no PCM was delivered after resume");

    // Switching must emit the old stream's final samples before Started(2)
    // and must never produce another stream 1 event afterwards.
    runtime
        .switch_source(AudioSource::System)
        .expect("switch from microphone to default output loopback");
    let switched = runtime.status();
    assert_eq!(switched.stream_id, 2);
    assert_eq!(switched.source, AudioSource::System);
    assert_eq!(switched.state, CaptureRunState::Running);
    assert!(switched.healthy);
    let switched_metrics = runtime.metrics();
    assert_eq!(switched_metrics.switches, 1);
    assert_eq!(switched_metrics.streams_started, 2);
    let mut saw_stream_2 = false;
    let deadline = Instant::now() + Duration::from_secs(2);
    while Instant::now() < deadline && !saw_stream_2 {
        match runtime.recv_timeout(Duration::from_millis(150)) {
            Ok(AudioEvent::Started { stream_id, .. }) => {
                assert_eq!(stream_id, 2);
                saw_stream_2 = true;
            }
            Ok(AudioEvent::Pcm {
                stream_id: 1,
                start_sample,
                samples,
            }) => {
                assert_eq!(start_sample, next_stream_1_sample);
                next_stream_1_sample += samples.len() as u64;
            }
            Ok(AudioEvent::Pcm { stream_id, .. }) => {
                panic!("PCM from stream {stream_id} arrived before its Started event")
            }
            Ok(AudioEvent::StateChanged { .. }) => {}
            Err(error) => panic!("source switch did not publish Started(2): {error}"),
        }
    }
    assert!(saw_stream_2, "new source stream was not announced");
    thread::sleep(Duration::from_millis(220));
    loop {
        match runtime.try_recv() {
            Ok(AudioEvent::Pcm { stream_id, .. }) => {
                assert_eq!(
                    stream_id, 2,
                    "old microphone stream emitted PCM after switch completed"
                );
            }
            Ok(_) => {}
            Err(std::sync::mpsc::TryRecvError::Empty) => break,
            Err(std::sync::mpsc::TryRecvError::Disconnected) => panic!("runtime stopped early"),
        }
    }

    // Return to the microphone: stream ids advance again and the previous
    // loopback is released before the new stream is announced.
    runtime
        .switch_source(AudioSource::Microphone)
        .expect("switch back to microphone");
    assert_eq!(runtime.status().stream_id, 3);
    assert_eq!(runtime.metrics().switches, 2);
    assert_eq!(runtime.metrics().streams_started, 3);
    let deadline = Instant::now() + Duration::from_secs(3);
    let mut saw_stream_3 = false;
    while Instant::now() < deadline && !saw_stream_3 {
        match runtime.recv_timeout(Duration::from_millis(150)) {
            Ok(AudioEvent::Pcm { stream_id, .. }) => {
                assert!(
                    stream_id == 2 || stream_id == 3,
                    "stale stream id {stream_id}"
                );
            }
            Ok(AudioEvent::Started { stream_id, .. }) => {
                assert_eq!(stream_id, 3);
                saw_stream_3 = true;
            }
            Ok(AudioEvent::StateChanged { .. }) => {}
            Err(error) => panic!("switch back did not publish Started(3): {error}"),
        }
    }
    assert!(saw_stream_3);
    loop {
        match runtime.try_recv() {
            Ok(AudioEvent::Pcm { stream_id, .. }) => {
                assert_ne!(
                    stream_id, 2,
                    "old loopback stream emitted PCM after switch completed"
                );
            }
            Ok(_) => {}
            Err(std::sync::mpsc::TryRecvError::Empty) => break,
            Err(std::sync::mpsc::TryRecvError::Disconnected) => panic!("runtime stopped early"),
        }
    }
    assert_eq!(runtime.metrics().faults, 0);
    assert_eq!(runtime.metrics().endpoint_changes, 0);
    assert_eq!(runtime.metrics().backpressure_dropped_samples, 0);
    runtime
        .stop()
        .expect("join audio runtime thread and release WASAPI");
}
