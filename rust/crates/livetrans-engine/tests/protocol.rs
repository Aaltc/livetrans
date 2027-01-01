use std::process::Stdio;
use std::time::Duration;

use livetrans_engine::{Backend, EngineError, WhisperSupervisor};

fn isolated_worker() -> WhisperSupervisor {
    WhisperSupervisor::spawn_with_stderr(
        env!("CARGO_BIN_EXE_livetrans-whisper-worker"),
        Duration::from_secs(5),
        Stdio::null(),
    )
    .expect("spawn worker")
}

#[test]
fn decode_before_load_is_rejected_locally_without_killing_the_worker() {
    let mut supervisor = isolated_worker();
    let error = supervisor
        .decode(&[0.0; 16], 1, None, None, None, None, None)
        .expect_err("decode before load must fail");
    assert!(
        matches!(&error, EngineError::Protocol(message) if message.contains("before load")),
        "{error:?}"
    );
    assert!(supervisor.is_running());
    supervisor.shutdown().expect("clean worker shutdown");
}

#[test]
fn invalid_request_is_reported_and_supervisor_can_shut_down() {
    let mut supervisor = isolated_worker();
    // Existing non-DLL files prove a bad native load is surfaced as a worker
    // error rather than a process-wide crash or a false loaded response.
    let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
    let error = supervisor
        .load(&manifest, &manifest, Backend::Cpu)
        .expect_err("manifest is not a native bridge");
    assert!(
        matches!(&error, EngineError::Worker { code, .. } if code == "load_failed"),
        "{error:?}"
    );
    supervisor
        .shutdown()
        .expect("shut down worker after rejected load");
}

#[test]
fn timed_out_load_terminates_only_the_worker_process() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
    let library = root.join("models/whisper-vulkan/echosub_whisper_cpu.dll");
    let model = root.join("models/whisper-vulkan/ggml-base.bin");
    if !library.is_file() || !model.is_file() {
        return; // Optional native assets are absent; real checks are environment-gated.
    }
    let mut supervisor = WhisperSupervisor::spawn_with_stderr(
        env!("CARGO_BIN_EXE_livetrans-whisper-worker"),
        Duration::from_millis(1),
        Stdio::null(),
    )
    .expect("spawn worker");
    let error = supervisor
        .load(&library, &model, Backend::Cpu)
        .expect_err("one millisecond is shorter than native model initialization");
    assert!(
        matches!(
            error,
            EngineError::Timeout {
                operation: "load",
                ..
            }
        ),
        "{error:?}"
    );
    assert!(!supervisor.is_running(), "timed-out worker must be reaped");
    // A fresh supervisor is a fresh process; this one is never silently reused.
    let replacement = isolated_worker();
    replacement
        .shutdown()
        .expect("replacement worker starts and exits cleanly");
}
