//! Owned capture runtime used by UI and inference workers.
//!
//! The native stream stays on one Rust-owned thread.  That thread is the only
//! owner of `AudioCapture`, performs all resampling/draining, and communicates
//! with the rest of the application through bounded PCM events plus a separate
//! status/metrics snapshot.  UI stalls therefore cannot re-enter the native
//! callback, and backpressure is counted instead of growing without bound.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{
    self, Receiver, RecvTimeoutError, Sender, SyncSender, TryRecvError, TrySendError,
};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail, ensure};
use serde::Serialize;

use crate::{
    AudioCapture, AudioSource, CaptureDescriptor, DEFAULT_CAPACITY_SAMPLES, OUTPUT_SAMPLE_RATE,
};

#[path = "event_queue.rs"]
mod event_queue;
use event_queue::{EventReceiver, EventSender};

const REQUEST_TIMEOUT: Duration = Duration::from_secs(5);
pub const DEFAULT_EVENT_CAPACITY: usize = 256;
pub const DEFAULT_POLL_INTERVAL: Duration = Duration::from_millis(10);
/// Matches the original desktop capture layer's bounded reconnect cadence.
pub const DEFAULT_RECOVERY_INTERVAL: Duration = Duration::from_millis(400);
/// Default-endpoint changes are checked periodically on the capture worker.
/// This is not a reconnect delay; a detected change still reopens immediately.
pub const DEFAULT_ENDPOINT_CHECK_INTERVAL: Duration = Duration::from_millis(400);

/// Policy for reopening the selected default endpoint after a capture fault.
/// `max_attempts = None` keeps following the currently selected source until
/// Stop, matching the original reconnect loop. A finite budget is useful for
/// deterministic tests and diagnostics.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AudioRecoveryPolicy {
    pub retry_interval: Duration,
    pub max_attempts: Option<u32>,
    /// How often the healthy capture compares its platform-default endpoint
    /// identity with the endpoint Windows currently selects. This also runs
    /// while paused, so a replacement can inherit the user's paused state.
    pub endpoint_check_interval: Duration,
}

impl Default for AudioRecoveryPolicy {
    fn default() -> Self {
        Self {
            retry_interval: DEFAULT_RECOVERY_INTERVAL,
            max_attempts: None,
            endpoint_check_interval: DEFAULT_ENDPOINT_CHECK_INTERVAL,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CaptureRunState {
    Starting,
    Running,
    Recovering,
    Paused,
    Faulted,
    Stopped,
}

/// Events are delivered in capture order.  A stream id changes on every
/// successful source switch/restart; sample offsets start at zero per stream,
/// so a consumer can detect gaps and never stitches two devices into one
/// timeline.  State/fault notifications are best effort; `status()` is the
/// authoritative snapshot when the event queue is under backpressure.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum AudioEvent {
    Started {
        stream_id: u64,
        descriptor: CaptureDescriptor,
    },
    Pcm {
        stream_id: u64,
        start_sample: u64,
        samples: Vec<f32>,
    },
    StateChanged {
        stream_id: u64,
        state: CaptureRunState,
    },
}

impl AudioEvent {
    pub fn pcm(&self) -> Option<(u64, u64, &[f32])> {
        match self {
            Self::Pcm {
                stream_id,
                start_sample,
                samples,
            } => Some((*stream_id, *start_sample, samples)),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RuntimeStatus {
    pub stream_id: u64,
    pub source: AudioSource,
    pub device_name: Option<String>,
    pub state: CaptureRunState,
    pub healthy: bool,
    pub last_error: Option<String>,
}

#[derive(Debug, Default)]
struct AtomicCounters {
    pcm_chunks_delivered: AtomicU64,
    delivered_samples: AtomicU64,
    backpressure_dropped_samples: AtomicU64,
    backpressure_dropped_chunks: AtomicU64,
    streams_started: AtomicU64,
    switches: AtomicU64,
    faults: AtomicU64,
    recovery_attempts: AtomicU64,
    recoveries: AtomicU64,
    endpoint_changes: AtomicU64,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct RuntimeMetrics {
    pub pcm_chunks_delivered: u64,
    pub delivered_samples: u64,
    pub backpressure_dropped_samples: u64,
    pub backpressure_dropped_chunks: u64,
    pub streams_started: u64,
    pub switches: u64,
    pub faults: u64,
    pub recovery_attempts: u64,
    pub recoveries: u64,
    pub endpoint_changes: u64,
}

impl AtomicCounters {
    fn snapshot(&self) -> RuntimeMetrics {
        RuntimeMetrics {
            pcm_chunks_delivered: self.pcm_chunks_delivered.load(Ordering::Relaxed),
            delivered_samples: self.delivered_samples.load(Ordering::Relaxed),
            backpressure_dropped_samples: self.backpressure_dropped_samples.load(Ordering::Relaxed),
            backpressure_dropped_chunks: self.backpressure_dropped_chunks.load(Ordering::Relaxed),
            streams_started: self.streams_started.load(Ordering::Relaxed),
            switches: self.switches.load(Ordering::Relaxed),
            faults: self.faults.load(Ordering::Relaxed),
            recovery_attempts: self.recovery_attempts.load(Ordering::Relaxed),
            recoveries: self.recoveries.load(Ordering::Relaxed),
            endpoint_changes: self.endpoint_changes.load(Ordering::Relaxed),
        }
    }
}

enum Command {
    Pause(SyncSender<Result<(), String>>),
    Resume(SyncSender<Result<(), String>>),
    Switch {
        source: AudioSource,
        ack: SyncSender<Result<(), String>>,
    },
    Stop,
    StopDraining,
}

/// Handle to the single Rust-owned capture thread.
pub struct AudioRuntime {
    commands: Sender<Command>,
    events: EventReceiver,
    worker: Option<JoinHandle<()>>,
    status: Arc<Mutex<RuntimeStatus>>,
    counters: Arc<AtomicCounters>,
}

impl AudioRuntime {
    pub fn start(source: AudioSource, capacity_samples: usize) -> Result<Self> {
        Self::start_with_options(
            source,
            capacity_samples,
            DEFAULT_EVENT_CAPACITY,
            DEFAULT_POLL_INTERVAL,
        )
    }

    pub fn start_with_options(
        source: AudioSource,
        capacity_samples: usize,
        event_capacity: usize,
        poll_interval: Duration,
    ) -> Result<Self> {
        Self::start_internal(
            source,
            capacity_samples,
            event_capacity,
            poll_interval,
            AudioRecoveryPolicy::default(),
            native_capture_factory(),
        )
    }

    /// Start with an explicit reconnect policy. The selected source is always
    /// used for reconnect attempts; an explicit source is never silently
    /// swapped for the other default endpoint.
    pub fn start_with_recovery_policy(
        source: AudioSource,
        capacity_samples: usize,
        event_capacity: usize,
        poll_interval: Duration,
        recovery: AudioRecoveryPolicy,
    ) -> Result<Self> {
        Self::start_internal(
            source,
            capacity_samples,
            event_capacity,
            poll_interval,
            recovery,
            native_capture_factory(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn start_internal(
        source: AudioSource,
        capacity_samples: usize,
        event_capacity: usize,
        poll_interval: Duration,
        recovery: AudioRecoveryPolicy,
        factory: CaptureFactory,
    ) -> Result<Self> {
        ensure!(capacity_samples > 0, "capture capacity must be positive");
        ensure!(event_capacity > 0, "event capacity must be positive");
        ensure!(!poll_interval.is_zero(), "poll interval must be positive");
        ensure!(
            !recovery.retry_interval.is_zero(),
            "recovery retry interval must be positive"
        );

        let (commands, command_rx) = mpsc::channel();
        // The live capture path never sacrifices samples just because decoding
        // is slower than capture: excess PCM spills to the disk-backed FIFO.
        let (event_tx, event_rx) =
            event_queue::channel_with_backlog(event_capacity, capacity_samples);
        let (ready_tx, ready_rx) = mpsc::sync_channel(1);
        let status = Arc::new(Mutex::new(RuntimeStatus {
            stream_id: 0,
            source,
            device_name: None,
            state: CaptureRunState::Starting,
            healthy: false,
            last_error: None,
        }));
        let counters = Arc::new(AtomicCounters::default());
        let worker_status = Arc::clone(&status);
        let worker_counters = Arc::clone(&counters);
        let worker = thread::Builder::new()
            .name("livetrans-audio-runtime".to_string())
            .spawn(move || {
                worker_loop(
                    source,
                    capacity_samples,
                    poll_interval,
                    event_tx,
                    command_rx,
                    ready_tx,
                    worker_status,
                    worker_counters,
                    recovery,
                    factory,
                );
            })
            .context("spawn audio runtime thread")?;

        match ready_rx.recv_timeout(REQUEST_TIMEOUT) {
            Ok(Ok(())) => Ok(Self {
                commands,
                events: event_rx,
                worker: Some(worker),
                status,
                counters,
            }),
            Ok(Err(error)) => {
                let _ = worker.join();
                bail!("cannot start audio runtime: {error}");
            }
            Err(error) => {
                let _ = commands.send(Command::Stop);
                let _ = worker.join();
                Err(anyhow!("audio runtime did not become ready: {error}"))
            }
        }
    }

    /// Unread PCM, including any older chunks spilled to the audio backlog.
    pub fn pending_samples(&self) -> usize {
        self.events.pending_samples()
    }

    pub fn try_recv(&self) -> std::result::Result<AudioEvent, TryRecvError> {
        self.events.try_recv()
    }

    pub fn recv_timeout(
        &self,
        timeout: Duration,
    ) -> std::result::Result<AudioEvent, RecvTimeoutError> {
        self.events.recv_timeout(timeout)
    }

    pub fn status(&self) -> RuntimeStatus {
        self.status
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    pub fn metrics(&self) -> RuntimeMetrics {
        self.counters.snapshot()
    }

    pub fn pause(&self) -> Result<()> {
        self.request(Command::Pause)
    }

    pub fn resume(&self) -> Result<()> {
        self.request(Command::Resume)
    }

    pub fn switch_source(&self, source: AudioSource) -> Result<()> {
        let (ack, response) = mpsc::sync_channel(1);
        self.commands
            .send(Command::Switch { source, ack })
            .map_err(|_| anyhow!("audio runtime thread is not accepting commands"))?;
        response
            .recv_timeout(REQUEST_TIMEOUT)
            .context("timed out waiting for audio source switch")?
            .map_err(anyhow::Error::msg)
    }

    fn request(&self, make: impl FnOnce(SyncSender<Result<(), String>>) -> Command) -> Result<()> {
        let (ack, response) = mpsc::sync_channel(1);
        self.commands
            .send(make(ack))
            .map_err(|_| anyhow!("audio runtime thread is not accepting commands"))?;
        response
            .recv_timeout(REQUEST_TIMEOUT)
            .context("timed out waiting for audio runtime command")?
            .map_err(anyhow::Error::msg)
    }

    /// Stop capture and wait for the owning thread to drop the native stream.
    /// Retain the receiver so a session can process every queued tail frame.
    pub fn stop_capture(&mut self) -> Result<()> {
        self.stop_inner()
    }

    /// Stop capture while draining the bounded queue for the entire shutdown.
    /// This lets the audio thread wait for room instead of dropping the final
    /// capture tail when the consumer was busy during Stop.
    pub fn stop_capture_draining(&mut self) -> Result<Vec<AudioEvent>> {
        let Some(worker) = self.worker.take() else {
            return Ok(Vec::new());
        };
        let _ = self.commands.send(Command::StopDraining);
        let mut events = Vec::new();
        loop {
            match self.events.recv_timeout(Duration::from_millis(2)) {
                Ok(event) => events.push(event),
                Err(RecvTimeoutError::Timeout) if worker.is_finished() => break,
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => break,
            }
        }
        let joined = worker
            .join()
            .map_err(|_| anyhow!("audio runtime thread panicked"));
        while let Ok(event) = self.events.try_recv() {
            events.push(event);
        }
        joined?;
        Ok(events)
    }

    /// Stop capture and release the receiver.
    pub fn stop(mut self) -> Result<()> {
        self.stop_inner()
    }

    fn stop_inner(&mut self) -> Result<()> {
        let Some(worker) = self.worker.take() else {
            return Ok(());
        };
        let _ = self.commands.send(Command::Stop);
        worker
            .join()
            .map_err(|_| anyhow!("audio runtime thread panicked"))
    }
}

impl Drop for AudioRuntime {
    fn drop(&mut self) {
        let _ = self.stop_inner();
    }
}

/// Narrow capture boundary used by the worker's reopen loop. The real
/// implementation delegates to `AudioCapture`; deterministic tests can inject
/// a scripted endpoint without touching Windows audio devices.
trait CaptureBackend {
    fn descriptor(&self) -> &CaptureDescriptor;
    fn is_healthy(&self) -> bool;
    /// Some(reason) when the platform-default endpoint this capture follows is
    /// no longer the same endpoint. Synthetic backends can change this without
    /// marking the old stream unhealthy, matching WASAPI's transient state.
    fn followed_endpoint_change(&self) -> Option<String>;
    fn stats(&self) -> crate::CaptureStats;
    fn drain_pcm(&self) -> Vec<f32>;
    fn pause(&mut self) -> Result<()>;
    fn resume(&mut self) -> Result<()>;
}

impl CaptureBackend for AudioCapture {
    fn descriptor(&self) -> &CaptureDescriptor {
        AudioCapture::descriptor(self)
    }

    fn is_healthy(&self) -> bool {
        AudioCapture::is_healthy(self)
    }

    fn followed_endpoint_change(&self) -> Option<String> {
        AudioCapture::followed_endpoint_change(self)
    }

    fn stats(&self) -> crate::CaptureStats {
        AudioCapture::stats(self)
    }

    fn drain_pcm(&self) -> Vec<f32> {
        AudioCapture::drain_pcm(self)
    }

    fn pause(&mut self) -> Result<()> {
        AudioCapture::pause(self)
    }

    fn resume(&mut self) -> Result<()> {
        AudioCapture::resume(self)
    }
}

type CaptureFactory = Box<dyn FnMut(AudioSource, usize) -> Result<Box<dyn CaptureBackend>> + Send>;

fn native_capture_factory() -> CaptureFactory {
    Box::new(|source, capacity| {
        let capture = AudioCapture::start(source, capacity)?;
        Ok(Box::new(capture))
    })
}

fn update_status(status: &Mutex<RuntimeStatus>, change: impl FnOnce(&mut RuntimeStatus)) {
    let mut guard = status
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    change(&mut guard);
}

fn publish_started(
    event_tx: &EventSender,
    status: &Mutex<RuntimeStatus>,
    stream_id: u64,
    descriptor: CaptureDescriptor,
    paused: bool,
) {
    update_status(status, |state| {
        state.stream_id = stream_id;
        state.source = descriptor.source;
        state.device_name = Some(descriptor.device_name.clone());
        state.state = if paused {
            CaptureRunState::Paused
        } else {
            CaptureRunState::Running
        };
        state.healthy = true;
        state.last_error = None;
    });
    let _ = event_tx.try_send(AudioEvent::Started {
        stream_id,
        descriptor,
    });
}

fn send_pcm(
    event_tx: &EventSender,
    counters: &AtomicCounters,
    stream_id: u64,
    next_sample: &mut u64,
    samples: Vec<f32>,
) {
    if samples.is_empty() {
        return;
    }
    let start_sample = *next_sample;
    let count = samples.len() as u64;
    *next_sample = next_sample.saturating_add(count);
    match event_tx.try_send(AudioEvent::Pcm {
        stream_id,
        start_sample,
        samples,
    }) {
        Ok(()) => {
            counters
                .pcm_chunks_delivered
                .fetch_add(1, Ordering::Relaxed);
            counters
                .delivered_samples
                .fetch_add(count, Ordering::Relaxed);
        }
        Err(TrySendError::Full(_)) | Err(TrySendError::Disconnected(_)) => {
            // Keep advancing the stream clock: the consumer must be able to
            // detect a missing sample interval even after a UI stall.
            counters
                .backpressure_dropped_samples
                .fetch_add(count, Ordering::Relaxed);
            counters
                .backpressure_dropped_chunks
                .fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// Flushes the capture tail during graceful shutdown. The session is already
/// draining the queue on another thread, so wait for capacity rather than drop
/// the final samples. A disconnected receiver or an impossible single packet
/// still returns immediately and is accounted as dropped.
fn send_pcm_terminal(
    event_tx: &EventSender,
    counters: &AtomicCounters,
    stream_id: u64,
    next_sample: &mut u64,
    samples: Vec<f32>,
) {
    if samples.is_empty() {
        return;
    }
    let start_sample = *next_sample;
    let count = samples.len() as u64;
    *next_sample = next_sample.saturating_add(count);
    match event_tx.send_terminal(AudioEvent::Pcm {
        stream_id,
        start_sample,
        samples,
    }) {
        Ok(()) => {
            counters
                .pcm_chunks_delivered
                .fetch_add(1, Ordering::Relaxed);
            counters
                .delivered_samples
                .fetch_add(count, Ordering::Relaxed);
        }
        Err(TrySendError::Full(_)) | Err(TrySendError::Disconnected(_)) => {
            counters
                .backpressure_dropped_samples
                .fetch_add(count, Ordering::Relaxed);
            counters
                .backpressure_dropped_chunks
                .fetch_add(1, Ordering::Relaxed);
        }
    }
}

fn mark_faulted(
    event_tx: &EventSender,
    status: &Mutex<RuntimeStatus>,
    counters: &AtomicCounters,
    stream_id: u64,
    message: &str,
) {
    counters.faults.fetch_add(1, Ordering::Relaxed);
    update_status(status, |state| {
        state.state = CaptureRunState::Faulted;
        state.healthy = false;
        state.last_error = Some(message.to_string());
    });
    let _ = event_tx.try_send(AudioEvent::StateChanged {
        stream_id,
        state: CaptureRunState::Faulted,
    });
}

fn mark_recovering(
    event_tx: &EventSender,
    status: &Mutex<RuntimeStatus>,
    counters: &AtomicCounters,
    stream_id: u64,
    message: &str,
) {
    counters.faults.fetch_add(1, Ordering::Relaxed);
    update_status(status, |state| {
        state.state = CaptureRunState::Recovering;
        state.healthy = false;
        state.last_error = Some(message.to_string());
    });
    let _ = event_tx.try_send(AudioEvent::StateChanged {
        stream_id,
        state: CaptureRunState::Recovering,
    });
}

fn mark_following_default_endpoint(
    event_tx: &EventSender,
    status: &Mutex<RuntimeStatus>,
    stream_id: u64,
    message: &str,
) {
    update_status(status, |state| {
        state.state = CaptureRunState::Recovering;
        state.healthy = false;
        state.last_error = Some(message.to_string());
    });
    let _ = event_tx.try_send(AudioEvent::StateChanged {
        stream_id,
        state: CaptureRunState::Recovering,
    });
}

fn fault_after_recovery(
    event_tx: &EventSender,
    status: &Mutex<RuntimeStatus>,
    stream_id: u64,
    message: &str,
) {
    update_status(status, |state| {
        state.state = CaptureRunState::Faulted;
        state.healthy = false;
        state.last_error = Some(message.to_string());
    });
    let _ = event_tx.try_send(AudioEvent::StateChanged {
        stream_id,
        state: CaptureRunState::Faulted,
    });
}

struct RecoveryState {
    next_attempt_at: Instant,
    attempts: u32,
}

#[allow(clippy::too_many_arguments)]
fn worker_loop(
    initial_source: AudioSource,
    capacity_samples: usize,
    poll_interval: Duration,
    event_tx: EventSender,
    command_rx: Receiver<Command>,
    ready_tx: SyncSender<Result<(), String>>,
    status: Arc<Mutex<RuntimeStatus>>,
    counters: Arc<AtomicCounters>,
    recovery_policy: AudioRecoveryPolicy,
    mut factory: CaptureFactory,
) {
    let mut source = initial_source;
    let mut stream_id = 1_u64;
    let mut next_sample = 0_u64;
    let initial = match factory(initial_source, capacity_samples) {
        Ok(capture) => capture,
        Err(error) => {
            let message = format!("{error:#}");
            update_status(&status, |state| {
                state.state = CaptureRunState::Faulted;
                state.last_error = Some(message.clone());
            });
            let _ = ready_tx.send(Err(message));
            return;
        }
    };
    let mut capture = Some(initial);
    counters.streams_started.fetch_add(1, Ordering::Relaxed);
    publish_started(
        &event_tx,
        &status,
        stream_id,
        capture
            .as_ref()
            .expect("initial capture exists")
            .descriptor()
            .clone(),
        false,
    );
    if ready_tx.send(Ok(())).is_err() {
        return;
    }

    let mut paused = false;
    let mut recovery: Option<RecoveryState> = None;
    let mut next_endpoint_check = Instant::now() + recovery_policy.endpoint_check_interval;
    loop {
        let mut fault: Option<String> = None;
        let mut terminal_fault: Option<String> = None;
        let wait = recovery
            .as_ref()
            .map(|state| {
                state
                    .next_attempt_at
                    .saturating_duration_since(Instant::now())
                    .min(poll_interval)
            })
            .unwrap_or(poll_interval);
        match command_rx.recv_timeout(wait) {
            Ok(Command::Stop) => {
                if let Some(current) = capture.as_ref() {
                    let tail = current.drain_pcm();
                    send_pcm(&event_tx, &counters, stream_id, &mut next_sample, tail);
                }
                break;
            }
            Ok(Command::StopDraining) => {
                if let Some(current) = capture.as_ref() {
                    let tail = current.drain_pcm();
                    send_pcm_terminal(&event_tx, &counters, stream_id, &mut next_sample, tail);
                }
                break;
            }
            Ok(Command::Pause(ack)) => {
                if !paused {
                    if let Some(current) = capture.as_mut() {
                        let before = current.drain_pcm();
                        send_pcm(&event_tx, &counters, stream_id, &mut next_sample, before);
                    }
                    let pause_result = match capture.as_mut() {
                        Some(current) => current.pause(),
                        None => {
                            // Paused while reconnecting: remember the requested
                            // state and pause the replacement before announcing
                            // the new stream.
                            paused = true;
                            update_status(&status, |state| {
                                state.state = CaptureRunState::Paused;
                            });
                            let _ = event_tx.try_send(AudioEvent::StateChanged {
                                stream_id,
                                state: CaptureRunState::Paused,
                            });
                            Ok(())
                        }
                    };
                    match pause_result {
                        Ok(()) => {
                            if let Some(current) = capture.as_ref() {
                                paused = true;
                                let tail = current.drain_pcm();
                                send_pcm(&event_tx, &counters, stream_id, &mut next_sample, tail);
                                update_status(&status, |state| {
                                    state.state = CaptureRunState::Paused
                                });
                                let _ = event_tx.try_send(AudioEvent::StateChanged {
                                    stream_id,
                                    state: CaptureRunState::Paused,
                                });
                            }
                            let _ = ack.send(Ok(()));
                        }
                        Err(error) => {
                            let message = format!("{error:#}");
                            let _ = ack.send(Err(message.clone()));
                            fault = Some(message);
                        }
                    }
                } else {
                    let _ = ack.send(Ok(()));
                }
            }
            Ok(Command::Resume(ack)) => {
                if paused {
                    let resume_result = match capture.as_mut() {
                        Some(current) => current.resume(),
                        None => {
                            paused = false;
                            update_status(&status, |state| {
                                state.state = CaptureRunState::Recovering;
                            });
                            let _ = event_tx.try_send(AudioEvent::StateChanged {
                                stream_id,
                                state: CaptureRunState::Recovering,
                            });
                            Ok(())
                        }
                    };
                    match resume_result {
                        Ok(()) => {
                            if capture.is_some() {
                                paused = false;
                                update_status(&status, |state| {
                                    state.state = CaptureRunState::Running;
                                });
                                let _ = event_tx.try_send(AudioEvent::StateChanged {
                                    stream_id,
                                    state: CaptureRunState::Running,
                                });
                            }
                            let _ = ack.send(Ok(()));
                        }
                        Err(error) => {
                            let message = format!("{error:#}");
                            let _ = ack.send(Err(message.clone()));
                            fault = Some(message);
                        }
                    }
                } else {
                    let _ = ack.send(Ok(()));
                }
            }
            Ok(Command::Switch {
                source: requested_source,
                ack,
            }) => {
                recovery = None;
                if let Some(old) = capture.take() {
                    let tail = old.drain_pcm();
                    send_pcm(&event_tx, &counters, stream_id, &mut next_sample, tail);
                    // Explicitly drop the native stream before opening the new
                    // endpoint: there is never more than one active capture.
                    drop(old);
                }
                match factory(requested_source, capacity_samples) {
                    Ok(new_capture) => {
                        stream_id = stream_id.saturating_add(1);
                        next_sample = 0;
                        paused = false;
                        capture = Some(new_capture);
                        counters.streams_started.fetch_add(1, Ordering::Relaxed);
                        counters.switches.fetch_add(1, Ordering::Relaxed);
                        publish_started(
                            &event_tx,
                            &status,
                            stream_id,
                            capture
                                .as_ref()
                                .expect("new capture exists")
                                .descriptor()
                                .clone(),
                            false,
                        );
                        let _ = ack.send(Ok(()));
                        source = requested_source;
                    }
                    Err(error) => {
                        let message = format!("switch audio source failed: {error:#}");
                        let _ = ack.send(Err(message.clone()));
                        terminal_fault = Some(message);
                    }
                }
            }
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => break,
        }

        if let Some(message) = fault {
            if let Some(old) = capture.take() {
                drop(old);
            }
            match recovery_policy.max_attempts {
                Some(0) => {
                    mark_faulted(&event_tx, &status, &counters, stream_id, &message);
                    break;
                }
                _ => {
                    mark_recovering(&event_tx, &status, &counters, stream_id, &message);
                    recovery = Some(RecoveryState {
                        next_attempt_at: Instant::now() + recovery_policy.retry_interval,
                        attempts: 0,
                    });
                }
            }
        }
        if let Some(message) = terminal_fault {
            drop(capture.take());
            mark_faulted(&event_tx, &status, &counters, stream_id, &message);
            break;
        }

        if let Some(state) = recovery.as_mut()
            && Instant::now() >= state.next_attempt_at
        {
            state.attempts = state.attempts.saturating_add(1);
            counters.recovery_attempts.fetch_add(1, Ordering::Relaxed);
            let attempt = factory(source, capacity_samples);
            let opened = attempt.and_then(|mut new_capture| {
                if paused {
                    new_capture.pause()?;
                }
                Ok(new_capture)
            });
            match opened {
                Ok(new_capture) => {
                    stream_id = stream_id.saturating_add(1);
                    next_sample = 0;
                    capture = Some(new_capture);
                    recovery = None;
                    counters.streams_started.fetch_add(1, Ordering::Relaxed);
                    counters.recoveries.fetch_add(1, Ordering::Relaxed);
                    publish_started(
                        &event_tx,
                        &status,
                        stream_id,
                        capture
                            .as_ref()
                            .expect("recovered capture exists")
                            .descriptor()
                            .clone(),
                        paused,
                    );
                    if paused {
                        // Started always begins active; follow it with the
                        // effective paused state so LiveMachine does not tick
                        // or pull PCM from a paused replacement stream.
                        let _ = event_tx.try_send(AudioEvent::StateChanged {
                            stream_id,
                            state: CaptureRunState::Paused,
                        });
                    }
                }
                Err(error) => {
                    let message = format!("reconnect audio capture: {error:#}");
                    let exhausted = recovery_policy
                        .max_attempts
                        .is_some_and(|limit| state.attempts >= limit);
                    if exhausted {
                        fault_after_recovery(&event_tx, &status, stream_id, &message);
                        break;
                    }
                    update_status(&status, |status| {
                        status.last_error = Some(message);
                    });
                    state.next_attempt_at = Instant::now() + recovery_policy.retry_interval;
                }
            }
            continue;
        }

        if let Some(current) = capture.as_ref() {
            if !paused {
                let samples = current.drain_pcm();
                send_pcm(&event_tx, &counters, stream_id, &mut next_sample, samples);
            }
            let now = Instant::now();
            let endpoint_change = if now >= next_endpoint_check {
                next_endpoint_check = now + recovery_policy.endpoint_check_interval;
                current.followed_endpoint_change()
            } else {
                None
            };
            if let Some(message) = endpoint_change {
                counters.endpoint_changes.fetch_add(1, Ordering::Relaxed);
                drop(capture.take());
                match recovery_policy.max_attempts {
                    Some(0) => {
                        mark_faulted(&event_tx, &status, &counters, stream_id, &message);
                        break;
                    }
                    _ => {
                        mark_following_default_endpoint(&event_tx, &status, stream_id, &message);
                        recovery = Some(RecoveryState {
                            next_attempt_at: Instant::now() + recovery_policy.retry_interval,
                            attempts: 0,
                        });
                    }
                }
            } else if !current.is_healthy() {
                let capture_stats = current.stats();
                let message = capture_stats
                    .stream_error
                    .unwrap_or_else(|| "audio capture stream stopped".to_string());
                drop(capture.take());
                match recovery_policy.max_attempts {
                    Some(0) => {
                        mark_faulted(&event_tx, &status, &counters, stream_id, &message);
                        break;
                    }
                    _ => {
                        mark_recovering(&event_tx, &status, &counters, stream_id, &message);
                        recovery = Some(RecoveryState {
                            next_attempt_at: Instant::now() + recovery_policy.retry_interval,
                            attempts: 0,
                        });
                    }
                }
            }
        }
    }

    drop(capture);
    update_status(&status, |state| {
        state.healthy = false;
        if state.state != CaptureRunState::Faulted {
            state.state = CaptureRunState::Stopped;
        }
    });
}

/// Units helper for consumers converting a per-stream sample offset to time.
pub fn samples_to_ms(samples: u64) -> f64 {
    samples as f64 * 1000.0 / OUTPUT_SAMPLE_RATE as f64
}

#[allow(dead_code)]
const _: usize = DEFAULT_CAPACITY_SAMPLES;

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;
    use std::sync::atomic::{AtomicBool, AtomicUsize};

    #[derive(Clone)]
    struct FakeControl {
        healthy: Arc<AtomicBool>,
        pcm: Arc<Mutex<VecDeque<f32>>>,
        error: Arc<Mutex<Option<String>>>,
        pauses: Arc<AtomicUsize>,
        resumes: Arc<AtomicUsize>,
        followed_change: Arc<AtomicBool>,
    }

    impl FakeControl {
        fn new(sample: f32) -> Self {
            Self {
                healthy: Arc::new(AtomicBool::new(true)),
                pcm: Arc::new(Mutex::new(VecDeque::from(vec![sample; 160]))),
                error: Arc::new(Mutex::new(None)),
                pauses: Arc::new(AtomicUsize::new(0)),
                resumes: Arc::new(AtomicUsize::new(0)),
                followed_change: Arc::new(AtomicBool::new(false)),
            }
        }

        fn fail(&self, message: &str) {
            *self
                .error
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(message.to_string());
            self.healthy.store(false, Ordering::Release);
        }
    }

    struct FakeCapture {
        descriptor: CaptureDescriptor,
        control: FakeControl,
        paused: bool,
    }

    impl CaptureBackend for FakeCapture {
        fn descriptor(&self) -> &CaptureDescriptor {
            &self.descriptor
        }

        fn is_healthy(&self) -> bool {
            self.control.healthy.load(Ordering::Acquire)
        }

        fn followed_endpoint_change(&self) -> Option<String> {
            self.control
                .followed_change
                .load(Ordering::Acquire)
                .then(|| "simulated default endpoint change".to_string())
        }

        fn stats(&self) -> crate::CaptureStats {
            let mut stats = crate::CaptureStats::new();
            stats.stream_error = self
                .control
                .error
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .clone();
            stats
        }

        fn drain_pcm(&self) -> Vec<f32> {
            self.control
                .pcm
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .drain(..)
                .collect()
        }

        fn pause(&mut self) -> Result<()> {
            self.paused = true;
            self.control.pauses.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }

        fn resume(&mut self) -> Result<()> {
            if !self.paused {
                return Err(anyhow!("fake stream is not paused"));
            }
            self.paused = false;
            self.control.resumes.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }
    }

    fn fake_runtime(
        plan: Vec<bool>,
        recovery: AudioRecoveryPolicy,
        poll_interval: Duration,
    ) -> (AudioRuntime, Arc<Mutex<Vec<FakeControl>>>, Arc<AtomicUsize>) {
        let controls = Arc::new(Mutex::new(Vec::<FakeControl>::new()));
        let worker_controls = Arc::clone(&controls);
        let opens = Arc::new(AtomicUsize::new(0));
        let worker_opens = Arc::clone(&opens);
        let factory: CaptureFactory = Box::new(move |source, _capacity| {
            let index = worker_opens.fetch_add(1, Ordering::SeqCst) + 1;
            if !plan.get(index - 1).copied().unwrap_or(true) {
                return Err(anyhow!("simulated endpoint open failure #{index}"));
            }
            let generation = worker_controls
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .len()
                + 1;
            let control = FakeControl::new(generation as f32);
            worker_controls
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .push(control.clone());
            Ok(Box::new(FakeCapture {
                descriptor: CaptureDescriptor {
                    source,
                    device_name: format!("fake-endpoint-{generation}"),
                    host_sample_rate: 48_000,
                    host_channels: 2,
                    sample_format: "F32".into(),
                    output_sample_rate: OUTPUT_SAMPLE_RATE,
                    output_channels: 1,
                },
                control,
                paused: false,
            }) as Box<dyn CaptureBackend>)
        });
        let runtime = AudioRuntime::start_internal(
            AudioSource::System,
            48_000,
            64,
            poll_interval,
            recovery,
            factory,
        )
        .expect("fake runtime starts");
        (runtime, controls, opens)
    }

    fn wait_for(
        runtime: &AudioRuntime,
        timeout: Duration,
        mut condition: impl FnMut(&RuntimeStatus, &RuntimeMetrics) -> bool,
    ) -> (RuntimeStatus, RuntimeMetrics) {
        let deadline = Instant::now() + timeout;
        loop {
            let status = runtime.status();
            let metrics = runtime.metrics();
            if condition(&status, &metrics) {
                return (status, metrics);
            }
            assert!(
                Instant::now() < deadline,
                "condition not reached; status={status:?} metrics={metrics:?}"
            );
            thread::sleep(Duration::from_millis(2));
        }
    }

    fn drain_events(runtime: &AudioRuntime) -> Vec<AudioEvent> {
        let mut events = Vec::new();
        while let Ok(event) = runtime.try_recv() {
            events.push(event);
        }
        events
    }

    fn test_recovery(interval_ms: u64, max_attempts: Option<u32>) -> AudioRecoveryPolicy {
        AudioRecoveryPolicy {
            retry_interval: Duration::from_millis(interval_ms),
            max_attempts,
            endpoint_check_interval: Duration::from_millis(5),
        }
    }

    #[test]
    fn a_faulted_stream_recovers_with_a_fresh_stream_id_and_sample_clock() {
        let (mut runtime, controls, opens) = fake_runtime(
            vec![true, false, true],
            test_recovery(12, Some(3)),
            Duration::from_millis(3),
        );
        wait_for(&runtime, Duration::from_secs(2), |_, metrics| {
            metrics.delivered_samples >= 160 && metrics.streams_started == 1
        });
        let initial = drain_events(&runtime);
        assert!(
            initial
                .iter()
                .any(|event| matches!(event, AudioEvent::Started { stream_id: 1, .. }))
        );
        controls.lock().unwrap()[0].fail("simulated endpoint removal");

        let recovering = wait_for(&runtime, Duration::from_secs(2), |status, _| {
            status.state == CaptureRunState::Recovering
        })
        .0;
        assert_eq!(recovering.stream_id, 1);
        assert!(!recovering.healthy);
        assert_eq!(
            recovering.last_error.as_deref(),
            Some("simulated endpoint removal")
        );

        let (running, metrics) = wait_for(&runtime, Duration::from_secs(3), |_, metrics| {
            metrics.recoveries == 1 && metrics.delivered_samples >= 320
        });
        assert_eq!(running.stream_id, 2);
        assert_eq!(running.state, CaptureRunState::Running);
        assert!(running.healthy);
        assert_eq!(running.device_name.as_deref(), Some("fake-endpoint-2"));
        assert_eq!(running.last_error, None);
        assert_eq!(opens.load(Ordering::SeqCst), 3);
        assert_eq!(metrics.streams_started, 2);
        assert_eq!(metrics.recovery_attempts, 2);
        assert_eq!(metrics.recoveries, 1);
        assert_eq!(metrics.faults, 1);
        assert_eq!(metrics.switches, 0);
        assert_eq!(metrics.delivered_samples, 320);
        assert_eq!(metrics.backpressure_dropped_samples, 0);

        let events = drain_events(&runtime);
        let recovering_at = events
            .iter()
            .position(|event| {
                matches!(
                    event,
                    AudioEvent::StateChanged {
                        stream_id: 1,
                        state: CaptureRunState::Recovering
                    }
                )
            })
            .expect("Recovering notification");
        let started_at = events
            .iter()
            .position(|event| matches!(event, AudioEvent::Started { stream_id: 2, .. }))
            .expect("Started(2) after recovery");
        assert!(recovering_at < started_at);
        assert!(events.iter().any(|event| matches!(
            event,
            AudioEvent::Pcm {
                stream_id: 2,
                start_sample: 0,
                samples,
            } if samples == &vec![2.0; 160]
        )));
        let pcm_after_started: Vec<_> = events[started_at + 1..]
            .iter()
            .filter_map(AudioEvent::pcm)
            .collect();
        assert!(!pcm_after_started.is_empty());
        assert!(
            pcm_after_started.iter().all(|(stream, _, _)| *stream == 2),
            "no old stream PCM may appear after Started(2)"
        );
        runtime.stop_capture().expect("stop recovered runtime");
        assert_eq!(runtime.status().state, CaptureRunState::Stopped);
    }

    #[test]
    fn exhausted_recovery_budget_reports_a_real_terminal_fault() {
        let (mut runtime, controls, _) = fake_runtime(
            vec![true, false, false],
            test_recovery(5, Some(2)),
            Duration::from_millis(2),
        );
        wait_for(&runtime, Duration::from_secs(2), |_, metrics| {
            metrics.delivered_samples >= 160
        });
        let _ = drain_events(&runtime);
        controls.lock().unwrap()[0].fail("simulated cable removal");
        let (faulted, metrics) = wait_for(&runtime, Duration::from_secs(3), |status, _| {
            status.state == CaptureRunState::Faulted
        });
        assert_eq!(faulted.stream_id, 1);
        assert!(!faulted.healthy);
        assert!(
            faulted
                .last_error
                .as_deref()
                .is_some_and(|message| message.contains("simulated endpoint open failure #3"))
        );
        assert_eq!(metrics.recovery_attempts, 2);
        assert_eq!(metrics.recoveries, 0);
        assert_eq!(metrics.streams_started, 1);
        assert_eq!(metrics.faults, 1);
        let events = drain_events(&runtime);
        assert!(events.iter().any(|event| matches!(
            event,
            AudioEvent::StateChanged {
                stream_id: 1,
                state: CaptureRunState::Recovering
            }
        )));
        assert!(events.iter().any(|event| matches!(
            event,
            AudioEvent::StateChanged {
                stream_id: 1,
                state: CaptureRunState::Faulted
            }
        )));
        assert!(
            !events
                .iter()
                .any(|event| matches!(event, AudioEvent::Started { .. }))
        );
        runtime.stop_capture().expect("join exhausted runtime");
        assert_eq!(runtime.status().state, CaptureRunState::Faulted);
    }

    #[test]
    fn pause_during_recovery_opens_the_replacement_paused_until_resume() {
        let (mut runtime, controls, _) = fake_runtime(
            vec![true, true],
            test_recovery(120, Some(3)),
            Duration::from_millis(3),
        );
        wait_for(&runtime, Duration::from_secs(2), |_, metrics| {
            metrics.delivered_samples >= 160
        });
        let _ = drain_events(&runtime);
        controls.lock().unwrap()[0].fail("simulated endpoint loss");
        wait_for(&runtime, Duration::from_secs(2), |status, _| {
            status.state == CaptureRunState::Recovering
        });
        runtime.pause().expect("pause while reconnecting");
        assert_eq!(runtime.status().state, CaptureRunState::Paused);
        let (reconnected, metrics) = wait_for(&runtime, Duration::from_secs(3), |status, _| {
            status.stream_id == 2 && status.healthy
        });
        assert_eq!(reconnected.state, CaptureRunState::Paused);
        assert_eq!(metrics.recoveries, 1);
        assert_eq!(controls.lock().unwrap()[1].pauses.load(Ordering::SeqCst), 1);

        let events = drain_events(&runtime);
        let started_at = events
            .iter()
            .position(|event| matches!(event, AudioEvent::Started { stream_id: 2, .. }))
            .expect("Started(2)");
        let paused_after_started = events[started_at + 1..].iter().position(|event| {
            matches!(
                event,
                AudioEvent::StateChanged {
                    stream_id: 2,
                    state: CaptureRunState::Paused
                }
            )
        });
        assert!(
            paused_after_started.is_some(),
            "a paused replacement must publish its effective state after Started"
        );
        thread::sleep(Duration::from_millis(35));
        assert_eq!(
            runtime.metrics().delivered_samples,
            160,
            "paused replacement must not drain PCM"
        );

        runtime.resume().expect("resume recovered stream");
        let (resumed, metrics) = wait_for(&runtime, Duration::from_secs(3), |_, metrics| {
            metrics.delivered_samples >= 320
        });
        assert_eq!(resumed.state, CaptureRunState::Running);
        assert!(resumed.healthy);
        assert_eq!(metrics.recoveries, 1);
        assert_eq!(
            controls.lock().unwrap()[1].resumes.load(Ordering::SeqCst),
            1
        );
        let events = drain_events(&runtime);
        assert!(events.iter().any(|event| matches!(
            event,
            AudioEvent::Pcm {
                stream_id: 2,
                start_sample: 0,
                samples,
            } if samples == &vec![2.0; 160]
        )));
        runtime.stop_capture().expect("stop runtime");
    }

    #[test]
    fn a_paused_stream_that_fails_reopens_paused_without_losing_that_state() {
        let (mut runtime, controls, _) = fake_runtime(
            vec![true, true],
            test_recovery(60, Some(3)),
            Duration::from_millis(3),
        );
        wait_for(&runtime, Duration::from_secs(2), |_, metrics| {
            metrics.delivered_samples >= 160
        });
        let _ = drain_events(&runtime);
        runtime.pause().expect("pause healthy stream");
        assert_eq!(runtime.status().state, CaptureRunState::Paused);
        assert_eq!(controls.lock().unwrap()[0].pauses.load(Ordering::SeqCst), 1);
        controls.lock().unwrap()[0].fail("simulated paused endpoint loss");
        wait_for(&runtime, Duration::from_secs(2), |status, _| {
            status.state == CaptureRunState::Recovering
        });
        let (reconnected, metrics) = wait_for(&runtime, Duration::from_secs(3), |status, _| {
            status.stream_id == 2 && status.healthy
        });
        assert_eq!(reconnected.state, CaptureRunState::Paused);
        assert_eq!(metrics.recoveries, 1);
        assert_eq!(controls.lock().unwrap()[1].pauses.load(Ordering::SeqCst), 1);
        thread::sleep(Duration::from_millis(30));
        assert_eq!(
            runtime.metrics().delivered_samples,
            160,
            "replacement stays quiet because the user had paused"
        );
        runtime.resume().expect("resume after replacement");
        wait_for(&runtime, Duration::from_secs(2), |status, metrics| {
            status.state == CaptureRunState::Running && metrics.delivered_samples >= 320
        });
        assert_eq!(
            controls.lock().unwrap()[1].resumes.load(Ordering::SeqCst),
            1
        );
        runtime.stop_capture().expect("stop runtime");
    }

    #[test]
    fn default_endpoint_follow_reopens_a_fresh_stream_even_if_the_old_one_is_healthy() {
        let (mut runtime, controls, opens) = fake_runtime(
            vec![true, true],
            test_recovery(18, Some(2)),
            Duration::from_millis(3),
        );
        wait_for(&runtime, Duration::from_secs(2), |_, metrics| {
            metrics.delivered_samples >= 160
        });
        let initial = drain_events(&runtime);
        assert!(initial.iter().any(|event| matches!(
            event,
            AudioEvent::Started { stream_id: 1, descriptor }
                if descriptor.device_name == "fake-endpoint-1"
        )));
        {
            let controls = controls.lock().unwrap();
            assert!(controls[0].healthy.load(Ordering::Acquire));
            controls[0].pcm.lock().unwrap().push_back(1.5_f32);
            controls[0].followed_change.store(true, Ordering::Release);
        }

        let (status, metrics) = wait_for(&runtime, Duration::from_secs(3), |status, metrics| {
            status.stream_id == 2
                && status.healthy
                && status.state == CaptureRunState::Running
                && metrics.streams_started == 2
                && metrics.delivered_samples >= 321
        });
        assert_eq!(status.device_name.as_deref(), Some("fake-endpoint-2"));
        assert_eq!(metrics.endpoint_changes, 1);
        assert_eq!(
            metrics.faults, 0,
            "following a default is not a device fault"
        );
        assert_eq!(metrics.recovery_attempts, 1);
        assert_eq!(metrics.recoveries, 1);
        assert_eq!(metrics.switches, 0, "the selected source did not change");
        assert_eq!(metrics.streams_started, 2);
        assert_eq!(opens.load(Ordering::SeqCst), 2);

        let events = drain_events(&runtime);
        let started2 = events
            .iter()
            .position(|event| {
                matches!(
                    event,
                    AudioEvent::Started { stream_id: 2, descriptor }
                        if descriptor.device_name == "fake-endpoint-2"
                )
            })
            .expect("new default endpoint starts a fresh stream");
        assert!(events[..started2].iter().any(|event| matches!(
            event,
            AudioEvent::StateChanged {
                stream_id: 1,
                state: CaptureRunState::Recovering
            }
        )));
        assert!(
            events[..started2].iter().any(|event| matches!(
                event,
                AudioEvent::Pcm { stream_id: 1, start_sample: 160, samples }
                    if samples == &vec![1.5_f32]
            )),
            "tail from the old endpoint is delivered before the boundary"
        );
        assert!(events[started2 + 1..].iter().any(|event| matches!(
            event,
            AudioEvent::Pcm { stream_id: 2, start_sample: 0, samples }
                if samples == &vec![2.0_f32; 160]
        )));
        assert!(
            events[started2 + 1..]
                .iter()
                .all(|event| !matches!(event, AudioEvent::Pcm { stream_id: 1, .. })),
            "the old endpoint never leaks samples into the new stream"
        );
        runtime.stop_capture().expect("stop runtime");
    }

    #[test]
    fn default_endpoint_follow_during_pause_opens_the_replacement_paused() {
        let (mut runtime, controls, _) = fake_runtime(
            vec![true, true],
            test_recovery(18, Some(2)),
            Duration::from_millis(3),
        );
        wait_for(&runtime, Duration::from_secs(2), |_, metrics| {
            metrics.delivered_samples >= 160
        });
        let _ = drain_events(&runtime);
        runtime.pause().expect("pause healthy stream");
        assert_eq!(runtime.status().state, CaptureRunState::Paused);
        let _ = drain_events(&runtime);
        controls.lock().unwrap()[0]
            .followed_change
            .store(true, Ordering::Release);

        let (status, metrics) = wait_for(&runtime, Duration::from_secs(3), |status, _| {
            status.stream_id == 2 && status.state == CaptureRunState::Paused && status.healthy
        });
        assert_eq!(status.device_name.as_deref(), Some("fake-endpoint-2"));
        assert_eq!(metrics.endpoint_changes, 1);
        assert_eq!(metrics.faults, 0);
        assert_eq!(metrics.recoveries, 1);
        assert_eq!(
            controls.lock().unwrap()[1].pauses.load(Ordering::SeqCst),
            1,
            "replacement is paused before it is announced"
        );
        thread::sleep(Duration::from_millis(30));
        assert_eq!(
            runtime.metrics().delivered_samples,
            160,
            "the paused replacement must not drain new endpoint audio"
        );
        runtime.resume().expect("resume replacement endpoint");
        wait_for(&runtime, Duration::from_secs(2), |status, metrics| {
            status.state == CaptureRunState::Running
                && status.stream_id == 2
                && metrics.delivered_samples >= 320
        });
        assert_eq!(
            controls.lock().unwrap()[1].resumes.load(Ordering::SeqCst),
            1
        );
        let events = drain_events(&runtime);
        let started2 = events
            .iter()
            .position(|event| matches!(event, AudioEvent::Started { stream_id: 2, .. }))
            .expect("paused replacement publishes Started");
        assert!(events[started2 + 1..].iter().any(|event| matches!(
            event,
            AudioEvent::StateChanged {
                stream_id: 2,
                state: CaptureRunState::Paused
            }
        )));
        assert!(events[started2 + 1..].iter().any(|event| matches!(
            event,
            AudioEvent::Pcm { stream_id: 2, start_sample: 0, samples }
                if samples == &vec![2.0_f32; 160]
        )));
        runtime.stop_capture().expect("stop runtime");
    }

    #[test]
    fn slow_consumer_retains_contiguous_audio_and_pause_boundary() {
        let (tx, rx) = event_queue::channel(2, 48_000);
        let counters = AtomicCounters::default();
        let mut next = 0;
        for _ in 0..300 {
            send_pcm(&tx, &counters, 1, &mut next, vec![0.1; 160]);
        }
        let _ = tx.try_send(AudioEvent::StateChanged {
            stream_id: 1,
            state: CaptureRunState::Paused,
        });
        let mut samples = 0;
        let mut paused = false;
        while let Ok(event) = rx.try_recv() {
            match event {
                AudioEvent::Pcm { samples: pcm, .. } => samples += pcm.len(),
                AudioEvent::StateChanged {
                    state: CaptureRunState::Paused,
                    ..
                } => paused = true,
                _ => {}
            }
        }
        assert_eq!(
            samples, 48_000,
            "three seconds must survive a stalled decode"
        );
        assert!(paused, "pause boundary must follow retained PCM");
    }

    #[test]
    fn invalid_runtime_limits_are_rejected_before_opening_a_device() {
        assert!(
            AudioRuntime::start_with_options(
                AudioSource::System,
                0,
                DEFAULT_EVENT_CAPACITY,
                DEFAULT_POLL_INTERVAL,
            )
            .err()
            .expect("zero sample capacity must fail")
            .to_string()
            .contains("capture capacity")
        );
        assert!(
            AudioRuntime::start_with_options(
                AudioSource::System,
                DEFAULT_CAPACITY_SAMPLES,
                0,
                DEFAULT_POLL_INTERVAL,
            )
            .err()
            .expect("zero event capacity must fail")
            .to_string()
            .contains("event capacity")
        );
        assert!(
            AudioRuntime::start_with_options(
                AudioSource::System,
                DEFAULT_CAPACITY_SAMPLES,
                DEFAULT_EVENT_CAPACITY,
                Duration::ZERO,
            )
            .err()
            .expect("zero poll interval must fail")
            .to_string()
            .contains("poll interval")
        );
    }

    #[test]
    fn bounded_runtime_queue_counts_drops_and_keeps_stream_clock_moving() {
        let (event_tx, event_rx) = event_queue::channel(1, 3);
        let counters = AtomicCounters::default();
        let mut next_sample = 0;
        send_pcm(
            &event_tx,
            &counters,
            7,
            &mut next_sample,
            vec![0.1, 0.2, 0.3],
        );
        send_pcm(&event_tx, &counters, 7, &mut next_sample, vec![0.4, 0.5]);
        send_pcm(&event_tx, &counters, 7, &mut next_sample, Vec::new());
        assert_eq!(
            next_sample, 5,
            "dropped audio must still advance the timeline"
        );
        let metrics = counters.snapshot();
        assert_eq!(metrics.pcm_chunks_delivered, 1);
        assert_eq!(metrics.delivered_samples, 3);
        assert_eq!(metrics.backpressure_dropped_chunks, 1);
        assert_eq!(metrics.backpressure_dropped_samples, 2);
        match event_rx.try_recv().expect("first bounded event delivered") {
            AudioEvent::Pcm {
                stream_id,
                start_sample,
                samples,
            } => {
                assert_eq!(stream_id, 7);
                assert_eq!(start_sample, 0);
                assert_eq!(samples, vec![0.1, 0.2, 0.3]);
            }
            other => panic!("unexpected event {other:?}"),
        }
        assert_eq!(event_rx.try_recv(), Err(TryRecvError::Empty));
        assert!((samples_to_ms(16_000) - 1_000.0).abs() < f64::EPSILON);
    }
}
