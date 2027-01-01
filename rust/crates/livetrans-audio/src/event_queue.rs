//! Ordered, sample-bounded capture delivery. Adjacent PCM is one queue entry,
//! so a slow inference call cannot exhaust control slots with 10 ms packets.
//!
//! The runtime channel enables the disk spill ported from Dart's
//! `RealtimePipeline`: when its in-memory sample budget is reached, the oldest
//! PCM chunk is moved to [`AudioBacklog`] and read back in the same FIFO slot
//! instead of being dropped. Control events keep their original queue order.
use super::AudioEvent;
use livetrans_core::AudioBacklog;
use std::collections::VecDeque;
use std::sync::mpsc::{RecvTimeoutError, TryRecvError, TrySendError};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

enum QueuedEvent {
    Event(AudioEvent),
    Spilled {
        stream_id: u64,
        start_sample: u64,
        samples: usize,
    },
}

struct State {
    events: VecDeque<QueuedEvent>,
    samples: usize,
    spilled_samples: usize,
    spilled_chunks: usize,
    backlog_add_failures: u64,
    backlog_read_failures: u64,
    backlog: AudioBacklog,
    sender_alive: bool,
    receiver_alive: bool,
}
struct Shared {
    state: Mutex<State>,
    ready: Condvar,
    event_limit: usize,
    sample_limit: usize,
    backlog_enabled: bool,
}
pub(super) struct EventSender(Arc<Shared>);
pub(super) struct EventReceiver(Arc<Shared>);

#[cfg(test)]
pub(super) fn channel(events: usize, samples: usize) -> (EventSender, EventReceiver) {
    channel_inner(events, samples, false)
}

/// Capture queue used by `AudioRuntime`: overflow is persisted instead of
/// dropped. The legacy [`channel`] remains the bounded, drop-on-full primitive
/// used by deterministic backpressure tests.
pub(super) fn channel_with_backlog(events: usize, samples: usize) -> (EventSender, EventReceiver) {
    channel_inner(events, samples, true)
}

fn channel_inner(
    events: usize,
    samples: usize,
    backlog_enabled: bool,
) -> (EventSender, EventReceiver) {
    let shared = Arc::new(Shared {
        state: Mutex::new(State {
            events: VecDeque::new(),
            samples: 0,
            spilled_samples: 0,
            spilled_chunks: 0,
            backlog_add_failures: 0,
            backlog_read_failures: 0,
            backlog: AudioBacklog::new(),
            sender_alive: true,
            receiver_alive: true,
        }),
        ready: Condvar::new(),
        event_limit: events,
        sample_limit: samples,
        backlog_enabled,
    });
    (EventSender(shared.clone()), EventReceiver(shared))
}

/// Moves the oldest in-memory PCM chunk to disk while keeping its FIFO
/// position. Returns `false` when there is no PCM to spill or the disk write
/// fails (the original chunk then stays in memory for the caller to drop).
fn spill_oldest_pcm(state: &mut State) -> bool {
    let Some(index) = state
        .events
        .iter()
        .position(|entry| matches!(entry, QueuedEvent::Event(AudioEvent::Pcm { .. })))
    else {
        return false;
    };
    let Some(QueuedEvent::Event(AudioEvent::Pcm {
        stream_id,
        start_sample,
        samples,
    })) = state.events.remove(index)
    else {
        return false;
    };
    let length = samples.len();
    match state.backlog.add(&samples) {
        Ok(()) => {
            state.samples -= length;
            state.spilled_samples += length;
            state.spilled_chunks += 1;
            state.events.insert(
                index,
                QueuedEvent::Spilled {
                    stream_id,
                    start_sample,
                    samples: length,
                },
            );
            true
        }
        Err(_) => {
            state.backlog_add_failures = state.backlog_add_failures.saturating_add(1);
            state.events.insert(
                index,
                QueuedEvent::Event(AudioEvent::Pcm {
                    stream_id,
                    start_sample,
                    samples,
                }),
            );
            false
        }
    }
}

/// Pops one deliverable event. A spilled entry is materialized from the
/// backlog at the exact point it was queued, after older control events and
/// before newer in-memory PCM. A disk read error drops that chunk (reported as
/// an empty PCM event so the consumer's sample clock detects the gap); later
/// in-memory events still flow.
fn pop_queued(state: &mut State) -> Option<AudioEvent> {
    let queued = state.events.pop_front()?;
    match queued {
        QueuedEvent::Event(event) => {
            state.samples = state
                .samples
                .saturating_sub(event.pcm().map_or(0, |(_, _, samples)| samples.len()));
            Some(event)
        }
        QueuedEvent::Spilled {
            stream_id,
            start_sample,
            samples: length,
        } => {
            state.spilled_chunks = state.spilled_chunks.saturating_sub(1);
            state.spilled_samples = state.spilled_samples.saturating_sub(length);
            match state.backlog.remove_first() {
                Ok(samples) => Some(AudioEvent::Pcm {
                    stream_id,
                    start_sample,
                    samples,
                }),
                Err(_) => {
                    state.backlog_read_failures = state.backlog_read_failures.saturating_add(1);
                    Some(AudioEvent::Pcm {
                        stream_id,
                        start_sample,
                        samples: Vec::new(),
                    })
                }
            }
        }
    }
}
impl EventSender {
    pub(super) fn try_send(&self, event: AudioEvent) -> Result<(), TrySendError<AudioEvent>> {
        let mut state = self.0.state.lock().unwrap_or_else(|e| e.into_inner());
        if !state.receiver_alive {
            return Err(TrySendError::Disconnected(event));
        }
        let count = event.pcm().map_or(0, |(_, _, pcm)| pcm.len());
        if count > self.0.sample_limit {
            return Err(TrySendError::Full(event));
        }
        while state.samples.saturating_add(count) > self.0.sample_limit {
            if !self.0.backlog_enabled || !spill_oldest_pcm(&mut state) {
                return Err(TrySendError::Full(event));
            }
        }
        if let AudioEvent::Pcm {
            stream_id,
            start_sample,
            samples,
        } = &event
            && let Some(QueuedEvent::Event(AudioEvent::Pcm {
                stream_id: previous,
                start_sample: start,
                samples: tail,
            })) = state.events.back_mut()
            && previous == stream_id
            && start.saturating_add(tail.len() as u64) == *start_sample
            && tail.len() + samples.len() <= 12 * super::OUTPUT_SAMPLE_RATE as usize
        {
            tail.extend_from_slice(samples);
            state.samples += count;
            self.0.ready.notify_one();
            return Ok(());
        }
        if state.events.len() >= self.0.event_limit {
            return Err(TrySendError::Full(event));
        }
        state.samples += count;
        state.events.push_back(QueuedEvent::Event(event));
        self.0.ready.notify_one();
        Ok(())
    }

    /// Deliver a final capture tail after the owning session has sent Stop and
    /// is draining this queue concurrently. Unlike the realtime `try_send`,
    /// this waits for capacity so a full queue cannot discard final speech.
    /// Only a disconnected receiver or a single packet larger than the whole
    /// configured sample budget is rejected without waiting.
    pub(super) fn send_terminal(&self, event: AudioEvent) -> Result<(), TrySendError<AudioEvent>> {
        let count = event.pcm().map_or(0, |(_, _, pcm)| pcm.len());
        let mut state = self.0.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if !state.receiver_alive {
                return Err(TrySendError::Disconnected(event));
            }
            if count > self.0.sample_limit {
                return Err(TrySendError::Full(event));
            }
            if count == 0 {
                return Ok(());
            }
            if state.samples.saturating_add(count) <= self.0.sample_limit {
                if let AudioEvent::Pcm {
                    stream_id,
                    start_sample,
                    samples,
                } = &event
                    && let Some(QueuedEvent::Event(AudioEvent::Pcm {
                        stream_id: previous,
                        start_sample: start,
                        samples: tail,
                    })) = state.events.back_mut()
                    && previous == stream_id
                    && start.saturating_add(tail.len() as u64) == *start_sample
                    && tail.len() + samples.len() <= 12 * super::OUTPUT_SAMPLE_RATE as usize
                {
                    tail.extend_from_slice(samples);
                    state.samples += count;
                    self.0.ready.notify_all();
                    return Ok(());
                }
                if state.events.len() < self.0.event_limit {
                    state.samples += count;
                    state.events.push_back(QueuedEvent::Event(event));
                    self.0.ready.notify_all();
                    return Ok(());
                }
            }
            state = self
                .0
                .ready
                .wait(state)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
    }
}
impl EventReceiver {
    pub(super) fn pending_samples(&self) -> usize {
        let state = self.0.state.lock().unwrap_or_else(|e| e.into_inner());
        state.samples.saturating_add(state.spilled_samples)
    }

    pub(super) fn try_recv(&self) -> Result<AudioEvent, TryRecvError> {
        let mut state = self.0.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(event) = pop_queued(&mut state) {
            self.0.ready.notify_all();
            return Ok(event);
        }
        Err(if state.sender_alive {
            TryRecvError::Empty
        } else {
            TryRecvError::Disconnected
        })
    }
    pub(super) fn recv_timeout(&self, timeout: Duration) -> Result<AudioEvent, RecvTimeoutError> {
        let start = Instant::now();
        let mut state = self.0.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(event) = pop_queued(&mut state) {
                self.0.ready.notify_all();
                return Ok(event);
            }
            if !state.sender_alive {
                return Err(RecvTimeoutError::Disconnected);
            }
            let remaining = timeout.saturating_sub(start.elapsed());
            if remaining.is_zero() {
                return Err(RecvTimeoutError::Timeout);
            }
            (state, _) = self
                .0
                .ready
                .wait_timeout(state, remaining)
                .unwrap_or_else(|e| e.into_inner());
        }
    }
}
impl Drop for EventSender {
    fn drop(&mut self) {
        self.0
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .sender_alive = false;
        self.0.ready.notify_one();
    }
}
impl Drop for EventReceiver {
    fn drop(&mut self) {
        let mut state = self.0.state.lock().unwrap_or_else(|e| e.into_inner());
        state.receiver_alive = false;
        // A receiver that is gone will never materialize spilled frames.
        // Delete the private temporary directory immediately rather than
        // waiting for the sender to be dropped too.
        state.backlog.clear();
        state.spilled_samples = 0;
        state.spilled_chunks = 0;
        drop(state);
        self.0.ready.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;

    fn pcm(start_sample: u64, len: usize) -> AudioEvent {
        AudioEvent::Pcm {
            stream_id: 1,
            start_sample,
            samples: vec![0.1; len],
        }
    }

    #[test]
    fn terminal_tail_waits_for_consumer_instead_of_being_dropped() {
        let (tx, rx) = channel(1, 8);
        tx.try_send(pcm(0, 8)).unwrap();
        let producer = thread::spawn(move || tx.send_terminal(pcm(8, 8)));
        thread::sleep(Duration::from_millis(20));
        assert!(
            !producer.is_finished(),
            "terminal send must wait while full"
        );
        assert!(matches!(rx.try_recv(), Ok(AudioEvent::Pcm { .. })));
        let delivered = producer.join().unwrap();
        assert!(
            delivered.is_ok(),
            "consumer draining frees terminal capacity"
        );
        match rx.try_recv() {
            Ok(AudioEvent::Pcm {
                start_sample,
                samples,
                ..
            }) => {
                assert_eq!(start_sample, 8);
                assert_eq!(samples.len(), 8);
            }
            other => panic!("expected terminal tail, got {other:?}"),
        }
    }

    #[test]
    fn terminal_tail_rejects_packet_that_can_never_fit() {
        let (tx, _rx) = channel(4, 8);
        assert!(matches!(
            tx.send_terminal(pcm(0, 9)),
            Err(TrySendError::Full(_))
        ));
    }

    #[test]
    fn backlog_spills_oldest_pcm_and_restores_it_in_order() {
        let (tx, rx) = channel_with_backlog(8, 4);
        tx.try_send(pcm(0, 4)).unwrap();
        tx.try_send(pcm(4, 2)).unwrap();
        assert_eq!(rx.pending_samples(), 6);
        {
            let state = tx.0.state.lock().unwrap();
            assert_eq!(state.samples, 2, "only the newest chunk stays in memory");
            assert_eq!(state.spilled_samples, 4);
            assert_eq!(state.spilled_chunks, 1);
            assert!(state.backlog.temporary_directory().is_some());
        }

        let first = rx.try_recv().unwrap();
        let (stream_id, start_sample, samples) = first.pcm().unwrap();
        assert_eq!((stream_id, start_sample, samples.len()), (1, 0, 4));
        assert!(samples.iter().all(|sample| *sample == 0.1));
        assert_eq!(rx.pending_samples(), 2);
        {
            let state = tx.0.state.lock().unwrap();
            assert_eq!(state.spilled_chunks, 0);
            assert_eq!(state.spilled_samples, 0);
            assert!(
                state.backlog.temporary_directory().is_none(),
                "draining the last spilled frame removes its temporary directory"
            );
        }

        let second = rx.try_recv().unwrap();
        let (stream_id, start_sample, samples) = second.pcm().unwrap();
        assert_eq!((stream_id, start_sample, samples.len()), (1, 4, 2));
        assert!(matches!(rx.try_recv(), Err(TryRecvError::Empty)));
    }

    #[test]
    fn backlog_spill_keeps_control_events_before_older_pcm() {
        let (tx, rx) = channel_with_backlog(8, 4);
        tx.try_send(AudioEvent::StateChanged {
            stream_id: 1,
            state: crate::CaptureRunState::Running,
        })
        .unwrap();
        tx.try_send(pcm(0, 4)).unwrap();
        tx.try_send(pcm(4, 2)).unwrap();

        assert!(matches!(
            rx.try_recv().unwrap(),
            AudioEvent::StateChanged { .. }
        ));
        let spilled = rx.try_recv().unwrap();
        let (_, start_sample, samples) = spilled.pcm().unwrap();
        assert_eq!((start_sample, samples.len()), (0, 4));
        let newest = rx.try_recv().unwrap();
        let (_, start_sample, samples) = newest.pcm().unwrap();
        assert_eq!((start_sample, samples.len()), (4, 2));
    }

    #[test]
    fn backlog_spills_repeatedly_and_returns_every_chunk_in_fifo_order() {
        let (tx, rx) = channel_with_backlog(16, 4);
        for start in (0..12u64).step_by(2) {
            tx.try_send(pcm(start, 2)).unwrap();
        }
        {
            let state = tx.0.state.lock().unwrap();
            assert_eq!(state.samples, 4);
            assert_eq!(state.spilled_samples, 8);
            // Contiguous packets were coalesced into two 4-sample chunks on
            // disk; the newest 4-sample chunk is still in memory.
            assert_eq!(state.spilled_chunks, 2);
        }
        for start in (0..12u64).step_by(4) {
            let event = rx.try_recv().unwrap();
            let (stream_id, got_start, samples) = event.pcm().unwrap();
            assert_eq!((stream_id, got_start, samples.len()), (1, start, 4));
        }
        assert!(matches!(rx.try_recv(), Err(TryRecvError::Empty)));
        {
            let state = tx.0.state.lock().unwrap();
            assert_eq!(state.spilled_chunks, 0);
            assert_eq!(state.spilled_samples, 0);
            assert!(state.backlog.is_empty());
        }
    }

    #[test]
    fn dropping_the_receiver_deletes_spilled_pcm_files() {
        let (tx, rx) = channel_with_backlog(8, 4);
        tx.try_send(pcm(0, 4)).unwrap();
        tx.try_send(pcm(4, 2)).unwrap();
        let directory = {
            let state = tx.0.state.lock().unwrap();
            state
                .backlog
                .temporary_directory()
                .expect("the full queue has spilled to disk")
                .to_path_buf()
        };
        assert!(directory.exists());
        drop(rx);
        assert!(
            !directory.exists(),
            "dropping the receiver removes its backlog directory immediately"
        );
    }

    #[test]
    fn legacy_channel_still_drops_on_full_when_backlog_is_disabled() {
        let (tx, rx) = channel(1, 4);
        tx.try_send(pcm(0, 4)).unwrap();
        assert!(matches!(tx.try_send(pcm(4, 2)), Err(TrySendError::Full(_))));
        assert!(matches!(rx.try_recv(), Ok(AudioEvent::Pcm { .. })));
    }
}
