//! Asynchronous owner for the pure `TranslationJobLedger`.
//!
//! The Dart service performs translation on a separate task while the live
//! captions keep consuming ASR updates. Equal requests that are waiting or in
//! flight share the same future. This module is the Rust scheduling boundary
//! for that behaviour: the caller gets an immediate ticket, a dedicated
//! worker thread drains the ledger serially, and every caller waiting for the
//! same key receives the result through a token channel.
//!
//! Wiring this owner into `IncrementalCaptionPipeline`'s provisional/final
//! translation flow is the next integration step; the ledger and this owner
//! are already independently tested.

use std::collections::HashMap;
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use livetrans_core::{TranslationAdmission, TranslationJobLedger};

/// A translation function owned by the asynchronous worker thread. It receives
/// the job's provisional flag so a backend can ask for lower-latency streaming
/// options for a draft while keeping the final request on the normal path.
type TranslateFn = Box<
    dyn FnMut(&str, &[String], bool, &mut (dyn FnMut(&str) + Send)) -> Result<String, String>
        + Send
        + 'static,
>;

/// Immediate result of submitting text to the owner.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TranslationTicket {
    /// The bounded LRU already knew this request.
    Cached(String),
    /// Text was empty after Dart-compatible whitespace normalization.
    EmptyText,
    /// The ledger's waiting queue is full.
    QueueFull,
    /// A queued or in-flight request owns this token. Its result arrives from
    /// [`TranslationOwner::recv_timeout`] / [`TranslationOwner::try_next`].
    Pending(u64),
    /// The owner has been shut down.
    Stopped,
}

/// One token completion. A shared in-flight request produces one completion
/// per token but only one call to the translation function.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TranslationCompletion {
    pub token: u64,
    pub outcome: Result<String, String>,
}

/// One partial translation produced while a provisional job is running. It is
/// sent to every token currently coalesced on the in-flight request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TranslationPartial {
    pub token: u64,
    pub text: String,
}

/// Counters mirrored from the ledger for diagnostics/tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TranslationOwnerStats {
    pub queued: usize,
    pub in_flight: usize,
    pub cache_entries: usize,
    pub cache_hits: usize,
    pub worker_requests: usize,
}

struct OwnerState {
    ledger: TranslationJobLedger,
    /// In-flight/queued request key -> tokens waiting for its completion.
    waiters: HashMap<String, Vec<u64>>,
    next_token: u64,
    stopping: bool,
    stopped: bool,
}

impl OwnerState {
    fn new(ledger: TranslationJobLedger) -> Self {
        Self {
            ledger,
            waiters: HashMap::new(),
            next_token: 1,
            stopping: false,
            stopped: false,
        }
    }

    fn register(&mut self, key: String) -> u64 {
        let token = self.next_token;
        self.next_token = self.next_token.wrapping_add(1).max(1);
        self.waiters.entry(key).or_default().push(token);
        token
    }
}

struct OwnerShared {
    state: Mutex<OwnerState>,
    changed: Condvar,
    notify: std::sync::OnceLock<Box<dyn Fn() + Send + Sync>>,
    completions: Mutex<Sender<TranslationCompletion>>,
    partials: Mutex<Sender<TranslationPartial>>,
}

impl OwnerShared {
    fn lock_state(&self) -> std::sync::MutexGuard<'_, OwnerState> {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn send(&self, completion: TranslationCompletion) {
        let sender = self
            .completions
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if sender.send(completion).is_ok() {
            drop(sender);
            if let Some(notify) = self.notify.get() {
                notify();
            }
        }
    }

    fn send_partial(&self, partial: TranslationPartial) {
        let sender = self
            .partials
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if sender.send(partial).is_ok() {
            drop(sender);
            if let Some(notify) = self.notify.get() {
                notify();
            }
        }
    }
}

/// Asynchronous, single-worker owner of a `TranslationJobLedger`.
///
/// The ledger's cache/admission checks run under a short lock on the caller
/// thread. Translation itself never runs on the caller thread: the worker
/// pops `begin_next()` jobs in FIFO order. A duplicate admission (`Pending`)
/// registers another token under the same key, so callers are coalesced both
/// while queued and while executing. Success caches in the ledger; a failure
/// removes the in-flight key without caching so the next submission retries.
pub struct TranslationOwner {
    shared: Arc<OwnerShared>,
    completions: Receiver<TranslationCompletion>,
    partials: Receiver<TranslationPartial>,
    worker: Option<JoinHandle<()>>,
}

impl TranslationOwner {
    /// Spawn the owner thread. `translate` is called serially with the
    /// normalized source text and bounded context history of each job.
    pub fn spawn(
        ledger: TranslationJobLedger,
        mut translate: impl FnMut(&str, &[String]) -> Result<String, String> + Send + 'static,
    ) -> std::io::Result<Self> {
        Self::spawn_streaming(
            ledger,
            move |text: &str,
                  context: &[String],
                  _provisional: bool,
                  _on_partial: &mut (dyn FnMut(&str) + Send)| {
                translate(text, context)
            },
        )
    }

    /// Spawn the owner with token-boundary partial translations. The callback
    /// is forwarded only for provisional jobs; finals never stream tokens.
    pub fn spawn_streaming(
        ledger: TranslationJobLedger,
        translate: impl FnMut(
            &str,
            &[String],
            bool,
            &mut (dyn FnMut(&str) + Send),
        ) -> Result<String, String>
        + Send
        + 'static,
    ) -> std::io::Result<Self> {
        let state = OwnerState::new(ledger);
        let (sender, completions) = mpsc::channel();
        let (partial_sender, partials) = mpsc::channel();
        let shared = Arc::new(OwnerShared {
            state: Mutex::new(state),
            changed: Condvar::new(),
            notify: std::sync::OnceLock::new(),
            completions: Mutex::new(sender),
            partials: Mutex::new(partial_sender),
        });
        let worker_shared = Arc::clone(&shared);
        let mut translate: TranslateFn = Box::new(translate);
        let worker = thread::Builder::new()
            .name("livetrans-translation-owner".into())
            .spawn(move || run_worker(&worker_shared, &mut translate))?;
        Ok(Self {
            shared,
            completions,
            partials,
            worker: Some(worker),
        })
    }

    /// Register one nonblocking wake callback before submitting live work.
    /// Output is already in its channel when this callback runs.
    pub fn set_output_waker(&mut self, wake: impl Fn() + Send + Sync + 'static) {
        assert!(self.shared.notify.set(Box::new(wake)).is_ok());
    }

    /// Admit/queue a final translation request without blocking on inference.
    pub fn submit(&self, text: &str, context: &[String]) -> TranslationTicket {
        self.submit_with_provisional(text, context, false)
    }

    /// Admit/queue a provisional (partial-caption) translation. The ledger keys
    /// provisional drafts separately from finals so an in-flight draft can
    /// answer later partials while a final with the same text still asks for
    /// its own translation, matching the Dart generation/revision identity.
    pub fn submit_provisional(&self, text: &str, context: &[String]) -> TranslationTicket {
        self.submit_with_provisional(text, context, true)
    }

    fn submit_with_provisional(
        &self,
        text: &str,
        context: &[String],
        provisional: bool,
    ) -> TranslationTicket {
        let mut state = self.shared.lock_state();
        if state.stopped || state.stopping {
            return TranslationTicket::Stopped;
        }
        match state.ledger.admit(text, provisional, context) {
            TranslationAdmission::EmptyText => TranslationTicket::EmptyText,
            TranslationAdmission::Cached(value) => TranslationTicket::Cached(value),
            TranslationAdmission::QueueFull => TranslationTicket::QueueFull,
            TranslationAdmission::Pending { key } => {
                let token = state.register(key);
                TranslationTicket::Pending(token)
            }
            TranslationAdmission::Queued(job) => {
                let token = state.register(job.key);
                drop(state);
                self.shared.changed.notify_all();
                TranslationTicket::Pending(token)
            }
        }
    }

    /// Remove one completed token if the worker has finished one.
    pub fn try_next(&mut self) -> Option<TranslationCompletion> {
        self.completions.try_recv().ok()
    }

    /// Remove one token-boundary partial if the worker produced one.
    pub fn try_next_partial(&mut self) -> Option<TranslationPartial> {
        self.partials.try_recv().ok()
    }

    /// Wait for the next completed token.
    pub fn recv_timeout(
        &mut self,
        timeout: Duration,
    ) -> Result<TranslationCompletion, RecvTimeoutError> {
        self.completions.recv_timeout(timeout)
    }

    /// Clear a completed generation before accepting work after a UI clear.
    /// The caller serializes admissions and consumes the old ticket first.
    pub fn reset_idle_ledger(&mut self) {
        let mut state = self.shared.lock_state();
        assert!(state.waiters.is_empty(), "cannot reset an active ledger");
        state.ledger =
            TranslationJobLedger::new(state.ledger.max_pending(), state.ledger.max_cache_entries());
    }

    /// Snapshot the ledger counters.
    pub fn stats(&self) -> TranslationOwnerStats {
        let state = self.shared.lock_state();
        TranslationOwnerStats {
            queued: state.ledger.queue_len(),
            in_flight: state.ledger.in_flight_len(),
            cache_entries: state.ledger.cache_len(),
            cache_hits: state.ledger.cache_hits(),
            worker_requests: state.ledger.request_count(),
        }
    }

    /// Stop the worker and drain all token completions it produced (including
    /// errors for tokens cancelled before execution). Consumes the owner;
    /// `Drop` performs the same stop without returning the drained channel.
    pub fn shutdown(mut self) -> Vec<TranslationCompletion> {
        self.stop();
        self.completions.try_iter().collect()
    }

    fn stop(&mut self) {
        let Some(worker) = self.worker.take() else {
            return;
        };
        {
            let mut state = self.shared.lock_state();
            state.stopping = true;
        }
        self.shared.changed.notify_all();
        let _ = worker.join();
    }
}

impl Drop for TranslationOwner {
    fn drop(&mut self) {
        self.stop();
    }
}

fn run_worker(shared: &Arc<OwnerShared>, translate: &mut TranslateFn) {
    loop {
        let job = {
            let mut state = shared.lock_state();
            loop {
                if state.stopping {
                    break None;
                }
                if let Some(job) = state.ledger.begin_next() {
                    break Some(job);
                }
                state = shared
                    .changed
                    .wait(state)
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
            }
        };
        let Some(job) = job else {
            break;
        };
        let trace_translation = std::env::var_os("LIVETRANS_TRACE_TRANSLATION").is_some();
        let translate_started = std::time::Instant::now();
        if trace_translation {
            eprintln!(
                "[translation-trace] begin provisional={} text={:?}",
                job.provisional, job.text
            );
        }
        let outcome = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut forward = |text: &str| {
                if !job.provisional {
                    return;
                }
                let targets = shared.lock_state().waiters.get(&job.key).cloned();
                for token in targets.unwrap_or_default() {
                    shared.send_partial(TranslationPartial {
                        token,
                        text: text.to_owned(),
                    });
                }
            };
            translate(&job.text, &job.history, job.provisional, &mut forward)
        })) {
            Ok(outcome) => outcome,
            Err(_) => Err("翻译 worker 异常中止".to_string()),
        };
        if trace_translation {
            eprintln!(
                "[translation-trace] end provisional={} elapsed_ms={} ok={} text={:?}",
                job.provisional,
                translate_started.elapsed().as_millis(),
                outcome.is_ok(),
                job.text
            );
        }
        let completions = {
            let mut state = shared.lock_state();
            match &outcome {
                Ok(text) => state.ledger.complete(&job.key, text),
                Err(_) => state.ledger.fail(&job.key),
            }
            state
                .waiters
                .remove(&job.key)
                .unwrap_or_default()
                .into_iter()
                .map(|token| TranslationCompletion {
                    token,
                    outcome: outcome.clone(),
                })
                .collect::<Vec<_>>()
        };
        for completion in completions {
            shared.send(completion);
        }
    }

    let cancelled = {
        let mut state = shared.lock_state();
        while let Some(job) = state.ledger.begin_next() {
            state.ledger.fail(&job.key);
        }
        let mut cancelled = Vec::new();
        for (_, tokens) in state.waiters.drain() {
            for token in tokens {
                cancelled.push(TranslationCompletion {
                    token,
                    outcome: Err("翻译 owner 已停止".to_string()),
                });
            }
        }
        state.stopped = true;
        cancelled
    };
    for completion in cancelled {
        shared.send(completion);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    fn pending_token(ticket: TranslationTicket) -> u64 {
        match ticket {
            TranslationTicket::Pending(token) => token,
            other => panic!("expected a pending ticket, got {other:?}"),
        }
    }

    fn receive(owner: &mut TranslationOwner) -> TranslationCompletion {
        owner
            .recv_timeout(Duration::from_secs(2))
            .expect("translation completion within two seconds")
    }

    #[test]
    fn owner_coalesces_in_flight_requests_and_caches_completion() {
        let calls = Arc::new(Mutex::new(Vec::<String>::new()));
        let histories = Arc::new(Mutex::new(Vec::<Vec<String>>::new()));
        let (started_tx, started_rx) = mpsc::channel::<()>();
        let (release_tx, release_rx) = mpsc::channel::<()>();
        let closure_calls = Arc::clone(&calls);
        let closure_histories = Arc::clone(&histories);
        let mut owner = TranslationOwner::spawn(
            TranslationJobLedger::with_defaults(),
            move |text, history| {
                closure_calls.lock().unwrap().push(text.to_owned());
                closure_histories.lock().unwrap().push(history.to_vec());
                if text == "hello there" {
                    started_tx.send(()).unwrap();
                    release_rx.recv_timeout(Duration::from_secs(2)).unwrap();
                }
                Ok(format!("译文:{text}"))
            },
        )
        .unwrap();
        let context = vec!["previous line".to_string()];
        let first = pending_token(owner.submit("  hello   there  ", &context));
        started_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("worker enters the first request");
        let second = pending_token(owner.submit("hello there", &context));
        assert_ne!(first, second);
        assert_eq!(owner.stats().in_flight, 1);
        assert_eq!(owner.stats().queued, 0);
        release_tx.send(()).unwrap();

        let mut tokens = Vec::new();
        for _ in 0..2 {
            let completion = receive(&mut owner);
            assert_eq!(completion.outcome.as_deref(), Ok("译文:hello there"));
            tokens.push(completion.token);
        }
        tokens.sort_unstable();
        let mut expected = vec![first, second];
        expected.sort_unstable();
        assert_eq!(tokens, expected);
        assert_eq!(*calls.lock().unwrap(), vec!["hello there"]);
        assert_eq!(*histories.lock().unwrap(), vec![vec!["previous line"]]);
        assert_eq!(
            owner.submit("hello there", &context),
            TranslationTicket::Cached("译文:hello there".into())
        );
        let stats = owner.stats();
        assert_eq!(stats.worker_requests, 1);
        assert_eq!(stats.in_flight, 0);
        assert_eq!(stats.cache_hits, 1);
        assert_eq!(stats.cache_entries, 1);
        let _ = owner.shutdown();
    }

    #[test]
    fn owner_runs_queued_jobs_serially_and_does_not_cache_failures() {
        let calls = Arc::new(Mutex::new(Vec::<String>::new()));
        let closure_calls = Arc::clone(&calls);
        let mut owner = TranslationOwner::spawn(
            TranslationJobLedger::with_defaults(),
            move |text, _history| {
                closure_calls.lock().unwrap().push(text.to_owned());
                if text == "bad" {
                    Err("boom".to_string())
                } else {
                    Ok(format!("ok:{text}"))
                }
            },
        )
        .unwrap();
        let one = pending_token(owner.submit("one", &[]));
        let bad = pending_token(owner.submit("bad", &[]));
        let two = pending_token(owner.submit("two", &[]));
        assert_eq!(owner.submit("   ", &[]), TranslationTicket::EmptyText);

        let mut completed = HashMap::new();
        for _ in 0..3 {
            let completion = receive(&mut owner);
            completed.insert(completion.token, completion.outcome);
        }
        assert_eq!(completed.get(&one), Some(&Ok("ok:one".to_string())));
        assert_eq!(completed.get(&bad), Some(&Err("boom".to_string())));
        assert_eq!(completed.get(&two), Some(&Ok("ok:two".to_string())));
        assert_eq!(*calls.lock().unwrap(), vec!["one", "bad", "two"]);
        assert_eq!(owner.stats().worker_requests, 3);
        assert_eq!(owner.stats().in_flight, 0);

        let retry = pending_token(owner.submit("bad", &[]));
        let completion = receive(&mut owner);
        assert_eq!(completion.token, retry);
        assert_eq!(completion.outcome, Err("boom".to_string()));
        assert_eq!(owner.stats().worker_requests, 4);
        assert_eq!(owner.stats().cache_entries, 2);
        let _ = owner.shutdown();
    }

    #[test]
    fn shutdown_finishes_the_running_job_and_cancels_waiting_tokens() {
        let (started_tx, started_rx) = mpsc::channel::<()>();
        let (release_tx, release_rx) = mpsc::channel::<()>();
        let owner = TranslationOwner::spawn(
            TranslationJobLedger::with_defaults(),
            move |text, _history| {
                started_tx.send(()).unwrap();
                release_rx.recv_timeout(Duration::from_secs(2)).unwrap();
                Ok(format!("done:{text}"))
            },
        )
        .unwrap();
        let running = pending_token(owner.submit("blocking", &[]));
        started_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("first request starts");
        let waiting = pending_token(owner.submit("queued", &[]));
        assert_eq!(owner.stats().queued, 1);

        let releaser = thread::spawn(move || {
            thread::sleep(Duration::from_millis(40));
            release_tx.send(()).unwrap();
        });
        let started = Instant::now();
        let leftovers = owner.shutdown();
        releaser.join().unwrap();
        assert!(started.elapsed() < Duration::from_secs(2));
        assert_eq!(leftovers.len(), 2);
        let running_completion = leftovers
            .iter()
            .find(|completion| completion.token == running)
            .unwrap();
        assert_eq!(running_completion.outcome, Ok("done:blocking".to_string()));
        let waiting_completion = leftovers
            .iter()
            .find(|completion| completion.token == waiting)
            .unwrap();
        assert_eq!(
            waiting_completion.outcome,
            Err("翻译 owner 已停止".to_string())
        );
    }

    #[test]
    fn provisional_and_final_requests_do_not_share_a_cache_entry() {
        let calls = Arc::new(Mutex::new(Vec::<String>::new()));
        let worker_calls = Arc::clone(&calls);
        let mut owner = TranslationOwner::spawn(
            TranslationJobLedger::with_defaults(),
            move |text, _history| {
                worker_calls.lock().unwrap().push(text.to_owned());
                Ok(format!("译文:{text}"))
            },
        )
        .unwrap();
        let draft = pending_token(owner.submit_provisional("hello there", &[]));
        let completion = receive(&mut owner);
        assert_eq!(completion.token, draft);
        assert_eq!(completion.outcome, Ok("译文:hello there".to_string()));
        assert_eq!(
            owner.submit_provisional("hello there", &[]),
            TranslationTicket::Cached("译文:hello there".into())
        );
        // A final with the same text is a different ledger key and must be
        // translated on its own rather than receiving the provisional cache.
        let final_token = pending_token(owner.submit("hello there", &[]));
        let completion = receive(&mut owner);
        assert_eq!(completion.token, final_token);
        assert_eq!(completion.outcome, Ok("译文:hello there".to_string()));
        assert_eq!(
            owner.submit("hello there", &[]),
            TranslationTicket::Cached("译文:hello there".into())
        );
        assert_eq!(owner.stats().worker_requests, 2);
        assert_eq!(calls.lock().unwrap().len(), 2);
        let _ = owner.shutdown();
    }

    #[test]
    fn streaming_owner_forwards_partial_tokens_only_for_provisional_jobs() {
        let mut owner = TranslationOwner::spawn_streaming(
            TranslationJobLedger::with_defaults(),
            |text, _history, provisional, on_partial| {
                if provisional {
                    on_partial("今");
                    on_partial("今天");
                }
                Ok(format!("译文:{text}"))
            },
        )
        .unwrap();
        let draft = pending_token(owner.submit_provisional("today we meet", &[]));
        let completion = receive(&mut owner);
        assert_eq!(completion.token, draft);
        assert_eq!(completion.outcome, Ok("译文:today we meet".to_string()));
        // Tokens are sent before the completion on the same worker thread, so
        // both are already queued when the completion becomes observable.
        assert_eq!(
            owner.try_next_partial(),
            Some(TranslationPartial {
                token: draft,
                text: "今".into(),
            })
        );
        assert_eq!(
            owner.try_next_partial(),
            Some(TranslationPartial {
                token: draft,
                text: "今天".into(),
            })
        );
        assert_eq!(owner.try_next_partial(), None);

        let final_token = pending_token(owner.submit("today we meet.", &[]));
        let completion = receive(&mut owner);
        assert_eq!(completion.token, final_token);
        assert_eq!(completion.outcome, Ok("译文:today we meet.".to_string()));
        assert_eq!(owner.try_next_partial(), None);
        assert_eq!(owner.stats().worker_requests, 2);
        let _ = owner.shutdown();
    }
}
