//! State machine for switching the live audio input source.
//!
//! Faithful port of the request queue in Flutter `Session.setAudioSource` /
//! `Session._drainAudioSourceRequests` (`lib/state/session.dart`). The Dart
//! version awaits `live.setAudioSource(target)`; CPUI has no async runtime, so
//! the same loop is advanced by service events:
//!
//! * [`AudioSourceSwitch::select`] starts an attempt or queues the latest
//!   requested source while an attempt is in flight.
//! * [`AudioSourceSwitch::succeeded`] is called on `StreamStarted` and reports
//!   the source the worker actually started.
//! * [`AudioSourceSwitch::failed`] is called on the `switch_source` error stage.
//!
//! Every transition returns a [`SwitchStep`] telling the caller what to send to
//! the worker, which preference to persist and which status message to show.
//! The original behaviour kept here: a newer request replaces an older pending
//! target, a failed switch is rolled back to the last *confirmed* source, and
//! the persisted preference only follows a confirmed start.

use livetrans_core::AudioSourcePreference as AudioSource;

pub(crate) const SWITCHING_MESSAGE: &str = "正在切换音频源";

pub(crate) fn source_label(source: AudioSource) -> &'static str {
    match source {
        AudioSource::System => "系统音频",
        AudioSource::Microphone => "系统麦克风",
    }
}

/// What the CPUI host should do after a transition. Several actions can be
/// combined: for example rollback sends the fallback source and persists it.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(crate) struct SwitchStep {
    /// Source to send to `livetrans-live`/`livetrans-audio` right now.
    pub send: Option<AudioSource>,
    /// Source to write to the persisted preference (`prefs.audio_source`).
    pub preference: Option<AudioSource>,
    /// Status line for `last_action`.
    pub message: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Attempt {
    Switch(AudioSource),
    Restore {
        target: AudioSource,
        fallback: AudioSource,
    },
}

/// The part of the live session state that drives source switching:
/// `live.audioSource`, `live.hasError`, the confirmed source and the latest
/// requested (not yet attempted) source.
#[derive(Debug)]
pub(crate) struct AudioSourceSwitch {
    confirmed: AudioSource,
    live: AudioSource,
    requested: Option<AudioSource>,
    attempt: Option<Attempt>,
    has_error: bool,
}

impl AudioSourceSwitch {
    pub(crate) fn new(source: AudioSource) -> Self {
        Self {
            confirmed: source,
            live: source,
            requested: None,
            attempt: None,
            has_error: false,
        }
    }

    #[cfg(test)]
    pub(crate) fn confirmed(&self) -> AudioSource {
        self.confirmed
    }

    #[cfg(test)]
    pub(crate) fn live(&self) -> AudioSource {
        self.live
    }

    #[cfg(test)]
    pub(crate) fn requested(&self) -> Option<AudioSource> {
        self.requested
    }

    pub(crate) fn is_switching(&self) -> bool {
        self.attempt.is_some()
    }

    #[cfg(test)]
    pub(crate) fn has_error(&self) -> bool {
        self.has_error
    }

    /// User selected `target`. Mirrors the first half of `setAudioSource` and
    /// the top of the drain loop:
    /// * selecting the healthy live source only confirms it;
    /// * while an attempt is in flight the latest selection is queued and the
    ///   call returns an empty step;
    /// * otherwise an attempt is started immediately.
    pub(crate) fn select(&mut self, target: AudioSource) -> SwitchStep {
        if self.attempt.is_some() {
            self.requested = Some(target);
            return SwitchStep::default();
        }
        if target == self.live && !self.has_error {
            self.confirmed = target;
            return SwitchStep {
                preference: Some(target),
                ..SwitchStep::default()
            };
        }
        self.requested = Some(target);
        self.begin_next()
    }

    /// Runs the loop head until either a source has to be sent or there is no
    /// pending request left.
    fn begin_next(&mut self) -> SwitchStep {
        loop {
            let Some(target) = self.requested.take() else {
                self.attempt = None;
                return SwitchStep::default();
            };
            if target == self.live && !self.has_error {
                self.confirmed = target;
                continue;
            }
            self.attempt = Some(Attempt::Switch(target));
            return SwitchStep {
                send: Some(target),
                message: Some(SWITCHING_MESSAGE.to_owned()),
                ..SwitchStep::default()
            };
        }
    }

    /// A stream started with the reported actual source. Returns the next step
    /// of the drain loop (possibly the next queued switch).
    pub(crate) fn succeeded(&mut self, actual: AudioSource) -> SwitchStep {
        self.live = actual;
        let Some(attempt) = self.attempt.take() else {
            // `Start` was confirmed: the original `finally` block saves the
            // confirmed source when there is no error.
            self.has_error = false;
            self.confirmed = actual;
            return SwitchStep {
                preference: Some(actual),
                ..SwitchStep::default()
            };
        };
        match attempt {
            Attempt::Switch(target) => {
                if actual == target {
                    self.has_error = false;
                    self.confirmed = target;
                    self.begin_next()
                } else {
                    // A different source started than the requested one: the
                    // Dart check `live.audioSource == target && !live.hasError`
                    // is false, so the failure path runs without `hasError`.
                    self.has_error = false;
                    self.after_switch_failure(target)
                }
            }
            Attempt::Restore { target, fallback } => {
                self.has_error = false;
                if self.requested.is_some() {
                    return self.begin_next();
                }
                if actual == fallback {
                    self.confirmed = fallback;
                    SwitchStep {
                        message: Some(format!(
                            "切换到{}失败，已恢复为{}，请检查音频设备",
                            source_label(target),
                            source_label(fallback)
                        )),
                        ..SwitchStep::default()
                    }
                } else {
                    SwitchStep {
                        message: Some(format!(
                            "切换到{}失败，且无法恢复{}，请检查音频设备",
                            source_label(target),
                            source_label(fallback)
                        )),
                        ..SwitchStep::default()
                    }
                }
            }
        }
    }

    /// The live worker reported an error while a switch was being awaited.
    /// Returns the rollback/next attempt step.
    pub(crate) fn failed(&mut self) -> SwitchStep {
        self.has_error = true;
        let Some(attempt) = self.attempt.take() else {
            return SwitchStep::default();
        };
        match attempt {
            Attempt::Switch(target) => self.after_switch_failure(target),
            Attempt::Restore { target, fallback } => {
                if self.requested.is_some() {
                    return self.begin_next();
                }
                SwitchStep {
                    message: Some(format!(
                        "切换到{}失败，且无法恢复{}，请检查音频设备",
                        source_label(target),
                        source_label(fallback)
                    )),
                    ..SwitchStep::default()
                }
            }
        }
    }

    /// Shared tail of the drain loop after an awaited switch did not succeed.
    fn after_switch_failure(&mut self, target: AudioSource) -> SwitchStep {
        if self.requested.is_some() {
            // A newer user selection exists: never roll back for the older one.
            return self.begin_next();
        }
        let fallback = self.confirmed;
        if target == fallback {
            return SwitchStep {
                message: Some(format!(
                    "切换到{}失败，请检查音频设备后重试",
                    source_label(target)
                )),
                ..SwitchStep::default()
            };
        }
        self.attempt = Some(Attempt::Restore { target, fallback });
        SwitchStep {
            send: Some(fallback),
            preference: Some(fallback),
            message: Some(format!(
                "切换到{}失败，正在恢复{}",
                source_label(target),
                source_label(fallback)
            )),
        }
    }

    /// Stopping the live session abandons any in-flight or queued switch. The
    /// error flag stays until the next successful start clears it.
    pub(crate) fn stopped(&mut self) {
        self.attempt = None;
        self.requested = None;
    }

    /// The service command carrying a switch could not be delivered at all.
    pub(crate) fn abort(&mut self) {
        self.attempt = None;
        self.requested = None;
        self.has_error = true;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn new(system: bool) -> AudioSourceSwitch {
        AudioSourceSwitch::new(if system {
            AudioSource::System
        } else {
            AudioSource::Microphone
        })
    }

    #[test]
    fn a_successful_switch_confirms_the_source() {
        let mut switch = new(true);
        let step = switch.select(AudioSource::Microphone);
        assert_eq!(step.send, Some(AudioSource::Microphone));
        assert_eq!(step.preference, None);
        assert_eq!(step.message.as_deref(), Some(SWITCHING_MESSAGE));
        assert!(switch.is_switching());

        let step = switch.succeeded(AudioSource::Microphone);
        assert_eq!(step.send, None);
        assert_eq!(step.preference, None);
        assert!(!switch.is_switching());
        assert_eq!(switch.live(), AudioSource::Microphone);
        assert_eq!(switch.confirmed(), AudioSource::Microphone);
    }

    #[test]
    fn a_failed_switch_rolls_back_to_the_confirmed_source_and_says_so() {
        let mut switch = new(true);
        let _ = switch.select(AudioSource::Microphone);
        let step = switch.failed();
        assert_eq!(step.send, Some(AudioSource::System));
        assert_eq!(step.preference, Some(AudioSource::System));
        assert!(
            step.message
                .as_deref()
                .is_some_and(|message| message.contains("正在恢复系统音频"))
        );

        let step = switch.succeeded(AudioSource::System);
        assert_eq!(step.send, None);
        assert!(
            step.message
                .as_deref()
                .is_some_and(|message| message.contains("已恢复为系统音频"))
        );
        assert_eq!(switch.confirmed(), AudioSource::System);
        assert!(!switch.is_switching());
    }

    #[test]
    fn failed_rollback_reports_that_the_fallback_could_not_be_restored() {
        let mut switch = new(true);
        let _ = switch.select(AudioSource::Microphone);
        let _ = switch.failed(); // entering rollback
        let step = switch.failed();
        assert_eq!(step.send, None);
        assert!(
            step.message
                .as_deref()
                .is_some_and(|message| message.contains("无法恢复系统音频"))
        );
        assert!(!switch.is_switching());
        assert_eq!(switch.confirmed(), AudioSource::System);
    }

    #[test]
    fn a_newer_selection_replaces_the_pending_one_and_skips_rollback() {
        let mut switch = new(true);
        let _ = switch.select(AudioSource::Microphone);
        let queued = switch.select(AudioSource::System);
        assert_eq!(queued, SwitchStep::default());
        assert_eq!(switch.requested(), Some(AudioSource::System));

        // The older attempt failed; the newer request is attempted next, not a
        // rollback to the source that was already requested again.
        let step = switch.failed();
        assert_eq!(step.send, Some(AudioSource::System));
        assert_eq!(step.preference, None);
        let step = switch.succeeded(AudioSource::System);
        assert_eq!(step.send, None);
        assert!(!switch.is_switching());
        assert_eq!(switch.confirmed(), AudioSource::System);
    }

    #[test]
    fn a_new_request_arriving_during_rollback_runs_after_the_restore_settles() {
        let mut switch = new(true);
        let _ = switch.select(AudioSource::Microphone);
        let _ = switch.failed(); // awaiting the restore of System
        assert_eq!(
            switch.select(AudioSource::Microphone),
            SwitchStep::default()
        );
        let step = switch.succeeded(AudioSource::System);
        assert_eq!(step.send, Some(AudioSource::Microphone));
        assert!(switch.is_switching());
        // The restore does not change the last confirmed source before the
        // queued request is attempted (the original `continue`s before that).
        assert_eq!(switch.confirmed(), AudioSource::System);
        let step = switch.succeeded(AudioSource::Microphone);
        assert_eq!(step.send, None);
        assert_eq!(switch.confirmed(), AudioSource::Microphone);
    }

    #[test]
    fn selecting_the_healthy_live_source_is_a_confirmation_without_a_send() {
        let mut switch = new(true);
        let step = switch.select(AudioSource::System);
        assert_eq!(step.send, None);
        assert_eq!(step.preference, Some(AudioSource::System));
        assert_eq!(step.message, None);
        assert!(!switch.is_switching());
    }

    #[test]
    fn retrying_after_a_failure_attempts_the_source_again() {
        let mut switch = new(true);
        switch.failed(); // an async failure without an attempt in flight
        assert!(switch.has_error());
        let step = switch.select(AudioSource::System);
        assert_eq!(step.send, Some(AudioSource::System));
        assert!(switch.is_switching());
        let step = switch.failed();
        assert_eq!(step.send, None);
        assert!(
            step.message
                .as_deref()
                .is_some_and(|message| message.contains("请检查音频设备后重试"))
        );
        assert!(!switch.is_switching());
        assert_eq!(switch.confirmed(), AudioSource::System);
    }

    #[test]
    fn an_initial_stream_start_confirms_and_persists_the_preference() {
        let mut switch = new(true);
        let step = switch.succeeded(AudioSource::Microphone);
        assert_eq!(step.preference, Some(AudioSource::Microphone));
        assert_eq!(switch.confirmed(), AudioSource::Microphone);
        assert_eq!(switch.live(), AudioSource::Microphone);
        assert!(!switch.has_error());
    }

    #[test]
    fn stopping_abandons_pending_and_in_flight_switches() {
        let mut switch = new(true);
        let _ = switch.select(AudioSource::Microphone);
        let _ = switch.select(AudioSource::System);
        switch.stopped();
        assert!(!switch.is_switching());
        assert_eq!(switch.requested(), None);
        assert_eq!(switch.confirmed(), AudioSource::System);
    }
}
