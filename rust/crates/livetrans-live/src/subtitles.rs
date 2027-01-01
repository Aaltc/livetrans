//! Delivery clock shared by WASAPI and timed replay. Never waits on a decode.
use super::*;
use livetrans_pipeline::{
    SemanticSegmenter, TRANSLATION_CONTEXT_SENTENCES,
    translation_owner::{TranslationOwner, TranslationTicket},
};

// Recognition owns the only strong sender. Translation signals are best
// effort: a full queue already guarantees that dispatch will run step().
type Mailbox = SyncSender<Option<LiveEvent>>;
pub(super) struct InputSender(Arc<Mailbox>);
pub(super) struct Input {
    incoming: Receiver<Option<LiveEvent>>,
    wake: std::sync::Weak<Mailbox>,
}

pub(super) fn channel(capacity: usize) -> (InputSender, Input) {
    let (tx, incoming) = mpsc::sync_channel(capacity);
    let tx = Arc::new(tx);
    let wake = Arc::downgrade(&tx);
    (InputSender(tx), Input { incoming, wake })
}

impl InputSender {
    pub(super) fn send(&self, event: LiveEvent) -> Result<(), ()> {
        self.0.send(Some(event)).map_err(|_| ())
    }
}

// OPUS occasionally appends several ASCII dots to a complete Chinese
// line. Respect real pauses, spellings and decimal endings.
fn caption_translation(source: &str, text: &str) -> String {
    let text = text.trim();
    let source = source.trim_end();
    let stem = text.trim_end_matches(['.', ' ']);
    if text[stem.len()..].bytes().filter(|&b| b == b'.').count() >= 2
        && !source.ends_with("..")
        && !source.ends_with('…')
        && stem.ends_with(|ch| matches!(ch, '一'..='鿿'))
    {
        let punctuation = if source.ends_with('?') {
            "？"
        } else if source.ends_with('!') {
            "！"
        } else if source.ends_with('.') {
            "。"
        } else {
            ""
        };
        return format!("{stem}{punctuation}");
    }
    text.to_owned()
}

// Collect callbacks from the same audio batch, then start translation
// independently of the next decode. A burst can't extend its own deadline.
const PREVIEW_INTERVAL: Duration = Duration::from_millis(8);
const MIN_PREVIEW_GAP: Duration = Duration::from_millis(200);

fn word_key(text: &str) -> &str {
    text.trim_end_matches(['.', ',', '!', '?', ';', ':'])
}

// At rollover Whisper can insert an unrelated fragment, then repeat the
// beginning of the preceding preview verbatim. Only realign when the second
// occurrence recovers more of *that same* line and adds new right context.
// Endpoint text, intentional short repetitions and other IDs bypass this.
fn align_preview(old: &str, new: &str) -> String {
    let previous: Vec<_> = old.split_whitespace().collect();
    if previous.len() < 6 {
        return new.to_owned();
    }
    let words: Vec<_> = new.split_whitespace().collect();
    let matched = |at: usize| {
        previous
            .iter()
            .zip(&words[at..])
            .take_while(|(a, b)| word_key(a).eq_ignore_ascii_case(word_key(b)))
            .count()
    };
    let first = matched(0);
    if first < 4 || first >= previous.len() {
        return new.to_owned();
    }
    for at in first + 2..=words.len().saturating_sub(previous.len()).min(18) {
        let count = matched(at);
        if count > first && count + 1 >= previous.len() && at + count < words.len() {
            return words[at..].join(" ");
        }
    }
    new.to_owned()
}

struct Final {
    stream: u64,
    caption: LiveCaption,
    context: Vec<String>,
}
enum Job {
    Final(Final),
    Preview(u64),
    Discard,
}

pub(super) struct LiveTranslator {
    pub(super) owner: TranslationOwner,
    pub(super) full_preview: bool,
}

// Hold only an exact, complete preview on this open row. It is not a
// caption, and a revised prefix invalidates it immediately.
struct Lead {
    source: String,
    translation: String,
}

impl Lead {
    fn suffix<'a>(&self, incoming: &'a str) -> Option<&'a str> {
        let tail = incoming.strip_prefix(&self.source)?.strip_prefix(' ')?;
        let mut words = tail.split_whitespace();
        if matches!(words.next()?, "and" | "but" | "so" | "where" | "because") && words.count() >= 2
        {
            Some(tail)
        } else {
            None
        }
    }
}

struct Subtitles {
    lead: Option<Lead>,
    full_preview: bool,
    owner: TranslationOwner,
    snapshot: LiveUpdate,
    // One replaceable line. It never enters the queue of committed IDs.
    preview: Option<LiveUpdate>,
    revision: u64,
    dirty: bool,
    ready: bool,
    next_tick: Instant,
    last_preview: Option<Instant>,
    skipped_regression: bool,
    history: VecDeque<String>,
    finals: VecDeque<Final>,
    unlabelled: VecDeque<(u64, LiveCaption)>,
    running: Option<(u64, Job)>,
    hits: u64,
}

impl Subtitles {
    fn new(owner: TranslationOwner) -> Self {
        Self {
            owner,
            snapshot: StreamingUpdate::default().into(),
            lead: None,
            full_preview: false,
            preview: None,
            revision: 0,
            dirty: false,
            ready: false,
            next_tick: Instant::now() + PREVIEW_INTERVAL,
            last_preview: None,
            skipped_regression: false,
            history: VecDeque::new(),
            finals: VecDeque::new(),
            unlabelled: VecDeque::new(),
            running: None,
            hits: 0,
        }
    }

    fn clear(&mut self) {
        self.lead = None;
        self.preview = None;
        self.dirty = false;
        self.ready = false;
        self.last_preview = None;
        self.skipped_regression = false;
        self.finals.clear();
        self.unlabelled.clear();
        self.history.clear();
        self.snapshot = StreamingUpdate::default().into();
        if let Some((_, job)) = &mut self.running {
            *job = Job::Discard;
        } else {
            self.owner.reset_idle_ledger();
        }
    }

    fn accept(&mut self, event: &mut LiveEvent) -> bool {
        match event {
            LiveEvent::ResultsCleared => self.clear(),
            LiveEvent::Update(update) => {
                // Capture the context at submission, not at completion. English
                // is delivered even if the serial worker is still translating.
                for caption in &update.captions {
                    self.finals.push_back(Final {
                        stream: update.stream_id,
                        caption: caption.clone(),
                        context: self.history.iter().cloned().collect(),
                    });
                    if self.history.len() == TRANSLATION_CONTEXT_SENTENCES {
                        self.history.pop_front();
                    }
                    self.history
                        .push_back(SemanticSegmenter::paragraph_text(&caption.source));
                }
                // A blank decode while the utterance is still open isn't a
                // retraction. Only the endpoint or a commit owns that decision.
                let mut source = update.partial.trim().to_owned();
                if update.captions.is_empty() {
                    if source.is_empty() {
                        if !update.decoded || update.partial_end_ms != 0 || self.preview.is_none() {
                            return false;
                        }
                    } else if let Some(old) = self
                        .preview
                        .as_ref()
                        .filter(|p| p.stream_id == update.stream_id)
                    {
                        source = align_preview(&old.partial, &source);
                        if old.partial == source {
                            return false;
                        }
                        // A shortened retry is common on long utterances. Give
                        // one more decode a chance, never suppress a final.
                        let old_words = old.partial.split_whitespace().count();
                        if !self.skipped_regression
                            && old_words >= 8
                            && source.split_whitespace().count() * 2 < old_words
                            && old.partial_start_ms == update.partial_start_ms
                            && update.partial_end_ms >= old.partial_end_ms
                        {
                            self.skipped_regression = true;
                            return false;
                        }
                    }
                }
                if self.full_preview {
                    self.lead = self
                        .preview
                        .as_ref()
                        .filter(|old| {
                            update.captions.is_empty()
                                && old.stream_id == update.stream_id
                                && old.partial_start_ms == update.partial_start_ms
                                && old.partial_end_ms <= update.partial_end_ms
                        })
                        .and_then(|old| {
                            self.lead
                                .take()
                                .filter(|lead| lead.suffix(&source).is_some())
                                .or_else(|| {
                                    if old.partial_translation_status
                                        != TranslationStatus::Translated
                                        || old.partial.split_whitespace().count() < 8
                                    {
                                        return None;
                                    }
                                    let lead = Lead {
                                        source: old.partial.trim_end_matches(['.', ',']).to_owned(),
                                        translation: old.partial_translation.clone(),
                                    };
                                    lead.suffix(&source).is_some().then_some(lead)
                                })
                        });
                }
                self.skipped_regression = false;
                if !source.is_empty() && !self.dirty && !self.ready {
                    self.next_tick = Instant::now() + PREVIEW_INTERVAL;
                    if let Some(previous) = self.last_preview {
                        self.next_tick = self.next_tick.max(previous + MIN_PREVIEW_GAP);
                    }
                }
                self.revision = self.revision.wrapping_add(1);
                self.preview = None;
                self.ready = false;
                self.dirty = !source.is_empty();
                update.transcript.clear();
                update.partial = source;
                update.partial_translation.clear();
                update.partial_translation_status = TranslationStatus::Idle;
                update.partial_revision = 0;
                // Late patches are independent of the changing current line.
                self.snapshot = update.clone();
                self.snapshot.captions.clear();
                self.snapshot.partial.clear();
                self.snapshot.partial_start_ms = 0;
                self.snapshot.partial_end_ms = 0;
                self.snapshot.decoded = false;
                self.snapshot.asr_decode_ms = 0;
                if self.dirty {
                    update.partial_revision = self.revision;
                    update.partial_translation_status = TranslationStatus::Pending;
                    let mut active = update.clone();
                    active.captions.clear();
                    active.decoded = false;
                    active.asr_decode_ms = 0;
                    self.preview = Some(active);
                }
            }
            _ => {}
        }
        true
    }

    // The initial diarizer span starts at stream origin, even if the
    // first usable voice embedding arrives after a short translated line.
    // Patch only that stream's existing IDs, without resubmitting text.
    fn initial_speaker(&mut self, stream: u64, speaker: usize) -> Option<LiveEvent> {
        for item in &mut self.finals {
            if item.stream == stream {
                item.caption.speaker_id.get_or_insert(speaker);
            }
        }
        if let Some((_, Job::Final(item))) = &mut self.running
            && item.stream == stream
        {
            item.caption.speaker_id.get_or_insert(speaker);
        }
        if self.snapshot.stream_id != stream {
            return None;
        }
        self.snapshot.current_speaker_id = Some(speaker);
        if let Some(current) = &mut self.preview {
            current.current_speaker_id = Some(speaker);
        }
        let mut revision = self.snapshot.clone();
        self.unlabelled.retain(|(id, caption)| {
            if *id != stream {
                return true;
            }
            let mut previous = caption.clone();
            previous.speaker_id = Some(speaker);
            revision.captions.push(previous);
            false
        });
        (!revision.captions.is_empty()).then_some(LiveEvent::Update(revision))
    }

    fn complete(
        &mut self,
        job: Job,
        result: Result<String, String>,
        cached: bool,
    ) -> Option<LiveEvent> {
        match job {
            Job::Discard => {
                self.owner.reset_idle_ledger();
                None
            }
            Job::Preview(revision) => {
                let active = self.preview.as_ref()?;
                let text = result.ok()?;
                if revision != active.partial_revision || text.trim().is_empty() {
                    return None;
                }
                let mut line = active.clone();
                line.partial_translation = caption_translation(&line.partial, &text);
                if let Some(lead) = &self.lead {
                    line.partial_translation = format!(
                        "{}，{}",
                        lead.translation.trim_end_matches(['。', '，', '.', ',']),
                        line.partial_translation.trim_start_matches(['，', ','])
                    );
                }
                line.partial_translation_status = TranslationStatus::Translated;
                if self.full_preview {
                    self.preview = Some(line.clone());
                }
                Some(LiveEvent::Update(line))
            }
            Job::Final(mut pending) => {
                match result {
                    Ok(text) if text.trim().is_empty() => {
                        pending.caption.translation_error = Some("empty translation".into())
                    }
                    Ok(text) => {
                        pending.caption.translation =
                            Some(caption_translation(&pending.caption.source, &text))
                    }
                    Err(message) => pending.caption.translation_error = Some(message),
                }
                pending.caption.translation_cached = cached;
                self.hits += u64::from(cached);
                // A late final only patches its own ID. Keep the current
                // speaker and window intact in the event snapshot.
                let mut revision = self.snapshot.clone();
                revision.stream_id = pending.stream;
                if pending.caption.speaker_id.is_none() {
                    // A session without speaker tracking never emits an initial mark.
                    if self.unlabelled.len() >= 32 {
                        self.unlabelled.pop_front();
                    }
                    self.unlabelled
                        .push_back((pending.stream, pending.caption.clone()));
                }
                revision.captions.push(pending.caption);
                Some(LiveEvent::Update(revision))
            }
        }
    }

    fn deliver_result(
        &mut self,
        done: livetrans_pipeline::translation_owner::TranslationCompletion,
        emit: &mut impl FnMut(LiveEvent) -> bool,
    ) -> bool {
        if self
            .running
            .as_ref()
            .is_some_and(|(token, _)| *token == done.token)
        {
            let (_, job) = self.running.take().unwrap();
            if let Some(event) = self.complete(job, done.outcome, false) {
                return emit(event);
            }
        }
        true
    }

    fn step(&mut self, emit: &mut impl FnMut(LiveEvent) -> bool) -> bool {
        let now = Instant::now();
        if self.dirty && now >= self.next_tick {
            self.ready = true;
            self.dirty = false;
        }
        while let Some(part) = self.owner.try_next_partial() {
            if let Some((token, Job::Preview(revision))) = &self.running
                && *token == part.token
                && let Some(line) = self.preview.as_mut()
                && line.partial_revision == *revision
                && !part.text.trim().is_empty()
                && line.partial_translation != part.text
            {
                line.partial_translation = part.text;
                if !emit(LiveEvent::Update(line.clone())) {
                    return false;
                }
            }
        }
        while let Some(done) = self.owner.try_next() {
            if !self.deliver_result(done, emit) {
                return false;
            }
        }
        while self.running.is_none() {
            // Drain every part of a committed sentence before starting
            // another speculative translation on the same serial worker.
            let (job, ticket) = if self.ready
                && self.finals.is_empty()
                && let Some(line) = &self.preview
            {
                self.ready = false;
                self.last_preview = Some(Instant::now());
                let mut context = self.history.clone();
                let source = if let Some(lead) = &self.lead
                    && let Some(tail) = lead.suffix(&line.partial)
                {
                    if context.len() == TRANSLATION_CONTEXT_SENTENCES {
                        context.pop_front();
                    }
                    context.push_back(SemanticSegmenter::paragraph_text(&lead.source));
                    tail
                } else {
                    self.lead = None;
                    &line.partial
                };
                let context = context.into_iter().collect::<Vec<_>>();
                // The slower CT2 Large lane has time for the same search
                // as a final. Publish atomically, still revision-checked.
                // The ledger reuses this only for matching text AND context.
                let text = SemanticSegmenter::paragraph_text(source);
                let ticket = if self.full_preview {
                    self.owner.submit(&text, &context)
                } else {
                    self.owner.submit_provisional(&text, &context)
                };
                (Job::Preview(line.partial_revision), ticket)
            } else if let Some(f) = self.finals.pop_front() {
                let ticket = self.owner.submit(
                    &SemanticSegmenter::paragraph_text(&f.caption.source),
                    &f.context,
                );
                (Job::Final(f), ticket)
            } else {
                break;
            };
            let value = match ticket {
                TranslationTicket::Pending(id) => {
                    self.running = Some((id, job));
                    break;
                }
                TranslationTicket::Cached(text) => Ok(text),
                _ => Err(format!("translation admission failed: {ticket:?}")),
            };
            let cached = value.is_ok();
            if let Some(event) = self.complete(job, value, cached)
                && !emit(event)
            {
                return false;
            }
        }
        true
    }
}

pub(super) fn dispatch(
    LiveTranslator {
        mut owner,
        full_preview,
    }: LiveTranslator,
    input: Input,
    mut emit: impl FnMut(LiveEvent) -> bool,
) -> u64 {
    let Input {
        incoming: input,
        wake,
    } = input;
    owner.set_output_waker(move || {
        if let Some(queue) = wake.upgrade() {
            let _ = queue.try_send(None);
        }
    });
    let mut state = Subtitles::new(owner);
    state.full_preview = full_preview;
    loop {
        let event = if state.dirty {
            input.recv_timeout(state.next_tick.saturating_duration_since(Instant::now()))
        } else {
            input
                .recv()
                .map_err(|_| mpsc::RecvTimeoutError::Disconnected)
        };
        match event {
            Ok(Some(mut event)) => {
                let visible = state.accept(&mut event);
                let patch = match &event {
                    LiveEvent::Speaker(u) if u.initial => {
                        state.initial_speaker(u.stream_id, u.speaker_id)
                    }
                    _ => None,
                };
                if (visible && !emit(event)) || patch.is_some_and(|update| !emit(update)) {
                    return state.hits;
                }
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
            Ok(None) | Err(mpsc::RecvTimeoutError::Timeout) => {}
        }
        if !state.step(&mut emit) {
            return state.hits;
        }
    }
    state.preview = None;
    state.dirty = false;
    state.ready = false;
    let deadline = Instant::now() + Duration::from_secs(12);
    while !state.finals.is_empty() || state.running.is_some() {
        if Instant::now() >= deadline {
            if let Some((_, Job::Final(pending))) = state.running.take() {
                state.finals.push_front(pending);
            }
            while let Some(pending) = state.finals.pop_front() {
                if let Some(event) = state.complete(
                    Job::Final(pending),
                    Err("translation drain timed out".into()),
                    false,
                ) && !emit(event)
                {
                    break;
                }
            }
            break;
        }
        if !state.step(&mut emit) {
            break;
        }
        if state.running.is_some()
            && let Ok(done) = state
                .owner
                .recv_timeout(deadline.saturating_duration_since(Instant::now()))
            && !state.deliver_result(done, &mut emit)
        {
            break;
        }
    }
    state.hits
}

#[cfg(test)]
mod tests {
    use super::*;
    use livetrans_core::TranslationJobLedger;

    fn streaming(owner: TranslationOwner) -> LiveTranslator {
        LiveTranslator {
            owner,
            full_preview: false,
        }
    }

    #[test]
    fn ready_preview_waits_for_all_committed_parts() {
        let owner = TranslationOwner::spawn_streaming(
            TranslationJobLedger::with_defaults(),
            |_, _, _, _| Ok("完成".into()),
        )
        .unwrap();
        let mut state = Subtitles::new(owner);
        state.accept(&mut recognition(1, ""));
        state.accept(&mut recognition(2, "The next sentence"));
        state.ready = true;
        assert!(state.preview.is_some());
        assert!(state.step(&mut |_| true));
        assert!(matches!(&state.running, Some((_, Job::Final(f))) if f.caption.id == 1));
        assert_eq!(state.finals.front().unwrap().caption.id, 2);
        assert!(state.ready);
    }

    #[test]
    fn confirmed_preview_lead_expires_on_correction_or_commit() {
        let owner = TranslationOwner::spawn_streaming(
            TranslationJobLedger::with_defaults(),
            |_, _, _, _| Ok("done".into()),
        )
        .unwrap();
        let mut state = Subtitles::new(owner);
        state.full_preview = true;
        let first = "We will install the new system before September";
        let next = format!("{first} and train the team");
        state.accept(&mut recognition(0, first));
        state.complete(
            Job::Preview(state.revision),
            Ok("九月前安装。".into()),
            false,
        );
        state.accept(&mut recognition(0, &next));
        assert_eq!(
            state.lead.as_ref().unwrap().suffix(&next),
            Some("and train the team")
        );
        state.complete(Job::Preview(state.revision), Ok("培训团队".into()), false);
        assert_eq!(
            state.preview.as_ref().unwrap().partial_translation,
            "九月前安装，培训团队"
        );
        state.accept(&mut recognition(0, &next.replace("September", "October")));
        assert!(state.lead.is_none());
        state.accept(&mut recognition(0, first));
        state.complete(
            Job::Preview(state.revision),
            Ok("九月前安装。".into()),
            false,
        );
        state.accept(&mut recognition(1, &next));
        assert!(state.lead.is_none());
    }

    #[test]
    fn large_preview_is_atomic_and_only_matches_identical_final_context() {
        let (calls, requests) = mpsc::channel();
        let owner = TranslationOwner::spawn_streaming(
            TranslationJobLedger::with_defaults(),
            move |text, ctx, provisional, _| {
                assert!(!provisional);
                calls.send((text.to_owned(), ctx.len())).unwrap();
                Ok(format!("translation {}", ctx.len()))
            },
        )
        .unwrap();
        let (tx, input) = channel(4);
        let (out, events) = mpsc::channel();
        let translator = LiveTranslator {
            owner,
            full_preview: true,
        };
        let worker = thread::spawn(move || dispatch(translator, input, |e| out.send(e).is_ok()));
        tx.send(recognition(0, "Repeat.")).unwrap();
        assert!(receive(&events).partial_translation.is_empty());
        assert_eq!(receive(&events).partial_translation, "translation 0");
        for id in 1..=2 {
            tx.send(recognition(id, "")).unwrap();
            assert!(receive(&events).captions[0].translation.is_none());
            let line = receive(&events);
            assert_eq!(line.captions[0].translation_cached, id == 1);
            assert_eq!(
                line.captions[0].translation,
                Some(format!("translation {}", id - 1))
            );
        }
        drop(tx);
        worker.join().unwrap();
        assert_eq!(
            requests.into_iter().collect::<Vec<_>>(),
            [("Repeat.".into(), 0), ("Repeat.".into(), 1)]
        );
    }

    fn recognition(id: u64, partial: &str) -> LiveEvent {
        let mut update = LiveUpdate::from(StreamingUpdate {
            stream_id: 1,
            decoded: true,
            partial: partial.into(),
            partial_revision: id + 1,
            partial_start_ms: 1200,
            partial_end_ms: 2200,
            ..Default::default()
        });
        if id > 0 {
            update.captions.push(LiveCaption {
                id,
                start_ms: 0,
                end_ms: 1000,
                source: "Repeat.".into(),
                translation: None,
                translation_error: None,
                translation_cached: false,
                no_speech_probability: None,
                avg_log_probability: None,
                speaker_id: Some(3),
            });
        }
        LiveEvent::Update(update)
    }
    fn receive(rx: &Receiver<LiveEvent>) -> LiveUpdate {
        let LiveEvent::Update(u) = rx.recv_timeout(Duration::from_secs(3)).unwrap() else {
            panic!("expected caption")
        };
        u
    }

    #[test]
    fn rollover_repairs_only_a_supported_duplicate_prefix() {
        let old = "where we expect to install the first production.";
        let retry = "where we expect to install. We will see the report where we expect to install the first production line.";
        assert_eq!(
            align_preview(old, retry),
            "where we expect to install the first production line."
        );
        let repeat = "We will do it again and we will do it again today";
        assert_eq!(align_preview("We will do it again and", repeat), repeat);
        assert_eq!(
            align_preview("I agree", "I agree I agree"),
            "I agree I agree"
        );
    }

    #[test]
    fn a_short_retry_cannot_erase_a_long_line_or_hold_a_commit() {
        let owner =
            TranslationOwner::spawn(
                TranslationJobLedger::with_defaults(),
                |_, _| Ok("译".into()),
            )
            .unwrap();
        let mut state = Subtitles::new(owner);
        let old = "we have sent the monthly report to your team";
        assert!(state.accept(&mut recognition(0, old)));
        let deadline = state.next_tick;
        assert!(!state.accept(&mut recognition(0, "we have")));
        assert_eq!(state.preview.as_ref().unwrap().partial, old);
        assert!(state.accept(&mut recognition(0, "we have sent")));
        assert_eq!(state.next_tick, deadline);
        assert!(state.accept(&mut recognition(0, old)));
        assert!(!state.accept(&mut recognition(0, "we")));
        assert!(state.accept(&mut recognition(1, "we")));
        assert_eq!(state.finals.len(), 1);
    }

    #[test]
    fn clock_coalesces_revisions_streams_before_completion_and_refines_at_commit() {
        let (calls, requests) = mpsc::channel();
        let (release, wait) = mpsc::channel();
        let owner = TranslationOwner::spawn_streaming(
            TranslationJobLedger::with_defaults(),
            move |text, _, provisional, token| {
                calls.send((text.to_owned(), provisional)).unwrap();
                if provisional {
                    token("现");
                    wait.recv_timeout(Duration::from_secs(3)).unwrap();
                    Ok("现在".into())
                } else {
                    Ok("此刻".into())
                }
            },
        )
        .unwrap();
        let (tx, input) = channel(4);
        let (out, events) = mpsc::channel();
        tx.send(recognition(0, "No")).unwrap();
        tx.send(recognition(0, "Now")).unwrap();
        let worker =
            thread::spawn(move || dispatch(streaming(owner), input, |e| out.send(e).is_ok()));
        assert_eq!(receive(&events).partial, "No");
        let pending = receive(&events);
        assert_eq!(pending.partial, "Now");
        assert_eq!(
            pending.partial_translation_status,
            TranslationStatus::Pending
        );
        assert_eq!(receive(&events).partial_translation, "现");
        release.send(()).unwrap();
        assert_eq!(receive(&events).partial_translation, "现在");
        tx.send(recognition(0, "Now")).unwrap();
        let LiveEvent::Update(mut u) = recognition(1, "However we need time") else {
            unreachable!()
        };
        u.captions[0].source = "Now".into();
        tx.send(LiveEvent::Update(u)).unwrap();
        let next = receive(&events);
        assert_eq!(next.partial, "However we need time");
        assert!(next.captions[0].translation.is_none());
        assert_eq!(
            receive(&events).captions[0].translation.as_deref(),
            Some("此刻")
        );
        drop(tx);
        worker.join().unwrap();
        assert_eq!(
            requests.into_iter().collect::<Vec<_>>(),
            [("Now".into(), true), ("Now".into(), false)]
        );
    }

    #[test]
    fn stale_preview_cannot_leak_tokens_and_new_preview_follows_all_finals() {
        let owner = TranslationOwner::spawn_streaming(
            TranslationJobLedger::with_defaults(),
            |_, _, provisional, token| {
                if provisional {
                    token("old");
                }
                Ok("done".into())
            },
        )
        .unwrap();
        let mut state = Subtitles::new(owner);
        state.accept(&mut recognition(0, "old"));
        state.next_tick = Instant::now();
        state.step(&mut |_| true);
        assert!(matches!(state.running, Some((_, Job::Preview(_)))));
        state.accept(&mut recognition(1, ""));
        state.accept(&mut recognition(2, "new"));
        state.next_tick = Instant::now();
        let done = state.owner.recv_timeout(Duration::from_secs(2)).unwrap();
        state.deliver_result(done, &mut |_| panic!("stale completion"));
        state.step(&mut |_| panic!("stale token"));
        assert!(matches!(&state.running, Some((_,Job::Final(f))) if f.caption.id == 1));
        let done = state.owner.recv_timeout(Duration::from_secs(2)).unwrap();
        state.deliver_result(done, &mut |_| true);
        state.step(&mut |_| true);
        assert!(matches!(&state.running, Some((_, Job::Final(f))) if f.caption.id == 2));
        let done = state.owner.recv_timeout(Duration::from_secs(2)).unwrap();
        state.deliver_result(done, &mut |_| true);
        state.step(&mut |_| true);
        assert!(matches!(state.running, Some((_, Job::Preview(r))) if r == state.revision));
        assert!(state.finals.is_empty());
    }

    #[test]
    fn slow_old_translation_cannot_replace_a_newer_line() {
        let (release, wait) = mpsc::channel();
        let (started, processing) = mpsc::channel();
        let owner =
            TranslationOwner::spawn(TranslationJobLedger::with_defaults(), move |text, _| {
                started.send(text.to_owned()).unwrap();
                wait.recv_timeout(Duration::from_secs(3)).unwrap();
                Ok(text.to_owned())
            })
            .unwrap();
        let (tx, input) = channel(8);
        let (out, events) = mpsc::channel();
        let worker =
            thread::spawn(move || dispatch(streaming(owner), input, |e| out.send(e).is_ok()));
        tx.send(recognition(0, "We are waiting")).unwrap();
        assert_eq!(
            processing.recv_timeout(Duration::from_secs(2)).unwrap(),
            "We are waiting"
        );
        tx.send(recognition(0, "We are waiting for")).unwrap();
        tx.send(recognition(0, "We are waiting for approval"))
            .unwrap();
        for _ in 0..3 {
            assert!(receive(&events).partial_translation.is_empty());
        }
        // An ordered control event proves dispatch has received both revisions.
        tx.send(LiveEvent::ResultsCleared).unwrap();
        assert_eq!(
            events.recv_timeout(Duration::from_secs(2)).unwrap(),
            LiveEvent::ResultsCleared
        );
        tx.send(recognition(0, "We are ready")).unwrap();
        release.send(()).unwrap();
        assert_eq!(
            processing.recv_timeout(Duration::from_secs(2)).unwrap(),
            "We are ready"
        );
        release.send(()).unwrap();
        assert_eq!(receive(&events).partial, "We are ready");
        assert_eq!(receive(&events).partial_translation, "We are ready");
        drop(tx);
        worker.join().unwrap();
    }

    #[test]
    fn shutdown_before_first_tick_shows_only_the_source() {
        let (calls, requests) = mpsc::channel();
        let owner = TranslationOwner::spawn(TranslationJobLedger::with_defaults(), move |_, _| {
            calls.send(()).unwrap();
            Ok("译文".into())
        })
        .unwrap();
        let (tx, input) = channel(8);
        tx.send(recognition(0, "Still changing")).unwrap();
        drop(tx);
        let mut emitted = Vec::new();
        dispatch(streaming(owner), input, |e| {
            emitted.push(e);
            true
        });
        assert!(
            matches!(&emitted[..], [LiveEvent::Update(u)] if u.partial=="Still changing" && u.captions.is_empty())
        );
        assert!(requests.try_recv().is_err());
    }

    #[test]
    fn meeting_translation_preserves_spelling_numbers_and_real_ellipsis() {
        let owner = TranslationOwner::spawn(TranslationJobLedger::with_defaults(), |_, _| {
            Ok("译文".into())
        })
        .unwrap();
        let mut state = Subtitles::new(owner);
        for (source, zh, expected) in [
            ("We can begin.", "可以开始.. .", "可以开始。"),
            ("Time to go?", "该走了...", "该走了？"),
            ("Waiting...", "等待...", "等待..."),
            ("Read 1.2.", "读作1.2.", "读作1.2."),
            ("N-E-Z. E-R.", "拼写为 N-E-Z. E-R.", "拼写为 N-E-Z. E-R."),
        ] {
            let LiveEvent::Update(mut u) = recognition(1, "") else {
                unreachable!()
            };
            u.captions[0].source = source.into();
            state.accept(&mut LiveEvent::Update(u));
            let item = state.finals.pop_front().unwrap();
            let Some(LiveEvent::Update(out)) =
                state.complete(Job::Final(item), Ok(zh.into()), false)
            else {
                panic!()
            };
            assert_eq!(out.captions[0].translation.as_deref(), Some(expected));
        }
    }

    #[test]
    fn accelerated_two_hour_meeting_with_opus_worker() {
        use livetrans_translation::worker::{DEFAULT_TRANSLATION_TIMEOUT, TranslationSupervisor};
        let Some(root) = std::env::var_os("LIVETRANS_TEST_PORTABLE_ROOT") else {
            return;
        };
        let root = std::path::PathBuf::from(root);
        let mut translator = TranslationSupervisor::spawn_with_stderr(
            root.join("runtime/bin/livetrans-translation-worker.exe"),
            DEFAULT_TRANSLATION_TIMEOUT,
            std::process::Stdio::null(),
        )
        .unwrap();
        translator
            .load(root.join("models/opus-mt-en-zh"), 2)
            .unwrap();
        let owner =
            TranslationOwner::spawn(TranslationJobLedger::with_defaults(), move |text, ctx| {
                assert!(ctx.len() <= TRANSLATION_CONTEXT_SENTENCES);
                translator
                    .translate_with_context("en", "zh-CN", text, ctx)
                    .map(|out| out.text)
                    .map_err(|e| e.to_string())
            })
            .unwrap();
        let (tx, rx) = channel(64);
        let (out, events) = mpsc::channel();
        let worker = thread::spawn(move || dispatch(streaming(owner), rx, |e| out.send(e).is_ok()));
        // Accelerated subtitle timeline. Bound the outstanding jobs just
        // as a live consumer would. No simulated audio or ASR in this test.
        const N: u64 = 1800;
        let mut issued = 0;
        let mut seen = 0;
        let mut translated = 0;
        let mut wrong_numbers = 0;
        let mut no_han = 0;
        let mut rows = Vec::new();
        while translated < N {
            while issued < N && issued - translated < 8 {
                issued += 1;
                let LiveEvent::Update(mut u) = recognition(issued, "") else {
                    unreachable!()
                };
                let c = &mut u.captions[0];
                let number = 1000 + issued;
                c.source = match issued % 5 {
                    0 => format!("The team reviewed {number} orders today."),
                    1 => format!("Our budget is {number} dollars."),
                    2 => format!("We need {number} units by Friday."),
                    3 => format!("Can you check invoice {number}?"),
                    _ => format!("We did not approve order {number}."),
                };
                c.start_ms = (issued - 1) as i64 * 4000;
                c.end_ms = c.start_ms + 3500;
                c.speaker_id = Some((issued % 3) as usize);
                tx.send(LiveEvent::Update(u)).unwrap();
            }
            let LiveEvent::Update(update) = events.recv_timeout(Duration::from_secs(30)).unwrap()
            else {
                panic!()
            };
            for cap in update.captions {
                assert!(cap.translation_error.is_none(), "{cap:?}");
                assert_eq!(cap.speaker_id, Some((cap.id % 3) as usize));
                assert_eq!(cap.end_ms, cap.id as i64 * 4000 - 500);
                if let Some(zh) = cap.translation {
                    translated += 1;
                    assert_eq!(cap.id, translated);
                    assert!(cap.id <= seen);
                    let digits = zh.chars().filter(char::is_ascii_digit).collect::<String>();
                    wrong_numbers += usize::from(digits != (1000 + translated).to_string());
                    no_han += usize::from(!zh.contains(|ch| matches!(ch, '一'..='鿿')));
                    rows.push((cap.id, cap.speaker_id, cap.source, zh));
                    if translated % 200 == 0 {
                        println!(
                            "delivered {translated} numbers_mismatched {wrong_numbers} no_han {no_han}"
                        );
                    }
                } else {
                    seen += 1;
                    assert_eq!(cap.id, seen);
                }
            }
        }
        drop(tx);
        let hits = worker.join().unwrap();
        println!(
            "English {seen} Chinese {translated} cache_hits {hits} number_flags {wrong_numbers} no_han {no_han}"
        );
        if let Some(path) = std::env::var_os("LIVETRANS_TEST_TRANSLATION_LOG") {
            std::fs::write(path, serde_json::to_vec_pretty(&rows).unwrap()).unwrap();
        }
        assert_eq!((seen, translated, no_han), (N, N, 0));
    }

    #[test]
    fn meeting_late_initial_speaker_patches_translation_once() {
        let owner = TranslationOwner::spawn(TranslationJobLedger::with_defaults(), |_, _| {
            Ok("译文".into())
        })
        .unwrap();
        let mut state = Subtitles::new(owner);
        let LiveEvent::Update(mut u) = recognition(7, "Draft") else {
            unreachable!()
        };
        u.captions[0].speaker_id = None;
        state.accept(&mut LiveEvent::Update(u.clone()));
        let first = state.finals.pop_front().unwrap();
        state.complete(Job::Final(first), Ok("译文".into()), false);
        u.captions[0].id = 8;
        state.accept(&mut LiveEvent::Update(u));
        assert!(state.initial_speaker(2, 9).is_none());
        let Some(LiveEvent::Update(patch)) = state.initial_speaker(1, 3) else {
            panic!()
        };
        assert!(patch.partial.is_empty());
        assert_eq!(patch.captions[0].id, 7);
        assert_eq!(patch.captions[0].translation.as_deref(), Some("译文"));
        assert_eq!(patch.captions[0].speaker_id, Some(3));
        assert_eq!(state.finals[0].caption.speaker_id, Some(3));
        assert!(state.initial_speaker(1, 3).is_none());
        assert_eq!(state.history.len(), 2);
    }

    #[test]
    fn meeting_translation_uses_original_paragraph_text_for_source_and_history() {
        let (tx, rx) = mpsc::channel();
        let owner =
            TranslationOwner::spawn(TranslationJobLedger::with_defaults(), move |text, ctx| {
                tx.send((text.to_string(), ctx.to_vec())).unwrap();
                Ok("测试".into())
            })
            .unwrap();
        let (send, events) = channel(64);
        for id in 1..=2 {
            let LiveEvent::Update(mut u) = recognition(id, "") else {
                unreachable!()
            };
            if id == 1 {
                u.captions[0].source = "Today, we sold 1,200 units.".into();
            }
            send.send(LiveEvent::Update(u)).unwrap();
        }
        drop(send);
        dispatch(streaming(owner), events, |_| true);
        let text = "Today we sold 1200 units.";
        assert_eq!(rx.recv().unwrap(), (text.to_owned(), vec![]));
        assert_eq!(
            rx.recv().unwrap(),
            ("Repeat.".into(), vec![text.to_owned()])
        );
    }

    #[test]
    fn blocked_translation_does_not_hold_english_or_need_more_pcm_for_delivery() {
        let (release, wait) = mpsc::channel();
        let owner = TranslationOwner::spawn(TranslationJobLedger::with_defaults(), move |_, _| {
            wait.recv_timeout(Duration::from_secs(3)).unwrap();
            Ok("重复".into())
        })
        .unwrap();
        let (tx, rx) = channel(64);
        let (out, events) = mpsc::channel();
        let worker = thread::spawn(move || dispatch(streaming(owner), rx, |e| out.send(e).is_ok()));
        tx.send(recognition(1, "")).unwrap();
        tx.send(recognition(2, "Next item")).unwrap();
        assert_eq!(receive(&events).captions[0].id, 1);
        let next = receive(&events);
        assert_eq!(next.captions[0].id, 2);
        assert_eq!(next.partial, "Next item");
        for id in 1..=2 {
            release.send(()).unwrap();
            let patch = receive(&events);
            assert!(!patch.decoded);
            assert_eq!(patch.captions[0].id, id);
            assert_eq!(patch.captions[0].speaker_id, Some(3));
            assert!(patch.partial.is_empty());
            assert_eq!(patch.captions[0].translation.as_deref(), Some("重复"));
        }
        drop(tx);
        worker.join().unwrap();
    }

    #[test]
    fn clear_discards_inflight_and_queued_jobs_even_when_source_repeats() {
        let (release, wait) = mpsc::channel();
        let (started, processing) = mpsc::channel();
        let mut count = 0;
        let owner =
            TranslationOwner::spawn(TranslationJobLedger::with_defaults(), move |_, history| {
                assert!(history.is_empty());
                count += 1;
                if count == 1 {
                    started.send(()).unwrap();
                    wait.recv_timeout(Duration::from_secs(3)).unwrap();
                    Ok("旧译文".into())
                } else {
                    Ok("新译文".into())
                }
            })
            .unwrap();
        let (tx, rx) = channel(64);
        let (out, events) = mpsc::channel();
        let worker = thread::spawn(move || dispatch(streaming(owner), rx, |e| out.send(e).is_ok()));
        tx.send(recognition(1, "")).unwrap();
        processing.recv_timeout(Duration::from_secs(3)).unwrap();
        tx.send(recognition(2, "")).unwrap();
        tx.send(LiveEvent::ResultsCleared).unwrap();
        tx.send(recognition(3, "")).unwrap();
        assert_eq!(receive(&events).captions[0].id, 1);
        assert_eq!(receive(&events).captions[0].id, 2);
        assert_eq!(events.recv().unwrap(), LiveEvent::ResultsCleared);
        assert_eq!(receive(&events).captions[0].id, 3);
        release.send(()).unwrap();
        drop(tx);
        worker.join().unwrap();
        let last = receive(&events);
        assert_eq!(last.captions[0].id, 3);
        assert_eq!(last.captions[0].translation.as_deref(), Some("新译文"));
        assert!(events.try_recv().is_err());
    }

    #[test]
    fn backlog_over_32_keeps_order_and_recovers_after_translation_error() {
        let owner = TranslationOwner::spawn(TranslationJobLedger::with_defaults(), |_, context| {
            if context.is_empty() {
                Err("offline".into())
            } else {
                Ok("重复".into())
            }
        })
        .unwrap();
        let (tx, rx) = channel(64);
        for id in 1..=45 {
            tx.send(recognition(id, "")).unwrap();
        }
        drop(tx);
        let mut patched = Vec::new();
        dispatch(streaming(owner), rx, |event| {
            if let LiveEvent::Update(u) = event
                && !u.decoded
            {
                patched.extend(u.captions);
            }
            true
        });
        assert_eq!(patched.len(), 45);
        assert_eq!(patched[0].translation_error.as_deref(), Some("offline"));
        for (i, cue) in patched.iter().enumerate() {
            assert_eq!(cue.id, i as u64 + 1);
            assert_eq!(cue.source, "Repeat.");
            if i != 0 {
                assert_eq!(cue.translation.as_deref(), Some("重复"));
            }
        }
    }
}
