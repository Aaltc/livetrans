use livetrans_core::{
    TranslationAdmission, TranslationJob, TranslationJobLedger, bounded_translation_history,
    normalize_translation_text, translation_context_tail, translation_request_key,
};

fn lines(values: &[&str]) -> Vec<String> {
    values.iter().map(|value| (*value).to_owned()).collect()
}

fn queued_key(ledger: &mut TranslationJobLedger, text: &str) -> String {
    match ledger.admit(text, false, &[]) {
        TranslationAdmission::Queued(job) => job.key,
        other => panic!("expected a queued job, got {other:?}"),
    }
}

#[test]
fn text_normalization_collapses_whitespace_and_trims() {
    assert_eq!(
        normalize_translation_text(" \t Good\n  morning,\u{00a0}everyone. \r\n"),
        "Good morning, everyone."
    );
    assert_eq!(normalize_translation_text(" \n\t "), "");
}

#[test]
fn history_keeps_the_last_three_lines_in_order() {
    let context = lines(&["one", "two", "three", "four"]);
    assert_eq!(
        bounded_translation_history(&context),
        vec!["two", "three", "four"]
    );
    assert_eq!(bounded_translation_history(&context[..2]), context[..2]);
    assert!(bounded_translation_history::<String>(&[]).is_empty());
}

#[test]
fn context_lines_keep_the_last_512_utf16_units() {
    let long = "a".repeat(600);
    let tail = translation_context_tail(&long);
    assert_eq!(tail.chars().count(), 512);

    // 300 emoji = 600 UTF-16 units; the last 512 units are 256 whole emoji.
    let emoji = "😀".repeat(300);
    assert_eq!(translation_context_tail(&emoji).chars().count(), 256);

    assert_eq!(translation_context_tail("short"), "short");
    let exact = format!("{}b", "a".repeat(511));
    assert_eq!(translation_context_tail(&exact), exact);
    let over = format!("{}b", "a".repeat(512));
    assert_eq!(translation_context_tail(&over).chars().count(), 512);
    let with_ascii = format!("ab{}", "😀".repeat(256));
    let with_ascii_tail = translation_context_tail(&with_ascii);
    assert!(with_ascii_tail.ends_with('😀'));
    assert!(!with_ascii_tail.contains('\u{fffd}'));
}

#[test]
fn request_keys_match_dart_json_encode_with_provisional_and_history() {
    let history = lines(&["two", "three"]);
    assert_eq!(
        translation_request_key("good morning", false, &history),
        r#"["good morning",false,"two","three"]"#
    );
    assert_eq!(
        translation_request_key("good morning", true, &history),
        r#"["good morning",true,"two","three"]"#
    );
    assert_eq!(translation_request_key("hi", false, &[]), r#"["hi",false]"#);
    assert_ne!(
        translation_request_key("hello", false, &history),
        translation_request_key("hello", false, &lines(&["two", "four"]))
    );
    assert_eq!(
        translation_request_key("a\"b\n", false, &[]),
        r#"["a\"b\n",false]"#
    );
}

#[test]
fn admission_matches_the_dart_cache_dedupe_and_queue_rules() {
    let mut ledger = TranslationJobLedger::new(2, 4);
    assert_eq!(
        ledger.admit(" \n", false, &[]),
        TranslationAdmission::EmptyText
    );

    let context = lines(&["ctx"]);
    let first = match ledger.admit(" Hello  world ", false, &context) {
        TranslationAdmission::Queued(job) => job,
        other => panic!("expected a queued job, got {other:?}"),
    };
    assert_eq!(first.text, "Hello world");
    assert_eq!(first.history, context);
    assert_eq!(
        first.key,
        translation_request_key("Hello world", false, &context)
    );

    // Identical normalized text, flag and history coalesce; whitespace differs only.
    assert_eq!(
        ledger.admit("Hello world", false, &context),
        TranslationAdmission::Pending {
            key: first.key.clone()
        }
    );
    // The provisional flag and the history are both part of the key.
    let provisional = match ledger.admit("Hello world", true, &context) {
        TranslationAdmission::Queued(job) => job,
        other => panic!("expected a second queued job, got {other:?}"),
    };
    assert_ne!(provisional.key, first.key);

    // Two waiting jobs fill maxPending; a fresh key is rejected...
    assert_eq!(
        ledger.admit("Hello world", false, &lines(&["other"])),
        TranslationAdmission::QueueFull
    );
    // ...but cached/in-flight lookups still run before the capacity check.
    assert_eq!(
        ledger.admit("Hello world", false, &context),
        TranslationAdmission::Pending {
            key: first.key.clone()
        }
    );

    assert_eq!(ledger.begin_next(), Some(first.clone()));
    assert_eq!(ledger.begin_next(), Some(provisional.clone()));
    assert_eq!(ledger.begin_next(), None);
    assert_eq!(ledger.request_count(), 2);
    assert_eq!(ledger.queue_len(), 0);
    assert_eq!(ledger.in_flight_len(), 2);

    ledger.complete(&first.key, "你好世界");
    ledger.complete(&provisional.key, "临时译文");
    assert_eq!(ledger.in_flight_len(), 0);
    assert_eq!(ledger.cache_len(), 2);
    assert_eq!(
        ledger.admit("Hello world", false, &context),
        TranslationAdmission::Cached("你好世界".to_owned())
    );
    assert_eq!(ledger.cache_hits(), 1);
    assert_eq!(
        ledger.admit("Hello world", true, &context),
        TranslationAdmission::Cached("临时译文".to_owned())
    );
    assert_eq!(ledger.cache_hits(), 2);
}

#[test]
fn cache_is_lru_bounded_and_success_only() {
    let mut ledger = TranslationJobLedger::new(4, 2);
    let a = queued_key(&mut ledger, "A");
    let b = queued_key(&mut ledger, "B");
    let first = ledger.begin_next().expect("first queued job");
    let second = ledger.begin_next().expect("second queued job");
    assert_eq!(first.key, a);
    assert_eq!(second.key, b);
    ledger.complete(&a, "甲");
    ledger.complete(&b, "乙");
    assert_eq!(ledger.cache_len(), 2);

    // Touch A so B becomes the least recently used entry.
    assert_eq!(
        ledger.admit("A", false, &[]),
        TranslationAdmission::Cached("甲".to_owned())
    );
    let c = queued_key(&mut ledger, "C");
    assert!(ledger.begin_next().is_some());
    ledger.complete(&c, "丙");
    assert_eq!(ledger.cache_len(), 2);

    // B was evicted; A survived.
    assert_eq!(
        ledger.admit("B", false, &[]),
        TranslationAdmission::Queued(TranslationJob {
            key: b.clone(),
            text: "B".to_owned(),
            provisional: false,
            history: Vec::new(),
        })
    );
    assert_eq!(
        ledger.admit("A", false, &[]),
        TranslationAdmission::Cached("甲".to_owned())
    );
}

#[test]
fn failure_leaves_in_flight_without_caching_and_keeps_waiting_jobs() {
    let mut ledger = TranslationJobLedger::new(1, 4);
    let a = queued_key(&mut ledger, "A");
    let first = ledger.begin_next().expect("first queued job");
    assert_eq!(first.key, a);

    // The waiting queue is now empty, so B can be queued.
    let b = queued_key(&mut ledger, "B");
    assert_eq!(
        ledger.admit("A", false, &[]),
        TranslationAdmission::Pending { key: a.clone() }
    );

    ledger.fail(&a);
    assert_eq!(ledger.in_flight_len(), 1);
    assert_eq!(ledger.cache_len(), 0);
    // The failed key is no longer in flight and the still-full waiting queue
    // (B is waiting) rejects a fresh A until a begin_next frees a slot.
    assert_eq!(
        ledger.admit("A", false, &[]),
        TranslationAdmission::QueueFull
    );

    let second = ledger.begin_next().expect("waiting job survives failure");
    assert_eq!(second.key, b);
    let requeued = queued_key(&mut ledger, "A");
    assert_eq!(requeued, a);
    // Drain the waiting queue in order, as Dart's `_drain` loop does; only
    // then does the requeued A count as a new worker request.
    let requeued_started = ledger.begin_next().expect("requeued job starts");
    assert_eq!(requeued_started.key, a);
    ledger.complete(&second.key, "乙");
    ledger.complete(&requeued, "甲");
    assert_eq!(ledger.in_flight_len(), 0);
    assert_eq!(ledger.request_count(), 3);
    assert_eq!(ledger.cache_len(), 2);
}
