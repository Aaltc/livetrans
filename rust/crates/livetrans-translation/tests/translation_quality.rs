use std::path::PathBuf;
use std::time::{Duration, Instant};

use livetrans_translation::quality::{
    QualityError, QualityFlag, TranslationEvidence, issues, normalize, select,
};

fn assets() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("..")
        .join("assets")
}

fn evidence() -> TranslationEvidence {
    TranslationEvidence::load_assets(&assets()).expect("pinned translation evidence")
}

#[test]
fn builtin_evidence_matches_the_shipped_asset_files() {
    let embedded = TranslationEvidence::builtin().expect("embedded evidence");
    let files = evidence();
    assert_eq!(embedded.term_count(), files.term_count());
    assert_eq!(embedded.memory_count(), files.memory_count());
    let deadline = Instant::now() + Duration::from_secs(1);
    for (text, context, expected) in [
        ("No. 5", &[][..], Some("5号")),
        ("Room No. 302", &[][..], Some("302号房间")),
        ("Come on!", &["You can win this race!"][..], Some("加油")),
        ("Come on!", &["That is ridiculous."][..], Some("拜托")),
    ] {
        assert_eq!(
            embedded.lookup(text, context, deadline).0.as_deref(),
            expected,
            "{text}"
        );
        assert_eq!(
            files.lookup(text, context, deadline).0,
            embedded.lookup(text, context, deadline).0
        );
    }
}

fn lookup(text: &str, context: &[&str]) -> (Option<String>, Vec<(String, String)>) {
    let evidence = evidence();
    let (direct, refs) = evidence.lookup(text, context, Instant::now() + Duration::from_secs(1));
    (
        direct,
        refs.into_iter()
            .map(|reference| (reference.source, reference.target))
            .collect(),
    )
}

#[test]
fn number_and_negative_only_use_whole_utterance_evidence() {
    let evidence = evidence();
    let deadline = Instant::now() + Duration::from_secs(1);
    for (text, expected) in [
        ("No.", "不"),
        ("No. 5", "5号"),
        ("Room No. 302", "302号房间"),
        ("No, thanks!", "不用了，谢谢"),
    ] {
        assert_eq!(
            evidence.lookup(text, &[] as &[&str], deadline).0.as_deref(),
            Some(expected),
            "{text}"
        );
    }
    for text in [
        "There is no reason to call Room No. 302",
        "No, this is not a room number.",
    ] {
        assert_eq!(
            evidence.lookup(text, &[] as &[&str], deadline).0,
            None,
            "{text}"
        );
    }
}

#[test]
fn recent_three_context_rows_choose_the_situation_not_global_replacements() {
    assert_eq!(
        lookup("Come on!", &["You can win this race!"]).0.as_deref(),
        Some("加油")
    );
    assert_eq!(
        lookup("Come on!", &["That is ridiculous."]).0.as_deref(),
        Some("拜托")
    );
    assert_eq!(
        lookup("I'm down.", &["There's a sniper."]).0.as_deref(),
        Some("我倒地了")
    );
    assert_eq!(
        lookup("I'm down.", &["I'm sad."]).0.as_deref(),
        Some("我心情不好")
    );
    assert_eq!(
        lookup("The bank", &["Near the river."]).0.as_deref(),
        Some("岸边")
    );
    assert_eq!(lookup("The bank", &[]).0, None);
    // Only the last three context rows are considered.
    assert_eq!(
        lookup("Come on!", &["Win the race!", "x", "y", "z"])
            .0
            .as_deref(),
        Some("拜托")
    );
}

#[test]
fn contextual_patterns_ignore_context_case_like_the_original_quality_evidence() {
    for (text, context, expected) in [
        ("Come on!", "YOUR TEAM CAN WIN THIS RACE!", "加油"),
        ("I see.", "CAN YOU SEE IT?", "我看到了"),
        ("I'm down.", "THERE IS A SNIPER!", "我倒地了"),
        ("I don't buy it.", "THE PRICE IS TOO HIGH.", "我不买"),
        ("You got it.", "COULD YOU HELP ME?", "没问题"),
        ("That's it.", "THAT WAS THE LAST QUESTION.", "到此为止"),
        ("Never mind.", "I'M SORRY.", "没关系"),
        ("Hold on.", "DON'T FALL OFF THE CLIFF!", "抓紧"),
        ("The bank", "NEAR THE RIVER.", "岸边"),
        ("The mouse", "CLICK THE BUTTON.", "鼠标"),
    ] {
        assert_eq!(
            lookup(text, &[context]).0.as_deref(),
            Some(expected),
            "{text} / {context}"
        );
    }
    assert_eq!(
        lookup("Come on!", &["YOU CAN LOSE THIS ONE."]).0.as_deref(),
        Some("拜托")
    );
}

#[test]
fn number_lookahead_accepts_unicode_decimal_digits_like_python_re() {
    for text in ["No. 5 people came.", "No. ５ people came."] {
        let flags = issues(text, "五个人来了。", &[]);
        assert!(
            !flags.contains(&QualityFlag::Negation),
            "the original re lookahead sees the decimal digit after `No.` in {text}; flags={flags:?}"
        );
    }
}

#[test]
fn triple_repeat_does_not_cross_newlines_like_python_dot() {
    for zh in [
        "abcd\nabcd\nabcd\n",
        "aaaa\naaaa\naaaa\n",
        "a\nb\nc\na\nb\nc\na\nb\nc\n",
    ] {
        assert!(
            !issues("Repeat", zh, &[]).contains(&QualityFlag::Repeat),
            "Python's `.` does not match a newline: {zh:?}"
        );
    }
    for zh in [
        "abcd abcd abcd ",
        "abcd\rabcd\rabcd\r",
        "abcd\u{2028}abcd\u{2028}abcd\u{2028}",
    ] {
        assert!(
            issues("Repeat", zh, &[]).contains(&QualityFlag::Repeat),
            "the original repetition detector still flags {zh:?}"
        );
    }
}

#[test]
fn number_lookahead_does_not_treat_non_decimal_numerics_as_digits() {
    for ch in ["Ⅴ", "Ⅳ", "²", "①"] {
        let text = format!("No. {ch} people came.");
        let flags = issues(&text, "五个人来了。", &[]);
        assert!(
            flags.contains(&QualityFlag::Negation),
            "`\\d` is Unicode decimal (Nd), not every numeric character: {text}; flags={flags:?}"
        );
    }
    for ch in ["5", "５", "٢", "۵", "५"] {
        let text = format!("No. {ch} people came.");
        let flags = issues(&text, "五个人来了。", &[]);
        assert!(
            !flags.contains(&QualityFlag::Negation),
            "Unicode decimal digits still satisfy the original lookahead: {text}; flags={flags:?}"
        );
    }
}

#[test]
fn untranslated_latin_uses_python_ascii_character_class() {
    for zh in ["Kelvin is here", "something is here", "hello world again"] {
        assert!(issues("Hello", zh, &[]).contains(&QualityFlag::Untranslated));
    }
    for zh in ["Kelvin is here", "ſomething is here"] {
        assert!(
            !issues("Hello", zh, &[]).contains(&QualityFlag::Untranslated),
            "Python's explicit [a-zA-Z] does not include Unicode folds: {zh}"
        );
    }
}

#[test]
fn whole_phrase_memory_and_bounded_terms_are_evidence_only() {
    assert_eq!(lookup("Good morning!", &[]).0.as_deref(), Some("早上好"));
    assert_eq!(
        lookup("Thank you very much.", &[]).0.as_deref(),
        Some("非常感谢")
    );
    let (direct, references) = lookup("The graphics card uses artificial intelligence.", &[]);
    assert_eq!(direct, None);
    assert!(references.contains(&("graphics card".into(), "显示卡".into())));
    assert!(references.len() <= 3);
    assert!(lookup("The bank", &["Near the river."]).1.is_empty());
    // The direct lookup is exact evidence; no substring rewrite is performed.
    assert_eq!(lookup("You should say thank you now.", &[]).0, None);
}

#[test]
fn expired_or_oversized_lookup_has_no_effect() {
    let evidence = evidence();
    let expired = Instant::now() - Duration::from_secs(1);
    assert_eq!(
        evidence.lookup("Good morning", &[] as &[&str], expired),
        (None, Vec::new())
    );
    let oversized = "x ".repeat(20_000);
    assert_eq!(
        evidence.lookup(
            &oversized,
            &[] as &[&str],
            Instant::now() + Duration::from_secs(1)
        ),
        (None, Vec::new())
    );
    assert_eq!(evidence.term_count(), 26);
    assert_eq!(evidence.memory_count(), 115);
}

#[test]
fn normalization_handles_case_unicode_apostrophes_and_spacing() {
    assert_eq!(normalize("  I’m   DOWN... "), "i'm down");
    assert_eq!(normalize("No, Thanks!！"), "no, thanks");
    assert_eq!(normalize("A\u{a0}B"), "a b");
    assert_eq!(normalize("Straße"), "strasse");
    assert_eq!(normalize("ΟΔΟΣ"), "οδοσ");
}

#[test]
fn normalization_uses_full_unicode_casefold_not_only_lowercase() {
    // These two were found by comparing `normalize` with the original Python
    // `str.casefold()` over generated inputs.
    assert_eq!(normalize("և"), "եւ");
    assert_eq!(normalize("ǰ"), "j\u{30c}");
    assert_eq!(normalize("µſ"), "μs");
    assert_eq!(normalize("\u{ab70}"), "\u{13a0}");
    assert_eq!(normalize("ᾈ"), "\u{1f00}\u{3b9}");
    assert_eq!(normalize("ΟΣ"), "οσ");
    assert_eq!(normalize("İ"), "i\u{307}");
    assert_eq!(normalize("ẞ"), "ss");
}

#[test]
fn ranking_detects_meaning_changing_issues_without_unsafe_global_rules() {
    assert!(issues("I don't agree.", "我同意。", &[]).contains(&QualityFlag::Negation));
    assert!(issues("I don't agree.", "我不同意。", &[]).is_empty());
    assert!(issues("Use 3.5 kg", "使用35公斤", &[]).contains(&QualityFlag::Numbers));
    assert!(issues("Use 3.5 kg", "3.5公斤", &[]).is_empty());
    assert!(issues("Use 3.5 kg", "3.5斤", &[]).contains(&QualityFlag::Unit));
    assert!(issues("No", "号", &[]).contains(&QualityFlag::NumberLabel));
    assert!(issues("No", "号", &[]).contains(&QualityFlag::Negation));
    assert!(issues("Never mind", "算了", &[]).is_empty());
    assert!(issues("No doubt", "毫无疑问", &[]).is_empty());
    assert!(issues("No worries", "没关系", &[]).is_empty());
    assert!(issues("OpenAI and Windows work.", "它运行正常。", &[]).contains(&QualityFlag::Name));
    assert!(issues("Hello", ">>cmn_Hans<<", &[]).contains(&QualityFlag::Prompt));
    assert!(issues("Hello", "这是字幕组提供的", &[]).contains(&QualityFlag::Unrelated));
    assert!(issues("Thank you", "感谢观看", &[]).contains(&QualityFlag::Unrelated));
    assert!(issues("He went home.", "她回家了。", &[]).contains(&QualityFlag::Pronoun));
    assert!(issues("This is unusual.", "这很不寻常。", &[]).is_empty());
    assert!(!issues("Never mind", "算了", &[]).contains(&QualityFlag::Negation));
}

#[test]
fn selection_only_accepts_a_strictly_cleaner_candidate() {
    assert_eq!(
        select("I don't agree.", ["我同意。", "我不同意。"], &[])
            .unwrap()
            .text,
        "我不同意。"
    );
    assert_eq!(
        select("Use 3.5 kg", ["未知", "3.5公斤"], &[]).unwrap().text,
        "3.5公斤"
    );
    // Never mind / 从未 is not marked as a negation error in the first place:
    // uncertain cases keep the model's first choice, exactly like the original.
    assert_eq!(
        select("Never mind", ["从未", "算了"], &[]).unwrap().text,
        "从未"
    );
    assert!(matches!(
        select("Hello", ["", ""], &[]),
        Err(QualityError::EmptyTranslation)
    ));
    // Python truthiness keeps a whitespace-only model candidate.
    assert_eq!(select("Hello", ["", "  "], &[]).unwrap().text, "  ");
    assert!(matches!(
        select("Hello", [">>cmn_Hans<<"], &[]),
        Err(QualityError::PromptEcho)
    ));
    let result = select("I don't agree.", ["我同意。", "我不同意。"], &[]).unwrap();
    assert!(result.flags.is_empty());
}

#[test]
fn term_references_can_penalize_a_candidate_missing_required_terminology() {
    let evidence = evidence();
    let (_, references) = evidence.lookup(
        "The graphics card uses artificial intelligence.",
        &[] as &[&str],
        Instant::now() + Duration::from_secs(1),
    );
    assert!(references.len() >= 2);
    let first = issues(
        "The graphics card uses artificial intelligence.",
        "它使用它。",
        &references,
    );
    assert!(first.contains(&QualityFlag::Terminology));
    let second = issues(
        "The graphics card uses artificial intelligence.",
        "显示卡使用人工智能。",
        &references,
    );
    assert!(!second.contains(&QualityFlag::Terminology));
}
