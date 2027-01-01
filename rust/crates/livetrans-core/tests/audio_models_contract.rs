use std::time::Duration;

use livetrans_core::{
    AUDIO_FRAME_FLAG_DISCONTINUOUS, AUDIO_FRAME_FLAG_PARTIAL, AUDIO_FRAME_FLAG_SILENCE,
    AUDIO_FRAME_FLAG_START, AUDIO_OUTPUT_SAMPLE_RATE, AudioCaptureState, AudioDeliveryMode,
    AudioDevice, AudioFrame, AudioInfo, AudioPermissionState, AudioSourcePreference, AudioStatus,
    AudioStatusPatch, audio_level_to_unit, describe_audio_operating_system,
    describe_audio_operating_system_version, format_audio_db, format_audio_duration,
};

#[test]
fn capture_state_codes_labels_and_fallbacks_match_dart() {
    assert_eq!(
        AudioCaptureState::ALL.map(AudioCaptureState::code),
        [0, 1, 2, 3, 4]
    );
    assert_eq!(
        AudioCaptureState::ALL.map(AudioCaptureState::label),
        ["未初始化", "空闲", "捕获中", "已暂停", "错误"]
    );
    assert_eq!(AudioCaptureState::Running.name(), "running");
    assert_eq!(
        AudioCaptureState::from_code(None),
        AudioCaptureState::Uninitialized
    );
    assert_eq!(
        AudioCaptureState::from_code(Some(99)),
        AudioCaptureState::Uninitialized
    );
    assert_eq!(
        AudioCaptureState::from_code(Some(2)),
        AudioCaptureState::Running
    );
    assert_eq!(
        AudioCaptureState::from_code(Some(-1)),
        AudioCaptureState::Uninitialized
    );
}

#[test]
fn permission_state_codes_labels_and_fallbacks_match_dart() {
    assert_eq!(
        AudioPermissionState::ALL.map(AudioPermissionState::code),
        [0, 1, 2, 3]
    );
    assert_eq!(
        AudioPermissionState::ALL.map(AudioPermissionState::label),
        ["无需授权", "已授权", "已拒绝", "未知"]
    );
    assert_eq!(AudioPermissionState::NotRequired.name(), "notRequired");
    assert_eq!(
        AudioPermissionState::from_code(None),
        AudioPermissionState::Unknown
    );
    assert_eq!(
        AudioPermissionState::from_code(Some(77)),
        AudioPermissionState::Unknown
    );
    assert_eq!(
        AudioPermissionState::from_code(Some(0)),
        AudioPermissionState::NotRequired
    );
    assert_eq!(
        AudioPermissionState::from_code(Some(1)),
        AudioPermissionState::Granted
    );
    assert_eq!(
        AudioPermissionState::from_code(Some(2)),
        AudioPermissionState::Denied
    );
}

#[test]
fn delivery_mode_codes_labels_and_fallbacks_match_dart() {
    assert_eq!(AudioDeliveryMode::ALL.map(AudioDeliveryMode::code), [0, 1]);
    assert_eq!(
        AudioDeliveryMode::ALL.map(AudioDeliveryMode::label),
        ["环形缓冲", "帧回调"]
    );
    assert_eq!(AudioDeliveryMode::RingBuffer.name(), "ringBuffer");
    assert_eq!(
        AudioDeliveryMode::from_code(None),
        AudioDeliveryMode::RingBuffer
    );
    assert_eq!(
        AudioDeliveryMode::from_code(Some(9)),
        AudioDeliveryMode::RingBuffer
    );
    assert_eq!(
        AudioDeliveryMode::from_code(Some(1)),
        AudioDeliveryMode::Callback
    );
}

#[test]
fn audio_info_display_matches_dart() {
    let info = AudioInfo::new(1, "1.0.0", "windows-wasapi-loopback", r"C:\a\b.dll");
    assert_eq!(info.abi_version, 1);
    assert_eq!(
        info.to_string(),
        r"AudioInfo(abi=1, version=1.0.0, platform=windows-wasapi-loopback, library=C:\a\b.dll)"
    );
}

#[test]
fn audio_device_display_name_falls_back_from_trimmed_name_to_trimmed_id() {
    let device = AudioDevice::new(" dev-1 ", "  HECATE  ", true);
    assert_eq!(device.display_name(), "HECATE");
    assert_eq!(
        device.to_string(),
        "AudioDevice( dev-1 ,   HECATE  , default=true)"
    );
    assert_eq!(
        AudioDevice::new(" dev-1 ", "   ", false).display_name(),
        "dev-1"
    );
    assert_eq!(
        AudioDevice::new("  ", "", false).display_name(),
        "未命名输出设备"
    );
}

#[test]
fn audio_frame_defaults_and_flag_accessors_match_dart() {
    let frame = AudioFrame::new(vec![0.0; 4]);
    assert_eq!(frame.sample_count, 4);
    assert_eq!(frame.channels, 1);
    assert_eq!(frame.sample_rate, 16_000);
    assert_eq!(frame.sample_rate, AUDIO_OUTPUT_SAMPLE_RATE);
    assert_eq!(frame.flags, 0);
    assert_eq!(frame.timestamp, Duration::ZERO);
    assert_eq!(frame.sequence, 0);
    assert_eq!(frame.first_sample, 0);
    assert!(!frame.is_start());
    assert!(!frame.is_discontinuous());
    assert!(!frame.is_partial());
    assert!(!frame.is_silence());

    let mut frame = frame;
    frame.flags = AUDIO_FRAME_FLAG_START
        | AUDIO_FRAME_FLAG_DISCONTINUOUS
        | AUDIO_FRAME_FLAG_PARTIAL
        | AUDIO_FRAME_FLAG_SILENCE;
    assert_eq!(frame.flags, 0x0f);
    assert!(frame.is_start());
    assert!(frame.is_discontinuous());
    assert!(frame.is_partial());
    assert!(frame.is_silence());
}

#[test]
fn audio_frame_duration_uses_sample_count_and_rounds_microseconds() {
    let mut frame = AudioFrame::new(vec![0.0; 4]);
    frame.sample_count = 1600;
    assert_eq!(frame.duration(), Duration::from_millis(100));
    frame.sample_count = 1;
    assert_eq!(frame.duration(), Duration::from_micros(63));
    frame.sample_count = 0;
    assert_eq!(frame.duration(), Duration::ZERO);
    frame.sample_count = 1600;
    frame.sample_rate = 0;
    assert_eq!(frame.duration(), Duration::ZERO);
}

#[test]
fn audio_frame_rms_and_peak_use_the_actual_samples() {
    let mut frame = AudioFrame::new(vec![-0.5, 0.5, 0.5, -0.5]);
    assert!((frame.compute_rms() - 0.5).abs() < 1e-12);
    assert_eq!(frame.compute_peak(), 0.5);
    // Dart computes RMS/peak over `samples`, independently of `sampleCount`.
    frame.sample_count = 100;
    assert!((frame.compute_rms() - 0.5).abs() < 1e-12);
    assert_eq!(frame.compute_peak(), 0.5);

    let empty = AudioFrame::new(Vec::new());
    assert_eq!(empty.compute_rms(), 0.0);
    assert_eq!(empty.compute_peak(), 0.0);
}

#[test]
fn audio_frame_display_matches_dart() {
    let mut frame = AudioFrame::new(vec![0.0; 4]);
    frame.sample_count = 1600;
    frame.timestamp = Duration::from_millis(1500);
    frame.sequence = 7;
    frame.flags = 0x1a;
    assert_eq!(
        frame.to_string(),
        "AudioFrame(seq=7, samples=1600, ts=1500ms, flags=0x1a)"
    );
}

#[test]
fn audio_status_defaults_match_the_dart_uninitialized_snapshot() {
    let status = AudioStatus::default();
    assert_eq!(status, AudioStatus::UNINITIALIZED);
    assert_eq!(status, AudioStatus::uninitialized());
    assert_eq!(status.state, AudioCaptureState::Uninitialized);
    assert!(!status.initialized);
    assert_eq!(status.delivery_mode, AudioDeliveryMode::RingBuffer);
    assert_eq!(status.sample_rate, 16_000);
    assert_eq!(status.channels, 1);
    assert_eq!(status.sample_format, 1);
    assert_eq!(status.input_sample_rate, 0);
    assert_eq!(status.input_channels, 0);
    assert_eq!(status.last_error, "");
    assert!(!status.is_active());
    assert!(!status.is_reconnecting_error());
}

#[test]
fn audio_status_activity_and_reconnect_predicates_match_dart() {
    let running = AudioStatus {
        state: AudioCaptureState::Running,
        is_running: true,
        ..AudioStatus::default()
    };
    let paused = AudioStatus {
        state: AudioCaptureState::Paused,
        is_paused: true,
        ..AudioStatus::default()
    };
    let rebuilding = AudioStatus {
        state: AudioCaptureState::Error,
        is_reconnecting: true,
        has_error: true,
        last_error: "endpoint lost".to_owned(),
        ..AudioStatus::default()
    };
    assert!(running.is_active());
    assert!(!running.is_reconnecting_error());
    assert!(paused.is_active());
    assert!(rebuilding.is_reconnecting_error());
    assert!(!rebuilding.is_active());
    assert!(!AudioStatus::default().is_active());
}

#[test]
fn audio_status_copy_with_overrides_only_some_fields() {
    let status = AudioStatus {
        initialized: true,
        duration_ms: 1200,
        last_error: "old".to_owned(),
        ..AudioStatus::default()
    };
    let copied = status.copy_with(&AudioStatusPatch {
        state: Some(AudioCaptureState::Running),
        is_running: Some(true),
        duration_ms: Some(1500),
        last_error: Some("new".to_owned()),
        ..AudioStatusPatch::default()
    });
    assert_eq!(copied.state, AudioCaptureState::Running);
    assert!(copied.is_running);
    assert_eq!(copied.duration_ms, 1500);
    assert_eq!(copied.last_error, "new");
    assert!(copied.initialized);
    assert_eq!(copied.sample_rate, 16_000);

    let unchanged = status.copy_with(&AudioStatusPatch::default());
    assert_eq!(unchanged, status);
}

#[test]
fn audio_status_display_matches_dart() {
    let status = AudioStatus {
        state: AudioCaptureState::Running,
        is_running: true,
        duration_ms: 250,
        level_rms: 0.5,
        level_peak: 0.75,
        dropped_samples: 3,
        last_error: "oops".to_owned(),
        ..AudioStatus::default()
    };
    assert_eq!(
        status.to_string(),
        "AudioStatus(state=running, running=true, paused=false, reconnecting=false, duration=250ms, rms=0.5, peak=0.75, dropped=3, error=oops)"
    );
    assert_eq!(
        AudioStatus::default().to_string(),
        "AudioStatus(state=uninitialized, running=false, paused=false, reconnecting=false, duration=0ms, rms=0.0, peak=0.0, dropped=0, error=)"
    );
}

#[test]
fn audio_duration_format_is_hh_mm_ss_and_clamps_nonpositive_values() {
    assert_eq!(format_audio_duration(-1), "00:00:00");
    assert_eq!(format_audio_duration(0), "00:00:00");
    assert_eq!(format_audio_duration(999), "00:00:00");
    assert_eq!(format_audio_duration(1000), "00:00:01");
    assert_eq!(format_audio_duration(59_999), "00:00:59");
    assert_eq!(format_audio_duration(60_000), "00:01:00");
    assert_eq!(format_audio_duration(3_600_000), "01:00:00");
    assert_eq!(format_audio_duration(90_061_000), "25:01:01");
    assert_eq!(format_audio_duration(360_000_000), "100:00:00");
}

#[test]
fn audio_db_label_is_silent_for_nonfinite_negative_and_tiny_levels() {
    assert_eq!(format_audio_db(0.0), "静音");
    assert_eq!(format_audio_db(-0.5), "静音");
    assert_eq!(format_audio_db(f64::NAN), "静音");
    assert_eq!(format_audio_db(f64::INFINITY), "静音");
    assert_eq!(format_audio_db(0.0000001), "静音");
    assert_eq!(format_audio_db(0.00001), "静音");

    assert_eq!(format_audio_db(1.0), "0.0 dB");
    assert_eq!(format_audio_db(10.0), "20.0 dB");
    assert_eq!(format_audio_db(0.5), "-6.0 dB");
    assert_eq!(
        format_audio_db(0.001),
        format!("{:.1} dB", 20.0 * 0.001f64.log10())
    );
}

#[test]
fn audio_level_bar_is_clamped_between_minus_sixty_and_zero_dbfs() {
    assert_eq!(audio_level_to_unit(0.0), 0.0);
    assert_eq!(audio_level_to_unit(-1.0), 0.0);
    assert_eq!(audio_level_to_unit(f64::NAN), 0.0);
    assert_eq!(audio_level_to_unit(f64::INFINITY), 0.0);
    assert_eq!(audio_level_to_unit(0.0000001), 0.0);
    assert_eq!(audio_level_to_unit(0.001), 0.0);
    assert_eq!(audio_level_to_unit(1.0), 1.0);
    assert_eq!(audio_level_to_unit(2.0), 1.0);
    assert_eq!(audio_level_to_unit(10.0), 1.0);
    assert!((audio_level_to_unit(0.1) - 2.0 / 3.0).abs() < 1e-12);
    let db = 20.0 * 0.5f64.log10();
    assert_eq!(audio_level_to_unit(0.5), (db + 60.0) / 60.0);
}

#[test]
fn operating_system_names_are_friendly_and_unknown_values_are_trimmed() {
    assert_eq!(describe_audio_operating_system("windows"), "Windows");
    assert_eq!(describe_audio_operating_system("macos"), "macOS");
    assert_eq!(describe_audio_operating_system("linux"), "Linux");
    assert_eq!(describe_audio_operating_system("  haiku  "), "haiku");
    assert_eq!(describe_audio_operating_system("   "), "未知系统");
    assert_eq!(describe_audio_operating_system(""), "未知系统");
}

#[test]
fn windows_build_numbers_select_window_10_or_11_labels() {
    assert_eq!(
        describe_audio_operating_system_version(
            "windows",
            "Windows 10 Home China 10.0 (Build 26300)"
        ),
        "Windows 11"
    );
    assert_eq!(
        describe_audio_operating_system_version("windows", "10.0.19045"),
        "Windows 10"
    );
    assert_eq!(
        describe_audio_operating_system_version("windows", "10.0.22621.1"),
        "Windows 11"
    );
    assert_eq!(
        describe_audio_operating_system_version("windows", "Build 22000"),
        "Windows 11"
    );
    assert_eq!(
        describe_audio_operating_system_version("windows", "Build 21999"),
        "Windows 10"
    );
    assert_eq!(
        describe_audio_operating_system_version("windows", "Windows 7"),
        "Windows"
    );
    assert_eq!(
        describe_audio_operating_system_version("linux", "anything"),
        "Linux"
    );
    assert_eq!(
        describe_audio_operating_system_version("  other ", "1.0"),
        "other"
    );
}

#[test]
fn audio_input_source_labels_and_key_fallback_match_dart() {
    assert_eq!(AudioSourcePreference::System.label(), "系统音频");
    assert_eq!(AudioSourcePreference::Microphone.label(), "系统麦克风");
    assert_eq!(
        AudioSourcePreference::from_key(Some("microphone")),
        AudioSourcePreference::Microphone
    );
    assert_eq!(
        AudioSourcePreference::from_key(Some("Microphone")),
        AudioSourcePreference::System
    );
    assert_eq!(
        AudioSourcePreference::from_key(Some("system")),
        AudioSourcePreference::System
    );
    assert_eq!(
        AudioSourcePreference::from_key(None),
        AudioSourcePreference::System
    );
}
