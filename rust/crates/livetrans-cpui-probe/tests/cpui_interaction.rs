//! Headless proof that the probe is a real CPUI application: the same `ProbeApp::ui` code is
//! driven through CPUI's accessibility tree, pointer, keyboard focus model and CPU renderer.

use cpui_test::{Harness, Role, Setup};
use livetrans_cpui_probe::{
    APP_TITLE, AudioSource, CaptionAlign, CaptionColor, CaptionLine, CaptionMode,
    DesktopPreferences, MAIN_HEIGHT, MAIN_WIDTH, Page, PlaybackState, ProbeApp, RecognitionModel,
    WhisperModelId, dark_theme, embedded_fonts, light_theme, overlay_size, render_evidence,
};

fn harness(app: ProbeApp, scale: f32, theme: cpui::Theme) -> Harness<ProbeApp> {
    Harness::with(
        Setup::new()
            .size(MAIN_WIDTH, MAIN_HEIGHT)
            .scale(scale)
            .theme(theme)
            .fonts(embedded_fonts()),
        app,
    )
}

#[test]
fn harmony_chinese_labels_render_and_navigation_is_live() {
    let app = ProbeApp::new();
    let mut h = harness(app, 1.0, dark_theme(14.0));

    assert!(h.find(Role::Label, APP_TITLE).is_some());
    assert!(h.find(Role::Button, "系统音频").is_none());
    assert!(h.find(Role::Button, "系统麦克风").is_none());
    assert!(
        h.find(Role::Label, "Welcome to the quarterly planning meeting.")
            .is_some()
    );
    assert!(h.find(Role::Label, "欢迎参加季度规划会议。").is_some());

    h.click(Role::Button, "历史");
    assert_eq!(h.app.page, Page::History);
    assert!(h.find(Role::Switch, "保存历史记录").is_none());
    h.frame();
    assert!(
        h.find(Role::Heading, "历史记录").is_some(),
        "history heading is exposed to accessibility"
    );
    assert!(h.find(Role::Button, "复制「季度规划会议」").is_some());

    h.click(Role::Button, "设置");
    assert_eq!(h.app.page, Page::Settings);
    assert!(h.find(Role::ComboBox, "音频来源").is_some());
    assert!(h.find(Role::Button, "系统麦克风").is_none());
    assert!(h.find(Role::Switch, "保存历史记录").is_some());
    assert!(h.find(Role::Switch, "悬浮字幕").is_some());
    assert!(h.find(Role::Button, "清空历史记录").is_some());
    h.frame();
    assert!(
        h.find(Role::Label, "语音识别模型").is_some(),
        "the general settings content is exposed to accessibility"
    );
    assert!(
        h.find(Role::Heading, "通用设置").is_none(),
        "the original general settings page has no synthetic page heading"
    );
    assert!(h.find(Role::ComboBox, "识别模型").is_none());
    assert!(h.find(Role::RadioButton, "Base").is_some());
    assert!(h.find(Role::RadioButton, "Large").is_some());
    assert!(h.find(Role::Button, "字幕样式").is_some());
    assert!(h.find(Role::ComboBox, "关闭主窗口").is_some());
    // EchoSub-only controls are intentionally absent from the latest LiveTrans UI.
    assert!(h.find(Role::Button, "切换为深色").is_none());
    assert!(h.find(Role::Button, "锁定悬浮字幕（鼠标穿透）").is_none());
    assert!(h.find(Role::Button, "打开悬浮字幕预览").is_none());
}

#[test]
fn live_empty_surface_uses_current_playback_and_audio_source() {
    let mut app = ProbeApp::new();
    app.captions.clear();
    app.prefs.audio_source = AudioSource::Microphone;
    let mut h = harness(app, 1.0, light_theme(14.0));

    assert!(h.find(Role::Label, "等待开始").is_some());
    assert!(h.find(Role::Label, "开始识别系统麦克风的声音").is_some());

    h.app.playback = PlaybackState::Listening;
    h.settle();
    assert!(h.find(Role::Label, "正在聆听系统麦克风").is_some());

    h.app.prefs.audio_source = AudioSource::System;
    h.settle();
    assert!(h.find(Role::Label, "正在聆听系统声音").is_some());
    assert!(h.find(Role::Label, "开始识别电脑播放的声音").is_some());

    h.app.playback = PlaybackState::Paused;
    h.settle();
    assert!(h.find(Role::Label, "识别已暂停").is_some());

    h.app.playback = PlaybackState::Ready;
    h.app.prefs.audio_source = AudioSource::Microphone;
    h.settle();
    assert!(h.find(Role::Label, "等待开始").is_some());
    assert!(h.find(Role::Label, "开始识别系统麦克风的声音").is_some());

    h.app.service_busy = true;
    h.settle();
    assert!(h.find(Role::Label, "正在准备识别").is_some());
    assert!(h.find(Role::Label, "开始识别系统麦克风的声音").is_some());

    h.app.service_busy = false;
    h.app.service_error = Some("识别服务暂不可用（交互测试）".to_owned());
    h.settle();
    assert!(h.find(Role::Label, "识别暂不可用").is_some());
    assert!(h.find(Role::Label, "开始识别系统麦克风的声音").is_some());

    // Paused/listening still win over an engine error, as in home_screen.dart.
    h.app.playback = PlaybackState::Paused;
    h.settle();
    assert!(h.find(Role::Label, "识别已暂停").is_some());
    assert!(h.find(Role::Label, "识别暂不可用").is_none());

    h.app.playback = PlaybackState::Listening;
    h.settle();
    assert!(h.find(Role::Label, "正在聆听系统麦克风").is_some());
    assert!(h.find(Role::Label, "识别暂不可用").is_none());
}

#[test]
fn latest_livetrans_preferences_change_through_real_controls() {
    let mut app = ProbeApp::new();
    app.page = Page::Settings;
    let mut h = harness(app, 1.0, dark_theme(14.0));

    h.click(Role::RadioButton, "Base");
    assert_eq!(h.app.model, RecognitionModel::Base);
    assert_eq!(h.app.selected_model(), WhisperModelId::Base);

    h.click(Role::ComboBox, "音频来源");
    h.click(Role::ListBoxOption, "系统麦克风");
    assert_eq!(h.app.prefs.audio_source, AudioSource::Microphone);
    assert_eq!(h.app.last_action, "音频源：系统麦克风");

    h.click(Role::Button, "设置");
    h.click(Role::ComboBox, "应用主题");
    h.click(Role::ListBoxOption, "浅色");
    assert_eq!(h.app.prefs.theme, 1);
    assert_eq!(h.app.appearance(), cpui::Appearance::Light);
    h.frame();
    h.click(Role::ComboBox, "应用主题");
    h.click(Role::ListBoxOption, "深色");
    assert_eq!(h.app.prefs.theme, 2);
    assert_eq!(h.app.appearance(), cpui::Appearance::Dark);

    h.click(Role::ComboBox, "关闭主窗口");
    h.click(Role::ListBoxOption, "退出软件");
    assert!(!h.app.prefs.tray);
    assert_eq!(h.app.last_action, "关闭主窗口：退出软件");
}

#[test]
fn settings_choices_use_the_original_40px_field_height() {
    let mut app = ProbeApp::new();
    app.page = Page::Settings;
    let h = harness(app, 1.0, dark_theme(14.0));
    for label in ["应用主题", "关闭主窗口"] {
        let rect = h.find(Role::ComboBox, label).unwrap().rect();
        assert!((rect.w - 152.0).abs() < 0.5, "{label}: {rect:?}");
        assert!((rect.h - 40.0).abs() < 0.5, "{label}: {rect:?}");
    }
}

#[test]
fn theme_setting_updates_the_rendered_theme_not_only_the_preference() {
    let mut app = ProbeApp::new();
    app.page = Page::Settings;
    let mut h = harness(app, 1.0, dark_theme(14.0));
    // The plain test Setup only knows one theme. A real CPUI window gets both
    // from its Options; install the same pair here before checking the effect.
    h.ctx.set_themes(light_theme(14.0), dark_theme(14.0));
    h.settle();
    assert!(h.ctx.theme().is_dark(), "default preference is dark");
    let dark_pixel = h.snapshot().pixels[0];

    h.click(Role::ComboBox, "应用主题");
    h.settle();
    h.click(Role::ListBoxOption, "浅色");
    h.settle();
    assert_eq!(h.app.prefs.theme, 1);
    assert_eq!(h.ctx.appearance(), cpui::Appearance::Light);
    assert!(!h.ctx.theme().is_dark());
    let light_pixel = h.snapshot().pixels[0];
    assert_ne!(
        dark_pixel, light_pixel,
        "the selected theme must change rendered pixels"
    );

    h.click(Role::ComboBox, "应用主题");
    h.settle();
    h.click(Role::ListBoxOption, "跟随系统");
    h.settle();
    assert_eq!(h.app.prefs.theme, 0);
    assert_eq!(h.ctx.appearance(), cpui::Appearance::System);
    h.ctx.set_system_dark(false);
    h.settle();
    assert!(!h.ctx.theme().is_dark());
    h.ctx.set_system_dark(true);
    h.settle();
    assert!(
        h.ctx.theme().is_dark(),
        "跟随系统 must react to the system appearance"
    );
}

#[test]
fn floating_overlay_uses_its_own_saved_theme_not_the_main_page_loop() {
    let mut app = ProbeApp::new();
    app.render_overlay = true; // DesktopPreferences::default().theme is dark.
    let mut h = harness(app, 1.0, light_theme(14.0));
    h.ctx.set_themes(light_theme(14.0), dark_theme(14.0));
    h.ctx.set_system_dark(false);
    h.ctx.set_appearance(cpui::Appearance::System);
    h.settle();
    assert_eq!(h.app.prefs.theme, 2);
    assert!(
        h.ctx.theme().is_dark(),
        "overlay_ui must resolve its saved dark preference itself"
    );

    h.app.prefs.theme = 1;
    h.settle();
    assert_eq!(h.ctx.appearance(), cpui::Appearance::Light);
    assert!(!h.ctx.theme().is_dark());

    h.app.prefs.theme = 0;
    h.ctx.set_system_dark(true);
    h.settle();
    assert_eq!(h.ctx.appearance(), cpui::Appearance::System);
    assert!(h.ctx.theme().is_dark());
}

#[test]
fn transcript_actions_use_the_real_clipboard_bridge_without_losing_text_on_clear() {
    let app = ProbeApp::new();
    let mut h = harness(app, 1.0, dark_theme(14.0));
    let before = h.app.transcript();
    assert!(before.contains("今天我们将审查预算，并讨论下一个产品发布。"));

    h.click(Role::Button, "暂停");
    // Pause is disabled until recognition is listening; the native control didn't change state.
    assert_eq!(h.app.playback, livetrans_cpui_probe::PlaybackState::Ready);
    h.click(Role::Button, "复制字幕");
    assert!(h.app.last_action.contains("已复制 4 条字幕"));
    assert_eq!(h.app.transcript(), before);
    assert!(h.app.copy_feedback_until.is_some());
    h.advance(std::time::Duration::from_millis(1400));
    assert!(
        h.app.copy_feedback_until.is_some(),
        "the copied check mark remains through 1.4s"
    );
    h.advance(std::time::Duration::from_millis(200));
    assert_eq!(
        h.app.copy_feedback_until, None,
        "the copied check mark clears after the original 1.5s"
    );
    h.click(Role::Button, "清空字幕");
    assert_eq!(
        h.app.transcript(),
        before,
        "confirmation must not delete eagerly"
    );
    h.click(Role::Button, "取消");
    assert_eq!(h.app.transcript(), before);
    h.click(Role::Button, "清空字幕");
    h.click(Role::Button, "确认删除");
    assert!(h.app.captions.is_empty());
    assert_eq!(h.app.last_action, "已清空当前字幕");
}

#[test]
fn high_dpi_render_is_larger_and_overlay_transparency_is_real() {
    let mut app = ProbeApp::new();
    app.prefs.theme = 1;
    app.page = Page::Live;
    let h = harness(app, 1.5, light_theme(14.0));
    assert_eq!((h.snapshot().width, h.snapshot().height), (1770, 1140));
    assert!(h.find(Role::Button, "预览悬浮字幕").is_none());

    let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../target")
        .join(format!("cpui-test-evidence-{}", std::process::id()));
    let evidence = render_evidence(&dir).expect("offscreen CPUI rendering succeeds");
    assert_eq!(evidence.len(), 14);
    let png = evidence
        .iter()
        .find(|e| e.file == "overlay-transparent.png")
        .unwrap();
    let expected_overlay_size = overlay_size(&DesktopPreferences::default());
    assert_eq!(
        (png.width, png.height),
        (
            expected_overlay_size.0 as u32,
            expected_overlay_size.1 as u32
        )
    );
    assert!(!png.opaque);
    // Read the actual PNG output, not only the model fields.
    let decoder = png::Decoder::new(std::io::BufReader::new(
        std::fs::File::open(dir.join(png.file)).unwrap(),
    ));
    let mut reader = decoder.read_info().unwrap();
    let mut buf = vec![0; reader.output_buffer_size().unwrap()];
    let info = reader.next_frame(&mut buf).unwrap();
    assert_eq!(info.color_type, png::ColorType::Rgba);
    let corner_alpha = buf[3];
    assert!(
        corner_alpha < 32,
        "rounded corner stays essentially transparent (alpha={corner_alpha})"
    );
    let center = ((info.width as usize / 2) + (info.height as usize / 2) * info.width as usize) * 4;
    // The panel follows the saved caption preference (default 75%).
    assert!(
        buf[center + 3] > 150,
        "caption panel is alpha-composited at the configured opacity"
    );
    let centered = evidence
        .iter()
        .find(|e| e.file == "overlay-centered-transparent.png")
        .expect("centered caption rendering is evidence too");
    assert_eq!(
        (centered.width, centered.height),
        (
            expected_overlay_size.0 as u32,
            expected_overlay_size.1 as u32
        )
    );
    assert!(!centered.opaque);

    let zero_opacity = evidence
        .iter()
        .find(|e| e.file == "overlay-zero-opacity-transparent.png")
        .expect("zero-opacity border rendering is evidence too");
    assert!(!zero_opacity.opaque);
    let decoder = png::Decoder::new(std::io::BufReader::new(
        std::fs::File::open(dir.join(zero_opacity.file)).unwrap(),
    ));
    let mut reader = decoder.read_info().unwrap();
    let mut buf = vec![0; reader.output_buffer_size().unwrap()];
    let info = reader.next_frame(&mut buf).unwrap();
    let alpha_at = |x: usize, y: usize| buf[(x + y * info.width as usize) * 4 + 3];
    let ring_alpha = alpha_at(4, info.height as usize / 2);
    // The inner rectangle is only the panel's 1/255 alpha; the even-odd ring
    // draws another 1/255 layer on top of it.
    let inner_alpha = alpha_at(12, info.height as usize - 20);
    assert!(
        ring_alpha >= 2 && inner_alpha <= 1,
        "opacity zero keeps only the eight-pixel frame (ring={ring_alpha}, inner={inner_alpha})"
    );
    let small_bounds = evidence
        .iter()
        .find(|e| e.file == "overlay-small-bounds-transparent.png")
        .expect("tiny bounds must not paint the rounded panel or close button");
    assert_eq!((small_bounds.width, small_bounds.height), (40, 12));
    assert!(!small_bounds.opaque);
    let decoder = png::Decoder::new(std::io::BufReader::new(
        std::fs::File::open(dir.join(small_bounds.file)).unwrap(),
    ));
    let mut reader = decoder.read_info().unwrap();
    let mut buf = vec![0; reader.output_buffer_size().unwrap()];
    let info = reader.next_frame(&mut buf).unwrap();
    assert_eq!((info.width, info.height), (40, 12));
    assert!(
        buf.as_chunks::<4>().0.iter().all(|pixel| pixel[3] == 0),
        "paintCaption returns before painting anything at 40x12"
    );
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn opening_the_overlay_requests_one_native_window() {
    let app = ProbeApp::new();
    let mut h = harness(app, 1.0, dark_theme(14.0));
    assert_eq!(h.app.overlay_requests, 0);
    h.click(Role::Button, "设置");
    h.click(Role::Switch, "悬浮字幕");
    assert_eq!(h.app.overlay_requests, 1);
    assert_eq!(h.app.last_action, "已请求打开透明置顶悬浮字幕");
}

#[test]
fn caption_style_page_contains_only_real_livetrans_preferences() {
    let mut app = ProbeApp::new();
    app.page = Page::Settings;
    let mut h = harness(app, 1.0, dark_theme(14.0));

    h.click(Role::Button, "字幕样式");
    assert!(h.app.caption_settings_open);
    assert!(h.find(Role::Heading, "字幕样式").is_some());
    assert!(h.find(Role::Button, "返回设置").is_some());
    assert!(h.find(Role::Button, "恢复默认样式").is_some());

    assert!(h.find(Role::Slider, "背景透明度").is_none());
    for (label, opacity) in [("0%", 0.0), ("25%", 0.25), ("75%", 0.75), ("100%", 1.0)] {
        h.click(Role::ComboBox, "背景透明度");
        assert!(h.find(Role::ListBoxOption, "50%").is_none());
        h.click(Role::ListBoxOption, label);
        assert_eq!(h.app.prefs.opacity, opacity);
    }
    h.click(Role::ComboBox, "字幕显示方式");
    h.click(Role::ListBoxOption, "汉语");
    assert_eq!(h.app.prefs.mode, CaptionMode::Translation);
    h.click(Role::ComboBox, "字体颜色");
    h.click(Role::ListBoxOption, "红色");
    assert_eq!(h.app.prefs.color, CaptionColor::RED);
    h.click(Role::ComboBox, "字体大小");
    h.click(Role::ListBoxOption, "特大");
    assert_eq!(h.app.prefs.size, 42);
    h.click(Role::ComboBox, "字幕对齐");
    h.click(Role::ListBoxOption, "居中对齐");
    assert_eq!(h.app.prefs.align, CaptionAlign::Center);

    h.click(Role::Button, "恢复默认样式");
    assert_eq!(h.app.prefs.mode, CaptionMode::Both);
    assert_eq!(h.app.prefs.color, CaptionColor::BLACK);
    assert_eq!(h.app.prefs.size, 30);
    assert_eq!(h.app.prefs.align, CaptionAlign::Left);
    assert_eq!(h.app.prefs.opacity, 0.75);

    h.click(Role::Button, "返回设置");
    assert!(!h.app.caption_settings_open);
    assert!(h.find(Role::Label, "语音识别模型").is_some());
    assert_eq!(h.app.prefs.theme, 2, "style reset leaves theme untouched");
}

#[test]
fn live_transcript_follows_new_rows_and_new_button_returns_from_history() {
    let root = std::env::temp_dir().join(format!(
        "livetrans-transcript-follow-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&root);
    let mut app = ProbeApp::open_desktop_config(root.join("config/v1.0.0/settings.json"));
    app.page = Page::Live;
    app.playback = PlaybackState::Listening;
    app.captions = (0..10)
        .map(|index| CaptionLine {
            source: format!("Earlier sentence {index}."),
            translation: format!("较早字幕 {index}。"),
            start_ms: index * 3_600,
        })
        .collect();
    let mut h = harness(app, 1.0, light_theme(14.0));
    h.frame();

    let initial_last_y = h
        .find(Role::Label, "较早字幕 9。")
        .expect("the newest row starts in view")
        .rect()
        .y;
    assert!(h.find(Role::Button, "NEW").is_none());

    // Even a short first step must survive a repaint so that a wheel glide
    // can continue. Only movement back toward the bottom should snap.
    h.scroll_at((600.0, 300.0), 0.0, -10.0);
    h.frame();
    assert!(h.find(Role::Button, "NEW").is_some());
    let near_bottom_y = h.get(Role::Label, "较早字幕 9。").rect().y;
    assert!((near_bottom_y - initial_last_y - 10.0).abs() < 0.5);

    // Move to 22.5px from the bottom, then return to 20px, outside
    // CPUI's own 1px tolerance but inside the transcript's 22px range.
    h.scroll_at((600.0, 300.0), 0.0, -12.5);
    h.frame();
    assert!(
        h.find(Role::Button, "NEW").is_some(),
        "leaving the 22px follow range shows NEW"
    );
    let just_out_of_follow_y = h
        .find(Role::Label, "较早字幕 9。")
        .expect("the list stays at the position the reader chose")
        .rect()
        .y;
    assert!(
        just_out_of_follow_y > near_bottom_y,
        "leaving the follow threshold leaves the scroll offset where it was"
    );

    h.scroll_at((600.0, 300.0), 0.0, 2.5);
    h.frame();
    assert!(
        h.find(Role::Button, "NEW").is_none(),
        "returning within 22px resumes following and dismisses NEW"
    );
    let returned_y = h
        .find(Role::Label, "较早字幕 9。")
        .expect("the newest row is visible again")
        .rect()
        .y;
    assert!((returned_y - initial_last_y).abs() < 0.5);

    // Upward content movement leaves the live edge (negative dy in cpui-test).
    h.scroll_at((600.0, 300.0), 0.0, -120.0);
    h.frame();
    let scrolled_y = h
        .find(Role::Label, "较早字幕 9。")
        .expect("the list still paints its rows after scrolling")
        .rect()
        .y;
    assert!(
        scrolled_y > initial_last_y,
        "scrolling up moves content down"
    );
    assert!(
        h.find(Role::Button, "NEW").is_some(),
        "the original transcript shows its jump-to-live action once the user leaves the edge"
    );

    // New rows arriving while the reader is above the live edge must not move the view.
    h.app.captions.push(CaptionLine {
        source: "A newly arrived line.".to_owned(),
        translation: "新到的一行。".to_owned(),
        start_ms: 36_000,
    });
    h.frame();
    assert!(h.find(Role::Button, "NEW").is_some());
    assert_eq!(
        h.find(Role::Label, "较早字幕 9。").unwrap().rect().y,
        scrolled_y
    );

    h.click(Role::Button, "NEW");
    h.frame();
    assert!(h.find(Role::Button, "NEW").is_none());
    let jumped = h
        .find(Role::Label, "新到的一行。")
        .expect("clicking NEW shows the newest row")
        .rect();
    // The persistent reader fills the available height. Require the whole
    // translation to return to the live edge between the two toolbars.
    let top = h.find(Role::Button, "复制字幕").unwrap().rect();
    let bottom = h.find(Role::Button, "暂停").unwrap().rect();
    assert!(jumped.y > top.y + top.h && jumped.y + jumped.h < bottom.y);
    // After a fractional scroll the renderer may round by half a pixel.
    assert!((jumped.y - initial_last_y).abs() <= 0.5);

    // stick_to_end is active again after the jump: appends keep following.
    h.app.captions.push(CaptionLine {
        source: "Following resumes.".to_owned(),
        translation: "自动跟随已恢复。".to_owned(),
        start_ms: 39_600,
    });
    h.frame();
    assert!(h.find(Role::Button, "NEW").is_none());
    let followed_y = h
        .find(Role::Label, "自动跟随已恢复。")
        .expect("the appended row stays in view after NEW")
        .rect()
        .y;
    assert!((followed_y - jumped.y).abs() <= 0.5);
    assert!(followed_y + jumped.h < bottom.y);

    drop(h);
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn select_popup_keeps_selection_semantics_without_the_cpui_check_glyph() {
    let mut app = ProbeApp::new();
    app.page = Page::Settings;
    let theme = dark_theme(14.0);
    let mut h = harness(app, 1.0, theme);
    h.click(Role::ComboBox, "应用主题");
    h.settle();

    // Flutter's DropdownButton marks the current item as selected, but it
    // does not paint the trailing check glyph that CPUI's Select adds.
    let current = h.find(Role::ListBoxOption, "深色").expect("open menu");
    assert_eq!(current.node.is_selected(), Some(true));
    let other = h.find(Role::ListBoxOption, "跟随系统").expect("open menu");
    assert_ne!(other.node.is_selected(), Some(true));
    let field = h.find(Role::ComboBox, "应用主题").expect("theme field");
    // Flutter's DropdownButton is 126px inside Choice's 152px field, and
    // its menu grows that button rect by start 16px/end 24px. Its three
    // 48px touch targets have 8px above and below them.
    assert!((field.rect().w - 152.0).abs() < 0.5, "{:?}", field.rect());
    assert!((field.rect().h - 40.0).abs() < 0.5, "{:?}", field.rect());
    let lists = h
        .all(Role::ListBox)
        .iter()
        .map(|element| element.rect())
        .collect::<Vec<_>>();
    assert_eq!(lists.len(), 1);
    assert!(
        (lists[0].w - 166.0).abs() < 0.5 && (lists[0].h - 160.0).abs() < 0.5,
        "Choice menu must use Flutter's inflated width and Material list padding: {:?}",
        lists[0]
    );
    for option in [current.rect(), other.rect()] {
        assert!(
            (option.w - 166.0).abs() < 0.5 && (option.h - 48.0).abs() < 0.5,
            "Choice option must span the menu and use Material's 48px touch target: {option:?}"
        );
    }

    let row = current.rect();
    let accent = theme.accent;
    let channel = |value: f32| (value.clamp(0.0, 1.0) * 255.0 + 0.5) as u32;
    let accent_rgb = (channel(accent.r) << 16) | (channel(accent.g) << 8) | channel(accent.b);
    let snapshot = h.snapshot();
    let x0 = row.x.floor().max(0.0) as usize;
    let y0 = row.y.floor().max(0.0) as usize;
    let x1 = ((row.x + row.w).ceil() as usize).min(snapshot.width as usize);
    let y1 = ((row.y + row.h).ceil() as usize).min(snapshot.height as usize);
    let mut accent_pixels = 0usize;
    for y in y0..y1 {
        for x in x0..x1 {
            if snapshot.pixels[y * snapshot.width as usize + x] & 0x00ff_ffff == accent_rgb {
                accent_pixels += 1;
            }
        }
    }
    assert_eq!(
        accent_pixels, 0,
        "the selected Select option must not paint CPUI's accent check glyph"
    );

    // The menu still chooses normally.
    h.click(Role::ListBoxOption, "跟随系统");
    h.settle();
    assert_eq!(h.app.prefs.theme, 0);
}

#[test]
fn workspace_pages_use_original_constraints_and_pin_the_general_version() {
    let mut app = ProbeApp::new();
    app.page = Page::Settings;
    let h = harness(app, 1.0, dark_theme(14.0));
    let combo = h
        .find(Role::ComboBox, "应用主题")
        .expect("theme select")
        .rect();
    let margin = 1180.0_f32 * 0.035;
    let content_left = (1180.0 - 1060.0) / 2.0 + margin;
    let content_width = 1060.0 - 2.0 * margin;
    let expected_x = content_left + content_width - 20.0 - 152.0;
    assert!(
        (combo.x - expected_x).abs() < 0.5,
        "settings page uses maxWidth 1060, outer margin and card padding: {combo:?}, expected x={expected_x}"
    );
    let version = h
        .find(Role::Label, livetrans_cpui_probe::APP_VERSION)
        .expect("version footer")
        .rect();
    assert!(
        version.y > 690.0,
        "spaceBetween + the viewport minimum height pins the version footer to the bottom: {version:?}"
    );
    assert!(
        version.y + version.h <= 760.0 - 18.0 - 16.0 + 0.5,
        "footer keeps the original bottom page padding and its 16px vertical padding: {version:?}"
    );
}

#[test]
fn caption_style_page_scrolls_below_its_fixed_header_in_short_windows() {
    let mut app = ProbeApp::new();
    app.page = Page::Settings;
    let mut h = harness(app, 1.0, dark_theme(14.0));
    h.resize(1180.0, 500.0);
    h.click(Role::Button, "字幕样式");
    h.frame();

    let heading_y = h
        .find(Role::Heading, "字幕样式")
        .expect("caption style heading")
        .rect()
        .y;
    let before = h
        .find(Role::Label, "字体大小")
        .expect("font size control")
        .rect();
    println!("BEFORE heading_y={heading_y} font_size={before:?}");

    h.scroll_at((600.0, 430.0), 0.0, 120.0);
    h.frame();
    let after = h
        .find(Role::Label, "字体大小")
        .expect("font size control after scrolling")
        .rect();
    println!(
        "AFTER heading_y={} font_size={after:?}",
        h.find(Role::Heading, "字幕样式").unwrap().rect().y
    );

    assert!(
        after.y < before.y - 20.0,
        "wheel over the caption settings body must move its controls ({before:?} -> {after:?})"
    );
    assert!(
        (h.find(Role::Heading, "字幕样式").unwrap().rect().y - heading_y).abs() < 0.5,
        "the caption style header stays fixed while the body scrolls"
    );
}

#[test]
fn settings_choices_align_and_session_controls_occupy_four_distinct_rows() {
    let mut app = ProbeApp::new();
    app.page = Page::Settings;
    let mut h = harness(app, 1.0, light_theme(14.0));
    let theme = h.find(Role::ComboBox, "应用主题").unwrap().rect();
    for label in ["音频来源", "关闭主窗口"] {
        let field = h.find(Role::ComboBox, label).unwrap().rect();
        assert!(
            (field.x - theme.x).abs() < 1.
                && (field.w - theme.w).abs() < 1.
                && (field.h - theme.h).abs() < 1.,
            "{label} {field:?}"
        );
    }
    let overlay = h.find(Role::Switch, "悬浮字幕").unwrap().rect();
    let style = h.find(Role::Button, "字幕样式").unwrap().rect();
    let remember = h.find(Role::Switch, "保存历史记录").unwrap().rect();
    let clear = h.find(Role::Button, "清空历史记录").unwrap().rect();
    let left = h.find(Role::Label, "悬浮字幕").unwrap().rect().x;
    let source = h.find(Role::ComboBox, "音频来源").unwrap().rect();
    let mut bottom = source.y + source.h;
    for row in [style, overlay, remember, clear] {
        assert!(row.y > bottom, "rows overlap or are out of order: {row:?}");
        assert!((row.x + row.w - theme.x - theme.w).abs() < 1.);
        bottom = row.y + row.h;
    }
    assert!(
        (style.x - left).abs() < 1.,
        "the whole style row is a button"
    );
    assert!(clear.w <= 46., "only the icon button should delete history");
    for (label, control) in [
        ("悬浮字幕", overlay),
        ("保存历史记录", remember),
        ("清空历史记录", clear),
    ] {
        let name = h.find(Role::Label, label).unwrap().rect();
        assert!((name.x - left).abs() < 1. && name.x + name.w < control.x);
        assert!((name.y + name.h / 2. - control.y - control.h / 2.).abs() < 2.);
    }
    h.click_at((style.x + 10., style.y + style.h / 2.));
    assert!(h.app.caption_settings_open);
    h.click(Role::Button, "返回设置");
    h.click_at((style.x + style.w - 15., style.y + style.h / 2.));
    assert!(h.app.caption_settings_open);
    for label in ["字幕显示方式", "字体颜色", "字体大小", "字幕对齐"] {
        let field = h.find(Role::ComboBox, label).unwrap().rect();
        let name = h.find(Role::Label, label).unwrap().rect();
        assert!(
            field.x > name.x + name.w
                && (field.w - theme.w).abs() < 1.
                && (field.h - theme.h).abs() < 1.
        );
    }
}

#[test]
fn model_radios_on_the_right_are_exclusive_and_names_still_work() {
    use cpui::accesskit::Toggled;
    let mut app = ProbeApp::new();
    app.page = Page::Settings;
    app.model = RecognitionModel::Large;
    let mut h = harness(app, 1., light_theme(14.));
    let edge = h.get(Role::Switch, "悬浮字幕").rect();
    for model in [RecognitionModel::Base, RecognitionModel::Large] {
        let name = format!("{} ({})", model.short_label(), model.full_name());
        let button = h.get(Role::Button, &name).rect();
        let radio = h.get(Role::RadioButton, model.short_label()).rect();
        assert!(button.x + button.w < radio.x);
        assert!((radio.x + radio.w - edge.x - edge.w).abs() < 3.);
        assert!((radio.y + radio.h / 2. - button.y - button.h / 2.).abs() < 2.);
    }
    h.click(Role::RadioButton, "Base");
    h.frame();
    assert_eq!(
        h.get(Role::RadioButton, "Base").node.toggled(),
        Some(Toggled::True)
    );
    assert_eq!(
        h.get(Role::RadioButton, "Large").node.toggled(),
        Some(Toggled::False)
    );
    h.click(Role::Button, "Large (faster-whisper-large-v3-turbo)");
    h.frame();
    assert_eq!(h.app.model, RecognitionModel::Large);
    assert_eq!(
        h.get(Role::RadioButton, "Base").node.toggled(),
        Some(Toggled::False)
    );
    assert_eq!(
        h.get(Role::RadioButton, "Large").node.toggled(),
        Some(Toggled::True)
    );
}
