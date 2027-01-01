//! Presentation only. Recognition, translation, the clipboard and persisted
//! captions keep their original timing and text.
use super::{CaptionMode, LiveCaptions, LiveCue, RealtimeResult, TranslationStatus};
use std::time::{Duration, Instant};

const BURST: Duration = Duration::from_millis(38);
const HANDOFF: Duration = Duration::from_millis(90);
const FADE: Duration = Duration::from_millis(105);
const SLIDE: Duration = Duration::from_millis(130);
pub(super) const FRAME: Duration = Duration::from_millis(25);

fn progress(now: Instant, start: Instant, duration: Duration) -> f32 {
    let t = (now.saturating_duration_since(start).as_secs_f32() / duration.as_secs_f32()).min(1.);
    t * t * (3. - 2. * t)
}

#[derive(Default)]
pub(super) struct Presentation {
    // One latest token snapshot. The first token sets a hard deadline;
    // subsequent tokens cannot keep postponing a visible update.
    token: Option<(Instant, RealtimeResult)>,
    handoff: Option<Instant>,
    // Only the last completed provisional result is a valid reference
    // when judging a growing line. A commit always bypasses this guard.
    translated: Option<(String, String, usize)>,
    source_in: Option<(String, Instant)>,
    translation_in: Option<(String, Instant)>,
}

impl Presentation {
    pub fn preview(&mut self, live: &mut LiveCaptions, next: Option<RealtimeResult>, now: Instant) {
        let Some(row) = next else {
            self.token = None;
            self.translated = None;
            live.partial(None);
            return;
        };
        if row.translation_status == TranslationStatus::Pending && !row.translation.is_empty() {
            // Publish the first readable Chinese text immediately. Later
            // tokens can share a redraw while a translation is visible.
            if live.preview.as_ref().is_some_and(|old| {
                old.segment_id == row.id && old.source == row.text && old.translation.is_empty()
            }) && row
                .translation
                .chars()
                .any(|c| ('\u{3400}'..='\u{9fff}').contains(&c))
            {
                self.token = None;
                live.partial(Some(&row));
                return;
            }
            if let Some(old) = live.preview.as_ref()
                && old.segment_id == row.id
                && !old.translation.is_empty()
                && !row.translation.starts_with(&old.translation)
            {
                // OPUS starts from the beginning for every revision. Never
                // replace a readable sentence with its first few tokens.
                self.token = None;
                return;
            }
            let due = self
                .token
                .as_ref()
                .filter(|(_, old)| old.id == row.id && old.text == row.text)
                .map_or(now + BURST, |(due, _)| *due);
            self.token = Some((due, row));
            return;
        }
        self.token = None;
        if row.translation_status == TranslationStatus::Translated {
            let count = row.translation.chars().count();
            // A provisional long-window decode sometimes contains only
            // the last clause. Keep reading the preceding translation
            // until the next useful draft or the independent final.
            if let Some((id, source, length)) = &self.translated
                && *id == row.id
                && *length >= 14
                && count * 2 < *length
                && row.text.split_whitespace().count() >= 12
                && row
                    .text
                    .strip_prefix(source.trim_end_matches(['.', ',', '!', '?']))
                    .is_some_and(|extra| extra.starts_with(char::is_whitespace))
                && live
                    .draft()
                    .is_some_and(|d| d.segment_id == row.id && d.source == row.text)
            {
                return;
            }
            self.translated = Some((row.id.clone(), row.text.clone(), count));
        }
        live.partial(Some(&row));
    }

    pub fn publish(&mut self, live: &mut LiveCaptions, now: Instant) {
        // If a full preview splits into a shorter final and a new draft,
        // keep the last *pair* for one short translation round trip. Never
        // borrow the longer translation for the shorter English sentence.
        let splitting = live.preview.as_ref().is_some_and(|old| {
            !old.translation.is_empty()
                && live.committed.get(live.rows.len()).is_some_and(|new| {
                    new.segment_id == old.segment_id
                        && new.translation.is_empty()
                        && new.translation_status == TranslationStatus::Pending
                })
        });
        if splitting && now < *self.handoff.get_or_insert(now + HANDOFF) {
            return;
        }
        self.handoff = None;
        let previous = live
            .overlay()
            .current
            .map(|cue| (cue.segment_id.clone(), !cue.translation.is_empty()));
        live.publish();
        let Some(current) = live.overlay().current else {
            return;
        };
        let new_line = previous
            .as_ref()
            .is_none_or(|(id, _)| *id != current.segment_id);
        // Never pulse an existing line on each word, token or promotion.
        if new_line && (!current.source.is_empty() || !current.translation.is_empty()) {
            self.source_in = Some((current.segment_id.clone(), now));
        }
        if !current.translation.is_empty()
            && (new_line || previous.is_some_and(|(_, translated)| !translated))
        {
            self.translation_in = Some((current.segment_id.clone(), now));
        }
    }

    pub fn tick(&mut self, live: &mut LiveCaptions, now: Instant) -> Option<Duration> {
        let mut changed = false;
        if self.token.as_ref().is_some_and(|(due, _)| now >= *due) {
            let (_, token) = self.token.take().unwrap();
            if live.draft().is_some_and(|current| {
                current.segment_id == token.id && current.source == token.text
            }) {
                live.partial(Some(&token));
                changed = true;
            }
        }
        if changed || self.handoff.is_some_and(|due| now >= due) {
            self.publish(live, now);
        }
        let mut wait = self
            .token
            .as_ref()
            .map(|(due, _)| *due)
            .into_iter()
            .chain(self.handoff)
            .min()
            .map(|due| due.saturating_duration_since(now));
        for entry in [&mut self.source_in, &mut self.translation_in] {
            if let Some((_, start)) = entry {
                if now.saturating_duration_since(*start) >= FADE {
                    *entry = None;
                } else {
                    wait = Some(wait.map_or(FRAME, |d| d.min(FRAME)));
                }
            }
        }
        wait
    }

    pub fn opacity(&self, id: &str, now: Instant) -> (f32, f32) {
        let alpha = |fade: &Option<(String, Instant)>| {
            fade.as_ref()
                .filter(|(key, _)| key == id)
                .map_or(1., |(_, start)| 0.64 + 0.36 * progress(now, *start, FADE))
        };
        (alpha(&self.source_in), alpha(&self.translation_in))
    }
}

pub(super) fn reserve_translation(cue: &LiveCue) -> bool {
    cue.translation_status == TranslationStatus::Pending
        && !cue.source.is_empty()
        && cue.translation.trim().is_empty()
}

/// A single vertical offset for the wrapped layout. No snapshots or duplicate text
/// layers: a late revision replaces exactly one paragraph, even in flight.
#[derive(Clone, Copy, Default)]
pub(super) struct OverlayFrame {
    pub shift: f32,
    travelled: f32,
}

impl OverlayFrame {
    // The resting view hides incomplete top lines. Clip outgoing lines smoothly
    // without bringing a previously hidden fragment back on the first frame.
    pub fn edge_alpha(self, y: f32, line: f32) -> f32 {
        let from = y + self.travelled;
        let to = y - self.shift;
        let span = (self.travelled + self.shift).abs().min(line).max(0.01);
        match (from >= -0.01, to >= -0.01) {
            (true, true) => 1.,
            (true, false) => (self.shift / span).clamp(0., 1.),
            (false, true) => (-self.travelled / span).clamp(0., 1.),
            (false, false) => 0.,
        }
    }
}

struct Glide {
    start: Duration,
    seconds: f32,
    distance: f32,
    slope: f32,
}

impl Glide {
    fn new(now: Duration, distance: f32, velocity: f32, size: i32) -> Self {
        let lines = distance.abs() / (size as f32 * 1.24);
        let seconds = (0.12 + lines * 0.032).min(0.30);
        // Monotone cubic Hermite. Carry velocity across a retarget, but
        // never overshoot, reverse direction or queue another animation.
        let slope = (-velocity * seconds / distance).clamp(0., 3.);
        Self {
            start: now,
            seconds,
            distance,
            slope,
        }
    }

    fn sample(&self, now: Duration) -> (f32, f32) {
        let t = (now.saturating_sub(self.start).as_secs_f32() / self.seconds).min(1.);
        let u = 1. - t;
        let k = 2. - self.slope;
        let shift = self.distance * u * u * (1. + k * t);
        let velocity = -self.distance * u * (self.slope + 3. * k * t) / self.seconds;
        (shift, velocity)
    }
}

#[derive(Default)]
pub(super) struct OverlayScroll {
    style: Option<(f32, f32, i32, CaptionMode)>,
    tail: String,
    top: f32,
    glide: Option<Glide>,
    frame: OverlayFrame,
}

impl OverlayScroll {
    #[cfg(test)]
    pub fn painted_frame(&self) -> OverlayFrame {
        self.frame
    }

    pub fn matches_layout(&self, style: (f32, f32, i32, CaptionMode)) -> bool {
        self.style == Some(style)
    }

    pub fn take_shift(&mut self) -> f32 {
        std::mem::take(self).frame.shift
    }

    pub fn update(
        &mut self,
        now: Duration,
        style: (f32, f32, i32, CaptionMode),
        stream: &super::CaptionStream,
        positions: &[(usize, f64)],
    ) -> OverlayFrame {
        let Some(&(last, top)) = positions.last().filter(|_| stream.following) else {
            *self = Self::default();
            return self.frame;
        };
        // Compare the same cue across layouts. Measuring history or inserting
        // a late translation above it must not push the newest line backwards.
        let anchor = positions
            .iter()
            .rev()
            .find(|(i, _)| stream.item(*i).segment_id == self.tail);
        if !self.matches_layout(style) || anchor.is_none() {
            *self = Self::default();
        } else if let Some(&(_, next)) = anchor {
            let (remaining, velocity) = self.glide.as_ref().map_or((0., 0.), |g| g.sample(now));
            let delta = self.top - next as f32;
            if remaining.abs() < 0.01 {
                self.frame.travelled = 0.;
            } else {
                self.frame.travelled += self.frame.shift - remaining;
            }
            if delta.abs() > 0.01 {
                // A shortened draft may have removed most of its own lines.
                // Keep at least one line on screen while it settles.
                let distance =
                    (remaining + delta).max(style.2 as f32 * 1.24 - stream.viewport as f32);
                self.glide =
                    (distance.abs() > 0.01).then(|| Glide::new(now, distance, velocity, style.2));
                self.frame.shift = self.glide.as_ref().map_or(0., |g| g.distance);
            } else {
                self.frame.shift = remaining;
            }
            if self.frame.shift.abs() < 0.01 {
                self.glide = None;
                self.frame = OverlayFrame::default();
            }
        }
        self.style = Some(style);
        self.tail.clone_from(&stream.item(last).segment_id);
        self.top = top as f32;
        self.frame
    }
}

// Keep CaptionStream's true offset intact for wheel hit testing and history.
// Only the paint position follows a short easing curve.
#[derive(Default)]
pub(super) struct Slide {
    style: Option<(f32, f32, i32, CaptionMode)>,
    target: f64,
    flight: Option<(Instant, f32)>,
}

impl Slide {
    pub fn shift(
        &mut self,
        now: Instant,
        target: f64,
        following: bool,
        style: (f32, f32, i32, CaptionMode),
    ) -> f32 {
        if !following || self.style != Some(style) {
            self.style = following.then_some(style);
            self.flight = None;
            self.target = target;
            return 0.;
        }
        let remaining = self.flight.map_or(0., |(start, delta)| {
            delta * (1. - progress(now, start, SLIDE))
        });
        let change = (target - self.target) as f32;
        self.target = target;
        let offset = if change.abs() > 0.5 {
            // Rebase in-flight motion at the actual current position.
            // A large replacement must leave text in view on every frame.
            let limit = (style.1 * 0.45).min(style.2 as f32 * 3.);
            let offset = (remaining + change).clamp(-limit, limit);
            self.flight = Some((now, offset));
            offset
        } else {
            remaining
        };
        if offset.abs() < 0.3 {
            self.flight = None;
            0.
        } else {
            offset
        }
    }
}

// A draft can grow by one wrapped line, or split into two shorter rows
// without changing height. Measure the changed tail in the actual text
// column instead of treating every new ID as a complete bilingual row.
#[derive(Default)]
pub(super) struct Transcript {
    pub viewport: Option<(f32, f32)>,
    layout: Option<(u64, f32, bool, CaptionMode)>,
    tail: Vec<(String, f32)>,
    position: f64,
    slide: Slide,
}

fn tail_delta(previous: &[(String, f32)], current: &[(String, f32)]) -> f64 {
    let sum = |rows: &[(String, f32)]| rows.iter().map(|(_, h)| f64::from(*h)).sum::<f64>();
    for (i, (id, _)) in previous.iter().enumerate() {
        if !id.is_empty()
            && let Some(j) = current.iter().position(|(key, _)| key == id)
        {
            return sum(&current[j..]) - sum(&previous[i..]);
        }
    }
    0.
}

impl Transcript {
    pub fn shift(
        &mut self,
        ui: &mut cpui::Ui<'_>,
        now: Instant,
        rows: &[super::LiveDisplayRow],
        revision: u64,
        compact: bool,
        mode: CaptionMode,
    ) -> f32 {
        let Some((width, height)) = self.viewport else {
            if self.layout.is_some() {
                *self = Self::default();
            }
            return 0.;
        };
        let style = (revision, width, compact, mode);
        if self.layout != Some(style) {
            let fonts = ui.font_system();
            let (en, zh) = super::live_transcript_font_sizes(compact);
            let measure = |text: &str, size: f32| {
                let font = cpui::Font::ui(size);
                super::wrapped_line_count(text, width, |part| fonts.measure(font, part))
                    * size
                    * 1.5
            };
            let tail = rows[rows.len().saturating_sub(4)..]
                .iter()
                .map(|r| {
                    let source = if r.source.is_empty() {
                        0.
                    } else {
                        measure(&r.source, en)
                    };
                    let mt = if !r.translation.is_empty() {
                        measure(&r.translation, zh)
                    } else if r.reserve_translation {
                        zh * 1.5
                    } else {
                        0.
                    };
                    let gap = if source > 0. && mt > 0. { 4. } else { 0. };
                    let spacing = if compact { 18. } else { 26. };
                    (r.segment_id.clone(), source + gap + mt + spacing)
                })
                .collect::<Vec<_>>();
            self.position += tail_delta(&self.tail, &tail);
            self.tail = tail;
            self.layout = Some(style);
        }
        let shift = self.slide.shift(
            now,
            self.position,
            true,
            (width, height, if compact { 22 } else { 28 }, mode),
        );
        if shift != 0. {
            ui.request_repaint_after(FRAME);
        }
        shift
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ProbeApp, embedded_fonts, overlay_size, save_png};
    use cpui_test::{Harness, Role, Setup};

    fn row(id: &str, text: &str, zh: &str) -> RealtimeResult {
        RealtimeResult {
            id: id.into(),
            text: text.into(),
            translation: zh.into(),
            translation_status: if zh.is_empty() {
                TranslationStatus::Pending
            } else {
                TranslationStatus::Translated
            },
            language_code: "en".into(),
            ..Default::default()
        }
    }
    fn submit(p: &mut Presentation, l: &mut LiveCaptions, r: RealtimeResult, now: Instant) {
        p.preview(l, Some(r), now);
        p.publish(l, now);
    }
    fn ms(n: u64) -> Duration {
        Duration::from_millis(n)
    }

    #[test]
    fn long_draft_never_flashes_a_translated_tail_over_a_complete_clause() {
        let (mut p, mut l) = (Presentation::default(), LiveCaptions::new());
        let now = Instant::now();
        let first = "We plan to install the first production line before the end of September";
        let zh = "我们计划在九月底之前安装第一条生产线";
        submit(&mut p, &mut l, row("1", first, zh), now);
        let extended = format!("{first} and train the engineers");
        submit(&mut p, &mut l, row("1", &extended, ""), now + ms(500));
        submit(
            &mut p,
            &mut l,
            row("1", &extended, "培训工程师"),
            now + ms(550),
        );
        assert_eq!(l.preview.as_ref().unwrap().source, extended);
        assert_eq!(l.preview.as_ref().unwrap().translation, zh);
        l.final_result(&row("1", &extended, "安装产线并培训工程师"));
        p.preview(&mut l, None, now + ms(800));
        p.publish(&mut l, now + ms(800));
        assert_eq!(l.rows[0].translation, "安装产线并培训工程师");
    }

    #[test]
    fn wrapping_and_split_use_only_net_height_change() {
        let first = [("1".to_string(), 70.), ("2".to_string(), 160.)];
        let split = [
            ("1".to_string(), 70.),
            ("2".to_string(), 80.),
            ("3".to_string(), 80.),
        ];
        assert_eq!(tail_delta(&first, &split), 0.);
        let wrapped = [("2".to_string(), 80.), ("3".to_string(), 110.)];
        assert_eq!(tail_delta(&split, &wrapped), 30.);
        assert_eq!(tail_delta(&wrapped, &split), -30.);
    }

    #[test]
    fn token_burst_keeps_the_visible_sentence_and_never_restarts_its_fade() {
        let (mut p, mut l) = (Presentation::default(), LiveCaptions::new());
        let now = Instant::now();
        submit(
            &mut p,
            &mut l,
            row("1", "We can start", "我们可以开始了"),
            now,
        );
        let next = now + ms(600);
        submit(&mut p, &mut l, row("1", "We can start today", ""), next);
        let version = l.version;
        for (delay, text) in [(5, "我"), (30, "我们"), (55, "我们今天")] {
            let mut r = row("1", "We can start today", text);
            r.translation_status = TranslationStatus::Pending;
            submit(&mut p, &mut l, r, next + ms(delay));
            p.tick(&mut l, next + ms(delay));
            assert_eq!(l.preview.as_ref().unwrap().translation, "我们可以开始了");
        }
        assert_eq!(l.version, version);
        submit(
            &mut p,
            &mut l,
            row("1", "We can start today", "我们今天可以开始了"),
            next + ms(67),
        );
        assert_eq!(p.tick(&mut l, next + ms(500)), None);
        assert_eq!(l.version, version + 1);
        assert_eq!(l.preview.unwrap().translation, "我们今天可以开始了");
        assert_eq!(p.opacity("1", next + ms(68)), (1., 1.));
    }

    #[test]
    fn first_token_has_a_bounded_wait_and_retraction_cancels_the_next_one() {
        let (mut p, mut l) = (Presentation::default(), LiveCaptions::new());
        let now = Instant::now();
        submit(&mut p, &mut l, row("1", "Hello", ""), now);
        assert!(reserve_translation(l.preview.as_ref().unwrap()));
        assert_eq!(p.opacity("1", now).0, 0.64);
        let mut r = row("1", "Hello", "你好");
        r.translation_status = TranslationStatus::Pending;
        submit(&mut p, &mut l, r.clone(), now);
        assert_eq!(l.preview.as_ref().unwrap().translation, "你好");
        p.tick(&mut l, now + BURST);
        assert_eq!(l.preview.as_ref().unwrap().translation, "你好");
        r.translation = "你好世界".into();
        submit(&mut p, &mut l, r, now + ms(60));
        p.preview(&mut l, None, now + ms(65));
        p.publish(&mut l, now + ms(65));
        p.tick(&mut l, now + ms(300));
        assert!(l.preview.unwrap().translation.is_empty());
    }

    #[test]
    fn handoff_preserves_one_pair_until_translation_or_deadline() {
        for delayed in [false, true] {
            let (mut p, mut l) = (Presentation::default(), LiveCaptions::new());
            let now = Instant::now();
            submit(&mut p, &mut l, row("1", "Ready however", "准备好不过"), now);
            l.final_result(&row("1", "Ready", ""));
            submit(
                &mut p,
                &mut l,
                row("2", "However we need time", ""),
                now + ms(500),
            );
            p.tick(&mut l, now + ms(550));
            assert_eq!(l.preview.as_ref().unwrap().translation, "准备好不过");
            assert!(l.rows.is_empty());
            if delayed {
                p.tick(&mut l, now + ms(611));
                assert!(l.rows[0].translation.is_empty());
            }
            l.final_result(&row("1", "Ready", "准备好了"));
            p.publish(&mut l, now + ms(if delayed { 700 } else { 560 }));
            assert_eq!(l.rows.len(), 1);
            assert_eq!(l.rows[0].translation, "准备好了");
            assert_eq!(l.preview.unwrap().segment_id, "2");
        }
    }

    #[test]
    fn retarget_mid_scroll_sustains_position_and_yields_to_user_input() {
        let mut slide = Slide::default();
        let now = Instant::now();
        let style = (740., 200., 30, CaptionMode::Both);
        assert_eq!(slide.shift(now, 100., true, style), 0.);
        assert_eq!(slide.shift(now, 140., true, style), 40.);
        let mid = slide.shift(now + ms(70), 140., true, style);
        assert!((10.0..30.0).contains(&mid));
        let next = slide.shift(now + ms(70), 160., true, style);
        assert!((next - mid - 20.).abs() < 0.001);
        assert_eq!(slide.shift(now + ms(230), 160., true, style), 0.);
        assert!(slide.shift(now + ms(300), 220., true, style) > 0.);
        assert_eq!(slide.shift(now + ms(310), 202., false, style), 0.);
        assert_eq!(slide.shift(now + ms(320), 220., true, style), 0.);
    }

    fn listening_transcript() -> Harness<ProbeApp> {
        let root = std::env::temp_dir().join(format!(
            "livetrans-wheel-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let mut app = ProbeApp::open_desktop_config(root.join("config/v1.0.0/settings.json"));
        app.playback = crate::PlaybackState::Listening;
        app.prefs.mode = CaptionMode::Both;
        for n in 1..=20 {
            app.live_captions.final_result(&row(
                &n.to_string(),
                &format!("Meeting update {n}"),
                &format!("会议进展 {n}"),
            ));
        }
        app.live_captions.publish();
        Harness::with(
            Setup::new()
                .size(960., 680.)
                .scale(1.25)
                .motion(true)
                .fonts(embedded_fonts()),
            app,
        )
    }

    #[test]
    fn transcript_small_scroll_steps_detach_and_resume_only_when_returning() {
        let mut ui = listening_transcript();
        let line = |ui: &Harness<ProbeApp>| ui.get(Role::Label, "会议进展 18").rect();
        let bottom = line(&ui);
        let at = (bottom.x + 10., bottom.y + 10.);
        for _ in 0..3 {
            ui.scroll_at(at, 0., -10.);
            ui.frame();
        }
        assert!((line(&ui).y - bottom.y - 30.).abs() < 1.);
        assert!(ui.find(Role::Button, "NEW").is_some());
        ui.scroll_at(at, 0., 10.);
        ui.frame();
        assert_eq!(line(&ui).y, bottom.y);
        assert!(ui.find(Role::Button, "NEW").is_none());
    }

    #[test]
    fn transcript_wheel_leaves_live_edge_and_holds_position_as_captions_arrive() {
        let mut ui = listening_transcript();
        let line = |ui: &Harness<ProbeApp>| ui.get(Role::Label, "会议进展 18").rect();
        let before = line(&ui);
        let at = (before.x + 10., before.y + 10.);
        assert!(ui.find(Role::Button, "NEW").is_none());

        // A Windows wheel notch glides over several frames, unlike scroll_at.
        ui.move_to(at);
        ui.ctx.input.scroll_notches = true;
        ui.ctx.input.scroll = -48.;
        ui.frame();
        ui.advance(ms(250));
        let review = line(&ui).y;
        assert!(
            (review - before.y - 48.).abs() < 1.,
            "{before:?} -> {review}"
        );
        assert!(ui.find(Role::Button, "NEW").is_some());

        ui.app
            .live_captions
            .final_result(&row("21", "Next update", "下一条"));
        ui.app.live_captions.publish();
        ui.frame();
        assert_eq!(line(&ui).y, review);
        ui.click(Role::Button, "NEW");
        assert!(ui.find(Role::Button, "NEW").is_none());
        assert!(ui.find(Role::Label, "下一条").is_some());
    }

    #[test]
    fn overlay_scroll_is_continuous_when_another_translation_arrives_midway() {
        let mut app = ProbeApp::new();
        app.clear_captions();
        app.render_overlay = true;
        app.prefs.width = 610;
        app.prefs.size = 30;
        app.prefs.height = 226.;
        app.prefs.mode = CaptionMode::Both;
        let (w, h) = overlay_size(&app.prefs);
        let mut ui = Harness::with(
            Setup::new().size(w, h).scale(1.25).fonts(embedded_fonts()),
            app,
        );
        let add = |ui: &mut Harness<ProbeApp>, id, en, zh| {
            ui.app.live_captions.final_result(&row(id, en, zh));
            ui.app.live_captions.publish();
            ui.frame();
        };
        let save = |ui: &Harness<ProbeApp>, frame| {
            if let Some(dir) = std::env::var_os("LIVETRANS_UI_EVIDENCE") {
                save_png(
                    &std::path::PathBuf::from(dir).join(format!("scroll-{frame:02}.png")),
                    ui.snapshot(),
                    true,
                )
                .unwrap();
            }
        };
        let y = |ui: &Harness<ProbeApp>, text: &str| ui.find(Role::Label, text).unwrap().rect().y;
        add(&mut ui, "1", "First", "第一句");
        add(&mut ui, "2", "Second", "第二句");
        let start = y(&ui, "第二句");
        save(&ui, 0);
        add(&mut ui, "3", "Third", "第三句");
        let mut previous = start;
        for frame in 1..=26 {
            let current = y(&ui, "第二句");
            assert!(
                current <= previous + 0.1 && previous - current < 17.,
                "jump at frame {frame}: {previous} -> {current}"
            );
            if frame == 5 {
                assert!(current < start - 3.);
                add(
                    &mut ui,
                    "3",
                    "Third",
                    "这是第三句的完整翻译，需要自动换到下一行显示。",
                );
                assert!((y(&ui, "第二句") - current).abs() < 0.1);
            }
            if let Some(third) = ui.find(Role::Label, "Third") {
                assert!(third.rect().y - current >= 37.);
            }
            save(&ui, frame);
            if std::env::var_os("LIVETRANS_UI_EVIDENCE").is_some() {
                eprintln!(
                    "overlay frame={frame:02} y={current:.2} step={:.2}",
                    previous - current
                );
            }
            previous = current;
            ui.advance(ms(16));
        }
        assert!((start - previous - 131.4).abs() < 1.);
        assert!(!ui.frame().repaint);
        assert_eq!(ui.app.prefs.size, 30);
    }

    #[test]
    fn overlay_glide_retargets_without_overshoot_or_restarting_at_zero_speed() {
        let initial = Glide::new(ms(0), 94.2, 0., 30);
        let (left, velocity) = initial.sample(ms(75));
        let next = Glide::new(ms(75), left + 37.2, velocity, 30);
        assert!((next.sample(ms(75)).1 - velocity).abs() < 0.01);
        for distance in [4., 37.2, 130., 500., -37.2] {
            let glide = Glide::new(ms(75), distance, velocity, 30);
            let mut last = distance;
            for t in 75..=375 {
                let (shift, _) = glide.sample(ms(t));
                assert!(shift.abs() <= last.abs() + 0.001 && shift * distance >= 0.);
                last = shift;
            }
            assert_eq!(last, 0.);
        }
    }

    #[test]
    fn overlay_keeps_previous_lines_when_a_tall_translation_arrives_and_yields_to_wheel() {
        let mut app = ProbeApp::new();
        app.clear_captions();
        app.render_overlay = true;
        app.prefs.width = 300;
        app.prefs.size = 42;
        app.prefs.mode = CaptionMode::Translation;
        app.prefs.height =
            crate::CaptionWindowMetrics::new(42, CaptionMode::Translation).height_for_rows(4);
        for id in ["一", "二", "三", "四"] {
            app.live_captions.final_result(&row(id, "Short", id));
        }
        app.live_captions.publish();
        let (w, h) = overlay_size(&app.prefs);
        let mut ui = Harness::with(
            Setup::new().size(w, h).scale(1.5).fonts(embedded_fonts()),
            app,
        );
        ui.frame();
        let before = ui.find(Role::Label, "一").unwrap().rect().y;
        ui.app.live_captions.final_result(&row("五", "Long", "下一句特别长，字幕必须连续向上移动，才能显示每行具体内容。请大家继续查看后面的详细内容。"));
        ui.app.live_captions.publish();
        ui.frame();
        assert!(
            (ui.find(Role::Label, "一")
                .expect("first line dropped before moving")
                .rect()
                .y
                - before)
                .abs()
                < 0.1
        );
        ui.advance(ms(80));
        let y = ui.find(Role::Label, "四").unwrap().rect().y;
        ui.scroll_at((120., 120.), 0., -20.);
        assert!(!ui.app.overlay_stream.following);
        ui.advance(ms(400));
        assert!((ui.find(Role::Label, "四").unwrap().rect().y - y - 20.).abs() < 0.1);
        assert_eq!(ui.app.prefs.size, 42);
    }

    #[test]
    fn overlay_translation_slot_keeps_english_at_same_position() {
        let mut app = ProbeApp::new();
        app.clear_captions();
        app.render_overlay = true;
        app.prefs.width = 780;
        app.prefs.mode = CaptionMode::Both;
        for idx in 1..=3 {
            app.live_captions.final_result(&row(
                &idx.to_string(),
                "We can move on.",
                "我们可以继续了",
            ));
        }
        let mut draft = row("4", "However we still need to check the report", "");
        app.live_captions.partial(Some(&draft));
        app.live_captions.publish();
        let (w, h) = overlay_size(&app.prefs);
        let mut ui = Harness::with(
            Setup::new().size(w, h).scale(1.25).fonts(embedded_fonts()),
            app,
        );
        ui.frame();
        let before = ui.find(Role::Label, &draft.text).unwrap().rect().y;
        let offset = ui.app.overlay_stream.offset;
        let save = |ui: &Harness<ProbeApp>, name: &str| {
            if let Some(dir) = std::env::var_os("LIVETRANS_UI_EVIDENCE") {
                save_png(
                    &std::path::PathBuf::from(dir).join(name),
                    ui.snapshot(),
                    true,
                )
                .unwrap();
            }
        };
        save(&ui, "pending.png");
        draft.translation = "不过，我们还需要核对报告".into();
        draft.translation_status = TranslationStatus::Translated;
        ui.app.live_captions.partial(Some(&draft));
        ui.app.live_captions.publish();
        ui.frame();
        assert!((ui.app.overlay_stream.offset - offset).abs() < 0.1);
        assert!((ui.find(Role::Label, &draft.text).unwrap().rect().y - before).abs() < 0.1);
        assert!(ui.find(Role::Label, &draft.translation).is_some());
        save(&ui, "translated.png");
    }
}
