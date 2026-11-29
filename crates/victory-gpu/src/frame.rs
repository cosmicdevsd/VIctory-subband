//! Frame pacing: the title sets a frame interval and waits for each frame
//! to begin. Ours is a clock started by the first interval set, ticking
//! once per interval; the token is the frame number. Each event kind
//! (origin, vblank, flip) happens once per tick, so two waits for the same
//! kind never end on the same tick: the title polls the origin
//! with "token on time-out" (starting its next frame at once) and is paced
//! by a blocking wait for the flip before each present.
//!
//! The title asks for 30 Hz, and that flip wait holds every faster frame
//! back to the interval, so the clock's interval is the frame rate.
//! `VICTORY_FRAME_INTERVAL_US=<microseconds>` (read once; unset leaves the
//! title's interval) is the interval the clock ticks by instead: 16667 is
//! 60 fps, 8333 is 120, and a small value such as 1000 is no cap, because a
//! frame that already took longer than a tick does not sleep.
//! With `VICTORY_FRAME_TIMING=1`, the loader also adjusts the title's own
//! timers. Flip waits then pace successive rendered frames, with the
//! title's 30 Hz as a floor on the interval while a Bink movie plays.
//!
//! shortcut: event offsets are ignored (every event is at the tick); tie
//! the clock to presentation if a title paces by them.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use crate::object::{HRESULT, S_FALSE, S_OK, This};

/// What a wait returns when its time is up first.
const TIMEOUT: HRESULT = S_FALSE;
/// The frame-origin event: the one that starts frames and makes tokens.
const ORIGIN: u32 = 0;
const FLIP: u32 = 2;
/// Make the frame's token even if the wait times out (the title starts the
/// frame early).
const TOKEN_ON_TIMEOUT: u32 = 2;
const SIXTIETH: Duration = Duration::from_micros(16_667);
const THIRTIETH: Duration = Duration::from_micros(33_333);

struct Clock {
    start: Instant,
    interval: Duration,
    title_interval: Duration,
    /// The tick number at `start` (ticks go on across interval changes).
    first: u64,
}

static CLOCK: Mutex<Option<Clock>> = Mutex::new(None);
static FRAME: AtomicU64 = AtomicU64::new(0);
static MOVIES: AtomicU64 = AtomicU64::new(0);
static LAST_FLIP: Mutex<Option<Instant>> = Mutex::new(None);
/// The frame token is one counter for the process. A frame wait and a test
/// that keeps a bake until the next frame both move it, so they take this:
/// a wait landing between the keep and its "not due yet" check would make
/// the keep due in the middle of that test.
#[cfg(test)]
pub(crate) static TEST_LOCK: Mutex<()> = Mutex::new(());

fn clock() -> std::sync::MutexGuard<'static, Option<Clock>> {
    CLOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// Microseconds the title asked for. `0` is a sixtieth, what a title
/// passes when it leaves the interval unset.
fn asked_us(length: u32) -> u64 {
    match length {
        0 => 16_667,
        us => u64::from(us),
    }
}

/// `VICTORY_FRAME_INTERVAL_US`. `None` when unset, blank or not a number:
/// the clock then keeps the title's interval. Zero is a number (no wait
/// between ticks, once the clock's one-nanosecond floor is applied).
fn parse_interval_us(value: Option<&str>) -> Option<u64> {
    value?.trim().parse().ok()
}

/// The switch, read once. The rate is a property of the run: a later change
/// of the variable must not move a clock that has already started.
fn override_us() -> Option<u64> {
    static US: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *US.get_or_init(|| parse_interval_us(std::env::var("VICTORY_FRAME_INTERVAL_US").ok().as_deref()))
}

/// The override that also needs the title's simulation and limiter patched
/// before its code can run. The legacy clock-only override is still available.
pub fn protected_interval_us() -> Option<u64> {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *ON.get_or_init(|| std::env::var_os("VICTORY_FRAME_TIMING").is_some_and(|v| v == "1")) {
        override_us()
    } else {
        None
    }
}

/// One more or one fewer non-looping Bink player. The caller pairs the
/// first playback call for a handle with its close.
pub fn bink_movie(playing: bool) {
    if playing {
        MOVIES.fetch_add(1, Ordering::Relaxed);
    } else {
        MOVIES.fetch_sub(1, Ordering::Relaxed);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pacing {
    Title,
    Override,
    Video,
}

fn pacing(title: Duration, over: Option<u64>, protected: bool, movie: bool) -> (Duration, Pacing) {
    let Some(us) = over else {
        return (title, Pacing::Title);
    };
    let interval = if protected && us <= 1_000 { Duration::ZERO } else { Duration::from_micros(us) };
    let video = title.max(THIRTIETH);
    if protected && movie && interval < video {
        (video, Pacing::Video)
    } else {
        (interval, Pacing::Override)
    }
}

#[cfg(windows)]
pub(crate) fn bink_playing() -> bool {
    protected_interval_us().is_some() && MOVIES.load(Ordering::Relaxed) != 0
}

fn current_pacing() -> (Duration, Pacing) {
    let title = clock().as_ref().map_or(SIXTIETH, |c| c.title_interval);
    pacing(title, override_us(), protected_interval_us().is_some(), MOVIES.load(Ordering::Relaxed) != 0)
}

/// The interval and its source for the frame-rate line.
#[cfg(windows)]
pub(crate) fn pacing_status() -> (u64, &'static str) {
    let (interval, source) = current_pacing();
    let reason = match source {
        Pacing::Title => "title",
        Pacing::Override => "override",
        Pacing::Video => "held for video",
    };
    (interval.as_micros() as u64, reason)
}

/// A late frame is ready now. Spacing from the last flip keeps the next
/// fast frame from spending the lateness as credit for a shorter interval.
fn flip_delay(interval: Duration, elapsed: Option<Duration>) -> Duration {
    interval.saturating_sub(elapsed.unwrap_or_default())
}

fn wait_for_rendered_flip(limit: Duration) -> (HRESULT, Duration) {
    let mut last = LAST_FLIP.lock().unwrap_or_else(|e| e.into_inner());
    let interval = current_pacing().0;
    let elapsed = last.map(|at| at.elapsed());
    let delay = flip_delay(interval, elapsed);
    let sleep = delay.min(limit);
    if !sleep.is_zero() {
        std::thread::sleep(sleep);
    }
    if delay > limit {
        (TIMEOUT, sleep)
    } else {
        *last = Some(Instant::now());
        (S_OK, sleep)
    }
}

/// The next tick after `elapsed_ns` and after `last` (an event happens once
/// per tick), and how long until it. Split out of `next_tick` so the
/// override's pacing can be checked without sleeping a frame.
fn tick_after(first: u64, elapsed_ns: u128, interval_ns: u128, last: u64) -> (u64, Duration) {
    let interval = interval_ns.max(1);
    let tick = (first + (elapsed_ns / interval + 1) as u64).max(last + 1);
    let at = u128::from(tick - first) * interval;
    (tick, Duration::from_nanos(at.saturating_sub(elapsed_ns) as u64))
}

/// Device method: a frame every `length` microseconds. The period is how
/// many intervals a frame may take to reach the display (pipeline depth),
/// not part of the rate. `VICTORY_FRAME_INTERVAL_US`, when set, is that
/// interval instead: the title asks for 30 Hz and paces on the flip wait.
pub(crate) extern "system" fn set_interval(
    _: This,
    _output: This,
    length: u32,
    _period: u32,
    _flags: u32,
) -> HRESULT {
    let title = asked_us(length);
    let over = override_us();
    let us = over.unwrap_or(title);
    if let Some(interval_us) = over {
        // Once: the title sets its interval again when the mode changes,
        // and the override has not.
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::info!(
                title_us = title,
                interval_us,
                "frame interval overridden (VICTORY_FRAME_INTERVAL_US)"
            );
        });
    }
    let interval = Duration::from_micros(us);
    tracing::info!(?interval, "frame interval");
    // A new interval starts from now, after the last tick handed out.
    let first = LAST
        .iter()
        .map(|t| t.load(Ordering::Relaxed))
        .max()
        .unwrap_or(0);
    *clock() = Some(Clock {
        start: Instant::now(),
        interval,
        title_interval: Duration::from_micros(title),
        first,
    });
    S_OK
}

/// Device method: events are scheduled at every tick.
pub(crate) extern "system" fn schedule(
    _: This,
    _kind: u32,
    _offset: u32,
    _list: *const u8,
    _flags: u32,
) -> HRESULT {
    S_OK
}

/// Frames begun so far (frame waits that ended).
pub(crate) fn current() -> u64 {
    FRAME.load(Ordering::Relaxed)
}

/// For tests of what is done once a frame.
#[cfg(test)]
pub(crate) fn test_advance() {
    FRAME.fetch_add(1, Ordering::Relaxed);
}

/// Per event kind (origin, vblank, flip and later kinds): the last tick a
/// wait for it ended on.
static LAST: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

fn last(kind: u32) -> &'static AtomicU64 {
    &LAST[(kind as usize).min(LAST.len() - 1)]
}

/// The next tick after now and after the last one a wait for `kind` ended
/// on (an event happens once per tick: a wait woken a little early must not
/// let the next one end on the same tick), and how long until it.
fn next_tick(kind: u32) -> (u64, Duration) {
    let mut clock = clock();
    let c = clock.get_or_insert_with(|| Clock {
        start: Instant::now(),
        // A wait before the title sets an interval. The switch still wins:
        // otherwise that first tick would be a sixtieth.
        interval: override_us().map_or(SIXTIETH, Duration::from_micros),
        title_interval: SIXTIETH,
        first: 0,
    });
    tick_after(
        c.first,
        c.start.elapsed().as_nanos(),
        c.interval.as_nanos(),
        last(kind).load(Ordering::Relaxed),
    )
}

/// Device method: blocks until the next tick (or the time-out); an origin
/// wait then hands out the new frame's token. Other events keep the token
/// the title passes. Ticks are absolute (start plus whole intervals), so
/// lateness never accumulates.
pub(crate) extern "system" fn wait(
    _: This,
    kind: u32,
    timeout_ms: u32,
    _list: *const u8,
    flags: u32,
    token: *mut u64,
) -> HRESULT {
    if kind == FLIP && protected_interval_us().is_some() {
        let _called = crate::timeline::span("the title's frame wait");
        let (hr, delay) = wait_for_rendered_flip(Duration::from_millis(u64::from(timeout_ms)));
        pace_wait(delay);
        #[cfg(feature = "diagnostics")]
        tracing::debug!(kind, timeout_ms, flags, hr, wait_us = delay.as_micros() as u64, frame = current(), "rendered flip wait");
        return hr;
    }
    let origin = kind == ORIGIN;
    let (mut tick, mut wait) = next_tick(kind);
    let limit = Duration::from_millis(u64::from(timeout_ms));
    // A blocking wait for an event that has happened since the last wait
    // for it ended (a frame took longer than a tick) ends at once, on the
    // tick that passed: sleeping on to the next one cost 17 ms of every
    // 730 ms frame (run 58: "2.0 frame waits sleeping 16.8 ms"). Polls (a
    // time-out shorter than a tick) answer as before.
    // `VICTORY_LATE_WAITS=1` sleeps to the next tick, as before.
    static SLEEP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*SLEEP.get_or_init(|| std::env::var_os("VICTORY_LATE_WAITS").is_some_and(|v| v == "1"))
        && limit >= wait
        && tick > last(kind).load(Ordering::Relaxed) + 1
    {
        tick -= 1;
        wait = Duration::ZERO;
    }
    let _called = crate::timeline::span("the title's frame wait");
    let hr = if wait > limit {
        std::thread::sleep(limit);
        TIMEOUT
    } else {
        std::thread::sleep(wait);
        last(kind).fetch_max(tick, Ordering::Relaxed);
        S_OK
    };
    pace_wait(wait.min(limit));
    // A frame begun on a time-out takes no tick: its flip still does.
    if origin && (hr == S_OK || flags & TOKEN_ON_TIMEOUT != 0) {
        // Tokens count frames (consecutive), not ticks.
        let frame = FRAME.fetch_add(1, Ordering::Relaxed) + 1;
        // Reflex (`VICTORY_REFLEX`, or frame generation's markers): the
        // frame's sleep and simulation start, after our own clock's wait;
        // nothing without the switches.
        #[cfg(windows)]
        crate::streamline::frame_begins(frame);
        if !token.is_null() {
            // SAFETY: checked non-null; the title passes its token.
            unsafe { token.write(frame) };
        }
    }
    #[cfg(feature = "diagnostics")]
    tracing::debug!(
        kind,
        timeout_ms,
        flags,
        hr,
        tick,
        wait_us = wait.as_micros() as u64,
        frame = current(),
        "frame wait"
    );
    hr
}

fn pace_wait(_delay: Duration) {
    #[cfg(all(windows, feature = "diagnostics"))]
    {
        use crate::copystat::{C, add};
        add(C::PaceWaits, 1);
        add(C::PaceUs, _delay.as_micros() as u64);
    }
}

/// Device method: no statistics are kept, so none are returned.
pub(crate) extern "system" fn statistics(
    _: This,
    _token: u64,
    _kinds: u32,
    count: *mut u32,
    _out: *mut u8,
) -> HRESULT {
    if !count.is_null() {
        // SAFETY: checked non-null.
        unsafe { count.write(0) };
    }
    S_OK
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn waits_end_on_ticks_and_count_frames() {
        // Shares the frame counter with the bake-keep test (`TEST_LOCK`).
        let _hold = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let null = std::ptr::null();
        assert_eq!(set_interval(null, null, 2_000, 1, 0), S_OK);
        let mut first = 0;
        assert_eq!(wait(null, 0, 1_000, std::ptr::null(), 0, &mut first), S_OK);
        let before = Instant::now();
        let mut second = 0;
        assert_eq!(wait(null, 0, 1_000, std::ptr::null(), 0, &mut second), S_OK);
        assert!(second > first);
        // At the tick, not at the time-out (a busy PC may wake it late).
        assert!(before.elapsed() <= Duration::from_millis(500));
        assert_eq!(wait(null, 0, 0, std::ptr::null(), 0, &mut second), TIMEOUT);
        // Tokens count frames, a frame started early on a time-out too.
        let mut early = 0;
        let flags = TOKEN_ON_TIMEOUT;
        assert_eq!(
            wait(null, 0, 0, std::ptr::null(), flags, &mut early),
            TIMEOUT
        );
        let mut next = 0;
        assert_eq!(wait(null, 0, 1_000, std::ptr::null(), 0, &mut next), S_OK);
        assert!(early == second + 1 && next == early + 1);
        assert!(LAST[0].load(Ordering::Relaxed) >= 2);

        // The title's loop (the clock is global, so in the same test): an
        // origin poll that times out (and starts the frame), then a
        // blocking flip wait. Each flip takes its own tick.
        // (The ticks are far apart, and it may take a few tries: a busy PC
        // wakes a wait tens of milliseconds late at times.)
        assert_eq!(set_interval(null, null, 60_000, 3, 0), S_OK);
        let mut token = 0;
        let mut four = || -> Vec<u64> {
            (0..4)
                .map(|_| {
                    let _ = wait(null, 0, 0, std::ptr::null(), TOKEN_ON_TIMEOUT, &mut token);
                    assert_eq!(
                        wait(null, FLIP, u32::MAX, std::ptr::null(), 0, &mut token),
                        S_OK
                    );
                    LAST[2].load(Ordering::Relaxed)
                })
                .collect()
        };
        let mut flips = four();
        for _ in 0..10 {
            if flips.windows(2).all(|w| w[1] == w[0] + 1) {
                break;
            }
            flips = four();
        }
        assert!(flips.windows(2).all(|w| w[1] == w[0] + 1), "{flips:?}");
        // Even when a flip wait begins on the tick another just ended on.
        let (tick, _) = next_tick(FLIP);
        assert!(tick > flips[3]);
    }

    #[test]
    fn frame_interval_override_parses_microseconds() {
        assert_eq!(parse_interval_us(None), None);
        assert_eq!(parse_interval_us(Some("")), None);
        assert_eq!(parse_interval_us(Some("  ")), None);
        assert_eq!(parse_interval_us(Some("no")), None);
        // The rates the switch is for, and a blank around them.
        assert_eq!(parse_interval_us(Some("16667")), Some(16_667));
        assert_eq!(parse_interval_us(Some("8333")), Some(8_333));
        assert_eq!(parse_interval_us(Some("  1000\n")), Some(1_000));
        assert_eq!(parse_interval_us(Some("0")), Some(0));
    }

    #[test]
    fn override_interval_is_what_the_clock_ticks_by() {
        // What the title asks (30 Hz, and the unset length, a sixtieth).
        assert_eq!(asked_us(33_333), 33_333);
        assert_eq!(asked_us(0), 16_667);
        let pace = |set: Option<&str>, elapsed_us: u128, last: u64| {
            let us = parse_interval_us(set).unwrap_or(asked_us(33_333));
            tick_after(0, elapsed_us * 1_000, Duration::from_micros(us).as_nanos(), last)
        };
        // Unset: nothing changes, a tick is the title's 30 Hz.
        let (tick, wait) = pace(None, 0, 0);
        assert_eq!((tick, wait), (1, Duration::from_micros(33_333)));
        // 20 ms is still inside that first tick, and already the second
        // tick of a 60 Hz override (16667 microseconds).
        assert_eq!(pace(None, 20_000, 0).0, 1);
        let (tick, wait) = pace(Some("16667"), 0, 0);
        assert_eq!((tick, wait), (1, Duration::from_micros(16_667)));
        let (tick, wait) = pace(Some("16667"), 20_000, 0);
        assert_eq!(tick, 2);
        assert_eq!(wait, Duration::from_nanos(2 * 16_667_000 - 20_000_000));
        // 120 Hz, from a clock that has already handed out tick 4.
        let us = parse_interval_us(Some("8333")).unwrap();
        let (tick, wait) = tick_after(4, 0, Duration::from_micros(us).as_nanos(), 4);
        assert_eq!((tick, wait), (5, Duration::from_micros(8_333)));
        // 1000 microseconds does not hold a frame: 5.5 ms in, the next tick is under
        // a millisecond away, while 30 Hz is still on tick 1.
        let (tick, wait) = pace(Some("1000"), 5_500, 0);
        assert_eq!(tick, 6);
        assert!(wait < Duration::from_millis(1));
        assert_eq!(pace(None, 5_500, 0).0, 1);
        // Garbage is unset: the title's interval stands.
        assert_eq!(pace(Some("fast"), 0, 0).1, Duration::from_micros(33_333));
    }

    #[test]
    fn movies_hold_the_interval_only_when_the_override_is_faster() {
        let pace = |us, protected, movie| pacing(THIRTIETH, us, protected, movie);
        assert_eq!(pace(None, true, true), (THIRTIETH, Pacing::Title));
        assert_eq!(pace(Some(1_000), false, true), (Duration::from_millis(1), Pacing::Override));
        assert_eq!(pace(Some(1_000), true, false), (Duration::ZERO, Pacing::Override));
        assert_eq!(pace(Some(0), true, false), (Duration::ZERO, Pacing::Override));
        assert_eq!(pace(Some(8_333), true, true), (THIRTIETH, Pacing::Video));
        assert_eq!(pace(Some(1_000), true, true), (THIRTIETH, Pacing::Video));
        let slow = Duration::from_millis(40);
        assert_eq!(pace(Some(40_000), true, true), (slow, Pacing::Override));
        assert_eq!(pacing(slow, Some(8_333), true, true), (slow, Pacing::Video));
    }

    #[test]
    fn flip_delays_allow_lateness_without_a_burst() {
        let us = Duration::from_micros;
        for interval in [8_333, 16_667, 33_333] {
            assert_eq!(flip_delay(us(interval), None), us(interval));
            assert_eq!(flip_delay(us(interval), Some(us(3_333))), us(interval - 3_333));
            assert_eq!(flip_delay(us(interval), Some(us(interval))), Duration::ZERO);
            assert_eq!(flip_delay(us(interval), Some(us(50_000))), Duration::ZERO);
        }
        assert_eq!(flip_delay(Duration::ZERO, None), Duration::ZERO);
    }
}
