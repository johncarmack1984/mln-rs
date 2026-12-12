//! Display-vsync pacing state machines built on [`FramePacer`](super::FramePacer).
//!
//! Two callers share display pacing:
//! - [`PacingController`] drives callback-based sessions across consecutive
//!   display refreshes (`Idle` → `FollowUp` → `Credit`), keeping one follow-up
//!   refresh armed after each paced frame and holding an unused follow-up
//!   refresh as a one-refresh credit when host UI and the pacer share a vsync.
//! - [`FrameGate`] gates a polling render loop on either a [`RefreshSource`]
//!   (with a bounded [`REFRESH_TIMEOUT`] fallback when a display stops
//!   refreshing) or a fixed frame interval when no display pacer is available.

use std::time::Duration;

use mln_style::time::Instant;

/// How long [`FrameGate`] waits for a display refresh before starting a frame
/// anyway (for example, when a display sleeps and stops delivering vsyncs).
pub const REFRESH_TIMEOUT: Duration = Duration::from_millis(100);

/// Where a callback-driven paced session stands across consecutive display
/// refreshes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum PacingPhase {
    #[default]
    Idle,
    FollowUp,
    Credit,
}

/// Callback-driven display-vsync pacing controller.
///
/// After demanding a frame on a refresh, the controller stays in `FollowUp`
/// and asks the pacer for one follow-up refresh. If that refresh arrives
/// before the host's next update lands (as when host UI and the pacer share a
/// display vsync), the controller holds that refresh's unused slot as `Credit`
/// and schedules one final refresh. When the next redraw sees
/// [`has_credit`](Self::has_credit), the caller spends the credit immediately
/// with [`note_demanded`](Self::note_demanded) instead of waiting for the
/// following refresh; if no update arrives before the final refresh, the
/// credit expires back to `Idle` and the pacer sleeps.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PacingController {
    phase: PacingPhase,
}

impl PacingController {
    #[must_use]
    pub const fn new() -> Self {
        Self { phase: PacingPhase::Idle }
    }

    /// Whether the controller currently holds an unspent refresh credit.
    #[must_use]
    pub const fn has_credit(self) -> bool {
        matches!(self.phase, PacingPhase::Credit)
    }

    /// Drops any follow-up or refresh credit so the next update waits for its
    /// own refresh.
    pub fn clear(&mut self) {
        self.phase = PacingPhase::Idle;
    }

    /// Drops an unspent refresh credit without cancelling an already-scheduled
    /// follow-up refresh.
    pub fn clear_credit(&mut self) {
        if self.phase == PacingPhase::Credit {
            self.phase = PacingPhase::Idle;
        }
    }

    /// Records that a paced demand was successfully queued (either on a display
    /// refresh or by spending a held credit), moving the controller to
    /// `FollowUp` so the caller requests one follow-up refresh.
    pub fn note_demanded(&mut self) {
        self.phase = PacingPhase::FollowUp;
    }

    /// Advances the controller when a scheduled display refresh fires while no
    /// redraw is pending (or no target is attached). Returns `true` when the
    /// controller moved from `FollowUp` to `Credit` and the caller should
    /// request one final follow-up refresh; returns `false` when the pacer may
    /// sleep (`Idle`).
    pub fn note_quiet_refresh(&mut self, has_target: bool) -> bool {
        match self.phase {
            PacingPhase::FollowUp if has_target => {
                self.phase = PacingPhase::Credit;
                true
            }
            PacingPhase::FollowUp | PacingPhase::Credit | PacingPhase::Idle => {
                self.phase = PacingPhase::Idle;
                false
            }
        }
    }
}

/// Display refresh signaling for [`FrameGate`].
pub trait RefreshSource {
    /// Requests the display's next refresh.
    fn request(&self);

    /// Returns whether the display refreshed since the last call, clearing the
    /// flag.
    fn take(&self) -> bool;
}

/// Whether a frame due in a polling render loop can start.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GateReady {
    Now,
    /// Wait until the display refreshes or this instant arrives.
    Wait(Instant),
}

/// Polling display-vsync / interval gate for a render loop.
///
/// With a [`RefreshSource`], starts each due frame on the refresh it requested
/// (or after [`REFRESH_TIMEOUT`] if the display stops refreshing). Without
/// one, spaces frames at least `interval` apart.
pub struct FrameGate<R> {
    refreshes: Option<R>,
    interval: Duration,
    next_frame_at: Instant,
    requested: Option<Instant>,
}

impl<R: RefreshSource> FrameGate<R> {
    #[must_use]
    pub fn new(refreshes: Option<R>, interval: Duration, now: Instant) -> Self {
        Self { refreshes, interval, next_frame_at: now, requested: None }
    }

    /// Whether a frame due at `now` can start.
    pub fn ready(&mut self, now: Instant) -> GateReady {
        let Some(refreshes) = &self.refreshes else {
            if now < self.next_frame_at {
                return GateReady::Wait(self.next_frame_at);
            }
            self.next_frame_at = now + self.interval;
            return GateReady::Now;
        };
        let requested = *self.requested.get_or_insert_with(|| {
            // A refresh that came before the frame asked, for an earlier
            // frame that started without it, is stale.
            refreshes.take();
            refreshes.request();
            now
        });
        let late = requested + REFRESH_TIMEOUT;
        if refreshes.take() || now >= late {
            self.requested = None;
            return GateReady::Now;
        }
        GateReady::Wait(late)
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::*;

    #[test]
    fn pacing_controller_spends_credit_once_then_sleeps() {
        let mut ctrl = PacingController::new();
        assert!(!ctrl.has_credit());
        ctrl.note_demanded();
        // Follow-up refresh arrives before next update -> enters Credit.
        assert!(ctrl.note_quiet_refresh(true));
        assert!(ctrl.has_credit());
        // Next redraw spends the credit immediately.
        ctrl.note_demanded();
        assert!(!ctrl.has_credit());
        // Another quiet follow-up enters Credit, then final refresh expires to Idle.
        assert!(ctrl.note_quiet_refresh(true));
        assert!(!ctrl.note_quiet_refresh(true));
        assert!(!ctrl.has_credit());
    }

    #[test]
    fn pacing_controller_clear_credit_preserves_follow_up() {
        let mut ctrl = PacingController::new();
        ctrl.note_demanded();
        ctrl.clear_credit();
        assert!(ctrl.note_quiet_refresh(true));
        ctrl.clear_credit();
        assert!(!ctrl.has_credit());
    }

    #[derive(Default)]
    struct FakeRefreshes {
        refreshed: Cell<bool>,
        requests: Cell<u32>,
    }

    impl RefreshSource for &FakeRefreshes {
        fn request(&self) {
            self.requests.set(self.requests.get() + 1);
        }

        fn take(&self) -> bool {
            self.refreshed.replace(false)
        }
    }

    const MS: Duration = Duration::from_millis(1);

    #[test]
    fn frame_gate_starts_at_requested_refresh() {
        let display = FakeRefreshes::default();
        let start = Instant::now();
        let mut gate = FrameGate::new(Some(&display), 16 * MS, start);
        assert_eq!(gate.ready(start), GateReady::Wait(start + REFRESH_TIMEOUT));
        assert_eq!(display.requests.get(), 1);
        assert_eq!(gate.ready(start + 2 * MS), GateReady::Wait(start + REFRESH_TIMEOUT));
        assert_eq!(display.requests.get(), 1);
        display.refreshed.set(true);
        assert_eq!(gate.ready(start + 8 * MS), GateReady::Now);
    }

    #[test]
    fn frame_gate_discards_stale_refresh_and_handles_timeout() {
        let display = FakeRefreshes::default();
        let start = Instant::now();
        let mut gate = FrameGate::new(Some(&display), 16 * MS, start);
        display.refreshed.set(true);
        assert_eq!(gate.ready(start), GateReady::Wait(start + REFRESH_TIMEOUT));
        assert_eq!(gate.ready(start + REFRESH_TIMEOUT), GateReady::Now);
        display.refreshed.set(true);
        let later = start + 10 * REFRESH_TIMEOUT;
        assert_eq!(gate.ready(later), GateReady::Wait(later + REFRESH_TIMEOUT));
        assert_eq!(display.requests.get(), 2);
    }

    #[test]
    fn frame_gate_without_refreshes_spaces_by_interval() {
        let start = Instant::now();
        let mut gate = FrameGate::<&FakeRefreshes>::new(None, 16 * MS, start);
        assert_eq!(gate.ready(start), GateReady::Now);
        assert_eq!(gate.ready(start + 5 * MS), GateReady::Wait(start + 16 * MS));
        assert_eq!(gate.ready(start + 16 * MS), GateReady::Now);
    }
}
