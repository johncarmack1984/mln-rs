//! Terrain clearance, center clamping, altitude easing, and rest-on-ground rules.

use std::sync::Arc;

use glam::DVec3;
use mln_style::geo::WrapMode;
use mln_style::time::Instant;

use super::motion::{AnchorHold, Track, anchored_end};
use super::{CameraFields, Transform};
use crate::camera::view::Pose;
use crate::camera::{Elevation, TransformState, View};
use crate::map::events::CameraChangeSource;

const MAX_EYE_RAISES: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Heights {
    Drawn,
    Clearance,
}

#[derive(Clone, Debug)]
pub(crate) struct TerrainGround {
    pub(crate) elevation: Option<Arc<dyn Elevation>>,
    pub(crate) clamped: bool,
}

impl Transform {
    pub(crate) fn set_terrain(&mut self, terrain: Option<TerrainGround>) {
        let clamped = self.clamped();
        let goes = self.terrain.is_some() && terrain.is_none();
        self.terrain = terrain;
        if goes {
            self.gesture.altitude = None;
            self.state.restore_desired();
            self.leave_ground();
            if clamped {
                self.go_to_sea_level();
            }
        }
    }

    fn leave_ground(&mut self) -> bool {
        let fit = self.view().terrain_min_elevation().is_some();
        if fit {
            self.state.set_terrain_min_elevation(None);
        }
        fit
    }

    fn go_to_sea_level(&mut self) {
        if self.view().center_altitude() != 0.0 {
            self.state.set_center_altitude(0.0);
        }
    }

    fn fit_planes(&mut self, elevation: &dyn Elevation) {
        let min_elevation = Some(lowest_ground(self.view(), elevation));
        if min_elevation != self.view().terrain_min_elevation() {
            self.state.set_terrain_min_elevation(min_elevation);
        }
    }

    /// Updates near/far planes and keeps a resting or gesturing camera clear of terrain.
    pub(crate) fn follow_terrain(&mut self) -> bool {
        let Some(TerrainGround { elevation, clamped }) = &self.terrain else { return false };
        let (elevation, clamped) = (elevation.clone(), *clamped);
        let before = self.state.revision();
        match &elevation {
            Some(e) => self.fit_planes(&**e),
            None if self.leave_ground() && clamped => self.go_to_sea_level(),
            None => {}
        }
        let at_rest = !self.is_camera_moving() && !self.in_transition();
        if self.gesture_holds_altitude() {
            self.lift(elevation.as_deref());
        } else if at_rest {
            self.place_at_rest(elevation.as_deref(), clamped);
        }
        self.state.revision() != before
    }

    fn place_at_rest(&mut self, elevation: Option<&dyn Elevation>, clamped: bool) {
        let ground = elevation.filter(|_| clamped);
        let mut trial = self.state.terrain_trial().and_then(|mut state| {
            Self::stand(&mut state, ground);
            clearance_known_under(state.view(), elevation).then_some(state)
        });
        let state = trial.as_mut().unwrap_or_else(|| {
            Self::stand(&mut self.state, ground);
            &mut self.state
        });
        for _ in 0..MAX_EYE_RAISES {
            Self::raise_clear_of_ground(state, elevation, Heights::Clearance);
            if !Self::stand(state, ground) {
                break;
            }
        }
        if let Some(trial) = trial {
            self.state.display_trial(trial);
        }
    }

    pub(super) fn clamped(&self) -> bool {
        self.terrain.as_ref().is_some_and(|t| t.clamped)
    }

    pub(super) fn gesture_holds_altitude(&self) -> bool {
        self.gesture.is_active() || (self.gesture.is_gliding() && !self.tracks.iter().any(Track::is_command))
    }

    pub(super) fn stand_on_ground(&mut self) -> bool {
        let Some(TerrainGround { elevation: Some(ground), .. }) = &self.terrain else { return false };
        Self::stand(&mut self.state, Some(&**ground))
    }

    fn stand(state: &mut TransformState, ground: Option<&dyn Elevation>) -> bool {
        let view = state.view();
        let altitude =
            ground.and_then(|g| g.ground_at(view.center(WrapMode::Wrapped))).filter(|&h| h != view.center_altitude());
        if let Some(alt) = altitude {
            state.set_center_altitude(alt);
        }
        altitude.is_some()
    }

    pub(super) fn plan_altitude(
        &mut self,
        pose: &mut Pose,
        now: Option<Instant>,
        submission: Option<(CameraChangeSource, Option<AnchorHold>)>,
    ) -> bool {
        let before = std::mem::replace(&mut self.last_frame, now);
        let Some(TerrainGround { elevation: Some(ground), clamped: true }) = &self.terrain else { return false };
        if self.gesture_holds_altitude() {
            return false;
        }
        let (end, share, reached, lands) = if let Some((source, anchor)) = submission {
            if source != CameraChangeSource::Command {
                return false;
            }
            let end = match anchor {
                Some(hold) => anchored_end(&self.state, *pose, hold, &**ground),
                None => pose.center(self.view().world()).wrapped(),
            };
            (end, 1.0, 0.0, true)
        } else {
            // The center owner picks the destination. The longest remaining
            // command sets the pace, including across an overlapping jump.
            let commands = || self.tracks.iter().filter(|t| t.is_command());
            let Some(pacing) = commands().max_by_key(|t| t.remaining(now)) else { return false };
            let end = match commands().find(|t| t.fields.contains(CameraFields::CENTER)) {
                Some(owner) => owner.end_center(&self.state, pose, &**ground),
                None => self.view().center(WrapMode::Wrapped),
            };
            let share = pacing.share(now).clamp(0.0, 1.0);
            let reached = before.map_or(0.0, |b| pacing.share(Some(b)).clamp(0.0, 1.0).min(share));
            (end, share, reached, pacing.remaining(now).is_zero())
        };
        let Some(target) = ground.ground_at(end) else { return false };
        let altitude = self.view().center_altitude();
        pose.center_altitude = if lands || reached == 1.0 {
            target
        } else {
            altitude + (target - altitude) * (share - reached) / (1.0 - reached)
        };
        lands
    }

    pub(super) fn come_to_rest(&mut self) -> bool {
        let Some(TerrainGround { elevation: Some(ground), clamped: true }) = &self.terrain else { return false };
        let view = self.view();
        let off = ground.ground_at(view.center(WrapMode::Wrapped)).is_some_and(|h| h != view.center_altitude());
        if !off || self.gesture.in_progress() || !self.tracks.is_empty() {
            return false;
        }
        let ground = Arc::clone(ground);
        let center = view.padding().center_in(view.size());
        if let Some(hit) = view.ground_at_pixel(&center, &*ground) {
            let _ = self.state.recenter_on(&hit);
        }
        self.stand_on_ground();
        true
    }

    pub(super) fn keep_clear_of_ground(&mut self) {
        let Some(terrain) = &self.terrain else { return };
        let elevation = terrain.elevation.clone();
        if let Some(e) = &elevation {
            self.fit_planes(&**e);
        }
        if self.gesture_holds_altitude() {
            self.lift(elevation.as_deref());
            return;
        }
        self.gesture.altitude = None;
        Self::raise_clear_of_ground(&mut self.state, elevation.as_deref(), Heights::Drawn);
    }

    fn raise_clear_of_ground(state: &mut TransformState, elevation: Option<&dyn Elevation>, heights: Heights) {
        for _ in 0..MAX_EYE_RAISES {
            let view = state.view();
            let shortfall = eye_shortfall(view, elevation, heights);
            if !(shortfall > view.meters_per_pixel() / 1000.0 && state.raise_eye(shortfall)) {
                return;
            }
        }
    }

    fn lift(&mut self, elevation: Option<&dyn Elevation>) {
        let mut altitude = *self.gesture.altitude.get_or_insert(self.view().center_altitude());
        for raise in 0..=MAX_EYE_RAISES {
            if self.view().center_altitude() != altitude {
                self.state.set_center_altitude(altitude);
            }
            let shortfall = eye_shortfall(self.view(), elevation, Heights::Drawn);
            if !(shortfall > 0.0 && raise < MAX_EYE_RAISES) {
                return;
            }
            altitude += shortfall;
        }
    }
}

pub(crate) fn lowest_ground(view: &View, elevation: &dyn Elevation) -> f64 {
    elevation.min_at(view.center(WrapMode::Wrapped)).unwrap_or(0.0)
}

fn clearance_known_under(view: &View, elevation: Option<&dyn Elevation>) -> bool {
    let Some(e) = elevation else { return true };
    let known = |pt: DVec3| e.clearance_at(pt.truncate()).is_some();
    known(view.eye_position()) && view.near_plane_points().into_iter().all(known)
}

fn eye_shortfall(view: &View, elevation: Option<&dyn Elevation>, heights: Heights) -> f64 {
    let eye = view.eye_position();
    let sample = |e: &dyn Elevation, w: glam::DVec2| match heights {
        Heights::Drawn => e.surface_at(w),
        Heights::Clearance => e.clearance_at(w),
    };
    let above = |pt: DVec3| elevation.and_then(|e| sample(e, pt.truncate())).map(|h| h - pt.z);
    let mut shortfall = above(eye).unwrap_or(-eye.z);
    if elevation.is_some() {
        for pt in view.near_plane_points() {
            shortfall = above(pt).map_or(shortfall, |a| shortfall.max(a));
        }
    }
    shortfall
}
