//! Terrain clearance, center clamping, altitude easing, and rest-on-ground rules.

use std::sync::Arc;

use glam::DVec3;
use mln_style::geo::{UnwrappedLatLng, WrapMode};
use mln_style::time::Instant;

use super::motion::{Keyframe, Track};
use super::{CENTER, Transform};
use crate::camera::{Elevation, TransformState, View};

const MAX_EYE_RAISES: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Heights {
    Drawn,
    Clearance,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Asked {
    center: UnwrappedLatLng,
    zoom: f64,
    pitch: f64,
    bearing: f64,
}

impl Asked {
    fn of(view: &View) -> Self {
        Self { center: view.center_unwrapped(), zoom: view.zoom(), pitch: view.pitch(), bearing: view.bearing_rad() }
    }

    fn restore(self, state: &mut TransformState) {
        state.set_pitch(self.pitch);
        state.set_bearing_rad(self.bearing);
        state.set_lat_lng_zoom(&self.center, self.zoom);
        state.clamp_to_limits();
    }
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
            if let Some(asked) = self.requested.take() {
                asked.restore(&mut self.state);
            }
            self.leave_ground();
            if clamped {
                self.go_to_sea_level();
            }
            self.sync_projection();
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
        let before = self.view().params().clone();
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
        if self.view().params().pose != before.pose {
            self.sync_projection();
        }
        *self.view().params() != before
    }

    fn place_at_rest(&mut self, elevation: Option<&dyn Elevation>, clamped: bool) {
        let asked = self.requested.unwrap_or_else(|| Asked::of(self.view()));
        if self.requested.is_some() {
            let mut trial = self.state.clone();
            asked.restore(&mut trial);
            if let Some(alt) =
                elevation.filter(|_| clamped).and_then(|g| g.ground_at(trial.view().center(WrapMode::Wrapped)))
            {
                trial.set_center_altitude(alt);
            }
            if clearance_known_under(trial.view(), elevation) {
                self.state = trial;
            }
        }
        if clamped {
            self.stand_on_ground();
        }
        for _ in 0..MAX_EYE_RAISES {
            self.raise_clear_of_ground(elevation, Heights::Clearance);
            if !(clamped && self.stand_on_ground()) {
                break;
            }
        }
        let view = self.view();
        self.requested = ((view.zoom(), view.pitch()) != (asked.zoom, asked.pitch)).then_some(asked);
    }

    pub(super) fn clamped(&self) -> bool {
        self.terrain.as_ref().is_some_and(|t| t.clamped)
    }

    pub(super) fn gesture_holds_altitude(&self) -> bool {
        self.gesture.is_active() || (self.gesture.is_gliding() && !self.tracks.iter().any(Track::is_command))
    }

    pub(super) fn stand_on_ground(&mut self) -> bool {
        let Some(TerrainGround { elevation: Some(ground), .. }) = &self.terrain else { return false };
        let view = self.view();
        let altitude = ground.ground_at(view.center(WrapMode::Wrapped)).filter(|&h| h != view.center_altitude());
        if let Some(alt) = altitude {
            self.state.set_center_altitude(alt);
        }
        altitude.is_some()
    }

    pub(super) fn ease_altitude(&mut self, camera: &mut Keyframe, now: Option<Instant>) -> bool {
        let before = std::mem::replace(&mut self.last_frame, now);
        let Some(TerrainGround { elevation: Some(ground), clamped: true }) = &self.terrain else { return false };
        if self.gesture_holds_altitude() {
            return false;
        }
        let commands = || self.tracks.iter().filter(|t| t.is_command());
        let Some(pacing) = commands().max_by_key(|t| t.remaining(now)) else { return false };
        let end = match commands().find(|t| t.fields & CENTER != 0) {
            Some(owner) => owner.end_center(&self.state, camera, &**ground),
            None => self.view().center(WrapMode::Wrapped),
        };
        let Some(target) = ground.ground_at(end) else { return false };
        let altitude = self.view().center_altitude();
        let share = pacing.share(now).clamp(0.0, 1.0);
        let reached = before.map_or(0.0, |b| pacing.share(Some(b)).clamp(0.0, 1.0)).min(share);
        let lands = pacing.remaining(now).is_zero();
        camera.center_altitude = if lands || reached == 1.0 {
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
        self.sync_projection();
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
        self.raise_clear_of_ground(elevation.as_deref(), Heights::Drawn);
    }

    fn raise_clear_of_ground(&mut self, elevation: Option<&dyn Elevation>, heights: Heights) {
        for _ in 0..MAX_EYE_RAISES {
            let view = self.view();
            let shortfall = eye_shortfall(view, elevation, heights);
            if !(shortfall > view.meters_per_pixel() / 1000.0 && self.state.raise_eye(shortfall)) {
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
