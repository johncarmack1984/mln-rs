//! Gestures: camera deltas and phased updates on [`Transform`].

use mln_style::geo::LatLng;

use super::{CameraCommandId, CameraFields, Transform, TransformEvent};
use crate::camera::constraints::{AxisRegimes, Regime, ReleaseSprings};
use crate::camera::vertical_perspective_projection::TrackballHold;
use crate::camera::{
    AnimationOptions, CameraDelta, CameraError, CameraMomentum, CameraOptions, CameraUpdate, CameraUpdateMode,
    GesturePhase, TransitionOutcome,
};
use crate::geo::ScreenCoordinate;
use crate::map::events::{CameraChange, CameraChangeMode, CameraChangeSource, CameraParts};

#[derive(Clone, Copy, Debug)]
pub(super) enum DragPlane {
    Height(f64),
    Center,
}

#[derive(Clone, Debug)]
pub(super) enum DragGrip {
    Plane(DragPlane),
    Location(LatLng),
    Trackball(TrackballHold),
}

#[derive(Clone, Debug)]
pub(super) struct DragHold {
    pub(super) cursor: ScreenCoordinate,
    pub(super) revision: u64,
    pub(super) height: f64,
    pub(super) grip: DragGrip,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct GestureSerial(u64);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum GestureStage {
    #[default]
    Idle,
    Active,
    Gliding,
}

#[derive(Clone, Debug, Default)]
pub(super) struct GestureState {
    serial: GestureSerial,
    changed: CameraFields,
    pub(super) altitude: Option<f64>,
    pub(super) elastic_anchor: Option<ScreenCoordinate>,
    drag_hold: Option<DragHold>,
    stage: GestureStage,
}

impl GestureState {
    pub(super) fn in_progress(&self) -> bool {
        self.stage != GestureStage::Idle
    }
    pub(super) fn is_active(&self) -> bool {
        self.stage == GestureStage::Active
    }
    pub(super) fn is_gliding(&self) -> bool {
        self.stage == GestureStage::Gliding
    }

    pub(super) fn take_drag_hold(
        &mut self,
        revision: u64,
        from: Option<ScreenCoordinate>,
        pred: impl FnOnce(&DragGrip) -> bool,
    ) -> Option<DragHold> {
        self.drag_hold.take().filter(|h| {
            h.revision == revision
                && from.is_some_and(|f| (h.cursor.x - f.x).hypot(h.cursor.y - f.y) < 1e-3)
                && pred(&h.grip)
        })
    }

    pub(super) fn set_drag_hold(&mut self, hold: Option<DragHold>) {
        self.drag_hold = hold;
    }

    fn next(&mut self) {
        *self = Self {
            serial: GestureSerial(self.serial.0.wrapping_add(1)),
            stage: self.stage,
            elastic_anchor: self.elastic_anchor,
            ..Self::default()
        };
    }

    fn change(&mut self, parts: CameraParts) {
        if parts.zoom {
            self.changed |= CameraFields::ZOOM;
        }
        if parts.bearing {
            self.changed |= CameraFields::BEARING;
        }
        if parts.pitch {
            self.changed |= CameraFields::PITCH;
        }
    }

    fn mask_snaps(&self, momentum: &mut CameraMomentum) {
        for (part, bit) in [
            (&mut momentum.zoom, CameraFields::ZOOM),
            (&mut momentum.bearing, CameraFields::BEARING),
            (&mut momentum.pitch, CameraFields::PITCH),
        ] {
            if !self.changed.contains(bit) {
                part.snap = None;
            }
        }
    }
}

fn gesture_source(phase: GesturePhase) -> CameraChangeSource {
    if phase == GesturePhase::None { CameraChangeSource::Command } else { CameraChangeSource::Gesture }
}

impl Transform {
    pub(crate) fn apply_camera_delta(&mut self, delta: &CameraDelta) -> Result<CameraCommandId, CameraError> {
        delta.validate()?;
        Ok(self.command(|transform, cmd| transform.apply_camera_delta_now(cmd, delta)))
    }

    fn apply_camera_delta_now(&mut self, cmd: super::Command, delta: &CameraDelta) {
        let source = gesture_source(delta.phase);
        let gesture = delta.phase != GesturePhase::None;
        let pan = CameraParts {
            pan: gesture && delta.offset.is_some_and(|o| o.x != 0.0 || o.y != 0.0),
            ..Default::default()
        };
        let ease = CameraParts {
            zoom: gesture && delta.scale.is_some_and(|s| s != 1.0),
            bearing: gesture && delta.bearing.is_some_and(|b| b != 0.0),
            pitch: gesture && delta.pitch.is_some_and(|p| p != 0.0),
            ..Default::default()
        };
        let pans = delta.offset.is_some();
        let eases = delta.scale.is_some() || delta.bearing.is_some() || delta.pitch.is_some();
        let anim = if delta.momentum.is_some() { AnimationOptions::default() } else { delta.animation };
        let id = cmd.id.filter(|_| delta.momentum.is_none());
        self.join_ends(id, u32::from(pans) + u32::from(eases));
        self.gesture_phase_before(delta.phase);
        self.gesture.change(ease);
        let before = self.state.revision();

        if let Some(offset) = delta.offset
            && self.move_by_now(super::Command { id, source, parts: pan }, &offset, delta.anchor, &anim).is_err()
        {
            self.end_unstarted(id, &anim, TransitionOutcome::Cancelled);
        }
        if eases {
            let elastic =
                gesture && anim.duration.is_none_or(|d| d.is_zero()) && self.state.limits().elasticity.is_enabled();
            let zoom = delta.scale.map(|s| {
                let dz = s.log2();
                if elastic { self.elastic_step_zoom(dz) } else { self.view().zoom() + dz }
            });
            let pitch = delta.pitch.map(|dp| {
                if elastic {
                    self.elastic_step_pitch(dp, zoom.unwrap_or_else(|| self.view().zoom()))
                } else {
                    mln_style::math::rad2deg(self.view().pitch()) + dp
                }
            });
            let bearing = delta.bearing.and_then(|db| {
                if self.is_bearing_locked_for(&CameraOptions { zoom, anchor: delta.anchor, ..Default::default() }) {
                    let locked = elastic.then(|| self.state.limits().bearing.locked_bearing()).flatten()?;
                    self.elastic_step_bearing(db, locked)
                } else {
                    Some(mln_style::math::rad2deg(self.view().bearing_rad()) + db)
                }
            });
            let target = CameraOptions { zoom, bearing, pitch, anchor: delta.anchor, ..Default::default() };
            let e = self.state.limits().elasticity;
            let axis = |enabled: bool| if elastic && enabled { Regime::Elastic } else { Regime::Resting };
            let during = AxisRegimes {
                zoom: axis(zoom.is_some() && e.zoom.is_enabled()),
                pitch: axis(pitch.is_some() && e.pitch.is_enabled()),
                bearing: axis(bearing.is_some() && e.bearing.is_enabled()),
                ..AxisRegimes::RESTING
            };
            self.ease_with(super::Command { id, source, parts: ease }, &target, &anim, during, None);
        }
        if self.state.revision() != before {
            self.gesture.elastic_anchor = delta.anchor;
        }
        self.latch_bearing_lock();

        let releasing = matches!(delta.phase, GesturePhase::End | GesturePhase::Cancel);
        if delta.phase == GesturePhase::Cancel {
            self.cancel_transitions_for_gesture_begin();
        }
        let springs = if releasing {
            self.elastic_release_springs(delta.momentum.as_ref(), delta.phase == GesturePhase::Cancel)
        } else {
            ReleaseSprings::default()
        };
        let has_post = delta.momentum.is_some() || !springs.is_empty();
        if has_post {
            let mut momentum = delta.momentum.unwrap_or_default();
            if delta.momentum.is_some() {
                self.gesture.mask_snaps(&mut momentum);
                if self.bearing_latch.is_locked() {
                    momentum.bearing = crate::camera::AnchoredMomentum::default();
                }
            }
            if self.gesture.is_active() {
                self.gesture.stage = GestureStage::Gliding;
            }
            let owner = cmd.id.filter(|_| delta.momentum.is_some() || !(pans || eases));
            self.start_momentum_now(owner, &momentum, &springs, &delta.animation, Some(self.gesture.serial));
        } else if !pans && !eases {
            self.end_unstarted(cmd.id, &delta.animation, TransitionOutcome::Completed);
        }
        if releasing && !self.has_elastic_spring() {
            self.gesture.elastic_anchor = None;
        }
        self.gesture_phase_after_delta(delta.phase, has_post);
        self.update_bearing_lock();
    }

    pub(crate) fn update_camera(&mut self, update: &CameraUpdate) -> CameraCommandId {
        self.command(|transform, cmd| transform.update_camera_now(cmd, update))
    }

    fn is_bearing_locked_for(&self, camera: &CameraOptions) -> bool {
        let mut preview = *camera;
        let (_, target) = self.destination(&mut preview, AxisRegimes::RESTING);
        self.bearing_latch.eval_at(self.state.limits().bearing, target.apparent_zoom()).is_some()
    }

    fn update_camera_now(&mut self, mut cmd: super::Command, update: &CameraUpdate) {
        self.gesture_phase_before(update.phase);
        let mut camera = update.camera;
        let mut parts = CameraParts::default();
        if update.phase != GesturePhase::None {
            if camera.bearing.is_some() && self.is_bearing_locked_for(&camera) {
                camera.bearing = None;
            }
            let current = self.camera_options(None);
            let changes = |v: Option<f64>, now: Option<f64>| v.is_some() && v != now;
            parts = CameraParts {
                pan: camera.center.is_some() && camera.center != current.center,
                zoom: changes(camera.zoom, current.zoom),
                bearing: changes(camera.bearing, current.bearing),
                pitch: changes(camera.pitch, current.pitch),
            };
            self.gesture.change(parts);
        }
        cmd.source = gesture_source(update.phase);
        cmd.parts = parts;
        match update.mode {
            CameraUpdateMode::Jump => self.ease(cmd, &camera, &AnimationOptions { duration: None, ..update.animation }),
            CameraUpdateMode::Ease => self.ease(cmd, &camera, &update.animation),
            CameraUpdateMode::Fly => self.fly(cmd, &camera, &update.animation, false),
        }
        if update.phase == GesturePhase::Cancel {
            self.cancel_transitions();
        }
        self.gesture_phase_after_delta(update.phase, false);
        if update.phase != GesturePhase::None {
            self.update_bearing_lock();
        }
    }

    fn gesture_phase_before(&mut self, phase: GesturePhase) {
        if phase != GesturePhase::None && (phase == GesturePhase::Begin || !self.gesture.is_active()) {
            self.gesture.next();
        }
        if matches!(phase, GesturePhase::Begin | GesturePhase::Update) {
            self.gesture.stage = GestureStage::Active;
        }
        if phase == GesturePhase::Begin {
            self.cancel_transitions_for_gesture_begin();
        }
    }

    fn gesture_phase_after_delta(&mut self, phase: GesturePhase, momentum: bool) {
        if matches!(phase, GesturePhase::End | GesturePhase::Cancel) && !momentum {
            self.gesture.stage = GestureStage::Idle;
            if self.come_to_rest() {
                let change = CameraChange {
                    mode: CameraChangeMode::Immediate,
                    source: CameraChangeSource::Gesture,
                    parts: CameraParts::default(),
                };
                self.emit(TransformEvent::CameraWillChange(change));
                self.emit(TransformEvent::CameraDidChange(change));
            }
        }
    }

    pub(super) fn end_gesture_momentum(&mut self, gesture: Option<GestureSerial>) {
        if let Some(serial) = gesture
            && serial == self.gesture.serial
            && self.gesture.is_gliding()
            && !self.ledger.has_gesture(serial)
        {
            self.gesture.stage = GestureStage::Idle;
        }
    }

    #[cfg(test)]
    pub(crate) fn set_gesture_in_progress(&mut self, in_progress: bool) {
        self.gesture.stage = if in_progress { GestureStage::Gliding } else { GestureStage::Idle };
    }

    #[must_use]
    pub(crate) fn is_gesture_in_progress(&self) -> bool {
        self.gesture.in_progress()
    }
}
