//! Gestures: camera deltas and phased updates on [`Transform`].

use mln_style::geo::LatLng;

use super::{CameraCommandId, Transform};
use crate::camera::constraints::{AxisRegimes, Regime, ReleaseSprings};
use crate::camera::vertical_perspective_projection::TrackballHold;
use crate::camera::{
    AnchoredMomentum, AnimationOptions, CameraAxis, CameraDelta, CameraDetents, CameraError, CameraOptions,
    CameraRelease, CameraUpdate, CameraUpdateMode, CameraVelocity, GesturePhase, MomentumGlide, MomentumPlan,
    NotchSource, TransitionOutcome,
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
    pub(super) serial: GestureSerial,
    changed: CameraParts,
    caught_glide: CameraVelocity,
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
        let anim = if delta.release.is_some() { AnimationOptions::default() } else { delta.animation };
        let id = cmd.id.filter(|_| delta.release.is_none());
        self.join_ends(id, u32::from(pans) + u32::from(eases));
        self.gesture_phase_before(delta.phase, delta.interrupt_only);
        self.gesture.changed = self.gesture.changed | ease;
        let start = self.axis_values();
        let before = self.state.revision();

        if let Some(offset) = delta.offset
            && self.move_by_now(super::Command { id, source, parts: pan }, &offset, delta.anchor, &anim).is_err()
        {
            self.end_unstarted(id, &anim, TransitionOutcome::Cancelled);
        }
        if eases {
            let detents = if matches!(delta.phase, GesturePhase::Begin | GesturePhase::Update | GesturePhase::End)
                && !delta.discrete
                && anim.duration.is_none_or(|d| d.is_zero())
            {
                self.detents
            } else {
                CameraDetents::NONE
            };
            let filter = |axis: CameraAxis, value: f64| {
                let detent = detents.get(axis);
                if !detent.is_enabled() {
                    return value;
                }
                let current = axis.state_value(&self.state);
                detent.filter(current, value, axis.circular()) - current
            };
            let elastic =
                gesture && anim.duration.is_none_or(|d| d.is_zero()) && self.state.limits().elasticity.is_enabled();
            let zoom = delta.scale.map(|s| {
                let dz = filter(CameraAxis::Zoom, s.log2());
                if elastic { self.elastic_step_zoom(dz) } else { self.view().zoom() + dz }
            });
            let pitch = delta.pitch.map(|dp| {
                let dp = filter(CameraAxis::Pitch, dp);
                if elastic {
                    self.elastic_step_pitch(dp, zoom.unwrap_or_else(|| self.view().zoom()))
                } else {
                    mln_style::math::rad2deg(self.view().pitch()) + dp
                }
            });
            let bearing = delta.bearing.and_then(|db| {
                let db = filter(CameraAxis::Bearing, db);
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

        if gesture && delta.phase != GesturePhase::Cancel && self.gesture.is_active() {
            self.sample_notches(start, ease, NotchSource::Active);
        }
        let releasing = matches!(delta.phase, GesturePhase::End | GesturePhase::Cancel);
        if delta.phase == GesturePhase::Cancel {
            self.cancel_transitions_for_gesture_begin(delta.interrupt_only);
        }
        let caught = if releasing { std::mem::take(&mut self.gesture.caught_glide) } else { CameraVelocity::default() };
        let plan = delta.release.as_ref().map(|release| self.resolve_release(release, caught));
        let springs = if releasing {
            self.elastic_release_springs(plan.as_ref(), delta.phase == GesturePhase::Cancel)
        } else {
            ReleaseSprings::default()
        };
        let has_post = delta.release.is_some() || !springs.is_empty();
        if has_post {
            let mut momentum = plan.unwrap_or_default();
            if delta.release.is_some() && self.bearing_latch.is_locked() {
                momentum.bearing = AnchoredMomentum::default();
            }
            if self.gesture.is_active() {
                self.gesture.stage = GestureStage::Gliding;
            }
            let owner = cmd.id.filter(|_| delta.release.is_some() || !(pans || eases));
            self.start_momentum_now(owner, &momentum, &springs, &delta.animation, delta.phase);
        } else if !pans && !eases {
            self.end_unstarted(cmd.id, &delta.animation, TransitionOutcome::Completed);
        }
        if releasing && !self.has_elastic_spring() {
            self.gesture.elastic_anchor = None;
        }
        self.gesture_phase_after_delta(delta.phase, has_post);
        self.update_bearing_lock();
    }

    pub(crate) fn resolve_release(&self, release: &CameraRelease, caught: CameraVelocity) -> MomentumPlan {
        let pan = release.axes.pan.then_some(self.momentum.pan).flatten().and_then(|decay| {
            let (px, py) = (release.pan.x, release.pan.y);
            let speed = px.hypot(py);
            if speed == 0.0 || speed < decay.min_speed {
                return None;
            }
            let carry = (px * caught.pan.x + py * caught.pan.y) > 0.0;
            let velocity =
                if carry { ScreenCoordinate::new(px + caught.pan.x, py + caught.pan.y) } else { release.pan };
            Some(MomentumGlide { velocity, decay })
        });
        let changed = self.gesture.changed;
        let driven = [changed.zoom, changed.bearing, changed.pitch];
        let speeds = [release.zoom, release.bearing, release.pitch];
        let anchors = [release.zoom_anchor, release.bearing_anchor, release.pitch_anchor];
        let caught_scalars = [caught.zoom, caught.bearing, caught.pitch];
        let [zoom, bearing, pitch] = CameraAxis::ALL.map(|axis| {
            let i = axis.index();
            let allowed = release.allows(axis);
            let detent = self.detents.get(axis);
            let snap = (allowed && driven[i] && detent.has_snap()).then_some(detent);
            let glide = allowed.then(|| self.momentum.get(axis)).flatten().and_then(|decay| {
                let mut velocity = speeds[i];
                if velocity == 0.0 {
                    return None;
                }
                if release.inferred {
                    velocity *= detent.gain(axis.state_value(&self.state), axis.circular());
                }
                // Only a release fast enough on its own can carry an interrupted glide.
                if velocity.abs() < decay.min_speed {
                    return None;
                }
                if velocity * caught_scalars[i] > 0.0 {
                    velocity += caught_scalars[i];
                }
                Some(MomentumGlide { velocity, decay })
            });
            AnchoredMomentum { glide, anchor: anchors[i], snap }
        });
        MomentumPlan { pan, pan_anchor: release.pan_anchor, zoom, bearing, pitch }
    }

    pub(crate) fn update_camera(&mut self, update: &CameraUpdate) -> CameraCommandId {
        self.command(|transform, cmd| transform.update_camera_now(cmd, update))
    }

    fn is_bearing_locked_for(&self, camera: &CameraOptions) -> bool {
        let mut preview = *camera;
        let (_, target) = self.destination(&mut preview, AxisRegimes::RESTING);
        self.bearing_latch.eval_at(self.state.limits().bearing, target.ground_zoom()).is_some()
    }

    fn update_camera_now(&mut self, mut cmd: super::Command, update: &CameraUpdate) {
        self.gesture_phase_before(update.phase, None);
        let mut camera = update.camera;
        let mut parts = CameraParts::default();
        if update.phase != GesturePhase::None {
            if camera.bearing.is_some() && self.is_bearing_locked_for(&camera) {
                camera.bearing = None;
            }
            let current = self.camera_options();
            let changes = |v: Option<f64>, now: Option<f64>| v.is_some() && v != now;
            parts = CameraParts {
                pan: camera.center.is_some() && camera.center != current.center,
                zoom: changes(camera.zoom, current.zoom),
                bearing: changes(camera.bearing, current.bearing),
                pitch: changes(camera.pitch, current.pitch),
            };
            self.gesture.changed = self.gesture.changed | parts;
        }
        cmd.source = gesture_source(update.phase);
        cmd.parts = parts;
        let start = self.axis_values();
        match update.mode {
            CameraUpdateMode::Jump => self.ease(cmd, &camera, &AnimationOptions { duration: None, ..update.animation }),
            CameraUpdateMode::Ease => self.ease(cmd, &camera, &update.animation),
            CameraUpdateMode::Fly => self.fly(cmd, &camera, &update.animation, false),
        }
        if matches!(update.phase, GesturePhase::Begin | GesturePhase::Update | GesturePhase::End)
            && self.gesture.is_active()
        {
            self.sample_notches(start, parts, NotchSource::Active);
        }
        if update.phase == GesturePhase::Cancel {
            self.cancel_transitions_inner();
        }
        self.gesture_phase_after_delta(update.phase, false);
        if update.phase != GesturePhase::None {
            self.update_bearing_lock();
        }
    }

    pub(super) fn current_glide_velocity(&self, filter: Option<u64>) -> CameraVelocity {
        self.tracks
            .iter()
            .filter(|t| filter.is_none_or(|id| self.ledger.group_transition_id(t.group) == Some(id)))
            .fold(CameraVelocity::default(), |mut acc, track| {
                let v = track.velocity();
                acc.pan.x += v.pan.x;
                acc.pan.y += v.pan.y;
                acc.zoom += v.zoom;
                acc.bearing += v.bearing;
                acc.pitch += v.pitch;
                acc
            })
    }

    fn gesture_phase_before(&mut self, phase: GesturePhase, interrupt_only: Option<u64>) {
        if matches!(phase, GesturePhase::Begin | GesturePhase::Cancel)
            || (phase == GesturePhase::Update && !self.gesture.in_progress())
        {
            self.notch_tracker.reset();
        }
        let caught_glide = if phase == GesturePhase::Begin {
            self.current_glide_velocity(interrupt_only)
        } else {
            CameraVelocity::default()
        };
        if phase != GesturePhase::None && (phase == GesturePhase::Begin || !self.gesture.is_active()) {
            self.gesture.next();
        }
        if matches!(phase, GesturePhase::Begin | GesturePhase::Update) {
            self.gesture.stage = GestureStage::Active;
        }
        if phase == GesturePhase::Begin {
            self.gesture.caught_glide = caught_glide;
            self.cancel_transitions_for_gesture_begin(interrupt_only);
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
                    ..CameraChange::default()
                };
                self.emit_camera_will_change(change);
                self.emit_camera_did_change(change);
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
        self.reported_motion = self.motion_state();
    }

    #[must_use]
    pub(crate) fn is_gesture_in_progress(&self) -> bool {
        self.gesture.in_progress()
    }
}
