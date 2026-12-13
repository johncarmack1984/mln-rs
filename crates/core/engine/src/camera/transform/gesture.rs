//! Gestures: camera deltas and updates relative to where the camera is.

use super::motion::LimitSettle;
use super::{BEARING, CameraCommandId, PITCH, Transform, TransformEvent, ZOOM};
use crate::camera::constraints::ReleaseSprings;
use crate::camera::transform_state::ElasticAxes;
use crate::camera::{
    AnimationOptions, CameraDelta, CameraError, CameraMomentum, CameraOptions, CameraUpdate, CameraUpdateMode,
    GesturePhase, TransitionOutcome,
};
use crate::geo::ScreenCoordinate;
use crate::map::events::{CameraChange, CameraChangeMode, CameraChangeSource, CameraParts};

/// The plane a continuous flat drag holds across its steps.
#[derive(Clone, Copy, Debug)]
pub(super) enum DragPlane {
    /// Holds the grabbed ground at this elevation (meters above sea level),
    /// clamped below the eye on each step.
    Height(f64),
    /// The drag grabbed undrawn terrain below the horizon and pans on the
    /// center's plane instead.
    Center,
}

/// Counts gestures, so that an earlier gesture's momentum doesn't end a later
/// gesture.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct GestureSerial(u64);

/// Where a gesture is in its life.
#[derive(Clone, Copy, Debug, Default)]
enum GestureStage {
    #[default]
    Idle,
    /// Between its first `Begin` or `Update` and its `End` or `Cancel`.
    Active {
        /// The last cursor position and captured drag plane of a continuous
        /// flat pan gesture.
        pan_hold: Option<(ScreenCoordinate, DragPlane)>,
    },
    /// After its `End`, until its momentum ends.
    Gliding,
}

/// The gesture that camera deltas and updates with a phase make.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct GestureState {
    serial: GestureSerial,
    /// The fields the gesture changed (`ZOOM`, `BEARING`, `PITCH`), which
    /// alone may settle.
    changed: u16,
    /// The altitude the gesture holds over terrain, once it took it
    /// (see `terrain`).
    pub(super) altitude: Option<f64>,
    stage: GestureStage,
}

impl GestureState {
    /// Whether the gesture runs, its momentum included.
    pub(super) fn in_progress(&self) -> bool {
        !matches!(self.stage, GestureStage::Idle)
    }

    pub(super) fn is_active(&self) -> bool {
        matches!(self.stage, GestureStage::Active { .. })
    }

    pub(super) fn is_gliding(&self) -> bool {
        matches!(self.stage, GestureStage::Gliding)
    }

    pub(super) fn pan_hold(&self) -> Option<(ScreenCoordinate, DragPlane)> {
        match self.stage {
            GestureStage::Active { pan_hold } => pan_hold,
            GestureStage::Idle | GestureStage::Gliding => None,
        }
    }

    /// Holds the pan of an active gesture.
    pub(super) fn set_pan_hold(&mut self, hold: Option<(ScreenCoordinate, DragPlane)>) {
        if let GestureStage::Active { pan_hold } = &mut self.stage {
            *pan_hold = hold;
        }
    }

    /// Starts the next gesture, in the stage the last one left.
    fn next(&mut self) {
        let stage = match self.stage {
            GestureStage::Active { .. } => GestureStage::Active { pan_hold: None },
            stage => stage,
        };
        *self = Self { serial: GestureSerial(self.serial.0.wrapping_add(1)), stage, ..Self::default() };
    }

    fn activate(&mut self) {
        if !self.is_active() {
            self.stage = GestureStage::Active { pan_hold: None };
        }
    }

    fn glide(&mut self) {
        if self.is_active() {
            self.stage = GestureStage::Gliding;
        }
    }

    /// Records the fields a gesture's change moves.
    fn change(&mut self, parts: CameraParts) {
        self.changed |= (if parts.zoom { ZOOM } else { 0 })
            | (if parts.bearing { BEARING } else { 0 })
            | (if parts.pitch { PITCH } else { 0 });
    }

    /// Drops the snaps of the parts the gesture didn't change: only what it
    /// changed settles.
    fn mask_snaps(&self, momentum: &mut CameraMomentum) {
        for (part, field) in
            [(&mut momentum.zoom, ZOOM), (&mut momentum.bearing, BEARING), (&mut momentum.pitch, PITCH)]
        {
            if self.changed & field == 0 {
                part.snap = None;
            }
        }
    }
}

fn gesture_source(phase: GesturePhase) -> CameraChangeSource {
    if phase == GesturePhase::None { CameraChangeSource::Command } else { CameraChangeSource::Gesture }
}

impl Transform {
    /// Moves the camera relative to where it is, as a gesture does
    /// (the C API's `mln_map_apply_camera_delta`). See
    /// [`CameraDelta`].
    pub(crate) fn apply_camera_delta(&mut self, delta: &CameraDelta) -> Result<CameraCommandId, CameraError> {
        delta.validate()?;
        Ok(self.command(|transform, cmd| transform.apply_camera_delta_now(cmd, delta)))
    }

    fn apply_camera_delta_now(&mut self, cmd: super::Command, delta: &CameraDelta) {
        let source = gesture_source(delta.phase);
        // A command reports no parts.
        let gesture = delta.phase != GesturePhase::None;
        let pan = CameraParts {
            pan: gesture && delta.offset.is_some_and(|o| o.x != 0.0 || o.y != 0.0),
            ..CameraParts::default()
        };
        let ease = CameraParts {
            zoom: gesture && delta.scale.is_some_and(|scale| scale != 1.0),
            bearing: gesture && delta.bearing.is_some_and(|bearing| bearing != 0.0),
            pitch: gesture && delta.pitch.is_some_and(|pitch| pitch != 0.0),
            ..CameraParts::default()
        };
        let pans = delta.offset.is_some();
        let eases = delta.scale.is_some() || delta.bearing.is_some() || delta.pitch.is_some();
        // With momentum, the command's end is the momentum's, and the delta's
        // own changes, which can't animate, apply before it starts.
        // Otherwise the pan and the ease end the command together.
        let parts = match delta.momentum {
            Some(_) => AnimationOptions::default(),
            None => delta.animation,
        };
        let id = cmd.id.filter(|_| delta.momentum.is_none());
        self.join_ends(id, u32::from(pans) + u32::from(eases));
        self.gesture_phase_before(delta.phase);
        self.gesture.change(ease);
        let before_delta = self.state.view().params().clone();
        if let Some(offset) = delta.offset
            && self.move_by_now(super::Command { id, source, parts: pan }, &offset, delta.anchor, &parts).is_err()
        {
            self.end_unstarted(id, &parts, TransitionOutcome::Cancelled);
        }
        if eases {
            let elastic_step =
                gesture && parts.duration.is_none_or(|d| d.is_zero()) && self.state.limits().elasticity.is_enabled();
            let zoom = delta.scale.map(|scale| {
                let dz = scale.log2();
                if elastic_step { self.elastic_step_zoom(dz) } else { self.view().zoom() + dz }
            });
            let resolved_zoom = zoom.unwrap_or_else(|| self.view().zoom());
            let pitch = delta.pitch.map(|pitch| {
                if elastic_step {
                    self.elastic_step_pitch(pitch, resolved_zoom)
                } else {
                    mln_style::math::rad2deg(self.view().pitch()) + pitch
                }
            });
            let bearing = delta.bearing.and_then(|bearing_delta| {
                let lock_preview = CameraOptions { zoom, anchor: delta.anchor, ..CameraOptions::default() };
                if self.is_bearing_locked_for(&lock_preview) {
                    let locked = elastic_step.then(|| self.state.limits().bearing.locked_bearing()).flatten()?;
                    self.elastic_step_bearing(bearing_delta, locked)
                } else {
                    Some(mln_style::math::rad2deg(self.view().bearing_rad()) + bearing_delta)
                }
            });
            let target = CameraOptions { zoom, bearing, pitch, anchor: delta.anchor, ..CameraOptions::default() };
            let settle = if elastic_step { LimitSettle::Elastic } else { LimitSettle::None };
            self.ease_with(super::Command { id, source, parts: ease }, &target, &parts, settle, None);
        }
        if *self.state.view().params() != before_delta {
            self.elastic_anchor = delta.anchor;
        }
        self.latch_bearing_lock();

        let releasing = matches!(delta.phase, GesturePhase::End | GesturePhase::Cancel);
        if delta.phase == GesturePhase::Cancel {
            // Stop any running gesture/momentum transitions without snapping
            // elastic overscroll so spring-back starts from the live pose.
            self.cancel_transitions_for_gesture_begin();
        }
        let springs = if releasing {
            self.elastic_release_springs(delta.momentum.as_ref(), delta.phase == GesturePhase::Cancel)
        } else {
            ReleaseSprings::default()
        };
        let has_post_motion = delta.momentum.is_some() || !springs.is_empty();
        if has_post_motion {
            let mut momentum = delta.momentum.unwrap_or_default();
            if delta.momentum.is_some() {
                self.gesture.mask_snaps(&mut momentum);
                if self.bearing_locked {
                    momentum.bearing = crate::camera::AnchoredMomentum::default();
                }
            }
            self.gesture.glide();
            let serial = self.gesture.serial;
            // When `delta.momentum` is `None` and the delta already reported
            // its immediate pan/ease end, keep the release spring silent so
            // the command still reports `CommandEnded` once.
            let owner = cmd.id.filter(|_| delta.momentum.is_some() || !(pans || eases));
            self.start_momentum_now(owner, &momentum, &springs, &delta.animation, Some(serial));
        } else if !pans && !eases {
            self.end_unstarted(cmd.id, &delta.animation, TransitionOutcome::Completed);
        }
        if releasing && !self.has_elastic_spring() {
            self.elastic_anchor = None;
        }
        self.gesture_phase_after_delta(delta.phase, has_post_motion);
        self.update_bearing_lock();
    }

    /// Moves the camera to absolute values, as a command or a gesture
    /// (the C API's `mln_map_update_camera`). See [`CameraUpdate`].
    pub(crate) fn update_camera(&mut self, update: &CameraUpdate) -> CameraCommandId {
        self.command(|transform, cmd| transform.update_camera_now(cmd, update))
    }

    fn is_bearing_locked_for(&self, camera: &CameraOptions) -> bool {
        let mut preview = *camera;
        let (target, zoom) = self.destination(&mut preview, ElasticAxes::NONE, true, self.view().center_unwrapped());
        let center = target.unwrapped();
        let latitude = self.state.limits().bounds.map_or(center, |b| b.constrain(&center)).latitude();
        self.bearing_locked_at(zoom, latitude, self.is_globe_at_zoom(zoom))
    }

    fn update_camera_now(&mut self, mut cmd: super::Command, update: &CameraUpdate) {
        self.gesture_phase_before(update.phase);
        let mut camera = update.camera;
        let mut parts = CameraParts::default();
        if update.phase != GesturePhase::None {
            if camera.bearing.is_some() && self.is_bearing_locked_for(&camera) {
                camera.bearing = None;
            }
            // A gesture's update can repeat a field it doesn't change.
            let current = self.camera_options(None);
            let changes = |value: Option<f64>, now: Option<f64>| value.is_some() && value != now;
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
        self.gesture_phase_after(update.phase, false);
        if update.phase != GesturePhase::None {
            self.update_bearing_lock();
        }
    }

    /// `Begin` cancels the running commands, and `Begin` and `Update` mark
    /// the gesture, before its change applies, so that the change follows
    /// the gesture rules (an ease doesn't fly, and wraps the longitude as a
    /// drag). The first phase after a gesture ended starts a new one, which
    /// an earlier gesture's momentum no longer ends.
    fn gesture_phase_before(&mut self, phase: GesturePhase) {
        if phase != GesturePhase::None && (phase == GesturePhase::Begin || !self.gesture.is_active()) {
            self.gesture.next();
            // A new gesture with the bearing free turns the globe from its own
            // start, even where the last one let go.
            if self.globe_drag_hold.as_ref().is_some_and(|hold| matches!(hold.grip, super::GlobeGrip::Trackball(_))) {
                self.globe_drag_hold = None;
            }
        }
        if phase == GesturePhase::Begin {
            self.cancel_transitions_for_gesture_begin();
        }
        if matches!(phase, GesturePhase::Begin | GesturePhase::Update) {
            self.gesture.activate();
        }
    }

    /// `Cancel` cancels the running commands after its change applies, and
    /// `End` and `Cancel` end the gesture: at once, or when its momentum
    /// ends. A gesture that ends at once comes to rest
    /// ([`Self::come_to_rest`]), and reports the camera's change if that
    /// moves it, though the picture stays.
    fn gesture_phase_after(&mut self, phase: GesturePhase, momentum: bool) {
        if phase == GesturePhase::Cancel {
            self.cancel_transitions();
        }
        self.gesture_phase_after_delta(phase, momentum);
    }

    fn gesture_phase_after_delta(&mut self, phase: GesturePhase, momentum: bool) {
        if matches!(phase, GesturePhase::End | GesturePhase::Cancel) && !momentum {
            self.gesture.stage = GestureStage::Idle;
            if self.come_to_rest() {
                // Coming to rest moves no part.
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

    /// The end of a gesture's momentum ends the gesture, unless another
    /// gesture started since or another transition of the same gesture (such
    /// as an elastic spring-back) is still running.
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
