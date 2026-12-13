//! Animated camera commands: easing and flying to a camera.

use std::f64::consts::PI;
use std::time::Duration;

use mln_style::crs::WorldMapping;
use mln_style::geo::{UnwrappedLatLng, WrapMode};
use mln_style::geometry::Point;
use mln_style::interpolate::interpolate;

use super::motion::{Keyframe, LimitSettle, PathSpec};
use super::{
    BEARING, CameraCommandId, CenterAndBearing, Command, PITCH, Transform, frame_edge_insets, frame_unproject,
    nanos_from_secs, normalize_angle,
};
use crate::camera::{
    AnimationOptions, CameraOptions, TransformState, TransitionOutcome, VerticalPerspectiveProjection,
};
use crate::geo::{EdgeInsets, world_size};
use crate::map::events::CameraChangeSource;

/// An animation frame's padding, `t` of the way from `start` to `end`; `None`
/// when it has none (see [`frame_edge_insets`]). Insets that don't change are
/// kept as they are, so that infinite insets don't log on every frame.
fn interpolate_edge_insets(start: &EdgeInsets, end: &EdgeInsets, t: f64) -> Option<EdgeInsets> {
    if start == end {
        return Some(*end);
    }
    frame_edge_insets(
        interpolate(&start.top, &end.top, t),
        interpolate(&start.left, &end.left, t),
        interpolate(&start.bottom, &end.bottom, t),
        interpolate(&start.right, &end.right, t),
    )
}

/// The ground path and the trajectory of the span visible from the eye.
/// Both use the same progress, including the altitude of a terrain-following camera.
pub(super) struct Path {
    ground: GroundPath,
    flight: Option<Flight>,
    from: Keyframe,
    to: Keyframe,
    start_zoom: f64,
    end_zoom: f64,
}

enum GroundPath {
    Plane { world: WorldMapping, start: Point<f64>, end: Point<f64>, scale: f64 },
    Globe { latitude: f64, longitude: f64, anchored: bool },
    Turn { start: CenterAndBearing, end: CenterAndBearing },
}

struct Flight {
    rho: f64,
    length: f64,
    r0: f64,
    span: f64,
    distance: f64,
    close: bool,
    linear: bool,
    lock: Option<BearingLock>,
}

/// The segment of a flight below the lock threshold, with the locked
/// angle unwrapped toward each endpoint.
#[derive(Clone, Copy)]
struct BearingLock {
    enter: f64,
    exit: f64,
    locked: f64,
    first: f64,
    last: f64,
}

impl Flight {
    /// Solve the flight curve and its duration, and report the lowest
    /// apparent zoom for the orientation limits along the arc.
    fn solve(path: &Path, state: &TransformState, animation: &AnimationOptions, linear: bool) -> (Self, Duration, f64) {
        let padding = path.to.padding.unwrap_or_default();
        // Initial and final visible spans in pixels at the starting scale.
        let size = state.view().size();
        let w0 = f64::max(
            f64::from(size.width) - padding.left - padding.right,
            f64::from(size.height) - padding.top - padding.bottom,
        );
        let w1 = w0 / crate::camera::zoom_scale(path.end_zoom - path.start_zoom);
        // Length of the flight path as projected onto the ground plane,
        // measured in pixels from the world image origin at the initial scale.
        let u1 = match &path.ground {
            GroundPath::Plane { start, end, .. } => (end.x - start.x).hypot(end.y - start.y),
            GroundPath::Globe { .. } | GroundPath::Turn { .. } => {
                VerticalPerspectiveProjection::surface_distance_pixels(
                    world_size(state.view().scale()),
                    path.from.center.latitude(),
                    &path.from.center.unwrapped(),
                    &path.to.center.unwrapped(),
                )
            }
        };

        // ρ: The relative amount of zooming that takes place along the flight
        // path. A high value maximizes zooming for an exaggerated animation,
        // while a low value minimizes zooming for something closer to
        // `ease_to`.
        //
        // 1.42 is the average value selected by participants in the user
        // study in van Wijk (2003). A value of 6<sup>¼</sup> would be
        // equivalent to the root mean squared average velocity,
        // V<sub>RMS</sub>. A value of 1 produces a circular motion.
        let mut rho = 1.42;
        if matches!(path.ground, GroundPath::Globe { .. }) {
            // The arc may not dip below the map's or the flight's
            // minimum zoom, and that only ever lowers ρ.
            let floor_zoom = f64::max(animation.min_zoom.unwrap_or(state.min_zoom()), state.min_zoom());
            let latitude = path.to.center.latitude();
            let floor =
                TransformState::apparent_zoom_for(floor_zoom, latitude, true).min(path.start_zoom).min(path.end_zoom);
            let min_zoom = mln_style::math::clamp_f64(
                floor,
                TransformState::apparent_zoom_for(state.min_zoom_at_latitude(latitude), latitude, true),
                TransformState::apparent_zoom_for(state.limits().max_zoom, latitude, true),
            );
            let w_max = w0 / crate::camera::zoom_scale(min_zoom - path.start_zoom);
            if u1 != 0.0 {
                rho = f64::min(rho, (w_max / u1 * 2.0).sqrt());
            }
        } else if animation.min_zoom.is_some() || linear {
            let mut min_zoom = mln_style::math::fmin(
                animation.min_zoom.unwrap_or(path.from.zoom),
                mln_style::math::fmin(path.from.zoom, path.to.zoom),
            );
            min_zoom = mln_style::math::clamp_f64(
                min_zoom,
                state.min_zoom_at_latitude(path.to.center.latitude()),
                state.limits().max_zoom,
            );
            // w<sub>m</sub>: Maximum visible span, measured in pixels with
            // respect to the initial scale.
            let w_max = w0 / crate::camera::zoom_scale(min_zoom - path.from.zoom);
            rho = if u1 == 0.0 { 1.0 } else { (w_max / u1 * 2.0).sqrt() };
        }
        // ρ²
        let rho2 = rho * rho;

        // rᵢ: Returns the zoom-out factor at one end of the animation.
        let r = |i: f64| -> f64 {
            // bᵢ
            let b = (w1 * w1 - w0 * w0 + if i == 0.0 { 1.0 } else { -1.0 } * rho2 * rho2 * u1 * u1)
                / (2.0 * if i == 0.0 { w0 } else { w1 } * rho2 * u1);
            ((b * b + 1.0).sqrt() - b).ln()
        };

        // r₀: Zoom-out factor during ascent.
        let r0 = if u1 == 0.0 { f64::INFINITY } else { r(0.0) };
        let r1 = if u1 == 0.0 { f64::INFINITY } else { r(1.0) };

        // When u₀ = u₁, the optimal path doesn’t require both ascent and
        // descent.
        let is_close = u1.abs() < 0.000_001 || !r0.is_finite() || !r1.is_finite();

        // S: Total length of the flight path, measured in ρ-screenfuls.
        let total_s = if is_close { (w1 / w0).ln().abs() / rho } else { (r1 - r0) / rho };
        let duration = if let Some(duration) = animation.duration {
            duration
        } else {
            // V: Average velocity, measured in ρ-screenfuls per second.
            let velocity = animation.velocity.map_or(1.2, |v| v / rho);
            // A duration that a `Duration` can't hold jumps, as one past
            // max_duration does, rather than saturating to a flight that
            // never ends.
            nanos_from_secs(total_s / velocity).unwrap_or_default()
        };
        let duration = match animation.max_duration {
            Some(max) if !linear && duration > max => Duration::ZERO,
            _ => duration,
        };
        // Minimum apparent zoom reached along the flight arc.
        let has_arc_apex = !linear && !is_close && r0 < 0.0 && r1 > 0.0;
        let apex_apparent = if has_arc_apex {
            path.start_zoom + crate::camera::scale_zoom(1.0 / r0.cosh())
        } else {
            path.start_zoom.min(path.end_zoom)
        };

        // When a flight's zoom-out apex dips below a zoom-gated bearing lock,
        // solve the two crossings of `min_zoom` on the van Wijk curve in closed
        // form so bearing eases smoothly into the locked angle on ascent, holds
        // it across the apex, and eases back out on descent with continuous
        // branches (no wrap cuts). Flights staying above `min_zoom` don't blend.
        let apex_lock = match state.limits().bearing {
            crate::camera::BearingLimit::LockedBelow { min_zoom, bearing: locked_deg }
                if has_arc_apex && total_s > 0.0 =>
            {
                let locked = mln_style::math::deg2rad(locked_deg);
                let has_rotation = mln_style::math::wrap(path.from.bearing - locked, -PI, PI).abs() > 1e-6
                    || mln_style::math::wrap(path.to.bearing - locked, -PI, PI).abs() > 1e-6;
                (has_rotation && apex_apparent < min_zoom).then(|| {
                    let c = (r0.cosh() / crate::camera::zoom_scale(path.start_zoom - min_zoom)).max(1.0);
                    let d = c.acosh();
                    let k_enter = ((-r0 - d) / (rho * total_s)).clamp(0.0, 1.0);
                    let k_exit = ((-r0 + d) / (rho * total_s)).clamp(0.0, 1.0);
                    BearingLock {
                        enter: k_enter,
                        exit: k_exit,
                        locked,
                        first: normalize_angle(locked, path.from.bearing),
                        last: normalize_angle(locked, path.to.bearing),
                    }
                })
            }
            _ => None,
        };
        let flight =
            Self { rho, length: total_s, r0, span: w0, distance: u1, close: is_close, linear, lock: apex_lock };
        (flight, duration, apex_apparent)
    }

    fn along(&self, t: f64) -> f64 {
        if self.close || t == 1.0 {
            return t;
        }
        self.span * (self.r0.cosh() * (self.r0 + self.rho * (t * self.length)).tanh() - self.r0.sinh())
            / (self.rho * self.rho)
            / self.distance
    }
}

impl Path {
    pub(super) fn turn(view: &crate::camera::View, start: CenterAndBearing, end: CenterAndBearing) -> Self {
        let apparent_zoom = view.apparent_zoom();
        let current = Keyframe::of(view);
        Self {
            ground: GroundPath::Turn { start, end },
            flight: None,
            from: current,
            to: current,
            start_zoom: apparent_zoom,
            end_zoom: apparent_zoom,
        }
    }

    pub(super) fn share(&self, t: f64) -> f64 {
        self.flight.as_ref().map_or(t, |flight| flight.along(t))
    }

    pub(super) fn sample(&self, state: &TransformState, t: f64) -> Keyframe {
        if let GroundPath::Turn { start, end } = &self.ground {
            let camera = VerticalPerspectiveProjection::interpolate_camera(start, end, t);
            let center = state.constrained_center(&camera.center, state.view().zoom());
            return Keyframe {
                center: UnwrappedLatLng::as_given(center),
                zoom: TransformState::globe_zoom(self.start_zoom, center.latitude()),
                bearing: mln_style::math::deg2rad(camera.bearing),
                ..Keyframe::of(state.view())
            };
        }
        let (a, b) = (&self.from, &self.to);
        let travel = self.share(t);
        let along = if self.flight.as_ref().is_some_and(|f| f.close) && t != 1.0 { 0.0 } else { travel };
        let mix = |x, y| interpolate(&x, &y, t);
        let zoom = match &self.flight {
            Some(f) if !f.linear && !f.close => {
                let ratio = (f.r0 + f.rho * (t * f.length)).cosh() / f.r0.cosh();
                self.start_zoom + crate::camera::scale_zoom(ratio)
            }
            _ => mix(self.start_zoom, self.end_zoom),
        };
        let (center, zoom) = match &self.ground {
            GroundPath::Globe { anchored: true, .. } => {
                let center = state.view().center(WrapMode::Unwrapped);
                (Some(center), TransformState::globe_zoom(zoom, center.latitude()))
            }
            _ if t == 1.0 => (Some(b.center.unwrapped()), b.zoom),
            GroundPath::Globe { latitude, longitude, .. } => {
                let fraction = if self.flight.is_some() {
                    along
                } else {
                    let base = crate::camera::zoom_scale(self.end_zoom - self.start_zoom).clamp(0.5, 2.0);
                    t * base.powf(1.0 - t)
                };
                let center = VerticalPerspectiveProjection::interpolate_lat_lng(
                    &a.center.unwrapped(),
                    *latitude,
                    *longitude,
                    fraction,
                )
                .wrapped();
                let z = if self.flight.is_none() && a.zoom == b.zoom {
                    a.zoom
                } else {
                    TransformState::globe_zoom(zoom, center.latitude())
                };
                (Some(center), z)
            }
            GroundPath::Plane { world, start, end, scale } => {
                (frame_unproject(world, &interpolate(start, end, along), *scale, WrapMode::Unwrapped), zoom)
            }
            GroundPath::Turn { .. } => (Some(b.center.unwrapped()), b.zoom),
        };
        let bearing = match self.flight.as_ref().and_then(|f| f.lock) {
            Some(BearingLock { enter, exit, locked, first, last }) => {
                if t < enter && enter > 1e-9 {
                    interpolate(&a.bearing, &first, t / enter)
                } else if t > exit && 1.0 - exit > 1e-9 {
                    interpolate(&last, &b.bearing, (t - exit) / (1.0 - exit))
                } else {
                    locked
                }
            }
            None => mix(a.bearing, b.bearing),
        };
        Keyframe {
            center: center.map_or_else(|| state.view().center_unwrapped(), UnwrappedLatLng::as_given),
            zoom: if zoom.is_nan() { b.zoom } else { zoom },
            center_altitude: interpolate(&a.center_altitude, &b.center_altitude, along),
            bearing: mln_style::math::wrap(bearing, -PI, PI),
            padding: interpolate_edge_insets(&a.padding.unwrap_or_default(), &b.padding.unwrap_or_default(), t),
            pitch: mix(a.pitch, b.pitch),
            roll: mix(a.roll, b.roll),
            fov: mix(a.fov, b.fov),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Travel {
    Ease,
    Timed,
    Fly,
}

impl Transform {
    /// Change any combination of center, zoom, bearing, pitch and padding,
    /// with a smooth animation between old and new values. Omitted options
    /// keep their current animations and timing.
    #[cfg(test)]
    pub(crate) fn ease_to(&mut self, camera: &CameraOptions, animation: &AnimationOptions) -> CameraCommandId {
        self.command(|transform, cmd| transform.ease(cmd, camera, animation))
    }

    /// Eases the camera from its current pose into newly tightened limits
    /// (`BoundOptions::animation`), without snapping intermediate frames to
    /// the new limits until arrival.
    pub(crate) fn ease_to_limits(&mut self, camera: &CameraOptions, animation: &AnimationOptions) -> CameraCommandId {
        self.command(|transform, cmd| transform.ease_with(cmd, camera, animation, LimitSettle::Limits, None))
    }

    /// Smoothly eases bearing back to `target_bearing` degrees after an
    /// interactive zoom crosses below a bearing-lock threshold.
    pub(super) fn ease_bearing_return(
        &mut self,
        target_bearing: f64,
        duration: Duration,
        start: Option<mln_style::time::Instant>,
    ) {
        self.ease_with(
            Command::default(),
            &CameraOptions { bearing: Some(target_bearing), ..CameraOptions::default() },
            &AnimationOptions {
                duration: Some(duration),
                easing: Some(mln_style::unitbezier::UnitBezier::new(0.42, 0.0, 0.58, 1.0)),
                ..AnimationOptions::default()
            },
            LimitSettle::BearingReturn,
            start,
        );
    }

    pub(super) fn ease(&mut self, cmd: Command, input_camera: &CameraOptions, animation: &AnimationOptions) {
        self.ease_with(cmd, input_camera, animation, LimitSettle::None, None);
    }

    pub(super) fn ease_with(
        &mut self,
        cmd: Command,
        input_camera: &CameraOptions,
        animation: &AnimationOptions,
        settle: LimitSettle,
        start: Option<mln_style::time::Instant>,
    ) {
        let timed = settle == LimitSettle::None
            && !self.view().is_globe()
            && self.state.limits().bounds.is_none()
            && !self.is_gesture_in_progress()
            && animation.duration.is_some_and(|d| !d.is_zero())
            && animation.easing.is_none();
        self.plan(cmd, input_camera, animation, settle, start, if timed { Travel::Timed } else { Travel::Ease });
    }

    /// This method implements an “optimal path” animation, as detailed in:
    ///
    /// Van Wijk, Jarke J.; Nuij, Wim A. A. “Smooth and efficient zooming and
    /// panning.” INFOVIS ’03. pp. 15–22.
    /// <https://www.win.tue.nl/~vanwijk/zoompan.pdf#page=5>.
    ///
    /// Where applicable, local variable documentation begins with the
    /// associated variable or function in van Wijk (2003).
    #[cfg(test)]
    pub(crate) fn fly_to(
        &mut self,
        camera: &CameraOptions,
        animation: &AnimationOptions,
        linear_zoom_interpolation: bool,
    ) -> CameraCommandId {
        self.command(|transform, cmd| transform.fly(cmd, camera, animation, linear_zoom_interpolation))
    }

    pub(super) fn fly(
        &mut self,
        cmd: Command,
        input_camera: &CameraOptions,
        animation: &AnimationOptions,
        linear_zoom_interpolation: bool,
    ) {
        self.plan(
            cmd,
            input_camera,
            animation,
            LimitSettle::None,
            None,
            if linear_zoom_interpolation { Travel::Timed } else { Travel::Fly },
        );
    }

    /// Resolve focus and zoom together. Gesture lock decisions use the
    /// same destination as the command that moves the camera.
    pub(super) fn destination(
        &self,
        camera: &mut CameraOptions,
        elastic_axes: crate::camera::transform_state::ElasticAxes,
        immediate: bool,
        start_lat_lng: UnwrappedLatLng,
    ) -> (UnwrappedLatLng, f64) {
        let globe = self.view().is_globe();
        let mut zoom = match (camera.zoom, camera.center) {
            (Some(zoom), _) => zoom,
            (None, Some(center)) if globe => self.view().zoom_at_latitude(center.latitude()),
            _ => self.view().zoom(),
        };
        if !self.state.relaxes_screen_bounds(elastic_axes) {
            self.state.constrain_camera_and_zoom_to_bounds(camera, &mut zoom);
        } else if !elastic_axes.zoom
            && let Some(min_screen_zoom) = self.state.min_zoom_for_screen_bounds()
        {
            zoom = zoom.max(min_screen_zoom.min(self.state.limits().max_zoom));
        }

        let unwrapped_lat_lng = camera.center.unwrap_or(start_lat_lng.unwrapped());
        // On the globe the ease heads for the center the zoom it was given
        // allows, or else the zoom it starts from; its last
        // frame is bounded by the zoom it ends on.
        let lat_lng_end = UnwrappedLatLng::as_given(if elastic_axes.pan {
            if self.state.limits().bounds.is_none()
                && self.state.constrain_mode() != crate::camera::ConstrainMode::WidthAndHeight
                && !globe
            {
                self.view().world().wrap(unwrapped_lat_lng)
            } else {
                unwrapped_lat_lng
            }
        } else {
            self.state.constrained_center(
                &if self.state.limits().bounds.is_none() {
                    self.view().world().wrap(unwrapped_lat_lng)
                } else {
                    // The ease heads for the copy the bounds keep, not one a
                    // world away that every frame would clamp to an edge.
                    self.state.bounds_copy(&unwrapped_lat_lng).unwrapped()
                },
                if immediate || camera.zoom.is_some() { zoom } else { self.view().zoom() },
            )
        });

        // Constrain camera options.
        // The target is drawn in the projection the style gives at its zoom,
        // which the animation may cross into.
        let target_globe = self.is_globe_at_zoom(zoom);
        zoom = if elastic_axes.zoom {
            let phys_min = if target_globe {
                TransformState::globe_zoom(crate::camera::constants::MIN_ZOOM, lat_lng_end.latitude())
            } else {
                crate::camera::constraints::zoom_axis(&self.state, lat_lng_end.latitude(), false).phys_min
            };
            mln_style::math::clamp_f64(zoom, phys_min, crate::camera::constants::MAX_ZOOM)
        } else {
            mln_style::math::clamp_f64(
                zoom,
                self.state.min_zoom_at_latitude_with(lat_lng_end.latitude(), target_globe),
                self.state.limits().max_zoom,
            )
        };
        (lat_lng_end, zoom)
    }

    fn plan(
        &mut self,
        cmd: Command,
        input_camera: &CameraOptions,
        animation: &AnimationOptions,
        settle: LimitSettle,
        start: Option<mln_style::time::Instant>,
        travel: Travel,
    ) {
        if [input_camera.zoom, input_camera.bearing, input_camera.pitch, input_camera.roll, input_camera.fov]
            .into_iter()
            .flatten()
            .any(f64::is_nan)
            || (travel != Travel::Ease && self.view().size().is_empty())
        {
            self.end_unstarted(cmd.id, animation, TransitionOutcome::Cancelled);
            return;
        }
        if cmd.source == CameraChangeSource::Command && settle == LimitSettle::None {
            self.cancel_elastic_transitions();
        }
        let mut camera = *input_camera;
        let globe = self.view().is_globe();
        let duration = animation.duration.unwrap_or(Duration::ZERO);
        let elastic = settle == LimitSettle::Elastic;
        let interactive = cmd.source != CameraChangeSource::Command;
        let elastic_axes = crate::camera::transform_state::ElasticAxes {
            zoom: (elastic && self.state.limits().elasticity.zoom.is_enabled())
                || (interactive && self.is_elastic_zoom_active()),
            pan: (elastic && self.state.limits().elasticity.pan.is_enabled() && camera.center.is_some())
                || (interactive && self.is_elastic_pan_active()),
        };

        let is_immediate = animation.duration == Some(Duration::ZERO) || (travel == Travel::Ease && duration.is_zero());
        let mut start_lat_lng = self.view().center_unwrapped();
        let (lat_lng_end, zoom) = self.destination(&mut camera, elastic_axes, is_immediate, start_lat_lng);
        let padding = camera.padding.unwrap_or(self.view().padding());
        let mut bearing = match camera.bearing {
            Some(b) => mln_style::math::deg2rad(b),
            None => self.view().bearing_rad(),
        };
        let mut pitch = match camera.pitch {
            Some(p) => mln_style::math::deg2rad(p),
            None => self.view().pitch(),
        };
        let mut fov = match camera.fov {
            Some(f) => mln_style::math::deg2rad(f),
            None => self.view().fov(),
        };
        let center_alt = camera.center_altitude.unwrap_or(self.state.view().center_altitude());
        let roll = match camera.roll {
            Some(r) => mln_style::math::deg2rad(r),
            None => self.view().roll(),
        };

        let owns_zoom =
            travel == Travel::Fly || camera.zoom.is_some() || is_immediate || (globe && camera.center.is_some());
        let limit_zoom = if owns_zoom { zoom } else { self.end_zoom() };
        let limit_center =
            if camera.center.is_some() || is_immediate { lat_lng_end.unwrapped() } else { self.end_center() };
        let limit_lat = self.state.limits().bounds.map_or(limit_center, |b| b.constrain(&limit_center)).latitude();
        let limit_globe = self.is_globe_at_zoom(limit_zoom);
        let raw_pitch = pitch;
        let target_max_pitch = self.state.max_pitch_at(limit_zoom, limit_lat, limit_globe);
        if elastic && (camera.pitch.is_some() || self.is_elastic_pitch_active()) {
            pitch = self.elastic_pitch_axis(limit_zoom, limit_lat, limit_globe).clamp_elastic(pitch);
        } else {
            pitch = mln_style::math::clamp_f64(pitch, self.state.limits().min_pitch, target_max_pitch);
        }
        let pitch_clamped = !elastic
            && settle != LimitSettle::BearingReturn
            && (pitch - raw_pitch).abs() > 1e-12
            && (camera.pitch.is_some() || owns_zoom || camera.center.is_some() || !self.is_settling_limits());

        let locked_bearing = self.state.locked_bearing_at(limit_zoom, limit_lat, limit_globe);
        let mut bearing_clamped = false;
        if !elastic
            && let Some(locked_deg) = locked_bearing
            && (cmd.source == CameraChangeSource::Command || camera.bearing.is_some())
            && (camera.bearing.is_some() || owns_zoom || camera.center.is_some() || !self.is_settling_limits())
        {
            let target_bearing = mln_style::math::deg2rad(locked_deg);
            if mln_style::math::wrap(bearing - target_bearing, -PI, PI).abs() > 1e-12 {
                bearing = target_bearing;
                bearing_clamped = true;
            }
        }
        if cmd.source == CameraChangeSource::Command {
            self.bearing_locked = locked_bearing.is_some();
        }
        fov = mln_style::math::clamp_f64(fov, crate::camera::MIN_FIELD_OF_VIEW, crate::camera::MAX_FIELD_OF_VIEW);

        let moves_around_anchor = camera.anchor.is_some() && camera.center.is_none();
        // On the globe the zoom keeps the planet's size as the center's
        // latitude changes, and a zoom moves the center when it bounds it
        // closer to the equator, so an ease that moves the center sets both
        // (an anchored one gets its center from the anchor).
        let moves_center = input_camera.center.is_some() || lat_lng_end.wrapped() != start_lat_lng.wrapped();
        let mut fields = if travel != Travel::Ease {
            *input_camera
        } else if globe && moves_around_anchor {
            CameraOptions { zoom: Some(zoom), ..*input_camera }
        } else if globe && moves_center {
            CameraOptions { center: Some(lat_lng_end.unwrapped()), zoom: Some(zoom), ..*input_camera }
        } else {
            *input_camera
        };
        let mut implicit_zoom_fields = 0;
        if pitch_clamped {
            fields.pitch = Some(mln_style::math::rad2deg(pitch));
            if input_camera.pitch.is_none() {
                implicit_zoom_fields |= PITCH;
            }
        }
        if bearing_clamped {
            fields.bearing = Some(mln_style::math::rad2deg(bearing));
            if input_camera.bearing.is_none() {
                implicit_zoom_fields |= BEARING;
            }
        }

        // Zero-duration jumps skip path interpolation and track allocation
        // unless other tracks are also running over terrain (which shares
        // multi-track altitude pacing and gesture altitude-hold rules).
        let normalized_zoom = TransformState::apparent_zoom_for(zoom, lat_lng_end.latitude(), globe);
        if travel == Travel::Ease && duration == Duration::ZERO && (self.tracks.is_empty() || self.terrain.is_none()) {
            let (target_center, target_zoom) = if globe && moves_around_anchor {
                let adjusted = TransformState::globe_zoom(normalized_zoom, start_lat_lng.latitude());
                (start_lat_lng, adjusted)
            } else {
                (lat_lng_end, zoom)
            };
            let target_padding = if input_camera.padding.is_some() {
                interpolate_edge_insets(&self.state.view().padding(), &padding, 1.0)
            } else {
                Some(padding)
            };
            let target = Keyframe {
                center: target_center,
                zoom: target_zoom,
                bearing: mln_style::math::wrap(bearing, -PI, PI),
                pitch,
                roll,
                fov,
                center_altitude: center_alt,
                padding: target_padding,
            };
            self.apply_immediate(cmd, &fields, animation, &target, settle);
            return;
        }

        if travel != Travel::Ease && self.view().world().wraps() && self.state.limits().bounds.is_none() {
            start_lat_lng = UnwrappedLatLng::as_given(start_lat_lng.wrapped());
            start_lat_lng.unwrap_for_shortest_path(&lat_lng_end);
        } else if self.state.limits().bounds.is_none() && self.view().world().wraps() {
            if self.is_gesture_in_progress() {
                // If gesture in progress, we transfer the wrap rounds from the
                // end longitude into start, so the "scroll effect" of rounding
                // the world is the same while assuring the end longitude
                // remains wrapped.
                let wrap = camera.center.unwrap_or(start_lat_lng.unwrapped()).longitude() - lat_lng_end.longitude();
                start_lat_lng = UnwrappedLatLng::saturating(start_lat_lng.latitude(), start_lat_lng.longitude() - wrap);
            } else {
                // Find the shortest path otherwise.
                start_lat_lng.unwrap_for_shortest_path(&lat_lng_end);
            }
        }
        // Minimize rotation by taking the shorter path around the circle.
        bearing = normalize_angle(bearing, self.state.view().bearing_rad());

        // On the globe the zoom is eased in equator terms so the planet holds
        // its size as the latitude changes, and the center's longitude is
        // paced at 1 / cos(latitude), since a degree of longitude spans that
        // much less of the planet there, sped up ahead of a zoom in.
        let normalized_start_zoom = self.view().apparent_zoom();
        let ground = if globe {
            GroundPath::Globe {
                latitude: VerticalPerspectiveProjection::difference_of_angles_degrees(
                    start_lat_lng.latitude(),
                    lat_lng_end.latitude(),
                ),
                longitude: VerticalPerspectiveProjection::difference_of_angles_degrees(
                    start_lat_lng.longitude(),
                    lat_lng_end.longitude(),
                ),
                anchored: moves_around_anchor && travel == Travel::Ease,
            }
        } else {
            let scale = self.view().scale();
            let world = self.view().world();
            GroundPath::Plane {
                start: world.project(&start_lat_lng.unwrapped(), scale),
                end: world.project(&lat_lng_end.unwrapped(), scale),
                world: world.clone(),
                scale,
            }
        };
        let mut path = Path {
            ground,
            flight: None,
            start_zoom: normalized_start_zoom,
            end_zoom: normalized_zoom,
            from: Keyframe {
                center: start_lat_lng,
                bearing: normalize_angle(self.view().bearing_rad(), bearing),
                ..Keyframe::of(self.view())
            },
            to: Keyframe {
                center: lat_lng_end,
                zoom,
                bearing,
                pitch,
                roll,
                fov,
                center_altitude: center_alt,
                padding: Some(padding),
            },
        };
        let duration = if travel == Travel::Ease {
            duration
        } else {
            let (flight, duration, apex_apparent) =
                Flight::solve(&path, &self.state, animation, travel == Travel::Timed);
            // When a curved pitch limit or zoom-gated bearing limit dips along the
            // flight's zoom-out arc, owning `PITCH` / `BEARING` keeps the camera
            // within limits at the apex and restores orientation smoothly on
            // descent.
            let flight_dips_pitch = travel == Travel::Fly
                && f64::max(path.from.pitch, pitch) > self.state.limits().max_pitch_at(apex_apparent) + 1e-6;
            if flight_dips_pitch {
                fields.pitch = Some(mln_style::math::rad2deg(pitch));
                if input_camera.pitch.is_none() {
                    implicit_zoom_fields |= PITCH;
                }
            }
            if flight.lock.is_some() {
                fields.bearing = Some(mln_style::math::rad2deg(bearing));
                if input_camera.bearing.is_none() {
                    implicit_zoom_fields |= BEARING;
                }
            }
            path.flight = Some(flight);
            duration
        };
        self.start_path(
            cmd,
            &fields,
            animation,
            path,
            PathSpec { duration, flight: travel == Travel::Fly, implicit_zoom_fields, start, settle },
        );
    }
}
