//! Animated camera commands: easing and Van Wijk & Nuij flights.

use std::f64::consts::PI;
use std::time::Duration;

use mln_style::crs::WorldMapping;
use mln_style::geo::{UnwrappedLatLng, WrapMode};
use mln_style::geometry::Point;
use mln_style::interpolate::interpolate;

use super::motion::{Keyframe, LimitSettle, PathSpec};
use super::{
    BEARING, CameraCommandId, CenterAndBearing, Command, PITCH, Transform, camera_fields, frame_edge_insets,
    frame_unproject, nanos_from_secs, normalize_angle,
};
use crate::camera::transform_state::{AxisRegimes, Regime};
use crate::camera::{
    AnimationOptions, CameraOptions, TransformState, TransitionOutcome, VerticalPerspectiveProjection,
};
use crate::geo::{EdgeInsets, world_size};
use crate::map::events::CameraChangeSource;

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

pub(super) struct Path {
    ground: GroundPath,
    flight: Option<Flight>,
    from: Keyframe,
    to: Keyframe,
    start_zoom: f64,
    end_zoom: f64,
}

enum GroundPath {
    Plane { world: WorldMapping, start: Point<f64>, end: Point<f64>, scale: f64, lon_shift: f64 },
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

#[derive(Clone, Copy)]
struct BearingLock {
    enter: f64,
    exit: f64,
    locked: f64,
    first: f64,
    last: f64,
}

impl Flight {
    /// Solves the Van Wijk & Nuij flight curve, returning `(flight, duration, apex_apparent_zoom)`.
    fn solve(path: &Path, state: &TransformState, animation: &AnimationOptions, linear: bool) -> (Self, Duration, f64) {
        let padding = path.to.padding.unwrap_or_default();
        let size = state.view().size();
        let w0 = f64::max(
            f64::from(size.width) - padding.left - padding.right,
            f64::from(size.height) - padding.top - padding.bottom,
        );
        let w1 = w0 / crate::camera::zoom_scale(path.end_zoom - path.start_zoom);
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

        let mut rho = 1.42;
        let lat = path.to.center.latitude();
        if matches!(path.ground, GroundPath::Globe { .. }) {
            let floor = TransformState::apparent_zoom_for(
                f64::max(animation.min_zoom.unwrap_or(state.min_zoom()), state.min_zoom()),
                lat,
                true,
            )
            .min(path.start_zoom)
            .min(path.end_zoom);
            let min_zoom = mln_style::math::clamp_f64(
                floor,
                TransformState::apparent_zoom_for(state.min_zoom_at_latitude(lat), lat, true),
                TransformState::apparent_zoom_for(state.limits().max_zoom, lat, true),
            );
            if u1 != 0.0 {
                rho = f64::min(rho, (w0 / crate::camera::zoom_scale(min_zoom - path.start_zoom) / u1 * 2.0).sqrt());
            }
        } else if animation.min_zoom.is_some() || linear {
            let min_zoom = mln_style::math::clamp_f64(
                mln_style::math::fmin(
                    animation.min_zoom.unwrap_or(path.from.zoom),
                    mln_style::math::fmin(path.from.zoom, path.to.zoom),
                ),
                state.min_zoom_at_latitude(lat),
                state.limits().max_zoom,
            );
            rho = if u1 == 0.0 {
                1.0
            } else {
                (w0 / crate::camera::zoom_scale(min_zoom - path.from.zoom) / u1 * 2.0).sqrt()
            };
        }

        let rho2 = rho * rho;
        let r = |sign: f64, w: f64| {
            let b = (w1 * w1 - w0 * w0 + sign * rho2 * rho2 * u1 * u1) / (2.0 * w * rho2 * u1);
            ((b * b + 1.0).sqrt() - b).ln()
        };
        let (r0, r1) = if u1 == 0.0 { (f64::INFINITY, f64::INFINITY) } else { (r(1.0, w0), r(-1.0, w1)) };
        let close = u1.abs() < 1e-6 || !r0.is_finite() || !r1.is_finite();
        let total_s = if close { (w1 / w0).ln().abs() / rho } else { (r1 - r0) / rho };

        let duration = animation.duration.unwrap_or_else(|| {
            nanos_from_secs(total_s / animation.velocity.map_or(1.2, |v| v / rho)).unwrap_or_default()
        });
        let duration = match animation.max_duration {
            Some(max) if !linear && duration > max => Duration::ZERO,
            _ => duration,
        };

        let has_arc_apex = !linear && !close && r0 < 0.0 && r1 > 0.0;
        let apex_apparent = if has_arc_apex {
            path.start_zoom + crate::camera::scale_zoom(1.0 / r0.cosh())
        } else {
            path.start_zoom.min(path.end_zoom)
        };

        let lock = match state.limits().bearing {
            crate::camera::BearingLimit::LockedBelow { min_zoom, bearing: locked_deg }
                if has_arc_apex && total_s > 0.0 && apex_apparent < min_zoom =>
            {
                let locked = mln_style::math::deg2rad(locked_deg);
                let rotates = mln_style::math::wrap(path.from.bearing - locked, -PI, PI).abs() > 1e-6
                    || mln_style::math::wrap(path.to.bearing - locked, -PI, PI).abs() > 1e-6;
                rotates.then(|| {
                    let d = (r0.cosh() / crate::camera::zoom_scale(path.start_zoom - min_zoom)).max(1.0).acosh();
                    BearingLock {
                        enter: ((-r0 - d) / (rho * total_s)).clamp(0.0, 1.0),
                        exit: ((-r0 + d) / (rho * total_s)).clamp(0.0, 1.0),
                        locked,
                        first: normalize_angle(locked, path.from.bearing),
                        last: normalize_angle(locked, path.to.bearing),
                    }
                })
            }
            _ => None,
        };
        (Self { rho, length: total_s, r0, span: w0, distance: u1, close, linear, lock }, duration, apex_apparent)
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
        let z = view.apparent_zoom();
        let cur = Keyframe::of(view);
        Self { ground: GroundPath::Turn { start, end }, flight: None, from: cur, to: cur, start_zoom: z, end_zoom: z }
    }

    pub(super) fn share(&self, t: f64) -> f64 {
        self.flight.as_ref().map_or(t, |f| f.along(t))
    }

    pub(super) fn shift_longitude(&mut self, delta: f64) {
        let shift_ll = |ll: mln_style::geo::LatLng| {
            mln_style::geo::LatLng::saturating(ll.latitude(), ll.longitude() + delta, WrapMode::Unwrapped)
        };
        self.from.center = UnwrappedLatLng::as_given(shift_ll(self.from.center.unwrapped()));
        self.to.center = UnwrappedLatLng::as_given(shift_ll(self.to.center.unwrapped()));
        match &mut self.ground {
            GroundPath::Plane { lon_shift, .. } => *lon_shift += delta,
            GroundPath::Globe { .. } => {}
            GroundPath::Turn { start, end } => {
                start.center = shift_ll(start.center);
                end.center = shift_ll(end.center);
            }
        }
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
                self.start_zoom + crate::camera::scale_zoom((f.r0 + f.rho * (t * f.length)).cosh() / f.r0.cosh())
            }
            _ => mix(self.start_zoom, self.end_zoom),
        };
        let (center, zoom) = match &self.ground {
            GroundPath::Globe { anchored: true, .. } => {
                let c = state.view().center(WrapMode::Unwrapped);
                (Some(c), TransformState::globe_zoom(zoom, c.latitude()))
            }
            _ if t == 1.0 => (Some(b.center.unwrapped()), b.zoom),
            GroundPath::Globe { latitude, longitude, .. } => {
                let frac = if self.flight.is_some() {
                    along
                } else {
                    t * crate::camera::zoom_scale(self.end_zoom - self.start_zoom).clamp(0.5, 2.0).powf(1.0 - t)
                };
                let c = VerticalPerspectiveProjection::interpolate_lat_lng(
                    &a.center.unwrapped(),
                    *latitude,
                    *longitude,
                    frac,
                );
                let z = if self.flight.is_none() && a.zoom == b.zoom {
                    a.zoom
                } else {
                    TransformState::globe_zoom(zoom, c.latitude())
                };
                (Some(c), z)
            }
            GroundPath::Plane { world, start, end, scale, lon_shift } => (
                frame_unproject(world, &interpolate(start, end, along), *scale, WrapMode::Unwrapped).map(|ll| {
                    if *lon_shift == 0.0 {
                        ll
                    } else {
                        mln_style::geo::LatLng::saturating(
                            ll.latitude(),
                            ll.longitude() + *lon_shift,
                            WrapMode::Unwrapped,
                        )
                    }
                }),
                zoom,
            ),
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
    #[cfg(test)]
    pub(crate) fn ease_to(&mut self, camera: &CameraOptions, animation: &AnimationOptions) -> CameraCommandId {
        self.command(|transform, cmd| transform.ease(cmd, camera, animation))
    }

    pub(crate) fn ease_to_limits(&mut self, camera: &CameraOptions, animation: &AnimationOptions) -> CameraCommandId {
        self.command(|transform, cmd| transform.ease_with(cmd, camera, animation, LimitSettle::Limits, None))
    }

    pub(super) fn ease_bearing_return(
        &mut self,
        target_bearing: f64,
        duration: Duration,
        start: Option<mln_style::time::Instant>,
    ) {
        self.ease_with(
            Command::default(),
            &CameraOptions { bearing: Some(target_bearing), ..Default::default() },
            &AnimationOptions {
                duration: Some(duration),
                easing: Some(mln_style::unitbezier::UnitBezier::new(0.42, 0.0, 0.58, 1.0)),
                ..Default::default()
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

    #[cfg(test)]
    pub(crate) fn fly_to(
        &mut self,
        camera: &CameraOptions,
        animation: &AnimationOptions,
        linear: bool,
    ) -> CameraCommandId {
        self.command(|transform, cmd| transform.fly(cmd, camera, animation, linear))
    }

    pub(super) fn fly(
        &mut self,
        cmd: Command,
        input_camera: &CameraOptions,
        animation: &AnimationOptions,
        linear: bool,
    ) {
        self.plan(
            cmd,
            input_camera,
            animation,
            LimitSettle::None,
            None,
            if linear { Travel::Timed } else { Travel::Fly },
        );
    }

    /// Resolves focus and zoom together against bounds and projection limits.
    pub(super) fn destination(
        &self,
        camera: &mut CameraOptions,
        regimes: AxisRegimes,
        immediate: bool,
        start_lat_lng: UnwrappedLatLng,
    ) -> (UnwrappedLatLng, f64) {
        let globe = self.view().is_globe();
        let mut zoom = match (camera.zoom, camera.center) {
            (Some(zoom), _) => zoom,
            (None, Some(center)) if globe => self.view().zoom_at_latitude(center.latitude()),
            _ => self.view().zoom(),
        };
        if !self.state.relaxes_screen_bounds(regimes) {
            self.state.constrain_camera_and_zoom_to_bounds(camera, &mut zoom);
        } else if regimes.zoom == Regime::Resting
            && let Some(min_screen_zoom) = self.state.min_zoom_for_screen_bounds()
        {
            zoom = zoom.max(min_screen_zoom.min(self.state.limits().max_zoom));
        }

        let unwrapped = camera.center.unwrap_or(start_lat_lng.unwrapped());
        let copy = self.state.bounds_copy(&unwrapped).unwrapped();
        let lat_lng_end = UnwrappedLatLng::as_given(if regimes.pan == Regime::Resting {
            self.state
                .constrained_center(&copy, if immediate || camera.zoom.is_some() { zoom } else { self.view().zoom() })
        } else {
            unwrapped
        });

        let target_globe = self.is_globe_at_zoom(zoom);
        let zoom_dom = crate::camera::constraints::zoom_axis(
            &self.state,
            lat_lng_end.latitude(),
            target_globe,
            self.state.relaxes_screen_bounds(regimes),
        );
        zoom =
            if regimes.zoom == Regime::Resting { zoom_dom.clamp_resting(zoom) } else { zoom_dom.clamp_physical(zoom) };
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
        let regimes = self.command_regimes(cmd.source, settle, camera_fields(&camera));

        let is_immediate = animation.duration == Some(Duration::ZERO) || (travel == Travel::Ease && duration.is_zero());
        let mut start_lat_lng = self.view().center_unwrapped();
        let (lat_lng_end, zoom) = self.destination(&mut camera, regimes, is_immediate, start_lat_lng);
        let padding = camera.padding.unwrap_or(self.view().padding());
        let mut bearing = camera.bearing.map_or_else(|| self.view().bearing_rad(), mln_style::math::deg2rad);
        let mut pitch = camera.pitch.map_or_else(|| self.view().pitch(), mln_style::math::deg2rad);
        let fov = mln_style::math::clamp_f64(
            camera.fov.map_or_else(|| self.view().fov(), mln_style::math::deg2rad),
            crate::camera::MIN_FIELD_OF_VIEW,
            crate::camera::MAX_FIELD_OF_VIEW,
        );
        let center_alt = camera.center_altitude.unwrap_or(self.view().center_altitude());
        let roll = camera.roll.map_or_else(|| self.view().roll(), mln_style::math::deg2rad);

        let owns_zoom =
            travel == Travel::Fly || camera.zoom.is_some() || is_immediate || (globe && camera.center.is_some());
        let limit_zoom = if owns_zoom { zoom } else { self.end_zoom() };
        let limit_center =
            if camera.center.is_some() || is_immediate { lat_lng_end.unwrapped() } else { self.end_center() };
        let limit_lat = self.state.limits().bounds.map_or(limit_center, |b| b.constrain(&limit_center)).latitude();
        let limit_globe = self.is_globe_at_zoom(limit_zoom);

        let raw_pitch = pitch;
        pitch = if regimes.pitch == Regime::Elastic {
            self.elastic_pitch_axis(limit_zoom, limit_lat, limit_globe).clamp_elastic(pitch)
        } else {
            mln_style::math::clamp_f64(
                pitch,
                self.state.limits().min_pitch,
                self.state.max_pitch_at(limit_zoom, limit_lat, limit_globe),
            )
        };
        let moves_limits = owns_zoom || camera.center.is_some() || !self.is_settling_limits();
        let pitch_clamped = !elastic
            && settle != LimitSettle::BearingReturn
            && (pitch - raw_pitch).abs() > 1e-12
            && (camera.pitch.is_some() || moves_limits);

        let locked_bearing = self.state.locked_bearing_at(limit_zoom, limit_lat, limit_globe);
        let mut bearing_clamped = false;
        if !elastic
            && let Some(locked_deg) = locked_bearing
            && (cmd.source == CameraChangeSource::Command || camera.bearing.is_some())
            && (camera.bearing.is_some() || moves_limits)
        {
            let target_bearing = mln_style::math::deg2rad(locked_deg);
            if mln_style::math::wrap(bearing - target_bearing, -PI, PI).abs() > 1e-12 {
                bearing = target_bearing;
                bearing_clamped = true;
            }
        }
        if cmd.source == CameraChangeSource::Command {
            self.bearing_latch.set(locked_bearing.is_some());
        }

        let moves_around_anchor = camera.anchor.is_some() && camera.center.is_none();
        let moves_center = input_camera.center.is_some() || lat_lng_end.wrapped() != start_lat_lng.wrapped();
        let mut fields = if travel == Travel::Ease && globe && moves_around_anchor {
            CameraOptions { zoom: Some(zoom), ..*input_camera }
        } else if travel == Travel::Ease && globe && moves_center {
            CameraOptions { center: Some(lat_lng_end.unwrapped()), zoom: Some(zoom), ..*input_camera }
        } else {
            *input_camera
        };
        let mut implicit_zoom_fields = 0;
        let claim = |fields: &mut CameraOptions, implicit: &mut u16, is_pitch: bool, rad: f64| {
            let deg = mln_style::math::rad2deg(rad);
            if is_pitch {
                fields.pitch = Some(deg);
                if input_camera.pitch.is_none() {
                    *implicit |= PITCH;
                }
            } else {
                fields.bearing = Some(deg);
                if input_camera.bearing.is_none() {
                    *implicit |= BEARING;
                }
            }
        };
        if pitch_clamped {
            claim(&mut fields, &mut implicit_zoom_fields, true, pitch);
        }
        if bearing_clamped {
            claim(&mut fields, &mut implicit_zoom_fields, false, bearing);
        }

        let normalized_zoom = TransformState::apparent_zoom_for(zoom, lat_lng_end.latitude(), globe);
        if travel == Travel::Ease && duration.is_zero() && (self.tracks.is_empty() || self.terrain.is_none()) {
            let (target_center, target_zoom) = if globe && moves_around_anchor {
                (start_lat_lng, TransformState::globe_zoom(normalized_zoom, start_lat_lng.latitude()))
            } else {
                (lat_lng_end, zoom)
            };
            let target_padding = if input_camera.padding.is_some() {
                interpolate_edge_insets(&self.view().padding(), &padding, 1.0)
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

        // The camera lands on the center it was given, by the shortest path:
        // the start moves to the copy of the world nearest that center, which
        // draws the same. A gesture's own moves stay in the copy it is in.
        if self.state.moves_between_copies() && (travel != Travel::Ease || cmd.source == CameraChangeSource::Command) {
            start_lat_lng.unwrap_for_shortest_path(&lat_lng_end);
        }
        bearing = normalize_angle(bearing, self.view().bearing_rad());

        let ground = if globe {
            GroundPath::Globe {
                latitude: lat_lng_end.latitude() - start_lat_lng.latitude(),
                longitude: lat_lng_end.longitude() - start_lat_lng.longitude(),
                anchored: moves_around_anchor && travel == Travel::Ease,
            }
        } else {
            let (scale, world) = (self.view().scale(), self.view().world());
            GroundPath::Plane {
                start: world.project(&start_lat_lng.unwrapped(), scale),
                end: world.project(&lat_lng_end.unwrapped(), scale),
                world: world.clone(),
                scale,
                lon_shift: 0.0,
            }
        };
        let mut path = Path {
            ground,
            flight: None,
            start_zoom: self.view().apparent_zoom(),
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
            if travel == Travel::Fly
                && f64::max(path.from.pitch, pitch) > self.state.limits().max_pitch_at(apex_apparent) + 1e-6
            {
                claim(&mut fields, &mut implicit_zoom_fields, true, pitch);
            }
            if flight.lock.is_some() {
                claim(&mut fields, &mut implicit_zoom_fields, false, bearing);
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
