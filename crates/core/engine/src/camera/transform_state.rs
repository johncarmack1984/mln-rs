use constants::TILE_SIZE_D;
use glam::{DQuat, DVec3};
use mln_style::constants;
use mln_style::crs::{WorldBox, WorldMapping};
use mln_style::error::Error;
use mln_style::geo::{LatLng, LatLngBounds, UnwrappedLatLng, WrapMode};
use mln_style::geometry::Point;
use mln_style::size::Size;

use crate::camera::camera::{CameraOptions, FreeCameraOptions};
use crate::camera::camera_limits::CameraLimits;
use crate::camera::camera_pose::CameraPose;
use crate::camera::camera_projection::CameraProjection;
use crate::camera::constraints::{
    MAX_ELASTIC_GLOBE_LAT, MAX_ELASTIC_MERCATOR_LAT, clamp_pan_pixels, focus_pixels, min_scale_for_mode,
    min_zoom_for_screen_bounds, screen_inset_ranges, zoom_axis,
};
use crate::camera::ground::GroundHit;
use crate::camera::map_view::ViewProjection;
use crate::camera::mode::ConstrainMode;
use crate::camera::vertical_perspective_projection::VerticalPerspectiveProjection;
use crate::camera::view::{NorthOrientation, View, ViewParams, max_mercator_horizon_angle, scale_zoom, zoom_scale};
use crate::geo::{EdgeInsets, ScreenCoordinate, world_size};

/// Where a non-Mercator world keeps the center: `bounds` as a box in its world
/// square, or the projection's valid world box without bounds (or for bounds
/// that the projection has no place for).
fn center_world_box(world: &WorldMapping, bounds: Option<&LatLngBounds>) -> WorldBox {
    let valid = world.valid_world_box();
    let Some(bounds) = bounds else {
        return valid;
    };
    if world.is_mercator() {
        return valid;
    }
    let world_box = world.lng_lat_box_to_world_box(bounds);
    let WorldBox { min, max } = world_box;
    if [min.x, min.y, max.x, max.y].iter().all(|edge| edge.is_finite()) { world_box } else { valid }
}

/// Camera properties applied together in one [`TransformState::place_camera`]
/// rebuild.
#[derive(Clone, Copy, Default)]
pub(crate) struct CameraPlacement {
    pub(crate) padding: Option<EdgeInsets>,
    pub(crate) fov: Option<f64>,
    /// Clockwise bearing in radians.
    pub(crate) bearing: Option<f64>,
    pub(crate) roll: Option<f64>,
    pub(crate) pitch: Option<f64>,
    pub(crate) center_altitude: Option<f64>,
    pub(crate) lat_lng_zoom: Option<(UnwrappedLatLng, f64)>,
}

/// Which spatial/zoom axes temporarily relax clamping from resting limits to
/// their physical envelopes during interactive elastic gestures or springs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ElasticAxes {
    pub(crate) zoom: bool,
    pub(crate) pan: bool,
}

impl ElasticAxes {
    pub(crate) const NONE: Self = Self { zoom: false, pan: false };
}

/// A map's camera with the limits that constrain it: the [`View`] it shows
/// now, and the bounds, zoom, pitch and field of view it may move within.
///
/// Setters ignore numbers that aren't finite.
#[derive(Clone, Debug, PartialEq)]
pub struct TransformState {
    view: View,
    limits: CameraLimits,
    /// Where a world that doesn't wrap keeps the center, in its world square:
    /// the bounds' box, or the whole square.
    center_world_box: WorldBox,
}

impl Default for TransformState {
    fn default() -> Self {
        TransformState::new(ConstrainMode::HeightOnly)
    }
}

impl TransformState {
    #[must_use]
    pub(crate) fn new(constrain_mode: ConstrainMode) -> Self {
        TransformState {
            view: View::new(ViewParams::new()),
            limits: CameraLimits { constrain_mode, ..CameraLimits::default() },
            center_world_box: WorldBox::FULL,
        }
    }

    /// A state that shows `params` within `limits`, as they are.
    pub(crate) fn from_parts(params: ViewParams, limits: &CameraLimits) -> Self {
        let center_world_box = center_world_box(params.projection.world(), limits.bounds.as_ref());
        let mut state = TransformState { view: View::new(params), limits: *limits, center_world_box };
        state.update(|_| ());
        state
    }

    /// The view the camera shows now.
    #[must_use]
    pub fn view(&self) -> &View {
        &self.view
    }

    #[must_use]
    pub(crate) fn center_world_box(&self) -> WorldBox {
        self.center_world_box
    }

    /// Changes the view's parameters with `change`, and remakes the view if
    /// they changed.
    fn update(&mut self, change: impl FnOnce(&mut ViewParams)) {
        let mut params = self.view.params().clone();
        change(&mut params);
        params.center_wrap = if params.projection.globe_transition() > 0.0 && self.limits.bounds.is_none() {
            WrapMode::Wrapped
        } else {
            WrapMode::Unwrapped
        };
        if params != *self.view.params() {
            self.view.replace(params);
        }
    }

    // MARK: - Projection

    /// Sets what the view draws in: a built-in projection, as the style
    /// evaluates it at the zoom, or a registered projection. The center and
    /// orientation keep their values as far as the new projection's limits
    /// allow.
    pub fn set_projection(&mut self, projection: ViewProjection) {
        if self.reproject(projection) {
            self.clamp_orientation_now(true, true);
        }
    }

    /// Change the world while retaining the geographic focus. The caller
    /// chooses orientation limits only once the destination is known.
    pub(crate) fn reproject(&mut self, projection: ViewProjection) -> bool {
        if projection == self.view.params().projection {
            return false;
        }
        let mut center = self.view.center_unwrapped();
        let zoom = self.view.zoom();
        if !self.project_focus(projection, &mut center) {
            return false;
        }
        self.set_lat_lng_zoom(&center, zoom);
        true
    }

    /// Select the world copy before placing the focus at its destination zoom.
    /// A globe can accumulate full turns. Only geographic bounds carry
    /// those turns onto a flat map.
    pub(crate) fn project_focus(&mut self, projection: ViewProjection, center: &mut UnwrappedLatLng) -> bool {
        if projection == self.view.params().projection {
            return false;
        }
        let world_changed = projection.world() != self.view.world();
        let leaves_globe = self.view.is_globe() && projection.globe_transition() == 0.0;
        if leaves_globe && !world_changed && self.limits.bounds.is_none() {
            *center = UnwrappedLatLng::as_given(center.wrapped());
        }
        // A globe chooses its nearest turn relative to the old focus.
        // Express that focus in the destination world before placing it.
        let focus = world_changed
            .then(|| projection.world().project_from_center(&self.view.center(WrapMode::Unwrapped), 1.0 / TILE_SIZE_D));
        self.update(|p| {
            p.projection = projection;
            if let Some(focus) = focus {
                p.pose.focus = if focus.x.is_finite() && focus.y.is_finite() { focus } else { Point::default() };
            }
        });
        if world_changed {
            self.center_world_box = center_world_box(self.view.world(), self.limits.bounds.as_ref());
        }
        world_changed || leaves_globe
    }

    // MARK: - Free camera

    fn update_state_from_camera(&mut self, camera: &CameraPose) {
        let position = camera.position;
        let DVec3 { x: dx, y: dy, z: dz } = camera.forward();

        let (new_roll, mut new_pitch, new_angle) = camera.orientation_angles();
        let new_bearing = -new_angle;
        new_pitch = mln_style::math::clamp_f64(new_pitch, self.limits.min_pitch, self.limits.max_pitch.max());

        // The zoom from the camera's altitude, and how far along its line of
        // sight the ground is.
        let center_distance = self.view.camera_to_center_distance();
        let zoom;
        let travel;
        if dz < -1.0e-9 && position.z > 1.0e-9 && new_pitch <= max_mercator_horizon_angle() {
            zoom = (center_distance / (position.z / new_pitch.cos() * TILE_SIZE_D)).log2();
            travel = -position.z / dz;
        } else {
            zoom = 14.0;
            let new_scale = mln_style::math::clamp_f64(2.0f64.powf(zoom), self.min_scale(), self.max_scale());
            travel = center_distance / new_scale / TILE_SIZE_D;
        }

        let world_point = Point::new(position.x + dx * travel, position.y + dy * travel);
        let Ok(center) = self.view.world().lat_lng_from_world(&world_point) else {
            return;
        };
        let zoom = f64::min(zoom, self.limits.max_zoom);
        self.set_lat_lng_zoom(&UnwrappedLatLng::as_given(center), zoom);

        let landed_center = self.view.center(WrapMode::Unwrapped);
        // The meters of the center, where the limits put it.
        let world_z = position.z + dz * travel;
        let alt_m = world_z * self.view.world().height_meters_per_world_unit(&landed_center);
        self.set_center_altitude(alt_m);
        self.set_bearing_rad(new_bearing);
        self.set_pitch(new_pitch);
        self.set_roll(new_roll);
        self.clamp_orientation_now(true, true);
    }

    /// `position` with its altitude clamped to the zoom range, or `None` for
    /// a position that isn't a number.
    fn constrained_camera_position(&self, position: DVec3) -> Option<DVec3> {
        if position.is_nan() {
            return None;
        }
        let max_world_size = world_size(2.0f64.powf(self.limits.max_zoom));
        let min_world_size = world_size(2.0f64.powf(self.min_zoom()));
        let dist_to_center = self.view.camera_to_center_distance();
        Some(DVec3::new(
            position.x,
            position.y,
            mln_style::math::clamp_f64(position.z, dist_to_center / max_world_size, dist_to_center / min_world_size),
        ))
    }

    /// `orientation` without the twist that a map's camera can't take, or
    /// `None` for an orientation that isn't a rotation or that looks along
    /// its up direction.
    fn constrained_camera_orientation(orientation: DQuat) -> Option<DQuat> {
        if orientation.is_nan() || orientation.length() == 0.0 {
            return None;
        }
        let unit_quat = orientation.normalize();
        CameraPose::orientation_from_frame(unit_quat * DVec3::NEG_Z, unit_quat * DVec3::NEG_Y)
    }

    pub(crate) fn set_free_camera_options(&mut self, options: &FreeCameraOptions) -> bool {
        if !self.is_valid() {
            return false;
        }

        let mut camera = self.view.camera_pose();
        let mut changed = false;
        if let Some(orientation) = options.orientation
            && orientation != camera.orientation
            && let Some(orientation) = Self::constrained_camera_orientation(orientation)
        {
            camera.orientation = orientation;
            changed = true;
        }

        if let Some(position) = options.position
            && position != camera.position
            && let Some(position) = self.constrained_camera_position(position)
        {
            camera.position = position;
            changed = true;
        }

        if changed {
            self.update_state_from_camera(&camera);
        }
        changed
    }

    // MARK: - Dimensions

    pub fn set_size(&mut self, size: Size) {
        self.update(|p| p.size = size);
    }

    pub(crate) fn set_frustum_offset(&mut self, frustum_offset: &EdgeInsets) {
        self.update(|p| p.frustum_offset = *frustum_offset);
    }

    pub(crate) fn set_north_orientation(&mut self, orientation: NorthOrientation) {
        self.update(|p| p.north_orientation = orientation);
    }

    #[must_use]
    pub(crate) fn constrain_mode(&self) -> ConstrainMode {
        self.limits.constrain_mode
    }

    pub(crate) fn set_center_clamped_to_ground(&mut self, clamped: bool) {
        self.update(|p| p.center_clamped_to_ground = clamped);
    }

    #[cfg(test)]
    pub(crate) fn set_padding(&mut self, padding: &EdgeInsets) {
        self.update(|p| p.pose.padding = *padding);
    }

    // MARK: - Camera options

    /// The camera, with `padding` in place of its own if given.
    #[must_use]
    pub(crate) fn camera_options(&self, padding: Option<EdgeInsets>) -> CameraOptions {
        let mut camera = self.view.camera();
        if let Some(padding) = padding {
            camera.padding = padding;
        }
        CameraOptions::from(camera)
    }

    // MARK: - Zoom

    /// Lowest zoom allowed with the map centered at this latitude: the globe
    /// lets the zoom fall below `min_zoom()` toward the poles by the
    /// anchored-zoom adjustment, so the planet keeps its size on screen.
    #[must_use]
    pub(crate) fn min_zoom_at_latitude(&self, latitude: f64) -> f64 {
        self.min_zoom_at_latitude_with(latitude, self.view.is_globe())
    }

    /// [`min_zoom_at_latitude`](Self::min_zoom_at_latitude) for a
    /// camera on the globe or not, whatever the current projection.
    #[must_use]
    pub(crate) fn min_zoom_at_latitude_with(&self, latitude: f64, globe: bool) -> f64 {
        if !globe {
            return self.min_zoom();
        }
        // The globe's constraint never raises the scale, whichever projection
        // the map is in now.
        Self::globe_zoom(scale_zoom(self.min_scale()), latitude)
    }

    /// The center `constrain` would settle on for this one at this zoom: on
    /// the globe the zoom decides how close to a pole the center can be.
    #[must_use]
    pub(crate) fn constrained_center(&self, lat_lng: &LatLng, zoom: f64) -> LatLng {
        if self.constrain_mode() == ConstrainMode::None || !self.view.is_globe() {
            return *lat_lng;
        }
        let max_latitude = VerticalPerspectiveProjection::max_latitude(
            &self.view,
            mln_style::math::clamp_f64(zoom, self.min_zoom_at_latitude(lat_lng.latitude()), self.limits.max_zoom),
        );
        LatLng::saturating(
            mln_style::math::clamp_f64(lat_lng.latitude(), -max_latitude, max_latitude),
            lat_lng.longitude(),
            WrapMode::Unwrapped,
        )
    }

    // MARK: - Limits

    /// The zoom against which dynamic pitch and bearing limits are evaluated:
    /// equator-normalized zoom on the globe, and the camera zoom on flat and
    /// registered projections.
    #[must_use]
    pub(crate) fn apparent_zoom_for(zoom: f64, latitude: f64, globe: bool) -> f64 {
        if globe { zoom - VerticalPerspectiveProjection::planet_scale(latitude).log2() } else { zoom }
    }

    /// The camera's current apparent zoom.
    #[must_use]
    pub(crate) fn apparent_zoom(&self) -> f64 {
        self.view.apparent_zoom()
    }

    /// Public zoom of a globe with this apparent zoom at the given latitude.
    pub(crate) fn globe_zoom(apparent: f64, latitude: f64) -> f64 {
        apparent + VerticalPerspectiveProjection::planet_scale(latitude).log2()
    }

    /// Resting maximum pitch (in radians) at `(zoom, latitude, globe)`.
    #[must_use]
    pub(crate) fn max_pitch_at(&self, zoom: f64, latitude: f64, globe: bool) -> f64 {
        self.limits.max_pitch_at(Self::apparent_zoom_for(zoom, latitude, globe))
    }

    /// Resting maximum pitch (in radians) at the camera's current state.
    #[must_use]
    pub(crate) fn max_pitch_now(&self) -> f64 {
        self.limits.max_pitch_at(self.apparent_zoom())
    }

    /// Locked bearing in degrees at `(zoom, latitude, globe)`, or `None` when
    /// bearing is unconstrained there.
    #[must_use]
    pub(crate) fn locked_bearing_at(&self, zoom: f64, latitude: f64, globe: bool) -> Option<f64> {
        self.limits.bearing.locked_bearing_at(Self::apparent_zoom_for(zoom, latitude, globe))
    }

    /// Locked bearing in clockwise radians at `(zoom, latitude, globe)`, or
    /// `None` when bearing is unconstrained there.
    #[must_use]
    pub(crate) fn locked_bearing_rad_at(&self, zoom: f64, latitude: f64, globe: bool) -> Option<f64> {
        self.limits.bearing.locked_bearing_rad_at(Self::apparent_zoom_for(zoom, latitude, globe))
    }

    /// Whether the bearing limit locks the bearing at the camera's current
    /// apparent zoom.
    #[must_use]
    pub(crate) fn is_bearing_locked_now(&self) -> bool {
        self.limits.bearing.locked_bearing_at(self.apparent_zoom()).is_some()
    }

    /// The limits the camera moves within.
    #[must_use]
    pub fn limits(&self) -> &CameraLimits {
        &self.limits
    }

    /// Validates and stores `limits` without moving the camera. Callers that
    /// jump or animate the camera inside newly tightened limits use this so
    /// the move runs once.
    pub(crate) fn set_limits_deferred(&mut self, limits: &CameraLimits) -> Result<(bool, bool), Error> {
        let limits = limits.validated()?;
        // The view can't zoom out past the zoom at which the world fills it
        // under the new constrain mode.
        let least_scale = min_scale_for_mode(&self.view, limits.constrain_mode, zoom_scale(limits.min_zoom));
        if zoom_scale(limits.max_zoom) < least_scale {
            return Err(Error::invalid_argument("the maximum zoom must be at least the least zoom the view allows"));
        }
        let bounds_changed = limits.bounds != self.limits.bounds;
        let constrain_changed = limits.constrain_mode != self.limits.constrain_mode;
        self.limits = limits;
        if bounds_changed {
            self.center_world_box = center_world_box(self.view.world(), self.limits.bounds.as_ref());
            self.update(|_| ());
        }
        Ok((bounds_changed, constrain_changed))
    }

    /// Clamps pitch (when `enforce_pitch`) and bearing (when `enforce_bearing`)
    /// against the limits at the current landed pose.
    pub(crate) fn clamp_orientation_now(&mut self, enforce_pitch: bool, enforce_bearing: bool) {
        if enforce_pitch {
            let clamped_pitch =
                mln_style::math::clamp_f64(self.view.pitch(), self.limits.min_pitch, self.max_pitch_now());
            if (clamped_pitch - self.view.pitch()).abs() > 1e-12 {
                self.set_pitch(clamped_pitch);
            }
        }
        if enforce_bearing
            && let Some(locked) = self.locked_bearing_rad_at(
                self.view.zoom(),
                self.view.center(WrapMode::Unwrapped).latitude(),
                self.view.is_globe(),
            )
            && mln_style::math::wrap(self.view.bearing_rad() - locked, -std::f64::consts::PI, std::f64::consts::PI)
                .abs()
                > 1e-12
        {
            self.set_bearing_rad(locked);
        }
    }

    /// Clamps the camera's current pose strictly inside `self.limits` using
    /// the same positional, zoom, pitch, and bearing constraints as placement.
    /// Returns whether the view changed.
    pub(crate) fn clamp_to_limits(&mut self) -> bool {
        let before = self.view.params().clone();
        self.set_lat_lng_zoom(&self.view.center_unwrapped(), self.view.zoom());
        self.clamp_orientation_now(true, true);
        *self.view.params() != before
    }

    /// Sets the limits the camera moves within, clamped to what any map
    /// allows (see `CameraLimits::validated`), and moves the center into
    /// new bounds. `Err`, changing nothing, for limits that leave the camera
    /// nowhere to go.
    #[expect(
        clippy::large_types_passed_by_value,
        reason = "CameraLimits is Copy and part of the public TransformState API"
    )]
    pub fn set_limits(&mut self, limits: CameraLimits) -> Result<(), Error> {
        let (bounds_changed, constrain_changed) = self.set_limits_deferred(&limits)?;
        if bounds_changed {
            let lat_lng = self.view.center_unwrapped();
            let zoom = self.view.zoom();
            self.set_lat_lng_zoom(&lat_lng, zoom);
            self.update(|_| ());
        } else if constrain_changed {
            self.constrain_position(self.view.scale());
        }
        Ok(())
    }

    fn min_scale(&self) -> f64 {
        zoom_scale(self.limits.min_zoom)
    }

    fn max_scale(&self) -> f64 {
        zoom_scale(self.limits.max_zoom)
    }

    /// The lowest zoom the constrain mode allows: the minimum zoom, raised
    /// so that the view shows no area off the world.
    #[must_use]
    pub fn min_zoom(&self) -> f64 {
        let min_scale = self.min_scale();
        let floor = min_scale_for_mode(&self.view, self.constrain_mode(), min_scale);
        if floor == min_scale { self.limits.min_zoom } else { scale_zoom(floor) }
    }

    /// Whether `ConstrainMode::Screen` bounds clamping should be relaxed for
    /// `elastic` (either pan is elastic, or zoom is elastic with pan elasticity
    /// enabled so pinching out past screen bounds can rubber-band).
    #[must_use]
    pub(crate) fn relaxes_screen_bounds(&self, elastic: ElasticAxes) -> bool {
        elastic.pan || (elastic.zoom && self.limits.elasticity.pan.is_enabled())
    }

    // MARK: - Rotation

    /// Sets the map's rotation in clockwise radians.
    pub(crate) fn set_bearing_rad(&mut self, bearing: f64) {
        if bearing.is_finite() {
            self.update(|p| p.pose.bearing = bearing);
        }
    }

    /// Sets the map's rotation, in radians counterclockwise: the negated
    /// bearing.
    pub fn set_angle(&mut self, angle: f64) {
        self.set_bearing_rad(-angle);
    }

    #[cfg(test)]
    pub(crate) fn set_fov(&mut self, fov: f64) {
        if fov.is_finite() {
            self.update(|p| p.pose.fov = fov);
        }
    }

    pub(crate) fn set_roll(&mut self, roll: f64) {
        if roll.is_finite() {
            self.update(|p| p.pose.roll = roll);
        }
    }

    pub fn set_pitch(&mut self, pitch: f64) {
        if pitch.is_finite() {
            self.update(|p| p.pose.pitch = pitch);
        }
    }

    pub fn set_camera_projection(&mut self, projection: CameraProjection) {
        if projection.is_finite() {
            self.update(|p| p.camera_projection = projection);
        }
    }

    // MARK: - Validity

    /// Whether the view shows anything and its scale is within the zoom
    /// range. Toward the poles the globe goes below the minimum scale;
    /// `set_lat_lng_zoom` holds it to the floor there.
    #[must_use]
    pub(crate) fn is_valid(&self) -> bool {
        let scale = self.view.scale();
        self.view.is_valid()
            && (if self.view.is_globe() { scale > 0.0 } else { scale >= self.min_scale() })
            && scale <= self.max_scale()
    }

    // MARK: - Constraints

    /// In [`ConstrainMode::Screen`], the scale and center that keep the
    /// lat/lng bounds on the screen at `scale`: the center only if it had to
    /// move. Other modes return `scale` unchanged and no center.
    #[must_use]
    pub(crate) fn constrain_screen(&self, scale: f64) -> (f64, Option<UnwrappedLatLng>) {
        if self.constrain_mode() != ConstrainMode::Screen {
            return (scale, None);
        }
        let mut zoom = scale_zoom(scale);
        let mut options = CameraOptions::default();
        self.constrain_camera_and_zoom_to_bounds(&mut options, &mut zoom);
        (zoom_scale(zoom), options.center.map(UnwrappedLatLng::as_given))
    }

    /// Moves the camera to the position nearest its own at `scale` that the
    /// constrain mode allows.
    pub(crate) fn constrain_position(&mut self, scale: f64) {
        let mode = self.constrain_mode();
        let scale = min_scale_for_mode(&self.view, mode, scale);
        let ws = world_size(scale);
        if !(scale > 0.0 && ws.is_finite()) {
            return;
        }
        let focus = self.view.params().pose.focus;
        let (u, v) = (focus.x * ws, focus.y * ws);
        if !(u.is_finite() && v.is_finite()) {
            return;
        }
        let (cu, cv) = clamp_pan_pixels(&self.view, &self.limits, self.center_world_box, scale, u, v, false);
        let next = Point::new(cu / ws, cv / ws);
        if next.x.is_finite() && next.y.is_finite() {
            self.update(|p| {
                p.pose.scale = scale;
                p.pose.focus = next;
            });
        }
    }

    pub(crate) fn constrain_camera_and_zoom_to_bounds(
        &self,
        requested_camera: &mut CameraOptions,
        requested_zoom: &mut f64,
    ) {
        let Some(bounds) = self.limits.bounds else {
            return;
        };
        if self.constrain_mode() != ConstrainMode::Screen {
            return;
        }

        if let Some(center) = &mut requested_camera.center {
            *center = self.bounds_copy(center).unwrapped();
        }
        let view = &self.view;
        let current_center = view.center_unwrapped();
        let requested = *requested_zoom;

        // Resolve the scale first. A screen edge and an elastic wall use
        // the same inset interval at that scale, even when max zoom leaves
        // too little room for a whole viewport.
        if let Some(floor) = self.min_zoom_for_screen_bounds() {
            *requested_zoom = requested_zoom.max(floor.min(self.limits.max_zoom));
        }
        // When the viewport fills one dimension, keep the current focus
        // along the other, up to the nearer edge of its allowed interval.
        let raised = *requested_zoom - requested > 1e-6;
        let center_lat_lng = if raised {
            current_center.unwrapped()
        } else {
            requested_camera.center.unwrap_or(current_center.unwrapped())
        };
        let scale = zoom_scale(*requested_zoom);
        let Some((u, v)) = focus_pixels(view, &center_lat_lng, scale) else { return };
        let ((u_min, u_max), (v_min, v_max)) = screen_inset_ranges(view, self.center_world_box, &bounds, scale);
        let (cu, cv) = (mln_style::math::clamp_f64(u, u_min, u_max), mln_style::math::clamp_f64(v, v_min, v_max));
        if raised || (u, v) != (cu, cv) {
            requested_camera.anchor = None;
            requested_camera.center =
                Some(view.world().unproject_from_center(&Point::new(cu, cv), scale, WrapMode::Unwrapped));
        }
    }

    /// The copy of `lat_lng` nearest the bounds, in a world that wraps:
    /// centers can arrive wrapped while bounds across the antimeridian reach
    /// past 180 degrees. In a world that doesn't wrap, a longitude a turn
    /// away is another place, and `lat_lng` stays as it is.
    #[must_use]
    pub(crate) fn bounds_copy(&self, lat_lng: &LatLng) -> UnwrappedLatLng {
        match &self.limits.bounds {
            Some(bounds) if self.view.world().wraps() => bounds.nearest_copy(lat_lng),
            _ => UnwrappedLatLng::as_given(*lat_lng),
        }
    }

    /// The lowest zoom `ConstrainMode::Screen` allows: the one at which the
    /// lat/lng bounds fill the screen, which
    /// [`constrain_camera_and_zoom_to_bounds`](Self::constrain_camera_and_zoom_to_bounds)
    /// raises lower zooms to. `None` in the other modes or without bounds.
    #[must_use]
    pub(crate) fn min_zoom_for_screen_bounds(&self) -> Option<f64> {
        min_zoom_for_screen_bounds(&self.view, &self.limits, self.center_world_box)
    }

    // MARK: - Moving the camera

    /// Recenter the map so that the given coordinate is located at the given
    /// point on screen.
    /// Fails with [`ErrorKind::InvalidArgument`](mln_style::error::ErrorKind) for a
    /// NaN or infinite anchor.
    #[cfg(test)]
    pub(crate) fn move_lat_lng(&mut self, lat_lng: &LatLng, anchor: &ScreenCoordinate) -> Result<(), Error> {
        self.move_lat_lng_at(lat_lng, anchor, 0.0)
    }

    /// Recenters the map so that `lat_lng`, `height` meters above sea level,
    /// is at `anchor`, a point measured from the bottom edge (y up): the
    /// center moves across the ground, with the zoom, the angles and the
    /// center's altitude kept. At height 0 it is
    /// [`move_lat_lng`](Self::move_lat_lng). The globe turns to hold
    /// `lat_lng` on the sphere `height` meters above sea level, keeping the
    /// planet's size on the screen. Fails as `move_lat_lng` does.
    #[cfg(test)]
    pub(crate) fn move_lat_lng_at(
        &mut self,
        lat_lng: &LatLng,
        anchor: &ScreenCoordinate,
        height: f64,
    ) -> Result<(), Error> {
        self.hold_location(lat_lng, &self.view.invert_y(*anchor), height, ElasticAxes::NONE)
    }

    /// Move the focus to hold the elevated location under a top-left pixel.
    pub(crate) fn hold_location(
        &mut self,
        lat_lng: &LatLng,
        anchor: &ScreenCoordinate,
        height: f64,
        elastic: ElasticAxes,
    ) -> Result<(), Error> {
        let view = &self.view;
        if view.is_globe() {
            if let Some(center) =
                VerticalPerspectiveProjection::center_for_location_at_point(view, lat_lng, anchor, height)
            {
                self.move_on_globe(center, elastic);
            }
            return Ok(());
        }
        let center = self.center_for_lat_lng_at(lat_lng, anchor, height)?;
        // Wrapped, as an ease leaves it, unless bounds (or elastic
        // WidthAndHeight overscroll) keep it in their range.
        let target = UnwrappedLatLng::as_given(
            if self.limits.bounds.is_none() && !(elastic.pan && self.constrain_mode() == ConstrainMode::WidthAndHeight)
            {
                self.view.world().wrap(center)
            } else {
                center
            },
        );
        let zoom = self.view.zoom();
        self.set_position(&target, zoom, elastic);
        Ok(())
    }

    /// The center, unwrapped and before the limits constrain it, that puts
    /// `lat_lng`, `height` meters above sea level, at `anchor` (y down) on a
    /// Mercator view: the current center moved across the ground by as far
    /// as `lat_lng` is from the location the line of sight through `anchor`
    /// meets at that height. On the
    /// globe it is the center that holds `lat_lng` on the sphere at that
    /// height, or fails where none does; before the globe has a size, its
    /// points are Mercator's, as
    /// [`crate::camera::View::screen_coordinate_to_lat_lng_at`] reads them. Fails as
    /// [`move_lat_lng_at`](Self::move_lat_lng_at) does.
    pub(crate) fn center_for_lat_lng_at(
        &self,
        lat_lng: &LatLng,
        anchor: &ScreenCoordinate,
        height: f64,
    ) -> Result<LatLng, Error> {
        let view = &self.view;
        if view.is_globe() && !view.size().is_empty() {
            return VerticalPerspectiveProjection::center_for_location_at_point(view, lat_lng, anchor, height)
                .ok_or_else(|| Error::invalid_argument("no center holds the location at the point"));
        }
        let scale = view.scale();
        let world = view.world();
        let center_coord = world.project(&view.center(WrapMode::Unwrapped), scale);
        let lat_lng_coord = world.project(lat_lng, scale);
        let anchor_coord = world.project(&view.location_at_pixel(anchor, height, WrapMode::Unwrapped)?, scale);
        world.unproject(
            &Point::new(
                center_coord.x + lat_lng_coord.x - anchor_coord.x,
                center_coord.y + lat_lng_coord.y - anchor_coord.y,
            ),
            scale,
            WrapMode::Unwrapped,
        )
    }

    /// Move the focus while preserving the apparent radius of the globe.
    pub(crate) fn move_on_globe(&mut self, center: LatLng, elastic: ElasticAxes) {
        let (center, zoom) = self.globe_position(center, elastic);
        self.set_position(&center, zoom, elastic);
    }

    /// A bounded focus and its zoom at the current apparent globe size.
    pub(crate) fn globe_position(&self, center: LatLng, elastic: ElasticAxes) -> (UnwrappedLatLng, f64) {
        let target = if elastic.pan { center } else { self.constrained_center(&center, self.view.zoom()) };
        (UnwrappedLatLng::as_given(target), self.view.zoom_at_latitude(target.latitude()))
    }

    fn lat_lng_zoom_params(
        &self,
        lat_lng: &UnwrappedLatLng,
        zoom: f64,
        elastic: ElasticAxes,
    ) -> Option<(f64, Point<f64>)> {
        if !zoom.is_finite() {
            return None;
        }
        let world = self.view.world();
        let globe = self.view.is_globe();
        let lat_lng = lat_lng.unwrapped();
        let mut constrained = if elastic.pan && world.is_mercator() {
            let max_lat = if globe {
                VerticalPerspectiveProjection::max_latitude(&self.view, zoom).max(MAX_ELASTIC_GLOBE_LAT)
            } else {
                MAX_ELASTIC_MERCATOR_LAT
            };
            LatLng::saturating(
                mln_style::math::clamp_f64(lat_lng.latitude(), -max_lat, max_lat),
                lat_lng.longitude(),
                WrapMode::Unwrapped,
            )
        } else if !elastic.pan
            && (world.is_mercator() || world.wraps())
            && let Some(bounds) = &self.limits.bounds
        {
            bounds.constrain(&lat_lng)
        } else {
            lat_lng
        };
        // The globe's tile cover picks each tile's wrap from the center, so a
        // center that jumped a whole world at the antimeridian would re-key
        // every tile; keep it on the copy nearest the current one.
        if globe && self.limits.bounds.is_none() {
            let current = self.view.center(WrapMode::Unwrapped).longitude();
            if current.is_finite() {
                let turns = ((current - constrained.longitude()) / constants::DEGREES_MAX).round();
                constrained = LatLng::saturating(
                    constrained.latitude(),
                    constrained.longitude() + turns * constants::DEGREES_MAX,
                    WrapMode::Unwrapped,
                );
            }
        }

        let zoom_dom = zoom_axis(self, constrained.latitude(), self.relaxes_screen_bounds(elastic));
        let clamped_zoom = if elastic.zoom { zoom_dom.clamp_physical(zoom) } else { zoom_dom.clamp_resting(zoom) };
        let scale = zoom_scale(clamped_zoom);
        let ws = world_size(scale);
        let (mut u, mut v) = focus_pixels(&self.view, &constrained, scale)?;

        if !elastic.pan {
            (u, v) = clamp_pan_pixels(
                &self.view,
                &self.limits,
                self.center_world_box,
                scale,
                u,
                v,
                !self.relaxes_screen_bounds(elastic),
            );
        } else if !world.is_mercator() {
            let valid = world.valid_world_box();
            if !world.wraps() {
                u = mln_style::math::clamp_f64(u, (valid.min.x - 0.5) * ws, (valid.max.x - 0.5) * ws);
            }
            v = mln_style::math::clamp_f64(v, (valid.min.y - 0.5) * ws, (valid.max.y - 0.5) * ws);
        }
        Some((scale, Point::new(u / ws, v / ws)))
    }

    pub fn set_lat_lng_zoom(&mut self, lat_lng: &UnwrappedLatLng, zoom: f64) {
        self.set_position(lat_lng, zoom, ElasticAxes::NONE);
    }

    /// Place a geographic focus at a public zoom, respecting the active elastic axes.
    pub(crate) fn set_position(&mut self, lat_lng: &UnwrappedLatLng, zoom: f64, elastic: ElasticAxes) {
        if let Some((scale, focus)) = self.lat_lng_zoom_params(lat_lng, zoom, elastic) {
            self.update(|p| {
                p.pose.scale = scale;
                p.pose.focus = focus;
            });
        }
    }

    /// Resolve the whole placement under one envelope. While easing into
    /// tighter limits, only physical bounds apply to the intermediate pose.
    pub(crate) fn place_camera(&mut self, placement: CameraPlacement, elastic: ElasticAxes, settling: bool) {
        let position = placement.lat_lng_zoom.and_then(|(lat_lng, zoom)| {
            if !settling {
                return self.lat_lng_zoom_params(&lat_lng, zoom, elastic);
            }
            if !zoom.is_finite() {
                return None;
            }
            let min_zoom = if self.view.is_globe() {
                Self::globe_zoom(crate::camera::constants::MIN_ZOOM, lat_lng.latitude())
            } else {
                crate::camera::constants::MIN_ZOOM
            };
            let scale = zoom_scale(mln_style::math::clamp_f64(zoom, min_zoom, crate::camera::constants::MAX_ZOOM));
            let focus = self.view.world().project_from_center(&lat_lng.unwrapped(), 1.0 / TILE_SIZE_D);
            (focus.x.is_finite() && focus.y.is_finite()).then_some((scale, focus))
        });
        self.update(|p| {
            if let Some(padding) = placement.padding {
                p.pose.padding = padding;
            }
            if let Some(fov) = placement.fov.filter(|value| value.is_finite()) {
                p.pose.fov = fov;
            }
            if let Some(bearing) = placement.bearing.filter(|value| value.is_finite()) {
                p.pose.bearing = bearing;
            }
            if let Some(roll) = placement.roll.filter(|value| value.is_finite()) {
                p.pose.roll = roll;
            }
            if let Some(pitch) = placement.pitch.filter(|value| value.is_finite()) {
                p.pose.pitch = pitch;
            }
            if let Some(alt_m) = placement.center_altitude.filter(|value| value.is_finite()) {
                p.pose.center_altitude = alt_m;
            }
            if let Some((scale, focus)) = position {
                p.pose.scale = scale;
                p.pose.focus = focus;
            }
        });
    }

    /// Sets the center's altitude, in meters, which then holds through
    /// changes of the zoom and the center.
    pub(crate) fn set_center_altitude(&mut self, alt_m: f64) {
        if !alt_m.is_finite() {
            return;
        }
        self.update(|p| p.pose.center_altitude = alt_m);
    }

    /// Sets the lowest ground near the center while terrain draws, in
    /// meters, exaggerated, or `None` without terrain. With it, the view's
    /// near and far planes fit raised and sunken ground; without it, they
    /// fit the flat map. A height that isn't finite changes nothing.
    pub(crate) fn set_terrain_min_elevation(&mut self, min_elevation: Option<f64>) {
        if min_elevation.is_some_and(|min| !min.is_finite()) {
            return;
        }
        self.update(|p| p.terrain_min_elevation = min_elevation);
    }

    /// Raises the eye by `lift` meters straight up, still looking at the
    /// center at its altitude: keeps the center, its altitude, the bearing
    /// and the roll, and solves the pitch and the zoom that put the eye there,
    /// looking from the raised eye to the center, within the limits. Heights
    /// convert to pixels at the center's latitude. On the globe it solves in
    /// the plane of the center's vertical, which the eye is near wherever it
    /// can come near the ground. Returns whether the view changed; while the
    /// view shows nothing, it doesn't.
    pub(crate) fn raise_eye(&mut self, lift: f64) -> bool {
        let view = &self.view;
        if !lift.is_finite() || !view.is_valid() {
            return false;
        }
        // The eye's offset from the center, in pixels at the zoom: across
        // the ground, and up.
        let distance = view.camera_to_center_distance();
        let across = view.pitch().sin() * distance;
        let up = view.pitch().cos() * distance + lift / Self::height_meters_per_pixel(view);
        let raised = across.hypot(up);
        if raised == 0.0 {
            return false;
        }
        let zoom = view.zoom() + (distance / raised).log2();
        let center = view.center_unwrapped();
        let raw_pitch = across.atan2(up);
        let before = view.params().clone();
        self.set_lat_lng_zoom(&center, zoom);
        self.set_pitch(raw_pitch);
        self.clamp_orientation_now(true, true);
        *self.view.params() != before
    }

    /// Moves the center along the view onto `hit`, the ground its line of
    /// sight meets, with the eye, the pitch and the bearing kept: the center
    /// stands as far along the view as `hit` is from the eye, at the height
    /// the view reaches there, and the zoom follows from that distance.
    /// Distances across
    /// the ground convert to meters at `hit`'s latitude, so where the
    /// center's latitude was another, the center lands off `hit` by that
    /// share of the distance between the latitudes' scales.
    ///
    /// On the globe the center moves along the line from the eye through
    /// the center at its altitude, as far as `hit`, raised along its
    /// vertical, is from the eye along it; it stands that far above the
    /// sea-level sphere, and the zoom puts the eye that far from it. The
    /// pitch and the bearing are
    /// kept, which turns the eye about the new center by the angle between
    /// the centers' verticals: under a meter where the camera is low enough
    /// to meet terrain.
    ///
    /// Returns whether it moved the center there. It leaves the state as it
    /// is while the view shows nothing, where `hit` isn't in front of the
    /// eye, and where the limits would move the zoom or the center: the zoom
    /// range, the bounds, and in [`ConstrainMode::Screen`] the bounds the
    /// screen must stay within.
    pub(crate) fn recenter_on(&mut self, hit: &GroundHit) -> bool {
        let view = &self.view;
        if !view.is_valid() {
            return false;
        }
        let recentered =
            if view.is_globe() { Self::recentered_on_sphere(view, hit) } else { self.recentered_on_plane(hit) };
        let Some((center, altitude, zoom)) = recentered else { return false };

        let mut moved = self.clone();
        moved.set_center_altitude(altitude);
        moved.set_lat_lng_zoom(&center, zoom);
        // The limits clamp what they refuse, and the screen's bounds move it.
        let landed = moved.view.center(WrapMode::Unwrapped);
        let refused = (moved.view.zoom() - zoom).abs() > 1e-9
            || (landed.latitude() - center.latitude()).abs() > 1e-9
            || (landed.longitude() - center.longitude()).abs() > 1e-9
            || moved.view.pitch() > moved.max_pitch_now() + 1e-9
            || moved.locked_bearing_rad_at(moved.view.zoom(), landed.latitude(), moved.view.is_globe()).is_some_and(
                |locked| {
                    mln_style::math::wrap(
                        moved.view.bearing_rad() - locked,
                        -std::f64::consts::PI,
                        std::f64::consts::PI,
                    )
                    .abs()
                        > 1e-6
                },
            );
        if refused {
            return false;
        }
        *self = moved;
        true
    }

    /// The center, its altitude and the zoom of [`Self::recenter_on`] on a
    /// flat view, Mercator or a registered projection, before the limits.
    fn recentered_on_plane(&self, hit: &GroundHit) -> Option<(UnwrappedLatLng, f64, f64)> {
        let view = &self.view;
        let mapping = view.world();
        let eye = view.eye_position();
        let forward = view.camera_pose().forward();
        // Meters per world unit at zoom 0 at `hit`, at the scale of heights.
        let meters = mapping.height_meters_per_world_unit(&hit.location(mapping, WrapMode::Unwrapped));
        let to_hit = DVec3::new((hit.world.x - eye.x) * meters, (hit.world.y - eye.y) * meters, hit.height - eye.z);
        let distance = to_hit.dot(forward);
        if !(distance.is_finite() && distance > 0.0) {
            return None;
        }
        let world = Point::new(eye.x + forward.x * distance / meters, eye.y + forward.y * distance / meters);
        let center = mapping.unproject(&world, 1.0 / TILE_SIZE_D, WrapMode::Unwrapped).ok()?;
        // Wrapped, as move_lat_lng leaves it, unless bounds keep it in their
        // range.
        let center =
            UnwrappedLatLng::as_given(if self.limits.bounds.is_none() { mapping.wrap(center) } else { center });
        let zoom = scale_zoom(view.camera_to_center_distance() * meters / distance / TILE_SIZE_D);
        Some((center, eye.z + forward.z * distance, zoom))
    }

    /// The center, its altitude and the zoom of [`Self::recenter_on`] on the
    /// globe, before the limits, in unit-sphere space. The center keeps the
    /// world copy nearest the current one, as the globe's moves do.
    fn recentered_on_sphere(view: &View, hit: &GroundHit) -> Option<(UnwrappedLatLng, f64, f64)> {
        let radius = |height: f64| 1.0 + height / VerticalPerspectiveProjection::GLOBE_RADIUS_METERS;
        let eye = view.globe_camera_position();
        let center = VerticalPerspectiveProjection::surface_vector(&view.center(WrapMode::Unwrapped))
            * radius(view.center_altitude());
        let forward = (center - eye).normalize();
        let target = VerticalPerspectiveProjection::surface_vector(&hit.location(view.world(), WrapMode::Unwrapped))
            * radius(hit.height);
        let distance = (target - eye).dot(forward);
        if !(distance.is_finite() && distance > 0.0) {
            return None;
        }
        let point = eye + forward * distance;
        let length = point.length();
        let location = VerticalPerspectiveProjection::surface_vector_to_lat_lng(point / length)?;
        let location = UnwrappedLatLng::as_given(view.lat_lng_near_center(&location));
        let radius_at_zoom_0 = VerticalPerspectiveProjection::globe_radius_pixels(world_size(1.0), location.latitude());
        let zoom = scale_zoom(view.camera_to_center_distance() / distance / radius_at_zoom_0);
        Some((location, (length - 1.0) * VerticalPerspectiveProjection::GLOBE_RADIUS_METERS, zoom))
    }

    /// Meters per pixel at the zoom of a height at the center: on Mercator
    /// the view's, and on the globe those of its sphere, which it raises
    /// heights on.
    fn height_meters_per_pixel(view: &View) -> f64 {
        if view.is_globe() {
            let latitude = view.center(WrapMode::Unwrapped).latitude();
            VerticalPerspectiveProjection::GLOBE_RADIUS_METERS
                / VerticalPerspectiveProjection::globe_radius_pixels(world_size(view.scale()), latitude)
        } else {
            view.meters_per_pixel()
        }
    }
}

#[cfg(test)]
#[path = "transform_state_test.rs"]
mod transform_state_test;
