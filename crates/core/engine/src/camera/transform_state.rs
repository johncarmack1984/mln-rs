use constants::TILE_SIZE_D;
use glam::{DQuat, DVec3};
use mln_style::constants;
use mln_style::crs::{WorldBox, WorldMapping};
use mln_style::error::Error;
use mln_style::geo::{LatLng, LatLngBounds, UnwrappedLatLng, WrapMode};
use mln_style::geometry::Point;
use mln_style::size::Size;

use crate::camera::camera::{CameraOptions, FreeCameraOptions};
use crate::camera::camera_limits::{BearingLimit, CameraLimits};
use crate::camera::camera_pose::CameraPose;
use crate::camera::camera_projection::CameraProjection;
use crate::camera::constraints::{
    MAX_ELASTIC_GLOBE_LAT, clamp_pan_pixels, focus_pixels, min_scale_for_mode, min_zoom_for_screen_bounds,
    screen_inset_ranges, zoom_axis,
};
use crate::camera::ground::GroundHit;
use crate::camera::map_view::ViewProjection;
use crate::camera::mode::ConstrainMode;
use crate::camera::vertical_perspective_projection::VerticalPerspectiveProjection;
use crate::camera::view::{NorthOrientation, View, ViewParams, max_mercator_horizon_angle, scale_zoom, zoom_scale};
use crate::geo::{EdgeInsets, ScreenCoordinate, world_size};

const BEARING_LOCK_HYSTERESIS: f64 = 0.25;

fn center_world_box(world: &WorldMapping, bounds: Option<&LatLngBounds>) -> WorldBox {
    let valid = world.valid_world_box();
    let Some(bounds) = bounds else { return valid };
    let b = world.lng_lat_box_to_world_box(bounds);
    if [b.min.x, b.min.y, b.max.x, b.max.y].iter().all(|v| v.is_finite()) { b } else { valid }
}

/// Camera properties applied together in one [`TransformState::place_camera`] rebuild.
#[derive(Clone, Copy, Default)]
pub(crate) struct CameraPlacement {
    pub(crate) padding: Option<EdgeInsets>,
    pub(crate) fov: Option<f64>,
    pub(crate) bearing: Option<f64>,
    pub(crate) roll: Option<f64>,
    pub(crate) pitch: Option<f64>,
    pub(crate) center_altitude: Option<f64>,
    pub(crate) lat_lng_zoom: Option<(UnwrappedLatLng, f64)>,
}

/// Limit enforcement rule for a single camera axis during placement.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Regime {
    #[default]
    Resting,
    Elastic,
    Exempt,
}

/// Per-axis limit rules passed to [`TransformState::place_camera`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct AxisRegimes {
    pub(crate) pan: Regime,
    pub(crate) zoom: Regime,
    pub(crate) pitch: Regime,
    pub(crate) bearing: Regime,
}

impl AxisRegimes {
    pub(crate) const RESTING: Self =
        Self { pan: Regime::Resting, zoom: Regime::Resting, pitch: Regime::Resting, bearing: Regime::Resting };
    pub(crate) const EXEMPT: Self =
        Self { pan: Regime::Exempt, zoom: Regime::Exempt, pitch: Regime::Exempt, bearing: Regime::Exempt };

    pub(crate) fn merge(self, other: Self) -> Self {
        Self {
            pan: self.pan.max(other.pan),
            zoom: self.zoom.max(other.zoom),
            pitch: self.pitch.max(other.pitch),
            bearing: self.bearing.max(other.bearing),
        }
    }

    pub(crate) const fn is_elastic(self) -> bool {
        matches!(self.pan, Regime::Elastic)
            || matches!(self.zoom, Regime::Elastic)
            || matches!(self.pitch, Regime::Elastic)
            || matches!(self.bearing, Regime::Elastic)
    }

    pub(crate) const fn is_exempt(self) -> bool {
        matches!(self.pan, Regime::Exempt) || matches!(self.zoom, Regime::Exempt)
    }
}

/// Hysteresis latch for [`BearingLimit`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct BearingLatch {
    locked: bool,
}

impl BearingLatch {
    pub(crate) fn from_state(state: &TransformState) -> Self {
        Self { locked: state.is_bearing_locked_now() }
    }

    pub(crate) const fn is_locked(self) -> bool {
        self.locked
    }

    pub(crate) fn eval_at(self, limit: BearingLimit, zoom: f64, lat: f64, globe: bool) -> Option<f64> {
        let z = TransformState::apparent_zoom_for(zoom, lat, globe);
        match limit {
            BearingLimit::Free => None,
            BearingLimit::Locked { bearing } => Some(bearing),
            BearingLimit::LockedBelow { min_zoom, bearing } => {
                (z < if self.locked { min_zoom + BEARING_LOCK_HYSTERESIS } else { min_zoom }).then_some(bearing)
            }
        }
    }

    pub(crate) fn latch(&mut self, state: &TransformState, elastic_zoom: bool) -> Option<f64> {
        let (lat, globe) = (state.view.center(WrapMode::Unwrapped).latitude(), state.view.is_globe());
        let zoom = if elastic_zoom {
            state.view.zoom().max(zoom_axis(state, lat, globe, false).rest_min)
        } else {
            state.view.zoom()
        };
        let locked = self.eval_at(state.limits.bearing, zoom, lat, globe);
        self.locked = locked.is_some();
        locked
    }

    pub(crate) fn locked_rad(self, state: &TransformState) -> Option<f64> {
        let (lat, globe) = (state.view.center(WrapMode::Unwrapped).latitude(), state.view.is_globe());
        self.locked
            .then(|| self.eval_at(state.limits.bearing, state.view.zoom(), lat, globe).map(mln_style::math::deg2rad))
            .flatten()
    }

    pub(crate) fn sync(&mut self, state: &TransformState) {
        self.locked = state.is_bearing_locked_now();
    }

    pub(crate) fn set(&mut self, locked: bool) {
        self.locked = locked;
    }
}

/// A map's camera view together with its active [`CameraLimits`].
/// Non-finite inputs to setters are ignored.
#[derive(Clone, Debug, PartialEq)]
pub struct TransformState {
    view: View,
    limits: CameraLimits,
    center_world_box: WorldBox,
}

impl Default for TransformState {
    fn default() -> Self {
        Self::new(ConstrainMode::HeightOnly)
    }
}

impl TransformState {
    #[must_use]
    pub(crate) fn new(constrain_mode: ConstrainMode) -> Self {
        Self {
            view: View::new(ViewParams::new()),
            limits: CameraLimits { constrain_mode, ..CameraLimits::default() },
            center_world_box: WorldBox::FULL,
        }
    }

    pub(crate) fn from_parts(params: ViewParams, limits: &CameraLimits) -> Self {
        let center_world_box = center_world_box(params.projection.world(), limits.bounds.as_ref());
        Self { view: View::new(params), limits: *limits, center_world_box }
    }

    #[must_use]
    pub fn view(&self) -> &View {
        &self.view
    }

    #[must_use]
    pub(crate) fn center_world_box(&self) -> WorldBox {
        self.center_world_box
    }

    fn update(&mut self, change: impl FnOnce(&mut ViewParams)) {
        let mut params = self.view.params().clone();
        change(&mut params);
        if params != *self.view.params() {
            self.view.replace(params);
        }
    }

    // MARK: - Projection

    pub fn set_projection(&mut self, projection: ViewProjection) {
        if self.reproject(projection).0 {
            self.clamp_orientation(AxisRegimes::RESTING, None);
        }
    }

    pub(crate) fn reproject(&mut self, projection: ViewProjection) -> (bool, f64) {
        if projection == self.view.params().projection {
            return (false, 0.0);
        }
        let (mut center, zoom) = (self.view.center_unwrapped(), self.view.zoom());
        let (changed, shift) = self.project_focus(projection, &mut center);
        if !changed {
            return (false, 0.0);
        }
        self.set_lat_lng_zoom(&center, zoom);
        (true, shift)
    }

    pub(crate) fn project_focus(&mut self, projection: ViewProjection, center: &mut UnwrappedLatLng) -> (bool, f64) {
        if projection == self.view.params().projection {
            return (false, 0.0);
        }
        let world_changed = projection.world() != self.view.world();
        let leaves_globe = self.view.is_globe() && projection.globe_transition() == 0.0;
        let was_walled = self.walled_in_one_copy();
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
        let mut shift = 0.0;
        if !was_walled && self.walled_in_one_copy() {
            let before_lon = center.longitude();
            *center = self.enter_single_copy(*center);
            shift = center.longitude() - before_lon;
        }
        (world_changed || leaves_globe, shift)
    }

    // MARK: - Free camera

    fn update_state_from_camera(&mut self, camera: &CameraPose) {
        let pos = camera.position;
        let DVec3 { x: dx, y: dy, z: dz } = camera.forward();
        let (new_roll, raw_pitch, new_angle) = camera.orientation_angles();
        let new_pitch = mln_style::math::clamp_f64(raw_pitch, self.limits.min_pitch, self.limits.max_pitch.max());
        let dist = self.view.camera_to_center_distance();
        let (zoom, travel) = if dz < -1e-9 && pos.z > 1e-9 && new_pitch <= max_mercator_horizon_angle() {
            ((dist / (pos.z / new_pitch.cos() * TILE_SIZE_D)).log2(), -pos.z / dz)
        } else {
            let new_scale = mln_style::math::clamp_f64(2.0f64.powf(14.0), self.min_scale(), self.max_scale());
            (14.0, dist / new_scale / TILE_SIZE_D)
        };
        let Ok(center) = self.view.world().lat_lng_from_world(&Point::new(pos.x + dx * travel, pos.y + dy * travel))
        else {
            return;
        };
        self.set_lat_lng_zoom(&UnwrappedLatLng::as_given(center), f64::min(zoom, self.limits.max_zoom));
        let landed = self.view.center(WrapMode::Unwrapped);
        let alt_m = (pos.z + dz * travel) * self.view.world().height_meters_per_world_unit(&landed);
        self.place_camera(
            CameraPlacement {
                bearing: Some(-new_angle),
                pitch: Some(new_pitch),
                roll: Some(new_roll),
                center_altitude: Some(alt_m),
                ..Default::default()
            },
            AxisRegimes::RESTING,
            None,
        );
    }

    fn constrained_camera_position(&self, position: DVec3) -> Option<DVec3> {
        if position.is_nan() {
            return None;
        }
        let dist = self.view.camera_to_center_distance();
        let z = mln_style::math::clamp_f64(
            position.z,
            dist / world_size(2.0f64.powf(self.limits.max_zoom)),
            dist / world_size(2.0f64.powf(self.min_zoom())),
        );
        Some(DVec3::new(position.x, position.y, z))
    }

    fn constrained_camera_orientation(orientation: DQuat) -> Option<DQuat> {
        if orientation.is_nan() || orientation.length() == 0.0 {
            return None;
        }
        let q = orientation.normalize();
        CameraPose::orientation_from_frame(q * DVec3::NEG_Z, q * DVec3::NEG_Y)
    }

    pub(crate) fn set_free_camera_options(&mut self, options: &FreeCameraOptions) -> bool {
        if !self.is_valid() {
            return false;
        }
        let mut camera = self.view.camera_pose();
        let mut changed = false;
        if let Some(o) = options.orientation
            && o != camera.orientation
            && let Some(o) = Self::constrained_camera_orientation(o)
        {
            camera.orientation = o;
            changed = true;
        }
        if let Some(p) = options.position
            && p != camera.position
            && let Some(p) = self.constrained_camera_position(p)
        {
            camera.position = p;
            changed = true;
        }
        if changed {
            self.update_state_from_camera(&camera);
        }
        changed
    }

    // MARK: - Dimensions, setters & options

    pub fn set_size(&mut self, size: Size) {
        self.update(|p| p.size = size);
    }
    pub(crate) fn set_frustum_offset(&mut self, offset: &EdgeInsets) {
        self.update(|p| p.frustum_offset = *offset);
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

    #[must_use]
    pub(crate) fn camera_options(&self, padding: Option<EdgeInsets>) -> CameraOptions {
        let mut camera = self.view.camera();
        if let Some(padding) = padding {
            camera.padding = padding;
        }
        CameraOptions::from(camera)
    }

    // MARK: - Zoom & limits

    #[must_use]
    pub(crate) fn min_zoom_at_latitude(&self, latitude: f64) -> f64 {
        self.min_zoom_at_latitude_with(latitude, self.view.is_globe())
    }

    #[must_use]
    pub(crate) fn min_zoom_at_latitude_with(&self, latitude: f64, globe: bool) -> f64 {
        if globe { Self::globe_zoom(scale_zoom(self.min_scale()), latitude) } else { self.min_zoom() }
    }

    #[must_use]
    pub(crate) fn constrained_center(&self, lat_lng: &LatLng, zoom: f64) -> LatLng {
        if self.constrain_mode() == ConstrainMode::None || !self.view.is_globe() {
            return *lat_lng;
        }
        let max_lat = VerticalPerspectiveProjection::max_latitude(
            &self.view,
            mln_style::math::clamp_f64(zoom, self.min_zoom_at_latitude(lat_lng.latitude()), self.limits.max_zoom),
        );
        LatLng::saturating(
            mln_style::math::clamp_f64(lat_lng.latitude(), -max_lat, max_lat),
            lat_lng.longitude(),
            WrapMode::Unwrapped,
        )
    }

    #[must_use]
    pub(crate) fn apparent_zoom_for(zoom: f64, latitude: f64, globe: bool) -> f64 {
        if globe { zoom - VerticalPerspectiveProjection::planet_scale(latitude).log2() } else { zoom }
    }

    #[must_use]
    pub(crate) fn apparent_zoom(&self) -> f64 {
        self.view.apparent_zoom()
    }

    pub(crate) fn globe_zoom(apparent: f64, latitude: f64) -> f64 {
        apparent + VerticalPerspectiveProjection::planet_scale(latitude).log2()
    }

    #[must_use]
    pub(crate) fn max_pitch_at(&self, zoom: f64, lat: f64, globe: bool) -> f64 {
        self.limits.max_pitch_at(Self::apparent_zoom_for(zoom, lat, globe))
    }
    #[must_use]
    pub(crate) fn max_pitch_now(&self) -> f64 {
        self.limits.max_pitch_at(self.apparent_zoom())
    }
    #[must_use]
    pub(crate) fn locked_bearing_at(&self, zoom: f64, lat: f64, globe: bool) -> Option<f64> {
        self.limits.bearing.locked_bearing_at(Self::apparent_zoom_for(zoom, lat, globe))
    }
    #[must_use]
    pub(crate) fn locked_bearing_rad_at(&self, zoom: f64, lat: f64, globe: bool) -> Option<f64> {
        self.limits.bearing.locked_bearing_rad_at(Self::apparent_zoom_for(zoom, lat, globe))
    }
    #[must_use]
    pub(crate) fn locked_bearing_rad_now(&self) -> Option<f64> {
        self.limits.bearing.locked_bearing_rad_at(self.apparent_zoom())
    }

    #[must_use]
    pub(crate) fn is_bearing_locked_now(&self) -> bool {
        self.limits.bearing.locked_bearing_at(self.apparent_zoom()).is_some()
    }
    #[must_use]
    pub fn limits(&self) -> &CameraLimits {
        &self.limits
    }

    pub(crate) fn set_limits_deferred(&mut self, limits: &CameraLimits) -> Result<(bool, bool), Error> {
        let limits = limits.validated()?;
        let least_scale = min_scale_for_mode(&self.view, limits.constrain_mode, zoom_scale(limits.min_zoom));
        if zoom_scale(limits.max_zoom) < least_scale {
            return Err(Error::invalid_argument("the maximum zoom must be at least the least zoom the view allows"));
        }
        let bounds_changed = limits.bounds != self.limits.bounds;
        let constrain_changed = limits.constrain_mode != self.limits.constrain_mode;
        self.limits = limits;
        if bounds_changed {
            self.center_world_box = center_world_box(self.view.world(), self.limits.bounds.as_ref());
        }
        Ok((bounds_changed, constrain_changed))
    }

    pub(crate) fn clamp_orientation(&mut self, regimes: AxisRegimes, latch: Option<BearingLatch>) {
        if regimes.pitch == Regime::Resting {
            let clamped = mln_style::math::clamp_f64(self.view.pitch(), self.limits.min_pitch, self.max_pitch_now());
            if (clamped - self.view.pitch()).abs() > 1e-12 {
                self.set_pitch(clamped);
            }
        }
        if regimes.bearing == Regime::Resting
            && let Some(locked) = latch.map_or_else(|| self.locked_bearing_rad_now(), |l| l.locked_rad(self))
            && mln_style::math::wrap(self.view.bearing_rad() - locked, -std::f64::consts::PI, std::f64::consts::PI)
                .abs()
                > 1e-12
        {
            self.set_bearing_rad(locked);
        }
    }

    pub(crate) fn clamp_to_limits(&mut self) -> bool {
        let before = self.view.params().clone();
        self.set_lat_lng_zoom(&self.view.center_unwrapped(), self.view.zoom());
        self.clamp_orientation(AxisRegimes::RESTING, None);
        *self.view.params() != before
    }

    #[expect(
        clippy::large_types_passed_by_value,
        reason = "CameraLimits is Copy and part of the public TransformState API"
    )]
    pub fn set_limits(&mut self, limits: CameraLimits) -> Result<(), Error> {
        let (bounds_changed, constrain_changed) = self.set_limits_deferred(&limits)?;
        if bounds_changed || constrain_changed {
            self.rebase_copy_for_limits();
            self.set_lat_lng_zoom(&self.view.center_unwrapped(), self.view.zoom());
        }
        Ok(())
    }

    fn min_scale(&self) -> f64 {
        zoom_scale(self.limits.min_zoom)
    }
    fn max_scale(&self) -> f64 {
        zoom_scale(self.limits.max_zoom)
    }

    #[must_use]
    pub fn min_zoom(&self) -> f64 {
        let min_scale = self.min_scale();
        let floor = min_scale_for_mode(&self.view, self.constrain_mode(), min_scale);
        if floor == min_scale { self.limits.min_zoom } else { scale_zoom(floor) }
    }

    #[must_use]
    pub(crate) fn relaxes_screen_bounds(&self, regimes: AxisRegimes) -> bool {
        regimes.pan != Regime::Resting || (regimes.zoom != Regime::Resting && self.limits.elasticity.pan.is_enabled())
    }

    pub(crate) fn set_bearing_rad(&mut self, bearing: f64) {
        if bearing.is_finite() {
            self.update(|p| p.pose.bearing = bearing);
        }
    }
    pub fn set_angle(&mut self, angle: f64) {
        self.set_bearing_rad(-angle);
    }
    #[cfg(test)]
    pub(crate) fn set_fov(&mut self, fov: f64) {
        if fov.is_finite() {
            self.update(|p| p.pose.fov = fov);
        }
    }
    #[cfg(test)]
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
    pub fn set_camera_projection(&mut self, proj: CameraProjection) {
        if proj.is_finite() {
            self.update(|p| p.camera_projection = proj);
        }
    }

    #[must_use]
    pub(crate) fn is_valid(&self) -> bool {
        let scale = self.view.scale();
        self.view.is_valid()
            && (if self.view.is_globe() { scale > 0.0 } else { scale >= self.min_scale() })
            && scale <= self.max_scale()
    }

    // MARK: - Constraints

    #[must_use]
    pub(crate) fn constrain_screen(&self, scale: f64) -> (f64, Option<UnwrappedLatLng>) {
        if self.constrain_mode() != ConstrainMode::Screen {
            return (scale, None);
        }
        let (mut zoom, mut options) = (scale_zoom(scale), CameraOptions::default());
        self.constrain_camera_and_zoom_to_bounds(&mut options, &mut zoom);
        (zoom_scale(zoom), options.center.map(UnwrappedLatLng::as_given))
    }

    pub(crate) fn constrain_position(&mut self, scale: f64) {
        let scale = min_scale_for_mode(&self.view, self.constrain_mode(), scale);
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
        let Some(bounds) = self.limits.bounds.filter(|_| self.constrain_mode() == ConstrainMode::Screen) else {
            return;
        };
        if let Some(center) = &mut requested_camera.center {
            *center = self.bounds_copy(center).unwrapped();
        }
        let current_center = self.view.center_unwrapped();
        let requested = *requested_zoom;
        if let Some(floor) = self.min_zoom_for_screen_bounds() {
            *requested_zoom = requested_zoom.max(floor.min(self.limits.max_zoom));
        }
        let raised = *requested_zoom - requested > 1e-6;
        let center = if raised {
            current_center.unwrapped()
        } else {
            requested_camera.center.unwrap_or(current_center.unwrapped())
        };
        let scale = zoom_scale(*requested_zoom);
        let Some((u, v)) = focus_pixels(&self.view, &center, scale) else { return };
        let ((u_min, u_max), (v_min, v_max)) = screen_inset_ranges(&self.view, self.center_world_box, &bounds, scale);
        let (cu, cv) = (mln_style::math::clamp_f64(u, u_min, u_max), mln_style::math::clamp_f64(v, v_min, v_max));
        if raised || (u, v) != (cu, cv) {
            requested_camera.anchor = None;
            requested_camera.center =
                Some(self.view.world().unproject_from_center(&Point::new(cu, cv), scale, WrapMode::Unwrapped));
        }
    }

    #[must_use]
    pub(crate) fn bounds_copy(&self, lat_lng: &LatLng) -> UnwrappedLatLng {
        match &self.limits.bounds {
            Some(bounds) if self.view.world().wraps() => bounds.nearest_copy(lat_lng),
            _ => UnwrappedLatLng::as_given(*lat_lng),
        }
    }

    /// Whether [`ConstrainMode::WidthAndHeight`] walls the view in the first
    /// copy of the world, as it does a flat view of a world that wraps.
    fn walled_in_one_copy(&self) -> bool {
        self.view.world().wraps() && !self.view.is_globe() && self.constrain_mode() == ConstrainMode::WidthAndHeight
    }

    /// Keeps the visible meridian when a view enters a single-copy walled flat
    /// mode ([`ConstrainMode::WidthAndHeight`] without explicit bounds) from
    /// another world copy. Longitudes already in `[-180, 180]` stay untouched
    /// so `+180°` stays on the east wall.
    fn enter_single_copy(&self, center: UnwrappedLatLng) -> UnwrappedLatLng {
        if self.walled_in_one_copy()
            && self.limits.bounds.is_none()
            && !(-constants::LONGITUDE_MAX..=constants::LONGITUDE_MAX).contains(&center.longitude())
        {
            UnwrappedLatLng::as_given(self.view.world().wrap(center.unwrapped()))
        } else {
            center
        }
    }

    /// Re-expresses the center in the world copy the current limits apply to
    /// (nearest copy of narrow bounds, or `[-180, 180)` when entering
    /// [`ConstrainMode::WidthAndHeight`] without bounds from another copy),
    /// returning the whole-turn longitude offset applied. Moves only by whole
    /// turns so the visible map stays identical.
    pub(crate) fn rebase_copy_for_limits(&mut self) -> f64 {
        let current = self.view.center_unwrapped();
        let copy = if self.limits.bounds.is_some() {
            self.bounds_copy(&current.unwrapped())
        } else {
            self.enter_single_copy(current)
        };
        let shift = copy.longitude() - current.longitude();
        if shift.abs() > 1e-9 {
            let focus = self.view.world().project_from_center(&copy.unwrapped(), 1.0 / TILE_SIZE_D);
            if focus.x.is_finite() && focus.y.is_finite() {
                self.update(|p| p.pose.focus = focus);
                return shift;
            }
        }
        0.0
    }

    /// Whether the camera may move from one copy of the world to another:
    /// where the world wraps and neither bounds nor walls keep it in one.
    #[must_use]
    pub(crate) fn moves_between_copies(&self) -> bool {
        self.view.world().wraps() && self.limits.bounds.is_none() && !self.walled_in_one_copy()
    }

    #[must_use]
    pub(crate) fn min_zoom_for_screen_bounds(&self) -> Option<f64> {
        min_zoom_for_screen_bounds(&self.view, &self.limits, self.center_world_box)
    }

    // MARK: - Placement & movement

    #[cfg(test)]
    pub(crate) fn move_lat_lng(&mut self, lat_lng: &LatLng, anchor: &ScreenCoordinate) -> Result<(), Error> {
        self.move_lat_lng_at(lat_lng, anchor, 0.0)
    }

    #[cfg(test)]
    pub(crate) fn move_lat_lng_at(
        &mut self,
        lat_lng: &LatLng,
        anchor: &ScreenCoordinate,
        height: f64,
    ) -> Result<(), Error> {
        self.hold_location(lat_lng, &self.view.invert_y(*anchor), height, AxisRegimes::RESTING)
    }

    pub(crate) fn hold_location(
        &mut self,
        lat_lng: &LatLng,
        anchor: &ScreenCoordinate,
        height: f64,
        regimes: AxisRegimes,
    ) -> Result<(), Error> {
        if self.view.is_globe() {
            if let Some(center) =
                VerticalPerspectiveProjection::center_for_location_at_point(&self.view, lat_lng, anchor, height)
            {
                self.move_on_globe(center, regimes);
            }
            return Ok(());
        }
        let center = self.center_for_lat_lng_at(lat_lng, anchor, height)?;
        self.set_position(&UnwrappedLatLng::as_given(center), self.view.zoom(), regimes);
        Ok(())
    }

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
        let (scale, world) = (view.scale(), view.world());
        let cc = world.project(&view.center(WrapMode::Unwrapped), scale);
        let lc = world.project(lat_lng, scale);
        let ac = world.project(&view.location_at_pixel(anchor, height, WrapMode::Unwrapped)?, scale);
        world.unproject(&Point::new(cc.x + lc.x - ac.x, cc.y + lc.y - ac.y), scale, WrapMode::Unwrapped)
    }

    pub(crate) fn move_on_globe(&mut self, center: LatLng, regimes: AxisRegimes) {
        let (center, zoom) = self.globe_position(center, regimes);
        self.set_position(&center, zoom, regimes);
    }

    pub(crate) fn globe_position(&self, center: LatLng, regimes: AxisRegimes) -> (UnwrappedLatLng, f64) {
        let target =
            if regimes.pan == Regime::Resting { self.constrained_center(&center, self.view.zoom()) } else { center };
        (UnwrappedLatLng::as_given(target), self.view.zoom_at_latitude(target.latitude()))
    }

    fn lat_lng_zoom_params(
        &self,
        lat_lng: &UnwrappedLatLng,
        zoom: f64,
        regimes: AxisRegimes,
    ) -> Option<(f64, Point<f64>)> {
        if !zoom.is_finite() {
            return None;
        }
        let (world, globe, lat_lng) = (self.view.world(), self.view.is_globe(), lat_lng.unwrapped());
        let pan_elastic = regimes.pan == Regime::Elastic;
        let zoom_elastic = regimes.zoom == Regime::Elastic;
        let constrained = if pan_elastic && globe {
            let max_lat = VerticalPerspectiveProjection::max_latitude(&self.view, zoom).max(MAX_ELASTIC_GLOBE_LAT);
            LatLng::saturating(
                mln_style::math::clamp_f64(lat_lng.latitude(), -max_lat, max_lat),
                lat_lng.longitude(),
                WrapMode::Unwrapped,
            )
        } else if !pan_elastic
            && world.wraps()
            && let Some(bounds) = &self.limits.bounds
        {
            bounds.constrain(&lat_lng)
        } else {
            lat_lng
        };
        let zoom_dom = zoom_axis(self, constrained.latitude(), globe, self.relaxes_screen_bounds(regimes));
        let scale = zoom_scale(if zoom_elastic { zoom_dom.clamp_physical(zoom) } else { zoom_dom.clamp_resting(zoom) });
        let ws = world_size(scale);
        let (mut u, mut v) = focus_pixels(&self.view, &constrained, scale)?;
        if !pan_elastic {
            (u, v) = clamp_pan_pixels(
                &self.view,
                &self.limits,
                self.center_world_box,
                scale,
                u,
                v,
                !self.relaxes_screen_bounds(regimes),
            );
        } else if !globe {
            let elastic = world.elastic_world_box();
            if !world.wraps() {
                u = mln_style::math::clamp_f64(u, (elastic.min.x - 0.5) * ws, (elastic.max.x - 0.5) * ws);
            }
            v = mln_style::math::clamp_f64(v, (elastic.min.y - 0.5) * ws, (elastic.max.y - 0.5) * ws);
        }
        Some((scale, Point::new(u / ws, v / ws)))
    }

    pub fn set_lat_lng_zoom(&mut self, lat_lng: &UnwrappedLatLng, zoom: f64) {
        self.set_position(lat_lng, zoom, AxisRegimes::RESTING);
    }

    pub(crate) fn set_position(&mut self, lat_lng: &UnwrappedLatLng, zoom: f64, regimes: AxisRegimes) {
        if let Some((scale, focus)) = self.lat_lng_zoom_params(lat_lng, zoom, regimes) {
            self.update(|p| {
                p.pose.scale = scale;
                p.pose.focus = focus;
            });
        }
    }

    pub(crate) fn place_camera(
        &mut self,
        mut placement: CameraPlacement,
        regimes: AxisRegimes,
        latch: Option<BearingLatch>,
    ) {
        if regimes.pitch == Regime::Exempt {
            placement.pitch = placement.pitch.map(|p| {
                mln_style::math::clamp_f64(p, crate::camera::constants::PITCH_MIN, crate::camera::constants::PITCH_MAX)
            });
        }
        let position = placement.lat_lng_zoom.and_then(|(lat_lng, zoom)| {
            if !regimes.is_exempt() {
                return self.lat_lng_zoom_params(&lat_lng, zoom, regimes);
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
            if let Some(fov) = placement.fov.filter(|v| v.is_finite()) {
                p.pose.fov = fov;
            }
            if let Some(bearing) = placement.bearing.filter(|v| v.is_finite()) {
                p.pose.bearing = bearing;
            }
            if let Some(roll) = placement.roll.filter(|v| v.is_finite()) {
                p.pose.roll = roll;
            }
            if let Some(pitch) = placement.pitch.filter(|v| v.is_finite()) {
                p.pose.pitch = pitch;
            }
            if let Some(alt_m) = placement.center_altitude.filter(|v| v.is_finite()) {
                p.pose.center_altitude = alt_m;
            }
            if let Some((scale, focus)) = position {
                p.pose.scale = scale;
                p.pose.focus = focus;
            }
        });
        self.clamp_orientation(regimes, latch);
    }

    pub(crate) fn set_center_altitude(&mut self, alt_m: f64) {
        if alt_m.is_finite() {
            self.update(|p| p.pose.center_altitude = alt_m);
        }
    }

    pub(crate) fn set_terrain_min_elevation(&mut self, min_elevation: Option<f64>) {
        if min_elevation.is_none_or(f64::is_finite) {
            self.update(|p| p.terrain_min_elevation = min_elevation);
        }
    }

    // MARK: - Terrain helpers

    pub(crate) fn raise_eye(&mut self, lift: f64) -> bool {
        let view = &self.view;
        if !lift.is_finite() || !view.is_valid() {
            return false;
        }
        let distance = view.camera_to_center_distance();
        let across = view.pitch().sin() * distance;
        let up = view.pitch().cos() * distance + lift / Self::height_meters_per_pixel(view);
        let raised = across.hypot(up);
        if raised == 0.0 {
            return false;
        }
        let (zoom, center, raw_pitch, before) = (
            view.zoom() + (distance / raised).log2(),
            view.center_unwrapped(),
            across.atan2(up),
            view.params().clone(),
        );
        self.set_lat_lng_zoom(&center, zoom);
        self.set_pitch(raw_pitch);
        self.clamp_orientation(AxisRegimes::RESTING, None);
        *self.view.params() != before
    }

    pub(crate) fn recenter_on(&mut self, hit: &GroundHit) -> bool {
        if !self.view.is_valid() {
            return false;
        }
        let Some((center, altitude, zoom)) = (if self.view.is_globe() {
            Self::recentered_on_sphere(&self.view, hit)
        } else {
            self.recentered_on_plane(hit)
        }) else {
            return false;
        };
        let mut moved = self.clone();
        moved.set_center_altitude(altitude);
        moved.set_lat_lng_zoom(&center, zoom);
        let landed = moved.view.center(WrapMode::Unwrapped);
        let refused = (moved.view.zoom() - zoom).abs() > 1e-9
            || (landed.latitude() - center.latitude()).abs() > 1e-9
            || (landed.longitude() - center.longitude()).abs() > 1e-9
            || moved.view.pitch() > moved.max_pitch_now() + 1e-9
            || moved.locked_bearing_rad_now().is_some_and(|locked| {
                mln_style::math::wrap(moved.view.bearing_rad() - locked, -std::f64::consts::PI, std::f64::consts::PI)
                    .abs()
                    > 1e-6
            });
        if refused {
            return false;
        }
        *self = moved;
        true
    }

    fn recentered_on_plane(&self, hit: &GroundHit) -> Option<(UnwrappedLatLng, f64, f64)> {
        let (view, mapping) = (&self.view, self.view.world());
        let (eye, forward) = (view.eye_position(), view.camera_pose().forward());
        let meters = mapping.height_meters_per_world_unit(&hit.location(mapping, WrapMode::Unwrapped));
        let distance =
            DVec3::new((hit.world.x - eye.x) * meters, (hit.world.y - eye.y) * meters, hit.height - eye.z).dot(forward);
        if !(distance.is_finite() && distance > 0.0) {
            return None;
        }
        let world = Point::new(eye.x + forward.x * distance / meters, eye.y + forward.y * distance / meters);
        let center = UnwrappedLatLng::as_given(mapping.unproject(&world, 1.0 / TILE_SIZE_D, WrapMode::Unwrapped).ok()?);
        Some((
            center,
            eye.z + forward.z * distance,
            scale_zoom(view.camera_to_center_distance() * meters / distance / TILE_SIZE_D),
        ))
    }

    fn recentered_on_sphere(view: &View, hit: &GroundHit) -> Option<(UnwrappedLatLng, f64, f64)> {
        let radius = |h: f64| 1.0 + h / VerticalPerspectiveProjection::GLOBE_RADIUS_METERS;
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
        let loc = UnwrappedLatLng::as_given(
            view.lat_lng_near_center(&VerticalPerspectiveProjection::surface_vector_to_lat_lng(point / length)?),
        );
        let r0 = VerticalPerspectiveProjection::globe_radius_pixels(world_size(1.0), loc.latitude());
        Some((
            loc,
            (length - 1.0) * VerticalPerspectiveProjection::GLOBE_RADIUS_METERS,
            scale_zoom(view.camera_to_center_distance() / distance / r0),
        ))
    }

    fn height_meters_per_pixel(view: &View) -> f64 {
        if view.is_globe() {
            let lat = view.center(WrapMode::Unwrapped).latitude();
            VerticalPerspectiveProjection::GLOBE_RADIUS_METERS
                / VerticalPerspectiveProjection::globe_radius_pixels(world_size(view.scale()), lat)
        } else {
            view.meters_per_pixel()
        }
    }
}

#[cfg(test)]
#[path = "transform_state_test.rs"]
mod transform_state_test;
