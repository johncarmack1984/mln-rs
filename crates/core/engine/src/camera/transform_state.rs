use std::fmt;
use std::sync::Arc;

use glam::{DQuat, DVec3};
use mln_style::constants::{LONGITUDE_MAX, TILE_SIZE_D};
use mln_style::crs::{WorldBox, WorldMapping};
use mln_style::error::Error;
use mln_style::geo::{LatLng, LatLngBounds, UnwrappedLatLng, WrapMode};
use mln_style::geometry::Point;
use mln_style::size::Size;

use crate::camera::camera::{CameraOptions, FreeCameraOptions};
use crate::camera::camera_limits::CameraLimits;
use crate::camera::camera_pose::CameraPose;
use crate::camera::camera_projection::CameraProjection;
use crate::camera::constraints::{AxisRegimes, BearingLatch, CameraDomain, Regime, ZoomIntent};
use crate::camera::ground::GroundHit;
use crate::camera::map_view::ViewProjection;
use crate::camera::mode::ConstrainMode;
use crate::camera::transform::CameraFields;
use crate::camera::vertical_perspective_projection::VerticalPerspectiveProjection;
use crate::camera::view::{
    NorthOrientation, Pose, View, ViewParams, max_mercator_horizon_angle, scale_zoom, zoom_scale,
};
use crate::camera::{ApparentZoom, GroundZoom, MercatorZoom};
use crate::geo::{EdgeInsets, Focus, ScreenCoordinate, world_size};

fn center_world_box(world: &WorldMapping, bounds: Option<&LatLngBounds>) -> WorldBox {
    let valid = world.valid_world_box();
    let Some(bounds) = bounds else { return valid };
    let b = world.lng_lat_box_to_world_box(bounds);
    if [b.min.x, b.min.y, b.max.x, b.max.y].iter().all(|v| v.is_finite()) { b } else { valid }
}

/// Selects the view projection from the public Mercator zoom.
#[derive(Clone)]
pub(crate) enum ProjectionResolver {
    Fixed(ViewProjection),
    ByZoom(Arc<dyn Fn(f64) -> ViewProjection + Send + Sync>),
}

impl ProjectionResolver {
    fn at(&self, zoom: MercatorZoom) -> ViewProjection {
        match self {
            Self::Fixed(projection) => projection.clone(),
            Self::ByZoom(resolve) => resolve(zoom.as_f64()),
        }
    }
}

impl fmt::Debug for ProjectionResolver {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Fixed(projection) => f.debug_tuple("Fixed").field(projection).finish(),
            Self::ByZoom(_) => f.write_str("ByZoom(..)"),
        }
    }
}

impl PartialEq for ProjectionResolver {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Fixed(a), Self::Fixed(b)) => a == b,
            (Self::ByZoom(a), Self::ByZoom(b)) => std::ptr::addr_eq(Arc::as_ptr(a), Arc::as_ptr(b)),
            _ => false,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ResolvedPose {
    pub(crate) pose: Pose,
    pub(crate) projection: ViewProjection,
}

impl ResolvedPose {
    pub(crate) fn center(&self) -> LatLng {
        self.pose.center(self.projection.world())
    }

    pub(crate) fn zoom(&self) -> MercatorZoom {
        MercatorZoom::from_scale(self.pose.scale)
    }

    pub(crate) fn ground_zoom(&self) -> GroundZoom {
        self.pose.ground_zoom(&self.projection)
    }
}

/// A map's camera view together with its active [`CameraLimits`].
/// Non-finite inputs to setters are ignored.
#[derive(Clone, Debug)]
pub struct TransformState {
    revision: u64,
    /// The unraised pose, retained only while terrain displaces the eye.
    desired: Option<ResolvedPose>,
    view: View,
    projection_resolver: ProjectionResolver,
    limits: CameraLimits,
    center_world_box: WorldBox,
}

impl PartialEq for TransformState {
    fn eq(&self, other: &Self) -> bool {
        self.view == other.view
            && self.projection_resolver == other.projection_resolver
            && self.limits == other.limits
            && self.desired == other.desired
    }
}

impl Default for TransformState {
    fn default() -> Self {
        Self::new(ConstrainMode::HeightOnly)
    }
}

impl TransformState {
    #[must_use]
    pub(crate) fn new(constrain_mode: ConstrainMode) -> Self {
        Self::from_parts(ViewParams::new(), &CameraLimits { constrain_mode, ..CameraLimits::default() })
    }

    pub(crate) fn from_parts(params: ViewParams, limits: &CameraLimits) -> Self {
        let center_world_box = center_world_box(params.projection.world(), limits.bounds.as_ref());
        let projection_resolver = ProjectionResolver::Fixed(params.projection.clone());
        Self {
            revision: 0,
            desired: None,
            view: View::new(params),
            projection_resolver,
            limits: *limits,
            center_world_box,
        }
    }

    #[must_use]
    pub fn view(&self) -> &View {
        &self.view
    }

    pub(crate) fn zoom_headroom(&self) -> (f64, f64) {
        let view = self.view();
        let range = self.domain().zoom(view.center(WrapMode::Unwrapped).latitude(), false);
        (range.rest_min - view.zoom(), range.rest_max - view.zoom())
    }

    pub(crate) fn domain(&self) -> CameraDomain<'_> {
        self.domain_for(&self.view.params().projection)
    }

    pub(crate) fn domain_for<'a>(&'a self, projection: &'a ViewProjection) -> CameraDomain<'a> {
        let bounds = if projection.world() == self.view.world() {
            self.center_world_box
        } else {
            center_world_box(projection.world(), self.limits.bounds.as_ref())
        };
        CameraDomain::new(&self.limits, projection, bounds, &self.view)
    }

    pub(crate) fn revision(&self) -> u64 {
        self.revision
    }

    fn edit(&mut self, change: impl FnOnce(&mut ViewParams)) {
        let mut params = self.view.params().clone();
        change(&mut params);
        self.replace(params);
    }

    fn replace(&mut self, params: ViewParams) -> bool {
        if params.projection.world() != self.view.world() {
            self.center_world_box = center_world_box(params.projection.world(), self.limits.bounds.as_ref());
        }
        if params == *self.view.params() {
            return false;
        }
        if let Some(desired) = &mut self.desired {
            let current = &self.view.params().pose;
            // A turn or a focus change leaves the unraised eye's distance
            // and tilt intact. A new position supersedes the terrain correction.
            if params.pose.scale == current.scale
                && params.pose.pitch == current.pitch
                && params.pose.center_point == current.center_point
                && params.pose.center_altitude == current.center_altitude
                && params.projection == self.view.params().projection
            {
                desired.pose = Pose {
                    center_point: desired.pose.center_point,
                    scale: desired.pose.scale,
                    pitch: desired.pose.pitch,
                    ..params.pose
                };
            } else {
                self.desired = None;
            }
        }
        self.revision = self.revision.saturating_add(1);
        self.view.replace(params);
        true
    }

    // MARK: - Projection

    pub fn set_projection(&mut self, projection: ViewProjection) {
        self.set_projection_resolver(ProjectionResolver::Fixed(projection), AxisRegimes::RESTING);
    }

    pub(crate) fn set_projection_resolver(&mut self, resolver: ProjectionResolver, regimes: AxisRegimes) -> f64 {
        self.projection_resolver = resolver;
        if self.projection_at(self.view.mercator_zoom()) == self.view.params().projection {
            0.0
        } else {
            self.commit_pose(self.view.params().pose, CameraFields::NONE, regimes, None)
        }
    }

    pub(crate) fn projection_at(&self, zoom: MercatorZoom) -> ViewProjection {
        self.projection_resolver.at(zoom)
    }

    #[cfg(test)]
    pub(crate) fn is_globe_at_zoom(&self, zoom: f64) -> bool {
        self.projection_at(MercatorZoom::from_public(zoom)).globe_transition() > 0.0
    }

    pub(crate) fn ground_zoom_at(&self, zoom: MercatorZoom, latitude: f64) -> GroundZoom {
        let projection = self.projection_at(zoom);
        projection.ground_zoom(projection.apparent_zoom(zoom, latitude))
    }

    pub(super) fn pose_at_center(&self, center: LatLng) -> Pose {
        Pose {
            center_point: self.view.world().project_from_center(&center, 1.0 / TILE_SIZE_D),
            ..self.view.params().pose
        }
    }

    pub(crate) fn pose_at(&self, center: LatLng, zoom: MercatorZoom) -> Pose {
        Pose { scale: zoom.to_scale().clamp(f64::MIN_POSITIVE, f64::MAX), ..self.pose_at_center(center) }
    }

    // Only a reachable projection may impose a screen floor. Raising the
    // zoom to the globe's apparent minimum can select a higher flat minimum.
    fn before_screen_bounds(
        &self,
        mut zoom: MercatorZoom,
        regimes: AxisRegimes,
        center: impl FnOnce() -> LatLng,
    ) -> (MercatorZoom, ViewProjection) {
        let Some(bounds) = self
            .limits
            .bounds
            .filter(|_| self.constrain_mode() == ConstrainMode::Screen && regimes.zoom == Regime::Resting)
        else {
            return (zoom, self.projection_at(zoom));
        };
        zoom = zoom.min(MercatorZoom::from_public(self.limits.max_zoom));
        let mut projection = self.projection_at(zoom);
        // The equator has the highest Mercator floor. Only a request
        // below it needs the constrained latitude.
        let floor = ApparentZoom::from_limit(self.limits.min_zoom);
        if zoom < projection.zoom_for_apparent(floor, 0.0) {
            let latitude = bounds.constrain(&center()).latitude();
            loop {
                let floor = MercatorZoom::from_public(self.domain_for(&projection).zoom(latitude, true).rest_min);
                if floor <= zoom {
                    break;
                }
                zoom = floor;
                projection = self.projection_at(zoom);
            }
        }
        (zoom, projection)
    }

    pub(crate) fn plan_position(&self, camera: &mut CameraOptions, regimes: AxisRegimes) -> (LatLng, MercatorZoom) {
        let (center, zoom, _) = self.plan_position_inner(camera, regimes);
        (center, zoom)
    }

    pub(crate) fn screen_clamps_current(&self) -> bool {
        self.plan_position_inner(&mut CameraOptions::default(), AxisRegimes::RESTING).2
    }

    fn plan_position_inner(&self, camera: &mut CameraOptions, regimes: AxisRegimes) -> (LatLng, MercatorZoom, bool) {
        let requested = camera.zoom.map_or_else(|| self.view.mercator_zoom(), MercatorZoom::from_public);
        let (requested, mut projection) = self.before_screen_bounds(requested, regimes, || {
            camera.center.unwrap_or_else(|| self.view.center(WrapMode::Unwrapped))
        });
        let mut zoom = requested;
        // A higher floor may select another projection. Re-evaluate its
        // floor from the request before consuming the center or anchor.
        loop {
            let domain = self.domain_for(&projection);
            let raised = domain.screen_zoom(requested, regimes);
            if raised > zoom {
                zoom = raised;
                let next = self.projection_at(zoom);
                if next != projection {
                    projection = next;
                    continue;
                }
            }
            let clamped = domain.plan_screen(camera, requested, zoom, regimes);
            let mut center = clamped.or(camera.center).unwrap_or_else(|| self.view.center(WrapMode::Unwrapped));
            if self.limits.bounds.is_some() && regimes.pan == Regime::Resting {
                center = domain.bounds_copy(center);
            }
            return (center, zoom, clamped.is_some());
        }
    }

    fn resolve_pose_shifted(
        &self,
        desired: Pose,
        fields: CameraFields,
        regimes: AxisRegimes,
        latch: Option<BearingLatch>,
    ) -> (ResolvedPose, f64) {
        let intent = if fields.contains(CameraFields::CENTER) && !fields.contains(CameraFields::ZOOM) {
            ZoomIntent::KeepApparent(self.view.apparent_zoom())
        } else {
            ZoomIntent::Absolute
        };
        self.resolve_with_intent(desired, intent, regimes, latch)
    }

    /// Moving the center preserves the planet's apparent size unless the
    /// motion also owns the public zoom, even when that zoom hasn't changed.
    pub(crate) fn resolve_pose(
        &self,
        desired: Pose,
        fields: CameraFields,
        regimes: AxisRegimes,
        latch: Option<BearingLatch>,
    ) -> ResolvedPose {
        self.resolve_pose_shifted(desired, fields, regimes, latch).0
    }

    pub(super) fn resolve_center_at_apparent_zoom(&self, center: LatLng, zoom: ApparentZoom) -> ResolvedPose {
        self.resolve_with_intent(
            self.pose_at_center(center),
            ZoomIntent::KeepApparent(zoom),
            AxisRegimes::RESTING,
            None,
        )
        .0
    }

    fn resolve_with_intent(
        &self,
        desired: Pose,
        mut intent: ZoomIntent,
        regimes: AxisRegimes,
        latch: Option<BearingLatch>,
    ) -> (ResolvedPose, f64) {
        let world = self.view.world();
        let was_walled = self.walled_in_one_copy();
        let mut scale =
            if desired.scale.is_finite() && desired.scale > 0.0 { desired.scale } else { self.view.scale() };
        let requested = MercatorZoom::from_scale(scale);
        let (limited, mut projection) = self.before_screen_bounds(requested, regimes, || desired.center(world));
        if limited != requested {
            scale = limited.to_scale();
        }
        loop {
            let mut candidate = desired;
            if desired.scale.is_finite() && desired.scale > 0.0 {
                candidate.scale = scale;
            }
            if projection.world() != world {
                let point = projection.world().project_from_center(&desired.center(world), 1.0 / TILE_SIZE_D);
                candidate.center_point =
                    if point.x.is_finite() && point.y.is_finite() { point } else { Point::default() };
            }
            let mut lon_shift = 0.0;
            let will_wall = projection.world().wraps()
                && projection.globe_transition() == 0.0
                && self.constrain_mode() == ConstrainMode::WidthAndHeight;
            if !was_walled && will_wall && self.limits.bounds.is_none() {
                let center = candidate.center(projection.world());
                if !(-LONGITUDE_MAX..=LONGITUDE_MAX).contains(&center.longitude()) {
                    let wrapped = projection.world().wrap(center);
                    lon_shift = wrapped.longitude() - center.longitude();
                    let point = projection.world().project_from_center(&wrapped, 1.0 / TILE_SIZE_D);
                    if point.x.is_finite() && point.y.is_finite() {
                        candidate.center_point = point;
                    }
                }
            }
            let pose = self.domain_for(&projection).constrain_pose(candidate, intent, regimes, latch);
            // A new projection can raise the floor again. The ceiling is
            // common to all projections, so after the first clamp only a
            // higher floor can change the zoom. Reuse only the landed scale.
            if matches!(self.projection_resolver, ProjectionResolver::ByZoom(_))
                && pose.scale != scale
                && (scale == desired.scale || pose.scale > scale)
                && let next = self.projection_at(MercatorZoom::from_scale(pose.scale))
                && next != projection
            {
                projection = next;
                intent = ZoomIntent::Absolute;
                scale = pose.scale;
                continue;
            }
            return (ResolvedPose { pose, projection }, lon_shift);
        }
    }

    fn replace_pose(&mut self, resolved: ResolvedPose) -> bool {
        self.replace(ViewParams { pose: resolved.pose, projection: resolved.projection, ..self.view.params().clone() })
    }

    pub(crate) fn commit_pose(
        &mut self,
        desired: Pose,
        fields: CameraFields,
        regimes: AxisRegimes,
        latch: Option<BearingLatch>,
    ) -> f64 {
        let (resolved, lon_shift) = self.resolve_pose_shifted(desired, fields, regimes, latch);
        self.replace_pose(resolved);
        lon_shift
    }

    // MARK: - Free camera

    fn update_state_from_camera(&mut self, camera: &CameraPose) {
        let pos = camera.position;
        let DVec3 { x: dx, y: dy, z: dz } = camera.forward();
        let (new_roll, raw_pitch, new_bearing) = camera.orientation_angles();
        let new_pitch = self.domain().trial_pitch(raw_pitch);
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
        let mut pose = Pose {
            bearing: new_bearing,
            pitch: new_pitch,
            roll: new_roll,
            ..self.pose_at(center, MercatorZoom::from_public(zoom))
        };
        let height = pos.z + dz * travel;
        if height == 0.0 {
            pose.center_altitude = 0.0;
        } else {
            // A horizontal or upward ray can end above the surface. Convert
            // its world height at the center the constraints actually allow.
            let target = self.resolve_pose(pose, CameraFields::POSITION, AxisRegimes::RESTING, None);
            pose.center_altitude = height * target.projection.world().height_meters_per_world_unit(&target.center());
        }
        self.commit_pose(pose, CameraFields::POSITION, AxisRegimes::RESTING, None);
    }

    fn constrained_camera_position(&self, position: DVec3) -> Option<DVec3> {
        if position.is_nan() {
            return None;
        }
        let dist = self.view.camera_to_center_distance();
        let latitude = self.view.world().lat_lng_from_world(&Point::new(position.x, position.y)).ok()?.latitude();
        let zoom = self.domain().zoom(latitude, false);
        let z = mln_style::math::clamp_f64(
            position.z,
            dist / world_size(zoom_scale(zoom.rest_max)),
            dist / world_size(zoom_scale(zoom.rest_min)),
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

    pub(crate) fn set_free_camera_options(&mut self, options: &FreeCameraOptions) {
        if !self.is_valid() {
            return;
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
    }

    // MARK: - Dimensions, setters & options

    pub fn set_size(&mut self, size: Size) {
        self.edit(|p| p.size = size);
    }
    pub(crate) fn set_frustum_offset(&mut self, offset: &EdgeInsets) {
        self.edit(|p| p.frustum_offset = *offset);
    }
    pub(crate) fn set_north_orientation(&mut self, orientation: NorthOrientation) {
        self.edit(|p| p.north_orientation = orientation);
    }
    #[must_use]
    pub(crate) fn constrain_mode(&self) -> ConstrainMode {
        self.limits.constrain_mode
    }
    pub(crate) fn set_center_clamped_to_ground(&mut self, clamped: bool) {
        self.edit(|p| p.center_clamped_to_ground = clamped);
    }
    pub(crate) fn set_padding(&mut self, padding: &EdgeInsets) {
        self.edit(|p| p.padding = *padding);
    }
    pub(crate) fn set_focus(&mut self, focus: Focus) {
        self.edit(|p| p.pose.focus = focus);
    }

    #[must_use]
    pub(crate) fn camera_options(&self) -> CameraOptions {
        CameraOptions::from(self.view.camera())
    }

    // MARK: - Zoom & limits

    #[must_use]
    pub fn limits(&self) -> &CameraLimits {
        &self.limits
    }

    /// Validates and stores `limits`, returning `(changed, bounds_or_constrain_changed)`.
    pub(crate) fn set_limits_deferred(&mut self, limits: &CameraLimits) -> Result<(bool, bool), Error> {
        let limits = limits.validated()?;
        let least_scale = self.domain().min_scale_for_mode(limits.constrain_mode, zoom_scale(limits.min_zoom));
        if zoom_scale(limits.max_zoom) < least_scale {
            return Err(Error::invalid_argument("the maximum zoom must be at least the least zoom the view allows"));
        }
        let bounds_changed = limits.bounds != self.limits.bounds;
        let constrain_changed = limits.constrain_mode != self.limits.constrain_mode;
        let changed = limits != self.limits;
        self.limits = limits;
        if bounds_changed {
            self.center_world_box = center_world_box(self.view.world(), self.limits.bounds.as_ref());
        }
        Ok((changed, bounds_changed || constrain_changed))
    }

    #[expect(
        clippy::large_types_passed_by_value,
        reason = "CameraLimits is Copy and part of the public TransformState API"
    )]
    pub fn set_limits(&mut self, limits: CameraLimits) -> Result<(), Error> {
        self.apply_limits(&limits)?;
        Ok(())
    }

    pub(crate) fn apply_limits(&mut self, limits: &CameraLimits) -> Result<bool, Error> {
        let (changed, constrain_changed) = self.set_limits_deferred(limits)?;
        if constrain_changed {
            self.rebase_copy_for_limits();
            self.commit_pose(self.view.params().pose, CameraFields::NONE, AxisRegimes::POSITION, None);
        }
        Ok(changed)
    }

    fn min_scale(&self) -> f64 {
        zoom_scale(self.limits.min_zoom)
    }
    fn max_scale(&self) -> f64 {
        zoom_scale(self.limits.max_zoom)
    }

    #[must_use]
    pub fn min_zoom(&self) -> f64 {
        self.domain().min_zoom().as_f64()
    }

    /// Sets the bearing clockwise from north, in radians.
    pub fn set_bearing_rad(&mut self, bearing: f64) {
        if bearing.is_finite() {
            self.edit(|p| p.pose.bearing = bearing);
        }
    }
    #[cfg(test)]
    pub(crate) fn set_fov(&mut self, fov: f64) {
        if fov.is_finite() {
            self.edit(|p| p.pose.fov = fov);
        }
    }
    #[cfg(test)]
    pub(crate) fn set_roll(&mut self, roll: f64) {
        if roll.is_finite() {
            self.edit(|p| p.pose.roll = roll);
        }
    }
    pub fn set_pitch(&mut self, pitch: f64) {
        if pitch.is_finite() {
            self.edit(|p| p.pose.pitch = pitch);
        }
    }
    pub fn set_camera_projection(&mut self, proj: CameraProjection) {
        if proj.is_finite() {
            self.edit(|p| p.camera_projection = proj);
        }
    }

    #[must_use]
    pub(crate) fn is_valid(&self) -> bool {
        let scale = self.view.scale();
        self.view.is_valid()
            && (if self.view.is_globe() { scale > 0.0 } else { scale >= self.min_scale() })
            && scale <= self.max_scale()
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
            && !(-LONGITUDE_MAX..=LONGITUDE_MAX).contains(&center.longitude())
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
            UnwrappedLatLng::as_given(self.domain().bounds_copy(current.unwrapped()))
        } else {
            self.enter_single_copy(current)
        };
        let shift = copy.longitude() - current.longitude();
        if shift.abs() > 1e-9 {
            let point = self.view.world().project_from_center(&copy.unwrapped(), 1.0 / TILE_SIZE_D);
            if point.x.is_finite() && point.y.is_finite() {
                self.edit(|p| p.pose.center_point = point);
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
        self.hold_location(lat_lng, anchor, height, AxisRegimes::RESTING, None)
    }

    pub(crate) fn hold_location(
        &mut self,
        lat_lng: &LatLng,
        anchor: &ScreenCoordinate,
        height: f64,
        regimes: AxisRegimes,
        latch: Option<BearingLatch>,
    ) -> Result<(), Error> {
        let center = if self.view.is_globe() {
            let Some(center) =
                VerticalPerspectiveProjection::center_for_location_at_point(&self.view, lat_lng, anchor, height)
            else {
                return Ok(());
            };
            center
        } else {
            self.center_for_lat_lng_at(lat_lng, anchor, height)?
        };
        self.commit_pose(self.pose_at_center(center), CameraFields::CENTER, regimes, latch);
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
        let ac = world.project(&view.screen_coordinate_to_lat_lng_at(anchor, height, WrapMode::Unwrapped)?, scale);
        world.unproject(&Point::new(cc.x + lc.x - ac.x, cc.y + lc.y - ac.y), scale, WrapMode::Unwrapped)
    }

    pub fn set_lat_lng_zoom(&mut self, lat_lng: &UnwrappedLatLng, zoom: f64) {
        if zoom.is_finite() {
            let zoom = MercatorZoom::from_public(zoom);
            let desired = self.pose_at(lat_lng.unwrapped(), zoom);
            let regimes = if self.projection_at(zoom) == self.view.params().projection {
                AxisRegimes::POSITION
            } else {
                AxisRegimes::RESTING
            };
            self.commit_pose(desired, CameraFields::POSITION, regimes, None);
        }
    }

    pub(crate) fn set_center_altitude(&mut self, alt_m: f64) {
        if alt_m.is_finite() {
            let desired = self.desired.take();
            self.edit(|p| p.pose.center_altitude = alt_m);
            self.desired = desired;
        }
    }

    pub(crate) fn set_terrain_min_elevation(&mut self, min_elevation: Option<f64>) {
        if min_elevation.is_none_or(f64::is_finite) {
            self.edit(|p| p.terrain_min_elevation = min_elevation);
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
        let pose =
            Pose { scale: self.view.scale() * (distance / raised), pitch: across.atan2(up), ..view.params().pose };
        let raised = self.resolve_pose(pose, CameraFields::ZOOM, AxisRegimes::RESTING, None);
        let already_raised = self.desired.is_some();
        let desired = self
            .desired
            .take()
            .unwrap_or_else(|| ResolvedPose { pose: view.params().pose, projection: view.params().projection.clone() });
        let changed = self.replace_pose(raised);
        self.desired = (changed || already_raised).then_some(desired);
        changed
    }

    pub(crate) fn restore_desired(&mut self) {
        if let Some(desired) = self.desired.take() {
            let mut pose = desired.pose;
            if desired.projection.world() != self.view.world() {
                pose.center_point = self.view.world().project_from_center(&desired.center(), 1.0 / TILE_SIZE_D);
            }
            pose.center_altitude = self.view.center_altitude();
            self.commit_pose(pose, CameraFields::POSITION, AxisRegimes::RESTING, None);
        }
    }

    /// Probe clearance off-screen so a repeated correction leaves the displayed revision alone.
    pub(crate) fn terrain_trial(&self) -> Option<Self> {
        self.desired.as_ref()?;
        let mut trial = self.clone();
        trial.restore_desired();
        Some(trial)
    }

    pub(crate) fn display_trial(&mut self, trial: Self) {
        self.replace(trial.view.params().clone());
        self.desired = trial.desired;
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
        // Refuse a correction that would move the eye off the line of sight.
        let desired = Pose { center_altitude: altitude, ..self.pose_at(center.unwrapped(), zoom) };
        let moved = self.resolve_pose(desired, CameraFields::POSITION, AxisRegimes::RESTING, None);
        let landed = moved.center();
        if (moved.zoom() - zoom).abs() > 1e-9
            || (landed.latitude() - center.latitude()).abs() > 1e-9
            || mln_style::math::wrap(landed.longitude() - center.longitude(), -180.0, 180.0).abs() > 1e-9
            || (moved.pose.pitch - desired.pitch).abs() > 1e-9
            || mln_style::math::wrap(moved.pose.bearing - desired.bearing, -std::f64::consts::PI, std::f64::consts::PI)
                .abs()
                > 1e-6
        {
            return false;
        }
        self.replace_pose(moved);
        true
    }

    fn recentered_on_plane(&self, hit: &GroundHit) -> Option<(UnwrappedLatLng, f64, MercatorZoom)> {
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
            MercatorZoom::from_scale(view.camera_to_center_distance() * meters / distance / TILE_SIZE_D),
        ))
    }

    fn recentered_on_sphere(view: &View, hit: &GroundHit) -> Option<(UnwrappedLatLng, f64, MercatorZoom)> {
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
        let base = ApparentZoom::from_limit(crate::camera::constants::MIN_ZOOM);
        let r0 = VerticalPerspectiveProjection::globe_radius_at(base);
        let apparent = base + scale_zoom(view.camera_to_center_distance() / distance / r0);
        Some((
            loc,
            (length - 1.0) * VerticalPerspectiveProjection::GLOBE_RADIUS_METERS,
            view.params().projection.zoom_for_apparent(apparent, loc.latitude()),
        ))
    }

    fn height_meters_per_pixel(view: &View) -> f64 {
        if view.is_globe() {
            VerticalPerspectiveProjection::GLOBE_RADIUS_METERS / view.globe_radius()
        } else {
            view.meters_per_pixel()
        }
    }
}

#[cfg(test)]
#[path = "transform_state_test.rs"]
mod transform_state_test;
