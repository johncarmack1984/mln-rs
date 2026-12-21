//! One view of a map: what its camera sees, with the matrices that draw it
//! and convert between the screen and the map.

use std::f64::consts::PI;
use std::sync::{Arc, OnceLock};

use glam::dcamera::rh::proj::opengl::perspective;
use glam::{DMat3, DMat4, DVec2, DVec3, DVec4};
use mln_style::constants::TILE_SIZE_D;
use mln_style::crs::{
    LocalGroundFrame, MERCATOR, NorthDirection, POLE_EPSILON_DEG, Pole, WorldMapping, wrap_degrees_signed,
};
use mln_style::error::Error;
use mln_style::expression::CameraContext;
use mln_style::geo::{LatLng, UnwrappedLatLng, WrapMode};
use mln_style::geometry::Point;
use mln_style::interpolate::interpolate;
use mln_style::size::Size;

use crate::camera::camera::FreeCameraOptions;
use crate::camera::camera_pose::CameraPose;
use crate::camera::camera_projection::CameraProjection;
use crate::camera::constants::{DEFAULT_FOV, MAX_ZOOM, MIN_ZOOM};
use crate::camera::map_view::{Camera, LogicalExtent, MapView, ViewProjection, Viewport};
use crate::camera::projection::{ProjectionData, mercator_tile_matrix};
use crate::camera::tile_coordinate::TileCoordinate;
use crate::camera::vertical_perspective_projection::VerticalPerspectiveProjection;
use crate::camera::{ApparentZoom, GroundZoom, MercatorZoom};
pub use crate::geo::NorthOrientation;
use crate::geo::{EdgeInsets, Focus, ScreenCoordinate, world_size};
use crate::tile::UnwrappedTileID;

/// The largest pitch the Mercator horizon is computed for, in radians. Past
/// it the distance to the horizon grows without bound, and with it the tiles
/// the view needs.
pub(crate) fn max_mercator_horizon_angle() -> f64 {
    mln_style::math::deg2rad(89.25)
}

/// `x` rounded to the nearest integer when it is within a billionth of it,
/// so that a zoom of 13.9999999 draws as 14.
fn round_for_accuracy(x: f64) -> f64 {
    let round_x = x.round();
    let diff = (round_x - x).abs();
    if diff < 1e-9 && diff > 0.0 { round_x } else { x }
}

/// The scale of `zoom`: 2 to its power.
#[must_use]
pub fn zoom_scale(zoom: f64) -> f64 {
    round_for_accuracy(2.0f64.powf(zoom))
}

/// The zoom of `scale`: its base-2 logarithm.
#[must_use]
pub fn scale_zoom(scale: f64) -> f64 {
    round_for_accuracy(scale.log2())
}

/// How many pixels apart the places are whose ground distance gives a
/// registered projection's ground scale.
const SCALE_SPAN_PX: f64 = 100.0;

/// The fractional part of `x`, with the sign of `x`.
fn modf_fraction(x: f64) -> f64 {
    if x.is_infinite() {
        return 0.0f64.copysign(x);
    }
    (x - x.trunc()).copysign(x)
}

/// Navigation state in world units and radians, independent of viewport,
/// clipping planes, and the matrices used to display it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Pose {
    /// Where the center draws in the visible area.
    pub(crate) focus: Focus,
    /// World units from the middle of the world, retaining the unwrapped copy.
    /// Keeping the origin here preserves precision near the prime meridian.
    pub(crate) center_point: Point<f64>,
    /// The center's altitude, in meters. It holds through changes of the
    /// zoom and the center; the matrices derive its pixels.
    pub(crate) center_altitude: f64,
    /// 2^zoom for the public Mercator zoom, which sets the ground scale at
    /// the center and selects the projection. On the globe, apparent zoom
    /// (`zoom - log2(planet_scale(latitude))`) sets the planet's screen size.
    /// The zoom floor, pitch curve, bearing lock, globe radius, pan speed
    /// and globe paths use that apparent zoom.
    pub(crate) scale: f64,
    /// Clockwise radians from map north.
    pub(crate) bearing: f64,
    pub(crate) pitch: f64,
    pub(crate) roll: f64,
    pub(crate) fov: f64,
}

impl Pose {
    pub(crate) fn center(&self, world: &WorldMapping) -> LatLng {
        world.unproject_from_center(&self.center_point, 1.0 / TILE_SIZE_D, WrapMode::Unwrapped)
    }

    pub(crate) fn apparent_zoom(&self, projection: &ViewProjection) -> ApparentZoom {
        let latitude =
            if projection.globe_transition() > 0.0 { self.center(projection.world()).latitude() } else { 0.0 };
        projection.apparent_zoom(MercatorZoom::from_scale(self.scale), latitude)
    }

    pub(crate) fn ground_zoom(&self, projection: &ViewProjection) -> GroundZoom {
        projection.ground_zoom(self.apparent_zoom(projection))
    }
}

/// What a view shows, in the units its math works in.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ViewParams {
    pub(crate) size: Size,
    /// The viewport's padding, which leaves the visible area.
    pub(crate) padding: EdgeInsets,
    pub(crate) frustum_offset: EdgeInsets,
    pub(crate) north_orientation: NorthOrientation,
    /// Whether the center of the map the view comes from stands on its
    /// terrain, which [`View::map_view`] reports.
    pub(crate) center_clamped_to_ground: bool,
    /// How the camera projects the 3D scene onto the screen.
    pub(crate) camera_projection: CameraProjection,
    /// What the view draws in: the resolved map projection at the camera's zoom.
    pub(crate) projection: ViewProjection,
    pub(crate) pose: Pose,
    /// While terrain draws, the lowest ground near the center, in meters,
    /// exaggerated; the near and far planes then fit raised ground.
    pub(crate) terrain_min_elevation: Option<f64>,
    /// The lowest content below ground (0 or negative), in meters, used to
    /// extend the far plane without affecting `near_z`.
    pub(crate) min_content_elevation: f64,
}

impl ViewParams {
    pub(crate) fn new() -> Self {
        ViewParams {
            size: Size::default(),
            padding: EdgeInsets::default(),
            frustum_offset: EdgeInsets::default(),
            north_orientation: NorthOrientation::Upwards,
            center_clamped_to_ground: true,
            camera_projection: CameraProjection::Perspective,
            projection: ViewProjection::mercator(),
            pose: Pose {
                focus: Focus::default(),
                center_point: Point::new(0.0, 0.0),
                center_altitude: 0.0,
                scale: 1.0,
                bearing: 0.0,
                pitch: 0.0,
                roll: 0.0,
                fov: DEFAULT_FOV,
            },
            terrain_min_elevation: None,
            min_content_elevation: 0.0,
        }
    }
}

/// The matrices of a view, zero while its size is empty or its projection
/// can't be inverted. The globe's are zero unless it renders the globe.
#[derive(Clone, Copy, Debug)]
struct Matrices {
    projection: DMat4,
    inv_projection: DMat4,
    coord: DMat4,
    /// The inverse of `coord` from the center of the map: it takes a screen
    /// point to its offset from the center, which keeps the precision that
    /// the whole world's coordinates would lose.
    inverted_from_center: DMat4,
    globe_view_projection: DMat4,
    inv_globe_view_projection: DMat4,
    globe_clipping_plane: DVec4,
    globe_camera_position: DVec3,
}

impl Matrices {
    const ZERO: Matrices = Matrices {
        projection: DMat4::ZERO,
        inv_projection: DMat4::ZERO,
        coord: DMat4::ZERO,
        inverted_from_center: DMat4::ZERO,
        globe_view_projection: DMat4::ZERO,
        inv_globe_view_projection: DMat4::ZERO,
        globe_clipping_plane: DVec4::ZERO,
        globe_camera_position: DVec3::ZERO,
    };
}

/// A rectangle in a view, its edges in pixels from the view's top left.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ScreenRect {
    pub(crate) left: f64,
    pub(crate) top: f64,
    pub(crate) right: f64,
    pub(crate) bottom: f64,
}

impl ScreenRect {
    pub(crate) fn width(&self) -> f64 {
        self.right - self.left
    }

    pub(crate) fn height(&self) -> f64 {
        self.bottom - self.top
    }

    /// This rectangle less `insets` on each side.
    pub(crate) fn inset(&self, insets: &EdgeInsets) -> ScreenRect {
        ScreenRect {
            left: self.left + insets.left,
            top: self.top + insets.top,
            right: self.right - insets.right,
            bottom: self.bottom - insets.bottom,
        }
    }

    /// Whether `point` is inside this rectangle or on its edge: never for an
    /// empty one.
    pub(crate) fn contains(&self, point: ScreenCoordinate) -> bool {
        self.left < self.right
            && self.top < self.bottom
            && (self.left..=self.right).contains(&point.x)
            && (self.top..=self.bottom).contains(&point.y)
    }

    /// The largest rectangle inside this one with `point` in its middle, its
    /// half extent on each axis how far the nearer edge is, or `None` where
    /// `point` isn't inside this one, off its edges.
    pub(crate) fn centered_on(&self, point: ScreenCoordinate) -> Option<ScreenRect> {
        let half_width = (point.x - self.left).min(self.right - point.x);
        let half_height = (point.y - self.top).min(self.bottom - point.y);
        (half_width > 0.0 && half_height > 0.0).then_some(ScreenRect {
            left: point.x - half_width,
            top: point.y - half_height,
            right: point.x + half_width,
            bottom: point.y + half_height,
        })
    }
}

/// One view of a map: its camera, size and projection, and the matrices it
/// draws with. A view never changes: a map that moves its camera makes a new
/// one.
///
/// Angles are in radians. A view with an empty size, or a camera whose
/// projection can't be inverted, shows nothing.
#[derive(Clone, Debug)]
pub struct View(Arc<ViewData>);

#[derive(Debug)]
struct ViewData {
    params: ViewParams,
    matrices: OnceLock<Matrices>,
}

impl PartialEq for View {
    /// Two views are equal if they show the same: the matrices follow.
    fn eq(&self, other: &Self) -> bool {
        self.0.params == other.0.params
    }
}

impl Default for View {
    fn default() -> Self {
        View::new(ViewParams::new())
    }
}

impl View {
    pub(crate) fn new(params: ViewParams) -> Self {
        Self(Arc::new(ViewData { params, matrices: OnceLock::new() }))
    }

    /// Reuse the allocation while a command owns the only copy. Published
    /// snapshots retain their own immutable parameters and geometry.
    pub(super) fn replace(&mut self, params: ViewParams) {
        if let Some(view) = Arc::get_mut(&mut self.0) {
            view.params = params;
            view.matrices.take();
        } else {
            *self = Self::new(params);
        }
    }

    // Constraint and animation samples often never need a projection matrix.
    fn matrices(&self) -> &Matrices {
        self.0.matrices.get_or_init(|| self.compute_matrices())
    }

    pub(crate) fn params(&self) -> &ViewParams {
        &self.0.params
    }

    /// This view with its far plane extended to cover content down to
    /// `min_content_elevation` meters below ground (0 or lower).
    #[must_use]
    pub(crate) fn with_min_content_elevation(&self, min_content_elevation: f64) -> Self {
        let min_content_elevation =
            if min_content_elevation.is_finite() { min_content_elevation.min(0.0) } else { 0.0 };
        if min_content_elevation == self.params().min_content_elevation {
            return self.clone();
        }
        let mut params = self.params().clone();
        params.min_content_elevation = min_content_elevation;
        View::new(params)
    }

    /// The matrices, from the view's parameters alone.
    fn compute_matrices(&self) -> Matrices {
        if self.params().size.is_empty() {
            return Matrices::ZERO;
        }
        let projection = self.projection_matrix_with(self.near_z(), false);
        let coord = self.coordinate_point_matrix(&projection);
        let from_center = coord * DMat4::from_translation(self.center_coordinate());
        let (Some(inv_projection), Some(inverted_from_center)) = (projection.try_inverse(), from_center.try_inverse())
        else {
            return Matrices::ZERO;
        };
        let mut matrices = Matrices { projection, inv_projection, coord, inverted_from_center, ..Matrices::ZERO };
        if self.is_globe() {
            let globe_radius = self.globe_radius();
            let globe_view_projection = VerticalPerspectiveProjection::globe_view_projection_matrix(self, globe_radius);
            matrices.globe_view_projection = globe_view_projection;
            matrices.inv_globe_view_projection = globe_view_projection.try_inverse().unwrap_or(DMat4::IDENTITY);
            matrices.globe_clipping_plane = VerticalPerspectiveProjection::clipping_plane(self, globe_radius);
            matrices.globe_camera_position = VerticalPerspectiveProjection::camera_position(self, globe_radius);
        }
        matrices
    }

    // MARK: - Dimensions

    /// The size, in logical pixels.
    #[must_use]
    pub fn size(&self) -> Size {
        self.params().size
    }

    /// Insets that move the vanishing point off the center of the view.
    #[must_use]
    pub(crate) fn frustum_offset(&self) -> EdgeInsets {
        self.params().frustum_offset
    }

    /// The viewport's padding: insets from the view's edges that leave the
    /// visible area.
    #[must_use]
    pub(crate) fn padding(&self) -> EdgeInsets {
        self.params().padding
    }

    /// Where the center draws, as a fraction of the visible area.
    #[must_use]
    pub(crate) fn focus(&self) -> Focus {
        self.params().pose.focus
    }

    #[must_use]
    pub(crate) fn north_orientation(&self) -> NorthOrientation {
        self.params().north_orientation
    }

    /// Whether the active projection represents geographic coordinates with a
    /// meaningful North direction (`true` on Mercator, the globe, and
    /// spherical registered projections; `false` on planar projections such as
    /// `identity` or `org.maplibre.mlnrs.plugin.planar`).
    #[must_use]
    pub fn is_geographic(&self) -> bool {
        self.is_globe() || self.params().projection.world().is_geographic()
    }

    /// Where true geographic North points on screen at the camera's center,
    /// ignoring pitch perspective.
    #[must_use]
    pub fn north_direction(&self) -> NorthDirection {
        self.north_direction_at(&self.center(WrapMode::Unwrapped))
    }

    /// Where true geographic North points on screen at `lat_lng`, ignoring
    /// pitch perspective.
    ///
    /// Accounts for the projection's local meridian orientation (or spherical
    /// meridian orientation on the globe), camera bearing, roll, and
    /// `north_orientation`. Returns [`NorthDirection::AtPole`] at either pole,
    /// and [`NorthDirection::Unavailable`] on non-geographic projections,
    /// outside the projection's domain, or on the occluded far side of the
    /// globe.
    #[must_use]
    pub fn north_direction_at(&self, lat_lng: &LatLng) -> NorthDirection {
        if !self.is_geographic() {
            return NorthDirection::Unavailable;
        }
        let lat = lat_lng.latitude();
        let lon = lat_lng.longitude();
        if !lat.is_finite() || !lon.is_finite() || lat.abs() > 90.0 {
            return NorthDirection::Unavailable;
        }
        let bearing_deg = mln_style::math::rad2deg(self.params().pose.bearing);
        let roll_deg = mln_style::math::rad2deg(self.params().pose.roll);
        let north_orient_deg = mln_style::math::rad2deg(self.north_orientation_angle());

        let transition = self.projection_transition();
        if transition == 0.0 {
            return match self.params().projection.world().local_ground_frame_at(lat_lng) {
                LocalGroundFrame::Geographic(frame) => {
                    let north_az = frame.north_azimuth_deg();
                    NorthDirection::Angle(wrap_degrees_signed(north_az + north_orient_deg - bearing_deg - roll_deg))
                }
                LocalGroundFrame::AtPole { pole, .. } => NorthDirection::AtPole(pole),
                LocalGroundFrame::Planar(_) | LocalGroundFrame::Unavailable => NorthDirection::Unavailable,
            };
        }

        if self.is_location_occluded(lat_lng) {
            return NorthDirection::Unavailable;
        }
        if lat.abs() >= 90.0 - POLE_EPSILON_DEG {
            return NorthDirection::AtPole(if lat >= 0.0 { Pole::North } else { Pole::South });
        }

        let (sin_phi, cos_phi) = mln_style::math::deg2rad(lat).sin_cos();
        let (sin_lam, cos_lam) = mln_style::math::deg2rad(lon).sin_cos();
        let tangent_north = DVec3::new(-sin_lam * sin_phi, cos_phi, -cos_lam * sin_phi);
        let center = self.center(WrapMode::Unwrapped);
        let rot = DMat3::from_rotation_z(-self.north_orientation_angle())
            * DMat3::from_rotation_z(self.params().pose.roll)
            * DMat3::from_rotation_z(self.params().pose.bearing)
            * DMat3::from_rotation_x(mln_style::math::deg2rad(center.latitude()))
            * DMat3::from_rotation_y(-mln_style::math::deg2rad(center.longitude()));
        let v = rot * tangent_north;
        let len = v.x.hypot(v.y);
        if !len.is_finite() || len < 1e-9 {
            return NorthDirection::Unavailable;
        }
        if transition < 1.0 {
            let flat_deg = wrap_degrees_signed(north_orient_deg - bearing_deg - roll_deg);
            let (sin_f, cos_f) = mln_style::math::deg2rad(flat_deg).sin_cos();
            let bx = (1.0 - transition) * sin_f + transition * (v.x / len);
            let by = (1.0 - transition) * cos_f + transition * (v.y / len);
            if bx.hypot(by) >= 1e-9 {
                return NorthDirection::Angle(wrap_degrees_signed(mln_style::math::rad2deg(bx.atan2(by))));
            }
        }
        NorthDirection::Angle(wrap_degrees_signed(mln_style::math::rad2deg(v.x.atan2(v.y))))
    }

    /// Returns the `CameraOptions::bearing` value in `(-180, 180]` that aligns
    /// geographic `heading_deg` (degrees clockwise from true North) with the
    /// map's up axis at `lat_lng` (when the camera is centered at `lat_lng` on
    /// the globe, or anywhere on flat projections).
    ///
    /// Pass `0.0` to align true North with map-up (for example, when resetting
    /// a compass), or a course heading for heading-up navigation. Returns
    /// `None` on non-geographic projections, at either pole, or outside the
    /// projection's domain.
    #[must_use]
    pub fn bearing_for_heading_at(&self, lat_lng: &LatLng, heading_deg: f64) -> Option<f64> {
        if !self.is_geographic() || !heading_deg.is_finite() {
            return None;
        }
        let lat = lat_lng.latitude();
        let lon = lat_lng.longitude();
        if !lat.is_finite() || !lon.is_finite() || lat.abs() > 90.0 {
            return None;
        }
        if self.is_globe() {
            if lat.abs() >= 90.0 - POLE_EPSILON_DEG {
                return None;
            }
            return Some(wrap_degrees_signed(heading_deg));
        }
        match self.params().projection.world().local_ground_frame_at(lat_lng) {
            LocalGroundFrame::Geographic(frame) => Some(frame.grid_azimuth_deg(heading_deg)),
            LocalGroundFrame::AtPole { .. } | LocalGroundFrame::Planar(_) | LocalGroundFrame::Unavailable => None,
        }
    }

    /// The rotation that the north orientation adds, in radians.
    #[must_use]
    pub(crate) fn north_orientation_angle(&self) -> f64 {
        match self.params().north_orientation {
            NorthOrientation::Upwards => 0.0,
            NorthOrientation::Rightwards => PI / 2.0,
            NorthOrientation::Downwards => PI,
            NorthOrientation::Leftwards => -PI / 2.0,
        }
    }

    /// Whether the map's center stands on its terrain
    /// ([`Viewport::center_clamped_to_ground`]).
    #[must_use]
    pub(crate) fn center_clamped_to_ground(&self) -> bool {
        self.params().center_clamped_to_ground
    }

    /// The visible area: the view less the viewport's padding.
    pub(crate) fn visible_area(&self) -> ScreenRect {
        let Size { width, height } = self.size();
        ScreenRect { left: 0.0, top: 0.0, right: f64::from(width), bottom: f64::from(height) }.inset(&self.padding())
    }

    /// The pixel, from the top left, where the center would draw at `focus`,
    /// its fraction of the way across the visible area.
    pub(crate) fn focal_point_for(&self, focus: Focus) -> ScreenCoordinate {
        // Interpolating between the edges puts a focus of 0 or 1 exactly on
        // one.
        let area = self.visible_area();
        ScreenCoordinate::new(
            interpolate(&area.left, &area.right, focus.x),
            interpolate(&area.top, &area.bottom, focus.y),
        )
    }

    /// The focal point: the pixel, from the top left, where the center
    /// draws, the focus's fraction of the way across the visible area.
    pub(crate) fn focal_point(&self) -> ScreenCoordinate {
        self.focal_point_for(self.focus())
    }

    /// The focal point's offset from the middle of the view, in pixels.
    pub(crate) fn center_offset(&self) -> ScreenCoordinate {
        let (focal, size) = (self.focal_point(), self.size());
        ScreenCoordinate::new(focal.x - 0.5 * f64::from(size.width), focal.y - 0.5 * f64::from(size.height))
    }

    // MARK: - Camera

    /// The center. `WrapMode::Unwrapped` keeps the copy of the world that
    /// the camera is in; a world that doesn't wrap has no copies.
    #[must_use]
    pub fn center(&self, wrap_mode: WrapMode) -> LatLng {
        self.world().unproject_from_center(&self.params().pose.center_point, 1.0 / TILE_SIZE_D, wrap_mode)
    }

    /// Zoom in the units used for motion.
    pub(crate) fn apparent_zoom(&self) -> ApparentZoom {
        self.params().pose.apparent_zoom(&self.params().projection)
    }

    /// Zoom in the units used for dynamic limits.
    pub(crate) fn ground_zoom(&self) -> GroundZoom {
        self.params().pose.ground_zoom(&self.params().projection)
    }

    /// The globe's radius in logical pixels.
    pub(crate) fn globe_radius(&self) -> f64 {
        VerticalPerspectiveProjection::globe_radius_at(self.apparent_zoom())
    }

    /// The center in the world copy the camera is in.
    #[must_use]
    pub fn center_unwrapped(&self) -> UnwrappedLatLng {
        UnwrappedLatLng::as_given(self.center(WrapMode::Unwrapped))
    }

    /// The world copy of `location` nearest the center, which bounds can keep
    /// past the antimeridian; `location` itself in a world that doesn't wrap.
    #[must_use]
    pub fn lat_lng_near_center(&self, location: &LatLng) -> LatLng {
        if !self.params().projection.world().wraps() {
            return *location;
        }
        let center = self.center(WrapMode::Unwrapped);
        let wrapped_center = center.wrapped();
        let mut nearest = location.wrapped();
        nearest.unwrap_for_shortest_path(&wrapped_center);
        LatLng::saturating(
            nearest.latitude(),
            nearest.longitude() + center.longitude() - wrapped_center.longitude(),
            WrapMode::Unwrapped,
        )
    }

    /// The center's altitude, in meters.
    #[must_use]
    pub fn center_altitude(&self) -> f64 {
        self.params().pose.center_altitude
    }

    /// Meters per pixel at the zoom, as at the center: the scale of every
    /// height the matrices place, so that a point at the center's altitude
    /// draws at the center.
    pub(crate) fn meters_per_pixel(&self) -> f64 {
        // At a zoom in the zoom range: the globe's zooms below it scale
        // heights as zoom 0 does.
        let scale = 2.0f64.powf(mln_style::math::clamp_f64(self.zoom(), MIN_ZOOM, MAX_ZOOM));
        self.params().projection.world().height_meters_per_world_unit(&self.center(WrapMode::Unwrapped))
            / world_size(scale)
    }

    /// How many meters on the ground a world unit spans at `lat_lng`, whatever
    /// the pitch, as the map's world mapping measures them
    /// ([`WorldMapping::ground_meters_per_world_unit`]): Web Mercator's scale
    /// at its latitude, also on the globe; in a registered projection, along
    /// the screen's x axis across 100 pixels of the flat map at the zoom,
    /// without the pitch's perspective. NaN where the projection has no place
    /// there.
    #[must_use]
    pub fn ground_meters_per_world_unit_at(&self, lat_lng: &LatLng) -> f64 {
        self.ground_meters_per_world_unit_at_lng_lat([lat_lng.longitude(), lat_lng.latitude()])
    }

    /// [`ground_meters_per_world_unit_at`](Self::ground_meters_per_world_unit_at)
    /// a lng/lat in degrees.
    fn ground_meters_per_world_unit_at_lng_lat(&self, lng_lat: [f64; 2]) -> f64 {
        let world = self.params().projection.world();
        let coord = mln_style::crs::CrsLatLng::new(lng_lat[1], lng_lat[0]);
        let mut place = [[0.0; 2]];
        world.world_from_lat_lngs(&[coord], &mut place);
        let [dx, dy] = self.screen_x_axis_at(&Point::new(place[0][0], place[0][1]));
        let span = SCALE_SPAN_PX / world_size(self.scale());
        world.ground_meters_per_world_unit(coord, [dx * span, dy * span])
    }

    /// How many meters a pixel spans at `lat_lng`, whatever the pitch: on the
    /// globe, the sphere's ground scale (`GLOBE_RADIUS_METERS / globe_radius`,
    /// blended with Web Mercator during a projection transition); on flat
    /// projections, the ground meters a world unit spans there
    /// ([`ground_meters_per_world_unit_at`](Self::ground_meters_per_world_unit_at))
    /// over the pixels a world unit spans at the zoom within the zoom range.
    /// NaN where the projection has no place there.
    #[must_use]
    pub fn meters_per_pixel_at(&self, lat_lng: &LatLng) -> f64 {
        self.meters_per_pixel_at_lng_lat([lat_lng.longitude(), lat_lng.latitude()])
    }

    /// What expressions that read the camera evaluate in the view.
    #[must_use]
    pub fn camera_context(&self) -> CameraContext {
        let camera = self.camera();
        let size = self.size();
        CameraContext {
            zoom: camera.zoom,
            bearing: camera.bearing,
            pitch: camera.pitch,
            roll: camera.roll,
            field_of_view: camera.fov,
            center: camera.center,
            center_altitude: camera.center_altitude,
            viewport_width: f64::from(size.width),
            viewport_height: f64::from(size.height),
            meters_per_pixel: self.meters_per_pixel_at(&camera.center),
            is_globe: self.is_globe(),
        }
    }

    /// [`meters_per_pixel_at`](Self::meters_per_pixel_at) a lng/lat in
    /// degrees.
    pub(crate) fn meters_per_pixel_at_lng_lat(&self, lng_lat: [f64; 2]) -> f64 {
        let transition = self.projection_transition();
        if transition > 0.0 {
            if !lng_lat[0].is_finite() || !lng_lat[1].is_finite() {
                return f64::NAN;
            }
            let globe_mpp = VerticalPerspectiveProjection::GLOBE_RADIUS_METERS / self.globe_radius();
            if transition >= 1.0 {
                return globe_mpp;
            }
            let flat_mpp = self.ground_meters_per_world_unit_at_lng_lat(lng_lat) / world_size(self.scale());
            return 1.0 / interpolate(&(1.0 / flat_mpp), &(1.0 / globe_mpp), transition);
        }
        let scale = 2.0f64.powf(mln_style::math::clamp_f64(self.zoom(), MIN_ZOOM, MAX_ZOOM));
        self.ground_meters_per_world_unit_at_lng_lat(lng_lat) / world_size(scale)
    }

    /// The direction in the world square of the screen's x axis at the place
    /// `at` on the flat map, a unit vector: the world square's x axis where
    /// the screen has no direction there, as while the size is empty.
    fn screen_x_axis_at(&self, at: &Point<f64>) -> [f64; 2] {
        let screen = self.world_to_pixel(at);
        let next = self.screen_coordinate_to_world_at(&ScreenCoordinate::new(screen.x + 1.0, screen.y), 0.0);
        let (dx, dy) = (next.x - at.x, next.y - at.y);
        let length = dx.hypot(dy);
        if length > 0.0 && length.is_finite() { [dx / length, dy / length] } else { [1.0, 0.0] }
    }

    /// The center's altitude in pixels at the zoom.
    fn center_altitude_pixels(&self) -> f64 {
        // A center at sea level, as on most maps, spares the conversion's
        // transcendental functions on every new view.
        if self.params().pose.center_altitude == 0.0 {
            return self.params().pose.center_altitude;
        }
        self.params().pose.center_altitude / self.meters_per_pixel()
    }

    #[must_use]
    pub fn zoom(&self) -> f64 {
        self.mercator_zoom().as_f64()
    }

    pub(crate) fn mercator_zoom(&self) -> MercatorZoom {
        MercatorZoom::from_scale(self.scale())
    }

    /// The zoom, rounded down and clamped to the `u8` range.
    #[must_use]
    pub fn integer_zoom(&self) -> u8 {
        f64::max(0.0, self.zoom()) as u8
    }

    /// 2 to the power of the zoom.
    #[must_use]
    pub(crate) fn scale(&self) -> f64 {
        self.params().pose.scale
    }

    /// The map's offset from the world's center along x, in pixels at the
    /// scale: the negated center.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn x(&self) -> f64 {
        -self.params().pose.center_point.x * world_size(self.scale())
    }

    /// The map's offset from the world's center along y.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn y(&self) -> f64 {
        -self.params().pose.center_point.y * world_size(self.scale())
    }

    /// How lng/lat maps to the world square: Mercator, or the registered
    /// projection the map draws in.
    #[must_use]
    pub fn world(&self) -> &WorldMapping {
        self.params().projection.world()
    }

    /// The center's place in the world square.
    pub(crate) fn center_world(&self) -> Point<f64> {
        Point::new(0.5 + self.params().pose.center_point.x, 0.5 + self.params().pose.center_point.y)
    }

    /// The center's longitude, unwrapped, which tiles follow into another
    /// world copy as the center crosses the antimeridian; 0 on the full globe
    /// and in a world that doesn't wrap, which have no copies.
    #[must_use]
    pub fn world_copy_longitude(&self) -> f64 {
        if self.params().projection.world().wraps() && self.projection_transition() < 1.0 {
            self.center(WrapMode::Unwrapped).longitude()
        } else {
            0.0
        }
    }

    /// The map's rotation, clockwise in radians.
    #[must_use]
    pub fn bearing_rad(&self) -> f64 {
        self.params().pose.bearing
    }

    /// The tilt toward the horizon. 0 looks straight down. A negative pitch,
    /// which a gesture stretching past a flat map reaches, leans the camera
    /// the other way, toward the bottom of the view: the same camera as the
    /// positive pitch with the map turned and the view rolled half a turn.
    #[must_use]
    pub fn pitch(&self) -> f64 {
        self.params().pose.pitch
    }

    /// The pitch and roll of the same camera with a pitch of at least 0: a
    /// negative pitch is its opposite rolled half a turn, which puts the far
    /// side of the map, its horizon and its far plane, up the view.
    pub(crate) fn upright_pitch_and_roll(&self) -> (f64, f64) {
        let Pose { pitch, roll, .. } = self.params().pose;
        if pitch < 0.0 { (-pitch, mln_style::math::wrap(roll + PI, -PI, PI)) } else { (pitch, roll) }
    }

    /// Clockwise ground bearing in the same basis as `upright_pitch_and_roll`.
    pub(crate) fn upright_bearing_rad(&self) -> f64 {
        if self.pitch() < 0.0 { self.bearing_rad() - PI } else { self.bearing_rad() }
    }

    #[must_use]
    pub fn roll(&self) -> f64 {
        self.params().pose.roll
    }

    /// The vertical field of view in radians.
    #[must_use]
    pub fn fov(&self) -> f64 {
        self.params().pose.fov
    }

    /// The field of view that the perspective projections use: [`fov`]
    /// rounded to `f32`, the precision of the camera that drew the render
    /// tests' expected images. At full precision, edges land a fraction of a
    /// pixel away from theirs.
    ///
    /// [`fov`]: Self::fov
    pub(crate) fn perspective_fov(&self) -> f64 {
        f64::from(self.params().pose.fov as f32)
    }

    /// The distance from the camera to the center, in pixels.
    #[must_use]
    pub fn camera_to_center_distance(&self) -> f64 {
        0.5 * f64::from(self.params().size.height) / (self.params().pose.fov / 2.0).tan()
    }

    /// How far up the map the horizon can lie from the focal point, in
    /// pixels. Past 89.25 degrees of pitch it lies behind the focal point.
    fn horizon_limit(&self, distance: f64) -> f64 {
        distance * (max_mercator_horizon_angle() - self.upright_pitch_and_roll().0).tan()
    }

    /// Signed distance up the map from the focal point to the viewport center.
    fn focal_to_center_up(&self) -> f64 {
        let offset = self.center_offset();
        DVec2::new(-offset.x, offset.y).dot(self.up_the_map())
    }

    /// The horizon for a centered view, 0.85 of the way to the flat map's
    /// geometric horizon, within the limit on tile coverage.
    #[must_use]
    pub(crate) fn mercator_horizon(&self) -> f64 {
        let pitch = self.upright_pitch_and_roll().0;
        let distance = self.camera_to_center_distance();
        (distance * ((PI / 2.0 - pitch).tan() * 0.85)).min(self.horizon_limit(distance))
    }

    /// How far up the map from the viewport center the sky starts, in pixels.
    /// The horizon stays fixed until the focal point moves far enough that
    /// the ground can no longer reach it.
    #[must_use]
    pub(crate) fn sky_horizon(&self) -> f64 {
        self.mercator_horizon().min(self.horizon_limit(self.camera_to_center_distance()) - self.focal_to_center_up())
    }

    #[must_use]
    pub(crate) fn camera_projection(&self) -> CameraProjection {
        self.params().camera_projection
    }

    /// The camera, in degrees, as the map reports it.
    #[must_use]
    pub(crate) fn camera(&self) -> Camera {
        Camera {
            center: self.center(WrapMode::Unwrapped),
            center_altitude: self.center_altitude(),
            focus: self.focus(),
            zoom: self.zoom(),
            bearing: mln_style::math::rad2deg(self.params().pose.bearing),
            pitch: mln_style::math::rad2deg(self.params().pose.pitch),
            roll: mln_style::math::rad2deg(self.params().pose.roll),
            fov: mln_style::math::rad2deg(self.params().pose.fov),
        }
    }

    /// The view as its public description, at `scale_factor` physical pixels
    /// in each logical pixel.
    #[must_use]
    pub fn map_view(&self, scale_factor: f64) -> MapView {
        MapView {
            camera: self.camera(),
            extent: LogicalExtent { size: self.params().size, scale_factor },
            viewport: Viewport {
                padding: self.params().padding,
                north_orientation: self.params().north_orientation,
                center_clamped_to_ground: self.params().center_clamped_to_ground,
                frustum_offset: self.params().frustum_offset,
                camera_projection: self.params().camera_projection,
            },
            projection: self.params().projection.clone(),
        }
    }

    /// Whether the view shows anything: it has a size and a scale.
    #[must_use]
    pub(crate) fn is_valid(&self) -> bool {
        !self.params().size.is_empty() && self.scale().is_finite() && self.scale() > 0.0
    }

    /// The camera's position and orientation, or the default pose while the
    /// view isn't valid.
    pub(crate) fn camera_pose(&self) -> CameraPose {
        if !self.is_valid() {
            return CameraPose::default();
        }
        let world_size = world_size(self.scale());
        let point = self.params().pose.center_point;
        let center =
            DVec3::new((0.5 + point.x) * world_size, (0.5 + point.y) * world_size, self.center_altitude_pixels());
        // Orient the camera, then move it back from the center along its line
        // of sight.
        let mut camera =
            CameraPose::from_angles(DVec3::ZERO, self.params().pose.roll, self.params().pose.pitch, self.bearing_rad());
        camera.position = (center - camera.forward() * self.camera_to_center_distance()) / world_size;
        camera
    }

    /// The camera's position and orientation.
    #[must_use]
    pub(crate) fn free_camera_options(&self) -> FreeCameraOptions {
        let camera = self.camera_pose();
        FreeCameraOptions { position: Some(camera.position), orientation: Some(camera.orientation) }
    }

    /// Where the camera's eye is: its point in the world square at zoom 0,
    /// Web Mercator's or a registered projection's (from 0 to 1 across, y
    /// south), and its altitude in meters, of the meters the
    /// view places heights in ([`center_altitude`](Self::center_altitude)).
    /// On the globe it is the point under the eye, in the world copy nearest
    /// the center, with y past 0 or 1 over a polar cap, and the eye's height
    /// above the sea-level sphere.
    #[must_use]
    pub fn eye_position(&self) -> DVec3 {
        if self.is_globe() && self.is_valid() {
            let eye = self.matrices().globe_camera_position;
            return VerticalPerspectiveProjection::sphere_point_to_world(self, eye).unwrap_or(eye);
        }
        let position = self.camera_pose().position;
        let world_size = world_size(self.scale());
        DVec3::new(position.x, position.y, position.z * world_size * self.meters_per_pixel())
    }

    /// A 3 by 3 grid over the plane where the renderer clips the terrain and
    /// what stands on it, its corners, the middles of its edges and its
    /// center, in the units of [`eye_position`](Self::eye_position): ground
    /// above a point shows as a hole into it. That plane is where the
    /// projection matrix's clip z is 0, about twice as far as its near
    /// plane, as every backend's 3D layers drop what is nearer
    /// (`render::frame_projection`). On the globe it is the globe matrix's,
    /// which OpenGL clips nearer, at its near plane, so the points are
    /// farther than they need to be there, never nearer. All are the eye
    /// while the view shows nothing.
    #[must_use]
    pub(crate) fn near_plane_points(&self) -> [DVec3; 9] {
        let eye = self.eye_position();
        if self.matrices().projection == DMat4::ZERO {
            return [eye; 9];
        }
        let clip = |index: usize| DVec3::new((index % 3) as f64 - 1.0, (index / 3) as f64 - 1.0, 0.0);
        if self.is_globe() {
            let inverse = self.matrices().inv_globe_view_projection;
            return std::array::from_fn(|index| {
                let point = inverse.project_point3(clip(index));
                VerticalPerspectiveProjection::sphere_point_to_world(self, point).unwrap_or(eye)
            });
        }
        let world_size = world_size(self.scale());
        std::array::from_fn(|index| {
            let point = self.matrices().inv_projection.project_point3(clip(index));
            DVec3::new(point.x / world_size, point.y / world_size, point.z)
        })
    }

    // MARK: - Projection

    /// 0 is flat, 1 is the globe, in between is the transition.
    #[must_use]
    pub(crate) fn projection_transition(&self) -> f64 {
        self.params().projection.globe_transition()
    }

    /// Whether the view draws the globe, also while it hands over to or from
    /// Mercator.
    #[must_use]
    pub fn is_globe(&self) -> bool {
        self.params().projection.globe_transition() > 0.0
    }

    /// The globe while [`is_globe`](Self::is_globe), Mercator otherwise.
    #[must_use]
    pub fn projection(&self) -> crate::camera::Projection {
        if self.is_globe() {
            crate::camera::Projection::VerticalPerspective
        } else {
            crate::camera::Projection::Mercator
        }
    }

    /// The same camera, size and center altitude on Mercator: the view at a
    /// projection transition of 0. A view on Mercator is its own.
    #[must_use]
    pub(crate) fn mercator(&self) -> View {
        if !self.is_globe() {
            return self.clone();
        }
        View::new(ViewParams { projection: ViewProjection::mercator(), ..self.params().clone() })
    }

    /// The tile-to-world matrix of a tile at the view's scale.
    #[must_use]
    pub(crate) fn tile_matrix(&self, tile_id: &UnwrappedTileID) -> DMat4 {
        mercator_tile_matrix(tile_id, self.scale())
    }

    /// The projection of a tile, through `proj_matrix`.
    #[must_use]
    pub(crate) fn projection_data_with(&self, tile_id: &UnwrappedTileID, proj_matrix: &DMat4) -> ProjectionData {
        let mercator_matrix = *proj_matrix * self.tile_matrix(tile_id);
        self.projection().projection_data(self, tile_id, &mercator_matrix)
    }

    /// The projection of a tile, through the projection matrix.
    #[must_use]
    pub fn projection_data(&self, tile_id: &UnwrappedTileID) -> ProjectionData {
        self.projection_data_with(tile_id, &self.matrices().projection)
    }

    /// The projection of a tile whose Mercator tile-to-clip matrix is
    /// `mercator_matrix`.
    #[must_use]
    pub(crate) fn projection_data_for_matrix(
        &self,
        tile_id: &UnwrappedTileID,
        mercator_matrix: &DMat4,
    ) -> ProjectionData {
        self.projection().projection_data(self, tile_id, mercator_matrix)
    }

    /// The lowest ground near the center while terrain draws, in meters,
    /// exaggerated; `None` without terrain
    /// (`TransformState::set_terrain_min_elevation`).
    #[must_use]
    pub fn terrain_min_elevation(&self) -> Option<f64> {
        self.params().terrain_min_elevation
    }

    /// The distance from the camera to the near plane of the projection matrix,
    /// in pixels: 1, or a fiftieth of the view's height while terrain draws,
    /// for the depth precision raised ground needs. The globe's matrix takes it
    /// while terrain draws too.
    #[must_use]
    pub(crate) fn near_z(&self) -> f64 {
        match self.params().terrain_min_elevation {
            Some(_) => f64::from(self.params().size.height) / 50.0,
            None => 1.0,
        }
    }

    /// A tighter near plane for flat 2D layers when the horizon is visible:
    /// half the minimum eye-space depth of any point on the `z = 0` plane
    /// inside the viewport, bounded between [`near_z`](Self::near_z) and the
    /// 3D near-clipped plane (`height / 50`). Keeping `far_z / near_z` smaller
    /// steepens the NDC depth gradient across the horizon so GPUs that clip
    /// against quantized window depth still cut cleanly at the far plane.
    #[must_use]
    pub(crate) fn horizon_near_z(&self) -> f64 {
        let base = self.near_z();
        if self.is_globe() || !self.shows_horizon() || self.params().terrain_min_elevation.is_some() {
            return base;
        }
        let params = self.params();
        let half_width = 0.5 * f64::from(params.size.width);
        let half_height = 0.5 * f64::from(params.size.height);
        if half_height <= 0.0 {
            return base;
        }
        let camera_altitude =
            params.pose.pitch.cos() * self.camera_to_center_distance() + self.center_altitude_pixels();
        if camera_altitude <= 0.0 {
            return base;
        }
        let offset = self.center_offset();
        let max_dx = half_width + offset.x.abs();
        let max_dy = half_height + offset.y.abs();
        let tan_corner = (max_dx.hypot(max_dy) / half_height) * (self.perspective_fov() / 2.0).tan();
        let cos_corner = 1.0 / (1.0 + tan_corner * tan_corner).sqrt();
        let max_near = (f64::from(params.size.height) / 50.0).min(self.far_z() * 0.1).max(base);
        (0.5 * camera_altitude * cos_corner).clamp(base, max_near)
    }

    /// In pixels at the zoom, how far the camera is from sea level along the
    /// view, past the center by its altitude, at the pitch up to the horizon's
    /// limit, and at least half the distance to the center.
    #[must_use]
    pub(crate) fn camera_to_sea_level_distance(&self) -> f64 {
        let camera_to_center_distance = self.camera_to_center_distance();
        let limited_pitch = self.upright_pitch_and_roll().0.min(max_mercator_horizon_angle());
        f64::max(
            camera_to_center_distance / 2.0,
            camera_to_center_distance + self.center_altitude_pixels() / limited_pitch.cos(),
        )
    }

    /// The distance from the camera to the far plane of the projection matrix,
    /// in pixels at the zoom: where the top of the view or the horizon,
    /// whichever is nearer, meets the plane of the lowest of the center, the
    /// ground and 100 m below the camera. The ground is sea level, or the
    /// terrain's lowest ground while terrain draws. The frustum offset shortens
    /// it. In a registered projection the depth below the camera is the same
    /// share of its world as 100 m is of Mercator's, so that its far plane is
    /// Mercator's for a view of the same share of the world.
    #[must_use]
    pub(crate) fn far_z(&self) -> f64 {
        self.far_z_with(self.params().min_content_elevation)
    }

    /// [`far_z`](Self::far_z) for the ground plane or terrain surface, ignoring any
    /// below-ground content extension (for fog depth normalization).
    #[must_use]
    pub(crate) fn ground_far_z(&self) -> f64 {
        self.far_z_with(0.0)
    }

    fn far_z_with(&self, min_content_elevation: f64) -> f64 {
        let params = self.params();
        let camera_to_center_distance = self.camera_to_center_distance();
        let pixels_per_meter = 1.0 / self.meters_per_pixel();

        // Heights in pixels at the zoom.
        let ground = (params.terrain_min_elevation.unwrap_or(0.0) + min_content_elevation.min(0.0)) * pixels_per_meter;
        let center_altitude = self.center_altitude_pixels();
        let pitch = self.upright_pitch_and_roll().0;
        let limited_pitch = pitch.min(max_mercator_horizon_angle());
        let camera_to_sea_level_distance = self.camera_to_sea_level_distance();
        let camera_altitude = pitch.cos() * camera_to_center_distance + center_altitude;
        // A fixed 100 m would reach far below the ground of a small world,
        // such as the identity's 180 m one, and draw it to the horizon.
        let world = params.projection.world();
        let below_camera = 100.0 * (world.world_extent_meters() / MERCATOR.world_extent_meters());
        let lowest = center_altitude.min(ground).min(camera_altitude - below_camera * pixels_per_meter);
        let lowest_plane = if lowest < 0.0 {
            camera_to_sea_level_distance - lowest / limited_pitch.cos()
        } else {
            camera_to_sea_level_distance
        };

        (limited_pitch.sin() * self.distance_past_center(lowest_plane) + lowest_plane) * 1.01
    }

    /// How far past the center of the view, along a plane under the camera
    /// that the line of sight meets `plane` pixels away, the view draws the
    /// plane: to where the ray to its edge farthest up the map meets it, or
    /// the ray to the horizon where that is nearer. The law of sines in the
    /// triangle of the camera, the center and that place, whose angle there
    /// is taken as no less than 0.01 radians.
    fn distance_past_center(&self, plane: f64) -> f64 {
        let ground_angle = PI / 2.0 + self.upright_pitch_and_roll().0;
        let along = |angle: f64| {
            angle.sin() * plane / mln_style::math::clamp_f64(PI - ground_angle - angle, 0.01, PI - 0.01).sin()
        };
        along(self.tan_fov_above_center().atan()).min(along(self.fov_center_to_horizon()))
    }

    /// Whether a flat map ends inside the view: its edge farthest up the map
    /// reaches past the horizon, where the sky starts.
    #[must_use]
    pub(crate) fn shows_horizon(&self) -> bool {
        self.fov_center_to_horizon() < self.tan_fov_above_center().atan()
    }

    /// The tangent of the angle from the focal point to the view's edge
    /// farthest up the map, in units where 1 is a pixel at the center of the
    /// map: to the top edge of an upright view, and to its farthest corner as
    /// the view turns.
    fn tan_fov_above_center(&self) -> f64 {
        let params = self.params();
        let half_width = 0.5 * f64::from(params.size.width);
        let half_height = 0.5 * f64::from(params.size.height);
        let offset = self.center_offset();
        // The view's reach from its focal point to each edge, in pixels.
        let (left, right) = (half_width + offset.x, half_width - offset.x);
        let (top, bottom) = (half_height + offset.y - params.frustum_offset.top, half_height - offset.y);
        let up = self.up_the_map();
        let reach = (up.x * right).max(-up.x * left) + (up.y * top).max(-up.y * bottom);
        reach / half_height * (params.pose.fov / 2.0).tan()
    }

    /// The angle from the focal point up the map to the ground's horizon.
    /// The ground must reach the focal point even when the sky starts below it.
    fn fov_center_to_horizon(&self) -> f64 {
        let camera_to_center = self.camera_to_center_distance();
        let horizon = self.mercator_horizon();
        let min_horizon_angle = PI / 2.0 - max_mercator_horizon_angle();
        if (horizon / camera_to_center).atan() <= min_horizon_angle {
            return min_horizon_angle;
        }
        let reach =
            mln_style::math::clamp_f64(horizon + self.focal_to_center_up(), 0.0, self.horizon_limit(camera_to_center));
        (reach / camera_to_center).atan()
    }

    /// How far up the map from the focal point, in pixels, the view draws a
    /// flat map's sea level: where the place [`far_z`](Self::far_z) reaches
    /// on a plane at sea level draws, whatever the zoom and the center's
    /// altitude. The far plane of a view whose lowest plane is under sea
    /// level is farther.
    pub(crate) fn sea_level_reach(&self) -> f64 {
        let (sin, cos) = self.upright_pitch_and_roll().0.min(max_mercator_horizon_angle()).sin_cos();
        let past = self.distance_past_center(1.0);
        self.camera_to_center_distance() * past * cos / (1.0 + past * sin)
    }

    /// The unit direction up the map in the view, toward its far side, x
    /// right and y up, which the roll and the north orientation turn: a roll
    /// of 90 degrees turns the left edge up, and a negative pitch the bottom
    /// edge.
    pub(crate) fn up_the_map(&self) -> DVec2 {
        let (sin, cos) = self.upright_pitch_and_roll().1.sin_cos();
        DVec2::from_angle(-self.north_orientation_angle()).rotate(DVec2::new(-sin, cos))
    }

    /// The projection matrix with its near plane at `near_z` pixels, aligned
    /// to the pixel grid if `aligned`; zero while the size is empty.
    #[must_use]
    pub(crate) fn projection_matrix_with(&self, near_z: f64, aligned: bool) -> DMat4 {
        let params = self.params();
        if params.size.is_empty() {
            return DMat4::ZERO;
        }

        let offset = self.center_offset();
        let width = f64::from(params.size.width);
        let height = f64::from(params.size.height);

        let camera = self.camera_pose();
        let pixels_per_meter = 1.0 / self.meters_per_pixel();
        let world_to_camera = camera.world_to_camera(self.scale(), pixels_per_meter);
        let mut camera_to_clip = perspective(self.perspective_fov(), width / height, near_z, self.far_z());

        // The vanishing point moves to the focal point, from -1 to 1 across
        // the view.
        camera_to_clip.z_axis.x = -offset.x * 2.0 / width;
        camera_to_clip.z_axis.y = offset.y * 2.0 / height;

        if params.north_orientation != NorthOrientation::Upwards {
            camera_to_clip *= DMat4::from_rotation_z(-self.north_orientation_angle());
        }

        let mut proj_matrix = camera_to_clip * world_to_camera;

        if let CameraProjection::Oblique { height_offset } = params.camera_projection {
            // Without perspective on height, z shifts x and y by `height_offset`
            // screen pixels (x right, y down) per pixel of height at camera
            // center. Apply the shear relative to `center_altitude` so the
            // camera center at its altitude stays centered with w = center_distance.
            let center_distance = self.camera_to_center_distance();
            let old_z = proj_matrix.z_axis;
            let new_z = DVec4::new(
                height_offset.x * pixels_per_meter * center_distance * 2.0 / width,
                -height_offset.y * pixels_per_meter * center_distance * 2.0 / height,
                old_z.z,
                0.0,
            );
            proj_matrix.z_axis = new_z;
            if params.pose.center_altitude != 0.0 {
                proj_matrix.w_axis += (old_z - new_z) * params.pose.center_altitude;
            }
        }

        // The pixel-aligned matrix, for raster tiles: the center moves to a
        // whole pixel, and by half a pixel more along a side of odd length,
        // with the shift turned by the bearing and kept within half a pixel,
        // so that rasters at right angles draw crisp.
        if aligned {
            let world_size = world_size(self.scale());
            let point = params.pose.center_point;
            let dx = -(0.5 + point.x) * world_size;
            let dy = -(0.5 + point.y) * world_size;

            let x_shift = f64::from(params.size.width % 2) / 2.0;
            let y_shift = f64::from(params.size.height % 2) / 2.0;
            let angle_cos = self.bearing_rad().cos();
            let angle_sin = -self.bearing_rad().sin();
            let dxa = -modf_fraction(dx) + angle_cos * x_shift + angle_sin * y_shift;
            let dya = -modf_fraction(dy) + angle_cos * y_shift + angle_sin * x_shift;
            proj_matrix *= DMat4::from_translation(DVec3::new(
                if dxa > 0.5 { dxa - 1.0 } else { dxa },
                if dya > 0.5 { dya - 1.0 } else { dya },
                0.0,
            ));
        }
        proj_matrix
    }

    /// The projection matrix: from world pixels at the scale, z in meters, to
    /// clip space.
    #[cfg(any(test, feature = "bench"))]
    #[must_use]
    pub(crate) fn projection_matrix(&self) -> DMat4 {
        self.matrices().projection
    }

    #[must_use]
    pub(crate) fn inverse_projection_matrix(&self) -> DMat4 {
        self.matrices().inv_projection
    }

    /// The globe's view projection, from unit-sphere space to clip space,
    /// while [`is_globe`](Self::is_globe).
    #[must_use]
    pub(crate) fn globe_view_projection_matrix(&self) -> DMat4 {
        self.matrices().globe_view_projection
    }

    #[must_use]
    pub(crate) fn inverse_globe_view_projection_matrix(&self) -> DMat4 {
        self.matrices().inv_globe_view_projection
    }

    /// The plane, as `ax + by + cz + d`, that separates the globe's visible
    /// hemisphere from its back.
    #[must_use]
    pub(crate) fn globe_clipping_plane(&self) -> DVec4 {
        self.matrices().globe_clipping_plane
    }

    /// The camera in unit-sphere space.
    #[must_use]
    pub fn globe_camera_position(&self) -> DVec3 {
        self.matrices().globe_camera_position
    }

    /// The center of the map in the units that `coord` takes: world pixels
    /// over the tile size, at the scale.
    fn center_coordinate(&self) -> DVec3 {
        let point = self.params().pose.center_point;
        let scale = self.scale();
        DVec3::new((0.5 + point.x) * scale, (0.5 + point.y) * scale, 0.0)
    }

    /// The matrix from world space in tiles to screen pixels, y down.
    fn coordinate_point_matrix(&self, proj_matrix: &DMat4) -> DMat4 {
        let size = self.params().size;
        let pixel_matrix =
            DMat4::from_scale(DVec3::new(f64::from(size.width) / 2.0, -f64::from(size.height) / 2.0, 1.0))
                * DMat4::from_translation(DVec3::new(1.0, -1.0, 0.0));
        pixel_matrix * *proj_matrix * DMat4::from_scale(DVec3::new(TILE_SIZE_D, TILE_SIZE_D, 1.0))
    }

    // MARK: - Conversions

    /// The screen point of a location, measured from the top edge (y down).
    #[must_use]
    pub fn lat_lng_to_screen_coordinate(&self, lat_lng: &LatLng) -> ScreenCoordinate {
        self.lat_lng_to_screen_coordinate_at(lat_lng, 0.0)
    }

    /// The screen point of a location `height` meters above sea level,
    /// measured from the top edge (y down). The globe raises it along its
    /// vertical.
    #[must_use]
    pub(crate) fn lat_lng_to_screen_coordinate_at(&self, lat_lng: &LatLng, height: f64) -> ScreenCoordinate {
        self.clip_point_at(lat_lng, height).0
    }

    /// The screen point of a location and its clip-space position, whose w
    /// is negative behind the camera. Both are zero while the size is empty.
    #[must_use]
    #[cfg(test)]
    pub(crate) fn lat_lng_to_screen_coordinate_with_clip(&self, lat_lng: &LatLng) -> (ScreenCoordinate, DVec4) {
        self.clip_point_at(lat_lng, 0.0)
    }

    /// The screen point of a location `height` meters above sea level, and how
    /// far in front of the camera's eye plane it lies, over the camera's
    /// distance to its center: zero or less behind the camera, where the
    /// point is the location's mirror image through the camera. Both are
    /// zero while the size is empty.
    #[must_use]
    pub(crate) fn lat_lng_to_screen_coordinate_and_depth_at(
        &self,
        lat_lng: &LatLng,
        height: f64,
    ) -> (ScreenCoordinate, f64) {
        if self.params().size.is_empty() {
            return (ScreenCoordinate::new(0.0, 0.0), 0.0);
        }
        let (point, clip) = self.clip_point_at(lat_lng, height);
        (point, clip.w / self.camera_to_center_distance())
    }

    /// Top-left pixel and homogeneous clip position, both zero for an empty view.
    fn clip_point_at(&self, lat_lng: &LatLng, height: f64) -> (ScreenCoordinate, DVec4) {
        if self.params().size.is_empty() {
            return (ScreenCoordinate::new(0.0, 0.0), DVec4::ZERO);
        }

        if self.is_globe() {
            return VerticalPerspectiveProjection::lat_lng_to_screen_coordinate(self, lat_lng, height);
        }

        let pt = self.params().projection.world().project(lat_lng, self.scale());
        let p = self.matrices().coord * DVec4::new(pt.x / TILE_SIZE_D, pt.y / TILE_SIZE_D, height, 1.0);
        (ScreenCoordinate::new(p.x / p.w, p.y / p.w), p)
    }

    /// The pixel, measured from the top left, of a place in
    /// the world square at sea level on the flat map; zero while the size is
    /// empty.
    pub(crate) fn world_to_pixel(&self, world: &Point<f64>) -> ScreenCoordinate {
        if self.params().size.is_empty() {
            return ScreenCoordinate::new(0.0, 0.0);
        }
        let p = self.world_to_homogeneous_pixel(world, 0.0);
        ScreenCoordinate::new(p.x / p.w, p.y / p.w)
    }

    /// The pixel, measured from the top left, of a place in the world square
    /// `height` meters above sea level on the flat map, in homogeneous
    /// coordinates: before the divide by w, which is negative behind the
    /// camera. Zero while the size is empty.
    pub(crate) fn world_to_homogeneous_pixel(&self, world: &Point<f64>, height: f64) -> DVec4 {
        let world_size = world_size(self.scale());
        self.matrices().coord
            * DVec4::new(world.x * world_size / TILE_SIZE_D, world.y * world_size / TILE_SIZE_D, height, 1.0)
    }

    /// Whether a place in the world square, at sea level on the flat map, is
    /// in front of the camera and inside the view: never for a place that is
    /// NaN, or while the size is empty.
    pub(crate) fn world_point_on_screen(&self, world: &Point<f64>) -> bool {
        if self.params().size.is_empty() {
            return false;
        }
        let p = self.world_to_homogeneous_pixel(world, 0.0);
        let (width, height) = (f64::from(self.params().size.width), f64::from(self.params().size.height));
        p.w > 0.0 && (0.0..=width).contains(&(p.x / p.w)) && (0.0..=height).contains(&(p.y / p.w))
    }

    /// Whether the globe hides a location from the camera; a Mercator view
    /// hides nothing.
    #[must_use]
    pub(crate) fn is_location_occluded(&self, lat_lng: &LatLng) -> bool {
        self.is_location_occluded_at(lat_lng, 0.0)
    }

    /// Whether the globe hides a location `height` meters above sea level
    /// from the camera: its horizon hides a location on the surface, and only
    /// the planet itself hides a raised one, which can draw past the horizon.
    /// A Mercator view hides nothing.
    #[must_use]
    pub(crate) fn is_location_occluded_at(&self, lat_lng: &LatLng, height: f64) -> bool {
        if self.params().size.is_empty() || !self.is_globe() {
            return false;
        }
        VerticalPerspectiveProjection::hides(self, lat_lng, height)
    }

    /// The tile coordinate under a screen point (y down) at `at_zoom`.
    #[must_use]
    pub(crate) fn tile_at_pixel(&self, point: &ScreenCoordinate, at_zoom: u8) -> TileCoordinate {
        if self.params().size.is_empty() {
            return TileCoordinate { p: Point::new(0.0, 0.0), z: 0.0 };
        }

        if self.is_globe() {
            return match VerticalPerspectiveProjection::screen_coordinate_to_lat_lng(
                self,
                point,
                0.0,
                WrapMode::Unwrapped,
            ) {
                Some(lat_lng) => TileCoordinate::from_lat_lng(f64::from(at_zoom), &lat_lng, self.world()),
                None => TileCoordinate { p: Point::new(0.0, 0.0), z: 0.0 },
            };
        }

        self.mercator_screen_coordinate_to_tile_coordinate(point, at_zoom, 0.0)
    }

    /// The tile coordinate at `at_zoom` where the line of sight through
    /// `point` (y down) meets the plane `height` meters above sea level; where
    /// the line doesn't descend, the point at clip depth 0.
    fn mercator_screen_coordinate_to_tile_coordinate(
        &self,
        point: &ScreenCoordinate,
        at_zoom: u8,
        height: f64,
    ) -> TileCoordinate {
        // The point's depth isn't known: unproject it at two depths, and take
        // where the line between them meets the plane.
        let inverted = self.matrices().inverted_from_center;
        let offset0 = inverted.project_point3(DVec3::new(point.x, point.y, 0.0));
        let offset1 = inverted.project_point3(DVec3::new(point.x, point.y, 1.0));

        let z0 = offset0.z;
        let z1 = offset1.z;
        // `z0 - 0.0` is `z0`, so sea level is the flat map's plane to the bit.
        let t = if z0 <= z1 { 0.0 } else { -(z0 - height) / (z1 - z0) };

        let offset = offset0 + (offset1 - offset0) * t;
        let center = self.center_coordinate();
        let factor = 2f64.powi(i32::from(at_zoom));
        let scale = self.scale();
        TileCoordinate {
            p: Point::new((center.x + offset.x) / scale * factor, (center.y + offset.y) / scale * factor),
            z: f64::from(at_zoom),
        }
    }

    /// The location under `point`, measured from the top edge (y down).
    /// Fails with [`ErrorKind::InvalidArgument`](mln_style::error::ErrorKind) for a
    /// NaN or infinite point.
    pub fn screen_coordinate_to_lat_lng(&self, point: &ScreenCoordinate, wrap_mode: WrapMode) -> Result<LatLng, Error> {
        self.screen_coordinate_to_lat_lng_at(point, 0.0, wrap_mode)
    }

    /// The location where the line of sight through `point`, measured from
    /// the top edge (y down), meets the plane `height` meters above sea
    /// level; where the line doesn't descend, as at sea level, the point it
    /// passes a little way from the camera. The globe meets the sphere
    /// `height` meters above sea level, and a line that misses it the
    /// nearest point of that sphere's horizon. Fails as
    /// `screen_coordinate_to_lat_lng`.
    pub fn screen_coordinate_to_lat_lng_at(
        &self,
        point: &ScreenCoordinate,
        height: f64,
        wrap_mode: WrapMode,
    ) -> Result<LatLng, Error> {
        // Without a size the point is Mercator's, as the tile coordinate is.
        if self.is_globe() && !self.params().size.is_empty() {
            if point.x.is_nan() || point.y.is_nan() {
                return Err(Error::invalid_argument("screen coordinate must not be NaN"));
            }
            if !point.x.is_finite() || !point.y.is_finite() {
                return Err(Error::invalid_argument("screen coordinate must not be infinite"));
            }
            return VerticalPerspectiveProjection::screen_coordinate_to_lat_lng(self, point, height, wrap_mode)
                .ok_or_else(|| Error::invalid_argument("the camera shows no location"));
        }
        let coord = if self.params().size.is_empty() {
            self.tile_at_pixel(point, 0)
        } else {
            self.mercator_screen_coordinate_to_tile_coordinate(point, 0, height)
        };
        self.params().projection.world().unproject(&coord.p, 1.0 / TILE_SIZE_D, wrap_mode)
    }

    /// Whether the line of sight through `point`, measured from the top
    /// edge (y down), meets the plane `height` meters above sea level at a
    /// place with a location of its own ([`WorldMapping::has_lat_lng`]):
    /// anywhere on the globe, and on the flat map not past where a
    /// registered projection's converter answers, as above or below the
    /// identity's square, which the map shows as it shows the sky.
    pub(crate) fn has_lat_lng_at(&self, point: &ScreenCoordinate, height: f64) -> bool {
        self.is_globe()
            || self.params().projection.world().has_lat_lng(&self.screen_coordinate_to_world_at(point, height))
    }

    /// The place in the world square where the line of sight through
    /// `point`, measured from the top edge (y down), meets the plane
    /// `height` meters above sea level on the flat map, where
    /// [`screen_coordinate_to_lat_lng_at`](Self::screen_coordinate_to_lat_lng_at)
    /// finds its location.
    #[must_use]
    pub fn screen_coordinate_to_world_at(&self, point: &ScreenCoordinate, height: f64) -> Point<f64> {
        self.mercator_screen_coordinate_to_tile_coordinate(point, 0, height).p
    }

    /// The line of sight through `point`, measured from the top edge (y
    /// down), from the near plane to the far plane: each end's Web Mercator
    /// point at zoom 0 (x in the world copy the view shows it in) and its
    /// height in meters. `None` on the globe, while the view shows nothing,
    /// and for a point that isn't finite.
    #[must_use]
    pub fn line_of_sight(&self, point: &ScreenCoordinate) -> Option<(DVec3, DVec3)> {
        if self.is_globe() || self.matrices().projection == DMat4::ZERO {
            return None;
        }
        // The matrices are OpenGL's: clip depth runs from -1 at the near plane
        // to 1 at the far plane.
        let inverted = self.matrices().inverted_from_center;
        let center = self.center_coordinate();
        let scale = self.scale();
        let world = |depth: f64| {
            let offset = inverted.project_point3(DVec3::new(point.x, point.y, depth));
            DVec3::new((center.x + offset.x) / scale, (center.y + offset.y) / scale, offset.z)
        };
        let (near, far) = (world(-1.0), world(1.0));
        (near.is_finite() && far.is_finite()).then_some((near, far))
    }

    /// How much farther the top-left corner of the view is from the
    /// camera than the center, by which queries pad what they look for; 0
    /// while the size is empty.
    #[must_use]
    pub(crate) fn max_pitch_scale_factor(&self) -> f64 {
        if self.params().size.is_empty() {
            return 0.0;
        }
        // The globe pads queries with the Mercator factor, from the corner's
        // unclamped Mercator position.
        let corner = self.mercator_screen_coordinate_to_tile_coordinate(&ScreenCoordinate::new(0.0, 0.0), 0, 0.0);
        // A point on the screen has a LatLng unless the view holds NaN.
        let world = self.params().projection.world();
        let Ok(lat_lng) = world.unproject(&corner.p, 1.0 / TILE_SIZE_D, WrapMode::Unwrapped) else {
            return 0.0;
        };

        let scale = self.scale();
        let pt = if self.is_globe() {
            Point::new(corner.p.x * scale, corner.p.y * scale)
        } else {
            let pt = world.project(&lat_lng, scale);
            Point::new(pt.x / TILE_SIZE_D, pt.y / TILE_SIZE_D)
        };
        let top_point = self.matrices().coord * DVec4::new(pt.x, pt.y, 0.0, 1.0);
        top_point.w / self.camera_to_center_distance()
    }
}
