//! The world square a map draws in, which tile 0/0/0 covers and the quad tree
//! of tiles subdivides, and how geographic coordinates map to and from it:
//! Web Mercator, or the coordinate reference system of a registered projection.

use std::f64::consts::PI;
use std::sync::Arc;

use mln_wire::Wire;
use smallvec::{SmallVec, smallvec};

use super::mapping::{BoxSamples, CrsMapping, WorldBox};
use super::{Crs, CrsLatLng, DistanceMetric, POLE_EPSILON_DEG, Pole, TileMatrixSet, wrap_degrees_signed};
use crate::constants::{DEGREES_MAX, EARTH_RADIUS_M, EXTENT, LATITUDE_MAX, TILE_SIZE_D};
use crate::error::Error;
use crate::geo::{LatLng, LatLngBounds, WrapMode};
use crate::geometry::Point;
use crate::math::{clamp_f64, deg2rad, rad2deg};
use crate::tile_id::CanonicalTileID;

/// A world-square coordinate that has no answer.
const NO_WORLD: [f64; 2] = [f64::NAN, f64::NAN];

/// The step in degrees that [`WorldMapping::ground_frames`] differentiates a
/// registered projection over: about a meter on the ground, short enough for
/// the projection to be linear across it and long enough that the world
/// square's `f64` places keep eight digits of the difference.
const FRAME_STEP_DEGREES: f64 = 1e-5;

/// How lengths on the ground at a place map to the world square, where y
/// grows down: the world units that a meter east and a meter north span there.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GroundFrame {
    /// The world-square vector that a meter east spans.
    pub east: [f64; 2],
    /// The world-square vector that a meter north spans.
    pub north: [f64; 2],
}

impl GroundFrame {
    /// The frame in units `factor` times smaller than the world square's,
    /// such as a tile's.
    #[must_use]
    pub fn scaled(self, factor: f64) -> Self {
        GroundFrame { east: scale(self.east, factor), north: scale(self.north, factor) }
    }

    /// Grid units per ground meter along the grid's x and y axes.
    /// The columns of the inverse frame give the ground displacement of
    /// each grid step, even when the axes are skewed.
    #[must_use]
    pub fn grid_units_per_meter(self) -> Option<[f64; 2]> {
        let Self { east: [ex, ey], north: [nx, ny] } = self;
        let area = (ex * ny - nx * ey).abs();
        let scale = [area / ey.hypot(ny), area / ex.hypot(nx)];
        scale.iter().all(|s| s.is_finite() && *s > 0.0).then_some(scale)
    }

    /// Whether every component of the frame is finite.
    #[must_use]
    pub fn is_finite(self) -> bool {
        self.east[0].is_finite() && self.east[1].is_finite() && self.north[0].is_finite() && self.north[1].is_finite()
    }

    /// Clockwise angle in degrees in `(-180, 180]` from world-up `(0, -1)` to
    /// `self.north`.
    #[must_use]
    pub fn north_azimuth_deg(self) -> f64 {
        wrap_degrees_signed(self.north[0].atan2(-self.north[1]).to_degrees())
    }

    /// Clockwise angle in degrees in `(-180, 180]` from world-up `(0, -1)` to
    /// the pushforward of a geographic heading (`heading_deg` clockwise from
    /// true North).
    ///
    /// On conformal projections this equals `north_azimuth_deg() + heading_deg`;
    /// on non-conformal projections (such as `EPSG:4326` at high latitudes) it
    /// follows the projected tangent of a path along `heading_deg`.
    #[must_use]
    pub fn grid_azimuth_deg(self, heading_deg: f64) -> f64 {
        let (sin_h, cos_h) = heading_deg.to_radians().sin_cos();
        let dx = self.east[0] * sin_h + self.north[0] * cos_h;
        let dy = self.east[1] * sin_h + self.north[1] * cos_h;
        wrap_degrees_signed(dx.atan2(-dy).to_degrees())
    }
}

/// The local ground frame at one point of a [`WorldMapping`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LocalGroundFrame {
    /// A geographic point where East and North are well-defined: the frame
    /// maps one meter east and one meter north to world-square units.
    Geographic(GroundFrame),
    /// A point in a planar CRS ([`DistanceMetric::Planar`]): the frame maps
    /// one CRS meter along the grid axes to world-square units, with no
    /// geographic North.
    Planar(GroundFrame),
    /// A geographic pole, where meridians converge and true North has no
    /// unique direction. `metric` holds a right-handed grid-aligned meter
    /// scale where the projection is smooth at the pole (such as polar
    /// stereographic), or `None` where the pole is singular (such as
    /// cylindrical projections).
    AtPole { pole: Pole, metric: Option<GroundFrame> },
    /// Outside the projection's finite invertible domain, or degenerate.
    Unavailable,
}

impl LocalGroundFrame {
    /// A metric frame suitable for sizing meter-based geometry or slopes,
    /// including a smooth pole's grid-aligned scale where available.
    #[must_use]
    pub const fn metric_frame(self) -> Option<GroundFrame> {
        match self {
            Self::Geographic(frame) | Self::Planar(frame) => Some(frame),
            Self::AtPole { metric, .. } => metric,
            Self::Unavailable => None,
        }
    }

    /// A frame whose `north` axis is oriented (geographic North or a planar
    /// CRS's `+y` axis), returning `None` at a pole or where unavailable.
    #[must_use]
    pub const fn oriented_frame(self) -> Option<GroundFrame> {
        match self {
            Self::Geographic(frame) | Self::Planar(frame) => Some(frame),
            Self::AtPole { .. } | Self::Unavailable => None,
        }
    }
}

fn scale(v: [f64; 2], factor: f64) -> [f64; 2] {
    [v[0] * factor, v[1] * factor]
}

fn finite_world(p: [f64; 2]) -> bool {
    p[0].is_finite() && p[1].is_finite()
}

/// The world-square vector per degree from `center` toward `ahead`, away from
/// `behind`, a step of [`FRAME_STEP_DEGREES`] either side of it: across both
/// where both have places, else across the half that does.
fn world_per_degree(center: [f64; 2], ahead: [f64; 2], behind: [f64; 2]) -> Option<[f64; 2]> {
    let (from, to, steps) = match (finite_world(behind), finite_world(ahead)) {
        (true, true) => (behind, ahead, 2.0),
        (false, true) if finite_world(center) => (center, ahead, 1.0),
        (true, false) if finite_world(center) => (behind, center, 1.0),
        _ => return None,
    };
    let d = scale([to[0] - from[0], to[1] - from[1]], 1.0 / (steps * FRAME_STEP_DEGREES));
    (d[0] != 0.0 || d[1] != 0.0).then_some(d)
}

/// Builds the 5 finite-difference coordinate samples `[center, east, west,
/// north, south]` around `coord`, marking steps past `±90°` as `INVALID`.
fn frame_sample_coords(coord: CrsLatLng) -> [CrsLatLng; 5] {
    let step = |latitude: f64, longitude: f64| {
        let to = CrsLatLng::new(coord.latitude + latitude, coord.longitude + longitude);
        if to.latitude.abs() <= 90.0 { to } else { CrsLatLng::INVALID }
    };
    [
        coord,
        step(0.0, FRAME_STEP_DEGREES),
        step(0.0, -FRAME_STEP_DEGREES),
        step(FRAME_STEP_DEGREES, 0.0),
        step(-FRAME_STEP_DEGREES, 0.0),
    ]
}

/// Converts the 5 projected world-square samples `[center, east, west, north,
/// south]` into a [`LocalGroundFrame`] according to `metric`.
fn frame_from_samples(
    coord: CrsLatLng,
    [center, east, west, north, south]: [[f64; 2]; 5],
    metric: DistanceMetric,
    extent_meters: f64,
) -> LocalGroundFrame {
    let (Some(along_east), Some(along_north)) =
        (world_per_degree(center, east, west), world_per_degree(center, north, south))
    else {
        return LocalGroundFrame::Unavailable;
    };
    let (east, north) = match metric {
        DistanceMetric::Spherical { radius_m } => {
            let cos_lat = deg2rad(coord.latitude).cos();
            let meridian_meters_per_degree = deg2rad(radius_m);
            let parallel_meters_per_degree = meridian_meters_per_degree * cos_lat;
            (scale(along_east, 1.0 / parallel_meters_per_degree), scale(along_north, 1.0 / meridian_meters_per_degree))
        }
        DistanceMetric::Planar => {
            let unit = |v: [f64; 2]| scale(v, 1.0 / (v[0].hypot(v[1]) * extent_meters));
            (unit(along_east), unit(along_north))
        }
    };
    let candidate = GroundFrame { east, north };
    if !candidate.is_finite() {
        return LocalGroundFrame::Unavailable;
    }
    match metric {
        DistanceMetric::Spherical { .. } => LocalGroundFrame::Geographic(candidate),
        DistanceMetric::Planar => LocalGroundFrame::Planar(candidate),
    }
}

/// Metric frame at a spherical pole, using grid `+x` and `-y` when the
/// projection is smooth there (such as polar stereographic) and returning
/// `None` where the pole is singular (such as cylindrical projections).
fn pole_ground_frame(mapping: &CrsMapping, place: [f64; 2], coord: CrsLatLng, radius_m: f64) -> Option<GroundFrame> {
    let exact_pole = coord.latitude.abs() >= 90.0;
    let probe = |axis: [f64; 2]| -> Option<(f64, f64)> {
        let mut step = 1e-6;
        for _ in 0..8 {
            for dir in [1.0, -1.0] {
                let candidate = [place[0] + dir * step * axis[0], place[1] + dir * step * axis[1]];
                let mut end = [CrsLatLng::INVALID];
                mapping.own_answers(&[candidate], &mut end);
                let end = end[0];
                if end.is_finite() && end.latitude.abs() <= 90.0 {
                    // Great-circle distance from an exact pole depends only on
                    // latitude, avoiding `cos(90°)` rounding noise along a
                    // cylindrical pole line.
                    let dist_m = if exact_pole {
                        deg2rad((end.latitude - coord.latitude).abs()) * radius_m
                    } else {
                        ground_distance(coord, end, radius_m)
                    };
                    return (dist_m > 0.0 && dist_m.is_finite()).then_some((step / dist_m, end.longitude));
                }
            }
            step *= 0.5;
        }
        None
    };
    let (per_meter_x, lng_x) = probe([1.0, 0.0])?;
    let (per_meter_y, lng_y) = probe([0.0, -1.0])?;
    if deg2rad(lng_y - lng_x).sin().abs() <= 1e-6 {
        return None;
    }
    let candidate = GroundFrame { east: [per_meter_x, 0.0], north: [0.0, -per_meter_y] };
    candidate.is_finite().then_some(candidate)
}

/// How a map's geographic coordinates map to and from its world square, where
/// tile 0/0/0 spans 0 to 1 on both axes and y grows down: Web Mercator's, the
/// default, or a registered projection's.
///
/// Each mapping converts positions in batches its own way, and has its own
/// properties: whether it is Web Mercator, whether its world wraps, its valid
/// world rectangle, its latitude range, its tile matrix set, its CRS unit
/// scale, and its distance metric. Two mappings are equal when they are the
/// same one: Mercator, or the same registered projection's.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WorldMapping(Plane);

/// The plane that a [`WorldMapping`] maps geographic coordinates to.
#[derive(Clone, Debug, Default)]
enum Plane {
    /// Web Mercator, whose world repeats east and west.
    #[default]
    Mercator,
    /// A registered projection's coordinate reference system.
    Crs(Arc<CrsMapping>),
}

impl PartialEq for Plane {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Plane::Mercator, Plane::Mercator) => true,
            (Plane::Crs(a), Plane::Crs(b)) => Arc::ptr_eq(a, b),
            _ => false,
        }
    }
}

impl Eq for Plane {}

/// Web Mercator's mapping, the default, for code that needs a reference to it.
pub static MERCATOR: WorldMapping = WorldMapping(Plane::Mercator);

impl WorldMapping {
    /// A mapping of the registered projection `crs`, equal only to its
    /// clones. A registry makes one for each of its projections, which every
    /// map drawn in it shares.
    #[must_use]
    pub fn new(crs: Arc<Crs>) -> WorldMapping {
        WorldMapping(Plane::Crs(Arc::new(CrsMapping::new(crs))))
    }

    /// `mercator`, or the registered projection's name.
    #[must_use]
    pub fn name(&self) -> &str {
        match &self.0 {
            Plane::Mercator => "mercator",
            Plane::Crs(mapping) => &mapping.crs().name,
        }
    }

    /// Whether the world repeats east and west, with world copies and
    /// longitude wrapping.
    #[must_use]
    pub fn wraps(&self) -> bool {
        match &self.0 {
            Plane::Mercator => true,
            Plane::Crs(mapping) => mapping.crs().wraps,
        }
    }

    /// The valid rectangle inside the `[0, 1] × [0, 1]` world square: the full
    /// square on Mercator, or the normalized `valid_bounds` of a registered
    /// projection.
    #[must_use]
    pub fn valid_world_box(&self) -> WorldBox {
        match &self.0 {
            Plane::Mercator => WorldBox::FULL,
            Plane::Crs(mapping) => mapping.valid_world_box(),
        }
    }

    /// The world-square rectangle that remains smooth for elastic camera
    /// overscroll: extends vertically past `[0, 1]` up to ±89.5° on Mercator,
    /// and equals [`valid_world_box`](Self::valid_world_box) on registered
    /// projections.
    #[must_use]
    pub fn elastic_world_box(&self) -> WorldBox {
        match &self.0 {
            Plane::Mercator => {
                let half_span = mercator_north(89.5) / (PI * 2.0);
                WorldBox { min: Point::new(0.0, 0.5 - half_span), max: Point::new(1.0, 0.5 + half_span) }
            }
            Plane::Crs(mapping) => mapping.valid_world_box(),
        }
    }

    /// The latitudes `[south, north]` in degrees that the world keeps for
    /// GeoJSON line/polygon clipping: Mercator's limit, or the registered
    /// projection's declared `latitude_range`.
    #[must_use]
    pub fn latitude_range(&self) -> [f64; 2] {
        match &self.0 {
            Plane::Mercator => [-LATITUDE_MAX, LATITUDE_MAX],
            Plane::Crs(mapping) => mapping.latitude_range(),
        }
    }

    /// `lat_lng` in the world copy that longitudes from -180 to 180 cover,
    /// where the world wraps; unchanged where it doesn't.
    #[must_use]
    pub fn wrap(&self, lat_lng: LatLng) -> LatLng {
        if self.wraps() { lat_lng.wrapped() } else { lat_lng }
    }

    /// The tile grid whose tile 0/0/0 is the world square:
    /// [`TileMatrixSet::WEB_MERCATOR`] on Mercator.
    #[must_use]
    pub fn tile_matrix_set(&self) -> TileMatrixSet {
        match &self.0 {
            Plane::Mercator => TileMatrixSet::WEB_MERCATOR,
            Plane::Crs(mapping) => mapping.crs().tile_matrix_set,
        }
    }

    /// Meters per CRS unit: `1.0` on Mercator, or the registered projection's
    /// declared `meters_per_unit`.
    #[must_use]
    pub fn meters_per_unit(&self) -> f64 {
        match &self.0 {
            Plane::Mercator => 1.0,
            Plane::Crs(mapping) => mapping.crs().meters_per_unit,
        }
    }

    /// The zoom-0 world width in meters: `2π * EARTH_RADIUS_M` on Mercator,
    /// or `extent_at_zoom0 * meters_per_unit` for a registered projection.
    #[must_use]
    pub fn world_extent_meters(&self) -> f64 {
        match &self.0 {
            Plane::Mercator => 2.0 * PI * EARTH_RADIUS_M,
            Plane::Crs(mapping) => mapping.crs().tile_matrix_set.extent_at_zoom0 * mapping.crs().meters_per_unit,
        }
    }

    /// How ground distances are measured in this projection.
    #[must_use]
    pub fn distance_metric(&self) -> DistanceMetric {
        match &self.0 {
            Plane::Mercator => DistanceMetric::EARTH,
            Plane::Crs(mapping) => mapping.crs().distance_metric,
        }
    }

    /// Whether this projection represents geographic coordinates on a sphere
    /// with a meaningful North direction (`true` for Mercator and spherical
    /// CRSs, `false` for [`DistanceMetric::Planar`] planes such as `identity`
    /// or `org.maplibre.mlnrs.plugin.planar`).
    #[must_use]
    pub fn is_geographic(&self) -> bool {
        !matches!(self.distance_metric(), DistanceMetric::Planar)
    }

    /// Each geographic coordinate in `coords` to its place in the world
    /// square, into `world`, which is as long: NaN where the projection has
    /// none. Mercator puts a latitude past its limit on the square's edge, as
    /// [`project`](Self::project) does and
    /// [`project_from_center`](Self::project_from_center) and
    /// [`places_from_lat_lngs`](Self::places_from_lat_lngs) don't.
    pub fn world_from_lat_lngs(&self, coords: &[CrsLatLng], world: &mut [[f64; 2]]) {
        match &self.0 {
            Plane::Mercator => {
                mercator_places(coords, world, mercator_latitude);
                // `LATITUDE_MAX` is rounded to `f64`, so the forward formula
                // lands ~5e-16 outside `[0, 1]` at the clamped latitude edges.
                for point in world.iter_mut() {
                    if point[1].is_finite() {
                        point[1] = clamp_f64(point[1], 0.0, 1.0);
                    }
                }
            }
            Plane::Crs(mapping) => mapping.world_from_lat_lngs(coords, world),
        }
    }

    /// Each geographic coordinate in `coords` to its place on the plane of the
    /// world square, into `places`, which is as long, as
    /// [`world_from_lat_lngs`](Self::world_from_lat_lngs) does, but on
    /// Mercator past its latitude limit too, outside the square, where the
    /// buffers of its edge tiles reach.
    pub fn places_from_lat_lngs(&self, coords: &[CrsLatLng], places: &mut [[f64; 2]]) {
        match &self.0 {
            Plane::Mercator => mercator_places(coords, places, |latitude| latitude),
            Plane::Crs(mapping) => mapping.world_from_lat_lngs(coords, places),
        }
    }

    /// Each place in the world square of `world` to geographic coordinates in
    /// `coords`, which is as long, with latitude clamped to `[-90, 90]`. A
    /// registered projection's place that has no answer of its own takes the
    /// nearest one inside `valid_world_box`, or else the last one with an
    /// answer on the line to its center, or else the converter's own finite
    /// answer there; `CrsLatLng::INVALID` where there is none of these.
    pub fn lat_lngs_from_world(&self, world: &[[f64; 2]], coords: &mut [CrsLatLng]) {
        match &self.0 {
            Plane::Mercator => {
                for (coord, point) in coords.iter_mut().zip(world) {
                    let answer = mercator_lat_lng(*point);
                    *coord = if answer.is_finite() { answer } else { CrsLatLng::INVALID };
                }
            }
            Plane::Crs(mapping) => mapping.lat_lngs_from_world(world, coords),
        }
    }

    /// Each place in the world square of `world` to its own geographic
    /// coordinates in `coords`, which is as long, without substituting a
    /// nearby fallback location where the projection has no inverse. Places
    /// outside the projection's invertible domain or `[-90, 90]` latitude
    /// receive `CrsLatLng::INVALID`.
    pub fn own_lat_lngs_from_world(&self, world: &[[f64; 2]], coords: &mut [CrsLatLng]) {
        match &self.0 {
            Plane::Mercator => {
                for (coord, point) in coords.iter_mut().zip(world) {
                    let answer = mercator_lat_lng(*point);
                    *coord =
                        if answer.is_finite() && answer.latitude.abs() <= 90.0 { answer } else { CrsLatLng::INVALID };
                }
            }
            Plane::Crs(mapping) => {
                mapping.own_answers(world, coords);
                for coord in coords {
                    if !coord.is_finite() || coord.latitude.abs() > 90.0 {
                        *coord = CrsLatLng::INVALID;
                    }
                }
            }
        }
    }

    /// The place of `lat_lng` in the world square, NaN where the projection
    /// has none.
    #[must_use]
    pub fn world_from_lat_lng(&self, lat_lng: &LatLng) -> Point<f64> {
        let mut world = [[0.0; 2]];
        self.world_from_lat_lngs(&[CrsLatLng::from(*lat_lng)], &mut world);
        Point::new(world[0][0], world[0][1])
    }

    /// The location of a place in the world square, as
    /// [`lat_lngs_from_world`](Self::lat_lngs_from_world) finds it. Fails
    /// with [`ErrorKind::InvalidArgument`](crate::error::ErrorKind) where it
    /// finds none.
    pub fn lat_lng_from_world(&self, world: &Point<f64>) -> Result<LatLng, Error> {
        let mut coords = [CrsLatLng::INVALID];
        self.lat_lngs_from_world(&[[world.x, world.y]], &mut coords);
        if !coords[0].is_finite() {
            return Err(Error::invalid_argument(format!(
                "the projection \"{}\" has no location at the world position {}, {}",
                self.name(),
                mln_wire::json::DisplayF64(world.x),
                mln_wire::json::DisplayF64(world.y)
            )));
        }
        LatLng::with_mode(coords[0].latitude, coords[0].longitude, WrapMode::Unwrapped)
    }

    /// The point of `lat_lng` in a world `scale` times the tile size wide, a
    /// latitude past Mercator's limit on the square's edge.
    #[must_use]
    pub fn project(&self, lat_lng: &LatLng, scale: f64) -> Point<f64> {
        let world_size = scale * TILE_SIZE_D;
        let world = self.world_from_lat_lng(lat_lng);
        Point::new(world.x * world_size, world.y * world_size)
    }

    /// The location of a point in a world `scale` times the tile size wide,
    /// in the world copy that `wrap_mode` asks for where the world wraps.
    /// Fails as [`lat_lng_from_world`](Self::lat_lng_from_world) does.
    pub fn unproject(&self, point: &Point<f64>, scale: f64, wrap_mode: WrapMode) -> Result<LatLng, Error> {
        let world_size = scale * TILE_SIZE_D;
        let lat_lng = self.lat_lng_from_world(&Point::new(point.x / world_size, point.y / world_size))?;
        Ok(if wrap_mode == WrapMode::Wrapped { self.wrap(lat_lng) } else { lat_lng })
    }

    /// The place of `lat_lng` in a world `scale` times the tile size wide,
    /// measured from the world square's center, with y down, where a
    /// camera keeps its center: measured from the center, a location near it
    /// keeps the precision that the offset of the square's corner would
    /// round away. On Mercator it goes past the latitude limit too, as the
    /// globe's center and an unconstrained one do, up to a finite distance
    /// past the square's edge at the poles. NaN where the projection has no
    /// place for it.
    #[must_use]
    pub fn project_from_center(&self, lat_lng: &LatLng, scale: f64) -> Point<f64> {
        let world_size = scale * TILE_SIZE_D;
        if self.0 == Plane::Mercator {
            return Point::new(
                lat_lng.longitude() / DEGREES_MAX * world_size,
                -mercator_north(lat_lng.latitude()) / (PI * 2.0) * world_size,
            );
        }
        let place = self.world_from_lat_lng(lat_lng);
        Point::new((place.x - 0.5) * world_size, (place.y - 0.5) * world_size)
    }

    /// The location of a place in a world `scale` times the tile size wide,
    /// measured from the world square's center, as
    /// [`project_from_center`](Self::project_from_center) measures it, in the
    /// world copy that `wrap_mode` asks for where the world wraps. A place of
    /// a registered projection without a location of its own takes the one
    /// that [`lat_lngs_from_world`](Self::lat_lngs_from_world) falls back on,
    /// and a coordinate that is NaN where there is none is
    /// [`LatLng::saturating`]'s.
    #[must_use]
    pub fn unproject_from_center(&self, point: &Point<f64>, scale: f64, wrap_mode: WrapMode) -> LatLng {
        let world_size = scale * TILE_SIZE_D;
        if self.0 == Plane::Mercator {
            let longitude = point.x / world_size * DEGREES_MAX;
            let latitude = mercator_latitude_at(-point.y / world_size * (PI * 2.0));
            return LatLng::saturating(latitude, longitude, wrap_mode);
        }
        let mut coords = [CrsLatLng::INVALID];
        self.lat_lngs_from_world(&[[0.5 + point.x / world_size, 0.5 + point.y / world_size]], &mut coords);
        let lat_lng = LatLng::saturating(coords[0].latitude, coords[0].longitude, WrapMode::Unwrapped);
        if wrap_mode == WrapMode::Wrapped { self.wrap(lat_lng) } else { lat_lng }
    }

    /// Whether a place in the world square has a location of its own,
    /// rather than the nearest one that
    /// [`lat_lngs_from_world`](Self::lat_lngs_from_world) falls back on:
    /// always on Mercator.
    #[must_use]
    pub fn has_lat_lng(&self, world: &Point<f64>) -> bool {
        match &self.0 {
            Plane::Mercator => true,
            Plane::Crs(mapping) => mapping.has_lat_lng([world.x, world.y]),
        }
    }

    /// How many meters of height a world unit stands for at `lat_lng`, the
    /// scale that the map draws heights at there, such as terrain,
    /// extrusions and the camera's altitude: on Mercator, the ground meters
    /// a world unit spans at its latitude, so that heights match the ground;
    /// in a registered projection, `extent_at_zoom0 * meters_per_unit`.
    #[must_use]
    pub fn height_meters_per_world_unit(&self, lat_lng: &LatLng) -> f64 {
        match &self.0 {
            Plane::Mercator => mercator_meters_per_world_unit(lat_lng.latitude()),
            Plane::Crs(_) => self.world_extent_meters(),
        }
    }

    /// How many meters on the ground a world unit spans at `coord`, along
    /// `step`, a short step in the world square from its place:
    /// - On Mercator, the scale at its latitude, the same in every direction.
    /// - In a registered projection with [`DistanceMetric::Planar`],
    ///   [`world_extent_meters`](Self::world_extent_meters) (Euclidean CRS
    ///   meters), or `NaN` where `coord` has no finite place.
    /// - In a registered projection with [`DistanceMetric::Spherical`], the
    ///   great-circle distance on a sphere of `radius_m` from `coord` to the
    ///   location at the step's end, over the step's length.
    #[must_use]
    pub fn ground_meters_per_world_unit(&self, coord: CrsLatLng, step: [f64; 2]) -> f64 {
        let Plane::Crs(mapping) = &self.0 else {
            return mercator_meters_per_world_unit(coord.latitude);
        };
        let mut place = [NO_WORLD];
        mapping.world_from_lat_lngs(&[coord], &mut place);
        if !place[0][0].is_finite() || !place[0][1].is_finite() {
            return f64::NAN;
        }
        match mapping.crs().distance_metric {
            DistanceMetric::Planar => self.world_extent_meters(),
            DistanceMetric::Spherical { radius_m } => {
                let len = step[0].hypot(step[1]);
                if !len.is_finite() || len == 0.0 {
                    return f64::NAN;
                }
                let start = place[0];
                // Probe along the step axis inside the projection's own
                // invertible domain (no boundary clamping), shrinking the step
                // if needed at domain edges.
                let mut scale = 1.0;
                for _ in 0..16 {
                    let dx = scale * step[0];
                    let dy = scale * step[1];
                    for dir in [1.0, -1.0] {
                        let candidate = [start[0] + dir * dx, start[1] + dir * dy];
                        if candidate == start {
                            continue;
                        }
                        let mut end = [CrsLatLng::INVALID];
                        mapping.own_answers(&[candidate], &mut end);
                        if end[0].is_finite() && end[0].latitude.abs() <= 90.0 {
                            return ground_distance(coord, end[0], radius_m) / (scale * len);
                        }
                    }
                    scale *= 0.5;
                }
                f64::NAN
            }
        }
    }

    /// The classified [`LocalGroundFrame`] at each place in the world square
    /// of `places`, into `frames`, which is as long.
    ///
    /// Distinguishes genuinely oriented geographic frames
    /// ([`LocalGroundFrame::Geographic`]), planar CRS frames
    /// ([`LocalGroundFrame::Planar`]), geographic poles
    /// ([`LocalGroundFrame::AtPole`], carrying a smooth pole's grid-aligned
    /// metric scale when available), and out-of-domain or degenerate points
    /// ([`LocalGroundFrame::Unavailable`]).
    pub fn local_ground_frames(&self, places: &[[f64; 2]], frames: &mut [LocalGroundFrame]) {
        let Plane::Crs(mapping) = &self.0 else {
            for (frame, place) in frames.iter_mut().zip(places) {
                if !finite_world(*place) {
                    *frame = LocalGroundFrame::Unavailable;
                    continue;
                }
                let lat = mercator_lat_lng(*place).latitude;
                if lat.abs() >= 90.0 - POLE_EPSILON_DEG {
                    let pole = if lat >= 0.0 { Pole::North } else { Pole::South };
                    *frame = LocalGroundFrame::AtPole { pole, metric: None };
                    continue;
                }
                let per_meter = 1.0 / mercator_meters_per_world_unit(lat);
                *frame = if per_meter.is_finite() {
                    LocalGroundFrame::Geographic(GroundFrame { east: [per_meter, 0.0], north: [0.0, -per_meter] })
                } else {
                    LocalGroundFrame::Unavailable
                };
            }
            return;
        };

        let mut coords: SmallVec<[CrsLatLng; 8]> = smallvec![CrsLatLng::INVALID; places.len()];
        mapping.own_answers(places, &mut coords);

        // Each location and the four a step east, west, north and south of
        // it, so that a projection converts all of them in one batch.
        let mut samples: SmallVec<[CrsLatLng; 25]> = SmallVec::with_capacity(places.len() * 5);
        for &coord in &coords {
            if coord.is_finite() && coord.latitude.abs() <= 90.0 {
                samples.extend(frame_sample_coords(coord));
            } else {
                samples.extend([CrsLatLng::INVALID; 5]);
            }
        }
        let mut sampled: SmallVec<[[f64; 2]; 25]> = smallvec![NO_WORLD; samples.len()];
        mapping.world_from_lat_lngs(&samples, &mut sampled);

        let extent_meters = self.world_extent_meters();
        let metric = mapping.crs().distance_metric;
        for ((frame, (&place, &coord)), &window) in
            frames.iter_mut().zip(places.iter().zip(&coords)).zip(sampled.as_chunks::<5>().0)
        {
            if !coord.is_finite() || coord.latitude.abs() > 90.0 {
                *frame = LocalGroundFrame::Unavailable;
                continue;
            }
            if let DistanceMetric::Spherical { radius_m } = metric
                && coord.latitude.abs() >= 90.0 - POLE_EPSILON_DEG
            {
                let pole = if coord.latitude >= 0.0 { Pole::North } else { Pole::South };
                *frame = LocalGroundFrame::AtPole { pole, metric: pole_ground_frame(mapping, place, coord, radius_m) };
                continue;
            }
            *frame = frame_from_samples(coord, window, metric, extent_meters);
        }
    }

    /// The classified [`LocalGroundFrame`] at a geographic coordinate `lat_lng`,
    /// without heap allocations.
    #[must_use]
    pub fn local_ground_frame_at(&self, lat_lng: &LatLng) -> LocalGroundFrame {
        let lat = lat_lng.latitude();
        let lon = lat_lng.longitude();
        if !lat.is_finite() || !lon.is_finite() || lat.abs() > 90.0 {
            return LocalGroundFrame::Unavailable;
        }
        let Plane::Crs(mapping) = &self.0 else {
            if lat.abs() >= 90.0 - POLE_EPSILON_DEG {
                let pole = if lat >= 0.0 { Pole::North } else { Pole::South };
                return LocalGroundFrame::AtPole { pole, metric: None };
            }
            let per_meter = 1.0 / mercator_meters_per_world_unit(lat);
            return if per_meter.is_finite() && per_meter > 0.0 {
                LocalGroundFrame::Geographic(GroundFrame { east: [per_meter, 0.0], north: [0.0, -per_meter] })
            } else {
                LocalGroundFrame::Unavailable
            };
        };

        let coord = CrsLatLng::new(lat, lon);
        let metric = mapping.crs().distance_metric;
        let wraps = mapping.crs().wraps;
        let valid = mapping.valid_world_box();

        let in_valid = |place: [f64; 2]| {
            finite_world(place)
                && place[1] >= valid.min.y
                && place[1] <= valid.max.y
                && (wraps || (place[0] >= valid.min.x && place[0] <= valid.max.x))
        };

        if let DistanceMetric::Spherical { radius_m } = metric
            && lat.abs() >= 90.0 - POLE_EPSILON_DEG
        {
            let mut place = [NO_WORLD];
            mapping.world_from_lat_lngs(&[coord], &mut place);
            if !in_valid(place[0]) || !mapping.has_lat_lng(place[0]) {
                return LocalGroundFrame::Unavailable;
            }
            let pole = if lat >= 0.0 { Pole::North } else { Pole::South };
            return LocalGroundFrame::AtPole { pole, metric: pole_ground_frame(mapping, place[0], coord, radius_m) };
        }

        let samples = frame_sample_coords(coord);
        let mut sampled = [NO_WORLD; 5];
        mapping.world_from_lat_lngs(&samples, &mut sampled);
        if !in_valid(sampled[0]) || !mapping.has_lat_lng(sampled[0]) {
            return LocalGroundFrame::Unavailable;
        }
        frame_from_samples(coord, sampled, metric, self.world_extent_meters())
    }

    /// The metric [`GroundFrame`] at each place in the world square of
    /// `places`, into `frames`, which is as long: `None` where the projection
    /// has no location of its own, the metric is singular (as at a cylindrical
    /// projection's poles), or the projection has no place a step east or
    /// north of it.
    ///
    /// Equivalent to [`local_ground_frames`](Self::local_ground_frames) mapped
    /// through [`LocalGroundFrame::metric_frame`].
    pub fn ground_frames(&self, places: &[[f64; 2]], frames: &mut [Option<GroundFrame>]) {
        let mut classified: SmallVec<[LocalGroundFrame; 8]> = smallvec![LocalGroundFrame::Unavailable; places.len()];
        self.local_ground_frames(places, &mut classified);
        for (out, item) in frames.iter_mut().zip(classified) {
            *out = item.metric_frame();
        }
    }

    /// [`ground_frames`](Self::ground_frames) at each point of `tile`, in the
    /// tile's units ([`EXTENT`] across it), with the frames in the same units.
    #[must_use]
    pub fn tile_ground_frames(&self, tile: &CanonicalTileID, points: &[[i16; 2]]) -> Vec<Option<GroundFrame>> {
        let tiles = 2.0f64.powi(i32::from(tile.z));
        let tile_units = f64::from(EXTENT) * tiles;
        let places: Vec<[f64; 2]> = points
            .iter()
            .map(|&[x, y]| {
                [
                    (f64::from(tile.x) + f64::from(x) / f64::from(EXTENT)) / tiles,
                    (f64::from(tile.y) + f64::from(y) / f64::from(EXTENT)) / tiles,
                ]
            })
            .collect();
        let mut frames = vec![None; places.len()];
        self.ground_frames(&places, &mut frames);
        frames
            .into_iter()
            .map(|frame| frame.map(|frame| frame.scaled(tile_units)).filter(|frame| frame.is_finite()))
            .collect()
    }

    /// [`ground_frames`](Self::ground_frames) at one point of `tile`, in the
    /// tile's units ([`EXTENT`] across it), with the frame in the same units.
    #[must_use]
    pub fn tile_ground_frame(&self, tile: &CanonicalTileID, [x, y]: [f64; 2]) -> Option<GroundFrame> {
        let tiles = 2.0f64.powi(i32::from(tile.z));
        let tile_units = f64::from(EXTENT) * tiles;
        let place =
            [(f64::from(tile.x) + x / f64::from(EXTENT)) / tiles, (f64::from(tile.y) + y / f64::from(EXTENT)) / tiles];
        let mut frames = [None];
        self.ground_frames(&[place], &mut frames);
        frames[0].map(|frame| frame.scaled(tile_units)).filter(|frame| frame.is_finite())
    }

    /// The places in the world square of a lng/lat box sampled on a grid,
    /// 17 points on a side with its edges and corners, and how far its edges
    /// stray from the lines between neighboring samples, which a shape that
    /// holds the samples grows by to hold the box. Corners alone miss most of
    /// a box whose edges curve, as a parallel does around a pole, and the
    /// inside of the box matters where a projection runs off to infinity.
    #[must_use]
    pub fn lng_lat_box_samples(&self, bounds: &LatLngBounds) -> BoxSamples {
        BoxSamples::new(bounds, |coords, world| self.world_from_lat_lngs(coords, world))
    }

    /// The rectangle in the world square around a lng/lat box, as
    /// [`BoxSamples::world_box`] finds it from the box's samples (or directly
    /// from its corners on rectilinear Web Mercator).
    #[must_use]
    pub fn lng_lat_box_to_world_box(&self, bounds: &LatLngBounds) -> WorldBox {
        if self.0 == Plane::Mercator {
            if bounds.is_empty() {
                return WorldBox { min: Point::new(f64::NAN, f64::NAN), max: Point::new(f64::NAN, f64::NAN) };
            }
            let sw = mercator_point(CrsLatLng::new(mercator_latitude(bounds.south()), bounds.west()));
            let ne = mercator_point(CrsLatLng::new(mercator_latitude(bounds.north()), bounds.east()));
            return WorldBox {
                min: Point::new(sw[0].min(ne[0]), sw[1].min(ne[1])),
                max: Point::new(sw[0].max(ne[0]), sw[1].max(ne[1])),
            };
        }
        self.lng_lat_box_samples(bounds).world_box()
    }
}

/// A mapping crosses as the name of its registered projection, or none for
/// Mercator's, and the reading side takes the mapping that the
/// [`StyleRegistry`](crate::StyleRegistry) in its context has by that name.
impl Wire for WorldMapping {
    fn write(&self, w: &mut mln_wire::Writer<'_>) {
        match &self.0 {
            Plane::Mercator => false.write(w),
            Plane::Crs(mapping) => {
                true.write(w);
                mln_wire::write_str(w, &mapping.crs().name);
            }
        }
    }

    fn read(r: &mut mln_wire::Reader<'_>) -> Option<Self> {
        if !bool::read(r)? {
            return Some(WorldMapping::default());
        }
        let name = mln_wire::read_str(r)?;
        let world = match r.context::<crate::StyleRegistry>() {
            None => Err("a projection without a registry to resolve it against"),
            Some(registry) => registry
                .projection(name)
                .filter(|projection| !projection.is_spherical())
                .map(|projection| projection.world().clone())
                .ok_or("unknown projection"),
        };
        match world {
            Ok(world) => Some(world),
            Err(message) => r.fail(message),
        }
    }
}

/// The ground distance in meters between two geographic coordinates on a
/// sphere of radius `radius_m` (meters): by the haversine formula, which keeps
/// centimeter accuracy across a few pixels at the highest zooms, where the
/// spherical law of cosines rounds them to nothing.
fn ground_distance(a: CrsLatLng, b: CrsLatLng, radius_m: f64) -> f64 {
    let (lat_a, lat_b) = (a.latitude.to_radians(), b.latitude.to_radians());
    let (half_latitude, half_longitude) = ((lat_b - lat_a) / 2.0, (b.longitude - a.longitude).to_radians() / 2.0);
    let haversine = half_latitude.sin().powi(2) + lat_a.cos() * lat_b.cos() * half_longitude.sin().powi(2);
    let chord = haversine.sqrt();
    // Rounding can take it past 1; a NaN stays NaN.
    2.0 * radius_m * (if chord > 1.0 { 1.0 } else { chord }).asin()
}

/// `latitude` within Web Mercator's limit, past which Mercator puts every
/// location on the world square's edge.
fn mercator_latitude(latitude: f64) -> f64 {
    clamp_f64(latitude, -LATITUDE_MAX, LATITUDE_MAX)
}

/// How many meters on the ground a world unit of Web Mercator spans at
/// `latitude`, kept within Mercator's limit: the length of the parallel.
fn mercator_meters_per_world_unit(latitude: f64) -> f64 {
    deg2rad(mercator_latitude(latitude)).cos() * (PI * 2.0) * EARTH_RADIUS_M
}

/// How far north of the equator Web Mercator puts `latitude`, in radians,
/// in a world 2π wide: asinh(tan φ), which is ln(tan(π/4 + φ/2)) and stays
/// finite at the poles.
fn mercator_north(latitude: f64) -> f64 {
    deg2rad(latitude).tan().asinh()
}

/// The latitude in degrees that Web Mercator puts `north` of the equator, in
/// a world 2π wide: the inverse of [`mercator_north`].
fn mercator_latitude_at(north: f64) -> f64 {
    rad2deg(north.sinh().atan())
}

/// Web Mercator's places of `coords` into `places`, each latitude through
/// `latitude` first: NaN where a coordinate isn't finite.
fn mercator_places(coords: &[CrsLatLng], places: &mut [[f64; 2]], latitude: impl Fn(f64) -> f64) {
    for (place, &coord) in places.iter_mut().zip(coords) {
        *place = if coord.is_finite() {
            mercator_point(CrsLatLng::new(latitude(coord.latitude), coord.longitude))
        } else {
            NO_WORLD
        };
    }
}

/// Web Mercator's place in the world square of a geographic coordinate.
fn mercator_point(coord: CrsLatLng) -> [f64; 2] {
    [0.5 + coord.longitude / DEGREES_MAX, 0.5 - mercator_north(coord.latitude) / (PI * 2.0)]
}

/// The geographic coordinate of a place in Web Mercator's world square, the
/// inverse of [`mercator_point`], `INVALID` where the place isn't finite.
fn mercator_lat_lng([x, y]: [f64; 2]) -> CrsLatLng {
    CrsLatLng::new(mercator_latitude_at((0.5 - y) * (PI * 2.0)), (x - 0.5) * DEGREES_MAX)
}
