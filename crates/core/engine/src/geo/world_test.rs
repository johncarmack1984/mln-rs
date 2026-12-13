//! The world square's mappings: Mercator's, and a registered projection's
//! through its converter, where the converter has no answer too.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use approx::{assert_abs_diff_eq, assert_relative_eq};
use mln_style::constants::{LATITUDE_MAX, TILE_SIZE_D};
use mln_style::crs::{
    CrsBounds, CrsConverter, CrsLatLng, CrsPoint, DistanceMetric, GroundFrame, MERCATOR, WorldMapping,
};
use mln_style::geo::{LatLng, LatLngBounds};
use mln_style::geometry::Point;
use mln_style::tile_id::CanonicalTileID;

use crate::geo::constants::EARTH_RADIUS_M;
use crate::geo::{HILLSHADE_SQUARE_AXES, hillshade_ground_frames, world_size};
use crate::tests::crs::{self, crs, identity, mapping};

fn ll(lat: f64, lng: f64) -> LatLng {
    LatLng::new(lat, lng).unwrap()
}

fn lat_lng(world: &WorldMapping, x: f64, y: f64) -> LatLng {
    world.lat_lng_from_world(&Point::new(x, y)).unwrap()
}

fn equirectangular() -> WorldMapping {
    mapping(crs::equirectangular("test:equirectangular"))
}

/// Locations near the poles, at the origin and in cities on several
/// continents, `[lng, lat]`.
const SAMPLES: [[f64; 2]; 6] =
    [[0.0, 0.0], [-89.0, -89.0], [89.0, 89.0], [12.5, 41.9], [-73.98, 40.75], [174.77, -41.29]];

/// The identity, with an inverse that answers only inside its tile matrix
/// set, -90 to 90 on both axes.
fn identity_answering_inside() -> WorldMapping {
    mapping(crs(
        "test:identity-answering-inside",
        |position| position,
        |[x, y]| if x.abs() <= 90.0 && y.abs() <= 90.0 { [x, y] } else { [f64::NAN; 2] },
        [-90.0, 90.0],
        180.0,
    ))
}

/// A lng/lat rotated by 30 degrees.
fn rotate([lng, lat]: [f64; 2]) -> [f64; 2] {
    let (sin, cos) = (std::f64::consts::PI / 6.0).sin_cos();
    [lng * cos - lat * sin, lng * sin + lat * cos]
}

/// A CRS rotated by 30 degrees, its tile matrix set 300 units wide.
fn rotated() -> WorldMapping {
    let (sin, cos) = (std::f64::consts::PI / 6.0).sin_cos();
    mapping(crs("test:rotated", rotate, move |[x, y]| [x * cos + y * sin, -x * sin + y * cos], [-150.0, 150.0], 300.0))
}

/// Spherical Mercator written as a CRS, so its world coordinates can be
/// checked against Mercator's own.
fn mercator_as_crs() -> WorldMapping {
    let half_circumference = std::f64::consts::PI * EARTH_RADIUS_M;
    mapping(crs(
        "test:mercator-as-crs",
        |[lng, lat]| {
            let phi = lat.to_radians();
            [lng.to_radians() * EARTH_RADIUS_M, EARTH_RADIUS_M * (std::f64::consts::FRAC_PI_4 + phi / 2.0).tan().ln()]
        },
        |[x, y]| {
            [
                (x / EARTH_RADIUS_M).to_degrees(),
                (2.0 * (y / EARTH_RADIUS_M).exp().atan() - std::f64::consts::FRAC_PI_2).to_degrees(),
            ]
        },
        [-half_circumference, half_circumference],
        2.0 * half_circumference,
    ))
}

/// The identity takes lng/lat as its coordinates: tile 0's square spans 90
/// degrees each way from the origin, locations round trip, and a world unit
/// is its zoom 0 extent in meters wherever it is.
#[test]
fn the_identity_takes_lng_lat_as_its_coordinates() {
    let world = identity();
    assert_eq!("identity", world.name());
    assert!(!world.wraps());
    for ((lat, lng), place) in [
        ((45.0, 45.0), (0.75, 0.25)),
        ((90.0, -90.0), (0.0, 0.0)),
        ((-90.0, 90.0), (1.0, 1.0)),
        ((0.0, 0.0), (0.5, 0.5)),
    ] {
        assert_eq!(Point::new(place.0, place.1), world.world_from_lat_lng(&ll(lat, lng)));
    }
    assert_eq!(ll(45.0, 45.0), lat_lng(&world, 0.75, 0.25));
    for [lng, lat] in SAMPLES {
        let back = world.lat_lng_from_world(&world.world_from_lat_lng(&ll(lat, lng))).unwrap();
        assert_abs_diff_eq!(lng, back.longitude(), epsilon = 5e-13);
        assert_abs_diff_eq!(lat, back.latitude(), epsilon = 5e-13);
    }
    for (x, y) in [(0.5, 0.5), (0.95, 0.05)] {
        assert_eq!(180.0, world.height_meters_per_world_unit(&lat_lng(&world, x, y)));
    }
    assert_eq!([-90.0, 90.0], world.latitude_range());
}

// On Mercator, a world unit spans the length of the parallel at the latitude
// on the ground, within its limit, along any step: what `Projection` makes a
// pixel at zoom 0, times the world's 512 pixels.
#[test]
fn mercator_measures_the_ground_in_closed_form() {
    let mercator = WorldMapping::default();
    for latitude in [0.0, 45.0, -60.0, LATITUDE_MAX, 89.0] {
        let expected = MERCATOR.height_meters_per_world_unit(&ll(latitude, 0.0));
        for step in [[1e-3, 0.0], [0.0, 1e-3], [0.5, 0.5]] {
            let measured = mercator.ground_meters_per_world_unit(CrsLatLng::new(latitude, 10.0), step);
            assert_relative_eq!(expected, measured, max_relative = 1e-15);
        }
    }
}

// In a registered projection, a world unit spans the ground distance across
// a step over the step's length, which can change with the direction: an
// equirectangular world unit is 180 degrees of latitude along y, and of
// longitude along x, whose length shrinks with the latitude.
#[test]
fn an_equirectangular_projection_measures_the_ground_across_a_step() {
    let world = equirectangular();
    let half_meridian = std::f64::consts::PI * 6_371_008.8;
    let step = 1e-4;
    let along_x = |latitude| world.ground_meters_per_world_unit(CrsLatLng::new(latitude, 0.0), [step, 0.0]);
    assert_relative_eq!(half_meridian, along_x(0.0), max_relative = 1e-6);
    assert_relative_eq!(half_meridian / 2.0, along_x(60.0), max_relative = 1e-6);
    assert_relative_eq!(
        half_meridian,
        world.ground_meters_per_world_unit(CrsLatLng::new(60.0, 0.0), [0.0, step]),
        max_relative = 1e-6
    );
}

#[test]
fn a_lat_lng_past_the_edge_of_the_square_is_unclamped() {
    let world = identity();
    // The identity has an answer everywhere: a position east of the square
    // keeps its own longitude.
    assert_eq!(ll(0.0, 135.0), lat_lng(&world, 1.25, 0.5));
    assert!(world.has_lat_lng(&Point::new(1.25, 0.5)));
    assert_eq!(ll(90.0, 0.0), lat_lng(&world, 0.5, -0.5));
}

#[test]
fn a_latitude_past_the_poles_is_clamped() {
    let world = identity();
    assert_eq!(90.0, lat_lng(&world, 0.5, -0.1).latitude());
    assert_eq!(-90.0, lat_lng(&world, 0.5, 1.1).latitude());
    assert!(!world.has_lat_lng(&Point::new(0.5, -0.1)));
}

#[test]
fn a_position_without_an_answer_uses_the_edge_toward_the_center() {
    let world = mapping(crs::disc("test:disc"));
    assert!(!world.has_lat_lng(&Point::new(1.0, 1.0)));
    assert!(world.has_lat_lng(&Point::new(0.5, 0.5)));
    // The corner of the square has no answer, nor any position past it; the
    // last one with an answer on the line to the center is on the disc.
    let edge = lat_lng(&world, 2.0, 2.0);
    assert_abs_diff_eq!(90.0, edge.longitude().hypot(edge.latitude()), epsilon = 1e-6);
    assert_abs_diff_eq!(-edge.latitude(), edge.longitude(), epsilon = 1e-9);
    // A position past the square whose clamped one has an answer uses that
    // one.
    assert_eq!(ll(0.0, 90.0), lat_lng(&world, 1.5, 0.5));
}

/// A converter that counts its calls of `forward`.
struct CountingForward {
    converter: Box<dyn CrsConverter>,
    forward_calls: Arc<AtomicUsize>,
}

impl CrsConverter for CountingForward {
    fn forward(&self, coords: &[CrsLatLng], positions: &mut [CrsPoint]) {
        self.forward_calls.fetch_add(1, Ordering::SeqCst);
        self.converter.forward(coords, positions);
    }

    fn inverse(&self, positions: &[CrsPoint], coords: &mut [CrsLatLng]) {
        self.converter.inverse(positions, coords);
    }
}

#[test]
fn a_hole_in_a_batch_stays_while_its_neighbors_convert() {
    let mut disc = crs::disc("test:batch");
    let forward_calls = Arc::new(AtomicUsize::new(0));
    disc.converter = Box::new(CountingForward { converter: disc.converter, forward_calls: Arc::clone(&forward_calls) });
    let world = mapping(disc);

    let mut places = [[0.0; 2]; 3];
    world.world_from_lat_lngs(
        &[CrsLatLng::new(45.0, -45.0), CrsLatLng::INVALID, CrsLatLng::new(-45.0, 45.0)],
        &mut places,
    );
    assert_eq!(1, forward_calls.load(Ordering::SeqCst));
    assert_eq!([0.25, 0.25], places[0]);
    assert!(places[1][0].is_nan() && places[1][1].is_nan());
    assert_eq!([0.75, 0.75], places[2]);

    // The corner between them has no answer of its own and falls back to the
    // edge of the disc, while they keep theirs.
    let mut answers = [CrsLatLng::INVALID; 3];
    world.lat_lngs_from_world(&[[0.25, 0.25], [1.0, 1.0], [0.75, 0.75]], &mut answers);
    assert_eq!(CrsLatLng::new(45.0, -45.0), answers[0]);
    assert_abs_diff_eq!(90.0, answers[1].longitude.hypot(answers[1].latitude), epsilon = 1e-6);
    assert_abs_diff_eq!(-answers[1].latitude, answers[1].longitude, epsilon = 1e-9);
    assert_eq!(CrsLatLng::new(-45.0, 45.0), answers[2]);
}

#[test]
fn a_position_past_the_east_edge_takes_the_nearest_answer_inside() {
    assert_eq!(ll(45.0, 90.0), lat_lng(&identity_answering_inside(), 1.5, 0.25));
}

#[test]
fn a_position_past_the_edge_of_the_world_takes_the_edge_where_the_inverse_wraps() {
    let world = mapping(crs(
        "test:wrapping-world",
        |position| position,
        |[x, y]| [(x + 540.0) % 360.0 - 180.0, y],
        [-360.0, 360.0],
        720.0,
    ));
    let past_the_east_edge = lat_lng(&world, 0.875, 0.5);
    assert_abs_diff_eq!(180.0, past_the_east_edge.longitude(), epsilon = 5e-6);
    assert_abs_diff_eq!(0.0, past_the_east_edge.latitude(), epsilon = 5e-6);
}

#[test]
fn a_nearly_invertible_converter_keeps_its_inverse() {
    let world = mapping(crs("test:approximate", |position| position, |[x, y]| [x * 1.0001, y], [-90.0, 90.0], 180.0));
    assert_abs_diff_eq!(45.0045, lat_lng(&world, 0.75, 0.5).longitude(), epsilon = 5e-7);
}

#[test]
fn a_converter_that_never_leads_back_keeps_its_own_answer() {
    let world = mapping(crs("test:imprecise", |position| position, |[x, y]| [x + 1.0, y], [-90.0, 90.0], 180.0));
    assert_eq!(ll(0.0, 1.0), lat_lng(&world, 0.5, 0.5));
}

#[test]
fn a_position_has_no_location_where_the_inverse_never_answers() {
    let world = mapping(crs("test:never", |position| position, |_| [f64::NAN; 2], [-90.0, 90.0], 180.0));
    assert!(world.lat_lng_from_world(&Point::new(0.5, 0.5)).is_err());
    let mut coords = [CrsLatLng::INVALID];
    world.lat_lngs_from_world(&[[0.5, 0.5]], &mut coords);
    assert!(!coords[0].is_finite());
}

// A rotated CRS round trips lng/lat, measures world coordinates from the
// tile matrix set's origin with y growing down, and takes its zoom 0 extent
// as meters per world unit.
#[test]
fn a_rotated_crs_measures_from_its_origin_with_y_down() {
    let world = rotated();
    for [lng, lat] in SAMPLES {
        let back = world.lat_lng_from_world(&world.world_from_lat_lng(&ll(lat, lng))).unwrap();
        assert_abs_diff_eq!(lng, back.longitude(), epsilon = 5e-11);
        assert_abs_diff_eq!(lat, back.latitude(), epsilon = 5e-11);
    }
    let location = lat_lng(&world, 0.25, 0.75);
    let position = rotate([location.longitude(), location.latitude()]);
    assert_abs_diff_eq!(-150.0 + 0.25 * 300.0, position[0], epsilon = 5e-11);
    assert_abs_diff_eq!(150.0 - 0.75 * 300.0, position[1], epsilon = 5e-11);
    assert_eq!(300.0, world.height_meters_per_world_unit(&lat_lng(&world, 0.5, 0.5)));
}

// Mercator written as a CRS projects and unprojects as Mercator does,
// and has its meters per world unit at the equator.
#[test]
fn mercator_written_as_a_crs_maps_as_mercator() {
    let world = mercator_as_crs();
    let mercator = WorldMapping::default();
    // Past its latitude limit, Mercator clamps the latitude.
    let within_limit = SAMPLES.into_iter().filter(|[_, lat]| lat.abs() <= LATITUDE_MAX);
    for [lng, lat] in within_limit.chain([[-180.0, -85.0], [180.0, 85.0]]) {
        let expected = mercator.world_from_lat_lng(&ll(lat, lng));
        let actual = world.world_from_lat_lng(&ll(lat, lng));
        assert_abs_diff_eq!(expected.x, actual.x, epsilon = 1e-12);
        assert_abs_diff_eq!(expected.y, actual.y, epsilon = 1e-12);
    }
    for [x, y] in [[0.5, 0.5], [0.1, 0.9], [0.999, 0.001], [0.25, 0.75]] {
        let expected = lat_lng(&mercator, x, y);
        let actual = lat_lng(&world, x, y);
        assert_abs_diff_eq!(expected.longitude(), actual.longitude(), epsilon = 5e-11);
        assert_abs_diff_eq!(expected.latitude(), actual.latitude(), epsilon = 5e-11);
    }
    let equator = ll(0.0, 0.0);
    assert_abs_diff_eq!(
        mercator.height_meters_per_world_unit(&equator),
        world.height_meters_per_world_unit(&equator),
        epsilon = 5e-7
    );
}

#[test]
fn declared_latitude_range_units_wraps_and_distance_metric() {
    // Polar projection reports its declared latitude range directly.
    let polar = mapping(crs::polar_stereographic("test:polar"));
    assert_eq!([-53.0, 90.0], polar.latitude_range());

    // Planar metric with feet (0.3048 m/unit) scales height and ground identically.
    let mut floor = crs("test:floor-feet", |p| p, |p| p, [0.0, 200.0], 200.0);
    floor.meters_per_unit = 0.3048;
    floor.distance_metric = DistanceMetric::Planar;
    floor.valid_bounds = CrsBounds::new(CrsPoint::new(0.0, 120.0), CrsPoint::new(200.0, 200.0));
    let floor = mapping(floor);
    assert_relative_eq!(200.0 * 0.3048, floor.height_meters_per_world_unit(&ll(0.0, 0.0)));
    assert_relative_eq!(
        200.0 * 0.3048,
        floor.ground_meters_per_world_unit(CrsLatLng::new(10.0, 10.0), [1e-4, 0.0]),
        max_relative = 1e-12
    );
    assert_eq!(Point::new(0.0, 0.0), floor.valid_world_box().min);
    assert_eq!(Point::new(1.0, 0.4), floor.valid_world_box().max);

    // Wrapping cylindrical projection (EPSG:4326-like) wraps longitudes across world copies.
    let mut eq = crs("test:equirect", |p| p, |p| p, [-180.0, 90.0], 360.0);
    eq.valid_bounds = CrsBounds::new(CrsPoint::new(-180.0, -90.0), CrsPoint::new(180.0, 90.0));
    eq.wraps = true;
    let eq = mapping(eq);
    assert!(eq.wraps());
    assert_ne!(eq, MERCATOR);
    assert_eq!(Point::new(0.0, 0.0), eq.valid_world_box().min);
    assert_eq!(Point::new(1.0, 0.5), eq.valid_world_box().max);
    assert_eq!(eq.valid_world_box(), eq.elastic_world_box());
    assert!(MERCATOR.elastic_world_box().min.y < 0.0);
    assert!(MERCATOR.elastic_world_box().max.y > 1.0);
    // 270° E is -90° + 1 world copy -> world.x = 0.25 + 1.0 = 1.25.
    assert_abs_diff_eq!(1.25, eq.world_from_lat_lng(&ll(0.0, 270.0)).x, epsilon = 1e-12);
    let back = eq.lat_lng_from_world(&Point::new(1.25, 0.25)).unwrap();
    assert_abs_diff_eq!(270.0, back.longitude(), epsilon = 1e-12);
    assert_abs_diff_eq!(0.0, back.latitude(), epsilon = 1e-12);
}

#[test]
fn a_mercator_box_is_the_rectangle_of_its_corners() {
    let world = WorldMapping::default();
    let bounds = LatLngBounds::hull(ll(-10.0, -20.0), ll(30.0, 40.0));
    let southwest = world.world_from_lat_lng(&bounds.southwest());
    let northeast = world.world_from_lat_lng(&bounds.northeast());
    let world_box = world.lng_lat_box_to_world_box(&bounds);
    assert_eq!(Point::new(southwest.x, northeast.y), world_box.min);
    assert_eq!(Point::new(northeast.x, southwest.y), world_box.max);
}

#[test]
fn a_polar_cap_box_holds_its_parallel_around_the_pole() {
    // The corners of the cap north of 60 N are the pole, at the center of the
    // square, and one point on its edge, a circle around the pole.
    let world = mapping(crs::north_polar_stereographic("test:polar"));
    let radius = world.world_from_lat_lng(&ll(60.0, 0.0)).y - 0.5;
    let world_box = world.lng_lat_box_to_world_box(&LatLngBounds::hull(ll(60.0, -180.0), ll(90.0, 180.0)));
    for (inner, outer) in [(0.5 - radius, world_box.min.x), (0.5 - radius, world_box.min.y)] {
        assert!(outer <= inner && outer >= inner - 0.05 * radius, "{outer} around {inner}");
    }
    for (inner, outer) in [(0.5 + radius, world_box.max.x), (0.5 + radius, world_box.max.y)] {
        assert!(outer >= inner && outer <= inner + 0.05 * radius, "{outer} around {inner}");
    }
}

#[test]
fn mercator_wraps_and_spans_the_earth_up_to_its_latitude_limit() {
    let world = WorldMapping::default();
    assert!(world.wraps());
    assert_eq!("mercator", world.name());
    assert_eq!([-LATITUDE_MAX, LATITUDE_MAX], world.latitude_range());
    let extent = world.tile_matrix_set().extent_at_zoom0;
    assert_abs_diff_eq!(2.0 * std::f64::consts::PI * EARTH_RADIUS_M, extent, epsilon = 1e-6);
}

/// Web Mercator's conversions in closed forms other than the mapping's, to
/// check the mapping against.
mod formulas {
    use std::f64::consts::PI;

    use mln_style::constants::{DEGREES_MAX, LATITUDE_MAX, LONGITUDE_MAX, TILE_SIZE_D};
    use mln_style::geo::{LatLng, WrapMode};
    use mln_style::math::{clamp_f64, deg2rad, rad2deg};

    use crate::geo::constants::M2PI;

    /// The offset of the map that puts `center` in the middle of a view at
    /// `scale`.
    pub(super) fn center_offset(center: &LatLng, scale: f64) -> (f64, f64) {
        let world_size = scale * TILE_SIZE_D;
        let latitude = deg2rad(center.latitude());
        (-center.longitude() * (world_size / 360.0), world_size / M2PI * latitude.tan().asinh())
    }

    /// The center that the offset `x`, `y` puts in the middle of a view at
    /// `scale`.
    pub(super) fn center(x: f64, y: f64, scale: f64) -> LatLng {
        let world_size = scale * TILE_SIZE_D;
        LatLng::saturating(
            rad2deg(2.0 * (y / (world_size / M2PI)).exp().atan() - 0.5 * PI),
            -x / (world_size / 360.0),
            WrapMode::Unwrapped,
        )
    }

    /// The point of `lat_lng` in a world `scale` times the tile size wide,
    /// its latitude within the limit.
    pub(super) fn project(lat_lng: &LatLng, scale: f64) -> (f64, f64) {
        let latitude = clamp_f64(lat_lng.latitude(), -LATITUDE_MAX, LATITUDE_MAX);
        let k = scale * TILE_SIZE_D / DEGREES_MAX;
        (
            (LONGITUDE_MAX + lat_lng.longitude()) * k,
            (LONGITUDE_MAX - rad2deg((PI / 4.0 + latitude * PI / DEGREES_MAX).tan().ln())) * k,
        )
    }

    /// The latitude and longitude of the point `x`, `y` in a world `scale`
    /// times the tile size wide.
    pub(super) fn unproject(x: f64, y: f64, scale: f64) -> (f64, f64) {
        let world_size = scale * TILE_SIZE_D;
        let (x, y) = (x * DEGREES_MAX / world_size, y * DEGREES_MAX / world_size);
        (deg2rad(LONGITUDE_MAX - y).exp().atan() * DEGREES_MAX / PI - 90.0, x - LONGITUDE_MAX)
    }
}

/// Latitudes from pole to pole a twentieth of a degree apart, with
/// Mercator's latitude limit, latitudes just past it and near the poles, and
/// the centers of the camera's tests.
fn sweep_latitudes() -> impl Iterator<Item = f64> {
    (-1800..=1800).map(|step| f64::from(step) / 20.0).chain([
        LATITUDE_MAX,
        -LATITUDE_MAX,
        85.06,
        -85.06,
        89.999_999,
        -89.999_999,
        37.7749,
        -33.8688,
        79.5,
        1e-9,
    ])
}

/// Longitudes in and past the world copy from -180 to 180.
const SWEEP_LONGITUDES: [f64; 6] = [-200.0, -122.4194, 0.0, 12.5, 151.2093, 180.0];

/// Scales from below zoom 0, where only the globe goes, past the highest
/// zoom, and the scale of the world square, a tile wide.
fn sweep_scales() -> impl Iterator<Item = f64> {
    [-1.5, 0.0, 1.7, 3.5, 10.0, 12.5, 22.0, 25.5].into_iter().map(f64::exp2).chain([1.0 / TILE_SIZE_D])
}

/// Fails unless `actual` is within a few parts in 10^12 of `expected`, or
/// of `magnitude`, the size of the space they're in, if that is larger.
fn assert_close(expected: f64, actual: f64, magnitude: f64, what: &str, at: [f64; 3]) {
    let tolerance = 1e-12 * expected.abs().max(actual.abs()).max(magnitude).max(1.0);
    assert!(
        expected == actual || (expected - actual).abs() <= tolerance,
        "{what} at {at:?}: {expected:e} and {actual:e}"
    );
}

// Mercator puts the camera's center and finds it back as the camera's closed
// forms do, past the latitude limit too, as the globe's center and an
// unconstrained one go.
#[test]
fn mercator_converts_the_center_as_the_closed_forms_do() {
    use mln_style::geo::WrapMode;

    let mercator = WorldMapping::default();
    for scale in sweep_scales() {
        for longitude in SWEEP_LONGITUDES {
            for latitude in sweep_latitudes() {
                let at = [latitude, longitude, scale];
                let center = ll(latitude, longitude);
                let (x, y) = formulas::center_offset(&center, scale);
                let point = mercator.project_from_center(&center, scale);
                assert_close(x, -point.x, scale * TILE_SIZE_D, "x", at);
                assert_close(y, -point.y, scale * TILE_SIZE_D, "y", at);
                let expected = formulas::center(x, y, scale);
                let actual = mercator.unproject_from_center(&point, scale, WrapMode::Unwrapped);
                assert_abs_diff_eq!(expected.latitude(), actual.latitude(), epsilon = 1e-9);
                assert_abs_diff_eq!(expected.longitude(), actual.longitude(), epsilon = 1e-9);
                assert_abs_diff_eq!(latitude, actual.latitude(), epsilon = 1e-9);
            }
        }
    }
}

// Mercator projects and unprojects points as the closed forms do, and scales
// heights as `Projection` does.
#[test]
fn mercator_converts_points_as_the_closed_forms_do() {
    use mln_style::geo::WrapMode;

    let mercator = WorldMapping::default();
    for longitude in SWEEP_LONGITUDES {
        for latitude in sweep_latitudes() {
            let location = ll(latitude, longitude);
            let expected = MERCATOR.height_meters_per_world_unit(&ll(latitude, 0.0));
            assert_close(
                expected,
                mercator.height_meters_per_world_unit(&location),
                0.0,
                "height",
                [latitude, longitude, 0.0],
            );
        }
    }
    for scale in sweep_scales() {
        for longitude in SWEEP_LONGITUDES {
            for latitude in sweep_latitudes() {
                let at = [latitude, longitude, scale];
                let (x, y) = formulas::project(&ll(latitude, longitude), scale);
                let point = mercator.project(&ll(latitude, longitude), scale);
                assert_close(x, point.x, scale * TILE_SIZE_D, "x", at);
                assert_close(y, point.y, scale * TILE_SIZE_D, "y", at);
            }
        }
        // Points across the world square and past it on every side.
        let world_size = scale * TILE_SIZE_D;
        for column in -20..=40 {
            for row in -20..=40 {
                let place = [f64::from(column) / 20.0 + 0.012_3, f64::from(row) / 20.0 + 0.004_56];
                let (latitude, longitude) = formulas::unproject(place[0] * world_size, place[1] * world_size, scale);
                let point = Point::new(place[0] * world_size, place[1] * world_size);
                let actual = mercator.unproject(&point, scale, WrapMode::Unwrapped).unwrap();
                assert_abs_diff_eq!(latitude, actual.latitude(), epsilon = 1e-9);
                assert_abs_diff_eq!(longitude, actual.longitude(), epsilon = 1e-9);
                let mut coord = [CrsLatLng::INVALID];
                mercator.lat_lngs_from_world(&[place], &mut coord);
                assert_abs_diff_eq!(latitude, coord[0].latitude, epsilon = 1e-9);
                assert_abs_diff_eq!(longitude, coord[0].longitude, epsilon = 1e-9);
            }
        }
    }
}

// A Mercator view keeps its center's offset and finds its center as the
// camera's closed forms do, and scales the heights it draws as `Projection`
// does, on the flat map and the globe.
#[test]
fn a_mercator_view_keeps_its_center() {
    use mln_style::geo::WrapMode;
    use mln_style::size::Size;

    use crate::camera::{Camera, LogicalExtent, MapView, ViewProjection, Viewport, zoom_scale};

    for (globe, zoom) in [(false, 1.7), (false, 12.5), (true, 3.5), (true, 10.0)] {
        let projection = if globe { ViewProjection::vertical_perspective() } else { ViewProjection::mercator() };
        for latitude in [-79.5, -33.8688, 0.0, 10.0, 37.7749, 79.5] {
            for longitude in [-200.0, -122.4194, 151.2093] {
                let at = [latitude, longitude, zoom];
                let center = ll(latitude, longitude);
                let view = MapView {
                    camera: Camera { center, zoom, fov: 36.87, ..Camera::default() },
                    extent: LogicalExtent::new(Size::new(512, 512), 1.0),
                    viewport: Viewport::default(),
                    projection: projection.clone(),
                }
                .to_view()
                .unwrap();
                assert_eq!(globe, view.is_globe());
                let (x, y) = formulas::center_offset(&center, zoom_scale(zoom));
                assert_close(x, view.x(), zoom_scale(zoom) * TILE_SIZE_D, "x", at);
                assert_close(y, view.y(), zoom_scale(zoom) * TILE_SIZE_D, "y", at);
                let actual = view.center(WrapMode::Unwrapped);
                assert_abs_diff_eq!(latitude, actual.latitude(), epsilon = 1e-12);
                assert_abs_diff_eq!(longitude, actual.longitude(), epsilon = 1e-12);
                let meters =
                    MERCATOR.height_meters_per_world_unit(&ll(latitude, 0.0)) / world_size(2.0f64.powf(view.zoom()));
                assert_close(meters, view.meters_per_pixel(), 0.0, "meters per pixel", at);
            }
        }
    }
}

#[test]
fn mappings_are_equal_when_they_are_the_same_one() {
    let a = identity();
    assert_eq!(a, a.clone());
    assert_ne!(a, identity());
    assert_ne!(a, WorldMapping::default());
    assert_eq!(WorldMapping::default(), WorldMapping::default());
}

// Hillshade's slopes take every world unit to span the world's width in
// meters along both axes: a planar projection's ground is its own units
// (log2 stretch 0), and Web Mercator's stretches both axes by 1 / cos(latitude),
// with vertical midpoint curvature recovering unit stretch at the equator on
// tile 0/0/0.
#[test]
fn a_hillshade_on_mercator_scales_by_cos_lat_and_planar_takes_the_squares_axes() {
    let tile = CanonicalTileID::new(3, 2, 1);
    let mercator = hillshade_ground_frames(&tile, &WorldMapping::default());
    let north = -(LatLng::from_unwrapped_tile(3, 2, 1, 0).latitude().to_radians().cos().log2() as f32);
    let south = -(LatLng::from_unwrapped_tile(3, 2, 2, 0).latitude().to_radians().cos().log2() as f32);
    for (frame, expected) in [
        (mercator.map.corners[0], north),
        (mercator.map.corners[1], north),
        (mercator.map.corners[2], south),
        (mercator.map.corners[3], south),
    ] {
        assert_relative_eq!(&frame[..], &[0.0, -1.0, expected, expected][..], max_relative = 1e-5, epsilon = 1e-6);
    }
    assert_eq!(mercator.map, mercator.viewport);

    // On tile 0/0/0, all four corners lie at ±85.051° while the tile center is
    // on the equator: the quadratic midpoint curvature restores stretch = 1 at
    // row_t = 0.5 and keeps 1 / cos(±85.051°) at row_t = 0 and 1.
    let z0 = hillshade_ground_frames(&CanonicalTileID::new(0, 0, 0), &WorldMapping::default()).map;
    let pole_log_stretch = -(LATITUDE_MAX.to_radians().cos().log2() as f32);
    for corner in z0.corners {
        assert_relative_eq!(&corner[..], &[0.0, -1.0, pole_log_stretch, pole_log_stretch][..], max_relative = 1e-5);
    }
    let eq_east = (z0.corners[0][2] + z0.scale_curve[0]).exp2();
    let eq_north = (z0.corners[0][3] + z0.scale_curve[1]).exp2();
    assert_relative_eq!(eq_east, 1.0, max_relative = 1e-5);
    assert_relative_eq!(eq_north, 1.0, max_relative = 1e-5);

    let planar = hillshade_ground_frames(&tile, &identity());
    assert_abs_diff_eq!(&planar.map.scale_curve[..], &[0.0, 0.0][..], epsilon = 1e-6);
    for frame in planar.map.corners {
        assert_abs_diff_eq!(&frame[..], &HILLSHADE_SQUARE_AXES.corners[0][..], epsilon = 1e-6);
    }
}

// The tile 3/2/1 of an equirectangular projection runs from 67.5° N down to
// 45° N, where a step east spans cos(latitude) of the ground it spans on the
// equator (stretch 1 / cos(latitude)), and a step north spans the same as there.
#[test]
fn a_hillshade_in_an_equirectangular_projection_stretches_east_with_the_latitude() {
    let [top_left, top_right, bottom_left, bottom_right] =
        hillshade_ground_frames(&CanonicalTileID::new(3, 2, 1), &equirectangular()).map.corners;
    let east = |latitude: f64| -(latitude.to_radians().cos().log2() as f32);
    for (frame, latitude) in [(top_left, 67.5), (top_right, 67.5), (bottom_left, 45.0), (bottom_right, 45.0)] {
        assert_relative_eq!(&frame[..], &[0.0, -1.0, east(latitude), 0.0][..], max_relative = 1e-4, epsilon = 1e-6);
    }
}

// The tile 1/0/0's top corners are on the pole, which has no ground frame on
// a cylindrical projection: they take the tile's center's, at 45° N.
#[test]
fn a_hillshade_corner_on_a_cylindrical_pole_takes_the_tiles_center_frame() {
    let [top_left, top_right, bottom_left, bottom_right] =
        hillshade_ground_frames(&CanonicalTileID::new(1, 0, 0), &equirectangular()).map.corners;
    let center = [0.0, -1.0, -(45f64.to_radians().cos().log2() as f32), 0.0];
    assert_relative_eq!(&top_left[..], &center[..], max_relative = 1e-4, epsilon = 1e-6);
    assert_relative_eq!(&top_right[..], &center[..], max_relative = 1e-4, epsilon = 1e-6);
    assert_relative_eq!(&bottom_left[..], &HILLSHADE_SQUARE_AXES.corners[0][..], max_relative = 1e-4, epsilon = 1e-6);
    assert_relative_eq!(&bottom_right[..], &HILLSHADE_SQUARE_AXES.corners[0][..], max_relative = 1e-4, epsilon = 1e-6);
}

// A polar stereographic projection is conformal: at each corner north points
// at the pole, a step east is as long as a step north, and a step spans more
// ground the closer it is to the pole, so stretch scales as 1 / (1 + sin lat).
#[test]
fn a_hillshade_in_a_polar_projection_points_each_corner_at_the_pole() {
    let world = mapping(crs::north_polar_stereographic("test:north-polar"));
    let frames = hillshade_ground_frames(&CanonicalTileID::new(3, 2, 2), &world).map.corners;
    let places = [[0.25, 0.25], [0.375, 0.25], [0.25, 0.375], [0.375, 0.375]];
    let pole = world.world_from_lat_lng(&ll(90.0, 0.0));
    let scale = |[x, y]: [f64; 2]| 1.0 + lat_lng(&world, x, y).latitude().to_radians().sin();
    let stretch0 = f64::from(frames[0][3]).exp2();
    for ([nx, ny, east, north], place) in frames.into_iter().zip(places) {
        let toward = [pole.x - place[0], pole.y - place[1]];
        let length = toward[0].hypot(toward[1]);
        assert_relative_eq!(f64::from(nx), toward[0] / length, max_relative = 1e-4);
        assert_relative_eq!(f64::from(ny), toward[1] / length, max_relative = 1e-4);
        assert_relative_eq!(east, north, max_relative = 1e-4);
        assert_relative_eq!(f64::from(north).exp2() / stretch0, scale(places[0]) / scale(place), max_relative = 1e-4);
    }
}

// North has no direction on the pole, where a polar projection's frame
// stands in with the square's axes: a tile's corner on the pole takes the
// tile's center's frame, whose north points at the pole along the diagonal.
#[test]
fn a_hillshade_corner_on_a_polar_pole_takes_the_tiles_center_frame() {
    let world = mapping(crs::north_polar_stereographic("test:north-polar"));
    let [.., bottom_right] = hillshade_ground_frames(&CanonicalTileID::new(8, 127, 127), &world).map.corners;
    let diagonal = std::f32::consts::FRAC_1_SQRT_2;
    assert_relative_eq!(&bottom_right[..2], &[diagonal, diagonal][..], max_relative = 1e-4);
}

// A viewport-anchored light counts from up the tile, so its frames point
// north up the square, with the log2 stretches along x and y: in a
// conformal projection, the map's frame's.
#[test]
fn a_viewport_lit_hillshade_frames_run_along_the_squares_axes() {
    let world = mapping(crs::north_polar_stereographic("test:north-polar"));
    let frames = hillshade_ground_frames(&CanonicalTileID::new(3, 2, 2), &world);
    for (viewport, [.., east, north]) in frames.viewport.corners.into_iter().zip(frames.map.corners) {
        assert_relative_eq!(&viewport[..], &[0.0, -1.0, east, north][..], max_relative = 1e-4, epsilon = 1e-6);
    }
    assert_relative_eq!(&frames.viewport.scale_curve[..], &frames.map.scale_curve[..], max_relative = 1e-4);
}

// Where east and north aren't square to each other, as in a planar CRS whose
// x is longitude plus latitude, a step along y spans the ground of a step
// north and east both: sqrt(3) of the prepared length (stretch 1 / sqrt(3)).
#[test]
fn a_viewport_lit_hillshade_measures_a_skewed_projections_steps_along_the_squares_axes() {
    let mut skewed = crs("test:skewed", |[lng, lat]| [lng + lat, lat], |[x, y]| [x - y, y], [-180.0, 180.0], 360.0);
    skewed.distance_metric = DistanceMetric::Planar;
    let frames = hillshade_ground_frames(&CanonicalTileID::new(2, 1, 1), &mapping(skewed));
    let log_inv_root_three = -(3f32.sqrt().log2());
    for viewport in frames.viewport.corners {
        assert_relative_eq!(
            &viewport[..],
            &[0.0, -1.0, 0.0, log_inv_root_three][..],
            max_relative = 1e-4,
            epsilon = 1e-6
        );
    }
}

#[test]
fn spherical_ground_scale_handles_narrow_invertible_band_and_isolated_points() {
    // Invertible only in y ∈ [0.0, 0.18] (world y ∈ [0.499, 0.500], 0.001 tall).
    let narrow_band = mapping(crs(
        "test:narrow-band",
        |[lng, lat]| [lng, lat],
        |[x, y]| if (0.0..=0.18).contains(&y) { [x, y] } else { [f64::NAN, f64::NAN] },
        [-90.0, 90.0],
        180.0,
    ));
    let DistanceMetric::Spherical { radius_m } = DistanceMetric::EARTH else { unreachable!() };
    let expected = 180.0 * (std::f64::consts::PI / 180.0) * radius_m;
    // A 0.195 world-unit step from y = 0 (world y = 0.5) overshoots the 0.001
    // band for the first 8 halvings, so probing must continue until in-domain.
    let actual = narrow_band.ground_meters_per_world_unit(CrsLatLng::new(0.0, 0.0), [0.0, -0.195]);
    assert_relative_eq!(expected, actual, max_relative = 1e-9);

    // An isolated invertible point with no invertible neighbor returns NaN.
    let isolated = mapping(crs(
        "test:isolated-point",
        |[lng, lat]| [lng, lat],
        |[x, y]| if x == 0.0 && y == 0.0 { [0.0, 0.0] } else { [f64::NAN, f64::NAN] },
        [-90.0, 90.0],
        180.0,
    ));
    assert!(isolated.ground_meters_per_world_unit(CrsLatLng::new(0.0, 0.0), [0.0, -0.1]).is_nan());

    // Wrapping projection stepped across the x = 0 seam measures in a common world copy.
    let mut wrap_crs = crs("test:wrap-seam", |[lng, lat]| [lng, lat], |[x, y]| [x, y], [-180.0, 90.0], 360.0);
    wrap_crs.valid_bounds = CrsBounds::new(CrsPoint::new(-180.0, -90.0), CrsPoint::new(180.0, 90.0));
    wrap_crs.wraps = true;
    let wrap_world = mapping(wrap_crs);
    let wrap_expected = 360.0 * (std::f64::consts::PI / 180.0) * radius_m;
    let wrap_actual = wrap_world.ground_meters_per_world_unit(CrsLatLng::new(0.0, -180.0), [-1e-4, 0.0]);
    assert_relative_eq!(wrap_expected, wrap_actual, max_relative = 1e-6);
}

/// The ground frame at `lat_lng`'s place in `world`.
fn ground_frame(world: &WorldMapping, lat: f64, lng: f64) -> Option<GroundFrame> {
    let place = world.world_from_lat_lng(&ll(lat, lng));
    let mut frames = [None];
    world.ground_frames(&[[place.x, place.y]], &mut frames);
    frames[0]
}

// On Mercator, a meter spans the scale at the latitude in every direction:
// east right and north up the square.
#[test]
fn a_mercator_ground_frame_is_the_scale_at_the_latitude() {
    let mercator = WorldMapping::default();
    for latitude in [0.0, 45.0, -60.0] {
        let per_meter = 1.0 / MERCATOR.height_meters_per_world_unit(&ll(latitude, 0.0));
        let frame = ground_frame(&mercator, latitude, 10.0).unwrap();
        assert_relative_eq!(per_meter, frame.east[0], max_relative = 1e-12);
        assert_relative_eq!(-per_meter, frame.north[1], max_relative = 1e-12);
        assert_eq!([0.0, 0.0], [frame.east[1], frame.north[0]]);
    }
}

// In a projection that stretches parallels, a meter east spans more of the
// world than a meter north: an equirectangular parallel at 60° is half as long
// as its meridian, on the sphere of its distance metric. Poles have no frame
// even when they map to a line rather than a point.
#[test]
fn an_equirectangular_ground_frame_stretches_east_with_the_latitude() {
    let world = equirectangular();
    let half_meridian = std::f64::consts::PI * 6_371_008.8;
    for (latitude, stretch) in [(0.0, 1.0), (60.0, 2.0)] {
        let frame = ground_frame(&world, latitude, 20.0).unwrap();
        assert_relative_eq!(stretch / half_meridian, frame.east[0], max_relative = 1e-6);
        assert_relative_eq!(-1.0 / half_meridian, frame.north[1], max_relative = 1e-6);
        assert_abs_diff_eq!(0.0, frame.east[1]);
        assert_abs_diff_eq!(0.0, frame.north[0]);
    }
    assert_eq!(None, ground_frame(&world, 90.0, 20.0));
    assert_eq!(None, ground_frame(&world, -90.0, 20.0));
}

// Around a pole, north points at the pole from wherever the place is, and a
// conformal projection keeps east square to it and as long.
#[test]
fn a_polar_ground_frame_points_north_at_the_pole() {
    let world = mapping(crs::north_polar_stereographic("test:north-polar"));
    let pole = world.world_from_lat_lng(&ll(90.0, 0.0));
    for longitude in [-135.0, -45.0, 0.0, 60.0, 170.0] {
        let place = world.world_from_lat_lng(&ll(75.0, longitude));
        let frame = ground_frame(&world, 75.0, longitude).unwrap();
        let toward_pole = [pole.x - place.x, pole.y - place.y];
        let [north, east] = [frame.north, frame.east];
        let cross = north[0] * toward_pole[1] - north[1] * toward_pole[0];
        let along = north[0] * toward_pole[0] + north[1] * toward_pole[1];
        assert!(along > 0.0, "{longitude}");
        assert_abs_diff_eq!(
            0.0,
            cross / (north[0].hypot(north[1]) * toward_pole[0].hypot(toward_pole[1])),
            epsilon = 1e-6
        );
        assert_abs_diff_eq!(
            0.0,
            east[0] * north[0] + east[1] * north[1],
            epsilon = 1e-6 * north[0].hypot(north[1]).powi(2)
        );
        assert_relative_eq!(east[0].hypot(east[1]), north[0].hypot(north[1]), max_relative = 1e-6);
        // East is a quarter turn clockwise from north on the map, with y down.
        assert!(north[0] * east[1] - north[1] * east[0] > 0.0, "{longitude}");
    }
    // At the exact pole, polar stereographic is smooth: ground_frames falls back
    // to a right-handed, grid-aligned metric frame matching the polar scale.
    let pole_frame = ground_frame(&world, 90.0, 0.0).unwrap();
    let near_pole = ground_frame(&world, 89.99, 0.0).unwrap();
    let near_scale = near_pole.north[0].hypot(near_pole.north[1]);
    assert_relative_eq!(near_scale, pole_frame.east[0], max_relative = 1e-4);
    assert_relative_eq!(-near_scale, pole_frame.north[1], max_relative = 1e-4);
    assert_eq!([0.0, 0.0], [pole_frame.east[1], pole_frame.north[0]]);
}

// On a plane, a meter spans the same in every direction: one over the
// world's width in meters.
#[test]
fn a_planar_ground_frame_measures_in_crs_meters() {
    let mut floor = crs("test:floor-frame", |p| p, |p| p, [0.0, 200.0], 200.0);
    floor.meters_per_unit = 0.3048;
    floor.distance_metric = DistanceMetric::Planar;
    let floor = mapping(floor);
    let per_meter = 1.0 / (200.0 * 0.3048);
    let frame = ground_frame(&floor, 50.0, 30.0).unwrap();
    assert_relative_eq!(per_meter, frame.east[0], max_relative = 1e-9);
    assert_relative_eq!(-per_meter, frame.north[1], max_relative = 1e-9);
}

// A place where the projection has no location of its own has no frame.
#[test]
fn a_place_without_a_location_has_no_ground_frame() {
    let world = mapping(crs::disc("test:disc-frame"));
    let mut frames = [Some(GroundFrame { east: [1.0, 0.0], north: [0.0, -1.0] })];
    world.ground_frames(&[[0.99, 0.99]], &mut frames);
    assert_eq!([None], frames);
}

// A tile's frames are the world's in the tile's units.
#[test]
fn tile_ground_frames_are_in_the_tiles_units() {
    let mercator = WorldMapping::default();
    let tile = CanonicalTileID::new(3, 4, 2);
    let point = [4096i16, 2048];
    let place = [(4.0 + 0.5) / 8.0, (2.0 + 0.25) / 8.0];
    let mut world = [None];
    mercator.ground_frames(&[place], &mut world);
    let world = world[0].unwrap();
    let tile_frame = mercator.tile_ground_frames(&tile, &[point])[0].unwrap();
    assert_relative_eq!(world.east[0] * 8.0 * 8192.0, tile_frame.east[0], max_relative = 1e-12);
    assert_relative_eq!(world.north[1] * 8.0 * 8192.0, tile_frame.north[1], max_relative = 1e-12);

    let single = mercator.tile_ground_frame(&tile, [4096.0, 2048.0]).unwrap();
    assert_relative_eq!(tile_frame.east[0], single.east[0], max_relative = 1e-12);
    assert_relative_eq!(tile_frame.north[1], single.north[1], max_relative = 1e-12);

    // High zoom levels do not shift-overflow.
    let deep = CanonicalTileID::new(32, 0, 0);
    assert!(mercator.tile_ground_frame(&deep, [0.0, 0.0]).is_some());
}
