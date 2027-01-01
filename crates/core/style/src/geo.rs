//! Geographic coordinates: [`LatLng`] and [`LatLngBounds`].

// The constructors from a tile take the tile ID's fields
// (`LatLng::from_unwrapped_tile(z, x, y, wrap)` etc.), since the unwrapped
// tile ID is mln_engine's, which depends on this crate.

use crate::constants;
use crate::error::Error;
use crate::math::{clamp_f64, rad2deg, wrap};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WrapMode {
    Unwrapped,
    Wrapped,
}

#[derive(Clone, Copy, Debug, PartialEq, mln_wire::Wire)]
pub struct LatLng {
    lat: f64,
    lon: f64,
}

impl Default for LatLng {
    fn default() -> Self {
        LatLng { lat: 0.0, lon: 0.0 }
    }
}

fn lat_(z: u8, y: i64) -> f64 {
    let n = std::f64::consts::PI - 2.0 * std::f64::consts::PI * y as f64 / 2.0f64.powf(f64::from(z));
    rad2deg((0.5 * (n.exp() - (-n).exp())).atan())
}

fn lon_(z: u8, x: i64) -> f64 {
    x as f64 / 2.0f64.powf(f64::from(z)) * constants::DEGREES_MAX - constants::LONGITUDE_MAX
}

impl LatLng {
    /// `(0°, 0°)`.
    pub const ZERO: Self = Self { lat: 0.0, lon: 0.0 };

    /// Fails with [`ErrorKind::InvalidArgument`](crate::error::ErrorKind) for a NaN
    /// coordinate, a latitude outside -90 to 90, or an infinite longitude.
    pub fn new(lat: f64, lon: f64) -> Result<Self, Error> {
        Self::with_mode(lat, lon, WrapMode::Unwrapped)
    }

    pub fn with_mode(lat: f64, lon: f64, mode: WrapMode) -> Result<Self, Error> {
        if lat.is_nan() {
            return Err(Error::invalid_argument("latitude must not be NaN"));
        }
        if lon.is_nan() {
            return Err(Error::invalid_argument("longitude must not be NaN"));
        }
        if lat.abs() > 90.0 {
            return Err(Error::invalid_argument("latitude must be between -90 and 90"));
        }
        if !lon.is_finite() {
            return Err(Error::invalid_argument("longitude must not be infinite"));
        }
        let mut result = LatLng { lat, lon };
        if mode == WrapMode::Wrapped {
            result.wrap();
        }
        Ok(result)
    }

    /// The nearest valid location, as an `as` cast between number types
    /// saturates: a NaN coordinate becomes 0, a latitude past ±90 becomes ±90,
    /// and an infinite longitude becomes the largest finite one.
    #[must_use]
    pub fn saturating(lat: f64, lon: f64, mode: WrapMode) -> Self {
        let lat = if lat.is_nan() { 0.0 } else { lat.clamp(-90.0, 90.0) };
        let lon = if lon.is_nan() { 0.0 } else { lon.clamp(f64::MIN, f64::MAX) };
        let mut result = LatLng { lat, lon };
        if mode == WrapMode::Wrapped {
            result.wrap();
        }
        result
    }

    /// For construction from values that are valid by construction.
    pub(crate) const fn new_unchecked(lat: f64, lon: f64) -> Self {
        LatLng { lat, lon }
    }

    #[must_use]
    pub fn from_unwrapped_tile(z: u8, x: u32, y: u32, wrap: i16) -> Self {
        LatLng::new_unchecked(lat_(z, i64::from(y)), lon_(z, i64::from(x)) + f64::from(wrap) * constants::DEGREES_MAX)
    }

    #[must_use]
    pub fn latitude(&self) -> f64 {
        self.lat
    }

    #[must_use]
    pub fn longitude(&self) -> f64 {
        self.lon
    }

    #[must_use]
    pub fn wrapped(&self) -> LatLng {
        let mut r = *self;
        r.wrap();
        r
    }

    pub fn wrap(&mut self) {
        self.lon = wrap(self.lon, -constants::LONGITUDE_MAX, constants::LONGITUDE_MAX);
    }

    /// Moves the longitude by whole turns to within half a turn of `end`'s,
    /// so that the path from it to `end` is the shortest.
    pub fn unwrap_for_shortest_path(&mut self, end: &LatLng) {
        let delta = self.lon - end.lon;
        if delta.abs() > constants::LONGITUDE_MAX {
            self.lon = end.lon + wrap(delta, -constants::LONGITUDE_MAX, constants::LONGITUDE_MAX);
        }
    }
}

/// A location whose longitude also names a world copy: 200° is 160° W, one
/// copy east of the one from -180° to 180°.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UnwrappedLatLng(LatLng);

impl UnwrappedLatLng {
    /// Fails as [`LatLng::new`] does.
    pub fn new(lat: f64, lon: f64) -> Result<Self, Error> {
        LatLng::new(lat, lon).map(Self)
    }

    /// The nearest valid location, as [`LatLng::saturating`] gives it.
    #[must_use]
    pub fn saturating(lat: f64, lon: f64) -> Self {
        Self(LatLng::saturating(lat, lon, WrapMode::Unwrapped))
    }

    /// `lat_lng` in the world copy its longitude names.
    #[must_use]
    pub const fn as_given(lat_lng: LatLng) -> Self {
        Self(lat_lng)
    }

    #[must_use]
    pub fn latitude(&self) -> f64 {
        self.0.latitude()
    }

    #[must_use]
    pub fn longitude(&self) -> f64 {
        self.0.longitude()
    }

    /// The location in the world copy from -180° to 180°.
    #[must_use]
    pub fn wrapped(&self) -> LatLng {
        self.0.wrapped()
    }

    /// The location as a [`LatLng`] that keeps its world copy.
    #[must_use]
    pub fn unwrapped(&self) -> LatLng {
        self.0
    }

    /// Moves to the world copy within half a turn of `end`.
    pub fn unwrap_for_shortest_path(&mut self, end: &UnwrappedLatLng) {
        self.0.unwrap_for_shortest_path(&end.0);
    }
}

#[derive(Clone, Copy, Debug)]
pub struct LatLngBounds {
    sw: LatLng,
    ne: LatLng,
    bounded: bool,
}

impl LatLngBounds {
    const fn from_corners(sw: LatLng, ne: LatLng) -> Self {
        LatLngBounds { sw, ne, bounded: true }
    }

    /// Return a bounds covering the entire (unwrapped) world.
    #[must_use]
    pub fn world() -> Self {
        LatLngBounds::from_corners(LatLng::new_unchecked(-90.0, -180.0), LatLng::new_unchecked(90.0, 180.0))
    }

    /// Return the bounds consisting of the single point.
    #[must_use]
    pub fn singleton(a: LatLng) -> Self {
        LatLngBounds::from_corners(a, a)
    }

    /// Return the convex hull of two points; the smallest bounds that
    /// contains both.
    #[must_use]
    pub fn hull(a: LatLng, b: LatLng) -> Self {
        let mut bounds = LatLngBounds::from_corners(a, a);
        bounds.extend(&b);
        bounds
    }

    /// Return a bounds that may serve as the identity element for the
    /// extend operation.
    #[must_use]
    pub fn empty() -> Self {
        let mut bounds = Self::world();
        std::mem::swap(&mut bounds.sw, &mut bounds.ne);
        bounds
    }

    /// Construct an infinite bound, a bound for which the constrain method
    /// returns its input unmodified.
    ///
    /// Note: this is different than `LatLngBounds::world()` since arbitrary
    /// unwrapped coordinates are also inside the bounds.
    #[must_use]
    pub fn infinite() -> Self {
        LatLngBounds {
            sw: LatLng::new_unchecked(-90.0, -180.0),
            ne: LatLng::new_unchecked(90.0, 180.0),
            bounded: false,
        }
    }

    /// The exact boundaries of the tile `z/x/y`.
    #[must_use]
    pub fn from_canonical_tile(z: u8, x: u32, y: u32) -> Self {
        LatLngBounds::from_corners(
            LatLng::new_unchecked(lat_(z, i64::from(y) + 1), lon_(z, i64::from(x))),
            LatLng::new_unchecked(lat_(z, i64::from(y)), lon_(z, i64::from(x) + 1)),
        )
    }

    #[must_use]
    pub fn valid(&self) -> bool {
        (self.sw.latitude() <= self.ne.latitude()) && (self.sw.longitude() <= self.ne.longitude())
    }

    #[must_use]
    pub fn south(&self) -> f64 {
        self.sw.latitude()
    }
    #[must_use]
    pub fn west(&self) -> f64 {
        self.sw.longitude()
    }
    #[must_use]
    pub fn north(&self) -> f64 {
        self.ne.latitude()
    }
    #[must_use]
    pub fn east(&self) -> f64 {
        self.ne.longitude()
    }

    #[must_use]
    pub fn southwest(&self) -> LatLng {
        self.sw
    }
    #[must_use]
    pub fn northeast(&self) -> LatLng {
        self.ne
    }
    #[must_use]
    pub fn southeast(&self) -> LatLng {
        LatLng::new_unchecked(self.south(), self.east())
    }
    #[must_use]
    pub fn northwest(&self) -> LatLng {
        LatLng::new_unchecked(self.north(), self.west())
    }

    #[must_use]
    pub fn center(&self) -> LatLng {
        // The midpoint of two valid coordinates is valid: `midpoint` can't
        // overflow.
        LatLng::new_unchecked(
            f64::midpoint(self.sw.latitude(), self.ne.latitude()),
            f64::midpoint(self.sw.longitude(), self.ne.longitude()),
        )
    }

    /// The copy of `point`, whole turns east or west of it, nearest the
    /// bounds' center: the copy inside the bounds when one is. A point half
    /// a turn from the center takes the copy east of it, so the copy of a
    /// copy is the same. Bounds a full turn wide or wider hold every
    /// meridian, so they limit which world copy a point is in, and they
    /// return `point`, as infinite bounds do.
    #[must_use]
    pub fn nearest_copy(&self, point: &LatLng) -> UnwrappedLatLng {
        if !self.bounded || self.east() - self.west() >= constants::DEGREES_MAX {
            return UnwrappedLatLng::as_given(*point);
        }
        let turns = ((self.center().longitude() - point.longitude()) / constants::DEGREES_MAX + 0.5).floor();
        UnwrappedLatLng::saturating(point.latitude(), point.longitude() + turns * constants::DEGREES_MAX)
    }

    /// The location inside the bounds nearest `p`, east or west: its
    /// [nearest copy](Self::nearest_copy), clamped to the bounds. Infinite
    /// bounds return `p`.
    #[must_use]
    pub fn constrain(&self, p: &LatLng) -> LatLng {
        if !self.bounded {
            return *p;
        }

        let p = self.nearest_copy(p).unwrapped();
        let mut lat = p.latitude();
        let mut lng = p.longitude();

        if !self.contains_latitude(lat) {
            lat = clamp_f64(lat, self.south(), self.north());
        }

        if !self.contains_longitude(lng, WrapMode::Unwrapped) {
            lng = clamp_f64(lng, self.west(), self.east());
        }

        LatLng::new_unchecked(lat, lng)
    }

    pub fn extend(&mut self, point: &LatLng) {
        self.sw = LatLng::new_unchecked(
            f64::min(point.latitude(), self.sw.latitude()),
            f64::min(point.longitude(), self.sw.longitude()),
        );
        self.ne = LatLng::new_unchecked(
            f64::max(point.latitude(), self.ne.latitude()),
            f64::max(point.longitude(), self.ne.longitude()),
        );
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.sw.latitude() > self.ne.latitude() || self.sw.longitude() > self.ne.longitude()
    }

    #[must_use]
    pub fn crosses_antimeridian(&self) -> bool {
        self.sw.wrapped().longitude() > self.ne.wrapped().longitude()
    }

    /// Whether `point` lies between the bounds' edges, taking its longitude
    /// as given rather than as any of its copies whole turns east or west.
    #[must_use]
    pub fn contains(&self, point: &LatLng) -> bool {
        self.contains_with_mode(point, WrapMode::Unwrapped)
    }

    /// Whether `point` lies between the bounds' edges. With
    /// [`WrapMode::Wrapped`], a point is inside when any of its copies whole
    /// turns east or west is, so bounds a full turn wide or wider hold every
    /// longitude.
    #[must_use]
    pub fn contains_with_mode(&self, point: &LatLng, wrap: WrapMode) -> bool {
        self.contains_latitude(point.latitude()) && self.contains_longitude(point.longitude(), wrap)
    }

    fn contains_latitude(&self, latitude: f64) -> bool {
        latitude >= self.south() && latitude <= self.north()
    }

    fn contains_longitude(&self, longitude: f64, wrap: WrapMode) -> bool {
        if longitude >= self.west() && longitude <= self.east() {
            return true;
        }

        // Measure eastward from the west edge, keeping the bounds' full span.
        wrap == WrapMode::Wrapped
            && (longitude - self.west()).rem_euclid(constants::DEGREES_MAX) <= self.east() - self.west()
    }
}

impl Default for LatLngBounds {
    fn default() -> Self {
        Self::infinite()
    }
}

impl PartialEq for LatLngBounds {
    fn eq(&self, b: &LatLngBounds) -> bool {
        (!self.bounded && !b.bounded) || (self.bounded && b.bounded && self.sw == b.sw && self.ne == b.ne)
    }
}

#[cfg(test)]
mod tests {
    use approx::assert_abs_diff_eq;

    use super::*;
    use crate::constants::{LATITUDE_MAX, LONGITUDE_MAX};

    fn ll(lat: f64, lon: f64) -> LatLng {
        LatLng::new(lat, lon).unwrap()
    }

    /// The start moves by whole turns to within half a turn of the end, from
    /// longitudes just under a turn apart, whose difference rounds to a
    /// whole turn, or more than a turn apart.
    #[test]
    fn the_shortest_path_starts_within_half_a_turn_of_its_end() {
        for (start, end, unwrapped) in [
            (10.0, 20.0, 10.0),
            (170.0, -170.0, -190.0),
            (-170.0, 170.0, 190.0),
            (179.999_999_999_999_97, -180.0, -180.0),
            (-180.0, 180.0, 180.0),
            (-200.0, 200.0, 160.0),
            (900.0, 0.0, -180.0),
        ] {
            let mut lat_lng = ll(0.0, start);
            lat_lng.unwrap_for_shortest_path(&ll(0.0, end));
            assert_eq!(lat_lng.longitude(), unwrapped, "{start} to {end}");
        }
    }

    #[test]
    fn invalid_coordinates_fail_with_a_message() {
        for (lat, lon, message) in [
            (f64::NAN, 0.0, "latitude must not be NaN"),
            (0.0, f64::NAN, "longitude must not be NaN"),
            (91.0, 0.0, "latitude must be between -90 and 90"),
            (0.0, f64::INFINITY, "longitude must not be infinite"),
        ] {
            assert_eq!(LatLng::new(lat, lon), Err(Error::invalid_argument(message)), "{lat}, {lon}");
        }
        assert_eq!(ll(45.0, 190.0).longitude(), 190.0);
    }

    #[test]
    fn saturating_clamps_and_zeroes_what_new_rejects() {
        let lat_lng = LatLng::saturating(f64::NAN, f64::INFINITY, WrapMode::Unwrapped);
        assert_eq!((0.0, f64::MAX), (lat_lng.latitude(), lat_lng.longitude()));
        let lat_lng = LatLng::saturating(-100.0, f64::NAN, WrapMode::Unwrapped);
        assert_eq!((-90.0, 0.0), (lat_lng.latitude(), lat_lng.longitude()));
        assert_eq!(190.0 - 360.0, LatLng::saturating(0.0, 190.0, WrapMode::Wrapped).longitude());
    }

    #[test]
    fn wrapping_brings_a_longitude_within_180() {
        for (lon, wrapped) in
            [(-180.1, 179.9), (180.9, -179.1), (190.0, -170.0), (-360.5, -0.5), (360.5, 0.5), (360_000.5, 0.5)]
        {
            assert_abs_diff_eq!(ll(0.0, lon).wrapped().longitude(), wrapped, epsilon = 1e-9);
            assert_abs_diff_eq!(
                LatLng::with_mode(0.0, lon, WrapMode::Wrapped).unwrap().longitude(),
                wrapped,
                epsilon = 1e-9
            );
        }
    }

    #[test]
    fn a_tiles_corner_and_bounds() {
        for (z, x, y, wrap, lat, lon) in [
            (0, 0, 0, 0, LATITUDE_MAX, -LONGITUDE_MAX),
            (19, 0, 0, 0, LATITUDE_MAX, -LONGITUDE_MAX),
            (0, 0, 0, 1, LATITUDE_MAX, LONGITUDE_MAX),
            (0, 0, 0, -1, LATITUDE_MAX, -540.0),
        ] {
            let corner = LatLng::from_unwrapped_tile(z, x, y, wrap);
            assert_abs_diff_eq!(&[corner.latitude(), corner.longitude()][..], &[lat, lon][..], epsilon = 1e-9);
        }
        for ((z, x, y), west_south_east_north) in [
            ((0, 0, 0), [-LONGITUDE_MAX, -LATITUDE_MAX, LONGITUDE_MAX, LATITUDE_MAX]),
            ((1, 0, 1), [-LONGITUDE_MAX, -LATITUDE_MAX, 0.0, 0.0]),
            ((1, 1, 1), [0.0, -LATITUDE_MAX, LONGITUDE_MAX, 0.0]),
            ((1, 0, 0), [-LONGITUDE_MAX, 0.0, 0.0, LATITUDE_MAX]),
        ] {
            let bounds = LatLngBounds::from_canonical_tile(z, x, y);
            let edges = [bounds.west(), bounds.south(), bounds.east(), bounds.north()];
            assert_abs_diff_eq!(&edges[..], &west_south_east_north[..], epsilon = 1e-9);
        }
    }

    #[test]
    fn hull_spans_two_opposite_corners_in_either_order() {
        let (s, w, n, e) = (1.0, 2.0, 3.0, 4.0);
        for (a, b) in [(ll(s, w), ll(n, e)), (ll(n, e), ll(s, w)), (ll(s, e), ll(n, w)), (ll(n, w), ll(s, e))] {
            let bounds = LatLngBounds::hull(a, b);
            assert_eq!([bounds.south(), bounds.west(), bounds.north(), bounds.east()], [s, w, n, e], "{a:?}, {b:?}");
            assert_eq!(
                [bounds.southwest(), bounds.southeast(), bounds.northeast(), bounds.northwest(), bounds.center()],
                [ll(s, w), ll(s, e), ll(n, e), ll(n, w), ll(2.0, 3.0)]
            );
        }
        let singleton = LatLngBounds::singleton(ll(s, w));
        assert_eq!([singleton.south(), singleton.west(), singleton.north(), singleton.east()], [s, w, s, w]);
        let world = LatLngBounds::world();
        assert_eq!([world.south(), world.west(), world.north(), world.east()], [-90.0, -180.0, 90.0, 180.0]);
        assert!(LatLngBounds::empty().is_empty());
        assert!(!world.is_empty());
    }

    #[test]
    fn extending_empty_bounds_covers_the_points() {
        let mut b = LatLngBounds::empty();
        assert!(!b.valid());
        b.extend(&LatLng::new(10.0, 20.0).unwrap());
        b.extend(&LatLng::new(-10.0, -20.0).unwrap());
        assert!(b.valid());
        assert!(b.contains(&LatLng::new(0.0, 0.0).unwrap()));
        assert!(!b.contains(&LatLng::new(11.0, 0.0).unwrap()));
    }

    /// Unwrapped, bounds contain the points between their edges; wrapped,
    /// also the points a whole number of worlds away from them.
    #[test]
    fn contains_a_point_between_its_edges_or_wrapped_into_them() {
        let within_100 = LatLngBounds::hull(ll(50.0, -100.0), ll(-50.0, 100.0));
        let within_160 = LatLngBounds::hull(ll(50.0, -160.0), ll(-50.0, 160.0));
        let across_antimeridian = LatLngBounds::hull(ll(50.0, -200.0), ll(-50.0, -160.0));
        for (bounds, point, unwrapped, wrapped) in [
            (within_100, ll(0.0, -100.0), true, true),
            (within_100, ll(-50.0, 100.0), true, true),
            (within_100, ll(0.0, 170.0), false, false),
            (within_100, ll(0.0, 365.0), false, true),
            (within_160, ll(0.0, 170.0), false, false),
            (within_160, ll(0.0, -170.0), false, false),
            (across_antimeridian, ll(0.0, -170.0), true, true),
            (across_antimeridian, ll(0.0, 170.0), false, true),
            (across_antimeridian, ll(0.0, 190.0), false, true),
            (across_antimeridian, ll(0.0, 541.0), false, true),
        ] {
            assert_eq!(bounds.contains(&point), unwrapped, "{bounds:?} {point:?}");
            assert_eq!(bounds.contains_with_mode(&point, WrapMode::Wrapped), wrapped, "{bounds:?} {point:?} wrapped");
        }
    }

    #[test]
    fn wrapped_world_contains_all_longitudes() {
        let world = LatLngBounds::world();
        assert!(world.contains_with_mode(&ll(0.0, 20.0), WrapMode::Wrapped));
        assert!(world.contains_with_mode(&ll(0.0, 380.0), WrapMode::Wrapped));
        let wide = LatLngBounds::hull(ll(-5.0, 0.0), ll(5.0, 400.0));
        assert!(wide.contains_with_mode(&ll(0.0, -90.0), WrapMode::Wrapped));
        assert!(!wide.contains_with_mode(&ll(6.0, -90.0), WrapMode::Wrapped));
    }

    /// A longitude takes its copy nearest bounds narrower than a full turn,
    /// the one east of the center at half a turn, and the copy of that copy
    /// is itself. Bounds a full turn wide or wider keep the longitude.
    #[test]
    fn nearest_copy_is_the_one_nearest_the_center() {
        let narrow = LatLngBounds::hull(ll(-10.0, -10.0), ll(10.0, 10.0));
        let world = LatLngBounds::world();
        let wide = LatLngBounds::hull(ll(-10.0, -900.0), ll(10.0, 900.0));
        for (bounds, longitude, copy) in [
            (narrow, 0.0, 0.0),
            (narrow, 350.0, -10.0),
            (narrow, -190.0, 170.0),
            (narrow, 180.0, 180.0),
            (narrow, -180.0, 180.0),
            (narrow, 540.0, 180.0),
            (world, 200.0, 200.0),
            (wide, 380.0, 380.0),
        ] {
            let nearest = bounds.nearest_copy(&ll(5.0, longitude));
            assert_eq!(UnwrappedLatLng::new(5.0, copy).unwrap(), nearest, "{longitude} near {bounds:?}");
            assert_eq!(nearest, bounds.nearest_copy(&nearest.unwrapped()), "{longitude} again near {bounds:?}");
        }
    }

    /// Infinite bounds constrain nothing, yet contain only what the world
    /// does.
    #[test]
    fn infinite_bounds_contain_what_the_world_does() {
        let b = LatLngBounds::infinite();
        assert!(!b.contains(&LatLng::new(0.0, 200.0).unwrap()));
        assert_eq!(b.constrain(&ll(0.0, 200.0)), ll(0.0, 200.0));
        assert_eq!(LatLngBounds::infinite(), LatLngBounds::default());
        assert_ne!(LatLngBounds::infinite(), LatLngBounds::world());
    }
}
