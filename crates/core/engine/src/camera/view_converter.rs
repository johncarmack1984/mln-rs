use std::sync::Arc;

use mln_style::crs::{CrsLatLng, NorthDirection};
use mln_style::error::Error;
use mln_style::geo::{LatLng, WrapMode};
use mln_style::geometry::Point;

use crate::camera::transform::lowest_ground;
use crate::camera::view::ViewParams;
use crate::camera::{Camera, Elevation, MapView, View};
use crate::geo::ScreenCoordinate;
use crate::map::map::Map;

/// Where a location lands on a view's screen
/// ([`ViewConverter::pixel_for_lat_lng`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProjectedLocation {
    /// Where the location draws, in logical pixels from the view's top-left
    /// corner. Behind the camera, where nothing draws, it is the location's
    /// mirror image through the camera. It can be infinite or NaN where
    /// `camera_distance` is zero.
    pub point: ScreenCoordinate,
    /// How far in front of the camera's eye plane the location lies, over
    /// the camera's distance to its center: 1 at the center, and zero or less
    /// behind the camera.
    pub camera_distance: f64,
    /// Whether the globe hides the location from the camera.
    pub occluded: bool,
}

impl ProjectedLocation {
    /// The point, where the location has one on screen: `None` behind the
    /// camera and where the globe hides it. The point can lie outside the
    /// view's bounds.
    #[must_use]
    pub fn screen_point(&self) -> Option<ScreenCoordinate> {
        (self.camera_distance > 0.0 && !self.occluded).then_some(self.point)
    }

    /// The unit vector on screen from `anchor` toward the location, which
    /// turns continuously as the location passes behind the camera. `None`
    /// where the location draws at `anchor` or lies in the camera's eye
    /// plane.
    #[must_use]
    pub fn direction_from(&self, anchor: &ScreenCoordinate) -> Option<Point<f64>> {
        let side = if self.camera_distance > 0.0 {
            1.0
        } else if self.camera_distance < 0.0 {
            -1.0
        } else {
            return None;
        };
        let (x, y) = (side * (self.point.x - anchor.x), side * (self.point.y - anchor.y));
        let length = x.hypot(y);
        (length.is_finite() && length > 0.0).then(|| Point::new(x / length, y / length))
    }
}

/// Converts between geographic coordinates and screen points for one camera and
/// size, without a map: on the ground a renderer drew of a terrain
/// ([`with_ground`](Self::with_ground)), or else on the flat map. It holds only
/// a view and the ground, so it can move to another thread.
#[derive(Clone)]
pub struct ViewConverter {
    view: View,
    ground: Option<Arc<dyn Elevation>>,
}

const _: () = {
    const fn sendable<T: Send + Sync>() {}
    sendable::<ViewConverter>();
};

impl ViewConverter {
    /// A converter for the map's camera, on the ground it draws
    /// ([`Map::ground`]), as the map converts.
    #[must_use]
    pub fn new(map: &Map) -> Self {
        Self::from_engine_view(map.transform_state().view().clone()).with_ground(map.ground())
    }

    pub(crate) fn from_engine_view(view: View) -> Self {
        ViewConverter { view, ground: None }
    }

    /// A converter for one view of a map, from a [`MapSnapshot`] or a
    /// rendered frame, on the flat map. `Err`: as [`MapView::to_state`].
    ///
    /// [`MapSnapshot`]: crate::map::MapSnapshot
    pub fn from_view(view: &MapView) -> Result<Self, Error> {
        Ok(Self::from_engine_view(view.to_state()?.view().clone()))
    }

    /// The converter on `ground`, the ground a renderer drew of a terrain
    /// ([`Map::ground`]), or on the flat map for `None` or when `ground` was
    /// drawn in a different world mapping. The view's near and far planes fit
    /// that ground as the map's do, which the line of sight to the ground lies
    /// between.
    #[must_use]
    pub fn with_ground(mut self, ground: Option<Arc<dyn Elevation>>) -> Self {
        self.ground = ground.filter(|ground| ground.world() == *self.view.world());
        self.fit_planes();
        self
    }

    /// Fits the view's near and far planes to the ground under the center,
    /// or to the flat map without ground.
    fn fit_planes(&mut self) {
        let lowest = self.ground.as_deref().map(|ground| lowest_ground(&self.view, ground));
        if lowest.is_none_or(f64::is_finite) && lowest != self.view.terrain_min_elevation() {
            let mut params: ViewParams = self.view.params().clone();
            params.terrain_min_elevation = lowest;
            self.view = View::new(params);
        }
    }

    /// Where `lat_lng` lands on screen, in the copy of the world nearest the
    /// camera's center: standing on the projection's ground, or at sea
    /// level on the flat map ([`Map::pixel_for_lat_lng`]).
    #[must_use]
    pub fn pixel_for_lat_lng(&self, lat_lng: &LatLng) -> ProjectedLocation {
        pixel_for_lat_lng(&self.view, self.ground.as_deref(), lat_lng)
    }

    /// The height the projection's ground was drawn at, at `lat_lng`, in
    /// meters with the terrain's exaggeration
    /// (`View::drawn_height_at`).
    /// `None` on the flat map, and where no ground was drawn.
    #[must_use]
    pub fn elevation(&self, lat_lng: &LatLng) -> Option<f64> {
        self.view.drawn_height_at(lat_lng, &**self.ground.as_ref()?)
    }

    /// How many meters a pixel spans at `lat_lng`, at the camera's zoom,
    /// whatever its pitch, as [`View::meters_per_pixel_at`] measures them: in
    /// a registered projection, along the screen's x axis.
    #[must_use]
    pub fn meters_per_pixel_at(&self, lat_lng: &LatLng) -> f64 {
        self.view.meters_per_pixel_at(lat_lng)
    }

    /// Whether the view's projection represents geographic coordinates with a
    /// meaningful North direction ([`View::is_geographic`]).
    #[must_use]
    pub fn is_geographic(&self) -> bool {
        self.view.is_geographic()
    }

    /// Where true geographic North points on screen at the camera's center,
    /// ignoring pitch perspective ([`View::north_direction`]).
    #[must_use]
    pub fn north_direction(&self) -> NorthDirection {
        self.view.north_direction()
    }

    /// Where true geographic North points on screen at `lat_lng`, ignoring
    /// pitch perspective ([`View::north_direction_at`]).
    #[must_use]
    pub fn north_direction_at(&self, lat_lng: &LatLng) -> NorthDirection {
        self.view.north_direction_at(lat_lng)
    }

    /// Where true geographic North points on screen at `pixel`, ignoring pitch
    /// perspective. Returns [`NorthDirection::Unavailable`] when the pixel is
    /// invalid, outside a registered projection's domain, or on a
    /// non-geographic projection.
    #[must_use]
    pub fn north_direction_at_pixel(&self, pixel: &ScreenCoordinate) -> NorthDirection {
        let view = &self.view;
        if !view.is_geographic() {
            return NorthDirection::Unavailable;
        }
        if !view.is_globe() {
            if view.size().is_empty() {
                return NorthDirection::Unavailable;
            }
            if !pixel.x.is_finite() || !pixel.y.is_finite() {
                return NorthDirection::Unavailable;
            }
            let world_pt =
                if let Some(hit) = self.ground.as_deref().and_then(|ground| view.ground_at_pixel(pixel, ground)) {
                    Point::new(hit.world.x, hit.world.y)
                } else {
                    let altitude = if self.ground.is_some() { view.center_altitude() } else { 0.0 };
                    view.screen_coordinate_to_world_at(pixel, altitude)
                };
            let mut coords = [CrsLatLng::INVALID];
            view.world().own_lat_lngs_from_world(&[[world_pt.x, world_pt.y]], &mut coords);
            if !coords[0].is_finite() {
                return NorthDirection::Unavailable;
            }
            let Ok(lat_lng) = LatLng::with_mode(coords[0].latitude, coords[0].longitude, WrapMode::Unwrapped) else {
                return NorthDirection::Unavailable;
            };
            return view.north_direction_at(&lat_lng);
        }
        let Ok(lat_lng) = self.lat_lng_for_pixel(pixel, WrapMode::Unwrapped) else {
            return NorthDirection::Unavailable;
        };
        view.north_direction_at(&lat_lng)
    }

    /// Returns the `CameraOptions::bearing` value in `(-180, 180]` that aligns
    /// geographic `heading_deg` (clockwise from true North) with map-up at
    /// `lat_lng` ([`View::bearing_for_heading_at`]).
    #[must_use]
    pub fn bearing_for_heading_at(&self, lat_lng: &LatLng, heading_deg: f64) -> Option<f64> {
        self.view.bearing_for_heading_at(lat_lng, heading_deg)
    }

    /// Whether the globe hides `lat_lng`, standing on the projection's
    /// ground, from the camera; a Mercator view hides nothing.
    #[must_use]
    pub fn is_location_occluded(&self, lat_lng: &LatLng) -> bool {
        self.pixel_for_lat_lng(lat_lng).occluded
    }

    /// The location under `pixel`: on the projection's ground, or on the
    /// flat map ([`Map::lat_lng_for_pixel`]). Fails with
    /// [`ErrorKind::InvalidArgument`](mln_style::error::ErrorKind) for a NaN or
    /// infinite pixel.
    pub fn lat_lng_for_pixel(&self, pixel: &ScreenCoordinate, wrap_mode: WrapMode) -> Result<LatLng, Error> {
        lat_lng_for_pixel(&self.view, self.ground.as_deref(), pixel, wrap_mode)
    }

    /// The place of `lat_lng` in the view's world square (`[0, 1] × [0, 1]`
    /// for tile `0/0/0`, y down), the coordinate space of
    /// [`FrameTransform::matrix`](crate::camera::FrameTransform::matrix) and
    /// [`FreeCameraOptions::position`](crate::camera::FreeCameraOptions::position).
    /// Returns `NaN` components where the projection has no place for `lat_lng`.
    #[must_use]
    pub fn world_for_lat_lng(&self, lat_lng: &LatLng) -> Point<f64> {
        self.view.world().world_from_lat_lng(lat_lng)
    }

    /// Batched [`world_for_lat_lng`](Self::world_for_lat_lng) over `lat_lngs`.
    #[must_use]
    pub fn world_points_for_lat_lngs(&self, lat_lngs: &[LatLng]) -> Vec<Point<f64>> {
        let coords: Vec<CrsLatLng> = lat_lngs.iter().copied().map(CrsLatLng::from).collect();
        let mut world = vec![[f64::NAN; 2]; coords.len()];
        self.view.world().world_from_lat_lngs(&coords, &mut world);
        world.into_iter().map(|[x, y]| Point::new(x, y)).collect()
    }

    /// The location of a point in the view's world square (`[0, 1] × [0, 1]`
    /// for tile `0/0/0`, y down), in the world copy `wrap_mode` asks for where
    /// the world wraps. Fails with
    /// [`ErrorKind::InvalidArgument`](mln_style::error::ErrorKind) for a NaN or
    /// infinite point, or where the projection has no location.
    pub fn lat_lng_for_world(&self, point: &Point<f64>, wrap_mode: WrapMode) -> Result<LatLng, Error> {
        if !point.x.is_finite() || !point.y.is_finite() {
            return Err(Error::invalid_argument("world point coordinates must be finite"));
        }
        let world = self.view.world();
        let mut coords = [CrsLatLng::INVALID];
        world.own_lat_lngs_from_world(&[[point.x, point.y]], &mut coords);
        if !coords[0].is_finite() {
            return Err(Error::invalid_argument(format!(
                "the projection \"{}\" has no location at the world position {}, {}",
                world.name(),
                mln_wire::json::DisplayF64(point.x),
                mln_wire::json::DisplayF64(point.y)
            )));
        }
        let lat_lng = LatLng::with_mode(coords[0].latitude, coords[0].longitude, WrapMode::Unwrapped)?;
        Ok(if wrap_mode == WrapMode::Wrapped { world.wrap(lat_lng) } else { lat_lng })
    }

    /// Batched [`lat_lng_for_world`](Self::lat_lng_for_world) over `points`.
    pub fn lat_lngs_for_world_points(&self, points: &[Point<f64>], wrap_mode: WrapMode) -> Result<Vec<LatLng>, Error> {
        let mut raw = Vec::with_capacity(points.len());
        for point in points {
            if !point.x.is_finite() || !point.y.is_finite() {
                return Err(Error::invalid_argument("world point coordinates must be finite"));
            }
            raw.push([point.x, point.y]);
        }
        let world = self.view.world();
        let mut coords = vec![CrsLatLng::INVALID; raw.len()];
        world.own_lat_lngs_from_world(&raw, &mut coords);
        coords
            .into_iter()
            .zip(points)
            .map(|(coord, point)| {
                if !coord.is_finite() {
                    return Err(Error::invalid_argument(format!(
                        "the projection \"{}\" has no location at the world position {}, {}",
                        world.name(),
                        mln_wire::json::DisplayF64(point.x),
                        mln_wire::json::DisplayF64(point.y)
                    )));
                }
                let lat_lng = LatLng::with_mode(coord.latitude, coord.longitude, WrapMode::Unwrapped)?;
                Ok(if wrap_mode == WrapMode::Wrapped { world.wrap(lat_lng) } else { lat_lng })
            })
            .collect()
    }

    /// The `(center, zoom)` that fits the screen box from `a` to `b` (logical
    /// pixels, y down) into the visible area, its middle at the focal point,
    /// at the current bearing, pitch, and roll, over the projection's ground.
    /// Returns `None` when the box is degenerate or covers no visible ground
    /// (such as a box drawn in the sky or off the globe).
    #[must_use]
    pub fn camera_for_box(&self, a: ScreenCoordinate, b: ScreenCoordinate) -> Option<(LatLng, f64)> {
        crate::camera::fit::camera_for_box(&self.view, self.ground.as_deref(), a, b)
    }

    /// The camera, with its center in the copy of the world that it is in.
    #[must_use]
    pub fn camera(&self) -> Camera {
        self.view.camera()
    }
}

/// Where `lat_lng` lands on `view`'s screen (y down), in the copy of the world
/// nearest its center: standing on `ground`, the ground a renderer drew of a
/// terrain ([`View::drawn_height_at`]), or at sea level
/// without one.
pub(crate) fn pixel_for_lat_lng(view: &View, ground: Option<&dyn Elevation>, lat_lng: &LatLng) -> ProjectedLocation {
    let lat_lng = view.lat_lng_near_center(lat_lng);
    let height = ground.map_or(0.0, |g| view.drawn_height_at(&lat_lng, g).unwrap_or_else(|| view.center_altitude()));
    let (point, camera_distance) = view.lat_lng_to_screen_coordinate_and_depth_at(&lat_lng, height);
    ProjectedLocation { point, camera_distance, occluded: view.is_location_occluded_at(&lat_lng, height) }
}

/// The location under `pixel` (y down) in `view`: on `ground`
/// ([`View::ground_at_pixel`]), or at sea level without one.
/// Fails as [`View::screen_coordinate_to_lat_lng_at`].
pub(crate) fn lat_lng_for_pixel(
    view: &View,
    ground: Option<&dyn Elevation>,
    pixel: &ScreenCoordinate,
    wrap_mode: WrapMode,
) -> Result<LatLng, Error> {
    if let Some(hit) = ground.and_then(|g| view.ground_at_pixel(pixel, g)) {
        return Ok(hit.location(view.world(), wrap_mode));
    }
    view.screen_coordinate_to_lat_lng_at(pixel, if ground.is_some() { view.center_altitude() } else { 0.0 }, wrap_mode)
}
