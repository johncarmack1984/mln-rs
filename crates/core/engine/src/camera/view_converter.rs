use std::sync::Arc;

use mln_style::crs::{CrsLatLng, NorthDirection};
use mln_style::error::Error;
use mln_style::geo::{LatLng, WrapMode};
use mln_style::geometry::Point;

use crate::camera::transform::{TerrainGround, Transform, lowest_ground};
use crate::camera::{Camera, CameraOptions, Elevation, MapView, TransformState, View};
use crate::geo::ScreenCoordinate;
use crate::map::map::Map;

/// Converts between geographic coordinates and screen points for one camera and
/// size, without a map: on the ground a renderer drew of a terrain
/// ([`with_ground`](Self::with_ground)), or else on the flat map. It holds only
/// a transform state and the ground, so it can move to another thread.
pub struct ViewConverter {
    state: TransformState,
    ground: Option<Arc<dyn Elevation>>,
}

const _: () = {
    const fn sendable<T: Send>() {}
    sendable::<ViewConverter>();
};

impl ViewConverter {
    /// A converter for the map's camera, on the ground it draws
    /// ([`Map::ground`]), as the map converts.
    #[must_use]
    pub fn new(map: &Map) -> Self {
        Self::from_state(map.transform_state().clone()).with_ground(map.ground())
    }

    pub(crate) fn from_state(state: TransformState) -> Self {
        ViewConverter { state, ground: None }
    }

    /// A converter for one view of a map, from a [`MapSnapshot`] or a
    /// rendered frame, on the flat map. `Err`: as [`MapView::to_state`].
    ///
    /// [`MapSnapshot`]: crate::map::MapSnapshot
    pub fn from_view(view: &MapView) -> Result<Self, Error> {
        Ok(Self::from_state(view.to_state()?))
    }

    /// The converter on `ground`, the ground a renderer drew of a terrain
    /// ([`Map::ground`]), or on the flat map for `None` or when `ground` was
    /// drawn in a different world mapping. The view's near and far planes fit
    /// that ground as the map's do, which the line of sight to the ground lies
    /// between.
    #[must_use]
    pub fn with_ground(mut self, ground: Option<Arc<dyn Elevation>>) -> Self {
        self.ground = ground.filter(|ground| ground.world() == *self.state.view().world());
        self.fit_planes();
        self
    }

    /// Fits the view's near and far planes to the ground under the center,
    /// or to the flat map without ground.
    fn fit_planes(&mut self) {
        let lowest = self.ground.as_deref().map(|ground| lowest_ground(self.state.view(), ground));
        if lowest != self.state.view().terrain_min_elevation() {
            self.state.set_terrain_min_elevation(lowest);
        }
    }

    /// The screen point of `lat_lng`, in the copy of the world nearest the
    /// camera's center: standing on the projection's ground, or at sea
    /// level on the flat map ([`Map::pixel_for_lat_lng`]).
    #[must_use]
    pub fn pixel_for_lat_lng(&self, lat_lng: &LatLng) -> ScreenCoordinate {
        pixel_for_lat_lng(self.state.view(), self.ground.as_deref(), lat_lng)
    }

    /// The height the projection's ground was drawn at, at `lat_lng`, in
    /// meters with the terrain's exaggeration
    /// (`View::drawn_height_at`).
    /// `None` on the flat map, and where no ground was drawn.
    #[must_use]
    pub fn elevation(&self, lat_lng: &LatLng) -> Option<f64> {
        self.state.view().drawn_height_at(lat_lng, &**self.ground.as_ref()?)
    }

    /// How many meters a pixel spans at `lat_lng`, at the camera's zoom,
    /// whatever its pitch, as [`View::meters_per_pixel_at`] measures them: in
    /// a registered projection, along the screen's x axis.
    #[must_use]
    pub fn meters_per_pixel_at(&self, lat_lng: &LatLng) -> f64 {
        self.state.view().meters_per_pixel_at(lat_lng)
    }

    /// Whether the view's projection represents geographic coordinates with a
    /// meaningful North direction ([`View::is_geographic`]).
    #[must_use]
    pub fn is_geographic(&self) -> bool {
        self.state.view().is_geographic()
    }

    /// Where true geographic North points on screen at the camera's center,
    /// ignoring pitch perspective ([`View::north_direction`]).
    #[must_use]
    pub fn north_direction(&self) -> NorthDirection {
        self.state.view().north_direction()
    }

    /// Where true geographic North points on screen at `lat_lng`, ignoring
    /// pitch perspective ([`View::north_direction_at`]).
    #[must_use]
    pub fn north_direction_at(&self, lat_lng: &LatLng) -> NorthDirection {
        self.state.view().north_direction_at(lat_lng)
    }

    /// Where true geographic North points on screen at `pixel`, ignoring pitch
    /// perspective. Returns [`NorthDirection::Unavailable`] when the pixel is
    /// invalid, outside a registered projection's domain, or on a
    /// non-geographic projection.
    #[must_use]
    pub fn north_direction_at_pixel(&self, pixel: &ScreenCoordinate) -> NorthDirection {
        let view = self.state.view();
        if !view.is_geographic() {
            return NorthDirection::Unavailable;
        }
        if !view.is_globe() && !view.world().is_mercator() {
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
                    view.world_at_pixel(pixel, altitude)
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
        self.state.view().bearing_for_heading_at(lat_lng, heading_deg)
    }

    /// Whether the globe hides `lat_lng` from the camera; a Mercator view
    /// hides nothing.
    #[must_use]
    pub fn is_location_occluded(&self, lat_lng: &LatLng) -> bool {
        self.state.view().is_location_occluded(lat_lng)
    }

    /// The location under `pixel`: on the projection's ground, or on the
    /// flat map ([`Map::lat_lng_for_pixel`]). Fails with
    /// [`ErrorKind::InvalidArgument`](mln_style::error::ErrorKind) for a NaN or
    /// infinite pixel.
    pub fn lat_lng_for_pixel(&self, pixel: &ScreenCoordinate, wrap_mode: WrapMode) -> Result<LatLng, Error> {
        lat_lng_for_pixel(self.state.view(), self.ground.as_deref(), pixel, wrap_mode)
    }

    /// The place of `lat_lng` in the view's world square (`[0, 1] × [0, 1]`
    /// for tile `0/0/0`, y down), the coordinate space of
    /// [`FrameTransform::matrix`](crate::camera::FrameTransform::matrix) and
    /// [`FreeCameraOptions::position`](crate::camera::FreeCameraOptions::position).
    /// Returns `NaN` components where the projection has no place for `lat_lng`.
    #[must_use]
    pub fn world_for_lat_lng(&self, lat_lng: &LatLng) -> Point<f64> {
        self.state.view().world().world_from_lat_lng(lat_lng)
    }

    /// Batched [`world_for_lat_lng`](Self::world_for_lat_lng) over `lat_lngs`.
    #[must_use]
    pub fn world_points_for_lat_lngs(&self, lat_lngs: &[LatLng]) -> Vec<Point<f64>> {
        let coords: Vec<CrsLatLng> = lat_lngs.iter().copied().map(CrsLatLng::from).collect();
        let mut world = vec![[f64::NAN; 2]; coords.len()];
        self.state.view().world().world_from_lat_lngs(&coords, &mut world);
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
        let world = self.state.view().world();
        let mut coords = [CrsLatLng::INVALID];
        world.own_lat_lngs_from_world(&[[point.x, point.y]], &mut coords);
        if !coords[0].is_finite() {
            return Err(Error::invalid_argument(format!(
                "the projection \"{}\" has no location at the world position {}, {}",
                world.name(),
                point.x,
                point.y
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
        let world = self.state.view().world();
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
                        point.x,
                        point.y
                    )));
                }
                let lat_lng = LatLng::with_mode(coord.latitude, coord.longitude, WrapMode::Unwrapped)?;
                Ok(if wrap_mode == WrapMode::Wrapped { world.wrap(lat_lng) } else { lat_lng })
            })
            .collect()
    }

    /// The `(center, zoom)` that fits the screen box from `a` to `b` (logical
    /// pixels, y down) into the padded viewport at the current bearing, pitch,
    /// and roll, over the projection's ground. Returns `None` when the box is
    /// degenerate or covers no visible ground (such as a box drawn in the sky
    /// or off the globe).
    #[must_use]
    pub fn camera_for_box(&self, a: ScreenCoordinate, b: ScreenCoordinate) -> Option<(LatLng, f64)> {
        crate::camera::fit::camera_for_box(self.state.view(), self.ground.as_deref(), a, b)
    }

    /// Moves the camera as a map's [`jump_to`](Map::jump_to) would, without
    /// its constraints. On the projection's ground, as on the map's, a move
    /// around an anchor holds the ground under it, and the eye stays above
    /// the ground; the center keeps the altitude it is given. The ground
    /// stays: where the camera now sees ground it doesn't hold, it converts
    /// as where the line of sight meets none.
    pub fn set_camera(&mut self, camera: &CameraOptions) {
        let mut transform = self.transform();
        let terrain = self.ground.clone().map(|ground| TerrainGround { elevation: Some(ground), clamped: false });
        transform.set_terrain(terrain);
        transform.jump_to(camera);
        self.state = transform.state().clone();
        self.fit_planes();
    }

    /// The camera, with its center in the copy of the world that it is in.
    #[must_use]
    pub fn camera(&self) -> Camera {
        self.state.view().camera()
    }

    /// A transform over a copy of the state, to move its camera as a map
    /// would.
    fn transform(&self) -> Transform {
        Transform::from_state(self.state.clone())
    }
}

/// The screen point (y down) of `lat_lng` in `view`, in the copy of the world
/// nearest its center: standing on `ground`, the ground a renderer drew of a
/// terrain ([`View::drawn_height_at`]), or at sea level
/// without one.
pub(crate) fn pixel_for_lat_lng(view: &View, ground: Option<&dyn Elevation>, lat_lng: &LatLng) -> ScreenCoordinate {
    let lat_lng = view.lat_lng_near_center(lat_lng);
    let height = ground.map_or(0.0, |g| view.drawn_height_at(&lat_lng, g).unwrap_or_else(|| view.center_altitude()));
    view.pixel_at(&lat_lng, height)
}

/// The location under `pixel` (y down) in `view`: on `ground`
/// ([`View::ground_at_pixel`]), or at sea level without one.
/// Fails as [`View::location_at_pixel`].
pub(crate) fn lat_lng_for_pixel(
    view: &View,
    ground: Option<&dyn Elevation>,
    pixel: &ScreenCoordinate,
    wrap_mode: WrapMode,
) -> Result<LatLng, Error> {
    if let Some(hit) = ground.and_then(|g| view.ground_at_pixel(pixel, g)) {
        return Ok(hit.location(view.world(), wrap_mode));
    }
    view.location_at_pixel(pixel, if ground.is_some() { view.center_altitude() } else { 0.0 }, wrap_mode)
}
