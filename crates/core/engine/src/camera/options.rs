//! The options of the camera commands that the core map takes as separate
//! calls: fitting an area, the viewport and the tile settings.

use geo_types::Geometry;
use mln_style::error::Error;
use mln_style::geo::{LatLng, LatLngBounds};
use mln_style::geometry::for_each_point;

use crate::camera::{
    AnimationOptions, CameraCommandId, CameraFitOptions, CameraOptions, CameraProjection, CameraUpdate,
    CameraUpdateMode, NorthOrientation,
};
use crate::geo::EdgeInsets;

/// An area for a camera to fit in the map's view.
#[derive(Clone, Debug, PartialEq)]
pub enum CameraFitArea {
    Bounds(LatLngBounds),
    /// At least one coordinate.
    Coordinates(Vec<LatLng>),
    /// A geometry with at least one coordinate, whose points are longitude
    /// `x` and latitude `y`.
    Geometry(Geometry<f64>),
}

/// Moves the camera to fit an area: [`CameraUpdate`]'s counterpart for
/// [`Map::fit_camera`](crate::Map::fit_camera).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CameraFitUpdate {
    pub mode: CameraUpdateMode,
    pub fit: CameraFitOptions,
    pub animation: AnimationOptions,
}

/// What a change of the viewport's padding keeps in place.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum PaddingKeep {
    /// The center's location, which moves with the focal point: what the
    /// camera looks at stays in the middle of what the user can see, as when
    /// a keyboard or a sheet opens.
    #[default]
    Center,
    /// The picture at the new focal point: the location drawn there, over
    /// terrain that clamps the center the ground drawn there, becomes the
    /// center and stays where it is on screen, as when a panel slides over a
    /// place the user is looking at. An unpitched flat map keeps what it
    /// draws at the center's height in place too; what draws above or below
    /// it, and the rest of the picture in a pitched view or on the globe,
    /// shifts with the perspective. Where the new focal point shows no
    /// location, as in the sky of a pitched view or in the space around the
    /// globe, and while an animation moves the center along its own path, as
    /// a flight does, the center stays where it is.
    Picture,
}

/// How the map orients and projects its view. A setting that is `None`
/// keeps its value.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ViewportOptions {
    /// As [`Viewport::padding`](crate::camera::Viewport::padding).
    pub padding: Option<EdgeInsets>,
    /// What a change of `padding` keeps in place. Read only when `padding` is
    /// set.
    pub padding_keep: PaddingKeep,
    pub north_orientation: Option<NorthOrientation>,
    pub frustum_offset: Option<EdgeInsets>,
    /// As [`Viewport::center_clamped_to_ground`](crate::camera::Viewport::center_clamped_to_ground).
    pub center_clamped_to_ground: Option<bool>,
    /// As [`Viewport::camera_projection`](crate::camera::Viewport::camera_projection).
    pub camera_projection: Option<CameraProjection>,
}

/// How the map picks the tiles to load, as its snapshot's
/// [`TileSettings`](crate::map::TileSettings) report it. A setting that is
/// `None` keeps its value.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TileOptions {
    pub prefetch_zoom_delta: Option<u8>,
    pub lod_zoom_tolerance: Option<f64>,
    pub lod_zoom_shift: Option<f64>,
}

/// The camera that fits `area` in `map`'s view. Fails with
/// [`ErrorKind::InvalidArgument`](mln_style::error::ErrorKind) for an empty area,
/// for a focus or a margin that isn't valid, and for a margin that leaves
/// the focal point outside the frame, as [`CameraFitOptions`] describes.
pub fn camera_for(
    map: &crate::map::Map,
    area: &CameraFitArea,
    options: &CameraFitOptions,
) -> Result<CameraOptions, Error> {
    match area {
        CameraFitArea::Bounds(bounds) => map.camera_for_lat_lng_bounds(bounds, options),
        CameraFitArea::Coordinates(coordinates) if coordinates.is_empty() => {
            Err(Error::invalid_argument("coordinates must not be empty"))
        }
        CameraFitArea::Coordinates(coordinates) => map.camera_for_lat_lngs(coordinates, options),
        CameraFitArea::Geometry(geometry) => {
            let mut empty = true;
            for_each_point(geometry, &mut |_| empty = false);
            if empty {
                return Err(Error::invalid_argument("geometry must contain at least one coordinate"));
            }
            map.camera_for_geometry(geometry, options)
        }
    }
}

/// Moves `map`'s camera to the one that fits `area`.
pub(crate) fn fit_camera_on(
    map: &mut crate::map::Map,
    area: &CameraFitArea,
    update: &CameraFitUpdate,
) -> Result<CameraCommandId, Error> {
    let CameraFitUpdate { mode, fit, animation } = *update;
    let mut camera = camera_for(map, area, &fit)?;
    // A fit leaves running changes of the fields it keeps alone.
    if fit.focus.is_none() {
        camera.focus = None;
    }
    if fit.bearing.is_none() {
        camera.bearing = None;
    }
    if fit.pitch.is_none() {
        camera.pitch = None;
    }
    Ok(map.update_camera(&CameraUpdate { mode, camera, animation, ..CameraUpdate::default() }))
}

/// Applies `options` to `map`'s viewport, leaving `None` fields unchanged.
#[doc(hidden)]
pub fn set_viewport(map: &mut crate::map::Map, options: &ViewportOptions) {
    let mut viewport = map.snapshot().view.viewport;
    viewport.padding = options.padding.unwrap_or(viewport.padding);
    viewport.north_orientation = options.north_orientation.unwrap_or(viewport.north_orientation);
    viewport.frustum_offset = options.frustum_offset.unwrap_or(viewport.frustum_offset);
    viewport.center_clamped_to_ground = options.center_clamped_to_ground.unwrap_or(viewport.center_clamped_to_ground);
    viewport.camera_projection = options.camera_projection.unwrap_or(viewport.camera_projection);
    map.set_viewport_keeping(&viewport, options.padding_keep);
}

/// Applies `options` to `map`'s tile settings, leaving `None` fields unchanged.
#[doc(hidden)]
pub fn set_tile_options(map: &mut crate::map::Map, options: &TileOptions) {
    let mut tile = map.snapshot().tile;
    tile.prefetch_zoom_delta = options.prefetch_zoom_delta.unwrap_or(tile.prefetch_zoom_delta);
    tile.lod_zoom_tolerance = options.lod_zoom_tolerance.unwrap_or(tile.lod_zoom_tolerance);
    tile.lod_zoom_shift = options.lod_zoom_shift.unwrap_or(tile.lod_zoom_shift);
    map.set_tile_settings(&tile);
}
