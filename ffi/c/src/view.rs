//! `view.h`: conversions between geographic coordinates and screen points, and
//! location properties, in a map's current view or in one view of it.

use mln_engine::camera::{
    Camera, CameraProjection, LogicalExtent, MapView, NorthDirection, Pole, ViewConverter, ViewProjection, Viewport,
};
use mln_engine::geo::NorthOrientation;
use mln_style::StyleRegistry;
use mln_style::geo::WrapMode;
use mln_style::geometry::Point;
use mln_style::size::Size;
use mln_style::types::{ProjectionDefinition, ProjectionName};

use crate::error::Error;
use crate::generated::abi::KNOWN_VIEW_LOCATION_INFO_FIELDS;
use crate::generated::types::{
    MLN_CAMERA_PROJECTION_KIND_OBLIQUE, MLN_CAMERA_PROJECTION_KIND_PERSPECTIVE, MLN_NORTH_DIRECTION_ANGLE,
    MLN_NORTH_DIRECTION_AT_POLE, MLN_NORTH_DIRECTION_UNAVAILABLE, MLN_NORTH_ORIENTATION_DOWN,
    MLN_NORTH_ORIENTATION_LEFT, MLN_NORTH_ORIENTATION_RIGHT, MLN_NORTH_ORIENTATION_UP, MLN_POLE_NORTH, MLN_POLE_SOUTH,
    MLN_PROJECTION_NAME_CAPACITY, MLN_VIEW_LOCATION_INFO_METERS_PER_PIXEL, MLN_VIEW_LOCATION_INFO_NORTH_DIRECTION,
    MLN_VIEW_LOCATION_INFO_OCCLUDED, MLN_VIEW_LOCATION_INFO_TERRAIN_ELEVATION, mln_camera, mln_camera_projection,
    mln_camera_projection_data, mln_diagnostic, mln_lat_lng, mln_logical_extent, mln_map, mln_map_view,
    mln_map_viewport, mln_north_direction, mln_north_direction_data, mln_oblique_projection, mln_projected_point,
    mln_projection_definition, mln_screen_point, mln_status, mln_view_bearing_result, mln_view_location_info,
    mln_view_location_info_fields, mln_world_point,
};
use crate::{abi, camera, geo};

const PROJECTION_NAME_CAPACITY: usize = MLN_PROJECTION_NAME_CAPACITY as usize;

/// Resolves a converter for `view`, or for `map`'s current published view when
/// `view` is null.
///
/// # Safety
///
/// `view` is null or points to a readable, size-versioned `mln_map_view`.
unsafe fn converter_for(map: mln_map, view: *const mln_map_view) -> Result<ViewConverter, Error> {
    let raw_view = if view.is_null() {
        None
    } else {
        // SAFETY: non-null, and the caller's contract.
        Some(unsafe { abi::read_sized(view) }?)
    };
    let map = crate::map::resolve(map)?;
    let view = raw_view.as_ref().map(|raw| map_view(raw, map.map.registry().style())).transpose()?;
    Ok(map.map.view_converter(view.as_ref())?)
}

fn north_orientation(value: u32) -> Result<NorthOrientation, Error> {
    Ok(match value {
        MLN_NORTH_ORIENTATION_UP => NorthOrientation::Upwards,
        MLN_NORTH_ORIENTATION_RIGHT => NorthOrientation::Rightwards,
        MLN_NORTH_ORIENTATION_DOWN => NorthOrientation::Downwards,
        MLN_NORTH_ORIENTATION_LEFT => NorthOrientation::Leftwards,
        _ => return Err(Error::invalid_argument(format!("north_orientation {value} is invalid"))),
    })
}

pub(crate) fn camera_projection(projection: mln_camera_projection) -> Result<CameraProjection, Error> {
    match projection.kind {
        MLN_CAMERA_PROJECTION_KIND_PERSPECTIVE => Ok(CameraProjection::Perspective),
        MLN_CAMERA_PROJECTION_KIND_OBLIQUE => {
            // SAFETY: `kind` selects the `oblique` variant.
            let oblique = unsafe { projection.data.oblique };
            let offset = oblique.height_offset;
            if !offset.x.is_finite() || !offset.y.is_finite() {
                return Err(Error::invalid_argument("camera projection height_offset must be finite"));
            }
            Ok(CameraProjection::oblique(offset.x, offset.y))
        }
        other => Err(Error::invalid_argument(format!("camera_projection kind {other} is invalid"))),
    }
}

pub(crate) fn from_camera_projection(projection: CameraProjection) -> mln_camera_projection {
    match projection {
        CameraProjection::Perspective => mln_camera_projection {
            kind: MLN_CAMERA_PROJECTION_KIND_PERSPECTIVE,
            // SAFETY: zeros are a valid `mln_camera_projection_data`.
            data: unsafe { core::mem::zeroed() },
        },
        CameraProjection::Oblique { height_offset } => mln_camera_projection {
            kind: MLN_CAMERA_PROJECTION_KIND_OBLIQUE,
            data: mln_camera_projection_data {
                oblique: mln_oblique_projection {
                    height_offset: mln_screen_point { x: height_offset.x, y: height_offset.y },
                },
            },
        },
    }
}

fn read_projection_name(
    bytes: &[core::ffi::c_char; PROJECTION_NAME_CAPACITY],
    field: &str,
) -> Result<ProjectionName, Error> {
    let Some(len) = bytes.iter().position(|&b| b == 0) else {
        return Err(Error::invalid_argument(format!("{field} must be NUL-terminated")));
    };
    let mut raw = [0u8; PROJECTION_NAME_CAPACITY];
    for (dst, &src) in raw[..len].iter_mut().zip(&bytes[..len]) {
        *dst = src.to_ne_bytes()[0];
    }
    let name = core::str::from_utf8(&raw[..len])
        .map_err(|_| Error::invalid_argument(format!("{field} must be valid UTF-8")))?;
    Ok(if name.is_empty() { ProjectionName::MERCATOR } else { ProjectionName::from(name) })
}

fn write_projection_name(name: &str) -> [core::ffi::c_char; PROJECTION_NAME_CAPACITY] {
    let mut out = [0; PROJECTION_NAME_CAPACITY];
    let bytes = name.as_bytes();
    let len = bytes.len().min(PROJECTION_NAME_CAPACITY - 1);
    for (dst, &src) in out[..len].iter_mut().zip(&bytes[..len]) {
        *dst = core::ffi::c_char::from_ne_bytes([src]);
    }
    out
}

/// A caller's projection definition resolved against `registry` at `zoom`.
/// Empty names mean Mercator, so a zeroed definition is Mercator.
fn view_projection(
    definition: &mln_projection_definition,
    zoom: f64,
    registry: &StyleRegistry,
) -> Result<ViewProjection, Error> {
    let from = read_projection_name(&definition.from, "view.projection.from")?;
    let to = read_projection_name(&definition.to, "view.projection.to")?;
    let def = ProjectionDefinition::between(from, to, definition.transition);
    Ok(ViewProjection::from_definition(&def, zoom, registry)?)
}

/// The view that a caller's `mln_map_view` describes, resolving its
/// projection against `registry`. [`MapView::to_state`] checks the ranges that
/// only a whole view decides.
fn map_view(view: &mln_map_view, registry: &StyleRegistry) -> Result<MapView, Error> {
    let camera: &mln_camera = &view.camera;
    let viewport = &view.viewport;
    let projection = view_projection(&view.projection, camera.zoom, registry)?;
    Ok(MapView {
        camera: Camera {
            center: geo::lat_lng(camera.center)?,
            center_altitude: camera.center_altitude,
            focus: geo::focus(camera.focus, "view camera")?,
            zoom: camera.zoom,
            bearing: camera.bearing,
            pitch: camera.pitch,
            roll: camera.roll,
            fov: camera.field_of_view,
        },
        extent: LogicalExtent {
            size: Size { width: view.extent.width, height: view.extent.height },
            scale_factor: view.extent.scale_factor,
        },
        viewport: Viewport {
            padding: geo::edge_insets(viewport.padding, "view padding")?,
            north_orientation: north_orientation(viewport.north_orientation)?,
            frustum_offset: geo::edge_insets(viewport.frustum_offset, "view frustum offset")?,
            center_clamped_to_ground: viewport.center_clamped_to_ground,
            camera_projection: camera_projection(viewport.camera_projection)?,
        },
        projection,
    })
}

/// The `mln_map_view` of a map's view.
pub(crate) fn from_map_view(view: &MapView) -> mln_map_view {
    let viewport = &view.viewport;
    let definition = view.projection.definition();
    mln_map_view {
        size: size_of::<mln_map_view>() as u32,
        camera: camera::from_camera(view.camera),
        extent: mln_logical_extent {
            width: view.extent.size.width,
            height: view.extent.size.height,
            scale_factor: view.extent.scale_factor,
        },
        viewport: mln_map_viewport {
            padding: geo::from_edge_insets(viewport.padding),
            north_orientation: match viewport.north_orientation {
                NorthOrientation::Upwards => MLN_NORTH_ORIENTATION_UP,
                NorthOrientation::Rightwards => MLN_NORTH_ORIENTATION_RIGHT,
                NorthOrientation::Downwards => MLN_NORTH_ORIENTATION_DOWN,
                NorthOrientation::Leftwards => MLN_NORTH_ORIENTATION_LEFT,
            },
            frustum_offset: geo::from_edge_insets(viewport.frustum_offset),
            center_clamped_to_ground: viewport.center_clamped_to_ground,
            camera_projection: from_camera_projection(viewport.camera_projection),
        },
        projection: mln_projection_definition {
            from: write_projection_name(definition.from.as_str()),
            to: write_projection_name(definition.to.as_str()),
            transition: definition.transition,
        },
    }
}

/// Writes `values` into `out` when non-empty.
///
/// # Safety
///
/// When `values` is non-empty, `out` points to room for `values.len()` items.
unsafe fn write_all<T: Copy>(values: &[T], out: *mut T) {
    if !values.is_empty() {
        // SAFETY: the caller's contract.
        unsafe { core::ptr::copy_nonoverlapping(values.as_ptr(), out, values.len()) };
    }
}

/// `mln_map_pixels_for_lat_lngs()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_map_pixels_for_lat_lngs(
    map: mln_map,
    view: *const mln_map_view,
    coordinates: *const mln_lat_lng,
    coordinate_count: usize,
    out_points: *mut mln_projected_point,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        if coordinate_count != 0 && out_points.is_null() {
            return Err(Error::invalid_argument("out_points must not be null when coordinate_count is nonzero"));
        }
        // SAFETY: the caller's contract.
        let coordinates = unsafe { geo::lat_lngs(coordinates, coordinate_count) }?;
        // SAFETY: the caller's contract.
        let converter = unsafe { converter_for(map, view) }?;
        let points: Vec<mln_projected_point> = coordinates
            .iter()
            .map(|coordinate| {
                let projected = converter.pixel_for_lat_lng(coordinate);
                mln_projected_point {
                    point: geo::from_screen_point(projected.point),
                    camera_distance: projected.camera_distance,
                    occluded: projected.occluded,
                }
            })
            .collect();
        // SAFETY: the caller's contract: `out_points` has room for as many
        // points as there are coordinates.
        unsafe { write_all(&points, out_points) };
        Ok(())
    })
}

/// `mln_map_lat_lngs_for_pixels()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_map_lat_lngs_for_pixels(
    map: mln_map,
    view: *const mln_map_view,
    points: *const mln_screen_point,
    point_count: usize,
    wrapped: bool,
    out_coordinates: *mut mln_lat_lng,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        if point_count != 0 && out_coordinates.is_null() {
            return Err(Error::invalid_argument("out_coordinates must not be null when point_count is nonzero"));
        }
        let wrap_mode = if wrapped { WrapMode::Wrapped } else { WrapMode::Unwrapped };
        // SAFETY: the caller's contract.
        let points = unsafe { geo::screen_points(points, point_count) }?;
        // SAFETY: the caller's contract.
        let converter = unsafe { converter_for(map, view) }?;
        let coordinates = points
            .iter()
            .map(|point| converter.lat_lng_for_pixel(point, wrap_mode).map(geo::from_lat_lng))
            .collect::<Result<Vec<_>, _>>()?;
        // SAFETY: the caller's contract: `out_coordinates` has room for as
        // many coordinates as there are points.
        unsafe { write_all(&coordinates, out_coordinates) };
        Ok(())
    })
}

/// `mln_map_world_points_for_lat_lngs()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_map_world_points_for_lat_lngs(
    map: mln_map,
    view: *const mln_map_view,
    coordinates: *const mln_lat_lng,
    coordinate_count: usize,
    out_points: *mut mln_world_point,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        if coordinate_count != 0 && out_points.is_null() {
            return Err(Error::invalid_argument("out_points must not be null when coordinate_count is nonzero"));
        }
        // SAFETY: the caller's contract.
        let coordinates = unsafe { geo::lat_lngs(coordinates, coordinate_count) }?;
        // SAFETY: the caller's contract.
        let converter = unsafe { converter_for(map, view) }?;
        let points: Vec<mln_world_point> = converter
            .world_points_for_lat_lngs(&coordinates)
            .into_iter()
            .map(|point| mln_world_point { x: point.x, y: point.y })
            .collect();
        // SAFETY: the caller's contract: `out_points` has room for as many
        // points as there are coordinates.
        unsafe { write_all(&points, out_points) };
        Ok(())
    })
}

/// `mln_map_lat_lngs_for_world_points()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_map_lat_lngs_for_world_points(
    map: mln_map,
    view: *const mln_map_view,
    points: *const mln_world_point,
    point_count: usize,
    wrapped: bool,
    out_coordinates: *mut mln_lat_lng,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        if point_count != 0 && points.is_null() {
            return Err(Error::invalid_argument("points must not be null when point_count is nonzero"));
        }
        if point_count != 0 && out_coordinates.is_null() {
            return Err(Error::invalid_argument("out_coordinates must not be null when point_count is nonzero"));
        }
        let wrap_mode = if wrapped { WrapMode::Wrapped } else { WrapMode::Unwrapped };
        // SAFETY: non-null when `point_count != 0`, and the caller's contract.
        let raw = if point_count == 0 { &[] } else { unsafe { core::slice::from_raw_parts(points, point_count) } };
        let mut world_points = Vec::with_capacity(raw.len());
        for point in raw {
            if !point.x.is_finite() || !point.y.is_finite() {
                return Err(Error::invalid_argument("world point coordinates must be finite"));
            }
            world_points.push(Point::new(point.x, point.y));
        }
        // SAFETY: the caller's contract.
        let converter = unsafe { converter_for(map, view) }?;
        let coordinates: Vec<mln_lat_lng> =
            converter.lat_lngs_for_world_points(&world_points, wrap_mode)?.into_iter().map(geo::from_lat_lng).collect();
        // SAFETY: the caller's contract: `out_coordinates` has room for as
        // many coordinates as there are points.
        unsafe { write_all(&coordinates, out_coordinates) };
        Ok(())
    })
}

pub(crate) fn from_north_direction(direction: NorthDirection) -> mln_north_direction {
    match direction {
        NorthDirection::Unavailable => mln_north_direction {
            kind: MLN_NORTH_DIRECTION_UNAVAILABLE,
            // SAFETY: zeros are a valid `mln_north_direction_data`.
            data: unsafe { core::mem::zeroed() },
        },
        NorthDirection::Angle(angle_degrees) => {
            mln_north_direction { kind: MLN_NORTH_DIRECTION_ANGLE, data: mln_north_direction_data { angle_degrees } }
        }
        NorthDirection::AtPole(pole) => mln_north_direction {
            kind: MLN_NORTH_DIRECTION_AT_POLE,
            data: mln_north_direction_data {
                pole: match pole {
                    Pole::North => MLN_POLE_NORTH,
                    Pole::South => MLN_POLE_SOUTH,
                },
            },
        },
    }
}

/// Reads an optional `mln_lat_lng` pointer, validating it when non-null.
///
/// # Safety
///
/// `coordinate` is null or points to a readable `mln_lat_lng`.
unsafe fn optional_lat_lng(coordinate: *const mln_lat_lng) -> Result<Option<mln_style::geo::LatLng>, Error> {
    if coordinate.is_null() {
        Ok(None)
    } else {
        // SAFETY: non-null, and the caller's contract.
        Ok(Some(geo::lat_lng(unsafe { coordinate.read() })?))
    }
}

/// `mln_map_get_location_info()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_map_get_location_info(
    map: mln_map,
    view: *const mln_map_view,
    coordinate: *const mln_lat_lng,
    fields: mln_view_location_info_fields,
    out_result: *mut mln_view_location_info,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, non_null(out_result), {
        if fields & !KNOWN_VIEW_LOCATION_INFO_FIELDS != 0 {
            return Err(Error::invalid_argument(format!("unknown location info fields {fields:#x}")));
        }
        // SAFETY: the caller's contract.
        let coordinate = unsafe { optional_lat_lng(coordinate) }?;
        // SAFETY: the caller's contract.
        let converter = unsafe { converter_for(map, view) }?;
        let coord = coordinate.unwrap_or_else(|| converter.camera().center);
        let mut present = 0;
        let occluded = if fields & MLN_VIEW_LOCATION_INFO_OCCLUDED != 0 {
            present |= MLN_VIEW_LOCATION_INFO_OCCLUDED;
            converter.is_location_occluded(&coord)
        } else {
            false
        };
        let elevation_meters = if fields & MLN_VIEW_LOCATION_INFO_TERRAIN_ELEVATION != 0 {
            if let Some(elevation) = converter.elevation(&coord) {
                present |= MLN_VIEW_LOCATION_INFO_TERRAIN_ELEVATION;
                elevation
            } else {
                0.0
            }
        } else {
            0.0
        };
        let meters_per_pixel = if fields & MLN_VIEW_LOCATION_INFO_METERS_PER_PIXEL != 0 {
            present |= MLN_VIEW_LOCATION_INFO_METERS_PER_PIXEL;
            converter.meters_per_pixel_at(&coord)
        } else {
            0.0
        };
        let north_direction = if fields & MLN_VIEW_LOCATION_INFO_NORTH_DIRECTION != 0 {
            present |= MLN_VIEW_LOCATION_INFO_NORTH_DIRECTION;
            from_north_direction(converter.north_direction_at(&coord))
        } else {
            from_north_direction(NorthDirection::Unavailable)
        };
        let result = mln_view_location_info {
            size: 0,
            fields: present,
            is_geographic: converter.is_geographic(),
            occluded,
            elevation_meters,
            meters_per_pixel,
            north_direction,
        };
        // SAFETY: the caller's contract.
        unsafe { abi::write_sized(out_result, &result) }
    })
}

/// `mln_map_get_bearing_for_heading()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_map_get_bearing_for_heading(
    map: mln_map,
    view: *const mln_map_view,
    coordinate: *const mln_lat_lng,
    heading_degrees: f64,
    out_result: *mut mln_view_bearing_result,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, non_null(out_result), {
        if !heading_degrees.is_finite() {
            return Err(Error::invalid_argument("heading_degrees must be finite"));
        }
        // SAFETY: the caller's contract.
        let coordinate = unsafe { optional_lat_lng(coordinate) }?;
        // SAFETY: the caller's contract.
        let converter = unsafe { converter_for(map, view) }?;
        let coord = coordinate.unwrap_or_else(|| converter.camera().center);
        let bearing = converter.bearing_for_heading_at(&coord, heading_degrees);
        let result =
            mln_view_bearing_result { size: 0, has_bearing: bearing.is_some(), bearing: bearing.unwrap_or(0.0) };
        // SAFETY: the caller's contract.
        unsafe { abi::write_sized(out_result, &result) }
    })
}

#[cfg(test)]
mod tests {
    use approx::assert_relative_eq;

    use super::*;
    use crate::generated::types::MLN_STATUS_OK;
    use crate::map::mln_map_set_style;
    use crate::map::tests::{create_map, options, release_map, style_text};
    use crate::runtime::tests::{Waiter, create, release};

    const NULL_DIAGNOSTIC: *mut mln_diagnostic = core::ptr::null_mut();

    fn project(map: mln_map, view: *const mln_map_view, latitude: f64, longitude: f64) -> mln_projected_point {
        let mut projected =
            mln_projected_point { point: mln_screen_point { x: -1.0, y: -1.0 }, camera_distance: -1.0, occluded: true };
        let coordinate = mln_lat_lng { latitude, longitude };
        // SAFETY: a local output and a null diagnostic.
        let status = unsafe {
            mln_map_pixels_for_lat_lngs(map, view, &raw const coordinate, 1, &raw mut projected, NULL_DIAGNOSTIC)
        };
        assert_eq!(status, MLN_STATUS_OK);
        projected
    }

    fn pixel(map: mln_map, view: *const mln_map_view, latitude: f64, longitude: f64) -> mln_screen_point {
        project(map, view, latitude, longitude).point
    }

    fn get_snapshot(map: mln_map) -> crate::generated::types::mln_map_snapshot {
        // SAFETY: zeros are a valid snapshot to overwrite.
        let mut snapshot: crate::generated::types::mln_map_snapshot = unsafe { core::mem::zeroed() };
        snapshot.size = size_of_val(&snapshot) as u32;
        // SAFETY: a local snapshot.
        let status = unsafe { crate::map::mln_map_get_snapshot(map, &raw mut snapshot, NULL_DIAGNOSTIC) };
        assert_eq!(status, MLN_STATUS_OK);
        snapshot
    }

    /// A saved view keeps its own projection even after the map switches to
    /// another projection: a globe view stays on the globe after the map
    /// switches to `identity`, and an `identity` view stays flat in `identity`
    /// after the map switches back to `globe`.
    #[test]
    fn saved_views_keep_their_own_projection_after_style_switches() {
        let runtime = create();
        let map = create_map(runtime, &options(1.0));
        let set_style = |projection: &str| {
            let styled = Waiter::new();
            let style = format!(
                r#"{{"version":8,"projection":{{"type":"{projection}"}},"center":[10,20],"zoom":2,"sources":{{}},"layers":[]}}"#
            );
            // SAFETY: local arguments.
            unsafe { mln_map_set_style(map, &style_text(&style), &raw const styled.descriptor, NULL_DIAGNOSTIC) };
            assert_eq!(styled.status(), MLN_STATUS_OK);
        };
        let degree_of_latitude = |view| pixel(map, view, 21.0, 10.0).y - pixel(map, view, 20.0, 10.0).y;

        set_style("globe");
        let globe_snapshot = get_snapshot(map);
        assert_eq!(
            read_projection_name(&globe_snapshot.view.projection.to, "to").unwrap().as_str(),
            "vertical-perspective"
        );
        let globe_deg = degree_of_latitude(&raw const globe_snapshot.view).abs();
        assert!(globe_deg < 7.0);

        set_style("identity");
        let identity_snapshot = get_snapshot(map);
        assert_eq!(read_projection_name(&identity_snapshot.view.projection.from, "from").unwrap().as_str(), "identity");
        assert_eq!(read_projection_name(&identity_snapshot.view.projection.to, "to").unwrap().as_str(), "identity");

        // Passing the saved globe view still converts on the globe even though
        // the map is now in `identity`.
        assert_relative_eq!(degree_of_latitude(&raw const globe_snapshot.view).abs(), globe_deg, max_relative = 1e-9);

        // Switching back to globe and passing the saved `identity` view still
        // converts flat in `identity`.
        set_style("globe");
        assert_relative_eq!(
            degree_of_latitude(&raw const identity_snapshot.view).abs(),
            2048.0 / 180.0,
            max_relative = 1e-6
        );

        release_map(map);
        release(runtime);
    }

    /// A projected point says whether its coordinate draws: on a pitched map,
    /// by its distance in front of the camera, and on a globe, by whether the
    /// globe hides it.
    #[test]
    fn a_projected_point_tells_a_coordinate_that_draws_from_one_that_does_not() {
        let runtime = create();
        let styled_map = |projection: &str, zoom: f64, pitch: f64| {
            let map = create_map(runtime, &options(1.0));
            let styled = Waiter::new();
            let style = format!(
                r#"{{"version":8,"projection":{{"type":"{projection}"}},"center":[-77,38],"zoom":{zoom},"pitch":{pitch},"sources":{{}},"layers":[]}}"#
            );
            // SAFETY: local arguments.
            unsafe { mln_map_set_style(map, &style_text(&style), &raw const styled.descriptor, NULL_DIAGNOSTIC) };
            assert_eq!(styled.status(), MLN_STATUS_OK);
            map
        };

        let pitched = styled_map("mercator", 18.0, 60.0);
        let center = project(pitched, core::ptr::null(), 38.0, -77.0);
        assert_relative_eq!(center.camera_distance, 1.0, max_relative = 1e-9);
        assert!(!center.occluded);
        let behind = project(pitched, core::ptr::null(), 37.9, -77.0);
        assert!(behind.camera_distance < 0.0);
        assert!(!behind.occluded);
        release_map(pitched);

        let globe = styled_map("globe", 2.0, 0.0);
        let near_side = project(globe, core::ptr::null(), 38.0, -77.0);
        assert_relative_eq!(near_side.camera_distance, 1.0, max_relative = 1e-9);
        assert!(!near_side.occluded);
        let far_side = project(globe, core::ptr::null(), -38.0, 103.0);
        assert!(far_side.camera_distance > 1.0);
        assert!(far_side.occluded);
        release_map(globe);

        release(runtime);
    }

    /// Null-view conversions follow the map's camera, work at the globe's
    /// minimum zoom, and keep the camera's world copy on a globe, while a
    /// saved view keeps the view it was captured for.
    #[test]
    fn the_maps_conversions_follow_its_camera() {
        use crate::generated::types::{
            MLN_CAMERA_OPTION_CENTER, MLN_CAMERA_OPTION_ZOOM, MLN_CAMERA_UPDATE_MODE_JUMP, mln_camera_update,
        };

        let runtime = create();
        let map = create_map(runtime, &options(1.0));
        let before_snapshot = get_snapshot(map);
        let xy = |point: mln_screen_point| (point.x, point.y);
        let before = xy(pixel(map, core::ptr::null(), 10.0, 20.0));
        assert_eq!(before, xy(pixel(map, &raw const before_snapshot.view, 10.0, 20.0)));

        // SAFETY: zeros are a valid `mln_camera_update`.
        let mut update: mln_camera_update = unsafe { core::mem::zeroed() };
        update.size = size_of_val(&update) as u32;
        update.mode = MLN_CAMERA_UPDATE_MODE_JUMP;
        update.camera.size = size_of_val(&update.camera) as u32;
        update.camera.fields = MLN_CAMERA_OPTION_CENTER;
        update.camera.center = mln_lat_lng { latitude: 10.0, longitude: 20.0 };
        let moved = Waiter::new();
        // SAFETY: local arguments.
        unsafe {
            camera::mln_map_update_camera(map, &raw const update, &raw const moved.descriptor, NULL_DIAGNOSTIC);
        }
        assert_eq!(moved.status(), MLN_STATUS_OK);

        assert_ne!(before, xy(pixel(map, core::ptr::null(), 10.0, 20.0)));
        assert_eq!(before, xy(pixel(map, &raw const before_snapshot.view, 10.0, 20.0)));
        // Repeating the same explicit view hits the map's cached converter and
        // returns the same point.
        assert_eq!(before, xy(pixel(map, &raw const before_snapshot.view, 10.0, 20.0)));

        // On a globe at minimum zoom near 60°N (where `scale_zoom` snaps the
        // latitude-dependent floor down to -1) and in copy +1 (190°), both live
        // conversions and the saved snapshot view succeed, before and after the
        // camera moves away.
        let globe_style = r#"{"version":8,"projection":{"type":"globe"},"sources":{},"layers":[]}"#;
        let styled = Waiter::new();
        // SAFETY: local arguments.
        unsafe { mln_map_set_style(map, &style_text(globe_style), &raw const styled.descriptor, NULL_DIAGNOSTIC) };
        assert_eq!(styled.status(), MLN_STATUS_OK);
        update.camera.fields = MLN_CAMERA_OPTION_CENTER | MLN_CAMERA_OPTION_ZOOM;
        update.camera.center = mln_lat_lng { latitude: 59.999_999_99, longitude: 190.0 };
        update.camera.zoom = -2.0;
        let moved_globe = Waiter::new();
        // SAFETY: local arguments.
        unsafe {
            camera::mln_map_update_camera(map, &raw const update, &raw const moved_globe.descriptor, NULL_DIAGNOSTIC);
        }
        assert_eq!(moved_globe.status(), MLN_STATUS_OK);

        let globe_snapshot = get_snapshot(map);
        let globe_center = pixel(map, core::ptr::null(), 59.999_999_99, 190.0);
        let saved_before_move = pixel(map, &raw const globe_snapshot.view, 59.999_999_99, 190.0);
        assert_eq!(xy(globe_center), xy(saved_before_move));
        let mut globe_back = mln_lat_lng { latitude: 0.0, longitude: 0.0 };
        // SAFETY: local input and output.
        assert_eq!(
            unsafe {
                mln_map_lat_lngs_for_pixels(
                    map,
                    core::ptr::null(),
                    &raw const globe_center,
                    1,
                    false,
                    &raw mut globe_back,
                    NULL_DIAGNOSTIC,
                )
            },
            MLN_STATUS_OK
        );
        assert_relative_eq!(globe_back.longitude, 190.0, epsilon = 1e-5);

        // Move away so `globe_snapshot.view` no longer matches the current
        // snapshot and must go through `MapView::to_state` validation.
        update.camera.center = mln_lat_lng { latitude: 0.0, longitude: 0.0 };
        update.camera.zoom = 2.0;
        let moved_away = Waiter::new();
        // SAFETY: local arguments.
        unsafe {
            camera::mln_map_update_camera(map, &raw const update, &raw const moved_away.descriptor, NULL_DIAGNOSTIC);
        }
        assert_eq!(moved_away.status(), MLN_STATUS_OK);
        let saved_after_move = pixel(map, &raw const globe_snapshot.view, 59.999_999_99, 190.0);
        assert_relative_eq!(saved_after_move.x, saved_before_move.x, epsilon = 1e-6);
        assert_relative_eq!(saved_after_move.y, saved_before_move.y, epsilon = 1e-6);

        release_map(map);
        release(runtime);
    }

    #[test]
    fn location_info_and_bearing_for_heading_exports() {
        use crate::generated::types::{
            MLN_CAMERA_OPTION_BEARING, MLN_CAMERA_OPTION_ZOOM, MLN_CAMERA_UPDATE_MODE_JUMP,
            MLN_STATUS_INVALID_ARGUMENT, mln_camera_update,
        };

        let runtime = create();
        let map = create_map(runtime, &options(1.0));

        // SAFETY: zeros are a valid `mln_camera_update`.
        let mut update: mln_camera_update = unsafe { core::mem::zeroed() };
        update.size = size_of_val(&update) as u32;
        update.mode = MLN_CAMERA_UPDATE_MODE_JUMP;
        update.camera.size = size_of_val(&update.camera) as u32;
        update.camera.fields = MLN_CAMERA_OPTION_BEARING | MLN_CAMERA_OPTION_ZOOM;
        update.camera.zoom = 10.0;
        update.camera.bearing = 35.0;
        let moved = Waiter::new();
        // SAFETY: local arguments.
        unsafe {
            camera::mln_map_update_camera(map, &raw const update, &raw const moved.descriptor, NULL_DIAGNOSTIC);
        }
        assert_eq!(moved.status(), MLN_STATUS_OK);

        let snapshot = get_snapshot(map);
        assert_eq!(snapshot.north_direction.kind, MLN_NORTH_DIRECTION_ANGLE);
        // SAFETY: kind is `MLN_NORTH_DIRECTION_ANGLE`.
        assert_relative_eq!(unsafe { snapshot.north_direction.data.angle_degrees }, -35.0, epsilon = 1e-6);

        let new_info = || {
            // SAFETY: zeros are a valid `mln_view_location_info`.
            let mut info: mln_view_location_info = unsafe { core::mem::zeroed() };
            info.size = size_of_val(&info) as u32;
            info
        };

        // `fields == 0` reads only `is_geographic` without populating optional fields.
        let mut info = new_info();
        // SAFETY: locals.
        assert_eq!(
            unsafe {
                mln_map_get_location_info(map, core::ptr::null(), core::ptr::null(), 0, &raw mut info, NULL_DIAGNOSTIC)
            },
            MLN_STATUS_OK
        );
        assert!(info.is_geographic);
        assert_eq!(info.fields, 0);

        // Requesting all fields at `NULL` (camera center) populates every defined field,
        // and omits `TERRAIN_ELEVATION` when no terrain was drawn.
        let mut info = new_info();
        // SAFETY: locals.
        assert_eq!(
            unsafe {
                mln_map_get_location_info(
                    map,
                    core::ptr::null(),
                    core::ptr::null(),
                    KNOWN_VIEW_LOCATION_INFO_FIELDS,
                    &raw mut info,
                    NULL_DIAGNOSTIC,
                )
            },
            MLN_STATUS_OK
        );
        assert!(info.is_geographic);
        assert_eq!(
            info.fields,
            MLN_VIEW_LOCATION_INFO_OCCLUDED
                | MLN_VIEW_LOCATION_INFO_METERS_PER_PIXEL
                | MLN_VIEW_LOCATION_INFO_NORTH_DIRECTION
        );
        assert!(!info.occluded);
        assert!(info.meters_per_pixel > 0.0);
        assert_eq!(info.north_direction.kind, MLN_NORTH_DIRECTION_ANGLE);
        // SAFETY: kind is `MLN_NORTH_DIRECTION_ANGLE`.
        assert_relative_eq!(unsafe { info.north_direction.data.angle_degrees }, -35.0, epsilon = 1e-6);

        // Explicit coordinate at the North Pole reports `AtPole(North)` and only computes requested bits.
        let north_pole = mln_lat_lng { latitude: 90.0, longitude: 0.0 };
        let mut info = new_info();
        // SAFETY: locals.
        assert_eq!(
            unsafe {
                mln_map_get_location_info(
                    map,
                    core::ptr::null(),
                    &raw const north_pole,
                    MLN_VIEW_LOCATION_INFO_NORTH_DIRECTION,
                    &raw mut info,
                    NULL_DIAGNOSTIC,
                )
            },
            MLN_STATUS_OK
        );
        assert_eq!(info.fields, MLN_VIEW_LOCATION_INFO_NORTH_DIRECTION);
        assert_eq!(info.north_direction.kind, MLN_NORTH_DIRECTION_AT_POLE);
        // SAFETY: kind is `MLN_NORTH_DIRECTION_AT_POLE`.
        assert_eq!(unsafe { info.north_direction.data.pole }, MLN_POLE_NORTH);

        // Unknown field bits are rejected without modifying `out_result`.
        let mut untouched = new_info();
        untouched.meters_per_pixel = 42.0;
        // SAFETY: locals.
        assert_eq!(
            unsafe {
                mln_map_get_location_info(
                    map,
                    core::ptr::null(),
                    core::ptr::null(),
                    1u32 << 31,
                    &raw mut untouched,
                    NULL_DIAGNOSTIC,
                )
            },
            MLN_STATUS_INVALID_ARGUMENT
        );
        assert_eq!(untouched.meters_per_pixel, 42.0);

        // Undersized result struct is rejected.
        let mut small = new_info();
        small.size = 1;
        // SAFETY: locals.
        assert_eq!(
            unsafe {
                mln_map_get_location_info(map, core::ptr::null(), core::ptr::null(), 0, &raw mut small, NULL_DIAGNOSTIC)
            },
            MLN_STATUS_INVALID_ARGUMENT
        );

        // Non-geographic `identity` style reports `is_geographic == false` and `Unavailable` north.
        let styled = Waiter::new();
        let identity_style = r#"{"version":8,"projection":{"type":"identity"},"sources":{},"layers":[]}"#;
        // SAFETY: local arguments.
        unsafe { mln_map_set_style(map, &style_text(identity_style), &raw const styled.descriptor, NULL_DIAGNOSTIC) };
        assert_eq!(styled.status(), MLN_STATUS_OK);
        let mut info = new_info();
        // SAFETY: locals.
        assert_eq!(
            unsafe {
                mln_map_get_location_info(
                    map,
                    core::ptr::null(),
                    core::ptr::null(),
                    MLN_VIEW_LOCATION_INFO_NORTH_DIRECTION,
                    &raw mut info,
                    NULL_DIAGNOSTIC,
                )
            },
            MLN_STATUS_OK
        );
        assert!(!info.is_geographic);
        assert_eq!(info.fields, MLN_VIEW_LOCATION_INFO_NORTH_DIRECTION);
        assert_eq!(info.north_direction.kind, MLN_NORTH_DIRECTION_UNAVAILABLE);

        // `get_bearing_for_heading` on the saved Mercator view: NULL coordinate = center,
        // explicit coord, pole, NaN heading.
        // SAFETY: zeros are a valid result struct.
        let mut bearing: mln_view_bearing_result = unsafe { core::mem::zeroed() };
        bearing.size = size_of_val(&bearing) as u32;
        // SAFETY: locals.
        assert_eq!(
            unsafe {
                mln_map_get_bearing_for_heading(
                    map,
                    &raw const snapshot.view,
                    core::ptr::null(),
                    0.0,
                    &raw mut bearing,
                    NULL_DIAGNOSTIC,
                )
            },
            MLN_STATUS_OK
        );
        assert!(bearing.has_bearing);
        assert_relative_eq!(bearing.bearing, 0.0, epsilon = 1e-6);

        let nyc = mln_lat_lng { latitude: 40.0, longitude: -74.0 };
        // SAFETY: locals.
        assert_eq!(
            unsafe {
                mln_map_get_bearing_for_heading(
                    map,
                    &raw const snapshot.view,
                    &raw const nyc,
                    90.0,
                    &raw mut bearing,
                    NULL_DIAGNOSTIC,
                )
            },
            MLN_STATUS_OK
        );
        assert!(bearing.has_bearing);
        assert_relative_eq!(bearing.bearing, 90.0, epsilon = 1e-6);

        // SAFETY: locals.
        assert_eq!(
            unsafe {
                mln_map_get_bearing_for_heading(
                    map,
                    &raw const snapshot.view,
                    &raw const north_pole,
                    0.0,
                    &raw mut bearing,
                    NULL_DIAGNOSTIC,
                )
            },
            MLN_STATUS_OK
        );
        assert!(!bearing.has_bearing);

        // SAFETY: locals.
        assert_eq!(
            unsafe {
                mln_map_get_bearing_for_heading(
                    map,
                    &raw const snapshot.view,
                    core::ptr::null(),
                    f64::NAN,
                    &raw mut bearing,
                    NULL_DIAGNOSTIC,
                )
            },
            MLN_STATUS_INVALID_ARGUMENT
        );

        release_map(map);
        release(runtime);
    }

    #[test]
    fn world_points_round_trip_for_mercator_and_registered_projections() {
        use crate::generated::types::MLN_STATUS_INVALID_ARGUMENT;

        let runtime = create();
        let map = create_map(runtime, &options(1.0));

        // 1. Mercator: (0°, 0°) -> (0.5, 0.5), world copy x=1.5 wraps to 0° or stays 360°.
        let coords = [mln_lat_lng { latitude: 0.0, longitude: 0.0 }, mln_lat_lng { latitude: 0.0, longitude: 360.0 }];
        let mut world = [mln_world_point { x: -1.0, y: -1.0 }; 2];
        // SAFETY: locals.
        assert_eq!(
            unsafe {
                mln_map_world_points_for_lat_lngs(
                    map,
                    core::ptr::null(),
                    coords.as_ptr(),
                    coords.len(),
                    world.as_mut_ptr(),
                    NULL_DIAGNOSTIC,
                )
            },
            MLN_STATUS_OK
        );
        assert_relative_eq!(world[0].x, 0.5, epsilon = 1e-12);
        assert_relative_eq!(world[0].y, 0.5, epsilon = 1e-12);
        assert_relative_eq!(world[1].x, 1.5, epsilon = 1e-12);
        assert_relative_eq!(world[1].y, 0.5, epsilon = 1e-12);

        let mut wrapped = [mln_lat_lng { latitude: 0.0, longitude: 0.0 }; 2];
        let mut unwrapped = [mln_lat_lng { latitude: 0.0, longitude: 0.0 }; 2];
        // SAFETY: locals.
        assert_eq!(
            unsafe {
                mln_map_lat_lngs_for_world_points(
                    map,
                    core::ptr::null(),
                    world.as_ptr(),
                    world.len(),
                    true,
                    wrapped.as_mut_ptr(),
                    NULL_DIAGNOSTIC,
                )
            },
            MLN_STATUS_OK
        );
        // SAFETY: locals.
        assert_eq!(
            unsafe {
                mln_map_lat_lngs_for_world_points(
                    map,
                    core::ptr::null(),
                    world.as_ptr(),
                    world.len(),
                    false,
                    unwrapped.as_mut_ptr(),
                    NULL_DIAGNOSTIC,
                )
            },
            MLN_STATUS_OK
        );
        assert_relative_eq!(wrapped[1].longitude, 0.0, epsilon = 1e-12);
        assert_relative_eq!(unwrapped[1].longitude, 360.0, epsilon = 1e-12);

        // Rejects non-finite world point without writing output.
        let bad = [mln_world_point { x: f64::NAN, y: 0.5 }];
        let mut untouched = [mln_lat_lng { latitude: -9.0, longitude: -9.0 }];
        // SAFETY: locals.
        assert_eq!(
            unsafe {
                mln_map_lat_lngs_for_world_points(
                    map,
                    core::ptr::null(),
                    bad.as_ptr(),
                    bad.len(),
                    true,
                    untouched.as_mut_ptr(),
                    NULL_DIAGNOSTIC,
                )
            },
            MLN_STATUS_INVALID_ARGUMENT
        );
        assert_eq!(untouched[0].latitude, -9.0);

        // 2. Registered projection (`identity`: [-90, 90] -> [0, 1]).
        let styled = Waiter::new();
        let style = r#"{"version":8,"projection":{"type":"identity"},"sources":{},"layers":[]}"#;
        // SAFETY: locals.
        unsafe { mln_map_set_style(map, &style_text(style), &raw const styled.descriptor, NULL_DIAGNOSTIC) };
        assert_eq!(styled.status(), MLN_STATUS_OK);

        let id_coord = mln_lat_lng { latitude: 45.0, longitude: 45.0 };
        let mut id_world = mln_world_point { x: 0.0, y: 0.0 };
        // SAFETY: locals.
        assert_eq!(
            unsafe {
                mln_map_world_points_for_lat_lngs(
                    map,
                    core::ptr::null(),
                    &raw const id_coord,
                    1,
                    &raw mut id_world,
                    NULL_DIAGNOSTIC,
                )
            },
            MLN_STATUS_OK
        );
        assert_relative_eq!(id_world.x, 0.75, epsilon = 1e-12);
        assert_relative_eq!(id_world.y, 0.25, epsilon = 1e-12);

        let mut id_back = mln_lat_lng { latitude: 0.0, longitude: 0.0 };
        // SAFETY: locals.
        assert_eq!(
            unsafe {
                mln_map_lat_lngs_for_world_points(
                    map,
                    core::ptr::null(),
                    &raw const id_world,
                    1,
                    true,
                    &raw mut id_back,
                    NULL_DIAGNOSTIC,
                )
            },
            MLN_STATUS_OK
        );
        assert_relative_eq!(id_back.latitude, 45.0, epsilon = 1e-12);
        assert_relative_eq!(id_back.longitude, 45.0, epsilon = 1e-12);

        release_map(map);
        release(runtime);
    }
}
