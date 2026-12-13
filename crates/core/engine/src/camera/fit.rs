//! Camera bounds fitting and visible-bounds queries for flat and globe views.

use glam::{DMat4, DVec3};
use mln_style::error::Error;
use mln_style::geo::{LatLng, LatLngBounds, UnwrappedLatLng, WrapMode};
use mln_style::geometry::Point;

use crate::camera::map_view::ViewProjection;
use crate::camera::transform::Transform;
use crate::camera::transform::anchor::FlatCameraFrame;
use crate::camera::view::max_mercator_horizon_angle;
use crate::camera::view_converter::lat_lng_for_pixel;
use crate::camera::{CameraOptions, Elevation, VerticalPerspectiveProjection, View, scale_zoom, zoom_scale};
use crate::geo::{EdgeInsets, ScreenCoordinate, world_size};
use crate::log_target;

/// The bounds of the area `transform` shows; when `unwrapped` is true, corners
/// are unwrapped toward the center so bounds can cross the antimeridian.
pub(crate) fn lat_lng_bounds_for_transform(transform: &Transform, unwrapped: bool) -> Result<LatLngBounds, Error> {
    let size = transform.state().view().size();
    if transform.state().view().is_globe() {
        return globe_bounds(transform);
    }
    if !transform.view().world().is_mercator() {
        return registered_bounds(transform, unwrapped);
    }
    let (width, height) = (f64::from(size.width), f64::from(size.height));
    let at = |x, y| transform.screen_coordinate_to_lat_lng(&ScreenCoordinate::new(x, y), WrapMode::Wrapped);
    let mut nw = at(0.0, 0.0)?;
    let mut se = at(width, height)?;
    if !unwrapped {
        return Ok(LatLngBounds::hull(nw, se));
    }
    let mut ne = at(width, 0.0)?;
    let mut sw = at(0.0, height)?;
    let center = at(width / 2.0, height / 2.0)?;
    for corner in [&mut nw, &mut se, &mut ne, &mut sw] {
        corner.unwrap_for_shortest_path(&center);
    }
    let mut bounds = LatLngBounds::hull(nw, se);
    bounds.extend(&ne);
    bounds.extend(&sw);
    bounds.extend(&center);
    Ok(bounds)
}

/// The center and zoom that fit `bounds` in `transform`'s view inset by
/// `padding` and `margin`, at a zoom no higher than `max_zoom` or the
/// transform's limit.
pub(crate) fn camera_for_lat_lng_bounds(
    bounds: &LatLngBounds,
    transform: &Transform,
    padding: &EdgeInsets,
    margin: &EdgeInsets,
    max_zoom: f64,
) -> Result<CameraOptions, Error> {
    let view = transform.view();
    if view.is_globe() {
        let corners = [bounds.northwest(), bounds.southwest(), bounds.southeast(), bounds.northeast()];
        return camera_for_lat_lngs(&corners, transform, padding, margin, max_zoom);
    }
    let samples = view.world().lng_lat_box_samples(bounds);
    let pixels: Vec<ScreenCoordinate> =
        samples.points.iter().map(|point| transform.world_to_screen_coordinate(point)).collect();
    let bulge = samples.bulge * world_size(view.scale());
    camera_for_pixels(&pixels, bulge, transform, padding, margin, max_zoom)
}

/// The center and zoom that fit `lat_lngs`, as `transform` shows them,
/// inside the view inset by `padding` and `margin`, for a camera with
/// `padding`, at a zoom no higher than `max_zoom` or the transform's limit.
pub(crate) fn camera_for_lat_lngs(
    lat_lngs: &[LatLng],
    transform: &Transform,
    padding: &EdgeInsets,
    margin: &EdgeInsets,
    max_zoom: f64,
) -> Result<CameraOptions, Error> {
    if lat_lngs.is_empty() {
        return Ok(CameraOptions::default());
    }
    if transform.state().view().is_globe() {
        camera_for_lat_lngs_on_globe(lat_lngs, transform, padding, margin, max_zoom)
    } else {
        camera_for_lat_lngs_on_screen(lat_lngs, transform, padding, margin, max_zoom)
    }
}

/// `padding` and `margin` added together.
fn total_insets(padding: &EdgeInsets, margin: &EdgeInsets) -> EdgeInsets {
    EdgeInsets {
        top: padding.top + margin.top,
        left: padding.left + margin.left,
        bottom: padding.bottom + margin.bottom,
        right: padding.right + margin.right,
    }
}

/// Fails as `Map::camera_for_lat_lngs` does.
fn camera_for_lat_lngs_on_screen(
    lat_lngs: &[LatLng],
    transform: &Transform,
    padding: &EdgeInsets,
    margin: &EdgeInsets,
    max_zoom: f64,
) -> Result<CameraOptions, Error> {
    let pixels: Vec<ScreenCoordinate> =
        lat_lngs.iter().map(|lat_lng| transform.lat_lng_to_screen_coordinate(lat_lng)).collect();
    camera_for_pixels(&pixels, 0.0, transform, padding, margin, max_zoom)
}

/// The center and zoom that fit every point of `pixels`, screen points (y
/// down) of `transform`'s view, with `bulge` pixels around them, inside the
/// view inset by `padding` and `margin`, for a camera with `padding`, at a
/// zoom no higher than `max_zoom` or the transform's limit. Fails as
/// `Map::camera_for_lat_lngs` does.
fn camera_for_pixels(
    pixels: &[ScreenCoordinate],
    bulge: f64,
    transform: &Transform,
    padding: &EdgeInsets,
    margin: &EdgeInsets,
    max_zoom: f64,
) -> Result<CameraOptions, Error> {
    let size = transform.state().view().size();
    let insets = total_insets(padding, margin);
    // Calculate the bounds of the possibly rotated shape with respect to the viewport.
    let mut ne_pixel = ScreenCoordinate::new(f64::NEG_INFINITY, f64::NEG_INFINITY);
    let mut sw_pixel = ScreenCoordinate::new(f64::INFINITY, f64::INFINITY);
    for &pixel in pixels {
        // A NaN pixel moves neither corner.
        sw_pixel.x = if pixel.x < sw_pixel.x { pixel.x } else { sw_pixel.x };
        ne_pixel.x = if ne_pixel.x < pixel.x { pixel.x } else { ne_pixel.x };
        sw_pixel.y = if pixel.y < sw_pixel.y { pixel.y } else { sw_pixel.y };
        ne_pixel.y = if ne_pixel.y < pixel.y { pixel.y } else { ne_pixel.y };
    }
    if bulge != 0.0 {
        sw_pixel = ScreenCoordinate::new(sw_pixel.x - bulge, sw_pixel.y - bulge);
        ne_pixel = ScreenCoordinate::new(ne_pixel.x + bulge, ne_pixel.y + bulge);
    }
    let width = ne_pixel.x - sw_pixel.x;
    let height = ne_pixel.y - sw_pixel.y;

    // Calculate the zoom level.
    let mut min_scale = f64::INFINITY;
    if width > 0.0 || height > 0.0 {
        let mut scale_x = f64::from(size.width) / width;
        let mut scale_y = f64::from(size.height) / height;
        scale_x -= (insets.left() + insets.right()) / width;
        scale_y -= (insets.top() + insets.bottom()) / height;
        min_scale = mln_style::math::fmin(scale_x, scale_y);
    }

    let current_zoom = transform.view().zoom();
    let mut zoom = current_zoom;
    if min_scale > 0.0 {
        zoom = mln_style::math::clamp_f64(
            f64::min(zoom + min_scale.log2(), max_zoom),
            transform.state().min_zoom(),
            transform.state().limits().max_zoom,
        );
    } else {
        tracing::error!(
            target: log_target::GENERAL,
            "Unable to calculate appropriate zoom level for bounds. Vertical or horizontal padding is greater than \
             map's height or width."
        );
    }

    // The camera centers inside its padding, so an uneven margin moves the
    // area's center off the camera's by half the difference, at the new zoom.
    let offset_scale = zoom_scale(current_zoom - zoom);
    let center_pixel = ScreenCoordinate::new(
        f64::midpoint(ne_pixel.x, sw_pixel.x) - (margin.left - margin.right) / 2.0 * offset_scale,
        f64::midpoint(ne_pixel.y, sw_pixel.y) - (margin.top - margin.bottom) / 2.0 * offset_scale,
    );

    Ok(CameraOptions {
        center: Some(transform.screen_coordinate_to_lat_lng(&center_pixel, WrapMode::Wrapped)?),
        zoom: Some(zoom),
        ..Default::default()
    })
}

/// How much to scale the globe for a surface point to land on `target` along
/// one clip axis, or nothing when the equation degenerates. Zooming out also
/// moves the camera along `to_center`, so the point solved for is `vector * t +
/// to_center * (1 - t)`.
fn globe_scale_for_clip_target(
    vector: DVec3,
    to_center: DVec3,
    projection: &DMat4,
    x_axis: bool,
    target: f64,
) -> Option<f64> {
    // The rows of the clip axis and of w.
    let column = projection.row(usize::from(!x_axis));
    let column_z = projection.row(3);

    let vector_dot = vector.dot(column.truncate());
    let vector_dot_z = vector.dot(column_z.truncate());
    let to_center_dot = to_center.dot(column.truncate());
    let to_center_dot_z = to_center.dot(column_z.truncate());

    if to_center_dot + target * vector_dot_z == vector_dot + target * to_center_dot_z
        || column_z[3] * (vector_dot - to_center_dot)
            + column[3] * (to_center_dot_z - vector_dot_z)
            + vector_dot * to_center_dot_z
            == to_center_dot * vector_dot_z
    {
        return None;
    }
    Some(
        (to_center_dot + column[3] - target * to_center_dot_z - target * column_z[3])
            / (to_center_dot - vector_dot - target * to_center_dot_z + target * vector_dot_z),
    )
}

fn keep_smallest_scale(smallest: &mut f64, candidate: Option<f64>) {
    if let Some(candidate) = candidate
        && candidate >= 0.0
        && candidate < *smallest
    {
        *smallest = candidate;
    }
}

/// The camera that fits `lat_lngs` on the globe: fit the flat world first,
/// then scale the globe until every corner and edge midpoint of their
/// bounds is inside the padded viewport at `transform`'s pitch and bearing.
/// Fails as `Map::camera_for_lat_lngs` does.
fn camera_for_lat_lngs_on_globe(
    lat_lngs: &[LatLng],
    transform: &Transform,
    padding: &EdgeInsets,
    margin: &EdgeInsets,
    max_zoom: f64,
) -> Result<CameraOptions, Error> {
    let mut flat = Transform::from_state(transform.state().clone());
    flat.set_projection(ViewProjection::mercator());
    flat.jump_to(&CameraOptions { pitch: Some(0.0), roll: Some(0.0), ..Default::default() });
    let fit = camera_for_lat_lngs_on_screen(lat_lngs, &flat, padding, margin, max_zoom)?;
    let (Some(fit_center), Some(fit_zoom)) = (fit.center, fit.zoom) else {
        return Ok(fit);
    };

    // Solve with the padding and pitch the returned camera is shown with.
    let mut state = transform.state().clone();
    state.place_camera(
        crate::camera::CameraPlacement {
            padding: Some(*padding),
            roll: Some(0.0),
            lat_lng_zoom: Some((UnwrappedLatLng::as_given(fit_center), fit_zoom)),
            ..crate::camera::CameraPlacement::default()
        },
        crate::camera::transform_state::AxisRegimes {
            pitch: crate::camera::transform_state::Regime::Elastic,
            bearing: crate::camera::transform_state::Regime::Elastic,
            ..crate::camera::transform_state::AxisRegimes::RESTING
        },
        None,
    );
    let matrix = state.view().globe_view_projection_matrix();
    let size = state.view().size();
    let width = f64::from(size.width);
    let height = f64::from(size.height);
    // The samples must land inside the padding and the margin.
    let insets = total_insets(padding, margin);
    let left = insets.left() / width * 2.0 - 1.0;
    let right = (width - insets.right()) / width * 2.0 - 1.0;
    let top = insets.top() / height * -2.0 + 1.0;
    let bottom = (height - insets.bottom()) / height * -2.0 + 1.0;

    let mut bounds = LatLngBounds::empty();
    for lat_lng in lat_lngs {
        bounds.extend(lat_lng);
    }
    let west = bounds.west();
    let east = bounds.east();
    let north = bounds.north();
    let south = bounds.south();
    let mid_longitude = west + VerticalPerspectiveProjection::difference_of_angles_degrees(west, east) * 0.5;
    let mid_latitude = north + VerticalPerspectiveProjection::difference_of_angles_degrees(north, south) * 0.5;
    let samples = [
        LatLng::new(north, west)?,
        LatLng::new(north, east)?,
        LatLng::new(south, west)?,
        LatLng::new(south, east)?,
        LatLng::new(mid_latitude, east)?,
        LatLng::new(mid_latitude, west)?,
        LatLng::new(north, mid_longitude)?,
        LatLng::new(south, mid_longitude)?,
    ];
    let to_center = VerticalPerspectiveProjection::surface_vector(&fit_center);

    let mut smallest = f64::INFINITY;
    for sample in &samples {
        let vector = VerticalPerspectiveProjection::surface_vector(sample);
        if left < 0.0 {
            keep_smallest_scale(&mut smallest, globe_scale_for_clip_target(vector, to_center, &matrix, true, left));
        }
        if right > 0.0 {
            keep_smallest_scale(&mut smallest, globe_scale_for_clip_target(vector, to_center, &matrix, true, right));
        }
        if top > 0.0 {
            keep_smallest_scale(&mut smallest, globe_scale_for_clip_target(vector, to_center, &matrix, false, top));
        }
        if bottom < 0.0 {
            keep_smallest_scale(&mut smallest, globe_scale_for_clip_target(vector, to_center, &matrix, false, bottom));
        }
    }
    if !smallest.is_finite() || smallest == 0.0 {
        tracing::warn!(target: log_target::GENERAL, "Unable to fit the bounds on the globe; keeping the flat fit.");
        return Ok(fit);
    }
    Ok(CameraOptions {
        zoom: Some(mln_style::math::clamp_f64(
            f64::min(state.view().zoom() + scale_zoom(smallest), max_zoom),
            state.min_zoom(),
            state.limits().max_zoom,
        )),
        ..fit
    })
}

/// The bounds of the locations at the corners of `transform`'s view and the
/// middles of its edges, in a registered projection, where north needn't be
/// up, the view's north-west corner needn't be the area's, and a parallel
/// can curve past an edge's ends. A pole inside the view where the
/// projection's meridians meet widens them to the pole and every longitude.
/// In a world that wraps, longitudes stay continuous around the wrapped center
/// when `unwrapped` is true; otherwise they stay in `[-180, 180]`, widening to
/// `[-180, 180]` when the view crosses the antimeridian so visible locations
/// near the seam stay inside the bounds. Fails as
/// `Map::lat_lng_bounds_for_camera` does.
fn registered_bounds(transform: &Transform, unwrapped: bool) -> Result<LatLngBounds, Error> {
    let view = transform.state().view();
    let (width, height) = (f64::from(view.size().width), f64::from(view.size().height));
    let wraps = view.world().wraps();
    let shift = if wraps {
        let center = transform
            .screen_coordinate_to_lat_lng(&ScreenCoordinate::new(width / 2.0, height / 2.0), WrapMode::Unwrapped)?;
        (center.longitude() + 180.0).div_euclid(360.0) * 360.0
    } else {
        0.0
    };
    let at = |x: f64, y: f64| -> Result<LatLng, Error> {
        let lat_lng = transform.screen_coordinate_to_lat_lng(&ScreenCoordinate::new(x, y), WrapMode::Unwrapped)?;
        LatLng::with_mode(lat_lng.latitude(), lat_lng.longitude() - shift, WrapMode::Unwrapped)
    };
    let mut bounds = LatLngBounds::hull(at(0.0, 0.0)?, at(width, height)?);
    for (x, y) in [
        (width, 0.0),
        (0.0, height),
        (width / 2.0, 0.0),
        (width, height / 2.0),
        (width / 2.0, height),
        (0.0, height / 2.0),
    ] {
        bounds.extend(&at(x, y)?);
    }

    let world = view.world();
    for latitude in [90.0, -90.0] {
        // Where the meridians meet, the pole is one place whatever the
        // longitude; where they don't, as on a cylindrical projection, it is
        // an edge that the samples already follow. A pole that the
        // projection has no place for is NaN, and is neither.
        let pole = world.world_from_lat_lng(&LatLng::new(latitude, 0.0)?);
        let on_another_meridian = world.world_from_lat_lng(&LatLng::new(latitude, 90.0)?);
        let meridians_meet = (pole.x - on_another_meridian.x).hypot(pole.y - on_another_meridian.y) < 1e-9;
        if meridians_meet && world.has_lat_lng(&pole) && view.world_point_on_screen(&pole) {
            bounds.extend(&LatLng::new(latitude, -180.0)?);
            bounds.extend(&LatLng::new(latitude, 180.0)?);
        }
    }
    if wraps && !unwrapped && (bounds.west() < -180.0 || bounds.east() > 180.0) {
        bounds = LatLngBounds::hull(LatLng::new(bounds.south(), -180.0)?, LatLng::new(bounds.north(), 180.0)?);
    }
    Ok(bounds)
}

/// The bounds the globe shows: the farthest of eight edge points on each side
/// of the center, where points off the planet fall on its horizon, widened to
/// every longitude when a pole is on screen. Fails as
/// `Map::lat_lng_bounds_for_camera` does.
fn globe_bounds(transform: &Transform) -> Result<LatLngBounds, Error> {
    let width = f64::from(transform.state().view().size().width);
    let height = f64::from(transform.state().view().size().height);
    let center = transform.view().center(WrapMode::Wrapped);
    let mut west = 0.0;
    let mut east = 0.0;
    let mut south = 0.0;
    let mut north = 0.0;
    for point in [
        ScreenCoordinate::new(0.0, 0.0),
        ScreenCoordinate::new(width / 2.0, 0.0),
        ScreenCoordinate::new(width, 0.0),
        ScreenCoordinate::new(width, height / 2.0),
        ScreenCoordinate::new(width, height),
        ScreenCoordinate::new(width / 2.0, height),
        ScreenCoordinate::new(0.0, height),
        ScreenCoordinate::new(0.0, height / 2.0),
    ] {
        let lat_lng = transform.screen_coordinate_to_lat_lng(&point, WrapMode::Wrapped)?;
        let longitude =
            VerticalPerspectiveProjection::difference_of_angles_degrees(center.longitude(), lat_lng.longitude());
        let latitude =
            VerticalPerspectiveProjection::difference_of_angles_degrees(center.latitude(), lat_lng.latitude());
        west = f64::min(west, longitude);
        east = f64::max(east, longitude);
        south = f64::min(south, latitude);
        north = f64::max(north, latitude);
    }
    west += center.longitude();
    east += center.longitude();
    south += center.latitude();
    north += center.latitude();

    let on_screen = |pole: &LatLng| {
        // In front of the camera and inside its depth range.
        let (_, clip) =
            VerticalPerspectiveProjection::lat_lng_to_screen_coordinate(transform.state().view(), pole, 0.0);
        if clip[3] <= 0.0 || (clip[2] / clip[3]).abs() >= 1.0 {
            return false;
        }
        let point = transform.lat_lng_to_screen_coordinate(pole);
        !transform.state().view().is_location_occluded(pole)
            && point.x > 0.0
            && point.x < width
            && point.y > 0.0
            && point.y < height
    };
    if on_screen(&LatLng::new(90.0, 0.0)?) {
        north = 90.0;
        west = -180.0;
        east = 180.0;
    }
    if on_screen(&LatLng::new(-90.0, 0.0)?) {
        south = -90.0;
        west = -180.0;
        east = 180.0;
    }
    Ok(LatLngBounds::hull(LatLng::new(south, west)?, LatLng::new(north, east)?))
}

/// Maximum forward ground reach (in multiples of `camera_to_center_distance`)
/// included when clipping a tilted box-zoom rectangle against the horizon.
/// Unclipped everywhere at 0°–60° pitch; prevents extreme 75°–85° horizon boxes
/// from stretching tens of thousands of ground pixels.
const BOX_MAX_GROUND_REACH: f64 = 4.0;

/// Computes the target `(center, zoom)` that fits the screen-space box from
/// `a` to `b` (logical pixels, y down) into the padded viewport of `view` at
/// its current bearing, pitch, and roll, over `ground` when terrain is drawn.
///
/// Returns `None` for degenerate boxes (< 1 px) or boxes that cover no visible
/// ground (such as a box drawn entirely in the sky above the horizon or off
/// the globe).
#[must_use]
pub(crate) fn camera_for_box(
    view: &View,
    ground: Option<&dyn Elevation>,
    a: ScreenCoordinate,
    b: ScreenCoordinate,
) -> Option<(LatLng, f64)> {
    let size = view.size();
    if size.is_empty() || !a.x.is_finite() || !a.y.is_finite() || !b.x.is_finite() || !b.y.is_finite() {
        return None;
    }
    let (x0, x1) = (a.x.min(b.x), a.x.max(b.x));
    let (y0, y1) = (a.y.min(b.y), a.y.max(b.y));
    if x1 - x0 < 1.0 || y1 - y0 < 1.0 {
        return None;
    }

    let padding = view.padding();
    let mut vw = f64::from(size.width) - padding.left - padding.right;
    let mut vh = f64::from(size.height) - padding.top - padding.bottom;
    if vw <= 0.0 || vh <= 0.0 {
        vw = f64::from(size.width);
        vh = f64::from(size.height);
    }

    if view.is_globe() {
        return camera_for_box_globe(view, ground, [x0, x1, y0, y1], (vw, vh));
    }

    let frame = FlatCameraFrame::from_view(view);
    let FlatCameraFrame { sin_p, cos_p, sin_psi, cos_psi, d, .. } = frame;
    if view.params().camera_projection.is_oblique() || sin_p.abs() < 1e-9 {
        let mid = ScreenCoordinate::new(f64::midpoint(x0, x1), f64::midpoint(y0, y1));
        if !view.has_lat_lng_at(&mid, view.center_altitude()) {
            return None;
        }
        let center = lat_lng_for_pixel(view, ground, &mid, WrapMode::Unwrapped).ok()?;
        let zoom_delta = (vw / (x1 - x0)).min(vh / (y1 - y0)).log2();
        return zoom_delta.is_finite().then_some((center, view.zoom() + zoom_delta));
    }

    // Clip the box polygon in unrolled screen space against the visible ground
    // below the horizon (and within `BOX_MAX_GROUND_REACH * d`).
    let v_far = d * (max_mercator_horizon_angle() - view.pitch().abs()).tan() * 0.95;
    let v_reach = d * (BOX_MAX_GROUND_REACH * cos_p) / (BOX_MAX_GROUND_REACH * sin_p + 1.0);
    let v_limit = v_far.min(v_reach);

    let screen_corners = [
        ScreenCoordinate::new(x0, y0),
        ScreenCoordinate::new(x1, y0),
        ScreenCoordinate::new(x1, y1),
        ScreenCoordinate::new(x0, y1),
    ];
    let unrolled_corners = screen_corners.map(|p| frame.to_unrolled(&p));
    let clipped = clip_polygon_v_le(&unrolled_corners, v_limit);

    let mut ground_points = Vec::with_capacity(5);
    if clipped.len() >= 3 {
        let (mut u_min, mut u_max) = (f64::INFINITY, f64::NEG_INFINITY);
        let (mut v_min, mut v_max) = (f64::INFINITY, f64::NEG_INFINITY);
        for &(u, v) in &clipped {
            u_min = u_min.min(u);
            u_max = u_max.max(u);
            v_min = v_min.min(v);
            v_max = v_max.max(v);
        }
        if u_max - u_min < 1.0 && v_max - v_min < 1.0 {
            return None;
        }
        let center_alt = view.center_altitude();
        for &(u, v) in &clipped {
            let pt = frame.to_screen(u, v);
            if let Some(hit) = ground.and_then(|g| view.ground_at_pixel(&pt, g)) {
                ground_points.push(hit.location(view.world(), WrapMode::Unwrapped));
            } else if view.has_lat_lng_at(&pt, center_alt)
                && let Ok(ll) = view.location_at_pixel(&pt, center_alt, WrapMode::Unwrapped)
            {
                ground_points.push(ll);
            }
        }
    } else if let Some(ground) = ground {
        // A box above the sea-level horizon may still cover a tall mountain peak.
        let samples = [
            screen_corners[0],
            screen_corners[1],
            screen_corners[2],
            screen_corners[3],
            ScreenCoordinate::new(f64::midpoint(x0, x1), f64::midpoint(y0, y1)),
        ];
        for pt in samples {
            if let Some(hit) = view.ground_at_pixel(&pt, ground) {
                ground_points.push(hit.location(view.world(), WrapMode::Unwrapped));
            }
        }
    }

    if ground_points.len() < 2 {
        return None;
    }

    // Project ground vertices into the camera's unrolled ground-pixel basis
    // (`gx` right along horizon, `gy` forward along the camera sight line).
    let scale = view.scale();
    let world = view.world();
    let center_world = world.project(&view.center(WrapMode::Unwrapped), scale);
    let (sin_b, cos_b) = view.upright_bearing_rad().sin_cos();
    let (mut gx_min, mut gx_max) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut gy_min, mut gy_max) = (f64::INFINITY, f64::NEG_INFINITY);
    let mut ground_xy = Vec::with_capacity(ground_points.len());
    for ll in &ground_points {
        let p = world.project(ll, scale);
        let (wx, wy) = (p.x - center_world.x, p.y - center_world.y);
        let gx = wx * cos_b + wy * sin_b;
        let gy = wx * sin_b - wy * cos_b;
        ground_xy.push((gx, gy));
        gx_min = gx_min.min(gx);
        gx_max = gx_max.max(gx);
        gy_min = gy_min.min(gy);
        gy_max = gy_max.max(gy);
    }

    let gx_mid = f64::midpoint(gx_min, gx_max);
    let gy_mid = f64::midpoint(gy_min, gy_max);
    if !(gx_max > gx_min || gy_max > gy_min) {
        return None;
    }

    let wx_mid = gx_mid * cos_b + gy_mid * sin_b;
    let wy_mid = gx_mid * sin_b - gy_mid * cos_b;
    let target_center = world
        .unproject(&Point::new(center_world.x + wx_mid, center_world.y + wy_mid), scale, WrapMode::Unwrapped)
        .ok()?;

    let relative: Vec<(f64, f64, f64)> =
        ground_xy.into_iter().map(|(gx, gy)| (gx - gx_mid, gy - gy_mid, 0.0)).collect();
    let fit_scale = perspective_box_scale(&relative, (0.5 * vw, 0.5 * vh), d, (sin_p, cos_p), (sin_psi, cos_psi))?;
    Some((target_center, view.zoom() + fit_scale.log2()))
}

/// Clips a convex polygon in `(u, v)` coordinates against `v <= v_max`.
fn clip_polygon_v_le(polygon: &[(f64, f64)], v_max: f64) -> Vec<(f64, f64)> {
    let mut out = Vec::with_capacity(polygon.len() + 1);
    let len = polygon.len();
    for i in 0..len {
        let a = polygon[i];
        let b = polygon[(i + 1) % len];
        let a_in = a.1 <= v_max;
        let b_in = b.1 <= v_max;
        if a_in {
            out.push(a);
        }
        if a_in != b_in {
            let t = (v_max - a.1) / (b.1 - a.1);
            out.push((a.0 + (b.0 - a.0) * t, v_max));
        }
    }
    out
}

/// Scale factor `s = 2^delta_zoom` that fits every 3D point `(gx, gy, gz)`
/// (relative to the target center in the unrolled camera ground basis, with
/// `gz = 0` on a flat plane and `gz <= 0` for spherical depth on a globe)
/// inside the actual padded viewport `|sx| <= half_w, |sy| <= half_h` at focal
/// length `d`, pitch `(sin_p, cos_p)`, and roll `(sin_psi, cos_psi)`.
fn perspective_box_scale(
    points: &[(f64, f64, f64)],
    (half_w, half_h): (f64, f64),
    d: f64,
    (sin_p, cos_p): (f64, f64),
    (sin_psi, cos_psi): (f64, f64),
) -> Option<f64> {
    let mut s = f64::INFINITY;
    for &(gx, gy, gz) in points {
        // Screen offset `(sx, sy)` from padded center is
        // `(ax * s / (d + b * s), ay * s / (d + b * s))`, so each viewport
        // edge constraint is linear in `s`.
        let y_pitched = gy * cos_p + gz * sin_p;
        let ax = d * (gx * cos_psi - y_pitched * sin_psi);
        let ay = d * (gx * sin_psi + y_pitched * cos_psi);
        let b = gy * sin_p - gz * cos_p;
        let denom_x = ax.abs() - half_w * b;
        if denom_x > 0.0 {
            s = s.min(d * half_w / denom_x);
        }
        let denom_y = ay.abs() - half_h * b;
        if denom_y > 0.0 {
            s = s.min(d * half_h / denom_y);
        }
    }
    (s.is_finite() && s > 0.0).then_some(s)
}

/// Globe path of [`camera_for_box`]: samples the box against the planet surface
/// (including the planet disk when contained inside the box, plus limb
/// intersections for edges straddling the horizon) and fits the resulting
/// surface patch into the padded viewport.
fn camera_for_box_globe(
    view: &View,
    ground: Option<&dyn Elevation>,
    [x0, x1, y0, y1]: [f64; 4],
    (vw, vh): (f64, f64),
) -> Option<(LatLng, f64)> {
    let height = view.center_altitude();
    let sample_globe = |pt: ScreenCoordinate| -> Option<DVec3> {
        if let Some(hit) = ground.and_then(|g| view.ground_at_pixel(&pt, g)) {
            let ll = hit.location(view.world(), WrapMode::Unwrapped);
            return Some(VerticalPerspectiveProjection::surface_vector(&ll));
        }
        if !VerticalPerspectiveProjection::screen_coordinate_hits_globe(view, &pt, height) {
            return None;
        }
        let ll = VerticalPerspectiveProjection::screen_coordinate_to_lat_lng(view, &pt, height, WrapMode::Unwrapped)?;
        Some(VerticalPerspectiveProjection::surface_vector(&ll))
    };

    let bisect_limb = |mut in_pt: ScreenCoordinate, mut out_pt: ScreenCoordinate, mut last_hit: DVec3| -> DVec3 {
        for _ in 0..10 {
            let mid = ScreenCoordinate::new(f64::midpoint(in_pt.x, out_pt.x), f64::midpoint(in_pt.y, out_pt.y));
            if let Some(v) = sample_globe(mid) {
                in_pt = mid;
                last_hit = v;
            } else {
                out_pt = mid;
            }
        }
        last_hit
    };

    let corners = [
        ScreenCoordinate::new(x0, y0),
        ScreenCoordinate::new(x1, y0),
        ScreenCoordinate::new(x1, y1),
        ScreenCoordinate::new(x0, y1),
    ];
    let mids = [
        ScreenCoordinate::new(f64::midpoint(x0, x1), y0),
        ScreenCoordinate::new(x1, f64::midpoint(y0, y1)),
        ScreenCoordinate::new(f64::midpoint(x0, x1), y1),
        ScreenCoordinate::new(x0, f64::midpoint(y0, y1)),
        ScreenCoordinate::new(f64::midpoint(x0, x1), f64::midpoint(y0, y1)),
    ];

    let corner_hits = corners.map(sample_globe);
    let mut vectors: Vec<DVec3> = corner_hits.into_iter().flatten().collect();
    for mid in mids {
        if let Some(v) = sample_globe(mid) {
            vectors.push(v);
        }
    }
    // For edges straddling the globe limb, bisect to find the limb crossing.
    for i in 0..4 {
        let j = (i + 1) % 4;
        if let (Some(hit), None) = (corner_hits[i], corner_hits[j]) {
            vectors.push(bisect_limb(corners[i], corners[j], hit));
        } else if let (None, Some(hit)) = (corner_hits[i], corner_hits[j]) {
            vectors.push(bisect_limb(corners[j], corners[i], hit));
        }
    }
    // When any corner misses the globe (straddling or enclosing the planet
    // disk at low zoom), probe the point in the box closest to the sub-camera
    // disk center and cast to the four box edges.
    if corner_hits.iter().any(Option::is_none) {
        let sub_cam = view.globe_camera_position();
        if sub_cam.length_squared() > 1e-12
            && let Some(sub_ll) = VerticalPerspectiveProjection::surface_vector_to_lat_lng(sub_cam.normalize())
        {
            let (sub_screen, _) = VerticalPerspectiveProjection::lat_lng_to_screen_coordinate(view, &sub_ll, height);
            let closest = ScreenCoordinate::new(sub_screen.x.clamp(x0, x1), sub_screen.y.clamp(y0, y1));
            if let Some(hit) = sample_globe(closest) {
                vectors.push(hit);
                for edge_pt in [
                    ScreenCoordinate::new(x0, closest.y),
                    ScreenCoordinate::new(x1, closest.y),
                    ScreenCoordinate::new(closest.x, y0),
                    ScreenCoordinate::new(closest.x, y1),
                ] {
                    if let Some(v) = sample_globe(edge_pt) {
                        vectors.push(v);
                    } else {
                        let limb = bisect_limb(closest, edge_pt, hit);
                        vectors.push(limb);
                        // Keep the midpoint so the sphere's bulge between
                        // center and limb constrains the target zoom.
                        let mid = hit + limb;
                        if mid.length_squared() > 1e-12 {
                            vectors.push(mid.normalize());
                        }
                    }
                }
            }
        }
    }

    if vectors.len() < 2 {
        return None;
    }

    let size = view.size();
    let d = 0.5 * f64::from(size.height) / (view.perspective_fov() / 2.0).tan();
    let view_center = view.center(WrapMode::Unwrapped);
    let view_center_vec = VerticalPerspectiveProjection::surface_vector(&view_center);
    let radius_px =
        VerticalPerspectiveProjection::globe_radius_pixels(world_size(view.scale()), view_center.latitude());
    let max_arc = (BOX_MAX_GROUND_REACH * d / radius_px).min(std::f64::consts::FRAC_PI_2);

    // Pull horizon-grazing points at high zoom inside `BOX_MAX_GROUND_REACH * d`.
    for v in &mut vectors {
        let angle = view_center_vec.cross(*v).length().atan2(view_center_vec.dot(*v));
        if angle > max_arc && angle > 1e-9 {
            let t = max_arc / angle;
            let sin_a = angle.sin();
            *v = (view_center_vec * (((1.0 - t) * angle).sin() / sin_a) + *v * ((t * angle).sin() / sin_a)).normalize();
        }
    }

    let sum = vectors.iter().copied().fold(DVec3::ZERO, |acc, v| acc + v);
    if sum.length_squared() < 1e-12 {
        return None;
    }
    let mean_ll = VerticalPerspectiveProjection::surface_vector_to_lat_lng(sum.normalize())?;
    let (sin_b, cos_b) = view.bearing_rad().sin_cos();

    // Center on the geodesic bounding-box midpoint in `mean`'s camera-aligned
    // frame (using `atan2` on the tangent projection so large whole-planet
    // spans don't fold past 90° and zoom 24+ spans stay numerically exact).
    let (mean_right, mean_forward, mean_up) = globe_camera_basis(&mean_ll, (-sin_b, cos_b));
    let (mut mx_min, mut mx_max) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut my_min, mut my_max) = (f64::INFINITY, f64::NEG_INFINITY);
    for &v in &vectors {
        let delta = v - mean_up;
        let (dx, dy) = (delta.dot(mean_right), delta.dot(mean_forward));
        let r_sin = dx.hypot(dy);
        let scale = if r_sin > 0.0 { r_sin.atan2(mean_up.dot(v)) / r_sin } else { 1.0 };
        let (x, y) = (dx * scale, dy * scale);
        mx_min = mx_min.min(x);
        mx_max = mx_max.max(x);
        my_min = my_min.min(y);
        my_max = my_max.max(y);
    }
    if !(mx_max > mx_min || my_max > my_min) {
        return None;
    }

    let (mx, my) = (f64::midpoint(mx_min, mx_max), f64::midpoint(my_min, my_max));
    let m = mx.hypot(my);
    let target_vec = if m > 0.0 {
        let dir = mean_right * (mx / m) + mean_forward * (my / m);
        (mean_up * m.cos() + dir * m.sin()).normalize()
    } else {
        mean_up
    };
    let target_center = VerticalPerspectiveProjection::surface_vector_to_lat_lng(target_vec)?;

    // Express the 3D sphere vectors in the target center's local frame (matching
    // `VerticalPerspectiveProjection::globe_view_projection_matrix`). For unit
    // vectors, `v · up - 1 = -0.5 * |v - up|²`, exact at all zoom levels.
    let (target_right, target_forward, target_up) = globe_camera_basis(&target_center, (-sin_b, cos_b));
    let radius_scale = radius_px * (1.0 + height / VerticalPerspectiveProjection::GLOBE_RADIUS_METERS);
    let relative: Vec<(f64, f64, f64)> = vectors
        .iter()
        .map(|&v| {
            let delta = v - target_up;
            (
                delta.dot(target_right) * radius_scale,
                delta.dot(target_forward) * radius_scale,
                -0.5 * delta.length_squared() * radius_scale,
            )
        })
        .collect();

    let (sin_p, cos_p) = view.pitch().sin_cos();
    let (sin_psi, cos_psi) = (view.roll() - view.north_orientation_angle()).sin_cos();
    let fit_scale = perspective_box_scale(&relative, (0.5 * vw, 0.5 * vh), d, (sin_p, cos_p), (sin_psi, cos_psi))?;
    Some((target_center, view.zoom_at_latitude(target_center.latitude()) + fit_scale.log2()))
}

/// Camera-aligned `(right, forward, up)` orthonormal basis on the unit sphere
/// at `center`, matching `VerticalPerspectiveProjection::globe_view_projection_matrix`.
fn globe_camera_basis(center: &LatLng, (sin_a, cos_a): (f64, f64)) -> (DVec3, DVec3, DVec3) {
    let lat = mln_style::math::deg2rad(center.latitude());
    let lng = mln_style::math::deg2rad(center.longitude());
    let east = DVec3::new(lng.cos(), 0.0, -lng.sin());
    let north = DVec3::new(-lng.sin() * lat.sin(), lat.cos(), -lng.cos() * lat.sin());
    let up = VerticalPerspectiveProjection::surface_vector(center);
    (east * cos_a + north * sin_a, north * cos_a - east * sin_a, up)
}
