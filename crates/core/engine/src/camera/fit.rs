//! Camera bounds fitting and visible-bounds queries for flat and globe views.

use glam::{DMat2, DVec2, DVec3, DVec4};
use mln_style::error::Error;
use mln_style::geo::{LatLng, LatLngBounds, WrapMode};
use mln_style::geometry::Point;
use mln_style::size::Size;

use crate::camera::transform::Transform;
use crate::camera::transform::anchor::FlatCameraFrame;
use crate::camera::view::{Pose, ViewParams, max_mercator_horizon_angle};
use crate::camera::view_converter::lat_lng_for_pixel;
use crate::camera::{CameraOptions, Elevation, MercatorZoom, VerticalPerspectiveProjection, View};
use crate::geo::{EdgeInsets, ScreenCoordinate};
use crate::log_target;

/// How far past a line across the view, in pixels, a sample may draw.
/// Rounding puts a sample that lies on the line a hair to either side of it,
/// as it does the center itself where the focal point is on the frame's
/// edge.
const EDGE_SLACK: f64 = 1e-7;

/// The share of the scale that brings a sample to the planet's horizon that
/// a fit stops short of it, so that rounding leaves the sample on the side
/// the view draws.
const HORIZON_MARGIN: f64 = 1e-9;

/// The bounds of the area `transform` shows; when `unwrapped` is true, corners
/// are unwrapped toward the center so bounds can cross the antimeridian.
pub(crate) fn lat_lng_bounds_for_transform(transform: &Transform, unwrapped: bool) -> Result<LatLngBounds, Error> {
    if transform.state().view().is_globe() {
        return globe_bounds(transform);
    }
    planar_bounds(transform, unwrapped)
}

/// The camera that fits `bounds` in `transform`'s view as
/// [`camera_for_lat_lngs`] fits locations: on the flat map, its samples in
/// the world square, grown by how far its edges curve between them; on the
/// globe, its corners and the middles of its edges, between which its edges
/// bulge, around its center.
pub(crate) fn camera_for_lat_lng_bounds(
    bounds: &LatLngBounds,
    transform: &Transform,
    margin: &EdgeInsets,
    center: Option<LatLng>,
    max_zoom: f64,
) -> Result<CameraOptions, Error> {
    let view = transform.view();
    if view.is_globe() {
        let (west, east, north, south) = (bounds.west(), bounds.east(), bounds.north(), bounds.south());
        let middle = bounds.center();
        let samples = [
            LatLng::new(north, west)?,
            LatLng::new(north, east)?,
            LatLng::new(south, west)?,
            LatLng::new(south, east)?,
            LatLng::new(middle.latitude(), east)?,
            LatLng::new(middle.latitude(), west)?,
            LatLng::new(north, middle.longitude())?,
            LatLng::new(south, middle.longitude())?,
        ];
        return camera_for_lat_lngs_on_globe(&samples, center.unwrap_or(middle), transform, margin, max_zoom);
    }
    let samples = view.world().lng_lat_box_samples(bounds);
    camera_for_world_points(&samples.points, samples.bulge, transform, margin, center, max_zoom)
}

/// The camera at `transform`'s focus, bearing and pitch that draws `center`
/// at the focal point and `lat_lngs` inside the visible area less `margin`,
/// at the highest zoom that keeps them there and on the ground the view
/// draws, no higher than `max_zoom`, within the transform's limits. A
/// location that no zoom shows there gets the lowest.
///
/// Without `center`, the camera's center is the one that puts the
/// locations' middle at the focal point: on the flat map
/// [`center_of_picture`]'s, which draws the middle of the box around them
/// there, and on the globe [`middle_on_globe`]'s, their middle on the
/// ground, or the view's center where they have none.
///
/// Fails where the visible area less `margin` is empty or the focal point is
/// outside it.
pub(crate) fn camera_for_lat_lngs(
    lat_lngs: &[LatLng],
    transform: &Transform,
    margin: &EdgeInsets,
    center: Option<LatLng>,
    max_zoom: f64,
) -> Result<CameraOptions, Error> {
    if lat_lngs.is_empty() {
        return Ok(CameraOptions::default());
    }
    let view = transform.view();
    if view.is_globe() {
        let center = center.unwrap_or_else(|| {
            let places: Vec<DVec3> = lat_lngs.iter().map(VerticalPerspectiveProjection::surface_vector).collect();
            middle_on_globe(&places, view.bearing_rad())
                .map_or_else(|| view.center(WrapMode::Unwrapped), |(middle, _)| middle)
        });
        return camera_for_lat_lngs_on_globe(lat_lngs, center, transform, margin, max_zoom);
    }
    let world = view.world();
    let points: Vec<Point<f64>> = lat_lngs.iter().map(|lat_lng| world.world_from_lat_lng(lat_lng)).collect();
    camera_for_world_points(&points, 0.0, transform, margin, center, max_zoom)
}

/// The camera that fits `points` of the flat map's world square, at sea
/// level, each grown by `bulge` world units on every side, as
/// [`camera_for_lat_lngs`] fits locations.
fn camera_for_world_points(
    points: &[Point<f64>],
    bulge: f64,
    transform: &Transform,
    margin: &EdgeInsets,
    center: Option<LatLng>,
    max_zoom: f64,
) -> Result<CameraOptions, Error> {
    let pixels = |view: &View| -> Vec<DVec4> {
        points.iter().map(|point| view.world_to_homogeneous_pixel(point, 0.0)).collect()
    };
    let draw = |view: &View| {
        let (place, height) = (view.center_world(), view.center_altitude());
        let center = view.world_to_homogeneous_pixel(&place, height);
        let across = |dx, dy| view.world_to_homogeneous_pixel(&Point::new(place.x + dx, place.y + dy), height) - center;
        let drawn = Drawn {
            center,
            samples: pixels(view),
            bulge: [across(bulge, 0.0), across(0.0, bulge)],
            reach: f64::INFINITY,
        };
        // The view draws sea level as far up the map as its horizon, a line
        // across it.
        let up = view.up_the_map() * DVec2::new(1.0, -1.0);
        let focal = view.focal_point();
        let horizon = up.dot(DVec2::new(focal.x, focal.y)) + view.sea_level_reach();
        Drawn { reach: drawn.scale_inside(&[Side::of_line(-up, -horizon)]), ..drawn }
    };
    // Looking straight down, a camera draws the map to scale, so the middle
    // of the box around the samples there is the place in the middle of
    // them. From zoom 0 above sea level, every sample is in front of it.
    let middle = || {
        let view = transform.view();
        let pose = Pose { pitch: 0.0, center_altitude: 0.0, scale: 1.0, ..view.params().pose };
        let overhead = View::new(ViewParams { pose, ..view.params().clone() });
        let (min, max) = pixels(&overhead)
            .iter()
            .map(|sample| sample.truncate().truncate() / sample.w)
            .fold((DVec2::INFINITY, DVec2::NEG_INFINITY), |(min, max), pixel| (min.min(pixel), max.max(pixel)));
        let middle = (min + max) * 0.5;
        overhead.screen_coordinate_to_lat_lng_at(&ScreenCoordinate::new(middle.x, middle.y), 0.0, WrapMode::Unwrapped)
    };
    let center = if let Some(center) = center {
        center
    } else {
        let middle = middle()?;
        center_of_picture(points, transform, margin, middle, max_zoom).unwrap_or(middle)
    };
    fit(transform, margin, center, max_zoom, draw)
}

/// The center of the camera at `transform`'s focus, bearing and pitch that
/// draws the middle of the box around `points` of the flat map's world
/// square, at sea level, at the focal point, at the highest zoom that keeps
/// the box inside the visible area less `margin` and the points in front of
/// the near plane and under the horizon, no higher than `max_zoom` or the
/// transform's highest. `None` where `middle`, the area's middle on the
/// ground, is that center: looking straight down, where the camera draws
/// the map to scale, and where the focal point has no room beside it in the
/// frame, the horizon is at or below the focal point, or the center has no
/// location.
///
/// [`fit`] finds the zoom around this center: a little lower where the
/// area strays from its samples, and higher where the transform's lowest
/// zoom stops it, and the middle of the box is then off the focal point. So
/// it is, a little, under a center above sea level, which draws as many
/// pixels up as the scale at its latitude makes its altitude: the cameras
/// here take `middle`'s.
///
/// The cameras that draw the area with its middle at the focal point are
/// one for each depth ([`Picture::middle`]), and the nearest of them that
/// the frame allows is at a depth that the area's outermost samples give
/// ([`Picture::depth`]). Where that one is past the highest zoom or puts a
/// point behind the near plane or over the horizon, the fit is the camera
/// farther back that just isn't, between a depth that is too near and one
/// that isn't.
fn center_of_picture(
    points: &[Point<f64>],
    transform: &Transform,
    margin: &EdgeInsets,
    middle: LatLng,
    max_zoom: f64,
) -> Option<LatLng> {
    let state = transform.state();
    let base = state.view();
    if base.pitch() == 0.0 {
        return None;
    }
    let focal = base.focal_point();
    let room = base.visible_area().inset(margin).centered_on(focal)?;
    let reach = base.sea_level_reach();
    if !reach.is_finite() || reach <= 0.0 {
        return None;
    }
    let view = from_afar(transform, middle);
    let (place, height) = (view.center_world(), view.center_altitude());
    let center_pixel = view.world_to_homogeneous_pixel(&place, height);
    let near_ratio = 2.0 * base.near_z() / center_pixel.w;
    if !near_ratio.is_finite() || near_ratio >= 1.0 {
        return None;
    }
    let about = |pixel: DVec4| DVec3::new(pixel.x - focal.x * pixel.w, pixel.y - focal.y * pixel.w, pixel.w);
    let picture = Picture {
        samples: points.iter().map(|point| about(view.world_to_homogeneous_pixel(point, 0.0) - center_pixel)).collect(),
    };
    // What moving the center the width of the world square along each of
    // its axes takes from every sample.
    let across = [DVec2::X, DVec2::Y].map(|step| {
        about(view.world_to_homogeneous_pixel(&Point::new(place.x + step.x, place.y + step.y), height) - center_pixel)
    });
    let moved = DMat2::from_cols(across[0].truncate(), across[1].truncate()).inverse();
    if !moved.is_finite() {
        return None;
    }
    // The view draws a sample while it is no farther up the map from the
    // focal point than sea level reaches: the camera's `reach * depth +
    // up . place` is at least what the sample that needs the most does.
    let up = base.up_the_map() * DVec2::new(1.0, -1.0);
    let past = |sample: DVec3| up.dot(sample.truncate()) - reach * sample.z;
    let horizon = picture.samples.iter().map(|sample| past(*sample)).fold(f64::NEG_INFINITY, f64::max);
    // Every sample must stay at least twice the near plane in front of the
    // camera: `sample.z + depth >= near_ratio * center`.
    let nearest = picture.samples.iter().map(|sample| sample.z).fold(f64::INFINITY, f64::min);
    // A camera's center is as deep at every zoom, in pixels at that zoom.
    let closest = center_pixel.w / state.domain().zoom(0.0, false).clamp_resting(max_zoom).exp2();
    // How far the camera at a depth moves the center, and how much nearer
    // the highest zoom, the horizon and the near plane would let it stand.
    let camera = |depth: f64| {
        let place = DVec2::new(picture.middle(0, depth), picture.middle(1, depth));
        let offset = moved * place;
        let center = depth + across[0].z * offset.x + across[1].z * offset.y;
        let spare = (center - closest)
            .min(depth + (up.dot(place) - horizon) / reach)
            .min((depth + nearest - near_ratio * center) / (1.0 - near_ratio));
        (offset, spare)
    };

    let depth = f64::max(picture.depth(0, 0.5 * room.width()), picture.depth(1, 0.5 * room.height()));
    let (mut offset, spare) = camera(depth);
    if spare < 0.0 {
        // A camera far enough back is within every limit, as it draws the
        // area small at the focal point.
        let (mut near, mut back) = ((depth, spare), -spare);
        let mut far = loop {
            let next = depth + back;
            if !next.is_finite() {
                return None;
            }
            let (at, spare) = camera(next);
            let too_near = spare < 0.0;
            if !too_near {
                offset = at;
                break (next, spare);
            }
            back *= 2.0;
        };
        // Regula falsi keeps the camera that just meets the limits between
        // the two depths, and steps to where the line through what they
        // spare crosses zero. The Illinois rule halves what an end spares
        // when it stays for a second step, so that neither end stays for
        // good and the steps close in faster than halving does.
        let mut last = None;
        loop {
            let depth = near.0 + (far.0 - near.0) * (-near.1 / (far.1 - near.1));
            if !(near.0 < depth && depth < far.0) {
                break;
            }
            let (at, spare) = camera(depth);
            let too_near = spare < 0.0;
            let (end, other) = if too_near {
                (&mut near, &mut far)
            } else {
                offset = at;
                (&mut far, &mut near)
            };
            *end = (depth, spare);
            if last.replace(too_near) == Some(too_near) {
                other.1 *= 0.5;
            }
        }
    }
    view.world().lat_lng_from_world(&Point::new(place.x + offset.x, place.y + offset.y)).ok()
}

/// How an area draws for every camera that looks the way one view does,
/// which a fit's choice of center and zoom moves without turning.
///
/// Such a camera is a place in the view: how far across and down the screen
/// and how deep it stands from the view's camera. It draws a sample `(x -
/// across) / (z + depth)` pixels right of the focal point and `(y - down) /
/// (z + depth)` below it, so a sample is within `half` pixels of the focal
/// point along an axis while `half * (z + depth)` is at least its distance
/// from the camera along that axis: each side of a box around the focal
/// point bounds the camera's place linearly.
struct Picture {
    /// What each sample's homogeneous pixel adds to the center's: `x` and `y`
    /// from the focal point, as `x - focal.x * w`, and `z` its depth `w`.
    samples: Vec<DVec3>,
}

impl Picture {
    /// What the sides of a box `half` pixels either side of the focal point
    /// along `axis` ask of a camera for the area to draw inside them, and
    /// how fast that grows with `half`: the side before the focal point the
    /// least `half * depth - place` and the side past it the least `half *
    /// depth + place`, of a camera at `place` along the axis.
    ///
    /// Each is convex in `half`: the most of what the samples ask, each a
    /// line in `half`.
    fn sides(&self, axis: usize, half: f64) -> [(f64, f64); 2] {
        let mut sides = [(f64::NEG_INFINITY, 0.0); 2];
        for sample in &self.samples {
            let (along, deep) = (sample[axis], half * sample.z);
            if -along - deep > sides[0].0 {
                sides[0] = (-along - deep, -sample.z);
            }
            if along - deep > sides[1].0 {
                sides[1] = (along - deep, -sample.z);
            }
        }
        sides
    }

    /// The depth of the nearest camera that draws the area within `half`
    /// pixels either side of the focal point along `axis`: the one that
    /// meets what both sides ask with nothing to spare.
    fn depth(&self, axis: usize, half: f64) -> f64 {
        let [before, past] = self.sides(axis, half);
        (before.0 + past.0) / (2.0 * half)
    }

    /// The place along `axis` of the camera at `depth` that draws the middle
    /// of the area at the focal point: the one for which the smallest box
    /// around the focal point that holds the area touches it on both sides.
    ///
    /// That box is the smallest whose sides ask no more than `2 * half *
    /// depth` between them. The steps climb to it along tangents, which
    /// never rise above a convex function, so no step passes it. The
    /// function is straight between the half-sizes where another sample
    /// becomes the outermost, so a step either ends the climb or leaves one
    /// of those pieces for good.
    fn middle(&self, axis: usize, depth: f64) -> f64 {
        let mut half = 0.0;
        loop {
            let [before, past] = self.sides(axis, half);
            let short = before.0 + past.0 - 2.0 * half * depth;
            let next = half - short / (before.1 + past.1 - 2.0 * depth);
            if !(half < next && next < f64::INFINITY) {
                return (past.0 - before.0) / 2.0;
            }
            half = next;
        }
    }
}

/// The camera that fits `lat_lngs` on the globe around `center` as
/// [`camera_for_lat_lngs`] fits them.
fn camera_for_lat_lngs_on_globe(
    lat_lngs: &[LatLng],
    center: LatLng,
    transform: &Transform,
    margin: &EdgeInsets,
    max_zoom: f64,
) -> Result<CameraOptions, Error> {
    fit(transform, margin, center, max_zoom, |view| {
        let homogeneous_pixel = |lat_lng: &LatLng, height: f64| {
            let (_, clip) = VerticalPerspectiveProjection::lat_lng_to_screen_coordinate(view, lat_lng, height);
            let Size { width, height } = view.size();
            DVec4::new(
                f64::midpoint(clip.w, clip.x) * f64::from(width),
                f64::midpoint(clip.w, -clip.y) * f64::from(height),
                clip.z,
                clip.w,
            )
        };
        // In unit-sphere space, scaling the map about its center by `s` keeps
        // the camera's offset from the center and scales a sample's. The
        // sample faces the camera while the camera is above its horizon:
        // while `(camera - center - s * (sample - center)) . sample` is
        // positive.
        let camera = view.globe_camera_position();
        let center = VerticalPerspectiveProjection::surface_vector(&view.center(WrapMode::Unwrapped))
            * (1.0 + view.center_altitude() / VerticalPerspectiveProjection::GLOBE_RADIUS_METERS);
        let reach = lat_lngs
            .iter()
            .map(|sample| {
                let up = VerticalPerspectiveProjection::surface_vector(sample);
                let (room, approach) = ((camera - center).dot(up), (up - center).dot(up));
                if approach > 0.0 { room * (1.0 - HORIZON_MARGIN) / approach } else { f64::INFINITY }
            })
            .fold(f64::INFINITY, f64::min);
        Drawn {
            center: homogeneous_pixel(&view.center(WrapMode::Unwrapped), view.center_altitude()),
            samples: lat_lngs.iter().map(|sample| homogeneous_pixel(sample, 0.0)).collect(),
            bulge: [DVec4::ZERO; 2],
            reach,
        }
    })
}

/// A plane through what a view draws and the side of it that is inside:
/// the homogeneous pixels where `normal . pixel` is at least `offset`.
struct Side {
    normal: DVec4,
    offset: f64,
}

impl Side {
    /// The side of a line across the view that `normal` points to: the
    /// pixels where `normal . pixel` is at least `offset`, less
    /// [`EDGE_SLACK`].
    fn of_line(normal: DVec2, offset: f64) -> Self {
        Self { normal: normal.extend(0.0).extend(EDGE_SLACK - offset), offset: 0.0 }
    }
}

/// Where an area that a camera fits draws in a view, in homogeneous pixels.
struct Drawn {
    /// The center's.
    center: DVec4,
    /// The samples of the area.
    samples: Vec<DVec4>,
    /// How far the area may stray from each sample in any direction in the
    /// world, as what two perpendicular displacements of that length add to a
    /// homogeneous pixel.
    bulge: [DVec4; 2],
    /// The most the map may scale about its center before a sample passes
    /// the horizon, where the view stops drawing the ground: 0 or less where
    /// one is past it at every scale.
    reach: f64,
}

impl Drawn {
    /// The most the map may scale about its center before the area leaves
    /// the inside of one of `sides`: infinity where none limits it. Scaling
    /// the map about its center moves a place's homogeneous pixel along the
    /// line from the center's through its own, so each side limits the scale
    /// linearly.
    fn scale_inside(&self, sides: &[Side]) -> f64 {
        let mut scale = f64::INFINITY;
        for side in sides {
            let room = side.normal.dot(self.center) - side.offset;
            // The farthest toward the side that the area strays from a sample.
            let stray = side.normal.dot(self.bulge[0]).hypot(side.normal.dot(self.bulge[1]));
            for sample in &self.samples {
                // At scale `s` a place is `room - s * approach` inside.
                let approach = stray - side.normal.dot(*sample - self.center);
                if approach > 0.0 {
                    scale = scale.min(room / approach);
                }
            }
        }
        scale
    }
}

/// The camera at `transform`'s focus, bearing and pitch that draws `center`
/// at the focal point and the samples `draw` gives for a view inside its
/// visible area less `margin`, as [`camera_for_lat_lngs`] fits locations.
fn fit(
    transform: &Transform,
    margin: &EdgeInsets,
    center: LatLng,
    max_zoom: f64,
    draw: impl Fn(&View) -> Drawn,
) -> Result<CameraOptions, Error> {
    let state = transform.state();
    let base = state.view();
    let frame = base.visible_area().inset(margin);
    if !frame.contains(base.focal_point()) {
        return Err(Error::invalid_argument(
            "camera fit margin must leave room for the focal point in the visible area",
        ));
    }
    // The sides of the frame keep a sample in front of the camera, not in
    // front of its near plane. A view's matrix gives a place twice its near
    // plane away a clip depth above 0, where every backend draws it.
    let near = if base.is_globe() { VerticalPerspectiveProjection::near_z(base) } else { base.near_z() };
    let sides = [
        Side::of_line(DVec2::X, frame.left),
        Side::of_line(DVec2::NEG_X, -frame.right),
        Side::of_line(DVec2::Y, frame.top),
        Side::of_line(DVec2::NEG_Y, -frame.bottom),
        Side { normal: DVec4::W, offset: 2.0 * near },
    ];
    let drawn = draw(&from_afar(transform, center));
    let zoom = if drawn.center.is_finite() && drawn.center.w > 0.0 {
        let scale = drawn.scale_inside(&sides).min(drawn.reach).max(0.0);
        // A fit on the globe uses the public zoom floor even where the globe
        // could pan to a higher latitude at a lower Mercator zoom. The flat
        // map's floor is the same at every latitude.
        state.domain().zoom(0.0, false).clamp_resting(f64::min(scale.log2(), max_zoom))
    } else {
        tracing::error!(
            target: log_target::GENERAL,
            "Unable to calculate a zoom level that fits the area; keeping the zoom"
        );
        base.zoom()
    };
    Ok(CameraOptions { center: Some(center), zoom: Some(zoom), ..Default::default() })
}

/// `transform`'s view with `center` at zoom 0. A fit solves the same from
/// any zoom, and from zoom 0 rounding moves the pixels least.
fn from_afar(transform: &Transform, center: LatLng) -> View {
    let state = transform.state();
    let pose = state.pose_at(center, MercatorZoom::from_public(0.0));
    View::new(ViewParams { pose, ..state.view().params().clone() })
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
fn planar_bounds(transform: &Transform, unwrapped: bool) -> Result<LatLngBounds, Error> {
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
/// `a` to `b` (logical pixels, y down) into the visible area of `view`, its
/// middle at the focal point, at its current bearing, pitch, and roll, over
/// `ground` when terrain is drawn.
///
/// Returns `None` for degenerate boxes (< 1 px), boxes that cover no visible
/// ground (such as a box drawn entirely in the sky above the horizon or off
/// the globe), and a focal point with no room around it in the visible area.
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

    // The box's middle goes at the focal point, so the visible area's edge
    // nearer it limits each axis.
    let room = view.visible_area().centered_on(view.focal_point())?;
    let half = (0.5 * room.width(), 0.5 * room.height());

    if view.is_globe() {
        return camera_for_box_globe(view, ground, [x0, x1, y0, y1], half);
    }

    let frame = FlatCameraFrame::from_view(view);
    let FlatCameraFrame { sin_p, cos_p, sin_psi, cos_psi, d, .. } = frame;
    if view.params().camera_projection.is_oblique() || sin_p.abs() < 1e-9 {
        let mid = ScreenCoordinate::new(f64::midpoint(x0, x1), f64::midpoint(y0, y1));
        if !view.has_lat_lng_at(&mid, view.center_altitude()) {
            return None;
        }
        let center = lat_lng_for_pixel(view, ground, &mid, WrapMode::Unwrapped).ok()?;
        let zoom_delta = (2.0 * half.0 / (x1 - x0)).min(2.0 * half.1 / (y1 - y0)).log2();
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
                && let Ok(ll) = view.screen_coordinate_to_lat_lng_at(&pt, center_alt, WrapMode::Unwrapped)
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
    let fit_scale = perspective_box_scale(&relative, half, d, (sin_p, cos_p), (sin_psi, cos_psi))?;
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
/// inside `|sx| <= half_w, |sy| <= half_h` of the focal point at focal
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
        // Screen offset `(sx, sy)` from the focal point is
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
/// surface patch into `half` of the focal point on each axis.
fn camera_for_box_globe(
    view: &View,
    ground: Option<&dyn Elevation>,
    [x0, x1, y0, y1]: [f64; 4],
    half: (f64, f64),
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
    let radius_px = view.globe_radius();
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

    let (target_center, size) = middle_on_globe(&vectors, view.bearing_rad())?;
    if !(size.x > 0.0 || size.y > 0.0) {
        return None;
    }
    let (sin_b, cos_b) = view.bearing_rad().sin_cos();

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
    let fit_scale = perspective_box_scale(&relative, half, d, (sin_p, cos_p), (sin_psi, cos_psi))?;
    let zoom = view
        .params()
        .projection
        .zoom_for_apparent(view.apparent_zoom() + fit_scale.log2(), target_center.latitude())
        .as_f64();
    Some((view.lat_lng_near_center(&target_center), zoom))
}

/// The place in the middle of `places` on the unit sphere, and the size in
/// radians of the box around them that it is the middle of: on the map that
/// draws each place at its distance and direction from their mean, the box
/// with its sides along and across `bearing`. `None` where the places have
/// no mean, as two opposite ones.
fn middle_on_globe(places: &[DVec3], bearing: f64) -> Option<(LatLng, DVec2)> {
    let sum = places.iter().copied().fold(DVec3::ZERO, |acc, v| acc + v);
    if sum.length_squared() < 1e-12 {
        return None;
    }
    let mean = VerticalPerspectiveProjection::surface_vector_to_lat_lng(sum.normalize())?;
    let (sin_b, cos_b) = bearing.sin_cos();
    let (right, forward, up) = globe_camera_basis(&mean, (-sin_b, cos_b));
    // `atan2` on the tangent projection, so that spans of most of the planet
    // don't fold past 90 degrees and tiny ones stay exact.
    let (min, max) = places
        .iter()
        .map(|&place| {
            let delta = place - up;
            let across = DVec2::new(delta.dot(right), delta.dot(forward));
            let sin = across.length();
            if sin > 0.0 { across * (sin.atan2(up.dot(place)) / sin) } else { across }
        })
        .fold((DVec2::INFINITY, DVec2::NEG_INFINITY), |(min, max), point| (min.min(point), max.max(point)));
    let middle = (min + max) * 0.5;
    let angle = middle.length();
    let place = if angle > 0.0 {
        let toward = (right * middle.x + forward * middle.y) / angle;
        (up * angle.cos() + toward * angle.sin()).normalize()
    } else {
        up
    };
    Some((VerticalPerspectiveProjection::surface_vector_to_lat_lng(place)?, max - min))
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
