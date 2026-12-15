//! Per-tile ground coordinate frames for transforming prepared hillshade slopes
//! into east/north ground derivatives across map projections.

use mln_style::crs::{GroundFrame, LocalGroundFrame, WorldMapping};
use mln_style::tile_id::CanonicalTileID;

/// The ground's frame at a tile's corners and its vertical scale curvature,
/// turning and scaling a hillshade's prepared slopes into the ground's.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct HillshadeGroundFrame {
    /// `[north x, north y, log2_east_stretch, log2_north_stretch]` at the
    /// tile's top left, top right, bottom left and bottom right corners.
    pub(crate) corners: [[f32; 4]; 4],
    /// Mid-row curvature of `log2(stretch)` along east and north
    /// (`center - corner_avg`), weighted by `4 * row_t * (1 - row_t)` in the
    /// shader so low-zoom tiles (including `0/0/0`, whose corners share the
    /// same high-latitude stretch while the equator lies at `row_t = 0.5`)
    /// preserve interior scale variation.
    pub(crate) scale_curve: [f32; 2],
}

/// North up the square and unit ground stretch (`log2(1) = 0`) at every corner
/// of a tile, as [`hillshade_ground_frames`] gives on an unstretched planar
/// ground.
pub(crate) const HILLSHADE_SQUARE_AXES: HillshadeGroundFrame =
    HillshadeGroundFrame { corners: [[0.0, -1.0, 0.0, 0.0]; 4], scale_curve: [0.0, 0.0] };

/// The ground's frames at the corners of a tile, which turn and scale a
/// hillshade's prepared slopes into the ground's, facing east and south:
/// [`hillshade_ground_frames`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct HillshadeGroundFrames {
    /// For a light anchored to the map, whose azimuths count from north.
    pub(crate) map: HillshadeGroundFrame,
    /// For a light anchored to the viewport, whose azimuths count from up the
    /// tile and turn with the bearing: north up the square, and the log2
    /// stretch from prepared world-extent meters to ground meters along x and y.
    pub(crate) viewport: HillshadeGroundFrame,
}

/// The ground's frames at each corner of `tile` and its vertical scale
/// curvature, in the units a hillshade's slopes are prepared in: each corner
/// holds `[north x, north y, log2_east_stretch, log2_north_stretch]`, where
/// `(north x, north y)` is a unit vector in the world square with y down and
/// `log2_stretch = log2(world_extent_meters / ground_meters_per_world_unit)`
/// along east and north, at top left, top right, bottom left and bottom right.
/// The shader blends the direction and log-stretch apart across the tile, adds
/// `scale_curve * 4 * row_t * (1 - row_t)` to the log-stretch, and scales the
/// projected slopes by `exp2(log_stretch)`.
///
/// Interpolating `log2(stretch)` quadratically with the tile center stays
/// strictly positive everywhere, matches the tile's corners and center exactly
/// (including `0/0/0` on Web Mercator, whose corners are at ±85.051° and whose
/// center is on the equator), and reduces low-zoom error on curved projections.
/// A corner whose ground the projection has no frame for, and for the map's
/// frames a corner on a pole, takes the tile's center's, and a tile with none
/// the square's axes.
#[must_use]
pub(crate) fn hillshade_ground_frames(tile: &CanonicalTileID, world: &WorldMapping) -> HillshadeGroundFrames {
    let tiles = 2f64.powi(i32::from(tile.z));
    let place = |[x, y]: [f64; 2]| [(f64::from(tile.x) + x) / tiles, (f64::from(tile.y) + y) / tiles];
    let places = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.5, 0.5]].map(place);
    let mut frames = [LocalGroundFrame::Unavailable; 5];
    world.local_ground_frames(&places, &mut frames);
    let extent = world.world_extent_meters();
    let finite_frame = |nx: f64, ny: f64, east_stretch: f64, north_stretch: f64| {
        if !(east_stretch > 0.0 && east_stretch.is_finite() && north_stretch > 0.0 && north_stretch.is_finite()) {
            return None;
        }
        let frame = [nx, ny, east_stretch.log2(), north_stretch.log2()].map(|v| v as f32);
        frame.iter().all(|v| v.is_finite()).then_some(frame)
    };
    let map_at = |i: usize| {
        let GroundFrame { east: [ex, ey], north: [nx, ny] } = frames[i].oriented_frame()?;
        let north = nx.hypot(ny);
        finite_frame(nx / north, ny / north, ex.hypot(ey) * extent, north * extent)
    };
    // A frame maps a meter east and north to world units; its inverse maps a
    // step along x and y to meters on the ground.
    let viewport_at = |i: usize| {
        let GroundFrame { east: [ex, ey], north: [nx, ny] } = frames[i].metric_frame()?;
        let area = (ex * ny - nx * ey).abs() * extent;
        finite_frame(0.0, -1.0, area / ey.hypot(ny), area / ex.hypot(nx))
    };
    let build = |at: &dyn Fn(usize) -> Option<[f32; 4]>| {
        let center = at(4);
        let fallback = center.unwrap_or(HILLSHADE_SQUARE_AXES.corners[0]);
        let corners = [0, 1, 2, 3].map(|i| at(i).unwrap_or(fallback));
        let scale_curve = match center {
            Some(c) => {
                let avg_east = 0.25 * (corners[0][2] + corners[1][2] + corners[2][2] + corners[3][2]);
                let avg_north = 0.25 * (corners[0][3] + corners[1][3] + corners[2][3] + corners[3][3]);
                [c[2] - avg_east, c[3] - avg_north]
            }
            None => [0.0, 0.0],
        };
        HillshadeGroundFrame { corners, scale_curve }
    };
    HillshadeGroundFrames { map: build(&map_at), viewport: build(&viewport_at) }
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;
    use std::sync::Arc;

    use approx::{assert_abs_diff_eq, assert_relative_eq};
    use mln_style::constants::LATITUDE_MAX;
    use mln_style::crs::{Crs, CrsConverter, CrsLatLng, CrsPoint, DistanceMetric, TileMatrixSet, WorldMapping};
    use mln_style::geo::LatLng;
    use mln_style::geometry::Point;
    use mln_style::tile_id::CanonicalTileID;

    use super::{HILLSHADE_SQUARE_AXES, hillshade_ground_frames};

    struct FnConverter<F, I>(F, I);

    impl<F: Fn([f64; 2]) -> [f64; 2] + Send + Sync, I: Fn([f64; 2]) -> [f64; 2] + Send + Sync> CrsConverter
        for FnConverter<F, I>
    {
        fn forward(&self, coords: &[CrsLatLng], out: &mut [CrsPoint]) {
            for (pos, c) in out.iter_mut().zip(coords) {
                let [x, y] = (self.0)([c.longitude, c.latitude]);
                *pos = CrsPoint::new(x, y);
            }
        }

        fn inverse(&self, points: &[CrsPoint], out: &mut [CrsLatLng]) {
            for (c, p) in out.iter_mut().zip(points) {
                let [lng, lat] = (self.1)([p.x, p.y]);
                *c = CrsLatLng::new(lat, lng);
            }
        }
    }

    fn equirectangular() -> WorldMapping {
        WorldMapping::new(Arc::new(Crs {
            name: "test:equirectangular".to_owned(),
            meters_per_unit: PI * mln_style::crs::MEAN_EARTH_RADIUS_M / 180.0,
            distance_metric: DistanceMetric::EARTH,
            ..Crs::identity()
        }))
    }

    fn north_polar_stereographic() -> WorldMapping {
        const R: f64 = 6_378_137.0;
        WorldMapping::new(Arc::new(Crs::new(
            "test:north-polar",
            Box::new(FnConverter(
                |[lng, lat]: [f64; 2]| {
                    let (lambda, rho) = (lng * PI / 180.0, 2.0 * R * (PI / 4.0 - lat * PI / 360.0).tan());
                    [rho * lambda.sin(), -rho * lambda.cos()]
                },
                |[x, y]: [f64; 2]| [x.atan2(-y) * 180.0 / PI, 90.0 - (x.hypot(y) / (2.0 * R)).atan() * 360.0 / PI],
            )),
            TileMatrixSet::new(CrsPoint::new(-4_194_304.0, 4_194_304.0), 8_388_608.0),
            [-53.0, 90.0],
        )))
    }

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

        let z0 = hillshade_ground_frames(&CanonicalTileID::new(0, 0, 0), &WorldMapping::default()).map;
        let pole_log_stretch = -(LATITUDE_MAX.to_radians().cos().log2() as f32);
        for corner in z0.corners {
            assert_relative_eq!(&corner[..], &[0.0, -1.0, pole_log_stretch, pole_log_stretch][..], max_relative = 1e-5);
        }
        let eq_east = (z0.corners[0][2] + z0.scale_curve[0]).exp2();
        let eq_north = (z0.corners[0][3] + z0.scale_curve[1]).exp2();
        assert_relative_eq!(eq_east, 1.0, max_relative = 1e-5);
        assert_relative_eq!(eq_north, 1.0, max_relative = 1e-5);

        let planar = hillshade_ground_frames(&tile, &WorldMapping::new(Arc::new(Crs::identity())));
        assert_abs_diff_eq!(&planar.map.scale_curve[..], &[0.0, 0.0][..], epsilon = 1e-6);
        for frame in planar.map.corners {
            assert_abs_diff_eq!(&frame[..], &HILLSHADE_SQUARE_AXES.corners[0][..], epsilon = 1e-6);
        }
    }

    #[test]
    fn a_hillshade_in_an_equirectangular_projection_stretches_east_with_the_latitude() {
        let [top_left, top_right, bottom_left, bottom_right] =
            hillshade_ground_frames(&CanonicalTileID::new(3, 2, 1), &equirectangular()).map.corners;
        let east = |latitude: f64| -(latitude.to_radians().cos().log2() as f32);
        for (frame, latitude) in [(top_left, 67.5), (top_right, 67.5), (bottom_left, 45.0), (bottom_right, 45.0)] {
            assert_relative_eq!(&frame[..], &[0.0, -1.0, east(latitude), 0.0][..], max_relative = 1e-4, epsilon = 1e-6);
        }
    }

    #[test]
    fn a_hillshade_corner_on_a_cylindrical_pole_takes_the_tiles_center_frame() {
        let [top_left, top_right, bottom_left, bottom_right] =
            hillshade_ground_frames(&CanonicalTileID::new(1, 0, 0), &equirectangular()).map.corners;
        let center = [0.0, -1.0, -(45f64.to_radians().cos().log2() as f32), 0.0];
        assert_relative_eq!(&top_left[..], &center[..], max_relative = 1e-4, epsilon = 1e-6);
        assert_relative_eq!(&top_right[..], &center[..], max_relative = 1e-4, epsilon = 1e-6);
        assert_relative_eq!(
            &bottom_left[..],
            &HILLSHADE_SQUARE_AXES.corners[0][..],
            max_relative = 1e-4,
            epsilon = 1e-6
        );
        assert_relative_eq!(
            &bottom_right[..],
            &HILLSHADE_SQUARE_AXES.corners[0][..],
            max_relative = 1e-4,
            epsilon = 1e-6
        );
    }

    #[test]
    fn a_hillshade_in_a_polar_projection_points_each_corner_at_the_pole() {
        let world = north_polar_stereographic();
        let frames = hillshade_ground_frames(&CanonicalTileID::new(3, 2, 2), &world).map.corners;
        let places = [[0.25, 0.25], [0.375, 0.25], [0.25, 0.375], [0.375, 0.375]];
        let pole = world.world_from_lat_lng(&LatLng::new(90.0, 0.0).unwrap());
        let scale =
            |[x, y]: [f64; 2]| 1.0 + world.lat_lng_from_world(&Point::new(x, y)).unwrap().latitude().to_radians().sin();
        let stretch0 = f64::from(frames[0][3]).exp2();
        for ([nx, ny, east, north], place) in frames.into_iter().zip(places) {
            let toward = [pole.x - place[0], pole.y - place[1]];
            let length = toward[0].hypot(toward[1]);
            assert_relative_eq!(f64::from(nx), toward[0] / length, max_relative = 1e-4);
            assert_relative_eq!(f64::from(ny), toward[1] / length, max_relative = 1e-4);
            assert_relative_eq!(east, north, max_relative = 1e-4);
            assert_relative_eq!(
                f64::from(north).exp2() / stretch0,
                scale(places[0]) / scale(place),
                max_relative = 1e-4
            );
        }
    }

    #[test]
    fn a_hillshade_corner_on_a_polar_pole_takes_the_tiles_center_frame() {
        let world = north_polar_stereographic();
        let [.., bottom_right] = hillshade_ground_frames(&CanonicalTileID::new(8, 127, 127), &world).map.corners;
        let diagonal = std::f32::consts::FRAC_1_SQRT_2;
        assert_relative_eq!(&bottom_right[..2], &[diagonal, diagonal][..], max_relative = 1e-4);
    }

    #[test]
    fn a_viewport_lit_hillshade_frames_run_along_the_squares_axes() {
        let world = north_polar_stereographic();
        let frames = hillshade_ground_frames(&CanonicalTileID::new(3, 2, 2), &world);
        for (viewport, [.., east, north]) in frames.viewport.corners.into_iter().zip(frames.map.corners) {
            assert_relative_eq!(&viewport[..], &[0.0, -1.0, east, north][..], max_relative = 1e-4, epsilon = 1e-6);
        }
        assert_relative_eq!(&frames.viewport.scale_curve[..], &frames.map.scale_curve[..], max_relative = 1e-4);
    }

    #[test]
    fn a_viewport_lit_hillshade_measures_a_skewed_projections_steps_along_the_squares_axes() {
        let mut skewed = Crs::new(
            "test:skewed",
            Box::new(FnConverter(|[lng, lat]: [f64; 2]| [lng + lat, lat], |[x, y]: [f64; 2]| [x - y, y])),
            TileMatrixSet::new(CrsPoint::new(-180.0, 180.0), 360.0),
            [-90.0, 90.0],
        );
        skewed.distance_metric = DistanceMetric::Planar;
        let frames = hillshade_ground_frames(&CanonicalTileID::new(2, 1, 1), &WorldMapping::new(Arc::new(skewed)));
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
}
