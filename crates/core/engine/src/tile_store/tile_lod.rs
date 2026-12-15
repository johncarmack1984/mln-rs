use mln_style::math::deg2rad;

/// The pitch at which Mercator's horizon reaches the top of the screen, in
/// degrees.
pub(crate) const MAX_MERCATOR_HORIZON_ANGLE_DEGREES: f64 = 89.25;

const ASSUMED_MAX_FEATURE_HEIGHT_METERS: f64 = 500.0;
const TILE_CULLING_HORIZON_ONSET_DEGREES: f64 = 15.0;

fn integral_of_cos_x_by_p(p: f64, x1: f64, x2: f64) -> f64 {
    const NUM_POINTS: i32 = 10;
    let mut sum = 0.0;
    let dx = (x2 - x1) / f64::from(NUM_POINTS);
    for i in 0..NUM_POINTS {
        let x = x1 + (f64::from(i) + 0.5) / f64::from(NUM_POINTS) * (x2 - x1);
        sum += dx * x.cos().powf(p);
    }
    sum
}

/// How many zoom levels apart the tiles at the bottom of the screen and at
/// the horizon may be, at the steepest pitch.
const MAX_ZOOM_LEVELS_ON_SCREEN: f64 = 9.314;

/// How many times the tiles of an unpitched view a pitched view may load
/// before its tiles' zooms drop to keep the count within that.
const TILE_COUNT_MAX_MIN_RATIO: f64 = 3.0;

/// How many zoom levels a tile's zoom may be from the one its size on screen
/// calls for before a cover picks it another, unless the map sets it
/// (`TileSettings::lod_zoom_tolerance`): a little over the levels between
/// the center and the top edge of a view pitched 60 degrees, so that a view
/// up to that pitch shows its tiles at one zoom, but for the far corners of
/// a very wide one. Past that pitch it keeps about as many tiles at the
/// nominal zoom as a view pitched 60 degrees shows.
pub const DEFAULT_ZOOM_TOLERANCE: f64 = 2.5;

/// The zoom each tile of a view loads at.
///
/// A tile's size on screen calls for a zoom: finer than the zoom asked for
/// at the view's center where the camera is nearer the tile, coarser toward
/// the horizon, under a total tile budget. A tile keeps the center's zoom
/// while the zoom it calls for is within the tolerance of it, and past that
/// loads the tolerance nearer the center's zoom than the one it calls for.
/// Every cover of a view picks its tiles' zooms with it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TileZoomFunction {
    requested_center_zoom: f64,
    tolerance: f64,
    /// The camera's height over the center, and its distance to it, in one
    /// unit.
    distance_z: f64,
    distance_to_center_3d: f64,
    pitch_tile_loading_behavior: f64,
    /// What the field of view scales every tile's distance by.
    fov_scale: f64,
    /// The zoom levels the view's tile budget takes off every tile.
    budget: f64,
}

impl TileZoomFunction {
    /// The function for a view whose camera, of `camera_vertical_fov_degrees`,
    /// is `distance_z` above its center and `distance_to_center_3d` from it,
    /// in one unit. `requested_center_zoom` is the zoom asked for at the
    /// center, and `tolerance` how many zoom levels a tile's zoom may be
    /// from the one its size on screen calls for: 0 loads every tile at
    /// that zoom, and infinity every tile at the center's.
    #[must_use]
    pub(crate) fn new(
        camera_vertical_fov_degrees: f64,
        tolerance: f64,
        requested_center_zoom: f64,
        distance_z: f64,
        distance_to_center_3d: f64,
    ) -> Self {
        // A tolerance that isn't a number is none.
        let tolerance = tolerance.max(0.0);
        if tolerance.is_infinite() {
            return TileZoomFunction {
                requested_center_zoom,
                tolerance,
                distance_z,
                distance_to_center_3d,
                pitch_tile_loading_behavior: 0.0,
                fov_scale: 1.0,
                budget: 0.0,
            };
        }
        let half_fov = deg2rad(camera_vertical_fov_degrees / 2.0);
        let pitch_tile_loading_behavior = 2.0
            * ((MAX_ZOOM_LEVELS_ON_SCREEN - 1.0)
                / (deg2rad(MAX_MERCATOR_HORIZON_ANGLE_DEGREES - camera_vertical_fov_degrees).cos()
                    / deg2rad(MAX_MERCATOR_HORIZON_ANGLE_DEGREES).cos())
                .log2()
                - 1.0);
        let tile_count_pitch0 = 2.0 * integral_of_cos_x_by_p(pitch_tile_loading_behavior - 1.0, 0.0, half_fov);
        let center_pitch = f64::min(1.0, distance_z / distance_to_center_3d).acos();
        let highest_pitch = f64::min(deg2rad(MAX_MERCATOR_HORIZON_ANGLE_DEGREES), center_pitch + half_fov);
        let lowest_pitch = f64::min(highest_pitch, center_pitch - half_fov);
        let tile_count = integral_of_cos_x_by_p(pitch_tile_loading_behavior - 1.0, lowest_pitch, highest_pitch);
        TileZoomFunction {
            requested_center_zoom,
            tolerance,
            distance_z,
            distance_to_center_3d,
            pitch_tile_loading_behavior,
            fov_scale: f64::max(0.5, half_fov.cos()),
            budget: f64::max(1.0, tile_count / tile_count_pitch0 / TILE_COUNT_MAX_MIN_RATIO).log2() / 2.0,
        }
    }

    /// The zoom that the size on screen of a tile `distance_to_tile_2d` from
    /// the camera along the ground calls for, unrounded.
    #[must_use]
    pub(crate) fn called_for(&self, distance_to_tile_2d: f64) -> f64 {
        let this_tile_pitch = distance_to_tile_2d.atan2(self.distance_z);
        let distance_to_tile_3d = distance_to_tile_2d.hypot(self.distance_z);
        self.requested_center_zoom + self.perspective_offset(distance_to_tile_3d, this_tile_pitch.cos())
    }

    /// The perspective offset in zoom levels (distance, viewing angle, and
    /// tile budget) for a tile at `distance_to_tile_3d` from the camera viewed
    /// at an angle whose cosine is `cos_incidence` (`1.0` straight down,
    /// approaching `0.0` at the horizon).
    #[must_use]
    pub(crate) fn perspective_offset(&self, distance_to_tile_3d: f64, cos_incidence: f64) -> f64 {
        (self.distance_to_center_3d / distance_to_tile_3d / self.fov_scale).log2()
            + self.pitch_tile_loading_behavior * cos_incidence.log2() / 2.0
            - self.budget
    }

    /// The zoom to load a tile `distance_to_tile_2d` from the camera along
    /// the ground at, unrounded.
    #[must_use]
    pub(crate) fn zoom_for(&self, distance_to_tile_2d: f64) -> f64 {
        if self.tolerance.is_infinite() {
            return self.requested_center_zoom;
        }
        let called_for = self.called_for(distance_to_tile_2d);
        let off = called_for - self.requested_center_zoom;
        // Not `called_for - off` within the tolerance: a level camera over
        // the tile calls for an infinite zoom, which an infinite tolerance
        // holds too.
        if off.abs() <= self.tolerance { self.requested_center_zoom } else { called_for - self.tolerance.copysign(off) }
    }

    /// The zoom to load a globe tile at `distance_to_tile_3d` and
    /// `cos_incidence` when its latitude scale shifts its baseline by
    /// `latitude_offset` zoom levels relative to the center.
    ///
    /// Perspective foreshortening is absorbed up to `tolerance`, as on a flat
    /// map; an infinite tolerance keeps every tile at the center's zoom. For
    /// finite positive tolerances, tiny latitude differences across a local
    /// view stay absorbed so integer zooms do not split across the center,
    /// while larger differences across a wide globe view apply in full.
    #[must_use]
    pub(crate) fn zoom_for_sphere(&self, distance_to_tile_3d: f64, cos_incidence: f64, latitude_offset: f64) -> f64 {
        const DEADBAND_START: f64 = 0.1;
        const DEADBAND_END: f64 = 0.5;
        if self.tolerance.is_infinite() {
            return self.requested_center_zoom;
        }
        let t = ((latitude_offset.abs() - DEADBAND_START) / (DEADBAND_END - DEADBAND_START)).clamp(0.0, 1.0);
        let baseline = self.requested_center_zoom + latitude_offset * t;
        let off = self.perspective_offset(distance_to_tile_3d, cos_incidence);
        if off.abs() <= self.tolerance { baseline } else { baseline + off - self.tolerance.copysign(off) }
    }
}

/// How high above the ground tiles are culled, in meters, so content raised
/// off a tile, such as a building, keeps the tile while it stands in view
/// after the tile's ground has left it. Tiles get room for
/// `max_content_elevation`, the tallest content the source is known to hold,
/// and near the bottom of a steeply pitched view for the tallest feature they
/// might hold, whose height isn't known before their tiles load. Both start
/// from `center_elevation`, the terrain height under the map center, zero
/// without terrain.
#[must_use]
pub(crate) fn elevation_for_tile_culling(
    pitch_degrees: f64,
    fov_degrees: f64,
    center_elevation: f64,
    max_content_elevation: f64,
) -> f64 {
    let bottom_edge_degrees_above_horizontal = MAX_MERCATOR_HORIZON_ANGLE_DEGREES - pitch_degrees - fov_degrees / 2.0;
    let proximity = (TILE_CULLING_HORIZON_ONSET_DEGREES - bottom_edge_degrees_above_horizontal)
        / TILE_CULLING_HORIZON_ONSET_DEGREES;
    let proximity_to_horizon = proximity.clamp(0.0, 1.0);
    center_elevation + f64::max(max_content_elevation, proximity_to_horizon * ASSUMED_MAX_FEATURE_HEIGHT_METERS)
}

#[cfg(test)]
mod tests {
    use approx::assert_abs_diff_eq;

    use super::{TileZoomFunction, elevation_for_tile_culling};

    /// The culling allowance covers the content the source is known to
    /// hold at any pitch; near the horizon it grows to the tallest feature
    /// a tile might hold, and it starts from the elevation under the center.
    #[test]
    fn the_culling_allowance_covers_known_content_and_grows_toward_the_horizon() {
        const FOV: f64 = 36.869_897_645_844_02;
        let allowance = |pitch, center, content| elevation_for_tile_culling(pitch, FOV, center, content);
        assert_abs_diff_eq!(allowance(0.0, 0.0, 0.0), 0.0);
        assert_abs_diff_eq!(allowance(50.0, 0.0, 0.0), 0.0);
        let rising = [60.0, 65.0, 70.0].map(|pitch| allowance(pitch, 0.0, 0.0));
        assert!(0.0 < rising[0] && rising[0] < rising[1] && rising[1] < rising[2] && rising[2] < 500.0, "{rising:?}");
        assert_abs_diff_eq!(allowance(85.0, 0.0, 0.0), 500.0);

        assert_abs_diff_eq!(allowance(0.0, 0.0, 40.0), 40.0);
        assert_abs_diff_eq!(allowance(50.0, 1200.0, 40.0), 1240.0);
        assert_abs_diff_eq!(allowance(70.0, 0.0, 40.0), rising[2]);
        assert_abs_diff_eq!(allowance(70.0, 0.0, 900.0), 900.0);
        assert_abs_diff_eq!(allowance(85.0, 0.0, 300.0), 500.0);
    }

    /// A tile keeps the center's zoom while its size on screen calls for
    /// one within the tolerance of it, and past that loads the tolerance
    /// nearer the center's zoom than the one it calls for, finer or coarser.
    #[test]
    fn a_tile_keeps_the_centers_zoom_within_the_tolerance() {
        // A camera 100 above its center, looking straight down.
        let zoom = |tolerance| TileZoomFunction::new(36.87, tolerance, 10.0, 100.0, 100.0);
        // Tiles under the camera, a little way off, and far off.
        let (under, near, far) = (0.0, 100.0, 1600.0);
        let called_for = [under, near, far].map(|distance| zoom(0.0).called_for(distance));
        assert!(called_for[0] > 10.0 && called_for[1] > 9.0 && called_for[2] < 5.0, "{called_for:?}");

        assert_eq!([under, near, far].map(|distance| zoom(0.0).zoom_for(distance)), called_for);
        assert_eq!(zoom(1.0).zoom_for(under), 10.0);
        assert_eq!(zoom(1.0).zoom_for(near), 10.0);
        assert_abs_diff_eq!(zoom(1.0).zoom_for(far), called_for[2] + 1.0, epsilon = 1e-12);
        assert_eq!([under, near, far].map(|distance| zoom(f64::INFINITY).zoom_for(distance)), [10.0; 3]);
        // A tolerance that isn't one is none.
        assert_eq!([under, near, far].map(|distance| zoom(f64::NAN).zoom_for(distance)), called_for);
        assert_eq!([under, near, far].map(|distance| zoom(-1.0).zoom_for(distance)), called_for);

        // A camera 100 above its center and 1600 from it, looking toward
        // the horizon: the tile under it calls for a much finer zoom.
        let low = |tolerance| TileZoomFunction::new(36.87, tolerance, 10.0, 100.0, 1600.0);
        assert!(low(0.0).called_for(under) > 13.0);
        assert_abs_diff_eq!(low(2.0).zoom_for(under), low(0.0).called_for(under) - 2.0, epsilon = 1e-12);
    }

    #[test]
    fn a_level_camera_over_the_tile_it_is_in_gets_a_zoom() {
        // At pitch = 90°, camera_coord.z == center_coord.z (distance_z == 0.0)
        // on platforms whose trig leaves no residual, and the root tile contains
        // the camera (distance_to_tile_2d == 0.0).
        let zoom = |tolerance| TileZoomFunction::new(36.87, tolerance, 13.0, 0.0, 1e-4);
        let desired = zoom(0.0).called_for(0.0);
        assert!(!desired.is_nan() && desired >= 13.0, "desired zoom: {desired}");
        // The tile calls for an infinite zoom: any tolerance leaves it one,
        // but an infinite tolerance, which keeps the center's.
        assert!(zoom(2.5).zoom_for(0.0) >= 13.0);
        assert_eq!(zoom(f64::INFINITY).zoom_for(0.0), 13.0);
    }

    /// On the sphere, tiny latitude differences stay absorbed so local views
    /// do not split across an integer zoom, while wide latitude differences
    /// apply in full; infinite tolerance still holds every tile at the
    /// center's zoom.
    #[test]
    fn zoom_for_sphere_absorbs_local_latitude_drift_and_applies_wide_shifts() {
        let zoom = |tolerance| TileZoomFunction::new(36.87, tolerance, 10.0, 1.0, 1.0);
        // Within the deadband (<= 0.1 levels), baseline stays at center zoom.
        assert_eq!(zoom(2.5).zoom_for_sphere(1.0, 1.0, 0.05), 10.0);
        assert_eq!(zoom(2.5).zoom_for_sphere(1.0, 1.0, -0.05), 10.0);
        // Past 0.5 levels, the full latitude shift applies at any finite tolerance.
        assert_abs_diff_eq!(zoom(2.5).zoom_for_sphere(1.0, 1.0, 2.0), 12.0, epsilon = 1e-12);
        assert_abs_diff_eq!(zoom(2.5).zoom_for_sphere(1.0, 1.0, -1.5), 8.5, epsilon = 1e-12);
        // Strictly monotonic through the blend region [0.1, 0.5].
        let curve = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 1.0].map(|lat| zoom(2.5).zoom_for_sphere(1.0, 1.0, lat));
        assert!(curve.windows(2).all(|w| w[0] <= w[1]), "{curve:?}");
        assert!(curve[2] > 10.0 && curve[5] == 10.5, "{curve:?}");
        // Infinite tolerance keeps every tile at the center's zoom.
        assert_eq!(zoom(f64::INFINITY).zoom_for_sphere(1.0, 1.0, 3.5), 10.0);
    }
}
