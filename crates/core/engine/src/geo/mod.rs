//! The map's geometry: the camera's screen coordinates, edge insets, focus and
//! orientation; the camera's frustum and the bounding volumes it culls
//! (`bounding_volumes`); intersection tests, point math, and the Earth's size
//! ([`constants`]). How lng/lat maps to the world square is
//! [`mln_style::crs::WorldMapping`].

pub(crate) mod bounding_volumes;
pub mod constants;
pub mod intersection_tests;
pub mod math;

#[cfg(test)]
#[path = "world_test.rs"]
mod world_test;

use mln_style::constants::TILE_SIZE_D;
use mln_style::crs::{GroundFrame, LocalGroundFrame, WorldMapping};
use mln_style::geometry::Point;

/// Logical pixels from the top left of the view, with x right and y down.
pub type ScreenCoordinate = Point<f64>;

/// Logical pixel width of tile `0/0/0`'s world square at `scale` (`2^zoom`).
#[must_use]
pub(crate) fn world_size(scale: f64) -> f64 {
    scale * TILE_SIZE_D
}

/// The screen direction that north points to when the bearing is 0. In a
/// registered projection, the direction that its y axis points to.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum NorthOrientation {
    #[default]
    Upwards,
    Rightwards,
    Downwards,
    Leftwards,
}

/// The distance on each side between a rectangle and a rectangle within.
///
/// Any values are allowed; the users of insets say which they accept.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EdgeInsets {
    /// Number of pixels inset from the top edge.
    pub top: f64,
    /// Number of pixels inset from the left edge.
    pub left: f64,
    /// Number of pixels inset from the bottom edge.
    pub bottom: f64,
    /// Number of pixels inset from the right edge.
    pub right: f64,
}

impl EdgeInsets {
    #[must_use]
    pub const fn new(top: f64, left: f64, bottom: f64, right: f64) -> Self {
        EdgeInsets { top, left, bottom, right }
    }

    /// Whether every inset is finite and at least 0, as the viewport's
    /// padding and frustum offset must be.
    #[must_use]
    pub(crate) fn is_valid(&self) -> bool {
        [self.top, self.left, self.bottom, self.right].iter().all(|value| value.is_finite() && *value >= 0.0)
    }

    #[must_use]
    pub fn top(&self) -> f64 {
        self.top
    }
    #[must_use]
    pub fn left(&self) -> f64 {
        self.left
    }
    #[must_use]
    pub fn bottom(&self) -> f64 {
        self.bottom
    }
    #[must_use]
    pub fn right(&self) -> f64 {
        self.right
    }
}

impl std::ops::AddAssign for EdgeInsets {
    fn add_assign(&mut self, o: EdgeInsets) {
        self.top += o.top;
        self.left += o.left;
        self.bottom += o.bottom;
        self.right += o.right;
    }
}

impl std::ops::Add for EdgeInsets {
    type Output = EdgeInsets;
    fn add(mut self, o: EdgeInsets) -> EdgeInsets {
        self += o;
        self
    }
}

/// A point in the visible area, the view less the viewport's padding, as a
/// fraction of its size: `x` from its left edge (0) to its right (1), and `y`
/// from its top (0) to its bottom (1). The default is its middle,
/// (0.5, 0.5).
///
/// A valid focus is finite and within 0 to 1 on both axes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Focus {
    pub x: f64,
    pub y: f64,
}

impl Focus {
    #[must_use]
    pub const fn new(x: f64, y: f64) -> Self {
        Focus { x, y }
    }

    /// Whether both fractions are within 0 to 1, which NaN isn't.
    #[must_use]
    pub fn is_valid(&self) -> bool {
        (0.0..=1.0).contains(&self.x) && (0.0..=1.0).contains(&self.y)
    }
}

impl Default for Focus {
    fn default() -> Self {
        Focus::new(0.5, 0.5)
    }
}

/// The ground's frame at a tile's corners and its vertical scale curvature,
/// turning and scaling a hillshade's prepared slopes into the ground's.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HillshadeGroundFrame {
    /// `[north x, north y, log2_east_stretch, log2_north_stretch]` at the
    /// tile's top left, top right, bottom left and bottom right corners.
    pub corners: [[f32; 4]; 4],
    /// Mid-row curvature of `log2(stretch)` along east and north
    /// (`center - corner_avg`), weighted by `4 * row_t * (1 - row_t)` in the
    /// shader so low-zoom tiles (including `0/0/0`, whose corners share the
    /// same high-latitude stretch while the equator lies at `row_t = 0.5`)
    /// preserve interior scale variation.
    pub scale_curve: [f32; 2],
}

/// North up the square and unit ground stretch (`log2(1) = 0`) at every corner
/// of a tile, as [`hillshade_ground_frames`] gives on an unstretched planar
/// ground.
pub const HILLSHADE_SQUARE_AXES: HillshadeGroundFrame =
    HillshadeGroundFrame { corners: [[0.0, -1.0, 0.0, 0.0]; 4], scale_curve: [0.0, 0.0] };

/// The ground's frames at the corners of a tile, which turn and scale a
/// hillshade's prepared slopes into the ground's, facing east and south:
/// [`hillshade_ground_frames`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HillshadeGroundFrames {
    /// For a light anchored to the map, whose azimuths count from north.
    pub map: HillshadeGroundFrame,
    /// For a light anchored to the viewport, whose azimuths count from up the
    /// tile and turn with the bearing: north up the square, and the log2
    /// stretch from prepared world-extent meters to ground meters along x and y.
    pub viewport: HillshadeGroundFrame,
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
pub fn hillshade_ground_frames(
    tile: &mln_style::tile_id::CanonicalTileID,
    world: &WorldMapping,
) -> HillshadeGroundFrames {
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
