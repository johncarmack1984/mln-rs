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
