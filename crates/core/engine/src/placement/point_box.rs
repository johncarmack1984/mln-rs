//! Shared point-box projection, tile-border intersection, and opacity-fade
//! primitives used by placement participants (`DynamicPlacement` and built-in
//! `symbol` placement).

use glam::{DMat4, DVec2, DVec4, Vec2};
use mln_style::constants::EXTENT;
use mln_style::geometry::Point;

use super::index::CollisionIndex;
use crate::camera::{ProjectedTilePoint, ProjectionData, TileProjector, View};
use crate::render::tile::RenderTile;
use crate::tile::{OverscaledTileID, UnwrappedTileID};

/// Minimum perspective ratio for placing a point mark.
///
/// The ratio is `0.5 + 0.5 * camera_to_center_distance / distance`, so this
/// hides marks more than five times farther away than the viewport center
/// (crowding the horizon at high pitch) and marks behind the camera (< 0.5).
pub const PERSPECTIVE_RATIO_CUTOFF: f32 = 0.6;

/// A collision box's edges in collision-grid coordinates: `[x1, y1, x2, y2]`.
pub type CollisionBoundaries = [f32; 4];

/// What placement reads from a tile's render state when collecting buckets.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlacedTile {
    pub id: UnwrappedTileID,
    pub overscaled_id: OverscaledTileID,
    pub hold_for_fade: bool,
    /// The tile's projection; `matrix` is its main matrix.
    pub projection: ProjectionData,
    pub matrix: DMat4,
}

impl PlacedTile {
    #[must_use]
    pub fn new(tile: &RenderTile) -> Self {
        PlacedTile {
            id: tile.id(),
            overscaled_id: tile.overscaled_tile_id(),
            hold_for_fade: tile.hold_for_fade(),
            projection: *tile.projection(),
            matrix: *tile.matrix(),
        }
    }
}

/// The opacity of a placed mark, and whether it is currently fading in or out.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct OpacityState {
    pub opacity: f32,
    pub placed: bool,
}

impl OpacityState {
    #[must_use]
    pub fn new(placed: bool, skip_fade: bool) -> Self {
        OpacityState { opacity: if skip_fade && placed { 1.0 } else { 0.0 }, placed }
    }

    /// Steps `prev` by `increment` toward `prev.placed`, then adopts `placed`
    /// as the new target direction.
    #[must_use]
    pub fn from_prev(prev: OpacityState, increment: f32, placed: bool) -> Self {
        let step = if prev.placed { increment } else { -increment };
        OpacityState { opacity: (prev.opacity + step).clamp(0.0, 1.0), placed }
    }

    #[must_use]
    pub fn is_hidden(self) -> bool {
        self.opacity == 0.0 && !self.placed
    }

    /// Whether the opacity has reached its target (`1.0` if placed, `0.0` if not).
    #[must_use]
    pub fn is_settled(self) -> bool {
        self.opacity == if self.placed { 1.0 } else { 0.0 }
    }
}

/// A tile anchor projected into collision-grid coordinates.
#[derive(Clone, Copy, Debug)]
pub struct ProjectedAnchor {
    pub point: Vec2,
    pub perspective_ratio: f32,
    pub signed_distance_from_camera: f32,
    pub occluded: bool,
}

/// Converts a [`ProjectedTilePoint`] into collision-grid space with its
/// perspective scale ratio.
#[must_use]
pub fn to_viewport(index: &CollisionIndex, projected: &ProjectedTilePoint) -> ProjectedAnchor {
    let distance = projected.signed_distance_from_camera as f32;
    ProjectedAnchor {
        point: index.to_grid(projected.point.x, projected.point.y),
        perspective_ratio: 0.5 + 0.5 * index.view().camera_to_center_distance() as f32 / distance,
        signed_distance_from_camera: distance,
        occluded: projected.occluded,
    }
}

/// Projects `point` (tile units) at `elevation` meters above sea level into
/// collision-grid coordinates.
#[must_use]
pub fn project_anchor(
    index: &CollisionIndex,
    projector: &TileProjector<'_>,
    point: Vec2,
    elevation: f32,
) -> ProjectedAnchor {
    to_viewport(index, &projector.project(&Point::new(f64::from(point.x), f64::from(point.y)), f64::from(elevation)))
}

/// The directions on screen that a pitched, viewport-aligned mark's east and
/// south axes take, as unit vectors (or zero where an axis is edge-on).
#[must_use]
pub fn tile_skew_vectors(view: &View) -> (DVec2, DVec2) {
    let cos_roll = view.roll().cos();
    let sin_roll = view.roll().sin();
    let cos_pitch = view.pitch().cos();
    let cos_bearing = view.bearing_rad().cos();
    let sin_bearing = view.bearing_rad().sin();
    let unit = |v: DVec2| if v.length() < 1.0e-9 { DVec2::ZERO } else { v / v.length() };
    let vec_south = unit(DVec2::new(
        -cos_bearing * cos_pitch * sin_roll - sin_bearing * cos_roll,
        -sin_bearing * cos_pitch * sin_roll + cos_bearing * cos_roll,
    ));
    let vec_east = unit(DVec2::new(
        cos_bearing * cos_pitch * cos_roll - sin_bearing * sin_roll,
        sin_bearing * cos_pitch * cos_roll + cos_bearing * sin_roll,
    ));
    (vec_east, vec_south)
}

/// Projects a tile's `[0, EXTENT] × [0, EXTENT]` corners into collision-grid
/// boundaries (axis-aligned in `MapMode::Tile`).
#[must_use]
pub fn project_tile_boundaries(index: &CollisionIndex, pos_matrix: &DMat4) -> CollisionBoundaries {
    let project = |p: Vec2| {
        let v = *pos_matrix * DVec4::new(f64::from(p.x), f64::from(p.y), 0.0, 1.0);
        index.to_grid(v[0] / v[3], v[1] / v[3])
    };
    let top_left = project(Vec2::ZERO);
    let bottom_right = project(Vec2::new(EXTENT as f32, EXTENT as f32));
    [top_left.x, top_left.y, bottom_right.x, bottom_right.y]
}

/// Which tile borders a collision box crosses, and the shortest section cut off
/// by a crossed border.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IntersectStatus {
    pub flags: u8,
    /// Minimum section length when a tile border divides the box into two parts.
    pub min_section_length: i32,
}

impl IntersectStatus {
    pub const NONE: u8 = 0;
    pub const HORIZONTAL_BORDERS: u8 = 1 << 0;
    pub const VERTICAL_BORDERS: u8 = 1 << 1;

    #[must_use]
    pub fn intersects(self) -> bool {
        self.flags != Self::NONE
    }
}

/// Tests whether `boundaries` crosses any edge of `tile_edges` (both axis-aligned
/// in collision-grid space).
#[must_use]
pub fn intersect_tile_edges(boundaries: &CollisionBoundaries, tile_edges: &CollisionBoundaries) -> IntersectStatus {
    let [x1, y1, x2, y2] = *boundaries;
    let [tx1, ty1, tx2, ty2] = *tile_edges;
    // The smaller of `a` and `b`, or `a` when either is NaN.
    let min = |a: f32, b: f32| if b < a { b } else { a };

    let mut result = IntersectStatus::default();

    let mut vlen = min(tx1 - x1, x2 - tx1) as i32;
    if vlen <= 0 {
        vlen = min(tx2 - x1, x2 - tx2) as i32;
    }
    if vlen > 0 {
        result.flags |= IntersectStatus::VERTICAL_BORDERS;
        result.min_section_length = vlen;
    }

    let mut hlen = min(ty1 - y1, y2 - ty1) as i32;
    if hlen <= 0 {
        hlen = min(ty2 - y1, y2 - ty2) as i32;
    }
    if hlen > 0 {
        result.flags |= IntersectStatus::HORIZONTAL_BORDERS;
        result.min_section_length = if result.flags & IntersectStatus::VERTICAL_BORDERS != 0 {
            result.min_section_length.min(hlen)
        } else {
            hlen
        };
    }

    result
}

/// Parameters for projecting a point-anchored collision box into
/// collision-grid coordinates.
#[derive(Clone, Copy, Debug)]
pub struct PointBoxParams {
    /// Anchor position in tile units (already translated).
    pub anchor: Vec2,
    /// Box edges `[x1, y1, x2, y2]` in the caller's box units (pixels or tile units).
    pub box_edges: [f32; 4],
    /// Anchor elevation in meters above sea level.
    pub elevation: f32,
    pub pitch_with_map: bool,
    pub rotate_with_map: bool,
    /// Box units to viewport pixels when not pitched with the map
    /// (`pixel_ratio` for symbols, `box_scale` for dynamic items).
    pub viewport_scale: f32,
    /// Box units to map tile units before `map_aligned_scale_at` when pitched
    /// with the map (`1.0 / scale` for symbols, `box_scale * px_to_tile` for dynamic items).
    pub map_tile_scale: f64,
    /// Whether to apply `(0.5 + 0.5 * distance_ratio).clamp(0.0, 4.0)` when
    /// pitched with the map.
    pub apply_perspective_scale: bool,
    /// Optional offset in box units (e.g., variable text anchor shift).
    pub shift: Option<Vec2>,
}

/// A projected point-anchored collision box.
#[derive(Clone, Copy, Debug)]
pub struct ProjectedBox {
    pub boundaries: CollisionBoundaries,
    pub all_points_occluded: bool,
}

/// Projects a point-anchored collision box into collision-grid boundaries.
///
/// When pitched or rotated with the map, samples eight perimeter points so the
/// box turns and foreshortens like the rendered mark.
#[must_use]
pub fn project_point_box(
    index: &CollisionIndex,
    projector: &TileProjector<'_>,
    projected_anchor: &ProjectedAnchor,
    params: &PointBoxParams,
) -> ProjectedBox {
    let [bx1, by1, bx2, by2] = params.box_edges;

    if !params.pitch_with_map && !params.rotate_with_map {
        let shift = params.shift.unwrap_or(Vec2::ZERO);
        let mult = params.viewport_scale * projected_anchor.perspective_ratio;
        return ProjectedBox {
            boundaries: [
                (bx1 + shift.x) * mult + projected_anchor.point.x,
                (by1 + shift.y) * mult + projected_anchor.point.y,
                (bx2 + shift.x) * mult + projected_anchor.point.x,
                (by2 + shift.y) * mult + projected_anchor.point.y,
            ],
            all_points_occluded: projected_anchor.occluded,
        };
    }

    let mut vec_east = Vec2::new(1.0, 0.0);
    let mut vec_south = Vec2::new(0.0, 1.0);

    if params.rotate_with_map && !params.pitch_with_map {
        let east =
            project_anchor(index, projector, Vec2::new(params.anchor.x + 1.0, params.anchor.y), params.elevation);
        let dx = east.point.x - projected_anchor.point.x;
        let dy = east.point.y - projected_anchor.point.y;
        let angle = dy.atan2(dx);
        vec_east = Vec2::new(angle.cos(), angle.sin());
        vec_south = Vec2::new(-angle.sin(), angle.cos());
    } else if !params.rotate_with_map && params.pitch_with_map {
        let (east, south) = tile_skew_vectors(index.view());
        vec_east = east.as_vec2();
        vec_south = south.as_vec2();
    }

    let (mut base_point, mult) = if params.pitch_with_map {
        let map_scale =
            projector.map_aligned_scale_at(&Point::new(f64::from(params.anchor.x), f64::from(params.anchor.y)));
        let mut m = (params.map_tile_scale * map_scale) as f32;
        if params.apply_perspective_scale {
            let distance_ratio =
                projected_anchor.signed_distance_from_camera / index.view().camera_to_center_distance() as f32;
            m *= (0.5 + 0.5 * distance_ratio).clamp(0.0, 4.0);
        }
        (params.anchor, m)
    } else {
        (projected_anchor.point, params.viewport_scale * projected_anchor.perspective_ratio)
    };

    if let Some(shift) = params.shift {
        base_point += vec_east * (shift.x * mult) + vec_south * (shift.y * mult);
    }

    let x_min = bx1 * mult;
    let x_max = bx2 * mult;
    let x_half = f32::midpoint(x_min, x_max);
    let y_min = by1 * mult;
    let y_max = by2 * mult;
    let y_half = f32::midpoint(y_min, y_max);

    // 0--1--2
    // |     |
    // 7     3
    // |     |
    // 6--5--4
    let offsets = [
        (x_min, y_min),
        (x_half, y_min),
        (x_max, y_min),
        (x_max, y_half),
        (x_max, y_max),
        (x_half, y_max),
        (x_min, y_max),
        (x_min, y_half),
    ];

    let mut any_visible = !params.pitch_with_map;
    let mut bounds: CollisionBoundaries = [f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY];
    for (ox, oy) in offsets {
        let mut pt = base_point + vec_east * ox + vec_south * oy;
        if params.pitch_with_map {
            let p = project_anchor(index, projector, pt, params.elevation);
            any_visible |= !p.occluded;
            pt = p.point;
        }
        bounds[0] = bounds[0].min(pt.x);
        bounds[1] = bounds[1].min(pt.y);
        bounds[2] = bounds[2].max(pt.x);
        bounds[3] = bounds[3].max(pt.y);
    }

    ProjectedBox {
        boundaries: bounds,
        all_points_occluded: if params.pitch_with_map { !any_visible } else { projected_anchor.occluded },
    }
}

#[cfg(test)]
mod tests {
    use super::{IntersectStatus, OpacityState, intersect_tile_edges};

    #[test]
    fn horizontal_only_border_crossing_reports_positive_section_length() {
        let tile = [0.0, 0.0, 512.0, 512.0];
        let box_crossing_top = [100.0, -10.0, 200.0, 30.0];
        let hit = intersect_tile_edges(&box_crossing_top, &tile);
        assert_eq!(hit.flags, IntersectStatus::HORIZONTAL_BORDERS);
        assert_eq!(hit.min_section_length, 10);
    }

    #[test]
    fn corner_border_crossing_takes_smaller_section_length() {
        let tile = [0.0, 0.0, 512.0, 512.0];
        let corner = [-15.0, -6.0, 25.0, 40.0];
        let hit = intersect_tile_edges(&corner, &tile);
        assert_eq!(hit.flags, IntersectStatus::VERTICAL_BORDERS | IntersectStatus::HORIZONTAL_BORDERS);
        assert_eq!(hit.min_section_length, 6);
    }

    #[test]
    fn opacity_state_steps_and_settles() {
        assert!(OpacityState::new(true, true).is_settled());
        assert!(OpacityState::new(false, false).is_hidden());
        let faded = OpacityState::from_prev(OpacityState::new(false, false), 0.5, false);
        assert!(faded.is_hidden());
        let fading_in = OpacityState::from_prev(OpacityState::new(true, false), 0.25, true);
        assert_eq!(fading_in.opacity, 0.25);
        assert!(!fading_in.is_settled());
    }
}
