use std::ops::RangeInclusive;

use mln_style::crs::{WorldBox, WorldMapping};
use mln_style::geometry::Point;
use mln_style::math::clamp_f64;
use mln_style::range::Range;
use mln_style::tile_id::CanonicalTileID;

use crate::tile::UnwrappedTileID;

/// Maps a finite interval `[min, max]` clipped to `[valid_min, valid_max]`
/// onto inclusive tile indices at a level with `max_tile` tiles per axis.
/// Returns `None` when the interval lies outside the valid band (or, for
/// half-open area cover, only touches its boundary from outside for a
/// non-degenerate interval).
fn axis_tile_range(
    min: f64,
    max: f64,
    valid_min: f64,
    valid_max: f64,
    max_tile: f64,
    inclusive: bool,
) -> Option<(u32, u32)> {
    if !min.is_finite() || !max.is_finite() || min > max || max < valid_min || min > valid_max {
        return None;
    }
    if !inclusive && min < max && (max <= valid_min || min >= valid_max) {
        return None;
    }
    let valid_first = clamp_f64((valid_min * max_tile).floor(), 0.0, max_tile - 1.0);
    let valid_last = clamp_f64((valid_max * max_tile).ceil() - 1.0, valid_first, max_tile - 1.0);
    let c_min = min.max(valid_min);
    let c_max = max.min(valid_max);
    let first = clamp_f64((c_min * max_tile).floor(), valid_first, valid_last);
    // Half-open area cover stops at the last tile before `c_max` (never before
    // `first`, which `spans_at_zoom` would take for a range across the seam);
    // inclusive cover also includes the tile starting on `c_max`.
    let last_raw = if inclusive { (c_max * max_tile).floor() } else { (c_max * max_tile).ceil() - 1.0 };
    let last = clamp_f64(last_raw, first, valid_last);
    Some((first as u32, last as u32))
}

struct ZoomSpans {
    cols: [Option<RangeInclusive<u32>>; 2],
    rows: RangeInclusive<u32>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct TileRangeBounds {
    range: Range<Point<u32>>,
    zoom_range: Range<u8>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TileRange(Option<TileRangeBounds>);

impl TileRange {
    /// The canonical tiles from `min_zoom` to `max_zoom` that `world_box`
    /// covers part of in `world`, clipped to `world.valid_world_box()` and
    /// wrapping horizontal coordinates modulo `1.0` when `world.wraps()` is
    /// true. A tile that a non-degenerate box only touches at its east or
    /// south edge is excluded; a box as thin as a line covers the tiles it
    /// lies in, east and south of a tile edge it lies on.
    #[must_use]
    pub fn from_world_box_for(world: &WorldMapping, world_box: &WorldBox, min_zoom: u8, max_zoom: u8) -> TileRange {
        Self::from_world_box_in(world_box, world.valid_world_box(), world.wraps(), false, min_zoom, max_zoom)
    }

    /// Like [`from_world_box_for`](Self::from_world_box_for), but also includes
    /// tiles whose west or north edge touches the box's east or south boundary
    /// (for closed-region operations such as tile invalidation).
    #[must_use]
    pub fn from_world_box_inclusive_for(
        world: &WorldMapping,
        world_box: &WorldBox,
        min_zoom: u8,
        max_zoom: u8,
    ) -> TileRange {
        Self::from_world_box_in(world_box, world.valid_world_box(), world.wraps(), true, min_zoom, max_zoom)
    }

    /// The unwrapped tiles at `zoom` covered by `world_box` in `world`,
    /// clipped to `world.valid_world_box()`. When `world.wraps()` is true,
    /// horizontal columns preserve their world-copy offset
    /// (`UnwrappedTileID::wrap`) across world copies and are returned nearest
    /// the box's center first; returns empty if any world copy falls outside
    /// `i16` range. For non-wrapping worlds, tiles are returned row by row at
    /// wrap `0`.
    #[must_use]
    pub fn unwrapped_for_world_box(world: &WorldMapping, world_box: &WorldBox, zoom: u8) -> Vec<UnwrappedTileID> {
        let range = Self::from_world_box_for(world, world_box, zoom, zoom);
        let Some(ZoomSpans { cols, rows }) = range.spans_at_zoom(zoom) else {
            return Vec::new();
        };
        if !world.wraps() {
            return rows
                .flat_map(|y| {
                    cols.clone().into_iter().flatten().flat_map(move |xs| {
                        xs.map(move |x| UnwrappedTileID::with_wrap(0, CanonicalTileID::new(zoom, x, y)))
                    })
                })
                .collect();
        }
        let scale = 2.0f64.powi(i32::from(zoom));
        let first_x = (world_box.min.x * scale).floor();
        let last_x = if world_box.min.x < world_box.max.x {
            ((world_box.max.x * scale).ceil() - 1.0).max(first_x)
        } else {
            first_x
        };
        let first_wrap = (first_x / scale).floor();
        let last_wrap = (last_x / scale).floor();
        if !(first_x.is_finite() && last_x.is_finite())
            || first_wrap < f64::from(i16::MIN)
            || last_wrap > f64::from(i16::MAX)
        {
            return Vec::new();
        }
        let (first_x, last_x) = (first_x as i64, last_x as i64);
        let mut ids: Vec<UnwrappedTileID> =
            rows.flat_map(|y| (first_x..=last_x).map(move |x| UnwrappedTileID::new(zoom, x, i64::from(y)))).collect();
        let cx = f64::midpoint(world_box.min.x, world_box.max.x) * scale;
        let cy = f64::midpoint(world_box.min.y, world_box.max.y) * scale;
        ids.sort_by(|a, b| {
            let dist = |t: &UnwrappedTileID| {
                let dx = f64::from(t.wrap) * scale + f64::from(t.canonical.x) + 0.5 - cx;
                let dy = f64::from(t.canonical.y) + 0.5 - cy;
                dx * dx + dy * dy
            };
            dist(a).total_cmp(&dist(b))
        });
        ids
    }

    fn from_world_box_in(
        world_box: &WorldBox,
        valid_box: WorldBox,
        wraps: bool,
        inclusive: bool,
        mut min_zoom: u8,
        mut max_zoom: u8,
    ) -> TileRange {
        if min_zoom > max_zoom {
            std::mem::swap(&mut min_zoom, &mut max_zoom);
        }
        let WorldBox { min, max } = *world_box;
        if !(min.x.is_finite() && max.x.is_finite() && min.x <= max.x) {
            return TileRange(None);
        }
        let max_tile = 2.0f64.powf(f64::from(max_zoom));
        let Some((min_y, max_y)) = axis_tile_range(min.y, max.y, valid_box.min.y, valid_box.max.y, max_tile, inclusive)
        else {
            return TileRange(None);
        };
        let (min_x, max_x) = if wraps {
            let width = max.x - min.x;
            if width >= 1.0 {
                (0, (max_tile - 1.0) as u32)
            } else {
                let w_min = min.x.rem_euclid(1.0);
                let w_max = w_min + width;
                let first_col = clamp_f64((w_min * max_tile).floor(), 0.0, max_tile - 1.0);
                let last_col = if inclusive {
                    let raw = (w_max * max_tile).floor();
                    (if w_max <= 1.0 { raw.min(max_tile - 1.0) } else { raw }).max(first_col)
                } else {
                    ((w_max * max_tile).ceil() - 1.0).max(first_col)
                };
                if last_col - first_col + 1.0 >= max_tile {
                    (0, (max_tile - 1.0) as u32)
                } else {
                    let end_col = if last_col < max_tile { last_col } else { last_col - max_tile };
                    (first_col as u32, end_col as u32)
                }
            }
        } else {
            let Some(x_range) = axis_tile_range(min.x, max.x, valid_box.min.x, valid_box.max.x, max_tile, inclusive)
            else {
                return TileRange(None);
            };
            x_range
        };
        TileRange(Some(TileRangeBounds {
            range: Range::new(Point::new(min_x, min_y), Point::new(max_x, max_y)),
            zoom_range: Range::new(min_zoom, max_zoom),
        }))
    }

    /// Whether this range contains no tiles.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_none()
    }

    /// Resolves this range at zoom `z` into `(col_spans, row_span)`.
    fn spans_at_zoom(&self, z: u8) -> Option<ZoomSpans> {
        let TileRangeBounds { range, zoom_range } = self.0?;
        if z < zoom_range.min || z > zoom_range.max {
            return None;
        }
        if z == 0 {
            return Some(ZoomSpans { cols: [Some(0..=0), None], rows: 0..=0 });
        }
        let dz = u32::from(zoom_range.max - z);
        let shift = |v: u32| if dz >= 32 { 0 } else { v >> dz };
        let (x0, x1) = (shift(range.min.x), shift(range.max.x));
        let (y0, y1) = (shift(range.min.y), shift(range.max.y));
        let cols = if range.min.x > range.max.x {
            let max_col = ((1u64 << u32::from(z.min(32))) - 1) as u32;
            if x0 <= x1 { [Some(0..=max_col), None] } else { [Some(x0..=max_col), Some(0..=x1)] }
        } else {
            [Some(x0..=x1), None]
        };
        Some(ZoomSpans { cols, rows: y0..=y1 })
    }

    /// Calls `f` with every canonical tile in this range at `z`, when `z` is
    /// within the range's zoom span.
    pub fn for_each_at_zoom(&self, z: u8, mut f: impl FnMut(CanonicalTileID)) {
        let Some(ZoomSpans { cols, rows }) = self.spans_at_zoom(z) else {
            return;
        };
        for span in cols.into_iter().flatten() {
            for x in span {
                for y in rows.clone() {
                    f(CanonicalTileID::new(z, x, y));
                }
            }
        }
    }

    /// The number of canonical tiles in this range at `z`, saturating at `u64::MAX`.
    #[must_use]
    pub fn count_at_zoom(&self, z: u8) -> u64 {
        let Some(ZoomSpans { cols, rows }) = self.spans_at_zoom(z) else {
            return 0;
        };
        let span_len = |r: RangeInclusive<u32>| u64::from(*r.end()) - u64::from(*r.start()) + 1;
        let col_count: u64 = cols.into_iter().flatten().map(span_len).sum();
        col_count.saturating_mul(span_len(rows))
    }

    #[must_use]
    pub fn contains(&self, tile_id: &CanonicalTileID) -> bool {
        let Some(ZoomSpans { cols, rows }) = self.spans_at_zoom(tile_id.z) else {
            return false;
        };
        rows.contains(&tile_id.y) && cols.into_iter().flatten().any(|span| span.contains(&tile_id.x))
    }
}

#[cfg(test)]
#[path = "tile_range_test.rs"]
mod tests;
