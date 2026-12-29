//! A ground stencil cannot clip a roof or ribbon projected away from
//! its footprint. Test the untranslated tile coordinates of each fragment
//! against the same uncovered part in color, depth and shadow passes.

use glam::DVec2;
use mln_engine::layer::TileMask;
use mln_style::constants::EXTENT;
use mln_style::tile_id::CanonicalTileID;
use smallvec::SmallVec;

/// Clip parameters for one draw of a masked tile: an origin/scale mapping the
/// clip frame to `[0, EXTENT)` plus a 16×16 (`256`-bit) cell bitmask inside
/// that frame (`cy` in rows of 16 bits, two rows per `u32` word).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct TileClip {
    pub(super) part: [f32; 4],
    pub(super) mask_0: [u32; 4],
    pub(super) mask_1: [u32; 4],
}

impl TileClip {
    pub(super) const WHOLE: Self = Self { part: [0.0, 0.0, 1.0, 1.0], mask_0: [u32::MAX; 4], mask_1: [u32::MAX; 4] };
}

/// Origin and scale taking a relative sub-tile into `[0, EXTENT)` on both axes.
fn tile_part(part: &CanonicalTileID) -> [f32; 4] {
    let scale = (1u64 << part.z) as f32;
    let size = EXTENT as f32 / scale;
    [part.x as f32 * size, part.y as f32 * size, scale, scale]
}

/// Encodes `mask` into the fewest clip draws: every relative sub-tile with
/// `z <= 4` packs into one 16×16 bitmask draw over the full tile, and any
/// deeper sub-tile falls back to its own `tile_part` with an all-ones mask.
pub(super) fn tile_clips(mask: &TileMask) -> SmallVec<[TileClip; 2]> {
    let mut clips = SmallVec::new();
    let parts = match mask {
        TileMask::Empty => return clips,
        TileMask::Whole => {
            clips.push(TileClip::WHOLE);
            return clips;
        }
        TileMask::Parts(parts) => parts,
    };

    let mut words = [0u32; 8];
    let mut has_coarse = false;
    for part in parts {
        if part.z <= 4 {
            let limit = 1u32 << part.z;
            if part.x < limit && part.y < limit {
                let shift = 4 - part.z;
                let span = 1u32 << shift;
                let x0 = part.x << shift;
                let y0 = part.y << shift;
                let row_bits = ((1u32 << span) - 1) << x0;
                for cy in y0..(y0 + span) {
                    words[(cy >> 1) as usize] |= row_bits << ((cy & 1) * 16);
                }
                has_coarse = true;
            }
        } else {
            clips.push(TileClip { part: tile_part(part), ..TileClip::WHOLE });
        }
    }
    if has_coarse {
        clips.push(TileClip {
            part: TileClip::WHOLE.part,
            mask_0: [words[0], words[1], words[2], words[3]],
            mask_1: [words[4], words[5], words[6], words[7]],
        });
    }
    clips
}

pub(super) struct Bounds {
    pub(super) min: DVec2,
    pub(super) max: DVec2,
}

impl Bounds {
    pub(super) const TILE: Self = Self { min: DVec2::ZERO, max: DVec2::splat(EXTENT as f64) };

    pub(super) fn part(part: &CanonicalTileID) -> Self {
        let side = f64::from(EXTENT) / (1u64 << part.z) as f64;
        let min = DVec2::new(f64::from(part.x), f64::from(part.y)) * side;
        Self { min, max: min + DVec2::splat(side) }
    }

    pub(super) fn contains(&self, p: DVec2) -> bool {
        let p = p + DVec2::splat(1e-8);
        p.cmpge(self.min).all() && p.cmplt(self.max).all()
    }

    pub(super) fn clip<V: Copy>(
        &self,
        polygon: &mut SmallVec<[V; 8]>,
        at: impl Fn(V) -> DVec2,
        lerp: impl Fn(V, V, f64) -> V + Copy,
    ) {
        for axis in 0..2 {
            if self.min[axis].is_finite() {
                clip(polygon, |v| at(v)[axis] - self.min[axis], lerp);
            }
            if self.max[axis].is_finite() {
                if polygon.iter().all(|&v| at(v)[axis] >= self.max[axis]) {
                    polygon.clear();
                    return;
                }
                clip(polygon, |v| self.max[axis] - at(v)[axis], lerp);
            }
        }
    }
}

/// Clip a projected face before the perspective divide.
pub(super) fn clip<V: Copy>(polygon: &mut SmallVec<[V; 8]>, side: impl Fn(V) -> f64, lerp: impl Fn(V, V, f64) -> V) {
    let Some(mut a) = polygon.last().copied() else { return };
    if polygon.iter().all(|&v| side(v) >= 0.0) {
        return;
    }
    let mut result = SmallVec::new();
    for &b in &*polygon {
        let (from, to) = (side(a), side(b));
        if (from >= 0.0) != (to >= 0.0) {
            let t = from / (from - to);
            result.push(lerp(a, b, t));
        }
        if to >= 0.0 {
            result.push(b);
        }
        a = b;
    }
    *polygon = result;
}

// Shift both edges by 0.01 pixel to break ties at seams, then test the
// fragment's cell in the 16×16 bitmask without dynamic vector indexing.
macro_rules! clip_wgsl {
    () => {
        r"
    {
        let tile_at = in.v_tile_at + fwidth(in.v_tile_at) * 0.01;
        if (any(tile_at < vec2<f32>(0.0)) || any(tile_at >= vec2<f32>(8192.0))) {
            discard;
        }
        let cx = min(u32(tile_at.x * (16.0 / 8192.0)), 15u);
        let cy = min(u32(tile_at.y * (16.0 / 8192.0)), 15u);
        let w = cy >> 1u;
        let tile_mask_idx = globalIndex.value;
        let v = select(drawableVector[tile_mask_idx].tile_mask_0, drawableVector[tile_mask_idx].tile_mask_1, (w & 4u) != 0u);
        let pair = select(v.xy, v.zw, (w & 2u) != 0u);
        let word = select(pair.x, pair.y, (w & 1u) != 0u);
        if ((word & (1u << (((cy & 1u) << 4u) | cx))) == 0u) {
            discard;
        }
    }
"
    };
}
pub(super) use clip_wgsl;

macro_rules! clip_glsl {
    () => {
        r"
    {
        highp vec2 tile_at = v_tile_at + fwidth(v_tile_at) * 0.01;
        if (any(lessThan(tile_at, vec2(0.0))) || any(greaterThanEqual(tile_at, vec2(8192.0)))) {
            discard;
        }
        highp uint cx = min(uint(tile_at.x * (16.0 / 8192.0)), 15u);
        highp uint cy = min(uint(tile_at.y * (16.0 / 8192.0)), 15u);
        highp uint w = cy >> 1u;
        highp uvec4 v = (w & 4u) != 0u ? MLN_drawableVector_tile_mask_1 : MLN_drawableVector_tile_mask_0;
        highp uvec2 pair = (w & 2u) != 0u ? v.zw : v.xy;
        highp uint word = (w & 1u) != 0u ? pair.y : pair.x;
        if ((word & (1u << (((cy & 1u) << 4u) | cx))) == 0u) {
            discard;
        }
    }
"
    };
}
pub(super) use clip_glsl;

macro_rules! clip_msl {
    () => {
        r"
    {
        const float2 tile_at = in.tile_at + fwidth(in.tile_at) * 0.01;
        if (any(tile_at < 0.0) || any(tile_at >= 8192.0)) {
            discard_fragment();
        }
        const uint cx = min(uint(tile_at.x * (16.0 / 8192.0)), 15u);
        const uint cy = min(uint(tile_at.y * (16.0 / 8192.0)), 15u);
        const uint w = cy >> 1u;
        const uint4 v = (w & 4u) != 0u ? drawableVector[uboIndex].tile_mask_1 : drawableVector[uboIndex].tile_mask_0;
        const uint2 pair = (w & 2u) != 0u ? v.zw : v.xy;
        const uint word = (w & 1u) != 0u ? pair.y : pair.x;
        if ((word & (1u << (((cy & 1u) << 4u) | cx))) == 0u) {
            discard_fragment();
        }
    }
"
    };
}
pub(super) use clip_msl;

macro_rules! clip_hlsl {
    () => {
        r"
    {
        float2 tile_at = input.tile_at + fwidth(input.tile_at) * 0.01;
        if (any(tile_at < 0.0) || any(tile_at >= 8192.0)) {
            discard;
        }
        uint cx = min(uint(tile_at.x * (16.0 / 8192.0)), 15u);
        uint cy = min(uint(tile_at.y * (16.0 / 8192.0)), 15u);
        uint w = cy >> 1u;
        uint4 v = (w & 4u) != 0u ? drawableVector[ubo_index].tile_mask_1 : drawableVector[ubo_index].tile_mask_0;
        uint2 pair = (w & 2u) != 0u ? v.zw : v.xy;
        uint word = (w & 1u) != 0u ? pair.y : pair.x;
        if ((word & (1u << (((cy & 1u) << 4u) | cx))) == 0u) {
            discard;
        }
    }
"
    };
}
pub(super) use clip_hlsl;

#[cfg(test)]
mod tests {
    use super::*;

    /// Evaluates one `TileClip` at a tile coordinate using the same arithmetic
    /// as the fragment clip macros.
    fn clip_accepts(clip: &TileClip, pos: DVec2) -> bool {
        let tile_at = DVec2::new(
            (pos.x - f64::from(clip.part[0])) * f64::from(clip.part[2]),
            (pos.y - f64::from(clip.part[1])) * f64::from(clip.part[3]),
        );
        if tile_at.x < 0.0 || tile_at.y < 0.0 || tile_at.x >= f64::from(EXTENT) || tile_at.y >= f64::from(EXTENT) {
            return false;
        }
        let cx = ((tile_at.x * (16.0 / f64::from(EXTENT))) as u32).min(15);
        let cy = ((tile_at.y * (16.0 / f64::from(EXTENT))) as u32).min(15);
        let w = cy >> 1;
        let v = if (w & 4) != 0 { clip.mask_1 } else { clip.mask_0 };
        let word = v[(w & 3) as usize];
        (word & (1u32 << (((cy & 1) << 4) | cx))) != 0
    }

    #[test]
    fn empty_and_whole_masks_produce_expected_clips() {
        assert!(tile_clips(&TileMask::Empty).is_empty());
        assert_eq!(tile_clips(&TileMask::Whole).as_slice(), &[TileClip::WHOLE]);
    }

    #[test]
    fn mixed_depth_parts_up_to_z4_collapse_into_one_exact_bitmask_draw() {
        // Carve a z=14 parent tile around one z=18 child (14/0/0 minus 18/5/11),
        // yielding 12 disjoint relative sub-tiles across z=1..=4.
        let c = CanonicalTileID::new;
        let parts = [
            // z=1: keep everything outside quadrant (0,1)
            c(1, 0, 0),
            c(1, 1, 0),
            c(1, 1, 1),
            // z=2 inside (0,1): descend into (1,2)
            c(2, 0, 2),
            c(2, 0, 3),
            c(2, 1, 3),
            // z=3 inside (1,2): descend into (2,5)
            c(3, 3, 4),
            c(3, 2, 4),
            c(3, 3, 5),
            // z=4 inside (2,5): omit (5,11)
            c(4, 4, 10),
            c(4, 5, 10),
            c(4, 4, 11),
        ];
        let mask: TileMask = parts.into_iter().collect();
        let clips = tile_clips(&mask);
        assert_eq!(clips.len(), 1);
        assert_eq!(clips[0].part, TileClip::WHOLE.part);

        for cy in 0..16 {
            for cx in 0..16 {
                let center = DVec2::new((f64::from(cx) + 0.5) * 512.0, (f64::from(cy) + 0.5) * 512.0);
                let expected = mask.parts().iter().any(|part| Bounds::part(part).contains(center));
                assert_eq!(clip_accepts(&clips[0], center), expected, "cell ({cx}, {cy})");
            }
        }
    }

    #[test]
    fn deep_parts_beyond_z4_fall_back_alongside_coarse_bitmask() {
        let c = CanonicalTileID::new;
        let mask: TileMask = [c(1, 1, 0), c(5, 3, 7), c(6, 0, 0)].into_iter().collect();
        let clips = tile_clips(&mask);
        assert_eq!(clips.len(), 3);

        // Sample centers of all z=6 sub-tiles and verify exact union coverage.
        let step = f64::from(EXTENT) / 64.0;
        for gy in 0..64 {
            for gx in 0..64 {
                let center = DVec2::new((f64::from(gx) + 0.5) * step, (f64::from(gy) + 0.5) * step);
                let expected = mask.parts().iter().any(|part| Bounds::part(part).contains(center));
                let actual = clips.iter().any(|clip| clip_accepts(clip, center));
                assert_eq!(actual, expected, "z6 cell ({gx}, {gy})");
            }
        }
    }

    #[test]
    fn out_of_range_relative_parts_do_not_panic() {
        let mask: TileMask = [CanonicalTileID { z: 2, x: 99, y: 99 }].into_iter().collect();
        assert!(tile_clips(&mask).is_empty());
    }
}
