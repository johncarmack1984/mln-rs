//! The height rule of raster-dem sources: how a DEM texel decodes to meters
//! ([`DemUnpack::decode`]) and how terrain reads a height between texels
//! ([`sample`]), which it does at its mesh's vertices.
//!
//! The shaders spell out the same `f32` operations in the same order, but a
//! shader compiler may fuse or reorder them. So the GPU's heights match the
//! CPU's to within a few ulp of the decode's largest intermediate: about a
//! centimeter for Terrarium, whose sums are near 2^23. `mln_builtins`'s
//! conformance case `terrain_heights` checks each backend.
//!
//! A DEM tile of `dim` pixels a side sits behind a two-texel border: pixel
//! `i` is texel `i + 2`, and covers the cell centred at `(i + 0.5) / dim`.

use mln_style::tileset::RasterEncoding;

pub const TERRAIN_RGB_MAXZOOM: u8 = 15;

/// How a DEM's texels decode: `(r·w0 + g·w1 + b·w2 + base) · scale`, over
/// channels from 0 to 255. Mapbox's and Terrarium's sums are integers below
/// 2^24, exact in `f32`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DemUnpack {
    pub(crate) weights: [f32; 3],
    pub(crate) base: f32,
    pub scale: f32,
}

impl DemUnpack {
    /// The decode of `encoding`.
    #[must_use]
    pub fn of(encoding: RasterEncoding) -> DemUnpack {
        const WEIGHTS: [f32; 3] = [65536.0, 256.0, 1.0];
        match encoding {
            RasterEncoding::Mapbox => DemUnpack { weights: WEIGHTS, base: -100_000.0, scale: 0.1 },
            RasterEncoding::Terrarium => DemUnpack { weights: WEIGHTS, base: -8_388_608.0, scale: 1.0 / 256.0 },
            RasterEncoding::Custom { red_factor, green_factor, blue_factor, base_shift } => {
                DemUnpack { weights: [red_factor, green_factor, blue_factor], base: -base_shift, scale: 1.0 }
            }
        }
    }

    /// The height in meters of an RGBA `texel`; alpha is ignored.
    #[must_use]
    pub fn decode(&self, texel: [u8; 4]) -> f32 {
        let [r, g, b, _] = texel.map(f32::from);
        let [w0, w1, w2] = self.weights;
        (r * w0 + g * w1 + b * w2 + self.base) * self.scale
    }

    /// The weights, then the base: the shaders' `unpack` uniform.
    #[must_use]
    pub fn weights_and_base(&self) -> [f32; 4] {
        let [w0, w1, w2] = self.weights;
        [w0, w1, w2, self.base]
    }
}

/// Where a terrain tile reads a DEM: DEM uv = tile uv · `scale` + `offset`,
/// the sub-rect that the tile covers of its own DEM or an ancestor's.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DemCoords {
    pub scale: f32,
    pub offset: [f32; 2],
}

impl DemCoords {
    /// The whole DEM tile.
    pub const OWN: DemCoords = DemCoords { scale: 1.0, offset: [0.0, 0.0] };
}

/// The unexaggerated height at `uv` (0 to 1 across the tile, y down) of a
/// DEM with `dim` pixels a side, read through `coords`; 0 where `dim` is 0.
/// `texel(x, y)` decodes the bordered texel at `x`, `y`, each in
/// `0..=dim + 3`.
///
/// Interpolates bilinearly, in `f32`, around the texel coordinate
/// `(uv · scale + offset) · dim + 1.5`, clamped to the bordered texels.
pub fn sample(dim: u32, coords: DemCoords, uv: [f32; 2], texel: impl Fn(u32, u32) -> f32) -> f32 {
    if dim == 0 {
        return 0.0;
    }
    let last = i64::from(dim) + 3;
    let tap = |at: f32| {
        let floor = at.floor();
        let first = (floor as i64).clamp(0, last) as u32;
        let second = (floor as i64 + 1).clamp(0, last) as u32;
        (first, second, at - floor)
    };
    let dim = dim as f32;
    let (x0, x1, fx) = tap((uv[0] * coords.scale + coords.offset[0]) * dim + 1.5);
    let (y0, y1, fy) = tap((uv[1] * coords.scale + coords.offset[1]) * dim + 1.5);
    let mix = |a: f32, b: f32, t: f32| a * (1.0 - t) + b * t;
    let top = mix(texel(x0, y0), texel(x1, y0), fx);
    let bottom = mix(texel(x0, y1), texel(x1, y1), fx);
    mix(top, bottom, fy)
}

#[cfg(test)]
#[path = "dem_test.rs"]
mod dem_test;
