use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use mln_style::bitmap::PremultipliedImage;
use mln_style::size::Size;
use mln_style::tileset::RasterEncoding;

use crate::tile::dem::DemUnpack;

fn next_image_id() -> u64 {
    static NEXT_IMAGE_ID: AtomicU64 = AtomicU64::new(1);
    NEXT_IMAGE_ID.fetch_add(1, Ordering::Relaxed)
}

/// A raster-dem tile's elevations, a two-pixel border on each side. It reads
/// back only as `new` can make it (`from_parts`).
#[derive(Clone, Debug)]
pub struct DEMData {
    pub dim: i32,
    pub stride: i32,
    pub encoding: RasterEncoding,
    /// [`DEMData::range`], once read: only the terrain reads it, so a map
    /// without terrain never decodes its DEM tiles' heights.
    range: OnceLock<(f32, f32)>,
    height_limit: OnceLock<f32>,
    image: Arc<PremultipliedImage>,
    /// Monotonic identity of `image`'s contents, bumped on creation and any
    /// border backfill that changes pixels.
    image_id: u64,
}

impl mln_wire::Wire for DEMData {
    fn write(&self, w: &mut mln_wire::Writer<'_>) {
        self.dim.write(w);
        self.stride.write(w);
        self.encoding.write(w);
        self.image.write(w);
    }

    fn read(r: &mut mln_wire::Reader<'_>) -> Option<Self> {
        let dim = i32::read(r)?;
        let stride = i32::read(r)?;
        let encoding = RasterEncoding::read(r)?;
        let image = PremultipliedImage::read(r)?;
        DEMData::from_parts(dim, stride, encoding, image).ok().or_else(|| r.fail("DEM data that `new` can't make"))
    }
}

/// A 4-byte pixel at pixel index `i`.
fn pixel(data: &[u8], i: usize) -> [u8; 4] {
    [data[i * 4], data[i * 4 + 1], data[i * 4 + 2], data[i * 4 + 3]]
}

fn set_pixel(data: &mut [u8], i: usize, value: [u8; 4]) {
    data[i * 4..i * 4 + 4].copy_from_slice(&value);
}

impl DEMData {
    /// Width of the border on each side of the tile's own `dim × dim` pixels.
    /// Two pixels give hillshade's 3×3 Sobel kernel a one-pixel slope border
    /// around the tile so linear sampling interpolates seamlessly across tile
    /// boundaries.
    pub const BORDER: i32 = 2;

    /// Decodes a DEM image with `encoding`; `Err` if the image isn't square.
    pub(crate) fn new(image: &PremultipliedImage, encoding: RasterEncoding) -> Result<Self, String> {
        let dim = image.size.height as i32;
        if image.size.height != image.size.width {
            return Err("raster-dem tiles must be square.".to_owned());
        }
        let border = Self::BORDER as usize;
        // Extra border pixels per row/column for border backfilling on either edge.
        let stride = dim + 2 * Self::BORDER;
        let mut out = PremultipliedImage::new(Size::new(stride as u32, stride as u32));

        let row_bytes = dim as usize * 4;
        let stride_u = stride as usize;
        let dim_u = dim as usize;
        for y in 0..dim_u {
            let dest = ((y + border) * stride_u + border) * 4;
            let source = y * row_bytes;
            out.data[dest..dest + row_bytes].copy_from_slice(&image.data[source..source + row_bytes]);
        }

        // Initially populate the border around the image with the nearest
        // interior pixel until neighboring tiles load and backfill it.
        if dim_u > 0 {
            let data = &mut out.data;
            for y in 0..dim_u {
                let row_offset = stride_u * (y + border);
                let left = pixel(data, row_offset + border);
                let right = pixel(data, row_offset + border + dim_u - 1);
                for b in 0..border {
                    set_pixel(data, row_offset + b, left);
                    set_pixel(data, row_offset + border + dim_u + b, right);
                }
            }

            let row_stride_bytes = stride_u * 4;
            let top_src = border * row_stride_bytes;
            let bottom_src = (border + dim_u - 1) * row_stride_bytes;
            for b in 0..border {
                // top horizontal border with corners
                data.copy_within(top_src..top_src + row_stride_bytes, b * row_stride_bytes);
                // bottom horizontal border with corners
                data.copy_within(bottom_src..bottom_src + row_stride_bytes, (border + dim_u + b) * row_stride_bytes);
            }
        }

        Self::from_parts(dim, stride, encoding, out)
    }

    /// A DEM as another `DEMData` was (its members), as it reads back.
    /// Fails unless the image is `stride` by `stride` pixels with
    /// `stride == dim + 2 * BORDER` and `dim >= 0`, as `new` makes them. The
    /// sizes are checked without overflow: on wasm32 `Image::bytes` would wrap
    /// for a large stride.
    fn from_parts(dim: i32, stride: i32, encoding: RasterEncoding, image: PremultipliedImage) -> Result<Self, String> {
        let side = u32::try_from(stride).map_err(|_| format!("a DEM stride of {stride}"))?;
        let bytes = u64::from(side).checked_mul(u64::from(side)).and_then(|n| n.checked_mul(4));
        if dim < 0
            || dim.checked_add(2 * Self::BORDER) != Some(stride)
            || image.size != Size::new(side, side)
            || bytes != Some(image.data.len() as u64)
        {
            return Err(format!(
                "a {}x{} DEM image of {} bytes for dim {dim}, stride {stride}",
                image.size.width,
                image.size.height,
                image.data.len()
            ));
        }
        Ok(DEMData {
            dim,
            stride,
            encoding,
            range: OnceLock::new(),
            height_limit: OnceLock::new(),
            image: Arc::new(image),
            image_id: next_image_id(),
        })
    }

    /// The lowest and highest elevation of the tile's own pixels, without
    /// the border, in meters; 0 for a DEM of no pixels. Decoded on the first
    /// call.
    pub(crate) fn range(&self) -> (f32, f32) {
        *self.range.get_or_init(|| {
            let unpack = DemUnpack::of(self.encoding);
            let (dim, stride, border) = (self.dim as usize, self.stride as usize, Self::BORDER as usize);
            (0..dim)
                .flat_map(|y| {
                    let row = ((y + border) * stride + border) * 4;
                    self.image.data[row..row + dim * 4].as_chunks::<4>().0
                })
                .map(|&texel| unpack.decode(texel))
                .fold(None, |range: Option<(f32, f32)>, height| match range {
                    Some((min, max)) => Some((min.min(height), max.max(height))),
                    None => Some((height, height)),
                })
                .unwrap_or((0.0, 0.0))
        })
    }

    /// Largest absolute height a sample can read, including the border
    /// even after the neighbor that filled it has left the cover.
    pub(crate) fn height_limit(&self) -> f32 {
        *self.height_limit.get_or_init(|| {
            let (low, high) = self.range();
            let mut limit = low.abs().max(high.abs());
            let unpack = DemUnpack::of(self.encoding);
            let border = Self::BORDER as usize;
            let stride = self.stride as usize;
            for (y, row) in self.image.data.as_chunks::<4>().0.chunks_exact(stride).enumerate() {
                let right = if (border..stride - border).contains(&y) { stride - border } else { border };
                for &texel in row[..border].iter().chain(&row[right..]) {
                    limit = limit.max(unpack.decode(texel).abs());
                }
            }
            limit
        })
    }

    /// `idx(x, y)`.
    fn idx(&self, x: i32, y: i32) -> usize {
        debug_assert!(x >= -Self::BORDER);
        debug_assert!(x < self.dim + Self::BORDER);
        debug_assert!(y >= -Self::BORDER);
        debug_assert!(y < self.dim + Self::BORDER);
        ((y + Self::BORDER) * self.stride + (x + Self::BORDER)) as usize
    }

    /// This function takes the `DEMData` from a neighboring tile and
    /// backfills the edge/corner data in order to create a two-pixel
    /// "buffer" of image data around the tile. This lets hillshade compute
    /// Sobel derivatives at a one-pixel border around the tile so linear
    /// filtering interpolates seamlessly across tile boundaries.
    ///
    /// Returns `true` if any border pixel changed; when the border already
    /// matches the neighbor, avoids copy-on-write cloning the image.
    pub(crate) fn backfill_border(&mut self, border_tile_data: &DEMData, dx: i8, dy: i8) -> bool {
        let o = border_tile_data;

        // Tiles from the same source should always be of the same
        // dimensions. Where they aren't (tiles of different sizes, or an
        // empty one from a corrupt image), the border stays as it is.
        if self.dim != o.dim || self.dim == 0 {
            return false;
        }

        // Determine the pixel range to backfill based on which corner/edge
        // `border_tile_data` represents. For example, dx = -1, dy = -1
        // represents the upper left corner of the base tile, so we backfill
        // the 2×2 block at coordinates (-2..0, -2..0).
        let (dx, dy) = (i32::from(dx), i32::from(dy));
        let dim = self.dim;
        let border = Self::BORDER;
        let (x_min, x_max) = match dx {
            -1 => (-border, 0),
            1 => (dim, dim + border),
            _ => (0, dim),
        };
        let (y_min, y_max) = match dy {
            -1 => (-border, 0),
            1 => (dim, dim + border),
            _ => (0, dim),
        };

        let ox = -dx * dim;
        let oy = -dy * dim;
        // Clamp into the neighbor's interior so a 1×1 DEM still fills both
        // border rings from the neighbor's single pixel rather than its border.
        let neighbor_pixel = |x: i32, y: i32| {
            let nx = (x + ox).clamp(0, dim - 1);
            let ny = (y + oy).clamp(0, dim - 1);
            pixel(&o.image.data, o.idx(nx, ny))
        };

        debug_assert!(self.idx(x_min, y_min) <= self.idx(x_max - 1, y_max - 1));
        let stride = self.stride;
        let mut changed = false;
        'scan: for y in y_min..y_max {
            for x in x_min..x_max {
                let dst = ((y + border) * stride + (x + border)) as usize;
                let value = neighbor_pixel(x, y);
                if pixel(&self.image.data, dst) != value {
                    changed = true;
                    break 'scan;
                }
            }
        }
        if !changed {
            return false;
        }
        let image = Arc::make_mut(&mut self.image);
        for y in y_min..y_max {
            for x in x_min..x_max {
                let value = neighbor_pixel(x, y);
                set_pixel(&mut image.data, ((y + border) * stride + (x + border)) as usize, value);
            }
        }
        self.height_limit.take();
        self.image_id = next_image_id();
        true
    }

    /// Monotonic identity of [`shared_image`](Self::shared_image)'s contents.
    #[must_use]
    pub(crate) fn image_id(&self) -> u64 {
        self.image_id
    }

    /// The height in meters of the pixel at `x`, `y`, each from `-BORDER` to
    /// `dim + BORDER - 1`, the border's included.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn get(&self, x: i32, y: i32) -> f32 {
        DemUnpack::of(self.encoding).decode(pixel(&self.image.data, self.idx(x, y)))
    }

    #[must_use]
    pub fn image(&self) -> &PremultipliedImage {
        &self.image
    }

    /// The bordered image. A later backfill copies it first if it is shared.
    #[must_use]
    pub fn shared_image(&self) -> &Arc<PremultipliedImage> {
        &self.image
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An image with alpha 1 and pseudo-random other channels (any values
    /// do).
    fn fake_image(size: Size) -> PremultipliedImage {
        let mut img = PremultipliedImage::new(size);
        let mut state: u32 = 12345;
        for i in 0..img.bytes() {
            state = state.wrapping_mul(1_103_515_245).wrapping_add(12345);
            img.data[i] = if (i + 1) % 4 == 0 { 1 } else { ((state >> 16) % 255) as u8 };
        }
        img
    }

    #[test]
    fn a_square_dem_of_either_encoding_gets_a_two_pixel_border() {
        for encoding in [RasterEncoding::Mapbox, RasterEncoding::Terrarium] {
            let demdata = DEMData::new(&fake_image(Size::new(16, 16)), encoding).unwrap();
            assert_eq!((demdata.dim, demdata.stride), (16, 20));
            assert_eq!(demdata.image().bytes(), 20 * 20 * 4);
        }
        let image = fake_image(Size::new(16, 8));
        assert_eq!(DEMData::new(&image, RasterEncoding::Mapbox).unwrap_err(), "raster-dem tiles must be square.");
    }

    #[test]
    fn custom_encoding_decodes_with_its_factors() {
        let mut image = PremultipliedImage::new(Size::new(1, 1));
        image.data.copy_from_slice(&[10, 20, 30, 255]);
        let encoding =
            RasterEncoding::Custom { red_factor: 100.0, green_factor: 10.0, blue_factor: 0.5, base_shift: 1000.0 };
        let demdata = DEMData::new(&image, encoding).unwrap();

        // 10 * 100 + 20 * 10 + 30 * 0.5 - 1000
        assert_eq!(demdata.get(0, 0), 215.0);
    }

    /// The range is of the tile's own pixels, not its border, which a
    /// neighbour's lower or higher edge fills.
    #[test]
    fn range_of_the_interior() {
        // Terrarium heights 0, 1, 2, 3 m (r 128, g = height).
        let mut image = PremultipliedImage::new(Size::new(2, 2));
        for (i, texel) in image.data.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            *texel = [128, i as u8, 0, 255];
        }
        let mut dem = DEMData::new(&image, RasterEncoding::Terrarium).unwrap();
        assert_eq!(dem.range.get(), None, "decoded only when read");
        assert_eq!(dem.range(), (0.0, 3.0));

        assert_eq!(dem.height_limit(), 3.0);
        let mut deep = PremultipliedImage::new(Size::new(2, 2));
        deep.data.copy_from_slice(&[[0, 0, 0, 255]; 4].concat());
        let deep = DEMData::new(&deep, RasterEncoding::Terrarium).unwrap();
        let shared = dem.clone();
        dem.backfill_border(&deep, -1, 0);
        assert_eq!(dem.range(), (0.0, 3.0));
        let mut fresh = DEMData::new(&image, RasterEncoding::Terrarium).unwrap();
        fresh.backfill_border(&deep, -1, 0);
        assert_eq!(fresh.range(), (0.0, 3.0), "a range read after a backfill");
        assert_eq!(dem.get(-1, 0), -32768.0);
        assert_eq!(dem.height_limit(), 32768.0);
        assert_eq!(shared.get(-1, 0), 0.0, "a backfill copies a shared image");

        let empty = DEMData::new(&PremultipliedImage::default(), RasterEncoding::Mapbox).unwrap();
        assert_eq!(empty.range(), (0.0, 0.0));
    }

    /// Until a neighbour fills it, the border repeats the nearest pixel.
    #[test]
    fn the_border_starts_as_the_nearest_edge() {
        let image1 = fake_image(Size::new(4, 4));
        let dem1 = DEMData::new(&image1, RasterEncoding::Mapbox).unwrap();

        for x in -2..6 {
            for y in -2..6 {
                assert_eq!(dem1.get(x, y), dem1.get(x.clamp(0, 3), y.clamp(0, 3)), "at ({x}, {y})");
            }
        }
    }

    #[test]
    fn a_neighbour_fills_the_border_on_its_side_with_its_facing_edge() {
        let mut dem = DEMData::new(&fake_image(Size::new(4, 4)), RasterEncoding::Mapbox).unwrap();
        let neighbour = DEMData::new(&fake_image(Size::new(4, 4)), RasterEncoding::Mapbox).unwrap();
        let strip = |xs: std::ops::Range<i32>, ys: std::ops::Range<i32>| -> Vec<(i32, i32)> {
            ys.flat_map(move |y| xs.clone().map(move |x| (x, y))).collect()
        };
        let cases = [
            (-1, 0, strip(-2..0, 0..4), strip(2..4, 0..4)),
            (0, -1, strip(0..4, -2..0), strip(0..4, 2..4)),
            (1, 0, strip(4..6, 0..4), strip(0..2, 0..4)),
            (0, 1, strip(0..4, 4..6), strip(0..4, 0..2)),
            (-1, 1, strip(-2..0, 4..6), strip(2..4, 0..2)),
            (1, 1, strip(4..6, 4..6), strip(0..2, 0..2)),
            (-1, -1, strip(-2..0, -2..0), strip(2..4, 2..4)),
            (1, -1, strip(4..6, -2..0), strip(0..2, 2..4)),
        ];
        for (dx, dy, border, facing) in cases {
            dem.backfill_border(&neighbour, dx, dy);
            for ((x, y), (fx, fy)) in border.into_iter().zip(facing) {
                assert_eq!(dem.get(x, y), neighbour.get(fx, fy), "({dx}, {dy}) at ({x}, {y})");
            }
        }
    }

    // A neighbour of another size leaves the border as it is.
    #[test]
    fn backfill_border_of_another_size() {
        let mut dem = DEMData::new(&fake_image(Size::new(4, 4)), RasterEncoding::Mapbox).unwrap();
        let border = dem.get(-1, -1);
        let larger = DEMData::new(&fake_image(Size::new(8, 8)), RasterEncoding::Mapbox).unwrap();
        let empty = DEMData::new(&PremultipliedImage::default(), RasterEncoding::Mapbox).unwrap();
        for (dx, dy) in [(-1, -1), (0, 1), (1, 0)] {
            dem.backfill_border(&larger, dx, dy);
            dem.backfill_border(&empty, dx, dy);
        }
        assert_eq!(dem.get(-1, -1), border);
        let mut empty = empty;
        empty.backfill_border(&empty.clone(), -1, -1);
    }
}
