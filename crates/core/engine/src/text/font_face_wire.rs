//! The records the browser build's shaper module (`ffi/web-shaper`) returns
//! to the map's instance: fixed-length runs of floats in JavaScript typed
//! arrays, one run per glyph.

use mln_style::size::Size;

use crate::text::glyph::{GlyphMetrics, GlyphPaint};
use crate::text::{GlyphAdjust, GlyphFlags};

/// A shaped glyph: `[code, x_offset, y_offset, advance, (cluster << 8) | flags]`
/// as `f32`. The packed cluster and flags use at most 24 bits, which `f32`
/// represents without loss.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct WireGlyph {
    pub code: u16,
    pub cluster: u16,
    pub flags: GlyphFlags,
    pub adjust: GlyphAdjust,
}

impl WireGlyph {
    pub const LEN: usize = 5;

    #[must_use]
    pub fn encode(self) -> [f32; Self::LEN] {
        let GlyphAdjust { x_offset, y_offset, advance } = self.adjust;
        let meta = (u32::from(self.cluster) << 8) | u32::from(self.flags.bits());
        [f32::from(self.code), x_offset, y_offset, advance, meta as f32]
    }

    #[must_use]
    pub fn decode(record: [f32; Self::LEN]) -> Self {
        let [code, x_offset, y_offset, advance, meta] = record;
        let meta = meta as u32;
        WireGlyph {
            code: code as u16,
            cluster: (meta >> 8) as u16,
            flags: GlyphFlags::from_bits(meta as u8),
            adjust: GlyphAdjust::new(x_offset, y_offset, advance),
        }
    }

    /// The whole records in `wire`; a trailing partial record is left out.
    #[must_use]
    pub fn records(wire: &[f32]) -> &[[f32; Self::LEN]] {
        wire.as_chunks().0
    }
}

/// A rasterized glyph's metrics and its bitmap's size: `[width, height,
/// left, top, advance, texture_scale_x, texture_scale_y, color_planes,
/// bitmap width, bitmap height]` as `f64`. An outline field uses -1 for color planes.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct WireMetrics {
    pub metrics: GlyphMetrics,
    pub bitmap: Size,
}

impl WireMetrics {
    pub const LEN: usize = 10;

    #[must_use]
    pub fn encode(&self) -> [f64; Self::LEN] {
        let m = &self.metrics;
        let [sx, sy] = m.texture_scale();
        [
            f64::from(m.width),
            f64::from(m.height),
            f64::from(m.left),
            f64::from(m.top),
            f64::from(m.advance),
            f64::from(sx),
            f64::from(sy),
            if m.paint == GlyphPaint::OUTLINE { -1.0 } else { f64::from(m.paint.planes()) },
            f64::from(self.bitmap.width),
            f64::from(self.bitmap.height),
        ]
    }

    #[must_use]
    pub fn decode(record: [f64; Self::LEN]) -> Self {
        let [
            width,
            height,
            left,
            top,
            advance,
            texture_scale_x,
            texture_scale_y,
            color_planes,
            bitmap_width,
            bitmap_height,
        ] = record;
        WireMetrics {
            metrics: GlyphMetrics {
                width: width as u32,
                height: height as u32,
                left: left as f32,
                top: top as f32,
                advance: advance as u32,
                texture_scale: [texture_scale_x as f32, texture_scale_y as f32],
                paint: if color_planes < 0.0 {
                    GlyphPaint::OUTLINE
                } else {
                    GlyphPaint::from_planes(color_planes as u32)
                },
            },
            bitmap: Size::new(bitmap_width as u32, bitmap_height as u32),
        }
    }

    /// The whole records in `wire`; a trailing partial record is left out.
    #[must_use]
    pub fn records(wire: &[f64]) -> &[[f64; Self::LEN]] {
        wire.as_chunks().0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn glyph_record_is_code_then_offsets_then_advance_and_meta() {
        let glyph = WireGlyph {
            code: 513,
            cluster: u16::MAX,
            flags: GlyphFlags::UNSAFE_TO_BREAK,
            adjust: GlyphAdjust::new(1.5, -2.25, 12.0),
        };
        assert_eq!(WireGlyph::decode(glyph.encode()), glyph);
    }

    #[test]
    fn metrics_record_is_metrics_then_bitmap_size() {
        let metrics = WireMetrics {
            metrics: GlyphMetrics {
                width: 10,
                height: 14,
                left: -1.5,
                top: -20.0,
                advance: 11,
                texture_scale: [4.0, 2.0],
                paint: GlyphPaint::from_planes(0x2_5555),
            },
            bitmap: Size::new(16, 20),
        };
        assert_eq!(metrics.encode(), [10.0, 14.0, -1.5, -20.0, 11.0, 4.0, 2.0, 152_917.0, 16.0, 20.0]);
        assert_eq!(WireMetrics::decode(metrics.encode()), metrics);
    }

    #[test]
    fn the_atlas_distinguishes_outline_fields_from_platform_coverage() {
        for paint in [GlyphPaint::OUTLINE, GlyphPaint::SDF] {
            let glyph = WireMetrics {
                metrics: GlyphMetrics { paint, texture_scale: [4.0 / 3.0; 2], ..GlyphMetrics::default() },
                bitmap: Size::new(42, 52),
            };
            assert_eq!(WireMetrics::decode(glyph.encode()), glyph);
            assert!(!paint.is_color());
        }
    }

    #[test]
    fn records_leave_out_a_trailing_partial_record() {
        assert_eq!(WireGlyph::records(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]), &[[1.0, 2.0, 3.0, 4.0, 5.0]]);
        assert_eq!(WireMetrics::records(&[0.0; 19]).len(), 1);
    }
}
