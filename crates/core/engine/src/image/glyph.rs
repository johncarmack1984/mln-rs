//! A shaped string shares the label glyph cache and occupies one image box.

use mln_plugin::StyleImageInfo;
use mln_style::bitmap::{AlphaImage, PremultipliedImage};
use mln_style::error::Error;

use super::provider::Output;
use crate::text::glyph::{
    FlatGlyphBitmap, Glyph, GlyphDependencies, GlyphFont, GlyphID, PaletteIndices, TextOrientation,
};
use crate::text::glyph_store::{GlyphRanges, GlyphStore, GlyphUse, GlyphWait, ResolvedGlyphs};
use crate::text::tagged_string::font_stack_hash;
use crate::tile_store::layer_resources::LoadCx;

#[derive(Default)]
pub(super) struct Batch {
    dependencies: GlyphDependencies,
    requests: Vec<Request>,
}

struct Request {
    id: String,
    scale: u8,
    stack: Vec<String>,
    runs: Vec<(GlyphFont, TextOrientation, Vec<char>)>,
}

impl Batch {
    pub(super) fn add(&mut self, id: &str, family: &str, text: &str, scale: u8, store: &GlyphStore) {
        let stack = vec![family.to_owned()];
        let mut runs: Vec<(GlyphFont, TextOrientation, Vec<char>)> = Vec::new();
        // Bidi orders runs across the whole line. In a right-to-left run
        // reverse the face spans, leaving their text in logical order for shaping.
        'line: for run in crate::text::visual_runs(&text.chars().collect::<Vec<_>>()) {
            let start = runs.len();
            for ch in run.text {
                if mln_style::i18n::is_variation_selector(ch)
                    && let Some((_, _, chars)) = runs[start..].last_mut()
                {
                    chars.push(ch);
                    continue;
                }
                let Some(face) = store.named_face(family, ch) else {
                    runs.clear();
                    break 'line;
                };
                if let Some((last, _, chars)) = runs[start..].last_mut()
                    && *last == face
                {
                    chars.push(ch);
                } else {
                    runs.push((face, TextOrientation::Run { rtl: run.rtl }, vec![ch]));
                }
            }
            if run.rtl {
                runs[start..].reverse();
            }
        }
        for (face, orientation, chars) in &runs {
            // The face must load before shaping can identify the actual glyphs.
            self.dependencies.record_pbf_glyphs(&stack, 0, [GlyphID::with_type(0, *face)]);
            self.dependencies.record_shape(
                stack.clone(),
                (*face, *orientation, None),
                chars.clone(),
                PaletteIndices::default(),
                scale,
            );
        }
        self.requests.push(Request { id: id.to_owned(), scale, stack, runs });
    }

    pub(super) fn resolve(
        self,
        store: &mut GlyphStore,
        wait: &mut GlyphWait,
        cx: &LoadCx<'_>,
        mut publish: impl FnMut(String, u8, Result<Output, Error>),
    ) -> Option<GlyphRanges> {
        if self.requests.is_empty() {
            return Some(GlyphRanges::default());
        }
        let resolved = store.resolve(&self.dependencies, wait, cx.file_source, cx.inbox, GlyphUse::Sprite)?;
        for request in self.requests {
            let image = request.image(&resolved);
            if image.is_none() && resolved.failed.iter().any(|(stack, _)| stack == &request.stack) {
                continue;
            }
            let image = image.ok_or_else(|| Error::failed("font image has missing glyphs or no ink"));
            publish(request.id, request.scale, image);
        }
        Some(resolved.failed)
    }
}

struct Part<'a> {
    origin: [f32; 2],
    left: f32,
    top: f32,
    ratio: [f32; 2],
    bitmap: FlatGlyphBitmap<'a>,
}

impl<'a> Part<'a> {
    fn from_glyph(glyph: &'a Glyph, origin: [f32; 2]) -> Option<Self> {
        let bitmap = glyph.flatten_bitmap()?;
        let [pad_x, pad_y] = glyph.metrics.bitmap_padding();
        Some(Self {
            origin,
            left: glyph.metrics.left - pad_x,
            top: -glyph.metrics.top - pad_y,
            ratio: glyph.metrics.texture_scale(),
            bitmap,
        })
    }
}

impl Request {
    fn image(&self, resolved: &ResolvedGlyphs) -> Option<Output> {
        let hash = font_stack_hash(&self.stack);
        let mut pen = 0.;
        let mut parts = Vec::new();
        let mut budget = 64 * 1024 * 1024usize;
        for (face, orientation, text) in &self.runs {
            let key = (*face, *orientation, None);
            let shaped = resolved.shaping.get(&self.stack)?.get(&key)?.get(text)?;
            if shaped.glyphs.is_empty() || shaped.has_missing_glyph() {
                return None;
            }
            for item in &shaped.glyphs {
                let glyph = resolved
                    .color_glyphs
                    .get(&hash)
                    .and_then(|m| m.get(&(item.id, self.scale)))
                    .map(AsRef::as_ref)
                    .or_else(|| resolved.glyphs.get(&hash)?.get(&item.id)?.as_deref())?;
                if !glyph.bitmap.size().is_empty() {
                    let size = glyph.bitmap.size();
                    budget =
                        budget.checked_sub((size.width as usize).checked_mul(size.height as usize)?.checked_mul(4)?)?;
                    parts.push(Part::from_glyph(glyph, [pen + item.adjust.x_offset, item.adjust.y_offset])?);
                }
                pen += item.adjust.advance;
            }
        }
        if parts.len() == 1
            && let FlatGlyphBitmap::Sdf(image) = parts[0].bitmap
            && parts[0].ratio[0] == parts[0].ratio[1]
        {
            let pixels = image.data.iter().flat_map(|&a| [a; 4]).collect();
            return Some(Output::pixels(
                StyleImageInfo {
                    width: image.size.width,
                    height: image.size.height,
                    pixel_ratio: parts[0].ratio[0],
                    sdf: true,
                },
                pixels,
            ));
        }
        combine(&parts, self.scale)
    }
}

fn combine(parts: &[Part<'_>], scale: u8) -> Option<Output> {
    parts.first()?;
    let sdf = parts.iter().all(|p| p.bitmap.is_sdf());
    let density = if sdf { 2. } else { f32::from(scale) };
    // Recover each glyph's outward-rounded logical bounds before
    // applying fractional shaping offsets. Otherwise rounding a COLR
    // bitmap to texels can change the run's layout box across densities.
    let (mut left, mut top) = (f32::INFINITY, f32::INFINITY);
    let (mut right, mut bottom) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
    for p in parts {
        let [x, y] = p.origin;
        let size = p.bitmap.size();
        let r = p.left + size.width as f32 / p.ratio[0];
        let b = p.top + size.height as f32 / p.ratio[1];
        let [l, t, r, b] =
            if p.bitmap.is_sdf() { [p.left, p.top, r, b] } else { [p.left.floor(), p.top.floor(), r.ceil(), b.ceil()] };
        left = left.min(x + l);
        top = top.min(y + t);
        right = right.max(x + r);
        bottom = bottom.max(y + b);
    }
    let origin_x = left.floor();
    let origin_y = top.floor();
    let width = ((right.ceil() - origin_x) * density) as usize;
    let height = ((bottom.ceil() - origin_y) * density) as usize;
    if !(1..=4096).contains(&width) || !(1..=4096).contains(&height) {
        return None;
    }

    let rgba = if sdf {
        combine_sdf(parts, origin_x, origin_y, width, height, density)?
    } else {
        combine_rgba(parts, origin_x, origin_y, width, height, density)
    };
    Some(Output::pixels(StyleImageInfo { width: width as u32, height: height as u32, pixel_ratio: density, sdf }, rgba))
}

/// Destination pixel bounds covered by a zero-border bilinear filter over `p`.
fn filter_bounds(
    p: &Part<'_>,
    origin_x: f32,
    origin_y: f32,
    width: usize,
    height: usize,
    density: f32,
) -> (f32, f32, std::ops::Range<usize>, std::ops::Range<usize>) {
    let size = p.bitmap.size();
    let x0 = (p.origin[0] + p.left - origin_x) * density;
    let y0 = (p.origin[1] + p.top - origin_y) * density;
    let margin_x = 0.5 * density / p.ratio[0];
    let margin_y = 0.5 * density / p.ratio[1];
    let min_x = (x0 - margin_x).floor().max(0.0) as usize;
    let min_y = (y0 - margin_y).floor().max(0.0) as usize;
    let max_x = ((x0 + size.width as f32 * density / p.ratio[0] + margin_x).ceil().max(0.0) as usize).min(width);
    let max_y = ((y0 + size.height as f32 * density / p.ratio[1] + margin_y).ceil().max(0.0) as usize).min(height);
    (x0, y0, min_x..max_x, min_y..max_y)
}

/// Combines multiple SDF glyphs directly via bilinear max-distance union.
///
/// Each glyph encodes signed distance in logical 24 px/em units (`0.75 + d / 8.0`),
/// so taking the pointwise maximum is exact everywhere outside the union (halos)
/// and along non-overlapping boundaries without re-rasterizing through `tiny_sdf`.
fn combine_sdf(
    parts: &[Part<'_>],
    origin_x: f32,
    origin_y: f32,
    width: usize,
    height: usize,
    density: f32,
) -> Option<Vec<u8>> {
    let mut dist = vec![0.0f32; width * height];
    for p in parts {
        let FlatGlyphBitmap::Sdf(image) = p.bitmap else {
            return None;
        };
        let (sw, sh) = (image.size.width as f32, image.size.height as f32);
        let (x0, y0, xs, ys) = filter_bounds(p, origin_x, origin_y, width, height, density);
        let step_x = p.ratio[0] / density;
        let step_y = p.ratio[1] / density;
        for y in ys {
            let sy = (y as f32 + 0.5 - y0) * step_y - 0.5;
            if sy <= -1.0 || sy >= sh {
                continue;
            }
            let row = y * width;
            for x in xs.clone() {
                let sx = (x as f32 + 0.5 - x0) * step_x - 0.5;
                if sx <= -1.0 || sx >= sw {
                    continue;
                }
                let sample = sample_bilinear_alpha(image, sx, sy);
                if let Some(dst) = dist.get_mut(row + x)
                    && sample > *dst
                {
                    *dst = sample;
                }
            }
        }
    }
    let mut rgba = vec![0u8; width * height * 4];
    for (pixel, d) in rgba.as_chunks_mut::<4>().0.iter_mut().zip(dist) {
        pixel.fill(to_u8(d));
    }
    Some(rgba)
}

/// Composites color (and any mixed SDF) glyphs into a premultiplied sRGBA image
/// using zero-border bilinear sampling and source-over blending.
fn combine_rgba(
    parts: &[Part<'_>],
    origin_x: f32,
    origin_y: f32,
    width: usize,
    height: usize,
    density: f32,
) -> Vec<u8> {
    let mut rgba = vec![0u8; width * height * 4];
    for p in parts {
        let size = p.bitmap.size();
        let (sw, sh) = (size.width as f32, size.height as f32);
        let (x0, y0, xs, ys) = filter_bounds(p, origin_x, origin_y, width, height, density);
        let step_x = p.ratio[0] / density;
        let step_y = p.ratio[1] / density;
        for y in ys {
            let sy = (y as f32 + 0.5 - y0) * step_y - 0.5;
            if sy <= -1.0 || sy >= sh {
                continue;
            }
            let row = y * width;
            for x in xs.clone() {
                let sx = (x as f32 + 0.5 - x0) * step_x - 0.5;
                if sx <= -1.0 || sx >= sw {
                    continue;
                }
                let src = match &p.bitmap {
                    FlatGlyphBitmap::Sdf(image) => {
                        let d = sample_bilinear_alpha(image, sx, sy);
                        let a = ((d - 0.75) * 8.0 * density + 0.5).clamp(0.0, 1.0);
                        [0.0, 0.0, 0.0, a]
                    }
                    FlatGlyphBitmap::Color(image) => sample_bilinear_rgba(image, sx, sy),
                };
                if src[3] > 0.0
                    && let Some(dst) = rgba.get_mut((row + x) * 4..(row + x) * 4 + 4)
                {
                    blend_premul(dst, src);
                }
            }
        }
    }
    rgba
}

fn sample_bilinear_alpha(image: &AlphaImage, sx: f32, sy: f32) -> f32 {
    let (w, h) = (image.size.width as usize, image.size.height as usize);
    let x0 = sx.floor() as isize;
    let y0 = sy.floor() as isize;
    let fx = sx - x0 as f32;
    let fy = sy - y0 as f32;
    let at = |x: isize, y: isize| -> f32 {
        if x < 0 || y < 0 || x >= w as isize || y >= h as isize {
            return 0.0;
        }
        image.data.get(y as usize * w + x as usize).map_or(0.0, |&v| f32::from(v) / 255.0)
    };
    let top = at(x0, y0) * (1.0 - fx) + at(x0 + 1, y0) * fx;
    let bottom = at(x0, y0 + 1) * (1.0 - fx) + at(x0 + 1, y0 + 1) * fx;
    top * (1.0 - fy) + bottom * fy
}

fn sample_bilinear_rgba(image: &PremultipliedImage, sx: f32, sy: f32) -> [f32; 4] {
    let (w, h) = (image.size.width as usize, image.size.height as usize);
    let x0 = sx.floor() as isize;
    let y0 = sy.floor() as isize;
    let fx = sx - x0 as f32;
    let fy = sy - y0 as f32;
    let at = |x: isize, y: isize| -> [f32; 4] {
        if x < 0 || y < 0 || x >= w as isize || y >= h as isize {
            return [0.0; 4];
        }
        let i = (y as usize * w + x as usize) * 4;
        image.data.get(i..i + 4).map_or([0.0; 4], |p| std::array::from_fn(|k| f32::from(p[k]) / 255.0))
    };
    let w00 = (1.0 - fx) * (1.0 - fy);
    let w10 = fx * (1.0 - fy);
    let w01 = (1.0 - fx) * fy;
    let w11 = fx * fy;
    let p00 = at(x0, y0);
    let p10 = at(x0 + 1, y0);
    let p01 = at(x0, y0 + 1);
    let p11 = at(x0 + 1, y0 + 1);
    std::array::from_fn(|k| p00[k] * w00 + p10[k] * w10 + p01[k] * w01 + p11[k] * w11)
}

fn blend_premul(dst: &mut [u8], src: [f32; 4]) {
    let inv = 1.0 - src[3];
    let a = to_u8(src[3] + f32::from(dst[3]) / 255.0 * inv);
    dst[3] = a;
    for k in 0..3 {
        dst[k] = to_u8(src[k] + f32::from(dst[k]) / 255.0 * inv).min(a);
    }
}

fn to_u8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

#[cfg(test)]
mod tests {
    use std::borrow::Cow;

    use mln_style::size::Size;

    use super::*;

    fn color_part(origin: [f32; 2], pixels: PremultipliedImage, ratio: f32) -> Part<'static> {
        Part { origin, left: 0.0, top: 0.0, ratio: [ratio; 2], bitmap: FlatGlyphBitmap::Color(Cow::Owned(pixels)) }
    }

    #[test]
    fn combine_bilinear_resamples_fractional_color_offsets() {
        // 2x1 opaque red bar shifted by 0.5 logical units at scale 1 (half-pixel shift).
        let img = PremultipliedImage::from_vec(Size::new(2, 1), vec![255, 0, 0, 255, 255, 0, 0, 255]);
        let parts = [color_part([0.5, 0.0], img, 1.0)];
        let output = combine(&parts, 1).expect("combined");
        // Logical span is 0.5..2.5 -> canvas 0..3 -> 3 pixels wide.
        let rgba = combine_rgba(&parts, 0.0, 0.0, 3, 1, 1.0);
        assert_eq!(rgba.len(), 12);
        // Leading and trailing edges are half-covered; center pixel is opaque red.
        assert_eq!(&rgba[0..4], &[128, 0, 0, 128]);
        assert_eq!(&rgba[4..8], &[255, 0, 0, 255]);
        assert_eq!(&rgba[8..12], &[128, 0, 0, 128]);
        // Ensure combine() produced a valid Output for the same input.
        let _ = output;
    }

    #[test]
    fn combine_sdf_takes_bilinear_max_distance_union() {
        // Two 2D SDF strips at 4/3x (32 px/em) placed side by side.
        // Linear distance ramp in logical units: 0.75 + d / 8.0.
        let ramp = |w: u32, h: u32, center_x: f32| {
            let mut row = Vec::with_capacity(w as usize);
            for i in 0..w {
                let d_logical = 1.0 - ((i as f32 + 0.5) / (4.0 / 3.0) - center_x).abs();
                row.push(to_u8(0.75 + d_logical / 8.0));
            }
            let data: Vec<u8> = std::iter::repeat_n(row, h as usize).flatten().collect();
            AlphaImage::from_vec(Size::new(w, h), data)
        };
        let a = ramp(8, 4, 3.0);
        let b = ramp(8, 4, 3.0);
        let parts = [
            Part { origin: [0.0, 0.0], left: 0.0, top: 0.0, ratio: [4.0 / 3.0; 2], bitmap: FlatGlyphBitmap::Sdf(&a) },
            Part { origin: [4.0, 0.0], left: 0.0, top: 0.0, ratio: [4.0 / 3.0; 2], bitmap: FlatGlyphBitmap::Sdf(&b) },
        ];
        // Sample the middle row (y = 2) away from the top/bottom zero border.
        let rgba = combine_sdf(&parts, 0.0, 0.0, 20, 6, 2.0).expect("sdf");
        let row: Vec<u8> = rgba[2 * 20 * 4..3 * 20 * 4].iter().skip(3).step_by(4).copied().collect();
        // Peaks near x = 3*2 = 6 and x = 7*2 = 14 (d = +1.0 -> 0.875 -> 223).
        assert!(row[5].max(row[6]) >= 210, "first peak missing: {row:?}");
        assert!(row[13].max(row[14]) >= 210, "second peak missing: {row:?}");
        // Midpoint x = 9..=10 is ~2 logical units from both centers (d = -1.0 -> 0.625 -> 159),
        // strictly below both peaks and symmetric across both glyphs.
        assert_eq!(row[9], row[10]);
        assert!((150..=170).contains(&row[10]), "expected smooth halo valley at midpoint, got {row:?}");
    }

    #[test]
    fn combine_mixed_sdf_and_color_composites_antialiased_foreground() {
        // 2x2 SDF with value 0.75 (on edge -> 50% coverage) over a 2x2 opaque green glyph.
        let green = PremultipliedImage::from_vec(Size::new(2, 2), [0, 255, 0, 255].repeat(4));
        let edge = AlphaImage::from_vec(Size::new(2, 2), vec![to_u8(0.75); 4]);
        let parts = [
            color_part([0.0, 0.0], green, 1.0),
            Part { origin: [0.0, 0.0], left: 0.0, top: 0.0, ratio: [1.0; 2], bitmap: FlatGlyphBitmap::Sdf(&edge) },
        ];
        let rgba = combine_rgba(&parts, 0.0, 0.0, 2, 2, 1.0);
        // 50% black over opaque green -> [0, ~128, 0, 255].
        assert_eq!(rgba[0], 0);
        assert!((126..=130).contains(&rgba[1]), "expected half-darkened green, got {:?}", &rgba[0..4]);
        assert_eq!(rgba[2], 0);
        assert_eq!(rgba[3], 255);
    }
}
