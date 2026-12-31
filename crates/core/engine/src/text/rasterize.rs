//! A face supplies an outline in 24 px/em layout coordinates. The atlas
//! takes a 32 px/em signed distance field measured from that outline.

use std::cell::Cell;

use ab_glyph_rasterizer::{Point, Rasterizer, point};
use glam::Vec4;
use mln_style::bitmap::AlphaImage;
use mln_style::size::Size;
use skrifa::{DrawMemory, GlyphId, PathSink};

use crate::text::face::{Face, SDF_FONT_SIZE};
use crate::text::glyph::{Glyph, GlyphBitmap, GlyphID, GlyphPaint};

/// One piece of an outline, in pixels with y up.
#[derive(Clone, Copy)]
enum Segment {
    Line(Point, Point),
    Quad(Point, Point, Point),
    Cubic(Point, Point, Point, Point),
}

/// The closed contours of a drawn outline and their control box.
#[derive(Default)]
struct Outline {
    segments: Vec<Segment>,
    start: Option<Point>,
    current: Point,
    /// The control box: `[x_min, y_min, x_max, y_max]`.
    bounds: Option<[f32; 4]>,
}

impl Outline {
    fn clear(&mut self) {
        self.segments.clear();
        self.start = None;
        self.current = point(0.0, 0.0);
        self.bounds = None;
    }

    fn add_point(&mut self, x: f32, y: f32) -> Point {
        self.bounds = Some(match self.bounds {
            Some([x_min, y_min, x_max, y_max]) => [x_min.min(x), y_min.min(y), x_max.max(x), y_max.max(y)],
            None => [x, y, x, y],
        });
        point(x, y)
    }

    /// Left, top, width and height rounded out to whole pixels. An
    /// oversized glyph keeps its advance but has an empty bitmap.
    fn bitmap_box(&self) -> (i32, i32, u32, u32) {
        let [x_min, y_min, x_max, y_max] = self.bounds.unwrap_or_default().map(f64::from);
        let (left, bottom, right, top) = (x_min.floor(), y_min.floor(), x_max.ceil(), y_max.ceil());
        let (width, height) = (right - left, top - bottom);
        if width <= f64::from(Glyph::MAX_DIMENSION)
            && height <= f64::from(Glyph::MAX_DIMENSION)
            && [left, bottom, right, top].iter().all(|v| (-32768.0..=32767.0).contains(v))
        {
            (left as i32, top as i32, width as u32, height as u32)
        } else {
            (0, 0, 0, 0)
        }
    }

    fn close_contour(&mut self) {
        if let Some(start) = self.start.take()
            && start != self.current
        {
            self.segments.push(Segment::Line(self.current, start));
        }
    }
}

impl PathSink for Outline {
    fn move_to(&mut self, x: f32, y: f32) {
        self.close_contour();
        self.current = self.add_point(x, y);
        self.start = Some(self.current);
    }
    fn line_to(&mut self, x: f32, y: f32) {
        let to = self.add_point(x, y);
        self.segments.push(Segment::Line(self.current, to));
        self.current = to;
    }
    fn quad_to(&mut self, cx0: f32, cy0: f32, x: f32, y: f32) {
        let c = self.add_point(cx0, cy0);
        let to = self.add_point(x, y);
        self.segments.push(Segment::Quad(self.current, c, to));
        self.current = to;
    }
    fn curve_to(&mut self, cx0: f32, cy0: f32, cx1: f32, cy1: f32, x: f32, y: f32) {
        let c0 = self.add_point(cx0, cy0);
        let c1 = self.add_point(cx1, cy1);
        let to = self.add_point(x, y);
        self.segments.push(Segment::Cubic(self.current, c0, c1, to));
        self.current = to;
    }
    fn close(&mut self) {
        self.close_contour();
    }
}

fn times(p: Point, k: f32) -> Point {
    point(p.x * k, p.y * k)
}

/// Emits a quadratic Bézier curve as 2^k lines of
/// equal parameter steps, the fewest that keep the curve's second difference
/// within a quarter pixel on each axis (a sixteenth of a pixel off the
/// curve at most).
fn draw_quad(line: &mut impl FnMut(Point, Point), p0: Point, p1: Point, p2: Point) {
    let a = p0 - times(p1, 2.0) + p2;
    let mut deviation = a.x.abs().max(a.y.abs());
    let mut pieces = 1u32;
    while deviation > 0.25 && pieces < 1 << 16 {
        deviation /= 4.0;
        pieces *= 2;
    }
    let mut from = p0;
    for i in 1..=pieces {
        let t = i as f32 / pieces as f32;
        let u = 1.0 - t;
        let to = if i == pieces { p2 } else { times(p0, u * u) + times(p1, 2.0 * u * t) + times(p2, t * t) };
        line(from, to);
        from = to;
    }
}

/// Emits a cubic Bézier curve as lines, halving it until
/// both control points lie within half a pixel, on each axis, of where a
/// straight line would put them.
fn draw_cubic(line: &mut impl FnMut(Point, Point), p0: Point, p1: Point, p2: Point, p3: Point, depth: u32) {
    let off = |v: Point| v.x.abs() > 0.5 || v.y.abs() > 0.5;
    if depth < 16 && (off(times(p3, 2.0) - times(p2, 3.0) + p0) || off(p3 - times(p1, 3.0) + times(p0, 2.0))) {
        let half = |a: Point, b: Point| times(a + b, 0.5);
        let (p01, p12, p23) = (half(p0, p1), half(p1, p2), half(p2, p3));
        let (p012, p123) = (half(p01, p12), half(p12, p23));
        let mid = half(p012, p123);
        draw_cubic(line, p0, p01, p012, mid, depth + 1);
        draw_cubic(line, mid, p123, p23, p3, depth + 1);
    } else {
        line(p0, p3);
    }
}

const DENSITY: f32 = 32.0 / SDF_FONT_SIZE as f32;
/// The atlas adds the last texel of the six-unit halo margin.
const PAD: u32 = (6.0 * DENSITY) as u32 - 1;
const RADIUS: f32 = 8.0 * DENSITY;

/// Squared distances from texel centers to the closest part of the outline.
/// Only segments within six layout units can affect the encoded value.
#[derive(Default)]
struct Distances {
    squared: Vec<Vec4>,
    stride: usize,
    budget: usize,
}

impl Distances {
    const REACH: f32 = (PAD + 1) as f32;
    const REACH_SQ: Vec4 = Vec4::splat(Self::REACH * Self::REACH);

    fn reset(&mut self, size: Size) {
        self.stride = (size.width as usize).div_ceil(4);
        self.squared.clear();
        self.squared.resize(self.stride * size.height as usize, Self::REACH_SQ);
        // Cap work on pathological paths. Past this many distance comparisons
        // the already accumulated coverage supplies a bounded-cost field.
        self.budget = 2_000_000;
    }

    fn add_line(&mut self, a: Point, b: Point) {
        let delta = b - a;
        let len2 = delta.x * delta.x + delta.y * delta.y;
        if len2 == 0.0 || self.budget == 0 {
            return;
        }
        let inv = len2.recip();
        let span = |a: f32, b: f32, limit: usize| {
            let lo = (a.min(b) - Self::REACH - 0.5).ceil() as usize;
            let hi = (a.max(b) + Self::REACH + 0.5).floor() as usize;
            lo.min(limit)..hi.min(limit)
        };
        // Round out to four texels at a time. Beyond the search radius
        // a segment cannot lower a stored distance.
        let xs = span(a.x, b.x, self.stride * 4);
        let xs = xs.start / 4..xs.end.div_ceil(4);
        let ys = span(a.y, b.y, self.squared.len() / self.stride);
        self.budget = self.budget.saturating_sub(4 * xs.len() * ys.len());
        if self.budget == 0 {
            return;
        }
        // Keep scalar operands rather than `Vec4::splat`: glam's SSE2/NEON
        // `splat` lowers `[v; 4]` as a 4-iteration stack-store loop under
        // `opt-level = "s"`, whereas scalar ops emit direct SIMD broadcasts.
        let first = Vec4::new(0.5, 1.5, 2.5, 3.5) + ((xs.start * 4) as f32 - a.x);
        for y in ys {
            let dy = y as f32 + 0.5 - a.y;
            let row = y * self.stride;
            let mut dx = first;
            for distance in &mut self.squared[row + xs.start..row + xs.end] {
                let t = ((dx * delta.x + dy * delta.y) * inv).clamp(Vec4::ZERO, Vec4::ONE);
                let x = dx - t * delta.x;
                let y = dy - t * delta.y;
                *distance = distance.min(x * x + y * y);
                dx += 4.0;
            }
        }
    }

    fn finish(&self, size: Size, coverage: &Rasterizer) -> AlphaImage {
        let mut bitmap = AlphaImage::new(size);
        // A contour inside another filled contour isn't an edge of the
        // silhouette. Measure the union in that case, including for fonts
        // that omit the overlap flag.
        let mut overlap = self.budget == 0;
        coverage.for_each_pixel_2d(|x, y, alpha| {
            let (x, y) = (x as usize, y as usize);
            overlap |= alpha > 1.001;
            let squared = self.squared[y * self.stride + x / 4][x % 4];
            let distance = squared.sqrt().copysign(alpha - 0.5);
            bitmap.data[y * size.width as usize + x] = (255.0 * (0.75 + distance / RADIUS)).round() as u8;
        });
        if overlap {
            coverage.for_each_pixel(|i, alpha| bitmap.data[i] = (alpha * 255.0).round() as u8);
            return crate::text::tiny_sdf::transform_raster_to_sdf(&bitmap, f64::from(RADIUS), 0.25);
        }
        bitmap
    }
}

struct RasterScratch {
    outline: Outline,
    rasterizer: Rasterizer,
    distances: Distances,
}

impl Default for RasterScratch {
    fn default() -> Self {
        RasterScratch {
            outline: Outline::default(),
            rasterizer: Rasterizer::new(0, 0),
            distances: Distances::default(),
        }
    }
}

thread_local! {
    static RASTER_SCRATCH: Cell<RasterScratch> = Cell::new(RasterScratch::default());
}

fn flatten(segments: &[Segment], to_bitmap: impl Fn(Point) -> Point, mut line: impl FnMut(Point, Point)) {
    for segment in segments {
        match *segment {
            Segment::Line(a, b) => line(to_bitmap(a), to_bitmap(b)),
            Segment::Quad(a, b, c) => draw_quad(&mut line, to_bitmap(a), to_bitmap(b), to_bitmap(c)),
            Segment::Cubic(a, b, c, d) => {
                draw_cubic(&mut line, to_bitmap(a), to_bitmap(b), to_bitmap(c), to_bitmap(d), 0);
            }
        }
    }
}

fn draw(face: &Face, glyph: u16, outline: &mut Outline) -> Option<f32> {
    let id = GlyphId::new(u32::from(glyph));
    #[cfg(all(target_vendor = "apple", feature = "system-fonts"))]
    if let Some(outlines) = face.core_text_outlines() {
        if !outlines.draw(glyph, outline) {
            return None;
        }
        // The font's own advance, which shaping uses too, rather than
        // CoreText's, which can differ. An `hvgl` glyph is built of parts,
        // whose contours can overlap.
        return Some(face.scaler()?.linear_glyph_metrics().h_advance(id));
    }
    let scaled = face.scaler()?.outline(id)?;
    let metrics = scaled.draw(DrawMemory::Scratch, outline).ok()?;
    Some(metrics.h_advance.unwrap_or(0.0))
}

pub(super) fn atlas_glyph(
    face: &Face,
    glyph: GlyphID,
    scale: u8,
    palette: crate::text::glyph::PaletteIndices,
) -> Glyph {
    if let Some(color) = crate::text::colr::rasterize_color_glyph(face, glyph, scale, palette) {
        return color;
    }
    if let Some(bitmap) = crate::text::colr::rasterize_bitmap_glyph(face, glyph, scale) {
        return bitmap;
    }
    RASTER_SCRATCH.with(|cell| {
        let mut scratch = cell.take();
        let result = outline_glyph(face, glyph, &mut scratch);
        cell.set(scratch);
        result
    })
}

fn outline_glyph(face: &Face, glyph: GlyphID, scratch: &mut RasterScratch) -> Glyph {
    let border = u32::from(Glyph::BORDER_SIZE);
    let mut fixed_metrics = Glyph { id: glyph, ..Glyph::default() };

    scratch.outline.clear();
    let advance = if let Some(advance) = draw(face, glyph.code, &mut scratch.outline) {
        scratch.outline.close_contour();
        advance.round()
    } else {
        scratch.outline.clear();
        0.0
    };

    let (left, top, width, rows) = scratch.outline.bitmap_box();
    let size = Size::new(width + border * 2, rows + border * 2);
    fixed_metrics.metrics.width = size.width;
    fixed_metrics.metrics.height = size.height;
    fixed_metrics.metrics.left = left as f32;
    fixed_metrics.metrics.top = (top - SDF_FONT_SIZE - border as i32) as f32;
    fixed_metrics.metrics.advance = advance as u32;

    if width == 0 || rows == 0 || scratch.outline.segments.is_empty() {
        return fixed_metrics;
    }
    let texels = |length: u32| (length as f32 * DENSITY).ceil() as u32 + 2 * PAD;
    let size = Size::new(texels(width), texels(rows));
    scratch.rasterizer.reset(size.width as usize, size.height as usize);
    scratch.distances.reset(size);
    let to_bitmap =
        |p: Point| point((p.x - left as f32) * DENSITY + PAD as f32, (top as f32 - p.y) * DENSITY + PAD as f32);
    flatten(&scratch.outline.segments, to_bitmap, |a, b| {
        scratch.rasterizer.draw_line(a, b);
        scratch.distances.add_line(a, b);
    });
    fixed_metrics.metrics.texture_scale = [DENSITY; 2];
    fixed_metrics.metrics.paint = GlyphPaint::OUTLINE;
    fixed_metrics.bitmap = GlyphBitmap::Alpha(scratch.distances.finish(size, &scratch.rasterizer));

    fixed_metrics
}

#[cfg(test)]
mod tests {
    use super::*;

    fn square(x0: f32, y0: f32, x1: f32, y1: f32) -> Vec<Segment> {
        let (a, b, c, d) = (point(x0, y0), point(x0, y1), point(x1, y1), point(x1, y0));
        vec![Segment::Line(a, b), Segment::Line(b, c), Segment::Line(c, d), Segment::Line(d, a)]
    }

    fn field(segments: &[Segment]) -> AlphaImage {
        let mut distances = Distances::default();
        let size = Size::new(48, 48);
        distances.reset(size);
        let mut coverage = Rasterizer::new(48, 48);
        flatten(
            segments,
            |p| p,
            |a, b| {
                coverage.draw_line(a, b);
                distances.add_line(a, b);
            },
        );
        distances.finish(size, &coverage)
    }

    #[test]
    fn distances_follow_the_subpixel_boundary_and_its_corners() {
        let image = field(&square(14.25, 14.5, 32.0, 32.0));
        let sample = |x: usize, y: usize| image.data[48 * y + x];
        let encoded = |d: f32| (255.0 * (0.75 + d / (8.0 * 32.0 / 24.0))).round() as u8;
        assert_eq!(sample(14, 20), encoded(0.25));
        assert_eq!(sample(13, 20), encoded(-0.75));
        assert_eq!(sample(13, 13), encoded(-1.25));
        assert_eq!(sample(20, 14), encoded(0.0));
        assert_eq!(sample(0, 20), 0);
        assert_eq!(sample(20, 20), 255);
    }

    #[test]
    fn filled_contours_have_no_internal_edges() {
        let mut segments = square(8.0, 8.0, 26.0, 40.0);
        segments.extend(square(22.0, 8.0, 40.0, 40.0));
        let image = field(&segments);
        assert!(image.data[24 * 48 + 16..24 * 48 + 32].iter().all(|&d| d == 255));
    }

    #[test]
    fn glyph_dimensions_are_bounded_after_rounding_outwards() {
        let bounds = |x, y| Outline { bounds: Some([-0.5, -0.5, x, y]), ..Outline::default() }.bitmap_box();
        assert_eq!(bounds(254.0, 254.0), (-1, 254, 255, 255));
        assert_eq!(bounds(254.5, 10.0), (0, 0, 0, 0));
        assert_eq!(bounds(10.0, 254.5), (0, 0, 0, 0));
        assert_eq!(bounds(32000.0, 32000.0), (0, 0, 0, 0));
    }
}
