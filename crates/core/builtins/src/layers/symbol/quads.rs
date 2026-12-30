use glam::Vec2;
use mln_engine::text::PositionedIcon;
use mln_engine::text::atlas::{ImagePosition, ImagePositions, RectU16};
use mln_engine::text::constants::ONE_EM;
use mln_engine::text::glyph::{GlyphPaint, PositionedContent, Shaping};
use mln_style::image::ImageStretch;
use mln_style::math::deg2radf;
use mln_style::types::{SymbolPlacementType, TextRotationAlignmentType};

/// How a quad samples its atlas. Inline fields use the icon atlas but
/// follow the text's fill, halo and scale.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum QuadPaint {
    Icon,
    Glyph(GlyphPaint),
    InlineSdf { scale: f32 },
}

/// A glyph's or an icon's quad, relative to its symbol's anchor.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct SymbolQuad {
    pub(crate) tl: Vec2,
    pub(crate) tr: Vec2,
    pub(crate) bl: Vec2,
    pub(crate) br: Vec2,
    /// The quad's image in the atlas.
    pub(crate) tex: RectU16,
    /// The offsets, in pixels, of a stretched icon's corners that the
    /// shader doesn't scale with its size: its fixed parts at the icon size
    /// it was laid out at.
    pub(crate) pixel_offset_tl: Vec2,
    pub(crate) pixel_offset_br: Vec2,
    /// The glyph's offset along a line it follows.
    pub(crate) glyph_offset: Vec2,
    /// The glyph's ungrouped along-line center offset. Matches
    /// `glyph_offset.x` except for grouped line glyphs, where `glyph_offset.x`
    /// is the shared group center.
    pub(crate) glyph_center_x: f32,
    pub(crate) paint: QuadPaint,
    pub(crate) section_index: usize,
    /// The smallest scale of a stretched icon, where its fixed parts fill it.
    pub(crate) min_font_scale: Vec2,
}

pub(crate) type SymbolQuads = Vec<SymbolQuad>;

/// The border around an image in the atlas: its padding.
const BORDER: u16 = ImagePosition::PADDING;

/// The buffer around a glyph in its rect that its metrics don't include: the
/// glyph SDF's border of 3 and the atlas padding of 1.
const GLYPH_RECT_BUFFER: f32 = 4.0;

/// The total length of `stretches` within `min..max`.
fn stretch_within(stretches: &[ImageStretch], min: f32, max: f32) -> f32 {
    stretches.iter().map(|&(start, end)| end.clamp(min, max) - start.clamp(min, max)).sum()
}

/// A position along one axis of an icon's image: `stretch` pixels of its
/// stretchable parts and `fixed` pixels of the rest.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Cut {
    fixed: f32,
    stretch: f32,
}

impl Cut {
    /// The position in the image, in pixels.
    fn texel(self) -> f32 {
        self.stretch + self.fixed
    }
}

/// How one axis of an icon's image maps to its quad: the stretchable parts
/// stretch with the icon's size, the rest keeps its size in pixels.
struct StretchAxis<'a> {
    stretches: &'a [ImageStretch],
    /// The image's stretchable and fixed pixels.
    stretch_size: f32,
    fixed_size: f32,
    /// The stretchable and fixed pixels before the icon's content, and
    /// within it. Without content, the content is the whole image.
    stretch_offset: f32,
    stretch_content: f32,
    fixed_offset: f32,
    fixed_content: f32,
    /// Where the icon starts on this axis, and its size, in ems.
    icon_start: f32,
    icon_size: f32,
}

impl<'a> StretchAxis<'a> {
    fn new(
        stretches: &'a [ImageStretch],
        image_size: f32,
        content: Option<(f32, f32)>,
        icon_start: f32,
        icon_size: f32,
    ) -> Self {
        let stretch_size: f32 = stretches.iter().map(|&(start, end)| end - start).sum();
        let fixed_size = image_size - stretch_size;
        let (stretch_offset, stretch_content, fixed_offset, fixed_content) = match content {
            None => (0.0, stretch_size, 0.0, fixed_size),
            Some((start, end)) => {
                let stretch_offset = stretch_within(stretches, 0.0, start);
                let stretch_content = stretch_within(stretches, start, end);
                (stretch_offset, stretch_content, start - stretch_offset, end - start - stretch_content)
            }
        };
        StretchAxis {
            stretches,
            stretch_size,
            fixed_size,
            stretch_offset,
            stretch_content,
            fixed_offset,
            fixed_content,
            icon_start,
            icon_size,
        }
    }

    /// Where `cut` is in the quad, in ems.
    fn em(&self, cut: Cut) -> f32 {
        self.icon_start + self.icon_size * (cut.stretch - self.stretch_offset) / self.stretch_content
    }

    /// How far `cut` is from where [`em`](Self::em) puts it, in image pixels.
    fn px(&self, cut: Cut) -> f32 {
        cut.fixed - self.fixed_offset - self.fixed_content * cut.stretch / self.stretch_size
    }

    /// The cuts at the image's edges, including its border, and at the
    /// edges of its stretchable parts.
    fn cuts(&self) -> Vec<Cut> {
        let mut cuts = vec![Cut { fixed: -f32::from(BORDER), stretch: 0.0 }];
        let mut stretched = 0.0;
        for &(start, end) in self.stretches {
            cuts.push(Cut { fixed: start - stretched, stretch: stretched });
            cuts.push(Cut { fixed: start - stretched, stretch: stretched + (end - start) });
            stretched += end - start;
        }
        cuts.push(Cut { fixed: self.fixed_size + f32::from(BORDER), stretch: self.stretch_size });
        cuts
    }
}

/// Writes the quads of `shaped_icon`, laid out at `icon_size` and rotated by
/// `icon_rotate` degrees, into `out` (clearing `out` first).
pub(crate) fn icon_quads(
    shaped_icon: &PositionedIcon,
    icon_size: f32,
    icon_rotate: f32,
    has_icon_text_fit: bool,
    out: &mut SymbolQuads,
) {
    out.clear();
    let image = &shaped_icon.image;
    // Image pixels to the pixels that the shader doesn't scale.
    let fixed_scale = icon_size / image.pixel_ratio;
    let image_width = f32::from(image.padded_rect.w - 2 * BORDER);
    let image_height = f32::from(image.padded_rect.h - 2 * BORDER);
    let full_x = [(0.0, image_width)];
    let full_y = [(0.0, image_height)];
    // An icon that isn't fitted to text stretches as a whole.
    let stretch_x = if has_icon_text_fit && !image.stretch_x.is_empty() { &image.stretch_x[..] } else { &full_x[..] };
    let stretch_y = if has_icon_text_fit && !image.stretch_y.is_empty() { &image.stretch_y[..] } else { &full_y[..] };

    let content = image.content.filter(|_| has_icon_text_fit);
    let bounds = if has_icon_text_fit { shaped_icon.text_fit_bounds() } else { shaped_icon.bounds };

    let x = StretchAxis::new(stretch_x, image_width, content.map(|c| (c.left, c.right)), bounds.left, bounds.width());
    let y = StretchAxis::new(stretch_y, image_height, content.map(|c| (c.top, c.bottom)), bounds.top, bounds.height());

    let rotation = (icon_rotate != 0.0).then(|| Vec2::from_angle(deg2radf(icon_rotate)));
    let rotate = |p: Vec2| rotation.map_or(p, |rotation| rotation.rotate(p));
    let min_font_scale =
        Vec2::new(x.fixed_content, y.fixed_content) * fixed_scale / Vec2::new(x.icon_size, y.icon_size);
    let image_origin = Vec2::new(f32::from(image.padded_rect.x + BORDER), f32::from(image.padded_rect.y + BORDER));

    let quad = |left: Cut, top: Cut, right: Cut, bottom: Cut| {
        let (x1, y1) = (left.texel(), top.texel());
        let (x2, y2) = (right.texel(), bottom.texel());
        SymbolQuad {
            tl: rotate(Vec2::new(x.em(left), y.em(top))),
            tr: rotate(Vec2::new(x.em(right), y.em(top))),
            bl: rotate(Vec2::new(x.em(left), y.em(bottom))),
            br: rotate(Vec2::new(x.em(right), y.em(bottom))),
            tex: RectU16 {
                x: (image_origin.x + x1) as u16,
                y: (image_origin.y + y1) as u16,
                w: (x2 - x1) as u16,
                h: (y2 - y1) as u16,
            },
            pixel_offset_tl: Vec2::new(x.px(left), y.px(top)) * fixed_scale,
            pixel_offset_br: Vec2::new(x.px(right), y.px(bottom)) * fixed_scale,
            glyph_offset: Vec2::ZERO,
            glyph_center_x: 0.0,
            paint: QuadPaint::Icon,
            section_index: 0,
            min_font_scale,
        }
    };

    if !has_icon_text_fit || (image.stretch_x.is_empty() && image.stretch_y.is_empty()) {
        // The whole image, and the border around it.
        let start = Cut { fixed: 0.0, stretch: -1.0 };
        out.push(quad(
            start,
            start,
            Cut { fixed: 0.0, stretch: image_width + 1.0 },
            Cut { fixed: 0.0, stretch: image_height + 1.0 },
        ));
    } else {
        let (x_cuts, y_cuts) = (x.cuts(), y.cuts());
        out.extend(
            x_cuts
                .windows(2)
                .flat_map(|x| y_cuts.windows(2).map(move |y| (x, y)))
                .map(|(x, y)| quad(x[0], y[0], x[1], y[1])),
        );
    }
}

/// Layout parameters shared by [`glyph_quads`] across a feature's text
/// orientations.
#[derive(Clone, Copy)]
pub(crate) struct GlyphQuadLayout {
    pub(crate) offset: [f32; 2],
    pub(crate) rotate: f32,
    pub(crate) rotation_alignment: TextRotationAlignmentType,
    pub(crate) placement: SymbolPlacementType,
    pub(crate) allow_vertical_placement: bool,
}

/// Writes the quads of the glyphs and images in `shaped_text` into `quads`
/// (clearing `quads` first). A glyph without area has none.
pub(crate) fn glyph_quads(
    shaped_text: &Shaping,
    layout: &GlyphQuadLayout,
    icons: &ImagePositions,
    quads: &mut SymbolQuads,
) {
    quads.clear();
    let text_rotation = (layout.rotate != 0.0).then(|| Vec2::from_angle(deg2radf(layout.rotate)));
    let along_line = layout.rotation_alignment != TextRotationAlignmentType::Viewport
        && layout.placement != SymbolPlacementType::Point;

    quads.reserve(shaped_text.glyphs.len());

    for line in &shaped_text.lines {
        for group_glyphs in shaped_text.line_glyphs(line).chunk_by(|a, b| a.group == b.group) {
            // Compute the shared along-line anchor center for multi-glyph
            // placement groups (combining marks with their base, cursive
            // Arabic runs) so every glyph in the group shares one curve
            // position and rotation angle.
            let group_center_x = if along_line && group_glyphs.len() > 1 {
                let mut min_x = f32::INFINITY;
                let mut max_x = f32::NEG_INFINITY;
                for g in group_glyphs {
                    if g.metrics.advance > 0 {
                        min_x = min_x.min(g.x);
                        max_x = max_x.max(g.x + g.metrics.advance as f32 * g.scale);
                    }
                }
                if min_x <= max_x {
                    Some(f32::midpoint(min_x, max_x))
                } else {
                    let first = &group_glyphs[0];
                    Some(first.x + first.metrics.advance as f32 * first.scale / 2.0)
                }
            } else {
                None
            };

            for glyph in group_glyphs {
                let mut rect = glyph.rect;
                if glyph.metrics.paint.planes() > 2 {
                    rect.h /= glyph.metrics.paint.plane_count();
                }
                if rect.w == 0 || rect.h == 0 {
                    continue;
                }

                let [scale_x, scale_y] = glyph.metrics.texture_scale;
                let mut paint = QuadPaint::Glyph(glyph.metrics.paint);
                let (rect_buffer, pixel_ratio, image_width) = match &glyph.content {
                    PositionedContent::Image(image_id) => {
                        let Some(image) = icons.get(image_id.as_ref()) else {
                            continue;
                        };
                        let buf = f32::from(ImagePosition::PADDING) / image.pixel_ratio;
                        if image.sdf {
                            paint = QuadPaint::InlineSdf { scale: glyph.scale };
                        }
                        ([buf, buf], image.pixel_ratio, Some(image.display_size()[0] as u32))
                    }
                    PositionedContent::Glyph(_) if glyph.metrics.paint.is_color() => {
                        let padding = f32::from(ImagePosition::PADDING);
                        ([padding / scale_x, padding / scale_y], 1.0, None)
                    }
                    PositionedContent::Glyph(_) if glyph.metrics.paint == GlyphPaint::OUTLINE => ([6.0; 2], 1.0, None),
                    PositionedContent::Glyph(_) => ([GLYPH_RECT_BUFFER; 2], 1.0, None),
                };

                let rotate_vertical_glyph = (along_line || layout.allow_vertical_placement) && glyph.vertical;
                let half_advance = glyph.metrics.advance as f32 * glyph.scale / 2.0;

                // Align images and scaled glyphs in the middle of a vertical line.
                let line_offset = if layout.allow_vertical_placement && shaped_text.verticalizable {
                    line.line_offset / 2.0
                        + match image_width {
                            Some(width) => (ONE_EM - width as f32 * glyph.scale) / 2.0,
                            None => (1.0 - glyph.scale) * ONE_EM,
                        }
                } else {
                    0.0
                };

                let pivot_x = if along_line && !rotate_vertical_glyph {
                    group_center_x.unwrap_or(glyph.x + half_advance)
                } else {
                    glyph.x + half_advance
                };
                let glyph_offset = if along_line { Vec2::new(pivot_x, glyph.y) } else { Vec2::ZERO };
                let glyph_center_x =
                    if along_line && !rotate_vertical_glyph && group_center_x.is_some() && glyph.metrics.advance > 0 {
                        glyph.x + half_advance
                    } else {
                        glyph_offset.x
                    };

                let label_offset = if along_line {
                    Vec2::ZERO
                } else {
                    Vec2::new(glyph.x + half_advance + layout.offset[0], glyph.y + layout.offset[1] - line_offset)
                };
                // A vertical glyph is rotated first and moved to its offset after.
                let (built_in_offset, verticalized_label_offset) =
                    if rotate_vertical_glyph { (Vec2::ZERO, label_offset) } else { (label_offset, Vec2::ZERO) };

                // The rect buffer is in 1x logical units; only rect.w/h carry the
                // per-axis texture scale. Fractional left/top metrics keep scaled
                // glyphs centered.
                let local_x = if along_line && !rotate_vertical_glyph { glyph.x - pivot_x } else { -half_advance };
                let x1 = (glyph.metrics.left - rect_buffer[0]) * glyph.scale + local_x + built_in_offset.x;
                let y1 = (-glyph.metrics.top - rect_buffer[1]) * glyph.scale + built_in_offset.y;
                let x2 = x1 + f32::from(rect.w) / scale_x * glyph.scale / pixel_ratio;
                let y2 = y1 + f32::from(rect.h) / scale_y * glyph.scale / pixel_ratio;
                let mut corners = [Vec2::new(x1, y1), Vec2::new(x2, y1), Vec2::new(x1, y2), Vec2::new(x2, y2)];

                if rotate_vertical_glyph {
                    // Vertical-supporting glyphs are laid out in 24x24 point boxes
                    // (1 square em) In horizontal orientation, the y values for
                    // glyphs are below the midline and we use a y offset of -17 to
                    // pull them up to the middle. By rotating counter-clockwise
                    // around the point at the center of the left edge of a 24x24
                    // layout box centered below the midline, we align the center of
                    // the glyphs with the horizontal midline, so the y offset is no
                    // longer necessary, but we also pull the glyph to the left
                    // along the x axis. The y coordinate includes the baseline's
                    // y offset, which needs to be accounted for when the glyph is
                    // rotated and translated.
                    let center = Vec2::new(-half_advance, half_advance - Shaping::Y_OFFSET);

                    // The x half-width offset correction is the difference
                    // between full-width and half-width advance: 0 for full-width
                    // glyphs, and it pulls up half-width glyphs.
                    let x_half_width_offset_correction = ONE_EM / 2.0 - half_advance;
                    let y_image_offset_correction = if matches!(glyph.content, PositionedContent::Image(_)) {
                        x_half_width_offset_correction
                    } else {
                        0.0
                    };
                    let offset_correction =
                        Vec2::new(5.0 - Shaping::Y_OFFSET - x_half_width_offset_correction, -y_image_offset_correction);

                    corners = corners.map(|p| {
                        // A quarter turn counter-clockwise, with y down.
                        let d = p - center;
                        Vec2::new(d.y, -d.x) + center + offset_correction + verticalized_label_offset
                    });
                }

                if let Some(rotation) = text_rotation {
                    corners = corners.map(|p| rotation.rotate(p));
                }

                let [tl, tr, bl, br] = corners;
                quads.push(SymbolQuad {
                    tl,
                    tr,
                    bl,
                    br,
                    tex: rect,
                    pixel_offset_tl: Vec2::ZERO,
                    pixel_offset_br: Vec2::ZERO,
                    glyph_offset,
                    glyph_center_x,
                    paint,
                    section_index: glyph.section_index,
                    min_font_scale: Vec2::ZERO,
                });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use approx::assert_ulps_eq;
    use mln_engine::text::glyph::{GlyphID, GlyphLayout, PositionedGlyph, PositionedLine};

    use super::*;

    fn quads_for(
        shaped: &Shaping,
        rotation_alignment: TextRotationAlignmentType,
        placement: SymbolPlacementType,
    ) -> SymbolQuads {
        let mut quads = SymbolQuads::new();
        let layout = GlyphQuadLayout {
            offset: [0.0, 0.0],
            rotate: 0.0,
            rotation_alignment,
            placement,
            allow_vertical_placement: false,
        };
        glyph_quads(shaped, &layout, &ImagePositions::default(), &mut quads);
        quads
    }

    /// The glyph `A` at the rectangle `size` × `size` in the atlas.
    fn glyph(size: u16, metrics: GlyphLayout) -> PositionedGlyph {
        let rect = RectU16 { x: 0, y: 0, w: size, h: size };
        PositionedGlyph {
            content: PositionedContent::Glyph(GlyphID::new(u16::from(b'A'))),
            x: 0.0,
            y: 0.0,
            vertical: false,
            scale: 1.0,
            rect,
            metrics,
            section_index: 0,
            group: 0,
        }
    }

    // Atlas padding is not scaled with the texture scale, so a 2x glyph quad
    // is 1 logical pixel smaller than its 1x equivalent. Fractional metrics
    // keep its center aligned with the 1x quad.
    #[test]
    fn a_double_resolution_glyphs_quad_keeps_the_center_of_its_single_resolution_one() {
        let metrics1x =
            GlyphLayout { left: 0.0, top: -8.0, advance: 24, texture_scale: [1.0, 1.0], paint: GlyphPaint::SDF };

        let mut metrics2x = metrics1x;
        metrics2x.left += 0.5;
        metrics2x.top -= 0.5;
        metrics2x.texture_scale = [2.0, 2.0];

        // The glyphs' rectangles in the atlas, their bitmaps padded by a
        // pixel each side: 30 px at 1x, 60 px at 2x.
        let shaped_text1x = Shaping {
            glyphs: vec![glyph(32, metrics1x)],
            lines: smallvec::smallvec![PositionedLine { start: 0, len: 1, line_offset: 0.0 }],
            ..Default::default()
        };

        let shaped_text2x = Shaping {
            glyphs: vec![glyph(62, metrics2x)],
            lines: smallvec::smallvec![PositionedLine { start: 0, len: 1, line_offset: 0.0 }],
            ..Default::default()
        };

        let quads1x = quads_for(&shaped_text1x, TextRotationAlignmentType::Auto, SymbolPlacementType::Point);
        let quads2x = quads_for(&shaped_text2x, TextRotationAlignmentType::Auto, SymbolPlacementType::Point);

        assert_eq!(quads1x.len(), 1);
        assert_eq!(quads2x.len(), 1);

        // The 2x quad is 1 logical pixel smaller, and shifted by 0.5px to keep the
        // same center as the 1x quad.
        assert_ulps_eq!(quads1x[0].tl.x + 0.5, quads2x[0].tl.x);
        assert_ulps_eq!(quads1x[0].tl.y + 0.5, quads2x[0].tl.y);
        assert_ulps_eq!(quads1x[0].br.x - 0.5, quads2x[0].br.x);
        assert_ulps_eq!(quads1x[0].br.y - 0.5, quads2x[0].br.y);

        assert_ulps_eq!(quads1x[0].br.x - quads1x[0].tl.x, 32.0);
        assert_ulps_eq!(quads2x[0].br.x - quads2x[0].tl.x, 31.0);
        assert_ulps_eq!(quads1x[0].br.y - quads1x[0].tl.y, 32.0);
        assert_ulps_eq!(quads2x[0].br.y - quads2x[0].tl.y, 31.0);
    }

    #[test]
    fn an_anisotropic_color_glyph_quad_scales_x_and_y_independently() {
        let metrics =
            GlyphLayout { left: 0.0, top: -8.0, advance: 24, texture_scale: [2.0, 1.0], paint: GlyphPaint::FIXED };
        // 48x24 bitmap + 1px atlas padding on each side -> 50x26 rect.
        let positioned = PositionedGlyph {
            content: PositionedContent::Glyph(GlyphID::new(0x45)),
            x: 0.0,
            y: 0.0,
            vertical: false,
            scale: 1.0,
            rect: RectU16 { x: 0, y: 0, w: 50, h: 26 },
            metrics,
            section_index: 0,
            group: 0,
        };
        let shaped = Shaping {
            glyphs: vec![positioned],
            lines: smallvec::smallvec![PositionedLine { start: 0, len: 1, line_offset: 0.0 }],
            ..Default::default()
        };
        let quads = quads_for(&shaped, TextRotationAlignmentType::Auto, SymbolPlacementType::Point);
        let q = &quads[0];
        assert_ulps_eq!(q.tr.x - q.tl.x, 25.0);
        assert_ulps_eq!(q.bl.y - q.tl.y, 26.0);
    }

    #[test]
    fn grouped_line_quads_share_curve_anchor_but_preserve_ungrouped_centers() {
        let base_metrics =
            GlyphLayout { left: 0.0, top: -8.0, advance: 20, texture_scale: [1.0, 1.0], paint: GlyphPaint::SDF };
        let mark_metrics = GlyphLayout { advance: 0, ..base_metrics };
        let mut first = glyph(24, base_metrics);
        first.x = -30.0;
        let mut mark = glyph(16, mark_metrics);
        mark.x = -25.0;
        let mut second = glyph(24, base_metrics);
        second.x = -10.0;
        let mut third = glyph(24, base_metrics);
        third.x = 10.0;
        // All four glyphs share group 0 spanning [-30, +30] (group center 0.0).
        let shaped = Shaping {
            glyphs: vec![first, mark, second, third],
            lines: smallvec::smallvec![PositionedLine { start: 0, len: 4, line_offset: 0.0 }],
            ..Default::default()
        };
        let quads = quads_for(&shaped, TextRotationAlignmentType::Map, SymbolPlacementType::Line);
        assert_eq!(quads.len(), 4);
        for q in &quads {
            assert_ulps_eq!(q.glyph_offset.x, 0.0);
        }
        assert_ulps_eq!(quads[0].glyph_center_x, -20.0);
        assert_ulps_eq!(quads[1].glyph_center_x, 0.0);
        assert_ulps_eq!(quads[2].glyph_center_x, 0.0);
        assert_ulps_eq!(quads[3].glyph_center_x, 20.0);
    }
}
