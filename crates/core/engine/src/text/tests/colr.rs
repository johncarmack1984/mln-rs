// The synthetic fonts use rectangles at 1000 units per em. Each bitmap
// font maps E to one or more embedded images with no outline.

use std::num::NonZeroU16;

use mln_style::size::Size;
use rstest::rstest;

use crate::text::Shaper;
use crate::text::face::Face;
use crate::text::font_face_engine::FontFaceShaper;
use crate::text::glyph::{FontPalette, Glyph, GlyphFont};

fn shaper(font: &[u8]) -> Shaper {
    Shaper::new(GlyphFont::face(NonZeroU16::MIN), font.to_vec())
}

#[test]
fn a_cycle_in_the_paint_graph_falls_back_to_the_outline() {
    // X references itself through PaintColrGlyph.
    let font = shaper(include_bytes!("../../../tests/fixtures/colr-cycle.ttf"));
    let glyph = font.atlas_glyph(font.glyph_of('X').unwrap(), crate::text::glyph::DEFAULT_COLOR_SCALE);
    assert_eq!(glyph.metrics.paint, crate::text::glyph::GlyphPaint::OUTLINE);
    assert!(glyph.bitmap.as_alpha().unwrap().data.iter().any(|&v| v > 0));
}

#[test]
fn a_mixed_batch_preserves_the_bitmap_format_of_each_glyph() {
    let font = shaper(include_bytes!("../../../tests/fixtures/colr-mvg.ttf"));
    let ids = ['M', 'V'].map(|c| font.glyph_of(c).unwrap());
    let batch = font.rasterize_sdf_batch(&ids);
    assert!(batch[0].bitmap.as_alpha().is_some());
    assert!(batch[1].bitmap.as_color().is_some());
}

#[test]
fn palette_selection_uses_background_flags_and_falls_back_to_the_first_palette() {
    use FontPalette::{Dark, Index, Light};
    let color = |palette| {
        let data = include_bytes!("../../../tests/fixtures/colr-palettes.ttf");
        Face::with_palette(data.to_vec(), 400.0, false, palette, &[]).resolved_palette()[0]
    };
    assert_eq!(color(Index(0)), [255, 0, 0, 255]);
    assert_eq!(color(Dark), [0, 220, 240, 255]);
    assert_eq!(color(Light), [250, 200, 0, 255]);
    assert_eq!(color(Index(2)), color(Light));
    assert_eq!(color(Index(3)), color(Index(0)));
}

#[test]
fn a_composite_applies_its_outer_clip_once() {
    // K clips two paints at 510 units. The edge covers 0.48 of pixel 24,
    // so its alpha is about 122. Applying the clip twice would give 59.
    let font = shaper(include_bytes!("../../../tests/fixtures/colr-clip.ttf"));
    let glyph = font.atlas_glyph(font.glyph_of('K').unwrap(), 2);
    let image = glyph.bitmap.as_color().unwrap();
    let alpha = image.data[(24 * image.size.width as usize + 24) * 4 + 3];
    assert!((110..=140).contains(&alpha));
}

#[test]
fn rounding_the_two_parts_of_a_gradient_preserves_total_opacity() {
    // B fades from foreground to blue over 875 units. At 24 px per em the
    // middle sample splits exactly in half before rounding to bytes.
    let font = shaper(include_bytes!("../../../tests/fixtures/colr-weights.ttf"));
    let id = font.glyph_of('B').unwrap();
    for scale in [1, 2] {
        let glyph = font.atlas_glyph(id, scale);
        let image = glyph.bitmap.as_color().unwrap();
        let pixels = image.data.as_chunks::<4>().0;
        let width = image.size.width as usize;
        let row = |y: usize| &pixels[y * width..(y + 1) * width];
        let center = 12 * usize::from(scale);
        let fixed = row(center);
        // Two padding rows separate the fixed image and the foreground mask.
        let foreground = row(center + 2 * center + 2);
        if scale == 1 {
            assert_eq!((fixed[10][3], foreground[10][3]), (127, 128));
        }
        for (&[r, g, b, a], mask) in fixed.iter().zip(foreground) {
            assert_eq!([r, g, b], [0, 0, a]);
            assert_eq!(a, 255 - mask[3]);
        }
    }
}

#[test]
fn raster_scale_changes_resolution_and_preserves_layout_size() {
    let font = shaper(include_bytes!("../../../tests/fixtures/colr-scale.ttf"));
    let square = font.glyph_of('S').unwrap();
    for scale in [1, 2, 4, 8] {
        let glyph = font.atlas_glyph(square, scale);
        let side = 24 * u32::from(scale);
        assert_eq!(glyph.bitmap.size(), Size::new(side, side));
        assert_eq!(glyph.metrics.texture_scale, [f32::from(scale); 2]);
        assert_eq!((glyph.metrics.width, glyph.metrics.height), (24, 24));
    }
    // W is four em wide and would require a 768 px bitmap at 8x.
    let wide = font.atlas_glyph(font.glyph_of('W').unwrap(), 8);
    assert!((500..=Glyph::MAX_COLOR_DIMENSION).contains(&wide.bitmap.size().width));
    assert_eq!(wide.metrics.texture_scale[0], wide.metrics.texture_scale[1]);
    assert_eq!(wide.metrics.width, 96);
}

#[rstest]
#[case::closest_sbix(include_bytes!("../../../tests/fixtures/sbix.ttf"), 2, [48, 48], [220, 40, 40, 255])]
#[case::large_sbix(include_bytes!("../../../tests/fixtures/sbix-large.ttf"), 1, [24, 24], [40, 220, 40, 255])]
#[case::anisotropic_cbdt(include_bytes!("../../../tests/fixtures/cbdt.ttf"), 1, [48, 24], [30, 120, 240, 255])]
#[case::large_cbdt(include_bytes!("../../../tests/fixtures/cbdt-large.ttf"), 1, [24, 24], [30, 120, 240, 255])]
#[case::skip_grayscale_cbdt(include_bytes!("../../../tests/fixtures/cbdt-mixed.ttf"), 1, [48, 48], [10, 220, 90, 255])]
fn embedded_images_keep_their_logical_size(
    #[case] data: &[u8],
    #[case] scale: u8,
    #[case] pixels: [u32; 2],
    #[case] color: [u8; 4],
) {
    let font = shaper(data);
    let id = font.glyph_of('E').unwrap();
    assert!(font.is_color_glyph(id));
    let glyph = font.atlas_glyph(id, scale);
    let image = glyph.bitmap.as_color().unwrap();
    assert_eq!(image.size, Size::new(pixels[0], pixels[1]));
    assert_eq!(&image.data[..4], color);
    assert_eq!(glyph.metrics.texture_scale, pixels.map(|v| v as f32 / 24.0));
    assert_eq!((glyph.metrics.width, glyph.metrics.height), (24, 24));
}
