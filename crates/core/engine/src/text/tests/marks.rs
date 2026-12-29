// Marks in a font without mark positioning of its own. The fixture is Noto
// Mono, which has no GPOS table, subset to "u", "ü", U+0301 COMBINING ACUTE
// ACCENT and U+0308 COMBINING DIAERESIS by fontTools (`fonttools subset
// NotoMono-Regular.ttf --text=uǘ̈ --layout-features='*'
// --name-IDs='*'`).

use std::num::NonZeroU16;

use crate::text::glyph::{Glyph, GlyphFont};
use crate::text::{ShapeDirection, ShapedText, Shaper};

const UNPOSITIONED_MARKS: &[u8] = include_bytes!("../../../tests/fixtures/unpositioned-marks.ttf");

/// The rows each glyph of `text` inks where the shaper puts it, as
/// `(bottom, top)` in pixels at 24 px, up from a common line.
fn inked_rows(text: &str) -> Vec<(f32, f32)> {
    let shaper = Shaper::new(GlyphFont::face(NonZeroU16::MIN), UNPOSITIONED_MARKS.to_vec());
    let text: Vec<char> = text.chars().collect();
    let mut shaped = ShapedText::default();
    shaper.shape(&text, ShapeDirection::LeftToRight, None, &mut shaped);
    let border = f32::from(Glyph::BORDER_SIZE);
    shaped
        .glyphs
        .iter()
        .map(|glyph| {
            let metrics = shaper.atlas_glyph(glyph.id, crate::text::glyph::DEFAULT_COLOR_SCALE).metrics;
            // The bitmap has a border on each side, and y offsets grow down.
            let top = metrics.top - border - glyph.adjust.y_offset;
            (top - (metrics.height as f32 - 2.0 * border), top)
        })
        .collect()
}

#[test]
fn a_mark_stacks_above_its_base_and_the_marks_before_it() {
    // "u" and U+0308 compose to "ü", which the acute accent goes above.
    let rows = inked_rows("u\u{308}\u{301}");
    let [base, acute] = rows[..] else {
        panic!("expected a base and a mark, got {rows:?}");
    };
    assert!(acute.0 >= base.1, "the acute accent at {acute:?} overlaps \"ü\" at {base:?}");
}
