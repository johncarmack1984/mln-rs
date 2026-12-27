// Digits around U+2044 FRACTION SLASH. The fixture is Noto Sans, whose
// `frac`, `numr` and `dnom` features draw fractions, subset to "1", "2" and
// U+2044 by fontTools (`fonttools subset NotoSans-Regular.ttf --text=12⁄
// --layout-features='*' --name-IDs='*'`), which keeps the glyphs those
// features substitute.

use std::num::NonZeroU16;

use crate::text::glyph::GlyphFont;
use crate::text::{ShapeDirection, ShapedText, Shaper};

const FRACTION: &[u8] = include_bytes!("../../../tests/fixtures/fraction.ttf");

#[test]
fn digits_around_a_fraction_slash_shape_as_a_fraction() {
    let shaper = Shaper::new(GlyphFont::face(NonZeroU16::MIN), FRACTION.to_vec());
    let nominal = |c| shaper.glyph_of(c).expect("the fixture maps it");
    let shape = |text: &str| {
        let text: Vec<char> = text.chars().collect();
        let mut shaped = ShapedText::default();
        shaper.shape(&text, ShapeDirection::LeftToRight, None, &mut shaped);
        shaped
    };

    // Without the slash, the digits keep their own glyphs.
    let ids = |shaped: &ShapedText| shaped.glyphs.iter().map(|g| g.id).collect::<Vec<_>>();
    assert_eq!(ids(&shape("12")), [nominal('1'), nominal('2')]);

    // Around it, they take the font's smaller numerator and denominator.
    let fraction = shape("1\u{2044}2");
    let [numerator, _, denominator] = fraction.glyphs[..] else {
        panic!("expected three glyphs, got {:?}", fraction.glyphs);
    };
    assert_ne!(numerator.id, nominal('1'));
    assert_ne!(denominator.id, nominal('2'));
    let digit_advance = shape("1").glyphs[0].adjust.advance;
    assert!(numerator.adjust.advance < digit_advance && denominator.adjust.advance < digit_advance);
}
