// Text in a language whose letters a font draws in forms of its own. The
// fixture is Noto Sans, whose `locl` feature draws Serbian Cyrillic's "б",
// subset to "б" by fontTools (`fonttools subset NotoSans-Regular.ttf
// --text=б --layout-features='*' --name-IDs='*'`), which keeps the glyph
// that feature substitutes.

use std::num::NonZeroU16;

use crate::text::glyph::GlyphFont;
use crate::text::{ShapeDirection, ShapedText, Shaper};

const SERBIAN_FORMS: &[u8] = include_bytes!("../../../tests/fixtures/serbian-forms.ttf");

#[test]
fn text_takes_the_forms_the_font_draws_for_its_language() {
    let shaper = Shaper::new(GlyphFont::face(NonZeroU16::MIN), SERBIAN_FORMS.to_vec());
    let default = shaper.glyph_of('б').expect("the fixture maps it");
    let cases = [
        (None, true),
        // A language whose forms are the font's defaults.
        (Some("ru"), true),
        (Some("sr"), false),
        (Some("sr-Cyrl-RS"), false),
        // Not a language the font knows.
        (Some("not a tag"), true),
    ];
    for (language, is_default) in cases {
        let mut shaped = ShapedText::default();
        shaper.shape(&['б'], ShapeDirection::LeftToRight, language, &mut shaped);
        assert_eq!(shaped.glyphs.len(), 1, "{language:?}");
        assert_eq!(shaped.glyphs[0].id == default, is_default, "{language:?}");
    }
}
