//! The weight, style and variation coordinates the map draws a variable font at.

#[cfg(feature = "font-face-shaper")]
use skrifa::Font;

/// A coordinate on an OpenType variation axis (`tag`, such as `b"wght"`, and
/// its finite value).
#[cfg(feature = "font-face-shaper")]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Variation {
    pub(crate) tag: [u8; 4],
    value: f32,
}

#[cfg(feature = "font-face-shaper")]
impl Variation {
    /// A variation coordinate on `tag` at `value`, or `None` when `value`
    /// isn't finite.
    #[cfg_attr(
        not(any(target_os = "android", test)),
        expect(dead_code, reason = "only Android supplies variation axes")
    )]
    pub(crate) fn new(tag: [u8; 4], value: f32) -> Option<Self> {
        value.is_finite().then_some(Variation { tag, value })
    }

    pub(crate) fn value(self) -> f32 {
        self.value
    }
}

/// The weight the map shapes and draws a variable font at: regular, within
/// the range of the font's `wght` axis. Every label that a font draws comes
/// out at this one weight, so a font whose default instance is far from
/// regular (the variable Noto Sans CJK defaults to Thin, 100) still draws as
/// body text. A device font loads at its face's `weight` instead
/// ([`FontFace::device`](crate::text::glyph::FontFace::device)).
pub(crate) const REGULAR_WEIGHT: f32 = 400.0;

/// An inverted weight range is unusable, just like a missing axis.
#[cfg(feature = "font-face-shaper")]
pub(super) fn within_axis(weight: f32, min: f32, max: f32) -> Option<f32> {
    (min <= max).then(|| weight.clamp(min, max))
}

/// The OpenType `ital` coordinate for italic text (`1` is fully italic).
#[cfg(feature = "font-face-shaper")]
const ITALIC_VALUE: f32 = 1.0;

/// The OpenType `slnt` coordinate for italic text when a font has no `ital`
/// axis: CSS Fonts 4's default 14° oblique angle, negative because OpenType
/// measures slant counter-clockwise from upright.
#[cfg(feature = "font-face-shaper")]
const SLANT_ANGLE: f32 = -14.0;

/// `font` at `weight`, clamped to its `wght` axis: `font` itself when it has
/// no such axis or that is its default.
#[cfg(feature = "font-face-shaper")]
#[cfg_attr(not(test), expect(dead_code, reason = "tests exercise weight without explicit variations"))]
pub(crate) fn at_weight(font: Font, weight: f32) -> Font {
    with_variations(font, weight, false, &[])
}

/// `font` at `variations`, plus `weight` on its `wght` axis when `variations`
/// doesn't set `wght`, and `ital` (else `slnt`) when `italic` is asked for and
/// `variations` sets neither: `font` itself when every requested axis is
/// missing, inverted, or already at its default.
#[cfg(feature = "font-face-shaper")]
pub(crate) fn with_variations(font: Font, weight: f32, italic: bool, variations: &[Variation]) -> Font {
    let wght = skrifa::Tag::new(b"wght");
    let ital = skrifa::Tag::new(b"ital");
    let slnt = skrifa::Tag::new(b"slnt");
    let mut settings: Vec<(skrifa::Tag, f32, bool)> = Vec::new();
    let axes = font.axes();
    let mut apply = |tag: skrifa::Tag, value: f32| -> bool {
        let Some(axis) = axes.get_by_tag(tag) else {
            return false;
        };
        let Some(clamped) = within_axis(value, axis.min_value(), axis.max_value()) else {
            return false;
        };
        let non_default = clamped != axis.default_value();
        if let Some(existing) = settings.iter_mut().find(|(existing, _, _)| *existing == tag) {
            *existing = (tag, clamped, non_default);
        } else {
            settings.push((tag, clamped, non_default));
        }
        true
    };
    for variation in variations {
        apply(skrifa::Tag::new(&variation.tag), variation.value());
    }
    if !variations.iter().any(|variation| variation.tag == *b"wght") {
        apply(wght, weight);
    }
    if italic
        && !variations.iter().any(|variation| variation.tag == *b"ital" || variation.tag == *b"slnt")
        && !apply(ital, ITALIC_VALUE)
    {
        apply(slnt, SLANT_ANGLE);
    }
    if !settings.iter().any(|&(_, _, non_default)| non_default) {
        return font;
    }
    font.instance_builder().variations(settings.into_iter().map(|(tag, value, _)| (tag, value))).build()
}

/// `weight` clamped to `font`'s `wght` axis, as `at_weight` draws it, or
/// `None` when it has no such axis.
#[cfg(all(target_vendor = "apple", feature = "system-fonts"))]
pub(crate) fn on_axis(font: &Font, weight: f32) -> Option<f32> {
    let axis = font.axes().get_by_tag(skrifa::Tag::new(b"wght"))?;
    within_axis(weight, axis.min_value(), axis.max_value())
}
