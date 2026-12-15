//! The weight the map draws a variable font at.

use skrifa::Font;

/// The weight the map shapes and draws a variable font at: regular, within
/// the range of the font's `wght` axis. Every label that a font draws comes
/// out at this one weight, so a font whose default instance is far from
/// regular (the variable Noto Sans CJK defaults to Thin, 100) still draws as
/// body text. A device font loads at its face's `weight` instead
/// ([`FontFace::device`](crate::text::glyph::FontFace::device)).
pub(crate) const REGULAR_WEIGHT: f32 = 400.0;

/// An inverted weight range is unusable, just like a missing axis.
pub(super) fn within_axis(weight: f32, min: f32, max: f32) -> Option<f32> {
    (min <= max).then(|| weight.clamp(min, max))
}

/// `font` at `weight`, clamped to its `wght` axis: `font` itself when it has
/// no such axis or that is its default.
pub(crate) fn at_weight(font: Font, weight: f32) -> Font {
    let Some(axis) = font.axes().get_by_tag(skrifa::Tag::new(b"wght")) else {
        return font;
    };
    let Some(weight) = within_axis(weight, axis.min_value(), axis.max_value()) else {
        return font;
    };
    if weight == axis.default_value() {
        return font;
    }
    font.instance_builder().variations([(skrifa::Tag::new(b"wght"), weight)]).build()
}

/// `weight` clamped to `font`'s `wght` axis, as `at_weight` draws it, or
/// `None` when it has no such axis.
#[cfg(all(target_vendor = "apple", feature = "system-fonts"))]
pub(crate) fn on_axis(font: &Font, weight: f32) -> Option<f32> {
    let axis = font.axes().get_by_tag(skrifa::Tag::new(b"wght"))?;
    within_axis(weight, axis.min_value(), axis.max_value())
}
