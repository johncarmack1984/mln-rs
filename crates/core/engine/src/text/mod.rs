//! Text shaping and glyphs.
//!
//! HarfRust shapes font faces at 24 px/em. The atlas stores monochrome
//! outlines as 32 px/em distance fields and color glyphs as bitmaps at
//! the requested scale. Arabic text drawn with glyph PBFs takes
//! presentation forms (`arabic.rs`).
//!
//! Glyph requests (`glyph_store`), the font-face engine
//! ([`font_face_engine`]) and the device's fonts ([`system_fonts`], with the
//! `system-fonts` feature) are the engine's own.

mod arabic;
#[rustfmt::skip]
mod arabic_tables;
pub mod atlas;
mod bidi;
#[rustfmt::skip]
mod bidi_mirroring;
#[cfg(target_family = "wasm")]
pub mod browser_glyph_rasterizer;
#[cfg(feature = "font-face-shaper")]
mod colr;
pub mod constants;
#[cfg(feature = "font-face-shaper")]
mod face;
pub mod font_face_engine;
pub mod font_face_wire;
#[cfg(any(feature = "system-fonts", target_family = "wasm"))]
pub(crate) mod font_name;
pub(crate) mod font_stack;
pub mod glyph;
pub(crate) mod glyph_cache;
pub mod glyph_pbf;
pub(crate) mod glyph_store;
mod line_breaks;
pub mod local_fonts;
#[cfg(feature = "font-face-shaper")]
mod rasterize;
#[cfg(any(target_family = "wasm", test))]
pub(crate) mod sfnt_probe;
mod shaper;
pub mod shaping;
#[cfg(test)]
mod shaping_test;
#[cfg(feature = "system-fonts")]
pub mod system_fonts;
pub mod tagged_string;
pub mod tiny_sdf;
#[cfg(any(target_family = "wasm", test))]
pub(crate) mod web_font_utils;
pub(crate) mod weight;
#[cfg(feature = "font-face-shaper")]
mod woff;

pub use arabic::shape_arabic;
pub use bidi::{BiDiRun, starts_right_to_left, visual_runs};
#[cfg(all(feature = "system-fonts", not(target_family = "wasm")))]
pub(crate) use face::FontFile;
pub use glyph::{
    Bounds, Glyph, GlyphBitmap, GlyphFont, GlyphID, GlyphLayout, GlyphMap, GlyphMetrics, GlyphPosition, GlyphPositions,
    GlyphRange, PositionedContent, PositionedGlyph, PositionedLine, ShapeResults, Shaping, TextOrientation,
};
pub use glyph_cache::GlyphCache;
#[cfg(feature = "font-face-shaper")]
pub use shaper::Shaper;
pub use shaper::{GlyphAdjust, GlyphFlags, ShapeDirection, ShapedGlyph, ShapedText};
pub use shaping::{
    PositionedIcon, ShapingOptions, anchor_alignment, anchor_justification, shape_text, shape_text_into,
};
pub use tagged_string::{Section, SectionOptions, TaggedString};

#[cfg(test)]
#[cfg(feature = "font-face-shaper")]
mod tests;
