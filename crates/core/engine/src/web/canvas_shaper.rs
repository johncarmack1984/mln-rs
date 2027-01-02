//! Browser font-face shaper backed by the browser's `FontFace` API,
//! the shared `OffscreenCanvas` 2D context, and `tiny_sdf`.
//!
//! Handles simple left-to-right monochrome `font-faces` (`.woff2`, `.woff`,
//! `.ttf`, `.otf`) without downloading the secondary `mln_web_shaper` Wasm
//! module. Complex scripts, RTL, vertical text, combining marks, OpenType
//! `features`, language-specific `GSUB` forms, and Safari custom variation axes
//! upgrade non-blockingly to `mln_web_shaper` (HarfRust).

use std::cell::Cell;

use js_sys::Reflect;
use mln_style::hash::HashMap;
use wasm_bindgen::prelude::*;
use web_sys::TextMetrics;

use crate::text::browser_glyph_rasterizer::{
    SHARED_CANVAS_HEIGHT, SHARED_CANVAS_WIDTH, SharedCanvas, extract_alpha, with_shared_canvas,
};
use crate::text::constants::ONE_EM;
use crate::text::font_face_engine::{FontFaceLoadOptions, FontFaceShaper, ShaperCallback};
use crate::text::glyph::{FontData, Glyph, GlyphBitmap, GlyphFont, GlyphID, GlyphMetrics, GlyphPaint};
use crate::text::tiny_sdf::to_sdf_with;
use crate::text::web_font_utils::{SENTINEL_ADVANCE_EM, SENTINEL_TTF, run_needs_harfrust};
use crate::text::{GlyphAdjust, GlyphFlags, ShapeDirection, ShapedGlyph, ShapedText};
use crate::web::settle_promise;

// Rasterize at 2x (48 px/em) so TinySDF produces crisp 24 px/em SDFs.
// Match `rasterize.rs`'s `GlyphPaint::OUTLINE` contract: 6 logical units of
// halo margin (`OUTLINE_PAD` texels inside the bitmap + 1 texel atlas border).
const TEXTURE_SCALE: u32 = 2;
const SCALE_F64: f64 = TEXTURE_SCALE as f64;
const FONT_SIZE_PX: f64 = ONE_EM as f64 * SCALE_F64;
const BORDER: u32 = Glyph::BORDER_SIZE as u32;
const OUTLINE_PAD: u32 = (GlyphPaint::OUTLINE_MARGIN as u32) * TEXTURE_SCALE - 1;
const OUTLINE_PAD_F64: f64 = OUTLINE_PAD as f64;

/// Unique CSS family name for the thread's missing-glyph sentinel font.
const SENTINEL_FAMILY: &str = "__mln_missing";
/// Width threshold (px at 48 px/em) identifying the 32-em sentinel glyph
/// (`32 * 48 = 1536 px`).
const SENTINEL_MIN_WIDTH_PX: f64 = SENTINEL_ADVANCE_EM * FONT_SIZE_PX * 0.5;
const MAX_KERNING_ENTRIES: usize = 4096;

#[wasm_bindgen]
extern "C" {
    type FontFace;

    #[wasm_bindgen(constructor, catch)]
    fn new_with_u8_array_and_descriptors(
        family: &str,
        source: &js_sys::Uint8Array,
        descriptors: &JsValue,
    ) -> Result<FontFace, JsValue>;

    #[wasm_bindgen(method)]
    fn load(this: &FontFace) -> js_sys::Promise;

    type FontFaceSet;

    #[wasm_bindgen(method, catch)]
    fn add(this: &FontFaceSet, face: &FontFace) -> Result<JsValue, JsValue>;

    #[wasm_bindgen(method, catch)]
    fn delete(this: &FontFaceSet, face: &FontFace) -> Result<bool, JsValue>;
}

fn font_face_set() -> Option<FontFaceSet> {
    let global = js_sys::global();
    let fonts = Reflect::get(&global, &JsValue::from_str("fonts"))
        .ok()
        .filter(|v| !v.is_undefined() && !v.is_null())
        .or_else(|| {
        let doc =
            Reflect::get(&global, &JsValue::from_str("document")).ok().filter(|v| !v.is_undefined() && !v.is_null())?;
        Reflect::get(&doc, &JsValue::from_str("fonts")).ok().filter(|v| !v.is_undefined() && !v.is_null())
    })?;
    Some(fonts.unchecked_into())
}

/// Whether the browser supports `FontFaceDescriptors.variationSettings`
/// (Chromium 140+, Firefox 62+; false on Safari).
fn browser_supports_variation_settings() -> bool {
    thread_local! {
        static SUPPORTED: Cell<Option<bool>> = const { Cell::new(None) };
    }
    SUPPORTED.with(|cell| {
        if let Some(supported) = cell.get() {
            return supported;
        }
        let supported = Reflect::get(&js_sys::global(), &JsValue::from_str("FontFace"))
            .ok()
            .and_then(|ctor| Reflect::get(&ctor, &JsValue::from_str("prototype")).ok())
            .and_then(|proto| Reflect::has(&proto, &JsValue::from_str("variationSettings")).ok())
            .unwrap_or(false);
        cell.set(Some(supported));
        supported
    })
}

/// Whether `CanvasFace` can faithfully render a font face with `options`.
pub(super) fn supports_options(options: &FontFaceLoadOptions) -> bool {
    options.features.is_empty() && (options.variations.is_empty() || browser_supports_variation_settings())
}

thread_local! {
    static NEXT_FAMILY_ID: Cell<u64> = const { Cell::new(1) };
    #[expect(clippy::disallowed_types, reason = "thread-local !Send sentinel load promise on single-threaded wasm32")]
    static SENTINEL: std::cell::RefCell<Option<js_sys::Promise>> = const { std::cell::RefCell::new(None) };
}

/// Ensures the missing-glyph sentinel font (`__mln_missing`) is registered in
/// `self.fonts` / `document.fonts` once per thread.
fn ensure_sentinel_loaded_promise() -> js_sys::Promise {
    SENTINEL.with(|cell| {
        cell.borrow_mut()
            .get_or_insert_with(|| {
                let Some(fonts) = font_face_set() else {
                    return js_sys::Promise::resolve(&JsValue::FALSE);
                };
                let Ok(face) = FontFace::new_with_u8_array_and_descriptors(
                    SENTINEL_FAMILY,
                    &js_sys::Uint8Array::from(SENTINEL_TTF),
                    &js_sys::Object::new(),
                ) else {
                    return js_sys::Promise::resolve(&JsValue::FALSE);
                };
                let load = face.load();
                let mut resolver = None;
                let done = js_sys::Promise::new(&mut |resolve, _| {
                    resolver = Some(resolve);
                });
                settle_promise(&load, move |outcome| {
                    let ok = outcome.is_ok() && fonts.add(&face).is_ok();
                    if let Some(resolve) = resolver {
                        let _ = resolve.call1(&JsValue::UNDEFINED, &JsValue::from_bool(ok));
                    }
                });
                done
            })
            .clone()
    })
}

fn is_sentinel_metric(measured: &TextMetrics) -> bool {
    measured.width() >= SENTINEL_MIN_WIDTH_PX && measured.actual_bounding_box_right() <= 0.0
}

fn format_variation_settings(variations: &[mln_style::font_face::FontVariation]) -> String {
    variations
        .iter()
        .map(|v| {
            format!(
                "\"{}\" {}",
                std::str::from_utf8(&v.tag).unwrap_or("wght"),
                mln_style::string::to_string_double(f64::from(v.value()))
            )
        })
        .collect::<Vec<_>>()
        .join(", ")
}

struct CanvasFaceState {
    /// Cached glyph ID (`0` = missing, `1..=65535` = local ID) and 24px/em
    /// horizontal advance for each inspected character.
    chars: HashMap<char, (u16, f32)>,
    /// Reverse lookup from 1-based local glyph ID back to its `char`.
    id_to_char: Vec<char>,
    /// Cached pairwise kerning adjustments (24px/em logical units).
    kerning: HashMap<(char, char), f32>,
}

/// A `FontFace`-backed browser shaper for simple LTR monochrome text.
pub(super) struct CanvasFace {
    font: GlyphFont,
    css_font: String,
    face: FontFace,
    has_gsub: bool,
    raw_data: FontData,
    options: FontFaceLoadOptions,
    #[expect(clippy::disallowed_types, reason = "single-threaded !Send wasm face cache")]
    state: std::cell::RefCell<CanvasFaceState>,
}

impl CanvasFace {
    /// Asynchronously registers `data` as a browser `FontFace` and verifies
    /// the sentinel font and shared `OffscreenCanvas` are ready.
    pub(super) fn open_async(
        font: GlyphFont,
        data: FontData,
        options: FontFaceLoadOptions,
        has_gsub: bool,
        has_fvar: bool,
        done: impl FnOnce(Option<Self>) + 'static,
    ) {
        if !supports_options(&options) || data.face_index() != 0 {
            return done(None);
        }
        let Some(fonts) = font_face_set() else {
            return done(None);
        };
        let sentinel = ensure_sentinel_loaded_promise();
        settle_promise(&sentinel, move |loaded| {
            if !loaded.ok().and_then(|v| v.as_bool()).unwrap_or(false) {
                return done(None);
            }
            if with_shared_canvas(|_| ()).is_none() {
                return done(None);
            }

            let family_id = NEXT_FAMILY_ID.with(|cell| {
                let id = cell.get();
                cell.set(id + 1);
                id
            });
            let family = format!("__mln_f{family_id}");
            let style_str = if options.italic { "italic" } else { "normal" };
            let weight_str = options.weight.to_string();

            let descriptors = js_sys::Object::new();
            let desc_weight = if has_fvar { "1 1000" } else { weight_str.as_str() };
            let _ = Reflect::set(&descriptors, &"weight".into(), &JsValue::from_str(desc_weight));
            let _ = Reflect::set(&descriptors, &"style".into(), &JsValue::from_str(style_str));
            if !options.variations.is_empty() {
                let settings = format_variation_settings(&options.variations);
                let _ = Reflect::set(&descriptors, &"variationSettings".into(), &JsValue::from_str(&settings));
            }

            let Ok(face) = FontFace::new_with_u8_array_and_descriptors(
                &family,
                &js_sys::Uint8Array::from(data.as_bytes()),
                &descriptors,
            ) else {
                return done(None);
            };
            let css_font =
                format!("{style_str} {weight_str} {}px '{family}', '{SENTINEL_FAMILY}'", FONT_SIZE_PX as u32);
            let load = face.load();
            settle_promise(&load, move |outcome| {
                if outcome.is_err() || fonts.add(&face).is_err() {
                    return done(None);
                }
                done(Some(CanvasFace {
                    font,
                    css_font,
                    face,
                    has_gsub,
                    raw_data: data,
                    options,
                    #[expect(clippy::disallowed_types, reason = "single-threaded !Send wasm face cache")]
                    state: std::cell::RefCell::new(CanvasFaceState {
                        chars: HashMap::default(),
                        id_to_char: Vec::new(),
                        kerning: HashMap::default(),
                    }),
                }));
            });
        });
    }

    fn prepare_canvas(&self, canvas: &mut SharedCanvas) {
        canvas.set_lang(None);
        canvas.set_font(&self.css_font);
    }

    fn lookup_or_measure(&self, c: char, canvas: &mut SharedCanvas, state: &mut CanvasFaceState) -> (u16, f32) {
        if let Some(&entry) = state.chars.get(&c) {
            return entry;
        }
        self.prepare_canvas(canvas);
        let mut buf = [0u8; 4];
        let entry = match canvas.context.measure_text(c.encode_utf8(&mut buf)) {
            Ok(measured) if !is_sentinel_metric(&measured) => {
                let advance = (measured.width() / SCALE_F64) as f32;
                let id = u16::try_from(state.id_to_char.len() + 1).unwrap_or(0);
                if id != 0 {
                    state.id_to_char.push(c);
                }
                (id, advance)
            }
            _ => (0, 0.0),
        };
        state.chars.insert(c, entry);
        entry
    }

    fn kerning_adjust(
        &self,
        prev: char,
        prev_adv: f32,
        curr: char,
        curr_adv: f32,
        canvas: &mut SharedCanvas,
        state: &mut CanvasFaceState,
    ) -> f32 {
        if let Some(&kern) = state.kerning.get(&(prev, curr)) {
            return kern;
        }
        if state.kerning.len() >= MAX_KERNING_ENTRIES {
            state.kerning.clear();
        }
        self.prepare_canvas(canvas);
        let mut pair = [0u8; 8];
        let n1 = prev.encode_utf8(&mut pair).len();
        let n2 = curr.encode_utf8(&mut pair[n1..]).len();
        let pair_str = std::str::from_utf8(&pair[..n1 + n2]).unwrap_or_default();
        let kern = canvas.context.measure_text(pair_str).ok().map_or(0.0, |m| {
            let diff = (m.width() / SCALE_F64) as f32 - (prev_adv + curr_adv);
            if diff.abs() < 0.05 || diff.abs() > prev_adv.max(1.0) * 0.4 { 0.0 } else { diff }
        });
        state.kerning.insert((prev, curr), kern);
        kern
    }
}

impl Drop for CanvasFace {
    fn drop(&mut self) {
        if let Some(fonts) = font_face_set() {
            let _ = fonts.delete(&self.face);
        }
    }
}

impl FontFaceShaper for CanvasFace {
    fn shape(&self, text: &[char], _direction: ShapeDirection, _language: Option<&str>, shaped: &mut ShapedText) {
        if text.is_empty() {
            return;
        }
        with_shared_canvas(|canvas| {
            let mut state = self.state.borrow_mut();
            shaped.glyphs.reserve(text.len());
            let mut prev: Option<(char, f32, usize)> = None;
            for (idx, &ch) in text.iter().enumerate() {
                let (code, adv) = self.lookup_or_measure(ch, canvas, &mut state);
                if let Some((prev_ch, prev_adv, prev_pos)) = prev
                    && code != 0
                {
                    let kern = self.kerning_adjust(prev_ch, prev_adv, ch, adv, canvas, &mut state);
                    if kern != 0.0 {
                        shaped.glyphs[prev_pos].adjust.advance += kern;
                    }
                }
                let out_pos = shaped.glyphs.len();
                shaped.glyphs.push(ShapedGlyph {
                    id: GlyphID::with_type(code, self.font),
                    cluster: idx.min(usize::from(u16::MAX)) as u16,
                    flags: GlyphFlags::NONE,
                    adjust: GlyphAdjust::new(0.0, 0.0, adv),
                });
                prev = if code != 0 { Some((ch, adv, out_pos)) } else { None };
            }
        });
    }

    fn glyph_of(&self, c: char) -> Option<GlyphID> {
        let code = with_shared_canvas(|canvas| self.lookup_or_measure(c, canvas, &mut self.state.borrow_mut()).0)?;
        (code != 0).then(|| GlyphID::with_type(code, self.font))
    }

    fn rasterize_sdf_batch(&self, glyphs: &[GlyphID]) -> Vec<Glyph> {
        if glyphs.is_empty() {
            return Vec::new();
        }
        let chars: Vec<Option<char>> = {
            let state = self.state.borrow();
            glyphs
                .iter()
                .map(|id| {
                    let idx = id.code.checked_sub(1)?;
                    state.id_to_char.get(idx as usize).copied()
                })
                .collect()
        };
        let mut out: Vec<Glyph> = glyphs.iter().map(|&id| Glyph { id, ..Glyph::default() }).collect();
        with_shared_canvas(|canvas| {
            self.prepare_canvas(canvas);
            rasterize_canvas_batch(canvas, glyphs, &chars, &mut out);
        });
        out
    }

    fn needs_upgrade(&self, text: &[char], direction: ShapeDirection, language: Option<&str>) -> bool {
        run_needs_harfrust(text, direction, language, self.has_gsub)
    }

    fn upgrade_async(&self, done: ShaperCallback) {
        crate::web::shaper::upgrade_to_shaper_module(self.font, self.raw_data.clone(), self.options.clone(), done);
    }
}

struct PlacedDraw {
    out_idx: usize,
    x: u32,
    y: u32,
    tex_w: u32,
    tex_h: u32,
    metrics: GlyphMetrics,
}

fn rasterize_canvas_batch(canvas: &mut SharedCanvas, glyphs: &[GlyphID], chars: &[Option<char>], out: &mut [Glyph]) {
    let mut placed: Vec<PlacedDraw> = Vec::with_capacity(glyphs.len());
    let (mut cur_x, mut cur_y, mut row_h, mut used_w) = (0u32, 0u32, 0u32, 0u32);
    let mut utf8 = [0u8; 4];

    for (out_idx, (&id, &maybe_ch)) in glyphs.iter().zip(chars).enumerate() {
        let Some(ch) = maybe_ch else { continue };
        let text = ch.encode_utf8(&mut utf8);
        let Ok(measured) = canvas.context.measure_text(text) else { continue };

        let left = (-measured.actual_bounding_box_left() / SCALE_F64).floor() as i32;
        let right = (measured.actual_bounding_box_right() / SCALE_F64).ceil() as i32;
        let top = (measured.actual_bounding_box_ascent() / SCALE_F64).ceil() as i32;
        let bottom = (-measured.actual_bounding_box_descent() / SCALE_F64).floor() as i32;
        let width = (right - left).max(0) as u32;
        let rows = (top - bottom).max(0) as u32;
        let metrics = GlyphMetrics {
            width: width + BORDER * 2,
            height: rows + BORDER * 2,
            left: left as f32,
            top: (top - ONE_EM as i32 - BORDER as i32) as f32,
            advance: (measured.width() / SCALE_F64).round().max(0.0) as u32,
            texture_scale: [TEXTURE_SCALE as f32, TEXTURE_SCALE as f32],
            paint: GlyphPaint::OUTLINE,
        };
        let tex_w = width * TEXTURE_SCALE + 2 * OUTLINE_PAD;
        let tex_h = rows * TEXTURE_SCALE + 2 * OUTLINE_PAD;
        if width == 0
            || rows == 0
            || width > Glyph::MAX_DIMENSION
            || rows > Glyph::MAX_DIMENSION
            || tex_w > SHARED_CANVAS_WIDTH
            || tex_h > SHARED_CANVAS_HEIGHT
        {
            out[out_idx] = Glyph { id, metrics, bitmap: GlyphBitmap::default() };
            continue;
        }

        if cur_x + tex_w > SHARED_CANVAS_WIDTH {
            cur_x = 0;
            cur_y += row_h;
            row_h = 0;
        }
        if cur_y + tex_h > SHARED_CANVAS_HEIGHT {
            flush_placed(canvas, &placed, used_w, cur_y + row_h, glyphs, out);
            placed.clear();
            (cur_x, cur_y, row_h, used_w) = (0, 0, 0, 0);
        }
        if placed.is_empty() {
            canvas.context.clear_rect(0.0, 0.0, f64::from(SHARED_CANVAS_WIDTH), f64::from(SHARED_CANVAS_HEIGHT));
        }

        let draw_x = f64::from(cur_x) + OUTLINE_PAD_F64 - f64::from(left) * SCALE_F64;
        let draw_y = f64::from(cur_y) + OUTLINE_PAD_F64 + f64::from(top) * SCALE_F64;
        canvas.context.save();
        canvas.context.begin_path();
        canvas.context.rect(f64::from(cur_x), f64::from(cur_y), f64::from(tex_w), f64::from(tex_h));
        canvas.context.clip();
        let draw_ok = canvas.context.fill_text(text, draw_x, draw_y).is_ok();
        canvas.context.restore();

        if draw_ok {
            placed.push(PlacedDraw { out_idx, x: cur_x, y: cur_y, tex_w, tex_h, metrics });
            cur_x += tex_w;
            used_w = used_w.max(cur_x);
            row_h = row_h.max(tex_h);
        }
    }

    if !placed.is_empty() {
        flush_placed(canvas, &placed, used_w, cur_y + row_h, glyphs, out);
    }
}

fn flush_placed(
    canvas: &mut SharedCanvas,
    placed: &[PlacedDraw],
    read_w: u32,
    read_h: u32,
    glyphs: &[GlyphID],
    out: &mut [Glyph],
) {
    if read_w == 0 || read_h == 0 {
        return;
    }
    let Ok(image_data) = canvas.context.get_image_data(0.0, 0.0, f64::from(read_w), f64::from(read_h)) else {
        return;
    };
    let rgba = image_data.data().0;
    let stride = read_w as usize;
    for item in placed {
        if let Some(alpha) =
            extract_alpha(&rgba, stride, item.x as usize, item.y as usize, item.tex_w as usize, item.tex_h as usize)
        {
            let glyph = Glyph { id: glyphs[item.out_idx], bitmap: GlyphBitmap::Alpha(alpha), metrics: item.metrics };
            out[item.out_idx] = to_sdf_with(glyph, &mut canvas.sdf_scratch);
        }
    }
}
