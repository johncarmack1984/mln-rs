//! A map's font faces (a style's "font-faces") in the browser: the map's
//! `FontFaceEngine`.
//!
//! Simple left-to-right monochrome font faces load directly via the browser's
//! `FontFace` API and `OffscreenCanvas` ([`crate::web::canvas_shaper`]), without
//! downloading any secondary WebAssembly module. Color fonts, complex scripts,
//! RTL/vertical text, combining marks, explicit OpenType features, and
//! unsupported variation axes lazily load or non-blockingly upgrade to the
//! shaper module (`ffi/web-shaper`) through `mlnWebSetShaperLoader`.

use mln_style::bitmap::{AlphaImage, PremultipliedImage};
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::JsFuture;

use crate::log_target;
use crate::text::font_face_engine::{FontFaceEngine, FontFaceLoadOptions, FontFaceShaper, ShaperCallback};
use crate::text::font_face_wire::{WireGlyph, WireMetrics};
use crate::text::glyph::{FontData, Glyph, GlyphBitmap, GlyphFont, GlyphID, PaletteIndices};
use crate::text::{ShapeDirection, ShapedGlyph, ShapedText, sfnt_probe};
use crate::web::canvas_shaper::{self, CanvasFace};

// A panic in the shaper traps its instance, and the trap is a JavaScript
// exception here. Each call catches it, as an error: thrown through this
// module, it would unwind past the RefCell borrows of the callers.
#[wasm_bindgen]
extern "C" {
    /// The shaper module, initialized.
    type ShaperModule;

    #[wasm_bindgen(method, catch, js_name = openFace)]
    fn open_face(
        this: &ShaperModule,
        font: u16,
        data: &[u8],
        face_index: u32,
        options: &[u8],
    ) -> Result<Option<Face>, JsValue>;

    /// A font file it opened.
    type Face;

    #[wasm_bindgen(method, catch)]
    fn shape(this: &Face, text: &str, direction: u8, language: &str) -> Result<Vec<f32>, JsValue>;

    #[wasm_bindgen(method, catch, js_name = glyphOf)]
    fn glyph_of(this: &Face, c: char) -> Result<Option<u16>, JsValue>;

    #[wasm_bindgen(method, catch, js_name = colorGlyphs)]
    fn color_glyphs(this: &Face, codes: &[u16]) -> Result<Vec<u16>, JsValue>;

    #[wasm_bindgen(method, catch, js_name = isColorGlyph)]
    fn is_color_glyph(this: &Face, code: u16) -> Result<bool, JsValue>;

    #[wasm_bindgen(method, catch, js_name = shapeBatch)]
    fn shape_batch(
        this: &Face,
        texts: &str,
        byte_lengths: &[u32],
        directions: &[u8],
        language: &str,
    ) -> Result<js_sys::Array, JsValue>;

    #[wasm_bindgen(method, catch, js_name = rasterizeSdfBatch)]
    fn rasterize_sdf_batch(this: &Face, codes: &[u16]) -> Result<js_sys::Array, JsValue>;

    #[wasm_bindgen(method, catch, js_name = rasterizeColorBatch)]
    fn rasterize_color_batch(
        this: &Face,
        codes: &[u16],
        scales: &[u8],
        palette: &[u16],
    ) -> Result<js_sys::Array, JsValue>;

    #[wasm_bindgen(method, catch)]
    fn free(this: &Face) -> Result<(), JsValue>;
}

type ModuleReady = Box<dyn FnOnce(Result<(), String>)>;

/// Where the shaper module is in this instance.
enum Module {
    /// Not loaded yet; calling `loader` returns a promise of the module.
    NotLoaded {
        loader: js_sys::Function,
    },
    /// Loading; these waiters wait for it.
    Loading {
        waiting: Vec<ModuleReady>,
    },
    Loaded(ShaperModule),
}

thread_local! {
    #[expect(clippy::disallowed_types, reason = "thread-local !Send wasm shaper module on single-threaded wasm32")]
    static MODULE: std::cell::RefCell<Option<Module>> = const { std::cell::RefCell::new(None) };
}

/// Sets how this instance loads the shaper module: `loader()` returns a
/// promise of the module, initialized. It has no effect once the module is
/// loading or loaded (for an earlier map).
pub fn set_loader(loader: js_sys::Function) {
    MODULE.with(|module| {
        let mut module = module.borrow_mut();
        if matches!(*module, None | Some(Module::NotLoaded { .. })) {
            *module = Some(Module::NotLoaded { loader });
        }
    });
}

/// [`set_loader`], for the JavaScript that hosts the instance.
#[cfg_attr(feature = "web-exports", wasm_bindgen(js_name = mlnWebSetShaperLoader))]
pub fn set_loader_js(loader: js_sys::Function) {
    set_loader(loader);
}

fn message(error: &JsValue) -> String {
    match error.dyn_ref::<js_sys::Error>() {
        Some(error) => String::from(error.message()),
        None => error.as_string().unwrap_or_else(|| format!("{error:?}")),
    }
}

fn ensure_module_ready(ready: ModuleReady) {
    enum Step {
        NoLoader,
        Ready,
        Wait,
        Load(js_sys::Function),
    }
    let step = MODULE.with(|module| {
        let mut module = module.borrow_mut();
        match &*module {
            None => Step::NoLoader,
            Some(Module::Loaded(_)) => Step::Ready,
            Some(Module::Loading { .. }) => Step::Wait,
            Some(Module::NotLoaded { loader }) => {
                let loader = loader.clone();
                *module = Some(Module::Loading { waiting: Vec::new() });
                Step::Load(loader)
            }
        }
    });
    match step {
        Step::NoLoader => {
            return ready(Err("no shaper module loader was set (`mlnWebSetShaperLoader`)".to_owned()));
        }
        Step::Ready => return ready(Ok(())),
        Step::Wait | Step::Load(_) => MODULE.with(|module| {
            if let Some(Module::Loading { waiting }) = &mut *module.borrow_mut() {
                waiting.push(ready);
            }
        }),
    }
    let Step::Load(loader) = step else { return };
    let promise = loader.call0(&JsValue::NULL).and_then(JsCast::dyn_into::<js_sys::Promise>);
    wasm_bindgen_futures::spawn_local(async move {
        let loaded = match promise {
            Ok(promise) => JsFuture::from(promise).await,
            Err(error) => Err(error),
        };
        let (waiting, result) = MODULE.with(|module| {
            let mut module = module.borrow_mut();
            let waiting = match module.take() {
                Some(Module::Loading { waiting }) => waiting,
                _ => Vec::new(),
            };
            match loaded {
                Ok(loaded) => {
                    *module = Some(Module::Loaded(loaded.unchecked_into()));
                    (waiting, Ok(()))
                }
                Err(error) => {
                    // A later attempt tries again.
                    *module = Some(Module::NotLoaded { loader });
                    (waiting, Err(format!("the shaper module failed to load: {}", message(&error))))
                }
            }
        });
        for ready in waiting {
            ready(result.clone());
        }
    });
}

fn open_loaded_face(
    font: GlyphFont,
    data: &FontData,
    options: &FontFaceLoadOptions,
) -> Option<Box<dyn FontFaceShaper>> {
    let options = mln_wire::to_vec(options).ok()?;
    let opened = MODULE.with(|module| match &*module.borrow() {
        Some(Module::Loaded(module)) => module.open_face(font.id(), data.as_bytes(), data.face_index(), &options),
        _ => Err(JsValue::from_str("the shaper module isn't loaded")),
    });
    match opened {
        Ok(face) => face.map(|face| -> Box<dyn FontFaceShaper> { Box::new(ShaperFace { face, font }) }),
        Err(error) => {
            tracing::error!(target: log_target::GLYPH, error = %message(&error), "Opening a font face failed");
            None
        }
    }
}

fn open_in_shaper_module(font: GlyphFont, data: FontData, options: FontFaceLoadOptions, done: ShaperCallback) {
    ensure_module_ready(Box::new(move |result| {
        let shaper = match result {
            Ok(()) => open_loaded_face(font, &data, &options),
            Err(error) => {
                tracing::error!(target: log_target::GLYPH, error = %error, "Font faces can't be loaded");
                None
            }
        };
        done(shaper);
    }));
}

/// Upgrades a browser `CanvasFace` to the full HarfRust `mln_web_shaper`
/// module, lazily loading it if needed.
pub(super) fn upgrade_to_shaper_module(
    font: GlyphFont,
    data: FontData,
    options: FontFaceLoadOptions,
    done: ShaperCallback,
) {
    open_in_shaper_module(font, data, options, done);
}

/// The browser `FontFaceEngine`: routes simple monochrome faces through
/// [`CanvasFace`] and falls back to the lazy `mln_web_shaper` module for
/// everything else. Its state is the instance's (`MODULE`): an instance has one
/// thread.
pub struct ShaperModuleEngine;

impl FontFaceEngine for ShaperModuleEngine {
    fn supports_async_load(&self) -> bool {
        true
    }

    fn load_async(&self, font: GlyphFont, data: FontData, options: FontFaceLoadOptions, done: ShaperCallback) {
        let tables = (data.face_index() == 0 && canvas_shaper::supports_options(&options))
            .then(|| sfnt_probe::inspect_font_tables(data.as_bytes(), 0))
            .flatten()
            .filter(|tables| !tables.has_color);
        if let Some(tables) = tables {
            wasm_bindgen_futures::spawn_local(async move {
                if let Some(face) =
                    CanvasFace::open(font, data.clone(), options.clone(), tables.has_gsub, tables.has_fvar).await
                {
                    done(Some(Box::new(face)));
                    return;
                }
                open_in_shaper_module(font, data, options, done);
            });
        } else {
            open_in_shaper_module(font, data, options, done);
        }
    }
}

/// A font file open in the shaper module.
struct ShaperFace {
    face: Face,
    font: GlyphFont,
}

impl FontFaceShaper for ShaperFace {
    fn shape(&self, text: &[char], direction: ShapeDirection, language: Option<&str>, shaped: &mut ShapedText) {
        match self.face.shape(&text.iter().collect::<String>(), direction.code(), language.unwrap_or_default()) {
            Ok(glyphs) => {
                for &record in WireGlyph::records(&glyphs) {
                    let glyph = WireGlyph::decode(record);
                    shaped.glyphs.push(ShapedGlyph {
                        id: GlyphID::with_type(glyph.code, self.font),
                        cluster: glyph.cluster,
                        flags: glyph.flags,
                        adjust: glyph.adjust,
                    });
                }
            }
            Err(error) => {
                tracing::error!(target: log_target::GLYPH, error = %message(&error), "Shaping with a font face failed");
            }
        }
    }

    fn glyph_of(&self, c: char) -> Option<GlyphID> {
        match self.face.glyph_of(c) {
            Ok(code) => Some(GlyphID::with_type(code?, self.font)),
            Err(error) => {
                tracing::error!(target: log_target::GLYPH, error = %message(&error), "Finding a font face's glyph failed");
                None
            }
        }
    }

    fn is_color_glyph(&self, glyph: GlyphID) -> bool {
        match self.face.is_color_glyph(glyph.code) {
            Ok(is_color) => is_color,
            Err(error) => {
                tracing::error!(target: log_target::GLYPH, error = %message(&error), "Querying color glyph info failed");
                false
            }
        }
    }

    fn color_glyphs(&self, ids: &[GlyphID]) -> Vec<GlyphID> {
        let codes: Vec<_> = ids.iter().map(|id| id.code).collect();
        match self.face.color_glyphs(&codes) {
            Ok(colors) => colors.into_iter().map(|code| GlyphID::with_type(code, self.font)).collect(),
            Err(error) => {
                tracing::error!(target: log_target::GLYPH, error = %message(&error), "Querying color glyphs failed");
                Vec::new()
            }
        }
    }

    fn shape_batch(&self, runs: &[(&[char], ShapeDirection)], language: Option<&str>) -> Vec<ShapedText> {
        if runs.is_empty() {
            return Vec::new();
        }
        let mut texts = String::new();
        let mut byte_lengths = Vec::with_capacity(runs.len());
        let mut directions = Vec::with_capacity(runs.len());
        for &(text, direction) in runs {
            let start = texts.len();
            texts.extend(text.iter().copied());
            byte_lengths.push((texts.len() - start) as u32);
            directions.push(direction.code());
        }
        let parts = match self.face.shape_batch(&texts, &byte_lengths, &directions, language.unwrap_or_default()) {
            Ok(parts) => parts,
            Err(error) => {
                tracing::error!(target: log_target::GLYPH, error = %message(&error), "Batch shaping with a font face failed");
                return vec![ShapedText::default(); runs.len()];
            }
        };
        let counts = parts.get(0).unchecked_into::<js_sys::Uint32Array>().to_vec();
        let glyphs = parts.get(1).unchecked_into::<js_sys::Float32Array>().to_vec();
        let records = WireGlyph::records(&glyphs);
        let mut offset = 0usize;
        let mut out = Vec::with_capacity(runs.len());
        for count in counts {
            let count = count as usize;
            let mut shaped = ShapedText::default();
            if let Some(slice) = records.get(offset..offset.saturating_add(count)) {
                shaped.glyphs.reserve(count);
                for &record in slice {
                    let glyph = WireGlyph::decode(record);
                    shaped.glyphs.push(ShapedGlyph {
                        id: GlyphID::with_type(glyph.code, self.font),
                        cluster: glyph.cluster,
                        flags: glyph.flags,
                        adjust: glyph.adjust,
                    });
                }
            }
            offset = offset.saturating_add(count);
            out.push(shaped);
        }
        out.resize_with(runs.len(), ShapedText::default);
        out
    }

    fn rasterize_sdf_batch(&self, glyphs: &[GlyphID]) -> Vec<Glyph> {
        if glyphs.is_empty() {
            return Vec::new();
        }
        let codes: Vec<u16> = glyphs.iter().map(|g| g.code).collect();
        decode_batch(glyphs.iter().copied(), self.face.rasterize_sdf_batch(&codes))
    }

    fn rasterize_color_batch(&self, requests: &[(GlyphID, u8)]) -> Vec<Glyph> {
        let requests: Vec<_> = requests.iter().map(|&(id, scale)| (id, scale, PaletteIndices::default())).collect();
        self.rasterize_palette_batch(&requests)
    }

    fn rasterize_palette_batch(&self, requests: &[(GlyphID, u8, PaletteIndices)]) -> Vec<Glyph> {
        if requests.is_empty() {
            return Vec::new();
        }
        let codes: Vec<u16> = requests.iter().map(|(g, ..)| g.code).collect();
        let scales: Vec<u8> = requests.iter().map(|&(_, scale, _)| scale).collect();
        let palettes: Vec<u16> = if requests.iter().all(|r| r.2 == PaletteIndices::default()) {
            Vec::new()
        } else {
            requests.iter().flat_map(|&(_, _, indices)| indices.0).collect()
        };
        decode_batch(requests.iter().map(|&(id, ..)| id), self.face.rasterize_color_batch(&codes, &scales, &palettes))
    }
}

fn decode_batch(ids: impl ExactSizeIterator<Item = GlyphID>, parts: Result<js_sys::Array, JsValue>) -> Vec<Glyph> {
    let parts = match parts {
        Ok(parts) => parts,
        Err(error) => {
            tracing::error!(target: log_target::GLYPH, error = %message(&error), "Batch rasterizing font face glyphs failed");
            return ids.map(|id| Glyph { id, ..Glyph::default() }).collect();
        }
    };
    let metrics = parts.get(0).unchecked_into::<js_sys::Float64Array>().to_vec();
    let bitmaps = parts.get(1).unchecked_into::<js_sys::Uint8Array>().to_vec();
    let mut bitmap_offset = 0usize;
    let mut out = Vec::with_capacity(ids.len());
    for (glyph_id, &record) in ids.zip(WireMetrics::records(&metrics)) {
        let WireMetrics { metrics, bitmap: size } = WireMetrics::decode(record);
        let channels = if metrics.paint.is_color() { 4usize } else { 1usize };
        let byte_len = (size.width as usize).saturating_mul(size.height as usize).saturating_mul(channels);
        let bitmap_end = bitmap_offset.saturating_add(byte_len);
        let bitmap = match bitmaps.get(bitmap_offset..bitmap_end) {
            Some(slice) if metrics.paint.is_color() => {
                GlyphBitmap::Color(PremultipliedImage::from_vec(size, slice.to_vec()))
            }
            Some(slice) => GlyphBitmap::Alpha(AlphaImage::from_vec(size, slice.to_vec())),
            None => GlyphBitmap::default(),
        };
        bitmap_offset = bitmap_end;
        out.push(Glyph { id: glyph_id, bitmap, metrics });
    }
    out
}

impl Drop for ShaperFace {
    fn drop(&mut self) {
        let _ = self.face.free();
    }
}
