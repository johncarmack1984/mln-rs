// The store lives on the render thread, owned by the tile store. Tiles
// don't register with it: a tile waiting for glyphs asks it to `resolve`
// them again after it changes (`revision`). A tile laid out without a range
// that failed lays out again once a later request loads it: the store
// reports each such range once (`take_recovered`). Responses arrive in the
// tile store's inbox, from whatever thread answers, and the tile store hands
// them over (`take_response`).
//
// A glyph PBF is parsed on the renderer's thread pool as soon as it arrives,
// so that its bytes don't wait for the next update and its parsing stays off
// the render thread. Its glyphs go through the `GlyphCache` the store is
// given there (thread-safe, so renderers on other threads can share it), and
// each range keeps its glyphs in one shared map. `Entry::local` holds the
// glyphs supplied by local fonts.
//
// A character that glyph PBFs can draw takes its glyph from the first
// source that has it, in the order `pbf_first` gives: the stack's glyph PBF,
// unless the style has no glyph URL; and local glyphs, from the style's
// fallback font faces that cover it, then the face of the device's font
// that `LocalGlyphs`' chooser chose for it, then `LocalGlyphs`' rasterizer
// (the browser's). Local glyphs come first for CJK when
// `LocalGlyphs::ideographs` is set, and otherwise draw what the PBF lacks.
// Either way the glyph keeps its PBF glyph ID, so the layout doesn't change.
// A glyph drawn because a source before it failed stands in until a failed
// range of its stack loads; the next resolve then draws it again.
//
// Font faces: the style's "font-faces" are fetched as font files
// (`Resource::font_face`), or read from the bytes a face holds (an app's
// fallback faces can), and shaped here, on the render thread, with the
// `FontFaceEngine` (font_face_engine.rs): `Shaper` (HarfRust)
// natively, ready at once. An engine that needs time to get ready (the
// browser build loads its shaper as a second wasm module) is asked to as
// soon as the style has font faces; a font file that arrives before it is
// ready waits, parsed in the update after the engine reports back.
//
// The device's fonts: text that they shape (`GlyphFont::SYSTEM`) is
// shaped a piece at a time, each piece the clusters (`clusters`) that one
// face was chosen for, and a local glyph comes from the face chosen for its
// character. The chooser can block on the platform's font matcher and font
// files, so it runs on a serial lane of the pool, never here: a resolve that
// meets a cluster not chosen yet asks about it and waits, as for a glyph
// range, and the answer arrives in the inbox (`take_device_fonts`). A chosen
// face holds its font file, and loads, waits for the engine and shapes as
// the style's faces do.
//
// The store's language (`set_language`) is the default for text shaping
// and local glyph rasterization. A label can override it for both.
//
// Shaped text is kept across the tiles that shape it (`ShapeCache`): the
// same label is shaped once, not once per tile, and non-system font faces are
// shared across font stacks. What a text shapes to changes only when a shaper
// loads, a device font is chosen, a stack is evicted, or the style's font
// faces or the language change — each of which moves `shaping_revision`
// (while PBF range loads leave the cache intact). The cache also empties when
// it is full.

use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;
use std::sync::{Arc, Weak};

use hashlink::LinkedHashMap;
use mln_style::collections::{VecMap, VecSet};
use mln_style::error::Error;
use mln_style::hash::{HashMap, RandomState};
use mln_style::{i18n, sort};

use crate::exec::pool::TaskGroup;
use crate::log_target;
use crate::render::events::RendererEvent;
use crate::storage::{FileSource, Request, Resource, Response, ResponseBody};
use crate::text::font_face_engine::{FontFaceEngine, FontFaceLoadOptions, FontFaceShaper};
use crate::text::font_stack::FontStack;
pub(crate) use crate::text::glyph::ShapeResults;
use crate::text::glyph::{
    ColorGlyphMap, FontData, FontFace, FontFaces, Glyph, GlyphDependencies, GlyphFont, GlyphID, GlyphMap, GlyphRange,
    GlyphRequest, PaletteIndices, ShapeKey, ShapeRequests, TextOrientation, color_scales, glyph_range, same_font_faces,
};
use crate::text::glyph_cache::{GlyphCache, GlyphCacheRange};
use crate::text::glyph_pbf::parse_glyph_pbf;
use crate::text::local_fonts::LocalGlyphs;
use crate::text::tagged_string::{FontStackHash, font_stack_hash};
use crate::text::tiny_sdf::{SdfScratch, to_sdf_with};
use crate::text::{BiDiRun, ShapeDirection, ShapedText, visual_runs};
use crate::tile_store::inbox::{InboxSender, TileEvent, Waker};

/// Completed async per-face load or upgrade waiting for [`GlyphStore::update`].
enum PendingShaper {
    Loaded { epoch: u64, font_stack: FontStack, range: GlyphRange, id: u64, shaper: Option<Box<dyn FontFaceShaper>> },
    Upgraded { epoch: u64, font: GlyphFont, shaper: Option<Box<dyn FontFaceShaper>> },
}

/// What a glyph range's response brought.
pub(crate) enum GlyphData {
    /// The glyphs of a glyph PBF, from the store's cache.
    Glyphs(Arc<GlyphCacheRange>),
    /// A font file, which the font-face engine loads on the render thread.
    Font(FontData),
    /// A font face already decoded and opened off the render thread.
    Shaper(Option<Arc<dyn FontFaceShaper + Send + Sync>>),
}

/// The answer to a glyph range's request: `None` for a response without
/// content.
pub(crate) type GlyphResult = Result<Option<GlyphData>, Error>;

/// Glyph ranges, each with its font stack.
pub(crate) type GlyphRanges = VecSet<(FontStack, GlyphRange)>;

/// Where a glyph range is.
enum RangeState {
    /// Requested and not answered yet, by the store's `id`th request, which
    /// `request` holds open; `None` for a font file that waits for the
    /// engine. A response to another request is stale. `retry` if the
    /// range's last request failed.
    Loading {
        id: u64,
        #[expect(dead_code, reason = "dropping the request cancels it")]
        request: Option<Request>,
        retry: bool,
        required: bool,
    },
    /// Parsed: the glyphs of a glyph PBF, or `None` for a font file or a
    /// response without content.
    Loaded(Option<Arc<GlyphCacheRange>>),
    /// The last request failed, as the store's `at`th failure.
    Failed { at: u64 },
}

struct ColorRequest {
    palette: PaletteIndices,
    stack: u64,
    id: GlyphID,
    face_id: GlyphID,
    mask: u8,
}

/// How to find the bitmap for a shaped glyph or a local substitute for a PBF.
enum GlyphSource {
    Monochrome(Weak<Glyph>),
    /// The face's glyph ID, drawn at each requested scale.
    Color(GlyphID),
}

impl GlyphSource {
    fn bitmap(&self, cache: &mut BitmapCache<usize>) -> Option<Arc<Glyph>> {
        match self {
            Self::Monochrome(glyph) => cache.lookup(glyph),
            Self::Color(_) => None,
        }
    }

    fn live(&self) -> bool {
        match self {
            Self::Monochrome(glyph) => glyph.strong_count() != 0,
            Self::Color(_) => true,
        }
    }
}

struct LocalGlyph {
    source: GlyphSource,
    /// A preferred source failed. Retry it before reusing this glyph.
    stand_in: bool,
}

#[derive(Default)]
struct LocalCache {
    glyphs: BTreeMap<GlyphID, LocalGlyph>,
    missing: BTreeSet<GlyphID>,
}

struct PendingGlyph {
    id: GlyphID,
    had_failed: bool,
    fallback_to_pbf: bool,
}

#[derive(Default)]
struct Entry {
    ranges: VecMap<GlyphRange, RangeState>,
    /// Local forms and misses depend on the label's language override.
    local: VecMap<Option<Arc<str>>, LocalCache>,
    /// The device fonts of the characters asked about.
    device: HashMap<Vec<char>, DeviceFont>,
}

/// Where the device font of a character of a font stack stands.
#[derive(Clone, Copy)]
enum DeviceFont {
    /// Asked of the chooser, not answered yet.
    Asked,
    /// The chosen face's type, or `None` where no device font draws it.
    Chosen(Option<GlyphFont>),
}

impl Entry {
    /// A data-driven tag can be different on every feature. Bound the
    /// extra cached forms and misses between batches, once the answer
    /// holds every glyph it needs.
    fn trim_local_forms(&mut self) {
        const MAX_LOCAL_FORMS: usize = 8192;
        let forms: usize = self
            .local
            .iter()
            .filter(|(lang, _)| lang.is_some())
            .map(|(_, cache)| cache.glyphs.len() + cache.missing.len())
            .sum();
        if forms > MAX_LOCAL_FORMS {
            self.local.retain(|language, _| language.is_none());
        }
    }

    fn clear_stand_ins(&mut self) {
        for cache in self.local.values_mut() {
            cache.glyphs.retain(|_, glyph| !glyph.stand_in);
        }
    }

    fn pbf(&self, glyph_id: GlyphID) -> Option<Arc<Glyph>> {
        match self.ranges.get(&glyph_range(glyph_id))? {
            RangeState::Loaded(Some(glyphs)) => glyphs.get(&glyph_id).cloned(),
            _ => None,
        }
    }
}

/// The loaded shapers, shared across all font stacks by font face type.
type Shapers = VecMap<GlyphFont, Arc<dyn FontFaceShaper>>;

/// The most texts `ShapeCache` keeps.
const SHAPE_CACHE_TEXTS: usize = 8192;

/// Texts and their shaping by one face.
type ShapedTexts = HashMap<Vec<char>, Arc<ShapedText>>;

/// The texts shaped since `shaping_revision` was `revision`. Single-face
/// stacks share entries by [`ShapeKey`]. Stacks with fallbacks or device
/// fonts also key by [`FontStack`] because those choices depend on the stack.
#[derive(Default)]
struct ShapeCache {
    revision: u64,
    texts: usize,
    faces: HashMap<ShapeKey, ShapedTexts>,
    per_stack: HashMap<FontStack, HashMap<ShapeKey, ShapedTexts>>,
}

impl ShapeCache {
    /// Empties the cache, which then keeps what is shaped at `revision`.
    fn clear(&mut self, revision: u64) {
        self.revision = revision;
        self.texts = 0;
        self.faces.clear();
        self.per_stack.clear();
    }

    fn get(&self, font_stack: &FontStack, key: &ShapeKey, per_stack: bool, text: &[char]) -> Option<&Arc<ShapedText>> {
        if per_stack || key.0 == GlyphFont::SYSTEM {
            self.per_stack.get(font_stack)?.get(key)?.get(text)
        } else {
            self.faces.get(key)?.get(text)
        }
    }

    /// Keeps `shaped`, the shaping of `text`, emptying the cache first if it
    /// is full.
    fn insert(
        &mut self,
        font_stack: &FontStack,
        key: &ShapeKey,
        per_stack: bool,
        text: &[char],
        shaped: Arc<ShapedText>,
    ) {
        if self.texts >= SHAPE_CACHE_TEXTS {
            self.clear(self.revision);
        }
        let table = if per_stack || key.0 == GlyphFont::SYSTEM {
            let stack_table = match self.per_stack.get_mut(font_stack) {
                Some(stack_table) => stack_table,
                None => self.per_stack.entry(font_stack.clone()).or_default(),
            };
            stack_table.entry(key.clone()).or_default()
        } else {
            self.faces.entry(key.clone()).or_default()
        };
        if table.insert(text.to_vec(), shaped).is_none() {
            self.texts += 1;
        }
    }
}

/// Outcome of shaping all requested texts once primary fonts are ready.
enum ShapeOutcome {
    /// Every text is shaped and ready to rasterize.
    Ready(ShapeResults),
    /// At least one text produced `.notdef` and needs fallback faces loaded or
    /// device fonts chosen before shaping can finish.
    Needs { ranges: Vec<(FontStack, GlyphRange)>, waits: bool },
}

/// A font download can be shared. Text requires the file, while a
/// sprite alone can fall back to the app's missing-image handler.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum GlyphUse {
    Text,
    Sprite,
}

#[derive(Clone, Copy)]
struct Demand {
    since: u64,
    usage: GlyphUse,
}

/// One wait for glyphs, across the resolves it takes. A range that failed
/// before the wait began is requested again; one that fails during it
/// resolves as missing.
#[derive(Clone, Debug, Default)]
pub(crate) struct GlyphWait {
    /// The store's failure count when the wait began.
    since: Option<u64>,
    /// Local glyphs whose rasterizer returned `None` during this wait while a
    /// fallback face had failed, so this wait advances to PBF without
    /// permanently suppressing fallback-face retries in later waits.
    no_local: BTreeSet<(FontStackHash, GlyphID)>,
}

/// Both the lookup by face and local lookups by stack and language hold weak
/// references. The LRU alone retains idle bitmaps. A tile's atlas keeps its
/// own reference, so eviction never duplicates a still-visible glyph.
const MAX_MONOCHROME_BYTES: usize = 8 * 1024 * 1024;

/// Byte budget for cached rasterized color glyph scales across styles and
/// panning, preventing unbounded CPU memory growth.
const MAX_COLOR_GLYPH_CACHE_BYTES: usize = 32 * 1024 * 1024;

/// Minimum storage charge per cached glyph entry (covering map node +
/// `Arc<Glyph>` overhead so empty or fallback entries stay bounded too).
const MIN_CACHE_ENTRY_BYTES: usize = 64;

fn cache_entry_bytes(glyph: &Glyph) -> usize {
    glyph.bitmap.data().len().max(MIN_CACHE_ENTRY_BYTES)
}

/// Strong references held for reuse between tiles.
struct BitmapCache<K> {
    map: LinkedHashMap<K, Arc<Glyph>, RandomState>,
    bytes: usize,
    budget: usize,
}

impl<K: Copy + Eq + std::hash::Hash> BitmapCache<K> {
    fn new(budget: usize) -> Self {
        BitmapCache { map: LinkedHashMap::with_hasher(RandomState::default()), bytes: 0, budget }
    }

    fn get(&mut self, key: K) -> Option<Arc<Glyph>> {
        Some(Arc::clone(self.map.to_back(&key)?))
    }

    fn insert(&mut self, key: K, glyph: Arc<Glyph>) {
        self.pin(key, glyph);
        self.evict_excess();
    }

    fn pin(&mut self, key: K, glyph: Arc<Glyph>) {
        let added = cache_entry_bytes(&glyph);
        if let Some(old) = self.map.insert(key, glyph) {
            self.bytes = self.bytes.saturating_sub(cache_entry_bytes(&old));
        }
        self.bytes = self.bytes.saturating_add(added);
    }

    fn retain(&mut self, mut f: impl FnMut(&K, &Arc<Glyph>) -> bool) {
        let mut bytes = 0usize;
        self.map.retain(|key, glyph| {
            let keep = f(key, glyph);
            if keep {
                bytes = bytes.saturating_add(cache_entry_bytes(glyph));
            }
            keep
        });
        self.bytes = bytes;
    }

    fn evict_excess(&mut self) -> usize {
        let before = self.map.len();
        while self.bytes > self.budget {
            let Some((_, oldest)) = self.map.pop_front() else {
                break;
            };
            self.bytes = self.bytes.saturating_sub(cache_entry_bytes(&oldest));
        }
        before - self.map.len()
    }

    #[cfg(test)]
    fn contains_key(&self, key: K) -> bool {
        self.map.contains_key(&key)
    }

    #[cfg(test)]
    fn set_budget(&mut self, budget: usize) {
        self.budget = budget;
        self.evict_excess();
    }

    #[cfg(test)]
    fn bytes(&self) -> usize {
        self.bytes
    }

    fn len(&self) -> usize {
        self.map.len()
    }
}

type ColorGlyphCache = BitmapCache<(GlyphID, u8, PaletteIndices)>;

impl BitmapCache<usize> {
    // The entry holds the Arc, so the address cannot be reused for a different
    // bitmap. Trim after the complete batch has been handed to the caller.
    fn remember(&mut self, glyph: Glyph) -> Weak<Glyph> {
        let glyph = Arc::new(glyph);
        let weak = Arc::downgrade(&glyph);
        self.pin(weak.as_ptr() as usize, glyph);
        weak
    }

    fn lookup(&mut self, weak: &Weak<Glyph>) -> Option<Arc<Glyph>> {
        let key = weak.as_ptr() as usize;
        self.get(key).or_else(|| weak.upgrade())
    }
}

/// What a tile's glyph dependencies resolved to.
pub(crate) struct ResolvedGlyphs {
    /// The monochrome glyphs, the shaped glyphs of font-face text included:
    /// `None` for one that no font has or whose range failed.
    pub(crate) glyphs: GlyphMap,
    /// The RGBA color glyphs (`COLR`/`sbix`/`CBDT`), keyed by `(GlyphID, scale)`.
    pub(crate) color_glyphs: ColorGlyphMap,
    /// The shaping of the font-face text.
    pub(crate) shaping: ShapeResults,
    /// The ranges they lacked glyphs of because the ranges failed to load,
    /// so that the tile lays out again once one loads.
    pub(crate) failed: GlyphRanges,
}

pub(crate) struct GlyphStore {
    glyph_url: String,
    entries: HashMap<FontStack, Entry>,
    /// What the store reported since the last `take_events`: the ranges it
    /// requested, loaded or failed to load.
    events: Vec<RendererEvent>,
    local: LocalGlyphs,
    glyph_cache: Arc<GlyphCache>,
    /// Where glyph PBFs are parsed.
    pool: TaskGroup,
    /// Where the chooser runs: one choice at a time, off the render thread.
    /// Never waited on, since `TaskGroup::wait` runs queued tasks on the
    /// waiting thread.
    choices: TaskGroup,
    /// The characters to ask the chooser about at the end of this resolve.
    asks: VecMap<FontStack, Vec<Vec<char>>>,
    /// The device faces chosen so far, found by type after the style's faces.
    device_faces: Vec<FontFace>,
    /// Asks the renderer for an update, from any thread, for the engine's
    /// report.
    wake: Waker,
    /// How many requests failed.
    failures: u64,
    /// How many ranges were requested.
    requests: u64,
    /// Changes whenever a range is answered or dropped, so waiting tiles
    /// resolve again.
    revision: u64,
    /// Changes only when a font face loads, device fonts change, or stacks are
    /// evicted — not on PBF range arrivals — so `ShapeCache` survives PBF loads.
    shaping_revision: u64,
    /// The ranges that loaded after failing, since the last
    /// `take_recovered`.
    recovered: GlyphRanges,

    // Shaping objects
    /// The language text shapes in, a BCP 47 tag: `None` for the fonts'
    /// default forms.
    language: Option<Arc<str>>,
    font_faces: Option<Arc<FontFaces>>,
    engine: Arc<dyn FontFaceEngine>,
    /// Incremented whenever the style's font faces change, invalidating
    /// in-flight async loads and upgrades from the previous style.
    style_epoch: u64,
    /// Per-face async loads and upgrades completed since the last `update`.
    pending_shapers: Rc<Cell<Vec<PendingShaper>>>,
    /// Faces currently upgrading to a fuller shaper.
    upgrading_faces: VecSet<GlyphFont>,
    /// Faces whose upgrade failed, kept so shaping falls back to the current
    /// face instead of retrying indefinitely.
    upgrade_failed: VecSet<GlyphFont>,
    shapers: Shapers,
    /// Shaped glyphs are shared across font stacks and languages.
    face_glyphs: HashMap<GlyphID, GlyphSource>,
    monochrome: BitmapCache<usize>,
    evicted_since_sweep: usize,
    /// Color glyphs (`COLR`/`sbix`/`CBDT`) rasterized from font faces and
    /// device fonts, keyed by `(GlyphID, scale)` in a byte-bounded LRU cache
    /// shared across font stacks.
    color_glyphs: ColorGlyphCache,
    shape_cache: ShapeCache,
}

impl GlyphStore {
    /// A store that draws `local` glyphs, shares `glyph_cache`, parses glyph
    /// PBFs and chooses device fonts on `pool`, and loads font faces with
    /// `engine`. When the engine reports back while font files wait for it,
    /// it calls `wake`, on the engine's thread, for the `update` that takes
    /// them in.
    pub(crate) fn new(
        local: LocalGlyphs,
        glyph_cache: Arc<GlyphCache>,
        pool: TaskGroup,
        engine: Arc<dyn FontFaceEngine>,
        wake: Waker,
    ) -> GlyphStore {
        GlyphStore {
            glyph_url: String::new(),
            entries: HashMap::default(),
            events: Vec::new(),
            local,
            glyph_cache,
            choices: TaskGroup::serial(pool.pool()),
            pool,
            asks: VecMap::new(),
            device_faces: Vec::new(),
            wake,
            failures: 0,
            requests: 0,
            revision: 0,
            shaping_revision: 0,
            recovered: GlyphRanges::default(),
            language: None,
            font_faces: None,
            engine,
            style_epoch: 0,
            pending_shapers: Rc::new(Cell::new(Vec::new())),
            upgrading_faces: VecSet::default(),
            upgrade_failed: VecSet::default(),
            shapers: VecMap::new(),
            face_glyphs: HashMap::default(),
            monochrome: BitmapCache::new(MAX_MONOCHROME_BYTES),
            evicted_since_sweep: 0,
            color_glyphs: ColorGlyphCache::new(MAX_COLOR_GLYPH_CACHE_BYTES),
            shape_cache: ShapeCache::default(),
        }
    }

    /// Sets the URL that glyph PBFs load from. What the store resolved under
    /// another URL goes ([`forget_resolved`](Self::forget_resolved)).
    pub(crate) fn set_url(&mut self, url: &str) {
        if self.glyph_url != url {
            url.clone_into(&mut self.glyph_url);
            self.forget_resolved();
        }
    }

    /// Forgets what the store resolved for every font stack, with the
    /// requests under way, and has waiting resolves look again. A glyph
    /// comes from the first of the glyphs URL's PBFs, the font faces and
    /// the device's fonts that has it, so that when the URL or the faces
    /// change, none of the glyphs resolved before is known to be the one
    /// that the font stack now draws.
    fn forget_resolved(&mut self) {
        self.entries.clear();
        self.monochrome.retain(|_, glyph| Arc::weak_count(glyph) > 0);
        self.revision += 1;
        self.shaping_revision += 1;
        self.shape_cache.clear(self.shaping_revision);
    }

    #[cfg(test)]
    pub(crate) fn set_color_cache_budget(&mut self, budget: usize) {
        self.color_glyphs.set_budget(budget);
    }

    /// What the store reported since the last call, oldest first.
    pub(crate) fn take_events(&mut self) -> Vec<RendererEvent> {
        std::mem::take(&mut self.events)
    }

    /// Changes whenever a resolve that waited could now give another answer.
    pub(crate) fn revision(&self) -> u64 {
        self.revision
    }

    /// The ranges that loaded since the last call after a request for them
    /// failed. A resolve that lacked one of them (`ResolvedGlyphs::failed`)
    /// would now have its glyphs.
    pub(crate) fn take_recovered(&mut self) -> GlyphRanges {
        std::mem::take(&mut self.recovered)
    }

    /// Takes in the answer to request `id`, for `font_stack`'s `range`,
    /// unless the range was dropped or requested again since.
    pub(crate) fn take_response(&mut self, font_stack: &FontStack, range: GlyphRange, id: u64, result: GlyphResult) {
        if self.is_loading(font_stack, range, id) {
            self.process_data(result, font_stack, range, id);
        }
    }

    /// Takes in the chooser's answer for clusters of `font_stack`. Each
    /// cluster still asked about takes its face, which the store keeps, and
    /// waiting resolves look again. An answer for an evicted stack, or for a
    /// cluster not asked about, is dropped.
    pub(crate) fn take_device_fonts(&mut self, font_stack: &FontStack, faces: Vec<(Vec<char>, Option<FontFace>)>) {
        let Some(entry) = self.entries.get_mut(font_stack) else { return };
        let mut changed = false;
        for (cluster, face) in faces {
            let Some(state @ DeviceFont::Asked) = entry.device.get_mut(&cluster) else { continue };
            *state = DeviceFont::Chosen(face.as_ref().map(|face| face.font));
            changed = true;
            if let Some(face) = face
                && !self.device_faces.iter().any(|known| known.font == face.font)
            {
                self.device_faces.push(face);
            }
        }
        if changed {
            self.revision += 1;
            self.shaping_revision += 1;
        }
    }

    /// Takes in completed async per-face loads and shaper upgrades.
    pub(crate) fn update(&mut self) {
        for pending in self.pending_shapers.take() {
            match pending {
                PendingShaper::Loaded { epoch, font_stack, range, id, shaper } => {
                    if epoch == self.style_epoch && self.is_loading(&font_stack, range, id) {
                        let shaper = shaper.map(Arc::<dyn FontFaceShaper>::from);
                        self.finish_font_loaded(&font_stack, range, shaper);
                    }
                }
                PendingShaper::Upgraded { epoch, font, shaper } => {
                    if epoch != self.style_epoch {
                        continue;
                    }
                    self.upgrading_faces.remove(&font);
                    if let Some(shaper) = shaper {
                        self.shapers.insert(font, Arc::from(shaper));
                        // Upgraded faces may use different glyph IDs (e.g.
                        // OpenType glyph IDs replacing Canvas local IDs).
                        self.face_glyphs.retain(|id, _| id.font != font);
                        self.color_glyphs.retain(|(id, _, _), _| id.font != font);
                        self.revision += 1;
                        self.shaping_revision += 1;
                        self.shape_cache.clear(self.shaping_revision);
                    } else {
                        self.upgrade_failed.insert(font);
                        self.revision += 1;
                    }
                }
            }
        }
    }

    /// Whether `font_stack`'s `range` waits for request `id`.
    fn is_loading(&self, font_stack: &FontStack, range: GlyphRange, id: u64) -> bool {
        let state = self.entries.get(font_stack).and_then(|entry| entry.ranges.get(&range));
        matches!(state, Some(RangeState::Loading { id: loading, .. }) if *loading == id)
    }

    /// The glyphs of `dependencies`, and the shaping of their font-face
    /// text, once every device font they need is chosen and every range
    /// loaded or failed during `wait`. Until then `None`, having asked the
    /// chooser about the characters not chosen yet and requested the ranges
    /// not loaded from `file_source`, which answer to `inbox`. A range of a
    /// face that holds its font file loads at once, without a file source;
    /// without one, the others never load.
    pub(crate) fn resolve(
        &mut self,
        dependencies: &GlyphDependencies,
        wait: &mut GlyphWait,
        file_source: Option<&Arc<dyn FileSource>>,
        inbox: &InboxSender,
        usage: GlyphUse,
    ) -> Option<ResolvedGlyphs> {
        let demand = Demand { since: *wait.since.get_or_insert(self.failures), usage };
        let resolved = self.resolve_inner(dependencies, wait, file_source, inbox, demand);
        // The result now owns the full batch, even if it exceeds the budget.
        // Amortize pruning the weak indexes over a cache's worth of evictions.
        self.evicted_since_sweep += self.monochrome.evict_excess();
        if self.evicted_since_sweep >= self.monochrome.len().max(1024) {
            self.sweep_glyphs();
        }
        self.ask_device_fonts(inbox);
        resolved
    }

    fn sweep_glyphs(&mut self) {
        self.evicted_since_sweep = 0;
        self.face_glyphs.retain(|_, glyph| glyph.live());
        for entry in self.entries.values_mut() {
            for cache in entry.local.values_mut() {
                cache.glyphs.retain(|_, glyph| glyph.source.live());
            }
        }
    }

    /// Release idle bitmaps and shaped runs. Keep loaded files and the
    /// lookup for glyphs still held by visible tiles.
    pub(crate) fn reduce_memory_use(&mut self) {
        self.monochrome = BitmapCache::new(self.monochrome.budget);
        self.sweep_glyphs();
        self.face_glyphs.shrink_to_fit();
        self.color_glyphs.retain(|_, glyph| Arc::strong_count(glyph) > 1);
        self.shape_cache.clear(self.shaping_revision);
    }

    /// `resolve`, before it asks about the characters this one queued.
    fn resolve_inner(
        &mut self,
        dependencies: &GlyphDependencies,
        wait: &mut GlyphWait,
        file_source: Option<&Arc<dyn FileSource>>,
        inbox: &InboxSender,
        demand: Demand,
    ) -> Option<ResolvedGlyphs> {
        let since = demand.since;
        let mut failed = GlyphRanges::default();
        let shaping = loop {
            let mut waits = false;
            let mut needed: Vec<(&FontStack, GlyphRange)> = Vec::new();
            let mut to_rasterize = Vec::new();
            for (&key, stack) in &dependencies.glyphs {
                let font_stack = &stack.fonts;
                let mut pending = Vec::new();
                for glyph_id in stack.ids.keys() {
                    let source = if glyph_id.font == GlyphFont::FontPBF {
                        self.pbf_glyph(stack, *glyph_id, since, wait.no_local.contains(&(key, *glyph_id)))
                    } else {
                        Source::Needs(glyph_range(*glyph_id))
                    };
                    match source {
                        Source::Has { failed: ranges } | Source::Lacks { failed: ranges } => {
                            failed.extend(ranges.into_iter().map(|range| (font_stack.clone(), range)));
                        }
                        Source::Rasterize { failed: ranges, fallback_to_pbf } => {
                            let had_failed = !ranges.is_empty();
                            failed.extend(ranges.into_iter().map(|range| (font_stack.clone(), range)));
                            pending.push(PendingGlyph { id: *glyph_id, had_failed, fallback_to_pbf });
                        }
                        Source::Needs(range) => needed.push((font_stack, range)),
                        Source::Waits => waits = true,
                    }
                }
                if !pending.is_empty() {
                    to_rasterize.push((key, stack, pending));
                }
            }
            for (font_stack, types) in &dependencies.shapes {
                // The clusters that `shape_with_system_fonts` shapes.
                let system = types.iter().filter(|((font, orientation, _), _)| {
                    *font == GlyphFont::SYSTEM && *orientation == TextOrientation::Horizontal
                });
                for run in system.flat_map(|(_, texts)| texts.keys()).flat_map(|text| visual_runs(text)) {
                    for cluster in clusters(&run.text) {
                        match self.device_font(font_stack, cluster) {
                            DeviceFont::Asked => waits = true,
                            DeviceFont::Chosen(Some(font)) => {
                                needed.push((font_stack, glyph_range(GlyphID::with_type(0, font))));
                            }
                            DeviceFont::Chosen(None) => {}
                        }
                    }
                }
            }
            sort::sort_by(&mut needed, Ord::cmp);
            needed.dedup();

            let mut to_request: Vec<(FontStack, GlyphRange)> = Vec::new();
            for (font_stack, range) in needed {
                if range.font != GlyphFont::FontPBF && self.shapers.contains_key(&range.font) {
                    continue;
                }
                match self.entries.get_mut(font_stack).and_then(|entry| entry.ranges.get_mut(&range)) {
                    Some(RangeState::Loaded(_)) => {}
                    Some(RangeState::Failed { at }) if *at > since => {
                        failed.insert((font_stack.clone(), range));
                    }
                    Some(RangeState::Loading { required, .. }) => {
                        *required |= demand.usage == GlyphUse::Text;
                        waits = true;
                    }
                    // Never requested, or failed before this wait began.
                    _ => to_request.push((font_stack.clone(), range)),
                }
            }
            if to_request.is_empty() {
                if waits {
                    return None;
                }
                if !to_rasterize.is_empty() && self.rasterize_local_batch(to_rasterize, &mut wait.no_local) {
                    // A local-first glyph returned `None` from the rasterizer
                    // and needs to fall back to its PBF range.
                    continue;
                }
                match self.shape_requests(&dependencies.shapes, demand, &mut failed) {
                    ShapeOutcome::Ready(shaping) => break shaping,
                    ShapeOutcome::Needs { ranges, waits: shape_waits } => {
                        if ranges.is_empty() {
                            return None;
                        }
                        waits = shape_waits;
                        to_request = ranges;
                    }
                }
            }

            // A font file that a face holds loads at once, and the glyphs
            // that waited for it look again.
            for (font_stack, range) in to_request {
                if range.font != GlyphFont::FontPBF && self.shapers.contains_key(&range.font) {
                    continue;
                }
                // The whole file serves every stack that names this face.
                // A failure or eviction wakes the other stacks to retry.
                if range.font != GlyphFont::FontPBF
                    && let Some(required) =
                        self.entries.values_mut().find_map(|entry| match entry.ranges.get_mut(&range) {
                            Some(RangeState::Loading { required, .. }) => Some(required),
                            _ => None,
                        })
                {
                    *required |= demand.usage == GlyphUse::Text;
                    waits = true;
                    continue;
                }
                if let Some(data) = self.face(range.font).and_then(|face| face.data.clone()) {
                    self.load_held(&font_stack, range, data);
                } else if let Some(file_source) = file_source {
                    self.request_range(&font_stack, range, file_source, inbox, demand.usage == GlyphUse::Text);
                } else {
                    waits = true;
                    continue;
                }
                let entry = self.entries.get(&font_stack);
                waits |=
                    entry.is_some_and(|entry| matches!(entry.ranges.get(&range), Some(RangeState::Loading { .. })));
            }
            if waits {
                return None;
            }
        };

        let mut glyphs = GlyphMap::new();
        let mut colors = Vec::new();
        for (&stack, group) in &dependencies.glyphs {
            let entry = self.entries.entry(group.fonts.clone()).or_default();
            let local = entry.local.get(&group.language);
            let font_glyphs = glyphs.entry(stack).or_default();
            for (&id, &mask) in &group.ids {
                // A font face's glyph 0 only marks its file as a dependency.
                let glyph = if !drawn(id) {
                    None
                } else if id.font != GlyphFont::FontPBF {
                    self.face_glyphs.get(&id).and_then(|source| source.bitmap(&mut self.monochrome))
                } else {
                    match local.and_then(|cache| cache.glyphs.get(&id)).map(|glyph| &glyph.source) {
                        Some(GlyphSource::Color(face_id)) => {
                            colors.push(ColorRequest { stack, id, face_id: *face_id, mask, palette: group.palette });
                            continue;
                        }
                        Some(GlyphSource::Monochrome(glyph)) => self.monochrome.lookup(glyph).or_else(|| entry.pbf(id)),
                        None => entry.pbf(id),
                    }
                };
                font_glyphs.insert(id, glyph);
            }
        }
        if dependencies.glyphs.values().any(|request| request.language.is_some()) {
            for entry in self.entries.values_mut() {
                entry.trim_local_forms();
            }
        }
        self.rasterize_shaped_glyphs(&shaping, &dependencies.shapes, &mut glyphs, &mut colors);
        let color_glyphs = self.resolve_colors(colors);
        Some(ResolvedGlyphs { glyphs, color_glyphs, shaping, failed })
    }

    /// Batch-rasterizes deferred local glyphs once no network or device-font
    /// requests are pending. Returns `true` if any local-first glyph could not
    /// be drawn by the rasterizer and must fall back to its PBF range.
    fn rasterize_local_batch(
        &mut self,
        pending: Vec<(FontStackHash, &GlyphRequest, Vec<PendingGlyph>)>,
        wait_no_local: &mut BTreeSet<(FontStackHash, GlyphID)>,
    ) -> bool {
        let Some(rasterizer) = &self.local.rasterizer else {
            return false;
        };
        let mut sdf_scratch = SdfScratch::default();
        let mut fallback_missed = false;
        for (key, stack, items) in pending {
            let language = stack.language.as_deref().or(self.language.as_deref());
            let ids: Vec<GlyphID> = items.iter().map(|item| item.id).collect();
            let rasterized = rasterizer.rasterize_glyphs(&stack.fonts, &ids, language);
            let entry = self.entries.entry(stack.fonts.clone()).or_default();
            let cache = entry.local.get_or_insert_with(&stack.language, Default::default);
            for (item, maybe_glyph) in items.into_iter().zip(rasterized) {
                if let Some(glyph) = maybe_glyph {
                    let sdf = to_sdf_with(glyph, &mut sdf_scratch);
                    let glyph = self.monochrome.remember(Glyph { id: item.id, ..sdf });
                    cache.glyphs.insert(
                        item.id,
                        LocalGlyph { source: GlyphSource::Monochrome(glyph), stand_in: item.had_failed },
                    );
                } else {
                    if item.had_failed {
                        wait_no_local.insert((key, item.id));
                    } else {
                        cache.missing.insert(item.id);
                    }
                    if item.fallback_to_pbf {
                        fallback_missed = true;
                    }
                }
            }
        }
        fallback_missed
    }

    /// Draws the PBF glyph `glyph_id` of `font_stack` from the first source
    /// that has it, PBF or local (`pbf_first`): the first source's answer
    /// that isn't `Lacks`, else `Lacks` with the ranges of either that
    /// failed during the wait that began at failure `since`.
    fn pbf_glyph(&mut self, stack: &GlyphRequest, glyph_id: GlyphID, since: u64, rasterizer_missed: bool) -> Source {
        let font_stack = &stack.fonts;
        let pbf_first = self.pbf_first(glyph_id);
        let mut failed = Vec::new();
        for pbf in [pbf_first, !pbf_first] {
            let source = if pbf {
                self.pbf_source(font_stack, glyph_id, since)
            } else {
                self.local_source(stack, glyph_id, since, rasterizer_missed)
            };
            match source {
                Source::Lacks { failed: lacked } => failed.extend(lacked),
                Source::Has { failed: lacked } => {
                    failed.extend(lacked);
                    if !pbf
                        && let Some(local) = self
                            .entries
                            .get_mut(font_stack)
                            .and_then(|entry| entry.local.get_mut(&stack.language))
                            .and_then(|cache| cache.glyphs.get_mut(&glyph_id))
                    {
                        local.stand_in = !failed.is_empty();
                    }
                    return Source::Has { failed };
                }
                Source::Rasterize { failed: lacked, .. } => {
                    failed.extend(lacked);
                    let fallback_to_pbf = !pbf_first && !self.glyph_url.is_empty();
                    return Source::Rasterize { failed, fallback_to_pbf };
                }
                source => return source,
            }
        }
        Source::Lacks { failed }
    }

    /// Whether the PBF glyph `glyph_id` comes from glyph PBFs before local
    /// fonts.
    fn pbf_first(&self, glyph_id: GlyphID) -> bool {
        !(self.local.ideographs && glyph_id.char().is_some_and(i18n::allows_fixed_width_glyph_generation))
    }

    /// Whether `font_stack`'s glyph PBF has `glyph_id`.
    fn pbf_source(&self, font_stack: &FontStack, glyph_id: GlyphID, since: u64) -> Source {
        if self.glyph_url.is_empty() {
            return Source::Lacks { failed: Vec::new() };
        }
        let range = glyph_range(glyph_id);
        match self.entries.get(font_stack).and_then(|entry| entry.ranges.get(&range)) {
            Some(RangeState::Loaded(Some(glyphs))) if glyphs.contains_key(&glyph_id) => {
                Source::Has { failed: Vec::new() }
            }
            Some(RangeState::Loaded(_)) => Source::Lacks { failed: Vec::new() },
            Some(RangeState::Failed { at }) if *at > since => Source::Lacks { failed: vec![range] },
            _ => Source::Needs(range),
        }
    }

    /// Draws the PBF glyph `glyph_id` of `font_stack` from local fonts: the
    /// style's fallback font faces that cover it, in order, then the device
    /// font chosen for it, then the rasterizer.
    fn local_source(&mut self, stack: &GlyphRequest, glyph_id: GlyphID, since: u64, rasterizer_missed: bool) -> Source {
        let font_stack = &stack.fonts;
        let cache = self.entries.get(font_stack).and_then(|entry| entry.local.get(&stack.language));
        let cached = cache.and_then(|cache| cache.glyphs.get(&glyph_id)).filter(|g| g.source.live());
        if cached.is_some_and(|glyph| !glyph.stand_in) {
            return Source::Has { failed: Vec::new() };
        }
        if cache.is_some_and(|cache| cache.missing.contains(&glyph_id)) {
            return Source::Lacks { failed: Vec::new() };
        }
        let stand_in = cached.is_some();
        let code = u32::from(glyph_id.code);
        let faces: Vec<GlyphFont> = (self.font_faces.iter().flat_map(|faces| faces.iter()))
            .filter(|face| {
                face.name.is_empty()
                    && face.font != GlyphFont::SYSTEM
                    && face.ranges.iter().any(|&(first, last)| (first..=last).contains(&code))
            })
            .map(|face| face.font)
            .collect();
        let mut failed = Vec::new();
        let mut found_face: Option<(GlyphFont, GlyphID)> = None;
        for font in faces {
            match self.face_source(font_stack, font, glyph_id, since, &mut failed) {
                Ok(None) => {}
                Ok(Some(face_gid)) => {
                    found_face = Some((font, face_gid));
                    break;
                }
                Err(range) => return Source::Needs(range),
            }
        }
        if found_face.is_none()
            && let Some(c) = glyph_id.char()
        {
            match self.device_font(font_stack, &[c]) {
                DeviceFont::Asked => return Source::Waits,
                DeviceFont::Chosen(Some(font)) => {
                    match self.face_source(font_stack, font, glyph_id, since, &mut failed) {
                        Ok(Some(face_gid)) => found_face = Some((font, face_gid)),
                        Ok(None) => {}
                        Err(range) => return Source::Needs(range),
                    }
                }
                DeviceFont::Chosen(None) => {}
            }
        }
        if found_face.is_none() && stand_in {
            // A stand-in can still draw while the preferred source is unavailable.
            return Source::Has { failed };
        }
        if found_face.is_none() && self.local.rasterizer.is_some() && !rasterizer_missed {
            // Defer rasterization until no pending requests are in flight, so
            // the glyphs of one stack and language rasterize in one batch.
            return Source::Rasterize { failed, fallback_to_pbf: false };
        }
        if let Some((font, mut face_gid)) = found_face
            && let Some(shaper) = self.shapers.get(&font).cloned()
        {
            let language = stack.language.clone().or_else(|| self.language.clone());
            if let Some(language) = language.as_deref()
                && let Some(c) = glyph_id.char()
            {
                if self.maybe_upgrade(font, &shaper, &[c], ShapeDirection::LeftToRight, Some(language)) {
                    return Source::Waits;
                }
                // One code point has one atlas slot. Keep the nominal glyph
                // when shaping would require a sequence of glyphs.
                let mut shaped = ShapedText::default();
                shaper.shape(&[c], ShapeDirection::LeftToRight, Some(language), &mut shaped);
                if let [form] = shaped.glyphs.as_slice()
                    && form.id.code != 0
                {
                    face_gid = form.id;
                }
            }
            let entry = self.entries.entry(font_stack.clone()).or_default();
            let source = if shaper.is_color_glyph(face_gid) {
                GlyphSource::Color(face_gid)
            } else {
                let Some(glyph) = shaper.rasterize_sdf_batch(&[face_gid]).pop() else {
                    return Source::Lacks { failed };
                };
                GlyphSource::Monochrome(self.monochrome.remember(Glyph { id: glyph_id, ..glyph }))
            };
            let cache = entry.local.get_or_insert_with(&stack.language, Default::default);
            cache.glyphs.insert(glyph_id, LocalGlyph { source, stand_in: false });
            return Source::Has { failed };
        }
        let entry = self.entries.entry(font_stack.clone()).or_default();
        // A face that failed may have the glyph: a later wait requests
        // its file again.
        if failed.is_empty() {
            entry.local.get_or_insert_with(&stack.language, Default::default).missing.insert(glyph_id);
        }
        Source::Lacks { failed }
    }

    /// The face glyph ID that `font_stack`'s font face of `font` maps `glyph_id`
    /// to: `Ok(None)` when the loaded face lacks it, or when the face's file
    /// failed to load during the wait that began at failure `since`, which
    /// adds the face's range to `failed`; `Err` with the face's range while
    /// it isn't loaded.
    fn face_source(
        &self,
        font_stack: &FontStack,
        font: GlyphFont,
        glyph_id: GlyphID,
        since: u64,
        failed: &mut Vec<GlyphRange>,
    ) -> Result<Option<GlyphID>, GlyphRange> {
        if let Some(shaper) = self.shapers.get(&font) {
            return Ok(glyph_id.char().and_then(|c| shaper.glyph_of(c)));
        }
        let range = glyph_range(GlyphID::with_type(0, font));
        match self.entries.get(font_stack).and_then(|entry| entry.ranges.get(&range)) {
            Some(RangeState::Loaded(_)) => Ok(None),
            Some(RangeState::Failed { at }) if *at > since => {
                failed.push(range);
                Ok(None)
            }
            _ => Err(range),
        }
    }

    /// Pin each physical bitmap through the batch, even if inserting another
    /// glyph evicts it from the LRU. All aliases share its atlas allocation.
    fn resolve_colors(&mut self, requests: Vec<ColorRequest>) -> ColorGlyphMap {
        let mut pinned = HashMap::default();
        let mut missing: VecMap<GlyphFont, Vec<(GlyphID, u8, PaletteIndices)>> = VecMap::new();
        for request in &requests {
            for scale in color_scales(request.mask) {
                let key = (request.face_id, scale, request.palette);
                pinned.entry(key).or_insert_with(|| {
                    let hit = self.color_glyphs.get(key);
                    if hit.is_none() {
                        missing.entry(request.face_id.font).or_default().push(key);
                    }
                    hit
                });
            }
        }
        for (font, keys) in missing {
            if let Some(shaper) = self.shapers.get(&font) {
                for (key, glyph) in keys.iter().copied().zip(shaper.rasterize_palette_batch(&keys)) {
                    let glyph = Arc::new(glyph);
                    self.color_glyphs.insert(key, Arc::clone(&glyph));
                    pinned.insert(key, Some(glyph));
                }
            }
        }
        let mut colors = ColorGlyphMap::new();
        for request in requests {
            for scale in color_scales(request.mask) {
                if let Some(Some(glyph)) = pinned.get(&(request.face_id, scale, request.palette)) {
                    colors.entry(request.stack).or_default().insert((request.id, scale), Arc::clone(glyph));
                }
            }
        }
        colors
    }

    /// Shapes each requested font-face and system-font text in one pass,
    /// returning any unloaded fallback font faces that must be fetched when a
    /// primary face produces `.notdef` glyphs.
    fn shape_requests(&mut self, requests: &ShapeRequests, demand: Demand, failed: &mut GlyphRanges) -> ShapeOutcome {
        if self.shape_cache.revision != self.shaping_revision {
            self.shape_cache.clear(self.shaping_revision);
        }
        let mut results = ShapeResults::new();
        let mut needed: Vec<(FontStack, GlyphRange)> = Vec::new();
        let mut waits = false;

        let map_language = self.language.clone();
        for (font_stack, font_types) in requests {
            for (key, strs) in font_types {
                let (font, orientation, ref language) = *key;
                let language = language.as_deref().or(map_language.as_deref());
                let mut resolved_texts: Vec<(&Vec<char>, Arc<ShapedText>)> = Vec::with_capacity(strs.len());
                if font == GlyphFont::SYSTEM {
                    for str_ in strs.keys() {
                        let shaped = if let Some(shaped) = self.shape_cache.get(font_stack, key, true, str_) {
                            Arc::clone(shaped)
                        } else {
                            let mut shaped = ShapedText::default();
                            if let Some(direction) = orientation.direction() {
                                self.shape_with_system_fonts(font_stack, str_, 0, direction, language, &mut shaped);
                            } else {
                                for run in visual_runs(str_) {
                                    self.shape_with_system_fonts(
                                        font_stack,
                                        &run.text,
                                        run.start,
                                        ShapeDirection::horizontal(run.rtl),
                                        language,
                                        &mut shaped,
                                    );
                                }
                            }
                            let shaped = Arc::new(shaped);
                            self.shape_cache.insert(font_stack, key, true, str_, Arc::clone(&shaped));
                            shaped
                        };
                        resolved_texts.push((str_, shaped));
                    }
                } else if let Some(shaper) = self.shapers.get(&font).cloned() {
                    let fallbacks = match demand.usage {
                        GlyphUse::Text => self.fallback_faces(font_stack, font),
                        // The sprite already selected a declared face for each character.
                        GlyphUse::Sprite => Vec::new(),
                    };
                    let has_fallbacks = !fallbacks.is_empty();
                    let mut missed_texts: Vec<&Vec<char>> = Vec::new();
                    let mut all_runs: Vec<(Vec<char>, usize, ShapeDirection)> = Vec::new();
                    let mut run_counts: Vec<usize> = Vec::new();
                    for str_ in strs.keys() {
                        if let Some(shaped) = self.shape_cache.get(font_stack, key, has_fallbacks, str_) {
                            resolved_texts.push((str_, Arc::clone(shaped)));
                        } else {
                            if let Some(direction) = orientation.direction() {
                                run_counts.push(1);
                                all_runs.push((str_.clone(), 0, direction));
                            } else {
                                let runs = visual_runs(str_);
                                run_counts.push(runs.len());
                                all_runs.extend(runs.into_iter().map(|BiDiRun { text, start, rtl }| {
                                    (text, start, ShapeDirection::horizontal(rtl))
                                }));
                            }
                            missed_texts.push(str_);
                        }
                    }
                    if !missed_texts.is_empty() {
                        let run_slices: Vec<(&[char], ShapeDirection)> =
                            all_runs.iter().map(|(text, _, direction)| (text.as_slice(), *direction)).collect();
                        if run_slices
                            .iter()
                            .any(|&(text, direction)| self.maybe_upgrade(font, &shaper, text, direction, language))
                        {
                            waits = true;
                            continue;
                        }
                        let mut batch_out = shaper.shape_batch(&run_slices, language).into_iter();
                        let mut run_iter = all_runs.iter();
                        for (str_, count) in missed_texts.into_iter().zip(run_counts) {
                            let mut combined = ShapedText::default();
                            let mut complete = true;
                            let mut cacheable = true;
                            for _ in 0..count {
                                let (Some((run_text, start, direction)), Some(mut part)) =
                                    (run_iter.next(), batch_out.next())
                                else {
                                    continue;
                                };
                                if has_fallbacks && part.has_missing_glyph() {
                                    complete &= self.resolve_run_fallbacks(
                                        font_stack,
                                        font,
                                        run_text,
                                        *start,
                                        *direction,
                                        language,
                                        &part,
                                        &fallbacks,
                                        demand.since,
                                        failed,
                                        &mut cacheable,
                                        &mut needed,
                                        &mut waits,
                                        &mut combined,
                                    );
                                } else {
                                    part.offset_clusters(*start);
                                    combined.glyphs.extend(part.glyphs);
                                }
                            }
                            if complete {
                                let shaped = Arc::new(combined);
                                if cacheable {
                                    self.shape_cache.insert(font_stack, key, has_fallbacks, str_, Arc::clone(&shaped));
                                }
                                if needed.is_empty() && !waits {
                                    resolved_texts.push((str_, shaped));
                                }
                            }
                        }
                    }
                } else {
                    let empty = Arc::new(ShapedText::default());
                    for str_ in strs.keys() {
                        let shaped = if let Some(shaped) = self.shape_cache.get(font_stack, key, false, str_) {
                            Arc::clone(shaped)
                        } else {
                            self.shape_cache.insert(font_stack, key, false, str_, Arc::clone(&empty));
                            Arc::clone(&empty)
                        };
                        resolved_texts.push((str_, shaped));
                    }
                }

                if needed.is_empty() && !waits {
                    let out = results.entry(font_stack.clone()).or_default().entry(key.clone()).or_default();
                    for (str_, shaped) in resolved_texts {
                        out.insert(str_.clone(), shaped);
                    }
                }
            }
        }

        if !needed.is_empty() || waits {
            sort::sort_by(&mut needed, Ord::cmp);
            needed.dedup();
            return ShapeOutcome::Needs { ranges: needed, waits };
        }
        ShapeOutcome::Ready(results)
    }

    /// Classifies and batch-rasterizes new glyphs produced by `shaping`,
    /// populating monochrome glyphs into `glyphs` and RGBA requests into
    /// `colors`.
    fn rasterize_shaped_glyphs(
        &mut self,
        shaping: &ShapeResults,
        requests: &ShapeRequests,
        glyphs: &mut GlyphMap,
        colors: &mut Vec<ColorRequest>,
    ) {
        let mut requested: VecMap<(u64, PaletteIndices), BTreeMap<GlyphID, u8>> = VecMap::new();
        for (font_stack, font_types) in requests {
            let hash = font_stack_hash(font_stack);
            let Some(stack_results) = shaping.get(font_stack) else { continue };
            for (key, strs) in font_types {
                let Some(shaped_map) = stack_results.get(key) else { continue };
                for (str_, demand) in strs {
                    let Some(shaped) = shaped_map.get(str_) else { continue };
                    for &(palette, scale_mask) in demand.requests() {
                        let ids = requested.entry((palette.stack(hash), palette)).or_default();
                        for glyph in &shaped.glyphs {
                            *ids.entry(glyph.id).or_default() |= scale_mask;
                        }
                    }
                }
            }
        }

        // Classify only new glyphs. On the web each batch crosses the JS
        // boundary once, independent of the number of labels.
        let mut missing: VecMap<GlyphFont, BTreeSet<GlyphID>> = VecMap::new();
        for ids in requested.values() {
            for &id in ids.keys() {
                if id.font != GlyphFont::FontPBF
                    && drawn(id)
                    && !self.face_glyphs.get(&id).is_some_and(GlyphSource::live)
                {
                    missing.entry(id.font).or_default().insert(id);
                }
            }
        }
        for (font, ids) in missing {
            if let Some(shaper) = self.shapers.get(&font) {
                let mut ids: Vec<_> = ids.into_iter().collect();
                for id in shaper.color_glyphs(&ids) {
                    self.face_glyphs.insert(id, GlyphSource::Color(id));
                }
                ids.retain(|id| !matches!(self.face_glyphs.get(id), Some(GlyphSource::Color(_))));
                for glyph in shaper.rasterize_sdf_batch(&ids) {
                    self.face_glyphs.insert(glyph.id, GlyphSource::Monochrome(self.monochrome.remember(glyph)));
                }
            }
        }
        for ((stack, palette), ids) in requested {
            let mono = glyphs.entry(stack).or_default();
            for (id, mask) in ids {
                match self.face_glyphs.get(&id) {
                    Some(GlyphSource::Color(face_id)) => {
                        colors.push(ColorRequest { stack, id, face_id: *face_id, mask, palette });
                    }
                    glyph => {
                        mono.entry(id).or_insert_with(|| glyph?.bitmap(&mut self.monochrome));
                    }
                }
            }
        }
    }

    /// Shapes `text` with the device's fonts in `direction`, a piece at a
    /// time: each piece the clusters that one face was chosen for. A cluster
    /// that no face draws, or whose face doesn't load, is left out.
    fn shape_with_system_fonts(
        &self,
        font_stack: &FontStack,
        text: &[char],
        cluster_offset: usize,
        direction: ShapeDirection,
        language: Option<&str>,
        shaped: &mut ShapedText,
    ) {
        let device = self.entries.get(font_stack).map(|entry| &entry.device);
        let mut pieces: Vec<(GlyphFont, std::ops::Range<usize>)> = Vec::new();
        let mut offset = 0usize;
        for cluster in clusters(text) {
            let start = offset;
            offset += cluster.len();
            if let Some(DeviceFont::Chosen(Some(font))) = device.and_then(|d| d.get(cluster)).copied() {
                push_piece(&mut pieces, font, start..offset);
            }
        }
        self.shape_pieces(text, cluster_offset, direction, language, pieces, shaped);
    }

    /// Shapes contiguous `(font, range)` slices of `text` in `direction`,
    /// reversing piece order for RTL and shifting glyph cluster indices by
    /// `cluster_offset + range.start`.
    fn shape_pieces(
        &self,
        text: &[char],
        cluster_offset: usize,
        direction: ShapeDirection,
        language: Option<&str>,
        mut pieces: Vec<(GlyphFont, std::ops::Range<usize>)>,
        out: &mut ShapedText,
    ) {
        if direction == ShapeDirection::RightToLeft {
            pieces.reverse();
        }
        for (font, range) in pieces {
            if let Some(shaper) = self.shapers.get(&font) {
                let before = out.glyphs.len();
                shaper.shape(&text[range.clone()], direction, language, out);
                let shift = (cluster_offset + range.start).min(usize::from(u16::MAX)) as u16;
                if shift > 0 {
                    for glyph in &mut out.glyphs[before..] {
                        glyph.cluster = glyph.cluster.saturating_add(shift);
                    }
                }
            }
        }
    }

    /// Fallback font faces in `font_stack`'s priority order after `primary`.
    fn fallback_faces(&self, font_stack: &FontStack, primary: GlyphFont) -> Vec<GlyphFont> {
        let Some(faces) = self.font_faces.as_deref() else {
            return Vec::new();
        };
        if faces.len() <= 1 {
            return Vec::new();
        }
        let named =
            font_stack.iter().flat_map(|name| faces.iter().filter(move |face| !name.is_empty() && face.name == *name));
        let fallbacks = faces.iter().filter(|face| face.name.is_empty());
        let mut seen = false;
        let mut out = Vec::new();
        for face in named.chain(fallbacks) {
            if face.font == primary {
                seen = true;
                continue;
            }
            if seen && !out.contains(&face.font) {
                out.push(face.font);
            }
        }
        out
    }

    /// Whether `font`'s declared `unicode-range` covers every base and mark in
    /// `cluster`.
    fn face_covers_cluster(&self, font: GlyphFont, cluster: &[char]) -> bool {
        if font == GlyphFont::SYSTEM {
            return true;
        }
        let Some(face) = self.face(font) else {
            return false;
        };
        cluster.iter().all(|&c| i18n::is_variation_selector(c) || mln_style::font_face::ranges_cover(&face.ranges, c))
    }

    /// Resolves whole-cluster fallbacks for a run whose primary shaping had
    /// `.notdef` glyphs. Queues any unloaded fallback font ranges into
    /// `needed` (or sets `*waits = true`) and returns `false` if shaping must
    /// wait for them; otherwise appends the shaped pieces to `out` and returns
    /// `true`.
    #[expect(clippy::too_many_arguments, reason = "internal helper threading run context")]
    fn resolve_run_fallbacks(
        &mut self,
        font_stack: &FontStack,
        primary: GlyphFont,
        text: &[char],
        cluster_offset: usize,
        direction: ShapeDirection,
        language: Option<&str>,
        primary_shaped: &ShapedText,
        fallbacks: &[GlyphFont],
        since: u64,
        failed: &mut GlyphRanges,
        cacheable: &mut bool,
        needed: &mut Vec<(FontStack, GlyphRange)>,
        waits: &mut bool,
        out: &mut ShapedText,
    ) -> bool {
        let mut pieces: Vec<(GlyphFont, std::ops::Range<usize>)> = Vec::new();
        let mut pending = false;

        for (range, missing) in cluster_slices(text, primary_shaped) {
            let mut chosen = primary;
            if missing {
                let cluster = &text[range.clone()];
                for &fb in fallbacks {
                    let candidate = if fb == GlyphFont::SYSTEM {
                        match self.device_font(font_stack, cluster) {
                            DeviceFont::Asked => {
                                *waits = true;
                                pending = true;
                                break;
                            }
                            DeviceFont::Chosen(Some(dev_font)) => dev_font,
                            DeviceFont::Chosen(None) => continue,
                        }
                    } else if self.face_covers_cluster(fb, cluster) {
                        fb
                    } else {
                        continue;
                    };

                    if let Some(fb_shaper) = self.shapers.get(&candidate).cloned() {
                        if self.maybe_upgrade(candidate, &fb_shaper, cluster, direction, language) {
                            *waits = true;
                            pending = true;
                            break;
                        }
                        let mut trial = ShapedText::default();
                        fb_shaper.shape(cluster, direction, language, &mut trial);
                        if !trial.is_empty() && !trial.has_missing_glyph() {
                            chosen = candidate;
                            break;
                        }
                        continue;
                    }

                    let fb_range = glyph_range(GlyphID::with_type(0, candidate));
                    match self.entries.get_mut(font_stack).and_then(|entry| entry.ranges.get_mut(&fb_range)) {
                        Some(RangeState::Loaded(_)) => {}
                        Some(RangeState::Failed { at }) if *at > since => {
                            failed.insert((font_stack.clone(), fb_range));
                            *cacheable = false;
                        }
                        Some(RangeState::Loading { required, .. }) => {
                            // Fallbacks only run for text shaping, never sprites.
                            *required = true;
                            *waits = true;
                            pending = true;
                            break;
                        }
                        _ => {
                            needed.push((font_stack.clone(), fb_range));
                            pending = true;
                            break;
                        }
                    }
                }
            }
            if !pending {
                push_piece(&mut pieces, chosen, range);
            }
        }
        if pending {
            return false;
        }
        self.shape_pieces(text, cluster_offset, direction, language, pieces, out);
        true
    }

    /// `cluster`'s device font for `font_stack`: `Chosen(None)` without a
    /// chooser; `Asked` while it is being chosen, which asks the chooser
    /// about it at the end of the resolve the first time.
    fn device_font(&mut self, font_stack: &FontStack, cluster: &[char]) -> DeviceFont {
        if self.local.chooser.is_none() {
            return DeviceFont::Chosen(None);
        }
        let entry = self.entries.entry(font_stack.clone()).or_default();
        if let Some(&state) = entry.device.get(cluster) {
            return state;
        }
        entry.device.insert(cluster.to_vec(), DeviceFont::Asked);
        self.asks.get_or_insert_with(font_stack, Vec::new).push(cluster.to_vec());
        DeviceFont::Asked
    }

    /// Has the chooser choose the device fonts of the clusters asked about
    /// since the last call, one task per font stack on `choices`, each of
    /// which sends its answer to `inbox`.
    fn ask_device_fonts(&mut self, inbox: &InboxSender) {
        let Some(chooser) = &self.local.chooser else { return };
        for (font_stack, clusters) in std::mem::take(&mut self.asks) {
            let (chooser, inbox) = (Arc::clone(chooser), inbox.clone());
            self.choices.spawn(move || {
                let faces = clusters.into_iter().map(|cluster| {
                    let face = chooser.choose(&font_stack, &cluster);
                    (cluster, face)
                });
                let faces = faces.collect();
                inbox.send(TileEvent::DeviceFonts { font_stack, faces });
            });
        }
    }

    /// Loads `range` of `font_stack` from `data`, the font file its face
    /// holds, without a request.
    fn load_held(&mut self, font_stack: &FontStack, range: GlyphRange, data: FontData) {
        self.requests += 1;
        let id = self.requests;
        let retry = self.has_failed(font_stack, range);
        self.set_range(font_stack, range, RangeState::Loading { id, request: None, retry, required: true });
        self.events.push(RendererEvent::GlyphsRequested { font_stack: font_stack.clone(), range });
        self.process_data(Ok(Some(GlyphData::Font(data))), font_stack, range, id);
    }

    fn request_range(
        &mut self,
        font_stack: &FontStack,
        range: GlyphRange,
        file_source: &Arc<dyn FileSource>,
        inbox: &InboxSender,
        required: bool,
    ) {
        self.requests += 1;
        let id = self.requests;
        let resource = if range.font == GlyphFont::FontPBF {
            Resource::glyphs(&self.glyph_url, font_stack, (range.first, range.second))
        } else {
            let url = self.face(range.font).map_or_default(|face| face.url.as_str());
            if url.is_empty() {
                // The request of an empty URL fails, as the glyphs do.
                tracing::error!(target: log_target::STYLE, font_face = range.font.id(), "A font face has no URL");
            }
            Resource::font_face(url)
        };

        self.events.push(RendererEvent::GlyphsRequested { font_stack: font_stack.clone(), range });

        let inbox = inbox.clone();
        let callback_font_stack = font_stack.clone();
        let pbf_pool = (range.font == GlyphFont::FontPBF).then(|| (self.pool.clone(), Arc::clone(&self.glyph_cache)));
        let mut font_pool = (range.font != GlyphFont::FontPBF && self.engine.supports_background_load()).then(|| {
            let options = self.load_options(range.font);
            (self.pool.clone(), Arc::clone(&self.engine), options)
        });
        // Only the first answer applies: the range is no longer loading once
        // it has one. A revalidation's not-modified isn't an answer.
        let mut answered = false;
        let (req, responder) = Request::new(move |response: Response| {
            if response.is_not_modified() || std::mem::replace(&mut answered, true) {
                return;
            }
            let font_stack = callback_font_stack.clone();
            let inbox = inbox.clone();
            match (font_data(response), &pbf_pool, font_pool.take()) {
                (Ok(Some(data)), Some((pool, cache)), _) => {
                    let cache = Arc::clone(cache);
                    pool.spawn(move || {
                        let result = parse_glyphs(range, &data, &cache);
                        inbox.send(TileEvent::Glyphs { font_stack, range, id, result });
                    });
                }
                (Ok(Some(data)), _, Some((pool, engine, options))) => {
                    pool.spawn(move || {
                        let shaper = engine.load_background_with_options(range.font, data, &options);
                        inbox.send(TileEvent::Glyphs {
                            font_stack,
                            range,
                            id,
                            result: Ok(Some(GlyphData::Shaper(shaper))),
                        });
                    });
                }
                (result, _, _) => {
                    let result = result.map(|data| data.map(GlyphData::Font));
                    inbox.send(TileEvent::Glyphs { font_stack, range, id, result });
                }
            }
        });
        let retry = self.has_failed(font_stack, range);
        file_source.load(&resource, responder);
        self.set_range(font_stack, range, RangeState::Loading { id, request: Some(req), retry, required });
    }

    /// Whether `font_stack`'s `range` failed to load, or is loading again
    /// after it did.
    fn has_failed(&self, font_stack: &FontStack, range: GlyphRange) -> bool {
        let state = self.entries.get(font_stack).and_then(|entry| entry.ranges.get(&range));
        matches!(state, Some(RangeState::Failed { .. } | RangeState::Loading { retry: true, .. }))
    }

    fn set_range(&mut self, font_stack: &FontStack, range: GlyphRange, state: RangeState) {
        self.entries.entry(font_stack.clone()).or_default().ranges.insert(range, state);
    }

    /// Takes in the answer to request `id`, the glyphs of `range` of
    /// `font_stack` or the error that failed it.
    fn process_data(&mut self, result: GlyphResult, font_stack: &FontStack, range: GlyphRange, id: u64) {
        let (data, error) = match result {
            Ok(data) => (data, None),
            Err(error) => (None, Some(error)),
        };
        let mut range_glyphs = None;
        match data {
            Some(GlyphData::Glyphs(glyphs)) => range_glyphs = Some(glyphs),
            Some(GlyphData::Font(data)) => {
                if self.engine.supports_async_load() {
                    self.start_async_load(font_stack, range, id, data);
                    return;
                }
                let shaper = (!self.shapers.contains_key(&range.font))
                    .then(|| self.engine.load_with_options(range.font, data, &self.load_options(range.font)))
                    .flatten()
                    .map(Arc::<dyn FontFaceShaper>::from);
                self.finish_font_loaded(font_stack, range, shaper);
                return;
            }
            Some(GlyphData::Shaper(shaper)) => {
                let shaper = shaper.map(|s| -> Arc<dyn FontFaceShaper> { s });
                self.finish_font_loaded(font_stack, range, shaper);
                return;
            }
            None => {}
        }

        self.revision += 1;
        if range.font != GlyphFont::FontPBF {
            self.shaping_revision += 1;
        }
        if let Some(error) = error {
            let required = matches!(
                self.entries.get(font_stack).and_then(|entry| entry.ranges.get(&range)),
                Some(RangeState::Loading { required: true, .. })
            );
            self.failures += 1;
            self.set_range(font_stack, range, RangeState::Failed { at: self.failures });
            let range_name = if range.font == GlyphFont::FontPBF {
                format!("{}-{}", range.first, range.second)
            } else {
                format!("{} (font file)", range.font.id())
            };
            tracing::error!(
                target: log_target::STYLE,
                range = range_name,
                font_stack = crate::text::font_stack::font_stack_to_string(font_stack),
                error = %error,
                "Failed to load a glyph range"
            );
            self.events.push(RendererEvent::GlyphsError {
                font_stack: font_stack.clone(),
                range,
                error: error.clone(),
            });
            if required {
                self.events.push(RendererEvent::ResourceError(error));
            }
        } else {
            if range.font == GlyphFont::FontPBF {
                if self.has_failed(font_stack, range) {
                    self.recovered.insert((font_stack.clone(), range));
                    if let Some(entry) = self.entries.get_mut(font_stack) {
                        entry.clear_stand_ins();
                    }
                }
            } else {
                // Shared font faces satisfy every stack that previously failed
                // to load `range`, so report recovery and clear stand-ins for
                // all affected stacks.
                for (stack, entry) in &mut self.entries {
                    let failed_before = matches!(
                        entry.ranges.get(&range),
                        Some(RangeState::Failed { .. } | RangeState::Loading { retry: true, .. })
                    );
                    if failed_before {
                        self.recovered.insert((stack.clone(), range));
                        entry.clear_stand_ins();
                        if stack != font_stack {
                            entry.ranges.insert(range, RangeState::Loaded(None));
                        }
                    }
                }
            }
            self.set_range(font_stack, range, RangeState::Loaded(range_glyphs));
            self.events.push(RendererEvent::GlyphsLoaded { font_stack: font_stack.clone(), range });
        }
    }

    /// Completes a font-face load whose shaper was opened off the render
    /// thread or asynchronously.
    fn finish_font_loaded(
        &mut self,
        font_stack: &FontStack,
        range: GlyphRange,
        shaper: Option<Arc<dyn FontFaceShaper>>,
    ) {
        if let Some(shaper) = shaper {
            self.shapers.insert(range.font, shaper);
        }
        self.revision += 1;
        self.shaping_revision += 1;
        for (stack, entry) in &mut self.entries {
            let failed_before = matches!(
                entry.ranges.get(&range),
                Some(RangeState::Failed { .. } | RangeState::Loading { retry: true, .. })
            );
            if failed_before {
                self.recovered.insert((stack.clone(), range));
                entry.clear_stand_ins();
                if stack != font_stack {
                    entry.ranges.insert(range, RangeState::Loaded(None));
                }
            }
        }
        self.set_range(font_stack, range, RangeState::Loaded(None));
        self.events.push(RendererEvent::GlyphsLoaded { font_stack: font_stack.clone(), range });
    }

    /// Starts an async per-face load for `range`, delivering the result in a
    /// future [`update`](Self::update).
    fn start_async_load(&mut self, font_stack: &FontStack, range: GlyphRange, id: u64, data: FontData) {
        let options = self.load_options(range.font);
        let pending = Rc::clone(&self.pending_shapers);
        let wake = Arc::clone(&self.wake);
        let epoch = self.style_epoch;
        let font_stack = font_stack.clone();
        self.engine.load_async(
            range.font,
            data,
            options,
            Box::new(move |shaper| {
                let mut queue = pending.take();
                queue.push(PendingShaper::Loaded { epoch, font_stack, range, id, shaper });
                pending.set(queue);
                wake();
            }),
        );
    }

    /// If `shaper` needs a fuller shaper for `(text, direction, language)` and
    /// hasn't already failed to upgrade, triggers an async upgrade (once per
    /// face) and returns `true` so the caller waits non-blockingly.
    fn maybe_upgrade(
        &mut self,
        font: GlyphFont,
        shaper: &Arc<dyn FontFaceShaper>,
        text: &[char],
        direction: ShapeDirection,
        language: Option<&str>,
    ) -> bool {
        if self.upgrade_failed.contains(&font) || !shaper.needs_upgrade(text, direction, language) {
            return false;
        }
        if self.upgrading_faces.insert(font) {
            let pending = Rc::clone(&self.pending_shapers);
            let wake = Arc::clone(&self.wake);
            let epoch = self.style_epoch;
            shaper.upgrade_async(Box::new(move |upgraded| {
                let mut queue = pending.take();
                queue.push(PendingShaper::Upgraded { epoch, font, shaper: upgraded });
                pending.set(queue);
                wake();
            }));
        }
        true
    }

    /// Drops the glyphs and pending requests of the font stacks not in
    /// `keep`. A tile still waiting for them requests them again.
    pub(crate) fn evict(&mut self, keep: &VecSet<FontStack>) {
        let before = self.entries.len();
        self.entries.retain(|font_stack, _| keep.contains(font_stack));
        if self.entries.len() != before {
            self.monochrome.retain(|_, glyph| Arc::weak_count(glyph) > 0);
            self.revision += 1;
            self.shaping_revision += 1;
        }
    }

    /// Shapes text from font files and rasterizes local glyphs in `language`,
    /// a BCP 47 tag, from now on: `None` for the fonts' default forms.
    pub(crate) fn set_language(&mut self, language: Option<&str>) -> bool {
        if self.language.as_deref() == language {
            return false;
        }
        self.language = language.map(Arc::from);
        self.revision += 1;
        self.shaping_revision += 1;
        self.shape_cache.clear(self.shaping_revision);
        for entry in self.entries.values_mut() {
            entry.local.remove(&None);
        }
        true
    }

    /// Sets the style's font faces. What the store resolved with other faces
    /// goes ([`forget_resolved`](Self::forget_resolved)), with the faces it
    /// loaded but the device's; equal faces, as a style that loads again has,
    /// change nothing.
    pub(crate) fn set_font_faces(&mut self, faces: Option<Arc<FontFaces>>) -> bool {
        let changed = !same_font_faces(self.font_faces.as_ref(), faces.as_ref());
        if changed {
            // A style's face types can be other faces' in the next style.
            let device_faces = &self.device_faces;
            let is_device = |font: GlyphFont| device_faces.iter().any(|face| face.font == font);
            self.style_epoch += 1;
            self.pending_shapers.take();
            self.upgrading_faces.clear();
            self.upgrade_failed.clear();
            self.shapers.retain(|font, _| is_device(*font));
            self.face_glyphs.retain(|id, _| is_device(id.font));
            self.color_glyphs.retain(|(id, _, _), _| is_device(id.font));
            self.forget_resolved();
        }
        self.font_faces = faces;
        changed
    }

    pub(crate) fn named_face(&self, name: &str, c: char) -> Option<GlyphFont> {
        if name.is_empty() {
            return None;
        }
        self.font_faces
            .as_ref()?
            .iter()
            .find(|face| face.name == name && mln_style::font_face::ranges_cover(&face.ranges, c))
            .map(|face| face.font)
    }

    fn load_options(&self, font: GlyphFont) -> FontFaceLoadOptions {
        self.face(font).map_or_default(|face| face.options.clone())
    }

    /// The style's or app's face of `font`, else the device's.
    fn face(&self, font: GlyphFont) -> Option<&FontFace> {
        if font == GlyphFont::FontPBF {
            return None;
        }
        let faces = self.font_faces.iter().flat_map(|faces| faces.iter());
        faces.chain(&self.device_faces).find(|face| face.font == font)
    }
}

/// Appends `(font, range)` to `pieces`, merging with the preceding piece when
/// it uses the same font and ends at `range.start`.
fn push_piece(pieces: &mut Vec<(GlyphFont, std::ops::Range<usize>)>, font: GlyphFont, range: std::ops::Range<usize>) {
    match pieces.last_mut() {
        Some((last_font, last_range)) if *last_font == font && last_range.end == range.start => {
            last_range.end = range.end;
        }
        _ => pieces.push((font, range)),
    }
}

/// Partitions `text` into logical cluster ranges based on `shaped`'s cluster
/// indices, pairing each range with whether `shaped` produced a `.notdef` glyph
/// in that cluster. Any cluster beginning with a combining mark or variation
/// selector is merged with the preceding cluster so base and mark always fall
/// back together.
fn cluster_slices(text: &[char], shaped: &ShapedText) -> Vec<(std::ops::Range<usize>, bool)> {
    if text.is_empty() {
        return Vec::new();
    }
    let mut starts: Vec<usize> =
        shaped.glyphs.iter().map(|g| usize::from(g.cluster).min(text.len().saturating_sub(1))).collect();
    starts.push(0);
    starts.sort_unstable();
    starts.dedup();

    let mut missing_at = vec![false; starts.len()];
    for g in &shaped.glyphs {
        if g.id.code == 0 {
            let c = usize::from(g.cluster).min(text.len().saturating_sub(1));
            if let Ok(idx) = starts.binary_search(&c) {
                missing_at[idx] = true;
            }
        }
    }

    let mut slices: Vec<(std::ops::Range<usize>, bool)> = Vec::with_capacity(starts.len());
    for (i, &start) in starts.iter().enumerate() {
        let end = starts.get(i + 1).copied().unwrap_or(text.len());
        if start >= end {
            continue;
        }
        let missing = missing_at[i];
        if let Some((prev_range, prev_missing)) = slices.last_mut()
            && (i18n::extends_previous(text[start]) || i18n::is_variation_selector(text[start]))
        {
            prev_range.end = end;
            *prev_missing |= missing;
        } else {
            slices.push((start..end, missing));
        }
    }
    slices
}

/// `text`'s clusters, which one font draws: each character with the marks
/// and joiners after it (`i18n::extends_previous`).
fn clusters(text: &[char]) -> impl Iterator<Item = &[char]> {
    text.chunk_by(|_, &next| i18n::extends_previous(next))
}

/// What `response`, which isn't a not-modified one, brought: `None` when it
/// had no content.
fn font_data(response: Response) -> Result<Option<FontData>, Error> {
    match response.body {
        ResponseBody::Error(error) => Err(Error::failed(error.message)),
        ResponseBody::Data(data) => Ok(Some(FontData::from(data))),
        ResponseBody::NoContent | ResponseBody::AbsentTile | ResponseBody::NotModified => Ok(None),
    }
}

/// The glyphs of `range`'s glyph PBF `data`, interned in `cache`.
fn parse_glyphs(range: GlyphRange, data: &FontData, cache: &GlyphCache) -> GlyphResult {
    let glyphs = parse_glyph_pbf(range, data.as_bytes()).map_err(|error| Error::failed(error.to_string()))?;
    Ok(Some(GlyphData::Glyphs(cache.intern_range(glyphs))))
}

/// Whether `glyph_id` is a glyph a layout draws: a font face's glyph 0 only
/// marks its font file as a dependency.
fn drawn(glyph_id: GlyphID) -> bool {
    glyph_id.code != 0 || glyph_id.font == GlyphFont::FontPBF
}

/// What a source of a PBF glyph has of it.
enum Source {
    /// The glyph, now in the store: `failed` holds the ranges of the
    /// sources before it that failed during the wait.
    Has { failed: Vec<GlyphRange> },
    /// Not the glyph: `failed` holds the ranges that would have had it
    /// and failed during the wait.
    Lacks { failed: Vec<GlyphRange> },
    /// Deferred to the local glyph rasterizer once no requests are pending.
    Rasterize { failed: Vec<GlyphRange>, fallback_to_pbf: bool },
    /// The range it waits for.
    Needs(GlyphRange),
    /// Its device font is being chosen.
    Waits,
}

#[cfg(test)]
#[path = "glyph_store_test.rs"]
mod tests;
