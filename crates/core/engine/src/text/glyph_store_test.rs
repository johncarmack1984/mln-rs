// The fixture drives a glyph store as the tile store's update does: it keeps
// the waits of its tiles, takes in what arrives in its inbox, and asks the
// store again whenever the store wakes it.

#![expect(clippy::disallowed_types, reason = "single-threaded test harness")]

use std::cell::{RefCell, RefMut};
use std::collections::{BTreeMap, VecDeque};
use std::rc::{Rc, Weak};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::thread::ThreadId;

use mln_style::bitmap::AlphaImage;
use mln_style::collections::{VecMap, VecSet};
use mln_style::i18n;
use mln_style::size::Size;
use parking_lot::Mutex;
use rstest::rstest;

use super::{GlyphStore, GlyphUse, GlyphWait, ResolvedGlyphs};
use crate::exec::pool::{Pool, TaskGroup};
use crate::exec::queue::Queue;
use crate::render::events::RendererEvent;
use crate::storage::response::{Reason, ResourceError};
use crate::storage::stub_file_source::{ResponseType, StubFileSource};
use crate::storage::{FileSource, Kind, Resource, Response};
use crate::text::font_face_engine::{FontFaceEngine, FontFaceLoadOptions, FontFaceShaper, ShaperCallback};
use crate::text::font_stack::FontStack;
use crate::text::glyph::{
    FontData, FontFace, Glyph, GlyphDependencies, GlyphFont, GlyphID, GlyphMetrics, GlyphPaint, GlyphRange,
    PaletteIndices, ShapeKey, TextOrientation, face_type, glyph_range,
};
use crate::text::glyph_cache::GlyphCache;
use crate::text::local_fonts::{FontChooser, LocalGlyphRasterizer, LocalGlyphs};
use crate::text::tagged_string::{font_stack_hash, glyph_stack_hash};
use crate::text::tiny_sdf::transform_raster_to_sdf;
use crate::text::{GlyphAdjust, GlyphFlags, ShapeDirection, ShapedGlyph, ShapedText};
use crate::tile_store::inbox::{Inbox, TileEvent};

/// A glyph PBF of range 0–255, with 'a', 'å', ' ', 'E' and others.
const GLYPHS: &str = "test/fixtures/resources/glyphs.pbf";
/// A glyph PBF of range 0–255 with 'E' and without 'A'.
const FAKE_GLYPHS: &str = "test/fixtures/resources/fake_glyphs-0-255.pbf";
/// A glyph PBF of the range of '々' and 'テ'.
const CJK_GLYPHS: &str = "test/fixtures/resources/glyphs-12244-12543.pbf";

/// The local fonts' glyph, whatever glyph they are asked for: a 24×24
/// square of coverage on a 30×30 raster.
fn stub_glyph(glyph_id: GlyphID) -> Glyph {
    let coverage: Vec<u8> = (0..30 * 30)
        .map(|i| if (3..27).contains(&(i % 30)) && (3..27).contains(&(i / 30)) { 255 } else { 0 })
        .collect();
    Glyph {
        id: glyph_id,
        metrics: GlyphMetrics { width: 24, height: 24, left: 0.0, top: -8.0, advance: 24, ..Default::default() },
        bitmap: crate::text::glyph::GlyphBitmap::Alpha(AlphaImage::from_slice(Size::new(30, 30), &coverage).unwrap()),
    }
}

/// Local fonts with the glyphs of CJK characters
/// (`i18n::allows_fixed_width_glyph_generation`).
struct CjkRasterizer;

impl LocalGlyphRasterizer for CjkRasterizer {
    fn rasterize_glyph(&self, _font_stack: &FontStack, glyph_id: GlyphID, _language: Option<&str>) -> Option<Glyph> {
        glyph_id.char().is_some_and(i18n::allows_fixed_width_glyph_generation).then(|| stub_glyph(glyph_id))
    }
}

/// Local fonts with one glyph, katakana テ.
struct KatakanaRasterizer;

impl LocalGlyphRasterizer for KatakanaRasterizer {
    fn rasterize_glyph(&self, _font_stack: &FontStack, glyph_id: GlyphID, _language: Option<&str>) -> Option<Glyph> {
        (glyph_id.code == 'テ' as u16).then(|| stub_glyph(glyph_id))
    }
}

/// Local fonts with every glyph, with an advance of `advance`, drawn at
/// twice the resolution if `double_resolution`.
struct EveryRasterizer {
    advance: u32,
    double_resolution: bool,
}

impl LocalGlyphRasterizer for EveryRasterizer {
    fn rasterize_glyph(&self, _font_stack: &FontStack, glyph_id: GlyphID, _language: Option<&str>) -> Option<Glyph> {
        let glyph = stub_glyph(glyph_id);
        let metrics = GlyphMetrics {
            advance: self.advance,
            texture_scale: if self.double_resolution { [2.0, 2.0] } else { [1.0, 1.0] },
            ..glyph.metrics
        };
        Some(Glyph { metrics, ..glyph })
    }
}

/// Local fonts that draw every glyph as the stub's.
fn every_glyph() -> EveryRasterizer {
    EveryRasterizer { advance: 24, double_resolution: false }
}

/// Local fonts that draw every glyph wider than any other source's, so that
/// a test tells their glyphs apart.
fn wide_glyphs() -> EveryRasterizer {
    EveryRasterizer { advance: 99, double_resolution: false }
}

/// Local glyphs from `rasterizer`, CJK first, without device fonts, as in
/// the browser.
fn local(rasterizer: impl LocalGlyphRasterizer + 'static) -> LocalGlyphs {
    LocalGlyphs { ideographs: true, chooser: None, rasterizer: Some(Arc::new(rasterizer)) }
}

/// The device's fonts as faces whose files hold their names: `fonts` names
/// the font of each character, if one draws it, and a cluster takes its first
/// character's unless `clusters` names one for the whole cluster. Records the
/// first character of each cluster it is asked about, and the thread that
/// asked.
struct DeviceFonts {
    fonts: fn(char) -> Option<&'static str>,
    clusters: fn(&[char]) -> Option<&'static str>,
    weight: u16,
    italic: bool,
    asked: Mutex<Vec<(char, ThreadId)>>,
}

impl DeviceFonts {
    fn new(fonts: fn(char) -> Option<&'static str>) -> Arc<DeviceFonts> {
        Arc::new(DeviceFonts { fonts, clusters: |_| None, weight: 400, italic: false, asked: Mutex::default() })
    }

    /// The characters asked about, in order.
    fn asked(&self) -> Vec<char> {
        self.asked.lock().iter().map(|(c, _)| *c).collect()
    }
}

impl FontChooser for DeviceFonts {
    fn choose(&self, _font_stack: &FontStack, cluster: &[char]) -> Option<FontFace> {
        self.asked.lock().push((cluster[0], std::thread::current().id()));
        let font = (self.clusters)(cluster).or_else(|| (self.fonts)(cluster[0]))?;
        Some(FontFace::device(font, self.weight, self.italic, FontData::from(font.as_bytes().to_vec())))
    }
}

/// Local glyphs from `fonts`, CJK first.
fn device(fonts: &Arc<DeviceFonts>) -> LocalGlyphs {
    LocalGlyphs { ideographs: true, chooser: Some(Arc::<DeviceFonts>::clone(fonts)), rasterizer: None }
}

/// A glyph store, the waits it hasn't answered, and what it reported and
/// answered.
struct Store {
    glyphs: RefCell<GlyphStore>,
    /// Where the responses arrive.
    inbox: Inbox,
    /// Where it requests from: `None` once a test takes it away.
    file_source: RefCell<Option<Arc<dyn FileSource>>>,
    waits: RefCell<Vec<(GlyphDependencies, GlyphWait)>>,
    events: RefCell<Vec<RendererEvent>>,
    answers: RefCell<VecDeque<ResolvedGlyphs>>,
}

impl Store {
    /// Keeps what the store reported since the last call.
    fn report(&self) {
        let events = self.glyphs.borrow_mut().take_events();
        self.events.borrow_mut().extend(events);
    }

    /// Takes in the responses and device fonts that arrived.
    fn take_responses(&self) {
        while let Some(event) = self.inbox.next() {
            match event {
                TileEvent::Glyphs { font_stack, range, id, result } => {
                    self.glyphs.borrow_mut().take_response(&font_stack, range, id, result);
                }
                TileEvent::DeviceFonts { font_stack, faces } => {
                    self.glyphs.borrow_mut().take_device_fonts(&font_stack, faces);
                }
                _ => {}
            }
        }
        self.report();
    }

    /// Answers the waits the store can answer now.
    fn answer(&self) {
        let waits = std::mem::take(&mut *self.waits.borrow_mut());
        let file_source = self.file_source.borrow().clone();
        for (dependencies, mut wait) in waits {
            let resolved = self.glyphs.borrow_mut().resolve(
                &dependencies,
                &mut wait,
                file_source.as_ref(),
                self.inbox.sender(),
                GlyphUse::Text,
            );
            match resolved {
                Some(resolved) => self.answers.borrow_mut().push_back(resolved),
                None => self.waits.borrow_mut().push((dependencies, wait)),
            }
        }
        self.report();
    }
}

struct Fixture {
    /// Runs the store's wakes and the asynchronous file source's responses.
    run_loop: Queue<Weak<Store>>,
    file_source: Arc<StubFileSource>,
    store: Rc<Store>,
}

impl Fixture {
    fn new(local: LocalGlyphs, response_type: ResponseType) -> Self {
        Self::with_all(local, response_type, Arc::default(), crate::text::font_face_engine::default_engine())
    }

    fn with_all(
        local: LocalGlyphs,
        response_type: ResponseType,
        glyph_cache: Arc<GlyphCache>,
        engine: Arc<dyn FontFaceEngine>,
    ) -> Self {
        let run_loop = Queue::new();
        let file_source = StubFileSource::on_queue(&run_loop, response_type);
        // The wakes before the task runs share it.
        let (woken, queue) = (Arc::new(AtomicBool::new(false)), run_loop.downgrade());
        let wake: Arc<dyn Fn() + Send + Sync> = Arc::new(move || {
            if woken.swap(true, Ordering::SeqCst) {
                return;
            }
            let woken = Arc::clone(&woken);
            if let Some(queue) = queue.upgrade() {
                queue.post(move |store: &mut Weak<Store>| {
                    woken.store(false, Ordering::SeqCst);
                    if let Some(store) = store.upgrade() {
                        store.take_responses();
                        store.glyphs.borrow_mut().update();
                        store.report();
                        store.answer();
                    }
                });
            }
        });
        let pool = TaskGroup::new(&Pool::new(4));
        let glyphs = GlyphStore::new(local, glyph_cache, pool, engine, Arc::clone(&wake));
        let source: Arc<dyn FileSource> = Arc::<StubFileSource>::clone(&file_source);
        let store = Rc::new(Store {
            glyphs: RefCell::new(glyphs),
            inbox: Inbox::new(wake),
            file_source: RefCell::new(Some(source)),
            waits: RefCell::default(),
            events: RefCell::default(),
            answers: RefCell::default(),
        });
        Fixture { run_loop, file_source, store }
    }

    fn glyphs(&self) -> RefMut<'_, GlyphStore> {
        self.store.glyphs.borrow_mut()
    }

    /// Serves every glyph request with `responder`.
    fn respond(&self, responder: impl Fn(&Resource) -> Option<Response> + Send + Sync + 'static) {
        self.file_source.set_response(Kind::Glyphs, responder);
    }

    /// A tile's wait for `dependencies`, answered at once if the store can.
    fn request(&self, dependencies: GlyphDependencies) {
        self.store.waits.borrow_mut().push((dependencies, GlyphWait::default()));
        self.store.answer();
    }

    /// Runs one task of the test's queue, if one is there.
    fn turn(&self) {
        self.run_loop.run_once(&mut Rc::downgrade(&self.store));
    }

    /// Runs the test's queue until `done`, as answers arrive from the pool.
    fn run_until(&self, done: impl Fn(&Self) -> bool) {
        let mut store = Rc::downgrade(&self.store);
        while !done(self) {
            if !self.run_loop.run_once(&mut store) {
                self.run_loop.park();
            }
        }
    }

    fn has_answer(&self) -> bool {
        !self.store.answers.borrow().is_empty()
    }

    /// The oldest answer not taken yet, once there is one.
    fn next_answer(&self) -> ResolvedGlyphs {
        self.run_until(Self::has_answer);
        self.store.answers.borrow_mut().pop_front().unwrap()
    }

    /// Requests `dependencies` and runs until the oldest wait is answered:
    /// its answer.
    fn answered(&self, dependencies: GlyphDependencies) -> ResolvedGlyphs {
        self.request(dependencies);
        self.next_answer()
    }

    /// Loads `c` of `font_stack` from the `GLYPHS` fixture: the store's glyph.
    fn load(&self, font_stack: &FontStack, c: char) -> Arc<Glyph> {
        self.respond(serve(GLYPHS));
        self.glyphs().set_url(GLYPHS);
        let mut deps = GlyphDependencies::default();
        deps.record_pbf_glyphs(font_stack, 0, [gid(c)]);
        self.answered(deps).glyphs[&font_stack_hash(font_stack)][&gid(c)].clone().expect("fixture glyph")
    }

    /// The glyph events the store reported, in order, with their font
    /// stacks and ranges.
    fn glyph_events(&self) -> Vec<(&'static str, FontStack, GlyphRange)> {
        let events = self.store.events.borrow();
        events
            .iter()
            .filter_map(|event| match event {
                RendererEvent::GlyphsRequested { font_stack, range } => Some(("requested", font_stack.clone(), *range)),
                RendererEvent::GlyphsLoaded { font_stack, range } => Some(("loaded", font_stack.clone(), *range)),
                RendererEvent::GlyphsError { font_stack, range, .. } => Some(("error", font_stack.clone(), *range)),
                _ => None,
            })
            .collect()
    }

    /// The font stacks and ranges of the glyph events named `name`.
    fn ranges(&self, name: &str) -> Vec<(FontStack, GlyphRange)> {
        self.glyph_events()
            .into_iter()
            .filter(|(event, ..)| *event == name)
            .map(|(_, font_stack, range)| (font_stack, range))
            .collect()
    }

    fn requests(&self) -> usize {
        self.ranges("requested").len()
    }

    /// The messages of the store's glyph errors.
    fn errors(&self) -> Vec<String> {
        let events = self.store.events.borrow();
        events
            .iter()
            .filter_map(|event| match event {
                RendererEvent::GlyphsError { error, .. } => Some(error.to_string()),
                _ => None,
            })
            .collect()
    }
}

fn test_stack() -> FontStack {
    vec!["Test Stack".to_owned()]
}

fn gid(c: char) -> GlyphID {
    GlyphID::from_char(c).unwrap()
}

fn dependencies(chars: &[char]) -> GlyphDependencies {
    let mut deps = GlyphDependencies::default();
    deps.record_pbf_glyphs(&test_stack(), 0, chars.iter().copied().map(gid));
    deps
}

fn horizontal(font: GlyphFont) -> ShapeKey {
    (font, TextOrientation::Horizontal, None)
}

/// The dependencies of `text`, shaped with the device's fonts.
fn system_text(text: &str) -> GlyphDependencies {
    let text: Vec<char> = text.chars().collect();
    let shapes = VecMap::from([(
        test_stack(),
        VecMap::from([(horizontal(GlyphFont::SYSTEM), BTreeMap::from([(text, 0.into())]))]),
    )]);
    GlyphDependencies { shapes, ..Default::default() }
}

/// The test stack's glyph `id` in `answer`, which names it.
fn glyph_of(answer: &ResolvedGlyphs, id: GlyphID) -> Option<Arc<Glyph>> {
    answer.glyphs[&font_stack_hash(&test_stack())].get(&id).expect("the answer names the glyph").clone()
}

/// The test stack's glyph of `c` in `answer`, which names it.
fn glyph(answer: &ResolvedGlyphs, c: char) -> Option<Arc<Glyph>> {
    glyph_of(answer, gid(c))
}

/// The glyphs `text` was shaped as with fonts of `font` in `answer`.
fn shaped(answer: &ResolvedGlyphs, font: GlyphFont, text: &[char]) -> Vec<GlyphID> {
    answer.shaping[&test_stack()][&horizontal(font)][&text.to_vec()].glyphs.iter().map(|glyph| glyph.id).collect()
}

/// The range of the fixtures' 0–255 glyph PBFs.
fn pbf_range() -> GlyphRange {
    GlyphRange::new(0, 255, GlyphFont::FontPBF)
}

fn data(bytes: Arc<Vec<u8>>) -> Response {
    Response::ok(bytes)
}

fn failure(reason: Reason) -> Response {
    Response::error(ResourceError::new(reason, "Failed by the test case"))
}

/// Answers every request with the fixture at `path`.
fn serve(path: &str) -> impl Fn(&Resource) -> Option<Response> + Send + Sync + 'static {
    let bytes = Arc::new(crate::tests::testdata(path));
    move |_: &Resource| Some(data(Arc::clone(&bytes)))
}

/// Fails the first request, and answers the others with `bytes`.
fn fails_first_then(bytes: Vec<u8>) -> impl Fn(&Resource) -> Option<Response> + Send + Sync + 'static {
    let (loads, bytes) = (AtomicU32::new(0), Arc::new(bytes));
    move |_: &Resource| {
        Some(if loads.fetch_add(1, Ordering::SeqCst) == 0 {
            failure(Reason::NotFound)
        } else {
            data(Arc::clone(&bytes))
        })
    }
}

/// A glyph PBF's answer has the glyphs it has and the others missing, and
/// the store reports the range loaded, whether the file source answers at
/// once or later.
#[test]
fn a_glyph_pbf_answers_with_the_glyphs_it_has() {
    let cases: [(&str, &[char], &[char]); 2] = [(GLYPHS, &['a', 'å', ' '], &[]), (FAKE_GLYPHS, &['E'], &['A'])];
    for response_type in [ResponseType::Asynchronous, ResponseType::Synchronous] {
        for (pbf, present, missing) in cases {
            let fixture = Fixture::new(LocalGlyphs::default(), response_type);
            fixture.respond(serve(pbf));
            fixture.glyphs().set_url(pbf);
            let chars = [present, missing].concat();

            let answer = fixture.answered(dependencies(&chars));

            assert_eq!(answer.glyphs[&font_stack_hash(&test_stack())].len(), chars.len(), "{pbf}");
            assert!(present.iter().all(|c| glyph(&answer, *c).is_some()), "{pbf}");
            assert!(missing.iter().all(|c| glyph(&answer, *c).is_none()), "{pbf}");
            assert_eq!(fixture.ranges("loaded"), [(test_stack(), pbf_range())], "{pbf}");
            assert_eq!(fixture.errors(), Vec::<String>::new(), "{pbf}");
        }
    }
}

/// A range whose request fails, or whose PBF is corrupt, is reported as an
/// error, and its glyphs are answered missing. A failed request's error
/// carries the file source's message.
#[test]
fn a_range_that_fails_to_load_answers_its_glyphs_as_missing() {
    // A failed request, or the bytes of a corrupt PBF.
    for bytes in [None, Some(Arc::new(b"CORRUPTED".to_vec()))] {
        let corrupt = bytes.is_some();
        let fixture = Fixture::new(local(CjkRasterizer), ResponseType::Asynchronous);
        fixture.respond(move |_| Some(bytes.clone().map_or_else(|| failure(Reason::Other), data)));
        fixture.glyphs().set_url(GLYPHS);

        let answer = fixture.answered(dependencies(&['a', 'å']));

        assert!(glyph(&answer, 'a').is_none() && glyph(&answer, 'å').is_none());
        assert_eq!(fixture.ranges("error"), [(test_stack(), pbf_range())], "corrupt: {corrupt}");
        let errors = fixture.errors();
        assert_eq!(errors.len(), 1, "corrupt: {corrupt}");
        assert!(corrupt || errors[0] == "Failed by the test case", "{errors:?}");
    }
}

/// A wait answered without the glyphs of a range that failed while it
/// waited names the range, so that a still image lays its tile out again. A
/// later wait requests the range again, and once it loads, the store reports
/// it recovered once, so that the tiles laid out without it lay out again.
#[test]
fn a_failed_range_is_requested_again_by_a_later_wait() {
    for response_type in [ResponseType::Asynchronous, ResponseType::Synchronous] {
        let fixture = Fixture::new(local(CjkRasterizer), response_type);
        fixture.respond(fails_first_then(crate::tests::testdata(GLYPHS)));
        fixture.glyphs().set_url(GLYPHS);
        let range = (test_stack(), pbf_range());

        let answer = fixture.answered(dependencies(&['a']));
        assert!(glyph(&answer, 'a').is_none());
        assert_eq!(answer.failed, VecSet::from([range.clone()]), "the answer names the range");
        assert_eq!(fixture.requests(), 1);
        assert!(fixture.glyphs().take_recovered().is_empty(), "nothing loaded yet");

        let answer = fixture.answered(dependencies(&['a']));
        assert!(glyph(&answer, 'a').is_some());
        assert!(answer.failed.is_empty());
        assert_eq!(fixture.requests(), 2);
        assert_eq!(fixture.glyphs().take_recovered(), VecSet::from([range]));
        assert!(fixture.glyphs().take_recovered().is_empty(), "reported once");
    }
}

/// A wait for a range that fails while it waits gets the range's glyphs as
/// missing however often it asks again: a failure can't leave it waiting.
#[test]
fn a_wait_resolves_a_range_that_failed_during_it_as_missing() {
    let fixture = Fixture::new(local(CjkRasterizer), ResponseType::Asynchronous);
    fixture.respond(|_| Some(failure(Reason::Other)));
    fixture.glyphs().set_url(GLYPHS);

    let file_source = fixture.store.file_source.borrow().clone().unwrap();
    let inbox = fixture.store.inbox.sender().clone();
    let mut wait = GlyphWait::default();
    assert!(
        fixture
            .glyphs()
            .resolve(&dependencies(&['a']), &mut wait, Some(&file_source), &inbox, GlyphUse::Text)
            .is_none()
    );
    fixture.turn();
    fixture.store.take_responses();
    fixture.glyphs().update();
    for _ in 0..2 {
        let resolved = fixture
            .glyphs()
            .resolve(&dependencies(&['a']), &mut wait, Some(&file_source), &inbox, GlyphUse::Text)
            .expect("answered");
        assert!(!resolved.failed.is_empty());
        assert!(glyph(&resolved, 'a').is_none());
    }
    fixture.store.report();
    assert_eq!(fixture.requests(), 1);
}

#[test]
fn a_failed_range_leaves_the_other_ranges_glyphs_in_the_answer() {
    let fixture = Fixture::new(local(CjkRasterizer), ResponseType::Asynchronous);
    let bytes = Arc::new(crate::tests::testdata(GLYPHS));
    fixture.respond(move |resource| {
        Some(if resource.url == "glyphs-0-255.pbf" { data(Arc::clone(&bytes)) } else { failure(Reason::NotFound) })
    });
    fixture.glyphs().set_url("glyphs-{range}.pbf");

    let answer = fixture.answered(dependencies(&['a', 'ở']));

    assert_eq!(answer.glyphs[&font_stack_hash(&test_stack())].len(), 2);
    assert!(glyph(&answer, 'a').is_some());
    assert!(glyph(&answer, 'ở').is_none());
}

/// Stores that share a glyph cache share the glyphs they parse, across font
/// stacks.
#[test]
fn stores_that_share_a_glyph_cache_share_the_glyphs_they_parse() {
    let cache = Arc::new(GlyphCache::new());
    let load = |font_stack: &str| {
        let engine = crate::text::font_face_engine::default_engine();
        let fixture = Fixture::with_all(local(CjkRasterizer), ResponseType::Asynchronous, Arc::clone(&cache), engine);
        fixture.load(&vec![font_stack.to_owned()], 'a')
    };

    assert!(Arc::ptr_eq(&load("Test Stack"), &load("Other Stack")));
}

#[test]
fn evicting_a_font_stack_releases_its_glyphs() {
    let cache = Arc::new(GlyphCache::new());
    let engine = crate::text::font_face_engine::default_engine();
    let fixture = Fixture::with_all(local(CjkRasterizer), ResponseType::Asynchronous, Arc::clone(&cache), engine);
    drop(fixture.load(&test_stack(), 'a'));
    assert_ne!(0, cache.live_glyphs());

    fixture.glyphs().evict(&VecSet::new());

    assert_eq!(0, cache.live_glyphs());
}

/// A wait whose font stacks are evicted, the one still loading and the one it
/// already has, requests them again and is answered with both.
#[test]
fn a_wait_requests_the_font_stacks_evicted_while_it_waits_again() {
    let fixture = Fixture::new(local(CjkRasterizer), ResponseType::Asynchronous);
    let loaded_stack = vec!["Loaded Stack".to_owned()];
    fixture.load(&loaded_stack, 'a');

    let mut deps = dependencies(&['a']);
    deps.record_pbf_glyphs(&loaded_stack, 0, [gid('a')]);
    fixture.request(deps);
    fixture.glyphs().evict(&VecSet::new());
    // The renderer's update asks the waiting tiles again after an eviction.
    fixture.store.answer();

    let answer = fixture.next_answer();
    for font_stack in [loaded_stack, test_stack()] {
        assert!(answer.glyphs[&font_stack_hash(&font_stack)][&gid('a')].is_some(), "{font_stack:?}");
    }
}

/// A response that arrived for a range evicted since is stale: the range
/// isn't loaded by it, and a later wait requests it again, from the glyph
/// URL the store has then.
#[test]
fn a_response_to_an_evicted_range_is_dropped() {
    let fixture = Fixture::new(local(CjkRasterizer), ResponseType::Synchronous);
    let urls = Arc::new(Mutex::new(Vec::new()));
    let (u, serve) = (Arc::clone(&urls), serve(GLYPHS));
    fixture.respond(move |resource| {
        u.lock().push(resource.url.clone());
        serve(resource)
    });

    fixture.glyphs().set_url("old/{fontstack}/{range}.pbf");
    fixture.request(dependencies(&['a']));
    fixture.glyphs().evict(&VecSet::new());
    fixture.store.take_responses();

    fixture.glyphs().set_url("new/{fontstack}/{range}.pbf");
    fixture.request(dependencies(&['a']));
    let urls = urls.lock();
    assert_eq!(urls.len(), 2, "requested again: {urls:?}");
    assert!(urls[1].starts_with("new/"));
}

/// The glyphs local fonts draw, CJK ideographs and symbols, need no request,
/// and are stored with the local font's metrics as SDFs of the radius a
/// PBF's glyphs have, twice that for a glyph drawn at twice the resolution.
#[test]
fn local_cjk_glyphs_are_drawn_as_sdfs_without_a_request() {
    for (double_resolution, radius) in [(false, 8.0), (true, 16.0)] {
        let rasterizer = EveryRasterizer { advance: 24, double_resolution };
        let raster = rasterizer.rasterize_glyph(&test_stack(), gid('中'), None).unwrap();
        let fixture = Fixture::new(local(rasterizer), ResponseType::Asynchronous);
        fixture.respond(|resource| panic!("requested {}", resource.url));
        fixture.glyphs().set_url(GLYPHS);

        let answer = fixture.answered(dependencies(&['中', '〒', '！']));

        assert_eq!(fixture.requests(), 0);
        assert!(glyph(&answer, '〒').is_some() && glyph(&answer, '！').is_some());
        let glyph = glyph(&answer, '中').expect("the local glyph");
        assert_eq!(glyph.id, gid('中'));
        assert_eq!(glyph.metrics, raster.metrics);
        assert_eq!(
            glyph.bitmap,
            crate::text::glyph::GlyphBitmap::Alpha(transform_raster_to_sdf(
                raster.bitmap.as_alpha().unwrap(),
                radius,
                0.25
            )),
            "radius {radius}"
        );
    }
}

/// A glyph the local fonts draw comes from them though a loaded PBF range
/// has it.
#[test]
fn a_local_glyph_is_drawn_locally_though_a_loaded_range_has_it() {
    let fixture = Fixture::new(local(KatakanaRasterizer), ResponseType::Asynchronous);
    fixture.respond(serve(CJK_GLYPHS));
    fixture.glyphs().set_url(CJK_GLYPHS);

    // '々' (U+3005) isn't the local fonts', so it loads its range.
    let answer = fixture.answered(dependencies(&['々']));
    assert!(glyph(&answer, '々').is_some());

    // 'テ' (U+30C6), of the same range, is.
    let answer = fixture.answered(dependencies(&['テ']));
    let glyph = glyph(&answer, 'テ').expect("the local glyph");
    assert_eq!(glyph.metrics, stub_glyph(gid('テ')).metrics);
    assert_eq!(fixture.requests(), 1);
}

/// A font-face engine whose per-face async loads wait until `report` delivers
/// `Ok(())` or `Err(...)`.
#[derive(Default)]
struct DeferredEngine {
    result: Mutex<Option<Result<(), String>>>,
    loads: AtomicUsize,
}

thread_local! {
    static DEFERRED_LOADS: RefCell<Vec<(GlyphFont, FontData, ShaperCallback)>> = const { RefCell::new(Vec::new()) };
}

impl DeferredEngine {
    fn report(&self, result: &Result<(), String>) {
        *self.result.lock() = Some(result.clone());
        let pending = DEFERRED_LOADS.with(|cell| std::mem::take(&mut *cell.borrow_mut()));
        for (font, data, done) in pending {
            done(result.is_ok().then(|| self.load(font, data, 400, false)).flatten());
        }
    }

    fn loads(&self) -> usize {
        self.loads.load(Ordering::SeqCst)
    }
}

impl FontFaceEngine for DeferredEngine {
    fn supports_async_load(&self) -> bool {
        !matches!(*self.result.lock(), Some(Ok(())))
    }

    fn load_async(&self, font: GlyphFont, data: FontData, _: FontFaceLoadOptions, done: ShaperCallback) {
        match *self.result.lock() {
            Some(Ok(())) => done(self.load(font, data, 400, false)),
            Some(Err(_)) => done(None),
            None => DEFERRED_LOADS.with(|cell| cell.borrow_mut().push((font, data, done))),
        }
    }

    fn load(&self, font: GlyphFont, data: FontData, _weight: u16, _italic: bool) -> Option<Box<dyn FontFaceShaper>> {
        self.loads.fetch_add(1, Ordering::SeqCst);
        (data.as_bytes() == b"font")
            .then(|| -> Box<dyn FontFaceShaper> { Box::new(LetterShaper { font, splits: false }) })
    }
}

/// A font face id allocated from the process-wide table so it never collides
/// with `FontFace::device` ids when tests share a process.
fn font_face() -> GlyphFont {
    face_type("test://glyph-store-test-face.ttf", "", &[])
}

/// The text the font-face tests shape.
const FACE_TEXT: [char; 2] = ['\u{5}', '\u{6}'];

/// A store on `engine` with one font face of the test stack, and a
/// synchronous file source that answers its file with "font".
fn font_face_fixture(engine: &Arc<DeferredEngine>) -> Fixture {
    let fixture = Fixture::with_all(
        local(CjkRasterizer),
        ResponseType::Synchronous,
        Arc::default(),
        Arc::<DeferredEngine>::clone(engine),
    );
    let font = Arc::new(b"font".to_vec());
    fixture.respond(move |resource| {
        assert_eq!(resource.url, "test://face.ttf");
        Some(data(Arc::clone(&font)))
    });
    let face = FontFace { font: font_face(), ..FontFace::new("Test Stack", "test://face.ttf", vec![]) };
    fixture.glyphs().set_font_faces(Some(Arc::new(vec![face])));
    fixture
}

/// The font face's file and the shaping of `FACE_TEXT` with it.
fn font_face_dependencies() -> GlyphDependencies {
    let mut deps = GlyphDependencies::default();
    deps.record_pbf_glyphs(&test_stack(), 0, [GlyphID::with_type(0, font_face())]);
    deps.shapes
        .entry(test_stack())
        .or_default()
        .entry(horizontal(font_face()))
        .or_default()
        .insert(FACE_TEXT.to_vec(), 0.into());
    deps
}

fn face_codes(answer: &ResolvedGlyphs) -> Vec<u16> {
    shaped(answer, font_face(), &FACE_TEXT).iter().map(|glyph| glyph.code).collect()
}

#[rstest]
#[case::same_stack("Icon")]
#[case::alias("Label")]
fn text_joining_an_optional_icon_download_still_reports_a_resource_error(#[case] text_stack: &str) {
    let fixture = font_face_fixture(&Arc::new(DeferredEngine::default()));
    fixture.respond(|_| Some(failure(Reason::Other)));
    let file_source = fixture.store.file_source.borrow();
    for (usage, name) in [(GlyphUse::Sprite, "Icon"), (GlyphUse::Text, text_stack)] {
        let mut deps = GlyphDependencies::default();
        deps.record_pbf_glyphs(&[name.to_owned()], 0, [GlyphID::with_type(0, font_face())]);
        assert!(
            fixture
                .glyphs()
                .resolve(&deps, &mut GlyphWait::default(), file_source.as_ref(), fixture.store.inbox.sender(), usage,)
                .is_none()
        );
    }
    fixture.store.take_responses();
    assert!(fixture.store.events.borrow().iter().any(|event| matches!(event, RendererEvent::ResourceError(_))));
}

#[test]
fn a_font_face_waits_for_the_engine() {
    let engine = Arc::new(DeferredEngine::default());
    let fixture = font_face_fixture(&engine);

    // The file arrived (synchronously), but the engine hasn't finished opening
    // it yet: the wait waits.
    fixture.request(font_face_dependencies());
    fixture.turn();
    assert!(!fixture.has_answer());
    assert_eq!(engine.loads(), 0);

    // Once it finishes, the store wakes the renderer and answers the wait.
    engine.report(&Ok(()));
    assert!(!fixture.has_answer());
    let answer = fixture.next_answer();
    assert_eq!(engine.loads(), 1);
    // The file's glyph 0 only marks it as a dependency; the shaped glyphs
    // are drawn.
    assert!(glyph_of(&answer, GlyphID::with_type(0, font_face())).is_none());
    assert_eq!(face_codes(&answer), [5, 6]);
    let glyph = glyph_of(&answer, GlyphID::with_type(5, font_face())).expect("the shaped glyph");
    assert_eq!(glyph.metrics.advance, 5);

    // A later wait is answered at once.
    fixture.request(font_face_dependencies());
    assert!(fixture.has_answer());
}

/// An engine that fails to get ready leaves the face out, as a file that
/// isn't a font does: the wait is answered without its shaping.
#[test]
fn a_font_face_engine_failure_leaves_the_face_out() {
    let engine = Arc::new(DeferredEngine::default());
    let fixture = font_face_fixture(&engine);
    fixture.request(font_face_dependencies());
    engine.report(&Err("no shaper".to_owned()));
    let answer = fixture.next_answer();
    assert_eq!(engine.loads(), 0);
    assert_eq!(face_codes(&answer), Vec::<u16>::new());
}

/// A face whose file fails to load while a wait shapes text with it leaves
/// the wait answered without its shaping, naming the face's range failed.
#[test]
fn a_font_face_whose_file_fails_is_answered_without_its_shaping() {
    let engine = Arc::new(DeferredEngine::default());
    let fixture = font_face_fixture(&engine);
    fixture.respond(|_| Some(failure(Reason::Other)));
    engine.report(&Ok(()));

    let answer = fixture.answered(font_face_dependencies());

    assert_eq!(face_codes(&answer), Vec::<u16>::new());
    let range = glyph_range(GlyphID::with_type(0, font_face()));
    assert_eq!(answer.failed, VecSet::from([(test_stack(), range)]));
    assert_eq!(fixture.ranges("error"), [(test_stack(), range)]);
}

/// A text is shaped once for the waits that ask for it, and again once a face
/// it shaped without loads.
#[test]
fn shaped_text_is_shared_until_its_face_loads() {
    let engine = Arc::new(DeferredEngine::default());
    let fixture = font_face_fixture(&engine);
    fixture.respond(fails_first_then(b"font".to_vec()));
    engine.report(&Ok(()));
    let shaping = |answer: &ResolvedGlyphs| {
        Arc::clone(&answer.shaping[&test_stack()][&horizontal(font_face())][&FACE_TEXT.to_vec()])
    };

    let failed = fixture.answered(font_face_dependencies());
    assert_eq!(face_codes(&failed), Vec::<u16>::new());

    // A later wait requests the face again, which loads.
    let [loaded, again] = [(); 2].map(|()| fixture.answered(font_face_dependencies()));
    assert_eq!(face_codes(&loaded), [5, 6]);
    assert!(Arc::ptr_eq(&shaping(&loaded), &shaping(&again)));
    assert_eq!(engine.loads(), 1);
}

/// Font-face text shapes in the store's language, and again when it changes.
#[test]
fn font_face_text_shapes_in_the_stores_language() {
    let engine = Arc::new(DeferredEngine::default());
    let fixture = font_face_fixture(&engine);
    engine.report(&Ok(()));
    let codes = || face_codes(&fixture.answered(font_face_dependencies()));

    assert_eq!(codes(), [5, 6]);
    fixture.glyphs().set_language(Some("sr"));
    assert_eq!(codes(), [0x15, 0x16]);
    fixture.glyphs().set_language(None);
    assert_eq!(codes(), [5, 6]);
}

/// A face that holds its font file, as an app's fallback faces can, loads it
/// without a request.
#[test]
fn a_font_face_with_its_data_needs_no_request() {
    let engine = Arc::new(DeferredEngine::default());
    let fixture = font_face_fixture(&engine);
    fixture.respond(|resource| panic!("requested {}", resource.url));
    let face = FontFace { font: font_face(), ..FontFace::new("", "app://face.ttf", vec![(0, 0xFFFF)]) }
        .with_data(FontData::new(Arc::new(b"font".to_vec())));
    fixture.glyphs().set_font_faces(Some(Arc::new(vec![face])));
    engine.report(&Ok(()));
    fixture.turn();

    fixture.request(font_face_dependencies());
    assert!(fixture.has_answer(), "answered at once");
    assert_eq!(engine.loads(), 1);
    assert_eq!(face_codes(&fixture.next_answer()), [5, 6]);
}

/// A style without a glyph URL draws its text from local fonts, and requests
/// no glyph PBF.
#[test]
fn without_a_glyph_url_glyphs_come_from_local_fonts() {
    for (local, drawn) in [(local(every_glyph()), true), (LocalGlyphs::default(), false)] {
        let fixture = Fixture::new(local, ResponseType::Asynchronous);
        fixture.glyphs().set_url("");

        fixture.request(dependencies(&['a', '中']));
        assert!(fixture.has_answer(), "answered at once");

        let answer = fixture.next_answer();
        assert_eq!(glyph(&answer, 'a').is_some(), drawn);
        assert_eq!(glyph(&answer, '中').is_some(), drawn);
        assert_eq!(fixture.requests(), 0);
    }
}

/// A glyph that the stack's PBF lacks comes from local fonts, and the PBF's
/// glyphs stay the PBF's.
#[test]
fn a_glyph_the_pbf_lacks_comes_from_local_fonts() {
    let fixture = Fixture::new(local(every_glyph()), ResponseType::Asynchronous);
    fixture.respond(serve(FAKE_GLYPHS));
    fixture.glyphs().set_url(GLYPHS);

    let answer = fixture.answered(dependencies(&['A', 'E']));

    assert_eq!(glyph(&answer, 'A').expect("a local 'A'").metrics, stub_glyph(gid('A')).metrics);
    assert_ne!(glyph(&answer, 'E').expect("the PBF's 'E'").metrics, stub_glyph(gid('E')).metrics);
}

/// Without local ideographs, a CJK glyph comes from the PBF first.
#[test]
fn ideographs_come_from_pbfs_first_unless_local_ideographs_are_set() {
    let local = LocalGlyphs { ideographs: false, ..local(CjkRasterizer) };
    let fixture = Fixture::new(local, ResponseType::Asynchronous);
    fixture.respond(serve(CJK_GLYPHS));
    fixture.glyphs().set_url(CJK_GLYPHS);

    let answer = fixture.answered(dependencies(&['々']));

    assert_ne!(glyph(&answer, '々').expect("the PBF's glyph").metrics, stub_glyph(gid('々')).metrics);
    assert_eq!(fixture.requests(), 1);
}

/// A local glyph comes from the fallback font faces that cover it before the
/// device's fonts, one glyph at a time, and the device's are asked only about
/// what the faces lack.
#[test]
fn a_fallback_face_draws_local_glyphs_before_the_device() {
    let engine = Arc::new(DeferredEngine::default());
    let katakana = DeviceFonts::new(|c| (c == 'テ').then_some("font"));
    let fixture = Fixture::with_all(
        device(&katakana),
        ResponseType::Synchronous,
        Arc::default(),
        Arc::<DeferredEngine>::clone(&engine),
    );
    fixture.respond(|resource| panic!("requested {}", resource.url));
    let face = FontFace { font: font_face(), ..FontFace::new("", "app://face.ttf", vec![(0x4E2D, 0x4E2D)]) }
        .with_data(FontData::new(Arc::new(b"font".to_vec())));
    fixture.glyphs().set_font_faces(Some(Arc::new(vec![face])));
    engine.report(&Ok(()));
    fixture.turn();
    fixture.glyphs().set_url(GLYPHS);

    // The device's fonts have only テ.
    let answer = fixture.answered(dependencies(&['中', 'テ']));
    assert_eq!(glyph(&answer, '中').expect("the face's glyph").id, gid('中'));
    assert_eq!(glyph(&answer, 'テ').expect("the device's glyph").id, gid('テ'));
    assert_eq!(katakana.asked(), ['テ']);
    // The fallback face and the device's font.
    assert_eq!(engine.loads(), 2);
}

/// The glyphs that fallback font faces drew go with them: other faces draw
/// what they cover, and nothing of what only the faces before covered.
#[test]
fn other_fallback_faces_draw_local_glyphs_anew() {
    let (fixture, _) = letter_fixture(&DeviceFonts::new(|_| None), LetterEngine::default());
    fixture.respond(|resource| panic!("requested {}", resource.url));
    let covering = |c: char, url: &str| {
        let face = FontFace { font: face_type(url, "", &[]), ..FontFace::new("", url, vec![(c as u32, c as u32)]) };
        Some(Arc::new(vec![face.with_data(FontData::new(Arc::new(b"font".to_vec())))]))
    };

    fixture.glyphs().set_font_faces(covering('中', "app://one.ttf"));
    let answer = fixture.answered(dependencies(&['中', '文']));
    assert!(glyph(&answer, '中').is_some() && glyph(&answer, '文').is_none());

    fixture.glyphs().set_font_faces(covering('文', "app://two.ttf"));
    let answer = fixture.answered(dependencies(&['中', '文']));
    assert!(glyph(&answer, '中').is_none(), "the faces before drew it");
    assert!(glyph(&answer, '文').is_some());
}

/// Equal font faces in a list of their own, as a style that loads again
/// has, leave what the store loaded.
#[test]
fn equal_font_faces_keep_what_the_store_loaded() {
    let engine = Arc::new(DeferredEngine::default());
    let fixture = font_face_fixture(&engine);
    engine.report(&Ok(()));
    fixture.answered(font_face_dependencies());
    let (loads, requests) = (engine.loads(), fixture.requests());

    let faces = fixture.glyphs().font_faces.as_deref().cloned();
    fixture.glyphs().set_font_faces(faces.map(Arc::new));
    fixture.answered(font_face_dependencies());

    assert_eq!((engine.loads(), fixture.requests()), (loads, requests));
}

/// The device's fonts as three: one for Hebrew, one for Arabic and one for
/// everything else but marks, which none has on its own.
fn script_fonts(c: char) -> Option<&'static str> {
    match c {
        '\u{0300}'..='\u{036F}' => None,
        '\u{0590}'..='\u{05FF}' => Some("hebrew"),
        '\u{0600}'..='\u{06FF}' => Some("arabic"),
        _ => Some("latin"),
    }
}

/// Loads each font as a shaper that maps each character to the glyph of
/// that index, in its font's type, and shapes it as that glyph, reversed for
/// right-to-left text, and as the glyph 0x10 past it in a language.
#[derive(Default)]
struct LetterEngine {
    /// The type, weight and style of each font loaded.
    loads: Mutex<Vec<(GlyphFont, u16, bool)>>,
    /// Whether its fonts fail to load, as files that aren't fonts do.
    invalid: bool,
    /// Whether shaping splits each character into its glyph and glyph 1, as
    /// `ccmp` splits a dotted Arabic letter into its dotless form and dots.
    splits: bool,
}

impl FontFaceEngine for LetterEngine {
    fn load(&self, font: GlyphFont, _data: FontData, weight: u16, italic: bool) -> Option<Box<dyn FontFaceShaper>> {
        self.loads.lock().push((font, weight, italic));
        (!self.invalid).then(|| -> Box<dyn FontFaceShaper> { Box::new(LetterShaper { font, splits: self.splits }) })
    }
}

struct LetterShaper {
    font: GlyphFont,
    splits: bool,
}

impl FontFaceShaper for LetterShaper {
    fn shape(&self, text: &[char], direction: ShapeDirection, language: Option<&str>, shaped: &mut ShapedText) {
        let mut glyphs: Vec<(GlyphID, u16)> = Vec::new();
        for (cluster, &c) in text.iter().enumerate() {
            // In a language, a letter takes another form: the glyph 0x10
            // past its own.
            let form = if language.is_some() { 0x10 } else { 0 };
            let cluster = cluster as u16;
            glyphs.push((GlyphID::with_type(c as u16 + form, self.font), cluster));
            if self.splits {
                glyphs.push((GlyphID::with_type(1, self.font), cluster));
            }
        }
        if direction == ShapeDirection::RightToLeft {
            glyphs.reverse();
        }
        // Upright glyphs advance an em down the line.
        let advance = if direction == ShapeDirection::TopToBottom { 24.0 } else { 10.0 };
        shaped.glyphs.extend(glyphs.into_iter().map(|(id, cluster)| ShapedGlyph {
            id,
            cluster,
            flags: GlyphFlags::NONE,
            adjust: GlyphAdjust::new(0.0, 0.0, advance),
        }));
    }

    fn glyph_of(&self, c: char) -> Option<GlyphID> {
        Some(GlyphID::with_type(c as u16, self.font))
    }

    fn rasterize_sdf_batch(&self, ids: &[GlyphID]) -> Vec<Glyph> {
        // Keep the face glyph observable even when the store assigns
        // the character's code point to the rasterized glyph.
        ids.iter()
            .map(|&glyph| {
                let mut raster = stub_glyph(glyph);
                raster.metrics.advance = u32::from(glyph.code);
                raster
            })
            .collect()
    }
}

/// A store on `engine` that draws from `fonts`, with a synchronous file
/// source.
fn letter_fixture(fonts: &Arc<DeviceFonts>, engine: LetterEngine) -> (Fixture, Arc<LetterEngine>) {
    let engine = Arc::new(engine);
    let fixture = Fixture::with_all(
        device(fonts),
        ResponseType::Synchronous,
        Arc::default(),
        Arc::<LetterEngine>::clone(&engine),
    );
    (fixture, engine)
}

/// The glyph type of the device's `font` at regular weight.
fn device_type(font: &str) -> GlyphFont {
    FontFace::device(font, 400, false, FontData::default()).font
}

/// The glyphs that the device's `fonts` shape `text` as, by character and
/// font.
fn shape_with_device_fonts(fonts: &Arc<DeviceFonts>, text: &str) -> Vec<(char, GlyphFont)> {
    let (fixture, _) = letter_fixture(fonts, LetterEngine::default());
    let answer = fixture.answered(system_text(text));
    let text: Vec<char> = text.chars().collect();
    let shaped = shaped(&answer, GlyphFont::SYSTEM, &text);
    shaped.iter().map(|glyph| (char::from_u32(u32::from(glyph.code)).unwrap(), glyph.font)).collect()
}

#[test]
fn the_devices_fonts_shape_each_piece_with_its_font() {
    let glyphs = shape_with_device_fonts(&DeviceFonts::new(script_fonts), "ab \u{05D0}\u{05D1}\u{062C} c\u{0301}");
    let chars: String = glyphs.iter().map(|(c, _)| *c).collect();
    // The right-to-left run's pieces in visual order: the Arabic after the
    // Hebrew comes first; the mark stays with the letter before it.
    assert_eq!(chars, "ab \u{062C}\u{05D1}\u{05D0} c\u{0301}");
    let type_of = |c: char| glyphs.iter().find(|(glyph, _)| *glyph == c).unwrap().1;
    assert_eq!(type_of('a'), type_of('c'));
    assert_eq!(type_of('\u{0301}'), type_of('c'));
    assert_ne!(type_of('\u{05D0}'), type_of('a'));
    assert_ne!(type_of('\u{062C}'), type_of('\u{05D0}'));
    assert!(glyphs.iter().all(|(_, font)| ![GlyphFont::FontPBF, GlyphFont::SYSTEM].contains(font)));
}

/// A mark that its character's font lacks takes the cluster to a font that
/// draws both, rather than splitting it across two.
#[test]
fn a_cluster_takes_a_font_that_draws_all_of_it() {
    let fonts = Arc::new(DeviceFonts {
        fonts: |_| Some("latin"),
        clusters: |cluster| (cluster == ['c', '\u{20E3}']).then_some("symbols"),
        weight: 400,
        italic: false,
        asked: Mutex::default(),
    });
    let glyphs = shape_with_device_fonts(&fonts, "bc\u{20E3}");
    assert_eq!(glyphs.iter().map(|(c, _)| *c).collect::<String>(), "bc\u{20E3}");
    assert_eq!(glyphs[0].1, device_type("latin"));
    assert_eq!(glyphs[1].1, device_type("symbols"));
    assert_eq!(glyphs[2].1, device_type("symbols"));
}

#[test]
fn a_character_that_no_device_font_draws_is_left_out() {
    let glyphs = shape_with_device_fonts(&DeviceFonts::new(|c| (c != 'b').then_some("latin")), "abc");
    assert_eq!(glyphs.iter().map(|(c, _)| *c).collect::<String>(), "ac");
}

#[test]
fn the_devices_fonts_wait_for_the_engine() {
    let engine = Arc::new(DeferredEngine::default());
    let fixture = Fixture::with_all(
        device(&DeviceFonts::new(|_| Some("font"))),
        ResponseType::Synchronous,
        Arc::default(),
        Arc::<DeferredEngine>::clone(&engine),
    );
    fixture.request(system_text("\u{5}\u{6}"));
    // Chosen, and the chosen face's file parked for the engine.
    fixture.run_until(|fixture| fixture.requests() > 0);
    assert!(!fixture.has_answer());
    assert_eq!(engine.loads(), 0);

    engine.report(&Ok(()));
    let answer = fixture.next_answer();
    assert_eq!(engine.loads(), 1);
    let codes: Vec<u16> = shaped(&answer, GlyphFont::SYSTEM, &FACE_TEXT).iter().map(|glyph| glyph.code).collect();
    assert_eq!(codes, [5, 6]);
}

#[test]
fn a_chooser_never_runs_on_the_render_thread() {
    let fonts = DeviceFonts::new(|_| Some("latin"));
    let (fixture, _) = letter_fixture(&fonts, LetterEngine::default());
    fixture.glyphs().set_url("");
    let mut dependencies = system_text("ab");
    dependencies.record_pbf_glyphs(&test_stack(), 0, [gid('中')]);
    fixture.answered(dependencies);
    let asked = fonts.asked.lock();
    assert!(!asked.is_empty());
    assert!(asked.iter().all(|(_, thread)| *thread != std::thread::current().id()));
}

/// A glyph of the device's fonts waits for the choice of its font, which the
/// store reports requested and loaded as a range of the font's.
#[test]
fn a_glyph_waits_for_its_device_font_then_draws_from_it() {
    let (fixture, _) = letter_fixture(&DeviceFonts::new(|_| Some("font")), LetterEngine::default());
    fixture.glyphs().set_url("");

    fixture.request(dependencies(&['a']));
    assert!(!fixture.has_answer(), "waits for the choice");
    assert_eq!(fixture.glyph_events(), []);

    let glyph = glyph(&fixture.next_answer(), 'a').expect("the device's glyph");
    assert_eq!(glyph.id, gid('a'));
    assert_eq!(glyph.metrics.advance, u32::from('a'));
    let range = glyph_range(GlyphID::with_type(0, device_type("font")));
    assert_eq!(fixture.glyph_events(), [("requested", test_stack(), range), ("loaded", test_stack(), range)]);
}

#[test]
fn a_device_face_loads_at_its_weight_and_style() {
    let bold_italic = Arc::new(DeviceFonts {
        fonts: |_| Some("bold"),
        clusters: |_| None,
        weight: 700,
        italic: true,
        asked: Mutex::default(),
    });
    let (fixture, engine) = letter_fixture(&bold_italic, LetterEngine::default());
    let face = FontFace { font: font_face(), ..FontFace::new("Test Stack", "app://face.ttf", vec![(0, 0xFFFF)]) }
        .with_data(FontData::from(b"font".to_vec()));
    fixture.glyphs().set_font_faces(Some(Arc::new(vec![face])));
    let mut dependencies = system_text("a");
    dependencies.record_pbf_glyphs(&test_stack(), 0, [GlyphID::with_type(0, font_face())]);
    fixture.answered(dependencies);
    let upright = FontFace::device("bold", 700, false, FontData::default()).font;
    let italic = FontFace::device("bold", 700, true, FontData::default()).font;
    assert_ne!(upright, italic);
    let mut loads = engine.loads.lock().clone();
    loads.sort();
    let mut expected = vec![(font_face(), 400, false), (italic, 700, true)];
    expected.sort();
    assert_eq!(loads, expected);
}

/// Without a file source, the faces that hold their font files, an app's
/// fallback faces and the device's, still load; a glyph PBF never does, and
/// a wait for it waits.
#[test]
fn without_a_file_source_only_faces_that_hold_their_files_load() {
    let katakana = DeviceFonts::new(|c| (c == 'テ').then_some("font"));
    let (fixture, engine) = letter_fixture(&katakana, LetterEngine::default());
    *fixture.store.file_source.borrow_mut() = None;
    let face = FontFace { font: font_face(), ..FontFace::new("", "app://face.ttf", vec![(0x4E2D, 0x4E2D)]) }
        .with_data(FontData::from(b"font".to_vec()));
    fixture.glyphs().set_font_faces(Some(Arc::new(vec![face])));
    fixture.glyphs().set_url(GLYPHS);

    let answer = fixture.answered(dependencies(&['中', 'テ']));
    assert!(glyph(&answer, '中').is_some(), "the fallback face's glyph");
    assert!(glyph(&answer, 'テ').is_some(), "the device's glyph");
    assert_eq!(engine.loads.lock().len(), 2);

    fixture.request(dependencies(&['a']));
    assert!(!fixture.has_answer());
    assert!(fixture.ranges("requested").iter().all(|(_, range)| *range != pbf_range()));
}

/// A later wait requests a fallback face's file that failed to load again,
/// and draws the face's glyphs once it loads. Until then, a local glyph, if
/// the local fonts have one, stands in for the face's.
#[test]
fn a_fallback_face_that_failed_to_load_is_requested_again() {
    for (local, stand_in) in [(device(&DeviceFonts::new(|_| None)), false), (local(wide_glyphs()), true)] {
        let fixture =
            Fixture::with_all(local, ResponseType::Synchronous, Arc::default(), Arc::new(LetterEngine::default()));
        fixture.respond(fails_first_then(b"font".to_vec()));
        let face = FontFace { font: font_face(), ..FontFace::new("", "app://face.ttf", vec![(0x4E2D, 0x4E2D)]) };
        fixture.glyphs().set_font_faces(Some(Arc::new(vec![face])));
        fixture.glyphs().set_url("");
        let range = (test_stack(), glyph_range(GlyphID::with_type(0, font_face())));

        let answer = fixture.answered(dependencies(&['中']));
        let first = glyph(&answer, '中');
        assert_eq!(first.map(|glyph| glyph.metrics.advance), stand_in.then_some(99), "the rasterizer's glyph or none");
        assert_eq!(answer.failed, VecSet::from([range.clone()]), "the answer names the face");

        let answer = fixture.answered(dependencies(&['中']));
        let face_glyph = glyph(&answer, '中').expect("the face's glyph");
        assert_ne!(face_glyph.metrics.advance, 99);
        assert_eq!(fixture.requests(), 2);
        assert_eq!(fixture.glyphs().take_recovered(), VecSet::from([range]));
    }
}

/// A local glyph stands in for a glyph PBF that failed to load, until a
/// later wait loads the PBF and draws its glyph.
#[test]
fn a_local_glyph_stands_in_for_a_range_that_failed_to_load() {
    let fixture = Fixture::new(local(wide_glyphs()), ResponseType::Synchronous);
    fixture.respond(fails_first_then(crate::tests::testdata(GLYPHS)));
    fixture.glyphs().set_url(GLYPHS);
    let range = (test_stack(), pbf_range());

    let answer = fixture.answered(dependencies(&['a']));
    assert_eq!(glyph(&answer, 'a').expect("a glyph").metrics.advance, 99, "the rasterizer's glyph");
    assert_eq!(answer.failed, VecSet::from([range.clone()]), "the answer names the range");

    let answer = fixture.answered(dependencies(&['a']));
    assert_ne!(glyph(&answer, 'a').expect("a glyph").metrics.advance, 99, "the PBF's glyph");
    assert_eq!(fixture.glyphs().take_recovered(), VecSet::from([range]));
}

/// Each request's answer: the fixture its URL names, or a failure.
fn its_url(resource: &Resource) -> Response {
    if resource.url == "missing" {
        failure(Reason::NotFound)
    } else {
        data(Arc::new(crate::tests::testdata(&resource.url)))
    }
}

/// A new glyphs URL's PBFs answer the waits after it. What the local fonts
/// drew in place of the URL before, for a glyph its PBF lacked or a range
/// that failed, goes with that URL's ranges.
#[test]
fn a_new_url_answers_with_its_own_glyphs() {
    for (before, c) in [(FAKE_GLYPHS, 'A'), ("missing", 'a')] {
        let fixture = Fixture::new(local(wide_glyphs()), ResponseType::Synchronous);
        fixture.respond(|resource| Some(its_url(resource)));
        fixture.glyphs().set_url(before);
        let answer = fixture.answered(dependencies(&[c, 'E']));
        assert_eq!(glyph(&answer, c).expect("a glyph").metrics.advance, 99, "{before}: the rasterizer's glyph");
        let e_before = glyph(&answer, 'E');

        fixture.glyphs().set_url(GLYPHS);
        let answer = fixture.answered(dependencies(&[c, 'E']));
        assert_ne!(glyph(&answer, c).expect("a glyph").metrics.advance, 99, "{before}: the new URL's glyph");
        assert_ne!(glyph(&answer, 'E'), e_before, "{before}: the new URL's 'E'");
        assert_eq!(fixture.ranges("requested"), [(test_stack(), pbf_range()), (test_stack(), pbf_range())], "{before}");
        assert_eq!(fixture.glyphs().take_recovered(), VecSet::new(), "{before}: a new URL's range didn't fail");
    }
}

/// A wait that began under one glyphs URL is answered with the glyphs of
/// the URL set while it waited.
#[test]
fn a_wait_is_answered_from_the_url_set_while_it_waited() {
    let fixture = Fixture::new(LocalGlyphs::default(), ResponseType::Asynchronous);
    fixture.respond(|resource| Some(its_url(resource)));
    fixture.glyphs().set_url(FAKE_GLYPHS);
    fixture.request(dependencies(&['A']));
    let revision = fixture.glyphs().revision();
    fixture.glyphs().set_url(GLYPHS);
    // The revision tells a tile that waits to resolve again.
    assert_ne!(fixture.glyphs().revision(), revision);
    fixture.store.answer();

    let answer = fixture.next_answer();

    assert!(glyph(&answer, 'A').is_some(), "the first URL's PBF has no 'A'");
    assert_eq!(fixture.ranges("loaded"), [(test_stack(), pbf_range())]);
}

#[test]
fn a_device_glyph_keeps_its_nominal_form_when_shaping_splits_it() {
    let engine = LetterEngine { splits: true, ..LetterEngine::default() };
    let (fixture, _) = letter_fixture(&DeviceFonts::new(|_| Some("arabic")), engine);
    fixture.glyphs().set_url("");
    fixture.glyphs().set_language(Some("ar"));
    let answer = fixture.answered(dependencies(&['\u{0628}']));
    let glyph = glyph(&answer, '\u{0628}').expect("the device's glyph");
    assert_eq!(glyph.metrics.advance, 0x0628);
}

#[test]
fn a_cjk_glyph_without_a_device_font_comes_from_the_pbf() {
    let (fixture, _) = letter_fixture(&DeviceFonts::new(|_| None), LetterEngine::default());
    fixture.respond(serve(GLYPHS));
    fixture.glyphs().set_url(GLYPHS);
    fixture.answered(dependencies(&['中']));
    assert_eq!(fixture.ranges("requested"), [(test_stack(), glyph_range(gid('中')))]);
}

#[test]
fn a_device_face_that_fails_to_load_draws_nothing() {
    let engine = LetterEngine { invalid: true, ..LetterEngine::default() };
    let (fixture, _) = letter_fixture(&DeviceFonts::new(|_| Some("font")), engine);
    fixture.glyphs().set_url("");
    let mut dependencies = system_text("b");
    dependencies.record_pbf_glyphs(&test_stack(), 0, [gid('a')]);

    let answer = fixture.answered(dependencies);
    assert!(glyph(&answer, 'a').is_none());
    assert_eq!(shaped(&answer, GlyphFont::SYSTEM, &['b']), []);
    assert_eq!(fixture.ranges("loaded"), [(test_stack(), glyph_range(GlyphID::with_type(0, device_type("font"))))]);
}

/// The device's fonts chosen for a font stack evicted since don't change
/// the store; a wait that asks again has them chosen again.
#[test]
fn an_answer_for_an_evicted_stack_is_dropped() {
    let fonts = DeviceFonts::new(|_| Some("latin"));
    let (fixture, _) = letter_fixture(&fonts, LetterEngine::default());
    fixture.request(system_text("a"));
    fixture.glyphs().evict(&VecSet::new());

    let revision = fixture.glyphs().revision();
    let face = FontFace::device("latin", 400, false, FontData::from(b"latin".to_vec()));
    fixture.glyphs().take_device_fonts(&test_stack(), vec![(vec!['a'], Some(face))]);
    assert_eq!(fixture.glyphs().revision(), revision);

    // The wait resolves again, asks again, and is answered.
    fixture.store.answer();
    fixture.next_answer();
    assert_eq!(fonts.asked().last(), Some(&'a'));
}

#[test]
fn characters_are_asked_once_per_stack() {
    let fonts = DeviceFonts::new(|_| Some("latin"));
    let (fixture, _) = letter_fixture(&fonts, LetterEngine::default());
    fixture.request(system_text("ab"));
    fixture.answered(system_text("ab"));
    let mut asked = fonts.asked();
    asked.sort_unstable();
    assert_eq!(asked, ['a', 'b']);
}

/// PBF glyph range arrivals don't invalidate cached font-face shaping.
#[test]
fn pbf_range_loads_preserve_shape_cache() {
    let engine = Arc::new(DeferredEngine::default());
    let fixture = font_face_fixture(&engine);
    fixture.respond(|resource| {
        if resource.kind == Kind::Glyphs { serve(GLYPHS)(resource) } else { Some(data(Arc::new(b"font".to_vec()))) }
    });
    engine.report(&Ok(()));

    let first = fixture.answered(font_face_dependencies());
    let first_shaped = Arc::clone(&first.shaping[&test_stack()][&horizontal(font_face())][&FACE_TEXT.to_vec()]);

    // Loading a PBF glyph range bumps `revision`, not `shaping_revision`.
    fixture.answered(dependencies(&['a']));
    let second = fixture.answered(font_face_dependencies());
    let second_shaped = Arc::clone(&second.shaping[&test_stack()][&horizontal(font_face())][&FACE_TEXT.to_vec()]);
    assert!(Arc::ptr_eq(&first_shaped, &second_shaped));
}

/// Distinct font stacks referencing the same font face share one loaded shaper
/// and one cached shaping entry.
#[test]
fn aliases_in_one_tile_share_the_font_file_and_glyphs() {
    let engine = Arc::new(DeferredEngine::default());
    let fixture = font_face_fixture(&engine);
    let faces = ["Heading", "Label"].map(|name| FontFace::new(name, "test://face.ttf", vec![]));
    let mut deps = GlyphDependencies::default();
    for face in &faces {
        let stack = vec![face.name.clone()];
        deps.record_pbf_glyphs(&stack, 0, [GlyphID::with_type(0, face.font)]);
        deps.shapes
            .entry(stack)
            .or_default()
            .entry(horizontal(face.font))
            .or_default()
            .insert(FACE_TEXT.to_vec(), 0.into());
    }
    let [heading, label] = faces.each_ref().map(|face| font_stack_hash(&vec![face.name.clone()]));
    let id = GlyphID::with_type(5, faces[0].font);
    fixture.glyphs().set_font_faces(Some(Arc::new(faces.into())));
    engine.report(&Ok(()));
    let answer = fixture.answered(deps);
    assert_eq!(fixture.requests(), 1);
    assert!(Arc::ptr_eq(answer.glyphs[&heading][&id].as_ref().unwrap(), answer.glyphs[&label][&id].as_ref().unwrap()));
}

#[test]
fn a_tile_keeps_its_whole_batch_while_the_cache_keeps_only_what_fits() {
    let (fixture, _) = letter_fixture(&DeviceFonts::new(|_| Some("font")), LetterEngine::default());
    let id = |c: char| GlyphID::with_type(c as u16, device_type("font"));
    fixture.glyphs().monochrome.set_budget(stub_glyph(id('a')).bitmap.data().len());
    let answer = fixture.answered(system_text("ab"));
    let a = Arc::downgrade(&glyph_of(&answer, id('a')).unwrap());
    let b = Arc::downgrade(&glyph_of(&answer, id('b')).unwrap());
    drop(answer);
    assert!(a.upgrade().is_none());
    assert!(b.upgrade().is_some());
    fixture.glyphs().reduce_memory_use();
    assert!(b.upgrade().is_none());
    let again = fixture.answered(system_text("ab"));
    assert!(glyph_of(&again, id('a')).is_some() && glyph_of(&again, id('b')).is_some());
}

#[test]
fn pressure_releases_idle_local_glyphs_and_reuses_live_atlas_bins() {
    use crate::draw::dynamic_texture_atlas::DynamicTextureAtlas;
    use crate::image::image_store::ImageMap;
    let fixture = Fixture::new(local(CjkRasterizer), ResponseType::Synchronous);
    let mut atlas = DynamicTextureAtlas::new(512);
    let idle = Arc::downgrade(&glyph(&fixture.answered(dependencies(&['文'])), '文').unwrap());
    let first = fixture.answered(dependencies(&['中']));
    let live = Arc::downgrade(&glyph(&first, '中').unwrap());
    let _tile = atlas.pack_tile(&first.glyphs, &first.color_glyphs, &ImageMap::new(), &ImageMap::new());
    drop(first);
    fixture.glyphs().reduce_memory_use();
    assert!(idle.upgrade().is_none());
    let next = fixture.answered(dependencies(&['中', '文']));
    assert!(Arc::ptr_eq(&live.upgrade().unwrap(), &glyph(&next, '中').unwrap()));
    assert!(glyph(&next, '文').is_some());
}

#[test]
fn font_face_shaper_and_shaping_are_shared_across_font_stacks() {
    let engine = Arc::new(DeferredEngine::default());
    let fixture = font_face_fixture(&engine);
    fixture.respond(|_| Some(data(Arc::new(b"font".to_vec()))));
    engine.report(&Ok(()));

    let first = fixture.answered(font_face_dependencies());
    let other_stack = vec!["Another Stack".to_owned()];
    let mut deps = font_face_dependencies();
    deps.glyphs.clear();
    let other_shapes = deps.shapes.remove(&test_stack()).unwrap();
    deps.record_pbf_glyphs(&other_stack, 0, [GlyphID::with_type(0, font_face())]);
    deps.shapes.insert(other_stack.clone(), other_shapes);
    let second = fixture.answered(deps);

    assert_eq!(engine.loads(), 1);
    assert!(Arc::ptr_eq(
        &first.shaping[&test_stack()][&horizontal(font_face())][&FACE_TEXT.to_vec()],
        &second.shaping[&other_stack][&horizontal(font_face())][&FACE_TEXT.to_vec()],
    ));
}

/// A text that a face shapes both upright and horizontally takes a shaping
/// in each orientation: upright, top to bottom.
#[test]
fn upright_and_horizontal_shapings_of_a_text_stay_apart() {
    let engine = Arc::new(DeferredEngine::default());
    let fixture = font_face_fixture(&engine);
    fixture.respond(|_| Some(data(Arc::new(b"font".to_vec()))));
    engine.report(&Ok(()));

    let mut deps = font_face_dependencies();
    let texts = deps.shapes[&test_stack()][&horizontal(font_face())].clone();
    deps.shapes.get_mut(&test_stack()).unwrap().insert((font_face(), TextOrientation::Upright, None), texts);
    let answer = fixture.answered(deps);

    let advances = |orientation| -> Vec<f32> {
        let shaped = &answer.shaping[&test_stack()][&(font_face(), orientation, None)][&FACE_TEXT.to_vec()];
        shaped.glyphs.iter().map(|glyph| glyph.adjust.advance).collect()
    };
    assert_eq!(advances(TextOrientation::Horizontal), [10.0, 10.0]);
    assert_eq!(advances(TextOrientation::Upright), [24.0, 24.0]);
}

/// Local rasterization waits until pending PBF requests finish, then batches
/// all needed local glyphs for the font stack into one `rasterize_glyphs` call.
#[test]
fn local_rasterization_defers_while_waiting_and_batches_when_ready() {
    struct BatchRecorder {
        batches: Mutex<Vec<Vec<GlyphID>>>,
    }
    impl LocalGlyphRasterizer for BatchRecorder {
        fn rasterize_glyph(
            &self,
            _font_stack: &FontStack,
            glyph_id: GlyphID,
            _language: Option<&str>,
        ) -> Option<Glyph> {
            self.batches.lock().push(vec![glyph_id]);
            Some(stub_glyph(glyph_id))
        }
        fn rasterize_glyphs(
            &self,
            _font_stack: &FontStack,
            glyph_ids: &[GlyphID],
            _language: Option<&str>,
        ) -> Vec<Option<Glyph>> {
            self.batches.lock().push(glyph_ids.to_vec());
            glyph_ids.iter().map(|&id| Some(stub_glyph(id))).collect()
        }
    }

    let recorder = Arc::new(BatchRecorder { batches: Mutex::new(Vec::new()) });
    let rasterizer: Arc<dyn LocalGlyphRasterizer> = Arc::<BatchRecorder>::clone(&recorder);
    let local_glyphs = LocalGlyphs { ideographs: true, chooser: None, rasterizer: Some(rasterizer) };
    let fixture = Fixture::with_all(
        local_glyphs,
        ResponseType::Manual,
        Arc::new(GlyphCache::new()),
        crate::text::font_face_engine::default_engine(),
    );
    fixture.respond(serve(GLYPHS));
    fixture.glyphs().set_url(GLYPHS);

    // Request Latin 'a' (needs PBF) alongside two local CJK glyphs.
    fixture.request(dependencies(&['a', 'テ', '々']));
    assert!(recorder.batches.lock().is_empty(), "must not rasterize while PBF request is pending");

    fixture.file_source.respond_to_all();
    let answer = fixture.next_answer();
    assert!(glyph(&answer, 'a').is_some());
    assert!(glyph(&answer, 'テ').is_some());
    assert!(glyph(&answer, '々').is_some());
    let batches = recorder.batches.lock();
    assert_eq!(batches.len(), 1);
    assert_eq!(batches[0].len(), 2);
}

/// An engine supporting background loading decodes font files off the render
/// thread.
#[test]
fn background_font_face_loading_runs_off_render_thread() {
    struct BackgroundEngine {
        load_thread: Mutex<Option<ThreadId>>,
    }
    struct BgShaper;
    impl FontFaceShaper for BgShaper {
        fn shape(&self, _: &[char], _: ShapeDirection, _: Option<&str>, _: &mut ShapedText) {}
        fn glyph_of(&self, _: char) -> Option<GlyphID> {
            None
        }
        fn rasterize_sdf_batch(&self, ids: &[GlyphID]) -> Vec<Glyph> {
            ids.iter().copied().map(stub_glyph).collect()
        }
    }
    impl FontFaceEngine for BackgroundEngine {
        fn load(&self, _: GlyphFont, _: FontData, _: u16, _: bool) -> Option<Box<dyn FontFaceShaper>> {
            unreachable!("should use load_background");
        }
        fn supports_background_load(&self) -> bool {
            true
        }
        fn load_background(
            &self,
            _: GlyphFont,
            _: FontData,
            _: u16,
            _: bool,
        ) -> Option<Arc<dyn FontFaceShaper + Send + Sync>> {
            *self.load_thread.lock() = Some(std::thread::current().id());
            Some(Arc::new(BgShaper))
        }
    }

    let engine = Arc::new(BackgroundEngine { load_thread: Mutex::new(None) });
    let font_engine: Arc<dyn FontFaceEngine> = Arc::<BackgroundEngine>::clone(&engine);
    let fixture =
        Fixture::with_all(LocalGlyphs::default(), ResponseType::Asynchronous, Arc::new(GlyphCache::new()), font_engine);
    fixture.glyphs().set_font_faces(Some(Arc::new(vec![FontFace {
        font: font_face(),
        ..FontFace::new("", "face.ttf", vec![(0, 0xFFFF)])
    }])));
    fixture.respond(|_| Some(data(Arc::new(b"font".to_vec()))));

    let render_thread = std::thread::current().id();
    fixture.answered(font_face_dependencies());
    let loaded_on = engine.load_thread.lock().expect("loaded in background");
    assert_ne!(loaded_on, render_thread);
}

/// With local-first ideographs and a failed fallback font face, a local
/// rasterizer miss advances to the PBF fallback instead of looping, while a
/// later wait still retries the failed fallback face.
#[test]
fn failed_fallback_face_and_missing_local_glyph_falls_back_to_pbf() {
    struct EmptyRasterizer {
        calls: AtomicUsize,
    }
    impl LocalGlyphRasterizer for EmptyRasterizer {
        fn rasterize_glyph(
            &self,
            _font_stack: &FontStack,
            _glyph_id: GlyphID,
            _language: Option<&str>,
        ) -> Option<Glyph> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            None
        }
    }

    let rasterizer = Arc::new(EmptyRasterizer { calls: AtomicUsize::new(0) });
    let local_glyphs =
        LocalGlyphs { ideographs: true, chooser: None, rasterizer: Some(Arc::<EmptyRasterizer>::clone(&rasterizer)) };
    let fixture = Fixture::with_all(
        local_glyphs,
        ResponseType::Asynchronous,
        Arc::new(GlyphCache::new()),
        crate::text::font_face_engine::default_engine(),
    );
    fixture.glyphs().set_url(CJK_GLYPHS);
    fixture.glyphs().set_font_faces(Some(Arc::new(vec![FontFace {
        font: font_face(),
        ..FontFace::new("", "missing-fallback.ttf", vec![(0x3000, 0x30FF)])
    }])));
    fixture.respond(|resource| {
        if resource.url == "missing-fallback.ttf" {
            Some(Response::not_found("missing"))
        } else {
            serve(CJK_GLYPHS)(resource)
        }
    });

    let answer = fixture.answered(dependencies(&['テ']));
    assert!(glyph(&answer, 'テ').is_some(), "should fall back to PBF glyph");
    assert_eq!(rasterizer.calls.load(Ordering::Relaxed), 1);
    assert!(
        answer.failed.iter().any(|(_, range)| range.font == font_face()),
        "failed fallback face range stays recorded so a later wait can retry it"
    );

    // A later wait must retry the failed fallback font face rather than
    // permanently suppressing it via `no_local`.
    let before = fixture.requests();
    let second = fixture.answered(dependencies(&['テ']));
    assert!(glyph(&second, 'テ').is_some());
    assert!(fixture.requests() > before, "later wait must retry the failed fallback face");
}

/// Clearing `ShapeCache` mid-batch at its capacity limit must not drop earlier
/// batch entries or fall back to system-font shaping for explicit font faces.
#[test]
fn font_face_batch_preserves_shaping_when_shape_cache_clears_mid_batch() {
    let engine = Arc::new(DeferredEngine::default());
    let fixture = font_face_fixture(&engine);
    fixture.respond(|_| Some(data(Arc::new(b"font".to_vec()))));
    engine.report(&Ok(()));

    // Seed one cached entry before submitting a batch large enough to cross
    // `SHAPE_CACHE_TEXTS` (8192) and trigger a mid-batch cache clear.
    let first = fixture.answered(font_face_dependencies());
    assert_ne!(first.shaping[&test_stack()][&horizontal(font_face())][&FACE_TEXT.to_vec()].glyphs, []);

    let mut texts = BTreeMap::new();
    texts.insert(FACE_TEXT.to_vec(), 0.into());
    for i in 0..8200u32 {
        texts.insert(format!("l{i}").chars().collect(), 0.into());
    }
    let mut deps = font_face_dependencies();
    deps.shapes = VecMap::from([(test_stack(), VecMap::from([(horizontal(font_face()), texts)]))]);
    let answer = fixture.answered(deps);
    let shaped = &answer.shaping[&test_stack()][&horizontal(font_face())];
    assert_eq!(shaped.len(), 8201);
    assert!(
        shaped.values().all(|entry| !entry.glyphs.is_empty()),
        "every explicit font-face text in the batch must stay shaped after cache eviction"
    );
}

/// Replacing the style's `font-faces` invalidates cached style face ranges so
/// retained font stacks reload their shapers instead of returning empty text.
#[test]
fn replacing_font_faces_reloads_shapers_for_retained_stacks() {
    let engine = Arc::new(DeferredEngine::default());
    let fixture = font_face_fixture(&engine);
    fixture.respond(|_| Some(data(Arc::new(b"font".to_vec()))));
    engine.report(&Ok(()));

    let first = fixture.answered(font_face_dependencies());
    assert_ne!(first.shaping[&test_stack()][&horizontal(font_face())][&FACE_TEXT.to_vec()].glyphs, []);
    assert_eq!(engine.loads(), 1);

    // Setting a fresh `Arc<FontFaces>` simulates loading another style that
    // reuses the same font stack and face ID.
    fixture.glyphs().set_font_faces(Some(Arc::new(vec![FontFace {
        font: font_face(),
        ..FontFace::new("", "face-v2.ttf", vec![(0, 0xFFFF)])
    }])));

    let second = fixture.answered(font_face_dependencies());
    assert_eq!(engine.loads(), 2);
    assert_ne!(second.shaping[&test_stack()][&horizontal(font_face())][&FACE_TEXT.to_vec()].glyphs, []);
}

/// Varies each glyph's advance by language so tests can distinguish glyphs
/// rasterized under different tags.
struct LanguageRasterizer;

impl LanguageRasterizer {
    fn advance_for(language: Option<&str>) -> u32 {
        match language {
            None => 24,
            Some("ja") => 25,
            Some("zh-Hant") => 26,
            Some(_) => 27,
        }
    }
}

impl LocalGlyphRasterizer for LanguageRasterizer {
    fn rasterize_glyph(&self, _font_stack: &FontStack, glyph_id: GlyphID, language: Option<&str>) -> Option<Glyph> {
        let mut glyph = stub_glyph(glyph_id);
        glyph.metrics.advance = Self::advance_for(language);
        Some(glyph)
    }
}

/// Changing the store's language invalidates locally rasterized glyphs so they
/// re-rasterize under the new language, while keeping loaded PBF glyphs intact.
#[test]
fn changing_language_re_rasterizes_local_glyphs_and_preserves_pbf_glyphs() {
    let local_glyphs = LocalGlyphs { ideographs: true, chooser: None, rasterizer: Some(Arc::new(LanguageRasterizer)) };
    let fixture = Fixture::new(local_glyphs, ResponseType::Asynchronous);
    fixture.respond(serve(GLYPHS));
    fixture.glyphs().set_url(GLYPHS);

    let initial = fixture.answered(dependencies(&['a', '中']));
    let pbf_a = glyph(&initial, 'a').expect("PBF 'a'");
    let local_cjk = glyph(&initial, '中').expect("local '中'");
    assert_eq!(local_cjk.metrics.advance, 24);
    assert_eq!(fixture.requests(), 1);

    // Setting the same language keeps cached local glyphs.
    fixture.glyphs().set_language(None);
    let same = fixture.answered(dependencies(&['a', '中']));
    assert!(Arc::ptr_eq(&local_cjk, &glyph(&same, '中').expect("cached local '中'")));

    // Changing language re-rasterizes local glyphs without re-fetching PBFs.
    for (language, expected_advance) in [(Some("ja"), 25), (Some("zh-Hant"), 26), (None, 24)] {
        fixture.glyphs().set_language(language);
        let answer = fixture.answered(dependencies(&['a', '中']));
        assert!(Arc::ptr_eq(&pbf_a, &glyph(&answer, 'a').expect("PBF 'a' preserved")));
        assert_eq!(glyph(&answer, '中').expect("re-rasterized '中'").metrics.advance, expected_advance);
        assert_eq!(fixture.requests(), 1, "PBF range must not be re-requested");
    }
}

#[test]
fn label_languages_share_pbf_glyphs_and_cache_separate_local_forms() {
    let fixture = Fixture::new(local(LanguageRasterizer), ResponseType::Asynchronous);
    fixture.respond(serve(GLYPHS));
    fixture.glyphs().set_url(GLYPHS);
    let stack = test_stack();
    let mut deps = dependencies(&['a', '中']);
    for language in ["ja", "zh-Hant"] {
        let mut section = crate::text::SectionOptions::new(1.0, stack.clone(), GlyphFont::FontPBF, None);
        deps.record_section_glyphs(&mut section, Some(&Arc::from(language)), [gid('a'), gid('中')]);
    }
    let first = fixture.answered(deps.clone());
    let pbf = glyph(&first, 'a').unwrap();
    fixture.glyphs().set_language(Some("fr"));
    let second = fixture.answered(deps);
    assert_eq!(glyph(&second, '中').unwrap().metrics.advance, 27);
    for (language, advance) in [("ja", 25), ("zh-Hant", 26)] {
        let key = glyph_stack_hash(&stack, Some(language));
        let local = first.glyphs[&key][&gid('中')].as_ref().unwrap();
        assert_eq!(local.metrics.advance, advance);
        assert!(Arc::ptr_eq(local, second.glyphs[&key][&gid('中')].as_ref().unwrap()));
        assert!(Arc::ptr_eq(&pbf, second.glyphs[&key][&gid('a')].as_ref().unwrap()));
    }
    assert_eq!(fixture.requests(), 1);
}

#[test]
fn changing_language_updates_fallback_forms_and_retries_missing_local_glyphs() {
    struct JapaneseOnlyKatakana {
        calls: Mutex<Vec<(GlyphID, Option<String>)>>,
    }
    impl LocalGlyphRasterizer for JapaneseOnlyKatakana {
        fn rasterize_glyph(&self, _font_stack: &FontStack, glyph_id: GlyphID, language: Option<&str>) -> Option<Glyph> {
            self.calls.lock().push((glyph_id, language.map(str::to_owned)));
            (glyph_id.code == 'テ' as u16 && language == Some("ja")).then(|| {
                let mut glyph = stub_glyph(glyph_id);
                glyph.metrics.advance = 25;
                glyph
            })
        }
    }

    let rasterizer = Arc::new(JapaneseOnlyKatakana { calls: Mutex::default() });
    let local_glyphs = LocalGlyphs {
        ideographs: true,
        chooser: None,
        rasterizer: Some(Arc::<JapaneseOnlyKatakana>::clone(&rasterizer)),
    };
    let fixture =
        Fixture::with_all(local_glyphs, ResponseType::Synchronous, Arc::default(), Arc::new(LetterEngine::default()));
    let face = FontFace { font: font_face(), ..FontFace::new("", "app://face.ttf", vec![(0x4E2D, 0x4E2D)]) }
        .with_data(FontData::from(b"font".to_vec()));
    fixture.glyphs().set_font_faces(Some(Arc::new(vec![face])));
    fixture.glyphs().set_url("");

    let first = fixture.answered(dependencies(&['中', 'テ']));
    assert_eq!(glyph(&first, '中').unwrap().metrics.advance, u32::from('中'));
    assert!(glyph(&first, 'テ').is_none());

    fixture.glyphs().set_language(Some("ja"));
    let second = fixture.answered(dependencies(&['中', 'テ']));
    assert_eq!(glyph(&second, '中').unwrap().metrics.advance, u32::from('中') + 0x10);
    assert_eq!(glyph(&second, 'テ').expect("rasterized 'テ' under ja").metrics.advance, 25);
    assert_eq!(*rasterizer.calls.lock(), vec![(gid('テ'), None), (gid('テ'), Some("ja".to_owned()))]);
}

struct ColorEngine {
    outline_fallback: bool,
}

impl FontFaceEngine for ColorEngine {
    fn load(&self, font: GlyphFont, _: FontData, _: u16, _: bool) -> Option<Box<dyn FontFaceShaper>> {
        Some(Box::new(ColorShaper { font, outline_fallback: self.outline_fallback }))
    }
}

struct ColorShaper {
    font: GlyphFont,
    outline_fallback: bool,
}

impl FontFaceShaper for ColorShaper {
    fn shape(&self, text: &[char], _: ShapeDirection, _: Option<&str>, shaped: &mut ShapedText) {
        for (cluster, &c) in text.iter().enumerate() {
            shaped.glyphs.push(ShapedGlyph {
                id: GlyphID::with_type(c as u16, self.font),
                cluster: cluster as u16,
                flags: GlyphFlags::NONE,
                adjust: GlyphAdjust::new(0.0, 0.0, 24.0),
            });
        }
    }

    fn glyph_of(&self, c: char) -> Option<GlyphID> {
        Some(GlyphID::with_type(c as u16, self.font))
    }

    fn is_color_glyph(&self, _: GlyphID) -> bool {
        true
    }

    fn rasterize_sdf_batch(&self, ids: &[GlyphID]) -> Vec<Glyph> {
        ids.iter()
            .copied()
            .map(|glyph| {
                if self.outline_fallback {
                    super::to_sdf_with(stub_glyph(glyph), &mut super::SdfScratch::default())
                } else {
                    color_glyph(glyph)
                }
            })
            .collect()
    }
}

fn color_glyph(id: GlyphID) -> Glyph {
    Glyph {
        id,
        bitmap: crate::text::GlyphBitmap::Color(mln_style::bitmap::PremultipliedImage::from_vec(
            Size::new(10, 10),
            [255, 0, 0, 255].repeat(100),
        )),
        metrics: GlyphMetrics {
            width: 10,
            height: 10,
            texture_scale: [1.0, 1.0],
            paint: GlyphPaint::FIXED,
            ..Default::default()
        },
    }
}

fn color_fixture(engine: impl FontFaceEngine + 'static, stack: &str, response: ResponseType) -> Fixture {
    let fixture = Fixture::with_all(LocalGlyphs::default(), response, Arc::default(), Arc::new(engine));
    let face = FontFace { font: font_face(), ..FontFace::new(stack, "app://color.ttf", vec![(0, 0xFFFF)]) }
        .with_data(FontData::from(b"font".to_vec()));
    fixture.glyphs().set_font_faces(Some(Arc::new(vec![face])));
    fixture.glyphs().set_url("");
    fixture
}

fn color_dependencies(scales: u8) -> GlyphDependencies {
    let mut deps = GlyphDependencies::default();
    deps.record_pbf_glyphs(&test_stack(), 0, [GlyphID::with_type(0, font_face())]);
    deps.record_shape(test_stack(), horizontal(font_face()), vec!['a'], PaletteIndices::default(), scales);
    deps
}

#[test]
fn a_shaped_run_returns_each_palette_at_its_requested_scales() {
    let fixture = color_fixture(ColorEngine { outline_fallback: false }, "Test Stack", ResponseType::Synchronous);
    let mut deps = color_dependencies(1);
    let palette = PaletteIndices([2, u16::MAX, u16::MAX]);
    for scale in [2, 4] {
        deps.record_shape(test_stack(), horizontal(font_face()), vec!['a'], palette, scale);
    }
    let answer = fixture.answered(deps);
    let stack = font_stack_hash(&test_stack());
    let id = GlyphID::with_type(u16::from(b'a'), font_face());
    let plain = &answer.color_glyphs[&stack];
    let tinted = &answer.color_glyphs[&palette.stack(stack)];
    assert!(plain.contains_key(&(id, 1)));
    assert!(!plain.contains_key(&(id, 2)));
    assert!(!tinted.contains_key(&(id, 1)));
    assert!(tinted.contains_key(&(id, 2)));
    assert!(tinted.contains_key(&(id, 4)));
}

#[test]
fn color_glyph_outline_fallback_stays_scale_scoped() {
    use crate::draw::dynamic_texture_atlas::DynamicTextureAtlas;
    use crate::image::image_store::ImageMap;

    let fixture = color_fixture(ColorEngine { outline_fallback: true }, "Test Stack", ResponseType::Synchronous);
    let answer = fixture.answered(color_dependencies(2));
    let stack_hash = font_stack_hash(&test_stack());
    let mono_id = GlyphID::with_type(u16::from(b'a'), font_face());
    assert!(
        !answer.glyphs.get(&stack_hash).is_some_and(|m| m.contains_key(&mono_id)),
        "scale-scoped alpha fallback must not enter unqualified monochrome map"
    );
    let fallback = answer.color_glyphs[&stack_hash].get(&(mono_id, 2)).expect("scale-scoped fallback");
    assert!(!fallback.metrics.paint.is_color());
    assert!(fallback.bitmap.as_alpha().is_some());

    // Packing routes the alpha fallback to the alpha page (not RGBA) and
    // records it only for the requested scale, not other scales.
    let mut atlas = DynamicTextureAtlas::new(512);
    let (glyph_page, _) =
        atlas.pack_tile(&answer.glyphs, &answer.color_glyphs, &ImageMap::default(), &ImageMap::default());
    let pos_2x = glyph_page.positions.for_stack(stack_hash).lookup(mono_id, 2).expect("2x fallback packed");
    assert!(!pos_2x.metrics.paint.is_color(), "fallback must pack as an alpha SDF glyph");
    assert!(pos_2x.rect.w > 0 && pos_2x.rect.h > 0);
    assert!(
        !glyph_page.positions.for_stack(stack_hash).has_glyph(mono_id, 4),
        "fallback at 2x must not satisfy a later 4x request"
    );
}

#[cfg(feature = "font-face-shaper")]
#[test]
fn tiles_share_the_atlas_bin_of_a_local_color_fallback() {
    use crate::draw::dynamic_texture_atlas::DynamicTextureAtlas;
    use crate::image::image_store::ImageMap;
    use crate::text::glyph::DEFAULT_COLOR_SCALE;

    let fixture = Fixture::new(LocalGlyphs::default(), ResponseType::Synchronous);
    let font = include_bytes!("../../tests/fixtures/colr-mvg.ttf");
    let face = FontFace::fallback("app://color.ttf", vec![(0, 0xFFFF)]).with_data(font.to_vec().into());
    fixture.glyphs().set_font_faces(Some(Arc::new(vec![face])));
    fixture.glyphs().set_url("");

    let mut atlas = DynamicTextureAtlas::new(512);
    let mut tile = || {
        let answer = fixture.answered(dependencies(&['V']));
        let (glyphs, images) =
            atlas.pack_tile(&answer.glyphs, &answer.color_glyphs, &ImageMap::new(), &ImageMap::new());
        let pos =
            glyphs.positions.for_stack(font_stack_hash(&test_stack())).lookup(gid('V'), DEFAULT_COLOR_SCALE).unwrap();
        assert!(pos.metrics.paint.is_color());
        (images.lease, pos.rect)
    };
    let (first, a) = tile();
    let (second, b) = tile();
    assert_eq!(first.page(), second.page());
    assert_eq!(a, b);
}

#[test]
fn pbf_recovery_clears_color_stand_in_and_uses_recovered_pbf_glyph() {
    use crate::text::glyph::DEFAULT_COLOR_SCALE;

    let fixture = color_fixture(ColorEngine { outline_fallback: false }, "", ResponseType::Asynchronous);
    fixture.glyphs().set_url(GLYPHS);

    // First request: PBF range fails -> falls back to color face stand-in.
    fixture.respond(|_| Some(failure(Reason::Other)));
    let first = fixture.answered(dependencies(&['a']));
    let stack_hash = font_stack_hash(&test_stack());
    assert!(
        first.color_glyphs.get(&stack_hash).is_some_and(|m| m.contains_key(&(gid('a'), DEFAULT_COLOR_SCALE))),
        "failed PBF falls back to color stand-in"
    );

    // Second request: PBF range recovers -> stale color stand-in is cleared and
    // the recovered monochrome PBF glyph is returned.
    fixture.respond(serve(GLYPHS));
    let second = fixture.answered(dependencies(&['a']));
    assert!(
        second.color_glyphs.get(&stack_hash).is_none_or(BTreeMap::is_empty),
        "recovered PBF clears stale color stand-in"
    );
    let recovered = glyph(&second, 'a').expect("recovered PBF glyph");
    assert!(!recovered.metrics.paint.is_color());
}

#[test]
fn color_glyph_cache_evicts_least_recently_used_entries_within_byte_budget() {
    use super::ColorGlyphCache;
    use crate::text::GlyphBitmap;

    let mut cache = ColorGlyphCache::new(400);
    let make_glyph = |code: u16, pixels: u32| {
        Arc::new(Glyph {
            id: GlyphID::with_type(code, font_face()),
            bitmap: GlyphBitmap::Color(mln_style::bitmap::PremultipliedImage::from_vec(
                Size::new(pixels, 1),
                vec![255; (pixels * 4) as usize],
            )),
            metrics: GlyphMetrics { paint: GlyphPaint::FIXED, ..Default::default() },
        })
    };
    let k1 = (GlyphID::with_type(1, font_face()), 1u8, PaletteIndices::default());
    let k2 = (GlyphID::with_type(1, font_face()), 2u8, PaletteIndices::default());
    let k3 = (GlyphID::with_type(1, font_face()), 4u8, PaletteIndices::default());

    // Each glyph bitmap is 200 bytes (50 RGBA pixels). Budget = 400 bytes -> holds 2 entries.
    cache.insert(k1, make_glyph(1, 50));
    cache.insert(k2, make_glyph(1, 50));
    assert_eq!(cache.len(), 2);
    assert_eq!(cache.bytes(), 400);

    // Touch k1 so k2 becomes the least recently used entry.
    assert!(cache.get(k1).is_some());

    // Inserting k3 evicts k2 (LRU) and retains k1 + k3 within the 400-byte budget.
    cache.insert(k3, make_glyph(1, 50));
    assert_eq!(cache.len(), 2);
    assert_eq!(cache.bytes(), 400);
    assert!(cache.contains_key(k1));
    assert!(!cache.contains_key(k2));
    assert!(cache.contains_key(k3));

    // Empty / small fallback entries still charge a minimum footprint so their
    // count stays bounded by the budget.
    let empty_glyph = Arc::new(Glyph {
        id: GlyphID::with_type(9, font_face()),
        bitmap: GlyphBitmap::default(),
        metrics: GlyphMetrics::default(),
    });
    let mut small_cache = ColorGlyphCache::new(128);
    small_cache.insert(k1, Arc::clone(&empty_glyph));
    small_cache.insert(k2, Arc::clone(&empty_glyph));
    small_cache.insert(k3, Arc::clone(&empty_glyph));
    assert_eq!(small_cache.len(), 2, "empty entries must be charged and evicted within budget");
    assert_eq!(small_cache.bytes(), 128);
    assert!(!small_cache.contains_key(k1));

    // Lowering the budget evicts down to a single entry.
    cache.set_budget(200);
    assert_eq!(cache.len(), 1);
    assert_eq!(cache.bytes(), 200);
    assert!(cache.contains_key(k3));
}

/// Even when a single tile's color glyph batch exceeds the LRU cache budget,
/// every requested scale is returned in the resolve answer instead of being
/// dropped by mid-batch eviction.
#[test]
fn color_glyph_resolve_returns_complete_batch_even_when_exceeding_cache_budget() {
    let fixture = color_fixture(ColorEngine { outline_fallback: false }, "Test Stack", ResponseType::Synchronous);
    // One 10 × 10 RGBA image fits, but the tile needs three scales.
    fixture.glyphs().set_color_cache_budget(400);
    let answer = fixture.answered(color_dependencies(1 | 2 | 4));
    let stack_hash = font_stack_hash(&test_stack());
    let id = GlyphID::with_type(u16::from(b'a'), font_face());
    let color_map = &answer.color_glyphs[&stack_hash];
    for scale in [1u8, 2, 4] {
        assert!(
            color_map.contains_key(&(id, scale)),
            "scale {scale} must not be dropped when batch exceeds LRU budget"
        );
    }
}

#[test]
fn a_color_glyph_in_a_default_scale_batch_packs_onto_the_rgba_page() {
    use crate::draw::dynamic_texture_atlas::DynamicTextureAtlas;
    use crate::image::image_store::ImageMap;

    struct MixedShaper {
        font: GlyphFont,
    }
    impl FontFaceShaper for MixedShaper {
        fn shape(&self, text: &[char], _: ShapeDirection, _: Option<&str>, shaped: &mut ShapedText) {
            for (cluster, &c) in text.iter().enumerate() {
                shaped.glyphs.push(ShapedGlyph {
                    id: GlyphID::with_type(c as u16, self.font),
                    cluster: cluster as u16,
                    flags: GlyphFlags::NONE,
                    adjust: GlyphAdjust::new(0.0, 0.0, 24.0),
                });
            }
        }
        fn glyph_of(&self, c: char) -> Option<GlyphID> {
            Some(GlyphID::with_type(c as u16, self.font))
        }
        fn rasterize_sdf_batch(&self, ids: &[GlyphID]) -> Vec<Glyph> {
            ids.iter().copied().map(color_glyph).collect()
        }
    }
    struct MixedEngine;
    impl FontFaceEngine for MixedEngine {
        fn load(&self, font: GlyphFont, _: FontData, _: u16, _: bool) -> Option<Box<dyn FontFaceShaper>> {
            Some(Box::new(MixedShaper { font }))
        }
    }

    let fixture = color_fixture(MixedEngine, "Test Stack", ResponseType::Synchronous);
    let answer = fixture.answered(color_dependencies(2));
    let stack_hash = font_stack_hash(&test_stack());
    let id = GlyphID::with_type(u16::from(b'a'), font_face());
    let mut atlas = DynamicTextureAtlas::new(512);
    let (glyph_page, image_page) =
        atlas.pack_tile(&answer.glyphs, &answer.color_glyphs, &ImageMap::default(), &ImageMap::default());
    let pos = glyph_page.positions.for_stack(stack_hash).lookup(id, 2).expect("color glyph packed");
    assert!(pos.metrics.paint.is_color());
    assert!(pos.rect.w > 0 && pos.rect.h > 0);
    assert_eq!(image_page.lease.texture_handles().len(), 1);
}

#[test]
fn missing_mark_in_primary_face_falls_back_whole_cluster_per_font_stack() {
    struct MarkShaper {
        font: GlyphFont,
        has_marks: bool,
    }
    impl FontFaceShaper for MarkShaper {
        fn shape(&self, text: &[char], _: ShapeDirection, _: Option<&str>, shaped: &mut ShapedText) {
            let mut cluster = 0u16;
            for (i, &c) in text.iter().enumerate() {
                let is_mark = c == '\u{0301}';
                if !is_mark {
                    cluster = i as u16;
                }
                let code = if is_mark && !self.has_marks { 0 } else { c as u16 };
                shaped.glyphs.push(ShapedGlyph {
                    id: GlyphID::with_type(code, self.font),
                    cluster,
                    flags: GlyphFlags::NONE,
                    adjust: GlyphAdjust::new(0.0, 0.0, if is_mark { 0.0 } else { 12.0 }),
                });
            }
        }
        fn glyph_of(&self, c: char) -> Option<GlyphID> {
            (self.has_marks || c != '\u{0301}').then(|| GlyphID::with_type(c as u16, self.font))
        }
        fn rasterize_sdf_batch(&self, ids: &[GlyphID]) -> Vec<Glyph> {
            ids.iter().copied().map(stub_glyph).collect()
        }
    }
    struct MarkEngine {
        primary: GlyphFont,
    }
    impl FontFaceEngine for MarkEngine {
        fn load(&self, font: GlyphFont, _: FontData, _: u16, _: bool) -> Option<Box<dyn FontFaceShaper>> {
            Some(Box::new(MarkShaper { font, has_marks: font != self.primary }))
        }
    }

    let primary = FontFace::new("Limited", "local://limited.ttf", vec![(0, 0x10_FFFF)]);
    let fallback_a = FontFace::new("FallbackA", "local://fallback-a.ttf", vec![(0, 0x10_FFFF)]);
    let fallback_b = FontFace::new("FallbackB", "local://fallback-b.ttf", vec![(0, 0x10_FFFF)]);
    let (primary_font, fb_a_font, fb_b_font) = (primary.font, fallback_a.font, fallback_b.font);

    let fixture = Fixture::with_all(
        LocalGlyphs::default(),
        ResponseType::Synchronous,
        Arc::default(),
        Arc::new(MarkEngine { primary: primary_font }),
    );
    fixture.glyphs().set_font_faces(Some(Arc::new(vec![primary, fallback_a, fallback_b])));
    fixture.glyphs().set_url("");
    fixture.respond(|_| Some(data(Arc::new(b"font".to_vec()))));

    let text: Vec<char> = "HI\u{0301}".chars().collect();
    let stack_a = vec!["Limited".to_owned(), "FallbackA".to_owned()];
    let stack_b = vec!["Limited".to_owned(), "FallbackB".to_owned()];
    let make_deps = |stack: &FontStack| {
        let mut deps = GlyphDependencies::default();
        deps.record_pbf_glyphs(stack, 0, [GlyphID::with_type(0, primary_font)]);
        deps.shapes
            .entry(stack.clone())
            .or_default()
            .entry(horizontal(primary_font))
            .or_default()
            .insert(text.clone(), 0.into());
        deps
    };

    let answer_a = fixture.answered(make_deps(&stack_a));
    let glyphs_a: Vec<GlyphID> =
        answer_a.shaping[&stack_a][&horizontal(primary_font)][&text].glyphs.iter().map(|g| g.id).collect();
    // 'H' stays on Limited, while 'I' and '\u{0301}' both come from FallbackA.
    assert_eq!(
        glyphs_a,
        [
            GlyphID::with_type(u16::from(b'H'), primary_font),
            GlyphID::with_type(u16::from(b'I'), fb_a_font),
            GlyphID::with_type(0x0301, fb_a_font),
        ]
    );

    // A second stack sharing `Limited` but using `FallbackB` gets FallbackB's
    // glyphs rather than reusing stack A's cached shaping.
    let answer_b = fixture.answered(make_deps(&stack_b));
    let glyphs_b: Vec<GlyphID> =
        answer_b.shaping[&stack_b][&horizontal(primary_font)][&text].glyphs.iter().map(|g| g.id).collect();
    assert_eq!(
        glyphs_b,
        [
            GlyphID::with_type(u16::from(b'H'), primary_font),
            GlyphID::with_type(u16::from(b'I'), fb_b_font),
            GlyphID::with_type(0x0301, fb_b_font),
        ]
    );
}

#[test]
fn async_shaper_upgrade_replaces_ids_handles_failure_and_ignores_stale_epochs() {
    thread_local! {
        static HELD_UPGRADE: RefCell<Option<ShaperCallback>> = const { RefCell::new(None) };
    }

    #[derive(Clone, Copy)]
    enum UpgradeMode {
        Succeed,
        Fail,
        Defer,
    }

    struct UpgradingShaper {
        font: GlyphFont,
        base: u16,
        mode: UpgradeMode,
        upgrades: Arc<AtomicUsize>,
    }

    impl FontFaceShaper for UpgradingShaper {
        fn shape(&self, text: &[char], _: ShapeDirection, _: Option<&str>, shaped: &mut ShapedText) {
            for (i, &c) in text.iter().enumerate() {
                shaped.glyphs.push(ShapedGlyph {
                    id: GlyphID::with_type(self.base + (c as u16 % 50), self.font),
                    cluster: i as u16,
                    flags: GlyphFlags::NONE,
                    adjust: GlyphAdjust::new(0.0, 0.0, 12.0),
                });
            }
        }
        fn glyph_of(&self, c: char) -> Option<GlyphID> {
            Some(GlyphID::with_type(self.base + (c as u16 % 50), self.font))
        }
        fn rasterize_sdf_batch(&self, ids: &[GlyphID]) -> Vec<Glyph> {
            ids.iter().copied().map(stub_glyph).collect()
        }
        fn needs_upgrade(&self, text: &[char], direction: ShapeDirection, _: Option<&str>) -> bool {
            self.base == 100 && (direction != ShapeDirection::LeftToRight || text.contains(&'\u{0627}'))
        }
        fn upgrade_async(&self, done: ShaperCallback) {
            self.upgrades.fetch_add(1, Ordering::Relaxed);
            match self.mode {
                UpgradeMode::Succeed => done(Some(Box::new(Self { base: 200, ..self.clone_meta() }))),
                UpgradeMode::Fail => done(None),
                UpgradeMode::Defer => HELD_UPGRADE.with(|cell| *cell.borrow_mut() = Some(done)),
            }
        }
    }

    impl UpgradingShaper {
        fn clone_meta(&self) -> Self {
            Self { font: self.font, base: self.base, mode: self.mode, upgrades: Arc::clone(&self.upgrades) }
        }
    }

    struct UpgradingEngine {
        mode: UpgradeMode,
        base: AtomicUsize,
        upgrades: Arc<AtomicUsize>,
    }

    impl FontFaceEngine for UpgradingEngine {
        fn supports_async_load(&self) -> bool {
            true
        }
        fn load_async(&self, font: GlyphFont, _: FontData, _: FontFaceLoadOptions, done: ShaperCallback) {
            let base = self.base.load(Ordering::Relaxed) as u16;
            done(Some(Box::new(UpgradingShaper { font, base, mode: self.mode, upgrades: Arc::clone(&self.upgrades) })));
        }
    }

    let make_deps = |stack: &FontStack, font: GlyphFont, text: &str| {
        let mut deps = GlyphDependencies::default();
        deps.record_pbf_glyphs(stack, 0, [GlyphID::with_type(0, font)]);
        deps.shapes
            .entry(stack.clone())
            .or_default()
            .entry(horizontal(font))
            .or_default()
            .insert(text.chars().collect(), 0.into());
        deps
    };
    let first_id = |res: &ResolvedGlyphs, stack: &FontStack, font: GlyphFont, text: &str| {
        res.shaping[stack][&horizontal(font)][&text.chars().collect::<Vec<_>>()].glyphs[0].id
    };

    // 1. Simple Latin stays on fast path; Arabic upgrades and invalidates cached IDs/bitmaps.
    let upgrades = Arc::new(AtomicUsize::new(0));
    let face =
        FontFace::new("Tiered", "local://a.woff2", vec![(0, 0x10_FFFF)]).with_data(FontData::from(b"a".to_vec()));
    let font = face.font;
    let stack = vec!["Tiered".to_owned()];
    let fixture = Fixture::with_all(
        LocalGlyphs::default(),
        ResponseType::Synchronous,
        Arc::default(),
        Arc::new(UpgradingEngine {
            mode: UpgradeMode::Succeed,
            base: AtomicUsize::new(100),
            upgrades: Arc::clone(&upgrades),
        }),
    );
    fixture.glyphs().set_url("");
    fixture.glyphs().set_font_faces(Some(Arc::new(vec![face])));

    assert_eq!(
        first_id(&fixture.answered(make_deps(&stack, font, "A")), &stack, font, "A").code,
        100 + ('A' as u16 % 50)
    );
    assert_eq!(upgrades.load(Ordering::Relaxed), 0);

    assert_eq!(
        first_id(&fixture.answered(make_deps(&stack, font, "\u{0627}")), &stack, font, "\u{0627}").code,
        200 + (0x0627 % 50)
    );
    assert_eq!(upgrades.load(Ordering::Relaxed), 1);

    let latin_after = fixture.answered(make_deps(&stack, font, "A"));
    let latin_id = first_id(&latin_after, &stack, font, "A");
    assert_eq!(latin_id.code, 200 + ('A' as u16 % 50));
    assert!(latin_after.glyphs[&font_stack_hash(&stack)][&latin_id].is_some());

    // 2. Failed upgrade falls back once without looping.
    let failed_upgrades = Arc::new(AtomicUsize::new(0));
    let fail_face =
        FontFace::new("Fail", "local://f.woff2", vec![(0, 0x10_FFFF)]).with_data(FontData::from(b"f".to_vec()));
    let fail_font = fail_face.font;
    let fail_stack = vec!["Fail".to_owned()];
    let fixture_fail = Fixture::with_all(
        LocalGlyphs::default(),
        ResponseType::Synchronous,
        Arc::default(),
        Arc::new(UpgradingEngine {
            mode: UpgradeMode::Fail,
            base: AtomicUsize::new(100),
            upgrades: Arc::clone(&failed_upgrades),
        }),
    );
    fixture_fail.glyphs().set_url("");
    fixture_fail.glyphs().set_font_faces(Some(Arc::new(vec![fail_face])));
    let fallback = fixture_fail.answered(make_deps(&fail_stack, fail_font, "\u{0627}"));
    assert_eq!(first_id(&fallback, &fail_stack, fail_font, "\u{0627}").code, 100 + (0x0627 % 50));
    assert_eq!(failed_upgrades.load(Ordering::Relaxed), 1);

    // 3. Stale upgrade from an earlier style_epoch is ignored after style switch.
    let stale_upgrades = Arc::new(AtomicUsize::new(0));
    let engine = Arc::new(UpgradingEngine {
        mode: UpgradeMode::Defer,
        base: AtomicUsize::new(100),
        upgrades: Arc::clone(&stale_upgrades),
    });
    let face_a =
        FontFace::new("Face", "local://a.woff2", vec![(0, 0x10_FFFF)]).with_data(FontData::from(b"a".to_vec()));
    let mut face_b =
        FontFace::new("Face", "local://b.woff2", vec![(0, 0x10_FFFF)]).with_data(FontData::from(b"b".to_vec()));
    face_b.font = face_a.font;
    let slot = face_a.font;
    let face_stack = vec!["Face".to_owned()];
    let fixture_stale = Fixture::with_all(
        LocalGlyphs::default(),
        ResponseType::Synchronous,
        Arc::default(),
        Arc::<UpgradingEngine>::clone(&engine),
    );
    fixture_stale.glyphs().set_url("");
    fixture_stale.glyphs().set_font_faces(Some(Arc::new(vec![face_a])));
    fixture_stale.request(make_deps(&face_stack, slot, "\u{0627}"));
    fixture_stale.turn();
    let stale_cb = HELD_UPGRADE.with(|cell| cell.borrow_mut().take()).expect("upgrade should be in flight");

    fixture_stale.store.waits.borrow_mut().clear();
    engine.base.store(300, Ordering::Relaxed);
    fixture_stale.glyphs().set_font_faces(Some(Arc::new(vec![face_b])));
    stale_cb(Some(Box::new(UpgradingShaper {
        font: slot,
        base: 900,
        mode: UpgradeMode::Defer,
        upgrades: stale_upgrades,
    })));
    fixture_stale.turn();
    let after_switch = fixture_stale.answered(make_deps(&face_stack, slot, "A"));
    assert_eq!(first_id(&after_switch, &face_stack, slot, "A").code, 300 + ('A' as u16 % 50));
}
