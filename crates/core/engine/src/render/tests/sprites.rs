//! A layer without a tile layout requests a provider image directly.
use std::sync::Arc;
use std::time::Duration;

use mln_plugin::{PreparedSprite, SpriteInstance, SpritePlugin, SpriteRenderCx, SpriteRequest, StyleImageInfo};
use mln_style::Style;
use mln_style::layer::{SourceKind, StyleLayerType};
use mln_style::size::Size;

use super::{TestRenderer, update_parameters};
use crate::RegistryBuilder;
use crate::camera::ConstrainMode;
use crate::camera::transform::Transform;
use crate::image::ImageType;
use crate::layer::{FrameTile, Layer, LayerValues, NoTiles, UpdateCx};
use crate::map::MapMode;
use crate::render::events::{RenderMode, RendererEvent, Repaint};
use crate::storage::stub_file_source::{ResponseType, StubFileSource};

#[derive(Default)]
struct Pattern;
impl StyleLayerType for Pattern {
    fn schema(&self) -> &mln_style::property::LayerSchema {
        static SCHEMA: mln_style::property::LayerSchema =
            mln_style::static_layer_schema!("test.pattern", SourceKind::None, false, &[], &[], &[], &[]);
        &SCHEMA
    }
}

impl Layer for Pattern {
    type Style = Self;
    type Input = NoTiles;
    type Tile = ();
    fn new(_: &LayerValues) -> Self {
        Self
    }
    fn update(&mut self, mut cx: UpdateCx<'_, '_>, _: &[FrameTile<'_, Self>]) {
        let _ = cx.style_image("status:live", ImageType::Pattern);
    }
}

struct Signal(bool);
impl SpritePlugin for Signal {
    fn name(&self) -> &'static str {
        "test.signal"
    }
    fn prepare(&self, _: SpriteRequest<'_>) -> mln_plugin::Result<PreparedSprite> {
        Ok(PreparedSprite::Render {
            info: StyleImageInfo { width: 1, height: 1, pixel_ratio: 1., sdf: false },
            recipe: Vec::new(),
        })
    }
    fn create_instance(&self, _: StyleImageInfo, _: &[u8]) -> mln_plugin::Result<Box<dyn SpriteInstance>> {
        Ok(Box::new(Animation { step: 0, fail: self.0 }))
    }
}
struct Animation {
    step: u8,
    fail: bool,
}
impl SpriteInstance for Animation {
    fn render(&mut self, cx: &mut SpriteRenderCx<'_>) -> mln_plugin::Result<()> {
        if self.fail {
            return cx.write_pixels(&[]);
        }
        match self.step {
            0 => cx.request_repaint_after_ns(100_000_000),
            1 => cx.request_repaint(),
            _ => {}
        }
        self.step += 1;
        cx.write_pixels(&[self.step, 0, 0, 255])
    }
}

fn signal_style(fail: bool, asset: &str) -> (Arc<crate::Registry>, Arc<Style>) {
    let mut builder = RegistryBuilder::new();
    mln_style::expression::functions::register_builtin_functions(builder.functions_mut()).unwrap();
    builder.add_layer_type::<Pattern>().unwrap();
    builder.add_sprite_plugin(Signal(fail)).unwrap();
    let registry = builder.build();
    let mut style = Arc::new(
        Style::from_json(
            registry.style(),
            r#"{
                "version": 8,
                "sprite": [{
                    "id": "status",
                    "org.maplibre.mlnrs:type": "test.signal",
                    "org.maplibre.mlnrs:assets": {"live": ASSET}
                }],
                "sources": {},
                "layers": []
            }"#
            .replace("ASSET", asset),
        )
        .unwrap(),
    );
    let layer =
        mln_style::layer::LayerStyle::new(mln_style::layer::style_entry::<Pattern>(), "p".into(), String::new());
    Arc::make_mut(&mut style)
        .apply(mln_style::Edit::AddLayer {
            layer: mln_style::Layer::from_style(Arc::new(layer), registry.style()),
            before: None,
        })
        .unwrap();
    (registry, style)
}

fn signal(start: mln_style::time::Instant, fail: bool) -> impl FnMut(u64, bool) -> (Repaint, bool) {
    let (registry, mut style) = signal_style(fail, "{}");
    let pool = crate::exec::pool::Pool::local();
    let size = Size::new(64, 64);
    let mut renderer = TestRenderer::with_registry(size, registry, &pool);
    let mut transform = Transform::new(ConstrainMode::HeightOnly);
    transform.resize(size).unwrap();
    let mut shown = true;
    move |ms, visible| {
        if shown != visible {
            Arc::make_mut(&mut style)
                .set_layer_property_json("p", "visibility", if visible { r#""visible""# } else { r#""none""# })
                .unwrap();
            shown = visible;
        }
        let mut params = update_parameters(Arc::clone(&style), transform.view().clone(), MapMode::Continuous);
        params.time_point = Some(start + Duration::from_millis(ms));
        params.fade_duration = Some(Duration::ZERO);
        let params = Arc::new(params);
        let mut missing = false;
        for _ in 0..12 {
            for event in renderer.frame(&params) {
                match event {
                    RendererEvent::StyleImageMissing(name) => missing |= name == "status:live",
                    RendererEvent::RenderFrameFinished { mode: RenderMode::Full, repaint, error, .. } => {
                        assert_eq!(error, None);
                        return (repaint, missing);
                    }
                    _ => {}
                }
            }
            pool.run_all();
        }
        panic!("sprite never settled")
    }
}

#[test]
fn only_visible_sprites_schedule_frames_and_resume_at_the_current_time() {
    let start = crate::tests::start_time();
    let mut frame = signal(start, false);
    let due = Repaint::At(start + Duration::from_millis(100));
    assert_eq!(frame(0, true), (due, false));
    assert_eq!(frame(50, true), (due, false));
    assert_eq!(frame(120, false), (Repaint::Idle, false));
    assert_eq!(frame(500, true), (Repaint::Now, false));
    assert_eq!(frame(516, true), (Repaint::Idle, false));
    assert_eq!(frame(532, true), (Repaint::Idle, false));
}

#[test]
fn invalid_first_frame_resolves_as_missing_and_stops_retrying() {
    let mut frame = signal(crate::tests::start_time(), true);
    assert_eq!(frame(0, true), (Repaint::Idle, true));
    assert_eq!(frame(16, true), (Repaint::Idle, false));
}

#[test]
fn hiding_the_last_layer_waiting_on_a_sprite_releases_the_fetch_and_completes_the_frame() {
    let (registry, mut style) = signal_style(false, r#"{"url":"https://example.org/live"}"#);
    let pool = crate::exec::pool::Pool::local();
    let size = Size::new(64, 64);
    let mut renderer = TestRenderer::with_registry(size, registry, &pool);
    let mut transform = Transform::new(ConstrainMode::HeightOnly);
    transform.resize(size).unwrap();
    let files = Arc::new(StubFileSource::new(ResponseType::Manual));
    let mut params = update_parameters(Arc::clone(&style), transform.view().clone(), MapMode::Continuous);
    params.file_source = Some(Arc::<StubFileSource>::clone(&files));
    params.time_point = Some(crate::tests::start_time());
    let mut params = Arc::new(params);
    renderer.frame(&params);
    renderer.frame(&params);
    assert_eq!(files.held().len(), 1);
    Arc::make_mut(&mut style).set_layer_property_json("p", "visibility", r#""none""#).unwrap();
    Arc::make_mut(&mut params).style = style;
    let events = renderer.frame(&params);
    assert!(files.held().is_empty());
    assert!(
        events.iter().any(|event| matches!(event, RendererEvent::RenderFrameFinished { mode: RenderMode::Full, .. }))
    );
}

#[test]
fn a_new_still_retries_a_temporarily_unavailable_pattern() {
    use crate::storage::Response;
    use crate::storage::response::{Reason, ResourceError};

    let (registry, style) = signal_style(false, r#"{"url":"https://example.org/live"}"#);
    let pool = crate::exec::pool::Pool::local();
    let size = Size::new(64, 64);
    let mut renderer = TestRenderer::with_registry(size, registry, &pool);
    let mut transform = Transform::new(ConstrainMode::HeightOnly);
    transform.resize(size).unwrap();
    let files = Arc::new(StubFileSource::new(ResponseType::Synchronous));
    let mut params = update_parameters(style, transform.view().clone(), MapMode::Static);
    params.file_source = Some(Arc::<StubFileSource>::clone(&files));
    params.still_image = Some(super::still(1));
    files.set_global_response(|_| Some(Response::error(ResourceError::new(Reason::Connection, "offline"))));
    super::draw_whole_map(&mut renderer, &pool, params.clone());
    files.set_global_response(|_| None);
    // An unanswered retry must hold the next still until its file arrives.
    params.still_image = Some(super::still(2));
    let params = Arc::new(params);
    let events = renderer.try_frame(&params).1;
    assert!(
        !events.iter().any(|event| matches!(event, RendererEvent::RenderFrameFinished { mode: RenderMode::Full, .. }))
    );
    assert_eq!(files.held().len(), 1);
    files.respond_held(|_| Some(Response::ok(Arc::new(vec![1]))));
    super::draw_whole_map(&mut renderer, &pool, (*params).clone());
}

const CACHED_LOOKUP_PROPERTIES: &[mln_plugin::PropertyDesc<'static>] = &[
    mln_plugin::PropertyDesc::paint("icon", mln_plugin::PropertyDefault::String("icons:badge")).with_transitions(false),
    mln_plugin::PropertyDesc::paint("scale", mln_plugin::PropertyDefault::Float(1.0)).with_transitions(false),
];

struct CachedLookupPlugin {
    drapes: bool,
    prepare_calls: Arc<std::sync::atomic::AtomicUsize>,
    resolved_ratio: Arc<parking_lot::Mutex<Option<f32>>>,
}

struct CachedLookupInstance {
    prepare_calls: Arc<std::sync::atomic::AtomicUsize>,
    resolved_ratio: Arc<parking_lot::Mutex<Option<f32>>>,
    cached_name: String,
    cached_version: Option<u64>,
    cached: Option<(StyleImageInfo, mln_plugin::Texture)>,
}

impl mln_plugin::LayerPlugin for CachedLookupPlugin {
    type Instance = CachedLookupInstance;

    fn desc(&self) -> mln_plugin::LayerDesc<'_> {
        let mut desc = mln_plugin::LayerDesc::new("test.cached-sprite", mln_plugin::LayerInput::Frame);
        desc.terrain_mode = if self.drapes { mln_plugin::TerrainMode::Drapes } else { mln_plugin::TerrainMode::Flat };
        desc.properties = CACHED_LOOKUP_PROPERTIES;
        desc
    }

    fn create_instance(&self, _: mln_plugin::EvaluatedLayer<'_>) -> mln_plugin::Result<Self::Instance> {
        Ok(CachedLookupInstance {
            prepare_calls: Arc::clone(&self.prepare_calls),
            resolved_ratio: Arc::clone(&self.resolved_ratio),
            cached_name: String::new(),
            cached_version: None,
            cached: None,
        })
    }
}

impl mln_plugin::LayerInstance for CachedLookupInstance {
    type TileResources = ();

    fn evaluate(&mut self, _: mln_plugin::EvaluateCx<'_>) -> mln_plugin::Evaluation {
        mln_plugin::Evaluation::passes(mln_plugin::RenderPasses::TRANSLUCENT)
    }

    fn prepare(&mut self, cx: &mut mln_plugin::PrepareCx<'_, ()>, _: &mut mln_plugin::Draws<'_>) {
        self.prepare_calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let name = cx.evaluated().paint_str(0).unwrap_or("").to_owned();
        if name.is_empty() {
            self.cached_name.clear();
            self.cached_version = None;
            self.cached = None;
            return;
        }
        let version = cx.style_image_version();
        if self.cached_name == name && self.cached_version == Some(version) {
            return;
        }
        self.cached_name = name;
        self.cached_version = Some(version);
        let Some(info) = cx.style_image_info(&self.cached_name) else {
            self.cached = None;
            return;
        };
        let Some(texture) = cx.style_image_texture(&self.cached_name) else {
            self.cached = None;
            return;
        };
        *self.resolved_ratio.lock() = Some(info.pixel_ratio);
        self.cached = Some((info, texture));
    }
}

struct DensityPixels;
impl SpritePlugin for DensityPixels {
    fn name(&self) -> &'static str {
        "test.density"
    }

    fn prepare(&self, request: SpriteRequest<'_>) -> mln_plugin::Result<PreparedSprite> {
        let side = (request.density.round() as u32).max(1);
        Ok(PreparedSprite::Pixels {
            info: StyleImageInfo { width: side, height: side, pixel_ratio: side as f32, sdf: false },
            rgba: vec![255; (side * side * 4) as usize],
        })
    }
}

#[test]
fn miss_caching_plugin_keeps_fetch_alive_cancels_on_hide_restarts_on_show_and_upgrades_scale() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use crate::storage::Response;

    let prepare_calls = Arc::new(AtomicUsize::new(0));
    let resolved_ratio = Arc::new(parking_lot::Mutex::new(None));
    let mut builder = RegistryBuilder::new();
    mln_style::expression::functions::register_builtin_functions(builder.functions_mut()).unwrap();
    builder
        .add_layer_plugin(CachedLookupPlugin {
            drapes: false,
            prepare_calls: Arc::clone(&prepare_calls),
            resolved_ratio: Arc::clone(&resolved_ratio),
        })
        .unwrap();
    builder.add_sprite_plugin(DensityPixels).unwrap();
    let registry = builder.build();
    let mut style = Arc::new(
        Style::from_json(
            registry.style(),
            r#"{
                "version": 8,
                "sprite": [{
                    "id": "icons",
                    "org.maplibre.mlnrs:type": "test.density",
                    "org.maplibre.mlnrs:assets": {"badge": {"url": "https://example.org/badge.bin"}}
                }],
                "sources": {},
                "layers": [{"id": "plugin", "type": "test.cached-sprite"}]
            }"#,
        )
        .unwrap(),
    );

    let pool = crate::exec::pool::Pool::local();
    let size = Size::new(64, 64);
    let mut renderer = TestRenderer::with_registry(size, registry, &pool);
    let mut transform = Transform::new(ConstrainMode::HeightOnly);
    transform.resize(size).unwrap();
    let files = Arc::new(StubFileSource::new(ResponseType::Manual));
    let mut params = update_parameters(Arc::clone(&style), transform.view().clone(), MapMode::Continuous);
    params.file_source = Some(Arc::<StubFileSource>::clone(&files));
    params.time_point = Some(crate::tests::start_time());
    let mut params = Arc::new(params);

    // Frame 1 discovers demand; frame 2 starts the fetch; frame 3 hits the
    // plugin's miss cache without cancelling the in-flight HTTP request.
    renderer.frame(&params);
    renderer.frame(&params);
    assert_eq!(files.held().len(), 1);
    renderer.frame(&params);
    assert_eq!(files.held().len(), 1);
    assert!(prepare_calls.load(Ordering::Relaxed) >= 3);

    // Hiding the layer drops demand, cancels the fetch, and finishes the frame.
    Arc::make_mut(&mut style).set_layer_property_json("plugin", "visibility", r#""none""#).unwrap();
    Arc::make_mut(&mut params).style = Arc::clone(&style);
    let events = renderer.frame(&params);
    assert!(files.held().is_empty());
    assert!(
        events.iter().any(|event| matches!(event, RendererEvent::RenderFrameFinished { mode: RenderMode::Full, .. }))
    );

    // Re-showing the layer restarts the fetch even though style_image_version
    // never changed while the layer was hidden.
    Arc::make_mut(&mut style).set_layer_property_json("plugin", "visibility", r#""visible""#).unwrap();
    Arc::make_mut(&mut params).style = style;
    renderer.frame(&params);
    renderer.frame(&params);
    assert_eq!(files.held().len(), 1);

    // Answering the fetch resolves the sprite at 1x.
    files.respond_held(|_| Some(Response::ok(Arc::new(vec![1]))));
    for _ in 0..8 {
        pool.run_all();
        let events = renderer.frame(&params);
        if events.iter().any(|event| matches!(event, RendererEvent::RenderFrameFinished { mode: RenderMode::Full, .. }))
        {
            break;
        }
    }
    assert_eq!(*resolved_ratio.lock(), Some(1.0));

    // Raising display scale to 2x upgrades the cached standalone texture even
    // though the plugin hits its (name, style_image_version) cache.
    renderer.renderer.set_pixel_ratio(2.0);
    Arc::make_mut(&mut params).pixel_ratio = 2.0;
    for _ in 0..8 {
        let events = renderer.frame(&params);
        pool.run_all();
        if *resolved_ratio.lock() == Some(2.0)
            && events
                .iter()
                .any(|event| matches!(event, RendererEvent::RenderFrameFinished { mode: RenderMode::Full, .. }))
        {
            break;
        }
    }
    assert_eq!(*resolved_ratio.lock(), Some(2.0));
}

#[test]
fn draped_layer_waiting_on_sprite_does_not_redraw_drapes_while_pending() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use mln_style::bitmap::PremultipliedImage;

    use crate::storage::Response;

    let prepare_calls = Arc::new(AtomicUsize::new(0));
    let resolved_ratio = Arc::new(parking_lot::Mutex::new(None));
    let mut builder = crate::tests::registry_builder();
    builder
        .add_layer_plugin(CachedLookupPlugin {
            drapes: true,
            prepare_calls: Arc::clone(&prepare_calls),
            resolved_ratio: Arc::clone(&resolved_ratio),
        })
        .unwrap();
    builder.add_sprite_plugin(DensityPixels).unwrap();
    let registry = builder.build();
    let mut style = Style::from_json(
        registry.style(),
        r#"{
            "version": 8,
            "terrain": {"source": "dem"},
            "sprite": [{
                "id": "icons",
                "org.maplibre.mlnrs:type": "test.density",
                "org.maplibre.mlnrs:assets": {"badge": {"url": "https://example.org/badge.bin"}}
            }],
            "sources": {
                "dem": {"type": "raster-dem", "tiles": ["dem/{z}/{x}/{y}.png"], "tileSize": 256, "maxzoom": 4}
            },
            "layers": [{"id": "plugin", "type": "test.cached-sprite"}]
        }"#,
    )
    .unwrap();
    let dem = style.source("dem").unwrap().clone();
    style.apply(mln_style::Edit::RemoveSource("dem".to_owned())).unwrap();
    style.apply(mln_style::Edit::AddSource(crate::tests::ready(dem))).unwrap();
    let style = Arc::new(style);

    let mut sea_level = PremultipliedImage::new(Size::new(256, 256));
    for texel in sea_level.data.as_chunks_mut::<4>().0 {
        *texel = [1, 134, 160, 255];
    }
    let dem_response = Response::ok(Arc::new(crate::image::encode_png(&sea_level)));
    let files = Arc::new(StubFileSource::new(ResponseType::Synchronous));
    files.set_global_response(
        move |resource| {
            if resource.url.starts_with("dem/") { Some(dem_response.clone()) } else { None }
        },
    );

    let pool = crate::exec::pool::Pool::local();
    let size = Size::new(64, 64);
    let mut renderer = TestRenderer::with_registry(size, registry, &pool);
    let mut transform = Transform::new(ConstrainMode::HeightOnly);
    transform.resize(size).unwrap();
    let mut params = update_parameters(style, transform.view().clone(), MapMode::Continuous);
    params.file_source = Some(Arc::<StubFileSource>::clone(&files));
    params.time_point = Some(crate::tests::start_time());
    let params = Arc::new(params);

    // Settle DEM tiles and start the sprite fetch.
    for _ in 0..6 {
        renderer.frame(&params);
        pool.run_all();
    }
    assert_eq!(files.held().len(), 1);

    // Once the drape is cached, subsequent frames while the sprite fetch is
    // still pending must NOT re-run prepare() or redraw drapes, AND must keep
    // the sprite fetch alive.
    let calls_before = prepare_calls.load(Ordering::Relaxed);
    let events = renderer.frame(&params);
    assert_eq!(prepare_calls.load(Ordering::Relaxed), calls_before);
    assert_eq!(files.held().len(), 1);
    let drapes_drawn = events
        .iter()
        .find_map(|event| match event {
            RendererEvent::RenderFrameFinished { stats, .. } => Some(stats.terrain.drapes_drawn),
            _ => None,
        })
        .unwrap();
    assert_eq!(drapes_drawn, 0);

    // When the sprite finally arrives, images_version bumps, drapes redraw,
    // and the plugin resolves the image.
    files.respond_held(|_| Some(Response::ok(Arc::new(vec![1]))));
    for _ in 0..8 {
        pool.run_all();
        let events = renderer.frame(&params);
        if *resolved_ratio.lock() == Some(1.0)
            && events
                .iter()
                .any(|event| matches!(event, RendererEvent::RenderFrameFinished { mode: RenderMode::Full, .. }))
        {
            break;
        }
    }
    assert_eq!(*resolved_ratio.lock(), Some(1.0));
}

#[test]
fn style_edit_cancels_dropped_pending_sprite_and_keeps_unrelated_edit_alive() {
    use std::sync::atomic::AtomicUsize;

    let mut builder = RegistryBuilder::new();
    mln_style::expression::functions::register_builtin_functions(builder.functions_mut()).unwrap();
    builder
        .add_layer_plugin(CachedLookupPlugin {
            drapes: false,
            prepare_calls: Arc::new(AtomicUsize::new(0)),
            resolved_ratio: Arc::new(parking_lot::Mutex::new(None)),
        })
        .unwrap();
    builder.add_sprite_plugin(DensityPixels).unwrap();
    let registry = builder.build();
    let mut style = Arc::new(
        Style::from_json(
            registry.style(),
            r#"{
                "version": 8,
                "sprite": [{
                    "id": "icons",
                    "org.maplibre.mlnrs:type": "test.density",
                    "org.maplibre.mlnrs:assets": {
                        "badge": {"url": "https://example.org/badge.bin"},
                        "other": {"url": "https://example.org/other.bin"}
                    }
                }],
                "sources": {},
                "layers": [{"id": "plugin", "type": "test.cached-sprite"}]
            }"#,
        )
        .unwrap(),
    );

    let pool = crate::exec::pool::Pool::local();
    let size = Size::new(64, 64);
    let mut renderer = TestRenderer::with_registry(size, registry, &pool);
    let mut transform = Transform::new(ConstrainMode::HeightOnly);
    transform.resize(size).unwrap();
    let files = Arc::new(StubFileSource::new(ResponseType::Manual));
    let mut params = update_parameters(Arc::clone(&style), transform.view().clone(), MapMode::Continuous);
    params.file_source = Some(Arc::<StubFileSource>::clone(&files));
    params.time_point = Some(crate::tests::start_time());
    let mut params = Arc::new(params);

    let held_urls = || files.held().into_iter().map(|r| r.url).collect::<Vec<_>>();
    renderer.frame(&params);
    renderer.frame(&params);
    assert_eq!(held_urls(), ["https://example.org/badge.bin"]);

    // Editing an unrelated paint property keeps the pending fetch alive.
    Arc::make_mut(&mut style).set_layer_property_json("plugin", "scale", "2.0").unwrap();
    Arc::make_mut(&mut params).style = Arc::clone(&style);
    renderer.frame(&params);
    assert_eq!(held_urls(), ["https://example.org/badge.bin"]);

    // Switching to another sprite cancels the old fetch and starts the new one.
    Arc::make_mut(&mut style).set_layer_property_json("plugin", "icon", r#""icons:other""#).unwrap();
    Arc::make_mut(&mut params).style = Arc::clone(&style);
    renderer.frame(&params);
    renderer.frame(&params);
    assert_eq!(held_urls(), ["https://example.org/other.bin"]);

    // Clearing the sprite property drops demand, cancels the fetch, and finishes the frame.
    Arc::make_mut(&mut style).set_layer_property_json("plugin", "icon", r#""""#).unwrap();
    Arc::make_mut(&mut params).style = style;
    let events = renderer.frame(&params);
    assert!(files.held().is_empty());
    assert!(
        events.iter().any(|event| matches!(event, RendererEvent::RenderFrameFinished { mode: RenderMode::Full, .. }))
    );
}

#[test]
fn template_sprite_requests_receive_collection_options() {
    use std::sync::atomic::AtomicUsize;

    use crate::storage::response::Response;

    struct CaptureOptions(Arc<parking_lot::Mutex<Option<String>>>);
    impl SpritePlugin for CaptureOptions {
        fn name(&self) -> &'static str {
            "test.capture-options"
        }
        fn prepare(&self, request: SpriteRequest<'_>) -> mln_plugin::Result<PreparedSprite> {
            *self.0.lock() = Some(request.options.to_owned());
            Ok(PreparedSprite::Pixels {
                info: StyleImageInfo { width: 2, height: 2, pixel_ratio: 1.0, sdf: false },
                rgba: vec![255; 16],
            })
        }
    }

    let seen = Arc::new(parking_lot::Mutex::new(None));
    let mut builder = RegistryBuilder::new();
    mln_style::expression::functions::register_builtin_functions(builder.functions_mut()).unwrap();
    builder
        .add_layer_plugin(CachedLookupPlugin {
            drapes: false,
            prepare_calls: Arc::new(AtomicUsize::new(0)),
            resolved_ratio: Arc::new(parking_lot::Mutex::new(None)),
        })
        .unwrap();
    builder.add_sprite_plugin(CaptureOptions(Arc::clone(&seen))).unwrap();
    let registry = builder.build();
    let style = Arc::new(
        Style::from_json(
            registry.style(),
            r#"{
                "version": 8,
                "sprite": [{
                    "id": "icons",
                    "org.maplibre.mlnrs:type": "test.capture-options",
                    "url": "https://example.org/{name}.svg",
                    "org.maplibre.mlnrs:options": {"size": 36}
                }],
                "sources": {},
                "layers": [{"id": "plugin", "type": "test.cached-sprite"}]
            }"#,
        )
        .unwrap(),
    );

    let pool = crate::exec::pool::Pool::local();
    let size = Size::new(64, 64);
    let mut renderer = TestRenderer::with_registry(size, registry, &pool);
    let mut transform = Transform::new(ConstrainMode::HeightOnly);
    transform.resize(size).unwrap();
    let files = Arc::new(StubFileSource::new(ResponseType::Manual));
    let mut params = update_parameters(style, transform.view().clone(), MapMode::Continuous);
    params.file_source = Some(Arc::<StubFileSource>::clone(&files));
    params.time_point = Some(crate::tests::start_time());
    let params = Arc::new(params);

    renderer.frame(&params);
    renderer.frame(&params);
    assert_eq!(files.held().into_iter().map(|r| r.url).collect::<Vec<_>>(), ["https://example.org/badge.svg"]);

    files.respond_held(|_| Some(Response::ok(Arc::new(vec![1]))));
    for _ in 0..8 {
        pool.run_all();
        renderer.frame(&params);
        if seen.lock().is_some() {
            break;
        }
    }
    let options = seen.lock().clone().expect("plugin prepared template sprite");
    assert_eq!(mln_wire::json::parse_str(&options).unwrap(), mln_wire::json!({"size": 36}));
}
