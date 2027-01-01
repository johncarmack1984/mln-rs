use std::sync::Arc;
use std::sync::mpsc::{Receiver, channel};

use mln_style::Source;
use mln_style::crs::MERCATOR;
use mln_style::error::Error;
use mln_style::expression::{Expr, Value};
use mln_style::feature::Identifier;
use mln_style::filter::Filter;
use mln_style::geo::{LatLng, LatLngBounds};
use mln_style::layer::{Layer, LayerStyle, SourceKind};
use mln_style::layers::Circle;
use mln_style::range::Range;
use mln_style::size::Size;
use mln_style::tile_id::CanonicalTileID;
use mln_style::tileset::Scheme;
use rstest::rstest;

use super::{SourceTest, Tiled, circle_layers};
use crate::layer::layer_type::EvaluatedLayer;
use crate::query::SourceQueryOptions;
use crate::source::render_source::{self, RenderSource};
use crate::source::{TileInvalidator, TileReply, TileRequest, TileSelection, TileSourceOptions, TileSourceType};
use crate::storage::stub_file_source::{ResponseType, StubFileSource};
use crate::tile::{GeoJsonFeature, TileData};
use crate::tile_store::store::{StoreEvent, TileStore};
use crate::{Map, MapMode, MapOptions};

struct Scene {
    test: SourceTest,
    source: Source,
    render: RenderSource,
    store: TileStore,
    requests: Receiver<TileRequest>,
    refresh: TileInvalidator,
}

impl Scene {
    fn new(kind: SourceKind, options: TileSourceOptions) -> Self {
        let mut builder = crate::tests::registry_builder();
        let ty = TileSourceType::register(&mut builder, "custom", kind).unwrap();
        let registry = builder.build();
        let test = SourceTest::new();
        let mut map = Map::with_file_source(
            Arc::new(StubFileSource::new(ResponseType::Synchronous)),
            MapOptions::default(),
            Arc::clone(&registry),
            &crate::tests::pool(),
        )
        .unwrap();
        map.set_style_json(r#"{"version":8,"sources":{},"layers":[]}"#).unwrap();
        let (send, requests) = channel();
        let attribution = options.attribution.clone();
        let (source, refresh) = ty.source("source", options, move |request| send.send(request).unwrap()).unwrap();
        map.add_source(source).unwrap();
        let source = map.source("source").unwrap().clone();
        assert_eq!(registry.source_attribution(&source), attribution);
        let mut store = test.store();
        let render = render_source::create(&registry, &source, &mut store).unwrap();
        Self { test, source, render, store, requests, refresh }
    }

    fn frame(&mut self, visible: bool) {
        self.store.receive();
        let layers = match self.source.info().layer_kind {
            SourceKind::Geometry => circle_layers(),
            SourceKind::RasterDem => Tiled::RasterDem.layers(),
            _ => Tiled::Raster.layers(),
        };
        self.render.update(
            &mut self.store,
            self.source.clone(),
            &layers,
            visible,
            false,
            &self.test.parameters(MapMode::Static, None),
        );
        self.store.drive();
    }

    fn settle(&mut self) {
        self.frame(true);
        self.wait_until_loaded();
    }

    fn wait_until_loaded(&mut self) {
        while !self.render.is_loaded(&self.store) {
            self.test.turn(&mut self.store);
        }
    }

    fn request(&self) -> TileRequest {
        self.requests.try_recv().expect("a tile fetch")
    }

    fn ids(&self) -> Vec<Identifier> {
        let tiles = self.store.source(self.render.tiles().unwrap()).unwrap();
        tiles
            .query_source_features(&SourceQueryOptions::default(), None, &MERCATOR)
            .unwrap()
            .into_iter()
            .map(|feature| feature.id)
            .collect()
    }
}

fn point(n: u64) -> TileReply {
    let feature = GeoJsonFeature {
        id: Identifier::Uint(n),
        geometry: Some(geo_types::Point::new(4096, 4096).into()),
        ..Default::default()
    };
    TileReply::Data(crate::source::TilePayload::Geometry(TileData::Features(Arc::new(vec![feature]))))
}

#[test]
fn restyling_keeps_an_unchanged_sources_fetch_and_invalidation() {
    let mut builder = crate::tests::registry_builder();
    let (send, requests) = channel();
    let send = Arc::new(send);
    let weak = Arc::downgrade(&send);
    TileSourceType::register_json(&mut builder, "custom", SourceKind::Raster, move |_, _| {
        let send = weak.upgrade().unwrap();
        Ok((TileSourceOptions::default(), move |request| send.send(request).unwrap()))
    })
    .unwrap();
    let registry = builder.build();
    let mut map = Map::with_file_source(
        Arc::new(StubFileSource::new(ResponseType::Synchronous)),
        MapOptions::default(),
        Arc::clone(&registry),
        &crate::tests::pool(),
    )
    .unwrap();
    let style = r#"{"version":8,"sources":{"source":{"type":"custom","a":1,"b":2}},"layers":[]}"#;
    let reordered = r#"{"version":8,"sources":{"source":{"b":2,"type":"custom","a":1}},"layers":[]}"#;
    map.set_style_json(style).unwrap();
    let test = SourceTest::new();
    let mut store = test.store();
    let mut render = render_source::create(&registry, map.source("source").unwrap(), &mut store).unwrap();
    let mut frame = |map: &Map| {
        render.update(
            &mut store,
            map.source("source").unwrap().clone(),
            &Tiled::Raster.layers(),
            true,
            false,
            &test.parameters(MapMode::Static, None),
        );
        store.drive();
    };
    frame(&map);
    let pending = requests.try_recv().unwrap();
    map.set_style_json(reordered).unwrap();
    frame(&map);
    assert!(!pending.is_cancelled());
    assert!(requests.try_recv().is_err());

    map.set_style_json(style).unwrap();
    map.invalidate_source_tiles("source", TileSelection::Tile(pending.id())).unwrap();
    assert!(pending.is_cancelled());
}

#[test]
fn invalidation_refreshes_the_features_a_still_image_waits_for() {
    let mut scene = Scene::new(
        SourceKind::Geometry,
        TileSourceOptions { attribution: Some("Local data".to_owned()), ..Default::default() },
    );
    scene.test.look_at(LatLng::default(), 0.25);
    scene.frame(true);
    let request = scene.request();
    let id = request.id();
    std::thread::spawn(move || request.respond(Ok(point(1)))).join().unwrap();
    scene.settle();
    assert_eq!(scene.ids(), [Identifier::Uint(1)]);

    scene.refresh.invalidate(id);
    scene.frame(true);
    assert!(!scene.render.is_loaded(&scene.store));
    scene.request().respond(Ok(point(1)));
    scene.settle();
    assert_eq!(scene.ids(), [Identifier::Uint(1)]);

    scene.refresh.invalidate_all();
    scene.frame(true);
    scene.request().respond(Ok(point(2)));
    scene.settle();
    assert_eq!(scene.ids(), [Identifier::Uint(2)]);
}

#[rstest]
#[case::filter_after_failure(false)]
#[case::filter_during_refresh(true)]
fn a_failed_refresh_keeps_geometry_available_for_a_new_filter(#[case] filter_during_refresh: bool) {
    let mut scene = Scene::new(SourceKind::Geometry, TileSourceOptions::default());
    scene.test.look_at(LatLng::default(), 0.25);
    scene.frame(true);
    scene.request().respond(Ok(point(1)));
    scene.settle();
    scene.refresh.invalidate_all();
    scene.frame(true);
    if !filter_during_refresh {
        scene.request().respond(Err(Error::failed("offline")));
        scene.settle();
    }

    let draws_circle = |scene: &Scene| {
        let tiles = scene.store.source(scene.render.tiles().unwrap()).unwrap();
        let geometry = tiles.cover().next().unwrap().contents().unwrap().geometry().unwrap();
        geometry.result.layer_render_data.contains_key("id")
    };
    assert!(draws_circle(&scene));
    let mut layer = Layer::new(crate::tests::registry().style(), "circle", "id", "source").unwrap();
    layer.set_filter(&Filter::new(Some(Arc::new(Expr::literal(Value::Bool(false)))), None));
    let filtered = EvaluatedLayer::<Circle>::registered(LayerStyle::recover(layer.style()).unwrap());
    scene.render.update(
        &mut scene.store,
        scene.source.clone(),
        &[Arc::new(filtered)],
        true,
        true,
        &scene.test.parameters(MapMode::Static, None),
    );
    scene.store.drive();
    if filter_during_refresh {
        while draws_circle(&scene) {
            scene.test.turn(&mut scene.store);
        }
        assert!(!scene.render.is_loaded(&scene.store));
        scene.request().respond(Err(Error::failed("offline")));
    }
    scene.wait_until_loaded();
    assert!(!draws_circle(&scene));
    assert_eq!(scene.ids(), [Identifier::Uint(1)]);
}

#[test]
fn one_tms_row_refreshes_without_disturbing_the_other_tiles() {
    let mut scene = Scene::new(
        SourceKind::Raster,
        TileSourceOptions { scheme: Scheme::Tms, zoom_range: Range::new(1, 1), tile_size: 256, ..Default::default() },
    );
    scene.frame(true);
    let mut ids: Vec<_> = scene
        .requests
        .try_iter()
        .map(|request| {
            let id = request.id();
            request.respond(Ok(TileReply::Empty));
            id
        })
        .collect();
    ids.sort();
    assert_eq!(ids, CanonicalTileID::new(0, 0, 0).children());
    scene.settle();
    // The southwest tile has row 0 in TMS and row 1 in the renderer.
    scene
        .refresh
        .invalidate_region(LatLngBounds::hull(LatLng::new(-40., -80.).unwrap(), LatLng::new(-10., -30.).unwrap()));
    scene.frame(true);
    let request = scene.request();
    assert_eq!(request.id(), ids[0]);
    assert!(scene.requests.try_recv().is_err());
    request.respond(Ok(TileReply::Data(crate::source::TilePayload::Image(crate::tests::png(4, 4)))));
    scene.settle();
    let tiles = scene.store.source(scene.render.tiles().unwrap()).unwrap();
    let refreshed = tiles
        .cover()
        .find(|tile| matches!(tile.contents(), Some(crate::tile_store::contents::Contents::Raster(_))))
        .unwrap();
    assert_eq!(refreshed.id.canonical, CanonicalTileID::new(1, 0, 1));
    scene.refresh.invalidate_all();
    scene.frame(true);
    assert_eq!(scene.requests.try_iter().count(), 4);
}

#[test]
fn invalidating_a_cached_tile_wakes_the_renderer_and_defers_the_fetch_until_visible() {
    let mut scene = Scene::new(SourceKind::Raster, TileSourceOptions::default());
    scene.test.look_at(LatLng::default(), 0.25);
    scene.frame(true);
    let request = scene.request();
    let id = request.id();
    request.respond(Ok(TileReply::Empty));
    scene.settle();
    scene.frame(false);
    let (send, wakes) = channel();
    scene.test.run_loop.set_waker(Some(Arc::new(move || send.send(()).unwrap())));
    scene.refresh.invalidate(id);
    wakes.try_recv().unwrap();
    scene.frame(false);
    assert!(scene.requests.try_recv().is_err());
    scene.frame(true);
    let refresh = scene.request();
    assert_eq!(refresh.id(), id);
    refresh.respond(Ok(TileReply::Empty));
    scene.settle();
}

#[test]
fn world_copies_share_one_fetch_until_the_last_copy_leaves() {
    let mut scene = Scene::new(SourceKind::Raster, TileSourceOptions::default());
    scene.test.transform.resize(Size::new(1280, 256)).unwrap();
    scene.frame(true);
    let pending = scene.request();
    assert_eq!(scene.store.source(scene.render.tiles().unwrap()).unwrap().cover().count(), 1);
    assert!(scene.requests.try_recv().is_err());
    let (send, cancel) = channel();
    pending.on_cancel(move || send.send(()).unwrap());
    scene.test.transform.resize(Size::new(256, 256)).unwrap();
    scene.frame(true);
    assert!(!pending.is_cancelled());
    scene.frame(false);
    assert!(pending.is_cancelled());
    cancel.try_recv().unwrap();
    scene.frame(true);
    let replacement = scene.request();
    pending.respond(Err(Error::failed("late")));
    scene.frame(true);
    assert!(!scene.render.is_loaded(&scene.store));
    let (send, cancelled) = channel();
    replacement.on_cancel(move || send.send(()).unwrap());
    drop(scene);
    cancelled.try_recv().unwrap();
    assert!(replacement.is_cancelled());
    replacement.respond(Ok(TileReply::Empty));
}

#[test]
fn invalidation_discards_pending_and_already_queued_answers() {
    let mut scene = Scene::new(SourceKind::Raster, TileSourceOptions::default());
    scene.frame(true);
    let pending = scene.request();
    scene.refresh.invalidate(pending.id());
    assert!(pending.is_cancelled());
    scene.frame(true);
    pending.respond(Ok(TileReply::Empty));
    scene.request().respond(Err(Error::failed("stale")));
    scene.refresh.invalidate_all();
    scene.frame(true);
    assert!(!scene.render.is_loaded(&scene.store));
    assert!(!scene.store.take_events().iter().any(|event| matches!(event, StoreEvent::Error { .. })));
    scene.request().respond(Ok(TileReply::Empty));
    scene.settle();
}

#[rstest]
#[case::empty(Some(Ok(TileReply::Empty)), true, false)]
#[case::missing(Some(Ok(TileReply::Missing)), false, false)]
#[case::failed(Some(Err(Error::failed("offline"))), false, true)]
#[case::abandoned(None, false, true)]
#[case::wrong_kind_geometry(Some(Ok(point(1))), false, true)]
fn replies_settle_the_tile(
    #[case] answer: Option<Result<TileReply, Error>>,
    #[case] renderable: bool,
    #[case] failed: bool,
) {
    let mut scene = Scene::new(SourceKind::Raster, TileSourceOptions::default());
    scene.test.look_at(LatLng::default(), 0.25);
    scene.frame(true);
    let request = scene.request();
    if let Some(answer) = answer {
        request.respond(answer);
    } else {
        drop(request);
    }
    scene.settle();
    let tiles = scene.store.source(scene.render.tiles().unwrap()).unwrap();
    assert_eq!(tiles.cover().next().unwrap().is_renderable(), renderable);
    assert_eq!(scene.store.take_events().iter().any(|event| matches!(event, StoreEvent::Error { .. })), failed);
}

#[test]
fn an_inline_reply_decodes_a_dem_tile_without_cancelling_the_fetch() {
    let mut builder = crate::tests::registry_builder();
    let ty = TileSourceType::register(&mut builder, "heights", SourceKind::RasterDem).unwrap();
    let registry = builder.build();
    let (send, cancelled) = channel();
    let (source, _) = ty
        .source("source", TileSourceOptions::default(), move |request: TileRequest| {
            let send = send.clone();
            request.on_cancel(move || send.send(()).unwrap());
            request.respond(Ok(TileReply::Data(crate::source::TilePayload::Image(crate::tests::dem_png(1)))));
        })
        .unwrap();
    let test = SourceTest::new();
    let mut store = test.store();
    let mut render = render_source::create(&registry, &source, &mut store).unwrap();
    render.update(
        &mut store,
        source,
        &Tiled::RasterDem.layers(),
        true,
        true,
        &test.parameters(MapMode::Continuous, None),
    );
    test.turn_until(&mut store, |store| render.is_loaded(store));
    let tiles = store.source(render.tiles().unwrap()).unwrap();
    assert!(tiles.cover().next().unwrap().is_renderable());
    drop(store);
    assert!(cancelled.try_recv().is_err());
}

#[test]
fn invalid_types_and_grids_are_rejected_before_fetching() {
    let mut builder = crate::tests::registry_builder();
    assert!(TileSourceType::register(&mut builder, "custom", SourceKind::Any).is_err());
    let ty = TileSourceType::register(&mut builder, "custom", SourceKind::Geometry).unwrap();
    assert!(TileSourceType::register(&mut builder, "custom", SourceKind::Raster).is_err());
    let bad_size = TileSourceOptions { tile_size: 0, ..Default::default() };
    let bad_range = TileSourceOptions { zoom_range: Range::new(2, 1), ..Default::default() };
    assert!(ty.source("source", bad_size, drop).is_err());
    assert!(ty.source("source", bad_range, drop).is_err());
}

#[test]
fn a_retry_reopens_the_failed_tile_immediately_and_shares_it_across_copies() {
    let mut scene = Scene::new(SourceKind::Raster, TileSourceOptions::default());
    scene.test.transform.resize(Size::new(1280, 256)).unwrap();
    scene.frame(true);
    let first = scene.request();
    let (send, released) = channel();
    first.on_release(move || send.send(()).unwrap());
    first.fail_retrying(Error::failed("offline"));
    scene.settle();
    assert!(released.try_recv().is_err(), "entry is still held until retired");
    scene.store.retry_failed();
    released.try_recv().expect("retiring the failed entry must fire on_release");
    assert!(!scene.render.is_loaded(&scene.store));
    let retry = scene.request();
    assert!(scene.requests.try_recv().is_err());
    retry.respond(Ok(TileReply::Empty));
    scene.settle();
    assert!(
        scene
            .store
            .source(scene.render.tiles().unwrap())
            .unwrap()
            .cover()
            .all(crate::tile_store::tile::Tile::is_renderable)
    );
    scene.store.retry_failed();
    assert!(scene.requests.try_recv().is_err());
}

#[rstest]
#[case::required_only(false)]
#[case::fallback(true)]
fn optional_tiles_are_only_requested_when_enabled(#[case] fetches_optional: bool) {
    use crate::source::TileNecessity;
    let mut scene = Scene::new(SourceKind::Raster, TileSourceOptions { fetches_optional, ..Default::default() });
    // Zooming in keeps the parent as an optional fallback while its children load.
    scene.frame(true);
    let parent = scene.request();
    let id = parent.id();
    parent.respond(Ok(TileReply::Empty));
    scene.settle();
    scene.test.look_at(LatLng::default(), 1.);
    scene.refresh.invalidate(id);
    scene.frame(true);
    let requests: Vec<_> = scene.requests.try_iter().collect();
    assert!(requests.iter().any(|req| req.necessity() == TileNecessity::Required));
    assert_eq!(requests.iter().any(|req| req.necessity() == TileNecessity::Optional), fetches_optional);
}

#[rstest]
#[case::disabled(false)]
#[case::enabled(true)]
fn continuous_prefetch_tiles_respect_fetches_optional(#[case] fetches_optional: bool) {
    let mut scene = Scene::new(SourceKind::Raster, TileSourceOptions { fetches_optional, ..Default::default() });
    scene.test.look_at(LatLng::default(), 4.0);
    let layers = Tiled::Raster.layers();
    let mut params = scene.test.parameters(MapMode::Continuous, None);
    params.prefetch_zoom_delta = 4;
    scene.render.update(&mut scene.store, scene.source.clone(), &layers, true, false, &params);
    scene.store.drive();

    let requested_zooms: Vec<u8> = scene.requests.try_iter().map(|req| req.id().z).collect();
    assert!(requested_zooms.contains(&4), "ideal zoom-4 tiles must be requested: {requested_zooms:?}");
    assert_eq!(
        requested_zooms.contains(&0),
        fetches_optional,
        "coarse zoom-0 prefetch tile should only be requested when fetches_optional is enabled: {requested_zooms:?}"
    );
}

#[test]
fn clearing_a_source_discards_the_previous_data_even_if_the_new_request_fails() {
    let mut scene = Scene::new(SourceKind::Geometry, TileSourceOptions::default());
    scene.test.look_at(LatLng::default(), 0.25);
    scene.frame(true);
    scene.request().respond(Ok(point(1)));
    scene.settle();
    assert_eq!(scene.ids(), [Identifier::Uint(1)]);
    scene.refresh.clear();
    scene.frame(true);
    scene.request().respond(Err(Error::failed("offline")));
    scene.settle();
    assert_eq!(scene.ids(), []);
}

#[test]
fn synchronous_missing_during_refresh_re_plans_to_parent_fallback() {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

    use crate::source::{Cover, LoadContext, MapSettings, OriginUpdate, TileKind, TileOrigin, TilePayload};
    use crate::tile_store::source_tiles::CoverUpdate;
    use crate::tile_store::tile::TileNecessity;

    struct SyncMissingOrigin {
        version: Arc<AtomicU64>,
        missing_z1: Arc<AtomicBool>,
    }

    impl TileOrigin for SyncMissingOrigin {
        type Tile = ();
        type Reply = ();

        fn kind(&self) -> TileKind {
            TileKind::Raster
        }

        fn source_version(&self) -> u64 {
            self.version.load(Ordering::Acquire)
        }

        fn update(&mut self, _update: &mut OriginUpdate<'_, Self>) -> Option<Cover> {
            Some(Cover {
                tile_size: 512,
                zoom_range: Range::new(0, 1),
                bounds: None,
                round_zoom: true,
                overscale: false,
                prefetch: false,
                synchronous: false,
            })
        }

        fn start(&mut self, cx: &mut LoadContext<'_, '_, ()>) {
            if cx.id().canonical.z == 1 && self.missing_z1.load(Ordering::Acquire) {
                cx.missing();
            } else {
                cx.deliver(Some(TilePayload::Image(crate::tests::png(4, 4))));
            }
        }

        fn receive(&mut self, (): &mut (), (): (), _cx: &mut LoadContext<'_, '_, ()>) {}

        fn set_necessity(&mut self, (): &mut (), _previous: Option<TileNecessity>, _cx: &mut LoadContext<'_, '_, ()>) {}

        fn refresh(&mut self, (): &mut (), cx: &mut LoadContext<'_, '_, ()>) -> bool {
            if cx.id().canonical.z == 1 && self.missing_z1.load(Ordering::Acquire) {
                cx.missing();
            }
            true
        }
    }

    let version = Arc::new(AtomicU64::new(1));
    let missing_z1 = Arc::new(AtomicBool::new(false));
    let mut test = SourceTest::new();
    test.transform.resize(Size::new(256, 256)).unwrap();
    let mut store = test.store();
    let source = Tiled::Raster.source(mln_style::tileset::PartialTileset::default());
    let layers = Tiled::Raster.layers();
    let key = store.add_source(
        "sync-missing".to_owned(),
        Box::new(SyncMissingOrigin { version: Arc::clone(&version), missing_z1: Arc::clone(&missing_z1) }),
    );

    let update_cover = |test: &mut SourceTest, store: &mut TileStore| {
        let params = test.parameters(MapMode::Continuous, None);
        let map = MapSettings {
            mode: params.mode,
            pixel_ratio: params.pixel_ratio,
            world: params.view.world().clone(),
            max_zoom: params.max_zoom,
            file_source: None,
        };
        let (tiles, ctx) = store.source_mut(key).unwrap();
        let cover = tiles.update_origin(&source, ctx, &map, false).expect("cover");
        let transforms = crate::layer::feature_transform::SourceTransforms::default();
        let update = CoverUpdate {
            layers: &layers,
            transforms: &transforms,
            needs_rendering: true,
            needs_relayout: false,
            terrain_reads: &[],
            aux_reads: &[],
            parameters: &params,
            style_source: &source,
            cover,
        };
        tiles.update_cover(&update, ctx);
        store.drive();
    };

    // Load z=0 parent so it is cached and renderable.
    test.look_at(LatLng::default(), 0.0);
    update_cover(&mut test, &mut store);
    while !store.source(key).unwrap().is_loaded() {
        test.turn(&mut store);
    }
    update_cover(&mut test, &mut store);

    // Zoom to z=1 and load all four z=1 tiles so they are actively rendered.
    test.look_at(LatLng::default(), 1.0);
    update_cover(&mut test, &mut store);
    while !store.source(key).unwrap().is_loaded() {
        test.turn(&mut store);
    }
    update_cover(&mut test, &mut store);
    assert!(store.source(key).unwrap().rendered().any(|entry| entry.tile.id.canonical.z == 1));

    // Bump source_version so refresh() calls cx.missing() synchronously on
    // every retained z=1 tile. A single cover update must re-plan away from the
    // now unrenderable z=1 tiles and render the z=0 parent fallback immediately.
    missing_z1.store(true, Ordering::SeqCst);
    version.fetch_add(1, Ordering::Release);
    update_cover(&mut test, &mut store);

    let tiles = store.source(key).unwrap();
    let rendered: Vec<_> = tiles.rendered().collect();
    assert!(!rendered.is_empty(), "parent fallback must be rendered");
    for entry in rendered {
        assert!(
            entry.tile.is_renderable(),
            "rendered entry {:?} must remain renderable after synchronous missing()",
            entry.tile.id
        );
        assert_eq!(entry.tile.id.canonical.z, 0, "expected z=0 parent fallback, got {:?}", entry.tile.id);
    }
}
