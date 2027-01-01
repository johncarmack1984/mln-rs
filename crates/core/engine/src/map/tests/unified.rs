use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use mln_style::bitmap::PremultipliedImage;
use mln_style::error::ErrorKind;
use mln_style::feature::{Identifier, Value};
use mln_style::geo::{LatLng, LatLngBounds};
use mln_style::image::StyleImage;
use mln_style::size::Size;

use super::{Map, MapOptions};
use crate::camera::{
    CameraFitArea, CameraFitOptions, CameraFitUpdate, CameraOptions, CameraProjection, CameraSettingsOptions,
    CameraUpdate, LogicalExtent, TileOptions, ViewportOptions,
};
use crate::context::{Context, ContextOptions};
use crate::geo::ScreenCoordinate;
use crate::gestures::{DragAction, GestureRecognizer, Input, PointerFlags, PointerKind};
use crate::map::{FeatureState, FeatureStateSelector, MapEvent, MapMode};
use crate::query::{RenderedQueryGeometry, RenderedQueryOptions};
use crate::storage::network_status::NetworkStatus;
use crate::storage::stub_file_source::{ResponseType, StubFileSource};
use crate::target::{DemandMode, FrameDisposition};

fn ll(lat: f64, lng: f64) -> LatLng {
    LatLng::new(lat, lng).expect("valid lat/lng")
}

fn test_context() -> Context {
    let pool = crate::tests::pool();
    let stub = Arc::new(StubFileSource::new(ResponseType::Synchronous));
    Context::with_pool_and_file_source(crate::tests::registry(), pool, stub)
}

pub(super) fn solid_background_style(color: &str) -> String {
    format!(
        r#"{{
            "version": 8,
            "transition": {{ "duration": 0, "delay": 0 }},
            "sources": {{}},
            "layers": [
                {{
                    "id": "bg",
                    "type": "background",
                    "paint": {{ "background-color": "{color}" }}
                }}
            ]
        }}"#
    )
}

#[cfg(all(has_any_backend, not(target_family = "wasm")))]
fn geojson_fill_style(color: &str) -> String {
    format!(
        r##"{{
            "version": 8,
            "sources": {{
                "world": {{
                    "type": "geojson",
                    "data": {{
                        "type": "FeatureCollection",
                        "features": [
                            {{
                                "type": "Feature",
                                "id": 42,
                                "properties": {{ "name": "world-box" }},
                                "geometry": {{
                                    "type": "Polygon",
                                    "coordinates": [[
                                        [-180, -85],
                                        [180, -85],
                                        [180, 85],
                                        [-180, 85],
                                        [-180, -85]
                                    ]]
                                }}
                            }}
                        ]
                    }}
                }}
            }},
            "layers": [
                {{
                    "id": "bg",
                    "type": "background",
                    "paint": {{ "background-color": "#000000" }}
                }},
                {{
                    "id": "land",
                    "type": "fill",
                    "source": "world",
                    "paint": {{ "fill-color": "{color}" }}
                }}
            ]
        }}"##
    )
}

fn headless_map(mode: MapMode, size: Size) -> Map {
    let ctx = test_context();
    let options = MapOptions { size, map_mode: mode, system_fonts: false, ..MapOptions::default() };
    ctx.create_map(options).expect("create map")
}

#[test]
fn map_options_validation() {
    let ctx = test_context();

    let empty = MapOptions { size: Size::new(0, 64), ..MapOptions::default() };
    assert_eq!(ctx.create_map(empty).unwrap_err().kind(), ErrorKind::InvalidArgument);

    let bad_ratio = MapOptions { scale_factor: 0.0, ..MapOptions::default() };
    assert_eq!(ctx.create_map(bad_ratio).unwrap_err().kind(), ErrorKind::InvalidArgument);

    let bad_fonts = MapOptions { fallback_font_faces: Some("not-json".into()), ..MapOptions::default() };
    assert_eq!(ctx.create_map(bad_fonts).unwrap_err().kind(), ErrorKind::InvalidArgument);
}

#[test]
fn headless_map_style_camera_projection_feature_state_and_target_not_ready() {
    let mut map = headless_map(MapMode::Continuous, Size::new(256, 256));
    assert!(!map.has_target());
    assert!(map.backend().is_none());
    assert!(map.device().is_none());

    // Invalid style JSON returns StyleLoadError.
    assert!(map.set_style_json("{ invalid").is_err());

    // Valid style JSON parses synchronously and emits StyleLoaded.
    map.set_style_json(solid_background_style("#ff0000")).expect("valid style");
    assert_eq!(map.style().layers().count(), 1);
    assert_eq!(map.style_url(), None);
    let events = map.drain_events();
    assert!(events.iter().any(|e| matches!(e, MapEvent::StyleLoaded { .. })));

    // Style edits: add/remove layer, set property, source + feature state, image, root/global-state.
    map.add_style_source_json("pts", r#"{"type": "geojson", "data": {"type": "FeatureCollection", "features": []}}"#)
        .expect("add source");
    map.add_style_layer_json(r#"{"id": "extra", "type": "background"}"#, None).expect("add layer");
    map.set_style_layer_property("extra", "background-color", r##""#00ff00""##).expect("set layer prop");
    map.remove_style_layer("extra").expect("remove layer");

    let image = StyleImage::new(
        "dot".to_owned(),
        PremultipliedImage::new(Size::new(2, 2)),
        1.0,
        false,
        Vec::new(),
        Vec::new(),
        None,
        None,
        None,
    )
    .expect("style image");
    map.set_style_image(image).expect("set image");
    map.remove_style_image("dot").expect("remove image");

    map.set_style_root_property("projection", r#"{"type": "globe"}"#).expect("set root prop");
    assert!(map.style_root_property("projection").expect("read root prop").is_some());
    map.set_global_state_property("theme", r#""dark""#).expect("set global state");
    map.invalidate_expression_functions(None);

    // Feature state round-trip and cleanup on source removal.
    let selector = FeatureStateSelector::feature("pts", Identifier::Uint(7));
    let mut state = FeatureState::default();
    state.insert("hover".to_owned(), Value::Bool(true));
    map.set_feature_state(&selector, state).expect("set feature state");
    assert_eq!(map.feature_state(&selector).expect("read state").get("hover"), Some(&Value::Bool(true)));
    map.remove_style_source("pts").expect("remove source");
    assert!(map.feature_state(&selector).expect("state cleared on source removal").is_empty());

    // Camera & projection.
    map.update_camera(&CameraUpdate {
        camera: CameraOptions { center: Some(ll(37.7749, -122.4194)), zoom: Some(10.0), ..CameraOptions::default() },
        ..CameraUpdate::default()
    });
    assert!((map.camera().zoom - 10.0).abs() < 1e-6);
    assert!((map.camera().center.latitude() - 37.7749).abs() < 1e-4);

    let proj = map.view_converter();
    let px = proj.pixel_for_lat_lng(&ll(37.7749, -122.4194)).point;
    assert!((px.x - 128.0).abs() < 1.0 && (px.y - 128.0).abs() < 1.0);

    let bounds = map.lat_lng_bounds_for_camera(&CameraOptions::default()).expect("bounds");
    assert!(bounds.contains(&ll(37.7749, -122.4194)));

    map.fit_camera(
        &CameraFitArea::Bounds(LatLngBounds::hull(ll(37.0, -123.0), ll(38.0, -122.0))),
        &CameraFitUpdate::default(),
    )
    .expect("fit camera");
    let _fitted = map
        .camera_for(
            &CameraFitArea::Bounds(LatLngBounds::hull(ll(37.0, -123.0), ll(38.0, -122.0))),
            &CameraFitOptions::default(),
        )
        .expect("camera_for");

    map.set_camera_settings(&CameraSettingsOptions {
        min_zoom: Some(1.0),
        max_zoom: Some(18.0),
        ..CameraSettingsOptions::default()
    })
    .expect("set bounds");
    map.set_viewport_options(&ViewportOptions {
        center_clamped_to_ground: Some(true),
        camera_projection: Some(CameraProjection::Perspective),
        ..ViewportOptions::default()
    });
    map.set_tile_options(&TileOptions { prefetch_zoom_delta: Some(2), ..TileOptions::default() });
    map.cancel_transitions();
    map.resize(LogicalExtent::new(Size::new(300, 200), 2.0)).expect("resize");
    assert_eq!(map.scale_factor(), 2.0);
    assert_eq!(map.snapshot().view.extent.size, Size::new(300, 200));

    // Render without a target returns TargetNotReady.
    let result = map.render(DemandMode::IfChanged).expect("render without target");
    assert_eq!(result.disposition, FrameDisposition::TargetNotReady);
    assert_eq!(map.read_pixels().unwrap_err().kind(), ErrorKind::InvalidState);
    assert_eq!(
        map.query_rendered_features(
            &RenderedQueryGeometry::Point(ScreenCoordinate::new(10.0, 10.0)),
            &RenderedQueryOptions::default()
        )
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidState
    );
}

#[test]
fn headless_map_works_with_gesture_recognizer_and_waker() {
    let ctx = Context::with_registry(
        &ContextOptions { network_status: Some(Arc::new(NetworkStatus::default())), ..ContextOptions::default() },
        crate::tests::registry(),
    )
    .expect("context");
    let options = MapOptions { size: Size::new(256, 256), system_fonts: false, ..MapOptions::default() };
    let mut map = ctx.create_map(options).expect("map");
    let wakes = Arc::new(AtomicUsize::new(0));
    let wakes_clone = Arc::clone(&wakes);
    map.set_waker(Some(Arc::new(move || {
        wakes_clone.fetch_add(1, Ordering::SeqCst);
    })));
    map.update_camera(&CameraUpdate {
        camera: CameraOptions { center: Some(ll(0.0, 0.0)), zoom: Some(4.0), ..CameraOptions::default() },
        ..CameraUpdate::default()
    });
    let before = map.camera().center;

    let mut gestures = GestureRecognizer::new(map);
    gestures.handle(
        Input::PointerDown {
            id: 1,
            kind: PointerKind::Mouse,
            position: ScreenCoordinate::new(128.0, 128.0),
            drag_action: DragAction::Pan,
            flags: PointerFlags::for_kind(PointerKind::Mouse),
        },
        0.0,
    );
    gestures.handle(Input::PointerMove { id: 1, position: ScreenCoordinate::new(168.0, 128.0) }, 16.0);
    gestures.handle(Input::PointerMove { id: 1, position: ScreenCoordinate::new(208.0, 128.0) }, 32.0);
    gestures.handle(Input::PointerUp { id: 1, position: ScreenCoordinate::new(208.0, 128.0) }, 48.0);

    let after = gestures.camera().camera().center;
    assert!(
        (after.longitude() - before.longitude()).abs() > 1.0,
        "expected pan gesture to move camera longitude: before={before:?}, after={after:?}"
    );
}

#[cfg(all(has_any_backend, not(target_family = "wasm")))]
pub(super) mod gpu_tests {
    use mln_style::layers::{Background, Fill};

    use super::*;
    use crate::draw::Draws;
    use crate::layer::{
        EvaluateCx, Evaluation, Features, FrameTile, Hit, Layer, LayerValues, NoTiles, PrepareCx, QueryRegion,
    };
    use crate::query::SourceQueryOptions;
    use crate::{MapTarget, RegistryBuilder};

    /// A minimal background layer that reports a solid backdrop color so it
    /// renders on every graphics backend (Metal, Vulkan, D3D12, GL, WebGPU)
    /// without backend-specific shaders.
    struct SolidBackground;

    impl Layer for SolidBackground {
        type Style = Background;
        type Input = NoTiles;
        type Tile = ();

        fn new(_values: &LayerValues<Background>) -> Self {
            SolidBackground
        }

        fn evaluate(&mut self, cx: EvaluateCx<'_, Self>) -> Evaluation {
            let evaluated = &cx.evaluated.paint;
            let opacity = *evaluated.background_opacity.uniform();
            let color = *evaluated.background_color.uniform();
            let solid = (opacity > 0.0).then(|| color * opacity);
            Evaluation { solid, ..Evaluation::OPAQUE }
        }

        fn prepare(&mut self, _cx: &mut PrepareCx<'_, '_, Self>, _tiles: &[FrameTile<'_, Self>], _out: &mut Draws) {}
    }

    /// A minimal queryable fill layer that indexes GeoJSON/vector features and
    /// answers `hit` without requiring backend-specific shaders.
    struct QueryableFill;

    impl Layer for QueryableFill {
        type Style = Fill;
        type Input = Features<crate::tests::types::layers::TestLayout<Fill>>;
        type Tile = ();

        fn new(_values: &LayerValues<Fill>) -> Self {
            QueryableFill
        }

        fn evaluate(&mut self, _cx: EvaluateCx<'_, Self>) -> Evaluation {
            Evaluation::TRANSLUCENT
        }

        fn prepare(&mut self, _cx: &mut PrepareCx<'_, '_, Self>, _tiles: &[FrameTile<'_, Self>], _out: &mut Draws) {}

        fn hit(
            &self,
            _values: &LayerValues<Fill>,
            _region: &QueryRegion<'_>,
            _feature: &dyn mln_style::feature::GeometryTileFeature,
            _geometry: mln_style::feature::GeometryRef<'_>,
            _feature_state: &mln_style::feature::FeatureState,
        ) -> Hit {
            Hit::InPlace
        }
    }

    pub(in super::super) fn portable_map(mode: MapMode, size: Size) -> Map {
        let mut builder = RegistryBuilder::new();
        mln_style::expression::functions::register_builtin_functions(builder.functions_mut()).expect("fns");
        crate::register_builtin_projections(&mut builder).expect("projections");
        crate::tests::types::register_source_types(&mut builder).expect("sources");
        builder.add_layer_type::<SolidBackground>().expect("solid bg");
        builder.add_layer_type::<QueryableFill>().expect("queryable fill");
        let registry = builder.build();
        let ctx = Context::with_pool_and_file_source(
            registry,
            crate::tests::pool(),
            Arc::new(StubFileSource::new(ResponseType::Synchronous)),
        );
        let options = MapOptions { size, map_mode: mode, system_fonts: false, ..MapOptions::default() };
        ctx.create_map(options).expect("create map")
    }

    fn pixel_at(image: &PremultipliedImage, x: u32, y: u32) -> [u8; 4] {
        let idx = ((y * image.size.width + x) * 4) as usize;
        [image.data[idx], image.data[idx + 1], image.data[idx + 2], image.data[idx + 3]]
    }

    #[test]
    fn an_offscreen_still_without_pixels_fails_without_publishing_a_frame() {
        let size = Size::new(64, 64);
        let mut map = portable_map(MapMode::Static, size);
        map.set_target(MapTarget::Offscreen { size, device: None }).unwrap();
        map.set_style_json(solid_background_style("red")).unwrap();
        map.resize(LogicalExtent::new(Size::new(1, 64), 0.25)).unwrap();
        map.request_still_image().unwrap();
        let frame = map.render(DemandMode::IfChanged).unwrap();
        assert_eq!(frame.disposition, FrameDisposition::NoUpdate);
        assert_eq!(map.take_still_image().unwrap().unwrap_err().kind(), ErrorKind::InvalidState);
        assert_eq!(map.read_pixels().unwrap_err().kind(), ErrorKind::InvalidState);
    }

    #[test]
    fn offscreen_target_renders_background_edits_resize_and_reattach() {
        let mut map = portable_map(MapMode::Continuous, Size::new(32, 32));
        map.set_target(MapTarget::Offscreen { size: Size::new(32, 32), device: None }).expect("attach offscreen");
        assert!(map.has_target());
        assert!(map.backend().is_some());
        assert!(map.device().is_some());
        // Before any style loads (`update_generation == 0`), `render()` returns `NoUpdate`,
        // so `has_pending_update()` must stay false rather than spinning callers.
        assert!(!map.has_pending_update());

        // Solid red background renders and reads back as red.
        map.set_style_json(solid_background_style("#ff0000")).expect("load red style");
        assert!(map.has_pending_update());
        let frame = map.render(DemandMode::IfChanged).expect("render red");
        assert_eq!(frame.disposition, FrameDisposition::Rendered);
        assert_eq!(frame.frame_generation, 1);

        let pixels = map.read_pixels().expect("read red pixels");
        assert_eq!(pixels.size, Size::new(32, 32));
        assert_eq!(pixel_at(&pixels, 16, 16), [255, 0, 0, 255]);

        // No change -> NoUpdate; Force -> Rendered.
        let idle = map.render(DemandMode::IfChanged).expect("render idle");
        assert_eq!(idle.disposition, FrameDisposition::NoUpdate);
        let forced = map.render(DemandMode::Force).expect("render forced");
        assert_eq!(forced.disposition, FrameDisposition::Rendered);

        // Live style edit changes output color to green.
        map.set_style_layer_property("bg", "background-color", r##""#00ff00""##).expect("set green");
        let frame = map.render(DemandMode::IfChanged).expect("render green");
        assert_eq!(frame.disposition, FrameDisposition::Rendered);
        let pixels = map.read_pixels().expect("read green pixels");
        assert_eq!(pixel_at(&pixels, 16, 16), [0, 255, 0, 255]);

        // Resize + pixel_ratio lockstep updates physical framebuffer size.
        map.resize(LogicalExtent::new(Size::new(40, 30), 2.0)).expect("resize 40x30 @ 2x");
        assert_eq!(map.scale_factor(), 2.0);
        let frame = map.render(DemandMode::IfChanged).expect("render resized");
        assert_eq!(frame.disposition, FrameDisposition::Rendered);
        let pixels = map.read_pixels().expect("read resized pixels");
        assert_eq!(pixels.size, Size::new(80, 60));
        assert_eq!(pixel_at(&pixels, 40, 30), [0, 255, 0, 255]);

        // Move camera, detach target, verify state preserved, then reattach.
        map.update_camera(&CameraUpdate {
            camera: CameraOptions { center: Some(ll(12.34, 56.78)), zoom: Some(5.0), ..CameraOptions::default() },
            ..CameraUpdate::default()
        });
        map.clear_target();
        assert!(!map.has_target());
        assert_eq!(
            map.render(DemandMode::IfChanged).expect("render detached").disposition,
            FrameDisposition::TargetNotReady
        );
        assert!((map.camera().zoom - 5.0).abs() < 1e-6);

        map.set_target(MapTarget::Offscreen { size: Size::new(24, 24), device: None }).expect("reattach");
        assert!(map.has_target());
        assert!((map.camera().zoom - 5.0).abs() < 1e-6);
        let frame = map.render(DemandMode::IfChanged).expect("render reattached");
        assert_eq!(frame.disposition, FrameDisposition::Rendered);
        let pixels = map.read_pixels().expect("read reattached pixels");
        assert_eq!(pixels.size, Size::new(48, 48));
        assert_eq!(pixel_at(&pixels, 24, 24), [0, 255, 0, 255]);

        // Memory/data management and abandon.
        map.reduce_memory_use();
        map.clear_data();
        let frame = map.render(DemandMode::IfChanged).expect("render after clear_data");
        assert_eq!(frame.disposition, FrameDisposition::Rendered);
        map.abandon_target();
        assert!(!map.has_target());
        assert_eq!(
            map.render(DemandMode::IfChanged).expect("render abandoned").disposition,
            FrameDisposition::TargetNotReady
        );
    }

    #[test]
    fn offscreen_still_render_and_query_features_on_default_backend() {
        let mut map = portable_map(MapMode::Static, Size::new(64, 64));
        map.set_target(MapTarget::Offscreen { size: Size::new(64, 64), device: None }).expect("attach offscreen");
        map.set_style_json(geojson_fill_style("#0000ff")).expect("load geojson style");

        let pixels = map.render_still().expect("render still");
        assert_eq!(pixels.size, Size::new(64, 64));
        assert_eq!(pixel_at(&pixels, 32, 32), [0, 0, 0, 255]);

        // Query rendered features finds the GeoJSON feature covering the viewport center.
        let features = map
            .query_rendered_features(
                &RenderedQueryGeometry::Point(ScreenCoordinate::new(32.0, 32.0)),
                &RenderedQueryOptions::new(Some(vec!["land".to_owned()]), None),
            )
            .expect("query rendered features");
        assert!(!features.is_empty(), "expected GeoJSON fill feature at viewport center");
        assert_eq!(features[0].properties.get("name"), Some(&Value::String("world-box".to_owned())));

        // Query source features also finds the feature.
        let source_features =
            map.query_source_features("world", &SourceQueryOptions::default()).expect("query source features");
        assert_eq!(source_features.len(), 1);
        assert_eq!(source_features[0].properties.get("name"), Some(&Value::String("world-box".to_owned())));
    }

    #[cfg(feature = "webgpu")]
    #[test]
    fn offscreen_still_render_geojson_pixels_on_webgpu() {
        use crate::target::{BackendType, Device, DeviceOptions};

        let device = match Device::with_backend(BackendType::WebGPU, DeviceOptions::default()) {
            Ok(device) => device,
            Err(error) if error.kind() == ErrorKind::Unsupported => return,
            Err(error) => panic!("webgpu device: {error:?}"),
        };
        let mut map = headless_map(MapMode::Static, Size::new(64, 64));
        map.set_target(MapTarget::Offscreen { size: Size::new(64, 64), device: Some(device) })
            .expect("attach webgpu offscreen");
        map.set_style_json(geojson_fill_style("#0000ff")).expect("load geojson fill style");

        let pixels = map.render_still().expect("render still");
        assert_eq!(pixels.size, Size::new(64, 64));
        assert_eq!(pixel_at(&pixels, 32, 32), [0, 0, 255, 255]);
    }
}
