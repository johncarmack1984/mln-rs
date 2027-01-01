//! The map's update slot: the updates it publishes for its renderer, their
//! readers, and command groups.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use approx::assert_abs_diff_eq;
use mln_style::error::ErrorKind;
use mln_style::feature::{FeatureState, Value};
use mln_style::size::Size;
use mln_style::source::SourceData;
use mln_style::sources::GeoJsonSourceType;
use mln_style::subdivision_granularity::SubdivisionGranularitySetting;
use parking_lot::Mutex;

use crate::camera::CameraOptions;
use crate::exec::queue::Queue;
use crate::map::{Map, MapOptions, TerrainOptions, TerrainSkirtLength, TileSettings};
use crate::render::update_slot::Update;
use crate::storage::stub_file_source::{ResponseType, StubFileSource};
use crate::storage::{Kind, Response};
use crate::{RendererEvent, UpdateReader};

fn map(run_loop: &Queue<()>) -> Map {
    let options = MapOptions { size: Size::new(256, 256), ..Default::default() };
    super::test_map(StubFileSource::on_queue(run_loop, ResponseType::Asynchronous), options)
}

/// A reader of `map`'s updates, and the times that it woke.
fn count_wakes(map: &Map) -> (UpdateReader, Arc<AtomicU64>) {
    let reader = map.update_reader();
    let wakes = Arc::new(AtomicU64::new(0));
    let counter = Arc::clone(&wakes);
    reader.set_waker(Some(Arc::new(move || {
        counter.fetch_add(1, Ordering::SeqCst);
    })));
    (reader, wakes)
}

#[test]
fn a_command_group_holds_its_updates_until_the_outermost_group_ends() {
    let run_loop = Queue::<()>::new();
    let mut map = map(&run_loop);
    map.drain_events();
    let reader = map.update_reader();
    let before = map.update_generation();
    let (_reader, wakes) = count_wakes(&map);

    map.begin_command_group();
    map.jump_to(&CameraOptions { zoom: Some(2.0), ..Default::default() });
    map.begin_command_group();
    assert_eq!(map.command_group_depth(), 2);
    map.jump_to(&CameraOptions { zoom: Some(3.0), ..Default::default() });
    map.end_command_group().expect("the inner group ends");
    map.set_tile_settings(&TileSettings { prefetch_zoom_delta: 1, ..map.snapshot().tile });
    assert_eq!(map.update_generation(), before);
    assert_eq!(wakes.load(Ordering::SeqCst), 0);

    map.end_command_group().expect("the outer group ends");
    assert_eq!(map.command_group_depth(), 0);
    assert_eq!(map.update_generation(), before + 1);
    assert_eq!(wakes.load(Ordering::SeqCst), 1);
    let update = reader.latest().expect("an update");
    assert_eq!(update.generation, before + 1);
    assert_abs_diff_eq!(update.parameters.view.zoom(), 3.0, epsilon = 1e-9);
    assert_eq!(update.parameters.prefetch_zoom_delta, 1);

    let error = map.end_command_group().expect_err("no group is open");
    assert_eq!(error.kind(), ErrorKind::InvalidState);
    assert_eq!(map.update_generation(), before + 1);
}

#[test]
fn a_hold_keeps_updates_back_apart_from_the_groups() {
    let run_loop = Queue::<()>::new();
    let mut map = map(&run_loop);
    map.drain_events();
    let before = map.update_generation();
    let (_reader, wakes) = count_wakes(&map);

    map.hold_updates();
    map.jump_to(&CameraOptions { zoom: Some(2.0), ..Default::default() });
    assert_eq!(map.command_group_depth(), 0);
    assert_eq!(map.end_command_group().expect_err("the hold is no group").kind(), ErrorKind::InvalidState);
    map.begin_command_group();
    map.jump_to(&CameraOptions { zoom: Some(3.0), ..Default::default() });
    map.end_command_group().expect("the group ends");
    assert_eq!((map.update_generation(), map.pending_update_generation()), (before, before + 1));

    // A group open at the release keeps the update until it ends.
    map.begin_command_group();
    map.release_updates();
    assert_eq!(map.update_generation(), before);
    map.end_command_group().expect("the group ends");
    assert_eq!(map.update_generation(), before + 1);
    assert_eq!(wakes.load(Ordering::SeqCst), 1);

    map.hold_updates();
    map.jump_to(&CameraOptions { zoom: Some(4.0), ..Default::default() });
    map.release_updates();
    assert_eq!(map.update_generation(), before + 2);
}

#[test]
fn a_group_without_changes_publishes_nothing() {
    let run_loop = Queue::<()>::new();
    let mut map = map(&run_loop);
    map.drain_events();
    let before = map.update_generation();
    map.begin_command_group();
    map.end_command_group().expect("the group ends");
    assert_eq!(map.update_generation(), before);
}

#[test]
fn updates_carry_the_terrain_options_of_the_map_options() {
    let run_loop = Queue::<()>::new();
    let terrain = TerrainOptions { skirt_length: TerrainSkirtLength::None, drape_memory_limit: Some(1 << 20) };
    let options = MapOptions { size: Size::new(256, 256), terrain, ..Default::default() };
    let file_source = StubFileSource::on_queue(&run_loop, ResponseType::Asynchronous);
    let mut map = super::test_map(file_source, options);
    let reader = map.update_reader();
    map.jump_to(&CameraOptions { zoom: Some(2.0), ..Default::default() });
    let update = reader.latest().expect("an update");
    assert_eq!(update.parameters.terrain, terrain);
}

fn hover(value: bool) -> FeatureState {
    [("hover".to_owned(), Value::Bool(value))].into_iter().collect()
}

/// The `hover` state of `points`' feature `1` that the latest update carries.
fn carried_hover(reader: &UpdateReader) -> Option<Value> {
    let update = reader.latest().expect("an update");
    let state = update.parameters.feature_states.get("points")?.get("", "1").get("hover")?.clone();
    Some(state)
}

#[test]
fn feature_state_changes_publish_updates_that_carry_the_state() {
    let run_loop = Queue::<()>::new();
    let mut map = map(&run_loop);
    map.jump_to(&CameraOptions::default());
    let reader = map.update_reader();
    let before = map.update_generation();

    let sel = |source: &str, id: &str| {
        crate::map::FeatureStateSelector::feature(source, mln_style::feature::Identifier::String(id.to_owned()))
    };
    let sel_empty_layer = |source: &str, id: &str| crate::map::FeatureStateSelector {
        source_id: source.to_owned(),
        source_layer_id: Some(String::new()),
        feature_id: Some(mln_style::feature::Identifier::String(id.to_owned())),
        state_key: None,
    };
    let sel_key = |source: &str, id: &str, key: &str| crate::map::FeatureStateSelector {
        source_id: source.to_owned(),
        source_layer_id: None,
        feature_id: Some(mln_style::feature::Identifier::String(id.to_owned())),
        state_key: Some(key.to_owned()),
    };

    assert!(map.set_feature_state(&sel("points", "1"), hover(true)).unwrap());
    assert_eq!(map.update_generation(), before + 1);
    assert_eq!(carried_hover(&reader), Some(Value::Bool(true)));
    assert_eq!(map.feature_state(&sel_empty_layer("points", "1")).unwrap(), hover(true));

    // What changes nothing publishes nothing.
    assert!(!map.set_feature_state(&sel("points", "1"), hover(true)).unwrap());
    assert!(!map.set_feature_state(&sel("points", "1"), FeatureState::new()).unwrap());
    assert!(!map.remove_feature_state(&sel("points", "2")).unwrap());
    assert!(!map.remove_feature_state(&sel_key("points", "1", "count")).unwrap());
    assert!(!map.remove_source_feature_state("other"));
    assert_eq!(map.update_generation(), before + 1);

    // A command group holds the update, and the state with it.
    map.begin_command_group();
    assert!(map.set_feature_state(&sel("points", "1"), hover(false)).unwrap());
    assert_eq!(carried_hover(&reader), Some(Value::Bool(true)));
    map.end_command_group().expect("the group ends");
    assert_eq!(carried_hover(&reader), Some(Value::Bool(false)));

    assert!(map.remove_feature_state(&sel_key("points", "1", "hover")).unwrap());
    assert!(reader.latest().expect("an update").parameters.feature_states.is_empty());

    map.set_feature_state(&sel("points", "1"), hover(true)).unwrap();
    assert!(map.remove_source_feature_state("points"));
    assert_eq!(carried_hover(&reader), None);
}

#[test]
fn a_style_load_clears_the_feature_state_that_it_publishes() {
    let run_loop = Queue::<()>::new();
    let mut map = map(&run_loop);
    map.jump_to(&CameraOptions::default());
    let reader = map.update_reader();
    let points_1 =
        crate::map::FeatureStateSelector::feature("points", mln_style::feature::Identifier::String("1".into()));
    let other_1 =
        crate::map::FeatureStateSelector::feature("other", mln_style::feature::Identifier::String("1".into()));
    map.set_feature_state(&points_1, hover(true)).unwrap();
    map.set_feature_state(&other_1, hover(true)).unwrap();

    map.load_style_json(
        r#"{"version":8,"sources":{"points":{"type":"geojson","data":{"type":"FeatureCollection","features":[]}}},"layers":[]}"#,
    );
    map.process_events();
    assert!(map.feature_state(&points_1).unwrap().is_empty());
    assert!(map.feature_state(&other_1).unwrap().is_empty());
    let update = reader.latest().expect("an update");
    assert!(update.parameters.feature_states.is_empty());
    assert_eq!(1, update.parameters.style.sources().len());

    // State set once the style has loaded stays.
    map.set_feature_state(&points_1, hover(true)).unwrap();
    assert_eq!(carried_hover(&reader), Some(Value::Bool(true)));
}

/// A URL style parses in a later batch than the one that loads it, and its
/// load comes a batch later again: an update in between, as a renderer's
/// invalidation asks for, carries the new style's source.
#[test]
fn a_url_style_never_publishes_its_sources_with_the_old_feature_state() {
    let run_loop = Queue::<()>::new();
    let file_source = StubFileSource::on_queue(&run_loop, ResponseType::Asynchronous);
    file_source.set_response(Kind::Style, |_| {
        let style = r#"{"version":8,"sources":{"points":{"type":"geojson","data":{"type":"FeatureCollection","features":[]}}},"layers":[]}"#;
        Some(Response::ok(Arc::new(style.as_bytes().to_vec())))
    });
    let options = MapOptions { size: Size::new(256, 256), ..Default::default() };
    let mut map = super::test_map(file_source, options);
    map.jump_to(&CameraOptions::default());
    let points_1 =
        crate::map::FeatureStateSelector::feature("points", mln_style::feature::Identifier::String("1".into()));
    map.set_feature_state(&points_1, hover(true)).unwrap();

    // For each update that carries the style's source, whether it carried
    // any feature state.
    let reader = map.update_reader();
    // The waker's own reader, which goes before `reader`: dropping a reader
    // drops its waker under the slot's lock, which a reader's drop takes.
    let peek = Arc::new(Mutex::new(Some(reader.clone())));
    let carried: Arc<Mutex<Vec<bool>>> = Arc::default();
    let (waker_peek, waker_carried) = (Arc::clone(&peek), Arc::clone(&carried));
    reader.set_waker(Some(Arc::new(move || {
        if let Some(update) = waker_peek.lock().as_ref().and_then(UpdateReader::latest)
            && !update.parameters.style.sources().is_empty()
        {
            waker_carried.lock().push(!update.parameters.feature_states.is_empty());
        }
    })));

    map.load_style_url("http://style");
    map.process_events();
    run_loop.run_once(&mut ());
    map.renderer_events().push(RendererEvent::Invalidate);
    map.process_events();
    map.style_loader().wait_jobs();
    map.renderer_events().push(RendererEvent::Invalidate);
    map.process_events();
    peek.lock().take();
    assert!(map.style_document_loaded());
    let carried = carried.lock().clone();
    assert!(!carried.is_empty(), "no update carried the style's source");
    assert!(!carried.contains(&true), "an update carried the old state: {carried:?}");
}

#[test]
fn the_update_reader_sees_the_map_go() {
    let run_loop = Queue::<()>::new();
    let mut map = map(&run_loop);
    map.jump_to(&CameraOptions { zoom: Some(2.0), ..Default::default() });
    let reader = map.update_reader();
    let generation = reader.generation();
    let (_reader, wakes) = count_wakes(&map);
    assert!(reader.latest().is_some());
    assert!(!reader.is_closed());

    drop(map);
    assert!(reader.is_closed());
    assert!(reader.latest().is_none());
    assert_eq!(reader.generation(), generation);
    assert_eq!(wakes.load(Ordering::SeqCst), 1);
}

#[test]
fn an_update_reaches_a_reader_on_another_thread() {
    let run_loop = Queue::<()>::new();
    let mut map = map(&run_loop);
    let reader = map.update_reader();
    let (sender, receiver) = std::sync::mpsc::channel();
    reader.set_waker(Some(Arc::new(move || {
        let _ = sender.send(());
    })));
    let thread = std::thread::spawn(move || {
        receiver.recv().expect("a wake");
        reader.latest().map(|update| update.parameters.view.zoom())
    });
    map.jump_to(&CameraOptions { zoom: Some(4.0), ..Default::default() });
    let zoom = thread.join().expect("the reader thread").expect("an update");
    assert_abs_diff_eq!(zoom, 4.0, epsilon = 1e-9);
}

#[test]
fn each_reader_wakes_until_it_drops() {
    let run_loop = Queue::<()>::new();
    let mut map = map(&run_loop);
    let (first, first_wakes) = count_wakes(&map);
    let (second, second_wakes) = count_wakes(&map);
    map.set_tile_settings(&TileSettings { prefetch_zoom_delta: 1, ..map.snapshot().tile });
    assert_eq!(first_wakes.load(Ordering::SeqCst), 1);
    assert_eq!(second_wakes.load(Ordering::SeqCst), 1);

    drop(first);
    // A clone starts without a waker.
    #[expect(clippy::redundant_clone, reason = "the clone is what the test checks")]
    let _clone = second.clone();
    map.set_tile_settings(&TileSettings { prefetch_zoom_delta: 2, ..map.snapshot().tile });
    assert_eq!(first_wakes.load(Ordering::SeqCst), 1);
    assert_eq!(second_wakes.load(Ordering::SeqCst), 2);
}

/// Whether `update`'s only source updates synchronously.
fn publishes_synchronous(update: &Update) -> bool {
    let source = update.parameters.style.sources().iter().next().expect("a source");
    SourceData::<GeoJsonSourceType>::recover(source).is_some_and(|source| source.options.synchronous_update)
}

fn set_override_synchronous_update(map: &mut Map, value: bool) {
    let edit = GeoJsonSourceType::set_synchronous("points", value);
    map.edit_style(|style| style.apply(edit)).expect("a GeoJSON source");
}

#[test]
fn the_synchronous_update_override_publishes_an_update() {
    let run_loop = Queue::<()>::new();
    let mut map = map(&run_loop);
    map.jump_to(&CameraOptions::default());
    let reader = map.update_reader();
    map.load_style_json(
        r#"{"version":8,"sources":{"points":{"type":"geojson","synchronousUpdate":true,
            "data":{"type":"FeatureCollection","features":[]}}},"layers":[]}"#,
    );
    map.process_events();
    let before = map.update_generation();
    let published = reader.latest().expect("an update");
    assert!(publishes_synchronous(&published));

    set_override_synchronous_update(&mut map, false);
    assert_eq!(map.update_generation(), before + 1);
    assert!(!publishes_synchronous(&reader.latest().expect("an update")));
    // The update the renderer already has keeps its mode.
    assert!(publishes_synchronous(&published));

    // Setting the mode the source has publishes nothing.
    set_override_synchronous_update(&mut map, false);
    assert_eq!(map.update_generation(), before + 1);
}

const TERRAIN_STYLE: &str = r#"{"version":8,"sources":{
    "dem":{"type":"raster-dem","tiles":["https://example.com/{z}/{x}/{y}.png"]}},"layers":[]}"#;

fn published_terrain(reader: &UpdateReader) -> Option<(String, f32)> {
    let update = reader.latest().expect("an update");
    update.parameters.style.terrain().map(|terrain| (terrain.source.clone(), terrain.exaggeration))
}

#[test]
fn a_terrain_only_edit_publishes_a_style_with_the_terrain() {
    let run_loop = Queue::<()>::new();
    let mut map = map(&run_loop);
    map.load_style_json(TERRAIN_STYLE);
    map.process_events();
    map.drain_events();
    let reader = map.update_reader();
    let before = map.update_generation();

    map.edit_style(|style| style.set_root_property_json("terrain", r#"{"source":"dem"}"#)).unwrap();
    assert_eq!(map.update_generation(), before + 1);
    assert_eq!(published_terrain(&reader), Some(("dem".to_owned(), 1.0)));

    map.edit_style(|style| style.set_root_property_json("terrain", r#"{"source":"dem","exaggeration":2}"#)).unwrap();
    assert_eq!(map.update_generation(), before + 2);
    assert_eq!(published_terrain(&reader), Some(("dem".to_owned(), 2.0)));

    // What sets the terrain the style has publishes nothing.
    map.edit_style(|style| style.set_root_property_json("terrain", r#"{"source":"dem","exaggeration":2}"#)).unwrap();
    assert_eq!(map.update_generation(), before + 2);

    map.edit_style(|style| style.set_root_property_json("terrain", "null")).unwrap();
    assert_eq!(map.update_generation(), before + 3);
    assert_eq!(published_terrain(&reader), None);
}

#[test]
fn tiles_are_subdivided_only_while_the_view_shows_the_sphere() {
    const STEP: &str = r#"["step", ["zoom"], "vertical-perspective", 6, "mercator"]"#;
    const BLEND: &str = r#"["interpolate", ["linear"], ["zoom"], 5, "vertical-perspective", 6, "mercator"]"#;
    let globe = SubdivisionGranularitySetting::globe();
    let none = SubdivisionGranularitySetting::none();
    let cases = [
        (r#""mercator""#, 2.0, none),
        (r#""globe""#, 2.0, globe),
        (r#""globe""#, 11.5, globe),
        (r#""globe""#, 12.0, none),
        (r#""globe""#, 16.0, none),
        (STEP, 5.0, globe),
        (STEP, 7.0, none),
        (BLEND, 5.5, globe),
        (BLEND, 6.0, none),
    ];
    let run_loop = Queue::<()>::new();
    for (projection, zoom, expected) in cases {
        let mut map = map(&run_loop);
        map.load_style_json(&format!(
            r#"{{"version":8,"projection":{{"type":{projection}}},"sources":{{}},"layers":[]}}"#
        ));
        map.jump_to(&CameraOptions { zoom: Some(zoom), ..Default::default() });
        let update = map.update_reader().latest().expect("an update");
        assert_eq!(update.parameters.subdivision_granularity, expected, "{projection} at zoom {zoom}");
    }
}

#[test]
fn frames_published_together_appear_together_or_not_at_all() {
    use mln_style::bitmap::PremultipliedImage;
    use mln_style::image::{StyleImage, StyleImageSource};

    use crate::image::ImageFrame;

    let run_loop = Queue::<()>::new();
    let mut map = map(&run_loop);
    map.load_style_json(r#"{"version":8,"sources":{},"layers":[]}"#);
    map.process_events();
    let size = Size::new(2, 1);
    for id in ["one", "two"] {
        let source = StyleImageSource::Dynamic(size);
        map.set_style_image(StyleImage::new(id.into(), source, 1.0, false, vec![], vec![], None, None, None).unwrap())
            .unwrap();
    }
    let frame = |value| ImageFrame::Pixels(PremultipliedImage::from_vec(size, vec![value; 8]));
    let reader = map.update_reader();
    let before = reader.latest().unwrap();

    assert!(map.update_style_images([("one", frame(1)), ("missing", frame(1))]).is_err());
    assert!(map.update_style_images([("one", frame(1)), ("one", frame(2))]).is_err());
    let wrong_size = ImageFrame::Pixels(PremultipliedImage::new(Size::new(1, 1)));
    assert!(map.update_style_images([("one", frame(1)), ("two", wrong_size)]).is_err());
    assert_eq!(reader.latest().unwrap().generation, before.generation);

    map.update_style_images([("one", frame(1)), ("two", frame(2))]).unwrap();
    let after = reader.latest().unwrap();
    assert_eq!(after.parameters.image_frames.len(), 2);
    assert!(Arc::ptr_eq(&before.parameters.style, &after.parameters.style));
}

#[test]
fn dynamic_images_publish_only_the_latest_frame_without_changing_the_style() {
    use mln_style::bitmap::PremultipliedImage;
    use mln_style::image::{StyleImage, StyleImageSource};

    use crate::image::ImageFrame;

    let run_loop = Queue::<()>::new();
    let mut map = map(&run_loop);
    let style = r#"{"version":8,"sources":{},"layers":[]}"#;
    map.load_style_json(style);
    map.process_events();
    let size = Size::new(2, 1);
    let register =
        |source| StyleImage::new("badge".into(), source, 1.0, false, vec![], vec![], None, None, None).unwrap();
    let next = |value| ImageFrame::Pixels(PremultipliedImage::from_vec(size, vec![value; 8]));
    map.set_style_image(register(StyleImageSource::Pixels(PremultipliedImage::new(size)))).unwrap();
    assert!(map.update_style_image("badge", next(1)).is_err());
    map.set_style_image(register(StyleImageSource::Dynamic(size))).unwrap();
    let reader = map.update_reader();
    let before = reader.latest().unwrap();
    assert!(map.update_style_image("missing", next(1)).is_err());
    assert!(map.update_style_image("badge", ImageFrame::Pixels(PremultipliedImage::new(Size::new(1, 2)))).is_err());
    assert!(
        map.update_style_image("badge", ImageFrame::Pixels(PremultipliedImage::from_vec(size, vec![1; 4]))).is_err()
    );
    assert_eq!(reader.latest().unwrap().generation, before.generation);
    map.update_style_image("badge", next(2)).unwrap();
    let first = Arc::downgrade(&reader.latest().unwrap().parameters.image_frames["badge"]);
    map.update_style_image("badge", next(3)).unwrap();
    assert!(first.upgrade().is_none());
    let latest = reader.latest().unwrap();
    assert!(Arc::ptr_eq(&before.parameters.style, &latest.parameters.style));
    assert!(before.parameters.image_frames.is_empty());
    let ImageFrame::Pixels(pixels) = &*latest.parameters.image_frames["badge"] else { panic!() };
    assert_eq!(pixels.data, [3; 8]);
    map.remove_style_image("badge").unwrap();
    assert!(reader.latest().unwrap().parameters.image_frames.is_empty());
    map.set_style_image(register(StyleImageSource::Dynamic(size))).unwrap();
    map.update_style_image("badge", next(4)).unwrap();
    map.load_style_json(style);
    map.process_events();
    assert!(reader.latest().unwrap().parameters.image_frames.is_empty());
}

#[test]
fn clear_gpu_image_frames_releases_gpu_frames_and_keeps_pixel_frames() {
    use mln_gfx::gpu::TextureRegion;
    use mln_style::bitmap::PremultipliedImage;
    use mln_style::image::{StyleImage, StyleImageSource};

    use crate::image::{GpuImage, GpuImageSource, ImageFrame};

    struct StubImage;
    impl GpuImageSource for StubImage {}

    let run_loop = Queue::<()>::new();
    let mut map = map(&run_loop);
    map.load_style_json(r#"{"version":8,"sources":{},"layers":[]}"#);
    map.process_events();

    let size = Size::new(2, 2);
    for id in ["gpu", "cpu"] {
        let img =
            StyleImage::new(id.into(), StyleImageSource::Dynamic(size), 1.0, false, vec![], vec![], None, None, None)
                .unwrap();
        map.set_style_image(img).unwrap();
    }

    let reader = map.update_reader();
    let gpu_source = GpuImage::new(StubImage);
    let weak = gpu_source.downgrade();
    let region = TextureRegion { x: 0, y: 0, size: mln_gfx::Size::new(2, 2) };
    map.update_style_images([
        ("gpu", ImageFrame::texture(gpu_source, region)),
        ("cpu", ImageFrame::Pixels(PremultipliedImage::from_vec(size, vec![9; 16]))),
    ])
    .unwrap();
    assert!(weak.upgrade().is_some());

    // Also verify a held update inside a command group releases GPU frames.
    map.begin_command_group();
    let held_source = GpuImage::new(StubImage);
    let held_weak = held_source.downgrade();
    map.update_style_image("gpu", ImageFrame::texture(held_source, region)).unwrap();
    assert!(held_weak.upgrade().is_some());

    let gen_before = reader.latest().unwrap().generation;
    map.clear_gpu_image_frames();
    assert!(weak.upgrade().is_none(), "latest update slot must drop GPU frames");
    assert!(held_weak.upgrade().is_none(), "held update slot must drop GPU frames");
    let after = reader.latest().unwrap();
    assert_eq!(after.generation, gen_before, "clearing GPU frames must not bump generation");
    assert!(!after.parameters.image_frames.contains_key("gpu"));
    assert!(after.parameters.image_frames.contains_key("cpu"));
    map.end_command_group().unwrap();
}

#[test]
fn dynamic_image_source_frames_update_without_reloading_source() {
    use mln_gfx::gpu::TextureRegion;
    use mln_style::bitmap::PremultipliedImage;
    use mln_style::error::ErrorKind;
    use mln_style::geo::LatLng;
    use mln_style::image::{StyleImage, StyleImageSource};
    use mln_style::sources::ImageSourceType;

    use crate::image::{DynamicImageTarget, GpuImage, GpuImageSource, ImageFrame};

    struct StubImage;
    impl GpuImageSource for StubImage {}

    let run_loop = Queue::<()>::new();
    let mut map = map(&run_loop);
    let style = r#"{
        "version": 8,
        "sources": {
            "overlay": {
                "type": "image",
                "coordinates": [[0, 10], [10, 10], [10, 0], [0, 0]]
            }
        },
        "layers": []
    }"#;
    map.load_style_json(style);
    map.process_events();

    let badge = StyleImage::new(
        "badge".into(),
        StyleImageSource::Dynamic(Size::new(2, 2)),
        1.0,
        false,
        vec![],
        vec![],
        None,
        None,
        None,
    )
    .unwrap();
    map.set_style_image(badge).unwrap();

    let reader = map.update_reader();
    let before = reader.latest().unwrap();

    // Atomic validation: unknown source leaves style image untouched.
    let sheet = GpuImage::new(StubImage);
    let region = TextureRegion { x: 0, y: 0, size: mln_gfx::Size::new(2, 2) };
    assert!(
        map.update_dynamic_frames([
            (DynamicImageTarget::StyleImage("badge".into()), ImageFrame::texture(sheet.clone(), region)),
            (DynamicImageTarget::ImageSource("missing".into()), ImageFrame::texture(sheet.clone(), region)),
        ])
        .is_err()
    );
    assert!(reader.latest().unwrap().parameters.image_frames.is_empty());

    // Publishing both together updates neither the style nor the source load count.
    let weak = sheet.downgrade();
    map.update_dynamic_frames([
        (DynamicImageTarget::StyleImage("badge".into()), ImageFrame::texture(sheet.clone(), region)),
        (DynamicImageTarget::ImageSource("overlay".into()), ImageFrame::texture(sheet, region)),
    ])
    .unwrap();
    let after = reader.latest().unwrap();
    assert!(Arc::ptr_eq(&before.parameters.style, &after.parameters.style));
    assert!(after.parameters.image_frames.contains_key("badge"));
    assert!(after.parameters.image_source_frames.contains_key("overlay"));

    // Updating coordinates keeps the dynamic frame intact.
    let moved = [
        LatLng::new(12.0, 0.0).unwrap(),
        LatLng::new(12.0, 10.0).unwrap(),
        LatLng::new(0.0, 10.0).unwrap(),
        LatLng::new(0.0, 0.0).unwrap(),
    ];
    map.edit_loaded_style(|s| s.apply(ImageSourceType::set_coordinates("overlay", moved))).unwrap();
    assert!(reader.latest().unwrap().parameters.image_source_frames.contains_key("overlay"));

    // clear_gpu_image_frames drops GPU frames from both style images and image sources.
    drop(before);
    drop(after);
    map.clear_gpu_image_frames();
    assert!(weak.upgrade().is_none());
    let cleared = reader.latest().unwrap();
    assert!(cleared.parameters.image_source_frames.is_empty());

    // Replacing the source with a brand-new source of the same ID in one edit
    // drops the old frame even when both start with `load == 0`.
    let px = || ImageFrame::Pixels(PremultipliedImage::from_vec(Size::new(1, 1), vec![1, 2, 3, 4]));
    map.update_dynamic_frames([(DynamicImageTarget::ImageSource("overlay".into()), px())]).unwrap();
    assert!(reader.latest().unwrap().parameters.image_source_frames.contains_key("overlay"));
    map.edit_loaded_style(|s| {
        s.apply(mln_style::Edit::RemoveSource("overlay".into()))?;
        s.apply(mln_style::Edit::AddSource(mln_style::sources::image_source("overlay", moved)))
    })
    .unwrap();
    assert!(reader.latest().unwrap().parameters.image_source_frames.is_empty());

    // Setting a CPU frame and then switching to a URL clears the dynamic frame
    // and rejects subsequent dynamic frames as static (`InvalidState`).
    map.update_dynamic_frames([(DynamicImageTarget::ImageSource("overlay".into()), px())]).unwrap();
    assert!(reader.latest().unwrap().parameters.image_source_frames.contains_key("overlay"));
    map.edit_loaded_style(|s| s.apply(ImageSourceType::set_url("overlay", "https://example.com/a.png"))).unwrap();
    assert!(reader.latest().unwrap().parameters.image_source_frames.is_empty());
    let err = map.update_dynamic_frames([(DynamicImageTarget::ImageSource("overlay".into()), px())]).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::InvalidState);
}
