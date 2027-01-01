//! Styles that load from the cache and the network, and what a loaded style
//! reports and requests.

use std::collections::BTreeSet;
use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender, channel};

use mln_rs::mln_engine::camera::CameraOptions;
use mln_rs::mln_engine::map::{MapEvent, MapMode};
use mln_rs::mln_engine::storage::chrono::Timestamp;
use mln_rs::mln_engine::storage::{Kind, Response};
use mln_rs::mln_style::bitmap::PremultipliedImage;
use mln_rs::{Context, ContextOptions, MapOptions, ResourceRequest};
use parking_lot::{Condvar, Mutex};
use serde_json::Value;
use tempfile::TempDir;

use crate::support::{
    StillMap, StillOptions, center_pixel, differing, file_response, ll, not_found, read_file, recv, serve,
};

/// A context that keeps its cache in `dir`.
fn cached_context(dir: &TempDir) -> Context {
    let options = ContextOptions { cache_path: Some(dir.path().join("cache.db")), ..ContextOptions::default() };
    mln_rs::context(&options).expect("a context")
}

/// `response`, which went stale at the epoch.
fn expired(mut response: Response) -> Response {
    response.caching.expires = Some(Timestamp::from_secs(0));
    response
}

/// The last segment of `url`'s path.
fn file_name(url: &str) -> &str {
    url.rsplit('/').next().unwrap_or(url)
}

/// A provider that holds its requests until it opens, and then answers them
/// and those after with `answer`.
struct Gate<F> {
    /// Whether it opened, and the requests it holds until then.
    state: Mutex<(bool, Vec<ResourceRequest>)>,
    answer: F,
}

impl<F: Fn(&ResourceRequest) -> Response + Send + Sync + 'static> Gate<F> {
    /// Sets `context`'s provider to one that holds every request, and
    /// answers them with `answer` once [`open`](Self::open) is called.
    fn install(context: &Context, answer: F) -> Arc<Self> {
        let gate = Arc::new(Gate { state: Mutex::new((false, Vec::new())), answer });
        let provider = Arc::clone(&gate);
        context.set_resource_provider(move |request: ResourceRequest| {
            let mut state = provider.state.lock();
            if state.0 {
                drop(state);
                let response = (provider.answer)(&request);
                let _ = request.respond(response);
            } else {
                state.1.push(request);
            }
        });
        gate
    }

    /// Answers the requests held so far, and those after at once.
    fn open(&self) {
        let held = {
            let mut state = self.state.lock();
            state.0 = true;
            std::mem::take(&mut state.1)
        };
        for request in held {
            let response = (self.answer)(&request);
            let _ = request.respond(response);
        }
    }
}

/// A style with no sources publishes an update once it loads: a continuous
/// map whose camera was set first, so that the style's default camera
/// doesn't jump it, still renders the style and finishes loading.
#[test]
fn a_sourceless_style_loaded_after_the_camera_renders() {
    let mut map = StillMap::continuous();
    map.jump(CameraOptions { center: Some(ll(10.0, 20.0)), zoom: Some(3.0), ..Default::default() });
    map.load_json(
        r##"{"version": 8, "sources": {}, "layers": [
            {"id": "bg", "type": "background", "paint": {"background-color": "#00ff00"}}
        ]}"##,
    );

    map.settle();
    assert!(map.events.iter().any(|event| matches!(event, MapEvent::LoadingFinished)));
    assert_eq!(center_pixel(&map.image()), [0, 255, 0, 255]);
}

/// A map shows what the cache holds while the network doesn't answer, even
/// once it has expired: what the map that filled the cache showed.
#[test]
fn an_expired_cache_stands_in_for_a_network_that_never_answers() {
    let style_url = "http://127.0.0.1:3000/style.json";
    let dir = TempDir::new().unwrap();
    let online = {
        // The cache gets expired copies of everything the map needs.
        let mut seeding = StillMap::on(cached_context(&dir), StillOptions::default());
        serve(&seeding.context, |resource| {
            let file = match file_name(&resource.url) {
                "sprite.json" | "sprite.png" | "streets.json" | "style.json" | "0-0-0.vector.pbf" => {
                    file_name(&resource.url).to_owned()
                }
                "0-255.pbf" => "glyph.pbf".to_owned(),
                _ => return not_found(),
            };
            expired(file_response(&format!("test/fixtures/map/offline/{file}")))
        });
        seeding.load_url(style_url);
        seeding.render()
    };

    // The network never answers: the gate never opens.
    let mut map = StillMap::on(cached_context(&dir), StillOptions::default());
    Gate::install(&map.context, |_: &ResourceRequest| not_found());
    map.load_url(style_url);
    let offline = map.render();
    assert!(offline.data.chunks(4).any(|pixel| pixel[3] > 0), "the map draws");
    assert_eq!(0, differing(&offline, &online));
}

const STYLE_URL: &str = "https://example.com/maps/test";

/// Creates a headless map on `context` with a condvar waker, loads `url`, and
/// waits for `MapEvent::StyleLoaded`.
fn create_and_load_url(context: &Context, url: &str) -> (mln_rs::Map, Arc<(Mutex<bool>, Condvar)>) {
    let mut map = context.create_map(MapOptions::default()).unwrap();
    let woken = Arc::new((Mutex::new(false), Condvar::new()));
    let signal = Arc::clone(&woken);
    map.set_waker(Some(Arc::new(move || {
        *signal.0.lock() = true;
        signal.1.notify_all();
    })));
    map.set_style_url(url);
    loop {
        map.process_events();
        if map.drain_events().iter().any(|event| matches!(event, MapEvent::StyleLoaded { .. })) {
            return (map, woken);
        }
        let mut flag = woken.0.lock();
        if !*flag {
            woken.1.wait(&mut flag);
        }
        *flag = false;
    }
}

/// A context whose cache holds a copy of empty.json for [`STYLE_URL`] that
/// has expired, and the revalidations of that copy that its provider gets
/// after, unanswered.
fn expired_style_context(dir: &TempDir) -> (Context, Receiver<ResourceRequest>) {
    let context = cached_context(dir);
    let (sender, revalidations): (Sender<ResourceRequest>, _) = channel();
    let sender = Mutex::new(sender);
    context.set_resource_provider(move |request: ResourceRequest| {
        // The cached copy is usable, so the revalidation carries its
        // validators rather than its data.
        if request.resource().prior.as_ref().and_then(|prior| prior.caching.expires).is_some() {
            sender.lock().send(request).unwrap();
        } else {
            let _ = request.respond(expired(file_response("test/fixtures/api/empty.json")));
        }
    });
    // A map caches the expired copy. Dropped, it cancels its own
    // revalidations, which go: the tests answer their maps' alone.
    let (caching, _) = create_and_load_url(&context, STYLE_URL);
    drop(caching);
    while revalidations.try_recv().is_ok() {}
    (context, revalidations)
}

/// The next revalidation that a map that's still live waits for.
#[track_caller]
fn live_revalidation(revalidations: &Receiver<ResourceRequest>) -> ResourceRequest {
    loop {
        let revalidation = recv(revalidations);
        if !revalidation.is_cancelled() {
            return revalidation;
        }
    }
}

/// A fresh style with one layer, "revalidated".
fn revalidated_style() -> Response {
    let style = r#"{"version": 8, "sources": {}, "layers": [{"id": "revalidated", "type": "background"}]}"#;
    Response::ok(Arc::new(style.as_bytes().to_vec()))
}

/// A map that shows an expired style from the cache takes the style that
/// its revalidation brings and reports that it loaded, unless an edit to the
/// style, or a projection set at runtime, came before it.
#[test]
fn a_revalidated_style_replaces_an_expired_one_that_nothing_edited() {
    for edit in ["nothing", "a layer", "the projection"] {
        let dir = TempDir::new().unwrap();
        let (context, revalidations) = expired_style_context(&dir);
        let (mut map, woken) = create_and_load_url(&context, STYLE_URL);
        let revalidation = live_revalidation(&revalidations);
        match edit {
            "a layer" => {
                map.add_style_layer_json(r#"{"id": "bg", "type": "background"}"#, None).unwrap();
            }
            "the projection" => {
                map.set_style_root_property("projection", r#"{"type": "globe"}"#).unwrap();
            }
            _ => {}
        }
        revalidation.respond(revalidated_style()).unwrap();
        if edit == "nothing" {
            loop {
                map.process_events();
                if map.drain_events().iter().any(|event| matches!(event, MapEvent::StyleLoaded { .. })) {
                    break;
                }
                let mut flag = woken.0.lock();
                if !*flag {
                    woken.1.wait(&mut flag);
                }
                *flag = false;
            }
            assert!(map.style().layer("revalidated").is_some(), "the revalidated style loads");
            continue;
        }
        // Pump any response that arrived, and verify the edit stays and the
        // revalidated style never loads.
        map.process_events();
        if edit == "a layer" {
            assert!(map.style().layer("bg").is_some(), "the added layer stays");
        } else {
            let projection = map.style_root_property("projection").unwrap().expect("a projection");
            let projection: Value = serde_json::from_str(&projection).unwrap();
            assert_eq!(projection["type"], "globe", "{projection}");
        }
        assert!(map.style().layer("revalidated").is_none(), "{edit}");
    }
}

/// The fixture of the expired sprite test for the file `file`: its style,
/// source and sprite sheet's JSON, or the offline test's tile and sprite
/// image.
fn online_fixture(file: &str) -> Response {
    match file {
        "sprite.png" | "0-0-0.vector.pbf" => file_response(&format!("test/fixtures/map/offline/{file}")),
        _ => file_response(&format!("test/fixtures/map/online/{file}")),
    }
}

/// The network's copy of the expired test's sprite sheet index: the cached
/// copy's images "a", "b" and "c", and a new one, "d".
fn revalidated_sprite_json() -> Response {
    let mut index: Value = serde_json::from_str(&read_file("test/fixtures/map/online/sprite.json")).unwrap();
    index["d"] = index["a"].clone();
    Response::ok(Arc::new(index.to_string().into_bytes()))
}

/// A sprite sheet that expired in the cache loads again once the network
/// answers, after the map has loaded from the cache, and its images stay in
/// the style.
#[test]
fn an_expired_sprite_sheet_loads_again_once_the_network_answers() {
    let style_url = "http://127.0.0.1:3000/online/style.json";
    let dir = TempDir::new().unwrap();
    {
        // The cache gets copies of the style, its source and tile that never
        // expire, and expired ones of the sprite sheet.
        let mut seeding = StillMap::on(cached_context(&dir), StillOptions::default());
        serve(&seeding.context, |resource| {
            let response = online_fixture(file_name(&resource.url));
            if matches!(resource.kind, Kind::SpriteJSON | Kind::SpriteImage) { expired(response) } else { response }
        });
        seeding.load_url(style_url);
        seeding.render();
    }

    let mut map =
        StillMap::on(cached_context(&dir), StillOptions { mode: MapMode::Continuous, ..StillOptions::default() });
    let sprites_served = Arc::new(Mutex::new(BTreeSet::new()));
    let gate = Gate::install(&map.context, {
        let sprites_served = Arc::clone(&sprites_served);
        move |request: &ResourceRequest| {
            let resource = request.resource();
            let file = file_name(&resource.url).to_owned();
            match resource.kind {
                Kind::SpriteJSON | Kind::SpriteImage => {
                    sprites_served.lock().insert(file.clone());
                    if resource.kind == Kind::SpriteJSON { revalidated_sprite_json() } else { online_fixture(&file) }
                }
                // The cache asks the network about every copy. These are
                // current: a new style would replace the one loaded, and its
                // images, until its own sprite sheet loads.
                _ => Response::not_modified(),
            }
        }
    });
    map.load_url(style_url);
    map.settle();
    assert!(sprites_served.lock().is_empty());
    assert!(map.map.style().image("a").is_some(), "the cached sprite sheet loads");
    assert!(map.map.style().image("d").is_none());

    // The network answers once the map has loaded from the cache, as it
    // would coming online then. Each sprite sheet that loads ends with a
    // `SpriteLoaded`, and the network's has "d".
    gate.open();
    while map.map.style().image("d").is_none() {
        map.wait_wake();
    }
    assert_eq!(BTreeSet::from(["sprite.json".to_owned(), "sprite.png".to_owned()]), *sprites_served.lock());
    for image in ["a", "b", "c"] {
        assert!(map.map.style().image(image).is_some(), "{image}");
    }
}

/// Switching styles drops the glyphs of the font stacks the new style no
/// longer uses, so switching back requests them again, and keeps the glyphs
/// of those it still uses. The glyphs stay out of the ambient cache, so each
/// load of them asks the provider before the still is drawn.
#[test]
fn style_switch_evicts_the_glyphs_of_unused_font_stacks() {
    let mut map = StillMap::still();
    let requests = serve(&map.context, |resource| match resource.kind {
        Kind::Glyphs => {
            let mut r = file_response("test/fixtures/resources/glyphs.pbf");
            r.no_store = true;
            r
        }
        _ => not_found(),
    });
    let style = |fonts: &[&str]| {
        let layers: Vec<String> = fonts
            .iter()
            .map(|font| {
                format!(
                    r#"{{"id": "{font}", "type": "symbol", "source": "point",
                        "layout": {{"text-field": "a", "text-font": ["{font}"]}}}}"#
                )
            })
            .collect();
        format!(
            r#"{{
                "version": 8,
                "glyphs": "test://glyphs/{{fontstack}}/{{range}}.pbf",
                "sources": {{
                    "point": {{"type": "geojson", "data": {{"type": "Point", "coordinates": [0, 0]}}}}
                }},
                "layers": [{}]
            }}"#,
            layers.join(", ")
        )
    };

    map.load_json(&style(&["Kept", "Dropped"]));
    map.render();
    assert_eq!(requests.count(Kind::Glyphs), 2, "{:?}", requests.all());
    requests.clear();
    map.load_json(&style(&["Kept"]));
    map.render();
    assert_eq!(requests.count(Kind::Glyphs), 0, "{:?}", requests.all());

    map.load_json(&style(&["Kept", "Dropped"]));
    map.render();
    assert_eq!(requests.urls(Kind::Glyphs), ["test://glyphs/Dropped/0-255.pbf"]);
}

/// A style whose glyphs come from another URL draws the labels of the tiles
/// that the map already shows with that URL's glyphs, as a map that began
/// with it does: after a style with another glyphs URL, and after one with
/// none, whose labels the device's fonts drew. The tiles stay: they are
/// asked for once.
#[rstest::rstest]
#[case::after_another_url(r#""glyphs": "one://glyphs/{fontstack}/{range}.pbf","#)]
#[case::after_no_url("")]
fn a_new_glyphs_url_draws_the_shown_tiles_labels_with_its_glyphs(#[case] glyphs_before: &str) {
    let serve_all = |map: &StillMap| {
        serve(&map.context, |resource| {
            let file = match (resource.kind, resource.url.split_once("://")) {
                (Kind::Tile, _) => "test/fixtures/map/offline/0-0-0.vector.pbf",
                (Kind::Glyphs, Some(("one", _))) => "test/fixtures/resources/glyphs.pbf",
                (Kind::Glyphs, Some(("two", _))) => "test/fixtures/map/offline/glyph.pbf",
                _ => return not_found(),
            };
            let mut response = file_response(file);
            response.no_store = true;
            response
        })
    };
    let style = |glyphs: &str| {
        format!(
            r#"{{
                "version": 8,
                {glyphs}
                "sources": {{"tiles": {{"type": "vector", "maxzoom": 0, "tiles": ["tiles://{{z}}-{{x}}-{{y}}"]}}}},
                "layers": [{{"id": "label", "type": "symbol", "source": "tiles", "source-layer": "admin",
                    "layout": {{"text-field": "Text", "text-font": ["Font"], "text-size": 48}}}}]
            }}"#
        )
    };
    let glyphs_after = r#""glyphs": "two://glyphs/{fontstack}/{range}.pbf","#;

    let mut map = StillMap::still();
    let requests = serve_all(&map);
    map.load_json(&style(glyphs_before));
    let before = map.render();
    map.load_json(&style(glyphs_after));
    let after = map.render();
    assert_eq!(requests.count(Kind::Tile), 1, "{:?}", requests.all());
    assert_eq!(requests.urls(Kind::Glyphs).last().map(String::as_str), Some("two://glyphs/Font/0-255.pbf"));

    let mut began_with_it = StillMap::still();
    serve_all(&began_with_it);
    began_with_it.load_json(&style(glyphs_after));
    assert_eq!(after.data, began_with_it.render().data);
    assert_ne!(after.data, before.data, "the fixtures' glyphs differ");
}

/// A style with another font face shapes the labels of the tiles that the
/// map already shows with it, as a map that began with it does.
#[test]
fn a_new_font_face_shapes_the_shown_tiles_labels() {
    let options = || StillOptions {
        map: MapOptions { system_fonts: false, local_ideographs: false, ..MapOptions::default() },
        ..StillOptions::default()
    };
    let serve_all = |map: &StillMap| {
        serve(&map.context, |resource| {
            let file = match (resource.kind, resource.url.as_str()) {
                (Kind::Tile, _) => "test/fixtures/map/offline/0-0-0.vector.pbf",
                (_, "fonts/khmer.ttf") => "../crates/core/engine/tests/fixtures/khmer.ttf",
                (_, "fonts/serbian.ttf") => "../crates/core/engine/tests/fixtures/serbian-forms.ttf",
                _ => return not_found(),
            };
            // Kept out of the cache, so that each load asks here.
            let mut response = file_response(file);
            response.no_store = true;
            response
        })
    };
    let style = |font: &str| {
        format!(
            r#"{{
                "version": 8,
                "font-faces": {{"Font": [{{"url": "fonts/{font}.ttf"}}]}},
                "sources": {{"tiles": {{"type": "vector", "maxzoom": 0, "tiles": ["tiles://{{z}}-{{x}}-{{y}}"]}}}},
                "layers": [{{"id": "label", "type": "symbol", "source": "tiles", "source-layer": "admin",
                    "layout": {{"text-field": "б", "text-font": ["Font"], "text-size": 48}}}}]
            }}"#
        )
    };
    let drawn =
        |image: &PremultipliedImage| image.data.as_chunks::<4>().0.iter().filter(|pixel| pixel[3] > 200).count();

    let mut map = StillMap::new(options());
    let requests = serve_all(&map);
    map.load_json(&style("khmer"));
    assert_eq!(drawn(&map.render()), 0, "the Khmer font has no 'б'");
    map.load_json(&style("serbian"));
    let after = map.render();
    assert_eq!(requests.count(Kind::Tile), 1, "{:?}", requests.all());

    let mut began_with_it = StillMap::new(options());
    serve_all(&began_with_it);
    began_with_it.load_json(&style("serbian"));
    let expected = began_with_it.render();
    assert!(drawn(&expected) > 0, "the Serbian font draws 'б'");
    assert_eq!(after.data, expected.data);

    // The same style again has the same faces: its tiles stay as they are,
    // and ask for nothing.
    requests.clear();
    map.load_json(&style("serbian"));
    assert_eq!(map.render().data, expected.data);
    assert_eq!(requests.all(), []);
}
