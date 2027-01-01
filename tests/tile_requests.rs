//! The requests of tiles and glyphs: how they are made, and how maps carry
//! on when they fail.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use mln_rs::mln_engine::RenderMode;
use mln_rs::mln_engine::camera::CameraOptions;
use mln_rs::mln_engine::map::MapEvent;
use mln_rs::mln_engine::storage::response::Reason;
use mln_rs::mln_engine::storage::{Kind, ResourceError, Response, StoragePolicy};
use mln_rs::mln_style::Edit;
use mln_rs::{RenderedQueryOptions, ResourceRequest};
use parking_lot::Mutex;

use crate::support::display::Display;
use crate::support::{StillMap, StillOptions, file_response, not_found, serve};

/// A response that the server failed with `message`.
fn server_error(message: &str) -> Response {
    Response::error(ResourceError::new(Reason::Server, message))
}

fn no_content() -> Response {
    Response::no_content()
}

fn loading_finished(events: &[MapEvent]) -> bool {
    events.iter().any(|event| matches!(event, MapEvent::LoadingFinished))
}

/// Draws the frames that a continuous map asks for until it has reported
/// that it finished loading.
#[track_caller]
fn frames_until_loaded(map: &mut Display) {
    let since = map.event_count();
    map.frames_until(since, loading_finished, |_| false);
}

/// A volatile source's tile requests ask to stay out of the persistent
/// cache.
#[test]
fn a_volatile_source_requests_its_tiles_volatile() {
    let mut map = Display::new(StillOptions::default());
    let policies = Arc::new(Mutex::new(Vec::new()));
    {
        let policies = Arc::clone(&policies);
        serve(&map.context, move |resource| {
            if resource.kind == Kind::Tile {
                policies.lock().push(resource.storage_policy);
            }
            no_content()
        });
    }
    map.load_json(r#"{"version": 8, "sources": {}, "layers": []}"#);
    {
        // One group, so no frame takes the source before it is volatile.
        map.map.begin_command_group();
        map.map.add_style_source_json("vector", r#"{"type": "vector", "tiles": ["a/{z}/{x}/{y}"]}"#).unwrap();
        map.map
            .edit_loaded_style(|style| {
                let mut common = *style.source("vector").unwrap().common();
                common.volatile = true;
                style.apply(Edit::SetSourceCommon { id: "vector".to_owned(), common })
            })
            .unwrap();
        let layer = r#"{"id": "water", "type": "fill", "source": "vector", "source-layer": "water"}"#;
        map.map.add_style_layer_json(layer, None).unwrap();
        map.map.end_command_group().unwrap();
    }
    map.jump(CameraOptions { zoom: Some(16.0), ..Default::default() });
    frames_until_loaded(&mut map);

    let policies = policies.lock();
    assert!(!policies.is_empty(), "no tile was requested");
    assert!(policies.iter().all(|policy| *policy == StoragePolicy::Volatile), "{policies:?}");
}

/// Serves requests of `kind` with an error while the returned flag is set,
/// then with `response`, and every other request with not found. Returns
/// the flag, and the count of the requests of `kind`.
fn fail_requests(map: &StillMap, kind: Kind, response: Response) -> (Arc<AtomicBool>, impl Fn() -> usize + use<>) {
    let failing = Arc::new(AtomicBool::new(true));
    let flag = Arc::clone(&failing);
    let requests = serve(&map.context, move |resource| {
        if resource.kind != kind {
            not_found()
        } else if flag.load(Ordering::SeqCst) {
            server_error("failed")
        } else {
            response.clone()
        }
    });
    (failing, move || requests.count(kind))
}

/// The labels drawn at the center of a 256 by 256 map.
fn labels(map: &mut StillMap) -> usize {
    map.query_point(128.0, 128.0, &RenderedQueryOptions::default()).len()
}

/// A still image fails with a resource that failed to load, and the next
/// one asks for it again, and draws what it then gets; the one after asks
/// for nothing. A tile laid out without a glyph range lays out again with
/// it.
#[test]
fn a_still_image_retries_what_failed_to_load() {
    struct Case {
        name: &'static str,
        kind: Kind,
        style: &'static str,
        response: fn() -> Response,
        /// Whether the map draws a label once the resource loads.
        labels: bool,
    }
    let cases = [
        Case {
            name: "vector tile",
            kind: Kind::Tile,
            style: r#"{"version": 8,
                "sources": {"tiles": {"type": "vector", "tiles": ["http://example.com/{z}/{x}/{y}.pbf"], "maxzoom": 0}},
                "layers": [{"id": "fill", "type": "fill", "source": "tiles", "source-layer": "any"}]}"#,
            response: no_content,
            labels: false,
        },
        Case {
            name: "raster tile",
            kind: Kind::Tile,
            style: r#"{"version": 8,
                "sources": {"tiles": {"type": "raster", "tiles": ["http://example.com/{z}/{x}/{y}.png"], "maxzoom": 0}},
                "layers": [{"id": "raster", "type": "raster", "source": "tiles"}]}"#,
            response: no_content,
            labels: false,
        },
        Case {
            name: "glyph range",
            kind: Kind::Glyphs,
            style: r#"{"version": 8,
                "glyphs": "http://example.com/{fontstack}/{range}.pbf",
                "sources": {"point": {"type": "geojson", "data": {"type": "Point", "coordinates": [0, 0]}}},
                "layers": [{"id": "label", "type": "symbol", "source": "point", "layout": {"text-field": "A"}}]}"#,
            response: || file_response("test/fixtures/resources/glyphs.pbf"),
            labels: true,
        },
    ];
    for case in &cases {
        let mut map = StillMap::still();
        let (failing, requests) = fail_requests(&map, case.kind, (case.response)());
        map.load_json(case.style);

        let error = map.try_render().expect_err(case.name);
        assert_eq!(error.message(), "failed", "{}", case.name);
        let failed = requests();
        assert!(failed >= 1, "{}", case.name);
        if case.labels {
            assert_eq!(labels(&mut map), 0, "{}", case.name);
        }

        failing.store(false, Ordering::SeqCst);
        map.try_render().unwrap_or_else(|error| panic!("{}: {error}", case.name));
        let answered = requests();
        assert_eq!(answered, failed + 1, "{}", case.name);
        if case.labels {
            assert_eq!(labels(&mut map), 1, "{}", case.name);
        }

        // Nothing failed, so nothing is asked for again.
        map.try_render().unwrap_or_else(|error| panic!("{}: {error}", case.name));
        assert_eq!(requests(), answered, "{}", case.name);
    }
}

const FAILING_VECTOR_STYLE: &str = r#"{
  "version": 8,
  "sources": {
    "mapbox": {"type": "vector", "tiles": ["http://example.com/{z}-{x}-{y}.vector.pbf"]}
  },
  "layers": [{"id": "water", "type": "fill", "source": "mapbox", "source-layer": "water"}]
}"#;

const LINE_LAYER: &str = r#"{"id": "line", "type": "line", "source": "mapbox", "source-layer": "water"}"#;

/// A still image after one that a tile's error failed fails with the error
/// again, though a new layer lays the errored tile out again first.
#[test]
fn a_still_image_after_a_tile_error_reports_it_again() {
    let mut map = StillMap::still();
    serve(&map.context, |_| server_error("Tile failed"));
    map.load_json(FAILING_VECTOR_STYLE);
    assert_eq!(map.try_render().err().map(mln_rs::Error::into_message).as_deref(), Some("Tile failed"));

    map.map.add_style_layer_json(LINE_LAYER, None).unwrap();
    assert_eq!(map.try_render().err().map(mln_rs::Error::into_message).as_deref(), Some("Tile failed"));
}

/// A continuous map whose vector tile requests fail finishes loading, and
/// draws a full frame again after a new layer lays the failed tiles out
/// again.
#[test]
fn a_continuous_map_finishes_loading_when_its_tile_requests_fail() {
    let mut map = Display::new(StillOptions::default());
    serve(&map.context, |_| server_error("Tile failed"));
    map.load_json(FAILING_VECTOR_STYLE);
    frames_until_loaded(&mut map);

    map.map.add_style_layer_json(LINE_LAYER, None).unwrap();
    let since = map.event_count();
    map.frames_until(since, |_| false, |status| status.mode == RenderMode::Full);
}

/// A continuous map whose tiles all fail to parse finishes loading, even
/// when they fail after the map stopped drawing frames.
#[test]
fn a_continuous_map_finishes_loading_when_its_tiles_fail() {
    let mut map = Display::new(StillOptions::default());
    // The tile requests the map made, until the map stopped drawing frames:
    // then `None`, and the requests from then on are answered at once.
    let held: Arc<Mutex<Option<Vec<ResourceRequest>>>> = Arc::new(Mutex::new(Some(Vec::new())));
    let invalid = || file_response("test/fixtures/map/invalid_utf8/invalidutf8feature.mvt");
    {
        let held = Arc::clone(&held);
        map.context.set_resource_provider(move |request: ResourceRequest| {
            if request.resource().kind != Kind::Tile {
                let _ = request.respond(not_found());
            } else if let Some(held) = &mut *held.lock() {
                held.push(request);
            } else {
                let _ = request.respond(invalid());
            }
        });
    }
    map.jump(CameraOptions { zoom: Some(11.0), ..Default::default() });
    map.load_json(
        r#"{
      "version": 8,
      "sources": {
        "invalidutf8": {"type": "vector", "tiles": ["http://example.com/{z}-{x}-{y}.vector.pbf"]}
      },
      "layers": [{
        "id": "mountain_peak", "type": "symbol", "source": "invalidutf8", "source-layer": "points",
        "layout": {"text-field": "{name}"}
      }]
    }"#,
    );

    // The tiles are answered once a frame needed no repaint, so no frame is
    // coming when they fail.
    let since = map.event_count();
    map.frames_until(since, |_| false, |status| !status.needs_repaint);
    let since = map.event_count();
    let requests = held.lock().take().expect("the held requests");
    for request in requests {
        let _ = request.respond(invalid());
    }
    map.frames_until(since, loading_finished, |_| false);
}
