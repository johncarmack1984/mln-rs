// Events, snapshots and style loads.

use std::sync::Arc;

use httpmock::MockServer;
use mln_engine::RendererEvent;
use mln_engine::map::MapEvent;
use mln_runtime::{
    ErrorKind, EventMask, EventSource, EventType, MapOptions, Reply, ResourceRequest, RuntimeEvent, RuntimeEventKind,
};
use parking_lot::Mutex;

use crate::support::{EMPTY_STYLE, EventLog, map, map_options, map_with, runtime, start, wait, wait_err};

fn is_map_event(event: &RuntimeEvent, event_type: EventType) -> bool {
    event.kind.event_type() == event_type
}

#[test]
fn a_command_sends_its_events_before_it_completes() {
    let runtime = runtime();
    let map = map(&runtime);
    let order = Arc::new(Mutex::new(Vec::new()));
    let events = Arc::clone(&order);
    wait(|r| {
        runtime.set_event_handler(
            move |batch| {
                events.lock().extend(batch.iter().map(|event| format!("{:?}", event.kind.event_type())));
            },
            r,
        )
    });
    let done = Arc::clone(&order);
    let (tx, rx) = std::sync::mpsc::channel();
    map.set_style_json(
        EMPTY_STYLE,
        Reply::callback(move |result| {
            done.lock().push("completed".to_owned());
            tx.send(result).unwrap();
        }),
    )
    .unwrap();
    rx.recv().unwrap().unwrap();
    let order = order.lock();
    let position = |name: &str| order.iter().position(|entry| entry == name);
    assert!(position("MapLoadingStarted") < position("MapStyleLoaded"), "{order:?}");
    assert!(position("MapStyleLoaded") < position("completed"), "{order:?}");
}

#[test]
fn an_event_comes_after_a_snapshot_that_includes_it() {
    let runtime = runtime();
    let map = map(&runtime);
    let checked = Arc::new(Mutex::new(Vec::new()));
    let (record, inner) = (Arc::clone(&checked), map.clone());
    wait(|r| {
        runtime.set_event_handler(
            move |batch| {
                let snapshot = inner.snapshot().unwrap();
                for event in batch {
                    if let EventSource::Map { generation, .. } = event.source {
                        record.lock().push((generation, snapshot.generation));
                    }
                }
            },
            r,
        )
    });
    let applied = wait(|r| map.set_style_json(EMPTY_STYLE, r));
    wait(|r| {
        map.update_camera(
            mln_engine::camera::CameraUpdate {
                camera: mln_engine::camera::CameraOptions { zoom: Some(2.0), ..Default::default() },
                ..mln_engine::camera::CameraUpdate::default()
            },
            r,
        )
    });
    let checked = checked.lock();
    assert!(!checked.is_empty());
    assert!(checked.iter().all(|(event, snapshot)| event <= snapshot), "{checked:?}");
    assert!(checked.windows(2).all(|pair| pair[0].0 <= pair[1].0), "{checked:?}");
    assert!(checked.iter().any(|(event, _)| *event <= applied.generation));
    drop(checked);
    wait(|r| runtime.clear_event_handler(r));
}

#[test]
fn every_event_names_its_map() {
    let runtime = runtime();
    let log = EventLog::install(&runtime);
    let (first, second) = (map(&runtime), map(&runtime));
    wait(|r| first.set_style_json(EMPTY_STYLE, r));
    wait(|r| second.set_style_json(EMPTY_STYLE, r));
    let loaded: Vec<_> = log
        .events()
        .into_iter()
        .filter(|event| is_map_event(event, EventType::MapStyleLoaded))
        .map(|event| event.source.map_id())
        .collect();
    assert_eq!(vec![Some(first.id()), Some(second.id())], loaded);
}

#[test]
fn the_event_mask_selects_the_events() {
    let runtime = runtime();
    let log = EventLog::install(&runtime);
    let map = map_with(&runtime, MapOptions { event_mask: EventType::MapStyleLoaded.into(), ..map_options() });
    assert_eq!(EventMask::from(EventType::MapStyleLoaded), map.event_mask());
    wait(|r| map.set_style_json(EMPTY_STYLE, r));
    wait(|r| map.set_event_mask(EventMask::ALL.without(EventType::MapStyleLoaded), r));
    assert_eq!(EventMask::ALL.without(EventType::MapStyleLoaded), map.event_mask());
    wait(|r| map.set_style_json(EMPTY_STYLE, r));
    let types: Vec<_> = log.events().iter().map(|event| event.kind.event_type()).collect();
    assert_eq!(1, types.iter().filter(|t| **t == EventType::MapStyleLoaded).count(), "{types:?}");
    assert!(types.contains(&EventType::MapLoadingStarted), "{types:?}");
    assert!(types[0] == EventType::MapStyleLoaded, "{types:?}");
}

/// A report queued before a command goes out under the event mask before
/// the command, though its waker hasn't run yet, as when the renderer's
/// thread is between queueing a frame and waking the runtime.
#[test]
fn a_report_queued_before_a_command_goes_out_before_it() {
    let runtime = runtime();
    let log = EventLog::install(&runtime);
    let map = map_with(&runtime, MapOptions { event_mask: EventMask::ALL, ..map_options() });
    // Without the waker, a report waits in the queue as one whose waker
    // hasn't run.
    let reports = wait(|r| {
        map.with_core(
            |core| {
                core.set_reports_waker(None);
                core.renderer_events()
            },
            r,
        )
    });
    reports.push(RendererEvent::RenderFrameStarted);
    wait(|r| map.set_event_mask(EventMask::ALL.without(EventType::MapRenderFrameStarted), r));
    let types: Vec<_> = log.events().iter().map(|event| event.kind.event_type()).collect();
    assert!(types.contains(&EventType::MapRenderFrameStarted), "{types:?}");
}

#[test]
fn a_cleared_handler_hears_nothing() {
    let runtime = runtime();
    let log = EventLog::install(&runtime);
    wait(|r| runtime.clear_event_handler(r));
    let map = map(&runtime);
    wait(|r| map.set_style_json(EMPTY_STYLE, r));
    assert!(log.events().is_empty());
}

#[test]
fn a_style_that_fails_to_parse_fails_its_load_and_keeps_the_style() {
    let runtime = runtime();
    let log = EventLog::install(&runtime);
    let map = map(&runtime);
    let layer = r#"{"version":8,"sources":{},"layers":[{"id":"bg","type":"background"}]}"#;
    wait(|r| map.set_style_json(layer, r));
    let error = wait_err(|r| map.set_style_json("{", r));
    assert_eq!(ErrorKind::InvalidArgument, error.kind());
    log.wait_for(|event| matches!(event.kind, RuntimeEventKind::Map(MapEvent::LoadingFailed(_))));
    assert!(wait(|r| map.style_layer_json("bg", r)).is_some());
    assert_eq!(layer, wait(|r| map.loaded_style_json(r)));
    assert_eq!(ErrorKind::InvalidArgument, map.set_style_json("", Reply::ignore()).unwrap_err().kind());
}

#[test]
fn a_style_url_loads_and_names_the_style() {
    let server = MockServer::start();
    server.mock(|when, then| {
        when.method("GET").path("/style.json");
        then.status(200).body(EMPTY_STYLE);
    });
    server.mock(|when, then| {
        when.method("GET").path("/broken.json");
        then.status(200).body("{");
    });
    let runtime = runtime();
    let map = map(&runtime);
    let url = server.url("/style.json");
    wait(|r| map.set_style_url(&url, r));
    assert_eq!(Some(url), wait(|r| map.style_url(r)));
    assert_eq!(EMPTY_STYLE, wait(|r| map.loaded_style_json(r)));

    wait(|r| map.set_style_json(EMPTY_STYLE, r));
    assert_eq!(None, wait(|r| map.style_url(r)));
    assert_eq!(ErrorKind::Failed, wait_err(|r| map.set_style_url(server.url("/missing.json"), r)).kind());
    // The URL is the argument, which a document that fails to parse doesn't
    // make invalid.
    assert_eq!(ErrorKind::Failed, wait_err(|r| map.set_style_url(server.url("/broken.json"), r)).kind());
}

#[test]
fn a_new_style_load_cancels_the_one_in_progress() {
    let runtime = runtime();
    // The provider holds every request, so a style from a URL loads until
    // something cancels it.
    let (held, requests) = std::sync::mpsc::channel();
    wait(|r| {
        runtime.set_resource_provider(
            move |request: ResourceRequest| {
                let _ = held.send(request);
            },
            r,
        )
    });
    let map = map(&runtime);
    let slow = start(|r| map.set_style_url("custom://held.json", r));
    let fast = start(|r| map.set_style_json(EMPTY_STYLE, r));
    assert_eq!(ErrorKind::Cancelled, slow.wait().unwrap_err().kind());
    fast.wait().unwrap();

    let pending = start(|r| map.set_style_url("custom://held.json", r));
    wait(|r| map.release(r));
    assert_eq!(ErrorKind::Cancelled, pending.wait().unwrap_err().kind());
    drop(requests);
}

#[test]
fn style_commands_fail_with_the_kind_of_their_error() {
    let runtime = runtime();
    let map = map(&runtime);
    let source = r#"{"type":"geojson","data":{"type":"FeatureCollection","features":[]}}"#;
    assert_eq!(ErrorKind::InvalidState, wait_err(|r| map.add_style_source_json("points", source, r)).kind());
    assert_eq!(ErrorKind::InvalidState, wait_err(|r| map.remove_style_layer("none", r)).kind());

    wait(|r| map.set_style_json(EMPTY_STYLE, r));
    wait(|r| map.add_style_source_json("points", source, r));
    assert_eq!(ErrorKind::AlreadyExists, wait_err(|r| map.add_style_source_json("points", source, r)).kind());
    wait(|r| map.add_style_layer_json(r#"{"id":"dots","type":"circle","source":"points"}"#, None, r));
    wait(|r| map.add_style_layer_json(r#"{"id":"bg","type":"background"}"#, Some("dots".to_owned()), r));
    assert_eq!(ErrorKind::InvalidState, wait_err(|r| map.remove_style_source("points", r)).kind());
    assert_eq!(ErrorKind::NotFound, wait_err(|r| map.remove_style_source("lines", r)).kind());

    wait(|r| map.set_style_layer_property("dots", "circle-radius", "4.5", r));
    assert_eq!(Some("4.5".to_owned()), wait(|r| map.style_layer_property("dots", "circle-radius", r)));

    wait(|r| map.remove_style_layer("dots", r));
    assert_eq!(None, wait(|r| map.style_layer_json("dots", r)));
    assert_eq!(ErrorKind::NotFound, wait_err(|r| map.remove_style_layer("dots", r)).kind());
    wait(|r| map.remove_style_source("points", r));
}
