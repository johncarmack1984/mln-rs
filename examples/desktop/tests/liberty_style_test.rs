// Loads OpenFreeMap Liberty (the app's default style) over HTTPS through
// the path mln-desktop uses: an `mln_engine::Map` on a `Context`, whose
// resource loader goes through the online file source to the platform's HTTP
// transport, and the style's parser. Then the projections the controls offer,
// and the picker's Satellite 3D and Liberty 3D, which add Mapterhorn's terrain
// to VersaTiles' Satellite and to Liberty. Needs network access.

use std::sync::Arc;

use mln_engine::map::MapEvent;
use mln_engine::{Context, ContextOptions, Map, MapOptions};
use mln_example_common::catalog::{ProjectionOverride, StyleSource, style_for};
use mln_example_common::style::{TERRAIN_SOURCE, add_terrain};
use mln_style::size::Size;
use parking_lot::{Condvar, Mutex};

const LIBERTY: &str = "https://tiles.openfreemap.org/styles/liberty";

fn map() -> (Context, Map) {
    let context = Context::with_registry(&ContextOptions::default(), mln_example_common::registry()).unwrap();
    let options = MapOptions { size: Size::new(256, 256), scale_factor: 1.0, ..Default::default() };
    let map = context.create_map(options).unwrap();
    (context, map)
}

fn wait_until<T>(map: &mut Map, mut check: impl FnMut(&mut Map, &[MapEvent]) -> Option<T>) -> T {
    let signal = Arc::new((Mutex::new(false), Condvar::new()));
    let wake = Arc::clone(&signal);
    map.set_waker(Some(Arc::new(move || {
        *wake.0.lock() = true;
        wake.1.notify_one();
    })));
    loop {
        *signal.0.lock() = false;
        let events = map.drain_events();
        if let Some(value) = check(map, &events) {
            map.set_waker(None);
            return value;
        }
        let mut woken = signal.0.lock();
        while !*woken {
            signal.1.wait(&mut woken);
        }
    }
}

fn load_style_url(map: &mut Map, url: &str) {
    map.set_style_url(url);
    wait_until(map, |_, events| {
        for event in events {
            match event {
                MapEvent::StyleLoaded => return Some(()),
                MapEvent::LoadingFailed(error) => panic!("failed to load style {url}: {error}"),
                _ => {}
            }
        }
        None
    });
}

#[test]
#[ignore = "needs network access"]
fn loads_liberty_over_https() {
    let (_context, mut map) = map();

    load_style_url(&mut map, LIBERTY);

    assert_eq!(Some(LIBERTY), map.style_url());
    let json: serde_json::Value = serde_json::from_str(map.style().json()).unwrap();
    assert_eq!(json["sources"]["openmaptiles"]["type"], "vector");
    let layers: Vec<&str> = map.style().layers().map(mln_style::Layer::id).collect();
    assert!(layers.len() > 100, "{} layers", layers.len());
    assert_eq!("background", layers[0]);
    assert!(map.style().sources().iter().any(|source| source.id() == "openmaptiles"));
    assert!(map.snapshot().update_generation > 0);
}

/// Each projection of the controls sets the style's, and `Style` puts back
/// the style's own: none, in Liberty.
#[test]
#[ignore = "needs network access"]
fn projections_override_the_style_and_style_restores_it() {
    let (_context, mut map) = map();
    load_style_url(&mut map, LIBERTY);
    let own = map.style_root_property("projection").unwrap();
    for picked in ProjectionOverride::ALL {
        let Some(kind) = picked.spec_type() else { continue };
        picked.apply(&mut map).unwrap();
        let prop = map.style_root_property("projection").unwrap();
        let set: serde_json::Value = serde_json::from_str(&prop.unwrap()).unwrap();
        assert_eq!(set["type"], kind, "{}", picked.key());
    }
    ProjectionOverride::Style.apply(&mut map).unwrap();
    assert_eq!(own, map.style_root_property("projection").unwrap());
}

/// Satellite 3D: Satellite, then a Mapterhorn DEM and the style's terrain on
/// it, without a hillshade, and Mapterhorn's credit once its TileJSON loads.
#[test]
#[ignore = "needs network access"]
fn satellite_3d_adds_mapterhorn_terrain_to_satellite() {
    let satellite_3d = style_for("satellite-3d");
    let StyleSource::Url(url) = satellite_3d.source else { panic!("Satellite 3D has no URL") };
    // The URL opens the plain style.
    assert_eq!(None, style_for(&url).terrain);
    let terrain = satellite_3d.terrain.unwrap();
    assert_eq!(None, terrain.hillshade);

    let (_context, mut map) = map();
    load_style_url(&mut map, &url);
    let before: Vec<String> = map.style().layers().map(|layer| layer.id().to_owned()).collect();
    for _ in 0..2 {
        // The second time changes nothing.
        add_terrain(&mut map, &terrain).unwrap();
    }

    let json = map.style_root_property("terrain").unwrap().unwrap();
    let set: serde_json::Value = serde_json::from_str(&json).unwrap();
    assert_eq!(set["source"], TERRAIN_SOURCE);
    assert!((1.0..=2.0).contains(&set["exaggeration"].as_f64().unwrap()), "{set}");
    let after: Vec<String> = map.style().layers().map(|layer| layer.id().to_owned()).collect();
    assert_eq!(before, after);

    // The credit comes with the TileJSON, which changes the source.
    let attribution = wait_until(&mut map, |map, _| {
        let source = map.source(TERRAIN_SOURCE)?;
        map.registry().source_attribution(source)
    });
    assert!(attribution.contains("Mapterhorn"), "{attribution}");
}

/// Liberty 3D: Liberty, then a Mapterhorn DEM, the style's terrain on it, a
/// hillshade of it right under Liberty's buildings, and a sky, which Liberty
/// lacks.
#[test]
#[ignore = "needs network access"]
fn liberty_3d_shades_the_ground_under_libertys_buildings() {
    let terrain = style_for("liberty-3d").terrain.unwrap();
    let (_context, mut map) = map();
    load_style_url(&mut map, LIBERTY);
    add_terrain(&mut map, &terrain).unwrap();

    let layers: Vec<String> = map.style().layers().map(|layer| layer.id().to_owned()).collect();
    let building = layers.iter().position(|id| id == "building").expect("Liberty's buildings");
    assert_eq!(layers[building - 1], "terrain-hillshade", "{layers:?}");
    let json = map.style_root_property("terrain").unwrap().unwrap();
    let set: serde_json::Value = serde_json::from_str(&json).unwrap();
    assert_eq!(set["source"], TERRAIN_SOURCE);
    // The catalog's sky: the properties it sets, whose colors the style
    // writes back as `rgba` expressions.
    let json = map.style_root_property("sky").unwrap().expect("Liberty 3D's sky");
    let keys = |json: &str| {
        let sky: serde_json::Map<String, serde_json::Value> = serde_json::from_str(json).unwrap();
        sky.into_iter().map(|(key, _)| key).collect::<std::collections::BTreeSet<_>>()
    };
    assert_eq!(keys(&json), keys(&terrain.sky.unwrap()), "{json}");
}
