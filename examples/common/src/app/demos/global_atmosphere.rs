//! Showcase: "Global atmosphere" (video sources on a 3D globe).
//!
//! Blends synchronized NASA SVS #3837 GEOS-5 global water-cycle loops (clouds,
//! precipitation, and water vapor) over a dark map on a 3D globe or flat map.
//! The `Clouds + Rain` preset plays two video sources concurrently and scrubs
//! them together.

use mln_wire::json;

use super::playback::Playback;
use crate::app::{Base, Demo, DemoInfo, HostRequest, Scene, Ui};

const BASE_STYLE: &str = "dark";

pub(crate) const CLOUDS_SOURCE: &str = "app-atmosphere-clouds";
pub(crate) const PRECIP_SOURCE: &str = "app-atmosphere-precip";
pub(crate) const VAPOR_SOURCE: &str = "app-atmosphere-vapor";

const CLOUDS_LAYER: &str = "app-atmosphere-clouds-layer";
const PRECIP_LAYER: &str = "app-atmosphere-precip-layer";
const VAPOR_LAYER: &str = "app-atmosphere-vapor-layer";

const CLOUDS_URL: &str =
    "https://assets.science.nasa.gov/content/dam/science/cds/svs/a000000/a003800/a003837/cloud_med.mp4";
const PRECIP_URL: &str =
    "https://assets.science.nasa.gov/content/dam/science/cds/svs/a000000/a003800/a003837/precip_med.mp4";
const VAPOR_URL: &str =
    "https://assets.science.nasa.gov/content/dam/science/cds/svs/a000000/a003800/a003837/vapor_med.mp4";

/// All three NASA SVS #3837 loops share the same 19.97 s GEOS-5 run.
const CLIP_DURATION_S: f64 = 19.9;

/// Full-longitude global quad kept within Web Mercator latitude bounds.
const GLOBAL_COORDS: [[f64; 2]; 4] = [[-180.0, 80.0], [180.0, 80.0], [180.0, -80.0], [-180.0, -80.0]];

/// Boundary and label layer IDs across Dark Matter and other catalog styles.
const LABEL_INSERT_BEFORE: &[&str] = &[
    "boundary_state",
    "boundary_country_z0-4",
    "boundary_3",
    "water_name",
    "place_other",
    "place_city",
    "place_country_major",
];

#[derive(Clone, Copy)]
struct FeedSpec {
    source_id: &'static str,
    layer_id: &'static str,
    url: &'static str,
}

const CLOUDS_FEED: FeedSpec = FeedSpec { source_id: CLOUDS_SOURCE, layer_id: CLOUDS_LAYER, url: CLOUDS_URL };
const PRECIP_FEED: FeedSpec = FeedSpec { source_id: PRECIP_SOURCE, layer_id: PRECIP_LAYER, url: PRECIP_URL };
const VAPOR_FEED: FeedSpec = FeedSpec { source_id: VAPOR_SOURCE, layer_id: VAPOR_LAYER, url: VAPOR_URL };
const ALL_FEEDS: [FeedSpec; 3] = [CLOUDS_FEED, PRECIP_FEED, VAPOR_FEED];

pub(crate) struct GlobalAtmosphere {
    feed: &'static str,
    playback: Playback,
    opacity: f64,
    blend: &'static str,
    under_labels: bool,
    projection: &'static str,
}

impl Default for GlobalAtmosphere {
    fn default() -> Self {
        Self {
            feed: "both",
            playback: Playback::new(CLIP_DURATION_S),
            opacity: 0.85,
            blend: "screen",
            under_labels: true,
            projection: "globe",
        }
    }
}

impl GlobalAtmosphere {
    fn active_feeds(&self) -> &'static [FeedSpec] {
        match self.feed {
            "clouds" => &[CLOUDS_FEED],
            "rain" => &[PRECIP_FEED],
            "vapor" => &[VAPOR_FEED],
            _ => &[CLOUDS_FEED, PRECIP_FEED],
        }
    }

    pub(crate) fn source_json(url: &str) -> String {
        json!({
            "type": "video",
            "urls": [url],
            "coordinates": GLOBAL_COORDS,
        })
        .to_string()
    }

    fn layer_json(&self, feed: FeedSpec) -> String {
        json!({
            "id": feed.layer_id,
            "type": "raster",
            "source": feed.source_id,
            "paint": {
                "raster-opacity": self.opacity,
                "raster-layer-blend": self.blend,
                "raster-fade-duration": 0,
            },
        })
        .to_string()
    }

    #[cfg(test)]
    pub(crate) fn validation_specs(&self) -> Vec<(&'static str, String, String)> {
        ALL_FEEDS.iter().map(|feed| (feed.source_id, Self::source_json(feed.url), self.layer_json(*feed))).collect()
    }

    fn clear_all(cx: &mut Scene<'_>) {
        for feed in ALL_FEEDS {
            cx.remove_layer(feed.layer_id);
            cx.remove_source(feed.source_id);
        }
    }

    fn attach(&mut self, cx: &mut Scene<'_>) {
        Self::clear_all(cx);
        for feed in self.active_feeds() {
            cx.add_source_json(feed.source_id, &Self::source_json(feed.url));
            self.add_feed_layer(*feed, cx);
        }
        self.playback.attach(cx, self.active_feeds().iter().map(|feed| feed.source_id));
    }

    fn add_feed_layer(&self, feed: FeedSpec, cx: &mut Scene<'_>) {
        let json = self.layer_json(feed);
        if self.under_labels {
            cx.add_layer_json_before_labels(&json, LABEL_INSERT_BEFORE);
        } else {
            cx.add_layer_json(&json, None);
        }
    }

    fn reattach_layers_only(&self, cx: &mut Scene<'_>) {
        for feed in ALL_FEEDS {
            cx.remove_layer(feed.layer_id);
        }
        for feed in self.active_feeds() {
            self.add_feed_layer(*feed, cx);
        }
    }

    fn apply_layer_paint(&self, property: &str, value_json: &str, cx: &mut Scene<'_>) {
        for feed in self.active_feeds() {
            cx.set_layer_property(feed.layer_id, property, value_json);
        }
    }

    fn apply_projection(&self, cx: &mut Scene<'_>) {
        let key = if self.projection == "flat" { "mercator" } else { "globe" };
        cx.emit(HostRequest::SetProjection(Some(key.to_owned())));
    }
}

impl Demo for GlobalAtmosphere {
    fn info() -> DemoInfo {
        DemoInfo {
            id: "global-atmosphere",
            title: "Global atmosphere",
            icon: "globe",
            description: "NASA cloud, rain, and vapor videos blended on a 3D globe.",
            base: Base::Catalog(BASE_STYLE),
        }
    }

    fn ui(&mut self, ui: &mut Ui<'_>) {
        let previous_feed = self.active_feeds()[0].source_id;
        if let Some(cx) = ui.choice(
            "feed",
            "Feed",
            &mut self.feed,
            [("both", "Both"), ("clouds", "Clouds"), ("rain", "Rain"), ("vapor", "Vapor")],
        ) {
            let _ = self.playback.advance(cx, previous_feed);
            self.attach(cx);
        }
        self.playback.ui(ui, self.active_feeds().iter().map(|feed| feed.source_id), |_, _| {});
        if let Some((opacity, cx)) = ui.slider_display(
            "opacity",
            "Opacity",
            self.opacity,
            0.1..=1.0,
            0.05,
            format!("{}%", (self.opacity * 100.0).round() as i32),
        ) {
            self.opacity = opacity;
            self.apply_layer_paint("raster-opacity", &json!(self.opacity).to_string(), cx);
        }
        if let Some(cx) = ui.choice(
            "blend",
            "Blend",
            &mut self.blend,
            [("screen", "Screen"), ("plus-lighter", "Add"), ("normal", "Normal")],
        ) {
            self.apply_layer_paint("raster-layer-blend", &json!(self.blend).to_string(), cx);
        }
        if let Some(cx) = ui.switch("under-labels", "Under labels", &mut self.under_labels) {
            self.reattach_layers_only(cx);
        }
        if let Some(cx) = ui.choice("projection", "View", &mut self.projection, [("globe", "Globe"), ("flat", "Flat")])
        {
            self.apply_projection(cx);
        }
        ui.stat("credit", "NASA SVS · GEOS-5 global water cycle (public domain)");
    }

    fn open(&mut self, cx: &mut Scene<'_>) {
        cx.ease_to(20.0, -35.0, 1.8, 0.0, 0.0);
    }

    fn setup(&mut self, cx: &mut Scene<'_>) {
        self.apply_projection(cx);
        self.attach(cx);
    }

    fn needs_tick(&self) -> bool {
        self.playback.playing
    }

    fn tick(&mut self, _dt_ms: f64, cx: &mut Scene<'_>) -> bool {
        self.playback.advance(cx, self.active_feeds()[0].source_id)
    }

    fn close(&mut self, cx: &mut Scene<'_>) {
        Self::clear_all(cx);
        cx.emit(HostRequest::SetProjection(None));
    }
}
