//! Showcase: "Global atmosphere" (video sources on a 3D globe).
//!
//! Blends synchronized NASA SVS #3837 GEOS-5 global water-cycle loops (clouds,
//! precipitation, and water vapor) over a dark map on a 3D globe or flat map.
//! The `Clouds + Rain` preset plays two video sources concurrently and scrubs
//! them together.

use std::time::Duration;

use mln_engine::camera::{AnimationOptions, CameraOptions, CameraUpdate, CameraUpdateMode, GesturePhase};
use mln_style::geo::LatLng;
use serde_json::json;

use crate::lab::{Control, ControlValue, HostState, LabEffect, Probe, ProbeCx, ProbeMeta, SegmentOption};

const BASE_STYLE: &str = "dark";

pub(crate) const CLOUDS_SOURCE: &str = "lab-atmosphere-clouds";
pub(crate) const PRECIP_SOURCE: &str = "lab-atmosphere-precip";
pub(crate) const VAPOR_SOURCE: &str = "lab-atmosphere-vapor";

const CLOUDS_LAYER: &str = "lab-atmosphere-clouds-layer";
const PRECIP_LAYER: &str = "lab-atmosphere-precip-layer";
const VAPOR_LAYER: &str = "lab-atmosphere-vapor-layer";

const CLOUDS_URL: &str =
    "https://assets.science.nasa.gov/content/dam/science/cds/svs/a000000/a003800/a003837/cloud_med.mp4";
const PRECIP_URL: &str =
    "https://assets.science.nasa.gov/content/dam/science/cds/svs/a000000/a003800/a003837/precip_med.mp4";
const VAPOR_URL: &str =
    "https://assets.science.nasa.gov/content/dam/science/cds/svs/a000000/a003800/a003837/vapor_med.mp4";

/// All three NASA SVS #3837 loops share the same 19.97 s GEOS-5 run.
const CLIP_DURATION_S: f64 = 19.9;
/// Update the timeline slider readout at 5 Hz while playing.
const UI_STEPS_PER_SECOND: f64 = 5.0;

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

pub(crate) struct GlobalAtmosphereProbe {
    feed: String,
    playing: bool,
    position_s: f64,
    last_frame_generation: u64,
    opacity: f64,
    blend: String,
    under_labels: bool,
    projection: String,
}

impl Default for GlobalAtmosphereProbe {
    fn default() -> Self {
        Self {
            feed: "both".to_owned(),
            playing: true,
            position_s: 0.0,
            last_frame_generation: 0,
            opacity: 0.85,
            blend: "screen".to_owned(),
            under_labels: true,
            projection: "globe".to_owned(),
        }
    }
}

impl GlobalAtmosphereProbe {
    fn active_feeds(&self) -> &'static [FeedSpec] {
        match self.feed.as_str() {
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

    fn clear_all(cx: &mut ProbeCx<'_>) {
        for feed in ALL_FEEDS {
            cx.remove_layer(feed.layer_id);
            cx.remove_source(feed.source_id);
        }
    }

    fn sync_playback(&self, cx: &mut ProbeCx<'_>) {
        let pos = Duration::from_secs_f64(self.position_s);
        for feed in self.active_feeds() {
            if self.playing {
                if self.position_s > 0.0 {
                    cx.video_seek(feed.source_id, pos);
                }
                cx.video_play(feed.source_id);
            } else {
                cx.video_pause(feed.source_id);
                cx.video_seek(feed.source_id, pos);
            }
        }
    }

    fn primary_source_id(&self) -> &'static str {
        self.active_feeds()[0].source_id
    }

    fn sync_time_from_video(&mut self, cx: &ProbeCx<'_>) -> bool {
        let Some((generation, time)) = cx.video_frame_time(self.primary_source_id()) else {
            return false;
        };
        if generation == self.last_frame_generation {
            return false;
        }
        self.last_frame_generation = generation;
        let prev_step = (self.position_s * UI_STEPS_PER_SECOND).floor();
        self.position_s = time.clamp(0.0, CLIP_DURATION_S);
        let next_step = (self.position_s * UI_STEPS_PER_SECOND).floor();
        next_step != prev_step
    }

    fn attach(&mut self, cx: &mut ProbeCx<'_>) {
        Self::clear_all(cx);
        self.last_frame_generation = 0;
        for feed in self.active_feeds() {
            cx.add_source_json(feed.source_id, &Self::source_json(feed.url));
            self.add_feed_layer(*feed, cx);
        }
        self.sync_playback(cx);
    }

    fn add_feed_layer(&self, feed: FeedSpec, cx: &mut ProbeCx<'_>) {
        let json = self.layer_json(feed);
        if self.under_labels {
            cx.add_layer_json_before_labels(&json, LABEL_INSERT_BEFORE);
        } else {
            cx.add_layer_json(&json, None);
        }
    }

    fn reattach_layers_only(&self, cx: &mut ProbeCx<'_>) {
        for feed in ALL_FEEDS {
            cx.remove_layer(feed.layer_id);
        }
        for feed in self.active_feeds() {
            self.add_feed_layer(*feed, cx);
        }
    }

    fn apply_layer_paint(&self, property: &str, value_json: &str, cx: &mut ProbeCx<'_>) {
        for feed in self.active_feeds() {
            cx.set_layer_property(feed.layer_id, property, value_json);
        }
    }

    fn apply_projection(&self, cx: &mut ProbeCx<'_>) {
        let key = if self.projection == "flat" { "mercator" } else { "globe" };
        cx.emit(LabEffect::SetProjection(Some(key.to_owned())));
    }
}

impl Probe for GlobalAtmosphereProbe {
    fn meta(&self) -> ProbeMeta {
        ProbeMeta {
            id: "global-atmosphere",
            title: "Global atmosphere",
            icon: "globe",
            description: "NASA cloud, rain, and vapor videos blended on a 3D globe.",
            needs_tap: false,
            owns_style: false,
        }
    }

    fn controls(&self, _host: &HostState) -> Vec<Control> {
        vec![
            Control::segmented(
                "feed",
                "Feed",
                &self.feed,
                vec![
                    SegmentOption::new("both", "Both"),
                    SegmentOption::new("clouds", "Clouds"),
                    SegmentOption::new("rain", "Rain"),
                    SegmentOption::new("vapor", "Vapor"),
                ],
            ),
            Control::play("playback", "Play", "Pause", self.playing),
            Control::slider_display(
                "timeline",
                "Timeline",
                self.position_s,
                0.0,
                CLIP_DURATION_S,
                0.1,
                format!("{:.1} s", self.position_s),
            ),
            Control::slider_display(
                "opacity",
                "Opacity",
                self.opacity,
                0.1,
                1.0,
                0.05,
                format!("{}%", (self.opacity * 100.0).round() as i32),
            ),
            Control::segmented(
                "blend",
                "Blend",
                &self.blend,
                vec![
                    SegmentOption::new("screen", "Screen"),
                    SegmentOption::new("plus-lighter", "Add"),
                    SegmentOption::new("normal", "Normal"),
                ],
            ),
            Control::switch("under-labels", "Under labels", self.under_labels),
            Control::segmented(
                "projection",
                "View",
                &self.projection,
                vec![SegmentOption::new("globe", "Globe"), SegmentOption::new("flat", "Flat")],
            ),
            Control::stat("credit", "NASA SVS · GEOS-5 global water cycle (public domain)"),
        ]
    }

    fn activate(&mut self, cx: &mut ProbeCx<'_>) {
        cx.emit(LabEffect::LoadCatalogStyle(BASE_STYLE));
        self.apply_projection(cx);
        self.attach(cx);
        if let Ok(center) = LatLng::new(20.0, -35.0) {
            cx.camera(CameraUpdate {
                mode: CameraUpdateMode::Ease,
                camera: CameraOptions {
                    center: Some(center),
                    zoom: Some(1.8),
                    pitch: Some(0.0),
                    bearing: Some(0.0),
                    roll: Some(0.0),
                    ..Default::default()
                },
                animation: AnimationOptions::new(Duration::from_millis(800)),
                phase: GesturePhase::None,
            });
        }
    }

    fn on_style_loaded(&mut self, cx: &mut ProbeCx<'_>) {
        self.apply_projection(cx);
        self.attach(cx);
    }

    fn on_control(&mut self, id: &str, value: ControlValue, cx: &mut ProbeCx<'_>) {
        match (id, value) {
            ("feed", ControlValue::String(feed))
                if matches!(feed.as_str(), "both" | "clouds" | "rain" | "vapor") && self.feed != feed =>
            {
                let _ = self.sync_time_from_video(cx);
                self.feed = feed;
                self.attach(cx);
            }
            ("playback", ControlValue::Bool(playing)) if self.playing != playing => {
                if !playing {
                    let _ = self.sync_time_from_video(cx);
                }
                self.playing = playing;
                for feed in self.active_feeds() {
                    if self.playing {
                        cx.video_play(feed.source_id);
                    } else {
                        cx.video_pause(feed.source_id);
                    }
                }
            }
            ("timeline", ControlValue::Number(pos)) => {
                self.position_s = pos.clamp(0.0, CLIP_DURATION_S);
                self.last_frame_generation = cx.video_frame_generation(self.primary_source_id());
                let target = Duration::from_secs_f64(self.position_s);
                for feed in self.active_feeds() {
                    cx.video_seek(feed.source_id, target);
                }
            }
            ("opacity", ControlValue::Number(opacity)) => {
                self.opacity = opacity.clamp(0.1, 1.0);
                self.apply_layer_paint("raster-opacity", &json!(self.opacity).to_string(), cx);
            }
            ("blend", ControlValue::String(blend))
                if matches!(blend.as_str(), "screen" | "plus-lighter" | "normal") && self.blend != blend =>
            {
                self.blend = blend;
                self.apply_layer_paint("raster-layer-blend", &json!(self.blend).to_string(), cx);
            }
            ("under-labels", ControlValue::Bool(under_labels)) if self.under_labels != under_labels => {
                self.under_labels = under_labels;
                self.reattach_layers_only(cx);
            }
            ("projection", ControlValue::String(proj))
                if matches!(proj.as_str(), "globe" | "flat") && self.projection != proj =>
            {
                self.projection = proj;
                self.apply_projection(cx);
            }
            _ => {}
        }
    }

    fn needs_tick(&self) -> bool {
        self.playing
    }

    fn tick(&mut self, _dt_ms: f64, cx: &mut ProbeCx<'_>) -> bool {
        if !self.playing {
            return false;
        }
        self.sync_time_from_video(cx)
    }

    fn deactivate(&mut self, cx: &mut ProbeCx<'_>) {
        self.last_frame_generation = 0;
        Self::clear_all(cx);
        cx.emit(LabEffect::SetProjection(None));
    }
}
