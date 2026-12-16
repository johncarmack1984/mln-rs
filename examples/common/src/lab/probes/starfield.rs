//! The night sky over a globe, with two independently seeded populations.

use mln_engine::camera::{CameraOptions, CameraUpdate, CameraUpdateMode};
use mln_style::geo::LatLng;
use serde_json::json;

use crate::lab::{Control, ControlValue, HostState, LabEffect, Probe, ProbeCx, ProbeMeta, SegmentOption};

pub(crate) struct StarfieldProbe {
    backdrop: String,
    density: f64,
    size: f64,
    twinkle: f64,
    frozen: bool,
    band: f64,
    width: f64,
    pole: f64,
}

impl Default for StarfieldProbe {
    fn default() -> Self {
        Self {
            backdrop: "midnight".into(),
            density: 2600.0,
            size: 3.6,
            twinkle: 0.35,
            frozen: false,
            band: 20000.0,
            width: 4.0,
            pole: 100.0,
        }
    }
}

impl StarfieldProbe {
    fn color(&self) -> &'static str {
        match self.backdrop.as_str() {
            "black" => "#000000",
            "clear" => "transparent",
            _ => "#07091e",
        }
    }

    fn time(&self) -> f64 {
        if self.frozen { 0.0 } else { -1.0 }
    }

    pub(crate) fn build_style_json(&self) -> String {
        json!({
            "version": 8,
            "name": "Night sky",
            "projection": { "type": "globe" },
            "sky": { "atmosphere-blend": 0.85, "sky-color": "#121839", "horizon-color": "#98cafa" },
            "sources": { "earth": { "type": "vector", "url": "https://tiles.openfreemap.org/planet" } },
            "layers": [
                {
                    "id": "stars",
                    "type": "org.maplibre.starfield",
                    "paint": {
                        "star-color": "#fff5e3",
                        "star-density": self.density,
                        "star-seed": 42,
                        "star-size": self.size,
                        "star-size-variation": 0.65,
                        "star-brightness-variation": 0.7,
                        "star-twinkle": self.twinkle,
                        "star-twinkle-speed": 0.65,
                        "star-time": self.time()
                    }
                },
                {
                    "id": "milky-way",
                    "type": "org.maplibre.starfield",
                    "paint": {
                        "star-distribution": "band",
                        "star-band-pole": [self.pole, 52],
                        "star-band-width": self.width,
                        "star-density": self.band,
                        "star-color": "#afcaff",
                        "star-opacity": 0.9,
                        "star-size": 2.45,
                        "star-size-variation": 0.55,
                        "star-brightness-variation": 0.6,
                        "star-seed": 17
                    }
                },
                { "id": "space", "type": "org.maplibre.backdrop", "paint": { "backdrop-color": self.color() } },
                { "id": "land", "type": "background", "paint": { "background-color": "#397b85" } },
                {
                    "id": "water", "type": "fill", "source": "earth", "source-layer": "water",
                    "paint": { "fill-color": "#102f54" }
                },
                {
                    "id": "borders", "type": "line", "source": "earth", "source-layer": "boundary",
                    "filter": ["==", "admin_level", 2],
                    "paint": { "line-color": "#92e1df", "line-opacity": 0.5, "line-width": 0.7 }
                }
            ]
        })
        .to_string()
    }
}

impl Probe for StarfieldProbe {
    fn meta(&self) -> ProbeMeta {
        ProbeMeta {
            id: "starfield",
            title: "Night sky",
            icon: "orbit",
            description: "Spin the globe under twinkling stars and shape the Milky Way.",
            needs_tap: false,
            owns_style: true,
        }
    }

    fn controls(&self, _: &HostState) -> Vec<Control> {
        vec![
            Control::segmented(
                "backdrop",
                "Backdrop",
                &self.backdrop,
                vec![
                    SegmentOption::new("midnight", "Midnight"),
                    SegmentOption::new("black", "Black"),
                    SegmentOption::new("clear", "Clear"),
                ],
            ),
            Control::slider("density", "Star density", self.density, 0.0, 10000.0, 100.0, ""),
            Control::slider("size", "Star size", self.size, 0.5, 6.0, 0.1, " px"),
            Control::slider("twinkle", "Twinkle", self.twinkle, 0.0, 1.0, 0.05, ""),
            Control::switch("frozen", "Freeze twinkle", self.frozen),
            Control::slider("band", "Milky Way density", self.band, 0.0, 32000.0, 500.0, ""),
            Control::slider("width", "Band width", self.width, 1.0, 30.0, 0.5, "°"),
            Control::slider("pole", "Band longitude", self.pole, -180.0, 180.0, 1.0, "°"),
        ]
    }

    fn activate(&mut self, cx: &mut ProbeCx<'_>) {
        let size = cx.map.snapshot().view.extent.size;
        let zoom = (f64::from(size.width.min(size.height).max(1)) / 240.0).log2().max(0.0);
        cx.emit(LabEffect::SetProjection(None));
        cx.emit(LabEffect::LoadStyleJson { json: self.build_style_json(), dark: true });
        cx.camera(CameraUpdate {
            mode: CameraUpdateMode::Jump,
            camera: CameraOptions {
                center: LatLng::new(20.0, -20.0).ok(),
                zoom: Some(zoom),
                pitch: Some(0.0),
                bearing: Some(0.0),
                roll: Some(0.0),
                ..Default::default()
            },
            ..Default::default()
        });
    }

    fn on_control(&mut self, id: &str, value: ControlValue, cx: &mut ProbeCx<'_>) {
        let (layer, property, value) = match (id, value) {
            ("backdrop", ControlValue::String(v)) => {
                self.backdrop = v;
                ("space", "backdrop-color", json!(self.color()))
            }
            ("density", ControlValue::Number(v)) => {
                self.density = v;
                ("stars", "star-density", json!(v))
            }
            ("size", ControlValue::Number(v)) => {
                self.size = v;
                ("stars", "star-size", json!(v))
            }
            ("twinkle", ControlValue::Number(v)) => {
                self.twinkle = v;
                ("stars", "star-twinkle", json!(v))
            }
            ("frozen", ControlValue::Bool(v)) => {
                self.frozen = v;
                ("stars", "star-time", json!(self.time()))
            }
            ("band", ControlValue::Number(v)) => {
                self.band = v;
                ("milky-way", "star-density", json!(v))
            }
            ("width", ControlValue::Number(v)) => {
                self.width = v;
                ("milky-way", "star-band-width", json!(v))
            }
            ("pole", ControlValue::Number(v)) => {
                self.pole = v;
                ("milky-way", "star-band-pole", json!([v, 52]))
            }
            _ => return,
        };
        cx.set_layer_property(layer, property, &value.to_string());
    }
}

#[cfg(test)]
mod tests {
    use mln_engine::{Context, ContextOptions, MapOptions};

    use super::*;
    use crate::lab::Lab;

    #[test]
    fn controls_edit_the_selected_population_and_keep_the_other_stars() {
        let context = Context::with_registry(&ContextOptions::default(), crate::registry()).unwrap();
        let mut map = context.create_map(MapOptions::default()).unwrap();
        let mut lab = Lab::new();
        for effect in lab.select_probe(Some("starfield"), &mut map) {
            if let LabEffect::LoadStyleJson { json, .. } = effect {
                map.set_style_json(&json).unwrap();
            }
        }
        let initial = map.style().layer_property_json("stars", "star-density").unwrap();
        lab.set_control("band", ControlValue::Number(0.0), &mut map);
        lab.set_control("frozen", ControlValue::Bool(true), &mut map);
        lab.set_control("backdrop", ControlValue::String("clear".into()), &mut map);
        let read = |id, name| map.style().layer_property_json(id, name).unwrap().unwrap();
        assert_eq!(map.style().layer_property_json("stars", "star-density").unwrap(), initial);
        assert_eq!(read("milky-way", "star-density").parse::<f32>().unwrap(), 0.0);
        assert_eq!(read("stars", "star-time").parse::<f32>().unwrap(), 0.0);
        assert_eq!(read("space", "backdrop-color"), r#""rgba(0,0,0,0)""#);
    }
}
