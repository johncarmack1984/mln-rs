//! The night sky over a globe, with two independently seeded populations.

use mln_engine::camera::{CameraOptions, CameraUpdate, CameraUpdateMode};
use mln_style::geo::LatLng;
use serde_json::json;

use crate::lab::{Control, ControlValue, HostState, LabEffect, Probe, ProbeCx, ProbeMeta, SegmentOption};

const PANORAMA: &str = "milky-way";
const MASK: &str = "milky-way-density";

pub(crate) struct StarfieldProbe {
    gradient: String,
    angle: f64,
    stop: f64,
    photo: f64,
    longitude: f64,
    latitude: f64,
    roll: f64,
    sampled: bool,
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
            gradient: "none".into(),
            angle: 15.0,
            stop: 0.65,
            photo: 0.65,
            longitude: 140.0,
            latitude: -13.0,
            roll: 25.0,
            sampled: true,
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
    fn start_color(&self) -> &'static str {
        match self.gradient.as_str() {
            "linear" => "#1a4a77",
            "radial" => "#16345e",
            _ => self.space_color(),
        }
    }

    fn space_color(&self) -> &'static str {
        match self.backdrop.as_str() {
            "black" => "#000000",
            "clear" => "transparent",
            _ => "#07091e",
        }
    }

    fn center(&self) -> [f64; 2] {
        [self.longitude, self.latitude]
    }

    fn distribution(&self) -> &'static str {
        if self.sampled { "uniform" } else { "band" }
    }

    fn mask(&self) -> &'static str {
        if self.sampled { MASK } else { "" }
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
                    "type": "org.maplibre.mlnrs.plugin.starfield",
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
                    "type": "org.maplibre.mlnrs.plugin.starfield",
                    "paint": {
                        "star-distribution": self.distribution(),
                        "star-density-image": self.mask(),
                        "star-center": self.center(),
                        "star-roll": self.roll,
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
                {
                    "id": "space",
                    "type": "org.maplibre.mlnrs.plugin.backdrop",
                    "paint": {
                        "backdrop-color": self.start_color(),
                        "backdrop-gradient": self.gradient,
                        "backdrop-gradient-color": self.space_color(),
                        "backdrop-gradient-angle": self.angle,
                        "backdrop-gradient-stops": [0, self.stop],
                        "backdrop-image": PANORAMA,
                        "backdrop-image-opacity": self.photo,
                        "backdrop-center": self.center(),
                        "backdrop-roll": self.roll
                    }
                },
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
            description: "Spin the globe under the Milky Way or sample the photo to place stars.",
            needs_tap: false,
            owns_style: true,
        }
    }

    fn controls(&self, _: &HostState) -> Vec<Control> {
        let mut controls = vec![
            Control::stat("credit", "Adapted from ESO/S. Brunier · CC BY 4.0"),
            Control::slider("photo", "Panorama opacity", self.photo, 0.0, 1.0, 0.05, ""),
            Control::segmented(
                "distribution",
                "Milky Way",
                if self.sampled { "sampled" } else { "band" },
                vec![SegmentOption::new("sampled", "From photo"), SegmentOption::new("band", "Band")],
            ),
            Control::slider("band", "Milky Way density", self.band, 0.0, 32000.0, 500.0, ""),
        ];
        if !self.sampled {
            controls.extend([
                Control::slider("width", "Band width", self.width, 1.0, 30.0, 0.5, "°"),
                Control::slider("pole", "Band longitude", self.pole, -180.0, 180.0, 1.0, "°"),
            ]);
        }
        controls.extend([
            Control::slider("longitude", "Sky longitude", self.longitude, -180.0, 180.0, 1.0, "°"),
            Control::slider("latitude", "Sky latitude", self.latitude, -90.0, 90.0, 1.0, "°"),
            Control::slider("roll", "Sky roll", self.roll, -180.0, 180.0, 1.0, "°"),
            Control::segmented(
                "backdrop",
                "Space color",
                &self.backdrop,
                vec![
                    SegmentOption::new("midnight", "Midnight"),
                    SegmentOption::new("black", "Black"),
                    SegmentOption::new("clear", "Clear"),
                ],
            ),
            Control::segmented(
                "gradient",
                "Gradient",
                &self.gradient,
                vec![
                    SegmentOption::new("none", "Off"),
                    SegmentOption::new("linear", "Linear"),
                    SegmentOption::new("radial", "Radial"),
                ],
            ),
        ]);
        if self.gradient == "linear" {
            controls.push(Control::slider("angle", "Gradient angle", self.angle, 0.0, 360.0, 5.0, "°"));
        }
        if self.gradient != "none" {
            controls.push(Control::slider("stop", "End stop", self.stop, 0.1, 1.0, 0.05, ""));
        }
        controls.extend([
            Control::slider("density", "Star density", self.density, 0.0, 10000.0, 100.0, ""),
            Control::slider("size", "Star size", self.size, 0.5, 6.0, 0.1, " px"),
            Control::slider("twinkle", "Twinkle", self.twinkle, 0.0, 1.0, 0.05, ""),
            Control::switch("frozen", "Freeze twinkle", self.frozen),
        ]);
        controls
    }

    #[cfg(target_family = "wasm")]
    fn on_style_loaded(&mut self, cx: &mut ProbeCx<'_>) {
        cx.emit(LabEffect::LoadStyleImage { id: PANORAMA, file: "milky-way.webp" });
        cx.emit(LabEffect::LoadStyleImage { id: MASK, file: "density.png" });
    }

    #[cfg(not(target_family = "wasm"))]
    fn on_style_loaded(&mut self, cx: &mut ProbeCx<'_>) {
        use mln_engine::image::decode_image;
        use mln_style::image::StyleImage;

        for (id, bytes) in [
            (PANORAMA, include_bytes!("../../../assets/starfield/milky-way.webp").as_slice()),
            (MASK, include_bytes!("../../../assets/starfield/density.png").as_slice()),
        ] {
            let image = decode_image(bytes).and_then(|bitmap| {
                StyleImage::new(id.to_owned(), bitmap, 1.0, false, Vec::new(), Vec::new(), None, None, None)
            });
            match image {
                Ok(mut image) => {
                    // Switching back from the band or zero opacity needs the image again.
                    image.keep_unused = true;
                    cx.set_style_image(image);
                }
                Err(err) => crate::lab::log_err(Err(err)),
            }
        }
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
            ("backdrop" | "gradient", ControlValue::String(v)) => {
                if id == "backdrop" {
                    self.backdrop = v;
                } else {
                    self.gradient = v;
                }
                cx.edit_style(|style| {
                    style.set_layer_property_json("space", "backdrop-gradient", &json!(self.gradient).to_string())?;
                    style.set_layer_property_json("space", "backdrop-color", &json!(self.start_color()).to_string())?;
                    style.set_layer_property_json(
                        "space",
                        "backdrop-gradient-color",
                        &json!(self.space_color()).to_string(),
                    )
                });
                return;
            }
            ("angle", ControlValue::Number(v)) => {
                self.angle = v;
                ("space", "backdrop-gradient-angle", json!(v))
            }
            ("stop", ControlValue::Number(v)) => {
                self.stop = v;
                ("space", "backdrop-gradient-stops", json!([0, v]))
            }
            ("photo", ControlValue::Number(v)) => {
                self.photo = v;
                ("space", "backdrop-image-opacity", json!(v))
            }
            ("distribution", ControlValue::String(v)) => {
                self.sampled = v == "sampled";
                cx.edit_style(|style| {
                    style.set_layer_property_json(
                        "milky-way",
                        "star-distribution",
                        &json!(self.distribution()).to_string(),
                    )?;
                    style.set_layer_property_json("milky-way", "star-density-image", &json!(self.mask()).to_string())
                });
                return;
            }
            ("longitude" | "latitude" | "roll", ControlValue::Number(v)) => {
                let (key, value) = match id {
                    "roll" => {
                        self.roll = v;
                        ("roll", json!(v))
                    }
                    "latitude" => {
                        self.latitude = v;
                        ("center", json!(self.center()))
                    }
                    _ => {
                        self.longitude = v;
                        ("center", json!(self.center()))
                    }
                };
                let value = value.to_string();
                cx.edit_style(|style| {
                    style.set_layer_property_json("space", &format!("backdrop-{key}"), &value)?;
                    style.set_layer_property_json("milky-way", &format!("star-{key}"), &value)
                });
                return;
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
        lab.on_style_loaded(&mut map);
        assert!(map.style().image(PANORAMA).is_some());
        assert!(map.style().image(MASK).is_some());
        assert_eq!(
            map.style().layer_property_json("milky-way", "star-density-image").unwrap(),
            Some(json!(MASK).to_string())
        );
        let initial = map.style().layer_property_json("stars", "star-density").unwrap();
        lab.set_control("band", ControlValue::Number(0.0), &mut map);
        lab.set_control("frozen", ControlValue::Bool(true), &mut map);
        lab.set_control("backdrop", ControlValue::String("clear".into()), &mut map);
        lab.set_control("photo", ControlValue::Number(0.0), &mut map);
        lab.set_control("gradient", ControlValue::String("radial".into()), &mut map);
        lab.set_control("longitude", ControlValue::Number(73.0), &mut map);
        lab.set_control("roll", ControlValue::Number(-45.0), &mut map);
        lab.set_control("distribution", ControlValue::String("band".into()), &mut map);
        let read = |id, name| map.style().layer_property_json(id, name).unwrap().unwrap();
        assert_eq!(map.style().layer_property_json("stars", "star-density").unwrap(), initial);
        assert_eq!(read("milky-way", "star-density").parse::<f32>().unwrap(), 0.0);
        assert_eq!(read("stars", "star-time").parse::<f32>().unwrap(), 0.0);
        assert_eq!(serde_json::from_str::<[f64; 2]>(&read("space", "backdrop-center")).unwrap(), [73.0, -13.0]);
        assert_eq!(read("space", "backdrop-center"), read("milky-way", "star-center"));
        assert_eq!(read("space", "backdrop-roll"), read("milky-way", "star-roll"));
        assert_eq!(read("space", "backdrop-image-opacity").parse::<f32>().unwrap(), 0.0);
        assert_eq!(read("space", "backdrop-gradient"), r#""radial""#);
        assert_eq!(read("milky-way", "star-distribution"), r#""band""#);
        assert_eq!(read("milky-way", "star-density-image"), r#""""#);
        assert_eq!(read("space", "backdrop-gradient-color"), r#""rgba(0,0,0,0)""#);
        lab.set_control("gradient", ControlValue::String("none".into()), &mut map);
        assert_eq!(map.style().layer_property_json("space", "backdrop-color").unwrap().unwrap(), r#""rgba(0,0,0,0)""#);
    }
}
