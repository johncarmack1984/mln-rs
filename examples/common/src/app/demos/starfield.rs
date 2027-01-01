//! The night sky over a globe, with two independently seeded populations.

use mln_engine::camera::{CameraOptions, CameraUpdate, CameraUpdateMode};
use mln_style::geo::LatLng;
use mln_wire::json;

use crate::app::{Base, Demo, DemoInfo, HostRequest, Scene, Ui};

const PANORAMA: &str = "milky-way";
const MASK: &str = "milky-way-density";

pub(crate) struct Starfield {
    orbits: bool,
    gradient: &'static str,
    angle: f64,
    stop: f64,
    photo: f64,
    longitude: f64,
    latitude: f64,
    roll: f64,
    sampled: bool,
    backdrop: &'static str,
    density: f64,
    size: f64,
    twinkle: f64,
    frozen: bool,
    band: f64,
    width: f64,
    pole: f64,
}

impl Default for Starfield {
    fn default() -> Self {
        Self {
            orbits: true,
            backdrop: "midnight",
            gradient: "none",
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

/// Sample a circle inclined to the equator, starting at the antimeridian
/// so consecutive points stay in the same copy of the world.
fn orbit(tilt: f64, height: f64, color: &str) -> json::Value {
    let (sin_tilt, cos_tilt) = tilt.to_radians().sin_cos();
    let positions: Vec<_> = (-180..=180)
        .step_by(3)
        .map(|angle| {
            let (sin, cos) = f64::from(angle).to_radians().sin_cos();
            let longitude = (sin * cos_tilt).atan2(cos).to_degrees();
            let latitude = (sin * sin_tilt).asin().to_degrees();
            [longitude, latitude, height]
        })
        .collect();
    json!({
        "type": "Feature", "properties": { "color": color },
        "geometry": { "type": "LineString", "coordinates": positions }
    })
}

impl Starfield {
    fn start_color(&self) -> &'static str {
        match self.gradient {
            "linear" => "#1a4a77",
            _ => self.space_color(),
        }
    }

    fn space_color(&self) -> &'static str {
        match self.backdrop {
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
            "light": { "anchor": "viewport", "position": [1.5, 330, 150] },
            "sky": {
                "atmosphere-blend": 0.25,
                "org.maplibre.mlnrs:atmosphere-rim-blend": 1.0,
                "org.maplibre.mlnrs:atmosphere-halo-color": "rgba(72, 148, 255, 0.55)",
                "org.maplibre.mlnrs:atmosphere-halo-size": 0.12,
                "sky-color": "#121839",
                "horizon-color": "#98cafa"
            },
            "sources": {
                "earth": { "type": "vector", "url": "https://tiles.openfreemap.org/planet" },
                "orbits": {
                    "type": "geojson", "heightMode": "absolute",
                    "data": { "type": "FeatureCollection", "features": [
                        orbit(52.0, 1_200_000.0, "#ffc05b"),
                        orbit(-32.0, 2_400_000.0, "#69f5ea")
                    ] }
                }
            },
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
                },
                {
                    "id": "orbits", "type": "line", "source": "orbits",
                    "layout": {
                        "visibility": if self.orbits { "visible" } else { "none" },
                        "org.maplibre.mlnrs:line-pitch-alignment": "viewport"
                    },
                    "paint": { "line-color": ["get", "color"], "line-width": 2.5 }
                }
            ]
        })
        .to_string()
    }
}

impl Starfield {
    fn sync_backdrop(&self, cx: &mut Scene<'_>) {
        cx.edit_style(|style| {
            style.set_layer_property_json("space", "backdrop-gradient", &json!(self.gradient).to_string())?;
            style.set_layer_property_json("space", "backdrop-color", &json!(self.start_color()).to_string())?;
            style.set_layer_property_json("space", "backdrop-gradient-color", &json!(self.space_color()).to_string())
        });
    }
    fn sync_orientation(&self, cx: &mut Scene<'_>) {
        for (key, value) in [("roll", json!(self.roll)), ("center", json!(self.center()))] {
            let value = value.to_string();
            cx.edit_style(|style| {
                style.set_layer_property_json("space", &format!("backdrop-{key}"), &value)?;
                style.set_layer_property_json("milky-way", &format!("star-{key}"), &value)
            });
        }
    }
}
impl Demo for Starfield {
    fn info() -> DemoInfo {
        DemoInfo {
            id: "starfield",
            title: "Night sky",
            icon: "orbit",
            description: "Spin the globe beneath orbit paths and the Milky Way.",
            base: Base::Standalone,
        }
    }

    fn ui(&mut self, ui: &mut Ui<'_>) {
        if let Some(cx) = ui.switch("orbits", "Orbits at 1,200 and 2,400 km", &mut self.orbits) {
            cx.set_layer_property(
                "orbits",
                "visibility",
                &json!(if self.orbits { "visible" } else { "none" }).to_string(),
            );
        }
        ui.stat("credit", "Adapted from ESO/S. Brunier · CC BY 4.0");
        if let Some(cx) = ui.slider("photo", "Panorama opacity", &mut self.photo, 0.0..=1.0, 0.05, "") {
            cx.set_layer_property("space", "backdrop-image-opacity", &json!(self.photo).to_string());
        }
        if let Some(cx) = ui.select(
            "distribution",
            "Milky Way",
            &mut self.sampled,
            &[(true, "sampled", "From photo"), (false, "band", "Band")],
        ) {
            cx.edit_style(|style| {
                style.set_layer_property_json(
                    "milky-way",
                    "star-distribution",
                    &json!(self.distribution()).to_string(),
                )?;
                style.set_layer_property_json("milky-way", "star-density-image", &json!(self.mask()).to_string())
            });
        }
        if let Some(cx) = ui.slider("band", "Milky Way density", &mut self.band, 0.0..=32000.0, 500.0, "") {
            cx.set_layer_property("milky-way", "star-density", &json!(self.band).to_string());
        }

        if !self.sampled {
            if let Some(cx) = ui.slider("width", "Band width", &mut self.width, 1.0..=30.0, 0.5, "°") {
                cx.set_layer_property("milky-way", "star-band-width", &json!(self.width).to_string());
            }
            if let Some(cx) = ui.slider("pole", "Band longitude", &mut self.pole, -180.0..=180.0, 1.0, "°") {
                cx.set_layer_property("milky-way", "star-band-pole", &json!([self.pole, 52]).to_string());
            }
        }

        if let Some(cx) = ui.slider("longitude", "Sky longitude", &mut self.longitude, -180.0..=180.0, 1.0, "°") {
            self.sync_orientation(cx);
        }
        if let Some(cx) = ui.slider("latitude", "Sky latitude", &mut self.latitude, -90.0..=90.0, 1.0, "°") {
            self.sync_orientation(cx);
        }
        if let Some(cx) = ui.slider("roll", "Sky roll", &mut self.roll, -180.0..=180.0, 1.0, "°") {
            self.sync_orientation(cx);
        }
        if let Some(cx) = ui.choice(
            "backdrop",
            "Space color",
            &mut self.backdrop,
            [("midnight", "Midnight"), ("black", "Black"), ("clear", "Clear")],
        ) {
            self.sync_backdrop(cx);
        }
        if let Some(cx) = ui.choice("gradient", "Gradient", &mut self.gradient, [("none", "Off"), ("linear", "Linear")])
        {
            self.sync_backdrop(cx);
        }

        if self.gradient != "none" {
            if let Some(cx) = ui.slider("angle", "Gradient angle", &mut self.angle, 0.0..=360.0, 5.0, "°") {
                cx.set_layer_property("space", "backdrop-gradient-angle", &json!(self.angle).to_string());
            }
            if let Some(cx) = ui.slider("stop", "End stop", &mut self.stop, 0.1..=1.0, 0.05, "") {
                cx.set_layer_property("space", "backdrop-gradient-stops", &json!([0, self.stop]).to_string());
            }
        }

        if let Some(cx) = ui.slider("density", "Star density", &mut self.density, 0.0..=10000.0, 100.0, "") {
            cx.set_layer_property("stars", "star-density", &json!(self.density).to_string());
        }
        if let Some(cx) = ui.slider("size", "Star size", &mut self.size, 0.5..=6.0, 0.1, " px") {
            cx.set_layer_property("stars", "star-size", &json!(self.size).to_string());
        }
        if let Some(cx) = ui.slider("twinkle", "Twinkle", &mut self.twinkle, 0.0..=1.0, 0.05, "") {
            cx.set_layer_property("stars", "star-twinkle", &json!(self.twinkle).to_string());
        }
        if let Some(cx) = ui.switch("frozen", "Freeze twinkle", &mut self.frozen) {
            cx.set_layer_property("stars", "star-time", &json!(self.time()).to_string());
        }
    }

    #[cfg(target_family = "wasm")]
    fn setup(&mut self, cx: &mut Scene<'_>) {
        cx.emit(HostRequest::LoadStyleImage { id: PANORAMA, file: "milky-way.webp" });
        cx.emit(HostRequest::LoadStyleImage { id: MASK, file: "density.png" });
    }

    #[cfg(not(target_family = "wasm"))]
    fn setup(&mut self, cx: &mut Scene<'_>) {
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
                Err(err) => crate::app::log_err(Err(err)),
            }
        }
    }

    fn open(&mut self, cx: &mut Scene<'_>) {
        let size = cx.map.snapshot().view.extent.size;
        let zoom = (f64::from(size.width.min(size.height).max(1)) / 240.0).log2().max(0.0);
        cx.emit(HostRequest::SetProjection(None));
        cx.load_json(self.build_style_json(), true);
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
}

#[cfg(test)]
mod tests {
    use mln_engine::{Context, ContextOptions, MapOptions};

    use super::*;
    use crate::app::{App, ControlValue, StyleLoad};

    #[test]
    fn controls_edit_the_selected_population_and_keep_the_other_stars() {
        let context = Context::with_registry(&ContextOptions::default(), crate::registry()).unwrap();
        let mut map = context.create_map(MapOptions::default()).unwrap();
        let mut app = App::new();
        for effect in app.select_demo(Some("starfield"), &mut map) {
            if let HostRequest::LoadStyle(StyleLoad::Demo { json, .. }) = effect {
                map.set_style_json(&json).unwrap();
            }
        }
        app.on_style_loaded(&mut map);
        assert!(map.style().image(PANORAMA).is_some());
        assert!(map.style().image(MASK).is_some());
        assert_eq!(
            map.style().layer_property_json("milky-way", "star-density-image").unwrap(),
            Some(json!(MASK).to_string())
        );
        let initial = map.style().layer_property_json("stars", "star-density").unwrap();
        app.set_control("orbits", ControlValue::Bool(false), &mut map);
        app.set_control("band", ControlValue::Number(0.0), &mut map);
        app.set_control("frozen", ControlValue::Bool(true), &mut map);
        app.set_control("backdrop", ControlValue::String("clear".into()), &mut map);
        app.set_control("photo", ControlValue::Number(0.0), &mut map);
        app.set_control("gradient", ControlValue::String("linear".into()), &mut map);
        app.set_control("longitude", ControlValue::Number(73.0), &mut map);
        app.set_control("roll", ControlValue::Number(-45.0), &mut map);
        app.set_control("distribution", ControlValue::String("band".into()), &mut map);
        let read = |id, name| map.style().layer_property_json(id, name).unwrap().unwrap();
        assert_eq!(map.style().layer_property_json("stars", "star-density").unwrap(), initial);
        assert_eq!(read("orbits", "visibility"), r#""none""#);
        assert_eq!(read("milky-way", "star-density").parse::<f32>().unwrap(), 0.0);
        assert_eq!(read("stars", "star-time").parse::<f32>().unwrap(), 0.0);
        assert_eq!(serde_json::from_str::<[f64; 2]>(&read("space", "backdrop-center")).unwrap(), [73.0, -13.0]);
        assert_eq!(read("space", "backdrop-center"), read("milky-way", "star-center"));
        assert_eq!(read("space", "backdrop-roll"), read("milky-way", "star-roll"));
        assert_eq!(read("space", "backdrop-image-opacity").parse::<f32>().unwrap(), 0.0);
        assert_eq!(read("space", "backdrop-gradient"), r#""linear""#);
        assert_eq!(read("milky-way", "star-distribution"), r#""band""#);
        assert_eq!(read("milky-way", "star-density-image"), r#""""#);
        assert_eq!(read("space", "backdrop-gradient-color"), r#""rgba(0,0,0,0)""#);
        app.set_control("gradient", ControlValue::String("none".into()), &mut map);
        assert_eq!(map.style().layer_property_json("space", "backdrop-color").unwrap().unwrap(), r#""rgba(0,0,0,0)""#);
    }
}
