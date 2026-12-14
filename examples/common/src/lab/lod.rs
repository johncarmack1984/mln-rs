//! The Level of detail popover's controls: how readily the map loads a tile
//! at another zoom than its own, and the overlays that show the tiles it
//! loads, available whatever showcase is active.

use mln_engine::Map;
use mln_engine::camera::TileOptions;
use mln_engine::tile_store::DEFAULT_ZOOM_TOLERANCE;

use super::schema::{Control, SegmentOption, ToolState};

/// The most zoom tolerance the slider sets, which keeps every tile of the
/// views the demos show at the map's zoom.
const MAX_ZOOM_TOLERANCE: f64 = 8.0;

/// A zoom tolerance by name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Preset {
    /// The tolerance a map starts with.
    Default,
    /// What MapLibre GL JS does for the view: each tile at the zoom its
    /// size on screen calls for over terrain, on the globe, and on a flat
    /// map whose view reaches past 78.5 degrees from straight down or is
    /// pitched past 60; any other view at one zoom.
    GlJs,
    /// Each tile at the zoom its size on screen calls for.
    BySize,
    /// Every tile at the map's zoom.
    OneZoom,
}

impl Preset {
    const ALL: [Preset; 4] = [Preset::Default, Preset::GlJs, Preset::BySize, Preset::OneZoom];

    fn id(self) -> &'static str {
        match self {
            Preset::Default => "default",
            Preset::GlJs => "gl-js",
            Preset::BySize => "by-size",
            Preset::OneZoom => "one-zoom",
        }
    }

    fn label(self) -> &'static str {
        match self {
            Preset::Default => "Default",
            Preset::GlJs => "GL JS",
            Preset::BySize => "By size",
            Preset::OneZoom => "One zoom",
        }
    }

    /// The preset's tolerance, where it is the same for every view.
    fn fixed(self) -> Option<f64> {
        match self {
            Preset::Default => Some(DEFAULT_ZOOM_TOLERANCE),
            Preset::GlJs => None,
            Preset::BySize => Some(0.0),
            Preset::OneZoom => Some(MAX_ZOOM_TOLERANCE),
        }
    }

    /// The preset's tolerance for the view `map` shows.
    fn zoom_tolerance(self, map: &Map) -> f64 {
        self.fixed().unwrap_or_else(|| {
            let camera = map.camera();
            let one_zoom_pitch = (78.5 - camera.fov / 2.0).clamp(0.0, 60.0);
            let by_size =
                map.style().terrain().is_some() || map.snapshot().globe_rendering || camera.pitch > one_zoom_pitch;
            if by_size { 0.0 } else { MAX_ZOOM_TOLERANCE }
        })
    }
}

/// The map's level-of-detail settings, as the popover's controls show them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct LodState {
    zoom_tolerance: f64,
    zoom_shift: f64,
    /// The preset the tolerance is at; `None` once the slider moves it off
    /// every preset's.
    preset: Option<Preset>,
}

impl Default for LodState {
    /// The settings a map starts with.
    fn default() -> Self {
        LodState { zoom_tolerance: DEFAULT_ZOOM_TOLERANCE, zoom_shift: 0.0, preset: Some(Preset::Default) }
    }
}

impl LodState {
    /// The controls: the presets, the sliders at these settings, and the
    /// switches of the tile overlays in `tools`.
    pub(super) fn controls(self, tools: ToolState) -> Vec<Control> {
        let presets = Preset::ALL.map(|preset| SegmentOption::new(preset.id(), preset.label())).to_vec();
        vec![
            Control::segmented_compact("preset", "Preset", self.preset.map_or("", Preset::id), presets),
            Control::slider("zoom-tolerance", "Zoom tolerance", self.zoom_tolerance, 0.0, MAX_ZOOM_TOLERANCE, 0.5, ""),
            Control::slider("zoom-shift", "Zoom shift", self.zoom_shift, -3.0, 3.0, 0.5, ""),
            Control::switch("tile-borders", "Tile borders", tools.tile_borders),
            Control::switch("tile-colors", "Tile colors", tools.tile_colors),
        ]
    }

    /// Sets the slider `id` to `value` on `map`. Returns whether `id` names
    /// one of the sliders and the controls changed.
    pub(super) fn set(&mut self, id: &str, value: f64, map: &mut Map) -> bool {
        match id {
            "zoom-tolerance" => {
                // The preset whose tolerance the slider is at, if any; one
                // that follows the view is only ever picked by name.
                let preset = Preset::ALL.into_iter().find(|preset| preset.fixed() == Some(value));
                let changed = self.preset != preset;
                self.preset = preset;
                self.set_zoom_tolerance(value, map) || changed
            }
            "zoom-shift" if self.zoom_shift != value => {
                self.zoom_shift = value;
                map.set_tile_options(&TileOptions { lod_zoom_shift: Some(value), ..Default::default() });
                true
            }
            _ => false,
        }
    }

    /// Picks the preset `id` on `map`. Returns whether it names a preset
    /// and the controls changed.
    pub(super) fn set_preset(&mut self, id: &str, map: &mut Map) -> bool {
        let Some(preset) = Preset::ALL.into_iter().find(|preset| preset.id() == id) else {
            return false;
        };
        let changed = self.preset != Some(preset);
        self.preset = Some(preset);
        self.set_zoom_tolerance(preset.zoom_tolerance(map), map) || changed
    }

    /// Moves the tolerance to what the preset calls for in the view `map`
    /// shows now, for a preset that follows the view. Returns whether the
    /// controls changed.
    pub(super) fn follow_view(&mut self, map: &mut Map) -> bool {
        match self.preset {
            Some(preset) if preset.fixed().is_none() => self.set_zoom_tolerance(preset.zoom_tolerance(map), map),
            _ => false,
        }
    }

    /// Sets the tolerance on `map`. Returns whether it differs from the one
    /// it had.
    fn set_zoom_tolerance(&mut self, value: f64, map: &mut Map) -> bool {
        if self.zoom_tolerance == value {
            return false;
        }
        self.zoom_tolerance = value;
        map.set_tile_options(&TileOptions { lod_zoom_tolerance: Some(value), ..Default::default() });
        true
    }
}

/// The tool that the switch `id` toggles, if it names one of the switches.
pub(super) fn tool(id: &str) -> Option<&'static str> {
    match id {
        "tile-borders" => Some("tile-borders"),
        "tile-colors" => Some("tile-colors"),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use mln_engine::camera::{CameraOptions, CameraSettingsOptions, PitchLimit};
    use mln_engine::{Context, ContextOptions, MapOptions};
    use mln_style::size::Size;

    use crate::lab::{ControlKind, ControlValue, Lab};

    #[test]
    fn the_controls_set_the_maps_tile_settings_and_the_tile_overlays() {
        let context = Context::with_registry(&ContextOptions::default(), crate::registry()).unwrap();
        let options = MapOptions { size: Size::new(256, 256), scale_factor: 1.0, ..Default::default() };
        let mut map = context.create_map(options).unwrap();
        let mut lab = Lab::new();
        let slider = |lab: &Lab, id: &str| match lab.snapshot().lod.into_iter().find(|control| control.id == id) {
            Some(control) => match control.kind {
                ControlKind::Slider { value, .. } => value,
                kind => panic!("{id} is {kind:?}"),
            },
            None => panic!("no control {id}"),
        };

        // The sliders start at the settings a map starts with.
        let tile = map.snapshot().tile;
        assert_eq!(slider(&lab, "zoom-tolerance"), tile.lod_zoom_tolerance);
        assert_eq!(slider(&lab, "zoom-shift"), tile.lod_zoom_shift);

        let revision = lab.revision();
        lab.set_lod_control("zoom-tolerance", &ControlValue::Number(0.5), &mut map);
        lab.set_lod_control("zoom-shift", &ControlValue::Number(-1.0), &mut map);
        let tile = map.snapshot().tile;
        assert_eq!((tile.lod_zoom_tolerance, tile.lod_zoom_shift), (0.5, -1.0));
        assert_eq!((slider(&lab, "zoom-tolerance"), slider(&lab, "zoom-shift")), (0.5, -1.0));
        assert!(lab.revision() > revision);

        // A preset sets the tolerance, and the slider leaves the preset.
        let preset = |lab: &Lab| match lab.snapshot().lod.into_iter().find(|control| control.id == "preset") {
            Some(control) => match control.kind {
                ControlKind::Segmented { value, .. } => value,
                kind => panic!("the preset is {kind:?}"),
            },
            None => panic!("no preset control"),
        };
        assert_eq!(preset(&lab), "");
        lab.set_lod_control("preset", &ControlValue::String("by-size".to_owned()), &mut map);
        assert_eq!((preset(&lab).as_str(), map.snapshot().tile.lod_zoom_tolerance), ("by-size", 0.0));
        lab.set_lod_control("preset", &ControlValue::String("one-zoom".to_owned()), &mut map);
        assert_eq!((preset(&lab).as_str(), map.snapshot().tile.lod_zoom_tolerance), ("one-zoom", 8.0));
        lab.set_lod_control("zoom-tolerance", &ControlValue::Number(1.0), &mut map);
        assert_eq!(preset(&lab), "");
        lab.set_lod_control("zoom-tolerance", &ControlValue::Number(2.5), &mut map);
        assert_eq!(preset(&lab), "default");

        // GL JS's preset follows the view: one zoom on a flat map up to a
        // pitch of 60 degrees, and each tile by its size past it.
        map.set_camera_settings(&CameraSettingsOptions {
            max_pitch: Some(PitchLimit::Fixed(85.0)),
            ..Default::default()
        })
        .unwrap();
        lab.set_lod_control("preset", &ControlValue::String("gl-js".to_owned()), &mut map);
        assert_eq!((preset(&lab).as_str(), map.snapshot().tile.lod_zoom_tolerance), ("gl-js", 8.0));
        map.jump_to(&CameraOptions { pitch: Some(70.0), ..Default::default() });
        lab.sync_lod(&mut map);
        assert_eq!((preset(&lab).as_str(), slider(&lab, "zoom-tolerance")), ("gl-js", 0.0));
        assert_eq!(map.snapshot().tile.lod_zoom_tolerance, 0.0);
        map.jump_to(&CameraOptions { pitch: Some(30.0), ..Default::default() });
        lab.sync_lod(&mut map);
        assert_eq!(map.snapshot().tile.lod_zoom_tolerance, 8.0);

        // Each overlay has its own switch.
        lab.set_lod_control("tile-borders", &ControlValue::Bool(true), &mut map);
        let tools = lab.snapshot().tools;
        assert!(tools.tile_borders && !tools.tile_colors);
        lab.set_lod_control("tile-colors", &ControlValue::Bool(true), &mut map);
        lab.set_lod_control("tile-borders", &ControlValue::Bool(false), &mut map);
        let tools = lab.snapshot().tools;
        assert!(!tools.tile_borders && tools.tile_colors);
    }
}
