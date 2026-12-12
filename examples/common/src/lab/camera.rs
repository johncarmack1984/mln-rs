//! The Camera popover's controls, organized into four compact tabs (`Pose`,
//! `Limits`, `Elastic`, and `Detents`) mirroring `CameraOptions`,
//! `CameraLimits`, per-axis `CameraElasticity`, and per-axis gesture `Detent`.

use std::time::Duration;

use mln_engine::Map;
use mln_engine::camera::{
    AnimationOptions, AxisElasticity, BearingLimit, BoundOptions, CameraElasticity, CameraOptions, CameraUpdate,
    CameraUpdateMode, GesturePhase, GlobePanMode, PitchLimit,
};
use mln_engine::gestures::Detent;
use mln_engine::map::CameraBounds;
use mln_style::expression::CubicBezierInterpolator;

use super::LabEffect;
use super::schema::{
    BearingLimitPreset, CameraField, Control, ControlValue, HostState, PitchLimitPreset, SegmentOption,
};

/// Active tab of the Camera popover.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum CameraTab {
    #[default]
    Pose,
    Limits,
    Elastic,
    Detents,
}

impl CameraTab {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Pose => "pose",
            Self::Limits => "limits",
            Self::Elastic => "elastic",
            Self::Detents => "detents",
        }
    }

    fn parse(value: &str) -> Option<Self> {
        match value {
            "pose" => Some(Self::Pose),
            "limits" => Some(Self::Limits),
            "elastic" => Some(Self::Elastic),
            "detents" => Some(Self::Detents),
            _ => None,
        }
    }
}

/// Selected axis in the `Detents` tab.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum DetentAxis {
    #[default]
    Bearing,
    Zoom,
    Pitch,
}

impl DetentAxis {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Bearing => "bearing",
            Self::Zoom => "zoom",
            Self::Pitch => "pitch",
        }
    }

    fn parse(value: &str) -> Option<Self> {
        match value {
            "bearing" => Some(Self::Bearing),
            "zoom" => Some(Self::Zoom),
            "pitch" => Some(Self::Pitch),
            _ => None,
        }
    }

    const fn index(self) -> usize {
        match self {
            Self::Zoom => 0,
            Self::Bearing => 1,
            Self::Pitch => 2,
        }
    }

    const fn spacing_range(self) -> (f64, f64, f64, &'static str) {
        match self {
            Self::Bearing => (15.0, 360.0, 15.0, "°"),
            Self::Zoom => (0.25, 4.0, 0.25, ""),
            Self::Pitch => (15.0, 90.0, 15.0, "°"),
        }
    }

    const fn width_range(self) -> (f64, f64, f64, &'static str) {
        match self {
            Self::Bearing => (1.0, 45.0, 1.0, "°"),
            Self::Zoom => (0.05, 0.50, 0.05, ""),
            Self::Pitch => (1.0, 30.0, 1.0, "°"),
        }
    }
}

/// Selected axis in the `Elastic` tab.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum ElasticAxis {
    #[default]
    Pan,
    Zoom,
    Pitch,
    Bearing,
}

impl ElasticAxis {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Pan => "pan",
            Self::Zoom => "zoom",
            Self::Pitch => "pitch",
            Self::Bearing => "bearing",
        }
    }

    fn parse(value: &str) -> Option<Self> {
        match value {
            "pan" => Some(Self::Pan),
            "zoom" => Some(Self::Zoom),
            "pitch" => Some(Self::Pitch),
            "bearing" => Some(Self::Bearing),
            _ => None,
        }
    }

    const fn overscroll_range(self) -> (f64, f64, f64, &'static str) {
        match self {
            Self::Pan => (10.0, 300.0, 10.0, " px"),
            Self::Zoom => (0.05, 2.0, 0.05, ""),
            Self::Pitch => (1.0, 25.0, 1.0, "°"),
            Self::Bearing => (1.0, 45.0, 1.0, "°"),
        }
    }

    const fn default_axis(self) -> AxisElasticity {
        match self {
            Self::Pan => AxisElasticity::DEFAULT_PAN,
            Self::Zoom => AxisElasticity::DEFAULT_ZOOM,
            Self::Pitch => AxisElasticity::DEFAULT_PITCH,
            Self::Bearing => AxisElasticity::DEFAULT_BEARING,
        }
    }
}

/// Camera popover state mirrored from the host map's `CameraBounds`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct CameraPanelState {
    tab: CameraTab,
    elastic_axis: ElasticAxis,
    detent_axis: DetentAxis,
    min_zoom: f64,
    max_zoom: f64,
    pitch_preset: PitchLimitPreset,
    pitch_low_zoom: f64,
    pitch_high_zoom: f64,
    pitch_low: f64,
    pitch_high: f64,
    bearing_preset: BearingLimitPreset,
    bearing_min_zoom: f64,
    bearing_locked: f64,
    globe_trackball: bool,
    elasticity: CameraElasticity,
    /// Remembers each axis's last enabled elasticity parameters so toggling an
    /// axis off and back on restores the user's tuned spring settings.
    remembered_elasticity: CameraElasticity,
    /// Active gesture detents indexed by `[zoom, bearing, pitch]`.
    detents: [Option<Detent>; 3],
    /// Remembers each axis's last enabled detent parameters across toggles.
    remembered_detents: [Detent; 3],
}

impl Default for CameraPanelState {
    fn default() -> Self {
        Self {
            tab: CameraTab::Pose,
            elastic_axis: ElasticAxis::Pan,
            detent_axis: DetentAxis::Bearing,
            min_zoom: 0.0,
            max_zoom: 22.0,
            pitch_preset: PitchLimitPreset::Dynamic,
            pitch_low_zoom: 3.0,
            pitch_high_zoom: 16.0,
            pitch_low: 0.0,
            pitch_high: 85.0,
            bearing_preset: BearingLimitPreset::Auto,
            bearing_min_zoom: BearingLimit::DEFAULT_LOCKED_BELOW_ZOOM,
            bearing_locked: 0.0,
            globe_trackball: false,
            elasticity: CameraElasticity::DEFAULT,
            remembered_elasticity: CameraElasticity::DEFAULT,
            detents: [None, Some(Detent::BEARING), None],
            remembered_detents: [Detent::ZOOM, Detent::BEARING, Detent::PITCH],
        }
    }
}

impl CameraPanelState {
    /// Synchronizes panel state from the map's live [`CameraBounds`]. Returns
    /// whether any displayed state changed.
    pub(super) fn sync_bounds(&mut self, bounds: &CameraBounds) -> bool {
        let before = *self;
        self.min_zoom = bounds.min_zoom.clamp(0.0, 22.0);
        self.max_zoom = bounds.max_zoom.clamp(self.min_zoom, 22.0);
        match bounds.max_pitch {
            PitchLimit::Curve { low_zoom, high_zoom, low_pitch, high_pitch, .. } => {
                self.pitch_preset = PitchLimitPreset::Dynamic;
                self.pitch_low_zoom = low_zoom.clamp(0.0, 21.5);
                self.pitch_high_zoom = high_zoom.clamp(self.pitch_low_zoom + 0.5, 22.0);
                self.pitch_low = low_pitch.clamp(0.0, 85.0);
                self.pitch_high = high_pitch.clamp(self.pitch_low, 85.0);
            }
            PitchLimit::Fixed(pitch) if pitch <= 1e-6 => {
                self.pitch_preset = PitchLimitPreset::Flat;
            }
            PitchLimit::Fixed(pitch) => {
                self.pitch_preset = PitchLimitPreset::Fixed;
                self.pitch_high = pitch.clamp(0.0, 85.0);
            }
        }
        match bounds.bearing {
            BearingLimit::LockedBelow { min_zoom, bearing } => {
                self.bearing_preset = BearingLimitPreset::Auto;
                self.bearing_min_zoom = min_zoom.clamp(0.0, 16.0);
                self.bearing_locked = bearing;
            }
            BearingLimit::Free => {
                self.bearing_preset = BearingLimitPreset::Free;
            }
            BearingLimit::Locked { bearing } => {
                self.bearing_preset = BearingLimitPreset::Locked;
                self.bearing_locked = bearing;
            }
        }
        self.globe_trackball = bounds.globe_pan_mode == GlobePanMode::Trackball;
        self.elasticity = bounds.elasticity;
        if bounds.elasticity.pan.is_enabled() {
            self.remembered_elasticity.pan = bounds.elasticity.pan;
        }
        if bounds.elasticity.zoom.is_enabled() {
            self.remembered_elasticity.zoom = bounds.elasticity.zoom;
        }
        if bounds.elasticity.pitch.is_enabled() {
            self.remembered_elasticity.pitch = bounds.elasticity.pitch;
        }
        if bounds.elasticity.bearing.is_enabled() {
            self.remembered_elasticity.bearing = bounds.elasticity.bearing;
        }
        *self != before
    }

    /// The controls for the active tab, with live camera sliders following
    /// `host.camera`.
    pub(super) fn controls(&self, host: &HostState) -> Vec<Control> {
        let mut out = vec![Control::segmented_compact(
            "camera-tab",
            "",
            self.tab.as_str(),
            vec![
                SegmentOption::new("pose", "Pose"),
                SegmentOption::new("limits", "Limits"),
                SegmentOption::new("elastic", "Elastic"),
                SegmentOption::new("detents", "Detents"),
            ],
        )];
        match self.tab {
            CameraTab::Pose => {
                let cam = host.camera;
                out.extend([
                    Control::slider("pitch", "Tilt", cam.pitch, 0.0, 85.0, 1.0, "°").with_live(CameraField::Pitch),
                    Control::slider("bearing", "Bearing", cam.bearing, -180.0, 180.0, 1.0, "°")
                        .with_live(CameraField::Bearing),
                    Control::slider("roll", "Roll", cam.roll, -45.0, 45.0, 1.0, "°").with_live(CameraField::Roll),
                    Control::slider("fov", "Field of view", cam.fov, 20.0, 70.0, 1.0, "°").with_live(CameraField::Fov),
                    Control::segmented_compact(
                        "globe-pan",
                        "Globe pan",
                        if self.globe_trackball { "trackball" } else { "turntable" },
                        vec![
                            SegmentOption::new("turntable", "Turntable"),
                            SegmentOption::new("trackball", "Trackball"),
                        ],
                    ),
                ]);
            }
            CameraTab::Limits => {
                out.extend([
                    Control::slider("min-zoom", "Min zoom", self.min_zoom, 0.0, 22.0, 0.5, ""),
                    Control::slider("max-zoom", "Max zoom", self.max_zoom, 0.0, 22.0, 0.5, ""),
                    Control::segmented_compact(
                        "pitch-limit",
                        "Pitch limit",
                        self.pitch_preset.as_str(),
                        vec![
                            SegmentOption::new("dynamic", "Dynamic"),
                            SegmentOption::new("fixed", "Fixed"),
                            SegmentOption::new("flat", "Flat"),
                        ],
                    ),
                ]);
                match self.pitch_preset {
                    PitchLimitPreset::Dynamic => {
                        out.extend([
                            Control::slider("pitch-high", "Max pitch", self.pitch_high, 0.0, 85.0, 1.0, "°"),
                            Control::slider("pitch-low-zoom", "Ramp start", self.pitch_low_zoom, 0.0, 20.0, 0.5, ""),
                            Control::slider("pitch-high-zoom", "Ramp end", self.pitch_high_zoom, 0.5, 22.0, 0.5, ""),
                        ]);
                    }
                    PitchLimitPreset::Fixed => {
                        out.push(Control::slider("pitch-high", "Max pitch", self.pitch_high, 0.0, 85.0, 1.0, "°"));
                    }
                    PitchLimitPreset::Flat => {}
                }
                out.push(Control::segmented_compact(
                    "bearing-limit",
                    "Bearing limit",
                    self.bearing_preset.as_str(),
                    vec![
                        SegmentOption::new("auto", "Auto"),
                        SegmentOption::new("free", "Free"),
                        SegmentOption::new("locked", "North"),
                    ],
                ));
                if self.bearing_preset == BearingLimitPreset::Auto {
                    out.push(Control::slider(
                        "bearing-min-zoom",
                        "Lock below zoom",
                        self.bearing_min_zoom,
                        0.0,
                        16.0,
                        0.5,
                        "",
                    ));
                }
            }
            CameraTab::Elastic => {
                let axis = self.selected_elastic_axis();
                let enabled = axis.is_enabled();
                out.push(Control::segmented_compact(
                    "elastic-axis",
                    "Axis",
                    self.elastic_axis.as_str(),
                    vec![
                        SegmentOption::new("pan", "Pan"),
                        SegmentOption::new("zoom", "Zoom"),
                        SegmentOption::new("pitch", "Pitch"),
                        SegmentOption::new("bearing", "Bearing"),
                    ],
                ));
                out.push(Control::switch("elastic-enabled", "Enabled", enabled));
                if enabled {
                    let (min_o, max_o, step_o, unit_o) = self.elastic_axis.overscroll_range();
                    out.extend([
                        Control::slider(
                            "elastic-overscroll",
                            "Overscroll",
                            axis.max_overscroll,
                            min_o,
                            max_o,
                            step_o,
                            unit_o,
                        ),
                        Control::slider("elastic-resistance", "Resistance", axis.resistance, 0.10, 1.00, 0.05, ""),
                        Control::slider(
                            "elastic-response",
                            "Response",
                            axis.response.as_secs_f64() * 1000.0,
                            100.0,
                            800.0,
                            20.0,
                            " ms",
                        ),
                        Control::slider("elastic-damping", "Damping", axis.damping_ratio, 0.20, 1.50, 0.05, ""),
                    ]);
                }
            }
            CameraTab::Detents => {
                let idx = self.detent_axis.index();
                let current = self.detents[idx];
                out.push(Control::segmented_compact(
                    "detent-axis",
                    "Axis",
                    self.detent_axis.as_str(),
                    vec![
                        SegmentOption::new("bearing", "Bearing"),
                        SegmentOption::new("zoom", "Zoom"),
                        SegmentOption::new("pitch", "Pitch"),
                    ],
                ));
                out.push(Control::switch("detent-enabled", "Enabled", current.is_some()));
                if let Some(detent) = current {
                    let (min_s, max_s, step_s, unit_s) = self.detent_axis.spacing_range();
                    let (min_w, max_w, step_w, unit_w) = self.detent_axis.width_range();
                    let spacing_slider = if self.detent_axis == DetentAxis::Zoom {
                        Control::slider_display(
                            "detent-spacing",
                            "Spacing",
                            detent.spacing,
                            min_s,
                            max_s,
                            step_s,
                            format!("{:.2}", detent.spacing),
                        )
                    } else {
                        Control::slider("detent-spacing", "Spacing", detent.spacing, min_s, max_s, step_s, unit_s)
                    };
                    out.extend([
                        spacing_slider,
                        Control::slider("detent-width", "Width", detent.width, min_w, max_w, step_w, unit_w),
                        Control::slider("detent-strength", "Strength", detent.strength, 0.05, 1.00, 0.05, ""),
                    ]);
                }
            }
        }
        out
    }

    /// Applies one Camera popover control change directly to `map`, returning
    /// `(state_changed, effects)`.
    pub(super) fn on_control(&mut self, id: &str, value: ControlValue, map: &mut Map) -> (bool, Vec<LabEffect>) {
        match (id, value) {
            ("camera-tab", ControlValue::String(tab)) => {
                let Some(next) = CameraTab::parse(&tab) else {
                    return (false, Vec::new());
                };
                let changed = self.tab != next;
                self.tab = next;
                (changed, Vec::new())
            }
            ("elastic-axis", ControlValue::String(axis)) => {
                let Some(next) = ElasticAxis::parse(&axis) else {
                    return (false, Vec::new());
                };
                let changed = self.elastic_axis != next;
                self.elastic_axis = next;
                (changed, Vec::new())
            }
            ("detent-axis", ControlValue::String(axis)) => {
                let Some(next) = DetentAxis::parse(&axis) else {
                    return (false, Vec::new());
                };
                let changed = self.detent_axis != next;
                self.detent_axis = next;
                (changed, Vec::new())
            }
            // Pose sliders emit a jump effect so host follow/camera pipelines stay unified.
            ("pitch", ControlValue::Number(v)) => {
                (false, vec![jump_effect(CameraOptions { pitch: Some(v), ..Default::default() })])
            }
            ("bearing", ControlValue::Number(v)) => {
                (false, vec![jump_effect(CameraOptions { bearing: Some(v), ..Default::default() })])
            }
            ("roll", ControlValue::Number(v)) => {
                (false, vec![jump_effect(CameraOptions { roll: Some(v), ..Default::default() })])
            }
            ("fov", ControlValue::Number(v)) => {
                (false, vec![jump_effect(CameraOptions { fov: Some(v), ..Default::default() })])
            }
            ("globe-pan", ControlValue::String(mode)) => {
                let trackball = match mode.as_str() {
                    "turntable" => false,
                    "trackball" => true,
                    _ => return (false, Vec::new()),
                };
                self.globe_trackball = trackball;
                let mut bounds = BoundOptions {
                    globe_pan_mode: Some(if trackball { GlobePanMode::Trackball } else { GlobePanMode::Turntable }),
                    ..Default::default()
                };
                if trackball {
                    self.bearing_preset = BearingLimitPreset::Free;
                    bounds.bearing = Some(BearingLimit::Free);
                }
                let _ = map.set_bounds(&bounds);
                self.sync_bounds(&map.snapshot().bounds);
                (true, vec![LabEffect::SetGlobeTrackball(trackball)])
            }
            // Limits controls
            ("min-zoom", ControlValue::Number(v)) => {
                let min_z = v.clamp(0.0, 22.0);
                let max_z = self.max_zoom.max(min_z);
                self.min_zoom = min_z;
                self.max_zoom = max_z;
                let _ = map.set_bounds(&BoundOptions {
                    min_zoom: Some(min_z),
                    max_zoom: Some(max_z),
                    ..Default::default()
                });
                self.sync_bounds(&map.snapshot().bounds);
                (true, Vec::new())
            }
            ("max-zoom", ControlValue::Number(v)) => {
                let max_z = v.clamp(0.0, 22.0);
                let min_z = self.min_zoom.min(max_z);
                self.min_zoom = min_z;
                self.max_zoom = max_z;
                let _ = map.set_bounds(&BoundOptions {
                    min_zoom: Some(min_z),
                    max_zoom: Some(max_z),
                    ..Default::default()
                });
                self.sync_bounds(&map.snapshot().bounds);
                (true, Vec::new())
            }
            ("pitch-limit", ControlValue::String(preset)) => {
                let Some(preset) = PitchLimitPreset::parse(&preset) else {
                    return (false, Vec::new());
                };
                self.pitch_preset = preset;
                self.apply_pitch_limit(map, true);
                (true, Vec::new())
            }
            ("pitch-high", ControlValue::Number(v)) => {
                self.pitch_high = v.clamp(0.0, 85.0);
                self.pitch_low = self.pitch_low.min(self.pitch_high);
                self.apply_pitch_limit(map, false);
                (true, Vec::new())
            }
            ("pitch-low-zoom", ControlValue::Number(v)) => {
                self.pitch_low_zoom = v.clamp(0.0, 21.5);
                if self.pitch_high_zoom <= self.pitch_low_zoom {
                    self.pitch_high_zoom = (self.pitch_low_zoom + 0.5).min(22.0);
                }
                self.apply_pitch_limit(map, false);
                (true, Vec::new())
            }
            ("pitch-high-zoom", ControlValue::Number(v)) => {
                self.pitch_high_zoom = v.clamp(0.5, 22.0);
                if self.pitch_low_zoom >= self.pitch_high_zoom {
                    self.pitch_low_zoom = (self.pitch_high_zoom - 0.5).max(0.0);
                }
                self.apply_pitch_limit(map, false);
                (true, Vec::new())
            }
            ("bearing-limit", ControlValue::String(preset)) => {
                let Some(preset) = BearingLimitPreset::parse(&preset) else {
                    return (false, Vec::new());
                };
                self.bearing_preset = preset;
                self.apply_bearing_limit(map, true);
                (true, Vec::new())
            }
            ("bearing-min-zoom", ControlValue::Number(v)) => {
                self.bearing_min_zoom = v.clamp(0.0, 16.0);
                self.apply_bearing_limit(map, false);
                (true, Vec::new())
            }
            // Per-axis elasticity controls
            ("elastic-enabled", ControlValue::Bool(on)) => {
                let restored = self.remembered_axis();
                let next = if on {
                    if restored.is_enabled() { restored } else { self.elastic_axis.default_axis() }
                } else {
                    AxisElasticity::NONE
                };
                self.set_selected_elastic_axis(next);
                self.apply_elasticity(map);
                (true, Vec::new())
            }
            ("elastic-overscroll", ControlValue::Number(v)) => {
                let (min_o, max_o, _, _) = self.elastic_axis.overscroll_range();
                let mut axis = self.selected_elastic_axis();
                axis.max_overscroll = v.clamp(min_o, max_o);
                self.set_selected_elastic_axis(axis);
                self.apply_elasticity(map);
                (true, Vec::new())
            }
            ("elastic-resistance", ControlValue::Number(v)) => {
                let mut axis = self.selected_elastic_axis();
                axis.resistance = v.clamp(0.10, 1.0);
                self.set_selected_elastic_axis(axis);
                self.apply_elasticity(map);
                (true, Vec::new())
            }
            ("elastic-response", ControlValue::Number(ms)) => {
                let mut axis = self.selected_elastic_axis();
                axis.response = Duration::from_millis(ms.clamp(100.0, 800.0).round() as u64);
                self.set_selected_elastic_axis(axis);
                self.apply_elasticity(map);
                (true, Vec::new())
            }
            ("elastic-damping", ControlValue::Number(v)) => {
                let mut axis = self.selected_elastic_axis();
                axis.damping_ratio = v.clamp(0.20, 1.50);
                self.set_selected_elastic_axis(axis);
                self.apply_elasticity(map);
                (true, Vec::new())
            }
            // Per-axis gesture detent controls
            ("detent-enabled", ControlValue::Bool(on)) => {
                let idx = self.detent_axis.index();
                self.detents[idx] = on.then_some(self.remembered_detents[idx]);
                (true, vec![self.detents_effect()])
            }
            ("detent-spacing", ControlValue::Number(v)) => {
                let idx = self.detent_axis.index();
                let (min_s, max_s, _, _) = self.detent_axis.spacing_range();
                let mut detent = self.detents[idx].unwrap_or(self.remembered_detents[idx]);
                detent.spacing = v.clamp(min_s, max_s);
                self.detents[idx] = Some(detent);
                self.remembered_detents[idx] = detent;
                (true, vec![self.detents_effect()])
            }
            ("detent-width", ControlValue::Number(v)) => {
                let idx = self.detent_axis.index();
                let (min_w, max_w, _, _) = self.detent_axis.width_range();
                let mut detent = self.detents[idx].unwrap_or(self.remembered_detents[idx]);
                detent.width = v.clamp(min_w, max_w);
                self.detents[idx] = Some(detent);
                self.remembered_detents[idx] = detent;
                (true, vec![self.detents_effect()])
            }
            ("detent-strength", ControlValue::Number(v)) => {
                let idx = self.detent_axis.index();
                let mut detent = self.detents[idx].unwrap_or(self.remembered_detents[idx]);
                detent.strength = v.clamp(0.05, 1.0);
                self.detents[idx] = Some(detent);
                self.remembered_detents[idx] = detent;
                (true, vec![self.detents_effect()])
            }
            _ => (false, Vec::new()),
        }
    }

    fn apply_pitch_limit(&mut self, map: &mut Map, animated: bool) {
        let max_pitch = match self.pitch_preset {
            PitchLimitPreset::Dynamic => PitchLimit::Curve {
                low_zoom: self.pitch_low_zoom,
                high_zoom: self.pitch_high_zoom,
                low_pitch: self.pitch_low,
                high_pitch: self.pitch_high,
                curve: CubicBezierInterpolator::EASE_IN_OUT,
            },
            PitchLimitPreset::Fixed => PitchLimit::Fixed(self.pitch_high),
            PitchLimitPreset::Flat => PitchLimit::Fixed(0.0),
        };
        let _ = map.set_bounds(&BoundOptions {
            max_pitch: Some(max_pitch),
            animation: animated.then(|| AnimationOptions::new(Duration::from_millis(400))),
            ..Default::default()
        });
        self.sync_bounds(&map.snapshot().bounds);
    }

    fn apply_bearing_limit(&mut self, map: &mut Map, animated: bool) {
        let bearing = match self.bearing_preset {
            BearingLimitPreset::Auto => {
                BearingLimit::LockedBelow { min_zoom: self.bearing_min_zoom, bearing: self.bearing_locked }
            }
            BearingLimitPreset::Free => BearingLimit::Free,
            BearingLimitPreset::Locked => BearingLimit::Locked { bearing: self.bearing_locked },
        };
        let _ = map.set_bounds(&BoundOptions {
            bearing: Some(bearing),
            animation: animated.then(|| AnimationOptions::new(Duration::from_millis(400))),
            ..Default::default()
        });
        self.sync_bounds(&map.snapshot().bounds);
    }

    fn apply_elasticity(&mut self, map: &mut Map) {
        let _ = map.set_bounds(&BoundOptions { elasticity: Some(self.elasticity), ..Default::default() });
        self.sync_bounds(&map.snapshot().bounds);
    }

    const fn detents_effect(&self) -> LabEffect {
        LabEffect::SetDetents { zoom: self.detents[0], bearing: self.detents[1], pitch: self.detents[2] }
    }

    const fn selected_elastic_axis(&self) -> AxisElasticity {
        match self.elastic_axis {
            ElasticAxis::Pan => self.elasticity.pan,
            ElasticAxis::Zoom => self.elasticity.zoom,
            ElasticAxis::Pitch => self.elasticity.pitch,
            ElasticAxis::Bearing => self.elasticity.bearing,
        }
    }

    const fn remembered_axis(&self) -> AxisElasticity {
        match self.elastic_axis {
            ElasticAxis::Pan => self.remembered_elasticity.pan,
            ElasticAxis::Zoom => self.remembered_elasticity.zoom,
            ElasticAxis::Pitch => self.remembered_elasticity.pitch,
            ElasticAxis::Bearing => self.remembered_elasticity.bearing,
        }
    }

    fn set_selected_elastic_axis(&mut self, axis: AxisElasticity) {
        match self.elastic_axis {
            ElasticAxis::Pan => {
                self.elasticity.pan = axis;
                if axis.is_enabled() {
                    self.remembered_elasticity.pan = axis;
                }
            }
            ElasticAxis::Zoom => {
                self.elasticity.zoom = axis;
                if axis.is_enabled() {
                    self.remembered_elasticity.zoom = axis;
                }
            }
            ElasticAxis::Pitch => {
                self.elasticity.pitch = axis;
                if axis.is_enabled() {
                    self.remembered_elasticity.pitch = axis;
                }
            }
            ElasticAxis::Bearing => {
                self.elasticity.bearing = axis;
                if axis.is_enabled() {
                    self.remembered_elasticity.bearing = axis;
                }
            }
        }
    }
}

fn jump_effect(camera: CameraOptions) -> LabEffect {
    LabEffect::Camera(Box::new(CameraUpdate {
        mode: CameraUpdateMode::Jump,
        camera,
        animation: AnimationOptions::default(),
        phase: GesturePhase::None,
    }))
}

#[cfg(test)]
mod tests {
    use mln_engine::camera::{BearingLimit, PitchLimit};
    use mln_engine::{Context, ContextOptions, MapOptions};
    use mln_style::size::Size;

    use crate::lab::{ControlValue, Lab};

    fn assert_near(actual: f64, expected: f64) {
        assert!((actual - expected).abs() < 1e-6, "expected {expected}, got {actual}");
    }

    #[test]
    fn camera_panel_tabs_configure_limits_and_per_axis_elasticity() {
        let context = Context::with_registry(&ContextOptions::default(), crate::registry()).unwrap();
        let options = MapOptions { size: Size::new(512, 512), scale_factor: 1.0, ..Default::default() };
        let mut map = context.create_map(options).unwrap();
        let mut lab = Lab::new();
        lab.sync_camera_bounds(&map.snapshot().bounds);

        // Pose tab starts active with pose sliders + globe pan.
        let pose_ids: Vec<_> = lab.snapshot().camera.into_iter().map(|c| c.id).collect();
        assert_eq!(pose_ids, vec!["camera-tab", "pitch", "bearing", "roll", "fov", "globe-pan"]);

        // Switch to Limits tab and configure zoom, pitch curve, and bearing lock threshold.
        lab.set_camera_control("camera-tab", ControlValue::String("limits".to_owned()), &mut map);
        lab.set_camera_control("min-zoom", ControlValue::Number(3.0), &mut map);
        lab.set_camera_control("max-zoom", ControlValue::Number(14.0), &mut map);
        lab.set_camera_control("pitch-high", ControlValue::Number(70.0), &mut map);
        lab.set_camera_control("pitch-low-zoom", ControlValue::Number(4.0), &mut map);
        lab.set_camera_control("pitch-high-zoom", ControlValue::Number(12.0), &mut map);
        lab.set_camera_control("bearing-min-zoom", ControlValue::Number(7.5), &mut map);

        let bounds = map.snapshot().bounds;
        assert_near(bounds.min_zoom, 3.0);
        assert_near(bounds.max_zoom, 14.0);
        let PitchLimit::Curve { low_zoom, high_zoom, high_pitch, .. } = bounds.max_pitch else {
            panic!("expected curved pitch limit, got {:?}", bounds.max_pitch);
        };
        assert_near(low_zoom, 4.0);
        assert_near(high_zoom, 12.0);
        assert_near(high_pitch, 70.0);
        assert_eq!(bounds.bearing, BearingLimit::LockedBelow { min_zoom: 7.5, bearing: 0.0 });

        // Switch to Elastic tab: disable pan independently, tune pan & pitch
        // springs, verify bearing stays untouched, and re-enabling pan restores
        // its prior overscroll.
        lab.set_camera_control("camera-tab", ControlValue::String("elastic".to_owned()), &mut map);
        lab.set_camera_control("elastic-overscroll", ControlValue::Number(180.0), &mut map);
        assert_near(map.snapshot().bounds.elasticity.pan.max_overscroll, 180.0);
        lab.set_camera_control("elastic-enabled", ControlValue::Bool(false), &mut map);
        assert!(!map.snapshot().bounds.elasticity.pan.is_enabled());
        assert!(map.snapshot().bounds.elasticity.zoom.is_enabled());
        assert!(map.snapshot().bounds.elasticity.pitch.is_enabled());
        assert!(map.snapshot().bounds.elasticity.bearing.is_enabled());

        lab.set_camera_control("elastic-axis", ControlValue::String("zoom".to_owned()), &mut map);
        lab.set_camera_control("elastic-enabled", ControlValue::Bool(false), &mut map);
        assert!(!map.snapshot().bounds.elasticity.zoom.is_enabled());

        lab.set_camera_control("elastic-axis", ControlValue::String("pitch".to_owned()), &mut map);
        lab.set_camera_control("elastic-overscroll", ControlValue::Number(18.0), &mut map);
        lab.set_camera_control("elastic-damping", ControlValue::Number(0.6), &mut map);
        lab.set_camera_control("elastic-response", ControlValue::Number(440.0), &mut map);
        let pitch_el = map.snapshot().bounds.elasticity.pitch;
        assert_near(pitch_el.max_overscroll, 18.0);
        assert_near(pitch_el.damping_ratio, 0.6);
        assert_eq!(pitch_el.response.as_millis(), 440);
        // Bearing remained at default.
        assert_near(map.snapshot().bounds.elasticity.bearing.max_overscroll, 15.0);

        // Re-enabling pan and zoom restores their previous overscroll values.
        lab.set_camera_control("elastic-axis", ControlValue::String("pan".to_owned()), &mut map);
        lab.set_camera_control("elastic-enabled", ControlValue::Bool(true), &mut map);
        assert_near(map.snapshot().bounds.elasticity.pan.max_overscroll, 180.0);
        lab.set_camera_control("elastic-axis", ControlValue::String("zoom".to_owned()), &mut map);
        lab.set_camera_control("elastic-enabled", ControlValue::Bool(true), &mut map);
        assert_near(map.snapshot().bounds.elasticity.zoom.max_overscroll, 0.75);

        // Switch to Detents tab: tune bearing, toggle off and back on to verify
        // tuned parameters are restored, and enable zoom detent independently.
        lab.set_camera_control("camera-tab", ControlValue::String("detents".to_owned()), &mut map);
        let effects = lab.set_camera_control("detent-width", ControlValue::Number(18.0), &mut map);
        let Some(crate::lab::LabEffect::SetDetents { zoom: None, bearing: Some(bearing), pitch: None }) =
            effects.last().cloned()
        else {
            panic!("expected SetDetents effect, got {effects:?}");
        };
        assert_near(bearing.width, 18.0);
        let effects = lab.set_camera_control("detent-enabled", ControlValue::Bool(false), &mut map);
        assert!(matches!(
            effects.last(),
            Some(crate::lab::LabEffect::SetDetents { zoom: None, bearing: None, pitch: None })
        ));
        let effects = lab.set_camera_control("detent-enabled", ControlValue::Bool(true), &mut map);
        let Some(crate::lab::LabEffect::SetDetents { bearing: Some(restored), .. }) = effects.last().cloned() else {
            panic!("expected restored bearing detent, got {effects:?}");
        };
        assert_near(restored.width, 18.0);
        lab.set_camera_control("detent-axis", ControlValue::String("zoom".to_owned()), &mut map);
        let effects = lab.set_camera_control("detent-enabled", ControlValue::Bool(true), &mut map);
        assert!(matches!(
            effects.last(),
            Some(crate::lab::LabEffect::SetDetents { zoom: Some(_), bearing: Some(_), pitch: None })
        ));
    }
}
