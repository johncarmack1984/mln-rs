//! What a frame's update hands its encode.

use std::sync::Arc;

use mln_style::color::Color;
use mln_style::property::EvaluatedProperties;
use mln_style::time::Instant;

use crate::camera::View;
use crate::placement::TestedShape;
use crate::render::events::Repaint;
use crate::render::paint_parameters::TransformParameters;

/// A frame, as its update leaves it for its encode: the camera, the values
/// that the whole frame draws with, and the layers it draws.
pub(crate) struct Frame {
    pub(crate) transform: TransformParameters,
    /// Whether a gesture or an animation moves the camera.
    pub(crate) camera_moving: bool,
    /// The frame's time, from the host's clock; `None` in still modes.
    pub(crate) time_point: Option<Instant>,
    /// The style's light, evaluated for the frame.
    pub(crate) light: EvaluatedProperties,
    /// The style's sky, evaluated for the frame, if it has one.
    pub(crate) sky: Option<EvaluatedProperties>,
    /// Whether the frame draws terrain, which the layers that drape over it
    /// don't draw onto, and under which the other 2D layers draw without
    /// depth.
    pub(crate) terrain: bool,
    /// What the frame clears to: the map's clear color, or the style's
    /// bottom solid background layer when it replaces the clear.
    pub(crate) background_color: Color,
    /// Lighting of a solid background folded into the clear color.
    pub(crate) background_lighting_mix: Option<f32>,
    pub(crate) symbol_fade_change: f32,
    /// [`Repaint::Now`] while a transition or a fade still runs, which the
    /// next frame continues, or when the map changes next on its own: a
    /// symbol placement that isn't due yet.
    pub(crate) repaint: Repaint,
    /// Whether every source, image and tile the frame needs had loaded.
    pub(crate) loaded: bool,
    pub(crate) placement_changed: bool,
    /// The indexes of the layers the frame draws, in the drawing order.
    pub(crate) layers: Vec<u32>,
    /// When the frame's update started.
    pub(crate) started: Instant,
    /// When the frame's update started placing symbols.
    pub(crate) symbols_started: Instant,
    /// The shapes the frame's placement tested, while a layer the frame
    /// draws reads them.
    pub(crate) collision_shapes: Option<Arc<Vec<TestedShape>>>,
}

impl Frame {
    /// A frame of `state` in a still mode, by the default light.
    #[cfg(test)]
    pub(crate) fn of_view(state: &View) -> Self {
        let light = EvaluatedProperties::defaults(mln_style::light::Light::schema());
        Self::new(state, false, None, light, Instant::now())
    }

    /// A frame of `state` at `time_point`, lit by `light`, that draws no
    /// layers and whose update started at `started`.
    pub(crate) fn new(
        state: &View,
        camera_moving: bool,
        time_point: Option<Instant>,
        light: EvaluatedProperties,
        started: Instant,
    ) -> Self {
        Frame {
            transform: TransformParameters::new(state),
            camera_moving,
            time_point,
            light,
            sky: None,
            terrain: false,
            background_color: Color::default(),
            background_lighting_mix: None,
            symbol_fade_change: 0.0,
            repaint: Repaint::Idle,
            loaded: false,
            placement_changed: false,
            layers: Vec::new(),
            started,
            symbols_started: started,
            collision_shapes: None,
        }
    }
}
