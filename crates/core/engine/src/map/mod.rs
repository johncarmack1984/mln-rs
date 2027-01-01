//! The map: [`Map`], its options, its snapshots, its style's loading and
//! feature state, and the events it reports. Its camera is in `camera`.

#[expect(clippy::module_inception, reason = "`map::map` holds the `Map` that the module is about")]
pub(crate) mod map;

pub(crate) mod events;
pub(crate) mod feature_state;
mod feature_state_api;
mod gestures;
pub(crate) mod options;
pub(crate) mod snapshot;
pub(crate) mod style_loader;
mod target;

pub use events::{
    CameraChange, CameraChangeMode, CameraChangeSource, CameraMotionState, CameraParts, MapEvent, RenderFrameStatus,
};
#[doc(hidden)]
pub use feature_state_api::SelectorKey;
pub use feature_state_api::{FeatureState, FeatureStateSelector};
pub use map::{LayerInfo, Map, MapSettings, style_camera};
pub use options::{FallbackFontFaces, MapMode, MapOptions, TerrainOptions, TerrainSkirtLength, validate_scale_factor};
pub use snapshot::{CameraSettings, FreeCamera, MapSnapshot, TileSettings};
pub use target::MapTarget;

#[cfg(test)]
mod tests;
