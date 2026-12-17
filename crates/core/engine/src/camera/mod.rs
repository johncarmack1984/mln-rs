//! The camera: its options, settings, momentum and limits, the transform
//! that moves it, the transform state, and the view it shows and draws with.

#[expect(clippy::module_inception, reason = "`camera::camera` holds the camera's options and updates")]
mod camera;
mod camera_limits;
mod camera_momentum;
mod camera_projection;
mod camera_settings;
pub(crate) mod constraints;
mod elevation;
mod feel;
pub(crate) mod fit;
mod frame_transform;
mod ground;
mod map_view;
mod mode;
mod options;
mod projection;
mod spring;
pub(crate) mod view_converter;

pub(crate) use camera::CameraVelocity;
pub use camera::{
    AnimationOptions, CameraDelta, CameraError, CameraFitOptions, CameraOptions, CameraUpdate, CameraUpdateMode,
    GesturePhase, TransitionEnd, TransitionOutcome,
};
pub use camera_limits::{
    AxisElasticity, BearingLimit, CameraElasticity, CameraLimits, MAX_FIELD_OF_VIEW, MIN_FIELD_OF_VIEW, PitchLimit,
};
pub(crate) use camera_momentum::{AnchoredMomentum, MomentumGlide, MomentumPlan};
pub use camera_momentum::{CameraMomentum, CameraRelease, MomentumDecay, MomentumDecayModel, MomentumEasing};
pub use camera_projection::CameraProjection;
pub use camera_settings::CameraSettingsOptions;
pub use elevation::Elevation;
pub use feel::{CameraAxis, CameraDetents, CameraNotch, CameraNotches, Detent, MAX_AXIS_NOTCHES, Notch, NotchSource};
pub use frame_transform::{ClipDepthRange, FrameTransform};
#[cfg(test)]
pub(crate) use ground::GroundHit;
pub(crate) use map_view::{ApparentZoom, GroundZoom, MercatorZoom};
pub use map_view::{Camera, LogicalExtent, MapView, ViewProjection, Viewport};
pub use mode::{ConstrainMode, GlobePanMode};
pub(crate) use options::fit_camera_on;
pub use options::{CameraFitArea, CameraFitUpdate, PaddingKeep, TileOptions, ViewportOptions, camera_for};
#[doc(hidden)]
pub use options::{set_tile_options, set_viewport};
pub use view_converter::{ProjectedLocation, ViewConverter};
mod camera_pose;
pub mod constants;
pub(crate) mod tile_coordinate;
mod tile_projector;
pub mod transform;
mod transform_state;
mod vertical_perspective_projection;
mod view;

pub use camera::FreeCameraOptions;
pub use mln_style::crs::{NorthDirection, Pole};
pub use projection::{ProjectedTilePoint, Projection, ProjectionData};
pub use spring::{Spring, rubber_band, rubber_band_inv};
pub use tile_coordinate::TileCoordinate;
pub use tile_projector::TileProjector;
pub use transform::{CameraCommandId, CommandEnd, FrameClock};
pub(crate) use transform_state::ProjectionResolver;
pub use transform_state::TransformState;
pub use vertical_perspective_projection::{CenterAndBearing, VerticalPerspectiveProjection};
pub use view::{NorthOrientation, View, scale_zoom, zoom_scale};
