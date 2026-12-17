//! Directional shadow mapping driven by `light.shadow-intensity` and
//! `light.position`.
//!
//! Shadow rendering is layer-agnostic:
//! 1. Layers report [`Evaluation::casts_shadow`](crate::layer::Evaluation::casts_shadow)
//!    so the engine knows before `prepare` whether to allocate and fit the
//!    frame's shadow map ([`ShadowPass`]).
//! 2. During `prepare`, layers read [`LayerFrame::shadow`](crate::draw::LayerFrame::shadow)
//!    ([`FrameShadow`]) to push shadow casters into [`Draws::shadow`](crate::draw::Draws::shadow)
//!    and bind [`SHADOW_MAP`] + receiver matrices on shadow-receiving draws.
//! 3. Before the main render pass, the engine renders all layers' shadow groups
//!    into a single `Depth16Unorm` depth map.
//! 4. Ground surfaces receive shadows either via [`GroundShadowPass`] (flat
//!    Mercator and globe) or directly inside the `TERRAIN` fragment shader.

pub(crate) mod fit;
pub(crate) mod glsl;
pub(crate) mod ground;
pub(crate) mod hlsl;
pub(crate) mod msl;
pub(crate) mod pass;
pub(crate) mod programs;
pub(crate) mod ubo;
pub(crate) mod wgsl;

pub use fit::{ShadowFrameReceiver, ShadowParams, ShadowTileReceiver, globe_light_position, light_position};
pub(crate) use ground::GroundShadowPass;
pub use pass::FrameShadow;
pub(crate) use pass::ShadowPass;
pub use programs::{SHADOW_MAP, SHADOWS_DEFINE};
