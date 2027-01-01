//! The backend-independent shader code: what a program reads and the text
//! its shaders compile from, uniform blocks, and the binding ids and
//! defines. The renderer declares the programs.

pub mod bindings;
pub mod block;
#[cfg(any(feature = "glsl", feature = "glsl-es"))]
pub mod glsl;
pub mod layer_ubo;
#[cfg(any(feature = "glsl", feature = "hlsl", feature = "spirv"))]
pub mod layout;
#[doc(hidden)]
pub mod minify;
pub mod program;
pub mod source;
#[cfg(feature = "spirv")]
pub mod spirv;
