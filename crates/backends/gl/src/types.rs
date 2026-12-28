// Native targets use glow's GL context and object handles directly; WebGL2
// uses `WebGl` with integer slot IDs into `src/gl.js`'s object table.

#[cfg(not(target_family = "wasm"))]
use glow::HasContext;

/// The GL functions of one context.
#[cfg(not(target_family = "wasm"))]
pub(crate) type Gl = glow::Context;
#[cfg(target_family = "wasm")]
pub(crate) type Gl = crate::web_gl::WebGl;

#[cfg(not(target_family = "wasm"))]
pub(crate) type ProgramID = <Gl as HasContext>::Program;
#[cfg(not(target_family = "wasm"))]
pub(crate) type ShaderID = <Gl as HasContext>::Shader;
#[cfg(not(target_family = "wasm"))]
pub(crate) type BufferID = <Gl as HasContext>::Buffer;
#[cfg(not(target_family = "wasm"))]
pub(crate) type TextureID = <Gl as HasContext>::Texture;
#[cfg(not(target_family = "wasm"))]
pub(crate) type SamplerID = <Gl as HasContext>::Sampler;
#[cfg(not(target_family = "wasm"))]
pub(crate) type VertexArrayID = <Gl as HasContext>::VertexArray;
#[cfg(not(target_family = "wasm"))]
pub(crate) type FramebufferID = <Gl as HasContext>::Framebuffer;
#[cfg(not(target_family = "wasm"))]
pub(crate) type RenderbufferID = <Gl as HasContext>::Renderbuffer;
#[cfg(not(target_family = "wasm"))]
pub(crate) type UniformLocationID = <Gl as HasContext>::UniformLocation;
#[cfg(not(target_family = "wasm"))]
pub(crate) type FenceID = <Gl as HasContext>::Fence;
#[cfg(all(feature = "bench", not(target_family = "wasm")))]
pub(crate) type QueryID = <Gl as HasContext>::Query;

#[cfg(all(feature = "bench", target_family = "wasm"))]
pub(crate) use crate::web_gl::QueryID;
#[cfg(target_family = "wasm")]
pub(crate) use crate::web_gl::{
    BufferID, FramebufferID, ProgramID, RenderbufferID, SamplerID, ShaderID, TextureID, UniformLocationID,
    VertexArrayID,
};
