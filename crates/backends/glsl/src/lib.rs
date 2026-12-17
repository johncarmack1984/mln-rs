//! Offline GLSL compiler for Vulkan programs and plugins.
//!
//! Each stage starts with the engine's prelude and declares the buffers,
//! textures and attributes it reads. Map shaders use Y-up clip space.
//! The compiler flips Y for Vulkan.
//!
//! The descriptor sets ([`layout`]) are the global uniform buffers, a layer's
//! buffers, a drawable's uniform buffers with the vertex buffers its shader
//! reads as storage buffers, and a drawable's textures. The renderer's buffer
//! ids are packed: a layer's uniform buffer can have the id of another layer's
//! storage buffer, so a buffer's binding follows from its id and from whether
//! it is a storage buffer.
//!
//! The crate is empty on Apple platforms other than macOS and in the browser
//! build.

#![warn(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
#![cfg_attr(not(test), warn(clippy::unreachable, clippy::print_stdout, clippy::print_stderr))]
#![cfg_attr(
    any(all(target_vendor = "apple", not(target_os = "macos")), target_family = "wasm"),
    expect(rustdoc::broken_intra_doc_links, reason = "the crate docs link to items that these targets compile out")
)]
#![cfg(not(any(all(target_vendor = "apple", not(target_os = "macos")), target_family = "wasm")))]

pub mod compiler;
mod declarations;
#[cfg(test)]
mod front_end;
pub use mln_gfx::shaders::layout;
/// The engine's GLSL helpers.
#[rustfmt::skip]
mod prelude;
mod program;
#[cfg(test)]
mod variants;
pub mod vulkan;

#[cfg(test)]
use front_end::Module;
pub use mln_gfx::shaders::program::Stage;
pub use program::compose;

#[cfg(test)]
mod tests;
