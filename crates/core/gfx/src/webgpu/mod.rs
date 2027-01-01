//! Shared WGSL generation, mipmap shaders and render bundles for WebGPU.
pub mod bundles;
pub mod declaration;
pub mod mipmaps;
mod prelude;
mod wgsl_preprocessor;

use declaration::Declaration;
pub use prelude::PRELUDE;
use wgsl_preprocessor::preprocess_wgsl;

use crate::gpu::{GpuError, ShaderKey};
use crate::shaders::source::WgslSource;
use crate::util_hash::HashMap;

/// Both stages and their bind group layouts, specialized for a shader variant.
pub struct Shader {
    pub vertex: String,
    pub fragment: String,
    pub declaration: Declaration,
}

/// Expands the program's WGSL with the variant's declarations and defines.
pub fn specialize(key: &ShaderKey, source: &WgslSource, immediates: bool) -> Result<Shader, GpuError> {
    let declaration = Declaration::new(key, immediates)?;
    // The common prelude goes through the preprocessor with the program, so
    // its `#ifdef`s see the defines.
    let declarations = &declaration.declarations;
    let vertex_input = &declaration.vertex_input;
    let helpers = key.program().sources.vertex_prelude.wgsl;
    let mut vertex = format!("{PRELUDE}\n{declarations}{vertex_input}{helpers}");
    if !helpers.is_empty() {
        vertex.push('\n');
    }
    for section in source.prelude.iter().chain(source.vertex) {
        vertex.push_str(section);
        vertex.push('\n');
    }
    let fog = if key.program().fragment_reads_paint_params() { prelude::FOG } else { "" };
    let mut fragment = format!("{PRELUDE}\n{declarations}{fog}");
    if !fog.is_empty() {
        fragment.push('\n');
    }
    for section in source.prelude.iter().chain(source.fragment) {
        fragment.push_str(section);
        fragment.push('\n');
    }
    // WGSL's preprocessor supports only flag defines (`#ifdef NAME`), not
    // macro value substitution.
    let mut defines = HashMap::default();
    for (name, value) in key.define_values() {
        if !value.is_empty() {
            return Err(GpuError::Unsupported(format!("WGSL shaders do not support valued define `{name}={value}`")));
        }
        defines.insert(name.into_owned(), true);
    }
    // WGSL guards only test single names. Give helpers that read a
    // PerVertex binding the same condition as the binding itself.
    if key.includes(crate::shaders::program::Variants::PerVertex) {
        defines.insert("MLN_PER_VERTEX".to_owned(), true);
    }
    let vertex_source = preprocess_wgsl(&vertex, &defines);
    let fragment_source = preprocess_wgsl(&fragment, &defines);
    Ok(Shader { vertex: vertex_source, fragment: fragment_source, declaration })
}

use crate::Size;

/// Scales `size` proportionally so neither dimension exceeds `max_dim`,
/// preserving aspect ratio and keeping non-zero dimensions at least 1.
/// Returns `size` unchanged when either dimension is 0, `max_dim` is 0, or
/// both dimensions already fit.
#[must_use]
pub fn clamp_size_to_limit(size: Size, max_dim: u32) -> Size {
    if size.width == 0 || size.height == 0 || max_dim == 0 {
        return size;
    }
    let largest = size.width.max(size.height);
    if largest <= max_dim {
        return size;
    }
    let scale = f64::from(max_dim) / f64::from(largest);
    if size.width >= size.height {
        let height = ((f64::from(size.height) * scale).round() as u32).clamp(1, max_dim);
        Size::new(max_dim, height)
    } else {
        let width = ((f64::from(size.width) * scale).round() as u32).clamp(1, max_dim);
        Size::new(width, max_dim)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clamp_size_to_limit_scales_proportionally_and_preserves_bounds() {
        assert_eq!(clamp_size_to_limit(Size::new(16384, 8000), 16384), Size::new(16384, 8000));
        assert_eq!(clamp_size_to_limit(Size::new(0, 20000), 16384), Size::new(0, 20000));
        assert_eq!(clamp_size_to_limit(Size::new(20000, 10000), 0), Size::new(20000, 10000));
        assert_eq!(clamp_size_to_limit(Size::new(36000, 8000), 16384), Size::new(16384, 3641));
        assert_eq!(clamp_size_to_limit(Size::new(8000, 36000), 16384), Size::new(3641, 16384));
        assert_eq!(clamp_size_to_limit(Size::new(100_000, 1), 4096), Size::new(4096, 1));
    }
}
