//! Shared GPU helpers for `org.maplibre.mlnrs.plugin.particle-overlay`: the reusable
//! 4-vertex unit quad and optional style-image sprite cache.

use mln_plugin::{
    Error, PrepareCx, Result, SamplerState, Texture, TextureFilter, TextureFormat, TextureWrap, VertexBuffer,
};

use crate::schema::SpriteMode;

/// The four corners of a unit particle quad (`[-1, 1]²`), ordered to match
/// `Resources::quad_indexes()` (`[0, 2, 1, 1, 2, 3]`).
pub(crate) const QUAD_CORNERS: [[i16; 2]; 4] = [[-1, -1], [1, -1], [-1, 1], [1, 1]];

/// Lazily allocated 4-vertex unit quad shared across draws of a layer instance.
#[derive(Default)]
pub(crate) struct UnitQuad {
    vertices: Option<VertexBuffer>,
}

impl UnitQuad {
    /// Returns the shared unit quad vertex buffer, creating it on first use.
    pub(crate) fn get_or_init(&mut self, res: &mut mln_plugin::Resources<'_>) -> Result<&VertexBuffer> {
        if self.vertices.is_none() {
            let vb = res.create_vertices(
                bytemuck::cast_slice(&QUAD_CORNERS),
                QUAD_CORNERS.len(),
                size_of::<[i16; 2]>() as u32,
            )?;
            self.vertices = Some(vb);
        }
        self.vertices.as_ref().ok_or_else(|| Error::invalid_state("unit quad vertex buffer was not initialized"))
    }
}

/// Resolved sprite texture binding and natural aspect ratio (`width / height`).
pub(crate) struct SpriteBinding {
    pub(crate) mode: SpriteMode,
    pub(crate) texture: Texture,
    pub(crate) aspect: f32,
}

/// Caches the GPU texture bound at `sprite_tex`: a 1×1 placeholder when no
/// image is configured, or the uploaded style image when `particle-image` is
/// set and present in the style image store.
#[derive(Default)]
pub(crate) struct SpriteCache {
    fallback: Option<Texture>,
    loaded_name: String,
    loaded_version: u64,
    loaded_mode: Option<SpriteMode>,
    loaded_aspect: f32,
    loaded_texture: Option<Texture>,
}

impl SpriteCache {
    /// Resolves the sprite binding for `image_name`.
    ///
    /// - Empty `image_name`: returns `Ok(Some(Procedural))` with aspect `1.0`.
    /// - Non-empty `image_name` present in the style image store: resolves on
    ///   version change and returns `Ok(Some(Rgba | Sdf))` with `width / height`.
    /// - Non-empty `image_name` missing or still loading: returns `Ok(None)` so
    ///   the layer draws nothing instead of falling back to procedural circles.
    pub(crate) fn resolve<T: 'static>(
        &mut self,
        cx: &mut PrepareCx<'_, T>,
        image_name: &str,
    ) -> Result<Option<SpriteBinding>> {
        if !image_name.is_empty() {
            let version = cx.style_image_version();
            if self.loaded_name == image_name && self.loaded_version == version {
                return Ok(match (self.loaded_mode, self.loaded_texture.as_ref()) {
                    (Some(mode), Some(tex)) => {
                        Some(SpriteBinding { mode, texture: tex.clone(), aspect: self.loaded_aspect })
                    }
                    _ => None,
                });
            }
            let Some(info) = cx.style_image_info(image_name) else {
                self.loaded_name.clear();
                self.loaded_name.push_str(image_name);
                self.loaded_version = version;
                self.loaded_texture = None;
                self.loaded_mode = None;
                return Ok(None);
            };
            let Some(tex) = cx.style_image_texture(image_name) else {
                self.loaded_name.clear();
                self.loaded_texture = None;
                self.loaded_mode = None;
                return Ok(None);
            };
            let aspect = info.width as f32 / info.height as f32;
            let mode = if info.sdf { SpriteMode::Sdf } else { SpriteMode::Rgba };
            self.loaded_name.clear();
            self.loaded_name.push_str(image_name);
            self.loaded_version = version;
            self.loaded_mode = Some(mode);
            self.loaded_aspect = aspect;
            self.loaded_texture = Some(tex.clone());
            return Ok(Some(SpriteBinding { mode, texture: tex, aspect }));
        }

        if self.fallback.is_none() {
            let mut res = cx.resources();
            let sampler = SamplerState {
                filter: TextureFilter::Nearest,
                wrap_u: TextureWrap::Clamp,
                wrap_v: TextureWrap::Clamp,
                max_anisotropy: 1,
                mipmapped: false,
            };
            let tex = res.create_texture(TextureFormat::Rgba8Unorm, sampler)?;
            res.write_texture(&tex, &[255, 255, 255, 255], 1, 1)?;
            self.fallback = Some(tex);
        }
        let tex =
            self.fallback.as_ref().ok_or_else(|| Error::invalid_state("fallback sprite texture missing"))?.clone();
        Ok(Some(SpriteBinding { mode: SpriteMode::Procedural, texture: tex, aspect: 1.0 }))
    }
}
