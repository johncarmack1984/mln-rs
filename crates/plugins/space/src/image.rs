//! Style images uploaded on first use and refreshed on style image changes.

use mln_plugin::{PrepareCx, Result, SamplerState, Texture, TextureFilter, TextureFormat, TextureWrap};

pub(crate) struct Image {
    name: String,
    version: u64,
    pub(crate) texture: Texture,
    pub(crate) aspect: f32,
    pub(crate) mode: f32,
}

impl Image {
    pub(crate) fn sampler(wrap_u: TextureWrap) -> SamplerState {
        SamplerState { filter: TextureFilter::Linear, wrap_u, max_anisotropy: 1, ..SamplerState::default() }
    }

    pub(crate) fn resolve<'a>(
        cache: &'a mut Option<Self>,
        cx: &mut PrepareCx<'_, ()>,
        name: &str,
        wrap_u: TextureWrap,
    ) -> Result<Option<&'a Self>> {
        let version = if name.is_empty() { 0 } else { cx.style_image_version() };
        if !cache.as_ref().is_some_and(|image| image.name == name && image.version == version) {
            let (texture, width, height, mode) = if name.is_empty() {
                let mut res = cx.resources();
                let texture = res.create_texture(TextureFormat::Rgba8Unorm, Self::sampler(wrap_u))?;
                res.write_texture(&texture, &[255; 4], 1, 1)?;
                (texture, 1, 1, 0.0)
            } else {
                let Some(info) = cx.style_image_info(name) else {
                    *cache = None;
                    return Ok(None);
                };
                let Some(texture) = cx.style_image_texture(name) else {
                    *cache = None;
                    return Ok(None);
                };
                (texture, info.width, info.height, if info.sdf { 2.0 } else { 1.0 })
            };
            *cache = Some(Self { name: name.to_owned(), version, texture, aspect: width as f32 / height as f32, mode });
        }
        Ok(cache.as_ref())
    }
}
