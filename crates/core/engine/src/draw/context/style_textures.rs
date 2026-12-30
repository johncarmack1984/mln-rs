//! Standalone textures for style images sampled directly by plugins.
//! Plugins own the handles; neither this cache nor an outstanding handle keeps
//! a producer's last frame alive.

use std::sync::{Arc, Weak};

use mln_gfx::gpu::{Gpu, GpuError, TextureCopy};
use mln_gfx::texture2d::SamplerState;
use mln_gfx::types::TextureFilterType;
use mln_style::image::{StyleImage, StyleImageSource};

use super::Context;
use crate::draw::store::{Texture, TextureKey, WeakShared};
use crate::draw::texture2d::texture_size;
use crate::image::ImageFrame;
use crate::image::image_store::ImageStore;
use crate::log_target;

pub(super) struct Sample {
    texture: WeakShared<TextureKey>,
    registration: Weak<StyleImage>,
    frame: Option<Weak<ImageFrame>>,
}

impl Sample {
    fn matches(&self, image: &Arc<StyleImage>) -> bool {
        self.registration.ptr_eq(&Arc::downgrade(image))
    }

    fn refresh(
        &mut self,
        context: &mut Context,
        gpu: &mut dyn Gpu,
        texture: &Texture,
        frame: &Arc<ImageFrame>,
    ) -> Result<bool, GpuError> {
        let next = Arc::downgrade(frame);
        if self.frame.as_ref().is_some_and(|old| old.ptr_eq(&next)) {
            return Ok(false);
        }
        context.upload_image_frame(gpu, texture, frame)?;
        self.frame = Some(next);
        Ok(true)
    }
}

impl Context {
    /// Writes an image frame to a standalone texture shared by its consumers.
    pub(crate) fn upload_image_frame(
        &mut self,
        gpu: &mut dyn Gpu,
        texture: &Texture,
        frame: &ImageFrame,
    ) -> Result<(), GpuError> {
        match frame {
            ImageFrame::Pixels(pixels) => {
                self.upload_texture_data(gpu, texture, &pixels.data, texture_size(pixels.size))?;
            }
            ImageFrame::Texture { source, region } => {
                if let Some(mut target) = self.texture_mut(texture) {
                    target.set_size(region.size);
                    target.set_format(mln_gfx::gpu::TextureFormat::Rgba8Unorm);
                }
                let dest = self.create_texture(gpu, texture)?;
                gpu.write_texture_from_gpu(dest, source, &[TextureCopy { source: *region, x: 0, y: 0 }])?;
            }
        }
        Ok(())
    }

    /// Refreshes every live style-image texture whose dynamic frame changed.
    /// Returns whether any texture was updated.
    pub(crate) fn refresh_style_textures(&mut self, gpu: &mut dyn Gpu, images: &ImageStore) -> bool {
        let mut updated = false;
        let mut samples = std::mem::take(&mut self.style_textures);
        samples.retain(|name, sample| {
            let Some(texture) = sample.texture.upgrade() else { return false };
            if !images.image(name).is_some_and(|image| sample.matches(image)) {
                return false;
            }
            if let Some(frame) = images.frames.get(name) {
                match sample.refresh(self, gpu, &texture, frame) {
                    Ok(changed) => updated |= changed,
                    Err(error) => {
                        tracing::warn!(target: log_target::RENDER, name, ?error, "Failed to refresh style texture");
                    }
                }
            }
            true
        });
        self.style_textures = samples;
        updated
    }

    pub(crate) fn live_style_textures(&self) -> impl Iterator<Item = &String> {
        self.style_textures.iter().filter_map(|(name, sample)| sample.texture.upgrade().map(|_| name))
    }

    pub(crate) fn sprite_sample(&self, image: &Arc<StyleImage>) -> Option<Texture> {
        let sample = self.style_textures.get(&image.id)?;
        if !sample.matches(image) {
            return None;
        }
        sample.texture.upgrade()
    }

    /// Returns a read-only texture backed by the style image `name`, creating
    /// and populating it on first request.
    pub(crate) fn style_image_texture(
        &mut self,
        gpu: &mut dyn Gpu,
        images: &ImageStore,
        name: &str,
    ) -> Option<Texture> {
        let image = images.image(name)?;
        if let Some(sample) = self.style_textures.get(name)
            && sample.matches(image)
            && let Some(handle) = sample.texture.upgrade()
        {
            return Some(handle);
        }
        let size = texture_size(image.size());
        if size.width.max(size.height) > self.caps().max_texture_size {
            return None;
        }
        let handle = self.add_texture_with(|tex| {
            tex.set_size(size);
            tex.set_read_only();
            tex.set_sampler(SamplerState { filter: TextureFilterType::Linear, ..SamplerState::default() });
        });
        let mut sample = Sample { texture: handle.downgrade(), registration: Arc::downgrade(image), frame: None };
        let populate = match (&image.source, images.frames.get(name)) {
            (StyleImageSource::Dynamic(_), Some(frame)) => sample.refresh(self, gpu, &handle, frame).map(|_| ()),
            (StyleImageSource::Dynamic(_), None) => self.clear_rgba_texture(gpu, &handle, size),
            (StyleImageSource::Pixels(pixels), _) => self.upload_texture_data(gpu, &handle, &pixels.data, size),
        };
        if let Err(error) = populate {
            tracing::warn!(target: log_target::RENDER, name, ?error, "Failed to populate style texture");
            return None;
        }
        self.style_textures.insert(name.to_owned(), sample);
        Some(handle)
    }

    /// Zeroes an RGBA8 texture in bounded horizontal strips.
    fn clear_rgba_texture(
        &mut self,
        gpu: &mut dyn Gpu,
        texture: &Texture,
        size: mln_gfx::Size,
    ) -> Result<(), GpuError> {
        let rows = size.height.min(64);
        let zeros = vec![0; size.width as usize * rows as usize * 4];
        for y in (0..size.height).step_by(rows as usize) {
            let band = mln_gfx::Size::new(size.width, rows.min(size.height - y));
            let bytes = &zeros[..band.width as usize * band.height as usize * 4];
            self.upload_texture_region(gpu, texture, bytes, band, 0, y)?;
        }
        Ok(())
    }
}
