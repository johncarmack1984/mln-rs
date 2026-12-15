//! The textures that the GL targets' frames draw into, imported into the
//! backend's `GlGpu` for a frame.

use mln_gfx::Size;
use mln_gfx::frame::FrameImage;
use mln_gfx::gpu::{ResourceId, TargetFormats, TextureFormat, destroy_unused};

use crate::gpu::GlGpu;

/// The format the frames of a framebuffer made elsewhere are named by.
pub(crate) const COLOR: TextureFormat = TextureFormat::Rgba8Unorm;
pub(crate) const DEPTH_STENCIL: TextureFormat = TextureFormat::Depth24PlusStencil8;

/// The textures of the frame begun, imported into the backend's `GlGpu`
/// until it ends, and whether its depth and stencil texture is imported
/// too, rather than the target's own.
#[derive(Default)]
pub(crate) struct FrameImports(Option<(FrameImage, bool)>);

impl FrameImports {
    /// The frame's textures: those of `import`, at the frame's first call.
    pub(crate) fn get_or_import(&mut self, import: impl FnOnce() -> Option<(FrameImage, bool)>) -> Option<FrameImage> {
        if let Some((image, _)) = self.0 {
            return Some(image);
        }
        Some(self.0.insert(import()?).0)
    }

    /// The textures of the frame begun, if any.
    pub(crate) fn get(&self) -> Option<FrameImage> {
        self.0.map(|(image, _)| image)
    }

    /// Forgets the frame's imported textures in `gpu`, at its end. Returns
    /// whether there were any.
    pub(crate) fn release(&mut self, gpu: &mut GlGpu) -> bool {
        let Some((image, depth_imported)) = self.0.take() else {
            return false;
        };
        let depth_stencil = image.depth_stencil.filter(|_| depth_imported);
        let textures = [Some(image.color), depth_stencil].into_iter().flatten();
        destroy_unused(gpu, textures.map(ResourceId::Texture));
        true
    }
}

/// The default framebuffer of the surface the context is current on, of
/// `size`, with its depth and stencil, imported into `gpu`.
pub(crate) fn default_framebuffer(gpu: &mut GlGpu, size: Size) -> Option<(FrameImage, bool)> {
    if size.width == 0 || size.height == 0 {
        return None;
    }
    let imported = gpu.import_framebuffer(None, size, Some(COLOR), Some(DEPTH_STENCIL));
    let image = FrameImage {
        size,
        color: imported.color?,
        depth_stencil: imported.depth_stencil,
        keeps_depth: false,
        depth_attachable_to_any_color: false,
        targets: TargetFormats { color: Some(COLOR), depth_stencil: Some(DEPTH_STENCIL) },
    };
    Some((image, true))
}

/// Scales `size` proportionally so `width <= max_width` and
/// `height <= max_height`, preserving aspect ratio and keeping non-zero
/// dimensions at least 1. Returns `size` unchanged when either dimension or
/// limit is 0, or both dimensions already fit.
#[cfg(any(target_arch = "wasm32", test))]
pub(crate) fn clamp_size_to_limits(size: Size, max_width: u32, max_height: u32) -> Size {
    if size.width == 0 || size.height == 0 || max_width == 0 || max_height == 0 {
        return size;
    }
    if size.width <= max_width && size.height <= max_height {
        return size;
    }
    let scale_x = f64::from(max_width) / f64::from(size.width);
    let scale_y = f64::from(max_height) / f64::from(size.height);
    if scale_x <= scale_y {
        let height = ((f64::from(size.height) * scale_x).round() as u32).clamp(1, max_height);
        Size::new(max_width, height)
    } else {
        let width = ((f64::from(size.width) * scale_y).round() as u32).clamp(1, max_width);
        Size::new(width, max_height)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clamp_size_to_limits_scales_proportionally_and_preserves_bounds() {
        assert_eq!(clamp_size_to_limits(Size::new(16384, 8000), 16384, 16384), Size::new(16384, 8000));
        assert_eq!(clamp_size_to_limits(Size::new(0, 20000), 16384, 16384), Size::new(0, 20000));
        assert_eq!(clamp_size_to_limits(Size::new(20000, 10000), 0, 16384), Size::new(20000, 10000));
        assert_eq!(clamp_size_to_limits(Size::new(36000, 8000), 16384, 16384), Size::new(16384, 3641));
        assert_eq!(clamp_size_to_limits(Size::new(10000, 8000), 8192, 4096), Size::new(5120, 4096));
        assert_eq!(clamp_size_to_limits(Size::new(100_000, 1), 4096, 4096), Size::new(4096, 1));
    }
}
