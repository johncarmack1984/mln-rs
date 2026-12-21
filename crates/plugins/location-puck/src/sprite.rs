//! Style-image lookup and caching for `org.maplibre.mlnrs.plugin.location-puck`.

use mln_plugin::{
    Error, PrepareCx, Result, SamplerState, StyleImageInfo, Texture, TextureFilter, TextureFormat, TextureWrap,
};

/// Which image-bearing part of the puck a cached slot belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ImageSlot {
    Puck,
    Bearing,
}

/// Intrinsic size and format metadata of a resolved style image.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ImageMeta {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) pixel_ratio: f32,
    pub(crate) sdf: bool,
}

impl ImageMeta {
    fn from_info(info: StyleImageInfo) -> Self {
        Self { width: info.width, height: info.height, pixel_ratio: info.pixel_ratio, sdf: info.sdf }
    }

    /// Half-extents of the image in logical pixels when scaled by `scale`.
    pub(crate) fn logical_half_size(self, scale: f32) -> [f32; 2] {
        let factor = 0.5 * f64::from(scale.max(0.0)) / f64::from(self.pixel_ratio);
        [(f64::from(self.width) * factor) as f32, (f64::from(self.height) * factor) as f32]
    }
}

/// A resolved style image's metadata and GPU texture handle.
#[derive(Clone)]
pub(crate) struct ResolvedImage {
    pub(crate) meta: ImageMeta,
    pub(crate) texture: Texture,
}

#[derive(Default)]
struct SlotEntry {
    name: String,
    version: u64,
    resolved: Option<ResolvedImage>,
}

impl SlotEntry {
    fn resolve<T: 'static>(&mut self, cx: &mut PrepareCx<'_, T>, name: &str) -> Option<ResolvedImage> {
        if name.is_empty() {
            if !self.name.is_empty() {
                self.name.clear();
                self.version = 0;
                self.resolved = None;
            }
            return None;
        }
        let version = cx.style_image_version();
        if self.name == name && self.version == version {
            return self.resolved.clone();
        }
        self.name.clear();
        self.name.push_str(name);
        self.version = version;
        let Some(info) = cx.style_image_info(name) else {
            self.resolved = None;
            return None;
        };
        let Some(texture) = cx.style_image_texture(name) else {
            self.name.clear();
            self.resolved = None;
            return None;
        };
        let resolved = ResolvedImage { meta: ImageMeta::from_info(info), texture };
        self.resolved = Some(resolved.clone());
        Some(resolved)
    }

    fn clear(&mut self) {
        self.name.clear();
        self.version = 0;
        self.resolved = None;
    }

    fn cached_meta(&self, name: &str) -> Option<ImageMeta> {
        if !name.is_empty() && self.name == name { self.resolved.as_ref().map(|img| img.meta) } else { None }
    }
}

/// Caches the 1×1 placeholder texture for procedural draws and the resolved
/// style images for the puck and bearing slots.
#[derive(Default)]
pub(crate) struct SpriteCache {
    fallback: Option<Texture>,
    puck: SlotEntry,
    bearing: SlotEntry,
}

impl SpriteCache {
    pub(crate) fn resolve<T: 'static>(
        &mut self,
        cx: &mut PrepareCx<'_, T>,
        slot: ImageSlot,
        name: &str,
    ) -> Option<ResolvedImage> {
        match slot {
            ImageSlot::Puck => self.puck.resolve(cx, name),
            ImageSlot::Bearing => self.bearing.resolve(cx, name),
        }
    }

    /// Releases cached style-image handles while keeping the 1×1 fallback texture.
    pub(crate) fn clear_images(&mut self) {
        self.puck.clear();
        self.bearing.clear();
    }

    /// Metadata cached during the last `prepare` for `slot` if `name` matches.
    pub(crate) fn cached_meta(&self, slot: ImageSlot, name: &str) -> Option<ImageMeta> {
        match slot {
            ImageSlot::Puck => self.puck.cached_meta(name),
            ImageSlot::Bearing => self.bearing.cached_meta(name),
        }
    }

    /// Returns a 1×1 opaque white texture bound on procedural draws so slot 0
    /// always has a valid texture binding.
    pub(crate) fn fallback<T: 'static>(&mut self, cx: &mut PrepareCx<'_, T>) -> Result<Texture> {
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
        self.fallback
            .clone()
            .ok_or_else(|| Error::invalid_state("location-puck fallback sprite texture was not initialized"))
    }
}
