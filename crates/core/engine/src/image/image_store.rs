// The style's images, on the render thread, owned by the orchestrator. Tiles
// don't register with it: a tile waiting for images asks it to `resolve`
// them again after it changes (`revision`). An image missing once the sprite
// loaded is asked for with `styleimagemissing`, and resolves as missing in
// the next update, once the app has had its frame to add it.

use std::sync::Arc;

use mln_style::collections::{VecMap, VecSet};
use mln_style::hash::{HashMap, HashSet};
use mln_style::image::StyleImage;

use crate::log_target;
use crate::render::events::RendererEvent;

/// How many bytes of the images an app adds for
/// [`RendererEvent::StyleImageMissing`] the store holds before it asks for
/// unused ones to go. An average sprite image is about 2 kB at pixel ratio
/// 1, and 8 kB at 2.
pub(crate) const DEFAULT_ON_DEMAND_IMAGES_CACHE_SIZE: usize = 100 * 8192;

/// What a layout uses an image as.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, mln_wire::Wire)]
pub enum ImageType {
    Icon,
    Pattern,
}

/// Images by id.
///
/// A `VecMap` rather than a `HashMap`:
/// `DynamicTextureAtlas::upload_icons_and_patterns` reserves atlas space in
/// iteration order, and a `HashMap`'s order changes from process to process,
/// which would move icons in the atlas and change rendered pixels between runs.
pub(crate) type ImageMap = VecMap<String, Arc<StyleImage>>;

/// The images that a layout uses, by id.
#[derive(Clone, Copy, Debug, PartialEq, Eq, mln_wire::Wire)]
pub(crate) struct ImageRequest {
    pub(crate) icon: bool,
    pub(crate) pattern: bool,
    /// Only placement can say whether any of these uses are visible.
    pub(crate) placement_only: bool,
    /// Highest requested physical scale for this image in one tile.
    pub(crate) scale: u8,
}

impl From<ImageType> for ImageRequest {
    fn from(kind: ImageType) -> Self {
        Self { icon: kind == ImageType::Icon, pattern: kind == ImageType::Pattern, placement_only: false, scale: 1 }
    }
}

impl ImageRequest {
    pub(crate) fn placed_icon(scale: u8) -> Self {
        Self { icon: true, pattern: false, placement_only: true, scale }
    }

    pub(crate) fn covers(mut self, other: Self) -> bool {
        let before = self;
        self.merge(other);
        self == before
    }

    pub(crate) fn merge(&mut self, other: Self) {
        self.placement_only &= other.placement_only;
        self.icon |= other.icon;
        self.pattern |= other.pattern;
        self.scale = self.scale.max(other.scale);
    }

    pub(crate) fn uses(self, kind: ImageType) -> bool {
        match kind {
            ImageType::Icon => self.icon,
            ImageType::Pattern => self.pattern,
        }
    }

    pub(crate) fn insert(self, image: &Arc<StyleImage>, icons: &mut ImageMap, patterns: &mut ImageMap) {
        if self.icon {
            icons.insert(image.id.clone(), Arc::clone(image));
        }
        if self.pattern {
            patterns.insert(image.id.clone(), Arc::clone(image));
        }
    }
}

pub(crate) type ImageDependencies = HashMap<String, ImageRequest>;

/// One wait for images, across the resolves it takes.
#[derive(Default)]
pub(crate) struct ImageWait {
    /// The update in which the wait found images missing and asked for them.
    asked: Option<u64>,
    sprites: super::provider::Wait,
}

impl ImageWait {
    pub(crate) fn retain(&mut self, wants: &ImageDependencies) {
        self.sprites.retain(wants);
    }
}

/// What a tile's image dependencies resolved to. A requested image absent
/// from both is missing.
pub(crate) struct ResolvedImages {
    pub(crate) icons: ImageMap,
    pub(crate) patterns: ImageMap,
}

pub struct ImageStore {
    /// Whether the sprite loaded: before, a missing image may still come
    /// with it.
    loaded: bool,
    images: ImageMap,
    sprites: Option<Box<super::provider::Sprites>>,
    pub(crate) frames: Arc<crate::image::ImageFrames>,
    changes: HashSet<String>,
    available_images: Arc<VecSet<String>>,
    /// The images asked for with `styleimagemissing`, which the app may add
    /// and the store asks it to remove once no tile uses them.
    requested: VecSet<String>,
    /// The bytes of the requested images the app added.
    requested_images_cache_size: usize,
    /// The update each image was last asked for in.
    asked: VecMap<String, u64>,
    /// The orchestrator's updates, counted.
    update: u64,
    /// Whether this update asked for an image.
    asked_this_update: bool,
    revision: u64,
    /// Monotonic version incremented only when images are added, updated,
    /// removed, or cleared (used by plugins to detect CPU image changes).
    images_version: u64,
    /// What the store reported since the last `take_events`: the images it
    /// asked the app for and the ones it asks the app to remove.
    events: Vec<RendererEvent>,
}

impl Default for ImageStore {
    fn default() -> Self {
        ImageStore {
            loaded: false,
            images: ImageMap::new(),
            sprites: None,
            changes: HashSet::default(),
            frames: Arc::default(),
            available_images: Arc::default(),
            requested: VecSet::new(),
            requested_images_cache_size: 0,
            asked: VecMap::new(),
            update: 0,
            asked_this_update: false,
            revision: 0,
            images_version: 0,
            events: Vec::new(),
        }
    }
}

impl ImageStore {
    /// What the store reported since the last call, oldest first.
    pub(crate) fn take_events(&mut self) -> Vec<RendererEvent> {
        std::mem::take(&mut self.events)
    }

    /// Changes whenever a resolve that waited could now give another answer.
    pub(crate) fn revision(&self) -> u64 {
        self.revision
    }

    /// Changes whenever a style image is added, updated, removed, or cleared.
    #[must_use]
    pub fn images_version(&self) -> u64 {
        self.images_version
    }

    pub(crate) fn sweep_sprites(&mut self) {
        if self.sprites.as_mut().is_some_and(|s| s.sweep()) {
            self.revision += 1;
        }
    }

    /// Images requested in the previous update now resolve as missing
    /// if the app did not add them.
    pub(crate) fn begin_update(&mut self) {
        self.update += 1;
        if std::mem::take(&mut self.asked_this_update) {
            self.revision += 1;
        }
    }

    pub(crate) fn set_frames(&mut self, frames: &Arc<crate::image::ImageFrames>) {
        self.frames = Arc::clone(frames);
    }

    pub(crate) fn clear_frames(&mut self) {
        self.frames = Arc::default();
    }

    pub(crate) fn set_loaded(&mut self, loaded: bool) {
        if self.loaded != loaded {
            self.loaded = loaded;
            self.revision += 1;
        }
    }

    pub(crate) fn is_loaded(&self) -> bool {
        self.loaded
    }

    pub(crate) fn dump_debug_logs(&self) {
        tracing::info!(target: log_target::GENERAL, "Images: loaded {}", self.is_loaded());
    }

    #[must_use]
    pub fn image(&self, id: &str) -> Option<&Arc<StyleImage>> {
        self.images.get(id).or_else(|| self.sprites.as_ref()?.image(id))
    }

    pub(crate) fn owns_sprite(&self, id: &str) -> bool {
        self.sprites.as_ref().is_some_and(|s| s.owns(id))
    }

    pub(crate) fn needs_sprite(&self, id: &str, scale: u8, new_demand: bool) -> bool {
        let Some(sprites) = &self.sprites else { return false };
        sprites.owns(id)
            && !self.images.contains_key(id)
            && (new_demand || !self.requested.contains(id))
            && sprites.needs(id, scale)
    }

    pub(crate) fn retryable_sprite(&self, id: &str) -> bool {
        !self.images.contains_key(id) && self.sprites.as_ref().is_some_and(|s| s.retryable(id))
    }

    pub(crate) fn reject_sprite(&mut self, id: &str) {
        if let Some(sprites) = &mut self.sprites {
            sprites.reject(id);
            Arc::make_mut(&mut self.available_images).remove(id);
            self.images_version += 1;
            self.revision += 1;
            self.changes.insert(id.to_owned());
        }
    }

    pub(crate) fn sprite_fonts(&self) -> impl Iterator<Item = &String> {
        self.sprites.iter().flat_map(|sprites| sprites.fonts.iter())
    }

    pub(crate) fn set_sprites(
        &mut self,
        sprites: &[mln_style::sprite::Sprite],
        registry: &crate::Registry,
    ) -> HashSet<String> {
        let mut changed = HashSet::default();
        let typed = sprites.iter().any(mln_style::sprite::Sprite::is_on_demand);
        if !typed && self.sprites.is_none() {
            return changed;
        }
        if let Some(previous) = self.sprites.take() {
            for id in previous.ids() {
                if !self.images.contains_key(id) {
                    Arc::make_mut(&mut self.available_images).remove(id);
                    changed.insert(id.clone());
                }
            }
        }
        if typed {
            self.sprites = Some(Box::new(super::provider::Sprites::new(sprites, registry)));
            changed.extend(self.requested.iter().cloned());
            self.requested = self.requested.iter().filter(|id| self.images.contains_key(*id)).cloned().collect();
        }
        self.revision += 1;
        self.images_version += 1;
        changed
    }

    pub(crate) fn has_sprite_providers(&self) -> bool {
        self.sprites.is_some()
    }

    /// Once every sprite has settled, report missing font ranges alongside
    /// those of ordinary labels so a recovered face re-lays out both.
    pub(crate) fn request_sprites(
        &mut self,
        wants: &ImageDependencies,
        wait: &mut ImageWait,
        resources: &mut crate::tile_store::layer_resources::LayerResourceStore,
        cx: &crate::tile_store::layer_resources::LoadCx<'_>,
        glyphs: &mut crate::text::glyph_store::GlyphStore,
        glyph_wait: &mut crate::text::glyph_store::GlyphWait,
    ) -> Option<crate::text::glyph_store::GlyphRanges> {
        let Some(sprites) = self.sprites.as_mut() else { return Some(VecSet::default()) };
        let mut batch = super::glyph::Batch::default();
        let waiting =
            sprites.request(wants, &self.images, &mut wait.sprites, resources, cx, |id, family, text, scale| {
                batch.add(id, family, text, scale, glyphs);
            });
        let failed = batch.resolve(glyphs, glyph_wait, cx, |id, scale, result| {
            let result = sprites.publish(&id, scale, result, None, None, false);
            if result.is_ok() {
                self.requested.remove(&id);
                Arc::make_mut(&mut self.available_images).insert(id.clone());
                self.images_version += 1;
                self.changes.insert(id);
            }
            self.revision += 1;
        })?;
        (!waiting).then_some(failed)
    }

    /// Tell the worker which scales its atlas answer satisfies. A failed
    /// upgrade may use the old pixels for this layout only.
    pub(crate) fn record_scales(
        &self,
        wants: &ImageDependencies,
        page: &mut crate::draw::dynamic_texture_atlas::ImagePage,
    ) -> bool {
        let Some(sprites) = &self.sprites else { return false };
        let mut failed = false;
        for (id, want) in wants {
            let Some(scale) = sprites.scale(id) else { continue };
            if self.images.contains_key(id) {
                continue;
            }
            failed |= scale < want.scale;
            for positions in [&mut page.icons, &mut page.patterns] {
                if let Some(position) = positions.get_mut(id) {
                    position.max_scale = scale.max(want.scale);
                }
            }
        }
        failed
    }

    pub(crate) fn producers(&self) -> Option<&HashSet<String>> {
        self.sprites.as_ref().map(|s| &s.render).filter(|set| !set.is_empty())
    }

    pub(crate) fn recipe(&self, id: &str) -> Option<&super::provider::Recipe> {
        if self.images.contains_key(id) {
            return None;
        }
        self.sprites.as_ref()?.recipe(id)
    }

    pub(crate) fn take_changes(&mut self) -> HashSet<String> {
        std::mem::take(&mut self.changes)
    }

    pub(crate) fn receive_sprite(&mut self, reply: super::provider::Reply) -> Option<()> {
        let id = reply.input.id.clone();
        let result = self.sprites.as_mut()?.receive(reply)?;
        self.revision += 1;
        if let Err(error) = result {
            tracing::warn!(target: log_target::STYLE, %id, error = %error, "Failed to draw sprite image");
            // Optional images use StyleImageMissing. A resource error would abort a still render.
            return None;
        }
        if self.images.contains_key(&id) {
            return None;
        }
        self.requested.remove(&id);
        self.images_version += 1;
        Arc::make_mut(&mut self.available_images).insert(id.clone());
        self.changes.insert(id);
        Some(())
    }

    pub(crate) fn available_images(&self) -> &Arc<VecSet<String>> {
        &self.available_images
    }

    pub(crate) fn add_image(&mut self, image: Arc<StyleImage>) {
        debug_assert!(!self.images.contains_key(&image.id));
        if let Some(sprites) = &mut self.sprites {
            sprites.cancel(&image.id);
        }
        if self.requested.contains(&image.id) {
            self.requested_images_cache_size += image.pixels().map_or(0, mln_style::bitmap::PremultipliedImage::bytes);
        }
        Arc::make_mut(&mut self.available_images).insert(image.id.clone());
        self.images.entry(image.id.clone()).or_insert(image);
        self.revision += 1;
        self.images_version += 1;
    }

    /// Replaces an image; true when the tiles that use it need a relayout:
    /// the update changed something a layout keeps of the image besides its
    /// pixels. Otherwise the atlas patches its bins.
    pub(crate) fn update_image(&mut self, image: Arc<StyleImage>) -> bool {
        let Some(old_image) = self.images.get(&image.id) else {
            debug_assert!(false);
            return false;
        };
        let size_changed = old_image.size() != image.size();
        let layout_changed = size_changed
            || old_image.sdf != image.sdf
            || old_image.pixel_ratio != image.pixel_ratio
            || old_image.stretch_x != image.stretch_x
            || old_image.stretch_y != image.stretch_y
            || old_image.content != image.content
            || old_image.text_fit_width != image.text_fit_width
            || old_image.text_fit_height != image.text_fit_height;
        if self.requested.contains(&image.id) {
            let old_bytes = old_image.pixels().map_or(0, mln_style::bitmap::PremultipliedImage::bytes);
            let new_bytes = image.pixels().map_or(0, mln_style::bitmap::PremultipliedImage::bytes);
            self.requested_images_cache_size = self.requested_images_cache_size - old_bytes + new_bytes;
        }
        self.images.insert(image.id.clone(), image);
        self.revision += 1;
        self.images_version += 1;
        layout_changed
    }

    pub(crate) fn remove_image(&mut self, id: &str) {
        let Some(image) = self.images.remove(id) else {
            debug_assert!(false);
            return;
        };
        if self.requested.remove(id) {
            self.requested_images_cache_size -= image.pixels().map_or(0, mln_style::bitmap::PremultipliedImage::bytes);
        }
        if self.image(id).is_none() {
            Arc::make_mut(&mut self.available_images).remove(id);
        }
        self.revision += 1;
        self.images_version += 1;
    }

    /// The images of `wants`, once each is there or known missing. Until
    /// then `None`: before the sprite loads, a missing image may still come
    /// with it; after, the store asks for it and waits an update for the app
    /// to add it.
    pub(crate) fn resolve(&mut self, wants: &ImageDependencies, wait: &mut ImageWait) -> Option<ResolvedImages> {
        let mut missing: Vec<&String> = wants.keys().filter(|id| self.image(id).is_none()).collect();
        if !missing.is_empty() {
            if !self.loaded {
                return None;
            }
            match wait.asked {
                // The app had its update to add them.
                Some(asked) if asked < self.update => {}
                Some(_) => return None,
                None => {
                    missing.sort_unstable();
                    for id in missing {
                        self.requested.insert(id.clone());
                        // Once per update, however many tiles miss it.
                        if self.asked.insert(id.clone(), self.update) != Some(self.update) {
                            self.events.push(RendererEvent::StyleImageMissing(id.clone()));
                        }
                    }
                    wait.asked = Some(self.update);
                    self.asked_this_update = true;
                    return None;
                }
            }
        }

        let mut resolved = ResolvedImages { icons: ImageMap::new(), patterns: ImageMap::new() };
        for (id, kind) in wants {
            if let Some(image) = self.image(id) {
                kind.insert(image, &mut resolved.icons, &mut resolved.patterns);
            }
        }
        Some(resolved)
    }

    /// Asks the app to remove the requested images that it added and that
    /// no tile uses: none of `used`.
    pub(crate) fn reduce_memory_use(&mut self, used: &HashSet<String>) {
        if let Some(sprites) = &mut self.sprites {
            sprites.evict(used, |id| {
                if self.images.contains_key(id) {
                    return;
                }
                self.asked.remove(id);
                self.requested.remove(id);
                if Arc::make_mut(&mut self.available_images).remove(id) {
                    self.revision += 1;
                    self.images_version += 1;
                }
            });
        }
        let unused: Vec<String> =
            self.requested.iter().filter(|id| self.images.contains_key(*id) && !used.contains(*id)).cloned().collect();
        if !unused.is_empty() {
            self.events.push(RendererEvent::UnusedStyleImages(unused));
        }
    }

    /// Whether the requested images the app added take more than
    /// `DEFAULT_ON_DEMAND_IMAGES_CACHE_SIZE` bytes, so that
    /// `reduce_memory_use` should run.
    pub(crate) fn exceeds_cache_size_limit(&self) -> bool {
        self.requested_images_cache_size + self.sprites.as_ref().map_or(0, |s| s.bytes)
            > DEFAULT_ON_DEMAND_IMAGES_CACHE_SIZE
    }

    pub(crate) fn clear(&mut self) {
        self.images.clear();
        self.sprites = None;
        self.changes.clear();
        self.frames = Arc::default();
        self.available_images = Arc::default();
        self.requested.clear();
        self.requested_images_cache_size = 0;
        self.asked.clear();
        self.loaded = false;
        self.revision += 1;
        self.images_version += 1;
    }
}

#[cfg(test)]
#[path = "image_store_test.rs"]
mod tests;
