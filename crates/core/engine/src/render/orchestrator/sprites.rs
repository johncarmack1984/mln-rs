//! The renderer owns plugin instances and their last complete picture.
//! Draw after the layer preparation that may repeat for MSAA fallback.

use std::sync::Arc;
use std::time::Duration;

use mln_gfx::gpu::{Gpu, TextureFormat};
use mln_plugin::StyleImageInfo;
use mln_style::bitmap::PremultipliedImage;
use mln_style::hash::{HashMap, HashSet};
use mln_style::image::StyleImage;
use mln_style::time::{Instant, instant_to_ns};

use super::RenderOrchestrator;
use crate::draw::dynamic_texture_atlas::SpriteFrame;
use crate::draw::store::TextureKey;
use crate::draw::{Group, Resources, Target};
use crate::image::image_store::ImageDependencies;
use crate::image::provider::Recipe;
use crate::layer::render_layer::RenderLayer;
use crate::log_target;
use crate::plugin::host::{SpriteRenderer, SpriteResult};
use crate::render::events::Repaint;
use crate::render::paint_parameters::PaintParameters;

#[derive(Default)]
pub(super) struct Frames {
    entries: HashMap<String, Producer>,
    pub(super) active: HashSet<String>,
    wants: ImageDependencies,
}

struct Producer {
    registration: Arc<StyleImage>,
    instance: Option<Box<dyn SpriteRenderer>>,
    group: Group,
    picture: Option<SpriteFrame>,
    sample: Option<TextureKey>,
    next: Repaint,
}

impl Producer {
    fn new(image: &Arc<StyleImage>) -> Self {
        Self {
            registration: Arc::clone(image),
            instance: None,
            group: Group::default(),
            picture: None,
            sample: None,
            next: Repaint::Now,
        }
    }
    fn due(&self, time: Option<Instant>) -> bool {
        match self.next {
            Repaint::Idle => false,
            Repaint::Now => true,
            Repaint::At(at) => time.is_none_or(|t| t >= at),
        }
    }

    fn render(
        &mut self,
        gpu: &mut dyn Gpu,
        parameters: &mut PaintParameters<'_>,
        recipe: &Recipe,
        time: Option<Instant>,
    ) -> Result<(), String> {
        let image = &self.registration;
        let size = image.size();
        let info =
            StyleImageInfo { width: size.width, height: size.height, pixel_ratio: image.pixel_ratio, sdf: image.sdf };
        self.group.clear();
        let SpriteResult { pixels, delay } = crate::exec::panic::catch(|| {
            let instance = match &mut self.instance {
                Some(instance) => instance,
                slot @ None => slot.insert(recipe.plugin.create(info, &recipe.bytes)?),
            };
            let mut res = Resources::new(gpu, parameters.context);
            instance.render(time.map(instant_to_ns), &mut res, &mut self.group)
        })?
        .map_err(mln_plugin::Error::into_message)?;
        self.group.finish(gpu, parameters.context, None, []);
        if pixels.is_some() == self.group.draws() {
            return Err("expected either sprite pixels or draws".into());
        }
        if let Some(bytes) = pixels {
            if bytes.len() != size.width as usize * size.height as usize * 4 {
                return Err("invalid sprite frame length".into());
            }
            self.picture = Some(SpriteFrame::Pixels(PremultipliedImage::from_vec(size, bytes)));
        } else {
            self.group.upload(gpu, parameters.context, None);
            let target = match self.picture.take() {
                Some(SpriteFrame::Target(target)) => target,
                _ => Target::with_format(
                    parameters.context,
                    crate::draw::texture2d::texture_size(size),
                    TextureFormat::Rgba8Unorm,
                    mln_gfx::Rgba::TRANSPARENT,
                ),
            };
            target.render(gpu, parameters, |gpu, params| self.group.render(gpu, params));
            self.picture = Some(SpriteFrame::Target(target));
        }
        self.next = match delay {
            None => Repaint::Idle,
            Some(0) => Repaint::Now,
            Some(ns) => time.and_then(|t| t.checked_add(Duration::from_nanos(ns))).map_or(Repaint::Now, Repaint::At),
        };
        Ok(())
    }
}

fn layer_is_active(layer: &dyn RenderLayer) -> bool {
    layer.is_renderable() && !layer.base().passes.is_empty() && layer.found().is_none_or(|found| !found.is_empty())
}

impl RenderOrchestrator {
    fn collect_layer_image_dependencies(&mut self) {
        self.sprites.wants.clear();
        for layer in &self.layers {
            if !layer_is_active(layer.as_ref()) {
                continue;
            }
            for (name, &want) in &layer.base().image_dependencies {
                self.sprites.wants.entry(name.clone()).and_modify(|existing| existing.merge(want)).or_insert(want);
            }
        }
    }

    pub(crate) fn begin_sprites(&mut self, context: &crate::draw::context::Context, time: Option<Instant>) {
        self.prune_sprites();
        let images = self.tile_store.images();
        let Some(producers) = images.producers() else {
            if !self.sprites.entries.is_empty() {
                self.sprites.entries.clear();
            }
            if !self.sprites.active.is_empty() {
                self.sprites.active.clear();
            }
            return;
        };
        let Frames { entries, active, .. } = &mut self.sprites;
        let mut redraw = false;
        for layer in &self.layers {
            if !layer_is_active(layer.as_ref()) {
                continue;
            }
            for (name, want) in &layer.base().image_dependencies {
                if want.pattern && producers.contains(name) {
                    redraw |= entries.get(name).is_none_or(|p| p.due(time));
                    active.insert(name.clone());
                }
            }
        }
        // A cached drape may skip preparation entirely. Its standalone
        // textures must be refreshed before deciding to reuse it.
        for name in context.live_style_textures() {
            if producers.contains(name)
                && entries.get(name).is_none_or(|p| p.due(time))
                && let Some(texture) = images.image(name).and_then(|image| context.sprite_sample(image))
                && self.terrain.drapes().uses_texture(context, &texture)
            {
                redraw = true;
            }
        }
        for source in self.render_sources.iter().flatten().filter(|s| s.is_enabled()) {
            let Some(tiles) = source.tiles().and_then(|key| self.tile_store.source(key)) else { continue };
            for tile in tiles.rendered() {
                let Some(geometry) = tile.tile.contents().and_then(|c| c.geometry()) else { continue };
                for (id, want) in &geometry.deps.images {
                    if want.placement_only || !producers.contains(id) {
                        continue;
                    }
                    active.insert(id.clone());
                    if want.pattern && entries.get(id).is_none_or(|e| e.due(time)) {
                        redraw = true;
                    }
                }
            }
        }
        if redraw {
            self.terrain.redraw_drapes();
        }
    }

    pub(crate) fn waiting_for_sprites(&self) -> bool {
        self.tile_store.waiting_for_layer_images()
    }

    pub(crate) fn draw_sprites(
        &mut self,
        gpu: &mut dyn Gpu,
        parameters: &mut PaintParameters<'_>,
        time: Option<Instant>,
    ) -> (Repaint, bool) {
        if !self.tile_store.images().has_sprite_providers() {
            return (Repaint::Idle, false);
        }
        let scale = crate::text::glyph::raster_scale_bucket(parameters.pixel_ratio);
        self.collect_layer_image_dependencies();
        let mut invalidate = self.tile_store.request_layer_images(&mut self.sprites.wants, scale);
        let Some(producers) = self.tile_store.images().producers() else { return (Repaint::Idle, invalidate) };
        let mut repaint = Repaint::Idle;
        let mut active = std::mem::take(&mut self.sprites.active);
        for id in parameters.context.live_style_textures() {
            if !producers.contains(id) || active.contains(id) {
                continue;
            }
            let Some(texture) =
                self.tile_store.images().image(id).and_then(|image| parameters.context.sprite_sample(image))
            else {
                continue;
            };
            if self
                .layers
                .iter()
                .filter_map(|layer| layer.frame_draws())
                .any(|draws| draws.uses_texture(parameters.context, &texture))
                || self.terrain.drapes().uses_texture(parameters.context, &texture)
            {
                active.insert(id.clone());
            }
        }
        for id in active.drain() {
            let Some(image) = self.tile_store.images().image(&id).cloned() else { continue };
            let sample = parameters.context.sprite_sample(&image);
            let Some(recipe) = self.tile_store.images().recipe(&id) else { continue };
            let producer = self.sprites.entries.entry(id.clone()).or_insert_with(|| Producer::new(&image));
            let mut changed = producer.due(time);
            if changed && let Err(error) = producer.render(gpu, parameters, recipe, time) {
                tracing::warn!(target:log_target::RENDER,%id,%error,"Sprite render failed");
                producer.next = Repaint::Idle;
                changed = false;
                if producer.picture.is_none() {
                    self.tile_store.images_mut().reject_sprite(&id);
                    invalidate = true;
                    continue;
                }
            }
            repaint = repaint.merge(producer.next);
            let Some(picture) = &producer.picture else { continue };
            if let Err(error) =
                self.tile_store.atlas().publish_sprite(gpu, parameters.context, &image, picture, changed)
            {
                parameters.context.fail(format!("Publishing sprite {id} failed: {error}"));
            }
            if let Some(texture) = sample
                && (changed || producer.sample != Some(texture.key()))
            {
                if let Err(error) = picture.write(gpu, parameters.context, &texture, &[]) {
                    parameters.context.fail(format!("Updating sprite {id} failed: {error}"));
                }
                producer.sample = Some(texture.key());
            }
        }
        self.sprites.active = active;
        (repaint, invalidate)
    }

    pub(super) fn prune_sprites(&mut self) {
        let images = self.tile_store.images();
        self.sprites
            .entries
            .retain(|name, p| images.image(name).is_some_and(|image| Arc::ptr_eq(image, &p.registration)));
    }

    pub(crate) fn invalidate_sprites(&mut self) {
        for producer in self.sprites.entries.values_mut() {
            producer.next = Repaint::Now;
        }
    }
}
