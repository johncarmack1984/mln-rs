//! One resolution per image name. Layouts own preparations while they wait.
//! The store retains completed renditions independently of their consumers.

use std::sync::{Arc, Weak};

use mln_plugin::{PreparedSprite, SpriteRequest, StyleImageInfo};
use mln_style::bitmap::PremultipliedImage;
use mln_style::error::Error;
use mln_style::hash::{HashMap, HashSet};
use mln_style::image::{StyleImage, StyleImageSource};
use mln_style::size::Size;
use mln_style::sprite::{Sprite, SpriteAsset, SpriteSource};

use crate::image::image_store::{ImageDependencies, ImageMap};
use crate::plugin::host::SpriteProvider;
use crate::storage::resource::encode_component;
use crate::tile_store::layer_resources::{LayerResourceStore, LoadCx};
use crate::{Registry, log_target};

pub(crate) const MAX_INPUT_BYTES: usize = 4 * 1024 * 1024;

mod plugin {
    use super::{Arc, Registry, SpriteProvider};
    pub(super) fn write(plugin: &Arc<dyn SpriteProvider>, w: &mut mln_wire::Writer<'_>) {
        mln_wire::write_str(w, plugin.name());
    }
    pub(super) fn read(r: &mut mln_wire::Reader<'_>) -> Option<Arc<dyn SpriteProvider>> {
        let name = mln_wire::read_str(r)?;
        r.context::<Registry>()?.sprite_type(name)
    }
}

#[derive(Clone, mln_wire::Wire)]
pub(crate) struct Prepare {
    #[wire(with = "plugin")]
    plugin: Arc<dyn SpriteProvider>,
    pub(crate) id: String,
    options: String,
    scale: u8,
    pub(crate) file: bool,
    #[wire(with = "mln_wire::payload::shared_bytes::option")]
    pub(crate) data: Option<Arc<Vec<u8>>>,
}

impl Prepare {
    pub(crate) fn with_data(&self, data: &Arc<Vec<u8>>) -> Self {
        Self { data: self.file.then(|| Arc::clone(data)), ..self.clone() }
    }

    pub(crate) fn run(&self) -> Result<Output, Error> {
        let request = SpriteRequest {
            name: split(&self.id).1,
            options: &self.options,
            data: self.data.as_ref().map(|d| d.as_slice()),
            density: self.scale.into(),
        };
        let prepared = crate::exec::panic::catch(|| self.plugin.prepare(request))
            .map_err(Error::failed)?
            .map_err(|e| Error::failed(e.message))?;
        Ok(match prepared {
            PreparedSprite::Pixels { info, rgba } => Output::new(info, rgba, false),
            PreparedSprite::Render { info, recipe } => Output::new(info, recipe, true),
        })
    }
}

#[derive(mln_wire::Wire)]
pub(crate) struct Output {
    width: u32,
    height: u32,
    ratio: f32,
    sdf: bool,
    render: bool,
    #[wire(with = "mln_wire::payload::bytes")]
    bytes: Vec<u8>,
}

impl Output {
    fn new(info: StyleImageInfo, bytes: Vec<u8>, render: bool) -> Self {
        Self { width: info.width, height: info.height, ratio: info.pixel_ratio, sdf: info.sdf, render, bytes }
    }
    pub(super) fn pixels(info: StyleImageInfo, bytes: Vec<u8>) -> Self {
        Self::new(info, bytes, false)
    }

    fn register(self, id: &str, old: Option<&StyleImage>) -> Result<(StyleImage, Option<Vec<u8>>), Error> {
        let Self { width, height, ratio, sdf, render, bytes } = self;
        let size = Size::new(width, height);
        if size.is_empty()
            || width > 4096
            || height > 4096
            || bytes.len() > 64 * 1024 * 1024
            || !ratio.is_finite()
            || ratio <= 0.
            || !(width.max(height) as f32 / ratio).is_finite()
        {
            return Err(Error::invalid_argument("invalid sprite dimensions or payload"));
        }
        if let Some(old) = old {
            let same = |a: u32, b: u32| (a as f32 / ratio - b as f32 / old.pixel_ratio).abs() < 0.001;
            if old.sdf != sdf || !same(width, old.size().width) || !same(height, old.size().height) {
                return Err(Error::invalid_argument("sprite changed its logical dimensions or paint mode"));
            }
        }
        let (source, recipe) = if render {
            (StyleImageSource::Dynamic(size), Some(bytes))
        } else {
            if bytes.len() != width as usize * height as usize * 4 {
                return Err(Error::invalid_argument("invalid sprite pixel length"));
            }
            (PremultipliedImage::from_vec(size, bytes).into(), None)
        };
        let image = StyleImage::new(id.to_owned(), source, ratio, sdf, Vec::new(), Vec::new(), None, None, None)?;
        Ok((image, recipe))
    }
}

pub(crate) struct Reply {
    pub(crate) input: Arc<Prepare>,
    pub(crate) data: Option<Arc<Vec<u8>>>,
    pub(crate) result: Result<Output, Error>,
    pub(crate) retry: bool,
}

pub(crate) struct Recipe {
    pub(crate) plugin: Arc<dyn SpriteProvider>,
    pub(crate) bytes: Vec<u8>,
}

#[derive(Default)]
struct Entry {
    image: Option<Arc<StyleImage>>,
    recipe: Option<Recipe>,
    data: Option<Arc<Vec<u8>>>,
    scale: u8,
    failure: Option<(u8, u64)>,
    pending: Weak<Prepare>,
}

impl Entry {
    fn bytes(&self) -> usize {
        self.data.as_ref().map_or(0, |d| d.len())
            + self.recipe.as_ref().map_or(0, |r| r.bytes.len())
            + self.image.as_ref().map_or(0, |i| i.size().width as usize * i.size().height as usize * 4)
    }
}

#[derive(Default)]
pub(super) struct Sprites {
    collections: HashMap<String, Sprite>,
    plugins: HashMap<String, Arc<dyn SpriteProvider>>,
    pending: Vec<Weak<Prepare>>,
    entries: HashMap<String, Entry>,
    pub(super) fonts: HashSet<String>,
    pub(super) render: HashSet<String>,
    pub(super) bytes: usize,
    failures: u64,
}

#[derive(Default)]
pub(super) struct Wait {
    since: Option<u64>,
    held: Vec<Arc<Prepare>>,
}

impl Wait {
    pub(super) fn retain(&mut self, wants: &ImageDependencies) {
        self.held.retain(|input| wants.contains_key(&input.id));
    }
}

fn split(id: &str) -> (&str, &str) {
    id.split_once(':').unwrap_or(("default", id))
}

fn template(url: &str, name: &str) -> Option<SpriteAsset> {
    if url.is_empty()
        || name.is_empty()
        || name.split(['/', '\\']).any(|part| matches!(part, "." | ".."))
        || name.contains('\0')
        || (name.contains(['/', '\\']) && crate::layer::layer_resource::reads_local_files(url))
    {
        return None;
    }
    Some(SpriteAsset { url: Some(url.replace("{name}", &encode_component(name))), options: "{}".to_owned() })
}

impl Sprites {
    pub(super) fn new(sprites: &[Sprite], registry: &Registry) -> Self {
        let mut store = Self::default();
        for sprite in sprites {
            match sprite.source() {
                SpriteSource::Font { family, .. } => {
                    store.fonts.insert(family.clone());
                }
                SpriteSource::Plugin { kind, .. } => {
                    let Some(provider) = registry.sprite_type(kind) else {
                        tracing::warn!(target:log_target::STYLE,kind,"Unknown sprite type");
                        continue;
                    };
                    store.plugins.insert(kind.clone(), provider);
                }
                SpriteSource::Sheet(_) => continue,
            }
            store.collections.insert(sprite.id.clone(), sprite.clone());
        }
        store
    }
    pub(super) fn sweep(&mut self) -> bool {
        let previous = self.pending.len();
        self.pending.retain(|input| {
            input.upgrade().is_some_and(|p| self.entries.get(&p.id).is_some_and(|entry| entry.pending.ptr_eq(input)))
        });
        previous >= 64 && self.pending.len() < previous
    }

    pub(super) fn needs(&self, id: &str, scale: u8) -> bool {
        self.entries.get(id).is_none_or(|e| e.image.is_none() || (e.scale < scale && e.failure.is_none()))
    }

    pub(super) fn retryable(&self, id: &str) -> bool {
        self.entries.get(id).and_then(|entry| entry.failure).is_some_and(|(_, revision)| revision != u64::MAX)
    }

    pub(super) fn owns(&self, id: &str) -> bool {
        self.collections.contains_key(split(id).0)
    }

    pub(super) fn cancel(&mut self, id: &str) {
        if let Some(entry) = self.entries.get_mut(id) {
            entry.pending = Weak::new();
        }
    }

    pub(super) fn reject(&mut self, id: &str) {
        if let Some(entry) = self.entries.get_mut(id) {
            self.bytes -= entry.bytes();
            *entry = Entry { failure: Some((1, u64::MAX)), ..Entry::default() };
            self.render.remove(id);
        }
    }

    pub(super) fn ids(&self) -> impl Iterator<Item = &String> {
        self.entries.keys()
    }
    pub(super) fn image(&self, id: &str) -> Option<&Arc<StyleImage>> {
        self.entries.get(id)?.image.as_ref()
    }
    pub(super) fn scale(&self, id: &str) -> Option<u8> {
        self.entries.get(id).map(|e| e.scale)
    }
    pub(super) fn recipe(&self, id: &str) -> Option<&Recipe> {
        self.entries.get(id)?.recipe.as_ref()
    }

    pub(super) fn request(
        &mut self,
        wants: &ImageDependencies,
        images: &ImageMap,
        wait: &mut Wait,
        resources: &mut LayerResourceStore,
        cx: &LoadCx<'_>,
        mut glyph: impl FnMut(&str, &str, &str, u8),
    ) -> bool {
        let since = *wait.since.get_or_insert(self.failures);
        let mut held = Vec::new();
        let mut deferred = false;
        for (id, want) in wants {
            if images.contains_key(id) {
                continue;
            }
            if let Some(entry) = self.entries.get(id) {
                if entry.scale >= want.scale || entry.failure.is_some_and(|(at, rev)| want.scale >= at && rev > since) {
                    continue;
                }
                if let Some(input) = entry.pending.upgrade() {
                    held.push(input);
                    continue;
                }
            }
            let (prefix, name) = split(id);
            let Some(collection) = self.collections.get(prefix) else { continue };
            match collection.source() {
                SpriteSource::Font { family, assets } => {
                    let text = match assets {
                        Some(assets) => assets.get(name).map(String::as_str),
                        None => SpriteSource::is_valid_font_text(name).then_some(name),
                    };
                    if let Some(text) = text {
                        glyph(id, family, text, want.scale);
                    }
                }
                SpriteSource::Plugin { kind, template: url_template, assets } => {
                    let Some(asset) = assets.get(name).cloned().or_else(|| {
                        let url = url_template.as_deref()?;
                        template(url, name)
                    }) else {
                        continue;
                    };
                    // Keep the queue bounded across tiles. Completion or cancellation
                    // releases capacity and wakes layouts still waiting for a slot.
                    if self.pending.len() >= 64 {
                        deferred = true;
                        continue;
                    }
                    let Some(plugin) = self.plugins.get(kind).cloned() else { continue };
                    if asset.options.len() > MAX_INPUT_BYTES || id.len() > MAX_INPUT_BYTES {
                        self.entry(id).failure = Some((want.scale, u64::MAX));
                        continue;
                    }
                    let entry = self.entry(id);
                    let input = Arc::new(Prepare {
                        plugin,
                        id: id.clone(),
                        options: asset.options,
                        scale: want.scale,
                        file: asset.url.is_some(),
                        data: entry.data.clone(),
                    });
                    if resources.prepare_sprite(&input, asset.url.as_deref(), cx) {
                        entry.pending = Arc::downgrade(&input);
                        self.pending.push(Arc::downgrade(&input));
                        held.push(input);
                    } else {
                        entry.failure = Some((want.scale, u64::MAX));
                    }
                }
                SpriteSource::Sheet(_) => {}
            }
        }
        wait.held = held;
        deferred || !wait.held.is_empty()
    }

    fn entry(&mut self, id: &str) -> &mut Entry {
        self.entries.entry(id.to_owned()).or_insert_with(|| {
            self.bytes += id.len() + size_of::<Entry>();
            Entry::default()
        })
    }

    pub(super) fn receive(&mut self, reply: Reply) -> Option<Result<(), Error>> {
        let Reply { input, result, retry, data } = reply;
        let entry = self.entries.get_mut(&input.id)?;
        if !entry.pending.ptr_eq(&Arc::downgrade(&input)) {
            return None;
        }
        entry.pending = Weak::new();
        Some(self.publish(&input.id, input.scale, result, Some(&input.plugin), data, retry))
    }

    pub(super) fn publish(
        &mut self,
        id: &str,
        scale: u8,
        result: Result<Output, Error>,
        plugin: Option<&Arc<dyn SpriteProvider>>,
        data: Option<Arc<Vec<u8>>>,
        retry: bool,
    ) -> Result<(), Error> {
        let entry = self.entry(id);
        let result = result.and_then(|o| o.register(id, entry.image.as_deref()));
        match result {
            Ok((image, recipe)) => {
                let old = entry.bytes();
                entry.scale = if image.sdf { u8::MAX } else { scale };
                entry.data = if image.sdf { None } else { data };
                entry.recipe = recipe.zip(plugin).map(|(bytes, plugin)| Recipe { plugin: Arc::clone(plugin), bytes });
                entry.image = Some(Arc::new(image));
                entry.failure = None;
                let new = entry.bytes();
                self.bytes = self.bytes - old + new;
                if plugin.is_some() && self.recipe(id).is_some() {
                    self.render.insert(id.to_owned());
                } else {
                    self.render.remove(id);
                }
                Ok(())
            }
            Err(error) => {
                self.failures += 1;
                let revision = if retry { self.failures } else { u64::MAX };
                self.entry(id).failure = Some((scale, revision));
                Err(error)
            }
        }
    }
    pub(super) fn evict(&mut self, used: &HashSet<String>, mut removed: impl FnMut(&str)) {
        self.entries.retain(|id, entry| {
            if used.contains(id) || entry.pending.strong_count() > 0 {
                return true;
            }
            self.bytes -= entry.bytes() + id.len() + size_of::<Entry>();
            self.render.remove(id);
            removed(id);
            false
        });
    }
}
