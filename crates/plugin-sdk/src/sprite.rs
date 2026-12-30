//! On-demand images shared by all uses of a style image name.

use crate::{DepthMode, DrawGroup, DrawOptions, Error, Mesh, Resources, Result, StyleImageInfo};

/// One named asset on a worker. The host handles URL expansion and fetching.
pub struct SpriteRequest<'a> {
    pub name: &'a str,
    /// Asset options as JSON, excluding the URL.
    pub options: &'a str,
    pub data: Option<&'a [u8]>,
    /// Requested physical pixels per logical pixel. A provider can cap this.
    pub density: f32,
}

/// Physical dimensions divided by the actual pixel ratio must give the
/// same logical size at every density. SDFs store distance in alpha.
pub enum PreparedSprite {
    /// Top-first premultiplied RGBA8.
    Pixels { info: StyleImageInfo, rgba: Vec<u8> },
    /// Portable input to `create_instance`, also used after device loss.
    Render { info: StyleImageInfo, recipe: Vec<u8> },
}

pub trait SpritePlugin: Send + Sync + 'static {
    /// Unique type of a collection in the style's sprite array.
    fn name(&self) -> &str;

    /// May run concurrently, including in a separate Web Worker instance.
    fn prepare(&self, request: SpriteRequest<'_>) -> Result<PreparedSprite>;

    /// Called on the renderer only for a Render result.
    fn create_instance(&self, _info: StyleImageInfo, _recipe: &[u8]) -> Result<Box<dyn SpriteInstance>> {
        Err(Error::unsupported("this provider only returns pixels"))
    }
}

/// One rendition on one renderer. A successful call supplies a complete
/// image. Without a repaint request it remains still.
pub trait SpriteInstance: 'static {
    fn render(&mut self, cx: &mut SpriteRenderCx<'_>) -> Result<()>;
}

/// One image-local frame. Draws use +Y up in clip space and blend over transparent black in order.
/// Use local UVs for effects since the backing texture's origin is unspecified.
pub struct SpriteRenderCx<'a> {
    time: Option<i64>,
    resources: Resources<'a>,
    group: DrawGroup<'a>,
    drew: bool,
    pixels: Option<Vec<u8>>,
    delay: Option<u64>,
}

impl<'a> SpriteRenderCx<'a> {
    #[doc(hidden)]
    #[must_use]
    pub fn new(time: Option<i64>, resources: Resources<'a>, group: DrawGroup<'a>) -> Self {
        Self { time, resources, group, drew: false, pixels: None, delay: None }
    }

    #[must_use]
    pub fn time_point_ns(&self) -> Option<i64> {
        self.time
    }

    pub fn resources(&mut self) -> &mut Resources<'a> {
        &mut self.resources
    }

    pub fn draw(&mut self, mesh: &Mesh, blocks: &[&[u8]]) -> Result<()> {
        if self.pixels.is_some() {
            return Err(Error::invalid_argument("a sprite frame already has pixels"));
        }
        self.group.push(mesh, DrawOptions { depth: DepthMode::Off, ..DrawOptions::default() }, blocks)?;
        self.drew = true;
        Ok(())
    }

    /// Supply one complete top-first premultiplied RGBA8 frame.
    pub fn write_pixels(&mut self, rgba: &[u8]) -> Result<()> {
        if self.drew || self.pixels.is_some() {
            return Err(Error::invalid_argument("a sprite frame already has output"));
        }
        self.pixels = Some(rgba.to_vec());
        Ok(())
    }

    pub fn request_repaint(&mut self) {
        self.request_repaint_after_ns(0);
    }

    /// Wake after this delay from the frame time, while in use in continuous mode.
    pub fn request_repaint_after_ns(&mut self, delay_ns: u64) {
        self.delay = Some(self.delay.map_or(delay_ns, |old| old.min(delay_ns)));
    }

    #[doc(hidden)]
    pub fn finish(self) -> Result<(Option<Vec<u8>>, Option<u64>)> {
        if !self.drew && self.pixels.is_none() {
            return Err(Error::invalid_argument("empty sprite frame"));
        }
        Ok((self.pixels, self.delay))
    }
}
