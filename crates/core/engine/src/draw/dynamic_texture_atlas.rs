// The atlas of the glyphs and images the tiles' layouts draw, owned by the
// render thread. A tile's dependencies are packed into one glyph page and one
// image page; the tile holds `AtlasLease`s on the bins it was given until
// its layout goes, and dropping a lease queues its bins for the atlas to free
// the next time it packs or uploads.

use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender, channel};

use mln_gfx::gpu::Gpu;
use mln_gfx::types::TexturePixelType;
use mln_style::bitmap::PremultipliedImage;
use mln_style::collections::VecSet;
use mln_style::geometry::Point;
use mln_style::hash::{HashMap, RandomState};
use mln_style::image::{StyleImage, StyleImageSource};
use mln_style::size::Size;

#[cfg(test)]
use super::dynamic_texture::QueuedPixels;
use super::dynamic_texture::{DynamicTexture, DynamicTextureBinId, TextureHandle};
use crate::draw::context::Context;
use crate::draw::store::Texture;
use crate::image::image_store::{ImageDependencies, ImageMap, ImageType};
use crate::image::{ImageFrame, ImageFrames};
use crate::log_target;
use crate::text::atlas::{ImagePosition, ImagePositions, RectU16};
use crate::text::glyph::{ColorGlyphMap, Glyph, GlyphID, GlyphMap, GlyphPosition, GlyphPositions};

/// A renderer's private picture, shared by atlas and standalone consumers.
pub(crate) enum SpriteFrame {
    Pixels(PremultipliedImage),
    Target(crate::draw::Target),
}

impl SpriteFrame {
    pub(crate) fn write(
        &self,
        gpu: &mut dyn Gpu,
        context: &mut Context,
        texture: &Texture,
        bins: &[(RectU16, ImageType)],
    ) -> Result<(), mln_gfx::gpu::GpuError> {
        use mln_gfx::gpu::{CopySource, GpuError, TextureCopy, TextureRegion};
        match self {
            Self::Pixels(pixels) => {
                if bins.is_empty() {
                    context.upload_texture_data(
                        gpu,
                        texture,
                        &pixels.data,
                        crate::draw::texture2d::texture_size(pixels.size),
                    )
                } else {
                    for &(rect, kind) in bins {
                        let padded = padded_image(pixels, rect, kind);
                        context.upload_texture_region(
                            gpu,
                            texture,
                            &padded.data,
                            crate::draw::texture2d::texture_size(padded.size),
                            rect.x.into(),
                            rect.y.into(),
                        )?;
                    }
                    Ok(())
                }
            }
            Self::Target(target) => {
                let src = context.gpu_texture(target.texture()).ok_or_else(|| GpuError::unknown_id("sprite target"))?;
                let dest = context.gpu_texture(texture).ok_or_else(|| GpuError::unknown_id("sprite destination"))?;
                let region = TextureRegion::whole(
                    context.texture(target.texture()).ok_or_else(|| GpuError::unknown_id("sprite target"))?.size(),
                );
                let mut copies = Vec::new();
                if bins.is_empty() {
                    copies.push(TextureCopy { source: region, x: 0, y: 0 });
                }
                for &(rect, kind) in bins {
                    super::dynamic_texture::copy_regions(
                        &mut copies,
                        rect,
                        &region,
                        PADDING,
                        kind == ImageType::Pattern,
                    );
                }
                gpu.copy_texture(dest.id(), CopySource::Texture(src.id()), &copies)
            }
        }
    }
}

const EXTRA_PADDING: u16 = 1;
const PADDING: u16 = ImagePosition::PADDING + EXTRA_PADDING;
const START_SIZE: Size = Size { width: 512, height: 512 };
/// The largest power of two that a bin's 16-bit coordinates can cover.
const MAX_SIDE: u32 = 32_768;
const DUMMY_SIZE: Size = Size { width: 1, height: 1 };
/// The bin of a 1×1 page: the first of its page.
const DUMMY_BIN: DynamicTextureBinId = DynamicTextureBinId::first();

/// The size of `image`'s bin, with the padding around it.
fn padded_size(image: &StyleImage) -> Size {
    let padding = 2 * u32::from(PADDING);
    Size::new(image.size().width.saturating_add(padding), image.size().height.saturating_add(padding))
}

/// The size of `glyph`'s bin, with the padding around it.
fn glyph_padded_size(glyph: &Glyph) -> Size {
    let padding = 2 * u32::from(PADDING);
    let size = glyph.bitmap.size();
    Size::new(size.width.saturating_add(padding), size.height.saturating_add(padding))
}

fn rect_without_extra_padding(rect: RectU16) -> RectU16 {
    RectU16 {
        x: rect.x + EXTRA_PADDING,
        y: rect.y + EXTRA_PADDING,
        w: rect.w - 2 * EXTRA_PADDING,
        h: rect.h - 2 * EXTRA_PADDING,
    }
}

/// `image` placed in a bin of `bin`'s size. A pattern also gets a pixel of
/// its opposite edge on each side, so that it tiles without seams.
fn padded_image(image: &PremultipliedImage, bin: RectU16, kind: ImageType) -> PremultipliedImage {
    let mut padded = PremultipliedImage::new(Size::new(u32::from(bin.w), u32::from(bin.h)));
    padded.fill(0);
    let x = u32::from(PADDING);
    let y = u32::from(PADDING);
    let _ = PremultipliedImage::copy(image, &mut padded, Point::new(0, 0), Point::new(x, y), image.size);

    if kind == ImageType::Pattern {
        let w = image.size.width;
        let h = image.size.height;
        let _ =
            PremultipliedImage::copy(image, &mut padded, Point::new(0, h - 1), Point::new(x, y - 1), Size::new(w, 1)); // T
        let _ = PremultipliedImage::copy(image, &mut padded, Point::new(0, 0), Point::new(x, y + h), Size::new(w, 1)); // B
        let _ =
            PremultipliedImage::copy(image, &mut padded, Point::new(w - 1, 0), Point::new(x - 1, y), Size::new(1, h)); // L
        let _ = PremultipliedImage::copy(image, &mut padded, Point::new(0, 0), Point::new(x + w, y), Size::new(1, h)); // R
    }
    padded
}

fn queue_frame(
    texture: &mut DynamicTexture,
    id: DynamicTextureBinId,
    bin: RectU16,
    kind: ImageType,
    frame: &Arc<ImageFrame>,
) {
    match frame.as_ref() {
        ImageFrame::Pixels(image) => texture.queue_upload(id, bin, padded_image(image, bin, kind).data),
        ImageFrame::Texture { .. } => texture.queue_frame(id, bin, frame, PADDING, kind == ImageType::Pattern),
    }
}

/// A page of the atlas, as the atlas numbers it. Never reused within an
/// atlas.
pub(crate) type PageId = u64;

/// Bins a lease gives back: the page's id and the handles.
type Release = (PageId, Vec<TextureHandle>);

/// What a lease's bin is for, so that a lease can be cut down to some of
/// its bins.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum BinUse {
    /// Stack, glyph and scale (zero for size-independent glyphs). Both
    /// alpha and RGBA pages can hold either kind of request.
    Glyph(u64, GlyphID, u8),
    /// An image, as an icon or a pattern.
    Image(String, ImageType),
    /// The bin of a 1×1 page, for a layout with nothing on its page.
    Dummy,
}

struct TileGlyph<'a> {
    stack: u64,
    id: GlyphID,
    scale: u8,
    glyph: &'a Arc<Glyph>,
}

impl TileGlyph<'_> {
    fn bin(&self) -> BinUse {
        BinUse::Glyph(self.stack, self.id, self.scale)
    }

    fn place(&self, positions: &mut GlyphPositions, rect: Option<RectU16>) {
        let position = rect.map(|rect| GlyphPosition { rect, metrics: self.glyph.metrics.into() });
        if self.scale == 0 {
            positions.glyphs.entry(self.stack).or_default().insert(self.id, position);
        } else {
            positions.color.entry(self.stack).or_default().insert((self.id, self.scale), position);
        }
    }
}

/// A hold on bins of one atlas page, for a layout that draws from them.
/// Dropping it gives the bins back; the atlas frees them the next time it
/// packs or uploads.
pub(crate) struct AtlasLease {
    page: PageId,
    texture_handles: Vec<TextureHandle>,
    /// What each of `texture_handles` is for.
    uses: Vec<BinUse>,
    releases: Sender<Release>,
}

impl AtlasLease {
    /// The handles of the bins the lease holds, one per use.
    #[cfg(test)]
    pub(crate) fn texture_handles(&self) -> &[TextureHandle] {
        &self.texture_handles
    }

    /// The id of the page the bins are on.
    pub(crate) fn page(&self) -> PageId {
        self.page
    }
}

impl Drop for AtlasLease {
    fn drop(&mut self) {
        if !self.texture_handles.is_empty() {
            // The atlas may be gone, and its bins with it.
            let _ = self.releases.send((self.page, std::mem::take(&mut self.texture_handles)));
        }
    }
}

/// Where a tile's glyphs are, on one page.
pub(crate) struct GlyphPage {
    pub(crate) positions: GlyphPositions,
    pub(crate) lease: AtlasLease,
    /// True when the tile's combined alpha or RGBA assets exceeded the atlas
    /// page budget so collective misses should not be reused by a later layout
    /// with fewer dependencies.
    pub(crate) overflowed: bool,
}

/// Where a tile's icons and patterns are, on one page.
pub(crate) struct ImagePage {
    pub(crate) icons: ImagePositions,
    pub(crate) patterns: ImagePositions,
    pub(crate) lease: AtlasLease,
}

impl ImagePage {
    /// The worker needs an answer even for images that exist but don't fit.
    pub(crate) fn missing(&self, requested: &ImageDependencies) -> VecSet<String> {
        requested
            .iter()
            .filter(|&(id, want)| {
                (want.icon && !self.icons.contains_key(id)) || (want.pattern && !self.patterns.contains_key(id))
            })
            .map(|(id, _)| id.clone())
            .collect()
    }
}

/// A hold on pattern images packed onto a single RGBA atlas page.
///
/// Dropping the lease returns its bins to the atlas on the next pack or upload.
pub struct PatternLease {
    positions: ImagePositions,
    pixel_size: Size,
    lease: AtlasLease,
}

impl PatternLease {
    /// The packed position of pattern `id`, if it was packed onto this page.
    #[must_use]
    pub fn position(&self, id: &str) -> Option<&ImagePosition> {
        self.positions.get(id)
    }

    /// The pixel dimensions of the atlas page holding these patterns.
    #[must_use]
    pub fn pixel_size(&self) -> Size {
        self.pixel_size
    }

    pub(crate) fn page(&self) -> PageId {
        self.lease.page()
    }
}

/// Identifies an image's allocation: (page, image revision, usage).
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct ImageAllocationKey {
    page: PageId,
    /// The revision's address (an identity; the allocation keeps the image
    /// alive).
    image: usize,
    kind: ImageType,
}

struct ImageAllocation {
    // Keeps the revision alive so its address can't be reused by another
    // image while the bin exists, and gives a same-size update its id and
    // size.
    image: Arc<StyleImage>,
    seeded: bool,
    bin_id: DynamicTextureBinId,
}

/// Identifies a glyph's allocation: (page, glyph). The font stacks that hold
/// the same immutable glyph, which has the same pixels, share its allocation.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct GlyphAllocationKey {
    page: PageId,
    /// The glyph's address (an identity; the allocation keeps the glyph
    /// alive).
    glyph: usize,
}

struct GlyphAllocation {
    // Keeps the glyph alive so its address can't be reused by another glyph
    // while the bin exists.
    _glyph: Arc<Glyph>,
    bin_id: DynamicTextureBinId,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct BinKey {
    page: PageId,
    bin_id: DynamicTextureBinId,
}

struct Page {
    id: PageId,
    texture: DynamicTexture,
}

/// The pages of the glyphs and images that layouts draw, with their bins
/// shared and refcounted by glyph or image revision.
pub(crate) struct DynamicTextureAtlas {
    max_side: u32,
    pages: Vec<Page>,
    /// A 1×1 page for each pixel type, for layouts with nothing on a page,
    /// while one of them holds it.
    dummies: Vec<Page>,
    next_page: PageId,
    frames: Arc<ImageFrames>,
    image_allocations: HashMap<ImageAllocationKey, ImageAllocation>,
    /// The bins of an image on all pages. Frame updates need only visit
    /// the images that changed, even in a style with a large sprite.
    bins_by_name: HashMap<String, Vec<ImageAllocationKey>>,
    image_allocation_keys: HashMap<BinKey, ImageAllocationKey>,
    glyph_allocations: HashMap<GlyphAllocationKey, GlyphAllocation>,
    glyph_allocation_keys: HashMap<BinKey, GlyphAllocationKey>,
    releases: Sender<Release>,
    released: Receiver<Release>,
}

impl Default for DynamicTextureAtlas {
    fn default() -> Self {
        Self::new(MAX_SIDE)
    }
}

impl DynamicTextureAtlas {
    pub(crate) fn new(max_texture_size: u32) -> Self {
        let (releases, released) = channel();
        DynamicTextureAtlas {
            max_side: max_texture_size.clamp(1, MAX_SIDE),
            pages: Vec::new(),
            dummies: Vec::new(),
            next_page: 0,
            frames: Arc::default(),
            image_allocations: HashMap::default(),
            bins_by_name: HashMap::default(),
            image_allocation_keys: HashMap::default(),
            glyph_allocations: HashMap::default(),
            glyph_allocation_keys: HashMap::default(),
            releases,
            released,
        }
    }

    fn lease(&self, page: &Page, texture_handles: Vec<TextureHandle>, uses: Vec<BinUse>) -> AtlasLease {
        debug_assert_eq!(texture_handles.len(), uses.len());
        AtlasLease { page: page.id, texture_handles, uses, releases: self.releases.clone() }
    }

    /// A lease on the bins of `lease` that `keep` keeps, on the same page.
    /// `lease` keeps its own.
    pub(crate) fn retain(&mut self, lease: &AtlasLease, mut keep: impl FnMut(&BinUse) -> bool) -> AtlasLease {
        let mut texture_handles = Vec::new();
        let mut uses = Vec::new();
        if let Some(page) = self.pages.iter_mut().chain(&mut self.dummies).find(|page| page.id == lease.page) {
            for (handle, bin_use) in lease.texture_handles.iter().zip(&lease.uses) {
                if !keep(bin_use) {
                    continue;
                }
                // `lease` holds the bin, so its id still names it.
                let rect = handle.rectangle();
                let size = Size::new(u32::from(rect.w), u32::from(rect.h));
                if let Some(handle) = page.texture.reserve_size(size, Some(handle.id())) {
                    texture_handles.push(handle);
                    uses.push(bin_use.clone());
                }
            }
        }
        AtlasLease { page: lease.page, texture_handles, uses, releases: self.releases.clone() }
    }

    /// A lease on the bin of the 1×1 page of `pixel_type`.
    fn dummy_lease(&mut self, pixel_type: TexturePixelType) -> AtlasLease {
        let existing = self.dummies.iter().position(|page| page.texture.pixel_format() == pixel_type);
        let index = if let Some(index) = existing {
            index
        } else {
            let id = self.new_page_id();
            self.dummies.push(Page { id, texture: DynamicTexture::new(DUMMY_SIZE, pixel_type) });
            self.dummies.len() - 1
        };
        let texture = &mut self.dummies[index].texture;
        let handle = if texture.is_empty() {
            let bytes = DUMMY_SIZE.width as usize * if pixel_type == TexturePixelType::Alpha { 1 } else { 4 };
            texture.add_image(vec![0; bytes], DUMMY_SIZE, None)
        } else {
            texture.reserve_size(DUMMY_SIZE, Some(DUMMY_BIN))
        };
        let texture_handles: Vec<TextureHandle> = handle.into_iter().collect();
        let uses = vec![BinUse::Dummy; texture_handles.len()];
        self.lease(&self.dummies[index], texture_handles, uses)
    }

    fn new_page_id(&mut self) -> PageId {
        self.next_page += 1;
        self.next_page
    }

    /// Packs monochrome `glyphs`, RGBA `color_glyphs`, `icons`, and `patterns`
    /// for a tile: monochrome SDF glyphs go onto one alpha page, while icons,
    /// patterns, and RGBA color glyphs share one RGBA page.
    pub(crate) fn pack_tile(
        &mut self,
        glyphs: &GlyphMap,
        color_glyphs: &ColorGlyphMap,
        icons: &ImageMap,
        patterns: &ImageMap,
    ) -> (GlyphPage, ImagePage) {
        self.free_released();
        let mut positions = GlyphPositions::new();
        let mut alpha_drawn = Vec::new();
        let mut color_drawn = Vec::new();
        let unscaled =
            glyphs.iter().flat_map(|(&stack, ids)| ids.iter().map(move |(&id, glyph)| (stack, id, 0, glyph.as_ref())));
        let scaled = color_glyphs
            .iter()
            .flat_map(|(&stack, ids)| ids.iter().map(move |(&(id, scale), glyph)| (stack, id, scale, Some(glyph))));
        for (stack, id, scale, glyph) in unscaled.chain(scaled) {
            let Some(glyph) = glyph else {
                positions.glyphs.entry(stack).or_default().insert(id, None);
                continue;
            };
            let item = TileGlyph { stack, id, scale, glyph };
            if !glyph.bitmap.valid() {
                item.place(&mut positions, Some(RectU16::default()));
            } else if !glyph.bitmap.is_color() {
                alpha_drawn.push(item);
            } else {
                let size = glyph_padded_size(glyph);
                if size.width <= self.max_side && size.height <= self.max_side {
                    color_drawn.push(item);
                } else {
                    item.place(&mut positions, None);
                    tracing::warn!(
                        target: log_target::RENDER,
                        glyph = id.code,
                        width = glyph.bitmap.size().width,
                        height = glyph.bitmap.size().height,
                        "A color glyph is too large for the atlas and isn't drawn"
                    );
                }
            }
        }

        let (glyph_lease, alpha_failed) = if alpha_drawn.is_empty() {
            (self.dummy_lease(TexturePixelType::Alpha), false)
        } else if let Some((index, mut texture_handles)) =
            self.place(TexturePixelType::Alpha, |atlas, page, handles| {
                for item in &alpha_drawn {
                    let Some(handle) = atlas.reserve_glyph(page, item.glyph) else {
                        return false;
                    };
                    handles.push(handle);
                }
                true
            })
        {
            let texture = &mut self.pages[index].texture;
            for (tex_handle, item) in texture_handles.iter_mut().zip(&alpha_drawn) {
                item.place(&mut positions, Some(rect_without_extra_padding(*tex_handle.rectangle())));
                if tex_handle.is_upload_needed() {
                    texture.upload_glyph(Arc::clone(item.glyph), PADDING, tex_handle);
                }
            }
            let uses = alpha_drawn.iter().map(TileGlyph::bin).collect();
            (self.lease(&self.pages[index], texture_handles, uses), false)
        } else {
            for item in &alpha_drawn {
                item.place(&mut positions, None);
            }
            tracing::warn!(
                target: log_target::RENDER,
                glyphs = alpha_drawn.len(),
                "A layout's glyphs fit no atlas page"
            );
            (self.dummy_lease(TexturePixelType::Alpha), true)
        };

        let (image_page, rgba_failed) = self.pack_rgba_page(icons, patterns, &color_drawn, &mut positions);
        (GlyphPage { positions, lease: glyph_lease, overflowed: alpha_failed || rgba_failed }, image_page)
    }

    /// Packs `icons` and `patterns` into one page.
    pub(crate) fn pack_images(&mut self, icons: &ImageMap, patterns: &ImageMap) -> ImagePage {
        self.free_released();
        self.pack_rgba_page(icons, patterns, &[], &mut GlyphPositions::new()).0
    }

    fn pack_rgba_page(
        &mut self,
        icons: &ImageMap,
        patterns: &ImageMap,
        color_glyphs: &[TileGlyph<'_>],
        glyph_positions: &mut GlyphPositions,
    ) -> (ImagePage, bool) {
        let mut positions = (
            ImagePositions::with_capacity_and_hasher(icons.len(), RandomState::default()),
            ImagePositions::with_capacity_and_hasher(patterns.len(), RandomState::default()),
        );
        // An image larger than the largest page gets no position, like a
        // missing image.
        let images: Vec<(&Arc<StyleImage>, ImageType)> = icons
            .values()
            .map(|icon| (icon, ImageType::Icon))
            .chain(patterns.values().map(|pattern| (pattern, ImageType::Pattern)))
            .filter(|(image, _)| {
                let size = padded_size(image);
                let fits = size.width <= self.max_side && size.height <= self.max_side;
                if !fits {
                    tracing::warn!(
                        target: log_target::RENDER,
                        image = %image.id,
                        width = image.size().width,
                        height = image.size().height,
                        "An image is too large for the atlas and isn't drawn"
                    );
                }
                fits
            })
            .collect();
        if images.is_empty() && color_glyphs.is_empty() {
            let lease = self.dummy_lease(TexturePixelType::Rgba);
            return (ImagePage { icons: positions.0, patterns: positions.1, lease }, false);
        }
        let placed = self.place(TexturePixelType::Rgba, |atlas, page, handles| {
            for (image, kind) in &images {
                let Some(handle) = atlas.reserve_image(page, image, *kind) else {
                    return false;
                };
                handles.push(handle);
            }
            for item in color_glyphs {
                let Some(handle) = atlas.reserve_glyph(page, item.glyph) else {
                    return false;
                };
                handles.push(handle);
            }
            true
        });
        let Some((index, mut texture_handles)) = placed else {
            for item in color_glyphs {
                item.place(glyph_positions, None);
            }
            // A large set of color glyphs must not displace the tile's icons and patterns.
            if !images.is_empty() && !color_glyphs.is_empty() {
                return (self.pack_rgba_page(icons, patterns, &[], glyph_positions).0, true);
            }
            tracing::warn!(
                target: log_target::RENDER,
                images = images.len(),
                color_glyphs = color_glyphs.len(),
                "A layout's images fit no atlas page"
            );
            let lease = self.dummy_lease(TexturePixelType::Rgba);
            return (ImagePage { icons: positions.0, patterns: positions.1, lease }, true);
        };

        let image_count = images.len();
        let (image_handles, glyph_handles) = texture_handles.split_at_mut(image_count);
        let texture = &mut self.pages[index].texture;
        for (tex_handle, (image, kind)) in image_handles.iter_mut().zip(&images) {
            let rect = *tex_handle.rectangle();
            if tex_handle.is_upload_needed() {
                match (&image.source, self.frames.get(&image.id).filter(|f| f.size() == image.size())) {
                    (StyleImageSource::Dynamic(_), Some(frame)) => match frame.as_ref() {
                        ImageFrame::Pixels(pixels) => {
                            texture.upload_image(padded_image(pixels, rect, *kind).data, tex_handle);
                        }
                        ImageFrame::Texture { .. } => {
                            texture.upload_clear(PADDING, tex_handle);
                            texture.queue_frame(tex_handle.id(), rect, frame, PADDING, *kind == ImageType::Pattern);
                        }
                    },
                    (StyleImageSource::Dynamic(_), None) => texture.upload_clear(PADDING, tex_handle),
                    (StyleImageSource::Pixels(pixels), _) => {
                        texture.upload_image(padded_image(pixels, rect, *kind).data, tex_handle);
                    }
                }
            }
            let positions = match kind {
                ImageType::Icon => &mut positions.0,
                ImageType::Pattern => &mut positions.1,
            };
            positions
                .entry(image.id.clone())
                .or_insert_with(|| ImagePosition::new(rect_without_extra_padding(rect), image));
        }
        for (tex_handle, item) in glyph_handles.iter_mut().zip(color_glyphs) {
            if tex_handle.is_upload_needed() {
                texture.upload_glyph(Arc::clone(item.glyph), PADDING, tex_handle);
            }
            item.place(glyph_positions, Some(rect_without_extra_padding(*tex_handle.rectangle())));
        }
        let uses = images
            .iter()
            .map(|(image, kind)| BinUse::Image(image.id.clone(), *kind))
            .chain(color_glyphs.iter().map(TileGlyph::bin))
            .collect();
        let lease = self.lease(&self.pages[index], texture_handles, uses);
        (ImagePage { icons: positions.0, patterns: positions.1, lease }, false)
    }

    /// The index of the first page of `pixel_type` that `reserve` fits on,
    /// in a new page if none does, and the handles it reserved there; `None`
    /// if it fits on no page the device can make. A page that `reserve` doesn't
    /// fit on gets back what it reserved.
    fn place(
        &mut self,
        pixel_type: TexturePixelType,
        mut reserve: impl FnMut(&mut Self, usize, &mut Vec<TextureHandle>) -> bool,
    ) -> Option<(usize, Vec<TextureHandle>)> {
        let mut handles = Vec::new();
        for index in 0..self.pages.len() {
            if self.pages[index].texture.pixel_format() != pixel_type {
                continue;
            }
            if reserve(self, index, &mut handles) {
                return Some((index, handles));
            }
            self.release_handles(index, &handles);
            handles.clear();
        }
        let mut side = START_SIZE.width.min(self.max_side);
        loop {
            let size = Size::new(side, side);
            let id = self.new_page_id();
            self.pages.push(Page { id, texture: DynamicTexture::new(size, pixel_type) });
            let index = self.pages.len() - 1;
            if reserve(self, index, &mut handles) {
                return Some((index, handles));
            }
            self.release_handles(index, &handles);
            handles.clear();
            self.pages.pop();
            if side == self.max_side {
                return None;
            }
            side = (side * 2).min(self.max_side);
        }
    }

    fn reserve_image(&mut self, index: usize, image: &Arc<StyleImage>, kind: ImageType) -> Option<TextureHandle> {
        let page = &mut self.pages[index];
        let size = padded_size(image);
        let key = ImageAllocationKey { page: page.id, image: Arc::as_ptr(image) as usize, kind };

        // Reuse the bin of this exact revision; otherwise let the shelf pack
        // assign a fresh id.
        let existing = self.image_allocations.get(&key).map(|a| a.bin_id);
        let tex_handle = page.texture.reserve_size(size, existing);
        if let Some(tex_handle) = &tex_handle
            && existing.is_none()
        {
            self.bins_by_name.entry(image.id.clone()).or_default().push(key);
            self.image_allocations
                .insert(key, ImageAllocation { seeded: false, image: Arc::clone(image), bin_id: tex_handle.id() });
            self.image_allocation_keys.insert(BinKey { page: page.id, bin_id: tex_handle.id() }, key);
        }
        tex_handle
    }

    fn reserve_glyph(&mut self, index: usize, glyph: &Arc<Glyph>) -> Option<TextureHandle> {
        let page = &mut self.pages[index];
        let size = glyph_padded_size(glyph);
        let key = GlyphAllocationKey { page: page.id, glyph: Arc::as_ptr(glyph) as usize };

        // Reuse the bin of this exact glyph; otherwise let the shelf pack
        // assign a fresh id.
        let existing = self.glyph_allocations.get(&key).map(|a| a.bin_id);
        let tex_handle = page.texture.reserve_size(size, existing);
        if let Some(tex_handle) = &tex_handle
            && existing.is_none()
        {
            self.glyph_allocations.insert(key, GlyphAllocation { _glyph: Arc::clone(glyph), bin_id: tex_handle.id() });
            self.glyph_allocation_keys.insert(BinKey { page: page.id, bin_id: tex_handle.id() }, key);
        }
        tex_handle
    }

    fn release_handles(&mut self, index: usize, texture_handles: &[TextureHandle]) {
        let page = &mut self.pages[index];
        for tex_handle in texture_handles {
            if !page.texture.remove_texture(tex_handle) {
                continue;
            }
            // The last handle was released, so forget the image revision or
            // glyph; its bin may now be reused.
            let bin_key = BinKey { page: page.id, bin_id: tex_handle.id() };
            if let Some(key) = self.image_allocation_keys.remove(&bin_key)
                && let Some(allocation) = self.image_allocations.remove(&key)
                && let Some(bins) = self.bins_by_name.get_mut(&allocation.image.id)
            {
                bins.retain(|&bin| bin != key);
                if bins.is_empty() {
                    self.bins_by_name.remove(&allocation.image.id);
                }
            }
            if let Some(key) = self.glyph_allocation_keys.remove(&bin_key) {
                self.glyph_allocations.remove(&key);
            }
        }
    }

    /// Frees the bins of the leases dropped since, and the pages left
    /// without bins.
    pub(crate) fn free_released(&mut self) {
        let mut freed = false;
        while let Ok((page, texture_handles)) = self.released.try_recv() {
            if let Some(index) = self.pages.iter().position(|candidate| candidate.id == page) {
                self.release_handles(index, &texture_handles);
            } else if let Some(dummy) = self.dummies.iter_mut().find(|candidate| candidate.id == page) {
                for tex_handle in &texture_handles {
                    dummy.texture.remove_texture(tex_handle);
                }
            }
            freed = true;
        }
        if freed {
            self.pages.retain(|page| !page.texture.is_empty());
            self.dummies.retain(|page| !page.texture.is_empty());
        }
    }

    /// Copies `image` into the bins of every revision of it of the same size,
    /// so the layouts that draw them show it without laying out again.
    pub(crate) fn patch_image(&mut self, image: &StyleImage) {
        for key in self.bins_by_name.get(&image.id).into_iter().flatten() {
            let Some(allocation) = self.image_allocations.get(key) else { continue };
            if allocation.image.size() != image.size() {
                continue;
            }
            let Some(page) = self.pages.iter_mut().find(|page| page.id == key.page) else {
                continue;
            };
            if let Some(bin) = page.texture.bin(allocation.bin_id) {
                match &image.source {
                    StyleImageSource::Dynamic(_) => page.texture.clear_image(allocation.bin_id, bin, PADDING),
                    StyleImageSource::Pixels(pixels) => {
                        page.texture.queue_upload(allocation.bin_id, bin, padded_image(pixels, bin, key.kind).data);
                    }
                }
            }
        }
    }

    /// Pins one frame per image for both existing and newly packed bins.
    /// Only updated patterns can change a cached terrain drape.
    pub(crate) fn set_frames(&mut self, frames: &Arc<ImageFrames>) -> bool {
        if Arc::ptr_eq(frames, &self.frames) {
            return false;
        }
        let mut pattern = false;
        for (id, frame) in frames.iter() {
            if self.frames.get(id).is_some_and(|old| Arc::ptr_eq(old, frame)) {
                continue;
            }
            for key in self.bins_by_name.get(id).into_iter().flatten() {
                let Some(allocation) = self.image_allocations.get(key) else { continue };
                if frame.size() != allocation.image.size() {
                    continue;
                }
                let Some(page) = self.pages.iter_mut().find(|p| p.id == key.page) else { continue };
                if let Some(bin) = page.texture.bin(allocation.bin_id) {
                    queue_frame(&mut page.texture, allocation.bin_id, bin, key.kind, frame);
                    pattern |= key.kind == ImageType::Pattern;
                }
            }
        }
        self.frames = Arc::clone(frames);
        pattern
    }

    /// A paused sprite still seeds a new bin. A bin of a previous
    /// registration can remain in use while the replacement lays out.
    pub(crate) fn publish_sprite(
        &mut self,
        gpu: &mut dyn Gpu,
        context: &mut Context,
        image: &Arc<StyleImage>,
        frame: &SpriteFrame,
        changed: bool,
    ) -> Result<(), mln_gfx::gpu::GpuError> {
        let Some(keys) = self.bins_by_name.get(&image.id) else { return Ok(()) };
        // A page can hold both an icon and a repeating pattern of one name.
        for page in &self.pages {
            let Some(texture) = page.texture.texture() else { continue };
            let mut bins = smallvec::SmallVec::<[_; 2]>::new();
            for key in keys.iter().filter(|key| key.page == page.id) {
                let Some(allocation) = self.image_allocations.get_mut(key) else { continue };
                if !Arc::ptr_eq(&allocation.image, image) || (!changed && allocation.seeded) {
                    continue;
                }
                if let Some(bin) = page.texture.bin(allocation.bin_id) {
                    bins.push((bin, key.kind));
                    allocation.seeded = true;
                }
            }
            if !bins.is_empty() {
                frame.write(gpu, context, texture, &bins)?;
            }
        }
        Ok(())
    }

    /// Releases every retained dynamic image frame and queued GPU copy.
    pub(crate) fn clear_frames(&mut self) {
        self.frames = Arc::default();
        for page in self.pages.iter_mut().chain(&mut self.dummies) {
            page.texture.clear_copies();
        }
    }

    /// Makes the pages' GPU textures and uploads what was queued for them.
    pub(crate) fn upload(&mut self, gpu: &mut dyn Gpu, context: &mut Context) {
        self.free_released();
        for page in self.pages.iter_mut().chain(&mut self.dummies) {
            page.texture.upload(gpu, context);
        }
    }

    /// Packs `patterns` onto one RGBA atlas page and returns a [`PatternLease`]
    /// holding their bins and positions. Returns `None` if no patterns fit.
    pub(crate) fn pack_patterns(&mut self, patterns: &[Arc<StyleImage>]) -> Option<PatternLease> {
        if patterns.is_empty() {
            return None;
        }
        let mut map = ImageMap::default();
        for image in patterns {
            map.entry(image.id.clone()).or_insert_with(|| Arc::clone(image));
        }
        let page = self.pack_images(&ImageMap::default(), &map);
        if page.patterns.is_empty() {
            return None;
        }
        let pixel_size = self.page_size(page.lease.page())?;
        Some(PatternLease { positions: page.patterns, pixel_size, lease: page.lease })
    }

    /// The GPU texture of the page `page`, once the atlas uploaded it.
    pub(crate) fn page_texture(&self, page: PageId) -> Option<&Texture> {
        self.pages.iter().chain(&self.dummies).find(|candidate| candidate.id == page)?.texture.texture()
    }

    /// The pixel dimensions of `page`.
    pub(crate) fn page_size(&self, page: PageId) -> Option<Size> {
        self.pages.iter().chain(&self.dummies).find(|candidate| candidate.id == page).map(|p| p.texture.size())
    }

    /// The pages, for tests.
    #[cfg(test)]
    pub(crate) fn page_count(&self) -> usize {
        self.pages.len()
    }

    /// The pixels queued for the page with id `page`, for tests.
    #[cfg(test)]
    pub(crate) fn queued_uploads(
        &self,
        page: PageId,
    ) -> Option<&HashMap<DynamicTextureBinId, (RectU16, QueuedPixels)>> {
        self.pages.iter().find(|candidate| candidate.id == page).map(|page| page.texture.queued_uploads())
    }
}

#[cfg(test)]
#[path = "dynamic_texture_atlas_test.rs"]
mod tests;
