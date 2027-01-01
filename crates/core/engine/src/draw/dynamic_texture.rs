// A page of the dynamic texture atlas (dynamic_texture_atlas.rs), which owns
// it on the render thread. The page's texture in the context's store is made
// in its first `upload`; the tiles whose layouts are on the page find it by
// the page's id once it is (`TileAtlasTextures::resolve`).

use std::num::NonZeroU32;
use std::ops::Range;
use std::sync::Arc;

use etagere::{AllocId, AtlasAllocator, size2};
use mln_gfx::gpu::{Gpu, GpuImage, TextureCopy, TextureRegion};
use mln_gfx::texture2d::{SamplerState, texture_format};
use mln_gfx::types::{TextureChannelDataType, TextureFilterType, TexturePixelType, TextureWrapType};
use mln_style::hash::HashMap;
use mln_style::size::Size;

use crate::draw::context::Context;
use crate::draw::store::Texture;
use crate::draw::texture2d::texture_size;
use crate::image::ImageFrame;
use crate::text::atlas::RectU16;
use crate::text::glyph::Glyph;

/// Identifies a bin within a dynamic texture.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) struct DynamicTextureBinId(NonZeroU32);

impl DynamicTextureBinId {
    fn new(id: u32) -> Option<Self> {
        NonZeroU32::new(id).map(Self)
    }

    /// The id of a page's first bin.
    pub(crate) const fn first() -> Self {
        Self(NonZeroU32::MIN)
    }

    fn next(self) -> Option<Self> {
        self.0.get().checked_add(1).and_then(Self::new)
    }
}

/// A bin of a dynamic texture.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TextureHandle {
    id: DynamicTextureBinId,
    rectangle: RectU16,
    needs_upload: bool,
}

impl TextureHandle {
    #[must_use]
    pub(crate) fn id(&self) -> DynamicTextureBinId {
        self.id
    }

    #[must_use]
    pub(crate) fn rectangle(&self) -> &RectU16 {
        &self.rectangle
    }

    #[must_use]
    pub(crate) fn is_upload_needed(&self) -> bool {
        self.needs_upload
    }
}

/// Handles compare by id.
impl PartialEq for TextureHandle {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
    }
}

impl Eq for TextureHandle {}

/// An allocated bin and the handles that share it.
struct Bin {
    alloc_id: AllocId,
    rectangle: RectU16,
    refcount: u32,
}

/// The pixels queued for a bin.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum QueuedPixels {
    /// Clear a new or recycled bin. A pending native copy fills the center.
    Transparent { padding: u16 },
    /// The bin's pixels, row by row.
    Bytes(Vec<u8>),
    /// A glyph's bitmap, `padding` pixels in from the bin's corner, with the
    /// rest of the bin clear. The upload pads it, so that the queue holds no
    /// copy of a glyph the atlas keeps alive anyway.
    Glyph { glyph: Arc<Glyph>, padding: u16 },
}

/// A texture atlas page of images or glyphs: its bins, and the pixels queued
/// for the frame's next upload.
pub(crate) struct DynamicTexture {
    size: Size,
    pixel_format: TexturePixelType,
    allocator: AtlasAllocator,
    /// The allocated bins, by handle id.
    bins: HashMap<DynamicTextureBinId, Bin>,
    /// The highest handle id given out or asked for; a new bin without an id
    /// takes the next one.
    max_id: Option<DynamicTextureBinId>,
    /// The images queued for the frame's next upload, keyed by handle id.
    images_to_upload: HashMap<DynamicTextureBinId, (RectU16, QueuedPixels)>,
    /// GPU copies follow initial clears, so a newly leased bin never
    /// samples an old occupant's padding.
    copies: HashMap<DynamicTextureBinId, (Arc<ImageFrame>, Vec<TextureCopy>)>,
    /// The GPU texture, from the first upload.
    texture: Option<Texture>,
}

impl std::fmt::Debug for DynamicTexture {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DynamicTexture").field("size", &self.size).finish_non_exhaustive()
    }
}

fn pixel_stride(pixel_type: TexturePixelType) -> usize {
    match pixel_type {
        TexturePixelType::Alpha | TexturePixelType::Luminance => 1,
        TexturePixelType::Rgba | TexturePixelType::Stencil | TexturePixelType::Depth => 4,
    }
}

/// Maximum wasted bytes allowed either across a sparse coalesced upload or
/// introduced by a single merge step.
const MAX_MERGE_WASTE_BYTES: u64 = 16 * 1024;

/// Half-open `[x0, x1) × [y0, y1)` rectangle in atlas pixel coordinates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Bounds {
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
}

impl Bounds {
    fn from_rect(rect: RectU16) -> Self {
        let x0 = u32::from(rect.x);
        let y0 = u32::from(rect.y);
        Self { x0, y0, x1: x0 + u32::from(rect.w), y1: y0 + u32::from(rect.h) }
    }

    fn width(self) -> u32 {
        self.x1 - self.x0
    }

    fn height(self) -> u32 {
        self.y1 - self.y0
    }

    fn area(self) -> u64 {
        u64::from(self.width()) * u64::from(self.height())
    }

    fn union(self, other: Self) -> Self {
        Self {
            x0: self.x0.min(other.x0),
            y0: self.y0.min(other.y0),
            x1: self.x1.max(other.x1),
            y1: self.y1.max(other.y1),
        }
    }

    fn intersects(self, other: Self) -> bool {
        self.x0 < other.x1 && other.x0 < self.x1 && self.y0 < other.y1 && other.y0 < self.y1
    }
}

struct PendingBin {
    id: DynamicTextureBinId,
    rect: RectU16,
    bounds: Bounds,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct UploadBatch {
    bounds: Bounds,
    /// Contiguous range into the sorted `pending` slice.
    bins: Range<usize>,
}

fn can_merge(a: Bounds, a_filled: u64, b: Bounds, b_filled: u64, bpp: usize) -> Option<(Bounds, u64)> {
    let union = a.union(b);
    let filled = a_filled + b_filled;
    let bpp = bpp as u64;
    let added_waste = union.area().saturating_sub(a.area() + b.area()) * bpp;
    let total_waste = union.area().saturating_sub(filled) * bpp;
    (total_waste <= MAX_MERGE_WASTE_BYTES || (added_waste <= MAX_MERGE_WASTE_BYTES && filled * 2 >= union.area()))
        .then_some((union, filled))
}

/// Groups shelf-packed pending pixel bins into non-overlapping upload regions
/// that avoid overwriting any live `obstacles` and bound wasted upload bytes.
///
/// Sorts `pending` in place by `(y, x)`; each returned batch indexes a
/// contiguous slice of `pending`.
fn plan_upload_batches(pending: &mut [PendingBin], obstacles: &mut [Bounds], bpp: usize) -> Vec<UploadBatch> {
    #[derive(Clone, Copy)]
    struct Strip {
        bounds: Bounds,
        filled_area: u64,
        start: usize,
        end: usize,
        /// True when this strip covers its entire shelf and the shelf is
        /// disjoint in `y` from earlier and later shelves.
        solo: bool,
    }

    if pending.is_empty() {
        return Vec::new();
    }
    pending.sort_unstable_by_key(|item| (item.bounds.y0, item.bounds.x0));
    obstacles.sort_unstable_by_key(|r| (r.y0, r.x0));
    let max_obstacle_h = obstacles.iter().map(|r| r.height()).max().unwrap_or(0);
    let hits_obstacle = |query: Bounds| {
        let end = obstacles.partition_point(|r| r.y0 < query.y1);
        obstacles[..end]
            .iter()
            .rev()
            .take_while(|r| r.y0.saturating_add(max_obstacle_h) > query.y0)
            .any(|r| r.intersects(query))
    };

    // Pass 1: coalesce contiguous bins left-to-right within each horizontal shelf.
    let mut strips: Vec<Strip> = Vec::new();
    let mut prev_max_y1 = 0u32;
    let mut shelf_start = 0;
    while shelf_start < pending.len() {
        let shelf_y0 = pending[shelf_start].bounds.y0;
        let mut shelf_end = shelf_start + 1;
        while shelf_end < pending.len() && pending[shelf_end].bounds.y0 == shelf_y0 {
            shelf_end += 1;
        }
        let next_shelf_y0 = pending.get(shelf_end).map_or(u32::MAX, |item| item.bounds.y0);
        let shelf_first_strip = strips.len();
        let mut shelf_max_y1 = 0u32;

        for (idx, item) in pending.iter().enumerate().take(shelf_end).skip(shelf_start) {
            shelf_max_y1 = shelf_max_y1.max(item.bounds.y1);
            let item_area = item.bounds.area();
            let merged = if let Some(cur) = strips.get_mut(shelf_first_strip..).and_then(|s| s.last_mut())
                && prev_max_y1 <= shelf_y0
                && cur.bounds.x1 <= item.bounds.x0
                && let Some((union, filled)) = can_merge(cur.bounds, cur.filled_area, item.bounds, item_area, bpp)
                && union.y1 <= next_shelf_y0
                && !hits_obstacle(union)
            {
                cur.bounds = union;
                cur.filled_area = filled;
                cur.end = idx + 1;
                true
            } else {
                false
            };
            if !merged {
                strips.push(Strip {
                    bounds: item.bounds,
                    filled_area: item_area,
                    start: idx,
                    end: idx + 1,
                    solo: false,
                });
            }
        }

        if strips.len() == shelf_first_strip + 1 && prev_max_y1 <= shelf_y0 && shelf_max_y1 <= next_shelf_y0 {
            strips[shelf_first_strip].solo = true;
        }
        prev_max_y1 = prev_max_y1.max(shelf_max_y1);
        shelf_start = shelf_end;
    }

    // Pass 2: compact adjacent solo shelves vertically in a single forward pass.
    let mut out = 0usize;
    for i in 0..strips.len() {
        let next = strips[i];
        if out > 0 {
            let prev = &mut strips[out - 1];
            if prev.solo
                && next.solo
                && prev.bounds.y1 <= next.bounds.y0
                && let Some((union, filled)) =
                    can_merge(prev.bounds, prev.filled_area, next.bounds, next.filled_area, bpp)
                && !hits_obstacle(union)
            {
                prev.bounds = union;
                prev.filled_area = filled;
                prev.end = next.end;
                continue;
            }
        }
        strips[out] = next;
        out += 1;
    }
    strips.truncate(out);

    strips.into_iter().map(|s| UploadBatch { bounds: s.bounds, bins: s.start..s.end }).collect()
}

/// Copies `copy_rows` rows of `copy_row_bytes` bytes (with `src_row_bytes`
/// source stride) into `dst` at `(dst_x_bytes, dst_y)`.
fn blit_rows(
    dst: &mut [u8],
    dst_row_bytes: usize,
    dst_origin: (usize, usize),
    src: &[u8],
    src_row_bytes: usize,
    copy_row_bytes: usize,
    copy_rows: usize,
) {
    if dst_row_bytes == 0 || src_row_bytes == 0 || copy_row_bytes == 0 || copy_rows == 0 {
        return;
    }
    let (dst_x_bytes, dst_y) = dst_origin;
    let copy_row_bytes = copy_row_bytes.min(src_row_bytes);
    for (row, source) in
        dst.chunks_exact_mut(dst_row_bytes).skip(dst_y).zip(src.chunks_exact(src_row_bytes).take(copy_rows))
    {
        if let Some(target) = row.get_mut(dst_x_bytes..dst_x_bytes + copy_row_bytes) {
            target.copy_from_slice(&source[..copy_row_bytes]);
        }
    }
}

/// Blits a queued bin's pixels into a zero-initialized staging buffer covering
/// `origin`.
fn blit_queued(
    dst: &mut [u8],
    dst_row_bytes: usize,
    origin: Bounds,
    rect: RectU16,
    pixels: &QueuedPixels,
    bpp: usize,
) -> Result<(), mln_gfx::gpu::GpuError> {
    let rel_x = usize::from(rect.x).saturating_sub(origin.x0 as usize);
    let rel_y = usize::from(rect.y).saturating_sub(origin.y0 as usize);
    match pixels {
        QueuedPixels::Bytes(data) => {
            let row_bytes = usize::from(rect.w) * bpp;
            blit_rows(dst, dst_row_bytes, (rel_x * bpp, rel_y), data, row_bytes, row_bytes, usize::from(rect.h));
            Ok(())
        }
        QueuedPixels::Glyph { glyph, padding } => {
            let bitmap = &glyph.bitmap;
            let glyph_bpp = if bitmap.is_color() { 4usize } else { 1usize };
            if glyph_bpp != bpp {
                return Err(mln_gfx::gpu::GpuError::invalid(
                    "glyph pixel format does not match atlas texture format".to_owned(),
                ));
            }
            let pad = usize::from(*padding);
            let copy_width = (bitmap.size().width as usize).min(usize::from(rect.w).saturating_sub(pad));
            let copy_height = (bitmap.size().height as usize).min(usize::from(rect.h).saturating_sub(pad));
            blit_rows(
                dst,
                dst_row_bytes,
                ((rel_x + pad) * bpp, rel_y + pad),
                bitmap.data(),
                bitmap.size().width as usize * bpp,
                copy_width * bpp,
                copy_height,
            );
            Ok(())
        }
        QueuedPixels::Transparent { .. } => Ok(()),
    }
}

pub(super) fn copy_regions(
    copies: &mut Vec<TextureCopy>,
    rect: RectU16,
    region: &TextureRegion,
    padding: u16,
    pattern: bool,
) {
    let (x, y) = (u32::from(rect.x + padding), u32::from(rect.y + padding));
    copies.reserve(if pattern { 5 } else { 1 });
    copies.push(TextureCopy { source: *region, x, y });
    if pattern {
        let (w, h) = (region.size.width, region.size.height);
        let mut edge = |sx: u32, sy: u32, width, height, x, y| {
            copies.push(TextureCopy {
                source: TextureRegion { x: region.x + sx, y: region.y + sy, size: mln_gfx::Size::new(width, height) },
                x,
                y,
            });
        };
        edge(0, h - 1, w, 1, x, y - 1);
        edge(0, 0, w, 1, x, y + h);
        edge(w - 1, 0, 1, h, x - 1, y);
        edge(0, 0, 1, h, x + w, y);
    }
}

fn clear_rect(
    context: &mut Context,
    gpu: &mut dyn Gpu,
    texture: &Texture,
    zeros: &mut Vec<u8>,
    rect: RectU16,
) -> Result<(), mln_gfx::gpu::GpuError> {
    zeros.resize(usize::from(rect.w) * usize::from(rect.h) * 4, 0);
    context.upload_texture_region(
        gpu,
        texture,
        zeros,
        mln_gfx::Size::new(u32::from(rect.w), u32::from(rect.h)),
        u32::from(rect.x),
        u32::from(rect.y),
    )
}

fn clear_bin(
    context: &mut Context,
    gpu: &mut dyn Gpu,
    texture: &Texture,
    zeros: &mut Vec<u8>,
    rect: RectU16,
    padding: u16,
    border_only: bool,
) -> Result<(), mln_gfx::gpu::GpuError> {
    let (x, y, w, h) = (rect.x, rect.y, rect.w, rect.h);
    if border_only {
        clear_rect(context, gpu, texture, zeros, RectU16 { x, y, w, h: padding })?;
        clear_rect(context, gpu, texture, zeros, RectU16 { x, y: y + h - padding, w, h: padding })?;
        clear_rect(context, gpu, texture, zeros, RectU16 { x, y: y + padding, w: padding, h: h - 2 * padding })?;
        clear_rect(
            context,
            gpu,
            texture,
            zeros,
            RectU16 { x: x + w - padding, y: y + padding, w: padding, h: h - 2 * padding },
        )
    } else {
        (0..h).step_by(64).try_for_each(|row| {
            clear_rect(context, gpu, texture, zeros, RectU16 { x, y: y + row, w, h: (h - row).min(64) })
        })
    }
}

impl DynamicTexture {
    pub(crate) fn new(size: Size, pixel_type: TexturePixelType) -> Self {
        DynamicTexture {
            size,
            pixel_format: pixel_type,
            allocator: AtlasAllocator::new(size2(size.width as i32, size.height as i32)),
            bins: HashMap::default(),
            max_id: None,
            images_to_upload: HashMap::default(),
            copies: HashMap::default(),
            texture: None,
        }
    }

    /// The page's texture in the context's store, from the first upload.
    pub(crate) fn texture(&self) -> Option<&Texture> {
        self.texture.as_ref()
    }

    pub(crate) fn size(&self) -> Size {
        self.size
    }

    pub(crate) fn pixel_format(&self) -> TexturePixelType {
        self.pixel_format
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.bins.is_empty()
    }

    /// The rectangle of the bin with id `id`, if it has one.
    pub(crate) fn bin(&self, id: DynamicTextureBinId) -> Option<RectU16> {
        self.bins.get(&id).map(|bin| bin.rectangle)
    }

    /// Reserves a bin of `size`, or another reference to the bin with `id` if
    /// it has one. `None` asks for a new bin with a fresh id. The handle needs
    /// an upload when its bin is new.
    pub(crate) fn reserve_size(&mut self, size: Size, id: Option<DynamicTextureBinId>) -> Option<TextureHandle> {
        if let Some(id) = id
            && let Some(bin) = self.bins.get_mut(&id)
        {
            bin.refcount += 1;
            return Some(TextureHandle { id, rectangle: bin.rectangle, needs_upload: false });
        }
        let id = match id {
            Some(id) => id,
            None => match self.max_id {
                Some(max_id) => max_id.next()?,
                None => DynamicTextureBinId::first(),
            },
        };
        let width = u16::try_from(size.width).ok()?;
        let height = u16::try_from(size.height).ok()?;
        let allocation = self.allocator.allocate(size2(i32::from(width), i32::from(height)))?;
        self.max_id = Some(self.max_id.map_or(id, |max_id| max_id.max(id)));
        // The allocation can be taller than asked for; the bin is the size
        // asked for, at its corner.
        let min = allocation.rectangle.min;
        let rectangle = RectU16 { x: min.x as u16, y: min.y as u16, w: width, h: height };
        self.bins.insert(id, Bin { alloc_id: allocation.id, rectangle, refcount: 1 });
        Some(TextureHandle { id, rectangle, needs_upload: true })
    }

    pub(crate) fn add_image(
        &mut self,
        pixel_data: Vec<u8>,
        image_size: Size,
        id: Option<DynamicTextureBinId>,
    ) -> Option<TextureHandle> {
        let mut tex_handle = self.reserve_size(image_size, id)?;
        if tex_handle.is_upload_needed() {
            self.upload_image(pixel_data, &mut tex_handle);
        }
        Some(tex_handle)
    }

    /// Queues `pixel_data`, the pixels of the handle's rectangle, for the
    /// frame's next upload.
    pub(crate) fn upload_image(&mut self, pixel_data: Vec<u8>, tex_handle: &mut TextureHandle) {
        let rect = tex_handle.rectangle;
        debug_assert_eq!(pixel_data.len(), usize::from(rect.w) * usize::from(rect.h) * pixel_stride(self.pixel_format));
        self.queue(tex_handle, QueuedPixels::Bytes(pixel_data));
    }

    /// Queues `glyph`'s bitmap, `padding` pixels in from the corner of the
    /// handle's rectangle, for the frame's next upload.
    pub(crate) fn upload_glyph(&mut self, glyph: Arc<Glyph>, padding: u16, tex_handle: &mut TextureHandle) {
        self.queue(tex_handle, QueuedPixels::Glyph { glyph, padding });
    }

    /// Queues a transparent clear for a newly allocated bin.
    pub(crate) fn upload_clear(&mut self, padding: u16, tex_handle: &mut TextureHandle) {
        self.queue(tex_handle, QueuedPixels::Transparent { padding });
    }

    fn queue(&mut self, tex_handle: &mut TextureHandle, pixels: QueuedPixels) {
        self.images_to_upload.entry(tex_handle.id).or_insert((tex_handle.rectangle, pixels));
        tex_handle.needs_upload = false;
    }

    /// Queues new pixels for the bin with id `id`, replacing any still
    /// queued for it: a same-size image update.
    pub(crate) fn queue_upload(&mut self, id: DynamicTextureBinId, rect: RectU16, data: Vec<u8>) {
        self.copies.remove(&id);
        self.images_to_upload.insert(id, (rect, QueuedPixels::Bytes(data)));
    }

    /// Queues a transparent clear for an existing bin, replacing any pending
    /// upload or GPU copy.
    pub(crate) fn clear_image(&mut self, id: DynamicTextureBinId, rect: RectU16, padding: u16) {
        self.copies.remove(&id);
        self.images_to_upload.insert(id, (rect, QueuedPixels::Transparent { padding }));
    }

    /// Queues a GPU copy for `id`, discarding any superseded CPU pixel upload
    /// while preserving a pending padding clear.
    pub(crate) fn queue_frame(
        &mut self,
        id: DynamicTextureBinId,
        rect: RectU16,
        frame: &Arc<ImageFrame>,
        padding: u16,
        pattern: bool,
    ) {
        let ImageFrame::Texture { region, .. } = frame.as_ref() else { return };
        if matches!(self.images_to_upload.get(&id), Some((_, QueuedPixels::Bytes(_)))) {
            self.images_to_upload.remove(&id);
        }
        let mut copies = Vec::new();
        copy_regions(&mut copies, rect, region, padding, pattern);
        self.copies.insert(id, (Arc::clone(frame), copies));
    }

    #[cfg(test)]
    pub(crate) fn queued_copies(&self, id: DynamicTextureBinId) -> Option<&[TextureCopy]> {
        self.copies.get(&id).map(|(_, copies)| copies.as_slice())
    }

    /// The pixels queued for the frame's next upload, by handle id.
    #[cfg(test)]
    pub(crate) fn queued_uploads(&self) -> &HashMap<DynamicTextureBinId, (RectU16, QueuedPixels)> {
        &self.images_to_upload
    }

    /// Makes the GPU texture on first use and uploads the queued images.
    pub(crate) fn upload(&mut self, gpu: &mut dyn Gpu, context: &mut Context) {
        if self.texture.is_none() {
            let texture = context.add_texture_with(|texture| {
                texture.set_size(texture_size(self.size));
                texture.set_format(texture_format(self.pixel_format, TextureChannelDataType::UnsignedByte));
                texture.set_sampler(SamplerState {
                    filter: TextureFilterType::Linear,
                    wrap_u: TextureWrapType::Clamp,
                    wrap_v: TextureWrapType::Clamp,
                    ..SamplerState::default()
                });
            });
            if let Err(error) = context.create_texture(gpu, &texture) {
                context.fail(format!("Making an atlas texture failed: {error}"));
                return;
            }
            self.texture = Some(texture);
        }
        let Some(texture) = self.texture.as_ref() else {
            return;
        };
        if self.images_to_upload.is_empty() && self.copies.is_empty() {
            return;
        }
        // 1. Clear dynamic/native-copy bins first so GPU copies see zeroed
        //    padding and large video frames are not staged on the CPU.
        let mut zeros = Vec::new();
        let mut transparent = Vec::new();
        let mut pending = Vec::new();
        for (&id, (rect, pixels)) in &self.images_to_upload {
            match pixels {
                QueuedPixels::Transparent { padding } => transparent.push((id, *rect, *padding)),
                QueuedPixels::Bytes(_) | QueuedPixels::Glyph { .. } => {
                    pending.push(PendingBin { id, rect: *rect, bounds: Bounds::from_rect(*rect) });
                }
            }
        }
        for (id, rect, padding) in transparent {
            let border_only = self.copies.contains_key(&id);
            if let Err(error) = clear_bin(context, gpu, texture, &mut zeros, rect, padding, border_only) {
                context.fail(format!("Clearing an atlas bin failed: {error}"));
            } else {
                self.images_to_upload.remove(&id);
            }
        }

        // 2. Coalesce newly queued pixel uploads into non-overlapping regions
        //    so bursts of packed glyphs/images upload in a few GPU calls.
        if !pending.is_empty() {
            let bpp = pixel_stride(self.pixel_format);
            let mut staging = Vec::new();
            let batches = if pending.len() == 1 {
                vec![UploadBatch { bounds: pending[0].bounds, bins: 0..1 }]
            } else {
                let pending_bounds =
                    pending.iter().map(|item| item.bounds).reduce(Bounds::union).unwrap_or(pending[0].bounds);
                let mut obstacles: Vec<Bounds> = self
                    .bins
                    .iter()
                    .filter(|(id, _)| {
                        !matches!(
                            self.images_to_upload.get(id),
                            Some((_, QueuedPixels::Bytes(_) | QueuedPixels::Glyph { .. }))
                        )
                    })
                    .map(|(_, bin)| Bounds::from_rect(bin.rectangle))
                    .filter(|b| b.intersects(pending_bounds))
                    .collect();
                plan_upload_batches(&mut pending, &mut obstacles, bpp)
            };

            for batch in batches {
                let batch_bins = &pending[batch.bins];
                let result = if let [item] = batch_bins
                    && let Some((_, QueuedPixels::Bytes(data))) = self.images_to_upload.get(&item.id)
                {
                    context.upload_texture_region(
                        gpu,
                        texture,
                        data,
                        texture_size(Size::new(u32::from(item.rect.w), u32::from(item.rect.h))),
                        u32::from(item.rect.x),
                        u32::from(item.rect.y),
                    )
                } else {
                    let width = batch.bounds.width() as usize;
                    let height = batch.bounds.height() as usize;
                    let dst_row_bytes = width.saturating_mul(bpp);
                    staging.clear();
                    staging.resize(dst_row_bytes.saturating_mul(height), 0);
                    batch_bins
                        .iter()
                        .try_for_each(|item| match self.images_to_upload.get(&item.id) {
                            Some((_, pixels)) => {
                                blit_queued(&mut staging, dst_row_bytes, batch.bounds, item.rect, pixels, bpp)
                            }
                            None => Ok(()),
                        })
                        .and_then(|()| {
                            context.upload_texture_region(
                                gpu,
                                texture,
                                &staging,
                                mln_gfx::Size::new(batch.bounds.width(), batch.bounds.height()),
                                batch.bounds.x0,
                                batch.bounds.y0,
                            )
                        })
                };

                if let Err(error) = result {
                    context.fail(format!("Uploading to an atlas texture failed: {error}"));
                } else {
                    for item in batch_bins {
                        self.images_to_upload.remove(&item.id);
                    }
                }
            }
        }
        if let Some(dest) = context.gpu_texture(texture).map(|t| t.id()) {
            // Group ready copies by source texture so each producer texture
            // takes one GPU copy call (one wait, barrier/encoder, and lease).
            type CopyEntry = (DynamicTextureBinId, Arc<ImageFrame>, Vec<TextureCopy>);
            let mut deferred = HashMap::default();
            let mut batches: Vec<(GpuImage, Vec<TextureCopy>, Vec<CopyEntry>)> = Vec::new();
            for (id, (frame, regions)) in self.copies.drain() {
                if self.images_to_upload.contains_key(&id) {
                    deferred.insert(id, (frame, regions));
                    continue;
                }
                let ImageFrame::Texture { source, .. } = frame.as_ref() else { continue };
                if let Some((_, batched, entries)) = batches.iter_mut().find(|(s, _, _)| s.ptr_eq(source)) {
                    batched.extend_from_slice(&regions);
                    entries.push((id, frame, regions));
                } else {
                    batches.push((source.clone(), regions.clone(), vec![(id, frame, regions)]));
                }
            }
            self.copies = deferred;
            for (source, regions, entries) in batches {
                if let Err(error) = gpu.write_texture_from_gpu(dest, &source, &regions) {
                    context.fail(format!("Copying a dynamic image failed: {error}"));
                    // Retain transient failures for retry on the next frame;
                    // permanent invalid/unsupported frames would fail every frame.
                    if !matches!(
                        error.kind(),
                        mln_gfx::gpu::GpuErrorKind::Invalid(_) | mln_gfx::gpu::GpuErrorKind::Unsupported(_)
                    ) {
                        for (id, frame, bin_regions) in entries {
                            self.copies.insert(id, (frame, bin_regions));
                        }
                    }
                }
            }
        }
    }

    /// Releases `tex_handle`'s bin; true when that was its last reference.
    pub(crate) fn remove_texture(&mut self, tex_handle: &TextureHandle) -> bool {
        let Some(bin) = self.bins.get_mut(&tex_handle.id) else {
            return false;
        };
        bin.refcount -= 1;
        if bin.refcount > 0 {
            return false;
        }
        let alloc_id = bin.alloc_id;
        self.bins.remove(&tex_handle.id);
        self.allocator.deallocate(alloc_id);
        self.images_to_upload.remove(&tex_handle.id);
        self.copies.remove(&tex_handle.id);
        true
    }

    /// Drops any queued GPU-to-GPU copies so their source textures release
    /// immediately on context loss.
    pub(crate) fn clear_copies(&mut self) {
        self.copies.clear();
    }
}

#[cfg(test)]
mod tests {
    use mln_gfx::gpu::GpuError;

    use super::*;
    use crate::draw::fake_gpu::FakeGpu;
    use crate::text::glyph::GlyphBitmap;

    #[rstest::rstest]
    #[case::creation(true)]
    #[case::upload(false)]
    fn an_atlas_page_retries_its_pixels_after_a_gpu_failure(#[case] creation: bool) {
        let mut gpu = FakeGpu::default();
        let mut context = Context::new(*gpu.caps());
        let mut page = DynamicTexture::new(Size::new(64, 64), TexturePixelType::Alpha);
        page.add_image(vec![42; 64], Size::new(8, 8), None).unwrap();
        page.add_image(vec![24; 64], Size::new(8, 8), None).unwrap();

        let error = Some(GpuError::out_of_memory("atlas"));
        if creation {
            gpu.next_texture_creation_error = error;
        } else {
            gpu.next_texture_write_error = error;
        }
        page.upload(&mut gpu, &mut context);
        assert!(context.device().take_failure().is_some());
        // Both adjacent bins coalesce into one upload, so a write failure
        // retains both for retry on the next frame.
        assert_eq!(page.queued_uploads().len(), 2);

        page.upload(&mut gpu, &mut context);
        assert!(!context.device().failed());
        assert!(page.queued_uploads().is_empty());
        assert_eq!(context.stats().texture_update_bytes, 128);
    }

    /// Reconstructs an atlas page's pixel buffer from recorded GPU writes.
    fn apply_writes(
        size: Size,
        bpp: usize,
        canvas: &mut [u8],
        writes: &[(mln_gfx::gpu::TextureId, TextureRegion, Vec<u8>)],
    ) {
        let row_bytes = size.width as usize * bpp;
        for (_, region, data) in writes {
            let src_row_bytes = region.size.width as usize * bpp;
            blit_rows(
                canvas,
                row_bytes,
                (region.x as usize * bpp, region.y as usize),
                data,
                src_row_bytes,
                src_row_bytes,
                region.size.height as usize,
            );
        }
    }

    fn test_alpha_glyph(code: u16, w: u32, h: u32, fill: u8) -> Arc<Glyph> {
        Arc::new(Glyph {
            id: crate::text::glyph::GlyphID::new(code),
            bitmap: GlyphBitmap::Alpha(mln_style::bitmap::AlphaImage::from_vec(
                Size::new(w, h),
                vec![fill; (w * h) as usize],
            )),
            metrics: crate::text::glyph::GlyphMetrics { width: w, height: h, ..Default::default() },
        })
    }

    #[test]
    fn coalesces_shelf_packed_glyphs_into_one_upload_with_exact_padded_pixels() {
        let mut gpu = FakeGpu::default();
        gpu.record_texture_writes();
        let mut context = Context::new(*gpu.caps());
        let page_size = Size::new(128, 128);
        let mut page = DynamicTexture::new(page_size, TexturePixelType::Alpha);

        let mut handles = Vec::new();
        for i in 0..24u16 {
            let mut handle = page.reserve_size(Size::new(20, 20), None).expect("bin");
            let glyph = test_alpha_glyph(i, 16, 16, (i + 1) as u8);
            page.upload_glyph(glyph, 2, &mut handle);
            handles.push((handle, (i + 1) as u8));
        }

        page.upload(&mut gpu, &mut context);
        assert!(!context.device().failed());
        assert!(page.queued_uploads().is_empty());

        let writes = gpu.take_texture_writes();
        assert_eq!(writes.len(), 1, "24 shelf-packed glyphs should coalesce into 1 upload");

        let mut canvas = vec![0u8; (page_size.width * page_size.height) as usize];
        apply_writes(page_size, 1, &mut canvas, &writes);
        let stride = page_size.width as usize;
        for (handle, fill) in handles {
            let r = handle.rectangle();
            for y in 0..r.h {
                for x in 0..r.w {
                    let expected = if (2..r.w - 2).contains(&x) && (2..r.h - 2).contains(&y) { fill } else { 0 };
                    let got = canvas[(usize::from(r.y + y)) * stride + usize::from(r.x + x)];
                    assert_eq!(got, expected, "mismatch at bin ({},{}) offset ({x},{y})", r.x, r.y);
                }
            }
        }
    }

    #[test]
    fn incremental_shelf_uploads_never_overwrite_existing_live_bins() {
        let mut gpu = FakeGpu::default();
        gpu.record_texture_writes();
        let mut context = Context::new(*gpu.caps());
        let page_size = Size::new(128, 128);
        let mut page = DynamicTexture::new(page_size, TexturePixelType::Alpha);

        // Frame 1: pack 3 bins on shelf 0 with sentinel pixel values.
        let mut live = Vec::new();
        for i in 0..3u8 {
            let fill = 100 + i;
            let h = page.add_image(vec![fill; 24 * 24], Size::new(24, 24), None).expect("live bin");
            live.push((h, fill));
        }
        page.upload(&mut gpu, &mut context);
        let first_writes = gpu.take_texture_writes();
        assert_eq!(first_writes.len(), 1);
        let mut canvas = vec![0u8; (page_size.width * page_size.height) as usize];
        apply_writes(page_size, 1, &mut canvas, &first_writes);

        // Frame 2: fill the remainder of shelf 0 plus all of shelves 1 and 2.
        let mut added = Vec::new();
        for i in 0..12u8 {
            let fill = 200 + i;
            let h = page.add_image(vec![fill; 24 * 24], Size::new(24, 24), None).expect("new bin");
            added.push((h, fill));
        }
        page.upload(&mut gpu, &mut context);
        let second_writes = gpu.take_texture_writes();
        assert!(second_writes.len() <= 2, "expected at most 2 coalesced uploads, got {}", second_writes.len());

        // Verify no Frame 2 write region overlaps any Frame 1 live bin.
        for (_, region, _) in &second_writes {
            let write_bounds = Bounds {
                x0: region.x,
                y0: region.y,
                x1: region.x + region.size.width,
                y1: region.y + region.size.height,
            };
            for (h, _) in &live {
                assert!(
                    !write_bounds.intersects(Bounds::from_rect(*h.rectangle())),
                    "write {write_bounds:?} overlapped live bin {:?}",
                    h.rectangle()
                );
            }
        }

        apply_writes(page_size, 1, &mut canvas, &second_writes);
        let stride = page_size.width as usize;
        for (h, fill) in live.into_iter().chain(added) {
            let r = h.rectangle();
            for y in 0..r.h {
                for x in 0..r.w {
                    assert_eq!(canvas[usize::from(r.y + y) * stride + usize::from(r.x + x)], fill);
                }
            }
        }
    }

    #[test]
    fn sparse_opposite_corner_bins_stay_separate_instead_of_uploading_empty_atlas() {
        let mut pending = vec![
            PendingBin {
                id: DynamicTextureBinId::new(1).unwrap(),
                rect: RectU16 { x: 0, y: 0, w: 16, h: 16 },
                bounds: Bounds { x0: 0, y0: 0, x1: 16, y1: 16 },
            },
            PendingBin {
                id: DynamicTextureBinId::new(2).unwrap(),
                rect: RectU16 { x: 1008, y: 1008, w: 16, h: 16 },
                bounds: Bounds { x0: 1008, y0: 1008, x1: 1024, y1: 1024 },
            },
        ];
        let batches = plan_upload_batches(&mut pending, &mut [], 4);
        assert_eq!(batches.len(), 2, "opposite-corner 16×16 bins must not coalesce into a 1024×1024 upload");
        assert_eq!(batches[0], UploadBatch { bounds: Bounds { x0: 0, y0: 0, x1: 16, y1: 16 }, bins: 0..1 });
        assert_eq!(batches[1], UploadBatch { bounds: Bounds { x0: 1008, y0: 1008, x1: 1024, y1: 1024 }, bins: 1..2 });
    }

    #[test]
    fn distant_small_bin_does_not_hitchhike_onto_large_dense_batch() {
        // Combined fill density exceeds 50%, so only the per-merge added-waste
        // limit keeps the distant small bin from forcing a tall empty span.
        let mut pending = vec![
            PendingBin {
                id: DynamicTextureBinId::new(1).unwrap(),
                rect: RectU16 { x: 0, y: 0, w: 512, h: 256 },
                bounds: Bounds { x0: 0, y0: 0, x1: 512, y1: 256 },
            },
            PendingBin {
                id: DynamicTextureBinId::new(2).unwrap(),
                rect: RectU16 { x: 0, y: 400, w: 16, h: 16 },
                bounds: Bounds { x0: 0, y0: 400, x1: 16, y1: 416 },
            },
        ];
        let batches = plan_upload_batches(&mut pending, &mut [], 4);
        assert_eq!(batches.len(), 2);
    }

    #[test]
    fn failed_batch_retries_while_succeeding_batch_completes() {
        let mut gpu = FakeGpu::default();
        gpu.record_texture_writes();
        let mut context = Context::new(*gpu.caps());
        let mut page = DynamicTexture::new(Size::new(1024, 1024), TexturePixelType::Rgba);

        // Place an obstacle between two small queued regions so they form two
        // separate batches.
        let left = page.add_image(vec![1; 16 * 16 * 4], Size::new(16, 16), None).unwrap();
        let blocker = page.add_image(vec![2; 16 * 16 * 4], Size::new(16, 16), None).unwrap();
        let right = page.add_image(vec![3; 16 * 16 * 4], Size::new(16, 16), None).unwrap();
        page.upload(&mut gpu, &mut context);
        let _ = gpu.take_texture_writes();

        // Queue updates on `left` and `right` only; `blocker` sits in between.
        page.queue_upload(left.id(), *left.rectangle(), vec![7; 16 * 16 * 4]);
        page.queue_upload(right.id(), *right.rectangle(), vec![9; 16 * 16 * 4]);
        let _ = blocker;

        gpu.next_texture_write_error = Some(GpuError::out_of_memory("first batch"));
        page.upload(&mut gpu, &mut context);
        assert!(context.device().take_failure().is_some());
        assert_eq!(page.queued_uploads().len(), 1, "only the failed batch stays queued");
        assert_eq!(gpu.take_texture_writes().len(), 1, "the second batch succeeded");

        page.upload(&mut gpu, &mut context);
        assert!(!context.device().failed());
        assert!(page.queued_uploads().is_empty());
        assert_eq!(gpu.take_texture_writes().len(), 1);
    }

    #[test]
    fn coalesces_rgba_images_and_color_glyphs_while_respecting_transparent_clear_bins() {
        let mut gpu = FakeGpu::default();
        gpu.record_texture_writes();
        let mut context = Context::new(*gpu.caps());
        let page_size = Size::new(128, 128);
        let mut page = DynamicTexture::new(page_size, TexturePixelType::Rgba);

        let img_pixel = [10u8, 20, 30, 255];
        let glyph_pixel = [200u8, 100, 50, 255];
        let h_img = page.add_image(img_pixel.repeat(16 * 16), Size::new(16, 16), None).expect("image");

        let mut h_clear = page.reserve_size(Size::new(16, 16), None).expect("clear bin");
        page.upload_clear(2, &mut h_clear);

        let mut h_glyph = page.reserve_size(Size::new(16, 16), None).expect("color glyph");
        let color_glyph = Arc::new(Glyph {
            id: crate::text::glyph::GlyphID::new(1),
            bitmap: GlyphBitmap::Color(mln_style::bitmap::PremultipliedImage::from_vec(
                Size::new(12, 12),
                glyph_pixel.repeat(12 * 12),
            )),
            metrics: crate::text::glyph::GlyphMetrics { width: 12, height: 12, ..Default::default() },
        });
        page.upload_glyph(color_glyph, 2, &mut h_glyph);

        let h_img2 = page.add_image([40u8, 50, 60, 255].repeat(16 * 16), Size::new(16, 16), None).expect("image2");

        page.upload(&mut gpu, &mut context);
        assert!(!context.device().failed());
        assert!(page.queued_uploads().is_empty());

        let writes = gpu.take_texture_writes();
        // 1 clear write for h_clear + 1 single-bin write for h_img (separated
        // by h_clear) + 1 coalesced write for (h_glyph + h_img2) = 3 total.
        assert_eq!(writes.len(), 3, "expected 1 clear + 2 pixel writes around clear obstacle, got {}", writes.len());

        let mut canvas = vec![0xEEu8; (page_size.width * page_size.height * 4) as usize];
        apply_writes(page_size, 4, &mut canvas, &writes);
        let pixel_at = |x: u16, y: u16| -> &[u8] {
            let i = (usize::from(y) * page_size.width as usize + usize::from(x)) * 4;
            &canvas[i..i + 4]
        };

        assert_eq!(pixel_at(h_img.rectangle().x + 5, h_img.rectangle().y + 5), img_pixel);
        assert_eq!(pixel_at(h_clear.rectangle().x + 5, h_clear.rectangle().y + 5), [0, 0, 0, 0]);
        assert_eq!(pixel_at(h_glyph.rectangle().x + 1, h_glyph.rectangle().y + 1), [0, 0, 0, 0]);
        assert_eq!(pixel_at(h_glyph.rectangle().x + 2, h_glyph.rectangle().y + 2), glyph_pixel);
        assert_eq!(pixel_at(h_glyph.rectangle().x + 13, h_glyph.rectangle().y + 13), glyph_pixel);
        assert_eq!(pixel_at(h_glyph.rectangle().x + 14, h_glyph.rectangle().y + 14), [0, 0, 0, 0]);
        assert_eq!(pixel_at(h_img2.rectangle().x + 5, h_img2.rectangle().y + 5), [40, 50, 60, 255]);
    }

    #[test]
    fn border_only_transparent_clear_for_gpu_copy_is_not_overwritten_by_coalesced_uploads() {
        struct StubImage;
        impl mln_gfx::gpu::GpuImageSource for StubImage {}

        let mut gpu = FakeGpu::default();
        gpu.record_texture_writes();
        let mut context = Context::new(*gpu.caps());
        let page_size = Size::new(128, 128);
        let mut page = DynamicTexture::new(page_size, TexturePixelType::Rgba);

        let left_px = [10u8, 20, 30, 255];
        let right1_px = [40u8, 50, 60, 255];
        let right2_px = [70u8, 80, 90, 255];

        let h_left = page.add_image(left_px.repeat(16 * 16), Size::new(16, 16), None).expect("left");
        let mut h_copy = page.reserve_size(Size::new(16, 16), None).expect("copy bin");
        page.upload_clear(2, &mut h_copy);
        let frame = Arc::new(ImageFrame::texture(
            GpuImage::new(StubImage),
            TextureRegion { x: 0, y: 0, size: mln_gfx::Size::new(12, 12) },
        ));
        page.queue_frame(h_copy.id(), *h_copy.rectangle(), &frame, 2, false);
        let h_right1 = page.add_image(right1_px.repeat(16 * 16), Size::new(16, 16), None).expect("right1");
        let h_right2 = page.add_image(right2_px.repeat(16 * 16), Size::new(16, 16), None).expect("right2");

        page.upload(&mut gpu, &mut context);
        assert!(!context.device().failed());
        assert!(page.queued_uploads().is_empty());
        assert!(page.queued_copies(h_copy.id()).is_none());

        let writes = gpu.take_texture_writes();
        // 4 border-only clear strips for h_copy + 1 write for h_left + 1 coalesced write for (h_right1, h_right2).
        assert_eq!(writes.len(), 6, "expected 4 border clears + 2 pixel writes around copy bin, got {}", writes.len());

        let sentinel = [0xEEu8; 4];
        let mut canvas = sentinel.repeat((page_size.width * page_size.height) as usize);
        apply_writes(page_size, 4, &mut canvas, &writes);
        let pixel_at = |x: u16, y: u16| -> &[u8] {
            let i = (usize::from(y) * page_size.width as usize + usize::from(x)) * 4;
            &canvas[i..i + 4]
        };

        let r = h_copy.rectangle();
        for y in 0..r.h {
            for x in 0..r.w {
                let expected = if (2..r.w - 2).contains(&x) && (2..r.h - 2).contains(&y) { sentinel } else { [0; 4] };
                assert_eq!(pixel_at(r.x + x, r.y + y), expected, "copy bin mismatch at ({x},{y})");
            }
        }
        assert_eq!(pixel_at(h_left.rectangle().x + 5, h_left.rectangle().y + 5), left_px);
        assert_eq!(pixel_at(h_right1.rectangle().x + 5, h_right1.rectangle().y + 5), right1_px);
        assert_eq!(pixel_at(h_right2.rectangle().x + 5, h_right2.rectangle().y + 5), right2_px);
    }

    #[test]
    fn bin_ids_are_nonzero_and_do_not_wrap() {
        assert!(DynamicTextureBinId::new(0).is_none());
        assert_eq!(DynamicTextureBinId::new(u32::MAX).unwrap().next(), None);
    }

    #[test]
    fn reserve_size_allocates_fresh_ids_and_reuses_explicit_ids() {
        let mut texture = DynamicTexture::new(Size::new(64, 64), TexturePixelType::Alpha);
        let size = Size::new(8, 8);
        let first = texture.reserve_size(size, None).expect("first bin");
        let second = texture.reserve_size(size, None).expect("second bin");
        let reused = texture.reserve_size(size, Some(first.id())).expect("existing bin");

        assert_eq!(first.id(), DynamicTextureBinId::new(1).unwrap());
        assert_eq!(second.id(), DynamicTextureBinId::new(2).unwrap());
        assert_eq!(reused.id(), first.id());
        assert!(!reused.is_upload_needed());
        assert_eq!(reused.rectangle(), first.rectangle());
    }

    #[test]
    fn an_atlas_page_retries_gpu_copies_after_a_transient_failure() {
        struct StubImage;
        impl mln_gfx::gpu::GpuImageSource for StubImage {}

        let mut gpu = FakeGpu::default();
        let mut context = Context::new(*gpu.caps());
        let mut page = DynamicTexture::new(Size::new(64, 64), TexturePixelType::Rgba);
        let bin = page.reserve_size(Size::new(12, 12), None).unwrap();
        let frame = Arc::new(ImageFrame::texture(
            GpuImage::new(StubImage),
            TextureRegion { x: 0, y: 0, size: mln_gfx::Size::new(8, 8) },
        ));
        page.queue_frame(bin.id(), *bin.rectangle(), &frame, 2, false);

        gpu.next_texture_write_error = Some(GpuError::out_of_memory("copy"));
        page.upload(&mut gpu, &mut context);
        assert!(context.device().take_failure().is_some());
        assert!(page.queued_copies(bin.id()).is_some());

        page.upload(&mut gpu, &mut context);
        assert!(!context.device().failed());
        assert!(page.queued_copies(bin.id()).is_none());
    }
}
