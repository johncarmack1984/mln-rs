//! The drapes: a texture for each terrain tile and stack of draped layers,
//! which the stack's layers draw into, flat, as a small frame of their own,
//! and which the tile's draw of the stack samples.
//!
//! A drape draws the frame's layers with the map's camera, so zoom, bearing and
//! line widths are the map's, through a projection of the tile's square of the
//! world onto its texture ([`TransformParameters::for_drape`]). On the globe
//! the camera is the map's on Mercator ([`View::mercator`]), so the layers draw
//! as flat as on a Mercator map, but size what they size in pixels at the
//! globe's pixel scale, as the globe shows it at the equator
//! ([`LayerFrame::pixel_scale`]). A drape draws the tiles over its own tile: on
//! Mercator those of its world copy; on the globe, which has no copies, those
//! of any, in its own, so that near the antimeridian it holds the tiles that
//! the cover puts in the next copy. Each draped layer has draws of its own in
//! each drape of its stack, which the layer makes as it makes the frame's, for
//! the drape's frame ([`RenderLayer::update_drape_draws`]), and which the
//! engine draws with the drape's uniforms, clip masks and stencil. The drapes
//! draw the layer's values of its tiles, which it keeps once for the frame and
//! every drape a tile overlaps.
//!
//! A drape draws again only when what its layers would draw it from differs
//! from what they last drew it from ([`DrapeKey`]), or its side changes;
//! otherwise it keeps its texels. A drape whose layers make no draw has no
//! texture, so a stack that draws nothing in a tile holds no memory there.
//!
//! A drape's side is twice its tile's, or the device's largest texture where
//! that is smaller ([`drape_size`]). Where the map sets a byte cap
//! ([`TerrainOptions::drape_memory_limit`]), it lowers the sides of the tiles
//! farthest from the view's center, last in the cover, where the drapes'
//! textures and the depth and stencil they draw with would hold more; it never
//! drops a tile. The sides are settled before the layers update their draws, so
//! a drape that changes takes its tile's side at once. The cap counts as
//! holding a texture every drape that does, and every drape whose layers draw
//! from something new, which may draw something.
//!
//! A draped layer with a layer opacity below 1 or a layer blend other than
//! `normal` draws as a whole inside each drape, as in 2D
//! ([`LayerComposite`]): into a texture of the drape's side, composited onto
//! the drape. The drapes of a side share one such composite, which each
//! drape's pass uses in turn and which holds textures only in a frame where
//! such a drape draws. A drape with a layer that blends in the shader draws
//! into the composite's frame texture, which is copied into the drape before
//! its mips, so a blend's backdrop is the drape's own texels.
//!
//! [`RenderLayer::update_drape_draws`]: crate::layer::render_layer::RenderLayer::update_drape_draws
//! [`TerrainOptions::drape_memory_limit`]: crate::map::TerrainOptions::drape_memory_limit

use std::sync::Arc;
use std::time::Duration;

use glam::DMat4;
use mln_gfx::gpu::{ColorAttachment, DepthStencilAttachment, Gpu, LoadOp, StoreOp, TargetFormats, TextureFormat};
use mln_gfx::shaders::layer_ubo::GlobalPaintParamsUBO;
use mln_gfx::texture2d::SamplerState;
use mln_gfx::types::{TextureFilterType, TextureWrapType};
use mln_gfx::{Rgba, Size};
use mln_style::expression::GlobalStateMap;
use mln_style::layer::LayerStyle;
use mln_style::sort;
use mln_style::time::Instant;

use super::TerrainCover;
use crate::camera::View;
use crate::draw::context::Context;
use crate::draw::draws::{DrawGroups, DrawOrder, Draws};
use crate::draw::resources::{GpuTexture, attachment_bytes};
use crate::draw::store::Texture;
use crate::layer::layer_drawing::ChangedBuckets;
use crate::layer::layer_type::EvaluatedLayer;
use crate::layer::render_layer::{DrapeTile, FrameSourceTiles, FrameStores, RenderLayer};
use crate::render::clip_masks::ClipMasks;
use crate::render::events::Repaint;
use crate::render::layer_composite::{FrameCopyFormats, LayerComposite};
use crate::render::orchestrator::step_opaque_cutoff;
use crate::render::paint_parameters::{OpenPass, PaintParameters, TransformParameters};
use crate::render::pass::{Pass, Passes};
use crate::render::tile::TileStamp;
use crate::tile::OverscaledTileID;

/// The format of the texture of a drape that holds colors.
const COLOR: TextureFormat = TextureFormat::Rgba8Unorm;
/// The format of the texture of a drape that the surface shades, which holds
/// slopes: shading amplifies their rounding, so 8 bits show as terraces where
/// the DEM is magnified. Of [`COLOR`]'s bytes a texel. Its alpha has only 2
/// bits, so the surface doesn't read coverage from it.
const LIT_COLOR: TextureFormat = TextureFormat::Rgb10a2Unorm;
/// The format of the depth and stencil the drapes draw with.
const DEPTH_STENCIL: TextureFormat = TextureFormat::Depth24PlusStencil8;
/// The most samples the terrain takes of a drape along a pixel's footprint.
const MAX_ANISOTROPY: u8 = 16;
/// How far the map's zoom may drift from a drape's last drawn zoom while
/// actively zooming before the drape redraws; once zoom stops changing, a
/// follow-up frame refines any deferred drapes to the exact zoom.
const ZOOM_DRAPE_STEP: f64 = 0.5;
/// How long zoom may remain unchanged during ongoing camera motion before
/// zoom-deferred drapes treat zoom as settled and refine. Keeps input gaps
/// (e.g. a display refreshing faster than input events arrive) from flushing
/// all deferred drapes mid-motion while still refining when motion pauses.
const ZOOM_SETTLE_DELAY: Duration = Duration::from_millis(100);
/// Maximum number of staggerable drapes (already-textured stale drapes during
/// motion/refinement, tile-arrival redraws, and brand-new child drapes backed
/// by a retired ancestor stand-in) to render in one frame, nearest-tile-first.
const MAX_DRAPES_PER_FRAME: usize = 2;
/// Maximum number of dropped drape textures kept in the recycle pool while
/// terrain is actively panning or zooming.
const MAX_POOLED_TEXTURES: usize = 6;
/// Maximum GPU texture bytes retained for recently dropped off-screen terrain
/// drapes so tiles that briefly leave and re-enter the frustum during panning,
/// orbiting, or pitch changes reuse their rendered textures instead of
/// re-rendering all draped layers and mipmaps.
const MAX_CACHED_DRAPE_BYTES: u64 = 64 << 20;
/// How long off-screen cached drapes stay warm after camera motion pauses
/// before releasing their GPU memory so an idle map retains no extra VRAM.
const CACHE_IDLE_DELAY: Duration = Duration::from_secs(5);
/// Maximum drape side in texels. With terrain tiles capped at 512 px, 2048 px
/// covers 2× displays at native density across a full zoom cycle and keeps 3×
/// displays sharp without allocating 4096² textures.
const MAX_DRAPE_SIZE: u32 = 2048;
/// A drape steps up to the next power of two once the tile's physical screen
/// span exceeds `side * DRAPE_GROW_RATIO` (keeping density ≥0.80× up to
/// [`MAX_DRAPE_SIZE`]), and steps back down only once the span falls below
/// `(side / 2) * DRAPE_SHRINK_RATIO` to avoid boundary thrashing.
const DRAPE_GROW_RATIO: f64 = 1.25;
const DRAPE_SHRINK_RATIO: f64 = 1.1;

#[derive(Clone, Copy, PartialEq)]
struct CameraStamp {
    zoom: f64,
    angle: f64,
    pitch: f64,
    center: [f64; 2],
}

impl CameraStamp {
    fn of(view: &View) -> Self {
        let center = view.center(mln_style::geo::WrapMode::Unwrapped);
        CameraStamp {
            zoom: view.zoom(),
            angle: -view.bearing_rad(),
            pitch: view.pitch(),
            center: [center.latitude(), center.longitude()],
        }
    }
}

const IDENTITY_DRAPE_COORDS: [f32; 4] = [1.0, 0.0, 0.0, 0.0];

/// UV transform `[scale, offset_x, offset_y, 0.0]` mapping `child`'s `[0, 1]`
/// tile UVs into `parent`'s drape texture when `child` is a strict descendant
/// of `parent` (in the same world copy on Mercator, or any copy on the globe).
fn ancestor_drape_coords(child: OverscaledTileID, parent: OverscaledTileID, globe: bool) -> Option<[f32; 4]> {
    if (!globe && child.wrap != parent.wrap) || child.canonical.z <= parent.canonical.z {
        return None;
    }
    if !child.canonical.is_child_of(&parent.canonical) {
        return None;
    }
    let dz = child.canonical.z - parent.canonical.z;
    let factor = 1u32.checked_shl(u32::from(dz))?;
    let scale = 1.0 / factor as f32;
    let offset_x = (child.canonical.x - (parent.canonical.x << dz)) as f32 * scale;
    let offset_y = (child.canonical.y - (parent.canonical.y << dz)) as f32 * scale;
    Some([scale, offset_x, offset_y, 0.0])
}

/// Squared distance in normalized world coordinates from `center` to `tile`'s
/// center, putting mixed-LOD zooms and wrapped copies in a common coordinate
/// space so the redraw budget always prefers nearer tiles.
fn tile_distance_sq(tile: OverscaledTileID, center: (f64, f64), globe: bool) -> f64 {
    let tiles = f64::from(1u32 << tile.canonical.z);
    let tx = f64::from(tile.wrap) + (f64::from(tile.canonical.x) + 0.5) / tiles;
    let ty = (f64::from(tile.canonical.y) + 0.5) / tiles;
    let mut dx = tx - center.0;
    if globe {
        dx = (dx + 0.5).rem_euclid(1.0) - 0.5;
    }
    let dy = ty - center.1;
    dx * dx + dy * dy
}

/// The largest drape side allowed for terrain tiles of `tile_size` pixels at
/// `pixel_ratio` on a device whose textures have at most `max_texture_size`
/// texels a side: `2 × tile_size` on 1× displays, scaling up to `4 × tile_size`
/// (capped at [`MAX_DRAPE_SIZE`]) on high-DPI displays.
pub(crate) fn max_drape_size(tile_size: u16, pixel_ratio: f32, max_texture_size: u32) -> u32 {
    let mult = if pixel_ratio > 1.0 { 4 } else { 2 };
    u32::from(tile_size).saturating_mul(mult).min(MAX_DRAPE_SIZE).min(max_texture_size).max(1)
}

/// Physical screen span in device pixels of `tile` in `view` projected through
/// `proj_matrix` at `pixel_ratio`.
fn tile_physical_span_px(
    view: &View,
    proj_matrix: &DMat4,
    pixel_ratio: f32,
    tile: &crate::tile::UnwrappedTileID,
) -> f64 {
    let tile_matrix = view.tile_matrix(tile);
    let ext = f64::from(mln_style::constants::EXTENT);
    let base_lpx = tile_matrix.x_axis.x.abs() * ext;
    if !base_lpx.is_finite() || base_lpx <= 0.0 {
        return 0.0;
    }

    let t = view.projection_transition();
    // On the globe, Mercator tiles shrink by cos(lat) relative to the map's
    // center latitude.
    let lat_scale = if t > 0.0 {
        let tiles = f64::from(1u32 << tile.canonical.z);
        let y0 = f64::from(tile.canonical.y) / tiles;
        let y1 = (f64::from(tile.canonical.y) + 1.0) / tiles;
        let max_cos_lat = if y0 <= 0.5 && y1 >= 0.5 {
            1.0
        } else {
            let y = if y0 > 0.5 { y0 } else { y1 };
            let lat = 2.0 * (std::f64::consts::PI * (1.0 - 2.0 * y)).exp().atan() - std::f64::consts::FRAC_PI_2;
            lat.cos()
        };
        let center_cos_lat = view.center(mln_style::geo::WrapMode::Unwrapped).latitude().to_radians().cos().max(1e-6);
        1.0 + t * (max_cos_lat / center_cos_lat - 1.0)
    } else {
        1.0
    };

    // In planar perspective views, scale by the tile center's clip-space w on
    // the center-elevation plane (clamped to [0.5, 1.5], since terrain tile
    // LOD already subdivides near tiles as scale doubles). At pitch 0,
    // w == camera_to_center_distance everywhere on screen so panning and
    // rotating never change the span.
    let persp = if t < 1.0 {
        let m = *proj_matrix * tile_matrix;
        let base_w = m.w_axis.w + m.z_axis.w * view.center_altitude();
        let center_w = base_w + (m.x_axis.w + m.y_axis.w) * (ext * 0.5);
        let near = view.near_z().max(1e-6);
        let mercator_persp =
            if center_w <= near { 1.5 } else { (view.camera_to_center_distance() / center_w).clamp(0.5, 1.5) };
        1.0 + (1.0 - t) * (mercator_persp - 1.0)
    } else {
        1.0
    };

    base_lpx * lat_scale * persp * f64::from(pixel_ratio.max(0.0))
}

/// Target power-of-two drape side for a tile whose physical screen span is
/// `physical_px`, preserving `current_side` inside the hysteresis band to
/// avoid boundary thrashing.
fn drape_size_for_span(
    tile_size: u16,
    pixel_ratio: f32,
    physical_px: f64,
    current_side: Option<u32>,
    max_texture_size: u32,
) -> u32 {
    let max_side = max_drape_size(tile_size, pixel_ratio, max_texture_size);
    // Keep at least 2× `tile_size` as the baseline drape floor so bilinear
    // resampling across 3D terrain slopes and globe curvature stays sharp on
    // 1× displays.
    let min_side = u32::from(tile_size).saturating_mul(2).min(max_side).max(1);
    if !physical_px.is_finite() || physical_px <= 0.0 {
        return min_side;
    }
    if let Some(current) = current_side {
        let mut side = current.clamp(min_side, max_side);
        while side < max_side && physical_px > f64::from(side) * DRAPE_GROW_RATIO {
            side = side.saturating_mul(2).min(max_side);
        }
        while side > min_side && physical_px <= f64::from(side / 2) * DRAPE_SHRINK_RATIO {
            side = (side / 2).max(min_side);
        }
        return side;
    }
    let mut side = min_side;
    while side < max_side && physical_px > f64::from(side) * DRAPE_GROW_RATIO {
        side = side.saturating_mul(2).min(max_side);
    }
    side
}

/// The most texels a side of a surface-lit hillshade drape of terrain tiles of
/// `tile_size` pixels: `tile_size`, capped to `max_texture_size`.
fn lit_drape_size(tile_size: u16, max_texture_size: u32) -> u32 {
    u32::from(tile_size).min(max_texture_size).max(1)
}

/// The bytes of a drape's texture of `side` texels a side, plain or
/// surface-lit, whose formats take the same, with its mips,
/// as [`Texture2D::bytes`](crate::draw::texture2d::Texture2D::bytes)
/// counts them.
fn texture_bytes(side: u32) -> u64 {
    let bytes = attachment_bytes(Size::new(side, side), COLOR);
    bytes + bytes / 3
}

/// The bytes held by plain drapes (at `sizes[i]`) and surface-lit drapes (at
/// `sizes[i].min(largest_lit)`), plus one depth-stencil attachment per distinct
/// side in use.
fn held_bytes_with_lit(
    sizes: &[u32],
    held_plain: &[usize],
    held_lit: &[usize],
    largest_lit: u32,
    sides: &mut Vec<u32>,
) -> u64 {
    sides.clear();
    let mut bytes = 0u64;
    for i in 0..sizes.len() {
        let size = sizes[i];
        let plain = held_plain[i];
        if plain > 0 {
            bytes = bytes.saturating_add((plain as u64).saturating_mul(texture_bytes(size)));
            if !sides.contains(&size) {
                sides.push(size);
            }
        }
        let lit = held_lit[i];
        if lit > 0 {
            let lit_side = size.min(largest_lit);
            bytes = bytes.saturating_add((lit as u64).saturating_mul(texture_bytes(lit_side)));
            if !sides.contains(&lit_side) {
                sides.push(lit_side);
            }
        }
    }
    let ds: u64 = sides.iter().map(|&side| attachment_bytes(Size::new(side, side), DEPTH_STENCIL)).sum();
    bytes.saturating_add(ds)
}

/// Lowers `sizes`, nearest the view's center first, until plain and surface-lit
/// drapes hold at most `cap` bytes ([`held_bytes_with_lit`]).
fn cap_sizes_with_lit(
    sizes: &mut [u32],
    held_plain: &[usize],
    held_lit: &[usize],
    largest_lit: u32,
    cap: u64,
    sides: &mut Vec<u32>,
) {
    let mut limit = sizes.iter().copied().max().unwrap_or(0);
    while held_bytes_with_lit(sizes, held_plain, held_lit, largest_lit, sides) > cap && limit > 1 {
        let lower = limit / 2;
        for tile in (0..sizes.len()).rev() {
            if sizes[tile] > lower {
                sizes[tile] = lower;
                if held_bytes_with_lit(sizes, held_plain, held_lit, largest_lit, sides) <= cap {
                    return;
                }
            }
        }
        limit = lower;
    }
}

/// The bytes that the drapes of tiles whose drapes take `sizes` hold, where
/// `held` drapes of each tile have a texture, with a depth and stencil of
/// each side they have.
#[cfg(test)]
fn held_bytes(sizes: &[u32], held: &[usize]) -> u64 {
    let no_lit = vec![0usize; sizes.len()];
    let mut sides = Vec::new();
    held_bytes_with_lit(sizes, held, &no_lit, 0, &mut sides)
}

/// Lowers `sizes`, each the side of the drapes of a tile of which `held`
/// have a texture, nearest the view's center first, until they hold at
/// most `cap` bytes ([`held_bytes`]): the largest side allowed halves a
/// step at a time, for the tiles farthest from the center first, down to a
/// texel.
#[cfg(test)]
fn cap_sizes(sizes: &mut [u32], held: &[usize], cap: u64) {
    let no_lit = vec![0usize; sizes.len()];
    let mut sides = Vec::new();
    cap_sizes_with_lit(sizes, held, &no_lit, 0, cap, &mut sides);
}

/// What a drape keeps of a layer: its draws there, with the style they
/// were made for.
struct DrapeLayer {
    style: Arc<LayerStyle>,
    draws: Draws,
}

/// What a draped layer draws a drape with: its style, evaluated values, and
/// passes.
struct LayerKey {
    style: Arc<LayerStyle>,
    evaluated: Arc<EvaluatedLayer>,
    passes: Passes,
    /// The number of the layer's tiles among the key's.
    tiles: usize,
    /// The layer's paint and `update()`-requested resource revision.
    resources: (u64, u64),
}

/// What a drape's layers draw it from, but for its side: their values,
/// what they draw of their tiles, the global paint values their draws read
/// if a layer draws by zoom, and the map's bearing if a layer draws by it.
/// A drape drawn from the same at the same side would get the same texels.
///
/// The images of the style, and the feature state of the tiles' buckets,
/// aren't in it: a change of them makes the drapes they show in draw again
/// ([`Drapes::redraw`], [`Drapes::mark_changed`]).
#[derive(Default)]
struct DrapeKey {
    /// The draped layers, in drawing order.
    layers: Vec<LayerKey>,
    /// The layers' tiles, each layer's after the one before's.
    tiles: Vec<TileStamp>,
    /// The style's global state when keyed, so a state edit while zooming
    /// never defers.
    global_state: Option<Arc<GlobalStateMap>>,
    /// The global paint values of the drape's draws, without its side, or
    /// `None` when no layer in the stack draws by zoom.
    paint: Option<GlobalPaintParamsUBO>,
    /// The map zoom when keyed; ignored by [`same`](Self::same), used by
    /// [`same_except_zoom`](Self::same_except_zoom) to bound zoom drift while
    /// actively zooming.
    zoom: f64,
    /// The map's bearing, which a layer draws by, or `None`.
    bearing: Option<f64>,
    /// Whether the terrain surface shades this stack's drapes (slopes rather
    /// than shaded colors).
    lit: bool,
    /// Flat RGB factor and inherited mix baked into a mixed blend.
    blend_light: Option<[f32; 4]>,
    /// Whether any layer in this stack had an active paint transition or
    /// continuous/scheduled repaint during evaluation or draw preparation.
    has_transition: bool,
}

impl DrapeKey {
    /// The format of the drape's texture.
    fn format(&self) -> TextureFormat {
        if self.lit { LIT_COLOR } else { COLOR }
    }

    fn target(&self) -> crate::draw::draws::DrawsInto {
        use crate::draw::draws::DrawsInto;
        if self.blend_light.is_some() { DrawsInto::BlendedDrape } else { DrawsInto::Drape { lit: self.lit } }
    }

    fn same_global_state(&self, drawn: &DrapeKey) -> bool {
        match (&self.global_state, &drawn.global_state) {
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            (None, None) => true,
            _ => false,
        }
    }

    /// Whether a drape drawn from `drawn` holds what this key would draw:
    /// the same layers' values, from the same tiles, with the same lighting
    /// mode, the same global paint values if a layer draws by zoom, and at
    /// the same bearing if a layer draws by it.
    fn same(&self, drawn: &DrapeKey) -> bool {
        let same_paint = match (&self.paint, &drawn.paint) {
            (Some(a), Some(b)) => bytemuck::bytes_of(a) == bytemuck::bytes_of(b),
            (None, None) => true,
            _ => false,
        };
        self.lit == drawn.lit
            && self.blend_light == drawn.blend_light
            && self.tiles == drawn.tiles
            && self.bearing == drawn.bearing
            && same_paint
            && self.layers.len() == drawn.layers.len()
            && self.layers.iter().zip(&drawn.layers).all(|(layer, drawn)| {
                Arc::ptr_eq(&layer.evaluated, &drawn.evaluated)
                    && layer.tiles == drawn.tiles
                    && layer.resources == drawn.resources
            })
    }

    /// Whether `drawn` has the same stack structure (lighting mode, bearing,
    /// global state, layer styles, render passes, non-zoom paint parameters,
    /// and no transitions on either key).
    fn can_stand_in(&self, drawn: &DrapeKey) -> bool {
        let same_non_zoom_paint = match (&self.paint, &drawn.paint) {
            (Some(a), Some(b)) => {
                a.aspect_ratio.to_bits() == b.aspect_ratio.to_bits()
                    && a.camera_to_center_distance.to_bits() == b.camera_to_center_distance.to_bits()
                    && a.symbol_fade_change.to_bits() == b.symbol_fade_change.to_bits()
                    && a.shows_horizon == b.shows_horizon
            }
            (None, None) => true,
            _ => false,
        };
        self.lit == drawn.lit
            && self.blend_light == drawn.blend_light
            && !self.has_transition
            && !drawn.has_transition
            && self.bearing == drawn.bearing
            && self.same_global_state(drawn)
            && same_non_zoom_paint
            && self.layers.len() == drawn.layers.len()
            && self.layers.iter().zip(&drawn.layers).all(|(layer, drawn)| {
                Arc::ptr_eq(&layer.style, &drawn.style)
                    && layer.passes == drawn.passes
                    && layer.resources == drawn.resources
            })
    }

    /// Whether a drape drawn from `drawn` differs only by a zoom change within
    /// [`ZOOM_DRAPE_STEP`].
    fn same_except_zoom(&self, drawn: &DrapeKey) -> bool {
        (self.zoom - drawn.zoom).abs() < ZOOM_DRAPE_STEP
            && self.tiles == drawn.tiles
            && self.can_stand_in(drawn)
            && self.layers.iter().zip(&drawn.layers).all(|(layer, drawn)| layer.tiles == drawn.tiles)
    }

    /// Whether a bucket in `changed` is among the key's.
    fn holds(&self, changed: &ChangedBuckets) -> bool {
        self.tiles.iter().any(|tile| {
            tile.bucket.is_some_and(|bucket| {
                changed.contains_for(bucket, tile.tile.wrap)
                    || (tile.source_wrap != tile.tile.wrap && changed.contains_for(bucket, tile.source_wrap))
            })
        })
    }
}

/// A drape texture from a recently retired ancestor tile, kept only while
/// active child drapes sample it as a stand-in while rendering their own.
struct RetiredStack {
    texture: Texture,
    side: u32,
    drawn: DrapeKey,
}

struct RetiredDrape {
    tile: OverscaledTileID,
    /// Previous uncapped target side so re-entering tiles preserve resize
    /// hysteresis instead of thrashing at the boundary.
    target_size: u32,
    stacks: Vec<Option<RetiredStack>>,
}

/// The drape of a terrain tile for one stack of draped layers.
#[derive(Default)]
struct StackDrape {
    /// The texture, and its side in texels, while the stack's layers draw
    /// something in the tile.
    texture: Option<(Texture, u32)>,
    /// The settled target side in texels of this stack's drape in the frame.
    size: u32,
    /// An ancestor's texture, UV transform, and tile id used as a temporary
    /// stand-in while this brand-new drape waits for its turn to render.
    stand_in: Option<(Texture, [f32; 4], OverscaledTileID)>,
    /// What the drape keeps of the stack's layers, in drawing order.
    layers: Vec<DrapeLayer>,
    /// What it kept of the layers in the last frame that this frame's
    /// layers haven't taken yet, which goes once it has updated them.
    previous: Vec<DrapeLayer>,
    /// The groups of the layers' draws, which set the pass's depths and the
    /// masks it clips to.
    groups: DrawGroups,
    /// What the layers last drew it from, or found nothing to draw in it
    /// from; `None` before they first do, and once it must draw again.
    drawn: Option<DrapeKey>,
    /// What the frame's layers would draw it from.
    key: DrapeKey,
    /// Whether any layer in this stack draws by the map's zoom in this frame.
    by_zoom: bool,
    /// Whether any layer in this stack is actively cross-fading a pattern or
    /// dasharray in this frame.
    crossfading: bool,
    /// Whether this drape deferred a redraw because zoom is within
    /// [`ZOOM_DRAPE_STEP`].
    zoom_deferred: bool,
    /// Whether this drape deferred a high-DPI resolution change while the
    /// camera is actively moving, to refine once motion settles.
    size_deferred: bool,
    /// Whether this drape deferred a redraw due to the per-frame budget
    /// (stale redraw or brand-new drape using a parent stand-in).
    budget_deferred: bool,
    /// Whether the frame's layers update its draws, and it draws again
    /// if they draw something.
    updated: bool,
}

/// The drapes of a terrain tile, one for each stack, which share the clip
/// masks of the tile's projection.
struct Drape {
    tile: OverscaledTileID,
    transform: TransformParameters,
    /// The uncapped target side in texels chosen from this tile's physical
    /// screen span (with hysteresis).
    target_size: u32,
    /// The settled side in texels of its drapes in the frame, after any
    /// `byte_cap` reduction.
    size: u32,
    clip_masks: ClipMasks,
    stacks: Vec<StackDrape>,
}

/// What the drapes of one side draw with, one after another: a depth and
/// stencil, and what their layers drawn as a whole draw into and composite
/// with.
struct Targets {
    side: u32,
    depth_stencil: Option<GpuTexture>,
    layer_composite: LayerComposite,
}

/// Reusable per-frame scratch buffers owned by [`Drapes`].
#[derive(Default)]
struct DrapeScratch {
    order: Vec<usize>,
    held_plain: Vec<usize>,
    held_lit: Vec<usize>,
    live_plain: Vec<usize>,
    live_lit: Vec<usize>,
    sizes: Vec<u32>,
    sides: Vec<u32>,
    buckets: Vec<OverscaledTileID>,
}

/// The drapes of the terrain tiles of a frame, in the cover's order.
#[derive(Default)]
pub(crate) struct Drapes {
    drapes: Vec<Drape>,
    /// The drapes' tiles, in id order.
    tiles: Vec<OverscaledTileID>,
    /// Whether the frame's view is on the globe, where a drape draws the
    /// tiles over its own whatever their world copy.
    globe: bool,
    /// Terrain tile size in CSS pixels for the current cover.
    tile_size: u16,
    /// Device maximum texture dimension for the current frame.
    max_texture_size: u32,
    /// The most texels a side of a surface-lit hillshade drape
    /// ([`lit_drape_size`]).
    largest_lit: u32,
    /// The most bytes the drapes' textures and depths and stencils hold
    /// before the tiles farthest from the view's center take fewer texels.
    byte_cap: u64,
    /// What the drapes draw with, for each side that a drape's texture has.
    targets: Vec<Targets>,
    /// Recently dropped ancestor drapes retained only while active child
    /// drapes sample them as temporary stand-ins.
    retired: Vec<RetiredDrape>,
    /// Bounded LRU cache (oldest first, most recently dropped last) of
    /// off-screen rendered drapes retained across brief frustum exits.
    cached: Vec<RetiredDrape>,
    /// Deadline by which unused off-screen drapes in `cached` are released
    /// once motion pauses.
    cache_deadline: Option<Instant>,
    /// Recently released drape textures kept briefly for same-side reuse during
    /// panning and zooming so GPU textures are not destroyed and reallocated
    /// every time a tile scrolls across the viewport edge.
    pool: Vec<(Texture, u32)>,
    /// Deadline by which unused textures in `pool` are released once motion
    /// pauses, ensuring an idle map retains no extra GPU memory.
    pool_deadline: Option<Instant>,
    /// Frame clock passed to the most recent [`choose`](Self::choose) call.
    last_time_point: Option<Instant>,
    /// Camera state of the previous frame and motion tracking, to detect
    /// continuous camera/zoom movement even when driven by `jump_to`.
    last_camera: Option<CameraStamp>,
    was_camera_moving: bool,
    camera_changing: bool,
    zoom_changing: bool,
    last_camera_moved_at: Option<Instant>,
    last_zoom_moved_at: Option<Instant>,
    /// Follow-up repaint needed for any deferred drapes from the last frame.
    repaint: Repaint,
    scratch: DrapeScratch,
}

impl Drapes {
    /// Cached drapes keep sampling their layers' last pictures until redrawn.
    pub(crate) fn uses_texture(&self, context: &Context, texture: &Texture) -> bool {
        self.drapes
            .iter()
            .flat_map(|d| &d.stacks)
            .flat_map(|s| &s.layers)
            .any(|layer| layer.draws.uses_texture(context, texture))
    }

    /// Starts a frame's update of the drapes, those of `cover`'s tiles in
    /// `view`, and of `stacks` stacks: keeps the drapes of the tiles and stacks
    /// it had, with what they keep of their layers and what they were drawn
    /// from, and drops the others. Each tile's drapes take twice the tile's
    /// side, at most `max_texture_size` ([`drape_size`]), lowered where they
    /// would hold more than `byte_cap` bytes ([`choose`](Self::choose)). The
    /// frame's draped layers then give their keys
    /// ([`key_layer`](Self::key_layer)), from which `choose` picks the drapes
    /// whose draws they update ([`update_layer`](Self::update_layer)). The
    /// layers draw into the drapes as on Mercator, on the globe too
    /// ([`View::mercator`]).
    pub(crate) fn begin(
        &mut self,
        view: &View,
        proj_matrix: &DMat4,
        pixel_ratio: f32,
        cover: &TerrainCover,
        stacks: usize,
        (byte_cap, max_texture_size): (u64, u32),
    ) {
        self.tile_size = cover.tile_size;
        self.max_texture_size = max_texture_size;
        self.largest_lit = lit_drape_size(cover.tile_size, max_texture_size);
        self.globe = view.is_globe();
        self.byte_cap = byte_cap;
        let prev_stacks = self.stacks();
        if prev_stacks != stacks {
            for retired in self.retired.drain(..).chain(self.cached.drain(..)) {
                for stack in retired.stacks.into_iter().flatten() {
                    recycle_into(&mut self.pool, stack.texture, stack.side);
                }
            }
        }
        let mut kept = std::mem::take(&mut self.drapes);
        self.drapes.reserve(cover.tiles.len());
        let flat = view.mercator();
        let pixel_scale = view.projection().pixel_scale(view);
        for tile in &cover.tiles {
            let unwrapped = tile.id.to_unwrapped();
            let mut transform = TransformParameters::for_drape(&flat, pixel_scale, &unwrapped);
            let span = tile_physical_span_px(view, proj_matrix, pixel_ratio, &unwrapped);
            let mut drape = if let Some(index) = kept.iter().position(|drape| drape.tile == tile.id) {
                let kept = kept.swap_remove(index);
                transform.tile_projections = kept.transform.tile_projections.recycle();
                let current = (kept.target_size > 0).then_some(kept.target_size);
                let target_size = drape_size_for_span(cover.tile_size, pixel_ratio, span, current, max_texture_size);
                Drape { transform, target_size, ..kept }
            } else if prev_stacks == stacks
                && let Some(restored) = take_offscreen(&mut self.cached, &mut self.retired, tile.id)
            {
                let current = (restored.target_size > 0).then_some(restored.target_size);
                let target_size = drape_size_for_span(cover.tile_size, pixel_ratio, span, current, max_texture_size);
                let restored_stacks = restored
                    .stacks
                    .into_iter()
                    .map(|slot| match slot {
                        Some(s) => StackDrape {
                            texture: Some((s.texture, s.side)),
                            size: s.side,
                            drawn: Some(s.drawn),
                            ..StackDrape::default()
                        },
                        None => StackDrape::default(),
                    })
                    .collect();
                Drape {
                    tile: tile.id,
                    transform,
                    target_size,
                    size: restored.target_size,
                    clip_masks: ClipMasks::default(),
                    stacks: restored_stacks,
                }
            } else {
                let target_size = drape_size_for_span(cover.tile_size, pixel_ratio, span, None, max_texture_size);
                Drape {
                    tile: tile.id,
                    transform,
                    target_size,
                    size: 0,
                    clip_masks: ClipMasks::default(),
                    stacks: Vec::new(),
                }
            };
            drape.stacks.resize_with(stacks, StackDrape::default);
            for drape in &mut drape.stacks {
                drape.key.layers.clear();
                drape.key.tiles.clear();
                drape.key.global_state = None;
                drape.key.paint = None;
                drape.key.bearing = None;
                drape.key.lit = false;
                drape.key.blend_light = None;
                drape.key.has_transition = false;
                drape.by_zoom = false;
                drape.crossfading = false;
                drape.zoom_deferred = false;
                drape.size_deferred = false;
                drape.budget_deferred = false;
                drape.stand_in = None;
            }
            self.drapes.push(drape);
        }
        // Keep dropped tiles' textured drapes in `retired` as candidate
        // ancestor stand-ins for any newly entered child tiles this frame (and
        // afterwards move unreferenced ones into the off-screen LRU `cached`),
        // or recycle their textures into `pool` when stacks changed / undrawn.
        if prev_stacks == stacks {
            for dropped in kept {
                let mut retired_stacks: Vec<Option<RetiredStack>> = Vec::with_capacity(dropped.stacks.len());
                let mut any = false;
                for stack in dropped.stacks {
                    match (stack.texture, stack.drawn) {
                        (Some((texture, side)), Some(drawn)) => {
                            retired_stacks.push(Some(RetiredStack { texture, side, drawn }));
                            any = true;
                        }
                        (texture, _) => {
                            if let Some((texture, side)) = texture {
                                recycle_into(&mut self.pool, texture, side);
                            }
                            retired_stacks.push(None);
                        }
                    }
                }
                if any {
                    if let Some(existing) = self.retired.iter_mut().find(|r| r.tile == dropped.tile) {
                        existing.target_size = dropped.target_size;
                        let replaced = std::mem::replace(&mut existing.stacks, retired_stacks);
                        for stack in replaced.into_iter().flatten() {
                            recycle_into(&mut self.pool, stack.texture, stack.side);
                        }
                    } else {
                        self.retired.push(RetiredDrape {
                            tile: dropped.tile,
                            target_size: dropped.target_size,
                            stacks: retired_stacks,
                        });
                    }
                }
            }
        } else {
            for dropped in kept {
                for stack in dropped.stacks {
                    if let Some((texture, side)) = stack.texture {
                        recycle_into(&mut self.pool, texture, side);
                    }
                }
            }
        }
        self.tiles.clear();
        self.tiles.extend(self.drapes.iter().map(|drape| drape.tile));
        self.tiles.sort();
        self.tiles.dedup();
    }

    /// Follow-up repaint needed for any deferred drapes from the last frame.
    pub(crate) fn repaint(&self) -> Repaint {
        self.repaint
    }

    /// How many stacks the drapes of each tile are of.
    pub(crate) fn stacks(&self) -> usize {
        self.drapes.first().map_or(0, |drape| drape.stacks.len())
    }

    /// Adds `layer`, a layer of `stack` that drapes, which draws from
    /// `source`, to the key of every drape of the stack. The stack's layers
    /// come in drawing order. A stack that the surface `lit` holds what
    /// doesn't turn with the map.
    pub(crate) fn key_layer(
        &mut self,
        stack: usize,
        layer: &dyn RenderLayer,
        source: Option<FrameSourceTiles<'_>>,
        lit: bool,
        blend_light: Option<[f32; 4]>,
    ) {
        let base = layer.base();
        let by_bearing = !lit && base.evaluation.drapes_by_bearing;
        let by_zoom = !lit && base.evaluation.drapes_by_zoom;
        let transitioning = layer.has_transition() || layer.repaint() != Repaint::Idle;
        let crossfading = layer.has_crossfade();
        let found = source.zip(layer.found());
        for drape in &mut self.drapes {
            let Some(StackDrape { key, by_zoom: stack_by_zoom, crossfading: stack_crossfading, .. }) =
                drape.stacks.get_mut(stack)
            else {
                continue;
            };
            let start = key.tiles.len();
            // What the layer draws of each tile it draws the drape from,
            // restricted to the drape's footprint and canonicalized so distant
            // mask edits, empty-only layers, and camera-distance order swaps do
            // not invalidate cached drapes.
            if let Some((source, found)) = &found {
                key.tiles.extend(source.stamps(found.clone(), drape.tile.to_unwrapped(), self.globe));
                canonicalize_layer_tiles(&mut key.tiles, start, self.globe, &mut self.scratch.buckets);
            }
            if by_bearing {
                key.bearing = Some(-drape.transform.view.bearing_rad());
            }
            key.lit = lit;
            key.blend_light = blend_light;
            key.has_transition |= transitioning;
            *stack_by_zoom |= by_zoom;
            *stack_crossfading |= crossfading;
            key.layers.push(LayerKey {
                style: Arc::clone(&base.style),
                evaluated: Arc::clone(&base.evaluated_properties),
                passes: base.passes,
                tiles: key.tiles.len() - start,
                resources: layer.paint_resources_revision(),
            });
        }
    }

    /// Settles the side of each tile's drapes and chooses the drapes whose
    /// draws the frame's layers update, once every draped layer gave its
    /// key, with the frame's `parameters`.
    ///
    /// Each tile's drapes take the largest side, lowered where the drapes
    /// that hold a texture, and the depth and stencil of each side, would
    /// hold more than the byte cap ([`cap_sizes`]). The cap counts the
    /// drapes that have a texture and keep their key, and those whose key
    /// changed, which may draw something. A drape updates where its key
    /// differs from the one it was drawn from, or it has a texture of another
    /// side than its tile's.
    pub(crate) fn choose(
        &mut self,
        parameters: &mut PaintParameters<'_>,
        global_state: &Arc<GlobalStateMap>,
        time_point: Option<Instant>,
        allow_defer: bool,
    ) {
        let camera = CameraStamp::of(parameters.view());
        let zoom = camera.zoom;
        let zoom_moved = self.last_camera.is_some_and(|prev| prev.zoom != zoom);
        let camera_moved = self.last_camera.is_some_and(|prev| prev != camera);
        if zoom_moved {
            self.last_zoom_moved_at = time_point;
        }
        if camera_moved {
            self.last_camera_moved_at = time_point;
        }
        // Keep zoom- and size-deferred drapes deferred across brief gaps
        // between input updates (< ZOOM_SETTLE_DELAY), unless `camera_moving`
        // just dropped from true to false (gesture/animation ended — refine
        // immediately).
        let motion_ended = self.was_camera_moving && !parameters.camera_moving;
        let within_settle = !motion_ended
            && self.zoom_changing
            && time_point
                .zip(self.last_zoom_moved_at)
                .is_some_and(|(now, last)| now.saturating_duration_since(last) < ZOOM_SETTLE_DELAY);
        let within_camera_settle = !motion_ended
            && self.camera_changing
            && time_point
                .zip(self.last_camera_moved_at)
                .is_some_and(|(now, last)| now.saturating_duration_since(last) < ZOOM_SETTLE_DELAY);
        let active_zoom =
            !motion_ended && if zoom_moved { parameters.camera_moving || self.zoom_changing } else { within_settle };
        let active_camera = !motion_ended
            && if camera_moved { parameters.camera_moving || self.camera_changing } else { within_camera_settle };
        if !active_zoom {
            self.last_zoom_moved_at = None;
        }
        if !active_camera {
            self.last_camera_moved_at = None;
        }
        let zooming = allow_defer && active_zoom;
        let moving = allow_defer && active_camera;
        let stagger = allow_defer
            && (parameters.camera_moving
                || self.camera_changing
                || self.zoom_changing
                || self.repaint != Repaint::Idle);
        self.was_camera_moving = parameters.camera_moving;
        self.zoom_changing = (zoom_moved && !motion_ended) || within_settle;
        self.camera_changing = (camera_moved && !motion_ended) || within_camera_settle;
        self.last_camera = Some(camera);
        self.last_time_point = time_point;
        if camera_moved {
            self.pool_deadline = time_point.map(|now| now + ZOOM_SETTLE_DELAY);
            self.cache_deadline = time_point.map(|now| now + CACHE_IDLE_DELAY);
        }
        self.repaint = Repaint::Idle;

        // Rank tiles nearest-to-view-center in normalized world coordinates so
        // the per-frame budget favors nearer tiles even on mixed-LOD or wrapped
        // covers, while leaving `self.drapes` in `cover.tiles` order.
        let center = parameters.view().center_world();
        let center = (center.x, center.y);
        let globe = self.globe;
        let n = self.drapes.len();
        self.scratch.order.clear();
        self.scratch.order.extend(0..n);
        let drapes_ref = &self.drapes;
        sort::sort_indices_by(&mut self.scratch.order, |a, b| {
            tile_distance_sq(drapes_ref[a].tile, center, globe).total_cmp(&tile_distance_sq(
                drapes_ref[b].tile,
                center,
                globe,
            ))
        });

        let mut budget = MAX_DRAPES_PER_FRAME;
        let retired = &self.retired;
        let cached = &self.cached;
        self.scratch.held_plain.clear();
        self.scratch.held_plain.resize(n, 0);
        self.scratch.held_lit.clear();
        self.scratch.held_lit.resize(n, 0);
        self.scratch.live_plain.clear();
        self.scratch.live_plain.resize(n, 0);
        self.scratch.live_lit.clear();
        self.scratch.live_lit.resize(n, 0);
        for &tile_idx in &self.scratch.order {
            let Drape { tile, transform, stacks, .. } = &mut self.drapes[tile_idx];
            let paint =
                stacks.iter().any(|drape| drape.by_zoom).then(|| PaintParameters::drape_paint_params(transform));
            let mut tile_held_plain = 0;
            let mut tile_held_lit = 0;
            let mut tile_live_plain = 0;
            let mut tile_live_lit = 0;
            for (stack_idx, drape) in stacks.iter_mut().enumerate() {
                drape.key.global_state = Some(Arc::clone(global_state));
                drape.key.paint = if drape.by_zoom { paint } else { None };
                drape.key.zoom = zoom;
                let exact = drape.drawn.as_ref().is_some_and(|drawn| drape.key.same(drawn));
                let zoom_defer =
                    !exact && zooming && drape.drawn.as_ref().is_some_and(|drawn| drape.key.same_except_zoom(drawn));
                let tiles_changed = drape.drawn.as_ref().is_some_and(|drawn| drape.key.tiles != drawn.tiles);
                let budget_defer = if exact || zoom_defer {
                    false
                } else if allow_defer && drape.texture.is_none() && drape.drawn.is_none() {
                    // Brand-new drape with a compatible retired or cached ancestor:
                    // render progressively while sampling the ancestor sub-rect.
                    let best_ancestor = retired
                        .iter()
                        .chain(cached.iter())
                        .filter_map(|ancestor| {
                            let coords = ancestor_drape_coords(*tile, ancestor.tile, globe)?;
                            let stack = ancestor.stacks.get(stack_idx)?.as_ref()?;
                            drape.key.can_stand_in(&stack.drawn).then_some((
                                ancestor.tile,
                                stack.texture.clone(),
                                coords,
                            ))
                        })
                        .max_by_key(|(ancestor_tile, _, _)| ancestor_tile.canonical.z);
                    if let Some((ancestor_tile, texture, coords)) = best_ancestor {
                        if budget > 0 {
                            budget -= 1;
                            false
                        } else {
                            drape.stand_in = Some((texture, coords, ancestor_tile));
                            true
                        }
                    } else {
                        // A brand-new drape with no retired ancestor stand-in
                        // (e.g. zooming out to parent tiles or panning onto new
                        // ground) has nothing to display if deferred, so draw
                        // it immediately while still counting it against this
                        // frame's stagger budget.
                        budget = budget.saturating_sub(1);
                        false
                    }
                } else if allow_defer
                    && (stagger || tiles_changed || drape.crossfading)
                    && drape.texture.is_some()
                    && drape.drawn.as_ref().is_some_and(|drawn| drape.key.can_stand_in(drawn))
                {
                    if budget > 0 {
                        budget -= 1;
                        false
                    } else {
                        true
                    }
                } else {
                    budget = budget.saturating_sub(1);
                    false
                };
                drape.zoom_deferred = zoom_defer;
                drape.budget_deferred = budget_defer;
                let kept = exact || zoom_defer || budget_defer;
                drape.updated = !kept;
                let live = !kept || drape.texture.is_some();
                // Count waiting stand-in children in `held` too so `cap_sizes`
                // stays stable as they drain instead of shrinking active drapes
                // on later frames.
                let reserved = live || drape.stand_in.is_some();
                if drape.key.lit {
                    tile_live_lit += usize::from(live);
                    tile_held_lit += usize::from(reserved);
                } else {
                    tile_live_plain += usize::from(live);
                    tile_held_plain += usize::from(reserved);
                }
            }
            self.scratch.held_plain[tile_idx] = tile_held_plain;
            self.scratch.held_lit[tile_idx] = tile_held_lit;
            self.scratch.live_plain[tile_idx] = tile_live_plain;
            self.scratch.live_lit[tile_idx] = tile_live_lit;
        }
        self.scratch.sizes.clear();
        self.scratch.sizes.extend(self.drapes.iter().map(|drape| drape.target_size));
        cap_sizes_with_lit(
            &mut self.scratch.sizes,
            &self.scratch.held_plain,
            &self.scratch.held_lit,
            self.largest_lit,
            self.byte_cap,
            &mut self.scratch.sides,
        );
        // Promote any cached ancestor referenced as a stand-in into `retired`,
        // move unreferenced `retired` drapes into the off-screen LRU `cached`,
        // and drop all stand-ins only if `live` + `retired_bytes` would exceed
        // `byte_cap`. `cached` is always evicted before active drapes shrink.
        let mut i = 0;
        while i < self.cached.len() {
            let tile = self.cached[i].tile;
            let referenced = self.drapes.iter().any(|drape| {
                drape.stacks.iter().any(|stack| stack.stand_in.as_ref().is_some_and(|(_, _, t)| *t == tile))
            });
            if referenced {
                let entry = self.cached.remove(i);
                self.retired.push(entry);
            } else {
                i += 1;
            }
        }
        let mut retired_bytes = 0u64;
        for ancestor in &mut self.retired {
            let stack_count = ancestor.stacks.len();
            let mut moved_stacks: Vec<Option<RetiredStack>> = Vec::new();
            let mut any_moved = false;
            for (stack_idx, slot) in ancestor.stacks.iter_mut().enumerate() {
                let referenced = self.drapes.iter().any(|drape| {
                    drape
                        .stacks
                        .get(stack_idx)
                        .is_some_and(|stack| stack.stand_in.as_ref().is_some_and(|(_, _, tile)| *tile == ancestor.tile))
                });
                if !referenced {
                    if let Some(stack) = slot.take() {
                        if moved_stacks.is_empty() {
                            moved_stacks.resize_with(stack_count, || None);
                        }
                        moved_stacks[stack_idx] = Some(stack);
                        any_moved = true;
                    }
                } else if let Some(stack) = slot {
                    retired_bytes = retired_bytes.saturating_add(texture_bytes(stack.side));
                }
            }
            if any_moved {
                push_cached_drape(
                    &mut self.cached,
                    &mut self.pool,
                    RetiredDrape { tile: ancestor.tile, target_size: ancestor.target_size, stacks: moved_stacks },
                );
            }
        }
        let live_bytes = held_bytes_with_lit(
            &self.scratch.sizes,
            &self.scratch.live_plain,
            &self.scratch.live_lit,
            self.largest_lit,
            &mut self.scratch.sides,
        );
        if self.byte_cap < u64::MAX && retired_bytes > 0 && live_bytes.saturating_add(retired_bytes) > self.byte_cap {
            for drape in &mut self.drapes {
                for stack in &mut drape.stacks {
                    if stack.stand_in.take().is_some() {
                        stack.budget_deferred = false;
                        stack.updated = true;
                    }
                }
            }
            for retired in self.retired.drain(..) {
                for stack in retired.stacks.into_iter().flatten() {
                    recycle_into(&mut self.pool, stack.texture, stack.side);
                }
            }
            retired_bytes = 0;
        } else {
            self.retired.retain(|ancestor| ancestor.stacks.iter().any(Option::is_some));
        }
        let cache_budget = if self.byte_cap < u64::MAX {
            self.byte_cap.saturating_sub(live_bytes.saturating_add(retired_bytes)).min(MAX_CACHED_DRAPE_BYTES)
        } else {
            MAX_CACHED_DRAPE_BYTES
        };
        evict_cached_drapes(&mut self.cached, &mut self.pool, cache_budget);
        let under_cap = self.byte_cap < u64::MAX;
        let min_motion_side = u32::from(self.tile_size).saturating_mul(2).min(self.max_texture_size).max(1);
        let mut any_budget_deferred = false;
        let mut any_zoom_deferred = false;
        let mut any_size_deferred = false;
        for &tile_idx in &self.scratch.order {
            let size = self.scratch.sizes[tile_idx];
            let drape = &mut self.drapes[tile_idx];
            drape.size = size;
            for stack in &mut drape.stacks {
                let stack_size = if stack.key.lit { size.min(self.largest_lit) } else { size };
                stack.size = stack_size;
                if let Some(&(_, side)) = stack.texture.as_ref()
                    && side != stack_size
                    && !stack.updated
                {
                    // Shrinking under a memory cap must happen immediately to
                    // stay within `byte_cap`. Otherwise, defer high-DPI
                    // resolution changes while the camera is actively moving so
                    // perspective pitch/pan oscillation does not thrash
                    // 1024 <-> 2048 drapes mid-motion, and refine progressively
                    // once motion settles.
                    if under_cap && side > stack_size {
                        stack.updated = true;
                    } else if moving {
                        stack.size_deferred = true;
                    } else if allow_defer && stagger {
                        if budget > 0 {
                            budget -= 1;
                            stack.updated = true;
                        } else {
                            stack.budget_deferred = true;
                        }
                    } else {
                        stack.updated = true;
                    }
                }
                // While actively moving, render brand-new drapes (or drapes
                // updating from an existing smaller side) at the baseline
                // `2 × tile_size` density instead of spending 4× fill/mipmap
                // cost on a 2048² drape mid-motion, then refine once settled.
                if stack.updated
                    && moving
                    && !stack.key.lit
                    && stack_size > min_motion_side
                    && stack.texture.as_ref().is_none_or(|&(_, side)| side <= min_motion_side)
                {
                    stack.size = min_motion_side;
                    stack.size_deferred = true;
                }
                if stack.updated {
                    stack.zoom_deferred = false;
                    stack.budget_deferred = false;
                    stack.stand_in = None;
                    stack.previous = std::mem::take(&mut stack.layers);
                }
                any_budget_deferred |= stack.budget_deferred;
                any_zoom_deferred |= stack.zoom_deferred;
                any_size_deferred |= stack.size_deferred;
            }
        }
        self.repaint = if any_budget_deferred {
            Repaint::Now
        } else if any_zoom_deferred || any_size_deferred {
            match time_point {
                Some(now) => {
                    let zoom_at = any_zoom_deferred.then(|| self.last_zoom_moved_at.unwrap_or(now) + ZOOM_SETTLE_DELAY);
                    let size_at =
                        any_size_deferred.then(|| self.last_camera_moved_at.unwrap_or(now) + ZOOM_SETTLE_DELAY);
                    let at = match (zoom_at, size_at) {
                        (Some(a), Some(b)) => a.min(b),
                        (Some(a), None) | (None, Some(a)) => a,
                        (None, None) => now + ZOOM_SETTLE_DELAY,
                    };
                    Repaint::At(at)
                }
                None => Repaint::Now,
            }
        } else {
            Repaint::Idle
        };
    }

    /// Makes the draws of `layer`, a layer of `stack` that drapes, in every
    /// drape of the stack that [`choose`](Self::choose) chose, with the
    /// drape's parameters and source, in drawing order.
    pub(crate) fn update_layer(
        &mut self,
        stack: usize,
        gpu: &mut dyn Gpu,
        parameters: &mut PaintParameters<'_>,
        layer: &mut dyn RenderLayer,
        source: Option<FrameSourceTiles<'_>>,
        stores: FrameStores<'_>,
    ) {
        let (globe, tiles) = (self.globe, &self.tiles);
        let style = Arc::clone(&layer.base().style);
        let was_idle = layer.repaint() == Repaint::Idle;
        for Drape { tile, transform, clip_masks, stacks, .. } in &mut self.drapes {
            let Some(StackDrape { size, layers, previous, key, .. }) =
                stacks.get_mut(stack).filter(|drape| drape.updated)
            else {
                continue;
            };
            // What was made for another style of the layer goes, as the
            // layer's own draws do.
            let kept = previous.iter().position(|kept| Arc::ptr_eq(&kept.style, &style));
            let mut kept = match kept {
                Some(index) => previous.swap_remove(index),
                None => DrapeLayer { style: Arc::clone(&style), draws: Draws::default() },
            };
            let size = Size::new(*size, *size);
            let mut parameters = parameters.drape(transform, clip_masks, None, size, key.target());
            let drape = DrapeTile { tile: *tile, globe, tiles, stores };
            layer.update_drape_draws(gpu, &mut parameters, source, drape, &mut kept.draws);
            layers.push(kept);
        }
        if was_idle && layer.repaint() != Repaint::Idle {
            self.mark_repainting(stack);
        }
    }

    /// A layer can first request a repaint in prepare, after this frame's
    /// stand-ins were chosen. Keep those textures for this frame, but prevent
    /// them from standing in for the layer's next evaluation.
    fn mark_repainting(&mut self, stack: usize) {
        for drape in &mut self.drapes {
            let Some(slot) = drape.stacks.get_mut(stack) else {
                continue;
            };
            if slot.updated {
                slot.key.has_transition = true;
            } else if let Some(drawn) = &mut slot.drawn {
                drawn.has_transition = true;
            }
        }
        for ancestor in self.retired.iter_mut().chain(self.cached.iter_mut()) {
            if let Some(Some(slot)) = ancestor.stacks.get_mut(stack) {
                slot.drawn.has_transition = true;
            }
        }
    }

    /// Ends the frame's update of the drapes: what they kept of layers that
    /// no longer drape in their stack goes. An updated drape whose layers draw
    /// something has a texture of its stack's side, recycled from the pool or
    /// made in the stores of `context`, which it draws again; one whose layers
    /// draw nothing lets go of its texture and draws no pass.
    pub(crate) fn finish_update(&mut self, context: &mut Context) {
        let pool_len_before = self.pool.len();
        for Drape { stacks, .. } in &mut self.drapes {
            for drape in stacks.iter_mut() {
                drape.previous.clear();
                if !drape.updated {
                    continue;
                }
                let mut draws = false;
                for layer in &drape.layers {
                    layer.draws.visit_groups(&mut |group| draws |= group.draws());
                }
                if !draws {
                    if let Some((texture, side)) = drape.texture.take() {
                        recycle_into(&mut self.pool, texture, side);
                    }
                    drape.updated = false;
                    drape.drawn = Some(std::mem::take(&mut drape.key));
                } else if (drape.texture.as_ref()).is_none_or(|(texture, side)| {
                    *side != drape.size || !has_format(context, texture, drape.key.format())
                }) {
                    if let Some((texture, side)) = drape.texture.take() {
                        recycle_into(&mut self.pool, texture, side);
                    }
                    let texture = take_or_create_texture(&mut self.pool, context, drape.size, drape.key.format());
                    drape.texture = Some((texture, drape.size));
                }
            }
        }
        if self.pool.len() != pool_len_before {
            self.pool_deadline = self.last_time_point.map(|now| now + ZOOM_SETTLE_DELAY);
        }
        let active_motion =
            self.was_camera_moving || self.camera_changing || self.zoom_changing || self.repaint != Repaint::Idle;
        if active_motion {
            // Keep pooled textures within the configured byte cap.
            if self.byte_cap < u64::MAX && !self.pool.is_empty() {
                self.scratch.sides.clear();
                let mut used = 0u64;
                for drape in self.drapes.iter().flat_map(|d| &d.stacks) {
                    if let Some(&(_, side)) = drape.texture.as_ref() {
                        used = used.saturating_add(texture_bytes(side));
                        if !self.scratch.sides.contains(&side) {
                            self.scratch.sides.push(side);
                        }
                    }
                }
                for stack in self.retired.iter().chain(self.cached.iter()).flat_map(|r| &r.stacks).flatten() {
                    used = used.saturating_add(texture_bytes(stack.side));
                }
                for &side in &self.scratch.sides {
                    used = used.saturating_add(attachment_bytes(Size::new(side, side), DEPTH_STENCIL));
                }
                let mut pooled = 0u64;
                let cap = self.byte_cap;
                self.pool.retain(|&(_, side)| {
                    let bytes = texture_bytes(side);
                    if used.saturating_add(pooled).saturating_add(bytes) <= cap {
                        pooled = pooled.saturating_add(bytes);
                        true
                    } else {
                        false
                    }
                });
            }
            if self.pool.is_empty() {
                self.pool_deadline = None;
            } else if let Some(now) = self.last_time_point {
                let deadline = *self.pool_deadline.get_or_insert(now + ZOOM_SETTLE_DELAY);
                if now >= deadline {
                    self.pool.clear();
                    self.pool_deadline = None;
                } else if self.repaint == Repaint::Idle {
                    self.repaint = Repaint::At(deadline);
                }
            } else if self.repaint == Repaint::Idle {
                self.pool.clear();
                self.pool_deadline = None;
            }
        } else {
            self.pool.clear();
            self.pool_deadline = None;
        }
        // Release expired off-screen cached drapes once idle past the deadline,
        // or immediately when no clock is available to schedule expiry.
        if self.cached.is_empty() {
            self.cache_deadline = None;
        } else if let Some(now) = self.last_time_point {
            let deadline = *self.cache_deadline.get_or_insert(now + CACHE_IDLE_DELAY);
            if !self.camera_changing && !self.zoom_changing && now >= deadline {
                self.cached.clear();
                self.cache_deadline = None;
            } else {
                match self.repaint {
                    Repaint::Idle => self.repaint = Repaint::At(deadline),
                    Repaint::At(existing) if deadline < existing => self.repaint = Repaint::At(deadline),
                    _ => {}
                }
            }
        } else if self.repaint == Repaint::Idle {
            self.cached.clear();
            self.cache_deadline = None;
        }
    }

    /// The meshes that the draws of each drape of `stack` that has a
    /// texture draw, by their order ([`Mesh::seq`]), in the cover's order.
    ///
    /// [`Mesh::seq`]: crate::draw::objects::Mesh::seq
    #[cfg(test)]
    pub(crate) fn meshes(&self, stack: usize) -> Vec<(OverscaledTileID, Vec<i64>)> {
        let drapes = self.drapes.iter().filter_map(|drape| Some((drape.tile, drape.stacks.get(stack)?)));
        let textured = drapes.filter(|(_, drape)| drape.texture.is_some());
        textured
            .map(|(tile, drape)| {
                let mut meshes = Vec::new();
                for layer in &drape.layers {
                    layer
                        .draws
                        .visit_groups(&mut |group| meshes.extend(group.meshes().map(crate::draw::objects::Mesh::seq)));
                }
                (tile, meshes)
            })
            .collect()
    }

    /// The tile and stack of each drape that has a texture, in the cover's
    /// order.
    #[cfg(test)]
    pub(crate) fn textured(&self) -> Vec<(OverscaledTileID, usize)> {
        let stacks = |drape: &Drape| {
            let tile = drape.tile;
            let textured = drape.stacks.iter().enumerate().filter(|(_, stack)| stack.texture.is_some());
            textured.map(move |(stack, _)| (tile, stack)).collect::<Vec<_>>()
        };
        self.drapes.iter().flat_map(stacks).collect()
    }

    /// The tile and stack of each drape that the last frame drew, in the
    /// cover's order.
    #[cfg(test)]
    pub(crate) fn drawn(&self) -> Vec<(OverscaledTileID, usize)> {
        let stacks = |drape: &Drape| {
            let tile = drape.tile;
            let drawn = (drape.stacks.iter().enumerate())
                .filter(|(_, stack)| stack.updated && stack.texture.is_some() && stack.drawn.is_some());
            drawn.map(move |(stack, _)| (tile, stack)).collect::<Vec<_>>()
        };
        self.drapes.iter().flat_map(stacks).collect()
    }

    /// The tiles of the drapes and the side their drapes take.
    #[cfg(test)]
    pub(crate) fn sizes(&self) -> Vec<(OverscaledTileID, u32)> {
        self.drapes.iter().map(|drape| (drape.tile, drape.size)).collect()
    }

    /// The tile, stack, and actual rendered texture side of each textured
    /// drape, in the cover's order.
    #[cfg(test)]
    pub(crate) fn texture_sides(&self) -> Vec<(OverscaledTileID, usize, u32)> {
        self.drapes
            .iter()
            .flat_map(|drape| {
                let tile = drape.tile;
                drape
                    .stacks
                    .iter()
                    .enumerate()
                    .filter_map(move |(stack, s)| s.texture.as_ref().map(|&(_, side)| (tile, stack, side)))
            })
            .collect()
    }

    /// The tile, stack, and UV transform of each drape currently sampling a
    /// retired ancestor stand-in texture, in the cover's order.
    #[cfg(test)]
    pub(crate) fn stand_ins(&self) -> Vec<(OverscaledTileID, usize, [f32; 4])> {
        self.drapes
            .iter()
            .flat_map(|drape| {
                let tile = drape.tile;
                drape
                    .stacks
                    .iter()
                    .enumerate()
                    .filter_map(move |(stack, s)| s.stand_in.as_ref().map(|&(_, coords, _)| (tile, stack, coords)))
            })
            .collect()
    }

    /// How many retired ancestor tiles are currently held for stand-ins.
    #[cfg(test)]
    pub(crate) fn retired_count(&self) -> usize {
        self.retired.len()
    }

    /// The texture and UV transform of the drape of `stack` of the terrain
    /// tile `tile`: its own texture with identity UVs, or an ancestor stand-in
    /// texture with sub-rect UVs while the tile's own drape renders; `None`
    /// where the stack draws nothing in the tile.
    pub(crate) fn texture(&self, stack: usize, tile: &OverscaledTileID) -> Option<(&Texture, [f32; 4])> {
        let drape = self.drapes.iter().find(|drape| drape.tile == *tile)?;
        let stack = drape.stacks.get(stack)?;
        if let Some((texture, _)) = &stack.texture {
            Some((texture, IDENTITY_DRAPE_COORDS))
        } else if let Some((texture, coords, _)) = &stack.stand_in {
            Some((texture, *coords))
        } else {
            None
        }
    }

    /// Makes the drapes that show the buckets in `changed`, which changed,
    /// draw again.
    pub(crate) fn mark_changed(&mut self, changed: &ChangedBuckets) {
        for drape in self.drapes.iter_mut().flat_map(|drape| &mut drape.stacks) {
            if drape.drawn.as_ref().is_some_and(|drawn| drawn.holds(changed)) {
                drape.drawn = None;
            }
        }
        for retired in self.retired.iter_mut().chain(self.cached.iter_mut()) {
            for stack in &mut retired.stacks {
                if stack.as_ref().is_some_and(|s| s.drawn.holds(changed)) {
                    *stack = None;
                }
            }
        }
        self.cached.retain(|entry| entry.stacks.iter().any(Option::is_some));
        if self.cached.is_empty() {
            self.cache_deadline = None;
        }
    }

    /// Drops offscreen cached drapes and pooled textures while preserving
    /// active drapes and any retired ancestors currently sampled as stand-ins.
    pub(crate) fn clear_offscreen(&mut self) {
        self.cached.clear();
        self.cache_deadline = None;
        self.pool.clear();
        self.pool_deadline = None;
        for layer in self.drapes.iter_mut().flat_map(|drape| &mut drape.stacks).flat_map(|stack| &mut stack.layers) {
            layer.draws.sweep_bindings();
        }
        let has_deferred = self
            .drapes
            .iter()
            .flat_map(|drape| &drape.stacks)
            .any(|stack| stack.budget_deferred || stack.zoom_deferred || stack.size_deferred);
        if !has_deferred {
            self.repaint = Repaint::Idle;
        }
    }

    /// Makes every drape draw again: what they show changed in a way that
    /// their keys don't tell, such as the style's images, or the frame that
    /// drew them failed.
    pub(crate) fn redraw(&mut self) {
        self.repaint =
            if self.pool.is_empty() { Repaint::Idle } else { self.pool_deadline.map_or(Repaint::Idle, Repaint::At) };
        self.last_zoom_moved_at = None;
        self.last_camera_moved_at = None;
        self.retired.clear();
        self.cached.clear();
        self.cache_deadline = None;
        for drape in self.drapes.iter_mut().flat_map(|drape| &mut drape.stacks) {
            drape.drawn = None;
            drape.stand_in = None;
        }
    }

    /// How many textures are currently retained in the recycle pool.
    #[cfg(test)]
    pub(crate) fn pooled_count(&self) -> usize {
        self.pool.len()
    }

    /// How many off-screen tiles are currently retained in the drape LRU cache.
    #[cfg(test)]
    pub(crate) fn cached_count(&self) -> usize {
        self.cached.len()
    }

    /// Counts in the rendering stats of `context` the drapes whose textures
    /// are made, and the bytes of their textures (including any cached and
    /// pooled drape textures still resident on the GPU) and of the depths,
    /// stencils and composites they draw with.
    pub(crate) fn count(&self, context: &mut Context) {
        let (mut drapes, mut bytes) = (0, 0_u64);
        let active_textures = self
            .drapes
            .iter()
            .flat_map(|drape| &drape.stacks)
            .filter_map(|drape| drape.texture.as_ref().map(|(t, _)| t));
        let retired_textures = self
            .retired
            .iter()
            .flat_map(|retired| &retired.stacks)
            .filter_map(|stack| stack.as_ref().map(|s| &s.texture));
        for texture in active_textures.chain(retired_textures) {
            if let Some(texture) = context.texture(texture).filter(|texture| texture.gpu_texture().is_some()) {
                drapes += 1;
                bytes = bytes.saturating_add(texture.bytes_u64());
            }
        }
        let cached_textures =
            self.cached.iter().flat_map(|entry| &entry.stacks).filter_map(|stack| stack.as_ref().map(|s| &s.texture));
        for texture in cached_textures {
            if let Some(texture) = context.texture(texture).filter(|texture| texture.gpu_texture().is_some()) {
                bytes = bytes.saturating_add(texture.bytes_u64());
            }
        }
        for (texture, _) in &self.pool {
            if let Some(texture) = context.texture(texture).filter(|texture| texture.gpu_texture().is_some()) {
                bytes = bytes.saturating_add(texture.bytes_u64());
            }
        }
        let depth_stencil: u64 = (self.targets.iter())
            .filter(|targets| targets.depth_stencil.is_some())
            .map(|targets| attachment_bytes(Size::new(targets.side, targets.side), DEPTH_STENCIL))
            .sum();
        let composite: u64 = self.targets.iter().map(|targets| targets.layer_composite.bytes()).sum();
        let held = bytes.saturating_add(depth_stencil).saturating_add(composite);
        let stats = &mut context.rendering_stats().terrain;
        stats.drapes = drapes;
        stats.mem_drapes = usize::try_from(held).unwrap_or(usize::MAX);
    }

    /// Makes what the drapes that draw again draw with, and uploads the GPU
    /// objects of their draws and the masks of the tiles they clip to,
    /// through `gpu`, the context of `parameters`, the frame's. The drapes
    /// of a side share what they draw with, kept while a drape's texture has
    /// that side: a depth and stencil, made once one of them draws, and a
    /// layer composite, which takes the composited draw groups of those that
    /// draw again, and drops its textures where there are none.
    pub(crate) fn upload(&mut self, gpu: &mut dyn Gpu, parameters: &mut PaintParameters<'_>) {
        self.scratch.sides.clear();
        for side in self
            .drapes
            .iter()
            .flat_map(|drape| &drape.stacks)
            .filter_map(|drape| drape.texture.as_ref().map(|&(_, s)| s))
        {
            if !self.scratch.sides.contains(&side) {
                self.scratch.sides.push(side);
            }
        }
        let sides = &self.scratch.sides;
        self.targets.retain(|targets| sides.contains(&targets.side));
        for &side in sides {
            if self.targets.iter().all(|targets| targets.side != side) {
                let layer_composite = LayerComposite::default();
                self.targets.push(Targets { side, depth_stencil: None, layer_composite });
            }
        }
        let drapes = || self.drapes.iter().flat_map(|drape| &drape.stacks);
        let redraws_at = |drape: &StackDrape, side: u32| {
            drape.updated && drape.texture.as_ref().is_some_and(|&(_, texture_side)| texture_side == side)
        };
        for targets in self.targets.iter_mut().filter(|targets| targets.depth_stencil.is_none()) {
            if !drapes().any(|drape| redraws_at(drape, targets.side)) {
                continue;
            }
            // The drapes of the side then fail to draw.
            let size = Size::new(targets.side, targets.side);
            match parameters.context.device().attachment(gpu, "drape depth and stencil", size, DEPTH_STENCIL) {
                Ok(depth_stencil) => targets.depth_stencil = Some(depth_stencil),
                Err(error) => parameters.context.fail(format!("Making the drapes' depth and stencil failed: {error}")),
            }
        }
        for Drape { transform, clip_masks, stacks, .. } in &mut self.drapes {
            if !stacks.iter().any(|drape| drape.updated) {
                continue;
            }
            for drape in stacks.iter_mut().filter(|drape| drape.updated) {
                let layers = &drape.layers;
                drape.groups = DrawGroups::of(|visit| {
                    for layer in layers {
                        layer.draws.visit_groups(visit);
                    }
                });
                let context = &mut *parameters.context;
                for layer in &mut drape.layers {
                    layer.draws.upload(gpu, context, None);
                }
            }
            // The masks of the tiles of every stack that draws again, which
            // their passes clip to in turn.
            let mut clip_tiles: Vec<_> = (stacks.iter().filter(|drape| drape.updated))
                .flat_map(|drape| drape.groups.clip_tiles.iter().copied())
                .collect();
            clip_tiles.sort_unstable();
            clip_tiles.dedup();
            clip_masks.update(gpu, parameters.context, false, &clip_tiles, |tile| {
                (transform.projection_data_for_tile(tile, false)).ubo()
            });
        }
        for targets in &mut self.targets {
            let redrawn =
                self.drapes.iter().flat_map(|drape| &drape.stacks).filter(|drape| redraws_at(drape, targets.side));
            let composited: Vec<_> = redrawn.flat_map(|drape| drape.groups.composited.iter().copied()).collect();
            let size = Size::new(targets.side, targets.side);
            let formats = FrameCopyFormats { color: COLOR, depth_stencil: None };
            targets.layer_composite.update(
                gpu,
                parameters.context,
                crate::render::layer_composite::CompositeFrame {
                    size,
                    formats: Some(formats),
                    copy_for_alpha: false,
                    sample_count: 1,
                    transient_msaa: true,
                    allow_frame_depth: false,
                },
                &composited,
            );
        }
    }

    /// Draws each drape that draws again into its texture, through `gpu`,
    /// the context of `parameters`, the frame's, outside any pass, after
    /// the targets of its layers' draws, and then its texture's mips: its layers' opaque draws front to back, then
    /// their translucent ones back to front, over transparent texels. A
    /// drape with a layer that blends in the shader draws into the layer
    /// composite's frame texture, which is then copied into its own. A drape
    /// that fails to draw fails the frame, and draws again in the next.
    pub(crate) fn render(&mut self, gpu: &mut dyn Gpu, parameters: &mut PaintParameters<'_>) {
        for Drape { transform, clip_masks, stacks, .. } in &mut self.drapes {
            for drape in stacks.iter_mut().filter(|drape| drape.updated) {
                let StackDrape { texture: Some((texture, side)), layers, groups, drawn, key, .. } = drape else {
                    continue;
                };
                *drawn = None;
                // Without its side's depth and stencil, the upload said why.
                let Some(Targets { depth_stencil: Some(depth_stencil), layer_composite, .. }) =
                    self.targets.iter_mut().find(|targets| targets.side == *side)
                else {
                    continue;
                };
                let (depth_stencil, size) = (depth_stencil.id(), Size::new(*side, *side));
                // The targets of the layers' draws, which they sample.
                for layer in layers.iter_mut() {
                    layer.draws.render_targets(gpu, parameters);
                }
                let color = match parameters.context.create_texture(gpu, texture) {
                    Ok(color) => color,
                    Err(error) => {
                        parameters.context.fail(format!("Making a drape's texture failed: {error}"));
                        continue;
                    }
                };
                let clear = LoadOp::Clear(Rgba::new(0.0, 0.0, 0.0, 0.0));
                let format = key.format();
                let frame_texture = layer_composite.frame_texture_for(&groups.composited);
                let pass_format = if frame_texture.is_some() { COLOR } else { format };
                let pass = OpenPass {
                    label: "drape",
                    color: Some(ColorAttachment::stored(frame_texture.unwrap_or(color), clear)),
                    // The side's depth and stencil, which only the drape's
                    // pass reads.
                    depth_stencil: Some(DepthStencilAttachment::cleared(depth_stencil, StoreOp::Discard)),
                    size,
                    targets: TargetFormats::single(Some(pass_format), Some(DEPTH_STENCIL)),
                };
                // The layers above the lowest group that draws without depth
                // draw after the opaque pass, in their order.
                let mut state = crate::render::paint_parameters::PassState::new(
                    Pass::Opaque,
                    crate::render::paint_parameters::LayerDepthLayout::for_groups(groups.count, false),
                    mln_gfx::gpu::Scissor::whole(size),
                );
                let new_pass_clears =
                    parameters.context.caps().stencil_clear() == mln_gfx::gpu::StencilClearMethod::NewPass;
                let mut opaque_pass_cutoff = None;
                let mut stencil_budget = 0;
                for layer in layers.iter() {
                    layer.draws.visit_groups(&mut |group| {
                        step_opaque_cutoff(&mut opaque_pass_cutoff, group.bypasses_depth());
                        state.account_group(group, Some(layer_composite), &mut stencil_budget, new_pass_clears);
                    });
                }
                state.opaque_pass_cutoff = opaque_pass_cutoff.unwrap_or(0);
                let mut drape_parameters =
                    parameters.drape(transform, clip_masks, Some(layer_composite), size, key.target());
                let drawn_pass = drape_parameters
                    .with_pass(gpu, pass, state, |gpu, drape_parameters| {
                        drape_parameters.pass_state.pass = Pass::Opaque;
                        drape_parameters.pass_state.current_layer = 0;
                        for layer in layers.iter_mut().rev() {
                            layer.draws.render(gpu, drape_parameters, DrawOrder::TopDown, None);
                        }
                        drape_parameters.pass_state.pass = Pass::Translucent;
                        drape_parameters.pass_state.current_layer = (groups.count as u32).wrapping_sub(1);
                        for layer in layers.iter_mut() {
                            layer.draws.render(gpu, drape_parameters, DrawOrder::BottomUp, None);
                        }
                        // A drape whose frame doesn't reach it failed, as one
                        // whose pass did.
                        match frame_texture {
                            Some(_) => {
                                let present = OpenPass {
                                    label: "drape",
                                    color: Some(ColorAttachment::stored(color, clear)),
                                    depth_stencil: None,
                                    size,
                                    targets: TargetFormats::single(Some(format), None),
                                };
                                drape_parameters.present_frame(gpu, present)
                            }
                            None => Ok(()),
                        }
                    })
                    .and_then(|presented| presented);
                match drawn_pass.and_then(|()| parameters.context.generate_mipmaps(gpu, texture)) {
                    Ok(()) => {
                        *drawn = Some(std::mem::take(key));
                        parameters.context.rendering_stats().terrain.drapes_drawn += 1;
                    }
                    Err(error) => parameters.context.fail(format!("Drawing a drape failed: {error}")),
                }
            }
        }
    }
}

/// Prunes empty tiles and occluders that neither draw, fade, nor clip any
/// ancestor data tile in this layer, and sorts the remaining tile stamps
/// canonically so camera-distance ordering swaps between disjoint tiles do not
/// invalidate a drape's key.
fn canonicalize_layer_tiles(
    tiles: &mut Vec<TileStamp>,
    start: usize,
    globe: bool,
    buckets: &mut Vec<OverscaledTileID>,
) {
    let slice = &tiles[start..];
    match slice.len() {
        0 => return,
        1 => {
            if slice[0].bucket.is_none() && !slice[0].fading {
                tiles.truncate(start);
            }
            return;
        }
        _ => {}
    }
    buckets.clear();
    let mut any_fading = false;
    for stamp in slice {
        if stamp.bucket.is_some() {
            buckets.push(stamp.tile);
        } else if stamp.fading {
            any_fading = true;
        }
    }
    if buckets.is_empty() && !any_fading {
        tiles.truncate(start);
        return;
    }
    let min_bucket_z = buckets.iter().map(|tile| tile.canonical.z).min().unwrap_or(u8::MAX);
    let mut write = start;
    for read in start..tiles.len() {
        let stamp = tiles[read];
        let needed = stamp.bucket.is_some()
            || stamp.fading
            || (stamp.tile.canonical.z > min_bucket_z
                && buckets.iter().any(|other| {
                    other.canonical.z < stamp.tile.canonical.z
                        && (globe || other.wrap == stamp.tile.wrap)
                        && stamp.tile.canonical.is_child_of(&other.canonical)
                }));
        if needed {
            tiles[write] = stamp;
            write += 1;
        }
    }
    tiles.truncate(write);
    let layer_tiles = &mut tiles[start..];
    if layer_tiles.len() > 1 {
        layer_tiles.sort_unstable_by_key(|stamp| (stamp.tile, stamp.source_wrap));
    }
}

/// Restores a previously dropped drape for `tile` from the off-screen LRU
/// `cached` or active stand-in `retired` lists.
fn take_offscreen(
    cached: &mut Vec<RetiredDrape>,
    retired: &mut Vec<RetiredDrape>,
    tile: OverscaledTileID,
) -> Option<RetiredDrape> {
    if let Some(index) = cached.iter().position(|entry| entry.tile == tile) {
        return Some(cached.remove(index));
    }
    if let Some(index) = retired.iter().position(|entry| entry.tile == tile) {
        return Some(retired.swap_remove(index));
    }
    None
}

/// Inserts or refreshes `entry` at the MRU back of `cached`, merging into any
/// existing entry for the same tile and recycling replaced textures into `pool`.
fn push_cached_drape(cached: &mut Vec<RetiredDrape>, pool: &mut Vec<(Texture, u32)>, mut entry: RetiredDrape) {
    if let Some(index) = cached.iter().position(|existing| existing.tile == entry.tile) {
        let mut existing = cached.remove(index);
        if existing.stacks.len() == entry.stacks.len() {
            for (dst, src) in existing.stacks.iter_mut().zip(entry.stacks.drain(..)) {
                if let Some(src) = src
                    && let Some(replaced) = dst.replace(src)
                {
                    recycle_into(pool, replaced.texture, replaced.side);
                }
            }
            existing.target_size = entry.target_size;
            cached.push(existing);
            return;
        }
        for stack in existing.stacks.into_iter().flatten() {
            recycle_into(pool, stack.texture, stack.side);
        }
    }
    cached.push(entry);
}

/// Evicts oldest off-screen cached drapes (index 0 first) into `pool` until
/// the retained texture bytes fit within `budget`.
fn evict_cached_drapes(cached: &mut Vec<RetiredDrape>, pool: &mut Vec<(Texture, u32)>, budget: u64) {
    let mut total: u64 = cached
        .iter()
        .flat_map(|entry| &entry.stacks)
        .flatten()
        .map(|stack| texture_bytes(stack.side))
        .fold(0u64, u64::saturating_add);
    while total > budget && !cached.is_empty() {
        let evicted = cached.remove(0);
        for stack in evicted.stacks.into_iter().flatten() {
            total = total.saturating_sub(texture_bytes(stack.side));
            recycle_into(pool, stack.texture, stack.side);
        }
    }
}

/// Stores a dropped drape texture in `pool` for same-side reuse while below
/// [`MAX_POOLED_TEXTURES`].
fn recycle_into(pool: &mut Vec<(Texture, u32)>, texture: Texture, side: u32) {
    if pool.len() < MAX_POOLED_TEXTURES {
        pool.push((texture, side));
    }
}

/// Whether `texture`, of `context`'s store, is of `format`.
fn has_format(context: &Context, texture: &Texture, format: TextureFormat) -> bool {
    context.texture(texture).is_some_and(|texture| texture.format() == format)
}

/// Reuses a pooled drape texture of `side` texels and `format` if available,
/// otherwise allocates a new one in `context`.
fn take_or_create_texture(
    pool: &mut Vec<(Texture, u32)>,
    context: &mut Context,
    side: u32,
    format: TextureFormat,
) -> Texture {
    let reusable =
        |(texture, pooled_side): &(Texture, u32)| *pooled_side == side && has_format(context, texture, format);
    if let Some(index) = pool.iter().position(reusable) {
        pool.swap_remove(index).0
    } else {
        drape_texture(context, side, format)
    }
}

/// A drape's texture of `side` texels a side and `format`, made in `context`'s store,
/// mipmapped and sampled through its mips, anisotropically, clamped to its
/// edges.
fn drape_texture(context: &mut Context, side: u32, format: TextureFormat) -> Texture {
    context.add_texture_with(|texture| {
        texture.set_size(Size::new(side, side));
        texture.set_format(format);
        texture.set_render_target();
        texture.set_mipmapped(true);
        texture.set_sampler(SamplerState {
            filter: TextureFilterType::Linear,
            wrap_u: TextureWrapType::Clamp,
            wrap_v: TextureWrapType::Clamp,
            max_anisotropy: MAX_ANISOTROPY,
            mipmapped: true,
            compare: None,
        });
    })
}

#[cfg(test)]
mod tests {
    use mln_style::geo::LatLng;
    use mln_style::tile_id::CanonicalTileID;

    use super::*;
    use crate::camera::transform::Transform;
    use crate::camera::{CameraOptions, ConstrainMode, ViewProjection};
    use crate::render::terrain::{ElevationRanges, TerrainTile};

    #[test]
    fn a_change_in_baked_lighting_invalidates_blended_drapes_even_during_zoom() {
        let drawn = DrapeKey { blend_light: Some([1.0; 4]), ..Default::default() };
        let mut current = DrapeKey { blend_light: drawn.blend_light, ..Default::default() };
        assert!(current.same(&drawn));
        assert!(current.same_except_zoom(&drawn));
        current.blend_light = Some([0.6, 0.7, 0.8, 1.0]);
        assert!(!current.same(&drawn));
        assert!(!current.same_except_zoom(&drawn));
        current.blend_light = Some([1.0, 1.0, 1.0, 0.5]);
        assert!(!current.same(&drawn));
        assert!(!current.can_stand_in(&drawn));
    }

    /// A view of the globe at `zoom` over 512 by 512 pixels.
    fn globe(center: LatLng, zoom: f64) -> View {
        let mut transform = Transform::new(ConstrainMode::HeightOnly);
        transform.resize(mln_style::size::Size::new(512, 512)).unwrap();
        transform.set_projection(ViewProjection::vertical_perspective());
        transform.jump_to(&CameraOptions { center: Some(center), zoom: Some(zoom), ..Default::default() });
        assert!(transform.view().is_globe());
        transform.view().clone()
    }

    /// On the globe, a drape draws its layers as on Mercator, so they draw as
    /// flat as on a Mercator map: its view isn't the globe's, and its tile
    /// projects through the Mercator matrix onto its texture.
    #[test]
    fn a_globe_drape_draws_on_mercator() {
        let view = globe(LatLng::new(30.0, 20.0).unwrap(), 3.0);
        let id = OverscaledTileID::new(3, 0, CanonicalTileID::new(3, 4, 3));
        let cover = TerrainCover {
            source_id: "dem".to_owned(),
            tile_size: 512,
            tiles: vec![TerrainTile { id, dem: None }],
            center: None,
            dem_tiles: Vec::new(),
            ranges: ElevationRanges::default(),
            world: mln_style::crs::WorldMapping::default(),
            full_globe: view.projection_transition() >= 1.0,
        };
        let mut drapes = Drapes::default();
        let proj = TransformParameters::new(&view).proj_matrix;
        drapes.begin(&view, &proj, 1.0, &cover, 1, (u64::MAX, 4096));
        let transform = &drapes.drapes[0].transform;
        assert!(!transform.view.is_globe());
        let tile = id.to_unwrapped();
        let projection = transform.projection_data_for_tile(&tile, false);
        let mercator = TransformParameters::for_drape(&view.mercator(), 1.0, &tile);
        assert_eq!(mercator.proj_matrix * view.mercator().tile_matrix(&tile), projection.main_matrix);
        assert_eq!(0.0, projection.projection_transition);
    }

    /// The largest drape side fits the device and caps at [`MAX_DRAPE_SIZE`];
    /// per-tile sizing picks the smallest power of two meeting the tile's
    /// physical screen span with hysteresis.
    #[test]
    fn drape_size_tracks_screen_span_with_hysteresis_and_device_cap() {
        assert_eq!(1024, max_drape_size(512, 1.0, 16384));
        assert_eq!(2048, max_drape_size(512, 2.0, 16384));
        assert_eq!(512, max_drape_size(128, 2.0, 16384));
        assert_eq!(1024, max_drape_size(512, 2.0, 1024));
        assert_eq!(1, max_drape_size(512, 2.0, 0));

        // 1× displays stay capped at 2× tile_size even if perspective span exceeds 1280 px.
        assert_eq!(1024, drape_size_for_span(512, 1.0, 2000.0, None, 4096));

        // Fresh high-DPI tiles keep the 2× tile_size floor (1024 for 512 px tiles) and
        // step up to 2048 once physical span exceeds 1.25× (1280 px).
        assert_eq!(1024, drape_size_for_span(512, 2.0, 512.0, None, 4096));
        assert_eq!(1024, drape_size_for_span(512, 2.0, 1280.0, None, 4096));
        assert_eq!(2048, drape_size_for_span(512, 2.0, 1281.0, None, 4096));
        assert_eq!(2048, drape_size_for_span(512, 3.0, 3200.0, None, 4096));

        // Existing 2048 tile stays 2048 in the deadband (1126..=1280), shrinks at <=1126.
        assert_eq!(2048, drape_size_for_span(512, 2.0, 1200.0, Some(2048), 4096));
        assert_eq!(2048, drape_size_for_span(512, 2.0, 1127.0, Some(2048), 4096));
        assert_eq!(1024, drape_size_for_span(512, 2.0, 1126.0, Some(2048), 4096));

        // Existing 1024 tile stays 1024 in the deadband, grows at >1280, never drops below floor.
        assert_eq!(1024, drape_size_for_span(512, 2.0, 1200.0, Some(1024), 4096));
        assert_eq!(2048, drape_size_for_span(512, 2.0, 1281.0, Some(1024), 4096));
        assert_eq!(1024, drape_size_for_span(512, 2.0, 400.0, Some(1024), 4096));
    }

    /// The bytes of three tiles' two drapes each, of `sizes`, and of the
    /// depth and stencil of each side.
    fn held(sizes: [u32; 3]) -> u64 {
        held_bytes(&sizes, &[2; 3])
    }

    /// The cap counts a depth and stencil for each side the drapes have, and
    /// nothing for a tile whose drapes hold no texture.
    #[test]
    fn the_cap_counts_the_depth_and_stencil_of_each_side() {
        let side = |size: u32| attachment_bytes(Size::new(size, size), DEPTH_STENCIL);
        assert_eq!(
            4 * texture_bytes(2048) + 2 * texture_bytes(1024) + side(2048) + side(1024),
            held([2048, 2048, 1024])
        );
        assert_eq!(texture_bytes(1024) + side(1024), held_bytes(&[2048, 1024], &[0, 1]));
    }

    /// The cap lowers the largest side of three tiles' two drapes each, from
    /// 2048 texels, a step at a time, for the tiles farthest from the center
    /// first, as far as it needs, to a texel: every tile takes a side before
    /// any takes the next one down.
    #[test]
    fn the_cap_lowers_the_sides_of_the_farthest_tiles_first() {
        let cases = [
            (u64::MAX, [2048, 2048, 2048]),
            (held([2048, 2048, 1024]), [2048, 2048, 1024]),
            (held([2048, 1024, 1024]), [2048, 1024, 1024]),
            (held([2048, 1024, 1024]) - 1, [1024, 1024, 1024]),
            (held([1024, 1024, 1024]) - 1, [1024, 1024, 512]),
            (held([1024, 1024, 512]) - 1, [1024, 512, 512]),
            (held([128, 128, 128]) - 1, [128, 128, 64]),
            (0, [1, 1, 1]),
        ];
        for (cap, expected) in cases {
            let mut sizes = [2048; 3];
            cap_sizes(&mut sizes, &[2; 3], cap);
            assert_eq!(expected, sizes, "cap {cap}");
        }
    }

    #[test]
    fn ancestor_drape_coords_maps_child_subrect() {
        let tile = |z, x, y, wrap| OverscaledTileID::new(z, wrap, CanonicalTileID::new(z, x, y));
        let cases = [
            // Direct children of (2, 1, 1):
            (tile(3, 2, 2, 0), tile(2, 1, 1, 0), false, Some([0.5, 0.0, 0.0, 0.0])),
            (tile(3, 3, 2, 0), tile(2, 1, 1, 0), false, Some([0.5, 0.5, 0.0, 0.0])),
            (tile(3, 2, 3, 0), tile(2, 1, 1, 0), false, Some([0.5, 0.0, 0.5, 0.0])),
            (tile(3, 3, 3, 0), tile(2, 1, 1, 0), false, Some([0.5, 0.5, 0.5, 0.0])),
            // Grandchild two zooms deeper:
            (tile(4, 7, 5, 0), tile(2, 1, 1, 0), false, Some([0.25, 0.75, 0.25, 0.0])),
            // Different world copy: rejected on Mercator, allowed on globe:
            (tile(3, 3, 2, 1), tile(2, 1, 1, 0), false, None),
            (tile(3, 3, 2, 1), tile(2, 1, 1, 0), true, Some([0.5, 0.5, 0.0, 0.0])),
            // Same zoom or non-ancestor:
            (tile(2, 1, 1, 0), tile(2, 1, 1, 0), false, None),
            (tile(3, 0, 0, 0), tile(2, 1, 1, 0), false, None),
        ];
        for (child, parent, globe, expected) in cases {
            assert_eq!(expected, ancestor_drape_coords(child, parent, globe), "{child:?} in {parent:?} globe={globe}");
        }
    }

    #[test]
    fn tile_distance_sq_ranks_mixed_lod_and_wrapped_tiles() {
        let tile = |z, x, y, wrap| OverscaledTileID::new(z, wrap, CanonicalTileID::new(z, x, y));
        // View centered in world copy 0 at (0.52, 0.52):
        // a nearby z=14 tile beats a coarse z=12 tile farther away.
        let near_z14 = tile(14, (0.52_f64 * 16384.0) as u32, (0.52_f64 * 16384.0) as u32, 0);
        let far_z12 = tile(12, (0.60_f64 * 4096.0) as u32, (0.60_f64 * 4096.0) as u32, 0);
        assert!(tile_distance_sq(near_z14, (0.52, 0.52), false) < tile_distance_sq(far_z12, (0.52, 0.52), false));

        // On Mercator with center in world copy 1 (x = 1.1), a tile in copy 1
        // beats the same canonical tile in copy 0.
        let same_copy = tile(2, 0, 2, 1);
        let other_copy = tile(2, 0, 2, 0);
        assert!(tile_distance_sq(same_copy, (1.1, 0.6), false) < tile_distance_sq(other_copy, (1.1, 0.6), false));
    }

    #[test]
    fn scheduled_repaint_disables_zoom_deferral() {
        use std::sync::atomic::{AtomicBool, Ordering};

        use mln_style::layer::{LayerStyle, SourceKind, StyleLayerType};
        use mln_style::property::evaluation::PropertyEvaluationParameters;
        use mln_style::time::Instant;

        use crate::layer::{EvaluateCx, Evaluation, FrameTile, Layer, LayerValues, NoTiles, PrepareCx};
        use crate::registry::RegistryBuilder;

        #[derive(Default)]
        struct ScheduledStyle;
        impl StyleLayerType for ScheduledStyle {
            fn schema(&self) -> &mln_style::property::LayerSchema {
                static SCHEMA: mln_style::property::LayerSchema = mln_style::static_layer_schema!(
                    "test.drape-scheduled",
                    SourceKind::None,
                    false,
                    &[],
                    &[],
                    &[],
                    &[]
                );
                &SCHEMA
            }
        }

        struct ScheduledLayer(Arc<AtomicBool>);
        impl Layer for ScheduledLayer {
            type Style = ScheduledStyle;
            type Input = NoTiles;
            type Tile = ();

            fn new(values: &LayerValues) -> Self {
                ScheduledLayer(values.style.extra_ref().cloned().unwrap_or_default())
            }

            fn evaluate(&mut self, cx: EvaluateCx<'_>) -> Evaluation {
                let repaint = if self.0.load(Ordering::Relaxed) {
                    Repaint::At(cx.time_point().unwrap() + Duration::from_millis(50))
                } else {
                    Repaint::Idle
                };
                Evaluation { repaint, ..Evaluation::TRANSLUCENT }
            }

            fn prepare(&mut self, _cx: &mut PrepareCx<'_, '_, Self>, _tiles: &[FrameTile<'_, Self>], _out: &mut Draws) {
            }
        }

        let mut builder = RegistryBuilder::new();
        builder.add_layer_type::<ScheduledLayer>().unwrap();
        let registry = builder.build();
        let layer_type = registry.layer_type(ScheduledStyle.name()).unwrap();

        let scheduled = Arc::new(AtomicBool::new(true));
        let mut style =
            LayerStyle::new(mln_style::layer::style_entry::<ScheduledStyle>(), "scheduled".to_owned(), String::new());
        style.set_extra(Arc::clone(&scheduled));
        let style: Arc<LayerStyle> = Arc::new(style);
        let mut render_layer = layer_type.create_render_layer(&style).unwrap();

        let key_at = |layer: &dyn RenderLayer, zoom: f64| {
            let view = globe(LatLng::new(30.0, 20.0).unwrap(), zoom);
            let id = OverscaledTileID::new(3, 0, CanonicalTileID::new(3, 4, 3));
            let cover = TerrainCover {
                source_id: "dem".to_owned(),
                tile_size: 512,
                tiles: vec![TerrainTile { id, dem: None }],
                center: None,
                dem_tiles: Vec::new(),
                ranges: ElevationRanges::default(),
                world: mln_style::crs::WorldMapping::default(),
                full_globe: view.projection_transition() >= 1.0,
            };
            let mut drapes = Drapes::default();
            let proj = TransformParameters::new(&view).proj_matrix;
            drapes.begin(&view, &proj, 1.0, &cover, 1, (u64::MAX, 4096));
            drapes.key_layer(0, layer, None, false, None);
            drapes.drapes[0].stacks[0].key.zoom = zoom;
            std::mem::take(&mut drapes.drapes[0].stacks[0].key)
        };

        let t0 = Instant::now();
        let mut eval_params = PropertyEvaluationParameters::new(3.0);
        eval_params.now = Some(t0);
        render_layer.evaluate(&eval_params);
        let drawn_with_deadline = key_at(&*render_layer, 3.0);
        assert!(drawn_with_deadline.has_transition);

        // When the scheduled deadline fires during an active zoom gesture and
        // the animation finishes (returning repaint_at: None), the cached drape
        // must not stand in for the updated evaluation.
        scheduled.store(false, Ordering::Relaxed);
        eval_params.now = Some(t0 + Duration::from_millis(50));
        render_layer.evaluate(&eval_params);
        let after_deadline = key_at(&*render_layer, 3.05);
        assert!(!after_deadline.has_transition);
        assert!(!after_deadline.same_except_zoom(&drawn_with_deadline));

        // Once redrawn in the idle state, normal zoom deferral resumes.
        let idle_next = key_at(&*render_layer, 3.10);
        assert!(idle_next.same_except_zoom(&after_deadline));
    }
}
