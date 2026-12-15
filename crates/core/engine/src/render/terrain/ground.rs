//! The ground that the layers that stand on terrain stand on, and hide
//! behind, in a frame: the ground the frame's surface drew, which gives
//! their points their heights ([`TileGround`]), and the depth of that
//! ground, which the layers that hide behind it read.

use std::sync::{Arc, Weak};

use mln_gfx::gpu::{ColorAttachment, DepthStencilAttachment, Gpu, LoadOp, StoreOp, TargetFormats, TextureFormat};
use mln_gfx::texture2d::SamplerState;
use mln_gfx::types::{TextureFilterType, TextureWrapType};
use mln_gfx::{AttributeDataType, Rgba, Size};

use super::elevation::TileGroundStamp;
use super::{TerrainElevation, TileGround};
use crate::draw::context::Context;
use crate::draw::objects::Mesh;
use crate::draw::resources::{GpuTexture, Resources};
use crate::draw::store::Texture;
use crate::draw::vertex::{VertexAttribute, VertexBinding};
use crate::draw::vertices::VertexBuffer;
use crate::render::paint_parameters::OpenPass;
use crate::tile::UnwrappedTileID;

/// The texel format of the ground's depth: an `f32`'s bits in RGBA8, which
/// every backend draws into and reads in a vertex stage.
const DEPTH_FORMAT: TextureFormat = TextureFormat::Rgba8Unorm;

/// The format of the depth attachment the ground's pass tests, so that the
/// nearest ground stays in its texture whatever order the tiles draw in:
/// one every backend draws into, as the layer composite's.
const DEPTH_STENCIL: TextureFormat = TextureFormat::Depth24PlusStencil8;

/// The ground of a frame: the ground its surface drew, and, where a layer
/// hides behind it, the texture of its depth.
pub struct FrameGround {
    elevation: Arc<TerrainElevation>,
    depth: Option<Texture>,
}

impl FrameGround {
    /// The ground `elevation`, whose depth draws into `depth` where a layer
    /// hides behind it.
    pub(crate) fn new(elevation: Arc<TerrainElevation>, depth: Option<Texture>) -> FrameGround {
        FrameGround { elevation, depth }
    }

    /// The ground the frame drew, whose `Arc` stays the same while it does.
    pub(crate) fn elevation(&self) -> &Arc<TerrainElevation> {
        &self.elevation
    }

    /// The ground under the points of `tile`.
    #[must_use]
    pub fn tile(&self, tile: UnwrappedTileID) -> TileGround<'_> {
        TileGround::new(&self.elevation, tile)
    }

    /// The texture of the ground's depth, where a layer hides behind it:
    /// each pixel's eye distance, an `f32`'s bits, least significant byte
    /// first, 0 where no ground drew.
    #[must_use]
    pub fn depth(&self) -> Option<&Texture> {
        self.depth.as_ref()
    }
}

/// The center of the point of a vertex of a point's quad at `a1`, the
/// point's position, doubled, plus the quad's corner (`add_point_quads`).
#[must_use]
pub fn point_center(a1: [i16; 2]) -> [i16; 2] {
    a1.map(|value| value >> 1)
}

/// Inclusive `[min, max]` tile-unit bounds of a set of sampled points.
pub(crate) fn point_bounds(mut points: impl Iterator<Item = [i16; 2]>) -> ([i16; 2], [i16; 2]) {
    let Some(first) = points.next() else {
        return ([0, 0], [0, 0]);
    };
    let (mut min, mut max) = (first, first);
    for [x, y] in points {
        min[0] = min[0].min(x);
        min[1] = min[1].min(y);
        max[0] = max[0].max(x);
        max[1] = max[1].max(y);
    }
    (min, max)
}

struct CachedTileGround {
    tile: UnwrappedTileID,
    bounds: ([i16; 2], [i16; 2]),
    stamp: TileGroundStamp,
}

struct CachedGroundHeights {
    of: Weak<TerrainElevation>,
    /// Per-tile terrain coverage stamp; avoids re-sampling unaffected tiles
    /// when distant terrain tiles enter or leave the cover.
    tile: CachedTileGround,
    vertices: VertexBuffer,
}

/// The heights of the ground under a draw's vertices, which an attribute or
/// storage buffer of its reads, and the ground they are of.
#[derive(Default)]
pub struct GroundHeights(Option<CachedGroundHeights>);

impl GroundHeights {
    /// Whether they are valid for `tile` under `ground`: O(1) when the global
    /// `TerrainElevation` pointer is unchanged, otherwise compares only the
    /// terrain tiles overlapping `tile`'s sampled point bounds.
    pub fn is_valid_for(&mut self, ground: &FrameGround, tile: UnwrappedTileID) -> bool {
        let Some(cached) = &mut self.0 else {
            return false;
        };
        let current = Arc::downgrade(ground.elevation());
        if Weak::ptr_eq(&cached.of, &current) {
            return cached.tile.tile == tile;
        }
        if cached.tile.tile == tile && ground.elevation().tile_stamp(tile, cached.tile.bounds) == cached.tile.stamp {
            cached.of = current;
            return true;
        }
        false
    }

    /// Makes them `heights`, of `ground`, through `res`: written over those
    /// they were where they fit, which their readers read still, else in a
    /// new buffer, which it returns for the readers to read. Records the
    /// per-tile terrain coverage stamp for `tile` and the inclusive point
    /// `bounds` so future frames can skip re-sampling when only unrelated
    /// terrain tiles change.
    pub fn write_for(
        &mut self,
        res: &mut Resources<'_>,
        ground: &FrameGround,
        tile: UnwrappedTileID,
        bounds: ([i16; 2], [i16; 2]),
        heights: &[f32],
    ) -> Option<VertexBuffer> {
        let stamp = ground.elevation().tile_stamp(tile, bounds);
        let tile = CachedTileGround { tile, bounds, stamp };
        let of = Arc::downgrade(ground.elevation());
        if let Some(cached) = &mut self.0
            && res.update_vertices(&cached.vertices, heights)
        {
            cached.of = of;
            cached.tile = tile;
            return None;
        }
        let vertices = res.dynamic_vertices(heights);
        self.0 = Some(CachedGroundHeights { of, tile, vertices: vertices.clone() });
        Some(vertices)
    }

    /// Over `ground`, makes them the heights of the ground under `centers`,
    /// points of `tile`, through `res`, unless they are valid for the tile
    /// still ([`is_valid_for`](Self::is_valid_for)). Returns the buffer for
    /// the readers to read where it is a new one
    /// ([`write_for`](Self::write_for)).
    pub fn stand(
        &mut self,
        res: &mut Resources<'_>,
        ground: &FrameGround,
        tile: UnwrappedTileID,
        centers: impl Iterator<Item = [i16; 2]> + Clone,
    ) -> Option<VertexBuffer> {
        if self.is_valid_for(ground, tile) {
            return None;
        }
        let bounds = point_bounds(centers.clone());
        let tile_ground = ground.tile(tile);
        let heights: Vec<f32> =
            centers.map(|[x, y]| tile_ground.height(glam::Vec2::new(f32::from(x), f32::from(y)))).collect();
        self.write_for(res, ground, tile, bounds, &heights)
    }
}

/// The attribute `name` of each vertex, which reads its height from
/// `heights`, an `f32` a vertex.
#[must_use]
pub fn height_binding(heights: &VertexBuffer, name: &'static str) -> VertexBinding {
    let attribute = VertexAttribute { name, format: AttributeDataType::Float, offset: 0 };
    VertexBinding::new(heights, size_of::<f32>() as u32, vec![attribute])
}

/// A tile's draw whose points stand on the ground: its mesh, and the
/// heights of the ground under its vertices, which an attribute of theirs
/// reads.
pub struct StandingDraw {
    pub mesh: Mesh,
    heights: GroundHeights,
}

impl StandingDraw {
    /// The draw of `mesh`, which stands on no ground yet.
    #[must_use]
    pub fn new(mesh: Mesh) -> Self {
        StandingDraw { mesh, heights: GroundHeights::default() }
    }

    /// Over `ground`, has the attribute `name` of the draw's vertices read the
    /// heights of the ground under `centers`, the center of each vertex's
    /// point in `tile`: those of the ground they were of while it stays the
    /// frame's, else written again, through `res`.
    pub fn stand(
        &mut self,
        res: &mut Resources<'_>,
        ground: Option<&FrameGround>,
        tile: UnwrappedTileID,
        name: &'static str,
        centers: &[[i16; 2]],
    ) {
        if let Some(ground) = ground
            && let Some(vertices) = self.heights.stand(res, ground, tile, centers.iter().copied())
            && let Some(attrs) = self.mesh.vertex_attributes_mut(res.context)
        {
            height_binding(&vertices, name).bind(attrs);
        }
    }
}

/// The texture of the ground's depth, of the frame's size, the depth
/// attachment it draws with, and the pass that draws it. The pass draws
/// into neither of the frame's attachments, which a window's framebuffer
/// can't share with other textures.
#[derive(Default)]
pub(crate) struct GroundDepth {
    texture: Option<(Texture, Size)>,
    /// The depth the pass tests, made with it, of the texture's size.
    depth: Option<GpuTexture>,
}

impl GroundDepth {
    /// The texture of a frame of `size` device pixels, rendered at half
    /// resolution per axis (4× fewer pixels and 4× less attachment VRAM; all
    /// shaders map NDC using the texture's actual dimensions).
    pub(crate) fn texture(&mut self, context: &mut Context, size: Size) -> Texture {
        let size = Size::new(size.width.div_ceil(2).max(1), size.height.div_ceil(2).max(1));
        match &self.texture {
            Some((texture, made)) if *made == size => texture.clone(),
            _ => {
                let texture = context.add_texture_with(|texture| {
                    texture.set_size(size);
                    texture.set_format(DEPTH_FORMAT);
                    texture.set_render_target();
                    texture.set_sampler(SamplerState {
                        filter: TextureFilterType::Nearest,
                        wrap_u: TextureWrapType::Clamp,
                        wrap_v: TextureWrapType::Clamp,
                        ..SamplerState::default()
                    });
                });
                self.depth = None;
                self.texture.insert((texture, size)).0.clone()
            }
        }
    }

    /// The pass that draws the ground into the texture, cleared to no
    /// ground, testing a depth attachment of its own, cleared too. `None`
    /// without a texture, or where making it through `gpu` failed, which
    /// fails the frame.
    pub(crate) fn pass(&mut self, gpu: &mut dyn Gpu, context: &mut Context) -> Option<OpenPass> {
        let (texture, size) = self.texture.as_ref()?;
        let made = context.create_texture(gpu, texture).and_then(|color| {
            if self.depth.is_none() {
                self.depth = Some(context.device().attachment(gpu, "ground depth", *size, DEPTH_STENCIL)?);
            }
            Ok(color)
        });
        let color = match made {
            Ok(color) => color,
            Err(error) => {
                context.fail(format!("Making the ground's depth failed: {error}"));
                return None;
            }
        };
        Some(OpenPass {
            label: "ground depth",
            color: Some(ColorAttachment { texture: color, load: LoadOp::Clear(Rgba::new(0.0, 0.0, 0.0, 0.0)) }),
            // The depth test's alone: the texture holds the ground's depth
            // that later passes read.
            depth_stencil: self
                .depth
                .as_ref()
                .map(|depth| DepthStencilAttachment::cleared(depth.id(), StoreOp::Discard)),
            size: *size,
            targets: TargetFormats { color: Some(DEPTH_FORMAT), depth_stencil: Some(DEPTH_STENCIL) },
        })
    }

    /// Drops the texture and its depth, in a frame that doesn't draw the
    /// ground's depth.
    pub(crate) fn clear(&mut self) {
        self.texture = None;
        self.depth = None;
    }
}

#[cfg(test)]
mod tests {
    use mln_style::crs::WorldMapping;
    use mln_style::tile_id::CanonicalTileID;
    use mln_style::tileset::RasterEncoding;

    use super::*;
    use crate::render::terrain::cover::{ElevationRanges, TerrainCover, TerrainTile};
    use crate::tile::OverscaledTileID;
    use crate::tile::dem::DemUnpack;

    // Terrain tiles enter and leave the cover as the camera pans, each time
    // with a new ground: a tile's heights are sampled again only for a change
    // of the ground under its own points.
    #[test]
    fn heights_stay_valid_when_an_unrelated_terrain_tile_changes() {
        let tile = |z, x, y| TerrainTile { id: OverscaledTileID::new(z, 0, CanonicalTileID::new(z, x, y)), dem: None };
        let ground = |tiles| {
            let cover = TerrainCover {
                source_id: "dem".to_owned(),
                tile_size: 512,
                tiles,
                center: None,
                dem_tiles: Vec::new(),
                ranges: ElevationRanges::default(),
                world: WorldMapping::default(),
                full_globe: false,
            };
            let unpack = DemUnpack::of(RasterEncoding::Terrarium);
            FrameGround::new(Arc::new(TerrainElevation::new(&cover, None, unpack, 1.0)), None)
        };
        let target = UnwrappedTileID::with_wrap(0, CanonicalTileID::new(2, 0, 0));
        let centers = [[0, 0], [8192, 8192]];
        crate::tests::with_context(|gpu, context| {
            let mut res = Resources::new(gpu, context);
            let mut heights = GroundHeights::default();
            assert!(!heights.is_valid_for(&ground(vec![tile(2, 0, 0)]), target));
            assert!(heights.stand(&mut res, &ground(vec![tile(2, 0, 0)]), target, centers.into_iter()).is_some());

            assert!(heights.is_valid_for(&ground(vec![tile(2, 3, 3), tile(2, 0, 0)]), target), "a tile elsewhere");
            assert!(!heights.is_valid_for(&ground(vec![tile(2, 0, 0), tile(2, 1, 0)]), target), "a tile on its edge");
        });
    }
}
