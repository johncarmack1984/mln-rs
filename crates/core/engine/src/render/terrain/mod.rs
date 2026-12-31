//! 3D terrain: the style's `terrain` drawn as a surface raised by a
//! raster-dem source, with the layers that drape over it drawn into
//! textures that the surface samples.
//!
//! Terrain draws once the style's terrain names a raster-dem source whose
//! tileset has loaded, outside tile mode, on every projection, on a backend
//! that makes its shader ([`RenderTerrain::make_shader`]). A frame without
//! terrain takes none of the steps below, which [`RenderTerrain`] runs for
//! each frame:
//!
//! 1. **Update**, before the sources update ([`RenderTerrain::update`]):
//!    terrain tiles cover the view ([`TerrainCover`]), culled by the DEM's
//!    elevation ranges ([`ElevationRanges`]), and the terrain's source keeps
//!    the DEM tiles they read loaded. Every source covers the view the same
//!    way.
//! 2. **Bind**, once the sources have updated ([`RenderTerrain::bind`]):
//!    each tile binds its DEM, and the ground the tiles draw
//!    ([`TerrainElevation`]) goes to the map, whose camera stands on it.
//! 3. **Encode**: the layers that drape draw nothing into the frame, but
//!    into the drapes of their stack ([`DrapeStacks`], [`Drapes`]); the
//!    surface makes a draw per tile and stack, which reads the DEM textures
//!    ([`RenderTerrain::update_dems`], [`RenderTerrain::update_draws`]).
//!    The layers that stand on terrain stand on the frame's ground
//!    ([`FrameGround`], [`RenderTerrain::update_ground`]): their points'
//!    heights are the ground's under them ([`TileGround`]).
//! 4. **Ground**: [draw terrain depth](`RenderTerrain::render_ground`) when
//!    a layer needs it for occlusion or screen-space fog.
//! 5. **Drapes**: before the frame's pass, the drapes whose layers draw
//!    from something new draw into their textures; the others keep theirs
//!    ([`RenderTerrain::render_drapes`]).
//! 6. **Surface**: the frame's pass draws each stack's surface where the
//!    stack's first layer draws, and between the stacks the layers that
//!    don't drape, flat ([`RenderTerrain::render`]). A stack with custom
//!    surface shading ([`SurfaceShading`]) draws with its own surface shader,
//!    and the surface applies the frame's fog to the shaded color.

mod cover;
mod dem_textures;
mod drapes;
mod draws;
mod elevation;
pub(crate) mod glsl;
mod ground;
pub(crate) mod hlsl;
mod mesh;
pub(crate) mod msl;
pub mod programs;
mod stacks;
pub mod ubo;
pub(crate) mod wgsl;

use std::rc::Rc;
use std::sync::Arc;

pub(crate) use cover::{ElevationRanges, TerrainCover};
#[cfg(test)]
pub(crate) use cover::{REMEMBERED_RANGES, TerrainTile};
pub(crate) use drapes::Drapes;
pub use elevation::{TerrainElevation, TileGround, TileGroundSampler};
pub use ground::{FrameGround, GroundHeights, StandingDraw, height_binding, point_bounds, point_center};
use mln_gfx::gpu::Gpu;
use mln_gfx::shaders::block::Block;
use mln_gfx::shaders::program::{Define, Program};
use mln_style::crs::WorldMapping;
use mln_style::hash::HashMap;
use mln_style::tile_id::CanonicalTileID;
use mln_style::tileset::RasterEncoding;
pub(crate) use stacks::{DrapeStacks, Draped};

use crate::draw::context::Context;
use crate::draw::store::Texture;
use crate::layer::layer_drawing::ChangedBuckets;
use crate::map::{MapMode, TerrainSkirtLength};
use crate::render::events::{RendererEvent, Repaint};
use crate::render::paint_parameters::PaintParameters;
use crate::render::terrain::cover::dem_contents;
use crate::render::terrain::dem_textures::DemTextures;
use crate::render::terrain::draws::TerrainDraws;
use crate::render::terrain::ground::GroundDepth;
use crate::render::terrain::ubo::TerrainProps;
use crate::render::update_parameters::UpdateParameters;
use crate::source::TileKind;
use crate::tile::DataTileID;
use crate::tile::dem::DemUnpack;
use crate::tile_store::source_tiles::SourceTiles;

/// How far the skirts of terrain tiles reach down at `zoom` in `world`, in
/// meters, or `None` for no skirts. `Auto` is a fifth of a tile's width in
/// meters ([`WorldMapping::world_extent_meters`]), which for Mercator is the
/// tile's width at the equator.
fn skirt_length(length: TerrainSkirtLength, zoom: f64, world: &WorldMapping) -> Option<f64> {
    match length {
        TerrainSkirtLength::Auto => Some(world.world_extent_meters() / zoom.max(0.0).exp2() / 5.0),
        TerrainSkirtLength::None => None,
    }
}

/// How the terrain's surface draws in a frame: how its DEM decodes, its
/// exaggeration and its skirts.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Surface {
    /// How the surface stands, the first members of its uniform block.
    pub(crate) props: TerrainProps,
    /// Whether the tiles have skirts.
    pub(crate) skirts: bool,
}

impl Surface {
    /// The surface of a DEM of `encoding`, raised by `exaggeration`, with
    /// skirts of `skirt_length` meters, or none.
    fn new(encoding: RasterEncoding, exaggeration: f32, skirt_length: Option<f64>) -> Surface {
        let unpack = DemUnpack::of(encoding);
        let props = TerrainProps {
            unpack: unpack.weights_and_base(),
            unpack_scale: unpack.scale,
            exaggeration,
            skirt_length: skirt_length.unwrap_or(0.0) as f32,
        };
        Surface { props, skirts: skirt_length.is_some() }
    }

    /// How the DEM decodes.
    fn unpack(&self) -> DemUnpack {
        let [r, g, b, base] = self.props.unpack;
        DemUnpack { weights: [r, g, b], base, scale: self.props.unpack_scale }
    }
}

/// Custom shading that a draped layer attaches to the terrain surface pass.
///
/// The layer draws view-independent data (such as slope vectors) into its
/// drape while [`LayerFrame::drape_lit`](crate::draw::LayerFrame::drape_lit)
/// is true, and the terrain surface pass shades each tile with
/// [`program`](Self::program) using the extra stack uniform and per-tile
/// storage blocks supplied here.
///
/// Such a drape keeps 10 bits of each color channel and 2 of alpha, and its
/// mips average covered and empty texels, so a program that needs a texel's
/// coverage reads it from a color channel that the layer draws it into.
pub trait SurfaceShading {
    /// The terrain surface [`Program`] used to draw tiles of this stack.
    ///
    /// Must use the terrain grid's `pos` (`Short4`) attribute, standard
    /// terrain textures (`shadow_map`, `drape`, `ground_dem` — or
    /// [`COMPOSITE_TEXTURES`](programs::COMPOSITE_TEXTURES) with `drape_below`
    /// and `drape_above` when [`composites_neighbors`](Self::composites_neighbors)
    /// is true), [`TERRAIN_DRAWABLE`](programs::TERRAIN_DRAWABLE) as its first
    /// per-draw storage block, and
    /// [`TERRAIN_SURFACE_BOTH`](programs::TERRAIN_SURFACE_BOTH) as uniform
    /// slot 0. Declaring the `SHADOWS` and
    /// [`LIGHTING`](programs::LIGHTING_DEFINE) defines opts into shadow
    /// reception and ground lighting (resolved by name against each program's
    /// [`Program::define_index`]).
    fn program(&self) -> &'static Program;

    /// Optional compile-time define (e.g. method specialization) active for
    /// this frame's terrain surface shader.
    fn shader_define(&self) -> Option<Define> {
        None
    }

    /// Optional stack-level uniform block bound beyond
    /// [`TERRAIN_SURFACE_BOTH`](programs::TERRAIN_SURFACE_BOTH).
    fn uniform_block(&self) -> Option<(&'static Block, &[u8])> {
        None
    }

    /// Updates any per-tile state for the terrain surface's current `tiles`
    /// in `world` before [`write_tile_block`](Self::write_tile_block) runs
    /// for each tile.
    fn set_tiles(&mut self, _tiles: &[CanonicalTileID], _world: &WorldMapping) {}

    /// Writes any extra per-tile storage block bytes for `tile` into `out`
    /// (after [`TERRAIN_DRAWABLE`](programs::TERRAIN_DRAWABLE)).
    fn write_tile_block(&self, _tile: &CanonicalTileID, _out: &mut Vec<u8>) {}

    /// Whether [`program`](Self::program) supports compositing adjacent plain
    /// drapes (`drape_below` at slot 3 and `drape_above` at slot 4) in the same
    /// terrain surface pass.
    fn composites_neighbors(&self) -> bool {
        false
    }

    /// Tells the shading whether the current frame's terrain pass composites
    /// an absorbed plain stack beneath (`has_below`) and/or above (`has_above`)
    /// this stack, before [`uniform_block`](Self::uniform_block) is read.
    fn set_composite_neighbors(&mut self, _has_below: bool, _has_above: bool) {}

    /// Writes extra per-tile storage block bytes for `tile` into `out`,
    /// including the UV transforms of any adjacent plain drapes absorbed
    /// beneath (`neighbor_below`) and/or above (`neighbor_above`) this stack.
    fn write_tile_block_with_neighbors(
        &self,
        tile: &CanonicalTileID,
        _neighbor_below: Option<[f32; 4]>,
        _neighbor_above: Option<[f32; 4]>,
        out: &mut Vec<u8>,
    ) {
        self.write_tile_block(tile, out);
    }
}

/// The textures of the DEM tiles that the frame's terrain tiles read, which
/// their draws bind.
pub(crate) struct DemBindings {
    /// The texture of each DEM tile, with its width in pixels.
    textures: HashMap<CanonicalTileID, (Texture, u32)>,
    /// A transparent 1×1 texture, of flat ground and of a drape that holds
    /// nothing.
    flat: Texture,
}

impl DemBindings {
    /// The texture of the DEM tile `dem`, with its width in pixels, if a
    /// tile reads it.
    pub(crate) fn dem(&self, dem: &DataTileID) -> Option<(&Texture, u32)> {
        self.textures.get(&dem.canonical).map(|(texture, dim)| (texture, *dim))
    }

    /// A transparent 1×1 texture.
    pub(crate) fn flat(&self) -> &Texture {
        &self.flat
    }
}

/// The terrain of the frames the renderer draws: whether it draws, the
/// tiles that cover the view, their drapes and their draws.
#[derive(Default)]
pub(crate) struct RenderTerrain {
    cover: Option<TerrainCover>,
    /// How the surface of the cover draws.
    surface: Surface,
    drapes: Drapes,
    draws: TerrainDraws,
    /// The ground the last update's cover drew, as the renderer last told
    /// the map; `None` while terrain doesn't draw.
    elevation: Option<Arc<TerrainElevation>>,
    /// The textures of the DEM tiles the frame's draws read.
    dem_textures: DemTextures,
    /// What the frame's draws bind of them; `None` without terrain.
    dems: Option<DemBindings>,
    /// The texture of the ground's depth, while the frame draws it.
    ground_depth: GroundDepth,
    /// The most bytes the drapes hold, the map's
    /// [`TerrainOptions::drape_memory_limit`], or `None` for no limit.
    ///
    /// [`TerrainOptions::drape_memory_limit`]: crate::map::TerrainOptions::drape_memory_limit
    drape_memory_limit: Option<u64>,
}

impl RenderTerrain {
    /// Brings the terrain to `parameters`, before the sources update: checks
    /// whether it draws, takes in the elevation ranges of the DEM tiles that
    /// have loaded, which the last cover's ranges remember, covers the view
    /// with its tiles and lists the DEM tiles they read. `dem` finds the
    /// tiles of a source by its id. Returns the cover while terrain draws;
    /// its tiles bind their DEM in [`bind`]. While terrain doesn't draw, it
    /// remembers no ranges. Terrain doesn't draw on a backend that failed to
    /// make its shader ([`make_shader`]): the map draws flat.
    ///
    /// [`bind`]: Self::bind
    /// [`make_shader`]: Self::make_shader
    pub(crate) fn update<'a>(
        &mut self,
        parameters: &UpdateParameters,
        dem: impl FnOnce(&str) -> Option<&'a SourceTiles>,
    ) -> Option<&TerrainCover> {
        let mut ranges = self.cover.take().map_or_default(|cover| cover.ranges);
        let style = &parameters.style;
        let terrain = style.terrain()?;
        if parameters.mode == MapMode::Tile || self.draws.failed() {
            return None;
        }
        // Terrain draws only once its source's tiles have a cover, and not
        // at all from a source whose tiles aren't raster-dem.
        let dem = dem(&terrain.source).filter(|dem| dem.info.kind == TileKind::Dem)?;
        let cover = dem.info.cover?;

        let skirt_length =
            skirt_length(parameters.terrain.skirt_length, parameters.view.zoom(), parameters.view.world());
        self.surface = Surface::new(dem.info.dem_encoding, terrain.exaggeration, skirt_length);
        self.drape_memory_limit = parameters.terrain.drape_memory_limit;

        let dem_zooms = cover.zoom_range;
        let tile_size = cover.tile_size;
        let max_overscale = style.source(&terrain.source)?.common().max_overscale_factor;
        ranges.update(dem, dem_zooms, cover::dem_zoom_delta(tile_size), max_overscale, f64::from(terrain.exaggeration));
        let view = &parameters.view;
        self.cover = Some(TerrainCover::new(view, &terrain.source, tile_size, dem_zooms, ranges));
        self.cover.as_ref()
    }

    /// Makes the surface's shader on `gpu` in `context` for the update of
    /// `parameters`, before [`update`], if its style has terrain. A backend
    /// that fails to make it draws no terrain.
    ///
    /// [`update`]: Self::update
    pub(crate) fn make_shader(&mut self, gpu: &mut dyn Gpu, context: &mut Context, parameters: &UpdateParameters) {
        if parameters.style.terrain().is_some() && parameters.mode != MapMode::Tile {
            self.draws.shaders(gpu, context, &parameters.view, false, false);
        }
    }

    /// Binds each terrain tile's DEM, once the sources have updated, from
    /// the tiles of the terrain's source that `dem` finds by its id. A
    /// frame's bindings are of the DEM tiles it has, so that a frame that
    /// has loaded draws each tile with its own.
    ///
    /// Returns whether the frame is grounded: whether the update
    /// ([`UpdateParameters::elevation`]) carries the ground the tiles now
    /// draw, the same `Arc`, or neither has one, as while terrain doesn't
    /// draw. Otherwise it tells the map of its current ground in `events`
    /// ([`RendererEvent::TerrainElevation`]), before the frame finishes.
    /// The ground keeps its `Arc` while the tiles, the DEM data they read and
    /// how it decodes stay the same.
    pub(crate) fn bind<'a>(
        &mut self,
        dem: impl FnOnce(&str) -> Option<&'a SourceTiles>,
        parameters: &UpdateParameters,
        events: &mut Vec<RendererEvent>,
    ) -> bool {
        let seen = parameters.elevation.as_deref();
        let Some(cover) = &mut self.cover else {
            if self.elevation.take().is_some() || seen.is_some() {
                events.push(RendererEvent::TerrainElevation(None));
            }
            return seen.is_none();
        };
        let tiles = dem(&cover.source_id);
        cover.bind(tiles);
        let ground = TerrainElevation::new(cover, tiles, self.surface.unpack(), self.surface.props.exaggeration);
        let drawn = match &mut self.elevation {
            Some(drawn) if drawn.draws_as(&ground) => drawn,
            slot => slot.insert(Arc::new(ground.with_clearance(tiles))),
        };
        let grounded = seen.is_some_and(|seen| std::ptr::addr_eq(seen, Arc::as_ptr(drawn)));
        if !grounded {
            events.push(RendererEvent::TerrainElevation(Some(Arc::<TerrainElevation>::clone(drawn))));
        }
        grounded
    }

    /// The ground the last update's cover drew, while terrain draws.
    pub(crate) fn ground(&self) -> Option<&Arc<TerrainElevation>> {
        self.elevation.as_ref()
    }

    /// The ground of the frame of the last update, where it has terrain and
    /// a layer `stands` on it: the ground its cover drew ([`ground`]), and,
    /// where a layer `reads_depth`, the texture of its depth, which the
    /// frame draws first ([`render_ground`]). Drops the ground's depth
    /// otherwise.
    ///
    /// [`ground`]: Self::ground
    /// [`render_ground`]: Self::render_ground
    pub(crate) fn update_ground(
        &mut self,
        parameters: &mut PaintParameters<'_>,
        stands: bool,
        reads_depth: bool,
    ) -> Option<Rc<FrameGround>> {
        let elevation = self.elevation.clone().filter(|_| stands && self.cover.is_some());
        let depth = elevation
            .as_ref()
            .filter(|_| reads_depth)
            .map(|_| self.ground_depth.texture(parameters.context, parameters.renderable_size));
        if depth.is_none() {
            self.ground_depth.clear();
        }
        Some(Rc::new(FrameGround::new(elevation?, depth)))
    }

    /// Drops offscreen cached terrain tile meshes, offscreen cached drapes,
    /// and pooled drape textures while preserving active tiles and drapes.
    pub(crate) fn clear_offscreen(&mut self) {
        self.draws.clear_offscreen();
        self.drapes.clear_offscreen();
    }

    /// The drapes of the last frame.
    pub(crate) fn drapes(&self) -> &Drapes {
        &self.drapes
    }

    /// How the surface of the last update's cover draws.
    #[cfg(test)]
    pub(crate) fn surface(&self) -> Surface {
        self.surface
    }

    /// The cover of the last update, while terrain draws: [`update`]'s.
    ///
    /// [`update`]: Self::update
    pub(crate) fn cover(&self) -> Option<&TerrainCover> {
        self.cover.as_ref()
    }

    /// Makes, in the encode, the textures of the DEM tiles of the terrain's
    /// source, which `dem` finds by its id, that the tiles of the last
    /// update's cover read, for the surface's draws; drops them in a frame
    /// without terrain.
    pub(crate) fn update_dems<'a>(
        &mut self,
        parameters: &mut PaintParameters<'_>,
        dem: impl FnOnce(&str) -> Option<&'a SourceTiles>,
    ) {
        let Some(cover) = &self.cover else {
            self.dem_textures = DemTextures::default();
            self.dems = None;
            return;
        };
        let context = &mut *parameters.context;
        let tiles = dem(&cover.source_id);
        let mut textures = HashMap::default();
        for (id, _) in cover.tiles.iter().filter_map(|tile| tile.dem) {
            if textures.contains_key(&id.canonical) {
                continue;
            }
            if let Some(dem) = tiles.and_then(|tiles| dem_contents(tiles.tile(&id)?)) {
                let dim = u32::try_from(dem.dem().dim).unwrap_or(0);
                textures.insert(id.canonical, (self.dem_textures.texture(context, dem), dim));
            }
        }
        self.dem_textures.finish_frame();
        let flat = self.dem_textures.flat(context);
        self.dems = Some(DemBindings { textures, flat });
    }

    /// Starts the encode's update of the drapes of the frame of the last
    /// update, of `stacks` stacks of draped layers, whose layers then make
    /// their draws in them ([`Drapes::update_layer`]); `None`, dropping the
    /// drapes, for a frame that doesn't draw terrain or no stack.
    pub(crate) fn begin_drapes(&mut self, parameters: &mut PaintParameters<'_>, stacks: usize) -> Option<&mut Drapes> {
        let Some(cover) = self.cover.as_ref().filter(|_| stacks > 0) else {
            self.drapes = Drapes::default();
            return None;
        };
        let max_texture_size = parameters.context.caps().max_texture_size;
        self.drapes.begin(
            parameters.view(),
            &parameters.transform_params.proj_matrix,
            parameters.pixel_ratio,
            cover,
            stacks,
            (self.drape_memory_limit.unwrap_or(u64::MAX), max_texture_size),
        );
        Some(&mut self.drapes)
    }

    /// Prepare each stack's surface and any depth passes the frame needs.
    pub(crate) fn update_draws(
        &mut self,
        gpu: &mut dyn Gpu,
        parameters: &mut PaintParameters<'_>,
        stacks: &DrapeStacks,
        layers: &mut [Box<dyn crate::layer::render_layer::RenderLayer>],
        (depth_first, ground): (bool, bool),
    ) {
        let cover = self.cover.as_ref().zip(self.dems.as_ref());
        self.draws.update(gpu, parameters, cover, self.surface, (&self.drapes, stacks, layers), (depth_first, ground));
    }

    /// Follow-up repaint needed for any deferred drapes from the last frame.
    pub(crate) fn drape_repaint(&self) -> Repaint {
        self.drapes.repaint()
    }

    /// Makes the drapes that show the buckets in `changed`, which changed,
    /// draw again.
    pub(crate) fn mark_changed(&mut self, changed: &ChangedBuckets) {
        self.drapes.mark_changed(changed);
    }

    /// Makes every drape draw again in the next frame, for a change that
    /// their keys don't tell: the style's images, or a frame that failed.
    pub(crate) fn redraw_drapes(&mut self) {
        self.drapes.redraw();
    }

    /// Drops the drapes once the map's center crossed the antimeridian: the
    /// tiles are the same ones under new ids, and the next frame draws their
    /// drapes again.
    pub(crate) fn handle_wrap_jump(&mut self) {
        self.drapes = Drapes::default();
        self.ground_depth.invalidate();
    }

    /// Forces the ground-depth texture to re-render on the next frame (e.g.
    /// after a failed render or submission).
    pub(crate) fn invalidate_ground_depth(&mut self) {
        self.ground_depth.invalidate();
    }

    pub(crate) fn shadow_group(&self) -> Option<&crate::draw::draws::Group> {
        self.draws.shadow_group()
    }

    pub(crate) fn shadow_group_mut(&mut self) -> Option<&mut crate::draw::draws::Group> {
        self.draws.shadow_group_mut()
    }

    /// Uploads the GPU objects of the frame's draws.
    pub(crate) fn upload(&mut self, gpu: &mut dyn Gpu, context: &mut Context) {
        self.draws.upload(gpu, context);
    }

    /// Uploads the drapes' draws and makes what they draw with, through
    /// `gpu`, the context of `parameters`, the frame's.
    pub(crate) fn upload_drapes(&mut self, gpu: &mut dyn Gpu, parameters: &mut PaintParameters<'_>) {
        self.drapes.upload(gpu, parameters);
    }

    /// Draws the drapes into their textures, outside any pass, before the
    /// frame's passes, whose surface samples them.
    pub(crate) fn render_drapes(&mut self, gpu: &mut dyn Gpu, parameters: &mut PaintParameters<'_>) {
        self.drapes.render(gpu, parameters);
    }

    /// Counts in the rendering stats of `context` what the drapes hold once
    /// a frame has drawn ([`Drapes::count`]).
    pub(crate) fn count(&self, context: &mut Context) {
        self.drapes.count(context);
    }

    /// Draws the surface of `stack`, which samples the stack's drapes, into
    /// the open pass of `gpu`, the context's.
    pub(crate) fn render(&mut self, stack: usize, gpu: &mut dyn Gpu, parameters: &mut PaintParameters<'_>) {
        self.draws.render(stack, gpu, parameters);
    }

    /// Draws the ground's depth, where the frame has a ground whose depth a
    /// layer reads ([`update_ground`]), in a pass of its own before the
    /// frame's passes, into its texture. Skips the pass when the cached
    /// texture already matches the current view, target, elevation, and
    /// surface.
    ///
    /// [`update_ground`]: Self::update_ground
    pub(crate) fn render_ground(&mut self, gpu: &mut dyn Gpu, parameters: &mut PaintParameters<'_>) {
        if !self.draws.draws_ground() {
            return;
        }
        let Some(size) = self.ground_depth.size() else {
            return;
        };
        let scissor = parameters.frame_scissor_in(size);
        if let Some(elevation) = &self.elevation
            && self.ground_depth.is_current(
                parameters.view(),
                parameters.renderable_size,
                scissor,
                elevation,
                self.surface,
            )
        {
            return;
        }
        let Some(pass) = self.ground_depth.pass(gpu, parameters.context) else {
            self.ground_depth.invalidate();
            return;
        };
        let state = crate::render::paint_parameters::PassState::new(
            crate::render::pass::Pass::Translucent,
            crate::render::paint_parameters::LayerDepthLayout::default(),
            scissor,
        );
        if let Err(error) = parameters.with_pass(gpu, pass, state, |gpu, parameters| {
            self.draws.render_ground(gpu, parameters);
        }) {
            self.ground_depth.invalidate();
            parameters.context.fail(format!("Rendering the ground's pass failed: {error}"));
        } else if let Some(elevation) = &self.elevation {
            self.ground_depth.mark_rendered(
                parameters.view().clone(),
                parameters.renderable_size,
                scissor,
                elevation,
                self.surface,
            );
        }
    }

    /// Draws the surface's depth alone into the open pass of `gpu`, the
    /// context's, where the frame's draws have it, so that the 3D layers
    /// that draw before the first stack's surface stand behind the ground.
    pub(crate) fn render_depth(&mut self, gpu: &mut dyn Gpu, parameters: &mut PaintParameters<'_>) {
        self.draws.render_depth(gpu, parameters);
    }

    /// Drops all it made from the map's data, for the renderer's
    /// `clear_data`: the cover and the elevation ranges it remembers, the
    /// drapes and the layers' drawings in them, the draws and the DEM
    /// textures. If it had told the map of the ground, it tells it in
    /// `events` that the ground is gone.
    pub(crate) fn clear_data(&mut self, events: &mut Vec<RendererEvent>) {
        if self.elevation.is_some() {
            events.push(RendererEvent::TerrainElevation(None));
        }
        *self = RenderTerrain::default();
    }
}

#[cfg(test)]
mod skirt_tests {
    use approx::assert_relative_eq;
    use mln_style::crs::{CrsPoint, TileMatrixSet};

    use super::*;

    #[test]
    fn auto_skirt_length_scales_by_meters_per_unit() {
        let mut crs = mln_style::crs::Crs::identity();
        crs.tile_matrix_set = TileMatrixSet::new(CrsPoint::new(0.0, 200.0), 200.0);
        crs.valid_bounds = crs.tile_matrix_set.full_bounds();
        crs.meters_per_unit = 0.3048;
        let world = WorldMapping::new(Arc::new(crs));
        let len = skirt_length(TerrainSkirtLength::Auto, 0.0, &world).unwrap();
        assert_relative_eq!(len, 200.0 * 0.3048 / 5.0, epsilon = 1e-12);
    }
}
