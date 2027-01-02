// Plain flat extrusions combine roofs and walls into one indexed draw per tile
// and pass. On devices that bind vertex buffers as storage buffers
// (`Caps::binds_vertex_buffers`), `FILL_EXTRUSION_PULLED` reads the compact
// outline buffer directly (`5 * local + 0..4` for wall corners, `5 * local + 4`
// for roofs, or bit 30 wide-roof mode for oversized polygons).
// On devices without storage-buffer vertex pulling (WebGL 2 / OpenGL ES),
// `FILL_EXTRUSION_UNIFIED` draws a compact per-vertex roof+wall buffer built on
// upload. Depth prepasses and shadow-map casters on unified paths use minimal
// `DEPTH_ONLY` shader variants that omit color, lighting, shadow, and fog work.
//
// Patterned layers and buckets with pitched roofs draw roofs and walls
// separately: roofs from the bucket's triangles and walls as instances of one
// static quad (or expanded wall quads on CPU rasterizers and non-pulled
// devices), reading the next outline vertex as attributes of their own.
//
// Over terrain, each extrusion stands on the ground under its polygon's
// centroid: the tile keeps that height for each vertex, paired with local
// ground height when wall occlusion is enabled (stride 2 on unified paths,
// stride 3 on split walls).
//
// A bucket with roofs that aren't flat has a second vector of vertices, each
// bucket vertex's place on its roof, which its roofs read per vertex and its
// walls per instance, or in a copy four times over as the quads' vertices.
// Its draws are of the programs' variants that read it, and its walls are
// never pulled: a program has no slot left to read that vector from.
//
// A translucent or patterned layer blends only its nearest surface over each
// pixel, at that extrusion's opacity: it draws into the frame's depth first
// and then in color where that depth is its own, using a stencil value so no
// pixel blends twice. Keeping the layer in the main render pass avoids an
// offscreen full-screen composite texture and mid-pass depth/stencil store and
// reload passes on mobile TBDR GPUs. An extrusion at opacity 0 draws nothing,
// so it hides nothing behind it.
//
// Wall occlusion attenuates ambient light near the ground. Its shaders
// (`WALL_OCCLUSION_DEFINE`) combine the lights per fragment so the height
// above the ground affects only ambient light and the shadow map affects
// only sunlight, before the sum is clamped.
//
// Ground occlusion darkens the ground near the walls in two steps.
// Each wall draws a quad on the ground around it into a target of the
// layer's own, half the frame's size, where a pixel keeps the darkest of the
// quads over it, so that the walls of a corner or of an alley darken the
// ground between them once. The same quads then draw onto the frame, after
// the layer's extrusions, which hide them, and darken it by what the target
// holds at each pixel, once a pixel.
//
// Over terrain, whose surface isn't the plane the quads lie on, the frame is
// each drape of the layers under the layer, which the surface then shows: the
// quads draw into the target and darken the drape as they do a flat map's
// frame, with the drape's flat projection of its tile. The darkening is then
// the ground's, which no extrusion's depth hides: a translucent extrusion
// shows it as it shows the ground. A drape draws the quads of the tiles that
// overlap it, so a wall darkens the ground past its tile's edge only where
// that tile's buffer has it too.

use std::mem::offset_of;

use mln_engine::camera::View;
use mln_engine::draw::ground::{FrameGround, GroundHeights};
use mln_engine::draw::projection::{SCENE_DEPTH_SETBACK, TileMatrix, TileTransform, tile_projection_ubo_with_depth};
use mln_engine::draw::rows::FeatureRows;
use mln_engine::draw::shadow::{FrameShadow, globe_light_position, light_position};
use mln_engine::draw::{
    Depth, Draw, DrawRange, Draws, IndexBuffer, LayerFrame, Mesh, MeshDesc, Pass, Resources, Target, Texture, Textures,
    Uniforms, VertexAttribute, VertexBinding, VertexBuffer,
};
use mln_engine::layer::{
    EvaluateCx, EvaluatedLayer, Evaluation, Features, FrameTile, GroundDepth, Hit, Layer, LayerValues, OnTerrain,
    PrepareCx, QueryRegion, ShadersCx, TileCx, TileData, bucket_indexes, bucket_vertices, derived_vertices,
};
use mln_engine::tile::{OverscaledTileID, UnwrappedTileID};
use mln_gfx::gpu::{Caps, ShaderKey};
use mln_gfx::projection_variant::ProjectionVariant;
use mln_gfx::shaders::bindings::{TextureSlot, VerticesBinding};
use mln_gfx::shaders::layer_ubo::ProjectionUBO;
use mln_gfx::shaders::program::{Program, Variants};
use mln_gfx::types::TextureChannelDataType;
use mln_gfx::{AttributeDataType, ColorMode, CullFaceMode, DepthMaskType, DrawMode, Rgba, Size};
use mln_style::color::Color;
use mln_style::constants::TILE_SIZE_D;
use mln_style::expression::Dependency;
use mln_style::layers::fill_extrusion_layer_properties::{layout_slots, paint_slots};
use mln_style::layers::{FILL_EXTRUSION_LAYOUT_SCHEMA, FillExtrusion, FillExtrusionLayoutStyle, FillExtrusionPaint};
use mln_style::light::LightPaint;
use mln_style::property::DataDriven;
#[cfg(feature = "fill-extrusion-roof")]
use mln_style::property::PropValue;
use mln_style::types::{FillExtrusionRoofOrientationType, FillExtrusionRoofShapeType, TranslateAnchorType};

use crate::layers::atlas_binding::AtlasBinding;
use crate::layers::fill_extrusion::bucket::{
    ExtrusionRowVertex, ExtrusionUnifiedVertex, FillExtrusionBinders, FillExtrusionBucket, FillExtrusionLayoutSpec,
    FillExtrusionLayoutVertex, FillExtrusionRoofVertex, FillExtrusionStaticVertex, FillExtrusionWallVertex, RoofStyle,
    WallRowVertex,
};
use crate::layers::fill_extrusion::elevation::reads_elevation;
use crate::layers::fill_extrusion::programs;
use crate::layers::fill_extrusion::ubo::{FillExtrusionDrawableUBO, FillExtrusionPropsUBO, FillExtrusionTilePropsUBO};
use crate::layers::pattern::pattern_pixel_coord;
use crate::layers::pattern_layout::PatternLayout;
use crate::layers::segments::SegmentBase;
use crate::layers::tile_coverage::{TileClip, tile_clips};
use crate::layers::{is_undefined, may_crossfade, per_feature};

/// The ids of the buffers that the draws bind.
const WALL_VERTICES_ID: VerticesBinding = programs::FILL_EXTRUSION_PULLED.vertices_binding("wallVertices");
const PULLED_ROWS: VerticesBinding = programs::FILL_EXTRUSION_PULLED.vertices_binding("featureRows");
const ROW_BUFFER: VerticesBinding = programs::FILL_EXTRUSION_BUFFER.vertices_binding("featureRows");
const ROW_TEXTURE: TextureSlot = programs::FILL_EXTRUSION.texture_slot("feature_rows");
const WALL_HEIGHTS_ID: VerticesBinding = programs::FILL_EXTRUSION_PULLED.vertices_binding("wallHeights");

/// The slots of the programs' textures that the draws bind.
const IMAGE_SLOT: TextureSlot = programs::FILL_EXTRUSION_PATTERN.texture_slot("image");
const ELEVATION_COLORS_SLOT: TextureSlot = programs::FILL_EXTRUSION.texture_slot("elevation_colors");
const SHADOW_MAP_SLOT: TextureSlot = programs::FILL_EXTRUSION.texture_slot("shadow_map");
const GROUND_OCCLUSION_SLOT: TextureSlot = programs::FILL_EXTRUSION_GROUND_OCCLUSION.texture_slot("ground_occlusion");

const _: () = {
    assert!(
        programs::FILL_EXTRUSION_PATTERN.texture_slot("shadow_map").index() == SHADOW_MAP_SLOT.index(),
        "shadow_map texture slot must match across fill-extrusion programs"
    );
    assert!(
        programs::FILL_EXTRUSION_UNIFIED.texture_slot("shadow_map").index() == SHADOW_MAP_SLOT.index(),
        "shadow_map texture slot must match on FILL_EXTRUSION_UNIFIED"
    );
    assert!(
        programs::FILL_EXTRUSION_UNIFIED.texture_slot("feature_rows").index() == ROW_TEXTURE.index(),
        "feature_rows texture slot must match on FILL_EXTRUSION_UNIFIED"
    );
};

/// The pass the layer's draws draw in.
const RENDER_PASS: Pass = Pass::Translucent;

/// The order of the draws that darken the frame by the ground's occlusion,
/// among the layer's: after its extrusions, whose depth hides them.
const GROUND_OCCLUSION_PRIORITY: i64 = 2;

/// A draw the layer keeps of a tile: of its roofs or its walls, into depth
/// only or in color.
struct ExtrusionDraw {
    mesh: Mesh,
    /// 0 for a draw into depth only, which draws before those in color.
    priority: i64,
    /// Whether it draws the walls rather than the roofs.
    walls: bool,
    /// Whether it tests the stencil value the layer's 3D draws share, which
    /// keeps the draws in color from blending a pixel twice.
    clip: bool,
    /// Gives the mesh its pattern's atlas before each frame draws it.
    atlases: Option<AtlasBinding>,
}

/// What the layer keeps of a tile: the draws of its roofs and walls, as they
/// were built for the tile's bucket.
pub(crate) struct ExtrusionTile {
    draws: Vec<ExtrusionDraw>,
    /// Depth-only two-sided draws for the shadow-map pass, present while the
    /// tile was built with `has_shadows`.
    shadow_casters: Vec<ExtrusionDraw>,
    /// Whether the tile's draws were built with the `SHADOWS` receiver variant
    /// and shadow caster meshes.
    has_shadows: bool,
    /// Texture ID currently bound at `SHADOW_MAP_SLOT` on receiver meshes.
    shadow_map_id: Option<u64>,
    /// Whether the draws were built to draw opaque ([`opaque`]): in color
    /// only, with no depth prepass.
    opaque: bool,
    /// How the tile's walls draw.
    walls: Walls,
    /// Shared by the roof, walls, shadows and both ground occlusion passes.
    rows: Option<FeatureRows>,
    row_layout: u32,
    /// Number of vertices in `wallVertices` for pulled draws.
    vertex_count: u32,
    /// Over terrain, the height of the ground under each bucket vertex's
    /// polygon, and for walls that draw as quads of their own, each four
    /// times over, as the quads' vertices.
    heights: GroundHeights,
    quad_heights: GroundHeights,
    /// What of the layer's ambient occlusion the draws were built for, and
    /// whether they stand on terrain.
    occludes: Occludes,
    stands: bool,
    /// The draws of the ground's occlusion around the tile's walls, made in
    /// the first frame that draws them.
    ground: Option<GroundOcclusion>,
}

/// What a layer's ambient occlusion darkens, which its tiles' draws are
/// built for.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Occludes {
    /// The walls near the ground: their draws are of the variants that
    /// darken ([`programs::WALL_OCCLUSION`]).
    walls: bool,
    /// The ground near the walls in the map's frame, which keeps the layer
    /// from compositing.
    ground: bool,
}

impl Occludes {
    /// What a layer of the values `evaluated` darkens, whose draws stand on
    /// terrain if `stands`: what it has both an intensity and a radius for,
    /// but not the ground of terrain, which darkens in its drapes.
    fn of(evaluated: &EvaluatedLayer, stands: bool) -> Occludes {
        let occlusion = Occlusion::of(evaluated);
        Occludes {
            walls: occlusion.wall_intensity > 0.0 && occlusion.wall_radius > 0.0,
            ground: !stands && occlusion.darkens_ground(),
        }
    }
}

/// A layer's ambient occlusion values: how much its walls and the ground
/// around them darken, from 0 to 1, and over how many meters, up the walls
/// and out from them, the darkening fades.
#[derive(Clone, Copy)]
struct Occlusion {
    wall_intensity: f32,
    wall_radius: f32,
    ground_intensity: f32,
    ground_radius: f32,
}

impl Occlusion {
    /// Those of the layer of the values `evaluated`.
    fn of(evaluated: &EvaluatedLayer) -> Occlusion {
        let paint = FillExtrusionPaint::new(&evaluated.paint);
        Occlusion {
            wall_intensity: paint.fill_extrusion_ambient_occlusion_wall_intensity().clamp(0.0, 1.0),
            wall_radius: paint.fill_extrusion_ambient_occlusion_wall_radius(),
            ground_intensity: paint.fill_extrusion_ambient_occlusion_ground_intensity().clamp(0.0, 1.0),
            ground_radius: paint.fill_extrusion_ambient_occlusion_ground_radius(),
        }
    }

    /// Whether the ground near the walls darkens: on a flat map in its
    /// frame, over terrain in its drapes.
    fn darkens_ground(self) -> bool {
        self.ground_intensity > 0.0 && self.ground_radius > 0.0
    }
}

/// A tile's draws of the ground's occlusion around its walls.
struct GroundOcclusion {
    /// The layer's target that the draws were made for.
    target: Target,
    /// The draw into the target.
    occluded: Mesh,
    /// The draw onto the frame or a drape, which samples the target.
    resolve: Mesh,
}

/// The target the ground's occlusion draws into.
struct OcclusionTarget {
    target: Target,
    size: Size,
    /// Whether drapes draw into it, rather than the map's frame.
    draped: bool,
}

impl ExtrusionTile {
    /// Places the tile on the terrain, resampling only when the ground under
    /// its centroids or the walls it shades changes.
    fn stand(
        &mut self,
        res: &mut Resources<'_>,
        ground: &FrameGround,
        tile: UnwrappedTileID,
        bucket: &FillExtrusionBucket,
    ) {
        let caps = *res.caps();
        let unified_quads = self.walls.is_unified_quads(&caps);
        let centroids = if unified_quads { &bucket.unified_centroids } else { &bucket.centroids };
        let positions = if unified_quads { &bucket.unified_positions } else { &bucket.positions };
        if centroids.is_empty() || self.heights.is_valid_for(ground, tile) {
            return;
        }
        let wall_heights = self.occludes.walls && !positions.is_empty();
        let stride = if !self.occludes.walls {
            1
        } else if self.walls.is_unified(&caps) {
            2
        } else {
            3
        };
        let mut min = [i16::MAX; 2];
        let mut max = [i16::MIN; 2];
        let mut vertex_count = 0usize;
        for &(centroid, count) in centroids {
            min[0] = min[0].min(centroid[0]);
            min[1] = min[1].min(centroid[1]);
            max[0] = max[0].max(centroid[0]);
            max[1] = max[1].max(centroid[1]);
            vertex_count += count as usize;
        }
        if wall_heights {
            let (pmin, pmax) = bucket.position_bounds;
            min[0] = min[0].min(pmin[0]);
            min[1] = min[1].min(pmin[1]);
            max[0] = max[0].max(pmax[0]);
            max[1] = max[1].max(pmax[1]);
        }
        let bounds = (min, max);
        let mut sampler = ground.tile(tile).sampler(bounds);
        let mut heights = Vec::with_capacity(vertex_count * stride);
        if wall_heights && stride == 2 {
            // Single pass writes each `[anchor, local]` pair once and warms
            // the sampler's cell cache with each polygon's centroid before
            // sampling its outline/unified vertices.
            let mut pos_iter = positions.iter().copied();
            for &(centroid, count) in centroids {
                let anchor = sampler.height(centroid);
                for pos in pos_iter.by_ref().take(count as usize) {
                    heights.push(anchor);
                    heights.push(sampler.height(pos));
                }
            }
        } else {
            for &(centroid, count) in centroids {
                let anchor = sampler.height(centroid);
                heights.resize(heights.len() + count as usize * stride, anchor);
            }
            if wall_heights {
                // Adjacent walls share the sample at their common vertex. The
                // last vertex of each ring starts no wall.
                let mut points = positions.iter().copied().map(|pos| sampler.height(pos));
                let mut start = points.next().unwrap_or_default();
                for ([_, from, to], end) in heights.as_chunks_mut::<3>().0.iter_mut().zip(points) {
                    *from = start;
                    *to = end;
                    start = end;
                }
            }
        }
        let quad_heights = self
            .walls
            .is_quads(&caps)
            .then(|| {
                heights
                    .chunks_exact(stride)
                    .enumerate()
                    .filter(|&(i, _)| bucket.keeps_wall_quad_vertex(i))
                    .flat_map(|(_, wall)| std::iter::repeat_n(wall, 4).flatten().copied())
                    .collect::<Vec<f32>>()
            })
            .filter(|quad_heights| !quad_heights.is_empty())
            .and_then(|quad_heights| self.quad_heights.write_for(res, ground, tile, bounds, &quad_heights));
        let heights = self.heights.write_for(res, ground, tile, bounds, &heights);
        for draw in self.draws.iter_mut().chain(self.shadow_casters.iter_mut()) {
            if self.walls.is_unified_pulled(&caps) {
                if let Some(heights) = &heights {
                    draw.mesh.read_as_storage(res, WALL_HEIGHTS_ID, Some(heights.clone()));
                }
                continue;
            }
            if self.walls.is_unified_quads(&caps) {
                if let Some(buffer) = &heights {
                    const ANCHOR: &[VertexAttribute] = &[attribute("ground_height", AttributeDataType::Float, 0)];
                    const UNIFIED: &[VertexAttribute] = &[attribute("ground_height", AttributeDataType::Float2, 0)];
                    let attrs = if self.occludes.walls { UNIFIED } else { ANCHOR };
                    let binding = VertexBinding::new(buffer, (stride * size_of::<f32>()) as u32, attrs);
                    draw.mesh.set_paint(res, &binding);
                }
                continue;
            }
            let buffer = if draw.walls && self.walls.is_quads(&caps) { &quad_heights } else { &heights };
            if let Some(buffer) = buffer {
                const ANCHOR: &[VertexAttribute] = &[attribute("ground_height", AttributeDataType::Float, 0)];
                const WALL: &[VertexAttribute] = &[attribute("ground_height", AttributeDataType::Float3, 0)];
                let attrs = if draw.walls && self.occludes.walls { WALL } else { ANCHOR };
                let binding = VertexBinding::new(buffer, (stride * size_of::<f32>()) as u32, attrs);
                draw.mesh.set_paint(res, &binding);
            }
        }
    }
}

/// The geometry of draws: the vertices and instances they read, and the
/// ranges of indexes they draw.
struct SharedGeometry<'a> {
    vertices: &'a [VertexBinding],
    instances: Option<&'a [VertexBinding]>,
    vertex_count: usize,
    mode: DrawMode,
    indexes: &'a IndexBuffer,
    ranges: &'a [DrawRange],
}

/// Whether the walls draw as instances of the static quad, rather than as
/// quads of their own. CPU rasterizers run their vertex pipeline once per
/// instance, and devices without storage-buffer vertex pulling (WebGL 2 /
/// OpenGL ES) would otherwise issue hundreds of thousands of 4-vertex
/// instances per frame, under-utilizing wide mobile GPU warps.
pub(crate) fn instanced_walls(caps: &Caps) -> bool {
    caps.binds_vertex_buffers() && !caps.cpu_rasterizer()
}

/// How a layer's walls (and flat plain extrusions) draw.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Walls {
    /// Instances of the static quad, one per bucket vertex.
    Instanced,
    /// Quads of their own in a vertex buffer (separate roof and wall draws).
    Quads,
    /// Flat plain extrusions drawn in one pass from the compact outline buffer
    /// bound as a storage buffer (`FILL_EXTRUSION_PULLED`).
    UnifiedPulled,
    /// Flat plain extrusions drawn in one pass from a compact unified roof+wall
    /// vertex buffer (`FILL_EXTRUSION_UNIFIED`).
    UnifiedQuads,
}

impl Walls {
    /// Whether this draw path combines roofs and walls into a single mesh.
    #[inline]
    fn is_unified(self, caps: &Caps) -> bool {
        self.is_unified_pulled(caps) || self.is_unified_quads(caps)
    }

    #[inline]
    fn is_unified_pulled(self, caps: &Caps) -> bool {
        caps.binds_vertex_buffers() && self == Walls::UnifiedPulled
    }

    #[inline]
    fn is_unified_quads(self, caps: &Caps) -> bool {
        !caps.binds_vertex_buffers() && self == Walls::UnifiedQuads
    }

    #[inline]
    fn is_quads(self, caps: &Caps) -> bool {
        !instanced_walls(caps) && self == Walls::Quads
    }

    #[inline]
    fn is_instanced(self, caps: &Caps) -> bool {
        instanced_walls(caps) && self == Walls::Instanced
    }

    /// How a layer's walls draw on `res`'s device, of a bucket whose roofs
    /// are all flat unless `pitched`. `feature_overflow` forces the 32-bit
    /// split quad path when a tile has more than `u16::MAX` feature rows.
    fn of(res: &Resources<'_>, has_pattern: bool, pitched: bool, feature_overflow: bool) -> Walls {
        if !has_pattern && !pitched {
            if res.caps().binds_vertex_buffers() {
                Walls::UnifiedPulled
            } else if !feature_overflow {
                Walls::UnifiedQuads
            } else {
                Walls::Quads
            }
        } else if instanced_walls(res.caps()) {
            Walls::Instanced
        } else {
            Walls::Quads
        }
    }
}

/// Whether a bucket of a layer of `values` may have roofs that aren't
/// flat, and whether it may have only flat ones: as the style's
/// `fill-extrusion-roof-shape` says before a tile is laid out.
fn roof_variants(values: &LayerValues) -> impl Iterator<Item = bool> {
    #[cfg(not(feature = "fill-extrusion-roof"))]
    let (flat, pitched) = {
        let _ = values;
        (true, false)
    };
    #[cfg(feature = "fill-extrusion-roof")]
    let (flat, pitched) = match FillExtrusionLayoutStyle::new(values.style.layout()).fill_extrusion_roof_shape() {
        PropValue::Expression(_) => (true, true),
        shape => {
            let flat = shape
                .as_constant()
                .is_none_or(|shape: &FillExtrusionRoofShapeType| *shape == FillExtrusionRoofShapeType::Flat);
            (flat, !flat)
        }
    };
    [(flat, false), (pitched, true)].into_iter().filter_map(|(drawn, pitched)| drawn.then_some(pitched))
}

/// The roofs and walls share a row resource. Unified paths return
/// `(unified_program, None)`.
fn extrusion_programs(pattern: bool, walls: Walls, caps: &Caps) -> (&'static Program, Option<&'static Program>) {
    let choose = |texture, buffer| if caps.binds_vertex_buffers() { buffer } else { texture };
    if walls.is_unified_pulled(caps) {
        (&programs::FILL_EXTRUSION_PULLED, None)
    } else if walls.is_unified_quads(caps) {
        (&programs::FILL_EXTRUSION_UNIFIED, None)
    } else if pattern {
        let roof = choose(&programs::FILL_EXTRUSION_PATTERN, &programs::FILL_EXTRUSION_PATTERN_BUFFER);
        let wall = if instanced_walls(caps) {
            choose(&programs::FILL_EXTRUSION_PATTERN_INSTANCED, &programs::FILL_EXTRUSION_PATTERN_INSTANCED_BUFFER)
        } else {
            choose(&programs::FILL_EXTRUSION_PATTERN_WALL, &programs::FILL_EXTRUSION_PATTERN_WALL_BUFFER)
        };
        (roof, Some(wall))
    } else if instanced_walls(caps) {
        (
            choose(&programs::FILL_EXTRUSION, &programs::FILL_EXTRUSION_BUFFER),
            Some(choose(&programs::FILL_EXTRUSION_INSTANCED, &programs::FILL_EXTRUSION_INSTANCED_BUFFER)),
        )
    } else {
        (
            choose(&programs::FILL_EXTRUSION, &programs::FILL_EXTRUSION_BUFFER),
            Some(choose(&programs::FILL_EXTRUSION_WALL, &programs::FILL_EXTRUSION_WALL_BUFFER)),
        )
    }
}

/// What picks the shaders of a tile's roofs and walls. The keys the layer
/// compiles ahead ([`Layer::shaders`]), from its values, and the keys of a
/// tile's draws, from the tile's bucket, both come from one of these: a
/// draw's key is one compiled ahead wherever the layer's values say what
/// the bucket holds.
#[derive(Clone, Copy)]
struct ExtrusionShaders {
    source_only: bool,
    /// Whether the layer has a pattern, which draws over the colors.
    has_pattern: bool,
    /// How the walls draw.
    walls: Walls,
    /// Whether a roof of the tile isn't flat.
    pitched: bool,
    /// Whether the draws read the color by elevation.
    by_elevation: bool,
    /// Whether the walls darken near the ground.
    wall_occlusion: bool,
    /// Whether the draws sample the frame's shadow map.
    shadows: bool,
    /// Depth-only variant for unified depth prepasses and shadow casters.
    depth_only: bool,
    projection: ProjectionVariant,
}

impl ExtrusionShaders {
    /// The key(s) of the tile's shader(s): `(unified, None)` for unified paths,
    /// or `(roofs, Some(walls))` for split paths.
    fn keys(self, res: &mut Resources<'_>, uniforms: Uniforms) -> (ShaderKey, Option<ShaderKey>) {
        let mut uniforms = uniforms;
        if !self.pitched {
            uniforms.insert("roof_height");
        }
        if self.depth_only {
            uniforms.insert("color");
            uniforms.insert("roof_color");
        }
        let (primary, secondary) = extrusion_programs(self.has_pattern, self.walls, res.caps());
        let key = |program: &'static Program, wall_occlusion: bool| {
            let mut key = res.shader_key(program, uniforms, self.projection);
            key.set_define(programs::SOURCE_ROWS, self.source_only && key.includes(Variants::PerVertex));
            if self.pitched {
                key = key.with_define(programs::PITCHED_ROOFS);
            }
            if self.by_elevation {
                key = key.with_define(programs::ELEVATION_COLOR);
            }
            if wall_occlusion {
                key = key.with_define(programs::WALL_OCCLUSION);
            }
            if self.shadows {
                key = key.with_define(programs::SHADOWS);
            }
            if self.depth_only {
                key = key.with_define(programs::DEPTH_ONLY);
            }
            key
        };
        if let Some(walls) = secondary {
            (key(primary, false), Some(key(walls, self.wall_occlusion)))
        } else {
            (key(primary, self.wall_occlusion), None)
        }
    }
}

/// The keys of the shaders of the ground's occlusion in `projection`, which
/// read `uniforms`, the layer's constant paint properties, from uniforms:
/// of the draw into the layer's target, and of the draw that resolves the
/// target onto the frame or a drape.
fn ground_occlusion_keys(
    res: &mut Resources<'_>,
    uniforms: Uniforms,
    source_only: bool,
    projection: ProjectionVariant,
) -> (ShaderKey, ShaderKey) {
    let program = if res.caps().binds_vertex_buffers() {
        &programs::FILL_EXTRUSION_GROUND_OCCLUSION_BUFFER
    } else {
        &programs::FILL_EXTRUSION_GROUND_OCCLUSION
    };
    let mut occluded = res.shader_key(program, uniforms, projection);
    occluded.set_define(programs::SOURCE_ROWS, source_only && occluded.includes(Variants::PerVertex));
    let resolve = occluded.clone().with_define(programs::OCCLUSION_RESOLVE);
    (occluded, resolve)
}

/// The attribute `name`, read as `format` at `offset`.
const fn attribute(name: &'static str, format: AttributeDataType, offset: usize) -> VertexAttribute {
    VertexAttribute { name, format, offset: offset as u32 }
}

/// Reads each wall vertex's corner and its wall's outline vertex from
/// `quads` (`wall_quad_vertices`), and the next outline vertex from the same
/// buffer four vertices further on.
fn read_wall_quads(quads: &VertexBuffer, indexed: bool) -> [VertexBinding; 2] {
    const CORNER: usize = offset_of!(FillExtrusionWallVertex, corner);
    const POS: usize = offset_of!(FillExtrusionWallVertex, vertex);
    const DECIMALS_ED: usize = POS + offset_of!(FillExtrusionLayoutVertex, a2);
    const WALL: &[VertexAttribute] = &[
        attribute("pos", AttributeDataType::Short2, CORNER),
        attribute("outline_pos", AttributeDataType::Short2, POS),
        attribute("decimals_ed", AttributeDataType::UShort2, DECIMALS_ED),
    ];
    const NEXT: &[VertexAttribute] = &[
        attribute("next_outline_pos", AttributeDataType::Short2, POS),
        attribute("next_decimals_ed", AttributeDataType::UShort2, DECIMALS_ED),
    ];
    const INDEXED: &[VertexAttribute] = &[
        WALL[0],
        WALL[1],
        WALL[2],
        attribute(
            "feature",
            AttributeDataType::UInt,
            offset_of!(WallRowVertex, vertex) + offset_of!(ExtrusionRowVertex, feature),
        ),
    ];
    let (stride, attrs) = if indexed {
        (size_of::<WallRowVertex>() as u32, INDEXED)
    } else {
        (size_of::<FillExtrusionWallVertex>() as u32, WALL)
    };
    [VertexBinding::new(quads, stride, attrs), VertexBinding::new(quads, stride, NEXT).starting_at(4)]
}

/// Reads each vertex's corner of the static quad from `corners`, and each
/// instance's vertex and the next one from `vertices`, the bucket's: the
/// bindings of the vertices, then of the instances.
fn read_wall_instances(
    corners: &VertexBuffer,
    vertices: &VertexBuffer,
    indexed: bool,
) -> (VertexBinding, [VertexBinding; 2]) {
    const CORNER: &[VertexAttribute] = &[attribute("pos", AttributeDataType::Short2, 0)];
    const OUTLINE: &[VertexAttribute] = &[
        attribute("outline_pos", AttributeDataType::Short2, 0),
        attribute("decimals_ed", AttributeDataType::UShort2, 4),
    ];
    const NEXT: &[VertexAttribute] = &[
        attribute("next_outline_pos", AttributeDataType::Short2, 0),
        attribute("next_decimals_ed", AttributeDataType::UShort2, 4),
    ];
    const INDEXED: &[VertexAttribute] = &[
        OUTLINE[0],
        OUTLINE[1],
        attribute("feature", AttributeDataType::UInt, offset_of!(ExtrusionRowVertex, feature)),
    ];
    let static_stride = size_of::<FillExtrusionStaticVertex>() as u32;
    let (stride, attrs) = if indexed {
        (size_of::<ExtrusionRowVertex>() as u32, INDEXED)
    } else {
        (size_of::<FillExtrusionLayoutVertex>() as u32, OUTLINE)
    };
    // An instance's outline vertex, then the next one.
    (
        VertexBinding::new(corners, static_stride, CORNER),
        [VertexBinding::new(vertices, stride, attrs), VertexBinding::new(vertices, stride, NEXT).starting_at(1)],
    )
}

/// The textures a draw binds: those of its pattern's atlases, its
/// bucket's colors by elevation, and the frame's shadow map.
#[derive(Clone, Copy)]
struct DrawTextures<'a> {
    atlases: Option<&'a AtlasBinding>,
    elevation_colors: Option<&'a Texture>,
    shadow_map: Option<&'a Texture>,
}

/// A draw of `geometry` with `shader`, in color with `color_mode` or, without
/// one, into depth only, which binds `textures`: of the atlases, those it was
/// made with and again before each frame draws it.
#[expect(clippy::too_many_arguments, reason = "mesh builder helper takes shader, geometry, state, and textures")]
fn extrusion_draw(
    res: &mut Resources<'_>,
    shader: &ShaderKey,
    walls: bool,
    color_mode: Option<ColorMode>,
    cull_face_mode: CullFaceMode,
    clip: bool,
    geometry: &SharedGeometry<'_>,
    textures: DrawTextures<'_>,
) -> ExtrusionDraw {
    let in_color = color_mode.is_some();
    let color_mode = color_mode.unwrap_or_else(ColorMode::disabled);
    let atlases = textures.atlases;
    let mut bound = atlases.map_or_default(|atlases| atlases.textures(shader));
    if let Some(elevation_colors) = textures.elevation_colors {
        bound[ELEVATION_COLORS_SLOT] = Some(elevation_colors.clone());
    }
    if let Some(shadow_map) = textures.shadow_map {
        bound[SHADOW_MAP_SLOT] = Some(shadow_map.clone());
    }
    let mesh = res.mesh(MeshDesc {
        shader: shader.clone(),
        color_mode,
        cull_face_mode,
        mode: geometry.mode,
        vertices: geometry.vertices.to_vec(),
        vertex_count: if geometry.ranges.is_empty() { 0 } else { geometry.vertex_count },
        instances: geometry.instances.map(<[VertexBinding]>::to_vec),
        indexes: geometry.indexes.clone(),
        ranges: geometry.ranges.to_vec(),
        textures: bound,
    });
    ExtrusionDraw { mesh, priority: i64::from(in_color), walls, clip, atlases: atlases.cloned() }
}

pub(crate) struct RenderFillExtrusionLayer {
    /// The wall quad (`crate::layers::fill_extrusion::fill_extrusion_vertices`) of the
    /// instanced walls.
    static_data_vertices: Option<VertexBuffer>,
    /// The triangle strip of the wall quad, which the instanced walls draw.
    strip_indices: Option<IndexBuffer>,
    /// The target the ground's occlusion draws into, while the layer
    /// darkens the ground.
    occlusion_target: Option<OcclusionTarget>,
}

/// The opacity every extrusion of the layer draws at: a constant
/// `fill-extrusion-opacity`, or 1 where each extrusion has its own, which
/// its draws then apply.
fn opacity(evaluated: &EvaluatedLayer) -> f32 {
    FillExtrusionPaint::new(&evaluated.paint).fill_extrusion_opacity().constant_or(&1.0)
}

/// Whether the layer may draw translucent surfaces: its opacity is below 1
/// or each extrusion has its own.
fn translucent(evaluated: &EvaluatedLayer) -> bool {
    opacity(evaluated) < 1.0 || !FillExtrusionPaint::new(&evaluated.paint).fill_extrusion_opacity().is_constant()
}

/// Whether the layer of the values `evaluated`, with or without a pattern,
/// covers what is behind its surfaces: at full opacity, whatever the alpha
/// of its colors, which its shaders leave out, and without a pattern, whose
/// images may be transparent.
fn opaque(evaluated: &EvaluatedLayer, has_pattern: bool) -> bool {
    !translucent(evaluated) && !has_pattern
}

/// How an extrusion's draw in color blends: an opaque one replaces what is
/// behind it, which its alpha of 1 makes the same as blending it.
fn extrusion_color_mode(opaque: bool) -> ColorMode {
    if opaque { ColorMode::unblended() } else { ColorMode::alpha_blended() }
}

impl Layer for RenderFillExtrusionLayer {
    type Style = FillExtrusion;
    type Input = Features<PatternLayout<FillExtrusionLayoutSpec>>;
    const RETAIN_DRAWS: bool = true;
    fn wants_update(&self, _values: &LayerValues) -> bool {
        false
    }
    fn crossfades(values: &LayerValues) -> bool {
        may_crossfade(&values.transitioning, paint_slots::FILL_EXTRUSION_PATTERN)
    }

    fn query_radius(_data: TileData<'_, RenderFillExtrusionLayer>, layer: &EvaluatedLayer) -> f32 {
        let translate = FillExtrusionPaint::new(&layer.paint).fill_extrusion_translate();
        (translate[0] * translate[0] + translate[1] * translate[1]).sqrt()
    }
    type Tile = ExtrusionTile;

    const TERRAIN: OnTerrain = OnTerrain::Stands(GroundDepth::None);
    const VOLUME: bool = true;

    fn new(_values: &LayerValues) -> Self {
        RenderFillExtrusionLayer { static_data_vertices: None, strip_indices: None, occlusion_target: None }
    }

    /// A tile's draws are built for what the layer's ambient occlusion
    /// darkens and whether the layer draws opaque or needs a depth prepass.
    fn keeps(&self, cx: &TileCx<'_, '_>, tile: &ExtrusionTile) -> bool {
        let occludes = Occludes::of(&cx.values.evaluated, tile.stands);
        if tile.occludes != occludes {
            return false;
        }
        if cx.frame.is_drape() {
            return true;
        }
        let has_pattern = !is_undefined(&cx.values.transitioning, paint_slots::FILL_EXTRUSION_PATTERN);
        tile.opaque == opaque(&cx.values.evaluated, has_pattern)
    }

    /// The layer may draw in the opaque pass where it is opaque
    /// ([`opaque`]). Its 3D draws there come before the 2D layers under it,
    /// which their depth hides behind its surfaces as drawing over them did.
    /// One that darkens the ground draws onto it: over terrain, in the
    /// drapes.
    fn evaluate(&mut self, cx: EvaluateCx<'_>) -> Evaluation {
        let evaluated = &*cx.evaluated;
        let has_pattern = !is_undefined(&cx.values.transitioning, paint_slots::FILL_EXTRUSION_PATTERN);
        let evaluation = if opacity(evaluated) <= 0.0 {
            return Evaluation::NONE;
        } else if opaque(evaluated, has_pattern) {
            Evaluation::OPAQUE
        } else {
            Evaluation::TRANSLUCENT
        };
        let paint = FillExtrusionPaint::new(&evaluated.paint);
        let base_const = paint.fill_extrusion_base().constant();
        let height_const = paint.fill_extrusion_height().constant();
        let min_elevation = base_const.filter(|&value| value < 0.0).unwrap_or(0.0);
        let max_elevation = height_const.into_iter().chain(base_const).fold(0.0_f32, f32::max);
        let min_elevation_from_buckets = base_const.is_none();
        let evaluation =
            Evaluation { min_elevation, max_elevation, min_elevation_from_buckets, casts_shadow: true, ..evaluation };
        if !Occlusion::of(evaluated).darkens_ground() {
            return evaluation;
        }
        // Over terrain, the ground's occlusion draws in the drapes: the
        // quads of the walls, each as far from its tile's place as the
        // layer's translation, with the base, height and opacity of its
        // extrusion.
        let translated = paint.fill_extrusion_translate() != [0.0, 0.0];
        let by_zoom = paint.fill_extrusion_base().dependencies()
            | paint.fill_extrusion_height().dependencies()
            | paint.fill_extrusion_opacity().dependencies();
        Evaluation {
            draws_on_ground: true,
            drapes_by_bearing: translated && paint.fill_extrusion_translate_anchor() == TranslateAnchorType::Viewport,
            drapes_by_zoom: translated || by_zoom.intersects(Dependency::ZOOM),
            ..evaluation
        }
    }

    /// The roofs' shader and the walls', of the variant that reads the
    /// constant paint values from uniforms, by elevation where the color
    /// reads it, and that darkens the walls where the layer does, and the
    /// ground occlusion's where the layer darkens the ground.
    fn shaders(&self, cx: &mut ShadersCx<'_, '_>) {
        let has_pattern = !is_undefined(&cx.values.transitioning, paint_slots::FILL_EXTRUSION_PATTERN);
        let uniforms = FillExtrusionBinders::uniforms(&cx.values.evaluated.paint);
        let source_only = FillExtrusionBinders::source_rows_for(&cx.values.evaluated.paint);
        let occludes = Occludes::of(&cx.values.evaluated, cx.projection.stands());
        // A pattern draws over the color.
        let by_elevation = !has_pattern
            && reads_elevation(FillExtrusionPaint::new(&cx.values.evaluated.paint).fill_extrusion_color().raw());
        let shadows = cx.shadows();
        let add_with_partial = |cx: &mut ShadersCx<'_, '_>, key: ShaderKey| {
            cx.add(key.clone());
            cx.add(key.with_define(programs::PARTIAL_TILE));
        };
        let depth_pass = translucent(&cx.values.evaluated) || has_pattern;
        for pitched in roof_variants(cx.values) {
            let walls = Walls::of(&cx.res, has_pattern, pitched, false);
            let shaders = ExtrusionShaders {
                source_only,
                has_pattern,
                walls,
                pitched,
                by_elevation,
                wall_occlusion: occludes.walls,
                shadows,
                depth_only: false,
                projection: cx.projection,
            };
            let (primary, secondary) = shaders.keys(&mut cx.res, uniforms);
            add_with_partial(cx, primary);
            if let Some(walls_key) = secondary {
                add_with_partial(cx, walls_key);
            }
            if walls.is_unified(cx.res.caps()) {
                if depth_pass || shadows {
                    let wall_occlusion =
                        shaders.wall_occlusion && walls.is_unified_pulled(cx.res.caps()) && cx.projection.stands();
                    let (depth_primary, _) = ExtrusionShaders {
                        shadows: false,
                        wall_occlusion,
                        by_elevation: false,
                        depth_only: true,
                        ..shaders
                    }
                    .keys(&mut cx.res, uniforms);
                    add_with_partial(cx, depth_primary);
                }
            } else if shadows || by_elevation {
                let (depth_primary, depth_secondary) =
                    ExtrusionShaders { shadows: false, wall_occlusion: false, by_elevation: false, ..shaders }
                        .keys(&mut cx.res, uniforms);
                add_with_partial(cx, depth_primary);
                if let Some(depth_walls) = depth_secondary {
                    add_with_partial(cx, depth_walls);
                }
            }
        }
        // The ground's occlusion draws in the frame's projection, or over
        // terrain in a drape's.
        let drapes = cx.projection.stands() && Occlusion::of(&cx.values.evaluated).darkens_ground();
        if occludes.ground || drapes {
            let projection = if drapes { ProjectionVariant::Mercator } else { cx.projection };
            let (occluded, resolve) = ground_occlusion_keys(&mut cx.res, uniforms, source_only, projection);
            add_with_partial(cx, occluded);
            add_with_partial(cx, resolve);
        }
    }

    /// The draws of a tile's roofs and walls.
    fn tile(
        &mut self,
        cx: &mut TileCx<'_, '_>,
        tile: FrameTile<'_, RenderFillExtrusionLayer>,
        _data: TileData<'_, RenderFillExtrusionLayer>,
        _previous: Option<ExtrusionTile>,
    ) -> Option<ExtrusionTile> {
        let render_data = tile.data_for_pass(RENDER_PASS)?;
        let binders = render_data.bucket.paint_property_binders.get(cx.base.style.base().id.as_str())?;
        let has_pattern = !is_undefined(&cx.values.transitioning, paint_slots::FILL_EXTRUSION_PATTERN);
        let layer = &*cx.values.evaluated;
        let occludes = Occludes::of(layer, cx.base.projection_variant.stands());
        Some(self.build_tile(
            &mut cx.res,
            render_data,
            binders,
            layer,
            cx.base.projection_variant,
            has_pattern,
            occludes,
            cx.frame.shadow.as_deref().map(FrameShadow::map),
        ))
    }

    /// Pushes the frame's draws of the layer, those of each of its tiles:
    /// in the map's frame its extrusions and, on a flat map, the ground's
    /// occlusion; in a drape the ground's occlusion alone.
    fn prepare(
        &mut self,
        cx: &mut PrepareCx<'_, '_, Self>,
        render_tiles: &[FrameTile<'_, RenderFillExtrusionLayer>],
        out: &mut Draws,
    ) {
        let has_pattern = !is_undefined(&cx.values.transitioning, paint_slots::FILL_EXTRUSION_PATTERN);
        let layer = &*cx.values.evaluated;
        let opacity = opacity(layer);
        let projection_variant = cx.base.projection_variant;
        let occludes = Occludes::of(layer, projection_variant.stands());
        let layer_opaque = opaque(layer, has_pattern);

        let layer_id = cx.base.style.base().id.as_str();
        let cull_face_mode = CullFaceMode::back_ccw();
        // Over terrain, the extrusions stand on the frame's ground.
        let ground = cx.frame.ground.as_deref();
        let shadow = cx.frame.shadow.as_deref();
        let occlusion = Occlusion::of(layer);
        // The ground is the map's frame's where the layer doesn't stand on
        // terrain, and a drape's where it does.
        let in_drape = cx.frame.is_drape();
        let darkens = occlusion.darkens_ground() && in_drape == projection_variant.stands();
        let occlusion_target = self.occlusion_target(&mut cx.res, cx.frame, occlusion, darkens);
        // Whether a tile draws into the target, which a frame without such
        // a draw leaves alone.
        let mut occluded = false;
        let mut cast_shadow = false;
        for tile in render_tiles {
            let tile_id = tile.draw_id();
            let Some(render_data) = tile.data_for_pass(RENDER_PASS) else {
                continue;
            };
            let bucket = render_data.bucket;
            let Some(binders) = bucket.paint_property_binders.get(layer_id) else {
                continue;
            };
            let Some((changes, cached)) = cx.tiles.take_changes(&tile.id()) else {
                continue;
            };
            let res = &mut cx.res;
            if !in_drape && cached.has_shadows != shadow.is_some() {
                *cached = self.build_tile(
                    res,
                    render_data,
                    binders,
                    layer,
                    projection_variant,
                    has_pattern,
                    occludes,
                    shadow.map(FrameShadow::map),
                );
            } else if changes.paint
                && let Some(rows) = &cached.rows
            {
                rows.update(res, &binders.interleaved_vertex_buffer);
            }
            if let Some(ground) = ground {
                cached.stand(res, ground, tile_id.to_unwrapped(), bucket);
            }
            let uniforms = ExtrusionTileUniforms::new(
                layer,
                tile_id,
                render_data,
                binders,
                cached.row_layout,
                cached.vertex_count,
                occlusion_target.as_ref().map(|_| {
                    let radius = occlusion.ground_radius;
                    let reach = f64::from(radius) * bucket.units_per_meter;
                    (occlusion.ground_intensity, [radius, reach as f32])
                }),
                has_pattern,
                !in_drape,
                cx.frame,
            );
            if !in_drape
                && let Some(shadow) = shadow
                && cached.shadow_map_id != Some(shadow.map().id())
            {
                for draw in cached.draws.iter().filter(|draw| draw.priority == 1) {
                    draw.mesh.set_texture(res, SHADOW_MAP_SLOT, Some(shadow.map()));
                }
                cached.shadow_map_id = Some(shadow.map().id());
            }
            let clip = !tile.mask().is_whole();
            let clips = tile_clips(tile.mask());
            // A drape holds the ground, not what stands on it.
            for draw in cached.draws.iter().filter(|_| !in_drape && !tile.shadow_only()) {
                draw.mesh.set_shader_define(res, programs::PARTIAL_TILE, clip);
                draw.mesh.set_cull_face_mode(res, cull_face_mode);
                let frame_draw = Draw {
                    // Group all roofs before all walls within each priority pass
                    // to avoid alternating pipelines/programs across tiles; a
                    // mesh's seq stays far below 2^54.
                    order: (draw.priority << 56) + (i64::from(draw.walls) << 54) + draw.mesh.seq(),
                    opaque: layer_opaque,
                    depth: Depth::Volume { mask: DepthMaskType::ReadWrite },
                    clip: draw.clip,
                };
                // Tiles sharing a wall round its depth differently. Set back
                // the depth pass so the first copy draws the entire pattern
                // and stencil keeps later copies from mixing into it in bands.
                let setback = if draw.priority == 0 { SCENE_DEPTH_SETBACK } else { 0.0 };
                let projection = uniforms.projection(setback, cx.frame);
                if let Some(atlases) = &draw.atlases {
                    atlases.bind(&draw.mesh, res, cx.frame);
                }
                let pattern = has_pattern.then(|| uniforms.tile_props(&draw.mesh, res));
                for drawable in uniforms.drawables(&clips) {
                    if let Some(props) = pattern {
                        out.main().push_at(&draw.mesh, tile_id, &projection, frame_draw, (drawable, props));
                    } else {
                        out.main().push_at(&draw.mesh, tile_id, &projection, frame_draw, drawable);
                    }
                }
            }
            if !in_drape
                && let Some(shadow) = shadow
                && let Some(caster_proj) =
                    shadow.bounded_caster(&tile_id.to_unwrapped(), uniforms.transform, bucket.position_bounds)
            {
                for caster in &cached.shadow_casters {
                    caster.mesh.set_shader_define(res, programs::PARTIAL_TILE, clip);
                    if let Some(atlases) = &caster.atlases {
                        atlases.bind(&caster.mesh, res, cx.frame);
                    }
                    let caster_draw = Draw {
                        order: (i64::from(caster.walls) << 54) + caster.mesh.seq(),
                        opaque: true,
                        depth: Depth::Volume { mask: DepthMaskType::ReadWrite },
                        clip: false,
                    };
                    let pattern = has_pattern.then(|| uniforms.tile_props(&caster.mesh, res));
                    for drawable in uniforms.drawables(&clips) {
                        if let Some(props) = pattern {
                            out.shadow().push_caster_at(
                                &caster.mesh,
                                tile_id,
                                &caster_proj,
                                caster_draw,
                                (drawable, props),
                            );
                        } else {
                            out.shadow().push_caster_at(&caster.mesh, tile_id, &caster_proj, caster_draw, drawable);
                        }
                        cast_shadow = true;
                    }
                }
            }

            if tile.shadow_only() {
                continue;
            }
            let Some(target) = &occlusion_target else {
                // The drapes' draws stay through the map's frame.
                if !occlusion.darkens_ground() {
                    cached.ground = None;
                }
                continue;
            };
            if cached.ground.as_ref().is_none_or(|ground| ground.target != *target) {
                let corners = &*self
                    .static_data_vertices
                    .get_or_insert_with(|| res.vertices(&crate::layers::fill_extrusion::fill_extrusion_vertices()));
                let strip = &*self
                    .strip_indices
                    .get_or_insert_with(|| res.indexes(&crate::layers::fill_extrusion::fill_extrusion_strip_indices()));
                // A drape is flat.
                let projection_variant = if in_drape { ProjectionVariant::Mercator } else { projection_variant };
                let geometry = GroundGeometry { corners, strip, projection_variant, rows: cached.rows.as_ref() };
                cached.ground =
                    geometry.draws(res, target, render_data, binders, FillExtrusionPaint::new(&layer.paint));
            }
            let Some(ground) = &cached.ground else { continue };
            ground.occluded.set_shader_define(res, programs::PARTIAL_TILE, clip);
            ground.resolve.set_shader_define(res, programs::PARTIAL_TILE, clip);
            let into_target = Draw { depth: Depth::Off, ..Draw::DEFAULT };
            // The quads lie in the ground's plane, as the roof of an
            // extrusion without a height does: nearer by the setback, they
            // draw over it as over the ground. A drape has that plane alone.
            let setback = if in_drape { 0.0 } else { -SCENE_DEPTH_SETBACK };
            let projection = uniforms.projection(setback, cx.frame);
            let onto_frame = Draw {
                order: (GROUND_OCCLUSION_PRIORITY << 56) + ground.resolve.seq(),
                opaque: false,
                depth: Depth::Volume { mask: DepthMaskType::ReadOnly },
                clip: true,
            };
            for drawable in uniforms.drawables(&clips) {
                out.target(target).push_at(&ground.occluded, tile_id, &uniforms.projection_zero, into_target, drawable);
                out.main().push_at(&ground.resolve, tile_id, &projection, onto_frame, drawable);
                occluded = true;
            }
        }

        let (light, state) = (cx.frame.light, cx.frame.view);
        let props = Self::props(layer, light, state, opacity, shadow);
        out.main().block(&props);
        if cast_shadow {
            out.shadow().block(&props);
        }
        if let Some(target) = occlusion_target.as_ref().filter(|_| occluded) {
            out.target(target).block(&props);
        }
    }

    // query
    fn hit(
        &self,
        values: &LayerValues,
        region: &QueryRegion<'_>,
        feature: &dyn mln_style::feature::GeometryTileFeature,
        geometry: mln_style::feature::GeometryRef<'_>,
        feature_state: &mln_style::feature::FeatureState,
    ) -> Hit {
        let evaluated = FillExtrusionPaint::new(&values.evaluated.paint);
        let context = mln_style::expression::EvaluationContext::with_zoom_feature_state(
            region.view.zoom(),
            Some(feature),
            Some(feature_state),
        );
        let base = f64::from(evaluated.fill_extrusion_base().evaluate_shown(&context));
        let height = f64::from(evaluated.fill_extrusion_height().evaluate_shown(&context)).max(base);
        let roof_height = f64::from(evaluated.fill_extrusion_roof_height().evaluate_shown(&context));
        let mut offset = glam::Vec2::from(evaluated.fill_extrusion_translate()) * region.pixels_to_tile_units;
        if evaluated.fill_extrusion_translate_anchor() == TranslateAnchorType::Viewport {
            offset = glam::Vec2::from_angle(region.view.bearing_rad() as f32).rotate(offset);
        }
        // The roof as the tile's layout laid it out, at the tile's zoom.
        let layout_context = mln_style::expression::EvaluationContext::with_zoom_feature(
            f64::from(region.tile_id.overscaled_z),
            Some(feature),
        )
        .with_canonical_tile_id(Some(&region.tile_id.canonical))
        .with_world(Some(region.view.world()))
        .with_global_state(region.global_state);
        let layout = FillExtrusionLayoutStyle::new(values.style.layout());
        let shape = per_feature(
            layout.fill_extrusion_roof_shape(),
            FILL_EXTRUSION_LAYOUT_SCHEMA
                .default_value::<FillExtrusionRoofShapeType>(layout_slots::FILL_EXTRUSION_ROOF_SHAPE),
        );
        let direction = per_feature(
            layout.fill_extrusion_roof_direction(),
            FILL_EXTRUSION_LAYOUT_SCHEMA.default_value::<f32>(layout_slots::FILL_EXTRUSION_ROOF_DIRECTION),
        );
        let orientation = per_feature(
            layout.fill_extrusion_roof_orientation(),
            FILL_EXTRUSION_LAYOUT_SCHEMA
                .default_value::<FillExtrusionRoofOrientationType>(layout_slots::FILL_EXTRUSION_ROOF_ORIENTATION),
        );
        let roof = RoofStyle {
            shape: DataDriven::new(&shape).evaluate(&layout_context),
            direction: DataDriven::new(&direction).evaluate(&layout_context),
            orientation: DataDriven::new(&orientation).evaluate(&layout_context),
            world: region.view.world(),
        };
        let whole = roof.footprints(feature);
        let geometry = whole.as_deref().map_or(geometry, mln_style::feature::GeometryRef::from);
        super::query::hit(region, geometry, &super::query::Extrusion { base, height, roof, roof_height, offset })
    }
}

/// What building the draws of a tile reads of the layer.
struct TileBuilder<'a> {
    projection_variant: ProjectionVariant,
    /// How the walls draw.
    walls: Walls,
    /// The static quad, and the indexes the instanced walls draw.
    static_vertices: Option<&'a VertexBuffer>,
    static_indices: Option<&'a IndexBuffer>,
    has_pattern: bool,
    /// Whether the layer draws into depth before it draws in color.
    depth_pass: bool,
    /// Whether the layer is opaque ([`opaque`]), which doesn't draw into depth
    /// first.
    opaque: bool,
    /// What the layer's ambient occlusion darkens.
    occludes: Occludes,
    /// The frame's shadow map when shadows are active.
    shadow_map: Option<&'a Texture>,
}

impl TileBuilder<'_> {
    fn empty_tile(&self) -> ExtrusionTile {
        ExtrusionTile {
            draws: Vec::new(),
            shadow_casters: Vec::new(),
            has_shadows: self.shadow_map.is_some(),
            shadow_map_id: self.shadow_map.map(Texture::id),
            opaque: self.opaque,
            walls: self.walls,
            rows: None,
            row_layout: 0,
            vertex_count: 0,
            heights: GroundHeights::default(),
            quad_heights: GroundHeights::default(),
            occludes: self.occludes,
            stands: self.projection_variant.stands(),
            ground: None,
        }
    }

    /// The draws of `tile`'s `bucket`, laid out with the layer's `evaluated`
    /// values: unified in one draw per pass for flat plain extrusions, or
    /// separate roofs and walls otherwise.
    fn build(
        &self,
        res: &mut Resources<'_>,
        tile_bucket: TileData<'_, RenderFillExtrusionLayer>,
        binders: &FillExtrusionBinders,
        evaluated: FillExtrusionPaint<'_>,
    ) -> ExtrusionTile {
        if self.walls.is_unified(res.caps()) {
            return self.build_unified(res, tile_bucket, binders, evaluated);
        }
        let (bucket, geometry) = (tile_bucket.bucket, tile_bucket.geometry());
        let indexed = !bucket.row_vertices.is_empty();
        let vertices = if indexed {
            bucket_vertices(geometry, &bucket.row_vertices)
        } else {
            bucket_vertices(geometry, &bucket.vertices)
        };
        let (Some(vertices), Some(triangles)) = (vertices, bucket_indexes(geometry, &bucket.triangles)) else {
            return self.empty_tile();
        };
        let vertex_count = vertices.count();
        // A wall from each vertex to the next, but from the last, which
        // ends a ring.
        let walls = vertex_count.saturating_sub(1);
        let quads = (self.walls.is_quads(res.caps()) && !bucket.wall_segments.is_empty()).then(|| {
            if indexed {
                derived_vertices(geometry, &bucket.row_vertices)
            } else {
                derived_vertices(geometry, &bucket.vertices)
            }
        });
        // Where each vertex is on its roof, in a bucket with roofs that
        // aren't flat: the roofs read it per vertex, the walls per instance,
        // or per vertex of their own quads.
        let roofs = bucket.has_pitched_roofs().then(|| bucket_vertices(geometry, &bucket.roofs)).flatten();
        let pitched = roofs.is_some();
        let wall_roofs = match &roofs {
            Some(_) if self.walls.is_quads(res.caps()) => {
                (!bucket.wall_segments.is_empty()).then(|| derived_vertices(geometry, &bucket.roofs)).flatten()
            }
            roofs => roofs.clone(),
        };
        let wall_roofs = wall_roofs.as_ref().map(VertexBinding::of::<FillExtrusionRoofVertex>);

        let uniforms = binders.row_uniforms(evaluated.raw());
        let row_layout = binders.row_layout(self.has_pattern) | u32::from(indexed) << 31;
        let mut wall_vertices: Vec<VertexBinding> = Vec::new();
        let (wall_instances, wall_vertex_count, wall_indexes, wall_ranges) = if let Some(quad_vertices) = &quads {
            let mut quad_vcount = 0;
            if let Some(quad_vertices) = quad_vertices {
                quad_vcount = quad_vertices.count().saturating_sub(4);
                wall_vertices.extend(read_wall_quads(quad_vertices, indexed));
            }
            wall_vertices.extend(wall_roofs);
            let indexes =
                (!bucket.wall_segments.is_empty()).then(|| bucket_indexes(geometry, &bucket.wall_indices)).flatten();
            let ranges: Vec<DrawRange> = bucket.wall_segments.iter().map(SegmentBase::range).collect();
            (None, quad_vcount, indexes, ranges)
        } else if self.walls.is_instanced(res.caps())
            && let (Some(static_vertices), Some(static_indices)) = (self.static_vertices, self.static_indices)
        {
            let (corners, outline) = read_wall_instances(static_vertices, &vertices, indexed);
            wall_vertices.push(corners);
            let instances: Vec<VertexBinding> = outline.into_iter().chain(wall_roofs).collect();
            let ranges = vec![crate::layers::fill_extrusion::fill_extrusion_segment(walls).range()];
            (Some(instances), static_vertices.count(), Some(static_indices.clone()), ranges)
        } else {
            (None, 0, None, Vec::new())
        };

        // A pattern draws over the color, and a bucket laid out for a color
        // by elevation draws the layer's one color once it has one.
        let by_elevation = !self.has_pattern && !uniforms.contains("color");
        let elevation_colors = binders.fill_extrusion_color.elevation().filter(|_| by_elevation);
        let has_shadows = self.shadow_map.is_some();
        let shaders = ExtrusionShaders {
            source_only: binders.source_rows(),
            has_pattern: self.has_pattern,
            walls: self.walls,
            pitched,
            by_elevation: elevation_colors.is_some(),
            wall_occlusion: self.occludes.walls,
            shadows: has_shadows,
            depth_only: false,
            projection: self.projection_variant,
        };
        let (shader, Some(wall_shader)) = shaders.keys(res, uniforms) else {
            return self.empty_tile();
        };
        let (depth_shader, depth_wall_shader) = if has_shadows || elevation_colors.is_some() {
            let (depth_roof, depth_wall) =
                ExtrusionShaders { shadows: false, wall_occlusion: false, by_elevation: false, ..shaders }
                    .keys(res, uniforms);
            (depth_roof, depth_wall.unwrap_or_else(|| wall_shader.clone()))
        } else {
            (shader.clone(), wall_shader.clone())
        };
        let elevation_colors = elevation_colors.map(|colors| colors.texture(res));
        let color = Some(extrusion_color_mode(self.opaque));

        let roof = if indexed {
            VertexBinding::of::<ExtrusionRowVertex>(&vertices)
        } else {
            VertexBinding::of::<FillExtrusionLayoutVertex>(&vertices)
        };
        let roof_vertices: Vec<VertexBinding> =
            [roof].into_iter().chain(roofs.as_ref().map(VertexBinding::of::<FillExtrusionRoofVertex>)).collect();

        let atlases = self
            .has_pattern
            .then(|| tile_bucket.atlas_textures())
            .map(|atlases| AtlasBinding::pattern(atlases, IMAGE_SLOT, false));
        let color_textures = DrawTextures {
            atlases: atlases.as_ref(),
            elevation_colors: elevation_colors.as_ref(),
            shadow_map: self.shadow_map,
        };
        let depth_textures = DrawTextures { atlases: atlases.as_ref(), elevation_colors: None, shadow_map: None };
        let mut draws = Vec::new();
        let mut shadow_casters = Vec::new();
        // The draws in color clip where the layer draws into depth first.
        let clip = self.depth_pass;
        let back_cull = CullFaceMode::back_ccw();
        let two_sided = CullFaceMode::disabled();
        let roof_ranges: Vec<DrawRange> = bucket.triangle_segments.iter().map(SegmentBase::range).collect();
        let roof_mesh = SharedGeometry {
            vertices: &roof_vertices,
            instances: None,
            vertex_count,
            mode: DrawMode::Triangles(),
            indexes: &triangles,
            ranges: &roof_ranges,
        };
        if !bucket.triangles.is_empty() && vertex_count > 0 {
            if self.depth_pass {
                draws.push(extrusion_draw(
                    res,
                    &depth_shader,
                    false,
                    None,
                    back_cull,
                    false,
                    &roof_mesh,
                    depth_textures,
                ));
            }
            draws.push(extrusion_draw(res, &shader, false, color, back_cull, clip, &roof_mesh, color_textures));
            if has_shadows {
                shadow_casters.push(extrusion_draw(
                    res,
                    &depth_shader,
                    false,
                    None,
                    two_sided,
                    false,
                    &roof_mesh,
                    depth_textures,
                ));
            }
        }
        // A tile with one vertex or only discarded boundary edges has no wall.
        if let Some(wall_indexes) = &wall_indexes
            && walls > 0
            && wall_vertex_count > 0
            && !wall_ranges.is_empty()
        {
            let walls_geometry = SharedGeometry {
                vertices: &wall_vertices,
                instances: wall_instances.as_deref(),
                vertex_count: wall_vertex_count,
                mode: if self.walls.is_instanced(res.caps()) {
                    DrawMode::TriangleStrip()
                } else {
                    DrawMode::Triangles()
                },
                indexes: wall_indexes,
                ranges: &wall_ranges,
            };
            if self.depth_pass {
                draws.push(extrusion_draw(
                    res,
                    &depth_wall_shader,
                    true,
                    None,
                    back_cull,
                    false,
                    &walls_geometry,
                    depth_textures,
                ));
            }
            draws.push(extrusion_draw(
                res,
                &wall_shader,
                true,
                color,
                back_cull,
                clip,
                &walls_geometry,
                color_textures,
            ));
            if has_shadows {
                shadow_casters.push(extrusion_draw(
                    res,
                    &depth_wall_shader,
                    true,
                    None,
                    two_sided,
                    false,
                    &walls_geometry,
                    depth_textures,
                ));
            }
        }
        let roof_rows = shader.includes(Variants::PerVertex);
        let wall_rows = wall_shader.includes(Variants::PerVertex);
        let rows = if roof_rows || wall_rows {
            FeatureRows::upload(res, geometry, &binders.interleaved_vertex_buffer)
        } else {
            None
        };
        for draw in draws.iter().chain(&shadow_casters) {
            let reads_rows = if draw.walls { wall_rows } else { roof_rows };
            if let Some(rows) = &rows
                && reads_rows
            {
                rows.bind(res, &draw.mesh, ROW_BUFFER, ROW_TEXTURE);
            }
        }

        ExtrusionTile {
            draws,
            shadow_casters,
            has_shadows,
            shadow_map_id: self.shadow_map.map(Texture::id),
            opaque: self.opaque,
            walls: self.walls,
            rows,
            row_layout,
            vertex_count: 0,
            heights: GroundHeights::default(),
            quad_heights: GroundHeights::default(),
            occludes: self.occludes,
            stands: self.projection_variant.stands(),
            ground: None,
        }
    }

    /// Builds a single unified roof+wall mesh per pass for flat plain extrusions
    /// (`Walls::UnifiedPulled` on storage-buffer backends and `Walls::UnifiedQuads`
    /// on non-pulled backends).
    fn build_unified(
        &self,
        res: &mut Resources<'_>,
        tile_bucket: TileData<'_, RenderFillExtrusionLayer>,
        binders: &FillExtrusionBinders,
        evaluated: FillExtrusionPaint<'_>,
    ) -> ExtrusionTile {
        let (bucket, geometry) = (tile_bucket.bucket, tile_bucket.geometry());
        let Some(indexes) =
            (!bucket.unified_ranges.is_empty()).then(|| bucket_indexes(geometry, &bucket.unified_indices)).flatten()
        else {
            return self.empty_tile();
        };

        let (indexed, storage_vertices, vertex_bindings, vertex_count) = if self.walls.is_unified_pulled(res.caps()) {
            let indexed = !bucket.row_vertices.is_empty();
            let Some(vertices) = (if indexed {
                bucket_vertices(geometry, &bucket.row_vertices)
            } else {
                bucket_vertices(geometry, &bucket.vertices)
            }) else {
                return self.empty_tile();
            };
            let count = vertices.count();
            (indexed, Some(vertices), Vec::new(), count)
        } else if self.walls.is_unified_quads(res.caps()) {
            let Some(vertices) = bucket_vertices(geometry, &bucket.unified_vertices) else {
                return self.empty_tile();
            };
            let count = vertices.count();
            let binding = VertexBinding::of::<ExtrusionUnifiedVertex>(&vertices);
            (false, None, vec![binding], count)
        } else {
            return self.empty_tile();
        };

        let uniforms = binders.row_uniforms(evaluated.raw());
        let row_layout = binders.row_layout(false) | u32::from(indexed) << 31;
        let by_elevation = !uniforms.contains("color");
        let elevation_colors = binders.fill_extrusion_color.elevation().filter(|_| by_elevation);
        let has_shadows = self.shadow_map.is_some();
        let shaders = ExtrusionShaders {
            source_only: binders.source_rows(),
            has_pattern: false,
            walls: self.walls,
            pitched: false,
            by_elevation: elevation_colors.is_some(),
            wall_occlusion: self.occludes.walls,
            shadows: has_shadows,
            depth_only: false,
            projection: self.projection_variant,
        };
        let (shader, _) = shaders.keys(res, uniforms);
        let depth_shader = (self.depth_pass || has_shadows).then(|| {
            // Pulled terrain reads stride-2 height records in every pass when
            // wall occlusion is enabled.
            let wall_occlusion =
                shaders.wall_occlusion && self.walls.is_unified_pulled(res.caps()) && self.projection_variant.stands();
            ExtrusionShaders { shadows: false, wall_occlusion, by_elevation: false, depth_only: true, ..shaders }
                .keys(res, uniforms)
                .0
        });
        let elevation_colors = elevation_colors.map(|colors| colors.texture(res));
        let color = Some(extrusion_color_mode(self.opaque));
        let color_textures =
            DrawTextures { atlases: None, elevation_colors: elevation_colors.as_ref(), shadow_map: self.shadow_map };
        let depth_textures = DrawTextures { atlases: None, elevation_colors: None, shadow_map: None };

        let shared = SharedGeometry {
            vertices: &vertex_bindings,
            instances: None,
            vertex_count,
            mode: DrawMode::Triangles(),
            indexes: &indexes,
            ranges: &bucket.unified_ranges,
        };
        let clip = self.depth_pass;
        let back_cull = CullFaceMode::back_ccw();
        let two_sided = CullFaceMode::disabled();
        let mut draws = Vec::with_capacity(1 + usize::from(self.depth_pass));
        let mut shadow_casters = Vec::with_capacity(usize::from(has_shadows));
        if let Some(depth_shader) = &depth_shader {
            if self.depth_pass {
                draws.push(extrusion_draw(res, depth_shader, false, None, back_cull, false, &shared, depth_textures));
            }
            if has_shadows {
                shadow_casters.push(extrusion_draw(
                    res,
                    depth_shader,
                    false,
                    None,
                    two_sided,
                    false,
                    &shared,
                    depth_textures,
                ));
            }
        }
        draws.push(extrusion_draw(res, &shader, false, color, back_cull, clip, &shared, color_textures));

        let color_rows = shader.includes(Variants::PerVertex);
        let depth_rows = depth_shader.as_ref().is_some_and(|s| s.includes(Variants::PerVertex));
        let rows = if color_rows || depth_rows {
            FeatureRows::upload(res, geometry, &binders.interleaved_vertex_buffer)
        } else {
            None
        };
        let row_buffer = if self.walls.is_unified_pulled(res.caps()) { PULLED_ROWS } else { ROW_BUFFER };
        for draw in draws.iter().chain(&shadow_casters) {
            if let Some(vertices) = &storage_vertices {
                draw.mesh.read_as_storage(res, WALL_VERTICES_ID, Some(vertices.clone()));
            }
            let reads_rows = if draw.priority == 0 { depth_rows } else { color_rows };
            if let Some(rows) = &rows
                && reads_rows
            {
                rows.bind(res, &draw.mesh, row_buffer, ROW_TEXTURE);
            }
        }

        ExtrusionTile {
            draws,
            shadow_casters,
            has_shadows,
            shadow_map_id: self.shadow_map.map(Texture::id),
            opaque: self.opaque,
            walls: self.walls,
            rows,
            row_layout,
            vertex_count: vertex_count as u32,
            heights: GroundHeights::default(),
            quad_heights: GroundHeights::default(),
            occludes: self.occludes,
            stands: self.projection_variant.stands(),
            ground: None,
        }
    }
}

/// What the draws of the ground's occlusion around a tile's walls read of
/// the layer.
struct GroundGeometry<'a> {
    rows: Option<&'a FeatureRows>,
    /// The static quad, whose corners a wall's quad on the ground reads,
    /// and its triangle strip.
    corners: &'a VertexBuffer,
    strip: &'a IndexBuffer,
    projection_variant: ProjectionVariant,
}

impl GroundGeometry<'_> {
    /// The draws of the ground's occlusion around the walls of `tile_bucket`
    /// for `target`, laid out with the layer's `evaluated` values: an
    /// instance per bucket vertex, as the instanced walls'. None for a
    /// bucket without walls.
    fn draws(
        &self,
        res: &mut Resources<'_>,
        target: &Target,
        tile_bucket: TileData<'_, RenderFillExtrusionLayer>,
        binders: &FillExtrusionBinders,
        evaluated: FillExtrusionPaint<'_>,
    ) -> Option<GroundOcclusion> {
        let (bucket, geometry) = (tile_bucket.bucket, tile_bucket.geometry());
        let indexed = !bucket.row_vertices.is_empty();
        let vertices = if indexed {
            bucket_vertices(geometry, &bucket.row_vertices)
        } else {
            bucket_vertices(geometry, &bucket.vertices)
        }?;
        let walls = vertices.count().checked_sub(1).filter(|&count| count > 0)?;
        let uniforms = binders.row_uniforms(evaluated.raw());
        let (corners, outline) = read_wall_instances(self.corners, &vertices, indexed);
        let (occluded, resolve) = ground_occlusion_keys(res, uniforms, binders.source_rows(), self.projection_variant);
        let rows = self.rows.filter(|_| occluded.includes(Variants::PerVertex));
        let mut mesh = |shader: ShaderKey, color_mode: ColorMode, textures: Textures| {
            let draw = res.mesh(MeshDesc {
                shader,
                color_mode,
                cull_face_mode: CullFaceMode::disabled(),
                mode: DrawMode::TriangleStrip(),
                vertices: vec![corners.clone()],
                vertex_count: self.corners.count(),
                instances: Some(outline.to_vec()),
                indexes: self.strip.clone(),
                ranges: vec![crate::layers::fill_extrusion::fill_extrusion_segment(walls).range()],
                textures,
            });
            if let Some(rows) = rows {
                rows.bind(res, &draw, ROW_BUFFER, ROW_TEXTURE);
            }
            draw
        };
        let mut sampled = Textures::default();
        sampled[GROUND_OCCLUSION_SLOT] = Some(target.texture().clone());
        Some(GroundOcclusion {
            target: target.clone(),
            // A pixel keeps the darkest of the quads over it.
            occluded: mesh(occluded, ColorMode::max(), Textures::default()),
            resolve: mesh(resolve, ColorMode::alpha_blended(), sampled),
        })
    }
}

/// Precomputed per-tile uniform values and projections shared across all draws
/// (roof, wall, depth prepass, shadow caster, ground occlusion) of one tile.
struct ExtrusionTileUniforms {
    tile_id: UnwrappedTileID,
    transform: TileTransform,
    drawable: FillExtrusionDrawableUBO,
    projection_zero: ProjectionUBO,
    pattern_from: [f32; 4],
    pattern_to: [f32; 4],
    pixel_ratio_from: f32,
    pixel_ratio_to: f32,
}

impl ExtrusionTileUniforms {
    /// Keep buffered walls and roofs intact on whole tiles. Only a fallback
    /// shared with finer tiles needs fragment clipping against its mask.
    fn drawables<'a>(&'a self, clips: &'a [TileClip]) -> impl Iterator<Item = FillExtrusionDrawableUBO> + 'a {
        clips.iter().map(|clip| FillExtrusionDrawableUBO {
            tile_part: clip.part,
            tile_mask_0: clip.mask_0,
            tile_mask_1: clip.mask_1,
            ..self.drawable
        })
    }

    #[expect(clippy::too_many_arguments, reason = "precomputes tile-level UBOs once per tile")]
    fn new(
        layer: &EvaluatedLayer,
        tile_id: OverscaledTileID,
        tile_bucket: TileData<'_, RenderFillExtrusionLayer>,
        binders: &FillExtrusionBinders,
        row_layout: u32,
        vertex_count: u32,
        ground_occlusion: Option<(f32, [f32; 2])>,
        has_pattern: bool,
        receives_shadow: bool,
        frame: &LayerFrame<'_>,
    ) -> Self {
        let (ground_occlusion_intensity, ground_occlusion_radius) = ground_occlusion.unwrap_or_default();
        let evaluated = FillExtrusionPaint::new(&layer.paint);
        let state = frame.view;
        let zoom = state.zoom() as f32;
        let unwrapped = tile_id.to_unwrapped();
        // The near-clipped projection keeps the depth buffer's precision for
        // the extrusions, but over terrain they test the frame's depth of the
        // ground, which the surface's projection draws, and the frame reports
        // that projection (`frame_projection::compute`).
        let transform = TileTransform {
            translate: evaluated.fill_extrusion_translate(),
            anchor: evaluated.fill_extrusion_translate_anchor(),
            matrix: if frame.terrain { TileMatrix::Main } else { TileMatrix::NearClipped },
        };
        let projection_zero = tile_projection_ubo_with_depth(&unwrapped, frame, transform, true, 0.0);

        let int_zoom = state.integer_zoom();
        let tile_ratio = 1.0f32 / unwrapped.pixels_to_tile_units(1.0, f32::from(int_zoom));
        let (pixel_coord_upper, pixel_coord_lower) = pattern_pixel_coord(&unwrapped, int_zoom);
        let num_tiles = 2f64.powi(i32::from(unwrapped.canonical.z));
        let height_factor = (-num_tiles / TILE_SIZE_D / 8.0) as f32;

        let shadow_tile = frame
            .shadow
            .as_deref()
            .filter(|_| receives_shadow)
            .map_or_default(|s| s.tile_receiver(&unwrapped, transform));

        let drawable = FillExtrusionDrawableUBO {
            pixel_coord_upper,
            pixel_coord_lower,
            height_factor,
            tile_ratio,
            base_t: binders.fill_extrusion_base.interpolation_factor(zoom),
            height_t: binders.fill_extrusion_height.interpolation_factor(zoom),
            color_t: binders.fill_extrusion_color.interpolation_factor(zoom),
            opacity_t: binders.fill_extrusion_opacity.interpolation_factor(zoom),
            roof_height_t: binders.fill_extrusion_roof_height.interpolation_factor(zoom),
            roof_color_t: binders.fill_extrusion_roof_color.interpolation_factor(zoom),
            row_layout,
            ground_occlusion_intensity,
            ground_occlusion_radius,
            tile_part: [0.0; 4],
            tile_mask_0: [0; 4],
            tile_mask_1: [0; 4],
            shadow_flat: shadow_tile.flat,
            shadow_globe: [shadow_tile.globe[0], shadow_tile.globe[1], shadow_tile.globe[2]],
            vertex_count,
        };

        let (pattern_from, pattern_to, pixel_ratio_from, pixel_ratio_to) = if has_pattern {
            let pattern = evaluated.fill_extrusion_pattern().faded();
            let tlbr = |id: &str| tile_bucket.pattern(id).map_or([0.0; 4], |position| position.tlbr().map(f32::from));
            let pixel_ratio = |id: &str| tile_bucket.pattern(id).map_or(1.0, |position| position.pixel_ratio);
            (
                tlbr(pattern.from.id()),
                tlbr(pattern.to.id()),
                pixel_ratio(pattern.from.id()),
                pixel_ratio(pattern.to.id()),
            )
        } else {
            ([0.0; 4], [0.0; 4], 1.0, 1.0)
        };

        Self {
            tile_id: unwrapped,
            transform,
            drawable,
            projection_zero,
            pattern_from,
            pattern_to,
            pixel_ratio_from,
            pixel_ratio_to,
        }
    }

    fn projection(&self, setback: f64, frame: &LayerFrame<'_>) -> ProjectionUBO {
        if setback == 0.0 {
            self.projection_zero
        } else {
            tile_projection_ubo_with_depth(&self.tile_id, frame, self.transform, true, setback)
        }
    }

    fn tile_props(&self, mesh: &Mesh, res: &Resources<'_>) -> FillExtrusionTilePropsUBO {
        let texture_size = mesh.texture(res, IMAGE_SLOT).map_or_default(|texture| res.texture_size(texture));
        FillExtrusionTilePropsUBO {
            pattern_from: self.pattern_from,
            pattern_to: self.pattern_to,
            texsize: [texture_size.width as f32, texture_size.height as f32],
            pixel_ratio_from: self.pixel_ratio_from,
            pixel_ratio_to: self.pixel_ratio_to,
        }
    }
}

impl RenderFillExtrusionLayer {
    #[expect(clippy::too_many_arguments, reason = "shared tile builder setup for tile() and prepare()")]
    fn build_tile(
        &mut self,
        res: &mut Resources<'_>,
        render_data: TileData<'_, RenderFillExtrusionLayer>,
        binders: &FillExtrusionBinders,
        layer: &EvaluatedLayer,
        projection_variant: ProjectionVariant,
        has_pattern: bool,
        occludes: Occludes,
        shadow_map: Option<&Texture>,
    ) -> ExtrusionTile {
        let walls = Walls::of(
            res,
            has_pattern,
            render_data.bucket.has_pitched_roofs(),
            render_data.bucket.unified_feature_overflow,
        );
        let (static_vertices, static_indices) = if walls.is_instanced(res.caps()) {
            let v = &*self
                .static_data_vertices
                .get_or_insert_with(|| res.vertices(&crate::layers::fill_extrusion::fill_extrusion_vertices()));
            let i = &*self
                .strip_indices
                .get_or_insert_with(|| res.indexes(&crate::layers::fill_extrusion::fill_extrusion_strip_indices()));
            (Some(v), Some(i))
        } else {
            (None, None)
        };
        let builder = TileBuilder {
            projection_variant,
            walls,
            static_vertices,
            static_indices,
            has_pattern,
            // The layer draws into depth before it draws in color where it is
            // translucent or has a pattern.
            depth_pass: translucent(layer) || has_pattern,
            opaque: opaque(layer, has_pattern),
            occludes,
            shadow_map,
        };
        builder.build(res, render_data, binders, FillExtrusionPaint::new(&layer.paint))
    }
    /// The target that the ground's occlusion draws into in `frame`, the
    /// map's or a drape's, if it `darkens` the ground there: half the
    /// frame's size, or for the drapes, which share it one after another,
    /// half the largest's. The layer keeps it while its `occlusion` darkens
    /// the ground.
    fn occlusion_target(
        &mut self,
        res: &mut Resources<'_>,
        frame: &LayerFrame<'_>,
        occlusion: Occlusion,
        darkens: bool,
    ) -> Option<Target> {
        if !occlusion.darkens_ground() {
            self.occlusion_target = None;
        }
        if !darkens {
            return None;
        }
        let frame_size = frame.size();
        let half = Size::new(frame_size.width.div_ceil(2), frame_size.height.div_ceil(2));
        let draped = frame.is_drape();
        // No occlusion where no wall draws its own.
        let kept = self.occlusion_target.get_or_insert_with(|| OcclusionTarget {
            target: res.target(half, TextureChannelDataType::UnsignedByte, Rgba::TRANSPARENT),
            size: half,
            draped,
        });
        kept.size = if draped && kept.draped {
            Size::new(kept.size.width.max(half.width), kept.size.height.max(half.height))
        } else {
            half
        };
        kept.draped = draped;
        kept.target.set_size(res, kept.size);
        Some(kept.target.clone())
    }

    /// The block of the layer's values that its draws share, which draw at
    /// `opacity`, times each extrusion's own where it has one.
    fn props(
        layer: &EvaluatedLayer,
        light: LightPaint<'_>,
        state: &View,
        opacity: f32,
        shadow: Option<&FrameShadow>,
    ) -> FillExtrusionPropsUBO {
        let evaluated = FillExtrusionPaint::new(&layer.paint);
        let crossfade = layer.crossfade;
        let occlusion = Occlusion::of(layer);
        // The one color of every roof, where the layer has one.
        let roof_color = *evaluated.fill_extrusion_roof_color().uniform();
        let frame_rx = shadow.map_or_default(FrameShadow::frame_receiver);
        FillExtrusionPropsUBO {
            color: evaluated.fill_extrusion_color().uniform().to_premultiplied(),
            roof_color: if roof_color == Color::NONE { [-1.0; 4] } else { roof_color.to_premultiplied() },
            roof_height: *evaluated.fill_extrusion_roof_height().uniform(),
            ambient_light: light.ambient().map_or([0.0; 4], |(color, intensity)| {
                let [r, g, b, _] = color.to_premultiplied();
                [r * intensity, g * intensity, b * intensity, 1.0]
            }),
            light_color: FillExtrusionBucket::light_color(light),
            wall_occlusion_intensity: occlusion.wall_intensity,
            light_position: light_position(light, state),
            base: *evaluated.fill_extrusion_base().uniform(),
            height: *evaluated.fill_extrusion_height().uniform(),
            light_intensity: FillExtrusionBucket::light_intensity(light),
            vertical_gradient: if evaluated.fill_extrusion_vertical_gradient() { 1.0 } else { 0.0 },
            opacity,
            fade: crossfade.t,
            from_scale: crossfade.from_scale,
            to_scale: crossfade.to_scale,
            wall_occlusion_radius: occlusion.wall_radius,
            globe_light_position: globe_light_position(light, state),
            shadow_params: shadow.map_or([0.0; 4], |s| s.params().packed()),
            shadow_flat_z: frame_rx.flat_z,
            shadow_globe_row0: frame_rx.globe_rows[0],
            shadow_globe_row1: frame_rx.globe_rows[1],
            shadow_globe_row2: frame_rx.globe_rows[2],
        }
    }
}
