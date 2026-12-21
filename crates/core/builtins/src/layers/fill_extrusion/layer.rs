// Each tile draws its roofs from the bucket's triangles and its walls as
// instances of one static quad, an instance per bucket vertex. The walls
// also read the next vertex as attributes of their own (`next_outline_pos`
// and `next_decimals_ed`), from the same buffer one vertex further on, so a
// tile draws an instance for every vertex but the last, which ends a ring and
// has no wall.
//
// A device that rasterizes on the CPU runs its vertex pipeline once per
// instance, so there each wall is a quad of its own in the vertex buffer:
// every outline vertex is in it four times, once with each corner of the
// quad (`FillExtrusionWallVertex`), and a wall reads the next outline vertex
// from the same buffer four vertices further on. The wall shaders run the
// instanced ones' code with every attribute per vertex: the same vertices in
// the same order, drawn without instances.
//
// A device that binds vertex buffers for shaders to read as storage buffers
// draws four vertices a wall without attributes: the shader reads the wall's
// outline vertex, the next one and its paint values from the buffers the
// roofs read, by the vertex's index. A layer with a pattern draws instances
// there too.
//
// Over terrain, each extrusion stands on the ground under its polygon's
// centroid: the tile keeps that height for each of its bucket's vertices,
// which the roofs and instanced walls read as an attribute, the walls'
// quads in a copy four times over, and the pulled walls by index. With wall
// occlusion, pulled walls pair each vertex's anchor with the local ground
// height (reading the next vertex's local height for the wall's other end),
// while instanced and quad walls pack the ground at both ends of the wall:
// the face stays upright and the darkening follows the slope.
//
// A bucket with roofs that aren't flat has a second vector of vertices, each
// bucket vertex's place on its roof, which its roofs read per vertex and its
// walls per instance, or in a copy four times over as the quads' vertices.
// Its draws are of the programs' variants that read it, and its walls are
// never pulled: a program has no slot left to read that vector from.
//
// A translucent layer blends only its nearest surface over each pixel, at
// that extrusion's opacity. Where the layer composite's texture can draw
// with the frame's depth, the layer draws into it once, unblended, so that
// the nearest surface's color replaces those behind it, and composites at
// the opacity its extrusions share. Elsewhere, and with a pattern, whose texels may be
// translucent themselves, it draws into the frame's depth first and then in
// color where that depth is its own. An extrusion at opacity 0 draws
// nothing, so it hides nothing behind it.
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
// holds at each pixel, once a pixel. That draws straight onto the frame, so a
// layer that darkens the ground doesn't composite.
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
use mln_engine::draw::projection::{TileMatrix, TileTransform, tile_projection_ubo_with_depth};
use mln_engine::draw::shadow::{FrameShadow, globe_light_position, light_position};
use mln_engine::draw::{
    Composite, Depth, Draw, DrawRange, Draws, EvaluatedLight, IndexBuffer, LayerFrame, Mesh, MeshDesc, Pass, Resources,
    Target, Texture, Textures, Uniforms, VertexAttribute, VertexBinding, VertexBuffer,
};
use mln_engine::layer::binders::PaintBinders as _;
use mln_engine::layer::{
    BucketGeometry, EvaluateCx, EvaluatedLayer, Evaluation, Features, FrameTile, GroundDepth, Hit, Layer, LayerValues,
    OnTerrain, PrepareCx, QueryRegion, ShadersCx, TileCx, TileData, bucket_indexes, bucket_vertices, derived_vertices,
};
use mln_engine::tile::{OverscaledTileID, UnwrappedTileID};
use mln_gfx::gpu::{Caps, ShaderKey};
use mln_gfx::projection_variant::ProjectionVariant;
use mln_gfx::shaders::bindings::{TextureSlot, VerticesBinding};
use mln_gfx::shaders::layer_ubo::ProjectionUBO;
use mln_gfx::shaders::program::Program;
use mln_gfx::types::TextureChannelDataType;
use mln_gfx::{AttributeDataType, ColorMode, CullFaceMode, DepthMaskType, DrawMode, Rgba, Size};
use mln_style::color::Color;
use mln_style::constants::TILE_SIZE_D;
use mln_style::expression::Dependency;
use mln_style::interpolate::NO_NUMBER;
use mln_style::layers::FillExtrusion;
use mln_style::layers::fill_extrusion_layer_properties::FillExtrusionPaintProperties;
use mln_style::property::stage::PossiblyEvaluated;
use mln_style::property::value::PropertyValue;
use mln_style::types::{
    FillExtrusionRoofOrientationType, FillExtrusionRoofShapeType, LayerBlendType, TranslateAnchorType,
};

use crate::layers::atlas_binding::AtlasBinding;
use crate::layers::fill_extrusion::bucket::{
    FillExtrusionBinders, FillExtrusionBucket, FillExtrusionLayoutSpec, FillExtrusionLayoutVertex,
    FillExtrusionRoofVertex, FillExtrusionStaticVertex, FillExtrusionWallVertex, RoofStyle, wall_quad_paint,
};
use crate::layers::fill_extrusion::elevation::reads_elevation;
use crate::layers::fill_extrusion::programs;
use crate::layers::fill_extrusion::ubo::{FillExtrusionDrawableUBO, FillExtrusionPropsUBO, FillExtrusionTilePropsUBO};
use crate::layers::pattern::pattern_pixel_coord;
use crate::layers::pattern_layout::PatternLayout;
use crate::layers::quads::{pulled_quads_ranges, quads_ranges};
use crate::layers::segments::SegmentBase;

/// The ids of the buffers that the draws bind.
const WALL_VERTICES_ID: VerticesBinding = programs::FILL_EXTRUSION_PULLED.vertices_binding("wallVertices");
const WALL_PAINT_ID: VerticesBinding = programs::FILL_EXTRUSION_PULLED.vertices_binding("wallPaint");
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
};

/// The pass the layer's draws draw in.
const RENDER_PASS: Pass = Pass::Translucent;

/// How far behind its surfaces a draw into depth only writes their depth, in
/// the clip space depth that runs from 0 to 1: 16 steps of a 24-bit depth
/// buffer.
///
/// Every tile whose buffer reaches a wall draws it, each with its own matrix,
/// which rounds the wall's depth its own way in the last bits, and places a
/// pattern on it its own way. Were the depth pass exact, a draw in color would
/// pass the depth test only where its own tile's copy rounded nearest, and a
/// patterned wall would mix the tiles' patterns in bands that depend on the
/// GPU. Set back, every copy passes, and the first to draw a pixel, which the
/// layer's stencil then keeps, draws all of it. Surfaces closer than this
/// draw in the order of their draws rather than of their depth.
const DEPTH_PASS_SETBACK: f64 = 1.0 / (1 << 20) as f64;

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
    /// only, straight onto the frame. They draw in the opaque pass while the
    /// layer stays opaque, and blend otherwise.
    opaque: bool,
    /// How the tile's walls draw.
    walls: Walls,
    /// What the draws read of the layer's paint values.
    read: PaintRead,
    /// Where the pulled walls' shader finds a vertex's paint values
    /// (`FillExtrusionDrawableUBO::paint_layout`).
    paint_layout: u32,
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
    fn of(evaluated: &EvaluatedLayer<FillExtrusion>, stands: bool) -> Occludes {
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
    fn of(evaluated: &EvaluatedLayer<FillExtrusion>) -> Occlusion {
        let paint = &evaluated.paint;
        Occlusion {
            wall_intensity: paint.fill_extrusion_ambient_occlusion_wall_intensity.uniform().clamp(0.0, 1.0),
            wall_radius: *paint.fill_extrusion_ambient_occlusion_wall_radius.uniform(),
            ground_intensity: paint.fill_extrusion_ambient_occlusion_ground_intensity.uniform().clamp(0.0, 1.0),
            ground_radius: *paint.fill_extrusion_ambient_occlusion_ground_radius.uniform(),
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
        if bucket.centroids.is_empty() || self.heights.is_valid_for(ground, tile) {
            return;
        }
        let wall_heights = self.occludes.walls && !bucket.positions.is_empty();
        let stride = if !self.occludes.walls {
            1
        } else if self.walls == Walls::Pulled {
            2
        } else {
            3
        };
        let mut min = [i16::MAX; 2];
        let mut max = [i16::MIN; 2];
        let mut vertex_count = 0usize;
        for &(centroid, count) in &bucket.centroids {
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
            // sampling its outline vertices.
            let mut positions = bucket.positions.iter().copied();
            for &(centroid, count) in &bucket.centroids {
                let anchor = sampler.height(centroid);
                for pos in positions.by_ref().take(count as usize) {
                    heights.push(anchor);
                    heights.push(sampler.height(pos));
                }
            }
        } else {
            for &(centroid, count) in &bucket.centroids {
                let anchor = sampler.height(centroid);
                heights.resize(heights.len() + count as usize * stride, anchor);
            }
            if wall_heights {
                // Adjacent walls share the sample at their common vertex. The
                // last vertex of each ring starts no wall.
                let mut points = bucket.positions.iter().copied().map(|pos| sampler.height(pos));
                let mut start = points.next().unwrap_or_default();
                for ([_, from, to], end) in heights.as_chunks_mut::<3>().0.iter_mut().zip(points) {
                    *from = start;
                    *to = end;
                    start = end;
                }
            }
        }
        let quad_heights = (self.walls == Walls::Quads)
            .then(|| {
                heights
                    .chunks_exact(stride)
                    .flat_map(|wall| std::iter::repeat_n(wall, 4).flatten().copied())
                    .collect::<Vec<f32>>()
            })
            .and_then(|quad_heights| self.quad_heights.write_for(res, ground, tile, bounds, &quad_heights));
        let heights = self.heights.write_for(res, ground, tile, bounds, &heights);
        for draw in self.draws.iter_mut().chain(self.shadow_casters.iter_mut()) {
            let buffer = match (draw.walls, self.walls) {
                (true, Walls::Pulled) => {
                    if let Some(heights) = &heights {
                        draw.mesh.read_as_storage(res, WALL_HEIGHTS_ID, Some(heights.clone()));
                    }
                    continue;
                }
                (true, Walls::Quads) => &quad_heights,
                _ => &heights,
            };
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
/// quads of their own, which a device that rasterizes on the CPU draws.
pub(crate) fn instanced_walls(caps: &Caps) -> bool {
    !caps.cpu_rasterizer
}

/// How a layer's walls draw.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Walls {
    /// Instances of the static quad, one per bucket vertex.
    Instanced,
    /// Quads of their own in a vertex buffer.
    Quads,
    /// Quads without attributes, whose shader reads the bucket's vertices
    /// and paint values by vertex index.
    Pulled,
}

impl Walls {
    /// How a layer's walls draw on `res`'s device, of a bucket whose roofs
    /// are all flat unless `pitched`.
    fn of(res: &Resources<'_>, has_pattern: bool, pitched: bool) -> Walls {
        if !instanced_walls(res.caps()) {
            Walls::Quads
        } else if res.caps().binds_vertex_buffers && !has_pattern && !pitched {
            Walls::Pulled
        } else {
            Walls::Instanced
        }
    }
}

/// Whether a bucket of a layer of `values` may have roofs that aren't
/// flat, and whether it may have only flat ones: as the style's
/// `fill-extrusion-roof-shape` says before a tile is laid out.
fn roof_variants(values: &LayerValues<FillExtrusion>) -> impl Iterator<Item = bool> {
    let (flat, pitched) = match &values.style.layout.fill_extrusion_roof_shape {
        PropertyValue::Undefined | PropertyValue::Constant(FillExtrusionRoofShapeType::Flat) => (true, false),
        PropertyValue::Constant(_) => (false, true),
        PropertyValue::Expression(_) => (true, true),
    };
    [(flat, false), (pitched, true)].into_iter().filter_map(|(drawn, pitched)| drawn.then_some(pitched))
}

/// What the draws of a tile read of the layer's paint values.
#[derive(Clone, Copy)]
struct PaintRead {
    /// Whether the layer has a pattern, which draws over the colors.
    has_pattern: bool,
    /// Whether a roof of the tile isn't flat: only then do the draws read
    /// the roof height.
    pitched: bool,
}

impl PaintRead {
    /// The properties that the roofs' and the walls' programs read from
    /// uniforms, of `uniforms`, the layer's that are constant.
    fn uniforms(self, mut uniforms: Uniforms) -> Uniforms {
        if !self.pitched {
            uniforms.insert("roof_height");
        }
        uniforms
    }

    /// The paint attributes `paint` that the program of the roofs, if
    /// `roofs`, or of the walls reads: a draw has room only for the
    /// attributes it reads. Only the roofs read the roof color.
    fn attributes(self, paint: &VertexBinding, roofs: bool) -> VertexBinding {
        let attributes: Vec<VertexAttribute> = paint
            .attributes
            .iter()
            .filter(|attribute| match attribute.name {
                "color" => !self.has_pattern,
                "roof_color" => roofs && !self.has_pattern,
                "roof_height" => self.pitched,
                _ => true,
            })
            .copied()
            .collect();
        VertexBinding { attributes: attributes.into(), ..paint.clone() }
    }
}

/// The programs of a layer's roofs and walls, with a pattern if
/// `has_pattern`, whose walls draw as `walls` say.
fn extrusion_programs(has_pattern: bool, walls: Walls) -> (&'static Program, &'static Program) {
    match (has_pattern, walls) {
        (false, Walls::Instanced) => (&programs::FILL_EXTRUSION, &programs::FILL_EXTRUSION_INSTANCED),
        (false, Walls::Quads) => (&programs::FILL_EXTRUSION, &programs::FILL_EXTRUSION_WALL),
        (false, Walls::Pulled) => (&programs::FILL_EXTRUSION, &programs::FILL_EXTRUSION_PULLED),
        (true, Walls::Quads) => (&programs::FILL_EXTRUSION_PATTERN, &programs::FILL_EXTRUSION_PATTERN_WALL),
        (true, Walls::Instanced | Walls::Pulled) => {
            (&programs::FILL_EXTRUSION_PATTERN, &programs::FILL_EXTRUSION_PATTERN_INSTANCED)
        }
    }
}

/// What picks the shaders of a tile's roofs and walls. The keys the layer
/// compiles ahead ([`Layer::shaders`]), from its values, and the keys of a
/// tile's draws, from the tile's bucket, both come from one of these: a
/// draw's key is one compiled ahead wherever the layer's values say what
/// the bucket holds.
#[derive(Clone, Copy)]
struct ExtrusionShaders {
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
    projection: ProjectionVariant,
}

impl ExtrusionShaders {
    /// The keys of the roofs' shader and of the walls', of the variants
    /// that read `uniforms`, the layer's constant paint properties, from
    /// uniforms.
    fn keys(self, res: &mut Resources<'_>, uniforms: Uniforms) -> (ShaderKey, ShaderKey) {
        let uniforms = PaintRead { has_pattern: self.has_pattern, pitched: self.pitched }.uniforms(uniforms);
        let (roofs, walls) = extrusion_programs(self.has_pattern, self.walls);
        let key = |program: &'static Program, wall_occlusion: bool| {
            let mut key = res.shader_key(program, uniforms, self.projection);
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
            key
        };
        (key(roofs, false), key(walls, self.wall_occlusion))
    }
}

/// The keys of the shaders of the ground's occlusion in `projection`, which
/// read `uniforms`, the layer's constant paint properties, from uniforms:
/// of the draw into the layer's target, and of the draw that resolves the
/// target onto the frame or a drape.
fn ground_occlusion_keys(
    res: &mut Resources<'_>,
    uniforms: Uniforms,
    projection: ProjectionVariant,
) -> (ShaderKey, ShaderKey) {
    let occluded = res.shader_key(&programs::FILL_EXTRUSION_GROUND_OCCLUSION, uniforms, projection);
    let resolve = occluded.clone().with_define(programs::OCCLUSION_RESOLVE);
    (occluded, resolve)
}

/// Where the shader of the pulled walls finds a vertex's paint values in
/// the vertices that `paint`, the paint attributes, reads
/// (`FillExtrusionDrawableUBO::paint_layout`).
pub(crate) fn paint_layout(paint: Option<&VertexBinding>) -> u32 {
    let (base, height, color, opacity) = ("base", "height", "color", "opacity");
    let attribute = |name: &str| {
        let paint = paint?;
        paint.attribute(name)
    };
    let words = |bytes: u32| (bytes / 4) & 0x3f;
    let offset = |name: &str| attribute(name).map_or(0, |attribute| words(attribute.offset));
    let reads = [base, height, color, opacity].into_iter().any(|name| attribute(name).is_some());
    let stride = paint.filter(|_| reads).map_or(0, |paint| words(paint.stride));
    stride | offset(base) << 6 | offset(height) << 12 | offset(color) << 18 | offset(opacity) << 24
}

/// `paint`, the paint attributes of the bucket's vertices, read from
/// `quad_paint` (`wall_quad_paint`), which has the same layout, where
/// there is one: the binders apply their attributes only to a vector of the
/// bucket's vertices.
fn read_quad_paint(paint: &VertexBinding, quad_paint: Option<&VertexBuffer>) -> VertexBinding {
    match quad_paint {
        Some(quad_paint) => paint.clone().with_buffer(quad_paint),
        None => paint.clone(),
    }
}

/// The attribute `name`, read as `format` at `offset`.
const fn attribute(name: &'static str, format: AttributeDataType, offset: usize) -> VertexAttribute {
    VertexAttribute { name, format, offset: offset as u32 }
}

/// Reads each wall vertex's corner and its wall's outline vertex from
/// `quads` (`wall_quad_vertices`), and the next outline vertex from the same
/// buffer four vertices further on.
fn read_wall_quads(quads: &VertexBuffer) -> [VertexBinding; 2] {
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
    let stride = size_of::<FillExtrusionWallVertex>() as u32;
    [VertexBinding::new(quads, stride, WALL), VertexBinding::new(quads, stride, NEXT).starting_at(4)]
}

/// Reads each vertex's corner of the static quad from `corners`, and each
/// instance's vertex and the next one from `vertices`, the bucket's: the
/// bindings of the vertices, then of the instances.
fn read_wall_instances(corners: &VertexBuffer, vertices: &VertexBuffer) -> (VertexBinding, [VertexBinding; 2]) {
    const CORNER: &[VertexAttribute] = &[attribute("pos", AttributeDataType::Short2, 0)];
    const OUTLINE: &[VertexAttribute] = &[
        attribute("outline_pos", AttributeDataType::Short2, 0),
        attribute("decimals_ed", AttributeDataType::UShort2, 4),
    ];
    const NEXT: &[VertexAttribute] = &[
        attribute("next_outline_pos", AttributeDataType::Short2, 0),
        attribute("next_decimals_ed", AttributeDataType::UShort2, 4),
    ];
    let static_stride = size_of::<FillExtrusionStaticVertex>() as u32;
    let stride = size_of::<FillExtrusionLayoutVertex>() as u32;
    // An instance's outline vertex, then the next one.
    (
        VertexBinding::new(corners, static_stride, CORNER),
        [VertexBinding::new(vertices, stride, OUTLINE), VertexBinding::new(vertices, stride, NEXT).starting_at(1)],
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
    let mut bound = atlases.map(|atlases| atlases.textures(shader)).unwrap_or_default();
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
    /// The triangles of walls four vertices apart
    /// ([`Resources::quad_indexes`]), which the others draw.
    wall_indices: Option<IndexBuffer>,
    /// The target the ground's occlusion draws into, while the layer
    /// darkens the ground.
    occlusion_target: Option<OcclusionTarget>,
}

/// The opacity every extrusion of the layer draws at: a constant
/// `fill-extrusion-opacity`, or 1 where each extrusion has its own, which
/// its draws then apply.
fn opacity(evaluated: &EvaluatedLayer<FillExtrusion>) -> f32 {
    evaluated.paint.fill_extrusion_opacity.constant_or(&1.0)
}

/// Whether the layer may draw translucent surfaces: its opacity is below 1
/// or each extrusion has its own.
fn translucent(evaluated: &EvaluatedLayer<FillExtrusion>) -> bool {
    opacity(evaluated) < 1.0 || !evaluated.paint.fill_extrusion_opacity.is_constant()
}

/// Whether the layer of the values `evaluated`, with or without a pattern,
/// covers what is behind its surfaces: at full opacity, whatever the alpha
/// of its colors, which its shaders leave out, and without a pattern, whose
/// images may be transparent.
fn opaque(evaluated: &EvaluatedLayer<FillExtrusion>, has_pattern: bool) -> bool {
    !translucent(evaluated) && !has_pattern
}

/// How an extrusion's draw in color blends: an opaque one replaces what is
/// behind it, which its alpha of 1 makes the same as blending it.
fn extrusion_color_mode(opaque: bool) -> ColorMode {
    if opaque { ColorMode::unblended() } else { ColorMode::alpha_blended() }
}

/// The composite the layer of the values `evaluated`, with or without a
/// pattern, draws into in `frame`: one at a constant
/// `fill-extrusion-opacity`, where it is translucent without a pattern, the
/// composite's texture can draw with the frame's depth, and the layer
/// doesn't darken the ground (`occludes`), which draws straight onto the
/// frame.
fn composite(
    evaluated: &EvaluatedLayer<FillExtrusion>,
    has_pattern: bool,
    frame: &LayerFrame<'_>,
    occludes: Occludes,
) -> Option<Composite> {
    let composites = translucent(evaluated) && !has_pattern && frame.composites_with_frame_depth && !occludes.ground;
    composites.then_some(Composite { opacity: opacity(evaluated), blend: LayerBlendType::Normal, frame_depth: true })
}

impl Layer for RenderFillExtrusionLayer {
    type Style = FillExtrusion;
    type Input = Features<PatternLayout<FillExtrusionLayoutSpec>>;
    const RETAIN_DRAWS: bool = true;
    fn crossfades(values: &LayerValues<FillExtrusion>) -> bool {
        !values.transitioning.fill_extrusion_pattern.is_undefined()
            || values.transitioning.fill_extrusion_pattern.has_transition()
    }

    fn query_radius(_data: TileData<'_, RenderFillExtrusionLayer>, layer: &EvaluatedLayer<FillExtrusion>) -> f32 {
        let translate = layer.paint.fill_extrusion_translate.uniform();
        (translate[0] * translate[0] + translate[1] * translate[1]).sqrt()
    }
    type Tile = ExtrusionTile;

    const TERRAIN: OnTerrain = OnTerrain::Stands(GroundDepth::None);
    const VOLUME: bool = true;

    fn new(_values: &LayerValues<FillExtrusion>) -> Self {
        RenderFillExtrusionLayer {
            static_data_vertices: None,
            strip_indices: None,
            wall_indices: None,
            occlusion_target: None,
        }
    }

    /// A tile's draws are built for what the layer's ambient occlusion
    /// darkens.
    fn keeps(&self, values: &LayerValues<FillExtrusion>, tile: &ExtrusionTile) -> bool {
        tile.occludes == Occludes::of(&values.evaluated, tile.stands)
    }

    /// The layer may draw in the opaque pass where it is opaque
    /// ([`opaque`]). Its 3D draws there come before the 2D layers under it,
    /// which their depth hides behind its surfaces as drawing over them did.
    /// One that darkens the ground draws onto it: over terrain, in the
    /// drapes.
    fn evaluate(&mut self, cx: EvaluateCx<'_, Self>) -> Evaluation {
        let evaluated = &*cx.evaluated;
        let has_pattern = !cx.values.transitioning.fill_extrusion_pattern.is_undefined();
        let evaluation = if opacity(evaluated) <= 0.0 {
            return Evaluation::NONE;
        } else if opaque(evaluated, has_pattern) {
            Evaluation::OPAQUE
        } else {
            Evaluation::TRANSLUCENT
        };
        let paint = &evaluated.paint;
        let base_const = paint.fill_extrusion_base.constant();
        let height_const = paint.fill_extrusion_height.constant();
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
        let translated = *paint.fill_extrusion_translate.uniform() != [0.0, 0.0];
        let by_zoom = paint.fill_extrusion_base.dependencies()
            | paint.fill_extrusion_height.dependencies()
            | paint.fill_extrusion_opacity.dependencies();
        Evaluation {
            draws_on_ground: true,
            drapes_by_bearing: translated
                && *paint.fill_extrusion_translate_anchor.uniform() == TranslateAnchorType::Viewport,
            drapes_by_zoom: translated || by_zoom.intersects(Dependency::ZOOM),
            ..evaluation
        }
    }

    /// The roofs' shader and the walls', of the variant that reads the
    /// constant paint values from uniforms, by elevation where the color
    /// reads it, and that darkens the walls where the layer does, the
    /// composite's where they composite, and the ground occlusion's where
    /// the layer darkens the ground.
    fn shaders(&self, cx: &mut ShadersCx<'_, '_, Self>) {
        let has_pattern = !cx.values.transitioning.fill_extrusion_pattern.is_undefined();
        let uniforms = FillExtrusionBinders::uniforms(&cx.values.evaluated.paint);
        let occludes = Occludes::of(&cx.values.evaluated, cx.projection.stands());
        // A pattern draws over the color.
        let by_elevation = !has_pattern && reads_elevation(&cx.values.evaluated.paint.fill_extrusion_color);
        for pitched in roof_variants(cx.values) {
            let shaders = ExtrusionShaders {
                has_pattern,
                walls: Walls::of(&cx.res, has_pattern, pitched),
                pitched,
                by_elevation,
                wall_occlusion: occludes.walls,
                shadows: false,
                projection: cx.projection,
            };
            let (roofs, walls) = shaders.keys(&mut cx.res, uniforms);
            cx.add(roofs);
            cx.add(walls);
        }
        // Where the frame's depth composites, as `composite` says.
        if translucent(&cx.values.evaluated) && !has_pattern && !occludes.ground {
            cx.add_composite();
        }
        // The ground's occlusion draws in the frame's projection, or over
        // terrain in a drape's.
        let drapes = cx.projection.stands() && Occlusion::of(&cx.values.evaluated).darkens_ground();
        if occludes.ground || drapes {
            let projection = if drapes { ProjectionVariant::Mercator } else { cx.projection };
            let (occluded, resolve) = ground_occlusion_keys(&mut cx.res, uniforms, projection);
            cx.add(occluded);
            cx.add(resolve);
        }
    }

    /// The draws of a tile's roofs and walls.
    fn tile(
        &mut self,
        cx: &mut TileCx<'_, '_, Self>,
        tile: FrameTile<'_, RenderFillExtrusionLayer>,
        _data: TileData<'_, RenderFillExtrusionLayer>,
        _previous: Option<ExtrusionTile>,
    ) -> Option<ExtrusionTile> {
        let render_data = tile.data_for_pass(RENDER_PASS)?;
        let binders = render_data.bucket.paint_property_binders.get(cx.base.style.base().id.as_str())?;
        let has_pattern = !cx.values.transitioning.fill_extrusion_pattern.is_undefined();
        let layer = &*cx.values.evaluated;
        let occludes = Occludes::of(layer, cx.base.projection_variant.stands());
        let composite = composite(layer, has_pattern, cx.frame, occludes);
        Some(self.build_tile(
            &mut cx.res,
            render_data,
            binders,
            layer,
            cx.base.projection_variant,
            has_pattern,
            composite.is_some(),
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
        let has_pattern = !cx.values.transitioning.fill_extrusion_pattern.is_undefined();
        let layer = &*cx.values.evaluated;
        let opacity = opacity(layer);
        let projection_variant = cx.base.projection_variant;
        let occludes = Occludes::of(layer, projection_variant.stands());
        let composite = composite(layer, has_pattern, cx.frame, occludes);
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
                let prev_ground = cached.ground.take();
                *cached = self.build_tile(
                    res,
                    render_data,
                    binders,
                    layer,
                    projection_variant,
                    has_pattern,
                    composite.is_some(),
                    occludes,
                    shadow.map(FrameShadow::map),
                );
                cached.ground = prev_ground;
            } else if changes.paint {
                cached.refresh_paint(res, render_data, binders, &layer.paint);
            }
            if let Some(ground) = ground {
                cached.stand(res, ground, tile_id.to_unwrapped(), bucket);
            }
            let uniforms = ExtrusionTileUniforms::new(
                layer,
                tile_id,
                render_data,
                binders,
                cached.paint_layout,
                occlusion_target.as_ref().map(|_| {
                    let radius = occlusion.ground_radius;
                    let reach = f64::from(radius) * bucket.units_per_meter;
                    (occlusion.ground_intensity, [radius, reach as f32])
                }),
                has_pattern,
                !in_drape,
                cx.frame,
            );
            // A tile built opaque draws in color alone, which blends again
            // while the layer is translucent.
            let opaque = cached.opaque && layer_opaque;
            if !in_drape
                && let Some(shadow) = shadow
                && cached.shadow_map_id != Some(shadow.map().id())
            {
                for draw in cached.draws.iter().filter(|draw| draw.priority == 1) {
                    draw.mesh.set_texture(res, SHADOW_MAP_SLOT, Some(shadow.map()));
                }
                cached.shadow_map_id = Some(shadow.map().id());
            }
            // A drape holds the ground, not what stands on it.
            for draw in cached.draws.iter().filter(|_| !in_drape) {
                draw.mesh.set_cull_face_mode(res, cull_face_mode);
                if cached.opaque {
                    draw.mesh.set_color_mode(res, extrusion_color_mode(opaque));
                }
                let frame_draw = Draw {
                    // By priority, then in the order the meshes were made: a
                    // mesh's seq stays far below 2^56.
                    order: (draw.priority << 56) + draw.mesh.seq(),
                    opaque,
                    depth: Depth::Volume { mask: DepthMaskType::ReadWrite },
                    clip: draw.clip,
                };
                let setback = if draw.priority == 0 { DEPTH_PASS_SETBACK } else { 0.0 };
                let projection = uniforms.projection(setback, cx.frame);
                if let Some(atlases) = &draw.atlases {
                    atlases.bind(&draw.mesh, res, cx.frame);
                }
                if has_pattern {
                    let tile_props = uniforms.tile_props(&draw.mesh, res);
                    out.main().push_at(&draw.mesh, tile_id, &projection, frame_draw, (uniforms.drawable, tile_props));
                } else {
                    out.main().push_at(&draw.mesh, tile_id, &projection, frame_draw, uniforms.drawable);
                }
            }
            if !in_drape && let Some(shadow) = shadow {
                let caster_proj = shadow.caster_projection(&tile_id.to_unwrapped(), uniforms.transform);
                for caster in &cached.shadow_casters {
                    if let Some(atlases) = &caster.atlases {
                        atlases.bind(&caster.mesh, res, cx.frame);
                    }
                    let caster_draw = Draw {
                        order: caster.mesh.seq(),
                        opaque: true,
                        depth: Depth::Volume { mask: DepthMaskType::ReadWrite },
                        clip: false,
                    };
                    if has_pattern {
                        let tile_props = uniforms.tile_props(&caster.mesh, res);
                        out.shadow().push_at(
                            &caster.mesh,
                            tile_id,
                            &caster_proj,
                            caster_draw,
                            (uniforms.drawable, tile_props),
                        );
                    } else {
                        out.shadow().push_at(&caster.mesh, tile_id, &caster_proj, caster_draw, uniforms.drawable);
                    }
                    cast_shadow = true;
                }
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
                let geometry = GroundGeometry { corners, strip, projection_variant };
                cached.ground = geometry.draws(res, target, render_data, binders, &layer.paint);
            }
            let Some(ground) = &cached.ground else { continue };
            let projection = uniforms.projection_zero;
            let into_target = Draw { depth: Depth::Off, ..Draw::DEFAULT };
            out.target(target).push_at(&ground.occluded, tile_id, &projection, into_target, uniforms.drawable);
            occluded = true;
            // The quads lie in the ground's plane, as the roof of an
            // extrusion without a height does: nearer by the setback, they
            // draw over it as over the ground. A drape has that plane alone.
            let setback = if in_drape { 0.0 } else { -DEPTH_PASS_SETBACK };
            let projection = uniforms.projection(setback, cx.frame);
            let onto_frame = Draw {
                order: (GROUND_OCCLUSION_PRIORITY << 56) + ground.resolve.seq(),
                opaque: false,
                depth: Depth::Volume { mask: DepthMaskType::ReadOnly },
                clip: true,
            };
            out.main().push_at(&ground.resolve, tile_id, &projection, onto_frame, uniforms.drawable);
        }

        let (light, state) = (cx.frame.light, cx.frame.view);
        // The composite has the opacity every extrusion shares, so the
        // draws into it leave it out.
        let opacity = if composite.is_some() { 1.0 } else { opacity };
        let props = Self::props(layer, light, state, opacity, shadow);
        out.main().composite(composite).block(&props);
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
        values: &LayerValues<FillExtrusion>,
        region: &QueryRegion<'_>,
        feature: &dyn mln_style::feature::GeometryTileFeature,
        geometry: &mln_style::feature::GeometryCollection,
        feature_state: &mln_style::feature::FeatureState,
    ) -> Hit {
        let evaluated = &values.evaluated.paint;
        let context = mln_style::expression::EvaluationContext::with_zoom_feature_state(
            region.view.zoom(),
            Some(feature),
            Some(feature_state),
        );
        let base = f64::from(evaluated.fill_extrusion_base.evaluate(&context));
        let height = f64::from(evaluated.fill_extrusion_height.evaluate(&context)).max(base);
        let roof_height = f64::from(evaluated.fill_extrusion_roof_height.evaluate(&context));
        let mut offset = glam::Vec2::from(*evaluated.fill_extrusion_translate.uniform()) * region.pixels_to_tile_units;
        if *evaluated.fill_extrusion_translate_anchor.uniform() == TranslateAnchorType::Viewport {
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
        let layout = &values.style.layout;
        let shape = match &layout.fill_extrusion_roof_shape {
            PropertyValue::Undefined => FillExtrusionRoofShapeType::Flat,
            PropertyValue::Constant(shape) => *shape,
            PropertyValue::Expression(shape) => shape.evaluate(&layout_context, FillExtrusionRoofShapeType::Flat),
        };
        let direction = match &layout.fill_extrusion_roof_direction {
            PropertyValue::Undefined => NO_NUMBER,
            PropertyValue::Constant(direction) => *direction,
            PropertyValue::Expression(direction) => direction.evaluate(&layout_context, NO_NUMBER),
        };
        let orientation = match &layout.fill_extrusion_roof_orientation {
            PropertyValue::Undefined => FillExtrusionRoofOrientationType::Along,
            PropertyValue::Constant(orientation) => *orientation,
            PropertyValue::Expression(orientation) => {
                orientation.evaluate(&layout_context, FillExtrusionRoofOrientationType::Along)
            }
        };
        let roof = RoofStyle { shape, direction, orientation, world: region.view.world() };
        let whole = roof.footprints(feature);
        let geometry = whole.as_deref().unwrap_or(geometry);
        super::query::hit(region, geometry, &super::query::Extrusion { base, height, roof, roof_height, offset })
    }
}

/// What building the draws of a tile reads of the layer.
struct TileBuilder<'a> {
    projection_variant: ProjectionVariant,
    /// How the walls draw.
    walls: Walls,
    /// The static quad, and the indexes the walls draw.
    static_vertices: &'a VertexBuffer,
    static_indices: &'a IndexBuffer,
    has_pattern: bool,
    /// Whether the layer draws into depth before it draws in color.
    depth_pass: bool,
    /// Whether the layer draws into its composite, where the nearest
    /// surface's color replaces the others rather than blends over them.
    composites: bool,
    /// Whether the layer is opaque ([`opaque`]), which neither draws into
    /// depth first nor composites.
    opaque: bool,
    /// What the layer's ambient occlusion darkens.
    occludes: Occludes,
    /// The frame's shadow map when shadows are active.
    shadow_map: Option<&'a Texture>,
}

impl TileBuilder<'_> {
    /// The draws of `tile`'s `bucket`, laid out with the layer's `evaluated`
    /// values: of its roofs, then of its walls, each into depth, where the
    /// layer draws it, then in color.
    fn build(
        &self,
        res: &mut Resources<'_>,
        tile_bucket: TileData<'_, RenderFillExtrusionLayer>,
        binders: &FillExtrusionBinders,
        evaluated: &FillExtrusionPaintProperties<PossiblyEvaluated>,
    ) -> ExtrusionTile {
        let (bucket, geometry) = (tile_bucket.bucket, tile_bucket.geometry());
        let (Some(vertices), Some(triangles)) =
            (bucket_vertices(geometry, &bucket.vertices), bucket_indexes(geometry, &bucket.triangles))
        else {
            return ExtrusionTile {
                draws: Vec::new(),
                shadow_casters: Vec::new(),
                has_shadows: self.shadow_map.is_some(),
                shadow_map_id: self.shadow_map.map(Texture::id),
                opaque: self.opaque,
                walls: self.walls,
                read: PaintRead { has_pattern: self.has_pattern, pitched: false },
                paint_layout: 0,
                heights: GroundHeights::default(),
                quad_heights: GroundHeights::default(),
                occludes: self.occludes,
                stands: self.projection_variant.stands(),
                ground: None,
            };
        };
        let vertex_count = bucket.vertices.len();
        // A wall from each vertex to the next, but from the last, which
        // ends a ring.
        let walls = vertex_count.saturating_sub(1);
        // The walls' own quads, which the bucket's upload made of its
        // vertices and paint values before those moved to the vectors the
        // roofs draw.
        let quads = (self.walls == Walls::Quads).then(|| {
            let vertices = derived_vertices(geometry, &bucket.vertices);
            (vertices, wall_paint(res, geometry, binders, walls))
        });
        // Where each vertex is on its roof, in a bucket with roofs that
        // aren't flat: the roofs read it per vertex, the walls per instance,
        // or per vertex of their own quads.
        let roofs = bucket.has_pitched_roofs().then(|| bucket_vertices(geometry, &bucket.roofs)).flatten();
        let pitched = roofs.is_some();
        let wall_roofs = match &roofs {
            Some(_) if self.walls == Walls::Quads => derived_vertices(geometry, &bucket.roofs),
            roofs => roofs.clone(),
        };
        let wall_roofs = wall_roofs.as_ref().map(VertexBinding::of::<FillExtrusionRoofVertex>);

        // The roofs read the paint values per vertex, the instanced walls per
        // instance and the pulled walls by vertex index, from the same
        // buffer.
        let paint_attributes = binders.bind_paint(res, geometry, evaluated);
        let paint = paint_attributes.buffer();
        let read = PaintRead { has_pattern: self.has_pattern, pitched };
        let roof_paint = paint_attributes.vertices.as_ref().map(|paint| read.attributes(paint, true));
        let paint_binding = paint_attributes.vertices.as_ref().map(|paint| read.attributes(paint, false));
        let mut wall_vertices: Vec<VertexBinding> = Vec::new();
        let mut paint_layout = 0;
        let (wall_instances, wall_vertex_count, wall_ranges) = if let Some((quad_vertices, quad_paint)) = &quads {
            wall_vertices.extend(paint_binding.iter().map(|paint| read_quad_paint(paint, quad_paint.as_ref())));
            if let Some(quad_vertices) = quad_vertices {
                wall_vertices.extend(read_wall_quads(quad_vertices));
            }
            wall_vertices.extend(wall_roofs);
            (None, 4 * walls, quads_ranges(walls))
        } else if self.walls == Walls::Pulled {
            // The walls have no attributes: these say which properties the
            // shader reads from the paint values, and where.
            paint_layout = self::paint_layout(paint_binding.as_ref());
            (None, 4 * walls, pulled_quads_ranges(walls))
        } else {
            let (corners, outline) = read_wall_instances(self.static_vertices, &vertices);
            wall_vertices.push(corners);
            let instances: Vec<VertexBinding> =
                paint_binding.iter().cloned().chain(outline).chain(wall_roofs).collect();
            let ranges = vec![crate::layers::fill_extrusion::fill_extrusion_segment(walls).range()];
            (Some(instances), self.static_vertices.count(), ranges)
        };

        // A pattern draws over the color, and a bucket laid out for a color
        // by elevation draws the layer's one color once it has one.
        let by_elevation = !self.has_pattern && !paint_attributes.uniforms.contains("color");
        let elevation_colors = binders.fill_extrusion_color.elevation().filter(|_| by_elevation);
        let has_shadows = self.shadow_map.is_some();
        let shaders = ExtrusionShaders {
            has_pattern: self.has_pattern,
            walls: self.walls,
            pitched,
            by_elevation: elevation_colors.is_some(),
            wall_occlusion: self.occludes.walls,
            shadows: has_shadows,
            projection: self.projection_variant,
        };
        let (shader, wall_shader) = shaders.keys(res, paint_attributes.uniforms);
        let (depth_shader, depth_wall_shader) = if has_shadows || elevation_colors.is_some() {
            // The pulled walls index the same height records in every pass.
            let wall_occlusion =
                shaders.wall_occlusion && self.walls == Walls::Pulled && self.projection_variant.stands();
            ExtrusionShaders { shadows: false, wall_occlusion, by_elevation: false, ..shaders }
                .keys(res, paint_attributes.uniforms)
        } else {
            (shader.clone(), wall_shader.clone())
        };
        let elevation_colors = elevation_colors.map(|colors| colors.texture(res));
        let color = Some(extrusion_color_mode(self.composites || self.opaque));

        let roof_vertices: Vec<VertexBinding> = roof_paint
            .into_iter()
            .chain([VertexBinding::of::<FillExtrusionLayoutVertex>(&vertices)])
            .chain(roofs.as_ref().map(VertexBinding::of::<FillExtrusionRoofVertex>))
            .collect();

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
        // A tile with one vertex has no wall.
        let walls_geometry = SharedGeometry {
            vertices: &wall_vertices,
            instances: wall_instances.as_deref(),
            vertex_count: wall_vertex_count,
            mode: if self.walls == Walls::Instanced { DrawMode::TriangleStrip() } else { DrawMode::Triangles() },
            indexes: self.static_indices,
            ranges: &wall_ranges,
        };
        if walls > 0 && wall_vertex_count > 0 {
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
        if self.walls == Walls::Pulled {
            for draw in draws.iter_mut().chain(shadow_casters.iter_mut()).filter(|draw| draw.walls) {
                draw.mesh.read_as_storage(res, WALL_VERTICES_ID, Some(vertices.clone()));
                draw.mesh.read_as_storage(res, WALL_PAINT_ID, paint.cloned());
            }
        }

        ExtrusionTile {
            draws,
            shadow_casters,
            has_shadows,
            shadow_map_id: self.shadow_map.map(Texture::id),
            opaque: self.opaque,
            walls: self.walls,
            read,
            paint_layout,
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
        evaluated: &FillExtrusionPaintProperties<PossiblyEvaluated>,
    ) -> Option<GroundOcclusion> {
        let (bucket, geometry) = (tile_bucket.bucket, tile_bucket.geometry());
        let walls = bucket.vertices.len().saturating_sub(1);
        let vertices = bucket_vertices(geometry, &bucket.vertices).filter(|_| walls > 0)?;
        let paint = binders.bind_paint(res, geometry, evaluated);
        let (corners, outline) = read_wall_instances(self.corners, &vertices);
        let instances: Vec<VertexBinding> = paint.vertices.into_iter().chain(outline).collect();
        let (occluded, resolve) = ground_occlusion_keys(res, paint.uniforms, self.projection_variant);
        let mut mesh = |shader: ShaderKey, color_mode: ColorMode, textures: Textures| {
            res.mesh(MeshDesc {
                shader,
                color_mode,
                cull_face_mode: CullFaceMode::disabled(),
                mode: DrawMode::TriangleStrip(),
                vertices: vec![corners.clone()],
                vertex_count: self.corners.count(),
                instances: Some(instances.clone()),
                indexes: self.strip.clone(),
                ranges: vec![crate::layers::fill_extrusion::fill_extrusion_segment(walls).range()],
                textures,
            })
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

/// The paint values of the walls' own quads, which the bucket's upload made
/// of its paint values before those moved to the vectors the roofs draw,
/// unless feature state rewrites them.
fn wall_paint(
    res: &mut Resources<'_>,
    geometry: &BucketGeometry,
    binders: &FillExtrusionBinders,
    walls: usize,
) -> Option<VertexBuffer> {
    let buffer = &binders.interleaved_vertex_buffer;
    if binders.depends_on_feature_state() {
        let paint = wall_quad_paint(&buffer.shared_vertex_vector.data(), buffer.stride, walls);
        Some(res.vertices(&paint))
    } else {
        derived_vertices(geometry, &buffer.shared_vertex_vector)
    }
}

impl ExtrusionTile {
    /// Points the tile's draws at the paint values of its bucket's `binders`
    /// that feature state rewrote.
    fn refresh_paint(
        &mut self,
        res: &mut Resources<'_>,
        tile_bucket: TileData<'_, RenderFillExtrusionLayer>,
        binders: &FillExtrusionBinders,
        evaluated: &FillExtrusionPaintProperties<PossiblyEvaluated>,
    ) {
        let walls = self.walls;
        let geometry = tile_bucket.geometry();
        let wall_count = tile_bucket.bucket.vertices.len().saturating_sub(1);
        let quad_paint = (walls == Walls::Quads).then(|| wall_paint(res, geometry, binders, wall_count)).flatten();
        let paint_attributes = binders.bind_paint(res, geometry, evaluated);
        let paint = paint_attributes.buffer().cloned();
        let paint_binding = paint_attributes.vertices;
        let wall_binding = paint_binding.as_ref().map(|paint| self.read.attributes(paint, false));
        let roof_binding = paint_binding.as_ref().map(|paint| self.read.attributes(paint, true));
        for draw in self.draws.iter().chain(self.shadow_casters.iter()) {
            if let Some(binding) = if draw.walls { &wall_binding } else { &roof_binding } {
                let quad_paint = quad_paint.as_ref().filter(|_| draw.walls);
                draw.mesh.set_paint(res, &read_quad_paint(binding, quad_paint));
            }
            if walls == Walls::Pulled && draw.walls {
                self.paint_layout = paint_layout(wall_binding.as_ref());
                draw.mesh.read_as_storage(res, WALL_PAINT_ID, paint.clone());
            }
        }
        if let (Some(ground), Some(binding)) = (&self.ground, &paint_binding) {
            ground.occluded.set_paint(res, binding);
            ground.resolve.set_paint(res, binding);
        }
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
    #[expect(clippy::too_many_arguments, reason = "precomputes tile-level UBOs once per tile")]
    fn new(
        layer: &EvaluatedLayer<FillExtrusion>,
        tile_id: OverscaledTileID,
        tile_bucket: TileData<'_, RenderFillExtrusionLayer>,
        binders: &FillExtrusionBinders,
        paint_layout: u32,
        ground_occlusion: Option<(f32, [f32; 2])>,
        has_pattern: bool,
        receives_shadow: bool,
        frame: &LayerFrame<'_>,
    ) -> Self {
        let (ground_occlusion_intensity, ground_occlusion_radius) = ground_occlusion.unwrap_or_default();
        let evaluated = &layer.paint;
        let state = frame.view;
        let zoom = state.zoom() as f32;
        let unwrapped = tile_id.to_unwrapped();
        // The near-clipped projection keeps the depth buffer's precision for
        // the extrusions, but over terrain they test the frame's depth of the
        // ground, which the surface's projection draws, and the frame reports
        // that projection (`frame_projection::compute`).
        let transform = TileTransform {
            translate: *evaluated.fill_extrusion_translate.uniform(),
            anchor: *evaluated.fill_extrusion_translate_anchor.uniform(),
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
        let units_per_meter = tile_bucket.bucket.units_per_meter as f32;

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
            paint_layout,
            ground_occlusion_intensity,
            ground_occlusion_radius,
            shadow_flat: shadow_tile.flat,
            shadow_globe: [shadow_tile.globe[0], shadow_tile.globe[1], shadow_tile.globe[2], units_per_meter],
        };

        let (pattern_from, pattern_to, pixel_ratio_from, pixel_ratio_to) = if has_pattern {
            let pattern = evaluated.fill_extrusion_pattern.faded();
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
        let texture_size = mesh.texture(res, IMAGE_SLOT).map(|texture| res.texture_size(texture)).unwrap_or_default();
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
        layer: &EvaluatedLayer<FillExtrusion>,
        projection_variant: ProjectionVariant,
        has_pattern: bool,
        composites: bool,
        occludes: Occludes,
        shadow_map: Option<&Texture>,
    ) -> ExtrusionTile {
        let walls = Walls::of(res, has_pattern, render_data.bucket.has_pitched_roofs());
        let static_vertices = &*self
            .static_data_vertices
            .get_or_insert_with(|| res.vertices(&crate::layers::fill_extrusion::fill_extrusion_vertices()));
        let static_indices = if walls == Walls::Instanced {
            &*self
                .strip_indices
                .get_or_insert_with(|| res.indexes(&crate::layers::fill_extrusion::fill_extrusion_strip_indices()))
        } else {
            &*self.wall_indices.get_or_insert_with(|| res.quad_indexes())
        };
        let builder = TileBuilder {
            projection_variant,
            walls,
            static_vertices,
            static_indices,
            has_pattern,
            // The layer draws into depth before it draws in color where it
            // is translucent or has a pattern, unless it composites.
            depth_pass: !composites && (translucent(layer) || has_pattern),
            composites,
            opaque: opaque(layer, has_pattern),
            occludes,
            shadow_map,
        };
        builder.build(res, render_data, binders, &layer.paint)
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
        layer: &EvaluatedLayer<FillExtrusion>,
        light: &EvaluatedLight,
        state: &View,
        opacity: f32,
        shadow: Option<&FrameShadow>,
    ) -> FillExtrusionPropsUBO {
        let evaluated = &layer.paint;
        let crossfade = layer.crossfade;
        let occlusion = Occlusion::of(layer);
        // The one color of every roof, where the layer has one.
        let roof_color = evaluated.fill_extrusion_roof_color.constant().filter(|color| *color != Color::NONE);
        let frame_rx = shadow.map_or_default(FrameShadow::frame_receiver);
        FillExtrusionPropsUBO {
            color: evaluated
                .fill_extrusion_color
                .constant_or(&FillExtrusionPaintProperties::default_fill_extrusion_color())
                .to_premultiplied(),
            roof_color: roof_color.map_or([-1.0; 4], Color::to_premultiplied),
            roof_height: evaluated
                .fill_extrusion_roof_height
                .constant_or(&FillExtrusionPaintProperties::default_fill_extrusion_roof_height()),
            ambient_light: light.ambient().map_or([0.0; 4], |(color, intensity)| {
                let [r, g, b, _] = color.to_premultiplied();
                [r * intensity, g * intensity, b * intensity, 1.0]
            }),
            light_color: FillExtrusionBucket::light_color(light),
            wall_occlusion_intensity: occlusion.wall_intensity,
            light_position: light_position(light, state),
            base: evaluated
                .fill_extrusion_base
                .constant_or(&FillExtrusionPaintProperties::default_fill_extrusion_base()),
            height: evaluated
                .fill_extrusion_height
                .constant_or(&FillExtrusionPaintProperties::default_fill_extrusion_height()),
            light_intensity: FillExtrusionBucket::light_intensity(light),
            vertical_gradient: if *evaluated.fill_extrusion_vertical_gradient.uniform() { 1.0 } else { 0.0 },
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

#[cfg(test)]
mod tests {
    use mln_engine::draw::{VertexAttribute, VertexBinding};
    use mln_gfx::AttributeDataType::{Float, Float4};

    use super::paint_layout;
    use crate::layers::test_support::with_resources;

    // The pulled walls' shader finds a vertex's paint values where the paint
    // attributes read them.
    #[test]
    fn the_paint_layout_of_pulled_walls_is_the_paint_attributes() {
        with_resources(|res| {
            assert_eq!(paint_layout(None), 0, "every property a uniform");

            // A vertex's base, its color's four floats, its height, then its
            // opacity.
            let paint = res.vertices(&[[0f32; 7]]);
            let attributes = [("base", Float, 0), ("color", Float4, 4), ("height", Float, 20), ("opacity", Float, 24)]
                .map(|(name, format, offset)| VertexAttribute { name, format, offset });
            // Seven words a vertex, six bits each: the base at 0, the height at
            // 5, the color at 1, the opacity at 6.
            let layout = 7 | 5 << 12 | 1 << 18 | 6 << 24;
            assert_eq!(paint_layout(Some(&VertexBinding::new(&paint, 28, attributes.to_vec()))), layout);
        });
    }
}
