use mln_engine::draw::projection::{TileTransform, tile_projection_ubo};
use mln_engine::draw::{
    Composite, Depth, Draw, DrawRange, Draws, Group, IndexBuffer, LayerFrame, Mesh, MeshDesc, Pass, Resources,
    SubLayer, Uniforms, VertexAttribute, VertexBinding,
};
use mln_engine::layer::{
    EvaluateCx, EvaluatedLayer, Evaluation, Features, FrameTile, Hit, Layer, LayerValues, OnTerrain, PrepareCx,
    QueryRegion, ShadersCx, TileCx, TileData, bucket_indexes, bucket_vertices, derived_vertices,
};
use mln_engine::tile::{OverscaledTileID, UnwrappedTileID};
use mln_gfx::gpu::{Caps, ShaderKey};
use mln_gfx::projection_variant::ProjectionVariant;
use mln_gfx::shaders::bindings::{TextureSlot, VerticesBinding};
use mln_gfx::shaders::layer_ubo::ProjectionUBO;
use mln_gfx::shaders::program::Program;
use mln_gfx::{AttributeDataType, ColorMode, CullFaceMode, DepthMaskType, DrawMode};
use mln_style::color::Color;
use mln_style::expression::Dependency;
use mln_style::layers::Fill;
use mln_style::layers::fill_layer::rounds_corners;
use mln_style::layers::fill_layer_properties::FillPaintProperties;
use mln_style::property::stage::PossiblyEvaluated;
use mln_style::types::TranslateAnchorType;

use crate::layers::atlas_binding::AtlasBinding;
use crate::layers::fill::bucket::{FillBinders, FillLayoutVertex};
use crate::layers::fill::corners::FillArcVertex;
use crate::layers::fill::programs;
use crate::layers::fill::ubo::{
    FillDrawableUBO, FillEvaluatedPropsUBO, FillOutlineDrawableUBO, FillPatternDrawableUBO, FillPatternTilePropsUBO,
};
use crate::layers::pattern::pattern_pixel_coord;
use crate::layers::pattern_layout::{FillLayoutSpec, PatternLayout};
use crate::layers::quads::{positions, pulled_quads_ranges};
use crate::layers::segments::SegmentBase;
use crate::layers::shader_tile_clip;

/// The ids of the buffers that the draws bind.
const OUTLINE_VERTICES_ID: VerticesBinding = programs::FILL_OUTLINE_PULLED.vertices_binding("outlineVertices");
const OUTLINE_ENDS_ID: VerticesBinding = programs::FILL_OUTLINE_PULLED.vertices_binding("outlineEnds");
const OUTLINE_PAINT_ID: VerticesBinding = programs::FILL_OUTLINE_PULLED.vertices_binding("outlinePaint");

/// The slots of the programs' textures that the draws bind.
const IMAGE_SLOT: TextureSlot = programs::FILL_PATTERN.texture_slot("image");

/// The outlines' line width, which the style spec doesn't give. The render
/// tests' expected images have outlines of 1 px and of 2 px; the outline
/// shaders fade the pixels on both sides of a fill's edge by their distance
/// from it, which a 2 px line covers. A device that
/// draws no lines this wide draws each segment of an outline as an instance
/// of a quad, which the instanced outline shaders lay over the pixels such a
/// line covers. One that rasterizes on the CPU, where an instance costs about
/// as much as a draw, draws its 1 px lines instead.
///
/// A device that binds vertex buffers for shaders to read as storage buffers
/// draws the quads without instances, four vertices a segment without
/// attributes: the shader reads the segment's ends and paint values from the
/// buffers the instances would, by the vertex's index. A layer with a
/// pattern, and a bucket whose fills round their corners, draw instances
/// there too.
const LINE_WIDTH: f32 = 2.0;

/// Whether the layer draws the outlines as quads, which read the buckets'
/// outline ends, rather than as lines (`LINE_WIDTH`).
pub(crate) fn draws_outline_quads(caps: &Caps) -> bool {
    caps.max_line_width < LINE_WIDTH && !caps.cpu_rasterizer
}

/// How a layer's outlines draw.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Outlines {
    /// The bucket's lines.
    Lines,
    /// Instances of a quad, one per bucket vertex.
    Instanced,
    /// Quads without attributes, whose shader reads the bucket's vertices,
    /// their outline ends and paint values by vertex index.
    Pulled,
}

impl Outlines {
    /// How the outlines of a layer draw on `res`'s device, with a `pattern`
    /// or not, of a bucket whose fills round their corners or not.
    fn of(res: &Resources<'_>, pattern: bool, rounds_corners: bool) -> Outlines {
        if !draws_outline_quads(res.caps()) {
            Outlines::Lines
        } else if res.caps().binds_vertex_buffers && !pattern && !rounds_corners {
            Outlines::Pulled
        } else {
            Outlines::Instanced
        }
    }
}

/// The programs of a layer's fills and outlines, with a `pattern` or not,
/// whose outlines draw as `outlines` say.
fn fill_programs(pattern: bool, outlines: Outlines) -> (&'static Program, &'static Program) {
    match (pattern, outlines) {
        (false, Outlines::Lines) => (&programs::FILL, &programs::FILL_OUTLINE),
        (false, Outlines::Instanced) => (&programs::FILL, &programs::FILL_OUTLINE_INSTANCED),
        (false, Outlines::Pulled) => (&programs::FILL, &programs::FILL_OUTLINE_PULLED),
        (true, Outlines::Lines) => (&programs::FILL_PATTERN, &programs::FILL_OUTLINE_PATTERN),
        (true, Outlines::Instanced | Outlines::Pulled) => {
            (&programs::FILL_PATTERN, &programs::FILL_OUTLINE_PATTERN_INSTANCED)
        }
    }
}

/// `uniforms`, the paint properties the draws read from uniforms, with the
/// arcs where the bucket doesn't round the corners: the variant that reads
/// them "from their uniforms" binds none, and leaves the vertices where
/// they are.
fn corner_uniforms(mut uniforms: Uniforms, rounds_corners: bool) -> Uniforms {
    if !rounds_corners {
        for arcs in ["arc", "outline_pos_arc", "outline_end_arc"] {
            uniforms.insert(arcs);
        }
    }
    uniforms
}

/// The key of the fills' shader of `program`, which reads `uniforms`, in
/// `projection`.
fn fill_key(
    res: &mut Resources<'_>,
    program: &'static Program,
    uniforms: Uniforms,
    projection: ProjectionVariant,
) -> ShaderKey {
    let key = res.shader_key(program, uniforms, projection);
    if shader_tile_clip(res.caps(), projection) { key.with_define(programs::TILE_CLIP) } else { key }
}

/// The key of the outlines' shader of `program`, as [`fill_key`] makes the
/// fills': outlines that draw as `lines` clip against the stencil.
fn outline_key(
    res: &mut Resources<'_>,
    program: &'static Program,
    uniforms: Uniforms,
    projection: ProjectionVariant,
    lines: bool,
) -> ShaderKey {
    if lines { res.shader_key(program, uniforms, projection) } else { fill_key(res, program, uniforms, projection) }
}

/// Where the shader of the pulled outlines finds a vertex's paint values in
/// the vertices that `paint`, the paint attributes, reads
/// (`FillOutlineDrawableUBO::paint_layout`).
pub(crate) fn outline_paint_layout(paint: Option<&VertexBinding>) -> u32 {
    let (color, opacity) = ("outline_color", "opacity");
    let attribute = |name: &str| {
        let paint = paint?;
        paint.attribute(name)
    };
    let words = |bytes: u32| (bytes / 4) & 0xff;
    let offset = |name: &str| attribute(name).map_or(0, |attribute| words(attribute.offset));
    let reads = [color, opacity].into_iter().any(|name| attribute(name).is_some());
    let stride = paint.filter(|_| reads).map_or(0, |paint| words(paint.stride));
    stride | offset(color) << 8 | offset(opacity) << 16
}

/// The attributes of an instanced outline's ends, which read the bucket's
/// vertices and outline ends.
const OUTLINE_POS: &[VertexAttribute] =
    &[VertexAttribute { name: "outline_pos", format: AttributeDataType::Short2, offset: 0 }];
const OUTLINE_END: &[VertexAttribute] =
    &[VertexAttribute { name: "outline_end", format: AttributeDataType::Short2, offset: 0 }];

/// The attributes of how an instanced outline's ends move with the corner
/// distance, which read the bucket's arcs.
const OUTLINE_POS_ARC: &[VertexAttribute] =
    &[VertexAttribute { name: "outline_pos_arc", format: AttributeDataType::Short4, offset: 0 }];
const OUTLINE_END_ARC: &[VertexAttribute] =
    &[VertexAttribute { name: "outline_end_arc", format: AttributeDataType::Short4, offset: 0 }];

/// Whether a fill of `paint`, with a `pattern` or not, covers what is under
/// it: one opaque color, drawn straight onto the frame rather than through
/// a layer composite, which a layer draws only in the translucent pass.
fn fills_opaque(pattern: bool, paint: &FillPaintProperties<PossiblyEvaluated>) -> bool {
    !pattern
        && paint.fill_color.constant_or(&Color::default()).alpha() >= 1.0
        && paint.fill_opacity.constant_or(&0.0) >= 1.0
        && Composite::of(*paint.fill_layer_opacity.uniform(), *paint.fill_layer_blend.uniform()).is_none()
}

/// How a fill blends: an opaque one replaces what is under it, which its
/// shaders' alpha of 1 makes the same as blending it.
fn fill_color_mode(opaque: bool) -> ColorMode {
    if opaque { ColorMode::unblended() } else { ColorMode::alpha_blended() }
}

/// A draw the layer keeps of a tile.
struct FillDraw {
    mesh: Mesh,
    /// The sub-layer of the layer's depth the draw is at.
    sub_layer: SubLayer,
    depth: DepthMaskType,
    /// Of a pulled outline, where its shader finds a vertex's paint values
    /// (`FillOutlineDrawableUBO::paint_layout`).
    paint_layout: Option<u32>,
    /// Gives the mesh its pattern's atlas before each frame draws it.
    atlases: Option<AtlasBinding>,
}

impl FillDraw {
    /// A draw of `geometry` with `shader` and `color_mode`, without culling,
    /// which binds the textures of `atlases` before each frame draws it.
    fn new(
        res: &mut Resources<'_>,
        shader: ShaderKey,
        color_mode: ColorMode,
        sub_layer: SubLayer,
        depth: DepthMaskType,
        geometry: FillGeometry,
        atlases: Option<&AtlasBinding>,
    ) -> FillDraw {
        let textures = atlases.map(|atlases| atlases.textures(&shader)).unwrap_or_default();
        let FillGeometry { vertices, vertex_count, instances, mode, indexes, ranges } = geometry;
        let mesh = res.mesh(MeshDesc {
            shader,
            color_mode,
            cull_face_mode: CullFaceMode::disabled(),
            mode,
            vertices,
            // With no ranges, it draws nothing and has no vertices.
            vertex_count: if ranges.is_empty() { 0 } else { vertex_count },
            instances,
            indexes,
            ranges,
            textures,
        });
        FillDraw { mesh, sub_layer, depth, paint_layout: None, atlases: atlases.cloned() }
    }
}

/// What a draw draws: `vertex_count` vertices that `vertices` read, of each
/// instance that `instances` read, and the `ranges` of `indexes`, drawn as
/// `mode`.
struct FillGeometry {
    vertices: Vec<VertexBinding>,
    vertex_count: usize,
    instances: Option<Vec<VertexBinding>>,
    mode: DrawMode,
    indexes: IndexBuffer,
    ranges: Vec<DrawRange>,
}

/// What the layer keeps of a tile: its fill and its outline, as they were
/// built for the tile's bucket.
pub(crate) struct FillTile {
    /// Whether the draws fill with the layer's pattern.
    pattern: bool,
    /// Whether the cached fill mesh reads `color` and `opacity` from the
    /// frame's uniforms rather than per-vertex attributes.
    uniform_paint: bool,
    /// Whether the fill draws opaque ([`fills_opaque`]): unblended and
    /// writing depth, in the opaque pass where its layer draws there.
    /// [`set_opaque`](Self::set_opaque) changes it as the layer's values
    /// do.
    opaque: bool,
    /// Whether the outline uses rasterized `DrawMode::Lines` primitives (e.g.
    /// CPU WebGPU adapters), which keep stencil clipping because the shader
    /// only knows the centerline rather than the rasterized pixel offset.
    hardware_line_outline: bool,
    /// The fill of the bucket's triangles, if it has any.
    fill: Option<FillDraw>,
    /// The outline of the bucket's lines, if the layer outlines and the
    /// bucket has any.
    outline: Option<FillDraw>,
}

impl FillTile {
    /// Updates whether the fill draws opaque from the frame's `paint` values
    /// when its cached mesh reads `color` and `opacity` from uniforms.
    fn update_opaque(&mut self, res: &mut Resources<'_>, paint: &FillPaintProperties<PossiblyEvaluated>) {
        self.set_opaque(res, self.uniform_paint && fills_opaque(self.pattern, paint));
    }

    /// Makes the fill draw `opaque` or not from the next draw on: its mesh
    /// blends and its draw writes depth to match.
    fn set_opaque(&mut self, res: &mut Resources<'_>, opaque: bool) {
        if opaque == self.opaque {
            return;
        }
        self.opaque = opaque;
        if let Some(fill) = &mut self.fill {
            fill.mesh.set_color_mode(res, fill_color_mode(opaque));
            fill.depth = fill_depth(opaque);
        }
    }
}

/// The depth mask of a fill without a pattern: only an opaque one writes
/// depth.
fn fill_depth(opaque: bool) -> DepthMaskType {
    if opaque { DepthMaskType::ReadWrite } else { DepthMaskType::ReadOnly }
}

/// The blocks of a draw, of the program of a fill, an outline, or either
/// with a pattern.
enum FillBlocks {
    Fill(FillDrawableUBO),
    Outline(FillOutlineDrawableUBO),
    Pattern(FillPatternDrawableUBO, FillPatternTilePropsUBO),
}

impl FillBlocks {
    /// Pushes `draw` of `mesh` of the tile `tile`, with the blocks and
    /// `projection`, into `group`.
    fn push(self, group: &mut Group, mesh: &Mesh, tile: OverscaledTileID, projection: &ProjectionUBO, draw: Draw) {
        match self {
            FillBlocks::Fill(drawable) => group.push_at(mesh, tile, projection, draw, drawable),
            FillBlocks::Outline(drawable) => group.push_at(mesh, tile, projection, draw, drawable),
            FillBlocks::Pattern(drawable, tile_props) => {
                group.push_at(mesh, tile, projection, draw, (drawable, tile_props))
            }
        };
    }
}

/// The instanced outlines' quad: its vertices and indexes, which every
/// instanced outline reads.
struct OutlineQuad {
    vertex_count: usize,
    indexes: IndexBuffer,
    vertices: VertexBinding,
}

impl OutlineQuad {
    /// The quad, whose corners every instanced outline reads per vertex,
    /// made through `res`.
    fn new(res: &mut Resources<'_>) -> OutlineQuad {
        let vertices = res.vertices(&crate::layers::fill::fill_outline_vertices());
        let indexes = res.indexes(&crate::layers::fill::quad_strip_indices());
        OutlineQuad { vertex_count: vertices.count(), indexes, vertices: positions(&vertices) }
    }
}

/// What building the draws of a tile reads of the layer.
struct TileBuilder<'a> {
    /// The programs of the fills and the outlines, with or without a
    /// pattern.
    fill_program: &'static Program,
    outline_program: &'static Program,
    /// Whether the layer fills with a pattern.
    pattern: bool,
    /// Whether the layer's outline color is its fill color.
    outline_is_fill_color: bool,
    projection_variant: ProjectionVariant,
    /// The quad of the instanced outlines, where the layer draws them.
    outline_quad: Option<&'a OutlineQuad>,
    /// The triangles of the pulled outlines' quads
    /// ([`Resources::quad_indexes`]), where the layer draws them.
    pulled_indexes: Option<&'a IndexBuffer>,
    /// Whether the fills draw opaque ([`fills_opaque`]).
    opaque: bool,
}

impl TileBuilder<'_> {
    /// The draws of `tile`'s `bucket`, laid out with `evaluated`, if it has
    /// any to draw.
    fn build(
        &mut self,
        res: &mut Resources<'_>,
        tile_bucket: TileData<'_, RenderFillLayer>,
        binders: &FillBinders,
        evaluated: &FillPaintProperties<PossiblyEvaluated>,
    ) -> Option<FillTile> {
        let (bucket, geometry) = (tile_bucket.bucket, tile_bucket.geometry());
        let paint_attributes = binders.bind_paint(res, geometry, evaluated);
        let paint = paint_attributes.buffer().cloned();
        let uniforms = corner_uniforms(paint_attributes.uniforms, bucket.rounds_corners);

        let fill_vertex_count = bucket.vertices.len();
        let arcs = bucket.rounds_corners.then(|| bucket_vertices(geometry, &bucket.arcs)).flatten();
        let vertices: Vec<VertexBinding> = bucket_vertices(geometry, &bucket.vertices)
            .map(|vertices| VertexBinding::of::<FillLayoutVertex>(&vertices))
            .into_iter()
            .chain(arcs.as_ref().map(VertexBinding::of::<FillArcVertex>))
            .chain(paint_attributes.vertices.clone())
            .collect();

        // The outline draws in the fill color unless it has one of its own,
        // which a pattern doesn't default to.
        let do_outline = *evaluated.fill_antialias.uniform() && (!self.pattern || self.outline_is_fill_color);
        // The outlines fade at their edges, so they blend.
        let color_mode = ColorMode::alpha_blended();
        let hardware_line_outline = self.pulled_indexes.is_none() && self.outline_quad.is_none();
        let fill_shader = fill_key(res, self.fill_program, uniforms, self.projection_variant);
        let outline_shader = do_outline
            .then(|| outline_key(res, self.outline_program, uniforms, self.projection_variant, hardware_line_outline));

        let uniform_paint = uniforms.contains("color") && uniforms.contains("opacity");
        let opaque = self.opaque && uniform_paint;
        let (fill_depth, outline_sub_layer) = if self.pattern {
            (DepthMaskType::ReadWrite, SubLayer::L2)
        } else {
            (fill_depth(opaque), if self.outline_is_fill_color { SubLayer::L2 } else { SubLayer::L0 })
        };
        if fill_vertex_count == 0 {
            return None;
        }

        let atlases = Some(tile_bucket.atlas_textures()).filter(|atlases| self.pattern && atlases.icon().is_some());
        let atlases = atlases.map(|atlases| AtlasBinding::pattern(atlases, IMAGE_SLOT, true));

        let fill = (!bucket.triangles.is_empty()).then(|| bucket_indexes(geometry, &bucket.triangles)).flatten();
        let fill = fill.map(|indexes| {
            // The fill and a line outline read the same attributes.
            let fill_geometry = FillGeometry {
                vertices: vertices.clone(),
                vertex_count: fill_vertex_count,
                instances: None,
                mode: DrawMode::Triangles(),
                indexes,
                ranges: bucket.triangle_segments.iter().map(SegmentBase::range).collect(),
            };
            let fill_color_mode = fill_color_mode(opaque);
            FillDraw::new(res, fill_shader, fill_color_mode, SubLayer::L1, fill_depth, fill_geometry, atlases.as_ref())
        });

        // The bucket's lines, or a quad for each vertex, from it to its
        // outline end.
        let outline = outline_shader.filter(|_| !bucket.basic_line_segments.is_empty()).and_then(|shader| {
            if let Some(indexes) = self.pulled_indexes {
                let quad_geometry = FillGeometry {
                    vertices: Vec::new(),
                    vertex_count: 4 * fill_vertex_count,
                    instances: None,
                    mode: DrawMode::Triangles(),
                    indexes: indexes.clone(),
                    ranges: pulled_quads_ranges(fill_vertex_count),
                };
                let mut draw = FillDraw::new(
                    res,
                    shader,
                    color_mode,
                    outline_sub_layer,
                    DepthMaskType::ReadOnly,
                    quad_geometry,
                    atlases.as_ref(),
                );
                draw.mesh.read_as_storage(res, OUTLINE_VERTICES_ID, Some(bucket_vertices(geometry, &bucket.vertices)?));
                draw.mesh.read_as_storage(res, OUTLINE_ENDS_ID, Some(derived_vertices(geometry, &bucket.vertices)?));
                draw.mesh.read_as_storage(res, OUTLINE_PAINT_ID, paint.clone());
                draw.paint_layout = Some(outline_paint_layout(paint_attributes.vertices.as_ref()));
                Some(draw)
            } else if let Some(quad) = self.outline_quad {
                let stride = size_of::<FillLayoutVertex>() as u32;
                let mut instances: Vec<VertexBinding> = paint_attributes.vertices.clone().into_iter().collect();
                if let Some(vertices) = bucket_vertices(geometry, &bucket.vertices) {
                    instances.push(VertexBinding::new(&vertices, stride, OUTLINE_POS));
                }
                if let Some(ends) = derived_vertices(geometry, &bucket.vertices) {
                    instances.push(VertexBinding::new(&ends, stride, OUTLINE_END));
                }
                if bucket.rounds_corners {
                    let stride = size_of::<FillArcVertex>() as u32;
                    if let Some(arcs) = bucket_vertices(geometry, &bucket.arcs) {
                        instances.push(VertexBinding::new(&arcs, stride, OUTLINE_POS_ARC));
                    }
                    if let Some(end_arcs) = derived_vertices(geometry, &bucket.arcs) {
                        instances.push(VertexBinding::new(&end_arcs, stride, OUTLINE_END_ARC));
                    }
                }
                let quad_geometry = FillGeometry {
                    vertices: vec![quad.vertices.clone()],
                    vertex_count: quad.vertex_count,
                    instances: Some(instances),
                    mode: DrawMode::TriangleStrip(),
                    indexes: quad.indexes.clone(),
                    ranges: vec![crate::layers::fill::fill_outline_segment(fill_vertex_count).range()],
                };
                Some(FillDraw::new(
                    res,
                    shader,
                    color_mode,
                    outline_sub_layer,
                    DepthMaskType::ReadOnly,
                    quad_geometry,
                    atlases.as_ref(),
                ))
            } else {
                let line_geometry = FillGeometry {
                    vertices: vertices.clone(),
                    vertex_count: fill_vertex_count,
                    instances: None,
                    mode: DrawMode::Lines(LINE_WIDTH),
                    indexes: bucket_indexes(geometry, &bucket.basic_lines)?,
                    ranges: bucket.basic_line_segments.iter().map(SegmentBase::range).collect(),
                };
                Some(FillDraw::new(
                    res,
                    shader,
                    color_mode,
                    outline_sub_layer,
                    DepthMaskType::ReadOnly,
                    line_geometry,
                    atlases.as_ref(),
                ))
            }
        });

        (fill.is_some() || outline.is_some()).then_some(FillTile {
            pattern: self.pattern,
            uniform_paint,
            opaque,
            hardware_line_outline,
            fill,
            outline,
        })
    }
}

pub(crate) struct RenderFillLayer {
    /// The instanced outlines' quad (`crate::layers::fill::fill_outline_vertices`),
    /// from the first tile the layer builds them for.
    outline_quad: Option<OutlineQuad>,
    /// The triangles of the pulled outlines' quads
    /// ([`Resources::quad_indexes`]), from the first tile the layer builds
    /// them for.
    pulled_indexes: Option<IndexBuffer>,
}

/// Uniform data computed once per tile and shared across its fill and outline
/// draws.
struct FillTileUniforms<'t> {
    projection: ProjectionUBO,
    zoom: f32,
    corner_distance: f32,
    opacity_t: f32,
    binders: &'t FillBinders,
    pattern: Option<(FillPatternDrawableUBO, FillPatternTilePropsUBO)>,
}

impl<'t> FillTileUniforms<'t> {
    /// Computes the per-tile projection, corner distance, and (for pattern
    /// layers) pattern coordinate and atlas-lookup uniforms once.
    fn new(
        layer_id: &str,
        layer: &EvaluatedLayer<Fill>,
        tile_id: UnwrappedTileID,
        bucket: TileData<'t, RenderFillLayer>,
        binders: &'t FillBinders,
        pattern: bool,
        frame: &LayerFrame<'_>,
    ) -> Self {
        let evaluated = &layer.paint;
        let zoom = frame.view.zoom() as f32;
        // An expression can evaluate below the property's minimum of 0.
        let corner_distance = (f64::from(evaluated.fill_rounded_corner_distance.uniform().max(0.0))
            * bucket.bucket.units_per_meter) as f32;
        let opacity_t = binders.fill_opacity.interpolation_factor(zoom);

        let projection = tile_projection_ubo(
            &tile_id,
            frame,
            TileTransform {
                translate: *evaluated.fill_translate.uniform(),
                anchor: *evaluated.fill_translate_anchor.uniform(),
                ..TileTransform::NONE
            },
        );

        let pattern = pattern.then(|| {
            // Where the tile is in pixels at the nearest integer zoom, which the
            // pattern is laid out over.
            let int_zoom = frame.view.integer_zoom();
            let tile_ratio = 1.0f32 / tile_id.pixels_to_tile_units(1.0, f32::from(int_zoom));
            let (pixel_coord_upper, pixel_coord_lower) = pattern_pixel_coord(&tile_id, int_zoom);
            let pattern_t = binders.fill_pattern.interpolation_factor(zoom).0;
            let drawable = FillPatternDrawableUBO {
                pixel_coord_upper,
                pixel_coord_lower,
                tile_ratio,
                pattern_from_t: pattern_t,
                pattern_to_t: pattern_t,
                opacity_t,
                color_t: binders.fill_color.interpolation_factor(zoom),
                corner_distance,
                pad2: 0.0,
                pad3: 0.0,
            };
            let faded = evaluated.fill_pattern.faded();
            let tlbr = |id: &str| bucket.pattern(id).map_or([0.0; 4], |position| position.tlbr().map(f32::from));
            let pixel_ratio = |id: &str| bucket.pattern(id).map_or(1.0, |position| position.pixel_ratio);
            let tile_props = FillPatternTilePropsUBO {
                pattern_from: tlbr(faded.from.id()),
                pattern_to: tlbr(faded.to.id()),
                texsize: [0.0; 2],
                sdf: if bucket.bucket.is_sdf_pattern(layer_id) { 1.0 } else { 0.0 },
                pixel_ratio_from: pixel_ratio(faded.from.id()),
                pixel_ratio_to: pixel_ratio(faded.to.id()),
                pad1: 0.0,
                pad2: 0.0,
                pad3: 0.0,
            };
            (drawable, tile_props)
        });

        FillTileUniforms { projection, zoom, corner_distance, opacity_t, binders, pattern }
    }

    /// The blocks of `draw`, the fill or the `outline`. `None` for a pattern
    /// while the tile has no atlas.
    fn blocks(&self, draw: &FillDraw, outline: bool, res: &Resources<'_>) -> Option<FillBlocks> {
        if let Some((drawable, mut tile_props)) = self.pattern {
            let texture_size =
                draw.mesh.texture(res, IMAGE_SLOT).map(|texture| res.texture_size(texture)).unwrap_or_default();
            // A pattern has nothing to sample before its tile has an atlas, and
            // the shaders divide by the atlas size.
            if texture_size.width == 0 || texture_size.height == 0 {
                return None;
            }
            tile_props.texsize = [texture_size.width as f32, texture_size.height as f32];
            return Some(FillBlocks::Pattern(drawable, tile_props));
        }

        Some(if outline {
            FillBlocks::Outline(FillOutlineDrawableUBO {
                outline_color_t: self.binders.fill_outline_color.interpolation_factor(self.zoom),
                opacity_t: self.opacity_t,
                paint_layout: draw.paint_layout.unwrap_or(0),
                corner_distance: self.corner_distance,
            })
        } else {
            FillBlocks::Fill(FillDrawableUBO {
                color_t: self.binders.fill_color.interpolation_factor(self.zoom),
                opacity_t: self.opacity_t,
                corner_distance: self.corner_distance,
                pad2: 0.0,
            })
        })
    }
}

impl RenderFillLayer {
    /// The block of the layer's values that its draws share.
    fn props(layer: &EvaluatedLayer<Fill>) -> FillEvaluatedPropsUBO {
        let evaluated = &layer.paint;
        FillEvaluatedPropsUBO {
            color: evaluated.fill_color.constant_or(&FillPaintProperties::default_fill_color()).to_premultiplied(),
            outline_color: evaluated
                .fill_outline_color
                .constant_or(&FillPaintProperties::default_fill_outline_color())
                .to_premultiplied(),
            opacity: evaluated.fill_opacity.constant_or(&FillPaintProperties::default_fill_opacity()),
            fade: layer.crossfade.t,
            from_scale: layer.crossfade.from_scale,
            to_scale: layer.crossfade.to_scale,
        }
    }
}

impl Layer for RenderFillLayer {
    type Style = Fill;
    type Input = Features<PatternLayout<FillLayoutSpec>>;
    const RETAIN_DRAWS: bool = true;
    fn crossfades(values: &LayerValues<Fill>) -> bool {
        !values.transitioning.fill_pattern.is_undefined() || values.transitioning.fill_pattern.has_transition()
    }

    fn query_radius(_data: TileData<'_, RenderFillLayer>, layer: &EvaluatedLayer<Fill>) -> f32 {
        let translate = layer.paint.fill_translate.uniform();
        (translate[0] * translate[0] + translate[1] * translate[1]).sqrt()
    }
    type Tile = FillTile;
    const TERRAIN: OnTerrain = OnTerrain::Drapes;

    fn new(_values: &LayerValues<Fill>) -> Self {
        RenderFillLayer { outline_quad: None, pulled_indexes: None }
    }

    /// An undefined outline color is the fill color. The layer draws in the
    /// opaque pass too where it is opaque, and a drape by the map's bearing
    /// where it is translated in the viewport.
    fn evaluate(&mut self, cx: EvaluateCx<'_, Self>) -> Evaluation {
        let evaluated = &mut cx.evaluated.paint;
        if cx.values.transitioning.fill_outline_color.is_undefined() {
            evaluated.fill_outline_color = evaluated.fill_color.clone();
        }
        let opaque = fills_opaque(!cx.values.transitioning.fill_pattern.is_undefined(), evaluated);
        let shows = *evaluated.fill_layer_opacity.uniform() > 0.0;
        let evaluation = if shows && opaque {
            Evaluation::OPAQUE
        } else if shows {
            Evaluation::TRANSLUCENT
        } else {
            Evaluation::NONE
        };
        let drapes_by_bearing = shows
            && *evaluated.fill_translate_anchor.uniform() == TranslateAnchorType::Viewport
            && *evaluated.fill_translate.uniform() != [0.0, 0.0];
        let drapes_by_zoom = shows
            && (!cx.values.transitioning.fill_pattern.is_undefined()
                || *evaluated.fill_translate.uniform() != [0.0, 0.0]
                || (evaluated.fill_color.dependencies()
                    | evaluated.fill_outline_color.dependencies()
                    | evaluated.fill_opacity.dependencies())
                .intersects(Dependency::ZOOM));
        Evaluation { drapes_by_bearing, drapes_by_zoom, ..evaluation }
    }

    /// The fills' shader and the outlines', where they draw, of the
    /// variant that reads the constant paint values from uniforms.
    fn shaders(&self, cx: &mut ShadersCx<'_, '_, Self>) {
        let paint = &cx.values.evaluated.paint;
        let pattern = !cx.values.transitioning.fill_pattern.is_undefined();
        let rounds_corners = rounds_corners(&cx.values.style);
        let outlines = Outlines::of(&cx.res, pattern, rounds_corners);
        let (fill_program, outline_program) = fill_programs(pattern, outlines);
        let uniforms = corner_uniforms(FillBinders::uniforms(paint), rounds_corners);
        let outline_is_fill_color = cx.values.transitioning.fill_outline_color.is_undefined();
        let do_outline = *paint.fill_antialias.uniform() && (!pattern || outline_is_fill_color);
        let fill = fill_key(&mut cx.res, fill_program, uniforms, cx.projection);
        cx.add(fill);
        let lines = outlines == Outlines::Lines;
        if !shader_tile_clip(cx.res.caps(), cx.projection) || (do_outline && lines) {
            cx.add_clip_masks();
        }
        if do_outline {
            let outline = outline_key(&mut cx.res, outline_program, uniforms, cx.projection, lines);
            cx.add(outline);
        }
        if Composite::of(*paint.fill_layer_opacity.uniform(), *paint.fill_layer_blend.uniform()).is_some() {
            cx.add_composite();
        }
    }

    /// The draws of a tile's fill and outline, if its bucket has any to
    /// draw.
    fn tile(
        &mut self,
        cx: &mut TileCx<'_, '_, Self>,
        tile: FrameTile<'_, RenderFillLayer>,
        _data: TileData<'_, RenderFillLayer>,
        _previous: Option<FillTile>,
    ) -> Option<FillTile> {
        let render_data = tile.data_for_pass(Pass::Translucent)?;
        let binders = render_data.bucket.paint_property_binders.get(&cx.base.style.base().id)?;
        let pattern = !cx.values.transitioning.fill_pattern.is_undefined();
        let outlines = Outlines::of(&cx.res, pattern, render_data.bucket.rounds_corners);
        // The outlines draw as lines, or as quads on a device that draws no
        // `LINE_WIDTH` lines and rasterizes on the GPU.
        let (fill_program, outline_program) = fill_programs(pattern, outlines);

        if outlines == Outlines::Instanced && self.outline_quad.is_none() {
            self.outline_quad = Some(OutlineQuad::new(&mut cx.res));
        }
        if outlines == Outlines::Pulled && self.pulled_indexes.is_none() {
            self.pulled_indexes = Some(cx.res.quad_indexes());
        }

        let mut builder = TileBuilder {
            fill_program,
            outline_program,
            pattern,
            outline_is_fill_color: cx.values.transitioning.fill_outline_color.is_undefined(),
            projection_variant: cx.base.projection_variant,
            outline_quad: self.outline_quad.as_ref().filter(|_| outlines == Outlines::Instanced),
            pulled_indexes: self.pulled_indexes.as_ref().filter(|_| outlines == Outlines::Pulled),
            opaque: fills_opaque(pattern, &cx.values.evaluated.paint),
        };
        builder.build(&mut cx.res, render_data, binders, &render_data.layer.paint)
    }

    /// Pushes the frame's draws of the layer, those of each of its tiles.
    fn prepare(
        &mut self,
        cx: &mut PrepareCx<'_, '_, Self>,
        render_tiles: &[FrameTile<'_, RenderFillLayer>],
        out: &mut Draws,
    ) {
        let layer_id = cx.base.style.base().id.as_str();
        let layer = &*cx.values.evaluated;
        let tile_clip = cx.res.caps().shader_tile_clip
            && !cx.frame.is_drape()
            && !cx.frame.view.is_globe()
            && !cx.frame.terrain
            && !cx.has_clip_occluders()
            && crate::layers::tiles_are_disjoint(render_tiles.iter().map(|tile| tile.draw_id().to_unwrapped()));
        for &tile in render_tiles {
            let tile_id = tile.draw_id();
            let Some(render_data) = tile.data_for_pass(Pass::Translucent) else {
                continue;
            };
            let bucket = render_data.bucket;
            let Some(binders) = bucket.paint_property_binders.get(layer_id) else {
                continue;
            };
            let Some((changes, cached)) = cx.tiles.take_changes(&tile.id()) else {
                continue;
            };
            let evaluated = &render_data.layer.paint;
            let res = &mut cx.res;
            // The fill turns opaque or translucent with the frame's values
            // when the mesh reads color and opacity from uniforms.
            cached.update_opaque(res, &layer.paint);
            let geometry = render_data.geometry();
            if changes.paint {
                // The vertices of the paint values, and how the draws read
                // them: the fill and the outline share one buffer.
                let paint_attributes = binders.bind_paint(res, geometry, evaluated);
                let paint = paint_attributes.buffer().cloned();
                let attributes = paint_attributes.vertices;
                if let (Some(fill), Some(attributes)) = (&cached.fill, &attributes) {
                    fill.mesh.set_paint(res, attributes);
                }
                if let Some(outline) = &mut cached.outline {
                    if outline.paint_layout.is_some() {
                        // A pulled outline has no attributes: it reads the
                        // paint values' vertices themselves.
                        outline.mesh.read_as_storage(res, OUTLINE_PAINT_ID, paint);
                        outline.paint_layout = Some(outline_paint_layout(attributes.as_ref()));
                    } else if let Some(attributes) = &attributes {
                        outline.mesh.set_paint(res, attributes);
                    }
                }
            }

            let uniforms = FillTileUniforms::new(
                layer_id,
                layer,
                tile_id.to_unwrapped(),
                render_data,
                binders,
                cached.pattern,
                cx.frame,
            );
            let tile_draws = [
                (&cached.fill, false, cached.opaque, tile_clip),
                (&cached.outline, true, false, tile_clip && !cached.hardware_line_outline),
            ];
            for (draw, outline, opaque, draw_tile_clip) in tile_draws {
                let Some(draw) = draw else {
                    continue;
                };
                draw.mesh.set_shader_define(&mut cx.res, programs::TILE_CLIP, draw_tile_clip);
                let Some(blocks) = uniforms.blocks(draw, outline, &cx.res) else {
                    continue;
                };
                // The draws draw in the order their meshes were made.
                let tile_draw = Draw {
                    order: draw.mesh.seq(),
                    opaque,
                    depth: Depth::Layer { sub_layer: draw.sub_layer, mask: draw.depth },
                    clip: !draw_tile_clip,
                };
                if let Some(atlases) = &draw.atlases {
                    atlases.bind(&draw.mesh, &mut cx.res, cx.frame);
                }
                blocks.push(out.main(), &draw.mesh, tile_id, &uniforms.projection, tile_draw);
            }
        }

        let group = out.main();
        group.composite(Composite::of(
            *layer.paint.fill_layer_opacity.uniform(),
            *layer.paint.fill_layer_blend.uniform(),
        ));
        group.block(&Self::props(layer));
    }

    // query
    fn hit(
        &self,
        values: &LayerValues<Fill>,
        region: &QueryRegion<'_>,
        _feature: &dyn mln_style::feature::GeometryTileFeature,
        geometry: &mln_style::feature::GeometryCollection,
        _feature_state: &mln_style::feature::FeatureState,
    ) -> Hit {
        let evaluated = &values.evaluated.paint;
        let translated_query_geometry = mln_engine::query::translate_query_geometry(
            region.geometry,
            *evaluated.fill_translate.uniform(),
            *evaluated.fill_translate_anchor.uniform(),
            -region.view.bearing_rad() as f32,
            region.pixels_to_tile_units,
        );

        mln_engine::geo::intersection_tests::polygon_intersects_multi_polygon(
            translated_query_geometry.as_ref().unwrap_or(region.geometry),
            geometry,
        )
        .into()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use mln_engine::draw::{DrawRange, Pass, Resources, SubLayer, Uniforms, VertexAttribute, VertexBinding};
    use mln_engine::layer::EvaluatedLayer;
    use mln_gfx::AttributeDataType::{Float, Float2, Float4};
    use mln_gfx::projection_variant::ProjectionVariant;
    use mln_gfx::{DepthMaskType, DrawMode};
    use mln_style::StyleValue as _;
    use mln_style::conversion::{Convertible, Error as ConversionError};
    use mln_style::layer::{LayerStyle, convert_layer};
    use mln_style::layers::Fill;
    use mln_style::property::evaluation::PropertyEvaluationParameters;

    use super::{
        FillDraw, FillGeometry, FillTile, RenderFillLayer, fill_color_mode, fills_opaque, outline_paint_layout,
    };
    use crate::layers::fill::programs;
    use crate::layers::test_support::with_resources;

    /// The values at `zoom` of a fill layer with the paint properties
    /// `paint`, as the renderer evaluates them.
    fn evaluate(paint: &serde_json::Value, zoom: f64) -> Arc<EvaluatedLayer<Fill>> {
        let json = serde_json::json!({"type": "fill", "id": "fill", "source": "s", "paint": paint});
        let mut error = ConversionError::default();
        let layer = convert_layer(crate::registry().style(), &Convertible::from(&json), &mut error)
            .unwrap_or_else(|| panic!("{}", error.message));
        let style = LayerStyle::<Fill>::recover(layer.style()).expect("a fill layer");
        mln_engine::bench::evaluate::<RenderFillLayer>(style, &PropertyEvaluationParameters::new(zoom))
    }

    /// Whether the layer `values` draws in the opaque pass and its fills
    /// draw opaque.
    fn opaque(values: &EvaluatedLayer<Fill>) -> (bool, bool) {
        let pattern = !values.style.paint.fill_pattern.value.is_undefined();
        (values.render_passes.contains(Pass::Opaque), fills_opaque(pattern, &values.paint))
    }

    // Only a layer of one opaque color, drawn straight onto the frame, draws
    // in the opaque pass: a layer composite blends a layer's draws in the
    // translucent pass.
    #[test]
    fn a_fill_draws_opaque_where_it_covers_what_is_under_it() {
        use serde_json::json;
        assert_eq!(opaque(&evaluate(&json!({}), 10.0)), (true, true));
        assert_eq!(opaque(&evaluate(&json!({"fill-color": "red"}), 10.0)), (true, true));
        assert_eq!(opaque(&evaluate(&json!({"fill-color": "rgba(255, 0, 0, 0.5)"}), 10.0)), (false, false));
        assert_eq!(opaque(&evaluate(&json!({"fill-opacity": 0.5}), 10.0)), (false, false));
        assert_eq!(opaque(&evaluate(&json!({"fill-color": ["to-color", ["get", "c"]]}), 10.0)), (false, false));
        assert_eq!(opaque(&evaluate(&json!({"fill-opacity": ["get", "o"]}), 10.0)), (false, false));
        assert_eq!(opaque(&evaluate(&json!({"fill-pattern": "dots"}), 10.0)), (false, false));
        assert_eq!(opaque(&evaluate(&json!({"fill-layer-opacity": 0.5}), 10.0)), (false, false));
        assert_eq!(opaque(&evaluate(&json!({"fill-layer-blend": "multiply"}), 10.0)), (false, false));
        assert_eq!(
            opaque(&evaluate(&json!({"fill-layer-opacity": 1, "fill-layer-blend": "normal"}), 10.0)),
            (true, true)
        );
    }

    /// A tile's fill, without a pattern, of one triangle, built `opaque` or
    /// not, reading `color` and `opacity` from uniforms (`uniform_paint`) or
    /// per-vertex attributes.
    fn fill_tile(res: &mut Resources<'_>, uniform_paint: bool, opaque: bool) -> FillTile {
        let shader = res.shader_key(&programs::FILL, Uniforms::default(), ProjectionVariant::Mercator);
        let geometry = FillGeometry {
            vertices: Vec::new(),
            vertex_count: 3,
            instances: None,
            mode: DrawMode::Triangles(),
            indexes: res.indexes(&[0, 1, 2]),
            ranges: vec![DrawRange::indexes(0)],
        };
        let depth = super::fill_depth(opaque);
        let fill = FillDraw::new(res, shader, fill_color_mode(opaque), SubLayer::L1, depth, geometry, None);
        FillTile {
            pattern: false,
            uniform_paint,
            opaque,
            hardware_line_outline: false,
            fill: Some(fill),
            outline: None,
        }
    }

    // A tile's fill keeps drawing as the layer's values say from frame to
    // frame, as a zoom carries its opacity across 1 and back, or a change
    // of its layer opacity puts it in a layer composite. A tile whose mesh
    // reads per-vertex paint attributes stays translucent even when the
    // frame's uniform values are opaque.
    #[test]
    fn a_tile_fill_follows_the_layer_across_opaque_and_translucent() {
        use serde_json::json;
        let fading = json!({"fill-opacity": ["interpolate", ["linear"], ["zoom"], 10, 0.5, 12, 1]});
        let frames = [
            (&fading, 10.0, false),
            (&fading, 12.0, true),
            (&fading, 11.0, false),
            (&fading, 13.0, true),
            (&json!({"fill-layer-opacity": 0.5}), 13.0, false),
            (&json!({}), 13.0, true),
            (&json!({"fill-layer-blend": "screen"}), 13.0, false),
        ];
        with_resources(|res| {
            let mut tile = fill_tile(res, true, false);
            for (paint, zoom, expected) in frames {
                let values = evaluate(paint, zoom);
                tile.update_opaque(res, &values.paint);
                let fill = tile.fill.as_ref().expect("the fill");
                let depth = if expected { DepthMaskType::ReadWrite } else { DepthMaskType::ReadOnly };
                assert_eq!((tile.opaque, fill.depth), (expected, depth), "{paint} at {zoom}");
            }

            // A tile with per-vertex paint attributes stays translucent even
            // while the frame's uniform values are opaque.
            let mut data_driven = fill_tile(res, false, false);
            let values = evaluate(&json!({}), 13.0);
            data_driven.update_opaque(res, &values.paint);
            let fill = data_driven.fill.as_ref().expect("the fill");
            assert!(!data_driven.opaque);
            assert_eq!(fill.depth, DepthMaskType::ReadOnly);
        });
    }

    // The pulled outlines' shader finds a vertex's paint values where the
    // paint attributes read them.
    #[test]
    fn the_paint_layout_of_pulled_outlines_is_the_paint_attributes() {
        with_resources(|res| {
            assert_eq!(outline_paint_layout(None), 0, "every property a uniform");

            // A vertex's fill color, its opacity, then its outline color.
            let paint = res.vertices(&[[0f32; 5]]);
            let attributes = [("color", Float2, 0), ("opacity", Float, 8), ("outline_color", Float2, 12)]
                .map(|(name, format, offset)| VertexAttribute { name, format, offset });
            // Five words a vertex: the outline color at 3, the opacity at 2.
            let binding = VertexBinding::new(&paint, 20, attributes.to_vec());
            assert_eq!(outline_paint_layout(Some(&binding)), 0x0002_0305);

            // An interpolated outline color alone.
            let paint = res.vertices(&[[0f32; 4]]);
            let outline_color = vec![VertexAttribute { name: "outline_color", format: Float4, offset: 0 }];
            assert_eq!(outline_paint_layout(Some(&VertexBinding::new(&paint, 16, outline_color))), 4);
        });
    }
}
