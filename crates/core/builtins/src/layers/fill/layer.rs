use mln_engine::draw::projection::{TileTransform, tile_projection_ubo};
use mln_engine::draw::rows::FeatureRows;
use mln_engine::draw::{
    Composite, Depth, Draw, DrawRange, Draws, Group, IndexBuffer, LayerFrame, Mesh, MeshDesc, Pass, Resources,
    SubLayer, Uniforms, VertexAttribute, VertexBinding,
};
use mln_engine::layer::{
    EvaluateCx, EvaluatedLayer, Evaluation, Features, FrameTile, Hit, Layer, LayerValues, OnTerrain, PrepareCx,
    QueryRegion, ShadersCx, TileCx, TileData, bucket_indexes, bucket_vertices, derived_vertices,
};
use mln_engine::tile::OverscaledTileID;
use mln_gfx::gpu::{Caps, ShaderKey};
use mln_gfx::projection_variant::ProjectionVariant;
use mln_gfx::shaders::bindings::{TextureSlot, VerticesBinding};
use mln_gfx::shaders::layer_ubo::ProjectionUBO;
use mln_gfx::shaders::program::{Program, Variants};
use mln_gfx::{AttributeDataType, ColorMode, CullFaceMode, DepthMaskType, DrawMode};
use mln_style::color::Color;
use mln_style::expression::Dependency;
use mln_style::layers::fill_layer::rounds_corners;
use mln_style::layers::fill_layer_properties::paint_slots;
use mln_style::layers::{Fill, FillPaint};
use mln_style::types::TranslateAnchorType;

use crate::layers::atlas_binding::AtlasBinding;
use crate::layers::fill::bucket::{FillBinders, FillLayoutVertex, FillRowVertex};
use crate::layers::fill::corners::FillArcVertex;
use crate::layers::fill::programs;
use crate::layers::fill::ubo::{
    FillDrawableUBO, FillEvaluatedPropsUBO, FillOutlineDrawableUBO, FillPatternDrawableUBO, FillPatternTilePropsUBO,
};
use crate::layers::pattern::pattern_pixel_coord;
use crate::layers::pattern_layout::{FillLayoutSpec, PatternLayout};
use crate::layers::quads::{positions, pulled_quads_ranges};
use crate::layers::segments::SegmentBase;
use crate::layers::{draped_lighting_mix, is_undefined, layer_lighting_mix, may_crossfade, shader_tile_clip};

/// The ids of the buffers that the draws bind.
const OUTLINE_VERTICES_ID: VerticesBinding = programs::FILL_OUTLINE_PULLED.vertices_binding("outlineVertices");
const OUTLINE_ENDS_ID: VerticesBinding = programs::FILL_OUTLINE_PULLED.vertices_binding("outlineEnds");
const PULLED_ROWS: VerticesBinding = programs::FILL_OUTLINE_PULLED.vertices_binding("featureRows");
const ROW_BUFFER: VerticesBinding = programs::FILL_BUFFER.vertices_binding("featureRows");
const ROW_TEXTURE: TextureSlot = programs::FILL.texture_slot("feature_rows");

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
    caps.max_line_width() < LINE_WIDTH && !caps.cpu_rasterizer()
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
        } else if res.caps().binds_vertex_buffers() && !pattern && !rounds_corners {
            Outlines::Pulled
        } else {
            Outlines::Instanced
        }
    }

    #[inline]
    fn is_lines(self, caps: &Caps) -> bool {
        !draws_outline_quads(caps) && self == Outlines::Lines
    }

    #[inline]
    fn is_pulled(self, caps: &Caps) -> bool {
        draws_outline_quads(caps) && caps.binds_vertex_buffers() && self == Outlines::Pulled
    }

    #[inline]
    fn is_instanced(self, caps: &Caps) -> bool {
        draws_outline_quads(caps) && self == Outlines::Instanced
    }
}

/// The programs of a layer's fills and outlines, with a `pattern` or not,
/// whose outlines draw as `outlines` say.
fn fill_programs(pattern: bool, outlines: Outlines, caps: &Caps) -> (&'static Program, &'static Program) {
    let choose = |texture, buffer| if caps.binds_vertex_buffers() { buffer } else { texture };
    if pattern {
        let fill = choose(&programs::FILL_PATTERN, &programs::FILL_PATTERN_BUFFER);
        let outline = if outlines.is_lines(caps) {
            choose(&programs::FILL_OUTLINE_PATTERN, &programs::FILL_OUTLINE_PATTERN_BUFFER)
        } else {
            choose(&programs::FILL_OUTLINE_PATTERN_INSTANCED, &programs::FILL_OUTLINE_PATTERN_INSTANCED_BUFFER)
        };
        (fill, outline)
    } else {
        let fill = choose(&programs::FILL, &programs::FILL_BUFFER);
        let outline = if outlines.is_lines(caps) {
            choose(&programs::FILL_OUTLINE, &programs::FILL_OUTLINE_BUFFER)
        } else if outlines.is_pulled(caps) {
            &programs::FILL_OUTLINE_PULLED
        } else {
            choose(&programs::FILL_OUTLINE_INSTANCED, &programs::FILL_OUTLINE_INSTANCED_BUFFER)
        };
        (fill, outline)
    }
}

struct FillShaders {
    uniforms: Uniforms,
    source_only: bool,
    rounds_corners: bool,
    projection: ProjectionVariant,
}

impl FillShaders {
    fn key(&self, res: &mut Resources<'_>, program: &'static Program, lines: bool) -> ShaderKey {
        let mut key = res.shader_key(program, self.uniforms, self.projection);
        key.set_define(programs::SOURCE_ROWS, self.source_only && key.includes(Variants::PerVertex));
        key.set_define(programs::ROUNDED_CORNERS, self.rounds_corners);
        // A hardware line knows only its centerline and clips against the stencil.
        let lines = lines && !draws_outline_quads(res.caps());
        key.set_define(programs::TILE_CLIP, !lines && shader_tile_clip(res.caps(), self.projection));
        key
    }
}

/// The attributes of an instanced outline's ends, which read the bucket's
/// vertices and outline ends.
const OUTLINE_POS: &[VertexAttribute] =
    &[VertexAttribute { name: "outline_pos", format: AttributeDataType::Short2, offset: 0 }];
const OUTLINE_END: &[VertexAttribute] =
    &[VertexAttribute { name: "outline_end", format: AttributeDataType::Short2, offset: 0 }];

const OUTLINE_ROW_POS: &[VertexAttribute] = &[
    OUTLINE_POS[0],
    VertexAttribute {
        name: "feature",
        format: AttributeDataType::UInt,
        offset: std::mem::offset_of!(FillRowVertex, feature) as u32,
    },
];

/// The attributes of how an instanced outline's ends move with the corner
/// distance, which read the bucket's arcs.
const OUTLINE_POS_ARC: &[VertexAttribute] =
    &[VertexAttribute { name: "outline_pos_arc", format: AttributeDataType::Short4, offset: 0 }];
const OUTLINE_END_ARC: &[VertexAttribute] =
    &[VertexAttribute { name: "outline_end_arc", format: AttributeDataType::Short4, offset: 0 }];

/// Whether a fill of `paint`, with a `pattern` or not, covers what is under
/// it: one opaque color, drawn straight onto the frame rather than through
/// a layer composite, which a layer draws only in the translucent pass.
fn fills_opaque(pattern: bool, paint: FillPaint<'_>) -> bool {
    !pattern
        && paint.fill_color().constant_or(&Color::default()).alpha() >= 1.0
        && paint.fill_opacity().constant_or(&0.0) >= 1.0
        && Composite::of(paint.fill_layer_opacity(), paint.fill_layer_blend()).is_none()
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
        let textures = atlases.map_or_default(|atlases| atlases.textures(&shader));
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
        FillDraw { mesh, sub_layer, depth, atlases: atlases.cloned() }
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
    rows: Option<FeatureRows>,
    row_layout: u32,
    /// Whether the draws fill with the layer's pattern.
    pattern: bool,
    /// Whether the cached fill mesh reads `color` and `opacity` from the
    /// frame's uniforms rather than feature rows.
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
    fn update_opaque(&mut self, res: &mut Resources<'_>, paint: FillPaint<'_>) {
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
        evaluated: FillPaint<'_>,
    ) -> Option<FillTile> {
        let (bucket, geometry) = (tile_bucket.bucket, tile_bucket.geometry());
        let uniforms = binders.row_uniforms(evaluated.raw());
        let shaders = FillShaders {
            uniforms,
            source_only: binders.source_rows(),
            rounds_corners: bucket.rounds_corners,
            projection: self.projection_variant,
        };
        let indexed = !bucket.row_vertices.is_empty();
        let positions = if indexed {
            VertexBinding::of::<FillRowVertex>(&bucket_vertices(geometry, &bucket.row_vertices)?)
        } else {
            VertexBinding::of::<FillLayoutVertex>(&bucket_vertices(geometry, &bucket.vertices)?)
        };
        let fill_vertex_count = positions.buffer.count();
        let mut vertices = vec![positions.clone()];
        if bucket.rounds_corners {
            vertices.push(VertexBinding::of::<FillArcVertex>(&bucket_vertices(geometry, &bucket.arcs)?));
        }

        // The outline draws in the fill color unless it has one of its own,
        // which a pattern doesn't default to.
        let do_outline = evaluated.fill_antialias() && (!self.pattern || self.outline_is_fill_color);
        // The outlines fade at their edges, so they blend.
        let color_mode = ColorMode::alpha_blended();
        let hardware_line_outline =
            !draws_outline_quads(res.caps()) && self.pulled_indexes.is_none() && self.outline_quad.is_none();
        let fill_shader = shaders.key(res, self.fill_program, false);
        let outline_shader = do_outline.then(|| shaders.key(res, self.outline_program, hardware_line_outline));
        let fill_rows = fill_shader.includes(Variants::PerVertex);
        let outline_rows = outline_shader.as_ref().is_some_and(|key| key.includes(Variants::PerVertex));
        let rows = if fill_rows || outline_rows {
            Some(FeatureRows::upload(res, geometry, &binders.interleaved_vertex_buffer)?)
        } else {
            None
        };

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
            let ends = || {
                if indexed {
                    derived_vertices(geometry, &bucket.row_vertices)
                } else {
                    derived_vertices(geometry, &bucket.vertices)
                }
            };
            if let Some(indexes) = self.pulled_indexes.filter(|_| res.caps().binds_vertex_buffers()) {
                let quad_geometry = FillGeometry {
                    vertices: Vec::new(),
                    vertex_count: 4 * fill_vertex_count,
                    instances: None,
                    mode: DrawMode::Triangles(),
                    indexes: indexes.clone(),
                    ranges: pulled_quads_ranges(fill_vertex_count),
                };
                let draw = FillDraw::new(
                    res,
                    shader,
                    color_mode,
                    outline_sub_layer,
                    DepthMaskType::ReadOnly,
                    quad_geometry,
                    atlases.as_ref(),
                );
                draw.mesh.read_as_storage(res, OUTLINE_VERTICES_ID, Some(positions.buffer.clone()));
                draw.mesh.read_as_storage(res, OUTLINE_ENDS_ID, Some(ends()?));
                Some(draw)
            } else if let Some(quad) = self.outline_quad.filter(|_| draws_outline_quads(res.caps())) {
                let start = if indexed { OUTLINE_ROW_POS } else { OUTLINE_POS };
                let mut instances = vec![
                    VertexBinding::new(&positions.buffer, positions.stride, start),
                    VertexBinding::new(&ends()?, size_of::<FillLayoutVertex>() as u32, OUTLINE_END),
                ];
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
            } else if !draws_outline_quads(res.caps()) {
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
            } else {
                None
            }
        });

        if let Some(rows) = &rows {
            if fill_rows && let Some(fill) = &fill {
                rows.bind(res, &fill.mesh, ROW_BUFFER, ROW_TEXTURE);
            }
            if outline_rows && let Some(outline) = &outline {
                let buffer = if self.pulled_indexes.is_some() { PULLED_ROWS } else { ROW_BUFFER };
                rows.bind(res, &outline.mesh, buffer, ROW_TEXTURE);
            }
        }
        (fill.is_some() || outline.is_some()).then_some(FillTile {
            rows,
            row_layout: binders.row_layout() | u32::from(indexed) << 31,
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
    row_layout: u32,
    pattern: Option<(FillPatternDrawableUBO, FillPatternTilePropsUBO)>,
}

impl<'t> FillTileUniforms<'t> {
    /// Computes the per-tile projection, corner distance, and (for pattern
    /// layers) pattern coordinate and atlas-lookup uniforms once.
    fn new(
        layer_id: &str,
        layer: &EvaluatedLayer,
        frame_tile: FrameTile<'t, RenderFillLayer>,
        bucket: TileData<'t, RenderFillLayer>,
        binders: &'t FillBinders,
        cached: &FillTile,
        frame: &LayerFrame<'_>,
    ) -> Self {
        let tile_id = frame_tile.draw_id().to_unwrapped();
        let evaluated = FillPaint::new(&layer.paint);
        let zoom = frame.view.zoom() as f32;
        // An expression can evaluate below the property's minimum of 0.
        let corner_distance =
            (f64::from(evaluated.fill_rounded_corner_distance().max(0.0)) * bucket.bucket.units_per_meter) as f32;
        let opacity_t = binders.fill_opacity.interpolation_factor(zoom);

        let translate = evaluated.fill_translate();
        let projection = if translate == [0.0, 0.0] {
            frame_tile.base_projection_ubo(frame)
        } else {
            tile_projection_ubo(
                &tile_id,
                frame,
                TileTransform { translate, anchor: evaluated.fill_translate_anchor(), ..TileTransform::NONE },
            )
        };

        let row_layout = cached.row_layout;
        let pattern = cached.pattern.then(|| {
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
                row_layout,
                pad3: 0.0,
            };
            let faded = evaluated.fill_pattern().faded();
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

        FillTileUniforms { projection, zoom, corner_distance, opacity_t, binders, row_layout, pattern }
    }

    /// The blocks of `draw`, the fill or the `outline`. `None` for a pattern
    /// while the tile has no atlas.
    fn blocks(&self, draw: &FillDraw, outline: bool, res: &Resources<'_>) -> Option<FillBlocks> {
        if let Some((drawable, mut tile_props)) = self.pattern {
            let texture_size = draw.mesh.texture(res, IMAGE_SLOT).map_or_default(|texture| res.texture_size(texture));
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
                row_layout: self.row_layout,
                corner_distance: self.corner_distance,
            })
        } else {
            FillBlocks::Fill(FillDrawableUBO {
                color_t: self.binders.fill_color.interpolation_factor(self.zoom),
                opacity_t: self.opacity_t,
                corner_distance: self.corner_distance,
                row_layout: self.row_layout,
            })
        })
    }
}

impl RenderFillLayer {
    /// The block of the layer's values that its draws share.
    fn props(layer: &EvaluatedLayer, frame: &LayerFrame<'_>) -> FillEvaluatedPropsUBO {
        let evaluated = FillPaint::new(&layer.paint);
        FillEvaluatedPropsUBO {
            color: evaluated.fill_color().uniform().to_premultiplied(),
            outline_color: evaluated.fill_outline_color().uniform().to_premultiplied(),
            opacity: *evaluated.fill_opacity().uniform(),
            fade: layer.crossfade.t,
            from_scale: layer.crossfade.from_scale,
            to_scale: layer.crossfade.to_scale,
            lighting_mix: layer_lighting_mix(frame, evaluated.fill_lighting_mix()),
            pad0: 0.0,
            pad1: 0.0,
            pad2: 0.0,
        }
    }
}

impl Layer for RenderFillLayer {
    type Style = Fill;
    type Input = Features<PatternLayout<FillLayoutSpec>>;
    const RETAIN_DRAWS: bool = true;
    const CHECKS_KEEPS: bool = false;
    fn crossfades(values: &LayerValues) -> bool {
        may_crossfade(&values.transitioning, paint_slots::FILL_PATTERN)
    }

    fn query_radius(_data: TileData<'_, RenderFillLayer>, layer: &EvaluatedLayer) -> f32 {
        let translate = FillPaint::new(&layer.paint).fill_translate();
        (translate[0] * translate[0] + translate[1] * translate[1]).sqrt()
    }
    type Tile = FillTile;
    const TERRAIN: OnTerrain = OnTerrain::Drapes;

    fn new(_values: &LayerValues) -> Self {
        RenderFillLayer { outline_quad: None, pulled_indexes: None }
    }

    /// An undefined outline color is the fill color. The layer draws in the
    /// opaque pass too where it is opaque, and a drape by the map's bearing
    /// where it is translated in the viewport.
    fn evaluate(&mut self, cx: EvaluateCx<'_>) -> Evaluation {
        if is_undefined(&cx.values.transitioning, paint_slots::FILL_OUTLINE_COLOR) {
            let color = FillPaint::new(&cx.evaluated.paint).fill_color().raw().clone();
            if let Some(outline) = cx.evaluated.paint.get_mut(paint_slots::FILL_OUTLINE_COLOR) {
                *outline = color;
            }
        }
        let evaluated = FillPaint::new(&cx.evaluated.paint);
        let opaque = fills_opaque(!is_undefined(&cx.values.transitioning, paint_slots::FILL_PATTERN), evaluated);
        let shows = evaluated.fill_layer_opacity() > 0.0;
        let evaluation = if shows && opaque {
            Evaluation::OPAQUE
        } else if shows {
            Evaluation::TRANSLUCENT
        } else {
            Evaluation::NONE
        };
        let drapes_by_bearing = shows
            && evaluated.fill_translate_anchor() == TranslateAnchorType::Viewport
            && evaluated.fill_translate() != [0.0, 0.0];
        let drapes_by_zoom = shows
            && (!is_undefined(&cx.values.transitioning, paint_slots::FILL_PATTERN)
                || evaluated.fill_translate() != [0.0, 0.0]
                || (evaluated.fill_color().dependencies()
                    | evaluated.fill_outline_color().dependencies()
                    | evaluated.fill_opacity().dependencies())
                .intersects(Dependency::ZOOM));
        Evaluation {
            drapes_by_bearing,
            drapes_by_zoom,
            lighting_mix: draped_lighting_mix(evaluated.fill_lighting_mix()),
            ..evaluation
        }
    }

    /// The fills' shader and the outlines', where they draw, of the
    /// variant that reads the constant paint values from uniforms.
    fn shaders(&self, cx: &mut ShadersCx<'_, '_>) {
        let paint = FillPaint::new(&cx.values.evaluated.paint);
        let pattern = !is_undefined(&cx.values.transitioning, paint_slots::FILL_PATTERN);
        let rounds_corners = rounds_corners(&cx.values.style);
        let outlines = Outlines::of(&cx.res, pattern, rounds_corners);
        let (fill_program, outline_program) = fill_programs(pattern, outlines, cx.res.caps());
        let shaders = FillShaders {
            uniforms: FillBinders::uniforms(paint.raw()),
            source_only: FillBinders::source_rows_for(paint.raw()),
            rounds_corners,
            projection: cx.projection,
        };
        let outline_is_fill_color = is_undefined(&cx.values.transitioning, paint_slots::FILL_OUTLINE_COLOR);
        let do_outline = paint.fill_antialias() && (!pattern || outline_is_fill_color);
        let fill = shaders.key(&mut cx.res, fill_program, false);
        cx.add(fill);
        let lines = outlines.is_lines(cx.res.caps());
        if !shader_tile_clip(cx.res.caps(), cx.projection) || (do_outline && lines) {
            cx.add_clip_masks();
        }
        if do_outline {
            let outline = shaders.key(&mut cx.res, outline_program, lines);
            cx.add(outline);
        }
        if Composite::of(paint.fill_layer_opacity(), paint.fill_layer_blend()).is_some() {
            cx.add_composite();
        }
    }

    fn wants_update(&self, _values: &LayerValues) -> bool {
        false
    }

    /// The draws of a tile's fill and outline, if its bucket has any to
    /// draw.
    fn tile(
        &mut self,
        cx: &mut TileCx<'_, '_>,
        tile: FrameTile<'_, RenderFillLayer>,
        _data: TileData<'_, RenderFillLayer>,
        _previous: Option<FillTile>,
    ) -> Option<FillTile> {
        let render_data = tile.data_for_pass(Pass::Translucent)?;
        let binders = render_data.bucket.paint_property_binders.get(&cx.base.style.base().id)?;
        let pattern = !is_undefined(&cx.values.transitioning, paint_slots::FILL_PATTERN);
        let outlines = Outlines::of(&cx.res, pattern, render_data.bucket.rounds_corners);
        // The outlines draw as lines, or as quads on a device that draws no
        // `LINE_WIDTH` lines and rasterizes on the GPU.
        let (fill_program, outline_program) = fill_programs(pattern, outlines, cx.res.caps());

        if outlines.is_instanced(cx.res.caps()) && self.outline_quad.is_none() {
            self.outline_quad = Some(OutlineQuad::new(&mut cx.res));
        }
        if outlines.is_pulled(cx.res.caps()) && self.pulled_indexes.is_none() {
            self.pulled_indexes = Some(cx.res.quad_indexes());
        }

        let mut builder = TileBuilder {
            fill_program,
            outline_program,
            pattern,
            outline_is_fill_color: is_undefined(&cx.values.transitioning, paint_slots::FILL_OUTLINE_COLOR),
            projection_variant: cx.base.projection_variant,
            outline_quad: self.outline_quad.as_ref().filter(|_| outlines.is_instanced(cx.res.caps())),
            pulled_indexes: self.pulled_indexes.as_ref().filter(|_| outlines.is_pulled(cx.res.caps())),
            opaque: fills_opaque(pattern, FillPaint::new(&cx.values.evaluated.paint)),
        };
        builder.build(&mut cx.res, render_data, binders, FillPaint::new(&render_data.layer.paint))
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
        let can_tile_clip =
            cx.res.caps().shader_tile_clip() && !cx.frame.is_drape() && !cx.frame.view.is_globe() && !cx.frame.terrain;
        // Draw all fills before outlines whenever the tiles fit inside one
        // stencil pass (<= 255 tiles) or clip in the shader, avoiding per-tile
        // program and depth-range switches. Only when stencil masks would
        // overflow into multiple runs do fills and outlines stay adjacent per
        // tile to share one stencil run.
        let group_fills_first = u8::try_from(render_tiles.len()).is_ok()
            || (can_tile_clip && render_tiles.iter().all(|tile| tile.mask().is_whole() || tile.mask().is_empty()));
        for &tile in render_tiles {
            if tile.mask().is_empty() {
                continue;
            }
            let tile_id = tile.draw_id();
            let tile_clip = can_tile_clip && tile.mask().is_whole();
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
            let res = &mut cx.res;
            // The fill turns opaque or translucent with the frame's values
            // when the mesh reads color and opacity from uniforms.
            cached.update_opaque(res, FillPaint::new(&layer.paint));
            if changes.paint
                && let Some(rows) = &cached.rows
            {
                rows.update(res, &binders.interleaved_vertex_buffer);
            }

            let uniforms = FillTileUniforms::new(layer_id, layer, tile, render_data, binders, cached, cx.frame);
            let tile_draws = [
                (&cached.fill, false, cached.opaque, tile_clip),
                (
                    &cached.outline,
                    true,
                    false,
                    tile_clip && (draws_outline_quads(cx.res.caps()) || !cached.hardware_line_outline),
                ),
            ];
            for (draw, outline, opaque, draw_tile_clip) in tile_draws {
                let Some(draw) = draw else {
                    continue;
                };
                draw.mesh.set_shader_define(&mut cx.res, programs::TILE_CLIP, draw_tile_clip);
                let Some(blocks) = uniforms.blocks(draw, outline, &cx.res) else {
                    continue;
                };
                let order = if group_fills_first && !outline {
                    draw.mesh.seq().saturating_sub(i64::MAX)
                } else {
                    draw.mesh.seq()
                };
                let tile_draw = Draw {
                    order,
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
            FillPaint::new(&layer.paint).fill_layer_opacity(),
            FillPaint::new(&layer.paint).fill_layer_blend(),
        ));
        group.block(&Self::props(layer, cx.frame));
    }

    // query
    fn hit(
        &self,
        values: &LayerValues,
        region: &QueryRegion<'_>,
        _feature: &dyn mln_style::feature::GeometryTileFeature,
        geometry: mln_style::feature::GeometryRef<'_>,
        _feature_state: &mln_style::feature::FeatureState,
    ) -> Hit {
        let evaluated = FillPaint::new(&values.evaluated.paint);
        let translated_query_geometry = mln_engine::query::translate_query_geometry(
            region.geometry,
            evaluated.fill_translate(),
            evaluated.fill_translate_anchor(),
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

    use mln_engine::draw::{DrawRange, Pass, Resources, SubLayer, Uniforms};
    use mln_engine::layer::EvaluatedLayer;
    use mln_gfx::projection_variant::ProjectionVariant;
    use mln_gfx::{DepthMaskType, DrawMode};
    use mln_style::conversion::{Convertible, Error as ConversionError};
    use mln_style::layer::convert_layer;
    use mln_style::layers::{FillPaint, FillPaintStyle};
    use mln_style::property::evaluation::PropertyEvaluationParameters;

    use super::{FillDraw, FillGeometry, FillTile, RenderFillLayer, fill_color_mode, fills_opaque};
    use crate::layers::fill::programs;
    use crate::layers::test_support::with_resources;

    /// The values at `zoom` of a fill layer with the paint properties
    /// `paint`, as the renderer evaluates them.
    fn evaluate(paint: &mln_wire::json::Value, zoom: f64) -> Arc<EvaluatedLayer> {
        let json = mln_wire::json!({"type": "fill", "id": "fill", "source": "s", "paint": paint});
        let mut error = ConversionError::default();
        let layer = convert_layer(crate::registry().style(), &Convertible::from(&json), &mut error)
            .unwrap_or_else(|| panic!("{}", error.message));
        let style = Arc::clone(layer.style());
        mln_engine::bench::evaluate::<RenderFillLayer>(style, &PropertyEvaluationParameters::new(zoom))
    }

    /// Whether the layer `values` draws in the opaque pass and its fills
    /// draw opaque.
    fn opaque(values: &EvaluatedLayer) -> (bool, bool) {
        let pattern = !FillPaintStyle::new(values.style.paint()).fill_pattern().is_undefined();
        (values.render_passes.contains(Pass::Opaque), fills_opaque(pattern, FillPaint::new(&values.paint)))
    }

    // Only a layer of one opaque color, drawn straight onto the frame, draws
    // in the opaque pass: a layer composite blends a layer's draws in the
    // translucent pass.
    #[test]
    fn a_fill_draws_opaque_where_it_covers_what_is_under_it() {
        use mln_wire::json;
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
    /// feature rows.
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
            rows: None,
            row_layout: 0,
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
    // reads feature rows stays translucent even when the
    // frame's uniform values are opaque.
    #[test]
    fn a_tile_fill_follows_the_layer_across_opaque_and_translucent() {
        use mln_wire::json;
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
                tile.update_opaque(res, FillPaint::new(&values.paint));
                let fill = tile.fill.as_ref().expect("the fill");
                let depth = if expected { DepthMaskType::ReadWrite } else { DepthMaskType::ReadOnly };
                assert_eq!((tile.opaque, fill.depth), (expected, depth), "{paint} at {zoom}");
            }

            // A tile with feature rows stays translucent even
            // while the frame's uniform values are opaque.
            let mut data_driven = fill_tile(res, false, false);
            let values = evaluate(&json!({}), 13.0);
            data_driven.update_opaque(res, FillPaint::new(&values.paint));
            let fill = data_driven.fill.as_ref().expect("the fill");
            assert!(!data_driven.opaque);
            assert_eq!(fill.depth, DepthMaskType::ReadOnly);
        });
    }
}
