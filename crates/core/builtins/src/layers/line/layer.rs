use std::rc::Rc;
use std::sync::Once;

use mln_engine::draw::ground::{FrameGround, GroundHeights, height_binding, point_bounds};
use mln_engine::draw::projection::{SCENE_DEPTH_SETBACK, TileMatrix, TileTransform, tile_projection_ubo_with_depth};
use mln_engine::draw::rows::{FeatureRowVertex, FeatureRows};
use mln_engine::draw::shadow::FrameShadow;
use mln_engine::draw::{
    Composite, Depth, Draw, Draws, Group, LayerFrame, Mesh, MeshDesc, Pass, Passes, Resources, Texture, Textures,
    Uniforms, VertexBinding,
};
use mln_engine::layer::{
    EvaluateCx, EvaluatedLayer, Evaluation, Features, FrameTile, Hit, Layer, LayerValues, OnTerrain, PrepareCx,
    QueryRegion, ShadersCx, TileCx, TileData, TileMask, UpdateCx, bucket_indexes, bucket_vertices, derived_vertices,
};
use mln_engine::tile::{OverscaledTileID, UnwrappedTileID};
use mln_gfx::gpu::{ShaderKey, TextureFormat};
use mln_gfx::projection_variant::ProjectionVariant;
use mln_gfx::shaders::bindings::{TextureSlot, VerticesBinding};
use mln_gfx::shaders::layer_ubo::ProjectionUBO;
use mln_gfx::shaders::program::Variants;
use mln_gfx::texture2d::SamplerState;
use mln_gfx::types::{TextureFilterType, TextureWrapType};
use mln_gfx::{ColorMode, CullFaceMode, DepthMaskType, DrawMode};
use mln_style::StyleValue as _;
use mln_style::color::Color;
use mln_style::constants::{EXTENT, TILE_SIZE_D};
use mln_style::expression::EvaluationContext;
use mln_style::layer::ErasedLayerStyle as _;
use mln_style::layers::Line;
use mln_style::layers::line_layer_properties::LinePaintProperties;
use mln_style::property::color_ramp::ColorRampPropertyValue;
use mln_style::property::stage::PossiblyEvaluated;
use mln_style::types::{AlignmentType, HeightMode, LayerBlendType, LineCapType, TranslateAnchorType};

use crate::layers::atlas_binding::AtlasBinding;
use crate::layers::color_ramp::{BLENDED_RAMP_WIDTH, ColorRampState, color_ramp_rows};
use crate::layers::line::bucket::{LineBinders, LineBucket, LineMesh};
use crate::layers::line::dashes::{LineAtlas, LinePatternCap};
use crate::layers::line::mesh::{
    LineLayoutVertex, LinePathVertex, LineProgressVertex, Position, ViewportCorner, ViewportVertex,
};
use crate::layers::line::programs;
use crate::layers::line::ubo::{
    LineDrawableUBO, LineEvaluatedPropsUBO, LinePatternDrawableUBO, LinePatternTilePropsUBO, LineSDFDrawableUBO,
    LineSDFTilePropsUBO, LineShadowUBO,
};
use crate::layers::pattern_layout::{LineLayoutSpec, PatternLayout};
use crate::layers::segments::SegmentBase;
use crate::layers::shader_tile_clip;
use crate::layers::tile_coverage::{TileClip, tile_clips};
use crate::log_target;

/// The slots of the programs' textures that the draws bind.
const ROW_TEXTURE: TextureSlot = programs::LINE.texture_slot("feature_rows");
const ROW_BUFFER: VerticesBinding = programs::LINE_BUFFER.vertices_binding("featureRows");
const IMAGE_SLOT: TextureSlot = programs::LINE_PATTERN.texture_slot("image");
const LINE_RAMP_SLOT: TextureSlot = programs::LINE.texture_slot("color_ramp");
const SDF_RAMP_SLOT: TextureSlot = programs::LINE_SDF.texture_slot("color_ramp");

#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub(super) struct ViewportHeights {
    meters: [f32; 3],
}

mln_engine::vertex_attributes!(ViewportHeights {
    meters => "heights": Float3,
});

pub(super) fn viewport_heights(
    corners: &[ViewportCorner],
    mut ground: impl FnMut([i16; 2]) -> f32,
) -> Vec<ViewportHeights> {
    let mut samples = Vec::with_capacity(corners.last().map_or(0, |n| n.end as usize));
    // The last two samples become the incoming segment of the next
    // corner. Key by XY so vertical runs also share ground heights.
    let mut recent = [None; 2];
    let mut meters = |p: Position| {
        let z = recent.iter().flatten().find_map(|&(xy, z)| (xy == p.xy).then_some(z)).unwrap_or_else(|| ground(p.xy));
        recent = [recent[1], Some((p.xy, z))];
        p.z + z
    };
    for corner in corners {
        samples.resize(corner.end as usize, ViewportHeights { meters: corner.points.map(&mut meters) });
    }
    samples
}

impl LineMesh {
    fn on_ground(
        &self,
        cache: &mut GroundHeights,
        res: &mut Resources<'_>,
        ground: &FrameGround,
        tile: UnwrappedTileID,
    ) -> Option<VertexBinding> {
        if cache.is_valid_for(ground, tile) {
            return None;
        }
        match self {
            Self::Map { positions, .. } => cache
                .write_with_offsets(res, ground, tile, positions.data().iter().map(|p| (p.xy, p.z)))
                .map(|buffer| height_binding(&buffer, "height")),
            Self::Viewport { corners, .. } => {
                let corners = corners.data();
                let bounds = point_bounds(corners.iter().map(|c| c.points[1].xy));
                let mut sampler = ground.tile(tile).sampler(bounds);
                let samples = viewport_heights(&corners, |point| sampler.height(point));
                cache
                    .write_for(res, ground, tile, bounds, bytemuck::cast_slice(&samples))
                    .map(|buffer| VertexBinding::of::<ViewportHeights>(&buffer))
            }
        }
    }
}

/// What a line draws: its shader and the uniforms it reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LineType {
    Simple,
    Gradient,
    Pattern,
    /// Dashes.
    Sdf,
    /// Dashes over a gradient.
    GradientSdf,
}

impl LineType {
    const fn shadow_slot(self) -> TextureSlot {
        match self {
            Self::Simple | Self::Gradient => programs::LINE.texture_slot("shadow_map"),
            Self::Pattern => programs::LINE_PATTERN.texture_slot("shadow_map"),
            Self::Sdf | Self::GradientSdf => programs::LINE_SDF.texture_slot("shadow_map"),
        }
    }
}

/// What the layer keeps of a tile: the draw of its bucket's lines, as it was
/// built for the bucket.
pub(crate) struct LineTile {
    /// The lines' mesh.
    mesh: Mesh,
    /// Shares the stroke buffers, with color writes disabled.
    depth: Option<Mesh>,
    map_aligned: bool,
    shadow_map: Option<u64>,
    /// Only ground-relative lines over terrain need a dynamic height buffer.
    ground: Option<Box<GroundHeights>>,
    rows: Option<FeatureRows>,
    row_layout: u32,
    /// Gives the mesh of a pattern the texture of the tile's icon atlas
    /// before each frame draws it.
    atlases: Option<AtlasBinding>,
    line_type: LineType,
    /// The passes the draw draws in.
    passes: Passes,
    /// The ends of the dashes of the bucket, which pick its pattern in the
    /// layer's dash textures.
    dash_cap: LinePatternCap,
    /// The version of the layer's color ramp that the tile's ramp, which
    /// the mesh of a gradient binds, was made of.
    color_ramp_version: Option<u64>,
}

impl LineTile {
    fn meshes(&self) -> impl Iterator<Item = &Mesh> {
        std::iter::once(&self.mesh).chain(&self.depth)
    }

    fn receive(&mut self, res: &mut Resources<'_>, map: Option<&Texture>) {
        if self.map_aligned && self.shadow_map != map.map(Texture::id) {
            self.shadow_map = map.map(Texture::id);
            self.mesh.set_shader_define(res, programs::SHADOWS, map.is_some());
            self.mesh.set_texture(res, self.line_type.shadow_slot(), map);
        }
    }
}

/// Values of the shared shader's `line_pass` uniform. Both depth passes
/// use paint coverage. Only the light's view clamps casters to the near plane.
#[repr(u32)]
enum LinePass {
    Color = 0,
    SceneDepth = 1,
    ShadowDepth = 2,
}

/// A single color-masked mesh can serve either or both depth passes.
struct DepthPasses<'a> {
    scene: bool,
    shadow: Option<&'a FrameShadow>,
}

impl<'a> DepthPasses<'a> {
    fn new(paint: &LinePaintProperties<PossiblyEvaluated>, under_volume: bool, frame: &'a LayerFrame<'_>) -> Self {
        let opaque = *paint.line_layer_opacity.uniform() >= 1.0;
        Self {
            scene: opaque && under_volume && *paint.line_layer_blend.uniform() == LayerBlendType::Normal,
            shadow: frame.shadow.as_deref().filter(|_| opaque),
        }
    }

    fn needs_mesh(cx: &TileCx<'_, '_, RenderLineLayer>, map_aligned: bool) -> bool {
        let passes = DepthPasses::new(&cx.values.evaluated.paint, cx.base.writes_late_depth, cx.frame);
        passes.scene || (map_aligned && passes.shadow.is_some())
    }
}

/// The blocks of a draw, of the program of its line type.
#[derive(Clone, Copy)]
enum LineBlocks {
    Simple(LineDrawableUBO),
    Pattern(LinePatternDrawableUBO, LinePatternTilePropsUBO),
    Sdf(LineSDFDrawableUBO, LineSDFTilePropsUBO),
}

impl LineBlocks {
    /// Pushes `draw` of `mesh` of the tile `tile`, with the blocks and
    /// `projection`, into `group`.
    fn push(
        self,
        group: &mut Group,
        mesh: &Mesh,
        tile: OverscaledTileID,
        projection: &ProjectionUBO,
        draw: Draw,
        clips: &[TileClip],
    ) {
        for clip in clips {
            match self {
                LineBlocks::Simple(mut drawable) => {
                    drawable.tile_part = clip.part;
                    drawable.tile_mask_0 = clip.mask_0;
                    drawable.tile_mask_1 = clip.mask_1;
                    group.push_at(mesh, tile, projection, draw, drawable);
                }
                LineBlocks::Pattern(mut drawable, props) => {
                    drawable.tile_part = clip.part;
                    drawable.tile_mask_0 = clip.mask_0;
                    drawable.tile_mask_1 = clip.mask_1;
                    group.push_at(mesh, tile, projection, draw, (drawable, props));
                }
                LineBlocks::Sdf(mut drawable, props) => {
                    drawable.tile_part = clip.part;
                    drawable.tile_mask_0 = clip.mask_0;
                    drawable.tile_mask_1 = clip.mask_1;
                    group.push_at(mesh, tile, projection, draw, (drawable, props));
                }
            }
        }
    }
}

/// Where a dash draw samples its patterns. Where the dash array differs by
/// feature, the shaders divide the scales' x and the gamma by each pattern's
/// length.
struct SdfPatterns {
    patternscale_a: [f32; 2],
    patternscale_b: [f32; 2],
    tex_y_a_or_atlas_height: f32,
    tex_y_b: f32,
    sdfgamma: f32,
}

fn cast_tlbr(a: [u16; 4]) -> [f32; 4] {
    a.map(f32::from)
}

/// The ends of a bucket's dashes. A dash pattern is shared by the whole
/// bucket, so a `line-cap` that varies by feature gets square dashes; each
/// line still gets its own cap at its ends.
fn dash_pattern_cap(bucket: &LineBucket) -> LinePatternCap {
    if bucket.layout.line_cap.constant_or(&LineCapType::Butt) == LineCapType::Round {
        LinePatternCap::Round
    } else {
        LinePatternCap::Square
    }
}

/// The passes the layer of `values` draws its lines in: those of its values
/// of the frame but the opaque one.
fn render_passes(values: &LayerValues<Line>) -> Passes {
    values.evaluated.render_passes.without(Pass::Opaque)
}

/// The texels of each row of a `step` ramp for the clipped lines of a
/// bucket, the longest of which is `max_clip_length` tile units long, in a
/// tile magnified `overscaling` times past its data's zoom: two texels per
/// pixel of the longest at the tile's own zoom, one just before the next
/// zoom's tiles replace it, so that each step lands within a pixel of where
/// it should. Rounded up to a power of two, which puts the pixels at each
/// step where the render tests expect them, and from a blended ramp's width
/// up to the device's `max_texture_size`.
fn step_ramp_width(max_clip_length: f64, overscaling: u32, max_texture_size: u32) -> u32 {
    let pixels = max_clip_length / f64::from(EXTENT) * TILE_SIZE_D * f64::from(overscaling);
    let texels = (2.0 * pixels).ceil().clamp(1.0, f64::from(max_texture_size)) as u32;
    texels.next_power_of_two().max(BLENDED_RAMP_WIDTH).min(max_texture_size)
}

/// Warns, once, of a tile with more clipped lines than a texture has rows,
/// whose gradient lines don't draw.
fn warn_too_many_clips(rows: usize, max_texture_size: u32) {
    static WARNED_TOO_MANY_CLIPS: Once = Once::new();
    WARNED_TOO_MANY_CLIPS.call_once(|| {
        tracing::warn!(
            target: log_target::GENERAL,
            rows,
            max_texture_size,
            "Too many clipped lines in a tile for a line-gradient, which doesn't draw them"
        );
    });
}

/// Whether `color_value` is a `step` expression, whose colors change at its
/// stops without blending.
fn color_ramp_steps(color_value: &ColorRampPropertyValue) -> bool {
    color_value.expression().is_some_and(|expression| expression.operator() == "step")
}

/// A texture of the bucket's dash patterns, for a `line-dasharray` that
/// differs by feature.
fn dash_atlas_texture(res: &mut Resources<'_>, binders: &LineBinders) -> Option<Texture> {
    let image = binders.line_dasharray.atlas()?.image();
    if !image.valid() {
        return None;
    }
    let sampler = SamplerState {
        filter: TextureFilterType::Linear,
        wrap_u: TextureWrapType::Repeat,
        wrap_v: TextureWrapType::Clamp,
        ..Default::default()
    };
    let texture = res.texture(TextureFormat::R8Unorm, sampler);
    if let Err(error) =
        res.write_texture(&texture, &image.data, mln_gfx::Size::new(image.size.width, image.size.height))
    {
        res.fail(format!("Uploading the dash patterns failed: {error}"));
        return None;
    }
    Some(texture)
}

pub(crate) struct RenderLineLayer {
    color_ramp_state: ColorRampState,
    /// The version of the color ramp, which goes up when the ramp changes. A
    /// tile's ramp is made of a version, and the tile's draw is built again
    /// for another.
    color_ramp_version: u64,
    /// The textures of the dash patterns of the layer's tiles' dash arrays
    /// that don't differ by feature, and of its own.
    dashes: LineAtlas,
}

impl RenderLineLayer {
    // query
    fn line_width(
        evaluated: &LinePaintProperties<PossiblyEvaluated>,
        feature: &dyn mln_style::feature::GeometryTileFeature,
        zoom: f64,
        feature_state: &mln_style::feature::FeatureState,
    ) -> f32 {
        let line_width = evaluated.line_width.evaluate_shown(&EvaluationContext::with_zoom_feature_state(
            zoom,
            Some(feature),
            Some(feature_state),
        ));
        let gap_width = evaluated.line_gap_width.evaluate_shown(&EvaluationContext::with_zoom_feature_state(
            zoom,
            Some(feature),
            Some(feature_state),
        ));
        if gap_width == 0.0 { line_width } else { gap_width + 2.0 * line_width }
    }
}

// query
fn offset_line<'a>(
    rings: impl Into<mln_style::feature::GeometryRef<'a>>,
    offset: f64,
) -> Vec<mln_style::feature::GeometryCoordinates> {
    use mln_engine::geo::math::{perp, unit};
    use mln_style::geometry::Point;

    let rings = rings.into();
    debug_assert!(offset != 0.0);
    debug_assert!(!rings.is_empty());

    let sub =
        |a: Point<i16>, b: Point<i16>| Point::new(f64::from(a.x) - f64::from(b.x), f64::from(a.y) - f64::from(b.y));

    let zero = Point::new(0.0, 0.0);
    let mut new_rings = Vec::with_capacity(rings.len());
    for ring in rings {
        let mut new_ring = Vec::with_capacity(ring.len());

        for i in 0..ring.len() {
            let p = ring[i];

            let a_to_b = if i == 0 { zero } else { perp(unit(sub(p, ring[i - 1]))) };
            // At the last vertex, use the incoming normal so the endpoint receives the full offset.
            let b_to_c = if i + 1 == ring.len() { a_to_b } else { perp(unit(sub(ring[i + 1], p))) };
            let mut extrude = unit(Point::new(a_to_b.x + b_to_c.x, a_to_b.y + b_to_c.y));

            let cos_half_angle = extrude.x * b_to_c.x + extrude.y * b_to_c.y;
            let scale = if cos_half_angle == 0.0 { 0.0 } else { 1.0 / cos_half_angle };
            extrude = Point::new(extrude.x * scale, extrude.y * scale);

            // The offset rounds toward zero to tile units, which saturate.
            let shifted = Point::new((extrude.x * offset) as i16, (extrude.y * offset) as i16);
            new_ring.push(Point::new(shifted.x.saturating_add(p.x), shifted.y.saturating_add(p.y)));
        }
        new_rings.push(new_ring);
    }

    new_rings
}

impl Layer for RenderLineLayer {
    type Style = Line;
    type Input = Features<PatternLayout<LineLayoutSpec>>;
    const RETAIN_DRAWS: bool = true;
    fn crossfades(values: &LayerValues<Line>) -> bool {
        !values.transitioning.line_pattern.is_undefined()
            || values.transitioning.line_pattern.has_transition()
            || !values.transitioning.line_dasharray.is_undefined()
            || values.transitioning.line_dasharray.has_transition()
    }

    fn query_radius(data: TileData<'_, RenderLineLayer>, layer: &EvaluatedLayer<Line>) -> f32 {
        data.bucket.query_radius(layer)
    }
    type Tile = LineTile;
    const TERRAIN: OnTerrain = OnTerrain::Drapes;
    const DRAWS_HEIGHTS: bool = true;

    fn new(_values: &LayerValues<Line>) -> Self {
        RenderLineLayer {
            color_ramp_state: ColorRampState::default(),
            color_ramp_version: 0,
            dashes: LineAtlas::default(),
        }
    }

    fn evaluate(&mut self, cx: EvaluateCx<'_, Self>) -> Evaluation {
        // Check the ramp here rather than in transition(), which has no global
        // state. Each tile's draw builds its own ramp, where the device's
        // texture size is known.
        let ramp_changed = self.color_ramp_state.update(cx.values.transitioning.line_gradient.value(), cx.parameters);
        if ramp_changed {
            self.color_ramp_version += 1;
        }
        let evaluated = &cx.evaluated.paint;
        let drapes_by_bearing = *evaluated.line_translate_anchor.uniform() == TranslateAnchorType::Viewport
            && *evaluated.line_translate.uniform() != [0.0, 0.0];
        let evaluation = if *evaluated.line_layer_opacity.uniform() > 0.0
            && evaluated.line_opacity.constant_or(&1.0) > 0.0
            && evaluated.line_color.constant_or(&Color::black()).alpha() > 0.0
            && evaluated.line_width.constant_or(&1.0) > 0.0
        {
            Evaluation::TRANSLUCENT
        } else {
            Evaluation::NONE
        };
        let alignment = cx.values.style.layout.line_pitch_alignment.as_constant();
        Evaluation {
            casts_shadow: evaluation.draws
                && *evaluated.line_layer_opacity.uniform() >= 1.0
                && alignment != Some(&AlignmentType::Viewport),
            drapes_by_bearing,
            lighting_mix: crate::layers::draped_lighting_mix(*evaluated.line_lighting_mix.uniform()),
            changed: ramp_changed,
            ..evaluation
        }
    }

    /// A tile's draw stays while it draws in the layer's passes and, of a
    /// gradient, its ramp is of the layer's color ramp.
    fn keeps(&self, cx: &TileCx<'_, '_, Self>, tile: &LineTile) -> bool {
        tile.passes == render_passes(cx.values)
            && tile.depth.is_some() == DepthPasses::needs_mesh(cx, tile.map_aligned)
            && tile.color_ramp_version.is_none_or(|version| version == self.color_ramp_version)
    }

    /// The lines' shader, of the variant that reads the constant paint
    /// values from uniforms.
    fn shaders(&self, cx: &mut ShadersCx<'_, '_, Self>) {
        let paint = &cx.values.evaluated.paint;
        let transitioning = &cx.values.transitioning;
        let has_pattern = !transitioning.line_pattern.is_undefined();
        let has_dasharray =
            !has_pattern && (!paint.line_dasharray.is_constant() || !paint.line_dasharray.faded().from.is_empty());
        let has_gradient = !transitioning.line_gradient.value().is_undefined();
        let line_type = line_type(has_dasharray, has_pattern, has_gradient);
        let shapes: &[_] = match (cx.base.raised, cx.values.style.layout.line_pitch_alignment.as_constant()) {
            (false, _) => &[LineShape::Flat],
            (true, Some(AlignmentType::Viewport)) => &[LineShape::Viewport],
            (true, None) => &[LineShape::Map, LineShape::Viewport],
            (true, _) => &[LineShape::Map],
        };
        for &shape in shapes {
            let key = line_key(
                &mut cx.res,
                line_type,
                LineBinders::uniforms(paint),
                LineBinders::source_rows_for(paint),
                cx.projection,
                shape,
            );
            if cx.shadows() && shape == LineShape::Map {
                cx.add(key.clone().with_define(programs::SHADOWS));
            }
            cx.add(key);
        }
        if !cx.base.raised && !shader_tile_clip(cx.res.caps(), cx.projection) {
            cx.add_clip_masks();
        }
        if Composite::of(*paint.line_layer_opacity.uniform(), *paint.line_layer_blend.uniform()).is_some() {
            cx.add_composite();
        }
    }

    /// The draw of a tile's lines, if its bucket has any and the layer has
    /// what it draws them with.
    fn tile(
        &mut self,
        cx: &mut TileCx<'_, '_, Self>,
        tile: FrameTile<'_, RenderLineLayer>,
        _data: TileData<'_, RenderLineLayer>,
        _previous: Option<LineTile>,
    ) -> Option<LineTile> {
        let passes = render_passes(cx.values);
        let render_data = tile.data_for_any_pass(passes)?;
        let bucket = render_data.bucket;
        if bucket.triangles.is_empty() {
            return None;
        }
        let binders = bucket.paint_property_binders.get(&cx.base.style.base().id)?;
        self.build_tile(cx, render_data, binders, &render_data.layer.paint, passes)
    }

    /// Pushes the frame's draws of the layer, those of each of its tiles.
    fn prepare(
        &mut self,
        cx: &mut PrepareCx<'_, '_, Self>,
        render_tiles: &[FrameTile<'_, RenderLineLayer>],
        out: &mut Draws,
    ) {
        self.dashes.upload(&mut cx.res);
        let paint = &cx.values.evaluated.paint;
        let raised = cx.base.raised;
        let opacity = *paint.line_layer_opacity.uniform();
        let blend = *paint.line_layer_blend.uniform();
        let shadow = cx.frame.shadow.as_deref().filter(|_| raised);
        let map = shadow.map(FrameShadow::map);
        let mut casts = false;
        let depth_passes = DepthPasses::new(paint, cx.base.writes_late_depth, cx.frame);
        // On targets that can't share depth with a composite, a normal
        // blend can still test depth by applying opacity per fragment.
        let direct = raised && !cx.frame.composites_with_frame_depth && blend == LayerBlendType::Normal;
        let frame_depth = raised && cx.frame.composites_with_frame_depth;
        let composite = Composite::of(opacity, blend).filter(|_| !direct);
        out.main().composite(composite.map(|c| Composite { frame_depth, ..c }));

        let passes = render_passes(cx.values);
        let can_tile_clip = !raised
            && cx.res.caps().shader_tile_clip
            && !cx.frame.is_drape()
            && !cx.frame.view.is_globe()
            && !cx.frame.terrain;
        for tile in render_tiles {
            if tile.mask().is_empty() {
                continue;
            }
            let tile_id = tile.draw_id();
            let tile_clip = can_tile_clip && tile.mask().is_whole();

            let Some(render_data) = tile.data_for_any_pass(passes) else {
                continue;
            };
            let bucket = render_data.bucket;
            let Some(binders) = bucket.paint_property_binders.get(&cx.base.style.base().id) else {
                continue;
            };

            let Some((changes, cached)) = cx.tiles.take_changes(&tile.id()) else {
                continue;
            };
            let res = &mut cx.res;
            if let (Some(cache), Some(ground)) = (&mut cached.ground, cx.frame.ground.as_deref())
                && let Some(binding) = bucket.mesh.on_ground(cache, res, ground, tile_id.to_unwrapped())
            {
                for mesh in cached.meshes() {
                    mesh.bind_vertices(res, &binding);
                }
            }
            if !raised {
                cached.mesh.set_shader_define(res, programs::TILE_CLIP, tile_clip);
            }
            cached.receive(res, map);
            if changes.paint
                && let Some(rows) = &cached.rows
            {
                rows.update(res, &binders.interleaved_vertex_buffer);
            }
            let shadow_only = tile.shadow_only();
            let clips = tile_clips(if raised { tile.mask() } else { &TileMask::Whole });
            let frame_tile = *tile;
            let tile = LineUniformTile { tile_id: tile_id.to_unwrapped(), bucket: render_data, binders };
            let transform = TileTransform {
                translate: *paint.line_translate.uniform(),
                anchor: *paint.line_translate_anchor.uniform(),
                matrix: if raised && !cx.frame.terrain { TileMatrix::NearClipped } else { TileMatrix::Main },
            };
            let receiver =
                shadow.filter(|_| cached.map_aligned).map_or_default(|s| s.tile_receiver(&tile.tile_id, transform));
            if let Some(blocks) = self.uniforms(&cx.values.evaluated, &tile, cached, cx.frame, res, receiver) {
                // Keep zero-height lines above the globe and a stroke
                // above the depth of a casing drawn before a volume.
                let projection = if !raised && transform.translate == [0.0, 0.0] {
                    frame_tile.base_projection_ubo(cx.frame)
                } else {
                    let bias = if raised { -SCENE_DEPTH_SETBACK } else { 0.0 };
                    tile_projection_ubo_with_depth(&tile.tile_id, cx.frame, transform, raised, bias)
                };
                // The draws draw in the order their meshes were made.
                let draw = Draw {
                    order: cached.mesh.seq(),
                    opaque: cached.passes.contains(Pass::Opaque),
                    clip: !raised && !tile_clip,
                    depth: if raised { Depth::Volume { mask: DepthMaskType::ReadOnly } } else { Draw::DEFAULT.depth },
                };
                if let Some(atlases) = &cached.atlases {
                    for mesh in cached.meshes() {
                        atlases.bind(mesh, res, cx.frame);
                    }
                }
                if !shadow_only {
                    blocks.push(out.main(), &cached.mesh, tile_id, &projection, draw, &clips);
                }
                let depth = Depth::Volume { mask: DepthMaskType::ReadWrite };
                if cached.map_aligned
                    && let (Some(shadow), Some(caster)) = (depth_passes.shadow, &cached.depth)
                {
                    let projection = shadow.caster_projection(&tile.tile_id, transform);
                    let cast = Draw { order: caster.seq(), opaque: true, depth, ..draw };
                    blocks.push(out.shadow(), caster, tile_id, &projection, cast, &clips);
                    casts = true;
                }
                if depth_passes.scene
                    && !shadow_only
                    && let Some(mesh) = &cached.depth
                {
                    let projection = tile_projection_ubo_with_depth(&tile.tile_id, cx.frame, transform, true, 0.0);
                    blocks.push(out.late_depth(), mesh, tile_id, &projection, Draw { depth, ..draw }, &clips);
                }
            }
        }

        let props = Self::props(&cx.values.evaluated, raised, if direct { opacity } else { 1.0 }, cx.frame);
        if let Some(shadow) = shadow {
            let receiver = shadow.frame_receiver();
            let [row0, row1, row2] = receiver.globe_rows;
            let params = shadow.params();
            let block = LineShadowUBO {
                intensity: params.intensity,
                ground_darkening: params.ground_darkening,
                depth_bias: params.depth_bias,
                penumbra: params.penumbra,
                flat_z: receiver.flat_z,
                row0,
                row1,
                row2,
            };
            out.main().block(&block);
        }
        if casts {
            out.shadow().block(&LineEvaluatedPropsUBO { line_pass: LinePass::ShadowDepth as u32, ..props });
        }
        out.main().block(&props);
        if depth_passes.scene {
            out.late_depth().block(&LineEvaluatedPropsUBO { line_pass: LinePass::SceneDepth as u32, ..props });
        }
    }

    fn wants_update(&self, values: &LayerValues<Line>) -> bool {
        !self.dashes.is_empty()
            || (values.transitioning.line_pattern.is_undefined()
                && (!values.transitioning.line_dasharray.is_undefined()
                    || values.transitioning.line_dasharray.has_transition()))
    }

    /// Adds the dash patterns of the tiles' buckets to the layer's dash
    /// textures, then the layer's own, which the encode draws a dashed tile
    /// with when its bucket has no per-feature patterns, and drops the
    /// textures of the patterns that it added before and not now. A layer
    /// with a `line-pattern` draws no dashes.
    fn update(&mut self, cx: UpdateCx<'_, '_, Self>, tiles: &[FrameTile<'_, RenderLineLayer>]) {
        if !cx.values.transitioning.line_pattern.is_undefined() {
            self.dashes.drop_unused();
            return;
        }
        let layer_dasharray = cx.values.evaluated.paint.line_dasharray.faded();
        let layer_id = cx.values.style.base().id.as_str();
        for tile in tiles {
            let Some(bucket) = tile.data() else {
                continue;
            };
            let laid_out = &bucket.layer.paint.line_dasharray;
            let dasharray = laid_out.faded();
            let has_from = !dasharray.from.is_empty();
            if !has_from && laid_out.is_constant() {
                continue;
            }
            let cap = dash_pattern_cap(bucket.bucket);
            if has_from {
                self.dashes.add(dasharray.from, dasharray.to, cap);
            }
            // A dashed draw asks for the layer's pattern even where it is empty.
            let per_feature = bucket
                .bucket
                .paint_property_binders
                .get(layer_id)
                .is_some_and(|binders| binders.line_dasharray.atlas().is_some());
            if !per_feature {
                self.dashes.add(layer_dasharray.from, layer_dasharray.to, cap);
            }
        }
        self.dashes.drop_unused();
    }

    // query
    fn hit(
        &self,
        values: &LayerValues<Line>,
        region: &QueryRegion<'_>,
        feature: &dyn mln_style::feature::GeometryTileFeature,
        geometry: mln_style::feature::GeometryRef<'_>,
        feature_state: &mln_style::feature::FeatureState,
    ) -> Hit {
        let QueryRegion { geometry: query_geometry, view, pixels_to_tile_units, .. } = *region;
        let zoom = view.zoom();
        let evaluated = &values.evaluated.paint;
        let offset = evaluated.line_offset.evaluate_shown(&EvaluationContext::with_zoom_feature_state(
            zoom,
            Some(feature),
            Some(feature_state),
        ));
        let width = Self::line_width(evaluated, feature, zoom, feature_state);
        if let Some((mode, meters)) = geometry.heights() {
            return super::query::hit(values, region, feature, geometry, mode, meters, width, offset);
        }
        let offset = offset * pixels_to_tile_units;
        let half_width = width / 2.0 * pixels_to_tile_units;

        // Translate query geometry
        let translated_query_geometry = mln_engine::query::translate_query_geometry(
            query_geometry,
            *evaluated.line_translate.uniform(),
            *evaluated.line_translate_anchor.uniform(),
            -view.bearing_rad() as f32,
            pixels_to_tile_units,
        );
        let query = translated_query_geometry.as_ref().unwrap_or(query_geometry);

        // Apply offset to geometry
        if offset != 0.0 && !geometry.is_empty() {
            return mln_engine::geo::intersection_tests::polygon_intersects_buffered_multi_line(
                query,
                &offset_line(geometry, f64::from(offset)),
                half_width,
            )
            .into();
        }

        mln_engine::geo::intersection_tests::polygon_intersects_buffered_multi_line(query, geometry, half_width).into()
    }
}

fn line_type(has_dasharray: bool, has_pattern: bool, has_gradient: bool) -> LineType {
    match (has_dasharray, has_pattern, has_gradient) {
        (true, _, true) => LineType::GradientSdf,
        (true, _, false) => LineType::Sdf,
        (_, true, _) => LineType::Pattern,
        (_, _, true) => LineType::Gradient,
        _ => LineType::Simple,
    }
}

/// The vertex layout and projection used by a line draw.
#[derive(Clone, Copy, PartialEq, Eq)]
enum LineShape {
    Flat,
    Map,
    Viewport,
}

fn line_key(
    res: &mut Resources<'_>,
    line_type: LineType,
    uniforms: Uniforms,
    source_only: bool,
    projection: ProjectionVariant,
    shape: LineShape,
) -> ShaderKey {
    let choose = |texture, buffer| if res.caps().binds_vertex_buffers { buffer } else { texture };
    let program = match (line_type, shape == LineShape::Viewport) {
        (LineType::Sdf | LineType::GradientSdf, false) => choose(&programs::LINE_SDF, &programs::LINE_SDF_BUFFER),
        (LineType::Sdf | LineType::GradientSdf, true) => {
            choose(&programs::LINE_SDF_VIEWPORT, &programs::LINE_SDF_VIEWPORT_BUFFER)
        }
        (LineType::Pattern, false) => choose(&programs::LINE_PATTERN, &programs::LINE_PATTERN_BUFFER),
        (LineType::Pattern, true) => choose(&programs::LINE_PATTERN_VIEWPORT, &programs::LINE_PATTERN_VIEWPORT_BUFFER),
        (_, false) => choose(&programs::LINE, &programs::LINE_BUFFER),
        (_, true) => choose(&programs::LINE_VIEWPORT, &programs::LINE_VIEWPORT_BUFFER),
    };
    // Vertex heights already include any ground displacement.
    let projection = ProjectionVariant::new(projection.is_globe(), false);
    let mut key = res.shader_key(program, uniforms, projection);
    if source_only && key.includes(Variants::PerVertex) {
        key = key.with_define(programs::SOURCE_ROWS);
    }
    if matches!(line_type, LineType::Gradient | LineType::GradientSdf) {
        key = key.with_define(programs::LINE_GRADIENT);
    }
    if shape != LineShape::Flat {
        key = key.with_define(programs::LINE_HEIGHT);
    } else if shader_tile_clip(res.caps(), projection) {
        key = key.with_define(programs::TILE_CLIP);
    }
    key
}

/// The tile ID, bucket data and binders used to build a line tile's uniforms.
struct LineUniformTile<'a> {
    tile_id: UnwrappedTileID,
    bucket: TileData<'a, RenderLineLayer>,
    binders: &'a LineBinders,
}

impl RenderLineLayer {
    /// The draw of the tile's `bucket`, laid out with `evaluated`, in
    /// `passes`, if the layer has what it draws with.
    fn build_tile(
        &mut self,
        cx: &mut TileCx<'_, '_, Self>,
        tile_bucket: TileData<'_, RenderLineLayer>,
        binders: &LineBinders,
        evaluated: &LinePaintProperties<PossiblyEvaluated>,
        passes: Passes,
    ) -> Option<LineTile> {
        // A camera-facing ribbon has no fixed footprint under the light.
        let map_aligned = cx.base.raised && tile_bucket.bucket.heights.is_some() && !tile_bucket.bucket.mesh.viewport();
        let needs_depth = DepthPasses::needs_mesh(cx, map_aligned);
        let res = &mut cx.res;
        let (bucket, geometry) = (tile_bucket.bucket, tile_bucket.geometry());
        let uniforms = binders.row_uniforms(evaluated);

        // A pattern disables the dash array.
        let has_pattern = !cx.values.transitioning.line_pattern.is_undefined();
        let has_dasharray = !has_pattern
            && (!evaluated.line_dasharray.is_constant() || !evaluated.line_dasharray.faded().from.is_empty());
        // A constant dash array's texture is the layer's, bound with the
        // draw's uniforms.
        let dash_texture = if has_dasharray && !evaluated.line_dasharray.is_constant() {
            Some(dash_atlas_texture(res, binders)?)
        } else {
            None
        };
        let has_gradient = !cx.values.transitioning.line_gradient.value().is_undefined();
        let line_type = line_type(has_dasharray, has_pattern, has_gradient);

        let mut textures = Textures::default();
        let mut atlases = None;
        match line_type {
            LineType::GradientSdf => {
                textures[IMAGE_SLOT] = dash_texture;
                textures[SDF_RAMP_SLOT] = Some(self.color_ramp_texture(res, cx.values, bucket)?);
            }
            LineType::Sdf => textures[IMAGE_SLOT] = dash_texture,
            LineType::Pattern => {
                let icons = Some(tile_bucket.atlas_textures()).filter(|atlases| atlases.icon().is_some())?;
                atlases = Some(AtlasBinding::pattern(icons, IMAGE_SLOT, true));
            }
            LineType::Gradient => textures[LINE_RAMP_SLOT] = Some(self.color_ramp_texture(res, cx.values, bucket)?),
            LineType::Simple => {}
        }
        let shape = match &bucket.mesh {
            LineMesh::Viewport { .. } => LineShape::Viewport,
            LineMesh::Map { .. } if cx.base.raised => LineShape::Map,
            LineMesh::Map { .. } => LineShape::Flat,
        };
        let shader = line_key(res, line_type, uniforms, binders.source_rows(), cx.base.projection_variant, shape);
        if let Some(atlases) = &atlases {
            textures = atlases.textures(&shader);
        }

        let path =
            if has_dasharray || has_pattern { Some(bucket_vertices(geometry, bucket.path.as_ref()?)?) } else { None };
        let gradient = matches!(line_type, LineType::Gradient | LineType::GradientSdf);
        // A gradient has a ramp only where the bucket has clipped lines,
        // whose progress it moved.
        let progress = if gradient { Some(bucket_vertices(geometry, &bucket.progress)?) } else { None };
        // A change of terrain projection retires the tile. Without terrain
        // both modes can bind the source heights for the life of the mesh.
        let terrain =
            cx.frame.ground.is_some() && bucket.heights.as_ref().is_some_and(|h| h.mode == HeightMode::Ground);
        let (layout, height, dynamic) = match &bucket.mesh {
            LineMesh::Map { vertices, positions } => {
                let layout = VertexBinding::of::<LineLayoutVertex>(&bucket_vertices(geometry, vertices)?);
                let dynamic = terrain && !positions.is_moved();
                let height = if !cx.base.raised || dynamic {
                    None
                } else {
                    let buffer = if bucket.heights.is_none() {
                        // Older flat tiles can remain visible while a source becomes raised.
                        res.vertices(&vec![0.0; vertices.len()])
                    } else if positions.is_moved() {
                        derived_vertices(geometry, positions)?
                    } else {
                        res.vertices(&positions.data().iter().map(|p| p.z).collect::<Vec<_>>())
                    };
                    Some(height_binding(&buffer, "height"))
                };
                (layout, height, dynamic)
            }
            LineMesh::Viewport { vertices, corners } => {
                let layout = VertexBinding::of::<ViewportVertex>(&bucket_vertices(geometry, vertices)?);
                let dynamic = terrain && !corners.is_moved();
                let height = if dynamic {
                    None
                } else {
                    let buffer = if corners.is_moved() {
                        derived_vertices(geometry, corners)?
                    } else {
                        res.vertices(&viewport_heights(&corners.data(), |_| 0.0))
                    };
                    Some(VertexBinding::of::<ViewportHeights>(&buffer))
                };
                (layout, height, dynamic)
            }
        };
        let ground = dynamic.then(Box::<GroundHeights>::default);
        let mut vertices: Vec<_> = [layout]
            .into_iter()
            .chain(path.as_ref().map(VertexBinding::of::<LinePathVertex>))
            .chain(progress.as_ref().map(VertexBinding::of::<LineProgressVertex>))
            .chain(height)
            .collect();
        let rows = if shader.includes(Variants::PerVertex) {
            vertices.push(VertexBinding::of::<FeatureRowVertex>(&bucket_vertices(geometry, &bucket.features)?));
            Some(FeatureRows::upload(res, geometry, &binders.interleaved_vertex_buffer)?)
        } else {
            None
        };
        let indexes = bucket_indexes(geometry, &bucket.triangles)?;
        let color_mode =
            if passes == Passes::only(Pass::Translucent) { ColorMode::alpha_blended() } else { ColorMode::unblended() };
        let desc = MeshDesc {
            shader,
            color_mode,
            cull_face_mode: CullFaceMode::disabled(),
            mode: DrawMode::Triangles(),
            vertices,
            vertex_count: if bucket.segments.is_empty() { 0 } else { bucket.mesh.len() },
            instances: None,
            indexes,
            ranges: bucket.segments.iter().map(SegmentBase::range).collect(),
            textures,
        };
        let depth = needs_depth.then(|| res.mesh(MeshDesc { color_mode: ColorMode::disabled(), ..desc.clone() }));
        let mesh = res.mesh(desc);
        let color_ramp_version = gradient.then_some(self.color_ramp_version);
        if let Some(rows) = &rows {
            rows.bind(res, &mesh, ROW_BUFFER, ROW_TEXTURE);
            if let Some(depth) = &depth {
                rows.bind(res, depth, ROW_BUFFER, ROW_TEXTURE);
            }
        }
        Some(LineTile {
            mesh,
            rows,
            row_layout: binders.row_layout(has_pattern),
            depth,
            map_aligned,
            shadow_map: None,
            ground,
            atlases,
            line_type,
            passes,
            dash_cap: dash_pattern_cap(bucket),
            color_ramp_version,
        })
    }

    /// The texture of the color ramp of `values` for the clipped lines of
    /// `bucket`: a row for each part of a whole line that its clipped lines
    /// are, which covers only that part, so that a long line keeps the
    /// ramp's detail. `None` where the ramp is undefined, the bucket has no
    /// clipped lines, or has more than a texture has rows. A `step` ramp's
    /// texels don't blend, and it has [`step_ramp_width`] of them a row.
    fn color_ramp_texture(
        &self,
        res: &mut Resources<'_>,
        values: &LayerValues<Line>,
        bucket: &LineBucket,
    ) -> Option<Texture> {
        if bucket.clips.is_empty() {
            return None;
        }
        let max_texture_size = res.caps().max_texture_size;
        if bucket.clips.len() > max_texture_size as usize {
            warn_too_many_clips(bucket.clips.len(), max_texture_size);
            return None;
        }
        let color_value = values.transitioning.line_gradient.value();
        let steps = color_ramp_steps(color_value);
        let width = if steps {
            step_ramp_width(bucket.max_clip_length, bucket.overscaling, max_texture_size)
        } else {
            BLENDED_RAMP_WIDTH
        };
        let image = color_ramp_rows(
            color_value,
            width,
            &bucket.clips,
            self.color_ramp_state.global_state(),
            self.color_ramp_state.camera(),
        )?;
        let sampler = SamplerState {
            filter: if steps { TextureFilterType::Nearest } else { TextureFilterType::Linear },
            wrap_u: TextureWrapType::Clamp,
            wrap_v: TextureWrapType::Clamp,
            ..Default::default()
        };
        Some(res.image_texture(Rc::new(image), sampler))
    }

    /// The blocks and the projection of `cached`, the draw of `tile`, with the
    /// layer's values `layer`: the interpolation of the layer's
    /// values, and where its patterns are, in textures of `res`. A dashed draw
    /// of a constant dash array takes the layer's texture of it here; `None`
    /// where it has none yet, and doesn't draw.
    fn uniforms(
        &self,
        layer: &EvaluatedLayer<Line>,
        tile: &LineUniformTile<'_>,
        cached: &LineTile,
        frame: &LayerFrame<'_>,
        res: &mut Resources<'_>,
        receiver: mln_engine::draw::shadow::ShadowTileReceiver,
    ) -> Option<LineBlocks> {
        let LineUniformTile { tile_id, bucket: tile_bucket, binders } = *tile;
        let line_atlas = &self.dashes;
        let evaluated = &layer.paint;
        let crossfade = layer.crossfade;
        let state = frame.view;
        let zoom = state.zoom() as f32;
        let int_zoom = state.integer_zoom();
        let pixel_scale = frame.pixel_scale() as f32;

        let ratio = pixel_scale / tile_id.pixels_to_tile_units(1.0, zoom);
        let ramp_height = tile_bucket.bucket.clips.len() as f32;

        let blocks = match cached.line_type {
            LineType::Simple | LineType::Gradient => LineBlocks::Simple(LineDrawableUBO {
                tile_part: [0.0; 4],
                tile_mask_0: [0; 4],
                tile_mask_1: [0; 4],
                shadow_flat: receiver.flat,
                shadow_globe: receiver.globe,
                ratio,
                color_t: binders.line_color.interpolation_factor(zoom),
                blur_t: binders.line_blur.interpolation_factor(zoom),
                opacity_t: binders.line_opacity.interpolation_factor(zoom),
                gapwidth_t: binders.line_gap_width.interpolation_factor(zoom),
                offset_t: binders.line_offset.interpolation_factor(zoom),
                width_t: binders.line_width.interpolation_factor(zoom),
                ramp_height,
                row_layout: cached.row_layout,
                pad1: 0.0,
                pad2: 0.0,
                pad3: 0.0,
            }),
            LineType::Pattern => {
                let texture_size =
                    cached.mesh.texture(res, IMAGE_SLOT).map_or_default(|texture| res.texture_size(texture));
                let drawable = LinePatternDrawableUBO {
                    tile_part: [0.0; 4],
                    tile_mask_0: [0; 4],
                    tile_mask_1: [0; 4],
                    shadow_flat: receiver.flat,
                    shadow_globe: receiver.globe,
                    ratio,
                    blur_t: binders.line_blur.interpolation_factor(zoom),
                    opacity_t: binders.line_opacity.interpolation_factor(zoom),
                    gapwidth_t: binders.line_gap_width.interpolation_factor(zoom),
                    offset_t: binders.line_offset.interpolation_factor(zoom),
                    width_t: binders.line_width.interpolation_factor(zoom),
                    pattern_from_t: binders.line_pattern.interpolation_factor(zoom).0,
                    pattern_to_t: binders.line_pattern.interpolation_factor(zoom).1,
                    floorwidth_t: binders.line_floor_width.interpolation_factor(zoom),
                    row_layout: cached.row_layout,
                    pad2: 0.0,
                    pad3: 0.0,
                };
                let pattern = evaluated.line_pattern.faded();
                let tlbr = |id: &str| tile_bucket.pattern(id).map_or([0.0; 4], |position| cast_tlbr(position.tlbr()));
                let tile_props = LinePatternTilePropsUBO {
                    pattern_from: tlbr(pattern.from.id()),
                    pattern_to: tlbr(pattern.to.id()),
                    scale: [
                        1.0 / tile_id.pixels_to_tile_units(1.0, f32::from(int_zoom)),
                        crossfade.from_scale,
                        crossfade.to_scale,
                        crossfade.t,
                    ],
                    texsize: [texture_size.width as f32, texture_size.height as f32],
                    pad1: 0.0,
                    pad2: 0.0,
                };
                LineBlocks::Pattern(drawable, tile_props)
            }
            LineType::Sdf | LineType::GradientSdf => {
                let tile_ratio = |scale: f32| 1.0 / tile_id.pixels_to_tile_units(scale, f32::from(int_zoom));
                let sdf = if let Some(atlas) = binders.line_dasharray.atlas() {
                    // Per-feature patterns don't fade from the zoom before:
                    // both samples are of this zoom's pattern, at the
                    // cross-fade's two scales.
                    let atlas_size = atlas.image().size;
                    let min_scale = crossfade.from_scale.min(crossfade.to_scale);
                    SdfPatterns {
                        patternscale_a: [tile_ratio(crossfade.from_scale), 0.0],
                        patternscale_b: [tile_ratio(crossfade.to_scale), 0.0],
                        tex_y_b: 0.0,
                        tex_y_a_or_atlas_height: atlas_size.height as f32,
                        sdfgamma: atlas_size.width as f32 / (min_scale * 256.0 * frame.pixel_ratio) / 2.0,
                    }
                } else {
                    let dasharray = evaluated.line_dasharray.faded();
                    let dash_pattern = line_atlas.get(dasharray.from, dasharray.to, cached.dash_cap)?;
                    let texture = dash_pattern.texture()?;
                    for mesh in cached.meshes() {
                        mesh.set_texture(res, IMAGE_SLOT, Some(texture));
                    }

                    let pos_a = dash_pattern.from();
                    let pos_b = dash_pattern.to();
                    let width_a = pos_a.width * crossfade.from_scale;
                    let width_b = pos_b.width * crossfade.to_scale;
                    let min_width = if width_b < width_a { width_b } else { width_a };
                    SdfPatterns {
                        patternscale_a: [tile_ratio(width_a), -pos_a.height / 2.0],
                        patternscale_b: [tile_ratio(width_b), -pos_b.height / 2.0],
                        tex_y_a_or_atlas_height: pos_a.y,
                        tex_y_b: pos_b.y,
                        sdfgamma: dash_pattern.size().width as f32 / (min_width * 256.0 * frame.pixel_ratio) / 2.0,
                    }
                };

                let drawable = LineSDFDrawableUBO {
                    tile_part: [0.0; 4],
                    tile_mask_0: [0; 4],
                    tile_mask_1: [0; 4],
                    shadow_flat: receiver.flat,
                    shadow_globe: receiver.globe,
                    patternscale_a: sdf.patternscale_a,
                    patternscale_b: sdf.patternscale_b,
                    tex_y_a_or_atlas_height: sdf.tex_y_a_or_atlas_height,
                    tex_y_b: sdf.tex_y_b,
                    ratio,
                    color_t: binders.line_color.interpolation_factor(zoom),
                    blur_t: binders.line_blur.interpolation_factor(zoom),
                    opacity_t: binders.line_opacity.interpolation_factor(zoom),
                    gapwidth_t: binders.line_gap_width.interpolation_factor(zoom),
                    offset_t: binders.line_offset.interpolation_factor(zoom),
                    width_t: binders.line_width.interpolation_factor(zoom),
                    floorwidth_t: binders.line_floor_width.interpolation_factor(zoom),
                    row_layout: cached.row_layout,
                    ramp_height,
                };
                let tile_props = LineSDFTilePropsUBO { sdfgamma: sdf.sdfgamma, mix: crossfade.t, pad1: 0.0, pad2: 0.0 };
                LineBlocks::Sdf(drawable, tile_props)
            }
        };
        Some(blocks)
    }

    /// The block of the layer's values that its draws share.
    fn props(
        layer: &EvaluatedLayer<Line>,
        raised: bool,
        raised_opacity: f32,
        frame: &LayerFrame<'_>,
    ) -> LineEvaluatedPropsUBO {
        let evaluated = &layer.paint;
        LineEvaluatedPropsUBO {
            color: evaluated.line_color.uniform().to_premultiplied(),
            blur: *evaluated.line_blur.uniform(),
            opacity: *evaluated.line_opacity.uniform(),
            gapwidth: *evaluated.line_gap_width.uniform(),
            offset: *evaluated.line_offset.uniform(),
            width: *evaluated.line_width.uniform(),
            floorwidth: *evaluated.line_floor_width.uniform(),
            lighting_mix: if raised {
                frame.light.resolved_ground_lighting_mix(*evaluated.line_lighting_mix.uniform())
            } else {
                crate::layers::layer_lighting_mix(frame, *evaluated.line_lighting_mix.uniform())
            },
            raised_opacity,
            line_pass: LinePass::Color as u32,
            pad1: 0.0,
            pad2: 0.0,
            pad3: 0.0,
        }
    }
}

#[cfg(test)]
mod tests {
    use mln_style::geometry::Point;

    use super::*;

    /// A positive offset is to the line's right, y down, even between points
    /// farther apart than an `i16` holds, and stops at the edge of its range.
    #[test]
    fn a_line_offsets_to_its_right_across_the_tile_coordinate_range() {
        let cases = [
            ([(-20, 0), (20, 0)], 10.0, [(-20, 10), (20, 10)]),
            ([(-20_000, 0), (20_000, 0)], 10.0, [(-20_000, 10), (20_000, 10)]),
            ([(0, 32_760), (100, 32_760)], 10.0, [(0, i16::MAX), (100, i16::MAX)]),
        ];
        for (line, offset, offset_line_points) in cases {
            let rings: mln_style::feature::GeometryCollection =
                vec![line.iter().map(|&(x, y)| Point::new(x, y)).collect()].into();
            let expected: Vec<Point<i16>> = offset_line_points.iter().map(|&(x, y)| Point::new(x, y)).collect();
            assert_eq!(offset_line(&rings, offset), [expected], "{line:?} by {offset}");
        }
    }

    #[test]
    fn a_step_ramp_is_as_wide_as_a_device_allows() {
        assert_eq!(step_ramp_width(0.0, 1, 16384), BLENDED_RAMP_WIDTH);
        assert_eq!(step_ramp_width(f64::from(EXTENT), 1, 16384), 1024);
        assert_eq!(step_ramp_width(f64::from(EXTENT), 4, 16384), 4096);
        assert_eq!(step_ramp_width(f64::from(EXTENT), 1 << 20, 16384), 16384);
        assert_eq!(step_ramp_width(f64::INFINITY, 1, 4096), 4096);
        assert_eq!(step_ramp_width(f64::NAN, 1, 4096), BLENDED_RAMP_WIDTH);
        assert_eq!(step_ramp_width(f64::from(EXTENT), 1, 100), 100);
    }
}
