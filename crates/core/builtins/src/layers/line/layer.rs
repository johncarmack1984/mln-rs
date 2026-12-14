use std::rc::Rc;
use std::sync::Once;

use mln_engine::draw::projection::{TileTransform, tile_projection_ubo};
use mln_engine::draw::{
    Composite, Draw, Draws, Group, LayerFrame, Mesh, MeshDesc, Pass, Passes, Resources, Texture, Textures, Uniforms,
    VertexBinding, refresh_paint_attributes,
};
use mln_engine::layer::binders::PaintBinders as _;
use mln_engine::layer::{
    EvaluateCx, EvaluatedLayer, Evaluation, Features, FrameTile, Hit, Layer, LayerValues, OnTerrain, PrepareCx,
    QueryRegion, ShadersCx, TileCx, TileData, UpdateCx, bucket_indexes, bucket_vertices, paint_vertices,
};
use mln_engine::tile::{OverscaledTileID, UnwrappedTileID};
use mln_gfx::gpu::{ShaderKey, TextureFormat};
use mln_gfx::projection_variant::ProjectionVariant;
use mln_gfx::shaders::bindings::TextureSlot;
use mln_gfx::shaders::layer_ubo::ProjectionUBO;
use mln_gfx::shaders::program::Program;
use mln_gfx::texture2d::SamplerState;
use mln_gfx::types::{TextureFilterType, TextureWrapType};
use mln_gfx::{ColorMode, CullFaceMode, DrawMode};
use mln_style::StyleValue as _;
use mln_style::color::Color;
use mln_style::constants::{EXTENT, TILE_SIZE_D};
use mln_style::expression::EvaluationContext;
use mln_style::layer::ErasedLayerStyle as _;
use mln_style::layers::Line;
use mln_style::layers::line_layer_properties::LinePaintProperties;
use mln_style::property::color_ramp::ColorRampPropertyValue;
use mln_style::property::stage::PossiblyEvaluated;
use mln_style::types::{LineCapType, TranslateAnchorType};

use crate::layers::atlas_binding::AtlasBinding;
use crate::layers::color_ramp::{BLENDED_RAMP_WIDTH, ColorRampState, color_ramp_rows};
use crate::layers::line::bucket::{LineBinders, LineBucket};
use crate::layers::line::dashes::{LineAtlas, LinePatternCap};
use crate::layers::line::mesh::{LineLayoutVertex, LineProgressVertex};
use crate::layers::line::programs;
use crate::layers::line::ubo::{
    LineDrawableUBO, LineEvaluatedPropsUBO, LineGradientDrawableUBO, LinePatternDrawableUBO, LinePatternTilePropsUBO,
    LineSDFDrawableUBO, LineSDFTilePropsUBO,
};
use crate::layers::pattern_layout::{LineLayoutSpec, PatternLayout};
use crate::layers::segments::SegmentBase;
use crate::layers::shader_tile_clip;
use crate::log_target;

/// The slots of the programs' textures that the draws bind.
const DASH_SLOT: TextureSlot = programs::LINE_GRADIENT_SDF.texture_slot("image_dash");
const IMAGE_SLOT: TextureSlot = programs::LINE_PATTERN.texture_slot("image");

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

/// What the layer keeps of a tile: the draw of its bucket's lines, as it was
/// built for the bucket.
pub(crate) struct LineTile {
    /// The lines' mesh.
    mesh: Mesh,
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

/// The blocks of a draw, of the program of its line type.
enum LineBlocks {
    Simple(LineDrawableUBO),
    Gradient(LineGradientDrawableUBO),
    Pattern(LinePatternDrawableUBO, LinePatternTilePropsUBO),
    Sdf(LineSDFDrawableUBO, LineSDFTilePropsUBO),
}

impl LineBlocks {
    /// Pushes `draw` of `mesh` of the tile `tile`, with the blocks and
    /// `projection`, into `group`.
    fn push(self, group: &mut Group, mesh: &Mesh, tile: OverscaledTileID, projection: &ProjectionUBO, draw: Draw) {
        match self {
            LineBlocks::Simple(drawable) => group.push_at(mesh, tile, projection, draw, drawable),
            LineBlocks::Gradient(drawable) => group.push_at(mesh, tile, projection, draw, drawable),
            LineBlocks::Pattern(drawable, props) => group.push_at(mesh, tile, projection, draw, (drawable, props)),
            LineBlocks::Sdf(drawable, props) => group.push_at(mesh, tile, projection, draw, (drawable, props)),
        };
    }
}

/// Where a dash draw samples its patterns. Where the dash array differs by
/// feature, the shaders divide the scales' x and the gamma by each pattern's
/// length.
struct SdfPatterns {
    patternscale_a: [f32; 2],
    patternscale_b: [f32; 2],
    tex_y_a: f32,
    tex_y_b: f32,
    atlas_height: f32,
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
    let texture = res.texture(TextureFormat::A8Unorm, sampler);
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
        let line_width = evaluated.line_width.evaluate(&EvaluationContext::with_zoom_feature_state(
            zoom,
            Some(feature),
            Some(feature_state),
        ));
        let gap_width = evaluated.line_gap_width.evaluate(&EvaluationContext::with_zoom_feature_state(
            zoom,
            Some(feature),
            Some(feature_state),
        ));
        if gap_width == 0.0 { line_width } else { gap_width + 2.0 * line_width }
    }
}

// query
fn offset_line(
    rings: &mln_style::feature::GeometryCollection,
    offset: f64,
) -> Vec<mln_style::feature::GeometryCoordinates> {
    use mln_engine::geo::math::{perp, unit};
    use mln_style::geometry::Point;

    debug_assert!(offset != 0.0);
    debug_assert!(!rings.is_empty());

    let sub =
        |a: Point<i16>, b: Point<i16>| Point::new(f64::from(a.x) - f64::from(b.x), f64::from(a.y) - f64::from(b.y));

    let zero = Point::new(0.0, 0.0);
    let mut new_rings = Vec::with_capacity(rings.len());
    for ring in rings.iter() {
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
        if self.color_ramp_state.update(cx.values.transitioning.line_gradient.value(), cx.parameters) {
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
        Evaluation { drapes_by_bearing, ..evaluation }
    }

    /// A tile's draw stays while it draws in the layer's passes and, of a
    /// gradient, its ramp is of the layer's color ramp.
    fn keeps(&self, values: &LayerValues<Line>, tile: &LineTile) -> bool {
        tile.passes == render_passes(values)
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
        let (_, program) = line_program(has_dasharray, has_pattern, has_gradient);
        let key = line_key(&mut cx.res, program, LineBinders::uniforms(paint), cx.projection);
        cx.add(key);
        if !shader_tile_clip(cx.res.caps(), cx.projection) {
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
        out.main().composite(Composite::of(*paint.line_layer_opacity.uniform(), *paint.line_layer_blend.uniform()));

        let passes = render_passes(cx.values);
        let tile_clip = cx.res.caps().shader_tile_clip
            && !cx.frame.is_drape()
            && !cx.frame.view.is_globe()
            && !cx.frame.terrain
            && !cx.has_clip_occluders()
            && crate::layers::tiles_are_disjoint(render_tiles.iter().map(|tile| tile.draw_id().to_unwrapped()));
        for tile in render_tiles {
            let tile_id = tile.draw_id();

            let Some(render_data) = tile.data_for_any_pass(passes) else {
                continue;
            };
            let bucket = render_data.bucket;
            let Some(binders) = bucket.paint_property_binders.get(&cx.base.style.base().id) else {
                continue;
            };
            let evaluated = &render_data.layer.paint;

            let Some((changes, cached)) = cx.tiles.take_changes(&tile.id()) else {
                continue;
            };
            let res = &mut cx.res;
            cached.mesh.set_shader_define(res, programs::TILE_CLIP, tile_clip);
            refresh_paint_attributes(&cached.mesh, res, changes, |res| {
                let buffer = &binders.interleaved_vertex_buffer;
                let paint = paint_vertices(res, render_data.geometry(), buffer, binders.depends_on_feature_state());
                binders.paint(evaluated, paint.as_ref()).vertices
            });
            let tile = LineUniformTile { tile_id: tile_id.to_unwrapped(), bucket: render_data, binders };
            if let Some((blocks, projection)) = self.uniforms(&cx.values.evaluated, &tile, cached, cx.frame, res) {
                // The draws draw in the order their meshes were made.
                let draw = Draw {
                    order: cached.mesh.seq(),
                    opaque: cached.passes.contains(Pass::Opaque),
                    clip: !tile_clip,
                    ..Draw::DEFAULT
                };
                if let Some(atlases) = &cached.atlases {
                    atlases.bind(&cached.mesh, res, cx.frame);
                }
                blocks.push(out.main(), &cached.mesh, tile_id, &projection, draw);
            }
        }

        out.main().block(&Self::props(&cx.values.evaluated));
    }

    /// Adds the dash patterns of the tiles' buckets to the layer's dash
    /// textures, then the layer's own, which the encode draws a dashed tile
    /// with when its bucket has no per-feature patterns. A layer with a
    /// `line-pattern` draws no dashes.
    fn update(&mut self, cx: UpdateCx<'_, '_, Self>, tiles: &[FrameTile<'_, RenderLineLayer>]) {
        if !cx.values.transitioning.line_pattern.is_undefined() {
            return;
        }
        for tile in tiles {
            let Some(bucket) = tile.data() else {
                continue;
            };
            let dasharray = bucket.layer.paint.line_dasharray.faded();
            if dasharray.from.is_empty() {
                continue;
            }
            let cap = dash_pattern_cap(bucket.bucket);
            self.dashes.add(dasharray.from, dasharray.to, cap);
        }
        // A dashed draw asks for the layer's pattern even where it is empty.
        let layer_dasharray = cx.values.evaluated.paint.line_dasharray.faded();
        for tile in tiles {
            let Some(bucket) = tile.data() else {
                continue;
            };
            let laid_out = &bucket.layer.paint.line_dasharray;
            let dashed = !laid_out.is_constant() || !laid_out.faded().from.is_empty();
            let per_feature = bucket
                .bucket
                .paint_property_binders
                .get(&cx.values.style.base().id)
                .is_some_and(|binders| binders.line_dasharray.atlas().is_some());
            if dashed && !per_feature {
                let cap = dash_pattern_cap(bucket.bucket);
                self.dashes.add(layer_dasharray.from, layer_dasharray.to, cap);
            }
        }
    }

    // query
    fn hit(
        &self,
        values: &LayerValues<Line>,
        region: &QueryRegion<'_>,
        feature: &dyn mln_style::feature::GeometryTileFeature,
        geometry: &mln_style::feature::GeometryCollection,
        feature_state: &mln_style::feature::FeatureState,
    ) -> Hit {
        let QueryRegion { geometry: query_geometry, view, pixels_to_tile_units, .. } = *region;
        let zoom = view.zoom();
        let evaluated = &values.evaluated.paint;
        // Translate query geometry
        let translated_query_geometry = mln_engine::query::translate_query_geometry(
            query_geometry,
            *evaluated.line_translate.uniform(),
            *evaluated.line_translate_anchor.uniform(),
            -view.bearing_rad() as f32,
            pixels_to_tile_units,
        );
        let query = translated_query_geometry.as_ref().unwrap_or(query_geometry);

        // Evaluate function
        let offset = evaluated.line_offset.evaluate(&EvaluationContext::with_zoom_feature_state(
            zoom,
            Some(feature),
            Some(feature_state),
        )) * pixels_to_tile_units;
        // Test intersection
        let half_width = (f64::from(Self::line_width(evaluated, feature, zoom, feature_state)) / 2.0
            * f64::from(pixels_to_tile_units)) as f32;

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

/// The line type and program of a layer's lines, dashed with
/// `has_dasharray`, with `has_pattern` and with `has_gradient`.
fn line_program(has_dasharray: bool, has_pattern: bool, has_gradient: bool) -> (LineType, &'static Program) {
    if has_dasharray && has_gradient {
        (LineType::GradientSdf, &programs::LINE_GRADIENT_SDF)
    } else if has_dasharray {
        (LineType::Sdf, &programs::LINE_SDF)
    } else if has_pattern {
        (LineType::Pattern, &programs::LINE_PATTERN)
    } else if has_gradient {
        (LineType::Gradient, &programs::LINE_GRADIENT)
    } else {
        (LineType::Simple, &programs::LINE)
    }
}

/// The key of the lines' shader of `program`, which reads `uniforms`, in
/// `projection`.
fn line_key(
    res: &mut Resources<'_>,
    program: &'static Program,
    uniforms: Uniforms,
    projection: ProjectionVariant,
) -> ShaderKey {
    let key = res.shader_key(program, uniforms, projection);
    if shader_tile_clip(res.caps(), projection) { key.with_define(programs::TILE_CLIP) } else { key }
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
        let res = &mut cx.res;
        let (bucket, geometry) = (tile_bucket.bucket, tile_bucket.geometry());
        let buffer = &binders.interleaved_vertex_buffer;
        let paint = paint_vertices(res, geometry, buffer, binders.depends_on_feature_state());
        let paint = binders.paint(evaluated, paint.as_ref());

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
        let (line_type, program) = line_program(has_dasharray, has_pattern, has_gradient);

        let mut textures = Textures::default();
        let mut atlases = None;
        match line_type {
            LineType::GradientSdf => {
                textures[IMAGE_SLOT] = Some(self.color_ramp_texture(res, cx.values, bucket)?);
                textures[DASH_SLOT] = dash_texture;
            }
            LineType::Sdf => textures[IMAGE_SLOT] = dash_texture,
            LineType::Pattern => {
                let icons = Some(tile_bucket.atlas_textures()).filter(|atlases| atlases.icon().is_some())?;
                atlases = Some(AtlasBinding::pattern(icons, IMAGE_SLOT, true));
            }
            LineType::Gradient => textures[IMAGE_SLOT] = Some(self.color_ramp_texture(res, cx.values, bucket)?),
            LineType::Simple => {}
        }
        let shader = line_key(res, program, paint.uniforms, cx.base.projection_variant);
        if let Some(atlases) = &atlases {
            // A pattern binds the atlas's texture and no other.
            textures = atlases.textures(&shader);
        }

        let gradient = matches!(line_type, LineType::Gradient | LineType::GradientSdf);
        // A gradient has a ramp only where the bucket has clipped lines,
        // whose progress it moved.
        let progress = if gradient { Some(bucket_vertices(geometry, &bucket.progress)?) } else { None };
        let vertices = bucket_vertices(geometry, &bucket.vertices)?;
        let vertices = [VertexBinding::of::<LineLayoutVertex>(&vertices)]
            .into_iter()
            .chain(progress.as_ref().map(VertexBinding::of::<LineProgressVertex>))
            .chain(paint.vertices)
            .collect();
        let indexes = bucket_indexes(geometry, &bucket.triangles)?;
        let color_mode =
            if passes == Passes::only(Pass::Translucent) { ColorMode::alpha_blended() } else { ColorMode::unblended() };
        let mesh = res.mesh(MeshDesc {
            shader,
            color_mode,
            cull_face_mode: CullFaceMode::disabled(),
            mode: DrawMode::Triangles(),
            vertices,
            vertex_count: if bucket.segments.is_empty() { 0 } else { bucket.vertices.len() },
            instances: None,
            indexes,
            ranges: bucket.segments.iter().map(SegmentBase::range).collect(),
            textures,
        });
        let color_ramp_version = gradient.then_some(self.color_ramp_version);
        Some(LineTile { mesh, atlases, line_type, passes, dash_cap: dash_pattern_cap(bucket), color_ramp_version })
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
    /// layer's values `layer`: its matrix, the interpolation of the layer's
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
    ) -> Option<(LineBlocks, ProjectionUBO)> {
        let LineUniformTile { tile_id, bucket: tile_bucket, binders } = *tile;
        let line_atlas = &self.dashes;
        let evaluated = &layer.paint;
        let crossfade = layer.crossfade;
        let state = frame.view;
        let zoom = state.zoom() as f32;
        let int_zoom = state.integer_zoom();
        let pixel_scale = frame.pixel_scale() as f32;

        let projection = tile_projection_ubo(
            &tile_id,
            frame,
            TileTransform {
                translate: *evaluated.line_translate.uniform(),
                anchor: *evaluated.line_translate_anchor.uniform(),
                ..TileTransform::NONE
            },
        );
        let matrix = projection.fallback_matrix;
        let ratio = pixel_scale / tile_id.pixels_to_tile_units(1.0, zoom);
        let ramp_height = tile_bucket.bucket.clips.len() as f32;

        let blocks = match cached.line_type {
            LineType::Simple => LineBlocks::Simple(LineDrawableUBO {
                matrix,
                ratio,
                color_t: binders.line_color.interpolation_factor(zoom),
                blur_t: binders.line_blur.interpolation_factor(zoom),
                opacity_t: binders.line_opacity.interpolation_factor(zoom),
                gapwidth_t: binders.line_gap_width.interpolation_factor(zoom),
                offset_t: binders.line_offset.interpolation_factor(zoom),
                width_t: binders.line_width.interpolation_factor(zoom),
                pad1: 0.0,
            }),
            LineType::Gradient => LineBlocks::Gradient(LineGradientDrawableUBO {
                matrix,
                ratio,
                blur_t: binders.line_blur.interpolation_factor(zoom),
                opacity_t: binders.line_opacity.interpolation_factor(zoom),
                gapwidth_t: binders.line_gap_width.interpolation_factor(zoom),
                offset_t: binders.line_offset.interpolation_factor(zoom),
                width_t: binders.line_width.interpolation_factor(zoom),
                ramp_height,
                pad1: 0.0,
            }),
            LineType::Pattern => {
                let texture_size =
                    cached.mesh.texture(res, IMAGE_SLOT).map(|texture| res.texture_size(texture)).unwrap_or_default();
                let drawable = LinePatternDrawableUBO {
                    matrix,
                    ratio,
                    blur_t: binders.line_blur.interpolation_factor(zoom),
                    opacity_t: binders.line_opacity.interpolation_factor(zoom),
                    gapwidth_t: binders.line_gap_width.interpolation_factor(zoom),
                    offset_t: binders.line_offset.interpolation_factor(zoom),
                    width_t: binders.line_width.interpolation_factor(zoom),
                    pattern_from_t: binders.line_pattern.interpolation_factor(zoom).0,
                    pattern_to_t: binders.line_pattern.interpolation_factor(zoom).1,
                    floorwidth_t: binders.line_floor_width.interpolation_factor(zoom),
                    pad1: 0.0,
                    pad2: 0.0,
                    pad3: 0.0,
                };
                let pattern = evaluated.line_pattern.faded();
                let tlbr = |id: &str| tile_bucket.pattern(id).map_or([0.0; 4], |position| cast_tlbr(position.tlbr()));
                let tile_props = LinePatternTilePropsUBO {
                    pattern_from: tlbr(pattern.from.id()),
                    pattern_to: tlbr(pattern.to.id()),
                    scale: [
                        frame.pixel_ratio,
                        1.0 / tile_id.pixels_to_tile_units(1.0, f32::from(int_zoom)),
                        crossfade.from_scale,
                        crossfade.to_scale,
                    ],
                    texsize: [texture_size.width as f32, texture_size.height as f32],
                    fade: crossfade.t,
                    pad1: 0.0,
                };
                LineBlocks::Pattern(drawable, tile_props)
            }
            LineType::Sdf | LineType::GradientSdf => {
                // The gradient keeps its ramp in the image slot, so the dash
                // pattern takes the second.
                let dash_slot = if cached.line_type == LineType::GradientSdf { DASH_SLOT } else { IMAGE_SLOT };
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
                        tex_y_a: 0.0,
                        tex_y_b: 0.0,
                        atlas_height: atlas_size.height as f32,
                        sdfgamma: atlas_size.width as f32 / (min_scale * 256.0 * frame.pixel_ratio) / 2.0,
                    }
                } else {
                    let dasharray = evaluated.line_dasharray.faded();
                    let dash_pattern = line_atlas.get(dasharray.from, dasharray.to, cached.dash_cap)?;
                    cached.mesh.set_texture(res, dash_slot, Some(dash_pattern.texture()?));

                    let pos_a = dash_pattern.from();
                    let pos_b = dash_pattern.to();
                    let width_a = pos_a.width * crossfade.from_scale;
                    let width_b = pos_b.width * crossfade.to_scale;
                    let min_width = if width_b < width_a { width_b } else { width_a };
                    SdfPatterns {
                        patternscale_a: [tile_ratio(width_a), -pos_a.height / 2.0],
                        patternscale_b: [tile_ratio(width_b), -pos_b.height / 2.0],
                        tex_y_a: pos_a.y,
                        tex_y_b: pos_b.y,
                        atlas_height: 0.0,
                        sdfgamma: dash_pattern.size().width as f32 / (min_width * 256.0 * frame.pixel_ratio) / 2.0,
                    }
                };

                let drawable = LineSDFDrawableUBO {
                    matrix,
                    patternscale_a: sdf.patternscale_a,
                    patternscale_b: sdf.patternscale_b,
                    tex_y_a: sdf.tex_y_a,
                    tex_y_b: sdf.tex_y_b,
                    ratio,
                    color_t: binders.line_color.interpolation_factor(zoom),
                    blur_t: binders.line_blur.interpolation_factor(zoom),
                    opacity_t: binders.line_opacity.interpolation_factor(zoom),
                    gapwidth_t: binders.line_gap_width.interpolation_factor(zoom),
                    offset_t: binders.line_offset.interpolation_factor(zoom),
                    width_t: binders.line_width.interpolation_factor(zoom),
                    floorwidth_t: binders.line_floor_width.interpolation_factor(zoom),
                    atlas_height: sdf.atlas_height,
                    ramp_height,
                };
                let tile_props = LineSDFTilePropsUBO { sdfgamma: sdf.sdfgamma, mix: crossfade.t, pad1: 0.0, pad2: 0.0 };
                LineBlocks::Sdf(drawable, tile_props)
            }
        };
        Some((blocks, projection))
    }

    /// The block of the layer's values that its draws share.
    fn props(layer: &EvaluatedLayer<Line>) -> LineEvaluatedPropsUBO {
        let evaluated = &layer.paint;
        LineEvaluatedPropsUBO {
            color: evaluated.line_color.constant_or(&LinePaintProperties::default_line_color()).to_premultiplied(),
            blur: evaluated.line_blur.constant_or(&LinePaintProperties::default_line_blur()),
            opacity: evaluated.line_opacity.constant_or(&LinePaintProperties::default_line_opacity()),
            gapwidth: evaluated.line_gap_width.constant_or(&LinePaintProperties::default_line_gap_width()),
            offset: evaluated.line_offset.constant_or(&LinePaintProperties::default_line_offset()),
            width: evaluated.line_width.constant_or(&LinePaintProperties::default_line_width()),
            floorwidth: evaluated.line_floor_width.constant_or(&LinePaintProperties::default_line_floor_width()),
            pad0: 0.0,
            pad1: 0.0,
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
