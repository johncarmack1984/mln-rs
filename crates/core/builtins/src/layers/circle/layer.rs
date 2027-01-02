use mln_engine::draw::ground::{FrameGround, GroundHeights, height_binding};
use mln_engine::draw::projection::{TileTransform, globe_extrude_scale, tile_projection_ubo};
use mln_engine::draw::rows::{FeatureRowVertex, FeatureRows};
use mln_engine::draw::{Draw, DrawRange, Draws, LayerFrame, Mesh, MeshDesc, Pass, RenderTile, Textures, VertexBinding};
use mln_engine::layer::{
    EvaluateCx, EvaluatedLayer, Evaluation, Features, FrameTile, GroundDepth, Hit, Layer, LayerValues, OnTerrain,
    PrepareCx, QueryRegion, ShadersCx, TileCx, TileData, bucket_vertices,
};
use mln_engine::tile::OverscaledTileID;
use mln_gfx::gpu::ShaderKey;
use mln_gfx::shaders::bindings::{TextureSlot, VerticesBinding};
use mln_gfx::shaders::layer_ubo::ProjectionUBO;
use mln_gfx::shaders::program::Variants;
use mln_gfx::{ColorMode, CullFaceMode, DrawMode};
use mln_style::color::Color;
use mln_style::expression::EvaluationContext;
use mln_style::geometry::Point;
use mln_style::layers::{Circle, CirclePaint};
use mln_style::types::{AlignmentType, CirclePitchScaleType};

use crate::layers::circle::bucket::{CircleBinders, CircleLayoutVertex};
use crate::layers::circle::layout::CircleLayout;
use crate::layers::circle::programs;
use crate::layers::circle::ubo::{CircleDrawableUBO, CircleEvaluatedPropsUBO};
use crate::layers::compare_sort_keys;
use crate::layers::point_grid::{GRID_VERTICES, MAX_QUAD_SAG_PX, PointGridTemplate, needs_globe_grid};

/// The slots of the programs' textures that the draws bind.
const GROUND_DEPTH_SLOT: TextureSlot = programs::CIRCLE.texture_slot("ground_depth");

/// The pass the layer's draws draw in.
const RENDER_PASS: Pass = Pass::Translucent;

// query
/// Where `p`, in tile units, `elevation` meters up, shows in the view of
/// `region`, in whole pixels from its bottom left.
fn project_point(region: &QueryRegion<'_>, p: Point<f64>, elevation: f64) -> mln_style::feature::GeometryCoordinate {
    let pos = region.viewport_point(p, elevation);
    mln_style::feature::GeometryCoordinate::new(pos.x as i16, pos.y as i16)
}

/// `screen`, points from the top left of a view of `size`, in pixels from
/// its bottom left.
fn viewport_geometry(
    screen: &[mln_engine::geo::ScreenCoordinate],
    size: mln_style::size::Size,
) -> mln_style::feature::GeometryCoordinates {
    let height = f64::from(size.height);
    screen.iter().map(|p| mln_style::feature::GeometryCoordinate::new(p.x as i16, (height - p.y) as i16)).collect()
}

const ROW_TEXTURE: TextureSlot = programs::CIRCLE.texture_slot("feature_rows");
const ROW_BUFFER: VerticesBinding = programs::CIRCLE_BUFFER.vertices_binding("featureRows");

fn row_shader(key: ShaderKey, source_only: bool) -> ShaderKey {
    if source_only && key.includes(Variants::PerVertex) { key.with_define(programs::SOURCE_ROWS) } else { key }
}

/// A tile's circle mesh and its cached terrain heights.
pub(crate) struct CircleTile {
    mesh: Mesh,
    heights: GroundHeights,
    rows: Option<FeatureRows>,
    row_layout: u32,
}

/// A tile's draw that [`prepare`](Layer::prepare) pushes as draws of runs
/// of its segments.
struct TileDraw {
    mesh: Mesh,
    tile_id: OverscaledTileID,
    projection: ProjectionUBO,
    block: CircleDrawableUBO,
    range_offset: usize,
}

/// A segment of the draw of the tile at `tile` among a frame's
/// [`TileDraw`]s, and its sort key.
struct SortedSegment {
    sort_key: f32,
    tile: usize,
    segment: usize,
}

#[derive(Default)]
pub(crate) struct RenderCircleLayer {
    /// Shared unit-quad / 3 by 3 grid template instanced for every circle,
    /// created on first use.
    template: Option<PointGridTemplate>,
    /// The frame's tiles' draws and their segments, kept from frame to
    /// frame for their memory.
    tiles: Vec<TileDraw>,
    segments: Vec<SortedSegment>,
}

impl RenderCircleLayer {
    /// The block of the draw of `tile_id`, whose bucket's binders are
    /// `binders`, with the layer's values `layer`: the scales of
    /// its circles' extrusion, and the interpolation of the layer's values;
    /// and its projection.
    fn uniforms(
        layer: &EvaluatedLayer,
        tile_id: &OverscaledTileID,
        binders: &CircleBinders,
        row_layout: u32,
        frame: &LayerFrame<'_>,
    ) -> (CircleDrawableUBO, ProjectionUBO) {
        let evaluated = CirclePaint::new(&layer.paint);
        let zoom = frame.view.zoom() as f32;
        let tile_id = tile_id.to_unwrapped();
        let projection = tile_projection_ubo(
            &tile_id,
            frame,
            TileTransform {
                translate: evaluated.circle_translate(),
                anchor: evaluated.circle_translate_anchor(),
                ..TileTransform::NONE
            },
        );

        let pitch_with_map = evaluated.circle_pitch_alignment() == AlignmentType::Map;
        let pixels_to_tile_units = tile_id.pixels_to_tile_units(1.0, zoom);
        let draw_ubo = CircleDrawableUBO {
            extrude_scale: if pitch_with_map {
                [pixels_to_tile_units, pixels_to_tile_units]
            } else {
                frame.pixels_to_gl_units
            },
            color_t: binders.circle_color.interpolation_factor(zoom),
            radius_t: binders.circle_radius.interpolation_factor(zoom),
            blur_t: binders.circle_blur.interpolation_factor(zoom),
            opacity_t: binders.circle_opacity.interpolation_factor(zoom),
            stroke_color_t: binders.circle_stroke_color.interpolation_factor(zoom),
            stroke_width_t: binders.circle_stroke_width.interpolation_factor(zoom),
            stroke_opacity_t: binders.circle_stroke_opacity.interpolation_factor(zoom),
            globe_extrude_scale: globe_extrude_scale(frame.view, &tile_id),
            row_layout,
            pad3: 0.0,
        };
        (draw_ubo, projection)
    }

    /// The block of the layer's values that its draws share.
    fn props(layer: &EvaluatedLayer) -> CircleEvaluatedPropsUBO {
        let evaluated = CirclePaint::new(&layer.paint);
        CircleEvaluatedPropsUBO {
            color: evaluated.circle_color().uniform().to_premultiplied(),
            stroke_color: evaluated.circle_stroke_color().uniform().to_premultiplied(),
            radius: *evaluated.circle_radius().uniform(),
            blur: *evaluated.circle_blur().uniform(),
            opacity: *evaluated.circle_opacity().uniform(),
            stroke_width: *evaluated.circle_stroke_width().uniform(),
            stroke_opacity: *evaluated.circle_stroke_opacity().uniform(),
            scale_with_map: i32::from(evaluated.circle_pitch_scale() == CirclePitchScaleType::Map),
            pitch_with_map: i32::from(evaluated.circle_pitch_alignment() == AlignmentType::Map),
            lighting_mix: evaluated.circle_lighting_mix().clamp(0.0, 1.0),
        }
    }
}

impl Layer for RenderCircleLayer {
    type Style = Circle;
    type Input = Features<CircleLayout>;
    const RETAIN_DRAWS: bool = true;
    const CHECKS_KEEPS: bool = false;

    fn wants_update(&self, _values: &LayerValues) -> bool {
        false
    }

    fn query_radius(data: TileData<'_, RenderCircleLayer>, layer: &EvaluatedLayer) -> f32 {
        data.bucket.query_radius(layer)
    }
    type Tile = CircleTile;

    const TERRAIN: OnTerrain = OnTerrain::Stands(GroundDepth::Occlusion);

    fn new(_values: &LayerValues) -> Self {
        RenderCircleLayer::default()
    }

    fn evaluate(&mut self, cx: EvaluateCx<'_>) -> Evaluation {
        let evaluated = CirclePaint::new(&cx.evaluated.paint);
        if (evaluated.circle_radius().constant_or(&1.0) > 0.0
            || evaluated.circle_stroke_width().constant_or(&1.0) > 0.0)
            && (evaluated.circle_color().constant_or(&Color::black()).alpha() > 0.0
                || evaluated.circle_stroke_color().constant_or(&Color::black()).alpha() > 0.0)
            && (evaluated.circle_opacity().constant_or(&1.0) > 0.0
                || evaluated.circle_stroke_opacity().constant_or(&1.0) > 0.0)
        {
            Evaluation { lighting_mix: Some(evaluated.circle_lighting_mix()), ..Evaluation::TRANSLUCENT }
        } else {
            Evaluation::NONE
        }
    }

    /// The circles' shader, of the variant that reads the constant paint
    /// values from uniforms.
    fn shaders(&self, cx: &mut ShadersCx<'_, '_>) {
        let uniforms = CircleBinders::uniforms(&cx.values.evaluated.paint);
        let program = if cx.res.caps().binds_vertex_buffers() { &programs::CIRCLE_BUFFER } else { &programs::CIRCLE };
        let key = cx.res.shader_key(program, uniforms, cx.projection);
        cx.add(row_shader(key, CircleBinders::source_rows_for(&cx.values.evaluated.paint)));
    }

    /// The draw of a tile's circles.
    fn tile(
        &mut self,
        cx: &mut TileCx<'_, '_>,
        tile: FrameTile<'_, RenderCircleLayer>,
        _data: TileData<'_, RenderCircleLayer>,
        _previous: Option<CircleTile>,
    ) -> Option<CircleTile> {
        let render_data = tile.data_for_pass(RENDER_PASS)?;
        let bucket = render_data.bucket;
        let binders = bucket.paint_property_binders.get(&cx.base.style.base().id)?;
        let geometry = render_data.geometry();
        if bucket.vertices.is_empty() {
            return None;
        }
        let vertices = bucket_vertices(geometry, &bucket.vertices)?;
        let res = &mut cx.res;
        let template = self.template.get_or_insert_with(|| PointGridTemplate::new(res));
        let program = if res.caps().binds_vertex_buffers() { &programs::CIRCLE_BUFFER } else { &programs::CIRCLE };
        let uniforms = binders.row_uniforms(&cx.values.evaluated.paint);
        let shader = row_shader(res.shader_key(program, uniforms, cx.base.projection_variant), binders.source_rows());
        let mut bindings = vec![VertexBinding::of::<CircleLayoutVertex>(&vertices)];
        let rows = if shader.includes(Variants::PerVertex) {
            bindings.push(VertexBinding::of::<FeatureRowVertex>(&bucket_vertices(geometry, &bucket.features)?));
            Some(FeatureRows::upload(res, geometry, &binders.interleaved_vertex_buffer)?)
        } else {
            None
        };
        let mut ranges: Vec<DrawRange> = bucket
            .segments
            .iter()
            .map(|segment| PointGridTemplate::quad_range(segment.first_instance, segment.instance_count))
            .collect();
        if cx.base.projection_variant.is_globe() {
            ranges.extend(
                bucket
                    .segments
                    .iter()
                    .map(|segment| PointGridTemplate::grid_range(segment.first_instance, segment.instance_count)),
            );
        }
        let mesh = res.mesh(MeshDesc {
            shader,
            color_mode: ColorMode::alpha_blended(),
            cull_face_mode: CullFaceMode::disabled(),
            mode: DrawMode::Triangles(),
            vertices: vec![template.vertex_binding()],
            vertex_count: GRID_VERTICES,
            instances: Some(bindings),
            indexes: template.indexes(),
            ranges,
            textures: Textures::default(),
        });
        if let Some(rows) = &rows {
            rows.bind(res, &mesh, ROW_BUFFER, ROW_TEXTURE);
        }
        Some(CircleTile { mesh, heights: GroundHeights::default(), rows, row_layout: binders.row_layout() })
    }

    /// Pushes the frame's draws of the layer: the segments of all its tiles'
    /// draws in `circle-sort-key` order, so a circle draws over those of
    /// lower keys in every tile. Segments of one key draw in the tiles'
    /// order, and a run of one tile's segments in one draw: without a sort
    /// key, one draw of each tile.
    fn prepare(
        &mut self,
        cx: &mut PrepareCx<'_, '_, Self>,
        render_tiles: &[FrameTile<'_, RenderCircleLayer>],
        out: &mut Draws,
    ) {
        let layer_id = cx.base.style.base().id.as_str();
        let layer = &*cx.values.evaluated;
        let evaluated = CirclePaint::new(&layer.paint);
        let pitch_with_map = evaluated.circle_pitch_alignment() == AlignmentType::Map;
        let is_globe = cx.base.projection_variant.is_globe();
        // Over terrain, the circles stand on the frame's ground and hide
        // behind it.
        let ground = cx.frame.ground.as_deref();
        let (tiles, segments) = (&mut self.tiles, &mut self.segments);
        for tile in render_tiles {
            let tile_id = tile.id();
            let Some(render_data) = tile.data_for_pass(RENDER_PASS) else {
                continue;
            };
            let bucket = render_data.bucket;
            let Some(binders) = bucket.paint_property_binders.get(layer_id) else {
                continue;
            };
            let Some((changes, draw)) = cx.tiles.take_changes(&tile_id) else {
                continue;
            };
            let res = &mut cx.res;
            if changes.paint
                && let Some(rows) = &draw.rows
            {
                rows.update(res, &binders.interleaved_vertex_buffer);
            }
            if let Some(ground) = ground
                && let Some(buffer) =
                    draw.heights.stand(res, ground, tile_id.to_unwrapped(), bucket.centers.iter().copied())
            {
                draw.mesh.set_paint(res, &height_binding(&buffer, "ground_height"));
            }
            let (draw_ubo, projection) = Self::uniforms(layer, &tile_id, binders, draw.row_layout, cx.frame);
            let max_radius =
                binders.circle_radius.statistics.max().unwrap_or_else(|| *evaluated.circle_radius().uniform());
            let max_stroke = binders
                .circle_stroke_width
                .statistics
                .max()
                .unwrap_or_else(|| *evaluated.circle_stroke_width().uniform());
            let use_grid = is_globe
                && pitch_with_map
                && !bucket.segments.is_empty()
                && needs_globe_grid(
                    projection.projection_transition,
                    draw_ubo.globe_extrude_scale,
                    max_radius + max_stroke,
                    MAX_QUAD_SAG_PX,
                );
            draw.mesh.set_texture(res, GROUND_DEPTH_SLOT, ground.and_then(FrameGround::depth));
            let range_offset = if use_grid { bucket.segments.len() } else { 0 };
            let index = tiles.len();
            segments.extend(bucket.segments.iter().enumerate().map(|(segment, base)| SortedSegment {
                sort_key: base.sort_key,
                tile: index,
                segment,
            }));
            tiles.push(TileDraw { mesh: draw.mesh.clone(), tile_id, projection, block: draw_ubo, range_offset });
        }
        // A stable sort keeps segments of one key in the tiles' order, and
        // each tile's in its own, by the order its layout sorted them by.
        segments.sort_by(|a, b| compare_sort_keys(a.sort_key, b.sort_key));
        let mut rest = &segments[..];
        while let Some(first) = rest.first() {
            let run = rest
                .iter()
                .zip(first.segment..)
                .take_while(|(next, segment)| next.tile == first.tile && next.segment == *segment)
                .count();
            rest = &rest[run..];
            let Some(TileDraw { mesh, tile_id, projection, block, range_offset }) = tiles.get(first.tile) else {
                continue;
            };
            let ranges = range_offset + first.segment..range_offset + first.segment + run;
            out.main().push_ranges_at(mesh, ranges, *tile_id, projection, Draw::DEFAULT, *block);
        }
        out.main().block(&Self::props(layer));
        tiles.clear();
        segments.clear();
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
        let QueryRegion { geometry: query_geometry, screen, ground, view, projector, pixels_to_tile_units, .. } =
            *region;
        let zoom = view.zoom();
        let evaluated = CirclePaint::new(&values.evaluated.paint);
        let translate = evaluated.circle_translate();
        let anchor = evaluated.circle_translate_anchor();
        // Translate query geometry
        let translated = mln_engine::query::translate_query_geometry(
            query_geometry,
            translate,
            anchor,
            -view.bearing_rad() as f32,
            pixels_to_tile_units,
        );
        let translated_query_geometry = translated.as_ref().unwrap_or(query_geometry);

        // Evaluate functions
        let radius = evaluated.circle_radius().evaluate_shown(&EvaluationContext::with_zoom_feature_state(
            zoom,
            Some(feature),
            Some(feature_state),
        ));
        let stroke = evaluated.circle_stroke_width().evaluate_shown(&EvaluationContext::with_zoom_feature_state(
            zoom,
            Some(feature),
            Some(feature_state),
        ));
        let size = radius + stroke;

        // For pitch-alignment: map, compare feature geometry to query geometry in
        // the plane of the tile Otherwise, compare geometry in the plane of the
        // viewport A circle with fixed scaling relative to the viewport gets larger
        // in tile space as it moves into the distance A circle with fixed scaling
        // relative to the map gets smaller in viewport space as it moves into the
        // distance
        //
        // Over terrain, a circle stands at the height of the ground under its
        // center: aligned with the map, it lies in the plane at that height,
        // where the query's lines of sight meet it; aligned with the
        // viewport, it shows where it draws, which the query's screen points
        // test, wherever their lines of sight meet the ground.
        let align_with_map = evaluated.circle_pitch_alignment() == AlignmentType::Map;
        let projected;
        let viewport_query_geometry = if align_with_map {
            translated_query_geometry
        } else {
            projected = if ground.is_some() {
                viewport_geometry(screen, view.size())
            } else {
                let tile_point =
                    |p: &mln_style::feature::GeometryCoordinate| Point::new(f64::from(p.x), f64::from(p.y));
                translated_query_geometry.iter().map(|p| project_point(region, tile_point(p), 0.0)).collect()
            };
            &projected
        };
        let transformed_size = if align_with_map { size * pixels_to_tile_units } else { size };

        // The shader hides a circle whose center the horizon covers where it
        // draws it: translated, and through the projection as blended. The
        // query finds none there either.
        // That test traces the ground, so it runs only for a point whose
        // outline meets the query.
        let drawn_translation = RenderTile::tile_unit_translation(projector.tile_id(), translate, anchor, view);
        let pitch_scale = evaluated.circle_pitch_scale();
        let pitch_alignment = evaluated.circle_pitch_alignment();
        for ring in geometry {
            for point in ring {
                let elevation = region.ground_height(*point);
                let drawn = Point::new(
                    f64::from(f32::from(point.x) + drawn_translation[0]),
                    f64::from(f32::from(point.y) + drawn_translation[1]),
                );
                let plane;
                let transformed_query_geometry = if align_with_map && ground.is_some() {
                    plane = region.plane_geometry(elevation, translate, anchor);
                    &plane
                } else {
                    viewport_query_geometry
                };
                let transformed_point = if align_with_map {
                    *point
                } else if ground.is_some() {
                    project_point(region, drawn, elevation)
                } else {
                    project_point(region, Point::new(f64::from(point.x), f64::from(point.y)), 0.0)
                };
                // On the globe, a circle aligned with the map draws the same
                // size everywhere, which spans more tile units away from the
                // equator.
                let size = if align_with_map {
                    transformed_size * projector.map_aligned_scale_at(&drawn) as f32
                } else {
                    transformed_size
                };
                let adjusted_size = region.pitch_scaled_size(size, *point, elevation, pitch_scale, pitch_alignment);

                if mln_engine::geo::intersection_tests::polygon_intersects_buffered_point(
                    transformed_query_geometry,
                    transformed_point,
                    adjusted_size,
                ) && region.shows(drawn, elevation)
                {
                    return Hit::InPlace;
                }
            }
        }

        Hit::Miss
    }
}
