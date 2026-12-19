// The tiles are drawn (additively, kernel density) into a half-float
// target of the layer's own; the layer's draw on the frame colors that
// texture through the color ramp.

use std::rc::Rc;

use glam::dcamera::rh::proj::opengl::orthographic;
use mln_engine::draw::ground::{FrameGround, GroundHeights, height_binding};
use mln_engine::draw::projection::{TileTransform, globe_extrude_scale, tile_projection_ubo};
use mln_engine::draw::{
    Depth, Draw, Draws, Group, IndexBuffer, LayerFrame, Mesh, MeshDesc, Pass, Resources, Target, Texture, Textures,
    Uniforms, VertexAttribute, VertexBinding, VertexBuffer,
};
use mln_engine::geo::intersection_tests::{
    polygon_contains_point, polygon_intersects_buffered_line, polygon_intersects_buffered_point,
};
use mln_engine::layer::{
    Bucket, BucketGeometry, EvaluateCx, EvaluatedLayer, Evaluation, Features, FrameTile, GroundDepth, Hit, Layer,
    LayerValues, OnTerrain, PrepareCx, QueryRegion, ShadersCx, TileCx, TileData, TileMask, Upload, bucket_indexes,
    bucket_vertices,
};
use mln_engine::tile::OverscaledTileID;
use mln_gfx::gfx_types::AttributeDataType;
use mln_gfx::projection_variant::ProjectionVariant;
use mln_gfx::shaders::bindings::TextureSlot;
use mln_gfx::shaders::layer_ubo::ProjectionUBO;
use mln_gfx::texture2d::SamplerState;
use mln_gfx::types::{TextureChannelDataType, TextureFilterType, TextureWrapType};
use mln_gfx::{ColorMode, CullFaceMode, DrawMode, Rgba};
use mln_style::StyleValue as _;
use mln_style::bitmap::PremultipliedImage;
use mln_style::constants::EXTENT;
use mln_style::expression::EvaluationContext;
use mln_style::feature::{FeatureState, GeometryCollection, GeometryTileFeature, classify_rings, signed_area};
use mln_style::geometry::{FeatureType, Point};
use mln_style::layers::Heatmap;
use mln_style::layers::heatmap_layer_properties::{HeatmapPaintProperties, default_heatmap_color};
use mln_style::property::stage::PossiblyEvaluated;
use mln_style::size::Size;
use mln_style::types::{HeatmapGeometryModeType, TranslateAnchorType};

use super::shape::{Corner, Neighbor, OWN_THIRD, Shape, ShapeInstance, ShapeTemplate, integral_table};
use crate::layers::color_ramp::{BLENDED_RAMP_WIDTH, ColorRampState, color_ramp_image};
use crate::layers::heatmap::bucket::{HeatmapBinders, HeatmapBucket, HeatmapLayoutVertex};
use crate::layers::heatmap::layout::HeatmapLayout;
use crate::layers::heatmap::programs;
use crate::layers::heatmap::ubo::{HeatmapDrawableUBO, HeatmapEvaluatedPropsUBO, HeatmapTexturePropsUBO};
use crate::layers::point_grid::{
    GRID_VERTICES, MAX_QUAD_SAG_PX, PointDraw, PointGridTemplate, needs_globe_grid, per_quad,
};
use crate::layers::quads::{QUAD_RANGE, quad_triangle_indices};
use crate::layers::segments::SegmentBase;

/// The slots of the programs' textures that the draws bind.
const COLOR_RAMP_SLOT: TextureSlot = programs::HEATMAP_TEXTURE.texture_slot("color_ramp");
const IMAGE_SLOT: TextureSlot = programs::HEATMAP_TEXTURE.texture_slot("image");
const GROUND_DEPTH_SLOT: TextureSlot = programs::HEATMAP_TEXTURE.texture_slot("ground_depth");
const INTEGRAL_SLOT: TextureSlot = programs::HEATMAP_SHAPE.texture_slot("integral");

/// The pass the layer's draws draw in, onto the frame and into its render
/// target.
const RENDER_PASS: Pass = Pass::Translucent;

fn uses_shapes(values: &LayerValues<Heatmap>) -> bool {
    matches!(
        values.style.layout.heatmap_geometry_mode.as_constant(),
        Some(HeatmapGeometryModeType::Line | HeatmapGeometryModeType::Polygon)
    )
}

fn intersects_buffered_rings(
    region: &QueryRegion<'_>,
    geometry: &GeometryCollection,
    radius: f32,
    close: bool,
) -> bool {
    let shape_radius = radius.max(1.0);
    let is_globe = region.view.is_globe();
    for ring in geometry.iter() {
        if ring.len() < 2 {
            continue;
        }
        let closing = (close && ring.first() != ring.last()).then(|| Some([*ring.last()?, *ring.first()?])).flatten();
        let segments = ring.windows(2).map(|pair| [pair[0], pair[1]]).chain(closing);
        for [a, b] in segments {
            if a == b {
                continue;
            }
            let scale = if is_globe {
                let mid = Point::new(
                    f64::midpoint(f64::from(a.x), f64::from(b.x)),
                    f64::midpoint(f64::from(a.y), f64::from(b.y)),
                );
                region.projector.map_aligned_scale_at(&mid) as f32
            } else {
                1.0
            };
            let radius_in_tile = shape_radius * region.pixels_to_tile_units * scale;
            if polygon_intersects_buffered_line(region.geometry, &[a, b], radius_in_tile) {
                return true;
            }
        }
    }
    false
}

#[derive(Default)]
pub(crate) struct HeatmapTile {
    meshes: Option<Meshes>,
    masked: Option<Box<Masked>>,
}

struct Masked {
    mask: TileMask,
    bucket: HeatmapBucket,
    geometry: BucketGeometry,
}

struct Meshes {
    points: Option<PointDraw>,
    shapes: Vec<ShapeDraw>,
}

struct ShapeDraw {
    index: usize,
    mesh: Mesh,
    heights: GroundHeights,
}

pub(crate) struct RenderHeatmapLayer {
    integral: Option<Texture>,
    template: Option<ShapeTemplate>,
    color_ramp: Rc<PremultipliedImage>,
    color_ramp_state: ColorRampState,

    /// The target the tiles draw their heat into, which the layer's draw
    /// colors onto the frame.
    target: Option<Target>,

    shared_texture_vertices: Option<VertexBuffer>,
    /// The color pass needs a different mesh when the depth binding changes.
    texture: Option<(ProjectionVariant, Mesh)>,
    /// The texture of the color ramp image that `texture` samples, made
    /// again for a new image.
    color_ramp_texture: Option<(Rc<PremultipliedImage>, Texture)>,
    /// Shared 3 by 3 grid template instanced for large kernels on the globe,
    /// created on first use.
    grid: Option<PointGridTemplate>,
}

impl RenderHeatmapLayer {
    fn update_color_ramp(&mut self, values: &LayerValues<Heatmap>) {
        let mut color_value = values.transitioning.heatmap_color.value().clone();
        if color_value.is_undefined() {
            color_value = default_heatmap_color();
        }

        // The texture shares the ramp image, so a new one replaces it.
        if let Some(image) = color_ramp_image(
            &color_value,
            BLENDED_RAMP_WIDTH,
            self.color_ramp_state.global_state(),
            self.color_ramp_state.camera(),
        ) {
            self.color_ramp = Rc::new(image);
        }
    }
}

impl Layer for RenderHeatmapLayer {
    type Style = Heatmap;
    type Input = Features<HeatmapLayout>;
    type Tile = HeatmapTile;

    const TERRAIN: OnTerrain = OnTerrain::Stands(GroundDepth::Fog);

    fn new(_values: &LayerValues<Heatmap>) -> Self {
        RenderHeatmapLayer {
            color_ramp: Rc::new(PremultipliedImage::new(Size::new(256, 1))),
            color_ramp_state: ColorRampState::default(),
            integral: None,
            template: None,
            target: None,
            shared_texture_vertices: None,
            texture: None,
            color_ramp_texture: None,
            grid: None,
        }
    }

    fn evaluate(&mut self, cx: EvaluateCx<'_, Self>) -> Evaluation {
        // Build the ramp here rather than in transition(), which has no global state.
        if self.color_ramp_state.update(cx.values.transitioning.heatmap_color.value(), cx.parameters) {
            self.update_color_ramp(cx.values);
        }
        let evaluated = &*cx.evaluated;
        if *evaluated.paint.heatmap_opacity.uniform() > 0.0 { Evaluation::TRANSLUCENT } else { Evaluation::NONE }
    }

    /// The kernels' shader, of the variant that reads the constant paint
    /// values from uniforms, and the color pass with and without a depth texture.
    fn shaders(&self, cx: &mut ShadersCx<'_, '_, Self>) {
        let uniforms = HeatmapBinders::uniforms(&cx.values.evaluated.paint);
        let kernels = cx.res.shader_key(&programs::HEATMAP, uniforms, cx.projection);
        cx.add(kernels);
        // Polygon mode draws line features as lines too.
        if uses_shapes(cx.values) {
            let shapes = cx.res.shader_key(&programs::HEATMAP_SHAPE, uniforms, cx.projection);
            cx.add(shapes.clone());
            if cx.values.style.layout.heatmap_geometry_mode.as_constant() == Some(&HeatmapGeometryModeType::Polygon) {
                cx.add(shapes.with_define(programs::POLYGON));
            }
        }
        let texture = cx.res.shader_key(&programs::HEATMAP_TEXTURE, Uniforms::default(), ProjectionVariant::Mercator);
        cx.add(texture);
        if cx.projection.stands() {
            let texture =
                cx.res.shader_key(&programs::HEATMAP_TEXTURE, Uniforms::default(), ProjectionVariant::Terrain);
            cx.add(texture);
        }
    }

    /// The draw of a tile's kernels into the layer's target.
    fn tile(
        &mut self,
        _cx: &mut TileCx<'_, '_, Self>,
        tile: FrameTile<'_, RenderHeatmapLayer>,
        _data: TileData<'_, RenderHeatmapLayer>,
        _previous: Option<HeatmapTile>,
    ) -> Option<HeatmapTile> {
        tile.data_for_pass(RENDER_PASS)?;
        Some(HeatmapTile::default())
    }

    /// Pushes the tiles' draws into the layer's target, of half the
    /// view's size and at least a texel each way, and the layer's draw of
    /// the frame, which colors the target's heat onto it.
    fn prepare(
        &mut self,
        cx: &mut PrepareCx<'_, '_, Self>,
        render_tiles: &[FrameTile<'_, RenderHeatmapLayer>],
        out: &mut Draws,
    ) {
        let viewport_size = cx.frame.view.size();
        let size = mln_gfx::Size::new((viewport_size.width / 2).max(1), (viewport_size.height / 2).max(1));
        // The tiles' draws add their heat to none.
        let target = self
            .target
            .get_or_insert_with(|| cx.res.target(size, TextureChannelDataType::HalfFloat, Rgba::TRANSPARENT));
        target.set_size(&mut cx.res, size);
        let split_density = !cx.res.caps().half_float_render_targets && uses_shapes(cx.values);
        let group = out.target(target);
        let density_range = self.draw_tiles(cx, render_tiles, group, split_density);
        self.draw_texture(cx, out, density_range);
    }

    fn query_radius(data: TileData<'_, RenderHeatmapLayer>, layer: &EvaluatedLayer<Heatmap>) -> f32 {
        data.bucket.query_radius(layer)
    }

    fn hit(
        &self,
        values: &LayerValues<Heatmap>,
        region: &QueryRegion<'_>,
        feature: &dyn GeometryTileFeature,
        geometry: &GeometryCollection,
        feature_state: &FeatureState,
    ) -> Hit {
        let context =
            EvaluationContext::with_zoom_feature_state(region.view.zoom(), Some(feature), Some(feature_state))
                .with_canonical_tile_id(Some(&region.tile_id.canonical))
                .with_world(Some(region.view.world()))
                .with_global_state(region.global_state);
        let radius = values.evaluated.paint.heatmap_radius.evaluate(&context).max(0.0);
        let mode = values.style.layout.heatmap_geometry_mode.as_constant().copied().unwrap_or_default();
        let kind = feature.feature_type();

        if mode == HeatmapGeometryModeType::Point || kind == FeatureType::Point {
            for &point in geometry.iter().flatten() {
                if !(0..EXTENT).contains(&i32::from(point.x)) || !(0..EXTENT).contains(&i32::from(point.y)) {
                    continue;
                }
                let elevation = region.ground_height(point);
                let drawn = Point::new(f64::from(point.x), f64::from(point.y));
                let plane;
                let query = if region.ground.is_some() {
                    plane = region.plane_geometry(elevation, [0.0, 0.0], TranslateAnchorType::Viewport);
                    &plane
                } else {
                    region.geometry
                };
                let size = radius * region.pixels_to_tile_units * region.projector.map_aligned_scale_at(&drawn) as f32;
                if polygon_intersects_buffered_point(query, point, size)
                    && (!region.view.is_globe() || !region.projector.project_as_drawn(&drawn, elevation).occluded)
                {
                    return Hit::InPlace;
                }
            }
            return Hit::Miss;
        }

        if mode == HeatmapGeometryModeType::Polygon && kind == FeatureType::Polygon {
            for polygon in classify_rings(geometry) {
                let Some((outer, holes)) = polygon.split_first() else {
                    continue;
                };
                if signed_area(outer) == 0.0 {
                    continue;
                }
                if region.geometry.iter().any(|&p| {
                    polygon_contains_point(outer, p) && !holes.iter().any(|hole| polygon_contains_point(hole, p))
                }) || intersects_buffered_rings(region, &polygon, radius, true)
                {
                    return Hit::InPlace;
                }
            }
            return Hit::Miss;
        }

        intersects_buffered_rings(region, geometry, radius, kind == FeatureType::Polygon).into()
    }
}

impl RenderHeatmapLayer {
    fn meshes(
        &mut self,
        res: &mut Resources<'_>,
        values: &LayerValues<Heatmap>,
        projection: ProjectionVariant,
        bucket: &HeatmapBucket,
        geometry: &BucketGeometry,
    ) -> Option<Meshes> {
        let mut draws = Meshes { points: None, shapes: Vec::with_capacity(bucket.shapes.len()) };
        for (index, shapes) in bucket.shapes.iter().enumerate() {
            // Shared interior strips of a terrain mesh cancel on flat
            // projections; skip them while replacement layouts load after
            // terrain is turned off.
            if matches!(shapes.shape, Shape::Fold) && !projection.stands() {
                continue;
            }
            let binders = shapes.binders.get(&values.style.id)?;
            let instances = bucket_vertices(geometry, &shapes.instances)?;
            let template = self.template.get_or_insert_with(|| ShapeTemplate::new(res));
            let paint = binders.bind_paint(res, geometry, &values.evaluated.paint);
            let mut shader = res.shader_key(&programs::HEATMAP_SHAPE, paint.uniforms, projection);
            let mut textures = Textures::default();
            if !matches!(shapes.shape, Shape::Line) {
                shader = shader.with_define(programs::POLYGON);
                let table = self.integral.get_or_insert_with(|| {
                    res.image_texture(
                        Rc::new(integral_table()),
                        SamplerState {
                            filter: TextureFilterType::Linear,
                            wrap_u: TextureWrapType::Clamp,
                            wrap_v: TextureWrapType::Clamp,
                            ..Default::default()
                        },
                    )
                });
                textures[INTEGRAL_SLOT] = Some(table.clone());
            }
            let mut instance_bindings = vec![VertexBinding::of::<ShapeInstance>(&instances)];
            if projection.stands() {
                let neighbors = if shapes.has_neighbors() {
                    VertexBinding::of::<Neighbor>(&bucket_vertices(geometry, &shapes.neighbors)?)
                } else {
                    VertexBinding::new(&instances, size_of::<ShapeInstance>() as u32, vec![OWN_THIRD])
                };
                instance_bindings.push(neighbors);
            }
            instance_bindings.extend(paint.vertices);
            let mesh = res.mesh(MeshDesc {
                shader,
                color_mode: ColorMode::additive(),
                cull_face_mode: CullFaceMode::disabled(),
                mode: DrawMode::Triangles(),
                vertices: vec![VertexBinding::of::<Corner>(&template.vertices)],
                vertex_count: ShapeTemplate::VERTEX_COUNT,
                instances: Some(instance_bindings),
                indexes: template.indexes.clone(),
                ranges: ShapeTemplate::ranges(shapes),
                textures,
            });
            draws.shapes.push(ShapeDraw { index, mesh, heights: GroundHeights::default() });
        }
        if bucket.vertices.is_empty() {
            return Some(draws);
        }
        let binders = bucket.paint_property_binders.get(&values.style.id)?;
        let (vertices, indexes) =
            (bucket_vertices(geometry, &bucket.vertices)?, bucket_indexes(geometry, &bucket.triangles)?);
        let paint = binders.bind_paint(res, geometry, &values.evaluated.paint);
        let shader = res.shader_key(&programs::HEATMAP, paint.uniforms, projection);
        let mesh = res.mesh(MeshDesc {
            shader,
            color_mode: ColorMode::additive(),
            cull_face_mode: CullFaceMode::disabled(),
            mode: DrawMode::Triangles(),
            vertices: [VertexBinding::of::<HeatmapLayoutVertex>(&vertices)].into_iter().chain(paint.vertices).collect(),
            vertex_count: bucket.vertices.len(),
            instances: None,
            indexes,
            ranges: bucket.segments.iter().map(SegmentBase::range).collect(),
            textures: Textures::default(),
        });
        draws.points = Some(PointDraw::new(mesh));
        Some(draws)
    }

    /// Pushes the tiles' draws into `target`, the group of the layer's
    /// target, with their meshes in the tiles' values.
    fn draw_tiles(
        &mut self,
        cx: &mut PrepareCx<'_, '_, Self>,
        render_tiles: &[FrameTile<'_, RenderHeatmapLayer>],
        target: &mut Group,
        split_density: bool,
    ) -> f32 {
        /// Effective zero and Gaussian coefficient matching the heatmap vertex
        /// shader, used to bound the extruded kernel quad radius.
        const ZERO: f32 = 1.0 / 255.0 / 16.0;
        const GAUSS_COEF: f32 = 0.398_942_3;

        let PrepareCx { base, values, tiles, res, frame, .. } = cx;

        let evaluated = &values.evaluated.paint;
        let intensity = *evaluated.heatmap_intensity.uniform();
        let max_radius = |binders: &HeatmapBinders| {
            binders.heatmap_radius.statistics.max().unwrap_or_else(|| {
                evaluated.heatmap_radius.constant_or(&HeatmapPaintProperties::default_heatmap_radius())
            })
        };
        let max_weight = |binders: &HeatmapBinders| {
            binders.heatmap_weight.statistics.max().unwrap_or_else(|| {
                evaluated.heatmap_weight.constant_or(&HeatmapPaintProperties::default_heatmap_weight())
            })
        };
        // All tiles share the density target. On unsigned targets reserve
        // room for overlapping fills and their edges before cancellation.
        let mut density_range = if split_density { 4.0_f32 } else { 0.0 };
        let min_zoom = render_tiles.iter().map(|tile| tile.id().canonical.z).min().unwrap_or(0);
        for tile in render_tiles {
            let tile_id = tile.id();

            let Some(render_data) = tile.data_for_pass(RENDER_PASS) else {
                continue;
            };
            // While siblings load, draw their parent once. A sparse
            // ancestor draws only its uncovered parts, so its descendants
            // supply their own heat.
            if tile.mask().is_empty()
                || (!render_data.geometry().sparse()
                    && (min_zoom..tile_id.canonical.z).rev().any(|z| tiles.get(&tile_id.scaled_to(z)).is_some()))
            {
                continue;
            }
            let Some((changes, cached)) = tiles.take_changes(&tile_id) else {
                continue;
            };
            if tile.mask().is_whole() {
                if cached.masked.take().is_some() {
                    cached.meshes = None;
                }
            } else if changes.paint || cached.masked.as_ref().is_none_or(|m| &m.mask != tile.mask()) {
                let Some(mut bucket) = render_data.bucket.masked(&base.style.base().id, tile.mask()) else { continue };
                let mut geometry = BucketGeometry::default();
                bucket.upload(&mut Upload::geometry(&mut geometry, res));
                cached.masked = Some(Box::new(Masked { mask: tile.mask().clone(), bucket, geometry }));
                cached.meshes = None;
            }
            let (bucket, geometry) = match &cached.masked {
                Some(masked) => (&masked.bucket, &masked.geometry),
                None => (render_data.bucket, render_data.geometry()),
            };
            let repaint = changes.paint && cached.meshes.is_some();
            if cached.meshes.is_none() {
                cached.meshes = self.meshes(res, values, base.projection_variant, bucket, geometry);
            }
            let Some(draws) = &mut cached.meshes else { continue };
            let target_draw = Draw { depth: Depth::Off, ..Draw::DEFAULT };
            for draw in &mut draws.shapes {
                let shapes = &bucket.shapes[draw.index];
                let Some(binders) = shapes.binders.get(&base.style.base().id) else { continue };
                if split_density && matches!(shapes.shape, Shape::Fill) {
                    density_range = density_range.max(4.0 * max_weight(binders) * intensity);
                }
                if repaint && let Some(paint) = binders.bind_paint(res, geometry, evaluated).vertices {
                    draw.mesh.set_paint(res, &paint);
                }
                if let Some(ground) = frame.ground.as_deref() {
                    let buffer = if shapes.has_neighbors() {
                        draw.heights.stand(res, ground, tile_id.to_unwrapped(), shapes.positions.iter().copied())
                    } else {
                        draw.heights.stand(
                            res,
                            ground,
                            tile_id.to_unwrapped(),
                            shapes.positions.as_chunks::<3>().0.iter().flat_map(|&[a, b, c]| [a, b, c, c]),
                        )
                    };
                    if let Some(buffer) = buffer {
                        let attribute =
                            VertexAttribute { name: "ground_height", format: AttributeDataType::Float4, offset: 0 };
                        draw.mesh.set_paint(
                            res,
                            &VertexBinding::new(&buffer, size_of::<[f32; 4]>() as u32, vec![attribute]),
                        );
                    }
                }
                let (drawable, projection) = Self::tile_uniforms(&tile_id, binders, frame);
                let grid = matches!(shapes.shape, Shape::Line)
                    && needs_globe_grid(
                        projection.projection_transition,
                        drawable.globe_extrude_scale,
                        max_radius(binders) * (4.0 / 3.0),
                        2.0 * MAX_QUAD_SAG_PX,
                    );
                let range = usize::from(grid);
                target.push_ranges_at(&draw.mesh, range..range + 1, tile_id, &projection, target_draw, drawable);
            }
            let Some(draw) = &mut draws.points else { continue };
            let Some(binders) = bucket.paint_property_binders.get(&base.style.base().id) else {
                continue;
            };
            if repaint && let Some(paint) = binders.bind_paint(res, geometry, evaluated).vertices {
                draw.set_paint(res, &paint, |_| per_quad(paint.clone()));
            }
            // Over terrain, the kernels stand on the frame's ground. They
            // don't hide behind it: their density adds up on the screen.
            let ground = frame.ground.as_deref();
            let centers = &bucket.centers;
            draw.stand(res, ground, tile_id.to_unwrapped(), "ground_height", centers);
            let (drawable, projection) = Self::tile_uniforms(&tile_id, binders, frame);
            let scale = (-2.0 * (ZERO / (max_weight(binders).max(ZERO) * intensity.max(ZERO) * GAUSS_COEF)).ln())
                .max(0.0)
                .sqrt()
                / 3.0;
            // The heatmap target is half the viewport's resolution per axis, so
            // 2 * MAX_QUAD_SAG_PX screen pixels of outer-quad sag is MAX_QUAD_SAG_PX
            // heatmap texels.
            let use_grid = needs_globe_grid(
                projection.projection_transition,
                drawable.globe_extrude_scale,
                max_radius(binders) * scale,
                2.0 * MAX_QUAD_SAG_PX,
            );
            let projection_variant = base.projection_variant;
            let mesh = draw.mesh(use_grid, |heights_buffer| {
                let vertices = bucket_vertices(geometry, &bucket.vertices)?;
                let paint = binders.bind_paint(res, geometry, evaluated);
                let template = self.grid.get_or_insert_with(|| PointGridTemplate::new(res));
                let mut instances = vec![per_quad(VertexBinding::of::<HeatmapLayoutVertex>(&vertices))];
                if let Some(paint) = paint.vertices {
                    instances.push(per_quad(paint));
                }
                if let Some(heights) = heights_buffer {
                    instances.push(per_quad(height_binding(heights, "ground_height")));
                }
                let shader = res.shader_key(&programs::HEATMAP_GRID, paint.uniforms, projection_variant);
                Some(res.mesh(MeshDesc {
                    shader,
                    color_mode: ColorMode::additive(),
                    cull_face_mode: CullFaceMode::disabled(),
                    mode: DrawMode::Triangles(),
                    vertices: vec![template.vertex_binding()],
                    vertex_count: GRID_VERTICES,
                    instances: Some(instances),
                    indexes: template.indexes(),
                    ranges: vec![PointGridTemplate::range(bucket.vertices.len() / 4)],
                    textures: Textures::default(),
                }))
            });
            target.push_at(mesh, tile_id, &projection, target_draw, drawable);
        }

        target.block(&Self::tile_props(evaluated, density_range));
        density_range
    }

    /// The block and the projection of the draw of `tile_id`, whose bucket's
    /// binders are `binders`.
    fn tile_uniforms(
        tile_id: &OverscaledTileID,
        binders: &HeatmapBinders,
        frame: &LayerFrame<'_>,
    ) -> (HeatmapDrawableUBO, ProjectionUBO) {
        let zoom = frame.view.zoom() as f32;
        let tile_id = tile_id.to_unwrapped();
        let projection = tile_projection_ubo(&tile_id, frame, TileTransform::NONE);
        let drawable = HeatmapDrawableUBO {
            matrix: projection.fallback_matrix,
            extrude_scale: tile_id.pixels_to_tile_units(1.0, zoom),
            weight_t: binders.heatmap_weight.interpolation_factor(zoom),
            radius_t: binders.heatmap_radius.interpolation_factor(zoom),
            globe_extrude_scale: globe_extrude_scale(frame.view, &tile_id),
        };
        (drawable, projection)
    }

    /// The block that the tiles' draws into the target share, of a
    /// layer of the paint values `evaluated`.
    fn tile_props(
        evaluated: &HeatmapPaintProperties<PossiblyEvaluated>,
        density_range: f32,
    ) -> HeatmapEvaluatedPropsUBO {
        HeatmapEvaluatedPropsUBO {
            weight: evaluated.heatmap_weight.constant_or(&HeatmapPaintProperties::default_heatmap_weight()),
            radius: evaluated.heatmap_radius.constant_or(&HeatmapPaintProperties::default_heatmap_radius()),
            intensity: *evaluated.heatmap_intensity.uniform(),
            density_range,
        }
    }

    /// Apply the color ramp and fog to the accumulated heat.
    fn draw_texture(&mut self, cx: &mut PrepareCx<'_, '_, Self>, out: &mut Draws, density_range: f32) {
        let RenderHeatmapLayer { color_ramp, target, shared_texture_vertices, texture, color_ramp_texture, .. } = self;
        let Some(target) = target.as_ref() else {
            return;
        };
        let ground_depth = cx.frame.ground.as_deref().filter(|_| cx.frame.fog).and_then(FrameGround::depth);
        let variant = ProjectionVariant::new(false, ground_depth.is_some());
        let res = &mut cx.res;
        if !color_ramp_texture.as_ref().is_some_and(|(image, _)| Rc::ptr_eq(image, color_ramp)) {
            let sampler = SamplerState {
                filter: TextureFilterType::Linear,
                wrap_u: TextureWrapType::Clamp,
                wrap_v: TextureWrapType::Clamp,
                ..Default::default()
            };
            let texture = res.image_texture(Rc::clone(color_ramp), sampler);
            *color_ramp_texture = Some((Rc::clone(color_ramp), texture));
        }
        let color_ramp = color_ramp_texture.as_ref().map(|(_, texture)| texture);
        if let Some((_, draw)) = texture.as_mut().filter(|(drawn, _)| *drawn == variant) {
            draw.set_texture(res, COLOR_RAMP_SLOT, color_ramp);
            draw.set_texture(res, GROUND_DEPTH_SLOT, ground_depth);
        } else {
            let vertices = shared_texture_vertices
                .get_or_insert_with(|| res.vertices(&crate::layers::heatmap::heatmap_texture_vertices()))
                .clone();
            let mut textures = Textures::default();
            textures[IMAGE_SLOT] = Some(target.texture().clone());
            textures[COLOR_RAMP_SLOT] = color_ramp.cloned();
            textures[GROUND_DEPTH_SLOT] = ground_depth.cloned();
            let indexes: IndexBuffer = res.indexes(&quad_triangle_indices());
            let shader = res.shader_key(&programs::HEATMAP_TEXTURE, Uniforms::default(), variant);
            let mesh = res.mesh(MeshDesc {
                shader,
                color_mode: ColorMode::alpha_blended(),
                cull_face_mode: CullFaceMode::disabled(),
                mode: DrawMode::Triangles(),
                vertices: vec![VertexBinding::of::<HeatmapLayoutVertex>(&vertices)],
                vertex_count: 4,
                instances: None,
                indexes,
                ranges: vec![QUAD_RANGE],
                textures,
            });
            *texture = Some((variant, mesh));
        }
        let Some((_, draw)) = texture.as_ref() else {
            return;
        };
        let size = cx.destination_size();
        let m = orthographic(0.0, f64::from(size.width), f64::from(size.height), 0.0, -1.0, 1.0);
        let (inv_w_slope, inv_w_intercept) = if cx.frame.fog && ground_depth.is_none() {
            mln_engine::draw::projection::ground_inv_w(cx.frame)
        } else {
            Default::default()
        };
        let props = HeatmapTexturePropsUBO {
            matrix: m.as_mat4().to_cols_array(),
            opacity: *cx.values.evaluated.paint.heatmap_opacity.uniform(),
            inv_w_slope,
            inv_w_intercept,
            density_range,
            pad1: 0.0,
            pad2: 0.0,
            pad3: 0.0,
        };
        out.main().push(draw, Draw::DEFAULT, ()).block(&props);
    }
}
