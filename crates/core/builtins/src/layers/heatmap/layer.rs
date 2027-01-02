// The tiles are drawn (additively, kernel density) into a half-float
// target of the layer's own; the layer's draw on the frame colors that
// texture through the color ramp.

use std::rc::Rc;

use half::slice::HalfFloatSliceExt as _;
use mln_engine::draw::ground::{FrameGround, GroundHeights, height_binding};
use mln_engine::draw::projection::{TileTransform, globe_extrude_scale, globe_ray_matrix, tile_projection_ubo};
use mln_engine::draw::rows::{FeatureRowVertex, FeatureRows};
use mln_engine::draw::{
    Depth, Draw, Draws, Group, IndexBuffer, LayerFrame, Mesh, MeshDesc, Pass, Resources, Target, Texture, Textures,
    Uniforms, VertexAttribute, VertexBinding, VertexBuffer,
};
use mln_engine::geo::intersection_tests::{
    polygon_contains_point, polygon_intersects_buffered_line, polygon_intersects_buffered_point,
};
use mln_engine::layer::{
    Bucket, BucketGeometry, EvaluateCx, EvaluatedLayer, Evaluation, Features, FrameTile, GroundDepth, Hit, Layer,
    LayerValues, OnTerrain, PrepareCx, QueryRegion, ShadersCx, TileCx, TileData, Upload, bucket_vertices,
};
use mln_engine::tile::OverscaledTileID;
use mln_gfx::gfx_types::AttributeDataType;
use mln_gfx::gpu::{ShaderKey, TextureFormat};
use mln_gfx::projection_variant::ProjectionVariant;
use mln_gfx::shaders::bindings::{TextureSlot, VerticesBinding};
use mln_gfx::shaders::layer_ubo::ProjectionUBO;
use mln_gfx::shaders::program::Variants;
use mln_gfx::texture2d::SamplerState;
use mln_gfx::types::{TextureChannelDataType, TextureFilterType, TextureWrapType};
use mln_gfx::{ColorMode, CullFaceMode, DrawMode, Rgba};
use mln_style::bitmap::PremultipliedImage;
use mln_style::constants::EXTENT;
use mln_style::expression::EvaluationContext;
use mln_style::feature::{FeatureState, GeometryRef, GeometryTileFeature, classify_rings, signed_area};
use mln_style::geometry::{FeatureType, Point};
use mln_style::layers::heatmap_layer_properties::{default_heatmap_color, paint_slots};
use mln_style::layers::{HEATMAP_PAINT_SCHEMA, Heatmap, HeatmapLayoutStyle, HeatmapPaint};
use mln_style::size::Size;
use mln_style::types::{HeatmapGeometryModeType, TranslateAnchorType};

use super::MAX_HEATMAP_RADIUS;
use super::mask::{Bounds, visible_bounds};
use super::shape::{
    Corner, INTEGRAL_TABLE_SIDE, Neighbor, OWN_THIRD, Shape, ShapeInstance, ShapeTemplate, integral_table,
};
use crate::layers::color_ramp::{BLENDED_RAMP_WIDTH, ColorRampState, color_ramp, color_ramp_image};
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
const ROW_TEXTURE: TextureSlot = programs::HEATMAP.texture_slot("feature_rows");
const ROW_BUFFER: VerticesBinding = programs::HEATMAP_BUFFER.vertices_binding("featureRows");
const INTEGRAL_SLOT: TextureSlot = programs::HEATMAP_SHAPE.texture_slot("integral");

/// The pass the layer's draws draw in, onto the frame and into its render
/// target.
const RENDER_PASS: Pass = Pass::Translucent;

/// Desired density target texels per Gaussian standard deviation (`sigma = radius / 3`)
/// for point and line kernels.
///
/// Keeping texels at or below `sigma / 1.5` bounds bilinear peak attenuation on
/// 2D point kernels (<= 10.5%) and ridge attenuation on 1D line kernels (<= 5.4%)
/// while allowing large radii to rasterize at coarse resolution.
const POINT_LINE_TEXELS_PER_SIGMA: f32 = 1.5;

/// Desired density target texels per Gaussian standard deviation for polygon
/// shapes.
///
/// A polygon edge integrates the Gaussian (`Phi(x / sigma)`), whose second
/// derivative peaks at `0.242 / sigma^2`, so bilinear error stays within
/// `0.03 * (h / sigma)^2` (~3% at `h = sigma`). Sampling at `sigma / 1.0`
/// preserves smooth edges without oversampling medium-radius polygon layers.
const POLYGON_TEXELS_PER_SIGMA: f32 = 1.0;

/// Coarsest allowed density target scale, in target texels per logical pixel
/// (one texel per 8 logical pixels).
const MIN_TARGET_SCALE: f32 = 0.125;

/// Multiplicative step between quantized target scales (powers of two).
const TARGET_SCALE_STEP: f32 = 2.0;

/// Hysteresis factor around step boundaries so continuous zooming or pitching
/// does not reallocate the density target on every frame.
const TARGET_SCALE_HYSTERESIS: f32 = 1.15;

/// Tracks the quantized density-target scale (texels per logical pixel) across
/// frames with hysteresis.
#[derive(Clone, Copy, Debug, Default)]
struct TargetScale {
    current: Option<f32>,
}

impl TargetScale {
    fn update(&mut self, base_desired: Option<f32>, foreshortening: f32, max_scale: f32) -> f32 {
        let max_scale = if max_scale.is_finite() && max_scale > 0.0 { max_scale } else { 1.0 };
        let min_scale = MIN_TARGET_SCALE.min(max_scale);

        let Some(base_desired) = base_desired else {
            let scale = if let Some(current) = self.current {
                current.clamp(min_scale, max_scale)
            } else {
                let default_sigma = HEATMAP_PAINT_SCHEMA.default_value::<f32>(paint_slots::HEATMAP_RADIUS) / 3.0;
                Self::quantize(POINT_LINE_TEXELS_PER_SIGMA / default_sigma, min_scale, max_scale)
            };
            self.current = Some(scale);
            return scale;
        };

        let foreshortening = foreshortening.clamp(0.0, 1.0);
        let desired = if foreshortening > 0.0 { base_desired / foreshortening } else { f32::INFINITY };

        let scale = match self.current {
            Some(current) if current >= min_scale && current <= max_scale => {
                let needs_finer = current < max_scale && desired > current * TARGET_SCALE_HYSTERESIS;
                let can_coarsen =
                    current > min_scale && desired < current / (TARGET_SCALE_STEP * TARGET_SCALE_HYSTERESIS);
                if needs_finer || can_coarsen { Self::quantize(desired, min_scale, max_scale) } else { current }
            }
            _ => Self::quantize(desired, min_scale, max_scale),
        };
        self.current = Some(scale);
        scale
    }

    fn quantize(desired: f32, min_scale: f32, max_scale: f32) -> f32 {
        if !desired.is_finite() || desired >= max_scale {
            return max_scale;
        }
        if desired <= min_scale {
            return min_scale;
        }
        let step = TARGET_SCALE_STEP.powf(desired.log(TARGET_SCALE_STEP).ceil());
        step.clamp(min_scale, max_scale)
    }
}

/// Vertical screen-space foreshortening (`dy_screen / dy_ground`) of a flat
/// kernel halfway between the viewport center and its top edge.
///
/// At `pitch == 0` every point on the ground plane shares the same depth, so
/// this is `1.0`. As the camera pitches toward the horizon, distant kernels
/// compress along the view axis by `cos^2(pitch + alpha) / (cos(pitch) * cos^2(alpha))`,
/// where `alpha = fov / 4`.
fn pitch_foreshortening(pitch: f64, fov: f64) -> f32 {
    if pitch <= 0.0 {
        return 1.0;
    }
    let alpha = 0.25 * fov.max(0.0);
    let top_angle = pitch + alpha;
    if top_angle >= std::f64::consts::FRAC_PI_2 {
        return 0.0;
    }
    let cos_pitch = pitch.cos();
    let cos_alpha = alpha.cos();
    let denom = cos_pitch * cos_alpha * cos_alpha;
    if denom <= 0.0 {
        return 0.0;
    }
    let cos_top = top_angle.cos();
    ((cos_top * cos_top) / denom).clamp(0.0, 1.0) as f32
}

fn uses_shapes(values: &LayerValues) -> bool {
    matches!(
        HeatmapLayoutStyle::new(values.style.layout()).heatmap_geometry_mode().as_constant(),
        Some(HeatmapGeometryModeType::Line | HeatmapGeometryModeType::Polygon)
    )
}

fn texture_shader(res: &Resources<'_>, values: &LayerValues, projection: ProjectionVariant) -> ShaderKey {
    let mut shader = res.shader_key(&programs::HEATMAP_TEXTURE, Uniforms::default(), projection);
    shader.set_define(programs::SHAPES, uses_shapes(values));
    shader
}

fn intersects_buffered_rings<'a>(
    region: &QueryRegion<'_>,
    geometry: impl Into<GeometryRef<'a>>,
    radius: f32,
    close: bool,
) -> bool {
    let shape_radius = radius.max(1.0);
    let is_globe = region.view.is_globe();
    for ring in geometry.into() {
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
    bounds: Bounds,
    bucket: HeatmapBucket,
    geometry: BucketGeometry,
}

#[derive(Default)]
struct Meshes {
    point_rows: Option<FeatureRows>,
    line_rows: Option<FeatureRows>,
    polygon_rows: Option<FeatureRows>,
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
    /// Quantized density-target scale (texels per logical pixel), kept with
    /// hysteresis across frames.
    target_scale: TargetScale,

    shared_texture_vertices: Option<VertexBuffer>,
    /// The color pass depends on the density encoding and the depth binding.
    texture: Option<(ShaderKey, Mesh)>,
    /// The texture of the color ramp image that `texture` samples, made
    /// again for a new image.
    color_ramp_texture: Option<(Rc<PremultipliedImage>, Texture)>,
    /// Shared 3 by 3 grid template instanced for large kernels on the globe,
    /// created on first use.
    grid: Option<PointGridTemplate>,
}

impl RenderHeatmapLayer {
    fn update_color_ramp(&mut self, values: &LayerValues) {
        let mut color_value = color_ramp(&values.transitioning, paint_slots::HEATMAP_COLOR);
        if color_value.is_undefined() {
            color_value = default_heatmap_color();
        }

        // The texture shares the ramp image, so a new one replaces it.
        if let Some(image) = color_ramp_image(
            color_value,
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
    const CHECKS_KEEPS: bool = false;

    fn wants_update(&self, _values: &LayerValues) -> bool {
        false
    }

    const TERRAIN: OnTerrain = OnTerrain::Stands(GroundDepth::Fog);

    fn new(_values: &LayerValues) -> Self {
        RenderHeatmapLayer {
            color_ramp: Rc::new(PremultipliedImage::new(Size::new(256, 1))),
            color_ramp_state: ColorRampState::default(),
            integral: None,
            template: None,
            target: None,
            target_scale: TargetScale::default(),
            shared_texture_vertices: None,
            texture: None,
            color_ramp_texture: None,
            grid: None,
        }
    }

    fn evaluate(&mut self, cx: EvaluateCx<'_>) -> Evaluation {
        // Build the ramp here rather than in transition(), which has no global state.
        let ramp_changed = self
            .color_ramp_state
            .update(color_ramp(&cx.values.transitioning, paint_slots::HEATMAP_COLOR), cx.parameters);
        if ramp_changed {
            self.update_color_ramp(cx.values);
        }
        let evaluated = &*cx.evaluated;
        if HeatmapPaint::new(&evaluated.paint).heatmap_opacity() > 0.0 {
            Evaluation {
                lighting_mix: Some(HeatmapPaint::new(&evaluated.paint).heatmap_lighting_mix()),
                changed: ramp_changed,
                ..Evaluation::TRANSLUCENT
            }
        } else {
            Evaluation { changed: ramp_changed, ..Evaluation::NONE }
        }
    }

    /// The kernels' shader, of the variant that reads the constant paint
    /// values from uniforms, and the color pass with and without a depth texture.
    fn shaders(&self, cx: &mut ShadersCx<'_, '_>) {
        let uniforms = HeatmapBinders::uniforms(&cx.values.evaluated.paint);
        let buffers = cx.res.caps().binds_vertex_buffers();
        let kernels = cx.res.shader_key(
            if buffers { &programs::HEATMAP_BUFFER } else { &programs::HEATMAP },
            uniforms,
            cx.projection,
        );
        cx.add(kernels);
        if cx.projection.is_globe() {
            let grid = cx.res.shader_key(
                if buffers { &programs::HEATMAP_GRID_BUFFER } else { &programs::HEATMAP_GRID },
                uniforms,
                cx.projection,
            );
            cx.add(grid);
        }
        // Polygon mode draws line features as lines too.
        if uses_shapes(cx.values) {
            let shapes = cx.res.shader_key(
                if buffers { &programs::HEATMAP_SHAPE_BUFFER } else { &programs::HEATMAP_SHAPE },
                uniforms,
                cx.projection,
            );
            cx.add(shapes.clone());
            if HeatmapLayoutStyle::new(cx.values.style.layout()).heatmap_geometry_mode().as_constant()
                == Some(&HeatmapGeometryModeType::Polygon)
            {
                cx.add(shapes.with_define(programs::POLYGON));
            }
        }
        cx.add(texture_shader(&cx.res, cx.values, ProjectionVariant::Mercator));
        if cx.projection.stands() {
            cx.add(texture_shader(&cx.res, cx.values, ProjectionVariant::Terrain));
        }
    }

    /// The draw of a tile's kernels into the layer's target.
    fn tile(
        &mut self,
        _cx: &mut TileCx<'_, '_>,
        tile: FrameTile<'_, RenderHeatmapLayer>,
        _data: TileData<'_, RenderHeatmapLayer>,
        _previous: Option<HeatmapTile>,
    ) -> Option<HeatmapTile> {
        tile.data_for_pass(RENDER_PASS)?;
        Some(HeatmapTile::default())
    }

    /// Pushes the tiles' draws into the layer's target, sized from the
    /// smallest visible kernel radius, and the layer's draw of the frame,
    /// which colors the target's heat onto it.
    fn prepare(
        &mut self,
        cx: &mut PrepareCx<'_, '_, Self>,
        render_tiles: &[FrameTile<'_, RenderHeatmapLayer>],
        out: &mut Draws,
    ) {
        let viewport_size = cx.frame.view.size();
        let dest = cx.destination_size();
        let max_side = cx.res.caps().max_texture_size.max(1);
        let max_dim = viewport_size.width.max(viewport_size.height).max(1) as f32;
        let gpu_max_scale = max_side as f32 / max_dim;
        let dest_scale = (dest.width as f32 / viewport_size.width.max(1) as f32)
            .max(dest.height as f32 / viewport_size.height.max(1) as f32);
        let max_scale = cx.frame.pixel_ratio().min(dest_scale).min(gpu_max_scale);
        let desired_scale = Self::visible_desired_scale(cx, render_tiles);
        let foreshortening = pitch_foreshortening(cx.frame.view.pitch(), cx.frame.view.fov());
        let target_scale = self.target_scale.update(desired_scale, foreshortening, max_scale);
        let size = mln_gfx::Size::new(
            ((f64::from(viewport_size.width) * f64::from(target_scale)).round() as u32).clamp(1, max_side),
            ((f64::from(viewport_size.height) * f64::from(target_scale)).round() as u32).clamp(1, max_side),
        );
        // The tiles' draws add their heat to none.
        let target = self
            .target
            .get_or_insert_with(|| cx.res.target(size, TextureChannelDataType::HalfFloat, Rgba::TRANSPARENT));
        target.set_size(&mut cx.res, size);
        let group = out.target(target);
        let density_range = self.draw_tiles(cx, render_tiles, group, target_scale);
        // Bilinear slopes change abruptly at texel boundaries. On an enlarged
        // density texture this makes saturated contours wobble as the map pans.
        let cubic_size = if size.width < dest.width || size.height < dest.height {
            [size.width as f32, size.height as f32]
        } else {
            [0.0; 2]
        };
        self.draw_texture(cx, out, density_range, cubic_size);
    }

    fn query_radius(data: TileData<'_, RenderHeatmapLayer>, layer: &EvaluatedLayer) -> f32 {
        data.bucket.query_radius(layer)
    }

    fn hit(
        &self,
        values: &LayerValues,
        region: &QueryRegion<'_>,
        feature: &dyn GeometryTileFeature,
        geometry: GeometryRef<'_>,
        feature_state: &FeatureState,
    ) -> Hit {
        let context =
            EvaluationContext::with_zoom_feature_state(region.view.zoom(), Some(feature), Some(feature_state))
                .with_canonical_tile_id(Some(&region.tile_id.canonical))
                .with_world(Some(region.view.world()))
                .with_global_state(region.global_state);
        let radius = HeatmapPaint::new(&values.evaluated.paint)
            .heatmap_radius()
            .evaluate_shown(&context)
            .clamp(0.0, MAX_HEATMAP_RADIUS);
        let mode = HeatmapLayoutStyle::new(values.style.layout())
            .heatmap_geometry_mode()
            .as_constant::<HeatmapGeometryModeType>()
            .copied()
            .unwrap_or_default();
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
        values: &LayerValues,
        projection: ProjectionVariant,
        source: TileData<'_, Self>,
        bucket: &HeatmapBucket,
        geometry: &BucketGeometry,
    ) -> Option<Meshes> {
        let buffers = res.caps().binds_vertex_buffers();
        let mut draws = Meshes { shapes: Vec::with_capacity(bucket.shapes.len()), ..Default::default() };
        let upload = |res: &mut Resources<'_>, binders: &HeatmapBinders| {
            FeatureRows::upload(res, source.geometry(), &binders.interleaved_vertex_buffer)
        };
        for (index, shapes) in bucket.shapes.iter().enumerate() {
            // Shared interior strips of a terrain mesh cancel on flat
            // projections; skip them while replacement layouts load after
            // terrain is turned off.
            if matches!(shapes.shape, Shape::Fold) && !projection.stands() {
                continue;
            }
            let binders = source.bucket.shape_paint(shapes.shape).get(&values.style.id)?;
            let instances = bucket_vertices(geometry, &shapes.instances)?;
            let template = self.template.get_or_insert_with(|| ShapeTemplate::new(res));
            let uniforms = binders.row_uniforms(&values.evaluated.paint);
            let mut shader = res.shader_key(
                if buffers { &programs::HEATMAP_SHAPE_BUFFER } else { &programs::HEATMAP_SHAPE },
                uniforms,
                projection,
            );
            let mut textures = Textures::default();
            if !matches!(shapes.shape, Shape::Line) {
                shader = shader.with_define(programs::POLYGON);
                let table = self.integral.get_or_insert_with(|| {
                    let texture = res.texture(
                        TextureFormat::R16Float,
                        SamplerState {
                            filter: TextureFilterType::Linear,
                            wrap_u: TextureWrapType::Clamp,
                            wrap_v: TextureWrapType::Clamp,
                            ..Default::default()
                        },
                    );
                    let data = integral_table();
                    let bytes = bytemuck::cast_slice::<u16, u8>(data.reinterpret_cast());
                    let size = mln_gfx::Size::new(INTEGRAL_TABLE_SIDE, INTEGRAL_TABLE_SIDE);
                    if let Err(error) = res.write_texture(&texture, bytes, size) {
                        res.fail(format!("Uploading heatmap integral table failed: {error}"));
                    }
                    texture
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
            let rows = if matches!(shapes.shape, Shape::Line) { &mut draws.line_rows } else { &mut draws.polygon_rows };
            if shader.includes(Variants::PerVertex) {
                instance_bindings
                    .push(VertexBinding::of::<FeatureRowVertex>(&bucket_vertices(geometry, &shapes.features)?));
                if rows.is_none() {
                    *rows = Some(upload(res, binders)?);
                }
            }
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
            if let Some(rows) = rows {
                rows.bind(res, &mesh, ROW_BUFFER, ROW_TEXTURE);
            }
            draws.shapes.push(ShapeDraw { index, mesh, heights: GroundHeights::default() });
        }
        if bucket.vertices.is_empty() {
            return Some(draws);
        }
        let binders = source.bucket.paint_property_binders.get(&values.style.id)?;
        let vertices = bucket_vertices(geometry, &bucket.vertices)?;
        let indexes = res.quad_indexes();
        let uniforms = binders.row_uniforms(&values.evaluated.paint);
        let shader =
            res.shader_key(if buffers { &programs::HEATMAP_BUFFER } else { &programs::HEATMAP }, uniforms, projection);
        let mut bindings = vec![VertexBinding::of::<HeatmapLayoutVertex>(&vertices)];
        if shader.includes(Variants::PerVertex) {
            bindings.push(VertexBinding::of::<FeatureRowVertex>(&bucket_vertices(geometry, &bucket.features)?));
            draws.point_rows = Some(upload(res, binders)?);
        }
        let mesh = res.mesh(MeshDesc {
            shader,
            color_mode: ColorMode::additive(),
            cull_face_mode: CullFaceMode::disabled(),
            mode: DrawMode::Triangles(),
            vertices: bindings,
            vertex_count: bucket.vertices.len(),
            instances: None,
            indexes,
            ranges: bucket.segments.iter().map(SegmentBase::range).collect(),
            textures: Textures::default(),
        });
        if let Some(rows) = &draws.point_rows {
            rows.bind(res, &mesh, ROW_BUFFER, ROW_TEXTURE);
        }
        draws.points = Some(PointDraw::new(mesh));
        Some(draws)
    }

    /// Desired unforeshortened density-target scale (texels per logical pixel)
    /// across the tiles `draw_tiles` will draw, or `None` when no visible tile
    /// holds geometry and the radius is data-driven.
    fn visible_desired_scale(
        cx: &PrepareCx<'_, '_, Self>,
        render_tiles: &[FrameTile<'_, RenderHeatmapLayer>],
    ) -> Option<f32> {
        let evaluated = HeatmapPaint::new(&cx.values.evaluated.paint);
        let constant = evaluated.heatmap_radius().constant();
        let mode = HeatmapLayoutStyle::new(cx.values.style.layout())
            .heatmap_geometry_mode()
            .as_constant::<HeatmapGeometryModeType>()
            .copied();
        // Fast path: point and line modes have no polygon shapes, so a uniform
        // radius determines the desired scale without scanning tiles.
        if let Some(radius) = constant
            && mode != Some(HeatmapGeometryModeType::Polygon)
        {
            return Some(POINT_LINE_TEXELS_PER_SIGMA / (radius.clamp(1.0, MAX_HEATMAP_RADIUS) / 3.0));
        }

        let layer_id = &cx.base.style.base().id;
        let mut min_point_line: Option<f32> = None;
        let mut min_polygon: Option<f32> = None;
        for tile in render_tiles {
            let Some(render_data) = tile.data_for_pass(RENDER_PASS) else {
                continue;
            };
            if tile.mask().is_empty() {
                continue;
            }
            let (pl, poly) = render_data.bucket.min_radius_by_kind(layer_id, constant);
            if let Some(radius) = pl {
                min_point_line = Some(min_point_line.map_or(radius, |current| current.min(radius)));
            }
            if let Some(radius) = poly {
                min_polygon = Some(min_polygon.map_or(radius, |current| current.min(radius)));
            }
        }
        let pl_desired = min_point_line.map(|r| POINT_LINE_TEXELS_PER_SIGMA / (r.clamp(1.0, MAX_HEATMAP_RADIUS) / 3.0));
        let poly_desired = min_polygon.map(|r| POLYGON_TEXELS_PER_SIGMA / (r.clamp(1.0, MAX_HEATMAP_RADIUS) / 3.0));
        pl_desired
            .into_iter()
            .chain(poly_desired)
            .reduce(f32::max)
            .or_else(|| constant.map(|r| POLYGON_TEXELS_PER_SIGMA / (r.clamp(1.0, MAX_HEATMAP_RADIUS) / 3.0)))
    }

    /// Pushes the tiles' draws into `target`, the group of the layer's
    /// target, with their meshes in the tiles' values.
    fn draw_tiles(
        &mut self,
        cx: &mut PrepareCx<'_, '_, Self>,
        render_tiles: &[FrameTile<'_, RenderHeatmapLayer>],
        target: &mut Group,
        target_scale: f32,
    ) -> f32 {
        /// Effective zero and Gaussian coefficient matching the heatmap vertex
        /// shader, used to bound the extruded kernel quad radius.
        const ZERO: f32 = 1.0 / 255.0 / 128.0;
        const GAUSS_COEF: f32 = 0.398_942_3;

        let max_sag_px = MAX_QUAD_SAG_PX / target_scale;

        let PrepareCx { base, values, tiles, res, frame, .. } = cx;

        let evaluated = HeatmapPaint::new(&values.evaluated.paint);
        let intensity = evaluated.heatmap_intensity();
        let max_radius = |binders: &HeatmapBinders| {
            binders
                .heatmap_radius
                .statistics
                .max()
                .unwrap_or_else(|| *evaluated.heatmap_radius().uniform())
                .min(MAX_HEATMAP_RADIUS)
        };
        let max_weight = |binders: &HeatmapBinders| {
            binders.heatmap_weight.statistics.max().unwrap_or_else(|| *evaluated.heatmap_weight().uniform())
        };
        let point_reach = |binders: &HeatmapBinders| {
            let scale = (-2.0 * (ZERO / (max_weight(binders).max(ZERO) * intensity.max(ZERO) * GAUSS_COEF)).ln())
                .max(0.0)
                .sqrt()
                / 3.0;
            max_radius(binders) * scale
        };
        // All tiles share the density target. On unsigned targets reserve
        // room for overlapping fills and their edges before cancellation.
        let split_density = !res.caps().half_float_render_targets() && uses_shapes(values);
        let mut density_range = if split_density { 4.0_f32 } else { 0.0 };
        for tile in render_tiles {
            let tile_id = tile.id();

            let Some(render_data) = tile.data_for_pass(RENDER_PASS) else {
                continue;
            };
            let mask = tile.mask();
            if mask.is_empty() {
                continue;
            }
            let Some((changes, cached)) = tiles.take_changes(&tile_id) else {
                continue;
            };
            if mask.is_whole() {
                if cached.masked.take().is_some() {
                    cached.meshes = None;
                }
            } else {
                let source = render_data.bucket;
                let layer = &values.style.id;
                let points = source.paint_property_binders.get(layer).map_or(0.0, point_reach);
                // Strips reach four sigma across and beyond the endpoints.
                // Twice the radius includes their rotated corners.
                let reach = [&source.lines, &source.polygons]
                    .into_iter()
                    .filter_map(|group| group.get(layer))
                    .map(|binders| 2.0 * max_radius(binders).max(1.0))
                    .fold(points, f32::max);
                let bounds = visible_bounds(mask, tile_id.to_unwrapped(), frame, reach);
                if bounds.is_empty() {
                    cached.meshes = None;
                    cached.masked = None;
                    continue;
                }
                if cached.masked.as_ref().is_none_or(|m| m.bounds != bounds) {
                    let mut bucket = source.masked(&bounds);
                    let mut geometry = BucketGeometry::default();
                    bucket.upload(&mut Upload::geometry(&mut geometry, res));
                    cached.masked = Some(Box::new(Masked { bounds, bucket, geometry }));
                    cached.meshes = None;
                }
            }
            let (bucket, geometry) = match &cached.masked {
                Some(masked) => (&masked.bucket, &masked.geometry),
                None => (render_data.bucket, render_data.geometry()),
            };
            let repaint = changes.paint && cached.meshes.is_some();
            if cached.meshes.is_none() {
                cached.meshes = self.meshes(res, values, base.projection_variant, render_data, bucket, geometry);
            }
            let Some(draws) = &mut cached.meshes else { continue };
            let source = render_data.bucket;
            if repaint {
                for (rows, group) in [
                    (&draws.point_rows, &source.paint_property_binders),
                    (&draws.line_rows, &source.lines),
                    (&draws.polygon_rows, &source.polygons),
                ] {
                    if let Some(rows) = rows
                        && let Some(binders) = group.get(&base.style.base().id)
                    {
                        rows.update(res, &binders.interleaved_vertex_buffer);
                    }
                }
            }
            let target_draw = Draw { depth: Depth::Off, ..Draw::DEFAULT };
            for draw in &mut draws.shapes {
                let shapes = &bucket.shapes[draw.index];
                let Some(binders) = source.shape_paint(shapes.shape).get(&base.style.base().id) else { continue };
                if split_density && matches!(shapes.shape, Shape::Fill) {
                    density_range = density_range.max(4.0 * max_weight(binders) * intensity);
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
                        max_sag_px,
                    );
                let range = usize::from(grid);
                target.push_ranges_at(&draw.mesh, range..range + 1, tile_id, &projection, target_draw, drawable);
            }
            let Some(draw) = &mut draws.points else { continue };
            let Some(binders) = source.paint_property_binders.get(&base.style.base().id) else {
                continue;
            };
            // Over terrain, the kernels stand on the frame's ground. They
            // don't hide behind it: their density adds up on the screen.
            let ground = frame.ground.as_deref();
            let centers = &bucket.centers;
            draw.stand(res, ground, tile_id.to_unwrapped(), "ground_height", centers);
            let (drawable, projection) = Self::tile_uniforms(&tile_id, binders, frame);
            // Convert the chord sag limit from target texels to logical pixels
            // using the target's actual scale.
            let use_grid = needs_globe_grid(
                projection.projection_transition,
                drawable.globe_extrude_scale,
                point_reach(binders),
                max_sag_px,
            );
            let projection_variant = base.projection_variant;
            let mesh = draw.mesh(use_grid, |heights_buffer| {
                let vertices = bucket_vertices(geometry, &bucket.vertices)?;
                let uniforms = binders.row_uniforms(evaluated.raw());
                let template = self.grid.get_or_insert_with(|| PointGridTemplate::new(res));
                let mut instances = vec![per_quad(VertexBinding::of::<HeatmapLayoutVertex>(&vertices))];
                if draws.point_rows.is_some() {
                    instances.push(per_quad(VertexBinding::of::<FeatureRowVertex>(&bucket_vertices(
                        geometry,
                        &bucket.features,
                    )?)));
                }
                if let Some(heights) = heights_buffer {
                    instances.push(per_quad(height_binding(heights, "ground_height")));
                }
                let program = if res.caps().binds_vertex_buffers() {
                    &programs::HEATMAP_GRID_BUFFER
                } else {
                    &programs::HEATMAP_GRID
                };
                let shader = res.shader_key(program, uniforms, projection_variant);
                let mesh = res.mesh(MeshDesc {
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
                });
                if let Some(rows) = &draws.point_rows {
                    rows.bind(res, &mesh, ROW_BUFFER, ROW_TEXTURE);
                }
                Some(mesh)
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
            extrude_scale: tile_id.pixels_to_tile_units(1.0, zoom),
            weight_t: binders.heatmap_weight.interpolation_factor(zoom),
            radius_t: binders.heatmap_radius.interpolation_factor(zoom),
            globe_extrude_scale: globe_extrude_scale(frame.view, &tile_id),
        };
        (drawable, projection)
    }

    /// The block that the tiles' draws into the target share, of a
    /// layer of the paint values `evaluated`.
    fn tile_props(evaluated: HeatmapPaint<'_>, density_range: f32) -> HeatmapEvaluatedPropsUBO {
        HeatmapEvaluatedPropsUBO {
            weight: *evaluated.heatmap_weight().uniform(),
            radius: evaluated.heatmap_radius().uniform().min(MAX_HEATMAP_RADIUS),
            intensity: evaluated.heatmap_intensity(),
            density_range,
        }
    }

    /// Apply the color ramp and fog to the accumulated heat.
    fn draw_texture(
        &mut self,
        cx: &mut PrepareCx<'_, '_, Self>,
        out: &mut Draws,
        density_range: f32,
        cubic_size: [f32; 2],
    ) {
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
        let shader = texture_shader(res, cx.values, variant);
        if let Some((_, draw)) = texture.as_mut().filter(|(drawn, _)| *drawn == shader) {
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
            let mesh = res.mesh(MeshDesc {
                shader: shader.clone(),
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
            *texture = Some((shader, mesh));
        }
        let Some((_, draw)) = texture.as_ref() else {
            return;
        };
        let lighting_mix = HeatmapPaint::new(&cx.values.evaluated.paint).heatmap_lighting_mix().clamp(0.0, 1.0);
        let view = cx.frame.view;
        let (globe_rays, globe_camera) = if lighting_mix > 0.0 && view.is_globe() {
            (
                globe_ray_matrix(view).as_mat4().to_cols_array(),
                view.globe_camera_position().as_vec3().extend(0.0).to_array(),
            )
        } else {
            Default::default()
        };
        let (inv_w_slope, inv_w_intercept) = if cx.frame.fog && ground_depth.is_none() {
            mln_engine::draw::projection::ground_inv_w(cx.frame)
        } else {
            Default::default()
        };
        let props = HeatmapTexturePropsUBO {
            globe_rays,
            globe_camera,
            opacity: HeatmapPaint::new(&cx.values.evaluated.paint).heatmap_opacity(),
            inv_w_slope,
            inv_w_intercept,
            density_range,
            lighting_mix,
            cubic_size,
        };
        out.main().push(draw, Draw::DEFAULT, ()).block(&props);
    }
}

#[cfg(test)]
mod tests {
    use super::{
        MIN_TARGET_SCALE, POINT_LINE_TEXELS_PER_SIGMA, POLYGON_TEXELS_PER_SIGMA, TargetScale, pitch_foreshortening,
    };

    fn point_desired(radius: f32) -> f32 {
        POINT_LINE_TEXELS_PER_SIGMA / (radius.max(1.0) / 3.0)
    }

    fn polygon_desired(radius: f32) -> f32 {
        POLYGON_TEXELS_PER_SIGMA / (radius.max(1.0) / 3.0)
    }

    #[test]
    fn target_scale_quantizes_and_clamps_across_radii_and_pixel_ratios() {
        let scale = |radius, max_scale| TargetScale::default().update(Some(point_desired(radius)), 1.0, max_scale);
        let poly_scale =
            |radius, max_scale| TargetScale::default().update(Some(polygon_desired(radius)), 1.0, max_scale);

        // Small radius scales up to full device resolution at both DPR 1 and DPR 3.
        assert_eq!(scale(1.0, 1.0), 1.0);
        assert_eq!(scale(1.0, 2.0), 2.0);
        assert_eq!(scale(2.0, 3.0), 3.0);
        assert_eq!(scale(3.0, 3.0), 2.0);

        // Medium point/line radii pick the same logical scale regardless of DPR.
        assert_eq!(scale(6.0, 1.0), 1.0);
        assert_eq!(scale(6.0, 3.0), 1.0);
        assert_eq!(scale(12.0, 1.0), 0.5);
        assert_eq!(scale(12.0, 3.0), 0.5);

        // Polygon edges integrate the Gaussian, so they need 1.0 texel/sigma:
        // r=1 at DPR 2 still hits full device resolution, r=6 stays at half-res,
        // and r=12..24+ coarsen to quarter and eighth resolution.
        assert_eq!(poly_scale(1.0, 2.0), 2.0);
        assert_eq!(poly_scale(6.0, 3.0), 0.5);
        assert_eq!(poly_scale(12.0, 3.0), 0.25);
        assert_eq!(poly_scale(24.0, 3.0), MIN_TARGET_SCALE);

        // Large point/line radii coarsen down to quarter and eighth resolution.
        assert_eq!(scale(20.0, 1.0), 0.25);
        assert_eq!(scale(30.0, 1.0), 0.25);
        assert_eq!(scale(30.0, 3.0), 0.25);
        assert_eq!(scale(40.0, 1.0), MIN_TARGET_SCALE);
        assert_eq!(scale(120.0, 3.0), MIN_TARGET_SCALE);
    }

    #[test]
    fn target_scale_hysteresis_avoids_oscillation_around_step_boundaries() {
        // Boundary between 0.5 and 1.0 sits at desired = 0.5 (point radius = 9.0).
        let mut state = TargetScale::default();
        assert_eq!(state.update(Some(point_desired(10.0)), 1.0, 1.0), 0.5);

        // Shrinking radius slightly past 9.0 stays at 0.5 inside the hysteresis band
        // (desired = 4.5 / 8.0 = 0.5625 <= 0.5 * 1.15 = 0.575).
        assert_eq!(state.update(Some(point_desired(8.0)), 1.0, 1.0), 0.5);

        // Past the upper hysteresis threshold (desired = 4.5 / 7.5 = 0.6 > 0.575), it snaps up to 1.0.
        assert_eq!(state.update(Some(point_desired(7.5)), 1.0, 1.0), 1.0);

        // Growing radius back past 9.0 stays at 1.0 inside the downward band
        // (desired = 4.5 / 10.0 = 0.45 >= 1.0 / (2.0 * 1.15) = 0.4348).
        assert_eq!(state.update(Some(point_desired(10.0)), 1.0, 1.0), 1.0);

        // Past the downward hysteresis threshold (desired = 4.5 / 10.5 = 0.4286 < 0.4348), it snaps down to 0.5.
        assert_eq!(state.update(Some(point_desired(10.5)), 1.0, 1.0), 0.5);
    }

    #[test]
    fn target_scale_hysteresis_works_at_non_power_of_two_max_scale() {
        let mut state = TargetScale::default();
        assert_eq!(state.update(Some(point_desired(2.0)), 1.0, 3.0), 3.0);

        // Desired drops to 1.5 (above 3.0 / (2.0 * 1.15) ≈ 1.304): stays at 3.0.
        assert_eq!(state.update(Some(point_desired(3.0)), 1.0, 3.0), 3.0);

        // Desired drops to 1.125 (< 1.304): coarsens to 2.0.
        assert_eq!(state.update(Some(point_desired(4.0)), 1.0, 3.0), 2.0);

        // Desired rises to 2.25 (<= 2.0 * 1.15 = 2.30): stays at 2.0.
        assert_eq!(state.update(Some(point_desired(2.0)), 1.0, 3.0), 2.0);

        // Desired rises to 2.5 (> 2.30): snaps back up to 3.0.
        assert_eq!(state.update(Some(point_desired(1.8)), 1.0, 3.0), 3.0);
    }

    #[test]
    fn target_scale_preserves_scale_when_empty_and_clamps_on_max_scale_change() {
        let mut state = TargetScale::default();
        // First empty frame falls back to default radius (30 -> 0.25).
        assert_eq!(state.update(None, 1.0, 2.0), 0.25);

        // Once sized for small radius, panning over empty space keeps the current scale.
        assert_eq!(state.update(Some(point_desired(2.0)), 1.0, 2.0), 2.0);
        assert_eq!(state.update(None, 1.0, 2.0), 2.0);

        // Moving to a lower-DPR display (or tighter max_texture_size) clamps immediately.
        assert_eq!(state.update(None, 1.0, 1.0), 1.0);
        assert_eq!(state.update(Some(point_desired(2.0)), 1.0, 0.5), 0.5);
    }

    #[test]
    fn pitch_foreshortening_compresses_distant_kernels_and_saturates_at_horizon() {
        let fov = (36.869_897_6_f64).to_radians();
        assert_eq!(pitch_foreshortening(0.0, fov), 1.0);

        let p30 = pitch_foreshortening(30.0_f64.to_radians(), fov);
        let p60 = pitch_foreshortening(60.0_f64.to_radians(), fov);
        let p75 = pitch_foreshortening(75.0_f64.to_radians(), fov);
        assert!(p30 < 1.0 && p30 > p60);
        assert!(p60 > p75 && p75 > 0.0);

        // At extreme pitch where pitch + fov / 4 >= 90 deg, foreshortening hits 0
        // and TargetScale snaps up to full device resolution.
        assert_eq!(pitch_foreshortening(85.0_f64.to_radians(), fov), 0.0);
        assert_eq!(TargetScale::default().update(Some(point_desired(80.0)), 0.0, 2.0), 2.0);
    }
}
