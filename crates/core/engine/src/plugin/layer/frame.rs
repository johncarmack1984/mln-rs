//! Plugin evaluate, view, frame, tile, update, and prepare context adapters.

use std::any::Any;
use std::borrow::Cow;
use std::cell::Cell;
use std::sync::Arc;
use std::time::Duration;

use glam::Vec2 as GlamVec2;
use mln_plugin::backend::{
    DrawGroupBackend, DrawsBackend, EvaluateCxBackend, FrameBackend, PaintResourcesBackend, PrepareCxMutBackend,
    PrepareCxReadBackend, TileBackend, TileGeometryBackend, UpdateCxMutBackend, UpdateCxReadBackend, ViewBackend,
};
use mln_plugin::{
    Alignment, AmbientLight, CollisionShape, CollisionShapeKind, Color as PluginColor, Composite as PluginComposite,
    DrawGroup, DrawOptions, DrawRange as PluginDrawRange, Error as PluginError, EvaluatedLayer, FrameInfo,
    GroundFrame as PluginGroundFrame, IndexBuffer as PluginIndexBuffer, IndexStreamId, LatLng as PluginLatLng,
    LendAt as PluginLendAt, LightAnchor, LightInfo, LoadedResource, Mesh as PluginMesh,
    PaintAttributes as PluginPaintAttributes, PlacementItemState, ProjectedPoint, ProjectionUbo, RasterTileInfo,
    RenderPass, RenderPasses, ResourceId, Resources as PluginResources, Result as PluginResult,
    ShadowFrameReceiver as PluginShadowFrameReceiver, ShadowParams as PluginShadowParams,
    ShadowTileReceiver as PluginShadowTileReceiver, SharedTargetInfo, Status, StyleImageInfo, Target as PluginTarget,
    Texture as PluginTexture, Tile, TileChanges, TileGeometry, TileId, TileMatrix as PluginTileMatrix,
    TileTransform as PluginTileTransform, Vec2 as PluginVec2, VertexBuffer as PluginVertexBuffer, VertexStreamId,
    View as PluginView, ViewInfo,
};
use mln_style::PropertyEvaluationParameters;
use mln_style::geo::WrapMode;
use mln_style::geometry::Point;
use mln_style::time::Instant;
use mln_style::types::LightAnchorType;

use super::convert::{
    EngineArcEvaluatedLayer, EngineIndexBuffer, EnginePaintAttributes, EngineRefEvaluatedLayer, EngineTexture,
    EngineVertexBuffer, downcast_mesh, downcast_program, downcast_target, downcast_vertex_buffer, from_channel_type,
    from_color, from_draw_range, from_lat_lng, from_overscaled_tile_id, from_passes, from_projection_ubo,
    instant_to_ns, overscaled_tile_id, to_draw_options, to_ground_frame, to_lat_lng, to_layer_blend, to_pass,
    to_projection_ubo, to_translate_anchor, unwrapped_tile_id,
};
use super::resources::{EngineLoadedResource, EnginePaintResources, EngineResources};
use crate::camera::{TileProjector, View};
use crate::draw::Composite;
use crate::draw::draws::{Draws, Group, LayerFrame};
use crate::draw::projection::{
    TileMatrix, TileTransform, camera_relative_projection, globe_extrude_scale, tile_projection_ubo_with_depth,
};
use crate::image::image_store::{ImageDependencies, ImageStore, ImageType};
use crate::layer::bucket_geometry::{bucket_indexes, bucket_vertices};
use crate::layer::dynamic::{DynamicBucket, DynamicFrameTile, DynamicTileData, DynamicUpdateCx, PaintVertexCache};
use crate::layer::layer_drawing::TileMap;
use crate::layer::layer_resource::PaintResources;
use crate::layer::render_layer::Evaluation;
use crate::placement::{Shape, TestedShape};
use crate::plugin::program::resolve_uniform_block;
use crate::render::events::Repaint;
use crate::render::shared_targets::SharedTargets;
use crate::render::tile::RenderTile;
use crate::tile::OverscaledTileID;

// Evaluate, View, Frame, Tile, and Geometry backends

pub(super) struct EngineEvaluateCx<'a> {
    pub(super) evaluated: EngineRefEvaluatedLayer<'a>,
    pub(super) parameters: &'a PropertyEvaluationParameters,
    pub(super) time_point: Option<Instant>,
}

impl EvaluateCxBackend for EngineEvaluateCx<'_> {
    fn evaluated(&self) -> EvaluatedLayer<'_> {
        EvaluatedLayer::from_backend(&self.evaluated)
    }

    fn time_point_ns(&self) -> Option<i64> {
        self.time_point.map(instant_to_ns)
    }

    fn eval_expr_f32(&self, expr: &mln_plugin::CompiledExpr<f32>, fallback: f32) -> f32 {
        crate::plugin::extension::eval_compiled_f32(expr, self.parameters, fallback)
    }

    fn eval_expr_color(&self, expr: &mln_plugin::CompiledExpr<PluginColor>, fallback: PluginColor) -> PluginColor {
        crate::plugin::extension::eval_compiled_color(expr, self.parameters, fallback)
    }

    fn eval_expr_vec2(&self, expr: &mln_plugin::CompiledExpr<PluginVec2>, fallback: PluginVec2) -> PluginVec2 {
        crate::plugin::extension::eval_compiled_vec2(expr, self.parameters, fallback)
    }
}

pub(super) struct EngineView<'a> {
    pub(super) inner: &'a View,
}

impl ViewBackend for EngineView<'_> {
    fn info(&self) -> ViewInfo {
        let v = self.inner;
        let size = v.size();
        ViewInfo {
            width: size.width,
            height: size.height,
            zoom: v.zoom(),
            integer_zoom: v.integer_zoom(),
            angle_rad: -v.bearing_rad(),
            pitch_rad: v.pitch(),
            camera_to_center_distance: v.camera_to_center_distance(),
            is_globe: v.is_globe(),
            world_wraps: v.world().wraps(),
            center: from_lat_lng(v.center(WrapMode::Unwrapped)),
            roll_rad: v.roll(),
            fov_rad: v.fov(),
        }
    }

    fn eye_world(&self) -> [f64; 3] {
        self.inner.eye_position().to_array()
    }

    fn world_from_lat_lng(&self, lat_lng: PluginLatLng) -> PluginResult<(f64, f64)> {
        let ll = to_lat_lng(lat_lng)?;
        let p = self.inner.world().world_from_lat_lng(&ll);
        Ok((p.x, p.y))
    }

    fn lat_lng_near_center(&self, lat_lng: PluginLatLng) -> PluginResult<PluginLatLng> {
        let ll = to_lat_lng(lat_lng)?;
        Ok(from_lat_lng(self.inner.lat_lng_near_center(&ll)))
    }

    fn ground_meters_per_world_unit_at(&self, lat_lng: PluginLatLng) -> f64 {
        let Ok(ll) = to_lat_lng(lat_lng) else {
            return 0.0;
        };
        self.inner.ground_meters_per_world_unit_at(&ll)
    }

    fn world_copies(&self) -> PluginResult<Vec<i16>> {
        // The copies the view shows: a plugin adds its own for what it draws
        // past them.
        Ok(crate::tile_store::tile_cover::visible_world_copies(self.inner).into_vec())
    }

    fn project_tile_point(&self, tile_id: TileId, x: f64, y: f64, elevation_m: f64) -> PluginResult<ProjectedPoint> {
        let tile = unwrapped_tile_id(tile_id)?;
        let projected = TileProjector::new(self.inner, &tile).project_as_drawn(&Point::new(x, y), elevation_m);
        Ok(ProjectedPoint {
            clip_x: projected.point.x,
            clip_y: projected.point.y,
            signed_distance_from_camera: projected.signed_distance_from_camera,
            occluded: projected.occluded,
        })
    }

    fn map_aligned_scale_at(&self, tile_id: TileId, x: f64, y: f64) -> f64 {
        let Ok(tile) = unwrapped_tile_id(tile_id) else {
            return 1.0;
        };
        TileProjector::new(self.inner, &tile).map_aligned_scale_at(&Point::new(x, y))
    }

    fn globe_extrude_scale(&self, tile_id: TileId) -> f32 {
        let Ok(tile) = unwrapped_tile_id(tile_id) else {
            return 0.0;
        };
        globe_extrude_scale(self.inner, &tile)
    }

    fn tile_unit_translation(
        &self,
        tile_id: TileId,
        translate: PluginVec2,
        anchor: Alignment,
    ) -> PluginResult<PluginVec2> {
        let tile = unwrapped_tile_id(tile_id)?;
        let [tx, ty] = RenderTile::tile_unit_translation(
            &tile,
            [translate.x, translate.y],
            to_translate_anchor(anchor),
            self.inner,
        );
        Ok(PluginVec2::new(tx, ty))
    }

    fn tile_ground_frame(&self, tile_id: TileId, x: f64, y: f64) -> PluginResult<Option<PluginGroundFrame>> {
        let tile = unwrapped_tile_id(tile_id)?;
        Ok(self.inner.world().tile_ground_frame(&tile.canonical, [x, y]).and_then(to_ground_frame))
    }

    fn height_meters_per_world_unit(&self) -> f64 {
        let center = self.inner.center(WrapMode::Unwrapped);
        self.inner.world().height_meters_per_world_unit(&center)
    }
}

pub(crate) fn with_view<R>(view: &View, f: impl FnOnce(PluginView<'_>) -> R) -> R {
    let backend = EngineView { inner: view };
    f(PluginView::from_backend(&backend))
}

pub(super) struct EngineFrame<'a, 'f> {
    pub(super) inner: &'a LayerFrame<'f>,
    pub(super) view: EngineView<'f>,
}

impl<'a, 'f> EngineFrame<'a, 'f> {
    pub(super) fn new(inner: &'a LayerFrame<'f>) -> Self {
        Self { inner, view: EngineView { inner: inner.view } }
    }
}

impl FrameBackend for EngineFrame<'_, '_> {
    fn info(&self) -> FrameInfo {
        let f = self.inner;
        let size = f.size();
        FrameInfo {
            width: size.width,
            height: size.height,
            pixel_ratio: f.pixel_ratio(),
            pixel_scale: f.pixel_scale(),
            pixels_to_gl_units: f.pixels_to_gl_units,
            camera_moving: f.camera_moving,
            terrain: f.terrain,
            composites_with_frame_depth: f.composites_with_frame_depth,
            drape_lit: f.drape_lit(),
            has_ground: f.ground.is_some(),
            time_point_ns: f.time_point().map(instant_to_ns),
            placement_fade: f.placement_fade,
        }
    }

    fn view(&self) -> PluginView<'_> {
        PluginView::from_backend(&self.view)
    }

    fn light(&self) -> LightInfo {
        let light = self.inner.light;
        let (anchor, position) = match *light.anchor.uniform() {
            LightAnchorType::Map => (LightAnchor::Map, light.position.uniform().cartesian()),
            LightAnchorType::Viewport => (LightAnchor::Viewport, light.position.uniform().cartesian()),
            LightAnchorType::Planet => {
                (LightAnchor::Map, crate::render::shadow::light_position(light, self.inner.view))
            }
        };
        LightInfo {
            anchor,
            position,
            color: from_color(*light.color.uniform()),
            intensity: *light.intensity.uniform(),
            ambient: light.ambient().map(|(color, intensity)| AmbientLight { color: from_color(color), intensity }),
        }
    }

    fn tile_projection(&self, tile_id: TileId, transform: PluginTileTransform) -> PluginResult<ProjectionUbo> {
        let tile = unwrapped_tile_id(tile_id)?;
        let tf = to_tile_transform(transform);
        let ubo = tile_projection_ubo_with_depth(
            &tile,
            self.inner,
            tf,
            transform.volume_depth,
            f64::from(transform.depth_setback),
        );
        Ok(from_projection_ubo(ubo))
    }

    fn camera_relative_projection(&self, origin_world: [f64; 3], volume_depth: bool) -> [f32; 16] {
        camera_relative_projection(self.inner, origin_world, volume_depth)
    }

    fn ground_height(&self, tile_id: TileId, x: f32, y: f32) -> f32 {
        let Some(ground) = self.inner.ground.as_deref() else {
            return 0.0;
        };
        let Ok(tile) = unwrapped_tile_id(tile_id) else {
            return 0.0;
        };
        ground.tile(tile).height(GlamVec2::new(x, y))
    }

    fn ground_depth_texture(&self) -> Option<PluginTexture> {
        let tex = self.inner.ground.as_deref().and_then(|g| g.depth()).cloned()?;
        Some(PluginTexture::from_handle(Box::new(EngineTexture { inner: tex })))
    }

    fn shadow_frame(&self) -> Option<(PluginShadowParams, PluginShadowFrameReceiver)> {
        let shadow = self.inner.shadow.as_deref()?;
        let params = shadow.params();
        let frame_rx = shadow.frame_receiver();
        Some((
            PluginShadowParams {
                intensity: params.intensity,
                ground_darkening: params.ground_darkening,
                depth_bias: params.depth_bias,
                penumbra: params.penumbra,
                texel_size: params.texel_size,
            },
            PluginShadowFrameReceiver { flat_z: frame_rx.flat_z, globe_rows: frame_rx.globe_rows },
        ))
    }

    fn shadow_map_texture(&self) -> PluginResult<PluginTexture> {
        let shadow = self
            .inner
            .shadow
            .as_deref()
            .ok_or_else(|| PluginError::invalid_state("shadows are not active for this frame"))?;
        Ok(PluginTexture::from_handle(Box::new(EngineTexture { inner: shadow.map().clone() })))
    }

    fn shadow_caster_projection(&self, tile_id: TileId, transform: PluginTileTransform) -> PluginResult<ProjectionUbo> {
        let shadow = self
            .inner
            .shadow
            .as_deref()
            .ok_or_else(|| PluginError::invalid_state("shadows are not active for this frame"))?;
        let tile = unwrapped_tile_id(tile_id)?;
        Ok(from_projection_ubo(shadow.caster_projection(&tile, to_tile_transform(transform))))
    }

    fn shadow_tile_receiver(
        &self,
        tile_id: TileId,
        transform: PluginTileTransform,
    ) -> PluginResult<PluginShadowTileReceiver> {
        let shadow = self
            .inner
            .shadow
            .as_deref()
            .ok_or_else(|| PluginError::invalid_state("shadows are not active for this frame"))?;
        let tile = unwrapped_tile_id(tile_id)?;
        let rx = shadow.tile_receiver(&tile, to_tile_transform(transform));
        Ok(PluginShadowTileReceiver { flat: rx.flat, globe: rx.globe })
    }

    fn collision_shape_count(&self) -> usize {
        self.inner.collision_shapes.len()
    }

    fn collision_shape(&self, index: usize) -> Option<CollisionShape> {
        self.inner.collision_shapes.get(index).map(|&tested| from_tested_shape(tested))
    }

    fn ground_token(&self) -> Option<Box<dyn Any>> {
        self.inner.ground.clone().map(|g| -> Box<dyn Any> { Box::new(g) })
    }
}

fn to_tile_transform(transform: PluginTileTransform) -> TileTransform {
    let matrix = match transform.matrix {
        PluginTileMatrix::Main => TileMatrix::Main,
        PluginTileMatrix::NearClipped => TileMatrix::NearClipped,
        PluginTileMatrix::PixelAligned => TileMatrix::PixelAligned,
    };
    TileTransform { translate: transform.translate, anchor: to_translate_anchor(transform.translate_anchor), matrix }
}

/// `tested` as a plugin reads it.
pub(super) fn from_tested_shape(tested: TestedShape) -> CollisionShape {
    let kind = match tested.shape {
        Shape::Box(aabb) => CollisionShapeKind::Box {
            min: PluginVec2::new(aabb.min.x, aabb.min.y),
            max: PluginVec2::new(aabb.max.x, aabb.max.y),
        },
        Shape::Circle { center, radius } => {
            CollisionShapeKind::Circle { center: PluginVec2::new(center.x, center.y), radius }
        }
    };
    CollisionShape { kind, placed: tested.placed }
}

pub(super) struct EngineTileGeometry<'a> {
    pub(super) inner: &'a DynamicBucket,
}

impl TileGeometryBackend for EngineTileGeometry<'_> {
    fn vertex_stream_count(&self) -> usize {
        self.inner.vertices.len()
    }

    fn vertex_count(&self, stream: VertexStreamId) -> usize {
        self.inner.vertices.get(stream.index() as usize).map_or(0, |s| s.vertex_count)
    }

    fn vertex_stride(&self, stream: VertexStreamId) -> u32 {
        self.inner.vertices.get(stream.index() as usize).map_or(0, |s| s.stride)
    }

    fn index_stream_count(&self) -> usize {
        self.inner.indexes.len()
    }

    fn index_count(&self, stream: IndexStreamId) -> usize {
        self.inner.indexes.get(stream.index() as usize).map_or(0, crate::layer::bucket_geometry::GeometryVec::len)
    }

    fn draw_ranges(&self) -> Cow<'_, [PluginDrawRange]> {
        Cow::Owned(self.inner.ranges.iter().copied().map(from_draw_range).collect())
    }

    fn metadata(&self) -> &[u8] {
        &self.inner.metadata
    }

    fn max_elevation(&self) -> f32 {
        self.inner.max_elevation
    }

    fn binder_interpolation_factor(&self, layer_id: &str, paint_slot: u32, zoom: f32) -> f32 {
        let Ok(slot) = u16::try_from(paint_slot) else {
            return 0.0;
        };
        self.inner.binders.get(layer_id).map_or(0.0, |b| b.interpolation_factor(slot, zoom))
    }

    fn binder_map_interpolation_factor(&self, layer_id: &str, paint_slot: u32, key: &str, zoom: f32) -> f32 {
        let Ok(slot) = u16::try_from(paint_slot) else {
            return 0.0;
        };
        self.inner.binders.get(layer_id).map_or(0.0, |b| b.map_interpolation_factor(slot, key, zoom))
    }

    fn binder_statistics_max_f32(&self, layer_id: &str, paint_slot: u32) -> Option<f32> {
        let slot = u16::try_from(paint_slot).ok()?;
        let binder = self.inner.binders.get(layer_id)?;
        binder.statistics_max_f32(slot)
    }
}

pub(super) struct EngineTile<'a> {
    pub(super) inner: DynamicFrameTile<'a>,
    pub(super) bucket: Option<EngineTileGeometry<'a>>,
    paint_vertices: PaintVertexCache,
}

impl<'a> EngineTile<'a> {
    pub(super) fn new(inner: DynamicFrameTile<'a>) -> Self {
        let bucket = match inner.data() {
            DynamicTileData::Geometry { bucket, .. } => Some(EngineTileGeometry { inner: bucket }),
            _ => None,
        };
        Self { inner, bucket, paint_vertices: PaintVertexCache::default() }
    }
}

impl TileBackend for EngineTile<'_> {
    fn id(&self) -> TileId {
        from_overscaled_tile_id(self.inner.id())
    }

    fn draw_id(&self) -> TileId {
        from_overscaled_tile_id(self.inner.draw_id())
    }

    fn shadow_only(&self) -> bool {
        self.inner.shadow_only()
    }

    fn render_passes(&self) -> RenderPasses {
        from_passes(self.inner.render_passes())
    }

    fn has_data_for_pass(&self, pass: RenderPass) -> bool {
        self.inner.has_data_for_pass(to_pass(pass))
    }

    fn geometry(&self) -> Option<TileGeometry<'_>> {
        self.bucket.as_ref().map(|b| TileGeometry::from_backend(b))
    }

    fn geometry_vertices(&self, stream: VertexStreamId) -> Option<PluginVertexBuffer> {
        let DynamicTileData::Geometry { bucket, geometry, .. } = self.inner.data() else {
            return None;
        };
        let stream = bucket.vertices.get(stream.index() as usize)?;
        let buf = bucket_vertices(geometry, &stream.bytes)?;
        Some(PluginVertexBuffer::from_handle(Box::new(EngineVertexBuffer { inner: buf })))
    }

    fn geometry_indexes(&self, stream: IndexStreamId) -> Option<PluginIndexBuffer> {
        let DynamicTileData::Geometry { bucket, geometry, .. } = self.inner.data() else {
            return None;
        };
        let indexes = bucket.indexes.get(stream.index() as usize)?;
        let buf = bucket_indexes(geometry, indexes)?;
        Some(PluginIndexBuffer::from_handle(Box::new(EngineIndexBuffer { inner: buf })))
    }

    fn paint_attributes(
        &self,
        res: &mut PluginResources<'_>,
        evaluated: EvaluatedLayer<'_>,
    ) -> Option<PluginPaintAttributes> {
        self.paint_attributes_with_keys(res, evaluated, &[])
    }

    fn paint_attributes_with_keys(
        &self,
        res: &mut PluginResources<'_>,
        evaluated: EvaluatedLayer<'_>,
        keys: &[(u32, &str)],
    ) -> Option<PluginPaintAttributes> {
        let DynamicTileData::Geometry { bucket, geometry, .. } = self.inner.data() else {
            return None;
        };
        let eval = evaluated.backend().as_any()?.downcast_ref::<EngineArcEvaluatedLayer>()?;
        let binders = bucket.binders.get(&eval.inner.style.id)?;
        let paint = binders.paint_with_keys(
            eval.inner.style.dynamic_type(),
            &eval.inner.paint,
            keys,
            |buffer, depends_on_feature_state| {
                self.paint_vertices.resolve(geometry, buffer, depends_on_feature_state, |data, count, stride| {
                    let vb = res.create_vertices(data, count, stride).ok()?;
                    downcast_vertex_buffer(&vb).ok().cloned()
                })
            },
        );
        Some(PluginPaintAttributes::from_handle(Box::new(EnginePaintAttributes { inner: paint })))
    }

    fn raster_info(&self) -> Option<RasterTileInfo<'_>> {
        let DynamicTileData::Raster(raster) = self.inner.data() else {
            return None;
        };
        // A plugin layer's source decodes its tiles to texels
        // (`SourceInfo::raster_pixels`).
        let img = raster.pixels()?;
        let image_id = {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            raster.id().hash(&mut h);
            h.finish()
        };
        Some(RasterTileInfo { image_id, width: img.size.width, height: img.size.height, pixels: &img.data })
    }

    fn resource(&self, index: usize) -> Option<LoadedResource> {
        let DynamicTileData::Geometry { bucket, .. } = self.inner.data() else {
            return None;
        };
        let resource = bucket.held.get(index)?;
        let (id, inner) = resource.loaded()?;
        Some(LoadedResource::from_handle(Box::new(EngineLoadedResource {
            id: ResourceId(id),
            inner,
            resource: Arc::downgrade(resource),
        })))
    }

    fn placement_version(&self) -> u64 {
        self.inner.placement_version()
    }

    fn placement_states(&self) -> Cow<'_, [PlacementItemState]> {
        let states = self.inner.placement_states();
        if states.is_empty() {
            Cow::Borrowed(&[])
        } else {
            Cow::Owned(states.iter().map(|s| PlacementItemState { opacity: s.opacity, placed: s.placed }).collect())
        }
    }
}

// Update, Resources, Prepare, and Draws backends

pub(super) struct EngineUpdateCxRo<'t> {
    pub(super) evaluated: EngineArcEvaluatedLayer,
    pub(super) source_max_zoom: Option<u8>,
    pub(super) tiles: Vec<EngineTile<'t>>,
}

impl UpdateCxReadBackend for EngineUpdateCxRo<'_> {
    fn evaluated(&self) -> EvaluatedLayer<'_> {
        EvaluatedLayer::from_backend(&self.evaluated)
    }

    fn source_max_zoom(&self) -> Option<u8> {
        self.source_max_zoom
    }

    fn tile_count(&self) -> usize {
        self.tiles.len()
    }

    fn tile(&self, index: usize) -> Option<Tile<'_>> {
        self.tiles.get(index).map(|t| Tile::from_backend(t))
    }
}

pub(super) struct EngineUpdateCxRw<'r, 'a, 'p> {
    pub(super) cx: &'r mut DynamicUpdateCx<'a, 'p>,
}

impl UpdateCxMutBackend for EngineUpdateCxRw<'_, '_, '_> {
    fn pick_tiles(&mut self, tiles: &[TileId]) -> PluginResult<()> {
        let parsed: PluginResult<Vec<OverscaledTileID>> = tiles.iter().copied().map(overscaled_tile_id).collect();
        self.cx.pick_tiles(parsed?);
        Ok(())
    }

    fn set_elevation_bounds(&mut self, min_elevation: f32, max_elevation: f32) -> PluginResult<()> {
        self.cx.set_elevation_bounds(min_elevation, max_elevation);
        Ok(())
    }
}

pub(super) struct EnginePrepareCxRo<'a, 't> {
    pub(super) tiles: Vec<EngineTile<'t>>,
    pub(super) picked: &'a [OverscaledTileID],
    pub(super) destination: SharedTargetInfo,
    pub(super) paint_resources: &'a PaintResources,
    pub(super) images: &'a ImageStore,
    pub(super) style_image_version: u64,
    pub(super) looked_up: Cell<Vec<String>>,
}

impl EnginePrepareCxRo<'_, '_> {
    fn record_lookup(&self, name: &str) {
        if self.images.owns_sprite(name) {
            let mut names = self.looked_up.take();
            names.push(name.to_owned());
            self.looked_up.set(names);
        }
    }
}

impl PaintResourcesBackend for EnginePrepareCxRo<'_, '_> {
    fn paint_resource(&self, paint_slot: u32) -> Option<LoadedResource> {
        EnginePaintResources(self.paint_resources).paint_resource(paint_slot)
    }
}

impl PrepareCxReadBackend for EnginePrepareCxRo<'_, '_> {
    fn tile_count(&self) -> usize {
        self.tiles.len()
    }

    fn tile(&self, index: usize) -> Option<Tile<'_>> {
        self.tiles.get(index).map(|t| Tile::from_backend(t))
    }

    fn picked_tiles(&self) -> Vec<TileId> {
        self.picked.iter().copied().map(from_overscaled_tile_id).collect()
    }

    fn destination_info(&self) -> SharedTargetInfo {
        self.destination
    }

    fn style_image_version(&self) -> u64 {
        self.style_image_version
    }

    fn style_image_info(&self, name: &str) -> Option<StyleImageInfo> {
        self.record_lookup(name);
        let img = self.images.image(name)?;
        Some(StyleImageInfo {
            width: img.size().width,
            height: img.size().height,
            pixel_ratio: img.pixel_ratio,
            sdf: img.sdf,
        })
    }

    fn style_image_pixels(&self, name: &str) -> Option<&[u8]> {
        self.record_lookup(name);
        self.images.image(name)?.pixels().map(|pixels| pixels.data.as_slice())
    }
}

pub(super) struct EnginePrepareCxRw<'r, 'a> {
    pub(super) images: &'r ImageStore,
    pub(super) layer_id: &'r str,
    pub(super) tiles: &'r mut TileMap<Box<dyn Any>>,
    pub(super) res: EngineResources<'r, 'a>,
    pub(super) targets: Option<&'r mut SharedTargets>,
    pub(super) evaluation: &'r mut Evaluation,
    pub(super) image_dependencies: &'r mut ImageDependencies,
    pub(super) time_point: Option<Instant>,
}

impl PrepareCxMutBackend for EnginePrepareCxRw<'_, '_> {
    fn resources(&mut self) -> PluginResources<'_> {
        PluginResources::from_backend(&mut self.res)
    }

    fn tile_resources_mut(&mut self, tile_id: TileId) -> PluginResult<Option<&mut dyn Any>> {
        Ok(overscaled_tile_id(tile_id).ok().and_then(|id| self.tiles.get_mut(&id)).map(Box::as_mut))
    }

    fn tile_resources_and_allocator(
        &mut self,
        tile_id: TileId,
    ) -> PluginResult<(Option<&mut dyn Any>, PluginResources<'_>)> {
        let tile = overscaled_tile_id(tile_id).ok().and_then(|id| self.tiles.get_mut(&id)).map(Box::as_mut);
        Ok((tile, PluginResources::from_backend(&mut self.res)))
    }

    fn take_tile_changes(&mut self, tile_id: TileId) -> TileChanges {
        let Ok(id) = overscaled_tile_id(tile_id) else {
            return TileChanges::default();
        };
        let Some(mut entry) = self.tiles.entry(&id) else {
            return TileChanges::default();
        };
        let c = entry.take_changes();
        let mut changes = TileChanges::NONE;
        if c.paint {
            changes |= TileChanges::PAINT;
        }
        if c.opacity {
            changes |= TileChanges::OPACITY;
        }
        if c.dynamic {
            changes |= TileChanges::DYNAMIC;
        }
        if c.sort {
            changes |= TileChanges::SORT;
        }
        changes
    }

    fn style_image_texture(&mut self, name: &str) -> Option<PluginTexture> {
        if self.images.owns_sprite(name) {
            self.image_dependencies
                .entry(name.to_owned())
                .and_modify(|want| want.merge(ImageType::Icon.into()))
                .or_insert(ImageType::Icon.into());
        }
        let inner = self.res.inner.context.style_image_texture(self.res.inner.gpu, self.images, name)?;
        Some(PluginTexture::from_handle(Box::new(EngineTexture { inner })))
    }

    fn read_shared_target(&mut self, name: &str) -> Option<PluginTexture> {
        let tex = self.targets.as_deref_mut()?.read(self.layer_id, name)?;
        Some(PluginTexture::from_handle(Box::new(EngineTexture { inner: tex })))
    }

    fn shared_target_info(&self, name: &str) -> Option<SharedTargetInfo> {
        let (size, kind) = self.targets.as_deref()?.info(name)?;
        Some(SharedTargetInfo { width: size.width, height: size.height, channel_type: from_channel_type(kind) })
    }

    fn request_repaint(&mut self) {
        self.evaluation.repaint = Repaint::Now;
    }

    fn request_repaint_after_ns(&mut self, delay_ns: u64) {
        if delay_ns == 0 {
            self.evaluation.repaint = Repaint::Now;
            return;
        }
        let Some(now) = self.time_point else {
            return;
        };
        let Some(at) = now.checked_add(Duration::from_nanos(delay_ns)) else {
            return;
        };
        self.evaluation.repaint = self.evaluation.repaint.merge(Repaint::At(at));
    }
}

pub(super) struct InvalidTargetGroup;

impl DrawGroupBackend for InvalidTargetGroup {
    fn push(&mut self, _mesh: &PluginMesh, _options: DrawOptions, _blocks: &[&[u8]]) -> PluginResult<()> {
        Err(PluginError::invalid_argument("target was not created by the mln_engine host"))
    }

    fn push_at(
        &mut self,
        _mesh: &PluginMesh,
        _tile_id: TileId,
        _projection: &ProjectionUbo,
        _options: DrawOptions,
        _blocks: &[&[u8]],
    ) -> PluginResult<()> {
        Err(PluginError::invalid_argument("target was not created by the mln_engine host"))
    }

    fn set_block(&mut self, _program: &mln_plugin::Program, _buffer_name: &str, _bytes: &[u8]) -> PluginResult<()> {
        Err(PluginError::invalid_argument("target was not created by the mln_engine host"))
    }

    fn set_composite(&mut self, _composite: PluginComposite) -> PluginResult<()> {
        Err(PluginError::invalid_argument("target was not created by the mln_engine host"))
    }
}

pub(super) struct EngineDraws<'a> {
    pub(super) inner: &'a mut Draws,
    pub(super) invalid: InvalidTargetGroup,
}

impl DrawsBackend for EngineDraws<'_> {
    fn main(&mut self) -> DrawGroup<'_> {
        DrawGroup::from_backend(self.inner.main())
    }

    fn shadow(&mut self) -> DrawGroup<'_> {
        DrawGroup::from_backend(self.inner.shadow())
    }

    fn target(&mut self, target: &PluginTarget) -> DrawGroup<'_> {
        match downcast_target(target) {
            Ok(target) => DrawGroup::from_backend(self.inner.target(target)),
            Err(_) => DrawGroup::from_backend(&mut self.invalid),
        }
    }

    fn lend(&mut self, _at: PluginLendAt) -> PluginResult<()> {
        Err(PluginError::new(Status::Unsupported, "raw GPU lending requires the C Plugin ABI host"))
    }
}

impl DrawGroupBackend for Group {
    fn push(&mut self, mesh: &PluginMesh, options: DrawOptions, blocks: &[&[u8]]) -> PluginResult<()> {
        let mesh = downcast_mesh(mesh)?;
        self.push_raw(mesh, to_draw_options(options), blocks)
            .map(|_| ())
            .map_err(|e| PluginError::invalid_argument(e.to_string()))
    }

    fn push_at(
        &mut self,
        mesh: &PluginMesh,
        tile_id: TileId,
        projection: &ProjectionUbo,
        options: DrawOptions,
        blocks: &[&[u8]],
    ) -> PluginResult<()> {
        let mesh = downcast_mesh(mesh)?;
        let tile = overscaled_tile_id(tile_id)?;
        let ubo = to_projection_ubo(projection);
        self.push_at_raw(mesh, tile, &ubo, to_draw_options(options), blocks)
            .map(|_| ())
            .map_err(|e| PluginError::invalid_argument(e.to_string()))
    }

    fn set_block(&mut self, program: &mln_plugin::Program, buffer_name: &str, bytes: &[u8]) -> PluginResult<()> {
        let program = downcast_program(program)?;
        let block = resolve_uniform_block(program, buffer_name)?;
        self.block_raw(block, bytes).map(|_| ()).map_err(|e| PluginError::invalid_argument(e.to_string()))
    }

    fn set_composite(&mut self, composite: PluginComposite) -> PluginResult<()> {
        let blend = to_layer_blend(composite.blend);
        self.composite(Some(Composite { opacity: composite.opacity, blend, frame_depth: composite.frame_depth }));
        Ok(())
    }
}
