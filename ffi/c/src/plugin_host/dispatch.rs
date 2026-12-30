//! Central opcode router for all guest-to-host RPC calls (`HostOp`).

use mln_plugin_abi::{HostOp, pod};
use mln_style::error::ErrorKind;

use crate::error::Error;
use crate::plugin_host::{
    HandleOwner, HostReply, context, expression, extension, layer, program, projection, query, resources,
};

/// The handle of one guest-to-host call, for handlers that borrow its object
/// mutably.
///
/// Only [`handle_host_call`] creates one, once per call. A `&mut` borrowed from
/// it can't outlive the call, during which the enclosing `CallScope` keeps the
/// object alive, and a handler can't hold two such borrows at once.
pub(crate) struct ExclusiveHandle(u64);

impl ExclusiveHandle {
    pub(crate) fn id(&self) -> u64 {
        self.0
    }
}

pub(crate) fn handle_host_call(
    owner: HandleOwner,
    opcode: u32,
    handle: u64,
    req: &[u8],
    payload: &[u8],
) -> Result<HostReply, Error> {
    let Some(op) = HostOp::from_u32(opcode) else {
        return Err(Error::new(ErrorKind::Unsupported, format!("unknown plugin host opcode {opcode:#x}")));
    };

    let exclusive = &mut ExclusiveHandle(handle);
    match op {
        // 0x0000: Registration & global
        HostOp::RegisterLayer => layer::register_layer(owner, req, payload),
        HostOp::RegisterExpression => expression::register_expression(owner, req, payload),
        HostOp::RegisterSprite => super::sprite::register(owner, req, payload),
        HostOp::RegisterProjection => projection::register_projection(owner, req, payload),
        HostOp::RegisterMember => extension::register_member(owner, req, payload),
        HostOp::RegisterFeatureTransform => extension::register_feature_transform(owner, req, payload),
        HostOp::ClockNowNs => Ok(HostReply::inline(&pod::encode_i64(mln_style::time::clock_now_ns()))),

        // 0x0100: Shader programs & ground-height caches
        HostOp::ProgramCreate => program::create_program(owner, req),
        HostOp::ProgramRelease => Ok(program::release_program(owner, handle)),
        HostOp::ProgramBufferId => program::buffer_id(owner, handle, req),
        HostOp::ProgramTextureSlot => program::texture_slot(owner, handle, req),
        HostOp::GroundHeightsCreate => resources::ground_heights_create(owner, handle),
        HostOp::GroundHeightsRelease => Ok(resources::ground_heights_release(owner, handle)),
        HostOp::GroundHeightsApply => resources::ground_heights_apply(owner, handle, req, payload),

        // 0x0200: EvaluatedLayer & EvaluateCx
        HostOp::EvaluatedLayerId => context::evaluated_layer_id(handle),
        HostOp::EvaluatedLayerPaint => context::evaluated_layer_paint(handle, req, payload),
        HostOp::EvaluatedLayerMember => extension::evaluated_layer_member(handle, req),
        HostOp::EvaluateCxEvalExpr => extension::evaluate_cx_eval_expr(owner, handle, req),

        // 0x0300: View & Frame
        HostOp::ViewInfo => context::view_info(handle),
        HostOp::ViewEyeWorld => context::view_eye_world(handle),
        HostOp::ViewWorldFromLatLng => context::view_world_from_lat_lng(handle, req),
        HostOp::ViewLatLngNearCenter => context::view_lat_lng_near_center(handle, req),
        HostOp::ViewGroundMetersPerWorldUnit => context::view_ground_meters_per_world_unit(handle, req),
        HostOp::ViewWorldCopies => context::view_world_copies(handle),
        HostOp::ViewProjectTilePoint => context::view_project_tile_point(handle, req),
        HostOp::ViewMapAlignedScaleAt => context::view_map_aligned_scale_at(handle, req),
        HostOp::ViewGlobeExtrudeScale => context::view_globe_extrude_scale(handle, req),
        HostOp::ViewTileUnitTranslation => context::view_tile_unit_translation(handle, req),
        HostOp::ViewTileGroundFrame => context::view_tile_ground_frame(handle, req),
        HostOp::ViewHeightMetersPerWorldUnit => context::view_height_meters_per_world_unit(handle),
        HostOp::FrameInfo => context::frame_info(handle),
        HostOp::FrameTileProjection => context::frame_tile_projection(handle, req),
        HostOp::FrameCameraRelativeProjection => context::frame_camera_relative_projection(handle, req),
        HostOp::FrameGroundHeight => context::frame_ground_height(handle, req),
        HostOp::FrameGroundDepthTexture => context::frame_ground_depth_texture(owner, handle),
        HostOp::FrameCollisionShapes => context::frame_collision_shapes(handle),
        HostOp::FrameShadowMapTexture => context::frame_shadow_map_texture(owner, handle),
        HostOp::FrameShadowCasterProjection => context::frame_shadow_caster_projection(handle, req),
        HostOp::FrameShadowTileReceiver => context::frame_shadow_tile_receiver(handle, req),

        // 0x0400: Tile & TileGeometry
        HostOp::TileInfo => context::tile_info(handle),
        HostOp::TileGeometryVertices => context::tile_geometry_vertices(owner, handle, req),
        HostOp::TileGeometryIndexes => context::tile_geometry_indexes(owner, handle, req),
        HostOp::TilePaintAttributes => context::tile_paint_attributes(owner, handle, req, payload),
        HostOp::TileRasterInfo => context::tile_raster_info(handle),
        HostOp::TileResource => context::tile_resource(owner, handle, req),
        HostOp::TilePlacementStates => context::tile_placement_states(handle),
        HostOp::TileGeometryInfo => context::tile_geometry_info(handle),
        HostOp::TileGeometryBinderInterpolationFactor => {
            context::tile_geometry_binder_interpolation_factor(handle, req, payload)
        }
        HostOp::TileGeometryBinderStatisticsMaxF32 => context::tile_geometry_binder_statistics_max_f32(handle, req),

        // 0x0500: UpdateCx, PrepareCx & PaintResources
        HostOp::UpdateCxInfo => context::update_cx_info(handle),
        HostOp::UpdateCxPickTiles => context::update_cx_pick_tiles(handle, req),
        HostOp::UpdateCxSetElevationBounds => context::update_cx_set_elevation_bounds(handle, req),
        HostOp::PrepareCxInfo => context::prepare_cx_info(handle),
        HostOp::PrepareCxTileResources => context::prepare_cx_tile_resources(handle, req),
        HostOp::PrepareCxTakeTileChanges => context::prepare_cx_take_tile_changes(handle, req),
        HostOp::PrepareCxStyleImage => context::prepare_cx_style_image(handle, req),
        HostOp::PrepareCxStyleImageTexture => context::prepare_cx_style_image_texture(owner, handle, req),
        HostOp::PrepareCxReadSharedTarget => context::prepare_cx_read_shared_target(owner, handle, req),
        HostOp::PrepareCxSharedTargetInfo => context::prepare_cx_shared_target_info(handle, req),
        HostOp::PrepareCxRequestRepaint => context::prepare_cx_request_repaint(handle, req),
        HostOp::PaintResource => context::paint_resource(owner, handle, req),

        // 0x0600: TileBuildCx & TileGeometryBuilder
        HostOp::TileBuildCxInfo => context::tile_build_cx_info(exclusive),
        HostOp::TileBuildCxEvalLayout => context::tile_build_cx_eval_layout(exclusive, req),
        HostOp::TileBuildCxEvalDrawResource => context::tile_build_cx_eval_draw_resource(exclusive, req),
        HostOp::TileBuildCxEvalLayoutResource => context::tile_build_cx_eval_layout_resource(exclusive, req),
        HostOp::TileBuildCxLoadFeature => context::tile_build_cx_load_feature(exclusive, req),
        HostOp::TileBuildCxFeatureRing => context::tile_build_cx_feature_ring(exclusive, req),
        HostOp::TileBuildCxPopulateBinders => context::tile_build_cx_populate_binders(exclusive, req),
        HostOp::TileBuildCxIndexCurrentFeature => context::tile_build_cx_index_current_feature(exclusive),
        HostOp::TileBuildCxDependOnImage => context::tile_build_cx_depend_on_image(exclusive, req),
        HostOp::TileBuildCxGroundFrames => context::tile_build_cx_ground_frames(exclusive, payload),
        HostOp::TileGeomBuilderAddVertices => context::tile_geom_builder_add_vertices(exclusive, req, payload),
        HostOp::TileGeomBuilderAddIndexes => context::tile_geom_builder_add_indexes(exclusive, payload),
        HostOp::TileGeomBuilderAddDrawRange => context::tile_geom_builder_add_draw_range(exclusive, req),
        HostOp::TileGeomBuilderSetMetadata => context::tile_geom_builder_set_metadata(exclusive, payload),
        HostOp::TileGeomBuilderSetMaxElevation => context::tile_geom_builder_set_max_elevation(exclusive, req),
        HostOp::TileGeomBuilderAddCollisionItem => context::tile_geom_builder_add_collision_item(exclusive, req),

        // 0x0700: GPU Resources & handle lifecycle
        HostOp::ResourcesCreateVertices => resources::create_vertices(owner, handle, req, payload),
        HostOp::ResourcesUpdateVertices => resources::update_vertices(owner, handle, req, payload),
        HostOp::ResourcesCreateIndexes => resources::create_indexes(owner, handle, payload),
        HostOp::ResourcesQuadIndexes => resources::quad_indexes(owner, handle),
        HostOp::ResourcesCreateTexture => resources::create_texture(owner, handle, req),
        HostOp::ResourcesWriteTexture => resources::write_texture(owner, handle, req, payload),
        HostOp::ResourcesCreateTarget => resources::create_target(owner, handle, req),
        HostOp::ResourcesTargetSetSize => resources::target_set_size(owner, handle, req),
        HostOp::ResourcesTargetHolds => resources::target_holds(owner, handle, req),
        HostOp::TargetTexture => resources::target_texture(owner, handle),
        HostOp::ResourcesCreateMesh => resources::create_mesh(owner, handle, req),
        HostOp::ResourcesMeshSetTexture => resources::mesh_set_texture(owner, handle, req),
        HostOp::ResourcesMeshSetSampler => resources::mesh_set_sampler(owner, handle, req),
        HostOp::ResourcesMeshSetPaint => resources::mesh_set_paint(owner, handle, req),
        HostOp::ResourcesMeshBindVertices => resources::mesh_bind_vertices(owner, handle, req),
        HostOp::TextureClone => resources::texture_clone(owner, handle),
        HostOp::VertexBufferRelease => Ok(resources::vertex_buffer_release(owner, handle)),
        HostOp::IndexBufferRelease => Ok(resources::index_buffer_release(owner, handle)),
        HostOp::TextureRelease => Ok(resources::texture_release(owner, handle)),
        HostOp::TargetRelease => Ok(resources::target_release(owner, handle)),
        HostOp::PaintAttributesRelease => Ok(resources::paint_attributes_release(owner, handle)),
        HostOp::MeshRelease => Ok(resources::mesh_release(owner, handle)),

        // 0x0800: Draws, DrawGroup & AfterGpu
        HostOp::DrawsPush => resources::draws_push(owner, exclusive, req, payload),
        HostOp::DrawsSetBlock => resources::draws_set_block(owner, exclusive, req, payload),
        HostOp::DrawsSetComposite => resources::draws_set_composite(owner, exclusive, req),
        HostOp::DrawsLend => resources::draws_lend(owner, exclusive, req),
        HostOp::AfterGpuClone => resources::after_gpu_clone(owner, handle),
        HostOp::AfterGpuRelease => Ok(resources::after_gpu_release(owner, handle)),
        HostOp::AfterGpuPush => resources::after_gpu_push(owner, handle, req, payload),

        // 0x0900: Decoded resources
        HostOp::ResourceBuilderSetLayout => context::resource_builder_set_layout(exclusive, payload),
        HostOp::ResourceBuilderAddBuffer => context::resource_builder_add_buffer(exclusive, payload),
        HostOp::ResourceBuilderAddEncodedImage => context::resource_builder_add_encoded_image(exclusive, req, payload),
        HostOp::LoadedResourceBuffer => context::loaded_resource_buffer(owner, handle, req),
        HostOp::LoadedResourceImage => context::loaded_resource_image(owner, handle, req),
        HostOp::LoadedResourceDowngrade => context::loaded_resource_downgrade(owner, handle),
        HostOp::LoadedResourceRelease => Ok(context::loaded_resource_release(owner, handle)),
        HostOp::WeakResourceIsAlive => context::weak_resource_is_alive(owner, handle),
        HostOp::WeakResourceRelease => Ok(context::weak_resource_release(owner, handle)),

        // 0x0A00: Rendered-feature queries (HitCx & FrameQueryCx)
        HostOp::HitCxInfo => query::hit_cx_info(handle),
        HostOp::HitCxFeatureRing => query::hit_cx_feature_ring(handle, req),
        HostOp::HitCxEvalProperty => query::hit_cx_eval_property(handle, req),
        HostOp::HitCxGroundHeight => query::hit_cx_ground_height(handle, req),
        HostOp::HitCxTranslatedQueryGeometry => query::hit_cx_translated_query_geometry(handle, req),
        HostOp::HitCxPlaneGeometry => query::hit_cx_plane_geometry(handle, req),
        HostOp::HitCxViewportPoint => query::hit_cx_viewport_point(handle, req),
        HostOp::HitCxMapAlignedScaleAt => query::hit_cx_map_aligned_scale_at(handle, req),
        HostOp::HitCxPitchScaledSize => query::hit_cx_pitch_scaled_size(handle, req),
        HostOp::HitCxShows => query::hit_cx_shows(handle, req),
        HostOp::FrameQueryCxInfo => query::frame_query_cx_info(exclusive),
        HostOp::FrameQueryCxGroundHeight => query::frame_query_cx_ground_height(exclusive, req),
        HostOp::FrameQueryCxGroundVisibility => query::frame_query_cx_ground_visibility(exclusive, req),
        HostOp::FrameQueryCxPushFeatureJson => query::frame_query_cx_push_feature_json(exclusive, payload),
        HostOp::FrameQueryCxPushPointFeature => query::frame_query_cx_push_point_feature(exclusive, req),

        // 0x0B00: Style extensions (ExprCompileCx, StyleView & FeatureTransform)
        HostOp::ExprCompile => extension::expr_compile(owner, exclusive, req, payload),
        HostOp::CompiledExprRelease => Ok(extension::compiled_expr_release(owner, handle)),
        HostOp::StyleViewLayers => extension::style_view_layers(handle),
        HostOp::StyleViewRootMember => extension::style_view_root_member(handle, req),
        HostOp::StyleViewLayerMember => extension::style_view_layer_member(handle, req),
        HostOp::StyleViewLayerInfos => extension::style_view_layer_infos(handle),
        HostOp::TransformPlanAttach => extension::transform_plan_attach(exclusive, req, payload),
        HostOp::TransformCxInfo => extension::transform_cx_info(exclusive),
        HostOp::TransformCxLoadFeature => extension::transform_cx_load_feature(exclusive, req),
        HostOp::TransformCxFeatureRing => extension::transform_cx_feature_ring(exclusive, req),
        HostOp::TransformCxLoadAuxFeature => extension::transform_cx_load_aux_feature(exclusive, req),
        HostOp::TransformCxAuxFeatureRing => extension::transform_cx_aux_feature_ring(exclusive, req),
        HostOp::TransformBuilderDropFeature => extension::transform_builder_drop_feature(exclusive, req),
        HostOp::TransformBuilderReplaceGeometry => {
            extension::transform_builder_replace_geometry(exclusive, req, payload)
        }
    }
}
