//! Direct in-process `mln_plugin::LayerPlugin` host adapter built on
//! `DynamicLayerType`.

use std::any::Any;
use std::sync::Arc;
use std::time::Duration;

use mln_plugin::{
    Draws as PluginDraws, EvaluateCx, EvaluatedLayer, Frame as PluginFrame, FrameQueryCx, Hit as PluginHit, HitCx,
    Host, LayerInstance, LayerPlugin, PrepareCx, ResourceBuilder, ResourceDecodeCx, Result as PluginResult, Tile,
    TileBuildCx, TileCx, TileGeometry, TileGeometryBuilder, UpdateCx,
};
use mln_style::error::Error as StyleError;
use mln_style::feature::{FeatureState, GeometryCollection, GeometryTileFeature};

use crate::draw::draws::Draws;
use crate::layer::dynamic::{
    DynamicBucket, DynamicBuildCx, DynamicEvaluateCx, DynamicEvaluatedLayer, DynamicFrameQuery, DynamicFrameTile,
    DynamicLayerHandler, DynamicLayerInstance, DynamicLayerType, DynamicLayerValues, DynamicPrepareCx, DynamicTileCx,
    DynamicUpdateCx,
};
use crate::layer::layer_resource::ResourceDecodeBuilder;
use crate::layer::render_layer::Evaluation;
use crate::query::feature_index::{Hit, QueryRegion};
use crate::tile::feature::Feature;

pub(super) mod build;
pub(super) mod convert;
mod frame;
pub(super) mod query;
pub(crate) mod resources;
mod validate;

use self::build::{EngineTileBuildCx, EngineTileGeometryBuilder};
use self::convert::{
    EngineArcEvaluatedLayer, EngineHost, EngineRefEvaluatedLayer, from_projection_variant, to_evaluation,
};
pub(crate) use self::frame::with_view;
use self::frame::{
    EngineDraws, EngineEvaluateCx, EngineFrame, EnginePrepareCxRo, EnginePrepareCxRw, EngineTile, EngineTileGeometry,
    EngineUpdateCxRo, EngineUpdateCxRw, InvalidTargetGroup,
};
use self::query::{EngineFrameQueryCxRo, EngineFrameQueryCxRw, EngineHitCx};
use self::resources::{EnginePaintResources, EngineResourceBuilder, EngineResourceDecodeCx, EngineResources};
pub use self::validate::{ValidatedLayerDesc, validate_layer_desc};

// DynamicLayerHandler / DynamicLayerInstance adapter

struct DisabledLayerInstance;

impl DynamicLayerInstance for DisabledLayerInstance {
    fn evaluate(&mut self, _cx: &mut DynamicEvaluateCx<'_>) -> Evaluation {
        Evaluation::NONE
    }
}

struct PluginLayerHandler<P: LayerPlugin> {
    name: Arc<str>,
    plugin: P,
}

struct PluginLayerInstance<I> {
    instance: I,
}

impl<P: LayerPlugin> DynamicLayerHandler for PluginLayerHandler<P> {
    fn create_instance(&self, values: &DynamicLayerValues) -> Box<dyn DynamicLayerInstance> {
        let evaluated = EngineArcEvaluatedLayer { inner: Arc::clone(&values.evaluated) };
        match self.plugin.create_instance(EvaluatedLayer::from_backend(&evaluated)) {
            Ok(instance) => Box::new(PluginLayerInstance { instance }),
            Err(err) => {
                tracing::error!(
                    target: crate::log_target::RENDER,
                    layer_type = %self.name,
                    error = %err,
                    "plugin layer create_instance failed; disabling layer instance"
                );
                Box::new(DisabledLayerInstance)
            }
        }
    }

    fn tile_fade(&self, layer: &DynamicEvaluatedLayer) -> Duration {
        let evaluated = EngineRefEvaluatedLayer { inner: layer };
        Duration::from_nanos(self.plugin.tile_fade_ns(EvaluatedLayer::from_backend(&evaluated)))
    }

    fn build_bucket(&self, cx: &mut DynamicBuildCx<'_>) -> Result<Option<DynamicBucket>, StyleError> {
        let source_layer = cx.source_layer()?;
        let mut build_cx = EngineTileBuildCx::new(cx, &source_layer);
        let mut builder = EngineTileGeometryBuilder::new();
        let res = {
            let mut api_cx = TileBuildCx::from_backend(&mut build_cx);
            let mut api_builder = TileGeometryBuilder::from_backend(&mut builder);
            self.plugin.build_tile_geometry(&mut api_cx, &mut api_builder)
        };
        builder.bucket.draw_resources = build_cx.take_draw_resources();
        drop(build_cx);
        if let Err(err) = res {
            return Err(StyleError::failed(format!("plugin layer '{}' build_tile_geometry failed: {err}", self.name)));
        }
        if builder.bucket.is_empty() {
            return Ok(None);
        }
        builder.bucket.binders = cx.take_binders();
        Ok(Some(builder.bucket))
    }

    fn decode_resource(
        &self,
        kind: u32,
        url: &str,
        bytes: &[u8],
        out: &mut ResourceDecodeBuilder,
    ) -> Result<(), StyleError> {
        let cx_backend = EngineResourceDecodeCx { kind, url, bytes };
        let mut out_backend = EngineResourceBuilder { out };
        let cx = ResourceDecodeCx::from_backend(&cx_backend);
        let mut builder = ResourceBuilder::from_backend(&mut out_backend);
        self.plugin
            .decode_resource(&cx, &mut builder)
            .map_err(|err| StyleError::failed(format!("plugin layer '{}' decode_resource failed: {err}", self.name)))
    }

    fn query_radius(&self, bucket: &DynamicBucket, layer: &DynamicEvaluatedLayer) -> f32 {
        let geom = EngineTileGeometry { inner: bucket };
        let eval = EngineRefEvaluatedLayer { inner: layer };
        self.plugin.query_radius(TileGeometry::from_backend(&geom), EvaluatedLayer::from_backend(&eval))
    }
}

impl<I: LayerInstance> DynamicLayerInstance for PluginLayerInstance<I> {
    fn evaluate(&mut self, cx: &mut DynamicEvaluateCx<'_>) -> Evaluation {
        let time_point = cx.time_point();
        let backend = EngineEvaluateCx {
            evaluated: EngineRefEvaluatedLayer { inner: cx.evaluated },
            parameters: cx.parameters,
            time_point,
        };
        let res = self.instance.evaluate(EvaluateCx::from_backend(&backend));
        to_evaluation(res, time_point)
    }

    fn update(&mut self, cx: &mut DynamicUpdateCx<'_, '_>, tiles: &[DynamicFrameTile<'_>]) {
        let ro = EngineUpdateCxRo {
            evaluated: EngineArcEvaluatedLayer { inner: Arc::clone(&cx.values.evaluated) },
            source_max_zoom: cx.source_max_zoom(),
            tiles: tiles.iter().copied().map(EngineTile::new).collect(),
        };
        let mut rw = EngineUpdateCxRw { cx };
        let mut api_cx = UpdateCx::from_backends(&ro, &mut rw);
        self.instance.update(&mut api_cx);
    }

    fn tile(
        &mut self,
        cx: &mut DynamicTileCx<'_, '_>,
        tile: &DynamicFrameTile<'_>,
        previous: Option<Box<dyn Any>>,
    ) -> Option<Box<dyn Any>> {
        let evaluated = EngineArcEvaluatedLayer { inner: Arc::clone(&cx.values.evaluated) };
        let frame = EngineFrame::new(cx.frame);
        let tile_backend = EngineTile::new(*tile);
        let projection_variant = from_projection_variant(cx.projection_variant());
        let paint_resources = EnginePaintResources(cx.paint_resources);
        let mut res = EngineResources { inner: &mut cx.res };
        let mut api_cx = TileCx::new(
            EvaluatedLayer::from_backend(&evaluated),
            projection_variant,
            PluginFrame::from_backend(&frame),
            Tile::from_backend(&tile_backend),
            &mut res,
            &paint_resources,
        );
        let mut prev = previous.and_then(|b| b.downcast::<I::TileResources>().ok());
        match self.instance.create_tile_resources(&mut api_cx, prev.as_deref_mut()) {
            Ok(Some(state)) => Some(Box::new(state)),
            Ok(None) => None,
            Err(err) => {
                tracing::error!(
                    target: crate::log_target::RENDER,
                    error = %err,
                    "plugin layer create_tile_resources failed"
                );
                None
            }
        }
    }

    fn prepare(&mut self, cx: &mut DynamicPrepareCx<'_, '_>, tiles: &[DynamicFrameTile<'_>], out: &mut Draws) {
        let evaluated = EngineArcEvaluatedLayer { inner: Arc::clone(&cx.values.evaluated) };
        let frame = EngineFrame::new(cx.frame);
        let projection_variant = from_projection_variant(cx.projection_variant());
        let layer_id = cx.base.style.base().id.as_str();
        let (size, kind) = cx.destination_info();
        let ro = EnginePrepareCxRo {
            tiles: tiles.iter().copied().map(EngineTile::new).collect(),
            picked: cx.picked,
            destination: mln_plugin::SharedTargetInfo {
                width: size.width,
                height: size.height,
                channel_type: convert::from_channel_type(kind),
            },
            paint_resources: cx.paint_resources,
            images: cx.images,
            style_image_version: cx.style_image_version(),
            looked_up: std::cell::Cell::new(Vec::new()),
        };
        let mut rw = EnginePrepareCxRw {
            images: cx.images,
            layer_id,
            tiles: cx.tiles,
            res: EngineResources { inner: &mut cx.res },
            targets: cx.targets.as_deref_mut(),
            evaluation: &mut cx.base.evaluation,
            image_dependencies: &mut cx.base.image_dependencies,
            time_point: cx.frame.time_point(),
        };
        let mut api_cx = PrepareCx::<I::TileResources>::new(
            EvaluatedLayer::from_backend(&evaluated),
            PluginFrame::from_backend(&frame),
            projection_variant,
            &ro,
            &mut rw,
        );
        let mut draws_backend = EngineDraws { inner: out, invalid: InvalidTargetGroup };
        let mut api_draws = PluginDraws::from_backend(&mut draws_backend);
        self.instance.prepare(&mut api_cx, &mut api_draws);
        for name in ro.looked_up.into_inner() {
            cx.record_image_dependency(&name);
        }
    }

    fn hit(
        &self,
        values: &DynamicLayerValues,
        region: &QueryRegion<'_>,
        feature: &dyn GeometryTileFeature,
        geometry: &GeometryCollection,
        feature_state: &FeatureState,
    ) -> Hit {
        let backend = EngineHitCx::new(values, region, feature, geometry, feature_state);
        match self.instance.hit(HitCx::from_backend(&backend)) {
            PluginHit::Miss => Hit::Miss,
            PluginHit::InPlace => Hit::InPlace,
            PluginHit::AtDistance(d) => Hit::At(d),
        }
    }

    fn hit_frame(&self, query: &DynamicFrameQuery<'_>, hits: &mut Vec<Feature>) {
        let ro = EngineFrameQueryCxRo::new(query);
        let mut rw = EngineFrameQueryCxRw { hits };
        let mut api_cx = FrameQueryCx::from_backends(&ro, &mut rw);
        self.instance.hit_frame(&mut api_cx);
    }
}

/// Validates and initializes a [`LayerPlugin`] into a reusable
/// [`DynamicLayerType`].
///
/// Hosts that register the same plugin into multiple [`crate::RegistryBuilder`]s
/// can build it once and pass clones of the returned type to
/// [`crate::RegistryBuilder::add_dynamic_layer_type`].
pub fn build_layer_type<P: LayerPlugin>(mut plugin: P) -> PluginResult<DynamicLayerType> {
    let validated = validate_layer_desc(&plugin.desc())?;
    plugin.init(&Host::from_backend(&EngineHost))?;
    validated.build(|name| Arc::new(PluginLayerHandler { name, plugin }))
}

#[cfg(test)]
#[path = "layer_test.rs"]
mod layer_test;
