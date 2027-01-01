//! Runtime-defined engine layer types, dynamic paint binders, and dynamic
//! buckets.
//!
//! Static layer types implement [`Layer`](crate::layer::Layer) and
//! [`Layout`](crate::layer::Layout) at compile time. A [`DynamicLayerType`]
//! implements `ErasedLayerType` directly from a [`DynamicStyleLayerType`],
//! a [`DynamicLayerConfig`], and a [`DynamicLayerHandler`], enabling C ABI
//! plugins (and dynamic Rust layers) to participate in style evaluation, tile
//! worker layout, GPU draw submission, terrain draping/standing, and rendered
//! feature queries with full [`Wire`] worker support.

use std::any::Any;
use std::num::NonZeroU64;
use std::ops::Range;
use std::sync::Arc;
use std::time::Duration;

use mln_gfx::Size;
use mln_gfx::gpu::Gpu;
use mln_gfx::projection_variant::ProjectionVariant;
use mln_gfx::types::TextureChannelDataType;
use mln_style::collections::{VecMap, VecSet};
use mln_style::color::Color;
use mln_style::crs::WorldMapping;
use mln_style::error::Error;
use mln_style::expression::{Dependency, EvaluationContext, GlobalStateMap, UnavailableImages, Value};
use mln_style::feature::{FeatureState, GeometryCollection, GeometryTileFeature};
use mln_style::layer::dynamic::{
    DynamicDefault, DynamicEvaluated, DynamicEvaluatedPaint, DynamicLayerStyle, DynamicPropertyValue,
    DynamicStyleLayerType, DynamicTransitioningPaint, UrlOrigin,
};
use mln_style::layer::{ErasedLayerStyle, ErasedStyleLayerType, SourceKind};
use mln_style::property::evaluated::Evaluated;
use mln_style::tile_id::CanonicalTileID;
use mln_style::time::Instant;
use mln_style::types::Rotation;
use mln_style::wire::SharedLayer;
use mln_style::{PropertyEvaluationParameters, TransitionParameters};
use mln_wire::{Reader, Wire, Writer, shared};

use crate::camera::View;
use crate::draw::context::Context;
use crate::draw::draws::{DrawOrder, Draws, LayerFrame, LendAt, Lent};
use crate::draw::identity::SimpleIdentity;
use crate::draw::range::DrawRange;
use crate::draw::resources::Resources;
use crate::draw::store::Texture;
use crate::draw::vertex_attribute::Uniforms;
use crate::draw::vertices::VertexBuffer;
use crate::geo::ScreenCoordinate;
use crate::image::image_store::{ImageDependencies, ImageStore, ImageType};
use crate::layer::bucket::{Bucket, ErasedBucket, FeatureStates, Stored, Upload};
use crate::layer::bucket_geometry::{BucketGeometry, GeometryVec};
use crate::layer::bucket_parameters::BucketParameters;
use crate::layer::layer_drawing::{BucketChanges, ChangedBuckets, MadeFrom, TileMap};
use crate::layer::layer_resource::{
    DrawResourceRef, HeldResources, LayoutResource, LayoutResourceKey, PaintResources, ResourceDecodeBuilder,
};
use crate::layer::layer_type::{ErasedEvaluatedLayer, ErasedLayerType, ErasedLayout};
use crate::layer::layout::{LayoutParameters, source_layer};
use crate::layer::paint_property_binder::{
    EnumPaintPropertyBinder, InterleavedVertexBuffer, LayerBinders, PaintAttributes, PaintBinders, PaintPropertyBinder,
    PaintPropertyBinderBase, bind_paint_property, paint_attributes,
};
use crate::layer::render_layer::{
    DrapeTile, Evaluation, FrameSourceTiles, FrameStores, LayerUpdateParameters, OnTerrain, RenderLayer,
    RenderLayerBase, SceneGeometry,
};
use crate::layer::tile_input::RasterTile;
use crate::layer::tile_layout::{Built, Resolved};
use crate::map::MapMode;
use crate::placement::DynamicPlacement;
use crate::query::feature_index::{FeatureIndexBuilder, Hit, QueryRegion};
use crate::render::events::Repaint;
use crate::render::paint_parameters::PaintParameters;
use crate::render::pass::{Pass, Passes};
use crate::render::shared_targets::SharedTargets;
use crate::render::terrain::{SurfaceShading, TerrainElevation, TileGround};
use crate::render::tile::{FoundTile, RenderTile, TileContent, ViewPlace};
use crate::source::render_source::{RenderSource, TileOrder};
use crate::text::atlas::ImagePositions;
use crate::tile::feature::Feature;
use crate::tile::{LayerSource, OverscaledTileID, TileLayer, TileLayers, UnwrappedTileID};
use crate::tile_store::contents::{Contents, GeometryContents};
use crate::tile_store::dem::DemContents;

// ---------------------------------------------------------------------------
// Dynamic paint binders
// ---------------------------------------------------------------------------

/// A single runtime-typed data-driven paint property binder.
#[derive(Clone, Debug, mln_wire::Wire)]
pub enum DynamicPropertyBinder {
    Float(PaintPropertyBinder<f32>),
    Color(PaintPropertyBinder<Color>),
    Vec2(PaintPropertyBinder<[f32; 2]>),
    Rotation(PaintPropertyBinder<Rotation>),
    Bool(PaintPropertyBinder<bool>),
    Enum(EnumPaintPropertyBinder),
}

impl DynamicPropertyBinder {
    #[must_use]
    pub fn interpolation_factor(&self, zoom: f32) -> f32 {
        match self {
            Self::Float(b) => b.interpolation_factor(zoom),
            Self::Color(b) => b.interpolation_factor(zoom),
            Self::Vec2(b) => b.interpolation_factor(zoom),
            Self::Rotation(b) => b.interpolation_factor(zoom),
            Self::Bool(b) => b.interpolation_factor(zoom),
            Self::Enum(b) => b.interpolation_factor(zoom),
        }
    }

    #[must_use]
    pub fn statistics_max_f32(&self) -> Option<f32> {
        match self {
            Self::Float(b) => b.statistics.max(),
            Self::Color(_) | Self::Vec2(_) | Self::Rotation(_) | Self::Bool(_) | Self::Enum(_) => None,
        }
    }

    fn as_base(&self) -> &dyn PaintPropertyBinderBase {
        match self {
            Self::Float(b) => b,
            Self::Color(b) => b,
            Self::Vec2(b) => b,
            Self::Rotation(b) => b,
            Self::Bool(b) => b,
            Self::Enum(b) => b,
        }
    }

    fn as_base_mut(&mut self) -> &mut dyn PaintPropertyBinderBase {
        match self {
            Self::Float(b) => b,
            Self::Color(b) => b,
            Self::Vec2(b) => b,
            Self::Rotation(b) => b,
            Self::Bool(b) => b,
            Self::Enum(b) => b,
        }
    }
}

/// Per-tile cache of uploaded feature-state paint vertex buffers, keyed by
/// [`InterleavedVertexBuffer`] address so multiple keyed draws on one tile
/// share a single GPU upload per bound stream.
#[derive(Default)]
pub struct PaintVertexCache {
    uploaded: parking_lot::Mutex<Vec<(usize, VertexBuffer)>>,
}

impl PaintVertexCache {
    /// Resolves `buffer`'s GPU vertices: from `geometry` when static, or once
    /// per tile visit via `upload` when `depends_on_feature_state` is true.
    pub fn resolve(
        &self,
        geometry: &BucketGeometry,
        buffer: &InterleavedVertexBuffer,
        depends_on_feature_state: bool,
        upload: impl FnOnce(&[u8], usize, u32) -> Option<VertexBuffer>,
    ) -> Option<VertexBuffer> {
        if !depends_on_feature_state {
            return crate::layer::bucket_geometry::bucket_vertices(geometry, &buffer.shared_vertex_vector);
        }
        let key = core::ptr::from_ref(buffer) as usize;
        let existing = self.uploaded.lock().iter().find(|(k, _)| *k == key).map(|(_, v)| v.clone());
        if let Some(vb) = existing {
            return Some(vb);
        }
        let stride = u32::try_from(buffer.stride).ok().filter(|&s| s > 0)?;
        let data = buffer.shared_vertex_vector.data();
        let vb = upload(&data, buffer.vertex_count, stride)?;
        self.uploaded.lock().push((key, vb.clone()));
        Some(vb)
    }

    /// Convenience wrapper for callers that already hold `&mut Resources`.
    pub fn resolve_with_resources(
        &self,
        res: &mut Resources<'_>,
        geometry: &BucketGeometry,
        buffer: &InterleavedVertexBuffer,
        depends_on_feature_state: bool,
    ) -> Option<VertexBuffer> {
        self.resolve(geometry, buffer, depends_on_feature_state, |data, _, _| Some(res.vertices(data)))
    }
}

/// One keyed map paint binder with its own bounded-stride vertex buffer
/// (at most 16 bytes/vertex), so adding map keys never inflates the scalar
/// paint stride past WebGL's 255-byte limit and unused keys stay unbound.
#[derive(Clone, Debug, mln_wire::Wire)]
pub struct DynamicMapBinder {
    pub slot: u16,
    pub key: String,
    pub buffer: InterleavedVertexBuffer,
    pub binder: DynamicPropertyBinder,
}

impl DynamicMapBinder {
    #[must_use]
    pub fn depends_on_feature_state(&self) -> bool {
        self.binder.as_base().depends_on_feature_state()
    }
}

/// Dynamic counterpart to `paint_property_binders!`, keyed by 0-based paint
/// property slot in [`DynamicStyleLayerType::paint_properties`].
#[derive(Clone, Debug, Default, mln_wire::Wire)]
pub struct DynamicPaintBinders {
    pub interleaved_vertex_buffer: InterleavedVertexBuffer,
    /// `(paint_slot, binder)` pairs for scalar paint properties with shader
    /// attributes.
    pub binders: Vec<(u16, DynamicPropertyBinder)>,
    /// Per-key binders for data-driven entries of keyed map paint properties,
    /// each backed by its own bounded-stride vertex buffer.
    pub map_binders: Vec<DynamicMapBinder>,
}

impl DynamicPaintBinders {
    fn push_map_binders(
        slot: u16,
        map: &mln_style::layer::dynamic::DynamicMapValue<mln_style::property::stage::PossiblyEvaluated>,
        inner_default: Option<&DynamicDefault>,
        zoom: f32,
        map_binders: &mut Vec<DynamicMapBinder>,
    ) {
        use mln_style::layer::dynamic::DynamicMapValue;

        let mut push = |key: &String, mut binder: DynamicPropertyBinder| {
            let mut buffer = InterleavedVertexBuffer::default();
            binder.as_base_mut().set_interleaved(&mut buffer);
            map_binders.push(DynamicMapBinder { slot, key: key.clone(), buffer, binder });
        };
        match (map, inner_default) {
            (DynamicMapValue::Float(m), _) => {
                for (k, e) in &m.entries {
                    if !e.is_constant() {
                        push(k, DynamicPropertyBinder::Float(PaintPropertyBinder::create(e, zoom)));
                    }
                }
            }
            (DynamicMapValue::Color(m), _) => {
                for (k, e) in &m.entries {
                    if !e.is_constant() {
                        push(k, DynamicPropertyBinder::Color(PaintPropertyBinder::create(e, zoom)));
                    }
                }
            }
            (DynamicMapValue::Vec2(m), _) => {
                for (k, e) in &m.entries {
                    if !e.is_constant() {
                        push(k, DynamicPropertyBinder::Vec2(PaintPropertyBinder::create(e, zoom)));
                    }
                }
            }
            (DynamicMapValue::Rotation(m), _) => {
                for (k, e) in &m.entries {
                    if !e.is_constant() {
                        push(k, DynamicPropertyBinder::Rotation(PaintPropertyBinder::create(e, zoom)));
                    }
                }
            }
            (DynamicMapValue::Bool(m), _) => {
                for (k, e) in &m.entries {
                    if !e.is_constant() {
                        push(k, DynamicPropertyBinder::Bool(PaintPropertyBinder::create(e, zoom)));
                    }
                }
            }
            (DynamicMapValue::Enum(m), Some(DynamicDefault::Enum { variants, default })) => {
                for (k, e) in &m.entries {
                    if !e.is_constant() {
                        push(
                            k,
                            DynamicPropertyBinder::Enum(EnumPaintPropertyBinder::create(e, zoom, variants, *default)),
                        );
                    }
                }
            }
            _ => {}
        }
    }

    /// Creates binders for every paint property on `layer_type` that declares a
    /// shader attribute (`attribute.is_some()`).
    #[must_use]
    pub fn new_for_type(layer_type: &DynamicStyleLayerType, paint: &DynamicEvaluatedPaint, zoom: f32) -> Self {
        let mut buffer = InterleavedVertexBuffer::default();
        let mut binders = Vec::new();
        let mut map_binders = Vec::new();
        for (slot, prop) in layer_type.paint_properties().iter().enumerate() {
            if prop.attribute.is_none() {
                continue;
            }
            let Some(value) = paint.get(slot) else {
                continue;
            };
            if let (DynamicEvaluated::Map(map), DynamicDefault::Map(inner)) = (value, &prop.default) {
                Self::push_map_binders(slot as u16, map, Some(inner.as_ref()), zoom, &mut map_binders);
                continue;
            }
            let mut binder = match (value, &prop.default) {
                (DynamicEvaluated::Float(v), _) => DynamicPropertyBinder::Float(PaintPropertyBinder::create(v, zoom)),
                (DynamicEvaluated::Color(v), _) => DynamicPropertyBinder::Color(PaintPropertyBinder::create(v, zoom)),
                (DynamicEvaluated::Vec2(v), _) => DynamicPropertyBinder::Vec2(PaintPropertyBinder::create(v, zoom)),
                (DynamicEvaluated::Rotation(v), _) => {
                    DynamicPropertyBinder::Rotation(PaintPropertyBinder::create(v, zoom))
                }
                (DynamicEvaluated::Bool(v), _) => DynamicPropertyBinder::Bool(PaintPropertyBinder::create(v, zoom)),
                (DynamicEvaluated::Enum(v), DynamicDefault::Enum { variants, default }) => {
                    DynamicPropertyBinder::Enum(EnumPaintPropertyBinder::create(v, zoom, variants, *default))
                }
                _ => continue,
            };
            binder.as_base_mut().set_interleaved(&mut buffer);
            binders.push((slot as u16, binder));
        }
        DynamicPaintBinders { interleaved_vertex_buffer: buffer, binders, map_binders }
    }

    /// Resolves vertex bindings and uniform flags for a frame's `evaluated`
    /// paint values, looking up `&'static str` attribute names from
    /// `layer_type` without carrying strings on the wire.
    #[must_use]
    pub fn paint(
        &self,
        layer_type: &DynamicStyleLayerType,
        evaluated: &DynamicEvaluatedPaint,
        vertices: Option<&VertexBuffer>,
    ) -> PaintAttributes {
        self.paint_with_keys(layer_type, evaluated, &[], |buffer, _| {
            core::ptr::eq(buffer, &raw const self.interleaved_vertex_buffer).then(|| vertices.cloned()).flatten()
        })
    }

    /// Like [`paint`](Self::paint), selecting the keyed entry `key` for each
    /// `(paint_slot, key)` map property and resolving each bound stream's GPU
    /// vertex buffer lazily through `resolve_vertices`.
    #[must_use]
    pub fn paint_with_keys(
        &self,
        layer_type: &DynamicStyleLayerType,
        evaluated: &DynamicEvaluatedPaint,
        keys: &[(u32, &str)],
        mut resolve_vertices: impl FnMut(&InterleavedVertexBuffer, bool) -> Option<VertexBuffer>,
    ) -> PaintAttributes {
        let mut read = Vec::new();
        let mut uniforms = Uniforms::default();
        for (slot, binder) in &self.binders {
            let slot = usize::from(*slot);
            let Some(attr) = layer_type.paint_property(slot).and_then(|p| p.attribute) else {
                continue;
            };
            let is_constant = evaluated.get(slot).is_none_or(DynamicEvaluated::is_constant);
            bind_paint_property(
                binder.as_base(),
                &self.interleaved_vertex_buffer,
                &[attr],
                is_constant,
                &mut read,
                &mut uniforms,
            );
        }
        let scalar_vertices = (!read.is_empty())
            .then(|| resolve_vertices(&self.interleaved_vertex_buffer, self.scalar_depends_on_feature_state()))
            .flatten();
        let mut paint = paint_attributes(&self.interleaved_vertex_buffer, scalar_vertices.as_ref(), read, uniforms);

        for (slot, prop) in layer_type.paint_properties().iter().enumerate() {
            let (DynamicDefault::Map(_), Some(attr)) = (&prop.default, prop.attribute) else {
                continue;
            };
            let key = keys.iter().find(|&&(s, _)| s as usize == slot).map(|&(_, k)| k);
            let entry = key.and_then(|k| self.map_binders.iter().find(|m| usize::from(m.slot) == slot && m.key == k));
            let is_constant = key.is_none_or(|k| evaluated.get(slot).is_none_or(|v| v.map_is_constant(k)));
            if let Some(entry) = entry {
                let mut key_read = Vec::new();
                bind_paint_property(
                    entry.binder.as_base(),
                    &entry.buffer,
                    &[attr],
                    is_constant,
                    &mut key_read,
                    &mut paint.uniforms,
                );
                if !key_read.is_empty()
                    && let Some(vb) = resolve_vertices(&entry.buffer, entry.depends_on_feature_state())
                {
                    let key_paint = paint_attributes(&entry.buffer, Some(&vb), key_read, Uniforms::default());
                    if let Some(binding) = key_paint.vertices {
                        paint.extra_vertices.push(binding);
                    }
                }
            } else {
                paint.uniforms.insert(attr);
            }
        }
        paint
    }

    /// Zoom interpolation factor for the binder at 0-based `paint_slot`; 0 if
    /// not present or not a composite expression.
    #[must_use]
    pub fn interpolation_factor(&self, paint_slot: u16, zoom: f32) -> f32 {
        self.binders.iter().find(|(slot, _)| *slot == paint_slot).map_or(0.0, |(_, b)| b.interpolation_factor(zoom))
    }

    /// Zoom interpolation factor for `key` in a keyed map binder at 0-based
    /// `paint_slot`; 0 if not present or not a composite expression.
    #[must_use]
    pub fn map_interpolation_factor(&self, paint_slot: u16, key: &str, zoom: f32) -> f32 {
        self.map_binders
            .iter()
            .find(|m| m.slot == paint_slot && m.key == key)
            .map_or(0.0, |m| m.binder.interpolation_factor(zoom))
    }

    fn scalar_depends_on_feature_state(&self) -> bool {
        self.binders.iter().any(|(_, b)| b.as_base().depends_on_feature_state())
    }

    /// Maximum observed value of a `Float` paint binder at 0-based `paint_slot`.
    #[must_use]
    pub fn statistics_max_f32(&self, paint_slot: u16) -> Option<f32> {
        self.binders.iter().find(|(slot, _)| *slot == paint_slot).and_then(|(_, b)| b.statistics_max_f32())
    }
}

impl PaintBinders for DynamicPaintBinders {
    type Paint = DynamicEvaluatedPaint;

    fn new(paint: &DynamicEvaluatedPaint, zoom: f32) -> Self {
        let mut buffer = InterleavedVertexBuffer::default();
        let mut binders = Vec::new();
        let mut map_binders = Vec::new();
        for (slot, value) in paint.values.iter().enumerate() {
            if let DynamicEvaluated::Map(map) = value {
                Self::push_map_binders(slot as u16, map, None, zoom, &mut map_binders);
                continue;
            }
            let mut binder = match value {
                DynamicEvaluated::Float(v) => DynamicPropertyBinder::Float(PaintPropertyBinder::create(v, zoom)),
                DynamicEvaluated::Color(v) => DynamicPropertyBinder::Color(PaintPropertyBinder::create(v, zoom)),
                DynamicEvaluated::Vec2(v) => DynamicPropertyBinder::Vec2(PaintPropertyBinder::create(v, zoom)),
                DynamicEvaluated::Rotation(v) => DynamicPropertyBinder::Rotation(PaintPropertyBinder::create(v, zoom)),
                DynamicEvaluated::Bool(v) => DynamicPropertyBinder::Bool(PaintPropertyBinder::create(v, zoom)),
                _ => continue,
            };
            binder.as_base_mut().set_interleaved(&mut buffer);
            binders.push((slot as u16, binder));
        }
        DynamicPaintBinders { interleaved_vertex_buffer: buffer, binders, map_binders }
    }

    fn vertices_mut(&mut self) -> &mut InterleavedVertexBuffer {
        &mut self.interleaved_vertex_buffer
    }

    fn populate(&mut self, cx: &crate::layer::binders::PopulateContext<'_>) {
        let grow = |buffer: &mut InterleavedVertexBuffer| {
            if cx.length > buffer.vertex_count {
                let added = (cx.length - buffer.vertex_count) * buffer.stride;
                let data = buffer.shared_vertex_vector.get_mut();
                data.resize(data.len() + added, 0);
            }
        };
        grow(&mut self.interleaved_vertex_buffer);
        for (_, binder) in &mut self.binders {
            binder.as_base_mut().populate(&mut self.interleaved_vertex_buffer, cx);
        }
        self.interleaved_vertex_buffer.vertex_count = self.interleaved_vertex_buffer.vertex_count.max(cx.length);

        for entry in &mut self.map_binders {
            grow(&mut entry.buffer);
            entry.binder.as_base_mut().populate(&mut entry.buffer, cx);
            entry.buffer.vertex_count = entry.buffer.vertex_count.max(cx.length);
        }
    }

    fn feature_state(&mut self, states: &FeatureStates, layer: &TileLayer<'_>) {
        if !self.interleaved_vertex_buffer.shared_vertex_vector.is_moved() {
            for (_, binder) in &mut self.binders {
                binder.as_base_mut().update_vectors(&mut self.interleaved_vertex_buffer, states, layer);
            }
        }
        for entry in &mut self.map_binders {
            if !entry.buffer.shared_vertex_vector.is_moved() && entry.depends_on_feature_state() {
                entry.binder.as_base_mut().update_vectors(&mut entry.buffer, states, layer);
            }
        }
    }

    fn depends_on_feature_state(&self) -> bool {
        self.scalar_depends_on_feature_state()
            || self.map_binders.iter().any(DynamicMapBinder::depends_on_feature_state)
    }

    fn visit_vertices_mut(&mut self, mut f: impl FnMut(&mut InterleavedVertexBuffer, bool)) {
        let scalar_depends = self.scalar_depends_on_feature_state();
        f(&mut self.interleaved_vertex_buffer, scalar_depends);
        for entry in &mut self.map_binders {
            let depends = entry.depends_on_feature_state();
            f(&mut entry.buffer, depends);
        }
    }
}

// ---------------------------------------------------------------------------
// Dynamic bucket
// ---------------------------------------------------------------------------

/// One raw vertex buffer stream produced by a dynamic geometry layout.
#[derive(Clone, Debug, Default, mln_wire::Wire)]
pub struct DynamicVertexStream {
    pub bytes: GeometryVec<u8>,
    pub vertex_count: usize,
    pub stride: u32,
}

impl DynamicVertexStream {
    #[must_use]
    pub fn new(bytes: Vec<u8>, vertex_count: usize, stride: u32) -> Self {
        DynamicVertexStream { bytes: GeometryVec::new(bytes), vertex_count, stride }
    }
}

/// One declarative collision item emitted by a placing dynamic layer during
/// tile geometry layout.
#[derive(Clone, Copy, Debug, PartialEq, mln_wire::Wire)]
pub struct DynamicCollisionItem {
    /// Tile-coordinate anchor `[x, y]` in `[0, EXTENT]`.
    pub anchor: [f32; 2],
    /// Optional elevation offset above sea level / terrain in meters.
    pub elevation: f32,
    /// Base screen-space collision box `[x1, y1, x2, y2]` in logical pixels
    /// around the projected anchor (before `box_scale` and perspective/map scaling).
    pub base_box_px: [f32; 4],
    /// Per-item sort key (ascending placement priority; NaN sorts last).
    pub sort_key: f32,
    /// Items with the same key in one layer and world copy place at most once across tiles
    /// `None` places the item on its own.
    pub cross_tile_key: Option<NonZeroU64>,
    /// Index of the source tile feature this item represents (for
    /// `query_rendered_features`).
    pub feature_index: u32,
}

/// Per-item placement state tracked by engine placement for a [`DynamicBucket`]
/// world copy.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DynamicPlacementState {
    /// Opacity in `[0.0, 1.0]` as of the last placement commit.
    pub opacity: f32,
    /// Whether the item is placed (fading toward `1.0` if true, `0.0` if false).
    pub placed: bool,
}

/// Pure-[`Wire`] bucket produced by a [`DynamicLayerHandler::build_bucket`]
/// implementation on tile workers and uploaded on the render thread.
#[derive(Clone, Debug, Default, mln_wire::Wire)]
pub struct DynamicBucket {
    pub vertices: Vec<DynamicVertexStream>,
    pub indexes: Vec<GeometryVec<u16>>,
    pub binders: LayerBinders<DynamicPaintBinders>,
    pub ranges: Vec<DrawRange>,
    /// Opaque plugin-defined per-bucket payload (e.g., ground center points).
    pub metadata: Vec<u8>,
    pub max_elevation: f32,
    /// The files the bucket's features draw with, each once
    /// ([`add_draw_resource`](Self::add_draw_resource)).
    pub draw_resources: Vec<DrawResourceRef>,
    /// The resources of `draw_resources`, at the same indexes, once the
    /// bucket's tile is on the render thread.
    #[wire(skip)]
    pub held: HeldResources,
    /// Declarative collision items placed by engine placement when
    /// `DynamicLayerConfig::participates_in_placement` is `true`.
    pub collision_items: Vec<DynamicCollisionItem>,
    /// Leader style layer ID of the layout group that produced this bucket.
    pub bucket_leader_id: String,
}

impl DynamicBucket {
    /// Adds a raw vertex stream and returns its stream index.
    pub fn add_vertices(&mut self, bytes: Vec<u8>, vertex_count: usize, stride: u32) -> usize {
        let index = self.vertices.len();
        self.vertices.push(DynamicVertexStream::new(bytes, vertex_count, stride));
        index
    }

    /// Adds an index stream and returns its stream index.
    pub fn add_indexes(&mut self, indexes: Vec<u16>) -> usize {
        let index = self.indexes.len();
        self.indexes.push(GeometryVec::new(indexes));
        index
    }

    /// Adds `(kind, url, origin)` to the bucket's draw resources,
    /// unless it has it already, and returns its index there.
    pub fn add_draw_resource(&mut self, kind: u32, url: &str, origin: UrlOrigin) -> usize {
        if let Some(index) = self
            .draw_resources
            .iter()
            .position(|resource| resource.kind == kind && resource.url == url && resource.origin == origin)
        {
            return index;
        }
        self.draw_resources.push(DrawResourceRef { kind, url: url.to_owned(), origin });
        self.draw_resources.len() - 1
    }

    /// Whether the bucket has something to draw or place: geometry, plugin
    /// metadata, draw resources, or collision items.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.vertices.is_empty()
            && self.metadata.is_empty()
            && self.draw_resources.is_empty()
            && self.collision_items.is_empty()
    }
}

impl Bucket for DynamicBucket {
    fn upload(&mut self, up: &mut Upload<'_>) {
        for stream in &mut self.vertices {
            up.vec(&mut stream.bytes);
        }
        for indexes in &mut self.indexes {
            up.indexes(indexes);
        }
        up.binders(&mut self.binders);
    }

    fn max_elevation(&self) -> f32 {
        self.max_elevation
    }
}

// ---------------------------------------------------------------------------
// Evaluated dynamic layer & values
// ---------------------------------------------------------------------------

/// Frame-evaluated values of a dynamic layer.
pub struct DynamicEvaluatedLayer {
    pub style: Arc<DynamicLayerStyle>,
    pub paint: DynamicEvaluatedPaint,
    pub render_passes: Passes,
    layer_type: DynamicLayerType,
}

impl DynamicEvaluatedLayer {
    #[must_use]
    pub fn new(style: Arc<DynamicLayerStyle>, layer_type: DynamicLayerType) -> Self {
        let paint = style.dynamic_type().default_evaluated_paint();
        DynamicEvaluatedLayer { style, paint, render_passes: Passes::EMPTY, layer_type }
    }

    #[must_use]
    pub fn recover(layer: &Arc<dyn ErasedEvaluatedLayer>) -> Option<Arc<Self>> {
        let any: Arc<dyn Any + Send + Sync> = Arc::<dyn ErasedEvaluatedLayer>::clone(layer);
        any.downcast().ok()
    }

    #[must_use]
    pub fn recover_ref(layer: &dyn ErasedEvaluatedLayer) -> Option<&Self> {
        let any: &dyn Any = layer;
        any.downcast_ref()
    }

    #[must_use]
    pub fn dynamic_type(&self) -> &DynamicLayerType {
        &self.layer_type
    }
}

impl std::fmt::Debug for DynamicEvaluatedLayer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DynamicEvaluatedLayer")
            .field("type", &self.style.type_name())
            .field("id", &self.style.id)
            .field("render_passes", &self.render_passes)
            .finish_non_exhaustive()
    }
}

impl ErasedEvaluatedLayer for DynamicEvaluatedLayer {
    fn entry(&self) -> &dyn ErasedLayerType {
        &self.layer_type
    }

    fn style(&self) -> &dyn ErasedLayerStyle {
        &*self.style
    }

    fn shared_style(&self) -> Arc<dyn ErasedLayerStyle> {
        Arc::<DynamicLayerStyle>::clone(&self.style)
    }

    fn constants_mask(&self) -> u64 {
        self.paint.constants_mask(self.style.dynamic_type())
    }

    fn has_same_constants(&self, other: &dyn ErasedEvaluatedLayer) -> bool {
        let Some(other) = Self::recover_ref(other) else {
            return false;
        };
        self.paint.has_same_constants(self.style.dynamic_type(), &other.paint)
    }

    fn same_for_layout(&self, other: &dyn ErasedEvaluatedLayer) -> bool {
        if std::ptr::addr_eq(self, other) {
            return true;
        }
        let Some(other) = Self::recover_ref(other) else {
            return false;
        };
        Arc::ptr_eq(&self.style, &other.style) && self.paint == other.paint
    }

    fn evaluated_dependencies(&self) -> Dependency {
        self.paint.dependencies()
    }

    fn collect_evaluated_global_state_refs(&self, refs: &mut VecSet<String>) {
        self.paint.collect_global_state_refs(refs);
    }

    fn collect_evaluated_host_function_refs(&self, refs: &mut VecSet<String>) {
        self.paint.collect_host_function_refs(refs);
    }

    fn write(&self, w: &mut Writer<'_>) {
        shared::write::<SharedLayer>(&self.shared_style(), w);
        self.paint.write(w);
        self.render_passes.write(w);
    }
}

/// Dynamic counterpart to [`LayerValues`](crate::layer::LayerValues).
pub struct DynamicLayerValues {
    pub style: Arc<DynamicLayerStyle>,
    pub transitioning: DynamicTransitioningPaint,
    pub evaluated: Arc<DynamicEvaluatedLayer>,
}

impl DynamicLayerValues {
    fn new(style: Arc<DynamicLayerStyle>, layer_type: DynamicLayerType) -> (RenderLayerBase, Self) {
        let transitioning = style.untransitioned_paint();
        let evaluated = Arc::new(DynamicEvaluatedLayer::new(Arc::clone(&style), layer_type));
        let mut base = RenderLayerBase::new(Arc::<DynamicEvaluatedLayer>::clone(&evaluated));
        base.style_dependencies = transitioning.dependencies() | style.base().members().dependencies();
        (base, DynamicLayerValues { style, transitioning, evaluated })
    }

    fn evaluate(&mut self, parameters: &PropertyEvaluationParameters) -> DynamicEvaluatedLayer {
        let paint =
            self.transitioning.evaluate_with_previous(self.style.dynamic_type(), parameters, &self.evaluated.paint);
        DynamicEvaluatedLayer {
            style: Arc::clone(&self.style),
            paint,
            render_passes: Passes::EMPTY,
            layer_type: self.evaluated.layer_type.clone(),
        }
    }

    fn set_evaluated(&mut self, base: &mut RenderLayerBase, mut evaluated: DynamicEvaluatedLayer) {
        evaluated.render_passes = base.passes;
        self.evaluated = Arc::new(evaluated);
        base.evaluated_properties = Arc::<DynamicEvaluatedLayer>::clone(&self.evaluated);
    }
}

// ---------------------------------------------------------------------------
// Dynamic layer hooks & contexts
// ---------------------------------------------------------------------------

/// Configuration of a [`DynamicLayerType`].
#[derive(Clone, Debug)]
pub struct DynamicLayerConfig {
    pub style: DynamicStyleLayerType,
    pub tile_order: TileOrder,
    pub terrain: OnTerrain,
    pub volume: bool,
    pub picks_tiles: bool,
    pub data_only: bool,
    pub reads_style_images: bool,
    pub participates_in_placement: bool,
}

impl DynamicLayerConfig {
    /// Default configuration for `style` (flat, non-volume, `ById`).
    #[must_use]
    pub fn new(style: DynamicStyleLayerType) -> Self {
        DynamicLayerConfig {
            style,
            tile_order: TileOrder::ById,
            terrain: OnTerrain::Flat,
            volume: false,
            picks_tiles: false,
            data_only: false,
            reads_style_images: false,
            participates_in_placement: false,
        }
    }
}

/// What a dynamic tile holds for a layer.
#[derive(Clone, Copy)]
pub enum DynamicTileData<'a> {
    None,
    Geometry {
        bucket: &'a DynamicBucket,
        bucket_id: SimpleIdentity,
        bucket_index: usize,
        geometry: &'a BucketGeometry,
        layer: &'a DynamicEvaluatedLayer,
        render_passes: Passes,
    },
    Raster(RasterTile<'a>),
    Dem(&'a DemContents),
}

impl DynamicTileData<'_> {
    #[must_use]
    pub fn is_some(&self) -> bool {
        !matches!(self, Self::None)
    }

    #[must_use]
    pub fn render_passes(&self) -> Passes {
        match *self {
            Self::Geometry { render_passes, .. } => render_passes,
            Self::None | Self::Raster(_) | Self::Dem(_) => Passes::EMPTY,
        }
    }

    pub(crate) fn made_from(&self, mask: &crate::tile_store::tile_mask::TileMask) -> Option<MadeFrom> {
        match *self {
            Self::None => None,
            Self::Geometry { bucket, bucket_id, .. } => Some((bucket_id, [bucket.held.revision(), 0])),
            Self::Raster(RasterTile::Tile(r)) => Some(r.stamp(mask)),
            Self::Raster(RasterTile::Image(i)) => Some(i.stamp()),
            Self::Dem(d) => Some(d.stamp(mask)),
        }
    }
}

/// A frame tile as a [`DynamicLayerInstance`] sees it.
#[derive(Clone, Copy)]
pub struct DynamicFrameTile<'a> {
    tile: &'a RenderTile,
    wrap: i16,
    data: DynamicTileData<'a>,
    placement_version: u64,
    placement_states: &'a [DynamicPlacementState],
}

impl<'a> DynamicFrameTile<'a> {
    #[must_use]
    pub fn render_tile(&self) -> &'a RenderTile {
        self.tile
    }

    /// Whether only the sun sees this tile. Skip all camera draws for it.
    #[must_use]
    pub fn shadow_only(&self) -> bool {
        self.tile.shadow_only
    }

    #[must_use]
    pub fn id(&self) -> OverscaledTileID {
        self.tile.overscaled_tile_id()
    }

    #[must_use]
    pub fn draw_id(&self) -> OverscaledTileID {
        OverscaledTileID { wrap: self.wrap, ..self.id() }
    }

    #[must_use]
    pub fn data(&self) -> DynamicTileData<'a> {
        self.data
    }

    #[must_use]
    pub fn placement_version(&self) -> u64 {
        self.placement_version
    }

    #[must_use]
    pub fn placement_states(&self) -> &'a [DynamicPlacementState] {
        self.placement_states
    }

    #[must_use]
    pub fn render_passes(&self) -> Passes {
        self.data.render_passes()
    }

    #[must_use]
    pub fn has_data_for_pass(&self, pass: Pass) -> bool {
        self.data.render_passes().contains(pass)
    }

    #[must_use]
    pub(crate) fn made_from(&self) -> Option<MadeFrom> {
        self.data.made_from(&self.tile.mask)
    }
}

/// Context passed to [`DynamicLayerInstance::evaluate`].
pub struct DynamicEvaluateCx<'a> {
    pub values: &'a DynamicLayerValues,
    pub parameters: &'a PropertyEvaluationParameters,
    pub evaluated: &'a mut DynamicEvaluatedLayer,
}

impl DynamicEvaluateCx<'_> {
    /// The frame's time, from the host's clock; `None` in still modes.
    #[must_use]
    pub fn time_point(&self) -> Option<Instant> {
        self.parameters.now
    }
}

/// Context passed to [`DynamicLayerInstance::update`].
pub struct DynamicUpdateCx<'a, 'p> {
    pub values: &'a DynamicLayerValues,
    pub parameters: &'a mut LayerUpdateParameters<'p>,
    picked: &'a mut Vec<OverscaledTileID>,
    picks_tiles: bool,
    elevation_bounds: &'a mut (f32, f32),
}

impl DynamicUpdateCx<'_, '_> {
    #[must_use]
    pub fn source_max_zoom(&self) -> Option<u8> {
        self.parameters.source.and_then(RenderSource::max_zoom)
    }

    pub fn pick_tiles(&mut self, tiles: impl IntoIterator<Item = OverscaledTileID>) {
        if !self.picks_tiles {
            return;
        }
        self.picked.clear();
        self.picked.extend(tiles);
        self.picked.sort();
        self.picked.dedup();
    }

    /// Reports conservative `(min_elevation, max_elevation)` bounds in meters
    /// relative to ground for the geometry this layer will draw in the frame.
    pub fn set_elevation_bounds(&mut self, min_elevation: f32, max_elevation: f32) {
        if min_elevation.is_finite() && max_elevation.is_finite() {
            *self.elevation_bounds = (min_elevation.min(max_elevation), max_elevation.max(min_elevation));
        }
    }
}

/// Context passed to [`DynamicLayerInstance::tile`].
pub struct DynamicTileCx<'a, 'f> {
    pub base: &'a RenderLayerBase,
    pub values: &'a DynamicLayerValues,
    pub res: Resources<'a>,
    pub frame: &'a LayerFrame<'f>,
    /// The paint resources held for this layer.
    pub paint_resources: &'a PaintResources,
}

impl DynamicTileCx<'_, '_> {
    #[must_use]
    pub fn projection_variant(&self) -> ProjectionVariant {
        self.base.projection_variant
    }
}

/// Context passed to [`DynamicLayerInstance::prepare`].
pub struct DynamicPrepareCx<'a, 'f> {
    pub base: &'a mut RenderLayerBase,
    pub values: &'a DynamicLayerValues,
    pub tiles: &'a mut TileMap<Box<dyn Any>>,
    pub picked: &'a [OverscaledTileID],
    pub res: Resources<'a>,
    pub frame: &'a LayerFrame<'f>,
    pub images: &'a ImageStore,
    pub(crate) targets: Option<&'a mut SharedTargets>,
    /// The paint resources held for this layer.
    pub paint_resources: &'a PaintResources,
    style_image_version: u64,
}

impl DynamicPrepareCx<'_, '_> {
    #[must_use]
    pub fn projection_variant(&self) -> ProjectionVariant {
        self.base.projection_variant
    }

    #[must_use]
    pub fn style_image_version(&self) -> u64 {
        self.style_image_version
    }

    /// Records a style-image lookup so on-demand sprite providers resolve and
    /// upgrade it for this layer.
    pub fn record_image_dependency(&mut self, name: &str) {
        if self.images.owns_sprite(name) {
            self.base
                .image_dependencies
                .entry(name.to_owned())
                .and_modify(|want| want.merge(ImageType::Icon.into()))
                .or_insert(ImageType::Icon.into());
        }
    }

    pub fn style_image_texture(&mut self, name: &str) -> Option<Texture> {
        self.record_image_dependency(name);
        self.res.context.style_image_texture(self.res.gpu, self.images, name)
    }

    pub fn read_target(&mut self, name: &str) -> Option<Texture> {
        self.targets.as_deref_mut()?.read(&self.base.style.base().id, name)
    }

    /// Size and channel precision of the resolved destination for main draws.
    #[must_use]
    pub fn destination_info(&self) -> (Size, TextureChannelDataType) {
        self.base
            .route
            .and_then(|target| self.targets.as_deref()?.info_at(target))
            .unwrap_or((self.frame.renderable_size, TextureChannelDataType::UnsignedByte))
    }

    /// Resolved pixel dimensions and channel precision of the declared shared
    /// target `name`, without recording a read dependency.
    #[must_use]
    pub fn target_info(&self, name: &str) -> Option<(Size, TextureChannelDataType)> {
        self.targets.as_deref()?.info(name)
    }

    /// Requests another frame on the next vsync (in continuous mode).
    pub fn request_repaint(&mut self) {
        self.base.evaluation.repaint = Repaint::Now;
    }

    /// Requests another frame after `delay` from the current frame's time point
    /// (in continuous mode; ignored in still modes where `frame.time_point()` is `None`).
    pub fn request_repaint_after(&mut self, delay: Duration) {
        if delay.is_zero() {
            self.request_repaint();
            return;
        }
        let Some(now) = self.frame.time_point() else {
            return;
        };
        let Some(at) = now.checked_add(delay) else {
            return;
        };
        self.base.evaluation.repaint = self.base.evaluation.repaint.merge(Repaint::At(at));
    }

    #[must_use]
    pub fn tile_state(&self, tile_id: &OverscaledTileID) -> Option<&dyn Any> {
        self.tiles.get(tile_id).map(Box::as_ref)
    }

    pub fn tile_state_mut(&mut self, tile_id: &OverscaledTileID) -> Option<&mut Box<dyn Any>> {
        self.tiles.get_mut(tile_id)
    }

    pub fn take_tile_changes(&mut self, tile_id: &OverscaledTileID) -> BucketChanges {
        self.tiles.entry(tile_id).map_or_else(BucketChanges::default, |mut entry| entry.take_changes())
    }
}

/// Context passed to [`DynamicLayerInstance::hit_frame`].
pub struct DynamicFrameQuery<'a> {
    values: &'a DynamicLayerValues,
    view: &'a View,
    geometry: &'a [ScreenCoordinate],
    ground: Option<&'a TerrainElevation>,
}

impl<'a> DynamicFrameQuery<'a> {
    #[must_use]
    pub fn values(&self) -> &'a DynamicLayerValues {
        self.values
    }

    #[must_use]
    pub fn view(&self) -> &'a View {
        self.view
    }

    #[must_use]
    pub fn geometry(&self) -> &'a [ScreenCoordinate] {
        self.geometry
    }

    #[must_use]
    pub fn ground(&self, tile: UnwrappedTileID) -> Option<TileGround<'a>> {
        self.ground.map(|ground| TileGround::new(ground, tile))
    }
}

/// Context passed to [`DynamicLayerHandler::build_bucket`] on tile workers.
pub struct DynamicBuildCx<'a> {
    layers: &'a [Arc<DynamicEvaluatedLayer>],
    parameters: &'a BucketParameters,
    first_load: bool,
    tile_layers: &'a dyn LayerSource,
    selected_features: &'a [usize],
    feature_index: &'a mut FeatureIndexBuilder,
    available_images: Option<&'a VecSet<String>>,
    unavailable_images: Option<&'a UnavailableImages>,
    image_dependencies: Option<&'a mut ImageDependencies>,
    binders: LayerBinders<DynamicPaintBinders>,
    layer_resources: Option<&'a VecMap<LayoutResourceKey, Option<Arc<LayoutResource>>>>,
}

impl<'a> DynamicBuildCx<'a> {
    #[must_use]
    pub fn layers(&self) -> &'a [Arc<DynamicEvaluatedLayer>] {
        self.layers
    }

    #[must_use]
    pub fn tile(&self) -> OverscaledTileID {
        self.parameters.tile_id
    }

    /// The tile's zoom level.
    #[must_use]
    pub fn zoom(&self) -> f64 {
        f64::from(self.tile().overscaled_z)
    }

    #[must_use]
    pub fn canonical(&self) -> &'a CanonicalTileID {
        &self.parameters.tile_id.canonical
    }

    /// The style's global state, which `global-state` expressions read.
    #[must_use]
    pub fn global_state(&self) -> Option<&'a Arc<GlobalStateMap>> {
        self.parameters.global_state.as_ref()
    }

    /// Evaluation parameters for layout properties: the tile's zoom and the
    /// style's global state.
    #[must_use]
    pub fn parameters(&self) -> PropertyEvaluationParameters {
        let mut parameters = PropertyEvaluationParameters::new(self.zoom());
        parameters.global_state = self.global_state().cloned();
        parameters.canonical = Some(*self.canonical());
        parameters
    }

    #[must_use]
    pub fn world(&self) -> &'a WorldMapping {
        &self.parameters.world
    }

    #[must_use]
    pub fn mode(&self) -> MapMode {
        self.parameters.mode
    }

    #[must_use]
    pub fn pixel_ratio(&self) -> f32 {
        self.parameters.pixel_ratio
    }

    #[must_use]
    pub fn first_load(&self) -> bool {
        self.first_load
    }

    pub fn source_layer(&self) -> Result<TileLayer<'a>, Error> {
        source_layer(self.tile_layers, &self.layers[0].style.source_layer)
    }

    /// Indexes of the source layer's features that passed the leader's filter.
    #[must_use]
    pub fn selected_features(&self) -> &'a [usize] {
        self.selected_features
    }

    /// Returns the resolved compact layout resource for `(kind, url)`; `None`
    /// if it was not requested, refused, or failed.
    #[must_use]
    pub fn layer_resource(&self, kind: u32, url: &str, origin: UrlOrigin) -> Option<&'a Arc<LayoutResource>> {
        let layer_type = self.layers.first()?.style.type_name();
        let key = LayoutResourceKey::new(layer_type, kind, url, origin);
        self.layer_resources?.get(&key)?.as_ref()
    }

    /// Populates all layers' dynamic paint binders for `feature` (at
    /// `feature_index`) up to `vertex_count`.
    pub fn populate_binders(&mut self, feature_index: usize, feature: &dyn GeometryTileFeature, vertex_count: usize) {
        static NO_SECTION: Value = Value::Null;
        let positions = ImagePositions::default();
        self.binders.populate(
            crate::layer::binders::PopulateContext {
                feature,
                length: vertex_count,
                index: feature_index,
                pattern_positions: &positions,
                pattern_dependencies: None,
                canonical: &self.parameters.tile_id.canonical,
                world: &self.parameters.world,
                formatted_section: &NO_SECTION,
            },
            None,
        );
    }

    /// The style's available images, present when the layer reads style images.
    #[must_use]
    pub fn available_images(&self) -> Option<&'a VecSet<String>> {
        self.available_images
    }

    /// Collector for missing image references observed by `["image", ...]`
    /// expressions, present when the layer reads style images.
    #[must_use]
    pub fn unavailable_images(&self) -> Option<&'a UnavailableImages> {
        self.unavailable_images
    }

    /// Records a style-image dependency for this tile, triggering
    /// `StyleImageMissing` when absent and relayout when added or updated.
    pub fn depend_on_image(&mut self, name: &str) {
        if let Some(deps) = self.image_dependencies.as_deref_mut() {
            deps.entry(name.to_owned()).or_insert(ImageType::Icon.into());
        }
    }

    /// Inserts `geometry` for `feature_index` into the tile's feature index.
    pub fn index_feature(&mut self, feature_index: usize, geometry: &GeometryCollection) {
        if let Some(leader) = self.layers.first() {
            self.feature_index.insert(geometry, feature_index, &leader.style.source_layer, &leader.style.id);
        }
    }

    /// Takes the populated binders to attach to the returned [`DynamicBucket`].
    #[must_use]
    pub fn take_binders(&mut self) -> LayerBinders<DynamicPaintBinders> {
        std::mem::take(&mut self.binders)
    }
}

/// Type-level hooks for a [`DynamicLayerType`], called on both the render
/// thread (`create_instance`, `tile_fade`, `query_radius`) and tile workers
/// (`decode_resource`, `build_bucket`).
pub trait DynamicLayerHandler: Send + Sync + 'static {
    fn create_instance(&self, values: &DynamicLayerValues) -> Box<dyn DynamicLayerInstance>;

    fn tile_fade(&self, _layer: &DynamicEvaluatedLayer) -> Duration {
        Duration::ZERO
    }

    /// Decodes `bytes`, the file at `url` (with plugin-defined format tag
    /// `kind`), into wire-native layout and draw data in `out`. Runs once per
    /// `(layer_type, kind, url)` on a worker (worker thread natively, Web
    /// Worker in the browser).
    fn decode_resource(
        &self,
        _kind: u32,
        _url: &str,
        _bytes: &[u8],
        _out: &mut ResourceDecodeBuilder,
    ) -> Result<(), Error> {
        Err(Error::failed("the layer type decodes no resources"))
    }

    fn build_bucket(&self, _cx: &mut DynamicBuildCx<'_>) -> Result<Option<DynamicBucket>, Error> {
        Ok(None)
    }

    fn query_radius(&self, _bucket: &DynamicBucket, _layer: &DynamicEvaluatedLayer) -> f32 {
        0.0
    }
}

/// Per-style-layer render-thread state for a [`DynamicLayerType`].
pub trait DynamicLayerInstance: 'static {
    fn evaluate(&mut self, _cx: &mut DynamicEvaluateCx<'_>) -> Evaluation {
        Evaluation::TRANSLUCENT
    }

    fn surface_shading(
        &mut self,
        _values: &DynamicLayerValues,
        _frame: &LayerFrame<'_>,
    ) -> Option<&mut dyn SurfaceShading> {
        None
    }

    fn update(&mut self, _cx: &mut DynamicUpdateCx<'_, '_>, _tiles: &[DynamicFrameTile<'_>]) {}

    fn keeps(&self, _values: &DynamicLayerValues, _tile_state: &dyn Any) -> bool {
        true
    }

    fn tile(
        &mut self,
        _cx: &mut DynamicTileCx<'_, '_>,
        _tile: &DynamicFrameTile<'_>,
        _previous: Option<Box<dyn Any>>,
    ) -> Option<Box<dyn Any>> {
        None
    }

    fn prepare(&mut self, _cx: &mut DynamicPrepareCx<'_, '_>, _tiles: &[DynamicFrameTile<'_>], _out: &mut Draws) {}

    fn lend(&mut self, _at: LendAt, _lent: Lent<'_>) {}

    fn hit(
        &self,
        _values: &DynamicLayerValues,
        _region: &QueryRegion<'_>,
        _feature: &dyn GeometryTileFeature,
        _geometry: mln_style::feature::GeometryRef<'_>,
        _feature_state: &FeatureState,
    ) -> Hit {
        Hit::Miss
    }

    fn hit_frame(&self, _query: &DynamicFrameQuery<'_>, _hits: &mut Vec<Feature>) {}
}

// ---------------------------------------------------------------------------
// DynamicLayerType & layout
// ---------------------------------------------------------------------------

struct DynamicLayerTypeInner {
    config: DynamicLayerConfig,
    handler: Arc<dyn DynamicLayerHandler>,
}

/// A validated, reference-counted dynamic engine layer type.
#[derive(Clone)]
pub struct DynamicLayerType(Arc<DynamicLayerTypeInner>);

impl DynamicLayerType {
    /// Creates a [`DynamicLayerType`] from `config` and `handler`.
    #[must_use]
    pub fn new(config: DynamicLayerConfig, handler: Arc<dyn DynamicLayerHandler>) -> Self {
        DynamicLayerType(Arc::new(DynamicLayerTypeInner { config, handler }))
    }

    /// Whether `a` and `b` refer to the same dynamic layer type definition.
    #[must_use]
    pub fn ptr_eq(a: &Self, b: &Self) -> bool {
        Arc::ptr_eq(&a.0, &b.0)
    }

    /// Stable identity of this layer type allocation, for resource cache keys.
    pub(crate) fn identity(&self) -> usize {
        Arc::as_ptr(&self.0).addr()
    }

    pub(crate) fn handler(&self) -> &dyn DynamicLayerHandler {
        &*self.0.handler
    }

    #[must_use]
    pub fn config(&self) -> &DynamicLayerConfig {
        &self.0.config
    }

    #[must_use]
    pub fn style_type(&self) -> &DynamicStyleLayerType {
        &self.0.config.style
    }

    fn has_tiles(&self) -> bool {
        self.0.config.style.info().source != SourceKind::None
    }
}

/// Records in `dependencies` the files that the layout resource properties
/// of `leader`, a group's leader, name for its `selected` features.
fn record_layout_resources(
    leader: &DynamicEvaluatedLayer,
    tile_layer: &TileLayer<'_>,
    selected: &[usize],
    parameters: &PropertyEvaluationParameters,
    context: &EvaluationContext<'_>,
    dependencies: &mut VecSet<LayoutResourceKey>,
) -> Result<(), Error> {
    let style = &leader.style;
    let layer_type = style.dynamic_type();
    let type_name = layer_type.name();
    let mut record = |kind: u32, url: String, origin: UrlOrigin| {
        if !url.is_empty() {
            dependencies.insert(LayoutResourceKey::new(type_name, kind, url, origin));
        }
    };
    let mut per_feature = Vec::new();
    for (slot, desc) in layer_type.layout_properties().iter().enumerate() {
        let Some(spec) = desc.resource else { continue };
        if !spec.usage.lays_out() {
            continue;
        }
        let Some(prop) = style.layout.get(slot) else { continue };
        let DynamicPropertyValue::String(value) = prop else { continue };
        let DynamicDefault::String(default) = &desc.default else { continue };
        let evaluated = Evaluated::plain(value, parameters, default.as_ref().to_owned());
        let origin = prop.url_origin();
        if let Some(url) = evaluated.constant() {
            record(spec.kind, url, origin);
        } else if value.as_expression().is_some_and(|expr| expr.is_feature_constant()) {
            record(spec.kind, evaluated.evaluate(context), origin);
        } else {
            per_feature.push((spec.kind, evaluated, origin));
        }
    }
    if per_feature.is_empty() {
        return Ok(());
    }
    for &index in selected {
        let feature = tile_layer.feature(index)?;
        let feature_cx = EvaluationContext { feature: Some(&feature), ..*context };
        for (kind, evaluated, origin) in &per_feature {
            record(*kind, evaluated.evaluate(&feature_cx), *origin);
        }
    }
    Ok(())
}

struct DynamicLayout {
    layer_type: DynamicLayerType,
    layers: Vec<Arc<DynamicEvaluatedLayer>>,
    selected_features: Vec<usize>,
}

fn new_layer_binders(layers: &[Arc<DynamicEvaluatedLayer>], zoom: f32) -> LayerBinders<DynamicPaintBinders> {
    let mut layer_binders = Vec::with_capacity(layers.len());
    for layer in layers {
        if !layer_binders.iter().any(|(id, _): &(String, DynamicPaintBinders)| *id == layer.style.id) {
            layer_binders.push((
                layer.style.id.clone(),
                DynamicPaintBinders::new_for_type(layer.style.dynamic_type(), &layer.paint, zoom),
            ));
        }
    }
    LayerBinders::from_layers(layer_binders)
}

impl ErasedLayout for DynamicLayout {
    fn needs_resources(&self) -> bool {
        self.layer_type.style_type().lays_out_resources()
    }

    fn build(
        self: Box<Self>,
        resolved: Option<&Resolved>,
        tile_layers: &TileLayers<'_>,
        built: &mut Built,
        parameters: &BucketParameters,
        available_images: &VecSet<String>,
        first_load: bool,
    ) -> Result<(), Error> {
        let DynamicLayout { layer_type, layers, selected_features } = *self;
        let zoom = f32::from(parameters.tile_id.overscaled_z);
        let reads_style_images = layer_type.config().reads_style_images;
        let mut cx = DynamicBuildCx {
            layers: &layers,
            parameters,
            first_load,
            tile_layers,
            selected_features: &selected_features,
            feature_index: &mut built.feature_index,
            available_images: reads_style_images.then_some(available_images),
            unavailable_images: reads_style_images.then_some(&built.unavailable_images),
            image_dependencies: reads_style_images.then_some(&mut built.image_dependencies),
            binders: new_layer_binders(&layers, zoom),
            layer_resources: resolved.map(|r| &r.layer_resources),
        };
        let Some(mut bucket) = (match layer_type.handler().build_bucket(&mut cx) {
            Ok(bucket) => bucket,
            Err(err) => {
                tracing::error!(
                    target: crate::log_target::PARSE_TILE,
                    layer_type = layer_type.style_type().name(),
                    tile_id = %parameters.tile_id,
                    error = %err,
                    "plugin layer tile geometry build failed"
                );
                return Ok(());
            }
        }) else {
            return Ok(());
        };
        if let Some(leader) = layers.first() {
            bucket.bucket_leader_id = leader.style.id.clone();
        }
        let mut by_id: VecMap<String, Arc<dyn ErasedEvaluatedLayer>> = VecMap::new();
        for layer in &layers {
            by_id.entry(layer.style.id.clone()).or_insert_with(|| Arc::<DynamicEvaluatedLayer>::clone(layer));
        }
        built.buckets.add(Box::new(Stored::new(bucket)), by_id);
        Ok(())
    }
}

fn find_laid_dynamic<'a>(
    contents: &'a GeometryContents,
    index: usize,
    layer_type: &DynamicLayerType,
) -> Option<DynamicTileData<'a>> {
    let laid = contents.result.layer_render_data.laid(index)?;
    let bucket = laid.bucket.downcast_ref::<DynamicBucket>()?;
    let layer = DynamicEvaluatedLayer::recover_ref(laid.layer)?;
    if !DynamicLayerType::ptr_eq(&layer.layer_type, layer_type) {
        return None;
    }
    Some(DynamicTileData::Geometry {
        bucket,
        bucket_id: laid.bucket.id(),
        bucket_index: laid.bucket_index,
        geometry: &contents.bucket_geometry,
        layer,
        render_passes: layer.render_passes,
    })
}

fn find_dynamic_tile_data<'a>(
    content: TileContent<'a>,
    layer_id: &str,
    layer_type: &DynamicLayerType,
) -> Option<(DynamicTileData<'a>, ViewPlace)> {
    match layer_type.style_type().info().source {
        SourceKind::None | SourceKind::Any => None,
        SourceKind::Geometry => {
            let TileContent::Tile(contents) = content else { return None };
            let geometry = contents.geometry()?;
            let index = geometry.result.layer_render_data.find(layer_id)?;
            Some((find_laid_dynamic(geometry, index, layer_type)?, ViewPlace::Laid(index)))
        }
        SourceKind::Raster => {
            let data = match content {
                TileContent::Tile(Contents::Raster(r)) => DynamicTileData::Raster(RasterTile::Tile(r)),
                TileContent::Image(i) => DynamicTileData::Raster(RasterTile::Image(i)),
                TileContent::Tile(_) => return None,
            };
            Some((data, ViewPlace::Own))
        }
        SourceKind::RasterDem => match content {
            TileContent::Tile(Contents::Dem(d)) => Some((DynamicTileData::Dem(d), ViewPlace::Own)),
            _ => None,
        },
    }
}

fn dynamic_tile_data_at<'a>(
    content: TileContent<'a>,
    place: ViewPlace,
    layer_type: &DynamicLayerType,
) -> Option<DynamicTileData<'a>> {
    match (layer_type.style_type().info().source, place) {
        (SourceKind::Geometry, ViewPlace::Laid(index)) => {
            let TileContent::Tile(contents) = content else { return None };
            find_laid_dynamic(contents.geometry()?, index, layer_type)
        }
        (SourceKind::Raster, ViewPlace::Own) => match content {
            TileContent::Tile(Contents::Raster(r)) => Some(DynamicTileData::Raster(RasterTile::Tile(r))),
            TileContent::Image(i) => Some(DynamicTileData::Raster(RasterTile::Image(i))),
            TileContent::Tile(_) => None,
        },
        (SourceKind::RasterDem, ViewPlace::Own) => match content {
            TileContent::Tile(Contents::Dem(d)) => Some(DynamicTileData::Dem(d)),
            _ => None,
        },
        _ => None,
    }
}

impl ErasedLayerType for DynamicLayerType {
    fn style(&self) -> Arc<dyn ErasedStyleLayerType> {
        Arc::new(self.style_type().clone())
    }

    fn fades_tiles(&self) -> bool {
        self.config().participates_in_placement
    }

    fn places(&self) -> bool {
        self.config().participates_in_placement
    }

    fn tile_fade(&self, layer: &Arc<dyn ErasedEvaluatedLayer>) -> Duration {
        let Some(layer) = DynamicEvaluatedLayer::recover(layer) else {
            return Duration::ZERO;
        };
        if !DynamicStyleLayerType::ptr_eq(layer.style.dynamic_type(), self.style_type()) {
            return Duration::ZERO;
        }
        self.handler().tile_fade(&layer)
    }

    fn create_render_layer(&self, style: &Arc<dyn ErasedLayerStyle>) -> Option<Box<dyn RenderLayer>> {
        let style = DynamicLayerStyle::recover(style)?;
        if !DynamicStyleLayerType::ptr_eq(style.dynamic_type(), self.style_type()) {
            return None;
        }
        Some(DynamicHosted::boxed(style, self.clone()))
    }

    fn needs_resources(&self, _group: &[Arc<dyn ErasedEvaluatedLayer>]) -> bool {
        self.style_type().lays_out_resources()
    }

    fn create_layout(
        &self,
        group: &[Arc<dyn ErasedEvaluatedLayer>],
        parameters: LayoutParameters<'_>,
    ) -> Result<Option<Box<dyn ErasedLayout>>, Error> {
        if self.style_type().info().source != SourceKind::Geometry || self.config().data_only {
            return Ok(None);
        }
        let mut layers: Vec<Arc<DynamicEvaluatedLayer>> = Vec::with_capacity(group.len());
        for layer in group {
            let recovered = DynamicEvaluatedLayer::recover(layer)
                .filter(|l| DynamicLayerType::ptr_eq(&l.layer_type, self))
                .ok_or_else(|| {
                    Error::failed(format!(
                        "a {} layer in a group of {} layers",
                        layer.style().type_name(),
                        self.style_type().name()
                    ))
                })?;
            layers.push(recovered);
        }
        let Some(leader) = layers.first() else {
            return Ok(None);
        };
        let tile_layer = source_layer(parameters.tile_layers, &leader.style.source_layer)?;
        let bp = parameters.bucket_parameters;
        let zoom = f64::from(bp.tile_id.overscaled_z);
        let filter_context = EvaluationContext::new(zoom)
            .with_canonical_tile_id(Some(&bp.tile_id.canonical))
            .with_world(Some(&bp.world))
            .with_global_state(bp.global_state.as_deref());
        let filter = &leader.style.filter;
        let selected_mask = parameters.filter_groups.select(
            &leader.style.source_layer,
            &tile_layer,
            filter,
            &filter_context,
            |feature| filter.evaluate(&EvaluationContext { feature: Some(feature), ..filter_context }),
        );
        let selected_features = if let Some(mask) = selected_mask {
            mask.candidates(tile_layer.len()).filter(|&i| !tile_layer.is_dropped(i)).collect()
        } else {
            let mut selected_features = Vec::new();
            for i in 0..tile_layer.len() {
                if tile_layer.is_dropped(i) {
                    continue;
                }
                if filter.evaluate(&EvaluationContext { feature: Some(&tile_layer.feature(i)?), ..filter_context }) {
                    selected_features.push(i);
                }
            }
            selected_features
        };
        if self.style_type().lays_out_resources() {
            let mut eval_params = PropertyEvaluationParameters::new(zoom);
            eval_params.global_state = bp.global_state.clone();
            eval_params.canonical = Some(bp.tile_id.canonical);
            record_layout_resources(
                leader,
                &tile_layer,
                &selected_features,
                &eval_params,
                &filter_context,
                parameters.layer_resource_dependencies,
            )?;
        }
        Ok(Some(Box::new(DynamicLayout { layer_type: self.clone(), layers, selected_features })))
    }

    fn query_radius(&self, contents: &GeometryContents, layer: &Arc<dyn ErasedEvaluatedLayer>) -> f32 {
        let Some(layer) = DynamicEvaluatedLayer::recover(layer) else {
            return 0.0;
        };
        if !DynamicLayerType::ptr_eq(&layer.layer_type, self) {
            return 0.0;
        }
        let Some(index) = contents.result.layer_render_data.find(&layer.style.id) else {
            return 0.0;
        };
        let Some(DynamicTileData::Geometry { bucket, .. }) = find_laid_dynamic(contents, index, self) else {
            return 0.0;
        };
        self.handler().query_radius(bucket, &layer)
    }

    fn read_evaluated(&self, r: &mut Reader<'_>) -> Option<Arc<dyn ErasedEvaluatedLayer>> {
        let style = shared::read::<SharedLayer>(r)?;
        let Some(style) = DynamicLayerStyle::recover(&style) else {
            return r.fail("evaluated values of a non-dynamic layer");
        };
        if !DynamicStyleLayerType::ptr_eq(style.dynamic_type(), self.style_type()) {
            return r.fail("evaluated values of another dynamic layer type");
        }
        let paint = DynamicEvaluatedPaint::read(r)?;
        if paint.values.len() != self.style_type().paint_properties().len() {
            return r.fail("dynamic evaluated paint count mismatch");
        }
        Some(Arc::new(DynamicEvaluatedLayer { style, paint, render_passes: Wire::read(r)?, layer_type: self.clone() }))
    }

    fn read_bucket(&self, r: &mut Reader<'_>) -> Option<Box<dyn ErasedBucket>> {
        if self.style_type().info().source != SourceKind::Geometry {
            return r.fail("a bucket of a dynamic layer type without geometry");
        }
        Some(Box::new(Stored::new(DynamicBucket::read(r)?)))
    }

    fn dynamic(&self) -> Option<&DynamicLayerType> {
        Some(self)
    }
}

// ---------------------------------------------------------------------------
// DynamicHosted (RenderLayer implementation)
// ---------------------------------------------------------------------------

enum DynamicDrawsFor<'d> {
    Map(&'d mut SharedTargets),
    Drape(&'d mut Draws, &'d OverscaledTileID),
}

/// Engine-side host of a [`DynamicLayerInstance`], implementing [`RenderLayer`].
pub(crate) struct DynamicHosted {
    layer_type: DynamicLayerType,
    base: RenderLayerBase,
    values: DynamicLayerValues,
    tiles: TileMap<Box<dyn Any>>,
    picked: Vec<OverscaledTileID>,
    draws: Draws,
    instance: Box<dyn DynamicLayerInstance>,
    paint_resources: PaintResources,
    /// The revision of `paint_resources` that the tiles' values were made
    /// with.
    paint_revision: (u64, u64),
    /// The effective style-image version at which `base.image_dependencies`
    /// was collected. Keeping dependencies across frames of the same version
    /// lets plugins cache misses and lets cached terrain drapes skip
    /// `prepare()` without cancelling in-flight sprite fetches.
    image_dependencies_version: Option<u64>,
    /// Per-layer offset added to `ImageStore::images_version()` when a style
    /// or evaluated paint change clears `base.image_dependencies`, prompting
    /// miss-caching plugins to re-declare their active images on the next
    /// `prepare()`.
    image_dependencies_epoch: u64,
    offscreen_eviction_epoch: u64,
    retain_offscreen: bool,
    frame_tiles: Vec<DynamicFrameTile<'static>>,
}

impl DynamicHosted {
    fn new(style: Arc<DynamicLayerStyle>, layer_type: DynamicLayerType) -> Self {
        let (base, values) = DynamicLayerValues::new(style, layer_type.clone());
        let instance = layer_type.handler().create_instance(&values);
        DynamicHosted {
            layer_type,
            base,
            values,
            tiles: TileMap::default(),
            picked: Vec::new(),
            draws: Draws::default(),
            instance,
            paint_resources: PaintResources::default(),
            paint_revision: (0, 0),
            image_dependencies_version: None,
            image_dependencies_epoch: 0,
            offscreen_eviction_epoch: 0,
            retain_offscreen: true,
            frame_tiles: Vec::new(),
        }
    }

    fn reset_image_dependencies(&mut self) {
        if !self.base.image_dependencies.is_empty() {
            self.base.image_dependencies.clear();
            self.image_dependencies_version = None;
            self.image_dependencies_epoch = self.image_dependencies_epoch.wrapping_add(1);
        }
    }

    fn boxed(style: Arc<DynamicLayerStyle>, layer_type: DynamicLayerType) -> Box<dyn RenderLayer> {
        Box::new(Self::new(style, layer_type))
    }

    fn use_projection_variant(&mut self, variant: ProjectionVariant) {
        if variant != self.base.projection_variant {
            self.base.projection_variant = variant;
            self.retire_draws();
        }
    }

    fn retire_draws(&mut self) {
        self.tiles.retire();
        self.draws.clear();
    }

    fn ready_tiles(
        &mut self,
        gpu: &mut dyn Gpu,
        context: &mut Context,
        frame: &LayerFrame<'_>,
        tiles: &[DynamicFrameTile<'_>],
    ) {
        let DynamicHosted { layer_type, base, values, tiles: map, instance, paint_resources, paint_revision, .. } =
            self;
        // A tile's value may hold what the layer made of its layer-level
        // resources, which the tile makes again once they change.
        if paint_resources.revision() != *paint_revision {
            *paint_revision = paint_resources.revision();
            map.retire();
        }
        if !layer_type.has_tiles() {
            for (_, mut entry) in map.entries() {
                if entry.get().is_some_and(|value| !instance.keeps(values, value.as_ref())) {
                    entry.retire();
                }
            }
            return;
        }
        for tile in tiles {
            let Some(mut entry) = map.entry(&tile.id()) else { continue };
            entry.show(tile.made_from());
            if entry.get().is_some_and(|value| !instance.keeps(values, value.as_ref())) {
                entry.retire();
            }
            if entry.get().is_none() && tile.data().is_some() {
                entry.take_changes();
                let previous = entry.take_previous();
                let res = Resources::new(&mut *gpu, &mut *context);
                let mut cx = DynamicTileCx { base, values, res, frame, paint_resources };
                entry.set(instance.tile(&mut cx, tile, previous));
            }
        }
    }

    fn draw(
        &mut self,
        gpu: &mut dyn Gpu,
        parameters: &mut PaintParameters<'_>,
        tiles: &[DynamicFrameTile<'_>],
        occluders: &[UnwrappedTileID],
        into: DynamicDrawsFor<'_>,
        images: &ImageStore,
    ) {
        if self.values.evaluated.render_passes.is_empty() {
            match into {
                DynamicDrawsFor::Map(_) => self.draws.begin(),
                DynamicDrawsFor::Drape(draws, _) => draws.begin(),
            }
            return;
        }
        let frame = parameters.frame();
        self.ready_tiles(gpu, parameters.context, &frame, tiles);
        let style_image_version = images.images_version().wrapping_add(self.image_dependencies_epoch);
        if self.image_dependencies_version != Some(style_image_version) {
            self.base.image_dependencies.clear();
            self.image_dependencies_version = Some(style_image_version);
        }
        let DynamicHosted { base, values, tiles: map, picked, draws, instance, paint_resources, .. } = self;
        let (draws, picked, targets) = match into {
            DynamicDrawsFor::Map(targets) => (draws, &picked[..], Some(targets)),
            DynamicDrawsFor::Drape(draws, tile) => (draws, std::slice::from_ref(tile), None),
        };
        draws.begin();
        let res = Resources::new(&mut *gpu, &mut *parameters.context);
        let mut cx = DynamicPrepareCx {
            base,
            values,
            tiles: map,
            picked,
            res,
            frame: &frame,
            images,
            targets,
            paint_resources,
            style_image_version,
        };
        instance.prepare(&mut cx, tiles, draws);
        crate::layer::render_layer::finish_layer_draws(
            draws,
            gpu,
            parameters,
            tiles.iter().filter(|t| !t.tile.shadow_only).map(|tile| tile.draw_id().to_unwrapped()),
            occluders,
        );
    }

    fn lend_commands(
        instance: &mut dyn DynamicLayerInstance,
        gpu: &mut dyn Gpu,
        parameters: &mut PaintParameters<'_>,
        at: LendAt,
    ) {
        crate::layer::render_layer::lend_layer_commands(gpu, parameters, at, |lent| instance.lend(at, lent));
    }
}

impl RenderLayer for DynamicHosted {
    fn base(&self) -> &RenderLayerBase {
        &self.base
    }

    fn tile_order(&self) -> TileOrder {
        self.layer_type.config().tile_order
    }

    fn renders_source(&self) -> bool {
        !self.layer_type.config().data_only
    }

    fn restyle(&mut self, parameters: &TransitionParameters, style: &Arc<dyn ErasedLayerStyle>) {
        self.retire_draws();
        self.reset_image_dependencies();
        if let Some(recovered) = DynamicLayerStyle::recover(style)
            && DynamicStyleLayerType::ptr_eq(recovered.dynamic_type(), self.layer_type.style_type())
        {
            self.values.style = recovered;
            self.base.style = Arc::clone(style);
        }
        self.transition(parameters);
    }

    fn transition(&mut self, parameters: &TransitionParameters) {
        let prior = std::mem::take(&mut self.values.transitioning);
        self.values.transitioning = self.values.style.transitioned_paint(parameters, prior);
        self.base.style_dependencies =
            self.values.transitioning.dependencies() | self.values.style.base().members().dependencies();
    }

    fn evaluate(&mut self, parameters: &PropertyEvaluationParameters) {
        let mut evaluated = self.values.evaluate(parameters);
        let mut cx = DynamicEvaluateCx { values: &self.values, parameters, evaluated: &mut evaluated };
        let evaluation = self.instance.evaluate(&mut cx);
        if !self.base.image_dependencies.is_empty() && evaluated.paint != self.values.evaluated.paint {
            self.reset_image_dependencies();
        }
        self.base.passes = evaluation.passes();
        self.base.evaluation = evaluation;
        self.values.set_evaluated(&mut self.base, evaluated);
    }

    fn has_transition(&self) -> bool {
        self.values.transitioning.has_transition()
    }

    fn has_crossfade(&self) -> bool {
        false
    }

    fn update(&mut self, parameters: &mut LayerUpdateParameters<'_>) {
        let DynamicHosted {
            layer_type,
            base,
            values,
            tiles: map,
            picked,
            frame_tiles: stored_frame_tiles,
            instance,
            offscreen_eviction_epoch,
            retain_offscreen,
            ..
        } = self;
        *retain_offscreen = parameters.retain_offscreen;
        base.elevation_bounds = (0.0, 0.0);
        let picks_tiles = layer_type.config().picks_tiles;
        if !layer_type.has_tiles() {
            if !parameters.retain_offscreen {
                map.clear_offscreen();
            }
            let mut cx = DynamicUpdateCx {
                values,
                parameters,
                picked,
                picks_tiles,
                elevation_bounds: &mut base.elevation_bounds,
            };
            instance.update(&mut cx, &[]);
            return;
        }
        let start = parameters.found.len();
        let placement = parameters
            .placements
            .get_by_layer_type(layer_type.style_type().name())
            .and_then(|p| p.downcast_ref::<DynamicPlacement>());
        let mut frame_tiles: Vec<DynamicFrameTile<'_>> =
            crate::layer::render_layer::recycle_empty(std::mem::take(stored_frame_tiles));
        if let Some((source_tiles, order)) =
            parameters.tiles(layer_type.config().tile_order, base.evaluation.casts_shadow)
        {
            let layer_id = base.style.base().id.as_str();
            for &index in order {
                let Some(tile) = source_tiles.tile(index) else { continue };
                let found = source_tiles
                    .content(index)
                    .and_then(|content| find_dynamic_tile_data(content, layer_id, layer_type));
                let (data, view) = match found {
                    Some((data, place)) => (data, Some(place)),
                    None => (DynamicTileData::None, None),
                };
                let (placement_version, placement_states) = match (data, placement) {
                    (DynamicTileData::Geometry { bucket_id, .. }, Some(placement)) => {
                        placement.bucket_state(bucket_id, tile.id.wrap).unwrap_or((0, &[]))
                    }
                    _ => (0, &[][..]),
                };
                base.passes |= data.render_passes();
                frame_tiles.push(DynamicFrameTile {
                    tile,
                    wrap: tile.id.wrap,
                    data,
                    placement_version,
                    placement_states,
                });
                parameters.found.push(FoundTile { tile: index, view });
            }
        }
        base.set_found(start..parameters.found.len());
        let mut cx =
            DynamicUpdateCx { values, parameters, picked, picks_tiles, elevation_bounds: &mut base.elevation_bounds };
        instance.update(&mut cx, &frame_tiles);
        map.set_tiles_with_cache(frame_tiles.iter().map(DynamicFrameTile::id), parameters.retain_offscreen);
        crate::layer::render_layer::prune_evicted_offscreen(map, parameters, offscreen_eviction_epoch);
        *stored_frame_tiles = crate::layer::render_layer::recycle_empty(frame_tiles);
    }

    fn update_draws(
        &mut self,
        gpu: &mut dyn Gpu,
        parameters: &mut PaintParameters<'_>,
        source: Option<FrameSourceTiles<'_>>,
        targets: &mut SharedTargets,
        stores: FrameStores<'_>,
    ) {
        let stands = self.layer_type.config().terrain.stands() && parameters.ground.is_some();
        self.use_projection_variant(ProjectionVariant::new(parameters.view().is_globe(), stands));
        if !self.layer_type.has_tiles() {
            if self.layer_type.config().picks_tiles {
                self.tiles.set_tiles_with_cache(self.picked.iter().copied(), self.retain_offscreen);
            }
            if self.layer_type.config().picks_tiles && self.tiles.is_empty() {
                self.remove_frame_draws();
            } else {
                self.draw(gpu, parameters, &[], &[], DynamicDrawsFor::Map(targets), stores.images);
            }
            return;
        }
        let found_range = self.base.found();
        let placement = stores
            .placements
            .get_by_layer_type(self.layer_type.style_type().name())
            .and_then(|p| p.downcast_ref::<DynamicPlacement>());
        match source.map(|source| (source, source.found(found_range))) {
            Some((source, found)) if !found.is_empty() => {
                let mut tiles: Vec<DynamicFrameTile<'_>> =
                    crate::layer::render_layer::recycle_empty(std::mem::take(&mut self.frame_tiles));
                tiles.reserve(found.len());
                for &FoundTile { tile: index, view } in found {
                    let Some(render_tile) = source.tile(index) else { continue };
                    let data = source
                        .content(index)
                        .zip(view)
                        .and_then(|(content, place)| dynamic_tile_data_at(content, place, &self.layer_type))
                        .unwrap_or(DynamicTileData::None);
                    let (placement_version, placement_states) = match (data, placement) {
                        (DynamicTileData::Geometry { bucket_id, .. }, Some(placement)) => {
                            placement.bucket_state(bucket_id, render_tile.id.wrap).unwrap_or((0, &[]))
                        }
                        _ => (0, &[][..]),
                    };
                    tiles.push(DynamicFrameTile {
                        tile: render_tile,
                        wrap: render_tile.id.wrap,
                        data,
                        placement_version,
                        placement_states,
                    });
                }
                self.draw(gpu, parameters, &tiles, source.occluders(), DynamicDrawsFor::Map(targets), stores.images);
                self.frame_tiles = crate::layer::render_layer::recycle_empty(tiles);
            }
            _ => self.remove_frame_draws(),
        }
    }

    fn terrain(&self) -> OnTerrain {
        self.layer_type.config().terrain
    }

    fn geometry(&self) -> SceneGeometry {
        if self.layer_type.config().volume { SceneGeometry::Volume } else { SceneGeometry::Planar }
    }

    fn routes(&self) -> bool {
        !self.layer_type.config().volume
    }

    fn set_route(&mut self, route: Option<usize>) {
        self.base.route = route;
    }

    fn is_routed(&self) -> bool {
        self.base.route.is_some()
    }

    fn lends_in_pass(&self) -> bool {
        self.base.is_renderable && self.draws.lends(LendAt::Pass)
    }

    fn surface_shading(&mut self, frame: &LayerFrame<'_>) -> Option<&mut dyn SurfaceShading> {
        self.instance.surface_shading(&self.values, frame)
    }

    fn found(&self) -> Option<Range<usize>> {
        self.layer_type.has_tiles().then(|| self.base.found())
    }

    fn update_drape_draws(
        &mut self,
        gpu: &mut dyn Gpu,
        parameters: &mut PaintParameters<'_>,
        source: Option<FrameSourceTiles<'_>>,
        drape: DrapeTile<'_>,
        draws: &mut Draws,
    ) {
        if !self.layer_type.config().terrain.drapes() {
            debug_assert!(false, "a dynamic layer that doesn't drape in a drape");
            return;
        }
        self.use_projection_variant(ProjectionVariant::Mercator);
        if !self.layer_type.has_tiles() {
            if self.layer_type.config().picks_tiles {
                self.tiles.set_tiles(drape.tiles.iter().copied());
            }
            self.draw(gpu, parameters, &[], &[], DynamicDrawsFor::Drape(draws, &drape.tile), drape.stores.images);
            return;
        }
        let placement = drape
            .stores
            .placements
            .get_by_layer_type(self.layer_type.style_type().name())
            .and_then(|p| p.downcast_ref::<DynamicPlacement>());
        let mut tiles: Vec<DynamicFrameTile<'_>> =
            crate::layer::render_layer::recycle_empty(std::mem::take(&mut self.frame_tiles));
        let occluders: Vec<UnwrappedTileID> = match source {
            Some(source) => {
                let drape_id = drape.tile.to_unwrapped();
                let found = source.found(self.base.found());
                for (&FoundTile { tile: index, view }, render_tile, wrap) in
                    source.overlaps(found, drape_id, drape.globe)
                {
                    let data = source
                        .content(index)
                        .zip(view)
                        .and_then(|(content, place)| dynamic_tile_data_at(content, place, &self.layer_type))
                        .unwrap_or(DynamicTileData::None);
                    let (placement_version, placement_states) = match (data, placement) {
                        (DynamicTileData::Geometry { bucket_id, .. }, Some(placement)) => placement
                            .bucket_state(bucket_id, wrap)
                            .or_else(|| placement.bucket_state(bucket_id, render_tile.id.wrap))
                            .unwrap_or((0, &[])),
                        _ => (0, &[][..]),
                    };
                    tiles.push(DynamicFrameTile { tile: render_tile, wrap, data, placement_version, placement_states });
                }
                if source.occluders().is_empty() {
                    Vec::new()
                } else {
                    source.overlapping_occluders(drape_id, drape.globe).collect()
                }
            }
            None => Vec::new(),
        };
        if tiles.is_empty() {
            draws.clear();
        } else {
            self.draw(
                gpu,
                parameters,
                &tiles,
                &occluders,
                DynamicDrawsFor::Drape(draws, &drape.tile),
                drape.stores.images,
            );
        }
        self.frame_tiles = crate::layer::render_layer::recycle_empty(tiles);
    }

    fn mark_changed(&mut self, changed: &ChangedBuckets) {
        self.tiles.mark_changed(changed);
    }

    fn handle_wrap_jump(&mut self, wrap_delta: i16) {
        self.tiles.shift_wraps(wrap_delta);
    }

    fn update_paint_resources(
        &mut self,
        drawn: bool,
        retry_failed: bool,
        hold: &mut dyn FnMut(&DynamicLayerType, &[DrawResourceRef]) -> HeldResources,
    ) -> bool {
        if !drawn {
            self.paint_resources.clear();
            return true;
        }
        let style_type = self.layer_type.style_type();
        let mut wanted = Vec::new();
        for (slot, desc) in style_type.paint_properties().iter().enumerate() {
            let Some(spec) = desc.resource else {
                continue;
            };
            let url = self.values.evaluated.paint.get(slot).and_then(DynamicEvaluated::uniform_str);
            if let (Some(url), Ok(slot)) = (url.filter(|url| !url.is_empty()), u32::try_from(slot)) {
                wanted.push((slot, DrawResourceRef { kind: spec.kind, url: url.to_owned(), origin: UrlOrigin::Style }));
            }
        }
        let layer_type = &self.layer_type;
        self.paint_resources.update_paint(wanted, retry_failed, |refs| hold(layer_type, refs));
        self.paint_resources.paint_settled()
    }

    fn paint_resources_revision(&self) -> (u64, u64) {
        self.paint_resources.revision()
    }

    fn set_renderable(&mut self, renderable: bool) {
        self.base.is_renderable = renderable;
        if !renderable {
            self.tiles.clear_tiles();
            self.draws.clear();
        }
    }

    fn remove_all_draws(&mut self) {
        self.tiles.clear();
        self.draws.clear();
        self.frame_tiles = Vec::new();
    }

    fn remove_frame_draws(&mut self) {
        self.draws.clear();
    }

    fn clear_offscreen(&mut self) {
        self.tiles.clear_offscreen();
        self.draws.sweep_bindings();
    }

    fn main_group(&mut self) -> &mut crate::draw::draws::Group {
        self.draws.main()
    }

    fn frame_draws(&self) -> Option<&Draws> {
        self.base.is_renderable.then_some(&self.draws)
    }

    fn upload(
        &mut self,
        gpu: &mut dyn Gpu,
        context: &mut Context,
        clip_depth: Option<crate::draw::draws::ClipLayerDepth>,
    ) {
        if self.base.is_renderable {
            self.draws.upload(gpu, context, clip_depth);
        }
    }

    fn render_shadows(&mut self, gpu: &mut dyn Gpu, parameters: &mut PaintParameters<'_>, far: bool) {
        if self.base.is_renderable {
            self.draws.render_shadows(gpu, parameters, far);
        }
    }

    fn render(&mut self, gpu: &mut dyn Gpu, parameters: &mut PaintParameters<'_>, order: DrawOrder, routed: bool) {
        let DynamicHosted { base, draws, instance, .. } = self;
        if base.is_renderable && base.route.is_some() != routed {
            draws.skip(parameters, order);
        } else if base.is_renderable {
            let lends = draws.lends(LendAt::Pass) && parameters.pass_state.pass == Pass::Translucent;
            let mut lend_pass = |gpu: &mut dyn Gpu, parameters: &mut PaintParameters<'_>| {
                DynamicHosted::lend_commands(&mut **instance, gpu, parameters, LendAt::Pass);
            };
            draws.render(gpu, parameters, order, lends.then_some(&mut lend_pass));
        }
    }

    fn before_passes(&mut self, gpu: &mut dyn Gpu, parameters: &mut PaintParameters<'_>) {
        if self.base.is_renderable {
            self.draws.render_targets(gpu, parameters);
            if self.draws.lends(LendAt::BeforePasses) {
                DynamicHosted::lend_commands(&mut *self.instance, gpu, parameters, LendAt::BeforePasses);
            }
        }
    }

    fn hit(
        &self,
        region: &QueryRegion<'_>,
        feature: &dyn GeometryTileFeature,
        geometry: mln_style::feature::GeometryRef<'_>,
        feature_state: &FeatureState,
    ) -> Hit {
        self.instance.hit(&self.values, region, feature, geometry, feature_state)
    }

    fn hit_frame(
        &self,
        view: &View,
        geometry: &[ScreenCoordinate],
        ground: Option<&TerrainElevation>,
        hits: &mut Vec<Feature>,
    ) {
        if self.base.is_renderable {
            let ground = ground.filter(|_| self.layer_type.config().terrain != OnTerrain::Flat);
            let query = DynamicFrameQuery { values: &self.values, view, geometry, ground };
            self.instance.hit_frame(&query, hits);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::borrow::Cow;

    use mln_style::Style;
    use mln_style::crs::Crs;
    use mln_style::expression::Functions;
    use mln_style::feature::{Identifier, PropertyMap, Value as FeatureValue};
    use mln_style::geometry::FeatureType;
    use mln_style::layer::dynamic::{DynamicLayerDesc, DynamicPropertyDesc};
    use mln_style::layer::{LayerTypeInfo, PropertyScope};
    use mln_style::registry::StyleRegistry;

    use super::*;
    use crate::tile::TileData;

    struct StubFeature {
        id: Identifier,
        props: PropertyMap,
    }

    impl GeometryTileFeature for StubFeature {
        fn feature_type(&self) -> FeatureType {
            FeatureType::Point
        }
        fn value_ref(&self, key: &str) -> Option<mln_style::feature::ValueRef<'_>> {
            self.props.get(key).map(mln_style::feature::ValueRef::from)
        }
        fn properties(&self) -> Cow<'_, PropertyMap> {
            Cow::Borrowed(&self.props)
        }
        fn id(&self) -> Identifier {
            self.id.clone()
        }
    }

    fn binder_style_type() -> DynamicStyleLayerType {
        DynamicStyleLayerType::new(DynamicLayerDesc {
            info: LayerTypeInfo::borrowed("test:binder", SourceKind::Geometry, true),
            properties: vec![
                DynamicPropertyDesc {
                    name: Cow::Borrowed("radius"),
                    scope: PropertyScope::Paint,
                    data_driven: true,
                    default: DynamicDefault::Float(5.0),
                    attribute: Some("a_radius"),
                    paint_lays_out: false,
                    resource: None,
                    transitions: true,
                },
                DynamicPropertyDesc {
                    name: Cow::Borrowed("tint"),
                    scope: PropertyScope::Paint,
                    data_driven: true,
                    default: DynamicDefault::Color(Color::white()),
                    attribute: Some("a_tint"),
                    paint_lays_out: false,
                    resource: None,
                    transitions: true,
                },
                DynamicPropertyDesc {
                    name: Cow::Borrowed("opacity"),
                    scope: PropertyScope::Paint,
                    data_driven: false,
                    default: DynamicDefault::Float(1.0),
                    attribute: None,
                    paint_lays_out: false,
                    resource: None,
                    transitions: true,
                },
            ],
            reports_content_elevation: false,
        })
        .unwrap()
    }

    struct FnCx(Arc<Functions>);
    impl mln_wire::Context for FnCx {
        fn provide<'a>(&'a mut self, request: &mut mln_wire::Request<'a>) {
            request.give::<Functions>(&self.0);
        }
    }

    #[test]
    fn dynamic_paint_binders_populate_paint_feature_state_and_wire_roundtrip() {
        let style_type = binder_style_type();
        let types: [Arc<dyn ErasedStyleLayerType>; 1] = [Arc::new(style_type.clone())];
        let registry = Arc::new(StyleRegistry::new(Functions::with_builtins(), types, [], [], []));
        let style = Style::from_json(
            &registry,
            r##"{
                "version": 8,
                "sources": {},
                "layers": [{
                    "id": "b",
                    "type": "test:binder",
                    "source": "s",
                    "paint": {
                        "radius": ["case", ["boolean", ["feature-state", "active"], false], 20, ["get", "r"]],
                        "tint": "#ff0000"
                    }
                }]
            }"##,
        )
        .unwrap();
        let dyn_style = DynamicLayerStyle::recover(style.layer("b").unwrap().style()).unwrap();
        let mut uneval = dyn_style.untransitioned_paint();
        let default_eval = style_type.default_evaluated_paint();
        let evaluated =
            uneval.evaluate_with_previous(&style_type, &PropertyEvaluationParameters::new(4.0), &default_eval);

        let mut binders = DynamicPaintBinders::new_for_type(&style_type, &evaluated, 4.0);
        assert!(binders.depends_on_feature_state());
        assert_eq!(binders.interpolation_factor(0, 4.0), 0.0);

        let mut props = PropertyMap::new();
        props.insert("r".to_owned(), FeatureValue::Double(12.0));
        let feature = StubFeature { id: Identifier::Uint(7), props: props.clone() };
        let canonical = CanonicalTileID::new(4, 0, 0);
        let world = style.world();
        let positions = ImagePositions::default();
        binders.populate(&crate::layer::binders::PopulateContext {
            feature: &feature,
            length: 3,
            index: 0,
            pattern_positions: &positions,
            pattern_dependencies: None,
            canonical: &canonical,
            world: &world,
            formatted_section: &Value::Null,
        });
        assert_eq!(binders.statistics_max_f32(0), Some(12.0));

        // Feature state update rewrites the vertex buffer for feature id 7.
        let geo_feature = crate::tile::GeoJsonFeature {
            geometry: Some(geo_types::Geometry::Point(geo_types::Point::new(0i16, 0i16))),
            properties: Arc::new(props),
            id: Identifier::Uint(7),
        };
        let tile_data = TileData::Features(Arc::new(vec![geo_feature]));
        let tile_layer = tile_data.layer("pts").unwrap().unwrap();
        let mut state_map = FeatureState::new();
        state_map.insert("active".to_owned(), FeatureValue::Bool(true));
        let mut states = FeatureStates::default();
        states.insert("7".to_owned(), state_map);
        binders.feature_state(&states, &tile_layer);
        assert_eq!(binders.statistics_max_f32(0), Some(20.0));

        // Wire roundtrip of DynamicPaintBinders and DynamicBucket.
        let mut bucket = DynamicBucket {
            vertices: vec![],
            indexes: vec![],
            binders: LayerBinders::from_layers(vec![("b".to_owned(), binders)]),
            ranges: vec![DrawRange::indexes(0)],
            metadata: vec![9, 8, 7],
            max_elevation: 1.5,
            ..DynamicBucket::default()
        };
        bucket.add_vertices(vec![0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1], 3, 4);
        bucket.add_indexes(vec![0, 1, 2]);
        bucket.add_draw_resource(0, "https://example.com/car.glb", UrlOrigin::TileData);
        let mut w = Writer::new();
        bucket.write(&mut w);
        let bytes = w.finish().unwrap();
        let mut cx = FnCx(Functions::with_builtins());
        let mut r = Reader::new(&bytes).with_context(&mut cx);
        let mut decoded = DynamicBucket::read(&mut r).unwrap();
        assert_eq!(decoded.vertices.len(), 1);
        assert_eq!(decoded.vertices[0].vertex_count, 3);
        assert_eq!(decoded.metadata, vec![9, 8, 7]);
        assert_eq!(decoded.max_elevation, 1.5);
        assert_eq!(
            decoded.draw_resources,
            [DrawResourceRef { kind: 0, url: "https://example.com/car.glb".to_owned(), origin: UrlOrigin::TileData }]
        );
        assert_eq!(decoded.binders.get("b").unwrap().statistics_max_f32(0), Some(20.0));

        // paint() emits attribute buffer for data-driven `radius` and marks constant `tint` as uniform.
        crate::tests::with_context(|gpu, context| {
            let mut geometry = BucketGeometry::default();
            let mut res = Resources::new(gpu, context);
            decoded.upload(&mut Upload::geometry(&mut geometry, &mut res));
            let decoded_binder = decoded.binders.get("b").unwrap();
            let verts = crate::layer::paint_vertices(
                &mut res,
                &geometry,
                &decoded_binder.interleaved_vertex_buffer,
                decoded_binder.depends_on_feature_state(),
            );
            let paint = decoded_binder.paint(&style_type, &evaluated, verts.as_ref());
            assert!(paint.vertices.as_ref().is_some_and(|v| v.attributes.iter().any(|a| a.name == "a_radius")));
            assert!(paint.uniforms.contains("a_tint"));
            assert!(!paint.uniforms.contains("a_radius"));
        });
    }

    #[test]
    fn dynamic_build_cx_exposes_global_state_and_parameters() {
        use mln_style::layer::dynamic::DynamicPropertyValue;
        use mln_style::property::evaluated::Evaluated;
        use mln_style::subdivision_granularity::SubdivisionGranularitySetting;

        struct NoopHandler;
        impl DynamicLayerHandler for NoopHandler {
            fn create_instance(&self, _values: &DynamicLayerValues) -> Box<dyn DynamicLayerInstance> {
                unreachable!()
            }
        }

        let style_type = DynamicStyleLayerType::new(DynamicLayerDesc {
            info: LayerTypeInfo::borrowed("test:global-state-layout", SourceKind::Geometry, true),
            properties: vec![DynamicPropertyDesc {
                name: Cow::Borrowed("scale"),
                scope: PropertyScope::Layout,
                default: DynamicDefault::Float(1.0),
                data_driven: false,
                paint_lays_out: false,
                resource: None,
                attribute: None,
                transitions: false,
            }],
            reports_content_elevation: false,
        })
        .unwrap();
        let layer_type = DynamicLayerType::new(DynamicLayerConfig::new(style_type.clone()), Arc::new(NoopHandler));

        let types: [Arc<dyn ErasedStyleLayerType>; 1] = [Arc::new(style_type)];
        let registry = Arc::new(StyleRegistry::new(Functions::with_builtins(), types, [], [], []));
        let style = Style::from_json(
            &registry,
            r#"{
                "version": 8,
                "state": { "scale": { "default": 4.5 } },
                "sources": {},
                "layers": [{
                    "id": "g",
                    "type": "test:global-state-layout",
                    "source": "s",
                    "layout": {
                        "scale": ["number", ["global-state", "scale"], 1.0]
                    }
                }]
            }"#,
        )
        .unwrap();

        let dyn_style = DynamicLayerStyle::recover(style.layer("g").unwrap().style()).unwrap();
        let mut global_state = GlobalStateMap::new();
        global_state.insert("scale".to_owned(), FeatureValue::Double(7.25));
        let global_state = Arc::new(global_state);

        let parameters = BucketParameters {
            tile_id: OverscaledTileID::new(5, 0, CanonicalTileID::new(5, 0, 0)),
            mode: MapMode::Continuous,
            pixel_ratio: 1.0,
            global_state: Some(Arc::clone(&global_state)),
            subdivision_granularity: SubdivisionGranularitySetting::default(),
            world: WorldMapping::new(Arc::new(Crs::identity())),
        };
        let evaluated_layer = Arc::new(DynamicEvaluatedLayer::new(dyn_style, layer_type));
        let layers = [evaluated_layer];
        let tile_data = TileData::Features(Arc::new(Vec::new()));
        let mut feature_index = FeatureIndexBuilder::new(None);
        let cx = DynamicBuildCx {
            layers: &layers,
            parameters: &parameters,
            first_load: true,
            tile_layers: &TileLayers::new(&tile_data),
            selected_features: &[],
            feature_index: &mut feature_index,
            available_images: None,
            unavailable_images: None,
            image_dependencies: None,
            binders: LayerBinders::default(),
            layer_resources: None,
        };

        assert_eq!(cx.zoom(), 5.0);
        assert_eq!(cx.global_state().and_then(|s| s.get("scale")), Some(&FeatureValue::Double(7.25)));
        let eval_params = cx.parameters();
        let evaluated_scale = match &cx.layers()[0].style.layout[0] {
            DynamicPropertyValue::Float(pv) => Evaluated::plain(pv, &eval_params, 1.0),
            other => panic!("expected float layout property, got {other:?}"),
        };
        assert_eq!(evaluated_scale.constant(), Some(7.25));
    }

    #[test]
    fn dynamic_paint_binders_support_vec2_rotation_enum_and_bool_with_feature_state_and_wire() {
        let style_type = DynamicStyleLayerType::new(DynamicLayerDesc {
            info: LayerTypeInfo::borrowed("test:extended-binders", SourceKind::Geometry, true),
            properties: vec![
                DynamicPropertyDesc {
                    name: Cow::Borrowed("offset"),
                    scope: PropertyScope::Paint,
                    data_driven: true,
                    default: DynamicDefault::Vec2([0.0, 0.0]),
                    attribute: Some("a_offset"),
                    paint_lays_out: false,
                    resource: None,
                    transitions: true,
                },
                DynamicPropertyDesc {
                    name: Cow::Borrowed("heading"),
                    scope: PropertyScope::Paint,
                    data_driven: true,
                    default: DynamicDefault::Rotation(Rotation::new(0.0)),
                    attribute: Some("a_heading"),
                    paint_lays_out: false,
                    resource: None,
                    transitions: true,
                },
                DynamicPropertyDesc {
                    name: Cow::Borrowed("kind"),
                    scope: PropertyScope::Paint,
                    data_driven: true,
                    default: DynamicDefault::Enum {
                        variants: vec![Cow::Borrowed("alpha"), Cow::Borrowed("beta"), Cow::Borrowed("gamma")],
                        default: 0,
                    },
                    attribute: Some("a_kind"),
                    paint_lays_out: false,
                    resource: None,
                    transitions: false,
                },
                DynamicPropertyDesc {
                    name: Cow::Borrowed("highlighted"),
                    scope: PropertyScope::Paint,
                    data_driven: true,
                    default: DynamicDefault::Bool(false),
                    attribute: Some("a_highlighted"),
                    paint_lays_out: false,
                    resource: None,
                    transitions: false,
                },
            ],
            reports_content_elevation: false,
        })
        .unwrap();
        let types: [Arc<dyn ErasedStyleLayerType>; 1] = [Arc::new(style_type.clone())];
        let registry = Arc::new(StyleRegistry::new(Functions::with_builtins(), types, [], [], []));
        let style = Style::from_json(
            &registry,
            r#"{
                "version": 8,
                "sources": {},
                "layers": [{
                    "id": "ext",
                    "type": "test:extended-binders",
                    "source": "s",
                    "paint": {
                        "offset": ["get", "off"],
                        "heading": ["interpolate", ["linear"], ["zoom"], 4, ["get", "a0"], 5, ["get", "a1"]],
                        "kind": ["case", ["boolean", ["feature-state", "promoted"], false], "gamma", ["get", "k"]],
                        "highlighted": ["boolean", ["feature-state", "hl"], false]
                    }
                }]
            }"#,
        )
        .unwrap();

        let dyn_style = DynamicLayerStyle::recover(style.layer("ext").unwrap().style()).unwrap();
        let mut uneval = dyn_style.untransitioned_paint();
        let default_eval = style_type.default_evaluated_paint();
        let evaluated =
            uneval.evaluate_with_previous(&style_type, &PropertyEvaluationParameters::new(4.0), &default_eval);

        let mut binders = DynamicPaintBinders::new_for_type(&style_type, &evaluated, 4.0);
        assert!(binders.depends_on_feature_state());
        assert!((binders.interpolation_factor(1, 4.5) - 0.5).abs() < 1e-5);

        let mut props = PropertyMap::new();
        props.insert("off".to_owned(), FeatureValue::Array(vec![FeatureValue::Double(3.0), FeatureValue::Double(4.0)]));
        props.insert("a0".to_owned(), FeatureValue::Double(350.0));
        props.insert("a1".to_owned(), FeatureValue::Double(10.0));
        props.insert("k".to_owned(), FeatureValue::String("beta".to_owned()));
        let feature = StubFeature { id: Identifier::Uint(42), props: props.clone() };
        let canonical = CanonicalTileID::new(4, 0, 0);
        let world = style.world();
        let positions = ImagePositions::default();
        binders.populate(&crate::layer::binders::PopulateContext {
            feature: &feature,
            length: 2,
            index: 0,
            pattern_positions: &positions,
            pattern_dependencies: None,
            canonical: &canonical,
            world: &world,
            formatted_section: &Value::Null,
        });

        // Read back the raw interleaved vertex floats for vertex 0.
        let read_floats = |b: &DynamicPaintBinders| -> Vec<f32> {
            let data = b.interleaved_vertex_buffer.shared_vertex_vector.data();
            let stride = b.interleaved_vertex_buffer.stride;
            bytemuck::cast_slice::<u8, f32>(&data[..stride]).to_vec()
        };
        // Interleaved slots (`PaintPropertyBinder` reserves `2 * DIMENSIONS` floats per binder):
        // - offset (Vec2, 4 floats): [3.0, 4.0, 0.0, 0.0]
        // - heading (Rotation composite, 2 floats): shortest-arc [350.0, 370.0]
        // - kind (Enum source, 1 float): [1.0] ("beta")
        // - highlighted (Bool source, 2 floats): [0.0, 0.0] (false)
        let before = read_floats(&binders);
        assert_eq!(before.len(), 9);
        assert_eq!(&before[0..2], &[3.0, 4.0]);
        assert!((before[4] - 350.0).abs() < 1e-4, "expected min stop 350, got {}", before[4]);
        assert!((before[5] - 370.0).abs() < 1e-4, "expected shortest-arc max stop 370, got {}", before[5]);
        assert_eq!(before[6], 1.0);
        assert_eq!(before[7], 0.0);

        // Feature state update flips `kind` to "gamma" (2.0) and `highlighted` to true (1.0).
        let geo_feature = crate::tile::GeoJsonFeature {
            geometry: Some(geo_types::Geometry::Point(geo_types::Point::new(0i16, 0i16))),
            properties: Arc::new(props),
            id: Identifier::Uint(42),
        };
        let tile_data = TileData::Features(Arc::new(vec![geo_feature]));
        let tile_layer = tile_data.layer("pts").unwrap().unwrap();
        let mut state_map = FeatureState::new();
        state_map.insert("promoted".to_owned(), FeatureValue::Bool(true));
        state_map.insert("hl".to_owned(), FeatureValue::Bool(true));
        let mut states = FeatureStates::default();
        states.insert("42".to_owned(), state_map);
        binders.feature_state(&states, &tile_layer);

        let after = read_floats(&binders);
        assert_eq!(after[6], 2.0);
        assert_eq!(after[7], 1.0);

        // Wire roundtrip preserves all 4 binder types.
        let mut w = Writer::new();
        binders.write(&mut w);
        let bytes = w.finish().unwrap();
        let mut cx = FnCx(Functions::with_builtins());
        let mut r = Reader::new(&bytes).with_context(&mut cx);
        let decoded = DynamicPaintBinders::read(&mut r).unwrap();
        assert_eq!(read_floats(&decoded), after);
    }
}
