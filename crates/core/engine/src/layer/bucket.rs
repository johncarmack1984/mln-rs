//! Buckets: what a tile's layout makes of a layer group's features for the
//! layers' draws, their vertices, indices and paint values. Workers build
//! buckets and send them to the render thread, which owns each one once, in
//! its tile's contents, as a `Stored` bucket behind `dyn ErasedBucket`.
//! A layer type's `Bucket` names its data to an `Upload`; the engine
//! keeps the rest: the bucket's identity, whether it uploaded, and the
//! feature-state rewrites of its paint values.

use std::any::Any;

use mln_gfx::gpu::Caps;
use mln_style::range::Range;
use mln_wire::{Wire, Writer};

use crate::draw::context::Context;
use crate::draw::identity::SimpleIdentity;
use crate::draw::resources::Resources;
use crate::layer::bucket_geometry::{BucketGeometry, GeometryUpload, GeometryVec};
use crate::layer::dynamic::DynamicBucket;
use crate::layer::paint_property_binder::{LayerBinders, PaintBinders, PaintStep, RepaintTile};
use crate::tile::TileLayer;

/// The state of each feature of a source layer, by the feature's id.
pub type FeatureStates = mln_style::hash::HashMap<String, mln_style::feature::FeatureState>;
/// The state of each feature of each source layer, by source layer and
/// feature id.
pub type LayerFeatureStates = mln_style::hash::HashMap<String, FeatureStates>;

/// What a layout makes of a tile for a group of layers: the vertices,
/// indices and paint values that their draws read.
///
/// The engine moves a bucket from the worker to the render thread and uploads
/// it.
pub trait Bucket: Clone + Send + Wire + 'static {
    /// Names the bucket's `GeometryVec`s and `LayerBinders` to `up`: the
    /// engine moves them into the context's stores once the bucket reaches
    /// the render thread, and rewrites the binders' values where feature
    /// state changes.
    fn upload<'a>(&'a mut self, up: &mut Upload<'a>);

    /// The range of vertex heights in meters, including zero, if the
    /// geometry has Z. Zero heights still describe raised geometry.
    fn height_range(&self) -> Option<Range<f32>> {
        None
    }

    /// How far above the ground, in meters, the bucket's highest content
    /// is raised, for a layer whose content's elevation is an expression.
    fn max_elevation(&self) -> f32 {
        0.0
    }

    /// How far below the ground, in meters (0 or negative), the bucket's
    /// lowest data-driven content reaches for `layer_id`.
    fn min_elevation(&self, _layer_id: &str) -> f32 {
        0.0
    }
}

/// What a bucket names its data to, in its [`upload`](Bucket::upload).
pub struct Upload<'a> {
    kind: Kind<'a>,
}

type ReplaceRows<'a> = Box<dyn FnOnce(&mut BucketGeometry) + 'a>;

enum Kind<'a> {
    /// Moves the data into the context's stores.
    Geometry(GeometryUpload<'a>),
    Step {
        layer_id: &'a str,
        paint: &'a dyn Any,
        step: PaintStep,
    },
    /// Prepare all streams before changing any of them. Icon and text rows,
    /// for instance, can require different layout resources.
    Repaint {
        layer_id: &'a str,
        paint: &'a dyn Any,
        tile: &'a RepaintTile<'a>,
        rows: Option<Vec<ReplaceRows<'a>>>,
    },
    /// Rewrites the binders of the layer `layer_id` for `states`, the
    /// states of `layer`'s features, and records whether any read them.
    FeatureState {
        states: &'a FeatureStates,
        layer: &'a TileLayer<'a>,
        layer_id: &'a str,
        rewrote: bool,
    },
}

impl<'a> Upload<'a> {
    /// The upload of a bucket whose geometry `geometry` keeps, through `res`:
    /// what the engine makes as a bucket reaches the render thread, for a
    /// type's tests of its buckets.
    pub fn geometry(geometry: &'a mut BucketGeometry, res: &'a mut Resources<'_>) -> Self {
        Upload { kind: Kind::Geometry(GeometryUpload::new(geometry, res.context)) }
    }

    /// What the context's device allows, where the upload moves data: a
    /// bucket names only the vectors its draws read there. `None` where the
    /// upload rewrites the binders' values that read feature state, and
    /// moves nothing.
    #[must_use]
    pub fn caps(&self) -> Option<&Caps> {
        match &self.kind {
            Kind::Geometry(geometry) => Some(geometry.caps()),
            Kind::Step { .. } | Kind::FeatureState { .. } | Kind::Repaint { .. } => None,
        }
    }

    /// Whether the uploaded geometry can be cut to cover missing tiles of a
    /// sparse source. False when updating feature state.
    #[must_use]
    pub fn sparse(&self) -> bool {
        matches!(&self.kind, Kind::Geometry(geometry) if geometry.sparse())
    }

    /// Names `vec`, vertices that the bucket's draws read
    /// ([`bucket_vertices`](crate::layer::bucket_geometry::bucket_vertices)).
    pub fn vec<V: bytemuck::Pod>(&mut self, vec: &mut GeometryVec<V>) {
        if let Kind::Geometry(geometry) = &mut self.kind {
            geometry.move_vertices(vec);
        }
    }

    /// Names `indexes`, which the bucket's draws draw
    /// ([`bucket_indexes`](crate::layer::bucket_geometry::bucket_indexes)).
    pub fn indexes(&mut self, indexes: &mut GeometryVec<u16>) {
        if let Kind::Geometry(geometry) = &mut self.kind {
            geometry.move_indexes(indexes);
        }
    }

    /// Keeps the vertices that `make` makes of the data of `vec`, for
    /// [`derived_vertices`](crate::layer::bucket_geometry::derived_vertices).
    /// Before `vec` is named.
    pub fn derive<V: bytemuck::Pod, D: bytemuck::Pod>(
        &mut self,
        vec: &GeometryVec<V>,
        make: impl FnOnce(&[V]) -> Vec<D>,
    ) {
        if let Kind::Geometry(geometry) = &mut self.kind {
            geometry.derive_vertices(vec, make);
        }
    }

    /// Names `binders`, whose values the bucket's draws read
    /// ([`paint_vertices`](crate::layer::bucket_geometry::paint_vertices)).
    /// Dynamic values stay with the bucket.
    pub fn binders<P: PaintBinders>(&mut self, binders: &mut LayerBinders<P>) {
        for (layer_id, binders) in binders.iter_mut() {
            self.paint(layer_id, binders);
        }
    }

    /// Uploads one row per feature, padded to a whole number of RGBA texels.
    pub fn rows<P: PaintBinders>(&mut self, binders: &'a mut LayerBinders<P>) {
        for (layer_id, layer) in binders.iter_mut() {
            self.paint_rows(layer_id, layer);
        }
    }

    /// Uploads the rows of a single paint set, such as a symbol layer's icons.
    pub fn paint_rows<P: PaintBinders>(&mut self, layer_id: &str, binders: &'a mut P) {
        match &mut self.kind {
            Kind::Geometry(geometry) if !geometry.caps().binds_vertex_buffers() => {
                let dynamic = binders.is_dynamic();
                geometry.move_rows(binders.vertices_mut(), dynamic);
            }
            Kind::Repaint { layer_id: changed, paint, tile, rows } => {
                if layer_id == *changed
                    && let Some(prepared) = rows
                {
                    if let Some(next) = paint.downcast_ref::<P::Paint>().and_then(|paint| binders.repaint(paint, tile))
                    {
                        prepared.push(Box::new(move |geometry| {
                            geometry.release_paint(binders.vertices_mut());
                            binders.replace_rows(next);
                        }));
                    } else {
                        *rows = None;
                    }
                }
            }
            _ => self.paint(layer_id, binders),
        }
    }

    /// Names `binders`, the layer `layer_id`'s, as [`binders`](Self::binders)
    /// names each layer's, for a bucket that keeps a layer's binders its own
    /// way.
    pub fn paint<P: PaintBinders>(&mut self, layer_id: &str, binders: &mut P) {
        match &mut self.kind {
            Kind::Geometry(geometry) => {
                binders.visit_vertices_mut(|buffer, depends| geometry.move_paint(buffer, depends));
            }
            Kind::Repaint { .. } => {}
            Kind::Step { layer_id: changed, paint, step } => {
                if layer_id == *changed
                    && let Some(paint) = paint.downcast_ref::<P::Paint>()
                {
                    *step = (*step).max(binders.step(paint));
                }
            }
            Kind::FeatureState { states, layer, layer_id: changed, rewrote } => {
                if layer_id == *changed && binders.depends_on_feature_state() {
                    binders.feature_state(states, layer);
                    *rewrote = true;
                }
            }
        }
    }
}

/// A bucket with what the engine keeps of it: its identity, which tells
/// apart what the tile's layers made of it, and whether its data is in its
/// tile's stores as it is. A copy keeps the identity: its draws are the
/// same. The worker codec writes the bucket alone, so a bucket read from a
/// worker is new to the side that reads it.
#[derive(Clone)]
pub(crate) struct Stored<B> {
    pub(crate) bucket: B,
    id: SimpleIdentity,
    uploaded: bool,
}

impl<B> Stored<B> {
    pub(crate) fn new(bucket: B) -> Self {
        Stored { bucket, id: SimpleIdentity::new(), uploaded: false }
    }
}

/// Wraps a typed [`Bucket`] into a boxed [`ErasedBucket`] with a fresh
/// [`SimpleIdentity`].
#[must_use]
pub fn erase<B: Bucket>(bucket: B) -> Box<dyn ErasedBucket> {
    Box::new(Stored::new(bucket))
}

/// The dynamic layer bucket that `bucket` is, if it is one.
pub(crate) fn dynamic_bucket(bucket: &dyn ErasedBucket) -> Option<&DynamicBucket> {
    let bucket: &dyn Any = bucket;
    bucket.downcast_ref::<Stored<DynamicBucket>>().map(|stored| &stored.bucket)
}

/// The dynamic layer bucket that `bucket` is, if it is one.
pub(crate) fn dynamic_bucket_mut(bucket: &mut dyn ErasedBucket) -> Option<&mut DynamicBucket> {
    let bucket: &mut dyn Any = bucket;
    bucket.downcast_mut::<Stored<DynamicBucket>>().map(|stored| &mut stored.bucket)
}

/// What the engine does with a bucket, whatever its type.
pub trait ErasedBucket: Any + Send {
    /// The bucket's identity.
    fn id(&self) -> SimpleIdentity;

    /// Whether the bucket has data its tile's stores don't have yet.
    fn needs_upload(&self) -> bool;

    /// Moves the bucket's data into `geometry`'s stores in `context`.
    fn upload(&mut self, geometry: &mut BucketGeometry, context: &mut Context);

    /// Rewrites the values of the layer `layer_id` that read feature state
    /// for `states`, the states of `layer`'s features. Returns whether the
    /// bucket has any.
    fn set_feature_state(&mut self, states: &FeatureStates, layer: &TileLayer<'_>, layer_id: &str) -> bool;

    /// Advances transitions that use the current rows.
    fn step(&mut self, layer_id: &str, paint: &dyn Any) -> PaintStep;

    /// Rebuilds the layer’s paint from its indexed features if possible.
    fn repaint(
        &mut self,
        layer_id: &str,
        paint: &dyn Any,
        tile: &RepaintTile<'_>,
        geometry: &mut BucketGeometry,
    ) -> bool;

    /// [`Bucket::height_range`].
    fn height_range(&self) -> Option<Range<f32>>;

    /// [`Bucket::max_elevation`].
    fn max_elevation(&self) -> f32;

    /// [`Bucket::min_elevation`].
    fn min_elevation(&self, layer_id: &str) -> f32;

    /// Clones the bucket for benchmark fixture replay.
    #[cfg(feature = "bench")]
    fn clone_bucket(&self) -> Box<dyn ErasedBucket>;

    /// Writes the bucket for its layer type's
    /// `read_bucket`.
    fn write_wire(&self, w: &mut Writer<'_>);
}

impl<B: Bucket> ErasedBucket for Stored<B> {
    fn id(&self) -> SimpleIdentity {
        self.id
    }

    fn needs_upload(&self) -> bool {
        !self.uploaded
    }

    fn upload(&mut self, geometry: &mut BucketGeometry, context: &mut Context) {
        let geometry = GeometryUpload::new(geometry, context);
        self.bucket.upload(&mut Upload { kind: Kind::Geometry(geometry) });
        self.uploaded = true;
    }

    fn set_feature_state(&mut self, states: &FeatureStates, layer: &TileLayer<'_>, layer_id: &str) -> bool {
        let mut upload = Upload { kind: Kind::FeatureState { states, layer, layer_id, rewrote: false } };
        self.bucket.upload(&mut upload);
        matches!(upload.kind, Kind::FeatureState { rewrote: true, .. })
    }

    fn step(&mut self, layer_id: &str, paint: &dyn Any) -> PaintStep {
        let mut upload = Upload { kind: Kind::Step { layer_id, paint, step: PaintStep::Unchanged } };
        self.bucket.upload(&mut upload);
        let Kind::Step { step, .. } = upload.kind else { return PaintStep::Unchanged };
        step
    }

    fn repaint(
        &mut self,
        layer_id: &str,
        paint: &dyn Any,
        tile: &RepaintTile<'_>,
        geometry: &mut BucketGeometry,
    ) -> bool {
        let mut upload = Upload { kind: Kind::Repaint { layer_id, paint, tile, rows: Some(Vec::new()) } };
        self.bucket.upload(&mut upload);
        let Kind::Repaint { rows: Some(rows), .. } = upload.kind else { return false };
        if rows.is_empty() {
            return false;
        }
        for replace in rows {
            replace(geometry);
        }
        self.id = SimpleIdentity::new();
        self.uploaded = false;
        true
    }

    fn height_range(&self) -> Option<Range<f32>> {
        self.bucket.height_range()
    }

    fn max_elevation(&self) -> f32 {
        self.bucket.max_elevation()
    }

    fn min_elevation(&self, layer_id: &str) -> f32 {
        self.bucket.min_elevation(layer_id)
    }

    #[cfg(feature = "bench")]
    fn clone_bucket(&self) -> Box<dyn ErasedBucket> {
        Box::new(self.clone())
    }

    fn write_wire(&self, w: &mut Writer<'_>) {
        self.bucket.write(w);
    }
}

impl dyn ErasedBucket {
    /// The bucket as a `B`; `None` for one of another type.
    pub(crate) fn downcast_ref<B: Bucket>(&self) -> Option<&B> {
        let any: &dyn Any = self;
        Some(&any.downcast_ref::<Stored<B>>()?.bucket)
    }
}
