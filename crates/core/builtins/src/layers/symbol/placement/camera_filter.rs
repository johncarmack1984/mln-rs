//! The part of a symbol layer's filter that reads the camera
//! ([`Filter::camera_expression`]), which placement evaluates on the
//! features of a bucket's symbols, and on the symbols themselves where it
//! reads how far they are from the camera, in the view it places in. Layout
//! evaluated the rest when it built the bucket.
//!
//! [`Filter::camera_expression`]: mln_style::filter::Filter::camera_expression

use std::cell::Cell;

use mln_engine::camera::View;
use mln_engine::tile::TileLayer;
use mln_style::expression::{Dependency, EvaluationContext, Expr};

use super::BucketPlacementData;
use crate::layers::symbol::bucket::SymbolBucket;

/// Which of a bucket's symbols pass the part of their layers' filter that
/// reads the camera.
pub(crate) enum CameraFilterPass<'a> {
    /// Every symbol passes, or none does: the filter doesn't read the
    /// camera, or reads neither the feature nor the symbol where it does.
    All(bool),
    /// Each symbol passes where its feature, or the symbol itself, does.
    Symbols(Box<SymbolFilter<'a>>),
}

/// The part of a filter that reads the camera and the feature or the
/// symbol.
pub(crate) struct SymbolFilter<'a> {
    expression: &'a Expr,
    /// The source layer the symbols' features are in, where the filter
    /// reads them.
    layer: Option<TileLayer<'a>>,
    /// Whether the filter reads the symbol ([`Dependency::SYMBOL`]), so
    /// that the symbols of one feature may differ.
    reads_symbol: bool,
    /// What the expression evaluates with apart from the feature and the
    /// symbol.
    context: EvaluationContext<'a>,
    /// The feature last evaluated and whether it passed, where the filter
    /// doesn't read the symbol: the symbols of a feature, such as along a
    /// line, come one after another.
    last: Cell<Option<(usize, bool)>>,
}

impl<'a> CameraFilterPass<'a> {
    /// The pass of `bucket`'s symbols, of `data`'s tile, seen from `view`.
    /// As in layout, the filter evaluates at the tile's zoom.
    pub(crate) fn new(bucket: &'a SymbolBucket, data: &'a BucketPlacementData, view: &'a View) -> Self {
        let Some(filter) = &bucket.camera_filter else {
            return CameraFilterPass::All(true);
        };
        let Some(expression) = filter.filter.camera_expression() else {
            return CameraFilterPass::All(true);
        };
        let tile_id = &data.tile.overscaled_id;
        let context = EvaluationContext::new(f64::from(tile_id.overscaled_z))
            .with_canonical_tile_id(Some(&tile_id.canonical))
            .with_world(Some(view.world()))
            .with_global_state(filter.global_state.as_deref())
            .with_camera(Some(view.camera_context()));
        let reads_symbol = expression.has(Dependency::SYMBOL);
        let layer = if expression.has(Dependency::FEATURE) {
            // The layout that built the bucket read the layer from this data.
            let layer =
                data.feature_index.as_ref().and_then(|index| index.data()).map(|data| data.layer(&filter.source_layer));
            match layer {
                Some(Ok(Some(layer))) => Some(layer),
                _ => return CameraFilterPass::All(false),
            }
        } else if reads_symbol {
            None
        } else {
            return CameraFilterPass::All(expression.eval_bool(&context).unwrap_or(false));
        };
        CameraFilterPass::Symbols(Box::new(SymbolFilter {
            expression,
            layer,
            reads_symbol,
            context,
            last: Cell::new(None),
        }))
    }

    /// Whether a symbol of the feature at `index` of the source layer
    /// passes, `distance_from_camera` away from the camera
    /// ([`EvaluationContext::distance_from_camera`]). A feature that can't be
    /// read doesn't.
    #[inline]
    pub(crate) fn passes(&self, index: usize, distance_from_camera: impl FnOnce() -> f64) -> bool {
        let filter = match self {
            CameraFilterPass::All(passes) => return *passes,
            CameraFilterPass::Symbols(filter) => filter,
        };
        if !filter.reads_symbol
            && let Some((last, passes)) = filter.last.get()
            && last == index
        {
            return passes;
        }
        let context = EvaluationContext {
            distance_from_camera: filter.reads_symbol.then(distance_from_camera),
            ..filter.context
        };
        let passes = match &filter.layer {
            Some(layer) => layer.feature(index).is_ok_and(|feature| {
                let context = EvaluationContext { feature: Some(&feature), ..context };
                filter.expression.eval_bool(&context).unwrap_or(false)
            }),
            None => filter.expression.eval_bool(&context).unwrap_or(false),
        };
        if !filter.reads_symbol {
            filter.last.set(Some((index, passes)));
        }
        passes
    }
}
