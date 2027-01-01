// Layers' style data and their expressions in the `mln_wire`
// encoding, for a tile worker in another wasm instance (mln_engine's
// tile/worker_codec).
//
// A layer's style data crosses as its type's name, then the value, and the
// reading side resolves the name against the `StyleRegistry` in its
// context (`mln_wire::Context`). An expression crosses as its parsed node tree, so
// the other side doesn't parse it again; tools/render-test's
// `layer_round_trip` test sends every layer of the render and query suites
// across.
//
// Layers and expressions cross once per pair of sides, then by key
// (mln_wire::shared): every tile's layout job has the same layers, and the
// buckets a worker sends back refer to the layers' expressions through their
// binders.

use std::sync::Arc;

use mln_wire::shared::{self, Kind};
use mln_wire::{Reader, Wire, Writer};

use crate::StyleRegistry;
use crate::expression::Expr;
use crate::layer::LayerStyle;

/// The `shared::Kind` of layers' style data.
pub struct SharedLayer;

impl Kind for SharedLayer {
    type Value = LayerStyle;

    fn write(style: &LayerStyle, w: &mut Writer<'_>) {
        mln_wire::write_str(w, style.type_name());
        style.write_wire(w);
    }

    fn read(r: &mut Reader<'_>) -> Option<Arc<LayerStyle>> {
        let name = mln_wire::read_str(r)?;
        let layer_type = match r.context::<StyleRegistry>() {
            None => Err("a layer without a registry to resolve its type against"),
            Some(registry) => registry.layer_type(name).ok_or("unknown layer type"),
        };
        match layer_type {
            Ok(layer_type) => LayerStyle::read_wire(layer_type, r).map(Arc::new),
            Err(message) => r.fail(message),
        }
    }
}

/// The `shared::Kind` of the expressions behind `Arc`s.
pub struct SharedExpression;

impl Kind for SharedExpression {
    type Value = Expr;

    fn write(expression: &Expr, w: &mut Writer<'_>) {
        expression.write(w);
    }

    fn read(r: &mut Reader<'_>) -> Option<Arc<Expr>> {
        Expr::read(r).map(Arc::new)
    }
}

/// `#[wire(with)]` for an `Arc<Expr>`, by key.
pub(crate) mod shared_expression {
    use super::{Arc, Expr, Reader, SharedExpression, Writer, shared};

    pub(crate) fn write(expression: &Arc<Expr>, w: &mut Writer<'_>) {
        shared::write::<SharedExpression>(expression, w);
    }

    pub(crate) fn read(r: &mut Reader<'_>) -> Option<Arc<Expr>> {
        shared::read::<SharedExpression>(r)
    }
}

/// `#[wire(with)]` for an `Option<Arc<Expr>>`, by key.
pub(crate) mod optional_expression {
    use super::{Arc, Expr, Reader, SharedExpression, Writer, shared};

    #[expect(clippy::ref_option, reason = "`#[wire(with)]` passes the field by reference")]
    pub(crate) fn write(expression: &Option<Arc<Expr>>, w: &mut Writer<'_>) {
        shared::write_option::<SharedExpression>(expression.as_ref(), w);
    }

    #[expect(clippy::option_option, reason = "a read that can fail, of an `Option`")]
    pub(crate) fn read(r: &mut Reader<'_>) -> Option<Option<Arc<Expr>>> {
        shared::read_option::<SharedExpression>(r)
    }
}

#[cfg(test)]
#[path = "wire_test.rs"]
mod tests;
