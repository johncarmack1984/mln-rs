//! Direct in-process host adapter for [`mln_plugin`] plugins.
//!
//! Registers [`mln_plugin::LayerPlugin`], [`mln_plugin::ExpressionPlugin`], and
//! [`mln_plugin::ProjectionPlugin`] directly on [`crate::RegistryBuilder`]
//! without crossing the C Plugin ABI, enabling the same plugin crate to run
//! natively, on Wasm, and over the C ABI (`mln_plugin_c`).

mod expression;
mod extension;
pub(crate) mod layer;
mod program;
mod projection;
mod sprite;

pub(crate) use expression::register_expression_plugin;
pub(crate) use extension::{build_feature_transform_plugin, build_member_plugin};
pub use layer::{ValidatedLayerDesc, build_layer_type, validate_layer_desc};
pub use program::{
    create_program, create_program_static, program_with_source, resolve_attribute_name, resolve_uniform_block,
    to_attribute_format,
};
pub(crate) use projection::register_projection_plugin;

/// Shared host adapters reused by the C Plugin ABI host (`ffi/c`).
#[doc(hidden)]
pub mod host {
    pub use super::expression::{EvaluatedExprArg, convert_expr_result, eval_expr_arg};
    pub use super::extension::{EngineCompiledExpr, compile_property_value, eval_property_value};
    pub use super::layer::build::EngineTileBuildCx;
    pub use super::layer::convert::{
        eval_paint_bool, eval_paint_color, eval_paint_color_constant_or, eval_paint_enum, eval_paint_f32,
        eval_paint_f32_constant_or, eval_paint_is_constant, eval_paint_lat_lng, eval_paint_map_bool,
        eval_paint_map_color, eval_paint_map_enum, eval_paint_map_f32, eval_paint_map_is_constant, eval_paint_map_keys,
        eval_paint_map_lat_lng, eval_paint_map_rotation_degrees, eval_paint_map_string, eval_paint_map_vec2,
        eval_paint_rotation_degrees, eval_paint_str, eval_paint_vec2, from_feature_type, from_identifier,
        validate_vertex_bytes,
    };
    pub use super::layer::query::{EngineHitCx, push_geojson_feature};
    pub use super::sprite::{SpriteProvider, SpriteRenderer, SpriteResult};
}

/// Borrows an engine [`View`](crate::camera::View) as an [`mln_plugin::View`]
/// for the duration of `f` (useful in plugin unit tests).
pub fn with_view<R>(view: &crate::camera::View, f: impl FnOnce(mln_plugin::View<'_>) -> R) -> R {
    layer::with_view(view, f)
}
