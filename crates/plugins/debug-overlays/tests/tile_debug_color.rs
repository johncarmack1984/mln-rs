use mln_debug_overlays::{TILE_DEBUG_COLOR_EXPRESSION, TileDebugColorPlugin};
use mln_engine::RegistryBuilder;
use mln_style::conversion::Convertible;
use mln_style::expression::functions::register_builtin_functions;
use mln_style::expression::{EvaluationContext, ParsingContext, Value};
use mln_style::layers::background_layer_properties::BACKGROUND_PAINT_SCHEMA;
use mln_style::layers::background_layer_properties::paint_slots::BACKGROUND_COLOR;
use mln_style::layers::fill_layer_properties::FILL_PAINT_SCHEMA;
use mln_style::layers::fill_layer_properties::paint_slots::FILL_COLOR;
use mln_style::property::convert::convert_prop_value;
use mln_style::tile_id::CanonicalTileID;

#[test]
fn tile_debug_color_hashes_canonical_tiles_and_enforces_placement_rules() {
    let mut builder = RegistryBuilder::new();
    register_builtin_functions(builder.functions_mut()).expect("builtins");
    builder.add_expression_plugin(TileDebugColorPlugin::new()).expect("tile-debug-color");
    let registry = builder.build();
    let functions = registry.functions();

    let json = mln_wire::json!([TILE_DEBUG_COLOR_EXPRESSION, 0.75]);
    let mut ctx = ParsingContext::new(functions);
    let expr = ctx.parse_expression(&Convertible::from(&json), None).expect("parse");
    assert!(expr.literal_value().is_none(), "TILE expression must not constant-fold");

    let t1 = CanonicalTileID::new(10, 500, 300);
    let t2 = CanonicalTileID::new(10, 501, 300);
    let Value::Color(c1) = expr.evaluate(&EvaluationContext::default().with_canonical_tile_id(Some(&t1))).expect("t1")
    else {
        panic!("expected color");
    };
    let Value::Color(c2) = expr.evaluate(&EvaluationContext::default().with_canonical_tile_id(Some(&t2))).expect("t2")
    else {
        panic!("expected color");
    };
    assert_ne!(c1, c2, "neighboring tiles should hash to distinct colors");
    assert!((c1.straight_rgba()[3] - 0.75).abs() < 1e-4);

    // TILE allowed in data-driven paint, rejected in non-data-driven paint.
    let paint_dd = &FILL_PAINT_SCHEMA.properties()[FILL_COLOR];
    let paint_const = &BACKGROUND_PAINT_SCHEMA.properties()[BACKGROUND_COLOR];
    assert!(convert_prop_value(paint_dd, &Convertible::from(&json), functions, false).is_ok());
    assert!(convert_prop_value(paint_const, &Convertible::from(&json), functions, false).is_err());
}
