use mln_camera_scale::{CAMERA_SCALE_EXPRESSION, CameraScalePlugin};
use mln_engine::RegistryBuilder;
use mln_style::conversion::Convertible;
use mln_style::expression::functions::register_builtin_functions;
use mln_style::expression::{CameraContext, EvaluationContext, ParsingContext, Value};
use mln_style::layers::line_layer_properties::LINE_PAINT_SCHEMA;
use mln_style::layers::line_layer_properties::paint_slots::LINE_WIDTH;
use mln_style::layers::symbol_layer_properties::SYMBOL_LAYOUT_SCHEMA;
use mln_style::layers::symbol_layer_properties::layout_slots::TEXT_SIZE;
use mln_style::property::convert::convert_prop_value;

#[test]
fn camera_scale_reads_meters_per_pixel_and_enforces_placement_rules() {
    let mut builder = RegistryBuilder::new();
    register_builtin_functions(builder.functions_mut()).expect("builtins");
    builder.add_expression_plugin(CameraScalePlugin::new()).expect("camera-scale");
    let registry = builder.build();
    let functions = registry.functions();

    let json = mln_wire::json!([CAMERA_SCALE_EXPRESSION]);
    let mut ctx = ParsingContext::new(functions);
    let expr = ctx.parse_expression(&Convertible::from(&json), None).expect("parse");
    assert!(expr.literal_value().is_none(), "CAMERA expression must not constant-fold");

    let cam = CameraContext { meters_per_pixel: 19.109, ..CameraContext::default() };
    assert_eq!(
        expr.evaluate(&EvaluationContext::default().with_camera(Some(cam))).expect("eval"),
        Value::Number(19.109)
    );

    let paint = &LINE_PAINT_SCHEMA.properties()[LINE_WIDTH];
    let layout = &SYMBOL_LAYOUT_SCHEMA.properties()[TEXT_SIZE];
    let width_json = mln_wire::json!(["/", 50, [CAMERA_SCALE_EXPRESSION]]);
    assert!(convert_prop_value(paint, &Convertible::from(&width_json), functions, false).is_ok());
    assert!(convert_prop_value(layout, &Convertible::from(&width_json), functions, false).is_err());
}
