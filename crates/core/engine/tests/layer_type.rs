//! A layer type that another crate declares, registers and draws through
//! the public layer contract.

use mln_engine::RegistryBuilder;
use mln_engine::draw::{Draws, LendAt, Lent};
use mln_engine::layer::{FrameTile, Layer, LayerValues, NoTiles, PrepareCx};
use mln_style::Style;
use mln_style::expression::functions::{RegisterError, register_builtin_functions};
use mln_style::layer::{SourceKind, StyleLayerType};
use mln_style::property::{ConstDefault, LayerSchema, PropertyFlags, PropertySpec, Scalar, ValueKind};

static DOT_PAINT: [PropertySpec; 1] =
    [PropertySpec::paint("dot-radius", ValueKind::Float, ConstDefault::Value(Scalar::Float(4.0)))
        .with_flags(PropertyFlags::DATA_DRIVEN.union(PropertyFlags::INTERPOLATED).union(PropertyFlags::TRANSITIONS))];
static DOT_LAYOUT: [PropertySpec; 1] =
    [PropertySpec::layout("dot-sort-key", ValueKind::Float, ConstDefault::Value(Scalar::Float(0.0)))
        .with_flags(PropertyFlags::DATA_DRIVEN)];
static DOT_BY_NAME: [u8; 1] = [0];
static DOT_SCHEMA: LayerSchema = mln_style::static_layer_schema!(
    "org.example.dot",
    SourceKind::None,
    true,
    &DOT_PAINT,
    &DOT_BY_NAME,
    &DOT_LAYOUT,
    &DOT_BY_NAME,
);

#[derive(Default)]
struct Dot;

impl StyleLayerType for Dot {
    fn schema(&self) -> &LayerSchema {
        &DOT_SCHEMA
    }
}

struct DotLayer {
    lent: usize,
}

impl Layer for DotLayer {
    type Style = Dot;
    type Input = NoTiles;
    type Tile = ();

    fn new(_values: &LayerValues) -> Self {
        DotLayer { lent: 0 }
    }

    fn prepare(&mut self, _cx: &mut PrepareCx<'_, '_, Self>, _tiles: &[FrameTile<'_, Self>], out: &mut Draws) {
        out.lend(LendAt::Pass);
    }

    fn lend(&mut self, _at: LendAt, lent: Lent<'_>) {
        assert!(lent.frame.size().width > 0);
        self.lent += 1;
    }
}

#[test]
fn a_layer_type_of_another_crate_registers_and_parses() {
    let mut builder = RegistryBuilder::new();
    register_builtin_functions(builder.functions_mut()).unwrap();
    builder.add_layer_type::<DotLayer>().unwrap();
    assert_eq!(builder.add_layer_type::<DotLayer>(), Err(RegisterError::Duplicate("org.example.dot".to_owned())));
    let registry = builder.build();
    assert!(registry.style().layer_type("org.example.dot").is_some());

    let json = r#"{"version": 8, "sources": {}, "layers": [{"id": "dots", "type": "org.example.dot"}]}"#;
    let style = Style::from_json(registry.style(), json).unwrap();
    let layer = style.layer("dots").expect("the layer");
    assert_eq!(layer.style().type_name(), "org.example.dot");
}

#[test]
fn a_layer_type_of_another_crate_has_its_own_properties() {
    let mut builder = RegistryBuilder::new();
    register_builtin_functions(builder.functions_mut()).unwrap();
    builder.add_layer_type::<DotLayer>().unwrap();
    let registry = builder.build();

    let json = r#"{"version": 8, "sources": {}, "layers": [
        {"id": "dots", "type": "org.example.dot", "paint": {"dot-radius": 3}}
    ]}"#;
    let mut style = Style::from_json(registry.style(), json).unwrap();
    let dots = style.layer("dots").unwrap().style();
    assert_eq!(Some(&3.0), dots.paint().slot(0).as_constant::<f32>());

    style.set_layer_property_json("dots", "dot-radius", r#"["get", "size"]"#).unwrap();
    style.set_layer_property_json("dots", "dot-radius-transition", r#"{"duration": 100}"#).unwrap();
    let radius = style.layer_property_json("dots", "dot-radius").unwrap();
    assert_eq!(Some(r#"["number",["get","size"]]"#), radius.as_deref());
    assert!(style.layer_property_json("dots", "dot-radius-transition").unwrap().is_some());
    assert!(style.set_layer_property_json("dots", "dot-size", "1").is_err());
    assert!(style.set_layer_property_json("dots", "dot-radius", r#""big""#).is_err());
}

#[test]
fn a_layer_type_of_another_crate_sets_its_layout_property() {
    let mut builder = RegistryBuilder::new();
    register_builtin_functions(builder.functions_mut()).unwrap();
    builder.add_layer_type::<DotLayer>().unwrap();
    let registry = builder.build();
    let json = r#"{"version": 8, "sources": {}, "layers": [{"id": "dots", "type": "org.example.dot"}]}"#;
    let mut style = Style::from_json(registry.style(), json).unwrap();

    style.set_layer_property_json("dots", "dot-sort-key", "2").unwrap();

    assert_eq!(Some("2.0"), style.layer_property_json("dots", "dot-sort-key").unwrap().as_deref());
}

#[test]
fn a_layout_property_of_another_crate_s_layer_type_has_no_transition() {
    let mut builder = RegistryBuilder::new();
    register_builtin_functions(builder.functions_mut()).unwrap();
    builder.add_layer_type::<DotLayer>().unwrap();
    let registry = builder.build();
    let json = r#"{"version": 8, "sources": {}, "layers": [{"id": "dots", "type": "org.example.dot"}]}"#;
    let mut style = Style::from_json(registry.style(), json).unwrap();

    let set = style.set_layer_property_json("dots", "dot-sort-key-transition", "{}");

    assert!(set.is_err());
}
