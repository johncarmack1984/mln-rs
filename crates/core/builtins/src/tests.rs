//! The registrations: what [`register_builtins`] adds, once.

use mln_engine::RegistryBuilder;
use mln_style::crs::Crs;
use mln_style::expression::functions::RegisterError;

use crate::sources::GeoJsonSource;
use crate::{layers, register_builtins, registry};

#[test]
fn the_builtins_and_a_source_type_register_once() {
    let mut builder = RegistryBuilder::new();
    register_builtins(&mut builder).unwrap();
    assert!(matches!(register_builtins(&mut builder), Err(RegisterError::Duplicate(_))));
    let mut builder = RegistryBuilder::new();
    builder.add_source_type::<GeoJsonSource>().unwrap();
    assert_eq!(builder.add_source_type::<GeoJsonSource>(), Err(RegisterError::Duplicate("geojson".to_owned())));
}

#[test]
fn builtins_register_the_builtin_projections() {
    let mut builder = RegistryBuilder::new();
    register_builtins(&mut builder).unwrap();
    for registry in [builder.build(), registry()] {
        assert!(registry.style().projection("mercator").is_some());
        assert!(registry.style().projection("vertical-perspective").is_some());
        let identity = registry.style().projection("identity").expect("identity");
        assert_eq!(identity.world().tile_matrix_set(), Crs::identity().tile_matrix_set);
    }
}

#[test]
fn builtins_register_the_specifications_source_types() {
    let names: Vec<_> =
        registry().style().source_types().map(|source_type| source_type.info().name.into_owned()).collect();
    assert_eq!(names, ["geojson", "image", "raster", "raster-dem", "vector", "video"]);
}

#[test]
fn each_layer_type_registers_on_its_own() {
    type Register = fn(&mut RegistryBuilder) -> Result<(), RegisterError>;
    let cases: [(&str, Register); 10] = [
        ("background", layers::background::register),
        ("circle", layers::circle::register),
        ("color-relief", layers::color_relief::register),
        ("fill", layers::fill::register),
        ("fill-extrusion", layers::fill_extrusion::register),
        ("heatmap", layers::heatmap::register),
        ("hillshade", layers::hillshade::register),
        ("line", layers::line::register),
        ("raster", layers::raster::register),
        ("symbol", layers::symbol::register),
    ];
    for (name, register) in cases {
        let mut builder = RegistryBuilder::new();
        register(&mut builder).unwrap();
        assert_eq!(register(&mut builder), Err(RegisterError::Duplicate(name.to_owned())), "{name}");
        let registry = builder.build();
        let names: Vec<_> =
            registry.style().layer_types().map(|layer_type| layer_type.info().name.into_owned()).collect();
        assert_eq!(names, [name]);
    }
}
