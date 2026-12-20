//! The registrations: what [`register_builtins`] adds, once.

use mln_engine::RegistryBuilder;
use mln_style::crs::Crs;
use mln_style::expression::functions::RegisterError;

#[cfg(any(
    feature = "layer-background",
    feature = "layer-circle",
    feature = "layer-color-relief",
    feature = "layer-fill",
    feature = "layer-fill-extrusion",
    feature = "layer-heatmap",
    feature = "layer-hillshade",
    feature = "layer-line",
    feature = "layer-raster",
    feature = "layer-symbol"
))]
use crate::layers;
use crate::sources::GeoJsonSource;
use crate::{register_builtins, registry};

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
    let expected: &[&str] = &[
        "geojson",
        "image",
        "raster",
        "raster-dem",
        "vector",
        #[cfg(feature = "video")]
        "video",
    ];
    assert_eq!(names, expected);
}

#[test]
fn each_layer_type_registers_on_its_own() {
    type Register = fn(&mut RegistryBuilder) -> Result<(), RegisterError>;
    let cases: &[(&str, Register)] = &[
        #[cfg(feature = "layer-background")]
        ("background", layers::background::register),
        #[cfg(feature = "layer-circle")]
        ("circle", layers::circle::register),
        #[cfg(feature = "layer-color-relief")]
        ("color-relief", layers::color_relief::register),
        #[cfg(feature = "layer-fill")]
        ("fill", layers::fill::register),
        #[cfg(feature = "layer-fill-extrusion")]
        ("fill-extrusion", layers::fill_extrusion::register),
        #[cfg(feature = "layer-heatmap")]
        ("heatmap", layers::heatmap::register),
        #[cfg(feature = "layer-hillshade")]
        ("hillshade", layers::hillshade::register),
        #[cfg(feature = "layer-line")]
        ("line", layers::line::register),
        #[cfg(feature = "layer-raster")]
        ("raster", layers::raster::register),
        #[cfg(feature = "layer-symbol")]
        ("symbol", layers::symbol::register),
    ];
    for &(name, register) in cases {
        let mut builder = RegistryBuilder::new();
        register(&mut builder).unwrap();
        assert_eq!(register(&mut builder), Err(RegisterError::Duplicate(name.to_owned())), "{name}");
        let registry = builder.build();
        let names: Vec<_> =
            registry.style().layer_types().map(|layer_type| layer_type.info().name.into_owned()).collect();
        assert_eq!(names, [name]);
    }
}
