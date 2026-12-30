use std::path::Path;

use crate::common::RegistryBuilder;

#[test]
#[cfg_attr(
    any(target_os = "ios", target_os = "android", target_env = "ohos"),
    ignore = "reads crates/plugins/vector-sprites's render tests, which a device's copy of this package lacks"
)]
fn vector_sprites_render_tests_via_c_plugin_abi() {
    let mut builder = RegistryBuilder::with_builtins().expect("registry builder");
    builder.load_plugin(|reg| mln_vector_sprites::register(reg)).expect("register vector-sprites plugin");
    let registry = builder.build().expect("build registry");
    let extracted = maplibre_native_c::extract_registry(registry.raw()).expect("resolve registry handle");
    let engine_registry = extracted.registry();

    let package = std::env::var_os("CARGO_MANIFEST_DIR").expect("Cargo sets CARGO_MANIFEST_DIR");
    let manifest = Path::new(&package).join("../../crates/plugins/vector-sprites/render-tests/manifest.json");
    let output = tempfile::tempdir().expect("tempdir");
    let mut arguments = render_test::Arguments::new(manifest, output.path().to_path_buf());
    arguments.filter = Some("data-uri|template-url".into());
    let summary =
        render_test::run(&arguments, Some(render_test::map::factory(engine_registry))).expect("render-test run");
    assert!(summary.passed(), "C-ABI vector-sprites render tests failed: {:?}", summary.statistics);
    assert!(!summary.results.is_empty(), "expected vector-sprites render tests to run");
}
