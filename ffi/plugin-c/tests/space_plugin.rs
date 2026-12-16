use std::path::Path;

use crate::common::RegistryBuilder;

#[test]
#[cfg_attr(
    any(target_os = "android", target_env = "ohos", target_os = "ios"),
    ignore = "the device only receives this package's fixtures"
)]
fn space_layers_render_through_the_plugin_abi() {
    let mut builder = RegistryBuilder::with_builtins().unwrap();
    builder.load_plugin(|reg| mln_space::register(reg)).unwrap();
    let registry = builder.build().unwrap();
    let extracted = maplibre_native_c::extract_registry(registry.raw()).unwrap();
    let package = std::env::var_os("CARGO_MANIFEST_DIR").unwrap();
    let manifest = Path::new(&package).join("../../crates/plugins/space/render-tests/manifest.json");
    let output = render_test::test_output_dir(env!("CARGO_TARGET_TMPDIR")).join("render_tests_space_abi");
    let arguments = render_test::Arguments::new(manifest, output);
    let summary = render_test::run(&arguments, Some(render_test::map::factory(extracted.registry()))).unwrap();
    assert_ne!(summary.results.len(), 0);
    assert!(summary.passed(), "{:?}", summary.results.iter().filter(|result| result.unexpected()).collect::<Vec<_>>());
}
