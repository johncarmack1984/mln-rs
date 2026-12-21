//! Multi-backend render tests for `org.maplibre.mlnrs.plugin.gltf` (`render-tests/`),
//! exercised both on the map's thread pool (`tile_worker_codec = 0`) and
//! through the worker codec (`tile_worker_codec = 2`).

fn run(name: &str, tile_worker_codec: usize) {
    let (built, tmp) = (env!("CARGO_MANIFEST_DIR"), env!("CARGO_TARGET_TMPDIR"));
    assert!(
        render_test::crate_tests_pass(built, tmp, name, tile_worker_codec, |builder| {
            builder.add_layer_plugin(mln_gltf::GltfPlugin::new())?;
            builder.add_projection_plugin(mln_projections::Epsg3413Plugin::new())?;
            builder.add_projection_plugin(mln_projections::Epsg4326Plugin::new())
        }),
        "gltf render tests failed (tile_worker_codec={tile_worker_codec})"
    );
}

#[test]
fn render_tests() {
    run("gltf_render_tests", 0);
}

#[test]
fn render_tests_through_the_codec() {
    run("gltf_render_tests_through_the_codec", 2);
}
