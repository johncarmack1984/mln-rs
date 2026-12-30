fn run(name: &str, workers: usize) {
    let dir = std::env::var("CARGO_MANIFEST_DIR").unwrap();
    assert!(render_test::crate_tests_pass(&dir, env!("CARGO_TARGET_TMPDIR"), name, workers, |builder| {
        builder.enable_experimental_style();
        mln_vector_sprites::register(builder)
    }));
}

#[test]
fn vector_icons() {
    run("vector_icons", 0);
}

#[test]
fn vector_icons_with_tile_workers() {
    run("vector_icons_workers", 2);
}
