use mln_engine::{RegistryBuilder, Repaint};
use mln_style::time::Instant;
use mln_style::{PropertyEvaluationParameters, Style};
use rstest::rstest;

#[test]
fn render_tests() {
    assert!(render_test::crate_tests_pass(
        env!("CARGO_MANIFEST_DIR"),
        env!("CARGO_TARGET_TMPDIR"),
        "render_tests_space",
        0,
        mln_space::register
    ));
}

#[rstest]
#[case::steady("{}", false)]
#[case::sampled(r#"{"star-density-image":"milky-way","star-center":[140,-13],"star-roll":25}"#, false)]
#[case::live(r#"{"star-twinkle":0.5}"#, true)]
#[case::frozen(r#"{"star-twinkle":0.5,"star-time":1}"#, false)]
#[case::stopped(r#"{"star-twinkle":0.5,"star-twinkle-speed":0}"#, false)]
#[case::empty(r#"{"star-twinkle":0.5,"star-density":0}"#, false)]
#[case::transparent(r#"{"star-twinkle":0.5,"star-opacity":0}"#, false)]
#[case::off_at_this_zoom(r#"{"star-twinkle":0.5,"star-size":["step",["zoom"],0,4,2]}"#, false)]
fn only_visible_live_twinkles_request_frames(#[case] paint: &str, #[case] repaint: bool) {
    let mut builder = RegistryBuilder::new();
    mln_builtins::register_builtins(&mut builder).unwrap();
    mln_space::register(&mut builder).unwrap();
    let registry = builder.build();
    let json = format!(
        r#"{{"version":8,"sources":{{}},"layers":[{{"type":"org.maplibre.mlnrs.plugin.starfield","id":"stars","paint":{paint}}}]}}"#
    );
    let style = Style::from_json(registry.style(), &json).unwrap();
    let mut layer = registry
        .layer_type("org.maplibre.mlnrs.plugin.starfield")
        .unwrap()
        .create_render_layer(style.layer("stars").unwrap().style())
        .unwrap();
    let mut parameters = PropertyEvaluationParameters::new(2.0);
    parameters.now = Some(Instant::now());
    layer.evaluate(&parameters);
    assert_eq!(layer.repaint() == Repaint::Now, repaint);
    parameters.now = None;
    layer.evaluate(&parameters);
    assert_ne!(layer.repaint(), Repaint::Now);
}
