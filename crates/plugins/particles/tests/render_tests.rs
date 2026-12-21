//! Render-test suite and runtime integration tests for
//! `org.maplibre.mlnrs.plugin.particle-overlay` (`mln-rs-particles`).

use std::time::Duration;

use mln_engine::map::MapMode;
use mln_engine::target::{DemandMode, FrameDisposition};
use mln_engine::{Context, ContextOptions, Map, MapOptions, MapTarget, RegistryBuilder};
use mln_style::bitmap::PremultipliedImage;
use mln_style::image::StyleImage;
use mln_style::size::Size;
use mln_style::time::Instant;
use rstest::rstest;

fn run_render_tests(name: &str, tile_worker_codec: usize) {
    let (built, tmp) = (env!("CARGO_MANIFEST_DIR"), env!("CARGO_TARGET_TMPDIR"));
    assert!(
        render_test::crate_tests_pass(built, tmp, name, tile_worker_codec, |builder| {
            mln_particles::register(builder)?;
            builder.add_projection_plugin(mln_projections::Epsg4326Plugin::new())
        }),
        "particles render tests failed (tile_worker_codec={tile_worker_codec})"
    );
}

#[test]
fn render_tests() {
    run_render_tests("particles_render_tests", 0);
}

#[test]
fn render_tests_through_the_codec() {
    run_render_tests("particles_render_tests_through_the_codec", 2);
}

struct OffscreenHarness {
    map: Map,
    start: Instant,
}

impl OffscreenHarness {
    fn new(size: Size, style: &str, start: Instant) -> Self {
        let mut builder = RegistryBuilder::new();
        mln_builtins::register_builtins(&mut builder).unwrap();
        mln_particles::register(&mut builder).unwrap();
        let registry = builder.build();

        let context = Context::with_registry(&ContextOptions::default(), registry).unwrap();
        let options = MapOptions { map_mode: MapMode::Continuous, size, scale_factor: 1.0, ..Default::default() };
        let mut map = context.create_map(options).unwrap();
        map.hold_frame_clock(start);
        let target = MapTarget::Offscreen { size, device: Some(render_test::harness_device().unwrap()) };
        map.set_target(target).unwrap();
        map.set_style_json(style).unwrap();

        Self { map, start }
    }

    fn add_image(&mut self, image: StyleImage) {
        self.map.set_style_image(image).unwrap();
    }

    fn add_layer(&mut self, json: &str) {
        self.map.add_style_layer_json(json, None).unwrap();
    }

    fn remove_layer(&mut self, layer_id: &str) {
        self.map.remove_style_layer(layer_id).unwrap();
    }

    fn set_layer_property(&mut self, layer_id: &str, name: &str, json: &str) {
        self.map.set_style_layer_property(layer_id, name, json).unwrap();
    }

    fn render_at(&mut self, offset: Duration) -> PremultipliedImage {
        self.map.hold_frame_clock(self.start + offset);
        self.map.request_repaint().unwrap();
        let frame = self.map.render(DemandMode::Force).unwrap();
        assert_eq!(frame.disposition, FrameDisposition::Rendered);
        self.map.read_pixels().unwrap()
    }
}

fn solid_rgba_image(id: &str, rgba: [u8; 4]) -> StyleImage {
    let size = Size::new(16, 16);
    let mut data = Vec::with_capacity((size.width * size.height * 4) as usize);
    for _ in 0..(size.width * size.height) {
        data.extend_from_slice(&rgba);
    }
    let bitmap = PremultipliedImage::from_vec(size, data);
    StyleImage::new(id.to_owned(), bitmap, 1.0, false, Vec::new(), Vec::new(), None, None, None).unwrap()
}

fn sdf_disc_image(id: &str) -> StyleImage {
    let size = Size::new(16, 16);
    let mut data = Vec::with_capacity((size.width * size.height * 4) as usize);
    for y in 0..size.height {
        for x in 0..size.width {
            let dx = x as f32 + 0.5 - 8.0;
            let dy = y as f32 + 0.5 - 8.0;
            let dist = dx.hypot(dy) - 5.0;
            let alpha = (0.75 - dist / 4.0).clamp(0.0, 1.0);
            let a = (alpha * 255.0).round() as u8;
            data.extend_from_slice(&[a, a, a, a]);
        }
    }
    let bitmap = PremultipliedImage::from_vec(size, data);
    StyleImage::new(id.to_owned(), bitmap, 1.0, true, Vec::new(), Vec::new(), None, None, None).unwrap()
}

fn sprite_style(image_name: &str, color: &str) -> String {
    format!(
        r##"{{
  "version": 8,
  "center": [0, 0],
  "zoom": 12,
  "pitch": 45,
  "sources": {{}},
  "layers": [
    {{"id": "bg", "type": "background", "paint": {{"background-color": "#000000"}}}},
    {{
      "id": "particles",
      "type": "org.maplibre.mlnrs.plugin.particle-overlay",
      "paint": {{
        "particle-density": 20,
        "particle-color": "{color}",
        "particle-size": 16,
        "particle-image": "{image_name}",
        "particle-time": 1.0
      }}
    }}
  ]
}}"##
    )
}

#[test]
fn custom_rgba_and_sdf_style_images_render_and_missing_image_draws_nothing() {
    let size = Size::new(128, 128);
    let t0 = Instant::now();

    // 1. Custom RGBA style image renders red pixels.
    let mut rgba_harness = OffscreenHarness::new(size, &sprite_style("red-square", "#ffffff"), t0);
    rgba_harness.add_image(solid_rgba_image("red-square", [255, 0, 0, 255]));
    let rgba_img = rgba_harness.render_at(Duration::ZERO);
    let red_pixels = rgba_img
        .data
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| px[0] > 150 && px[0] > px[1].saturating_add(100) && px[0] > px[2].saturating_add(100))
        .count();
    assert!(red_pixels > 0, "expected RGBA style image to render red pixels");

    // 2. Custom SDF style image tinted blue renders blue pixels.
    let mut sdf_harness = OffscreenHarness::new(size, &sprite_style("blue-sdf", "#0000ff"), t0);
    sdf_harness.add_image(sdf_disc_image("blue-sdf"));
    let sdf_img = sdf_harness.render_at(Duration::ZERO);
    let blue_pixels = sdf_img
        .data
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| px[2] > 150 && px[2] > px[0].saturating_add(100) && px[2] > px[1].saturating_add(100))
        .count();
    assert!(blue_pixels > 0, "expected SDF style image to render blue pixels");

    // 3. Missing style image draws zero non-background pixels (no fallback to circles).
    let mut missing_harness = OffscreenHarness::new(size, &sprite_style("nonexistent", "#ffffff"), t0);
    let missing_img = missing_harness.render_at(Duration::ZERO);
    let non_bg_pixels =
        missing_img.data.as_chunks::<4>().0.iter().filter(|px| px[0] != 0 || px[1] != 0 || px[2] != 0).count();
    assert_eq!(non_bg_pixels, 0, "missing particle-image must draw nothing instead of falling back to circles");
}

fn animation_style(particle_time: Option<f32>) -> String {
    let time_line = match particle_time {
        Some(t) => format!(r#", "particle-time": {t}"#),
        None => String::new(),
    };
    format!(
        r##"{{
  "version": 8,
  "center": [0, 0],
  "zoom": 12,
  "pitch": 50,
  "sources": {{}},
  "layers": [
    {{"id": "bg", "type": "background", "paint": {{"background-color": "#000000"}}}},
    {{
      "id": "particles",
      "type": "org.maplibre.mlnrs.plugin.particle-overlay",
      "paint": {{
        "particle-density": 14,
        "particle-color": "#ffffff",
        "particle-size": 10,
        "particle-speed": 150{time_line}
      }}
    }}
  ]
}}"##
    )
}

#[test]
fn host_frame_clock_drives_animation_and_particle_time_freezes_it() {
    let size = Size::new(128, 128);
    let t0 = Instant::now();

    // Live overlay (particle-time omitted / < 0) animates when the held clock advances.
    let mut live = OffscreenHarness::new(size, &animation_style(None), t0);
    let live_t0 = live.render_at(Duration::ZERO);
    let live_t1 = live.render_at(Duration::from_millis(500));
    assert!(
        live_t0.data.as_chunks::<4>().0.iter().any(|px| px[0] > 0 || px[1] > 0 || px[2] > 0),
        "live particle overlay should render visible particles"
    );
    assert_ne!(live_t0.data, live_t1.data, "live particle overlay must advance with the host frame clock");

    // Frozen overlay (particle-time >= 0) stays identical across clock advances.
    let mut frozen = OffscreenHarness::new(size, &animation_style(Some(2.5)), t0);
    let frozen_t0 = frozen.render_at(Duration::ZERO);
    let frozen_t1 = frozen.render_at(Duration::from_millis(500));
    assert!(
        frozen_t0.data.as_chunks::<4>().0.iter().any(|px| px[0] > 0 || px[1] > 0 || px[2] > 0),
        "frozen particle overlay should render visible particles"
    );
    assert_eq!(frozen_t0.data, frozen_t1.data, "explicit particle-time >= 0 must freeze animation");
}

#[test]
fn a_layer_added_later_animates_on_the_clock_earlier_layers_started() {
    let size = Size::new(128, 128);
    let t0 = Instant::now();
    let layer = |id: &str| {
        format!(
            r##"{{"id": "{id}", "type": "org.maplibre.mlnrs.plugin.particle-overlay", "paint": {{
              "particle-density": 14, "particle-color": "#ffffff", "particle-size": 10, "particle-speed": 150
            }}}}"##
        )
    };

    // The first live layer starts the clock at `t0`.
    let mut harness = OffscreenHarness::new(size, &animation_style(None), t0);
    harness.render_at(Duration::ZERO);

    // A layer added two seconds later is two seconds into the same simulation,
    // not at its start.
    harness.remove_layer("particles");
    harness.add_layer(&layer("later"));
    let live = harness.render_at(Duration::from_secs(2));
    harness.set_layer_property("later", "particle-time", "2");
    let frozen_at_two = harness.render_at(Duration::from_secs(2));
    harness.set_layer_property("later", "particle-time", "0");
    let frozen_at_zero = harness.render_at(Duration::from_secs(2));

    assert_ne!(frozen_at_two.data, frozen_at_zero.data, "the overlay must move between 0 s and 2 s");
    assert_eq!(live.data, frozen_at_two.data, "a layer added at 2 s must draw as the simulation does at 2 s");
}

/// A change to the motion starts from where the particles are. Its transition
/// starts at the old motion, so the next frame draws the particles one frame on
/// at that motion, exactly as a layer that kept it does, rather than swept
/// through all the time elapsed at a new one.
#[rstest]
#[case::speed("particle-speed", "15")]
#[case::direction("particle-direction", "180")]
#[case::elevation("particle-elevation", "60")]
#[case::spread("particle-spread", "120")]
fn a_motion_transition_starts_from_where_particles_are(#[case] property: &str, #[case] value: &str) {
    let size = Size::new(128, 128);
    let t0 = Instant::now();
    let frame = Duration::from_millis(16);
    let render = |change: Option<(&str, &str)>| {
        let mut harness = OffscreenHarness::new(size, &animation_style(None), t0);
        // Tilted, so that the direction changes the motion.
        harness.set_layer_property("particles", "particle-elevation", "-45");
        harness.render_at(Duration::ZERO);
        harness.render_at(Duration::from_secs(600));
        if let Some((property, value)) = change {
            harness.set_layer_property("particles", property, value);
        }
        harness.render_at(Duration::from_secs(600) + frame);
        harness.render_at(Duration::from_secs(600) + 2 * frame)
    };

    let kept = render(None);
    let changed = render(Some((property, value)));
    assert_eq!(changed.data, kept.data, "the first frame of a {property} transition must not sweep the particles");
}

fn blend_style(blend_mode: &str) -> String {
    format!(
        r##"{{
  "version": 8,
  "center": [0, 0],
  "zoom": 12,
  "pitch": 45,
  "sources": {{}},
  "layers": [
    {{"id": "bg", "type": "background", "paint": {{"background-color": "#404040"}}}},
    {{
      "id": "particles",
      "type": "org.maplibre.mlnrs.plugin.particle-overlay",
      "paint": {{
        "particle-layer-blend": "{blend_mode}",
        "particle-density": 24,
        "particle-color": "#808080",
        "particle-opacity": 0.8,
        "particle-size": 24,
        "particle-blur": 0.4,
        "particle-time": 1.5
      }}
    }}
  ]
}}"##
    )
}

fn rgb_sum(img: &PremultipliedImage) -> u64 {
    img.data.as_chunks::<4>().0.iter().map(|px| u64::from(px[0]) + u64::from(px[1]) + u64::from(px[2])).sum()
}

fn max_rgb_channel(img: &PremultipliedImage) -> u8 {
    img.data.as_chunks::<4>().0.iter().map(|px| px[0].max(px[1]).max(px[2])).max().unwrap_or(0)
}

#[test]
fn layer_blend_plus_lighter_brightens_over_background() {
    let size = Size::new(128, 128);
    let t0 = Instant::now();
    let bg_sum = u64::from(size.width) * u64::from(size.height) * 3 * 0x40;

    let mut plus_lighter_harness = OffscreenHarness::new(size, &blend_style("plus-lighter"), t0);
    let plus_lighter = plus_lighter_harness.render_at(Duration::ZERO);

    let mut normal_harness = OffscreenHarness::new(size, &blend_style("normal"), t0);
    let normal = normal_harness.render_at(Duration::ZERO);

    let mut multiply_harness = OffscreenHarness::new(size, &blend_style("multiply"), t0);
    let multiply = multiply_harness.render_at(Duration::ZERO);

    let plus_sum = rgb_sum(&plus_lighter);
    let normal_sum = rgb_sum(&normal);
    let multiply_sum = rgb_sum(&multiply);

    assert_ne!(plus_lighter.data, normal.data, "plus-lighter must differ from normal");
    assert_ne!(plus_lighter.data, multiply.data, "plus-lighter must differ from multiply");
    assert!(
        plus_sum > normal_sum && normal_sum > bg_sum && bg_sum > multiply_sum,
        "expected plus-lighter ({plus_sum}) > normal ({normal_sum}) > background ({bg_sum}) > multiply ({multiply_sum})"
    );
    assert!(
        max_rgb_channel(&plus_lighter) > 140,
        "plus-lighter over #404040 with #808080 particles must brighten past normal's #80 ceiling (got {})",
        max_rgb_channel(&plus_lighter)
    );
}

#[test]
fn layer_blend_set_back_to_normal_draws_like_a_normal_layer() {
    let size = Size::new(128, 128);
    let t0 = Instant::now();

    let mut normal_harness = OffscreenHarness::new(size, &blend_style("normal"), t0);
    let normal = normal_harness.render_at(Duration::ZERO);

    let mut switched_harness = OffscreenHarness::new(size, &blend_style("plus-lighter"), t0);
    let plus_lighter = switched_harness.render_at(Duration::ZERO);
    switched_harness.set_layer_property("particles", "particle-layer-blend", r#""normal""#);
    let switched = switched_harness.render_at(Duration::ZERO);

    assert_ne!(plus_lighter.data, normal.data, "plus-lighter must differ from normal");
    assert_eq!(switched.data, normal.data, "a layer set back to normal must stop compositing with plus-lighter");
}

#[test]
fn rectangular_sprite_preserves_aspect_ratio() {
    let size = Size::new(128, 128);
    let t0 = Instant::now();
    let style = r##"{
  "version": 8,
  "center": [0, 0],
  "zoom": 12,
  "pitch": 0,
  "sources": {},
  "layers": [
    {"id": "bg", "type": "background", "paint": {"background-color": "#000000"}},
    {
      "id": "bars",
      "type": "org.maplibre.mlnrs.plugin.particle-overlay",
      "paint": {
        "particle-image": "bar",
        "particle-density": 1.5,
        "particle-color": "#ffffff",
        "particle-size": 32,
        "particle-spin": 0,
        "particle-stretch": 0,
        "particle-speed": 0,
        "particle-time": 0
      }
    }
  ]
}"##;

    // 32x8 (4:1 wide) solid white premultiplied RGBA sprite.
    let img_size = Size::new(32, 8);
    let data = vec![255u8; (img_size.width * img_size.height * 4) as usize];
    let bar = StyleImage::new(
        "bar".to_owned(),
        PremultipliedImage::from_vec(img_size, data),
        1.0,
        false,
        Vec::new(),
        Vec::new(),
        None,
        None,
        None,
    )
    .unwrap();

    let mut harness = OffscreenHarness::new(size, style, t0);
    harness.add_image(bar);
    let frame = harness.render_at(Duration::ZERO);
    let (w, h) = (size.width as usize, size.height as usize);
    let lit = |x: usize, y: usize| frame.data[(y * w + x) * 4] > 128;

    let mut max_horiz_run = 0usize;
    for y in 0..h {
        let mut run = 0usize;
        for x in 0..w {
            if lit(x, y) {
                run += 1;
                max_horiz_run = max_horiz_run.max(run);
            } else {
                run = 0;
            }
        }
    }
    let mut max_vert_run = 0usize;
    for x in 0..w {
        let mut run = 0usize;
        for y in 0..h {
            if lit(x, y) {
                run += 1;
                max_vert_run = max_vert_run.max(run);
            } else {
                run = 0;
            }
        }
    }
    assert!(max_horiz_run >= 12, "expected visible horizontal bar sprite (max_horiz_run={max_horiz_run})");
    assert!(
        max_horiz_run >= max_vert_run * 2,
        "4:1 rectangular sprite should stay wider than tall (max_horiz_run={max_horiz_run}, max_vert_run={max_vert_run})"
    );
}

#[test]
fn frozen_moving_particles_stay_world_locked_across_fractional_zooms() {
    let size = Size::new(128, 128);
    let t0 = Instant::now();
    let style_at = |zoom: f64| {
        format!(
            r##"{{
  "version": 8,
  "center": [0, 0],
  "zoom": {zoom},
  "pitch": 0,
  "sources": {{}},
  "layers": [
    {{"id": "bg", "type": "background", "paint": {{"background-color": "#000000"}}}},
    {{
      "id": "moving",
      "type": "org.maplibre.mlnrs.plugin.particle-overlay",
      "paint": {{
        "particle-density": 4,
        "particle-color": "#ffffff",
        "particle-size": 10,
        "particle-blur": 0,
        "particle-direction": 90,
        "particle-elevation": 0,
        "particle-spread": 0,
        "particle-speed": 600,
        "particle-turbulence": 20,
        "particle-time": 4.0
      }}
    }}
  ]
}}"##
        )
    };

    let mut a_harness = OffscreenHarness::new(size, &style_at(12.05), t0);
    let frame_a = a_harness.render_at(Duration::ZERO);
    let mut b_harness = OffscreenHarness::new(size, &style_at(12.10), t0);
    let frame_b = b_harness.render_at(Duration::ZERO);

    let mut lit_a = 0usize;
    let mut overlap = 0usize;
    for (pa, pb) in frame_a.data.as_chunks::<4>().0.iter().zip(frame_b.data.as_chunks::<4>().0.iter()) {
        if pa[0] > 100 {
            lit_a += 1;
            if pb[0] > 100 {
                overlap += 1;
            }
        }
    }
    assert!(lit_a > 40, "expected moving frozen particles to draw pixels (lit_a={lit_a})");
    // A 0.05 zoom step scales world positions by only ~3.5%, so particles
    // anchored in their octave stay largely overlapping instead of drifting
    // ~80 px across the screen when motion is unscaled.
    assert!(
        overlap * 3 >= lit_a,
        "frozen moving particles drifted across fractional zoom (overlap={overlap} / lit_a={lit_a})"
    );
}

#[test]
fn near_plane_clips_tail_behind_eye_without_culling_visible_head() {
    let size = Size::new(256, 256);
    let t0 = Instant::now();
    let style = r##"{
  "version": 8,
  "center": [0, 0],
  "zoom": 12,
  "pitch": 0,
  "sources": {},
  "layers": [
    {"id": "bg", "type": "background", "paint": {"background-color": "#000000"}},
    {
      "id": "streaks",
      "type": "org.maplibre.mlnrs.plugin.particle-overlay",
      "paint": {
        "particle-density": 6,
        "particle-color": "#ffffff",
        "particle-size": 5,
        "particle-elevation": -90,
        "particle-spread": 0,
        "particle-speed": 520,
        "particle-stretch": 1.0,
        "particle-time": 1.0
      }
    }
  ]
}"##;

    let mut harness = OffscreenHarness::new(size, style, t0);
    let frame = harness.render_at(Duration::ZERO);
    let lit = frame.data.as_chunks::<4>().0.iter().filter(|px| px[0] > 64).count();
    assert!(lit > 100, "streaks with tails behind the eye must clip to near plane instead of vanishing (lit={lit})");
}
