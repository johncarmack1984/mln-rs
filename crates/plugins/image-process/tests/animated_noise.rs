//! Verifies animated noise clock behavior (relative origin, deterministic clock
//! stepping, and static vs moving noise).

use std::time::Duration;

use mln_engine::map::MapMode;
use mln_engine::target::{DemandMode, FrameDisposition};
use mln_engine::{Context, ContextOptions, MapOptions, MapTarget, RegistryBuilder};
use mln_style::bitmap::PremultipliedImage;
use mln_style::size::Size;
use mln_style::time::Instant;

fn render_frames(style: &str, start: Instant, steps: &[Duration]) -> Vec<PremultipliedImage> {
    let size = Size::new(64, 48);
    let mut builder = RegistryBuilder::new();
    mln_builtins::register_builtins(&mut builder).unwrap();
    mln_image_process::register(&mut builder).unwrap();
    let registry = builder.build();

    let context = Context::with_registry(&ContextOptions::default(), registry).unwrap();
    let options = MapOptions { map_mode: MapMode::Continuous, size, scale_factor: 1.0, ..Default::default() };
    let mut map = context.create_map(options).unwrap();
    map.hold_frame_clock(start);
    map.set_target(MapTarget::Offscreen { size, device: Some(render_test::harness_device().unwrap()) }).unwrap();
    map.set_style_json(style).unwrap();

    let mut out = Vec::with_capacity(steps.len());
    for &offset in steps {
        map.hold_frame_clock(start + offset);
        map.request_repaint().unwrap();
        let frame = map.render(DemandMode::Force).unwrap();
        assert_eq!(frame.disposition, FrameDisposition::Rendered);
        out.push(map.read_pixels().unwrap());
    }
    out
}

fn noise_style(speed: f32) -> String {
    format!(
        r##"{{
  "version": 8,
  "center": [20.0, 20.0],
  "zoom": 3,
  "sources": {{}},
  "layers": [
    {{"id": "bg", "type": "background", "paint": {{"background-color": "#000000"}}}},
    {{
      "id": "noise",
      "type": "org.maplibre.mlnrs.plugin.image-process",
      "org.maplibre.mlnrs.plugin:operations": [
        {{"type": "gradient", "kind": "radial", "center": [0, 0], "radius": 40}},
        {{"type": "invert"}},
        {{"type": "noise", "size": 12, "amount": 0.45, "speed": {speed}, "anchor": "adaptive"}},
        {{"type": "color", "color": "#60c0ff"}}
      ]
    }}
  ]
}}"##
    )
}

#[test]
fn animated_noise_advances_deterministically_with_a_held_clock() {
    let t0 = Instant::now();
    let style = noise_style(20.0);
    let steps = [Duration::ZERO, Duration::from_millis(500)];

    let first_run = render_frames(&style, t0, &steps);
    assert_ne!(first_run[0].data, first_run[1].data, "animated noise should change when the clock advances");

    // A second map starting at a different wall-clock instant should produce
    // the exact same frames at the same relative elapsed durations.
    let second_run = render_frames(&style, t0 + Duration::from_secs(10), &steps);
    assert_eq!(first_run[0].data, second_run[0].data, "elapsed=0 should be independent of absolute start time");
    assert_eq!(first_run[1].data, second_run[1].data, "elapsed=500ms should be independent of absolute start time");

    // Static noise (speed = 0) stays unchanged across clock advances.
    let static_run = render_frames(&noise_style(0.0), t0, &steps);
    assert_eq!(static_run[0].data, static_run[1].data, "static noise should not change over time");
}
