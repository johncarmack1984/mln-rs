use mln_rs::mln_style::color::Color;
use mln_rs::mln_style::size::Size;

use crate::support::{StillMap, StillOptions, center_pixel, pixel};

#[test]
fn clear_color_paints_uncovered_pixels_blends_translucent_backgrounds_and_frames_the_globe() {
    let mut map = StillMap::new(StillOptions { size: Size::new(256, 256), ..StillOptions::default() });

    // Default clear color is transparent.
    map.load_json(r#"{"version": 8, "sources": {}, "layers": []}"#);
    assert_eq!(center_pixel(&map.render()), [0, 0, 0, 0]);

    // Custom clear color clears premultiplied.
    map.map.set_clear_color(Color::rgba(0.2, 0.4, 0.8, 0.5));
    let [r, g, b, a] = center_pixel(&map.render());
    assert!(
        (i16::from(r) - 26).abs() <= 1
            && (i16::from(g) - 51).abs() <= 1
            && (i16::from(b) - 102).abs() <= 1
            && (i16::from(a) - 128).abs() <= 1,
        "{:?}",
        [r, g, b, a]
    );

    // A translucent background layer blends over a non-transparent clear color instead of replacing it.
    map.map.set_clear_color(Color::rgba(1.0, 0.0, 0.0, 1.0));
    map.load_json(
        r#"{"version": 8, "sources": {}, "layers": [
            {"id": "bg", "type": "background", "paint": {"background-color": "rgb(0, 255, 0)", "background-opacity": 0.5}}
        ]}"#,
    );
    let [r, g, b, a] = center_pixel(&map.render());
    assert!(
        (i16::from(r) - 128).abs() <= 1 && (i16::from(g) - 128).abs() <= 1 && b == 0 && a == 255,
        "{:?}",
        [r, g, b, a]
    );

    // On a globe with an opaque background layer, off-globe corners show clear_color while the sphere shows white.
    map.map.set_clear_color(Color::rgba(0.0, 0.0, 1.0, 1.0));
    map.load_json(
        r#"{"version": 8, "projection": {"type": "globe"}, "sources": {}, "layers": [
            {"id": "bg", "type": "background", "paint": {"background-color": "rgb(255, 255, 255)"}}
        ]}"#,
    );
    let image = map.render();
    assert_eq!(pixel(&image, 0, 0), [0, 0, 255, 255]);
    assert_eq!(center_pixel(&image), [255, 255, 255, 255]);
}
