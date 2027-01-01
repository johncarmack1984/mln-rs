use mln_style::bitmap::PremultipliedImage;
use mln_style::image::{ImageContent, StyleImage, TextFit};

use crate::image::decode_image;
use crate::image::sprite::sprite_parser::{SpriteImageSpec, create_style_image, parse_sprite};

fn read_file(name: &str) -> Vec<u8> {
    let path = std::path::Path::new(&std::env::var_os("CARGO_MANIFEST_DIR").unwrap())
        .join("testdata/test/fixtures/annotations")
        .join(name);
    std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

fn read_image(name: &str) -> PremultipliedImage {
    decode_image(&read_file(name)).unwrap()
}

/// The 200x299 sprite sheet.
fn emerald() -> PremultipliedImage {
    read_image("emerald.png")
}

fn create(
    image: &PremultipliedImage,
    x: i32,
    y: i32,
    width: i32,
    height: i32,
    ratio: f64,
) -> Result<StyleImage, mln_style::error::Error> {
    create_style_image("test", image, SpriteImageSpec { x, y, width, height, ratio, ..Default::default() })
}

/// A sprite of one image, `interstate_1`, 40x42 at 100,44, with `extra`
/// members.
fn interstate(extra: &str) -> Vec<u8> {
    format!(r#"{{ "interstate_1": {{ "width": 40, "height": 42, "x": 100, "y": 44, "pixelRatio": 1, {extra} }} }}"#)
        .into_bytes()
}

#[test]
fn an_image_outside_its_sheet_or_of_invalid_metrics_is_an_error() {
    let sheet = emerald();
    // (x, y, width, height, ratio)
    let cases: [(i32, i32, i32, i32, f64); 13] = [
        (0, 0, 0, 16, 1.0),
        (0, 0, 16, 0, 1.0),
        (0, 0, -1, 16, 1.0),
        (0, 0, 16, -1, 1.0),
        (0, 0, 1, 1, 0.0),
        (0, 0, 1, 1, -1.0),
        (0, 0, 1, 1, 23.0),
        (0, 0, 2048, 16, 1.0),
        (0, 0, 16, 1025, 1.0),
        (-1, 0, 16, 16, 1.0),
        (0, -1, 16, 16, 1.0),
        (0, 0, 201, 16, 1.0),
        (0, 0, 16, 300, 1.0),
    ];
    for (x, y, w, h, ratio) in cases {
        let metrics = format!("width={w} height={h} x={x} y={y} image_width=200 image_height=299 ratio={ratio}");
        assert!(create(&sheet, x, y, w, h, ratio).is_err(), "{metrics}");
    }

    let stretch = create_style_image(
        "test",
        &sheet,
        SpriteImageSpec { width: 16, height: 16, ratio: 1.0, stretch_x: vec![(-1.0, 3.0)], ..Default::default() },
    );
    assert!(stretch.is_err());

    let content = Some(ImageContent { left: 14.0, top: 14.0, right: 12.0, bottom: 10.0 });
    let content = create_style_image(
        "test",
        &sheet,
        SpriteImageSpec { width: 16, height: 16, ratio: 1.0, content, ..Default::default() },
    );
    assert!(content.is_err());
}

#[test]
fn an_image_takes_its_pixels_from_its_sheet_at_any_ratio() {
    // (sheet, x, y, size, ratio, expected pixels)
    let cases = [
        ("emerald.png", 177, 187, 18, 1.0, "result-spriteimagecreation1x-museum.png"),
        ("emerald@2x.png", 354, 374, 36, 2.0, "result-spriteimagecreation2x.png"),
        ("emerald@2x.png", 354, 374, 36, 1.5, "result-spriteimagecreation1_5x-museum.png"),
        ("emerald@2x.png", 314, 518, 35, 1.5, "result-spriteimagecreation1_5x-hospital.png"),
    ];
    for (sheet, x, y, size, ratio, expected) in cases {
        let image = create(&read_image(sheet), x, y, size, size, ratio).unwrap();
        assert_eq!(f64::from(image.pixel_ratio), ratio, "{expected}");
        assert_eq!(image.pixels(), Some(&read_image(expected)), "{expected}");
    }
}

#[test]
fn a_sprite_has_an_image_for_each_entry() {
    let json = read_file("emerald.json");
    let images = parse_sprite("default", &emerald(), &json).unwrap();

    let entries = mln_wire::json::parse_bytes(&json).unwrap();
    let entries = entries.as_object().unwrap();
    let mut names: Vec<&str> = images.iter().map(|image| image.id.as_str()).collect();
    names.sort_unstable();
    let mut keys: Vec<&str> = entries.keys().collect();
    keys.sort_unstable();
    assert_eq!(names, keys);
    let metro = images.iter().find(|image| image.id == "generic-metro").unwrap();
    assert_eq!(metro.pixels(), Some(&read_image("result-spriteparsing.png")));
}

#[test]
fn an_entry_s_metadata_parses() {
    let json = interstate(
        r#""stretchX": [[2, 14]], "stretchY": [[0, 4], [12, 16]], "content": [2, 2, 14, 14],
        "textFitWidth": "stretchOrShrink", "textFitHeight": "proportional""#,
    );
    let images = parse_sprite("default", &emerald(), &json).unwrap();
    let image = &images[0];
    assert_eq!(image.stretch_x, [(2.0, 14.0)]);
    assert_eq!(image.stretch_y, [(0.0, 4.0), (12.0, 16.0)]);
    assert_eq!(image.content, Some(ImageContent { left: 2.0, top: 2.0, right: 14.0, bottom: 14.0 }));
    assert_eq!(image.text_fit_width, Some(TextFit::StretchOrShrink));
    assert_eq!(image.text_fit_height, Some(TextFit::Proportional));

    let images = parse_sprite("default", &emerald(), &interstate(r#""textFitHeight": "stretchOnly""#)).unwrap();
    assert_eq!(images[0].text_fit_width, None);
    assert_eq!(images[0].text_fit_height, Some(TextFit::StretchOnly));
}

#[test]
fn invalid_json_fails_to_parse() {
    let err = parse_sprite("default", &emerald(), br#"{ "image": " }"#).expect_err("invalid JSON");
    assert!(err.to_string().starts_with("Failed to parse JSON: "), "{err}");
}

#[test]
fn a_member_of_the_wrong_kind_is_left_out() {
    let sheet = emerald();

    let cases = [
        (r#""width": 32.5"#, false),
        (r#""x": "1""#, true),
        (r#""y": 1e3"#, true),
        (r#""height": 18446744073709551616"#, false),
        (r#""pixelRatio": "2""#, true),
        (r#""pixelRatio": null"#, true),
        (r#""sdf": 1"#, true),
        (r#""stretchX": {}"#, true),
        (r#""stretchX": [[[]]]"#, true),
        (r#""stretchX": [[4, false]]"#, true),
        (r#""stretchY": [[1, 2, 3]]"#, true),
        (r#""stretchY": "[[1, 2]]""#, true),
        (r#""content": []"#, true),
        (r#""content": [4, 4, 4, true]"#, true),
        (r#""content": [1, 2, 3, 4, 5]"#, true),
        (r#""content": {"left": 1}"#, true),
        (r#""textFitWidth": null"#, true),
        (r#""textFitHeight": 0"#, true),
        (r#""textFitWidth": "invalid""#, true),
    ];
    for (member, kept) in cases {
        let images = parse_sprite("default", &sheet, &interstate(member)).unwrap();
        assert_eq!(images.len(), usize::from(kept), "{member}");
    }
}

/// An entry takes 0 for a missing or invalid number, which the metrics may
/// reject.
#[test]
fn an_entry_without_valid_metrics_is_left_out() {
    let cases = [
        (r#"{ "width": 32, "height": 32 }"#, 1),
        ("{}", 0),
        (r#"{ "width": 65536, "height": 32 }"#, 0),
        (r#"{ "width": -1, "height": 32 }"#, 0),
    ];
    for (entry, count) in cases {
        let images = parse_sprite("default", &emerald(), format!(r#"{{ "image": {entry} }}"#).as_bytes()).unwrap();
        assert_eq!(images.len(), count, "{entry}");
    }

    let images = parse_sprite("default", &emerald(), br#"{ "image": { "width": 32, "height": 32, "pixelRatio": 0 } }"#);
    assert!(images.unwrap().is_empty());
}

#[test]
fn a_lenient_entry_keeps_its_valid_members() {
    let json = interstate(r#""sdf": "yes", "stretchX": [[2, 4], [6], [8.5, 10]], "content": [1, 2, 3, 4.25]"#);
    let images = parse_sprite("default", &emerald(), &json).unwrap();
    let image = &images[0];
    assert!(!image.sdf);
    assert_eq!(image.stretch_x, [(2.0, 4.0), (8.5, 10.0)]);
    assert_eq!(image.content, Some(ImageContent { left: 1.0, top: 2.0, right: 3.0, bottom: 4.25 }));
}

#[test]
fn entries_that_arent_objects_are_skipped() {
    let json = br#"{ "a": 1, "b": [], "c": null, "image": { "width": 16, "height": 16 } }"#;
    let images = parse_sprite("default", &emerald(), json).unwrap();
    assert_eq!(images.iter().map(|image| image.id.as_str()).collect::<Vec<_>>(), ["image"]);
}

#[test]
fn the_images_of_another_sprite_take_its_id() {
    let images = parse_sprite("extra", &emerald(), br#"{ "image": { "width": 16, "height": 16 } }"#).unwrap();
    assert_eq!("extra:image", images[0].id);
}

#[test]
fn a_root_that_isnt_an_object_fails_to_parse() {
    for json in [&b"[]"[..], b"null", b"1"] {
        let err = parse_sprite("default", &emerald(), json).expect_err("a root that isn't an object");
        assert_eq!("Sprite JSON root must be an object", err.message(), "{}", String::from_utf8_lossy(json));
    }
}

#[test]
fn the_last_of_duplicate_entries_wins() {
    let json = br#"{ "image": { "width": 16, "height": 16 }, "image": { "width": 8, "height": 8 } }"#;
    let images = parse_sprite("default", &emerald(), json).unwrap();
    assert_eq!(1, images.len());
    assert_eq!(8, images[0].size().width);
}
