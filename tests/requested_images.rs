//! The images that a style's layers ask for: which stay in the style, and
//! which names count as no image.

use std::sync::Arc;

use mln_rs::mln_engine::map::MapEvent;
use mln_rs::mln_engine::storage::{Kind, Response};
use mln_rs::mln_style::PropValue;
use mln_rs::mln_style::bitmap::PremultipliedImage;
use mln_rs::mln_style::expression::{Formatted, FormattedSection, Image};
use mln_rs::mln_style::layer::{Layer, LayerStyle};
use mln_rs::mln_style::layers::Symbol;
use mln_rs::mln_style::layers::symbol_layer_properties::layout_slots::TEXT_FIELD;
use mln_rs::mln_style::size::Size;

use crate::support::{StillMap, not_found, serve};

/// An image `id` of `side` by `side` red pixels, at pixel ratio 1.
fn red_image(id: &str, side: u32) -> mln_style::image::StyleImage {
    let pixels = PremultipliedImage::from_vec(Size::new(side, side), [255, 0, 0, 255].repeat((side * side) as usize));
    mln_style::image::StyleImage::new(id.to_owned(), pixels, 1.0, false, Vec::new(), Vec::new(), None, None, None)
        .expect("a style image")
}

/// Once the images the map was given for missing-image events take more than
/// the cache limit, rendering removes those no layer uses anymore and keeps
/// those still in use.
#[test]
fn rendering_trims_unused_requested_images_past_the_cache_limit() {
    let mut map = StillMap::still();
    map.load_json(
        r#"{
      "version": 8,
      "sources": {
        "points": {"type": "geojson", "data": {"type": "Feature", "properties": {},
          "geometry": {"type": "Point", "coordinates": [0, 0]}}}
      },
      "layers": [
        {"id": "used", "type": "symbol", "source": "points", "layout": {"icon-image": "used-icon"}},
        {"id": "unused", "type": "symbol", "source": "points", "layout": {"icon-image": "unused-icon"}}
      ]
    }"#,
    );
    map.render();
    // Together more than the limit of 819200 bytes.
    map.map.set_style_image(red_image("used-icon", 330)).unwrap();
    map.map.set_style_image(red_image("unused-icon", 330)).unwrap();
    map.render();
    let images = |map: &StillMap| ["used-icon", "unused-icon"].map(|id| map.map.style().image(id).is_some());
    assert_eq!(images(&map), [true, true]);

    map.map.set_style_layer_property("unused", "icon-image", r#""used-icon""#).unwrap();
    map.render();
    assert_eq!(images(&map), [true, false]);
}

/// An image section with an empty name is no image: the map reports no
/// missing image for it, nor for an empty `fill-pattern` or `icon-image`,
/// only for the image of a name that the style lacks.
#[test]
fn empty_image_name_is_no_image() {
    let mut map = StillMap::still();
    serve(&map.context, |resource| match resource.kind {
        Kind::Glyphs => Response::no_content(),
        _ => not_found(),
    });
    map.load_json(
        r#"{
      "version": 8,
      "sources": {
        "polygon": {"type": "geojson", "data": {"type": "Feature", "properties": {"image": ""},
          "geometry": {"type": "Polygon", "coordinates": [[[-10, -10], [10, -10], [10, 10], [-10, 10], [-10, -10]]]}}}
      },
      "layers": [
        {"id": "fill", "type": "fill", "source": "polygon", "paint": {"fill-pattern": ["get", "image"]}},
        {"id": "symbol", "type": "symbol", "source": "polygon", "layout": {"icon-image": ["get", "image"]}},
        {"id": "absent", "type": "symbol", "source": "polygon", "layout": {"icon-image": "absent"}}
      ]
    }"#,
    );
    // A `format` expression drops an empty image section, so only a layer
    // made in code can have one.
    let mut text = LayerStyle::new(Arc::new(Symbol), "text".to_owned(), "polygon".to_owned());
    *text.layout_mut().get_mut(TEXT_FIELD).unwrap() = PropValue::constant(Formatted::new(vec![
        FormattedSection::new("a".to_owned(), None, None, None),
        FormattedSection::from_image(Image::new("")),
    ]));
    map.map.add_style_layer(Layer::from_style(Arc::new(text), map.map.registry().style()), None).unwrap();
    map.render();

    let missing: Vec<String> = map
        .events
        .iter()
        .filter_map(|event| match event {
            MapEvent::StyleImageMissing { id } => Some(id.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(missing, ["absent"]);
}
