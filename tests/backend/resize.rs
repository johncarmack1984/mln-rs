//! A map whose size changes renders as a map made at the new size.

use mln_rs::LogicalExtent;
use mln_rs::mln_style::size::Size;

use crate::support::{StillMap, StillOptions, assert_same};

/// A heatmap over a grid of points that reaches every edge of the map: a
/// heatmap drawn at the wrong size shows as a cropped or shifted grid.
fn heatmap_style() -> String {
    let mut features = Vec::new();
    for x in -8..=8 {
        for y in -4..=4 {
            features.push(format!(
                r#"{{ "type": "Feature", "properties": {{}}, "geometry": {{ "type": "Point", "coordinates": [{}, {}] }} }}"#,
                x * 20,
                y * 15
            ));
        }
    }
    format!(
        r#"{{
  "version": 8,
  "center": [0, 0],
  "zoom": 0,
  "sources": {{
    "points": {{ "type": "geojson", "data": {{ "type": "FeatureCollection", "features": [{}] }} }}
  }},
  "layers": [
    {{ "id": "background", "type": "background", "paint": {{ "background-color": "white" }} }},
    {{ "id": "heatmap", "type": "heatmap", "source": "points",
      "paint": {{ "heatmap-radius": 12, "heatmap-intensity": 2 }} }}
  ]
}}"#,
        features.join(",")
    )
}

/// A still map of the heatmap, made at `size`.
fn heatmap_map(size: Size) -> StillMap {
    let mut map = StillMap::new(StillOptions { size, ..StillOptions::default() });
    map.load_json(&heatmap_style());
    map
}

/// A heatmap whose target resizes to each size in turn, and back to the
/// first, renders as a map made at that size does.
#[test]
fn a_heatmap_whose_map_is_resized_renders_as_one_made_at_that_size() {
    let sizes = [Size::new(256, 256), Size::new(512, 384), Size::new(160, 200)];
    let made_at: Vec<_> = sizes.iter().map(|&size| heatmap_map(size).render()).collect();

    let mut map = heatmap_map(sizes[0]);
    for (&size, expected) in sizes.iter().zip(&made_at).chain([(&sizes[0], &made_at[0])]) {
        map.map.resize(LogicalExtent { size, scale_factor: 1.0 }).unwrap();
        assert_same(&map.render(), expected);
    }
}

/// A heatmap's target is half the map's size, which leaves a map one pixel
/// across a target that is still a texel across.
#[test]
fn a_heatmap_renders_in_a_map_one_pixel_across() {
    for size in [Size::new(256, 1), Size::new(1, 256)] {
        let image = heatmap_map(size).render();
        // The row or column crosses the points through the map's center.
        let heat = image.data.chunks(4).filter(|pixel| pixel != &[255; 4]).count();
        assert!(heat > 0, "{size:?}");
    }
}
