//! End-to-end integration tests for `mln_clip` (`org.maplibre.mlnrs.plugin.clip`) covering
//! merged `MultiPolygon` `fill-extrusion` clipping, `query_rendered_features`,
//! `exclude` and `include` modes, dynamic `set_geojson_source_data` relayouts,
//! visibility/filter handling, overscaled zoom clamping, lines/points, and
//! same-source clipping.

use mln_builtins::{BuiltinSourcesExt, parse_geojson};
use mln_engine::camera::CameraOptions;
use mln_engine::geo::ScreenCoordinate;
use mln_engine::map::MapMode;
use mln_engine::query::{RenderedQueryGeometry, RenderedQueryOptions};
use mln_engine::{Context, ContextOptions, Map, MapOptions, MapTarget, RegistryBuilder};
use mln_style::bitmap::PremultipliedImage;
use mln_style::size::Size;

fn create_map(size: Size) -> Map {
    let mut builder = RegistryBuilder::new();
    mln_builtins::register_builtins(&mut builder).unwrap();
    mln_clip::register(&mut builder).unwrap();
    let registry = builder.build();

    let context = Context::with_registry(&ContextOptions::default(), registry).unwrap();
    let options = MapOptions { map_mode: MapMode::Static, size, scale_factor: 1.0, ..Default::default() };
    let mut map = context.create_map(options).unwrap();
    map.set_target(MapTarget::Offscreen { size, device: Some(render_test::harness_device().unwrap()) }).unwrap();
    map
}

fn pixel_rgb(img: &PremultipliedImage, x: u32, y: u32) -> [u8; 3] {
    let idx = ((y * img.size.width + x) * 4) as usize;
    [img.data[idx], img.data[idx + 1], img.data[idx + 2]]
}

fn is_close(a: [u8; 3], b: [u8; 3], tol: u8) -> bool {
    a.iter().zip(b).all(|(&x, y)| x.abs_diff(y) <= tol)
}

const BG_RGB: [u8; 3] = [16, 24, 32];

fn merged_buildings_style(clip_geojson: &str, mode: &str, visibility: &str, extra_clip_fields: &str) -> String {
    format!(
        r##"{{
  "version": 8,
  "center": [0.0, 0.0],
  "zoom": 13,
  "sources": {{
    "buildings": {{
      "type": "geojson",
      "data": {{
        "type": "FeatureCollection",
        "features": [
          {{
            "type": "Feature",
            "id": 1,
            "properties": {{ "height": 40 }},
            "geometry": {{
              "type": "MultiPolygon",
              "coordinates": [
                [[[-0.008, -0.004], [-0.002, -0.004], [-0.002, 0.004], [-0.008, 0.004], [-0.008, -0.004]]],
                [[[0.002, -0.004], [0.008, -0.004], [0.008, 0.004], [0.002, 0.004], [0.002, -0.004]]]
              ]
            }}
          }}
        ]
      }}
    }},
    "clip": {{
      "type": "geojson",
      "data": {clip_geojson}
    }}
  }},
  "layers": [
    {{ "id": "bg", "type": "background", "paint": {{ "background-color": "#101820" }} }},
    {{
      "id": "buildings-3d",
      "type": "fill-extrusion",
      "source": "buildings",
      "paint": {{
        "fill-extrusion-color": "#e04030",
        "fill-extrusion-height": ["get", "height"],
        "fill-extrusion-base": 0
      }}
    }},
    {{
      "id": "clip-buildings",
      "type": "org.maplibre.mlnrs.plugin.clip",
      "source": "clip",
      "layout": {{ "visibility": "{visibility}" }},
      "org.maplibre.mlnrs.plugin:clip-layers": ["buildings-3d"],
      "org.maplibre.mlnrs.plugin:clip-mode": "{mode}"
      {extra_clip_fields}
    }}
  ]
}}"##
    )
}

#[test]
fn exclude_clips_merged_multipolygon_buildings_and_updates_queries() {
    // Clip polygon covers the entire west building [-0.008, -0.002] AND the west half
    // of the east building [0.002, 0.005], leaving only [0.005, 0.008] intact.
    let clip_geojson = r#"{
      "type": "FeatureCollection",
      "features": [{
        "type": "Feature",
        "properties": {},
        "geometry": {
          "type": "Polygon",
          "coordinates": [[[-0.010, -0.006], [0.005, -0.006], [0.005, 0.006], [-0.010, 0.006], [-0.010, -0.006]]]
        }
      }]
    }"#;

    let size = Size::new(256, 256);
    let mut map = create_map(size);
    map.set_style_json(&merged_buildings_style(clip_geojson, "exclude", "visible", "")).unwrap();
    let img = map.render_still().unwrap();

    // At zoom 14 on a 256x256 canvas centered at (0,0), 0.005 deg is ~58px from center (128).
    let west_bldg_px = (70, 128);
    let east_clipped_px = (165, 128);
    let east_kept_px = (205, 128);

    assert!(
        is_close(pixel_rgb(&img, west_bldg_px.0, west_bldg_px.1), BG_RGB, 4),
        "west building should be clipped away, got {:?}",
        pixel_rgb(&img, west_bldg_px.0, west_bldg_px.1)
    );
    assert!(
        is_close(pixel_rgb(&img, east_clipped_px.0, east_clipped_px.1), BG_RGB, 4),
        "clipped half of east building should be background, got {:?}",
        pixel_rgb(&img, east_clipped_px.0, east_clipped_px.1)
    );
    let kept_rgb = pixel_rgb(&img, east_kept_px.0, east_kept_px.1);
    assert!(kept_rgb[0] > 140 && kept_rgb[1] < 100, "surviving east half should render red, got {kept_rgb:?}");

    let opts = RenderedQueryOptions { layer_ids: Some(vec!["buildings-3d".into()]), filter: None };
    let hit_west = map
        .query_rendered_features(
            &RenderedQueryGeometry::Point(ScreenCoordinate {
                x: f64::from(west_bldg_px.0),
                y: f64::from(west_bldg_px.1),
            }),
            &opts,
        )
        .unwrap();
    assert!(hit_west.is_empty(), "clipped-away west building must not be returned by query_rendered_features");

    let hit_east_clipped = map
        .query_rendered_features(
            &RenderedQueryGeometry::Point(ScreenCoordinate {
                x: f64::from(east_clipped_px.0),
                y: f64::from(east_clipped_px.1),
            }),
            &opts,
        )
        .unwrap();
    assert!(hit_east_clipped.is_empty(), "clipped half of east building must not be hit");

    let hit_east_kept = map
        .query_rendered_features(
            &RenderedQueryGeometry::Point(ScreenCoordinate {
                x: f64::from(east_kept_px.0),
                y: f64::from(east_kept_px.1),
            }),
            &opts,
        )
        .unwrap();
    assert_eq!(hit_east_kept.len(), 1, "surviving half of east building must still be queryable");
}

#[test]
fn include_mode_keeps_only_geometry_inside_clip_shape_and_drops_on_empty_clip() {
    let clip_west_only = r#"{
      "type": "FeatureCollection",
      "features": [{
        "type": "Feature",
        "properties": {},
        "geometry": {
          "type": "Polygon",
          "coordinates": [[[-0.010, -0.006], [0.0, -0.006], [0.0, 0.006], [-0.010, 0.006], [-0.010, -0.006]]]
        }
      }]
    }"#;

    let size = Size::new(256, 256);
    let mut map = create_map(size);
    map.set_style_json(&merged_buildings_style(clip_west_only, "include", "visible", "")).unwrap();
    let img = map.render_still().unwrap();

    let west_rgb = pixel_rgb(&img, 70, 128);
    let east_rgb = pixel_rgb(&img, 186, 128);
    assert!(west_rgb[0] > 140, "west building inside include mask should render, got {west_rgb:?}");
    assert!(is_close(east_rgb, BG_RGB, 4), "east building outside include mask should be dropped, got {east_rgb:?}");

    // Clearing the clip source to empty in `include` mode must drop all buildings.
    let empty = parse_geojson(r#"{"type":"FeatureCollection","features":[]}"#).unwrap();
    map.set_geojson_source_data("clip", empty).unwrap();
    let img_empty = map.render_still().unwrap();
    assert!(is_close(pixel_rgb(&img_empty, 70, 128), BG_RGB, 4), "empty include mask must drop all target features");
}

#[test]
fn dynamic_geojson_clip_source_updates_trigger_relayout() {
    let empty_fc = r#"{"type": "FeatureCollection", "features": []}"#;
    let size = Size::new(256, 256);
    let mut map = create_map(size);
    map.set_style_json(&merged_buildings_style(empty_fc, "exclude", "visible", "")).unwrap();

    // Initially empty clip source -> both buildings visible.
    let before = map.render_still().unwrap();
    assert!(pixel_rgb(&before, 70, 128)[0] > 140, "west building should render before clip");
    assert!(pixel_rgb(&before, 186, 128)[0] > 140, "east building should render before clip");

    // Dynamically add a clip polygon over the west building.
    let clip_west = parse_geojson(
        r#"{
          "type": "FeatureCollection",
          "features": [{
            "type": "Feature",
            "properties": {},
            "geometry": {
              "type": "Polygon",
              "coordinates": [[[-0.010, -0.006], [0.0, -0.006], [0.0, 0.006], [-0.010, 0.006], [-0.010, -0.006]]]
            }
          }]
        }"#,
    )
    .unwrap();
    map.set_geojson_source_data("clip", clip_west).unwrap();
    let clipped = map.render_still().unwrap();
    assert!(is_close(pixel_rgb(&clipped, 70, 128), BG_RGB, 4), "west building should disappear after set_data");
    assert!(pixel_rgb(&clipped, 186, 128)[0] > 140, "east building should remain visible");

    // Clear the clip source again -> west building reappears.
    let cleared = parse_geojson(empty_fc).unwrap();
    map.set_geojson_source_data("clip", cleared).unwrap();
    let restored = map.render_still().unwrap();
    assert!(pixel_rgb(&restored, 70, 128)[0] > 140, "west building should reappear after clearing clip");
}

#[test]
fn clip_layer_visibility_and_filter_control_clipping() {
    let clip_two = r#"{
      "type": "FeatureCollection",
      "features": [
        {
          "type": "Feature",
          "properties": { "active": true },
          "geometry": {
            "type": "Polygon",
            "coordinates": [[[-0.010, -0.006], [0.0, -0.006], [0.0, 0.006], [-0.010, 0.006], [-0.010, -0.006]]]
          }
        },
        {
          "type": "Feature",
          "properties": { "active": false },
          "geometry": {
            "type": "Polygon",
            "coordinates": [[[0.0, -0.006], [0.010, -0.006], [0.010, 0.006], [0.0, 0.006], [0.0, -0.006]]]
          }
        }
      ]
    }"#;

    let size = Size::new(256, 256);
    let mut map = create_map(size);

    // Filter only matches the west clip polygon (`active == true`).
    map.set_style_json(&merged_buildings_style(
        clip_two,
        "exclude",
        "visible",
        r#", "filter": ["==", ["get", "active"], true]"#,
    ))
    .unwrap();
    let filtered = map.render_still().unwrap();
    assert!(is_close(pixel_rgb(&filtered, 70, 128), BG_RGB, 4), "active clip polygon should clip west building");
    assert!(pixel_rgb(&filtered, 186, 128)[0] > 140, "filtered-out clip polygon must not clip east building");

    // Turning clip layer visibility to "none" disables clipping completely.
    map.set_style_json(&merged_buildings_style(clip_two, "exclude", "none", "")).unwrap();
    let hidden = map.render_still().unwrap();
    assert!(pixel_rgb(&hidden, 70, 128)[0] > 140, "hidden clip layer must not clip west building");
    assert!(pixel_rgb(&hidden, 186, 128)[0] > 140, "hidden clip layer must not clip east building");
}

#[test]
fn overscaled_clip_source_clamps_and_cuts_at_high_zoom() {
    // Clip GeoJSON has maxzoom 10 while view renders at zoom 14: engine must
    // clamp the aux request to z=10 and cut it into the z=14 target tile.
    let style = r##"{
      "version": 8,
      "center": [0.0, 0.0],
      "zoom": 14,
      "sources": {
        "buildings": {
          "type": "geojson",
          "data": {
            "type": "Feature",
            "properties": {},
            "geometry": {
              "type": "Polygon",
              "coordinates": [[[-0.008, -0.004], [0.008, -0.004], [0.008, 0.004], [-0.008, 0.004], [-0.008, -0.004]]]
            }
          }
        },
        "lowzoom-clip": {
          "type": "geojson",
          "maxzoom": 10,
          "data": {
            "type": "Feature",
            "properties": {},
            "geometry": {
              "type": "Polygon",
              "coordinates": [[[-0.010, -0.006], [0.0, -0.006], [0.0, 0.006], [-0.010, 0.006], [-0.010, -0.006]]]
            }
          }
        }
      },
      "layers": [
        { "id": "bg", "type": "background", "paint": { "background-color": "#101820" } },
        { "id": "bldg", "type": "fill", "source": "buildings", "paint": { "fill-color": "#30d070" } },
        {
          "id": "clip-lowzoom",
          "type": "org.maplibre.mlnrs.plugin.clip",
          "source": "lowzoom-clip",
          "org.maplibre.mlnrs.plugin:clip-layers": ["bldg"]
        }
      ]
    }"##;

    let mut map = create_map(Size::new(256, 256));
    map.set_style_json(style).unwrap();
    let img = map.render_still().unwrap();
    assert!(is_close(pixel_rgb(&img, 70, 128), BG_RGB, 4), "west side should be clipped by maxzoom-10 source");
    assert!(pixel_rgb(&img, 186, 128)[1] > 150, "east side should remain green");
}

#[test]
fn clips_lines_points_and_same_source_layers() {
    let style = r##"{
      "version": 8,
      "center": [0.0, 0.0],
      "zoom": 13,
      "sources": {
        "combined": {
          "type": "geojson",
          "data": {
            "type": "FeatureCollection",
            "features": [
              {
                "type": "Feature",
                "properties": { "kind": "road" },
                "geometry": { "type": "LineString", "coordinates": [[-0.008, 0.0], [0.008, 0.0]] }
              },
              {
                "type": "Feature",
                "properties": { "kind": "poi" },
                "geometry": { "type": "Point", "coordinates": [0.0, 0.003] }
              },
              {
                "type": "Feature",
                "properties": { "kind": "poi" },
                "geometry": { "type": "Point", "coordinates": [0.006, 0.003] }
              },
              {
                "type": "Feature",
                "properties": { "kind": "mask" },
                "geometry": {
                  "type": "Polygon",
                  "coordinates": [[[-0.003, -0.005], [0.003, -0.005], [0.003, 0.005], [-0.003, 0.005], [-0.003, -0.005]]]
                }
              }
            ]
          }
        }
      },
      "layers": [
        { "id": "bg", "type": "background", "paint": { "background-color": "#101820" } },
        {
          "id": "roads",
          "type": "line",
          "source": "combined",
          "filter": ["==", ["get", "kind"], "road"],
          "paint": { "line-color": "#f0d020", "line-width": 8 }
        },
        {
          "id": "pois",
          "type": "circle",
          "source": "combined",
          "filter": ["==", ["get", "kind"], "poi"],
          "paint": { "circle-color": "#20b0ff", "circle-radius": 8 }
        },
        {
          "id": "clip-same-source",
          "type": "org.maplibre.mlnrs.plugin.clip",
          "source": "combined",
          "filter": ["==", ["get", "kind"], "mask"],
          "org.maplibre.mlnrs.plugin:clip-layers": ["roads", "pois"]
        }
      ]
    }"##;

    let mut map = create_map(Size::new(256, 256));
    map.set_style_json(style).unwrap();
    let img = map.render_still().unwrap();

    // Road center (128, 128) is inside mask -> clipped; east end (200, 128) is outside -> yellow.
    assert!(is_close(pixel_rgb(&img, 128, 128), BG_RGB, 4), "center of road should be clipped");
    let road_east = pixel_rgb(&img, 200, 128);
    assert!(road_east[0] > 180 && road_east[1] > 150, "unclipped road segment should be yellow, got {road_east:?}");

    // Center POI (0.0, 0.003) -> clipped; east POI (0.006, 0.003) -> blue.
    // y=0.003 deg north of equator is ~35px above center (y=93).
    assert!(is_close(pixel_rgb(&img, 128, 93), BG_RGB, 4), "center POI inside mask should be dropped");
    let poi_east = pixel_rgb(&img, 198, 93);
    assert!(poi_east[2] > 180, "east POI outside mask should remain blue, got {poi_east:?}");
}

#[test]
fn invalid_clip_members_fail_gracefully_without_panicking() {
    let bad_styles = [
        // Empty clip-layers array
        r#"{
          "version": 8,
          "sources": { "s": { "type": "geojson", "data": { "type": "FeatureCollection", "features": [] } } },
          "layers": [
            { "id": "c", "type": "org.maplibre.mlnrs.plugin.clip", "source": "s", "org.maplibre.mlnrs.plugin:clip-layers": [] }
          ]
        }"#,
        // Invalid clip-mode value
        r#"{
          "version": 8,
          "sources": { "s": { "type": "geojson", "data": { "type": "FeatureCollection", "features": [] } } },
          "layers": [
            { "id": "b", "type": "fill", "source": "s" },
            { "id": "c", "type": "org.maplibre.mlnrs.plugin.clip", "source": "s", "org.maplibre.mlnrs.plugin:clip-layers": ["b"], "org.maplibre.mlnrs.plugin:clip-mode": "bogus" }
          ]
        }"#,
    ];

    let mut map = create_map(Size::new(64, 64));
    for style in bad_styles {
        map.set_style_json(style).unwrap();
        let _ = map.render_still().unwrap();
    }
}

#[test]
fn sibling_layer_on_same_source_stays_unclipped_and_multiple_clips_chain() {
    let style = r##"{
      "version": 8,
      "center": [0.0, 0.0],
      "zoom": 13,
      "sources": {
        "buildings": {
          "type": "geojson",
          "data": {
            "type": "FeatureCollection",
            "features": [
              {
                "type": "Feature",
                "properties": {},
                "geometry": {
                  "type": "MultiPolygon",
                  "coordinates": [
                    [[[-0.008, -0.004], [-0.002, -0.004], [-0.002, 0.004], [-0.008, 0.004], [-0.008, -0.004]]],
                    [[[0.002, -0.004], [0.008, -0.004], [0.008, 0.004], [0.002, 0.004], [0.002, -0.004]]]
                  ]
                }
              }
            ]
          }
        },
        "clip-west": {
          "type": "geojson",
          "data": {
            "type": "Feature",
            "properties": {},
            "geometry": {
              "type": "Polygon",
              "coordinates": [[[-0.010, -0.006], [0.0, -0.006], [0.0, 0.006], [-0.010, 0.006], [-0.010, -0.006]]]
            }
          }
        },
        "clip-east-half": {
          "type": "geojson",
          "data": {
            "type": "Feature",
            "properties": {},
            "geometry": {
              "type": "Polygon",
              "coordinates": [[[0.0, -0.006], [0.005, -0.006], [0.005, 0.006], [0.0, 0.006], [0.0, -0.006]]]
            }
          }
        }
      },
      "layers": [
        { "id": "bg", "type": "background", "paint": { "background-color": "#101820" } },
        { "id": "unclipped-footprint", "type": "fill", "source": "buildings", "paint": { "fill-color": "#2040a0" } },
        { "id": "clipped-buildings", "type": "fill", "source": "buildings", "paint": { "fill-color": "#e04030" } },
        {
          "id": "clip-1",
          "type": "org.maplibre.mlnrs.plugin.clip",
          "source": "clip-west",
          "org.maplibre.mlnrs.plugin:clip-layers": ["clipped-buildings"]
        },
        {
          "id": "clip-2",
          "type": "org.maplibre.mlnrs.plugin.clip",
          "source": "clip-east-half",
          "org.maplibre.mlnrs.plugin:clip-layers": ["clipped-buildings"]
        }
      ]
    }"##;

    let mut map = create_map(Size::new(256, 256));
    map.set_style_json(style).unwrap();
    let img = map.render_still().unwrap();

    // West building & east-clipped half: clipped-buildings (red) is removed,
    // revealing unclipped-footprint (blue) underneath!
    let west = pixel_rgb(&img, 70, 128);
    assert!(
        west[2] > 120 && west[0] < 60,
        "unclipped sibling layer must show blue under clipped west building, got {west:?}"
    );
    let east_clipped = pixel_rgb(&img, 165, 128);
    assert!(
        east_clipped[2] > 120 && east_clipped[0] < 60,
        "second chained clip must remove west half of east building, got {east_clipped:?}"
    );
    let east_kept = pixel_rgb(&img, 205, 128);
    assert!(east_kept[0] > 180 && east_kept[2] < 80, "unclipped east half must remain red, got {east_kept:?}");
}

#[test]
fn clip_layer_zoom_range_gates_clipping() {
    // Clip layer has fractional minzoom: 13.5.
    // Below 13.5 (at 13.4), neither exclude nor include may clip the building.
    // Above 13.5 (at 13.6), exclude removes the covered building and include
    // removes a building outside the mask.
    let style_for = |mode: &str, mask_coords: &str| {
        format!(
            r##"{{
  "version": 8,
  "center": [0.0, 0.0],
  "zoom": 13.4,
  "sources": {{
    "bldg": {{
      "type": "geojson",
      "data": {{
        "type": "Feature",
        "properties": {{}},
        "geometry": {{
          "type": "Polygon",
          "coordinates": [[[-0.004, -0.004], [0.004, -0.004], [0.004, 0.004], [-0.004, 0.004], [-0.004, -0.004]]]
        }}
      }}
    }},
    "clip": {{
      "type": "geojson",
      "data": {{
        "type": "Feature",
        "properties": {{}},
        "geometry": {{
          "type": "Polygon",
          "coordinates": [{mask_coords}]
        }}
      }}
    }}
  }},
  "layers": [
    {{ "id": "bg", "type": "background", "paint": {{ "background-color": "#101820" }} }},
    {{ "id": "bldg", "type": "fill", "source": "bldg", "paint": {{ "fill-color": "#e04030" }} }},
    {{
      "id": "clip-z135",
      "type": "org.maplibre.mlnrs.plugin.clip",
      "source": "clip",
      "minzoom": 13.5,
      "org.maplibre.mlnrs.plugin:clip-layers": ["bldg"],
      "org.maplibre.mlnrs.plugin:clip-mode": "{mode}"
    }}
  ]
}}"##
        )
    };

    // Exclude mode across fractional minzoom 13.5.
    let mut map = create_map(Size::new(128, 128));
    map.set_style_json(&style_for(
        "exclude",
        "[[-0.006, -0.006], [0.006, -0.006], [0.006, 0.006], [-0.006, 0.006], [-0.006, -0.006]]",
    ))
    .unwrap();
    let img_below = map.render_still().unwrap();
    assert!(pixel_rgb(&img_below, 64, 64)[0] > 180, "below fractional minzoom, exclude clip must not run");

    map.jump_to(&CameraOptions { zoom: Some(13.6), ..Default::default() });
    let img_above = map.render_still().unwrap();
    assert!(is_close(pixel_rgb(&img_above, 64, 64), BG_RGB, 4), "above fractional minzoom, exclude clip must run");

    // Include mode with a mask disjoint from the building: below minzoom the
    // inactive include clip must NOT erase the building; above minzoom it must.
    map.jump_to(&CameraOptions { zoom: Some(13.4), ..Default::default() });
    map.set_style_json(&style_for("include", "[[0.02, 0.02], [0.03, 0.02], [0.03, 0.03], [0.02, 0.03], [0.02, 0.02]]"))
        .unwrap();
    let inc_below = map.render_still().unwrap();
    assert!(
        pixel_rgb(&inc_below, 64, 64)[0] > 180,
        "below fractional minzoom, inactive include clip must not erase targets"
    );

    map.jump_to(&CameraOptions { zoom: Some(13.6), ..Default::default() });
    let inc_above = map.render_still().unwrap();
    assert!(
        is_close(pixel_rgb(&inc_above, 64, 64), BG_RGB, 4),
        "above fractional minzoom, active include clip must erase targets outside mask"
    );
}

#[test]
fn gabled_building_crossing_tile_seam_does_not_draw_back_into_cut() {
    // At zoom 14, lng = 0.0 is the exact tile seam between x=8191 (west) and
    // x=8192 (east). A gabled fill-extrusion building straddles the seam
    // (-0.003..0.003), while the clip mask lies strictly on the west tile well
    // outside the east tile's buffer (-0.004..-0.0012). The untouched east tile
    // must not extrude its whole original footprint back into the west cut.
    let style = r##"{
      "version": 8,
      "center": [0.0, 0.0],
      "zoom": 14,
      "sources": {
        "buildings": {
          "type": "geojson",
          "data": {
            "type": "Feature",
            "id": 99,
            "properties": {},
            "geometry": {
              "type": "Polygon",
              "coordinates": [[[-0.003, -0.0015], [0.003, -0.0015], [0.003, 0.0015], [-0.003, 0.0015], [-0.003, -0.0015]]]
            }
          }
        },
        "clip": {
          "type": "geojson",
          "data": {
            "type": "Feature",
            "properties": {},
            "geometry": {
              "type": "Polygon",
              "coordinates": [[[-0.004, -0.0025], [-0.0012, -0.0025], [-0.0012, 0.0025], [-0.004, 0.0025], [-0.004, -0.0025]]]
            }
          }
        }
      },
      "layers": [
        { "id": "bg", "type": "background", "paint": { "background-color": "#101820" } },
        {
          "id": "gabled-bldg",
          "type": "fill-extrusion",
          "source": "buildings",
          "layout": { "fill-extrusion-roof-shape": "gabled" },
          "paint": {
            "fill-extrusion-color": "#e04030",
            "fill-extrusion-height": 40,
            "fill-extrusion-roof-height": 15
          }
        },
        {
          "id": "clip-west",
          "type": "org.maplibre.mlnrs.plugin.clip",
          "source": "clip",
          "org.maplibre.mlnrs.plugin:clip-layers": ["gabled-bldg"],
          "org.maplibre.mlnrs.plugin:clip-mode": "exclude"
        }
      ]
    }"##;

    let mut map = create_map(Size::new(256, 256));
    map.set_style_json(style).unwrap();
    let img = map.render_still().unwrap();

    // At z14 on 512px tile scale, 0.002 deg ≈ 47px.
    // West cut center (-0.0022 deg ≈ x=77, y=128) must be pure background.
    let cut_px = pixel_rgb(&img, 77, 128);
    assert!(is_close(cut_px, BG_RGB, 4), "west cut of seam-crossing gabled building must stay clear, got {cut_px:?}");

    // East half (+0.0018 deg ≈ x=170, y=128) must still show the gabled building.
    let kept_px = pixel_rgb(&img, 170, 128);
    assert!(kept_px[0] > 120 && kept_px[1] < 100, "east half of gabled building must remain visible, got {kept_px:?}");

    // query_rendered_features must match: empty in the west cut, hit in the east half.
    let opts = RenderedQueryOptions { layer_ids: Some(vec!["gabled-bldg".into()]), filter: None };
    let cut_hits = map
        .query_rendered_features(&RenderedQueryGeometry::Point(ScreenCoordinate { x: 77.0, y: 128.0 }), &opts)
        .unwrap();
    assert!(cut_hits.is_empty(), "west cut of gabled building must not hit in query_rendered_features");
    let kept_hits = map
        .query_rendered_features(&RenderedQueryGeometry::Point(ScreenCoordinate { x: 170.0, y: 128.0 }), &opts)
        .unwrap();
    assert_eq!(kept_hits.len(), 1, "east half of gabled building must hit in query_rendered_features");
}
