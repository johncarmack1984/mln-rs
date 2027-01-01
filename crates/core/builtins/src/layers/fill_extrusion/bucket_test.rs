use mln_engine::layer::binders::LayerBinders;
use mln_style::constants::EXTENT;
use mln_style::crs::MERCATOR;
use mln_style::feature::{GeometryCollection, GeometryCoordinates};
use mln_style::geometry::Point;
use mln_style::layers::FILL_EXTRUSION_LAYOUT_SCHEMA;
use mln_style::layers::fill_extrusion_layer_properties::layout_slots;
use mln_style::property::{EvalProp, EvaluatedProperties};
use mln_style::subdivision_granularity::SubdivisionGranularitySetting;
use mln_style::tile_id::CanonicalTileID;
use mln_style::types::FillExtrusionRoofShapeType::{self, Dome, Flat};

use super::{
    FillExtrusionBucket, FillExtrusionLayoutVertex, MAX_UNIFIED_PULLED_VERTICES, PULLED_INDEX_STRIDE,
    PULLED_ROOF_WIDE_BIT, RoofStyle, build_unified_pulled_indices, shared_wall_normals, tile_units_per_ground_meter,
};
use crate::layers::fill_extrusion::rings::is_boundary_edge;
use crate::layers::segments::{MAX_SEGMENT_VERTICES, SegmentBase};
use crate::layers::subdivision::subdivide_polygon;
use crate::layers::tessellator::Tessellator;
use crate::layers::test_support::{collection, square};

/// `EXTENT` as a tile coordinate.
const E: i16 = EXTENT as i16;

#[test]
fn walls_by_clip_lines_keep_their_own_normals() {
    // The edge from (-64, 100) to (-64, 0) is a clip line, and the ring goes
    // on almost straight from it.
    let ring = [(-64, 100), (-64, 0), (-60, -100), (-56, -200)].map(|(x, y)| Point::new(x, y));
    let shared = shared_wall_normals(&ring, |a, b| a != b && !is_boundary_edge(a, b));
    assert_eq!(shared[1], None);
    assert!(shared[2].is_some());
}

#[test]
fn a_polygon_rounded_off_the_tile_adds_nothing() {
    // Only the corner at (0, 100) is on the tile, and rounding cuts it off.
    let triangle = collection(&[&[(0, 100), (-10, 90), (-10, 110), (0, 100)]]);
    let mut layout = EvaluatedProperties::defaults(&FILL_EXTRUSION_LAYOUT_SCHEMA);
    *layout.get_mut(layout_slots::FILL_EXTRUSION_ROUNDED_CORNER_DISTANCE).unwrap() = EvalProp::constant(100.0_f32);
    let tile = CanonicalTileID::new(16, 32768, 32768);
    let mut bucket = FillExtrusionBucket::new(
        layout,
        LayerBinders::default(),
        SubdivisionGranularitySetting::none(),
        tile_units_per_ground_meter(&MERCATOR, &tile),
    );
    bucket.add_geometry(&triangle, &tile, &RoofStyle::FLAT, &mut Tessellator::default());
    assert!(!bucket.has_data());
}

/// Extrudes `polygon` on the globe tile `tile`, and checks that every
/// segment has something to draw, stays within its 16-bit indexes and keeps
/// to its own vertices.
fn extrude_on_the_globe(polygon: &GeometryCollection, tile: &CanonicalTileID) -> FillExtrusionBucket {
    let mut bucket = FillExtrusionBucket::new(
        EvaluatedProperties::defaults(&FILL_EXTRUSION_LAYOUT_SCHEMA),
        LayerBinders::default(),
        SubdivisionGranularitySetting::globe(),
        tile_units_per_ground_meter(&MERCATOR, tile),
    );
    bucket.add_geometry(polygon, tile, &RoofStyle::FLAT, &mut Tessellator::default());
    let mut segments_end = 0;
    let triangles = bucket.triangles.data();
    for segment in &bucket.triangle_segments {
        assert!(segment.vertex_length <= MAX_SEGMENT_VERTICES);
        assert!(segment.index_length > 0);
        assert!(segment.vertex_offset >= segments_end);
        let indexes = &triangles[segment.index_offset..segment.index_offset + segment.index_length];
        assert!(indexes.iter().all(|&i| usize::from(i) < segment.vertex_length));
        segments_end = segment.vertex_offset + segment.vertex_length;
    }
    drop(triangles);
    assert!(segments_end <= bucket.vertices.len());
    bucket
}

/// A ring with a fine zigzag along two of its sides: about 9,600 vertices on
/// a tile, whatever the granularity.
fn fine_zigzag() -> GeometryCollection {
    let mut ring = GeometryCoordinates::new();
    for x in 0..E {
        ring.push(Point::new(x, if x % 2 == 0 { 0 } else { 2 }));
    }
    for y in (0..E).step_by(6) {
        ring.push(Point::new(if y % 12 == 0 { E } else { E - 2 }, y));
    }
    ring.extend([Point::new(E, E), Point::new(0, E), Point::new(0, 0)]);
    GeometryCollection::from(vec![ring])
}

/// The positions of the corners of the triangles that `bucket`'s segments
/// draw, in order.
fn drawn_corners(bucket: &FillExtrusionBucket) -> Vec<[i16; 2]> {
    let (vertices, triangles) = (bucket.vertices.data(), bucket.triangles.data());
    bucket
        .triangle_segments
        .iter()
        .flat_map(|segment| {
            triangles[segment.index_offset..segment.index_offset + segment.index_length]
                .iter()
                .map(|&i| vertices[segment.vertex_offset + usize::from(i)].a1)
        })
        .collect()
}

#[test]
fn a_roof_beyond_the_index_limit_splits_across_segments() {
    // At zoom 1 the zigzag's roof needs more vertices than a 16-bit index
    // space holds, so it spreads over several segments, each within its
    // indexes ([`extrude_on_the_globe`]), which together draw every triangle
    // of the roof that the zoom's granularity subdivides, once.
    let polygon = fine_zigzag();
    let tile = CanonicalTileID::new(1, 0, 0);
    let granularity = SubdivisionGranularitySetting::globe().fill.granularity_for_zoom_level(tile.z);
    let roof = subdivide_polygon(&polygon, &tile, granularity, false, &mut Tessellator::default());
    assert!(roof.vertices.len() > MAX_SEGMENT_VERTICES);
    let bucket = extrude_on_the_globe(&polygon, &tile);
    assert!(bucket.triangle_segments.len() >= 2);
    let roof_corners: Vec<[i16; 2]> =
        roof.triangles.iter().flatten().map(|&i| roof.vertices[i as usize]).map(|v| [v.x, v.y]).collect();
    assert_eq!(drawn_corners(&bucket), roof_corners);
}

/// A bucket's elevation is its tallest extrusion's roof elevation
/// (`max(height, base)`), whether driven by feature or zoom.
#[rstest::rstest]
#[case::by_feature(mln_wire::json!(["get", "height"]), mln_wire::json!(0), 30.0)]
#[case::by_zoom(mln_wire::json!(["interpolate", ["linear"], ["zoom"], 0, 12, 10, 112]), mln_wire::json!(0), 12.0)]
#[case::base_above_height(mln_wire::json!(0), mln_wire::json!(["get", "height"]), 30.0)]
fn a_buckets_elevation_is_its_tallest_extrusions_height(
    #[case] height: mln_wire::json::Value,
    #[case] base: mln_wire::json::Value,
    #[case] expected: f32,
) {
    use std::sync::Arc;

    use mln_engine::bench::TileLayout;
    use mln_engine::layer::bucket::Bucket as _;
    use mln_engine::tile::TileData;
    use mln_style::Style;
    use mln_style::feature::{Feature, Identifier, PropertyMap, Value};

    let style = mln_wire::json!({
        "version": 8,
        "sources": {"source": {"type": "vector", "tiles": ["tiles"]}},
        "layers": [{
            "id": "extrusion", "type": "fill-extrusion", "source": "source",
            "paint": {"fill-extrusion-height": height, "fill-extrusion-base": base}
        }],
    });
    let registry = crate::registry();
    let style = Style::from_json(registry.style(), style.to_string()).expect("the style");
    let features = [10.0, 30.0, 20.0]
        .into_iter()
        .enumerate()
        .map(|(i, height)| {
            let x = 1000 * i as i16;
            Feature {
                geometry: Some(geo_types::Geometry::Polygon(geo_types::Polygon::new(
                    geo_types::LineString::from(vec![(x, 0), (x + 500, 0), (x + 500, 500), (x, 500), (x, 0)]),
                    vec![],
                ))),
                properties: Arc::new(PropertyMap::from_iter([("height".to_owned(), Value::Double(height))])),
                id: Identifier::Null,
            }
        })
        .collect();
    let data = TileData::Features(Arc::new(features));
    let layout = TileLayout::new(&registry, &style, "source", |_| true, (0, 0, 0), &data, |_| None).expect("a layout");
    let laid_out = layout.run(data).expect("the layout's buckets");
    assert_eq!(laid_out.bucket::<FillExtrusionBucket>("extrusion").unwrap().max_elevation(), expected);
}

/// A bucket's minimum elevation tracks each layer's negative data-driven base
/// and height, ignoring constants (which are read from live layer evaluation).
#[test]
fn a_buckets_min_elevation_tracks_negative_data_driven_values_per_layer() {
    use std::sync::Arc;

    use mln_engine::bench::TileLayout;
    use mln_engine::layer::bucket::Bucket as _;
    use mln_engine::tile::TileData;
    use mln_style::Style;
    use mln_style::feature::{Feature, Identifier, PropertyMap, Value};

    let style = mln_wire::json!({
        "version": 8,
        "sources": {"source": {"type": "vector", "tiles": ["tiles"]}},
        "layers": [
            {
                "id": "ground", "type": "fill-extrusion", "source": "source",
                "paint": {"fill-extrusion-base": -50, "fill-extrusion-height": 10}
            },
            {
                "id": "underground", "type": "fill-extrusion", "source": "source",
                "paint": {
                    "fill-extrusion-base": ["get", "base"],
                    "fill-extrusion-height": ["get", "height"]
                }
            }
        ],
    });
    let registry = crate::registry();
    let style = Style::from_json(registry.style(), style.to_string()).expect("the style");
    let features = [(-10.0, -4.0), (-30.0, -20.0), (0.0, 12.0)]
        .into_iter()
        .enumerate()
        .map(|(i, (base, height))| {
            let x = 1000 * i as i16;
            Feature {
                geometry: Some(geo_types::Geometry::Polygon(geo_types::Polygon::new(
                    geo_types::LineString::from(vec![(x, 0), (x + 500, 0), (x + 500, 500), (x, 500), (x, 0)]),
                    vec![],
                ))),
                properties: Arc::new(PropertyMap::from_iter([
                    ("base".to_owned(), Value::Double(base)),
                    ("height".to_owned(), Value::Double(height)),
                ])),
                id: Identifier::Null,
            }
        })
        .collect();
    let data = TileData::Features(Arc::new(features));
    let layout = TileLayout::new(&registry, &style, "source", |_| true, (0, 0, 0), &data, |_| None).expect("a layout");
    let laid_out = layout.run(data).expect("the layout's buckets");
    let bucket = laid_out.bucket::<FillExtrusionBucket>("underground").unwrap();
    assert_eq!(bucket.min_elevation("ground"), 0.0);
    assert_eq!(bucket.min_elevation("underground"), -30.0);
}

/// A bucket of the polygons `polygons`, each under a roof of `shape`.
fn roofed(polygons: &[GeometryCollection], shape: FillExtrusionRoofShapeType) -> FillExtrusionBucket {
    let (tile, mut tessellator) = (CanonicalTileID::new(14, 4824, 6156), Tessellator::default());
    let mut bucket = FillExtrusionBucket::new(
        EvaluatedProperties::defaults(&FILL_EXTRUSION_LAYOUT_SCHEMA),
        LayerBinders::default(),
        SubdivisionGranularitySetting::none(),
        tile_units_per_ground_meter(&MERCATOR, &tile),
    );
    for polygon in polygons {
        bucket.add_geometry(polygon, &tile, &RoofStyle { shape, ..RoofStyle::FLAT }, &mut tessellator);
    }
    bucket
}

// The draws of a bucket whose roofs are all flat read no roof vertices: it
// is the bucket of a layer without roof shapes.
#[test]
fn a_bucket_of_flat_roofs_has_no_roof_vertices() {
    let bucket = roofed(&[square(0, 0, 150, 150), square(200, 0, 350, 150)], Flat);
    assert!(bucket.has_data());
    assert!(!bucket.has_pitched_roofs());
    assert!(bucket.roofs.is_empty());
}

// A roof with more vertices than a segment's indexes address is flat rather
// than spread over several segments.
#[test]
fn a_roof_too_large_for_a_segment_is_flat() {
    // A dome over a ring of 4,500 vertices rises in steps of as many each.
    let ring: GeometryCoordinates = (0..4500)
        .map(|i| {
            let angle = std::f64::consts::TAU * f64::from(i) / 4500.0;
            Point::new((4096.0 + 4000.0 * angle.cos()) as i16, (4096.0 + 4000.0 * angle.sin()) as i16)
        })
        .collect();
    let mut ring = ring;
    ring.push(ring[0]);
    let bucket = roofed(&[GeometryCollection::from(vec![ring])], Dome);
    assert!(bucket.has_data());
    assert!(!bucket.has_pitched_roofs());
}

#[test]
fn wall_indices_skip_discarded_edges_and_split_across_chunks() {
    use super::build_wall_indices;

    // Two closed squares separated by unused discarded vertices (e.g. pitched
    // roof surface vertices): indices 0..4 and 7..11 are real walls; 4 and 11
    // are kept as end vertices; 5, 6, 12, 13 are omitted entirely.
    let verts: Vec<([i16; 2], u16)> = [0u16, 0, 0, 0, 1, 1, 1, 2, 0, 0, 0, 1, 1, 1]
        .into_iter()
        .enumerate()
        .map(|(i, w)| ([i as i16, 0], w))
        .collect();
    let (indices, segments, _keep, kept_count) = build_wall_indices(&verts, |&v| v);
    assert_eq!(kept_count, 10);
    assert_eq!(segments.len(), 1);
    assert_eq!(segments[0].vertex_offset, 0);
    assert_eq!(segments[0].index_offset, 0);
    assert_eq!(segments[0].index_length, 8 * 6);
    assert_eq!(indices.len(), 8 * 6);
    // Wall 4 is the end vertex of square 0 (slot 4); square 1's first wall
    // starts immediately after at compacted slot 5 (vertices 20..24).
    assert_eq!(&indices[4 * 6..5 * 6], &[20, 22, 21, 21, 22, 23]);

    // All-discarded vertices produce no segments and retain no vertices.
    let empty_verts = [([0, 0], 1u16), ([1, 0], 1), ([2, 0], 1)];
    let (empty_indices, empty_segments, _, empty_kept) = build_wall_indices(&empty_verts, |&v| v);
    assert_eq!(empty_indices.len(), 0);
    assert_eq!(empty_segments.len(), 0);
    assert_eq!(empty_kept, 0);

    // Compacted wall vertices exceeding one 16-bit quad chunk split cleanly
    // with chunk-local indices and exact base vertex offsets.
    let chunk_quads = MAX_SEGMENT_VERTICES / 4;
    let mut chunk_verts: Vec<([i16; 2], u16)> =
        (0..chunk_quads + 4).map(|i| ([(i % 1000) as i16, (i / 1000) as i16], 0u16)).collect();
    chunk_verts[chunk_quads + 3].1 = 1;
    let (chunked_indices, chunked_segments, _, chunk_kept) = build_wall_indices(&chunk_verts, |&v| v);
    assert_eq!(chunk_kept, chunk_quads + 4);
    assert_eq!(chunked_segments.len(), 2);
    assert_eq!(
        (chunked_segments[0].vertex_offset, chunked_segments[0].index_offset, chunked_segments[0].index_length),
        (0, 0, chunk_quads * 6)
    );
    assert_eq!(
        (chunked_segments[1].vertex_offset, chunked_segments[1].index_offset, chunked_segments[1].index_length),
        (4 * chunk_quads, chunk_quads * 6, 3 * 6),
    );
    assert_eq!(&chunked_indices[chunk_quads * 6..chunk_quads * 6 + 6], &[0, 2, 1, 1, 2, 3]);
    assert_eq!(&chunked_indices[chunk_quads * 6 + 6..chunk_quads * 6 + 12], &[4, 6, 5, 5, 6, 7]);
}

#[test]
fn unified_quad_mesh_aligns_centroids_positions_and_index_bounds() {
    use super::build_unified_quad_mesh;

    let bucket = roofed(&[square(0, 0, 100, 100), square(200, 0, 300, 100)], Flat);
    let verts = bucket.vertices.data();
    let (out_verts, out_indices, out_segs, out_centroids, out_positions) = build_unified_quad_mesh(
        &verts,
        |v| (v.a1, v.a2[0], 0),
        &bucket.triangles.data(),
        &bucket.triangle_segments,
        &bucket.centroids,
        true,
    );
    assert_ne!(out_segs.len(), 0);
    assert_eq!(out_positions.len(), out_verts.len());
    assert_eq!(out_centroids.len(), bucket.centroids.len());
    assert_eq!(out_centroids.iter().map(|&(_, c)| c as usize).sum::<usize>(), out_verts.len());
    assert_eq!(out_segs.iter().map(|s| s.vertex_length).sum::<usize>(), out_verts.len());
    assert_eq!(out_segs.iter().map(|s| s.index_length).sum::<usize>(), out_indices.len());
    for seg in &out_segs {
        let start = seg.index_offset;
        let end = start + seg.index_length;
        assert!(out_indices[start..end].iter().all(|&i| usize::from(i) < seg.vertex_length));
    }
}

#[test]
fn unified_pulled_indices_pack_roofs_and_walls_densely() {
    let bucket = roofed(&[square(0, 0, 100, 100), square(200, 0, 300, 100), square(400, 0, 500, 100)], Flat);
    let verts = bucket.vertices.data();
    let (indices, ranges) = build_unified_pulled_indices(
        &verts,
        |v| (v.a1, v.a2[0]),
        &bucket.triangles.data(),
        &bucket.triangle_segments,
        &bucket.centroids,
    );
    assert_eq!(ranges.len(), 1);
    assert_eq!(ranges[0].first_instance, 0);
    let max_index = indices.iter().copied().max().unwrap_or(0) as usize;
    assert!(max_index < PULLED_INDEX_STRIDE * verts.len(), "max_index={max_index}, verts={}", verts.len());
    assert!(indices.iter().any(|&i| usize::from(i) % PULLED_INDEX_STRIDE == 4));
    assert!(indices.iter().any(|&i| usize::from(i) % PULLED_INDEX_STRIDE < 4));
}

#[test]
fn unified_pulled_indices_use_wide_roof_bit_for_oversized_polygon() {
    let n = MAX_UNIFIED_PULLED_VERTICES + 10;
    let verts: Vec<FillExtrusionLayoutVertex> =
        (0..n).map(|i| FillExtrusionLayoutVertex { a1: [(i % 1000) as i16, (i / 1000) as i16], a2: [0, 0] }).collect();
    let triangles = vec![0u16, 1, 2];
    let segments = vec![SegmentBase::with_lengths(0, 0, n, 3)];
    let centroids = vec![([0, 0], n as u32)];
    let (indices, ranges) =
        build_unified_pulled_indices(&verts, |v| (v.a1, v.a2[0]), &triangles, &segments, &centroids);
    assert_eq!(ranges.iter().map(|r| r.index_count as usize).sum::<usize>(), indices.len());
    assert!(ranges.iter().any(|r| (r.first_instance & PULLED_ROOF_WIDE_BIT) != 0));
    assert!(ranges.iter().any(|r| (r.first_instance & PULLED_ROOF_WIDE_BIT) == 0));
}

#[test]
fn packed_wall_normal_round_trips_accurately() {
    use super::pack_wall_normal_bottom;

    for deg in 0..360 {
        let rad = f32::from(deg as i16).to_radians();
        let (ny, nx) = rad.sin_cos();
        let packed = pack_wall_normal_bottom([nx, ny]);
        assert_ne!(packed, 0, "wall normal must never collide with roof sentinel 0");
        assert_eq!(packed & 3, 2, "bottom wall normal sets wall bit and clears top bit");
        let py = (f32::from(packed >> 3) - 4095.0) / 4095.0;
        let px = (1.0 - py.abs()) * if (packed & 4) != 0 { -1.0 } else { 1.0 };
        let len = px.hypot(py);
        let (dx, dy) = (px / len - nx, py / len - ny);
        assert!(dx.hypot(dy) < 5e-4, "deg={deg}: decoded ({}, {}) vs ({nx}, {ny})", px / len, py / len);
    }
}

#[test]
fn unified_pulled_indices_split_segment_across_chunks_with_exact_local_offsets() {
    // Two polygons whose combined vertices exceed MAX_UNIFIED_PULLED_VERTICES
    // while fitting in one triangle segment.
    let poly_a = MAX_UNIFIED_PULLED_VERTICES - 4;
    let poly_b = 10;
    let total = poly_a + poly_b;
    let mut verts: Vec<FillExtrusionLayoutVertex> = (0..total)
        .map(|i| FillExtrusionLayoutVertex { a1: [(i % 1000) as i16, (i / 1000) as i16], a2: [0, 0] })
        .collect();
    verts[poly_a - 1].a2[0] = 1;
    verts[total - 1].a2[0] = 1;
    // One roof triangle in poly_a (local 0,1,2) and one in poly_b (local 5,6,7,
    // whose raw segment indices exceed u16::MAX / PULLED_INDEX_STRIDE).
    let triangles = vec![0u16, 1, 2, (poly_a + 5) as u16, (poly_a + 6) as u16, (poly_a + 7) as u16];
    let segments = vec![SegmentBase::with_lengths(0, 0, total, triangles.len())];
    let centroids = vec![([0, 0], poly_a as u32), ([10, 10], poly_b as u32)];

    let (indices, ranges) =
        build_unified_pulled_indices(&verts, |v| (v.a1, v.a2[0]), &triangles, &segments, &centroids);
    assert_eq!(ranges.len(), 2);
    assert_eq!(ranges[0].first_instance, 0);
    assert_eq!(ranges[1].first_instance, poly_a as u32);
    let roof = |local: usize| (PULLED_INDEX_STRIDE * local + 4) as u16;
    assert_eq!(&indices[ranges[0].first_index as usize..][..3], &[roof(0), roof(1), roof(2)]);
    assert_eq!(&indices[ranges[1].first_index as usize..][..3], &[roof(5), roof(6), roof(7)]);
}
