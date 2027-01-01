use mln_engine::MapMode;
use mln_engine::draw::rows::FeatureRowVertex;
use mln_engine::layer::{BuildCx, Layout, LayoutCx};
use mln_style::error::Error;
use mln_style::feature::GeometryTileFeature as _;
use mln_style::geometry::FeatureType;
use mln_style::layers::HeatmapLayoutStyle;
use mln_style::types::HeatmapGeometryModeType;

use super::shape::{Shape, ShapeBucket};
use crate::layers::heatmap::bucket::HeatmapBucket;

pub(crate) struct HeatmapLayout {
    /// The indices of the features the filter accepted, in order.
    features: Vec<usize>,
}

impl Layout for HeatmapLayout {
    type Bucket = HeatmapBucket;

    fn new(cx: &mut LayoutCx<'_>) -> Result<Self, Error> {
        let tile_layer = cx.source_layer()?;
        let context = cx.filter_context();
        let selection = cx.select(&tile_layer, context);
        Ok(HeatmapLayout { features: selection.indexes(&tile_layer)? })
    }

    fn build(self, cx: &mut BuildCx<'_>) -> Result<Option<HeatmapBucket>, Error> {
        let source_layer = cx.source_layer()?;
        let mut bucket = HeatmapBucket { paint_property_binders: cx.binders(), ..HeatmapBucket::default() };

        let mode = cx
            .layers()
            .first()
            .and_then(|layer| {
                HeatmapLayoutStyle::new(layer.style.layout())
                    .heatmap_geometry_mode()
                    .as_constant::<HeatmapGeometryModeType>()
            })
            .copied()
            .unwrap_or_default();
        // A standalone tile has no neighbours to supply the heat from
        // outside its bounds. Keep the source buffer in that case.
        let clip = cx.mode() != MapMode::Tile;
        let tile = cx.canonical();
        // Bottom-row tiles have no tile below to draw segments on y == EXTENT.
        let south_edge = 1u64.checked_shl(u32::from(tile.z)).is_some_and(|rows| u64::from(tile.y) + 1 == rows);
        let grid = cx.subdivision_granularity();
        let line = grid.line.granularity_for_zoom_level(tile.z).max(grid.terrain);
        let fill = grid.fill.granularity_for_zoom_level(tile.z).max(grid.terrain);

        let (mut lines, mut fills, mut edges, mut folds) = (None, None, None, None);
        let indexed = bucket.paint_property_binders.values().any(|b| b.interleaved_vertex_buffer.stride != 0);
        for &i in &self.features {
            let feature = source_layer.feature(i)?;
            let geometry = feature.geometry()?;
            let kind = feature.feature_type();
            if mode == HeatmapGeometryModeType::Point || kind == FeatureType::Point {
                let prev = bucket.vertices.len();
                bucket.add_points(&geometry);
                if indexed && bucket.vertices.len() > prev {
                    let row = FeatureRowVertex { row: bucket.row_ends.len() as u32 };
                    bucket.features.get_mut().resize(bucket.vertices.len(), row);
                    bucket.row_ends.push((bucket.vertices.len() / 4) as u32);
                    cx.populate(&mut bucket.paint_property_binders, i, &feature, bucket.row_ends.len(), None, None);
                }
            } else if mode == HeatmapGeometryModeType::Polygon && kind == FeatureType::Polygon {
                let fills = fills.get_or_insert_with(|| {
                    bucket.polygons = cx.binders();
                    ShapeBucket::new(Shape::Fill)
                });
                let edges = edges.get_or_insert_with(|| ShapeBucket::new(Shape::Boundary));
                let mut folds = (grid.terrain > 1).then(|| folds.get_or_insert_with(|| ShapeBucket::new(Shape::Fold)));
                fills.add_polygons(edges, folds.as_deref_mut(), &geometry, fill, clip);
                let mut emitted = false;
                if indexed {
                    let row = FeatureRowVertex { row: fills.row_ends.len() as u32 };
                    for group in [Some(&mut *fills), Some(edges), folds].into_iter().flatten() {
                        if group.instances.len() > group.features.len() {
                            group.features.get_mut().resize(group.instances.len(), row);
                            emitted = true;
                        }
                    }
                }
                if emitted {
                    fills.row_ends.push(fills.instances.len() as u32);
                    cx.populate(&mut bucket.polygons, i, &feature, fills.row_ends.len(), None, None);
                }
            } else {
                let lines = lines.get_or_insert_with(|| {
                    bucket.lines = cx.binders();
                    ShapeBucket::new(Shape::Line)
                });
                let prev = lines.instances.len();
                lines.add_lines(&geometry, kind == FeatureType::Polygon, line, clip, south_edge);
                if indexed && lines.instances.len() > prev {
                    let row = FeatureRowVertex { row: lines.row_ends.len() as u32 };
                    lines.features.get_mut().resize(lines.instances.len(), row);
                    lines.row_ends.push(lines.instances.len() as u32);
                    cx.populate(&mut bucket.lines, i, &feature, lines.row_ends.len(), None, None);
                }
            }
            cx.index(i, &geometry);
        }
        bucket.shapes =
            [fills, edges, folds, lines].into_iter().flatten().filter(|group| !group.instances.is_empty()).collect();
        Ok((!bucket.segments.is_empty() || !bucket.shapes.is_empty()).then_some(bucket))
    }
}
