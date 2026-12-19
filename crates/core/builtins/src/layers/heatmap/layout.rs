use mln_engine::MapMode;
use mln_engine::layer::{BuildCx, Layout, LayoutCx};
use mln_style::error::Error;
use mln_style::feature::GeometryTileFeature as _;
use mln_style::geometry::FeatureType;
use mln_style::layers::Heatmap;
use mln_style::types::HeatmapGeometryModeType;

use super::shape::{Shape, ShapeBucket};
use crate::layers::heatmap::bucket::HeatmapBucket;

pub(crate) struct HeatmapLayout {
    /// The indices of the features the filter accepted, in order.
    features: Vec<usize>,
}

impl Layout<Heatmap> for HeatmapLayout {
    type Bucket = HeatmapBucket;

    fn new(cx: &mut LayoutCx<'_, Heatmap>) -> Result<Self, Error> {
        let tile_layer = cx.source_layer()?;
        let context = cx.filter_context();
        let selection = cx.select(&tile_layer, context);
        Ok(HeatmapLayout { features: selection.indexes(&tile_layer)? })
    }

    fn build(self, cx: &mut BuildCx<'_, Heatmap>) -> Result<Option<HeatmapBucket>, Error> {
        let source_layer = cx.source_layer()?;
        let mut bucket = HeatmapBucket { paint_property_binders: cx.binders(), ..HeatmapBucket::default() };

        let mode = cx
            .layers()
            .first()
            .and_then(|layer| layer.style.layout.heatmap_geometry_mode.as_constant())
            .copied()
            .unwrap_or_default();
        // A standalone tile has no neighbours to supply the heat from
        // outside its bounds. Keep the source buffer in that case.
        let clip = cx.mode() != MapMode::Tile;
        let tile = cx.canonical();
        let grid = cx.subdivision_granularity();
        let line = grid.line.granularity_for_zoom_level(tile.z).max(grid.terrain);
        let fill = grid.fill.granularity_for_zoom_level(tile.z).max(grid.terrain);

        let (mut lines, mut fills, mut edges, mut folds) = (None, None, None, None);
        for &i in &self.features {
            let feature = source_layer.feature(i)?;
            let geometry = feature.geometry()?;
            let kind = feature.feature_type();
            if mode == HeatmapGeometryModeType::Point || kind == FeatureType::Point {
                let prev = bucket.vertices.len();
                bucket.add_points(&geometry);
                if bucket.vertices.len() > prev {
                    cx.populate(&mut bucket.paint_property_binders, i, &feature, bucket.vertices.len(), None, None);
                }
            } else if mode == HeatmapGeometryModeType::Polygon && kind == FeatureType::Polygon {
                let fills = fills.get_or_insert_with(|| ShapeBucket::new(Shape::Fill, cx.binders()));
                let edges = edges.get_or_insert_with(|| ShapeBucket::new(Shape::Boundary, cx.binders()));
                let mut folds = (grid.terrain > 1)
                    .then(|| folds.get_or_insert_with(|| ShapeBucket::new(Shape::Fold, cx.binders())));
                let prev_fills = fills.instances.len();
                let prev_edges = edges.instances.len();
                let prev_folds = folds.as_ref().map_or(0, |group| group.instances.len());
                fills.add_polygons(edges, folds.as_deref_mut(), &geometry, fill, clip);
                for (group, prev) in [(Some(fills), prev_fills), (Some(edges), prev_edges), (folds, prev_folds)] {
                    if let Some(group) = group
                        && group.instances.len() > prev
                    {
                        cx.populate(&mut group.binders, i, &feature, group.instances.len(), None, None);
                    }
                }
            } else {
                let lines = lines.get_or_insert_with(|| ShapeBucket::new(Shape::Line, cx.binders()));
                let prev = lines.instances.len();
                lines.add_lines(&geometry, kind == FeatureType::Polygon, line, clip);
                if lines.instances.len() > prev {
                    cx.populate(&mut lines.binders, i, &feature, lines.instances.len(), None, None);
                }
            }
            cx.index(i, &geometry);
        }
        bucket.shapes =
            [fills, edges, folds, lines].into_iter().flatten().filter(|group| !group.instances.is_empty()).collect();
        Ok((!bucket.segments.is_empty() || !bucket.shapes.is_empty()).then_some(bucket))
    }
}
