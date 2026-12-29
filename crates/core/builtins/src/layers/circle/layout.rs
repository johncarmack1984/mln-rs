// The layout keeps the indices (and sort keys) of the features its filter
// accepted and gets the features again from the source layer when it
// builds the bucket.

use mln_engine::MapMode;
use mln_engine::draw::rows::FeatureRowVertex;
use mln_engine::layer::{BuildCx, Layout, LayoutCx};
use mln_style::StyleValue as _;
use mln_style::constants::EXTENT;
use mln_style::error::Error;
use mln_style::expression::EvaluationContext;
use mln_style::geometry::Point;
use mln_style::layers::Circle;

use crate::layers::circle::bucket::{CircleBucket, CircleLayoutVertex, CircleSegment};
use crate::layers::sort_by_sort_key;

/// A feature the filter accepted, by index (see the file comment).
#[derive(Clone, Copy, Debug)]
pub(crate) struct CircleFeature {
    pub(crate) i: usize,
    pub(crate) sort_key: f32,
}

/// The features a tile's circles draw, in `circle-sort-key` order.
pub(crate) struct CircleLayout {
    pub(crate) features: Vec<CircleFeature>,
}

impl Layout<Circle> for CircleLayout {
    type Bucket = CircleBucket;

    fn new(cx: &mut LayoutCx<'_, Circle>) -> Result<Self, Error> {
        let zoom = cx.zoom();
        let canonical = cx.tile().canonical;
        let world = cx.world();
        let unevaluated_layout = &cx.layers()[0].style.layout;
        let sort_features_by_key = !unevaluated_layout.circle_sort_key.is_undefined();
        let layout = unevaluated_layout.evaluate(&cx.parameters());
        let sort_key_property = &layout.circle_sort_key;

        let mut features: Vec<CircleFeature> = Vec::new();
        let tile_layer = cx.source_layer()?;
        let context = cx.filter_context();
        let selection = cx.select(&tile_layer, context);
        for i in selection.candidates(tile_layer.len()) {
            let feature = tile_layer.feature(i)?;
            if !selection.selects(&feature) {
                continue;
            }
            let sort_key = if sort_features_by_key {
                sort_key_property.evaluate(
                    &EvaluationContext::with_zoom_feature(zoom, Some(&feature))
                        .with_canonical_tile_id(Some(&canonical))
                        .with_world(Some(world)),
                )
            } else {
                0.0
            };
            features.push(CircleFeature { i, sort_key });
        }
        if sort_features_by_key {
            sort_by_sort_key(&mut features, |f| f.sort_key);
        }

        Ok(CircleLayout { features })
    }

    fn build(self, cx: &mut BuildCx<'_, Circle>) -> Result<Option<CircleBucket>, Error> {
        if self.features.is_empty() {
            return Ok(None);
        }
        let source_layer = cx.source_layer()?;
        let mut bucket = CircleBucket { paint_property_binders: cx.binders(), ..CircleBucket::default() };
        let mode = cx.mode();

        let has_rows = bucket.paint_property_binders.values().any(|b| b.interleaved_vertex_buffer.stride != 0);
        let mut row = 0;
        for circle_feature in &self.features {
            let i = circle_feature.i;
            let feature = source_layer.feature(i)?;
            let geometry = feature.geometry()?;

            // A map of many tiles leaves the points outside the tile to the
            // tiles they're in, so that a circle that several tiles hold in
            // their buffers draws once. A tile image draws them all, so that
            // circles from a neighbouring tile aren't cut off at its edge.
            let in_tile =
                |p: &&Point<i16>| (0..EXTENT).contains(&i32::from(p.x)) && (0..EXTENT).contains(&i32::from(p.y));
            let points = geometry.iter().flatten().filter(|p| mode == MapMode::Tile || in_tile(p));
            let vertices = bucket.vertices.get_mut();
            let first = vertices.len();
            vertices.extend(points.map(|p| CircleLayoutVertex { pos: [p.x, p.y] }));
            let added = vertices.len() - first;
            if added > 0 {
                let sort_key = circle_feature.sort_key;
                match bucket.segments.last_mut() {
                    Some(last)
                        if last.first_instance as usize + last.instance_count as usize == first
                            && last.sort_key.total_cmp(&sort_key).is_eq() =>
                    {
                        last.instance_count += added as u32;
                    }
                    _ => bucket.segments.push(CircleSegment {
                        first_instance: first as u32,
                        instance_count: added as u32,
                        sort_key,
                    }),
                }
            }
            if has_rows && bucket.vertices.len() > bucket.features.len() {
                bucket.features.get_mut().resize(bucket.vertices.len(), FeatureRowVertex { row });
                row += 1;
                cx.populate(&mut bucket.paint_property_binders, i, &feature, row as usize, None, None);
            }

            cx.index(i, &geometry);
        }

        Ok((!bucket.segments.is_empty()).then_some(bucket))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use geo_types::Geometry;
    use mln_engine::bench::TileLayout;
    use mln_engine::tile::TileData;
    use mln_style::Style;
    use mln_style::feature::{Feature, Identifier, PropertyMap, Value};
    use serde_json::json;

    use super::*;

    #[test]
    fn a_multipoint_stores_one_paint_row_with_only_the_zoom_stops_it_needs() {
        let circle = |id, radius| {
            json!({
                "id": id, "type": "circle", "source": "source",
                "paint": {"circle-color": ["get", "color"], "circle-radius": radius}
            })
        };
        let style = json!({
            "version": 8,
            "sources": {"source": {"type": "vector", "tiles": ["tiles"]}},
            "layers": [
                circle("source", json!(["get", "radius"])),
                circle("composite", json!(["interpolate", ["linear"], ["zoom"],
                    0, ["get", "radius"], 1, 10])),
                {"id": "uniform", "type": "circle", "source": "source"}
            ]
        });
        let registry = crate::registry();
        let style = Style::from_json(registry.style(), &style.to_string()).unwrap();
        let feature = Feature {
            geometry: Some(Geometry::MultiPoint(geo_types::MultiPoint::from(vec![(100, 100), (200, 200)]))),
            properties: Arc::new(PropertyMap::from_iter([
                ("radius".to_owned(), Value::Double(4.0)),
                ("color".to_owned(), Value::String("red".into())),
            ])),
            id: Identifier::Null,
        };
        let data = TileData::Features(Arc::new(vec![feature]));
        let layout = TileLayout::new(&registry, &style, "source", |_| true, (0, 0, 0), &data, |_| None).unwrap();
        let laid_out = layout.run(data).unwrap();
        let bytes = |layer: &str| {
            let bucket = laid_out.bucket::<CircleBucket>(layer).unwrap();
            let paint = bucket.paint_property_binders.get(layer).unwrap();
            paint.interleaved_vertex_buffer.shared_vertex_vector.len()
        };
        assert_eq!(bytes("uniform"), 0);
        assert_eq!(bytes("source"), 16);
        assert_eq!(bytes("composite"), 32);
    }

    /// The order a circle layer with `circle-sort-key` set to `sort_key`
    /// draws three points ranked 2, 0 and 1, by their index.
    fn order(sort_key: Option<serde_json::Value>) -> Vec<usize> {
        let mut layer = json!({ "id": "circle", "type": "circle", "source": "source" });
        if let Some(sort_key) = sort_key {
            layer["layout"]["circle-sort-key"] = sort_key;
        }
        let style = json!({
            "version": 8,
            "sources": {"source": {"type": "vector", "tiles": ["tiles"]}},
            "layers": [layer],
        });
        let registry = crate::registry();
        let style = Style::from_json(registry.style(), &style.to_string()).expect("the style");
        let features = [2.0, 0.0, 1.0]
            .into_iter()
            .enumerate()
            .map(|(i, rank)| Feature {
                geometry: Some(Geometry::Point(geo_types::Point::new((i as i16 + 1) * 100, 100))),
                properties: Arc::new(PropertyMap::from_iter([("rank".to_owned(), Value::Double(rank))])),
                id: Identifier::Null,
            })
            .collect();
        let data = TileData::Features(Arc::new(features));
        let layout =
            TileLayout::new(&registry, &style, "source", |_| true, (0, 0, 0), &data, |_| None).expect("a layout");
        let laid_out = layout.run(data).expect("the layout's buckets");
        let bucket = laid_out.bucket::<CircleBucket>("circle").expect("a circle bucket");
        bucket.vertices.data().iter().map(|v| (v.pos[0] / 100 - 1) as usize).collect()
    }

    #[test]
    fn circles_draw_in_sort_key_order() {
        // Without a key, circles draw in source order; features whose set
        // keys tie draw in reverse source order.
        assert_eq!(order(None), [0, 1, 2]);
        assert_eq!(order(Some(json!(5))), [2, 1, 0]);
        assert_eq!(order(Some(json!(["step", ["zoom"], 5, 10, 10]))), [2, 1, 0]);
        assert_eq!(order(Some(json!(["number", ["get", "rank"]]))), [1, 2, 0]);
    }

    #[test]
    fn tile_dependent_circle_sort_key_receives_canonical_tile_id() {
        use mln_style::expression::functions::Params;
        use mln_style::expression::{
            Dependency, DynamicEvaluator, DynamicOverload, EvaluationError, EvaluationResult, Expr, Type,
            Value as ExprValue,
        };

        #[derive(Debug)]
        struct TileSign;
        impl DynamicEvaluator for TileSign {
            fn evaluate(&self, _args: &[Expr], cx: &EvaluationContext<'_>) -> EvaluationResult {
                let id = cx.canonical.ok_or_else(|| EvaluationError::new("missing canonical tile"))?;
                Ok(ExprValue::Number(if id.x == 0 { 1.0 } else { -1.0 }))
            }
        }

        let mut builder = mln_engine::RegistryBuilder::new();
        crate::register_builtins(&mut builder).unwrap();
        builder
            .functions_mut()
            .add_dynamic(
                "test:tile-sign",
                vec![DynamicOverload {
                    result: Type::Number,
                    params: Params::Fixed(vec![]),
                    dependencies: Dependency::TILE,
                    eval: Arc::new(TileSign),
                }],
            )
            .unwrap();
        let registry = builder.build();
        let style = json!({
            "version": 8,
            "sources": {"source": {"type": "vector", "tiles": ["tiles"]}},
            "layers": [{
                "id": "circle",
                "type": "circle",
                "source": "source",
                "layout": {"circle-sort-key": ["*", ["get", "rank"], ["test:tile-sign"]]}
            }],
        });
        let style = Style::from_json(registry.style(), &style.to_string()).expect("the style");
        let features: Vec<_> = [2.0, 0.0, 1.0]
            .into_iter()
            .enumerate()
            .map(|(i, rank)| Feature {
                geometry: Some(Geometry::Point(geo_types::Point::new((i as i16 + 1) * 100, 100))),
                properties: Arc::new(PropertyMap::from_iter([("rank".to_owned(), Value::Double(rank))])),
                id: Identifier::Null,
            })
            .collect();

        let order_for_tile = |tile: (u8, u32, u32)| {
            let data = TileData::Features(Arc::new(features.clone()));
            let layout =
                TileLayout::new(&registry, &style, "source", |_| true, tile, &data, |_| None).expect("a layout");
            let laid_out = layout.run(data).expect("the layout's buckets");
            let bucket = laid_out.bucket::<CircleBucket>("circle").expect("a circle bucket");
            bucket.vertices.data().iter().map(|v| (v.pos[0] / 100 - 1) as usize).collect::<Vec<_>>()
        };
        assert_eq!(order_for_tile((2, 0, 0)), [1, 2, 0]);
        assert_eq!(order_for_tile((2, 1, 0)), [0, 2, 1]);
    }
}
