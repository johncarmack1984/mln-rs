// Rendered and source feature queries, symbol queries, and feature extensions.

use std::sync::Arc;

use mln_style::collections::VecMap;
use mln_style::error::Error;
use mln_style::expression::{EvaluationContext, with_geojson_feature};
use mln_style::feature::PropertyMap;
use mln_style::sort;

use super::RenderOrchestrator;
use crate::geo::ScreenCoordinate;
use crate::layer::render_layer::{OnTerrain, RenderLayer};
use crate::placement::PlacedSymbolData;
use crate::query::feature_index::{
    FeatureSelection, Found, QueryGround, QueryLayers, QueryResults, query_screen_geometry, tile_holding,
};
use crate::query::{FeatureExtensionValue, IndexedSubfeature, RenderedQueryOptions, SourceQueryOptions};
use crate::render::terrain::{TerrainElevation, TileGround};
use crate::tile::feature::Feature;
use crate::tile_store::contents::RenderedFeatureQuery;

/// Distinct query pass modes for tile-backed layers.
///
/// Flat, draped, and standing layers resolve screen coordinates differently
/// against terrain, and 3D volume layers query along lines of sight rather
/// than at sea level or on the ground surface.
#[derive(Clone, Copy)]
enum QueryMode {
    Flat = 0,
    FlatVolume = 1,
    Draped = 2,
    DrapedVolume = 3,
    Standing = 4,
}

impl QueryMode {
    const ALL: [Self; 5] = [Self::Flat, Self::FlatVolume, Self::Draped, Self::DrapedVolume, Self::Standing];

    fn for_layer(layer: &dyn RenderLayer, has_terrain: bool) -> Self {
        let terrain = layer.terrain();
        let volume = layer.geometry().uses_scene_depth();
        if !has_terrain || terrain == OnTerrain::Flat {
            if volume { Self::FlatVolume } else { Self::Flat }
        } else if volume {
            Self::DrapedVolume
        } else if terrain.stands() {
            Self::Standing
        } else {
            Self::Draped
        }
    }

    fn volume(self) -> bool {
        matches!(self, Self::FlatVolume | Self::DrapedVolume)
    }

    fn ground(self, elevation: Option<&TerrainElevation>) -> Option<QueryGround<'_>> {
        let elevation = elevation?;
        match self {
            Self::Flat | Self::FlatVolume => None,
            Self::Draped | Self::DrapedVolume => Some(QueryGround { elevation, standing: false }),
            Self::Standing => Some(QueryGround { elevation, standing: true }),
        }
    }
}

#[derive(Default)]
struct QueryGroup<'a> {
    layers: QueryLayers<'a>,
    /// The layers that draw each source. A source's tiles answer for these
    /// only, whatever buckets they still hold of a layer that has left it.
    of_source: VecMap<&'a str, QueryLayers<'a>>,
}

impl RenderOrchestrator {
    /// Queries the rendered features in `geometry`. `Err` if the query fails
    /// (a malformed tile).
    pub(crate) fn query_rendered_features(
        &mut self,
        geometry: &[ScreenCoordinate],
        options: &RenderedQueryOptions,
    ) -> Result<Vec<Feature>, Error> {
        // A query answers from the layouts that arrived since the update.
        self.receive_tiles();
        let render_layers: Vec<&dyn RenderLayer> = match &options.layer_ids {
            Some(layer_ids) => match &self.style {
                Some(style) => layer_ids
                    .iter()
                    .filter_map(|id| style.layer_index(id))
                    .filter_map(|style_index| self.render_index_of(style_index))
                    .map(|index| &*self.layers[index])
                    .collect(),
                None => Vec::new(),
            },
            None => self.layers.iter().map(AsRef::as_ref).collect(),
        };
        let mut layers = QueryLayers::default();
        for layer in render_layers {
            layers.entry(layer.id()).or_insert(layer);
        }

        self.query_rendered_features_in(geometry, options, &layers)
    }

    /// Adds the symbols of `symbol_layers` whose placed shapes `geometry`
    /// touches to `results_by_layer`, but not those that the ground in front
    /// of them hides, over `ground` where the map has terrain.
    fn query_rendered_symbols(
        &self,
        results_by_layer: &mut QueryResults,
        geometry: &[ScreenCoordinate],
        ground: Option<&TerrainElevation>,
        symbol_layers: &QueryLayers<'_>,
        options: &RenderedQueryOptions,
    ) -> Result<(), Error> {
        if symbol_layers.is_empty() {
            return Ok(());
        }
        let index = self.placements.index();
        let shows = |feature: &IndexedSubfeature| {
            let (Some(ground), Some((point, height))) = (ground, feature.stands_at) else {
                return true;
            };
            let Ok(data) = index.query_data(feature.bucket_instance_id) else {
                return true;
            };
            TileGround::new(ground, data.tile_id.to_unwrapped()).visibility(&self.view, point, height) >= 0.5
        };
        let mut rendered_symbols = index.query_rendered(geometry, shows);
        let mut bucket_query_data = Vec::with_capacity(rendered_symbols.len());
        for bucket_instance_id in rendered_symbols.keys() {
            bucket_query_data.push(index.query_data(*bucket_instance_id).map_err(Error::failed)?);
        }
        // Symbols sort only within their bucket, so the buckets go in the
        // order of their tiles for a predictable order of all of them.
        sort::sort_by_key(&mut bucket_query_data, |d| {
            (d.tile_id.canonical.z, d.tile_id.canonical.y, d.tile_id.wrap, d.tile_id.canonical.x)
        });

        for query_data in bucket_query_data {
            let Some(feature_index) = &query_data.feature_index else {
                continue;
            };
            let symbol_features = rendered_symbols.remove(&query_data.bucket_instance_id).unwrap_or_default();
            let selection = FeatureSelection {
                layers: symbol_layers,
                options,
                global_state: self.global_state.as_deref(),
                tile_id: &query_data.tile_id,
                feature_state: self.tile_store.source(query_data.source).map(|source| &source.info.feature_state),
                world: self.view.world(),
            };
            let bucket_symbols = feature_index.lookup_symbol_features(
                &symbol_features,
                &selection,
                query_data.feature_sort_order.as_ref(),
            )?;

            for (layer_id, features) in bucket_symbols {
                results_by_layer.entry(layer_id).or_default().extend(features);
            }
        }
        Ok(())
    }

    /// Adds what `geometry` hits of what `layers` show other than their
    /// tiles' features ([`Layer::hit_frame`]), as of the last update, over
    /// `ground` where the map has terrain, that the query's filter takes,
    /// placed in a tile that holds each feature's geometry.
    ///
    /// [`Layer::hit_frame`]: crate::layer::Layer::hit_frame
    fn query_frame_hits(
        &self,
        results_by_layer: &mut QueryResults,
        geometry: &[ScreenCoordinate],
        ground: Option<&TerrainElevation>,
        layers: &QueryLayers<'_>,
        options: &RenderedQueryOptions,
    ) {
        let context = EvaluationContext::with_zoom_feature(self.view.zoom(), None)
            .with_global_state(self.global_state.as_deref());
        let mut hits = Vec::new();
        for (id, layer) in layers {
            layer.hit_frame(&self.view, geometry, ground, &mut hits);
            if let Some(filter) = &options.filter {
                hits.retain(|hit| {
                    let feature = hit.to_geojson_feature();
                    let tile = feature.geometry.as_ref().map(tile_holding);
                    let context = context.with_canonical_tile_id(tile.as_ref());
                    with_geojson_feature(&feature, context, |cx| filter.evaluate(cx))
                });
            }
            if hits.is_empty() {
                continue;
            }
            let source = &layer.base().style.base().source;
            for hit in &mut hits {
                source.clone_into(&mut hit.source);
            }
            #[expect(clippy::iter_with_drain, reason = "the next layer reuses `hits`")]
            results_by_layer.entry((*id).to_owned()).or_default().extend(hits.drain(..).map(Found::from));
        }
    }

    fn query_rendered_features_in(
        &self,
        geometry: &[ScreenCoordinate],
        options: &RenderedQueryOptions,
        layers: &QueryLayers<'_>,
    ) -> Result<Vec<Feature>, Error> {
        let elevation = self.terrain.ground().map(|ground| &**ground);
        let mut groups: [QueryGroup<'_>; 5] = Default::default();
        let mut symbol_layers = QueryLayers::default();
        for (id, &layer) in layers {
            if !layer.needs_rendering() || !layer.supports_zoom(self.zoom_history.last_zoom) {
                continue;
            }
            if layer.base().evaluated_properties.entry().places() {
                symbol_layers.insert(*id, layer);
            }
            let mode = QueryMode::for_layer(layer, elevation.is_some());
            let group = &mut groups[mode as usize];
            group.layers.insert(*id, layer);
            let source_id = layer.base().style.base().source.as_str();
            if !source_id.is_empty() {
                group.of_source.entry(source_id).or_default().insert(*id, layer);
            }
        }

        let proj_matrix = self.view.projection_matrix_with(self.view.near_z(), false);
        // Traced once for every source. Symbols are found where they were
        // placed, on the screen, so they take the geometry as it is.
        let traced = query_screen_geometry(&self.view, geometry, elevation.is_some());
        let mut results_by_layer = QueryResults::default();
        for mode in QueryMode::ALL {
            let group = &groups[mode as usize];
            if group.layers.is_empty() {
                continue;
            }
            let volume = mode.volume();
            let ground = mode.ground(elevation);
            let near_distance = if volume && !self.view.is_globe() {
                self.view.volume_clip_distances(ground.is_some()).0
            } else {
                self.view.near_z()
            };
            for (&source_id, layers) in &group.of_source {
                let Some(source) = self.source_tiles(source_id) else {
                    continue;
                };
                let query = RenderedFeatureQuery {
                    // A volume tests the projected mesh against the original
                    // screen polygon. The ground trace only bounds its candidates.
                    screen: if volume { geometry } else { &traced },
                    ground,
                    near_distance,
                    view: &self.view,
                    layers,
                    options,
                    global_state: self.global_state.as_deref(),
                    proj_matrix: &proj_matrix,
                };
                results_by_layer.extend(source.query_rendered_features(&query, &traced, volume)?);
            }
        }

        self.query_rendered_symbols(&mut results_by_layer, geometry, elevation, &symbol_layers, options)?;
        for group in &groups {
            if !group.layers.is_empty() {
                self.query_frame_hits(&mut results_by_layer, geometry, elevation, &group.layers, options);
            }
        }

        let mut result = Vec::new();
        if results_by_layer.is_empty() {
            return Ok(result);
        }

        // The results go from the topmost style layer down, except that the
        // 3D layers' features go nearest the camera first: at each 3D layer's
        // place go those of it and the 3D layers above it, nearest first, until
        // the nearest left is of a 3D layer below it.
        let layers = self.style.as_ref().map_or_default(|style| Arc::clone(style.layer_list()));
        let is_volume = |id: &str| {
            groups[QueryMode::FlatVolume as usize].layers.contains_key(id)
                || groups[QueryMode::DrapedVolume as usize].layers.contains_key(id)
        };
        let is_active = |id: &str| groups.iter().any(|group| group.layers.contains_key(id));
        // The 3D layers' features, by their layer's place, nearest first;
        // those as near as each other in their layers' order.
        let mut volumes: Vec<(usize, &str, Found)> = Vec::new();
        for (index, style_layer) in layers.iter().enumerate().rev() {
            let id = style_layer.id();
            if is_volume(id)
                && let Some(features) = results_by_layer.remove(id)
            {
                volumes.extend(features.into_iter().map(|found| (index, id, found)));
            }
        }
        let distance = |found: &Found| found.distance.unwrap_or(f64::INFINITY);
        sort::sort_by(&mut volumes, |(.., a), (.., b)| distance(a).total_cmp(&distance(b)));
        let mut volumes = volumes.into_iter().peekable();
        let mut push = |id: &str, mut found: Found| {
            id.clone_into(&mut found.feature.layer);
            result.push(found.feature);
        };
        for (index, style_layer) in layers.iter().enumerate().rev() {
            let id = style_layer.id();
            if !is_active(id) {
                continue;
            }
            if is_volume(id) {
                while let Some((_, id, found)) = volumes.next_if(|(nearest, ..)| *nearest >= index) {
                    push(id, found);
                }
            } else if let Some(features) = results_by_layer.remove(id) {
                for found in features {
                    push(id, found);
                }
            }
        }

        Ok(result)
    }

    /// A copy of the placed symbols' data (the placement is shared).
    pub(crate) fn placed_symbols_data(&self) -> Vec<PlacedSymbolData> {
        self.placements.placed_symbols_data().to_vec()
    }

    /// Queries the features of the source `source_id`. `Err`: as
    /// [`query_rendered_features`](Self::query_rendered_features).
    pub(crate) fn query_source_features(
        &mut self,
        source_id: &str,
        options: &SourceQueryOptions,
    ) -> Result<Vec<Feature>, Error> {
        self.receive_tiles();
        let Some(source) = self.source_tiles(source_id) else {
            return Ok(Vec::new());
        };

        source.query_source_features(options, self.global_state.as_deref(), self.view.world())
    }

    /// Queries a feature extension of the source `source_id`; a null value
    /// for a source the style doesn't have.
    pub(crate) fn query_feature_extensions(
        &self,
        source_id: &str,
        feature: &Feature,
        extension: &str,
        extension_field: &str,
        args: Option<&PropertyMap>,
    ) -> Result<FeatureExtensionValue, Error> {
        let Some(source) = self.render_source(source_id) else {
            return Ok(FeatureExtensionValue::default());
        };
        let style_source = &source.base().style_source;
        let Some(source_type) = self.registry.source_type(style_source.info().name()) else {
            return Ok(FeatureExtensionValue::default());
        };
        source_type.query_feature_extension(style_source, feature, extension, extension_field, args)
    }
}
