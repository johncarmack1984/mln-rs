use std::borrow::Cow;
use std::sync::Arc;
#[cfg(not(all(feature = "mvt", feature = "mlt")))]
use std::sync::Once;

use geo_types::{Geometry, Polygon};
use mln_style::feature::{
    GeometryCollection, GeometryTileFeature, Heights, Identifier, LineDistances, PropertyMap, ValueRef,
    to_geometry_collection,
};
use mln_style::geometry::{FeatureType, to_feature_type};
use mln_style::sources::tileset::PromoteId;
use mln_style::types::HeightMode;
#[cfg(any(feature = "mvt", feature = "mlt"))]
use mln_wire::payload;
use mln_wire::{Reader, Wire, Writer};

use crate::layer::feature_transform::{FeatureEdit, TransformedFeatures};
#[cfg(not(all(feature = "mvt", feature = "mlt")))]
use crate::log_target;
use crate::tile::TileError;
use crate::tile::cut::{CutData, CutFeature, CutLayer, Uncut};
#[cfg(feature = "mlt")]
use crate::tile::mlt::{MltFeature, MltLayer, MltTile};
#[cfg(feature = "mvt")]
use crate::tile::mvt::{MvtFeature, MvtLayer, MvtLayers, MvtTile};

/// A feature in tile coordinates, as GeoJSON and custom geometry sources cut
/// them.
pub type GeoJsonFeature = mln_style::feature::Feature<i16, Arc<PropertyMap>>;

/// A tile's features as their source cut them to the tile, in tile
/// coordinates, and the polygons it cut through, whole.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FeatureParts {
    pub features: Arc<Vec<GeoJsonFeature>>,
    /// The polygons of `features` that the source cut the tile through and
    /// that are under
    /// [`WHOLE_POLYGON_TILES`](crate::tile::cut::WHOLE_POLYGON_TILES) tiles
    /// across, whole ([`GeometryTileFeature::whole_polygons`]): in the order
    /// of their features, and of the features' polygons.
    pub whole_polygons: Vec<WholePolygon>,
    /// Heights in feature order, all in one mode, or empty for a 2D tile.
    pub heights: Vec<Arc<Heights>>,
    /// Source distances of clipped lines in feature order. Trailing
    /// entries without distances are omitted.
    pub line_distances: Vec<Option<LineDistances>>,
}

/// A polygon that a tile holds a part of, whole.
#[derive(Clone, Debug, PartialEq, mln_wire::Wire)]
pub struct WholePolygon {
    /// The index of the polygon's feature among the tile's.
    pub feature: u32,
    /// The index of the tile's part of the polygon among the polygons of
    /// the feature's geometry.
    pub part: u32,
    pub polygon: Polygon<i16>,
}

/// The data of a vector tile. Cloning is cheap: each kind shares what it is
/// made from, and what has been decoded of it.
///
/// It is written (`mln_wire::Wire`) as what it is made from: the bytes of an
/// MVT or MLT tile, as a payload (`mln_wire::payload`), or the features.
#[derive(Clone)]
pub enum TileData {
    #[cfg(feature = "mvt")]
    Mvt(MvtTile),
    #[cfg(feature = "mlt")]
    Mlt(MltTile),
    /// One layer, which every layer name finds.
    Features(Arc<Vec<GeoJsonFeature>>),
    /// One layer, which every layer name finds: of features that their
    /// source cut to the tile, with the polygons it cut through.
    Parts(Arc<FeatureParts>),
    /// A tile past its tileset's last zoom: the part of its ancestor's data
    /// there that reaches it.
    Cut(Arc<CutData>),
}

impl TileData {
    /// Builds MVT tile data from encoded bytes, or logs once and returns
    /// `None` when built without the `mvt` feature.
    #[cfg_attr(feature = "mvt", expect(clippy::unnecessary_wraps, reason = "returns None when mvt is disabled"))]
    #[must_use]
    pub fn from_mvt(bytes: Arc<Vec<u8>>, promote_id: Option<Arc<PromoteId>>) -> Option<Self> {
        #[cfg(feature = "mvt")]
        {
            Some(TileData::Mvt(MvtTile::with_promote_id(bytes, promote_id)))
        }
        #[cfg(not(feature = "mvt"))]
        {
            static UNSUPPORTED: Once = Once::new();
            let _ = (bytes, promote_id);
            UNSUPPORTED.call_once(|| {
                tracing::warn!(target: log_target::PARSE_TILE, "MVT tiles draw nothing: built without the mvt feature");
            });
            None
        }
    }

    /// Builds MLT tile data from encoded bytes, or logs once and returns
    /// `None` when built without the `mlt` feature.
    #[cfg_attr(feature = "mlt", expect(clippy::unnecessary_wraps, reason = "returns None when mlt is disabled"))]
    #[must_use]
    pub fn from_mlt(bytes: Arc<Vec<u8>>, promote_id: Option<Arc<PromoteId>>) -> Option<Self> {
        #[cfg(feature = "mlt")]
        {
            Some(TileData::Mlt(MltTile::with_promote_id(bytes, promote_id)))
        }
        #[cfg(not(feature = "mlt"))]
        {
            static UNSUPPORTED: Once = Once::new();
            let _ = (bytes, promote_id);
            UNSUPPORTED.call_once(|| {
                tracing::warn!(target: log_target::PARSE_TILE, "MLT tiles draw nothing: built without the mlt feature");
            });
            None
        }
    }

    /// The raw encoded bytes this tile was constructed from, if it is an
    /// encoded vector tile (MVT or MLT).
    #[must_use]
    pub fn encoded_bytes(&self) -> Option<&[u8]> {
        match self {
            #[cfg(feature = "mvt")]
            TileData::Mvt(tile) => Some(tile.bytes().as_slice()),
            #[cfg(feature = "mlt")]
            TileData::Mlt(tile) => Some(tile.bytes().as_slice()),
            TileData::Features(_) | TileData::Parts(_) | TileData::Cut(_) => None,
        }
    }

    /// Whether this tile data supports planned filter-key extraction (MVT).
    #[must_use]
    pub(crate) fn supports_planned_filter_keys(&self) -> bool {
        #[cfg(feature = "mvt")]
        {
            matches!(self, TileData::Mvt(_))
        }
        #[cfg(not(feature = "mvt"))]
        {
            let _ = self;
            false
        }
    }

    /// The first layer named `name`; `None` if the data has none. Fails for
    /// a tile whose layers can't be found, or a layer that can't be decoded.
    pub fn layer(&self, name: &str) -> Result<Option<TileLayer<'_>>, TileError> {
        Ok(match self {
            #[cfg(feature = "mvt")]
            TileData::Mvt(tile) => {
                tile.layer(name)?.map(|layer| TileLayer::Mvt(layer, id_property(tile.promote_id(), name)))
            }
            #[cfg(feature = "mlt")]
            TileData::Mlt(tile) => {
                tile.layer(name).map(|layer| TileLayer::Mlt(layer, id_property(tile.promote_id(), name)))
            }
            TileData::Features(features) => Some(TileLayer::Features(features, &[], &[], &[])),
            TileData::Parts(parts) => {
                Some(TileLayer::Features(&parts.features, &parts.whole_polygons, &parts.heights, &parts.line_distances))
            }
            TileData::Cut(data) => data.layer(name)?.map(TileLayer::Cut),
        })
    }

    /// Whether the data has a layer named `name`, found without decoding the
    /// layer where the data can. Fails as [`layer`](Self::layer) does.
    pub(crate) fn has_layer(&self, name: &str) -> Result<bool, TileError> {
        match self {
            #[cfg(feature = "mvt")]
            TileData::Mvt(tile) => tile.has_layer(name),
            #[cfg(feature = "mlt")]
            TileData::Mlt(tile) => Ok(tile.has_layer(name)),
            TileData::Features(_) | TileData::Parts(_) => Ok(true),
            TileData::Cut(data) => data.has_layer(name),
        }
    }

    /// Cheap check for whether the data is known to carry zero features across
    /// all layers (for example, an empty GeoJSON tile). Returns `false` for
    /// encoded vector tiles without decoding them.
    #[must_use]
    pub(crate) fn is_known_empty(&self) -> bool {
        match self {
            TileData::Features(features) => features.is_empty(),
            TileData::Parts(parts) => parts.features.is_empty(),
            #[cfg(feature = "mvt")]
            TileData::Mvt(tile) => tile.bytes().is_empty(),
            #[cfg(feature = "mlt")]
            TileData::Mlt(tile) => tile.bytes().is_empty(),
            TileData::Cut(data) => data.ancestor().data().is_known_empty(),
        }
    }
}

enum TileLayersInner<'a> {
    Raw {
        data: &'a TileData,
        /// The layers of MVT data. Other data keeps what it decodes, or has
        /// nothing to decode.
        #[cfg(feature = "mvt")]
        mvt: Option<MvtLayers<'a>>,
    },
    Overridden {
        data: &'a TileData,
        inner: &'a dyn LayerSource,
        edits: Arc<TransformedFeatures>,
    },
}

/// The layers of a [`TileData`] for a pass over the tile's layouts or a query
/// of its features, each decoded once however often the pass reads it.
pub struct TileLayers<'a> {
    inner: TileLayersInner<'a>,
}

impl<'a> TileLayers<'a> {
    pub(crate) fn new(data: &'a TileData) -> Self {
        #[cfg(feature = "mvt")]
        let mvt = match data {
            TileData::Mvt(tile) => Some(MvtLayers::new(tile)),
            _ => None,
        };
        TileLayers {
            inner: TileLayersInner::Raw {
                data,
                #[cfg(feature = "mvt")]
                mvt,
            },
        }
    }

    /// Returns a view over `self` that applies sparse [`TransformedFeatures`]
    /// edits without copying untouched features or re-decoding MVT layers.
    pub(crate) fn with_edits(&self, edits: Arc<TransformedFeatures>) -> TileLayers<'_> {
        TileLayers { inner: TileLayersInner::Overridden { data: self.data(), inner: self, edits } }
    }

    /// The data whose layers these are.
    pub(crate) fn data(&self) -> &'a TileData {
        match &self.inner {
            TileLayersInner::Raw { data, .. } | TileLayersInner::Overridden { data, .. } => data,
        }
    }

    /// [`TileData::layer`].
    pub(crate) fn layer(&self, name: &str) -> Result<Option<TileLayer<'_>>, TileError> {
        match &self.inner {
            #[cfg(feature = "mvt")]
            TileLayersInner::Raw { data: TileData::Mvt(tile), mvt: Some(layers) } => {
                Ok(layers.layer(name)?.map(|layer| TileLayer::Mvt(layer, id_property(tile.promote_id(), name))))
            }
            TileLayersInner::Raw { data, .. } => data.layer(name),
            TileLayersInner::Overridden { inner, edits, .. } => {
                Ok(inner.layer(name)?.map(|layer| layer.with_edits(Arc::clone(edits))))
            }
        }
    }
}

/// [`TileLayers`] as the layout contexts hold it: behind `dyn`, whose
/// lifetime may shorten to a context's, as the cache's own can't.
pub(crate) trait LayerSource {
    /// [`TileLayers::layer`].
    fn layer(&self, name: &str) -> Result<Option<TileLayer<'_>>, TileError>;
}

impl LayerSource for TileLayers<'_> {
    fn layer(&self, name: &str) -> Result<Option<TileLayer<'_>>, TileError> {
        TileLayers::layer(self, name)
    }
}

/// The property whose value is the id of the features of source layer
/// `name`, if `promote_id` names one.
#[cfg(any(feature = "mvt", feature = "mlt"))]
fn id_property<'a>(promote_id: Option<&'a Arc<PromoteId>>, name: &str) -> Option<&'a str> {
    promote_id?.property(name)
}

/// A layer of a [`TileData`]. An MVT or MLT layer has the property whose
/// value is its features' id, if its source promotes one.
pub enum TileLayer<'a> {
    #[cfg(feature = "mvt")]
    Mvt(MvtLayer<'a>, Option<&'a str>),
    #[cfg(feature = "mlt")]
    Mlt(MltLayer<'a>, Option<&'a str>),
    /// Features with their source's whole polygons, heights and line distances.
    Features(&'a [GeoJsonFeature], &'a [WholePolygon], &'a [Arc<Heights>], &'a [Option<LineDistances>]),
    /// The features of an ancestor's layer that reach a cut tile, with their
    /// geometry there.
    Cut(Arc<CutLayer>),
    /// A base layer overlaid with sparse feature-transform edits.
    Transformed(Box<TileLayer<'a>>, Arc<TransformedFeatures>),
}

impl TileLayer<'_> {
    /// Wraps this layer with sparse feature-transform `edits`. Even when
    /// `edits` is empty on this tile, wrapping marks the layer as transformed
    /// so `whole_polygons()` is suppressed consistently across tile seams.
    #[must_use]
    pub(crate) fn with_edits(self, edits: Arc<TransformedFeatures>) -> Self {
        TileLayer::Transformed(Box::new(self), edits)
    }

    /// Whether this layer carries feature-transform edits.
    #[must_use]
    pub(crate) fn is_transformed(&self) -> bool {
        matches!(self, TileLayer::Transformed(..))
    }

    /// Whether feature `index` was modified or dropped by a feature transform.
    #[must_use]
    pub fn is_feature_edited(&self, index: usize) -> bool {
        matches!(self, TileLayer::Transformed(_, edits) if edits.get(index).is_some())
    }

    /// Whether the feature at `index` was dropped by a feature transform.
    #[inline]
    #[must_use]
    pub(crate) fn is_dropped(&self, index: usize) -> bool {
        match self {
            TileLayer::Transformed(_, edits) => edits.is_dropped(index),
            _ => false,
        }
    }

    /// The sparse edits overlaid on this layer, if any.
    #[must_use]
    pub(crate) fn edits(&self) -> Option<&Arc<TransformedFeatures>> {
        match self {
            TileLayer::Transformed(_, edits) => Some(edits),
            _ => None,
        }
    }

    /// Replacements inherit the source layer's reference even when the
    /// transform replaces every feature or returns only XY coordinates.
    pub(crate) fn height_mode(&self) -> Option<HeightMode> {
        match self {
            #[cfg(feature = "mvt")]
            Self::Mvt(..) => None,
            #[cfg(all(feature = "mlt", feature = "mlt-v2"))]
            Self::Mlt(layer, _) => layer.height_mode(),
            #[cfg(all(feature = "mlt", not(feature = "mlt-v2")))]
            Self::Mlt(..) => None,
            Self::Features(_, _, heights, _) => heights.first().map(|h| h.mode),
            Self::Cut(layer) => layer.height_mode(),
            Self::Transformed(inner, _) => inner.height_mode(),
        }
    }

    /// The layer's name; empty for features.
    #[must_use]
    pub(crate) fn name(&self) -> &str {
        match self {
            #[cfg(feature = "mvt")]
            TileLayer::Mvt(layer, _) => layer.name(),
            #[cfg(feature = "mlt")]
            TileLayer::Mlt(layer, _) => layer.name(),
            TileLayer::Features(..) => "",
            TileLayer::Cut(layer) => layer.name(),
            TileLayer::Transformed(inner, _) => inner.name(),
        }
    }

    /// The units across the tile of the layer as encoded; its features'
    /// geometry is in [`EXTENT`](mln_style::constants::EXTENT)'s.
    #[must_use]
    pub(crate) fn extent(&self) -> u32 {
        match self {
            #[cfg(feature = "mvt")]
            TileLayer::Mvt(layer, _) => layer.extent(),
            #[cfg(feature = "mlt")]
            TileLayer::Mlt(layer, _) => layer.extent(),
            TileLayer::Features(..) | TileLayer::Cut(_) => mln_style::constants::EXTENT as u32,
            TileLayer::Transformed(inner, _) => inner.extent(),
        }
    }

    /// The number of features.
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            #[cfg(feature = "mvt")]
            TileLayer::Mvt(layer, _) => layer.len(),
            #[cfg(feature = "mlt")]
            TileLayer::Mlt(layer, _) => layer.len(),
            TileLayer::Features(features, ..) => features.len(),
            TileLayer::Cut(layer) => layer.len(),
            TileLayer::Transformed(inner, _) => inner.len(),
        }
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// For a layer cut from an ancestor's, the ancestor's layer, which holds
    /// each feature whole. Forwarded for transformed layers so untouched
    /// features keep ancestor-based placement; callers check
    /// [`Self::is_feature_edited`] before using ancestor geometry.
    #[must_use]
    pub fn uncut(&self) -> Option<Uncut<'_>> {
        match self {
            TileLayer::Cut(layer) => Some(layer.uncut()),
            TileLayer::Transformed(inner, _) => inner.uncut(),
            #[cfg(feature = "mvt")]
            TileLayer::Mvt(..) => None,
            #[cfg(feature = "mlt")]
            TileLayer::Mlt(..) => None,
            TileLayer::Features(..) => None,
        }
    }

    /// The feature at `index`. Fails past the end, and for a feature that
    /// can't be decoded or whose properties are malformed, so that reading
    /// the feature's values can't fail.
    pub fn feature(&self, index: usize) -> Result<Feature<'_>, TileError> {
        match self {
            #[cfg(feature = "mvt")]
            TileLayer::Mvt(layer, id) => layer.feature(index).map(|feature| Feature::Mvt(feature, *id)),
            #[cfg(feature = "mlt")]
            TileLayer::Mlt(layer, id) => layer.feature(index).map(|feature| Feature::Mlt(feature, *id)),
            TileLayer::Features(features, whole, heights, distances) => match features.get(index) {
                Some(feature) => {
                    let heights = if let Some(first) = heights.first() {
                        let Some(h) = heights.get(index).filter(|h| h.mode == first.mode) else {
                            return Err(TileError::Geometry("inconsistent feature heights in tile layer".to_owned()));
                        };
                        Some(h)
                    } else {
                        None
                    };
                    let start = whole.partition_point(|whole| (whole.feature as usize) < index);
                    let whole = whole.get(start..).unwrap_or_default();
                    let end = whole.partition_point(|whole| whole.feature as usize == index);
                    Ok(Feature::Features(
                        feature,
                        whole.get(..end).unwrap_or_default(),
                        heights,
                        distances.get(index).and_then(Option::as_ref),
                    ))
                }
                None => Err(TileError::out_of_range(index, features.len())),
            },
            TileLayer::Cut(layer) => match layer.feature(index) {
                Some(feature) => Ok(Feature::Cut(feature)),
                None => Err(TileError::out_of_range(index, layer.len())),
            },
            TileLayer::Transformed(inner, edits) => {
                let base = inner.feature(index)?;
                Ok(Feature::Transformed(Box::new(base), edits.get(index)))
            }
        }
    }

    /// The features in groups whose members have the same geometry type and
    /// the same values under each of `keys` (or lack each alike), so that an
    /// expression reading only those of a feature gives every member the
    /// same result. `None` if the layer can't group them cheaply, or nearly
    /// every feature would be a group of its own.
    #[must_use]
    pub(crate) fn group_features(&self, keys: &[String]) -> Option<FeatureGroups> {
        match self {
            #[cfg(feature = "mvt")]
            TileLayer::Mvt(layer, _) => layer.group_features(keys),
            #[cfg(feature = "mlt")]
            TileLayer::Mlt(layer, _) => layer.group_features(keys),
            TileLayer::Cut(layer) => layer.group_features(keys),
            TileLayer::Features(..) | TileLayer::Transformed(..) => None,
        }
    }
}

/// `TileLayer::group_features`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FeatureGroups {
    /// Each group's first feature; groups are numbered in feature order.
    pub(crate) first: Vec<usize>,
    /// Start index in `members` for each group, plus `members.len()` at the
    /// end: group `g`'s features are `members[offsets[g]..offsets[g + 1]]`,
    /// in ascending feature order.
    pub(crate) offsets: Vec<u32>,
    pub(crate) members: Arc<[u32]>,
    /// Total feature count in the layer.
    pub(crate) len: usize,
}

impl FeatureGroups {
    /// Packs per-feature group assignments into CSR-style per-group member
    /// slices, preserving ascending feature order within each group.
    #[cfg(any(feature = "mvt", feature = "mlt", test))]
    pub(crate) fn from_assignments(of_feature: &[u32], first: Vec<usize>) -> Self {
        let group_count = first.len();
        let mut offsets = vec![0u32; group_count + 1];
        for &g in of_feature {
            offsets[g as usize + 1] += 1;
        }
        for g in 1..=group_count {
            offsets[g] += offsets[g - 1];
        }
        let mut members = vec![0u32; of_feature.len()];
        let mut stack_cursors = [0u32; 64];
        let mut heap_cursors;
        let cursors: &mut [u32] = if group_count <= stack_cursors.len() {
            stack_cursors[..group_count].copy_from_slice(&offsets[..group_count]);
            &mut stack_cursors[..group_count]
        } else {
            heap_cursors = offsets[..group_count].to_vec();
            &mut heap_cursors
        };
        for (i, &g) in of_feature.iter().enumerate() {
            let slot = &mut cursors[g as usize];
            members[*slot as usize] = i as u32;
            *slot += 1;
        }
        FeatureGroups { first, offsets, members: Arc::from(members), len: of_feature.len() }
    }
}

/// A feature of a [`TileLayer`]. Expressions and buckets read it as a
/// [`GeometryTileFeature`]. An MVT or MLT feature has the property whose
/// value is its id, if its source promotes one.
pub enum Feature<'a> {
    #[cfg(feature = "mvt")]
    Mvt(MvtFeature<'a>, Option<&'a str>),
    #[cfg(feature = "mlt")]
    Mlt(MltFeature<'a>, Option<&'a str>),
    /// A feature with its source's whole polygons, heights and line distances.
    Features(&'a GeoJsonFeature, &'a [WholePolygon], Option<&'a Arc<Heights>>, Option<&'a LineDistances>),
    /// A feature of a cut layer.
    Cut(CutFeature<'a>),
    /// A feature from a layer with active feature transforms, carrying an
    /// optional sparse edit. Suppresses `whole_polygons()` so an unedited
    /// neighbor tile cannot extrude a seam-crossing footprint back into a cut.
    Transformed(Box<Feature<'a>>, Option<&'a FeatureEdit>),
}

/// A feature's tile-coordinate geometry, either borrowed directly from flat or
/// edited storage or freshly decoded into an owned [`GeometryCollection`].
pub(crate) enum FeatureGeometry<'a> {
    Borrowed(mln_style::feature::GeometryRef<'a>),
    Owned(GeometryCollection),
}

impl FeatureGeometry<'_> {
    pub(crate) fn as_ref(&self) -> mln_style::feature::GeometryRef<'_> {
        match self {
            Self::Borrowed(geometry) => *geometry,
            Self::Owned(geometry) => mln_style::feature::GeometryRef::from(geometry),
        }
    }
}

impl Feature<'_> {
    /// Borrows a cut or edited feature's geometry without copying, or decodes
    /// an encoded feature's geometry on demand.
    pub(crate) fn geometry_view(&self) -> Result<FeatureGeometry<'_>, TileError> {
        Ok(match self {
            Feature::Cut(cut) => FeatureGeometry::Borrowed(cut.geometry_ref()),
            Feature::Transformed(inner, None) => inner.geometry_view()?,
            Feature::Transformed(_, Some(FeatureEdit::Dropped)) => {
                FeatureGeometry::Borrowed(mln_style::feature::GeometryRef::EMPTY)
            }
            Feature::Transformed(_, Some(FeatureEdit::Geometry { rings, .. })) => {
                FeatureGeometry::Borrowed(mln_style::feature::GeometryRef::from(rings))
            }
            _ => FeatureGeometry::Owned(self.geometry()?.into_owned()),
        })
    }

    /// The feature's lines or rings, decoded, or borrowed if it holds them
    /// decoded. Fails for a geometry that can't be decoded.
    pub fn geometry(&self) -> Result<Cow<'_, GeometryCollection>, TileError> {
        Ok(match self {
            #[cfg(feature = "mvt")]
            Feature::Mvt(feature, _) => Cow::Owned(feature.geometry()?),
            #[cfg(feature = "mlt")]
            Feature::Mlt(feature, _) => Cow::Owned(feature.geometry()?),
            Feature::Features(feature, _, heights, _) => {
                let mut geometry = to_geometry_collection(feature.geometry.as_ref());
                if let Some(heights) = heights {
                    geometry.set_heights(Arc::clone(heights)).map_err(|e| TileError::Geometry(e.to_string()))?;
                }
                Cow::Owned(geometry)
            }
            Feature::Cut(feature) => Cow::Owned(feature.geometry()),
            Feature::Transformed(inner, None) => inner.geometry()?,
            Feature::Transformed(_, Some(FeatureEdit::Dropped)) => Cow::Owned(GeometryCollection::default()),
            Feature::Transformed(_, Some(FeatureEdit::Geometry { rings, .. })) => Cow::Borrowed(rings),
        })
    }
}

impl GeometryTileFeature for Feature<'_> {
    fn feature_type(&self) -> FeatureType {
        match self {
            #[cfg(feature = "mvt")]
            Feature::Mvt(feature, _) => feature.feature_type(),
            #[cfg(feature = "mlt")]
            Feature::Mlt(feature, _) => feature.feature_type(),
            Feature::Features(feature, ..) => to_feature_type(feature.geometry.as_ref()),
            Feature::Cut(feature) => feature.feature_type(),
            Feature::Transformed(inner, None) => inner.feature_type(),
            Feature::Transformed(_, Some(FeatureEdit::Dropped)) => FeatureType::Unknown,
            Feature::Transformed(_, Some(FeatureEdit::Geometry { feature_type, .. })) => *feature_type,
        }
    }

    #[cfg_attr(mln_wasm_opt_speed, optimize(speed))]
    fn value_ref(&self, key: &str) -> Option<ValueRef<'_>> {
        match self {
            #[cfg(feature = "mvt")]
            Feature::Mvt(feature, _) => feature.value_ref(key),
            #[cfg(feature = "mlt")]
            Feature::Mlt(feature, _) => feature.value_ref(key),
            Feature::Features(feature, ..) => feature.properties.get(key).map(ValueRef::from),
            Feature::Cut(feature) => feature.value_ref(key),
            Feature::Transformed(inner, _) => inner.value_ref(key),
        }
    }

    fn properties(&self) -> Cow<'_, PropertyMap> {
        match self {
            #[cfg(feature = "mvt")]
            Feature::Mvt(feature, _) => Cow::Owned(feature.properties()),
            #[cfg(feature = "mlt")]
            Feature::Mlt(feature, _) => Cow::Owned(feature.properties()),
            Feature::Features(feature, ..) => Cow::Borrowed(&feature.properties),
            Feature::Cut(feature) => feature.properties(),
            Feature::Transformed(inner, _) => inner.properties(),
        }
    }

    fn id(&self) -> Identifier {
        match self {
            #[cfg(feature = "mvt")]
            Feature::Mvt(_, Some(property)) => Identifier::promoted(self.value(property).as_ref()),
            #[cfg(feature = "mlt")]
            Feature::Mlt(_, Some(property)) => Identifier::promoted(self.value(property).as_ref()),
            #[cfg(feature = "mvt")]
            Feature::Mvt(feature, None) => feature.id(),
            #[cfg(feature = "mlt")]
            Feature::Mlt(feature, None) => feature.id(),
            Feature::Features(feature, ..) => feature.id.clone(),
            Feature::Cut(feature) => feature.id(),
            Feature::Transformed(inner, _) => inner.id(),
        }
    }

    fn geometries(&self) -> Result<Cow<'_, GeometryCollection>, mln_style::error::Error> {
        Ok(self.geometry()?)
    }

    fn line_distances(&self) -> Option<LineDistances> {
        match self {
            Feature::Features(_, _, _, distances) => distances.copied(),
            Feature::Transformed(inner, None) => inner.line_distances(),
            _ => None,
        }
    }

    fn whole_polygons(&self) -> Option<Cow<'_, GeometryCollection>> {
        match self {
            #[cfg(feature = "mvt")]
            Feature::Mvt(..) => None,
            #[cfg(feature = "mlt")]
            Feature::Mlt(..) => None,
            Feature::Transformed(..) => None,
            Feature::Features(feature, whole, ..) => with_whole_polygons(feature, whole).map(Cow::Owned),
            Feature::Cut(feature) => feature.whole_polygons().map(Cow::Owned),
        }
    }
}

/// The geometry of `feature` with each of `whole`, the polygons that its
/// tile holds whole beside its part of them, in place of that part; `None`
/// if there are none.
fn with_whole_polygons(feature: &GeoJsonFeature, whole: &[WholePolygon]) -> Option<GeometryCollection> {
    let parts = match feature.geometry.as_ref()? {
        Geometry::Polygon(polygon) => std::slice::from_ref(polygon),
        Geometry::MultiPolygon(polygons) => &polygons.0[..],
        _ => return None,
    };
    if whole.is_empty() {
        return None;
    }
    let polygon = |(index, part): (usize, &Polygon<i16>)| {
        let whole = whole.iter().find(|whole| whole.part as usize == index);
        whole.map_or(part, |whole| &whole.polygon).clone()
    };
    let polygons = geo_types::MultiPolygon(parts.iter().enumerate().map(polygon).collect());
    Some(to_geometry_collection(Some(&polygons.into())))
}

impl Wire for TileData {
    fn write(&self, w: &mut Writer<'_>) {
        match self {
            #[cfg(feature = "mvt")]
            TileData::Mvt(tile) => {
                w.push(0);
                tile.promote_id().cloned().write(w);
                payload::shared_bytes::write(tile.bytes(), w);
            }
            #[cfg(feature = "mlt")]
            TileData::Mlt(tile) => {
                w.push(1);
                tile.promote_id().cloned().write(w);
                payload::shared_bytes::write(tile.bytes(), w);
            }
            TileData::Features(features) => {
                w.push(2);
                features.write(w);
            }
            TileData::Parts(parts) => {
                w.push(4);
                parts.features.write(w);
                parts.whole_polygons.write(w);
                parts.heights.write(w);
                parts.line_distances.write(w);
            }
            TileData::Cut(data) => {
                w.push(3);
                data.write(w);
            }
        }
    }

    fn read(r: &mut Reader<'_>) -> Option<Self> {
        Some(match r.byte()? {
            #[cfg(feature = "mvt")]
            0 => {
                let promote_id = Option::read(r)?;
                TileData::Mvt(MvtTile::with_promote_id(payload::shared_bytes::read(r)?, promote_id))
            }
            #[cfg(feature = "mlt")]
            1 => {
                let promote_id = Option::read(r)?;
                TileData::Mlt(MltTile::with_promote_id(payload::shared_bytes::read(r)?, promote_id))
            }
            2 => TileData::Features(Arc::new(Vec::read(r)?)),
            3 => TileData::Cut(Arc::new(CutData::read(r)?)),
            4 => {
                let features = Arc::new(Vec::read(r)?);
                let whole_polygons = Vec::read(r)?;
                let heights = Vec::read(r)?;
                if !heights.is_empty() && heights.len() != features.len() {
                    return r.fail("invalid GeoJSON height count");
                }
                let line_distances = Vec::read(r)?;
                if line_distances.len() > features.len() {
                    return r.fail("invalid GeoJSON line distance count");
                }
                TileData::Parts(Arc::new(FeatureParts { features, whole_polygons, heights, line_distances }))
            }
            _ => return r.fail_tag(),
        })
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use mln_style::feature::Value;
    use mln_style::geometry::Point;

    use super::*;

    fn fixture(name: &str) -> Arc<Vec<u8>> {
        let path = Path::new(&std::env::var_os("CARGO_MANIFEST_DIR").unwrap())
            .join("testdata/test/fixtures/map/issue12432")
            .join(name);
        Arc::new(std::fs::read(path).unwrap())
    }

    fn features() -> Arc<Vec<GeoJsonFeature>> {
        let point = GeoJsonFeature {
            geometry: Some(geo_types::Point::new(1, 2).into()),
            properties: Arc::new(PropertyMap::from([("k".to_owned(), Value::Bool(true))])),
            id: Identifier::Uint(7),
        };
        Arc::new(vec![point, GeoJsonFeature::default()])
    }

    #[test]
    fn features_are_one_layer_under_every_name() {
        let data = TileData::Features(features());
        assert!(data.has_layer("any").unwrap());
        let layer = data.layer("any").unwrap().unwrap();
        assert_eq!((layer.name(), layer.len()), ("", 2));
        assert!(matches!(layer.feature(2), Err(TileError::OutOfRange(_))));
        assert_eq!(layer.group_features(&["k".to_owned()]), None);

        let point = layer.feature(0).unwrap();
        assert_eq!(point.feature_type(), FeatureType::Point);
        assert_eq!(point.id(), Identifier::Uint(7));
        assert_eq!(point.value("k"), Some(Value::Bool(true)));
        assert!(matches!(point.properties(), Cow::Borrowed(properties) if properties.len() == 1));
        assert_eq!(**point.geometry().unwrap(), [vec![Point::new(1, 2)]]);
        // A feature without geometry has none.
        let empty = layer.feature(1).unwrap();
        assert!(empty.geometry().unwrap().is_empty());
        assert_eq!(empty.value("k"), None);
    }

    fn triangle(size: i16) -> Polygon<i16> {
        Polygon::new(vec![(0, 0), (size, 0), (0, size), (0, 0)].into(), Vec::new())
    }

    /// A point, and two triangles of one feature, the second of them the
    /// tile's part of a larger one that the tile holds too.
    fn parts() -> FeatureParts {
        let triangles = GeoJsonFeature {
            geometry: Some(geo_types::MultiPolygon(vec![triangle(100), triangle(8400)]).into()),
            ..GeoJsonFeature::default()
        };
        let mut features = Vec::clone(&features());
        features.push(triangles);
        let whole = WholePolygon { feature: 2, part: 1, polygon: triangle(9000) };
        let heights = [vec![3.], vec![], vec![1., 2., 3., 1., 4., 5., 6., 4.]]
            .into_iter()
            .map(|meters| Arc::new(Heights { mode: HeightMode::Ground, meters }))
            .collect();
        FeatureParts { features: Arc::new(features), whole_polygons: vec![whole], heights, ..Default::default() }
    }

    #[test]
    fn a_feature_has_whole_the_polygons_that_its_tile_holds_so() {
        let data = TileData::Parts(Arc::new(parts()));
        let layer = data.layer("any").unwrap().unwrap();
        assert_eq!(layer.len(), 3);
        assert!(layer.feature(0).unwrap().whole_polygons().is_none());
        let triangles = layer.feature(2).unwrap();
        let ring = |size| vec![Point::new(0, 0), Point::new(size, 0), Point::new(0, size), Point::new(0, 0)];
        assert_eq!(**triangles.geometry().unwrap(), [ring(100), ring(8400)]);
        assert_eq!(triangles.geometry().unwrap().heights().unwrap().meters, [1., 2., 3., 1., 4., 5., 6., 4.]);
        assert_eq!(**triangles.whole_polygons().unwrap(), [ring(100), ring(9000)]);

        // Features alone are as their source gave them.
        let data = TileData::Features(features());
        assert!(data.layer("any").unwrap().unwrap().feature(1).unwrap().whole_polygons().is_none());
    }

    /// Outside a codec with tables, data is written as what it is made from.
    #[test]
    fn data_crosses_as_what_it_is_made_from() {
        let round_trip =
            |data: &TileData| -> TileData { mln_wire::from_slice(&mln_wire::to_vec(data).unwrap()).unwrap() };
        #[cfg(any(feature = "mvt", feature = "mlt"))]
        let promote_id = Some(Arc::new(PromoteId::Property("disputed".to_owned())));

        #[cfg(feature = "mvt")]
        {
            let mvt = fixture("0-0-0.mvt");
            let TileData::Mvt(tile) = round_trip(&TileData::Mvt(MvtTile::new(Arc::clone(&mvt)))) else {
                panic!("not MVT");
            };
            assert_eq!(tile.bytes(), &mvt);
            let promoted = TileData::Mvt(MvtTile::with_promote_id(Arc::clone(&mvt), promote_id.clone()));
            let TileData::Mvt(tile) = round_trip(&promoted) else { panic!("not MVT") };
            assert_eq!(tile.promote_id(), promote_id.as_ref());
        }

        #[cfg(feature = "mlt")]
        {
            let mlt = fixture("0-0-0-fastpfor.mlt");
            let TileData::Mlt(tile) = round_trip(&TileData::Mlt(MltTile::new(Arc::clone(&mlt)))) else {
                panic!("not MLT");
            };
            assert_eq!(tile.bytes(), &mlt);
            assert!(tile.layer("admin").is_some());
            let promoted = TileData::Mlt(MltTile::with_promote_id(Arc::clone(&mlt), promote_id.clone()));
            let TileData::Mlt(tile) = round_trip(&promoted) else { panic!("not MLT") };
            assert_eq!(tile.promote_id(), promote_id.as_ref());
        }

        let TileData::Features(read) = round_trip(&TileData::Features(features())) else { panic!("not features") };
        assert_eq!(read, features());

        let parts = Arc::new(parts());
        let TileData::Parts(read) = round_trip(&TileData::Parts(Arc::clone(&parts))) else { panic!("not parts") };
        assert_eq!(read, parts);
    }

    /// A promoted property's value is the feature's id, in the layers that
    /// `promoteId` names; the features of the others keep their ids.
    #[test]
    fn features_take_their_promoted_ids() {
        let id = |data: &TileData, layer: &str| data.layer(layer).unwrap().unwrap().feature(0).unwrap().id();
        let promote_id = Some(Arc::new(PromoteId::ByLayer([("admin".to_owned(), "admin_level".to_owned())].into())));
        let mut cases = Vec::new();
        #[cfg(feature = "mlt")]
        {
            let mlt = fixture("0-0-0-fastpfor.mlt");
            cases.push((
                TileData::Mlt(MltTile::with_promote_id(Arc::clone(&mlt), promote_id.clone())),
                TileData::Mlt(MltTile::new(mlt)),
            ));
        }
        #[cfg(feature = "mvt")]
        {
            let mvt = fixture("0-0-0.mvt");
            cases.push((
                TileData::Mvt(MvtTile::with_promote_id(Arc::clone(&mvt), promote_id)),
                TileData::Mvt(MvtTile::new(mvt)),
            ));
        }
        for (data, plain) in cases {
            let admin = data.layer("admin").unwrap().unwrap();
            let level = admin.feature(0).unwrap().value("admin_level").expect("an admin level");
            assert_eq!(id(&data, "admin"), Identifier::promoted(Some(&level)));
            assert_ne!(id(&data, "admin"), id(&plain, "admin"));
            assert_eq!(id(&data, "water"), id(&plain, "water"));
        }
    }
}
