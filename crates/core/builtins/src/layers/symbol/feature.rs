// A symbol layout waits for glyphs and images across worker messages.
// Keep the geometry that line merging changes and the source index that
// lets expressions read the original feature again when resources arrive.

use std::borrow::Cow;
use std::sync::Arc;

use mln_engine::text::TaggedString;
use mln_engine::tile::cut::AncestorFeature;
use mln_style::feature::{GeometryCollection, GeometryTileFeature, Identifier, PropertyMap, ValueRef};
use mln_style::geometry::FeatureType;

/// A line outside the tile can extend a label inside it. Expressions see
/// its attributes but no geometry in this tile's coordinate system.
pub(super) struct JoiningLine<'a>(pub(super) AncestorFeature<'a>);

impl GeometryTileFeature for JoiningLine<'_> {
    fn feature_type(&self) -> FeatureType {
        self.0.feature_type()
    }

    fn value_ref(&self, key: &str) -> Option<ValueRef<'_>> {
        self.0.value_ref(key)
    }

    fn properties(&self) -> Cow<'_, PropertyMap> {
        self.0.properties()
    }

    fn id(&self) -> Identifier {
        self.0.id()
    }
}

/// What laying out a label that font faces shape vertically takes.
#[derive(Clone, Debug)]
pub(crate) enum VerticalText {
    /// Before font faces shape it: which of its characters stand upright.
    Upright(Vec<bool>),
    /// Once they did: the label laid out vertically, its font sections split
    /// into runs that stand upright, shaped top to bottom, and runs that
    /// don't.
    Shaped(TaggedString),
}

#[derive(Clone, Debug)]
pub(crate) struct SymbolIcon {
    pub(crate) id: String,
    /// Size one zoom above the tile, used for layout and collision boxes.
    pub(crate) size: f32,
    /// Maximum physical scale over the tile's zoom interval for raster demand.
    pub(crate) scale: f32,
}

#[derive(Clone, Debug)]
pub(crate) struct SymbolFeature {
    feature_type: FeatureType,
    /// The geometry to lay out, which `merge_lines` merges, or `None` when
    /// geometry is decoded on demand during bucket building.
    geometry: Option<GeometryCollection>,
    /// Text sizes at the tile zoom and one zoom higher, shared by color
    /// glyph selection and label shaping.
    pub(crate) text_sizes: [f32; 2],
    pub(crate) text_language: Option<Arc<str>>,
    pub(crate) formatted_text: Option<TaggedString>,
    /// What laying out `formatted_text` vertically takes, for a label that
    /// font faces shape and that may be laid out vertically.
    pub(crate) vertical_text: Option<Box<VerticalText>>,
    pub(crate) icon: Option<SymbolIcon>,
    pub(crate) sort_key: f32,
    pub(crate) index: usize,
    /// Whether [`Self::geometry`] is in an overzoomed ancestor tile's units
    /// (from [`Uncut`](mln_engine::tile::Uncut)) rather than this tile's units.
    pub(crate) in_ancestor_units: bool,
}

impl SymbolFeature {
    /// A layout feature of `feature_type`, whose geometry is `geometry`.
    pub(crate) fn new(feature_type: FeatureType, geometry: GeometryCollection) -> Self {
        SymbolFeature {
            feature_type,
            geometry: Some(geometry),
            text_sizes: [0.0; 2],
            text_language: None,
            formatted_text: None,
            vertical_text: None,
            icon: None,
            sort_key: 0.0,
            index: 0,
            in_ancestor_units: false,
        }
    }

    /// A layout feature whose geometry stays in the source layer until bucket
    /// building decodes it.
    pub(crate) fn deferred(feature_type: FeatureType) -> Self {
        SymbolFeature {
            feature_type,
            geometry: None,
            text_sizes: [0.0; 2],
            text_language: None,
            formatted_text: None,
            vertical_text: None,
            icon: None,
            sort_key: 0.0,
            index: 0,
            in_ancestor_units: false,
        }
    }

    pub(crate) fn feature_type(&self) -> FeatureType {
        self.feature_type
    }

    /// The stored geometry, if materialized during layout (`Line` or uncut
    /// ancestor features).
    pub(crate) fn geometry(&self) -> Option<&GeometryCollection> {
        self.geometry.as_ref()
    }

    /// The stored geometry, to change (initializing an empty one if absent).
    pub(crate) fn geometry_mut(&mut self) -> &mut GeometryCollection {
        self.geometry.get_or_insert_with(GeometryCollection::new)
    }
}
