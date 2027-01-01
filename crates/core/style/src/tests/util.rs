//! Helpers for the crate's tests: features, layers and fixtures.

use std::borrow::Cow;
use std::sync::{Arc, LazyLock};

/// The time the tests' transitions start at: a fixed instant, which each
/// test moves on from by hand.
pub(crate) fn start() -> crate::time::Instant {
    static START: LazyLock<crate::time::Instant> = LazyLock::new(crate::time::Instant::now);
    *START
}

/// Reads the file at `relative` in the package's testdata/.
pub(crate) fn read_file(relative: &str) -> String {
    let path = std::path::Path::new(&std::env::var_os("CARGO_MANIFEST_DIR").unwrap()).join("testdata").join(relative);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

pub(crate) fn parse_json(json: &str) -> mln_wire::json::Value {
    mln_wire::json::parse_str(json).expect("test JSON must parse")
}

pub(crate) struct StubGeometryTileFeature {
    pub(crate) properties: crate::feature::PropertyMap,
    pub(crate) id: crate::feature::Identifier,
    pub(crate) kind: crate::geometry::FeatureType,
    pub(crate) geometry: crate::feature::GeometryCollection,
}

impl StubGeometryTileFeature {
    pub(crate) fn new(properties: crate::feature::PropertyMap) -> Self {
        StubGeometryTileFeature {
            properties,
            id: crate::feature::Identifier::Null,
            kind: crate::geometry::FeatureType::Point,
            geometry: crate::feature::GeometryCollection::default(),
        }
    }

    /// A feature with an id, a type and properties, and no geometry.
    pub(crate) fn with_id_type(
        id: crate::feature::Identifier,
        kind: crate::geometry::FeatureType,
        properties: crate::feature::PropertyMap,
    ) -> Self {
        StubGeometryTileFeature { properties, id, kind, geometry: crate::feature::GeometryCollection::default() }
    }
}

impl crate::feature::GeometryTileFeature for StubGeometryTileFeature {
    fn feature_type(&self) -> crate::geometry::FeatureType {
        self.kind
    }

    fn value_ref(&self, key: &str) -> Option<crate::feature::ValueRef<'_>> {
        self.properties.get(key).map(crate::feature::ValueRef::from)
    }

    fn properties(&self) -> Cow<'_, crate::feature::PropertyMap> {
        Cow::Borrowed(&self.properties)
    }

    fn id(&self) -> crate::feature::Identifier {
        self.id.clone()
    }

    fn geometries(&self) -> Result<Cow<'_, crate::feature::GeometryCollection>, crate::error::Error> {
        Ok(Cow::Borrowed(&self.geometry))
    }
}

pub(crate) fn property_map(entries: &[(&str, crate::feature::Value)]) -> crate::feature::PropertyMap {
    entries.iter().map(|(k, v)| ((*k).to_owned(), v.clone())).collect()
}

/// A layer of the built-in type `kind`.
pub(crate) fn new_layer(kind: &str, id: &str, source: &str) -> crate::layer::Layer {
    crate::layer::Layer::new(&crate::StyleRegistry::with_builtins(), kind, id, source).unwrap()
}

/// The style data of `layer`, a `T` layer.
pub(crate) fn style_of<T: crate::layer::StyleLayerType>(layer: &crate::layer::Layer) -> &crate::layer::LayerStyle<T> {
    crate::layer::LayerStyle::recover_ref(&**layer.style()).unwrap()
}

impl crate::Style {
    /// Replaces the style with the one `json` describes, as a map's loader
    /// does; a document that doesn't parse leaves the style as it was.
    pub(crate) fn load_json(&mut self, json: &str) {
        if let Ok(parsed) = Self::from_json(&Arc::clone(self.registry()), json) {
            *self = parsed;
        }
    }
}

impl crate::Style {
    /// Records the source that `json` describes, as the map does when it
    /// adds one.
    pub(crate) fn add_source_json(&mut self, id: &str, json: &str) {
        let value: mln_wire::json::Value = mln_wire::json::parse_str(json).expect("JSON");
        let mut error = crate::conversion::Error::default();
        let registry = Arc::clone(self.registry());
        let source =
            crate::source::convert_source(&crate::conversion::Convertible::from(&value), &mut error, id, &registry)
                .expect("a source");
        let _ = self.apply(crate::style::edit::Edit::AddSource(source));
    }
}
