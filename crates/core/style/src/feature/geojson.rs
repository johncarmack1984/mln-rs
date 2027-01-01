//! Zero-serde GeoJSON (RFC 7946) parsing and serialization directly over
//! [`Convertible`], [`mln_wire::json::Value`], [`Feature`], and `geo_types`.

use geo_types::{
    Coord, Geometry, GeometryCollection, LineString, MultiLineString, MultiPoint, MultiPolygon, Point, Polygon,
};
use mln_wire::json::{Object as JsonObject, Value as Json};

use super::{Feature, Identifier, PropertyMap, Value};
use crate::conversion::{Convertible, value_to_json};

/// Why a GeoJSON value or text failed to parse.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    #[error("not valid JSON: {0}")]
    Json(String),
    #[error("position has {0} coordinate(s); at least 2 are required")]
    PositionTooShort(usize),
    #[error("{0}")]
    Invalid(String),
}

impl Error {
    /// Whether this error came from invalid GeoJSON structure rather than
    /// malformed JSON syntax.
    #[must_use]
    pub const fn is_data(&self) -> bool {
        !matches!(self, Self::Json(_))
    }
}

/// A parsed GeoJSON document: a bare geometry, a single feature, or a feature
/// collection.
///
/// Geometries are stored in 2D (`geo_types::Geometry<f64>`). When positions
/// include a third coordinate (altitude in meters), per-position heights are
/// preserved in `heights` (including polygon ring closures) so 3D GeoJSON line
/// layers work without keeping raw coordinate arrays around.
#[derive(Clone, Debug, PartialEq)]
pub enum GeoJson {
    Geometry { geometry: Geometry<f64>, heights: Option<Vec<f32>> },
    Feature { feature: Feature<f64>, heights: Option<Vec<f32>> },
    FeatureCollection { features: Vec<(Feature<f64>, Option<Vec<f32>>)> },
}

impl std::str::FromStr for GeoJson {
    type Err = Error;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        parse_str(s)
    }
}

impl GeoJson {
    /// An empty `FeatureCollection`.
    #[must_use]
    pub const fn empty_collection() -> Self {
        Self::FeatureCollection { features: Vec::new() }
    }

    /// Wraps a bare 2D geometry.
    #[must_use]
    pub const fn from_geometry(geometry: Geometry<f64>) -> Self {
        Self::Geometry { geometry, heights: None }
    }

    /// Wraps a single 2D feature.
    #[must_use]
    pub const fn from_feature(feature: Feature<f64>) -> Self {
        Self::Feature { feature, heights: None }
    }

    /// Wraps a list of 2D features as a `FeatureCollection`.
    #[must_use]
    pub fn from_features(features: Vec<Feature<f64>>) -> Self {
        Self::FeatureCollection { features: features.into_iter().map(|f| (f, None)).collect() }
    }

    #[must_use]
    pub const fn is_feature_collection(&self) -> bool {
        matches!(self, Self::FeatureCollection { .. })
    }

    #[must_use]
    pub fn feature_count(&self) -> usize {
        match self {
            Self::FeatureCollection { features } => features.len(),
            Self::Geometry { .. } | Self::Feature { .. } => 1,
        }
    }

    /// Visits every geometry in this document.
    pub fn for_each_geometry<'a>(&'a self, mut visit: impl FnMut(&'a Geometry<f64>)) {
        match self {
            Self::Geometry { geometry, .. } => visit(geometry),
            Self::Feature { feature, .. } => {
                if let Some(g) = &feature.geometry {
                    visit(g);
                }
            }
            Self::FeatureCollection { features } => {
                for (feature, _) in features {
                    if let Some(g) = &feature.geometry {
                        visit(g);
                    }
                }
            }
        }
    }

    /// Consumes this document and returns its features (a bare geometry becomes
    /// one feature with empty properties and null id).
    #[must_use]
    pub fn into_features(self) -> Vec<Feature<f64>> {
        match self {
            Self::Geometry { geometry, .. } => {
                vec![Feature { geometry: Some(geometry), ..Feature::default() }]
            }
            Self::Feature { feature, .. } => vec![feature],
            Self::FeatureCollection { features } => features.into_iter().map(|(f, _)| f).collect(),
        }
    }

    /// Visits features in input order, supplying per-position heights (zeros
    /// where Z was absent) when `with_heights` is `true`.
    pub(crate) fn for_each_feature(self, with_heights: bool, mut visit: impl FnMut(Feature<f64>, Vec<f32>)) {
        let mut emit = |feature: Feature<f64>, heights: Option<Vec<f32>>| {
            let meters = if with_heights {
                heights.unwrap_or_else(|| {
                    let count = feature.geometry.as_ref().map_or(0, geometry_position_count);
                    vec![0.0; count]
                })
            } else {
                Vec::new()
            };
            visit(feature, meters);
        };
        match self {
            Self::Geometry { geometry, heights } => {
                emit(Feature { geometry: Some(geometry), ..Feature::default() }, heights);
            }
            Self::Feature { feature, heights } => emit(feature, heights),
            Self::FeatureCollection { features } => {
                for (feature, heights) in features {
                    emit(feature, heights);
                }
            }
        }
    }
}

/// Parses GeoJSON from UTF-8 text, `mln_wire` JSON bytes, or a parsed
/// [`mln_wire::json::Value`].
pub fn parse<'a>(input: impl Into<mln_wire::json::JsonSlice<'a>>) -> Result<GeoJson, Error> {
    match input.into() {
        mln_wire::json::JsonSlice::Text(text) => parse_str(text),
        mln_wire::json::JsonSlice::Wire(bytes) => {
            let doc = mln_wire::json::parse_wire(bytes).map_err(|e| Error::Json(e.to_string()))?;
            from_convertible(&Convertible::from(&doc))
        }
        mln_wire::json::JsonSlice::Value(value) => from_convertible(&Convertible::from(value)),
    }
}

/// Parses GeoJSON from UTF-8 text.
pub fn parse_str(json: &str) -> Result<GeoJson, Error> {
    #[cfg(not(target_family = "wasm"))]
    {
        match super::geojson_stream::parse_str_streaming(json) {
            Ok(doc) => Ok(doc),
            Err(super::geojson_stream::StreamError::Error(err @ Error::Json(_))) => Err(err),
            // Fall back to DOM conversion on duplicate keys or semantic errors
            // so last-key-wins semantics (e.g. an invalid earlier member
            // overwritten by a valid duplicate key) match `from_convertible`
            // identically without adding overhead to the valid fast path.
            Err(super::geojson_stream::StreamError::Fallback | super::geojson_stream::StreamError::Error(_)) => {
                let doc = mln_wire::json::parse_borrowed(json).map_err(|e| Error::Json(e.to_string()))?;
                from_convertible(&Convertible::from(&doc))
            }
        }
    }
    #[cfg(target_family = "wasm")]
    {
        let doc = mln_wire::json::parse_str(json).map_err(|e| Error::Json(e.to_string()))?;
        from_convertible(&Convertible::from(&doc))
    }
}

/// Parses GeoJSON from UTF-8 JSON bytes.
pub fn parse_bytes(bytes: &[u8]) -> Result<GeoJson, Error> {
    #[cfg(not(target_family = "wasm"))]
    {
        let text = std::str::from_utf8(bytes).map_err(|e| Error::Json(format!("invalid UTF-8: {e}")))?;
        parse_str(text)
    }
    #[cfg(target_family = "wasm")]
    {
        let doc = mln_wire::json::parse_bytes(bytes).map_err(|e| Error::Json(e.to_string()))?;
        from_convertible(&Convertible::from(&doc))
    }
}

/// Parses a GeoJSON document (`FeatureCollection`, `Feature`, or `Geometry`)
/// from any [`Convertible`].
pub fn from_convertible(value: &Convertible<'_>) -> Result<GeoJson, Error> {
    if !value.is_object() {
        return Err(Error::Invalid("GeoJSON value must be an object".to_owned()));
    }
    let Some(kind) = value.object_member("type").and_then(|v| v.as_str().map(str::to_owned)) else {
        return Err(Error::Invalid("GeoJSON object must have a string `type` member".to_owned()));
    };
    match kind.as_str() {
        "FeatureCollection" => {
            let Some(arr) = value.object_member("features").filter(Convertible::is_array) else {
                return Err(Error::Invalid("FeatureCollection must have a `features` array".to_owned()));
            };
            let len = arr.array_length();
            let mut features = Vec::with_capacity(len);
            for i in 0..len {
                let item = arr.array_member(i);
                features.push(parse_feature_with_heights(&item)?);
            }
            Ok(GeoJson::FeatureCollection { features })
        }
        "Feature" => {
            let (feature, heights) = parse_feature_with_heights(value)?;
            Ok(GeoJson::Feature { feature, heights })
        }
        _ => {
            let (geometry, heights) = parse_geometry_with_heights(value, &kind)?;
            Ok(GeoJson::Geometry { geometry, heights })
        }
    }
}

/// Parses one GeoJSON `Geometry` object from `value`.
pub fn parse_geometry(value: &Convertible<'_>) -> Result<Geometry<f64>, Error> {
    if !value.is_object() {
        return Err(Error::Invalid("GeoJSON geometry must be an object".to_owned()));
    }
    let Some(kind) = value.object_member("type").and_then(|v| v.as_str().map(str::to_owned)) else {
        return Err(Error::Invalid("GeoJSON geometry must have a string `type` member".to_owned()));
    };
    parse_geometry_with_heights(value, &kind).map(|(g, _)| g)
}

/// Parses one GeoJSON `Feature` object from `value`.
pub fn parse_feature(value: &Convertible<'_>) -> Result<Feature<f64>, Error> {
    parse_feature_with_heights(value).map(|(f, _)| f)
}

fn parse_feature_with_heights(value: &Convertible<'_>) -> Result<(Feature<f64>, Option<Vec<f32>>), Error> {
    if !value.is_object() {
        return Err(Error::Invalid("GeoJSON Feature must be an object".to_owned()));
    }
    if value.object_member("type").and_then(|v| v.as_str().map(|s| s == "Feature")) != Some(true) {
        return Err(Error::Invalid("GeoJSON Feature must have `type` equal to \"Feature\"".to_owned()));
    }
    let (geometry, heights) = match value.object_member("geometry") {
        None => (None, None),
        Some(g) if g.is_undefined() => (None, None),
        Some(g) => {
            if !g.is_object() {
                return Err(Error::Invalid("GeoJSON Feature `geometry` must be an object or null".to_owned()));
            }
            let Some(kind) = g.object_member("type").and_then(|v| v.as_str().map(str::to_owned)) else {
                return Err(Error::Invalid("GeoJSON geometry must have a string `type` member".to_owned()));
            };
            let (geom, h) = parse_geometry_with_heights(&g, &kind)?;
            (Some(geom), h)
        }
    };

    let properties = match value.object_member("properties") {
        None => PropertyMap::new(),
        Some(p) if p.is_undefined() => PropertyMap::new(),
        Some(p) if p.is_object() => match p.to_owned_value() {
            Value::Object(map) => map,
            _ => PropertyMap::new(),
        },
        Some(_) => {
            return Err(Error::Invalid("GeoJSON Feature `properties` must be an object or null".to_owned()));
        }
    };

    let id = match value.object_member("id") {
        None => Identifier::Null,
        Some(id) if id.is_undefined() => Identifier::Null,
        Some(id) => match id.to_value() {
            Some(Value::String(s)) => Identifier::String(s),
            Some(Value::Uint(u)) => Identifier::Uint(u),
            Some(Value::Int(i)) => Identifier::Int(i),
            Some(Value::Double(d)) => Identifier::Double(d),
            Some(Value::Null) => Identifier::Null,
            _ => return Err(Error::Invalid("GeoJSON Feature `id` must be a string or number".to_owned())),
        },
    };

    Ok((Feature { geometry, properties, id }, heights))
}

/// Tracks optional per-position Z heights lazily: allocates nothing until a
/// position with a third coordinate is encountered, then backfills earlier
/// positions with `0.0`.
#[derive(Default)]
pub(super) struct HeightCollector {
    seen: usize,
    heights: Option<Vec<f32>>,
}

impl HeightCollector {
    pub(super) fn push(&mut self, z: Option<f32>) {
        match (&mut self.heights, z) {
            (Some(vec), z) => {
                let z = z.unwrap_or(0.0);
                vec.push(if z.is_finite() { z } else { 0.0 });
            }
            (None, Some(z)) => {
                let mut vec = vec![0.0; self.seen + 1];
                vec[self.seen] = if z.is_finite() { z } else { 0.0 };
                self.heights = Some(vec);
            }
            (None, None) => {}
        }
        self.seen += 1;
    }

    pub(super) fn finish(self) -> Option<Vec<f32>> {
        self.heights
    }
}

fn parse_geometry_with_heights(
    value: &Convertible<'_>,
    kind: &str,
) -> Result<(Geometry<f64>, Option<Vec<f32>>), Error> {
    let mut heights = HeightCollector::default();
    let geometry = parse_geometry_inner(value, kind, &mut heights)?;
    Ok((geometry, heights.finish()))
}

fn parse_geometry_inner(
    value: &Convertible<'_>,
    kind: &str,
    heights: &mut HeightCollector,
) -> Result<Geometry<f64>, Error> {
    if kind == "GeometryCollection" {
        let Some(arr) = value.object_member("geometries").filter(Convertible::is_array) else {
            return Err(Error::Invalid("GeometryCollection must have a `geometries` array".to_owned()));
        };
        let len = arr.array_length();
        let mut geometries = Vec::with_capacity(len);
        for i in 0..len {
            let item = arr.array_member(i);
            if !item.is_object() {
                return Err(Error::Invalid("GeometryCollection member must be a geometry object".to_owned()));
            }
            let Some(sub_kind) = item.object_member("type").and_then(|v| v.as_str().map(str::to_owned)) else {
                return Err(Error::Invalid("GeoJSON geometry must have a string `type` member".to_owned()));
            };
            geometries.push(parse_geometry_inner(&item, &sub_kind, heights)?);
        }
        return Ok(Geometry::GeometryCollection(GeometryCollection::new_from(geometries)));
    }

    let Some(coords) = value.object_member("coordinates").filter(Convertible::is_array) else {
        return Err(Error::Invalid(format!("GeoJSON `{kind}` must have a `coordinates` array")));
    };

    match kind {
        "Point" => {
            let (coord, z) = parse_position(&coords)?;
            heights.push(z);
            Ok(Geometry::Point(Point(coord)))
        }
        "MultiPoint" => {
            let coords = parse_positions(&coords, heights)?;
            Ok(Geometry::MultiPoint(MultiPoint(coords.into_iter().map(Point).collect())))
        }
        "LineString" => {
            let coords = parse_positions(&coords, heights)?;
            Ok(Geometry::LineString(LineString::new(coords)))
        }
        "MultiLineString" => {
            let len = coords.array_length();
            let mut lines = Vec::with_capacity(len);
            for i in 0..len {
                let line = coords.array_member(i);
                if !line.is_array() {
                    return Err(Error::Invalid("MultiLineString coordinates must be arrays of positions".to_owned()));
                }
                lines.push(LineString::new(parse_positions(&line, heights)?));
            }
            Ok(Geometry::MultiLineString(MultiLineString::new(lines)))
        }
        "Polygon" => Ok(Geometry::Polygon(parse_polygon(&coords, heights)?)),
        "MultiPolygon" => {
            let len = coords.array_length();
            let mut polygons = Vec::with_capacity(len);
            for i in 0..len {
                let poly = coords.array_member(i);
                if !poly.is_array() {
                    return Err(Error::Invalid("MultiPolygon coordinates must be arrays of polygons".to_owned()));
                }
                polygons.push(parse_polygon(&poly, heights)?);
            }
            Ok(Geometry::MultiPolygon(MultiPolygon::new(polygons)))
        }
        _ => Err(Error::Invalid(format!("unknown GeoJSON type `{kind}`"))),
    }
}

fn parse_position(value: &Convertible<'_>) -> Result<(Coord<f64>, Option<f32>), Error> {
    if !value.is_array() {
        return Err(Error::Invalid("GeoJSON position must be an array of numbers".to_owned()));
    }
    let len = value.array_length();
    if len < 2 {
        return Err(Error::PositionTooShort(len));
    }
    let Some(x) = value.array_member(0).to_double() else {
        return Err(Error::Invalid("GeoJSON position coordinates must be numbers".to_owned()));
    };
    let Some(y) = value.array_member(1).to_double() else {
        return Err(Error::Invalid("GeoJSON position coordinates must be numbers".to_owned()));
    };
    let z = if len >= 3 {
        let Some(z) = value.array_member(2).to_double() else {
            return Err(Error::Invalid("GeoJSON position coordinates must be numbers".to_owned()));
        };
        Some(z as f32)
    } else {
        None
    };
    for i in 3..len {
        if value.array_member(i).to_double().is_none() {
            return Err(Error::Invalid("GeoJSON position coordinates must be numbers".to_owned()));
        }
    }
    Ok((Coord { x, y }, z))
}

fn parse_positions(array: &Convertible<'_>, heights: &mut HeightCollector) -> Result<Vec<Coord<f64>>, Error> {
    let len = array.array_length();
    let mut coords = Vec::with_capacity(len);
    for i in 0..len {
        let (coord, z) = parse_position(&array.array_member(i))?;
        heights.push(z);
        coords.push(coord);
    }
    Ok(coords)
}

fn parse_ring(array: &Convertible<'_>, heights: &mut HeightCollector) -> Result<LineString<f64>, Error> {
    if !array.is_array() {
        return Err(Error::Invalid("GeoJSON polygon ring must be an array of positions".to_owned()));
    }
    let len = array.array_length();
    let mut coords = Vec::with_capacity(len);
    let mut first_z = None;
    for i in 0..len {
        let (coord, z) = parse_position(&array.array_member(i))?;
        if i == 0 {
            first_z = z;
        }
        heights.push(z);
        coords.push(coord);
    }
    // `Polygon::new` closes open non-empty rings in XY, so record the closing
    // position's height too to stay 1-to-1 with `geo_types::Polygon`.
    if let (Some(first), Some(last)) = (coords.first(), coords.last())
        && first != last
    {
        heights.push(first_z);
    }
    Ok(LineString::new(coords))
}

fn parse_polygon(array: &Convertible<'_>, heights: &mut HeightCollector) -> Result<Polygon<f64>, Error> {
    let len = array.array_length();
    if len == 0 {
        return Ok(Polygon::new(LineString::new(Vec::new()), Vec::new()));
    }
    let exterior = parse_ring(&array.array_member(0), heights)?;
    let mut interiors = Vec::with_capacity(len - 1);
    for i in 1..len {
        interiors.push(parse_ring(&array.array_member(i), heights)?);
    }
    Ok(Polygon::new(exterior, interiors))
}

fn geometry_position_count(geometry: &Geometry<f64>) -> usize {
    match geometry {
        Geometry::Point(_) => 1,
        Geometry::Line(_) => 2,
        Geometry::LineString(l) => l.0.len(),
        Geometry::Polygon(p) => p.exterior().0.len() + p.interiors().iter().map(|r| r.0.len()).sum::<usize>(),
        Geometry::MultiPoint(mp) => mp.0.len(),
        Geometry::MultiLineString(ml) => ml.0.iter().map(|l| l.0.len()).sum(),
        Geometry::MultiPolygon(mp) => {
            mp.0.iter().map(|p| p.exterior().0.len() + p.interiors().iter().map(|r| r.0.len()).sum::<usize>()).sum()
        }
        Geometry::GeometryCollection(gc) => gc.0.iter().map(geometry_position_count).sum(),
        Geometry::Rect(_) => 5,
        Geometry::Triangle(_) => 4,
    }
}

// MARK: - Serialization

fn coord_to_json(c: Coord<f64>) -> Json {
    Json::Array(vec![Json::Double(c.x), Json::Double(c.y)])
}

fn line_coords_to_json(line: &LineString<f64>) -> Json {
    Json::Array(line.0.iter().copied().map(coord_to_json).collect())
}

fn polygon_coords_to_json(polygon: &Polygon<f64>) -> Json {
    if polygon.exterior().0.is_empty() && polygon.interiors().is_empty() {
        return Json::Array(Vec::new());
    }
    let mut rings = Vec::with_capacity(1 + polygon.interiors().len());
    rings.push(line_coords_to_json(polygon.exterior()));
    for interior in polygon.interiors() {
        rings.push(line_coords_to_json(interior));
    }
    Json::Array(rings)
}

/// Serializes `geometry` as a GeoJSON geometry object.
#[must_use]
pub fn geometry_to_json(geometry: &Geometry<f64>) -> Json {
    let mut obj = JsonObject::with_capacity(2);
    match geometry {
        Geometry::Point(p) => {
            obj.insert("type".to_owned(), Json::String("Point".to_owned()));
            obj.insert("coordinates".to_owned(), coord_to_json(p.0));
        }
        Geometry::Line(line) => {
            obj.insert("type".to_owned(), Json::String("LineString".to_owned()));
            obj.insert("coordinates".to_owned(), Json::Array(vec![coord_to_json(line.start), coord_to_json(line.end)]));
        }
        Geometry::LineString(line) => {
            obj.insert("type".to_owned(), Json::String("LineString".to_owned()));
            obj.insert("coordinates".to_owned(), line_coords_to_json(line));
        }
        Geometry::Polygon(polygon) => {
            obj.insert("type".to_owned(), Json::String("Polygon".to_owned()));
            obj.insert("coordinates".to_owned(), polygon_coords_to_json(polygon));
        }
        Geometry::MultiPoint(points) => {
            obj.insert("type".to_owned(), Json::String("MultiPoint".to_owned()));
            obj.insert("coordinates".to_owned(), Json::Array(points.0.iter().map(|p| coord_to_json(p.0)).collect()));
        }
        Geometry::MultiLineString(lines) => {
            obj.insert("type".to_owned(), Json::String("MultiLineString".to_owned()));
            obj.insert("coordinates".to_owned(), Json::Array(lines.0.iter().map(line_coords_to_json).collect()));
        }
        Geometry::MultiPolygon(polygons) => {
            obj.insert("type".to_owned(), Json::String("MultiPolygon".to_owned()));
            obj.insert("coordinates".to_owned(), Json::Array(polygons.0.iter().map(polygon_coords_to_json).collect()));
        }
        Geometry::GeometryCollection(geometries) => {
            obj.insert("type".to_owned(), Json::String("GeometryCollection".to_owned()));
            obj.insert("geometries".to_owned(), Json::Array(geometries.0.iter().map(geometry_to_json).collect()));
        }
        Geometry::Rect(rect) => {
            return geometry_to_json(&Geometry::Polygon(rect.to_polygon()));
        }
        Geometry::Triangle(triangle) => {
            return geometry_to_json(&Geometry::Polygon(triangle.to_polygon()));
        }
    }
    Json::Object(obj)
}

/// Serializes `feature` as a GeoJSON Feature object, with an object of
/// properties and no `id` for a null id or one JSON can't hold (NaN, infinite).
#[must_use]
pub fn feature_to_json(feature: &Feature<f64>) -> Json {
    let mut obj = JsonObject::with_capacity(4);
    obj.insert("type".to_owned(), Json::String("Feature".to_owned()));
    match &feature.id {
        Identifier::Uint(u) => {
            obj.insert("id".to_owned(), Json::Uint(*u));
        }
        Identifier::Int(i) => {
            obj.insert("id".to_owned(), Json::Int(*i));
        }
        Identifier::Double(d) if d.is_finite() => {
            obj.insert("id".to_owned(), Json::Double(*d));
        }
        Identifier::String(s) => {
            obj.insert("id".to_owned(), Json::String(s.clone()));
        }
        Identifier::Null | Identifier::Double(_) => {}
    }
    obj.insert("geometry".to_owned(), feature.geometry.as_ref().map_or(Json::Null, geometry_to_json));
    let props = JsonObject::from_pairs(feature.properties.iter().map(|(k, v)| (k.clone(), value_to_json(v))).collect());
    obj.insert("properties".to_owned(), Json::Object(props));
    Json::Object(obj)
}

/// Serializes `features` as a GeoJSON `FeatureCollection` object.
#[must_use]
pub fn feature_collection_to_json(features: &[Feature<f64>]) -> Json {
    let mut obj = JsonObject::with_capacity(2);
    obj.insert("type".to_owned(), Json::String("FeatureCollection".to_owned()));
    obj.insert("features".to_owned(), Json::Array(features.iter().map(feature_to_json).collect()));
    Json::Object(obj)
}

#[must_use]
pub fn geometry_to_string(geometry: &Geometry<f64>) -> String {
    mln_wire::json::to_string(&geometry_to_json(geometry))
}

#[must_use]
pub fn feature_to_string(feature: &Feature<f64>) -> String {
    mln_wire::json::to_string(&feature_to_json(feature))
}

#[must_use]
pub fn feature_collection_to_string(features: &[Feature<f64>]) -> String {
    mln_wire::json::to_string(&feature_collection_to_json(features))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn properties_keep_unsigned_signed_and_double_numbers_apart() {
        let json = r#"{
            "type": "Feature",
            "geometry": null,
            "properties": {"u": 10, "i": -10, "d": 2.5, "s": "a", "b": true, "n": null, "nested": [5, {"k": "v"}]}
        }"#;
        let GeoJson::Feature { feature, .. } = parse_str(json).unwrap() else { panic!("expected feature") };
        assert_eq!(feature.geometry, None);
        let p = &feature.properties;
        assert_eq!(p["u"], Value::Uint(10));
        assert_eq!(p["i"], Value::Int(-10));
        assert_eq!(p["d"], Value::Double(2.5));
        assert_eq!(p["s"], Value::String("a".to_owned()));
        assert_eq!(p["b"], Value::Bool(true));
        assert_eq!(p["n"], Value::Null);
        let object = PropertyMap::from_iter([("k".to_owned(), Value::String("v".to_owned()))]);
        assert_eq!(p["nested"], Value::Array(vec![Value::Uint(5), Value::Object(object)]));
    }

    #[test]
    fn ids_map_to_identifiers_and_back() {
        for (id_text, identifier) in [
            ("1234", Identifier::Uint(1234)),
            ("-5", Identifier::Int(-5)),
            ("1.5", Identifier::Double(1.5)),
            ("\"abcd\"", Identifier::String("abcd".to_owned())),
            ("null", Identifier::Null),
        ] {
            let json =
                format!(r#"{{"type":"Feature","id":{id_text},"geometry":{{"type":"Point","coordinates":[1,2]}}}}"#);
            let GeoJson::Feature { feature, .. } = parse_str(&json).unwrap() else { panic!("expected feature") };
            assert_eq!(feature.id, identifier);
            let back = feature_to_json(&feature);
            let expected_id = mln_wire::json::parse_str(id_text).unwrap();
            assert_eq!(back.get("id"), (identifier != Identifier::Null).then_some(&expected_id));
            assert_eq!(
                back["geometry"],
                mln_wire::json::parse_str(r#"{"type":"Point","coordinates":[1.0,2.0]}"#).unwrap()
            );
        }
    }

    #[test]
    fn a_bare_geometry_is_one_feature() {
        let features = parse_str(r#"{"type": "LineString", "coordinates": [[0, 0], [1, 1]]}"#).unwrap().into_features();
        assert_eq!(features.len(), 1);
        assert!(matches!(features[0].geometry, Some(Geometry::LineString(_))));
        assert!(features[0].properties.is_empty());
    }

    #[test]
    fn a_short_position_is_an_error() {
        for json in [
            r#"{"type": "LineString", "coordinates": [[1], [2, 3]]}"#,
            r#"{"type": "Polygon", "coordinates": [[[0, 0], [1], [1, 1], [0, 0]]]}"#,
        ] {
            let error = parse_str(json).unwrap_err();
            assert!(matches!(error, Error::PositionTooShort(_)), "{json}: {error}");
        }
    }

    #[test]
    fn out_of_order_keys_reject_contradictory_geometry_and_accept_foreign_members() {
        // Contradictory geometry fields before `"type"` must fail (same as DOM path).
        let bad = r#"{"type":"Feature","geometry":{"geometries":[],"type":"Point"}}"#;
        assert!(parse_str(bad).is_err(), "Point without coordinates must fail even if geometries appeared first");
        let bad_val = mln_wire::json::parse_str(bad).unwrap();
        assert!(from_convertible(&Convertible::from(&bad_val)).is_err());

        // Malformed JSON inside an unused foreign `coordinates` field on a
        // nested GeometryCollection or unknown type must fail as a JSON error.
        for bad_json in [
            r#"{"type":"Feature","geometry":{"coordinates":[1,],"type":"GeometryCollection","geometries":[]}}"#,
            r#"{"type":"Feature","geometry":{"coordinates":[@@@],"type":"GeometryCollection","geometries":[]}}"#,
            r#"{"coordinates":[@@@],"type":"Bogus"}"#,
            r#"{"type":"Feature","geometry":{"coordinates":[@@@],"type":"Bogus"}}"#,
        ] {
            let err = parse_str(bad_json).unwrap_err();
            assert!(!err.is_data(), "expected JSON syntax error for {bad_json}, got {err:?}");
        }

        // Foreign members with names that belong to other GeoJSON object kinds
        // before `"type"` are valid RFC 7946 and must be ignored.
        for ok in [
            r#"{"coordinates":[1],"type":"Feature","geometry":null}"#,
            r#"{"features":"not-an-array","type":"Feature","geometry":null}"#,
            r#"{"geometries":123,"type":"Point","coordinates":[10,20]}"#,
        ] {
            assert!(parse_str(ok).is_ok(), "valid foreign member before type failed: {ok}");
        }

        // Duplicate keys use last-key-wins even when an earlier member had an
        // invalid value (matching `from_convertible`).
        let dup_feature =
            r#"{"type":"FeatureCollection","features":[{"type":"Feature","geometry":0,"geometry":null}]}"#;
        let GeoJson::FeatureCollection { features } = parse_str(dup_feature).unwrap() else {
            panic!("expected feature collection");
        };
        assert_eq!(features.len(), 1);
        assert_eq!(features[0].0.geometry, None);

        // Alphabetical keys (coordinates / features / geometry before type) work
        // including open polygon rings with Z heights.
        let alphabetical = r#"{
            "features": [
                {
                    "geometry": {
                        "coordinates": [[[0, 0, 10], [1, 0, 20], [1, 1, 30]]],
                        "type": "Polygon"
                    },
                    "id": 42,
                    "properties": {"name": "a"},
                    "type": "Feature"
                }
            ],
            "type": "FeatureCollection"
        }"#;
        let GeoJson::FeatureCollection { features } = parse_str(alphabetical).unwrap() else {
            panic!("expected feature collection");
        };
        assert_eq!(features.len(), 1);
        assert_eq!(features[0].0.id, Identifier::Uint(42));
        assert_eq!(features[0].0.properties["name"], Value::String("a".to_owned()));
        assert_eq!(features[0].1.as_deref(), Some(&[10.0, 20.0, 30.0, 10.0][..]));
    }
}
