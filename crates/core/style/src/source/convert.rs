use crate::StyleRegistry;
use crate::conversion::{Convertible, Error};
use crate::source::{Source, SourceCommon};

/// Converts the source `id` through its type in `registry`, with the
/// `volatile` member that every source takes. A GeoJSON source's
/// `clusterProperties` expressions parse against the registry's functions.
pub fn convert_source(
    value: &Convertible<'_>,
    error: &mut Error,
    id: &str,
    registry: &StyleRegistry,
) -> Option<Source> {
    if !value.is_object() {
        error.message = "source must be an object".to_owned();
        return None;
    }

    let Some(type_value) = value.object_member("type") else {
        error.message = "source must have a type".to_owned();
        return None;
    };

    let Some(kind) = type_value.to_string() else {
        error.message = "source type must be a string".to_owned();
        return None;
    };
    let Some(source_type) = registry.source_type(&kind).filter(|source_type| source_type.info().from_json) else {
        error.message = "invalid source type".to_owned();
        return None;
    };
    let volatile = match value.object_member("volatile") {
        None => false,
        Some(volatile) => {
            let Some(volatile) = volatile.to_bool() else {
                error.message = "source volatile must be a boolean".to_owned();
                return None;
            };
            volatile
        }
    };
    let source = source_type.create_from_json(id, value, registry.functions(), error)?;
    if !volatile {
        return Some(source);
    }
    let common = SourceCommon { volatile, ..*source.common() };
    Some(source.with_common(common))
}

#[cfg(test)]
mod tests {
    use mln_wire::json;

    use super::*;

    fn convert(registry: &StyleRegistry, value: &json::Value) -> Source {
        let mut error = Error::default();
        convert_source(&Convertible::from(value), &mut error, "source", registry)
            .unwrap_or_else(|| panic!("{value}: {}", error.message))
    }

    /// A source serializes to the style JSON of its options, which converts
    /// back to a source that serializes the same.
    #[test]
    fn a_source_serializes_to_json_that_makes_the_same_source() {
        let registry = StyleRegistry::with_builtins();
        let cases = [
            (
                json!({"type": "vector", "url": "https://example.test/tiles.json", "volatile": true}),
                json!({"type": "vector", "url": "https://example.test/tiles.json", "volatile": true}),
            ),
            (
                json!({
                    "type": "vector", "tiles": ["a/{z}/{x}/{y}"], "minzoom": 2, "maxzoom": 9,
                    "scheme": "tms", "bounds": [-10, -20, 30, 40], "encoding": "mlt",
                    "promoteId": {"roads": "osm_id"}, "attribution": "Tiles"
                }),
                json!({
                    "type": "vector", "tiles": ["a/{z}/{x}/{y}"], "minzoom": 2, "maxzoom": 9,
                    "attribution": "Tiles", "scheme": "tms", "bounds": [-10.0, -20.0, 30.0, 40.0],
                    "encoding": "mlt", "promoteId": {"roads": "osm_id"}
                }),
            ),
            (
                json!({
                    "type": "raster-dem", "tiles": ["d/{z}/{x}/{y}"], "tileSize": 256, "encoding": "custom",
                    "redFactor": 0.1, "greenFactor": 2, "blueFactor": 3, "baseShift": 100
                }),
                json!({
                    "type": "raster-dem", "tiles": ["d/{z}/{x}/{y}"], "encoding": "custom", "redFactor": 0.1,
                    "greenFactor": 2.0, "blueFactor": 3.0, "baseShift": 100.0, "tileSize": 256
                }),
            ),
            (
                json!({"type": "image", "coordinates": [[2, 1], [3, 1], [3, 0], [2, 0]]}),
                json!({"type": "image", "coordinates": [[2.0, 1.0], [3.0, 1.0], [3.0, 0.0], [2.0, 0.0]]}),
            ),
            (
                json!({
                    "type": "geojson", "data": "https://example.test/points.geojson", "maxzoom": 12,
                    "cluster": true, "clusterProperties": {"total": ["+", ["get", "weight"]]},
                    "filter": ["==", ["get", "kind"], "a"], "promoteId": "id"
                }),
                json!({
                    "type": "geojson", "data": "https://example.test/points.geojson", "minzoom": 0, "maxzoom": 12,
                    "buffer": 128, "tolerance": 0.375, "lineMetrics": false, "cluster": true, "clusterRadius": 50,
                    "clusterMaxZoom": 17, "clusterMinPoints": 2,
                    "clusterProperties": {
                        "total": [
                            ["+", ["number", ["accumulated"]], ["number", ["get", "total"]]],
                            ["get", "weight"]
                        ]
                    },
                    "generateId": false, "promoteId": "id", "filter": ["==", ["get", "kind"], "a"],
                    "synchronousUpdate": false
                }),
            ),
            (
                json!({"type": "geojson", "data": {"type": "Point", "coordinates": [1.0, 2.0]}, "heightMode": "absolute", "synchronousUpdate": true}),
                json!({
                    "type": "geojson", "minzoom": 0, "maxzoom": 18, "buffer": 128, "tolerance": 0.375, "lineMetrics": false, "heightMode": "absolute", "cluster": false,
                    "clusterRadius": 50, "clusterMaxZoom": 17, "clusterMinPoints": 2, "generateId": false,
                    "synchronousUpdate": true
                }),
            ),
        ];
        for (given, expected) in cases {
            let serialized = convert(&registry, &given).serialize();
            assert_eq!(serialized, expected, "{given}");
            assert_eq!(convert(&registry, &serialized).serialize(), expected, "{given}");
        }
    }

    /// A GeoJSON source's `data` is a URL or GeoJSON when it has one; one
    /// without `data` starts empty.
    #[test]
    fn geojson_data_that_is_neither_a_url_nor_an_object_fails_the_source() {
        let registry = StyleRegistry::with_builtins();
        let fails = |data: json::Value| {
            let value = json!({"type": "geojson", "data": data});
            let mut error = Error::default();
            convert_source(&Convertible::from(&value), &mut error, "source", &registry).is_none()
                && error.message == "GeoJSON data must be a URL or an object"
        };
        assert!(fails(json!(123)));
        assert!(fails(json!(true)));
        assert!(fails(json!(["https://example.test/points.geojson"])));
        assert!(fails(json::Value::Null));
        assert_eq!(convert(&registry, &json!({"type": "geojson"})).serialize().get("data"), None);
    }

    #[test]
    fn a_volatile_that_is_not_a_boolean_fails_the_source() {
        let registry = StyleRegistry::with_builtins();
        let value = json!({"type": "vector", "url": "https://example.test/tiles.json", "volatile": "yes"});
        let mut error = Error::default();
        assert!(convert_source(&Convertible::from(&value), &mut error, "source", &registry).is_none());
        assert_eq!(error.message, "source volatile must be a boolean");
    }
}
