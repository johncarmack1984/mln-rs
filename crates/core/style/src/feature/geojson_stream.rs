//! Streaming zero-DOM GeoJSON (RFC 7946) parser over [`mln_wire::json::Scanner`].
//!
//! Parses coordinate arrays directly into `geo_types` primitives without
//! allocating an intermediate JSON DOM tree. When a geometry or document puts
//! `"coordinates"`, `"geometries"`, or `"features"` before `"type"`, the field's
//! validated byte span is recorded with `skip_value` (zero allocations) and
//! streamed once `"type"` is known—ignoring foreign members cleanly. Duplicate
//! recognized keys fall back to [`super::geojson::from_convertible`].

use geo_types::{
    Coord, Geometry, GeometryCollection, LineString, MultiLineString, MultiPoint, MultiPolygon, Point, Polygon,
};
use mln_wire::json::{BorrowedValue, MAX_DEPTH, Scanner};

use super::geojson::{Error, GeoJson, HeightCollector};
use super::{Feature, Identifier, PropertyMap, Value, ValueObject};

pub(super) enum StreamError {
    Fallback,
    Error(Error),
}

impl From<Error> for StreamError {
    fn from(e: Error) -> Self {
        Self::Error(e)
    }
}

impl From<mln_wire::json::JsonError> for StreamError {
    fn from(e: mln_wire::json::JsonError) -> Self {
        Self::Error(Error::Json(e.to_string()))
    }
}

type StreamResult<T> = Result<T, StreamError>;
type Heights = Option<Vec<f32>>;
type FeatureEntry = (Feature<f64>, Heights);
type FeatureGeometry = (Option<Geometry<f64>>, Heights);
type Span = (usize, usize);

pub(super) fn parse_str_streaming(json: &str) -> StreamResult<GeoJson> {
    let mut s = Scanner::new(json);
    s.skip_ws();
    if s.peek() != Some(b'{') {
        s.skip_value(0)?;
        s.expect_eof()?;
        return Err(Error::Invalid("GeoJSON value must be an object".to_owned()).into());
    }
    let doc = parse_document(json, &mut s, 0)?;
    s.expect_eof()?;
    Ok(doc)
}

fn record_span(s: &mut Scanner<'_>, depth: usize) -> StreamResult<Span> {
    let start = s.pos();
    s.skip_value(depth)?;
    Ok((start, s.pos()))
}

/// Fast-scans a JSON array `[...]` byte span without invoking `parse_f64()` on
/// every coordinate. Callers either parse the span strictly via
/// `parse_coordinates_for_kind` or validate an unused foreign span via
/// `skip_value`.
fn scan_array_span(json: &str, s: &mut Scanner<'_>) -> StreamResult<Span> {
    let start = s.pos();
    let bytes = json.as_bytes();
    let mut i = start;
    if bytes.get(i) != Some(&b'[') {
        return Err(StreamError::Fallback);
    }
    let mut depth = 0usize;
    let mut in_string = false;
    while i < bytes.len() {
        let b = bytes[i];
        if in_string {
            if b == b'\\' {
                i += 2;
                continue;
            }
            if b == b'"' {
                in_string = false;
            }
        } else {
            match b {
                b'"' => in_string = true,
                b'[' => depth += 1,
                b']' => {
                    depth -= 1;
                    if depth == 0 {
                        let end = i + 1;
                        s.set_pos(end);
                        return Ok((start, end));
                    }
                }
                _ => {}
            }
        }
        i += 1;
    }
    Err(StreamError::Fallback)
}

fn validate_unused_span(json: &str, span: Span, depth: usize) -> StreamResult<()> {
    let slice = sub_slice(json, span)?;
    let mut sub = Scanner::new(slice);
    sub.skip_value(depth)?;
    sub.expect_eof()?;
    Ok(())
}

fn sub_slice(json: &str, (start, end): Span) -> StreamResult<&str> {
    json.get(start..end).ok_or(StreamError::Fallback)
}

fn parse_document(json: &str, s: &mut Scanner<'_>, depth: usize) -> StreamResult<GeoJson> {
    if depth >= MAX_DEPTH {
        return Err(s.err("recursion limit exceeded").into());
    }
    s.expect(b'{')?;
    s.skip_ws();
    if s.consume(b'}') {
        return Err(Error::Invalid("GeoJSON object must have a string `type` member".to_owned()).into());
    }

    let mut kind: Option<String> = None;
    let mut features: Option<Vec<FeatureEntry>> = None;
    let mut features_span: Option<Span> = None;
    let mut geometry: Option<FeatureGeometry> = None;
    let mut geometry_span: Option<Span> = None;
    let mut properties: Option<PropertyMap> = None;
    let mut properties_span: Option<Span> = None;
    let mut id: Option<Identifier> = None;
    let mut id_span: Option<Span> = None;
    let mut bare_geometry: Option<(Geometry<f64>, Heights)> = None;
    let mut coords_span: Option<Span> = None;
    let mut geometries_span: Option<Span> = None;

    loop {
        if s.peek() != Some(b'"') {
            return Err(s.err("key must be a string").into());
        }
        let key = s.parse_string()?;
        s.skip_ws();
        if !s.consume(b':') {
            return Err(s.err("expected `:`").into());
        }
        s.skip_ws();

        match key.as_ref() {
            "type" => {
                if kind.is_some() || s.peek() != Some(b'"') {
                    return Err(StreamError::Fallback);
                }
                kind = Some(s.parse_string()?.into_owned());
            }
            "features" => {
                if features.is_some() || features_span.is_some() {
                    return Err(StreamError::Fallback);
                }
                if kind.as_deref() == Some("FeatureCollection") {
                    features = Some(parse_features_array(json, s, depth + 1)?);
                } else if kind.is_none() {
                    if s.peek() == Some(b'[') {
                        // Parse eagerly to avoid rescanning large alphabetical
                        // FeatureCollections; fall back to DOM if this turns
                        // out to be a foreign member on a non-FeatureCollection.
                        match parse_features_array(json, s, depth + 1) {
                            Ok(parsed) => features = Some(parsed),
                            Err(StreamError::Error(Error::Invalid(_) | Error::PositionTooShort(_))) => {
                                return Err(StreamError::Fallback);
                            }
                            Err(other) => return Err(other),
                        }
                    } else {
                        features_span = Some(record_span(s, depth + 1)?);
                    }
                } else {
                    s.skip_value(depth + 1)?;
                }
            }
            "geometry" => {
                if geometry.is_some() || geometry_span.is_some() {
                    return Err(StreamError::Fallback);
                }
                if kind.as_deref() == Some("Feature") {
                    geometry = Some(parse_feature_geometry_field(json, s, depth + 1)?);
                } else if kind.is_none() {
                    geometry_span = Some(record_span(s, depth + 1)?);
                } else {
                    s.skip_value(depth + 1)?;
                }
            }
            "properties" => {
                if properties.is_some() || properties_span.is_some() {
                    return Err(StreamError::Fallback);
                }
                if kind.as_deref() == Some("Feature") {
                    properties = Some(parse_properties_field(s, depth + 1)?);
                } else if kind.is_none() {
                    properties_span = Some(record_span(s, depth + 1)?);
                } else {
                    s.skip_value(depth + 1)?;
                }
            }
            "id" => {
                if id.is_some() || id_span.is_some() {
                    return Err(StreamError::Fallback);
                }
                if kind.as_deref() == Some("Feature") {
                    id = Some(parse_id_field(s)?);
                } else if kind.is_none() {
                    id_span = Some(record_span(s, depth + 1)?);
                } else {
                    s.skip_value(depth + 1)?;
                }
            }
            "coordinates" => {
                if bare_geometry.is_some() || coords_span.is_some() {
                    return Err(StreamError::Fallback);
                }
                if let Some(k) = kind.as_deref() {
                    if matches!(k, "FeatureCollection" | "Feature" | "GeometryCollection") {
                        s.skip_value(depth + 1)?;
                    } else {
                        let mut heights = HeightCollector::default();
                        let g = parse_coordinates_for_kind(s, k, depth + 1, &mut heights)?;
                        bare_geometry = Some((g, heights.finish()));
                    }
                } else if s.peek() == Some(b'[') {
                    coords_span = Some(scan_array_span(json, s)?);
                } else {
                    coords_span = Some(record_span(s, depth + 1)?);
                }
            }
            "geometries" => {
                if bare_geometry.is_some() || geometries_span.is_some() {
                    return Err(StreamError::Fallback);
                }
                if kind.as_deref() == Some("GeometryCollection") {
                    let mut heights = HeightCollector::default();
                    let g = parse_geometries_array(json, s, depth + 1, &mut heights)?;
                    bare_geometry = Some((g, heights.finish()));
                } else if kind.is_none() {
                    geometries_span = Some(record_span(s, depth + 1)?);
                } else {
                    s.skip_value(depth + 1)?;
                }
            }
            _ => s.skip_value(depth + 1)?,
        }

        s.skip_ws();
        if s.consume(b',') {
            s.skip_ws();
        } else if s.consume(b'}') {
            break;
        } else {
            return Err(s.err("expected `,` or `}`").into());
        }
    }

    let Some(kind) = kind else {
        if let Some(span) = coords_span {
            validate_unused_span(json, span, depth + 1)?;
        }
        return Err(Error::Invalid("GeoJSON object must have a string `type` member".to_owned()).into());
    };
    if matches!(kind.as_str(), "FeatureCollection" | "Feature" | "GeometryCollection")
        && let Some(span) = coords_span
    {
        validate_unused_span(json, span, depth + 1)?;
    }
    match kind.as_str() {
        "FeatureCollection" => {
            let features = if let Some(f) = features {
                f
            } else if let Some(span) = features_span {
                let slice = sub_slice(json, span)?;
                let mut sub = Scanner::new(slice);
                parse_features_array(slice, &mut sub, depth + 1)?
            } else {
                return Err(Error::Invalid("FeatureCollection must have a `features` array".to_owned()).into());
            };
            Ok(GeoJson::FeatureCollection { features })
        }
        "Feature" => {
            let (geometry, heights) = if let Some(g) = geometry {
                g
            } else if let Some(span) = geometry_span {
                let slice = sub_slice(json, span)?;
                let mut sub = Scanner::new(slice);
                parse_feature_geometry_field(slice, &mut sub, depth + 1)?
            } else {
                (None, None)
            };
            let properties = if let Some(p) = properties {
                p
            } else if let Some(span) = properties_span {
                let mut sub = Scanner::new(sub_slice(json, span)?);
                parse_properties_field(&mut sub, depth + 1)?
            } else {
                PropertyMap::new()
            };
            let id = if let Some(id) = id {
                id
            } else if let Some(span) = id_span {
                let mut sub = Scanner::new(sub_slice(json, span)?);
                parse_id_field(&mut sub)?
            } else {
                Identifier::Null
            };
            Ok(GeoJson::Feature { feature: Feature { geometry, properties, id }, heights })
        }
        "GeometryCollection" => {
            let (geometry, heights) = if let Some(g) = bare_geometry {
                g
            } else if let Some(span) = geometries_span {
                let slice = sub_slice(json, span)?;
                let mut sub = Scanner::new(slice);
                let mut heights = HeightCollector::default();
                let g = parse_geometries_array(slice, &mut sub, depth + 1, &mut heights)?;
                (g, heights.finish())
            } else {
                return Err(Error::Invalid("GeometryCollection must have a `geometries` array".to_owned()).into());
            };
            Ok(GeoJson::Geometry { geometry, heights })
        }
        other => {
            if let Some((geometry, heights)) = bare_geometry {
                return Ok(GeoJson::Geometry { geometry, heights });
            }
            if let Some(span) = coords_span {
                let mut sub = Scanner::new(sub_slice(json, span)?);
                let mut heights = HeightCollector::default();
                let geometry = parse_coordinates_for_kind(&mut sub, other, depth + 1, &mut heights)?;
                return Ok(GeoJson::Geometry { geometry, heights: heights.finish() });
            }
            Err(Error::Invalid(format!("GeoJSON `{other}` must have a `coordinates` array")).into())
        }
    }
}

fn parse_features_array(json: &str, s: &mut Scanner<'_>, depth: usize) -> StreamResult<Vec<FeatureEntry>> {
    if s.peek() != Some(b'[') {
        s.skip_value(depth)?;
        return Err(Error::Invalid("FeatureCollection must have a `features` array".to_owned()).into());
    }
    if depth >= MAX_DEPTH {
        return Err(s.err("recursion limit exceeded").into());
    }
    s.expect(b'[')?;
    s.skip_ws();
    let mut features = Vec::new();
    if s.consume(b']') {
        return Ok(features);
    }
    loop {
        features.push(parse_feature(json, s, depth + 1)?);
        s.skip_ws();
        if s.consume(b',') {
            s.skip_ws();
        } else if s.consume(b']') {
            return Ok(features);
        } else {
            return Err(s.err("expected `,` or `]`").into());
        }
    }
}

fn parse_feature(json: &str, s: &mut Scanner<'_>, depth: usize) -> StreamResult<FeatureEntry> {
    if s.peek() != Some(b'{') {
        s.skip_value(depth)?;
        return Err(Error::Invalid("GeoJSON Feature must be an object".to_owned()).into());
    }
    if depth >= MAX_DEPTH {
        return Err(s.err("recursion limit exceeded").into());
    }
    s.expect(b'{')?;
    s.skip_ws();
    if s.consume(b'}') {
        return Err(Error::Invalid("GeoJSON Feature must have `type` equal to \"Feature\"".to_owned()).into());
    }

    let mut is_feature = false;
    let mut saw_type = false;
    let mut geometry: Option<FeatureGeometry> = None;
    let mut properties: Option<PropertyMap> = None;
    let mut id: Option<Identifier> = None;

    loop {
        if s.peek() != Some(b'"') {
            return Err(s.err("key must be a string").into());
        }
        let key = s.parse_string()?;
        s.skip_ws();
        if !s.consume(b':') {
            return Err(s.err("expected `:`").into());
        }
        s.skip_ws();

        match key.as_ref() {
            "type" => {
                if saw_type {
                    return Err(StreamError::Fallback);
                }
                saw_type = true;
                if s.peek() == Some(b'"') {
                    is_feature = s.parse_string()?.as_ref() == "Feature";
                } else {
                    s.skip_value(depth + 1)?;
                    is_feature = false;
                }
            }
            "geometry" => {
                if geometry.is_some() {
                    return Err(StreamError::Fallback);
                }
                geometry = Some(parse_feature_geometry_field(json, s, depth + 1)?);
            }
            "properties" => {
                if properties.is_some() {
                    return Err(StreamError::Fallback);
                }
                properties = Some(parse_properties_field(s, depth + 1)?);
            }
            "id" => {
                if id.is_some() {
                    return Err(StreamError::Fallback);
                }
                id = Some(parse_id_field(s)?);
            }
            _ => s.skip_value(depth + 1)?,
        }

        s.skip_ws();
        if s.consume(b',') {
            s.skip_ws();
        } else if s.consume(b'}') {
            break;
        } else {
            return Err(s.err("expected `,` or `}`").into());
        }
    }

    if !is_feature {
        return Err(Error::Invalid("GeoJSON Feature must have `type` equal to \"Feature\"".to_owned()).into());
    }
    let (geometry, heights) = geometry.unwrap_or((None, None));
    let properties = properties.unwrap_or_default();
    let id = id.unwrap_or(Identifier::Null);
    Ok((Feature { geometry, properties, id }, heights))
}

fn parse_feature_geometry_field(json: &str, s: &mut Scanner<'_>, depth: usize) -> StreamResult<FeatureGeometry> {
    if s.peek() == Some(b'n') && s.consume_literal(b"null") {
        return Ok((None, None));
    }
    if s.peek() != Some(b'{') {
        s.skip_value(depth)?;
        return Err(Error::Invalid("GeoJSON Feature `geometry` must be an object or null".to_owned()).into());
    }
    let mut heights = HeightCollector::default();
    let geometry = parse_geometry_object(json, s, depth, &mut heights)?;
    Ok((Some(geometry), heights.finish()))
}

fn parse_geometry_object(
    json: &str,
    s: &mut Scanner<'_>,
    depth: usize,
    heights: &mut HeightCollector,
) -> StreamResult<Geometry<f64>> {
    if depth >= MAX_DEPTH {
        return Err(s.err("recursion limit exceeded").into());
    }
    s.expect(b'{')?;
    s.skip_ws();
    if s.consume(b'}') {
        return Err(Error::Invalid("GeoJSON geometry must have a string `type` member".to_owned()).into());
    }

    let mut kind: Option<String> = None;
    let mut result: Option<Geometry<f64>> = None;
    let mut coords_span: Option<Span> = None;
    let mut geometries_span: Option<Span> = None;

    loop {
        if s.peek() != Some(b'"') {
            return Err(s.err("key must be a string").into());
        }
        let key = s.parse_string()?;
        s.skip_ws();
        if !s.consume(b':') {
            return Err(s.err("expected `:`").into());
        }
        s.skip_ws();

        match key.as_ref() {
            "type" => {
                if kind.is_some() || s.peek() != Some(b'"') {
                    return Err(StreamError::Fallback);
                }
                kind = Some(s.parse_string()?.into_owned());
            }
            "coordinates" => {
                if result.is_some() || coords_span.is_some() {
                    return Err(StreamError::Fallback);
                }
                if let Some(k) = kind.as_deref() {
                    if k == "GeometryCollection" {
                        s.skip_value(depth + 1)?;
                    } else {
                        result = Some(parse_coordinates_for_kind(s, k, depth + 1, heights)?);
                    }
                } else if s.peek() == Some(b'[') {
                    coords_span = Some(scan_array_span(json, s)?);
                } else {
                    coords_span = Some(record_span(s, depth + 1)?);
                }
            }
            "geometries" => {
                if result.is_some() || geometries_span.is_some() {
                    return Err(StreamError::Fallback);
                }
                if kind.as_deref() == Some("GeometryCollection") {
                    result = Some(parse_geometries_array(json, s, depth + 1, heights)?);
                } else if kind.is_none() {
                    geometries_span = Some(record_span(s, depth + 1)?);
                } else {
                    s.skip_value(depth + 1)?;
                }
            }
            _ => s.skip_value(depth + 1)?,
        }

        s.skip_ws();
        if s.consume(b',') {
            s.skip_ws();
        } else if s.consume(b'}') {
            break;
        } else {
            return Err(s.err("expected `,` or `}`").into());
        }
    }

    let Some(kind) = kind else {
        if let Some(span) = coords_span {
            validate_unused_span(json, span, depth + 1)?;
        }
        return Err(Error::Invalid("GeoJSON geometry must have a string `type` member".to_owned()).into());
    };
    if kind == "GeometryCollection"
        && let Some(span) = coords_span
    {
        validate_unused_span(json, span, depth + 1)?;
    }
    if let Some(geometry) = result {
        return Ok(geometry);
    }
    if kind == "GeometryCollection" {
        if let Some(span) = geometries_span {
            let slice = sub_slice(json, span)?;
            let mut sub = Scanner::new(slice);
            return parse_geometries_array(slice, &mut sub, depth + 1, heights);
        }
        return Err(Error::Invalid("GeometryCollection must have a `geometries` array".to_owned()).into());
    }
    if let Some(span) = coords_span {
        let mut sub = Scanner::new(sub_slice(json, span)?);
        return parse_coordinates_for_kind(&mut sub, &kind, depth + 1, heights);
    }
    Err(Error::Invalid(format!("GeoJSON `{kind}` must have a `coordinates` array")).into())
}

fn parse_geometries_array(
    json: &str,
    s: &mut Scanner<'_>,
    depth: usize,
    heights: &mut HeightCollector,
) -> StreamResult<Geometry<f64>> {
    if s.peek() != Some(b'[') {
        s.skip_value(depth)?;
        return Err(Error::Invalid("GeometryCollection must have a `geometries` array".to_owned()).into());
    }
    if depth >= MAX_DEPTH {
        return Err(s.err("recursion limit exceeded").into());
    }
    s.expect(b'[')?;
    s.skip_ws();
    let mut geometries = Vec::new();
    if s.consume(b']') {
        return Ok(Geometry::GeometryCollection(GeometryCollection::new_from(geometries)));
    }
    loop {
        if s.peek() != Some(b'{') {
            s.skip_value(depth + 1)?;
            return Err(Error::Invalid("GeometryCollection member must be a geometry object".to_owned()).into());
        }
        geometries.push(parse_geometry_object(json, s, depth + 1, heights)?);
        s.skip_ws();
        if s.consume(b',') {
            s.skip_ws();
        } else if s.consume(b']') {
            return Ok(Geometry::GeometryCollection(GeometryCollection::new_from(geometries)));
        } else {
            return Err(s.err("expected `,` or `]`").into());
        }
    }
}

fn parse_coordinates_for_kind(
    s: &mut Scanner<'_>,
    kind: &str,
    depth: usize,
    heights: &mut HeightCollector,
) -> StreamResult<Geometry<f64>> {
    if s.peek() != Some(b'[') {
        s.skip_value(depth)?;
        return Err(Error::Invalid(format!("GeoJSON `{kind}` must have a `coordinates` array")).into());
    }
    match kind {
        "Point" => {
            let (coord, z) = parse_position(s, depth)?;
            heights.push(z);
            Ok(Geometry::Point(Point(coord)))
        }
        "MultiPoint" => {
            let coords = parse_positions(s, depth, heights)?;
            Ok(Geometry::MultiPoint(MultiPoint(coords.into_iter().map(Point).collect())))
        }
        "LineString" => {
            let coords = parse_positions(s, depth, heights)?;
            Ok(Geometry::LineString(LineString::new(coords)))
        }
        "MultiLineString" => {
            if depth >= MAX_DEPTH {
                return Err(s.err("recursion limit exceeded").into());
            }
            s.expect(b'[')?;
            s.skip_ws();
            let mut lines = Vec::new();
            if s.consume(b']') {
                return Ok(Geometry::MultiLineString(MultiLineString::new(lines)));
            }
            loop {
                if s.peek() != Some(b'[') {
                    s.skip_value(depth + 1)?;
                    return Err(
                        Error::Invalid("MultiLineString coordinates must be arrays of positions".to_owned()).into()
                    );
                }
                lines.push(LineString::new(parse_positions(s, depth + 1, heights)?));
                s.skip_ws();
                if s.consume(b',') {
                    s.skip_ws();
                } else if s.consume(b']') {
                    return Ok(Geometry::MultiLineString(MultiLineString::new(lines)));
                } else {
                    return Err(s.err("expected `,` or `]`").into());
                }
            }
        }
        "Polygon" => Ok(Geometry::Polygon(parse_polygon(s, depth, heights)?)),
        "MultiPolygon" => {
            if depth >= MAX_DEPTH {
                return Err(s.err("recursion limit exceeded").into());
            }
            s.expect(b'[')?;
            s.skip_ws();
            let mut polygons = Vec::new();
            if s.consume(b']') {
                return Ok(Geometry::MultiPolygon(MultiPolygon::new(polygons)));
            }
            loop {
                if s.peek() != Some(b'[') {
                    s.skip_value(depth + 1)?;
                    return Err(Error::Invalid("MultiPolygon coordinates must be arrays of polygons".to_owned()).into());
                }
                polygons.push(parse_polygon(s, depth + 1, heights)?);
                s.skip_ws();
                if s.consume(b',') {
                    s.skip_ws();
                } else if s.consume(b']') {
                    return Ok(Geometry::MultiPolygon(MultiPolygon::new(polygons)));
                } else {
                    return Err(s.err("expected `,` or `]`").into());
                }
            }
        }
        _ => {
            s.skip_value(depth)?;
            Err(Error::Invalid(format!("unknown GeoJSON type `{kind}`")).into())
        }
    }
}

#[inline]
fn parse_position(s: &mut Scanner<'_>, depth: usize) -> StreamResult<(Coord<f64>, Option<f32>)> {
    if s.peek() != Some(b'[') {
        s.skip_value(depth)?;
        return Err(Error::Invalid("GeoJSON position must be an array of numbers".to_owned()).into());
    }
    if depth >= MAX_DEPTH {
        return Err(s.err("recursion limit exceeded").into());
    }
    s.expect(b'[')?;
    s.skip_ws();
    if s.consume(b']') {
        return Err(Error::PositionTooShort(0).into());
    }
    let x = parse_coord_number(s, depth + 1)?;
    s.skip_ws();
    if s.consume(b']') {
        return Err(Error::PositionTooShort(1).into());
    }
    if !s.consume(b',') {
        return Err(s.err("expected `,` or `]`").into());
    }
    s.skip_ws();
    let y = parse_coord_number(s, depth + 1)?;
    s.skip_ws();
    if s.consume(b']') {
        return Ok((Coord { x, y }, None));
    }
    if !s.consume(b',') {
        return Err(s.err("expected `,` or `]`").into());
    }
    s.skip_ws();
    let z = parse_coord_number(s, depth + 1)? as f32;
    s.skip_ws();
    while s.consume(b',') {
        s.skip_ws();
        let _ = parse_coord_number(s, depth + 1)?;
        s.skip_ws();
    }
    if !s.consume(b']') {
        return Err(s.err("expected `,` or `]`").into());
    }
    Ok((Coord { x, y }, Some(z)))
}

#[inline]
fn parse_coord_number(s: &mut Scanner<'_>, depth: usize) -> StreamResult<f64> {
    if matches!(s.peek(), Some(b'-' | b'0'..=b'9')) {
        Ok(s.parse_f64()?)
    } else {
        s.skip_value(depth)?;
        Err(Error::Invalid("GeoJSON position coordinates must be numbers".to_owned()).into())
    }
}

fn parse_positions(s: &mut Scanner<'_>, depth: usize, heights: &mut HeightCollector) -> StreamResult<Vec<Coord<f64>>> {
    if depth >= MAX_DEPTH {
        return Err(s.err("recursion limit exceeded").into());
    }
    s.expect(b'[')?;
    s.skip_ws();
    let mut coords = Vec::new();
    if s.consume(b']') {
        return Ok(coords);
    }
    loop {
        let (coord, z) = parse_position(s, depth + 1)?;
        heights.push(z);
        coords.push(coord);
        s.skip_ws();
        if s.consume(b',') {
            s.skip_ws();
        } else if s.consume(b']') {
            return Ok(coords);
        } else {
            return Err(s.err("expected `,` or `]`").into());
        }
    }
}

fn parse_ring(s: &mut Scanner<'_>, depth: usize, heights: &mut HeightCollector) -> StreamResult<LineString<f64>> {
    if s.peek() != Some(b'[') {
        s.skip_value(depth)?;
        return Err(Error::Invalid("GeoJSON polygon ring must be an array of positions".to_owned()).into());
    }
    if depth >= MAX_DEPTH {
        return Err(s.err("recursion limit exceeded").into());
    }
    s.expect(b'[')?;
    s.skip_ws();
    let mut coords = Vec::new();
    if s.consume(b']') {
        return Ok(LineString::new(coords));
    }
    let mut first_z = None;
    loop {
        let (coord, z) = parse_position(s, depth + 1)?;
        if coords.is_empty() {
            first_z = z;
        }
        heights.push(z);
        coords.push(coord);
        s.skip_ws();
        if s.consume(b',') {
            s.skip_ws();
        } else if s.consume(b']') {
            break;
        } else {
            return Err(s.err("expected `,` or `]`").into());
        }
    }
    if let (Some(first), Some(last)) = (coords.first(), coords.last())
        && first != last
    {
        heights.push(first_z);
    }
    Ok(LineString::new(coords))
}

fn parse_polygon(s: &mut Scanner<'_>, depth: usize, heights: &mut HeightCollector) -> StreamResult<Polygon<f64>> {
    if depth >= MAX_DEPTH {
        return Err(s.err("recursion limit exceeded").into());
    }
    s.expect(b'[')?;
    s.skip_ws();
    if s.consume(b']') {
        return Ok(Polygon::new(LineString::new(Vec::new()), Vec::new()));
    }
    let exterior = parse_ring(s, depth + 1, heights)?;
    let mut interiors = Vec::new();
    s.skip_ws();
    while s.consume(b',') {
        s.skip_ws();
        interiors.push(parse_ring(s, depth + 1, heights)?);
        s.skip_ws();
    }
    if !s.consume(b']') {
        return Err(s.err("expected `,` or `]`").into());
    }
    Ok(Polygon::new(exterior, interiors))
}

fn parse_properties_field(s: &mut Scanner<'_>, depth: usize) -> StreamResult<PropertyMap> {
    if s.peek() == Some(b'n') && s.consume_literal(b"null") {
        return Ok(PropertyMap::new());
    }
    if s.peek() != Some(b'{') {
        s.skip_value(depth)?;
        return Err(Error::Invalid("GeoJSON Feature `properties` must be an object or null".to_owned()).into());
    }
    parse_value_object(s, depth)
}

fn parse_value_object(s: &mut Scanner<'_>, depth: usize) -> StreamResult<ValueObject> {
    if depth >= MAX_DEPTH {
        return Err(s.err("recursion limit exceeded").into());
    }
    s.expect(b'{')?;
    s.skip_ws();
    let mut map = ValueObject::new();
    if s.consume(b'}') {
        return Ok(map);
    }
    loop {
        if s.peek() != Some(b'"') {
            return Err(s.err("key must be a string").into());
        }
        let key = s.parse_string()?.into_owned();
        s.skip_ws();
        if !s.consume(b':') {
            return Err(s.err("expected `:`").into());
        }
        s.skip_ws();
        let val = parse_feature_value(s, depth + 1)?;
        map.insert(key, val);
        s.skip_ws();
        if s.consume(b',') {
            s.skip_ws();
        } else if s.consume(b'}') {
            return Ok(map);
        } else {
            return Err(s.err("expected `,` or `}`").into());
        }
    }
}

fn parse_feature_value(s: &mut Scanner<'_>, depth: usize) -> StreamResult<Value> {
    let Some(b) = s.peek() else {
        return Err(s.err("EOF while parsing a value").into());
    };
    match b {
        b'n' => {
            if s.consume_literal(b"null") {
                Ok(Value::Null)
            } else {
                Err(s.err("expected literal").into())
            }
        }
        b't' => {
            if s.consume_literal(b"true") {
                Ok(Value::Bool(true))
            } else {
                Err(s.err("expected literal").into())
            }
        }
        b'f' => {
            if s.consume_literal(b"false") {
                Ok(Value::Bool(false))
            } else {
                Err(s.err("expected literal").into())
            }
        }
        b'"' => Ok(Value::String(s.parse_string()?.into_owned())),
        b'-' | b'0'..=b'9' => match s.parse_number()? {
            BorrowedValue::Uint(u) => Ok(Value::Uint(u)),
            BorrowedValue::Int(i) => Ok(Value::Int(i)),
            BorrowedValue::Double(d) => Ok(Value::Double(d)),
            _ => Ok(Value::Null),
        },
        b'[' => {
            if depth >= MAX_DEPTH {
                return Err(s.err("recursion limit exceeded").into());
            }
            s.expect(b'[')?;
            s.skip_ws();
            let mut items = Vec::new();
            if s.consume(b']') {
                return Ok(Value::Array(items));
            }
            loop {
                items.push(parse_feature_value(s, depth + 1)?);
                s.skip_ws();
                if s.consume(b',') {
                    s.skip_ws();
                } else if s.consume(b']') {
                    return Ok(Value::Array(items));
                } else {
                    return Err(s.err("expected `,` or `]`").into());
                }
            }
        }
        b'{' => parse_value_object(s, depth).map(Value::Object),
        _ => Err(s.err("expected value").into()),
    }
}

fn parse_id_field(s: &mut Scanner<'_>) -> StreamResult<Identifier> {
    match s.peek() {
        Some(b'n') => {
            if s.consume_literal(b"null") {
                Ok(Identifier::Null)
            } else {
                Err(s.err("expected literal").into())
            }
        }
        Some(b'"') => Ok(Identifier::String(s.parse_string()?.into_owned())),
        Some(b'-' | b'0'..=b'9') => match s.parse_number()? {
            BorrowedValue::Uint(u) => Ok(Identifier::Uint(u)),
            BorrowedValue::Int(i) => Ok(Identifier::Int(i)),
            BorrowedValue::Double(d) => Ok(Identifier::Double(d)),
            _ => Ok(Identifier::Null),
        },
        _ => Err(StreamError::Fallback),
    }
}
