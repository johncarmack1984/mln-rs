//! Style options and tile formats for application-provided sources.

use std::sync::Arc;

use geojson::GeoJson;
use mln_engine::source::{TileReply, TileRequest, TileSourceOptions, TileTimes};
use mln_engine::tile::{MltTile, MvtTile, TileData};
use mln_style::constants;
use mln_style::conversion::Convertible;
use mln_style::crs::WorldMapping;
use mln_style::error::Error;
use mln_style::geo::{LatLng, LatLngBounds};
use mln_style::layer::SourceKind;
use mln_style::sources::geojson::features_to_world;
use mln_style::tile_id::CanonicalTileID;
use mln_style::tileset::{RasterEncoding, Scheme};

use super::geojson::{TileFeatures, tile};

/// Defaults for a registered source type, overridden by each style source.
#[derive(Clone, Debug, Default)]
pub struct Options {
    pub grid: TileSourceOptions,
    pub geometry: GeometryOptions,
}

/// How to cut geographic features into a geometry tile.
#[derive(Clone, Copy, Debug)]
pub struct GeometryOptions {
    pub tolerance: f64,
    pub buffer: u32,
    /// Whether a tile's features are cut at its buffer. Without it, a tile
    /// also keeps what lies past its buffer, up to about two tiles before
    /// its edges and one after them, which is also as far as a buffer
    /// reaches.
    pub clip: bool,
    pub wrap: bool,
}

impl Default for GeometryOptions {
    fn default() -> Self {
        Self { tolerance: 0.375, buffer: 128, clip: false, wrap: false }
    }
}

fn optional_member<'v, T>(
    value: &'v Convertible<'_>,
    name: &str,
    read: impl FnOnce(&Convertible<'v>) -> Option<T>,
) -> Result<Option<T>, String> {
    value.object_member(name).map(|member| read(&member).ok_or_else(|| format!("invalid {name}"))).transpose()
}

fn non_negative_u32(value: &Convertible<'_>) -> Option<u32> {
    let n = value.to_double()?;
    ((0.0..=f64::from(u32::MAX)).contains(&n) && n.fract() == 0.0).then_some(n as u32)
}

fn parse_bounds(value: &Convertible<'_>) -> Result<LatLngBounds, String> {
    if !value.is_array() || value.array_length() != 4 {
        return Err("bounds must be an array of 4 numbers".to_owned());
    }
    let [Some(west), Some(south), Some(east), Some(north)] = std::array::from_fn(|i| value.array_member(i).to_double())
    else {
        return Err("bounds must be an array of 4 numbers".to_owned());
    };
    let sw = LatLng::new(south, west).map_err(|e| e.message)?;
    let ne = LatLng::new(north, east).map_err(|e| e.message)?;
    if south > north || west > east {
        return Err("bounds southwest must be less than or equal to northeast".into());
    }
    Ok(LatLngBounds::hull(sw, ne))
}

impl Options {
    /// Applies a source's standard style members, leaving custom members to the provider.
    pub fn resolve(&self, kind: SourceKind, options_json: &str) -> Result<Self, String> {
        let value: serde_json::Value = serde_json::from_str(options_json).map_err(|e| e.to_string())?;
        let conv = Convertible::from(&value);
        if !conv.is_object() {
            return Err("source options must be a JSON object".into());
        }
        let mut options = self.clone();
        let grid = &mut options.grid;
        if let Some(n) = optional_member(&conv, "minzoom", Convertible::to_double)? {
            grid.zoom_range.min = zoom(n, "min_zoom").map_err(|e| e.message)?;
        }
        if let Some(n) = optional_member(&conv, "maxzoom", Convertible::to_double)? {
            grid.zoom_range.max = zoom(n, "max_zoom").map_err(|e| e.message)?;
        }
        if let Some(n) = optional_member(&conv, "tileSize", non_negative_u32)? {
            grid.tile_size = TileSourceOptions::tile_size(n).map_err(|e| e.message)?;
        }
        if let Some(scheme) = optional_member(&conv, "scheme", Convertible::to_string)? {
            grid.scheme = match scheme.as_str() {
                "xyz" => Scheme::Xyz,
                "tms" => Scheme::Tms,
                _ => return Err("expected xyz or tms tile scheme".into()),
            };
        }
        if let Some(bounds) = conv.object_member("bounds") {
            grid.bounds = Some(parse_bounds(&bounds)?);
        }
        if let Some(attribution) = optional_member(&conv, "attribution", Convertible::to_string)? {
            if attribution.contains('\0') {
                return Err("attribution must not contain NUL bytes".into());
            }
            grid.attribution = (!attribution.is_empty()).then_some(attribution);
        }
        if let Some(encoding) = optional_member(&conv, "encoding", Convertible::to_string)? {
            let factor = |name, default| -> Result<f32, String> {
                Ok(optional_member(&conv, name, Convertible::to_number)?.unwrap_or(default))
            };
            grid.dem_encoding = match encoding.as_str() {
                "mapbox" => RasterEncoding::Mapbox,
                "terrarium" => RasterEncoding::Terrarium,
                "custom" => RasterEncoding::Custom {
                    red_factor: factor("redFactor", 1.0)?,
                    green_factor: factor("greenFactor", 1.0)?,
                    blue_factor: factor("blueFactor", 1.0)?,
                    base_shift: factor("baseShift", 0.0)?,
                },
                _ => return Err("expected mapbox, terrarium, or custom encoding".into()),
            };
        }
        if let Some(n) = optional_member(&conv, "buffer", non_negative_u32)? {
            options.geometry.buffer = n;
        }
        if let Some(n) = optional_member(&conv, "tolerance", Convertible::to_double)? {
            options.geometry.tolerance = n;
        }
        if let Some(clip) = optional_member(&conv, "clip", Convertible::to_bool)? {
            options.geometry.clip = clip;
        }
        if let Some(wrap) = optional_member(&conv, "wrap", Convertible::to_bool)? {
            options.geometry.wrap = wrap;
        }
        options.check(kind == SourceKind::Geometry || conv.object_member("buffer").is_some()).map_err(|e| e.message)?;
        Ok(options)
    }

    /// Checks the grid and the scaled GeoJSON buffer before registration.
    pub fn validate(&self, kind: SourceKind) -> Result<(), Error> {
        self.check(kind == SourceKind::Geometry)
    }

    fn check(&self, check_buffer: bool) -> Result<(), Error> {
        self.grid.validate()?;
        if check_buffer {
            let max = u32::from(u16::MAX) / (constants::EXTENT as u32 / u32::from(self.grid.tile_size));
            if self.geometry.buffer > max {
                return Err(Error::invalid_argument(format!(
                    "buffer must be at most {max} for a tile_size of {}",
                    self.grid.tile_size
                )));
            }
        }
        if !self.geometry.tolerance.is_finite() || self.geometry.tolerance < 0.0 {
            return Err(Error::invalid_argument("tolerance must be finite and non-negative"));
        }
        Ok(())
    }
}

pub fn zoom(value: f64, name: &str) -> Result<u8, Error> {
    if (0.0..=32.0).contains(&value) && value.fract() == 0.0 {
        Ok(value as u8)
    } else {
        Err(Error::invalid_argument(format!("{name} must be an integer within [0, 32]")))
    }
}

/// A tile as supplied by its provider.
pub enum Response<'a> {
    GeoJson(&'a str),
    Mvt(&'a [u8]),
    Mlt(&'a [u8]),
    Image(&'a [u8]),
    Empty,
}

/// Accepts a tile of the registered kind. Geographic features are cut on the worker pool.
pub fn deliver(
    request: TileRequest,
    kind: SourceKind,
    options: &Options,
    response: Response<'_>,
    times: TileTimes,
) -> Result<(), Error> {
    let reply = match (kind, response) {
        (_, Response::Empty) | (SourceKind::Geometry, Response::Mvt([]) | Response::Mlt([])) => TileReply::Empty,
        (SourceKind::Geometry, Response::GeoJson(json)) => {
            let geojson = parse_tile_geojson(json)?;
            let geometry = options.geometry;
            let size = options.grid.tile_size;
            request.build(times, move |req| {
                let features = tile_features(geojson, &req.canonical(), &geometry, size, req.world());
                TileReply::Data(mln_engine::source::TilePayload::Geometry(TileData::Features(Arc::new(features))))
            });
            return Ok(());
        }
        (SourceKind::Geometry, Response::Mvt(bytes)) => TileReply::Data(mln_engine::source::TilePayload::Geometry(
            TileData::Mvt(MvtTile::new(Arc::new(bytes.to_vec()))),
        )),
        (SourceKind::Geometry, Response::Mlt(bytes)) => TileReply::Data(mln_engine::source::TilePayload::Geometry(
            TileData::Mlt(MltTile::new(Arc::new(bytes.to_vec()))),
        )),
        (_, Response::Image([])) => return Err(Error::invalid_argument("image bytes must not be empty")),
        (SourceKind::Raster | SourceKind::RasterDem, Response::Image(bytes)) => {
            TileReply::Data(mln_engine::source::TilePayload::Image(Arc::new(bytes.to_vec())))
        }
        _ => return Err(Error::invalid_argument("tile format does not match source kind")),
    };
    request.deliver(reply, times);
    Ok(())
}

/// Cuts `geojson` for `tile_id` in the world square of `world`.
fn tile_features(
    geojson: GeoJson,
    tile_id: &CanonicalTileID,
    options: &GeometryOptions,
    tile_size: u16,
    world: &WorldMapping,
) -> TileFeatures {
    if !matches!(&geojson, GeoJson::FeatureCollection(c) if !c.features.is_empty()) {
        return TileFeatures::new();
    }
    let features = match mln_style::feature::geojson::features(geojson) {
        Ok(features) => features,
        Err(e) => {
            tracing::error!(target: super::geojson::GENERAL, error = %e, "Invalid plugin source GeoJSON tile data");
            return TileFeatures::new();
        }
    };
    let scale = f64::from(constants::EXTENT / i32::from(tile_size.max(1)));
    let tile_options = tile::TileOptions {
        extent: constants::EXTENT as u16,
        buffer: (scale * f64::from(options.buffer)).round() as u16,
        tolerance: scale * options.tolerance,
        ..Default::default()
    };
    let wrap = options.wrap && world.wraps();
    let features = features_to_world(features, world);
    tile::cut_tile(&features, tile_id.z, tile_id.x, tile_id.y, &tile_options, wrap, options.clip)
}

/// Parses UTF-8 GeoJSON text (`FeatureCollection`, Feature, or Geometry) into a
/// `FeatureCollection`.
fn parse_tile_geojson(json: &str) -> Result<GeoJson, Error> {
    if json.is_empty() {
        return Err(Error::invalid_argument("GeoJSON data must not be empty"));
    }
    let geojson: GeoJson = serde_json::from_str(json).map_err(|error| {
        let what = if error.is_data() { "invalid" } else { "not valid JSON" };
        Error::invalid_argument(format!("GeoJSON data is {what}: {error}"))
    })?;
    Ok(match geojson {
        GeoJson::FeatureCollection(_) => geojson,
        GeoJson::Feature(feature) => GeoJson::from(vec![feature]),
        GeoJson::Geometry(geometry) => GeoJson::from(vec![geojson::Feature::from(geometry)]),
    })
}

#[cfg(test)]
mod tests {
    use mln_style::range::Range;

    use super::*;

    fn box_from_the_host() -> GeoJson {
        r#"{"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {},
            "geometry": {"type": "Polygon", "coordinates": [[[0, 20], [20, 20], [20, 40], [0, 40], [0, 20]]]}}]}"#
            .parse()
            .unwrap()
    }

    fn box_corners(features: &TileFeatures) -> [(i16, i16); 2] {
        let [feature] = &features[..] else { panic!("one feature: {features:?}") };
        let Some(geo_types::Geometry::Polygon(polygon)) = &feature.geometry else { panic!("a polygon") };
        let ring = &polygon.exterior().0;
        let (xs, ys) = (ring.iter().map(|c| c.x), ring.iter().map(|c| c.y));
        [(xs.clone().min().unwrap(), ys.clone().min().unwrap()), (xs.max().unwrap(), ys.max().unwrap())]
    }

    #[test]
    fn the_hosts_geojson_is_cut_in_the_world_square_of_a_registered_projection() {
        let identity = WorldMapping::new(Arc::new(mln_style::crs::Crs::identity()));
        let root = CanonicalTileID::new(0, 0, 0);

        let tile = tile_features(box_from_the_host(), &root, &GeometryOptions::default(), 512, &identity);
        assert_eq!([(4096, 2276), (5006, 3186)], box_corners(&tile));

        let tile =
            tile_features(box_from_the_host(), &root, &GeometryOptions::default(), 512, &WorldMapping::default());
        assert_eq!([(4096, 3101), (4551, 3631)], box_corners(&tile));
    }

    #[test]
    fn style_json_overrides_validate_and_override_defaults() {
        let mut defaults = Options::default();
        defaults.grid.attribution = Some("Default".to_owned());
        let resolve = |json| defaults.resolve(SourceKind::Geometry, json);
        let resolved = resolve(
            r#"{"type":"custom","minzoom":2,"maxzoom":10,"tileSize":256,"scheme":"tms","bounds":[-10,-20,30,40],"attribution":"Override","buffer":64,"tolerance":0.5,"clip":true,"wrap":true,"extra_param":42}"#,
        )
        .unwrap();
        assert_eq!(resolved.grid.zoom_range, Range::new(2, 10));
        assert_eq!(resolved.grid.tile_size, 256);
        assert_eq!(resolved.grid.scheme, Scheme::Tms);
        assert!(resolved.grid.bounds.is_some());
        assert_eq!(resolved.grid.attribution.as_deref(), Some("Override"));
        assert_eq!(resolved.geometry.buffer, 64);
        assert_eq!(resolved.geometry.tolerance, 0.5);
        assert!(resolved.geometry.clip);
        assert!(resolved.geometry.wrap);

        // Malformed values are rejected with clear errors.
        assert!(resolve(r#"{"minzoom":10,"maxzoom":4}"#).is_err());
        assert!(resolve(r#"{"tileSize":300}"#).is_err());
        assert!(resolve(r#"{"scheme":"bogus"}"#).is_err());
        assert!(resolve(r#"{"bounds":[1,2,3]}"#).is_err());
        assert!(resolve(r#"{"bounds":[10,10,-10,-10]}"#).is_err());
        assert!(resolve(r#"{"encoding":"invalid"}"#).is_err());
        assert!(resolve(r#"{"tileSize":256,"buffer":70000}"#).is_err());
        assert!(resolve(r#"{"tolerance":-1}"#).is_err());
        assert!(resolve(r#"{"clip":"yes"}"#).is_err());
        assert!(resolve(r#"{"wrap":1}"#).is_err());

        let custom_dem = defaults
            .resolve(
                SourceKind::RasterDem,
                r#"{"encoding":"custom","redFactor":6553.6,"greenFactor":25.6,"blueFactor":0.1,"baseShift":10000}"#,
            )
            .unwrap();
        assert_eq!(
            custom_dem.grid.dem_encoding,
            RasterEncoding::Custom { red_factor: 6553.6, green_factor: 25.6, blue_factor: 0.1, base_shift: 10000.0 }
        );
    }
}
