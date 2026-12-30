use std::str::FromStr;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Duration;

use mln_style::crs::TileMatrixSet;
use mln_style::string::to_string_double;
use mln_style::tileset::Scheme;

use crate::storage::chrono::Timestamp;
use crate::storage::response::{Caching, Data, Response};
use crate::storage::token::replace_tokens;
use crate::text::font_stack::{FontStack, font_stack_to_string};

/// Token that may appear in a tile URL template.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TileTemplateToken {
    Z,
    X,
    Y,
    Quadkey,
    Bbox,
    BboxEpsg3857,
    Prefix,
    Ratio,
}

impl FromStr for TileTemplateToken {
    type Err = ();

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "z" => Ok(Self::Z),
            "x" => Ok(Self::X),
            "y" => Ok(Self::Y),
            "quadkey" => Ok(Self::Quadkey),
            "bbox" => Ok(Self::Bbox),
            "bbox-epsg-3857" => Ok(Self::BboxEpsg3857),
            "prefix" => Ok(Self::Prefix),
            "ratio" => Ok(Self::Ratio),
            _ => Err(()),
        }
    }
}

/// The kind of a resource. The values are stored in the offline database.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Kind {
    Unknown = 0,
    Style,
    Source,
    Tile,
    Glyphs,
    SpriteImage,
    SpriteJSON,
    Image,
    /// A file that a plugin layer type loads, named by one of its resource
    /// properties.
    Plugin,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Priority {
    #[default]
    Regular,
    Low,
}

/// Where a request stands among the waiting requests of its [`Priority`]:
/// a file source that makes requests wait starts the one with the lowest
/// value first, and those with the same value in the order they came.
///
/// A clone shares the value, so whoever made a request can change where it
/// stands while it waits, through the [`Resource`] it kept. A request that
/// has started isn't affected.
#[derive(Clone, Debug, Default)]
pub struct RequestOrder(Arc<AtomicU32>);

impl RequestOrder {
    #[must_use]
    pub fn get(&self) -> u32 {
        self.0.load(Ordering::Relaxed)
    }

    pub(crate) fn set(&self, order: u32) {
        self.0.store(order, Ordering::Relaxed);
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Usage {
    #[default]
    Online,
    Offline,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum StoragePolicy {
    #[default]
    Permanent,
    Volatile,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TileData {
    pub url_template: String,
    pub(crate) pixel_ratio: u8,
    pub x: u32,
    pub y: u32,
    pub z: u8,
    pub format: TileFormat,
}

/// The identity of a tile in the ambient caches and offline regions: two
/// tile resources with equal keys share one stored copy.
#[cfg(has_ambient_cache)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TileKey<'a> {
    /// The tileset's URL template, or the tile's own URL when the template,
    /// pixel ratio and coordinates don't decide what the URL fetches: for a
    /// `{bbox}` template, whose box is in the tile matrix set of the map's
    /// world, and for an empty template.
    pub(crate) template: &'a str,
    pub(crate) pixel_ratio: u8,
    pub(crate) x: u32,
    pub(crate) y: u32,
    pub(crate) z: u8,
    pub(crate) format: TileFormat,
}

/// What a tile's data is, which decides the media types that an HTTP
/// request for it accepts and distinguishes cached tile representations.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TileFormat {
    /// A Mapbox Vector Tile.
    Mvt,
    /// A MapLibre Tile.
    Mlt,
    /// An image: a raster or raster-dem tile.
    Image,
}

/// Where a resource may be loaded from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LoadingMethod {
    /// From the cache only.
    CacheOnly,
    /// From the network only.
    NetworkOnly,
    /// From the cache or the network.
    All,
}

impl LoadingMethod {
    /// Whether the resource may come from the cache.
    #[must_use]
    pub fn allows_cache(self) -> bool {
        matches!(self, LoadingMethod::CacheOnly | LoadingMethod::All)
    }

    /// Whether the resource may come from the network.
    #[must_use]
    pub fn allows_network(self) -> bool {
        matches!(self, LoadingMethod::NetworkOnly | LoadingMethod::All)
    }
}

/// A previously cached copy being revalidated: its HTTP validators, caching
/// rules, and any `must-revalidate` bytes held back until a 304 confirms them.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Prior {
    pub modified: Option<Timestamp>,
    pub etag: Option<String>,
    pub caching: Caching,
    /// Stale bytes held back for `must-revalidate` until a 304 Not Modified
    /// confirms them; `None` when the requester already holds a usable copy.
    pub withheld: Option<Data>,
}

impl Prior {
    /// Builds prior metadata from a usable copy that the requester already has.
    #[must_use]
    pub fn from_response(response: &Response) -> Self {
        Prior { modified: response.modified, etag: response.etag.clone(), caching: response.caching, withheld: None }
    }

    /// Builds prior metadata for a copy withheld from the requester until the
    /// server confirms it with 304 Not Modified.
    #[must_use]
    pub fn withholding(response: &Response) -> Self {
        Prior {
            modified: response.modified,
            etag: response.etag.clone(),
            caching: response.caching,
            withheld: response.data().cloned(),
        }
    }
}

/// A request for a resource: what to load, from where, and how.
#[derive(Clone, Debug)]
pub struct Resource {
    pub kind: Kind,
    pub loading_method: LoadingMethod,
    pub usage: Usage,
    pub priority: Priority,
    /// Zero, ahead of every request that sets it, unless the requester says
    /// otherwise.
    pub order: RequestOrder,
    pub url: String,

    /// Includes auxiliary data if this is a tile request.
    pub tile_data: Option<TileData>,

    pub data_range: Option<(u64, u64)>,
    /// The cached copy being revalidated, if any.
    pub prior: Option<Prior>,
    pub minimum_update_interval: Duration,
    pub storage_policy: StoragePolicy,
}

/// Row `y` of zoom `z` counted from the other edge of the zoom's rows: the
/// TMS scheme counts rows from the bottom, XYZ from the top. A zoom above 32
/// leaves the row as it is.
pub(crate) fn flipped_row(y: u32, z: u8) -> u32 {
    if z > 32 {
        return y;
    }
    ((1u64 << u32::from(z)) - 1).wrapping_sub(u64::from(y)) as u32
}

fn quad_key(x: u32, y: u32, z: u8) -> String {
    (0..u32::from(z)).rev().map(|bit| char::from(b'0' + quadrant(x, y, bit))).collect()
}

/// The quadrant of tile `x`, `y` at its `bit`: 1 for the column's bit, plus
/// 2 for the row's. Bits past a `u32`'s are 0.
fn quadrant(x: u32, y: u32, bit: u32) -> u8 {
    let set = |v: u32| v.checked_shr(bit).is_some_and(|v| v & 1 != 0);
    u8::from(set(x)) + 2 * u8::from(set(y))
}

/// The box of the tile in column `x` and row `y`, counted from the top, at
/// zoom `z` of `tile_matrix_set`, in its units, y up: `minX,minY,maxX,maxY`.
fn tile_bbox_in(tile_matrix_set: &TileMatrixSet, x: u32, y: u32, z: u8) -> String {
    let tiles = 2f64.powi(i32::from(z));
    let tile_extent = tile_matrix_set.extent_at_zoom0 / tiles;
    let grid_min_x = tile_matrix_set.origin.x;
    let grid_max_y = tile_matrix_set.origin.y;
    let grid_min_y = grid_max_y - tile_matrix_set.extent_at_zoom0;
    let row_from_bottom = tiles - f64::from(y) - 1.0;
    [
        grid_min_x + f64::from(x) * tile_extent,
        grid_min_y + row_from_bottom * tile_extent,
        grid_min_x + (f64::from(x) + 1.0) * tile_extent,
        grid_min_y + (row_from_bottom + 1.0) * tile_extent,
    ]
    .map(to_string_double)
    .join(",")
}

/// How the tokens of a tile URL template address a tile: the scheme its
/// `{y}` counts rows in, and the tile matrix set of the map's world, whose
/// units its `{bbox}` is in. A [`Scheme`] converts to the addressing in
/// [`TileMatrixSet::WEB_MERCATOR`], the grid of Mercator and the globe.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TileAddressing {
    pub scheme: Scheme,
    pub tile_matrix_set: TileMatrixSet,
}

impl From<Scheme> for TileAddressing {
    fn from(scheme: Scheme) -> Self {
        TileAddressing { scheme, tile_matrix_set: TileMatrixSet::WEB_MERCATOR }
    }
}

fn sprite_url(base: &str, pixel_ratio: f32, extension: &str) -> String {
    let fragment = base.find('#').unwrap_or(base.len());
    let query = base.find('?').filter(|&query| query < fragment);
    let path_end = query.unwrap_or(fragment);
    let suffix = if pixel_ratio > 1.0 { "@2x" } else { "" };
    format!("{}{suffix}{extension}{}", &base[..path_end], query.map_or("", |query| &base[query..fragment]))
}

fn encode_font_stack(font_stack: &FontStack) -> String {
    encode_component(&font_stack_to_string(font_stack))
}

pub(crate) fn encode_component(value: &str) -> String {
    let hex = b"0123456789abcdef";
    let mut encoded = String::new();
    for byte in value.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~') {
            encoded.push(byte as char);
        } else {
            encoded.push('%');
            encoded.push(hex[(byte >> 4) as usize] as char);
            encoded.push(hex[(byte & 0x0f) as usize] as char);
        }
    }
    encoded
}

impl Resource {
    pub(crate) fn new(kind: Kind, url: impl Into<String>) -> Self {
        Self::with_tile_data(kind, url, None, LoadingMethod::All)
    }

    pub(crate) fn with_tile_data(
        kind: Kind,
        url: impl Into<String>,
        tile_data: Option<TileData>,
        loading_method: LoadingMethod,
    ) -> Self {
        Resource {
            kind,
            loading_method,
            usage: Usage::Online,
            priority: Priority::Regular,
            order: RequestOrder::default(),
            url: url.into(),
            tile_data,
            data_range: None,
            prior: None,
            minimum_update_interval: Duration::ZERO,
            storage_policy: StoragePolicy::Permanent,
        }
    }

    /// Takes the validators and caching rules of `response`, a copy of the
    /// resource, as the prior copy's. The requester has that copy, so no data
    /// waits for it.
    pub fn set_prior(&mut self, response: &Response) {
        self.prior = Some(Prior::from_response(response));
    }

    /// Takes `response` as a withheld prior copy so a 304 Not Modified can
    /// deliver its bytes.
    pub fn withhold_prior(&mut self, response: &Response) {
        self.prior = Some(Prior::withholding(response));
    }

    #[cfg(any(test, has_ambient_cache))]
    pub(crate) fn set_priority(&mut self, p: Priority) {
        self.priority = p;
    }

    #[cfg(has_cache_database)]
    pub(crate) fn set_usage(&mut self, u: Usage) {
        self.usage = u;
    }

    /// The key that caches store this tile under, or `None` for a resource
    /// that isn't a tile with its address, which they store by its URL.
    #[cfg(has_ambient_cache)]
    pub(crate) fn tile_key(&self) -> Option<TileKey<'_>> {
        let tile = self.tile_data.as_ref().filter(|_| self.kind == Kind::Tile)?;
        let template = if tile.url_template.is_empty() || tile.url_template.contains("{bbox") {
            self.url.as_str()
        } else {
            tile.url_template.as_str()
        };
        Some(TileKey { template, pixel_ratio: tile.pixel_ratio, x: tile.x, y: tile.y, z: tile.z, format: tile.format })
    }

    #[must_use]
    pub fn style(url: &str) -> Resource {
        Resource::new(Kind::Style, url)
    }

    #[must_use]
    pub fn source(url: &str) -> Resource {
        Resource::new(Kind::Source, url)
    }

    #[must_use]
    pub fn image(url: &str) -> Resource {
        Resource::new(Kind::Image, url)
    }

    /// A file that a plugin layer type loads.
    #[must_use]
    pub fn plugin(url: &str) -> Resource {
        Resource::new(Kind::Plugin, url)
    }

    #[must_use]
    pub fn sprite_image(base: &str, pixel_ratio: f32) -> Resource {
        Resource::new(Kind::SpriteImage, sprite_url(base, pixel_ratio, ".png"))
    }

    #[must_use]
    pub fn sprite_json(base: &str, pixel_ratio: f32) -> Resource {
        Resource::new(Kind::SpriteJSON, sprite_url(base, pixel_ratio, ".json"))
    }

    #[must_use]
    pub fn glyphs(url_template: &str, font_stack: &FontStack, glyph_range: (u16, u16)) -> Resource {
        Resource::new(
            Kind::Glyphs,
            replace_tokens(url_template, |token: &str| -> Option<String> {
                if token == "fontstack" {
                    Some(encode_font_stack(font_stack))
                } else if token == "range" {
                    Some(format!("{}-{}", glyph_range.0, glyph_range.1))
                } else {
                    None
                }
            }),
        )
    }

    #[must_use]
    pub(crate) fn font_face(url: &str) -> Resource {
        Resource::new(Kind::Glyphs, url)
    }

    /// The request of tile `x`, `y` at zoom `z` of a tileset whose URL
    /// template is `url_template`. `addressing` is the tileset's
    /// [`Scheme`], or a [`TileAddressing`] that also names the tile matrix
    /// set of the map's world, which `{bbox}` gives the tile's box in, as
    /// `{bbox-epsg-3857}` gives it in [`TileMatrixSet::WEB_MERCATOR`]. The
    /// TMS scheme flips `{y}`; both boxes stay the box of the tile that `y`
    /// names.
    #[must_use]
    #[expect(
        clippy::too_many_arguments,
        reason = "the tileset's template, the tile and its tileset's addressing and format"
    )]
    pub fn tile(
        url_template: &str,
        pixel_ratio: f32,
        x: u32,
        y: u32,
        z: u8,
        addressing: impl Into<TileAddressing>,
        format: TileFormat,
        loading_method: LoadingMethod,
    ) -> Resource {
        let TileAddressing { scheme, tile_matrix_set } = addressing.into();
        let supports_ratio = url_template.contains("{ratio}");
        let row = y;
        let y = if scheme == Scheme::Tms { flipped_row(y, z) } else { y };
        let hex = b"0123456789abcdef";
        let url = replace_tokens(url_template, |token: &str| -> Option<String> {
            token.parse::<TileTemplateToken>().ok().map(|token| match token {
                TileTemplateToken::Z => z.to_string(),
                TileTemplateToken::X => x.to_string(),
                TileTemplateToken::Y => y.to_string(),
                TileTemplateToken::Quadkey => quad_key(x, y, z),
                TileTemplateToken::Bbox => tile_bbox_in(&tile_matrix_set, x, row, z),
                TileTemplateToken::BboxEpsg3857 => tile_bbox_in(&TileMatrixSet::WEB_MERCATOR, x, row, z),
                TileTemplateToken::Prefix => {
                    [hex[(x % 16) as usize] as char, hex[(y % 16) as usize] as char].iter().collect()
                }
                TileTemplateToken::Ratio => {
                    if pixel_ratio > 1.0 {
                        "@2x".to_owned()
                    } else {
                        String::new()
                    }
                }
            })
        });
        Resource::with_tile_data(
            Kind::Tile,
            url,
            Some(TileData {
                url_template: url_template.to_owned(),
                pixel_ratio: if supports_ratio && pixel_ratio > 1.0 { 2 } else { 1 },
                x,
                y,
                z,
                format,
            }),
            loading_method,
        )
    }
}

#[cfg(test)]
mod tests {
    use approx::assert_abs_diff_eq;

    use super::*;

    /// A tile's URL fills in its template's tokens, and the tile keeps its
    /// address: its row as the scheme counts it, and the map's pixel ratio
    /// only for a template that asks for one, else 1.
    #[test]
    fn a_tile_url_fills_in_its_template() {
        let mercator_box = "-20037508.342789244,0,0,20037508.342789244";
        #[rustfmt::skip]
        let cases = [
            ("http://example.com/{z}/{x}/{y}{ratio}.png", (1, 2, 3), 2.0, Scheme::Xyz, "http://example.com/3/1/2@2x.png".to_owned(), 2, 2),
            ("http://example.com/{z}/{x}/{y}{ratio}.png", (1, 2, 3), 2.0, Scheme::Tms, "http://example.com/3/1/5@2x.png".to_owned(), 5, 2),
            ("http://example.com/{z}/{x}/{y}{ratio}.png", (1, 2, 3), 1.0, Scheme::Xyz, "http://example.com/3/1/2.png".to_owned(), 2, 1),
            ("http://example.com/{prefix}/{z}/{x}/{y}.mvt", (1, 2, 3), 2.0, Scheme::Xyz, "http://example.com/12/3/1/2.mvt".to_owned(), 2, 1),
            ("http://example.com/{quadkey}.png", (0, 0, 1), 2.0, Scheme::Xyz, "http://example.com/0.png".to_owned(), 0, 1),
            ("http://example.com/{quadkey}.png", (0, 0, 2), 2.0, Scheme::Xyz, "http://example.com/00.png".to_owned(), 0, 1),
            ("http://example.com/{quadkey}.png", (1, 1, 2), 2.0, Scheme::Xyz, "http://example.com/03.png".to_owned(), 1, 1),
            ("http://example.com/{quadkey}.png", (29, 3, 6), 2.0, Scheme::Xyz, "http://example.com/011123.png".to_owned(), 3, 1),
            ("http://example.com/{quadkey}.png", (22914, 52870, 17), 2.0, Scheme::Xyz, "http://example.com/02301322130000230.png".to_owned(), 52870, 1),
            ("http://example.com/?bbox={bbox-epsg-3857}", (0, 0, 1), 2.0, Scheme::Xyz, format!("http://example.com/?bbox={mercator_box}"), 0, 1),
            ("http://example.com/?bbox={bbox}", (0, 0, 1), 2.0, Scheme::Xyz, format!("http://example.com/?bbox={mercator_box}"), 0, 1),
        ];
        for (template, (x, y, z), map_ratio, scheme, url, stored_y, pixel_ratio) in cases {
            let resource = Resource::tile(template, map_ratio, x, y, z, scheme, TileFormat::Mvt, LoadingMethod::All);
            assert_eq!((Kind::Tile, url.as_str()), (resource.kind, resource.url.as_str()), "{template} {x}/{y}/{z}");
            let tile = resource.tile_data.as_ref().unwrap();
            let address = (tile.url_template.as_str(), tile.pixel_ratio, tile.x, tile.y, tile.z);
            assert_eq!((template, pixel_ratio, x, stored_y, z), address, "{template} {x}/{y}/{z}");
        }
    }

    /// The URL of tile `x`, `y` at zoom `z` of `url` in the identity
    /// projection's tile matrix set, whose root tile spans -90 to 90.
    fn identity_tile_url(url: &str, x: u32, y: u32, z: u8, scheme: Scheme) -> String {
        let tile_matrix_set = TileMatrixSet::new(mln_style::crs::CrsPoint::new(-90.0, 90.0), 180.0);
        let addressing = TileAddressing { scheme, tile_matrix_set };
        Resource::tile(url, 1.0, x, y, z, addressing, TileFormat::Image, LoadingMethod::All).url
    }

    /// Zoom 32 flips unsigned `u32` rows cleanly; zooms past 32 leave the row
    /// as it is, and a quadkey's digits past a `u32`'s bits are 0.
    #[test]
    fn rows_and_quadkeys_at_high_zooms() {
        let deep = format!("{}1", "0".repeat(33));
        for (template, (x, y, z), scheme, url) in [
            ("{y}", (0, 0, 31), Scheme::Tms, "2147483647".to_owned()),
            ("{y}", (0, 5, 32), Scheme::Tms, "4294967290".to_owned()),
            ("{x}/{y}", (2_147_483_648, 2_147_483_648, 32), Scheme::Xyz, "2147483648/2147483648".to_owned()),
            ("{y}", (0, 5, 33), Scheme::Tms, "5".to_owned()),
            ("{y}", (0, 5, u8::MAX), Scheme::Tms, "5".to_owned()),
            ("{quadkey}", (1, 0, 34), Scheme::Xyz, deep),
        ] {
            assert_eq!(identity_tile_url(template, x, y, z, scheme), url, "{template} at {x}/{y}/{z}");
        }
    }

    /// `{bbox}` is the tile's box in the tile matrix set of the map's
    /// projection; `{bbox-epsg-3857}` is always in EPSG:3857 meters.
    #[test]
    fn tile_bbox_in_a_registered_projections_tile_matrix_set() {
        let t = "http://example.com/?bbox={bbox}";
        assert_eq!("http://example.com/?bbox=0,0,90,90", identity_tile_url(t, 1, 0, 1, Scheme::Xyz));
        assert_eq!("http://example.com/?bbox=-90,-90,0,0", identity_tile_url(t, 0, 1, 1, Scheme::Xyz));
        assert_eq!("http://example.com/?bbox=45,-90,90,-45", identity_tile_url(t, 3, 3, 2, Scheme::Xyz));
        // `{bbox-epsg-3857}` is in EPSG:3857 meters in any projection.
        assert_eq!(
            "http://example.com/?bbox=-20037508.342789244,0,0,20037508.342789244",
            identity_tile_url("http://example.com/?bbox={bbox-epsg-3857}", 0, 0, 1, Scheme::Xyz)
        );
    }

    /// The TMS scheme flips only `{y}`: `{bbox}` stays the box of the tile.
    #[test]
    fn tms_flips_only_y_and_bbox_stays_the_box_of_the_tile() {
        let url = identity_tile_url("http://example.com/{y}?bbox={bbox}", 1, 0, 1, Scheme::Tms);
        assert_eq!("http://example.com/1?bbox=0,0,90,90", url);
    }

    /// `{bbox}` is the tile's box in the tile matrix set of the map's world,
    /// Web Mercator's on Mercator, from the tile's own row in either scheme:
    /// its origin plus the tile's column and row times its extent. A box
    /// whose numbers aren't exact in binary may round differently in its
    /// last bits: the tolerance scales with the zoom 0 extent.
    #[test]
    fn a_tiles_bbox_is_its_box_in_the_tile_matrix_set() {
        let expect_bbox = |tile_matrix_set: TileMatrixSet, (x, y, z), scheme, path: &str, box_: [f64; 4]| {
            let addressing = TileAddressing { scheme, tile_matrix_set };
            let template = "http://example.com/{z}/{x}/{y}?bbox={bbox}";
            let url = Resource::tile(template, 1.0, x, y, z, addressing, TileFormat::Image, LoadingMethod::All).url;
            let prefix = format!("http://example.com/{path}?bbox=");
            let numbers = url.strip_prefix(&prefix).unwrap_or_else(|| panic!("{url}"));
            let numbers: Vec<f64> = numbers.split(',').map(|number| number.parse().unwrap()).collect();
            let extent = tile_matrix_set.extent_at_zoom0;
            assert_eq!(4, numbers.len(), "{url}");
            for (expected, actual) in box_.iter().zip(&numbers) {
                assert_abs_diff_eq!(expected, actual, epsilon = extent * 1e-15);
            }
        };
        let (xyz, tms) = (Scheme::Xyz, Scheme::Tms);

        let mercator = TileMatrixSet::WEB_MERCATOR;
        expect_bbox(mercator, (0, 0, 1), xyz, "1/0/0", [-20_037_508.342_789_244, 0.0, 0.0, 20_037_508.342_789_244]);
        let box_ = [-9_783.939_620_502_293, 6_721_566.519_285_258, 0.0, 6_731_350.458_905_76];
        expect_bbox(mercator, (2047, 1360, 12), xyz, "12/2047/1360", box_);
        expect_bbox(mercator, (2047, 1360, 12), tms, "12/2047/2735", box_);

        // NZTM2000Quad's corners are not whole meters.
        let nztm2000_quad =
            TileMatrixSet::new(mln_style::crs::CrsPoint::new(-3_260_586.728_4, 10_438_190.165_2), 10_018_754.171_4);
        let box_ = [1_122_618.221_587_5, 4_176_468.808_075_001, 1_748_790.357_299_999_8, 4_802_640.943_787_501];
        expect_bbox(nztm2000_quad, (7, 9, 4), xyz, "4/7/9", box_);
        expect_bbox(nztm2000_quad, (7, 9, 4), tms, "4/7/6", box_);

        // Every number here is exact in binary, and so are the strings.
        let identity = TileMatrixSet::new(mln_style::crs::CrsPoint::new(-90.0, 90.0), 180.0);
        let url = |tile_matrix_set, (x, y, z), scheme| {
            let addressing = TileAddressing { scheme, tile_matrix_set };
            let template = "http://example.com/{z}/{x}/{y}?bbox={bbox}";
            Resource::tile(template, 1.0, x, y, z, addressing, TileFormat::Image, LoadingMethod::All).url
        };
        assert_eq!("http://example.com/1/1/0?bbox=0,0,90,90", url(identity, (1, 0, 1), xyz));
        assert_eq!("http://example.com/1/1/1?bbox=0,0,90,90", url(identity, (1, 0, 1), tms));
        let epsg3413 = TileMatrixSet::new(mln_style::crs::CrsPoint::new(-4_194_304.0, 4_194_304.0), 8_388_608.0);
        assert_eq!("http://example.com/4/7/6?bbox=-524288,-1048576,0,-524288", url(epsg3413, (7, 9, 4), tms));
    }

    #[test]
    fn a_glyph_url_names_its_percent_encoded_font_stack_and_range() {
        let template = "http://example.com/{fontstack}/{range}";
        let resource = Resource::glyphs(template, &vec!["stack".to_owned()], (0, 255));
        assert_eq!((Kind::Glyphs, "http://example.com/stack/0-255"), (resource.kind, resource.url.as_str()));
        let resource = Resource::glyphs(template, &vec!["Open Sans".to_owned(), "cø".to_owned()], (0, 255));
        assert_eq!("http://example.com/Open%20Sans%2cc%c3%b8/0-255", resource.url);
    }

    /// A sprite's URL takes its pixel ratio and extension before the query,
    /// and drops the fragment.
    #[test]
    fn a_sprite_url_takes_its_ratio_and_extension_before_the_query() {
        let cases = [
            ("http://example.com/sprite", "http://example.com/sprite@2x.png", "http://example.com/sprite@2x.json"),
            (
                "http://example.com/sprite?query=true",
                "http://example.com/sprite@2x.png?query=true",
                "http://example.com/sprite@2x.json?query=true",
            ),
            (
                "http://example.com/sprite?query=true#fragment",
                "http://example.com/sprite@2x.png?query=true",
                "http://example.com/sprite@2x.json?query=true",
            ),
            (
                "http://example.com/sprite#fragment?ignored=true",
                "http://example.com/sprite@2x.png",
                "http://example.com/sprite@2x.json",
            ),
        ];
        for (url, image, json) in cases {
            let resource = Resource::sprite_image(url, 2.0);
            assert_eq!((Kind::SpriteImage, image), (resource.kind, resource.url.as_str()), "{url}");
            let resource = Resource::sprite_json(url, 2.0);
            assert_eq!((Kind::SpriteJSON, json), (resource.kind, resource.url.as_str()), "{url}");
        }
    }
}
