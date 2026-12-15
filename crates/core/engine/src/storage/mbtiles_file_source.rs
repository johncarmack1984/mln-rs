// The database work runs on a thread pool. Needs the `sqlite-cache` feature.
//
// A database that doesn't open or query and data that doesn't decompress
// answer the request with an `Other` error carrying the message.

use std::path::Path;
use std::sync::Arc;

use parking_lot::Mutex;
use rusqlite::types::ValueRef;
use rusqlite::{Connection, OpenFlags, params};
use serde_json::{Map, Value, json};

use crate::exec::pool::Pool;
use crate::lru::Lru;
use crate::storage::archive_tilejson::archive_tilejson;
use crate::storage::chrono::Timestamp;
use crate::storage::compression::{decompress, is_compressed};
use crate::storage::constants::MBTILES_PROTOCOL;
use crate::storage::file_source::FileSource;
use crate::storage::local_file_request::{decode_url_path, path_from_utf8};
use crate::storage::request::Responder;
use crate::storage::resource::{Kind, Resource, flipped_row};
use crate::storage::response::{Reason, ResourceError, Response};

const DB_CACHE_CAPACITY: usize = 32;

fn accepts_url(url: &str) -> bool {
    url.starts_with(MBTILES_PROTOCOL)
}

fn url_to_path(url: &str) -> Option<Vec<u8>> {
    let rest = url.strip_prefix(MBTILES_PROTOCOL)?;
    Some(decode_url_path(rest))
}

fn tile_url_to_path(url: &str) -> Option<Vec<u8>> {
    let rest = url.strip_prefix(MBTILES_PROTOCOL)?;
    let rest = rest.split_once('?').map_or(rest, |(path, _)| path);
    Some(decode_url_path(rest))
}

/// The `N` comma-separated numbers of a metadata value such as `bounds`.
fn numbers<const N: usize>(value: &str) -> Option<[f64; N]> {
    let numbers: Vec<f64> = value
        .split(',')
        .map(|number| number.trim().parse().ok().filter(|number: &f64| number.is_finite()))
        .collect::<Option<_>>()?;
    numbers.try_into().ok()
}

fn open_read_only(path: &Path) -> Result<Connection, String> {
    Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_URI)
        .map_err(|e| e.to_string())
}

/// A metadata value as text. The MBTiles spec makes values TEXT, but a
/// file's metadata table may store numbers.
fn metadata_text(value: ValueRef<'_>) -> String {
    match value {
        ValueRef::Null => String::new(),
        ValueRef::Integer(i) => i.to_string(),
        ValueRef::Real(r) => r.to_string(),
        ValueRef::Text(t) | ValueRef::Blob(t) => String::from_utf8_lossy(t).into_owned(),
    }
}

enum TileRow {
    Absent,
    Empty,
    Data(Vec<u8>),
}

/// Bounded cache of open read-only MBTiles connections, each guarded by its
/// own mutex so reads on distinct archives never serialize behind one lock.
struct Databases {
    db_cache: Mutex<Lru<Vec<u8>, Arc<Mutex<Connection>>>>,
}

impl Default for Databases {
    fn default() -> Self {
        Databases { db_cache: Mutex::new(Lru::with_capacity(DB_CACHE_CAPACITY)) }
    }
}

impl Databases {
    fn connection(&self, path: &[u8]) -> Result<Arc<Mutex<Connection>>, String> {
        let cached = self.db_cache.lock().get(path).cloned();
        if let Some(conn) = cached {
            return Ok(conn);
        }
        // Open outside the cache lock so concurrent reads on other archives
        // aren't blocked by filesystem/SQLite open latency.
        let file = path_from_utf8(path)?;
        let opened = open_read_only(&file)?;
        let mut cache = self.db_cache.lock();
        if let Some(conn) = cache.get(path).cloned() {
            return Ok(conn);
        }
        let conn = Arc::new(Mutex::new(opened));
        cache.try_insert(path.to_vec(), Arc::clone(&conn), 1);
        Ok(conn)
    }

    /// The TileJSON of an `.mbtiles` file. Runs on the worker pool.
    fn request_tilejson(resource: &Resource) -> Response {
        let Some(decoded) = url_to_path(&resource.url) else {
            return Response::error(ResourceError::new(
                Reason::Other,
                "MBTilesFileSource only supports absolute path urls",
            ));
        };
        let file = match path_from_utf8(&decoded) {
            Ok(file) => file,
            Err(message) => return Response::error(ResourceError::new(Reason::Other, message)),
        };
        if !file.is_absolute() {
            return Response::error(ResourceError::new(
                Reason::Other,
                "MBTilesFileSource only supports absolute path urls",
            ));
        }
        if matches!(std::fs::metadata(&file), Err(e) if e.kind() == std::io::ErrorKind::NotFound) {
            return Response::not_found(format!("path not found: {}", String::from_utf8_lossy(&decoded)));
        }

        match Self::tilejson(&file, &resource.url) {
            Ok(response) => response,
            Err(message) => Response::error(ResourceError::new(Reason::Other, message)),
        }
    }

    fn tilejson(file: &Path, url: &str) -> Result<Response, String> {
        let conn = open_read_only(file)?;

        // The metadata table's rows as strings, and the members of its `json`
        // row (such as `vector_layers`) on their own.
        let mut rows = Map::new();
        let mut json = Map::new();
        {
            let mut meta = conn.prepare("SELECT name, value FROM metadata").map_err(|e| e.to_string())?;
            let mut query = meta.query([]).map_err(|e| e.to_string())?;
            while let Some(row) = query.next().map_err(|e| e.to_string())? {
                let name = metadata_text(row.get_ref(0).map_err(|e| e.to_string())?);
                let value = metadata_text(row.get_ref(1).map_err(|e| e.to_string())?);
                if name == "json" {
                    if let Ok(Value::Object(members)) = serde_json::from_str(&value) {
                        json = members;
                    }
                } else {
                    rows.insert(name, Value::String(value));
                }
            }
        }
        let row = |name: &str| rows.get(name).and_then(Value::as_str);

        let format = row("format").unwrap_or("png");
        let zoom = |name: &str| {
            let zoom = row(name)?;
            zoom.trim().parse::<u8>().ok()
        };
        let (mut minzoom, mut maxzoom) = (zoom("minzoom"), zoom("maxzoom"));
        if minzoom.is_none() || maxzoom.is_none() {
            // The tiles' own zoom range, where the metadata has no valid one.
            let (min, max) = conn
                .query_row("SELECT MIN(zoom_level), MAX(zoom_level) FROM tiles", [], |row| {
                    Ok((row.get::<_, Option<i64>>(0)?, row.get::<_, Option<i64>>(1)?))
                })
                .map_err(|e| e.to_string())?;
            let zoom = |z: Option<i64>| {
                let z = z?;
                u8::try_from(z).ok()
            };
            minzoom = minzoom.or(zoom(min));
            maxzoom = maxzoom.or(zoom(max));
        }

        // The tile request carries the tile's coordinates in a query parameter
        // of the file's URL.
        let mut members = vec![("tiles", json!([format!("{url}?file={{x}}/{{y}}/{{z}}.{format}")]))];
        members.extend(minzoom.map(|zoom| ("minzoom", json!(zoom))));
        members.extend(maxzoom.map(|zoom| ("maxzoom", json!(zoom))));
        members.extend(row("bounds").and_then(numbers::<4>).map(|bounds| ("bounds", json!(bounds))));
        // TileJSON's center zoom is an integer.
        let center = row("center").and_then(numbers::<3>);
        members.extend(center.map(|[longitude, latitude, zoom]| ("center", json!([longitude, latitude, zoom as u8]))));
        if matches!(format, "mlt" | "application/vnd.maplibre-tile" | "application/vnd.maplibre-vector-tile") {
            members.push(("encoding", json!("mlt")));
        }
        let tilejson = archive_tilejson(members, rows.into_iter().chain(json));

        Ok(Response::ok(Arc::new(tilejson.into_bytes())))
    }

    /// A tile's data.
    fn request_tile(&self, resource: &Resource) -> Response {
        match self.tile(resource) {
            Ok(response) => response,
            Err(message) => Response::error(ResourceError::new(Reason::Other, message)),
        }
    }

    fn tile(&self, resource: &Resource) -> Result<Response, String> {
        // The etag is the tile's URL, so a matching one means the loader
        // already has this tile: skip the re-read and its re-decode.
        if resource.prior.as_ref().and_then(|prior| prior.etag.as_deref()) == Some(resource.url.as_str()) {
            let mut response = Response::not_modified();
            response.caching.expires = Some(Timestamp::from_secs(i64::MAX));
            response.etag = Some(resource.url.clone());
            return Ok(response);
        }

        let tile_data = resource.tile_data.as_ref().ok_or("tile resource without tile data")?;
        let z = tile_data.z;
        let x = tile_data.x;
        let y = flipped_row(tile_data.y, z);

        let path = tile_url_to_path(&resource.url).ok_or("Invalid MBTiles URL")?;
        let conn = self.connection(&path)?;

        // Hold the per-database lock only while reading the raw blob.
        let tile_row = {
            let conn = conn.lock();
            let mut stmt = conn
                .prepare_cached(
                    "SELECT tile_data FROM tiles WHERE zoom_level = ?1 AND tile_column = ?2 AND tile_row = ?3",
                )
                .map_err(|e| e.to_string())?;
            let mut rows = stmt.query(params![i64::from(z), i64::from(x), i64::from(y)]).map_err(|e| e.to_string())?;
            let mut result = TileRow::Absent;
            if let Some(row) = rows.next().map_err(|e| e.to_string())? {
                let data = row.get_ref(0).and_then(|value| Ok(value.as_bytes_or_null()?)).map_err(|e| e.to_string())?;
                result = match data {
                    Some(bytes) => TileRow::Data(bytes.to_vec()),
                    None => TileRow::Empty,
                };
            }
            result
        };

        // Decompress outside all locks.
        match tile_row {
            TileRow::Absent => Ok(Response::absent_tile()),
            TileRow::Empty => Ok(Response::no_content()),
            TileRow::Data(mut data) => {
                if is_compressed(&data) {
                    data = decompress(&data)?;
                }
                let mut response = Response::ok(Arc::new(data));
                // A tile of a local archive never expires.
                response.caching.expires = Some(Timestamp::from_secs(i64::MAX));
                response.etag = Some(resource.url.clone());
                Ok(response)
            }
        }
    }
}

/// The `Mbtiles` file source: `mbtiles://` URLs with absolute paths, read
/// on a thread pool.
pub(crate) struct MBTilesFileSource {
    databases: Arc<Databases>,
    pool: Pool,
}

impl MBTilesFileSource {
    /// Reads the databases on `pool`.
    #[must_use]
    pub(crate) fn new(pool: Pool) -> Self {
        MBTilesFileSource { databases: Arc::default(), pool }
    }

    /// Answers `responder` with `read`'s response, on the pool.
    fn read(&self, responder: Responder, read: impl FnOnce(&Databases) -> Response + Send + 'static) {
        let databases = Arc::clone(&self.databases);
        self.pool.spawn(move || {
            if !responder.is_cancelled() {
                responder.send(read(&databases));
            }
        });
    }
}

impl FileSource for MBTilesFileSource {
    fn load(&self, resource: &Resource, responder: Responder) {
        let resource = resource.clone();
        // Assume if there is a tile request, that the mbtiles file has been
        // validated.
        if resource.kind == Kind::Tile {
            self.read(responder, move |databases| databases.request_tile(&resource));
        } else {
            self.read(responder, move |_| Databases::request_tilejson(&resource));
        }
    }

    fn can_request(&self, resource: &Resource) -> bool {
        accepts_url(&resource.url)
    }
}
