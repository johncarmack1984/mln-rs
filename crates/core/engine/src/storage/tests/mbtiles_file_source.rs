use mln_style::tileset::Scheme;

use super::{answer, fixture, temp_path};
use crate::storage::file_source::FileSource;
use crate::storage::mbtiles_file_source::MBTilesFileSource;
use crate::storage::resource::{Kind, LoadingMethod, Prior, Resource, TileFormat};
use crate::storage::response::{Caching, Reason, Response};

/// The `mbtiles://` URL of the fixture `file_name`.
fn fixture_url(file_name: &str) -> String {
    format!("mbtiles://{}", fixture("storage/mbtiles").join(file_name).display())
}

fn mbtiles_file_source() -> MBTilesFileSource {
    MBTilesFileSource::new(super::pool())
}

fn tile(file_name: &str, z: u8) -> Resource {
    let url = fixture_url(&format!("{file_name}?file={{z}}/{{x}}/{{y}}.png"));
    Resource::tile(&url, 1.0, 0, 0, z, Scheme::Xyz, TileFormat::Image, LoadingMethod::All)
}

fn tilejson(res: &Response) -> mln_wire::json::Value {
    assert_eq!(None, res.error_ref());
    mln_wire::json::parse_bytes(res.data().expect("data")).expect("JSON")
}

/// A database at a fresh path, made by `sql`.
fn database(sql: &str) -> (super::TempPath, String) {
    let path = temp_path("fixture.mbtiles");
    rusqlite::Connection::open(&*path).and_then(|db| db.execute_batch(sql)).expect("create the database");
    let url = format!("mbtiles://{path}");
    (path, url)
}

#[test]
fn it_loads_mbtiles_urls() {
    let fs = mbtiles_file_source();
    assert!(fs.can_request(&Resource::style("mbtiles:///test")));
    for url in ["mbtile://test", "mbtiles:", ""] {
        assert!(!fs.can_request(&Resource::style(url)), "{url}");
    }
}

#[test]
fn an_archive_it_cannot_read_is_an_error() {
    let (_no_metadata, no_metadata) = database("CREATE TABLE tiles (zoom_level INTEGER);");
    let not_a_database = format!("mbtiles://{}", fixture("storage/pmtiles/geography-class-png.pmtiles").display());
    let cases = [
        ("mbtiles://not_absolute".to_owned(), Reason::Other, "absolute"),
        ("mbtiles://".to_owned(), Reason::Other, "absolute"),
        (fixture_url("does_not_exist"), Reason::NotFound, "path not found"),
        (not_a_database, Reason::Other, ""),
        (no_metadata, Reason::Other, ""),
    ];
    let fs = mbtiles_file_source();
    for (url, reason, message) in cases {
        let res = answer(&fs, &Resource::new(Kind::Unknown, url.clone()));
        let error = res.error_ref().unwrap_or_else(|| panic!("{url}: {res:?}"));
        assert_eq!(reason, error.reason, "{url}");
        assert!(error.message.contains(message), "{url}: {}", error.message);
        assert!(res.data().is_none(), "{url}");
    }
    let res = answer(&fs, &tile("does_not_exist", 0));
    assert_eq!(Reason::Other, res.error_ref().expect("an error").reason);
}

#[test]
fn an_archive_answers_with_its_tilejson() {
    let res = answer(&mbtiles_file_source(), &Resource::new(Kind::Unknown, fixture_url("geography-class-png.mbtiles")));
    let tilejson = tilejson(&res);
    let tiles = tilejson["tiles"][0].as_str().expect("tile URL");
    assert!(tiles.ends_with("geography-class-png.mbtiles?file={x}/{y}/{z}.png"), "{tiles}");
    assert_eq!("xyz", tilejson["scheme"]);
    assert_eq!((0, 1), (tilejson["minzoom"].as_i64().unwrap(), tilejson["maxzoom"].as_i64().unwrap()));
    assert_eq!(mln_wire::json!([-180.0, -85.0511, 180.0, 85.0511]), tilejson["bounds"]);
    assert_eq!(mln_wire::json!([0.0, 20.0, 0]), tilejson["center"]);
    assert_eq!("TileMill", tilejson["attribution"]);
}

/// Metadata zooms that don't parse give way to the tiles' zoom range, and
/// bounds that don't parse are left out.
#[test]
fn bad_metadata_gives_way_to_the_tiles() {
    let (_path, url) = database(
        "CREATE TABLE metadata (name TEXT, value TEXT); INSERT INTO metadata VALUES ('minzoom', 'zero'), \
         ('maxzoom', '7'), ('bounds', '1,2,3'); CREATE TABLE tiles (zoom_level INTEGER, tile_column \
         INTEGER, tile_row INTEGER, tile_data BLOB); INSERT INTO tiles VALUES (2, 0, 0, x''), (5, 0, 0, x'');",
    );
    let tilejson = tilejson(&answer(&mbtiles_file_source(), &Resource::new(Kind::Unknown, url)));
    assert_eq!((2, 7), (tilejson["minzoom"].as_i64().unwrap(), tilejson["maxzoom"].as_i64().unwrap()));
    assert_eq!(None, tilejson.get("bounds"));
}

/// A tile's data; a tile that the archive leaves out, such as one past its
/// zooms, is one the tileset doesn't have.
#[test]
fn a_tile_answers_with_its_data_or_as_not_found() {
    let fs = mbtiles_file_source();
    let res = answer(&fs, &tile("geography-class-png.mbtiles", 0));
    assert!(res.data().is_some());
    let res = answer(&fs, &tile("geography-class-png.mbtiles", 4));
    assert!(res.is_absent_tile(), "{res:?}");
}

/// A tile whose row has no data is in the tileset, with nothing in it.
#[test]
fn a_tile_without_data_is_empty() {
    let (_path, url) = database(
        "CREATE TABLE tiles (zoom_level INTEGER, tile_column INTEGER, tile_row INTEGER, tile_data BLOB); INSERT \
         INTO tiles VALUES (0, 0, 0, NULL);",
    );
    let resource = Resource::tile(
        &format!("{url}?file={{z}}/{{x}}/{{y}}.png"),
        1.0,
        0,
        0,
        0,
        Scheme::Xyz,
        TileFormat::Image,
        LoadingMethod::All,
    );
    let res = answer(&mbtiles_file_source(), &resource);
    assert!(res.is_no_content(), "{res:?}");
}

/// A tile never expires, so a map that has it doesn't request it again.
#[test]
fn a_tile_never_expires() {
    let fs = mbtiles_file_source();
    let mut resource = tile("geography-class-png.mbtiles", 0);
    let res = answer(&fs, &resource);
    assert!(res.data().is_some());
    assert_eq!(Caching::default(), res.caching);

    resource.prior = Some(Prior::from_response(&res));
    let res = answer(&fs, &resource);
    assert!(res.is_not_modified());
    assert_eq!(Caching::default(), res.caching);
}

#[test]
fn a_tile_requested_with_its_etag_is_not_modified() {
    let fs = mbtiles_file_source();
    let mut resource = tile("geography-class-png.mbtiles", 0);
    let res = answer(&fs, &resource);
    let etag = res.etag.expect("an etag");

    for (prior, not_modified) in [(etag, true), ("another etag".to_owned(), false)] {
        resource.prior = Some(Prior { etag: Some(prior), ..Prior::default() });
        let res = answer(&fs, &resource);
        assert_eq!(None, res.error_ref());
        assert_eq!((not_modified, !not_modified), (res.is_not_modified(), res.data().is_some()));
    }
}
