//! Shared MVT protobuf encoding helpers for integration tests.

use std::sync::Arc;

use mln_rs::mln_engine::storage::Response;

pub(crate) fn varint(out: &mut Vec<u8>, mut value: u64) {
    while value >= 0x80 {
        out.push((value as u8) | 0x80);
        value >>= 7;
    }
    out.push(value as u8);
}

pub(crate) fn varint_field(out: &mut Vec<u8>, tag: u64, value: u64) {
    varint(out, tag << 3);
    varint(out, value);
}

pub(crate) fn bytes_field(out: &mut Vec<u8>, tag: u64, bytes: &[u8]) {
    varint(out, (tag << 3) | 2);
    varint(out, bytes.len() as u64);
    out.extend_from_slice(bytes);
}

pub(crate) fn zigzag(value: i32) -> u64 {
    ((i64::from(value) << 1) ^ (i64::from(value) >> 63)) as u64
}

pub(crate) fn command(id: u32, count: u32) -> u64 {
    u64::from((id & 0x7) | (count << 3))
}

/// One MVT tile with a layer "points" of one point feature at the tile's
/// center (2048, 2048).
pub(crate) fn point_tile() -> Response {
    let mut geometry = Vec::new();
    varint(&mut geometry, command(1, 1)); // MoveTo(1)
    varint(&mut geometry, zigzag(2048));
    varint(&mut geometry, zigzag(2048));

    let mut feature = Vec::new();
    varint_field(&mut feature, 1, 1); // id = 1
    varint_field(&mut feature, 3, 1); // type = POINT
    bytes_field(&mut feature, 4, &geometry);

    let mut layer = Vec::new();
    varint_field(&mut layer, 15, 2); // version = 2
    bytes_field(&mut layer, 1, b"points");
    bytes_field(&mut layer, 2, &feature);
    varint_field(&mut layer, 5, 4096); // extent = 4096

    let mut tile = Vec::new();
    bytes_field(&mut tile, 3, &layer);

    let mut response = Response::ok(Arc::new(tile));
    response.etag = Some("a".to_owned());
    response
}
