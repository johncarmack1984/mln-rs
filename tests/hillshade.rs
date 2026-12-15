//! The work a hillshade does across a continuous map's frames.

use std::sync::Arc;

use mln_rs::DemandMode;
use mln_rs::mln_engine::map::RenderFrameStatus;
use mln_rs::mln_engine::storage::Response;
use mln_rs::mln_style::bitmap::PremultipliedImage;
use mln_rs::mln_style::size::Size;

use crate::support::display::Display;
use crate::support::{StillOptions, serve};

/// A DEM tile of 256 pixels a side, in the Terrarium encoding, that rises
/// to the east.
fn eastward_slope_png() -> Arc<Vec<u8>> {
    let mut dem = PremultipliedImage::new(Size::new(256, 256));
    for (index, pixel) in dem.data.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        pixel.copy_from_slice(&[128, (index % 256) as u8, 0, 255]);
    }
    Arc::new(mln_engine::image::encode_png(&dem))
}

/// A hillshade of [`eastward_slope_png`]'s tiles.
const EASTWARD_SLOPE_STYLE: &str = r#"{
    "version": 8,
    "zoom": 2,
    "sources": {"dem": {"type": "raster-dem", "encoding": "terrarium", "tiles": ["dem/{z}/{x}/{y}.png"], "maxzoom": 2}},
    "layers": [{"id": "hillshade", "type": "hillshade", "source": "dem", "paint": {"hillshade-exaggeration": 1}}]
}"#;

/// A continuous 64 by 64 map of [`EASTWARD_SLOPE_STYLE`].
fn eastward_slope_map() -> Display {
    let mut map = Display::new(StillOptions { size: Size::new(64, 64), ..StillOptions::default() });
    let dem = eastward_slope_png();
    serve(&map.context, move |_| Response::ok(Arc::clone(&dem)));
    map.load_json(EASTWARD_SLOPE_STYLE);
    map
}

/// A hillshade prepares each DEM tile's slopes once: the frames after the
/// one that prepared them draw the same image without the prepare draws.
#[test]
fn a_hillshade_prepares_its_slopes_once() {
    let mut map = eastward_slope_map();
    let loading = map.settle();
    let first = map.image();
    let draws = |status: Option<RenderFrameStatus>| status.expect("a frame").rendering_stats.num_draw_calls;
    let second = draws(map.frame(DemandMode::Force).1);
    assert!(map.image() == first, "a second frame draws otherwise");
    let third = draws(map.frame(DemandMode::Force).1);
    assert!(map.image() == first, "a third frame draws otherwise");
    let prepared = loading.iter().map(|status| status.rendering_stats.num_draw_calls).max().unwrap_or_default();
    assert!(second < prepared, "{prepared} draws, then {second}");
    assert_eq!(second, third);
}
