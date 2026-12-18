// The world copies and tiles an image source draws in, and where its
// corners land.

use approx::assert_abs_diff_eq;
use mln_style::Source;
use mln_style::crs::WorldMapping;
use mln_style::geo::LatLng;
use mln_style::size::Size;
use mln_style::sources::image_source;
use mln_style::tile_id::CanonicalTileID;

use super::{SourceTest, edited};
use crate::camera::constants::MAX_ZOOM;
use crate::camera::{CameraLimits, ViewProjection};
use crate::map::MapMode;
use crate::render::paint_parameters::TransformParameters;
use crate::render::tile::TileContent;
use crate::source::render_image_source::RenderImageSource;
use crate::source::render_source::RenderTileParameters;
use crate::tests::types::image::set_image;

/// A flat map `width` pixels wide and 256 high at `zoom`, centered at the
/// equator and `lng`.
fn image_view(width: u32, zoom: f64, lng: f64) -> SourceTest {
    let mut test = SourceTest::new();
    test.transform.resize(Size::new(width, 256)).unwrap();
    test.look_at(LatLng::new(0.0, lng).unwrap(), zoom);
    test
}

/// A view of zoom 0 in `world`, centered at lng/lat 0, 0.
fn view_in(world: WorldMapping) -> SourceTest {
    let mut test = SourceTest::new();
    test.transform.set_projection(ViewProjection::planar(world));
    test.look_at(LatLng::default(), 0.0);
    test
}

/// An image source with an image on `corners`, `[lng, lat]` from the top
/// left clockwise, updated for `test`'s view.
fn image_on(test: &SourceTest, corners: [[f64; 2]; 4]) -> RenderImageSource {
    let corners = corners.map(|[lng, lat]| LatLng::new(lat, lng).unwrap());
    let image = mln_style::bitmap::PremultipliedImage::from_vec(Size::new(1, 1), vec![255, 0, 0, 255]);
    let source = edited(&image_source("image", corners), set_image("image", image));
    let mut render_source = RenderImageSource::new(source.clone(), crate::tests::image_of(&source));
    render_source.update(source, true, &test.parameters(MapMode::Static, None));
    let transform = TransformParameters::new(test.transform.state().view());
    render_source.update_render_tiles(&RenderTileParameters { transform: &transform, sort_by_y: false });
    render_source
}

/// An image source with an image from `west` to `east` and from 10° north
/// to 10° south, updated for `test`'s view.
fn image_between(test: &SourceTest, west: f64, east: f64) -> RenderImageSource {
    image_on(test, [[west, 10.0], [east, 10.0], [east, -10.0], [west, -10.0]])
}

/// An image draws in each world copy of it that the view sees, with wraps in
/// range however far it is from the view's world, and in no copy out of view.
#[test]
fn an_image_draws_in_each_world_copy_the_view_sees() {
    let worlds = 32768.0 * 360.0;
    // Each row gives the copies the view sees.
    let cases = [
        // A view of zoom 0 480 px wide sees from -168.75° to 168.75°: both
        // ends of an image from 150° to 200°, the east one in the world copy
        // west of the image's own, through the one root tile.
        (480, 0.0, 0.0, (150.0, 200.0), vec![-1, 0]),
        // An image wider than the world, in its own copy and those a world
        // east and west of it.
        (480, 0.0, 0.0, (-200.0, 200.0), vec![-1, 0, 1]),
        // A view of three world copies: one in each world, and the east end
        // of the westernmost.
        (3 * 512, 0.0, 0.0, (150.0, 200.0), vec![-2, -1, 0, 1]),
        // A view from about 3.75° to 26.25° sees an image from 370° to 380°
        // only in its own world (wrap 0), not in the offscreen wrap 1.
        (256, 3.0, 15.0, (370.0, 380.0), vec![0]),
        // The same view sees an image 32768 worlds west of it, the farthest
        // a wrap reaches, only in wrap 0.
        (256, 3.0, 15.0, (10.0 - worlds, 20.0 - worlds), vec![0]),
    ];
    for (width, zoom, lng, (west, east), seen) in cases {
        let test = image_view(width, zoom, lng);
        let mut drawn: Vec<i16> =
            image_between(&test, west, east).render_tiles().iter().map(|tile| tile.id.wrap).collect();
        drawn.sort_unstable();
        let view = format!("{west}° to {east}° in a view {width} px wide at zoom {zoom} over {lng}°");
        assert_eq!(drawn, seen, "{view}");
    }
}

/// Where the corners of `render_source`'s image land in the world square,
/// from the top left clockwise, and how far a corner's rounding to its
/// tile's units can move it.
fn image_corners_in_world(render_source: &RenderImageSource) -> ([[f64; 2]; 4], f64) {
    let tile = render_source.render_tiles().first().expect("a tile the image draws in").id;
    let mut contents = Vec::new();
    render_source.tile_contents(&mut contents);
    let Some(Some(TileContent::Image(image))) = contents.first() else {
        panic!("an image source's tile");
    };
    let tiles = 2.0f64.powi(i32::from(tile.canonical.z));
    let extent = f64::from(mln_style::constants::EXTENT);
    let place = |x: f32, y: f32| {
        [
            (f64::from(tile.wrap) * tiles + f64::from(tile.canonical.x) + f64::from(x) / extent) / tiles,
            (f64::from(tile.canonical.y) + f64::from(y) / extent) / tiles,
        ]
    };
    let [top_left_x, top_left_y, top_right_x, top_right_y] = image.quad.coords_top;
    let [bottom_left_x, bottom_left_y, bottom_right_x, bottom_right_y] = image.quad.coords_bottom;
    let corners = [
        place(top_left_x, top_left_y),
        place(top_right_x, top_right_y),
        place(bottom_right_x, bottom_right_y),
        place(bottom_left_x, bottom_left_y),
    ];
    (corners, 0.5 / (extent * tiles))
}

/// An image's corners land where the map's projection puts them: lat 60 to
/// 30 is a sixth to a third of the way down the identity's world square,
/// and 0.29 to 0.41 of the way down Mercator's.
#[test]
fn an_images_corners_land_where_the_maps_projection_puts_them() {
    let corners = [[0.0, 60.0], [45.0, 60.0], [45.0, 30.0], [0.0, 30.0]];
    let mercator = WorldMapping::default();
    let in_mercator =
        corners.map(|[lng, lat]| mercator.world_from_lat_lng(&LatLng::new(lat, lng).unwrap())).map(|p| [p.x, p.y]);
    let in_identity = [[0.5, 1.0 / 6.0], [0.75, 1.0 / 6.0], [0.75, 1.0 / 3.0], [0.5, 1.0 / 3.0]];
    for (world, expected) in [(mercator, in_mercator), (crate::tests::crs::identity(), in_identity)] {
        let test = view_in(world.clone());
        let (placed, tolerance) = image_corners_in_world(&image_on(&test, corners));
        for (place, expected) in placed.iter().zip(expected) {
            for axis in 0..2 {
                assert_abs_diff_eq!(place[axis], expected[axis], epsilon = tolerance);
            }
        }
    }
}

/// An image a few millimetres across, which a view shows only near the
/// highest zoom a map allows, draws in tiles that exist, with its corners
/// where the projection puts them.
#[test]
fn a_tiny_image_draws_in_tiles_that_exist() {
    let mut test = SourceTest::new();
    let limits = CameraLimits { max_zoom: MAX_ZOOM, ..*test.transform.state().limits() };
    test.transform.set_limits(limits).unwrap();
    test.look_at(LatLng::default(), MAX_ZOOM);
    // Between 2^-34 and 2^-33 of the world wide: narrower than a tile of
    // zoom 33, and more than two pixels at the view's zoom.
    let half = 180.0 * 2.0f64.powf(-33.25);
    let corners = [[-half, half], [half, half], [half, -half], [-half, -half]];
    let render_source = image_on(&test, corners);

    let tiles = render_source.render_tiles();
    assert!(!tiles.is_empty(), "the image draws in no tile");
    for tile in tiles {
        let CanonicalTileID { z, x, y } = tile.id.canonical;
        assert!(CanonicalTileID::try_new(z, x, y).is_ok(), "{z}/{x}/{y}");
    }
    let mercator = WorldMapping::default();
    let (placed, tolerance) = image_corners_in_world(&render_source);
    for (place, [lng, lat]) in placed.iter().zip(corners) {
        let expected = mercator.world_from_lat_lng(&LatLng::new(lat, lng).unwrap());
        assert_abs_diff_eq!(place[0], expected.x, epsilon = tolerance);
        assert_abs_diff_eq!(place[1], expected.y, epsilon = tolerance);
    }
}

/// An image outside a registered projection's world square draws nowhere.
#[test]
fn an_image_outside_a_registered_projections_square_draws_nowhere() {
    // The identity's square spans lng -90 to 90.
    let test = view_in(crate::tests::crs::identity());
    assert!(image_between(&test, 100.0, 120.0).render_tiles().is_empty());
    assert_eq!(image_between(&test, 60.0, 80.0).render_tiles().len(), 1);
}

/// An image source that draws nowhere holds no frame back: the style tracks
/// its image's own load.
#[test]
fn an_image_out_of_view_is_loaded() {
    let test = image_view(256, 3.0, 15.0);
    let out_of_view = image_between(&test, 100.0, 110.0);
    assert!(out_of_view.render_tiles().is_empty());
    assert!(out_of_view.is_loaded());
}

/// Updating an image source while disabled still replaces its stored style
/// source so it does not keep a stale version.
#[test]
fn disabled_update_still_refreshes_style_source() {
    let test = image_view(256, 0.0, 0.0);
    let corners_a =
        [[0.0, 10.0], [10.0, 10.0], [10.0, 0.0], [0.0, 0.0]].map(|[lng, lat]| LatLng::new(lat, lng).unwrap());
    let corners_b =
        [[20.0, 10.0], [30.0, 10.0], [30.0, 0.0], [20.0, 0.0]].map(|[lng, lat]| LatLng::new(lat, lng).unwrap());
    let source_a = image_source("image", corners_a);
    let source_b = image_source("image", corners_b);
    let mut render_source = RenderImageSource::new(source_a.clone(), crate::tests::image_of(&source_a));

    render_source.update(source_b.clone(), false, &test.parameters(MapMode::Static, None));
    assert!(!render_source.base.enabled);
    assert!(Source::ptr_eq(&render_source.base.style_source, &source_b));
}

/// Cached quad geometry updates when coordinates or projection change while
/// panning across views updates visible world copies without losing placement.
#[test]
fn cached_geometry_updates_on_coordinate_and_projection_change() {
    let mut test = view_in(WorldMapping::default());
    let corners_a = [[0.0, 60.0], [45.0, 60.0], [45.0, 30.0], [0.0, 30.0]];
    let corners_b = [[-45.0, 60.0], [0.0, 60.0], [0.0, 30.0], [-45.0, 30.0]];
    let make_source = |corners: [[f64; 2]; 4]| {
        let corners = corners.map(|[lng, lat]| LatLng::new(lat, lng).unwrap());
        let image = mln_style::bitmap::PremultipliedImage::from_vec(Size::new(1, 1), vec![255, 0, 0, 255]);
        edited(&image_source("image", corners), set_image("image", image))
    };
    let source_a = make_source(corners_a);
    let source_b = make_source(corners_b);
    let mut render_source = RenderImageSource::new(source_a.clone(), crate::tests::image_of(&source_a));

    let refresh = |render_source: &mut RenderImageSource, test: &SourceTest, source: &Source| {
        render_source.update(source.clone(), true, &test.parameters(MapMode::Static, None));
        let transform = TransformParameters::new(test.transform.state().view());
        render_source.update_render_tiles(&RenderTileParameters { transform: &transform, sort_by_y: false });
    };

    refresh(&mut render_source, &test, &source_a);
    let (mercator_a, tol) = image_corners_in_world(&render_source);

    // Changing projection invalidates cached geometry for the same coordinates.
    test.transform.set_projection(ViewProjection::planar(crate::tests::crs::identity()));
    refresh(&mut render_source, &test, &source_a);
    let (identity_a, identity_tol) = image_corners_in_world(&render_source);
    let expected_identity_a = [[0.5, 1.0 / 6.0], [0.75, 1.0 / 6.0], [0.75, 1.0 / 3.0], [0.5, 1.0 / 3.0]];
    for (place, expected) in identity_a.iter().zip(expected_identity_a) {
        assert_abs_diff_eq!(place[0], expected[0], epsilon = identity_tol);
        assert_abs_diff_eq!(place[1], expected[1], epsilon = identity_tol);
    }
    assert!((mercator_a[0][1] - identity_a[0][1]).abs() > tol);

    // Changing coordinates invalidates cached geometry in the same projection.
    refresh(&mut render_source, &test, &source_b);
    let (identity_b, identity_tol) = image_corners_in_world(&render_source);
    let expected_identity_b = [[0.25, 1.0 / 6.0], [0.5, 1.0 / 6.0], [0.5, 1.0 / 3.0], [0.25, 1.0 / 3.0]];
    for (place, expected) in identity_b.iter().zip(expected_identity_b) {
        assert_abs_diff_eq!(place[0], expected[0], epsilon = identity_tol);
        assert_abs_diff_eq!(place[1], expected[1], epsilon = identity_tol);
    }
}

#[test]
fn dynamic_image_source_refreshes_texture_in_place_without_changing_tile_identity() {
    use std::sync::Arc;

    use mln_gfx::gpu::{Gpu as _, TextureRegion};

    use crate::draw::context::Context;
    use crate::draw::fake_gpu::FakeGpu;
    use crate::image::{GpuImage, GpuImageSource, ImageFrame};

    struct StubImage;
    impl GpuImageSource for StubImage {}

    let test = view_in(WorldMapping::default());
    let corners =
        [[0.0, 60.0], [45.0, 60.0], [45.0, 30.0], [0.0, 30.0]].map(|[lng, lat]| LatLng::new(lat, lng).unwrap());
    let source = image_source("overlay", corners);
    let mut render_source = RenderImageSource::new(source.clone(), crate::tests::image_of(&source));

    let mut gpu = FakeGpu::default();
    let mut context = Context::new(*gpu.caps());
    let transform = TransformParameters::new(test.transform.state().view());

    let src1 = GpuImage::new(StubImage);
    let weak1 = src1.downgrade();
    let frame1 = Arc::new(ImageFrame::texture(src1, TextureRegion { x: 0, y: 0, size: mln_gfx::Size::new(4, 4) }));
    assert!(render_source.set_frame(Some(&frame1)));
    assert!(!render_source.set_frame(Some(&frame1)), "same frame must not mark dirty again");
    render_source.update(source.clone(), true, &test.parameters(MapMode::Continuous, None));
    render_source.update_render_tiles(&RenderTileParameters { transform: &transform, sort_by_y: false });
    render_source.upload(&mut gpu, &mut context);

    let (id1, stamp1, tex1) = {
        let mut contents = Vec::new();
        render_source.tile_contents(&mut contents);
        match contents.first() {
            Some(Some(TileContent::Image(tile))) => (tile.id(), tile.stamp(), tile.dynamic_texture().unwrap().clone()),
            _ => panic!("expected an uploaded dynamic image tile"),
        }
    };

    // Publishing a second GPU frame keeps the same tile identity, stamp, and
    // texture handle, and drops the superseded GPU frame immediately.
    let src2 = GpuImage::new(StubImage);
    let weak2 = src2.downgrade();
    let frame2 = Arc::new(ImageFrame::texture(src2, TextureRegion { x: 0, y: 0, size: mln_gfx::Size::new(8, 8) }));
    drop(frame1);
    assert!(render_source.set_frame(Some(&frame2)));
    assert!(weak1.upgrade().is_none(), "superseded GPU frame must drop immediately");
    render_source.update(source.clone(), true, &test.parameters(MapMode::Continuous, None));
    render_source.update_render_tiles(&RenderTileParameters { transform: &transform, sort_by_y: false });
    render_source.upload(&mut gpu, &mut context);

    let (id2, stamp2, tex2) = {
        let mut contents = Vec::new();
        render_source.tile_contents(&mut contents);
        match contents.first() {
            Some(Some(TileContent::Image(tile))) => (tile.id(), tile.stamp(), tile.dynamic_texture().unwrap().clone()),
            _ => panic!("expected an uploaded dynamic image tile"),
        }
    };
    assert_eq!(id1, id2);
    assert_eq!(stamp1, stamp2);
    assert_eq!(tex1.key(), tex2.key());

    // Clearing the frame drops the GPU image immediately without needing `update()`.
    drop(frame2);
    assert!(render_source.set_frame(None));
    assert!(weak2.upgrade().is_none(), "set_frame(None) must release the dynamic GPU image immediately");

    // An oversized first frame reports one failure without creating a texture,
    // and a later valid frame advances the tile stamp so cached empty draws rebuild.
    let mut fresh = RenderImageSource::new(source.clone(), crate::tests::image_of(&source));
    let oversized = Arc::new(ImageFrame::texture(
        GpuImage::new(StubImage),
        TextureRegion { x: 0, y: 0, size: mln_gfx::Size::new(gpu.caps().max_texture_size + 1, 4) },
    ));
    assert!(fresh.set_frame(Some(&oversized)));
    fresh.update(source.clone(), true, &test.parameters(MapMode::Continuous, None));
    fresh.update_render_tiles(&RenderTileParameters { transform: &transform, sort_by_y: false });
    fresh.upload(&mut gpu, &mut context);
    assert!(context.device().take_failure().is_some());
    fresh.upload(&mut gpu, &mut context);
    assert!(context.device().take_failure().is_none());
    let empty_stamp = {
        let mut contents = Vec::new();
        fresh.tile_contents(&mut contents);
        match contents.first() {
            Some(Some(TileContent::Image(tile))) => {
                assert!(tile.dynamic_texture().is_none());
                tile.stamp()
            }
            _ => panic!("expected an image tile"),
        }
    };
    let valid = Arc::new(ImageFrame::texture(
        GpuImage::new(StubImage),
        TextureRegion { x: 0, y: 0, size: mln_gfx::Size::new(4, 4) },
    ));
    assert!(fresh.set_frame(Some(&valid)));
    fresh.update(source, true, &test.parameters(MapMode::Continuous, None));
    fresh.upload(&mut gpu, &mut context);
    let ready_stamp = {
        let mut contents = Vec::new();
        fresh.tile_contents(&mut contents);
        match contents.first() {
            Some(Some(TileContent::Image(tile))) => {
                assert!(tile.dynamic_texture().is_some());
                tile.stamp()
            }
            _ => panic!("expected an uploaded image tile"),
        }
    };
    assert_ne!(empty_stamp, ready_stamp);
}
