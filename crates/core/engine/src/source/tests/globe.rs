// On a globe, a source keeps its first zoom level loaded to stand in for
// the tiles of a far side the view turns to before they load.

use std::sync::atomic::Ordering;

use mln_style::MapProjection;
use mln_style::size::Size;
use mln_style::tile_id::CanonicalTileID;

use super::Frames;
use crate::camera::ViewProjection;
use crate::tile::DataTileID;

/// A globe turned to its far side before any tile there has loaded draws the
/// source's first level in their place, for a first level of one tile or of
/// four.
#[test]
fn globe_far_side_falls_back_to_the_first_level() {
    for (size, min_zoom, zoom) in [(Size::new(1920, 1080), 0, 5.0), (Size::new(512, 512), 1, 3.0)] {
        let mut frames = Frames::new("vertical-perspective", size, min_zoom);
        frames.prefetch_zoom_delta = 4;
        frames.load(60.0, zoom);
        assert_eq!(1 << (2 * min_zoom), frames.tiles_at(min_zoom).len(), "the whole first level {min_zoom} is loaded");
        assert!(
            frames.pyramid().rendered().all(|rendered| rendered.id.canonical.z > min_zoom),
            "the loaded view draws none of level {min_zoom}"
        );

        frames.update(240.0, zoom);
        let loading = frames.pyramid().cover().filter(|tile| !tile.is_renderable()).count();
        assert!(loading > 0, "the far side has tiles to load");
        assert_eq!(Vec::<DataTileID>::new(), frames.bare_tiles());
        assert!(frames.pyramid().rendered().any(|rendered| rendered.id.canonical.z == min_zoom));
    }
}

/// On the full globe every rendered tile lives at wrap 0, so the zoom-0 tile
/// stands in for unloaded tiles past the antimeridian directly, and is drawn
/// once.
#[test]
fn globe_fallback_crosses_the_antimeridian() {
    let mut frames = Frames::new("vertical-perspective", Size::new(512, 512), 0);
    frames.load(90.0, 2.0);
    assert!(frames.pyramid().rendered().all(|rendered| rendered.id.canonical.z == 2 && rendered.id.wrap == 0));

    frames.update(150.0, 2.0);
    assert!(frames.pyramid().rendered().all(|rendered| rendered.id.wrap == 0));
    assert_eq!(Vec::<DataTileID>::new(), frames.bare_tiles());
    assert_eq!(1, frames.pyramid().rendered().filter(|rendered| rendered.id.canonical.z == 0).count());
}

/// Leaving and re-entering the full globe across a Mercator blend reuses
/// canonical tiles across wrap changes without reloading them.
#[test]
fn globe_blend_reuses_loaded_tiles_across_wrap_changes() {
    let mut frames = Frames::new("vertical-perspective", Size::new(512, 512), 0);
    frames.load(179.0, 2.0);
    assert!(frames.pyramid().rendered().all(|rendered| rendered.id.wrap == 0));
    let before = frames.requests.load(Ordering::SeqCst);

    frames.test.transform.set_projection(
        ViewProjection::between(MapProjection::vertical_perspective(), MapProjection::mercator(), 0.5).unwrap(),
    );
    frames.update(179.0, 2.0);
    assert!(frames.pyramid().rendered().any(|rendered| rendered.id.wrap == 1));
    assert_eq!(before, frames.requests.load(Ordering::SeqCst));

    frames.test.transform.set_projection(ViewProjection::vertical_perspective());
    frames.update(179.0, 2.0);
    assert!(frames.pyramid().rendered().all(|rendered| rendered.id.wrap == 0));
    assert_eq!(before, frames.requests.load(Ordering::SeqCst));
}

/// In continuous mode with placing layers, moving a globe tile to another wrap
/// during globe-to-Mercator blending relocates it directly instead of holding
/// the departed wrap for fade-out alongside the new wrap.
#[test]
fn globe_blend_relocates_wraps_without_holding_old_wrap_for_fade() {
    let mut frames = Frames::new("vertical-perspective", Size::new(512, 512), 0);
    frames.layers = super::symbol_layers();
    frames.load(179.0, 2.0);
    assert!(frames.pyramid().rendered().all(|rendered| rendered.id.wrap == 0 && !rendered.hold_for_fade));

    frames.test.transform.set_projection(
        ViewProjection::between(MapProjection::vertical_perspective(), MapProjection::mercator(), 0.5).unwrap(),
    );
    frames.update(179.0, 2.0);
    let moved_to_wrap_1: Vec<CanonicalTileID> = frames
        .pyramid()
        .rendered()
        .filter(|rendered| rendered.id.wrap == 1 && !rendered.hold_for_fade)
        .map(|rendered| rendered.id.canonical)
        .collect();
    assert!(!moved_to_wrap_1.is_empty(), "expected tiles east of the antimeridian to move to wrap 1");
    for canonical in &moved_to_wrap_1 {
        assert!(
            !frames.pyramid().rendered().any(|rendered| rendered.id.canonical == *canonical && rendered.id.wrap == 0),
            "relocated tile {canonical:?} must not leave a held wrap-0 entry alongside wrap 1"
        );
    }

    // Transitioning back to the full globe moves those tiles back to wrap 0
    // without leaving held wrap-1 entries.
    frames.test.transform.set_projection(ViewProjection::vertical_perspective());
    frames.update(179.0, 2.0);
    for canonical in &moved_to_wrap_1 {
        assert!(
            !frames.pyramid().rendered().any(|rendered| rendered.id.canonical == *canonical && rendered.id.wrap == 1),
            "relocated tile {canonical:?} must not leave a held wrap-1 entry alongside wrap 0"
        );
    }
    assert!(frames.pyramid().rendered().all(|rendered| rendered.id.wrap == 0));

    // Genuinely departing tiles (panning away on the globe) are still held for fade.
    frames.update(0.0, 3.0);
    assert!(frames.store.has_fading_tiles(), "departing globe tiles should still be held for fade");
}

/// While the globe blends into Mercator, unloaded tiles past the antimeridian
/// fall back to the loaded canonical zoom-0 tile rendered at their wrap (1),
/// not wrap 0.
#[test]
fn globe_fallback_places_ancestor_at_targets_wrap_while_blending_into_mercator() {
    let mut frames = Frames::new("vertical-perspective", Size::new(512, 512), 0);
    frames.test.transform.set_projection(
        ViewProjection::between(MapProjection::vertical_perspective(), MapProjection::mercator(), 0.5).unwrap(),
    );
    frames.load(90.0, 2.0);
    assert_eq!(1, frames.tiles_at(0).len());

    frames.update(150.0, 2.0);
    assert_eq!(Vec::<DataTileID>::new(), frames.bare_tiles());
    let fallback_wraps: Vec<i16> =
        frames.pyramid().rendered().filter(|rendered| rendered.id.canonical.z == 0).map(|r| r.id.wrap).collect();
    assert_eq!(vec![1], fallback_wraps);
}

/// The first level costs a source that starts at zoom 1 the tiles of it that
/// the view doesn't show, and a Mercator map nothing.
#[test]
fn globe_first_level_requests() {
    let mut globe = Frames::new("vertical-perspective", Size::new(512, 512), 1);
    globe.load(60.0, 3.0);
    let mut mercator = Frames::new("mercator", Size::new(512, 512), 1);
    mercator.load(60.0, 3.0);
    assert_eq!(Vec::<CanonicalTileID>::new(), mercator.tiles_at(1));
    assert_eq!(4, globe.tiles_at(1).len());
    let view = globe.pyramid().cover().count() - 4;
    assert_eq!(view + 4, globe.requests.load(Ordering::SeqCst));
}

/// The first level goes once the planet's radius passes twice the
/// viewport's side, and on a flat map, and comes back as the globe shrinks
/// again.
#[test]
fn globe_first_level_is_released() {
    let mut frames = Frames::new("vertical-perspective", Size::new(512, 512), 1);
    frames.load(60.0, 3.0);
    assert_eq!(4, frames.tiles_at(1).len());

    // The planet's radius passes twice the viewport's side between these.
    frames.update(60.0, 3.6);
    assert_eq!(4, frames.tiles_at(1).len());
    frames.update(60.0, 3.7);
    assert_eq!(Vec::<CanonicalTileID>::new(), frames.tiles_at(1));

    frames.update(60.0, 3.0);
    assert_eq!(4, frames.tiles_at(1).len());
    frames.test.transform.set_projection(ViewProjection::mercator());
    frames.update(60.0, 3.0);
    assert_eq!(Vec::<CanonicalTileID>::new(), frames.tiles_at(1));
}

/// The globe is larger away from the equator at the same zoom, so the first
/// level is let go of at a lower zoom there.
#[test]
fn globe_first_level_is_released_sooner_away_from_the_equator() {
    let mut frames = Frames::new("vertical-perspective", Size::new(512, 512), 1);
    frames.latitude = 60.0;
    frames.load(60.0, 2.6);
    assert_eq!(4, frames.tiles_at(1).len());

    // At 60 degrees the planet is twice its size at the equator: its radius
    // passes twice the viewport's side a zoom lower.
    frames.update(60.0, 2.7);
    assert_eq!(Vec::<CanonicalTileID>::new(), frames.tiles_at(1));
}

/// A first level of sixteen tiles is not kept, nor one that the search for a
/// loaded parent would not reach.
#[test]
fn globe_first_level_is_not_kept_where_it_is_large_or_out_of_reach() {
    let mut large = Frames::new("vertical-perspective", Size::new(512, 512), 2);
    large.load(60.0, 3.0);
    assert_eq!(Vec::<CanonicalTileID>::new(), large.tiles_at(2));

    let mut out_of_reach = Frames::new("vertical-perspective", Size::new(512, 512), 1);
    out_of_reach.set_max_overscale_factor(Some(1));
    out_of_reach.load(60.0, 3.0);
    assert_eq!(Vec::<CanonicalTileID>::new(), out_of_reach.tiles_at(1));
    out_of_reach.set_max_overscale_factor(Some(2));
    out_of_reach.load(60.0, 3.0);
    assert_eq!(4, out_of_reach.tiles_at(1).len());
}
