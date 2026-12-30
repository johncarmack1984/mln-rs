// A render tile is a tile as a frame draws it: where it draws, its
// matrices, and what it copies of the tile and its render entry (its id,
// hold-for-fade state and whether it draws a visible layer) when the
// frame's update makes it. It lives in its render source, apart from the
// tile store. The frame's phases look the tile's contents up through its
// source, in the store by the tile's slot and id (`TileContent`, `FrameTile`);
// the store changes them only in the frame's update, before the layers read
// them.

use std::time::Duration;

use glam::{DMat4, Vec2};
use mln_gfx::shaders::layer_ubo::ProjectionUBO;
use mln_style::constants;
use mln_style::types::TranslateAnchorType;

use crate::camera::{ProjectionData, View};
use crate::draw::LayerFrame;
use crate::draw::identity::SimpleIdentity;
use crate::draw::projection::{TileTransform, tile_projection_ubo};
use crate::layer::layer_drawing::MadeFrom;
use crate::layer::render_layer::Layer;
use crate::layer::tile_input::TileData;
use crate::layer::tile_input::input::Find;
use crate::render::paint_parameters::TransformParameters;
use crate::render::pass::{Pass, Passes};
use crate::source::render_image_source::ImageTile;
use crate::tile::{DataTileID, OverscaledTileID, UnwrappedTileID};
use crate::tile_store::contents::Contents;
use crate::tile_store::tile::Tile;
use crate::tile_store::tile_mask::TileMask;

/// A tile of a source that the frame draws: its id, its projection, and
/// what of its contents the layers draw.
pub struct RenderTile {
    pub(crate) id: UnwrappedTileID,
    /// The projection contract for this tile; `matrix` is its main matrix.
    pub(crate) projection: ProjectionData,
    pub(crate) matrix: DMat4,
    /// Precomputed [`ProjectionUBO`] for [`TileTransform::NONE`], populated by
    /// [`set_projection`](Self::set_projection) so map-frame layers reuse it
    /// without locking the per-frame projection cache.
    projection_ubo: Option<ProjectionUBO>,

    /// The overscaled zoom level at which this tile's data was laid out
    /// (`>= id.canonical.z`).
    overscaled_z: u8,
    tile_hold_for_fade: bool,
    pub(crate) shadow_only: bool,
    /// Where the tile is among its source's, which finds its contents
    /// first; `None` for a tile that isn't among a source's.
    slot: Option<usize>,
    /// How the tile fades, while it does.
    pub(crate) fade: Option<RenderFade>,
    /// Whether the frame has the tile only for another that fades with its
    /// image: no layer draws it.
    pub(crate) fade_parent_only: bool,
    /// The parts of the tile's extent that should be drawn, omitting sub-tiles
    /// covered by finer rendered tiles.
    pub(crate) mask: TileMask,
}

/// How a render tile fades
/// ([`TileFade`](crate::tile_store::source_tiles::TileFade)), with its
/// parent's index among its source's render tiles.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RenderFade {
    pub(crate) parent: Option<usize>,
    pub(crate) elapsed: Duration,
    pub(crate) fade_in: bool,
}

impl RenderTile {
    /// The render tile of `tile`, at `slot` of its source's tiles, drawn as
    /// `id`, before its first update.
    pub(crate) fn new(id: UnwrappedTileID, tile: &Tile, slot: usize, hold_for_fade: bool) -> Self {
        RenderTile { slot: Some(slot), ..RenderTile::of_data_id(id, tile.id, hold_for_fade) }
    }

    /// The render tile of the canonical tile `data_id`, drawn as `id`, before
    /// it is updated, which isn't among a source's tiles.
    pub(crate) fn of_data_id(id: UnwrappedTileID, data_id: DataTileID, hold_for_fade: bool) -> Self {
        debug_assert_eq!(id.canonical, data_id.canonical);
        RenderTile {
            id,
            projection: ProjectionData::default(),
            // `set_projection` sets it.
            matrix: DMat4::ZERO,
            projection_ubo: None,
            overscaled_z: data_id.overscaled_z,
            tile_hold_for_fade: hold_for_fade,
            shadow_only: false,
            slot: None,
            fade: None,
            fade_parent_only: false,
            mask: TileMask::Whole,
        }
    }

    /// The render tile of `tile_id`, drawn as `id`, before it is updated,
    /// which isn't among a source's tiles.
    pub(crate) fn of_tile_id(id: UnwrappedTileID, tile_id: OverscaledTileID, hold_for_fade: bool) -> Self {
        Self::of_data_id(id, tile_id.data_id(), hold_for_fade)
    }

    /// Sets the tile's draw mask.
    pub(crate) fn with_mask(self, mask: TileMask) -> Self {
        RenderTile { mask, ..self }
    }

    /// The layer's translation in tile units, rotated for its anchor.
    #[must_use]
    pub fn tile_unit_translation(
        id: &UnwrappedTileID,
        translation: [f32; 2],
        anchor: TranslateAnchorType,
        state: &View,
    ) -> [f32; 2] {
        if translation[0] == 0.0 && translation[1] == 0.0 {
            return [0.0, 0.0];
        }
        let angle = if anchor == TranslateAnchorType::Viewport { state.bearing_rad() as f32 } else { 0.0f32 };
        let translate = Vec2::from_angle(angle).rotate(Vec2::new(translation[0], translation[1]));
        let zoom = state.zoom() as f32;
        [id.pixels_to_tile_units(translate.x, zoom), id.pixels_to_tile_units(translate.y, zoom)]
    }

    /// The id the tile draws as: its world copy of the tile.
    #[must_use]
    pub fn id(&self) -> UnwrappedTileID {
        self.id
    }

    /// The wrap-free canonical tile id in the tile store.
    #[must_use]
    pub fn data_id(&self) -> DataTileID {
        DataTileID::new(self.overscaled_z, self.id.canonical)
    }

    /// The tile's overscaled id in this world copy.
    #[must_use]
    pub fn overscaled_tile_id(&self) -> OverscaledTileID {
        self.id.overscale_to(self.overscaled_z)
    }

    /// Where the tile is among its source's, as of its last update; `None`
    /// for a tile that isn't among a source's.
    #[must_use]
    pub fn slot(&self) -> Option<usize> {
        self.slot
    }

    /// Whether the tile stays only while a placement fades its marks out.
    #[must_use]
    pub fn hold_for_fade(&self) -> bool {
        self.tile_hold_for_fade
    }

    /// The tile's projection in the frame.
    #[must_use]
    pub fn projection(&self) -> &ProjectionData {
        &self.projection
    }

    /// The tile's main matrix in the frame: its projection's.
    #[must_use]
    pub fn matrix(&self) -> &DMat4 {
        &self.matrix
    }

    /// The parts of the tile's extent that should be drawn, omitting sub-tiles
    /// covered by finer rendered tiles.
    #[must_use]
    pub fn mask(&self) -> &TileMask {
        &self.mask
    }

    /// Sets the tile's projection and its standard matrix for `transform`.
    pub(crate) fn set_projection(&mut self, transform: &TransformParameters) {
        self.projection = transform.view.projection_data_with(&self.id, &transform.proj_matrix);
        self.matrix = self.projection.main_matrix;
        self.projection_ubo = Some(self.projection.ubo());
    }
}

/// What a frame's tile shows the layers of its source: its contents in the
/// tile store, or an image source's image, which each of the source's
/// tiles draws.
#[derive(Clone, Copy)]
pub(crate) enum TileContent<'a> {
    Tile(&'a Contents),
    Image(&'a ImageTile),
}

impl TileContent<'_> {
    /// The bucket or the raster, raster-dem or image contents that the
    /// content shows at `place`, with the stamp of `mask` (for raster and
    /// raster-dem tiles) or the mesh/resource revision and the DEM's border
    /// generation.
    pub(crate) fn stamp(self, place: ViewPlace, mask: &TileMask) -> Option<(SimpleIdentity, [u64; 2])> {
        match (self, place) {
            (TileContent::Tile(contents), place) => contents.stamp(place, mask),
            (TileContent::Image(image), ViewPlace::Own) => Some(image.stamp()),
            (TileContent::Image(_), ViewPlace::Laid(_)) => None,
        }
    }

    /// The box that the content draws over, in its tile's units: min x,
    /// min y, max x, max y. A tile's contents draw over the tile; an image
    /// source's image over the box of its quad's corners, which may reach
    /// past the tile.
    pub(crate) fn bounds(self) -> [i32; 4] {
        match self {
            TileContent::Tile(_) => TILE_BOUNDS,
            TileContent::Image(image) => image.bounds,
        }
    }
}

/// The box of a whole tile, in its units.
pub(crate) const TILE_BOUNDS: [i32; 4] = [0, 0, constants::EXTENT, constants::EXTENT];

/// Whether `bounds`, a box in the units of the tile `tile`, covers part of
/// the tile `other`. A box that only touches its edge doesn't.
pub(crate) fn overlaps(tile: &UnwrappedTileID, bounds: [i32; 4], other: &UnwrappedTileID) -> bool {
    // Both boxes in the tile units of the finer of the two zooms, from the
    // west edge of world copy 0. Up to zoom 30 they stay under 2^62, which
    // an `i64` holds; an `i128` holds a box far outside a tile 32 zooms
    // above the other.
    let zoom = tile.canonical.z.max(other.canonical.z);
    if zoom <= 30 {
        overlaps_in::<i64>(tile, bounds, other, zoom)
    } else {
        overlaps_in::<i128>(tile, bounds, other, zoom)
    }
}

/// [`overlaps`] at `zoom`, in `T`.
fn overlaps_in<T>(tile: &UnwrappedTileID, bounds: [i32; 4], other: &UnwrappedTileID, zoom: u8) -> bool
where
    T: Copy
        + PartialOrd
        + From<i16>
        + From<i32>
        + From<u32>
        + std::ops::Add<Output = T>
        + std::ops::Mul<Output = T>
        + std::ops::Shl<u8, Output = T>,
{
    let place = |id: &UnwrappedTileID| {
        let shift = zoom - id.canonical.z;
        let column = (T::from(id.wrap) << id.canonical.z) + T::from(id.canonical.x);
        let extent = T::from(constants::EXTENT);
        ((column * extent) << shift, (T::from(id.canonical.y) * extent) << shift, shift)
    };
    let (left, top, shift) = place(tile);
    let [min_x, min_y, max_x, max_y] = bounds.map(|bound| T::from(bound) << shift);
    let (other_left, other_top, other_shift) = place(other);
    let other_extent = T::from(constants::EXTENT) << other_shift;
    left + min_x < other_left + other_extent
        && other_left < left + max_x
        && top + min_y < other_top + other_extent
        && other_top < top + max_y
}

/// Where a tile's contents keep what they show a layer. The frame's found
/// tiles keep it for layers of every type in one list, so a place of one
/// type's inputs can reach another's
/// [`Find::at`](crate::layer::tile_input::input::Find::at), which asserts
/// that it doesn't.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ViewPlace {
    /// The layer's place among the layers of the tile's layout.
    Laid(usize),
    /// The tile's own contents, a raster or raster-dem tile's or an image
    /// source's image, which every layer of its source draws.
    Own,
}

/// What a layer draws of a frame's tile: the tile, the bucket or contents
/// it shows the layer, and the generations of their mask or mesh and of
/// their DEM's border. It changes whenever the layer's draws of the tile
/// would.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TileStamp {
    pub(crate) tile: OverscaledTileID,
    /// Original source tile wrap before drape re-wrapping; placement state in
    /// drape draws can fall back to this wrap when the drawing wrap has none.
    pub(crate) source_wrap: i16,
    pub(crate) bucket: Option<SimpleIdentity>,
    pub(crate) generations: [u64; 2],
    /// Whether the source tile has an active fade (e.g. a fading child tile
    /// with no bucket of its own).
    pub(crate) fading: bool,
}

/// A layer's tile of a frame, as the frame's update found it: its index
/// among its source's render tiles, and where what it shows the layer is in
/// its contents ([`Find::find`](crate::layer::tile_input::input::Find::find)).
#[derive(Clone, Copy, Debug)]
pub(crate) struct FoundTile {
    pub(crate) tile: usize,
    pub(crate) view: Option<ViewPlace>,
}

/// A render tile of a frame, with what it holds for a layer of the type
/// `T` and the world copy the layer draws it in.
pub struct FrameTile<'a, T: Layer> {
    pub(crate) tile: &'a RenderTile,
    /// The world copy the layer draws the tile in: its own, but in a drape
    /// one by the drape's.
    wrap: i16,
    data: Option<TileData<'a, T>>,
    fade: Option<TileFade<'a, T>>,
}

/// How a frame's tile fades in, from its parent's image or from nothing,
/// or out to the parent's image, as its parent replaces it, for a layer of
/// the type `T` that fades tiles
/// ([`Layer::tile_fade`](crate::layer::Layer::tile_fade)).
pub struct TileFade<'a, T: Layer> {
    parent: Option<(OverscaledTileID, TileData<'a, T>)>,
    elapsed: Duration,
    fade_in: bool,
}

impl<T: Layer> Clone for TileFade<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T: Layer> Copy for TileFade<'_, T> {}

impl<'a, T: Layer> TileFade<'a, T> {
    pub(crate) fn new(parent: Option<(OverscaledTileID, TileData<'a, T>)>, elapsed: Duration, fade_in: bool) -> Self {
        TileFade { parent, elapsed, fade_in }
    }

    /// The loaded tile above the tile, whose image it blends with, and what
    /// that holds for the layer; `None` for a tile that fades in over what
    /// is under it.
    #[must_use]
    pub fn parent(self) -> Option<(OverscaledTileID, TileData<'a, T>)> {
        self.parent
    }

    /// How much of the tile shows at the frame's time, from 0 to 1, for a
    /// layer that fades tiles over `duration`: of its own image rather than
    /// its parent's where it has a parent, and otherwise its opacity.
    #[must_use]
    pub fn shown(self, duration: Duration) -> f32 {
        let done =
            if duration.is_zero() { 1.0 } else { (self.elapsed.as_secs_f32() / duration.as_secs_f32()).min(1.0) };
        if self.fade_in { done } else { 1.0 - done }
    }
}

impl<T: Layer> Clone for FrameTile<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T: Layer> Copy for FrameTile<'_, T> {}

impl<'a, T: Layer> FrameTile<'a, T> {
    /// The tile `tile` holding nothing for the layer, without fade.
    #[must_use]
    pub(crate) fn empty(tile: &'a RenderTile) -> Self {
        FrameTile { tile, wrap: tile.id.wrap, data: None, fade: None }
    }

    /// The tile `tile`, which shows `content`, as the layer `layer_id`
    /// sees it, and where it found what the tile holds for the layer.
    #[must_use]
    pub(crate) fn find(
        tile: &'a RenderTile,
        content: Option<TileContent<'a>>,
        layer_id: &str,
    ) -> (Self, Option<ViewPlace>) {
        let found = content.and_then(|content| <T::Input as Find<T::Style>>::find(content, layer_id));
        let frame_tile = FrameTile { tile, wrap: tile.id.wrap, data: found.map(|(data, _)| data), fade: None };
        (frame_tile, found.map(|(_, place)| place))
    }

    /// The tile `tile`, which shows `content`, as the layer `layer_id`
    /// sees it, with what it holds for the layer at `view` in `content`,
    /// where [`find`](Self::find) found it.
    #[must_use]
    pub(crate) fn at(
        tile: &'a RenderTile,
        content: Option<TileContent<'a>>,
        layer_id: &str,
        view: Option<ViewPlace>,
    ) -> Self {
        let data = content.zip(view).and_then(|(content, place)| <T::Input as Find<T::Style>>::at(content, place));
        debug_assert_eq!(data.is_some(), view.is_some(), "a tile's contents changed since the frame's update");
        debug_assert!(
            data.is_none_or(|data| <T::Input as Find<T::Style>>::is_for(data, layer_id)),
            "a layer found at another's place"
        );
        FrameTile { tile, wrap: tile.id.wrap, data, fade: None }
    }

    /// The tile, which fades as `fade` says.
    #[must_use]
    pub(crate) fn with_fade(self, fade: Option<TileFade<'a, T>>) -> Self {
        FrameTile { fade, ..self }
    }

    /// How the tile fades in the map's frame, while it does; never in a
    /// drape.
    #[must_use]
    pub fn fade(self) -> Option<TileFade<'a, T>> {
        self.fade
    }

    /// The tile, drawn in the world copy `wrap`.
    #[must_use]
    pub(crate) fn in_copy(self, wrap: i16) -> Self {
        FrameTile { wrap, ..self }
    }

    /// What the layer's value of the tile is made from, if the tile holds
    /// anything for the layer ([`TileContent::stamp`]).
    pub(crate) fn made_from(self) -> Option<MadeFrom> {
        self.data.map(|data| <T::Input as Find<T::Style>>::made_from(data, &self.tile.mask))
    }

    /// Whether only the sun sees this tile. Skip all camera draws for it.
    #[must_use]
    pub fn shadow_only(&self) -> bool {
        self.tile.shadow_only
    }

    /// The parts of the tile's extent that should be drawn, omitting sub-tiles
    /// covered by finer rendered tiles.
    #[must_use]
    pub fn mask(&self) -> &'a TileMask {
        &self.tile.mask
    }

    /// The tile as the frame draws it.
    #[must_use]
    pub fn render_tile(self) -> &'a RenderTile {
        self.tile
    }

    /// What the tile holds for the layer, if anything.
    pub fn data(self) -> Option<TileData<'a, T>> {
        self.data
    }

    /// [`data`](Self::data), if it was laid out to draw in `pass`.
    pub fn data_for_pass(self, pass: Pass) -> Option<TileData<'a, T>> {
        self.data.filter(|&data| <T::Input as Find<T::Style>>::passes(data).contains(pass))
    }

    /// [`data`](Self::data), if it was laid out to draw in any of `passes`.
    pub fn data_for_any_pass(self, passes: Passes) -> Option<TileData<'a, T>> {
        self.data.filter(|&data| <T::Input as Find<T::Style>>::passes(data).intersects(passes))
    }

    /// The tile's id.
    #[must_use]
    pub fn id(self) -> OverscaledTileID {
        self.tile.overscaled_tile_id()
    }

    /// The id that the layer draws the tile under: its own, but in a drape
    /// in the world copy the drape draws it in.
    #[must_use]
    pub fn draw_id(self) -> OverscaledTileID {
        OverscaledTileID { wrap: self.wrap, ..self.id() }
    }

    /// The tile's shader projection block with no translation and the frame's
    /// main projection matrix, reusing the precomputed block on the map frame
    /// without locking the per-frame projection cache.
    #[must_use]
    pub fn base_projection_ubo(self, frame: &LayerFrame<'_>) -> ProjectionUBO {
        if !frame.is_drape()
            && self.wrap == self.tile.id.wrap
            && let Some(ubo) = self.tile.projection_ubo
        {
            return ubo;
        }
        tile_projection_ubo(&self.draw_id().to_unwrapped(), frame, TileTransform::NONE)
    }
}

#[cfg(test)]
mod tests {
    use mln_style::constants::EXTENT;
    use mln_style::tile_id::CanonicalTileID;

    use super::*;

    fn tile(wrap: i16, z: u8, x: u32, y: u32) -> UnwrappedTileID {
        UnwrappedTileID::with_wrap(wrap, CanonicalTileID::new(z, x, y))
    }

    /// A box overlaps the tiles it covers part of, in its tile's world copy:
    /// the neighbors it reaches into, but not those it only touches, and
    /// coarser tiles that hold part of it and finer tiles it covers part of.
    #[test]
    fn a_box_overlaps_the_tiles_it_covers_part_of() {
        let inside = [1000, 1000, 7000, 7000];
        // From the tile's west half to a quarter into its eastern neighbor.
        let east = [EXTENT / 2, 0, EXTENT + EXTENT / 4, EXTENT];
        // West of its tile, in the next world copy's westernmost tile.
        let west = [-EXTENT / 4, 0, EXTENT / 4, EXTENT];
        // The tile's north-east quarter, and a sliver past its east edge.
        let sliver = [EXTENT / 2, 0, EXTENT + 8, EXTENT / 2];
        let cases = [
            // Each world copy of a box overlaps the tiles of its own.
            (tile(0, 3, 5, 2), inside, tile(0, 3, 5, 2), true),
            (tile(0, 3, 5, 2), inside, tile(-1, 3, 5, 2), false),
            (tile(-1, 3, 5, 2), inside, tile(-1, 3, 5, 2), true),
            (tile(-1, 3, 5, 2), inside, tile(0, 3, 5, 2), false),
            (tile(0, 3, 5, 2), east, tile(0, 3, 6, 2), true),
            (tile(0, 3, 5, 2), east, tile(0, 3, 4, 2), false),
            (tile(0, 3, 5, 2), east, tile(0, 3, 5, 3), false),
            (tile(0, 3, 5, 2), east, tile(0, 3, 5, 1), false),
            (tile(1, 3, 0, 2), west, tile(0, 3, 7, 2), true),
            (tile(1, 3, 0, 2), west, tile(1, 3, 0, 2), true),
            (tile(1, 3, 0, 2), west, tile(1, 3, 7, 2), false),
            // The parent and the world hold the sliver's box, and so does
            // the parent's eastern neighbor, which the sliver reaches.
            (tile(0, 3, 5, 2), sliver, tile(0, 2, 2, 1), true),
            (tile(0, 3, 5, 2), sliver, tile(0, 0, 0, 0), true),
            (tile(0, 3, 5, 2), sliver, tile(0, 2, 3, 1), true),
            (tile(0, 3, 5, 2), sliver, tile(0, 2, 2, 0), false),
            // Of the tile's children only the north-east one, and of the
            // eastern neighbor's only the north-west one.
            (tile(0, 3, 5, 2), sliver, tile(0, 4, 11, 4), true),
            (tile(0, 3, 5, 2), sliver, tile(0, 4, 10, 4), false),
            (tile(0, 3, 5, 2), sliver, tile(0, 4, 11, 5), false),
            (tile(0, 3, 5, 2), sliver, tile(0, 4, 12, 4), true),
            (tile(0, 3, 5, 2), sliver, tile(0, 4, 12, 5), false),
            // At zoom 10, the sliver is the first of eight columns of the
            // eastern neighbor's tiles.
            (tile(0, 3, 5, 2), sliver, tile(0, 10, 6 * 128, 2 * 128), true),
            (tile(0, 3, 5, 2), sliver, tile(0, 10, 6 * 128 + 1, 2 * 128), false),
            // 32 zooms apart, a box at a corner of the tile holds the
            // deepest tile there, and one far east of the tile doesn't.
            (tile(0, 0, 0, 0), [0, 0, 1, 1], tile(0, 32, 0, 0), true),
            (tile(1, 0, 0, 0), [i32::MAX - 10, 0, i32::MAX, 10], tile(0, 32, 0, 0), false),
            // 30 zooms apart, the farthest world copies and the widest box
            // still compare exactly.
            (
                tile(i16::MAX, 0, 0, 0),
                [i32::MIN, i32::MIN, i32::MAX, i32::MAX],
                tile(i16::MAX, 30, (1 << 30) - 1, 0),
                true,
            ),
            (tile(i16::MIN, 0, 0, 0), [0, 0, 1, 1], tile(i16::MAX, 30, 0, 0), false),
        ];
        for (tile, bounds, other, expected) in cases {
            assert_eq!(expected, overlaps(&tile, bounds, &other), "{bounds:?} of {tile:?} over {other:?}");
        }
    }
}
