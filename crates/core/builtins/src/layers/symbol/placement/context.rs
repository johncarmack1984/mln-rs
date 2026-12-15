//! What placing one bucket's symbols reads of the bucket, its tile and its
//! layer.

use glam::Vec2;
use mln_engine::camera::{ProjectionData, TileProjector, View};
use mln_engine::draw::RenderTile;
use mln_engine::draw::ground::TerrainElevation;
use mln_engine::placement::{CollisionGroup, Overlap};
use mln_engine::tile::UnwrappedTileID;
use mln_style::constants::{EXTENT, TILE_SIZE_D};
use mln_style::geometry::Point;
use mln_style::layers::symbol_layer_properties::SymbolLayoutProperties;
use mln_style::property::stage::PossiblyEvaluated;
use mln_style::types::{IconTextFitType, SymbolPlacementType, SymbolZOrderType};

use super::camera_filter::CameraFilterPass;
use super::collision::{CollisionBoundaries, PartCollision, icon_overlap, text_overlap};
use super::state::SymbolPlacementState;
use super::{BucketPlacementData, PlacedTile, SymbolTranslate};
use crate::layers::symbol::alignment::LabelAlignment;
use crate::layers::symbol::bucket::{SymbolBucket, ZoomEvaluatedSize, symbols_by_viewport_y_into};
use crate::layers::symbol::instance::{IconPart, SymbolInstance};
use crate::layers::symbol::projection::{LabelPlaneProjector, SymbolHeights};

/// A symbol layer's `*-translate` in the tile's units.
pub(crate) fn translation(
    tile_id: &UnwrappedTileID,
    translate: &SymbolTranslate,
    view: &View,
    screen_space: bool,
) -> Vec2 {
    // A screen-space symbol takes its translate in the screen matrix.
    if screen_space {
        return Vec2::ZERO;
    }
    Vec2::from(RenderTile::tile_unit_translation(tile_id, translate.offset, translate.anchor, view))
}

/// The projection without the horizon plane, so nothing on it counts as
/// hidden behind the planet.
fn without_horizon(mut data: ProjectionData) -> ProjectionData {
    data.clipping_plane = glam::DVec4::ZERO;
    data
}

/// What a placement decides of a bucket before it places its symbols.
#[derive(Clone, Copy)]
pub(crate) struct BucketOptions {
    /// The bucket's symbols skip their fade in.
    pub(crate) just_reloaded: bool,
    pub(crate) collision_group: CollisionGroup,
    /// The tile's borders, in tile mode.
    pub(crate) tile_borders: Option<CollisionBoundaries>,
    pub(crate) avoid_edges: Option<CollisionBoundaries>,
    /// The view's pitch factor ([`PartCollision::pitch_factor`]).
    pub(crate) pitch_factor: f32,
    /// Whether the placement records the shapes it tests
    /// ([`PartCollision::every_circle`]).
    pub(crate) records_shapes: bool,
}

/// What placing the symbols of one bucket reads.
pub(crate) struct PlacementContext<'a> {
    pub(crate) bucket: &'a SymbolBucket,
    pub(crate) state: &'a SymbolPlacementState,
    pub(crate) data: &'a BucketPlacementData,
    pub(crate) view: &'a View,
    /// The bucket's symbols skip their fade in: placement hasn't placed it
    /// since its tile showed it.
    pub(crate) just_reloaded: bool,
    pub(crate) bearing: f32,
    /// Tile units to pixels at the tile's own zoom.
    pub(crate) pixel_ratio: f32,
    /// The scale of the placement's zoom over the tile's.
    scale: f32,
    pub(crate) text_alignment: LabelAlignment,
    keep_text_upright: bool,
    /// The tile's projection; screen-space symbols are drawn over the view,
    /// so the planet doesn't hide them.
    pub(crate) tile_projector: TileProjector<'a>,
    text_plane: LabelPlaneProjector<'a>,
    /// What the bucket's symbols stand on.
    heights: SymbolHeights<'a>,
    // Labels collide where `*-translate` puts them, line labels' circles
    // included.
    text_translation: Vec2,
    icon_translation: Vec2,
    /// The group the bucket's symbols collide with, and are in.
    pub(crate) collision_group: CollisionGroup,
    /// The view's pitch factor ([`PartCollision::pitch_factor`]).
    pitch_factor: f32,
    pub(crate) text_size: ZoomEvaluatedSize,
    pub(crate) icon_size: ZoomEvaluatedSize,
    pub(crate) text_overlap_mode: Overlap,
    pub(crate) icon_overlap_mode: Overlap,
    /// A symbol whose parts always overlap shows even where placement left
    /// it out of the grid, as outside it. A part that always overlaps beside
    /// one that doesn't waits for placement, as it may hide with it.
    pub(crate) always_show_text: bool,
    pub(crate) always_show_icon: bool,
    pub(crate) has_icon_text_fit: bool,
    /// The tile's borders, in tile mode.
    pub(crate) tile_borders: Option<CollisionBoundaries>,
    /// The tile borders the symbols stay inside, in tile mode.
    pub(crate) avoid_edges: Option<CollisionBoundaries>,
    /// Whether the placement records the shapes it tests.
    records_shapes: bool,
    /// Which symbols pass the part of the layers' filter that reads the
    /// camera.
    pub(crate) camera_filter: CameraFilterPass<'a>,
}

impl<'a> PlacementContext<'a> {
    /// The context for placing `bucket`, `data`'s bucket, seen from `view`,
    /// its symbols standing on `ground` where terrain draws.
    pub(crate) fn new(
        data: &'a BucketPlacementData,
        bucket: &'a SymbolBucket,
        state: &'a SymbolPlacementState,
        view: &'a View,
        ground: Option<&'a TerrainElevation>,
        placement_zoom: f32,
        options: BucketOptions,
    ) -> Self {
        let BucketOptions { just_reloaded, collision_group, tile_borders, avoid_edges, pitch_factor, records_shapes } =
            options;
        let tile = &data.tile;
        let overscaled_id = tile.overscaled_id;
        let pixels_to_tile_units = tile.id.pixels_to_tile_units(1.0, placement_zoom);
        // In doubles, where the tile's overscaled zoom sits far below.
        let scale = 2f64.powf(f64::from(placement_zoom - f32::from(overscaled_id.overscaled_z))) as f32;
        let pixel_ratio = (TILE_SIZE_D * f64::from(overscaled_id.overscale_factor()) / f64::from(EXTENT)) as f32;

        let layout = &*bucket.layout;
        let text_alignment = LabelAlignment::text(layout);
        let keep_text_upright = *layout.text_keep_upright.uniform();
        let screen_space = *layout.symbol_screen_space.uniform();
        let text_translation = translation(&tile.id, &data.text_translate, view, screen_space);
        let icon_translation = translation(&tile.id, &data.icon_translate, view, screen_space);
        let projection = if screen_space { without_horizon(tile.projection) } else { tile.projection };
        let tile_projector = TileProjector::with_data(view, &tile.id, projection);
        let heights = SymbolHeights::new(ground, tile.id, layout);
        let plane = |alignment, translation| {
            LabelPlaneProjector::new(&tile_projector, heights, alignment, pixels_to_tile_units, translation)
        };

        let text_overlap_mode = text_overlap(layout);
        let icon_overlap_mode = icon_overlap(layout);
        let text_always = text_overlap_mode == Overlap::Always;
        let icon_always = icon_overlap_mode == Overlap::Always;
        let has_icons = bucket.has_icon_data() || bucket.has_sdf_icon_data();
        PlacementContext {
            bucket,
            state,
            data,
            view,
            just_reloaded,
            bearing: -view.bearing_rad() as f32,
            pixel_ratio,
            scale,
            text_alignment,
            keep_text_upright,
            text_plane: plane(text_alignment, text_translation),
            heights,
            tile_projector,
            text_translation,
            icon_translation,
            collision_group,
            pitch_factor,
            text_size: bucket.text_size_binder.evaluate_for_zoom(f64::from(placement_zoom)),
            icon_size: bucket.icon_size_binder.evaluate_for_zoom(f64::from(placement_zoom)),
            text_overlap_mode,
            icon_overlap_mode,
            always_show_text: text_always && (icon_always || !has_icons || *layout.icon_optional.uniform()),
            always_show_icon: icon_always
                && (text_always || !bucket.has_text_data() || *layout.text_optional.uniform()),
            has_icon_text_fit: *layout.icon_text_fit.uniform() != IconTextFitType::None,
            tile_borders,
            avoid_edges,
            records_shapes,
            camera_filter: CameraFilterPass::new(bucket, data, view),
        }
    }

    pub(crate) fn layout(&self) -> &'a SymbolLayoutProperties<PossiblyEvaluated> {
        &self.bucket.layout
    }

    pub(crate) fn tile(&self) -> &'a PlacedTile {
        &self.data.tile
    }

    /// How the bucket's text collides.
    pub(crate) fn text_collision(&self) -> PartCollision<'_> {
        self.collision(&self.text_plane, self.text_translation, self.text_overlap_mode)
    }

    /// How `icon` collides: its box turns and pitches as the icon draws.
    pub(crate) fn icon_collision(&self, icon: &IconPart) -> PartCollision<'_> {
        PartCollision { alignment: LabelAlignment::icon(self.layout(), icon.rotation), ..self.fitted_icon_collision() }
    }

    /// How an icon fitted to its text collides where it follows the text to
    /// a variable anchor: its box turns and pitches as the text's.
    pub(crate) fn fitted_icon_collision(&self) -> PartCollision<'_> {
        // Icons' boxes never follow lines, which alone read the label plane.
        self.collision(&self.text_plane, self.icon_translation, self.icon_overlap_mode)
    }

    fn collision<'s>(
        &'s self,
        label_plane: &'s LabelPlaneProjector<'a>,
        translation: Vec2,
        overlap_mode: Overlap,
    ) -> PartCollision<'s> {
        PartCollision {
            tile_projector: &self.tile_projector,
            label_plane,
            heights: self.heights,
            translation,
            pixel_ratio: self.pixel_ratio,
            scale: self.scale,
            pitch_factor: self.pitch_factor,
            overlap_mode,
            alignment: self.text_alignment,
            keep_upright: self.keep_text_upright,
            avoid_edges: self.avoid_edges.as_ref(),
            collision_group: self.collision_group,
            every_circle: self.records_shapes,
        }
    }

    /// The indices of the bucket's symbols in its sort key range, in the
    /// order to place them: foreground first where they sort by viewport y.
    pub(crate) fn bucket_symbols(&self) -> Vec<usize> {
        let mut order = Vec::new();
        self.bucket_symbols_into(&mut order);
        order
    }

    /// [`bucket_symbols`](Self::bucket_symbols), into `order`, which it
    /// clears first.
    pub(crate) fn bucket_symbols_into(&self, order: &mut Vec<usize>) {
        let symbols = &self.bucket.symbol_instances;
        if *self.layout().symbol_z_order.uniform() == SymbolZOrderType::ViewportY {
            symbols_by_viewport_y_into(symbols, self.bearing, order);
            order.reverse();
            return;
        }
        order.clear();
        order.extend(self.bucket.symbols_in(self.data.sort_key_range.as_ref(), symbols.len()));
    }

    /// How far `symbol` is from the camera, along the view, over the map
    /// center's distance ([`EvaluationContext::distance_from_camera`]): its
    /// anchor, where it stands, before `*-translate`.
    ///
    /// [`EvaluationContext::distance_from_camera`]: mln_style::expression::EvaluationContext::distance_from_camera
    pub(crate) fn distance_from_camera(&self, symbol: &SymbolInstance) -> f64 {
        let anchor = symbol.anchor.point;
        let elevation = self.heights.at(anchor, symbol.height_offset);
        let point = Point::new(f64::from(anchor.x), f64::from(anchor.y));
        self.tile_projector.project(&point, f64::from(elevation)).signed_distance_from_camera
            / self.view.camera_to_center_distance()
    }

    /// Whether the bucket places its text along lines.
    pub(crate) fn along_line(&self) -> bool {
        *self.layout().symbol_placement.uniform() != SymbolPlacementType::Point
    }
}
