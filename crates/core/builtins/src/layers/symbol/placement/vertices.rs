//! A bucket's vertices after a placement: each run's opacity, and where its
//! quads draw, for labels that follow lines, take variable anchors or turn
//! upright.

use std::num::NonZeroU32;

use glam::Vec2;
use mln_engine::camera::{TileProjector, View};
use mln_engine::draw::ground::TerrainElevation;
use mln_engine::placement::Overlap;
use mln_engine::text::constants::ONE_EM;
use mln_style::geometry::Point;
use mln_style::hash::HashSet;
use mln_style::types::{IconTextFitType, TextRotationAlignmentType, TextWritingModeType};

use super::collision::{icon_overlap, text_overlap};
use super::context::translation;
use super::state::{BufferPlacementState, SymbolPlacementState};
use super::{
    BucketPlacementData, JointOpacityState, JointPlacement, PlacedTile, SymbolTranslate, Symbols, VariableOffset,
};
use crate::layers::symbol::alignment::{Alignment, LabelAlignment};
use crate::layers::symbol::bucket::{Buffer, SymbolBucket};
use crate::layers::symbol::instance::{Justification, TextPart};
use crate::layers::symbol::projection::{
    LabelPlaneProjector, LineLabelAlignment, LineLabelProjection, LinePlacerScratch, SymbolHeights,
    add_dynamic_attributes, evaluate_size_for_feature, hide_glyphs, reproject_line_labels, tile_skew_vectors,
};

/// Appends `n` copies of `value` to `v`.
fn extend<T: Copy>(v: &mut Vec<T>, n: usize, value: T) {
    v.extend(std::iter::repeat_n(value, n));
}

/// What the current placement shows of the symbols, on the ground its
/// symbols stand on, where terrain draws, and what the update lays the
/// buckets' positions out from.
pub(super) struct Shown<'a> {
    pub(super) symbols: &'a Symbols,
    pub(super) ground: Option<&'a TerrainElevation>,
    pub(super) stamps: UpdateStamps,
    pub(super) line_placer: &'a mut LinePlacerScratch,
}

/// Tells the updates apart by what a bucket's dynamic positions are laid
/// out from, so that an update leaves the positions laid out from the same
/// inputs as they are, and the draws don't copy them again.
#[derive(Debug, Default)]
pub(crate) struct PositionsInputs {
    /// Counts the changes to what placement shows: the opacity updates,
    /// which hide symbols and follow the placements and the cross-tile
    /// ids, and the placements dropped.
    placement: u64,
    /// Counts the `(view, ground_id)` pairs the updates had, and holds the
    /// last.
    view: u64,
    last_view: Option<View>,
    last_ground: Option<u64>,
}

impl PositionsInputs {
    /// The stamps of an update at `view`, which updates the buckets'
    /// opacities where `opacities` says, on the terrain surface `ground`
    /// (by its [`TerrainElevation::id`]).
    pub(crate) fn update(&mut self, opacities: bool, view: &View, ground: Option<u64>) -> UpdateStamps {
        if opacities {
            self.forget_placement();
        }
        if self.last_view.as_ref() != Some(view) || self.last_ground != ground {
            self.view = self.view.wrapping_add(1);
            self.last_view = Some(view.clone());
            self.last_ground = ground;
        }
        UpdateStamps { placement: self.placement, view: self.view }
    }

    /// Notes that what placement shows changed, as when it drops its
    /// placement.
    pub(crate) fn forget_placement(&mut self) {
        self.placement = self.placement.wrapping_add(1);
    }
}

/// What one update lays out positions from ([`PositionsInputs`]): what
/// placement shows, and the `(view, ground)` revision.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct UpdateStamps {
    placement: u64,
    view: u64,
}

/// What a bucket's dynamic positions, the leader's or a layer's own, were
/// laid out from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct PositionsStamp {
    /// What placement showed: the hidden symbols, their orientations, and
    /// their variable anchors.
    placement: u64,
    /// The bucket's cross-tile id revision, so reindexing one bucket
    /// invalidates its own positions without invalidating other layers.
    cross_tile_ids_revision: u32,
    /// For positions that follow the camera, such as those of labels along
    /// lines or at variable anchors: the view, the tile as it drew under
    /// it, and the text's and the icons' translations in tile units.
    view: Option<(u64, PlacedTile, [Vec2; 2])>,
}

impl Shown<'_> {
    /// The orientation the symbol `id` shows in, where its bucket places
    /// either.
    fn orientation_of(&self, allow_vertical: bool, id: Option<NonZeroU32>) -> Option<TextWritingModeType> {
        if !allow_vertical {
            return None;
        }
        self.symbols.placed_orientations.get(&id?).copied()
    }

    /// Whether the text run `run` of `text`, `vertical` or not, is the one
    /// its label at a variable anchor shows: of the orientation it was
    /// placed in, where its bucket places either (`allow_vertical`), and of
    /// the justification its anchor takes.
    fn shows_run(
        &self,
        allow_vertical: bool,
        text: &TextPart,
        id: Option<NonZeroU32>,
        run: usize,
        orientation: TextWritingModeType,
    ) -> bool {
        let shown = self.orientation_of(allow_vertical, id);
        if allow_vertical && shown != Some(orientation) {
            return false;
        }
        let Some(offset) = id.and_then(|id| self.symbols.variable_offsets.get(&id)) else {
            return false;
        };
        orientation == TextWritingModeType::Vertical
            || text.runs.get(Justification::of_anchor(offset.anchor)).is_none_or(|justified| justified == run)
    }

    /// Sets the opacities of the bucket's symbols from the placement, and
    /// their heights where they stand on its ground, and returns whether
    /// sorting the symbols for the map's bearing changed the order of the
    /// bucket's triangles. A symbol a bucket before it in the layer has, by
    /// `seen_cross_tile_ids`, is a duplicate, and hides.
    pub(crate) fn update_bucket_opacities(
        &self,
        bucket: &SymbolBucket,
        state: &mut SymbolPlacementState,
        just_reloaded: bool,
        view: &View,
        data: &BucketPlacementData,
        seen_cross_tile_ids: &mut HashSet<NonZeroU32>,
    ) -> bool {
        let layout = &*bucket.layout;
        let text_always = text_overlap(layout) == Overlap::Always;
        let icon_always = icon_overlap(layout) == Overlap::Always;
        let has_text = bucket.has_text_data();
        let has_icons = bucket.has_icon_data() || bucket.has_sdf_icon_data();

        // A symbol that always overlaps shows before placement reaches it,
        // unless it waits for a part that may not overlap, so it doesn't
        // flicker as its tile loads. One whose filter reads the camera waits
        // for placement to say whether it passes.
        let shows_early = (*layout.symbol_screen_space.uniform() || just_reloaded) && bucket.camera_filter.is_none();
        let default_opacity = JointOpacityState::new(JointPlacement {
            text: shows_early && text_always && (icon_always || !has_icons || *layout.icon_optional.uniform()),
            icon: shows_early && icon_always && (text_always || !has_text || *layout.text_optional.uniform()),
            skip_fade: true,
        });
        let duplicate_opacity = JointOpacityState::new(JointPlacement { text: false, icon: false, skip_fade: true });

        let heights = SymbolHeights::new(self.ground, data.tile.id, layout);
        for (bucket_buf, state_buf) in
            [(&bucket.text, &mut state.text), (&bucket.icon, &mut state.icon), (&bucket.sdf_icon, &mut state.sdf_icon)]
        {
            let vertices = bucket_buf.attribute_data.len();
            state_buf.opacity_attribute_data.clear();
            state_buf.opacity_attribute_data.reserve_exact(vertices);
            state_buf.elevation_attribute_data.clear();
            if heights.on_ground() {
                state_buf.elevation_attribute_data.reserve_exact(vertices);
            }
            state_buf.all_hidden = true;
        }

        let mut hidden_changed = false;
        for (index, symbol) in bucket.symbol_instances.iter().enumerate() {
            let id = state.cross_tile_id(index);
            let opacity = match id {
                Some(id) if seen_cross_tile_ids.insert(id) => {
                    self.symbols.opacities.get(&id).copied().unwrap_or(default_opacity)
                }
                _ => duplicate_opacity,
            };
            let hidden = opacity.is_hidden();
            if let Some(text) = &symbol.text {
                let vertex = SymbolBucket::opacity_attributes(opacity.text.placed, opacity.text.opacity);
                for (run, _) in text.runs.all() {
                    hidden_changed |= set_run_opacity(&bucket.text, &mut state.text, run, hidden, vertex, heights);
                }
            }
            if let Some(icon) = &symbol.icon {
                let vertex = SymbolBucket::opacity_attributes(opacity.icon.placed, opacity.icon.opacity);
                let (bucket_buf, state_buf) =
                    if icon.sdf { (&bucket.sdf_icon, &mut state.sdf_icon) } else { (&bucket.icon, &mut state.icon) };
                for (run, _) in icon.runs() {
                    hidden_changed |= set_run_opacity(bucket_buf, state_buf, run, hidden, vertex, heights);
                }
            }
        }
        if hidden_changed {
            // Reindexing another bucket in the same layer can flip duplicate
            // suppression here without changing this bucket's own revision.
            state.positions_stamp = None;
            state.layer_positions_stamps.clear();
        }
        state.sort_features(bucket, -view.bearing_rad() as f32)
    }

    /// Lays out where the bucket's labels draw, for those that follow their
    /// lines, take variable anchors or turn upright, of `tile` at the
    /// layer's text and icon translations, and returns whether that changed
    /// them: not when they were laid out from the same inputs. With a layer
    /// ID, lays out that layer's own positions, which it needs only at
    /// another translation than the leader's.
    pub(crate) fn update_bucket_positions(
        &mut self,
        bucket: &SymbolBucket,
        state: &mut SymbolPlacementState,
        view: &View,
        tile: &PlacedTile,
        (text_translate, icon_translate): (&SymbolTranslate, &SymbolTranslate),
        layer_id: Option<&str>,
    ) -> bool {
        let layout = &*bucket.layout;
        let along_line = *layout.symbol_placement.uniform() != mln_style::types::SymbolPlacementType::Point;
        let has_text = bucket.has_text_data();
        let has_variable_anchors = bucket.has_variable_text_anchors() && has_text;
        let screen_space = *layout.symbol_screen_space.uniform();
        let text_translation = translation(&tile.id, text_translate, view, screen_space);
        let icon_translation = translation(&tile.id, icon_translate, view, screen_space);
        match layer_id {
            None => {
                state.dynamic_text_translation = text_translation;
                state.dynamic_icon_translation = icon_translation;
            }
            Some(layer_id) => {
                let moved = text_translation != state.dynamic_text_translation
                    || icon_translation != state.dynamic_icon_translation;
                if (!along_line && !has_variable_anchors)
                    || (!state.has_layer_dynamic_attribute_data(layer_id) && !moved)
                {
                    return false;
                }
            }
        }

        // Labels at their anchors that turn upright follow only what
        // placement shows; the others follow the camera too.
        let follows_view = along_line || has_variable_anchors;
        let cross_tile_ids_revision = state.cross_tile_ids_revision;
        let stamp = PositionsStamp {
            placement: self.stamps.placement,
            cross_tile_ids_revision,
            view: follows_view.then_some((self.stamps.view, *tile, [text_translation, icon_translation])),
        };
        let laid_out_from = match layer_id {
            None => state.positions_stamp,
            Some(layer_id) => state.layer_positions_stamps.get(layer_id).copied(),
        };
        if laid_out_from == Some(stamp) {
            return false;
        }
        let same_placement = laid_out_from.is_some_and(|prev| {
            prev.placement == stamp.placement && prev.cross_tile_ids_revision == stamp.cross_tile_ids_revision
        });
        let laid_out = self.lay_out_positions(
            bucket,
            state,
            view,
            tile,
            layer_id,
            [text_translation, icon_translation],
            same_placement,
        );
        match layer_id {
            None => state.positions_stamp = Some(stamp),
            Some(layer_id) => match state.layer_positions_stamps.get_mut(layer_id) {
                Some(laid_out_from) => *laid_out_from = stamp,
                None => {
                    state.layer_positions_stamps.insert(layer_id.to_owned(), stamp);
                }
            },
        }
        laid_out
    }

    /// [`update_bucket_positions`](Self::update_bucket_positions)' layout,
    /// at the text's and the icons' translations in tile units.
    #[expect(
        clippy::too_many_arguments,
        reason = "takes bucket, placement state, view, tile, layer, translations, and placement flag"
    )]
    fn lay_out_positions(
        &mut self,
        bucket: &SymbolBucket,
        state: &mut SymbolPlacementState,
        view: &View,
        tile: &PlacedTile,
        layer_id: Option<&str>,
        [text_translation, icon_translation]: [Vec2; 2],
        same_placement: bool,
    ) -> bool {
        let layout = &*bucket.layout;
        let along_line = *layout.symbol_placement.uniform() != mln_style::types::SymbolPlacementType::Point;
        let has_text = bucket.has_text_data();
        let has_variable_anchors = bucket.has_variable_text_anchors() && has_text;
        let tile_projector = TileProjector::with_data(view, &tile.id, tile.projection);
        let heights = SymbolHeights::new(self.ground, tile.id, layout);
        if along_line {
            let mut laid_out = false;
            // The icons that turn with the map follow their lines; the
            // others draw at their anchors.
            let alignment = LineLabelAlignment {
                glyphs: LabelAlignment::icon(layout, Alignment::Map),
                keep_upright: *layout.icon_keep_upright.uniform(),
            };
            let SymbolPlacementState { text: text_state, icon: icon_state, sdf_icon: sdf_icon_state, .. } = state;
            for (buffer, buf_state, sdf) in
                [(&bucket.sdf_icon, sdf_icon_state, true), (&bucket.icon, icon_state, false)]
            {
                if buffer.map_triangles.segments.is_empty() {
                    continue;
                }
                if same_placement && buf_state.all_hidden && buffer.triangles.segments.is_empty() {
                    continue;
                }
                // The runs that follow their lines, where not all of them do.
                let mut follows = Vec::new();
                if !buffer.triangles.segments.is_empty() {
                    follows.resize(buffer.placed_symbols.len(), false);
                    let icons = bucket.symbol_instances.iter().filter_map(|symbol| symbol.icon.as_ref());
                    for icon in icons.filter(|icon| icon.sdf == sdf && icon.rotation == Alignment::Map) {
                        for (run, _) in icon.runs() {
                            if let Some(slot) = follows.get_mut(run) {
                                *slot = true;
                            }
                        }
                    }
                }
                let (positions, hidden) = buf_state.positions_and_hidden_mut(layer_id, buffer.attribute_data.len());
                let projection = LineLabelProjection {
                    projector: &tile_projector,
                    heights,
                    size_binder: &bucket.icon_size_binder,
                    translation: icon_translation,
                    alignment,
                };
                reproject_line_labels(
                    positions,
                    &buffer.placed_symbols,
                    hidden,
                    &buffer.pools,
                    &projection,
                    self.line_placer,
                    |run| follows.get(run).is_none_or(|&follows| follows),
                );
                laid_out = true;
            }
            let rotation_alignment = *layout.text_rotation_alignment.uniform();
            if has_text
                && rotation_alignment != TextRotationAlignmentType::Viewport
                && !(same_placement && text_state.all_hidden)
            {
                let (positions, hidden) =
                    text_state.positions_and_hidden_mut(layer_id, bucket.text.attribute_data.len());
                let projection = LineLabelProjection {
                    projector: &tile_projector,
                    heights,
                    size_binder: &bucket.text_size_binder,
                    translation: text_translation,
                    alignment: LineLabelAlignment {
                        glyphs: LabelAlignment::text(layout),
                        keep_upright: *layout.text_keep_upright.uniform(),
                    },
                };
                reproject_line_labels(
                    positions,
                    &bucket.text.placed_symbols,
                    hidden,
                    &bucket.text.pools,
                    &projection,
                    self.line_placer,
                    |_| true,
                );
                laid_out = true;
            }
            laid_out
        } else if has_variable_anchors {
            self.lay_out_variable_anchors(bucket, state, view, tile, layer_id, &tile_projector, text_translation);
            true
        } else if bucket.allow_vertical_placement && has_text {
            self.lay_out_orientations(bucket, state, layer_id);
            true
        } else {
            false
        }
    }

    /// Moves each label to the variable anchor it took, and an icon fitted
    /// to it with it.
    #[expect(
        clippy::too_many_arguments,
        reason = "takes bucket, placement state, view, tile, layer, projector, and translation"
    )]
    fn lay_out_variable_anchors(
        &self,
        bucket: &SymbolBucket,
        state: &mut SymbolPlacementState,
        view: &View,
        tile: &PlacedTile,
        layer_id: Option<&str>,
        tile_projector: &TileProjector<'_>,
        translation: Vec2,
    ) {
        let layout = &*bucket.layout;
        let zoom = view.zoom() as f32;
        let text_size = bucket.text_size_binder.evaluate_for_zoom(view.zoom());
        let tile_scale = 2f64.powf(view.zoom() - f64::from(tile.overscaled_id.overscaled_z)) as f32;
        let alignment = LabelAlignment::text(layout);
        let fit_icons = *layout.icon_text_fit.uniform() != IconTextFitType::None
            && (bucket.has_icon_data() || bucket.has_sdf_icon_data());
        // The shader leaves the translation to us for variable anchors, so
        // the shifted anchor carries it.
        let heights = SymbolHeights::new(self.ground, tile.id, layout);
        let label_plane = LabelPlaneProjector::new(
            tile_projector,
            heights,
            alignment,
            tile.id.pixels_to_tile_units(1.0, zoom),
            translation,
        );
        // The shift follows the axes the collision box was projected along,
        // so the label lands in its own box.
        let (east, south) = if alignment.pitch == Alignment::Map && alignment.rotation == Alignment::Viewport {
            let (east, south) = tile_skew_vectors(view);
            (east.as_vec2(), south.as_vec2())
        } else {
            (Vec2::X, Vec2::Y)
        };
        let shifted_anchor = |offset: &VariableOffset, run: &crate::layers::symbol::bucket::PlacedSymbol| {
            let label_plane = label_plane.raised(run.height_offset);
            let tile_anchor = run.anchor_point;
            let projected = if alignment.pitch == Alignment::Map {
                label_plane.to_clip_space_from_tile(tile_anchor)
            } else {
                label_plane.project(tile_anchor)
            };
            if alignment.pitch == Alignment::Viewport
                && (projected.occluded
                    || projected.camera_distance <= 0.0
                    || tile_projector.is_past_mercator_horizon(f64::from(projected.camera_distance)))
            {
                return None;
            }
            let projected_anchor = projected.point;
            let perspective_ratio = 0.5 + 0.5 * (view.camera_to_center_distance() as f32 / projected.camera_distance);
            let mut size = evaluate_size_for_feature(&text_size, run) * perspective_ratio / ONE_EM;
            if alignment.pitch == Alignment::Map {
                // From pixels to tile units.
                size *= bucket.tile_pixel_ratio / tile_scale;
            }
            let shift = offset.render_shift(size);
            Some(if alignment.pitch == Alignment::Map {
                // Pitched text shifts in tile units before it projects.
                let correction = tile_projector.map_aligned_scale_at(&Point::new(
                    f64::from(tile_anchor.x + translation.x),
                    f64::from(tile_anchor.y + translation.y),
                )) as f32;
                label_plane.project(tile_anchor + (east * shift.x + south * shift.y) * correction).point
            } else if alignment.rotation == Alignment::Map {
                // Viewport labels stay east-west aligned, so the shift
                // follows the projected east, at the anchor's height, as
                // the shaders and the collision box turn it.
                let east = label_plane.project_at(tile_anchor + Vec2::X, label_plane.elevation(tile_anchor)).point;
                let to_east = east - projected_anchor;
                let angle = (to_east.y / to_east.x).atan() + if to_east.x < 0.0 { std::f32::consts::PI } else { 0.0 };
                projected_anchor + Vec2::from_angle(angle).rotate(shift)
            } else {
                projected_anchor + shift
            })
        };

        let allow_vertical = bucket.allow_vertical_placement;
        let symbols = &bucket.symbol_instances;
        let SymbolPlacementState {
            cross_tile_ids,
            text: text_state,
            icon: icon_state,
            sdf_icon: sdf_icon_state,
            has_variable_placement,
            ..
        } = state;
        // Where each symbol's icon, and the icon fitted to its vertical
        // text, follow its text.
        let mut icon_anchors: Vec<[Option<Vec2>; 2]> = vec![[None; 2]; if fit_icons { symbols.len() } else { 0 }];
        let mut placed_any = false;
        let (positions, hidden) = text_state.positions_and_hidden_mut(layer_id, bucket.text.attribute_data.len());
        let runs = &bucket.text.placed_symbols;
        for (index, symbol) in symbols.iter().enumerate() {
            let Some(text) = &symbol.text else {
                continue;
            };
            let id = cross_tile_ids.get(index).copied().flatten();
            let offset = id.and_then(|id| self.symbols.variable_offsets.get(&id));
            for (run_index, orientation) in text.runs.all() {
                let Some(run) = runs.get(run_index) else {
                    continue;
                };
                let glyphs = run.glyph_offsets.len();
                let is_hidden = hidden.get(run_index).copied().unwrap_or(false);
                let Some(offset) =
                    offset.filter(|_| !is_hidden && self.shows_run(allow_vertical, text, id, run_index, orientation))
                else {
                    hide_glyphs(glyphs, positions);
                    continue;
                };
                placed_any = true;
                let Some(anchor) = shifted_anchor(offset, run) else {
                    hide_glyphs(glyphs, positions);
                    continue;
                };
                if let Some(icon_anchor) = icon_anchors.get_mut(index) {
                    icon_anchor[orientation as usize].get_or_insert(anchor);
                }
                for _ in 0..glyphs {
                    add_dynamic_attributes(anchor, run.angle, 0.0, positions);
                }
            }
        }
        if layer_id.is_none() {
            *has_variable_placement = placed_any;
        }
        if !(fit_icons && placed_any) {
            return;
        }
        for (buffer, buf_state, sdf) in [(&bucket.icon, icon_state, false), (&bucket.sdf_icon, sdf_icon_state, true)] {
            let (positions, hidden) = buf_state.positions_and_hidden_mut(layer_id, buffer.attribute_data.len());
            let runs = &buffer.placed_symbols;
            for (index, symbol) in symbols.iter().enumerate() {
                let Some(icon) = symbol.icon.as_ref().filter(|icon| icon.sdf == sdf) else {
                    continue;
                };
                for (run_index, orientation) in icon.runs() {
                    let Some(run) = runs.get(run_index) else {
                        continue;
                    };
                    let is_hidden = hidden.get(run_index).copied().unwrap_or(false);
                    match icon_anchors
                        .get(index)
                        .and_then(|anchors| anchors[orientation as usize])
                        .filter(|_| !is_hidden)
                    {
                        Some(anchor) => {
                            for _ in 0..run.glyph_offsets.len() {
                                add_dynamic_attributes(anchor, run.angle, 0.0, positions);
                            }
                        }
                        None => hide_glyphs(run.glyph_offsets.len(), positions),
                    }
                }
            }
        }
    }

    /// Shows each label in the orientation it was placed in, and an icon
    /// fitted to it with it.
    fn lay_out_orientations(&self, bucket: &SymbolBucket, state: &mut SymbolPlacementState, layer_id: Option<&str>) {
        let fit_icons = *bucket.layout.icon_text_fit.uniform() != IconTextFitType::None;
        let allow_vertical = bucket.allow_vertical_placement;
        let symbols = &bucket.symbol_instances;
        let SymbolPlacementState {
            cross_tile_ids, text: text_state, icon: icon_state, sdf_icon: sdf_icon_state, ..
        } = state;
        let shown = |index: usize| self.orientation_of(allow_vertical, cross_tile_ids.get(index).copied().flatten());
        let write =
            |buffer: &Buffer,
             buf_state: &mut BufferPlacementState,
             runs: &mut dyn Iterator<Item = (Option<TextWritingModeType>, usize, TextWritingModeType)>| {
                let (positions, hidden) = buf_state.positions_and_hidden_mut(layer_id, buffer.attribute_data.len());
                let placed = &buffer.placed_symbols;
                positions.clear();
                for (shown, run_index, orientation) in runs {
                    let Some(run) = placed.get(run_index) else {
                        continue;
                    };
                    if hidden.get(run_index).copied().unwrap_or(false) || shown != Some(orientation) {
                        hide_glyphs(run.glyph_offsets.len(), positions);
                    } else {
                        for _ in 0..run.glyph_offsets.len() {
                            add_dynamic_attributes(run.anchor_point, run.angle, 0.0, positions);
                        }
                    }
                }
            };
        write(
            &bucket.text,
            text_state,
            &mut symbols.iter().enumerate().flat_map(|(index, symbol)| {
                let shown = shown(index);
                symbol
                    .text
                    .iter()
                    .flat_map(move |text| text.runs.all().map(move |(run, orientation)| (shown, run, orientation)))
            }),
        );
        // An icon fitted to its text turns with it.
        if fit_icons {
            for (buffer, buf_state, sdf) in
                [(&bucket.icon, icon_state, false), (&bucket.sdf_icon, sdf_icon_state, true)]
            {
                write(
                    buffer,
                    buf_state,
                    &mut symbols.iter().enumerate().flat_map(|(index, symbol)| {
                        let shown = shown(index);
                        symbol
                            .icon
                            .iter()
                            .filter(move |icon| icon.sdf == sdf)
                            .flat_map(move |icon| icon.runs().map(move |(run, orientation)| (shown, run, orientation)))
                    }),
                );
            }
        }
    }
}

/// Sets run `run` of `buffer`'s `state` hidden or not, and its vertices'
/// opacity to `vertex` and, where its symbols stand on the ground, their height
/// above sea level to that of its anchor standing at `heights`. The runs come
/// in the order of their vertices, which these follow.
fn set_run_opacity(
    buffer: &Buffer,
    state: &mut BufferPlacementState,
    run: usize,
    hidden: bool,
    vertex: crate::layers::symbol::bucket::SymbolOpacityVertex,
    heights: SymbolHeights<'_>,
) -> bool {
    let Some(placed) = buffer.placed_symbols.get(run) else {
        return false;
    };
    if state.hidden.len() != buffer.placed_symbols.len() {
        state.hidden.resize(buffer.placed_symbols.len(), false);
    }
    let changed = if let Some(slot) = state.hidden.get_mut(run) {
        let changed = *slot != hidden;
        *slot = hidden;
        changed
    } else {
        false
    };
    if !hidden {
        state.all_hidden = false;
    }
    let vertices = 4 * placed.glyph_offsets.len();
    extend(&mut state.opacity_attribute_data, vertices, vertex);
    if heights.on_ground() {
        extend(&mut state.elevation_attribute_data, vertices, heights.at(placed.anchor_point, placed.height_offset));
    }
    changed
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use glam::DMat4;
    use mln_engine::camera::{ProjectionData, TransformState};
    use mln_engine::tile::OverscaledTileID;
    use mln_style::collections::VecMap;
    use mln_style::geo::UnwrappedLatLng;
    use mln_style::layers::symbol_layer_properties::SymbolLayoutProperties;
    use mln_style::property::evaluated::Evaluated;
    use mln_style::property::stage::PossiblyEvaluated;
    use mln_style::property::value::PropertyValue;
    use mln_style::size::Size;
    use mln_style::tile_id::CanonicalTileID;
    use mln_style::types::SymbolPlacementType;

    use super::*;
    use crate::layers::segments::SegmentBase;
    use crate::layers::symbol::bucket::{SymbolBucketStyle, SymbolLayoutFlags};
    use crate::layers::symbol::instance::SymbolInstancePools;

    /// A bucket with text, placed at points or `along_line`, whose labels
    /// may turn upright.
    fn bucket(along_line: bool) -> SymbolBucket {
        let mut layout = SymbolLayoutProperties::<PossiblyEvaluated>::default();
        if along_line {
            layout.symbol_placement = Evaluated::Constant(SymbolPlacementType::Line);
        }
        let mut bucket = SymbolBucket::new(
            SymbolBucketStyle {
                layout: Arc::new(layout),
                paint_properties: &VecMap::new(),
                text_size: &PropertyValue::Constant(16.0),
                icon_size: &PropertyValue::Constant(1.0),
                zoom: 6.0,
                canonical: CanonicalTileID::new(6, 18, 24),
                tile_pixel_ratio: 1.0,
                leader_id: Arc::from("test"),
                camera_filter: None,
            },
            SymbolLayoutFlags { allow_vertical_placement: true, ..SymbolLayoutFlags::default() },
            Vec::new(),
            SymbolInstancePools::default(),
            Vec::new(),
        );
        bucket.text.triangles.segments.push(SegmentBase::new(0, 0));
        bucket
    }

    fn view_at(lon: f64) -> View {
        let mut state = TransformState::default();
        state.set_size(Size { width: 512, height: 512 });
        state.set_lat_lng_zoom(&UnwrappedLatLng::new(39.0, lon).expect("valid LatLng"), 6.5);
        state.view().clone()
    }

    /// Updates for frames: each lays `bucket` out at a view, after an
    /// update of the opacities or not, over the ground or not, and says
    /// whether that changed its positions.
    struct Frames {
        inputs: PositionsInputs,
        symbols: Symbols,
        bucket: SymbolBucket,
        state: SymbolPlacementState,
        line_placer: LinePlacerScratch,
    }

    impl Frames {
        fn new(along_line: bool) -> Self {
            let bucket = bucket(along_line);
            let state = SymbolPlacementState::new(&bucket);
            Frames {
                inputs: PositionsInputs::default(),
                symbols: Symbols::default(),
                bucket,
                state,
                line_placer: LinePlacerScratch::default(),
            }
        }

        fn update(&mut self, opacities: bool, view: &View, ground: Option<u64>) -> bool {
            let stamps = self.inputs.update(opacities, view, ground);
            let mut shown = Shown { symbols: &self.symbols, ground: None, stamps, line_placer: &mut self.line_placer };
            let id = OverscaledTileID::with_zxy(6, 0, 6, 18, 24);
            let tile = PlacedTile {
                id: id.to_unwrapped(),
                overscaled_id: id,
                hold_for_fade: false,
                projection: ProjectionData::default(),
                matrix: DMat4::IDENTITY,
            };
            let translate = SymbolTranslate::default();
            shown.update_bucket_positions(&self.bucket, &mut self.state, view, &tile, (&translate, &translate), None)
        }
    }

    #[test]
    fn upright_labels_lay_out_again_only_when_placement_changes() {
        let mut frames = Frames::new(false);
        let (here, there) = (view_at(-76.0), view_at(-75.0));
        assert!(frames.update(false, &here, None), "the first frame");
        assert!(!frames.update(false, &here, None), "a frame that changes nothing");
        assert!(!frames.update(false, &there, None), "a pan, which upright labels don't follow");
        assert!(!frames.update(false, &there, Some(1)), "terrain, which upright labels don't stand on");
        assert!(frames.update(true, &there, None), "an opacity update");
        assert!(!frames.update(false, &there, None));
        frames.state.cross_tile_ids_revision = frames.state.cross_tile_ids_revision.wrapping_add(1);
        assert!(frames.update(false, &there, None), "a bucket cross-tile id revision change");
        assert!(!frames.update(false, &there, None));

        let mut frames = Frames::new(false);
        assert!(frames.update(false, &here, None));
        frames.inputs.forget_placement();
        assert!(frames.update(false, &here, None), "a placement dropped");
    }

    #[test]
    fn line_labels_lay_out_again_whenever_the_view_ground_or_placement_changes() {
        let mut frames = Frames::new(true);
        let (here, there) = (view_at(-76.0), view_at(-75.0));
        assert!(frames.update(false, &here, None), "the first frame");
        assert!(!frames.update(false, &here, None), "a frame that changes nothing");
        assert!(frames.update(false, &there, None), "a pan");
        assert!(!frames.update(false, &there, None));
        assert!(frames.update(true, &there, None), "an opacity update");
        assert!(frames.update(false, &there, Some(1)), "terrain appeared");
        assert!(!frames.update(false, &there, Some(1)), "stationary on the same terrain surface");
        assert!(frames.update(false, &there, Some(2)), "a new terrain surface under the same view");
        assert!(!frames.update(false, &there, Some(2)));
        assert!(frames.update(false, &there, None), "the terrain gone");
        assert!(!frames.update(false, &there, None));
    }
}
