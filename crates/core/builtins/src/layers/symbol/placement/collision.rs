//! How a symbol's text and icon collide: their boxes, and a line label's
//! circles, projected into the placement's collision index.

use glam::{DMat4, DVec4, Vec2};
use mln_engine::camera::{ProjectedTilePoint, TileProjector};
use mln_engine::placement::{Aabb, CollisionGroup, CollisionIndex, Item, Overlap, Shape};
use mln_engine::text::constants::ONE_EM;
use mln_style::constants::EXTENT;
use mln_style::geometry::Point;
use mln_style::layers::symbol_layer_properties::SymbolLayoutProperties;
use mln_style::property::stage::PossiblyEvaluated;
use mln_style::types::IconOverlapType;

use super::collision_feature::{CollisionBox, CollisionFeature, LineCollision};
use super::context::PlacementContext;
use crate::layers::symbol::alignment::{Alignment, LabelAlignment};
use crate::layers::symbol::bucket::{PlacedSymbol, PlacedSymbolPools};
use crate::layers::symbol::projection::{
    LabelPlaneProjector, LineLabel, LinePlacement, LinePlacer, LinePlacerScratch, LineUnplaced, PlacedGlyph,
    SymbolHeights, TileDistance, drawn_font_size, tile_skew_vectors,
};

/// A box's edges: [x1, y1, x2, y2].
pub(crate) type CollisionBoundaries = [f32; 4];

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct IntersectStatus {
    pub(crate) flags: u8,
    /// Assuming tile border divides box in two sections
    pub(crate) min_section_length: i32,
}

impl IntersectStatus {
    pub(crate) const NONE: u8 = 0;
    pub(crate) const HORIZONTAL_BORDERS: u8 = 1 << 0;
    pub(crate) const VERTICAL_BORDERS: u8 = 1 << 1;
}

/// The overlap of a symbol layer's text: its `text-overlap`, or its
/// `text-allow-overlap` when `text-overlap` isn't set.
pub(crate) fn text_overlap(layout: &SymbolLayoutProperties<PossiblyEvaluated>) -> Overlap {
    overlap(*layout.text_overlap.uniform(), *layout.text_allow_overlap.uniform())
}

/// The overlap of a symbol layer's icon: its `icon-overlap`, or its
/// `icon-allow-overlap` when `icon-overlap` isn't set.
pub(crate) fn icon_overlap(layout: &SymbolLayoutProperties<PossiblyEvaluated>) -> Overlap {
    overlap(*layout.icon_overlap.uniform(), *layout.icon_allow_overlap.uniform())
}

fn overlap(overlap: IconOverlapType, allow_overlap: bool) -> Overlap {
    match overlap {
        IconOverlapType::Always => Overlap::Always,
        IconOverlapType::Cooperative => Overlap::Cooperative,
        IconOverlapType::Undefined if allow_overlap => Overlap::Always,
        IconOverlapType::Never | IconOverlapType::Undefined => Overlap::Never,
    }
}

/// A label whose anchor's perspective ratio is below this is never placed.
/// The ratio is 0.5 + 0.5 × the camera-to-center distance over the anchor's
/// distance from the camera, so this hides labels more than five times as far
/// away as the center, which crowd the horizon at high pitch, and labels
/// behind the camera, whose ratio is below 0.5.
const PERSPECTIVE_RATIO_CUTOFF: f32 = 0.6;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct PlacedFeatureResult {
    pub(crate) placed: bool,
    pub(crate) offscreen: bool,
    /// Behind the planet's horizon: hidden even when overlap is allowed.
    pub(crate) occluded: bool,
    /// Where the symbol stands, as the shaders test whether the ground
    /// hides it: the point of its tile it draws at (translated), and its
    /// height in meters ([`Item::stands_at`]).
    pub(crate) stands_at: Option<(Point<f64>, f64)>,
}

#[derive(Clone, Copy, Debug)]
struct ProjectedAnchor {
    point: Vec2,
    perspective_ratio: f32,
    signed_distance_from_camera: f32,
    occluded: bool,
}

#[derive(Clone, Copy, Debug)]
struct ProjectedBox {
    boundaries: CollisionBoundaries,
    all_points_occluded: bool,
}

/// How the text or the icons of a bucket's symbols collide.
#[derive(Clone, Copy)]
pub(crate) struct PartCollision<'a> {
    pub(crate) tile_projector: &'a TileProjector<'a>,
    pub(crate) label_plane: &'a LabelPlaneProjector<'a>,
    /// What the symbols stand on.
    pub(crate) heights: SymbolHeights<'a>,
    /// `*-translate`, in tile units.
    pub(crate) translation: Vec2,
    /// Tile units to pixels at the tile's own zoom.
    pub(crate) pixel_ratio: f32,
    /// The scale of the placement's zoom over the tile's.
    pub(crate) scale: f32,
    /// The view's pitch factor: the cosine of its pitch times the camera's
    /// distance to the center.
    pub(crate) pitch_factor: f32,
    pub(crate) overlap_mode: Overlap,
    pub(crate) alignment: LabelAlignment,
    pub(crate) keep_upright: bool,
    /// The tile borders the symbols stay inside, in tile mode.
    pub(crate) avoid_edges: Option<&'a CollisionBoundaries>,
    /// The group whose shapes alone these collide with.
    pub(crate) collision_group: CollisionGroup,
    /// Whether a line label that collides projects the rest of its circles
    /// too, for the placement's record of the shapes it tested.
    pub(crate) every_circle: bool,
}

/// The run a feature is placed for: the glyphs a line label lays out along
/// its line, at `font_size`.
#[derive(Clone, Copy)]
pub(crate) struct LabelRun<'a> {
    pub(crate) symbol: &'a PlacedSymbol,
    /// The paired vertical run for a `WritingMode::Both` line label, drawn
    /// when the line is steeper on screen than level.
    pub(crate) vertical_symbol: Option<&'a PlacedSymbol>,
    pub(crate) pools: &'a PlacedSymbolPools,
    pub(crate) font_size: f32,
}

fn approximate_tile_distance(
    pitch_factor: f32,
    tile_distance: TileDistance,
    last_segment_angle: f32,
    pixels_to_tile_units: f32,
    camera_to_anchor_distance: f32,
    pitch: Alignment,
) -> f32 {
    // This is a quick and dirty solution for choosing which collision circles to
    // use (since collision circles are laid out in tile units). Ideally, I
    // think we should generate collision circles on the fly in viewport
    // coordinates at the time we do collision detection.

    // The incidence stretch is the ratio of how much y space a label takes
    // up on a tile while drawn perpendicular to the viewport to how much
    // it would take up drawn flat on the tile. By the law of sines,
    // camera_to_anchor / sin(ground_angle) = camera_to_center /
    // sin(incidence_angle). An incidence angle of 90° is head on, with
    // sin(incidence_angle) = 1 and no stretch; one of 1° is very oblique,
    // with sin(incidence_angle) ≈ 0 and a lot of stretch. ground_angle =
    // pitch + π/2, so sin(ground_angle) = cos(pitch), and the stretch is
    // 1 / sin(incidence_angle).

    let incidence_stretch: f32 = if pitch == Alignment::Map { 1.0 } else { camera_to_anchor_distance / pitch_factor };
    let last_segment_tile = tile_distance.last_segment_viewport_distance * pixels_to_tile_units;
    tile_distance.prev_tile_distance
        + last_segment_tile
        + (incidence_stretch - 1.0) * last_segment_tile * last_segment_angle.sin().abs()
}

fn bounds([x1, y1, x2, y2]: CollisionBoundaries) -> Aabb {
    Aabb::new(Vec2::new(x1, y1), Vec2::new(x2, y2))
}

pub(crate) fn project_tile_boundaries(index: &CollisionIndex, pos_matrix: &DMat4) -> CollisionBoundaries {
    let top_left = project_point(index, pos_matrix, Vec2::ZERO);
    let bottom_right = project_point(index, pos_matrix, Vec2::new(EXTENT as f32, EXTENT as f32));

    [top_left.x, top_left.y, bottom_right.x, bottom_right.y]
}

// The tile border checks below are only well defined when the tile boundaries
// are axis-aligned We are relying on it only being used in MapMode::Tile, where
// that is always the case
fn is_inside_tile(boundaries: &CollisionBoundaries, tile_boundaries: &CollisionBoundaries) -> bool {
    boundaries[0] >= tile_boundaries[0]
        && boundaries[1] >= tile_boundaries[1]
        && boundaries[2] < tile_boundaries[2]
        && boundaries[3] < tile_boundaries[3]
}

pub(crate) fn intersects_tile_edges(
    index: &CollisionIndex,
    box_: &CollisionBox,
    shift: Vec2,
    pos_matrix: &DMat4,
    text_pixel_ratio: f32,
    tile_edges: &CollisionBoundaries,
) -> IntersectStatus {
    let boundaries = projected_collision_boundaries(index, pos_matrix, shift, text_pixel_ratio, box_);
    let mut result = IntersectStatus::default();
    let x1 = boundaries[0];
    let y1 = boundaries[1];
    let x2 = boundaries[2];
    let y2 = boundaries[3];

    let tile_x1 = tile_edges[0];
    let tile_y1 = tile_edges[1];
    let tile_x2 = tile_edges[2];
    let tile_y2 = tile_edges[3];

    // The smaller of `a` and `b`, `a` where either is NaN, truncated
    // where it is used.
    let min = |a: f32, b: f32| if b < a { b } else { a };

    // Check left border
    let mut min_section_length = min(tile_x1 - x1, x2 - tile_x1) as i32;
    if min_section_length <= 0 {
        // Check right border
        min_section_length = min(tile_x2 - x1, x2 - tile_x2) as i32;
    }
    if min_section_length > 0 {
        result.flags |= IntersectStatus::VERTICAL_BORDERS;
        result.min_section_length = min_section_length;
    }
    // Check top border
    min_section_length = min(tile_y1 - y1, y2 - tile_y1) as i32;
    if min_section_length <= 0 {
        // Check bottom border
        min_section_length = min(tile_y2 - y1, y2 - tile_y2) as i32;
    }
    if min_section_length > 0 {
        result.flags |= IntersectStatus::HORIZONTAL_BORDERS;
        result.min_section_length = result.min_section_length.min(min_section_length);
    }
    result
}

/// Places `feature`, whose boxes are `boxes`, as `part` collides, and
/// writes its projected boxes to `projected_boxes`. `shift` is a variable
/// anchor's offset; a line label lays out along `run`.
#[expect(
    clippy::too_many_arguments,
    reason = "takes the index, collision context, feature, boxes, run, shift, and reusable scratch"
)]
pub(crate) fn place_feature(
    index: &CollisionIndex,
    part: &PartCollision<'_>,
    feature: &CollisionFeature,
    boxes: &[CollisionBox],
    run: &LabelRun<'_>,
    shift: Option<Vec2>,
    projected_boxes: &mut Vec<Option<Shape>>,
    line_placer: &mut LinePlacerScratch,
) -> PlacedFeatureResult {
    debug_assert_eq!(projected_boxes.as_slice(), []);
    if feature.along_line() {
        return place_line_feature(index, part, feature.line_collision, boxes, run, projected_boxes, line_placer);
    }
    let Some(box_) = boxes.first() else {
        return PlacedFeatureResult::default();
    };
    let anchor = box_.anchor + part.translation;
    // The symbol stands on the ground under its anchor, which
    // `*-translate` moves on screen only, and a pitched box's corners
    // stand at its anchor's height, as the shaders draw the symbol.
    let elevation = part.heights.at(box_.anchor, run.symbol.height_offset);
    let projected_point = project_and_get_perspective_ratio(index, part.tile_projector, anchor, elevation);
    let behind_camera = projected_point.signed_distance_from_camera <= 0.0;
    let past_horizon =
        part.tile_projector.is_past_mercator_horizon(f64::from(projected_point.signed_distance_from_camera));
    if (behind_camera || past_horizon) && part.alignment.pitch == Alignment::Viewport {
        return PlacedFeatureResult { placed: false, offscreen: false, occluded: true, stands_at: None };
    }
    let stands_at = Some((Point::new(f64::from(anchor.x), f64::from(anchor.y)), f64::from(elevation)));
    let mut occluded = projected_point.occluded;
    let collision_boundaries = if part.alignment.pitch == Alignment::Map || part.alignment.rotation == Alignment::Map {
        let tile_to_viewport = part.pixel_ratio * projected_point.perspective_ratio;
        let projected_box =
            project_collision_box(index, box_, tile_to_viewport, part, &projected_point, shift, elevation);
        if part.alignment.pitch == Alignment::Map {
            occluded = projected_box.all_points_occluded;
        }
        projected_box.boundaries
    } else {
        projected_collision_boundaries_for_anchor(&projected_point, shift.unwrap_or(Vec2::ZERO), part.pixel_ratio, box_)
    };
    let collision_bounds = bounds(collision_boundaries);
    let projected_collision_box = Shape::Box(collision_bounds);
    projected_boxes.push(Some(projected_collision_box));
    if occluded
        || projected_point.perspective_ratio < PERSPECTIVE_RATIO_CUTOFF
        || part.avoid_edges.is_some_and(|edges| !is_inside_tile(&collision_boundaries, edges))
        || !index.is_inside_grid(&collision_bounds)
        || index.collides(&projected_collision_box, part.overlap_mode, part.collision_group)
    {
        return PlacedFeatureResult { placed: false, offscreen: false, occluded, stands_at };
    }
    PlacedFeatureResult { placed: true, offscreen: index.is_offscreen(&collision_bounds), occluded: false, stands_at }
}

/// Places a line label's collision circles along its line.
fn place_line_feature(
    index: &CollisionIndex,
    part: &PartCollision<'_>,
    line_collision: LineCollision,
    boxes: &[CollisionBox],
    run: &LabelRun<'_>,
    projected_boxes: &mut Vec<Option<Shape>>,
    line_placer: &mut LinePlacerScratch,
) -> PlacedFeatureResult {
    let symbol = run.symbol;
    let tile_unit_anchor_point = symbol.anchor_point;
    // Line labels stand on the ground, never higher.
    let elevation = part.heights.at(tile_unit_anchor_point, 0.0);
    let anchor = project_and_get_perspective_ratio(index, part.tile_projector, tile_unit_anchor_point, elevation);
    // The shaders test the ground in front of the label's anchor, where it
    // draws, while sampling elevation at the untranslated anchor.
    let drawn = tile_unit_anchor_point + part.translation;
    let viewport_clipped = part.alignment.pitch == Alignment::Viewport && {
        let drawn_anchor = if part.translation == Vec2::ZERO {
            anchor
        } else {
            project_and_get_perspective_ratio(index, part.tile_projector, drawn, elevation)
        };
        drawn_anchor.occluded
            || drawn_anchor.signed_distance_from_camera <= 0.0
            || part.tile_projector.is_past_mercator_horizon(f64::from(drawn_anchor.signed_distance_from_camera))
    };
    if (part.alignment.pitch == Alignment::Map && anchor.occluded) || viewport_clipped {
        return PlacedFeatureResult { placed: false, offscreen: false, occluded: true, stands_at: None };
    }
    if anchor.perspective_ratio < PERSPECTIVE_RATIO_CUTOFF {
        return PlacedFeatureResult::default();
    }
    let stands_at = Some((Point::new(f64::from(drawn.x), f64::from(drawn.y)), f64::from(elevation)));
    if let LineCollision::AlongPath { radius } = line_collision {
        let label = PathLineLabel { run, anchor: &anchor, radius, stands_at };
        return place_path_line_label(index, part, &label, projected_boxes, line_placer);
    }

    let font_size = if part.alignment.pitch == Alignment::Map {
        run.font_size
            * part.tile_projector.map_aligned_scale_at(&Point::new(
                f64::from(tile_unit_anchor_point.x),
                f64::from(tile_unit_anchor_point.y),
            )) as f32
    } else {
        run.font_size
    };
    let mut placer = LinePlacer::new(part.label_plane, line_placer);
    let mut label = placer.begin(LineLabel::new(symbol, run.pools), font_size);
    let first_and_last_glyph = label.first_and_last_glyph(false);

    let tile_to_viewport = anchor.perspective_ratio * part.pixel_ratio;
    // Translates line geometry to tile units, so it takes the scale but
    // not the perspective ratio.
    let pixels_to_tile_units = 1.0 / (part.pixel_ratio * part.scale);
    // How far the label reaches along its line from its anchor, back and
    // forth, in tile units.
    let Some((behind, ahead)) = first_and_last_glyph.map(|(first, last)| {
        let reach = |glyph: &PlacedGlyph| {
            approximate_tile_distance(
                part.pitch_factor,
                glyph.tile_distance,
                glyph.angle,
                pixels_to_tile_units,
                anchor.signed_distance_from_camera,
                part.alignment.pitch,
            )
        };
        (reach(&first), reach(&last))
    }) else {
        // The label doesn't fit on its line.
        projected_boxes.resize(boxes.len(), None);
        return PlacedFeatureResult { placed: false, offscreen: true, occluded: false, stands_at };
    };
    let used = |circle: &CollisionBox| {
        -behind <= circle.signed_distance_from_anchor && circle.signed_distance_from_anchor <= ahead
    };

    let mut in_grid = false;
    let mut entirely_offscreen = true;
    let mut collided = false;
    let mut previous_center: Option<Vec2> = None;
    projected_boxes.resize(boxes.len(), None);
    for (i, circle) in boxes.iter().enumerate() {
        if !used(circle) {
            // The label doesn't reach this far.
            previous_center = None;
            continue;
        }
        // The circle stands on the label's path, at its height there,
        // as its glyphs are laid out.
        let height = label.line_height(circle.signed_distance_from_anchor);
        let point = circle.anchor + part.translation;
        let projected =
            part.tile_projector.project(&Point::new(f64::from(point.x), f64::from(point.y)), f64::from(height));
        if part.alignment.pitch == Alignment::Viewport && part.tile_projector.is_behind_camera_or_horizon(&projected) {
            previous_center = None;
            continue;
        }
        let center = index.to_grid(projected.point.x, projected.point.y);
        let radius = (circle.x2 - circle.x1) / 2.0 * tile_to_viewport;
        // Circles closer than √2 radii to the last one placed are skipped,
        // which thins them as much as can be with small gaps, unless it is
        // the last circle the label uses.
        if let Some(previous) = previous_center
            && radius * radius * 2.0 > previous.distance_squared(center)
            && boxes.get(i + 1).is_some_and(|next| {
                -behind < next.signed_distance_from_anchor && next.signed_distance_from_anchor < ahead
            })
        {
            previous_center = None;
            continue;
        }
        previous_center = Some(center);

        let collision_boundaries = [center.x - radius, center.y - radius, center.x + radius, center.y + radius];
        let collision_bounds = bounds(collision_boundaries);
        let circle = Shape::Circle { center, radius };
        projected_boxes[i] = Some(circle);
        entirely_offscreen &= index.is_offscreen(&collision_bounds);
        in_grid |= index.is_inside_grid(&collision_bounds);

        if !collided
            && (part.avoid_edges.is_some_and(|edges| !is_inside_tile(&collision_boundaries, edges))
                || index.collides(&circle, part.overlap_mode, part.collision_group))
        {
            if !part.every_circle {
                return PlacedFeatureResult::default();
            }
            collided = true;
        }
    }

    if collided {
        return PlacedFeatureResult::default();
    }
    PlacedFeatureResult { placed: in_grid, offscreen: entirely_offscreen, occluded: false, stands_at }
}

/// A line label whose collision circles are built along its projected glyph
/// path at placement time (off-centre along the line or offset from it).
struct PathLineLabel<'a> {
    run: &'a LabelRun<'a>,
    anchor: &'a ProjectedAnchor,
    /// Circle radius in tile units.
    radius: f32,
    stands_at: Option<(Point<f64>, f64)>,
}

/// Places a line label whose span depends on the view's flip or line offset:
/// circles of `label.radius` along the path its glyphs draw on, from its
/// first glyph to its last, a radius apart and thinned where they lie close
/// on screen.
fn place_path_line_label(
    index: &CollisionIndex,
    part: &PartCollision<'_>,
    label: &PathLineLabel<'_>,
    projected_boxes: &mut Vec<Option<Shape>>,
    line_placer: &mut LinePlacerScratch,
) -> PlacedFeatureResult {
    let PathLineLabel { run, anchor, radius: tile_radius, stands_at } = *label;
    let symbol = run.symbol;
    let camera_to_center = index.view().camera_to_center_distance() as f32;
    let font_size =
        drawn_font_size(run.font_size, part.alignment.pitch, anchor.signed_distance_from_camera, camera_to_center);
    let font_size = if part.alignment.pitch == Alignment::Map {
        let anchor_point = Point::new(f64::from(symbol.anchor_point.x), f64::from(symbol.anchor_point.y));
        font_size * part.tile_projector.map_aligned_scale_at(&anchor_point) as f32
    } else {
        font_size
    };
    let mut placer = LinePlacer::new(part.label_plane, line_placer);
    let mut path = placer.begin(LineLabel::new(symbol, run.pools), font_size);
    let (active_symbol, flip) = match path.orient(part.keep_upright) {
        Ok(LinePlacement::Empty) => return PlacedFeatureResult::default(),
        Ok(LinePlacement::Single { flip, .. } | LinePlacement::Span { flip, .. }) => (symbol, flip),
        Err(LineUnplaced::NotEnoughRoom) => {
            return PlacedFeatureResult { placed: false, offscreen: true, occluded: false, stands_at };
        }
        Err(LineUnplaced::UseVertical) => {
            let Some(vertical) = run.vertical_symbol else {
                return PlacedFeatureResult { placed: false, offscreen: true, occluded: false, stands_at };
            };
            path = placer.begin(LineLabel::new(vertical, run.pools), font_size);
            match path.orient(part.keep_upright) {
                Ok(LinePlacement::Empty) => return PlacedFeatureResult::default(),
                Ok(LinePlacement::Single { flip, .. } | LinePlacement::Span { flip, .. }) => (vertical, flip),
                Err(_) => {
                    return PlacedFeatureResult { placed: false, offscreen: true, occluded: false, stands_at };
                }
            }
        }
    };
    let offsets = run.pools.glyph_offsets(active_symbol);
    let (Some(&first), Some(&last)) = (offsets.first(), offsets.last()) else {
        return PlacedFeatureResult::default();
    };
    let (min_offset, max_offset) = if first <= last { (first, last) } else { (last, first) };

    // The perspective ratio scales the glyphs and the circles alike, so a
    // radius in glyph units is the same without it.
    let radius_pixels = tile_radius * part.pixel_ratio;
    let radius = radius_pixels * anchor.perspective_ratio;
    let spacing = if run.font_size > 0.0 { radius_pixels * ONE_EM / run.font_size } else { 0.0 };
    // Wide glyphs such as inline images extend past their centers; expand the
    // sampling span to the run's quad extents, inset by a circle radius so the
    // end circles cover the outer edges without spilling past them.
    let [span_left, span_right] = active_symbol.glyph_span;
    let start = min_offset.min(span_left + spacing);
    let end = max_offset.max(span_right - spacing);
    let steps = if spacing > 0.0 { ((end - start) / spacing).ceil().max(0.0) as usize } else { 0 };

    let mut in_grid = false;
    let mut entirely_offscreen = true;
    let mut collided = false;
    let mut previous_center: Option<Vec2> = None;
    for step in 0..=steps {
        let glyph_offset = if step == steps { end } else { start + step as f32 * spacing };
        let Some(glyph) = path.glyph_at(glyph_offset, flip) else {
            previous_center = None;
            continue;
        };
        let clip = part.label_plane.to_clip_space(glyph.point, glyph.height);
        let center = index.to_grid(f64::from(clip.x), f64::from(clip.y));
        // Circles closer than √2 radii to the last one placed are skipped,
        // which thins them as much as can be with small gaps, unless it is
        // the last.
        if let Some(previous) = previous_center
            && radius * radius * 2.0 > previous.distance_squared(center)
            && step < steps
        {
            previous_center = None;
            continue;
        }
        previous_center = Some(center);
        let collision_boundaries = [center.x - radius, center.y - radius, center.x + radius, center.y + radius];
        let collision_bounds = bounds(collision_boundaries);
        let circle = Shape::Circle { center, radius };
        projected_boxes.push(Some(circle));
        entirely_offscreen &= index.is_offscreen(&collision_bounds);
        in_grid |= index.is_inside_grid(&collision_bounds);

        if !collided
            && (part.avoid_edges.is_some_and(|edges| !is_inside_tile(&collision_boundaries, edges))
                || index.collides(&circle, part.overlap_mode, part.collision_group))
        {
            if !part.every_circle {
                return PlacedFeatureResult::default();
            }
            collided = true;
        }
    }

    if collided {
        return PlacedFeatureResult::default();
    }
    PlacedFeatureResult { placed: in_grid, offscreen: entirely_offscreen, occluded: false, stands_at }
}

/// Inserts `feature`'s `projected_boxes`, placed with `overlap`, in
/// `index`'s grid of the shapes later shapes collide with, or, where
/// `ignore_placement`, in that of those they don't; queries find them by
/// the instance id of `ctx`'s bucket, and skip them where the ground in
/// front of `stands_at` hides them.
pub(crate) fn insert_feature(
    index: &mut CollisionIndex,
    feature: &CollisionFeature,
    projected_boxes: &[Option<Shape>],
    overlap: Overlap,
    ignore_placement: bool,
    ctx: &PlacementContext<'_>,
    stands_at: Option<(Point<f64>, f64)>,
) {
    debug_assert!(feature.along_line() || projected_boxes.len() <= 1);
    let record = ctx.bucket.bucket_instance_id;
    let item = Item { feature: &feature.indexed_feature, record, overlap, ignore_placement, stands_at };
    index.insert(projected_boxes, &item, ctx.collision_group);
}

/// Projects `point`, `elevation` meters above sea level, to the
/// viewport.
fn project_and_get_perspective_ratio(
    index: &CollisionIndex,
    tile_projector: &TileProjector<'_>,
    point: Vec2,
    elevation: f32,
) -> ProjectedAnchor {
    to_viewport(
        index,
        &tile_projector.project(&Point::new(f64::from(point.x), f64::from(point.y)), f64::from(elevation)),
    )
}

fn to_viewport(index: &CollisionIndex, projected: &ProjectedTilePoint) -> ProjectedAnchor {
    let distance = projected.signed_distance_from_camera as f32;
    ProjectedAnchor {
        point: index.to_grid(projected.point.x, projected.point.y),
        // See perspective ratio comment in symbol_sdf.vertex
        // We're doing collision detection in viewport space so we need
        // to scale down boxes in the distance
        perspective_ratio: 0.5 + 0.5 * index.view().camera_to_center_distance() as f32 / distance,
        signed_distance_from_camera: distance,
        occluded: projected.occluded,
    }
}

fn project_point(index: &CollisionIndex, pos_matrix: &DMat4, point: Vec2) -> Vec2 {
    let p = transform(pos_matrix, point);
    index.to_grid(p[0] / p[3], p[1] / p[3])
}

fn projected_collision_boundaries(
    index: &CollisionIndex,
    pos_matrix: &DMat4,
    shift: Vec2,
    text_pixel_ratio: f32,
    box_: &CollisionBox,
) -> CollisionBoundaries {
    let p = transform(pos_matrix, box_.anchor);
    let projected = ProjectedTilePoint {
        point: Point::new(p[0] / p[3], p[1] / p[3]),
        signed_distance_from_camera: p[3],
        occluded: false,
    };
    projected_collision_boundaries_for_anchor(&to_viewport(index, &projected), shift, text_pixel_ratio, box_)
}

fn projected_collision_boundaries_for_anchor(
    projected_point: &ProjectedAnchor,
    shift: Vec2,
    text_pixel_ratio: f32,
    box_: &CollisionBox,
) -> CollisionBoundaries {
    let tile_to_viewport = text_pixel_ratio * projected_point.perspective_ratio;
    [
        (box_.x1 + shift.x) * tile_to_viewport + projected_point.point.x,
        (box_.y1 + shift.y) * tile_to_viewport + projected_point.point.y,
        (box_.x2 + shift.x) * tile_to_viewport + projected_point.point.x,
        (box_.y2 + shift.y) * tile_to_viewport + projected_point.point.y,
    ]
}

/// Projects a pitched or map-rotated box. The box outline is sampled at
/// eight points and projected, so it turns and foreshortens the way the
/// label does.
fn project_collision_box(
    index: &CollisionIndex,
    box_: &CollisionBox,
    tile_to_viewport: f32,
    part: &PartCollision<'_>,
    projected_point: &ProjectedAnchor,
    shift: Option<Vec2>,
    elevation: f32,
) -> ProjectedBox {
    let PartCollision { tile_projector, alignment, translation, scale, .. } = *part;
    let anchor = box_.anchor + translation;
    // These vectors hold for screen-space texts aligned with the viewport
    // and for pitched texts aligned with the map.
    let mut vec_east = Vec2::new(1.0f32, 0.0);
    let mut vec_south = Vec2::new(0.0f32, 1.0);

    if alignment.rotation == Alignment::Map && alignment.pitch == Alignment::Viewport {
        // Screen-space texts that stay east-west aligned.
        let projected_east =
            project_and_get_perspective_ratio(index, tile_projector, Vec2::new(anchor.x + 1.0, anchor.y), elevation);
        let to_east_x = projected_east.point.x - projected_point.point.x;
        let to_east_y = projected_east.point.y - projected_point.point.y;
        let angle = (to_east_y / to_east_x).atan() + if to_east_x < 0.0 { std::f32::consts::PI } else { 0.0 };
        vec_east = Vec2::new(angle.cos(), angle.sin());
        vec_south = Vec2::new(-angle.sin(), angle.cos());
    } else if alignment.rotation == Alignment::Viewport && alignment.pitch == Alignment::Map {
        // Pitched texts that stay aligned with the viewport's X axis.
        let (east, south) = tile_skew_vectors(index.view());
        vec_east = east.as_vec2();
        vec_south = south.as_vec2();
    }

    let mut base_point = projected_point.point;
    let mut distance_multiplier = tile_to_viewport;

    if alignment.pitch == Alignment::Map {
        // Offsets are in tile units for pitched boxes.
        base_point = anchor;
        distance_multiplier = (1.0 / f64::from(scale)
            * tile_projector.map_aligned_scale_at(&Point::new(f64::from(anchor.x), f64::from(anchor.y))))
            as f32;
        // The shader scales the label by the perspective ratio; variable
        // anchors already account for it.
        if shift.is_none() {
            let distance_ratio =
                projected_point.signed_distance_from_camera / index.view().camera_to_center_distance() as f32;
            let ratio = 0.5 + 0.5 * distance_ratio;
            distance_multiplier *= ratio.clamp(0.0, 4.0);
        }
    }

    if let Some(shift) = shift {
        base_point += vec_east * (shift.x * distance_multiplier) + vec_south * (shift.y * distance_multiplier);
    }

    let x_min = box_.x1 * distance_multiplier;
    let x_max = box_.x2 * distance_multiplier;
    let x_half = f32::midpoint(x_min, x_max);
    let y_min = box_.y1 * distance_multiplier;
    let y_max = box_.y2 * distance_multiplier;
    let y_half = f32::midpoint(y_min, y_max);

    // 0--1--2
    // |     |
    // 7     3
    // |     |
    // 6--5--4
    let offsets = [
        (x_min, y_min),
        (x_half, y_min),
        (x_max, y_min),
        (x_max, y_half),
        (x_max, y_max),
        (x_half, y_max),
        (x_min, y_max),
        (x_min, y_half),
    ];

    let mut any_point_visible = alignment.pitch == Alignment::Viewport;
    let mut bounds: CollisionBoundaries = [f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY];
    for (offset_x, offset_y) in offsets {
        let mut point = base_point + vec_east * offset_x + vec_south * offset_y;
        if alignment.pitch == Alignment::Map {
            let projected = project_and_get_perspective_ratio(index, tile_projector, point, elevation);
            any_point_visible = any_point_visible || !projected.occluded;
            point = projected.point;
        }
        bounds[0] = f32::min(bounds[0], point.x);
        bounds[1] = f32::min(bounds[1], point.y);
        bounds[2] = f32::max(bounds[2], point.x);
        bounds[3] = f32::max(bounds[3], point.y);
    }

    ProjectedBox { boundaries: bounds, all_points_occluded: !any_point_visible }
}

fn transform(pos_matrix: &DMat4, point: Vec2) -> DVec4 {
    *pos_matrix * DVec4::new(f64::from(point.x), f64::from(point.y), 0.0, 1.0)
}
#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use mln_engine::MapMode;
    use mln_engine::camera::{CameraLimits, TransformState};
    use mln_engine::query::IndexedSubfeature;
    use mln_engine::tile::OverscaledTileID;
    use mln_style::geo::UnwrappedLatLng;
    use mln_style::size::Size;
    use mln_style::tile_id::CanonicalTileID;

    use super::*;
    use crate::layers::symbol::instance::WritingMode;
    use crate::layers::symbol::pool::PoolRange;

    fn steeply_pitched_view() -> (OverscaledTileID, mln_engine::camera::View) {
        let tile = OverscaledTileID::new(17, 0, CanonicalTileID::new(14, 8192, 8192));
        let mut state = TransformState::default();
        state.set_size(Size::new(512, 512));
        state
            .set_limits(CameraLimits {
                max_pitch: mln_engine::camera::PitchLimit::Fixed(85.0),
                ..CameraLimits::default()
            })
            .unwrap();
        let n = std::f64::consts::PI * (1.0 - 2.0 * 8192.5 / 16384.0);
        let center = UnwrappedLatLng::new(n.sinh().atan().to_degrees(), 8192.5 / 16384.0 * 360.0 - 180.0).unwrap();
        state.set_lat_lng_zoom(&center, 17.5);
        state.set_pitch(85f64.to_radians());
        (tile, state.view().clone())
    }

    #[test]
    fn behind_camera_and_past_horizon_symbols_are_occluded() {
        let (tile, view) = steeply_pitched_view();
        let index = CollisionIndex::new(&view, MapMode::Continuous);
        let tile_projector = TileProjector::new(&view, &tile.to_unwrapped());
        let pixels_to_tile_units = tile.to_unwrapped().pixels_to_tile_units(1.0, view.zoom() as f32);
        let label_plane = LabelPlaneProjector::new(
            &tile_projector,
            SymbolHeights::default(),
            LabelAlignment { pitch: Alignment::Viewport, rotation: Alignment::Viewport },
            pixels_to_tile_units,
            Vec2::ZERO,
        );
        let part = PartCollision {
            tile_projector: &tile_projector,
            label_plane: &label_plane,
            heights: SymbolHeights::default(),
            translation: Vec2::ZERO,
            pixel_ratio: 1.0,
            scale: 1.0,
            pitch_factor: (view.pitch().cos() * view.camera_to_center_distance()) as f32,
            overlap_mode: Overlap::Always,
            alignment: LabelAlignment { pitch: Alignment::Viewport, rotation: Alignment::Viewport },
            keep_upright: false,
            avoid_edges: None,
            collision_group: CollisionGroup::ALL,
            every_circle: false,
        };
        let pools = PlacedSymbolPools::default();

        for (label, anchor, translation, expect_behind_camera) in [
            ("behind camera", Vec2::new(4096.0, 7500.0), Vec2::ZERO, true),
            ("translated behind camera", Vec2::new(4096.0, 4096.0), Vec2::new(0.0, 3404.0), true),
            ("past horizon", Vec2::new(4096.0, -100_000.0), Vec2::ZERO, false),
        ] {
            let drawn = anchor + translation;
            let projected = tile_projector.project(&Point::new(f64::from(drawn.x), f64::from(drawn.y)), 0.0);
            if expect_behind_camera {
                assert!(projected.signed_distance_from_camera < 0.0, "{label}: {projected:?}");
            } else {
                assert!(
                    tile_projector.is_past_mercator_horizon(projected.signed_distance_from_camera),
                    "{label}: {projected:?}"
                );
            }
            assert!(projected.point.x.abs() < 1.0 && projected.point.y.abs() < 1.0, "{label}: {projected:?}");

            let part = PartCollision { translation, ..part };

            let symbol = PlacedSymbol {
                anchor_point: anchor,
                segment: 0,
                lower_size: 16.0,
                upper_size: 16.0,
                line_offset: [0.0; 2],
                writing_modes: WritingMode::Horizontal,
                line: PoolRange::default(),
                tile_distances: PoolRange::default(),
                glyph_offsets: PoolRange::default(),
                glyph_span: [0.0, 0.0],
                start_index: 0,
                angle: 0.0,
                height_offset: 0.0,
                hidden: false,
            };
            let run = LabelRun { symbol: &symbol, vertical_symbol: None, pools: &pools, font_size: 16.0 };
            let boxes =
                [CollisionBox { anchor, x1: -20.0, y1: -10.0, x2: 20.0, y2: 10.0, signed_distance_from_anchor: 0.0 }];
            let feature = CollisionFeature {
                boxes: PoolRange::default(),
                indexed_feature: IndexedSubfeature {
                    index: 0,
                    source_layer_name: Arc::from(""),
                    bucket_leader_id: Arc::from(""),
                    sort_index: 0,
                    bucket_instance_id: 0,
                    collision_group_id: 0,
                    overlap_mode: Overlap::Always,
                    stands_at: None,
                },
                line_collision: LineCollision::None,
            };
            let mut projected_boxes = Vec::new();
            let mut scratch = LinePlacerScratch::default();
            let result = place_feature(&index, &part, &feature, &boxes, &run, None, &mut projected_boxes, &mut scratch);
            assert!(!result.placed, "{label}: viewport symbol must not place");
            assert!(result.occluded, "{label}: viewport symbol must be occluded even for Overlap::Always");
            assert!(projected_boxes.is_empty(), "{label}: no collision box should be reserved");

            let line_feature = CollisionFeature { line_collision: LineCollision::Prebuilt, ..feature };
            let mut line_boxes = Vec::new();
            let line_result =
                place_feature(&index, &part, &line_feature, &boxes, &run, None, &mut line_boxes, &mut scratch);
            assert!(!line_result.placed, "{label}: line symbol must not place");
            assert!(line_result.occluded, "{label}: line anchor must be occluded");
        }
    }

    fn flat_tile_view() -> (OverscaledTileID, mln_engine::camera::View) {
        let tile = OverscaledTileID::new(0, 0, CanonicalTileID::new(0, 0, 0));
        let mut state = TransformState::default();
        state.set_size(Size::new(512, 512));
        state.set_lat_lng_zoom(&UnwrappedLatLng::new(0.0, 0.0).unwrap(), 0.0);
        (tile, state.view().clone())
    }

    fn make_line_symbol(
        pools: &mut PlacedSymbolPools,
        anchor: Vec2,
        line: &[Point<i16>],
        glyph_offsets: &[f32],
        line_offset: [f32; 2],
        writing_modes: WritingMode,
    ) -> PlacedSymbol {
        let distances = line.iter().map(|&p| Vec2::new(f32::from(p.x), f32::from(p.y)).distance(anchor));
        PlacedSymbol {
            anchor_point: anchor,
            segment: 0,
            lower_size: 24.0,
            upper_size: 24.0,
            line_offset,
            writing_modes,
            line: PoolRange::extend(&mut pools.lines, line.iter().copied()),
            tile_distances: PoolRange::extend(&mut pools.tile_distances, distances),
            glyph_offsets: PoolRange::extend(&mut pools.glyph_offsets, glyph_offsets.iter().copied()),
            glyph_span: [
                glyph_offsets.first().copied().unwrap_or_default(),
                glyph_offsets.last().copied().unwrap_or_default(),
            ],
            start_index: 0,
            angle: 0.0,
            height_offset: 0.0,
            hidden: false,
        }
    }

    #[test]
    fn along_path_circles_follow_off_centre_flip_offset_and_writing_mode() {
        enum Expect {
            PlacedEast,
            PlacedWest,
            Unplaced,
        }
        struct Case<'a> {
            name: &'a str,
            line: &'a [Point<i16>],
            offsets: &'a [f32],
            line_offset: [f32; 2],
            keep_upright: bool,
            expect: Expect,
        }

        let (tile, view) = flat_tile_view();
        let index = CollisionIndex::new(&view, MapMode::Continuous);
        let tile_projector = TileProjector::new(&view, &tile.to_unwrapped());
        let pixels_to_tile_units = tile.to_unwrapped().pixels_to_tile_units(1.0, view.zoom() as f32);
        let pixel_ratio = 1.0 / pixels_to_tile_units;
        let label_plane = LabelPlaneProjector::new(
            &tile_projector,
            SymbolHeights::default(),
            LabelAlignment { pitch: Alignment::Viewport, rotation: Alignment::Map },
            pixels_to_tile_units,
            Vec2::ZERO,
        );
        let base_part = PartCollision {
            tile_projector: &tile_projector,
            label_plane: &label_plane,
            heights: SymbolHeights::default(),
            translation: Vec2::ZERO,
            pixel_ratio,
            scale: 1.0,
            pitch_factor: (view.pitch().cos() * view.camera_to_center_distance()) as f32,
            overlap_mode: Overlap::Always,
            alignment: LabelAlignment { pitch: Alignment::Viewport, rotation: Alignment::Map },
            keep_upright: true,
            avoid_edges: None,
            collision_group: CollisionGroup::ALL,
            every_circle: true,
        };
        let feature = CollisionFeature {
            boxes: PoolRange::default(),
            indexed_feature: IndexedSubfeature {
                index: 0,
                source_layer_name: Arc::from(""),
                bucket_leader_id: Arc::from(""),
                sort_index: 0,
                bucket_instance_id: 0,
                collision_group_id: 0,
                overlap_mode: Overlap::Always,
                stands_at: None,
            },
            line_collision: LineCollision::AlongPath { radius: 12.0 * pixels_to_tile_units },
        };
        let anchor = Vec2::new(4096.0, 4096.0);
        let anchor_grid = project_and_get_perspective_ratio(&index, &tile_projector, anchor, 0.0).point;

        // Horizontal cases: expected sign of circle centers relative to anchor.x.
        let east_to_west = [Point::new(7000, 4096), Point::new(1000, 4096)];
        // Anchor near the start of an east-to-west line: unflipped fits west,
        // flipped runs off the east start and must not place.
        let short_east_start = [Point::new(4200, 4096), Point::new(1000, 4096)];

        let cases = [
            Case {
                name: "east-to-west keep-upright false stays west",
                line: &east_to_west,
                offsets: &[12.0, 36.0, 60.0, 84.0],
                line_offset: [0.0, 0.0],
                keep_upright: false,
                expect: Expect::PlacedWest,
            },
            // line_offset.x is not negated on flip: glyph +20 flips to -20 along east-to-west (+20 east),
            // while line_offset.x = +80 moves 80 px west (along line direction), net 60 px west.
            Case {
                name: "east-to-west flip preserves line_offset.x direction",
                line: &east_to_west,
                offsets: &[10.0, 20.0],
                line_offset: [80.0, 0.0],
                keep_upright: true,
                expect: Expect::PlacedWest,
            },
            Case {
                name: "single-glyph east-to-west flips via segment upright",
                line: &east_to_west,
                offsets: &[48.0],
                line_offset: [0.0, 0.0],
                keep_upright: true,
                expect: Expect::PlacedEast,
            },
            Case {
                name: "flipped label off line start does not reserve ghost circles",
                line: &short_east_start,
                offsets: &[12.0, 36.0, 60.0, 84.0],
                line_offset: [0.0, 0.0],
                keep_upright: true,
                expect: Expect::Unplaced,
            },
        ];

        let mut scratch = LinePlacerScratch::default();
        for case in &cases {
            let name = case.name;
            let mut pools = PlacedSymbolPools::default();
            let symbol = make_line_symbol(
                &mut pools,
                anchor,
                case.line,
                case.offsets,
                case.line_offset,
                WritingMode::Horizontal,
            );
            let run = LabelRun { symbol: &symbol, vertical_symbol: None, pools: &pools, font_size: 24.0 };
            let part = PartCollision { keep_upright: case.keep_upright, ..base_part };
            let mut shapes = Vec::new();
            let result = place_feature(&index, &part, &feature, &[], &run, None, &mut shapes, &mut scratch);
            let centers: Vec<Vec2> = shapes
                .iter()
                .filter_map(|s| match s {
                    Some(Shape::Circle { center, .. }) => Some(*center),
                    _ => None,
                })
                .collect();
            match case.expect {
                Expect::Unplaced => {
                    assert!(!result.placed, "{name}: should not place");
                    assert!(centers.is_empty(), "{name}: should reserve no circles: {centers:?}");
                }
                Expect::PlacedEast => {
                    assert!(result.placed, "{name}: should place");
                    assert!(!centers.is_empty(), "{name}: should emit circles");
                    assert!(
                        centers.iter().all(|c| c.x > anchor_grid.x),
                        "{name}: expected all circles east of anchor ({}), got {centers:?}",
                        anchor_grid.x
                    );
                }
                Expect::PlacedWest => {
                    assert!(result.placed, "{name}: should place");
                    assert!(!centers.is_empty(), "{name}: should emit circles");
                    assert!(
                        centers.iter().all(|c| c.x < anchor_grid.x),
                        "{name}: expected all circles west of anchor ({}), got {centers:?}",
                        anchor_grid.x
                    );
                }
            }
        }

        // Steep CJK (WritingMode::Both) lines switch to the vertical run:
        // north-to-south stays unflipped (circles south of anchor); south-to-north
        // flips to read top-to-bottom (circles also south of anchor). Give the
        // vertical run a longer reach than horizontal to verify it is sampled.
        let north_to_south = [Point::new(4096, 1000), Point::new(4096, 7000)];
        let south_to_north = [Point::new(4096, 7000), Point::new(4096, 1000)];
        for (name, line) in [("steep north-to-south", &north_to_south), ("steep south-to-north flips", &south_to_north)]
        {
            let mut pools = PlacedSymbolPools::default();
            let horiz = make_line_symbol(&mut pools, anchor, line, &[12.0, 36.0], [0.0, 0.0], WritingMode::Both);
            let vert = make_line_symbol(
                &mut pools,
                anchor,
                line,
                &[12.0, 36.0, 84.0, 120.0],
                [0.0, 0.0],
                WritingMode::Vertical,
            );
            let run = LabelRun { symbol: &horiz, vertical_symbol: Some(&vert), pools: &pools, font_size: 24.0 };
            let mut shapes = Vec::new();
            let result = place_feature(&index, &base_part, &feature, &[], &run, None, &mut shapes, &mut scratch);
            let centers: Vec<Vec2> = shapes
                .iter()
                .filter_map(|s| match s {
                    Some(Shape::Circle { center, .. }) => Some(*center),
                    _ => None,
                })
                .collect();
            assert!(result.placed, "{name}: should place");
            assert!(!centers.is_empty(), "{name}: should emit circles");
            // In grid coordinates (+y is south/down on screen), both vertical
            // left-anchored labels draw south of the anchor, reaching the
            // vertical run's 120 px far end (well past horizontal's 36 px).
            assert!(
                centers.iter().all(|c| c.y > anchor_grid.y),
                "{name}: expected all circles south of anchor ({}), got {centers:?}",
                anchor_grid.y
            );
            let max_y = centers.iter().map(|c| c.y).fold(f32::NEG_INFINITY, f32::max);
            assert!(
                max_y > anchor_grid.y + 100.0,
                "{name}: expected circles to reach vertical run's far end (> {}), got max_y = {max_y}",
                anchor_grid.y + 100.0
            );
        }
    }
}
