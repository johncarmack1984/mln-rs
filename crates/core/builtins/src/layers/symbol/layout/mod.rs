// The layout keeps owned `SymbolFeature`s (see feature.rs), not the tile's
// layer, so it can wait for glyphs and images across worker messages.

mod bucket_writer;
mod glyph_table;
mod instances;
mod shaping;

use std::borrow::Cow;
use std::cell::Cell;
use std::ops::Range;
use std::sync::Arc;

use glam::Vec2;
use mln_engine::MapMode;
use mln_engine::draw::{Pass, Passes};
use mln_engine::layer::{BuildCx, EvaluatedLayer, Layout, LayoutCx, layers_by_id};
use mln_engine::placement::Overlap;
use mln_engine::text::glyph::{GlyphFont, GlyphID, TextImages, color_scale_bucket};
use mln_engine::text::shaping::upright_characters;
use mln_engine::text::tagged_string::{Section, SectionOptions};
use mln_engine::text::{TaggedString, TextOrientation, shape_arabic};
use mln_engine::tile::cut::{AncestorFeature, Uncut};
use mln_style::collections::VecMap;
use mln_style::constants::{EXTENT, TILE_SIZE_D};
use mln_style::crs::WorldMapping;
use mln_style::error::Error;
use mln_style::expression::{Dependency, EvaluationContext, GlobalStateMap};
use mln_style::feature::{GeometryCollection, GeometryTileFeature};
use mln_style::geometry::FeatureType;
use mln_style::hash::HashSet;
use mln_style::layer::LayerStyle;
use mln_style::layers::symbol_layer_properties::layout_slots;
use mln_style::layers::{SYMBOL_LAYOUT_SCHEMA, SymbolLayout, SymbolLayoutStyle, SymbolPaint, SymbolPaintStyle};
use mln_style::property::{DataDriven, EvalProp, EvaluatedProperties, PropValue};
use mln_style::tile_id::CanonicalTileID;
use mln_style::types::{
    AlignmentType, SymbolPlacementType, SymbolZOrderType, TextRotationAlignmentType, TextTransformType,
    TextWritingModeType,
};
use mln_style::{PropertyEvaluationParameters, i18n};

use self::glyph_table::GlyphTypeTables;
use crate::layers::clip_lines::ClippedLinesScratch;
use crate::layers::symbol::anchor::Anchor;
use crate::layers::symbol::anchors::LineAnchor;
use crate::layers::symbol::bucket::{CameraFilter, SymbolBucket};
use crate::layers::symbol::feature::{JoiningLine, SymbolFeature, SymbolIcon, VerticalText};
use crate::layers::symbol::instance::SymbolQuadSet;
use crate::layers::symbol::merge_lines::merge_joined_lines;
use crate::layers::symbol::placement::collision::{icon_overlap, text_overlap};
use crate::layers::symbol::polylabel::PolylabelScratch;
use crate::layers::{per_feature, sort_by_sort_key};

/// Reusable scratch buffers for line clipping, line anchor resampling, and
/// polygon label placement within a symbol bucket.
#[derive(Default)]
pub(super) struct AnchorScratch {
    pub(super) clipped_lines: ClippedLinesScratch,
    pub(super) line_anchors: Vec<LineAnchor>,
    pub(super) polylabel: PolylabelScratch,
    pub(super) ring_order: Vec<usize>,
    pub(super) polygon_ranges: Vec<Range<usize>>,
}

impl AnchorScratch {
    fn shrink_to_cap(&mut self) {
        self.clipped_lines.shrink_to(1024, 128);
        self.line_anchors.clear();
        self.line_anchors.shrink_to(128);
        self.polylabel.shrink_to(256);
        self.ring_order.clear();
        self.ring_order.shrink_to(128);
        self.polygon_ranges.clear();
        self.polygon_ranges.shrink_to(64);
    }
}

/// Reusable scratch buffers shared across features in a symbol bucket (and
/// across symbol buckets laid out on the same worker thread).
#[derive(Default)]
pub(super) struct SymbolBuildScratch {
    pub(super) quads: SymbolQuadSet,
    pub(super) key: String,
    pub(super) anchors: AnchorScratch,
}

thread_local! {
    static SHARED_SYMBOL_SCRATCH: Cell<Option<SymbolBuildScratch>> = const { Cell::new(None) };
}

impl SymbolBuildScratch {
    pub(super) fn with_shared<R>(f: impl FnOnce(&mut SymbolBuildScratch) -> R) -> R {
        let mut scratch = SHARED_SYMBOL_SCRATCH.try_with(Cell::take).ok().flatten().unwrap_or_default();
        let result = f(&mut scratch);
        scratch.shrink_to_cap();
        let _ = SHARED_SYMBOL_SCRATCH.try_with(|shared| shared.set(Some(scratch)));
        result
    }

    fn shrink_to_cap(&mut self) {
        self.quads.shrink_to(256);
        self.key.clear();
        self.key.shrink_to(256);
        self.anchors.shrink_to_cap();
    }
}

/// How a cut tile's ancestor's units map to the tile's.
#[derive(Clone, Copy, Debug)]
struct CutTransform {
    /// The tile's units in one of the ancestor's.
    scale: f64,
    /// Where the ancestor's origin is in the tile's units.
    origin: [f64; 2],
}

impl CutTransform {
    /// `point`, in the ancestor's units, in the tile's.
    fn to_cut(self, point: Vec2) -> Vec2 {
        let [x, y] = [0, 1].map(|axis| f64::from(point[axis]) * self.scale + self.origin[axis]);
        Vec2::new(x as f32, y as f32)
    }
}

/// The ancestor's features within a tile of the cut tile, not in it, whose
/// first lines connect, end to end, to a first line of one in it (matching
/// `include_index`): those whose lines may merge with its features'. In the
/// ancestor's order.
fn joinable(
    uncut: Uncut<'_>,
    len: usize,
    include_index: impl Fn(usize) -> bool,
) -> impl Iterator<Item = AncestorFeature<'_>> {
    let mut connected: HashSet<(i16, i16)> =
        (0..len).filter(|&i| include_index(i)).filter_map(|i| uncut.first_ring_ends(i)).flatten().collect();
    let nearby = || uncut.nearby(i64::from(EXTENT));
    let mut pending: Vec<(usize, [(i16, i16); 2])> =
        nearby().enumerate().filter_map(|(i, feature)| Some((i, feature.first_ring_ends()?))).collect();
    let mut joining = HashSet::default();
    loop {
        let found = joining.len();
        pending.retain(|&(i, ends)| {
            if !ends.iter().any(|end| connected.contains(end)) {
                return true;
            }
            connected.extend(ends);
            joining.insert(i);
            false
        });
        if joining.len() == found {
            break;
        }
    }
    nearby().enumerate().filter(move |(i, _)| joining.contains(i)).map(|(_, feature)| feature)
}

/// Whether `text-field` is set: a constant that is not empty, or an
/// expression.
fn has_text_field(layout: SymbolLayout<'_>) -> bool {
    layout.text_field().constant().is_none_or(|t| !t.is_empty())
}
fn has_text_font(layout: SymbolLayout<'_>) -> bool {
    layout.text_font().constant().is_none_or(|t| !t.is_empty())
}
fn has_icon_image(layout: SymbolLayout<'_>) -> bool {
    layout.icon_image().constant().is_none_or(|t| !t.is_empty())
}

fn create_layout(
    style: &LayerStyle,
    zoom: f64,
    canonical: CanonicalTileID,
    global_state: Option<Arc<GlobalStateMap>>,
) -> EvaluatedProperties {
    let mut evaluation_parameters = PropertyEvaluationParameters::new(zoom);
    evaluation_parameters.global_state = global_state;
    evaluation_parameters.canonical = Some(canonical);
    let mut layout = style.evaluate_layout(&evaluation_parameters);

    // Each icon resolves its own `icon-rotation-alignment`, and the
    // `icon-pitch-alignment` that follows it (`LabelAlignment::icon`).
    let evaluated = SymbolLayout::new(&layout);
    let text_rotation = match evaluated.text_rotation_alignment() {
        TextRotationAlignmentType::Auto if evaluated.symbol_placement() == SymbolPlacementType::Point => {
            TextRotationAlignmentType::Viewport
        }
        TextRotationAlignmentType::Auto => TextRotationAlignmentType::Map,
        alignment => alignment,
    };

    // If unspecified `text-pitch-alignment` inherits `text-rotation-alignment`,
    // and `viewport-glyph` pitches with the viewport.
    let text_pitch = match evaluated.text_pitch_alignment() {
        AlignmentType::Auto if text_rotation == TextRotationAlignmentType::Map => AlignmentType::Map,
        AlignmentType::Auto => AlignmentType::Viewport,
        alignment => alignment,
    };
    for (slot, value) in [
        (layout_slots::TEXT_ROTATION_ALIGNMENT, EvalProp::constant(text_rotation)),
        (layout_slots::TEXT_PITCH_ALIGNMENT, EvalProp::constant(text_pitch)),
    ] {
        if let Some(property) = layout.get_mut(slot) {
            *property = value;
        }
    }

    layout
}

/// The `text-size` or `icon-size` `value`, or `default` where the style sets
/// none, which the layout and its bucket evaluate at zooms of their own, with
/// `global_state`.
fn size_at_any_zoom(value: &PropValue, default: f32, global_state: Option<&Arc<GlobalStateMap>>) -> EvalProp {
    let mut size = per_feature(value, default);
    if let EvalProp::PerFeature { expression, .. } = &mut size
        && expression.dependencies().intersects(Dependency::GLOBAL_STATE)
    {
        Arc::make_mut(expression).capture_global_state(global_state.cloned());
    }
    size
}

/// The context to evaluate `feature`'s layout at `zoom` in, in the tile
/// `canonical` of the world square of `world`.
fn feature_context<'a>(
    zoom: f64,
    feature: &'a dyn GeometryTileFeature,
    canonical: &'a CanonicalTileID,
    world: &'a WorldMapping,
) -> EvaluationContext<'a> {
    EvaluationContext::with_zoom_feature(zoom, Some(feature))
        .with_canonical_tile_id(Some(canonical))
        .with_world(Some(world))
}

pub(crate) struct SymbolTileLayout {
    pub(crate) layer_paint_properties: VecMap<String, Arc<EvaluatedLayer>>,
    /// Shared by the bucket and the query records of its placed symbols.
    pub(crate) bucket_leader_id: Arc<str>,

    compare_text: VecMap<String, Vec<Anchor>>,

    /// The source layer's name, shared like `bucket_leader_id`.
    source_layer_name: Arc<str>,
    /// The leader's filter, where it reads the camera: placement evaluates
    /// what layout doesn't of it.
    camera_filter: Option<Box<CameraFilter>>,
    overscaling: f32,
    zoom: f64,
    canonical_id: CanonicalTileID,
    /// The mapping of the map's world square, which the tile divides.
    world: WorldMapping,
    mode: MapMode,
    pixel_ratio: f32,
    tile_pixel_ratio: f32,

    icons_need_linear: bool,
    sort_features_by_y: bool,
    sort_features_by_key: bool,
    allow_vertical_placement: bool,
    text_images: TextImages,
    placement_modes: Vec<TextWritingModeType>,

    /// The sizes, to evaluate at any zoom ([`size_at_any_zoom`]).
    text_size: EvalProp,
    icon_size: EvalProp,
    /// Whether the style sets `text-radial-offset`.
    has_text_radial_offset: bool,
    /// Whether the style sets `text-variable-anchor-offset`.
    has_text_variable_anchor_offset: bool,

    layout: Arc<EvaluatedProperties>,

    features: Vec<SymbolFeature>,

    /// For a tile cut from an ancestor, how the ancestor's units map to the
    /// tile's: the features it lays labels out along whole are in the
    /// ancestor's.
    cut: Option<CutTransform>,

    /// Whether a feature has text that font files shape, which
    /// `finalize_symbols` takes the shaping of.
    has_font_text: bool,
}

impl SymbolTileLayout {
    /// Selects the features of `cx`'s group, evaluates their text and
    /// icons, and asks for their glyphs and images.
    fn lay_out(cx: &mut LayoutCx<'_>) -> Result<Self, Error> {
        let layers = cx.layers();
        let tile_id = cx.tile();
        let global_state = cx.global_state();
        let leader = &*layers[0].style;
        // Only the indices determine what is baked into the atlas. The
        // evaluated colors and transitions stay in the layer's paint rows.
        let mut channels = [(u16::MAX, None); 3];
        let layer_colors = SymbolPaintStyle::new(leader.paint()).text_override_colors().as_map();
        for (channel, key) in channels.iter_mut().zip(SymbolPaint::new(&layers[0].paint).text_override_colors().keys())
        {
            let only_sections = layer_colors.is_none_or(|colors| !colors.contains_key(key));
            *channel = (key.parse().unwrap_or(u16::MAX), only_sections.then_some(key));
        }
        let overscaling = tile_id.overscale_factor() as f32;
        let zoom = f64::from(tile_id.overscaled_z);
        let tile_size = (TILE_SIZE_D * f64::from(overscaling)) as u32;
        let tile_pixel_ratio = EXTENT as f32 / tile_size as f32;
        let layout = Arc::new(create_layout(leader, zoom, tile_id.canonical, global_state.cloned()));

        let style_layout = SymbolLayoutStyle::new(leader.layout());

        let mut this = SymbolTileLayout {
            layer_paint_properties: VecMap::new(),
            bucket_leader_id: Arc::from(leader.id.as_str()),
            compare_text: VecMap::new(),
            source_layer_name: Arc::from(cx.source_layer_name()),
            camera_filter: None,
            overscaling,
            zoom,
            canonical_id: tile_id.canonical,
            world: cx.world().clone(),
            mode: cx.mode(),
            pixel_ratio: cx.pixel_ratio(),
            tile_pixel_ratio,
            icons_need_linear: false,
            sort_features_by_y: false,
            sort_features_by_key: false,
            allow_vertical_placement: false,
            text_images: TextImages::None,
            placement_modes: Vec::new(),
            text_size: size_at_any_zoom(
                style_layout.text_size(),
                SYMBOL_LAYOUT_SCHEMA.default_value(layout_slots::TEXT_SIZE),
                global_state,
            ),
            icon_size: size_at_any_zoom(
                style_layout.icon_size(),
                SYMBOL_LAYOUT_SCHEMA.default_value(layout_slots::ICON_SIZE),
                global_state,
            ),
            has_text_radial_offset: !style_layout.text_radial_offset().is_undefined(),
            has_text_variable_anchor_offset: !style_layout.text_variable_anchor_offset().is_undefined(),
            layout,
            features: Vec::new(),
            cut: None,
            has_font_text: false,
        };

        if leader.filter.reads_camera() {
            this.camera_filter = Some(Box::new(CameraFilter {
                filter: leader.filter.clone(),
                source_layer: Arc::clone(&this.source_layer_name),
                global_state: global_state.cloned(),
            }));
        }

        let evaluated_layout = Arc::clone(&this.layout);
        let layout = SymbolLayout::new(&evaluated_layout);
        let has_text = has_text_field(layout) && has_text_font(layout);
        let has_icon = has_icon_image(layout);

        if !has_text && !has_icon {
            return Ok(this);
        }

        let has_symbol_sort_key = !style_layout.symbol_sort_key().is_undefined();
        let symbol_z_order = layout.symbol_z_order();
        this.sort_features_by_key = symbol_z_order != SymbolZOrderType::ViewportY && has_symbol_sort_key;
        let z_order_by_viewport_y = symbol_z_order == SymbolZOrderType::ViewportY
            || (symbol_z_order == SymbolZOrderType::Auto && !this.sort_features_by_key);
        this.sort_features_by_y = z_order_by_viewport_y
            && (text_overlap(layout) != Overlap::Never
                || icon_overlap(layout) != Overlap::Never
                || layout.text_ignore_placement()
                || layout.icon_ignore_placement());
        if layout.symbol_placement() == SymbolPlacementType::Point {
            // Remove duplicates and preserve order.
            let mut placement_modes = Vec::new();
            for placement_mode in layout.text_writing_mode().iter() {
                this.allow_vertical_placement =
                    this.allow_vertical_placement || placement_mode == TextWritingModeType::Vertical;
                if !placement_modes.contains(&placement_mode) {
                    placement_modes.push(placement_mode);
                }
            }
            this.placement_modes = placement_modes;
        }

        let geometry_layer = cx.source_layer()?;
        let canonical_id = this.canonical_id;
        let world = cx.world();
        let font_faces = cx.font_faces();
        let available_images = cx.available_images();
        let unavailable_images = cx.unavailable_images();
        let sizes = |size: &EvalProp, both_zooms, feature: Option<&dyn GeometryTileFeature>| {
            let at = |z| {
                let context = EvaluationContext::with_zoom_feature(z, feature)
                    .with_canonical_tile_id(Some(&canonical_id))
                    .with_world(Some(world));
                DataDriven::<f32>::new(size).evaluate(&context)
            };
            let next = at(zoom + 1.0);
            let current =
                if both_zooms && size.expression().is_some_and(|e| !e.is_zoom_constant()) { at(zoom) } else { next };
            [current, next]
        };
        let text_sizes = |feature: Option<&dyn GeometryTileFeature>| sizes(&this.text_size, true, feature);
        let providers = cx.has_sprite_providers();
        let icon_sizes = |feature: Option<&dyn GeometryTileFeature>| sizes(&this.icon_size, providers, feature);
        let uniform_text_sizes =
            this.text_size.expression().is_none_or(|e| e.is_feature_constant()).then(|| text_sizes(None));
        let uniform_icon_sizes =
            (has_icon && this.icon_size.expression().is_none_or(|e| e.is_feature_constant())).then(|| icon_sizes(None));
        let context = cx.filter_context().with_font_faces(font_faces.map(|faces| &**faces));
        let selection = cx.select(&geometry_layer, context);
        let mut glyph_type_tables = GlyphTypeTables::new(font_faces.cloned(), cx.has_glyphs());
        let placement = layout.symbol_placement();
        let uncut = geometry_layer.uncut();
        this.cut = uncut.map(|uncut| CutTransform { scale: uncut.scale(), origin: uncut.to_cut([0.0, 0.0]) });
        let all_pbf = glyph_type_tables.is_all_pbf();
        let mut chars_scratch: Vec<char> = Vec::new();
        let mut sub_string_scratch: Vec<char> = Vec::new();
        let mut char_types_scratch: Vec<GlyphFont> = Vec::new();
        // A feature that only joins the lines of those in the tile: its own
        // lines don't reach it, so it takes none of its symbols.
        let mut joining = Vec::new();
        let mut add = |mut ft: SymbolFeature, feature: &dyn GeometryTileFeature, joins: bool| {
            ft.text_sizes = uniform_text_sizes.unwrap_or_else(|| text_sizes(Some(feature)));
            if has_text {
                let formatted = layout.text_field().evaluate(
                    &EvaluationContext::with_zoom_feature(zoom, Some(feature))
                        .with_available_images(Some(available_images))
                        .with_unavailable_images(Some(unavailable_images))
                        .with_canonical_tile_id(Some(&canonical_id))
                        .with_world(Some(world))
                        .with_font_faces(font_faces.map(|faces| &**faces)),
                );
                let context = feature_context(zoom, feature, &canonical_id, world);
                let text_transform = layout.text_transform().evaluate(&context);
                let language = layout.text_language().evaluate(&context);
                ft.text_language = (!language.is_empty()).then(|| Arc::from(language));
                let evaluated_font_stack;
                let base_font_stack = if layout.text_font().is_constant() {
                    layout.text_font().uniform().as_slice()
                } else {
                    evaluated_font_stack = layout.text_font().evaluate(&context);
                    evaluated_font_stack.as_slice()
                };
                let [current, next] = ft.text_sizes;
                let feature_text_size = current.max(next);

                let mut formatted_text = TaggedString::default();
                // Vertical layout reads the runs of a label that stands
                // upright in places, such as digits among CJK, a character
                // at a time: where the layer can lay text out vertically,
                // the device's fonts shape only such a label's complex
                // scripts.
                let may_be_vertical = this.allow_vertical_placement
                    || (layout.text_rotation_alignment() != TextRotationAlignmentType::Viewport
                        && layout.symbol_placement() != SymbolPlacementType::Point);
                let upright = may_be_vertical
                    && formatted
                        .sections
                        .iter()
                        .any(|section| section.text.chars().any(i18n::has_upright_vertical_orientation));

                for section in &formatted.sections {
                    if let Some(image) = &section.image {
                        // An empty image name means no image, so it is not an image
                        // dependency.
                        if !image.is_empty() {
                            // An inline image starts at its intrinsic size at the bucket zoom.
                            // Only the change in text size scales it over this zoom interval.
                            let scale = if current > 0.0 { feature_text_size / current } else { 1.0 };
                            cx.need_placed_icon(image.id(), scale * this.pixel_ratio);
                        }
                        formatted_text.add_image_section(image.id(), section.vertical_align.unwrap_or_default());
                        continue;
                    }
                    let text = match text_transform {
                        TextTransformType::Uppercase => Cow::Owned(section.text.to_uppercase()),
                        TextTransformType::Lowercase => Cow::Owned(section.text.to_lowercase()),
                        TextTransformType::None => Cow::Borrowed(section.text.as_str()),
                    };

                    // Only the sections that draw from glyph PBFs take their
                    // Arabic presentation forms. A font file needs the
                    // letters themselves, to apply its own joining rules.
                    chars_scratch.clear();
                    chars_scratch.extend(text.chars());
                    let section_scale = section.font_scale.unwrap_or(1.0);
                    let section_font_stack = section.font_stack.as_deref().unwrap_or(base_font_stack);
                    let color_scale = color_scale_bucket(feature_text_size * section_scale as f32 * this.pixel_ratio);

                    let mut palette = mln_engine::text::glyph::PaletteIndices::default();
                    if channels[0].0 != u16::MAX {
                        for (slot, (index, section_key)) in palette.0.iter_mut().zip(channels) {
                            if section_key
                                .is_none_or(|key| section.override_colors.as_ref().is_some_and(|m| m.contains_key(key)))
                            {
                                *slot = index;
                            }
                        }
                    }
                    let mut add_sub_string =
                        |sub_string: &[char],
                         sub_string_type: GlyphFont,
                         key_section: bool,
                         formatted_text: &mut TaggedString| {
                            if sub_string.is_empty() {
                                return;
                            }
                            let shaped = if sub_string_type == GlyphFont::FontPBF {
                                shape_arabic(sub_string)
                            } else {
                                Cow::Borrowed(sub_string)
                            };
                            let mut options = SectionOptions::new(
                                section_scale as f32,
                                section_font_stack.to_vec(),
                                sub_string_type,
                                section.text_color,
                            );
                            options.set_palette(palette, section.override_colors.clone());
                            options.key_section = key_section;
                            options.vertical_align = section.vertical_align.unwrap_or_default();
                            options.color_scale = color_scale;
                            if sub_string_type == GlyphFont::FontPBF {
                                let ids = shaped.iter().flat_map(|&c| {
                                    let vertical = if upright { i18n::verticalize_punctuation(c) } else { None };
                                    GlyphID::from_char(c).into_iter().chain(vertical.and_then(GlyphID::from_char))
                                });
                                cx.glyphs().record_section_glyphs(&mut options, ft.text_language.as_ref(), ids);
                            } else {
                                this.has_font_text = true;
                                // Glyph 0 stands for the font file. Device fonts
                                // are chosen later for each cluster.
                                if sub_string_type != GlyphFont::SYSTEM {
                                    let file = GlyphID::with_type(0, sub_string_type);
                                    cx.glyphs().record_pbf_glyphs(section_font_stack, 0, [file]);
                                }
                                cx.glyphs().record_shape(
                                    section_font_stack.to_vec(),
                                    (sub_string_type, TextOrientation::Horizontal, ft.text_language.clone()),
                                    shaped.as_ref().to_vec(),
                                    palette,
                                    color_scale,
                                );
                            }
                            formatted_text.add_text_section(shaped.as_ref(), options);
                        };

                    if all_pbf {
                        add_sub_string(&chars_scratch, GlyphFont::FontPBF, true, &mut formatted_text);
                    } else {
                        let glyph_types = glyph_type_tables.get(section_font_stack);
                        glyph_types.assign(&chars_scratch, upright, &mut char_types_scratch);
                        sub_string_scratch.clear();
                        let mut sub_string_type = char_types_scratch.first().copied().unwrap_or(GlyphFont::FontPBF);

                        for (&ch, &ch_type) in chars_scratch.iter().zip(&char_types_scratch) {
                            if ch_type != sub_string_type {
                                add_sub_string(&sub_string_scratch, sub_string_type, false, &mut formatted_text);
                                sub_string_scratch.clear();
                                sub_string_type = ch_type;
                            }

                            sub_string_scratch.push(ch);
                        }

                        add_sub_string(&sub_string_scratch, sub_string_type, true, &mut formatted_text);
                    }
                }

                // A label that font faces shape and that may be laid out
                // vertically also shapes its font sections' runs for that
                // layout: the runs that stand upright top to bottom.
                if upright && formatted_text.has_font_sections() {
                    let upright = upright_characters(formatted_text.text(), this.allow_vertical_placement, |i| {
                        !matches!(
                            formatted_text.sections()[usize::from(formatted_text.section_index(i))],
                            Section::Image { .. }
                        )
                    });
                    for (range, section_index, orientation) in shaping::vertical_runs(&formatted_text, &upright) {
                        if let Some(section) = formatted_text.sections()[usize::from(section_index)].options()
                            && section.font != GlyphFont::FontPBF
                        {
                            cx.glyphs().record_shape(
                                section.font_stack.clone(),
                                (section.font, orientation, ft.text_language.clone()),
                                formatted_text.text()[range].to_vec(),
                                section.palette,
                                section.color_scale,
                            );
                        }
                    }
                    ft.vertical_text = Some(Box::new(VerticalText::Upright(upright)));
                }

                ft.formatted_text = Some(formatted_text);
            }

            if joins {
                if ft.formatted_text.is_some() {
                    joining.push(ft);
                }
                return;
            }

            if has_icon {
                let icon = layout.icon_image().evaluate(
                    &EvaluationContext::with_zoom_feature(zoom, Some(feature))
                        .with_available_images(Some(available_images))
                        .with_unavailable_images(Some(unavailable_images))
                        .with_canonical_tile_id(Some(&canonical_id))
                        .with_world(Some(world)),
                );
                // An empty icon name means no icon, so it is not an image
                // dependency.
                if !icon.is_empty() {
                    let [current, size] = uniform_icon_sizes.unwrap_or_else(|| icon_sizes(Some(feature)));
                    let scale = current.max(size) * this.pixel_ratio;
                    cx.need_placed_icon(icon.id(), scale);
                    ft.icon = Some(SymbolIcon { id: icon.into_id(), size, scale });
                }
            }

            if ft.formatted_text.is_some() || ft.icon.is_some() {
                if this.sort_features_by_key {
                    ft.sort_key =
                        layout.symbol_sort_key().evaluate(&feature_context(zoom, feature, &canonical_id, world));
                }
                this.features.push(ft);
            }
        };

        for i in selection.candidates(geometry_layer.len()) {
            let feature = geometry_layer.feature(i)?;
            if !selection.selects(&feature) {
                continue;
            }
            // Lay out unedited lines and polygons whole in ancestor units.
            // Expressions still read the original tile feature.
            let whole = uncut
                .filter(|_| {
                    !geometry_layer.is_feature_edited(i)
                        && (placement != SymbolPlacementType::Point || feature.feature_type() == FeatureType::Polygon)
                })
                .and_then(|uncut| uncut.geometry(i));
            let in_ancestor_units = whole.is_some();
            let mut ft = match whole {
                Some(geometry) => SymbolFeature::new(feature.feature_type(), geometry),
                None if placement == SymbolPlacementType::Line => {
                    SymbolFeature::new(feature.feature_type(), feature.geometry()?.into_owned())
                }
                None => SymbolFeature::deferred(feature.feature_type()),
            };
            ft.index = i;
            ft.in_ancestor_units = in_ancestor_units;
            add(ft, &feature, false);
        }
        if placement == SymbolPlacementType::Line
            && let Some(uncut) = uncut
        {
            for feature in joinable(uncut, geometry_layer.len(), |i| !geometry_layer.is_feature_edited(i))
                .filter(|feature| selection.evaluates(feature))
            {
                let geometry = feature.geometries().map_or_else(|_| GeometryCollection::default(), Cow::into_owned);
                let mut ft = SymbolFeature::new(feature.feature_type(), geometry);
                ft.in_ancestor_units = true;
                add(ft, &JoiningLine(feature), true);
            }
        }
        drop(geometry_layer);

        if !this.features.is_empty() {
            this.layer_paint_properties = layers_by_id(cx.layers());
        }

        if this.sort_features_by_key {
            sort_by_sort_key(&mut this.features, |f| f.sort_key);
        }

        if placement == SymbolPlacementType::Line {
            merge_joined_lines(&mut this.features, joining);
        }

        Ok(this)
    }
}

impl Layout for SymbolTileLayout {
    type Bucket = SymbolBucket;

    fn render_passes(layer: &EvaluatedLayer, bucket: &SymbolBucket) -> Passes {
        // A font's own colors remain visible even with transparent text-color.
        if bucket.text_images == TextImages::FixedColor
            && SymbolPaint::new(&layer.paint).text_opacity().constant_or(&1.0) > 0.0
        {
            layer.render_passes | Passes::only(Pass::Translucent)
        } else {
            layer.render_passes
        }
    }

    /// A symbol layout always waits for its glyphs and images.
    fn needs_resources(_group: &[Arc<EvaluatedLayer>]) -> bool {
        true
    }

    fn new(cx: &mut LayoutCx<'_>) -> Result<Self, Error> {
        SymbolTileLayout::lay_out(cx)
    }

    /// With `resolved`, applies the shaping of the text that font faces
    /// draw and builds the bucket in one streaming pass over its features.
    fn build(mut self, cx: &mut BuildCx<'_>) -> Result<Option<SymbolBucket>, Error> {
        if self.features.is_empty() {
            return Ok(None);
        }
        let Some(resolved) = cx.resolved() else {
            return Ok(None);
        };
        let source_layer = cx.source_layer()?;
        if self.has_font_text {
            self.finalize_symbols(resolved.shaping());
        }
        let bucket = self.build_bucket(&source_layer, resolved.glyphs(), resolved.icons(), cx)?;
        Ok(bucket.filter(SymbolBucket::has_data))
    }
}

#[cfg(test)]
mod tests {
    use geo_types::{Geometry, LineString};
    use mln_engine::text::tagged_string::font_stack_hash;
    use mln_engine::tile::TileData;
    use mln_engine::tile::cut::{Ancestor, Cut, CutData};
    use mln_style::feature::{Feature, Identifier, PropertyMap};

    use super::*;

    #[test]
    fn a_cut_tile_joins_the_lines_that_connect_to_its_own() {
        let half = (EXTENT / 2) as i16;
        let line = |id: u64, points: Vec<(i16, i16)>| Feature {
            geometry: Some(Geometry::LineString(LineString::from(points))),
            properties: Arc::new(PropertyMap::new()),
            id: Identifier::Uint(id),
        };
        // The cut tile is the ancestor's north-west quarter: 0 and 2 reach
        // it, 1 continues 2 away from it, and 3 is near but apart.
        let lines = vec![
            line(0, vec![(half - 400, 100), (half - 100, 100)]),
            line(1, vec![(half + 600, 100), (half + 900, 100)]),
            line(2, vec![(half - 100, 100), (half + 600, 100)]),
            line(3, vec![(half + 600, 300), (half + 900, 300)]),
        ];
        let ancestor = Arc::new(Ancestor::new(TileData::Features(Arc::new(lines))));
        let cut = Cut::of(&CanonicalTileID::new(1, 0, 0), 0).expect("a cut");
        let data = TileData::Cut(Arc::new(CutData::new(ancestor, cut)));
        let layer = data.layer("lines").unwrap().unwrap();
        let joining: Vec<_> = joinable(layer.uncut().unwrap(), layer.len(), |_| true).map(|f| f.id()).collect();
        assert_eq!(joining, [Identifier::Uint(1)]);
    }

    #[test]
    fn symbol_layout_scopes_pbf_glyph_scales_per_glyph_including_vertical_punctuation() {
        use geo_types::Point;
        use mln_engine::bench::TileLayout;
        use mln_style::Style;
        use mln_style::feature::Value;

        let style_json = mln_wire::json!({
            "version": 8,
            "glyphs": "local://{fontstack}/{range}.pbf",
            "sources": { "source": { "type": "vector", "tiles": ["tiles"] } },
            "layers": [{
                "id": "labels",
                "type": "symbol",
                "source": "source",
                "layout": {
                    "text-field": ["get", "label"],
                    "text-font": ["Test"],
                    "text-size": ["get", "size"],
                    "text-writing-mode": ["horizontal", "vertical"]
                }
            }]
        });
        let registry = crate::registry();
        let style = Style::from_json(registry.style(), style_json.to_string()).unwrap();
        let features = vec![
            Feature {
                geometry: Some(Geometry::Point(Point::new(100, 100))),
                properties: Arc::new(PropertyMap::from_iter([
                    ("label".to_owned(), Value::String("A".to_owned())),
                    ("size".to_owned(), Value::Double(24.0)),
                ])),
                id: Identifier::Uint(1),
            },
            Feature {
                geometry: Some(Geometry::Point(Point::new(200, 200))),
                properties: Arc::new(PropertyMap::from_iter([
                    ("label".to_owned(), Value::String("中（".to_owned())),
                    ("size".to_owned(), Value::Double(48.0)),
                ])),
                id: Identifier::Uint(2),
            },
        ];
        let data = TileData::Features(Arc::new(features));
        let deps = TileLayout::discover(&registry, &style, "source", |_| true, (0, 0, 0), &data).unwrap();

        let stack = vec!["Test".to_owned()];
        let scales = &deps.glyphs[&font_stack_hash(&stack)].ids;
        let gid_a = GlyphID::from_char('A').unwrap();
        let gid_cjk = GlyphID::from_char('中').unwrap();
        let gid_paren = GlyphID::from_char('（').unwrap();
        let gid_vert_paren = i18n::verticalize_punctuation('（').and_then(GlyphID::from_char).unwrap();

        assert_eq!(scales[&gid_a], 1);
        assert_eq!(scales[&gid_cjk], 2);
        assert_eq!(scales[&gid_paren], 2);
        assert_eq!(scales[&gid_vert_paren], 2);
    }

    #[test]
    fn decreasing_text_size_picks_scale_from_larger_zoom_endpoint() {
        use geo_types::Point;
        use mln_engine::bench::TileLayout;
        use mln_style::Style;
        use mln_style::feature::Value;

        let style_json = mln_wire::json!({
            "version": 8,
            "glyphs": "local://{fontstack}/{range}.pbf",
            "sources": { "source": { "type": "vector", "tiles": ["tiles"] } },
            "layers": [{
                "id": "labels",
                "type": "symbol",
                "source": "source",
                "layout": {
                    "text-field": ["get", "label"],
                    "text-font": ["Test"],
                    "text-size": ["interpolate", ["linear"], ["zoom"], 9, 192, 10, 12]
                }
            }]
        });
        let registry = crate::registry();
        let style = Style::from_json(registry.style(), style_json.to_string()).unwrap();
        let data = TileData::Features(Arc::new(vec![Feature {
            geometry: Some(Geometry::Point(Point::new(100, 100))),
            properties: Arc::new(PropertyMap::from_iter([("label".to_owned(), Value::String("A".to_owned()))])),
            id: Identifier::Uint(1),
        }]));
        let deps = TileLayout::discover(&registry, &style, "source", |_| true, (9, 0, 0), &data).unwrap();
        let scales = &deps.glyphs[&font_stack_hash(&vec!["Test".to_owned()])].ids;
        assert_eq!(scales[&GlyphID::from_char('A').unwrap()], 8);
    }
}
