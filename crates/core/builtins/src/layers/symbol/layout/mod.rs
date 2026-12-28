// The layout keeps owned `SymbolFeature`s (see feature.rs), not the tile's
// layer, so it can wait for glyphs and images across worker messages.

mod bucket_writer;
mod glyph_table;
mod instances;
mod shaping;

use std::borrow::Cow;
use std::sync::Arc;

use glam::Vec2;
use mln_engine::MapMode;
use mln_engine::draw::{Pass, Passes};
use mln_engine::image::ImageType;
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
use mln_style::expression::{EvaluationContext, GlobalStateMap};
use mln_style::feature::{GeometryCollection, GeometryTileFeature};
use mln_style::geometry::FeatureType;
use mln_style::hash::HashSet;
use mln_style::layers::Symbol;
use mln_style::layers::symbol_layer_properties::SymbolLayoutProperties;
use mln_style::property::evaluated::Evaluated;
use mln_style::property::stage::{PossiblyEvaluated, Unevaluated};
use mln_style::property::value::PropertyValue;
use mln_style::tile_id::CanonicalTileID;
use mln_style::types::{
    AlignmentType, SymbolPlacementType, SymbolZOrderType, TextRotationAlignmentType, TextTransformType,
    TextWritingModeType, VariableAnchorOffsetCollection,
};
use mln_style::{PropertyEvaluationParameters, StyleValue as _, i18n};

use self::glyph_table::GlyphTypeTables;
use crate::layers::sort_by_sort_key;
use crate::layers::symbol::anchor::Anchor;
use crate::layers::symbol::bucket::{CameraFilter, SortKeyRange, SymbolBucket};
use crate::layers::symbol::feature::{JoiningLine, SymbolFeature, VerticalText};
use crate::layers::symbol::instance::{LaidOutSymbol, SymbolInstancePools};
use crate::layers::symbol::merge_lines::merge_joined_lines;
use crate::layers::symbol::placement::collision::{icon_overlap, text_overlap};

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
) -> impl Iterator<Item = &AncestorFeature> {
    fn ends(geometry: &GeometryCollection) -> Option<[(i16, i16); 2]> {
        let line = geometry.first()?;
        let (first, last) = (line.first()?, line.last()?);
        Some([(first.x, first.y), (last.x, last.y)])
    }
    let mut connected: HashSet<(i16, i16)> =
        (0..len).filter(|&i| include_index(i)).filter_map(|i| uncut.geometry(i)).filter_map(ends).flatten().collect();
    let nearby = || uncut.nearby(i64::from(EXTENT));
    let mut pending: Vec<(usize, [(i16, i16); 2])> =
        nearby().enumerate().filter_map(|(i, feature)| Some((i, ends(feature.geometries().ok()?.as_ref())?))).collect();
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
fn has_text_field(layout: &SymbolLayoutProperties<PossiblyEvaluated>) -> bool {
    layout.text_field.constant().is_none_or(|t| !t.is_empty())
}
fn has_text_font(layout: &SymbolLayoutProperties<PossiblyEvaluated>) -> bool {
    layout.text_font.constant().is_none_or(|t| !t.is_empty())
}
fn has_icon_image(layout: &SymbolLayoutProperties<PossiblyEvaluated>) -> bool {
    layout.icon_image.constant().is_none_or(|t| !t.is_empty())
}

fn create_layout(
    unevaluated: &SymbolLayoutProperties<Unevaluated>,
    zoom: f64,
    canonical: CanonicalTileID,
    global_state: Option<Arc<GlobalStateMap>>,
) -> SymbolLayoutProperties<PossiblyEvaluated> {
    let mut evaluation_parameters = PropertyEvaluationParameters::new(zoom);
    evaluation_parameters.global_state = global_state;
    evaluation_parameters.canonical = Some(canonical);
    let mut layout = unevaluated.evaluate(&evaluation_parameters);

    // Each icon resolves its own `icon-rotation-alignment`, and the
    // `icon-pitch-alignment` that follows it (`LabelAlignment::icon`).
    let placement = layout.symbol_placement.clone();
    if *layout.text_rotation_alignment.uniform() == TextRotationAlignmentType::Auto {
        layout.text_rotation_alignment = Evaluated::Constant(if *placement.uniform() == SymbolPlacementType::Point {
            TextRotationAlignmentType::Viewport
        } else {
            TextRotationAlignmentType::Map
        });
    }

    // If unspecified `text-pitch-alignment` inherits `text-rotation-alignment`,
    // and `viewport-glyph` pitches with the viewport.
    if *layout.text_pitch_alignment.uniform() == AlignmentType::Auto {
        layout.text_pitch_alignment =
            Evaluated::Constant(if *layout.text_rotation_alignment.uniform() == TextRotationAlignmentType::Map {
                AlignmentType::Map
            } else {
                AlignmentType::Viewport
            });
    }

    layout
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

fn evaluate_size(value: &PropertyValue<f32>, context: &EvaluationContext<'_>, default: f32) -> f32 {
    match value {
        PropertyValue::Undefined => default,
        PropertyValue::Constant(v) => *v,
        PropertyValue::Expression(expr) => expr.evaluate(context, default),
    }
}

pub(crate) struct SymbolLayout {
    pub(crate) layer_paint_properties: VecMap<String, Arc<EvaluatedLayer<Symbol>>>,
    /// Shared by the bucket and the query records of its placed symbols.
    pub(crate) bucket_leader_id: Arc<str>,
    symbols: Vec<LaidOutSymbol>,
    symbol_instance_pools: SymbolInstancePools,
    pub(crate) sort_key_ranges: Vec<SortKeyRange>,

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

    text_size: PropertyValue<f32>,
    icon_size: PropertyValue<f32>,
    text_radial_offset: PropertyValue<f32>,
    text_variable_anchor_offset: PropertyValue<VariableAnchorOffsetCollection>,

    layout: Arc<SymbolLayoutProperties<PossiblyEvaluated>>,

    features: Vec<SymbolFeature>,

    /// For a tile cut from an ancestor, how the ancestor's units map to the
    /// tile's: the features it lays labels out along whole are in the
    /// ancestor's.
    cut: Option<CutTransform>,

    /// Whether a feature has text that font files shape, which
    /// `finalize_symbols` takes the shaping of.
    has_font_text: bool,
}

impl SymbolLayout {
    /// Selects the features of `cx`'s group, evaluates their text and
    /// icons, and asks for their glyphs and images.
    fn lay_out(cx: &mut LayoutCx<'_, Symbol>) -> Result<Self, Error> {
        fn capture<T>(property_value: &mut PropertyValue<T>, global_state: Option<&Arc<GlobalStateMap>>) {
            if let Some(expression) = property_value.as_expression_mut() {
                expression.capture_global_state(global_state.cloned());
            }
        }

        let layers = cx.layers();
        let tile_id = cx.tile();
        let global_state = cx.global_state();
        let leader = &*layers[0].style;
        let overscaling = tile_id.overscale_factor() as f32;
        let zoom = f64::from(tile_id.overscaled_z);
        let tile_size = (TILE_SIZE_D * f64::from(overscaling)) as u32;
        let tile_pixel_ratio = EXTENT as f32 / tile_size as f32;
        let layout = Arc::new(create_layout(&leader.layout, zoom, tile_id.canonical, global_state.cloned()));

        let mut this = SymbolLayout {
            layer_paint_properties: VecMap::new(),
            bucket_leader_id: Arc::from(leader.id.as_str()),
            symbols: Vec::new(),
            symbol_instance_pools: SymbolInstancePools::default(),
            sort_key_ranges: Vec::new(),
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
            text_size: leader.layout.text_size.clone(),
            icon_size: leader.layout.icon_size.clone(),
            text_radial_offset: leader.layout.text_radial_offset.clone(),
            text_variable_anchor_offset: leader.layout.text_variable_anchor_offset.clone(),
            layout,
            features: Vec::new(),
            cut: None,
            has_font_text: false,
        };

        // These property values are retained unevaluated; capture the
        // global state so that later evaluations can resolve "global-state"
        // expressions.
        capture(&mut this.text_size, global_state);
        capture(&mut this.icon_size, global_state);
        capture(&mut this.text_radial_offset, global_state);
        capture(&mut this.text_variable_anchor_offset, global_state);

        if leader.filter.reads_camera() {
            this.camera_filter = Some(Box::new(CameraFilter {
                filter: leader.filter.clone(),
                source_layer: Arc::clone(&this.source_layer_name),
                global_state: global_state.cloned(),
            }));
        }

        let layout = Arc::clone(&this.layout);
        let has_text = has_text_field(&layout) && has_text_font(&layout);
        let has_icon = has_icon_image(&layout);

        if !has_text && !has_icon {
            return Ok(this);
        }

        let has_symbol_sort_key = !leader.layout.symbol_sort_key.is_undefined();
        let symbol_z_order = &layout.symbol_z_order;
        this.sort_features_by_key = *symbol_z_order.uniform() != SymbolZOrderType::ViewportY && has_symbol_sort_key;
        let z_order_by_viewport_y = *symbol_z_order.uniform() == SymbolZOrderType::ViewportY
            || (*symbol_z_order.uniform() == SymbolZOrderType::Auto && !this.sort_features_by_key);
        this.sort_features_by_y = z_order_by_viewport_y
            && (text_overlap(&layout) != Overlap::Never
                || icon_overlap(&layout) != Overlap::Never
                || *layout.text_ignore_placement.uniform()
                || *layout.icon_ignore_placement.uniform());
        if *layout.symbol_placement.uniform() == SymbolPlacementType::Point {
            let modes = layout.text_writing_mode.uniform().clone();
            // Remove duplicates and preserve order.
            let mut seen: Vec<TextWritingModeType> = Vec::new();
            let mut placement_modes = Vec::new();
            for placement_mode in modes {
                this.allow_vertical_placement =
                    this.allow_vertical_placement || placement_mode == TextWritingModeType::Vertical;
                if !seen.contains(&placement_mode) {
                    seen.push(placement_mode);
                    placement_modes.push(placement_mode);
                }
            }
            this.placement_modes = placement_modes;
        }

        this.layer_paint_properties = layers_by_id(layers);
        let geometry_layer = cx.source_layer()?;
        let canonical_id = this.canonical_id;
        let world = cx.world();
        let font_faces = cx.font_faces();
        let available_images = cx.available_images();
        let unavailable_images = cx.unavailable_images();
        let text_sizes = |feature: Option<&dyn GeometryTileFeature>| {
            [zoom, zoom + 1.0].map(|z| {
                let context = EvaluationContext::with_zoom_feature(z, feature)
                    .with_canonical_tile_id(Some(&canonical_id))
                    .with_world(Some(world));
                evaluate_size(&this.text_size, &context, SymbolLayoutProperties::default_text_size())
            })
        };
        let uniform_text_sizes =
            this.text_size.as_expression().is_none_or(|e| e.is_feature_constant()).then(|| text_sizes(None));
        let context = cx.filter_context().with_font_faces(font_faces.map(|faces| &**faces));
        let selection = cx.select(&geometry_layer, context);
        let mut glyph_type_tables = GlyphTypeTables::new(font_faces.cloned(), cx.has_glyphs());
        let placement = *layout.symbol_placement.uniform();
        let uncut = geometry_layer.uncut();
        this.cut = uncut.map(|uncut| CutTransform { scale: uncut.scale(), origin: uncut.to_cut([0.0, 0.0]) });
        // A feature that only joins the lines of those in the tile: its own
        // lines don't reach it, so it takes none of its symbols.
        let mut joining = Vec::new();
        let mut add = |mut ft: SymbolFeature, feature: &dyn GeometryTileFeature, joins: bool| {
            ft.text_sizes = uniform_text_sizes.unwrap_or_else(|| text_sizes(Some(feature)));
            if has_text {
                let formatted = layout.text_field.evaluate(
                    &EvaluationContext::with_zoom_feature(zoom, Some(feature))
                        .with_available_images(Some(available_images))
                        .with_unavailable_images(Some(unavailable_images))
                        .with_canonical_tile_id(Some(&canonical_id))
                        .with_world(Some(world))
                        .with_font_faces(font_faces.map(|faces| &**faces)),
                );
                let context = feature_context(zoom, feature, &canonical_id, world);
                let text_transform = layout.text_transform.evaluate(&context);
                let language = layout.text_language.evaluate(&context);
                ft.text_language = (!language.is_empty()).then(|| Arc::from(language));
                let base_font_stack: Cow<'_, [String]> = if layout.text_font.is_constant() {
                    Cow::Borrowed(layout.text_font.uniform())
                } else {
                    Cow::Owned(layout.text_font.evaluate(&context))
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
                    || (*layout.text_rotation_alignment.uniform() != TextRotationAlignmentType::Viewport
                        && *layout.symbol_placement.uniform() != SymbolPlacementType::Point);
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
                            cx.need_image(image.id(), ImageType::Icon);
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
                    let chars: Vec<char> = text.chars().collect();
                    let section_scale = section.font_scale.unwrap_or(1.0);
                    let section_font_stack = section.font_stack.as_deref().unwrap_or(&base_font_stack);
                    let color_scale = color_scale_bucket(feature_text_size * section_scale as f32 * this.pixel_ratio);
                    let glyph_types = glyph_type_tables.get(section_font_stack);
                    let char_types = glyph_types.assign(&chars, upright);
                    let mut sub_string: Vec<char> = Vec::new();
                    let mut sub_string_type = char_types.first().copied().unwrap_or(GlyphFont::FontPBF);

                    let mut add_sub_string =
                        |sub_string: &mut Vec<char>,
                         sub_string_type: GlyphFont,
                         key_section: bool,
                         formatted_text: &mut TaggedString| {
                            if sub_string.is_empty() {
                                return;
                            }
                            if sub_string_type == GlyphFont::FontPBF
                                && let Cow::Owned(shaped) = shape_arabic(sub_string)
                            {
                                *sub_string = shaped;
                            }
                            let mut options = SectionOptions::new(
                                section_scale as f32,
                                section_font_stack.to_vec(),
                                sub_string_type,
                                section.text_color,
                            );
                            options.key_section = key_section;
                            options.vertical_align = section.vertical_align.unwrap_or_default();
                            options.color_scale = color_scale;
                            formatted_text.add_text_section(sub_string, options);
                            if sub_string_type != GlyphFont::FontPBF {
                                *cx.glyphs()
                                    .shapes
                                    .entry(section_font_stack.to_vec())
                                    .or_default()
                                    .entry((sub_string_type, TextOrientation::Horizontal, ft.text_language.clone()))
                                    .or_default()
                                    .entry(sub_string.clone())
                                    .or_default() |= color_scale;
                            }
                        };

                    for (ch, ch_type) in chars.into_iter().zip(char_types) {
                        if ch_type != sub_string_type {
                            add_sub_string(&mut sub_string, sub_string_type, false, &mut formatted_text);
                            sub_string.clear();
                            sub_string_type = ch_type;
                        }

                        sub_string.push(ch);
                    }

                    add_sub_string(&mut sub_string, sub_string_type, true, &mut formatted_text);
                }

                // A label that font faces shape and that may be laid out
                // vertically also shapes its font sections' runs for that
                // layout: the runs that stand upright top to bottom.
                if may_be_vertical
                    && formatted_text.has_font_sections()
                    && formatted_text.allows_vertical_writing_mode()
                {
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
                            *cx.glyphs()
                                .shapes
                                .entry(section.font_stack.clone())
                                .or_default()
                                .entry((section.font, orientation, ft.text_language.clone()))
                                .or_default()
                                .entry(formatted_text.text()[range].to_vec())
                                .or_default() |= section.color_scale;
                        }
                    }
                    ft.vertical_text = Some(Box::new(VerticalText::Upright(upright)));
                }

                let can_verticalize_text = *layout.text_rotation_alignment.uniform()
                    != TextRotationAlignmentType::Viewport
                    && *layout.symbol_placement.uniform() != SymbolPlacementType::Point
                    && formatted_text.allows_vertical_writing_mode();
                let allows_vertical = formatted_text.allows_vertical_writing_mode();

                // Collect the glyphs of each run of characters in one
                // section, looking up the run's font stack once.
                let styled = formatted_text.styled_text();
                let mut start = 0;
                for run in styled.styles.chunk_by(|a, b| a == b) {
                    let chars = &styled.text[start..start + run.len()];
                    start += run.len();
                    let Some(section) = formatted_text.sections()[usize::from(run[0])].options() else {
                        continue;
                    };
                    if section.font == GlyphFont::FontPBF {
                        let verticalize = can_verticalize_text || (this.allow_vertical_placement && allows_vertical);
                        // Glyph PBFs have no glyphs beyond the BMP.
                        cx.glyphs().record_pbf_glyphs(
                            &section.font_stack,
                            section.color_scale,
                            chars.iter().flat_map(|&c| {
                                GlyphID::from_char(c).into_iter().chain(
                                    verticalize
                                        .then(|| i18n::verticalize_punctuation(c).and_then(GlyphID::from_char))
                                        .flatten(),
                                )
                            }),
                        );
                    } else {
                        let dependencies = cx.glyphs().glyphs.get_or_insert_with(&section.font_stack, Default::default);
                        // A face's glyph 0 stands for its font file; the
                        // device's fonts have none to load.
                        if section.font != GlyphFont::SYSTEM {
                            dependencies.insert(GlyphID::with_type(0, section.font), 0);
                        }
                        this.has_font_text = true;
                    }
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
                let icon = layout.icon_image.evaluate(
                    &EvaluationContext::with_zoom_feature(zoom, Some(feature))
                        .with_available_images(Some(available_images))
                        .with_unavailable_images(Some(unavailable_images))
                        .with_canonical_tile_id(Some(&canonical_id))
                        .with_world(Some(world)),
                );
                // An empty icon name means no icon, so it is not an image
                // dependency.
                if !icon.is_empty() {
                    cx.need_image(icon.id(), ImageType::Icon);
                    ft.icon = Some(icon);
                }
            }

            if ft.formatted_text.is_some() || ft.icon.is_some() {
                if this.sort_features_by_key {
                    ft.sort_key =
                        layout.symbol_sort_key.evaluate(&feature_context(zoom, feature, &canonical_id, world));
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
            let geometry = match whole {
                Some(geometry) => geometry.clone(),
                None => feature.geometry()?.into_owned(),
            };
            let mut ft = SymbolFeature::new(feature.feature_type(), geometry);
            ft.index = i;
            ft.in_ancestor_units = whole.is_some();
            add(ft, &feature, false);
        }
        if placement == SymbolPlacementType::Line
            && let Some(uncut) = uncut
        {
            for feature in joinable(uncut, geometry_layer.len(), |i| !geometry_layer.is_feature_edited(i))
                .filter(|feature| selection.evaluates(*feature))
            {
                let geometry = feature.geometries().map_or_else(|_| GeometryCollection::default(), Cow::into_owned);
                let mut ft = SymbolFeature::new(feature.feature_type(), geometry);
                ft.in_ancestor_units = true;
                add(ft, &JoiningLine(feature), true);
            }
        }
        drop(geometry_layer);

        if this.sort_features_by_key {
            sort_by_sort_key(&mut this.features, |f| f.sort_key);
        }

        if placement == SymbolPlacementType::Line {
            merge_joined_lines(&mut this.features, joining);
        }

        Ok(this)
    }
}

impl Layout<Symbol> for SymbolLayout {
    type Bucket = SymbolBucket;

    fn render_passes(layer: &EvaluatedLayer<Symbol>, bucket: &SymbolBucket) -> Passes {
        // A font's own colors remain visible even with transparent text-color.
        if bucket.text_images == TextImages::FixedColor && layer.paint.text_opacity.constant_or(&1.0) > 0.0 {
            layer.render_passes | Passes::only(Pass::Translucent)
        } else {
            layer.render_passes
        }
    }

    /// A symbol layout always waits for its glyphs and images.
    fn needs_resources(_group: &[Arc<EvaluatedLayer<Symbol>>]) -> bool {
        true
    }

    fn new(cx: &mut LayoutCx<'_, Symbol>) -> Result<Self, Error> {
        SymbolLayout::lay_out(cx)
    }

    /// With `resolved`, applies the shaping of the text that font faces
    /// draw and prepares the symbols, and has no bucket without symbols.
    fn build(mut self, cx: &mut BuildCx<'_, Symbol>) -> Result<Option<SymbolBucket>, Error> {
        if self.features.is_empty() {
            return Ok(None);
        }
        let source_layer = cx.source_layer()?;
        if let Some(resolved) = cx.resolved() {
            if self.has_font_text {
                self.finalize_symbols(resolved.shaping());
            }
            self.prepare_symbols(&source_layer, resolved.glyphs(), resolved.icons())?;
            if self.symbols.is_empty() {
                return Ok(None);
            }
        }
        let bucket = self.build_bucket(&source_layer, cx.first_load(), cx.canonical(), cx.world())?;
        Ok(bucket.has_data().then_some(bucket))
    }
}

#[cfg(test)]
mod tests {
    use geo_types::{Geometry, LineString};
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
        let joining: Vec<_> =
            joinable(layer.uncut().unwrap(), layer.len(), |_| true).map(GeometryTileFeature::id).collect();
        assert_eq!(joining, [Identifier::Uint(1)]);
    }

    #[test]
    fn symbol_layout_scopes_pbf_glyph_scales_per_glyph_including_vertical_punctuation() {
        use geo_types::Point;
        use mln_engine::bench::TileLayout;
        use mln_style::Style;
        use mln_style::feature::Value;

        let style_json = serde_json::json!({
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
        let style = Style::from_json(registry.style(), &style_json.to_string()).unwrap();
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
        let scales = &deps.glyphs[&stack];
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

        let style_json = serde_json::json!({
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
        let style = Style::from_json(registry.style(), &style_json.to_string()).unwrap();
        let data = TileData::Features(Arc::new(vec![Feature {
            geometry: Some(Geometry::Point(Point::new(100, 100))),
            properties: Arc::new(PropertyMap::from_iter([("label".to_owned(), Value::String("A".to_owned()))])),
            id: Identifier::Uint(1),
        }]));
        let deps = TileLayout::discover(&registry, &style, "source", |_| true, (9, 0, 0), &data).unwrap();
        let scales = &deps.glyphs[&vec!["Test".to_owned()]];
        assert_eq!(scales[&GlyphID::from_char('A').unwrap()], 8);
    }
}
