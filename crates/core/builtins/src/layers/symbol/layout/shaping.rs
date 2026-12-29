use std::ops::Range;
use std::sync::Arc;

use mln_engine::text::atlas::ImagePositions;
use mln_engine::text::constants::ONE_EM;
use mln_engine::text::glyph::{GlyphFont, GlyphPositions};
use mln_engine::text::shaping::{PositionedIcon, ShapingOptions, anchor_justification, shape_text};
use mln_engine::text::tagged_string::{Section, SectionIndex};
use mln_engine::text::{ShapeResults, ShapedText, TaggedString, TextOrientation, starts_right_to_left};
use mln_engine::tile::TileLayer;
use mln_style::error::Error;
use mln_style::feature::GeometryTileFeature;
use mln_style::layers::symbol_layer_properties::SymbolLayoutProperties;
use mln_style::types::{
    AnchorOffsetPair, SymbolAnchorType, SymbolPlacementType, TextJustifyType, TextRotationAlignmentType,
    TextVariableAnchorType, TextWritingModeType, VariableAnchorOffsetCollection,
};
use mln_style::{StyleValue as _, i18n};
use smallvec::SmallVec;

use super::bucket_writer::BucketWriter;
use super::{SymbolBuildScratch, SymbolLayout, evaluate_size, feature_context};
use crate::layers::symbol::feature::VerticalText;
use crate::layers::symbol::instance::{Justification, ShapedTextOrientations};

// The radial offset is to the edge of the text box. In the horizontal
// direction, the edge of the text box is where glyphs start. But in the
// vertical direction, the glyphs appear to "start" at the baseline. We don't
// actually load baseline data, but we assume an offset of ONE_EM - 17, as
// the shaping does.
const BASELINE_OFFSET: f32 = 7.0;

fn evaluate_radial_offset(anchor: SymbolAnchorType, radial_offset: f32) -> [f32; 2] {
    let mut result = [0.0_f32, 0.0_f32];
    let radial_offset = mln_style::math::fmaxf(radial_offset, 0.0); // Ignore negative offset.
    // Solve for r where r^2 + r^2 = radial_offset^2.
    let hypotenuse = radial_offset / std::f32::consts::SQRT_2;

    match anchor {
        SymbolAnchorType::TopRight | SymbolAnchorType::TopLeft => result[1] = hypotenuse - BASELINE_OFFSET,
        SymbolAnchorType::BottomRight | SymbolAnchorType::BottomLeft => result[1] = -hypotenuse + BASELINE_OFFSET,
        SymbolAnchorType::Bottom => result[1] = -radial_offset + BASELINE_OFFSET,
        SymbolAnchorType::Top => result[1] = radial_offset - BASELINE_OFFSET,
        _ => {}
    }

    match anchor {
        SymbolAnchorType::TopRight | SymbolAnchorType::BottomRight => result[0] = -hypotenuse,
        SymbolAnchorType::TopLeft | SymbolAnchorType::BottomLeft => result[0] = hypotenuse,
        SymbolAnchorType::Left => result[0] = radial_offset,
        SymbolAnchorType::Right => result[0] = -radial_offset,
        _ => {}
    }

    result
}

fn evaluate_variable_offset(anchor: SymbolAnchorType, offset: Option<[f32; 2]>, radial_offset: f32) -> [f32; 2] {
    let Some(mut offset) = offset else {
        return evaluate_radial_offset(anchor, radial_offset);
    };
    let mut result = [0.0_f32, 0.0_f32];
    offset[0] = offset[0].abs();
    offset[1] = offset[1].abs();

    match anchor {
        SymbolAnchorType::TopRight | SymbolAnchorType::TopLeft | SymbolAnchorType::Top => {
            result[1] = offset[1] - BASELINE_OFFSET;
        }
        SymbolAnchorType::BottomRight | SymbolAnchorType::BottomLeft | SymbolAnchorType::Bottom => {
            result[1] = -offset[1] + BASELINE_OFFSET;
        }
        SymbolAnchorType::Center | SymbolAnchorType::Left | SymbolAnchorType::Right => {}
    }

    match anchor {
        SymbolAnchorType::TopRight | SymbolAnchorType::BottomRight | SymbolAnchorType::Right => {
            result[0] = -offset[0];
        }
        SymbolAnchorType::TopLeft | SymbolAnchorType::BottomLeft | SymbolAnchorType::Left => {
            result[0] = offset[0];
        }
        SymbolAnchorType::Center | SymbolAnchorType::Top | SymbolAnchorType::Bottom => {}
    }

    result
}

/// What `prepare_symbols` made of a feature: its text shaped and its icon
/// placed in the image atlas.
pub(super) struct ShapedFeature {
    pub(super) text: ShapedTextOrientations,
    pub(super) icon: Option<PositionedIcon>,
    pub(super) text_offset: [f32; 2],
    pub(super) icon_offset: [f32; 2],
    pub(super) variable_anchors: Option<VariableAnchorOffsetCollection>,
    /// `text-size` and `icon-size` a zoom level up, which size the symbols'
    /// collision boxes.
    pub(super) text_size: f32,
    pub(super) icon_size: f32,
}

impl SymbolLayout {
    /// The feature's variable anchors and offsets, from either
    /// `text-variable-anchor` or `text-variable-anchor-offset`, with the
    /// offsets converted from ems to pixels.
    fn text_variable_anchor_offset(&self, feature: &dyn GeometryTileFeature) -> Option<VariableAnchorOffsetCollection> {
        let zoom = self.zoom;
        let (canonical, world) = (&self.canonical_id, &self.world);
        // If style specifies text-variable-anchor-offset, just return it
        if !self.text_variable_anchor_offset.is_undefined() {
            let variable_anchor_offset =
                self.layout.text_variable_anchor_offset.evaluate(&feature_context(zoom, feature, canonical, world));
            if variable_anchor_offset.is_empty() {
                return None;
            }
            let mut anchor_offsets = Vec::with_capacity(variable_anchor_offset.len());
            // Convert offsets from EM to PX, and apply baseline shift
            for anchor_offset in &variable_anchor_offset {
                let mut variable_text_offset = [anchor_offset.offset[0] * ONE_EM, anchor_offset.offset[1] * ONE_EM];
                match anchor_offset.anchor_type {
                    SymbolAnchorType::TopRight | SymbolAnchorType::TopLeft | SymbolAnchorType::Top => {
                        variable_text_offset[1] -= BASELINE_OFFSET;
                    }
                    SymbolAnchorType::BottomRight | SymbolAnchorType::BottomLeft | SymbolAnchorType::Bottom => {
                        variable_text_offset[1] += BASELINE_OFFSET;
                    }
                    SymbolAnchorType::Center | SymbolAnchorType::Left | SymbolAnchorType::Right => {}
                }
                anchor_offsets
                    .push(AnchorOffsetPair { anchor_type: anchor_offset.anchor_type, offset: variable_text_offset });
            }
            return Some(VariableAnchorOffsetCollection::new(anchor_offsets));
        }

        let variable_text_anchor: Vec<TextVariableAnchorType> =
            self.layout.text_variable_anchor.evaluate(&feature_context(zoom, feature, canonical, world));
        if variable_text_anchor.is_empty() {
            return None;
        }
        let (variable_text_offset, radial_offset) = if self.text_radial_offset.is_undefined() {
            let text_offset = self.layout.text_offset.evaluate(&feature_context(zoom, feature, canonical, world));
            (Some([text_offset[0] * ONE_EM, text_offset[1] * ONE_EM]), 0.0)
        } else {
            let radial_offset =
                self.layout.text_radial_offset.evaluate(&feature_context(zoom, feature, canonical, world));
            (None, radial_offset * ONE_EM)
        };

        let anchor_offset_pairs = variable_text_anchor
            .into_iter()
            .map(|anchor| AnchorOffsetPair {
                anchor_type: anchor,
                offset: evaluate_variable_offset(anchor, variable_text_offset, radial_offset),
            })
            .collect();
        Some(VariableAnchorOffsetCollection::new(anchor_offset_pairs))
    }

    /// Applies the shaping of the text that font files draw,
    /// before `prepare_symbols`: to each label, and to its vertical layout
    /// where it has one.
    pub(super) fn finalize_symbols(&mut self, results: &ShapeResults) {
        let unshaped = Arc::new(ShapedText::default());
        for feature in &mut self.features {
            if feature.geometry().is_some_and(|g| g.is_empty()) {
                continue;
            }

            let Some(formatted_text) = &feature.formatted_text else {
                continue;
            };
            if !formatted_text.has_font_sections() || formatted_text.is_shaped() {
                continue;
            }

            let horizontal =
                section_runs(formatted_text).map(|(range, section)| (range, section, TextOrientation::Horizontal));
            let language = feature.text_language.as_ref();
            let shaped = with_shaping(formatted_text, horizontal, language, results, &unshaped);
            if let Some(vertical_text) = feature.vertical_text.as_deref_mut()
                && let VerticalText::Upright(upright) = vertical_text
            {
                let runs = vertical_runs(formatted_text, upright);
                *vertical_text = VerticalText::Shaped(with_shaping(formatted_text, runs, language, results, &unshaped));
            }
            feature.formatted_text = Some(shaped);
        }

        self.has_font_text = false;
    }

    /// Prepares the symbols once their glyphs and images are available and
    /// streams them directly into `writer`, reusing `scratch` across features.
    pub(super) fn prepare_symbols(
        &mut self,
        source_layer: &TileLayer<'_>,
        glyphs: &GlyphPositions,
        icons: &ImagePositions,
        writer: &mut BucketWriter<'_>,
        scratch: &mut SymbolBuildScratch,
    ) -> Result<(), Error> {
        let layout = Arc::clone(&self.layout);
        let zoom = self.zoom;
        let canonical = self.canonical_id;
        let world = self.world.clone();
        let is_point_placement = *layout.symbol_placement.uniform() == SymbolPlacementType::Point;
        let text_along_line =
            *layout.text_rotation_alignment.uniform() != TextRotationAlignmentType::Viewport && !is_point_placement;

        let mut features = std::mem::take(&mut self.features);
        for layout_feature in &mut features {
            if layout_feature.geometry().is_some_and(|g| g.is_empty()) {
                continue;
            }
            let feature = source_layer.feature(layout_feature.index)?;

            let mut shaped_text_orientations = ShapedTextOrientations::default();
            let mut shaped_icon: Option<PositionedIcon> = None;
            let mut text_offset = [0.0_f32, 0.0_f32];
            let mut icon_offset = [0.0_f32, 0.0_f32];
            let mut variable_anchors = None;
            let [bucket_size, layout_size] = layout_feature.text_sizes;
            let layout_icon_size = evaluate_size(
                &self.icon_size,
                &feature_context(zoom + 1.0, &feature, &canonical, &world),
                SymbolLayoutProperties::default_icon_size(),
            );
            let shaping_text_size = if layout_size > 0.0 { layout_size } else { bucket_size };
            let shaping_bucket_text_size = if bucket_size > 0.0 { bucket_size } else { shaping_text_size };

            if let Some(text) = layout_feature.formatted_text.as_ref()
                && shaping_text_size > 0.0
            {
                let line_height = *layout.text_line_height.uniform() * ONE_EM;
                let spacing = if i18n::allows_letter_spacing(text.logical_text()) {
                    layout.text_letter_spacing.evaluate(&feature_context(zoom, &feature, &canonical, &world)) * ONE_EM
                } else {
                    0.0
                };
                let max_width = if is_point_placement {
                    layout.text_max_width.evaluate(&feature_context(zoom, &feature, &canonical, &world)) * ONE_EM
                } else {
                    // A label along a line stays on one line.
                    f32::INFINITY
                };

                variable_anchors = self.text_variable_anchor_offset(&feature);
                let text_anchor = layout.text_anchor.evaluate(&feature_context(zoom, &feature, &canonical, &world));
                if variable_anchors.as_ref().is_none_or(VariableAnchorOffsetCollection::is_empty) {
                    // Layers with variable anchors use the
                    // `text-radial-offset` property and the [x, y] offset
                    // vector is calculated at placement time instead of
                    // layout time
                    let radial_offset =
                        layout.text_radial_offset.evaluate(&feature_context(zoom, &feature, &canonical, &world));
                    if radial_offset > 0.0 {
                        // The style spec says don't use `text-offset` and
                        // `text-radial-offset` together but doesn't actually
                        // specify what happens if you use both. We go with
                        // the radial offset.
                        text_offset = evaluate_radial_offset(text_anchor, radial_offset * ONE_EM);
                    } else {
                        let offset = layout.text_offset.evaluate(&feature_context(zoom, &feature, &canonical, &world));
                        text_offset = [offset[0] * ONE_EM, offset[1] * ONE_EM];
                    }
                }
                let mut text_justify = if text_along_line {
                    TextJustifyType::Center
                } else {
                    layout.text_justify.evaluate(&feature_context(zoom, &feature, &canonical, &world))
                };

                let allow_vertical_placement = self.allow_vertical_placement;
                let apply_shaping = |formatted_text: &TaggedString,
                                     writing_mode: TextWritingModeType,
                                     anchor: SymbolAnchorType,
                                     justify: TextJustifyType,
                                     offset: &[f32; 2]| {
                    let options = ShapingOptions {
                        max_width,
                        line_height,
                        anchor,
                        justify,
                        spacing,
                        offset: *offset,
                        writing_mode,
                        allow_vertical_placement,
                        text_size: shaping_text_size,
                        text_size_at_bucket_zoom: shaping_bucket_text_size,
                    };
                    shape_text(formatted_text, &options, glyphs, icons)
                };

                let Some(formatted_text) = layout_feature.formatted_text.as_mut() else {
                    continue;
                };

                // If this layer uses text-variable-anchor, generate shapings
                // for all justification possibilities.
                if !text_along_line
                    && let Some(variable_anchor_offsets) = variable_anchors.as_ref().filter(|v| !v.is_empty())
                {
                    let mut justifications: SmallVec<[TextJustifyType; 9]> = SmallVec::new();
                    if text_justify == TextJustifyType::Auto {
                        for anchor_offset in variable_anchor_offsets {
                            justifications.push(anchor_justification(anchor_offset.anchor_type));
                        }
                    } else {
                        justifications.push(text_justify);
                    }
                    for justification in justifications.into_iter().filter_map(Justification::of) {
                        if !shaped_text_orientations.get(justification).is_empty() {
                            continue;
                        }
                        // If using text-variable-anchor for the layer, we use
                        // a center anchor for all shapings and apply the
                        // offsets for the anchor in the placement step.
                        let shaping = apply_shaping(
                            formatted_text,
                            TextWritingModeType::Horizontal,
                            SymbolAnchorType::Center,
                            justification.into(),
                            &text_offset,
                        );
                        let is_single_line = !shaping.is_empty() && shaping.lines.len() == 1;
                        *shaped_text_orientations.get_mut(justification) = shaping;
                        if is_single_line {
                            shaped_text_orientations.single_line = true;
                            break;
                        }
                    }
                } else {
                    if text_justify == TextJustifyType::Auto {
                        text_justify = anchor_justification(text_anchor);
                    }

                    // Horizontal point or line label.
                    *shaped_text_orientations.get_mut(Justification::Right) = apply_shaping(
                        formatted_text,
                        TextWritingModeType::Horizontal,
                        text_anchor,
                        text_justify,
                        &text_offset,
                    );

                    // Verticalized line label.
                    if text_along_line && formatted_text.allows_vertical_writing_mode() {
                        let vertical_text = match layout_feature.vertical_text.as_deref_mut() {
                            Some(VerticalText::Shaped(vertical_text)) => vertical_text,
                            _ => formatted_text,
                        };
                        vertical_text.verticalize_punctuation();
                        shaped_text_orientations.vertical = apply_shaping(
                            vertical_text,
                            TextWritingModeType::Vertical,
                            text_anchor,
                            text_justify,
                            &text_offset,
                        );
                    }
                }

                // Vertical point label shaping where the layer allows vertical
                // placement. Vertical POI label placement targets vertical
                // scripts, so Left justification is used.
                if allow_vertical_placement && formatted_text.allows_vertical_writing_mode() {
                    let vertical_text = match layout_feature.vertical_text.as_deref_mut() {
                        Some(VerticalText::Shaped(vertical_text)) => vertical_text,
                        _ => formatted_text,
                    };
                    vertical_text.verticalize_punctuation();
                    shaped_text_orientations.vertical = apply_shaping(
                        vertical_text,
                        TextWritingModeType::Vertical,
                        text_anchor,
                        TextJustifyType::Left,
                        &text_offset,
                    );
                }
            }

            if let Some(icon) = &layout_feature.icon
                && let Some(image) = icons.get(icon.id())
            {
                let context = feature_context(zoom, &feature, &canonical, &world);
                icon_offset = layout.icon_offset.evaluate(&context);
                shaped_icon = Some(PositionedIcon::new(image, icon_offset, layout.icon_anchor.evaluate(&context)));
                if image.pixel_ratio != self.pixel_ratio || layout.icon_rotate.constant_or(&1.0) != 0.0 {
                    self.icons_need_linear = true;
                }
            }

            let text = shaped_text_orientations.any_horizontal();
            self.text_images = self.text_images.max(shaped_text_orientations.vertical.images);
            if let Some(text) = text {
                self.text_images = self.text_images.max(text.images);
            }
            if text.is_some() || !shaped_text_orientations.vertical.is_empty() || shaped_icon.is_some() {
                let shaped = ShapedFeature {
                    text: shaped_text_orientations,
                    icon: shaped_icon,
                    text_offset,
                    icon_offset,
                    variable_anchors,
                    text_size: shaping_text_size,
                    icon_size: layout_icon_size,
                };
                self.add_feature(layout_feature, &feature, shaped, icons, writer, scratch)?;
            }
        }
        self.features = features;

        self.compare_text.clear();
        Ok(())
    }
}

/// The runs of `text` in one section each, by character range.
fn section_runs(text: &TaggedString) -> impl Iterator<Item = (Range<usize>, SectionIndex)> + '_ {
    let styles = &text.styled_text().styles;
    let mut start = 0;
    styles.chunk_by(|a, b| a == b).map(move |run| {
        let range = start..start + run.len();
        start = range.end;
        (range, run[0])
    })
}

/// The runs of `text`, before font faces or device fonts shape it, laid out
/// vertically: its sections, with shaped sections split where `upright`, which
/// says which characters stand upright, changes.
pub(super) fn vertical_runs(
    text: &TaggedString,
    upright: &[bool],
) -> Vec<(Range<usize>, SectionIndex, TextOrientation)> {
    let mut runs: Vec<(Range<usize>, SectionIndex, TextOrientation)> = Vec::new();
    for (range, section_index) in section_runs(text) {
        let splits = text.sections()[usize::from(section_index)]
            .options()
            .is_some_and(|options| options.font != GlyphFont::FontPBF);
        for i in range {
            let orientation = if splits && upright.get(i).copied().unwrap_or(false) {
                TextOrientation::Upright
            } else {
                TextOrientation::Horizontal
            };
            match runs.last_mut() {
                Some((run, index, run_orientation))
                    if *index == section_index && *run_orientation == orientation && run.end == i =>
                {
                    run.end = i + 1;
                }
                _ => runs.push((i..i + 1, section_index, orientation)),
            }
        }
    }
    runs
}

/// `text` with its font sections' runs replaced by their shaping in
/// `results`: each of `runs`, a range of characters of one section, shaped
/// in its orientation. A run that `results` lacks takes `unshaped`.
fn with_shaping(
    text: &TaggedString,
    runs: impl IntoIterator<Item = (Range<usize>, SectionIndex, TextOrientation)>,
    language: Option<&Arc<str>>,
    results: &ShapeResults,
    unshaped: &Arc<ShapedText>,
) -> TaggedString {
    let mut shaped_string = TaggedString::default();
    for (range, section_index, orientation) in runs {
        let sub_string = &text.text()[range.clone()];
        let section = match &text.sections()[usize::from(section_index)] {
            Section::Image { id, vertical_align } => {
                shaped_string.add_image_section(id, *vertical_align);
                continue;
            }
            Section::Text(section) | Section::Shaped { options: section, .. } => section,
        };
        if section.font == GlyphFont::FontPBF {
            shaped_string.add_text_section(sub_string, section.clone());
        } else {
            let shaped = results
                .get(&section.font_stack)
                .and_then(|types| types.get(&(section.font, orientation, language.cloned())))
                .and_then(|strings| strings.get(sub_string))
                .unwrap_or(unshaped);
            match orientation {
                TextOrientation::Horizontal => {
                    shaped_string.add_shaped_section(shaped, starts_right_to_left(sub_string), range, section.clone());
                }
                TextOrientation::Upright => shaped_string.add_upright_section(shaped, range, section.clone()),
            }
        }
    }
    shaped_string.set_unshaped_text(text.text().to_vec());
    shaped_string
}

#[cfg(test)]
mod tests {
    use mln_engine::text::shaping::upright_characters;
    use mln_engine::text::tagged_string::SectionOptions;

    use super::*;

    #[test]
    fn vertical_runs_keeps_system_shaped_upright_clusters_upright() {
        let mut text = TaggedString::default();
        let pbf = SectionOptions::new(1.0, vec!["Open Sans".to_owned()], GlyphFont::FontPBF, None);
        let system = SectionOptions::new(1.0, vec!["Open Sans".to_owned()], GlyphFont::SYSTEM, None);
        text.add_text_section(&['東', '京'], pbf.clone());
        text.add_text_section(&['か', '\u{3099}'], system.clone());
        text.add_text_section(&['a'], pbf);
        text.add_text_section(&['क', '\u{093F}'], system.clone());
        text.add_text_section(&['e', '\u{0301}'], system);

        let line_upright = upright_characters(text.text(), false, |_| true);
        assert_eq!(
            vertical_runs(&text, &line_upright),
            vec![
                (0..2, 0, TextOrientation::Horizontal),
                (2..4, 1, TextOrientation::Upright),
                (4..5, 2, TextOrientation::Horizontal),
                (5..7, 3, TextOrientation::Horizontal),
                (7..9, 4, TextOrientation::Horizontal),
            ]
        );
        let poi_upright = upright_characters(text.text(), true, |_| true);
        assert_eq!(
            vertical_runs(&text, &poi_upright),
            vec![
                (0..2, 0, TextOrientation::Horizontal),
                (2..4, 1, TextOrientation::Upright),
                (4..5, 2, TextOrientation::Horizontal),
                (5..7, 3, TextOrientation::Horizontal),
                (7..9, 4, TextOrientation::Upright),
            ]
        );
    }
}
