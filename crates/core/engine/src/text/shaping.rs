//! Label shaping: breaking a label into lines, placing each line's glyphs
//! and inline images, and aligning the lines on the label's anchor.
//!
//! Positions are in pixels at a font size of `ONE_EM`, with y down.

use std::cell::Cell;
use std::ops::Range;
use std::sync::Arc;

use glam::Vec2;
use mln_style::i18n;
use mln_style::image::TextFit;
use mln_style::padding::Padding;
use mln_style::types::{IconTextFitType, SymbolAnchorType, TextJustifyType, TextWritingModeType, VerticalAlign};

use crate::text::atlas::{ImagePosition, ImagePositions};
use crate::text::constants::ONE_EM;
use crate::text::glyph::{
    Bounds, Glyph, GlyphFont, GlyphID, GlyphLayout, GlyphPaint, GlyphPositions, PositionedContent, PositionedGlyph,
    PositionedLine, Shaping, StackGlyphs, TextImages, pbf_code,
};
use crate::text::line_breaks::{LineBreakScratch, determine_breaks, determine_line_breaks, is_mandatory_break};
use crate::text::shaper::{ShapeDirection, ShapedGlyph, ShapedText};
use crate::text::tagged_string::{SHAPED_GLYPH, Section, SectionIndex, TaggedString};
use crate::text::{arabic, bidi};

/// How [`shape_text`] lays out a label.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShapingOptions {
    /// The width that lines break at where they can: 0 breaks at every
    /// opportunity, and infinity keeps the text on one line but where a
    /// line must break.
    pub max_width: f32,
    /// The distance between lines of `ONE_EM` glyphs.
    pub line_height: f32,
    /// The point of the text that sits on the anchor.
    pub anchor: SymbolAnchorType,
    /// Which side lines align on; `Auto` centers them.
    pub justify: TextJustifyType,
    /// The space after each glyph that advances the pen.
    pub spacing: f32,
    /// How far the text's bounds move from the anchor.
    pub offset: [f32; 2],
    pub writing_mode: TextWritingModeType,
    /// Whether the layer places labels vertically (`text-writing-mode`). In
    /// vertical text, every glyph but whitespace and complex scripts then
    /// stands upright; otherwise, as in a line label along a vertical line,
    /// only the characters that stay upright in vertical writing do, with
    /// runs of digits and short uppercase codes.
    pub allow_vertical_placement: bool,
    /// The text size that line breaking measures inline images at.
    pub text_size: f32,
    /// The text size that inline images scale against, at the bucket's zoom.
    pub text_size_at_bucket_zoom: f32,
}

/// Where `anchor` sits on a box: the fraction of the box's width left of the
/// anchor, and of its height above it.
#[must_use]
pub fn anchor_alignment(anchor: SymbolAnchorType) -> Vec2 {
    use SymbolAnchorType as A;
    let x = match anchor {
        A::Left | A::TopLeft | A::BottomLeft => 0.0,
        A::Right | A::TopRight | A::BottomRight => 1.0,
        A::Center | A::Top | A::Bottom => 0.5,
    };
    let y = match anchor {
        A::Top | A::TopLeft | A::TopRight => 0.0,
        A::Bottom | A::BottomLeft | A::BottomRight => 1.0,
        A::Center | A::Left | A::Right => 0.5,
    };
    Vec2::new(x, y)
}

/// The justification that aligns lines on the side of the text that
/// `anchor` is on.
#[must_use]
pub fn anchor_justification(anchor: SymbolAnchorType) -> TextJustifyType {
    use SymbolAnchorType as A;
    match anchor {
        A::Right | A::TopRight | A::BottomRight => TextJustifyType::Right,
        A::Left | A::TopLeft | A::BottomLeft => TextJustifyType::Left,
        A::Center | A::Top | A::Bottom => TextJustifyType::Center,
    }
}

/// The fraction of a line's width that `justify` moves it left by.
fn justify_factor(justify: TextJustifyType) -> f32 {
    match justify {
        TextJustifyType::Left => 0.0,
        TextJustifyType::Right => 1.0,
        TextJustifyType::Center | TextJustifyType::Auto => 0.5,
    }
}

/// An icon placed around its anchor.
#[derive(Clone, Debug, PartialEq)]
pub struct PositionedIcon {
    pub image: ImagePosition,
    pub bounds: Bounds,
    /// How far the drawn image reaches past `bounds` on each side, for
    /// collisions: the insets of the image's content box once the icon is
    /// fitted to its text, whose content then fills `bounds`, and none
    /// otherwise, when `bounds` holds the whole image.
    pub collision_padding: Padding,
}

impl PositionedIcon {
    /// `image` offset by `offset`, with `anchor` on the anchor.
    #[must_use]
    pub fn new(image: &ImagePosition, offset: [f32; 2], anchor: SymbolAnchorType) -> Self {
        let size = Vec2::from(image.display_size());
        let top_left = Vec2::from(offset) - size * anchor_alignment(anchor);
        let bounds =
            Bounds { left: top_left.x, top: top_left.y, right: top_left.x + size.x, bottom: top_left.y + size.y };

        PositionedIcon { image: image.clone(), bounds, collision_padding: Padding::default() }
    }

    /// Fits the icon to `text` (`icon-text-fit`), drawn at `font_scale`:
    /// stretched to the text's size plus `padding` (top, right, bottom,
    /// left) in the dimensions `fit` names, and centered on the text in the
    /// others, then offset by `offset`. It ignores `icon-anchor`.
    ///
    /// The bounds are in units that `icon_size` scales, like `offset`, so
    /// that the icon drawn at `icon_size` fits the text and its padding in
    /// pixels.
    pub fn fit_to_text(
        &mut self,
        text: &Shaping,
        fit: IconTextFitType,
        padding: [f32; 4],
        offset: [f32; 2],
        font_scale: f32,
        icon_size: f32,
    ) {
        debug_assert_ne!(fit, IconTextFitType::None);
        debug_assert!(!text.is_empty());
        let [width, height] = self.image.display_size();
        // An icon of no size isn't drawn.
        let pixel_scale = if icon_size > 0.0 { icon_size.recip() } else { 1.0 };
        let [top_padding, right_padding, bottom_padding, left_padding] = padding.map(|p| p * pixel_scale);
        let text_bounds = text.bounds;
        let text_scale = font_scale * pixel_scale;

        let (text_left, text_right) = (text_bounds.left * text_scale, text_bounds.right * text_scale);
        if matches!(fit, IconTextFitType::Width | IconTextFitType::Both) {
            self.bounds.left = offset[0] + text_left - left_padding;
            self.bounds.right = offset[0] + text_right + right_padding;
        } else {
            self.bounds.left = offset[0] + (text_left + text_right - width) / 2.0;
            self.bounds.right = self.bounds.left + width;
        }

        let (text_top, text_bottom) = (text_bounds.top * text_scale, text_bounds.bottom * text_scale);
        if matches!(fit, IconTextFitType::Height | IconTextFitType::Both) {
            self.bounds.top = offset[1] + text_top - top_padding;
            self.bounds.bottom = offset[1] + text_bottom + bottom_padding;
        } else {
            self.bounds.top = offset[1] + (text_top + text_bottom - height) / 2.0;
            self.bounds.bottom = self.bounds.top + height;
        }

        self.collision_padding = self.image.content.map_or_else(Padding::default, |content| {
            let pixel_ratio = self.image.pixel_ratio;
            Padding {
                top: content.top / pixel_ratio,
                right: width - content.right / pixel_ratio,
                bottom: height - content.bottom / pixel_ratio,
                left: content.left / pixel_ratio,
            }
        });
    }

    /// The bounds of an icon fitted to its text, widened or heightened to
    /// keep its content's aspect ratio where the image's `textFitWidth` or
    /// `textFitHeight` asks for it. Other icons keep their bounds.
    #[must_use]
    pub fn text_fit_bounds(&self) -> Bounds {
        let mut bounds = self.bounds;
        let Some(content) = self.image.content else {
            return bounds;
        };
        if self.image.text_fit_width.is_none() && self.image.text_fit_height.is_none() {
            return bounds;
        }
        // The style spec's default for both.
        let fit_width = self.image.text_fit_width.unwrap_or(TextFit::StretchOrShrink);
        let fit_height = self.image.text_fit_height.unwrap_or(TextFit::StretchOrShrink);
        let (width, height) = (bounds.width(), bounds.height());
        let content_aspect_ratio = (content.right - content.left) / (content.bottom - content.top);

        if fit_height == TextFit::Proportional {
            if fit_width == TextFit::Proportional
                || (fit_width == TextFit::StretchOnly && width / height < content_aspect_ratio)
            {
                let new_width = (height * content_aspect_ratio).ceil();
                bounds.left *= new_width / width;
                bounds.right = bounds.left + new_width;
            }
        } else if fit_width == TextFit::Proportional
            && fit_height == TextFit::StretchOnly
            && content_aspect_ratio != 0.0
            && width / height > content_aspect_ratio
        {
            let new_height = (width / content_aspect_ratio).ceil();
            bounds.top *= new_height / height;
            bounds.bottom = bounds.top + new_height;
        }
        // Where neither is proportional, the icon already fits the content.
        bounds
    }
}

/// A line of a label, or the whole label: its characters and their
/// sections.
#[derive(Clone, Copy)]
struct Line<'a> {
    text: &'a [char],
    styles: &'a [SectionIndex],
    sections: &'a [Section],
}

/// A character of a [`Line`].
struct LineChar<'a> {
    c: char,
    section_index: usize,
    section: &'a Section,
    positions: StackGlyphs<'a>,
    /// The glyph that draws it: its glyph PBF glyph, or its glyph of a
    /// section that a font face shaped. `None` for an image, a character
    /// beyond the BMP, or past the glyphs of its shaping.
    glyph: Option<GlyphID>,
    /// The shaped glyph metadata when drawn from a font face.
    shaped: Option<ShapedGlyph>,
    /// The next shaped glyph in the same shaped section on this line, if any.
    next_shaped: Option<ShapedGlyph>,
}

/// Whether two visually adjacent shaped glyphs `(left, right)` in `logical`
/// stay joined as one unit on a curved road (same cluster, or cursively joined
/// Arabic letters in RTL).
fn clusters_join_in_visual_order(
    logical: &[char],
    direction: ShapeDirection,
    left: ShapedGlyph,
    right: ShapedGlyph,
) -> bool {
    if left.cluster == right.cluster {
        return true;
    }
    let (l, r) = (usize::from(left.cluster), usize::from(right.cluster));
    if direction != ShapeDirection::RightToLeft || r >= l || logical.is_empty() {
        return false;
    }
    // In RTL visual order, `right` precedes `left` logically (`r < l`).
    let prev_base = logical
        .get(r..l.min(logical.len()))
        .and_then(|slice| slice.iter().rev().copied().find(|&c| !arabic::is_joining_transparent(c)));
    let next_base =
        logical.get(l..).and_then(|slice| slice.iter().copied().find(|&c| !arabic::is_joining_transparent(c)));
    prev_base.zip(next_base).is_some_and(|(prev, next)| arabic::joins_logical_pair(prev, next))
}

/// `" \t\n\v\f\r"`, which lines don't start or end with.
fn is_trim_whitespace(c: char) -> bool {
    matches!(c, ' ' | '\t' | '\n' | '\u{0B}' | '\u{0C}' | '\r')
}

impl<'a> Line<'a> {
    fn new(text: &'a [char], styles: &'a [SectionIndex], sections: &'a [Section]) -> Self {
        Line { text, styles, sections }
    }

    fn len(&self) -> usize {
        self.text.len()
    }

    fn is_empty(&self) -> bool {
        self.text.is_empty()
    }

    fn style(&self, index: usize) -> SectionIndex {
        self.styles.get(index).copied().unwrap_or(0)
    }

    fn section(&self, index: usize) -> &'a Section {
        &self.sections[usize::from(self.style(index))]
    }

    fn slice(self, range: Range<usize>) -> Self {
        let styles = if self.styles.is_empty() { &[][..] } else { &self.styles[range.clone()] };
        Line { text: &self.text[range], styles, sections: self.sections }
    }

    /// The line without leading and trailing whitespace, but for that of
    /// sections drawn from font files.
    fn trimmed(self) -> Self {
        let keep = |i: usize| !is_trim_whitespace(self.text[i]) || self.section(i).is_font_text();
        let Some(start) = (0..self.len()).find(|&i| keep(i)) else {
            return self.slice(0..0);
        };
        let end = (start..self.len()).rfind(|&i| keep(i)).map_or(start, |i| i + 1);
        self.slice(start..end)
    }

    fn chars(self, glyphs: &'a GlyphPositions) -> impl Iterator<Item = LineChar<'a>> {
        // A shaped section's glyphs are contiguous, from its `glyph_range.start`.
        let mut section_start = 0;
        let mut positions = StackGlyphs::default();
        (0..self.len()).map(move |i| {
            let style = self.style(i);
            let section_index = usize::from(style);
            let section = &self.sections[section_index];
            if i == 0 || self.style(i - 1) != style {
                section_start = i;
                positions = section.options().map_or_default(|opts| glyphs.for_stack(opts.font_stack_hash));
            }
            let c = self.text[i];
            let (glyph, shaped, next_shaped) = match section {
                Section::Shaped { shaped, glyph_range, .. } => {
                    let start = glyph_range.start as usize;
                    let end = glyph_range.end as usize;
                    let offset = start + (i - section_start);
                    let cur = (offset < end).then(|| shaped.glyphs.get(offset).copied()).flatten();
                    let next = (i + 1 < self.len() && self.style(i + 1) == style && offset + 1 < end)
                        .then(|| shaped.glyphs.get(offset + 1).copied())
                        .flatten();
                    (cur.map(|g| g.id), cur, next)
                }
                Section::Text(_) => (GlyphID::from_char(c), None, None),
                Section::Image { .. } => (None, None, None),
            };
            LineChar { c, section_index, section, positions, glyph, shaped, next_shaped }
        })
    }
}

/// How far each character of `text` moves the pen: a shaped glyph by its
/// shaping, a glyph PBF glyph or an image by its size, with `spacing` added
/// once per cluster rather than inside a cluster.
pub(crate) fn glyph_advances<'a>(
    text: &'a TaggedString,
    spacing: f32,
    glyphs: &'a GlyphPositions,
    images: &'a ImagePositions,
    text_size: f32,
) -> impl Iterator<Item = f32> + 'a {
    let mut cluster_advance = 0.0_f32;
    let styles = if text.sections().len() <= 1 { &[][..] } else { &text.styled_text().styles[..] };
    Line::new(text.text(), styles, text.sections()).chars(glyphs).map(move |c| match c.section {
        Section::Shaped { options, .. } => {
            let Some(shaped) = c.shaped else {
                cluster_advance = 0.0;
                return 0.0;
            };
            let advance = shaped.adjust.advance;
            cluster_advance += advance;
            if c.next_shaped.is_some_and(|next| shaped.cluster == next.cluster) {
                advance * options.scale
            } else {
                let total = cluster_advance;
                cluster_advance = 0.0;
                if total > 0.01 { advance * options.scale + spacing } else { advance * options.scale }
            }
        }
        Section::Text(options) => {
            cluster_advance = 0.0;
            match c.glyph.and_then(|glyph| c.positions.lookup(glyph, options.color_scale)) {
                Some(glyph) => glyph.metrics.advance as f32 * options.scale + spacing,
                None => 0.0,
            }
        }
        Section::Image { id, .. } => {
            cluster_advance = 0.0;
            images.get(id).map_or(0.0, |image| image.display_size()[0] * ONE_EM / text_size + spacing)
        }
    })
}

/// The room a line's content takes across the line: its largest glyph or
/// image.
struct LineContentSize {
    /// The largest section scale on the line.
    max_scale: f32,
    /// The height of a horizontal line.
    horizontal_height: f32,
    /// The width of a vertical line.
    vertical_width: f32,
}

impl LineContentSize {
    fn new(line: Line<'_>, images: &ImagePositions, text_size: f32) -> Self {
        let mut max_scale = 0.0_f32;
        let image_scale = ONE_EM / text_size;
        let (mut max_width, mut max_height) = (0.0_f32, 0.0_f32);
        let mut visit = |section: &Section| {
            max_scale = max_scale.max(section.scale());
            if let Section::Image { id, .. } = section
                && let Some(image) = images.get(id)
            {
                let [width, height] = image.display_size();
                max_width = max_width.max(width);
                max_height = max_height.max(height);
            }
        };
        if line.styles.is_empty() {
            if !line.text.is_empty()
                && let Some(section) = line.sections.first()
            {
                visit(section);
            }
        } else {
            for run in line.styles.chunk_by(|a, b| a == b) {
                visit(&line.sections[usize::from(run[0])]);
            }
        }
        let max_glyph_size = max_scale * ONE_EM;
        LineContentSize {
            max_scale,
            horizontal_height: max_glyph_size.max(max_height * image_scale),
            vertical_width: max_glyph_size.max(max_width * image_scale),
        }
    }

    /// How far below the line's top a section `size` tall starts. A vertical
    /// glyph ignores `vertical_align`.
    fn baseline_offset(&self, size: f32, vertical: bool, vertical_align: VerticalAlign) -> f32 {
        if vertical {
            return self.vertical_width - size;
        }
        let factor = match vertical_align {
            VerticalAlign::Top => 0.0,
            VerticalAlign::Center => 0.5,
            VerticalAlign::Bottom => 1.0,
        };
        (self.horizontal_height - size) * factor
    }
}

const MAX_UPRIGHT_LETTER_RUN: usize = 3;

/// Whether a run of characters that turn with a vertical line stands upright
/// instead: a number, or a short code such as "JR" or "A1". Longer uppercase
/// runs are words.
fn run_is_upright(run: &[char]) -> bool {
    let is_number = run.iter().any(|&c| i18n::is_digit(c))
        && run.iter().all(|&c| i18n::is_digit(c) || i18n::is_punctuation_or_symbol(c));
    let is_short_code =
        run.len() <= MAX_UPRIGHT_LETTER_RUN && run.iter().all(|&c| i18n::is_digit(c) || i18n::is_uppercase(c));
    is_number || is_short_code
}

/// Which characters of a label stand upright when it's laid out vertically.
/// With `allow_vertical_placement` (`text-writing-mode`), every character
/// but whitespace and complex scripts does. Otherwise, as along a vertical
/// line, those that stay upright in vertical writing do, with numbers, short
/// uppercase codes such as "JR" or "A1", and punctuation between upright
/// characters. A variation selector stands as the character it follows, so
/// that both shape together. `is_text` tells a character of text from an
/// inline image's, which delimits runs and doesn't stand upright.
#[must_use]
pub fn upright_characters(text: &[char], allow_vertical_placement: bool, is_text: impl Fn(usize) -> bool) -> Vec<bool> {
    let mut upright = if allow_vertical_placement {
        (0..text.len())
            .map(|i| {
                let c = text[i];
                is_text(i)
                    && !i18n::is_whitespace(c)
                    && !i18n::is_char_in_complex_shaping_script(c)
                    && (i18n::char_in_supported_script(c) || i18n::has_upright_vertical_orientation(c))
            })
            .collect()
    } else {
        let mut upright = Vec::with_capacity(text.len());
        fill_upright_runs(text, &is_text, |_| false, &mut upright);
        upright
    };
    for i in 1..text.len() {
        if i18n::is_variation_selector(text[i]) || i18n::extends_previous(text[i]) {
            upright[i] = upright[i - 1];
        }
    }
    upright
}

/// Writes into `upright` which characters of `text` stand upright along a
/// vertical line, as [`upright_characters`] decides without
/// `allow_vertical_placement`: characters that `is_text` decides on, and those
/// that already stand (`fixed`), which delimit runs. Keeps words and combining
/// marks together.
fn fill_upright_runs(
    text: &[char],
    is_text: &impl Fn(usize) -> bool,
    fixed: impl Fn(usize) -> bool,
    upright: &mut Vec<bool>,
) {
    upright.clear();
    upright
        .extend((0..text.len()).map(|i| fixed(i) || (is_text(i) && i18n::has_upright_vertical_orientation(text[i]))));

    let in_run = |upright: &[bool], i: usize| is_text(i) && !upright[i] && !i18n::is_whitespace(text[i]);
    let mut start = 0;
    while start < text.len() {
        if !in_run(upright, start) {
            start += 1;
            continue;
        }
        let end = (start + 1..text.len()).find(|&i| !in_run(upright, i)).unwrap_or(text.len());
        if run_is_upright(&text[start..end]) {
            for i in start..end {
                let c = text[i];
                upright[i] =
                    (i18n::is_uppercase(c) || i18n::is_digit(c)) && !i18n::is_char_in_complex_shaping_script(c);
            }
        }
        start = end;
    }

    for i in 0..text.len() {
        if !upright[i]
            && is_text(i)
            && i18n::verticalize_punctuation(text[i]).is_some()
            && (i == 0 || upright[i - 1])
            && upright.get(i + 1).is_none_or(|&next| next)
        {
            upright[i] = true;
        }
    }
}

/// Moves a line's glyphs left by `justify` of its width.
fn justify_line(glyphs: &mut [PositionedGlyph], justify: f32) {
    if justify == 0.0 {
        return;
    }
    let Some(last) = glyphs.last() else { return };
    let indent = (last.x + last.metrics.advance as f32 * last.scale) * justify;
    for glyph in glyphs {
        glyph.x -= indent;
    }
}

/// Places the glyphs of a label's lines.
struct LineShaper<'a> {
    options: &'a ShapingOptions,
    glyphs: &'a GlyphPositions,
    images: &'a ImagePositions,
    unshaped: &'a [char],
    /// Maps each index in `Line::sections` back to its original index in the
    /// caller's `TaggedString::sections`, empty when no section was split.
    original_sections: &'a [usize],
}

/// High-water element caps for thread-local scratch buffers so pathological
/// labels do not leave worker threads holding oversized allocations.
const MAX_SCRATCH_CHARS: usize = 1024;
const MAX_SCRATCH_LINES: usize = 256;
const MAX_SCRATCH_UTF8: usize = 4096;

pub(crate) fn trim_vec<T>(v: &mut Vec<T>, max_cap: usize) {
    v.clear();
    if v.capacity() > max_cap {
        v.shrink_to(max_cap);
    }
}

pub(crate) fn trim_string(s: &mut String, max_cap: usize) {
    s.clear();
    if s.capacity() > max_cap {
        s.shrink_to(max_cap);
    }
}

/// Flat character, style, and line-range buffers reused across labels.
#[derive(Default)]
struct LineBuffers {
    text: Vec<char>,
    styles: Vec<SectionIndex>,
    ranges: Vec<Range<usize>>,
}

impl LineBuffers {
    fn clear(&mut self) {
        self.text.clear();
        self.styles.clear();
        self.ranges.clear();
    }

    fn push_line(&mut self, text: &[char], styles: &[SectionIndex]) {
        let start = self.text.len();
        self.text.extend_from_slice(text);
        self.styles.extend_from_slice(styles);
        self.ranges.push(start..self.text.len());
    }

    fn push_empty(&mut self) {
        let pos = self.text.len();
        self.ranges.push(pos..pos);
    }

    fn trim(&mut self) {
        trim_vec(&mut self.text, MAX_SCRATCH_CHARS);
        trim_vec(&mut self.styles, MAX_SCRATCH_CHARS);
        trim_vec(&mut self.ranges, MAX_SCRATCH_LINES);
    }
}

/// Thread-local scratch reused across calls to [`shape_text`] /
/// [`shape_text_into`].
#[derive(Default)]
struct ShapingScratch {
    line_breaks: LineBreakScratch,
    bidi: bidi::BidiScratch,
    bidi_text: Vec<char>,
    block_styles: Vec<bool>,
    logical_chars: Vec<char>,
    can_break: Vec<bool>,
    units: Vec<(SectionIndex, u32)>,
    shaped: LineBuffers,
    para: LineBuffers,
    para_breaks: Vec<usize>,
    upright: Vec<bool>,
}

impl ShapingScratch {
    fn trim(&mut self) {
        self.line_breaks.trim(MAX_SCRATCH_CHARS, MAX_SCRATCH_LINES, MAX_SCRATCH_UTF8);
        self.bidi.trim(MAX_SCRATCH_CHARS, MAX_SCRATCH_LINES, MAX_SCRATCH_UTF8);
        trim_vec(&mut self.bidi_text, MAX_SCRATCH_CHARS);
        trim_vec(&mut self.block_styles, MAX_SCRATCH_LINES);
        trim_vec(&mut self.logical_chars, MAX_SCRATCH_CHARS);
        trim_vec(&mut self.can_break, MAX_SCRATCH_CHARS);
        trim_vec(&mut self.units, MAX_SCRATCH_CHARS);
        self.shaped.trim();
        self.para.trim();
        trim_vec(&mut self.para_breaks, MAX_SCRATCH_LINES);
        trim_vec(&mut self.upright, MAX_SCRATCH_CHARS);
    }
}

thread_local! {
    static SHARED_SCRATCH: Cell<Option<ShapingScratch>> = const { Cell::new(None) };
}

impl LineShaper<'_> {
    /// Places the glyphs of `line`, which isn't empty, on a line at `y`,
    /// appending them to `glyphs_out` and returning `(end_x, image_overflow)`.
    fn shape_line(
        &self,
        line: Line<'_>,
        y: f32,
        content_size: &LineContentSize,
        upright_scratch: &mut Vec<bool>,
        glyphs_out: &mut Vec<PositionedGlyph>,
    ) -> (f32, f32) {
        let options = self.options;
        let spacing = options.spacing;
        let vertical_text = options.writing_mode == TextWritingModeType::Vertical;
        let has_upright = vertical_text && !options.allow_vertical_placement;
        if has_upright {
            let is_text = |i: usize| line.section(i).is_pbf_text();
            fill_upright_runs(line.text, &is_text, |i| line.section(i).is_upright(), upright_scratch);
        }

        let start_len = glyphs_out.len();
        let mut x = 0.0;
        let mut image_overflow = 0.0_f32;
        let mut cluster_advance = 0.0_f32;
        let mut group = 0_u32;
        let mut prev_pbf: Option<(usize, char)> = None;
        let mut prev_shaped: Option<(usize, ShapedGlyph)> = None;

        for (i, c) in line.chars(self.glyphs).enumerate() {
            let (content, vertical, rect, metrics, scale, baseline_offset, advance, vertical_advance, offset);
            let mut add_spacing_after = false;
            let same_group;
            match c.section {
                Section::Text(section) => {
                    cluster_advance = 0.0;
                    prev_shaped = None;
                    let Some(mut glyph) = c.glyph else {
                        prev_pbf = None;
                        continue;
                    };
                    vertical = if has_upright {
                        upright_scratch.get(i).copied().unwrap_or(false)
                    } else {
                        vertical_text
                            && glyph.font == GlyphFont::FontPBF
                            && !i18n::is_whitespace(c.c)
                            && !i18n::is_char_in_complex_shaping_script(c.c)
                    };
                    if has_upright
                        && vertical
                        && !i18n::has_upright_vertical_orientation(c.c)
                        && let Some(form) = i18n::verticalize_punctuation(c.c).and_then(pbf_code)
                    {
                        glyph = GlyphID::with_type(form, section.font);
                    }
                    let Some(position) = c.positions.lookup(glyph, section.color_scale) else {
                        prev_pbf = None;
                        continue;
                    };
                    content = PositionedContent::Glyph(glyph);
                    rect = position.rect;
                    metrics = position.metrics;
                    scale = section.scale;
                    advance = metrics.advance as f32;
                    let mut glyph_offset = Vec2::ZERO;
                    if advance < 0.01 {
                        glyph_offset.x -= spacing;
                    }
                    offset = glyph_offset;
                    baseline_offset = content_size.baseline_offset(scale * ONE_EM, vertical, section.vertical_align);
                    vertical_advance = ONE_EM;
                    add_spacing_after = if vertical { vertical_advance > 0.01 } else { advance > 0.01 };
                    same_group = !vertical
                        && c.c >= '\u{0300}'
                        && prev_pbf.is_some_and(|(prev_sec, prev_c)| {
                            prev_sec == c.section_index
                                && (i18n::is_mark(c.c) || arabic::joins_visual_pair(prev_c, c.c))
                        });
                    prev_pbf = Some((c.section_index, c.c));
                }
                Section::Shaped { options: section, direction, logical_range, .. } => {
                    prev_pbf = None;
                    let (Some(glyph), Some(shaped)) = (c.glyph, c.shaped) else {
                        cluster_advance = 0.0;
                        prev_shaped = None;
                        continue;
                    };
                    let shaped_upright = c.section.is_upright();
                    vertical = if has_upright {
                        upright_scratch.get(i).copied().unwrap_or(false)
                    } else {
                        vertical_text && shaped_upright
                    };
                    let logical =
                        self.unshaped.get(logical_range.start as usize..logical_range.end as usize).unwrap_or(&[]);
                    let stays_in_cluster = c.next_shaped.is_some_and(|next| shaped.cluster == next.cluster);
                    same_group = !vertical
                        && prev_shaped.is_some_and(|(prev_sec, prev)| {
                            prev_sec == c.section_index
                                && clusters_join_in_visual_order(logical, *direction, prev, shaped)
                        });
                    prev_shaped = Some((c.section_index, shaped));

                    let Some(position) = c.positions.lookup(glyph, section.color_scale) else {
                        let adv = shaped.adjust.advance;
                        if vertical {
                            if shaped_upright && adv > 0.01 {
                                x += adv * section.scale;
                                cluster_advance += adv;
                            }
                        } else if adv > 0.01 {
                            x += adv * section.scale;
                            cluster_advance += adv;
                        }
                        if !stays_in_cluster {
                            if cluster_advance > 0.01 {
                                x += spacing;
                            }
                            cluster_advance = 0.0;
                        }
                        continue;
                    };
                    content = PositionedContent::Glyph(glyph);
                    rect = position.rect;
                    metrics = position.metrics;
                    scale = section.scale;
                    offset = Vec2::new(shaped.adjust.x_offset, shaped.adjust.y_offset) * scale;
                    advance = shaped.adjust.advance;
                    baseline_offset = content_size.baseline_offset(scale * ONE_EM, vertical, section.vertical_align);
                    vertical_advance = if shaped_upright { advance } else { ONE_EM };
                    cluster_advance += if vertical { vertical_advance } else { advance };
                    if !stays_in_cluster {
                        add_spacing_after = cluster_advance > 0.01;
                        cluster_advance = 0.0;
                    }
                }
                Section::Image { id, vertical_align } => {
                    cluster_advance = 0.0;
                    prev_pbf = None;
                    prev_shaped = None;
                    same_group = false;
                    let Some(image) = self.images.get(id) else {
                        continue;
                    };
                    vertical = vertical_text && options.allow_vertical_placement;
                    let [width, height] = image.display_size();
                    let (pixel_width, pixel_height) = (width as u32, height as u32);
                    metrics = GlyphLayout {
                        left: f32::from(ImagePosition::PADDING),
                        top: -f32::from(Glyph::BORDER_SIZE),
                        advance: if vertical { pixel_height } else { pixel_width },
                        texture_scale: [1.0, 1.0],
                        paint: if image.sdf { GlyphPaint::SDF } else { GlyphPaint::FIXED },
                    };
                    content = PositionedContent::Image(id.as_str().into());
                    rect = image.padded_rect;
                    scale = ONE_EM / options.text_size_at_bucket_zoom;
                    baseline_offset = content_size.baseline_offset(height * scale, vertical, *vertical_align);
                    advance = metrics.advance as f32;
                    vertical_advance = advance;
                    offset = Vec2::ZERO;
                    add_spacing_after = advance > 0.01;
                    image_overflow = image_overflow
                        .max((if vertical { width } else { height }) * scale - ONE_EM * content_size.max_scale);
                }
            }

            if glyphs_out.len() > start_len && !same_group {
                group += 1;
            }
            let position = if vertical { Vec2::ZERO } else { offset } + Vec2::new(x, y + baseline_offset);
            glyphs_out.push(PositionedGlyph {
                content,
                x: position.x,
                y: position.y,
                vertical,
                scale,
                rect,
                metrics,
                section_index: self.original_sections.get(c.section_index).copied().unwrap_or(c.section_index),
                group,
            });
            if vertical {
                if vertical_advance > 0.01 {
                    x += vertical_advance * scale;
                }
            } else if advance > 0.01 {
                x += advance * scale;
            }
            if add_spacing_after {
                x += spacing;
            }
        }
        (x, image_overflow)
    }
}

/// Places the glyphs of `line_ranges` over `(line_text, line_styles)` and
/// aligns them on the anchor, writing the result into `out`.
fn shape_lines(
    shaper: &LineShaper<'_>,
    line_text: &[char],
    line_styles: &[SectionIndex],
    line_ranges: &[Range<usize>],
    sections: &[Section],
    upright_scratch: &mut Vec<bool>,
    out: &mut Shaping,
) {
    out.clear();
    let options = shaper.options;
    let justify = justify_factor(options.justify);
    let total_chars: usize = line_ranges.iter().map(ExactSizeIterator::len).sum();
    out.glyphs.reserve(total_chars);
    out.lines.reserve(line_ranges.len());
    let mut y = Shaping::Y_OFFSET;
    let mut max_line_length = 0.0_f32;
    let mut max_line_height = 0.0_f32;

    for range in line_ranges {
        let styles = if line_styles.is_empty() { &[][..] } else { &line_styles[range.clone()] };
        // Whitespace at a line's ends would throw off its justification.
        let line = Line::new(&line_text[range.clone()], styles, sections).trimmed();
        if line.is_empty() {
            let start = u32::try_from(out.glyphs.len()).unwrap_or(u32::MAX);
            out.lines.push(PositionedLine { start, len: 0, line_offset: 0.0 });
            y += options.line_height;
            continue;
        }

        let content_size = LineContentSize::new(line, shaper.images, options.text_size_at_bucket_zoom);
        let max_scale = content_size.max_scale;
        let glyph_start = out.glyphs.len();
        let (end_x, image_overflow) = shaper.shape_line(line, y, &content_size, upright_scratch, &mut out.glyphs);
        let glyph_end = out.glyphs.len();
        if glyph_end > glyph_start {
            // Not counting the spacing after the last glyph.
            max_line_length = max_line_length.max(end_x - options.spacing);
            justify_line(&mut out.glyphs[glyph_start..glyph_end], justify);
        }

        let line_height = options.line_height * max_scale + image_overflow;
        y += line_height;
        max_line_height = max_line_height.max(line_height);
        let line_offset = image_overflow.max((max_scale - 1.0) * ONE_EM);
        out.lines.push(PositionedLine {
            start: u32::try_from(glyph_start).unwrap_or(u32::MAX),
            len: u32::try_from(glyph_end - glyph_start).unwrap_or(u32::MAX),
            line_offset,
        });
    }

    let alignment = anchor_alignment(options.anchor);
    let height = y - Shaping::Y_OFFSET;
    let shift_y = if max_line_height == options.line_height {
        (0.5 - alignment.y * line_ranges.len() as f32) * options.line_height
    } else {
        -height * alignment.y - Shaping::Y_OFFSET
    };
    let shift = Vec2::new((justify - alignment.x) * max_line_length, shift_y);
    let mut verticalizable = false;
    let mut images = TextImages::None;
    for glyph in &mut out.glyphs {
        glyph.x += shift.x;
        glyph.y += shift.y;
        verticalizable |= glyph.vertical;
        let paint = glyph.metrics.paint;
        if matches!(glyph.content, PositionedContent::Image(_)) {
            images = images.max(if paint.is_color() { TextImages::Inline } else { TextImages::Foreground });
        } else if paint.is_color() {
            images = images.max(if paint.has_fixed_color() { TextImages::FixedColor } else { TextImages::Foreground });
        }
    }

    let [x, y] = options.offset;
    let left = x - alignment.x * max_line_length;
    let top = y - alignment.y * height;
    out.bounds = Bounds { left, top, right: left + max_line_length, bottom: top + height };
    out.verticalizable = verticalizable;
    out.images = images;
}

/// The lines of text that holds shaped sections, broken at `line_breaks`
/// and the ends of paragraphs, in visual order. The bidi analysis covers the
/// whole text, and sees each shaped section as characters of the section's
/// direction, which it moves as a block without reversing them again.
fn reorder_shaped_lines(
    input_text: &[char],
    input_styles: &[SectionIndex],
    sections: &[Section],
    line_breaks: &mut Vec<usize>,
    bidi_text: &mut Vec<char>,
    block_styles: &mut Vec<bool>,
    bidi_scratch: &mut bidi::BidiScratch,
) -> bidi::ReorderedSource {
    bidi_text.clear();
    bidi_text.extend(input_text.iter().zip(input_styles).map(|(&c, &style)| {
        let section = &sections[usize::from(style)];
        match section {
            _ if !section.is_font_text() => c,
            Section::Shaped { direction: ShapeDirection::RightToLeft, .. } => '\u{05D0}',
            _ => 'a',
        }
    }));
    block_styles.clear();
    block_styles.extend(sections.iter().map(Section::is_font_text));
    bidi::reorder_styled_lines(input_text, input_styles, line_breaks, bidi_text, block_styles, bidi_scratch)
}

/// Temporary sections created when wrapping splits a `Section::Shaped`,
/// paired with each section's original index in `TaggedString::sections`.
struct SplitSections {
    sections: Vec<Section>,
    original: Vec<usize>,
}

impl SplitSections {
    fn from_base(sections: &[Section]) -> Self {
        SplitSections { sections: sections.to_vec(), original: (0..sections.len()).collect() }
    }

    fn push(&mut self, section: Section, original_index: SectionIndex) -> SectionIndex {
        let idx = self.sections.len() as SectionIndex;
        self.sections.push(section);
        self.original.push(usize::from(original_index));
        idx
    }
}

/// Slices `section` (a `Section::Shaped`) to the glyphs whose `cluster` falls
/// in `clusters`, reusing `section` when unchanged, borrowing `glyph_range`
/// when contiguous, or copying only when reordered clusters are non-contiguous.
/// Returns `(target_section, glyph_count)`.
fn slice_shaped_section(
    section: SectionIndex,
    clusters: std::ops::RangeInclusive<usize>,
    sections: &[Section],
    split: &mut Option<SplitSections>,
) -> Option<(SectionIndex, usize)> {
    let Section::Shaped { options, shaped, direction, glyph_range, logical_range } = &sections[usize::from(section)]
    else {
        return None;
    };
    let slice = shaped.glyphs.get(glyph_range.start as usize..glyph_range.end as usize)?;
    let (mut first, mut last, mut count) = (None, 0, 0);
    for (idx, g) in slice.iter().enumerate() {
        if clusters.contains(&usize::from(g.cluster)) {
            first.get_or_insert(idx);
            last = idx;
            count += 1;
        }
    }
    let first = first?;
    let target = if last - first + 1 == count {
        let sub_range = (glyph_range.start + first as u32)..(glyph_range.start + last as u32 + 1);
        if sub_range == *glyph_range {
            section
        } else {
            let split = split.get_or_insert_with(|| SplitSections::from_base(sections));
            split.push(
                Section::Shaped {
                    options: options.clone(),
                    shaped: Arc::clone(shaped),
                    direction: *direction,
                    glyph_range: sub_range,
                    logical_range: logical_range.clone(),
                },
                section,
            )
        }
    } else {
        let subset: Vec<ShapedGlyph> =
            slice.iter().copied().filter(|g| clusters.contains(&usize::from(g.cluster))).collect();
        let len = subset.len() as u32;
        let split = split.get_or_insert_with(|| SplitSections::from_base(sections));
        split.push(
            Section::Shaped {
                options: options.clone(),
                shaped: Arc::new(ShapedText { glyphs: subset }),
                direction: *direction,
                glyph_range: 0..len,
                logical_range: logical_range.clone(),
            },
            section,
        )
    };
    Some((target, count))
}

/// Breaks a `TaggedString` containing shaped sections with `logical_range`
/// using the original logical characters, HarfRust cluster boundaries, and
/// `UNSAFE_TO_BREAK` flags, then slices each shaped section onto its line(s)
/// in visual order into `scratch.shaped`.
fn break_shaped_lines(
    text: &TaggedString,
    options: &ShapingOptions,
    glyphs: &GlyphPositions,
    images: &ImagePositions,
    scratch: &mut ShapingScratch,
) -> Option<SplitSections> {
    let styled = text.styled_text();
    let sections = text.sections();
    let unshaped = text.logical_text();

    let logical_chars = &mut scratch.logical_chars;
    let advances = &mut scratch.line_breaks.advances;
    let can_break = &mut scratch.can_break;
    let units = &mut scratch.units;
    logical_chars.clear();
    advances.clear();
    can_break.clear();
    units.clear();
    scratch.shaped.clear();
    scratch.para.clear();

    let mut start = 0;
    for run in styled.styles.chunk_by(|a, b| a == b) {
        let end = start + run.len();
        let sec = run[0];
        match &sections[usize::from(sec)] {
            Section::Text(opts) => {
                let positions = glyphs.for_stack(opts.font_stack_hash);
                for &c in &styled.text[start..end] {
                    let adv = GlyphID::from_char(c)
                        .and_then(|g| positions.lookup(g, opts.color_scale))
                        .map_or(0.0, |g| g.metrics.advance as f32 * opts.scale + options.spacing);
                    logical_chars.push(c);
                    advances.push(adv);
                    can_break.push(true);
                    units.push((sec, 0));
                }
            }
            Section::Image { id, .. } => {
                let adv = images
                    .get(id)
                    .map_or(0.0, |img| img.display_size()[0] * ONE_EM / options.text_size + options.spacing);
                for &c in &styled.text[start..end] {
                    logical_chars.push(c);
                    advances.push(adv);
                    can_break.push(true);
                    units.push((sec, 0));
                }
            }
            Section::Shaped { options: opts, shaped, glyph_range, logical_range, .. } => {
                let shaped_glyphs =
                    shaped.glyphs.get(glyph_range.start as usize..glyph_range.end as usize).unwrap_or(&[]);
                let logical = unshaped.get(logical_range.start as usize..logical_range.end as usize).unwrap_or(&[]);
                let base = advances.len();
                advances.resize(base + logical.len(), 0.0);
                can_break.resize(base + logical.len(), false);
                for cluster_glyphs in shaped_glyphs.chunk_by(|a, b| a.cluster == b.cluster) {
                    let cluster = usize::from(cluster_glyphs[0].cluster);
                    if cluster >= logical.len() {
                        continue;
                    }
                    let sum: f32 = cluster_glyphs.iter().map(|g| g.adjust.advance).sum();
                    let unsafe_break = cluster_glyphs.iter().any(|g| g.flags.unsafe_to_break());
                    can_break[base + cluster] = !unsafe_break;
                    advances[base + cluster] +=
                        if sum > 0.01 { sum * opts.scale + options.spacing } else { sum * opts.scale };
                }
                for (offset, &c) in logical.iter().enumerate() {
                    if offset == 0 || is_mandatory_break(c) || c == '\u{200B}' {
                        can_break[base + offset] = true;
                    }
                    logical_chars.push(c);
                    units.push((sec, offset as u32));
                }
            }
        }
        start = end;
    }

    if scratch.logical_chars.is_empty() {
        return None;
    }

    determine_breaks(
        &scratch.logical_chars,
        |buf| buf.extend(scratch.logical_chars.iter().copied()),
        |i| matches!(sections[usize::from(scratch.units[i].0)], Section::Image { .. }),
        |i| scratch.can_break[i],
        options.max_width,
        &mut scratch.line_breaks,
    );

    let mut split: Option<SplitSections> = None;
    let flush_paragraph = |scratch: &mut ShapingScratch, active_sections: &[Section]| {
        if scratch.para.ranges.is_empty() {
            return;
        }
        let has_rtl_shaped = scratch.para.styles.iter().any(|&s| {
            matches!(active_sections[usize::from(s)], Section::Shaped { direction: ShapeDirection::RightToLeft, .. })
        });
        let all_simple = scratch.para.ranges.iter().all(|range| {
            range.is_empty()
                || scratch.para.styles.get(range.start).copied().is_some_and(|first| {
                    scratch.para.styles[range.clone()].iter().all(|&s| s == first)
                        && (active_sections[usize::from(first)].is_font_text()
                            || (!has_rtl_shaped && scratch.para.text[range.clone()].iter().all(char::is_ascii)))
                })
        });
        if all_simple {
            for range in scratch.para.ranges.drain(..) {
                scratch.shaped.push_line(&scratch.para.text[range.clone()], &scratch.para.styles[range]);
            }
            scratch.para.clear();
            return;
        }
        // Reorder the whole paragraph in one BiDi pass so wrapped continuation
        // lines keep the paragraph's embedding level and isolate context.
        scratch.para_breaks.clear();
        for range in &scratch.para.ranges {
            if range.end > 0 {
                scratch.para_breaks.push(range.end);
            }
        }
        if scratch.para.text.is_empty() {
            scratch.shaped.push_empty();
        } else {
            let source = reorder_shaped_lines(
                &scratch.para.text,
                &scratch.para.styles,
                active_sections,
                &mut scratch.para_breaks,
                &mut scratch.bidi_text,
                &mut scratch.block_styles,
                &mut scratch.bidi,
            );
            let (src_text, src_styles) = match source {
                bidi::ReorderedSource::Borrowed => (&scratch.para.text[..], &scratch.para.styles[..]),
                bidi::ReorderedSource::Scratch => (&scratch.bidi.text[..], &scratch.bidi.styles[..]),
            };
            for range in &scratch.bidi.ranges {
                scratch.shaped.push_line(&src_text[range.clone()], &src_styles[range.clone()]);
            }
        }
        scratch.para.clear();
    };

    let mut line_start = 0;
    for bi in 0..scratch.line_breaks.line_breaks.len() {
        let line_end = scratch.line_breaks.line_breaks[bi];
        if line_end <= line_start || line_end > scratch.units.len() {
            continue;
        }
        let range = line_start..line_end;
        let ends_paragraph = is_mandatory_break(scratch.logical_chars[line_end - 1]);
        line_start = line_end;

        let Some(trim_start) = range.clone().find(|&u| !is_trim_whitespace(scratch.logical_chars[u])) else {
            let active_sections = split.as_ref().map_or(sections, |s| s.sections.as_slice());
            flush_paragraph(scratch, active_sections);
            scratch.shaped.push_empty();
            continue;
        };
        let trim_end = (trim_start..range.end)
            .rfind(|&u| !is_trim_whitespace(scratch.logical_chars[u]))
            .map_or(trim_start, |u| u + 1);

        let para_start = scratch.para.text.len();
        let mut u = trim_start;
        while u < trim_end {
            let (sec, first_off) = scratch.units[u];
            if !sections[usize::from(sec)].is_font_text() {
                scratch.para.text.push(scratch.logical_chars[u]);
                scratch.para.styles.push(sec);
                u += 1;
                continue;
            }
            let mut last_off = first_off;
            u += 1;
            while u < trim_end && scratch.units[u].0 == sec {
                last_off = scratch.units[u].1;
                u += 1;
            }
            if let Some((target, count)) =
                slice_shaped_section(sec, first_off as usize..=last_off as usize, sections, &mut split)
            {
                scratch.para.text.extend(std::iter::repeat_n(SHAPED_GLYPH, count));
                scratch.para.styles.extend(std::iter::repeat_n(target, count));
            }
        }
        scratch.para.ranges.push(para_start..scratch.para.text.len());
        if ends_paragraph {
            let active_sections = split.as_ref().map_or(sections, |s| s.sections.as_slice());
            flush_paragraph(scratch, active_sections);
        }
    }
    let active_sections = split.as_ref().map_or(sections, |s| s.sections.as_slice());
    flush_paragraph(scratch, active_sections);
    split
}

/// Where [`break_lines`] placed the broken visual-order lines.
enum BrokenLines {
    Empty,
    /// `scratch.bidi.ranges` slice directly into `text.styled_text()`.
    BorrowedInput {
        single_section: bool,
    },
    /// `scratch.bidi.ranges` slice into `scratch.bidi.text` (and
    /// `scratch.bidi.styles` when `!single_section`).
    BidiScratch {
        single_section: bool,
    },
    /// `scratch.shaped.ranges` slice into `scratch.shaped.text` /
    /// `scratch.shaped.styles`.
    ShapedScratch,
}

impl BrokenLines {
    fn from_bidi(source: bidi::ReorderedSource, single_section: bool) -> Self {
        match source {
            bidi::ReorderedSource::Borrowed => Self::BorrowedInput { single_section },
            bidi::ReorderedSource::Scratch => Self::BidiScratch { single_section },
        }
    }
}

/// Breaks `text` into lines in visual order, storing line data in `scratch`,
/// together with any split sections created while breaking shaped runs.
fn break_lines(
    text: &TaggedString,
    options: &ShapingOptions,
    glyphs: &GlyphPositions,
    images: &ImagePositions,
    scratch: &mut ShapingScratch,
) -> (BrokenLines, Option<SplitSections>) {
    let styled = text.styled_text();
    if styled.text.is_empty() {
        return (BrokenLines::Empty, None);
    }
    let has_logical_shaped =
        text.sections().iter().any(|s| matches!(s, Section::Shaped { logical_range, .. } if !logical_range.is_empty()));
    if has_logical_shaped {
        let has_mandatory = text.logical_text().iter().copied().any(is_mandatory_break)
            || styled.text.iter().copied().any(is_mandatory_break);
        let stays_one_line = !has_mandatory
            && (options.max_width.is_infinite() || {
                let total_width: f32 = glyph_advances(text, options.spacing, glyphs, images, options.text_size).sum();
                total_width > 0.0 && (total_width / options.max_width).ceil().max(1.0) == 1.0
            });
        if stays_one_line {
            let broken = match text.sections() {
                [section] if section.is_font_text() => {
                    scratch.bidi.ranges.clear();
                    scratch.bidi.ranges.push(0..styled.text.len());
                    BrokenLines::BorrowedInput { single_section: true }
                }
                sections => {
                    scratch.line_breaks.line_breaks.clear();
                    scratch.line_breaks.line_breaks.push(styled.text.len());
                    let source = reorder_shaped_lines(
                        &styled.text,
                        &styled.styles,
                        sections,
                        &mut scratch.line_breaks.line_breaks,
                        &mut scratch.bidi_text,
                        &mut scratch.block_styles,
                        &mut scratch.bidi,
                    );
                    BrokenLines::from_bidi(source, false)
                }
            };
            return (broken, None);
        }
        let split = break_shaped_lines(text, options, glyphs, images, scratch);
        return (BrokenLines::ShapedScratch, split);
    }

    // Legacy shaped section without `logical_range` stays on one line.
    if let [section] = text.sections()
        && section.is_font_text()
    {
        scratch.bidi.ranges.clear();
        scratch.bidi.ranges.push(0..styled.text.len());
        return (BrokenLines::BorrowedInput { single_section: true }, None);
    }

    determine_line_breaks(
        text,
        options.spacing,
        options.max_width,
        glyphs,
        images,
        options.text_size,
        &mut scratch.line_breaks,
    );
    let broken = match text.sections() {
        [_] => {
            let source = bidi::reorder_lines(&styled.text, &mut scratch.line_breaks.line_breaks, &mut scratch.bidi);
            BrokenLines::from_bidi(source, true)
        }
        sections if text.has_font_sections() => {
            let source = reorder_shaped_lines(
                &styled.text,
                &styled.styles,
                sections,
                &mut scratch.line_breaks.line_breaks,
                &mut scratch.bidi_text,
                &mut scratch.block_styles,
                &mut scratch.bidi,
            );
            BrokenLines::from_bidi(source, false)
        }
        _ => {
            let source = bidi::reorder_styled_lines(
                &styled.text,
                &styled.styles,
                &mut scratch.line_breaks.line_breaks,
                &styled.text,
                &[],
                &mut scratch.bidi,
            );
            BrokenLines::from_bidi(source, false)
        }
    };
    (broken, None)
}

/// Shapes `text` with `options` into `out`, reusing `out`'s glyph buffer
/// across labels.
#[cfg_attr(mln_wasm_opt_speed, optimize(speed))]
pub fn shape_text_into(
    text: &TaggedString,
    options: &ShapingOptions,
    glyphs: &GlyphPositions,
    images: &ImagePositions,
    out: &mut Shaping,
) {
    debug_assert!(options.text_size != 0.0);
    let mut scratch = SHARED_SCRATCH.try_with(Cell::take).ok().flatten().unwrap_or_default();
    let (broken, split) = break_lines(text, options, glyphs, images, &mut scratch);
    let (sections, original_sections) = match &split {
        Some(split) => (split.sections.as_slice(), split.original.as_slice()),
        None => (text.sections(), &[][..]),
    };
    let styled = text.styled_text();
    let (line_text, line_styles, line_ranges): (&[char], &[SectionIndex], &[Range<usize>]) = match broken {
        BrokenLines::Empty => (&[], &[], &[]),
        BrokenLines::BorrowedInput { single_section } => {
            let styles = if single_section { &[][..] } else { &styled.styles };
            (&styled.text, styles, &scratch.bidi.ranges)
        }
        BrokenLines::BidiScratch { single_section } => {
            let styles = if single_section { &[][..] } else { &scratch.bidi.styles };
            (&scratch.bidi.text, styles, &scratch.bidi.ranges)
        }
        BrokenLines::ShapedScratch => (&scratch.shaped.text, &scratch.shaped.styles, &scratch.shaped.ranges),
    };
    let shaper = LineShaper { options, glyphs, images, unshaped: text.logical_text(), original_sections };
    shape_lines(&shaper, line_text, line_styles, line_ranges, sections, &mut scratch.upright, out);
    scratch.trim();
    let _ = SHARED_SCRATCH.try_with(|shared| shared.set(Some(scratch)));
}

/// Shapes `text` with `options`, from the glyphs and images it draws.
#[must_use]
pub fn shape_text(
    text: &TaggedString,
    options: &ShapingOptions,
    glyphs: &GlyphPositions,
    images: &ImagePositions,
) -> Shaping {
    let mut out = Shaping::default();
    shape_text_into(text, options, glyphs, images, &mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::text::tagged_string::SectionOptions;

    fn trimmed(text: &TaggedString) -> String {
        let styled = text.styled_text();
        Line::new(&styled.text, &styled.styles, text.sections()).trimmed().text.iter().collect()
    }

    fn u(s: &str) -> Vec<char> {
        s.chars().collect()
    }

    #[test]
    fn lines_trim_their_whitespace() {
        let options = || SectionOptions::new(1.0, vec![], GlyphFont::FontPBF, None);
        let basic = TaggedString::new(u(" \t\ntrim that and not this  \n\t"), options());
        assert_eq!(trimmed(&basic), "trim that and not this");

        let mut two_sections = TaggedString::default();
        two_sections.add_text_section(&u(" \t\ntrim that"), SectionOptions { scale: 1.5, ..options() });
        two_sections.add_text_section(&u(" and not this  \n\t"), SectionOptions { scale: 0.5, ..options() });
        assert_eq!(trimmed(&two_sections), "trim that and not this");

        let empty = TaggedString::new(u("\n\t\u{b} \r  \t\n"), options());
        assert_eq!(trimmed(&empty), "");

        let no_trim = TaggedString::new(u("no trim!"), options());
        assert_eq!(trimmed(&no_trim), "no trim!");
    }

    #[test]
    fn keeps_whitespace_of_font_sections() {
        let face = crate::text::glyph::face_type("shaping-trim-test", "font", &[(0, 0xFFFF)]);
        let mut text = TaggedString::default();
        text.add_text_section(&u("  a"), SectionOptions::new(1.0, vec![], GlyphFont::FontPBF, None));
        text.add_text_section(&u(" b "), SectionOptions::new(1.0, vec![], face, None));
        text.add_text_section(&u("  "), SectionOptions::new(1.0, vec![], GlyphFont::FontPBF, None));
        assert_eq!(trimmed(&text), "a b ");
    }

    #[test]
    fn anchor_alignment_and_justification_agree() {
        use SymbolAnchorType as A;
        for anchor in
            [A::Center, A::Left, A::Right, A::Top, A::Bottom, A::TopLeft, A::TopRight, A::BottomLeft, A::BottomRight]
        {
            assert_eq!(anchor_alignment(anchor).x, justify_factor(anchor_justification(anchor)));
        }
        assert_eq!(anchor_alignment(A::BottomLeft), Vec2::new(0.0, 1.0));
    }

    #[test]
    fn scratch_trim_caps_oversized_buffers() {
        let mut scratch = ShapingScratch::default();
        scratch.bidi_text.reserve(MAX_SCRATCH_CHARS * 4);
        scratch.bidi.text.reserve(MAX_SCRATCH_CHARS * 4);
        scratch.bidi.ranges.reserve(MAX_SCRATCH_LINES * 4);
        scratch.line_breaks.advances.reserve(MAX_SCRATCH_CHARS * 4);
        scratch.line_breaks.line_breaks.reserve(MAX_SCRATCH_LINES * 4);
        scratch.shaped.text.reserve(MAX_SCRATCH_CHARS * 4);
        scratch.upright.reserve(MAX_SCRATCH_CHARS * 4);

        scratch.trim();

        assert!(scratch.bidi_text.capacity() <= MAX_SCRATCH_CHARS);
        assert!(scratch.bidi.text.capacity() <= MAX_SCRATCH_CHARS);
        assert!(scratch.bidi.ranges.capacity() <= MAX_SCRATCH_LINES);
        assert!(scratch.line_breaks.advances.capacity() <= MAX_SCRATCH_CHARS);
        assert!(scratch.line_breaks.line_breaks.capacity() <= MAX_SCRATCH_LINES);
        assert!(scratch.shaped.text.capacity() <= MAX_SCRATCH_CHARS);
        assert!(scratch.upright.capacity() <= MAX_SCRATCH_CHARS);
    }
}
