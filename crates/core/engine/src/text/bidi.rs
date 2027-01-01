//! Lines and runs of text in visual order.
//!
//! The `unicode-bidi` crate resolves levels and visual runs (UAX #9), and
//! this module writes them: runs in visual order, RTL runs reversed by
//! character with each character replaced by its `Bidi_Mirroring_Glyph`
//! (rule L4, which unicode-bidi leaves to the renderer; generated into
//! `OUT_DIR/bidi_tables.rs` by `build.rs`), and BiDi controls removed.
//!
//! The line splitters take line break points as offsets into the text, in
//! characters. Each must end a nonempty line within the text (`0 < point <=
//! len`); the end of each paragraph is a line break point whether or not the
//! caller passes it.

use std::ops::Range;

use unicode_bidi::{BidiClass, BidiDataSource, BidiInfo};

use crate::text::shaping::{trim_string, trim_vec};
use crate::text::tagged_string::SectionIndex;

mod bidi_tables {
    use unicode_bidi::BidiClass;
    include!(concat!(env!("OUT_DIR"), "/bidi_tables.rs"));

    pub(super) fn bidi_class(c: char) -> BidiClass {
        let cp = u32::from(c);
        let idx = BIDI_CLASS_STARTS.partition_point(|&start| start <= cp).saturating_sub(1);
        BIDI_CLASS_VALUES[idx]
    }
}

use bidi_tables::BIDI_MIRRORING_GLYPH;

struct BidiData;

impl BidiDataSource for BidiData {
    fn bidi_class(&self, c: char) -> BidiClass {
        bidi_tables::bidi_class(c)
    }
}

/// Whether the first character in `text` with a strong direction runs right
/// to left.
#[must_use]
pub fn starts_right_to_left(text: &[char]) -> bool {
    for &ch in text {
        match bidi_tables::bidi_class(ch) {
            BidiClass::L => return false,
            BidiClass::R | BidiClass::AL => return true,
            _ => {}
        }
    }
    false
}

/// The character's `Bidi_Mirroring_Glyph`, or the character itself if it has
/// none.
fn mirror(c: char) -> char {
    u16::try_from(u32::from(c))
        .ok()
        .and_then(|c| BIDI_MIRRORING_GLYPH.binary_search_by_key(&c, |&(from, _)| from).ok())
        .and_then(|i| char::from_u32(u32::from(BIDI_MIRRORING_GLYPH[i].1)))
        .unwrap_or(c)
}

/// Whether `c` is a BiDi control that visual-order text leaves out.
fn is_bidi_control(c: char) -> bool {
    matches!(
        c,
        // ZWNJ, ZWJ, LRM and RLM
        '\u{200C}'..='\u{200F}'
        // LRE, RLE, PDF, LRO and RLO
        | '\u{202A}'..='\u{202E}'
        // LRI, RLI, FSI and PDI
        | '\u{2066}'..='\u{2069}'
    )
}

/// Appends the run `src` to `out` in visual order without BiDi controls: an
/// RTL run reversed, each character mirrored, and an LTR run as it is.
fn write_run(src: &[char], rtl: bool, out: &mut Vec<char>) {
    let kept = |&&c: &&char| !is_bidi_control(c);
    if rtl {
        out.extend(src.iter().rev().filter(kept).map(|&c| mirror(c)));
    } else {
        out.extend(src.iter().filter(kept));
    }
}

/// Classification of a label's characters for the pure-LTR fast path.
struct LtrScan {
    /// True when bidi analysis leaves every character at level 0 (left to right
    /// in logical order): no RTL letters, Arabic numbers, or bidi embeddings,
    /// overrides or isolates.
    pure_ltr: bool,
    has_controls: bool,
    has_paragraph_sep: bool,
}

fn scan_ltr(text: &[char]) -> LtrScan {
    use BidiClass::{AL, AN, B, FSI, LRE, LRI, LRO, R, RLE, RLI, RLO};
    let mut has_controls = false;
    let mut has_paragraph_sep = false;
    for &c in text {
        if c.is_ascii() {
            if matches!(c, '\n' | '\r' | '\u{1C}'..='\u{1E}') {
                has_paragraph_sep = true;
            }
            continue;
        }
        if is_bidi_control(c) {
            has_controls = true;
        }
        match bidi_tables::bidi_class(c) {
            R | AL | AN | LRE | RLE | LRO | RLO | LRI | RLI | FSI => {
                return LtrScan { pure_ltr: false, has_controls, has_paragraph_sep };
            }
            B => has_paragraph_sep = true,
            _ => {}
        }
    }
    LtrScan { pure_ltr: true, has_controls, has_paragraph_sep }
}

/// The ends of the paragraphs of `text`: after each paragraph separator,
/// and at the end of the text, which may also end the last separator's
/// paragraph.
fn paragraph_ends(text: &[char]) -> impl Iterator<Item = usize> {
    let separators = text.iter().enumerate().filter(|&(_, &c)| bidi_tables::bidi_class(c) == BidiClass::B);
    separators.map(|(i, _)| i + 1).chain([text.len()])
}

/// Merges `paragraph_ends` into `line_breaks` in sorted, deduplicated order.
fn normalize_line_ends(len: usize, line_breaks: &mut Vec<usize>, paragraph_ends: impl IntoIterator<Item = usize>) {
    debug_assert!(
        line_breaks.iter().all(|&point| 0 < point && point <= len),
        "line breaks {line_breaks:?} outside 1..={len}"
    );
    line_breaks.extend(paragraph_ends);
    line_breaks.sort_unstable();
    line_breaks.dedup();
}

/// The line ranges of text `len` characters long ending at sorted `line_ends`.
fn iter_line_ranges(len: usize, line_ends: &[usize]) -> impl Iterator<Item = Range<usize>> + '_ {
    let mut start = 0;
    // A release build drops points outside the text rather than panic.
    line_ends.iter().copied().filter(move |&end| 0 < end && end <= len).map(move |end| {
        let range = start..end;
        start = end;
        range
    })
}

/// Reusable working buffers for BiDi line reordering.
#[derive(Default)]
pub(crate) struct BidiScratch {
    pub(crate) text: Vec<char>,
    pub(crate) styles: Vec<SectionIndex>,
    pub(crate) ranges: Vec<Range<usize>>,
    utf8: String,
    offsets: Vec<usize>,
}

impl BidiScratch {
    pub(crate) fn trim(&mut self, max_chars: usize, max_lines: usize, max_utf8: usize) {
        trim_vec(&mut self.text, max_chars);
        trim_vec(&mut self.styles, max_chars);
        trim_vec(&mut self.ranges, max_lines);
        trim_string(&mut self.utf8, max_utf8);
        trim_vec(&mut self.offsets, max_chars);
    }
}

/// Whether reordered lines borrow the caller's slices directly (pure LTR fast
/// path) or live in [`BidiScratch::text`] / [`BidiScratch::styles`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ReorderedSource {
    Borrowed,
    Scratch,
}

/// A run of text in one direction, in logical order.
#[derive(Clone, Debug, PartialEq)]
pub struct BiDiRun {
    pub(crate) text: Vec<char>,
    /// Starting character index of this run in the input string.
    pub(crate) start: usize,
    pub(crate) rtl: bool,
}

/// The bidi analysis of text given as characters. unicode-bidi reads text
/// as UTF-8 or UTF-16 and indexes it by code unit, so the text goes through
/// UTF-8, and this maps between its byte offsets and the characters'
/// indices.
struct Analysis<'text, 'off> {
    info: BidiInfo<'text>,
    /// The byte offset of each character and of the end of the text; empty
    /// when the text is ASCII, where the two are the same.
    offsets: &'off [usize],
}

impl<'text, 'off> Analysis<'text, 'off> {
    fn new(text: &[char], utf8: &'text mut String, offsets: &'off mut Vec<usize>) -> Self {
        utf8.clear();
        utf8.reserve(text.iter().map(|c| c.len_utf8()).sum());
        utf8.extend(text);
        offsets.clear();
        if utf8.len() != text.len() {
            offsets.reserve(text.len() + 1);
            offsets.push(0);
            let mut offset = 0;
            for c in text {
                offset += c.len_utf8();
                offsets.push(offset);
            }
        }
        Analysis { info: BidiInfo::new_with_data_source(&BidiData, utf8, None), offsets }
    }

    /// The byte offset of the character at `index`, or of the text's end.
    fn byte(&self, index: usize) -> usize {
        if self.offsets.is_empty() { index } else { self.offsets[index] }
    }

    /// The index of the character that starts at byte `offset`, or of the
    /// text's end.
    fn char(&self, offset: usize) -> usize {
        if self.offsets.is_empty() { offset } else { self.offsets.partition_point(|&o| o < offset) }
    }

    fn chars(&self, bytes: Range<usize>) -> Range<usize> {
        self.char(bytes.start)..self.char(bytes.end)
    }

    /// The text's paragraphs, as ranges of characters.
    fn paragraphs(&self) -> impl Iterator<Item = Range<usize>> {
        self.info.paragraphs.iter().map(|paragraph| self.chars(paragraph.range.clone()))
    }

    /// The visual runs of `line`, a nonempty line of the text within one
    /// paragraph: whether each runs right to left, and its logical range, in
    /// visual order.
    fn line_runs(&self, line: Range<usize>) -> impl Iterator<Item = (bool, Range<usize>)> + '_ {
        let line = self.byte(line.start)..self.byte(line.end);
        let paragraphs = &self.info.paragraphs;
        let paragraph = &paragraphs[paragraphs.partition_point(|p| p.range.end <= line.start)];
        let (levels, runs) = self.info.visual_runs(paragraph, line);
        runs.into_iter().map(move |run| (levels[run.start].is_rtl(), self.chars(run)))
    }
}

/// Splits single-section `text`, in logical order, into lines at `line_breaks`
/// in visual order, writing line ranges into `scratch.ranges` (and any copied
/// or reordered characters into `scratch.text`).
pub(crate) fn reorder_lines(text: &[char], line_breaks: &mut Vec<usize>, scratch: &mut BidiScratch) -> ReorderedSource {
    let scan = scan_ltr(text);
    if scan.pure_ltr {
        if scan.has_paragraph_sep {
            normalize_line_ends(text.len(), line_breaks, paragraph_ends(text));
        } else {
            normalize_line_ends(text.len(), line_breaks, [text.len()]);
        }
        scratch.ranges.clear();
        if !scan.has_controls {
            scratch.ranges.extend(iter_line_ranges(text.len(), line_breaks));
            return ReorderedSource::Borrowed;
        }
        scratch.text.clear();
        for range in iter_line_ranges(text.len(), line_breaks) {
            let start = scratch.text.len();
            write_run(&text[range], false, &mut scratch.text);
            scratch.ranges.push(start..scratch.text.len());
        }
        return ReorderedSource::Scratch;
    }

    let analysis = Analysis::new(text, &mut scratch.utf8, &mut scratch.offsets);
    let len = analysis.char(analysis.info.text.len());
    normalize_line_ends(len, line_breaks, analysis.paragraphs().map(|paragraph| paragraph.end));
    scratch.text.clear();
    scratch.ranges.clear();
    for range in iter_line_ranges(len, line_breaks) {
        let start = scratch.text.len();
        for (rtl, run) in analysis.line_runs(range) {
            write_run(&text[run], rtl, &mut scratch.text);
        }
        scratch.ranges.push(start..scratch.text.len());
    }
    ReorderedSource::Scratch
}

/// Like [`reorder_lines`], with each character's style, except that LTR runs
/// keep their BiDi controls, an RTL run's first character takes the style of
/// the chunk after it unless either style is a block, the bidi analysis reads
/// `bidi_text`, and a right-to-left run keeps the order of the text in styles
/// marked in `block_styles`.
pub(crate) fn reorder_styled_lines(
    input_text: &[char],
    input_styles: &[SectionIndex],
    line_breaks: &mut Vec<usize>,
    bidi_text: &[char],
    block_styles: &[bool],
    scratch: &mut BidiScratch,
) -> ReorderedSource {
    debug_assert_eq!(bidi_text.len(), input_text.len());
    debug_assert_eq!(input_styles.len(), input_text.len());
    let style_at = |i: usize| input_styles.get(i).copied().unwrap_or(0);
    let is_block = |style: SectionIndex| block_styles.get(style as usize).copied().unwrap_or(false);

    let scan = scan_ltr(bidi_text);
    if scan.pure_ltr {
        if scan.has_paragraph_sep {
            normalize_line_ends(bidi_text.len(), line_breaks, paragraph_ends(bidi_text));
        } else {
            normalize_line_ends(bidi_text.len(), line_breaks, [bidi_text.len()]);
        }
        scratch.ranges.clear();
        scratch.ranges.extend(iter_line_ranges(bidi_text.len(), line_breaks));
        return ReorderedSource::Borrowed;
    }

    let analysis = Analysis::new(bidi_text, &mut scratch.utf8, &mut scratch.offsets);
    let len = analysis.char(analysis.info.text.len());
    normalize_line_ends(len, line_breaks, analysis.paragraphs().map(|paragraph| paragraph.end));
    scratch.text.clear();
    scratch.styles.clear();
    scratch.ranges.clear();
    for range in iter_line_ranges(len, line_breaks) {
        let line_start = scratch.text.len();
        for (is_reversed, run) in analysis.line_runs(range) {
            let logical_start = run.start;
            let logical_end = run.end;
            if logical_start >= logical_end {
                continue;
            }
            if is_reversed {
                // Within this reversed section, iterate logically backwards.
                // Each time we see a change in style, render a reversed chunk
                // of everything since the last change.
                let mut style_run_start = logical_end;
                let mut current_style_index = style_at(style_run_start - 1);
                let mut add_chunk = |start: usize, end: usize, style: SectionIndex| {
                    let before = scratch.text.len();
                    if is_block(style) {
                        scratch.text.extend_from_slice(&input_text[start..end]);
                    } else {
                        write_run(&input_text[start..end], true, &mut scratch.text);
                    }
                    scratch.styles.extend(std::iter::repeat_n(style, scratch.text.len() - before));
                };
                let mut i = logical_end - 1;
                while i >= logical_start {
                    let style_i = style_at(i);
                    if current_style_index != style_i || i == logical_start {
                        // The run's first character joins the chunk after it
                        // even when its style differs, except next to a block,
                        // which holds only its own text.
                        let split_first = i == logical_start
                            && current_style_index != style_i
                            && (is_block(current_style_index) || is_block(style_i));
                        let style_run_end = if i == logical_start && !split_first { i } else { i + 1 };
                        add_chunk(style_run_end, style_run_start, current_style_index);
                        current_style_index = style_i;
                        style_run_start = style_run_end;
                        if split_first {
                            add_chunk(i, i + 1, current_style_index);
                            style_run_start = i;
                        }
                    }
                    if i == 0 {
                        break;
                    }
                    i -= 1;
                }
            } else {
                scratch.text.extend_from_slice(&input_text[logical_start..logical_end]);
                scratch.styles.extend_from_slice(&input_styles[logical_start..logical_end]);
            }
        }
        scratch.ranges.push(line_start..scratch.text.len());
    }
    ReorderedSource::Scratch
}

/// Splits text in logical order into runs of one direction each, and
/// returns the runs in visual order: each paragraph's runs in visual order,
/// the paragraphs in logical order. Each run keeps its logical order, so a
/// shaper such as HarfBuzz can lay it out in its direction. Text with no runs
/// is one LTR run.
#[must_use]
pub fn visual_runs(text: &[char]) -> Vec<BiDiRun> {
    let mut runs = Vec::new();
    if text.is_empty() {
        return runs;
    }
    let scan = scan_ltr(text);
    if scan.pure_ltr {
        if scan.has_paragraph_sep {
            let mut start = 0;
            for end in paragraph_ends(text) {
                if start < end {
                    runs.push(BiDiRun { text: text[start..end].to_vec(), start, rtl: false });
                }
                start = end;
            }
        } else {
            runs.push(BiDiRun { text: text.to_vec(), start: 0, rtl: false });
        }
        return runs;
    }

    let mut utf8 = String::new();
    let mut offsets = Vec::new();
    let analysis = Analysis::new(text, &mut utf8, &mut offsets);
    for paragraph in analysis.paragraphs() {
        for (rtl, run) in analysis.line_runs(paragraph) {
            if run.is_empty() {
                continue;
            }
            runs.push(BiDiRun { start: run.start, text: text[run].to_vec(), rtl });
        }
    }

    if runs.is_empty() {
        runs.push(BiDiRun { text: text.to_vec(), start: 0, rtl: false });
    }
    runs
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::text::arabic::shape_arabic;
    use crate::text::tagged_string::StyledText;

    fn u(s: &str) -> Vec<char> {
        s.chars().collect()
    }

    fn styled(text: Vec<char>, styles: Vec<SectionIndex>) -> StyledText {
        StyledText { text, styles }
    }

    fn reorder_lines_vec(text: &[char], breaks: &[usize]) -> Vec<Vec<char>> {
        let mut breaks = breaks.to_vec();
        let mut scratch = BidiScratch::default();
        let source = reorder_lines(text, &mut breaks, &mut scratch);
        let src = match source {
            ReorderedSource::Borrowed => text,
            ReorderedSource::Scratch => &scratch.text,
        };
        scratch.ranges.iter().map(|r| src[r.clone()].to_vec()).collect()
    }

    fn reorder_styled_vec(
        input: &StyledText,
        breaks: &[usize],
        bidi_text: &[char],
        block_styles: &[bool],
    ) -> Vec<StyledText> {
        let mut breaks = breaks.to_vec();
        let mut scratch = BidiScratch::default();
        let source =
            reorder_styled_lines(&input.text, &input.styles, &mut breaks, bidi_text, block_styles, &mut scratch);
        let (src_text, src_styles) = match source {
            ReorderedSource::Borrowed => (&input.text[..], &input.styles[..]),
            ReorderedSource::Scratch => (&scratch.text[..], &scratch.styles[..]),
        };
        scratch
            .ranges
            .iter()
            .map(|r| StyledText { text: src_text[r.clone()].to_vec(), styles: src_styles[r.clone()].to_vec() })
            .collect()
    }

    const LIBRARY: &str = "مكتبة الإسكندرية\u{200E}\u{200E} Maktabat al-Iskandarīyah";

    #[test]
    fn lines_come_out_in_visual_order() {
        // (text, line breaks, lines)
        let cases: [(&str, &[usize], &[&str]); 5] = [
            ("سلام۳۹", &[], &["۳۹ﻡﻼﺳ"]),
            (LIBRARY, &[], &[" Maktabat al-Iskandarīyahﺔﻳﺭﺪﻨﻜﺳﻹﺍ ﺔﺒﺘﻜﻣ"]),
            (LIBRARY, &[18, 30], &[" ﺔﻳﺭﺪﻨﻜﺳﻹﺍ ﺔﺒﺘﻜﻣ", "Maktabat al-", "Iskandarīyah"]),
            // Line breaks count characters, whatever their length in UTF-8.
            ("é😀ab\nש😀", &[2], &["é😀", "ab\n", "😀ש"]),
            // Left-to-right text stays in logical order, without its controls,
            // and CR and LF each end a paragraph.
            ("a\u{200D}b\u{200E}\u{202C}\u{2069}c\r\nd", &[2], &["a", "bc\r", "\n", "d"]),
        ];
        for (text, breaks, lines) in cases {
            let lines: Vec<Vec<char>> = lines.iter().map(|line| u(line)).collect();
            assert_eq!(reorder_lines_vec(&shape_arabic(&u(text)), breaks), lines, "{text:?} at {breaks:?}");
        }
    }

    #[test]
    fn styled_lines_keep_each_character_s_style() {
        // The line breaks split and interleave sections that are contiguous
        // in the input.
        let input = styled(
            shape_arabic(&u(LIBRARY)).into_owned(),
            vec![
                0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 4, 5, 5, 5, 5, 6, 6, 6, 6, 6,
                6, 6, 6, 6, 6, 7, 7, 7,
            ],
        );
        let expected: Vec<StyledText> = vec![
            styled(u("ﺔﺒﺘﻜﻣ"), vec![0, 0, 0, 0, 0]),
            styled(u(" \u{200E}\u{200E}ﺔﻳﺭﺪﻨﻜﺳﻹﺍ "), vec![2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1]),
            styled(u("Maktabat al-"), vec![2, 3, 3, 3, 3, 3, 4, 5, 5, 5, 5, 6]),
            styled(u("Iskandarīyah"), vec![6, 6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7]),
        ];
        assert_eq!(reorder_styled_vec(&input, &[5, 18, 30], &input.text, &[]), expected);

        // Left-to-right lines keep their controls.
        let input = styled(u("a\u{200D}b\u{202C}c\nd"), vec![0, 0, 1, 1, 1, 1, 2]);
        let expected =
            [styled(u("a\u{200D}"), vec![0, 0]), styled(u("b\u{202C}c\n"), vec![1, 1, 1, 1]), styled(u("d"), vec![2])];
        assert_eq!(reorder_styled_vec(&input, &[2], &input.text, &[]), expected);
    }

    #[test]
    fn visual_runs_come_left_to_right_each_in_logical_order() {
        // (text, runs as (text, right to left))
        let cases = [
            ("Erbil هەولێر", vec![("Erbil ", false), ("هەولێر", true)]),
            ("هەولێر Erbil", vec![("Erbil", false), ("هەولێر ", true)]),
            ("a😀 שלום x", vec![("a😀 ", false), ("שלום", true), (" x", false)]),
            ("a\u{200E}\u{2069}b\r\nc", vec![("a\u{200E}\u{2069}b\r", false), ("\n", false), ("c", false)]),
        ];
        for (text, expected) in cases {
            let runs: Vec<(Vec<char>, bool)> =
                visual_runs(&u(text)).into_iter().map(|run| (run.text, run.rtl)).collect();
            let expected: Vec<(Vec<char>, bool)> = expected.into_iter().map(|(text, rtl)| (u(text), rtl)).collect();
            assert_eq!(runs, expected, "{text:?}");
        }
    }

    #[test]
    fn blocks_keep_their_order_in_right_to_left_runs() {
        // "XY" stands for glyphs that a shaper already laid out right to
        // left. Bidi sees them as Hebrew letters, and moves them without
        // reversing them.
        let input = styled(u("XY Erbil"), vec![0, 0, 1, 1, 1, 1, 1, 1]);
        let lines = reorder_styled_vec(&input, &[], &u("אא Erbil"), &[true, false]);
        assert_eq!(lines, [styled(u("Erbil XY"), vec![1, 1, 1, 1, 1, 1, 0, 0])]);
    }

    #[test]
    fn block_at_the_start_of_a_run_takes_only_its_own_text() {
        // The run "-XY" reads right to left, and its first character, "-",
        // is not part of the block.
        let input = styled(u("-XY"), vec![0, 1, 1]);
        let lines = reorder_styled_vec(&input, &[], &u("-אא"), &[false, true]);
        assert_eq!(lines, [styled(u("XY-"), vec![1, 1, 0])]);
    }

    #[test]
    fn ascii_fast_path_matches_unicode_bidi_classes() {
        for b in 0_u8..=127 {
            let c = char::from(b);
            let scan = scan_ltr(&[c]);
            assert!(scan.pure_ltr, "ASCII U+{b:04X} should be pure LTR");
            assert!(!scan.has_controls, "ASCII U+{b:04X} should not be a bidi control");
            assert_eq!(
                scan.has_paragraph_sep,
                bidi_tables::bidi_class(c) == BidiClass::B,
                "ASCII U+{b:04X} paragraph separator mismatch",
            );
        }
    }

    #[test]
    fn starts_right_to_left_at_the_first_strong_character() {
        assert!(!starts_right_to_left(&u("1 abc שלום")));
        assert!(starts_right_to_left(&u("1 שלום abc")));
        assert!(starts_right_to_left(&u("(سلام)")));
        // A supplementary letter (Adlam).
        assert!(starts_right_to_left(&u("\u{1E900}")));
        assert!(!starts_right_to_left(&u("123 !?")));
    }

    #[test]
    fn runs_are_written_without_controls_and_rtl_runs_reversed_and_mirrored() {
        // (run, right to left, written)
        let cases = [
            ("א<ב(ג", true, "ג)ב>א"),
            ("א\u{1E900}ב", true, "ב\u{1E900}א"),
            ("«≤a»", true, "«a≥»"),
            ("a\u{200D}b\u{202A}c\u{2069}(\u{200F}", false, "abc("),
        ];
        for (run, rtl, expected) in cases {
            let mut out = Vec::new();
            write_run(&u(run), rtl, &mut out);
            assert_eq!(out, u(expected), "{run:?}");
        }
    }

    #[test]
    fn mirroring_table_is_sorted_and_symmetric() {
        assert!(BIDI_MIRRORING_GLYPH.windows(2).all(|w| w[0].0 < w[1].0));
        for &(from, to) in &BIDI_MIRRORING_GLYPH {
            let (from, to) = (char::from_u32(from.into()).unwrap(), char::from_u32(to.into()).unwrap());
            assert_eq!(mirror(to), from, "U+{:04X}", u32::from(from));
        }
    }
}
