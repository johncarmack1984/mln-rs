// The block tables cover the Basic Multilingual Plane: a character beyond it
// is in none of them.

mod i18n_tables {
    include!(concat!(env!("OUT_DIR"), "/i18n_tables.rs"));
}

use i18n_tables::{
    DECIMAL_NUMBERS, ENCLOSING_MARKS, FORMAT_CHARS, NONSPACING_MARKS, PUNCTUATION_OR_SYMBOLS, SPACING_MARKS,
};

/// Whether `chr` falls within a sorted table of packed `(start << 8) | (len - 1)`
/// inclusive Unicode ranges.
#[inline]
fn in_packed_ranges(table: &[u32], chr: char) -> bool {
    let cp = u32::from(chr);
    table
        .binary_search_by(|&entry| {
            let lo = entry >> 8;
            let hi = lo + (entry & 0xFF);
            if cp < lo {
                std::cmp::Ordering::Greater
            } else if cp > hi {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Equal
            }
        })
        .is_ok()
}

/// Whether `chr` falls within a sorted table of packed `(lo << 16) | hi`
/// inclusive BMP ranges.
fn in_bmp_ranges(table: &[u32], chr: char) -> bool {
    let cp = u32::from(chr);
    if cp > 0xFFFF {
        return false;
    }
    table
        .binary_search_by(|&entry| {
            let lo = entry >> 16;
            let hi = entry & 0xFFFF;
            if cp < lo {
                std::cmp::Ordering::Greater
            } else if cp > hi {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Equal
            }
        })
        .is_ok()
}

/// Conservative BMP ranges expected to have fixed sizes and advances for local
/// ideograph glyph generation (`(lo << 16) | hi`).
static FIXED_WIDTH_GLYPHS: [u32; 17] = [
    0x02EA_02EB,
    0x1100_11FF,
    0x2E80_2FDF,
    0x3000_30FF,
    0x3105_312F,
    0x3131_318E,
    0x31A0_4DBF,
    0x4E00_A48C,
    0xA490_A4C6,
    0xA960_A97C,
    0xAC00_D7C6,
    0xD7CB_D7FB,
    0xF900_FA6D,
    0xFA70_FAD9,
    0xFE10_FE1F,
    0xFE30_FE4F,
    0xFF00_FFEF,
];

/// BMP characters with upright vertical orientation (`(lo << 16) | hi`).
static UPRIGHT_VERTICAL_ORIENTATION: [u32; 27] = [
    0x02EA_02EB,
    0x1100_11FF,
    0x1400_167F,
    0x18B0_18FF,
    0x2E80_2FDF,
    0x2FF0_3007,
    0x3012_3013,
    0x3020_302F,
    0x3031_30FB,
    0x30FD_A4CF,
    0xA960_A97F,
    0xAC00_D7FF,
    0xF900_FAFF,
    0xFE10_FE1F,
    0xFE30_FE48,
    0xFE50_FE57,
    0xFE5F_FE62,
    0xFE67_FE6F,
    0xFF00_FF07,
    0xFF0A_FF0C,
    0xFF0E_FF19,
    0xFF1F_FF3A,
    0xFF3C_FF3C,
    0xFF3E_FF3E,
    0xFF40_FF5A,
    0xFFE0_FFE2,
    0xFFE4_FFE7,
];

/// BMP characters with upright or neutral vertical orientation (`(lo << 16) | hi`).
static NON_ROTATED_VERTICAL_ORIENTATION: [u32; 45] = [
    0x00A7_00A7,
    0x00A9_00A9,
    0x00AE_00AE,
    0x00B1_00B1,
    0x00BC_00BE,
    0x00D7_00D7,
    0x00F7_00F7,
    0x02EA_02EB,
    0x1100_11FF,
    0x1400_167F,
    0x18B0_18FF,
    0x2016_2016,
    0x2020_2021,
    0x2030_2031,
    0x203B_203C,
    0x2042_2042,
    0x2047_2049,
    0x2051_2051,
    0x2100_218F,
    0x221E_221E,
    0x2234_2235,
    0x2300_2307,
    0x230C_231F,
    0x2324_2328,
    0x232B_232B,
    0x237D_239A,
    0x23BE_23CD,
    0x23CF_23CF,
    0x23D1_23DB,
    0x23E2_24FF,
    0x25A0_25FF,
    0x2700_2767,
    0x2776_2793,
    0x2B12_2B2F,
    0x2B50_2B59,
    0x2BB8_2BEB,
    0x2E80_2FDF,
    0x2FF0_A4CF,
    0xA960_A97F,
    0xAC00_D7FF,
    0xE000_FAFF,
    0xFE10_FE1F,
    0xFE30_FE6F,
    0xFF00_FFEF,
    0xFFFC_FFFD,
];

/// The vertical form of each punctuation character, sorted by key.
static VERTICAL_PUNCTUATION: [(char, char); 83] = [
    ('\u{0021}', '\u{FE15}'), // ! ︕
    ('\u{0023}', '\u{FF03}'), // # ＃
    ('\u{0024}', '\u{FF04}'), // $ ＄
    ('\u{0025}', '\u{FF05}'), // % ％
    ('\u{0026}', '\u{FF06}'), // & ＆
    ('\u{0028}', '\u{FE35}'), // ( ︵
    ('\u{0029}', '\u{FE36}'), // ) ︶
    ('\u{002A}', '\u{FF0A}'), // * ＊
    ('\u{002B}', '\u{FF0B}'), // + ＋
    ('\u{002C}', '\u{FE10}'), // , ︐
    ('\u{002D}', '\u{FE32}'), // - ︲
    ('\u{002E}', '\u{30FB}'), // . ・
    ('\u{002F}', '\u{FF0F}'), // / ／
    ('\u{003A}', '\u{FE13}'), // : ︓
    ('\u{003B}', '\u{FE14}'), // ; ︔
    ('\u{003C}', '\u{FE3F}'), // < ︿
    ('\u{003D}', '\u{FF1D}'), // = ＝
    ('\u{003E}', '\u{FE40}'), // > ﹀
    ('\u{003F}', '\u{FE16}'), // ? ︖
    ('\u{0040}', '\u{FF20}'), // @ ＠
    ('\u{005B}', '\u{FE47}'), // [ ﹇
    ('\u{005C}', '\u{FF3C}'), // \ ＼
    ('\u{005D}', '\u{FE48}'), // ] ﹈
    ('\u{005E}', '\u{FF3E}'), // ^ ＾
    ('\u{005F}', '\u{FE33}'), // _ ︳
    ('\u{0060}', '\u{FF40}'), // ` ｀
    ('\u{007B}', '\u{FE37}'), // { ︷
    ('\u{007C}', '\u{2015}'), // | ―
    ('\u{007D}', '\u{FE38}'), // } ︸
    ('\u{007E}', '\u{FF5E}'), // ~ ～
    ('\u{00A2}', '\u{FFE0}'), // ¢ ￠
    ('\u{00A3}', '\u{FFE1}'), // £ ￡
    ('\u{00A5}', '\u{FFE5}'), // ¥ ￥
    ('\u{00A6}', '\u{FFE4}'), // ¦ ￤
    ('\u{00AC}', '\u{FFE2}'), // ¬ ￢
    ('\u{00AF}', '\u{FFE3}'), // ¯ ￣
    ('\u{2013}', '\u{FE32}'), // – ︲
    ('\u{2014}', '\u{FE31}'), // — ︱
    ('\u{2018}', '\u{FE43}'), // ‘ ﹃
    ('\u{2019}', '\u{FE44}'), // ’ ﹄
    ('\u{201C}', '\u{FE41}'), // “ ﹁
    ('\u{201D}', '\u{FE42}'), // ” ﹂
    ('\u{2026}', '\u{FE19}'), // … ︙
    ('\u{2027}', '\u{30FB}'), // ‧ ・
    ('\u{20A9}', '\u{FFE6}'), // ₩ ￦
    ('\u{3001}', '\u{FE11}'), // 、 ︑
    ('\u{3002}', '\u{FE12}'), // 。 ︒
    ('\u{3008}', '\u{FE3F}'), // 〈 ︿
    ('\u{3009}', '\u{FE40}'), // 〉 ﹀
    ('\u{300A}', '\u{FE3D}'), // 《 ︽
    ('\u{300B}', '\u{FE3E}'), // 》 ︾
    ('\u{300C}', '\u{FE41}'), // 「 ﹁
    ('\u{300D}', '\u{FE42}'), // 」 ﹂
    ('\u{300E}', '\u{FE43}'), // 『 ﹃
    ('\u{300F}', '\u{FE44}'), // 』 ﹄
    ('\u{3010}', '\u{FE3B}'), // 【 ︻
    ('\u{3011}', '\u{FE3C}'), // 】 ︼
    ('\u{3014}', '\u{FE39}'), // 〔 ︹
    ('\u{3015}', '\u{FE3A}'), // 〕 ︺
    ('\u{3016}', '\u{FE17}'), // 〖 ︗
    ('\u{3017}', '\u{FE18}'), // 〗 ︘
    ('\u{FF01}', '\u{FE15}'), // ！ ︕
    ('\u{FF08}', '\u{FE35}'), // （ ︵
    ('\u{FF09}', '\u{FE36}'), // ） ︶
    ('\u{FF0C}', '\u{FE10}'), // ， ︐
    ('\u{FF0D}', '\u{FE32}'), // － ︲
    ('\u{FF0E}', '\u{30FB}'), // ． ・
    ('\u{FF1A}', '\u{FE13}'), // ： ︓
    ('\u{FF1B}', '\u{FE14}'), // ； ︔
    ('\u{FF1C}', '\u{FE3F}'), // ＜ ︿
    ('\u{FF1E}', '\u{FE40}'), // ＞ ﹀
    ('\u{FF1F}', '\u{FE16}'), // ？ ︖
    ('\u{FF3B}', '\u{FE47}'), // ［ ﹇
    ('\u{FF3D}', '\u{FE48}'), // ］ ﹈
    ('\u{FF3F}', '\u{FE33}'), // ＿ ︳
    ('\u{FF5B}', '\u{FE37}'), // ｛ ︷
    ('\u{FF5C}', '\u{2015}'), // ｜ ―
    ('\u{FF5D}', '\u{FE38}'), // ｝ ︸
    ('\u{FF5F}', '\u{FE35}'), // ｟ ︵
    ('\u{FF60}', '\u{FE36}'), // ｠ ︶
    ('\u{FF61}', '\u{FE12}'), // ｡ ︒
    ('\u{FF62}', '\u{FE41}'), // ｢ ﹁
    ('\u{FF63}', '\u{FE42}'), // ｣ ﹂
];

fn vertical_punctuation_get(chr: char) -> Option<char> {
    VERTICAL_PUNCTUATION.binary_search_by_key(&chr, |&(k, _)| k).ok().map(|i| VERTICAL_PUNCTUATION[i].1)
}

fn vertical_punctuation_contains(chr: char) -> bool {
    vertical_punctuation_get(chr).is_some()
}

/// Returns whether the given string can be displayed with letter-spacing.
/// False for Arabic scripts, where letter-spacing will break ligatures.
#[must_use]
pub fn allows_letter_spacing(string: &[char]) -> bool {
    string.iter().all(|&c| !is_char_in_complex_shaping_script(c))
}

/// Conservative set of characters expected to have relatively fixed sizes
/// and advances.
#[must_use]
pub fn allows_fixed_width_glyph_generation(chr: char) -> bool {
    // Ranges in the BMP alone: glyph PBFs, and so the glyphs generated in
    // their place, cover only the BMP.
    in_bmp_ranges(&FIXED_WIDTH_GLYPHS, chr)
}

/// Returns whether the whole 256-codepoint glyph range that starts at
/// `range_start` can be generated locally. Use this for range-level decisions
/// because some ranges are mixed. Code points past U+FFFF wrap around, and
/// surrogates can't be generated.
#[must_use]
pub fn glyph_range_is_entirely_locally_generated(range_start: u16) -> bool {
    // Some ranges (notably 0xFF00, where Halfwidth/Fullwidth Forms ends at
    // 0xFFEF and the Specials block continues to 0xFFFD) mix locally-rendered
    // and non-local codepoints, so it is not safe to infer the whole range
    // from the first codepoint alone.
    const GLYPHS_PER_RANGE: u16 = 256;
    (0..GLYPHS_PER_RANGE).all(|offset| {
        char::from_u32(u32::from(range_start) + u32::from(offset)).is_some_and(allows_fixed_width_glyph_generation)
    })
}

/// Returns true if the given Unicode codepoint identifies a character with
/// upright orientation.
///
/// A character has upright orientation if it is drawn upright (unrotated)
/// whether the line is oriented horizontally or vertically, even if both
/// adjacent characters can be rotated. For example, a Chinese character is
/// always drawn upright. An uprightly oriented character causes an adjacent
/// “neutral” character to be drawn upright as well.
#[must_use]
pub fn has_upright_vertical_orientation(chr: char) -> bool {
    in_bmp_ranges(&UPRIGHT_VERTICAL_ORIENTATION, chr)
}

/// Returns true if the given Unicode codepoint identifies a character with
/// rotated orientation.
#[must_use]
fn has_rotated_vertical_orientation(chr: char) -> bool {
    !in_bmp_ranges(&NON_ROTATED_VERTICAL_ORIENTATION, chr)
}

/// Returns a copy of the given string with punctuation characters replaced
/// with their vertical forms wherever applicable.
///
/// Replaces "horizontal" with "vertical" punctuation in place. Does not
/// re-order or change length of string (`TaggedString::verticalizePunctuation`
/// depends on this behavior). A NUL neighbor counts as no neighbor.
#[must_use]
pub fn verticalize_punctuation_str(input: &[char]) -> Vec<char> {
    // A neighbor allows the replacement unless it is rotated and has no
    // vertical form of its own.
    let allows = |neighbor: Option<&char>| {
        neighbor.is_none_or(|&c| c == '\0' || !has_rotated_vertical_orientation(c) || vertical_punctuation_contains(c))
    };
    (0..input.len())
        .map(|i| {
            let can_replace_punctuation = allows(input.get(i + 1)) && allows(i.checked_sub(1).map(|i| &input[i]));
            can_replace_punctuation.then(|| verticalize_punctuation(input[i])).flatten().unwrap_or(input[i])
        })
        .collect()
}

/// Returns the form of the given character appropriate for vertical text:
/// the character’s specialized vertical form, if it has one.
#[must_use]
pub fn verticalize_punctuation(chr: char) -> Option<char> {
    vertical_punctuation_get(chr)
}

/// Whether `chr` is in a script that glyph PBFs can render legibly without
/// OpenType shaping.
///
/// Glyph PBFs hold one BMP bitmap per code point and apply no `GSUB`/`GPOS`
/// rules, so this allowlists only the BMP scripts and common ranges that render
/// legibly one code point at a time (plus Arabic, whose joining forms
/// `mln_engine` shapes into presentation forms). Combining marks, characters
/// outside the BMP, and scripts that require shaping (Indic, Sinhala, Thai,
/// Lao, Tibetan, Myanmar, Khmer, Javanese, Thaana, Syriac, Mongolian, etc.)
/// return `false` so that font faces or system fonts shape them instead.
#[must_use]
pub fn char_in_supported_script(chr: char) -> bool {
    if u32::from(chr) > 0xFFFF || is_mark(chr) {
        return false;
    }
    matches!(
        chr,
        // Basic Latin through Armenian, Hebrew, and Arabic (with Supplement
        // and Extended-A; combining marks are excluded above).
        '\u{0000}'..='\u{06FF}'
            | '\u{0750}'..='\u{077F}'
            | '\u{08A0}'..='\u{08FF}'
            // Georgian, Ethiopic, Cherokee, Canadian Aboriginal Syllabics,
            // Ogham, and Runic.
            | '\u{10A0}'..='\u{10FF}'
            | '\u{1200}'..='\u{16FF}'
            | '\u{18B0}'..='\u{18FF}'
            // Georgian Extended, Phonetic Extensions, Latin Extended
            // Additional, and Greek Extended.
            | '\u{1C90}'..='\u{1CBF}'
            | '\u{1D00}'..='\u{1FFF}'
            // General Punctuation through Dingbats, Glagolitic, Latin-C,
            // Coptic, Georgian Supplement, Tifinagh, Ethiopic Extended, CJK,
            // Kana, Bopomofo, Yi, Lisu, Vai, Cyrillic-B, Bamum, and Latin-D.
            | '\u{2000}'..='\u{A7FF}'
            // Ethiopic Extended-A, Latin Extended-E, and Cherokee Supplement.
            | '\u{AB00}'..='\u{ABBF}'
            // Precomposed Hangul Syllables.
            | '\u{AC00}'..='\u{D7AF}'
            // Private Use Area (inline image placeholders), CJK Compatibility,
            // Presentation Forms, Vertical Forms, Halfwidth/Fullwidth, and
            // Specials.
            | '\u{E000}'..='\u{FFFF}'
    )
}

/// Whether every character of `input` is in a supported script.
pub fn is_string_in_supported_script(input: &str) -> bool {
    input.chars().all(char_in_supported_script)
}

#[must_use]
pub fn is_char_in_complex_shaping_script(chr: char) -> bool {
    matches!(
        chr,
        '\u{0600}'..='\u{06FF}'
            | '\u{0750}'..='\u{077F}'
            | '\u{08A0}'..='\u{08FF}'
            | '\u{FB50}'..='\u{FDFF}'
            | '\u{FE70}'..='\u{FEFF}'
    )
}

#[must_use]
pub fn is_whitespace(chr: char) -> bool {
    chr == '\u{0020}'
        || chr == '\u{0009}'
        || chr == '\u{000A}'
        || chr == '\u{000B}'
        || chr == '\u{000C}'
        || chr == '\u{000D}'
}

#[must_use]
pub fn is_digit(chr: char) -> bool {
    if chr.is_ascii() {
        return chr.is_ascii_digit();
    }
    in_packed_ranges(&DECIMAL_NUMBERS, chr)
}

#[must_use]
pub fn is_uppercase(chr: char) -> bool {
    // `char::is_uppercase` is the Unicode `Uppercase` property (`Lu | Other_Uppercase`).
    // Excluding the five `Other_Uppercase` ranges (Roman numerals and enclosed/squared
    // Latin capitals) leaves exact `General_Category=Uppercase_Letter` (`Lu`) without
    // shipping an extra table alongside std's already-linked `Uppercase` data.
    chr.is_uppercase()
        && !matches!(
            chr,
            '\u{2160}'..='\u{216F}'
                | '\u{24B6}'..='\u{24CF}'
                | '\u{1F130}'..='\u{1F149}'
                | '\u{1F150}'..='\u{1F169}'
                | '\u{1F170}'..='\u{1F189}'
        )
}

/// `(U_GET_GC_MASK(chr) & (U_GC_P_MASK | U_GC_S_MASK)) != 0`
/// (platform/default).
#[must_use]
pub fn is_punctuation_or_symbol(chr: char) -> bool {
    if chr.is_ascii() {
        return chr.is_ascii_punctuation();
    }
    in_packed_ranges(&PUNCTUATION_OR_SYMBOLS, chr)
}

/// Whether `chr` has the Unicode `Variation_Selector` property, so it selects
/// a variant of the character before it.
#[must_use]
pub fn is_variation_selector(chr: char) -> bool {
    matches!(chr, '\u{180B}'..='\u{180D}' | '\u{180F}' | '\u{FE00}'..='\u{FE0F}' | '\u{E0100}'..='\u{E01EF}')
}

/// Whether `chr` is Unicode whitespace that allows or forces a line break
/// (every `White_Space` character except non-breaking spaces).
#[must_use]
pub fn is_breaking_whitespace(chr: char) -> bool {
    chr.is_whitespace() && !matches!(chr, '\u{A0}' | '\u{2007}' | '\u{202F}')
}

/// Whether `chr` is drawn on its own rather than in a run that the device's
/// fonts shape: a space, dash, slash or parenthesis that a line may break
/// beside, or CJK text, which may break between any two characters or stand
/// upright in vertical text. Such a character loses no shaping drawn one at a
/// time.
#[must_use]
pub fn breaks_or_stands_upright(chr: char) -> bool {
    char_in_supported_script(chr)
        && (is_breaking_whitespace(chr)
            || matches!(
                chr,
                '&' | '(' | ')' | '+' | '-' | '/' | '\u{AD}' | '\u{B7}' | '\u{200B}' | '\u{2010}' | '\u{2013}'
                    | '\u{2027}'
                    // CJK radicals through CJK Unified Ideographs, Yi, CJK
                    // Compatibility Ideographs, Vertical Forms, CJK Compatibility
                    // Forms, and Halfwidth and Fullwidth Forms.
                    | '\u{2E80}'..='\u{A4CF}' | '\u{F900}'..='\u{FAFF}' | '\u{FE10}'..='\u{FE1F}'
                    | '\u{FE30}'..='\u{FE4F}' | '\u{FF00}'..='\u{FFEF}'
            )
            || has_upright_vertical_orientation(chr))
}

/// Whether `chr` is a Unicode nonspacing combining mark (`Mn`).
#[must_use]
pub fn is_nonspacing_mark(chr: char) -> bool {
    if chr < '\u{0300}' {
        return false;
    }
    in_packed_ranges(&NONSPACING_MARKS, chr)
}

/// Whether `chr` is a Unicode enclosing combining mark (`Me`).
#[must_use]
pub fn is_enclosing_mark(chr: char) -> bool {
    if chr < '\u{0488}' {
        return false;
    }
    in_packed_ranges(&ENCLOSING_MARKS, chr)
}

/// Whether `chr` is a Unicode combining mark (`Mn`, `Mc` or `Me`).
#[must_use]
pub fn is_mark(chr: char) -> bool {
    if chr < '\u{0300}' {
        return false;
    }
    is_nonspacing_mark(chr) || in_packed_ranges(&SPACING_MARKS, chr) || is_enclosing_mark(chr)
}

/// Whether `chr` is a Unicode format character (`Cf`).
#[must_use]
pub fn is_format(chr: char) -> bool {
    if chr < '\u{00AD}' {
        return false;
    }
    in_packed_ranges(&FORMAT_CHARS, chr)
}

/// Whether `chr` belongs with the character before it, so that the font
/// that draws that one draws it too: a mark, or a joiner or non-joiner.
#[must_use]
pub fn extends_previous(chr: char) -> bool {
    is_mark(chr) || matches!(chr, '\u{200C}' | '\u{200D}')
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vertical_punctuation_maps_through_a_sorted_table() {
        assert!(VERTICAL_PUNCTUATION.windows(2).all(|w| w[0].0 < w[1].0));
        assert_eq!(verticalize_punctuation('('), Some('\u{FE35}'));
        assert_eq!(verticalize_punctuation('\u{FF63}'), Some('\u{FE42}'));
        assert_eq!(verticalize_punctuation('a'), None);
    }

    #[test]
    fn general_categories_cover_every_plane() {
        assert!(is_digit('7'));
        assert!(is_digit('٣'));
        assert!(!is_digit('A'));
        assert!(is_uppercase('A'));
        assert!(is_uppercase('М'));
        assert!(!is_uppercase('a'));
        assert!(is_punctuation_or_symbol('-'));
        assert!(is_punctuation_or_symbol('$'));
        assert!(!is_punctuation_or_symbol('a'));
        assert!(!is_punctuation_or_symbol('\u{FFFF}'));
        // Characters beyond the BMP have categories too.
        assert!(is_digit('\u{1D7CE}')); // MATHEMATICAL BOLD DIGIT ZERO
        assert!(is_uppercase('\u{10400}')); // DESERET CAPITAL LETTER LONG I
        assert!(!is_uppercase('\u{2160}')); // ROMAN NUMERAL ONE (Nl, Other_Uppercase)
        assert!(!is_uppercase('\u{24B6}')); // CIRCLED LATIN CAPITAL LETTER A (So, Other_Uppercase)
        assert!(is_punctuation_or_symbol('\u{1F600}'));
        assert!(is_nonspacing_mark('\u{0301}'));
        assert!(is_nonspacing_mark('\u{05C8}')); // Unicode 18.0 Mn
        assert!(is_nonspacing_mark('\u{1ACF}')); // Unicode 17.0 Mn
        assert!(is_nonspacing_mark('\u{10EFA}')); // Unicode 17.0 Mn
        assert!(is_nonspacing_mark('\u{E0100}'));
        assert!(!is_nonspacing_mark('\u{0903}')); // Devanagari sign visarga (Mc)
        assert!(is_mark('\u{0903}'));
        assert!(is_enclosing_mark('\u{20DD}'));
        assert!(is_mark('\u{20DD}'));
        assert!(is_format('\u{200E}')); // LRM
        assert!(!is_format(' '));
    }

    #[test]
    fn packed_category_tables_are_sorted_and_non_overlapping() {
        for table in [
            DECIMAL_NUMBERS.as_slice(),
            PUNCTUATION_OR_SYMBOLS.as_slice(),
            NONSPACING_MARKS.as_slice(),
            SPACING_MARKS.as_slice(),
            ENCLOSING_MARKS.as_slice(),
            FORMAT_CHARS.as_slice(),
        ] {
            for w in table.windows(2) {
                let prev_hi = (w[0] >> 8) + (w[0] & 0xFF);
                let next_lo = w[1] >> 8;
                assert!(prev_hi < next_lo, "unsorted or overlapping entry: {:#010x} before {:#010x}", w[0], w[1]);
            }
        }
        for table in [
            FIXED_WIDTH_GLYPHS.as_slice(),
            UPRIGHT_VERTICAL_ORIENTATION.as_slice(),
            NON_ROTATED_VERTICAL_ORIENTATION.as_slice(),
        ] {
            for w in table.windows(2) {
                let prev_hi = w[0] & 0xFFFF;
                let next_lo = w[1] >> 16;
                assert!(prev_hi < next_lo, "unsorted or overlapping BMP entry: {:#010x} before {:#010x}", w[0], w[1]);
            }
        }
        // ASCII fast paths agree with the tables for every ASCII byte.
        for b in 0_u8..=127 {
            let c = char::from(b);
            assert_eq!(is_digit(c), in_packed_ranges(&DECIMAL_NUMBERS, c), "U+{b:04X}");
            assert_eq!(is_punctuation_or_symbol(c), in_packed_ranges(&PUNCTUATION_OR_SYMBOLS, c), "U+{b:04X}");
            assert_eq!(is_nonspacing_mark(c), in_packed_ranges(&NONSPACING_MARKS, c), "U+{b:04X}");
            assert_eq!(is_enclosing_mark(c), in_packed_ranges(&ENCLOSING_MARKS, c), "U+{b:04X}");
            assert_eq!(is_format(c), in_packed_ranges(&FORMAT_CHARS, c), "U+{b:04X}");
        }
    }

    #[test]
    fn verticalizes_punctuation_between_upright_neighbors() {
        let s = |s: &str| s.chars().collect::<Vec<char>>();
        assert_eq!(verticalize_punctuation_str(&s("中(中)")), s("中\u{FE35}中\u{FE36}"));
        // A rotated neighbor keeps it horizontal.
        assert_eq!(verticalize_punctuation_str(&s("a(b")), s("a(b"));
        assert_eq!(verticalize_punctuation_str(&s("(")), s("\u{FE35}"));
    }

    #[test]
    fn supported_script_allowlists_pbf_safe_scripts_only() {
        // Scripts and common characters glyph PBFs render one code point at a time.
        assert!(char_in_supported_script('A'));
        assert!(char_in_supported_script('é'));
        assert!(char_in_supported_script('ệ')); // Vietnamese precomposed (Latin Extended Additional)
        assert!(char_in_supported_script('Ω'));
        assert!(char_in_supported_script('Ж'));
        assert!(char_in_supported_script('Ա')); // Armenian
        assert!(char_in_supported_script('א')); // Hebrew (unpointed)
        assert!(char_in_supported_script('ع')); // Arabic (unpointed)
        assert!(char_in_supported_script('ა')); // Georgian
        assert!(char_in_supported_script('Ა')); // Georgian Extended
        assert!(char_in_supported_script('ሀ')); // Ethiopic
        assert!(char_in_supported_script('Ꭰ')); // Cherokee
        assert!(char_in_supported_script('ⴰ')); // Tifinagh
        assert!(char_in_supported_script('中')); // Han
        assert!(char_in_supported_script('あ')); // Hiragana
        assert!(char_in_supported_script('한')); // Hangul Syllable
        assert!(char_in_supported_script(' '));
        assert!(char_in_supported_script('\u{200B}')); // ZWSP
        assert!(char_in_supported_script('\u{200D}')); // ZWJ

        // Scripts requiring OpenType shaping.
        assert!(!char_in_supported_script('\u{0915}')); // Devanagari
        assert!(!char_in_supported_script('\u{0D9A}')); // Sinhala
        assert!(!char_in_supported_script('ก')); // Thai
        assert!(!char_in_supported_script('ກ')); // Lao
        assert!(!char_in_supported_script('\u{0F40}')); // Tibetan
        assert!(!char_in_supported_script('\u{1000}')); // Myanmar
        assert!(!char_in_supported_script('\u{1780}')); // Khmer
        assert!(!char_in_supported_script('\u{0710}')); // Syriac
        assert!(!char_in_supported_script('\u{0780}')); // Thaana
        assert!(!char_in_supported_script('\u{1820}')); // Mongolian
        assert!(!char_in_supported_script('\u{A984}')); // Javanese
        assert!(!char_in_supported_script('\u{1100}')); // Conjoining Hangul Jamo

        // Combining marks and non-BMP characters cannot be shaped by PBFs.
        assert!(!char_in_supported_script('\u{0301}')); // Latin combining acute
        assert!(!char_in_supported_script('\u{05B8}')); // Hebrew qamats
        assert!(!char_in_supported_script('\u{064E}')); // Arabic fatha
        assert!(!char_in_supported_script('\u{0E31}')); // Thai mai han-akat
        assert!(!char_in_supported_script('\u{1F600}')); // Non-BMP emoji
        assert!(!char_in_supported_script('\u{20000}')); // CJK Extension B
    }
}
