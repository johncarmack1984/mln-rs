//! Header-only inspection of SFNT (`.ttf`/`.otf`), TrueType Collection
//! (`.ttc`), WOFF 1.0 (`.woff`), and WOFF 2.0 (`.woff2`) font containers.
//!
//! All four formats store their table directory uncompressed at the start of
//! the file, so a browser host can detect color tables (`COLR`, `sbix`, `CBDT`),
//! OpenType substitution (`GSUB`), and variable axes (`fvar`) without
//! decompressing table payloads or downloading the WebAssembly shaper module.

/// Table-presence summary extracted from a font container's directory.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct FontTables {
    /// Font contains `COLR`, `sbix`, or `CBDT` color glyph tables.
    pub(crate) has_color: bool,
    /// Font contains an OpenType `GSUB` substitution table.
    pub(crate) has_gsub: bool,
    /// Font contains an OpenType `fvar` variable-axis table.
    pub(crate) has_fvar: bool,
}

impl FontTables {
    fn record_tag(&mut self, tag: [u8; 4]) {
        match &tag {
            b"COLR" | b"sbix" | b"CBDT" => self.has_color = true,
            b"GSUB" => self.has_gsub = true,
            b"fvar" => self.has_fvar = true,
            _ => {}
        }
    }
}

/// Inspects the table directory of `data` (at `face_index` for TTC collections)
/// without decompressing any table payloads.
///
/// Returns `None` if `data` does not start with a recognized, well-formed
/// container header.
#[must_use]
pub(crate) fn inspect_font_tables(data: &[u8], face_index: u32) -> Option<FontTables> {
    let magic: [u8; 4] = data.get(..4)?.try_into().ok()?;
    match &magic {
        b"\x00\x01\x00\x00" | b"OTTO" | b"true" | b"typ1" => inspect_sfnt(data, 0),
        b"ttcf" => inspect_ttc(data, face_index),
        b"wOFF" => inspect_woff1(data),
        b"wOF2" => inspect_woff2(data),
        _ => None,
    }
}

fn read_u16(data: &[u8], offset: usize) -> Option<u16> {
    Some(u16::from_be_bytes(data.get(offset..offset.checked_add(2)?)?.try_into().ok()?))
}

fn read_u32(data: &[u8], offset: usize) -> Option<u32> {
    Some(u32::from_be_bytes(data.get(offset..offset.checked_add(4)?)?.try_into().ok()?))
}

fn inspect_sfnt(data: &[u8], base: usize) -> Option<FontTables> {
    let num_tables = usize::from(read_u16(data, base.checked_add(4)?)?);
    let records_start = base.checked_add(12)?;
    let records_end = records_start.checked_add(num_tables.checked_mul(16)?)?;
    if records_end > data.len() {
        return None;
    }
    let mut tables = FontTables::default();
    for i in 0..num_tables {
        let off = records_start + i * 16;
        let tag: [u8; 4] = data.get(off..off + 4)?.try_into().ok()?;
        tables.record_tag(tag);
    }
    Some(tables)
}

fn inspect_ttc(data: &[u8], face_index: u32) -> Option<FontTables> {
    let num_fonts = read_u32(data, 8)?;
    if face_index >= num_fonts {
        return None;
    }
    let entry_off = 12usize.checked_add((face_index as usize).checked_mul(4)?)?;
    let sfnt_offset = read_u32(data, entry_off)? as usize;
    inspect_sfnt(data, sfnt_offset)
}

fn inspect_woff1(data: &[u8]) -> Option<FontTables> {
    let num_tables = usize::from(read_u16(data, 12)?);
    let records_start = 44usize;
    let records_end = records_start.checked_add(num_tables.checked_mul(20)?)?;
    if records_end > data.len() {
        return None;
    }
    let mut tables = FontTables::default();
    for i in 0..num_tables {
        let off = records_start + i * 20;
        let tag: [u8; 4] = data.get(off..off + 4)?.try_into().ok()?;
        tables.record_tag(tag);
    }
    Some(tables)
}

/// WOFF 2.0 known table tag indices (W3C WOFF File Format 2.0, Table 1).
const WOFF2_TAG_HMTX: u8 = 3;
const WOFF2_TAG_GLYF: u8 = 10;
const WOFF2_TAG_LOCA: u8 = 11;
const WOFF2_TAG_GSUB: u8 = 28;
const WOFF2_TAG_CBDT: u8 = 32;
const WOFF2_TAG_COLR: u8 = 34;
const WOFF2_TAG_SBIX: u8 = 37;
const WOFF2_TAG_FVAR: u8 = 47;
const WOFF2_TAG_CUSTOM: u8 = 63;

/// Reads a WOFF2 `UIntBase128` value, advancing `pos`.
fn read_uint_base128(data: &[u8], pos: &mut usize) -> Option<u32> {
    let mut accum: u32 = 0;
    for i in 0..5 {
        let byte = *data.get(*pos)?;
        *pos += 1;
        // Leading zero is invalid per WOFF2 spec.
        if i == 0 && byte == 0x80 {
            return None;
        }
        if (accum & 0xFE00_0000) != 0 {
            return None;
        }
        accum = (accum << 7) | u32::from(byte & 0x7F);
        if (byte & 0x80) == 0 {
            return Some(accum);
        }
    }
    None
}

fn inspect_woff2(data: &[u8]) -> Option<FontTables> {
    // WOFF2 header is 48 bytes; `numTables` is at offset 12.
    if data.len() < 48 {
        return None;
    }
    let num_tables = usize::from(read_u16(data, 12)?);
    let mut pos = 48usize;
    let mut tables = FontTables::default();
    for _ in 0..num_tables {
        let flags = *data.get(pos)?;
        pos += 1;
        let known_tag = flags & 0x3F;
        let transform_version = (flags >> 6) & 0x03;
        match known_tag {
            WOFF2_TAG_CUSTOM => {
                let tag: [u8; 4] = data.get(pos..pos.checked_add(4)?)?.try_into().ok()?;
                pos += 4;
                tables.record_tag(tag);
            }
            WOFF2_TAG_COLR | WOFF2_TAG_SBIX | WOFF2_TAG_CBDT => tables.has_color = true,
            WOFF2_TAG_GSUB => tables.has_gsub = true,
            WOFF2_TAG_FVAR => tables.has_fvar = true,
            _ => {}
        }
        // origLength
        let _orig_len = read_uint_base128(data, &mut pos)?;
        // Per WOFF2 spec §5.1, `transformLength` is present when:
        // - `glyf` or `loca` has transformVersion == 0, OR
        // - `hmtx` has transformVersion == 1, OR
        // - any other table has transformVersion != 0.
        let has_transform_len = match known_tag {
            WOFF2_TAG_GLYF | WOFF2_TAG_LOCA => transform_version == 0,
            WOFF2_TAG_HMTX => transform_version == 1,
            _ => transform_version != 0,
        };
        if has_transform_len {
            let _transform_len = read_uint_base128(data, &mut pos)?;
        }
    }
    Some(tables)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(name: &str) -> Vec<u8> {
        let manifest_dir = std::env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR must be set");
        let path = std::path::Path::new(&manifest_dir).join("tests/fixtures").join(name);
        std::fs::read(&path).unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()))
    }

    #[test]
    fn detects_color_and_gsub_across_containers() {
        // Monochrome TTF/WOFF/WOFF2 with GSUB (Khmer)
        for name in ["khmer.ttf", "khmer.woff", "khmer.woff2"] {
            let tables = inspect_font_tables(&fixture(name), 0).expect(name);
            assert!(!tables.has_color, "{name} should not have color tables");
            assert!(tables.has_gsub, "{name} should have GSUB");
        }
        // COLR, CBDT, sbix fixtures
        for name in ["colr-palettes.ttf", "colr-clip.ttf", "cbdt.ttf", "sbix-large.ttf"] {
            let tables = inspect_font_tables(&fixture(name), 0).expect(name);
            assert!(tables.has_color, "{name} should detect color tables");
        }
        // Serbian localized forms (GSUB locl, monochrome)
        let serbian = inspect_font_tables(&fixture("serbian-forms.ttf"), 0).expect("serbian-forms.ttf");
        assert!(!serbian.has_color);
        assert!(serbian.has_gsub);

        // CFF OTF without color
        let otf = inspect_font_tables(&fixture("cjk-400.otf"), 0).expect("cjk-400.otf");
        assert!(!otf.has_color);
    }

    #[test]
    fn rejects_invalid_or_truncated_headers() {
        assert_eq!(inspect_font_tables(&[], 0), None);
        assert_eq!(inspect_font_tables(b"nope", 0), None);
        assert_eq!(inspect_font_tables(b"wOF2short", 0), None);
        assert_eq!(inspect_font_tables(b"wOFFshort", 0), None);
    }
}
