//! `unicode-tables <bidi-dir> <i18n-dir>`: writes the tables that `mln_style`
//! and `mln_engine` read from the Unicode Character Database:
//! `crates/core/style/src/i18n_tables.rs` (from `<i18n-dir>/DerivedGeneralCategory.txt`,
//! in `unicode-segmentation`/`harfrust`'s Unicode version) and
//! `crates/core/engine/src/text/{arabic_tables,bidi_mirroring}.rs` (from
//! `<bidi-dir>/{ArabicShaping,UnicodeData,BidiMirroring}.txt`, in
//! `unicode-bidi`'s Unicode version).
//! `mise run generate:unicode-tables` runs it on the files that `mise deps`
//! downloads.

mod arabic_shaping;
mod bidi_mirroring;
mod i18n;

use std::path::Path;
use std::process::ExitCode;

const USAGE: &str = "usage: unicode-tables <bidi-dir> <i18n-dir>

<bidi-dir> holds ArabicShaping.txt, UnicodeData.txt and BidiMirroring.txt of
unicode-bidi's Unicode version; <i18n-dir> holds DerivedGeneralCategory.txt of
unicode-segmentation's Unicode version.";

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("unicode-tables: {message}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (bidi_dir, i18n_dir) = match &args[..] {
        [bidi_dir, i18n_dir] if !bidi_dir.starts_with('-') && !i18n_dir.starts_with('-') => {
            (Path::new(bidi_dir), Path::new(i18n_dir))
        }
        _ => return Err(USAGE.into()),
    };
    let read = |dir: &Path, name: &str| {
        let path = dir.join(name);
        std::fs::read_to_string(&path).map_err(|error| format!("{}: {error}", path.display()))
    };
    let arabic_shaping_txt = read(bidi_dir, "ArabicShaping.txt")?;
    let bidi_mirroring_txt = read(bidi_dir, "BidiMirroring.txt")?;
    let unicode_data_txt = read(bidi_dir, "UnicodeData.txt")?;
    let derived_general_category_txt = read(i18n_dir, "DerivedGeneralCategory.txt")?;

    let i18n_tables = i18n::table(&derived_general_category_txt)?;
    let arabic_tables = arabic_shaping::table(&arabic_shaping_txt, &unicode_data_txt)?;
    let bidi_mirroring = bidi_mirroring::table(&bidi_mirroring_txt)?;

    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let outputs = [
        ("crates/core/style/src/i18n_tables.rs", i18n_tables),
        ("crates/core/engine/src/text/arabic_tables.rs", arabic_tables),
        ("crates/core/engine/src/text/bidi_mirroring.rs", bidi_mirroring),
    ];
    for (relative, table) in outputs {
        let path = root.join(relative);
        std::fs::write(&path, table).map_err(|error| format!("{}: {error}", path.display()))?;
    }
    Ok(())
}

/// The version that a UCD file's header line names, `# <name>-<version>.txt`,
/// if it's unicode-bidi's.
fn ucd_version(text: &str, name: &str) -> Result<String, String> {
    ucd_version_for(text, name, unicode_bidi::UNICODE_VERSION, "unicode-bidi", "unicode_version")
}

/// The version that a UCD file's header line names, `# <name>-<version>.txt`,
/// verified against `expected_version`.
fn ucd_version_for(
    text: &str,
    name: &str,
    expected_version: (u64, u64, u64),
    crate_name: &str,
    var_name: &str,
) -> Result<String, String> {
    let version = text
        .lines()
        .find_map(|line| line.strip_prefix("# ")?.strip_prefix(name)?.strip_prefix('-')?.strip_suffix(".txt"))
        .ok_or_else(|| format!("not a {name}.txt"))?;
    let (major, minor, update) = expected_version;
    let expected = format!("{major}.{minor}.{update}");
    if version != expected {
        return Err(format!(
            "{name}.txt is of Unicode {version}, not {crate_name}'s {expected}: set {var_name} in .config/mise/config.toml to it"
        ));
    }
    Ok(expected)
}

/// The fields of each line of a UCD file that holds data, without comments.
fn ucd_rows(text: &str) -> impl Iterator<Item = Vec<&str>> {
    text.lines().filter_map(|line| {
        let data = line.split_once('#').map_or(line, |(data, _)| data).trim();
        (!data.is_empty()).then(|| data.split(';').map(str::trim).collect())
    })
}

/// A code point that a UCD file writes in hexadecimal.
fn code_point(field: &str) -> Result<u32, String> {
    u32::from_str_radix(field, 16).map_err(|_| format!("{field:?} isn't a code point"))
}

/// The character as the tables store it.
fn bmp(c: u32) -> Result<u16, String> {
    u16::try_from(c).map_err(|_| format!("U+{c:04X} is outside the BMP"))
}
