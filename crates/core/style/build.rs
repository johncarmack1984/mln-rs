//! Generates compact packed `General_Category` range tables into
//! `OUT_DIR/i18n_tables.rs` from `unicode-properties`, so target binaries don't
//! link the full 41 KiB 30-category table for the six category sets
//! `mln_style::i18n` and `mln_engine` query.

use std::fmt::Write as _;
use std::path::PathBuf;

use unicode_properties::{GeneralCategory, GeneralCategoryGroup, UnicodeGeneralCategory};

/// Maximum span length representable in the low 8 bits (`(start << 8) | (len - 1)`).
const MAX_PACKED_LEN: u32 = 256;

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    emit_opt_speed_cfg();

    let mut decimal_numbers = Vec::new();
    let mut punctuation_or_symbols = Vec::new();
    let mut nonspacing_marks = Vec::new();
    let mut spacing_marks = Vec::new();
    let mut enclosing_marks = Vec::new();
    let mut format_chars = Vec::new();

    for cp in 0_u32..=0x10_FFFF {
        let Some(c) = char::from_u32(cp) else {
            continue;
        };
        let target: &mut Vec<(u32, u32)> = match c.general_category() {
            GeneralCategory::DecimalNumber => &mut decimal_numbers,
            GeneralCategory::NonspacingMark => &mut nonspacing_marks,
            GeneralCategory::SpacingMark => &mut spacing_marks,
            GeneralCategory::EnclosingMark => &mut enclosing_marks,
            GeneralCategory::Format => &mut format_chars,
            _ if matches!(
                c.general_category_group(),
                GeneralCategoryGroup::Punctuation | GeneralCategoryGroup::Symbol
            ) =>
            {
                &mut punctuation_or_symbols
            }
            _ => continue,
        };
        if let Some(last) = target.last_mut()
            && cp == last.1 + 1
        {
            last.1 = cp;
        } else {
            target.push((cp, cp));
        }
    }

    let mut out = String::new();
    write_packed_table(&mut out, "DECIMAL_NUMBERS", &decimal_numbers);
    write_packed_table(&mut out, "PUNCTUATION_OR_SYMBOLS", &punctuation_or_symbols);
    write_packed_table(&mut out, "NONSPACING_MARKS", &nonspacing_marks);
    write_packed_table(&mut out, "SPACING_MARKS", &spacing_marks);
    write_packed_table(&mut out, "ENCLOSING_MARKS", &enclosing_marks);
    write_packed_table(&mut out, "FORMAT_CHARS", &format_chars);

    let out_dir = PathBuf::from(std::env::var_os("OUT_DIR").expect("OUT_DIR set by Cargo"));
    std::fs::write(out_dir.join("i18n_tables.rs"), out).expect("write i18n_tables.rs");
}

fn write_packed_table(out: &mut String, name: &str, ranges: &[(u32, u32)]) {
    let mut packed = Vec::new();
    for &(lo, hi) in ranges {
        let mut cur = lo;
        while cur <= hi {
            let chunk = (hi - cur + 1).min(MAX_PACKED_LEN);
            packed.push((cur << 8) | (chunk - 1));
            cur += chunk;
        }
    }
    let _ = writeln!(out, "pub(super) static {name}: [u32; {}] = [", packed.len());
    for entry in packed {
        let _ = writeln!(out, "    0x{:04x}_{:04x},", entry >> 16, entry & 0xFFFF);
    }
    out.push_str("];\n");
}

/// Enables `cfg(mln_opt_speed)` under `opt-level = "s" | "z"` on `rustc` 1.101+,
/// where `#[optimize(speed)]` is stable.
fn emit_opt_speed_cfg() {
    println!("cargo::rustc-check-cfg=cfg(mln_opt_speed)");
    println!("cargo::rerun-if-env-changed=OPT_LEVEL");
    if !matches!(std::env::var("OPT_LEVEL").as_deref(), Ok("s" | "z")) {
        return;
    }
    let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
    let Ok(out) = std::process::Command::new(rustc).arg("--version").output() else {
        return;
    };
    let ver = String::from_utf8_lossy(&out.stdout);
    let mut nums = ver.split_whitespace().nth(1).unwrap_or_default().split('.').filter_map(|p| p.parse::<u32>().ok());
    if let (Some(major), Some(minor)) = (nums.next(), nums.next())
        && (major, minor) >= (1, 101)
    {
        println!("cargo::rustc-cfg=mln_opt_speed");
    }
}
