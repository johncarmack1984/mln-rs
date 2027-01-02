//! WebAssembly module size analysis: function/crate attribution, name-section
//! stripping, and brotli compression sizing.
//!
//! The module needs its name section, which rustc writes and wasm-opt keeps
//! with `-g`. rustc writes demangled names there, with each crate's
//! disambiguator (`mln_style[0123abcd]::color::Color`). The report drops the
//! disambiguators, which differ between checkouts, so that functions match
//! across builds. A function counts toward the first crate in its name that
//! isn't the standard library, so `core::ptr::drop_in_place::<mln_engine::map::Map>`
//! counts toward `mln_engine`. Code that was inlined counts toward its caller,
//! and data segments, which hold every crate's constants, count as one item.
//! The name section, which the shipped module doesn't have, is left out, and
//! the module's total is also given compressed with brotli, as a server sends
//! it; compression doesn't split by crate.

use std::collections::BTreeMap;
use std::ops::Range;

use serde::{Deserialize, Serialize};
use wasmparser::{BinaryReader, Name, NameSectionReader, Parser, Payload, TypeRef};

use crate::SNAPSHOT_FORMAT;

/// Crates whose generic code counts toward the crate it's instantiated for.
const STD_CRATES: &[&str] = &["alloc", "compiler_builtins", "core", "dlmalloc", "hashbrown", "std"];

/// A module's bytes by item.
#[derive(Debug, Default)]
pub(crate) struct Sizes {
    /// The module's size, without its name section.
    pub(crate) total: u64,
    /// The size of that module compressed with brotli at its best quality
    /// and largest window, the `brotli` command's defaults.
    pub(crate) brotli: u64,
    /// Raw byte totals for the code, data, and remaining sections.
    pub(crate) sections: SectionSizes,
    /// Each function name, the data segments and each other section.
    /// Functions of the same name, closures among them, add up.
    pub(crate) items: BTreeMap<String, Item>,
}

/// Raw byte totals for the major WebAssembly section groups.
#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct SectionSizes {
    pub(crate) code: u64,
    pub(crate) data: u64,
    pub(crate) other: u64,
}

#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Item {
    pub(crate) bytes: u64,
    /// The crate a function counts toward; `None` for an item that isn't a
    /// named function, which is a group of its own.
    #[serde(rename = "crate")]
    pub(crate) krate: Option<String>,
}

#[derive(Debug, Serialize, Deserialize)]
struct Snapshot {
    format: u32,
    kind: String,
    name: String,
    total: u64,
    brotli: u64,
    #[serde(default, skip_serializing_if = "SectionSizes::is_empty")]
    sections: SectionSizes,
    crates: BTreeMap<String, u64>,
    items: BTreeMap<String, Item>,
}

impl SectionSizes {
    fn is_empty(&self) -> bool {
        self.code == 0 && self.data == 0 && self.other == 0
    }
}

impl Item {
    fn group<'a>(&'a self, name: &'a str) -> &'a str {
        self.krate.as_deref().unwrap_or(name)
    }
}

impl Sizes {
    pub(crate) fn from_snapshot_json(bytes: &[u8], fallback_title: String) -> Result<(String, Self), String> {
        let snapshot: Snapshot = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
        let title = if snapshot.name.is_empty() { fallback_title } else { snapshot.name };
        Ok((
            title,
            Self { total: snapshot.total, brotli: snapshot.brotli, sections: snapshot.sections, items: snapshot.items },
        ))
    }

    pub(crate) fn to_snapshot_json(&self, name: &str) -> Result<String, String> {
        let crates = self.groups().into_iter().map(|(k, v)| (k.to_owned(), v)).collect();
        let snapshot = Snapshot {
            format: SNAPSHOT_FORMAT,
            kind: "wasm".to_owned(),
            name: name.to_owned(),
            total: self.total,
            brotli: self.brotli,
            sections: self.sections.clone(),
            crates,
            items: self.items.clone(),
        };
        serde_json::to_string(&snapshot).map_err(|e| e.to_string())
    }

    pub(crate) fn parse(bytes: &[u8]) -> Result<Self, String> {
        let mut imported_functions = 0;
        let mut bodies = Vec::new();
        let mut names = BTreeMap::new();
        let (shipped, sections) = strip_names_and_measure_sections(bytes)?;
        let mut sizes =
            Sizes { total: shipped.len() as u64, brotli: brotli_len(&shipped)?, sections, ..Sizes::default() };
        for payload in Parser::new(0).parse_all(bytes) {
            match payload.map_err(|e| e.to_string())? {
                Payload::ImportSection(imports) => {
                    for import in imports.into_imports() {
                        if matches!(import.map_err(|e| e.to_string())?.ty, TypeRef::Func(_)) {
                            imported_functions += 1;
                        }
                    }
                }
                Payload::CodeSectionEntry(body) => {
                    let index = imported_functions + bodies.len() as u32;
                    bodies.push((index, len(body.range())));
                }
                Payload::DataSection(data) => {
                    for segment in data {
                        sizes.add("(data segments)", None, segment.map_err(|e| e.to_string())?.data.len() as u64);
                    }
                }
                Payload::CustomSection(section) if section.name() == "name" => {
                    let reader = BinaryReader::new(section.data(), section.data_offset());
                    for subsection in NameSectionReader::new(reader) {
                        if let Name::Function(map) = subsection.map_err(|e| e.to_string())? {
                            for naming in map {
                                let naming = naming.map_err(|e| e.to_string())?;
                                names.insert(naming.index, naming.name);
                            }
                        }
                    }
                }
                Payload::CustomSection(section) => {
                    sizes.add(&format!("(custom section {})", section.name()), None, len(section.range()));
                }
                _ => {}
            }
        }
        if names.is_empty() && !bodies.is_empty() {
            return Err("no function names: build it without stripping them (wasm-opt -g)".into());
        }
        for (index, size) in bodies {
            match names.get(&index) {
                Some(name) => {
                    let (name, krate) = without_disambiguators(name);
                    let krate = krate.or_else(|| infer_unmangled_crate(&name)).unwrap_or("(other functions)");
                    sizes.add(&name, Some(krate), size);
                }
                None => sizes.add("(unnamed functions)", None, size),
            }
        }
        let counted: u64 = sizes.items.values().map(|item| item.bytes).sum();
        sizes.add("(other sections)", None, sizes.total - counted);
        Ok(sizes)
    }

    fn add(&mut self, name: &str, krate: Option<&str>, bytes: u64) {
        let item = self.items.entry(name.to_owned()).or_default();
        item.bytes += bytes;
        item.krate = krate.map(str::to_owned);
    }

    /// The bytes of each crate, and of each item that isn't a named function.
    pub(crate) fn groups(&self) -> BTreeMap<&str, u64> {
        let mut groups = BTreeMap::new();
        for (name, item) in &self.items {
            *groups.entry(item.group(name)).or_default() += item.bytes;
        }
        groups
    }

    /// The bytes of each named function.
    pub(crate) fn functions(&self) -> BTreeMap<&str, u64> {
        self.items
            .iter()
            .filter(|(_, item)| item.krate.is_some())
            .map(|(name, item)| (name.as_str(), item.bytes))
            .collect()
    }
}

fn len(range: Range<u64>) -> u64 {
    range.end - range.start
}

/// Strips the `name` custom section and tallies the raw bytes in the code,
/// data, and remaining sections of the shipped module.
fn strip_names_and_measure_sections(bytes: &[u8]) -> Result<(Vec<u8>, SectionSizes), String> {
    let error = |e: wasmparser::BinaryReaderError| e.to_string();
    let mut reader = BinaryReader::new(bytes, 0);
    let header = reader.read_bytes(8).map_err(error)?;
    let mut shipped = header.to_vec();
    let mut sections = SectionSizes { other: header.len() as u64, ..SectionSizes::default() };
    while !reader.eof() {
        let start = reader.original_position() as usize;
        let id = reader.read_u8().map_err(error)?;
        let size = reader.read_var_u32().map_err(error)?;
        let payload = reader.read_bytes(size as usize).map_err(error)?;
        let names = id == 0 && BinaryReader::new(payload, 0).read_string().is_ok_and(|name| name == "name");
        if !names {
            let slice = &bytes[start..reader.original_position() as usize];
            shipped.extend_from_slice(slice);
            let len = slice.len() as u64;
            match id {
                10 => sections.code += len,
                11 => sections.data += len,
                _ => sections.other += len,
            }
        }
    }
    Ok((shipped, sections))
}

/// Attributes unmangled (`#[no_mangle]` / `extern "C"`) symbol names that carry
/// no rustc crate disambiguator to their owning crate.
fn infer_unmangled_crate(name: &str) -> Option<&'static str> {
    if name.starts_with("mln_") {
        Some("maplibre_native_c")
    } else if name.starts_with("mlnWeb") {
        Some("mln_engine")
    } else if name.starts_with("__wbindgen") || name.starts_with("__wbg_") {
        Some("wasm_bindgen")
    } else {
        None
    }
}

fn brotli_len(bytes: &[u8]) -> Result<u64, String> {
    let params = brotli::enc::BrotliEncoderParams { quality: 11, lgwin: 24, ..Default::default() };
    let mut out = Vec::new();
    brotli::BrotliCompress(&mut &bytes[..], &mut out, &params).map_err(|e| format!("brotli: {e}"))?;
    Ok(out.len() as u64)
}

/// The name without its bracketed numbers, and the crate it counts toward.
///
/// A crate is followed by its disambiguator and a path
/// (`alloc[2716ef69]::vec::Vec`). wasm-bindgen also numbers the functions that
/// share a name (`finish_grow[3]`), in the same brackets but at the end of the
/// name: that number is dropped too, so that the copies add up, and the name
/// before it is not a crate.
fn without_disambiguators(name: &str) -> (String, Option<&str>) {
    let mut out = String::with_capacity(name.len());
    let mut crates = Vec::new();
    let mut rest = name;
    while let Some(open) = rest.find('[') {
        let hash = rest[open + 1..].split(']').next().filter(|hash| {
            rest[open + 1..].contains(']') && !hash.is_empty() && hash.bytes().all(|b| b.is_ascii_hexdigit())
        });
        let ident_start = rest[..open].rfind(|c: char| !(c.is_alphanumeric() || c == '_')).map_or(0, |i| i + 1);
        match hash {
            Some(hash) if ident_start < open => {
                let after = &rest[open + hash.len() + 2..];
                if after.starts_with("::") {
                    crates.push(&rest[ident_start..open]);
                }
                out.push_str(&rest[..open]);
                rest = after;
            }
            _ => {
                out.push_str(&rest[..=open]);
                rest = &rest[open + 1..];
            }
        }
    }
    out.push_str(rest);
    let krate = crates.iter().find(|krate| !STD_CRATES.contains(krate)).or(crates.first()).copied();
    (out, krate)
}

/// The index of the `>` that closes an already opened `<`.
pub(crate) fn closing(text: &str) -> Option<usize> {
    let mut depth = 0;
    let bytes = text.as_bytes();
    for (i, &byte) in bytes.iter().enumerate() {
        match byte {
            b'<' => depth += 1,
            b'>' if i > 0 && bytes[i - 1] == b'-' => {}
            b'>' if depth == 0 => return Some(i),
            b'>' => depth -= 1,
            _ => {}
        }
    }
    None
}

/// The index of `needle` outside any brackets.
pub(crate) fn top_level_find(text: &str, needle: &str) -> Option<usize> {
    let mut depth = 0i32;
    let bytes = text.as_bytes();
    for (i, &byte) in bytes.iter().enumerate() {
        match byte {
            b'<' | b'(' | b'[' => depth += 1,
            b'>' if i > 0 && bytes[i - 1] == b'-' => {}
            b'>' | b')' | b']' => depth -= 1,
            _ if depth == 0 && text[i..].starts_with(needle) => return Some(i),
            _ => {}
        }
    }
    None
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A module importing one function and defining two, of `bodies` no-ops
    /// each, with a 5-byte data segment, and with their names when `named`.
    pub(crate) fn module(bodies: [usize; 2], named: bool) -> Vec<u8> {
        fn section(id: u8, payload: &[u8]) -> Vec<u8> {
            let mut out = vec![id, u8::try_from(payload.len()).expect("a short section")];
            out.extend_from_slice(payload);
            out
        }
        fn name(text: &str) -> Vec<u8> {
            let mut out = vec![u8::try_from(text.len()).expect("a short name")];
            out.extend_from_slice(text.as_bytes());
            out
        }
        let mut out = b"\0asm\x01\0\0\0".to_vec();
        out.extend(section(1, &[1, 0x60, 0, 0]));
        out.extend(section(2, &[[1].as_slice(), &name("m"), &name("f"), &[0, 0]].concat()));
        out.extend(section(3, &[2, 0, 0]));
        out.extend(section(5, &[1, 0, 1]));
        let code: Vec<u8> = bodies
            .iter()
            .flat_map(|&nops| {
                [vec![u8::try_from(nops + 2).expect("a short body"), 0], vec![1; nops], vec![0x0b]].concat()
            })
            .collect();
        out.extend(section(10, &[[2].as_slice(), &code].concat()));
        out.extend(section(11, &[1, 0, 0x41, 0, 0x0b, 5, 1, 2, 3, 4, 5]));
        if named {
            let names = [
                [3].as_slice(),
                &[0],
                &name("m::f"),
                &[1],
                &name("mln_util[0123abcd]::f"),
                &[2],
                &name("core[0011aabb]::ptr::drop_glue::<mln_map[abcdef01]::Map>"),
            ]
            .concat();
            out.extend(section(0, &[name("name"), section(1, &names)].concat()));
        }
        out
    }

    #[test]
    fn reads_function_sizes_past_the_imports() {
        let bytes = module([10, 4], true);
        let sizes = Sizes::parse(&bytes).unwrap();
        assert_eq!(
            sizes.functions(),
            BTreeMap::from([("core::ptr::drop_glue::<mln_map::Map>", 6), ("mln_util::f", 12)])
        );
        let groups = sizes.groups();
        assert_eq!((groups["mln_util"], groups["mln_map"], groups["(data segments)"]), (12, 6, 5));
        assert_eq!(groups.values().sum::<u64>(), sizes.total, "the groups add up to the module");
        assert!(sizes.total < bytes.len() as u64, "the name section is left out");
        let (shipped, sections) = strip_names_and_measure_sections(&bytes).unwrap();
        assert_eq!(shipped.len() as u64, sizes.total);
        assert_eq!(shipped, module([10, 4], false), "only the name section is left out");
        assert!(sizes.brotli > 0);
        assert_eq!(sections.code + sections.data + sections.other, sizes.total);
    }

    #[test]
    fn infers_crates_for_unmangled_exports() {
        assert_eq!(infer_unmangled_crate("mln_map_create"), Some("maplibre_native_c"));
        assert_eq!(infer_unmangled_crate("mlnWebConfigureTileWorkers"), Some("mln_engine"));
        assert_eq!(infer_unmangled_crate("__wbindgen_malloc"), Some("wasm_bindgen"));
        assert_eq!(infer_unmangled_crate("custom_fn"), None);
    }

    #[test]
    fn a_module_without_names_is_an_error() {
        assert!(Sizes::parse(&module([10, 4], false)).unwrap_err().contains("no function names"));
    }

    #[test]
    fn drops_disambiguators_and_finds_the_crate() {
        assert_eq!(
            without_disambiguators("core[37ee0ce0]::ptr::drop_glue::<mln_map[b15d6d7f]::map::Map>"),
            ("core::ptr::drop_glue::<mln_map::map::Map>".into(), Some("mln_map"))
        );
        assert_eq!(
            without_disambiguators("<alloc[42d2b33b]::vec::Vec<u8>>::push"),
            ("<alloc::vec::Vec<u8>>::push".into(), Some("alloc"))
        );
        assert_eq!(without_disambiguators("decode::<[u8; 4], 256usize>"), ("decode::<[u8; 4], 256usize>".into(), None));
        assert_eq!(without_disambiguators("__wbindgen_malloc"), ("__wbindgen_malloc".into(), None));
    }

    #[test]
    fn a_number_for_a_repeated_name_is_not_a_crate() {
        let first = without_disambiguators("<alloc[42d2b33b]::raw_vec::RawVecInner>::finish_grow");
        let third = without_disambiguators("<alloc[42d2b33b]::raw_vec::RawVecInner>::finish_grow[3]");
        assert_eq!(first, ("<alloc::raw_vec::RawVecInner>::finish_grow".into(), Some("alloc")));
        assert_eq!(third, first, "the copies count as one function of one crate");
        assert_eq!(
            without_disambiguators("<mln_wire[266f479d]::Table<u8> as core[cfb08b3c]::hash::Hasher>::write[12]"),
            ("<mln_wire::Table<u8> as core::hash::Hasher>::write".into(), Some("mln_wire"))
        );
        assert_eq!(without_disambiguators("memcpy[1]"), ("memcpy".into(), None));
    }

    #[test]
    fn snapshot_json_round_trips() {
        let sizes = Sizes::parse(&module([10, 4], true)).unwrap();
        let json = sizes.to_snapshot_json("maplibre_native_c_bg.wasm").unwrap();
        let (title, loaded) = Sizes::from_snapshot_json(json.as_bytes(), "fallback".to_owned()).unwrap();
        assert_eq!(title, "maplibre_native_c_bg.wasm");
        assert_eq!(loaded.total, sizes.total);
        assert_eq!(loaded.brotli, sizes.brotli);
        assert_eq!(loaded.items, sizes.items);
        let parsed: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed["kind"], "wasm");
        assert_eq!(parsed["crates"]["mln_util"], 12);
    }
}
