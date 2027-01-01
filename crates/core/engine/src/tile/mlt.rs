// MapLibre Tiles are decoded by the mlt-core crate. Layer headers are indexed
// on the first read so `has_layer` and `layer` only decode layers the style
// actually uses. Each decoded layer owns its geometry and compact property
// columns; string dictionaries and shared-dictionary corpora are preserved
// without copying strings per feature. A feature is an index into the columns,
// and reads its geometry (and lazily rebased triangles) from them when asked.
//
// A tile mlt-core can't decode is logged and reads as a tile without layers.

use std::cell::Cell;
use std::ops::Range;
use std::sync::{Arc, OnceLock};

use mln_style::constants::EXTENT;
use mln_style::feature::{
    GeometryCollection, GeometryCoordinate, GeometryCoordinates, Identifier, PropertyMap, Value, ValueRef,
};
use mln_style::geometry::FeatureType;
use mln_style::hash::HashMap;
use mln_style::sources::tileset::PromoteId;
#[cfg(feature = "mlt-v2")]
use mln_style::types::HeightMode;
use mlt_core::{GeometryType, GeometryValues, ParsedLayer01, ParsedProperty};

use crate::tile::TileError;
use crate::tile::tile_data::FeatureGroups;

/// A single layer's framed byte range in an MLT tile and its lazily decoded
/// columns.
struct LayerSlot {
    name: String,
    /// Framed byte range (`varint(size) + tag + body`) in `MltData::bytes`.
    bytes: Range<usize>,
    /// Decoded on first [`MltTile::layer`] call, preserving any decode error.
    decoded: OnceLock<Result<Layer, String>>,
}

struct MltData {
    bytes: Arc<Vec<u8>>,
    promote_id: Option<Arc<PromoteId>>,
    /// The tile's vector layers, indexed from headers on first read without
    /// decompressing any layer streams.
    slots: OnceLock<Result<Vec<LayerSlot>, String>>,
}

/// MapLibre Tile data. Cloning shares the bytes and the decoded layers.
#[derive(Clone)]
pub struct MltTile(Arc<MltData>);

impl MltTile {
    /// Tile data that decodes `bytes`.
    #[must_use]
    pub fn new(bytes: Arc<Vec<u8>>) -> Self {
        Self::with_promote_id(bytes, None)
    }

    /// Tile data whose features take their ids from the properties that
    /// `promote_id` names.
    #[must_use]
    pub fn with_promote_id(bytes: Arc<Vec<u8>>, promote_id: Option<Arc<PromoteId>>) -> Self {
        MltTile(Arc::new(MltData { bytes, promote_id, slots: OnceLock::new() }))
    }

    /// The source's `promoteId` that the features take their ids from.
    #[must_use]
    pub(crate) fn promote_id(&self) -> Option<&Arc<PromoteId>> {
        self.0.promote_id.as_ref()
    }

    /// The tile's bytes.
    #[must_use]
    pub fn bytes(&self) -> &Arc<Vec<u8>> {
        &self.0.bytes
    }

    fn slots(&self) -> Result<&[LayerSlot], TileError> {
        self.0.slots.get_or_init(|| index_layers(&self.0.bytes)).as_deref().map_err(|e| TileError::Mlt(e.clone()))
    }

    /// Whether the tile has a layer named `name`, checked from headers without
    /// decompressing layer streams.
    pub(crate) fn has_layer(&self, name: &str) -> Result<bool, TileError> {
        Ok(self.slots()?.iter().any(|slot| slot.name == name))
    }

    /// The first layer named `name`, decoded on first access.
    pub(crate) fn layer(&self, name: &str) -> Result<Option<MltLayer<'_>>, TileError> {
        let Some(slot) = self.slots()?.iter().find(|slot| slot.name == name) else {
            return Ok(None);
        };
        let layer = slot
            .decoded
            .get_or_init(|| decode_layer(&self.0.bytes[slot.bytes.clone()]))
            .as_ref()
            .map_err(|e| TileError::Mlt(e.clone()))?;
        Ok(Some(MltLayer(layer)))
    }

    /// The names of the tile's layers, in tile order, duplicates included.
    #[cfg(test)]
    pub(crate) fn layer_names(&self) -> Vec<String> {
        self.slots().map_or_else(|_| Vec::new(), |slots| slots.iter().map(|slot| slot.name.clone()).collect())
    }
}

/// Reads an unsigned LEB128 varint (at most 5 bytes for `u32`); `None` if
/// it's cut short or past `u32::MAX`.
fn read_varint_u32(bytes: &[u8]) -> Option<(u32, usize)> {
    let mut result = 0u32;
    let mut shift = 0u32;
    for (i, &byte) in bytes.iter().take(5).enumerate() {
        // The fifth byte holds the top four bits.
        if i == 4 && byte & 0x7f > 0x0f {
            return None;
        }
        result |= u32::from(byte & 0x7f) << shift;
        if byte & 0x80 == 0 {
            return Some((result, i + 1));
        }
        shift += 7;
    }
    None
}

/// Scans layer framing headers and records each v1 or v2 layer's name and byte
/// range without parsing column headers or decompressing any streams.
fn index_layers(data: &[u8]) -> Result<Vec<LayerSlot>, String> {
    let mut slots = Vec::new();
    let mut pos = 0usize;
    while pos < data.len() {
        let start = pos;
        let (size, varint_len) =
            read_varint_u32(&data[pos..]).ok_or_else(|| "truncated or overlong MLT layer size".to_owned())?;
        let body_len = size.checked_sub(1).ok_or_else(|| "zero MLT layer size".to_owned())? as usize;
        let tag_pos = pos.checked_add(varint_len).ok_or_else(|| "MLT layer size overflow".to_owned())?;
        let body_start = tag_pos.checked_add(1).ok_or_else(|| "MLT layer size overflow".to_owned())?;
        let end = body_start
            .checked_add(body_len)
            .filter(|&end| end <= data.len())
            .ok_or_else(|| "MLT layer size out of bounds".to_owned())?;
        let tag = data[tag_pos];
        if tag >= 0x80 {
            return Err("invalid MLT layer tag".to_owned());
        }
        if tag == 1 || (cfg!(feature = "mlt-v2") && tag == 2) {
            let body = &data[body_start..end];
            let (name_len, name_varint_len) =
                read_varint_u32(body).ok_or_else(|| "truncated or overlong MLT layer name length".to_owned())?;
            let name_end = name_varint_len
                .checked_add(name_len as usize)
                .filter(|&end| end <= body.len())
                .ok_or_else(|| "truncated MLT layer name".to_owned())?;
            let name = std::str::from_utf8(&body[name_varint_len..name_end]).map_err(|e| e.to_string())?;
            if name.is_empty() {
                return Err("missing MLT layer name".to_owned());
            }
            slots.push(LayerSlot { name: name.to_owned(), bytes: start..end, decoded: OnceLock::new() });
        }
        pos = end;
    }
    Ok(slots)
}

thread_local! {
    /// Per-thread `mlt_core::Decoder` whose scratch buffers are reused across
    /// layer decodes while resetting the memory budget each call.
    static MLT_DECODER: Cell<mlt_core::Decoder> = Cell::new(mlt_core::Decoder::default());
}

/// Decodes a single framed layer. Geometry, ids and ordinary properties
/// are shared across versions. Skip v2 nested and measure columns.
fn decode_layer(bytes: &[u8]) -> Result<Layer, String> {
    let error = |e: mlt_core::MltError| e.to_string();
    let mut parser = mlt_core::Parser::default();
    let mut layers = parser.parse_layers(bytes).map_err(error)?;
    let layer = layers
        .pop()
        .and_then(|layer| match layer {
            mlt_core::Layer::Tag01(layer) => Some(layer),
            #[cfg(feature = "mlt-v2")]
            mlt_core::Layer::Tag02(layer) => Some(layer.into_layer()),
            _ => None,
        })
        .ok_or_else(|| "missing MLT layer".to_owned())?;
    MLT_DECODER.with(|cell| {
        let mut decoder = cell.take();
        decoder.reset_budget();
        let result = layer.decode_all(&mut decoder).map_err(error).and_then(|parsed| Layer::new(&parsed));
        cell.set(decoder);
        result
    })
}

/// Compact per-feature storage for a scalar column: avoids `Option<T>` padding
/// and preserves native element widths (`i8`/`u8`/`i32`/`u32`/`f32`) instead
/// of widening to 16-byte `Option<i64/u64/f64>`.
enum PresentVec<T: Copy> {
    All(Box<[T]>),
    Optional {
        values: Box<[T]>,
        /// Bit `i` is set iff feature `i` has a value.
        present: Box<[u64]>,
    },
}

impl<T: Copy + Default> PresentVec<T> {
    fn from_present(dense: &[T], feature_count: usize, iter: impl Iterator<Item = Option<T>>) -> Self {
        if dense.len() == feature_count {
            return PresentVec::All(dense.into());
        }
        let mut values = vec![T::default(); feature_count];
        let mut present = vec![0u64; feature_count.div_ceil(64)];
        for (i, value) in iter.enumerate() {
            if let Some(value) = value {
                values[i] = value;
                present[i / 64] |= 1u64 << (i % 64);
            }
        }
        PresentVec::Optional { values: values.into_boxed_slice(), present: present.into_boxed_slice() }
    }

    #[inline]
    fn get(&self, i: usize) -> Option<T> {
        match self {
            PresentVec::All(values) => values.get(i).copied(),
            PresentVec::Optional { values, present } => {
                let value = *values.get(i)?;
                ((present[i / 64] >> (i % 64)) & 1 != 0).then_some(value)
            }
        }
    }
}

/// Sentinel span start marking an absent string value.
const ABSENT_SPAN: u32 = u32::MAX;

/// A property column: each feature's value, `None` for an absent one.
enum Values {
    /// 0 = absent, 1 = false, 2 = true.
    Bool(Box<[u8]>),
    I8(PresentVec<i8>),
    U8(PresentVec<u8>),
    I32(PresentVec<i32>),
    U32(PresentVec<u32>),
    I64(PresentVec<i64>),
    U64(PresentVec<u64>),
    F32(PresentVec<f32>),
    F64(PresentVec<f64>),
    /// Strings back to back (possibly shared across `SharedDict` children),
    /// and each feature's byte range (`(ABSENT_SPAN, 0)` for absent).
    Str {
        data: Arc<str>,
        spans: Box<[(u32, u32)]>,
        /// True when `spans` point into a deduplicated `SharedDict` corpus,
        /// so `(start, end)` already acts as a direct value code.
        shared_dict: bool,
    },
    /// Dictionary-coded string column: unique entries back to back, entry
    /// spans, and each feature's dictionary index (`u32::MAX` for absent).
    Dict {
        data: String,
        entries: Box<[(u32, u32)]>,
        codes: Box<[u32]>,
    },
}

impl Values {
    fn from_bools(dense: &[bool], feature_count: usize, iter: impl Iterator<Item = Option<bool>>) -> Values {
        let packed: Box<[u8]> = if dense.len() == feature_count {
            dense.iter().map(|&b| if b { 2 } else { 1 }).collect()
        } else {
            iter.map(|v| match v {
                None => 0,
                Some(false) => 1,
                Some(true) => 2,
            })
            .collect()
        };
        Values::Bool(packed)
    }

    fn plain_strings<'a>(len: usize, get: impl Fn(usize) -> Option<&'a str>) -> Values {
        let mut data = String::new();
        let spans: Box<[(u32, u32)]> = (0..len)
            .map(|i| match get(i) {
                Some(s) => {
                    let start = data.len() as u32;
                    data.push_str(s);
                    (start, data.len() as u32)
                }
                None => (ABSENT_SPAN, 0),
            })
            .collect();
        Values::Str { data: Arc::from(data), spans, shared_dict: false }
    }

    fn dict_strings<'a>(entries_iter: impl ExactSizeIterator<Item = &'a str>, codes: &[u32]) -> Values {
        let mut data = String::new();
        let mut entries = Vec::with_capacity(entries_iter.len());
        for entry in entries_iter {
            let start = data.len() as u32;
            data.push_str(entry);
            entries.push((start, data.len() as u32));
        }
        Values::Dict { data, entries: entries.into_boxed_slice(), codes: codes.into() }
    }

    /// The value of feature `i`; `None` for an absent value, also past the
    /// end of the column.
    fn get(&self, i: usize) -> Option<ValueRef<'_>> {
        match self {
            Values::Bool(v) => match v.get(i).copied().unwrap_or(0) {
                1 => Some(ValueRef::Bool(false)),
                2 => Some(ValueRef::Bool(true)),
                _ => None,
            },
            Values::I8(v) => v.get(i).map(|x| ValueRef::Int(i64::from(x))),
            Values::U8(v) => v.get(i).map(|x| ValueRef::Uint(u64::from(x))),
            Values::I32(v) => v.get(i).map(|x| ValueRef::Int(i64::from(x))),
            Values::U32(v) => v.get(i).map(|x| ValueRef::Uint(u64::from(x))),
            Values::I64(v) => v.get(i).map(ValueRef::Int),
            Values::U64(v) => v.get(i).map(ValueRef::Uint),
            Values::F32(v) => v.get(i).map(|x| ValueRef::Double(f64::from(x))),
            Values::F64(v) => v.get(i).map(ValueRef::Double),
            Values::Str { data, spans, .. } => {
                let &(start, end) = spans.get(i)?;
                (start != ABSENT_SPAN).then(|| ValueRef::String(&data[start as usize..end as usize]))
            }
            Values::Dict { data, entries, codes } => {
                let &code = codes.get(i)?;
                if code == u32::MAX {
                    return None;
                }
                let &(start, end) = entries.get(code as usize)?;
                Some(ValueRef::String(&data[start as usize..end as usize]))
            }
        }
    }
}

struct Column {
    values: Values,
    /// Each string's code for plain (non-dictionary) string columns, numbered
    /// by first use on the first [`Column::codes`]; `None` if the strings are
    /// too varied to be worth coding.
    string_codes: OnceLock<Option<Box<[u32]>>>,
}

/// Equal codes for equal values ([`Column::codes`]).
struct ValueCodes<'a> {
    values: &'a Values,
    strings: &'a [u32],
}

impl ValueCodes<'_> {
    /// The code of feature `i`'s value, `None` for an absent value.
    fn get(&self, i: usize) -> Option<u64> {
        match self.values {
            Values::Bool(v) => match v.get(i).copied().unwrap_or(0) {
                1 => Some(0),
                2 => Some(1),
                _ => None,
            },
            Values::I8(v) => v.get(i).map(|x| i64::from(x) as u64),
            Values::U8(v) => v.get(i).map(u64::from),
            Values::I32(v) => v.get(i).map(|x| i64::from(x) as u64),
            Values::U32(v) => v.get(i).map(u64::from),
            Values::I64(v) => v.get(i).map(|x| x as u64),
            Values::U64(v) => v.get(i),
            Values::F32(v) => v.get(i).map(|x| f64::from(x).to_bits()),
            Values::F64(v) => v.get(i).map(f64::to_bits),
            Values::Dict { codes, .. } => codes.get(i).copied().filter(|&code| code != u32::MAX).map(u64::from),
            Values::Str { spans, shared_dict: true, .. } => {
                let &(start, end) = spans.get(i)?;
                (start != ABSENT_SPAN).then_some((u64::from(start) << 32) | u64::from(end))
            }
            Values::Str { shared_dict: false, .. } => {
                self.strings.get(i).copied().filter(|&code| code != u32::MAX).map(u64::from)
            }
        }
    }
}

impl Column {
    fn new(values: Values) -> Self {
        Column { values, string_codes: OnceLock::new() }
    }

    /// A code for each value, equal codes for equal values (equal values may
    /// differ in code). Numbers, booleans, dictionary-coded strings, and
    /// shared-dictionary strings yield codes directly; plain strings are
    /// numbered on the first call. `None` for a string column with more
    /// distinct strings than about a quarter of its values.
    fn codes(&self) -> Option<ValueCodes<'_>> {
        let strings = match &self.values {
            Values::Dict { entries, codes, .. } => {
                if entries.len() > codes.len() / 4 + 8 {
                    return None;
                }
                &[]
            }
            Values::Str { data, spans, shared_dict: false } => self
                .string_codes
                .get_or_init(|| {
                    // Past about a quarter as many strings as values, the codes
                    // would group little and cost about as much as reading
                    // every value.
                    let limit = spans.len() / 4 + 8;
                    let mut index: HashMap<&str, u32> = HashMap::default();
                    let mut codes = Vec::with_capacity(spans.len());
                    for &(start, end) in spans {
                        codes.push(if start == ABSENT_SPAN {
                            u32::MAX
                        } else {
                            let next = index.len() as u32;
                            let code = *index.entry(&data[start as usize..end as usize]).or_insert(next);
                            if index.len() > limit {
                                return None;
                            }
                            code
                        });
                    }
                    Some(codes.into_boxed_slice())
                })
                .as_deref()?,
            _ => &[],
        };
        Some(ValueCodes { values: &self.values, strings })
    }
}

/// The lines or rings of a feature, as the vertices they take.
enum Parts {
    /// A point, or the points of a multi-point, as one line.
    Points(Vec<usize>),
    Lines(Vec<Range<usize>>),
    /// Polygon rings, which decoding closes.
    Rings(Vec<Range<usize>>),
}

struct Layer {
    name: String,
    extent: u32,
    geometry: GeometryValues,
    ids: Option<PresentVec<u64>>,
    /// The property columns in wire order; of two with the same name, the
    /// first.
    columns: Vec<(String, Column)>,
    column_index: HashMap<String, usize>,
}

impl Layer {
    fn new(parsed: &ParsedLayer01<'_>) -> Result<Layer, String> {
        let mut layer = Layer {
            name: parsed.name().to_owned(),
            extent: parsed.extent().get(),
            geometry: parsed.geometry_values().clone(),
            ids: parsed
                .id()
                .map(|id| PresentVec::from_present(id.dense_values(), id.feature_count(), id.iter_optional())),
            columns: Vec::new(),
            column_index: HashMap::default(),
        };
        let mut names = parsed.iterate_prop_names().map(|name| name.to_string());
        let mut next_name = || names.next().ok_or_else(|| "property column count mismatch".to_owned());
        for column in parsed.properties() {
            let values = match column {
                ParsedProperty::Bool(s) => Values::from_bools(s.dense_values(), s.feature_count(), s.iter_optional()),
                ParsedProperty::I8(s) => {
                    Values::I8(PresentVec::from_present(s.dense_values(), s.feature_count(), s.iter_optional()))
                }
                ParsedProperty::U8(s) => {
                    Values::U8(PresentVec::from_present(s.dense_values(), s.feature_count(), s.iter_optional()))
                }
                ParsedProperty::I32(s) => {
                    Values::I32(PresentVec::from_present(s.dense_values(), s.feature_count(), s.iter_optional()))
                }
                ParsedProperty::U32(s) => {
                    Values::U32(PresentVec::from_present(s.dense_values(), s.feature_count(), s.iter_optional()))
                }
                ParsedProperty::I64(s) => {
                    Values::I64(PresentVec::from_present(s.dense_values(), s.feature_count(), s.iter_optional()))
                }
                ParsedProperty::U64(s) => {
                    Values::U64(PresentVec::from_present(s.dense_values(), s.feature_count(), s.iter_optional()))
                }
                ParsedProperty::F32(s) => {
                    Values::F32(PresentVec::from_present(s.dense_values(), s.feature_count(), s.iter_optional()))
                }
                ParsedProperty::F64(s) => {
                    Values::F64(PresentVec::from_present(s.dense_values(), s.feature_count(), s.iter_optional()))
                }
                ParsedProperty::Str(s) => match s.dictionary() {
                    Some((entries, codes)) => Values::dict_strings(entries, codes),
                    None => Values::plain_strings(s.feature_count(), |i| s.get(i as u32)),
                },
                ParsedProperty::SharedDict(dict) => {
                    // Share one owned corpus across all child columns instead
                    // of copying string bytes per feature per child column.
                    let raw_corpus = dict.corpus();
                    let corpus: Arc<str> = Arc::from(raw_corpus);
                    let corpus_base = raw_corpus.as_ptr() as usize;
                    for item in dict.items() {
                        let spans: Box<[(u32, u32)]> = (0..item.feature_count())
                            .map(|i| match item.get(dict, i) {
                                Some(s) => {
                                    let start = (s.as_ptr() as usize - corpus_base) as u32;
                                    (start, start + s.len() as u32)
                                }
                                None => (ABSENT_SPAN, 0),
                            })
                            .collect();
                        layer.insert_column(
                            next_name()?,
                            Values::Str { data: Arc::clone(&corpus), spans, shared_dict: true },
                        );
                    }
                    continue;
                }
                _ => return Err(format!("unsupported property column type {:?}", column.kind())),
            };
            layer.insert_column(next_name()?, values);
        }
        Ok(layer)
    }

    fn insert_column(&mut self, name: String, values: Values) {
        if !self.column_index.contains_key(&name) {
            self.column_index.insert(name.clone(), self.columns.len());
            self.columns.push((name, Column::new(values)));
        }
    }

    fn column(&self, key: &str) -> Option<&Column> {
        self.column_index.get(key).map(|&i| &self.columns[i].1)
    }

    fn len(&self) -> usize {
        self.geometry.feature_count()
    }

    fn feature_type(&self, index: usize) -> FeatureType {
        match self.geometry.vector_types()[index] {
            GeometryType::Point | GeometryType::MultiPoint => FeatureType::Point,
            GeometryType::LineString | GeometryType::MultiLineString => FeatureType::LineString,
            kind if kind.is_polygon() => FeatureType::Polygon,
            _ => FeatureType::Unknown,
        }
    }

    /// The lines or rings of feature `index`.
    fn parts(&self, index: usize) -> Result<Parts, TileError> {
        let values = &self.geometry;
        let geometry_type = values.vector_types()[index];
        let geoms = values.geometry_offsets();
        let parts = values.part_offsets();
        let rings = values.ring_offsets();
        let malformed = |what: &str| TileError::Geometry(format!("MLT {what} out of range"));
        let offset =
            |level: &[u32], i: usize, what: &str| level.get(i).map(|&v| v as usize).ok_or_else(|| malformed(what));
        let span = |level: &[u32], i: usize, what: &str| {
            Ok::<_, TileError>(offset(level, i, what)?..offset(level, i + 1, what)?)
        };
        let no_topology = || TileError::Geometry(format!("MLT {geometry_type} geometry without topology"));
        // The geometry, else this feature's first part.
        let first = |i: usize| geoms.map_or(Ok(i), |g| offset(g, i, "geometry offset"));
        // A line: a range of rings, else of parts.
        let line = |part: usize, p: &[u32]| match rings {
            Some(r) => span(r, offset(p, part, "part offset")?, "ring offset"),
            None => span(p, part, "part offset"),
        };

        if parts.is_none() && values.index_buffer().is_some() {
            // Tessellated without topology: only points can be read.
            return match geometry_type {
                GeometryType::Point => Ok(Parts::Points(vec![index])),
                _ => Err(no_topology()),
            };
        }
        Ok(match geometry_type {
            GeometryType::Point => {
                let mut i = first(index)?;
                if let Some(p) = parts {
                    i = offset(p, i, "part offset")?;
                }
                if let Some(r) = rings {
                    i = offset(r, i, "ring offset")?;
                }
                Parts::Points(vec![i])
            }
            GeometryType::MultiPoint => {
                let g = geoms.ok_or_else(no_topology)?;
                let mut points = Vec::new();
                for i in span(g, index, "geometry offset")? {
                    points.push(match (parts, rings) {
                        (Some(p), Some(r)) => offset(r, offset(p, i, "part offset")?, "ring offset")?,
                        (Some(p), None) => offset(p, i, "part offset")?,
                        (None, _) => i,
                    });
                }
                Parts::Points(points)
            }
            GeometryType::LineString => Parts::Lines(vec![line(first(index)?, parts.ok_or_else(no_topology)?)?]),
            GeometryType::MultiLineString => {
                let lines = span(geoms.ok_or_else(no_topology)?, index, "geometry offset")?;
                let mut result = Vec::with_capacity(lines.len());
                for i in lines {
                    result.push(line(i, parts.ok_or_else(no_topology)?)?);
                }
                Parts::Lines(result)
            }
            kind if kind.is_polygon() => {
                let (p, r) = (parts.ok_or_else(no_topology)?, rings.ok_or_else(no_topology)?);
                let mut result = Vec::new();
                let mut polygon = |part| {
                    for i in span(p, part, "part offset")? {
                        result.push(span(r, i, "ring offset")?);
                    }
                    Ok::<_, TileError>(())
                };
                if kind.is_multi() {
                    for part in span(geoms.ok_or_else(no_topology)?, index, "geometry offset")? {
                        polygon(part)?;
                    }
                } else {
                    polygon(first(index)?)?;
                }
                Parts::Rings(result)
            }
            _ => return Err(no_topology()),
        })
    }

    #[cfg(feature = "mlt-v2")]
    fn vertical_axis(&self) -> Option<(HeightMode, mlt_core::ZStep)> {
        let axis = self.geometry.z_axis()?;
        let mode = match axis.mode {
            mlt_core::HeightMode::Absolute => HeightMode::Absolute,
            mlt_core::HeightMode::Ground => HeightMode::Ground,
        };
        Some((mode, axis.step))
    }

    /// The geometry of feature `index`, scaled to [`EXTENT`], with a tessellated polygon's triangles.
    /// Decoding closes polygon rings, which the tile stores without their closing vertex.
    fn geometry(&self, index: usize) -> Result<GeometryCollection, TileError> {
        let vertices = self.geometry.vertices().unwrap_or(&[]);
        let scale = f64::from(EXTENT) / f64::from(self.extent);
        let convert = |c: i32| (f64::from(c) * scale).round() as i16;
        let invalid = || TileError::Geometry("MLT vertex out of range".to_owned());
        #[cfg(feature = "mlt-v2")]
        if let Some((mode, step)) = self.vertical_axis() {
            use mln_style::feature::Heights;

            let xyz = vertices.as_chunks::<3>().0;
            let mut meters = Vec::new();
            let mut geometry = self.collect_geometry(index, |i| {
                let &[x, y, z] = xyz.get(i).ok_or_else(invalid)?;
                meters.push(step.elevation(z) as f32);
                Ok(GeometryCoordinate::new(convert(x), convert(y)))
            })?;
            geometry.set_heights(Arc::new(Heights { mode, meters })).map_err(|e| TileError::Geometry(e.to_string()))?;
            return Ok(geometry);
        }
        let xy = vertices.as_chunks::<2>().0;
        self.collect_geometry(index, |i| {
            let &[x, y] = xy.get(i).ok_or_else(invalid)?;
            Ok(GeometryCoordinate::new(convert(x), convert(y)))
        })
    }

    #[cfg_attr(mln_wasm_opt_speed, optimize(speed))]
    fn collect_geometry(
        &self,
        index: usize,
        mut vertex: impl FnMut(usize) -> Result<GeometryCoordinate, TileError>,
    ) -> Result<GeometryCollection, TileError> {
        let mut line = |range: Range<usize>, close: bool| -> Result<GeometryCoordinates, TileError> {
            let mut coords = Vec::with_capacity(range.len() + usize::from(close));
            let first = (close && !range.is_empty()).then_some(range.start);
            for i in range.chain(first) {
                coords.push(vertex(i)?);
            }
            Ok(coords)
        };
        Ok(match self.parts(index)? {
            Parts::Points(points) => {
                GeometryCollection::from(vec![points.into_iter().map(vertex).collect::<Result<Vec<_>, _>>()?])
            }
            Parts::Lines(lines) => {
                GeometryCollection::from(lines.into_iter().map(|l| line(l, false)).collect::<Result<Vec<_>, _>>()?)
            }
            Parts::Rings(rings) => {
                let mut geometry = GeometryCollection::from(
                    rings.iter().map(|r| line(r.clone(), true)).collect::<Result<Vec<_>, _>>()?,
                );
                if let Some(triangles) = self.corners(index).and_then(|corners| rebase_triangles(corners, &rings)) {
                    geometry.set_triangles(triangles);
                }
                geometry
            }
        })
    }

    /// Feature `index`'s run of the index buffer, three corners per triangle, each a vertex of the layer.
    /// `None` for a feature without triangles.
    fn corners(&self, index: usize) -> Option<&[u32]> {
        let (indices, offsets) = (self.geometry.index_buffer()?, self.geometry.triangle_offsets()?);
        let run = *offsets.get(index)? as usize..*offsets.get(index + 1)? as usize;
        let corners = indices.as_chunks::<3>().0.get(run)?.as_flattened();
        (!corners.is_empty()).then_some(corners)
    }

    /// Groups by geometry type and by each key's value code
    /// ([`Column::codes`]): equal codes are equal values, and equal values
    /// with distinct codes only split a group. A key without a column is
    /// absent from every feature.
    fn group_features(&self, keys: &[String]) -> Option<FeatureGroups> {
        let count = self.len();
        // Grouping costs about as much as evaluating each feature once.
        let limit = count / 4 + 8;
        let columns: Vec<ValueCodes<'_>> =
            keys.iter().filter_map(|key| self.column(key)).map(Column::codes).collect::<Option<_>>()?;
        let mut index: HashMap<Box<[Option<u64>]>, u32> = HashMap::default();
        let mut codes = vec![None; columns.len() + 1];
        let mut of_feature = Vec::with_capacity(count);
        let mut first = Vec::new();
        for i in 0..count {
            codes[columns.len()] = Some(self.feature_type(i) as u64);
            for (code, column) in codes.iter_mut().zip(&columns) {
                *code = column.get(i);
            }
            let group = if let Some(&group) = index.get(codes.as_slice()) {
                group
            } else {
                if first.len() == limit {
                    return None;
                }
                let group = first.len() as u32;
                index.insert(codes.as_slice().into(), group);
                first.push(i);
                group
            };
            of_feature.push(group);
        }
        Some(FeatureGroups::from_assignments(&of_feature, first))
    }
}

/// A layer of an [`MltTile`].
#[derive(Clone, Copy)]
pub struct MltLayer<'a>(&'a Layer);

impl<'a> MltLayer<'a> {
    #[cfg(feature = "mlt-v2")]
    pub(crate) fn height_mode(self) -> Option<HeightMode> {
        self.0.vertical_axis().map(|(mode, _)| mode)
    }

    pub(crate) fn name(self) -> &'a str {
        &self.0.name
    }

    pub(crate) fn extent(self) -> u32 {
        self.0.extent
    }

    pub(crate) fn len(self) -> usize {
        self.0.len()
    }

    /// The feature at `index`; fails with [`TileError::OutOfRange`] past the
    /// end.
    pub(crate) fn feature(self, index: usize) -> Result<MltFeature<'a>, TileError> {
        if index < self.len() {
            Ok(MltFeature { layer: self.0, index })
        } else {
            Err(TileError::out_of_range(index, self.len()))
        }
    }

    pub(crate) fn group_features(self, keys: &[String]) -> Option<FeatureGroups> {
        self.0.group_features(keys)
    }
}

/// A feature of an [`MltLayer`].
#[derive(Clone, Copy)]
pub struct MltFeature<'a> {
    layer: &'a Layer,
    index: usize,
}

impl MltFeature<'_> {
    pub(crate) fn feature_type(&self) -> FeatureType {
        self.layer.feature_type(self.index)
    }

    pub(crate) fn id(&self) -> Identifier {
        let id = self.layer.ids.as_ref().and_then(|ids| ids.get(self.index));
        id.map_or(Identifier::Null, Identifier::Uint)
    }

    #[cfg_attr(mln_wasm_opt_speed, optimize(speed))]
    pub(crate) fn value_ref(&self, key: &str) -> Option<ValueRef<'_>> {
        self.layer.column(key)?.values.get(self.index)
    }

    /// The properties the feature has a value for.
    /// A column without a value for this feature is left out, not given as null.
    pub(crate) fn properties(&self) -> PropertyMap {
        (self.layer.columns.iter())
            .filter_map(|(key, column)| {
                // Read the value first so that a column without one doesn't clone its key.
                let value = column.values.get(self.index)?;
                Some((key.clone(), Value::from(value)))
            })
            .collect()
    }

    pub(crate) fn geometry(&self) -> Result<GeometryCollection, TileError> {
        self.layer.geometry(self.index)
    }
}

/// Maps `corners` from indices of the layer's vertices to indices of the polygon's decoded vertices.
/// `rings` are the polygon's rings as ranges of the layer's vertices, back to back as [`Layer::parts`] gives them.
/// Decoding adds a closing vertex to each ring that isn't empty, which moves the rings after it up by one.
/// Returns `None` if a corner isn't a vertex of the rings.
fn rebase_triangles(corners: &[u32], rings: &[Range<usize>]) -> Option<Arc<[u32]>> {
    let first = rings.first()?.start;
    let count = rings.last()?.end.checked_sub(first)?;
    // One lookup per corner costs far less than a binary search over the rings.
    // One ring moves no corner, so it needs no table.
    let mut shifts = Vec::new();
    if rings.len() > 1 {
        shifts.reserve_exact(count);
        let mut closed = 0;
        for ring in rings {
            shifts.extend(std::iter::repeat_n(closed, ring.len()));
            closed += u32::from(!ring.is_empty());
        }
    }
    let rebase = |corner: u32| {
        let i = (corner as usize).checked_sub(first)?;
        let shift = if shifts.is_empty() { (i < count).then_some(0)? } else { *shifts.get(i)? };
        (i as u32).checked_add(shift)
    };
    let mut rejected = false;
    // A slice's mapped iterator has an exact length, so the `Arc` is allocated once and written in place.
    let rebased: Arc<[u32]> = corners
        .iter()
        .map(|&corner| {
            rebase(corner).unwrap_or_else(|| {
                rejected = true;
                0
            })
        })
        .collect();
    (!rejected).then_some(rebased)
}

#[cfg(test)]
#[cfg(not(target_arch = "x86"))]
mod tests {
    use std::path::Path;

    use mln_style::geometry::Point;
    use mlt_core::encoder::{EncoderConfig, Network, Profile, Tessellation};
    use mlt_core::geo_types::Coord;
    use mlt_core::{LayerWriter, PropKind};

    use super::*;

    /// A layer "l" with a multi-point, a polygon and a line, an 8-bit
    /// integer column, and a string column the line lacks.
    fn tile() -> Vec<u8> {
        let mut layer = LayerWriter::new("l", 2 * EXTENT as u32).unwrap();
        let small = layer.add_property("small", PropKind::I8).unwrap();
        let name = layer.add_property("name", PropKind::Str).unwrap();
        let points = [Coord { x: 2, y: 4 }, Coord { x: 6, y: 8 }];
        let ring = [Coord { x: 0, y: 0 }, Coord { x: 100, y: 0 }, Coord { x: 100, y: 100 }];
        for (i, geometry_type) in
            [GeometryType::MultiPoint, GeometryType::Polygon, GeometryType::LineString].into_iter().enumerate()
        {
            let mut feature = layer.feature(geometry_type);
            match geometry_type {
                GeometryType::MultiPoint => feature.points(points),
                GeometryType::Polygon => feature.exterior_ring(ring),
                _ => feature.line(points),
            }
            .unwrap();
            feature.id(Some(i as u64 + 10));
            feature.property(small, -(i as i8)).unwrap();
            if geometry_type != GeometryType::LineString {
                feature.property(name, "n").unwrap();
            }
            feature.finish().unwrap();
        }
        layer.encode(EncoderConfig::from_profile(Profile::Web(Network::Offline))).unwrap()
    }

    #[cfg(not(feature = "mlt-v2"))]
    #[test]
    fn skips_v2_layers_and_reads_the_v1_layers_that_follow() {
        let mut bytes = vec![3, 2, 1, b'x'];
        bytes.extend(tile());
        let tile = MltTile::new(Arc::new(bytes));
        assert_eq!(tile.layer_names(), ["l"]);
        assert_eq!(tile.layer("l").unwrap().unwrap().len(), 3);
    }

    #[cfg(feature = "mlt-v2")]
    mod version_two {
        use mln_style::feature::Heights;

        use super::*;

        fn v2() -> EncoderConfig {
            EncoderConfig::from_profile(Profile::Web(Network::Offline))
                .with_wire_version(mlt_core::encoder::WireVersion::V02)
        }

        fn lines(name: &str, axis: Option<mlt_core::ZAxis>) -> Vec<u8> {
            use mlt_core::geo_types::{LineString, MultiLineString};

            let mut layer = mlt_core::TileLayer::builder(name, 2 * EXTENT as u32).unwrap();
            if let Some(axis) = axis {
                layer.set_z_axis(axis).unwrap();
            }
            let kind = layer.add_property("kind", PropKind::I32).unwrap();
            let lines = MultiLineString(vec![
                LineString::from(vec![(2, 4), (6, 8)]),
                LineString::from(vec![(10, 12), (14, 16)]),
            ]);
            let mut feature = layer.feature(lines.into());
            feature.id(Some(15));
            feature.property(kind, mlt_core::PropValue::I32(Some(7))).unwrap();
            if axis.is_some() {
                feature.z(vec![-25, 0, 13, 100]).unwrap();
            }
            feature.finish().unwrap();
            layer.finish().encode(v2()).unwrap()
        }

        #[test]
        fn each_layer_reads_its_own_vertical_scale_and_reference() {
            use mlt_core::{ZAxis, ZStep};

            let ground = ZAxis { mode: mlt_core::HeightMode::Ground, step: ZStep::new(-1).unwrap() };
            let absolute = ZAxis { mode: mlt_core::HeightMode::Absolute, step: ZStep::new(1).unwrap() };
            let bytes =
                [tile(), lines("relative", Some(ground)), lines("flat", None), lines("sea", Some(absolute))].concat();
            let tile = MltTile::new(Arc::new(bytes));
            assert_eq!(tile.layer_names(), ["l", "relative", "flat", "sea"]);
            assert!(tile.layer("l").unwrap().unwrap().feature(2).unwrap().geometry().unwrap().heights().is_none());

            let geometry = |name| {
                let line = tile.layer(name).unwrap().unwrap().feature(0).unwrap();
                assert_eq!(line.id(), Identifier::Uint(15));
                assert_eq!(line.value_ref("kind"), Some(ValueRef::Int(7)));
                let geometry = line.geometry().unwrap();
                assert_eq!(
                    *geometry,
                    [vec![Point::new(1, 2), Point::new(3, 4)], vec![Point::new(5, 6), Point::new(7, 8)]]
                );
                geometry
            };
            assert_eq!(geometry("flat").heights(), None);
            assert_eq!(
                geometry("relative").heights(),
                Some(&Heights { mode: HeightMode::Ground, meters: vec![-2.5, 0., 1.3, 10.] })
            );
            assert_eq!(
                geometry("sea").heights(),
                Some(&Heights { mode: HeightMode::Absolute, meters: vec![-250., 0., 130., 1000.] })
            );
        }

        #[test]
        fn tile_layout_discovers_heights_only_for_the_source_layer_that_has_them() {
            use mln_style::layer::SourceKind;
            use mln_style::range::Range;
            use mln_wire::json;

            use crate::exec::pool::TaskGroup;
            use crate::layer::render_layer::SceneGeometry;
            use crate::map::MapMode;
            use crate::tests::{OneTile, layer, pool, pool_store, render_layer, style};
            use crate::tile::{DataTileID, TileData};

            let axis =
                mlt_core::ZAxis { mode: mlt_core::HeightMode::Absolute, step: mlt_core::ZStep::new(-1).unwrap() };
            let bytes = [lines("high", Some(axis)), lines("flat", None)].concat();
            let high = layer(json!({"id":"path", "type":"line", "source-layer":"high"}));
            let flat = layer(json!({"id":"street", "type":"line", "source-layer":"flat"}));
            let dots = layer(json!({"id":"dots", "type":"circle", "source-layer":"high"}));
            let mut path = render_layer(&high.shared_style());
            let store = pool_store(&TaskGroup::new(&pool()));
            let id = DataTileID::from_zxy(0, 0, 0);
            let mut tiles = OneTile::new(store, SourceKind::Geometry, id, MapMode::Continuous);
            tiles.set_style(&style(&[Arc::clone(&high), Arc::clone(&flat), Arc::clone(&dots)]));
            tiles.set_data(Some(TileData::Mlt(MltTile::new(Arc::new(bytes)))));
            tiles.settle(&[id]);
            let (source, ctx) = tiles.store.source_mut(tiles.key).unwrap();
            assert_eq!(source.height_range(&*high), Some(Range::new(-2.5, 10.0)));
            assert_eq!(source.height_range(&*flat), None);
            assert_eq!(source.height_range(&*dots), None);
            path.set_height_range(source.height_range(&*high), false);
            assert!(path.geometry() == SceneGeometry::Raised && path.terrain().stands() && !path.routes());

            source.clear_all(ctx);
            path.set_height_range(source.height_range(&*high), false);
            assert!(path.geometry() == SceneGeometry::Planar && path.terrain().drapes() && path.routes());
        }

        #[test]
        fn polygon_closure_repeats_the_height_and_keeps_the_triangle_indices() {
            use mlt_core::geo_types::Polygon;
            let mut layer = mlt_core::TileLayer::builder("outline", EXTENT as u32).unwrap();
            layer.set_z_axis(mlt_core::ZStep::new(0).unwrap()).unwrap();
            let ring = vec![(0, 0), (100, 0), (100, 100), (0, 0)];
            let mut feature = layer.feature(Polygon::new(ring.into(), vec![]).into());
            feature.z(vec![1, 2, 3]).unwrap();
            feature.finish().unwrap();
            let bytes = layer.finish().encode(v2().with_tessellation(Tessellation::Always)).unwrap();
            let tile = MltTile::new(Arc::new(bytes));
            let outline = tile.layer("outline").unwrap().unwrap().feature(0).unwrap().geometry().unwrap();
            assert_eq!(outline.heights().unwrap().meters, [1., 2., 3., 1.]);
            assert_eq!(outline.triangles(), [0, 1, 2]);
        }

        #[test]
        fn a_truncated_v2_stream_does_not_hide_other_layers() {
            let mut broken = lines("broken", Some(mlt_core::ZStep::new(-2).unwrap().into()));
            // Keep the outer framing intact so the next layer is reachable.
            let (_, prefix) = read_varint_u32(&broken).unwrap();
            assert_eq!(prefix, 1);
            broken.pop();
            broken[0] -= 1;
            broken.extend(tile());
            let tile = MltTile::new(Arc::new(broken));
            assert!(tile.has_layer("broken").unwrap());
            assert!(tile.layer("broken").is_err());
            assert_eq!(tile.layer("l").unwrap().unwrap().len(), 3);
        }
    }

    #[test]
    fn features_read_their_columns() {
        let tile = MltTile::new(Arc::new(tile()));
        let layer = tile.layer("l").unwrap().unwrap();
        assert_eq!((layer.name(), layer.len()), ("l", 3));
        let [multi_point, polygon, line] = [0, 1, 2].map(|i| layer.feature(i).unwrap());
        assert!(layer.feature(3).is_err());

        // A multi-point is a point feature, its points one line; an extent
        // of twice `util::EXTENT` halves the coordinates.
        assert_eq!(multi_point.feature_type(), FeatureType::Point);
        assert_eq!(*multi_point.geometry().unwrap(), [vec![Point::new(1, 2), Point::new(3, 4)]]);
        assert_eq!(multi_point.id(), Identifier::Uint(10));
        // Decoding closes a polygon's rings.
        assert_eq!(polygon.feature_type(), FeatureType::Polygon);
        assert_eq!(
            *polygon.geometry().unwrap(),
            [vec![Point::new(0, 0), Point::new(50, 0), Point::new(50, 50), Point::new(0, 0)]]
        );
        assert_eq!(line.feature_type(), FeatureType::LineString);

        // 8-bit integers read as integers.
        // An absent value reads as none and is left out of the properties.
        assert_eq!(polygon.value_ref("small"), Some(ValueRef::Int(-1)));
        assert_eq!(polygon.value_ref("name"), Some(ValueRef::String("n")));
        assert_eq!(line.value_ref("name"), None);
        assert_eq!(line.properties(), PropertyMap::from([("small".to_owned(), Value::Int(-2))]));
        assert_eq!(line.value_ref("nothing"), None);
    }

    /// Clones share one decoding, which threads may race to make.
    #[test]
    fn clones_share_the_decoded_layers() {
        let path = Path::new(&std::env::var_os("CARGO_MANIFEST_DIR").unwrap())
            .join("testdata/test/fixtures/map/issue12432/0-0-0.mlt");
        let tile = MltTile::new(Arc::new(std::fs::read(path).unwrap()));
        let layers: Vec<usize> = std::thread::scope(|scope| {
            let threads: Vec<_> = (0..4)
                .map(|_| {
                    let tile = tile.clone();
                    scope.spawn(move || std::ptr::from_ref(tile.layer("admin").unwrap().unwrap().0) as usize)
                })
                .collect();
            threads.into_iter().map(|thread| thread.join().unwrap()).collect()
        });
        let here = std::ptr::from_ref(tile.layer("admin").unwrap().unwrap().0) as usize;
        assert!(layers.iter().all(|&layer| layer == here));
    }

    /// The point has an empty run in the triangle offsets, and the polygon's run comes after it.
    #[test]
    fn a_polygon_after_a_point_carries_its_triangles() {
        let mut layer = LayerWriter::new("l", EXTENT as u32).unwrap();
        let mut point = layer.feature(GeometryType::Point);
        point.points([Coord { x: 5, y: 5 }]).unwrap();
        point.finish().unwrap();
        let mut polygon = layer.feature(GeometryType::Polygon);
        polygon.exterior_ring([Coord { x: 0, y: 0 }, Coord { x: 100, y: 0 }, Coord { x: 100, y: 100 }]).unwrap();
        polygon.finish().unwrap();
        let config =
            EncoderConfig::from_profile(Profile::Web(Network::Offline)).with_tessellation(Tessellation::Always);
        let tile = MltTile::new(Arc::new(layer.encode(config).unwrap()));
        let polygon = tile.layer("l").unwrap().unwrap().feature(1).unwrap();
        assert_eq!(polygon.feature_type(), FeatureType::Polygon);
        assert_eq!(polygon.geometry().unwrap().triangles(), [1, 2, 0]);
    }

    #[test]
    #[expect(clippy::single_range_in_vec_init, reason = "a polygon of one ring")]
    fn rebases_corners_past_closing_vertices() {
        // Rings of 4, 0, 3 and 3 vertices, starting at vertex 10.
        // Decoding adds a closing vertex to each ring that isn't empty.
        let rings = [10..14, 14..14, 14..17, 17..20];
        assert_eq!(rebase_triangles(&[10, 13, 14, 16, 17, 19], &rings).as_deref(), Some(&[0, 3, 5, 7, 9, 11][..]));
        // One ring: its closing vertex moves nothing.
        assert_eq!(rebase_triangles(&[2, 3, 5], &[2..6]).as_deref(), Some(&[0, 1, 3][..]));
    }

    /// A varint holds a `u32` in at most five bytes, the fifth with its top
    /// four bits.
    #[test]
    fn a_varint_past_u32_max_is_rejected() {
        for (bytes, read) in [
            (&[0x00][..], Some((0, 1))),
            (&[0x96, 0x01], Some((150, 2))),
            (&[0xff, 0xff, 0xff, 0xff, 0x0f], Some((u32::MAX, 5))),
            (&[0x80, 0x80, 0x80, 0x80, 0x10], None),
            (&[0xff, 0xff, 0xff, 0xff, 0x7f], None),
            (&[0x80, 0x80], None),
        ] {
            assert_eq!(read_varint_u32(bytes), read, "{bytes:02x?}");
        }
    }

    #[test]
    #[expect(clippy::single_range_in_vec_init, reason = "a polygon of one ring")]
    fn rejects_corners_outside_the_feature() {
        // Past the feature's last vertex.
        assert_eq!(rebase_triangles(&[2, 3, 6], &[2..6]), None);
        assert_eq!(rebase_triangles(&[0, 1, 7], &[0..4, 4..7]), None);
        // Before its first.
        assert_eq!(rebase_triangles(&[1, 2, 3], &[2..6]), None);
        assert_eq!(rebase_triangles(&[5, 6, 4], &[5..9, 9..12]), None);
        // Without rings.
        assert_eq!(rebase_triangles(&[0, 1, 2], &[]), None);
    }

    #[test]
    fn has_layer_and_layer_decode_lazily_per_layer() {
        let path = Path::new(&std::env::var_os("CARGO_MANIFEST_DIR").unwrap())
            .join("testdata/test/fixtures/map/issue12432/0-0-0.mlt");
        let tile = MltTile::new(Arc::new(std::fs::read(path).unwrap()));
        assert!(tile.has_layer("admin").unwrap());
        assert!(tile.has_layer("water").unwrap());
        assert!(!tile.has_layer("nonexistent").unwrap());
        assert!(tile.slots().unwrap().iter().all(|slot| slot.decoded.get().is_none()));

        let admin = tile.layer("admin").unwrap().unwrap();
        assert!(admin.len() > 0);
        let decoded_names: Vec<&str> = tile
            .slots()
            .unwrap()
            .iter()
            .filter(|slot| slot.decoded.get().is_some())
            .map(|slot| slot.name.as_str())
            .collect();
        assert_eq!(decoded_names, ["admin"]);
    }

    #[test]
    fn shared_dict_children_share_one_corpus_and_group() {
        let mut layer = LayerWriter::new("places", 4096).unwrap();
        let name_en = layer.add_property("name:en", PropKind::Str).unwrap();
        let name_fr = layer.add_property("name:fr", PropKind::Str).unwrap();
        let names = [("London", "Londres"), ("Paris", "Paris"), ("London", "Londres"), ("Rome", "Rome")];
        for (i, &(en, fr)) in names.iter().enumerate() {
            let mut f = layer.feature(GeometryType::Point);
            f.points([Coord { x: i as i32 * 10, y: 0 }]).unwrap();
            f.property(name_en, en).unwrap();
            if i != 1 {
                f.property(name_fr, fr).unwrap();
            }
            f.finish().unwrap();
        }
        let bytes = layer.encode(EncoderConfig::from_profile(Profile::Native(Network::Cellular4G))).unwrap();
        let tile = MltTile::new(Arc::new(bytes));
        let decoded = tile.layer("places").unwrap().unwrap();
        assert_eq!(decoded.feature(0).unwrap().value_ref("name:en"), Some(ValueRef::String("London")));
        assert_eq!(decoded.feature(0).unwrap().value_ref("name:fr"), Some(ValueRef::String("Londres")));
        assert_eq!(decoded.feature(1).unwrap().value_ref("name:fr"), None);
        if let (
            Some(Column { values: Values::Str { data: a, shared_dict: true, .. }, .. }),
            Some(Column { values: Values::Str { data: b, shared_dict: true, .. }, .. }),
        ) = (decoded.0.column("name:en"), decoded.0.column("name:fr"))
        {
            assert!(Arc::ptr_eq(a, b));
        }
        let groups = decoded.group_features(&["name:en".to_owned(), "name:fr".to_owned()]).unwrap();
        assert_eq!(groups.first.len(), 3);
    }
}
