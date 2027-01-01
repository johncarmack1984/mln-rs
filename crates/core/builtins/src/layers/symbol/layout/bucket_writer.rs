use std::sync::Arc;

use glam::Vec2;
use mln_engine::MapMode;
use mln_engine::draw::rows::FeatureRowVertex;
use mln_engine::layer::BuildCx;
use mln_engine::layer::binders::{PaintBinders as _, PopulateContext};
use mln_engine::text::atlas::ImagePositions;
use mln_engine::text::glyph::GlyphPositions;
use mln_engine::text::tagged_string::Section;
use mln_engine::tile::TileLayer;
use mln_style::collections::VecMap;
use mln_style::constants::EXTENT;
use mln_style::crs::WorldMapping;
use mln_style::error::Error;
use mln_style::expression::Value;
use mln_style::expression::formatted::K_FORMATTED_SECTION_TEXT_COLOR;
use mln_style::feature::GeometryCoordinate;
use mln_style::hash::HashMap;
use mln_style::layers::Symbol;
use mln_style::range::Range;
use mln_style::tile_id::CanonicalTileID;

use super::instances::FeatureSymbols;
use super::{SymbolBuildScratch, SymbolLayout};
use crate::layers::segments::Indexed;
use crate::layers::symbol::alignment::Alignment;
use crate::layers::symbol::anchor::Anchor;
use crate::layers::symbol::bucket::{
    Buffer, JustReloaded, PaintProperties, PlacedSymbol, QuadCorner, SortKeyRange, SymbolBucket, SymbolBucketStyle,
    SymbolLayoutFlags, SymbolSizeBinder, max_height_offset,
};
use crate::layers::symbol::feature::VerticalText;
use crate::layers::symbol::instance::{Justification, SymbolInstance, SymbolInstancePools, SymbolQuadSet, WritingMode};
use crate::layers::symbol::pool::PoolRange;
use crate::layers::symbol::quads::SymbolQuad;

fn section_options_to_value(section: &Section) -> Value {
    let mut result = mln_style::expression::value::ObjectType::new();
    // TODO: Data driven properties that can be overridden on per section
    // basis. TextOpacity TextHaloColor TextHaloWidth TextHaloBlur
    if let Some(text_color) = section.options().and_then(|options| options.text_color) {
        result.insert(K_FORMATTED_SECTION_TEXT_COLOR.to_owned(), Value::Color(text_color));
    }
    if let Some(colors) = section.options().and_then(|options| options.override_colors.as_ref()) {
        result.extend(colors.iter().map(|(key, color)| (key.clone(), Value::Color(*color))));
    }
    Value::Object(result)
}

/// Appends to `pool` the distance along `line` from `anchor` to each of its
/// vertices, on either side of the anchor's segment (zeros for an anchor
/// without one), and returns its [`PoolRange`].
fn push_tile_distances(pool: &mut Vec<f32>, line: &[GeometryCoordinate], anchor: &Anchor) -> PoolRange {
    let start = pool.len();
    pool.resize(start + line.len(), 0.0);
    let range = PoolRange::from_range(start, line.len());
    let Some(segment) = anchor.segment.filter(|&segment| segment < line.len()) else {
        return range;
    };
    let distances = &mut pool[start..start + line.len()];
    let point = |i: usize| Vec2::new(f32::from(line[i].x), f32::from(line[i].y));
    let mut walk = |vertices: &mut dyn Iterator<Item = usize>| {
        let (mut sum, mut previous) = (0.0, anchor.point);
        for i in vertices {
            sum += previous.distance(point(i));
            distances[i] = sum;
            previous = point(i);
        }
    };
    walk(&mut (segment + 1..line.len()));
    walk(&mut (0..=segment).rev());
    range
}

/// Different sections of a feature can share paint if their overrides agree.
/// Use the straight color bits to keep even out-of-gamut colors distinct.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct TextPaintKey {
    feature: usize,
    paint: SectionPaint,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum SectionPaint {
    Plain,
    Foreground([u32; 4]),
    // Vertical shaping can split the same label into different sections.
    Palette { index: usize, vertical: bool },
}

/// Adds laid-out symbols' quads to a bucket's buffers, as runs.
pub(super) struct BucketWriter<'a, 'cx> {
    pub(super) cx: &'a mut BuildCx<'cx, Symbol>,
    text: &'a mut Buffer,
    icon: &'a mut Buffer,
    sdf_icon: &'a mut Buffer,
    paint_properties: &'a mut VecMap<String, PaintProperties>,
    text_size: &'a SymbolSizeBinder,
    icon_size: &'a SymbolSizeBinder,
    symbol_instances: &'a mut Vec<SymbolInstance>,
    symbol_instance_pools: &'a mut SymbolInstancePools,
    sort_key_ranges: &'a mut Vec<SortKeyRange>,
    /// The text's paint varies by section, so binders take each section's.
    section_overrides: bool,
    // Repeated anchors and alternative placements share the same paint.
    // RGBA and SDF icons share one set of rows across both vertex buffers.
    icon_rows: Option<HashMap<usize, u32>>,
    text_rows: Option<HashMap<TextPaintKey, u32>>,
    allow_vertical_placement: bool,
    sort_features_by_key: bool,
    mode: MapMode,
    canonical: &'a CanonicalTileID,
    world: &'a WorldMapping,
}

/// What the quads of a run share.
#[derive(Clone, Copy)]
struct RunInfo {
    anchor: Anchor,
    height_offset: f32,
    size: Range<f32>,
    offset: [f32; 2],
    writing_modes: WritingMode,
    angle: f32,
    line: PoolRange,
    tile_distances: PoolRange,
    sort_key: f32,
    /// Whether the run is of an icon that turns with the map.
    map_aligned: bool,
}

impl BucketWriter<'_, '_> {
    /// Current number of emitted symbols (used as each feature's `sort_index`).
    pub(super) fn symbol_count(&self) -> usize {
        self.symbol_instances.len()
    }

    /// Adds `symbols`' symbol at `anchor` directly into the bucket's buffers
    /// and instance lists. Outside tile mode, only a symbol anchored inside
    /// the tile is added.
    pub(super) fn add_symbol(
        &mut self,
        anchor: Anchor,
        line: &[GeometryCoordinate],
        quads: &SymbolQuadSet,
        symbols: &FeatureSymbols<'_>,
    ) {
        let tile = 0.0..EXTENT as f32;
        if self.mode != MapMode::Tile && !(tile.contains(&anchor.point.x) && tile.contains(&anchor.point.y)) {
            return;
        }
        let feature = symbols.feature;
        let tile_feature = symbols.tile_feature;
        let mut symbol = symbols.symbol(anchor, line, quads, self.symbol_instance_pools);
        let (anchor, height_offset) = (symbol.anchor, symbol.height_offset);
        let text_offset = symbols.shaped.text_offset;
        let icon_offset = symbols.shaped.icon_offset;
        let allow_vertical_placement = self.allow_vertical_placement;
        let run = |size, offset, writing_modes, line, tile_distances, map_aligned| RunInfo {
            anchor,
            height_offset,
            size,
            offset,
            writing_modes,
            angle: if allow_vertical_placement && writing_modes == WritingMode::Vertical {
                std::f32::consts::FRAC_PI_2
            } else {
                0.0
            },
            line,
            tile_distances,
            sort_key: feature.sort_key,
            map_aligned,
        };

        // Icons go first, so that a text's runs follow its icon's.
        if let Some(icon) = &mut symbol.icon {
            let size = self.icon_size.vertex_size_data(tile_feature, self.canonical, symbols.shaped.icon_size);
            let buffer = if icon.sdf { &mut *self.sdf_icon } else { &mut *self.icon };
            let map_aligned = icon.rotation == Alignment::Map;
            let mut add = |run_quads: &[SymbolQuad], writing_modes| {
                let line = PoolRange::extend(&mut buffer.pools.lines, line.iter().copied());
                let info = run(size, icon_offset, writing_modes, line, PoolRange::default(), map_aligned);
                add_run(buffer, &info, run_quads, |_| None)
            };
            icon.run = add(if quads.has_icon { &quads.icon } else { &[] }, WritingMode::None);
            icon.vertical_run = quads.has_vertical_icon.then(|| add(&quads.vertical_icon, WritingMode::Vertical));
            if let Some(rows) = &mut self.icon_rows
                && buffer.attribute_data.len() > buffer.features.len()
            {
                let next = rows.len() as u32;
                let row = *rows.entry(symbol.data_feature_index).or_insert_with(|| {
                    let cx = PopulateContext {
                        feature: tile_feature,
                        length: next as usize + 1,
                        index: symbol.data_feature_index,
                        pattern_positions: &ImagePositions::default(),
                        pattern_dependencies: None,
                        canonical: self.canonical,
                        world: self.world,
                        formatted_section: &Value::Null,
                    };
                    for binders in self.paint_properties.values_mut() {
                        binders.icon_binders.populate(&cx);
                    }
                    next
                });
                buffer.features.get_mut().resize(buffer.attribute_data.len(), FeatureRowVertex { row });
            }
        }

        if let Some(text) = &mut symbol.text
            && let Some(formatted_text) = &feature.formatted_text
        {
            let size = self.text_size.vertex_size_data(tile_feature, self.canonical, feature.text_sizes[1]);
            let BucketWriter { text: buffer, paint_properties, canonical, world, section_overrides, text_rows, .. } =
                self;
            // The text's runs share its line and the distances along it.
            let tile_distances = push_tile_distances(&mut buffer.pools.tile_distances, line, &anchor);
            let line = PoolRange::extend(&mut buffer.pools.lines, line.iter().copied());

            // A label laid out vertically can have sections of its own:
            // font faces shape its upright and sideways runs apart.
            let vertical_sections = match feature.vertical_text.as_deref() {
                Some(VerticalText::Shaped(vertical)) => vertical.sections(),
                _ => formatted_text.sections(),
            };
            let mut add = |run_quads: &[SymbolQuad], writing_modes| {
                let sections =
                    if writing_modes == WritingMode::Vertical { vertical_sections } else { formatted_text.sections() };
                let info = run(size, text_offset, writing_modes, line, tile_distances, false);
                let mut last = None;
                add_run(buffer, &info, run_quads, |quad| {
                    let rows = text_rows.as_mut()?;
                    let index = (*section_overrides).then_some(quad.section_index);
                    if let Some((previous, vertex)) = last
                        && previous == index
                    {
                        return Some(vertex);
                    }
                    let section = index.and_then(|i| sections.get(i));
                    let paint = match section.and_then(Section::options) {
                        Some(s) if s.override_colors.is_some() => SectionPaint::Palette {
                            index: quad.section_index,
                            vertical: writing_modes == WritingMode::Vertical,
                        },
                        Some(s) => s.text_color.map_or(SectionPaint::Plain, |c| {
                            SectionPaint::Foreground(c.straight_rgba().map(f32::to_bits))
                        }),
                        None => SectionPaint::Plain,
                    };
                    let key = TextPaintKey { feature: feature.index, paint };
                    let next = rows.len() as u32;
                    let row = *rows.entry(key).or_insert_with(|| {
                        let section = section.map_or_else(
                            || Value::Object(mln_style::expression::value::ObjectType::new()),
                            section_options_to_value,
                        );
                        let cx = PopulateContext {
                            feature: tile_feature,
                            length: next as usize + 1,
                            index: feature.index,
                            pattern_positions: &ImagePositions::default(),
                            pattern_dependencies: None,
                            canonical,
                            world,
                            formatted_section: &section,
                        };
                        for binders in paint_properties.values_mut() {
                            binders.text_binders.populate(&cx);
                        }
                        next
                    });
                    let vertex = FeatureRowVertex { row };
                    last = Some((index, vertex));
                    Some(vertex)
                })
            };
            let writing_modes = quads.text_writing_modes();
            if quads.single_line {
                text.runs.horizontal = [Some(add(&quads.horizontal[Justification::Right as usize], writing_modes)); 3];
            } else {
                for justification in Justification::ALL {
                    let run_quads = &quads.horizontal[justification as usize];
                    if !run_quads.is_empty() {
                        text.runs.horizontal[justification as usize] = Some(add(run_quads, writing_modes));
                    }
                }
            }
            if !quads.vertical.is_empty() {
                text.runs.vertical = Some(add(&quads.vertical, WritingMode::Vertical));
            }
        }

        symbols.record_images(self.symbol_instances.len(), self.symbol_instance_pools);
        self.symbol_instances.push(symbol);
        if self.sort_features_by_key {
            let len = self.symbol_instances.len();
            match self.sort_key_ranges.last_mut() {
                Some(last) if last.sort_key == feature.sort_key => last.end = len,
                _ => self.sort_key_ranges.push(SortKeyRange { sort_key: feature.sort_key, start: len - 1, end: len }),
            }
        }
    }
}

/// Adds `quads` to `buffer` as one run, and returns the run's index.
/// `paint_row` selects the text paint for each glyph's formatted section.
fn add_run(
    buffer: &mut Buffer,
    run: &RunInfo,
    quads: &[SymbolQuad],
    mut paint_row: impl FnMut(&SymbolQuad) -> Option<FeatureRowVertex>,
) -> u32 {
    let mut glyph_offsets = PoolRange::at_end(&buffer.pools.glyph_offsets);
    let mut start_index = None;
    let (mut min_x, mut max_x) = (f32::INFINITY, f32::NEG_INFINITY);
    let (mut min_center, mut max_center) = (f32::INFINITY, f32::NEG_INFINITY);
    for quad in quads {
        if let Some(row) = paint_row(quad) {
            buffer.features.get_mut().extend([row; 4]);
        }
        let index = add_quad(buffer, run, quad);
        start_index.get_or_insert(index);
        let x = quad.glyph_offset.x;
        min_x = min_x.min(x + quad.tl.x.min(quad.tr.x).min(quad.bl.x).min(quad.br.x));
        max_x = max_x.max(x + quad.tl.x.max(quad.tr.x).max(quad.bl.x).max(quad.br.x));
        min_center = min_center.min(quad.glyph_center_x);
        max_center = max_center.max(quad.glyph_center_x);
        glyph_offsets.push(&mut buffer.pools.glyph_offsets, x);
    }
    let glyph_span = if min_x <= max_x { [min_x, max_x] } else { [0.0, 0.0] };
    let glyph_center_span = if min_center <= max_center { [min_center, max_center] } else { [0.0, 0.0] };
    buffer.placed_symbols.push(PlacedSymbol {
        anchor_point: run.anchor.point,
        segment: run.anchor.segment.unwrap_or(0),
        lower_size: run.size.min,
        upper_size: run.size.max,
        line_offset: run.offset,
        writing_modes: run.writing_modes,
        line: run.line,
        tile_distances: run.tile_distances,
        glyph_offsets,
        glyph_span,
        glyph_center_span,
        start_index: start_index.unwrap_or(0),
        angle: run.angle,
        height_offset: run.height_offset,
    });
    (buffer.placed_symbols.len() - 1) as u32
}

/// Adds the vertices and triangles of `quad`, and returns the index of its
/// first vertex in its segment.
#[cfg_attr(mln_wasm_opt_speed, optimize(speed))]
fn add_quad(buffer: &mut Buffer, run: &RunInfo, quad: &SymbolQuad) -> usize {
    let tex = quad.tex;
    let (tl, br) = (quad.pixel_offset_tl, quad.pixel_offset_br);
    let corner = |offset, tex, pixel_offset| QuadCorner { offset, tex, pixel_offset };
    let corners = [
        corner(quad.tl, [tex.x, tex.y], tl),
        corner(quad.tr, [tex.x + tex.w, tex.y], Vec2::new(br.x, tl.y)),
        corner(quad.bl, [tex.x, tex.y + tex.h], Vec2::new(tl.x, br.y)),
        corner(quad.br, [tex.x + tex.w, tex.y + tex.h], br),
    ];
    let anchor = run.anchor.point;
    let first = buffer.attribute_data.len();
    buffer
        .attribute_data
        .get_mut()
        .extend(corners.map(|corner| SymbolBucket::layout_vertex(anchor, quad, corner, run.size, run.height_offset)));
    // The icons that turn with the map and the rest draw the same vertices
    // with triangles of their own. A segment ends where the other's quads
    // come between, so that drawing the segments of both in the order of
    // their vertices keeps the quads' order.
    let triangles = if run.map_aligned { &mut buffer.map_triangles } else { &mut buffer.triangles };
    let mut triangles = Indexed { indexes: &mut triangles.indexes, segments: &mut triangles.segments };
    triangles.add_keyed(buffer.attribute_data.get_mut(), first, run.sort_key, [[0, 1, 2], [1, 2, 3]])
}

impl SymbolLayout {
    pub(super) fn build_bucket(
        &mut self,
        source_layer: &TileLayer<'_>,
        glyphs: &GlyphPositions,
        icons: &ImagePositions,
        cx: &mut BuildCx<'_, Symbol>,
    ) -> Result<Option<SymbolBucket>, Error> {
        let canonical = cx.canonical();
        let world = cx.world();
        let style = SymbolBucketStyle {
            layout: Arc::clone(&self.layout),
            paint_properties: &self.layer_paint_properties,
            text_size: &self.text_size,
            icon_size: &self.icon_size,
            zoom: self.zoom as f32,
            canonical: *canonical,
            tile_pixel_ratio: self.tile_pixel_ratio,
            leader_id: Arc::clone(&self.bucket_leader_id),
            source_layer_name: Arc::clone(&self.source_layer_name),
            camera_filter: self.camera_filter.take(),
        };
        let flags = SymbolLayoutFlags {
            icons_need_linear: self.icons_need_linear,
            sort_features_by_y: self.sort_features_by_y,
            text_images: self.text_images,
            allow_vertical_placement: self.allow_vertical_placement,
            placement_modes: std::mem::take(&mut self.placement_modes),
        };
        let mut bucket = SymbolBucket::new(style, flags, Vec::new(), SymbolInstancePools::default(), Vec::new());
        let section_overrides = bucket.has_format_section_overrides();
        let icon_rows = bucket
            .paint_properties
            .values()
            .any(|p| p.icon_binders.interleaved_vertex_buffer.stride != 0)
            .then(HashMap::default);
        let text_rows = bucket
            .paint_properties
            .values()
            .any(|p| p.text_binders.interleaved_vertex_buffer.stride != 0)
            .then(HashMap::default);
        let mut writer = BucketWriter {
            cx,
            icon_rows,
            text_rows,
            text: &mut bucket.text,
            icon: &mut bucket.icon,
            sdf_icon: &mut bucket.sdf_icon,
            paint_properties: &mut bucket.paint_properties,
            text_size: &bucket.text_size_binder,
            icon_size: &bucket.icon_size_binder,
            symbol_instances: &mut bucket.symbol_instances,
            symbol_instance_pools: &mut bucket.symbol_instance_pools,
            sort_key_ranges: &mut bucket.sort_key_ranges,
            section_overrides,
            allow_vertical_placement: self.allow_vertical_placement,
            sort_features_by_key: self.sort_features_by_key,
            mode: self.mode,
            canonical,
            world,
        };
        SymbolBuildScratch::with_shared(|scratch| {
            self.prepare_symbols(source_layer, glyphs, icons, &mut writer, scratch)
        })?;
        if bucket.symbol_instances.is_empty() {
            return Ok(None);
        }
        bucket.icons_need_linear |= self.icons_need_linear;
        bucket.text_images = self.text_images;
        bucket.max_height_offset = max_height_offset(&bucket.symbol_instances);
        bucket.just_reloaded = JustReloaded::new(!cx.first_load());
        Ok(Some(bucket))
    }
}

#[cfg(test)]
mod tests {
    use mln_style::geometry::Point;

    use super::push_tile_distances;
    use crate::layers::symbol::anchor::Anchor;

    #[test]
    fn tile_distances_measure_along_the_line_from_the_anchor() {
        let line = |ys: &[i16]| ys.iter().map(|&y| Point::new(1, y)).collect::<Vec<_>>();
        let distances = |ys: &[i16], anchor: Anchor| {
            let mut pool = Vec::new();
            let _ = push_tile_distances(&mut pool, &line(ys), &anchor);
            pool
        };
        assert_eq!(distances(&[1], Anchor::new(1.0, 1.0, 0.0, Some(0))), [0.0]);
        assert_eq!(distances(&[1, 2, 3, 4], Anchor::new(1.0, 3.0, 0.0, Some(2))), [2.0, 1.0, 0.0, 1.0]);
        assert_eq!(distances(&[], Anchor::new(1.0, 1.0, 0.0, None)), Vec::<f32>::new());
        // An anchor off the line's segments measures nothing.
        assert_eq!(distances(&[1, 2], Anchor::new(1.0, 1.0, 0.0, Some(5))), [0.0, 0.0]);
    }
}
