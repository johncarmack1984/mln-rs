use std::sync::Arc;

use glam::Vec2;
use mln_engine::layer::binders::PaintBinders as _;
use mln_engine::text::atlas::ImagePositions;
use mln_engine::text::tagged_string::Section;
use mln_style::collections::VecMap;
use mln_style::crs::WorldMapping;
use mln_style::expression::Value;
use mln_style::expression::formatted::K_FORMATTED_SECTION_TEXT_COLOR;
use mln_style::feature::GeometryCoordinate;
use mln_style::range::Range;
use mln_style::tile_id::CanonicalTileID;

use super::SymbolLayout;
use crate::layers::segments::Indexed;
use crate::layers::symbol::alignment::Alignment;
use crate::layers::symbol::anchor::Anchor;
use crate::layers::symbol::bucket::{
    Buffer, PaintProperties, PlacedSymbol, QuadCorner, SymbolBucket, SymbolBucketStyle, SymbolLayoutFlags,
    SymbolSizeBinder, max_height_offset,
};
use crate::layers::symbol::feature::{SymbolFeature, VerticalText};
use crate::layers::symbol::instance::{Justification, LaidOutSymbol, SymbolInstance, WritingMode};
use crate::layers::symbol::pool::PoolRange;
use crate::layers::symbol::quads::SymbolQuad;

fn section_options_to_value(section: &Section) -> Value {
    let mut result = mln_style::expression::value::ObjectType::new();
    // TODO: Data driven properties that can be overridden on per section
    // basis. TextOpacity TextHaloColor TextHaloWidth TextHaloBlur
    if let Some(text_color) = section.options().and_then(|options| options.text_color) {
        result.insert(K_FORMATTED_SECTION_TEXT_COLOR.to_owned(), Value::Color(text_color));
    }
    Value::Object(result)
}

/// The distance along `line` from `anchor` to each of its vertices, on
/// either side of the anchor's segment; zeros for an anchor without one.
fn tile_distances(line: &[GeometryCoordinate], anchor: &Anchor) -> Vec<f32> {
    let mut distances = vec![0.0; line.len()];
    let Some(segment) = anchor.segment.filter(|&segment| segment < line.len()) else {
        return distances;
    };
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
    distances
}

/// Adds laid-out symbols' quads to a bucket's buffers, as runs.
struct BucketWriter<'a> {
    text: &'a mut Buffer,
    icon: &'a mut Buffer,
    sdf_icon: &'a mut Buffer,
    paint_properties: &'a mut VecMap<String, PaintProperties>,
    text_size: &'a SymbolSizeBinder,
    icon_size: &'a SymbolSizeBinder,
    /// The text's paint varies by section, so binders take each section's.
    section_overrides: bool,
    allow_vertical_placement: bool,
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

impl BucketWriter<'_> {
    /// Adds `laid_out`'s runs, and returns its symbol with them set.
    fn add(&mut self, laid_out: LaidOutSymbol, feature: &SymbolFeature) -> SymbolInstance {
        let LaidOutSymbol { mut symbol, quads, text_offset, icon_offset, .. } = laid_out;
        let (anchor, height_offset) = (symbol.anchor, symbol.height_offset);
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
            let size = self.icon_size.vertex_size_data(feature, self.canonical);
            let buffer = if icon.sdf { &mut *self.sdf_icon } else { &mut *self.icon };
            let map_aligned = icon.rotation == Alignment::Map;
            let mut add = |run_quads: &[SymbolQuad], writing_modes| {
                let line = PoolRange::extend(&mut buffer.pools.lines, quads.line.iter().copied());
                let info = run(size, icon_offset, writing_modes, line, PoolRange::default(), map_aligned);
                add_run(buffer, &info, run_quads, |_, _| {})
            };
            icon.run = add(quads.icon.as_deref().unwrap_or_default(), WritingMode::None);
            icon.vertical_run = quads.vertical_icon.as_deref().map(|run_quads| add(run_quads, WritingMode::Vertical));
            let length = buffer.attribute_data.len();
            let positions = ImagePositions::default();
            let cx = mln_engine::layer::binders::PopulateContext {
                feature,
                length,
                index: symbol.data_feature_index,
                pattern_positions: &positions,
                pattern_dependencies: None,
                canonical: self.canonical,
                world: self.world,
                formatted_section: &Value::Null,
            };
            for binders in self.paint_properties.values_mut() {
                binders.icon_binders.populate(&cx);
            }
        }

        if let Some(text) = &mut symbol.text
            && let Some(formatted_text) = &feature.formatted_text
        {
            let size = self.text_size.vertex_size_data(feature, self.canonical);
            let BucketWriter { text: buffer, paint_properties, canonical, world, section_overrides, .. } = self;
            // The text's runs share its line and the distances along it.
            let distances = tile_distances(&quads.line, &anchor);
            let tile_distances = PoolRange::extend(&mut buffer.pools.tile_distances, distances);
            let line = PoolRange::extend(&mut buffer.pools.lines, quads.line.iter().copied());

            // A label laid out vertically can have sections of its own:
            // font faces shape its upright and sideways runs apart.
            let vertical_sections = match feature.vertical_text.as_deref() {
                Some(VerticalText::Shaped(vertical)) => vertical.sections(),
                _ => formatted_text.sections(),
            };
            let mut section: Option<&Section> = None;
            let mut populate_section = |section: Option<&Section>, length: usize| {
                let section = section.map_or_else(
                    || Value::Object(mln_style::expression::value::ObjectType::new()),
                    section_options_to_value,
                );
                let positions = ImagePositions::default();
                let cx = mln_engine::layer::binders::PopulateContext {
                    feature,
                    length,
                    index: feature.index,
                    pattern_positions: &positions,
                    pattern_dependencies: None,
                    canonical,
                    world,
                    formatted_section: &section,
                };
                for binders in paint_properties.values_mut() {
                    binders.text_binders.populate(&cx);
                }
            };
            let mut add = |run_quads: &[SymbolQuad], writing_modes| {
                let sections =
                    if writing_modes == WritingMode::Vertical { vertical_sections } else { formatted_text.sections() };
                let info = run(size, text_offset, writing_modes, line, tile_distances, false);
                add_run(buffer, &info, run_quads, |quad, length| {
                    if *section_overrides && let Some(current) = sections.get(quad.section_index) {
                        if let Some(previous) = section
                            && !std::ptr::eq(previous, current)
                        {
                            populate_section(Some(previous), length);
                        }
                        section = Some(current);
                    }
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
            let length = buffer.attribute_data.len();
            populate_section(section.or_else(|| formatted_text.sections().first()), length);
        }
        symbol
    }
}

/// Adds `quads` to `buffer` as one run, and returns the run's index.
/// `before_quad` takes each quad, and the buffer's vertex count before its
/// vertices.
fn add_run(
    buffer: &mut Buffer,
    run: &RunInfo,
    quads: &[SymbolQuad],
    mut before_quad: impl FnMut(&SymbolQuad, usize),
) -> u32 {
    let mut glyph_offsets = PoolRange::at_end(&buffer.pools.glyph_offsets);
    let mut start_index = None;
    let (mut min_x, mut max_x) = (f32::INFINITY, f32::NEG_INFINITY);
    for quad in quads {
        before_quad(quad, buffer.attribute_data.len());
        let index = add_quad(buffer, run, quad);
        start_index.get_or_insert(index);
        let x = quad.glyph_offset.x;
        min_x = min_x.min(x + quad.tl.x.min(quad.tr.x).min(quad.bl.x).min(quad.br.x));
        max_x = max_x.max(x + quad.tl.x.max(quad.tr.x).max(quad.bl.x).max(quad.br.x));
        glyph_offsets.push(&mut buffer.pools.glyph_offsets, x);
    }
    let glyph_span = if min_x <= max_x { [min_x, max_x] } else { [0.0, 0.0] };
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
        start_index: start_index.unwrap_or(0),
        angle: run.angle,
        height_offset: run.height_offset,
    });
    (buffer.placed_symbols.len() - 1) as u32
}

/// Adds the vertices and triangles of `quad`, and returns the index of its
/// first vertex in its segment.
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
        first_load: bool,
        canonical: &CanonicalTileID,
        world: &WorldMapping,
    ) -> SymbolBucket {
        let style = SymbolBucketStyle {
            layout: Arc::clone(&self.layout),
            paint_properties: &self.layer_paint_properties,
            text_size: &self.text_size,
            icon_size: &self.icon_size,
            zoom: self.zoom as f32,
            canonical: *canonical,
            tile_pixel_ratio: self.tile_pixel_ratio,
            leader_id: Arc::clone(&self.bucket_leader_id),
            camera_filter: self.camera_filter.take(),
        };
        let flags = SymbolLayoutFlags {
            icons_need_linear: self.icons_need_linear,
            sort_features_by_y: self.sort_features_by_y,
            icons_in_text: self.icons_in_text,
            allow_vertical_placement: self.allow_vertical_placement,
            placement_modes: std::mem::take(&mut self.placement_modes),
        };
        let pools = std::mem::take(&mut self.symbol_instance_pools);
        let mut bucket = SymbolBucket::new(style, flags, Vec::new(), pools, std::mem::take(&mut self.sort_key_ranges));
        let section_overrides = bucket.has_format_section_overrides();
        let mut writer = BucketWriter {
            text: &mut bucket.text,
            icon: &mut bucket.icon,
            sdf_icon: &mut bucket.sdf_icon,
            paint_properties: &mut bucket.paint_properties,
            text_size: &bucket.text_size_binder,
            icon_size: &bucket.icon_size_binder,
            section_overrides,
            allow_vertical_placement: self.allow_vertical_placement,
            canonical,
            world,
        };
        let symbols: Vec<SymbolInstance> = std::mem::take(&mut self.symbols)
            .into_iter()
            .map(|laid_out| {
                let feature = &self.features[laid_out.feature];
                writer.add(laid_out, feature)
            })
            .collect();
        bucket.max_height_offset = max_height_offset(&symbols);
        bucket.symbol_instances = symbols;
        bucket.just_reloaded = crate::layers::symbol::bucket::JustReloaded::new(!first_load);
        bucket
    }
}

#[cfg(test)]
mod tests {
    use mln_style::geometry::Point;

    use super::tile_distances;
    use crate::layers::symbol::anchor::Anchor;

    #[test]
    fn tile_distances_measure_along_the_line_from_the_anchor() {
        let line = |ys: &[i16]| ys.iter().map(|&y| Point::new(1, y)).collect::<Vec<_>>();
        assert_eq!(tile_distances(&line(&[1]), &Anchor::new(1.0, 1.0, 0.0, Some(0))), [0.0]);
        assert_eq!(tile_distances(&line(&[1, 2, 3, 4]), &Anchor::new(1.0, 3.0, 0.0, Some(2))), [2.0, 1.0, 0.0, 1.0]);
        assert_eq!(tile_distances(&line(&[]), &Anchor::new(1.0, 1.0, 0.0, None)), Vec::<f32>::new());
        // An anchor off the line's segments measures nothing.
        assert_eq!(tile_distances(&line(&[1, 2]), &Anchor::new(1.0, 1.0, 0.0, Some(5))), [0.0, 0.0]);
    }
}
