use std::borrow::Cow;

use glam::Vec2;
use mln_engine::MapMode;
use mln_engine::text::atlas::ImagePositions;
use mln_engine::text::glyph::Shaping;
use mln_engine::text::shaping::PositionedIcon;
use mln_engine::tile::Feature;
use mln_style::constants::{EXTENT, TILE_SIZE_D};
use mln_style::error::Error;
use mln_style::feature::{GeometryCollection, GeometryCoordinate, GeometryTileFeature, signed_area};
use mln_style::geometry::{FeatureType, Point};
use mln_style::layers::symbol_layer_properties::layout_slots;
use mln_style::layers::{SYMBOL_LAYOUT_SCHEMA, SymbolLayout};
use mln_style::padding::Padding;
use mln_style::property::DataDriven;
use mln_style::types::{IconTextFitType, SymbolPlacementType, TextRotationAlignmentType};
use smallvec::SmallVec;

use super::bucket_writer::BucketWriter;
use super::shaping::ShapedFeature;
use super::{AnchorScratch, CutTransform, SymbolBuildScratch, SymbolTileLayout, feature_context};
use crate::layers::clip_lines::clip_lines;
use crate::layers::symbol::alignment::{Alignment, icon_rotation};
use crate::layers::symbol::anchor::{Anchor, line_around, line_length, point_along};
use crate::layers::symbol::anchors::{LineAnchor, LineLabel, center_anchor, line_anchors_where};
use crate::layers::symbol::feature::SymbolFeature;
use crate::layers::symbol::instance::{
    IconPart, Justification, SymbolInstance, SymbolInstancePools, SymbolQuadSet, TextPart, TextRuns,
};
use crate::layers::symbol::placement::collision_feature::{AlongLine, BoxLayout, CollisionBox, CollisionFeature};
use crate::layers::symbol::polylabel;
use crate::layers::symbol::pool::PoolRange;
use crate::layers::symbol::quads::{GlyphQuadLayout, SymbolQuads, glyph_quads, icon_quads};

/// What the symbols of one feature share: its shapes, and how its quads and
/// collision boxes are laid out.
pub(super) struct FeatureSymbols<'a> {
    pub(super) feature: &'a SymbolFeature,
    pub(super) tile_feature: &'a dyn GeometryTileFeature,
    pub(super) shaped: &'a ShapedFeature,
    /// The icon fitted to the vertical text.
    vertical_icon: Option<&'a PositionedIcon>,
    icons: &'a ImagePositions,
    text_placement: SymbolPlacementType,
    text_rotation_alignment: TextRotationAlignmentType,
    text_rotate: f32,
    icon_rotate: f32,
    icon_rotation: Alignment,
    has_icon_text_fit: bool,
    allow_vertical_placement: bool,
    overscaling: f32,
    text_box_scale: f32,
    text_padding: f32,
    icon_box_scale: f32,
    icon_padding: Padding,
    height_offset: f32,
    sort_index: usize,
    key: &'a str,
}

impl FeatureSymbols<'_> {
    /// Writes the quads of the feature's symbols into `out`, reusing its
    /// buffers across features.
    #[cfg_attr(mln_wasm_opt_speed, optimize(speed))]
    fn fill_quads(&self, out: &mut SymbolQuadSet) {
        out.clear();
        let text = &self.shaped.text;
        let quad_layout = GlyphQuadLayout {
            offset: self.shaped.text_offset,
            rotate: self.text_rotate,
            rotation_alignment: self.text_rotation_alignment,
            placement: self.text_placement,
            allow_vertical_placement: self.allow_vertical_placement,
        };
        let glyphs = |shaping: &Shaping, target: &mut SymbolQuads| {
            glyph_quads(shaping, &quad_layout, self.icons, target);
        };
        let icon = |icon: &PositionedIcon, target: &mut SymbolQuads| {
            icon_quads(icon, self.shaped.icon_size, self.icon_rotate, self.has_icon_text_fit, target);
        };
        out.single_line = text.single_line;
        if text.single_line {
            if let Some(shaping) = text.any_horizontal() {
                glyphs(shaping, &mut out.horizontal[Justification::Right as usize]);
            }
        } else {
            for justification in Justification::ALL {
                let shaping = text.get(justification);
                if !shaping.is_empty() {
                    glyphs(shaping, &mut out.horizontal[justification as usize]);
                }
            }
        }
        if !text.vertical.is_empty() {
            glyphs(&text.vertical, &mut out.vertical);
        }
        if let Some(shaped_icon) = self.shaped.icon.as_ref() {
            icon(shaped_icon, &mut out.icon);
            out.has_icon = true;
            if let Some(vertical_icon) = self.vertical_icon {
                icon(vertical_icon, &mut out.vertical_icon);
                out.has_vertical_icon = true;
            }
        }
    }

    pub(super) fn record_images(&self, symbol: usize, pools: &mut SymbolInstancePools) {
        let mut record = |name: &str, inline| {
            pools.images.push(crate::layers::symbol::instance::PlacedImage { symbol, name: name.to_owned(), inline });
        };
        if self.shaped.icon.as_ref().is_some_and(|icon| icon.image.dynamic)
            && let Some(icon) = &self.feature.icon
        {
            record(&icon.id, false);
        }
        if let Some(text) = &self.feature.formatted_text {
            for section in text.sections() {
                if let mln_engine::text::Section::Image { id, .. } = section
                    && self.icons.get(id.as_str()).is_some_and(|image| image.dynamic)
                {
                    record(id, true);
                }
            }
        }
    }

    /// The feature's symbol at `anchor`, whose collision boxes and key go to
    /// `pools`.
    pub(super) fn symbol(
        &self,
        anchor: Anchor,
        line: &[GeometryCoordinate],
        quads: &SymbolQuadSet,
        pools: &mut SymbolInstancePools,
    ) -> SymbolInstance {
        // Vertical text turns its boxes a quarter.
        const VERTICAL_ROTATION: f32 = 90.0;
        let along_line = (self.text_placement != SymbolPlacementType::Point).then_some(AlongLine {
            line,
            overscaling: self.overscaling,
            offset: self.shaped.text_offset,
        });
        let text_feature = |shaping: &Shaping, rotate: f32, boxes: &mut Vec<CollisionBox>| {
            let layout = BoxLayout { scale: self.text_box_scale, padding: Padding::uniform(self.text_padding), rotate };
            CollisionFeature::new_text(&anchor, shaping, along_line, &layout, boxes)
        };
        let icon_feature = |icon: &PositionedIcon, rotate: f32, boxes: &mut Vec<CollisionBox>| {
            let layout = BoxLayout { scale: self.icon_box_scale, padding: self.icon_padding, rotate };
            CollisionFeature::new_icon(&anchor, Some(icon), &layout, boxes)
        };
        let text = &self.shaped.text;
        let vertical = self.allow_vertical_placement && !text.vertical.is_empty();
        let text_part = quads.has_text().then(|| TextPart {
            runs: TextRuns::default(),
            collision: text_feature(text.any(), self.text_rotate, &mut pools.collision_boxes),
            vertical_collision: vertical.then(|| {
                text_feature(&text.vertical, self.text_rotate + VERTICAL_ROTATION, &mut pools.collision_boxes)
            }),
            box_scale: self.text_box_scale,
            variable_anchors: self.shaped.variable_anchors.clone(),
        });
        let icon_part = self.shaped.icon.as_ref().map(|icon| IconPart {
            run: 0,
            vertical_run: None,
            collision: icon_feature(icon, self.icon_rotate, &mut pools.collision_boxes),
            vertical_collision: self
                .vertical_icon
                .filter(|_| vertical)
                .map(|icon| icon_feature(icon, self.icon_rotate + VERTICAL_ROTATION, &mut pools.collision_boxes)),
            sdf: icon.image.sdf,
            rotation: self.icon_rotation,
        });
        SymbolInstance {
            anchor,
            key: PoolRange::extend(&mut pools.keys, self.key.bytes()),
            data_feature_index: self.feature.index,
            sort_index: self.sort_index,
            height_offset: self.height_offset,
            text: text_part,
            icon: icon_part,
        }
    }
}

/// Parameters for laying out a cut tile's whole ancestor-unit feature.
#[derive(Clone, Copy)]
struct WholePlacement<'a> {
    cut: CutTransform,
    placement: SymbolPlacementType,
    line_label: &'a LineLabel,
    spacing: f32,
    max_angle: f32,
}

/// Classifies `geometry`'s rings into polygon ranges inside `ring_order` /
/// `polygon_ranges` without cloning rings, mirroring `classify_rings`.
fn classify_ring_indices(
    geometry: &GeometryCollection,
    ring_order: &mut Vec<usize>,
    polygon_ranges: &mut Vec<std::ops::Range<usize>>,
) {
    ring_order.clear();
    polygon_ranges.clear();
    if geometry.len() <= 1 {
        if !geometry.is_empty() {
            ring_order.push(0);
            polygon_ranges.push(0..1);
        }
        return;
    }
    let mut exterior = None;
    let mut poly_start = 0;
    for (idx, ring) in geometry.iter().enumerate() {
        let area = signed_area(ring);
        if area == 0.0 {
            continue;
        }
        let clockwise = area > 0.0;
        if *exterior.get_or_insert(clockwise) == clockwise && ring_order.len() > poly_start {
            polygon_ranges.push(poly_start..ring_order.len());
            poly_start = ring_order.len();
        }
        ring_order.push(idx);
    }
    if ring_order.len() > poly_start {
        polygon_ranges.push(poly_start..ring_order.len());
    }
}

impl SymbolTileLayout {
    /// Adds the symbols of `feature` at each of its anchors, streaming them
    /// directly into `writer` while reusing `scratch`'s working buffers.
    pub(super) fn add_feature(
        &mut self,
        feature: &SymbolFeature,
        tile_feature: &Feature<'_>,
        mut shaped: ShapedFeature,
        icons: &ImagePositions,
        writer: &mut BucketWriter<'_, '_>,
        scratch: &mut SymbolBuildScratch,
    ) -> Result<(), Error> {
        const GLYPH_SIZE: f32 = 24.0;
        let geometry: Cow<'_, GeometryCollection> = match feature.geometry() {
            Some(geometry) => Cow::Borrowed(geometry),
            None => tile_feature.geometry()?,
        };
        let geometry: &GeometryCollection = geometry.as_ref();
        if geometry.is_empty() {
            return Ok(());
        }

        let layout = SymbolLayout::new(&self.layout);
        let context = feature_context(self.zoom, tile_feature, &self.canonical_id, &self.world);

        // A text size from a high zoom level, the same for every zoom, so
        // that labels keep their anchors as the map zooms.
        let text_max_size = DataDriven::<f32>::new(&self.text_size).evaluate(&feature_context(
            18.0,
            tile_feature,
            &self.canonical_id,
            &self.world,
        ));
        let text_max_box_scale = self.tile_pixel_ratio * text_max_size / GLYPH_SIZE;
        let symbol_spacing = self.tile_pixel_ratio * layout.symbol_spacing().max(1.0);
        let text_max_angle = layout.text_max_angle().to_radians();
        let placement = layout.symbol_placement();
        let text_rotation_alignment = layout.text_rotation_alignment();
        let text_placement = if text_rotation_alignment == TextRotationAlignmentType::Viewport {
            SymbolPlacementType::Point
        } else {
            placement
        };

        let icon_text_fit = layout.icon_text_fit();
        let has_icon_text_fit = icon_text_fit != IconTextFitType::None;
        let font_scale = shaped.text_size / GLYPH_SIZE;
        let icon_size = shaped.icon_size;
        let mut vertical_icon = None;
        if let Some(icon) = shaped.icon.as_mut()
            && has_icon_text_fit
        {
            let icon_text_fit_padding = layout.icon_text_fit_padding();
            let icon_offset = shaped.icon_offset;
            let mut fit = |icon: &mut PositionedIcon, text: &Shaping| {
                icon.fit_to_text(text, icon_text_fit, icon_text_fit_padding, icon_offset, font_scale, icon_size);
                if icon.image.is_scalable()
                    && let Some(image) = &feature.icon
                {
                    let [width, height] = icon.image.display_size();
                    let bounds = icon.text_fit_bounds();
                    let stretch = (bounds.width() / width).max(bounds.height() / height);
                    writer.cx.need_placed_icon(&image.id, stretch * image.scale);
                }
            };
            if self.allow_vertical_placement && !shaped.text.vertical.is_empty() {
                let mut vertical = icon.clone();
                fit(&mut vertical, &shaped.text.vertical);
                vertical_icon = Some(vertical);
            }
            if let Some(text) = shaped.text.any_horizontal() {
                fit(icon, text);
            }
        }

        let has_icon = shaped.icon.is_some();
        let icon_rotate = if has_icon { layout.icon_rotate().evaluate(&context) } else { 0.0 };
        let icon_rotation_alignment = if has_icon {
            layout.icon_rotation_alignment().evaluate(&context)
        } else {
            SYMBOL_LAYOUT_SCHEMA.default_value(layout_slots::ICON_ROTATION_ALIGNMENT)
        };
        let icon_padding = if has_icon {
            layout.icon_padding().evaluate(&context) * self.tile_pixel_ratio
        } else {
            Padding::uniform(0.0)
        };
        let text_rotate = if shaped.text.any_horizontal().is_some() || !shaped.text.vertical.is_empty() {
            layout.text_rotate().evaluate(&context)
        } else {
            0.0
        };
        // The spec raises only point-placed symbols.
        let height_offset = if placement == SymbolPlacementType::Point {
            layout.symbol_height_offset().evaluate(&context)
        } else {
            0.0
        };

        scratch.key.clear();
        if let Some(text) = feature.formatted_text.as_ref() {
            scratch.key.extend(text.logical_text().iter().copied());
        }
        let key = scratch.key.as_str();
        let symbols = FeatureSymbols {
            feature,
            tile_feature,
            shaped: &shaped,
            vertical_icon: vertical_icon.as_ref(),
            icons,
            text_placement,
            text_rotation_alignment,
            text_rotate,
            icon_rotate,
            icon_rotation: icon_rotation(icon_rotation_alignment, placement),
            has_icon_text_fit,
            allow_vertical_placement: self.allow_vertical_placement,
            overscaling: self.overscaling,
            text_box_scale: self.tile_pixel_ratio * font_scale,
            text_padding: layout.text_padding() * self.tile_pixel_ratio,
            icon_box_scale: self.tile_pixel_ratio * shaped.icon_size,
            icon_padding,
            height_offset,
            sort_index: writer.symbol_count(),
            key,
        };
        symbols.fill_quads(&mut scratch.quads);
        let quads = &scratch.quads;

        let text_shaping =
            if shaped.text.vertical.is_empty() { shaped.text.any_horizontal() } else { Some(&shaped.text.vertical) };
        let line_label = LineLabel {
            text_width: text_shaping.map_or(0.0, |text| text.bounds.width()),
            icon_width: shaped.icon.as_ref().map_or(0.0, |icon| icon.bounds.width()),
            glyph_size: GLYPH_SIZE,
            box_scale: text_max_box_scale,
        };

        let anchors = &mut scratch.anchors;
        if feature.in_ancestor_units
            && let Some(cut) = self.cut
            && self.add_whole_feature(
                WholePlacement {
                    cut,
                    placement,
                    line_label: &line_label,
                    spacing: symbol_spacing,
                    max_angle: text_max_angle,
                },
                &symbols,
                geometry,
                quads,
                writer,
                anchors,
            )
        {
            return Ok(());
        }

        match placement {
            SymbolPlacementType::Line => {
                clip_lines(geometry, 0, 0, EXTENT as i16, EXTENT as i16, &mut anchors.clipped_lines);
                for line in anchors.clipped_lines.iter() {
                    line_anchors_where(
                        line,
                        &line_label,
                        symbol_spacing,
                        text_max_angle,
                        self.overscaling,
                        |_| true,
                        &mut anchors.line_anchors,
                    );
                    for found in &anchors.line_anchors {
                        let anchor = found.anchor;
                        let too_close = feature.formatted_text.is_some()
                            && self.anchor_is_too_close(key, symbol_spacing / 2.0, &anchor);
                        if !too_close {
                            writer.add_symbol(anchor, line, quads, &symbols);
                        }
                    }
                }
            }
            SymbolPlacementType::LineCenter => {
                // Each line takes a label at its center, unclipped; a line of
                // one point takes none.
                for line in geometry.iter().filter(|line| line.len() > 1) {
                    if let Some(anchor) = center_anchor(line, &line_label, text_max_angle) {
                        writer.add_symbol(anchor, line, quads, &symbols);
                    }
                }
            }
            SymbolPlacementType::Point => match feature.feature_type() {
                FeatureType::Polygon => {
                    classify_ring_indices(geometry, &mut anchors.ring_order, &mut anchors.polygon_ranges);
                    let precision = f64::from(EXTENT) / TILE_SIZE_D;
                    for range in &anchors.polygon_ranges {
                        let rings: SmallVec<[&[Point<i16>]; 8]> =
                            anchors.ring_order[range.clone()].iter().map(|&idx| geometry[idx].as_slice()).collect();
                        let Some(poi) = polylabel::polylabel(&rings, precision, &mut anchors.polylabel) else {
                            continue;
                        };
                        let anchor = Anchor::new(poi.x as f32, poi.y as f32, 0.0, None);
                        writer.add_symbol(anchor, &[], quads, &symbols);
                    }
                }
                FeatureType::LineString => {
                    for line in geometry.iter() {
                        if let Some(start) = line.first() {
                            let anchor = Anchor::new(f32::from(start.x), f32::from(start.y), 0.0, None);
                            writer.add_symbol(anchor, &[], quads, &symbols);
                        }
                    }
                }
                FeatureType::Point => {
                    for &point in geometry.iter().flat_map(|points| points.iter()) {
                        let anchor = Anchor::new(f32::from(point.x), f32::from(point.y), 0.0, None);
                        writer.add_symbol(anchor, &[], quads, &symbols);
                    }
                }
                FeatureType::Unknown => {}
            },
        }
        Ok(())
    }

    /// Adds the symbols of a cut tile's `feature`, whose geometry is whole,
    /// in the ancestor's units, where a layout of the ancestor would place
    /// them, if they're in the tile: along its lines, at their centers, or
    /// in its polygons. A label along a line takes the stretch of the line
    /// around it, in the tile's units. Returns whether the feature was laid
    /// out so; a feature that keeps its geometry in the tile wasn't.
    fn add_whole_feature(
        &mut self,
        whole: WholePlacement<'_>,
        symbols: &FeatureSymbols<'_>,
        geometry: &GeometryCollection,
        quads: &SymbolQuadSet,
        writer: &mut BucketWriter<'_, '_>,
        anchors: &mut AnchorScratch,
    ) -> bool {
        let cut = whole.cut;
        let scale = cut.scale as f32;
        // In tile mode the tile keeps the symbols that reach into it, which
        // are no further away than a tile.
        let margin = if self.mode == MapMode::Tile { EXTENT as f32 } else { 0.0 };
        let keep = -margin..EXTENT as f32 + margin;
        let to_tile = |point: Vec2| cut.to_cut(point).round();
        let kept = |point: Vec2| {
            let point = to_tile(point);
            keep.contains(&point.x) && keep.contains(&point.y)
        };
        // The ancestor's layout, at this tile's zoom.
        let label = LineLabel { box_scale: whole.line_label.box_scale / scale, ..*whole.line_label };
        // The line around a label: twice its length on either side, and its
        // offset along the line, which holds its glyphs and collision circles
        // at any size it draws at nearby, but no more than a tile.
        // The text's size here may be larger than the one that spaces the
        // anchors, which comes from a high zoom.
        let text_box_scale = whole.line_label.box_scale.max(symbols.text_box_scale) / scale;
        let text_length = LineLabel { box_scale: text_box_scale, ..*whole.line_label }.length();
        let icon_length = whole.line_label.icon_width * symbols.icon_box_scale / scale;
        let text_offset = symbols.shaped.text_offset[0].abs() * text_box_scale;
        let icon_offset = symbols.shaped.icon_offset[0].abs() * symbols.icon_box_scale / scale;
        let reach = (2.0 * text_length.max(icon_length) + text_offset.max(icon_offset)).min(EXTENT as f32 / scale);
        let mut add_along = |this: &mut Self, line: &[GeometryCoordinate], found: LineAnchor| {
            let (around, anchor) =
                line_around(line, found.distance, (reach, reach), found.anchor.angle, |point| cut.to_cut(point));
            // Labels repeated along a line keep apart from others of the
            // same text; a line's center label doesn't.
            let too_close = whole.placement == SymbolPlacementType::Line
                && symbols.feature.formatted_text.is_some()
                && this.anchor_is_too_close(symbols.key, whole.spacing / 2.0, &anchor);
            if !too_close {
                writer.add_symbol(anchor, &around, quads, symbols);
            }
        };
        match whole.placement {
            SymbolPlacementType::Line => {
                clip_lines(geometry, 0, 0, EXTENT as i16, EXTENT as i16, &mut anchors.clipped_lines);
                let spacing = whole.spacing / scale;
                let overscaling = self.overscaling * scale;
                for line in anchors.clipped_lines.iter() {
                    line_anchors_where(
                        line,
                        &label,
                        spacing,
                        whole.max_angle,
                        overscaling,
                        kept,
                        &mut anchors.line_anchors,
                    );
                    for &found in &anchors.line_anchors {
                        add_along(self, line, found);
                    }
                }
            }
            SymbolPlacementType::LineCenter => {
                for line in geometry.iter().filter(|line| line.len() > 1) {
                    let Some(anchor) = center_anchor(line, &label, whole.max_angle) else { continue };
                    let distance = line_length(line) / 2.0;
                    if point_along(line, distance).is_some_and(kept) {
                        add_along(self, line, LineAnchor { anchor, distance });
                    }
                }
            }
            SymbolPlacementType::Point if symbols.feature.feature_type() == FeatureType::Polygon => {
                classify_ring_indices(geometry, &mut anchors.ring_order, &mut anchors.polygon_ranges);
                let precision = f64::from(EXTENT) / TILE_SIZE_D;
                for range in &anchors.polygon_ranges {
                    let rings: SmallVec<[&[Point<i16>]; 8]> =
                        anchors.ring_order[range.clone()].iter().map(|&idx| geometry[idx].as_slice()).collect();
                    // To a pixel of the ancestor, in its units, so that the
                    // label stays put as the map zooms past it.
                    let Some(poi) = polylabel::polylabel(&rings, precision, &mut anchors.polylabel) else {
                        continue;
                    };
                    let poi = Vec2::new(poi.x as f32, poi.y as f32);
                    if kept(poi) {
                        let point = to_tile(poi);
                        let anchor = Anchor::new(point.x, point.y, 0.0, None);
                        writer.add_symbol(anchor, &[], quads, symbols);
                    }
                }
            }
            SymbolPlacementType::Point => return false,
        }
        true
    }

    /// Whether a label of `text` was added within `repeat_distance` of
    /// `anchor`; if not, `anchor` counts from now on.
    fn anchor_is_too_close(&mut self, text: &str, repeat_distance: f32, anchor: &Anchor) -> bool {
        let anchors = self.compare_text.get_or_insert_with(text, Vec::new);
        if anchors.iter().any(|other| anchor.point.distance(other.point) < repeat_distance) {
            return true;
        }
        anchors.push(*anchor);
        false
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use geo_types::{Geometry, LineString, Polygon};
    use mln_engine::bench::TileLayout;
    use mln_engine::tile::TileData;
    use mln_engine::tile::cut::{Ancestor, Cut, CutData};
    use mln_style::bitmap::PremultipliedImage;
    use mln_style::feature::{Feature, Identifier, PropertyMap};
    use mln_style::image::StyleImage;
    use mln_style::size::Size;
    use mln_style::tile_id::CanonicalTileID;
    use mln_style::{Edit, Style};

    use super::*;
    use crate::layers::symbol::bucket::SymbolBucket;

    const ANCESTOR: (u8, u32, u32) = (14, 100, 200);

    fn style() -> Style {
        let icon = |placement: &str| {
            mln_wire::json!({
                "icon-image": "marker", "icon-allow-overlap": true, "icon-ignore-placement": true,
                "text-field": ["get", "name"], "text-font": ["Test"], "text-allow-overlap": true,
                "text-ignore-placement": true, "symbol-placement": placement, "symbol-spacing": 120,
            })
        };
        let layer = |id: &str, placement: &str, kind: &str| {
            mln_wire::json!({
                "id": id, "type": "symbol", "source": "source", "layout": icon(placement),
                "filter": ["==", ["geometry-type"], kind],
            })
        };
        let style = mln_wire::json!({
            "version": 8,
            "glyphs": "local://glyphs/{fontstack}/{range}.pbf",
            "sources": {"source": {"type": "vector", "tiles": ["tiles"], "maxzoom": 14}},
            "layers": [
                layer("line", "line", "LineString"),
                layer("line-center", "line-center", "LineString"),
                layer("polygon", "point", "Polygon"),
                mln_wire::json!({
                    "id": "primary", "type": "symbol", "source": "source", "layout": icon("line"),
                    "filter": ["==", ["get", "class"], "primary"],
                }),
            ],
        });
        let mut style = Style::from_json(crate::registry().style(), style.to_string()).expect("the style");
        let marker = PremultipliedImage::new(Size::new(16, 16));
        let marker = StyleImage::new("marker".to_owned(), marker, 1.0, false, Vec::new(), Vec::new(), None, None, None);
        style.apply(Edit::AddImage(Arc::new(marker.expect("the marker")))).expect("the marker in the style");
        style
    }

    /// A z14 tile's features, all named alike: a winding line across the
    /// tile, two short lines side by side, a polygon over a few of the
    /// tiles cut from it at z16, and a road in pieces.
    fn ancestor() -> TileData {
        let name = PropertyMap::from_iter([("name".to_owned(), mln_style::feature::Value::String("ab".to_owned()))]);
        let feature =
            |geometry| Feature { geometry: Some(geometry), properties: Arc::new(name.clone()), id: Identifier::Null };
        let line = LineString::from(vec![(-100, 700), (2500, 1500), (3100, 4100), (5900, 3900), (8300, 7600)]);
        let polygon = Polygon::new(
            LineString::from(vec![(1000, 5000), (3500, 4600), (3900, 7700), (900, 7400), (1000, 5000)]),
            Vec::new(),
        );
        let short = |y| Geometry::LineString(LineString::from(vec![(6000, y), (7000, y)]));
        let piece = |points: Vec<(i16, i16)>| feature(Geometry::LineString(LineString::from(points)));
        let classed = |class: &str, points: Vec<(i16, i16)>| {
            let mut properties = name.clone();
            properties.insert("class".to_owned(), mln_style::feature::Value::String(class.to_owned()));
            Feature {
                geometry: Some(Geometry::LineString(LineString::from(points))),
                properties: Arc::new(properties),
                id: Identifier::Null,
            }
        };
        TileData::Features(Arc::new(vec![
            feature(Geometry::LineString(line)),
            feature(short(1000)),
            feature(short(1100)),
            feature(Geometry::Polygon(polygon)),
            // A road in three pieces, the last joining the first two: a cut
            // tile that only the first reaches merges the others into the
            // second.
            piece(vec![(5000, 6000), (3000, 6000)]),
            piece(vec![(6000, 6000), (5500, 6000)]),
            piece(vec![(5500, 6000), (5000, 6000)]),
            // A primary road that a road of another class leads into.
            classed("secondary", vec![(1000, 7000), (3000, 7000)]),
            classed("primary", vec![(3000, 7000), (5000, 7000)]),
        ]))
    }

    /// The anchors and angles of `layer`'s symbols in `data`, tile `tile`
    /// shown at zoom 16.
    fn anchors(style: &Style, layer: &str, tile: (u8, u32, u32), data: &TileData) -> Vec<Anchor> {
        let glyphs = std::path::Path::new(&std::env::var_os("CARGO_MANIFEST_DIR").expect("the package's directory"))
            .join("testdata/test/fixtures/resources/glyphs.pbf");
        let glyphs = std::fs::read(glyphs).expect("the glyphs");
        let load = |_: &str| Some(glyphs.clone());
        let layout = TileLayout::overscaled(&crate::registry(), style, "source", |_| true, tile, 16, data, load)
            .expect("a layout");
        let laid_out = layout.run(data.clone()).expect("the layout's buckets");
        laid_out
            .bucket::<SymbolBucket>(layer)
            .map_or_else(Vec::new, |bucket| bucket.symbol_instances.iter().map(|symbol| symbol.anchor).collect())
    }

    #[test]
    fn the_tiles_cut_from_a_tile_lay_out_its_labels_that_fall_in_them() {
        let style = style();
        let data = ancestor();
        let ancestor = Arc::new(Ancestor::new(data.clone()));
        let (z, x, y) = ANCESTOR;
        for layer in ["line", "line-center", "polygon", "primary"] {
            // Where the z14 tile's labels fall in the z16 tiles cut from it.
            let mut expected: Vec<_> = anchors(&style, layer, ANCESTOR, &data)
                .into_iter()
                .map(|anchor| (anchor.point * 4.0, anchor.angle))
                .collect();
            let mut found = Vec::new();
            for (dx, dy) in (0..4).flat_map(|dx| (0..4).map(move |dy| (dx, dy))) {
                let tile = CanonicalTileID::new(z + 2, x * 4 + dx, y * 4 + dy);
                let cut = CutData::new(Arc::clone(&ancestor), Cut::of(&tile, z).expect("a cut"));
                let origin = Vec2::new(dx as f32, dy as f32) * EXTENT as f32;
                found.extend(
                    anchors(&style, layer, (tile.z, tile.x, tile.y), &TileData::Cut(Arc::new(cut)))
                        .into_iter()
                        .map(|anchor| (anchor.point + origin, anchor.angle)),
                );
            }
            assert!(!expected.is_empty(), "{layer} has labels");
            let order = |a: &(Vec2, f32), b: &(Vec2, f32)| a.0.x.total_cmp(&b.0.x).then(a.0.y.total_cmp(&b.0.y));
            expected.sort_by(order);
            found.sort_by(order);
            assert_eq!(found.len(), expected.len(), "{layer}: {found:?} for {expected:?}");
            for ((point, angle), (expected_point, expected_angle)) in found.iter().zip(&expected) {
                // The z14 layout rounds its anchors to its units, four of
                // the cut tiles'.
                assert!(point.distance(*expected_point) <= 3.0, "{layer}: {point} for {expected_point}");
                assert!((angle - expected_angle).abs() < 1e-3, "{layer}: {angle} for {expected_angle}");
            }
        }
    }
}
