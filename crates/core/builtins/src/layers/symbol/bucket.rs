// The bucket is built on a worker and then owned immutably by its tile's
// contents on the render thread; per-world-copy placement, cross-tile indexing
// and sorting state lives in `SymbolPlacement`.

use std::cmp::Reverse;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use glam::Vec2;
use mln_engine::draw::rows::FeatureRowVertex;
use mln_engine::draw::{DrawRange, Uniforms};
use mln_engine::layer::binders::{PaintBinders as _, PaintPropertyBinder};
use mln_engine::layer::{Bucket, EvaluatedLayer, GeometryVec, Upload};
use mln_engine::text::glyph::{GlyphPaint, TextImages};
use mln_style::collections::VecMap;
use mln_style::color::Color;
use mln_style::expression::{EvaluationContext, GlobalStateMap};
use mln_style::feature::{GeometryCoordinate, GeometryCoordinates, GeometryTileFeature};
use mln_style::filter::Filter;
use mln_style::layers::Symbol;
use mln_style::layers::symbol_layer::SymbolLayerPaintPropertyOverrides;
use mln_style::layers::symbol_layer_properties::{SymbolLayoutProperties, SymbolPaintProperties};
use mln_style::property::expression::PropertyExpression;
use mln_style::property::stage::PossiblyEvaluated;
use mln_style::property::value::PropertyValue;
use mln_style::range::Range;
use mln_style::tile_id::CanonicalTileID;
use mln_style::types::TextWritingModeType;
use mln_wire::payload::pod;

use crate::layers::segments::SegmentBase;
use crate::layers::symbol::instance::{SymbolInstance, SymbolInstancePools, WritingMode};
use crate::layers::symbol::pool::PoolRange;
use crate::layers::symbol::quads::{QuadPaint, SymbolQuad};

mln_engine::paint_property_binders!(
    [rows]
    pub struct SymbolIconBinders for SymbolPaintProperties<PossiblyEvaluated> {
        icon_color: PaintPropertyBinder<Color> => ["fill_color"],
        icon_halo_color: PaintPropertyBinder<Color> => ["halo_color"],
        icon_opacity: PaintPropertyBinder<f32> => ["opacity"],
        icon_halo_width: PaintPropertyBinder<f32> => ["halo_width"],
        icon_halo_blur: PaintPropertyBinder<f32> => ["halo_blur"],
    }
);

impl SymbolIconBinders {
    pub(crate) fn row_layout(&self) -> u32 {
        crate::layers::rows::layout(
            &self.interleaved_vertex_buffer,
            self.source_rows(),
            &[
                (&self.icon_color, 0),
                (&self.icon_halo_color, 0),
                (&self.icon_opacity, 0),
                (&self.icon_halo_width, 0),
                (&self.icon_halo_blur, 0),
            ],
        )
    }
}

mln_engine::paint_property_binders!(
    [rows]
    pub struct SymbolTextBinders for SymbolPaintProperties<PossiblyEvaluated> {
        palette_1 = palette_color(0): PaintPropertyBinder<Color> => ["palette_1"],
        palette_2 = palette_color(1): PaintPropertyBinder<Color> => ["palette_2"],
        palette_3 = palette_color(2): PaintPropertyBinder<Color> => ["palette_3"],
        text_color: PaintPropertyBinder<Color> => ["fill_color"],
        text_halo_color: PaintPropertyBinder<Color> => ["halo_color"],
        text_opacity: PaintPropertyBinder<f32> => ["opacity"],
        text_halo_width: PaintPropertyBinder<f32> => ["halo_width"],
        text_halo_blur: PaintPropertyBinder<f32> => ["halo_blur"],
    }
);

impl SymbolTextBinders {
    // The mixed shader has one palette variant. A bit per slot selects
    // rows inside that variant, avoiding eight combinations of uniforms.
    pub(crate) fn palette_uniforms(mut uniforms: Uniforms) -> Uniforms {
        if uniforms.contains("palette_1") && uniforms.contains("palette_2") && uniforms.contains("palette_3") {
            uniforms.insert("palette");
        }
        uniforms
    }

    pub(crate) fn palette_layout(&self, uniforms: Uniforms) -> u32 {
        if uniforms.contains("palette") {
            return 0;
        }
        let layout = crate::layers::rows::layout(
            &self.interleaved_vertex_buffer,
            self.source_rows(),
            &[(&self.palette_1, 0), (&self.palette_2, 0), (&self.palette_3, 0)],
        );
        layout
            | (u32::from(!uniforms.contains("palette_1")) << 16)
            | (u32::from(!uniforms.contains("palette_2")) << 17)
            | (u32::from(!uniforms.contains("palette_3")) << 18)
    }

    pub(crate) fn row_layout(&self) -> u32 {
        crate::layers::rows::layout(
            &self.interleaved_vertex_buffer,
            self.source_rows(),
            &[
                (&self.text_color, 0),
                (&self.text_halo_color, 0),
                (&self.text_opacity, 0),
                (&self.text_halo_width, 0),
                (&self.text_halo_blur, 0),
            ],
        )
    }
}

/// The layout attributes of a symbol quad's vertex, and the quad's atlas
/// origin.
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub(crate) struct SymbolLayoutVertex {
    pub(crate) a1: [i16; 4],
    pub(crate) a2: [u16; 4],
    pub(crate) a3: [i16; 4],
    /// The top-left of the quad's atlas rectangle, the same on all four of its
    /// vertices. The shaders interpolate the texture coordinate relative to it
    /// and add it back per fragment, as interpolating the absolute coordinate
    /// rounds differently at different atlas positions, and which tile reserves
    /// an image first, and so its position, varies from run to run.
    pub(crate) a4: [u16; 2],
    /// The symbol's `symbol-height-offset`, in meters.
    pub(crate) a5: f32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub(crate) struct SymbolDynamicLayoutVertex {
    /// Where the glyph draws, its angle, and, for a label along a line
    /// pitched with the map, the height above sea level, in meters, that
    /// the shaders raise the glyph to.
    pub(crate) a1: [f32; 4],
}

#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub(crate) struct SymbolOpacityVertex {
    pub(crate) a1: [f32; 1],
}

impl SymbolOpacityVertex {
    /// Zero is an unplaced symbol at zero opacity. A placed symbol whose
    /// fade-in starts at zero, and one still fading out, are not zero.
    pub(crate) fn visible(self) -> bool {
        self.a1[0] != 0.0
    }
}

/// A corner of a quad: its offset from the anchor, its texture coordinate
/// and its pixel offset.
#[derive(Clone, Copy, Debug)]
pub(crate) struct QuadCorner {
    pub(crate) offset: Vec2,
    pub(crate) tex: [u16; 2],
    pub(crate) pixel_offset: Vec2,
}

pub(crate) const MAX_GLYPH_ICON_SIZE: u16 = 255;
pub(crate) const SIZE_PACK_FACTOR: u16 = 128;
pub(crate) const MAX_PACKED_SIZE: u16 = MAX_GLYPH_ICON_SIZE * SIZE_PACK_FACTOR;

#[derive(Clone, Copy, Debug, PartialEq, mln_wire::Wire)]
pub(crate) struct SortKeyRange {
    pub(crate) sort_key: f32,
    pub(crate) start: usize,
    pub(crate) end: usize,
}

/// What a symbol's size depends on.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub(crate) enum SizeKind {
    /// Neither the zoom nor the feature.
    #[default]
    Constant,
    /// The zoom: a camera expression.
    Camera,
    /// The feature: a source function.
    Source,
    /// Both: a composite function.
    Composite,
}

impl SizeKind {
    pub(crate) fn is_zoom_constant(self) -> bool {
        matches!(self, SizeKind::Constant | SizeKind::Source)
    }

    pub(crate) fn is_feature_constant(self) -> bool {
        matches!(self, SizeKind::Constant | SizeKind::Camera)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct ZoomEvaluatedSize {
    pub(crate) kind: SizeKind,
    pub(crate) size_t: f32,
    pub(crate) size: f32,
}

/// Evaluates a symbol's `text-size` or `icon-size`: a constant, a source
/// function or a composite function.
#[derive(Clone, Debug, mln_wire::Wire)]
pub(crate) enum SymbolSizeBinder {
    Constant {
        layout_size: f32,
        covering_ranges: Option<(Range<f64>, Range<f32>)>,
        expression: Option<PropertyExpression<f32>>,
        default_value: f32,
        canonical: Option<CanonicalTileID>,
    },
    SourceFunction,
    CompositeFunction {
        expression: PropertyExpression<f32>,
        default_value: f32,
        layout_zoom: f64,
        covering_zoom_stops: Range<f64>,
    },
}

impl SymbolSizeBinder {
    #[must_use]
    pub(crate) fn create(
        tile_zoom: f64,
        canonical: CanonicalTileID,
        size_property: &PropertyValue<f32>,
        default_value: f32,
    ) -> Self {
        let expression = match size_property {
            PropertyValue::Undefined => {
                return SymbolSizeBinder::Constant {
                    layout_size: default_value,
                    covering_ranges: None,
                    expression: None,
                    default_value,
                    canonical: None,
                };
            }
            PropertyValue::Constant(layout_size) => {
                return SymbolSizeBinder::Constant {
                    layout_size: *layout_size,
                    covering_ranges: None,
                    expression: None,
                    default_value,
                    canonical: None,
                };
            }
            PropertyValue::Expression(expression) => expression,
        };
        if expression.is_feature_constant() {
            let layout_size = expression.evaluate(
                &EvaluationContext::new(tile_zoom + 1.0).with_canonical_tile_id(Some(&canonical)),
                default_value,
            );
            // A feature-constant expression without a zoom dependency (e.g.
            // one that only depends on the global state) has no zoom curve.
            let covering_ranges = if expression.is_zoom_constant() {
                None
            } else {
                let zoom_levels = expression.covering_stops(tile_zoom, tile_zoom + 1.0);
                Some((
                    zoom_levels,
                    Range {
                        min: expression.evaluate(
                            &EvaluationContext::new(zoom_levels.min).with_canonical_tile_id(Some(&canonical)),
                            default_value,
                        ),
                        max: expression.evaluate(
                            &EvaluationContext::new(zoom_levels.max).with_canonical_tile_id(Some(&canonical)),
                            default_value,
                        ),
                    },
                ))
            };
            SymbolSizeBinder::Constant {
                layout_size,
                covering_ranges,
                expression: Some(expression.clone()),
                default_value,
                canonical: Some(canonical),
            }
        } else if expression.is_zoom_constant() {
            SymbolSizeBinder::SourceFunction
        } else {
            let covering_zoom_stops = expression.covering_stops(tile_zoom, tile_zoom + 1.0);
            SymbolSizeBinder::CompositeFunction {
                expression: expression.clone(),
                default_value,
                layout_zoom: tile_zoom + 1.0,
                covering_zoom_stops,
            }
        }
    }

    pub(crate) fn vertex_size_data(
        &self,
        feature: &dyn GeometryTileFeature,
        canonical: &CanonicalTileID,
        layout_size: f32,
    ) -> Range<f32> {
        match self {
            SymbolSizeBinder::Constant { .. } => Range { min: 0.0, max: 0.0 },
            SymbolSizeBinder::SourceFunction => Range { min: layout_size, max: layout_size },
            SymbolSizeBinder::CompositeFunction { expression, default_value, covering_zoom_stops, layout_zoom } => {
                let at = |zoom| {
                    if zoom == *layout_zoom {
                        return layout_size;
                    }
                    expression.evaluate(
                        &EvaluationContext::with_zoom_feature(zoom, Some(feature))
                            .with_canonical_tile_id(Some(canonical)),
                        *default_value,
                    )
                };
                Range { min: at(covering_zoom_stops.min), max: at(covering_zoom_stops.max) }
            }
        }
    }

    #[must_use]
    pub(crate) fn evaluate_for_zoom(&self, current_zoom: f64) -> ZoomEvaluatedSize {
        let unused = 0.0_f32;
        match self {
            SymbolSizeBinder::Constant { layout_size, covering_ranges, expression, default_value, canonical } => {
                let mut size = *layout_size;
                let kind = if covering_ranges.is_some() || expression.is_some() {
                    SizeKind::Camera
                } else {
                    SizeKind::Constant
                };
                if let (Some((zoom_levels, size_levels)), Some(expression)) = (covering_ranges, expression) {
                    // Even though we could get the exact value of the camera
                    // function at the current zoom, we intentionally do not:
                    // instead, we interpolate between the camera function
                    // values at a pair of zoom stops covering [tile zoom,
                    // tile zoom + 1] in order to be consistent with this
                    // restriction on composite functions.
                    let t = mln_style::math::clamp_f32(
                        expression.interpolation_factor(*zoom_levels, current_zoom),
                        0.0,
                        1.0,
                    );
                    size = size_levels.min + t * (size_levels.max - size_levels.min);
                } else if let Some(expression) = expression {
                    size = expression.evaluate(
                        &EvaluationContext::new(current_zoom).with_canonical_tile_id(canonical.as_ref()),
                        *default_value,
                    );
                }
                ZoomEvaluatedSize { kind, size_t: unused, size }
            }
            SymbolSizeBinder::SourceFunction => {
                ZoomEvaluatedSize { kind: SizeKind::Source, size_t: unused, size: unused }
            }
            SymbolSizeBinder::CompositeFunction { expression, covering_zoom_stops, .. } => {
                let size_interpolation_t = mln_style::math::clamp_f32(
                    expression.interpolation_factor(*covering_zoom_stops, current_zoom),
                    0.0,
                    1.0,
                );
                ZoomEvaluatedSize { kind: SizeKind::Composite, size_t: size_interpolation_t, size: unused }
            }
        }
    }
}

/// A run of a buffer's quads that shows together: the glyphs of a symbol's
/// text at one justification or orientation, or its icon.
#[derive(Clone, Debug, mln_wire::Wire)]
pub(crate) struct PlacedSymbol {
    pub(crate) anchor_point: Vec2,
    pub(crate) segment: usize,
    pub(crate) lower_size: f32,
    pub(crate) upper_size: f32,
    pub(crate) line_offset: [f32; 2],
    pub(crate) writing_modes: WritingMode,
    /// The line the symbol is placed along, in its buffer's `pools.lines`.
    pub(crate) line: PoolRange,
    /// The distance along `line` from the anchor to each vertex, in its
    /// buffer's `pools.tile_distances`. Empty for icons.
    pub(crate) tile_distances: PoolRange,
    /// The x offset of each glyph, or of the icon, in its buffer's
    /// `pools.glyph_offsets`. There are four vertices for each.
    pub(crate) glyph_offsets: PoolRange,
    /// Along-line extent `[left, right]` of the run's glyph quads relative to
    /// its anchor, in `ONE_EM` units.
    pub(crate) glyph_span: [f32; 2],
    /// Along-line extent `[first, last]` of the run's ungrouped glyph centers
    /// relative to its anchor, in `ONE_EM` units. Matches the endpoints of
    /// `glyph_offsets` for ungrouped runs and preserves collision reach beyond
    /// shared group anchors for grouped runs.
    pub(crate) glyph_center_span: [f32; 2],
    /// The index of the run's first vertex.
    pub(crate) start_index: usize,
    pub(crate) angle: f32,
    /// The symbol's `symbol-height-offset`, in meters above the ground.
    pub(crate) height_offset: f32,
}

#[derive(Clone, Debug, Default, mln_wire::Wire)]
pub(crate) struct Buffer {
    pub(crate) attribute_data: GeometryVec<SymbolLayoutVertex>,
    pub(crate) features: GeometryVec<FeatureRowVertex>,
    /// The triangles of the quads, but those of icons that rotate with the
    /// map.
    pub(crate) triangles: Triangles,
    /// The triangles of the icons that rotate with the map, which draw apart
    /// from the others, with their own alignment. Empty for text.
    pub(crate) map_triangles: Triangles,
    pub(crate) placed_symbols: Vec<PlacedSymbol>,
    pub(crate) pools: PlacedSymbolPools,
}

/// Triangles over a buffer's vertices, and the segments that draw them.
#[derive(Clone, Debug, Default, mln_wire::Wire)]
pub(crate) struct Triangles {
    /// Three indices per triangle.
    #[wire(with = "pod")]
    pub(crate) indexes: Vec<u16>,
    pub(crate) segments: Vec<SegmentBase>,
}

impl Triangles {
    /// Keep the order placement chose and one range per segment, even for
    /// empty segments, so a draw can still select its segment by number.
    pub(crate) fn visible_indexes(
        &self,
        indexes: &[u16],
        opacity: &[SymbolOpacityVertex],
    ) -> (Vec<u16>, Vec<DrawRange>) {
        let mut visible = Vec::new();
        let mut ranges = Vec::with_capacity(self.segments.len());
        for segment in &self.segments {
            let first = visible.len();
            let start = segment.index_offset.min(indexes.len());
            let end = start.saturating_add(segment.index_length).min(indexes.len());
            for quad @ [index, ..] in indexes[start..end].as_chunks::<6>().0 {
                // All four vertices of a quad share the same fade.
                let vertex = segment.vertex_offset.saturating_add(usize::from(*index));
                if opacity.get(vertex).copied().is_none_or(SymbolOpacityVertex::visible) {
                    visible.extend_from_slice(quad);
                }
            }
            ranges.push(DrawRange {
                first_index: first as u32,
                index_count: (visible.len() - first) as u32,
                ..segment.range()
            });
        }
        (visible, ranges)
    }
}

/// The geometry of a buffer's placed symbols, which they hold ranges of.
#[derive(Clone, Debug, Default, mln_wire::Wire)]
pub(crate) struct PlacedSymbolPools {
    pub(crate) lines: GeometryCoordinates,
    #[wire(with = "pod")]
    pub(crate) tile_distances: Vec<f32>,
    #[wire(with = "pod")]
    pub(crate) glyph_offsets: Vec<f32>,
}

impl PlacedSymbolPools {
    pub(crate) fn line(&self, symbol: &PlacedSymbol) -> &[GeometryCoordinate] {
        symbol.line.of(&self.lines)
    }

    pub(crate) fn tile_distances(&self, symbol: &PlacedSymbol) -> &[f32] {
        symbol.tile_distances.of(&self.tile_distances)
    }

    pub(crate) fn glyph_offsets(&self, symbol: &PlacedSymbol) -> &[f32] {
        symbol.glyph_offsets.of(&self.glyph_offsets)
    }
}

/// Whether any of the `count` opacity vertices from `offset` can draw. A
/// range that placement hasn't filled yet counts as visible.
pub(crate) fn has_visible_vertices(opacities: &[SymbolOpacityVertex], offset: usize, count: usize) -> bool {
    let Some(range) = offset.checked_add(count).and_then(|end| opacities.get(offset..end)) else {
        return true;
    };
    range.iter().copied().any(SymbolOpacityVertex::visible)
}

impl Buffer {
    /// Whether the draw of `segment` of the triangles of icons that rotate
    /// with the map or not (`map_aligned`), one segment or `None` for all of
    /// them, has any vertex in `opacities` that can draw.
    pub(crate) fn segment_has_visible_vertices(
        &self,
        opacities: &[SymbolOpacityVertex],
        map_aligned: bool,
        segment: Option<usize>,
    ) -> bool {
        let segments = &self.triangles(map_aligned).segments;
        let visible =
            |segment: &SegmentBase| has_visible_vertices(opacities, segment.vertex_offset, segment.vertex_length);
        match segment {
            Some(i) => segments.get(i).is_none_or(visible),
            None => segments.iter().any(visible),
        }
    }

    /// The triangles of the icons that rotate with the map, or of the rest
    /// of the quads.
    pub(crate) fn triangles(&self, map_aligned: bool) -> &Triangles {
        if map_aligned { &self.map_triangles } else { &self.triangles }
    }

    /// Whether the buffer has icons that turn with the map and icons that
    /// don't, which draw segment by segment in the features' order.
    pub(crate) fn mixes_alignments(&self) -> bool {
        !self.triangles.segments.is_empty() && !self.map_triangles.segments.is_empty()
    }

    /// Whether the buffer draws any triangles.
    pub(crate) fn has_triangles(&self) -> bool {
        !self.triangles.segments.is_empty() || !self.map_triangles.segments.is_empty()
    }

    /// Synthesizes initial dynamic layout vertices at each symbol's anchor for
    /// static point labels or pre-placement uploads, avoiding storing a second
    /// copy on the bucket.
    pub(crate) fn default_dynamic_attributes(&self) -> Vec<SymbolDynamicLayoutVertex> {
        let mut out = Vec::with_capacity(self.attribute_data.len());
        for placed in &self.placed_symbols {
            let vertex = SymbolBucket::dynamic_layout_attributes(placed.anchor_point, 0.0, 0.0);
            out.extend(std::iter::repeat_n(vertex, placed.glyph_offsets.len() * 4));
        }
        out
    }
}

/// The paint property binders of one layer.
#[derive(Clone, Debug, mln_wire::Wire)]
pub(crate) struct PaintProperties {
    pub(crate) icon_binders: SymbolIconBinders,
    pub(crate) text_binders: SymbolTextBinders,
}

/// The filter of a bucket's layers that reads the camera, which placement
/// evaluates the rest of ([`Filter::camera_expression`]) on the features of
/// the bucket's symbols, as layout evaluated its tile part.
#[derive(Clone, Debug, mln_wire::Wire)]
pub(crate) struct CameraFilter {
    pub(crate) filter: Filter,
    /// The source layer the symbols' features are in.
    pub(crate) source_layer: Arc<str>,
    /// The style's global state the layout read.
    pub(crate) global_state: Option<Arc<GlobalStateMap>>,
}

/// The style of a bucket's symbol layers at its tile's zoom.
pub(crate) struct SymbolBucketStyle<'a> {
    pub(crate) layout: Arc<SymbolLayoutProperties<PossiblyEvaluated>>,
    pub(crate) paint_properties: &'a VecMap<String, Arc<EvaluatedLayer<Symbol>>>,
    pub(crate) text_size: &'a PropertyValue<f32>,
    pub(crate) icon_size: &'a PropertyValue<f32>,
    pub(crate) zoom: f32,
    pub(crate) canonical: CanonicalTileID,
    pub(crate) tile_pixel_ratio: f32,
    pub(crate) leader_id: Arc<str>,
    pub(crate) source_layer_name: Arc<str>,
    pub(crate) camera_filter: Option<Box<CameraFilter>>,
}

/// What layout found of a bucket's symbols that drawing and placement read.
#[derive(Clone, Debug, Default)]
pub(crate) struct SymbolLayoutFlags {
    pub(crate) icons_need_linear: bool,
    pub(crate) sort_features_by_y: bool,
    pub(crate) text_images: TextImages,
    pub(crate) allow_vertical_placement: bool,
    pub(crate) placement_modes: Vec<TextWritingModeType>,
}

/// One-shot flag set when a [`SymbolBucket`] comes from a tile reload rather
/// than its first load, cleared on its first committed placement so it skips
/// fade-in only once for its lifetime.
#[derive(Default)]
pub(crate) struct JustReloaded(AtomicBool);

impl JustReloaded {
    #[must_use]
    pub(crate) const fn new(reloaded: bool) -> Self {
        Self(AtomicBool::new(reloaded))
    }

    #[must_use]
    pub(crate) fn get(&self) -> bool {
        self.0.load(Ordering::Relaxed)
    }

    pub(crate) fn clear(&self) {
        self.0.store(false, Ordering::Relaxed);
    }
}

impl Clone for JustReloaded {
    fn clone(&self) -> Self {
        Self::new(self.get())
    }
}

impl mln_wire::Wire for JustReloaded {
    fn write(&self, w: &mut mln_wire::Writer<'_>) {
        self.get().write(w);
    }

    fn read(r: &mut mln_wire::Reader<'_>) -> Option<Self> {
        bool::read(r).map(Self::new)
    }
}

#[derive(Clone, mln_wire::Wire)]
pub(crate) struct SymbolBucket {
    pub(crate) layout: Arc<SymbolLayoutProperties<PossiblyEvaluated>>,
    pub(crate) bucket_leader_id: Arc<str>,
    pub(crate) source_layer_name: Arc<str>,

    // Flags
    pub(crate) icons_need_linear: bool,
    pub(crate) sort_features_by_y: bool,
    pub(crate) text_images: TextImages,

    pub(crate) sort_key_ranges: Vec<SortKeyRange>,

    pub(crate) paint_properties: VecMap<String, PaintProperties>,

    pub(crate) text_size_binder: SymbolSizeBinder,
    pub(crate) icon_size_binder: SymbolSizeBinder,

    pub(crate) tile_pixel_ratio: f32,
    /// The highest `symbol-height-offset` of the bucket's symbols, in meters.
    pub(crate) max_height_offset: f32,
    pub(crate) allow_vertical_placement: bool,
    pub(crate) placement_modes: Vec<TextWritingModeType>,
    /// The filter of the bucket's layers, where it reads the camera.
    pub(crate) camera_filter: Option<Box<CameraFilter>>,
    /// One-shot reload flag; true when this bucket came from a tile reload and
    /// cleared on its first committed placement.
    pub(crate) just_reloaded: JustReloaded,

    pub(crate) symbol_instances: Vec<SymbolInstance>,
    pub(crate) symbol_instance_pools: SymbolInstancePools,

    pub(crate) text: Buffer,
    pub(crate) icon: Buffer,
    pub(crate) sdf_icon: Buffer,
}

impl std::fmt::Debug for SymbolBucket {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SymbolBucket").field("bucket_leader_id", &self.bucket_leader_id).finish_non_exhaustive()
    }
}

impl SymbolBucket {
    #[must_use]
    pub(crate) fn new(
        style: SymbolBucketStyle<'_>,
        flags: SymbolLayoutFlags,
        symbol_instances: Vec<SymbolInstance>,
        symbol_instance_pools: SymbolInstancePools,
        sort_key_ranges: Vec<SortKeyRange>,
    ) -> Self {
        let SymbolBucketStyle {
            layout,
            paint_properties,
            text_size,
            icon_size,
            zoom,
            canonical,
            tile_pixel_ratio,
            leader_id,
            source_layer_name,
            camera_filter,
        } = style;
        let icon_size_data_driven_or_zoom =
            icon_size.as_expression().is_some_and(|e| !e.is_feature_constant() || !e.is_zoom_constant());
        let mut binders = VecMap::new();
        for (id, properties) in paint_properties {
            let evaluated = &properties.paint;
            binders.entry(id.clone()).or_insert_with(|| PaintProperties {
                icon_binders: SymbolIconBinders::new(evaluated, zoom),
                text_binders: SymbolTextBinders::new(evaluated, zoom),
            });
        }
        let max_height_offset = max_height_offset(&symbol_instances);
        SymbolBucket {
            layout,
            bucket_leader_id: leader_id,
            source_layer_name,
            icons_need_linear: flags.icons_need_linear || icon_size_data_driven_or_zoom,
            sort_features_by_y: flags.sort_features_by_y,
            text_images: flags.text_images,
            sort_key_ranges,
            paint_properties: binders,
            text_size_binder: SymbolSizeBinder::create(
                f64::from(zoom),
                canonical,
                text_size,
                SymbolLayoutProperties::default_text_size(),
            ),
            icon_size_binder: SymbolSizeBinder::create(
                f64::from(zoom),
                canonical,
                icon_size,
                SymbolLayoutProperties::default_icon_size(),
            ),
            tile_pixel_ratio,
            max_height_offset,
            allow_vertical_placement: flags.allow_vertical_placement,
            placement_modes: flags.placement_modes,
            camera_filter,
            just_reloaded: JustReloaded::default(),
            symbol_instances,
            symbol_instance_pools,
            text: Buffer::default(),
            icon: Buffer::default(),
            sdf_icon: Buffer::default(),
        }
    }

    /// Whether the bucket has any text or icons to draw.
    #[must_use]
    pub(crate) fn has_data(&self) -> bool {
        self.has_text_data() || self.has_icon_data() || self.has_sdf_icon_data()
    }

    pub(crate) fn has_text_data(&self) -> bool {
        self.text.has_triangles()
    }
    pub(crate) fn has_icon_data(&self) -> bool {
        self.icon.has_triangles()
    }
    pub(crate) fn has_sdf_icon_data(&self) -> bool {
        self.sdf_icon.has_triangles()
    }

    pub(crate) fn has_format_section_overrides(&self) -> bool {
        SymbolLayerPaintPropertyOverrides::has_overrides(&self.layout.text_field)
    }

    pub(crate) fn has_variable_text_anchors(&self) -> bool {
        // A value that differs by feature may have offsets for some.
        let has_text_variable_anchor_offset =
            self.layout.text_variable_anchor_offset.constant().is_none_or(|offsets| !offsets.is_empty());
        has_text_variable_anchor_offset || !self.layout.text_variable_anchor.uniform().is_empty()
    }

    /// The indices into `symbol_instances` of a sort key range, or all
    /// `count` of them if `range` is `None` or invalid.
    #[expect(clippy::unused_self, reason = "the bucket's view of its sort key ranges")]
    pub(crate) fn symbols_in(&self, range: Option<&SortKeyRange>, count: usize) -> std::ops::Range<usize> {
        match range {
            Some(range) if range.start < range.end && range.end <= count => range.start..range.end,
            _ => 0..count,
        }
    }

    /// The layout vertex of `corner` of `quad`, of a symbol at `anchor`
    /// whose size is `size`, `height_offset` meters up.
    #[must_use]
    pub(crate) fn layout_vertex(
        anchor: Vec2,
        quad: &SymbolQuad,
        corner: QuadCorner,
        size: Range<f32>,
        height_offset: f32,
    ) -> SymbolLayoutVertex {
        let pack = |size: f32| MAX_PACKED_SIZE.min((size * f32::from(SIZE_PACK_FACTOR)) as u16);
        let QuadCorner { offset, tex, pixel_offset } = corner;
        // The low bit selects the glyph atlas. Color glyphs and inline
        // images, including distance fields, live in the icon atlas.
        let glyph_atlas = matches!(quad.paint, QuadPaint::Glyph(paint) if !paint.is_color());
        SymbolLayoutVertex {
            // The position and the offset share an attribute, as some
            // devices take only eight.
            a1: [
                anchor.x as i16,
                anchor.y as i16,
                // In 1/32 pixels.
                (offset.x * 32.0).round() as i16,
                ((offset.y + quad.glyph_offset.y) * 32.0).round() as i16,
            ],
            a2: [tex[0], tex[1], (pack(size.min) << 1).wrapping_add(u16::from(glyph_atlas)), pack(size.max)],
            // Text has no stretched-icon offsets. For outline fields, store
            // the inward diagonal in both rotated label and atlas space.
            // The shader can trim 5.25 of the six layout units for each
            // fill and halo, leaving one texel for filtering at 32 px/em.
            a3: match quad.paint {
                QuadPaint::Glyph(GlyphPaint::OUTLINE) => {
                    let x = if tex[0] == quad.tex.x { 1 } else { -1 };
                    let y = if tex[1] == quad.tex.y { 1 } else { -1 };
                    let dx = (quad.tr - quad.tl) * (f32::from(x) / f32::from(quad.tex.w));
                    let dy = (quad.bl - quad.tl) * (f32::from(y) / f32::from(quad.tex.h));
                    let inset = (dx + dy) * 2048.0;
                    [inset.x.round() as i16, inset.y.round() as i16, x, y]
                }
                // In the icon atlas, a zero plane code means an inline SDF.
                // Its third component carries the image's scale in text
                // units. The field already accounts for pixel density.
                QuadPaint::InlineSdf { scale } => [0, 0, (scale * 256.0).round().max(1.0) as i16, 0],
                QuadPaint::Glyph(paint) => {
                    let planes = paint.planes();
                    [(planes & 0x7fff) as i16, (planes >> 15) as i16, quad.tex.h as i16, 0]
                }
                QuadPaint::Icon => [
                    (pixel_offset.x * 16.0) as i16,
                    (pixel_offset.y * 16.0) as i16,
                    (quad.min_font_scale.x * 256.0) as i16,
                    (quad.min_font_scale.y * 256.0) as i16,
                ],
            },
            a4: [quad.tex.x, quad.tex.y],
            a5: height_offset,
        }
    }

    #[must_use]
    pub(crate) fn dynamic_layout_attributes(
        anchor_point: Vec2,
        label_angle: f32,
        height: f32,
    ) -> SymbolDynamicLayoutVertex {
        SymbolDynamicLayoutVertex { a1: [anchor_point.x, anchor_point.y, label_angle, height] }
    }

    #[must_use]
    pub(crate) fn opacity_attributes(placed: bool, opacity: f32) -> SymbolOpacityVertex {
        SymbolOpacityVertex { a1: [((u32::from((opacity * 127.0) as u8) << 1) | u32::from(placed)) as f32] }
    }
}

/// The highest `symbol-height-offset` of `symbol_instances`, and 0 for none.
#[must_use]
pub(crate) fn max_height_offset(symbol_instances: &[SymbolInstance]) -> f32 {
    symbol_instances.iter().map(|symbol| symbol.height_offset).fold(0.0, f32::max)
}

/// Adds the two triangles of each quad of `placed_symbol`.
pub(crate) fn add_placed_symbol(triangles: &mut Vec<u16>, placed_symbol: &PlacedSymbol) {
    let start = placed_symbol.start_index;
    for quad in (start..start + placed_symbol.glyph_offsets.len() * 4).step_by(4) {
        let [a, b, c, d] = [quad, quad + 1, quad + 2, quad + 3].map(|i| i as u16);
        triangles.extend_from_slice(&[a, b, c, b, c, d]);
    }
}

/// Returns the indices of `symbol_instances`, sorted by viewport Y at
/// `angle`, then by descending data feature index. Equal keys keep their
/// index order.
#[must_use]
pub(crate) fn symbols_by_viewport_y(symbol_instances: &[SymbolInstance], angle: f32) -> Vec<usize> {
    let mut result = Vec::new();
    symbols_by_viewport_y_into(symbol_instances, angle, &mut result);
    result
}

/// [`symbols_by_viewport_y`], into `result`, which it clears first.
pub(crate) fn symbols_by_viewport_y_into(symbol_instances: &[SymbolInstance], angle: f32, result: &mut Vec<usize>) {
    result.clear();
    result.extend(0..symbol_instances.len());
    let sin = angle.sin();
    let cos = angle.cos();
    // Ties keep the symbols' order, as a stable sort would, without its
    // buffer.
    result.sort_unstable_by_key(|&i| {
        let s = &symbol_instances[i];
        let p = s.anchor.point;
        ((sin * p.x + cos * p.y).round() as i64, Reverse(s.data_feature_index), i)
    });
}

impl Bucket for SymbolBucket {
    fn upload<'a>(&'a mut self, up: &mut Upload<'a>) {
        for buffer in [&mut self.text, &mut self.icon, &mut self.sdf_icon] {
            up.vec(&mut buffer.attribute_data);
            if !buffer.features.is_empty() {
                up.vec(&mut buffer.features);
            }
        }
        for (layer_id, paint) in &mut self.paint_properties {
            up.paint_rows(layer_id, &mut paint.icon_binders);
            up.paint_rows(layer_id, &mut paint.text_binders);
        }
    }

    fn max_elevation(&self) -> f32 {
        self.max_height_offset
    }
}

#[cfg(test)]
mod tests {
    use geo_types::{Geometry, Point};
    use mln_engine::bench::TileLayout;
    use mln_engine::tile::TileData;
    use mln_style::bitmap::PremultipliedImage;
    use mln_style::feature::{Feature, Identifier, PropertyMap, Value};
    use mln_style::image::StyleImage;
    use mln_style::size::Size;
    use mln_style::types::SymbolPlacementType;
    use mln_style::{Edit, Style};

    use super::*;

    #[test]
    fn a_range_draws_unless_every_symbol_in_it_is_hidden() {
        let mut opacities = Vec::new();
        // Without placement results, leave rendering enabled.
        assert!(has_visible_vertices(&opacities, 0, 1));

        opacities.extend([
            SymbolBucket::opacity_attributes(false, 0.0),
            SymbolBucket::opacity_attributes(true, 0.0),
            SymbolBucket::opacity_attributes(false, 0.5),
            SymbolBucket::opacity_attributes(true, 1.0),
        ]);
        assert!(!has_visible_vertices(&opacities, 0, 1));
        assert!(has_visible_vertices(&opacities, 1, 1)); // Just starting to fade in.
        assert!(has_visible_vertices(&opacities, 2, 1)); // Still fading out.
        assert!(has_visible_vertices(&opacities, 3, 1));
        assert!(has_visible_vertices(&opacities, 0, 4)); // Mixed visibility in one segment.
        assert!(has_visible_vertices(&opacities, 4, 1)); // Not placed yet.
        assert!(has_visible_vertices(&opacities, usize::MAX, 2));
    }

    #[test]
    fn hidden_quads_leave_fading_quads_in_draw_order_across_segments() {
        let triangles = Triangles {
            segments: vec![SegmentBase::with_lengths(0, 0, 4, 6), SegmentBase::with_lengths(4, 6, 12, 18)],
            ..Default::default()
        };
        let hidden = SymbolBucket::opacity_attributes(false, 0.0);
        let entering = SymbolBucket::opacity_attributes(true, 0.0);
        let leaving = SymbolBucket::opacity_attributes(false, 0.5);
        let opacity = [[hidden; 4], [entering; 4], [hidden; 4], [leaving; 4]];
        let a = [0, 1, 2, 1, 2, 3];
        let b = [4, 5, 6, 5, 6, 7];
        let c = [8, 9, 10, 9, 10, 11];
        let (indexes, ranges) = triangles.visible_indexes([a, c, b, a].as_flattened(), opacity.as_flattened());
        assert_eq!(indexes, [c, a].as_flattened());
        assert_eq!(ranges[0].index_count, 0);
        assert_eq!((ranges[1].first_index, ranges[1].index_count, ranges[1].base_vertex), (0, 12, 4));
    }

    #[test]
    fn segment_visibility_reads_the_segment_range() {
        let mut buffer = Buffer::default();
        let opacities = [
            SymbolBucket::opacity_attributes(false, 0.0),
            SymbolBucket::opacity_attributes(false, 0.0),
            SymbolBucket::opacity_attributes(true, 1.0),
            SymbolBucket::opacity_attributes(true, 1.0),
        ];
        buffer.triangles.segments.push(SegmentBase::with_lengths(0, 0, 2, 0));
        buffer.map_triangles.segments.push(SegmentBase::with_lengths(2, 0, 2, 0));
        assert!(!buffer.segment_has_visible_vertices(&opacities, false, Some(0)));
        assert!(!buffer.segment_has_visible_vertices(&opacities, false, None));
        assert!(buffer.segment_has_visible_vertices(&opacities, true, Some(0)));
        assert!(buffer.segment_has_visible_vertices(&opacities, true, None));
        // An unknown segment draws.
        assert!(buffer.segment_has_visible_vertices(&opacities, false, Some(1)));
    }

    #[test]
    fn a_buckets_elevation_is_its_highest_symbols_height_offset() {
        let style = serde_json::json!({
            "version": 8,
            "sources": {"source": {"type": "vector", "tiles": ["tiles"]}},
            "layers": [{
                "id": "symbol", "type": "symbol", "source": "source",
                "layout": {"icon-image": "marker", "icon-allow-overlap": true, "symbol-height-offset": ["get", "height"]}
            }],
        });
        let registry = crate::registry();
        let mut style = Style::from_json(registry.style(), &style.to_string()).expect("the style");
        let marker = PremultipliedImage::new(Size::new(16, 16));
        let marker = StyleImage::new("marker".to_owned(), marker, 1.0, false, Vec::new(), Vec::new(), None, None, None);
        style.apply(Edit::AddImage(Arc::new(marker.expect("the marker")))).expect("the marker in the style");
        let features = [2.0, 0.0, 1.0]
            .into_iter()
            .enumerate()
            .map(|(i, height)| Feature {
                geometry: Some(Geometry::Point(Point::new(100 * (i as i16 + 1), 100))),
                properties: Arc::new(PropertyMap::from_iter([("height".to_owned(), Value::Double(height))])),
                id: Identifier::Null,
            })
            .collect();
        let data = TileData::Features(Arc::new(features));
        let layout =
            TileLayout::new(&registry, &style, "source", |_| true, (0, 0, 0), &data, |_| None).expect("a layout");
        let laid_out = layout.run(data).expect("the layout's buckets");
        assert_eq!(laid_out.bucket::<SymbolBucket>("symbol").unwrap().max_elevation(), 2.0);
    }

    #[test]
    fn tile_dependent_symbol_placement_and_size_binder_receive_canonical_tile_id() {
        use mln_style::expression::functions::Params;
        use mln_style::expression::{
            Dependency, DynamicEvaluator, DynamicOverload, EvaluationError, EvaluationResult, Expr, Type,
            Value as ExprValue,
        };

        #[derive(Debug)]
        struct TileX;
        impl DynamicEvaluator for TileX {
            fn evaluate(&self, _args: &[Expr], cx: &EvaluationContext<'_>) -> EvaluationResult {
                let id = cx.canonical.ok_or_else(|| EvaluationError::new("missing canonical tile"))?;
                Ok(ExprValue::Number(f64::from(id.x)))
            }
        }

        let mut builder = mln_engine::RegistryBuilder::new();
        crate::register_builtins(&mut builder).unwrap();
        builder
            .functions_mut()
            .add_dynamic(
                "test:tile-x",
                vec![DynamicOverload {
                    result: Type::Number,
                    params: Params::Fixed(vec![]),
                    dependencies: Dependency::TILE,
                    eval: Arc::new(TileX),
                }],
            )
            .unwrap();
        let registry = builder.build();
        let style = serde_json::json!({
            "version": 8,
            "sources": {"source": {"type": "vector", "tiles": ["tiles"]}},
            "layers": [
                {
                    "id": "rising",
                    "type": "symbol",
                    "source": "source",
                    "layout": {
                        "text-field": ["format", ["image", "marker"]],
                        "text-allow-overlap": true,
                        "symbol-placement": ["case", ["==", ["test:tile-x"], 3], "line", "point"],
                        "text-size": ["interpolate", ["linear"], ["zoom"], 4, 0, 5, ["+", 1, ["test:tile-x"]]]
                    }
                },
                {
                    "id": "falling",
                    "type": "symbol",
                    "source": "source",
                    "layout": {
                        "text-field": ["format", ["image", "marker"]],
                        "text-allow-overlap": true,
                        "text-size": ["interpolate", ["linear"], ["zoom"], 4, ["+", 1, ["test:tile-x"]], 5, 0]
                    }
                }
            ],
        });
        let mut style = Style::from_json(registry.style(), &style.to_string()).expect("the style");
        let marker = PremultipliedImage::new(Size::new(16, 16));
        let marker = StyleImage::new("marker".to_owned(), marker, 1.0, false, Vec::new(), Vec::new(), None, None, None);
        style.apply(Edit::AddImage(Arc::new(marker.expect("the marker")))).expect("the marker in the style");
        let line = geo_types::LineString::from(vec![Point::new(100, 100), Point::new(500, 100)]);
        let features = vec![Feature {
            geometry: Some(Geometry::LineString(line)),
            properties: Arc::new(PropertyMap::new()),
            id: Identifier::Null,
        }];
        let data = TileData::Features(Arc::new(features));
        let layout =
            TileLayout::new(&registry, &style, "source", |_| true, (4, 3, 2), &data, |_| None).expect("a layout");
        let laid_out = layout.run(data).expect("the layout's buckets");

        let rising = laid_out.bucket::<SymbolBucket>("rising").expect("a rising symbol bucket");
        assert_eq!(*rising.layout.symbol_placement.uniform(), SymbolPlacementType::Line);
        // At bucket zoom 4, text-size ramps from 0 (z=4) to 4 (z=5). Shaping
        // must evaluate at z=5 (not freeze at z=4) and avoid div-by-zero on
        // inline images.
        assert!(rising.has_text_data(), "shaping must keep TILE|ZOOM text rising from 0 at bucket zoom");
        assert!(
            rising.text.pools.glyph_offsets.iter().all(|o| o.is_finite())
                && rising
                    .text
                    .attribute_data
                    .data()
                    .iter()
                    .all(|v| v.a1[2].abs() < i16::MAX && v.a1[3].abs() < i16::MAX),
            "inline image shaping must not produce non-finite coordinates when bucket zoom size is 0"
        );
        assert_eq!(rising.text_size_binder.evaluate_for_zoom(4.0).size, 0.0);
        assert_eq!(rising.text_size_binder.evaluate_for_zoom(5.0).size, 4.0);

        let falling = laid_out.bucket::<SymbolBucket>("falling").expect("a falling symbol bucket");
        // At bucket zoom 4, text-size ramps from 4 (z=4) to 0 (z=5). Shaping
        // must keep the label drawable for z4 rather than dropping it on z5==0.
        assert!(falling.has_text_data(), "shaping must keep TILE|ZOOM text falling to 0 at bucket zoom + 1");
        assert_eq!(falling.text_size_binder.evaluate_for_zoom(4.0).size, 4.0);
        assert_eq!(falling.text_size_binder.evaluate_for_zoom(5.0).size, 0.0);
    }
}
