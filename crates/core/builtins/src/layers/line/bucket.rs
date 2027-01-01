use mln_engine::draw::rows::FeatureRowVertex;
use mln_engine::layer::binders::{
    CrossFadedPaintPropertyBinder, InterleavedVertexBuffer, InterleavedVertexData, LayerBinders, PaintPropertyBinder,
    PaintPropertyBinderBase, PopulateContext,
};
use mln_engine::layer::{Bucket, EvaluatedLayer, GeometryVec, Upload};
use mln_engine::tile::OverscaledTileID;
use mln_engine::tile::feature::numeric_value_f64;
use mln_gfx::gfx_types::AttributeDataType;
use mln_style::color::Color;
use mln_style::crs::WorldMapping;
use mln_style::expression::{EvaluationContext, Image};
use mln_style::feature::{GeometryCollection, GeometryTileFeature};
use mln_style::geometry::FeatureType;
use mln_style::layers::line_layer_properties::paint_slots;
use mln_style::layers::{LINE_PAINT_SCHEMA, LineLayout, LinePaint};
use mln_style::property::{CrossFaded, DataDriven, EvalProp, EvaluatedProperties};
use mln_style::range::Range;
use mln_style::subdivision_granularity::SubdivisionGranularitySetting;
use mln_style::tile_id::CanonicalTileID;
use mln_style::types::{AlignmentType, HeightMode, LineCapType};

use crate::layers::line::dashes::{DashAtlas, LinePatternCap};
use crate::layers::line::mesh::{
    Elevation, LineAttributes, LineClip, LineLayoutVertex, LineOptions, LinePathVertex, LineProgressVertex, Output,
    Position, ViewportCorner, ViewportVertex, add_line,
};
use crate::layers::segments::{Indexed, SegmentBase};
use crate::layers::subdivision::subdivide_vertex_line;
use crate::layers::tessellator::Tessellator;
use crate::layers::tile_units_per_ground_meter;

mln_engine::paint_property_binders!(
    [rows]
    pub struct LineBinders for LinePaint {
        // The dash entry occupies the first texel whenever it varies by feature.
        line_dasharray: DashArrayBinder => ["dasharray"],
        line_color: PaintPropertyBinder<Color> => ["color"],
        line_blur: PaintPropertyBinder<f32> => ["blur"],
        line_opacity: PaintPropertyBinder<f32> => ["opacity"],
        line_gap_width: PaintPropertyBinder<f32> => ["gapwidth"],
        line_offset: PaintPropertyBinder<f32> => ["offset"],
        line_width: PaintPropertyBinder<f32> => ["width"],
        line_floor_width: PaintPropertyBinder<f32> => ["floorwidth"],
        line_pattern: CrossFadedPaintPropertyBinder<Image> => ["pattern_from", "pattern_to"],
    }
);

/// The binder of `line-dasharray`. Where the dash array differs by feature,
/// each feature's row holds its pattern's [`DashEntry`] in the bucket's
/// [`DashAtlas`], as four floats with the last unused.
#[derive(Clone, Debug, mln_wire::Wire)]
pub(crate) enum DashArrayBinder {
    Constant,
    PerFeature(Box<PerFeatureDashes>),
}

/// The data of a [`DashArrayBinder`] whose dash array differs by feature.
#[derive(Clone, Debug, mln_wire::Wire)]
pub(crate) struct PerFeatureDashes {
    /// The property's per-feature value ([`EvalProp::PerFeature`]).
    value: EvalProp,
    zoom: f32,
    /// The value of `line-cap`.
    cap: EvalProp,
    atlas: DashAtlas,
    vertex_data: InterleavedVertexData,
}

/// The size of a dash vertex: four floats.
const DASH_VERTEX_SIZE: usize = 16;

impl LineBinders {
    pub(crate) fn row_layout(&self, pattern: bool) -> u32 {
        let material: &dyn PaintPropertyBinderBase = if pattern { &self.line_pattern } else { &self.line_color };
        crate::layers::rows::layout(
            &self.interleaved_vertex_buffer,
            self.source_rows(),
            &[
                (&self.line_blur, 0),
                (&self.line_opacity, 0),
                (&self.line_gap_width, 0),
                (&self.line_offset, 0),
                (&self.line_width, 0),
                (&self.line_floor_width, 0),
                (material, 0),
            ],
        )
    }
}

impl mln_engine::layer::binders::PaintTransition for DashArrayBinder {}

impl DashArrayBinder {
    fn is_interpolated(&self) -> bool {
        matches!(self, Self::PerFeature(dashes)
            if dashes.value.expression().is_some_and(|expression| !expression.is_zoom_constant()))
    }

    fn set_row_field(&mut self, buffer: &mut InterleavedVertexBuffer, _source_only: bool) {
        self.set_interleaved(buffer);
    }

    #[must_use]
    pub(crate) fn create(value: &EvalProp, zoom: f32) -> Self {
        match value {
            EvalProp::Transition(t) => Self::create(&t.to, zoom),
            EvalProp::PerFeature { .. } => DashArrayBinder::PerFeature(Box::new(PerFeatureDashes {
                value: value.clone(),
                zoom,
                cap: EvalProp::constant(LineCapType::Butt),
                atlas: DashAtlas::default(),
                vertex_data: InterleavedVertexData::Uninitialized,
            })),
            EvalProp::Constant(_) | EvalProp::CrossFaded(_) | EvalProp::Map(_) | EvalProp::ColorRamp(_) => {
                DashArrayBinder::Constant
            }
        }
    }

    /// Sets the `line-cap` that gives a feature round dashes.
    pub(crate) fn set_line_cap(&mut self, line_cap: DataDriven<'_, LineCapType>) {
        if let DashArrayBinder::PerFeature(dashes) = self {
            dashes.cap.clone_from(line_cap.raw());
        }
    }

    /// The patterns of the features, if the dash array differs by feature.
    #[must_use]
    pub(crate) fn atlas(&self) -> Option<&DashAtlas> {
        match self {
            DashArrayBinder::Constant => None,
            DashArrayBinder::PerFeature(dashes) => Some(&dashes.atlas),
        }
    }

    fn vertex_offset(&self) -> Option<usize> {
        match self {
            DashArrayBinder::Constant => None,
            DashArrayBinder::PerFeature(dashes) => dashes.vertex_data.offset(),
        }
    }
}

impl PaintPropertyBinderBase for DashArrayBinder {
    fn repopulates(&self) -> bool {
        matches!(self, Self::Constant)
    }

    fn set_interleaved(&mut self, buffer: &mut InterleavedVertexBuffer) {
        let DashArrayBinder::PerFeature(dashes) = self else {
            return;
        };
        let vertex_data = &mut dashes.vertex_data;
        let new_vertex_offset = buffer.extend_vertex_format(DASH_VERTEX_SIZE, align_of::<f32>());
        if matches!(vertex_data, InterleavedVertexData::Uninitialized) {
            *vertex_data = InterleavedVertexData::Interleaved { offset: new_vertex_offset };
        }
    }

    fn populate(&mut self, buffer: &mut InterleavedVertexBuffer, cx: &PopulateContext<'_>) {
        let DashArrayBinder::PerFeature(dashes) = self else {
            return;
        };
        let PerFeatureDashes { value, zoom, cap, atlas, vertex_data } = &mut **dashes;
        let Some(vertex_offset) = vertex_data.offset() else {
            return;
        };
        let context = EvaluationContext::with_zoom_feature(f64::from(*zoom), Some(cx.feature))
            .with_canonical_tile_id(Some(cx.canonical))
            .with_world(Some(cx.world));
        let dasharray = CrossFaded::<Vec<f32>>::new(value).evaluate(&context);
        let cap = match DataDriven::<LineCapType>::new(cap).evaluate(&context) {
            LineCapType::Round => LinePatternCap::Round,
            _ => LinePatternCap::Square,
        };
        let entry = atlas.add(&dasharray, cap);
        let row = [entry.y, entry.height, entry.width, 0.0];
        buffer.fill(buffer.vertex_count..cx.length, vertex_offset, bytemuck::cast_slice(&row));
    }

    fn binder_vertex_count(&self, buffer: &InterleavedVertexBuffer) -> usize {
        if self.vertex_offset().is_some() { buffer.vertex_count } else { 0 }
    }

    fn attribute(&self, _buffer: &InterleavedVertexBuffer, _index: usize) -> Option<(AttributeDataType, u32)> {
        Some((AttributeDataType::Float4, self.vertex_offset()? as u32))
    }
}

/// A source layer supplies one height mode per tile. Keep its positions
/// on the CPU only for ground sampling. Viewport vertices share a corner.
#[derive(Clone, mln_wire::Wire)]
pub(crate) struct LineHeights {
    pub(crate) mode: HeightMode,
    pub(crate) units_per_meter: f64,
    range: Range<f32>,
}

#[derive(Clone, mln_wire::Wire)]
pub(super) enum LineMesh {
    Map { vertices: GeometryVec<LineLayoutVertex>, positions: GeometryVec<Position> },
    Viewport { vertices: GeometryVec<ViewportVertex>, corners: GeometryVec<ViewportCorner> },
}

impl LineMesh {
    pub(super) fn len(&self) -> usize {
        match self {
            Self::Map { vertices, .. } => vertices.len(),
            Self::Viewport { vertices, .. } => vertices.len(),
        }
    }

    pub(super) fn viewport(&self) -> bool {
        matches!(self, Self::Viewport { .. })
    }
}

#[derive(Clone, mln_wire::Wire)]
pub(crate) struct LineBucket {
    layout: EvaluatedProperties,
    pub(super) mesh: LineMesh,
    pub(crate) heights: Option<LineHeights>,
    /// Only buckets shared by a dashed or patterned layer need path lengths.
    pub(super) path: Option<GeometryVec<LinePathVertex>>,
    pub(crate) features: GeometryVec<FeatureRowVertex>,
    #[wire(skip)]
    next_row: Option<u32>,
    pub(crate) progress: GeometryVec<LineProgressVertex>,
    /// The parts of their whole lines that the clipped lines are, from and
    /// to a fraction of the whole line's length: a row each of the tile's
    /// color ramp, which `progress` indexes.
    pub(crate) clips: Vec<(f64, f64)>,
    /// The length of the longest clipped line, in tile units.
    pub(crate) max_clip_length: f64,
    pub(crate) triangles: GeometryVec<u16>,
    pub(crate) segments: Vec<SegmentBase>,
    pub(crate) paint_property_binders: LayerBinders<LineBinders>,
    zoom: f32,
    /// How many times the tile is magnified past its data's zoom.
    pub(crate) overscaling: u32,
    pub(super) subdivision_granularity: SubdivisionGranularitySetting,
}

impl LineBucket {
    /// A bucket with no features, for the tile `tile`, of the layers of
    /// `paint_property_binders`, laid out as `layout` says and split as
    /// `subdivision_granularity` says.
    #[must_use]
    pub(crate) fn new(
        layout: EvaluatedProperties,
        mut paint_property_binders: LayerBinders<LineBinders>,
        tile: OverscaledTileID,
        subdivision_granularity: SubdivisionGranularitySetting,
        patterned: bool,
    ) -> Self {
        for binders in paint_property_binders.values_mut() {
            binders.line_dasharray.set_line_cap(LineLayout::new(&layout).line_cap());
        }
        let next_row = paint_property_binders.values().any(|b| b.interleaved_vertex_buffer.stride != 0).then_some(0);
        LineBucket {
            layout,
            mesh: LineMesh::Map { vertices: GeometryVec::default(), positions: GeometryVec::default() },
            heights: None,
            features: GeometryVec::default(),
            next_row,
            progress: GeometryVec::default(),
            path: patterned.then(GeometryVec::default),
            clips: Vec::new(),
            max_clip_length: 0.0,
            triangles: GeometryVec::default(),
            segments: Vec::new(),
            paint_property_binders,
            zoom: f32::from(tile.overscaled_z),
            overscaling: tile.overscale_factor(),
            subdivision_granularity,
        }
    }

    /// The layers' layout values, for the tile.
    pub(crate) fn layout(&self) -> LineLayout<'_> {
        LineLayout::new(&self.layout)
    }

    /// All parts of a multiline share a row, even across segment boundaries.
    pub(crate) fn finish_feature(&mut self) -> Option<usize> {
        let row = self.next_row.as_mut()?;
        if self.mesh.len() == self.features.len() {
            return None;
        }
        self.features.get_mut().resize(self.mesh.len(), FeatureRowVertex { row: *row });
        *row += 1;
        Some(*row as usize)
    }

    /// How far outside a feature a query for `layer` still hits it, from
    /// the layer's current values and the bucket's statistics of them.
    pub(crate) fn query_radius(&self, layer: &EvaluatedLayer) -> f32 {
        let evaluated = LinePaint::new(&layer.paint);
        let binders = self.paint_property_binders.get(&layer.style.id);
        let translate = evaluated.line_translate();
        // A line is offset to either side, so the farthest is the larger of
        // the smallest and the largest offsets' sizes.
        let offset = evaluated_or_max(
            evaluated.line_offset().constant(),
            LINE_PAINT_SCHEMA.default_value(paint_slots::LINE_OFFSET),
            binders.and_then(|b| {
                let statistics = &b.line_offset.statistics;
                Some(statistics.min()?.abs().max(statistics.max()?.abs()))
            }),
        );
        let mut line_width = evaluated_or_max(
            evaluated.line_width().constant(),
            LINE_PAINT_SCHEMA.default_value(paint_slots::LINE_WIDTH),
            binders.and_then(|b| b.line_width.statistics.max()),
        );
        let gap_width = evaluated_or_max(
            evaluated.line_gap_width().constant(),
            LINE_PAINT_SCHEMA.default_value(paint_slots::LINE_GAP_WIDTH),
            binders.and_then(|b| b.line_gap_width.statistics.max()),
        );
        if gap_width != 0.0 {
            line_width = gap_width + 2.0 * line_width;
        }

        line_width / 2.0 + offset.abs() + (translate[0] * translate[0] + translate[1] * translate[1]).sqrt()
    }

    /// Whether the bucket has anything to draw.
    #[must_use]
    pub(crate) fn has_data(&self) -> bool {
        !self.segments.is_empty()
    }

    /// Adds `lines`, the lines of `feature`'s geometry in the tile
    /// `canonical` of the world square of `world`. The feature's layout
    /// values and clip range are read once, for the first line it draws.
    pub(crate) fn add_geometry(
        &mut self,
        lines: &GeometryCollection,
        feature: &dyn GeometryTileFeature,
        canonical: &CanonicalTileID,
        world: &WorldMapping,
        tessellator: &mut Tessellator,
    ) {
        let mut meters = lines.heights().map(|heights| {
            let raised = self.heights.get_or_insert_with(|| {
                if LineLayout::new(&self.layout).line_pitch_alignment() == AlignmentType::Viewport {
                    self.mesh =
                        LineMesh::Viewport { vertices: GeometryVec::default(), corners: GeometryVec::default() };
                }
                LineHeights {
                    mode: heights.mode,
                    units_per_meter: tile_units_per_ground_meter(world, canonical),
                    range: Range::default(),
                }
            });
            heights.extend_range(&mut raised.range);
            heights.meters.as_slice()
        });
        let closed = feature.feature_type() == FeatureType::Polygon;
        let granularity = self.subdivision_granularity.line.granularity_for_zoom_level(canonical.z);
        let mut options = None;
        for line in lines.iter() {
            let heights = meters.as_mut().and_then(|rest| rest.split_off(..line.len()));
            if line.len() < if closed { 3 } else { 2 } {
                continue;
            }
            let options = options.get_or_insert_with(|| self.line_options(feature, closed, canonical, world));
            let subdivided;
            let line = if heights.is_none() && granularity >= 2 {
                subdivided = subdivide_vertex_line(line, granularity, false);
                &subdivided
            } else {
                line
            };
            let options = LineOptions { clip: options.clip.map(|clip| self.add_clip(clip)), ..*options };
            let attributes = LineAttributes {
                progress: self.progress.get_mut(),
                path: self.path.as_mut().map(GeometryVec::get_mut),
            };
            let mut triangles = Indexed { indexes: self.triangles.get_mut(), segments: &mut self.segments };
            let elevation = heights.zip(self.heights.as_ref()).map(|(meters, raised)| Elevation {
                meters,
                units_per_meter: raised.units_per_meter,
                granularity: super::mesh::pieces(raised.mode, granularity, self.subdivision_granularity.terrain > 1),
            });
            let output = match &mut self.mesh {
                LineMesh::Map { vertices, positions } => Output::Map {
                    vertices: vertices.get_mut(),
                    positions: elevation.as_ref().map(|_| positions.get_mut()),
                },
                LineMesh::Viewport { vertices, corners } => {
                    Output::Viewport { vertices: vertices.get_mut(), corners: corners.get_mut() }
                }
            };
            let length =
                add_line(output, attributes, Some(&mut triangles), &mut tessellator.line, line, &options, elevation);
            self.max_clip_length = self.max_clip_length.max(length);
        }
    }

    /// `clip`, of the clipped line `line`, with the row of the color ramp
    /// that covers it: the last row if the line before covered the same
    /// part, and a new one otherwise.
    fn add_clip(&mut self, clip: LineClip) -> LineClip {
        if self.clips.last() != Some(&(clip.start, clip.end)) {
            self.clips.push((clip.start, clip.end));
        }
        LineClip { row: (self.clips.len() - 1) as u32, ..clip }
    }

    /// How the lines of `feature` draw: its layout values, and the range of
    /// it that draws if it is clipped.
    fn line_options(
        &self,
        feature: &dyn GeometryTileFeature,
        closed: bool,
        canonical: &CanonicalTileID,
        world: &WorldMapping,
    ) -> LineOptions {
        let clip = match (feature.value("mapbox_clip_start"), feature.value("mapbox_clip_end")) {
            (Some(start), Some(end)) => numeric_value_f64(&start).zip(numeric_value_f64(&end)),
            _ => None,
        };
        let context = EvaluationContext::with_zoom_feature(f64::from(self.zoom), Some(feature))
            .with_canonical_tile_id(Some(canonical))
            .with_world(Some(world));
        let clip = clip.filter(|(start, end)| start <= end).map(|(start, end)| LineClip {
            start,
            end,
            row: 0,
            distances: feature.line_distances(),
        });
        LineOptions { clip, ..LineOptions::for_feature(self.layout(), &context, closed, self.overscaling) }
    }
}

impl LineOptions {
    pub(crate) fn for_feature(
        layout: LineLayout<'_>,
        context: &EvaluationContext<'_>,
        closed: bool,
        overscaling: u32,
    ) -> Self {
        Self {
            closed,
            join: layout.line_join().evaluate(context),
            cap: layout.line_cap().evaluate(context),
            miter_limit: layout.line_miter_limit().evaluate(context),
            round_limit: layout.line_round_limit().evaluate(context),
            overscaling,
            clip: None,
        }
    }
}

/// A data-driven property's largest value over the bucket's features, from
/// its binder's `statistics_max`, or else its constant value or default.
fn evaluated_or_max(evaluated_constant: Option<f32>, default_value: f32, statistics_max: Option<f32>) -> f32 {
    match statistics_max {
        Some(max) => max,
        None => evaluated_constant.unwrap_or(default_value),
    }
}

impl Bucket for LineBucket {
    fn height_range(&self) -> Option<Range<f32>> {
        self.heights.as_ref().map(|h| h.range)
    }

    fn upload<'a>(&'a mut self, up: &mut Upload<'a>) {
        let fixed = up.caps().is_some()
            && self
                .heights
                .as_ref()
                .is_some_and(|h| h.mode != HeightMode::Ground || self.subdivision_granularity.terrain <= 1);
        match &mut self.mesh {
            LineMesh::Map { vertices, positions } => {
                if fixed {
                    up.derive(positions, |points| points.iter().map(|p| p.z).collect());
                    positions.discard();
                }
                up.vec(vertices);
            }
            LineMesh::Viewport { vertices, corners } => {
                if fixed {
                    up.derive(corners, |corners| super::layer::viewport_heights(corners, |_| 0.0));
                    corners.discard();
                }
                up.vec(vertices);
            }
        }
        if let Some(path) = &mut self.path {
            up.vec(path);
        }
        if !self.progress.is_empty() {
            up.vec(&mut self.progress);
        }
        up.indexes(&mut self.triangles);
        if !self.features.is_empty() {
            up.vec(&mut self.features);
        }
        up.rows(&mut self.paint_property_binders);
    }
}

#[cfg(test)]
#[path = "bucket_test.rs"]
mod tests;
