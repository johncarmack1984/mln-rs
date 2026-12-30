// The binders of a layer's data-driven paint properties, which write each
// feature's values into the vertices its draws read: `PaintPropertyBinder<T>`
// for a constant, source or composite function, and
// `CrossFadedPaintPropertyBinder<T>` for the cross-faded (pattern) ones.
// `paint_property_binders!` declares a layer type's set of them.
//
// The binders write into the bucket's `InterleavedVertexBuffer`, which is
// passed in, in the vertices' in-memory layout (native-endian floats and
// u16s), so the buffer is the GPU vertex data as it uploads.

use mln_gfx::gfx_types::AttributeDataType;
use mln_style::color::Color;
use mln_style::crs::WorldMapping;
use mln_style::expression::{Dependency, EvaluationContext, Image, Value, ValueConverter};
use mln_style::feature::GeometryTileFeature;
use mln_style::hash::HashMap;
use mln_style::interpolate::Interpolate;
use mln_style::property::evaluated::{Evaluated, Faded};
use mln_style::property::expression::PropertyExpression;
use mln_style::range::Range;
use mln_style::tile_id::CanonicalTileID;
use mln_style::types::Rotation;

use crate::draw::vertex::{VertexAttribute, VertexBinding};
use crate::draw::vertex_attribute::Uniforms;
use crate::draw::vertices::VertexBuffer;
use crate::layer::bucket_geometry::GeometryVec;
use crate::layer::paint_property_statistics::{PaintPropertyStatistics, StatisticValue};
use crate::text::atlas::ImagePositions;
use crate::tile::TileLayer;
use crate::tile::feature::feature_id_to_string;

/// Maps vertex range to feature index.
#[derive(Clone, Debug, PartialEq, mln_wire::Wire)]
pub(crate) struct FeatureVertexRange {
    /// A formatted section's overrides also apply when feature state changes.
    section: Option<Box<Value>>,
    pub(crate) feature_index: usize,
    pub(crate) start: usize,
    pub(crate) end: usize,
}

/// The vertex ranges of each feature, by id, of a binder whose values depend
/// on feature state. A layout adds features in tile order, not id order. It
/// is written in id order (`mln_wire::sorted`), so that a bucket always
/// encodes to the same bytes.
#[derive(Clone, Debug, mln_wire::Wire)]
pub(crate) struct FeatureVertexRanges {
    canonical: CanonicalTileID,
    world: WorldMapping,
    #[wire(with = "mln_wire::sorted::map")]
    ranges: HashMap<String, Vec<FeatureVertexRange>>,
}

impl FeatureVertexRanges {
    /// Keep the coordinate system with the vertices that need reevaluation.
    /// A binder that never reads feature state needs neither.
    fn record(map: &mut Option<Box<Self>>, cx: &PopulateContext<'_>, start: usize) {
        let Some(id) = feature_id_to_string(&cx.feature.id()) else { return };
        let map = map.get_or_insert_with(|| {
            Box::new(Self { canonical: *cx.canonical, world: cx.world.clone(), ranges: HashMap::default() })
        });
        let section = match cx.formatted_section {
            Value::Null => None,
            Value::Object(options) if options.is_empty() => None,
            value => Some(Box::new(value.clone())),
        };
        map.ranges.entry(id).or_default().push(FeatureVertexRange {
            feature_index: cx.index,
            start,
            end: cx.length,
            section,
        });
    }
}

/// Interleaved paint values for a set of binders. A layout writes one
/// record per vertex or, for indexed paint, one per feature.
#[derive(Clone, Debug, Default, PartialEq, mln_wire::Wire)]
pub struct InterleavedVertexBuffer {
    pub stride: usize,
    pub vertex_count: usize,
    pub shared_vertex_vector: GeometryVec<u8>,
}

impl InterleavedVertexBuffer {
    /// Writes `value` at `offset` in each of the vertices `indexes`.
    pub fn fill(&mut self, indexes: std::ops::Range<usize>, offset: usize, value: &[u8]) {
        // Taking the vertices copies a worker's buffer into wasm memory.
        if indexes.is_empty() {
            return;
        }
        let stride = self.stride;
        let data = self.shared_vertex_vector.get_mut();
        for index in indexes {
            let start = stride * index + offset;
            debug_assert!(start + value.len() <= data.len());
            data[start..start + value.len()].copy_from_slice(value);
        }
    }

    /// Appends a field of `size` bytes, aligned to `alignment`, to the vertex
    /// format and returns its offset.
    pub fn extend_vertex_format(&mut self, size: usize, alignment: usize) -> usize {
        let mut offset = self.stride & (alignment - 1);
        if offset != 0 {
            offset = alignment - offset;
        }

        let vertex_offset = self.stride + offset;
        self.stride += size + offset;

        vertex_offset
    }
}

/// The value types of data-driven paint properties with a single attribute
/// (`float` and `Color` in circle, fill and line): the attribute's value of
/// a value ([`attribute_value`](Self::attribute_value)), and its type.
pub trait BinderValue:
    'static + Interpolate + PartialEq + Clone + Default + ValueConverter + StatisticValue + std::fmt::Debug
{
    /// The number of floats `attribute_value` uses.
    const DIMENSIONS: usize;
    /// The attribute's type for a value that doesn't change with the zoom.
    const BASE_DATA_TYPE: AttributeDataType;
    /// The attribute's type for a value interpolated between two zooms.
    const INTERPOLATED_DATA_TYPE: AttributeDataType;

    /// The attribute's floats; only the first `DIMENSIONS` entries are used.
    fn attribute_value(&self) -> [f32; 2];

    /// The attribute values of a property that the shader interpolates between
    /// `min` and `max`, its values at the zoom stops: `min`'s, then `max`'s, in
    /// the first `2 * DIMENSIONS` floats.
    fn zoom_stop_values(min: &Self, max: &Self) -> [f32; 4] {
        let mut values = [0.0; 4];
        values[..Self::DIMENSIONS].copy_from_slice(&min.attribute_value()[..Self::DIMENSIONS]);
        values[Self::DIMENSIONS..2 * Self::DIMENSIONS].copy_from_slice(&max.attribute_value()[..Self::DIMENSIONS]);
        values
    }
}

impl BinderValue for f32 {
    const DIMENSIONS: usize = 1;
    const BASE_DATA_TYPE: AttributeDataType = AttributeDataType::Float;
    const INTERPOLATED_DATA_TYPE: AttributeDataType = AttributeDataType::Float2;

    fn attribute_value(&self) -> [f32; 2] {
        [*self, 0.0]
    }
}

/// Packs two values into a `u16`: `a as u16 * 256 + b as u16`, computed as an
/// `i32` and truncated.
fn pack_uint8_pair(a: f32, b: f32) -> u16 {
    (i32::from(a as u16) * 256 + i32::from(b as u16)) as u16
}

impl BinderValue for Color {
    const DIMENSIONS: usize = 2;
    const BASE_DATA_TYPE: AttributeDataType = AttributeDataType::Float2;
    const INTERPOLATED_DATA_TYPE: AttributeDataType = AttributeDataType::Float4;

    /// Encode a four-component color value into a pair of floats, with 8
    /// bits for each component: for each float we use the upper 8 bits for
    /// one component (e.g. (color.r * 255) * 256), and the lower 8 for
    /// another.
    ///
    /// Also note that colors come in as floats 0..1, so we scale by 255.
    ///
    /// The values of no color ([`Color::NONE`]) are negative, as no color's
    /// are, for a layer whose shader colors a feature without one another
    /// way.
    fn attribute_value(&self) -> [f32; 2] {
        if *self == Color::NONE {
            return [-1.0; 2];
        }
        let [r, g, b, a] = self.to_premultiplied();
        [f32::from(pack_uint8_pair(255.0 * r, 255.0 * g)), f32::from(pack_uint8_pair(255.0 * b, 255.0 * a))]
    }
}

impl BinderValue for [f32; 2] {
    const DIMENSIONS: usize = 2;
    const BASE_DATA_TYPE: AttributeDataType = AttributeDataType::Float2;
    const INTERPOLATED_DATA_TYPE: AttributeDataType = AttributeDataType::Float4;

    fn attribute_value(&self) -> [f32; 2] {
        *self
    }
}

impl BinderValue for Rotation {
    const DIMENSIONS: usize = 1;
    const BASE_DATA_TYPE: AttributeDataType = AttributeDataType::Float;
    const INTERPOLATED_DATA_TYPE: AttributeDataType = AttributeDataType::Float2;

    fn attribute_value(&self) -> [f32; 2] {
        [self.angle() as f32, 0.0]
    }

    fn zoom_stop_values(min: &Self, max: &Self) -> [f32; 4] {
        let a = min.angle() as f32;
        let mut b = max.angle() as f32;
        let diff = b - a;
        if diff > 180.0 {
            b -= 360.0;
        } else if diff < -180.0 {
            b += 360.0;
        }
        [a, b, 0.0, 0.0]
    }
}

impl BinderValue for bool {
    const DIMENSIONS: usize = 1;
    const BASE_DATA_TYPE: AttributeDataType = AttributeDataType::Float;
    const INTERPOLATED_DATA_TYPE: AttributeDataType = AttributeDataType::Float2;

    fn attribute_value(&self) -> [f32; 2] {
        [if *self { 1.0 } else { 0.0 }, 0.0]
    }
}

/// The attribute values of a property that the shader interpolates between
/// `min` and `max`, its values at the zoom stops: `min`'s, then `max`'s, in
/// the first `2 * T::DIMENSIONS` floats.
fn zoom_stop_values<T: BinderValue>(min: &T, max: &T) -> [f32; 4] {
    T::zoom_stop_values(min, max)
}

/// The active endpoints of one field, in order from oldest to newest.
/// Interrupting a transition adds one more column until the earlier one
/// finishes. Store typed values so color interpolation happens before packing.
#[derive(Clone, Debug, mln_wire::Wire)]
pub(crate) struct Animation<T> {
    columns: Vec<Column<T>>,
    zoom: f64,
    feature_map: Option<Box<FeatureVertexRanges>>,
}

#[derive(Clone, Debug, mln_wire::Wire)]
struct Column<T> {
    endpoint: Evaluated<T>,
    progress: f32,
    values: Vec<T>,
}

impl<T> Column<T> {
    fn value(&self, row: usize) -> Option<&T> {
        if self.endpoint.is_constant() { Some(self.endpoint.uniform()) } else { self.values.get(row) }
    }
}

impl<T: BinderValue> Animation<T> {
    fn new(value: &Evaluated<T>, zoom: f64) -> Self {
        let mut columns = Vec::new();
        let mut current = value;
        while let Evaluated::Transition(t) = current {
            columns.push(Column { endpoint: t.to.clone(), progress: t.progress, values: Vec::new() });
            current = &t.from;
        }
        columns.push(Column { endpoint: current.clone(), progress: 0.0, values: Vec::new() });
        columns.reverse();
        Self { columns, zoom, feature_map: None }
    }

    /// Progress is the only input that normally changes between frames.
    /// A zoom-dependent expression or a newly settled endpoint can require
    /// a fresh evaluation of the features instead.
    fn advance(&mut self, value: &Evaluated<T>) -> bool {
        let Evaluated::Transition(t) = value else {
            return false;
        };
        if t.zoom != self.zoom && value.dependencies().intersects(Dependency::ZOOM) {
            return false;
        }
        let mut current = value;
        for (i, col) in self.columns.iter_mut().enumerate().rev() {
            match current {
                Evaluated::Transition(t) if t.to == col.endpoint => {
                    col.progress = t.progress;
                    current = &t.from;
                }
                _ => return i == 0 && current == &col.endpoint,
            }
        }
        false
    }

    fn cache(columns: &mut [Column<T>], zoom: f64, context: &EvaluationContext<'_>, row: usize) {
        for col in columns {
            if col.endpoint.is_constant() {
                continue;
            }
            let value = col.endpoint.evaluate_endpoint(&EvaluationContext { zoom: Some(zoom), ..*context });
            if let Some(slot) = col.values.get_mut(row) {
                *slot = value;
            } else {
                col.values.push(value);
            }
        }
    }

    fn mix(columns: &[Column<T>], row: usize) -> Option<T> {
        let (first, rest) = columns.split_first()?;
        let mut value = first.value(row)?.clone();
        for col in rest {
            value = value.interpolate(col.value(row)?, f64::from(col.progress));
        }
        Some(value)
    }
}

/// The result of advancing a layer's paint to the current frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum PaintStep {
    #[default]
    Unchanged,
    Updated,
    Rebuild,
}

/// The data of a `PaintPropertyBinder` subclass.
#[derive(Clone, Debug, mln_wire::Wire)]
pub(crate) enum PaintPropertyBinderKind<T> {
    Animated {
        animation: Box<Animation<T>>,
        vertex_data: InterleavedVertexData,
    },
    Constant {
        constant: T,
    },
    SourceFunction {
        expression: PropertyExpression<T>,
        default_value: T,
        feature_map: Option<Box<FeatureVertexRanges>>,
        vertex_data: InterleavedVertexData,
    },
    CompositeFunction {
        expression: PropertyExpression<T>,
        default_value: T,
        zoom_range: Range<f32>,
        feature_map: Option<Box<FeatureVertexRanges>>,
        vertex_data: InterleavedVertexData,
    },
}

/// Where a binder's values are in the interleaved vertex: not yet placed,
/// or at a byte offset.
#[derive(Clone, Debug, mln_wire::Wire, PartialEq, Eq)]
pub enum InterleavedVertexData {
    Uninitialized,
    Interleaved { offset: usize },
}

impl InterleavedVertexData {
    /// The byte offset of the values, once they are placed.
    #[must_use]
    pub fn offset(&self) -> Option<usize> {
        match self {
            Self::Uninitialized => None,
            Self::Interleaved { offset } => Some(*offset),
        }
    }
}

impl<T> PaintPropertyBinderKind<T> {
    fn vertex_offset(&self) -> Option<usize> {
        match self {
            Self::Constant { .. } => None,
            Self::Animated { vertex_data, .. }
            | Self::SourceFunction { vertex_data, .. }
            | Self::CompositeFunction { vertex_data, .. } => vertex_data.offset(),
        }
    }
}

impl<T: Clone + ValueConverter> PaintPropertyBinderKind<T> {
    /// Reevaluate each changed feature at the same tile and zoom stops
    /// as in layout. A source function has only the first value.
    fn update(
        &self,
        states: &crate::layer::bucket::FeatureStates,
        layer: &TileLayer<'_>,
        mut write: impl FnMut(std::ops::Range<usize>, T, Option<T>),
    ) {
        let (expression, default_value, feature_map, zoom) = match self {
            Self::Constant { .. } | Self::Animated { .. } => return,
            Self::SourceFunction { expression, default_value, feature_map, .. } => {
                (expression, default_value, feature_map, None)
            }
            Self::CompositeFunction { expression, default_value, feature_map, zoom_range, .. } => {
                (expression, default_value, feature_map, Some(zoom_range))
            }
        };
        let Some(map) = feature_map else { return };
        map.visit(states, layer, |range, inputs| {
            let evaluate = |zoom| expression.evaluate(&EvaluationContext { zoom, ..*inputs }, default_value.clone());
            let min = evaluate(zoom.map(|range| f64::from(range.min)));
            let max = zoom.map(|range| evaluate(Some(f64::from(range.max))));
            write(range, min, max);
        });
    }
}

impl FeatureVertexRanges {
    fn visit(
        &self,
        states: &crate::layer::bucket::FeatureStates,
        layer: &TileLayer<'_>,
        mut f: impl FnMut(std::ops::Range<usize>, &EvaluationContext<'_>),
    ) {
        for (id, state) in states {
            let Some(positions) = self.ranges.get(id) else { continue };
            for pos in positions {
                let Ok(feature) = layer.feature(pos.feature_index) else { continue };
                let inputs = EvaluationContext::from_feature(Some(&feature))
                    .with_feature_state(Some(state))
                    .with_formatted_section(pos.section.as_deref())
                    .with_canonical_tile_id(Some(&self.canonical))
                    .with_world(Some(&self.world));
                f(pos.start..pos.end, &inputs);
            }
        }
    }
}

/// The binder of a data-driven paint property of a single attribute: its
/// constant, or each feature's value, or each feature's values at the two
/// zooms its expression interpolates between, in the bucket's interleaved
/// vertices, with their statistics.
#[derive(Clone, Debug, mln_wire::Wire)]
pub struct PaintPropertyBinder<T> {
    pub(crate) kind: PaintPropertyBinderKind<T>,
    pub statistics: PaintPropertyStatistics<T>,
}

/// How a row field responds to the animation clock. Patterns and dash
/// arrays have no intermediate values to write.
pub trait PaintTransition<T>: PaintPropertyBinderBase {
    /// Whether time or feature state can change this field in place.
    fn is_dynamic(&self) -> bool {
        self.depends_on_feature_state()
    }

    /// Advances an active field in its existing row layout.
    fn step(&mut self, _: &Evaluated<T>, _: &mut InterleavedVertexBuffer) -> PaintStep {
        PaintStep::Unchanged
    }
}

impl PaintTransition<Image> for CrossFadedPaintPropertyBinder<Image> {}

impl<T: BinderValue> PaintTransition<T> for PaintPropertyBinder<T> {
    fn is_dynamic(&self) -> bool {
        matches!(self.kind, PaintPropertyBinderKind::Animated { .. }) || self.depends_on_feature_state()
    }

    fn step(&mut self, value: &Evaluated<T>, buffer: &mut InterleavedVertexBuffer) -> PaintStep {
        let PaintPropertyBinderKind::Animated { animation, vertex_data } = &mut self.kind else {
            return if matches!(value, Evaluated::Transition(_)) { PaintStep::Rebuild } else { PaintStep::Unchanged };
        };
        let Some(offset) = vertex_data.offset() else {
            return PaintStep::Rebuild;
        };
        if !animation.advance(value) {
            return PaintStep::Rebuild;
        }
        self.statistics = PaintPropertyStatistics::default();
        for row in 0..buffer.vertex_count {
            if let Some(value) = Animation::mix(&animation.columns, row) {
                self.statistics.add(&value);
                buffer.fill(row..row + 1, offset, bytemuck::cast_slice(&value.attribute_value()[..T::DIMENSIONS]));
            }
        }
        PaintStep::Updated
    }
}

impl<T: BinderValue> PaintPropertyBinder<T> {
    /// The binder of `value`, a property evaluated for a tile at `zoom`.
    pub fn create(value: &Evaluated<T>, zoom: f32) -> Self {
        let kind = match value {
            Evaluated::Transition(t) => PaintPropertyBinderKind::Animated {
                animation: Box::new(Animation::new(value, t.zoom)),
                vertex_data: InterleavedVertexData::Uninitialized,
            },
            Evaluated::Constant(constant) | Evaluated::CrossFaded(Faded { to: constant, .. }) => {
                PaintPropertyBinderKind::Constant { constant: constant.clone() }
            }
            Evaluated::PerFeature { expression, default } => {
                let default_value = default.clone();
                if expression.is_zoom_constant() {
                    PaintPropertyBinderKind::SourceFunction {
                        expression: expression.clone(),
                        default_value,
                        feature_map: None,
                        vertex_data: InterleavedVertexData::Uninitialized,
                    }
                } else {
                    PaintPropertyBinderKind::CompositeFunction {
                        expression: expression.clone(),
                        default_value,
                        zoom_range: Range::new(zoom, zoom + 1.0),
                        feature_map: None,
                        vertex_data: InterleavedVertexData::Uninitialized,
                    }
                }
            }
        };
        PaintPropertyBinder { kind, statistics: PaintPropertyStatistics::default() }
    }

    /// Adds the binder's zoom-interpolated vertex to the vertex format. The
    /// constant binder has no vertex data and does nothing.
    ///
    /// A source function writes only its first `DIMENSIONS` floats and its
    /// attribute reads only those, but it keeps room for both zoom stops:
    /// the shaders that pull paint values from the vertices by offset (fill
    /// outlines, fill-extrusion walls) read `2 * DIMENSIONS` floats of
    /// every property and mix them by the property's interpolation factor,
    /// which is 0 for a source function, so the unused floats must be there
    /// and finite.
    pub(crate) fn set_interleaved_buffer(&mut self, buffer: &mut InterleavedVertexBuffer) {
        self.set_row_field(buffer, false);
    }

    /// Places a property in a feature row. A source-only row omits the
    /// unused second zoom stop of every field.
    pub fn set_row_field(&mut self, buffer: &mut InterleavedVertexBuffer, source_only: bool) {
        let (vertex_data, stops) = match &mut self.kind {
            PaintPropertyBinderKind::Constant { .. } => return,
            PaintPropertyBinderKind::Animated { vertex_data, .. }
            | PaintPropertyBinderKind::SourceFunction { vertex_data, .. } => {
                (vertex_data, if source_only { 1 } else { 2 })
            }
            PaintPropertyBinderKind::CompositeFunction { vertex_data, .. } => (vertex_data, 2),
        };
        let size = stops * T::DIMENSIONS * size_of::<f32>();
        let new_vertex_offset = buffer.extend_vertex_format(size, align_of::<f32>());
        if matches!(vertex_data, InterleavedVertexData::Uninitialized) {
            *vertex_data = InterleavedVertexData::Interleaved { offset: new_vertex_offset };
        }
    }

    /// Reserves both stops even for uniform fields so a shader can read a
    /// whole row at fixed offsets without per-draw layout information.
    pub fn set_fixed_row_field(&mut self, buffer: &mut InterleavedVertexBuffer) {
        if matches!(self.kind, PaintPropertyBinderKind::Constant { .. }) {
            buffer.extend_vertex_format(2 * T::DIMENSIONS * size_of::<f32>(), align_of::<f32>());
        } else {
            self.set_row_field(buffer, false);
        }
    }

    pub(crate) fn vertex_count(&self, buffer: &InterleavedVertexBuffer) -> usize {
        if self.kind.vertex_offset().is_some() { buffer.vertex_count } else { 0 }
    }

    /// Whether the binder interpolates values at two zoom stops.
    #[must_use]
    pub fn is_interpolated(&self) -> bool {
        matches!(self.kind, PaintPropertyBinderKind::CompositeFunction { .. })
    }

    fn populate_vertex_vector(&mut self, buffer: &mut InterleavedVertexBuffer, cx: &PopulateContext<'_>) {
        let feature = cx.feature;
        let length = cx.length;
        let inputs = EvaluationContext::default()
            .with_formatted_section(Some(cx.formatted_section))
            .with_canonical_tile_id(Some(cx.canonical))
            .with_world(Some(cx.world));
        let Some(vertex_offset) = self.kind.vertex_offset() else { return };
        let elements = self.vertex_count(buffer);
        let (expression, feature_map) = match &mut self.kind {
            PaintPropertyBinderKind::Constant { .. } => return,
            PaintPropertyBinderKind::Animated { animation, .. } => {
                let inputs = EvaluationContext { feature: Some(feature), ..inputs };
                Animation::cache(&mut animation.columns, animation.zoom, &inputs, elements);
                if let Some(value) = Animation::mix(&animation.columns, elements) {
                    self.statistics.add(&value);
                    buffer.fill(
                        elements..length,
                        vertex_offset,
                        bytemuck::cast_slice(&value.attribute_value()[..T::DIMENSIONS]),
                    );
                }
                if animation.columns.iter().any(|c| c.endpoint.dependencies().intersects(Dependency::FEATURE_STATE)) {
                    FeatureVertexRanges::record(&mut animation.feature_map, cx, elements);
                }
                return;
            }
            PaintPropertyBinderKind::SourceFunction { expression, default_value, feature_map, .. } => {
                let evaluated =
                    expression.evaluate(&EvaluationContext { feature: Some(feature), ..inputs }, default_value.clone());
                self.statistics.add(&evaluated);
                let value = evaluated.attribute_value();
                // The base attribute only.
                buffer.fill(elements..length, vertex_offset, bytemuck::cast_slice(&value[..T::DIMENSIONS]));
                (expression, feature_map)
            }
            PaintPropertyBinderKind::CompositeFunction {
                expression, default_value, zoom_range, feature_map, ..
            } => {
                let at =
                    |zoom: f32| EvaluationContext { zoom: Some(f64::from(zoom)), feature: Some(feature), ..inputs };
                let min = expression.evaluate(&at(zoom_range.min), default_value.clone());
                let max = expression.evaluate(&at(zoom_range.max), default_value.clone());
                self.statistics.add(&min);
                self.statistics.add(&max);
                let value = zoom_stop_values(&min, &max);
                buffer.fill(elements..length, vertex_offset, bytemuck::cast_slice(&value[..2 * T::DIMENSIONS]));
                (expression, feature_map)
            }
        };
        if expression.expression().has(Dependency::FEATURE_STATE) {
            FeatureVertexRanges::record(feature_map, cx, elements);
        }
    }

    /// The largest value the binder holds for its features: its constant,
    /// or the largest it evaluated for them at either zoom stop. `None` for
    /// value types without statistics, and before any feature is added.
    #[must_use]
    pub fn max(&self) -> Option<f32> {
        match &self.kind {
            PaintPropertyBinderKind::Constant { constant } => constant.statistic(),
            PaintPropertyBinderKind::Animated { .. }
            | PaintPropertyBinderKind::SourceFunction { .. }
            | PaintPropertyBinderKind::CompositeFunction { .. } => self.statistics.max(),
        }
    }

    /// The smallest value the binder evaluated for its data-driven features at
    /// either zoom stop; `None` for constant binders (whose live value comes
    /// from the layer's evaluation), value types without statistics, and
    /// before any feature is added.
    #[must_use]
    pub fn data_min(&self) -> Option<f32> {
        match &self.kind {
            PaintPropertyBinderKind::Constant { .. } => None,
            PaintPropertyBinderKind::Animated { .. }
            | PaintPropertyBinderKind::SourceFunction { .. }
            | PaintPropertyBinderKind::CompositeFunction { .. } => self.statistics.min(),
        }
    }

    /// The factor that interpolates between the vertex's two zoom stops; 0
    /// unless the binder is a composite function.
    pub fn interpolation_factor(&self, current_zoom: f32) -> f32 {
        match &self.kind {
            PaintPropertyBinderKind::Animated { .. }
            | PaintPropertyBinderKind::Constant { .. }
            | PaintPropertyBinderKind::SourceFunction { .. } => 0.0,
            PaintPropertyBinderKind::CompositeFunction { expression, zoom_range, .. } => {
                let possibly_rounded_zoom =
                    if expression.use_integer_zoom() { current_zoom.floor() } else { current_zoom };

                let zoom_range = Range::new(f64::from(zoom_range.min), f64::from(zoom_range.max));
                let t = expression.interpolation_factor(zoom_range, f64::from(possibly_rounded_zoom));
                mln_style::math::fmaxf(0.0, mln_style::math::fminf(1.0, t))
            }
        }
    }

    /// Where the property's attribute reads its values in `shared`, the
    /// vertices of `buffer`; `None` without values.
    pub(crate) fn apply_paint_property(&self, buffer: &InterleavedVertexBuffer) -> Option<(AttributeDataType, u32)> {
        if let Some(vertex_offset) = self.kind.vertex_offset() {
            let data_type = if self.is_interpolated() { T::INTERPOLATED_DATA_TYPE } else { T::BASE_DATA_TYPE };
            Some((data_type, vertex_offset as u32))
        } else {
            // Without an interleaved buffer there are no vertices to read.
            debug_assert_eq!(self.vertex_count(buffer), 0);
            None
        }
    }
}

/// Paint binder for a data-driven dynamic `Enum` property, mapping evaluated
/// string variant labels to 0-based `f32` indices (`Float`, or `Float2` when
/// zoom-dependent).
#[derive(Clone, Debug, mln_wire::Wire)]
pub struct EnumPaintPropertyBinder {
    kind: PaintPropertyBinderKind<String>,
    variants: Vec<String>,
    default_index: u32,
}

impl EnumPaintPropertyBinder {
    /// Creates an enum binder for `value` at tile `zoom`.
    #[must_use]
    pub fn create<S: AsRef<str>>(value: &Evaluated<String>, zoom: f32, variants: &[S], default_index: u32) -> Self {
        let kind = match value {
            Evaluated::Transition(t) => return Self::create(&t.to, zoom, variants, default_index),
            Evaluated::Constant(constant) | Evaluated::CrossFaded(Faded { to: constant, .. }) => {
                PaintPropertyBinderKind::Constant { constant: constant.clone() }
            }
            Evaluated::PerFeature { expression, default } => {
                if expression.is_zoom_constant() {
                    PaintPropertyBinderKind::SourceFunction {
                        expression: expression.clone(),
                        default_value: default.clone(),
                        feature_map: None,
                        vertex_data: InterleavedVertexData::Uninitialized,
                    }
                } else {
                    PaintPropertyBinderKind::CompositeFunction {
                        expression: expression.clone(),
                        default_value: default.clone(),
                        zoom_range: Range::new(zoom, zoom + 1.0),
                        feature_map: None,
                        vertex_data: InterleavedVertexData::Uninitialized,
                    }
                }
            }
        };
        Self { kind, variants: variants.iter().map(|s| s.as_ref().to_owned()).collect(), default_index }
    }

    fn resolve(&self, label: &str) -> f32 {
        self.variants.iter().position(|v| v == label).map_or(self.default_index, |i| i as u32) as f32
    }

    /// Zoom interpolation factor; 0 unless this is a composite expression.
    #[must_use]
    pub fn interpolation_factor(&self, current_zoom: f32) -> f32 {
        match &self.kind {
            PaintPropertyBinderKind::Animated { .. }
            | PaintPropertyBinderKind::Constant { .. }
            | PaintPropertyBinderKind::SourceFunction { .. } => 0.0,
            PaintPropertyBinderKind::CompositeFunction { expression, zoom_range, .. } => {
                let possibly_rounded_zoom =
                    if expression.use_integer_zoom() { current_zoom.floor() } else { current_zoom };
                let zoom_range = Range::new(f64::from(zoom_range.min), f64::from(zoom_range.max));
                let t = expression.interpolation_factor(zoom_range, f64::from(possibly_rounded_zoom));
                mln_style::math::fmaxf(0.0, mln_style::math::fminf(1.0, t))
            }
        }
    }
}

impl PaintPropertyBinderBase for EnumPaintPropertyBinder {
    fn set_interleaved(&mut self, buffer: &mut InterleavedVertexBuffer) {
        let (size, vertex_data) = match &mut self.kind {
            PaintPropertyBinderKind::Constant { .. } | PaintPropertyBinderKind::Animated { .. } => return,
            PaintPropertyBinderKind::SourceFunction { vertex_data, .. } => (size_of::<f32>(), vertex_data),
            PaintPropertyBinderKind::CompositeFunction { vertex_data, .. } => (2 * size_of::<f32>(), vertex_data),
        };
        let new_vertex_offset = buffer.extend_vertex_format(size, align_of::<f32>());
        if matches!(vertex_data, InterleavedVertexData::Uninitialized) {
            *vertex_data = InterleavedVertexData::Interleaved { offset: new_vertex_offset };
        }
    }

    fn populate(&mut self, buffer: &mut InterleavedVertexBuffer, cx: &PopulateContext<'_>) {
        let Some(vertex_offset) = self.kind.vertex_offset() else { return };
        let elements = self.binder_vertex_count(buffer);
        let inputs = EvaluationContext::default()
            .with_formatted_section(Some(cx.formatted_section))
            .with_canonical_tile_id(Some(cx.canonical))
            .with_world(Some(cx.world));
        let Self { kind, variants, default_index } = self;
        let resolve =
            |label: &str| variants.iter().position(|v| v == label).map_or(*default_index, |i| i as u32) as f32;
        let (expression, feature_map) = match kind {
            PaintPropertyBinderKind::Constant { .. } | PaintPropertyBinderKind::Animated { .. } => return,
            PaintPropertyBinderKind::SourceFunction { expression, default_value, feature_map, .. } => {
                let evaluated = expression
                    .evaluate(&EvaluationContext { feature: Some(cx.feature), ..inputs }, default_value.clone());
                let val = [resolve(&evaluated)];
                buffer.fill(elements..cx.length, vertex_offset, bytemuck::cast_slice(&val));
                (expression, feature_map)
            }
            PaintPropertyBinderKind::CompositeFunction {
                expression, default_value, zoom_range, feature_map, ..
            } => {
                let at =
                    |zoom: f32| EvaluationContext { zoom: Some(f64::from(zoom)), feature: Some(cx.feature), ..inputs };
                let min = expression.evaluate(&at(zoom_range.min), default_value.clone());
                let max = expression.evaluate(&at(zoom_range.max), default_value.clone());
                let vals = [resolve(&min), resolve(&max)];
                buffer.fill(elements..cx.length, vertex_offset, bytemuck::cast_slice(&vals));
                (expression, feature_map)
            }
        };
        if expression.expression().has(Dependency::FEATURE_STATE) {
            FeatureVertexRanges::record(feature_map, cx, elements);
        }
    }

    fn update_vectors(
        &mut self,
        buffer: &mut InterleavedVertexBuffer,
        states: &crate::layer::bucket::FeatureStates,
        layer: &TileLayer<'_>,
    ) {
        let Some(offset) = self.kind.vertex_offset() else { return };
        self.kind.update(states, layer, |range, min, max| {
            let first = self.resolve(&min);
            if let Some(max) = max {
                buffer.fill(range, offset, bytemuck::cast_slice(&[first, self.resolve(&max)]));
            } else {
                buffer.fill(range, offset, bytemuck::bytes_of(&first));
            }
        });
    }

    fn depends_on_feature_state(&self) -> bool {
        match &self.kind {
            PaintPropertyBinderKind::Constant { .. } | PaintPropertyBinderKind::Animated { .. } => false,
            PaintPropertyBinderKind::SourceFunction { expression, .. }
            | PaintPropertyBinderKind::CompositeFunction { expression, .. } => {
                expression.expression().has(Dependency::FEATURE_STATE)
            }
        }
    }

    fn binder_vertex_count(&self, buffer: &InterleavedVertexBuffer) -> usize {
        if self.kind.vertex_offset().is_some() { buffer.vertex_count } else { 0 }
    }

    fn attribute(&self, buffer: &InterleavedVertexBuffer, _index: usize) -> Option<(AttributeDataType, u32)> {
        if let Some(vertex_offset) = self.kind.vertex_offset() {
            let data_type = match &self.kind {
                PaintPropertyBinderKind::CompositeFunction { .. } => AttributeDataType::Float2,
                _ => AttributeDataType::Float,
            };
            Some((data_type, vertex_offset as u32))
        } else {
            debug_assert_eq!(self.binder_vertex_count(buffer), 0);
            None
        }
    }
}

/// The data of a cross-faded `PaintPropertyBinder` subclass.
#[derive(Clone, Debug, mln_wire::Wire)]
pub(crate) enum CrossFadedPaintPropertyBinderKind<T> {
    Constant {
        constant: Faded<T>,
    },
    Composite {
        expression: PropertyExpression<T>,
        default_value: T,
        zoom_range: Range<f32>,
        vertex_data: InterleavedVertexData,
        /// The number of vertices `populate_vertex_vector` has written. It
        /// lags the buffer's count when a feature's patterns are missing,
        /// so the next feature's pattern also covers those vertices.
        #[wire(skip)]
        populated_count: usize,
    },
}

impl<T> CrossFadedPaintPropertyBinderKind<T> {
    fn vertex_offset(&self) -> Option<usize> {
        match self {
            Self::Constant { .. } => None,
            Self::Composite { vertex_data, .. } => vertex_data.offset(),
        }
    }
}

/// Both cross-fade endpoints read the same atlas rectangle and pixel ratio.
/// Vertex attributes store the rectangle in four shorts. A feature row
/// uses four floats so a texture fetch preserves every coordinate exactly.
#[derive(Clone, Debug, mln_wire::Wire)]
pub struct CrossFadedPaintPropertyBinder<T> {
    pub(crate) kind: CrossFadedPaintPropertyBinderKind<T>,
    rows: bool,
}

/// The size of a pattern vertex: the image's four `u16`s, then its pixel
/// ratio.
const PATTERN_VERTEX_SIZE: usize = PATTERN_PIXEL_RATIO_OFFSET + size_of::<f32>();

/// Where a pattern vertex holds its image's pixel ratio.
const PATTERN_PIXEL_RATIO_OFFSET: usize = 4 * size_of::<u16>();

/// A pattern vertex of `tlbr`, an image's place in its atlas, and its
/// `pixel_ratio`.
fn pattern_vertex(tlbr: [u16; 4], pixel_ratio: f32) -> [u8; PATTERN_VERTEX_SIZE] {
    let mut vertex = [0; PATTERN_VERTEX_SIZE];
    vertex[..PATTERN_PIXEL_RATIO_OFFSET].copy_from_slice(bytemuck::cast_slice(&tlbr));
    vertex[PATTERN_PIXEL_RATIO_OFFSET..].copy_from_slice(&pixel_ratio.to_ne_bytes());
    vertex
}

impl CrossFadedPaintPropertyBinder<Image> {
    /// The binder of `value`, a pattern property evaluated for a tile at
    /// `zoom`.
    #[must_use]
    pub fn create(value: &Evaluated<Image>, zoom: f32) -> Self {
        let kind = match value {
            Evaluated::Transition(t) => return Self::create(&t.to, zoom),
            Evaluated::Constant(constant) => CrossFadedPaintPropertyBinderKind::Constant {
                constant: Faded { from: constant.clone(), to: constant.clone() },
            },
            Evaluated::CrossFaded(constant) => {
                CrossFadedPaintPropertyBinderKind::Constant { constant: constant.clone() }
            }
            Evaluated::PerFeature { expression, default } => CrossFadedPaintPropertyBinderKind::Composite {
                expression: expression.clone(),
                default_value: default.clone(),
                zoom_range: Range::new(zoom, zoom + 1.0),
                vertex_data: InterleavedVertexData::Uninitialized,
                populated_count: 0,
            },
        };
        CrossFadedPaintPropertyBinder { kind, rows: false }
    }

    /// Whether the image expression depends on zoom.
    #[must_use]
    pub fn is_interpolated(&self) -> bool {
        matches!(&self.kind, CrossFadedPaintPropertyBinderKind::Composite { expression, .. } if !expression.is_zoom_constant())
    }

    /// A whole texel for the rectangle followed by one scalar for its pixel ratio.
    pub fn set_row_field(&mut self, buffer: &mut InterleavedVertexBuffer, source_only: bool) {
        let CrossFadedPaintPropertyBinderKind::Composite { vertex_data, .. } = &mut self.kind else {
            return;
        };
        self.rows = true;
        let texel = crate::draw::rows::ROW_ALIGNMENT;
        let offset = buffer.extend_vertex_format(texel + if source_only { 4 } else { 8 }, texel);
        *vertex_data = InterleavedVertexData::Interleaved { offset };
    }

    /// Adds the binder's vertex data to the vertex format; only the composite
    /// binder has any.
    pub(crate) fn set_interleaved_buffer(&mut self, buffer: &mut InterleavedVertexBuffer) {
        let CrossFadedPaintPropertyBinderKind::Composite { vertex_data, .. } = &mut self.kind else {
            return;
        };
        let new_vertex_offset = buffer.extend_vertex_format(PATTERN_VERTEX_SIZE, align_of::<f32>());
        if matches!(vertex_data, InterleavedVertexData::Uninitialized) {
            *vertex_data = InterleavedVertexData::Interleaved { offset: new_vertex_offset };
        }
    }

    pub(crate) fn vertex_count(&self, buffer: &InterleavedVertexBuffer) -> usize {
        if self.kind.vertex_offset().is_some() { buffer.vertex_count } else { 0 }
    }

    pub(crate) fn populate_vertex_vector(
        &mut self,
        buffer: &mut InterleavedVertexBuffer,
        length: usize,
        pattern_positions: &ImagePositions,
        pattern_dependencies: Option<&PatternDependency>,
    ) {
        let CrossFadedPaintPropertyBinderKind::Composite { populated_count, vertex_data, .. } = &mut self.kind else {
            return;
        };
        let InterleavedVertexData::Interleaved { offset: vertex_offset } = vertex_data else {
            return;
        };
        let (rect, ratio) = match pattern_dependencies {
            Some(dependencies) if !dependencies.mid.is_empty() => {
                // Only the middle pattern reaches the GPU, but a feature needs all three.
                let (Some(_), Some(image), Some(_)) = (
                    pattern_positions.get(&dependencies.min),
                    pattern_positions.get(&dependencies.mid),
                    pattern_positions.get(&dependencies.max),
                ) else {
                    return;
                };
                (image.tlbr(), image.pixel_ratio)
            }
            // The default empty pattern has no entry in the atlas.
            _ => ([0; 4], 1.0),
        };
        let range = *populated_count..length;
        if self.rows {
            let [x, y, right, bottom] = rect.map(f32::from);
            buffer.fill(range, *vertex_offset, bytemuck::bytes_of(&[x, y, right, bottom, ratio]));
        } else {
            buffer.fill(range, *vertex_offset, &pattern_vertex(rect, ratio));
        }
        *populated_count = (*populated_count).max(length);
    }

    /// The zoom interpolation factors, always (0, 0) for pattern binders.
    #[must_use]
    #[expect(clippy::unused_self, reason = "the call of every binder, which the others' factors read")]
    pub fn interpolation_factor(&self, _current_zoom: f32) -> (f32, f32) {
        (0.0, 0.0)
    }

    /// Where the property's attribute `index` reads the pattern values in
    /// `shared`, the vertices of `buffer`: the from (0) and to (1)
    /// attributes read the same place in the atlas, and the third its pixel
    /// ratio. `None` without values.
    pub(crate) fn apply_paint_property(&self, index: usize) -> Option<(AttributeDataType, u32)> {
        let vertex_offset = self.kind.vertex_offset()?;
        if self.rows {
            return Some(match index {
                0 | 1 => (AttributeDataType::Float4, vertex_offset as u32),
                _ => (AttributeDataType::Float, (vertex_offset + crate::draw::rows::ROW_ALIGNMENT) as u32),
            });
        }
        Some(match index {
            0 | 1 => (AttributeDataType::UShort4, vertex_offset as u32),
            _ => (AttributeDataType::Float, (vertex_offset + PATTERN_PIXEL_RATIO_OFFSET) as u32),
        })
    }
}

/// Inputs for populating paint property binders for a single feature's vertices.
#[derive(Clone, Copy)]
pub struct PopulateContext<'a> {
    pub feature: &'a dyn GeometryTileFeature,
    pub length: usize,
    pub index: usize,
    pub pattern_positions: &'a ImagePositions,
    pub pattern_dependencies: Option<&'a PatternDependency>,
    pub canonical: &'a CanonicalTileID,
    pub world: &'a WorldMapping,
    pub formatted_section: &'a Value,
}

/// What a layer's set of binders and [`bind_paint_property`] do
/// with either binder enum.
pub trait PaintPropertyBinderBase {
    /// Whether the binder needs only the source feature to populate a row.
    fn repopulates(&self) -> bool {
        true
    }

    /// Places the binder's values in `buffer`'s interleaved vertex.
    fn set_interleaved(&mut self, buffer: &mut InterleavedVertexBuffer);
    /// Writes the values of `cx.feature`, the feature at `cx.index`, into
    /// `buffer` for the vertices up to `cx.length`.
    fn populate(&mut self, buffer: &mut InterleavedVertexBuffer, cx: &PopulateContext<'_>);
    /// Rewrites the vertex data that depends on feature state. The default,
    /// for the constant and cross-faded binders, does nothing.
    fn update_vectors(
        &mut self,
        _buffer: &mut InterleavedVertexBuffer,
        _states: &crate::layer::bucket::FeatureStates,
        _layer: &TileLayer<'_>,
    ) {
    }
    /// True if a feature state change rewrites this binder's vertex data.
    fn depends_on_feature_state(&self) -> bool {
        false
    }
    /// The number of vertices whose values `buffer` holds for the binder.
    fn binder_vertex_count(&self, buffer: &InterleavedVertexBuffer) -> usize;
    /// How the binder's attribute `index`, in the order of the attribute
    /// names `paint_property_binders!` gives it, reads its values in a vertex
    /// of `buffer`: its format and offset; `None` for a constant.
    fn attribute(&self, buffer: &InterleavedVertexBuffer, index: usize) -> Option<(AttributeDataType, u32)>;
}

impl<T: BinderValue> PaintPropertyBinderBase for PaintPropertyBinder<T> {
    fn set_interleaved(&mut self, buffer: &mut InterleavedVertexBuffer) {
        self.set_interleaved_buffer(buffer);
    }
    /// Writes the values of `cx.feature`, the feature at `cx.index`, into
    /// `buffer` for the vertices up to `cx.length`.
    fn populate(&mut self, buffer: &mut InterleavedVertexBuffer, cx: &PopulateContext<'_>) {
        self.populate_vertex_vector(buffer, cx);
    }
    fn update_vectors(
        &mut self,
        buffer: &mut InterleavedVertexBuffer,
        states: &crate::layer::bucket::FeatureStates,
        layer: &TileLayer<'_>,
    ) {
        let Some(offset) = self.kind.vertex_offset() else { return };
        if let PaintPropertyBinderKind::Animated { animation, .. } = &mut self.kind {
            if let Some(map) = &animation.feature_map {
                map.visit(states, layer, |range, context| {
                    Animation::cache(&mut animation.columns, animation.zoom, context, range.start);
                    if let Some(value) = Animation::mix(&animation.columns, range.start) {
                        self.statistics.add(&value);
                        buffer.fill(range, offset, bytemuck::cast_slice(&value.attribute_value()[..T::DIMENSIONS]));
                    }
                });
            }
            return;
        }
        self.kind.update(states, layer, |range, min, max| {
            self.statistics.add(&min);
            if let Some(max) = max {
                self.statistics.add(&max);
                let values = zoom_stop_values(&min, &max);
                buffer.fill(range, offset, bytemuck::cast_slice(&values[..2 * T::DIMENSIONS]));
            } else {
                let values = min.attribute_value();
                buffer.fill(range, offset, bytemuck::cast_slice(&values[..T::DIMENSIONS]));
            }
        });
    }
    fn depends_on_feature_state(&self) -> bool {
        match &self.kind {
            PaintPropertyBinderKind::Animated { animation, .. } => animation.feature_map.is_some(),
            PaintPropertyBinderKind::Constant { .. } => false,
            PaintPropertyBinderKind::SourceFunction { expression, .. }
            | PaintPropertyBinderKind::CompositeFunction { expression, .. } => {
                expression.expression().has(Dependency::FEATURE_STATE)
            }
        }
    }
    fn binder_vertex_count(&self, buffer: &InterleavedVertexBuffer) -> usize {
        self.vertex_count(buffer)
    }
    fn attribute(&self, buffer: &InterleavedVertexBuffer, _index: usize) -> Option<(AttributeDataType, u32)> {
        self.apply_paint_property(buffer)
    }
}

impl PaintPropertyBinderBase for CrossFadedPaintPropertyBinder<Image> {
    fn repopulates(&self) -> bool {
        matches!(self.kind, CrossFadedPaintPropertyBinderKind::Constant { .. })
    }

    fn set_interleaved(&mut self, buffer: &mut InterleavedVertexBuffer) {
        self.set_interleaved_buffer(buffer);
    }
    /// Writes the values of `cx.feature`, the feature at `cx.index`, into
    /// `buffer` for the vertices up to `cx.length`.
    fn populate(&mut self, buffer: &mut InterleavedVertexBuffer, cx: &PopulateContext<'_>) {
        self.populate_vertex_vector(buffer, cx.length, cx.pattern_positions, cx.pattern_dependencies);
    }
    fn binder_vertex_count(&self, buffer: &InterleavedVertexBuffer) -> usize {
        self.vertex_count(buffer)
    }
    fn attribute(&self, _buffer: &InterleavedVertexBuffer, index: usize) -> Option<(AttributeDataType, u32)> {
        self.apply_paint_property(index)
    }
}

/// How a program reads a layer's data-driven paint values ([`PaintBinders`]):
/// the vertices of the values it reads as attributes, and the properties it
/// reads from uniforms instead, which pick its variant
/// ([`Resources::shader_key`](crate::draw::Resources::shader_key)).
#[derive(Clone, Debug, Default)]
pub struct PaintAttributes {
    /// The values' vertices, which a mesh reads beside its own
    /// ([`MeshDesc::vertices`](crate::draw::MeshDesc::vertices), or
    /// `instances` for a draw of instances); `None` where it reads none.
    pub vertices: Option<VertexBinding>,
    /// Additional bounded-stride vertex bindings for keyed map paint properties
    /// selected by a draw.
    pub extra_vertices: Vec<VertexBinding>,
    pub uniforms: Uniforms,
}

impl PaintAttributes {
    /// The underlying paint vertex buffer, if any attribute reads from it.
    #[must_use]
    pub fn buffer(&self) -> Option<&VertexBuffer> {
        self.vertices.as_ref().map(|binding| &binding.buffer)
    }

    /// Every vertex binding carried by these paint attributes.
    pub fn bindings(&self) -> impl Iterator<Item = &VertexBinding> {
        self.vertices.iter().chain(&self.extra_vertices)
    }
}

/// Adds `binder`'s values in `buffer`, the interleaved vertex of the paint
/// values, as the attributes `attributes` to `read`, or records the
/// properties of those names in `uniforms` where the property is constant
/// or has no values.
pub fn bind_paint_property(
    binder: &dyn PaintPropertyBinderBase,
    buffer: &InterleavedVertexBuffer,
    attributes: &[&'static str],
    is_constant: bool,
    read: &mut Vec<VertexAttribute>,
    uniforms: &mut Uniforms,
) {
    if is_constant || binder.binder_vertex_count(buffer) == 0 {
        for &attribute in attributes {
            uniforms.insert(attribute);
        }
    } else {
        read.extend(attributes.iter().enumerate().filter_map(|(index, &name)| {
            let (format, offset) = binder.attribute(buffer, index)?;
            Some(VertexAttribute { name, format, offset })
        }));
    }
}

/// The attributes `read` of `vertices`, the vertices of `buffer`, and
/// `uniforms`: what a layer's set of binders binds.
#[must_use]
pub fn paint_attributes(
    buffer: &InterleavedVertexBuffer,
    vertices: Option<&VertexBuffer>,
    read: Vec<VertexAttribute>,
    uniforms: Uniforms,
) -> PaintAttributes {
    let vertices = vertices.filter(|_| !read.is_empty()).map(|vertices| {
        debug_assert_eq!(vertices.count() / buffer.stride.max(1), buffer.vertex_count);
        VertexBinding::new(vertices, buffer.stride as u32, read)
    });
    PaintAttributes { vertices, extra_vertices: Vec::new(), uniforms }
}

/// Where a tile's binders write their values again: the tile's zoom, id,
/// world square, the layer of its data their features are in, and the
/// features' states.
pub struct RepaintTile<'a> {
    pub zoom: f32,
    pub canonical: &'a CanonicalTileID,
    pub world: &'a WorldMapping,
    pub layer: &'a TileLayer<'a>,
    pub states: Option<&'a crate::layer::bucket::FeatureStates>,
}

/// The source feature of each indexed row, including formatted text overrides.
#[derive(Clone, Debug, Default, mln_wire::Wire)]
pub struct RowFeatures {
    indexes: Vec<u32>,
    sections: Vec<(u32, Value)>,
}

impl RowFeatures {
    pub fn record(&mut self, cx: &PopulateContext<'_>) {
        if !matches!(cx.formatted_section, Value::Null)
            && !matches!(cx.formatted_section, Value::Object(obj) if obj.is_empty())
        {
            self.sections.push((self.indexes.len() as u32, cx.formatted_section.clone()));
        }
        self.indexes.push(cx.index as u32);
    }

    /// Visit the original features in geometry order without rebuilding the index.
    pub fn visit(&self, tile: &RepaintTile<'_>, mut write: impl FnMut(&PopulateContext<'_>)) -> Option<()> {
        let positions = ImagePositions::default();
        let mut sections = self.sections.iter().peekable();
        for (row, &index) in self.indexes.iter().enumerate() {
            let section = sections.next_if(|(at, _)| *at as usize == row).map_or(&Value::Null, |(_, v)| v);
            let feature = tile.layer.feature(index as usize).ok()?;
            write(&PopulateContext {
                feature: &feature,
                length: row + 1,
                index: index as usize,
                pattern_positions: &positions,
                pattern_dependencies: None,
                canonical: tile.canonical,
                world: tile.world,
                formatted_section: section,
            });
        }
        Some(())
    }
}

/// A layer type's binders of its data-driven paint properties, one per
/// property, sharing one [`InterleavedVertexBuffer`]: what
/// `paint_property_binders!` declares.
pub trait PaintBinders: Clone + Send + mln_wire::Wire + 'static {
    /// The evaluated paint values whose data-driven properties the binders
    /// write.
    type Paint: 'static;

    /// The binders of `paint` in a tile at `zoom`.
    fn new(paint: &Self::Paint, zoom: f32) -> Self;

    /// The interleaved values in the order the layout populated them.
    fn vertices_mut(&mut self) -> &mut InterleavedVertexBuffer;

    /// Writes the values of `cx.feature`, the feature at `cx.index` of the tile
    /// `cx.canonical` of the world square of `cx.world`, in its text's formatted
    /// section `cx.formatted_section`, with the images of its patterns
    /// `cx.pattern_dependencies` among `cx.pattern_positions`, into the vertices
    /// up to `cx.length`.
    fn populate(&mut self, cx: &PopulateContext<'_>);

    /// Rewrites the values that read feature state for `states`, the states
    /// of the features of `layer`.
    fn feature_state(&mut self, states: &crate::layer::bucket::FeatureStates, layer: &TileLayer<'_>);

    /// Whether a feature state change rewrites any of the binder's values.
    fn depends_on_feature_state(&self) -> bool;

    /// Whether the bucket must keep the values for later edits.
    fn is_dynamic(&self) -> bool {
        self.depends_on_feature_state()
    }

    /// Advances all active transitions without changing the row layout.
    fn step(&mut self, _paint: &Self::Paint) -> PaintStep {
        PaintStep::Unchanged
    }

    /// Replacement values for existing rows, or `None` when layout owns
    /// resources needed to evaluate them.
    fn repaint(&self, _paint: &Self::Paint, _tile: &RepaintTile<'_>) -> Option<Self> {
        None
    }

    /// Install the new values, retaining the geometry's row index.
    fn replace_rows(&mut self, next: Self) {
        *self = next;
    }

    /// Visits every paint vertex buffer owned by these binders, paired with
    /// whether that stream can change in place.
    fn visit_vertices_mut(&mut self, mut f: impl FnMut(&mut InterleavedVertexBuffer, bool)) {
        let dynamic = self.is_dynamic();
        f(self.vertices_mut(), dynamic);
    }
}

/// A set of binders `P` for each layer of a layout's group, which their
/// bucket holds.
#[derive(Clone, Debug, mln_wire::Wire)]
#[wire(bound = "P: mln_wire::Wire")]
pub struct LayerBinders<P> {
    /// Each layer's id and binders, in the group's order.
    layers: Vec<(String, P)>,
}

impl<P> Default for LayerBinders<P> {
    /// The binders of no layer.
    fn default() -> Self {
        LayerBinders { layers: Vec::new() }
    }
}

impl<P> LayerBinders<P> {
    /// Creates binders from a pre-built list of `(layer_id, binders)` entries.
    #[must_use]
    pub fn from_layers(layers: Vec<(String, P)>) -> Self {
        LayerBinders { layers }
    }

    /// The binders of the layer `id`, if it is one of the group's.
    #[must_use]
    pub fn get(&self, id: &str) -> Option<&P> {
        self.layers.iter().find(|(layer, _)| layer == id).map(|(_, binders)| binders)
    }

    /// Each layer's binders.
    pub fn values(&self) -> impl Iterator<Item = &P> {
        self.layers.iter().map(|(_, binders)| binders)
    }

    /// Each layer's binders, to change.
    pub fn values_mut(&mut self) -> impl Iterator<Item = &mut P> {
        self.layers.iter_mut().map(|(_, binders)| binders)
    }

    /// Each layer's id and binders, to change.
    pub fn iter_mut(&mut self) -> impl Iterator<Item = (&str, &mut P)> {
        self.layers.iter_mut().map(|(id, binders)| (id.as_str(), binders))
    }
}

impl<P: PaintBinders> LayerBinders<P> {
    /// The binders of each of `layers`, the first of each id, of their
    /// paint values at `zoom`.
    pub fn new<T>(layers: &[std::sync::Arc<crate::layer::layer_type::EvaluatedLayer<T>>], zoom: f32) -> Self
    where
        T: mln_style::layer::StyleLayerType<PaintProperties: mln_style::layer::PaintSet<PossiblyEvaluated = P::Paint>>,
    {
        let mut binders: Vec<(String, P)> = Vec::with_capacity(layers.len());
        for layer in layers {
            if !binders.iter().any(|(id, _)| *id == layer.style.id) {
                binders.push((layer.style.id.clone(), P::new(&layer.paint, zoom)));
            }
        }
        LayerBinders { layers: binders }
    }

    /// Writes `cx.feature`'s values into each layer's binders, with each
    /// layer's of `patterns` among `cx.pattern_positions`, as
    /// [`PaintBinders::populate`] does.
    pub fn populate(&mut self, cx: PopulateContext<'_>, patterns: Option<&PatternLayerMap>) {
        for (id, binders) in &mut self.layers {
            let layer_cx = PopulateContext { pattern_dependencies: patterns.and_then(|p| p.get(id)), ..cx };
            binders.populate(&layer_cx);
        }
    }
}

/// Declares the binders of one layer type's data-driven paint properties: a
/// struct with one binder per property, each with the names of the attributes
/// a program reads its values from (fields in the interleaved vertex order),
/// and the shared `InterleavedVertexBuffer`, and its [`PaintBinders`].
/// Use `[rows]` for numeric and color fields indexed by feature. A layer
/// with no composite expression then stores just one stop per field.
/// Use `[fixed_rows]` when the entire layout fits in a single texel.
#[macro_export]
macro_rules! paint_property_binders {
    (@value $paint:ident, $field:ident) => { &$paint.$field };
    (@value $paint:ident, $field:ident = $getter:ident($index:literal)) => { $paint.$getter($index) };
    (@layout $result:ident, $properties:ident, [$($field:ident),+]) => {
        $($crate::layer::binders::PaintPropertyBinderBase::set_interleaved(
            &mut $result.$field, &mut $result.interleaved_vertex_buffer);)+
    };
    (@layout $result:ident, $properties:ident, [$($field:ident),+], rows) => {
        let source_only = $result.source_rows();
        $($result.$field.set_row_field(&mut $result.interleaved_vertex_buffer, source_only);)+
        $result.interleaved_vertex_buffer.extend_vertex_format(0, $crate::draw::rows::ROW_ALIGNMENT);
    };
    (@layout $result:ident, $properties:ident, [$($field:ident),+], fixed_rows) => {
        if false $(|| !$properties.$field.is_constant())+ {
            $($result.$field.set_fixed_row_field(&mut $result.interleaved_vertex_buffer);)+
            $result.interleaved_vertex_buffer.extend_vertex_format(0, $crate::draw::rows::ROW_ALIGNMENT);
        }
    };
    (@methods $props:path, [$($field:ident $(= $getter:ident($index:literal))?),+], fixed_rows) => {};
    (@methods $props:path, [$($field:ident $(= $getter:ident($index:literal))?),+]) => {};
    (@methods $props:path, [$($field:ident $(= $getter:ident($index:literal))?),+], rows) => {
        pub(crate) fn source_rows(&self) -> bool {
            $(!self.$field.is_interpolated()) && +
        }

        pub(crate) fn source_rows_for(paint: &$props) -> bool {
            $( (($crate::paint_property_binders!(@value paint, $field $(= $getter($index))?)).transition_progress().is_some() || ($crate::paint_property_binders!(@value paint, $field $(= $getter($index))?)).expression().is_none_or(|expression| expression.is_zoom_constant())) ) && +
        }
    };
    (
        $([$format:ident])?
        $(#[$meta:meta])*
        pub struct $name:ident for $props:path {
            $($field:ident $(= $getter:ident($index:literal))?: $binder:ty => [$($attribute:expr),+]),+ $(,)?
        }
    ) => {
        $(#[$meta])*
        #[derive(Clone, Debug, $crate::__private::mln_wire::Wire)]
        #[wire(crate = $crate::__private::mln_wire)]
        pub(crate) struct $name {
            features: $crate::layer::binders::RowFeatures,
            pub interleaved_vertex_buffer: $crate::layer::binders::InterleavedVertexBuffer,
            $(pub $field: $binder,)+
        }

        impl $crate::layer::binders::PaintBinders for $name {
            type Paint = $props;

            fn new(properties: &$props, z: f32) -> Self {
                let mut result = $name {
                    features: Default::default(),
                    interleaved_vertex_buffer: Default::default(),
                    $($field: <$binder>::create($crate::paint_property_binders!(@value properties, $field $(= $getter($index))?), z),)+
                };
                $crate::paint_property_binders!(@layout result, properties, [$($field),+] $(, $format)?);
                result
            }

            fn is_dynamic(&self) -> bool {
                false $(|| $crate::layer::binders::PaintTransition::is_dynamic(&self.$field))+
            }

            fn step(&mut self, paint: &$props) -> $crate::layer::binders::PaintStep {
                let mut step = $crate::layer::binders::PaintStep::Unchanged;
                $(step = step.max($crate::layer::binders::PaintTransition::step(
                    &mut self.$field, $crate::paint_property_binders!(@value paint, $field $(= $getter($index))?), &mut self.interleaved_vertex_buffer));)+
                step
            }

            fn repaint(&self, paint: &$props, tile: &$crate::layer::binders::RepaintTile<'_>) -> Option<Self> {
                use $crate::layer::binders::PaintPropertyBinderBase as _;
                let mut next = Self::new(paint, tile.zoom);
                if self.interleaved_vertex_buffer.stride == 0 && next.interleaved_vertex_buffer.stride != 0
                    && self.interleaved_vertex_buffer.vertex_count == 0 {
                    return None;
                }
                if false $(|| !next.$field.repopulates())+ { return None; }
                self.features.visit(tile, |cx| next.write_row(cx))?;
                if let Some(states) = tile.states && next.depends_on_feature_state() {
                    next.feature_state(states, tile.layer);
                }
                Some(next)
            }

            fn replace_rows(&mut self, mut next: Self) {
                next.features = std::mem::take(&mut self.features);
                *self = next;
            }

            fn vertices_mut(&mut self) -> &mut $crate::layer::binders::InterleavedVertexBuffer {
                &mut self.interleaved_vertex_buffer
            }

            fn populate(&mut self, cx: &$crate::layer::binders::PopulateContext<'_>) {
                self.features.record(cx);
                self.write_row(cx);
            }

            fn feature_state(
                &mut self,
                states: &$crate::layer::bucket::FeatureStates,
                layer: &$crate::tile::TileLayer<'_>,
            ) {
                // Values that moved to the render thread don't depend on
                // feature state (`depends_on_feature_state`).
                if self.interleaved_vertex_buffer.shared_vertex_vector.is_moved() {
                    return;
                }
                $($crate::layer::binders::PaintPropertyBinderBase::update_vectors(
                    &mut self.$field, &mut self.interleaved_vertex_buffer, states, layer);)+
            }

            fn depends_on_feature_state(&self) -> bool {
                false $(|| $crate::layer::binders::PaintPropertyBinderBase::depends_on_feature_state(
                    &self.$field))+
            }
        }

        impl $name {
            fn write_row(&mut self, cx: &$crate::layer::binders::PopulateContext<'_>) {
                let buffer = &mut self.interleaved_vertex_buffer;
                let added = (cx.length - buffer.vertex_count) * buffer.stride;
                let data = buffer.shared_vertex_vector.get_mut();
                data.resize(data.len() + added, 0);

                $($crate::layer::binders::PaintPropertyBinderBase::populate(
                    &mut self.$field,
                    &mut self.interleaved_vertex_buffer,
                    cx,
                );)+

                let buffer = &mut self.interleaved_vertex_buffer;
                buffer.vertex_count += cx.length - buffer.vertex_count;
                // The render thread copies the vector when it builds draws.
            }

            $crate::paint_property_binders!(@methods $props, [$($field $(= $getter($index))?),+] $(, $format)?);

            /// The properties of `evaluated` that a program reads from
            /// uniforms where every data-driven one has values per vertex,
            /// as [`paint`](Self::paint) finds them of a bucket with
            /// features: the constant ones. What a layer's shaders read,
            /// as far as its values tell before it has tiles.
            pub(crate) fn uniforms(evaluated: &$props) -> $crate::draw::Uniforms {
                let mut uniforms = $crate::draw::Uniforms::default();
                $(if ($crate::paint_property_binders!(@value evaluated, $field $(= $getter($index))?)).is_constant() {
                    $(uniforms.insert($attribute);)+
                })+
                uniforms
            }

            /// A tile can still have constant binders while its layer's paint
            /// changes. Check for populated rows without building attribute
            /// descriptions for values that the shader fetches by index.
            pub(crate) fn row_uniforms(&self, evaluated: &$props) -> $crate::draw::Uniforms {
                let mut uniforms = $crate::draw::Uniforms::default();
                $(if ($crate::paint_property_binders!(@value evaluated, $field $(= $getter($index))?)).is_constant()
                    || $crate::layer::binders::PaintPropertyBinderBase::binder_vertex_count(
                        &self.$field, &self.interleaved_vertex_buffer,
                    ) == 0
                {
                    $(uniforms.insert($attribute);)+
                })+
                uniforms
            }

            /// How a program reads the values of `evaluated`'s data-driven
            /// properties in `vertices`, the vertices of the paint values,
            /// and which of the properties it reads from uniforms.
            pub(crate) fn paint(
                &self,
                evaluated: &$props,
                vertices: Option<&$crate::draw::VertexBuffer>,
            ) -> $crate::layer::binders::PaintAttributes {
                let mut read = Vec::new();
                let mut uniforms = $crate::draw::Uniforms::default();
                $($crate::layer::binders::bind_paint_property(
                    &self.$field,
                    &self.interleaved_vertex_buffer,
                    &[$($attribute),+],
                    ($crate::paint_property_binders!(@value evaluated, $field $(= $getter($index))?)).is_constant(),
                    &mut read,
                    &mut uniforms,
                );)+
                $crate::layer::binders::paint_attributes(&self.interleaved_vertex_buffer, vertices, read, uniforms)
            }

            /// Uploads or reuses the paint vertex buffer for `geometry` and
            /// returns its bound [`PaintAttributes`].
            pub(crate) fn bind_paint(
                &self,
                res: &mut $crate::draw::Resources<'_>,
                geometry: &$crate::layer::BucketGeometry,
                evaluated: &$props,
            ) -> $crate::layer::binders::PaintAttributes {
                let paint = $crate::layer::paint_vertices(
                    res,
                    geometry,
                    &self.interleaved_vertex_buffer,
                    $crate::layer::binders::PaintBinders::depends_on_feature_state(self),
                );
                self.paint(evaluated, paint.as_ref())
            }
        }
    };
}

/// The images of a feature's pattern at the zooms its cross-fade reads: a
/// pattern property's dependency, which its binder takes the positions of.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PatternDependency {
    pub min: String,
    pub mid: String,
    pub max: String,
}

/// Each layer's [`PatternDependency`] of a feature, by layer id.
pub type PatternLayerMap = HashMap<String, PatternDependency>;
