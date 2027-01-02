// The binders of a layer's data-driven paint properties, which write each
// feature's values into the vertices its draws read: `PaintBinder` for a
// constant, source or composite function, and `CrossFadedImageBinder` for the
// cross-faded (pattern) ones. `paint_property_binders!` declares a layer type's
// set of them.
//
// The binders write into the bucket's `InterleavedVertexBuffer`, which is
// passed in, in the vertices' in-memory layout (native-endian floats and
// u16s), so the buffer is the GPU vertex data as it uploads.

use mln_gfx::gfx_types::AttributeDataType;
use mln_style::color::Color;
use mln_style::crs::WorldMapping;
use mln_style::expression::{Dependency, EvaluationContext, Value};
use mln_style::feature::GeometryTileFeature;
use mln_style::hash::HashMap;
use mln_style::interpolate::Interpolate;
use mln_style::property::{DataDriven, EnumSpec, EvalProp, EvaluatedProperties, Scalar, StyleExpr};
use mln_style::range::Range;
use mln_style::tile_id::CanonicalTileID;
use mln_style::types::Rotation;

use crate::draw::vertex::{VertexAttribute, VertexBinding};
use crate::draw::vertex_attribute::Uniforms;
use crate::draw::vertices::VertexBuffer;
use crate::layer::EvaluatedLayer;
use crate::layer::bucket_geometry::GeometryVec;
use crate::layer::paint_property_statistics::PaintPropertyStatistics;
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
    /// Writes `value` at `offset` in each of the vertices `indexes`. Inlined so
    /// that a value whose size the caller knows is written in place.
    #[inline]
    pub fn fill(&mut self, indexes: std::ops::Range<usize>, offset: usize, value: &[u8]) {
        // Taking the vertices copies a worker's buffer into wasm memory.
        if indexes.is_empty() || self.stride == 0 {
            return;
        }
        let Some(end) = offset.checked_add(value.len()) else { return };
        let data = self.shared_vertex_vector.get_mut();
        for vertex in data.chunks_exact_mut(self.stride).skip(indexes.start).take(indexes.len()) {
            if let Some(dst) = vertex.get_mut(offset..end) {
                dst.copy_from_slice(value);
            }
        }
    }

    /// Writes the fields of the new records up to `length`. A layer with
    /// only uniforms still counts its rows for a later repaint.
    #[inline]
    pub fn populate(&mut self, length: usize, write: impl FnOnce(&mut Self)) {
        if length.saturating_sub(self.vertex_count) == 0 {
            return;
        }
        if self.stride != 0 {
            let Some(len) = length.checked_mul(self.stride) else { return };
            if isize::try_from(len).is_err() {
                return;
            }
            self.shared_vertex_vector.get_mut().resize(len, 0);
            write(self);
        }
        self.vertex_count = length;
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

/// The type of a data-driven paint property's values, which decides its vertex
/// attribute.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BinderFormat {
    Float,
    Color,
    Vec2,
    Rotation,
    Bool,
    Enum,
}

impl BinderFormat {
    /// The number of floats the attribute has of one value.
    const fn dimensions(self) -> usize {
        match self {
            Self::Color | Self::Vec2 => 2,
            Self::Float | Self::Rotation | Self::Bool | Self::Enum => 1,
        }
    }

    /// The attribute's type: of one value, or of two that the shader
    /// interpolates between.
    const fn data_type(self, interpolated: bool) -> AttributeDataType {
        match (self.dimensions(), interpolated) {
            (1, false) => AttributeDataType::Float,
            (1, true) | (_, false) => AttributeDataType::Float2,
            (_, true) => AttributeDataType::Float4,
        }
    }
}

/// A value of a data-driven paint property.
#[derive(Clone, Copy, Debug, PartialEq, mln_wire::Wire)]
enum BinderScalar {
    Float(f32),
    Color(Color),
    Vec2([f32; 2]),
    Rotation(Rotation),
    Bool(bool),
    /// The index of an enum's variant.
    Enum(u16),
}

impl BinderScalar {
    /// `scalar`, if it is of a type that binds.
    fn new(scalar: &Scalar) -> Option<Self> {
        Some(match *scalar {
            Scalar::Float(value) => Self::Float(value),
            Scalar::Color(value) => Self::Color(value),
            Scalar::Vec2(value) => Self::Vec2(value),
            Scalar::Rotation(value) => Self::Rotation(value),
            Scalar::Bool(value) => Self::Bool(value),
            Scalar::Enum(value) => Self::Enum(value),
            _ => return None,
        })
    }

    const fn format(self) -> BinderFormat {
        match self {
            Self::Float(_) => BinderFormat::Float,
            Self::Color(_) => BinderFormat::Color,
            Self::Vec2(_) => BinderFormat::Vec2,
            Self::Rotation(_) => BinderFormat::Rotation,
            Self::Bool(_) => BinderFormat::Bool,
            Self::Enum(_) => BinderFormat::Enum,
        }
    }
}

/// Packs two values into a `u16`: `a as u16 * 256 + b as u16`, computed as an
/// `i32` and truncated.
fn pack_uint8_pair(a: f32, b: f32) -> u16 {
    (i32::from(a as u16) * 256 + i32::from(b as u16)) as u16
}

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
fn color_attribute(color: Color) -> [f32; 2] {
    if color == Color::NONE {
        return [-1.0; 2];
    }
    let [r, g, b, a] = color.to_premultiplied();
    [f32::from(pack_uint8_pair(255.0 * r, 255.0 * g)), f32::from(pack_uint8_pair(255.0 * b, 255.0 * a))]
}

/// The angle of `b`, in degrees, at most half a turn from `a`'s, for a shader
/// to interpolate between the two the shorter way around.
fn nearest_turn(a: f32, b: f32) -> f32 {
    let diff = b - a;
    if diff > 180.0 {
        b - 360.0
    } else if diff < -180.0 {
        b + 360.0
    } else {
        b
    }
}

/// An expression that differs by feature, and where its values go in a vertex.
struct Function<'a> {
    expression: &'a StyleExpr,
    /// The value of a feature that the expression gives none.
    default: &'a BinderScalar,
    enum_spec: Option<&'a EnumSpec>,
    /// The zoom stops that the shader interpolates between; `None` for an
    /// expression that doesn't read the zoom.
    zooms: Option<Range<f32>>,
    offset: usize,
}

impl Function<'_> {
    /// Writes the values of the feature of `context`, whose zoom it changes,
    /// into its `vertices`. The default's type picks once how the values of
    /// both stops are evaluated and written.
    #[inline]
    fn write(
        &self,
        context: &mut EvaluationContext<'_>,
        vertices: std::ops::Range<usize>,
        buffer: &mut InterleavedVertexBuffer,
        statistics: &mut PaintPropertyStatistics,
    ) {
        let Self { expression, default, enum_spec, .. } = *self;
        match *default {
            BinderScalar::Float(default) => {
                let ([min], max) =
                    self.fill(context, vertices, buffer, |cx| [expression.try_evaluate(cx).unwrap_or(default)]);
                statistics.add(min);
                if let Some([max]) = max {
                    statistics.add(max);
                }
            }
            BinderScalar::Color(default) => {
                self.fill(context, vertices, buffer, |cx| {
                    expression.try_evaluate(cx).map_or_else(|| color_attribute(default), color_attribute)
                });
            }
            BinderScalar::Vec2(default) => {
                self.fill(context, vertices, buffer, |cx| expression.try_evaluate(cx).unwrap_or(default));
            }
            BinderScalar::Rotation(default) => {
                self.fill_stops(
                    context,
                    vertices,
                    buffer,
                    |cx| [expression.try_evaluate(cx).unwrap_or(default).angle() as f32],
                    |[min], [max]| [nearest_turn(min, max)],
                );
            }
            BinderScalar::Bool(default) => {
                self.fill(context, vertices, buffer, |cx| [f32::from(expression.try_evaluate(cx).unwrap_or(default))]);
            }
            BinderScalar::Enum(default) => {
                self.fill(context, vertices, buffer, |cx| {
                    let index = enum_spec.and_then(|variants| expression.try_evaluate_enum(variants, cx));
                    [f32::from(index.unwrap_or(default))]
                });
            }
        }
    }

    /// [`fill_stops`](Self::fill_stops) of a type whose stops are independent.
    #[inline]
    fn fill<const DIMENSIONS: usize>(
        &self,
        context: &mut EvaluationContext<'_>,
        vertices: std::ops::Range<usize>,
        buffer: &mut InterleavedVertexBuffer,
        attribute: impl Fn(&EvaluationContext<'_>) -> [f32; DIMENSIONS],
    ) -> ([f32; DIMENSIONS], Option<[f32; DIMENSIONS]>) {
        self.fill_stops(context, vertices, buffer, attribute, |_, max| max)
    }

    /// Writes into `vertices` the `attribute` at the first zoom stop, or the
    /// only one, and at the second, as `second` makes it of both. Returns what
    /// it wrote.
    fn fill_stops<const DIMENSIONS: usize>(
        &self,
        context: &mut EvaluationContext<'_>,
        vertices: std::ops::Range<usize>,
        buffer: &mut InterleavedVertexBuffer,
        attribute: impl Fn(&EvaluationContext<'_>) -> [f32; DIMENSIONS],
        second: impl Fn([f32; DIMENSIONS], [f32; DIMENSIONS]) -> [f32; DIMENSIONS],
    ) -> ([f32; DIMENSIONS], Option<[f32; DIMENSIONS]>) {
        let Some(zooms) = self.zooms else {
            let value = attribute(context);
            buffer.fill(vertices, self.offset, bytemuck::cast_slice(&value));
            return (value, None);
        };
        context.zoom = Some(f64::from(zooms.min));
        let min = attribute(context);
        context.zoom = Some(f64::from(zooms.max));
        let max = second(min, attribute(context));
        buffer.fill(vertices, self.offset, bytemuck::cast_slice([min, max].as_flattened()));
        (min, Some(max))
    }
}

/// The active endpoints of one field, in order from oldest to newest.
/// Interrupting a transition adds one more column until the earlier one
/// finishes. Store typed values so color interpolation happens before packing.
#[derive(Clone, Debug, mln_wire::Wire)]
struct Animation {
    columns: Vec<Column>,
    zoom: f64,
    feature_map: Option<Box<FeatureVertexRanges>>,
}

#[derive(Clone, Debug, mln_wire::Wire)]
struct Column {
    endpoint: EvalProp,
    progress: f32,
    values: ColumnValues,
}

/// The values of a column: one for each row, or a constant endpoint's only one.
#[derive(Clone, Debug, mln_wire::Wire)]
enum ColumnValues {
    Float(Vec<f32>),
    Color(Vec<Color>),
}

impl Column {
    fn new(endpoint: &EvalProp, progress: f32) -> Option<Self> {
        let values = match endpoint.uniform_scalar()? {
            Scalar::Float(value) => ColumnValues::Float(if endpoint.is_constant() { vec![*value] } else { Vec::new() }),
            Scalar::Color(value) => ColumnValues::Color(if endpoint.is_constant() { vec![*value] } else { Vec::new() }),
            _ => return None,
        };
        Some(Self { endpoint: endpoint.clone(), progress, values })
    }

    /// Evaluates the endpoint once for all rows of the feature.
    fn cache(&mut self, context: &EvaluationContext<'_>, rows: std::ops::Range<usize>) {
        fn set<T: Copy>(values: &mut Vec<T>, rows: std::ops::Range<usize>, value: T) {
            // Layout appends rows. A state change replaces an existing range.
            if rows.start == values.len() {
                if rows.len() == 1 {
                    values.push(value);
                } else if !rows.is_empty() && values.try_reserve(rows.len()).is_ok() {
                    values.resize(rows.end, value);
                }
            } else if let Some(slice) = values.get_mut(rows) {
                slice.fill(value);
            }
        }
        if !matches!(self.endpoint, EvalProp::PerFeature { .. }) {
            return;
        }
        match &mut self.values {
            ColumnValues::Float(values) => {
                set(values, rows, DataDriven::new(&self.endpoint).evaluate_endpoint(context));
            }
            ColumnValues::Color(values) => {
                set(values, rows, DataDriven::new(&self.endpoint).evaluate_endpoint(context));
            }
        }
    }
}

impl Animation {
    fn new(value: &EvalProp, zoom: f64) -> Option<Self> {
        let mut columns = Vec::new();
        let mut current = value;
        while let EvalProp::Transition(t) = current {
            columns.push(Column::new(&t.to, t.progress)?);
            current = &t.from;
        }
        columns.push(Column::new(current, 0.0)?);
        columns.reverse();
        Some(Self { columns, zoom, feature_map: None })
    }

    /// The type of every column's values.
    fn format(&self) -> BinderFormat {
        match self.columns.first().map(|column| &column.values) {
            Some(ColumnValues::Color(_)) => BinderFormat::Color,
            Some(ColumnValues::Float(_)) | None => BinderFormat::Float,
        }
    }

    fn depends_on_feature_state(&self) -> bool {
        self.columns.iter().any(|column| column.endpoint.dependencies().intersects(Dependency::FEATURE_STATE))
    }

    /// Progress is the only input that normally changes between frames.
    /// A zoom-dependent expression or a newly settled endpoint can require
    /// a fresh evaluation of the features instead.
    fn advance(&mut self, value: &EvalProp) -> bool {
        let EvalProp::Transition(t) = value else {
            return false;
        };
        if t.zoom != self.zoom && value.dependencies().intersects(Dependency::ZOOM) {
            return false;
        }
        let mut current = value;
        for (i, col) in self.columns.iter_mut().enumerate().rev() {
            match current {
                EvalProp::Transition(t) if t.to == col.endpoint => {
                    col.progress = t.progress;
                    current = &t.from;
                }
                _ => return i == 0 && current == &col.endpoint,
            }
        }
        false
    }

    fn cache(columns: &mut [Column], context: &EvaluationContext<'_>, rows: std::ops::Range<usize>) {
        for column in columns {
            column.cache(context, rows.clone());
        }
    }

    /// Writes each row's interpolated value at `offset`.
    fn write(
        columns: &[Column],
        rows: std::ops::Range<usize>,
        offset: usize,
        buffer: &mut InterleavedVertexBuffer,
        statistics: &mut PaintPropertyStatistics,
    ) {
        /// Calls `write` with each of `rows` and its value, mixed from its
        /// `cell` of each column.
        fn mix<T: Interpolate>(
            columns: &[Column],
            rows: std::ops::Range<usize>,
            cell: impl Fn(&ColumnValues, usize) -> Option<T>,
            mut write: impl FnMut(usize, T),
        ) {
            let Some((first, rest)) = columns.split_first() else { return };
            let cell = |column: &Column, row| cell(&column.values, if column.endpoint.is_constant() { 0 } else { row });
            let shown = |row| {
                let mut value = cell(first, row)?;
                for column in rest {
                    value = value.interpolate(&cell(column, row)?, f64::from(column.progress));
                }
                Some(value)
            };
            for row in rows {
                if let Some(value) = shown(row) {
                    write(row, value);
                }
            }
        }
        macro_rules! cell {
            ($format:ident) => {
                |values, row| match values {
                    ColumnValues::$format(values) => values.get(row).copied(),
                    _ => None,
                }
            };
        }

        let Some(newest) = columns.last() else { return };
        let mut fill = |row: usize, values: &[f32]| {
            buffer.fill(row..row.saturating_add(1), offset, bytemuck::cast_slice(values));
        };
        match &newest.values {
            ColumnValues::Float(_) => mix(columns, rows, cell!(Float), |row, value| {
                statistics.add(value);
                fill(row, &[value]);
            }),
            ColumnValues::Color(_) => mix(columns, rows, cell!(Color), |row, value| fill(row, &color_attribute(value))),
        }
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

/// How a [`PaintBinder`] gets each vertex its value. A function keeps its
/// property's expression, which it evaluates for each feature.
#[derive(Clone, Debug, mln_wire::Wire)]
enum PaintBinderKind {
    Constant(BinderScalar),
    /// An expression that doesn't read the zoom.
    Source {
        expression: StyleExpr,
        default: BinderScalar,
        /// The variants of an enum, which its expression names. Boxed, as few
        /// binders have them.
        enum_spec: Option<Box<EnumSpec>>,
        feature_map: Option<Box<FeatureVertexRanges>>,
        vertex_data: InterleavedVertexData,
    },
    /// An expression whose values at the two ends of `zoom_range` the shader
    /// interpolates between.
    Composite {
        expression: StyleExpr,
        default: BinderScalar,
        enum_spec: Option<Box<EnumSpec>>,
        zoom_range: Range<f32>,
        feature_map: Option<Box<FeatureVertexRanges>>,
        vertex_data: InterleavedVertexData,
    },
    Animated {
        animation: Box<Animation>,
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

impl PaintBinderKind {
    fn format(&self) -> BinderFormat {
        match self {
            Self::Constant(value) | Self::Source { default: value, .. } | Self::Composite { default: value, .. } => {
                value.format()
            }
            Self::Animated { animation, .. } => animation.format(),
        }
    }

    fn vertex_data_mut(&mut self) -> Option<&mut InterleavedVertexData> {
        match self {
            Self::Constant(_) => None,
            Self::Source { vertex_data, .. }
            | Self::Composite { vertex_data, .. }
            | Self::Animated { vertex_data, .. } => Some(vertex_data),
        }
    }

    fn vertex_offset(&self) -> Option<usize> {
        match self {
            Self::Constant(_) => None,
            Self::Source { vertex_data, .. }
            | Self::Composite { vertex_data, .. }
            | Self::Animated { vertex_data, .. } => vertex_data.offset(),
        }
    }

    /// A source or composite function, once its values are placed, and the
    /// vertices of its features.
    #[inline]
    fn function(&mut self) -> Option<(Function<'_>, &mut Option<Box<FeatureVertexRanges>>)> {
        let (expression, default, enum_spec, zooms, feature_map, vertex_data) = match self {
            Self::Constant(_) | Self::Animated { .. } => return None,
            Self::Source { expression, default, enum_spec, feature_map, vertex_data } => {
                (expression, default, enum_spec, None, feature_map, vertex_data)
            }
            Self::Composite { expression, default, enum_spec, zoom_range, feature_map, vertex_data } => {
                (expression, default, enum_spec, Some(*zoom_range), feature_map, vertex_data)
            }
        };
        let offset = vertex_data.offset()?;
        Some((Function { expression, default, enum_spec: enum_spec.as_deref(), zooms, offset }, feature_map))
    }
}

impl FeatureVertexRanges {
    fn visit(
        &self,
        states: &crate::layer::bucket::FeatureStates,
        layer: &TileLayer<'_>,
        f: &mut dyn FnMut(std::ops::Range<usize>, &mut EvaluationContext<'_>),
    ) {
        for (id, state) in states {
            let Some(positions) = self.ranges.get(id) else { continue };
            for pos in positions {
                let Ok(feature) = layer.feature(pos.feature_index) else { continue };
                let mut inputs = EvaluationContext::from_feature(Some(&feature))
                    .with_feature_state(Some(state))
                    .with_formatted_section(pos.section.as_deref())
                    .with_canonical_tile_id(Some(&self.canonical))
                    .with_world(Some(&self.world));
                f(pos.start..pos.end, &mut inputs);
            }
        }
    }
}

/// The binder of a data-driven paint property of a single attribute: its
/// constant, or each feature's value, or each feature's values at the two
/// zooms its expression interpolates between, in the bucket's interleaved
/// vertices, with their statistics.
#[derive(Clone, Debug, mln_wire::Wire)]
pub struct PaintBinder {
    kind: PaintBinderKind,
    pub statistics: PaintPropertyStatistics,
}

/// How a row field responds to the animation clock. Patterns and dash
/// arrays have no intermediate values to write.
pub trait PaintTransition: PaintPropertyBinderBase {
    /// Whether time or feature state can change this field in place.
    fn is_dynamic(&self) -> bool {
        self.depends_on_feature_state()
    }

    /// Advances an active field in its existing row layout to `value`, the
    /// property's evaluation for the frame.
    fn step(&mut self, _value: &EvalProp, _buffer: &mut InterleavedVertexBuffer) -> PaintStep {
        PaintStep::Unchanged
    }
}

impl PaintTransition for CrossFadedImageBinder {}

impl PaintTransition for PaintBinder {
    fn is_dynamic(&self) -> bool {
        matches!(self.kind, PaintBinderKind::Animated { .. }) || self.depends_on_feature_state()
    }

    fn step(&mut self, value: &EvalProp, buffer: &mut InterleavedVertexBuffer) -> PaintStep {
        let PaintBinderKind::Animated { animation, vertex_data } = &mut self.kind else {
            return if matches!(value, EvalProp::Transition(_)) { PaintStep::Rebuild } else { PaintStep::Unchanged };
        };
        let Some(offset) = vertex_data.offset() else {
            return PaintStep::Rebuild;
        };
        if !animation.advance(value) {
            return PaintStep::Rebuild;
        }
        self.statistics = PaintPropertyStatistics::default();
        Animation::write(&animation.columns, 0..buffer.vertex_count, offset, buffer, &mut self.statistics);
        PaintStep::Updated
    }
}

impl PaintBinder {
    /// The binder of `value`, a property of a type that binds, evaluated for a
    /// tile at `zoom`. Unsupported types and enums, which require a schema,
    /// fall back to a constant float of 0.0.
    #[must_use]
    pub fn create(value: &EvalProp, zoom: f32) -> Self {
        Self::try_create(value, None, zoom)
            .unwrap_or_else(|| Self::new(PaintBinderKind::Constant(BinderScalar::Float(0.0))))
    }

    /// The binder of `value`, a property evaluated for a tile at `zoom`, whose
    /// variants are `enum_spec` if it is an enum. `None` for a type that
    /// doesn't bind, or an enum without variants.
    pub(crate) fn try_create(value: &EvalProp, enum_spec: Option<&EnumSpec>, zoom: f32) -> Option<Self> {
        let uniform = BinderScalar::new(value.uniform_scalar()?)?;
        let format = uniform.format();
        let enum_spec = if format == BinderFormat::Enum { Some(Box::new(enum_spec?.clone())) } else { None };
        let vertex_data = InterleavedVertexData::Uninitialized;
        let kind = match value {
            EvalProp::Transition(t) => {
                PaintBinderKind::Animated { animation: Box::new(Animation::new(value, t.zoom)?), vertex_data }
            }
            EvalProp::PerFeature { expression, .. } if expression.is_zoom_constant() => PaintBinderKind::Source {
                expression: StyleExpr::clone(expression),
                default: uniform,
                enum_spec,
                feature_map: None,
                vertex_data,
            },
            EvalProp::PerFeature { expression, .. } => PaintBinderKind::Composite {
                expression: StyleExpr::clone(expression),
                default: uniform,
                enum_spec,
                zoom_range: Range::new(zoom, zoom + 1.0),
                feature_map: None,
                vertex_data,
            },
            _ => PaintBinderKind::Constant(uniform),
        };
        Some(Self::new(kind))
    }

    fn new(kind: PaintBinderKind) -> Self {
        Self { kind, statistics: PaintPropertyStatistics::default() }
    }

    /// Places a property in a feature row. A source-only row omits the
    /// unused second zoom stop of every field.
    ///
    /// A source function writes only its first value and its attribute reads
    /// only that, but any other row keeps room for both zoom stops: the shaders
    /// that pull paint values from the vertices by offset (fill outlines,
    /// fill-extrusion walls) read two values of every property and mix them by
    /// the property's interpolation factor, which is 0 for a source function,
    /// so the unused floats must be there and finite. No such shader reads an
    /// enum, which has no room for a second value it doesn't use.
    pub fn set_row_field(&mut self, buffer: &mut InterleavedVertexBuffer, source_only: bool) {
        let format = self.kind.format();
        let one_stop = !self.is_interpolated() && (source_only || format == BinderFormat::Enum);
        let Some(vertex_data) = self.kind.vertex_data_mut() else { return };
        let stops = if one_stop { 1 } else { 2 };
        let size = stops * format.dimensions() * size_of::<f32>();
        let offset = buffer.extend_vertex_format(size, align_of::<f32>());
        if *vertex_data == InterleavedVertexData::Uninitialized {
            *vertex_data = InterleavedVertexData::Interleaved { offset };
        }
    }

    /// Reserves both stops even for uniform fields so a shader can read a
    /// whole row at fixed offsets without per-draw layout information.
    pub fn set_fixed_row_field(&mut self, buffer: &mut InterleavedVertexBuffer) {
        if matches!(self.kind, PaintBinderKind::Constant(_)) {
            buffer.extend_vertex_format(2 * self.kind.format().dimensions() * size_of::<f32>(), align_of::<f32>());
        } else {
            self.set_row_field(buffer, false);
        }
    }

    /// Evaluates a function for a feature and writes its vertices. Out of line,
    /// as [`populate`](PaintPropertyBinderBase::populate) is in line.
    #[inline(never)]
    fn populate_function(&mut self, buffer: &mut InterleavedVertexBuffer, cx: &PopulateContext<'_>) {
        let start = buffer.vertex_count;
        let Some((function, feature_map)) = self.kind.function() else { return };
        function.write(&mut cx.evaluation(), start..cx.length, buffer, &mut self.statistics);
        if function.expression.dependencies().intersects(Dependency::FEATURE_STATE) {
            FeatureVertexRanges::record(feature_map, cx, start);
        }
    }

    /// Caches the endpoints and writes the current value for the feature's
    /// indexed row or for each of its vertices.
    #[inline(never)]
    fn populate_animated(&mut self, buffer: &mut InterleavedVertexBuffer, cx: &PopulateContext<'_>) {
        let PaintBinderKind::Animated { animation, vertex_data } = &mut self.kind else { return };
        let Some(offset) = vertex_data.offset() else { return };
        let start = buffer.vertex_count;
        if start >= cx.length {
            return;
        }
        let context = EvaluationContext { zoom: Some(animation.zoom), ..cx.evaluation() };
        Animation::cache(&mut animation.columns, &context, start..cx.length);
        Animation::write(&animation.columns, start..cx.length, offset, buffer, &mut self.statistics);
        if animation.depends_on_feature_state() {
            FeatureVertexRanges::record(&mut animation.feature_map, cx, start);
        }
    }

    /// Whether the binder interpolates values at two zoom stops.
    #[must_use]
    pub fn is_interpolated(&self) -> bool {
        matches!(self.kind, PaintBinderKind::Composite { .. })
    }

    /// The largest value the binder holds for its features: its constant,
    /// or the largest it evaluated for them at either zoom stop. `None` for
    /// value types other than floats, and before any feature is added.
    #[must_use]
    pub fn max(&self) -> Option<f32> {
        match self.kind {
            PaintBinderKind::Constant(BinderScalar::Float(value)) => Some(value),
            _ => self.statistics.max(),
        }
    }

    /// The smallest value the binder evaluated for its data-driven features at
    /// either zoom stop; `None` for constant binders (whose live value comes
    /// from the layer's evaluation), value types other than floats, and
    /// before any feature is added.
    #[must_use]
    pub fn data_min(&self) -> Option<f32> {
        self.statistics.min()
    }

    /// The factor that interpolates between the vertex's two zoom stops; 0
    /// unless the binder is a composite function.
    #[must_use]
    pub fn interpolation_factor(&self, current_zoom: f32) -> f32 {
        let PaintBinderKind::Composite { expression, zoom_range, .. } = &self.kind else {
            return 0.0;
        };
        let possibly_rounded_zoom = if expression.use_integer_zoom() { current_zoom.floor() } else { current_zoom };
        let zoom_range = Range::new(f64::from(zoom_range.min), f64::from(zoom_range.max));
        let t = expression.interpolation_factor(zoom_range, f64::from(possibly_rounded_zoom));
        mln_style::math::fmaxf(0.0, mln_style::math::fminf(1.0, t))
    }
}

/// The data of a [`CrossFadedImageBinder`].
#[derive(Clone, Debug, mln_wire::Wire)]
enum CrossFadedImageBinderKind {
    Constant,
    Composite {
        expression: StyleExpr,
        vertex_data: InterleavedVertexData,
        /// The number of vertices `populate` has written. It lags the
        /// buffer's count when a feature's patterns are missing, so the next
        /// feature's pattern also covers those vertices.
        #[wire(skip)]
        populated_count: usize,
    },
}

/// The binder of a cross-faded image property.
///
/// Both cross-fade endpoints read the same atlas rectangle and pixel ratio.
/// Vertex attributes store the rectangle in four shorts. A feature row
/// uses four floats so a texture fetch preserves every coordinate exactly.
#[derive(Clone, Debug, mln_wire::Wire)]
pub struct CrossFadedImageBinder {
    kind: CrossFadedImageBinderKind,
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

impl CrossFadedImageBinder {
    /// The binder of `value`, a pattern property evaluated for a tile. The
    /// patterns of each zoom come with a feature, so the tile's zoom is unused.
    #[must_use]
    pub fn create(value: &EvalProp, _zoom: f32) -> Self {
        let mut settled = value;
        while let EvalProp::Transition(t) = settled {
            settled = &t.to;
        }
        let kind = if let EvalProp::PerFeature { expression, .. } = settled {
            CrossFadedImageBinderKind::Composite {
                expression: StyleExpr::clone(expression),
                vertex_data: InterleavedVertexData::Uninitialized,
                populated_count: 0,
            }
        } else {
            CrossFadedImageBinderKind::Constant
        };
        Self { kind, rows: false }
    }

    fn vertex_offset(&self) -> Option<usize> {
        match &self.kind {
            CrossFadedImageBinderKind::Constant => None,
            CrossFadedImageBinderKind::Composite { vertex_data, .. } => vertex_data.offset(),
        }
    }

    /// Whether the image expression depends on zoom.
    #[must_use]
    pub fn is_interpolated(&self) -> bool {
        matches!(&self.kind, CrossFadedImageBinderKind::Composite { expression, .. } if !expression.is_zoom_constant())
    }

    /// A whole texel for the rectangle followed by one scalar for its pixel ratio.
    pub fn set_row_field(&mut self, buffer: &mut InterleavedVertexBuffer, source_only: bool) {
        let CrossFadedImageBinderKind::Composite { vertex_data, .. } = &mut self.kind else {
            return;
        };
        self.rows = true;
        let texel = crate::draw::rows::ROW_ALIGNMENT;
        let offset = buffer.extend_vertex_format(texel + if source_only { 4 } else { 8 }, texel);
        *vertex_data = InterleavedVertexData::Interleaved { offset };
    }

    /// The zoom interpolation factors, always (0, 0) for pattern binders.
    #[must_use]
    #[expect(clippy::unused_self, reason = "the call of every binder, which the others' factors read")]
    pub fn interpolation_factor(&self, _current_zoom: f32) -> (f32, f32) {
        (0.0, 0.0)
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

impl<'a> PopulateContext<'a> {
    /// The inputs of an expression of the feature, without a zoom.
    #[inline]
    fn evaluation(&self) -> EvaluationContext<'a> {
        EvaluationContext::from_feature(Some(self.feature))
            .with_formatted_section(Some(self.formatted_section))
            .with_canonical_tile_id(Some(self.canonical))
            .with_world(Some(self.world))
    }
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

impl PaintPropertyBinderBase for PaintBinder {
    fn set_interleaved(&mut self, buffer: &mut InterleavedVertexBuffer) {
        self.set_row_field(buffer, false);
    }

    /// Most of a layer's binders are constant and have nothing to write for
    /// any of its features, so that costs no call.
    #[inline]
    fn populate(&mut self, buffer: &mut InterleavedVertexBuffer, cx: &PopulateContext<'_>) {
        match self.kind {
            PaintBinderKind::Constant(_) => {}
            PaintBinderKind::Source { .. } | PaintBinderKind::Composite { .. } => self.populate_function(buffer, cx),
            PaintBinderKind::Animated { .. } => self.populate_animated(buffer, cx),
        }
    }

    /// Reevaluates each changed feature at the same tile and zoom stops as in
    /// layout.
    fn update_vectors(
        &mut self,
        buffer: &mut InterleavedVertexBuffer,
        states: &crate::layer::bucket::FeatureStates,
        layer: &TileLayer<'_>,
    ) {
        let Self { kind, statistics } = self;
        if let PaintBinderKind::Animated { animation, vertex_data } = kind {
            let Some(offset) = vertex_data.offset() else { return };
            let Animation { columns, zoom, feature_map } = &mut **animation;
            let Some(map) = feature_map else { return };
            map.visit(states, layer, &mut |range, context| {
                context.zoom = Some(*zoom);
                Animation::cache(columns, context, range.clone());
                Animation::write(columns, range, offset, buffer, statistics);
            });
        } else if let Some((function, Some(map))) = kind.function() {
            map.visit(states, layer, &mut |range, context| function.write(context, range, buffer, statistics));
        }
    }

    fn depends_on_feature_state(&self) -> bool {
        match &self.kind {
            PaintBinderKind::Constant(_) => false,
            PaintBinderKind::Source { expression, .. } | PaintBinderKind::Composite { expression, .. } => {
                expression.dependencies().intersects(Dependency::FEATURE_STATE)
            }
            PaintBinderKind::Animated { animation, .. } => animation.depends_on_feature_state(),
        }
    }

    fn binder_vertex_count(&self, buffer: &InterleavedVertexBuffer) -> usize {
        if self.kind.vertex_offset().is_some() { buffer.vertex_count } else { 0 }
    }

    fn attribute(&self, _buffer: &InterleavedVertexBuffer, _index: usize) -> Option<(AttributeDataType, u32)> {
        Some((self.kind.format().data_type(self.is_interpolated()), self.kind.vertex_offset()? as u32))
    }
}

impl PaintPropertyBinderBase for CrossFadedImageBinder {
    fn repopulates(&self) -> bool {
        matches!(self.kind, CrossFadedImageBinderKind::Constant)
    }

    fn set_interleaved(&mut self, buffer: &mut InterleavedVertexBuffer) {
        let CrossFadedImageBinderKind::Composite { vertex_data, .. } = &mut self.kind else {
            return;
        };
        let offset = buffer.extend_vertex_format(PATTERN_VERTEX_SIZE, align_of::<f32>());
        if *vertex_data == InterleavedVertexData::Uninitialized {
            *vertex_data = InterleavedVertexData::Interleaved { offset };
        }
    }

    fn populate(&mut self, buffer: &mut InterleavedVertexBuffer, cx: &PopulateContext<'_>) {
        let CrossFadedImageBinderKind::Composite { populated_count, vertex_data, .. } = &mut self.kind else {
            return;
        };
        let Some(offset) = vertex_data.offset() else { return };
        let (rect, ratio) = match cx.pattern_dependencies {
            Some(dependencies) if !dependencies.mid.is_empty() => {
                // Only the middle pattern reaches the GPU, but a feature needs all three.
                let (Some(_), Some(image), Some(_)) = (
                    cx.pattern_positions.get(&dependencies.min),
                    cx.pattern_positions.get(&dependencies.mid),
                    cx.pattern_positions.get(&dependencies.max),
                ) else {
                    return;
                };
                (image.tlbr(), image.pixel_ratio)
            }
            // The default empty pattern has no entry in the atlas.
            _ => ([0; 4], 1.0),
        };
        let range = *populated_count..cx.length;
        if self.rows {
            let [x, y, right, bottom] = rect.map(f32::from);
            buffer.fill(range, offset, bytemuck::bytes_of(&[x, y, right, bottom, ratio]));
        } else {
            buffer.fill(range, offset, &pattern_vertex(rect, ratio));
        }
        *populated_count = (*populated_count).max(cx.length);
    }

    fn binder_vertex_count(&self, buffer: &InterleavedVertexBuffer) -> usize {
        if self.vertex_offset().is_some() { buffer.vertex_count } else { 0 }
    }

    /// The from (0) and to (1) attributes read the same place in the atlas,
    /// and the third its pixel ratio.
    fn attribute(&self, _buffer: &InterleavedVertexBuffer, index: usize) -> Option<(AttributeDataType, u32)> {
        let offset = self.vertex_offset()?;
        if self.rows {
            return Some(match index {
                0 | 1 => (AttributeDataType::Float4, offset as u32),
                _ => (AttributeDataType::Float, (offset + crate::draw::rows::ROW_ALIGNMENT) as u32),
            });
        }
        Some(match index {
            0 | 1 => (AttributeDataType::UShort4, offset as u32),
            _ => (AttributeDataType::Float, (offset + PATTERN_PIXEL_RATIO_OFFSET) as u32),
        })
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
        self.visit_dyn(tile, &mut write)
    }

    fn visit_dyn(&self, tile: &RepaintTile<'_>, write: &mut dyn FnMut(&PopulateContext<'_>)) -> Option<()> {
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
    /// The binders of `layer`'s evaluated paint properties in a tile at `zoom`.
    fn new(layer: &EvaluatedLayer, zoom: f32) -> Self;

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
    fn step(&mut self, _paint: &EvaluatedProperties) -> PaintStep {
        PaintStep::Unchanged
    }

    /// Replacement values for existing rows, or `None` when layout owns
    /// resources needed to evaluate them.
    fn repaint(&self, _paint: &EvaluatedProperties, _tile: &RepaintTile<'_>) -> Option<Self> {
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
    #[must_use]
    pub fn new(layers: &[std::sync::Arc<EvaluatedLayer>], zoom: f32) -> Self {
        let mut binders: Vec<(String, P)> = Vec::with_capacity(layers.len());
        for layer in layers {
            if !binders.iter().any(|(id, _)| *id == layer.style.id) {
                binders.push((layer.style.id.clone(), P::new(layer, zoom)));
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
///
/// `for` names the layer type's typed view of its evaluated paint
/// properties (such as `mln_style`'s `FillPaint`): a field reads the view's
/// method of its name, or with `field = method(index)` that method of an
/// index, whose `DataDriven` or `CrossFaded` value the binder takes.
/// Use `[rows]` for numeric and color fields indexed by feature. A layer
/// with no composite expression then stores just one stop per field.
/// Use `[fixed_rows]` when the entire layout fits in a single texel.
#[macro_export]
macro_rules! paint_property_binders {
    (@value $view:ident, $paint:ident, $field:ident) => { $view::new($paint).$field().raw() };
    (@value $view:ident, $paint:ident, $field:ident = $getter:ident($index:literal)) => {
        $view::new($paint).$getter($index).raw()
    };
    (@layout $result:ident, $view:ident, $properties:ident, [$($field:ident $(= $getter:ident($index:literal))?),+]) => {
        $($crate::layer::binders::PaintPropertyBinderBase::set_interleaved(
            &mut $result.$field, &mut $result.interleaved_vertex_buffer);)+
    };
    (@layout $result:ident, $view:ident, $properties:ident, [$($field:ident $(= $getter:ident($index:literal))?),+], rows) => {
        let source_only = $result.source_rows();
        $($result.$field.set_row_field(&mut $result.interleaved_vertex_buffer, source_only);)+
        $result.interleaved_vertex_buffer.extend_vertex_format(0, $crate::draw::rows::ROW_ALIGNMENT);
    };
    (@layout $result:ident, $view:ident, $properties:ident, [$($field:ident $(= $getter:ident($index:literal))?),+], fixed_rows) => {
        if false $(|| !$crate::paint_property_binders!(@value $view, $properties, $field $(= $getter($index))?).is_constant())+ {
            $($result.$field.set_fixed_row_field(&mut $result.interleaved_vertex_buffer);)+
            $result.interleaved_vertex_buffer.extend_vertex_format(0, $crate::draw::rows::ROW_ALIGNMENT);
        }
    };
    (@methods $view:ident, [$($field:ident $(= $getter:ident($index:literal))?),+], fixed_rows) => {};
    (@methods $view:ident, [$($field:ident $(= $getter:ident($index:literal))?),+]) => {};
    (@methods $view:ident, [$($field:ident $(= $getter:ident($index:literal))?),+], rows) => {
        pub(crate) fn source_rows(&self) -> bool {
            $(!self.$field.is_interpolated()) && +
        }

        pub(crate) fn source_rows_for(paint: &$crate::__private::mln_style::property::EvaluatedProperties) -> bool {
            true $(&& {
                let value = $crate::paint_property_binders!(@value $view, paint, $field $(= $getter($index))?);
                value.transition_progress().is_some()
                    || value.expression().is_none_or(|expression| expression.is_zoom_constant())
            })+
        }
    };
    (
        $([$format:ident])?
        $(#[$meta:meta])*
        pub struct $name:ident for $view:ident {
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

        impl $name {
            fn from_paint(properties: &$crate::__private::mln_style::property::EvaluatedProperties, z: f32) -> Self {
                let mut result = $name {
                    features: Default::default(),
                    interleaved_vertex_buffer: Default::default(),
                    $($field: <$binder>::create(
                        $crate::paint_property_binders!(@value $view, properties, $field $(= $getter($index))?), z),)+
                };
                $crate::paint_property_binders!(
                    @layout result, $view, properties, [$($field $(= $getter($index))?),+] $(, $format)?);
                result
            }
        }

        impl $crate::layer::binders::PaintBinders for $name {
            fn new(layer: &$crate::layer::EvaluatedLayer, zoom: f32) -> Self {
                Self::from_paint(&layer.paint, zoom)
            }

            fn is_dynamic(&self) -> bool {
                false $(|| $crate::layer::binders::PaintTransition::is_dynamic(&self.$field))+
            }

            fn step(&mut self, paint: &$crate::__private::mln_style::property::EvaluatedProperties) -> $crate::layer::binders::PaintStep {
                let mut step = $crate::layer::binders::PaintStep::Unchanged;
                $(step = step.max($crate::layer::binders::PaintTransition::step(
                    &mut self.$field,
                    $crate::paint_property_binders!(@value $view, paint, $field $(= $getter($index))?),
                    &mut self.interleaved_vertex_buffer,
                ));)+
                step
            }

            fn repaint(
                &self,
                paint: &$crate::__private::mln_style::property::EvaluatedProperties,
                tile: &$crate::layer::binders::RepaintTile<'_>,
            ) -> Option<Self> {
                use $crate::layer::binders::PaintPropertyBinderBase as _;
                let mut next = Self::from_paint(paint, tile.zoom);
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
                self.interleaved_vertex_buffer.populate(cx.length, |buffer| {
                    $($crate::layer::binders::PaintPropertyBinderBase::populate(&mut self.$field, buffer, cx);)+
                });
            }

            $crate::paint_property_binders!(@methods $view, [$($field $(= $getter($index))?),+] $(, $format)?);

            /// The properties of `evaluated` that a program reads from
            /// uniforms where every data-driven one has values per vertex,
            /// as [`paint`](Self::paint) finds them of a bucket with
            /// features: the constant ones. What a layer's shaders read,
            /// as far as its values tell before it has tiles.
            pub(crate) fn uniforms(evaluated: &$crate::__private::mln_style::property::EvaluatedProperties) -> $crate::draw::Uniforms {
                let mut uniforms = $crate::draw::Uniforms::default();
                $(if $crate::paint_property_binders!(@value $view, evaluated, $field $(= $getter($index))?).is_constant() {
                    $(uniforms.insert($attribute);)+
                })+
                uniforms
            }

            /// A tile can still have constant binders while its layer's paint
            /// changes. Check for populated rows without building attribute
            /// descriptions for values that the shader fetches by index.
            pub(crate) fn row_uniforms(
                &self,
                evaluated: &$crate::__private::mln_style::property::EvaluatedProperties,
            ) -> $crate::draw::Uniforms {
                let mut uniforms = $crate::draw::Uniforms::default();
                $(if $crate::paint_property_binders!(@value $view, evaluated, $field $(= $getter($index))?).is_constant()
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
                evaluated: &$crate::__private::mln_style::property::EvaluatedProperties,
                vertices: Option<&$crate::draw::VertexBuffer>,
            ) -> $crate::layer::binders::PaintAttributes {
                let mut read = Vec::new();
                let mut uniforms = $crate::draw::Uniforms::default();
                $($crate::layer::binders::bind_paint_property(
                    &self.$field,
                    &self.interleaved_vertex_buffer,
                    &[$($attribute),+],
                    $crate::paint_property_binders!(@value $view, evaluated, $field $(= $getter($index))?).is_constant(),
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
                evaluated: &$crate::__private::mln_style::property::EvaluatedProperties,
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

#[cfg(test)]
mod tests {
    use mln_style::expression::{Functions, create_expression_from_str};
    use mln_style::property::{EvalTransition, PropertyExpressionInner, ValueKind};

    use super::*;
    use crate::tile::TileData;

    #[test]
    fn fill_skips_vertices_outside_the_buffer() {
        let mut buffer = InterleavedVertexBuffer { stride: 4, ..Default::default() };
        buffer.populate(2, |_| {});
        buffer.fill(0..3, 1, &[1, 2]);
        buffer.fill(1..2, usize::MAX, &[3]);
        buffer.fill(usize::MAX - 1..usize::MAX, 0, &[4]);
        assert_eq!(&*buffer.shared_vertex_vector.data(), &[0, 1, 2, 0, 0, 1, 2, 0]);
    }

    #[test]
    fn an_animation_reads_feature_state_before_any_rows_are_populated() {
        let expression =
            create_expression_from_str(r#"["feature-state", "radius"]"#, &Functions::with_builtins()).unwrap();
        let value = EvalProp::Transition(Box::new(EvalTransition {
            from: EvalProp::PerFeature {
                expression: PropertyExpressionInner::from_expr(expression, ValueKind::Float),
                default: Scalar::Float(1.0),
            },
            to: EvalProp::Constant(Scalar::Float(2.0)),
            progress: 0.5,
            zoom: 4.0,
        }));
        assert!(PaintBinder::create(&value, 4.0).depends_on_feature_state());
    }

    #[test]
    fn an_animation_updates_every_vertex_of_each_feature() -> Result<(), Box<dyn std::error::Error>> {
        use mln_style::feature::{Identifier, Value as FeatureValue};

        let expression = create_expression_from_str(
            r#"["coalesce", ["feature-state", "radius"], ["id"]]"#,
            &Functions::with_builtins(),
        )
        .ok_or("invalid radius expression")?;
        let from = EvalProp::PerFeature {
            expression: PropertyExpressionInner::from_expr(expression, ValueKind::Float),
            default: Scalar::Float(0.0),
        };
        let transition = |progress| {
            EvalProp::Transition(Box::new(EvalTransition {
                from: from.clone(),
                to: EvalProp::Constant(Scalar::Float(12.0)),
                progress,
                zoom: 4.0,
            }))
        };
        let mut binder = PaintBinder::create(&transition(0.25), 4.0);
        let mut buffer = InterleavedVertexBuffer::default();
        binder.set_interleaved(&mut buffer);

        let features = [4, 8].map(|id| crate::tile::GeoJsonFeature { id: Identifier::Uint(id), ..Default::default() });
        let data = TileData::Features(std::sync::Arc::new(features.into()));
        let layer = data.layer("")?.ok_or("missing feature layer")?;
        for (index, length) in [(0, 4), (1, 6)] {
            let cx = PopulateContext {
                feature: &layer.feature(index)?,
                length,
                index,
                pattern_positions: &ImagePositions::default(),
                pattern_dependencies: None,
                canonical: &CanonicalTileID::new(4, 0, 0),
                world: &WorldMapping::default(),
                formatted_section: &Value::Null,
            };
            buffer.populate(length, |buffer| binder.populate(buffer, &cx));
        }
        let radii = |buffer: &InterleavedVertexBuffer| {
            bytemuck::pod_collect_to_vec::<u8, [f32; 2]>(&buffer.shared_vertex_vector.data())
                .into_iter()
                .map(|[radius, _]| radius)
                .collect::<Vec<_>>()
        };
        assert_eq!(radii(&buffer), [6.0, 6.0, 6.0, 6.0, 9.0, 9.0]);
        assert_eq!(binder.step(&transition(0.5), &mut buffer), PaintStep::Updated);
        assert_eq!(radii(&buffer), [8.0, 8.0, 8.0, 8.0, 10.0, 10.0]);

        let mut states = crate::layer::bucket::FeatureStates::default();
        states.insert("8".into(), [("radius".into(), FeatureValue::Double(16.0))].into());
        binder.update_vectors(&mut buffer, &states, &layer);
        assert_eq!(radii(&buffer), [8.0, 8.0, 8.0, 8.0, 14.0, 14.0]);
        assert_eq!(binder.step(&transition(0.75), &mut buffer), PaintStep::Updated);
        assert_eq!(radii(&buffer), [10.0, 10.0, 10.0, 10.0, 13.0, 13.0]);
        Ok(())
    }

    /// An enum property's expression `json`, whose default is `beta`.
    fn names(json: &str) -> EvalProp {
        let expression = create_expression_from_str(json, &Functions::with_builtins()).unwrap();
        EvalProp::PerFeature {
            expression: PropertyExpressionInner::from_expr(expression, ValueKind::Enum),
            default: Scalar::Enum(1),
        }
    }

    /// The attribute that the binder of `value`, an enum of the variants
    /// `alpha`, `beta` and `gamma` at zoom 4, reads of a feature without
    /// properties, and its vertex.
    fn bound_enum(value: &EvalProp) -> (Option<(AttributeDataType, u32)>, Vec<f32>) {
        let variants = EnumSpec::Static(&["alpha", "beta", "gamma"]);
        let mut binder = PaintBinder::try_create(value, Some(&variants), 4.0).unwrap();
        let mut buffer = InterleavedVertexBuffer::default();
        binder.set_interleaved(&mut buffer);
        buffer.shared_vertex_vector.get_mut().resize(buffer.stride, 0);

        let features = TileData::Features(std::sync::Arc::new(vec![crate::tile::GeoJsonFeature {
            geometry: None,
            properties: std::sync::Arc::default(),
            id: mln_style::feature::Identifier::Null,
        }]));
        let layer = features.layer("").unwrap().unwrap();
        binder.populate(
            &mut buffer,
            &PopulateContext {
                feature: &layer.feature(0).unwrap(),
                length: 1,
                index: 0,
                pattern_positions: &ImagePositions::default(),
                pattern_dependencies: None,
                canonical: &CanonicalTileID::new(4, 0, 0),
                world: &WorldMapping::new(std::sync::Arc::new(mln_style::crs::Crs::identity())),
                formatted_section: &Value::Null,
            },
        );
        let vertex = bytemuck::pod_collect_to_vec(&buffer.shared_vertex_vector.data());
        (binder.attribute(&buffer, 0), vertex)
    }

    #[test]
    fn an_enum_that_reads_the_zoom_binds_both_stops_variants() {
        let value = names(r#"["step", ["zoom"], "alpha", 5, "gamma"]"#);
        assert_eq!(bound_enum(&value), (Some((AttributeDataType::Float2, 0)), vec![0.0, 2.0]));
    }

    #[test]
    fn an_enum_expression_that_names_no_variant_binds_the_default() {
        let value = names(r#"["concat", "del", "ta"]"#);
        assert_eq!(bound_enum(&value), (Some((AttributeDataType::Float, 0)), vec![1.0]));
    }
}
