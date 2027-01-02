// A tile's draws read the bucket's layout vertices and copies of what
// placement lays out, which the draws of each of the bucket's buffers share,
// however many segments they draw apart. When placement, sorting or feature
// state change the bucket, the draw update copies just the affected
// attributes, triangle indices or paint rows. Both kinds of icon share
// their paint, including when only one is visible.

use std::cmp::Ordering;

use glam::DMat4;
use mln_engine::draw::ground::FrameGround;
use mln_engine::draw::rows::{FeatureRowVertex, FeatureRows};
use mln_engine::draw::{
    Draw, DrawRange, Draws, IndexBuffer, LayerFrame, Mesh, MeshDesc, Pass, Passes, RenderTile, Resources,
    VertexAttribute, VertexBinding, VertexBuffer,
};
use mln_engine::layer::{
    BucketChanges, BucketGeometry, EvaluateCx, EvaluatedLayer, Evaluation, Features, FrameTile, GroundDepth, Layer,
    LayerValues, OnTerrain, PrepareCx, ShadersCx, TileData, TileOrder, bucket_vertices,
};
use mln_engine::placement::SimpleIdentity;
use mln_engine::text::glyph::TextImages;
use mln_engine::tile::UnwrappedTileID;
use mln_gfx::gpu::{Caps, ShaderKey};
use mln_gfx::shaders::bindings::{TextureSlot, VerticesBinding};
use mln_gfx::shaders::layer_ubo::ProjectionUBO;
use mln_gfx::shaders::program::{Program, Variants};
use mln_gfx::{AttributeDataType, ColorMode, CullFaceMode, DrawMode};
use mln_style::color::Color;
use mln_style::layers::symbol_layer_properties::paint_slots;
use mln_style::layers::{SYMBOL_PAINT_SCHEMA, Symbol, SymbolLayout, SymbolLayoutStyle, SymbolPaint};
use mln_style::property::DataDriven;
use mln_style::types::{IconTextFitType, SymbolPlacementType, TextRotationAlignmentType};

use crate::layers::atlas_binding::AtlasBinding;
use crate::layers::segments::SegmentBase;
use crate::layers::symbol::alignment::{Alignment, LabelAlignment};
use crate::layers::symbol::bucket::{
    Buffer, PaintProperties, SymbolBucket, SymbolDynamicLayoutVertex, SymbolIconBinders, SymbolOpacityVertex,
    SymbolTextBinders, ZoomEvaluatedSize,
};
use crate::layers::symbol::layout::SymbolTileLayout;
use crate::layers::symbol::placement::SymbolPlacement;
use crate::layers::symbol::placement::state::{BufferPlacementState, SymbolPlacementState};
use crate::layers::symbol::programs;
use crate::layers::symbol::projection::{gl_coord_matrix, label_plane_matrix};
use crate::layers::symbol::ubo::{SymbolDrawableUBO, SymbolEvaluatedPropsUBO};
use crate::layers::{compare_sort_keys, is_undefined};

/// The slots of the programs' textures that the draws bind.
const ROW_TEXTURE: TextureSlot = programs::SYMBOL_SDF.texture_slot("feature_rows");
const ROW_BUFFER: VerticesBinding = programs::SYMBOL_SDF_BUFFER.vertices_binding("featureRows");
const GROUND_DEPTH_SLOT: TextureSlot = programs::SYMBOL_SDF.texture_slot("ground_depth");
const TEXTURE_SLOT: TextureSlot = programs::SYMBOL_SDF.texture_slot("texture");
const TEXTURE_ICON_SLOT: TextureSlot = programs::SYMBOL_TEXT_AND_ICON.texture_slot("texture_icon");

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SymbolType {
    Text,
    IconRGBA,
    IconSDF,
}

impl SymbolType {
    fn program(self, has_text_images: bool, caps: &Caps) -> &'static Program {
        match (self, has_text_images, caps.binds_vertex_buffers()) {
            (Self::Text, true, true) => &programs::SYMBOL_TEXT_AND_ICON_BUFFER,
            (Self::Text, true, false) => &programs::SYMBOL_TEXT_AND_ICON,
            (Self::IconRGBA, _, true) => &programs::SYMBOL_ICON_BUFFER,
            (Self::IconRGBA, _, false) => &programs::SYMBOL_ICON,
            (_, _, true) => &programs::SYMBOL_SDF_BUFFER,
            (_, _, false) => &programs::SYMBOL_SDF,
        }
    }

    /// The bucket's buffer of the symbols of this type.
    fn buffer(self, bucket: &SymbolBucket) -> &Buffer {
        match self {
            SymbolType::Text => &bucket.text,
            SymbolType::IconRGBA => &bucket.icon,
            SymbolType::IconSDF => &bucket.sdf_icon,
        }
    }

    /// The per-world-copy placed buffer state of the symbols of this type.
    fn placed_buffer(self, placed: Option<&SymbolPlacementState>) -> Option<&BufferPlacementState> {
        let placed = placed?;
        Some(match self {
            SymbolType::Text => &placed.text,
            SymbolType::IconRGBA => &placed.icon,
            SymbolType::IconSDF => &placed.sdf_icon,
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct SymbolPropertyValues {
    pub(crate) alignment: LabelAlignment,
    /// Whether the symbols' glyphs or icons are placed along their lines.
    pub(crate) along_line: bool,
}

/// What a symbol draw draws, which its uniforms read.
#[derive(Clone, Copy, Debug)]
struct SymbolDrawData {
    /// Whether the draw draws the symbols' halos, before their fills.
    halo: bool,
    /// Whether the draw draws the symbols' fills.
    fill: bool,
    bucket_variable_placement: bool,
    row_layout: u32,
    palette_layout: u32,
    symbol_type: SymbolType,
    alignment: LabelAlignment,
    along_line: bool,
    text_fit: IconTextFitType,
    is_offset: bool,
    /// Whether the draw draws the icons that turn with the map, which have
    /// triangles of their own.
    map_aligned: bool,
    /// The segment of those triangles the draw draws, for a layer that
    /// sorts its features by key, or all of them.
    segment: Option<usize>,
    /// The feature sort key for cross-tile draw ordering (`0.0` when the layer
    /// has no `symbol-sort-key`).
    sort_key: f32,
}

impl SymbolDrawData {
    /// The draw calls of `segments` of the draw's triangles. Each draws the
    /// triangles once for the halos, where the draw draws them, then once
    /// for the fills, as instances in that order, so the fills cover the
    /// halos.
    fn ranges(&self, ranges: &[DrawRange]) -> Vec<DrawRange> {
        let ranges = match self.segment {
            Some(i) => ranges.get(i..=i).unwrap_or_default(),
            None => ranges,
        };
        let instance_count = u32::from(self.halo) + u32::from(self.fill);
        ranges.iter().filter(|r| r.index_count != 0).map(|r| DrawRange { instance_count, ..*r }).collect()
    }
}

/// The values of the icons of `layout` that rotate in `rotation`.
#[must_use]
pub(crate) fn icon_property_values(layout: SymbolLayout<'_>, rotation: Alignment) -> SymbolPropertyValues {
    SymbolPropertyValues {
        alignment: LabelAlignment::icon(layout, rotation),
        along_line: rotation == Alignment::Map && layout.symbol_placement() != SymbolPlacementType::Point,
    }
}

#[must_use]
pub(crate) fn text_property_values(layout: SymbolLayout<'_>) -> SymbolPropertyValues {
    SymbolPropertyValues {
        alignment: LabelAlignment::text(layout),
        along_line: layout.text_rotation_alignment() != TextRotationAlignmentType::Viewport
            && layout.symbol_placement() != SymbolPlacementType::Point,
    }
}

/// Whether `bucket`'s variable-anchor text shifts can be applied directly in
/// the vertex shader rather than re-projecting dynamic vertices on the CPU
/// every moving frame.
#[must_use]
pub(crate) fn uses_gpu_variable_anchors(bucket: &SymbolBucket) -> bool {
    let layout = bucket.layout();
    if layout.symbol_placement() != SymbolPlacementType::Point
        || !bucket.has_variable_text_anchors()
        || !bucket.has_text_data()
    {
        return false;
    }
    let alignment = LabelAlignment::text(layout);
    let fit_icons =
        layout.icon_text_fit() != IconTextFitType::None && (bucket.has_icon_data() || bucket.has_sdf_icon_data());
    alignment.pitch == Alignment::Viewport && alignment.rotation == Alignment::Viewport && !fit_icons
}

/// The attributes of the layout vertices ([`SymbolLayoutVertex`]).
///
/// [`SymbolLayoutVertex`]: crate::layers::symbol::bucket::SymbolLayoutVertex
const LAYOUT: &[VertexAttribute] = &[
    VertexAttribute { name: "pos_offset", format: AttributeDataType::Short4, offset: 0 },
    VertexAttribute { name: "data", format: AttributeDataType::UShort4, offset: 8 },
    VertexAttribute { name: "pixeloffset", format: AttributeDataType::Short4, offset: 16 },
    VertexAttribute { name: "tex_origin", format: AttributeDataType::UShort2, offset: 24 },
];
/// The symbols' heights: the layout vertices' `symbol-height-offset`s, or
/// those placement gave them over the ground, an `f32` a vertex.
const HEIGHT_OFFSET: &[VertexAttribute] =
    &[VertexAttribute { name: "height_offset", format: AttributeDataType::Float, offset: 28 }];
const ELEVATION: &[VertexAttribute] =
    &[VertexAttribute { name: "height_offset", format: AttributeDataType::Float, offset: 0 }];
const PROJECTED_POS: &[VertexAttribute] =
    &[VertexAttribute { name: "projected_pos", format: AttributeDataType::Float4, offset: 0 }];
const FADE_OPACITY: &[VertexAttribute] =
    &[VertexAttribute { name: "fade_opacity", format: AttributeDataType::Float, offset: 0 }];

/// The size of a layout vertex.
const LAYOUT_SIZE: u32 = size_of::<crate::layers::symbol::bucket::SymbolLayoutVertex>() as u32;

/// Layout vertices and optional feature indices, with the positions,
/// opacities and heights supplied by placement.
#[derive(Default)]
struct SymbolVertices {
    features: Option<VertexBinding>,
    layout: Option<VertexBinding>,
    /// The heights: the layout vertices', or `elevation`'s.
    height: Option<VertexBinding>,
    projected: Option<VertexBinding>,
    opacity: Option<VertexBinding>,
    /// The heights over the ground, where placement gives them.
    elevation: Option<VertexBuffer>,
}

impl SymbolVertices {
    /// The vertices of `buffer`'s symbols, including row indices for data-driven paint.
    fn new(
        res: &mut Resources<'_>,
        geometry: &BucketGeometry,
        buffer: &Buffer,
        placed: Option<&BufferPlacementState>,
        layer_id: &str,
        indexed: bool,
    ) -> Option<Self> {
        let mut vertices = Self::default();
        if indexed {
            vertices.features =
                Some(VertexBinding::of::<FeatureRowVertex>(&bucket_vertices(geometry, &buffer.features)?));
        }
        if let Some(layout_data) = bucket_vertices(geometry, &buffer.attribute_data) {
            vertices.layout = Some(VertexBinding::new(&layout_data, LAYOUT_SIZE, LAYOUT));
            vertices.height = Some(VertexBinding::new(&layout_data, LAYOUT_SIZE, HEIGHT_OFFSET));
        }
        vertices.set_projected_pos(res, buffer, placed, layer_id);
        vertices.set_fade_opacity(res, buffer, placed);
        vertices.set_elevation(res, geometry, buffer, placed);
        Some(vertices)
    }

    /// What the draws bind of the vertices.
    fn bindings(&self) -> impl Iterator<Item = &VertexBinding> {
        [&self.features, &self.layout, &self.height, &self.projected, &self.opacity].into_iter().flatten()
    }

    /// Sets the symbols' heights to the heights placement gave them over the
    /// ground, or, where it gave none, to their `symbol-height-offset`s.
    /// Returns whether that changed what the draws bind.
    fn set_elevation(
        &mut self,
        res: &mut Resources<'_>,
        geometry: &BucketGeometry,
        buffer: &Buffer,
        placed: Option<&BufferPlacementState>,
    ) -> bool {
        let elevations = placed.map_or(&[][..], BufferPlacementState::elevation_attribute_data);
        if !elevations.is_empty() {
            if let Some(elevation) = place(res, elevations, &mut self.elevation) {
                self.height = Some(VertexBinding::new(&elevation, size_of::<f32>() as u32, ELEVATION));
                return true;
            }
        } else if self.elevation.take().is_some()
            && let Some(layout_data) = bucket_vertices(geometry, &buffer.attribute_data)
        {
            self.height = Some(VertexBinding::new(&layout_data, LAYOUT_SIZE, HEIGHT_OFFSET));
            return true;
        }
        false
    }

    /// Sets the dynamic layout vertices, which placement updates: the
    /// layer's own when it has them. Returns whether that changed what the
    /// draws bind.
    fn set_projected_pos(
        &mut self,
        res: &mut Resources<'_>,
        buffer: &Buffer,
        placed: Option<&BufferPlacementState>,
        layer_id: &str,
    ) -> bool {
        let mut vertex_buf = self.projected.as_ref().map(|binding| binding.buffer.clone());
        let data = placed.map_or(&[][..], |p| p.dynamic_attribute_data(layer_id));
        let fallback;
        let data = if data.is_empty() && !buffer.placed_symbols.is_empty() {
            fallback = buffer.default_dynamic_attributes();
            &fallback[..]
        } else {
            data
        };
        let Some(projected) = place(res, data, &mut vertex_buf) else {
            return false;
        };
        let size = size_of::<SymbolDynamicLayoutVertex>() as u32;
        self.projected = Some(VertexBinding::new(&projected, size, PROJECTED_POS));
        true
    }

    /// Sets the opacity vertices, which placement updates. Returns whether
    /// that changed what the draws bind.
    fn set_fade_opacity(
        &mut self,
        res: &mut Resources<'_>,
        buffer: &Buffer,
        placed: Option<&BufferPlacementState>,
    ) -> bool {
        let mut vertex_buf = self.opacity.as_ref().map(|binding| binding.buffer.clone());
        let data = placed.map_or(&[][..], BufferPlacementState::opacity_attribute_data);
        let fallback;
        let data = if data.is_empty() && !buffer.attribute_data.is_empty() {
            fallback = vec![SymbolBucket::opacity_attributes(true, 1.0); buffer.attribute_data.len()];
            &fallback[..]
        } else {
            data
        };
        let Some(opacity) = place(res, data, &mut vertex_buf) else {
            return false;
        };
        let size = size_of::<SymbolOpacityVertex>() as u32;
        self.opacity = Some(VertexBinding::new(&opacity, size, FADE_OPACITY));
        true
    }
}

/// What the draws of one of a tile's bucket's buffers share, however many
/// segments they draw apart: the vertices they read, which a refresh copies
/// what placement changed into once for all of them, the indices of their
/// triangles, and the shader that reads their paint.
struct SharedVertices {
    vertices: SymbolVertices,
    shader: ShaderKey,
    row_layout: u32,
    palette_layout: u32,
    /// Visible triangles in draw order, separately for each alignment.
    indexes: [Option<SymbolIndexes>; 2],
    /// Counts the changes to what `vertices` bind, which a draw binds again
    /// when it draws next.
    revision: u32,
}

impl SharedVertices {
    /// Copies `changes` of the bucket's `buffer` into the vertices.
    fn refresh(
        &mut self,
        res: &mut Resources<'_>,
        cx: &RefreshCx<'_>,
        buffer: &Buffer,
        placed: Option<&BufferPlacementState>,
        changes: BucketChanges,
    ) {
        let vertices = &mut self.vertices;
        let mut rebound = false;
        if changes.dynamic {
            rebound |= vertices.set_projected_pos(res, buffer, placed, cx.layer_id);
        }
        if changes.opacity {
            rebound |= vertices.set_fade_opacity(res, buffer, placed);
            rebound |= vertices.set_elevation(res, cx.geometry, buffer, placed);
        }
        if rebound {
            self.revision = self.revision.wrapping_add(1);
        }
    }

    /// The indices of the triangles of `buffer` that turn with the map or
    /// not (`map_aligned`), which the draws share.
    fn indexes(
        &mut self,
        res: &mut Resources<'_>,
        buffer: &Buffer,
        placed: Option<&BufferPlacementState>,
        draw: &SymbolDrawData,
    ) -> (IndexBuffer, Vec<DrawRange>) {
        let slot = &mut self.indexes[usize::from(draw.map_aligned)];
        let indexes = match slot {
            Some(existing) if !existing.dirty => existing,
            _ => {
                let triangles = buffer.triangles(draw.map_aligned);
                let source = placed.map_or(&triangles.indexes[..], |p| p.indexes(buffer, draw.map_aligned));
                let opacity = placed.map_or(&[][..], BufferPlacementState::opacity_attribute_data);
                let (visible, ranges) = triangles.visible_indexes(source, opacity);
                match slot {
                    Some(existing) if res.update_indexes(&existing.buffer, &visible) => {
                        existing.ranges = ranges;
                        existing.dirty = false;
                        existing
                    }
                    _ => slot.insert(SymbolIndexes {
                        buffer: res.dynamic_indexes(&visible, source.len()),
                        ranges,
                        dirty: false,
                    }),
                }
            }
        };
        (indexes.buffer.clone(), draw.ranges(&indexes.ranges))
    }
}

/// The visible quads, with a range per original segment so sorted draws
/// and both halo and fill passes can share the same index buffer.
struct SymbolIndexes {
    buffer: IndexBuffer,
    ranges: Vec<DrawRange>,
    dirty: bool,
}

/// Puts a copy of `vertices`, which placement updates, into `placed`, the
/// vertices that a draw reads, where they are as many, so that the upload
/// writes them over their buffer, or else into a buffer of their own, which
/// `placed` then holds, and which this returns.
fn place<V: bytemuck::Pod>(
    res: &mut Resources<'_>,
    vertices: &[V],
    placed: &mut Option<VertexBuffer>,
) -> Option<VertexBuffer> {
    if placed.as_ref().is_some_and(|buffer| res.update_vertices(buffer, vertices)) {
        return None;
    }
    let buffer = res.dynamic_vertices(vertices);
    *placed = Some(buffer.clone());
    Some(buffer)
}

fn row_shader(key: ShaderKey, source_only: bool) -> ShaderKey {
    if source_only && key.includes(Variants::PerVertex) { key.with_define(programs::SOURCE_ROWS) } else { key }
}

/// A draw the layer keeps of a tile: the halo or the fill of the text or the
/// icons of one of the bucket's buffers, or of one of its segments.
struct SymbolDraw {
    mesh: Mesh,
    /// Gives the mesh the textures of its tile's atlases before each frame
    /// draws it.
    atlases: AtlasBinding,
    data: SymbolDrawData,
    /// Whether placement shows any of the draw's symbols. A draw that shows
    /// none doesn't draw, and doesn't copy the bucket's attributes again
    /// until it shows some.
    visible: bool,
    /// The [`revision`](SharedVertices::revision) of the shared vertices
    /// that the mesh binds.
    bound: u32,
    /// What the refresh under way copies into the draw.
    changes: BucketChanges,
}

/// What the layer keeps of a tile: its draws, as they were built for the
/// tile's bucket, and what the draws of each of its buffers share.
#[derive(Default)]
pub(crate) struct SymbolTile {
    text_rows: Option<FeatureRows>,
    icon_rows: Option<FeatureRows>,
    draws: Vec<SymbolDraw>,
    /// What the draws of the text, the icons and the SDF icons share, by
    /// [`SymbolType`]. Boxed so text-only and icon-only tiles only allocate
    /// the buffers they use.
    shared: [Option<Box<SharedVertices>>; 3],
}

/// The size of the texture `mesh` binds at `slot`, zero for none.
fn texture_size(res: &Resources<'_>, mesh: &Mesh, slot: TextureSlot) -> [f32; 2] {
    mesh.texture(res, slot).map_or([0.0, 0.0], |texture| {
        let size = res.texture_size(texture);
        [size.width as f32, size.height as f32]
    })
}

/// The tile bucket and dirty flags for refreshing draws.
struct RefreshCx<'a> {
    geometry: &'a BucketGeometry,
    bucket: &'a SymbolBucket,
    placed: Option<&'a SymbolPlacementState>,
    layer_id: &'a str,
    refresh: BucketChanges,
}

impl SymbolTile {
    /// Copies again what placement, sorting or feature state changed of the
    /// bucket into the tile's draws that show any symbols: into the vertices
    /// they share, once for the draws of each buffer, and their triangles.
    fn refresh(&mut self, res: &mut Resources<'_>, cx: &RefreshCx<'_>) {
        let has_variable_placement = cx.placed.is_some_and(|s| s.has_variable_placement);
        for draw in &mut self.draws {
            // This property can be set after the initial appearance of the
            // tile, as part of the layout process.
            draw.data.bucket_variable_placement = has_variable_placement;
        }
        if !cx.refresh.any() {
            return;
        }

        if cx.refresh.paint
            && let Some(paint) = cx.bucket.paint_properties.get(cx.layer_id)
        {
            if let Some(rows) = &self.text_rows {
                rows.update(res, &paint.text_binders.interleaved_vertex_buffer);
            }
            if let Some(rows) = &self.icon_rows {
                rows.update(res, &paint.icon_binders.interleaved_vertex_buffer);
            }
        }

        // The triangles changed for the draws that show no symbols
        // too, which update the shared index buffer in place once they show some.
        if cx.refresh.sort {
            for shared in self.shared.iter_mut().flatten() {
                for slot in shared.indexes.iter_mut().flatten() {
                    slot.dirty = true;
                }
            }
        }

        // What changed for each draw: nothing for one that shows no
        // symbols, and everything for one that showed none before.
        let mut changes = [BucketChanges::default(); 3];
        for draw in &mut self.draws {
            let buffer = draw.data.symbol_type.buffer(cx.bucket);
            let placed_buf = draw.data.symbol_type.placed_buffer(cx.placed);
            let was_visible = draw.visible;
            if cx.refresh.opacity || cx.refresh.sort {
                let opacities = placed_buf.map_or(&[][..], BufferPlacementState::opacity_attribute_data);
                draw.visible = buffer.segment_has_visible_vertices(opacities, draw.data.map_aligned, draw.data.segment);
            }
            draw.changes = match (draw.visible, was_visible) {
                (false, _) => BucketChanges::default(),
                (true, true) => cx.refresh,
                (true, false) => BucketChanges::ALL,
            };
            changes[draw.data.symbol_type as usize] |= draw.changes;
        }

        for (kind, shared) in
            [SymbolType::Text, SymbolType::IconRGBA, SymbolType::IconSDF].into_iter().zip(&mut self.shared)
        {
            if let Some(shared) = shared.as_mut().filter(|_| changes[kind as usize].any()) {
                shared.refresh(res, cx, kind.buffer(cx.bucket), kind.placed_buffer(cx.placed), changes[kind as usize]);
            }
        }

        for draw in &mut self.draws {
            let kind = draw.data.symbol_type;
            let draw_changes = std::mem::take(&mut draw.changes);
            let Some(shared) = self.shared[kind as usize].as_mut().filter(|_| draw_changes.any()) else {
                continue;
            };
            if draw.bound != shared.revision {
                draw.mesh.set_vertices(res, shared.vertices.bindings());
                draw.bound = shared.revision;
            }
            let buffer = kind.buffer(cx.bucket);
            let placed_buf = kind.placed_buffer(cx.placed);
            if draw_changes.sort {
                let (indexes, ranges) = shared.indexes(res, buffer, placed_buf, &draw.data);
                draw.mesh.replace_indexes(res, indexes, ranges);
            }
        }
    }
}

/// Sort key ordering visible symbol draws across all tiles in a frame.
#[derive(Clone, Copy)]
struct DrawOrderKey {
    sort_key: f32,
    is_text: bool,
    tile_id: UnwrappedTileID,
}

impl DrawOrderKey {
    /// At equal keys, text draws over icons, tiles follow `UnwrappedTileID`
    /// order, and draws within a tile keep their insertion order via stable sort.
    fn draw_order(&self, other: &Self) -> Ordering {
        compare_sort_keys(self.sort_key, other.sort_key)
            .then_with(|| (self.is_text, self.tile_id).cmp(&(other.is_text, other.tile_id)))
    }
}

/// One visible symbol draw indexed into `render_tiles` and its cached draws.
#[derive(Clone, Copy)]
struct OrderedDraw {
    key: DrawOrderKey,
    tile_index: usize,
    slot_index: usize,
    draw_index: usize,
}

/// Cached `(label_plane_matrix, coord_matrix)` pair for a given tile zoom and
/// alignment mode, reused across tiles sharing those parameters in `push_draws`.
#[derive(Clone, Copy)]
struct CachedSymbolMatrices {
    zoom: u8,
    alignment: LabelAlignment,
    identity_label_plane: bool,
    label_plane: [f32; 16],
    coord: [f32; 16],
}

/// Per-`push_draws` scratch holding values constant across a layer's tiles and
/// 1-entry caches for repeated `(z, alignment, identity_label_plane)` matrices,
/// per-bucket paint properties, and zoom-evaluated symbol sizes.
struct DrawUniformsCache<'l, 'b> {
    layer_id: &'l str,
    zoom: f32,
    zoom_f64: f64,
    pitched_scale: f32,
    map_gamma_scale: f32,
    text_translate: [f32; 2],
    text_translate_anchor: mln_style::types::TranslateAnchorType,
    icon_translate: [f32; 2],
    icon_translate_anchor: mln_style::types::TranslateAnchorType,
    matrices: Option<CachedSymbolMatrices>,
    paint_bucket: Option<(SimpleIdentity, &'b PaintProperties)>,
    size_cache: Option<(SimpleIdentity, bool, ZoomEvaluatedSize)>,
}

impl<'l, 'b> DrawUniformsCache<'l, 'b> {
    fn new(layer_id: &'l str, layer: &EvaluatedLayer, frame: &LayerFrame<'_>) -> Self {
        let state = frame.view;
        let evaluated = SymbolPaint::new(&layer.paint);
        Self {
            layer_id,
            zoom: state.zoom() as f32,
            zoom_f64: state.zoom(),
            pitched_scale: state.projection().map_aligned_scale(state) as f32,
            map_gamma_scale: (state.pitch().cos() * state.camera_to_center_distance()) as f32,
            text_translate: evaluated.text_translate(),
            text_translate_anchor: evaluated.text_translate_anchor(),
            icon_translate: evaluated.icon_translate(),
            icon_translate_anchor: evaluated.icon_translate_anchor(),
            matrices: None,
            paint_bucket: None,
            size_cache: None,
        }
    }

    fn paint_properties(&mut self, bucket_id: SimpleIdentity, bucket: &'b SymbolBucket) -> Option<&'b PaintProperties> {
        if let Some((cached_id, props)) = self.paint_bucket
            && cached_id == bucket_id
        {
            return Some(props);
        }
        let props = bucket.paint_properties.get(self.layer_id)?;
        self.paint_bucket = Some((bucket_id, props));
        Some(props)
    }

    fn size(&mut self, bucket_id: SimpleIdentity, bucket: &SymbolBucket, is_text: bool) -> ZoomEvaluatedSize {
        if let Some((cached_id, cached_is_text, size)) = self.size_cache
            && cached_id == bucket_id
            && cached_is_text == is_text
        {
            return size;
        }
        let binder = if is_text { &bucket.text_size_binder } else { &bucket.icon_size_binder };
        let size = binder.evaluate_for_zoom(self.zoom_f64);
        self.size_cache = Some((bucket_id, is_text, size));
        size
    }

    fn matrices(
        &mut self,
        tile_id: &UnwrappedTileID,
        alignment: LabelAlignment,
        identity_label_plane: bool,
        state: &mln_engine::camera::View,
    ) -> ([f32; 16], [f32; 16]) {
        let zoom = tile_id.canonical.z;
        if let Some(cached) = self.matrices
            && cached.zoom == zoom
            && cached.alignment == alignment
            && cached.identity_label_plane == identity_label_plane
        {
            return (cached.label_plane, cached.coord);
        }
        let pixels_to_tile_units = tile_id.pixels_to_tile_units(1.0, self.zoom);
        let label_plane = if identity_label_plane {
            DMat4::IDENTITY
        } else {
            label_plane_matrix(alignment, state, pixels_to_tile_units)
        }
        .as_mat4()
        .to_cols_array();
        let coord = gl_coord_matrix(alignment, state, pixels_to_tile_units).as_mat4().to_cols_array();
        self.matrices = Some(CachedSymbolMatrices { zoom, alignment, identity_label_plane, label_plane, coord });
        (label_plane, coord)
    }
}

pub(crate) struct RenderSymbolLayer {
    /// Scratch buffer for sorting visible draws across tiles each frame.
    ordered_draws: Vec<OrderedDraw>,

    /// The passes the layer's draws were built for.
    draws_passes: Passes,
}

/// Per-tile context passed to [`RenderSymbolLayer::collect_visible_draws`].
#[derive(Clone, Copy)]
struct CollectTile {
    unwrapped: UnwrappedTileID,
    tile_index: usize,
    slot_index: usize,
    stale_palette: bool,
}

impl RenderSymbolLayer {
    /// Records every visible draw of `cached` into `self.ordered_draws`,
    /// skipping line draws whose runs were all clipped offscreen and text draws
    /// whose palette layout no longer matches the current layer paint.
    fn collect_visible_draws(
        &mut self,
        cached: &SymbolTile,
        placed_state: Option<&SymbolPlacementState>,
        layer_id: &str,
        tile: CollectTile,
    ) {
        for (draw_index, draw) in cached.draws.iter().enumerate() {
            if !draw.visible || (tile.stale_palette && draw.data.symbol_type == SymbolType::Text) {
                continue;
            }
            if draw.data.along_line
                && draw.data.symbol_type.placed_buffer(placed_state).is_some_and(|b| b.is_all_clipped(layer_id))
            {
                continue;
            }
            self.ordered_draws.push(OrderedDraw {
                key: DrawOrderKey {
                    sort_key: draw.data.sort_key,
                    is_text: draw.data.symbol_type == SymbolType::Text,
                    tile_id: tile.unwrapped,
                },
                tile_index: tile.tile_index,
                slot_index: tile.slot_index,
                draw_index,
            });
        }
    }

    /// The blocks and the projection of `draw`, of `tile` and its `tile_data`,
    /// in `frame`, using `cache` to avoid redundant matrix/binder work across
    /// tiles.
    fn uniforms<'b>(
        cache: &mut DrawUniformsCache<'_, 'b>,
        tile: FrameTile<'b, RenderSymbolLayer>,
        tile_data: TileData<'b, RenderSymbolLayer>,
        draw: &SymbolDraw,
        frame: &LayerFrame<'_>,
        res: &Resources<'_>,
    ) -> Option<(SymbolDrawableUBO, ProjectionUBO)> {
        let state = frame.view;
        let bucket_id = tile_data.id();
        let bucket = tile_data.bucket;
        let paint_properties = cache.paint_properties(bucket_id, bucket)?;

        let data = &draw.data;
        let tile_id = tile.draw_id().to_unwrapped();
        let is_text = data.symbol_type == SymbolType::Text;

        let (translate, anchor) = if is_text {
            (cache.text_translate, cache.text_translate_anchor)
        } else {
            (cache.icon_translate, cache.icon_translate_anchor)
        };
        let projection = tile.base_projection_ubo(frame);
        // The translation stays out of the matrices on every projection: the
        // shader adds it to point anchors, and placement to the positions it
        // lays out (variable anchors, line labels), so it applies once.
        let tile_translation = RenderTile::tile_unit_translation(&tile_id, translate, anchor, state);

        let alignment = data.alignment;
        let along_line = data.along_line;
        let has_variable_placement =
            data.bucket_variable_placement && (is_text || data.text_fit != IconTextFitType::None);
        let gpu_variable_placement = has_variable_placement && is_text && uses_gpu_variable_anchors(bucket);
        let identity_label_plane = along_line || (has_variable_placement && !gpu_variable_placement);
        let (label_plane_matrix, coord_matrix) = cache.matrices(&tile_id, alignment, identity_label_plane, state);
        let gamma_scale = if alignment.pitch == Alignment::Map { cache.map_gamma_scale } else { 1.0 };

        // Line labels rotate as their placement projects them along their
        // lines (`reproject_line_labels`). Pitched point labels rotate with
        // the label plane matrix's projection. Unpitched point labels need
        // their rotation applied after projection.
        let rotate_in_shader =
            alignment.rotation == Alignment::Map && alignment.pitch == Alignment::Viewport && !along_line;

        let size = cache.size(bucket_id, bucket, is_text);
        let zoom = cache.zoom;

        let (fill_color_t, halo_color_t, opacity_t, halo_width_t, halo_blur_t) = if is_text {
            let b = &paint_properties.text_binders;
            (
                b.text_color.interpolation_factor(zoom),
                b.text_halo_color.interpolation_factor(zoom),
                b.text_opacity.interpolation_factor(zoom),
                b.text_halo_width.interpolation_factor(zoom),
                b.text_halo_blur.interpolation_factor(zoom),
            )
        } else {
            let b = &paint_properties.icon_binders;
            (
                b.icon_color.interpolation_factor(zoom),
                b.icon_halo_color.interpolation_factor(zoom),
                b.icon_opacity.interpolation_factor(zoom),
                b.icon_halo_width.interpolation_factor(zoom),
                b.icon_halo_blur.interpolation_factor(zoom),
            )
        };

        let palette = &paint_properties.text_binders;
        let drawable = SymbolDrawableUBO {
            label_plane_matrix,
            coord_matrix,
            texsize: texture_size(res, &draw.mesh, TEXTURE_SLOT),
            texsize_icon: texture_size(res, &draw.mesh, TEXTURE_ICON_SLOT),
            is_text_prop: i32::from(is_text),
            rotate_symbol: i32::from(rotate_in_shader),
            pitch_with_map: i32::from(alignment.pitch == Alignment::Map),
            size_stops: if size.kind.is_feature_constant() {
                0
            } else if size.kind.is_zoom_constant() {
                1
            } else {
                2
            },
            row_layout: data.row_layout,
            palette_layout: data.palette_layout,
            palette_1_t: palette.palette_1.interpolation_factor(zoom),
            palette_2_t: palette.palette_2.interpolation_factor(zoom),
            palette_3_t: palette.palette_3.interpolation_factor(zoom),
            is_offset: i32::from(data.is_offset),
            size_t: size.size_t,
            size: size.size,
            fill_color_t,
            halo_color_t,
            opacity_t,
            halo_width_t,
            halo_blur_t,
            is_along_line: i32::from(along_line),
            is_variable_anchor: if gpu_variable_placement { 2 } else { i32::from(has_variable_placement) },
            pitched_scale: cache.pitched_scale,
            translation: tile_translation,
            gamma_scale,
            draws_halo: i32::from(data.halo),
        };
        Some((drawable, projection))
    }

    /// Pushes into `out` the draws collected into `self.ordered_draws`, sorted
    /// across all tiles by [`DrawOrderKey::draw_order`] so icons group before
    /// text and `symbol-sort-key` holds across tile loads.
    fn push_draws(
        &mut self,
        cx: &mut PrepareCx<'_, '_, Self>,
        tiles: &[FrameTile<'_, RenderSymbolLayer>],
        passes: Passes,
        stands: bool,
        out: &mut Draws,
    ) {
        let layer_id = cx.base.style.base().id.as_str();
        let layer = &*cx.values.evaluated;
        let frame = cx.frame;
        let ground = frame.ground.as_deref().filter(|_| stands);
        let depth = ground.and_then(FrameGround::depth);
        let opaque = passes.contains(Pass::Opaque);

        self.ordered_draws.sort_by(|a, b| a.key.draw_order(&b.key));

        let mut cache = DrawUniformsCache::new(layer_id, layer, frame);
        for (rank, entry) in self.ordered_draws.iter().enumerate() {
            let Some(&tile) = tiles.get(entry.tile_index) else {
                continue;
            };
            let tile_id = tile.id();
            let Some(cached) = cx.tiles.get_at(entry.slot_index) else {
                continue;
            };
            let Some(draw) = cached.draws.get(entry.draw_index) else {
                continue;
            };
            let tile_data = tile.data();
            debug_assert!(tile_data.is_some());
            let Some((blocks, projection)) =
                tile_data.and_then(|tile_data| Self::uniforms(&mut cache, tile, tile_data, draw, frame, &cx.res))
            else {
                continue;
            };
            if let Some(depth) = depth {
                draw.mesh.set_texture(&mut cx.res, GROUND_DEPTH_SLOT, Some(depth));
            }
            let frame_draw = Draw { order: rank as i64, opaque, ..Draw::DEFAULT };
            draw.atlases.bind(&draw.mesh, &mut cx.res, frame);
            out.main().push_at(&draw.mesh, tile_id, &projection, frame_draw, blocks);
        }

        out.main().block(&props(SymbolPaint::new(&layer.paint)));
    }
}

/// The block that the frame's draws of a layer of the paint values
/// `evaluated` share.
fn props(evaluated: SymbolPaint<'_>) -> SymbolEvaluatedPropsUBO {
    SymbolEvaluatedPropsUBO {
        palette_1: evaluated.palette_color(0).uniform().to_linear_premultiplied(),
        palette_2: evaluated.palette_color(1).uniform().to_linear_premultiplied(),
        palette_3: evaluated.palette_color(2).uniform().to_linear_premultiplied(),
        text_fill_color: evaluated.text_color().uniform().to_premultiplied(),
        text_halo_color: evaluated.text_halo_color().uniform().to_premultiplied(),
        text_opacity: *evaluated.text_opacity().uniform(),
        text_halo_width: *evaluated.text_halo_width().uniform(),
        text_halo_blur: *evaluated.text_halo_blur().uniform(),
        lighting_mix: evaluated.symbol_lighting_mix().clamp(0.0, 1.0),
        icon_fill_color: evaluated.icon_color().uniform().to_premultiplied(),
        icon_halo_color: evaluated.icon_halo_color().uniform().to_premultiplied(),
        icon_opacity: *evaluated.icon_opacity().uniform(),
        icon_halo_width: *evaluated.icon_halo_width().uniform(),
        icon_halo_blur: *evaluated.icon_halo_blur().uniform(),
        pad2: 0.0,
    }
}

impl Layer for RenderSymbolLayer {
    type Style = Symbol;
    type Input = Features<SymbolTileLayout>;
    type Tile = SymbolTile;
    const RETAIN_DRAWS: bool = true;
    const CHECKS_KEEPS: bool = false;

    fn wants_update(&self, _values: &LayerValues) -> bool {
        false
    }

    /// Symbols draw the lower of two tiles' overlapping symbols over the
    /// higher's.
    const TILE_ORDER: TileOrder = TileOrder::ByY;

    /// Symbols fade out with the tiles they were placed on.
    const FADES_TILES: bool = true;
    const PLACES: bool = true;

    /// Over terrain, the symbols stand on the ground under their anchors,
    /// which placement gives them from the surface the frame drew, hide
    /// behind the ground in front, and are fogged as the ground at their
    /// anchors.
    const TERRAIN: OnTerrain = OnTerrain::Stands(GroundDepth::Occlusion);

    fn new(_values: &LayerValues) -> Self {
        RenderSymbolLayer { ordered_draws: Vec::new(), draws_passes: Passes::EMPTY }
    }

    fn evaluate(&mut self, cx: EvaluateCx<'_>) -> Evaluation {
        let evaluated = SymbolPaint::new(&cx.evaluated.paint);
        let shows = |color: DataDriven<'_, Color>, slot| {
            color.constant().unwrap_or_else(|| SYMBOL_PAINT_SCHEMA.default_value(slot)).alpha() > 0.0
        };
        let has_icon_opacity = shows(evaluated.icon_color(), paint_slots::ICON_COLOR)
            || shows(evaluated.icon_halo_color(), paint_slots::ICON_HALO_COLOR);
        let has_text_opacity = shows(evaluated.text_color(), paint_slots::TEXT_COLOR)
            || shows(evaluated.text_halo_color(), paint_slots::TEXT_HALO_COLOR);

        if (evaluated.icon_opacity().constant_or(&1.0) > 0.0 && has_icon_opacity)
            || (evaluated.text_opacity().constant_or(&1.0) > 0.0 && has_text_opacity)
        {
            Evaluation { lighting_mix: Some(evaluated.symbol_lighting_mix()), ..Evaluation::TRANSLUCENT }
        } else {
            Evaluation::NONE
        }
    }

    /// The text's shaders (plain SDF and mixed text/icon for color fonts or
    /// inline icons) and the icons', where the layer has them, of the variants
    /// that read the constant paint values from uniforms; the icons' of SDF
    /// icons too where the layer colors its icons.
    fn shaders(&self, cx: &mut ShadersCx<'_, '_>) {
        let layout = SymbolLayoutStyle::new(cx.values.style.layout());
        let has_text = !layout.text_field().is_undefined();
        let has_icon = !layout.icon_image().is_undefined();
        let sdf_icon = !is_undefined(&cx.values.transitioning, paint_slots::ICON_COLOR)
            || !is_undefined(&cx.values.transitioning, paint_slots::ICON_HALO_COLOR);
        let projection = cx.projection;
        let paint = &cx.values.evaluated.paint;
        if has_text {
            let uniforms = SymbolTextBinders::palette_uniforms(SymbolTextBinders::uniforms(paint));
            let source_only = SymbolTextBinders::source_rows_for(paint);
            for mixed in [false, true] {
                let program = SymbolType::Text.program(mixed, cx.res.caps());
                let key = cx.res.shader_key(program, uniforms, projection);
                cx.add(row_shader(key, source_only));
            }
        }
        if has_icon {
            let uniforms = SymbolIconBinders::uniforms(paint);
            let source_only = SymbolIconBinders::source_rows_for(paint);
            let key = cx.res.shader_key(SymbolType::IconRGBA.program(false, cx.res.caps()), uniforms, projection);
            cx.add(row_shader(key, source_only));
            if sdf_icon {
                let key = cx.res.shader_key(SymbolType::IconSDF.program(false, cx.res.caps()), uniforms, projection);
                cx.add(row_shader(key, source_only));
            }
        }
    }

    /// Pushes the frame's draws of the layer: builds draws for tiles without
    /// cached draws, refreshes cached tiles when their bucket or placement
    /// changed, and emits all visible draws sorted across tiles.
    fn prepare(
        &mut self,
        cx: &mut PrepareCx<'_, '_, Self>,
        render_tiles: &[FrameTile<'_, RenderSymbolLayer>],
        out: &mut Draws,
    ) {
        /// The atlases' textures given to one tile's draws.
        #[derive(Default)]
        struct TileAtlases {
            text: Option<AtlasBinding>,
            /// The icons', which filter as they turn: of those that don't
            /// turn with the map, and of those that do.
            icons: [Option<AtlasBinding>; 2],
        }

        let transform = cx.frame.view;
        let passes = cx.base.passes();
        if passes != self.draws_passes {
            cx.tiles.clear();
            self.draws_passes = passes;
        }

        let layer = &*cx.values.evaluated;
        let layout = SymbolLayoutStyle::new(cx.values.style.layout());
        let sort_features_by_key = layout.symbol_sort_key().is_expression();
        let constant_sort_key = layout.symbol_sort_key().is_constant();
        let projection = cx.base.projection_variant;
        let is_offset = !layout.icon_offset().is_undefined();
        let color_mode =
            if passes.contains(Pass::Translucent) { ColorMode::alpha_blended() } else { ColorMode::unblended() };
        let placement = cx.placement::<SymbolPlacement>();
        let layer_id = cx.base.style.base().id.as_str();
        self.ordered_draws.clear();

        for (tile_index, tile) in render_tiles.iter().enumerate() {
            let tile_id = tile.id();
            let Some(mut entry) = cx.tiles.entry(&tile_id) else {
                continue;
            };
            let slot_index = entry.index();

            let render_data = tile.data_for_any_pass(passes);
            let Some(render_data) = render_data else {
                entry.set(None);
                continue;
            };
            let bucket = render_data.bucket;
            let refresh = entry.take_changes();
            // Until replacement tiles arrive, a channel can point at a different
            // index or still read a uniform that has moved to a feature row.
            let stale_palette =
                bucket.text_images == TextImages::FixedColor && !std::ptr::eq(render_data.layer, layer) && {
                    let old = SymbolPaint::new(&render_data.layer.paint).text_override_colors();
                    let new = SymbolPaint::new(&layer.paint).text_override_colors();
                    old.keys().ne(new.keys()) || !old.raw().non_constant_keys_eq(new.raw())
                };

            let placed = placement.and_then(|p| p.bucket_state(render_data.id(), tile_id.wrap));

            // A tile the layer keeps draws of refreshes them in place using the
            // already-resolved entry (no second `cx.tiles` lookup).
            if let Some(cached) = entry.get_mut().filter(|cached| !cached.draws.is_empty()) {
                let has_paint = bucket.paint_properties.contains_key(layer_id);
                debug_assert!(has_paint);
                if !has_paint {
                    continue;
                }
                let refresh_cx = RefreshCx { geometry: render_data.geometry(), bucket, placed, layer_id, refresh };
                cached.refresh(&mut cx.res, &refresh_cx);
                self.collect_visible_draws(
                    cached,
                    placed,
                    layer_id,
                    CollectTile { unwrapped: tile.render_tile().id(), tile_index, slot_index, stale_palette },
                );
                continue;
            }

            let Some(bucket_paint_properties) = bucket.paint_properties.get(layer_id) else {
                debug_assert!(false, "symbol bucket missing paint properties for {layer_id}");
                continue;
            };
            entry.set(None);

            // Defer allocating GPU buffers and meshes while every symbol in
            // this tile is hidden or clipped offscreen; it will be built on
            // the first frame any symbol becomes visible.
            if let Some(placed) = placed {
                let along_line = bucket.layout().symbol_placement() != SymbolPlacementType::Point;
                let text_along_line =
                    along_line && bucket.layout().text_rotation_alignment() != TextRotationAlignmentType::Viewport;
                let buf_invisible = |buf: &Buffer, state: &BufferPlacementState, pure_line: bool| {
                    !buf.has_triangles()
                        || (!state.opacity_attribute_data.is_empty()
                            && (state.all_hidden || (pure_line && state.is_all_clipped(layer_id))))
                };
                if buf_invisible(&bucket.text, &placed.text, text_along_line)
                    && buf_invisible(
                        &bucket.icon,
                        &placed.icon,
                        along_line && bucket.icon.triangles.segments.is_empty(),
                    )
                    && buf_invisible(
                        &bucket.sdf_icon,
                        &placed.sdf_icon,
                        along_line && bucket.sdf_icon.triangles.segments.is_empty(),
                    )
                {
                    continue;
                }
            }

            let evaluated = SymbolPaint::new(&render_data.layer.paint);
            let bucket_layout = bucket.layout();
            let atlases = render_data.atlas_textures();

            // A bucket laid out before a layout change can still have the
            // previous sort-key expression until it is rebuilt.
            let sort_segments =
                sort_features_by_key || (constant_sort_key && !bucket.layout().symbol_sort_key().is_constant());
            let mut tile_groups: Vec<(SymbolType, bool, f32, Option<usize>)> = Vec::new();
            let mut collect = |buffer: &Buffer, kind: SymbolType| {
                // Icons of both alignments draw each segment of either apart,
                // in the order of their vertices, which is the order of the
                // features.
                if sort_segments || buffer.mixes_alignments() {
                    let mut segments: Vec<(bool, usize, &SegmentBase)> = [false, true]
                        .into_iter()
                        .flat_map(|map_aligned| {
                            let segments = buffer.triangles(map_aligned).segments.iter().enumerate();
                            segments.map(move |(i, segment)| (map_aligned, i, segment))
                        })
                        .collect();
                    segments.sort_by_key(|(_, _, segment)| segment.vertex_offset);
                    for (map_aligned, i, segment) in segments {
                        let sort_key = if sort_segments || constant_sort_key { segment.sort_key } else { 0.0 };
                        tile_groups.push((kind, map_aligned, sort_key, Some(i)));
                    }
                } else if let Some((map_aligned, first)) = [false, true].into_iter().find_map(|map_aligned| {
                    buffer.triangles(map_aligned).segments.first().map(|first| (map_aligned, first))
                }) {
                    let sort_key = if constant_sort_key { first.sort_key } else { 0.0 };
                    tile_groups.push((kind, map_aligned, sort_key, None));
                }
            };

            if atlases.icon().is_some() {
                collect(&bucket.icon, SymbolType::IconRGBA);
                collect(&bucket.sdf_icon, SymbolType::IconSDF);
            }
            if atlases.glyph().is_some() {
                collect(&bucket.text, SymbolType::Text);
            }

            let text_halo = evaluated.text_halo_color().constant_or(&Color::black()).alpha() > 0.0
                && evaluated.text_halo_width().constant_or(&1.0) != 0.0;
            let text_fill = evaluated.text_color().constant_or(&Color::black()).alpha() > 0.0
                || bucket.text_images == TextImages::FixedColor;
            let icon_halo = evaluated.icon_halo_color().constant_or(&Color::black()).alpha() > 0.0
                && evaluated.icon_halo_width().constant_or(&1.0) != 0.0;
            let icon_fill = evaluated.icon_color().constant_or(&Color::black()).alpha() > 0.0;
            let has_variable_placement = placed.is_some_and(|p| p.has_variable_placement);

            let mut tile_atlases = TileAtlases::default();
            let mut cached = SymbolTile::default();
            for (kind, map_aligned, sort_key, segment) in tile_groups {
                let is_text = kind == SymbolType::Text;
                let sdf_icons = kind == SymbolType::IconSDF;
                let (halo, fill) = if is_text {
                    (text_halo, text_fill)
                } else if sdf_icons {
                    (icon_halo, icon_fill)
                } else {
                    (false, true)
                };
                if !halo && !fill {
                    continue;
                }

                let buffer = kind.buffer(bucket);
                let placed_buf = kind.placed_buffer(placed);
                let triangles = buffer.triangles(map_aligned);
                let indexes_slice = placed_buf.map_or(&triangles.indexes[..], |p| p.indexes(buffer, map_aligned));
                if indexes_slice.is_empty() {
                    continue;
                }
                let opacities = placed_buf.map_or(&[][..], BufferPlacementState::opacity_attribute_data);
                let visible = buffer.segment_has_visible_vertices(opacities, map_aligned, segment);

                let values = if is_text {
                    text_property_values(bucket_layout)
                } else {
                    icon_property_values(bucket_layout, if map_aligned { Alignment::Map } else { Alignment::Viewport })
                };

                let SymbolTile { draws, shared, text_rows, icon_rows } = &mut cached;
                let rows = if is_text { text_rows } else { icon_rows };
                let slot = &mut shared[kind as usize];
                let shared = if let Some(shared) = slot {
                    shared
                } else {
                    let program = kind.program(bucket.text_images != TextImages::None, cx.res.caps());
                    let (uniforms, source_only, row_layout, palette_layout, values) = if is_text {
                        let b = &bucket_paint_properties.text_binders;
                        let uniforms = SymbolTextBinders::palette_uniforms(b.row_uniforms(evaluated.raw()));
                        (
                            uniforms,
                            b.source_rows(),
                            b.row_layout(),
                            b.palette_layout(uniforms),
                            &b.interleaved_vertex_buffer,
                        )
                    } else {
                        let b = &bucket_paint_properties.icon_binders;
                        (
                            b.row_uniforms(evaluated.raw()),
                            b.source_rows(),
                            b.row_layout(),
                            0,
                            &b.interleaved_vertex_buffer,
                        )
                    };
                    let shader = row_shader(cx.res.shader_key(program, uniforms, projection), source_only);
                    let indexed = shader.includes(Variants::PerVertex);
                    let geometry = render_data.geometry();
                    if indexed && rows.is_none() {
                        *rows = FeatureRows::upload(&mut cx.res, geometry, values);
                        if rows.is_none() {
                            continue;
                        }
                    }
                    let Some(vertices) =
                        SymbolVertices::new(&mut cx.res, geometry, buffer, placed_buf, layer_id, indexed)
                    else {
                        continue;
                    };
                    slot.insert(Box::new(SharedVertices {
                        vertices,
                        shader,
                        row_layout,
                        palette_layout,
                        indexes: [None, None],
                        revision: 0,
                    }))
                };

                let draw_atlases = if is_text {
                    tile_atlases.text.get_or_insert_with(|| {
                        let text_size_is_zoom_constant = bucket.text_images < TextImages::Foreground
                            && bucket.text_size_binder.evaluate_for_zoom(transform.zoom()).kind.is_zoom_constant();
                        AtlasBinding::text(
                            atlases,
                            TEXTURE_ICON_SLOT,
                            TEXTURE_SLOT,
                            values.alignment.rotation,
                            text_size_is_zoom_constant,
                        )
                    })
                } else {
                    tile_atlases.icons[usize::from(map_aligned)].get_or_insert_with(|| {
                        let icon_scaled =
                            bucket_layout.icon_size().constant_or(&1.0) != 1.0 || bucket.icons_need_linear;
                        AtlasBinding::icon(
                            atlases,
                            TEXTURE_ICON_SLOT,
                            TEXTURE_SLOT,
                            values.alignment.rotation,
                            sdf_icons || icon_scaled,
                        )
                    })
                };

                let segments = match segment {
                    Some(i) => triangles.segments.get(i..=i).unwrap_or_default(),
                    None => &triangles.segments,
                };
                // A draw's instances keep its halos under its fills only within
                // one draw call, which draws one segment, so the halos and the
                // fills of several segments draw apart, all halos first.
                let halo_and_fill: &[(bool, bool)] =
                    if halo && fill && segments.len() > 1 { &[(true, false), (false, true)] } else { &[(halo, fill)] };
                for &(halo, fill) in halo_and_fill {
                    let data = SymbolDrawData {
                        halo,
                        fill,
                        bucket_variable_placement: has_variable_placement,
                        row_layout: shared.row_layout,
                        palette_layout: shared.palette_layout,
                        symbol_type: kind,
                        alignment: values.alignment,
                        along_line: values.along_line,
                        text_fit: bucket_layout.icon_text_fit(),
                        is_offset,
                        map_aligned,
                        segment,
                        sort_key,
                    };
                    let res = &mut cx.res;
                    let shader = shared.shader.clone();
                    let textures = draw_atlases.textures(&shader);
                    let (indexes, ranges) = shared.indexes(res, buffer, placed_buf, &data);
                    let mesh = res.mesh(MeshDesc {
                        shader,
                        color_mode,
                        cull_face_mode: CullFaceMode::disabled(),
                        mode: DrawMode::Triangles(),
                        vertices: shared.vertices.bindings().cloned().collect(),
                        vertex_count: buffer.attribute_data.len(),
                        instances: None,
                        indexes,
                        ranges,
                        textures,
                    });
                    if shared.shader.includes(Variants::PerVertex)
                        && let Some(rows) = rows.as_ref()
                    {
                        rows.bind(res, &mesh, ROW_BUFFER, ROW_TEXTURE);
                    }
                    let atlases = draw_atlases.clone();
                    let bound = shared.revision;
                    draws.push(SymbolDraw { mesh, atlases, data, visible, bound, changes: BucketChanges::default() });
                }
            }

            if !cached.draws.is_empty() {
                self.collect_visible_draws(
                    &cached,
                    placed,
                    layer_id,
                    CollectTile { unwrapped: tile.render_tile().id(), tile_index, slot_index, stale_palette },
                );
                entry.set(Some(cached));
            }
        }

        self.push_draws(cx, render_tiles, passes, projection.stands(), out);
    }
}

#[cfg(test)]
mod tests {
    use std::cmp::Ordering::{Equal, Less};

    use super::*;

    fn key(sort_key: f32, is_text: bool, x: i64) -> DrawOrderKey {
        DrawOrderKey { sort_key, is_text, tile_id: UnwrappedTileID::new(1, x, 0) }
    }

    #[test]
    fn both_icon_kinds_have_the_same_draw_order_relative_to_other_tiles() {
        let plain = key(5.0, false, 0);
        let sdf = key(5.0, false, 0);
        let next = key(5.0, false, 1);
        assert_eq!(plain.draw_order(&sdf), Equal);
        assert_eq!(plain.draw_order(&next), Less);
        assert_eq!(sdf.draw_order(&next), Less);
        assert_eq!(next.draw_order(&key(5.0, true, 0)), Less);
    }

    #[test]
    fn draw_order_puts_nan_first_and_treats_both_zeros_as_equal() {
        let first = key(f32::NAN, true, 1);
        let zero = key(0.0, false, 0);
        assert_eq!(first.draw_order(&zero), Less);
        assert_eq!(zero.draw_order(&key(-0.0, false, 0)), Equal);
    }

    #[test]
    fn cross_tile_sort_groups_all_icons_before_text_regardless_of_arrival_order() {
        // Tiles arriving on different frames with no explicit symbol-sort-key
        // still draw all icons before all text.
        let mut draws = [
            (key(0.0, false, 2), "t2_icon"),
            (key(0.0, true, 2), "t2_text"),
            (key(0.0, false, 0), "t0_icon"),
            (key(0.0, true, 0), "t0_text"),
            (key(0.0, false, 1), "t1_icon"),
            (key(0.0, true, 1), "t1_text"),
        ];
        draws.sort_by(|a, b| a.0.draw_order(&b.0));
        let names: Vec<&str> = draws.iter().map(|(_, name)| *name).collect();
        assert_eq!(names, ["t0_icon", "t1_icon", "t2_icon", "t0_text", "t1_text", "t2_text"]);
    }
}
