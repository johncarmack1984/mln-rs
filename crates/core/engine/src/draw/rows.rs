//! A bucket stores data-driven paint once per feature. A vertex selects a
//! row by index. The row is read from a storage buffer where supported,
//! otherwise from an unfiltered RGBA32F texture.

use mln_gfx::gpu::TextureFormat;
use mln_gfx::shaders::bindings::{TextureSlot, VerticesBinding};
use mln_gfx::texture2d::SamplerState;
use mln_gfx::types::{TextureFilterType, TextureWrapType};

use crate::draw::{Mesh, Resources, Texture, VertexBuffer};
use crate::layer::binders::InterleavedVertexBuffer;
use crate::layer::bucket_geometry::{BucketGeometry, bucket_vertices, row_texture};

/// Byte alignment of a whole RGBA32F texel.
pub const ROW_ALIGNMENT: usize = 16;
/// The shaders split a linear texel index at bit 10.
const ROW_TEXELS: usize = 1 << 10;

/// The row of a vertex's feature in its bucket's rows.
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub struct FeatureRowVertex {
    pub row: u32,
}

crate::vertex_attributes!(FeatureRowVertex { row => "feature": UInt });

/// How a program samples the rows' texture: texel by texel.
pub(crate) const ROW_SAMPLER: SamplerState = SamplerState {
    compare: None,
    filter: TextureFilterType::Nearest,
    wrap_u: TextureWrapType::Clamp,
    wrap_v: TextureWrapType::Clamp,
    max_anisotropy: 1,
    mipmapped: false,
};

/// The texels of the rows' texture of `texels`, a layer's rows, and its
/// size: [`ROW_TEXELS`] a line, with the last line padded.
pub(crate) fn row_texels(mut texels: Vec<u8>) -> (Vec<u8>, mln_gfx::Size) {
    let count = texels.len().div_ceil(ROW_ALIGNMENT).max(1);
    let width = count.min(ROW_TEXELS);
    let height = count.div_ceil(ROW_TEXELS);
    texels.resize(width * height * ROW_ALIGNMENT, 0);
    (texels, mln_gfx::Size::new(width as u32, height as u32))
}

/// The GPU data shared by the meshes of a layer in one tile.
pub enum FeatureRows {
    Buffer(VertexBuffer),
    Texture(Texture),
}

impl FeatureRows {
    /// Reuses the bucket's upload for static paint. Animated and state-dependent paint
    /// stays in the bucket for the next edit.
    pub fn upload(res: &mut Resources<'_>, geometry: &BucketGeometry, rows: &InterleavedVertexBuffer) -> Option<Self> {
        if rows.stride == 0 || rows.vertex_count == 0 {
            return None;
        }
        let values = &rows.shared_vertex_vector;
        if res.caps().binds_vertex_buffers() {
            return if values.is_moved() {
                bucket_vertices(geometry, values).map(Self::Buffer)
            } else {
                Some(Self::Buffer(res.dynamic_vertices(&values.data())))
            };
        }
        if values.is_moved() {
            return row_texture(geometry, rows).map(Self::Texture);
        }
        let texture = Self::Texture(res.texture(TextureFormat::Rgba32Float, ROW_SAMPLER));
        texture.update(res, rows);
        Some(texture)
    }

    /// Updates dynamic rows without replacing the resource shared
    /// by the tile's meshes. The buffer upload compares the old values and
    /// writes only the changed span.
    pub fn update(&self, res: &mut Resources<'_>, rows: &InterleavedVertexBuffer) {
        if rows.shared_vertex_vector.is_moved() {
            return;
        }
        let values = rows.shared_vertex_vector.data();
        match self {
            Self::Buffer(buffer) if res.caps().binds_vertex_buffers() => {
                if !res.update_vertices(buffer, &values) {
                    res.fail("An update changed the number of paint rows".into());
                }
            }
            Self::Texture(texture) if !res.caps().binds_vertex_buffers() => {
                let (texels, size) = row_texels(values.into_owned());
                if let Err(error) = res.write_texture(texture, &texels, size) {
                    res.fail(format!("couldn't write feature rows: {error}"));
                }
            }
            _ => {}
        }
    }

    pub fn bind(&self, res: &mut Resources<'_>, mesh: &Mesh, buffer: VerticesBinding, slot: TextureSlot) {
        match self {
            Self::Buffer(vertices) if res.caps().binds_vertex_buffers() => {
                mesh.read_as_storage(res, buffer, Some(vertices.clone()));
            }
            Self::Texture(texture) if !res.caps().binds_vertex_buffers() => mesh.set_texture(res, slot, Some(texture)),
            _ => {}
        }
    }
}
