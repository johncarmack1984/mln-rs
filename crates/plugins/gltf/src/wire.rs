//! Binary transfer layouts shared between tile/resource workers and the render
//! thread for `org.maplibre.mlnrs.plugin.gltf`.

use bytemuck::{Pod, Zeroable};
use mln_plugin::{PointI16, SamplerState, TextureFilter, TextureWrap};

/// glTF material alpha modes encoded in [`DecodedPrimitive::alpha_mode`].
pub(crate) const ALPHA_MODE_OPAQUE: u8 = 0;
pub(crate) const ALPHA_MODE_MASK: u8 = 1;
pub(crate) const ALPHA_MODE_BLEND: u8 = 2;

/// Sentinel [`DecodedPrimitive::image_index`] when a primitive has no base-color texture.
pub(crate) const NO_IMAGE: u32 = u32::MAX;

/// Sentinel [`DecodedPrimitive::material_name_index`] when a primitive's material is unnamed.
pub(crate) const NO_MATERIAL_NAME: u32 = u32::MAX;

/// Packed sampler flags in [`DecodedPrimitive::sampler_flags`].
pub(crate) const SAMPLER_NEAREST: u32 = 1 << 0;
pub(crate) const SAMPLER_CLAMP_U: u32 = 1 << 1;
pub(crate) const SAMPLER_CLAMP_V: u32 = 1 << 2;

/// Resource buffer slot indices emitted by `LayerPlugin::decode_resource`.
pub(crate) const BUFFER_PRIMITIVES: usize = 0;
pub(crate) const BUFFER_VERTICES: usize = 1;
pub(crate) const BUFFER_INDICES: usize = 2;
pub(crate) const BUFFER_BOUNDS: usize = 3;
pub(crate) const BUFFER_MATERIAL_NAMES: usize = 4;

/// Local-space vertical and radial bounds of a decoded glTF model in meters
/// (`+Y` up), used to fit conservative shadow-slab elevations once loaded.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub(crate) struct ModelBounds {
    /// Minimum local `Y` coordinate across all baked vertices.
    pub(crate) min_y: f32,
    /// Maximum local `Y` coordinate across all baked vertices.
    pub(crate) max_y: f32,
    /// Maximum Euclidean distance from the model origin across all baked
    /// vertices (rotation-invariant vertical reach under arbitrary pitch/roll).
    pub(crate) max_radius: f32,
}

impl ModelBounds {
    #[must_use]
    pub(crate) fn from_vertices(vertices: &[ModelVertex]) -> Self {
        let mut min_y = f32::INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        let mut max_r2 = 0.0_f32;
        for v in vertices {
            let [x, y, z, _] = v.pos_u;
            if x.is_finite() && y.is_finite() && z.is_finite() {
                min_y = min_y.min(y);
                max_y = max_y.max(y);
                max_r2 = max_r2.max(x * x + y * y + z * z);
            }
        }
        if min_y.is_finite() && max_y.is_finite() {
            Self { min_y, max_y, max_radius: max_r2.sqrt() }
        } else {
            Self::default()
        }
    }
}

/// Baked per-vertex attributes of a decoded glTF model in glTF local space
/// (right-handed, `+Y` up, `+Z` forward, meters). The texture coordinate
/// shares the position's and normal's attributes, which keeps the program
/// within the host's attribute limit.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub(crate) struct ModelVertex {
    /// `xyz` = position, `w` = texture coordinate u.
    pub(crate) pos_u: [f32; 4],
    /// `xyz` = normal, `w` = texture coordinate v.
    pub(crate) normal_v: [f32; 4],
    /// Linear RGBA8 vertex color (`[255, 255, 255, 255]` when `COLOR_0` is absent).
    pub(crate) color: [u8; 4],
}

impl ModelVertex {
    pub(crate) const fn new(pos: [f32; 3], normal: [f32; 3], [u, v]: [f32; 2], color: [u8; 4]) -> Self {
        Self { pos_u: [pos[0], pos[1], pos[2], u], normal_v: [normal[0], normal[1], normal[2], v], color }
    }

    #[cfg(test)]
    pub(crate) const fn pos(&self) -> [f32; 3] {
        [self.pos_u[0], self.pos_u[1], self.pos_u[2]]
    }

    #[cfg(test)]
    pub(crate) const fn normal(&self) -> [f32; 3] {
        [self.normal_v[0], self.normal_v[1], self.normal_v[2]]
    }
}

/// One model placed in a tile, as its instance buffer holds it: the anchor and
/// the projection's 2D ground frame there.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub(crate) struct ModelInstance {
    /// Anchor position in tile units (`[0, 8192)`).
    pub(crate) anchor: [i16; 2],
    /// The tile-unit vectors that a meter east (`xy`) and a meter north (`zw`)
    /// span at the anchor.
    pub(crate) ground_frame: [f32; 4],
}

const _: () = assert!(size_of::<ModelInstance>() == 20);

/// Metadata for one draw-ready primitive slice inside a decoded model's shared
/// vertex and index buffers.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub(crate) struct DecodedPrimitive {
    /// Linear RGBA base color factor from `pbrMetallicRoughness.baseColorFactor`.
    pub(crate) base_color_factor: [f32; 4],
    /// Linear RGB emissive factor from `material.emissiveFactor`.
    pub(crate) emissive_factor: [f32; 3],
    /// Alpha test threshold for [`ALPHA_MODE_MASK`].
    pub(crate) alpha_cutoff: f32,
    /// First vertex in [`BUFFER_VERTICES`] (used as `DrawRange::base_vertex`).
    pub(crate) first_vertex: u32,
    /// Number of vertices belonging to this primitive chunk.
    pub(crate) vertex_count: u32,
    /// First index in [`BUFFER_INDICES`] (`DrawRange::first_index`).
    pub(crate) first_index: u32,
    /// Number of triangle indices (`DrawRange::index_count`).
    pub(crate) index_count: u32,
    /// Index into `LoadedResource::image`, or [`NO_IMAGE`] when untextured.
    pub(crate) image_index: u32,
    /// Bitmask of `SAMPLER_*` flags.
    pub(crate) sampler_flags: u32,
    /// `ALPHA_MODE_OPAQUE`, `ALPHA_MODE_MASK`, or `ALPHA_MODE_BLEND`.
    pub(crate) alpha_mode: u8,
    /// Non-zero when `material.doubleSided` is true.
    pub(crate) double_sided: u8,
    /// Non-zero when `KHR_materials_unlit` is present on the material.
    pub(crate) unlit: u8,
    pub(crate) pad: u8,
    /// Index into [`BUFFER_MATERIAL_NAMES`], or [`NO_MATERIAL_NAME`] when unnamed.
    pub(crate) material_name_index: u32,
}

impl DecodedPrimitive {
    #[must_use]
    pub(crate) const fn sampler_state(&self) -> SamplerState {
        SamplerState {
            filter: if (self.sampler_flags & SAMPLER_NEAREST) != 0 {
                TextureFilter::Nearest
            } else {
                TextureFilter::Linear
            },
            wrap_u: if (self.sampler_flags & SAMPLER_CLAMP_U) != 0 { TextureWrap::Clamp } else { TextureWrap::Repeat },
            wrap_v: if (self.sampler_flags & SAMPLER_CLAMP_V) != 0 { TextureWrap::Clamp } else { TextureWrap::Repeat },
            max_anisotropy: 1,
            mipmapped: false,
        }
    }

    #[must_use]
    pub(crate) const fn has_texture(&self) -> bool {
        self.image_index != NO_IMAGE
    }
}

/// One contiguous run of tile instances sharing a single draw resource index.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub(crate) struct ResourceGroup {
    pub(crate) resource_idx: u32,
    pub(crate) first_instance: u32,
    pub(crate) instance_count: u32,
}

/// Encodes per-tile resource groups and instance anchors into `TileGeometry` metadata.
pub(crate) fn encode_tile_metadata(groups: &[ResourceGroup], anchors: &[PointI16]) -> Vec<u8> {
    let group_bytes = size_of_val(groups);
    let anchor_bytes = size_of_val(anchors);
    let mut out = Vec::with_capacity(4 + group_bytes + anchor_bytes);
    out.extend_from_slice(&(groups.len() as u32).to_le_bytes());
    for g in groups {
        out.extend_from_slice(&g.resource_idx.to_le_bytes());
        out.extend_from_slice(&g.first_instance.to_le_bytes());
        out.extend_from_slice(&g.instance_count.to_le_bytes());
    }
    for a in anchors {
        out.extend_from_slice(&a.x.to_le_bytes());
        out.extend_from_slice(&a.y.to_le_bytes());
    }
    out
}

/// Iterates per-tile resource groups from `TileGeometry` metadata without
/// allocating. Yields nothing if `bytes` is malformed or truncated.
pub(crate) fn decode_tile_groups(bytes: &[u8]) -> impl Iterator<Item = ResourceGroup> + '_ {
    let group_slice = bytes
        .split_at_checked(4)
        .and_then(|(header, rest)| {
            let count = u32::from_le_bytes([header[0], header[1], header[2], header[3]]) as usize;
            let group_bytes = count.checked_mul(12)?;
            rest.get(..group_bytes)
        })
        .unwrap_or(&[]);
    group_slice.as_chunks::<12>().0.iter().map(|chunk| ResourceGroup {
        resource_idx: u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]),
        first_instance: u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]),
        instance_count: u32::from_le_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]),
    })
}

/// Decodes [`ModelBounds`] from worker buffer 3 safely.
pub(crate) fn decode_bounds(bytes: &[u8]) -> Option<ModelBounds> {
    (bytes.len() == size_of::<ModelBounds>()).then(|| bytemuck::pod_read_unaligned(bytes))
}

/// Decodes per-tile resource groups and instance anchors from `TileGeometry` metadata.
///
/// Returns empty slices if `bytes` is malformed or truncated.
pub(crate) fn decode_tile_metadata(bytes: &[u8]) -> (Vec<ResourceGroup>, Vec<PointI16>) {
    let Some((header, rest)) = bytes.split_at_checked(4) else {
        return (Vec::new(), Vec::new());
    };
    let group_count = u32::from_le_bytes([header[0], header[1], header[2], header[3]]) as usize;
    let Some(group_bytes) = group_count.checked_mul(12) else {
        return (Vec::new(), Vec::new());
    };
    let Some((group_slice, anchor_slice)) = rest.split_at_checked(group_bytes) else {
        return (Vec::new(), Vec::new());
    };
    let mut groups = Vec::with_capacity(group_count);
    for chunk in group_slice.as_chunks::<12>().0 {
        groups.push(ResourceGroup {
            resource_idx: u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]),
            first_instance: u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]),
            instance_count: u32::from_le_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]),
        });
    }
    let anchor_count = anchor_slice.len() / 4;
    let mut anchors = Vec::with_capacity(anchor_count);
    for chunk in anchor_slice.as_chunks::<4>().0 {
        anchors.push(PointI16::new(i16::from_le_bytes([chunk[0], chunk[1]]), i16::from_le_bytes([chunk[2], chunk[3]])));
    }
    (groups, anchors)
}

/// Reads a slice of [`DecodedPrimitive`] entries from worker buffer 0 safely.
pub(crate) fn decode_primitives(bytes: &[u8]) -> Vec<DecodedPrimitive> {
    const STRIDE: usize = size_of::<DecodedPrimitive>();
    if !bytes.len().is_multiple_of(STRIDE) {
        return Vec::new();
    }
    bytes.as_chunks::<STRIDE>().0.iter().map(|chunk| bytemuck::pod_read_unaligned(chunk)).collect()
}

/// Reads `u16` indices from worker buffer 2 safely.
pub(crate) fn decode_indices(bytes: &[u8]) -> Vec<u16> {
    if !bytes.len().is_multiple_of(2) {
        return Vec::new();
    }
    bytes.as_chunks::<2>().0.iter().map(|chunk| u16::from_le_bytes(*chunk)).collect()
}

/// Encodes a model's deduplicated material name table into worker buffer 4.
pub(crate) fn encode_material_names(names: &[String]) -> Vec<u8> {
    let total: usize = 4 + names.iter().map(|n| 4 + n.len()).sum::<usize>();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(&(names.len() as u32).to_le_bytes());
    for name in names {
        out.extend_from_slice(&(name.len() as u32).to_le_bytes());
        out.extend_from_slice(name.as_bytes());
    }
    out
}

/// Decodes a model's material name table from worker buffer 4 safely.
/// Returns an empty vector if `bytes` is malformed or truncated.
pub(crate) fn decode_material_names(bytes: &[u8]) -> Vec<String> {
    let Some((header, mut rest)) = bytes.split_at_checked(4) else {
        return Vec::new();
    };
    let count = u32::from_le_bytes([header[0], header[1], header[2], header[3]]) as usize;
    let mut out = Vec::with_capacity(count.min(rest.len() / 4));
    for _ in 0..count {
        let Some((len_bytes, after_len)) = rest.split_at_checked(4) else {
            return Vec::new();
        };
        let len = u32::from_le_bytes([len_bytes[0], len_bytes[1], len_bytes[2], len_bytes[3]]) as usize;
        let Some((str_bytes, after_str)) = after_len.split_at_checked(len) else {
            return Vec::new();
        };
        let Ok(name) = core::str::from_utf8(str_bytes) else {
            return Vec::new();
        };
        out.push(name.to_owned());
        rest = after_str;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tile_metadata_round_trips() {
        let groups = vec![
            ResourceGroup { resource_idx: 0, first_instance: 0, instance_count: 2 },
            ResourceGroup { resource_idx: 3, first_instance: 2, instance_count: 1 },
        ];
        let anchors = vec![PointI16::new(100, 200), PointI16::new(-50, 4096), PointI16::new(8191, 0)];
        let encoded = encode_tile_metadata(&groups, &anchors);
        let (dec_groups, dec_anchors) = decode_tile_metadata(&encoded);
        assert_eq!(dec_groups, groups);
        assert_eq!(dec_anchors, anchors);
    }

    #[test]
    fn truncated_metadata_returns_empty() {
        assert_eq!(decode_tile_metadata(&[]), (Vec::new(), Vec::new()));
        assert_eq!(decode_tile_metadata(&[1, 0, 0, 0, 1, 2]), (Vec::new(), Vec::new()));
        assert_eq!(decode_tile_groups(&[]).count(), 0);
        assert_eq!(decode_tile_groups(&[1, 0, 0, 0, 1, 2]).count(), 0);
    }

    #[test]
    fn model_bounds_compute_and_round_trip() {
        let verts = [
            ModelVertex::new([3.0, -4.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0], [255; 4]),
            ModelVertex::new([0.0, 120.0, 5.0], [0.0, 1.0, 0.0], [0.0, 0.0], [255; 4]),
        ];
        let bounds = ModelBounds::from_vertices(&verts);
        assert_eq!(bounds.min_y, -4.0);
        assert_eq!(bounds.max_y, 120.0);
        assert!((bounds.max_radius - (120.0_f32.hypot(5.0))).abs() < 1e-4);
        assert_eq!(decode_bounds(bytemuck::bytes_of(&bounds)), Some(bounds));
        assert_eq!(decode_bounds(&[0u8; 4]), None);
        assert_eq!(ModelBounds::from_vertices(&[]), ModelBounds::default());
    }

    #[test]
    fn primitive_struct_layout_and_sampler_flags() {
        assert_eq!(size_of::<ModelVertex>(), 36);
        assert_eq!(size_of::<DecodedPrimitive>(), 64);
        let prim = DecodedPrimitive {
            base_color_factor: [1.0, 0.5, 0.25, 1.0],
            emissive_factor: [0.0; 3],
            alpha_cutoff: 0.5,
            first_vertex: 0,
            vertex_count: 3,
            first_index: 0,
            index_count: 3,
            image_index: 0,
            sampler_flags: SAMPLER_NEAREST | SAMPLER_CLAMP_U,
            alpha_mode: ALPHA_MODE_MASK,
            double_sided: 1,
            unlit: 0,
            pad: 0,
            material_name_index: NO_MATERIAL_NAME,
        };
        let sampler = prim.sampler_state();
        assert_eq!(sampler.filter, TextureFilter::Nearest);
        assert_eq!(sampler.wrap_u, TextureWrap::Clamp);
        assert_eq!(sampler.wrap_v, TextureWrap::Repeat);
        let bytes = bytemuck::bytes_of(&prim);
        assert_eq!(decode_primitives(bytes), vec![prim]);
    }

    #[test]
    fn material_names_round_trip_and_reject_malformed() {
        let names = vec!["body".to_owned(), "glass".to_owned(), "trim-accent".to_owned()];
        let encoded = encode_material_names(&names);
        assert_eq!(decode_material_names(&encoded), names);
        assert_eq!(decode_material_names(&encode_material_names(&[])), Vec::<String>::new());
        assert_eq!(decode_material_names(&[]), Vec::<String>::new());
        assert_eq!(decode_material_names(&[1, 0, 0, 0, 10, 0, 0, 0, b'a']), Vec::<String>::new());
        assert_eq!(decode_material_names(&[1, 0, 0, 0, 2, 0, 0, 0, 0xFF, 0xFE]), Vec::<String>::new());
    }
}
