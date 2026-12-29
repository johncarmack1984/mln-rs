//! Vulkan shader pack format shared by the offline compiler and the renderer.

use sha2::{Digest, Sha256};

use super::block::MemberType;
use super::program::{BufferKind, Program, Variants};
use crate::gpu::ShaderKey;

/// Bump when changing the table, descriptor layout or specialization convention.
pub const MAGIC: &[u8; 4] = b"MLN\x01";

/// A descriptor used by a shader must be bound even when a specialization
/// disables every branch that reads it. Compile a separate pair of modules
/// when uniform paint removes resources from the pipeline layout.
#[must_use]
pub fn has_uniform_variant(program: &Program) -> bool {
    !program.properties.is_empty()
        && (program.buffers.iter().any(|b| b.variants == Variants::PerVertex)
            || program.textures.iter().any(|t| t.variants == Variants::PerVertex)
            || program.locations().any(|(_, _, a)| a.variants == Variants::PerVertex))
}

/// Whether the pipeline selects its paint sources with specialization constant 0.
#[must_use]
pub fn specializes_paint(key: &ShaderKey) -> bool {
    !key.program().properties.is_empty() && (key.includes(Variants::PerVertex) || !has_uniform_variant(key.program()))
}

/// Include define values as well as names, in canonical order.
#[must_use]
pub fn variant(key: &ShaderKey) -> [u8; 16] {
    let mut digest = Sha256::new();
    for (name, value) in key.define_values() {
        digest.update(name.as_bytes());
        digest.update(b"=");
        digest.update(value.as_bytes());
        digest.update(b"\n");
    }
    let mut id = [0; 16];
    id.copy_from_slice(&digest.finalize()[..16]);
    id
}

/// Check the pack version, layout and payload before decompressing.
/// The source hash is checked separately during development.
pub fn payload<'a>(program: &Program, pack: &'a [u8]) -> Result<&'a [u8], &'static str> {
    let body = pack.strip_prefix(MAGIC).ok_or("unsupported Vulkan shader pack version")?;
    let (_, body) = body.split_at_checked(32).ok_or("missing shader fingerprint")?;
    let (stamp, compressed) = body.split_at_checked(32).ok_or("missing shader checksum")?;
    if stamp != checksum(program, compressed) {
        return Err("Vulkan shader pack is corrupt or its layout differs from the program");
    }
    Ok(compressed)
}

/// Tie the compressed modules to the host's resource layout. Use fixed-width
/// little-endian fields so a pack can be generated on a different machine.
#[must_use]
pub fn checksum(program: &Program, compressed: &[u8]) -> [u8; 32] {
    let mut hash = Sha256::new();
    let number = |n: usize| (n as u64).to_le_bytes();
    let text = |hash: &mut Sha256, s: &str| {
        hash.update(number(s.len()));
        hash.update(s.as_bytes());
    };
    let guard = |hash: &mut Sha256, variants| match variants {
        Variants::All => hash.update([0]),
        Variants::Standing => hash.update([1]),
        Variants::PerVertex => hash.update([2]),
        Variants::Defined(name) => {
            hash.update([3]);
            text(hash, name);
        }
    };
    hash.update(MAGIC);
    hash.update([program.projection as u8, u8::from(program.clip_layer_depth)]);
    for buffer in program.all_buffers() {
        hash.update([1, buffer.stages as u8]);
        hash.update(number(buffer.id.index()));
        text(&mut hash, buffer.name);
        guard(&mut hash, buffer.variants);
        let (kind, block, stride) = match buffer.kind {
            BufferKind::Uniform(b) => (0, b, 0),
            BufferKind::DrawUniform(b) => (1, b, 0),
            BufferKind::Storage { block, stride } => (2, block, stride),
            BufferKind::Vertices(word) => {
                hash.update([3, word as u8]);
                continue;
            }
        };
        hash.update([kind]);
        hash.update(number(stride));
        hash.update(number(block.size));
        hash.update(number(block.members.len()));
        for member in block.members {
            text(&mut hash, member.name);
            hash.update(number(member.offset));
            match member.ty {
                MemberType::Float => hash.update([0]),
                MemberType::Int => hash.update([1]),
                MemberType::Uint => hash.update([2]),
                MemberType::Vec2 => hash.update([3]),
                MemberType::Vec3 => hash.update([4]),
                MemberType::Vec4 => hash.update([5]),
                MemberType::Mat4 => hash.update([6]),
                MemberType::Vec4Array(n) => {
                    hash.update([7]);
                    hash.update(number(n));
                }
                MemberType::UVec4 => hash.update([8]),
            }
        }
    }
    hash.update([0]);
    // Input rate belongs to pipeline state. Instanced and non-instanced
    // draws with the same locations can share the shader.
    hash.update(number(program.attributes.len() + program.instance_attributes.len()));
    for (location, _, attr) in program.locations() {
        hash.update(number(location));
        hash.update([attr.format as u8]);
        text(&mut hash, attr.name);
        guard(&mut hash, attr.variants);
    }
    hash.update(number(program.textures.len()));
    for texture in program.textures {
        text(&mut hash, texture.name);
        hash.update([texture.read as u8, texture.stages as u8]);
        guard(&mut hash, texture.variants);
    }
    hash.update(number(program.properties.len()));
    for property in program.properties {
        text(&mut hash, property.name);
    }
    hash.update(compressed);
    hash.finalize().into()
}
