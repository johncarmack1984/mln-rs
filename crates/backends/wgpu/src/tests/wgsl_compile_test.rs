// Compiles every built-in program's WGSL as `WebGpu::create_shader` does, in
// both projection variants, with every property it declares read per vertex and with every one read from
// its uniform, and makes a pipeline of each, whose layouts are its
// declaration's.

use std::collections::BTreeSet;

use mln_builtins::shaders::{every_program, projection_variants};
use mln_gfx::color_mode::ColorMode;
use mln_gfx::cull_face_mode::CullFaceMode;
use mln_gfx::depth_mode::DepthMode;
use mln_gfx::gfx_types::DrawModeType;
use mln_gfx::gpu::{DepthState, FixedState, StencilState, VertexAttribute, VertexBufferLayout, VertexStep};
use mln_gfx::shaders::program::{BufferKind, Program, Stage};
use mln_gfx::shaders::source::WgslSource;
use mln_gfx::stencil_mode::StencilMode;
use mln_gfx::webgpu::PRELUDE;

use crate::gpu::VERTEX_STAGE_STORAGE_BUFFERS;
use crate::index_table::IndexTable;
use crate::shaders::shader_program::compile;

/// Every program the renderer draws with that has WGSL, with its WGSL.
fn programs() -> impl Iterator<Item = (&'static Program, &'static WgslSource)> {
    every_program().filter_map(|program| Some((program, program.sources.wgsl?)))
}

/// The names after the `HAS_UNIFORM_u_` that `source`'s WGSL tests.
fn uniforms(source: &WgslSource) -> BTreeSet<String> {
    const PREFIX: &str = "HAS_UNIFORM_u_";
    let mut names = BTreeSet::new();
    for text in source.prelude.iter().chain(source.vertex).chain(source.fragment) {
        for (start, _) in text.match_indices(PREFIX) {
            let rest = &text[start + PREFIX.len()..];
            let end = rest.find(|c: char| !c.is_ascii_alphanumeric() && c != '_').unwrap_or(rest.len());
            names.insert(rest[..end].to_owned());
        }
    }
    names
}

/// A variant's defines read a property from its uniform only where the
/// program declares it.
#[test]
fn every_program_declares_the_properties_its_wgsl_reads_from_uniforms() {
    for (program, source) in programs() {
        let declared: BTreeSet<String> = program.properties.iter().map(|property| property.name.to_owned()).collect();
        assert_eq!(uniforms(source), declared, "{}", program.name);
    }
}

/// A vertex buffer for each step of `program`'s attributes, of all of
/// those that step by it, in their declared formats, each at a multiple of
/// the 4 bytes WebGPU aligns vertex attributes and strides to.
fn vertex_layouts(program: &Program) -> Vec<VertexBufferLayout> {
    [VertexStep::Vertex, VertexStep::Instance]
        .into_iter()
        .filter_map(|step| {
            let mut stride = 0;
            let attributes: Vec<VertexAttribute> = program
                .locations()
                .filter(|&(_, at, _)| at == step)
                .map(|(location, _, attribute)| {
                    let offset = stride;
                    stride += (attribute.format.stride() as u32).next_multiple_of(4);
                    VertexAttribute { location: location as u32, format: attribute.format, offset }
                })
                .collect();
            (!attributes.is_empty()).then_some(VertexBufferLayout { stride, step, attributes })
        })
        .collect()
}

#[test]
fn every_program_compiles() {
    let Some(device) = super::device() else {
        return;
    };
    let device = device.device();
    let index_table = IndexTable::new(device);
    let mut failed = Vec::new();
    let state = FixedState {
        primitive: DrawModeType::Triangles,
        cull: CullFaceMode::disabled(),
        blend: ColorMode::alpha_blended().blend_function,
        color_mask: ColorMode::alpha_blended().mask,
        depth: DepthState::from(&DepthMode::disabled()),
        stencil: StencilState::from(&StencilMode::disabled()),
    };
    for (program, source) in programs() {
        for &variant in projection_variants(program) {
            let plain = [&[][..], program.properties].map(|uniforms| program.variant_key(uniforms, variant));
            let defined = program
                .variant_defines()
                .into_iter()
                .map(|define| plain[0].clone().with_define(program.define(define)));
            let tile_clip = (!variant.is_globe()
                && source.vertex.iter().chain(source.fragment).any(|text| text.contains("TILE_CLIP")))
            .then(|| plain.clone().into_iter().map(|key| key.with_define(program.define("TILE_CLIP"))))
            .into_iter()
            .flatten();
            for key in plain.clone().into_iter().chain(defined).chain(tile_clip) {
                match compile(device, index_table.layout(), &key, source) {
                    Ok(compiled) => {
                        let has_global_index = std::iter::once(PRELUDE)
                            .chain(source.prelude.iter().copied())
                            .chain(source.vertex.iter().copied())
                            .chain(source.fragment.iter().copied())
                            .any(|text| text.contains("globalIndex"));
                        assert_eq!(
                            compiled.index_group().is_some(),
                            has_global_index,
                            "{} binds globalIndex in a group of its own",
                            program.name
                        );
                        assert!(
                            key.buffers()
                                .filter(|buffer| Stage::Vertex.reads(buffer.stages)
                                    && matches!(buffer.kind, BufferKind::Storage { .. } | BufferKind::Vertices(_)))
                                .count()
                                <= VERTEX_STAGE_STORAGE_BUFFERS as usize,
                            "{}'s vertex stage reads more than VERTEX_STAGE_STORAGE_BUFFERS storage buffers",
                            program.name
                        );
                        let color = Some(wgpu::TextureFormat::Rgba8Unorm);
                        let depth = Some(wgpu::TextureFormat::Depth24PlusStencil8);
                        if let Err(error) = compiled.render_pipeline(&vertex_layouts(program), &state, color, depth, 1)
                        {
                            failed.push(format!("{} ({variant:?}, {:?}): {error}", program.name, key.define_values()));
                        }
                    }
                    Err(error) => {
                        failed.push(format!("{} ({variant:?}, {:?}): {error}", program.name, key.define_values()));
                    }
                }
            }
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}
