use mln_builtins::shaders::{every_program, map_programs, projection_variants};
use mln_gfx::gpu::ShaderKey;
use mln_gfx::shaders::program::Program;
use mln_glsl::vulkan;

use crate::offline;

#[test]
fn every_variant_has_current_spirv() {
    for program in every_program()
        .chain([&mln_builtins::conformance::programs::DEPTH_COMPARE])
        .filter(|p| p.sources.glsl.is_some())
    {
        let pack = program.sources.spirv.unwrap();
        assert_eq!(
            pack[4..36],
            vulkan::fingerprint(program).unwrap(),
            "{} needs mise run generate:spirv",
            program.name
        );
        for key in vulkan::variants(program, projection_variants(program)).unwrap() {
            let stages = offline::load(&key).unwrap();
            check_stage(program.name, &stages.vertex);
            check_stage(program.name, &stages.fragment);
        }
    }
}

// The header is five words. Each instruction starts with its size and opcode.
fn check_stage(name: &str, words: &[u32]) {
    let mut instructions = &words[5..];
    while let Some(&first) = instructions.first() {
        let count = (first >> 16) as usize;
        assert_ne!(count, 0);
        let (instruction, rest) = instructions.split_at(count);
        let opcode = first & 0xffff;
        if opcode == spirv::Op::MemberDecorate as u32 && instruction[3] == spirv::Decoration::BuiltIn as u32 {
            assert_ne!(instruction[4], spirv::BuiltIn::PointSize as u32, "{name} declares gl_PointSize");
        }
        if opcode == spirv::Op::ImageSampleImplicitLod as u32 {
            let operands = instruction.get(5).copied().unwrap_or_default();
            assert_ne!(operands & spirv::ImageOperands::BIAS.bits(), 0, "{name} samples without a bias");
        }
        instructions = rest;
    }
}

#[test]
fn paint_choices_specialize_the_same_modules_in_property_order() {
    let program = map_programs().find(|p| p.properties.len() >= 3 && p.sources.glsl.is_some()).unwrap();
    let key = ShaderKey::new(program);
    let mixed = program.variant_key([&program.properties[0], &program.properties[2]], key.projection());
    assert_eq!(key.uniform_mask(), 0);
    assert_eq!(mixed.uniform_mask(), 0b101);
    let stages = offline::load(&mixed).unwrap();
    assert!(std::sync::Arc::ptr_eq(&stages, &offline::load(&key).unwrap()));
}

#[test]
fn a_plugin_cannot_select_a_builtin_by_name() {
    let program = map_programs().find(|p| p.sources.glsl.is_some()).unwrap();
    let mut sources = program.sources;
    sources.spirv = None;
    let plugin = Box::leak(Box::new(Program { sources, ..*program }));
    assert!(offline::load(&ShaderKey::new(plugin)).unwrap_err().contains("missing Vulkan shader pack"));
    let extra = ShaderKey::new(program).with_named_define("PLUGIN", "1").unwrap();
    assert!(offline::load(&extra).unwrap_err().contains("missing SPIR-V variant"));
}

#[test]
fn a_pack_cannot_be_used_with_different_bindings() {
    let program = map_programs().find(|p| !p.attributes.is_empty() && p.sources.spirv.is_some()).unwrap();
    let plugin = Box::leak(Box::new(Program { attributes: &[], ..*program }));
    assert!(offline::load(&ShaderKey::new(plugin)).unwrap_err().contains("layout"));
}
