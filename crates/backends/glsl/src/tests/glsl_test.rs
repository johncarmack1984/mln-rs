//! Checks the offline compiler's GLSL declarations with naga. The source has
//! `#version 450`, a `HAS_UNIFORM_u_<name>` define per property passed as a uniform,
//! `PROJECTION_GLOBE` for the globe variant, then the engine's declarations,
//! the stage's prelude, the program's declarations and the stage's source.
//! Also checks that the buffers,
//! textures, samplers and vertex inputs the GLSL declares are the ones the
//! descriptor set layouts and the program's declaration describe, that
//! the buffers have the sizes of what the renderer binds there, and that the
//! stages of a shader agree on what passes between them, in both projection
//! variants.

use std::collections::{BTreeMap, BTreeSet};

use mln_builtins::shaders::{every_program, projection_variants};
use mln_gfx::gfx_types::AttributeDataType;
use mln_gfx::shaders::bindings::{BufferBinding, MAX_ATTRIBUTES, PAINT_PARAMS_ID, TextureSlot};
use mln_gfx::shaders::layer_ubo::{GlobalPaintParamsUBO, ProjectionUBO};
use mln_gfx::shaders::layout::{
    self, DRAWABLE_UNIFORM_COUNT, DRAWABLE_VERTEX_COUNT, DescriptorSetType, GLOBAL_UNIFORM_COUNT, IMAGE_TEXTURE_COUNT,
    LAYER_STORAGE_COUNT, LAYER_UNIFORM_COUNT, UBO_INDEX_PUSH_CONSTANT_SIZE, buffer_binding, image_sampler_binding,
    image_texture_binding,
};
use mln_gfx::shaders::program::{Attribute, BufferKind, Program, Variants};
use mln_gfx::shaders::source::GlslSource;
use naga::{AddressSpace, ArraySize, Binding, Interpolation, Module, ScalarKind, StorageAccess, TypeInner};

use crate::front_end::parse;
use crate::variants::variants;
use crate::{Stage, compose, prelude};

/// Every program the renderer draws with that has GLSL, with its GLSL.
fn programs() -> impl Iterator<Item = (&'static Program, &'static GlslSource)> {
    every_program().filter_map(|program| Some((program, program.sources.glsl?)))
}

const STAGES: [Stage; 2] = [Stage::Vertex, Stage::Fragment];

/// A variant's defines read a property from its uniform only where the
/// program declares it.
#[test]
fn every_program_declares_the_properties_its_glsl_reads_from_uniforms() {
    const PREFIX: &str = "HAS_UNIFORM_u_";
    for (program, source) in programs() {
        let mut tested = BTreeSet::new();
        for section in source.vertex.iter().chain(source.fragment) {
            let text = section.glsl();
            for (start, _) in text.match_indices(PREFIX) {
                let rest = &text[start + PREFIX.len()..];
                let end = rest.find(|c: char| !c.is_ascii_alphanumeric() && c != '_').unwrap_or(rest.len());
                tested.insert(&rest[..end]);
            }
        }
        let declared: BTreeSet<&str> = program.properties.iter().map(|property| property.name).collect();
        assert_eq!(tested, declared, "{}", program.name);
    }
}

/// The module of a stage of `source` with `defines`, unvalidated.
fn module(program: &Program, source: &GlslSource, stage: Stage, defines: &str) -> Module {
    compose(source, program, stage, defines)
        .and_then(|composed| parse(stage, &composed))
        .unwrap_or_else(|error| panic!("{} ({stage:?}):\n{error}", program.name))
}

// Every stage parses and validates, with every property per vertex, every
// property as a uniform, and each property alone as a uniform, in both
// projections.
#[test]
fn every_stage_validates() {
    let mut failures = Vec::new();
    let mut validated = 0;
    for (program, source) in programs() {
        for variant in variants(program, projection_variants(program), true) {
            for stage in STAGES {
                match compose(source, program, stage, &variant.defines)
                    .and_then(|composed| crate::Module::parse(stage, &composed))
                {
                    Ok(_) => validated += 1,
                    Err(error) => failures.push(format!("{} ({}, {stage:?}):\n{error}", program.name, variant.name)),
                }
            }
        }
    }
    assert!(failures.is_empty(), "{} of {} stages failed:\n{}", failures.len(), validated + failures.len(), {
        failures.join("\n\n")
    });
}

/// A resource a module declares in a descriptor set.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Resource {
    /// A uniform buffer, with the size of its struct.
    Uniform(u32),
    /// A read-only storage buffer holding an array, with the array's stride.
    Storage(u32),
    Texture,
    Sampler,
}

/// What a module declares for its pipeline layout.
struct Resources {
    /// The resources of the descriptor sets, by (set, binding).
    bindings: BTreeMap<(u32, u32), Resource>,
    /// The size of the push-constant block, if there is one.
    push_constants: Option<u32>,
}

/// The resources of `module`, or what the descriptor sets can't hold.
fn resources(module: &Module) -> Result<Resources, String> {
    let mut bindings = BTreeMap::new();
    let mut push_constants = None;
    for (_, global) in module.global_variables.iter() {
        let name = global.name.as_deref().unwrap_or("?");
        let inner = &module.types[global.ty].inner;
        let resource = match (global.space, inner) {
            (AddressSpace::Private | AddressSpace::Function, _) => continue,
            (AddressSpace::Immediate, TypeInner::Struct { span, .. }) => {
                if push_constants.replace(*span).is_some() {
                    return Err(format!("{name}: a second push-constant block"));
                }
                continue;
            }
            (AddressSpace::Uniform, TypeInner::Struct { span, .. }) => Resource::Uniform(*span),
            (AddressSpace::Storage { access }, TypeInner::Struct { members, .. }) => {
                if access != StorageAccess::LOAD {
                    return Err(format!("{name}: a storage buffer that isn't read-only"));
                }
                let [member] = members.as_slice() else {
                    return Err(format!("{name}: a storage buffer of {} members", members.len()));
                };
                match module.types[member.ty].inner {
                    TypeInner::Array { size: ArraySize::Dynamic, stride, .. } if member.offset == 0 => {
                        Resource::Storage(stride)
                    }
                    _ => return Err(format!("{name}: a storage buffer that isn't one unsized array")),
                }
            }
            (AddressSpace::Handle, TypeInner::Image { .. }) => Resource::Texture,
            (AddressSpace::Handle, TypeInner::Sampler { .. }) => Resource::Sampler,
            (space, _) => return Err(format!("{name}: unexpected in {space:?}")),
        };
        let Some(binding) = &global.binding else {
            return Err(format!("{name}: no set and binding"));
        };
        if bindings.insert((binding.group, binding.binding), resource).is_some() {
            return Err(format!("{name}: set {} binding {} is declared twice", binding.group, binding.binding));
        }
    }
    Ok(Resources { bindings, push_constants })
}

/// What is wrong with a resource of a module, checked against the bindings
/// the descriptor set layouts have.
fn check_layout(set: u32, binding: u32, resource: Resource) -> Result<(), String> {
    let binding = binding as usize;
    let in_layout = match (set, resource) {
        (0, Resource::Uniform(_)) => binding < GLOBAL_UNIFORM_COUNT,
        (1, Resource::Storage(_)) => binding < LAYER_STORAGE_COUNT,
        (1, Resource::Uniform(_)) => {
            (LAYER_STORAGE_COUNT..LAYER_STORAGE_COUNT + LAYER_UNIFORM_COUNT).contains(&binding)
        }
        (2, Resource::Uniform(_)) => binding < DRAWABLE_UNIFORM_COUNT,
        (2, Resource::Storage(_)) => {
            (DRAWABLE_UNIFORM_COUNT..DRAWABLE_UNIFORM_COUNT + DRAWABLE_VERTEX_COUNT).contains(&binding)
        }
        (3, Resource::Texture) => TextureSlot::all().any(|slot| image_texture_binding(slot) as usize == binding),
        (3, Resource::Sampler) => TextureSlot::all().any(|slot| image_sampler_binding(slot) as usize == binding),
        _ => false,
    };
    if in_layout { Ok(()) } else { Err(format!("set {set} binding {binding}: no {resource:?} in the layout")) }
}

// Every resource a stage declares has a binding of its kind in the
// descriptor set layouts, the global set holds the paint parameters alone,
// the stages declare the program's textures between them, each with its
// sampler but those whose texels they read, and the push constants are the
// general pipeline
// layout's index or, for the clipping mask, its matrices.
#[test]
fn resources_are_in_the_descriptor_set_layouts() {
    assert_eq!(DescriptorSetType::Global.set_index(), 0);
    assert_eq!(DescriptorSetType::Layer.set_index(), 1);
    assert_eq!(DescriptorSetType::DrawableUniform.set_index(), 2);
    assert_eq!(DescriptorSetType::DrawableImage.set_index(), 3);

    let mut failures = Vec::new();
    for (program, source) in programs() {
        let table: BTreeSet<u32> = TextureSlot::all()
            .zip(program.textures)
            .filter(|(_, texture)| !texture.is_unused())
            .map(|(slot, _)| image_texture_binding(slot))
            .collect();
        for variant in variants(program, projection_variants(program), false) {
            let mut declared = BTreeSet::new();
            for stage in STAGES {
                let mut fail = |message: String| {
                    failures.push(format!("{} ({}, {stage:?}): {message}", program.name, variant.name));
                };
                let Resources { bindings, push_constants } =
                    match resources(&module(program, source, stage, &variant.defines)) {
                        Ok(resources) => resources,
                        Err(message) => {
                            fail(message);
                            continue;
                        }
                    };
                for (&(set, binding), &resource) in &bindings {
                    if let Err(message) = check_layout(set, binding, resource) {
                        fail(message);
                    }
                    if set == 0 && binding as usize != PAINT_PARAMS_ID.index() {
                        fail(format!("set 0 binding {binding}: not the paint parameters"));
                    }
                }

                let image_set = DescriptorSetType::DrawableImage.set_index();
                let bindings_of = |kind: Resource| -> BTreeSet<u32> {
                    bindings
                        .iter()
                        .filter(|&(&(set, _), &resource)| set == image_set && resource == kind)
                        .map(|(&(_, binding), _)| binding)
                        .collect()
                };
                let (textures, samplers) = (bindings_of(Resource::Texture), bindings_of(Resource::Sampler));
                if !textures.is_subset(&table) {
                    fail(format!("textures at {textures:?}, the table has {table:?}"));
                }
                let sampled: BTreeSet<u32> = TextureSlot::all()
                    .zip(program.textures)
                    .filter(|(slot, texture)| textures.contains(&image_texture_binding(*slot)) && texture.sampled())
                    .map(|(slot, _)| image_sampler_binding(slot))
                    .collect();
                if samplers != sampled {
                    fail(format!("samplers at {samplers:?}, not {sampled:?}"));
                }
                declared.extend(textures);

                let expected_push_constants = push_constants.map(|_| UBO_INDEX_PUSH_CONSTANT_SIZE);
                if push_constants != expected_push_constants {
                    fail(format!("push constants of {push_constants:?} bytes, not {expected_push_constants:?}"));
                }
            }
            // A variant reads the textures of its variants: one that doesn't
            // stand on terrain none of the ground's depth, and one without a
            // texture's define not that texture.
            let expected: BTreeSet<u32> = TextureSlot::all()
                .zip(program.textures)
                .filter(|(_, texture)| match texture.variants {
                    Variants::Standing => variant.projection.stands(),
                    Variants::Defined(define) => variant.defines.contains(&format!("#define {define}\n")),
                    Variants::PerVertex => program.properties.is_empty() || variant.per_vertex,
                    Variants::All => true,
                })
                .map(|(slot, _)| image_texture_binding(slot))
                .filter(|binding| table.contains(binding))
                .collect();
            if declared != expected {
                failures.push(format!(
                    "{} ({}): textures at {declared:?}, the table has {table:?}",
                    program.name, variant.name
                ));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

// The stages that the program says read each of its buffers and textures, and
// the paint parameters, read it in some variant: a stage declares only what
// it reads.
#[test]
fn every_stage_reads_what_it_declares() {
    let mut failures = Vec::new();
    for (program, source) in programs() {
        for stage in STAGES {
            let (mut declared, mut read) = (BTreeSet::new(), BTreeSet::new());
            for variant in variants(program, projection_variants(program), true) {
                let module = compose(source, program, stage, &variant.defines)
                    .and_then(|composed| crate::Module::parse(stage, &composed))
                    .unwrap_or_else(|error| panic!("{} ({stage:?}): {error}", program.name));
                let resources = resources(&module.module).unwrap_or_else(|message| panic!("{message}"));
                declared.extend(resources.bindings.into_keys());
                read.extend(module.resources());
            }
            let unread: Vec<(u32, u32)> = declared.difference(&read).copied().collect();
            if !unread.is_empty() {
                failures.push(format!("{} ({stage:?}): declares {unread:?} and reads none of them", program.name));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

// Every buffer a stage declares is one the renderer binds for the shader, at
// the binding its id has, as a uniform or a storage buffer as the id is, and
// with the size of the renderer's struct: the GLSL blocks are std140, as the
// renderer's `#[repr(C)]` structs are laid out. Every buffer the renderer
// binds is declared by a stage.
#[test]
fn buffers_are_the_renderers() {
    assert_eq!(size_of::<ProjectionUBO>(), 208);
    assert_eq!(size_of::<GlobalPaintParamsUBO>(), 176);

    let mut failures = Vec::new();
    for (program, source) in programs() {
        let mut expected = BTreeMap::new();
        for buffer in program.all_buffers() {
            let (set, binding) = buffer_binding(&buffer).unwrap();
            assert_eq!(layout::resource(set.set_index(), binding), Some((set, layout::Resource::Buffer(buffer.id))));
            let resource = match buffer.kind {
                BufferKind::Uniform(block) | BufferKind::DrawUniform(block) => Resource::Uniform(block.size as u32),
                BufferKind::Storage { stride, .. } => Resource::Storage(stride as u32),
                BufferKind::Vertices(_) => Resource::Storage(buffer.min_size() as u32),
            };
            let previous = expected.insert((set.set_index(), binding), (buffer.name, resource));
            assert!(previous.is_none(), "{}: two buffers at a binding", program.name);
        }

        let mut declared = BTreeSet::new();
        for variant in variants(program, projection_variants(program), false) {
            for stage in STAGES {
                let at = format!("{} ({}, {stage:?})", program.name, variant.name);
                let resources = resources(&module(program, source, stage, &variant.defines))
                    .unwrap_or_else(|message| panic!("{at}: {message}"));
                for (slot, resource) in resources.bindings {
                    if !matches!(resource, Resource::Uniform(_) | Resource::Storage(_)) {
                        continue;
                    }
                    declared.insert(slot);
                    match expected.get(&slot) {
                        Some(&(_, expected)) if expected == resource => {}
                        Some((buffer, expected)) => {
                            failures.push(format!("{at}: {buffer:?} is {resource:?}, the renderer binds {expected:?}"));
                        }
                        None => failures.push(format!("{at}: {resource:?} at {slot:?} is no buffer of the shader")),
                    }
                }
            }
        }
        for (slot, (buffer, _)) in &expected {
            if !declared.contains(slot) {
                failures.push(format!("{}: no stage declares {buffer:?}", program.name));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The scalar kind and component count of the GLSL type that reads
/// `data_type`: the integer formats as integers of their signedness.
fn input_type(data_type: AttributeDataType) -> (ScalarKind, u32) {
    match data_type {
        AttributeDataType::Byte2 | AttributeDataType::Short2 => (ScalarKind::Sint, 2),
        AttributeDataType::Byte4 | AttributeDataType::Short4 => (ScalarKind::Sint, 4),
        AttributeDataType::UInt => (ScalarKind::Uint, 1),
        AttributeDataType::UShort2 => (ScalarKind::Uint, 2),
        AttributeDataType::UByte4 | AttributeDataType::UShort4 => (ScalarKind::Uint, 4),
        AttributeDataType::Float => (ScalarKind::Float, 1),
        AttributeDataType::Float2 => (ScalarKind::Float, 2),
        AttributeDataType::Float3 => (ScalarKind::Float, 3),
        AttributeDataType::Float4 => (ScalarKind::Float, 4),
        other => panic!("no input type for {other:?}"),
    }
}

/// What passes through a location of a stage's interface: its scalar kind
/// and component count and, between the stages, whether it is flat.
type Varying = (ScalarKind, u32, bool);

fn varying(module: &Module, ty: naga::Handle<naga::Type>, binding: Option<&Binding>) -> Option<(u32, Varying)> {
    let Some(&Binding::Location { location, interpolation, .. }) = binding else { return None };
    let (kind, components) = match module.types[ty].inner {
        TypeInner::Scalar(scalar) => (scalar.kind, 1),
        TypeInner::Vector { size, scalar } => (scalar.kind, size as u32),
        ref other => panic!("location {location}: {other:?}"),
    };
    Some((location, (kind, components, interpolation == Some(Interpolation::Flat))))
}

/// The inputs of a stage by location.
fn stage_inputs(module: &Module) -> BTreeMap<u32, Varying> {
    let [entry_point] = module.entry_points.as_slice() else {
        panic!("{} entry points", module.entry_points.len());
    };
    let mut inputs = BTreeMap::new();
    for argument in &entry_point.function.arguments {
        if let Some((location, input)) = varying(module, argument.ty, argument.binding.as_ref()) {
            assert!(inputs.insert(location, input).is_none(), "location {location} is declared twice");
        }
    }
    inputs
}

/// The outputs of a stage by location.
fn stage_outputs(module: &Module) -> BTreeMap<u32, Varying> {
    let [entry_point] = module.entry_points.as_slice() else {
        panic!("{} entry points", module.entry_points.len());
    };
    let mut outputs = BTreeMap::new();
    let Some(result) = &entry_point.function.result else { return outputs };
    let members: Vec<(naga::Handle<naga::Type>, Option<&Binding>)> = match &module.types[result.ty].inner {
        TypeInner::Struct { members, .. } => members.iter().map(|m| (m.ty, m.binding.as_ref())).collect(),
        _ => vec![(result.ty, result.binding.as_ref())],
    };
    for (ty, binding) in members {
        if let Some((location, output)) = varying(module, ty, binding) {
            assert!(outputs.insert(location, output).is_none(), "location {location} is declared twice");
        }
    }
    outputs
}

// The inputs of a vertex stage are the program's vertex and instance
// attributes, at their locations (`Program::location`) and in the types
// that read their formats, or, for a property's attribute, which may come as
// one value instead of two, in types of as many components or more. With a
// property as a uniform, the stage reads a subset of them.
#[test]
fn vertex_inputs_are_the_programs_attributes() {
    let mut failures = Vec::new();
    for (program, source) in programs() {
        let reads = |attribute: &Attribute, (kind, components): (ScalarKind, u32)| {
            let (declared_kind, declared) = input_type(attribute.format);
            let property = program.properties.iter().any(|property| property.name == attribute.name);
            declared_kind == kind && (declared == components || property && declared < components)
        };
        let locations: BTreeSet<u32> = program.locations().map(|(location, ..)| location as u32).collect();
        assert_eq!(locations.len(), program.locations().count(), "{}: attribute locations repeat", program.name);
        for variant in variants(program, projection_variants(program), true) {
            let unread = |attribute: &Attribute| match attribute.variants {
                Variants::Standing => !variant.projection.stands(),
                Variants::Defined(define) => !variant.defines.lines().any(|line| line == format!("#define {define}")),
                Variants::All | Variants::PerVertex => false,
            };
            let table: BTreeMap<u32, &Attribute> = program
                .locations()
                .filter(|&(_, _, attribute)| !unread(attribute))
                .map(|(location, _, attribute)| (location as u32, attribute))
                .collect();
            let inputs: BTreeMap<u32, (ScalarKind, u32)> =
                stage_inputs(&module(program, source, Stage::Vertex, &variant.defines))
                    .into_iter()
                    .map(|(location, (kind, components, _))| (location, (kind, components)))
                    .collect();
            let all = !variant.per_vertex || inputs.keys().eq(table.keys());
            let matches = all
                && inputs.iter().all(|(location, &input)| table.get(location).is_some_and(|attr| reads(attr, input)));
            if !matches {
                failures
                    .push(format!("{} ({}): inputs {inputs:?}, the program has {table:?}", program.name, variant.name));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

// A fill extrusion wall reads its next outline vertex from the buffer of its
// outline vertex, a vertex further on: the two have the same formats. The
// ground occlusion reads the next vertex's position alone.
#[test]
fn a_walls_next_outline_vertex_has_the_formats_of_its_outline_vertex() {
    let instanced: Vec<_> = programs()
        .filter(|(program, _)| program.name.starts_with("FillExtrusion") && !program.instance_attributes.is_empty())
        .collect();
    assert_eq!(instanced.len(), 6);
    for (program, _) in instanced {
        let format = |name: &str| {
            let mut found = program.instance_attributes.iter().filter(|attr| attr.name == name);
            let attr = found.next()?;
            assert!(found.next().is_none());
            Some(attr.format)
        };
        let ground = program.name.starts_with("FillExtrusionGroundOcclusion");
        for (name, next) in [("outline_pos", "next_outline_pos"), ("decimals_ed", "next_decimals_ed")] {
            if ground && next == "next_decimals_ed" {
                continue;
            }
            assert!(format(name).is_some(), "{}: no instance attribute {name}", program.name);
            assert_eq!(format(name), format(next), "{}", program.name);
        }
    }
}

// compiled with the same defines writes there, flat where the other is, and
// the fragment stage writes one color.
#[test]
fn stages_agree_on_what_passes_between_them() {
    let mut failures = Vec::new();
    for (program, source) in programs() {
        for variant in variants(program, projection_variants(program), true) {
            let at = format!("{} ({})", program.name, variant.name);
            let outputs = stage_outputs(&module(program, source, Stage::Vertex, &variant.defines));
            let fragment = module(program, source, Stage::Fragment, &variant.defines);
            for (location, input) in stage_inputs(&fragment) {
                let output = outputs.get(&location);
                if output != Some(&input) {
                    failures.push(format!("{at}: location {location} is read as {input:?}, written as {output:?}"));
                }
            }
            let colors = stage_outputs(&fragment);
            if colors != BTreeMap::from([(0, (ScalarKind::Float, 4, false))]) {
                failures.push(format!("{at}: the fragment stage writes {colors:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn descriptor_slots_resolve_to_the_packed_ids() {
    use DescriptorSetType::{DrawableUniform, Global, Layer};
    // A layer storage buffer and a layer uniform can both have id 5.
    for (set, ids) in
        [(Global, &[0, 1][..]), (Layer, &[2, 3, 4, 5, 5, 6]), (DrawableUniform, &[2, 3, 4, 5, 6, 7, 8, 9])]
    {
        assert_eq!(set.buffer_shape().len(), ids.len());
        for (binding, &id) in ids.iter().enumerate() {
            assert_eq!(
                layout::resource(set.set_index(), binding as u32),
                Some((set, layout::Resource::Buffer(BufferBinding::new(id).unwrap())))
            );
        }
        assert_eq!(layout::resource(set.set_index(), ids.len() as u32), None);
    }
    assert!(Layer.buffer_shape().is_storage(3));
    assert!(!Layer.buffer_shape().is_storage(4));
    for slot in TextureSlot::all() {
        assert_eq!(
            layout::resource(DescriptorSetType::DrawableImage.set_index(), image_texture_binding(slot)),
            Some((DescriptorSetType::DrawableImage, layout::Resource::Texture(slot)))
        );
        assert_eq!(
            layout::resource(DescriptorSetType::DrawableImage.set_index(), image_sampler_binding(slot)),
            Some((DescriptorSetType::DrawableImage, layout::Resource::Sampler(slot)))
        );
    }
    assert_eq!(layout::resource(4, 0), None);
    assert_eq!(layout::resource(3, (2 * IMAGE_TEXTURE_COUNT) as u32), None);
}

// No program has more attributes and textures than a shader can have. Only
// circles, the fill extrusion walls, the ground occlusion around them, the
// instanced fill outlines, and the instanced heatmap programs have instance
// attributes.
#[test]
fn compiled_plugins_keep_their_original_texture_and_sampler_bindings() {
    for (index, slot) in TextureSlot::all().take(3).enumerate() {
        assert_eq!(image_texture_binding(slot), index as u32);
        assert_eq!(image_sampler_binding(slot), index as u32 + 3);
    }
}

#[test]
fn the_programs_fit_a_shader() {
    for (program, _) in programs() {
        assert!(program.locations().count() <= MAX_ATTRIBUTES, "{}", program.name);
        assert!(program.textures.len() <= IMAGE_TEXTURE_COUNT, "{}", program.name);
        let instanced = matches!(
            program.name,
            "CircleShader"
                | "CircleBufferShader"
                | "HeatmapGridShader"
                | "HeatmapGridBufferShader"
                | "HeatmapShapeShader"
                | "HeatmapShapeBufferShader"
                | "FillExtrusionGroundOcclusionShader"
                | "FillExtrusionGroundOcclusionBufferShader"
                | "FillExtrusionInstancedShader"
                | "FillExtrusionInstancedBufferShader"
                | "FillExtrusionPatternInstancedShader"
                | "FillExtrusionPatternInstancedBufferShader"
                | "FillOutlineInstancedShader"
                | "FillOutlineInstancedBufferShader"
                | "FillOutlinePatternInstancedShader"
                | "FillOutlinePatternInstancedBufferShader"
        );
        assert_eq!(!program.instance_attributes.is_empty(), instanced, "{}", program.name);
    }
}

// A property comes from a named attribute, a shared feature index into
// paint rows, or a program that pulls all its inputs from storage.
#[test]
fn properties_have_a_source_and_binding_names_are_unique() {
    for (program, _) in programs() {
        let attributes: Vec<&str> = program.locations().map(|(_, _, attribute)| attribute.name).collect();
        let distinct: BTreeSet<&str> = attributes.iter().copied().collect();
        assert_eq!(distinct.len(), attributes.len(), "{}: two attributes have a name", program.name);
        let textures: Vec<&str> =
            program.textures.iter().filter(|texture| !texture.is_unused()).map(|texture| texture.name).collect();
        let distinct: BTreeSet<&str> = textures.iter().copied().collect();
        assert_eq!(distinct.len(), textures.len(), "{}: two textures have a name", program.name);
        let reads_rows = textures.contains(&"feature_rows") || program.buffers.iter().any(|b| b.name == "featureRows");
        if attributes.contains(&"feature") {
            assert!(reads_rows, "{}: no feature rows", program.name);
        } else if !attributes.is_empty() && !reads_rows {
            for property in program.properties {
                assert!(attributes.contains(&property.name), "{}: no attribute {}", program.name, property.name);
            }
        }
    }
}

// Clip space is y-up: no vertex stage flips Y, which the back end for a
// y-down clip space does.
#[test]
fn no_stage_flips_y() {
    for (program, source) in programs() {
        let text: String = source.vertex.iter().flat_map(|s| s.glsl().chars()).filter(|c| !c.is_whitespace()).collect();
        assert!(!text.contains("gl_Position.y*=-1"), "{}", program.name);
        assert!(!text.contains("applySurfaceTransform"), "{}", program.name);
    }
    assert!(!prelude::VERTEX.contains("applySurfaceTransform"));
    assert!(!mln_gfx::shaders::glsl::VERTEX.contains("applySurfaceTransform"));
}
