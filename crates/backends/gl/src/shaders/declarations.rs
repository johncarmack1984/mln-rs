// A program's GL ES declarations, written from the program: the std140
// uniform blocks of the engine's and the program's buffers that each stage
// reads, its textures' samplers and its attributes, in the variants that
// read each, at the precisions of `precision`, which the program's GL ES
// declarations (`GlslEsDeclarations`) give.
//
// - Each uniform block has an instance of the buffer's name, so shared GLSL
//   reads `<buffer>.<member>` across OpenGL and Vulkan without member-name
//   collisions. A program reads the engine's projection through
//   `MLN_PROJECTION_<member>` (and `#ifdef MLN_PROJECTION`), which only a
//   program with a projection defines, and each storage buffer's fields
//   through `MLN_<buffer>_<member>` (or `MLN_<buffer>_<member>(i)` for
//   `Vec4Array`).
// - On single-element UBOs (native OpenGL / OpenGL ES), each per-field macro
//   expands to `<buffer>.<member>` (or `<buffer>.<member>[mln_i]` for
//   `Vec4Array`) reading from a `std140` uniform block. On default-block
//   uniforms (WebGL2), projection and storage blocks emit one top-level
//   uniform per member (`mln_u_<buffer>_<member>`) so the GLSL linker
//   eliminates every unused field (such as globe projection fields in Mercator
//   or pattern fields on solid layers), while non-storage uniform blocks use a
//   `uniform struct` to preserve `<buffer>.<member>` access.
// - The blocks that both stages read come first, in both stages: SwiftShader
//   misreads a fragment stage whose blocks shared with the vertex stage
//   don't come first, in the vertex stage's order
//   (maplibre/maplibre-native#4625).
// - A texture is the sampler `u_<name>`, which samples the texture unit of
//   its slot: a `samplerExternalOES` in a variant that samples it as an
//   external texture (define `EXTERNAL_u_<name>`), otherwise a `sampler2D`.
// - An attribute is `a_<name>`, at its location, of floats, which GL
//   converts its format to. A property's attribute is in the variants that
//   read the property per vertex, as the pair of values that its
//   zoom-dependent values are: a `vec2` of a property of one value.

use std::fmt::Write as _;

use mln_gfx::shaders::block::{Block, Member, MemberType, UniformBlock};
use mln_gfx::shaders::layer_ubo::ProjectionUBO;
pub(crate) use mln_gfx::shaders::program::Stage;
use mln_gfx::shaders::program::{
    Attribute, BufferKind, PAINT_PARAMS, Program, ProgramBuffer, Projection, Stages, write_conditional,
};
use mln_gfx::shaders::source::GlslEsDeclarations;

use super::precision;
use super::shader_source::StorageWindows;
use crate::enums::attribute_format;

/// Top-level default-block uniform name for `member` of projection or storage
/// block `buffer` under [`StorageWindows::DefaultUniforms`].
pub(crate) fn default_flat_uniform(buffer: &str, member: &str) -> String {
    format!("mln_u_{buffer}_{member}")
}

/// The engine's declarations that `stage`'s prelude reads: in the vertex stage
/// of a program with a projection, its block and
/// `MLN_PROJECTION` / `MLN_PROJECTION_<member>`.
pub(crate) fn engine(program: &Program, stage: Stage, windows: StorageWindows) -> String {
    let mut out = String::new();
    if stage == Stage::Vertex {
        let block = ProjectionUBO::BLOCK;
        let declarations = &GlslEsDeclarations::DEFAULT;
        match (program.projection, windows) {
            (Projection::None, _) => {}
            (Projection::Own | Projection::PerDraw, StorageWindows::DefaultUniforms) => {
                declare_default_flat_uniforms(&mut out, declarations, block, "projection", "MLN_PROJECTION");
                out.push_str("#define MLN_PROJECTION\n");
            }
            #[cfg(not(target_family = "wasm"))]
            (Projection::Own | Projection::PerDraw, StorageWindows::Single) => {
                let _ = writeln!(out, "layout(std140) uniform {} {{", block.name);
                for member in block.members {
                    declare_member(&mut out, declarations, block, member);
                }
                out.push_str("} projection;\n#define MLN_PROJECTION\n");
                declare_direct_member_macros(&mut out, "MLN_PROJECTION", "projection", block);
            }
        }
    }
    out
}

/// The declarations of what `stage` of `program` reads: its attributes, its
/// blocks, with the paint parameters', and its textures' samplers, of the
/// textures that are `external` as external ones, as the program's GL ES
/// `declarations` qualify them. Fails for a vertex buffer, which GL ES binds
/// as attributes.
pub(crate) fn program(
    program: &Program,
    declarations: &GlslEsDeclarations,
    stage: Stage,
    windows: StorageWindows,
    external: &dyn Fn(&str) -> bool,
) -> Result<String, String> {
    let mut out = String::new();
    if stage == Stage::Vertex {
        for (location, _, attribute) in program.locations() {
            let ty = input_type(program, attribute);
            let precision = precision::attribute(declarations, attribute).qualifier();
            write_conditional(&mut out, program.attribute_condition(attribute).as_deref(), |out| {
                let _ = writeln!(out, "layout(location = {location}) in {precision} {ty} a_{};", attribute.name);
            });
        }
    }
    let shared = blocks(program).filter(|&(_, stages)| stages == Stages::Both);
    let own = blocks(program).filter(|&(_, stages)| stages != Stages::Both && stage.reads(stages));
    for (buffer, _) in shared.chain(own) {
        let block = block(buffer)?;
        let is_storage = matches!(buffer.kind, BufferKind::Storage { .. });
        write_conditional(&mut out, program.variant_condition(buffer.variants).as_deref(), |out| {
            let prefix = format!("MLN_{}", buffer.name);
            match windows {
                StorageWindows::DefaultUniforms => {
                    if is_storage {
                        declare_default_flat_uniforms(out, declarations, block, buffer.name, &prefix);
                    } else {
                        declare_default_uniform_struct(out, declarations, block, buffer.name);
                    }
                }
                #[cfg(not(target_family = "wasm"))]
                StorageWindows::Single => {
                    let _ = writeln!(out, "layout(std140) uniform {} {{", block.name);
                    for member in block.members {
                        declare_member(out, declarations, block, member);
                    }
                    let _ = writeln!(out, "}} {};", buffer.name);
                    if is_storage {
                        declare_direct_member_macros(out, &prefix, buffer.name, block);
                    }
                }
            }
        });
    }
    for texture in program.textures {
        if texture.is_unused() || !stage.reads(texture.stages) {
            continue;
        }
        write_conditional(&mut out, program.variant_condition(texture.variants).as_deref(), |out| {
            if texture.is_depth_compare() {
                // GLSL ES 3.00 has no default precision for `sampler2DShadow`.
                let _ = writeln!(out, "uniform highp sampler2DShadow u_{};", texture.name);
            } else {
                #[cfg(not(target_family = "wasm"))]
                let sampler = if external(texture.name) { "samplerExternalOES" } else { "sampler2D" };
                #[cfg(target_family = "wasm")]
                let sampler = {
                    let _ = external;
                    "sampler2D"
                };
                let precision = precision::sampler(declarations, texture)
                    .map_or(String::new(), |precision| format!("{} ", precision.qualifier()));
                let _ = writeln!(out, "uniform {precision}{sampler} u_{};", texture.name);
            }
        });
    }
    Ok(out)
}

/// The buffers whose blocks `program`'s stages declare, but the
/// projection's, with the stages that read each: the paint parameters, if
/// the program reads them, and the program's own.
pub(crate) fn blocks(program: &Program) -> impl Iterator<Item = (&ProgramBuffer, Stages)> {
    let paint_params = program.paint_params.map(|stages| (&PAINT_PARAMS, stages));
    paint_params.into_iter().chain(program.buffers.iter().map(|buffer| (buffer, buffer.stages)))
}

/// The block of `buffer`. Fails for a vertex buffer, which GL ES binds as
/// attributes.
fn block(buffer: &ProgramBuffer) -> Result<&'static Block, String> {
    buffer.block().ok_or_else(|| format!("GL ES binds vertex buffer {} as attributes", buffer.name))
}

/// Writes per-field macros (`{prefix}_{member}` and `{prefix}_{member}(mln_i)`
/// for `Vec4Array`) reading non-padding members of `block` from the single-element
/// uniform block instance `instance`.
#[cfg(not(target_family = "wasm"))]
fn declare_direct_member_macros(out: &mut String, prefix: &str, instance: &str, block: &Block) {
    for member in block.members {
        if precision::is_pad(member) {
            continue;
        }
        let field = member.name;
        if matches!(member.ty, MemberType::Vec4Array(_)) {
            let _ = writeln!(out, "#define {prefix}_{field}(mln_i) {instance}.{field}[mln_i]");
        } else {
            let _ = writeln!(out, "#define {prefix}_{field} {instance}.{field}");
        }
    }
}

/// Declares each non-padding member of `block` as an independent top-level
/// default-block uniform (`mln_u_<name>_<member>`) with per-field macros
/// (`{prefix}_{member}`), so GLSL linkers (including ANGLE) dead-code-eliminate
/// individual unused fields instead of retaining an entire uniform struct.
fn declare_default_flat_uniforms(
    out: &mut String,
    declarations: &GlslEsDeclarations,
    block: &Block,
    name: &str,
    prefix: &str,
) {
    for member in block.members.iter().filter(|member| !precision::is_pad(member)) {
        let uniform_name = default_flat_uniform(name, member.name);
        let precision = precision::member(declarations, block, member).qualifier();
        let _ = match member.ty {
            MemberType::Float => writeln!(out, "uniform {precision} float {uniform_name};"),
            MemberType::Int => writeln!(out, "uniform {precision} int {uniform_name};"),
            MemberType::Uint => writeln!(out, "uniform {precision} uint {uniform_name};"),
            MemberType::Vec2 => writeln!(out, "uniform {precision} vec2 {uniform_name};"),
            MemberType::Vec3 => writeln!(out, "uniform {precision} vec3 {uniform_name};"),
            MemberType::Vec4 => writeln!(out, "uniform {precision} vec4 {uniform_name};"),
            MemberType::UVec4 => writeln!(out, "uniform {precision} uvec4 {uniform_name};"),
            MemberType::Mat4 => writeln!(out, "uniform {precision} mat4 {uniform_name};"),
            MemberType::Vec4Array(count) => writeln!(out, "uniform {precision} vec4 {uniform_name}[{count}];"),
        };
        let field = member.name;
        if matches!(member.ty, MemberType::Vec4Array(_)) {
            let _ = writeln!(out, "#define {prefix}_{field}(mln_i) {uniform_name}[mln_i]");
        } else {
            let _ = writeln!(out, "#define {prefix}_{field} {uniform_name}");
        }
    }
}

/// Declares a non-storage uniform block as a default-block `uniform struct`,
/// preserving `<name>.<member>` access in shader sources without any UBO.
fn declare_default_uniform_struct(out: &mut String, declarations: &GlslEsDeclarations, block: &Block, name: &str) {
    let members: Vec<&Member> = block.members.iter().filter(|member| !precision::is_pad(member)).collect();
    if members.is_empty() {
        return;
    }
    let _ = writeln!(out, "struct {} {{", block.name);
    for member in members {
        declare_member(out, declarations, block, member);
    }
    let _ = writeln!(out, "}};");
    let _ = writeln!(out, "uniform {} {name};", block.name);
}

/// Writes the declaration of `member` of `block`, of a program of
/// `declarations`.
fn declare_member(out: &mut String, declarations: &GlslEsDeclarations, block: &Block, member: &Member) {
    let precision = precision::member(declarations, block, member).qualifier();
    let name = member.name;
    let _ = match member.ty {
        MemberType::Float => writeln!(out, "    {precision} float {name};"),
        MemberType::Int => writeln!(out, "    {precision} int {name};"),
        MemberType::Uint => writeln!(out, "    {precision} uint {name};"),
        MemberType::Vec2 => writeln!(out, "    {precision} vec2 {name};"),
        MemberType::Vec3 => writeln!(out, "    {precision} vec3 {name};"),
        MemberType::Vec4 => writeln!(out, "    {precision} vec4 {name};"),
        MemberType::UVec4 => writeln!(out, "    {precision} uvec4 {name};"),
        MemberType::Mat4 => writeln!(out, "    {precision} mat4 {name};"),
        MemberType::Vec4Array(count) => writeln!(out, "    {precision} vec4 {name}[{count}];"),
    };
}

/// The GLSL type that reads `program`'s `attribute`: floats, as many as its
/// format has, or two of a property of one.
fn input_type(program: &Program, attribute: &Attribute) -> &'static str {
    let format = attribute_format(attribute.format);
    match format.components {
        1 if program.is_property(attribute) => "vec2",
        1 => "float",
        2 => "vec2",
        3 => "vec3",
        _ => "vec4",
    }
}
