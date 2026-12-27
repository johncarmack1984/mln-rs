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
// - On packed windows ([`ElementArray`]), a storage buffer's block is a flat
//   `vec4`/`uvec4` array and each per-field macro indexes only that member's
//   slot directly at `mln_global_index + mln_<buffer>_offset`, avoiding both
//   per-member active uniform blowup on link and whole-struct unpacking. On
//   single-element blocks, each per-field macro expands to `<buffer>.<member>`.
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
    Attribute, BufferKind, PAINT_PARAMS, PROJECTION, Program, ProgramBuffer, Projection, Stages, write_conditional,
};
use mln_gfx::shaders::source::GlslEsDeclarations;

use super::precision;
use super::shader_source::{ElementArray, StorageWindows};
use crate::enums::attribute_format;

/// The uniform that holds a draw's global index, in a stage that reads
/// elements of a storage buffer.
pub(crate) const GLOBAL_INDEX: &str = "mln_global_index";

/// The uniform that holds the element of the storage buffer `buffer` that
/// the window a draw binds holds at global index 0.
pub(crate) fn element_offset(buffer: &str) -> String {
    format!("mln_{buffer}_offset")
}

/// The engine's declarations that `stage`'s prelude reads: in a stage that
/// reads elements of storage buffers, the draw's global index, and in the
/// vertex stage of a program with a projection, its block and
/// `MLN_PROJECTION` / `MLN_PROJECTION_<member>`. GL binds windows of storage
/// buffers at multiples of `alignment` bytes.
pub(crate) fn engine(
    program: &Program,
    stage: Stage,
    alignment: usize,
    windows: StorageWindows,
) -> Result<String, String> {
    let mut out = String::new();
    if reads_windowed_elements(program, stage, alignment, windows)? {
        let _ = writeln!(out, "uniform highp int {GLOBAL_INDEX};");
    }
    if stage == Stage::Vertex {
        let block = ProjectionUBO::BLOCK;
        let declarations = &GlslEsDeclarations::DEFAULT;
        match program.projection {
            Projection::None => {}
            Projection::Own => {
                let _ = writeln!(out, "layout(std140) uniform {} {{", block.name);
                for member in block.members {
                    declare_member(&mut out, declarations, block, member);
                }
                out.push_str("} projection;\n#define MLN_PROJECTION\n");
                declare_direct_member_macros(&mut out, "MLN_PROJECTION", "projection", block);
            }
            Projection::PerDraw => {
                let elements = ElementArray::for_context(block.size, alignment, windows)?;
                if elements.is_window() {
                    declare_elements(&mut out, block, PROJECTION.name, "MLN_PROJECTION", elements);
                    out.push_str("#define MLN_PROJECTION\n");
                } else {
                    let _ = writeln!(out, "layout(std140) uniform {} {{", block.name);
                    for member in block.members {
                        declare_member(&mut out, declarations, block, member);
                    }
                    out.push_str("} projection;\n#define MLN_PROJECTION\n");
                    declare_direct_member_macros(&mut out, "MLN_PROJECTION", "projection", block);
                }
            }
        }
    }
    Ok(out)
}

/// Whether `stage` of `program` indexes any storage buffer through a packed
/// window (requiring `mln_global_index`).
fn reads_windowed_elements(
    program: &Program,
    stage: Stage,
    alignment: usize,
    windows: StorageWindows,
) -> Result<bool, String> {
    if stage == Stage::Vertex
        && program.projection == Projection::PerDraw
        && ElementArray::for_context(ProjectionUBO::BLOCK.size, alignment, windows)?.is_window()
    {
        return Ok(true);
    }
    for (buffer, stages) in blocks(program) {
        if stage.reads(stages)
            && let BufferKind::Storage { stride, .. } = buffer.kind
            && ElementArray::for_context(stride, alignment, windows)?.is_window()
        {
            return Ok(true);
        }
    }
    Ok(false)
}

/// The declarations of what `stage` of `program` reads: its attributes, its
/// blocks, with the paint parameters', and its textures' samplers, of the
/// textures that are `external` as external ones, as the program's GL ES
/// `declarations` qualify them. GL binds windows of storage buffers at
/// multiples of `alignment` bytes. Fails for a vertex buffer, which GL ES
/// binds as attributes, and a storage buffer whose elements no window holds.
pub(crate) fn program(
    program: &Program,
    declarations: &GlslEsDeclarations,
    stage: Stage,
    alignment: usize,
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
        let elements = match buffer.kind {
            BufferKind::Storage { stride, .. } => {
                let array = ElementArray::for_context(stride, alignment, windows)?;
                array.is_window().then_some(array)
            }
            _ => None,
        };
        write_conditional(&mut out, program.variant_condition(buffer.variants).as_deref(), |out| {
            let prefix = format!("MLN_{}", buffer.name);
            if let Some(elements) = elements {
                declare_elements(out, block, buffer.name, &prefix, elements);
            } else {
                let _ = writeln!(out, "layout(std140) uniform {} {{", block.name);
                for member in block.members {
                    declare_member(out, declarations, block, member);
                }
                let _ = writeln!(out, "}} {};", buffer.name);
                if is_storage {
                    declare_direct_member_macros(out, &prefix, buffer.name, block);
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
                let sampler = if external(texture.name) { "samplerExternalOES" } else { "sampler2D" };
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

/// Writes the declarations of the storage buffer `name` of elements of
/// `block`, a window of `elements` of them.
///
/// The uniform block is backed by a flat `vec4`/`uvec4` array rather than an
/// array of structs so each window registers a single active uniform instead
/// of `elements.len * block.members.len` entries (which causes super-linear
/// program link stalls on drivers such as Firefox's OpenGL backend). Each
/// non-padding member gets a direct macro `{prefix}_{field}` that loads only
/// its own slot(s) from `{name}_window.data`. Blocks with integer members use
/// `uvec4` and `uintBitsToFloat` so small integers are never flushed as
/// subnormal floats on FTZ hardware.
fn declare_elements(out: &mut String, block: &Block, name: &str, prefix: &str, elements: ElementArray) {
    let members: Vec<&Member> = block.members.iter().filter(|member| !precision::is_pad(member)).collect();
    let has_integers = members.iter().any(|member| matches!(member.ty, MemberType::Int | MemberType::Uint));
    let vec_ty = if has_integers { "uvec4" } else { "vec4" };
    let stride_vecs = elements.stride / 16;
    let total_vecs = elements.len * stride_vecs;
    let offset = element_offset(name);

    let _ = writeln!(out, "layout(std140) uniform {} {{", block.name);
    let _ = writeln!(out, "    highp {vec_ty} data[{total_vecs}];");
    let _ = writeln!(out, "}} {name}_window;");
    let _ = writeln!(out, "uniform highp int {offset};");

    let base = format!("({GLOBAL_INDEX} + {offset}) * {stride_vecs}");
    for member in &members {
        declare_packed_member_macro(out, name, prefix, &base, member, has_integers);
    }
}

/// Emits a macro (and a tiny helper for `Mat4`) reading `member` directly from
/// `{name}_window.data` at element base vector index `base`.
fn declare_packed_member_macro(
    out: &mut String,
    name: &str,
    prefix: &str,
    base: &str,
    member: &Member,
    has_integers: bool,
) {
    let slot = member.offset / 16;
    let lane = (member.offset % 16) / 4;
    let swizzle = match lane {
        0 => "x",
        1 => "y",
        2 => "z",
        _ => "w",
    };
    // `Vec2` is 8-byte aligned, so `lane` is always 0 or 2.
    let pair = if lane == 0 { "xy" } else { "zw" };
    let field = member.name;
    let float_expr = |raw: &str| {
        if has_integers { format!("uintBitsToFloat({raw})") } else { raw.to_owned() }
    };
    let vec_at = |index_expr: String| format!("{name}_window.data[{index_expr}]");
    let slot_idx = if slot == 0 { base.to_owned() } else { format!("{base} + {slot}") };
    match member.ty {
        MemberType::Float => {
            let expr = float_expr(&format!("{}.{swizzle}", vec_at(slot_idx)));
            let _ = writeln!(out, "#define {prefix}_{field} {expr}");
        }
        MemberType::Int => {
            let _ = writeln!(out, "#define {prefix}_{field} int({}.{swizzle})", vec_at(slot_idx));
        }
        MemberType::Uint => {
            let _ = writeln!(out, "#define {prefix}_{field} {}.{swizzle}", vec_at(slot_idx));
        }
        MemberType::Vec2 => {
            let expr = float_expr(&format!("{}.{pair}", vec_at(slot_idx)));
            let _ = writeln!(out, "#define {prefix}_{field} {expr}");
        }
        MemberType::Vec3 => {
            let expr = float_expr(&format!("{}.xyz", vec_at(slot_idx)));
            let _ = writeln!(out, "#define {prefix}_{field} {expr}");
        }
        MemberType::Vec4 => {
            let expr = float_expr(&vec_at(slot_idx));
            let _ = writeln!(out, "#define {prefix}_{field} {expr}");
        }
        MemberType::Vec4Array(_) => {
            let expr = float_expr(&vec_at(format!("{slot_idx} + int(mln_i)")));
            let _ = writeln!(out, "#define {prefix}_{field}(mln_i) {expr}");
        }
        MemberType::Mat4 => {
            let col = |c: usize| {
                let idx = if slot + c == 0 { "mln_b".to_owned() } else { format!("mln_b + {}", slot + c) };
                float_expr(&vec_at(idx))
            };
            let (c0, c1, c2, c3) = (col(0), col(1), col(2), col(3));
            let _ = writeln!(
                out,
                "highp mat4 mln_mat4_{name}_{field}(highp int mln_b) {{\n    return mat4({c0}, {c1}, {c2}, {c3});\n}}"
            );
            let _ = writeln!(out, "#define {prefix}_{field} mln_mat4_{name}_{field}({base})");
        }
    }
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
