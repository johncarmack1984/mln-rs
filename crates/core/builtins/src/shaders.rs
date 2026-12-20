//! The built-in layer types' programs ([`PROGRAMS`]), and every program a
//! map of the built-ins draws with: those and the engine's
//! ([`map_programs`]).

use mln_engine::shaders::projection_variants as variants;
#[cfg(any(feature = "layer-color-relief", feature = "layer-hillshade", feature = "layer-raster"))]
use mln_gfx::gfx_types::AttributeDataType::Short2;
use mln_gfx::projection_variant::ProjectionVariant;
#[cfg(any(feature = "layer-color-relief", feature = "layer-hillshade", feature = "layer-raster"))]
use mln_gfx::shaders::program::Attribute;
use mln_gfx::shaders::program::Program;
#[cfg(any(
    feature = "layer-background",
    feature = "layer-color-relief",
    feature = "layer-fill",
    feature = "layer-fill-extrusion",
    feature = "layer-heatmap",
    feature = "layer-hillshade",
    feature = "layer-line"
))]
use mln_gfx::shaders::program::{ProgramTexture, Stages};

#[cfg(feature = "layer-background")]
use crate::layers::background;
#[cfg(feature = "layer-circle")]
use crate::layers::circle;
#[cfg(feature = "layer-color-relief")]
use crate::layers::color_relief;
#[cfg(feature = "layer-fill")]
use crate::layers::fill;
#[cfg(feature = "layer-fill-extrusion")]
use crate::layers::fill_extrusion;
#[cfg(feature = "layer-heatmap")]
use crate::layers::heatmap;
#[cfg(feature = "layer-hillshade")]
use crate::layers::hillshade;
#[cfg(feature = "layer-line")]
use crate::layers::line;
#[cfg(feature = "layer-raster")]
use crate::layers::raster;
#[cfg(feature = "layer-symbol")]
use crate::layers::symbol;

/// Where a vertex samples the program's textures, in their texels.
#[cfg(any(feature = "layer-color-relief", feature = "layer-hillshade", feature = "layer-raster"))]
pub(crate) const TEXTURE_POS: Attribute = Attribute::new("texture_pos", Short2);

/// The image a program's fragment stage samples.
#[cfg(any(
    feature = "layer-background",
    feature = "layer-color-relief",
    feature = "layer-fill",
    feature = "layer-fill-extrusion",
    feature = "layer-heatmap",
    feature = "layer-hillshade",
    feature = "layer-line"
))]
pub(crate) const IMAGE: ProgramTexture = ProgramTexture::new("image", Stages::Fragment);

/// The programs the enabled built-in layer types draw with.
pub static PROGRAMS: &[&Program] = &[
    #[cfg(feature = "layer-background")]
    &background::programs::BACKGROUND,
    #[cfg(feature = "layer-background")]
    &background::programs::BACKGROUND_PATTERN,
    #[cfg(feature = "layer-circle")]
    &circle::programs::CIRCLE,
    #[cfg(feature = "layer-circle")]
    &circle::programs::CIRCLE_GRID,
    #[cfg(feature = "layer-fill")]
    &fill::programs::FILL,
    #[cfg(feature = "layer-fill")]
    &fill::programs::FILL_OUTLINE,
    #[cfg(feature = "layer-fill")]
    &fill::programs::FILL_PATTERN,
    #[cfg(feature = "layer-fill")]
    &fill::programs::FILL_OUTLINE_PATTERN,
    #[cfg(feature = "layer-fill")]
    &fill::programs::FILL_OUTLINE_INSTANCED,
    #[cfg(feature = "layer-fill")]
    &fill::programs::FILL_OUTLINE_PULLED,
    #[cfg(feature = "layer-fill")]
    &fill::programs::FILL_OUTLINE_PATTERN_INSTANCED,
    #[cfg(feature = "layer-line")]
    &line::programs::LINE,
    #[cfg(feature = "layer-line")]
    &line::programs::LINE_PATTERN,
    #[cfg(feature = "layer-line")]
    &line::programs::LINE_SDF,
    #[cfg(feature = "layer-raster")]
    &raster::programs::RASTER,
    #[cfg(feature = "layer-fill-extrusion")]
    &fill_extrusion::programs::FILL_EXTRUSION,
    #[cfg(feature = "layer-fill-extrusion")]
    &fill_extrusion::programs::FILL_EXTRUSION_INSTANCED,
    #[cfg(feature = "layer-fill-extrusion")]
    &fill_extrusion::programs::FILL_EXTRUSION_WALL,
    #[cfg(feature = "layer-fill-extrusion")]
    &fill_extrusion::programs::FILL_EXTRUSION_PULLED,
    #[cfg(feature = "layer-fill-extrusion")]
    &fill_extrusion::programs::FILL_EXTRUSION_PATTERN,
    #[cfg(feature = "layer-fill-extrusion")]
    &fill_extrusion::programs::FILL_EXTRUSION_PATTERN_INSTANCED,
    #[cfg(feature = "layer-fill-extrusion")]
    &fill_extrusion::programs::FILL_EXTRUSION_PATTERN_WALL,
    #[cfg(feature = "layer-fill-extrusion")]
    &fill_extrusion::programs::FILL_EXTRUSION_GROUND_OCCLUSION,
    #[cfg(feature = "layer-heatmap")]
    &heatmap::programs::HEATMAP,
    #[cfg(feature = "layer-heatmap")]
    &heatmap::programs::HEATMAP_GRID,
    #[cfg(feature = "layer-heatmap")]
    &heatmap::programs::HEATMAP_SHAPE,
    #[cfg(feature = "layer-heatmap")]
    &heatmap::programs::HEATMAP_TEXTURE,
    #[cfg(feature = "layer-hillshade")]
    &hillshade::programs::HILLSHADE,
    #[cfg(feature = "layer-hillshade")]
    &hillshade::programs::HILLSHADE_PREPARE,
    #[cfg(feature = "layer-hillshade")]
    &hillshade::programs::TERRAIN_HILLSHADE,
    #[cfg(feature = "layer-color-relief")]
    &color_relief::programs::COLOR_RELIEF,
    #[cfg(feature = "layer-symbol")]
    &symbol::programs::SYMBOL_ICON,
    #[cfg(feature = "layer-symbol")]
    &symbol::programs::SYMBOL_SDF,
    #[cfg(feature = "layer-symbol")]
    &symbol::programs::SYMBOL_TEXT_AND_ICON,
];

const CONFORMANCE: &[&Program] = &[
    #[cfg(feature = "gpu-conformance")]
    &crate::conformance::programs::VERTEX_TEXEL,
    #[cfg(feature = "gpu-conformance")]
    &crate::conformance::programs::TERRAIN_PROBE,
];

const _: () = Program::assert_textures_fit(PROGRAMS);
const _: () = Program::assert_textures_fit(CONFORMANCE);

/// Those of [`PROGRAMS`] with variants that stand on terrain: the programs
/// of the enabled built-in layer types that stand on it.
pub static STANDING: &[&Program] = &[
    #[cfg(feature = "layer-circle")]
    &circle::programs::CIRCLE,
    #[cfg(feature = "layer-circle")]
    &circle::programs::CIRCLE_GRID,
    #[cfg(feature = "layer-heatmap")]
    &heatmap::programs::HEATMAP,
    #[cfg(feature = "layer-heatmap")]
    &heatmap::programs::HEATMAP_GRID,
    #[cfg(feature = "layer-heatmap")]
    &heatmap::programs::HEATMAP_SHAPE,
    #[cfg(feature = "layer-heatmap")]
    &heatmap::programs::HEATMAP_TEXTURE,
    #[cfg(feature = "layer-fill-extrusion")]
    &fill_extrusion::programs::FILL_EXTRUSION,
    #[cfg(feature = "layer-fill-extrusion")]
    &fill_extrusion::programs::FILL_EXTRUSION_INSTANCED,
    #[cfg(feature = "layer-fill-extrusion")]
    &fill_extrusion::programs::FILL_EXTRUSION_WALL,
    #[cfg(feature = "layer-fill-extrusion")]
    &fill_extrusion::programs::FILL_EXTRUSION_PULLED,
    #[cfg(feature = "layer-fill-extrusion")]
    &fill_extrusion::programs::FILL_EXTRUSION_PATTERN,
    #[cfg(feature = "layer-fill-extrusion")]
    &fill_extrusion::programs::FILL_EXTRUSION_PATTERN_INSTANCED,
    #[cfg(feature = "layer-fill-extrusion")]
    &fill_extrusion::programs::FILL_EXTRUSION_PATTERN_WALL,
    #[cfg(feature = "layer-symbol")]
    &symbol::programs::SYMBOL_ICON,
    #[cfg(feature = "layer-symbol")]
    &symbol::programs::SYMBOL_SDF,
    #[cfg(feature = "layer-symbol")]
    &symbol::programs::SYMBOL_TEXT_AND_ICON,
];

/// Every program a map of the built-ins draws with: the engine's
/// (`mln_engine::shaders::PROGRAMS`), then the built-in layer types'.
pub fn map_programs() -> impl Iterator<Item = &'static Program> {
    mln_engine::shaders::PROGRAMS.iter().chain(PROGRAMS).copied()
}

/// All the map programs and, with `gpu-conformance`, the test programs.
pub fn every_program() -> impl Iterator<Item = &'static Program> {
    map_programs().chain(CONFORMANCE.iter().copied())
}

/// Whether `program`, one of [`every_program`], has variants that stand on
/// terrain: the engine's programs have none.
#[must_use]
pub fn stands(program: &Program) -> bool {
    STANDING.contains(&program)
}

/// The projection variants of `program`, one of [`every_program`].
#[must_use]
pub fn projection_variants(program: &Program) -> &'static [ProjectionVariant] {
    variants(stands(program))
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use mln_gfx::shaders::program::{BufferKind, ENGINE_DEFINES, TERRAIN_DEFINE, UNIFORM_DEFINE_PREFIX};

    use super::*;

    /// Defines that are internal to one shading language or graphics API rather
    /// than shared program variant defines across all backends. `TILE_CLIP` is
    /// WGSL-only (`Caps::shader_tile_clip`).
    const BACKEND_INTERNAL_DEFINES: &[&str] = &["GL_ES", "MLN_GL", "TILE_CLIP"];

    /// Extracts every preprocessor symbol tested by `#ifdef`, `#ifndef`,
    /// `#if defined(...)`, or `#elif defined(...)` in `source`, ignoring line
    /// comments and backend-internal defines.
    fn tested_defines(source: &str) -> BTreeSet<String> {
        let mut defines = BTreeSet::new();
        for raw_line in source.lines() {
            let line = raw_line.split("//").next().unwrap_or(raw_line).trim_start();
            let Some(rest) = line.strip_prefix('#') else {
                continue;
            };
            let rest = rest.trim_start();
            if let Some(arg) = rest.strip_prefix("ifdef").or_else(|| rest.strip_prefix("ifndef")) {
                if arg.starts_with(char::is_whitespace)
                    && let Some(ident) = take_ident(arg.trim_start())
                {
                    insert_define(&mut defines, ident);
                }
                continue;
            }
            if let Some(mut expr) = rest.strip_prefix("if").or_else(|| rest.strip_prefix("elif")) {
                if !expr.starts_with(|c: char| c.is_whitespace() || c == '(' || c == '!') {
                    continue;
                }
                while let Some(pos) = expr.find("defined") {
                    let before_ok = pos == 0 || !is_ident_char(expr.as_bytes()[pos - 1]);
                    let after = &expr[pos + "defined".len()..];
                    let after_ok = after.starts_with(|c: char| c.is_whitespace() || c == '(');
                    if before_ok && after_ok {
                        let trimmed = after.trim_start();
                        let ident_start = trimmed.strip_prefix('(').map_or(trimmed, str::trim_start);
                        if let Some(ident) = take_ident(ident_start) {
                            insert_define(&mut defines, ident);
                        }
                    }
                    expr = after;
                }
            }
        }
        defines
    }

    fn insert_define(defines: &mut BTreeSet<String>, ident: &str) {
        if !BACKEND_INTERNAL_DEFINES.contains(&ident) {
            defines.insert(ident.to_owned());
        }
    }

    fn is_ident_char(byte: u8) -> bool {
        byte.is_ascii_alphanumeric() || byte == b'_'
    }

    fn take_ident(text: &str) -> Option<&str> {
        let end = text.bytes().position(|b| !is_ident_char(b)).unwrap_or(text.len());
        (end > 0).then_some(&text[..end])
    }

    fn target_defines(program: &Program) -> Vec<(&'static str, BTreeSet<String>)> {
        let mut targets = Vec::new();
        if let Some(wgsl) = program.sources.wgsl {
            let mut set = BTreeSet::new();
            for text in [wgsl.prelude, wgsl.vertex, wgsl.fragment].into_iter().flatten() {
                set.extend(tested_defines(text));
            }
            targets.push(("wgsl", set));
        }
        if let Some(msl) = program.sources.msl {
            targets.push(("msl", tested_defines(msl.source)));
        }
        if let Some(hlsl) = program.sources.hlsl {
            let mut set = tested_defines(hlsl.shared);
            for section in hlsl.vertex.iter().chain(hlsl.fragment) {
                set.extend(tested_defines(section));
            }
            targets.push(("hlsl", set));
        }
        if let Some(glsl) = program.sources.glsl {
            let mut set = tested_defines(glsl.vertex);
            set.extend(tested_defines(glsl.fragment));
            targets.push(("glsl", set));
        }
        if let Some(glsl_es) = program.sources.glsl_es {
            let mut set = tested_defines(glsl_es.vertex);
            set.extend(tested_defines(glsl_es.fragment));
            targets.push(("glsl_es", set));
        }
        targets
    }

    #[test]
    fn preprocessor_define_extractor_parses_all_forms() {
        let source = r"
            #ifdef PROJECTION_GLOBE // defined(IGNORED)
            #  ifndef HAS_UNIFORM_u_color
            #if defined(ELEVATION_COLOR) && !defined(HAS_UNIFORM_u_opacity)
            #elif defined TERRAIN
            #ifdef GL_ES
            #ifndef MLN_GL
            // #ifdef COMMENTED_OUT
            int not_defined = 1;
        ";
        let expected: BTreeSet<String> =
            ["ELEVATION_COLOR", "HAS_UNIFORM_u_color", "HAS_UNIFORM_u_opacity", "PROJECTION_GLOBE", "TERRAIN"]
                .into_iter()
                .map(str::to_owned)
                .collect();
        assert_eq!(tested_defines(source), expected);
    }

    #[test]
    fn every_program_honors_the_same_defines_across_all_shader_targets() {
        for program in every_program() {
            let pulls_vertices = program.buffers.iter().any(|b| matches!(b.kind, BufferKind::Vertices(_)));
            assert!(program.sources.wgsl.is_some(), "{} is missing WGSL", program.name);
            assert!(program.sources.hlsl.is_some(), "{} is missing HLSL", program.name);
            assert!(program.sources.glsl.is_some(), "{} is missing GLSL", program.name);
            assert_eq!(
                program.sources.glsl_es.is_some(),
                !pulls_vertices,
                "{}: GLSL ES should be omitted iff the program pulls vertices from storage buffers",
                program.name,
            );

            for define in program.variant_defines() {
                assert!(program.defines.contains(&define), "{}: {define} is not one of its defines", program.name);
            }

            let targets = target_defines(program);
            assert!(targets.len() >= 3, "{} has fewer than 3 shader targets", program.name);
            let (first_backend, first_defines) = &targets[0];

            let declared_properties: BTreeSet<String> =
                program.properties.iter().map(|p| format!("HAS_UNIFORM_u_{}", p.name)).collect();

            for (backend, defines) in &targets {
                assert_eq!(
                    defines, first_defines,
                    "{}: defines tested in {backend} differ from {first_backend}",
                    program.name
                );

                let uniform_defines: BTreeSet<String> =
                    defines.iter().filter(|d| d.starts_with(UNIFORM_DEFINE_PREFIX)).cloned().collect();
                assert_eq!(
                    uniform_defines, declared_properties,
                    "{} ({backend}): HAS_UNIFORM_u_* defines do not match declared properties",
                    program.name
                );

                for define in defines {
                    if define.starts_with(UNIFORM_DEFINE_PREFIX) || ENGINE_DEFINES.contains(&define.as_str()) {
                        continue;
                    }
                    assert!(
                        program.defines.contains(&define.as_str()),
                        "{} ({backend}): shader tests undeclared define {define}",
                        program.name
                    );
                }

                for variant_define in program.variant_defines() {
                    assert!(
                        defines.contains(variant_define),
                        "{} ({backend}): missing declared variant define {variant_define}",
                        program.name
                    );
                }

                assert_eq!(
                    defines.contains(TERRAIN_DEFINE),
                    stands(program),
                    "{} ({backend}): TERRAIN define disagrees with STANDING",
                    program.name
                );
            }
        }
    }
}
