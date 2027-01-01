//! The built-in layer types' programs ([`PROGRAMS`]), and every program a
//! map of the built-ins draws with: those and the engine's
//! ([`map_programs`]).

#![cfg_attr(
    not(feature = "layers"),
    allow(
        dead_code,
        reason = "shared shader constants may be unused when only a subset of layer-* features is enabled"
    )
)]

use mln_engine::shaders::projection_variants as variants;
use mln_gfx::gfx_types::AttributeDataType::Short2;
use mln_gfx::projection_variant::ProjectionVariant;
use mln_gfx::shaders::program::{Attribute, Program, ProgramTexture, Stages};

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
pub(crate) const TEXTURE_POS: Attribute = Attribute::new("texture_pos", Short2);

/// The image a program's fragment stage samples.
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
    &circle::programs::CIRCLE_BUFFER,
    #[cfg(feature = "layer-fill")]
    &fill::programs::FILL,
    #[cfg(feature = "layer-fill")]
    &fill::programs::FILL_BUFFER,
    #[cfg(feature = "layer-fill")]
    &fill::programs::FILL_OUTLINE,
    #[cfg(feature = "layer-fill")]
    &fill::programs::FILL_OUTLINE_BUFFER,
    #[cfg(feature = "layer-fill")]
    &fill::programs::FILL_PATTERN,
    #[cfg(feature = "layer-fill")]
    &fill::programs::FILL_PATTERN_BUFFER,
    #[cfg(feature = "layer-fill")]
    &fill::programs::FILL_OUTLINE_PATTERN,
    #[cfg(feature = "layer-fill")]
    &fill::programs::FILL_OUTLINE_PATTERN_BUFFER,
    #[cfg(feature = "layer-fill")]
    &fill::programs::FILL_OUTLINE_INSTANCED,
    #[cfg(feature = "layer-fill")]
    &fill::programs::FILL_OUTLINE_INSTANCED_BUFFER,
    #[cfg(feature = "layer-fill")]
    &fill::programs::FILL_OUTLINE_PULLED,
    #[cfg(feature = "layer-fill")]
    &fill::programs::FILL_OUTLINE_PATTERN_INSTANCED,
    #[cfg(feature = "layer-fill")]
    &fill::programs::FILL_OUTLINE_PATTERN_INSTANCED_BUFFER,
    #[cfg(feature = "layer-line")]
    &line::programs::LINE,
    #[cfg(feature = "layer-line")]
    &line::programs::LINE_BUFFER,
    #[cfg(feature = "layer-line")]
    &line::programs::LINE_VIEWPORT,
    #[cfg(feature = "layer-line")]
    &line::programs::LINE_VIEWPORT_BUFFER,
    #[cfg(feature = "layer-line")]
    &line::programs::LINE_PATTERN,
    #[cfg(feature = "layer-line")]
    &line::programs::LINE_PATTERN_BUFFER,
    #[cfg(feature = "layer-line")]
    &line::programs::LINE_PATTERN_VIEWPORT,
    #[cfg(feature = "layer-line")]
    &line::programs::LINE_PATTERN_VIEWPORT_BUFFER,
    #[cfg(feature = "layer-line")]
    &line::programs::LINE_SDF,
    #[cfg(feature = "layer-line")]
    &line::programs::LINE_SDF_BUFFER,
    #[cfg(feature = "layer-line")]
    &line::programs::LINE_SDF_VIEWPORT,
    #[cfg(feature = "layer-line")]
    &line::programs::LINE_SDF_VIEWPORT_BUFFER,
    #[cfg(feature = "layer-raster")]
    &raster::programs::RASTER,
    #[cfg(feature = "layer-fill-extrusion")]
    &fill_extrusion::programs::FILL_EXTRUSION,
    #[cfg(feature = "layer-fill-extrusion")]
    &fill_extrusion::programs::FILL_EXTRUSION_BUFFER,
    #[cfg(feature = "layer-fill-extrusion")]
    &fill_extrusion::programs::FILL_EXTRUSION_INSTANCED,
    #[cfg(feature = "layer-fill-extrusion")]
    &fill_extrusion::programs::FILL_EXTRUSION_INSTANCED_BUFFER,
    #[cfg(feature = "layer-fill-extrusion")]
    &fill_extrusion::programs::FILL_EXTRUSION_WALL,
    #[cfg(feature = "layer-fill-extrusion")]
    &fill_extrusion::programs::FILL_EXTRUSION_WALL_BUFFER,
    #[cfg(feature = "layer-fill-extrusion")]
    &fill_extrusion::programs::FILL_EXTRUSION_PULLED,
    #[cfg(feature = "layer-fill-extrusion")]
    &fill_extrusion::programs::FILL_EXTRUSION_UNIFIED,
    #[cfg(feature = "layer-fill-extrusion")]
    &fill_extrusion::programs::FILL_EXTRUSION_PATTERN,
    #[cfg(feature = "layer-fill-extrusion")]
    &fill_extrusion::programs::FILL_EXTRUSION_PATTERN_BUFFER,
    #[cfg(feature = "layer-fill-extrusion")]
    &fill_extrusion::programs::FILL_EXTRUSION_PATTERN_INSTANCED,
    #[cfg(feature = "layer-fill-extrusion")]
    &fill_extrusion::programs::FILL_EXTRUSION_PATTERN_INSTANCED_BUFFER,
    #[cfg(feature = "layer-fill-extrusion")]
    &fill_extrusion::programs::FILL_EXTRUSION_PATTERN_WALL,
    #[cfg(feature = "layer-fill-extrusion")]
    &fill_extrusion::programs::FILL_EXTRUSION_PATTERN_WALL_BUFFER,
    #[cfg(feature = "layer-fill-extrusion")]
    &fill_extrusion::programs::FILL_EXTRUSION_GROUND_OCCLUSION,
    #[cfg(feature = "layer-fill-extrusion")]
    &fill_extrusion::programs::FILL_EXTRUSION_GROUND_OCCLUSION_BUFFER,
    #[cfg(feature = "layer-heatmap")]
    &heatmap::programs::HEATMAP,
    #[cfg(feature = "layer-heatmap")]
    &heatmap::programs::HEATMAP_BUFFER,
    #[cfg(feature = "layer-heatmap")]
    &heatmap::programs::HEATMAP_GRID,
    #[cfg(feature = "layer-heatmap")]
    &heatmap::programs::HEATMAP_GRID_BUFFER,
    #[cfg(feature = "layer-heatmap")]
    &heatmap::programs::HEATMAP_SHAPE,
    #[cfg(feature = "layer-heatmap")]
    &heatmap::programs::HEATMAP_SHAPE_BUFFER,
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
    &symbol::programs::SYMBOL_ICON_BUFFER,
    #[cfg(feature = "layer-symbol")]
    &symbol::programs::SYMBOL_SDF,
    #[cfg(feature = "layer-symbol")]
    &symbol::programs::SYMBOL_SDF_BUFFER,
    #[cfg(feature = "layer-symbol")]
    &symbol::programs::SYMBOL_TEXT_AND_ICON,
    #[cfg(feature = "layer-symbol")]
    &symbol::programs::SYMBOL_TEXT_AND_ICON_BUFFER,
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
    &circle::programs::CIRCLE_BUFFER,
    #[cfg(feature = "layer-heatmap")]
    &heatmap::programs::HEATMAP,
    #[cfg(feature = "layer-heatmap")]
    &heatmap::programs::HEATMAP_BUFFER,
    #[cfg(feature = "layer-heatmap")]
    &heatmap::programs::HEATMAP_GRID,
    #[cfg(feature = "layer-heatmap")]
    &heatmap::programs::HEATMAP_GRID_BUFFER,
    #[cfg(feature = "layer-heatmap")]
    &heatmap::programs::HEATMAP_SHAPE,
    #[cfg(feature = "layer-heatmap")]
    &heatmap::programs::HEATMAP_SHAPE_BUFFER,
    #[cfg(feature = "layer-heatmap")]
    &heatmap::programs::HEATMAP_TEXTURE,
    #[cfg(feature = "layer-fill-extrusion")]
    &fill_extrusion::programs::FILL_EXTRUSION,
    #[cfg(feature = "layer-fill-extrusion")]
    &fill_extrusion::programs::FILL_EXTRUSION_BUFFER,
    #[cfg(feature = "layer-fill-extrusion")]
    &fill_extrusion::programs::FILL_EXTRUSION_INSTANCED,
    #[cfg(feature = "layer-fill-extrusion")]
    &fill_extrusion::programs::FILL_EXTRUSION_INSTANCED_BUFFER,
    #[cfg(feature = "layer-fill-extrusion")]
    &fill_extrusion::programs::FILL_EXTRUSION_WALL,
    #[cfg(feature = "layer-fill-extrusion")]
    &fill_extrusion::programs::FILL_EXTRUSION_WALL_BUFFER,
    #[cfg(feature = "layer-fill-extrusion")]
    &fill_extrusion::programs::FILL_EXTRUSION_PULLED,
    #[cfg(feature = "layer-fill-extrusion")]
    &fill_extrusion::programs::FILL_EXTRUSION_UNIFIED,
    #[cfg(feature = "layer-fill-extrusion")]
    &fill_extrusion::programs::FILL_EXTRUSION_PATTERN,
    #[cfg(feature = "layer-fill-extrusion")]
    &fill_extrusion::programs::FILL_EXTRUSION_PATTERN_BUFFER,
    #[cfg(feature = "layer-fill-extrusion")]
    &fill_extrusion::programs::FILL_EXTRUSION_PATTERN_INSTANCED,
    #[cfg(feature = "layer-fill-extrusion")]
    &fill_extrusion::programs::FILL_EXTRUSION_PATTERN_INSTANCED_BUFFER,
    #[cfg(feature = "layer-fill-extrusion")]
    &fill_extrusion::programs::FILL_EXTRUSION_PATTERN_WALL,
    #[cfg(feature = "layer-fill-extrusion")]
    &fill_extrusion::programs::FILL_EXTRUSION_PATTERN_WALL_BUFFER,
    #[cfg(feature = "layer-symbol")]
    &symbol::programs::SYMBOL_ICON,
    #[cfg(feature = "layer-symbol")]
    &symbol::programs::SYMBOL_ICON_BUFFER,
    #[cfg(feature = "layer-symbol")]
    &symbol::programs::SYMBOL_SDF,
    #[cfg(feature = "layer-symbol")]
    &symbol::programs::SYMBOL_SDF_BUFFER,
    #[cfg(feature = "layer-symbol")]
    &symbol::programs::SYMBOL_TEXT_AND_ICON,
    #[cfg(feature = "layer-symbol")]
    &symbol::programs::SYMBOL_TEXT_AND_ICON_BUFFER,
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
    /// only enabled on backends with `Caps::shader_tile_clip` (WebGPU / WebGL2).
    const BACKEND_INTERNAL_DEFINES: &[&str] = &["GL_ES", "MLN_GL", "TILE_CLIP", "MLN_PER_VERTEX"];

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
        let helpers = program.sources.vertex_prelude;
        if let Some(wgsl) = program.sources.wgsl {
            let mut set = BTreeSet::new();
            for text in wgsl.prelude.iter().chain(wgsl.vertex).chain(wgsl.fragment) {
                set.extend(tested_defines(text));
            }
            set.extend(tested_defines(helpers.wgsl));
            targets.push(("wgsl", set));
        }
        if let Some(msl) = program.sources.msl {
            let mut tested = tested_defines(helpers.msl);
            for section in msl.source {
                tested.extend(tested_defines(section));
            }
            targets.push(("msl", tested));
        }
        if let Some(hlsl) = program.sources.hlsl {
            let mut set = tested_defines(hlsl.shared);
            for section in hlsl.vertex.iter().chain(hlsl.fragment) {
                set.extend(tested_defines(section));
            }
            set.extend(tested_defines(helpers.hlsl));
            targets.push(("hlsl", set));
        }
        if let Some(glsl) = program.sources.glsl {
            let mut set = BTreeSet::new();
            for section in glsl.vertex.iter().chain(glsl.fragment) {
                set.extend(tested_defines(section.glsl()));
            }
            set.extend(tested_defines(helpers.glsl));
            targets.push(("glsl", set));
        }
        if let Some(glsl_es) = program.sources.glsl_es {
            let mut set = BTreeSet::new();
            for section in glsl_es.vertex.iter().chain(glsl_es.fragment) {
                set.extend(tested_defines(section.glsl_es()));
            }
            set.extend(tested_defines(helpers.glsl_es));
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
    fn gl_es_reads_packed_feature_rows_at_high_precision() {
        for program in every_program() {
            if let Some(source) = program.sources.glsl_es
                && program.textures.iter().any(|texture| texture.name == "feature_rows")
            {
                assert!(source.declarations.highp_samplers.contains(&"feature_rows"), "{}", program.name);
            }
        }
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

    #[test]
    fn every_program_minifies_its_shader_sources() {
        use mln_gfx::shaders::minify::minified_len;

        assert_eq!(minified_len(mln_gfx::webgpu::PRELUDE, true), mln_gfx::webgpu::PRELUDE.len(), "webgpu::PRELUDE");
        assert_eq!(
            minified_len(mln_gfx::webgpu::mipmaps::SHADER, true),
            mln_gfx::webgpu::mipmaps::SHADER.len(),
            "webgpu::mipmaps::SHADER"
        );
        assert_eq!(
            minified_len(mln_gfx::webgpu::mipmaps::COMPUTE_SHADER, true),
            mln_gfx::webgpu::mipmaps::COMPUTE_SHADER.len(),
            "webgpu::mipmaps::COMPUTE_SHADER"
        );
        for program in every_program() {
            let helpers = program.sources.vertex_prelude;
            assert_eq!(minified_len(helpers.wgsl, true), helpers.wgsl.len(), "{} vertex_prelude.wgsl", program.name);
            assert_eq!(
                minified_len(helpers.glsl_es, false),
                helpers.glsl_es.len(),
                "{} vertex_prelude.glsl_es",
                program.name
            );
            assert_eq!(minified_len(helpers.msl, false), helpers.msl.len(), "{} vertex_prelude.msl", program.name);
            assert_eq!(minified_len(helpers.hlsl, false), helpers.hlsl.len(), "{} vertex_prelude.hlsl", program.name);
            if let Some(wgsl) = program.sources.wgsl {
                for (stage, sections) in
                    [("prelude", wgsl.prelude), ("vertex", wgsl.vertex), ("fragment", wgsl.fragment)]
                {
                    for (i, text) in sections.iter().enumerate() {
                        assert_eq!(minified_len(text, true), text.len(), "{} wgsl.{stage}[{i}]", program.name);
                    }
                }
            }
            if let Some(glsl_es) = program.sources.glsl_es {
                for (i, section) in glsl_es.vertex.iter().enumerate() {
                    let text = section.glsl_es();
                    assert_eq!(minified_len(text, false), text.len(), "{} glsl_es.vertex[{i}]", program.name);
                }
                for (i, section) in glsl_es.fragment.iter().enumerate() {
                    let text = section.glsl_es();
                    assert_eq!(minified_len(text, false), text.len(), "{} glsl_es.fragment[{i}]", program.name);
                }
            }
            if let Some(msl) = program.sources.msl {
                for (i, section) in msl.source.iter().enumerate() {
                    assert_eq!(minified_len(section, false), section.len(), "{} msl.source[{i}]", program.name);
                }
            }
            if let Some(hlsl) = program.sources.hlsl {
                assert_eq!(minified_len(hlsl.shared, false), hlsl.shared.len(), "{} hlsl.shared", program.name);
                for (i, section) in hlsl.vertex.iter().enumerate() {
                    assert_eq!(minified_len(section, false), section.len(), "{} hlsl.vertex[{i}]", program.name);
                }
                for (i, section) in hlsl.fragment.iter().enumerate() {
                    assert_eq!(minified_len(section, false), section.len(), "{} hlsl.fragment[{i}]", program.name);
                }
            }
        }
    }
}
