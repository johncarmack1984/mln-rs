pub(crate) use mln_gfx::webgpu::declaration;
pub(crate) mod shader_program;

#[cfg(test)]
mod tests {
    use mln_builtins::layers::circle::programs::CIRCLE;
    use mln_builtins::layers::fill_extrusion::programs::FILL_EXTRUSION_PULLED;
    use mln_engine::shaders::programs::CLIPPING_MASK;
    use mln_gfx::projection_variant::ProjectionVariant;
    use mln_gfx::shaders::program::{Program, Property};
    use mln_gfx::webgpu::declaration::{Declaration, DrawIndex};

    fn declaration(program: &'static Program, uniforms: &[Property], variant: ProjectionVariant) -> Declaration {
        let key = program.variant_key(uniforms, variant);
        Declaration::new(&key, false).unwrap()
    }

    /// The lines of `text` that declare a variable or a vertex input.
    fn variables(text: &str) -> Vec<&str> {
        text.lines().filter(|line| line.trim_start().starts_with('@')).collect()
    }

    #[test]
    fn a_program_declares_its_buffers_at_their_ids() {
        let declaration = declaration(&CLIPPING_MASK, &[], ProjectionVariant::Mercator);
        assert_eq!(
            variables(&declaration.declarations),
            [
                "@group(0) @binding(4) var<storage, read> projectionVector: array<ProjectionUBO>;",
                "@group(1) @binding(1) var<uniform> globalIndex: GlobalIndexUBO;",
            ]
        );
        assert_eq!(variables(&declaration.vertex_input), ["    @location(0) pos: vec2<i32>,"]);
        assert_eq!(declaration.index, DrawIndex::Uniform(1));
    }

    #[test]
    fn a_variant_declares_what_it_reads() {
        let plain = declaration(&CIRCLE, &[], ProjectionVariant::Mercator);
        assert_eq!(
            variables(&plain.declarations),
            [
                "@group(0) @binding(0) var<uniform> paintParams: GlobalPaintParamsUBO;",
                "@group(0) @binding(4) var<storage, read> projectionVector: array<ProjectionUBO>;",
                "@group(0) @binding(2) var<storage, read> drawableVector: array<CircleDrawableUBO>;",
                "@group(0) @binding(5) var<uniform> props: CircleEvaluatedPropsUBO;",
                "@group(1) @binding(1) var<uniform> globalIndex: GlobalIndexUBO;",
            ]
        );
        assert!(plain.vertex_input.contains("    @location(1) color: vec4<f32>,\n"));
        assert!(!plain.vertex_input.contains("ground_height"));

        // Over terrain, with its color from its uniform.
        let standing = declaration(&CIRCLE, &[Property::new("color")], ProjectionVariant::Terrain);
        assert!(!standing.vertex_input.contains(" color:"));
        assert!(standing.vertex_input.contains("    @location(8) ground_height: f32,\n"));
        assert!(standing.declarations.contains("@group(1) @binding(3) var ground_depth: texture_2d<f32>;\n"));
        assert!(!standing.declarations.contains("ground_depth_sampler"));
        assert_eq!(standing.index, DrawIndex::Uniform(2));
    }

    #[test]
    fn a_pulled_program_reads_its_vertices_as_words() {
        let declaration = declaration(&FILL_EXTRUSION_PULLED, &[], ProjectionVariant::Mercator);
        let vertices = "@group(0) @binding(7) var<storage, read> wallVertices: array<u32>;\n";
        assert!(declaration.declarations.contains(vertices));
        assert!(declaration.declarations.contains("var<storage, read> wallPaint: array<f32>;\n"));
        assert!(!declaration.declarations.contains("wallHeights"));
        assert_eq!(declaration.vertex_input, "");
    }
}
