//! The program both overlays draw with: solid-colored triangles whose
//! vertices are in logical pixels from the view's top-left corner.

#[cfg(feature = "glsl-es")]
use mln_plugin::GlslEsSource;
#[cfg(target_vendor = "apple")]
use mln_plugin::MslSource;
#[cfg(feature = "wgsl")]
use mln_plugin::WgslSource;
use mln_plugin::{
    AttributeDesc, AttributeFormat, Host, Program, ProgramDesc, ProjectionUniforms, Result, ShaderStages,
};

#[cfg(feature = "wgsl")]
const WGSL_VERTEX: &str = r"
struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) color: vec4<f32>,
};

@vertex
fn main(in: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    // `units_to_pixels` is half the view's size in logical pixels, its y
    // negated: down the view is down clip space.
    out.position = vec4<f32>(in.pos / paintParams.units_to_pixels + vec2<f32>(-1.0, 1.0), 0.0, 1.0);
    out.color = in.color;
    return out;
}
";

#[cfg(feature = "wgsl")]
const WGSL_FRAGMENT: &str = r"
struct FragmentInput {
    @location(0) color: vec4<f32>,
};

@fragment
fn main(in: FragmentInput) -> @location(0) vec4<f32> {
    return in.color;
}
";

#[cfg(feature = "glsl-es")]
const GLSL_VERTEX: &str = r"
MLN_LOC(0) out highp vec4 v_color;

void main() {
    // `units_to_pixels` is half the view's size in logical pixels, its y
    // negated: down the view is down clip space.
    gl_Position = vec4(a_pos / paintParams.units_to_pixels + vec2(-1.0, 1.0), 0.0, 1.0);
    v_color = a_color;
}
";

#[cfg(feature = "glsl-es")]
const GLSL_FRAGMENT: &str = r"
MLN_LOC(0) in highp vec4 v_color;

void main() {
    fragColor = v_color;
}
";

#[cfg(target_vendor = "apple")]
const MSL: &str = r"
struct FragmentStage {
    float4 position [[position, invariant]];
    float4 color;
};

FragmentStage vertex vertexMain(thread const VertexStage vertx [[stage_in]] MLN_VERTEX_BINDINGS) {
    // `units_to_pixels` is half the view's size in logical pixels, its y
    // negated: down the view is down clip space.
    return {
        .position = float4(vertx.pos / paintParams.units_to_pixels + float2(-1.0, 1.0), 0.0, 1.0),
        .color = vertx.color,
    };
}

half4 fragment fragmentMain(FragmentStage in [[stage_in]] MLN_FRAGMENT_BINDINGS) {
    return half4(in.color);
}
";

pub(crate) fn create_program(host: &Host<'_>, name: &str) -> Result<Program> {
    let attributes =
        [AttributeDesc::new("pos", AttributeFormat::Float2), AttributeDesc::new("color", AttributeFormat::Float4)];
    host.create_program(&ProgramDesc {
        name,
        buffers: &[],
        paint_params: Some(ShaderStages::Vertex),
        projection: ProjectionUniforms::None,
        clip_layer_depth: false,
        attributes: &attributes,
        instance_attributes: &[],
        textures: &[],
        properties: &[],
        #[cfg(feature = "wgsl")]
        wgsl: Some(WgslSource { vertex: WGSL_VERTEX, fragment: WGSL_FRAGMENT, prelude: "" }),
        #[cfg(not(feature = "wgsl"))]
        wgsl: None,
        #[cfg(target_vendor = "apple")]
        msl: Some(MslSource {
            vertex_main_function: "vertexMain",
            fragment_main_function: "fragmentMain",
            source: MSL,
            fast_math: true,
        }),
        #[cfg(not(target_vendor = "apple"))]
        msl: None,
        #[cfg(windows)]
        hlsl: Some(crate::hlsl::DEBUG_OVERLAYS),
        #[cfg(not(windows))]
        hlsl: None,
        spirv: mln_plugin::include_spirv!("shader.br"),
        #[cfg(feature = "glsl-es")]
        glsl_es: Some(GlslEsSource {
            vertex: GLSL_VERTEX,
            fragment: GLSL_FRAGMENT,
            member_precisions: &[],
            attribute_precisions: &[],
            highp_samplers: &[],
        }),
        #[cfg(not(feature = "glsl-es"))]
        glsl_es: None,
    })
}
