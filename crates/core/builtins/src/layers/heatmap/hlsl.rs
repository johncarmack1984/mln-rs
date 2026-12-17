use mln_gfx::shaders::source::HlslSource;

const PACKED: &str = "float2 extrusion(VertexInput input) { return modulo(float2(input.a_pos), 2.0) * 2.0 - 1.0; }";

const VERTEX: &str = r"
// Effective '0' in the kernel density texture to adjust the kernel size to;
// this empirically chosen number minimizes artifacts on overlapping kernels
// for typical heatmap cases (assuming clustered source)
static const float ZERO = 1.0 / 255.0 / 16.0;

// Gaussian kernel coefficient: 1 / sqrt(2 * PI)
#define GAUSS_COEF 0.3989422804014327

Varyings main(VertexInput input) {
    Varyings output = (Varyings)0;
#if defined(HAS_UNIFORM_u_weight)
    float weight = props.weight;
#else
    float weight = unpack_mix_float(input.a_weight, drawableVector[ubo_index].weight_t);
#endif

#if defined(HAS_UNIFORM_u_radius)
    float radius = props.radius;
#else
    float radius = unpack_mix_float(input.a_radius, drawableVector[ubo_index].radius_t);
#endif

    float2 unscaled_extrude = extrusion(input);

    // This 'extrude' comes in ranging from [-1, -1], to [1, 1].  We'll use
    // it to produce the vertices of a square mesh framing the point feature
    // we're adding to the kernel density texture.  We'll also pass it as
    // a varying, so that the fragment shader can determine the distance of
    // each fragment from the point feature.
    // Before we do so, we need to scale it up sufficiently so that the
    // kernel falls effectively to zero at the edge of the mesh.
    // That is, we want to know S such that
    // weight * intensity * GAUSS_COEF * exp(-0.5 * 3.0^2 * S^2) == ZERO
    // Which solves to:
    // S = sqrt(-2.0 * log(ZERO / (weight * intensity * GAUSS_COEF))) / 3.0
    float S = sqrt(-2.0 * log(ZERO / (max(weight, ZERO) * max(props.intensity, ZERO) * GAUSS_COEF))) / 3.0;

    // Pass the varying in units of radius
    float2 extrude = S * unscaled_extrude;

    // Scale by radius and the zoom-based scale factor to produce actual
    // mesh position
    float2 scaled_extrude = extrude * radius * drawableVector[ubo_index].extrude_scale;

    // multiply input.a_pos by 0.5, since we had it * 2 in order to sneak
    // in extrusion data
    float2 circle_center = floor(float2(input.a_pos) * 0.5);
    // Over terrain, the kernel lies flat at the height of the ground under
    // its center. The ground in front of it doesn't hide it: its density
    // adds up in screen space.
#ifdef TERRAIN
    float ele = input.a_ground_height;
#else
    float ele = 0.0;
#endif
#ifdef PROJECTION_GLOBE
    float3 center_vector = projectToSphere(circle_center, float2(0.0, 0.0));
    float3 corner_vector = globeRotateVector(center_vector, extrude * radius * drawableVector[ubo_index].globe_extrude_scale);
    output.position = interpolateProjection(circle_center + scaled_extrude, corner_vector, ele);
#else
    output.position = mul(drawableVector[ubo_index].matrix, float4(circle_center + scaled_extrude, ele, 1.0));
#endif

#if !defined(HAS_UNIFORM_u_weight)
    output.weight = weight;
#endif
    output.extrude = extrude;
    return output;
}
";

pub(crate) const HEATMAP: HlslSource = HlslSource {
    shared: r"
struct Varyings {
    float4 position : SV_Position;
#if !defined(HAS_UNIFORM_u_weight)
    float weight : TEXCOORD0;
#endif
    float2 extrude : TEXCOORD1;
};
",
    vertex: &[PACKED, VERTEX],
    fragment: &[r"
// Gaussian kernel coefficient: 1 / sqrt(2 * PI)
#define GAUSS_COEF 0.3989422804014327

float4 main(Varyings input) : SV_Target {
    // Kernel density estimation with a Gaussian kernel of size 5x5
    float d = -0.5 * 3.0 * 3.0 * dot(input.extrude, input.extrude);
#if defined(HAS_UNIFORM_u_weight)
    float weight = props.weight;
#else
    float weight = input.weight;
#endif
    float val = weight * props.intensity * GAUSS_COEF * exp(d);

    return float4(val, 1.0, 1.0, 1.0);
}
"],
};

pub(crate) const HEATMAP_GRID: HlslSource = HlslSource {
    shared: HEATMAP.shared,
    vertex: &["float2 extrusion(VertexInput input) { return input.a_extrude; }", VERTEX],
    fragment: HEATMAP.fragment,
};

pub(crate) const HEATMAP_TEXTURE: HlslSource = HlslSource {
    shared: r"
struct Varyings {
    float4 position : SV_Position;
    float2 pos : TEXCOORD0;
};
",
    vertex: &[r"
Varyings main(VertexInput input) {
    Varyings output = (Varyings)0;
    float2 pos = float2(input.a_pos);
    output.position = mul(ubo.matrix, float4(pos * paintParams.world_size, 0.0, 1.0));

    output.pos = pos;
    return output;
}
"],
    fragment: &[r"
float4 main(Varyings input) : SV_Target {
    float t = image_texture.Sample(image_sampler, input.pos).r;
    float4 color = color_ramp_texture.Sample(color_ramp_sampler, float2(t, 0.5));
    return color * ubo.opacity;
}
"],
};
