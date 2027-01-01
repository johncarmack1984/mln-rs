use mln_engine::draw::ground::hlsl::GROUND_VISIBILITY;
use mln_gfx::shaders::source::HlslSource;

const PACKED: &str = mln_gfx::minify_hlsl!(
    "float2 extrusion(VertexInput input) { return modulo(float2(input.a_pos), 2.0) * 2.0 - 1.0; }"
);

const VERTEX: &str = mln_gfx::minify_hlsl!(
    r"
// Overlapping points add up even in the tails. Keep the density at the
// quad edge low enough to hide its square outline in dense clusters.
static const float ZERO = 1.0 / 255.0 / 128.0;

// Gaussian kernel coefficient: 1 / sqrt(2 * PI)
#define GAUSS_COEF 0.3989422804014327

Varyings main(VertexInput input) {
    Varyings output = (Varyings)0;
#if defined(HAS_UNIFORM_u_weight)
    float weight = props.weight;
#else
    float weight = unpack_mix_float(row_quad(ROW_DATA, input.a_feature).zw, drawableVector[ubo_index].weight_t);
#endif

#if defined(HAS_UNIFORM_u_radius)
    float radius = min(props.radius, 2048.0);
#else
    float radius = min(unpack_mix_float(row_quad(ROW_DATA, input.a_feature).xy, drawableVector[ubo_index].radius_t), 2048.0);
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
    float S = sqrt(max(-2.0 * log(ZERO / (max(weight, ZERO) * max(props.intensity, ZERO) * GAUSS_COEF)), 0.0)) / 3.0;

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
    float3 center_vector = projectToSphere(circle_center + MLN_PROJECTION.translate, float2(0.0, 0.0));
    float3 corner_vector = globeRotateVector(center_vector, extrude * radius * drawableVector[ubo_index].globe_extrude_scale);
    output.position = interpolateProjection(circle_center + scaled_extrude, corner_vector, ele);
#else
    output.position = mul(MLN_PROJECTION.matrix, float4(circle_center + scaled_extrude, ele, 1.0));
#endif

#if !defined(HAS_UNIFORM_u_weight)
    output.weight = weight;
#endif
    output.extrude = extrude;
    return output;
}
"
);

pub(crate) const HEATMAP: HlslSource = HlslSource {
    shared: mln_gfx::minify_hlsl!(
        r"
struct Varyings {
    float4 position : SV_Position;
#if !defined(HAS_UNIFORM_u_weight)
    float weight : TEXCOORD0;
#endif
    float2 extrude : TEXCOORD1;
};
"
    ),
    vertex: &[PACKED, VERTEX],
    fragment: &[mln_gfx::minify_hlsl!(
        r"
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

    if (props.density_range > 0.0) {
        float scaled = val / props.density_range;
        float coarse = round(scaled * 255.0) / 255.0;
        float fine = (scaled - coarse) * 32.0;
        return max(float4(coarse, -coarse, fine, -fine), float4(0.0, 0.0, 0.0, 0.0));
    }
    return float4(val, 0.0, 0.0, 0.0);
}
"
    )],
};

pub(crate) const HEATMAP_GRID: HlslSource = HlslSource {
    shared: HEATMAP.shared,
    vertex: &[mln_gfx::minify_hlsl!("float2 extrusion(VertexInput input) { return input.a_extrude; }"), VERTEX],
    fragment: HEATMAP.fragment,
};

pub(crate) const HEATMAP_TEXTURE: HlslSource = HlslSource {
    shared: mln_gfx::minify_hlsl!(
        r"
struct Varyings {
    float4 position : SV_Position;
    float2 pos : TEXCOORD0;
    float3 ray : TEXCOORD1;
};
"
    ),
    vertex: &[mln_gfx::minify_hlsl!(
        r"
Varyings main(VertexInput input) {
    Varyings output = (Varyings)0;
    float2 pos = float2(input.a_pos);
    output.position = float4(pos * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
    output.ray = mul(ubo.globe_rays, output.position).xyz;

    output.pos = pos;
    return output;
}
"
    )],
    fragment: &[
        GROUND_VISIBILITY,
        mln_gfx::minify_hlsl!(
            r"

float4 main(Varyings input) : SV_Target {
    float4 heat = image_texture.Sample(image_sampler, input.pos);
#ifdef HEATMAP_SHAPES
    bool refine = ubo.cubic_size.x > 0.0;
#else
    bool refine = ubo.cubic_size.x > 0.0 && heat.r > 0.0;
#endif
    if (refine) {
        float2 f = frac(input.pos * ubo.cubic_size - 0.5);
        float2 w = f * (1.0 - f) / 6.0;
        float2 lo = input.pos - (1.0 + f) / ubo.cubic_size;
        float2 hi = input.pos + (2.0 - f) / ubo.cubic_size;
        float4 left = image_texture.SampleLevel(image_sampler, float2(lo.x, input.pos.y), 0.0);
        float4 right = image_texture.SampleLevel(image_sampler, float2(hi.x, input.pos.y), 0.0);
        float4 top = image_texture.SampleLevel(image_sampler, float2(input.pos.x, lo.y), 0.0);
        float4 bottom = image_texture.SampleLevel(image_sampler, float2(input.pos.x, hi.y), 0.0);
        heat += w.x * ((2.0 - f.x) * (heat - left) + (1.0 + f.x) * (heat - right))
              + w.y * ((2.0 - f.y) * (heat - top) + (1.0 + f.y) * (heat - bottom));
    }
#ifdef HEATMAP_SHAPES
    float t = ubo.density_range > 0.0 ? ubo.density_range * ((heat.r - heat.g) + (heat.b - heat.a) / 32.0) : heat.r + heat.g + heat.b;
#else
    float t = heat.r;
#endif
    float4 color = color_ramp_texture.Sample(color_ramp_sampler, float2(t, 0.5)) * ubo.opacity;
#ifdef TERRAIN
    float ground = ground_depth_at(input.pos);
    float inv_w = ground > 0.0 ? 1.0 / ground : 0.0;
#else
    float inv_w = dot(input.pos, ubo.inv_w_slope) + ubo.inv_w_intercept;
#endif
    float ndotl = paintParams.light_ambient.w;
    if (ubo.lighting_mix > 0.0 && paintParams.light_globe_dir.w > 0.0) {
        float3 ray = normalize(input.ray);
        float3 eye = ubo.globe_camera.xyz;
        float3 closest = eye - ray * dot(eye, ray);
        ndotl = mln_globe_ndotl(closest - ray * sqrt(max(1.0 - dot(closest, closest), 0.0)));
    }
    return mln_fog_at(mln_light(color, ndotl, ubo.lighting_mix), inv_w, input.position.xy);
}
"
        ),
    ],
};

pub(crate) const HEATMAP_SHAPE: HlslSource = HlslSource {
    shared: mln_gfx::minify_hlsl!(
        r"
struct Varyings {
    float4 position : SV_Position;
    float4 edge : TEXCOORD0;
#ifdef HEATMAP_POLYGON
    float kind : TEXCOORD1;
#endif
};
"
    ),
    vertex: &[mln_gfx::minify_hlsl!(
        r"
// How far a strip reaches from its segment, in standard deviations: to
// where the segment's tail, at most peak * exp(-d^2 / 2) at distance d and
// over d more past a boundary's line (the normal tail's bound), no longer
// exceeds 1/16 of a color ramp step.
// Solve d^2 = 2 ln(peak / (zero d)) with one fixed-point step.
float stripReach(float peak, bool mills) {
    float zero = 1.0 / 255.0 / 16.0;
    if (peak <= zero) { return 0.0; }
    float d = sqrt(2.0 * log(peak / zero));
    return min(mills ? sqrt(max(2.0 * log(peak / (zero * max(d, 1.0))), 0.0)) : d, 4.0);
}

Varyings main(VertexInput input) {
    Varyings output = (Varyings)0;
#ifdef HAS_UNIFORM_u_weight
    float weight = props.weight;
#else
    float weight = unpack_mix_float(row_quad(ROW_DATA, input.a_feature).zw, drawableVector[ubo_index].weight_t);
#endif
#ifdef HAS_UNIFORM_u_radius
    float radius = props.radius;
#else
    float radius = unpack_mix_float(row_quad(ROW_DATA, input.a_feature).xy, drawableVector[ubo_index].radius_t);
#endif
    float2 corner = float2(input.a_corner);
    float2 startPos = float2(input.a_start_pos);
    float2 endPos = float2(input.a_end_pos);
    float2 pos = corner.x < 0.0 ? startPos : (corner.x > 0.0 ? endPos : float2(input.a_third_pos));
#ifdef TERRAIN
    // The strip of an edge between two triangles stands for both of theirs,
    // which cancel unless the triangles fold onto each other on the screen.
    bool interior = any(input.a_neighbor_pos != input.a_third_pos);
    float ele = corner.x < 0.0 ? input.a_ground_height.x : (corner.x > 0.0 ? input.a_ground_height.y : input.a_ground_height.z);
#else
    float ele = 0.0;
#endif
    float density = weight * props.intensity;
#ifdef HEATMAP_POLYGON
    output.kind = abs(corner.y);
#endif
    output.edge = float4(0.0, 0.0, 0.0, density);
#ifdef HEATMAP_POLYGON
    // Fills wind clockwise. Reversed slivers from snapping or from the
    // globe's horizon cancel overlapping neighbours. Only terrain folds
    // add heat on both sides, so preserve their unsnapped orientation.
    if (corner.y == 0.0) {
#ifdef TERRAIN
        float3 eles = input.a_ground_height.xyz;
        float4 pa = projectTileWithElevation(startPos, eles.x);
        float4 pb = projectTileWithElevation(endPos, eles.y);
        float4 pc = projectTileWithElevation(float2(input.a_third_pos), eles.z);
        output.edge.w = dot(cross(pb.xyw - pa.xyw, pc.xyw - pa.xyw), pa.xyw) > 0.0 ? density : -density;
#else
        output.edge.w = -density;
#endif
    }
#endif
    float2 shift = float2(0.0, 0.0);
    if (corner.y != 0.0) {
        float2 delta = endPos - startPos;
        float side = sign(corner.y);
#ifdef TERRAIN
        bool fold = false;
        // Express the projected slope in the horizontal plane of the kernel.
        // Otherwise the strip can fold over itself on a steep descent.
        if (input.a_ground_height.x != input.a_ground_height.y || input.a_ground_height.x != input.a_ground_height.z || input.a_ground_height.x != input.a_ground_height.w) {
            float4 p = projectTileWithElevation(startPos, input.a_ground_height.x);
            float4 q = projectTileWithElevation(endPos, input.a_ground_height.y);
            float4 px = projectTileWithElevation(startPos + float2(16.0, 0.0), input.a_ground_height.x);
            float4 py = projectTileWithElevation(startPos + float2(0.0, 16.0), input.a_ground_height.x);
            float2 dx = px.xy * p.w - p.xy * px.w;
            float2 dy = py.xy * p.w - p.xy * py.w;
            float2 d = q.xy * p.w - p.xy * q.w;
            float det = dx.x * dy.y - dx.y * dy.x;
            if (abs(det) > 0.000001 && dot(d, d) > 0.0) {
                delta = float2(d.x * dy.y - d.y * dy.x, dx.x * d.y - dx.y * d.x) * (16.0 / det);
                if (abs(corner.y) < 3.0) {
                    float4 r = projectTileWithElevation(float2(input.a_third_pos), input.a_ground_height.z);
                    float2 other = r.xy * p.w - p.xy * r.w;
                    float turn = d.x * other.y - d.y * other.x;
                    side *= sign(turn * det);
                    if (interior) {
                        float4 n = projectTileWithElevation(float2(input.a_neighbor_pos), input.a_ground_height.w);
                        float2 across = n.xy * p.w - p.xy * n.w;
                        fold = turn * (d.x * across.y - d.y * across.x) > 0.0;
                    }
                }
            }
        }
        if (interior && !fold) {
            output.position = float4(2.0, 2.0, 0.0, 1.0);
            return output;
        }
#endif
        float2 axis = normalize(delta);
        float scale = drawableVector[ubo_index].extrude_scale;
#ifdef PROJECTION_GLOBE
        float midY = 0.5 * (startPos.y + endPos.y);
        float radiansPerUnit = 6.28318530718 * MLN_PROJECTION.tile_mercator_coords.z * circumferenceRatioAtTileY(midY);
        scale = lerp(scale, drawableVector[ubo_index].globe_extrude_scale / radiansPerUnit, MLN_PROJECTION.projection_transition);
#endif
        float clampedRadius = clamp(radius, 1.0, 2048.0);
        float sigma = clampedRadius * scale / 3.0;
        bool isLine = corner.y >= 3.0;
        float len = length(delta) / sigma;
        // A strip reaches as far across as past its ends, by its density
        // alone: the tails of collinear short edges add up to a long edge's.
        float peak = max(density, 0.0) * (isLine ? 1.0 : 0.3989422804014327);
        float reach = stripReach(peak, !isLine);
        float2 offset = (corner - sign(corner)) * reach;
        // Each end of a boundary strip is a trapezoid whose slanted side
        // touches the circle of the strip's reach around the endpoint at
        // 60 degrees: the smallest such trapezoid that holds the circle's
        // quarter.
        offset.x *= abs(corner.y) < 1.5 ? 1.1547005 : 0.5773503;
        if (isLine) { offset = float2(corner.x - sign(corner.x), corner.y - 5.0) * (0.5 * reach); }
        shift = (axis * offset.x + float2(-axis.y, axis.x) * offset.y) * (clampedRadius / 3.0);
        float2 ends = max(sign(float2(corner.x, -corner.x)), float2(0.0, 0.0)) * len;
        output.edge = float4(ends + float2(offset.x, -offset.x), offset.y, density);
        if (!isLine) {
            output.edge.z = abs(offset.y);
#ifdef TERRAIN
            output.edge.w = -side * density * (interior ? 2.0 : 1.0);
#else
            output.edge.w = -side * density;
#endif
        }
    }
    float2 flatPos = pos + shift * drawableVector[ubo_index].extrude_scale;
#ifdef PROJECTION_GLOBE
    float3 sphere = projectToSphere(pos + MLN_PROJECTION.translate, pos);
    if (corner.y != 0.0) {
        sphere = globeRotateVector(sphere, shift * drawableVector[ubo_index].globe_extrude_scale);
    }
    output.position = interpolateProjection(flatPos, sphere, ele);
#else
    output.position = projectTileWithElevation(flatPos, ele);
#endif
    return output;
}
"
    )],
    fragment: &[mln_gfx::minify_hlsl!(
        r"
#ifdef HEATMAP_POLYGON
float mass(float2 uv) {
    float2 coord = (uv * 32.0 + 0.5) / 33.0;
    return integral_texture.SampleLevel(integral_sampler, coord, 0.0).r;
}

float tail(float t, float h, float dt, float dh) {
    bool atEnd = abs(t) + abs(h) < 0.001 * (abs(dt) + abs(dh));
    float along = atEnd ? dt : t;
    float across = atEnd ? abs(dh) : abs(h);
    float u = abs(along) / max(abs(along) + across, 0.000001);
    return sign(along) * mass(float2(u, h * 0.25));
}
#else
// Φ(t) − 1/2, the share of a unit Gaussian between 0 and t standard
// deviations, from Abramowitz and Stegun's erf 7.1.26 (error < 1.5e-7).
// A table lookup per end would cost more: the lookups of neighboring
// fragments land rows apart, and on small texture caches they miss.
float normalIntegral(float t) {
    float x = abs(t) * 0.7071067811865476;
    float k = 1.0 / (1.0 + 0.3275911 * x);
    float poly = ((((1.061405429 * k - 1.453152027) * k + 1.421413741) * k - 0.284496736) * k + 0.254829592) * k;
    return sign(t) * 0.5 * (1.0 - poly * exp(-x * x));
}
#endif

float4 main(
    Varyings input
#ifdef HEATMAP_POLYGON
    , bool front : SV_IsFrontFace
#endif
) : SV_Target {
    float4 edge = input.edge;
    float density = edge.w;
#ifdef HEATMAP_POLYGON
    float3 dx = ddx(edge.xyz);
    if (input.kind > 0.5) {
        density *= tail(edge.x, edge.z, dx.x, dx.z) + tail(edge.y, edge.z, dx.y, dx.z);
    } else if (!front) {
        density = -density;
    }
#else
    density *= (normalIntegral(edge.x) + normalIntegral(edge.y)) * exp(-0.5 * edge.z * edge.z);
#endif
    if (props.density_range > 0.0) {
        float scaled = density / props.density_range;
        float coarse = round(scaled * 255.0) / 255.0;
        float fine = (scaled - coarse) * 32.0;
        return max(float4(coarse, -coarse, fine, -fine), float4(0.0, 0.0, 0.0, 0.0));
    }
    float whole = round(density * 256.0) / 256.0;
    return float4(0.0, whole, density - whole, 0.0);
}
"
    )],
};
