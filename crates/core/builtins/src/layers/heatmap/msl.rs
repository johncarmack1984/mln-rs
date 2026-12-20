//! The MSL of the heatmaps' programs.

use mln_engine::draw::ground::msl::ground_visibility;
use mln_gfx::shaders::source::MslSource;

macro_rules! heatmap_source {
    ($extrude:literal) => {
        concat!(
            r#"

struct FragmentStage {
    float4 position [[position, invariant]];
#if !defined(HAS_UNIFORM_u_weight)
    float weight;
#endif
    float2 extrude;
};

// Effective "0" in the kernel density texture to adjust the kernel size to;
// this empirically chosen number minimizes artifacts on overlapping kernels
// for typical heatmap cases (assuming clustered source)
constant const float ZERO = 1.0 / 255.0 / 16.0;

// Gaussian kernel coefficient: 1 / sqrt(2 * PI)
#define GAUSS_COEF 0.3989422804014327

FragmentStage vertex vertexMain(thread const VertexStage vertx [[stage_in]] MLN_VERTEX_BINDINGS) {

    device const HeatmapDrawableUBO& drawable = drawableVector[uboIndex];

#if defined(HAS_UNIFORM_u_weight)
    const auto weight = props.weight;
#else
    const auto weight = unpack_mix_float(vertx.weight, drawable.weight_t);
#endif
#if defined(HAS_UNIFORM_u_radius)
    const auto radius = props.radius;
#else
    const auto radius = unpack_mix_float(vertx.radius, drawable.radius_t);
#endif

"#,
            $extrude,
            r#"

    // This 'extrude' comes in ranging from [-1, -1], to [1, 1].  We'll use
    // it to produce the vertices of a square mesh framing the point feature
    // we're adding to the kernel density texture.  We'll also pass it as
    // a varying, so that the fragment shader can determine the distance of
    // each fragment from the point feature.
    // Before we do so, we need to scale it up sufficiently so that the
    // kernel falls effectively to zero at the edge of the mesh.
    // That is, we want to know S such that
    // weight * u_intensity * GAUSS_COEF * exp(-0.5 * 3.0^2 * S^2) == ZERO
    // Which solves to:
    // S = sqrt(-2.0 * log(ZERO / (weight * u_intensity * GAUSS_COEF))) / 3.0
    const float S = sqrt(-2.0 * log(ZERO / (max(weight, ZERO) * max(props.intensity, ZERO) * GAUSS_COEF))) / 3.0;

    // Pass the varying in units of radius
    const float2 extrude = S * unscaled_extrude;

    // Scale by radius and the zoom-based scale factor to produce actual
    // mesh position
    const float2 scaled_extrude = extrude * radius * drawable.extrude_scale;

    // multiply a_pos by 0.5, since we had it * 2 in order to sneak
    // in extrusion data
    const float2 circle_center = floor(float2(vertx.pos) * 0.5);
    device const ProjectionUBO& projection = projectionVector[uboIndex];
    // Over terrain, the kernel lies flat at the height of the ground under
    // its center. The ground in front of it doesn't hide it: its density
    // adds up in screen space.
#if defined(TERRAIN)
    const float ele = vertx.ground_height;
#else
    const float ele = 0.0;
#endif
#if defined(PROJECTION_GLOBE)
    const float3 center_vector = projectToSphere(circle_center, float2(0.0, 0.0), projection);
    const float3 corner_vector = globeRotateVector(center_vector, extrude * radius * drawable.globe_extrude_scale, projection);
    const float4 position = interpolateProjection(circle_center + scaled_extrude, corner_vector, ele, projection);
#else
    const float4 position = projection.matrix * float4(circle_center + scaled_extrude, ele, 1);
#endif

    return {
        .position    = position,
#if !defined(HAS_UNIFORM_u_weight)
        .weight      = weight,
#endif
        .extrude     = extrude,
    };
}

half4 fragment fragmentMain(FragmentStage in [[stage_in]] MLN_FRAGMENT_BINDINGS) {
    // Kernel density estimation with a Gaussian kernel of size 5x5
    const float d = -0.5 * 3.0 * 3.0 * dot(in.extrude, in.extrude);
#if defined(HAS_UNIFORM_u_weight)
    const float weight = props.weight;
#else
    const float weight = in.weight;
#endif
    const float val = weight * props.intensity * GAUSS_COEF * exp(d);

    if (props.density_range > 0.0) {
        float scaled = val / props.density_range;
        float coarse = round(scaled * 255.0) / 255.0;
        float fine = (scaled - coarse) * 32.0;
        return half4(max(float4(coarse, -coarse, fine, -fine), float4(0.0)));
    }
    return half4(val, 0.0, 0.0, 0.0);
}
"#,
        )
    };
}

pub(crate) const HEATMAP: MslSource = MslSource {
    vertex_main_function: r"vertexMain",
    fragment_main_function: r"fragmentMain",
    source: heatmap_source!("    const float2 unscaled_extrude = float2(glMod(float2(vertx.pos), 2.0) * 2.0 - 1.0);"),
    fast_math: true,
};

pub(crate) const HEATMAP_GRID: MslSource = MslSource {
    vertex_main_function: r"vertexMain",
    fragment_main_function: r"fragmentMain",
    source: heatmap_source!("    const float2 unscaled_extrude = vertx.extrude;"),
    fast_math: true,
};

pub(crate) const HEATMAP_TEXTURE: MslSource = MslSource {
    vertex_main_function: r"vertexMain",
    fragment_main_function: r"fragmentMain",
    source: concat!(
        ground_visibility!(),
        r"

struct FragmentStage {
    float4 position [[position, invariant]];
    float2 pos;
};


FragmentStage vertex vertexMain(thread const VertexStage vertx [[stage_in]] MLN_VERTEX_BINDINGS) {

    const float2 pos = float2(vertx.pos);
    const float4 position = ubo.matrix * float4(pos * paintParams.world_size, 0, 1);

    return {
        .position    = position,
        .pos         = pos,
    };
}

half4 fragment fragmentMain(FragmentStage in [[stage_in]] MLN_FRAGMENT_BINDINGS) {

    float4 heat = image.sample(image_sampler, in.pos);
#ifdef HEATMAP_SHAPES
    bool refine = ubo.cubic_size.x > 0.0;
#else
    bool refine = ubo.cubic_size.x > 0.0 && heat.r > 0.0;
#endif
    if (refine) {
        float2 f = fract(in.pos * ubo.cubic_size - 0.5);
        float2 w = f * (1.0 - f) / 6.0;
        float2 lo = in.pos - (1.0 + f) / ubo.cubic_size;
        float2 hi = in.pos + (2.0 - f) / ubo.cubic_size;
        float4 left = image.sample(image_sampler, float2(lo.x, in.pos.y), level(0.0));
        float4 right = image.sample(image_sampler, float2(hi.x, in.pos.y), level(0.0));
        float4 top = image.sample(image_sampler, float2(in.pos.x, lo.y), level(0.0));
        float4 bottom = image.sample(image_sampler, float2(in.pos.x, hi.y), level(0.0));
        heat += w.x * ((2.0 - f.x) * (heat - left) + (1.0 + f.x) * (heat - right))
              + w.y * ((2.0 - f.y) * (heat - top) + (1.0 + f.y) * (heat - bottom));
    }
#ifdef HEATMAP_SHAPES
    float t = ubo.density_range > 0.0 ? ubo.density_range * ((heat.r - heat.g) + (heat.b - heat.a) / 32.0) : heat.r + heat.g + heat.b;
#else
    float t = heat.r;
#endif
    float4 color = color_ramp.sample(color_ramp_sampler, float2(t, 0.5)) * ubo.opacity;
#if defined(TERRAIN)
    const float ground = ground_depth_at(in.pos, ground_depth);
    const float inv_w = ground > 0.0 ? 1.0 / ground : 0.0;
#else
    const float inv_w = dot(in.pos, ubo.inv_w_slope) + ubo.inv_w_intercept;
#endif
    return half4(mln_fog(color, inv_w, paintParams));
}
"
    ),
    fast_math: true,
};

pub(crate) const HEATMAP_SHAPE: MslSource = MslSource {
    vertex_main_function: "vertexMain",
    fragment_main_function: "fragmentMain",
    source: r"
struct FragmentStage {
    float4 position [[position, invariant]];
    float4 edge;
#ifdef HEATMAP_POLYGON
    float kind;
#endif
};

// How far a strip reaches from its segment, in standard deviations: to
// where the segment's tail, at most peak * exp(-d^2 / 2) at distance d and
// over d more past a boundary's line (the normal tail's bound), no longer
// exceeds what a point kernel leaves out (1/16 of a color ramp step).
// Solve d^2 = 2 ln(peak / (zero d)) with one fixed-point step.
float stripReach(float peak, bool mills) {
    float zero = 1.0 / 255.0 / 16.0;
    if (peak <= zero) { return 0.0; }
    float d = sqrt(2.0 * log(peak / zero));
    return min(mills ? sqrt(max(2.0 * log(peak / (zero * max(d, 1.0))), 0.0)) : d, 4.0);
}

FragmentStage vertex vertexMain(thread const VertexStage v [[stage_in]] MLN_VERTEX_BINDINGS) {
    device const HeatmapDrawableUBO& drawable = drawableVector[uboIndex];
#ifdef HAS_UNIFORM_u_weight
    float weight = props.weight;
#else
    float weight = unpack_mix_float(v.weight, drawable.weight_t);
#endif
#ifdef HAS_UNIFORM_u_radius
    float radius = props.radius;
#else
    float radius = unpack_mix_float(v.radius, drawable.radius_t);
#endif
    float2 corner = float2(v.corner);
    float2 startPos = float2(v.start_pos);
    float2 endPos = float2(v.end_pos);
    float2 pos = corner.x < 0.0 ? startPos : (corner.x > 0.0 ? endPos : float2(v.third_pos));
#ifdef TERRAIN
    // The strip of an edge between two triangles stands for both of theirs,
    // which cancel unless the triangles fold onto each other on the screen.
    bool interior = any(v.neighbor_pos != v.third_pos);
    float ele = corner.x < 0.0 ? v.ground_height.x : (corner.x > 0.0 ? v.ground_height.y : v.ground_height.z);
#else
    float ele = 0.0;
#endif
    float density = weight * props.intensity;
    device const ProjectionUBO& projection = projectionVector[uboIndex];
    float4 position;
#ifdef HEATMAP_POLYGON
    float kind = abs(corner.y);
#endif
    float4 edge = float4(0.0, 0.0, 0.0, density);
#ifdef HEATMAP_POLYGON
    // Sign each fill by its unrounded clip-space orientation so the fragment
    // shader negates slivers turned inside out by sub-pixel vertex snapping,
    // cancelling the overlap of their neighbours.
    if (corner.y == 0.0) {
#if defined(TERRAIN) || defined(PROJECTION_GLOBE)
#ifdef TERRAIN
        float3 eles = v.ground_height.xyz;
#else
        float3 eles = float3(0.0);
#endif
        float4 pa = projectTileWithElevation(startPos, eles.x, projection);
        float4 pb = projectTileWithElevation(endPos, eles.y, projection);
        float4 pc = projectTileWithElevation(float2(v.third_pos), eles.z, projection);
        edge.w = dot(cross(pb.xyw - pa.xyw, pc.xyw - pa.xyw), pa.xyw) > 0.0 ? density : -density;
#else
        // Flat fills are emitted clockwise on screen (front_facing == false).
        edge.w = -density;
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
        if (v.ground_height.x != v.ground_height.y || v.ground_height.x != v.ground_height.z || v.ground_height.x != v.ground_height.w) {
            float4 p = projectTileWithElevation(startPos, v.ground_height.x, projection);
            float4 q = projectTileWithElevation(endPos, v.ground_height.y, projection);
            float4 px = projectTileWithElevation(startPos + float2(16.0, 0.0), v.ground_height.x, projection);
            float4 py = projectTileWithElevation(startPos + float2(0.0, 16.0), v.ground_height.x, projection);
            float2 dx = px.xy * p.w - p.xy * px.w;
            float2 dy = py.xy * p.w - p.xy * py.w;
            float2 d = q.xy * p.w - p.xy * q.w;
            float det = dx.x * dy.y - dx.y * dy.x;
            if (abs(det) > 0.000001 && dot(d, d) > 0.0) {
                delta = float2(d.x * dy.y - d.y * dy.x, dx.x * d.y - dx.y * d.x) * (16.0 / det);
                if (abs(corner.y) < 3.0) {
                    float4 r = projectTileWithElevation(float2(v.third_pos), v.ground_height.z, projection);
                    float2 other = r.xy * p.w - p.xy * r.w;
                    float turn = d.x * other.y - d.y * other.x;
                    side *= sign(turn * det);
                    if (interior) {
                        float4 n = projectTileWithElevation(float2(v.neighbor_pos), v.ground_height.w, projection);
                        float2 across = n.xy * p.w - p.xy * n.w;
                        fold = turn * (d.x * across.y - d.y * across.x) > 0.0;
                    }
                }
            }
        }
        if (interior && !fold) {
#ifdef HEATMAP_POLYGON
            return {float4(2.0, 2.0, 0.0, 1.0), edge, kind};
#else
            return {float4(2.0, 2.0, 0.0, 1.0), edge};
#endif
        }
#endif
        float2 axis = normalize(delta);
        float scale = drawable.extrude_scale;
#ifdef PROJECTION_GLOBE
        float midY = 0.5 * (startPos.y + endPos.y);
        float radiansPerUnit = 6.28318530718 * projection.tile_mercator_coords.z * circumferenceRatioAtTileY(midY, projection);
        scale = mix(scale, drawable.globe_extrude_scale / radiansPerUnit, projection.projection_transition);
#endif
        float sigma = max(radius, 1.0) * scale / 3.0;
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
        shift = (axis * offset.x + float2(-axis.y, axis.x) * offset.y) * (max(radius, 1.0) / 3.0);
        float2 ends = max(sign(float2(corner.x, -corner.x)), float2(0.0, 0.0)) * len;
        edge = float4(ends + float2(offset.x, -offset.x), offset.y, density);
        if (!isLine) {
            edge.z = abs(offset.y);
#ifdef TERRAIN
            edge.w = -side * density * (interior ? 2.0 : 1.0);
#else
            edge.w = -side * density;
#endif
        }
    }
    float2 flatPos = pos + shift * drawable.extrude_scale;
#ifdef PROJECTION_GLOBE
    float3 sphere = projectToSphere(pos, pos, projection);
    if (corner.y != 0.0) {
        sphere = globeRotateVector(sphere, shift * drawable.globe_extrude_scale, projection);
    }
    position = interpolateProjection(flatPos, sphere, ele, projection);
#else
    position = projectTileWithElevation(flatPos, ele, projection);
#endif
#ifdef HEATMAP_POLYGON
    return {position, edge, kind};
#else
    return {position, edge};
#endif
}

#ifdef HEATMAP_POLYGON
float mass(float2 uv, texture2d<float> table, sampler s) {
    float2 coord = (uv * 32.0 + 0.5) / 33.0;
    float2 packedMass = table.sample(s, coord, level(0.0)).rg;
    return dot(packedMass, float2(256.0, 1.0) / 1028.0);
}

float tail(float t, float h, float dt, float dh, texture2d<float> table, sampler s) {
    bool atEnd = abs(t) + abs(h) < 0.001 * (abs(dt) + abs(dh));
    float along = atEnd ? dt : t;
    float across = atEnd ? abs(dh) : abs(h);
    float u = abs(along) / max(abs(along) + across, 0.000001);
    return sign(along) * mass(float2(u, h * 0.25), table, s);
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

half4 fragment fragmentMain(
    FragmentStage in [[stage_in]]
#ifdef HEATMAP_POLYGON
    , bool front [[front_facing]]
#endif
    MLN_FRAGMENT_BINDINGS
) {
    float4 edge = in.edge;
    float density = edge.w;
#ifdef HEATMAP_POLYGON
    float3 dx = dfdx(edge.xyz);
    if (in.kind > 0.5) {
        density *= tail(edge.x, edge.z, dx.x, dx.z, integral, integral_sampler) + tail(edge.y, edge.z, dx.y, dx.z, integral, integral_sampler);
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
        return half4(max(float4(coarse, -coarse, fine, -fine), float4(0.0)));
    }
    float whole = round(density * 256.0) / 256.0;
    return half4(0.0, whole, density - whole, 0.0);
}
",
    fast_math: true,
};
