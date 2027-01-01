//! The WGSL of the heatmaps' programs.

use mln_engine::draw::ground::wgsl::GROUND_VISIBILITY;
use mln_gfx::shaders::source::WgslSource;

const HEATMAP_VERTEX_HEAD: &str = mln_gfx::minify_wgsl!(
    r"
struct VertexOutput {
    @builtin(position) position: vec4<f32>,
#ifndef HAS_UNIFORM_u_weight
    @location(0) weight: f32,
#endif
    @location(1) extrude: vec2<f32>,
};

// Overlapping points add up even in the tails. Keep the density at the
// quad edge low enough to hide its square outline in dense clusters.
const ZERO: f32 = 1.0 / 255.0 / 128.0;
const GAUSS_COEF: f32 = 0.3989422804014327;

@vertex
fn main(in: VertexInput) -> VertexOutput {
    var out: VertexOutput;

    let drawable = drawableVector[globalIndex.value];

#ifdef HAS_UNIFORM_u_weight
    let weight = props.weight;
#else
    let weight = unpack_mix_float(row_quad(in.feature).zw, drawable.weight_t);
#endif

#ifdef HAS_UNIFORM_u_radius
    let radius = min(props.radius, 2048.0);
#else
    let radius = min(unpack_mix_float(row_quad(in.feature).xy, drawable.radius_t), 2048.0);
#endif

    let pos = vec2<f32>(f32(in.pos.x), f32(in.pos.y));
"
);

const HEATMAP_VERTEX_TAIL: &str = mln_gfx::minify_wgsl!(
    r"
    let S = sqrt(max(-2.0 * log(ZERO / (max(weight, ZERO) * max(props.intensity, ZERO) * GAUSS_COEF)), 0.0)) / 3.0;
    let extrude = S * unscaled_extrude;
    let scaled_extrude = extrude * radius * drawable.extrude_scale;

    let base = floor(pos * 0.5);
    let projection = projectionVector[globalIndex.value];
    // Over terrain, the kernel lies flat at the height of the ground under
    // its center. The ground in front of it doesn't hide it: its density
    // adds up in screen space.
#ifdef TERRAIN
    let ele = in.ground_height;
#else
    let ele = 0.0;
#endif
#ifdef PROJECTION_GLOBE
    let center_vector = projectToSphere(base + projection.translate, vec2<f32>(0.0, 0.0), projection);
    let corner_vector = globeRotateVector(center_vector, extrude * radius * drawable.globe_extrude_scale, projection);
    out.position = interpolateProjection(base + scaled_extrude, corner_vector, ele, projection);
#else
    out.position = projection.matrix * vec4<f32>(base + scaled_extrude, ele, 1.0);
#endif
#ifndef HAS_UNIFORM_u_weight
    out.weight = weight;
#endif
    out.extrude = extrude;

    return out;
}
"
);

const HEATMAP_FRAGMENT: &str = mln_gfx::minify_wgsl!(
    r"
struct FragmentInput {
#ifndef HAS_UNIFORM_u_weight
    @location(0) weight: f32,
#endif
    @location(1) extrude: vec2<f32>,
};

const GAUSS_COEF: f32 = 0.3989422804014327;

@fragment
fn main(in: FragmentInput) -> @location(0) vec4<f32> {
    let d = -0.5 * 3.0 * 3.0 * dot(in.extrude, in.extrude);
#ifdef HAS_UNIFORM_u_weight
    let weight = props.weight;
#else
    let weight = in.weight;
#endif
    let val = weight * props.intensity * GAUSS_COEF * exp(d);
    if (props.density_range > 0.0) {
        let scaled = val / props.density_range;
        let coarse = round(scaled * 255.0) / 255.0;
        let fine = (scaled - coarse) * 32.0;
        return max(vec4<f32>(coarse, -coarse, fine, -fine), vec4<f32>(0.0));
    }
    return vec4<f32>(val, 0.0, 0.0, 0.0);
}
"
);

pub(crate) const HEATMAP: WgslSource = WgslSource {
    vertex: &[
        HEATMAP_VERTEX_HEAD,
        mln_gfx::minify_wgsl!(
            "    let unscaled_extrude = fma(vec2<f32>(f32(in.pos.x & 1), f32(in.pos.y & 1)), vec2<f32>(2.0, 2.0), vec2<f32>(-1.0, -1.0));"
        ),
        HEATMAP_VERTEX_TAIL,
    ],
    fragment: &[HEATMAP_FRAGMENT],
    prelude: &[],
};

pub(crate) const HEATMAP_GRID: WgslSource = WgslSource {
    vertex: &[
        HEATMAP_VERTEX_HEAD,
        mln_gfx::minify_wgsl!("    let unscaled_extrude = in.extrude;"),
        HEATMAP_VERTEX_TAIL,
    ],
    fragment: &[HEATMAP_FRAGMENT],
    prelude: &[],
};

pub(crate) const HEATMAP_TEXTURE: WgslSource = WgslSource {
    vertex: &[mln_gfx::minify_wgsl!(
        r"
struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) tex_coord: vec2<f32>,
    @location(1) ray: vec3<f32>,
};

@vertex
fn main(in: VertexInput) -> VertexOutput {
    var out: VertexOutput;

    let quad_pos = vec2<f32>(f32(in.pos.x), f32(in.pos.y));
    out.position = vec4<f32>(quad_pos * vec2<f32>(2.0, -2.0) + vec2<f32>(-1.0, 1.0), 0.0, 1.0);
    out.ray = (ubo.globe_rays * out.position).xyz;
    out.tex_coord = quad_pos;

    return out;
}
"
    )],
    fragment: &[
        mln_gfx::minify_wgsl!(
            r"
struct FragmentInput {
    @builtin(position) position: vec4<f32>,
    @location(0) tex_coord: vec2<f32>,
    @location(1) ray: vec3<f32>,
};
"
        ),
        GROUND_VISIBILITY,
        mln_gfx::minify_wgsl!(
            r"

@fragment
fn main(in: FragmentInput) -> @location(0) vec4<f32> {
    var heat = textureSample(image, image_sampler, in.tex_coord);
#ifdef HEATMAP_SHAPES
    let refine = ubo.cubic_size.x > 0.0;
#else
    let refine = ubo.cubic_size.x > 0.0 && heat.r > 0.0;
#endif
    if (refine) {
        let f = fract(in.tex_coord * ubo.cubic_size - 0.5);
        let w = f * (1.0 - f) / 6.0;
        let lo = in.tex_coord - (1.0 + f) / ubo.cubic_size;
        let hi = in.tex_coord + (2.0 - f) / ubo.cubic_size;
        let left = textureSampleLevel(image, image_sampler, vec2<f32>(lo.x, in.tex_coord.y), 0.0);
        let right = textureSampleLevel(image, image_sampler, vec2<f32>(hi.x, in.tex_coord.y), 0.0);
        let top = textureSampleLevel(image, image_sampler, vec2<f32>(in.tex_coord.x, lo.y), 0.0);
        let bottom = textureSampleLevel(image, image_sampler, vec2<f32>(in.tex_coord.x, hi.y), 0.0);
        heat += w.x * ((2.0 - f.x) * (heat - left) + (1.0 + f.x) * (heat - right))
              + w.y * ((2.0 - f.y) * (heat - top) + (1.0 + f.y) * (heat - bottom));
    }
#ifdef HEATMAP_SHAPES
    let t = select(heat.r + heat.g + heat.b, ubo.density_range * ((heat.r - heat.g) + (heat.b - heat.a) / 32.0), ubo.density_range > 0.0);
#else
    let t = heat.r;
#endif
    let color = textureSample(color_ramp, color_ramp_sampler, vec2<f32>(t, 0.5)) * ubo.opacity;
#ifdef TERRAIN
    let ground = ground_depth_at(in.tex_coord);
    let inv_w = select(0.0, 1.0 / ground, ground > 0.0);
#else
    let inv_w = dot(in.tex_coord, ubo.inv_w_slope) + ubo.inv_w_intercept;
#endif
    var ndotl = paintParams.light_ambient.w;
    if (ubo.lighting_mix > 0.0 && paintParams.light_globe_dir.w > 0.0) {
        let ray = normalize(in.ray);
        let eye = ubo.globe_camera.xyz;
        let closest = eye - ray * dot(eye, ray);
        ndotl = mln_globe_ndotl(closest - ray * sqrt(max(1.0 - dot(closest, closest), 0.0)));
    }
    return mln_fog_at(mln_light(color, ndotl, ubo.lighting_mix), inv_w, in.position.xy);
}
"
        ),
    ],
    prelude: &[],
};

pub(crate) const HEATMAP_SHAPE: WgslSource = WgslSource {
    vertex: &[mln_gfx::minify_wgsl!(
        r"
struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) edge: vec4<f32>,
#ifdef HEATMAP_POLYGON
    @location(1) kind: f32,
#endif
};

// How far a strip reaches from its segment, in standard deviations: to
// where the segment's tail, at most peak * exp(-d^2 / 2) at distance d and
// over d more past a boundary's line (the normal tail's bound), no longer
// exceeds 1/16 of a color ramp step.
// Solve d^2 = 2 ln(peak / (zero d)) with one fixed-point step.
fn stripReach(peak: f32, mills: bool) -> f32 {
    let zero = 1.0 / 255.0 / 16.0;
    if (peak <= zero) { return 0.0; }
    let d = sqrt(2.0 * log(peak / zero));
    return min(select(d, sqrt(max(2.0 * log(peak / (zero * max(d, 1.0))), 0.0)), mills), 4.0);
}

@vertex
fn main(in: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    let drawable = drawableVector[globalIndex.value];
#ifdef HAS_UNIFORM_u_weight
    let weight = props.weight;
#else
    let weight = unpack_mix_float(row_quad(in.feature).zw, drawable.weight_t);
#endif
#ifdef HAS_UNIFORM_u_radius
    let radius = props.radius;
#else
    let radius = unpack_mix_float(row_quad(in.feature).xy, drawable.radius_t);
#endif
    let corner = vec2<f32>(in.corner);
    let startPos = vec2<f32>(in.start_pos);
    let endPos = vec2<f32>(in.end_pos);
    let pos = select(select(vec2<f32>(in.third_pos), endPos, corner.x > 0.0), startPos, corner.x < 0.0);
#ifdef TERRAIN
    // The strip of an edge between two triangles stands for both of theirs,
    // which cancel unless the triangles fold onto each other on the screen.
    let interior = any(in.neighbor_pos != in.third_pos);
    let ele = select(select(in.ground_height.z, in.ground_height.y, corner.x > 0.0), in.ground_height.x, corner.x < 0.0);
#else
    let ele = 0.0;
#endif
    let density = weight * props.intensity;
    let projection = projectionVector[globalIndex.value];
#ifdef HEATMAP_POLYGON
    out.kind = abs(corner.y);
#endif
    out.edge = vec4<f32>(0.0, 0.0, 0.0, density);
#ifdef HEATMAP_POLYGON
    // Fills wind clockwise. Reversed slivers from snapping or from the
    // globe's horizon cancel overlapping neighbours. Only terrain folds
    // add heat on both sides, so preserve their unsnapped orientation.
    if (corner.y == 0.0) {
#ifdef TERRAIN
        let pa = projectTileWithElevation(startPos, in.ground_height.x, projection);
        let pb = projectTileWithElevation(endPos, in.ground_height.y, projection);
        let pc = projectTileWithElevation(vec2<f32>(in.third_pos), in.ground_height.z, projection);
        out.edge.w = select(-density, density, dot(cross(pb.xyw - pa.xyw, pc.xyw - pa.xyw), pa.xyw) > 0.0);
#else
        out.edge.w = -density;
#endif
    }
#endif
    var shift = vec2<f32>(0.0, 0.0);
    if (corner.y != 0.0) {
        var delta = endPos - startPos;
        var side = sign(corner.y);
#ifdef TERRAIN
        var fold = false;
        // Express the projected slope in the horizontal plane of the kernel.
        // Otherwise the strip can fold over itself on a steep descent.
        if (in.ground_height.x != in.ground_height.y || in.ground_height.x != in.ground_height.z || in.ground_height.x != in.ground_height.w) {
            let p = projectTileWithElevation(startPos, in.ground_height.x, projection);
            let q = projectTileWithElevation(endPos, in.ground_height.y, projection);
            let px = projectTileWithElevation(startPos + vec2<f32>(16.0, 0.0), in.ground_height.x, projection);
            let py = projectTileWithElevation(startPos + vec2<f32>(0.0, 16.0), in.ground_height.x, projection);
            let dx = px.xy * p.w - p.xy * px.w;
            let dy = py.xy * p.w - p.xy * py.w;
            let d = q.xy * p.w - p.xy * q.w;
            let det = dx.x * dy.y - dx.y * dy.x;
            if (abs(det) > 0.000001 && dot(d, d) > 0.0) {
                delta = vec2<f32>(d.x * dy.y - d.y * dy.x, dx.x * d.y - dx.y * d.x) * (16.0 / det);
                if (abs(corner.y) < 3.0) {
                    let r = projectTileWithElevation(vec2<f32>(in.third_pos), in.ground_height.z, projection);
                    let other = r.xy * p.w - p.xy * r.w;
                    let turn = d.x * other.y - d.y * other.x;
                    side *= sign(turn * det);
                    if (interior) {
                        let n = projectTileWithElevation(vec2<f32>(in.neighbor_pos), in.ground_height.w, projection);
                        let across = n.xy * p.w - p.xy * n.w;
                        fold = turn * (d.x * across.y - d.y * across.x) > 0.0;
                    }
                }
            }
        }
        if (interior && !fold) {
            out.position = vec4<f32>(2.0, 2.0, 0.0, 1.0);
            return out;
        }
#endif
        let axis = normalize(delta);
        var scale = drawable.extrude_scale;
#ifdef PROJECTION_GLOBE
        let midY = 0.5 * (startPos.y + endPos.y);
        let radiansPerUnit = 6.28318530718 * projection.tile_mercator_coords.z * circumferenceRatioAtTileY(midY, projection);
        scale = mix(scale, drawable.globe_extrude_scale / radiansPerUnit, projection.projection_transition);
#endif
        let clampedRadius = clamp(radius, 1.0, 2048.0);
        let sigma = clampedRadius * scale / 3.0;
        let isLine = corner.y >= 3.0;
        let len = length(delta) / sigma;
        // A strip reaches as far across as past its ends, by its density
        // alone: the tails of collinear short edges add up to a long edge's.
        let peak = max(density, 0.0) * select(0.3989422804014327, 1.0, isLine);
        let reach = stripReach(peak, !isLine);
        var offset = (corner - sign(corner)) * reach;
        // Each end of a boundary strip is a trapezoid whose slanted side
        // touches the circle of the strip's reach around the endpoint at
        // 60 degrees: the smallest such trapezoid that holds the circle's
        // quarter.
        offset.x *= select(0.5773503, 1.1547005, abs(corner.y) < 1.5);
        if (isLine) { offset = vec2<f32>(corner.x - sign(corner.x), corner.y - 5.0) * (0.5 * reach); }
        shift = (axis * offset.x + vec2<f32>(-axis.y, axis.x) * offset.y) * (clampedRadius / 3.0);
        let ends = max(sign(vec2<f32>(corner.x, -corner.x)), vec2<f32>(0.0, 0.0)) * len;
        out.edge = vec4<f32>(ends + vec2<f32>(offset.x, -offset.x), offset.y, density);
        if (!isLine) {
            out.edge.z = abs(offset.y);
#ifdef TERRAIN
            out.edge.w = -side * density * select(1.0, 2.0, interior);
#else
            out.edge.w = -side * density;
#endif
        }
    }
    let flatPos = pos + shift * drawable.extrude_scale;
#ifdef PROJECTION_GLOBE
    var sphere = projectToSphere(pos + projection.translate, pos, projection);
    if (corner.y != 0.0) {
        sphere = globeRotateVector(sphere, shift * drawable.globe_extrude_scale, projection);
    }
    out.position = interpolateProjection(flatPos, sphere, ele, projection);
#else
    out.position = projectTileWithElevation(flatPos, ele, projection);
#endif
    return out;
}
"
    )],
    fragment: &[mln_gfx::minify_wgsl!(
        r"
#ifdef HEATMAP_POLYGON
fn mass(uv: vec2<f32>) -> f32 {
    let coord = (uv * 32.0 + 0.5) / 33.0;
    return textureSampleLevel(integral, integral_sampler, coord, 0.0).r;
}

fn tail(t: f32, h: f32, dt: f32, dh: f32) -> f32 {
    // At an endpoint the angle is undefined. Take the limit from the
    // right, consistent with the rasterizer including left edges.
    let atEnd = abs(t) + abs(h) < 0.001 * (abs(dt) + abs(dh));
    let along = select(t, dt, atEnd);
    let across = select(abs(h), abs(dh), atEnd);
    let u = abs(along) / max(abs(along) + across, 0.000001);
    return sign(along) * mass(vec2<f32>(u, h * 0.25));
}
#else
// Φ(t) − 1/2, the share of a unit Gaussian between 0 and t standard
// deviations, from Abramowitz and Stegun's erf 7.1.26 (error < 1.5e-7).
// A table lookup per end would cost more: the lookups of neighboring
// fragments land rows apart, and on small texture caches they miss.
fn normalIntegral(t: f32) -> f32 {
    let x = abs(t) * 0.7071067811865476;
    let k = 1.0 / (1.0 + 0.3275911 * x);
    let poly = ((((1.061405429 * k - 1.453152027) * k + 1.421413741) * k - 0.284496736) * k + 0.254829592) * k;
    return sign(t) * 0.5 * (1.0 - poly * exp(-x * x));
}
#endif

@fragment
fn main(
    @location(0) edge: vec4<f32>,
#ifdef HEATMAP_POLYGON
    @location(1) kind: f32,
    @builtin(front_facing) front: bool,
#endif
) -> @location(0) vec4<f32> {
    var density = edge.w;
#ifdef HEATMAP_POLYGON
    let dx = dpdx(edge.xyz);
    if (kind > 0.5) {
        density *= tail(edge.x, edge.z, dx.x, dx.z) + tail(edge.y, edge.z, dx.y, dx.z);
    } else {
        density = select(-density, density, front);
    }
#else
    density *= (normalIntegral(edge.x) + normalIntegral(edge.y)) * exp(-0.5 * edge.z * edge.z);
#endif
    if (props.density_range > 0.0) {
        let scaled = density / props.density_range;
        let coarse = round(scaled * 255.0) / 255.0;
        let fine = (scaled - coarse) * 32.0;
        return max(vec4<f32>(coarse, -coarse, fine, -fine), vec4<f32>(0.0));
    }
    let whole = round(density * 256.0) / 256.0;
    return vec4<f32>(0.0, whole, density - whole, 0.0);
}
"
    )],
    prelude: &[],
};
