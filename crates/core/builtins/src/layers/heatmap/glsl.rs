//! The GLSL (for Vulkan, OpenGL, and OpenGL ES) of the heatmaps'
//! programs.

use mln_engine::draw::ground::glsl::GROUND_VISIBILITY;
use mln_gfx::shaders::block::UniformBlock;
use mln_gfx::shaders::source::Precision::Low;
use mln_gfx::shaders::source::{GlslEsDeclarations, GlslEsSource, GlslSection, GlslSource};

use super::ubo::HeatmapDrawableUBO;

/// The precisions of the heatmaps' values.
const HEATMAP_DECLARATIONS: GlslEsDeclarations = GlslEsDeclarations {
    highp_samplers: &["feature_rows"],
    members: &[(HeatmapDrawableUBO::BLOCK, Low, &["weight_t", "radius_t"])],
    ..GlslEsDeclarations::DEFAULT
};

const HEATMAP_VERTEX_HEAD: GlslSection = mln_gfx::glsl_section!(
    r"

// Overlapping points add up even in the tails. Keep the density at the
// quad edge low enough to hide its square outline in dense clusters.
const highp float ZERO = 1.0 / 255.0 / 128.0;

// Gaussian kernel coefficient: 1 / sqrt(2 * PI)
#define GAUSS_COEF 0.3989422804014327

#if !defined(HAS_UNIFORM_u_weight)
MLN_LOC(0) out highp float v_weight;
#endif
MLN_LOC(1) out vec2 v_extrude;

void main() {
    highp float weight;
#if defined(HAS_UNIFORM_u_weight)
    weight = props.weight;
#else
    weight = unpack_mix_float(ROW_QUAD(uint(a_feature)).zw, MLN_drawableVector_weight_t);
#endif

    highp float radius;
#if defined(HAS_UNIFORM_u_radius)
    radius = props.radius;
#else
    radius = unpack_mix_float(ROW_QUAD(uint(a_feature)).xy, MLN_drawableVector_radius_t);
#endif
    radius = min(radius, 2048.0);

"
);

const HEATMAP_VERTEX_TAIL: GlslSection = mln_gfx::glsl_section!(
    r"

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
    vec2 extrude = S * unscaled_extrude;

    // Scale by radius and the zoom-based scale factor to produce actual
    // mesh position
    vec2 scaled_extrude = extrude * radius * MLN_drawableVector_extrude_scale;

    // multiply a_pos by 0.5, since we had it * 2 in order to sneak
    // in extrusion data
    vec2 circle_center = floor(vec2(a_pos) * 0.5);
    // Over terrain, the kernel lies flat at the height of the ground under
    // its center. The ground in front of it doesn't hide it: its density
    // adds up in screen space.
#ifdef TERRAIN
    highp float ele = a_ground_height;
#else
    highp float ele = 0.0;
#endif
#ifdef PROJECTION_GLOBE
    vec3 center_vector = projectToSphere(circle_center + MLN_PROJECTION_translate, vec2(0.0, 0.0));
    vec3 corner_vector = globeRotateVector(center_vector, extrude * radius * MLN_drawableVector_globe_extrude_scale);
    gl_Position = interpolateProjection(circle_center + scaled_extrude, corner_vector, ele);
#else
    gl_Position = MLN_PROJECTION_matrix * vec4(circle_center + scaled_extrude, ele, 1.0);
#endif

#if !defined(HAS_UNIFORM_u_weight)
    v_weight = weight;
#endif
    v_extrude = extrude;
}
"
);

const HEATMAP_FRAGMENT: GlslSection = mln_gfx::glsl_section!(
    r"

// Gaussian kernel coefficient: 1 / sqrt(2 * PI)
#define GAUSS_COEF 0.3989422804014327

#if !defined(HAS_UNIFORM_u_weight)
MLN_LOC(0) in highp float v_weight;
#endif
MLN_LOC(1) in vec2 v_extrude;

void main() {
    // Kernel density estimation with a Gaussian kernel of size 5x5
    float d = -0.5 * 3.0 * 3.0 * dot(v_extrude, v_extrude);
    highp float weight;
#if defined(HAS_UNIFORM_u_weight)
    weight = props.weight;
#else
    weight = v_weight;
#endif
    highp float val = weight * props.intensity * GAUSS_COEF * exp(d);

    if (props.density_range > 0.0) {
        highp float scaled = val / props.density_range;
        highp float coarse = round(scaled * 255.0) / 255.0;
        highp float fine = (scaled - coarse) * 32.0;
        fragColor = max(vec4(coarse, -coarse, fine, -fine), 0.0);
    } else {
        fragColor = vec4(val, 0.0, 0.0, 0.0);
    }
}
"
);

pub(crate) const HEATMAP: GlslSource = GlslSource {
    vertex: &[
        HEATMAP_VERTEX_HEAD,
        mln_gfx::glsl_section!("    vec2 unscaled_extrude = mod(vec2(a_pos), 2.0) * 2.0 - 1.0;"),
        HEATMAP_VERTEX_TAIL,
    ],
    fragment: &[HEATMAP_FRAGMENT],
};

pub(crate) const HEATMAP_ES: GlslEsSource = HEATMAP.es(&HEATMAP_DECLARATIONS);

pub(crate) const HEATMAP_GRID: GlslSource = GlslSource {
    vertex: &[
        HEATMAP_VERTEX_HEAD,
        mln_gfx::glsl_section!("    vec2 unscaled_extrude = a_extrude;"),
        HEATMAP_VERTEX_TAIL,
    ],
    fragment: &[HEATMAP_FRAGMENT],
};

pub(crate) const HEATMAP_GRID_ES: GlslEsSource = HEATMAP_GRID.es(&HEATMAP_DECLARATIONS);

pub(crate) const HEATMAP_TEXTURE: GlslSource = GlslSource {
    vertex: &[mln_gfx::glsl_section!(
        r"

MLN_LOC(0) out highp vec2 v_pos;
MLN_LOC(1) out highp vec3 v_ray;

void main() {
    vec2 pos = vec2(a_pos);
    gl_Position = vec4(pos * vec2(2.0, -2.0) + vec2(-1.0, 1.0), 0.0, 1.0);
    v_ray = (ubo.globe_rays * gl_Position).xyz;

#ifdef MLN_GL
    v_pos = vec2(pos.x, 1.0 - pos.y);
#else
    v_pos = pos;
#endif
}
"
    )],
    fragment: &[
        mln_gfx::glsl_section!(
            r"

MLN_LOC(0) in highp vec2 v_pos;
MLN_LOC(1) in highp vec3 v_ray;
"
        ),
        GROUND_VISIBILITY,
        mln_gfx::glsl_section!(
            r"

void main() {
    highp vec4 heat = texture(u_image, v_pos);
#ifdef HEATMAP_SHAPES
    bool refine = ubo.cubic_size.x > 0.0;
#else
    bool refine = ubo.cubic_size.x > 0.0 && heat.r > 0.0;
#endif
    if (refine) {
        highp vec2 f = fract(v_pos * ubo.cubic_size - 0.5);
        highp vec2 w = f * (1.0 - f) / 6.0;
        highp vec2 lo = v_pos - (1.0 + f) / ubo.cubic_size;
        highp vec2 hi = v_pos + (2.0 - f) / ubo.cubic_size;
        highp vec4 left = textureLod(u_image, vec2(lo.x, v_pos.y), 0.0);
        highp vec4 right = textureLod(u_image, vec2(hi.x, v_pos.y), 0.0);
        highp vec4 top = textureLod(u_image, vec2(v_pos.x, lo.y), 0.0);
        highp vec4 bottom = textureLod(u_image, vec2(v_pos.x, hi.y), 0.0);
        heat += w.x * ((2.0 - f.x) * (heat - left) + (1.0 + f.x) * (heat - right))
              + w.y * ((2.0 - f.y) * (heat - top) + (1.0 + f.y) * (heat - bottom));
    }
#ifdef HEATMAP_SHAPES
    float t = ubo.density_range > 0.0 ? ubo.density_range * ((heat.r - heat.g) + (heat.b - heat.a) / 32.0) : heat.r + heat.g + heat.b;
#else
    float t = heat.r;
#endif
    highp vec4 color = texture(u_color_ramp, vec2(t, 0.5)) * ubo.opacity;
#ifdef TERRAIN
    highp float ground = ground_depth_at(v_pos);
    highp float inv_w = ground > 0.0 ? 1.0 / ground : 0.0;
#else
#ifdef MLN_GL
    highp vec2 uv = vec2(v_pos.x, 1.0 - v_pos.y);
#else
    highp vec2 uv = v_pos;
#endif
    highp float inv_w = dot(uv, ubo.inv_w_slope) + ubo.inv_w_intercept;
#endif
    highp float ndotl = paintParams.light_ambient.w;
    if (ubo.lighting_mix > 0.0 && paintParams.light_globe_dir.w > 0.0) {
        highp vec3 ray = normalize(v_ray);
        highp vec3 eye = ubo.globe_camera.xyz;
        highp vec3 closest = eye - ray * dot(eye, ray);
        ndotl = mln_globe_ndotl(closest - ray * sqrt(max(1.0 - dot(closest, closest), 0.0)));
    }
    fragColor = mln_fog(mln_light(color, ndotl, ubo.lighting_mix), inv_w);
}
"
        ),
    ],
};

/// The ground's depth is the bits of `f32`s and the density target can be
/// `Rgba16Float` with values past `lowp`'s `[-2, 2]` range and sub-`1/256`
/// tails, so both samplers need `highp`.
pub(crate) const HEATMAP_TEXTURE_ES: GlslEsSource = HEATMAP_TEXTURE
    .es(&GlslEsDeclarations { highp_samplers: &["image", "ground_depth"], ..GlslEsDeclarations::DEFAULT });

pub(crate) const HEATMAP_SHAPE: GlslSource = GlslSource {
    vertex: &[mln_gfx::glsl_section!(
        r"
MLN_LOC(0) out highp vec4 v_edge;
#ifdef HEATMAP_POLYGON
MLN_LOC(1) out highp float v_kind;
#endif
// How far a strip reaches from its segment, in standard deviations: to
// where the segment's tail, at most peak * exp(-d^2 / 2) at distance d and
// over d more past a boundary's line (the normal tail's bound), no longer
// exceeds 1/16 of a color ramp step.
// Solve d^2 = 2 ln(peak / (zero d)) with one fixed-point step.
highp float stripReach(highp float peak, bool mills) {
    highp float zero = 1.0 / 255.0 / 16.0;
    if (peak <= zero) { return 0.0; }
    highp float d = sqrt(2.0 * log(peak / zero));
    return min(mills ? sqrt(max(2.0 * log(peak / (zero * max(d, 1.0))), 0.0)) : d, 4.0);
}

void main() {
    highp float weight;
#if defined(HAS_UNIFORM_u_weight)
    weight = props.weight;
#else
    weight = unpack_mix_float(ROW_QUAD(uint(a_feature)).zw, MLN_drawableVector_weight_t);
#endif
    highp float radius;
#if defined(HAS_UNIFORM_u_radius)
    radius = props.radius;
#else
    radius = unpack_mix_float(ROW_QUAD(uint(a_feature)).xy, MLN_drawableVector_radius_t);
#endif
    highp vec2 corner = vec2(a_corner);
    highp vec2 startPos = vec2(a_start_pos);
    highp vec2 endPos = vec2(a_end_pos);
    highp vec2 pos = corner.x < 0.0 ? startPos : (corner.x > 0.0 ? endPos : vec2(a_third_pos));
#ifdef TERRAIN
    // The strip of an edge between two triangles stands for both of theirs,
    // which cancel unless the triangles fold onto each other on the screen.
    bool interior = any(notEqual(a_neighbor_pos, a_third_pos));
    highp float ele = corner.x < 0.0 ? a_ground_height.x : (corner.x > 0.0 ? a_ground_height.y : a_ground_height.z);
#else
    highp float ele = 0.0;
#endif
    highp float density = weight * props.intensity;
#ifdef HEATMAP_POLYGON
    v_kind = abs(corner.y);
#endif
    v_edge = vec4(0.0, 0.0, 0.0, density);
#ifdef HEATMAP_POLYGON
    // Fills wind clockwise. Reversed slivers from snapping or from the
    // globe's horizon cancel overlapping neighbours. Only terrain folds
    // add heat on both sides, so preserve their unsnapped orientation.
    if (corner.y == 0.0) {
#ifdef TERRAIN
        highp vec3 eles = a_ground_height.xyz;
        highp vec4 pa = projectTileWithElevation(startPos, eles.x);
        highp vec4 pb = projectTileWithElevation(endPos, eles.y);
        highp vec4 pc = projectTileWithElevation(vec2(a_third_pos), eles.z);
        v_edge.w = dot(cross(pb.xyw - pa.xyw, pc.xyw - pa.xyw), pa.xyw) > 0.0 ? density : -density;
#else
        v_edge.w = -density;
#endif
    }
#endif
    highp vec2 shift = vec2(0.0, 0.0);
    if (corner.y != 0.0) {
        highp vec2 delta = endPos - startPos;
        highp float side = sign(corner.y);
#ifdef TERRAIN
        bool fold = false;
        // Express the projected slope in the horizontal plane of the kernel.
        // Otherwise the strip can fold over itself on a steep descent.
        if (a_ground_height.x != a_ground_height.y || a_ground_height.x != a_ground_height.z || a_ground_height.x != a_ground_height.w) {
            highp vec4 p = projectTileWithElevation(startPos, a_ground_height.x);
            highp vec4 q = projectTileWithElevation(endPos, a_ground_height.y);
            highp vec4 px = projectTileWithElevation(startPos + vec2(16.0, 0.0), a_ground_height.x);
            highp vec4 py = projectTileWithElevation(startPos + vec2(0.0, 16.0), a_ground_height.x);
            highp vec2 dx = px.xy * p.w - p.xy * px.w;
            highp vec2 dy = py.xy * p.w - p.xy * py.w;
            highp vec2 d = q.xy * p.w - p.xy * q.w;
            highp float det = dx.x * dy.y - dx.y * dy.x;
            if (abs(det) > 0.000001 && dot(d, d) > 0.0) {
                delta = vec2(d.x * dy.y - d.y * dy.x, dx.x * d.y - dx.y * d.x) * (16.0 / det);
                if (abs(corner.y) < 3.0) {
                    highp vec4 r = projectTileWithElevation(vec2(a_third_pos), a_ground_height.z);
                    highp vec2 other = r.xy * p.w - p.xy * r.w;
                    highp float turn = d.x * other.y - d.y * other.x;
                    side *= sign(turn * det);
                    if (interior) {
                        highp vec4 n = projectTileWithElevation(vec2(a_neighbor_pos), a_ground_height.w);
                        highp vec2 across = n.xy * p.w - p.xy * n.w;
                        fold = turn * (d.x * across.y - d.y * across.x) > 0.0;
                    }
                }
            }
        }
        if (interior && !fold) {
            gl_Position = vec4(2.0, 2.0, 0.0, 1.0);
            return;
        }
#endif
        highp vec2 axis = normalize(delta);
        highp float scale = MLN_drawableVector_extrude_scale;
#ifdef PROJECTION_GLOBE
        highp float midY = 0.5 * (startPos.y + endPos.y);
        highp float radiansPerUnit = 6.28318530718 * MLN_PROJECTION_tile_mercator_coords.z * circumferenceRatioAtTileY(midY);
        scale = mix(scale, MLN_drawableVector_globe_extrude_scale / radiansPerUnit, MLN_PROJECTION_projection_transition);
#endif
        highp float clampedRadius = clamp(radius, 1.0, 2048.0);
        highp float sigma = clampedRadius * scale / 3.0;
        bool isLine = corner.y >= 3.0;
        highp float len = length(delta) / sigma;
        // A strip reaches as far across as past its ends, by its density
        // alone: the tails of collinear short edges add up to a long edge's.
        highp float peak = max(density, 0.0) * (isLine ? 1.0 : 0.3989422804014327);
        highp float reach = stripReach(peak, !isLine);
        highp vec2 offset = (corner - sign(corner)) * reach;
        // Each end of a boundary strip is a trapezoid whose slanted side
        // touches the circle of the strip's reach around the endpoint at
        // 60 degrees: the smallest such trapezoid that holds the circle's
        // quarter.
        // Assign the whole vector rather than `offset.x *= ...`, which Adreno
        // 3xx's GLSL ES compiler miscompiles on component compound assignment.
        offset = vec2(offset.x * (abs(corner.y) < 1.5 ? 1.1547005 : 0.5773503), offset.y);
        if (isLine) { offset = vec2(corner.x - sign(corner.x), corner.y - 5.0) * (0.5 * reach); }
        shift = (axis * offset.x + vec2(-axis.y, axis.x) * offset.y) * (clampedRadius / 3.0);
        highp vec2 ends = max(sign(vec2(corner.x, -corner.x)), vec2(0.0, 0.0)) * len;
        v_edge = vec4(ends + vec2(offset.x, -offset.x), offset.y, density);
        if (!isLine) {
            v_edge.z = abs(offset.y);
#ifdef TERRAIN
            v_edge.w = -side * density * (interior ? 2.0 : 1.0);
#else
            v_edge.w = -side * density;
#endif
        }
    }
    highp vec2 flatPos = pos + shift * MLN_drawableVector_extrude_scale;
#ifdef PROJECTION_GLOBE
    highp vec3 sphere = projectToSphere(pos + MLN_PROJECTION_translate, pos);
    if (corner.y != 0.0) {
        sphere = globeRotateVector(sphere, shift * MLN_drawableVector_globe_extrude_scale);
    }
    gl_Position = interpolateProjection(flatPos, sphere, ele);
#else
    gl_Position = projectTileWithElevation(flatPos, ele);
#endif
}
"
    )],
    fragment: &[mln_gfx::glsl_section!(
        r"
MLN_LOC(0) in highp vec4 v_edge;
#ifdef HEATMAP_POLYGON
MLN_LOC(1) in highp float v_kind;
highp float mass(highp vec2 uv) {
    highp vec2 coord = (uv * 32.0 + 0.5) / 33.0;
    return textureLod(u_integral, coord, 0.0).r;
}

highp float tail(highp float t, highp float h, highp float dt, highp float dh) {
    bool atEnd = abs(t) + abs(h) < 0.001 * (abs(dt) + abs(dh));
    highp float along = atEnd ? dt : t;
    highp float across = atEnd ? abs(dh) : abs(h);
    highp float u = abs(along) / max(abs(along) + across, 0.000001);
    return sign(along) * mass(vec2(u, h * 0.25));
}
#else
// Φ(t) − 1/2, the share of a unit Gaussian between 0 and t standard
// deviations, from Abramowitz and Stegun's erf 7.1.26 (error < 1.5e-7).
// A table lookup per end would cost more: the lookups of neighboring
// fragments land rows apart, and on small texture caches they miss.
highp float normalIntegral(highp float t) {
    highp float x = abs(t) * 0.7071067811865476;
    highp float k = 1.0 / (1.0 + 0.3275911 * x);
    highp float poly = ((((1.061405429 * k - 1.453152027) * k + 1.421413741) * k - 0.284496736) * k + 0.254829592) * k;
    return sign(t) * 0.5 * (1.0 - poly * exp(-x * x));
}
#endif
void main() {
    highp float density = v_edge.w;
#ifdef HEATMAP_POLYGON
    highp vec3 dx = dFdx(v_edge.xyz);
    if (v_kind > 0.5) {
        density *= tail(v_edge.x, v_edge.z, dx.x, dx.z) + tail(v_edge.y, v_edge.z, dx.y, dx.z);
    } else if (!gl_FrontFacing) {
        density = -density;
    }
#else
    density *= (normalIntegral(v_edge.x) + normalIntegral(v_edge.y)) * exp(-0.5 * v_edge.z * v_edge.z);
#endif
    if (props.density_range > 0.0) {
        highp float scaled = density / props.density_range;
        highp float coarse = round(scaled * 255.0) / 255.0;
        highp float fine = (scaled - coarse) * 32.0;
        fragColor = max(vec4(coarse, -coarse, fine, -fine), 0.0);
    } else {
        highp float whole = round(density * 256.0) / 256.0;
        fragColor = vec4(0.0, whole, density - whole, 0.0);
    }
}
"
    )],
};

/// The `R16Float` polygon integral table needs full sampler precision on GL ES
/// so hardware linear filtering doesn't quantize short-edge tails.
const HEATMAP_SHAPE_DECLARATIONS: GlslEsDeclarations = GlslEsDeclarations {
    members: HEATMAP_DECLARATIONS.members,
    highp_samplers: &["feature_rows", "integral"],
    ..GlslEsDeclarations::DEFAULT
};

pub(crate) const HEATMAP_SHAPE_ES: GlslEsSource = HEATMAP_SHAPE.es(&HEATMAP_SHAPE_DECLARATIONS);
