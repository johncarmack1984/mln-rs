//! The WGSL of the lines' programs.

use mln_engine::draw::shadow::wgsl::{SHADOW_PROJECT, SHADOW_SAMPLE};
use mln_gfx::shaders::source::WgslSource;

use crate::layers::tile_coverage::CLIP_WGSL;

/// The line programs' `LINE_NORMAL_SCALE`.
const LINE_CONSTANTS: &str = mln_gfx::minify_wgsl!(
    r"
const LINE_NORMAL_SCALE: f32 = 1.0 / 63.0;  // 1.0 / (127 / 2)

"
);

const IFDEF_SHADOWS: &str = "#ifdef SHADOWS\n";
const ENDIF: &str = "#endif\n";

const LINE_RIGHT: &str = mln_gfx::minify_wgsl!(
    r"
// Project the incoming and outgoing tangents before choosing a join.
// Homogeneous differences preserve direction across the camera plane.
fn line_right(at: vec4<f32>, before: vec4<f32>, after: vec4<f32>, units: vec2<f32>, side: f32, turn: f32, min_cos: f32, lengths: vec2<f32>, focal: f32) -> vec3<f32> {
    // Which way a point moves, however far it goes, even from behind the camera.
    var arrives = (at.xy * before.w - before.xy * at.w) * units;
    var leaves = (after.xy * at.w - at.xy * after.w) * units;
    let shortest = 1e-4 * at.w * at.w;
    if (length(leaves) <= shortest) {
        leaves = select(vec2<f32>(1.0, 0.0), arrives, length(arrives) > shortest);
    }
    if (length(arrives) <= shortest) {
        arrives = leaves;
    }
    let per_pixel = lengths * focal * at.w / max(vec2<f32>(length(arrives), length(leaves)), vec2<f32>(shortest));
    arrives = normalize(arrives);
    leaves = normalize(leaves);
    let cos_angle = dot(arrives, leaves);
    let cos_half_angle = sqrt(max(0.5 + 0.5 * cos_angle, 0.0));
    var way = (arrives + leaves) / max(2.0 * cos_half_angle * cos_half_angle, 1e-6);
    let sin_angle = arrives.x * leaves.y - arrives.y * leaves.x;
    if (cos_half_angle < select(min_cos, 0.5, sin_angle * side > 0.0)) {
        let angle = atan2(sin_angle, cos_angle) * turn;
        way = vec2<f32>(arrives.x * cos(angle) - arrives.y * sin(angle), arrives.x * sin(angle) + arrives.y * cos(angle));
    }
    let right = vec2<f32>(-way.y, way.x);
    let along = mix(dot(right, arrives) * per_pixel.x, dot(right, leaves) * per_pixel.y, turn);
    return vec3<f32>(right, along);
}
"
);

const PROJECT_MAP: &str = mln_gfx::minify_wgsl!(
    r"
    let ratio = max(drawable.ratio, 1e-6);
    let a_extrude = vec2<f32>(in.data.xy);
    let dist = outset * a_extrude * LINE_NORMAL_SCALE;

    // Offset the line to the side: along the miter vector of a join, which
    // every vertex of the join shares, and the vertex's normal elsewhere.
    let offset2 = offset * vec2<f32>(in.data.zw) * LINE_NORMAL_SCALE * v_normal.y;

#ifdef PROJECTION_GLOBE
    let projection = projectionVector[globalIndex.value];
    let adjustedThickness = projectLineThickness(pos.y, projection);
    let extrudedPos = pos + (offset2 + dist) / ratio * adjustedThickness;
#ifdef LINE_HEIGHT
    let projected_no_extrude = projectTileFor3D(pos + offset2 / ratio * adjustedThickness, in.height, projection);
    let position_globe = projectTileFor3D(extrudedPos, in.height, projection);
#else
    let projected_no_extrude = projectTile(pos + offset2 / ratio * adjustedThickness, projection);
    let position_globe = projectTile(extrudedPos, projection);
#endif
    out.v_tile_x = antimeridianClipX(extrudedPos, projection);
    out.v_globe_normal = globeSurfaceNormal(extrudedPos, vec2<f32>(0.0, 0.0), projection);
    let projected_extrude = position_globe - projected_no_extrude;
    let position = position_globe;
#else
    let adjustedThickness = 1.0;
    let projection = projectionVector[globalIndex.value];
    let projected_extrude = projection.matrix * vec4<f32>(dist / ratio, 0.0, 0.0);
    let projected_offset = projection.matrix * vec4<f32>(offset2 / ratio, 0.0, 0.0);
#ifdef LINE_HEIGHT
    let extrudedPos = pos + (offset2 + dist) / ratio;
    let position = projection.matrix * vec4<f32>(pos, in.height, 1.0) + projected_offset + projected_extrude;
#else
    let position = applyLayerDepth(projection.matrix * vec4<f32>(pos, 0.0, 1.0) + projected_offset + projected_extrude, projection);
#endif
#ifdef TILE_CLIP
    let d = (offset2 + dist) / ratio + projection.translate;
    out.v_tile_clip = vec4<f32>(pos.x + d.x, (8192.0 - pos.x) - d.x, pos.y + d.y, (8192.0 - pos.y) - d.y);
#endif
#endif
"
);

const PROJECT_VIEWPORT: &str = mln_gfx::minify_wgsl!(
    r"
    let ratio = max(drawable.ratio, 1e-6);
    let projection = projectionVector[globalIndex.value];
    let center = projectTileFor3D(pos, in.heights.y, projection);
    let before = projectTileFor3D(vec2<f32>(in.neighbors.xy), in.heights.x, projection);
    let after = projectTileFor3D(vec2<f32>(in.neighbors.zw), in.heights.z, projection);
    let turn = f32(in.join_data.w) / 63.0;
    let threshold = f32(in.join_data.y) / 65534.0;
    let lengths = in.lengths;
    let sideways = line_right(center, before, after, paintParams.units_to_pixels, -v_normal.y, turn, threshold, lengths, paintParams.camera_to_center_distance);
    let right = sideways.xy;
    let dist = outset * (-v_normal.y * right + vec2<f32>(right.y, -right.x) * (f32(in.join_data.z) - 1.0));
    let to_clip = paintParams.camera_to_center_distance / paintParams.units_to_pixels;
    let projected_extrude = vec4<f32>(dist * to_clip, 0.0, 0.0);
    let position = center + vec4<f32>(-offset * right * to_clip, 0.0, 0.0) + projected_extrude;
    let extrudedPos = pos;
#ifdef PROJECTION_GLOBE
    out.v_tile_x = antimeridianClipX(pos, projection);
    out.v_globe_normal = globeSurfaceNormal(pos, vec2<f32>(0.0, 0.0), projection);
#endif
"
);

const PROJECT_TAIL: &str = mln_gfx::minify_wgsl!(
    r"
    var clip_position = position;
#ifdef LINE_HEIGHT
    out.v_tile_at = (extrudedPos - drawable.tile_part.xy) * drawable.tile_part.zw;
#ifdef PROJECTION_GLOBE
    // A high orbit may be visible beyond the horizon's far plane.
    clip_position.z = min(position.z, position.w * 0.999999);
#endif
    if (props.line_pass == 2u) {
        clip_position.z = max(clip_position.z, 0.0);
    }
#endif
#ifdef SHADOWS
    out.v_shadow_coord = shadow_coord_3d(
#ifdef LINE_HEIGHT
        extrudedPos, in.height,
#else
        pos, 0.0,
#endif
        drawable.shadow_flat, shadow.flat_z, drawable.shadow_globe.xyz,
        shadow.row0.xyz, shadow.row1.xyz, shadow.row2.xyz, projection);
#endif
    // Calculate gamma scale
    let extrude_length_without_perspective = length(dist);
    var extrude_length_with_perspective = length(projected_extrude.xy / position.w * paintParams.units_to_pixels);
    if (props.line_pass == 2u) {
        extrude_length_with_perspective = extrude_length_without_perspective;
    }
    let gamma_scale = extrude_length_without_perspective / max(extrude_length_with_perspective, 1e-6);
"
);

const DISTANCE_MAP: &str =
    mln_gfx::minify_wgsl!("    let v_linesofar = in.path.x - offset * in.path.y * adjustedThickness / ratio;\n");
const DISTANCE_VIEWPORT: &str =
    mln_gfx::minify_wgsl!("    let v_linesofar = in.path.x + (-v_normal.y * outset - offset) * sideways.z;\n");

/// Receiver derivatives must precede tile/antimeridian/depth discards.
const SAMPLE_LINE_SHADOW: &str = mln_gfx::minify_wgsl!(
    r"
#ifdef PROJECTION_GLOBE
    let ndotl = mln_globe_ndotl(in.v_globe_normal);
#else
    let ndotl = paintParams.light_ambient.w;
#endif
#ifdef SHADOWS
    let shadow_occlusion = shadow_occluded(in.v_shadow_coord, shadow.depth_bias, shadow.penumbra, ndotl > 0.0, true);
#endif
"
);

const CLIP_LINE_TO_TILE: &str = mln_gfx::minify_wgsl!(
    r"
#ifndef PROJECTION_GLOBE
#ifdef TILE_CLIP
    // Shift the half-open tile box [0, 8192) by 0.01 px via fwidth so pixel
    // centers on a tile seam land on the right/bottom tile rather than both
    // tiles discarding on f32 interpolation noise.
    let tile_clip_eps = fwidth(in.v_tile_clip) * 0.01;
    if (in.v_tile_clip.x < -tile_clip_eps.x || in.v_tile_clip.y <= tile_clip_eps.y
        || in.v_tile_clip.z < -tile_clip_eps.z || in.v_tile_clip.w <= tile_clip_eps.w) {
        discard;
    }
#endif
#endif
#ifdef LINE_HEIGHT
"
);

/// Depth needs paint and coverage only. Shade surviving color fragments.
const FINISH_RAISED_LINE: &str = mln_gfx::minify_wgsl!(
    r"
    // Depth is binary. Keep opaque paint inside the half-coverage
    // contour, including dash edges.
    if (props.line_pass != 0u) {
        if (opacity < 1.0 || color.a < 1.0 || alpha < 0.5) {
            discard;
        }
        return vec4<f32>(0.0);
    }
#endif
    let surface = color * (alpha * opacity);
    var lighting = mln_light(surface, ndotl, props.lighting_mix);
#ifdef SHADOWS
    let indirect = mln_light(surface, ndotl * (1.0 - shadow.intensity), 1.0).rgb;
    let shadowed = mix(surface.rgb * (1.0 - shadow.ground_darkening), indirect, props.lighting_mix);
    lighting = vec4<f32>(mix(lighting.rgb, shadowed, shadow_occlusion), surface.a);
#endif
    let shaded = mln_fog_at(lighting, in.position.w, in.position.xy);
#ifdef LINE_HEIGHT
    return shaded * props.raised_opacity;
#else
    return shaded;
#endif
}
"
);

const LINE_PHASE: &str = mln_gfx::minify_wgsl!(
    r"
// Each block holds 256 * 256 tile units. Reduce between multiplies
// to keep the fractional repeat at high zoom.
fn line_phase(blocks: f32, period: f32) -> f32 {
    if (blocks == 0.0 || period <= 0.0) { return 0.0; }
    let part = glMod(blocks, period) * 256.0;
    return glMod(glMod(part, period) * 256.0, period) / period;
}
"
);

const LINE_PATTERN_VERTEX_HEAD: &str = mln_gfx::minify_wgsl!(
    r"
struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) v_width2: vec2<f32>,
    @location(1) v_normal: vec2<f32>,
    @location(2) v_gamma_scale: f32,
    @location(3) v_linesofar: f32,
    @location(13) @interpolate(flat) v_blocks: f32,
#ifndef HAS_UNIFORM_u_blur
    @location(4) v_blur: f32,
#endif
#ifndef HAS_UNIFORM_u_opacity
    @location(5) v_opacity: f32,
#endif
#ifndef HAS_UNIFORM_u_pattern_from
    @location(6) @interpolate(flat) v_pattern_from: vec4<f32>,
#endif
#ifndef HAS_UNIFORM_u_pattern_to
    @location(7) @interpolate(flat) v_pattern_to: vec4<f32>,
#endif
#ifndef HAS_UNIFORM_u_width
    @location(8) v_floorwidth: f32,
#endif
#ifdef PROJECTION_GLOBE
    @location(9) v_tile_x: f32,
    @location(10) v_globe_normal: vec3<f32>,
#else
#ifdef TILE_CLIP
    @location(9) v_tile_clip: vec4<f32>,
#endif
#endif
#ifdef LINE_HEIGHT
    @location(11) v_tile_at: vec2<f32>,
#endif
#ifdef SHADOWS
    @location(12) v_shadow_coord: vec3<f32>,
#endif
};

@vertex
fn main(in: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    let index = globalIndex.value;
    let drawable = drawableVector[index];

    let antialiasing = 0.5 / paintParams.pixel_ratio;

    let raw_pos = vec2<f32>(f32(in.pos_normal.x), f32(in.pos_normal.y));
    let pos = floor(raw_pos * 0.5);
    let normal = raw_pos - 2.0 * pos;
    let v_normal = vec2<f32>(normal.x, normal.y * 2.0 - 1.0);

#ifndef HAS_UNIFORM_u_blur
    out.v_blur = row_number(in.feature, drawable.row_layout, 4u, drawable.blur_t);
#endif
#ifndef HAS_UNIFORM_u_opacity
    out.v_opacity = row_number(in.feature, drawable.row_layout, 8u, drawable.opacity_t);
#endif
#ifdef HAS_UNIFORM_u_gapwidth
    let gapwidth = props.gapwidth * 0.5;
#else
    let gapwidth = row_number(in.feature, drawable.row_layout, 12u, drawable.gapwidth_t) * 0.5;
#endif
#ifdef HAS_UNIFORM_u_offset
    let offset = -props.offset;
#else
    let offset = -row_number(in.feature, drawable.row_layout, 16u, drawable.offset_t);
#endif
    // The floor width comes from the width's attribute.
#ifdef HAS_UNIFORM_u_width
    let width = props.width;
#else
    let width = row_number(in.feature, drawable.row_layout, 20u, drawable.width_t);
    out.v_floorwidth = row_number(in.feature, drawable.row_layout, 20u, drawable.floorwidth_t);
#endif
#ifndef HAS_UNIFORM_u_pattern_from
    out.v_pattern_from = row_block(in.feature, drawable.row_layout, 28u);
#endif
#ifndef HAS_UNIFORM_u_pattern_to
    out.v_pattern_to = row_block(in.feature, drawable.row_layout, 28u);
#endif

    let halfwidth = width * 0.5;
    let inset = gapwidth + select(0.0, antialiasing, gapwidth > 0.0);
    let outset = gapwidth + halfwidth * select(1.0, 2.0, gapwidth > 0.0) + select(0.0, antialiasing, halfwidth != 0.0);
"
);

const LINE_PATTERN_VERTEX_TAIL: &str = mln_gfx::minify_wgsl!(
    r"
    out.v_blocks = in.path.z;
    out.position = clip_position;
    out.v_width2 = vec2<f32>(outset, inset);
    out.v_normal = v_normal;
    out.v_gamma_scale = gamma_scale;
    out.v_linesofar = v_linesofar;

    return out;
}
"
);

const LINE_PATTERN_FRAGMENT: &[&str] = &[
    IFDEF_SHADOWS,
    SHADOW_SAMPLE,
    ENDIF,
    LINE_PHASE,
    mln_gfx::minify_wgsl!(
        r"
struct FragmentInput {
    @builtin(position) position: vec4<f32>,
    @location(0) v_width2: vec2<f32>,
    @location(1) v_normal: vec2<f32>,
    @location(2) v_gamma_scale: f32,
    @location(3) v_linesofar: f32,
    @location(13) @interpolate(flat) v_blocks: f32,
#ifndef HAS_UNIFORM_u_blur
    @location(4) v_blur: f32,
#endif
#ifndef HAS_UNIFORM_u_opacity
    @location(5) v_opacity: f32,
#endif
#ifndef HAS_UNIFORM_u_pattern_from
    @location(6) @interpolate(flat) v_pattern_from: vec4<f32>,
#endif
#ifndef HAS_UNIFORM_u_pattern_to
    @location(7) @interpolate(flat) v_pattern_to: vec4<f32>,
#endif
#ifndef HAS_UNIFORM_u_width
    @location(8) v_floorwidth: f32,
#endif
#ifdef PROJECTION_GLOBE
    @location(9) v_tile_x: f32,
    @location(10) v_globe_normal: vec3<f32>,
#else
#ifdef TILE_CLIP
    @location(9) v_tile_clip: vec4<f32>,
#endif
#endif
#ifdef LINE_HEIGHT
    @location(11) v_tile_at: vec2<f32>,
#endif
#ifdef SHADOWS
    @location(12) v_shadow_coord: vec3<f32>,
#endif
};

@fragment
fn main(in: FragmentInput) -> @location(0) vec4<f32> {
"
    ),
    SAMPLE_LINE_SHADOW,
    mln_gfx::minify_wgsl!(
        r"
#ifdef PROJECTION_GLOBE
    if (clippedAtAntimeridian(in.v_tile_x)) {
        discard;
    }
#endif
    let tileProps = tilePropsVector[globalIndex.value];

#ifdef HAS_UNIFORM_u_pattern_from
    let pattern_from = tileProps.pattern_from;
#else
    let pattern_from = in.v_pattern_from;
#endif
#ifdef HAS_UNIFORM_u_pattern_to
    let pattern_to = tileProps.pattern_to;
#else
    let pattern_to = in.v_pattern_to;
#endif
#ifdef HAS_UNIFORM_u_blur
    let blur = props.blur;
#else
    let blur = in.v_blur;
#endif
#ifdef HAS_UNIFORM_u_opacity
    let opacity = props.opacity;
#else
    let opacity = in.v_opacity;
#endif
#ifdef HAS_UNIFORM_u_width
    let floorwidth = max(props.floorwidth, 1e-6);
#else
    let floorwidth = max(in.v_floorwidth, 1e-6);
#endif

    let pattern_tl_a = pattern_from.xy;
    let pattern_br_a = pattern_from.zw;
    let pattern_tl_b = pattern_to.xy;
    let pattern_br_b = pattern_to.zw;

    let tileZoomRatio = max(tileProps.scale.x, 1e-6);
    let fromScale = tileProps.scale.y;
    let toScale = tileProps.scale.z;
    let fade = tileProps.scale.w;

    // A line pattern stretches its height to `floorwidth` and keeps its aspect
    // ratio along the line, so any image pixel ratio cancels out.
    let display_size_a = pattern_br_a - pattern_tl_a;
    let display_size_b = pattern_br_b - pattern_tl_b;

    let pattern_size_a = vec2<f32>(display_size_a.x * fromScale / tileZoomRatio, display_size_a.y);
    let pattern_size_b = vec2<f32>(display_size_b.x * toScale / tileZoomRatio, display_size_b.y);

    let aspect_a = display_size_a.y / floorwidth;
    let aspect_b = display_size_b.y / floorwidth;

    let dist = length(in.v_normal) * in.v_width2.x;
    let invPixelRatio = 1.0 / max(paintParams.pixel_ratio, 1e-6);
    let blur2 = (blur + invPixelRatio) * in.v_gamma_scale;
    let alpha = clamp(min(dist - (in.v_width2.y - blur2), in.v_width2.x - dist) / blur2, 0.0, 1.0);

    let patternSizeAX = max(pattern_size_a.x, 1e-6);
    let patternSizeBX = max(pattern_size_b.x, 1e-6);

    let y = 0.5 * in.v_normal.y + 0.5;

    let texel_size = 1.0 / tileProps.texsize;
    let half_texel = 0.5 * texel_size;
    // A crossfade at 0 or 1 shows one pattern, so skip the other.
    var color_a = vec4<f32>(0.0);
    if (fade < 1.0) {
        let phase_a = line_phase(in.v_blocks, patternSizeAX / max(aspect_a, 1e-6));
        let x_a = glMod(in.v_linesofar / patternSizeAX * aspect_a + phase_a, 1.0);
        var pos_a = atlas_pos((pattern_tl_a - 1.0) * texel_size, (pattern_br_a - pattern_tl_a + 2.0) * texel_size * vec2<f32>(x_a, y));
        pos_a = clamp(pos_a, (pattern_tl_a - 1.0) * texel_size + half_texel, (pattern_br_a + 1.0) * texel_size - half_texel);
        color_a = textureSample(image, image_sampler, pos_a);
    }
    var color_b = vec4<f32>(0.0);
    if (fade > 0.0) {
        let phase_b = line_phase(in.v_blocks, patternSizeBX / max(aspect_b, 1e-6));
        let x_b = glMod(in.v_linesofar / patternSizeBX * aspect_b + phase_b, 1.0);
        var pos_b = atlas_pos((pattern_tl_b - 1.0) * texel_size, (pattern_br_b - pattern_tl_b + 2.0) * texel_size * vec2<f32>(x_b, y));
        pos_b = clamp(pos_b, (pattern_tl_b - 1.0) * texel_size + half_texel, (pattern_br_b + 1.0) * texel_size - half_texel);
        color_b = textureSample(image, image_sampler, pos_b);
    }

    let color = mix(color_a, color_b, fade);
"
    ),
    CLIP_LINE_TO_TILE,
    CLIP_WGSL,
    FINISH_RAISED_LINE,
];

pub(crate) const LINE_PATTERN: WgslSource = WgslSource {
    vertex: &[
        LINE_CONSTANTS,
        IFDEF_SHADOWS,
        SHADOW_PROJECT,
        ENDIF,
        LINE_PATTERN_VERTEX_HEAD,
        PROJECT_MAP,
        PROJECT_TAIL,
        DISTANCE_MAP,
        LINE_PATTERN_VERTEX_TAIL,
    ],
    fragment: LINE_PATTERN_FRAGMENT,
    prelude: &[],
};

pub(crate) const LINE_PATTERN_VIEWPORT: WgslSource = WgslSource {
    vertex: &[
        LINE_CONSTANTS,
        LINE_RIGHT,
        LINE_PATTERN_VERTEX_HEAD,
        PROJECT_VIEWPORT,
        PROJECT_TAIL,
        DISTANCE_VIEWPORT,
        LINE_PATTERN_VERTEX_TAIL,
    ],
    fragment: LINE_PATTERN_FRAGMENT,
    prelude: &[],
};

const LINE_SDF_VERTEX_HEAD: &str = mln_gfx::minify_wgsl!(
    r"
struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) v_width2: vec2<f32>,
    @location(1) v_normal: vec2<f32>,
    @location(2) v_gamma_scale: f32,
    @location(3) v_tex_a: vec2<f32>,
    @location(4) v_tex_b: vec2<f32>,
#ifdef LINE_GRADIENT
    @location(5) v_uv: vec2<f32>,
#else
#ifndef HAS_UNIFORM_u_color
    @location(5) v_color: vec4<f32>,
#endif
#endif
#ifndef HAS_UNIFORM_u_blur
    @location(6) v_blur: f32,
#endif
#ifndef HAS_UNIFORM_u_opacity
    @location(7) v_opacity: f32,
#endif
#ifndef HAS_UNIFORM_u_floorwidth
    @location(8) v_floorwidth: f32,
#endif
#ifdef PROJECTION_GLOBE
    @location(9) v_tile_x: f32,
    @location(11) v_globe_normal: vec3<f32>,
#else
#ifdef TILE_CLIP
    @location(9) v_tile_clip: vec4<f32>,
#endif
#endif
#ifndef HAS_UNIFORM_u_dasharray
    @location(10) @interpolate(flat) v_dash_width: f32,
#endif
#ifdef LINE_HEIGHT
    @location(12) v_tile_at: vec2<f32>,
#endif
#ifdef SHADOWS
    @location(13) v_shadow_coord: vec3<f32>,
#endif
};

@vertex
fn main(in: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    let index = globalIndex.value;
    let drawable = drawableVector[index];

    // Unpack position and normal
    let pos = floor(vec2<f32>(f32(in.pos_normal.x), f32(in.pos_normal.y)) * 0.5);
    let normal = vec2<f32>(f32(in.pos_normal.x), f32(in.pos_normal.y)) - 2.0 * pos;
    let v_normal = vec2<f32>(normal.x, normal.y * 2.0 - 1.0);

    // Unpack attributes using helper functions
#ifdef LINE_GRADIENT
    // Along the row of the tile's color ramp that covers the clipped line.
    out.v_uv = vec2<f32>(in.progress.x, (in.progress.y + 0.5) / drawable.ramp_height);
#else
#ifndef HAS_UNIFORM_u_color
    out.v_color = row_color(in.feature, drawable.row_layout, 28u, drawable.color_t);
#endif
#endif
#ifndef HAS_UNIFORM_u_blur
    out.v_blur = row_number(in.feature, drawable.row_layout, 4u, drawable.blur_t);
#endif
#ifndef HAS_UNIFORM_u_opacity
    out.v_opacity = row_number(in.feature, drawable.row_layout, 8u, drawable.opacity_t);
#endif
#ifdef HAS_UNIFORM_u_gapwidth
    let gapwidth = props.gapwidth / 2.0;
#else
    let gapwidth = row_number(in.feature, drawable.row_layout, 12u, drawable.gapwidth_t) / 2.0;
#endif
#ifdef HAS_UNIFORM_u_offset
    let offset = -props.offset;
#else
    let offset = -row_number(in.feature, drawable.row_layout, 16u, drawable.offset_t);
#endif
#ifdef HAS_UNIFORM_u_width
    let width = props.width;
#else
    let width = row_number(in.feature, drawable.row_layout, 20u, drawable.width_t);
#endif
#ifdef HAS_UNIFORM_u_floorwidth
    let floorwidth = props.floorwidth;
#else
    let floorwidth = row_number(in.feature, drawable.row_layout, 24u, drawable.floorwidth_t);
    out.v_floorwidth = floorwidth;
#endif

    let pixel_ratio = max(paintParams.pixel_ratio, 1e-6);
    let antialiasing = 0.5 / pixel_ratio;

    let halfwidth = width / 2.0;
    let inset = gapwidth + select(0.0, antialiasing, gapwidth > 0.0);
    let outset = gapwidth + halfwidth * select(1.0, 2.0, gapwidth > 0.0) +
                 select(0.0, antialiasing, halfwidth != 0.0);
"
);

const LINE_SDF_VERTEX_TAIL: &str = mln_gfx::minify_wgsl!(
    r"
    // Calculate texture coordinates
    var patternscale_a = drawable.patternscale_a;
    var patternscale_b = drawable.patternscale_b;
    var tex_y_a = drawable.tex_y_a_or_atlas_height;
    var tex_y_b = drawable.tex_y_b;
#ifndef HAS_UNIFORM_u_dasharray
    // The first texel holds the pattern's middle row, span and length.
    let dash = row_quad(in.feature * (drawable.row_layout & 15u));
    patternscale_a = vec2<f32>(drawable.patternscale_a.x / dash.z, -dash.y / 2.0 / drawable.tex_y_a_or_atlas_height);
    patternscale_b = vec2<f32>(drawable.patternscale_b.x / dash.z, patternscale_a.y);
    tex_y_a = (dash.x + 0.5) / drawable.tex_y_a_or_atlas_height;
    tex_y_b = tex_y_a;
    out.v_dash_width = dash.z;
#endif
    let tex_a = vec2<f32>(
        v_linesofar * patternscale_a.x / floorwidth,
        v_normal.y * patternscale_a.y + tex_y_a
    );
    let tex_b = vec2<f32>(
        v_linesofar * patternscale_b.x / floorwidth,
        v_normal.y * patternscale_b.y + tex_y_b
    );

    out.position = clip_position;
    out.v_width2 = vec2<f32>(outset, inset);
    out.v_normal = v_normal;
    out.v_gamma_scale = gamma_scale;
    out.v_tex_a = tex_a;
    out.v_tex_b = tex_b;
    out.v_tex_a.x += line_phase(in.path.z, floorwidth / patternscale_a.x);
    out.v_tex_b.x += line_phase(in.path.z, floorwidth / patternscale_b.x);

    return out;
}
"
);

const LINE_SDF_FRAGMENT: &[&str] = &[
    IFDEF_SHADOWS,
    SHADOW_SAMPLE,
    ENDIF,
    mln_gfx::minify_wgsl!(
        r"
struct FragmentInput {
    @builtin(position) position: vec4<f32>,
    @location(0) v_width2: vec2<f32>,
    @location(1) v_normal: vec2<f32>,
    @location(2) v_gamma_scale: f32,
    @location(3) v_tex_a: vec2<f32>,
    @location(4) v_tex_b: vec2<f32>,
#ifdef LINE_GRADIENT
    @location(5) v_uv: vec2<f32>,
#else
#ifndef HAS_UNIFORM_u_color
    @location(5) v_color: vec4<f32>,
#endif
#endif
#ifndef HAS_UNIFORM_u_blur
    @location(6) v_blur: f32,
#endif
#ifndef HAS_UNIFORM_u_opacity
    @location(7) v_opacity: f32,
#endif
#ifndef HAS_UNIFORM_u_floorwidth
    @location(8) v_floorwidth: f32,
#endif
#ifdef PROJECTION_GLOBE
    @location(9) v_tile_x: f32,
    @location(11) v_globe_normal: vec3<f32>,
#else
#ifdef TILE_CLIP
    @location(9) v_tile_clip: vec4<f32>,
#endif
#endif
#ifndef HAS_UNIFORM_u_dasharray
    @location(10) @interpolate(flat) v_dash_width: f32,
#endif
#ifdef LINE_HEIGHT
    @location(12) v_tile_at: vec2<f32>,
#endif
#ifdef SHADOWS
    @location(13) v_shadow_coord: vec3<f32>,
#endif
};

@fragment
fn main(in: FragmentInput) -> @location(0) vec4<f32> {
"
    ),
    SAMPLE_LINE_SHADOW,
    mln_gfx::minify_wgsl!(
        r"
#ifdef PROJECTION_GLOBE
    if (clippedAtAntimeridian(in.v_tile_x)) {
        discard;
    }
#endif
    let tileProps = tilePropsVector[globalIndex.value];
#ifdef HAS_UNIFORM_u_blur
    let blur = props.blur;
#else
    let blur = in.v_blur;
#endif
#ifdef HAS_UNIFORM_u_opacity
    let opacity = props.opacity;
#else
    let opacity = in.v_opacity;
#endif
#ifdef HAS_UNIFORM_u_floorwidth
    let floorwidth = props.floorwidth;
#else
    let floorwidth = in.v_floorwidth;
#endif

    // Calculate the distance of the pixel from the line
    let dist = length(in.v_normal) * in.v_width2.x;

    // Calculate the antialiasing fade factor
    let pixel_ratio = max(paintParams.pixel_ratio, 1e-6);
    let blur2 = (blur + 1.0 / pixel_ratio) * in.v_gamma_scale;
    let coverage = clamp(min(dist - (in.v_width2.y - blur2), in.v_width2.x - dist) / blur2, 0.0, 1.0);

    // A crossfade at 0 or 1 shows one pattern, so skip the other.
    var dist_a = 0.0;
    if (tileProps.mix < 1.0) {
        dist_a = textureSample(image, image_sampler, in.v_tex_a).r;
    }
    var dist_b = 0.0;
    if (tileProps.mix > 0.0) {
        dist_b = textureSample(image, image_sampler, in.v_tex_b).r;
    }
    let sdfdist = mix(dist_a, dist_b, tileProps.mix);
    var sdfgamma = tileProps.sdfgamma;
#ifndef HAS_UNIFORM_u_dasharray
    sdfgamma = sdfgamma / in.v_dash_width;
#endif

    // Calculate SDF alpha
    let alpha = coverage * smoothstep(0.5 - sdfgamma / floorwidth, 0.5 + sdfgamma / floorwidth, sdfdist);

#ifdef LINE_GRADIENT
    let color = textureSample(color_ramp, color_ramp_sampler, in.v_uv);
#else
#ifdef HAS_UNIFORM_u_color
    let color = props.color;
#else
    let color = in.v_color;
#endif
#endif
"
    ),
    CLIP_LINE_TO_TILE,
    CLIP_WGSL,
    FINISH_RAISED_LINE,
];

pub(crate) const LINE_SDF: WgslSource = WgslSource {
    vertex: &[
        LINE_CONSTANTS,
        LINE_PHASE,
        IFDEF_SHADOWS,
        SHADOW_PROJECT,
        ENDIF,
        LINE_SDF_VERTEX_HEAD,
        PROJECT_MAP,
        PROJECT_TAIL,
        DISTANCE_MAP,
        LINE_SDF_VERTEX_TAIL,
    ],
    fragment: LINE_SDF_FRAGMENT,
    prelude: &[],
};

pub(crate) const LINE_SDF_VIEWPORT: WgslSource = WgslSource {
    vertex: &[
        LINE_CONSTANTS,
        LINE_PHASE,
        LINE_RIGHT,
        LINE_SDF_VERTEX_HEAD,
        PROJECT_VIEWPORT,
        PROJECT_TAIL,
        DISTANCE_VIEWPORT,
        LINE_SDF_VERTEX_TAIL,
    ],
    fragment: LINE_SDF_FRAGMENT,
    prelude: &[],
};

const LINE_VERTEX_HEAD: &str = mln_gfx::minify_wgsl!(
    r"
struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) v_width2: vec2<f32>,
    @location(1) v_normal: vec2<f32>,
    @location(2) v_gamma_scale: f32,
#ifdef LINE_GRADIENT
    @location(3) v_uv: vec2<f32>,
#else
#ifndef HAS_UNIFORM_u_color
    @location(3) v_color: vec4<f32>,
#endif
#endif
#ifndef HAS_UNIFORM_u_blur
    @location(4) v_blur: f32,
#endif
#ifndef HAS_UNIFORM_u_opacity
    @location(5) v_opacity: f32,
#endif
#ifdef PROJECTION_GLOBE
    @location(6) v_tile_x: f32,
    @location(7) v_globe_normal: vec3<f32>,
#else
#ifdef TILE_CLIP
    @location(6) v_tile_clip: vec4<f32>,
#endif
#endif
#ifdef LINE_HEIGHT
    @location(8) v_tile_at: vec2<f32>,
#endif
#ifdef SHADOWS
    @location(9) v_shadow_coord: vec3<f32>,
#endif
};

@vertex
fn main(in: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    let drawable = drawableVector[globalIndex.value];
    let pixel_ratio = max(paintParams.pixel_ratio, 1e-6);
    let antialiasing = 0.5 / pixel_ratio;

    // Unpack vertex data
    let raw_pos = vec2<f32>(f32(in.pos_normal.x), f32(in.pos_normal.y));
    let pos = floor(raw_pos * 0.5);
    let normal = raw_pos - 2.0 * pos;
    let v_normal = vec2<f32>(normal.x, normal.y * 2.0 - 1.0);

#ifdef LINE_GRADIENT
    // Along the row of the tile's color ramp that covers the clipped line.
    out.v_uv = vec2<f32>(in.progress.x, (in.progress.y + 0.5) / drawable.ramp_height);
#else
#ifndef HAS_UNIFORM_u_color
    out.v_color = row_color(in.feature, drawable.row_layout, 28u, drawable.color_t);
#endif
#endif
#ifndef HAS_UNIFORM_u_blur
    out.v_blur = row_number(in.feature, drawable.row_layout, 4u, drawable.blur_t);
#endif
#ifndef HAS_UNIFORM_u_opacity
    out.v_opacity = row_number(in.feature, drawable.row_layout, 8u, drawable.opacity_t);
#endif

#ifdef HAS_UNIFORM_u_gapwidth
    let gapwidth = props.gapwidth / 2.0;
#else
    let gapwidth = row_number(in.feature, drawable.row_layout, 12u, drawable.gapwidth_t) / 2.0;
#endif
#ifdef HAS_UNIFORM_u_offset
    let offset = -props.offset;
#else
    let offset = -row_number(in.feature, drawable.row_layout, 16u, drawable.offset_t);
#endif
#ifdef HAS_UNIFORM_u_width
    let width = props.width;
#else
    let width = row_number(in.feature, drawable.row_layout, 20u, drawable.width_t);
#endif

    let halfwidth = width * 0.5;
    let inset = gapwidth + select(0.0, antialiasing, gapwidth > 0.0);
    let outset = gapwidth + halfwidth * select(1.0, 2.0, gapwidth > 0.0) +
                 select(0.0, antialiasing, halfwidth != 0.0);
"
);

const LINE_VERTEX_TAIL: &str = mln_gfx::minify_wgsl!(
    r"
    out.position = clip_position;
    out.v_width2 = vec2<f32>(outset, inset);
    out.v_normal = v_normal;
    out.v_gamma_scale = gamma_scale;

    return out;
}
"
);

const LINE_FRAGMENT: &[&str] = &[
    IFDEF_SHADOWS,
    SHADOW_SAMPLE,
    ENDIF,
    mln_gfx::minify_wgsl!(
        r"
struct FragmentInput {
    @builtin(position) position: vec4<f32>,
    @location(0) v_width2: vec2<f32>,
    @location(1) v_normal: vec2<f32>,
    @location(2) v_gamma_scale: f32,
#ifdef LINE_GRADIENT
    @location(3) v_uv: vec2<f32>,
#else
#ifndef HAS_UNIFORM_u_color
    @location(3) v_color: vec4<f32>,
#endif
#endif
#ifndef HAS_UNIFORM_u_blur
    @location(4) v_blur: f32,
#endif
#ifndef HAS_UNIFORM_u_opacity
    @location(5) v_opacity: f32,
#endif
#ifdef PROJECTION_GLOBE
    @location(6) v_tile_x: f32,
    @location(7) v_globe_normal: vec3<f32>,
#else
#ifdef TILE_CLIP
    @location(6) v_tile_clip: vec4<f32>,
#endif
#endif
#ifdef LINE_HEIGHT
    @location(8) v_tile_at: vec2<f32>,
#endif
#ifdef SHADOWS
    @location(9) v_shadow_coord: vec3<f32>,
#endif
};

@fragment
fn main(in: FragmentInput) -> @location(0) vec4<f32> {
"
    ),
    SAMPLE_LINE_SHADOW,
    mln_gfx::minify_wgsl!(
        r"
#ifdef PROJECTION_GLOBE
    if (clippedAtAntimeridian(in.v_tile_x)) {
        discard;
    }
#endif
#ifdef HAS_UNIFORM_u_blur
    let blur = props.blur;
#else
    let blur = in.v_blur;
#endif
#ifdef HAS_UNIFORM_u_opacity
    let opacity = props.opacity;
#else
    let opacity = in.v_opacity;
#endif

    // Calculate the distance of the pixel from the line in pixels
    let dist = length(in.v_normal) * in.v_width2.x;

    // Calculate the antialiasing fade factor
    let pixel_ratio = max(paintParams.pixel_ratio, 1e-6);
    let blur2 = (blur + 1.0 / pixel_ratio) * in.v_gamma_scale;
    let denom = max(blur2, 1e-6);
    let alpha = clamp(min(dist - (in.v_width2.y - blur2), in.v_width2.x - dist) / denom, 0.0, 1.0);

#ifdef LINE_GRADIENT
    let color = textureSample(color_ramp, color_ramp_sampler, in.v_uv);
#else
#ifdef HAS_UNIFORM_u_color
    let color = props.color;
#else
    let color = in.v_color;
#endif
#endif
"
    ),
    CLIP_LINE_TO_TILE,
    CLIP_WGSL,
    FINISH_RAISED_LINE,
];

pub(crate) const LINE: WgslSource = WgslSource {
    vertex: &[
        LINE_CONSTANTS,
        IFDEF_SHADOWS,
        SHADOW_PROJECT,
        ENDIF,
        LINE_VERTEX_HEAD,
        PROJECT_MAP,
        PROJECT_TAIL,
        LINE_VERTEX_TAIL,
    ],
    fragment: LINE_FRAGMENT,
    prelude: &[],
};

pub(crate) const LINE_VIEWPORT: WgslSource = WgslSource {
    vertex: &[LINE_CONSTANTS, LINE_RIGHT, LINE_VERTEX_HEAD, PROJECT_VIEWPORT, PROJECT_TAIL, LINE_VERTEX_TAIL],
    fragment: LINE_FRAGMENT,
    prelude: &[],
};
