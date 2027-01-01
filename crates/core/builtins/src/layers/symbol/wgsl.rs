//! The WGSL of the symbols' programs.

use mln_engine::draw::ground::wgsl::GROUND_VISIBILITY;
use mln_gfx::shaders::source::WgslSource;

/// `unpack_opacity`, a symbol's fade opacity from its packed attribute.
const UNPACK_OPACITY: &str = mln_gfx::minify_wgsl!(
    r"
fn unpack_opacity(packedOpacity: f32) -> vec2<f32> {
    let intOpacity = i32(packedOpacity) / 2;
    return vec2<f32>(f32(intOpacity) / 127.0, glMod(packedOpacity, 2.0));
}
"
);

/// Shared varying fields for a symbol program's `VertexOutput` / `FragmentInput`.
macro_rules! symbol_varyings {
    (icon) => {
        r"
    @location(11) @interpolate(flat) anchor_inv_w: f32,
#ifdef PROJECTION_GLOBE
    @location(12) @interpolate(flat) globe_normal: vec3<f32>,
#endif
    @location(0) tex: vec2<f32>,
    @location(1) fade_opacity: f32,
    @location(2) @interpolate(flat) tex_origin: vec2<f32>,
"
    };
    (sdf $(, $extra:expr)?) => {
        concat!(
            r"
    @location(11) @interpolate(flat) anchor_inv_w: f32,
#ifdef PROJECTION_GLOBE
    @location(12) @interpolate(flat) globe_normal: vec3<f32>,
#endif
    @location(0) tex: vec2<f32>,
    @location(1) fade_opacity: f32,
    @location(2) gamma_scaled: f32,
    @location(3) halo_edge: f32,
    // Bit 0: halo pass (first instance when drawing halos); bit 1: text symbol.
    @location(7) @interpolate(flat) flags: u32,
#ifndef HAS_UNIFORM_u_fill_color
    @location(4) fill_color: vec4<f32>,
#endif
#ifndef HAS_UNIFORM_u_halo_color
    @location(5) halo_color: vec4<f32>,
#endif
    @location(9) @interpolate(flat) tex_origin: vec2<f32>,
",
            $($extra,)?
        )
    };
}

const VERTEX_MAIN_BODY: &str = mln_gfx::minify_wgsl!(
    r"
    let raw_fade_opacity = unpack_opacity(in.fade_opacity);
    let fade_change = select(-paintParams.symbol_fade_change, paintParams.symbol_fade_change, raw_fade_opacity.y > 0.5);
    let base_fade = clamp(raw_fade_opacity.x + fade_change, 0.0, 1.0);

#ifdef HAS_UNIFORM_u_opacity
    let invisible = base_fade == 0.0 || in.projected_pos.x < -1e30;
#else
    let paint_opacity = row_number(in.feature, drawable.row_layout, 12u, drawable.opacity_t);
    let invisible = base_fade == 0.0 || paint_opacity == 0.0 || in.projected_pos.x < -1e30;
#endif

    // Cull vertices with zero opacity or a hidden orientation before projecting or sampling terrain
    if (invisible) {
        out.position = vec4<f32>(c_offscreen_degenerate_triangle_location,
                                 c_offscreen_degenerate_triangle_location,
                                 c_offscreen_degenerate_triangle_location, 1.0);
        return out;
    }

    let a_pos = vec2<f32>(f32(in.pos_offset.x), f32(in.pos_offset.y));
    let projection = projectionVector[globalIndex.value];
    let translated_a_pos = a_pos + drawable.translation;
    let projectedPoint = projectTileWithElevation(translated_a_pos, in.height_offset, projection);
    if (drawable.pitch_with_map == 0) {
        // A screen-aligned label puts its clip Z at 0 and W at 1 after dividing
        // by the anchor's W, bypassing GPU near/far clipping. Drop anchors at
        // or behind the camera (negative W would invert them into the sky), and
        // anchors past the horizon: on the globe, sea-level anchors past the
        // horizon plane (raised labels are left to placement's line-of-sight
        // test); on a flat map, anchors past the far plane once the horizon is
        // in view.
#ifdef PROJECTION_GLOBE
        let past_horizon = in.height_offset <= 0.0 && projectedPoint.z > projectedPoint.w;
#else
        let past_horizon = paintParams.shows_horizon != 0 && projectedPoint.z > projectedPoint.w;
#endif
        if (projectedPoint.w <= 0.0 || past_horizon) {
            out.position = vec4<f32>(c_offscreen_degenerate_triangle_location,
                                     c_offscreen_degenerate_triangle_location,
                                     c_offscreen_degenerate_triangle_location, 1.0);
            return out;
        }
    }

    // How much of the symbol the ground in front of its anchor leaves.
#ifdef TERRAIN
    let ground_visible = ground_visibility(projectedPoint, paintParams.world_size.y / paintParams.pixel_ratio);
    let fo = min(ground_visible, base_fade);
    if (fo == 0.0) {
        out.position = vec4<f32>(c_offscreen_degenerate_triangle_location,
                                 c_offscreen_degenerate_triangle_location,
                                 c_offscreen_degenerate_triangle_location, 1.0);
        return out;
    }
#else
    let fo = base_fade;
#endif
#ifdef HAS_UNIFORM_u_opacity
    let final_opacity = fo;
#else
    let final_opacity = fo * paint_opacity;
#endif

    let a_offset = vec2<f32>(f32(in.pos_offset.z), f32(in.pos_offset.w));
    let segment_angle = -in.projected_pos.z;


    var size: f32;
    if (drawable.size_stops == 2) {
        size = mix(a_size_min, a_size.y, drawable.size_t) / 128.0;
    } else if (drawable.size_stops == 1) {
        size = a_size_min / 128.0;
    } else {
        size = drawable.size;
    }
    let camera_to_anchor_distance = projectedPoint.w;
    out.anchor_inv_w = 1.0 / camera_to_anchor_distance;
#ifdef PROJECTION_GLOBE
    out.globe_normal = globeSurfaceNormal(translated_a_pos, vec2<f32>(0.0, 0.0), projection);
#endif
    let pitch_with_map = drawable.pitch_with_map != 0;
    let distance_ratio = select(
        paintParams.camera_to_center_distance / camera_to_anchor_distance,
        camera_to_anchor_distance / paintParams.camera_to_center_distance,
        pitch_with_map
    );
    let perspective_ratio = clamp(0.5 + 0.5 * distance_ratio, 0.0, 4.0);

    if (drawable.is_offset == 0) {
        size *= perspective_ratio;
    }

    let fontScale = select(size, size / 24.0, drawable.is_text_prop != 0);

    var symbol_rotation = 0.0;
    if (drawable.rotate_symbol != 0) {
        let offsetProjectedPoint = projectTileWithElevation(translated_a_pos + vec2<f32>(1.0, 0.0), in.height_offset, projection);
        let a = projectedPoint.xy / projectedPoint.w;
        let b = offsetProjectedPoint.xy / offsetProjectedPoint.w;
        symbol_rotation = atan2((b.y - a.y) / paintParams.aspect_ratio, b.x - a.x);
    }

    let angle_sin = sin(segment_angle + symbol_rotation);
    let angle_cos = cos(segment_angle + symbol_rotation);
    let rotation_matrix = mat2x2<f32>(angle_cos, -angle_sin, angle_sin, angle_cos);

    var projected_pos: vec4<f32>;
    var variable_shift = vec2<f32>(0.0, 0.0);
    if (drawable.is_along_line != 0 || drawable.is_variable_anchor == 1) {
        // A glyph along a line stands at its own height, which the label's
        // layout gives it; a label at a variable anchor at its anchor's.
        let height = select(in.height_offset, in.projected_pos.w, drawable.is_along_line != 0);
        projected_pos = vec4<f32>(in.projected_pos.xy, height, 1.0);
    } else if (drawable.is_variable_anchor == 2) {
        projected_pos = drawable.label_plane_matrix * projectedPoint;
        let variable_scale = select(fontScale, fontScale * perspective_ratio, drawable.is_offset != 0);
        variable_shift = in.projected_pos.xy * variable_scale;
    } else if (drawable.pitch_with_map != 0) {
        projected_pos = drawable.label_plane_matrix * vec4<f32>(in.projected_pos.xy + drawable.translation, in.height_offset, 1.0);
    } else if (all(in.projected_pos.xy == a_pos)) {
        projected_pos = drawable.label_plane_matrix * projectedPoint;
    } else {
        projected_pos = drawable.label_plane_matrix * projectTileWithElevation(in.projected_pos.xy + drawable.translation, in.height_offset, projection);
    }
    let z = select(0.0, projected_pos.z / projected_pos.w, drawable.pitch_with_map != 0);

    var projectionScaling = 1.0;
#ifdef PROJECTION_GLOBE
    if (drawable.pitch_with_map != 0) {
        let anchor_pos_tile_y = (drawable.coord_matrix * vec4<f32>(projected_pos.xy / projected_pos.w, z, 1.0)).y;
        projectionScaling = mix(projectionScaling, 1.0 / circumferenceRatioAtTileY(anchor_pos_tile_y, projection) * drawable.pitched_scale, projection.projection_transition);
    }
#endif
"
);

const VERTEX_POST_OFFSET: &str = mln_gfx::minify_wgsl!(
    r"
    var position = drawable.coord_matrix * vec4<f32>(projected_pos.xy / projected_pos.w + variable_shift + rotation_matrix * posOffset * projectionScaling, z, 1.0);
    if (drawable.pitch_with_map != 0) {
        position = projectTileWithElevation(position.xy, position.z, projection);
    }
    let gamma_scale = position.w;

    out.position = applyLayerDepth(position, projection);
    let tex_origin = vec2<f32>(f32(in.tex_origin.x), f32(in.tex_origin.y));
"
);

/// Leave one bilinear footprint beyond the visible edge. For pitched
/// labels the far plane bounds clip w across the entire quad.
const SYMBOL_SDF_OFFSET: &str = mln_gfx::minify_wgsl!(
    r"
#ifndef HAS_UNIFORM_u_halo_width
    let halo_width = row_number(in.feature, drawable.row_layout, 16u, drawable.halo_width_t);
#else
    let halo_width = select(props.icon_halo_width, props.text_halo_width, drawable.is_text_prop != 0);
#endif
#ifndef HAS_UNIFORM_u_halo_blur
    let halo_blur = row_number(in.feature, drawable.row_layout, 20u, drawable.halo_blur_t);
#else
    let halo_blur = select(props.icon_halo_blur, props.text_halo_blur, drawable.is_text_prop != 0);
#endif
    let offset = vec4<f32>(in.pixeloffset);
    let outline = drawable.is_text_prop != 0 && offset.w != 0.0;
    let EDGE_GAMMA = select(0.105, 0.0798, outline) / paintParams.pixel_ratio;
    var posOffset = a_offset / 32.0 * fontScale;
    if (outline) {
        let max_gamma = select(1.0, paintParams.far_z / drawable.gamma_scale, pitch_with_map);
        let extent = select(0.0, halo_width, is_halo) + max_gamma * (EDGE_GAMMA * SDF_PX + select(0.0, 1.19 * halo_blur, is_halo));
        let inset = max(0.0, 5.25 - extent / max(fontScale, 0.001)) * (4.0 / 3.0);
        posOffset += offset.xy * (fontScale * inset / 2048.0);
        a_tex += offset.zw * inset;
    } else if (drawable.is_text_prop == 0) {
        posOffset += offset.xy;
    }
"
);

/// Shared SDF vertex tail (`gamma_scaled`, `halo_edge`, `is_halo`, colors).
const SYMBOL_SDF_VERTEX_TAIL: &str = mln_gfx::minify_wgsl!(
    r"
    out.flags = select(0u, 1u, is_halo) | select(0u, 2u, drawable.is_text_prop != 0);
    let halo_blur_gamma = select(0.0, halo_blur * 1.19 / SDF_PX, is_halo);
    out.gamma_scaled = (halo_blur_gamma + EDGE_GAMMA) / (sdf_scale * drawable.gamma_scale) * gamma_scale;
    out.halo_edge = (6.0 - halo_width / sdf_scale) / SDF_PX;
#ifndef HAS_UNIFORM_u_fill_color
    out.fill_color = row_color(in.feature, drawable.row_layout, 4u, drawable.fill_color_t);
#endif
#ifndef HAS_UNIFORM_u_halo_color
    out.halo_color = row_color(in.feature, drawable.row_layout, 8u, drawable.halo_color_t);
#endif
"
);

const SDF_FRAGMENT_HEAD: &str = mln_gfx::minify_wgsl!(
    r"
@fragment
fn main(in: FragmentInput) -> @location(0) vec4<f32> {
    let is_halo = (in.flags & 1u) != 0u;
    let is_text = (in.flags & 2u) != 0u;
#ifndef HAS_UNIFORM_u_fill_color
    let fill_color = in.fill_color;
#else
    let fill_color = select(props.icon_fill_color, props.text_fill_color, is_text);
#endif
#ifndef HAS_UNIFORM_u_halo_color
    let halo_color = in.halo_color;
#else
    let halo_color = select(props.icon_halo_color, props.text_halo_color, is_text);
#endif
#ifndef HAS_UNIFORM_u_opacity
    let opacity = in.fade_opacity;
#else
    let opacity = select(props.icon_opacity, props.text_opacity, is_text) * in.fade_opacity;
#endif
    let uv = atlas_pos(in.tex_origin, in.tex);
"
);

const SDF_FRAGMENT_MID: &str = mln_gfx::minify_wgsl!(
    r"
    let color = select(fill_color, halo_color, is_halo);
    let gamma_scaled = in.gamma_scaled;

    // For halos, offset the inner edge outward to create the ring
    var inner_edge = (256.0 - 64.0) / 256.0;
    if (is_halo) {
        inner_edge = inner_edge + gamma_scaled;
    }
"
);

const SDF_FRAGMENT_TAIL: &str = mln_gfx::minify_wgsl!(
    r"
    var alpha = smoothstep(inner_edge - gamma_scaled, inner_edge + gamma_scaled, dist);

    // When drawing halos, make the inside transparent so the fill can show through
    if (is_halo) {
        alpha = min(smoothstep(in.halo_edge - gamma_scaled, in.halo_edge + gamma_scaled, dist), 1.0 - alpha);
    }

    let coverage = alpha * opacity;
    let outAlpha = color.a * coverage;
#ifdef PROJECTION_GLOBE
    let ndotl = mln_globe_ndotl(in.globe_normal);
#else
    let ndotl = paintParams.light_ambient.w;
#endif

    return mln_fog_at(mln_light(vec4<f32>(color.rgb * coverage, outAlpha), ndotl, props.lighting_mix), in.anchor_inv_w, in.position.xy);
}
"
);

const PRELUDE_BASE: &str = mln_gfx::minify_wgsl!(
    r"
const c_offscreen_degenerate_triangle_location: f32 = -2.0;
"
);

const PRELUDE_SDF: &str = mln_gfx::minify_wgsl!(
    r"
const SDF_PX: f32 = 8.0;
"
);

/// Shared vertex stage sections for all three symbol programs.
macro_rules! symbol_vertex {
    (
        varyings: $varyings:expr,
        params: $params:expr,
        early_cull: $early_cull:expr,
        pos_offset: [$($pos_offset:expr),+ $(,)?],
        texsize: $texsize:expr,
        tail: [$($tail:expr),* $(,)?],
    ) => {
        &[
            UNPACK_OPACITY,
            GROUND_VISIBILITY,
            mln_gfx::minify_wgsl!(concat!(
                "struct VertexOutput {\n    @builtin(position) position: vec4<f32>,",
                $varyings,
                r"};
@vertex
fn main(",
                $params,
                r") -> VertexOutput {
    var out: VertexOutput;

    let drawable = drawableVector[globalIndex.value];
    var a_tex = vec2<f32>(f32(in.data.x), f32(in.data.y));
    let a_size = vec2<f32>(f32(in.data.z), f32(in.data.w));
    let a_size_min = floor(a_size.x * 0.5);
",
                $early_cull
            )),
            VERTEX_MAIN_BODY,
            $($pos_offset,)+
            VERTEX_POST_OFFSET,
            mln_gfx::minify_wgsl!(concat!(
                "    let texsize = ",
                $texsize,
                r";
    out.tex = (a_tex - tex_origin) / texsize;
    out.tex_origin = tex_origin / texsize;
    out.fade_opacity = final_opacity;
"
            )),
            $($tail,)*
            mln_gfx::minify_wgsl!("    return out;\n}\n"),
        ]
    };
}

pub(crate) const SYMBOL_ICON: WgslSource = WgslSource {
    vertex: symbol_vertex! {
        varyings: symbol_varyings!(icon),
        params: "in: VertexInput",
        early_cull: "",
        pos_offset: [mln_gfx::minify_wgsl!(
            "    var posOffset = a_offset * max(vec2<f32>(f32(in.pixeloffset.z), f32(in.pixeloffset.w)) / 256.0, vec2<f32>(fontScale)) / 32.0 + vec2<f32>(f32(in.pixeloffset.x), f32(in.pixeloffset.y)) / 16.0;\n"
        )],
        texsize: "drawable.texsize",
        tail: [],
    },
    fragment: &[mln_gfx::minify_wgsl!(concat!(
        "struct FragmentInput {\n    @builtin(position) position: vec4<f32>,",
        symbol_varyings!(icon),
        r"};

@fragment
fn main(in: FragmentInput) -> @location(0) vec4<f32> {
#ifdef HAS_UNIFORM_u_opacity
    let opacity = props.icon_opacity * in.fade_opacity;
#else
    // The vertex stage multiplies the fade opacity in.
    let opacity = in.fade_opacity;
#endif
#ifdef PROJECTION_GLOBE
    let ndotl = mln_globe_ndotl(in.globe_normal);
#else
    let ndotl = paintParams.light_ambient.w;
#endif
    return mln_fog_at(mln_light(textureSample(texture, texture_sampler, atlas_pos(in.tex_origin, in.tex)) * opacity, ndotl, props.lighting_mix), in.anchor_inv_w, in.position.xy);
}
"
    ))],
    prelude: &[PRELUDE_BASE],
};

pub(crate) const SYMBOL_SDF: WgslSource = WgslSource {
    vertex: symbol_vertex! {
        varyings: symbol_varyings!(sdf),
        params: "in: VertexInput, @builtin(instance_index) instance_index: u32",
        early_cull: "    let is_halo = drawable.draws_halo != 0 && instance_index == 0u;\n",
        pos_offset: [SYMBOL_SDF_OFFSET, mln_gfx::minify_wgsl!("    let sdf_scale = fontScale;\n")],
        texsize: "drawable.texsize",
        tail: [SYMBOL_SDF_VERTEX_TAIL],
    },
    fragment: &[
        mln_gfx::minify_wgsl!(concat!(
            "struct FragmentInput {\n    @builtin(position) position: vec4<f32>,",
            symbol_varyings!(sdf),
            "};\n"
        )),
        SDF_FRAGMENT_HEAD,
        SDF_FRAGMENT_MID,
        mln_gfx::minify_wgsl!(
            r"    let sample = textureSample(texture, texture_sampler, uv);
    let dist = select(sample.a, sample.r, is_text);
"
        ),
        SDF_FRAGMENT_TAIL,
    ],
    prelude: &[PRELUDE_BASE, PRELUDE_SDF],
};

macro_rules! mixed_varyings {
    () => {
        symbol_varyings!(
            sdf,
            r"    @location(8) @interpolate(flat) planes: u32,
    @location(6) @interpolate(flat) plane_step: f32,
#ifndef HAS_UNIFORM_u_palette
    @location(13) @interpolate(flat) palette_1: vec4<f32>,
    @location(14) @interpolate(flat) palette_2: vec4<f32>,
    @location(10) @interpolate(flat) palette_3: vec4<f32>,
#endif
"
        )
    };
}

pub(crate) const SYMBOL_TEXT_AND_ICON: WgslSource = WgslSource {
    vertex: symbol_vertex! {
        varyings: mixed_varyings!(),
        params: "in: VertexInput, @builtin(instance_index) instance_index: u32",
        early_cull: r"    let is_halo = drawable.draws_halo != 0 && instance_index == 0u;
    let is_icon = a_size.x - 2.0 * a_size_min == 0.0;
    let color_planes = select(0u, u32(in.pixeloffset.x) | (u32(in.pixeloffset.y) << 15u), is_icon);
    if (is_halo && color_planes != 0u) {
        out.position = vec4<f32>(c_offscreen_degenerate_triangle_location,
                                 c_offscreen_degenerate_triangle_location,
                                 c_offscreen_degenerate_triangle_location, 1.0);
        return out;
    }
",
        pos_offset: [
            SYMBOL_SDF_OFFSET,
            mln_gfx::minify_wgsl!("    let sdf_scale = select(fontScale, fontScale * offset.z / 256.0, is_icon && color_planes == 0u);\n"),
        ],
        texsize: "select(drawable.texsize, drawable.texsize_icon, is_icon)",
        tail: [
            SYMBOL_SDF_VERTEX_TAIL,
            mln_gfx::minify_wgsl!(
                r"    out.planes = color_planes;
    out.plane_step = select(0.0, offset.z / texsize.y, is_icon);
#ifndef HAS_UNIFORM_u_palette
    out.palette_1 = props.palette_1;
    if (is_icon && (drawable.palette_layout & 65536u) != 0u) {
        out.palette_1 = linear_paint(row_color(in.feature, drawable.palette_layout, 4u, drawable.palette_1_t));
    }
    out.palette_2 = props.palette_2;
    if (is_icon && (drawable.palette_layout & 131072u) != 0u) {
        out.palette_2 = linear_paint(row_color(in.feature, drawable.palette_layout, 8u, drawable.palette_2_t));
    }
    out.palette_3 = props.palette_3;
    if (is_icon && (drawable.palette_layout & 262144u) != 0u) {
        out.palette_3 = linear_paint(row_color(in.feature, drawable.palette_layout, 12u, drawable.palette_3_t));
    }
#endif
"
            ),
        ],
    },
    fragment: &[
        mln_gfx::minify_wgsl!(concat!(
            "struct FragmentInput {\n    @builtin(position) position: vec4<f32>,",
            mixed_varyings!(),
            "};\n"
        )),
        SDF_FRAGMENT_HEAD,
        mln_gfx::minify_wgsl!(
            r"    if (in.planes != 0u) {
        var texel = textureSampleLevel(texture_icon, texture_icon_sampler, uv, 0.0);
        var shaded = select(texel, fill_color * texel.a, in.planes == 2u);
        if (in.planes > 2u || (in.planes == 2u && (texel.r + texel.g + texel.b) > 0.0)) {
            // Compose the glyph in linear light before fading it as a unit.
            let tint = linear_paint(fill_color);
            var result = vec4<f32>(0.0);
            var gradient = vec4<f32>(0.0);
            var coord = uv;
            var planes = in.planes;
            loop {
                let kind = planes & 3u;
                var src: vec4<f32>;
                if (kind == 2u) {
                    // Alpha includes foreground. Filtering and byte rounding
                    // can make the weights exceed the remaining opacity.
                    let sum = texel.r + texel.g + texel.b;
                    let coverage = min(texel.a, 1.0 - gradient.a);
#ifdef HAS_UNIFORM_u_palette
                    src = props.palette_1 * texel.r + props.palette_2 * texel.g + props.palette_3 * texel.b;
#else
                    src = in.palette_1 * texel.r + in.palette_2 * texel.g + in.palette_3 * texel.b;
#endif
                    src = src * min(1.0, coverage / max(sum, 0.000001)) + tint * max(0.0, coverage - sum);
                } else {
                    src = linear_paint(texel);
                }
                if (kind == 3u) {
                    gradient = src;
                } else {
                    src += gradient;
                    gradient = vec4<f32>(0.0);
                    result = src + result * (1.0 - src.a);
                }
                planes >>= 2u;
                if (planes == 0u) { break; }
                coord.y += in.plane_step;
                texel = textureSampleLevel(texture_icon, texture_icon_sampler, coord, 0.0);
            }
            let c = result.rgb / max(result.a, 0.000001);
            let rgb = select(c * 12.92, 1.055 * pow(max(c, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.4)) - 0.055, c > vec3<f32>(0.0031308));
            shaded = vec4<f32>(rgb * result.a, result.a);
        }
        shaded *= opacity;
#ifdef PROJECTION_GLOBE
        let ndotl = mln_globe_ndotl(in.globe_normal);
#else
        let ndotl = paintParams.light_ambient.w;
#endif
        return mln_fog_at(mln_light(shaded, ndotl, props.lighting_mix), in.anchor_inv_w, in.position.xy);
    }
"
        ),
        SDF_FRAGMENT_MID,
        mln_gfx::minify_wgsl!(
            r"    var dist: f32;
    if (in.plane_step > 0.0) {
        dist = textureSampleLevel(texture_icon, texture_icon_sampler, uv, 0.0).a;
    } else {
        dist = textureSampleLevel(texture, texture_sampler, uv, 0.0).r;
    }
"
        ),
        SDF_FRAGMENT_TAIL,
    ],
    prelude: &[
        PRELUDE_BASE,
        PRELUDE_SDF,
        mln_gfx::minify_wgsl!(
            r"
fn linear_paint(color: vec4<f32>) -> vec4<f32> {
    let fg = color.rgb / max(color.a, 0.000001);
    let linear = select(fg / 12.92, pow(max((fg + 0.055) / 1.055, vec3<f32>(0.0)), vec3<f32>(2.4)), fg > vec3<f32>(0.04045));
    return vec4<f32>(linear * color.a, color.a);
}
"
        ),
    ],
};
