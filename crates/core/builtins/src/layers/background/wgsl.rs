//! The WGSL of the backgrounds' programs.

use mln_gfx::shaders::source::WgslSource;

use crate::layers::pattern::WGSL_PATTERN_POS;

pub(crate) const BACKGROUND_PATTERN: WgslSource = WgslSource {
    vertex: &[
        WGSL_PATTERN_POS,
        mln_gfx::minify_wgsl!(
            r"
struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) pos_a: vec2<f32>,
    @location(1) pos_b: vec2<f32>,
#ifdef PROJECTION_GLOBE
    @location(2) globe_normal: vec3<f32>,
#endif
};

@vertex
fn main(in: VertexInput) -> VertexOutput {
    var out: VertexOutput;

    let drawable = drawableVector[globalIndex.value];

    let pos = vec2<f32>(f32(in.pos.x), f32(in.pos.y));

    // Use get_pattern_pos helper function for pattern positioning
    out.pos_a = get_pattern_pos(
        drawable.pixel_coord_upper,
        drawable.pixel_coord_lower,
        props.scale_a * props.pattern_size_a,
        drawable.tile_units_to_pixels,
        pos
    );

    out.pos_b = get_pattern_pos(
        drawable.pixel_coord_upper,
        drawable.pixel_coord_lower,
        props.scale_b * props.pattern_size_b,
        drawable.tile_units_to_pixels,
        pos
    );

    let projection = projectionVector[globalIndex.value];
    let clip = projectTileWithPoles(pos, pos, projection);
    out.position = clip;
#ifdef PROJECTION_GLOBE
    out.globe_normal = globeSurfaceNormal(pos, pos, projection);
#endif
    return out;
}
"
        ),
    ],
    fragment: &[mln_gfx::minify_wgsl!(
        r"
struct FragmentInput {
    @builtin(position) position: vec4<f32>,
    @location(0) pos_a: vec2<f32>,
    @location(1) pos_b: vec2<f32>,
#ifdef PROJECTION_GLOBE
    @location(2) globe_normal: vec3<f32>,
#endif
};

@fragment
fn main(in: FragmentInput) -> @location(0) vec4<f32> {
    let texsize = props.texsize;

    // A crossfade at 0 or 1 shows one pattern, so skip the other.
    var color_a = vec4<f32>(0.0);
    if (props.mix < 1.0) {
        let imagecoord_a = gl_mod(in.pos_a, vec2<f32>(1.0));
        let pos_a = atlas_pos(props.pattern_tl_a / texsize, (props.pattern_br_a - props.pattern_tl_a) / texsize * imagecoord_a);
        color_a = textureSample(image, image_sampler, pos_a);
    }
    var color_b = vec4<f32>(0.0);
    if (props.mix > 0.0) {
        let imagecoord_b = gl_mod(in.pos_b, vec2<f32>(1.0));
        let pos_b = atlas_pos(props.pattern_tl_b / texsize, (props.pattern_br_b - props.pattern_tl_b) / texsize * imagecoord_b);
        color_b = textureSample(image, image_sampler, pos_b);
    }

#ifdef PROJECTION_GLOBE
    let ndotl = mln_globe_ndotl(in.globe_normal);
#else
    let ndotl = paintParams.light_ambient.w;
#endif

    // Mix patterns and apply opacity
    return mln_fog_at(mln_light(mix(color_a, color_b, props.mix) * props.opacity, ndotl, props.lighting_mix), in.position.w, in.position.xy);
}
"
    )],
    prelude: &[],
};

pub(crate) const BACKGROUND: WgslSource = WgslSource {
    vertex: &[mln_gfx::minify_wgsl!(
        r"
struct VertexOutput {
    @builtin(position) position: vec4<f32>,
#ifdef PROJECTION_GLOBE
    @location(0) globe_normal: vec3<f32>,
#endif
};

@vertex
fn main(in: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    let pos = vec2<f32>(f32(in.pos.x), f32(in.pos.y));
    let projection = projectionVector[globalIndex.value];
    let clip = projectTileWithPoles(pos, pos, projection);
    out.position = clip;
#ifdef PROJECTION_GLOBE
    out.globe_normal = globeSurfaceNormal(pos, pos, projection);
#endif
    return out;
}
"
    )],
    fragment: &[mln_gfx::minify_wgsl!(
        r"
struct FragmentInput {
    @builtin(position) position: vec4<f32>,
#ifdef PROJECTION_GLOBE
    @location(0) globe_normal: vec3<f32>,
#endif
};

@fragment
fn main(in: FragmentInput) -> @location(0) vec4<f32> {
#ifdef PROJECTION_GLOBE
    let ndotl = mln_globe_ndotl(in.globe_normal);
#else
    let ndotl = paintParams.light_ambient.w;
#endif
    return mln_fog_at(mln_light(props.color * props.opacity, ndotl, props.lighting_mix), in.position.w, in.position.xy);
}
"
    )],
    prelude: &[],
};
