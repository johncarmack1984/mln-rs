use mln_gfx::shaders::source::HlslSource;

pub(crate) const RASTER: HlslSource = HlslSource {
    shared: mln_gfx::minify_hlsl!(
        r"
struct Varyings {
    float4 position : SV_Position;
    float3 pos0 : TEXCOORD0;
#ifdef RASTER_FADE
    float3 pos1 : TEXCOORD1;
#endif
    float2 fade : TEXCOORD2;
#ifdef PROJECTION_GLOBE
    float3 globe_normal : TEXCOORD3;
#endif
};
"
    ),
    vertex: &[mln_gfx::minify_hlsl!(
        r"
// How much of the parent's image shows, and the fading opacity.

Varyings main(VertexInput input) {
    Varyings output = (Varyings)0;
    // The vertices span the unit square, which the warp puts on the quad
    // of the corners: blended from the projective warp towards the
    // bilinear one, whose homogeneous denominator is one at the top left.
    float2 fractional = float2(input.a_pos) / 8192.0;
    float2 top_left = props.coords_top.xy;
    float2 top_right = props.coords_top.zw;
    float2 bottom_left = props.coords_bottom.xy;
    float2 bottom_right = props.coords_bottom.zw;
    float2 bilinear = lerp(lerp(top_left, top_right, fractional.x), lerp(bottom_left, bottom_right, fractional.x), fractional.y);
    float denominator = dot(props.image_warp.xy, fractional) + 1.0;
    float2 across_top = top_right - top_left + props.image_warp.x * top_right;
    float2 down_left = bottom_left - top_left + props.image_warp.y * bottom_left;
    float2 projective = (across_top * fractional.x + down_left * fractional.y + top_left) / denominator;
    float2 position = lerp(projective, bilinear, props.image_warp.z);
    output.position = projectTile(position, position);
#ifdef PROJECTION_GLOBE
    output.globe_normal = globeSurfaceNormal(position, position);
#endif

    // We are using Int16 for texture position coordinates to give us enough precision for
    // fractional coordinates. We use 8192 to scale the texture coordinates in the buffer
    // as an arbitrarily high number to preserve adequate precision when rendering.
    // This is also the same value as the EXTENT we are using for our tile buffer pos coordinates,
    // so math for modifying either is consistent.
    float2 position0 = float2(input.a_texture_pos) / 8192.0;
    // The texture coordinates weighted by the reciprocal of the
    // denominator, blended as the position is, interpolate projectively.
    float weight = lerp(1.0 / denominator, 1.0, props.image_warp.z);
    output.pos0 = float3(position0 * weight, weight);
#ifdef RASTER_FADE
    float2 position1 = (position0 * drawableVector[ubo_index].scale_parent) + drawableVector[ubo_index].tl_parent;
    output.pos1 = float3(position1 * weight, weight);
#endif
    output.fade = float2(drawableVector[ubo_index].fade_t, drawableVector[ubo_index].fade_opacity);
    return output;
}
"
    )],
    fragment: &[mln_gfx::minify_hlsl!(
        r"
float4 main(Varyings input) : SV_Target {
    float4 color0 = image0_texture.Sample(image0_sampler, input.pos0.xy / input.pos0.z);
#ifdef RASTER_FADE
    // read and cross-fade colors from the main and parent tiles
    float4 color1 = image1_texture.Sample(image1_sampler, input.pos1.xy / input.pos1.z);
    // Premultiplied colors blend, and the blend's color is then unpremultiplied.
    float4 color = lerp(color0, color1, input.fade.x);
#else
    float4 color = color0;
#endif

#ifdef RASTER_COLOR_ADJUST
    if (color.a > 0.0) {
        color.rgb = color.rgb / color.a;
    }
    float alpha = color.a * props.opacity * input.fade.y;
    float3 rgb = color.rgb;

    // spin
    rgb = float3(
        dot(rgb, props.spin_weights.xyz),
        dot(rgb, props.spin_weights.zxy),
        dot(rgb, props.spin_weights.yzx));

    // saturation
    float average = (color.r + color.g + color.b) / 3.0;
    rgb += (average - rgb) * props.saturation_factor;

    // contrast
    rgb = (rgb - 0.5) * props.contrast_factor + 0.5;

    // brightness
    float3 high_vec = float3(props.brightness_low, props.brightness_low, props.brightness_low);
    float3 low_vec = float3(props.brightness_high, props.brightness_high, props.brightness_high);

    float4 out_color = float4(lerp(high_vec, low_vec, rgb) * alpha, alpha);
#else
    float4 out_color = color * (props.opacity * input.fade.y);
#endif
#ifdef PROJECTION_GLOBE
    float ndotl = mln_globe_ndotl(input.globe_normal);
#else
    float ndotl = paintParams.light_ambient.w;
#endif
    return mln_fog(mln_light(out_color, ndotl, props.lighting_mix), input.position);
}
"
    )],
};
