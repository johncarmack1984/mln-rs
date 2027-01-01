//! Shared HLSL projection, paint and texture helpers.

pub(super) const COMMON: &str = mln_gfx::minify_hlsl!(
    r"
static const float PI = 3.141592653589793;
#define M_PI 3.1415926535897932384626433832795

float modulo(float x, float y) { return x - y * floor(x / y); }
float2 modulo(float2 x, float2 y) { return x - y * floor(x / y); }

int2 texture_size(Texture2D<float4> image) {
    uint width, height;
    image.GetDimensions(width, height);
    return int2(width, height);
}
"
);

pub(super) const VERTEX: &str = mln_gfx::minify_hlsl!(
    r"
// Unpack a pair of values that have been packed into a single float.
// The packed values are assumed to be 8-bit unsigned integers, and are
// packed like so:
// packedValue = floor(input[0]) * 256 + input[1],
float2 unpack_float(const float packedValue) {
    int packedIntValue = int(packedValue);
    int v0 = packedIntValue / 256;
    return float2(v0, packedIntValue - v0 * 256);
}

// To minimize the number of attributes needed, we encode a 4-component
// color into a pair of floats (i.e. a float2) as follows:
// [ floor(color.r * 255) * 256 + color.g * 255,
//   floor(color.b * 255) * 256 + color.a * 255 ]
float4 decode_color(const float2 encodedColor) {
    return float4(
        unpack_float(encodedColor[0]) / 255.0,
        unpack_float(encodedColor[1]) / 255.0
    );
}

// Unpack a pair of paint values and interpolate between them.
float unpack_mix_float(const float2 packedValue, const float t) {
    return lerp(packedValue[0], packedValue[1], t);
}

// Unpack a pair of paint values and interpolate between them.
float4 unpack_mix_color(const float4 packedColors, const float t) {
    float4 minColor = decode_color(float2(packedColors[0], packedColors[1]));
    float4 maxColor = decode_color(float2(packedColors[2], packedColors[3]));
    return lerp(minColor, maxColor, t);
}

// Pole vertices carry these sentinel Y values in their raw position.
#define GLOBE_POLE_NORTH_Y -32767.5
#define GLOBE_POLE_SOUTH_Y 32766.5

#ifdef PROJECTION_GLOBE

#define GLOBE_RADIUS 6371008.8
#define GLOBE_PI 3.1415926535897932384626433832795
// The tile's anchor, its middle, in tile units.
#define GLOBE_ANCHOR 4096.0

// The small-angle functions below are exact to float32 where the GPU's builtins may only be close in absolute terms.

// e^x - 1.
float globeExpm1(float x) {
    return abs(x) < 0.01 ? x * (1.0 + x * (0.5 + x * (1.0 / 6.0 + x * (1.0 / 24.0)))) : exp(x) - 1.0;
}

float globeTan(float a) {
    float a2 = a * a;
    return abs(a) < 0.1 ? a * (1.0 + a2 * (1.0 / 3.0 + a2 * (2.0 / 15.0))) : tan(a);
}

// The sine and versine (1 - cosine) of `a`.
float2 globeSinVersin(float a) {
    float a2 = a * a;
    float sin_a = a * (1.0 - a2 / 6.0 * (1.0 - a2 / 20.0));
    // 1 - cos(a)
    float versin_a = a2 * 0.5 * (1.0 - a2 / 12.0 * (1.0 - a2 / 30.0));
    if (abs(a) >= 0.1) {
        float half_sin = sin(a * 0.5);
        sin_a = sin(a);
        versin_a = 2.0 * half_sin * half_sin;
    }
    return float2(sin_a, versin_a);
}

// The sine and versine of the angle whose half has the tangent `t`, which are rational in `t`: exact to float32 at any
// angle, where the trigonometric builtins may err by a few pixels across a magnified tile.
float2 globeHalfTangentSinVersin(float t) {
    return float2(2.0 * t, 2.0 * t * t) / (1.0 + t * t);
}

// The change in the sine and cosine of an angle whose sine and cosine are `sc` when it turns by the angle whose sine and
// versine are `turn`.
float2 globeTurn(float2 sc, float2 turn) {
    return float2(sc.y * turn.x - sc.x * turn.y, -sc.x * turn.x - sc.y * turn.y);
}

#ifdef MLN_PROJECTION

// Tile position (0..EXTENT) to a point on the unit sphere, as its offset from the tile's anchor. The offset is built from
// the position's distance from the anchor alone, so float32 rounds it to its own size, a tile's, not the sphere's. The
// pole sentinels in rawPos map to the poles.
float3 projectToSphere(float2 translatedPos, float2 rawPos) {
    float2 d = translatedPos - GLOBE_ANCHOR;
    float4 anchor = MLN_PROJECTION.anchor_angles;
    float d_lng = d.x * MLN_PROJECTION.tile_mercator_coords.z * (2.0 * GLOBE_PI);
    // The latitude is 2 atan(e^m) - pi/2 of the Mercator exponent m = pi - 2 pi y; the tangent of half its change from
    // the anchor's is rational in e^(m - m_anchor) - 1.
    float e = globeExpm1(d.y * MLN_PROJECTION.tile_mercator_coords.w * (-2.0 * GLOBE_PI));
    float half_d_lat_tan = anchor.w * e / (2.0 + (1.0 + anchor.z) * e);
    float2 lng = globeTurn(anchor.xy, globeSinVersin(d_lng));
    float2 lat = globeTurn(anchor.zw, globeHalfTangentSinVersin(half_d_lat_tan));
    float cos_lat = anchor.w + lat.y;
    float3 offset = float3(lng.x * cos_lat + anchor.x * lat.y, lat.x, lng.y * cos_lat + anchor.y * lat.y);
    if (rawPos.y < GLOBE_POLE_NORTH_Y) {
        offset = float3(0.0, 1.0, 0.0) - MLN_PROJECTION.anchor.xyz;
    }
    if (rawPos.y > GLOBE_POLE_SOUTH_Y) {
        offset = float3(0.0, -1.0, 0.0) - MLN_PROJECTION.anchor.xyz;
    }
    return offset;
}

// The point `angles` (radians right and up) from a point on the unit sphere, both as offsets from the tile's anchor.
float3 globeRotateVector(float3 offset, float2 angles) {
    float3 vec = MLN_PROJECTION.anchor.xyz + offset;
    float3 axisRight = float3(vec.z, 0.0, -vec.x);
    float3 axisUp = cross(axisRight, vec);
    axisRight = normalize(axisRight);
    axisUp = normalize(axisUp);
    float3 v = axisRight * globeTan(angles.x) + axisUp * globeTan(angles.y);
    // normalize(vec + v) - vec for a unit vec, without the cancellation.
    float v2 = dot(v, v);
    float len = sqrt(1.0 + v2);
    return offset + (v - vec * (v2 / (len + 1.0))) / len;
}

// cos(latitude) at a tile Y, from the same exp() form as projectToSphere.
float circumferenceRatioAtTileY(float tileY) {
    float mercator_pos_y = MLN_PROJECTION.tile_mercator_coords.y + MLN_PROJECTION.tile_mercator_coords.w * tileY;
    float t = exp(GLOBE_PI - (mercator_pos_y * GLOBE_PI * 2.0));
    return (2.0 * t) / (t * t + 1.0);
}

float projectLineThickness(float tileY) {
    float thickness = 1.0 / circumferenceRatioAtTileY(tileY);
    if (MLN_PROJECTION.projection_transition < 0.999) {
        return lerp(1.0, thickness, MLN_PROJECTION.projection_transition);
    }
    return thickness;
}

// Signed distance to the horizon plane, positive on the visible side.
float globeClipDistance(float3 offset) {
    return dot(offset, MLN_PROJECTION.clipping_plane.xyz) + MLN_PROJECTION.anchor.w;
}

// A point on the unit sphere, offset from the tile's anchor, raised by `elevation` meters.
float3 globeElevate(float3 offset, float elevation) {
    return offset + (MLN_PROJECTION.anchor.xyz + offset) * (elevation / GLOBE_RADIUS);
}

// sphereOffset is projectToSphere's.
float4 interpolateProjection(float2 posInTile, float3 sphereOffset, float elevation) {
    float3 elevatedOffset = globeElevate(sphereOffset, elevation);
    float4 globePosition = mul(MLN_PROJECTION.matrix, float4(elevatedOffset, 1.0));
    // W - Z must keep the plane distance's sign even for corners behind the camera.
    // Otherwise clipping a triangle that crosses the eye can discard its visible end.
    globePosition.z = globePosition.w - globeClipDistance(elevatedOffset) * abs(globePosition.w) - MLN_PROJECTION.depth_offset;

    if (MLN_PROJECTION.projection_transition > 0.999) {
        return globePosition;
    }

    float4 flatPosition = mul(MLN_PROJECTION.fallback_matrix, float4(posInTile, elevation, 1.0));
    const float z_globeness_threshold = 0.2;
    float4 result = globePosition;
    result.z = lerp(0.0, globePosition.z, clamp((MLN_PROJECTION.projection_transition - z_globeness_threshold) / (1.0 - z_globeness_threshold), 0.0, 1.0));
    result.xyw = lerp(flatPosition.xyw, globePosition.xyw, MLN_PROJECTION.projection_transition);
    if ((posInTile.y < GLOBE_POLE_NORTH_Y) || (posInTile.y > GLOBE_POLE_SOUTH_Y)) {
        result = globePosition;
        const float poles_hidden_anim_percentage = 0.02;
        result.z = lerp(globePosition.z, 100.0, pow(max((1.0 - MLN_PROJECTION.projection_transition) / poles_hidden_anim_percentage, 0.0), 8.0));
    }
    return result;
}

// Keeps the matrix Z, for geometry that needs the depth buffer.
float4 interpolateProjectionFor3D(float2 posInTile, float3 sphereOffset, float elevation) {
    float4 globePosition = mul(MLN_PROJECTION.matrix, float4(globeElevate(sphereOffset, elevation), 1.0));
    if (MLN_PROJECTION.projection_transition > 0.999) {
        return globePosition;
    }
    float4 fallbackPosition = mul(MLN_PROJECTION.fallback_matrix, float4(posInTile, elevation, 1.0));
    return lerp(fallbackPosition, globePosition, MLN_PROJECTION.projection_transition);
}

float4 projectTile(float2 pos) {
    return interpolateProjection(pos, projectToSphere(pos + MLN_PROJECTION.translate, float2(0.0, 0.0)), 0.0);
}

// The zoom 0 tile's buffer wraps around the planet onto the tile itself, so the line shaders discard the fragments
// beyond its X extent; every other tile (a mercator width below the whole world's) hands on a value inside it.
float antimeridianClipX(float2 posInTile) {
    return MLN_PROJECTION.tile_mercator_coords.z * 8192.0 >= 1.0 ? posInTile.x : 0.0;
}

// The variant for geometry that can carry pole vertices; rawPos is the untranslated position.
float4 projectTile(float2 pos, float2 rawPos) {
    return interpolateProjection(pos, projectToSphere(pos + MLN_PROJECTION.translate, rawPos), 0.0);
}

float4 projectTileWithElevation(float2 pos, float elevation) {
    return interpolateProjection(pos, projectToSphere(pos + MLN_PROJECTION.translate, float2(0.0, 0.0)), elevation);
}

float4 projectTileFor3D(float2 pos, float elevation) {
    return interpolateProjectionFor3D(pos, projectToSphere(pos + MLN_PROJECTION.translate, pos), elevation);
}

float3 globeSurfaceNormal(float2 pos, float2 rawPos) {
    return MLN_PROJECTION.anchor.xyz + projectToSphere(pos + MLN_PROJECTION.translate, rawPos);
}

float4 applyLayerDepth(float4 position) {
    return position;
}

#endif

#else

#ifdef MLN_PROJECTION

// On non-globe projections, `depth_offset` carries a 2D read-only layer's
// depth in (0, 1) when the draw uses a fixed [0, 1] viewport instead of a
// per-layer depth range. A negative value flattens clip Z to 0 for a
// depth-writing layer with its own viewport range. Zero keeps the matrix Z.
float4 applyLayerDepth(float4 position) {
#ifdef CLIP_LAYER_DEPTH
    if (MLN_PROJECTION.depth_offset > 0.0) {
        position.z = MLN_PROJECTION.depth_offset * position.w;
    } else if (MLN_PROJECTION.depth_offset < 0.0) {
        position.z = 0.0;
    }
#endif
    return position;
}

float4 projectTile(float2 pos) {
    return applyLayerDepth(mul(MLN_PROJECTION.matrix, float4(pos, 0.0, 1.0)));
}

// Pole vertices only exist on the globe; put them behind the near plane so their triangles are clipped.
float4 projectTile(float2 pos, float2 rawPos) {
    float4 result = applyLayerDepth(mul(MLN_PROJECTION.matrix, float4(pos, 0.0, 1.0)));
    if (rawPos.y < GLOBE_POLE_NORTH_Y || rawPos.y > GLOBE_POLE_SOUTH_Y) {
        result.z = -10000000.0;
    }
    return result;
}

float4 projectTileWithElevation(float2 pos, float elevation) {
    return mul(MLN_PROJECTION.matrix, float4(pos, elevation, 1.0));
}

float4 projectTileFor3D(float2 pos, float elevation) {
    return mul(MLN_PROJECTION.matrix, float4(pos, elevation, 1.0));
}

#endif

float projectLineThickness(float tileY) {
    return 1.0;
}

#endif
"
);

pub(super) const FRAGMENT: &str = mln_gfx::minify_hlsl!(
    r"
// The atlas texture coordinate of an image's origin plus an offset from it,
// both normalized by a power-of-two atlas size. Snapping the offset to 2^-24
// makes the sum exact, so the sampled position, and the pixels, don't depend
// on where the image sits in the atlas. Adding an unsnapped offset rounds it
// to a precision that depends on the origin.
float2 atlas_pos(const float2 origin, const float2 offset) {
    return origin + round(offset * 16777216.0) / 16777216.0;
}

#ifdef PROJECTION_GLOBE
// The line fragments beyond the zoom 0 tile's X extent; see antimeridianClipX in the vertex prelude.
bool clippedAtAntimeridian(float tileX) {
    return tileX < 0.0 || tileX >= 8192.0;
}
#endif
"
);

/// Mix a premultiplied color with the sky fog in linear light, preserving
/// coverage. Perspective depth is affine in the fragment's reciprocal clip w.
pub(crate) const FOG: &str = mln_gfx::minify_hlsl!(
    r"
float4 mln_fog_at(float4 color, float inv_w, float2 pixel) {
    float near = paintParams.fog_depth_range.x;
    float far = paintParams.fog_depth_range.y;
    if (paintParams.fog_ground_blend >= 1.0 || far <= near || color.a == 0.0) {
        return color;
    }
    float depth = min(far / (far - near) * (1.0 - near * inv_w), 1.0);
    if (depth <= paintParams.fog_ground_blend) {
        return color;
    }
    float horizon_blend = paintParams.fog_horizon_blend;
    float horizon = smoothstep(0.0, 1.0, (depth - horizon_blend) / max(1.0 - horizon_blend, 1e-6));
    float4 tint = lerp(paintParams.fog_color, paintParams.fog_horizon_color, horizon);
    float4 sky = paintParams.fog_sky_gradient;
    if (sky.w > 0.0 && inv_w <= sky.w) {
        float2 delta = (pixel - paintParams.world_size * 0.5) / paintParams.pixel_ratio;
        float above = dot(delta, sky.xy) - sky.z;
        if (above > 0.0) {
            // Match the sky pass's premultiplied sRGB ramp, then fog in linear light.
            float weight = max(1.0 - above, 0.0);
            float3 encoded = pow(tint.rgb / max(tint.a, 1e-6), (float3)(1.0 / 2.2));
            float4 ramp = lerp(paintParams.fog_sky_color, float4(encoded * tint.a, tint.a), weight * weight);
            tint = float4(pow(ramp.rgb / max(ramp.a, 1e-6), (float3)2.2) * ramp.a, ramp.a);
        }
    }
    float along = (depth - paintParams.fog_ground_blend) / (1.0 - paintParams.fog_ground_blend);
    float strength = along * along;
    float3 surface = pow(max(color.rgb / color.a, (float3)0.0), (float3)2.2);
    float3 mixed = surface * (1.0 - strength * tint.a) + tint.rgb * strength;
    return float4(pow(mixed, (float3)(1.0 / 2.2)) * color.a, color.a);
}

float4 mln_fog(float4 color, float inv_w) {
    return mln_fog_at(color, inv_w, paintParams.world_size * 0.5);
}

// A pixel shader receives clip w in SV_Position.w. Screen-space layers
// supply reciprocal depth directly to mln_fog_at.
float4 mln_fog(float4 color, float4 position) {
    return mln_fog_at(color, rcp(position.w), position.xy);
}

float mln_globe_ndotl(float3 globe_normal) {
    float n_len = length(globe_normal);
    float globe = n_len > 1e-6
        ? max(dot(globe_normal / n_len, paintParams.light_globe_dir.xyz), 0.0)
        : paintParams.light_ambient.w;
    return lerp(paintParams.light_ambient.w, globe, paintParams.light_globe_dir.w);
}

float4 mln_light(float4 color, float ndotl, float lighting_mix) {
    if (lighting_mix <= 0.0) {
        return color;
    }
    float3 lit = min((float3)1.0, paintParams.light_ambient.rgb + paintParams.light_direct.rgb * saturate(ndotl));
    float3 factor = lerp((float3)1.0, lit, lighting_mix);
    return float4(color.rgb * factor, color.a);
}
"
);
