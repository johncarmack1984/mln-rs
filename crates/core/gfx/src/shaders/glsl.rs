//! GLSL helpers shared by OpenGL and Vulkan. The backend supplies
//! the precision and binding macros and, for programs with a projection,
//! `MLN_PROJECTION` and per-field `MLN_PROJECTION_<member>` macros.

/// Paint attribute decoding and projection into clip space.
pub const VERTEX: &str = r"
// Unpack a pair of values that have been packed into a single float.
// The packed values are assumed to be 8-bit unsigned integers, and are
// packed like so:
// packedValue = floor(input[0]) * 256 + input[1],
vec2 unpack_float(const float packedValue) {
    int packedIntValue = int(packedValue);
    int v0 = packedIntValue / 256;
    return vec2(v0, packedIntValue - v0 * 256);
}

// To minimize the number of attributes needed, we encode a 4-component
// color into a pair of floats (i.e. a vec2) as follows:
// [ floor(color.r * 255) * 256 + color.g * 255,
//   floor(color.b * 255) * 256 + color.a * 255 ]
vec4 decode_color(const vec2 encodedColor) {
    return vec4(
        unpack_float(encodedColor[0]) / 255.0,
        unpack_float(encodedColor[1]) / 255.0
    );
}

// Unpack a pair of paint values and interpolate between them.
float unpack_mix_float(const vec2 packedValue, const float t) {
    return mix(packedValue[0], packedValue[1], t);
}

// Unpack a pair of paint values and interpolate between them.
vec4 unpack_mix_color(const vec4 packedColors, const float t) {
    vec4 minColor = decode_color(vec2(packedColors[0], packedColors[1]));
    vec4 maxColor = decode_color(vec2(packedColors[2], packedColors[3]));
    return mix(minColor, maxColor, t);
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
vec2 globeSinVersin(float a) {
    float a2 = a * a;
    float sin_a = a * (1.0 - a2 / 6.0 * (1.0 - a2 / 20.0));
    // 1 - cos(a)
    float versin_a = a2 * 0.5 * (1.0 - a2 / 12.0 * (1.0 - a2 / 30.0));
    if (abs(a) >= 0.1) {
        float half_sin = sin(a * 0.5);
        sin_a = sin(a);
        versin_a = 2.0 * half_sin * half_sin;
    }
    return vec2(sin_a, versin_a);
}

// The sine and versine of the angle whose half has the tangent `t`, which are rational in `t`: exact to float32 at any
// angle, where the trigonometric builtins may err by a few pixels across a magnified tile.
vec2 globeHalfTangentSinVersin(float t) {
    return vec2(2.0 * t, 2.0 * t * t) / (1.0 + t * t);
}

// The change in the sine and cosine of an angle whose sine and cosine are `sc` when it turns by the angle whose sine and
// versine are `turn`.
vec2 globeTurn(vec2 sc, vec2 turn) {
    return vec2(sc.y * turn.x - sc.x * turn.y, -sc.x * turn.x - sc.y * turn.y);
}

#ifdef MLN_PROJECTION

// Tile position (0..EXTENT) to a point on the unit sphere, as its offset from the tile's anchor. The offset is built from
// the position's distance from the anchor alone, so float32 rounds it to its own size, a tile's, not the sphere's. The
// pole sentinels in rawPos map to the poles.
vec3 projectToSphere(vec2 translatedPos, vec2 rawPos) {
    vec2 d = translatedPos - GLOBE_ANCHOR;
    vec4 anchor = MLN_PROJECTION_anchor_angles;
    float d_lng = d.x * MLN_PROJECTION_tile_mercator_coords.z * (2.0 * GLOBE_PI);
    // The latitude is 2 atan(e^m) - pi/2 of the Mercator exponent m = pi - 2 pi y; the tangent of half its change from
    // the anchor's is rational in e^(m - m_anchor) - 1.
    float e = globeExpm1(d.y * MLN_PROJECTION_tile_mercator_coords.w * (-2.0 * GLOBE_PI));
    float half_d_lat_tan = anchor.w * e / (2.0 + (1.0 + anchor.z) * e);
    vec2 lng = globeTurn(anchor.xy, globeSinVersin(d_lng));
    vec2 lat = globeTurn(anchor.zw, globeHalfTangentSinVersin(half_d_lat_tan));
    float cos_lat = anchor.w + lat.y;
    vec3 offset = vec3(lng.x * cos_lat + anchor.x * lat.y, lat.x, lng.y * cos_lat + anchor.y * lat.y);
    if (rawPos.y < GLOBE_POLE_NORTH_Y) {
        offset = vec3(0.0, 1.0, 0.0) - MLN_PROJECTION_anchor.xyz;
    }
    if (rawPos.y > GLOBE_POLE_SOUTH_Y) {
        offset = vec3(0.0, -1.0, 0.0) - MLN_PROJECTION_anchor.xyz;
    }
    return offset;
}

// The point `angles` (radians right and up) from a point on the unit sphere, both as offsets from the tile's anchor.
vec3 globeRotateVector(vec3 offset, vec2 angles) {
    vec3 vec = MLN_PROJECTION_anchor.xyz + offset;
    vec3 axisRight = vec3(vec.z, 0.0, -vec.x);
    vec3 axisUp = cross(axisRight, vec);
    axisRight = normalize(axisRight);
    axisUp = normalize(axisUp);
    vec3 v = axisRight * globeTan(angles.x) + axisUp * globeTan(angles.y);
    // normalize(vec + v) - vec for a unit vec, without the cancellation.
    float v2 = dot(v, v);
    float len = sqrt(1.0 + v2);
    return offset + (v - vec * (v2 / (len + 1.0))) / len;
}

// cos(latitude) at a tile Y, from the same exp() form as projectToSphere.
float circumferenceRatioAtTileY(float tileY) {
    float mercator_pos_y = MLN_PROJECTION_tile_mercator_coords.y + MLN_PROJECTION_tile_mercator_coords.w * tileY;
    float t = exp(GLOBE_PI - (mercator_pos_y * GLOBE_PI * 2.0));
    return (2.0 * t) / (t * t + 1.0);
}

float projectLineThickness(float tileY) {
    float thickness = 1.0 / circumferenceRatioAtTileY(tileY);
    if (MLN_PROJECTION_projection_transition < 0.999) {
        return mix(1.0, thickness, MLN_PROJECTION_projection_transition);
    }
    return thickness;
}

// Signed distance to the horizon plane, positive on the visible side.
float globeClipDistance(vec3 offset) {
    return dot(offset, MLN_PROJECTION_clipping_plane.xyz) + MLN_PROJECTION_anchor.w;
}

// A point on the unit sphere, offset from the tile's anchor, raised by `elevation` meters.
vec3 globeElevate(vec3 offset, float elevation) {
    return offset + (MLN_PROJECTION_anchor.xyz + offset) * (elevation / GLOBE_RADIUS);
}

// sphereOffset is projectToSphere's.
vec4 interpolateProjection(vec2 posInTile, vec3 sphereOffset, float elevation) {
    vec3 elevatedOffset = globeElevate(sphereOffset, elevation);
    vec4 globePosition = MLN_PROJECTION_matrix * vec4(elevatedOffset, 1.0);
    // W - Z must keep the plane distance's sign even for corners behind the camera.
    // Otherwise clipping a triangle that crosses the eye can discard its visible end.
    globePosition.z = globePosition.w - globeClipDistance(elevatedOffset) * abs(globePosition.w) - MLN_PROJECTION_depth_offset;

    if (MLN_PROJECTION_projection_transition > 0.999) {
        return globePosition;
    }

    vec4 flatPosition = MLN_PROJECTION_fallback_matrix * vec4(posInTile, elevation, 1.0);
    const float z_globeness_threshold = 0.2;
    vec4 result = globePosition;
    result.z = mix(0.0, globePosition.z, clamp((MLN_PROJECTION_projection_transition - z_globeness_threshold) / (1.0 - z_globeness_threshold), 0.0, 1.0));
    result.xyw = mix(flatPosition.xyw, globePosition.xyw, MLN_PROJECTION_projection_transition);
    if ((posInTile.y < GLOBE_POLE_NORTH_Y) || (posInTile.y > GLOBE_POLE_SOUTH_Y)) {
        result = globePosition;
        const float poles_hidden_anim_percentage = 0.02;
        result.z = mix(globePosition.z, 100.0, pow(max((1.0 - MLN_PROJECTION_projection_transition) / poles_hidden_anim_percentage, 0.0), 8.0));
    }
    return result;
}

// Keeps the matrix Z, for geometry that needs the depth buffer.
vec4 interpolateProjectionFor3D(vec2 posInTile, vec3 sphereOffset, float elevation) {
    vec4 globePosition = MLN_PROJECTION_matrix * vec4(globeElevate(sphereOffset, elevation), 1.0);
    if (MLN_PROJECTION_projection_transition > 0.999) {
        return globePosition;
    }
    vec4 fallbackPosition = MLN_PROJECTION_fallback_matrix * vec4(posInTile, elevation, 1.0);
    return mix(fallbackPosition, globePosition, MLN_PROJECTION_projection_transition);
}

vec4 projectTile(vec2 pos) {
    return interpolateProjection(pos, projectToSphere(pos + MLN_PROJECTION_translate, vec2(0.0, 0.0)), 0.0);
}

// The zoom 0 tile's buffer wraps around the planet onto the tile itself, so the line shaders discard the fragments
// beyond its X extent; every other tile (a mercator width below the whole world's) hands on a value inside it.
float antimeridianClipX(vec2 posInTile) {
    return MLN_PROJECTION_tile_mercator_coords.z * 8192.0 >= 1.0 ? posInTile.x : 0.0;
}

// The variant for geometry that can carry pole vertices; rawPos is the untranslated position.
vec4 projectTile(vec2 pos, vec2 rawPos) {
    return interpolateProjection(pos, projectToSphere(pos + MLN_PROJECTION_translate, rawPos), 0.0);
}

vec4 projectTileWithElevation(vec2 pos, float elevation) {
    return interpolateProjection(pos, projectToSphere(pos + MLN_PROJECTION_translate, vec2(0.0, 0.0)), elevation);
}

vec4 projectTileFor3D(vec2 pos, float elevation) {
    return interpolateProjectionFor3D(pos, projectToSphere(pos + MLN_PROJECTION_translate, pos), elevation);
}

highp vec3 globeSurfaceNormal(highp vec2 pos, highp vec2 rawPos) {
    return MLN_PROJECTION_anchor.xyz + projectToSphere(pos + MLN_PROJECTION_translate, rawPos);
}

vec4 applyLayerDepth(vec4 position) {
    return position;
}

#endif

#else

#ifdef MLN_PROJECTION

// On non-globe projections, `depth_offset` carries a 2D read-only layer's
// depth in (0, 1) when the draw uses a fixed [0, 1] viewport instead of a
// per-layer depth range. A negative value flattens clip Z to 0 for a
// depth-writing layer with its own viewport range. Zero keeps the matrix Z.
vec4 applyLayerDepth(vec4 position) {
#ifdef CLIP_LAYER_DEPTH
    if (MLN_PROJECTION_depth_offset > 0.0) {
#ifdef MLN_GL
        position.z = (MLN_PROJECTION_depth_offset * 2.0 - 1.0) * position.w;
#else
        position.z = MLN_PROJECTION_depth_offset * position.w;
#endif
    } else if (MLN_PROJECTION_depth_offset < 0.0) {
        position.z = 0.0;
    }
#endif
    return position;
}

vec4 projectTile(vec2 pos) {
    return applyLayerDepth(MLN_PROJECTION_matrix * vec4(pos, 0.0, 1.0));
}

// Pole vertices only exist on the globe; put them behind the near plane so their triangles are clipped.
vec4 projectTile(vec2 pos, vec2 rawPos) {
    vec4 result = applyLayerDepth(MLN_PROJECTION_matrix * vec4(pos, 0.0, 1.0));
    if (rawPos.y < GLOBE_POLE_NORTH_Y || rawPos.y > GLOBE_POLE_SOUTH_Y) {
        result.z = -10000000.0;
    }
    return result;
}

vec4 projectTileWithElevation(vec2 pos, float elevation) {
    return MLN_PROJECTION_matrix * vec4(pos, elevation, 1.0);
}

vec4 projectTileFor3D(vec2 pos, float elevation) {
    return MLN_PROJECTION_matrix * vec4(pos, elevation, 1.0);
}

#endif

float projectLineThickness(float tileY) {
    return 1.0;
}

#endif
";

/// Atlas coordinates and clipping at the antimeridian.
pub const FRAGMENT: &str = r"
// The atlas texture coordinate of an image's origin plus an offset from it,
// both normalized by a power-of-two atlas size. Snapping the offset to 2^-24
// makes the sum exact, so the sampled position, and the pixels, don't depend
// on where the image sits in the atlas. Adding an unsnapped offset rounds it
// to a precision that depends on the origin.
highp vec2 atlas_pos(const highp vec2 origin, const highp vec2 offset) {
    return origin + roundEven(offset * 16777216.0) / 16777216.0;
}

#ifdef PROJECTION_GLOBE
// The line fragments beyond the zoom 0 tile's X extent; see antimeridianClipX in the vertex prelude.
bool clippedAtAntimeridian(highp float tileX) {
    return tileX < 0.0 || tileX >= 8192.0;
}
#endif
";

/// Mix a premultiplied color with the sky fog in linear light, preserving
/// coverage. Perspective depth is affine in the fragment's reciprocal clip w.
pub const FOG: &str = r"
highp vec4 mln_fog(highp vec4 color, highp float inv_w) {
    highp float near = paintParams.fog_depth_range.x;
    highp float far = paintParams.fog_depth_range.y;
    if (paintParams.fog_ground_blend >= 1.0 || far <= near || color.a == 0.0) {
        return color;
    }
    highp float depth = min(far / (far - near) * (1.0 - near * inv_w), 1.0);
    if (depth <= paintParams.fog_ground_blend) {
        return color;
    }
    highp float horizon_blend = paintParams.fog_horizon_blend;
    highp float horizon = smoothstep(0.0, 1.0, (depth - horizon_blend) / max(1.0 - horizon_blend, 1e-6));
    highp vec4 tint = mix(paintParams.fog_color, paintParams.fog_horizon_color, horizon);
    highp vec4 sky = paintParams.fog_sky_gradient;
    if (sky.w > 0.0 && inv_w <= sky.w) {
#ifdef MLN_GL
        highp vec2 pixel = vec2(gl_FragCoord.x, paintParams.world_size.y - gl_FragCoord.y);
#else
        highp vec2 pixel = gl_FragCoord.xy;
#endif
        highp vec2 delta = (pixel - paintParams.world_size * 0.5) / paintParams.pixel_ratio;
        highp float above = dot(delta, sky.xy) - sky.z;
        if (above > 0.0) {
            // Match the sky pass's premultiplied sRGB ramp, then fog in linear light.
            highp float weight = max(1.0 - above, 0.0);
            highp vec3 encoded = pow(tint.rgb / max(tint.a, 1e-6), vec3(1.0 / 2.2));
            highp vec4 ramp = mix(paintParams.fog_sky_color, vec4(encoded * tint.a, tint.a), weight * weight);
            tint = vec4(pow(ramp.rgb / max(ramp.a, 1e-6), vec3(2.2)) * ramp.a, ramp.a);
        }
    }
    highp float along = (depth - paintParams.fog_ground_blend) / (1.0 - paintParams.fog_ground_blend);
    highp float strength = along * along;
    highp vec3 surface = pow(max(color.rgb / color.a, vec3(0.0)), vec3(2.2));
    highp vec3 mixed = surface * (1.0 - strength * tint.a) + tint.rgb * strength;
    return vec4(pow(mixed, vec3(1.0 / 2.2)) * color.a, color.a);
}

highp float mln_globe_ndotl(highp vec3 globe_normal) {
    highp float n_len = length(globe_normal);
    highp float globe = n_len > 1e-6
        ? max(dot(globe_normal / n_len, paintParams.light_globe_dir.xyz), 0.0)
        : paintParams.light_ambient.w;
    return mix(paintParams.light_ambient.w, globe, paintParams.light_globe_dir.w);
}

highp vec4 mln_light(highp vec4 color, highp float ndotl, highp float lighting_mix) {
    if (lighting_mix <= 0.0) {
        return color;
    }
    highp vec3 lit = min(vec3(1.0), paintParams.light_ambient.rgb + paintParams.light_direct.rgb * clamp(ndotl, 0.0, 1.0));
    highp vec3 factor = mix(vec3(1.0), lit, lighting_mix);
    return vec4(color.rgb * factor, color.a);
}
";
