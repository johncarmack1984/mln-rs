pub(crate) const IMAGE_PROCESS: mln_plugin::HlslSource<'static> = mln_plugin::HlslSource {
    shared: r"
struct Varyings {
    float4 position : SV_Position;
};
",
    vertex: r"
Varyings main(VertexInput input) {
    Varyings output = (Varyings)0;
    output.position = float4(float2(input.a_pos) * 2.0 - 1.0, 0.0, 1.0);
    return output;
}
",
    fragment: r"
static const float PROCESS_Y_SIGN = 1.0;

float process_vec4_at(float4 v, int c) {
    if (c == 0) return v.x;
    if (c == 1) return v.y;
    if (c == 2) return v.z;
    return v.w;
}

float process_weight(int i) {
    return process_vec4_at(process.weights[i / 4], i % 4);
}

float process_ramp_at(int i) {
    return process_vec4_at(process.ramp_at[i / 4], i % 4);
}

float4 process_sample(float2 uv) {
    return image_texture.SampleLevel(image_sampler, uv, 0.0);
}

// A premultiplied color's straight RGB, white where it covers nothing.
float3 process_unpremultiplied(float4 c) {
    if (c.a <= 0.0) {
        return (float3)1.0;
    }
    return clamp(c.rgb / c.a, (float3)0.0, (float3)1.0);
}

// `c`'s color at coverage `a`.
float4 process_with_coverage(float4 c, float a) {
    float coverage = clamp(a, 0.0, 1.0);
    return float4(process_unpremultiplied(c) * coverage, coverage);
}

float4 process_blur(float2 uv) {
    float2 step_uv = process.step.xy;
    float4 sum = process_sample(uv) * process_weight(0);
    int taps = int(process.kernel_info.y);
    for (int i = 0; i < taps; i++) {
        float offset = process_weight(1 + 2 * i);
        float w = process_weight(2 + 2 * i);
        sum += (process_sample(uv + step_uv * offset) + process_sample(uv - step_uv * offset)) * w;
    }
    int mode = int(process.kernel_info.z);
    if (mode == 1) {
        float4 o = original_texture.SampleLevel(original_sampler, uv, 0.0);
        float4 s = clamp(o + (o - sum) * process.kernel_info.w, (float4)0.0, (float4)1.0);
        return float4(min(s.rgb, s.a), s.a);
    }
    if (mode == 2) {
        float4 o = original_texture.SampleLevel(original_sampler, uv, 0.0);
        return process_with_coverage(o, o.a - sum.a);
    }
    return sum;
}

float4 process_convolve(float2 uv) {
    int side = int(process.kernel_info.y);
    int half_side = side / 2;
    float2 step_uv = float2(process.step.x, process.step.y * PROCESS_Y_SIGN);
    float4 sum = (float4)0.0;
    for (int y = 0; y < side; y++) {
        for (int x = 0; x < side; x++) {
            float2 delta = float2(float(x - half_side), float(y - half_side)) * step_uv;
            sum += process_sample(uv + delta) * process_weight(y * side + x);
        }
    }
    float4 s = clamp(sum, (float4)0.0, (float4)1.0);
    return float4(min(s.rgb, s.a), s.a);
}

float4 process_morph(float2 uv) {
    int reach = int(process.kernel_info.y);
    bool erode = process.kernel_info.z > 0.5;
    float2 axis = process.step.xy;
    float4 c = process_sample(uv);
    for (int i = 1; i <= reach; i++) {
        float2 delta = axis * float(i);
        float4 a = process_sample(uv + delta);
        float4 b = process_sample(uv - delta);
        float4 m = erode ? min(a, b) : max(a, b);
        c = erode ? min(c, m) : max(c, m);
    }
    return c;
}

float process_bands(float x, float width, float fw) {
    float w = max(fw, 0.0001);
    float lo = x - w * 0.5;
    float hi = x + w * 0.5;
    float below_hi = floor(hi) * width + min(frac(hi), width);
    float below_lo = floor(lo) * width + min(frac(lo), width);
    return clamp((below_hi - below_lo) / w, 0.0, 1.0);
}

float4 process_ramp(float t) {
    int stops = int(process.pass_info.w);
    float4 c = process.ramp_colors[0];
    for (int i = 1; i < stops; i++) {
        float a = process_ramp_at(i - 1);
        float b = process_ramp_at(i);
        float f = clamp((t - a) / max(b - a, 0.00001), 0.0, 1.0);
        if (t > a) {
            c = lerp(process.ramp_colors[i - 1], process.ramp_colors[i], f);
        }
    }
    return c;
}

// `c` put together with `o` as the combine's `mode` says.
float4 process_combine(float4 c, float4 o, int mode) {
    if (mode == 0) {
        return c * o.a;
    } else if (mode == 1) {
        return c * (1.0 - o.a);
    } else if (mode == 2) {
        return max(c, o);
    } else if (mode == 3) {
        return min(c, o);
    } else if (mode == 4) {
        return o + c * (1.0 - o.a);
    }
    return c + o * (1.0 - c.a);
}

// A hash of an integer lattice point, repeating every 256 points.
float process_lattice_hash(float2 p) {
    float2 wrapped = p - floor(p * (1.0 / 256.0)) * 256.0;
    uint2 q = uint2(wrapped) & (uint2)255u;
    uint h = q.x * 374761393u + q.y * 668265263u;
    h = (h ^ (h >> 13u)) * 1274126177u;
    h = h ^ (h >> 16u);
    return float(h & 65535u) / 65535.0;
}

float process_corner(float2 i, float2 f, float2 o) {
    float angle = process_lattice_hash(i + o) * 6.2831853;
    return dot(float2(cos(angle), sin(angle)), f - o);
}

// Gradient noise in roughly [-1, 1].
float process_gradient_noise(float2 p) {
    float2 i = floor(p);
    float2 f = p - i;
    float2 u = f * f * (3.0 - 2.0 * f);
    float bottom = lerp(process_corner(i, f, float2(0.0, 0.0)), process_corner(i, f, float2(1.0, 0.0)), u.x);
    float top = lerp(process_corner(i, f, float2(0.0, 1.0)), process_corner(i, f, float2(1.0, 1.0)), u.x);
    return lerp(bottom, top, u.y) * 1.4142135;
}

float4 main(Varyings input) : SV_Target {
    float2 uv = input.position.xy * process.pass_info.xy;
    float2 screen_uv = uv;
    float2 centred = (screen_uv - (float2)0.5) * (2.0 * process.view_info.xy);

    float4 c;
    int kernel_kind = int(process.kernel_info.x);
    if (kernel_kind == 1) {
        c = process_blur(uv);
    } else if (kernel_kind == 2) {
        c = process_convolve(uv);
    } else if (kernel_kind == 3) {
        c = process_morph(uv);
    } else if (kernel_kind == 4) {
        c = process_sample(uv + float2(process.step.z, process.step.w * PROCESS_Y_SIGN));
    } else {
        c = process_sample(uv);
    }

    float3 ndc = float3(screen_uv.x * 2.0 - 1.0, 1.0 - screen_uv.y * 2.0, 1.0);
    float3 wh = float3(
        dot(process.unproject[0].xyz, ndc),
        dot(process.unproject[1].xyz, ndc),
        dot(process.unproject[2].xyz, ndc)
    );
    bool world_valid = wh.z > 0.000001;
    float2 world = wh.xy / max(wh.z, 0.000001);

    int count = int(process.pass_info.z);
    for (int i = 0; i < count; i++) {
        int at = 3 * i;
        float4 a = process.ops[at];
        float4 b = process.ops[at + 1];
        float4 d = process.ops[at + 2];
        int kind = int(a.x);
        if (kind == 1) {
            float edge = max(fwidth(c.a) * 0.5, process.view_info.z);
            float alpha = (c.a <= 0.0 && a.y > 0.0) ? 0.0 : smoothstep(a.y - edge, a.y + edge, c.a);
            c = process_with_coverage(c, alpha);
        } else if (kind == 2) {
            c = process_with_coverage(c, 1.0 - c.a);
        } else if (kind == 3) {
            c = b * c.a;
        } else if (kind == 4) {
            c *= a.y;
        } else if (kind == 5) {
            float3 rgb = process_unpremultiplied(c);
            float lum = dot(rgb, float3(0.2126, 0.7152, 0.0722));
            c = lum * c.a;
        } else if (kind == 6) {
            c = process_ramp(c.a);
        } else if (kind == 7) {
            float x = c.a * a.y;
            float covered = process_bands(x, a.z, fwidth(x));
            c = process_with_coverage(c, (c.a > 0.0 && a.y > 0.0) ? covered : 0.0);
        } else if (kind == 8) {
            float2 p = centred - d.xy;
            float linear_val = dot(p, b.xy) + 0.5;
            float radial_val = length(p) * b.z;
            c = process_with_coverage(c, a.y > 0.5 ? radial_val : linear_val);
        } else if (kind == 9) {
            float4 o = other_texture.SampleLevel(other_sampler, uv, 0.0);
            c = process_combine(c, o, int(a.y));
        } else if (kind == 10) {
            float2 p = world * a.w;
            float footprint = max(length(ddx(p)), length(ddy(p)));
            float weight = world_valid ? (1.0 - smoothstep(0.5, 1.0, footprint)) : 0.0;
            if (weight > 0.0) {
                float coarse = process_gradient_noise(p + b.xy);
                float fine = process_gradient_noise(p * 2.0 + b.zw);
                c = process_with_coverage(c, c.a + a.y * weight * lerp(coarse, fine, a.z));
            }
        } else if (kind == 11) {
            float2 p = world * a.w;
            float footprint = max(length(ddx(p)), length(ddy(p)));
            float weight = world_valid ? (1.0 - smoothstep(0.5, 1.0, footprint)) : 0.0;
            if (weight > 0.0) {
                float coarse = process_gradient_noise(p + b.xy) + process_gradient_noise(p + d.xy);
                float fine = process_gradient_noise(p * 2.0 + b.zw) + process_gradient_noise(p * 2.0 + d.zw);
                c = process_with_coverage(c, c.a + a.y * weight * lerp(coarse, fine, a.z) * 0.70710678);
            }
        } else if (kind == 12) {
            bool is_viewport = a.z > 0.5;
            float2 p = (is_viewport ? (screen_uv * (2.0 * process.view_info.xy)) : world) * a.w;
            float footprint = max(length(ddx(p)), length(ddy(p)));
            bool valid = is_viewport || world_valid;
            float weight = valid ? (1.0 - smoothstep(0.5, 1.0, footprint)) : 0.0;
            if (weight > 0.0) {
                float n = process_gradient_noise(p + b.xy);
                if (b.z > 0.5) {
                    n = (n + process_gradient_noise(p + d.xy)) * 0.70710678;
                }
                c = process_with_coverage(c, c.a + a.y * weight * n);
            }
        }
    }
    return c;
}
",
};
