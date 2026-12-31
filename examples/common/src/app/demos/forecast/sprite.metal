struct FragmentStage {
    float4 position [[position, invariant]];
    float2 uv;
};

FragmentStage vertex vertexMain(VertexStage in [[stage_in]] MLN_VERTEX_BINDINGS) {
    float2 corner = float2(in.corner);
    float2 uv = float2(corner.x * 0.5 + 0.5, 0.5 - corner.y * 0.5);
    return { float4(corner, 0.0, 1.0), uv };
}

constant float FORECAST_TAU = 6.2831853;
constant float FORECAST_AA = 0.025;

constant uint F_SUN = 1u;
constant uint F_MOON = 2u;
constant uint F_BACK = 4u;
constant uint F_BACK_CLOUD = 8u;
constant uint F_CLOUD = 16u;
constant uint F_DARK = 32u;
constant uint F_RAIN = 64u;
constant uint F_DRIZZLE = 128u;
constant uint F_SNOW = 256u;
constant uint F_HAIL = 512u;
constant uint F_BOLT = 1024u;
constant uint F_FOG = 2048u;
constant uint F_OCEAN = 4096u;

static float4 forecast_over(float4 bg, float3 rgb, float a) {
    float4 fg = float4(rgb * a, a);
    return fg + bg * (1.0 - a);
}

static float forecast_cov(float d) {
    return 1.0 - smoothstep(-FORECAST_AA, FORECAST_AA, d);
}

static float forecast_sd_seg(float2 p, float2 a, float2 b) {
    float2 pa = p - a;
    float2 ba = b - a;
    float h = clamp(dot(pa, ba) / dot(ba, ba), 0.0, 1.0);
    return length(pa - ba * h);
}

static float forecast_sd_cloud(float2 p) {
    float d1 = length(p - float2(-0.26, 0.06)) - 0.21;
    float d2 = length(p - float2(-0.04, -0.07)) - 0.27;
    float d3 = length(p - float2(0.24, 0.02)) - 0.22;
    float2 q = abs(p - float2(0.0, 0.13)) - float2(0.26, 0.13);
    float d4 = length(max(q, float2(0.0))) + min(max(q.x, q.y), 0.0);
    return min(min(d1, d2), min(d3, d4));
}

static float4 forecast_layer_sun(float4 bg, float2 p, float t, float r) {
    float d = length(p);
    float ang = (d > 1e-5 ? atan2(p.y, p.x) : 0.0) + t * 0.55;
    float s = 0.5 + 0.5 * cos(ang * 8.0);
    float s2 = s * s;
    float rays = s2 * s2
        * (1.0 - smoothstep(r * 1.12, r * 1.95, d))
        * smoothstep(r * 0.92, r * 1.18, d);
    float4 c = forecast_over(bg, float3(1.0, 0.80, 0.22), rays * 0.85);
    float3 core = mix(float3(1.0, 0.90, 0.34), float3(0.99, 0.60, 0.12), clamp(d / r, 0.0, 1.0));
    return forecast_over(c, core, forecast_cov(d - r));
}

static float4 forecast_layer_moon(float4 bg, float2 p, float t, float r) {
    float d = max(length(p) - r, -(length(p - float2(r * 0.44, -r * 0.20)) - r * 0.84));
    float3 shade = mix(float3(1.0, 0.95, 0.76), float3(0.90, 0.78, 0.46), clamp((p.x + r) / (2.0 * r), 0.0, 1.0));
    float4 c = forecast_over(bg, shade, forecast_cov(d));
    float2 sp = p - float2(r * 0.85, -r * 0.62);
    float tw = 0.6 + 0.4 * sin(t * 2.6);
    return forecast_over(c, float3(1.0, 0.98, 0.86), forecast_cov(length(sp) - 0.055 * tw) * tw);
}

static float4 forecast_layer_cloud(float4 bg, float2 p, bool dark) {
    float d = forecast_sd_cloud(p);
    float3 top = dark ? float3(0.54, 0.60, 0.68) : float3(0.97, 0.98, 1.00);
    float3 bot = dark ? float3(0.34, 0.39, 0.47) : float3(0.76, 0.82, 0.90);
    float3 rim = dark ? float3(0.24, 0.28, 0.35) : float3(0.56, 0.64, 0.74);
    float3 shade = mix(top, bot, clamp((p.y + 0.28) / 0.54, 0.0, 1.0));
    float4 c = forecast_over(bg, rim, forecast_cov(d - 0.025) * 0.55);
    return forecast_over(c, shade, forecast_cov(d));
}

static float4 forecast_layer_precip(float4 bg, float2 p, float t, uint flags) {
    float4 c = bg;
    if ((flags & (F_RAIN | F_DRIZZLE)) != 0u) {
        bool light = (flags & F_DRIZZLE) != 0u;
        int n = light ? 2 : 3;
        for (int i = 0; i < 3; i++) {
            if (i >= n) { break; }
            float fi = float(i);
            float cyc = fract(t * (light ? 1.05 : 1.45) + fi * 0.37);
            float2 a = float2((fi - 0.5 * float(n - 1)) * 0.30, 0.24 + cyc * 0.48);
            float d = forecast_sd_seg(p, a, a + float2(-0.07, 0.17));
            float fade = smoothstep(0.0, 0.16, cyc) * (1.0 - smoothstep(0.78, 1.0, cyc));
            c = forecast_over(c, float3(0.30, 0.68, 0.98), forecast_cov(d - (light ? 0.026 : 0.036)) * fade);
        }
    }
    if ((flags & (F_SNOW | F_HAIL)) != 0u) {
        bool hail = (flags & F_HAIL) != 0u;
        for (int i = 0; i < 3; i++) {
            float fi = float(i);
            float cyc = fract(t * (hail ? 1.55 : 0.75) + fi * 0.33 + 0.15);
            float sway = hail ? 0.0 : sin(t * 2.2 + fi * 2.1) * 0.06;
            float2 ctr = float2((fi - 1.0) * 0.28 + sway, 0.26 + cyc * 0.52);
            float fade = smoothstep(0.0, 0.16, cyc) * (1.0 - smoothstep(0.78, 1.0, cyc));
            float3 col = hail ? float3(0.76, 0.88, 0.98) : float3(0.90, 0.96, 1.00);
            c = forecast_over(c, col, forecast_cov(length(p - ctr) - (hail ? 0.055 : 0.062)) * fade);
        }
    }
    return c;
}

static float forecast_wave_band(float2 uv, float y0, float amp, float phase) {
    float curve = y0 + sin(uv.x * FORECAST_TAU + phase) * amp
        + sin(uv.x * FORECAST_TAU * 2.0 - phase * 0.7) * (amp * 0.28);
    float dy = fract(uv.y - curve + 0.5) - 0.5;
    float k = dy / 0.042;
    float crest = exp(-(k * k));
    float sheen = 0.55 + 0.45 * sin(uv.x * FORECAST_TAU + phase * 1.3 + y0 * FORECAST_TAU);
    return crest * sheen;
}

static float4 forecast_shade_ocean(float2 uv, float t) {
    float phase = t * 0.9;
    float body = 0.5 + 0.5 * sin(uv.y * FORECAST_TAU * 2.0 + sin(uv.x * FORECAST_TAU + phase * 0.6) * 0.55);
    float c1 = forecast_wave_band(uv, 0.22, 0.045, phase);
    float c2 = forecast_wave_band(float2(fract(uv.x + 0.5), uv.y), 0.72, 0.040, phase * 1.15 + 1.8);
    float crest = clamp(c1 + c2 * 0.85, 0.0, 1.0);
    float3 col = mix(float3(0.055, 0.105, 0.165), float3(0.085, 0.155, 0.235), body);
    col = mix(col, float3(0.20, 0.38, 0.54), crest * 0.55);
    return float4(col, 1.0);
}

half4 fragment fragmentMain(FragmentStage in [[stage_in]] MLN_FRAGMENT_BINDINGS) {
    float t = props.time;
    uint flags = props.flags;
    if ((flags & F_OCEAN) != 0u) {
        return half4(forecast_shade_ocean(in.uv, t));
    }
    if (flags == 0u) {
        return half4(0.0);
    }
    float2 p = in.uv * 2.0 - 1.0;
    float drift = sin(t * 1.1) * 0.04;
    bool has_cloud = (flags & (F_CLOUD | F_DARK)) != 0u;
    float4 c = float4(0.0);
    if ((flags & F_SUN) != 0u) {
        float2 off = (flags & F_BACK) != 0u ? float2(0.24, -0.22) : float2(0.0);
        c = forecast_layer_sun(c, p - off, t, (flags & F_BACK) != 0u ? 0.28 : 0.38);
    }
    if ((flags & F_MOON) != 0u) {
        float2 off = (flags & F_BACK) != 0u ? float2(0.24, -0.22) : float2(0.0);
        c = forecast_layer_moon(c, p - off, t, (flags & F_BACK) != 0u ? 0.30 : 0.42);
    }
    if ((flags & F_BACK_CLOUD) != 0u) {
        c = forecast_layer_cloud(c, (p - float2(0.18 - drift, -0.18)) * 1.25, (flags & F_DARK) != 0u);
    }
    if ((flags & F_BOLT) != 0u) {
        float flash = 0.65 + 0.35 * sin(t * 5.2);
        float b1 = forecast_sd_seg(p, float2(0.05, 0.14), float2(-0.10, 0.44));
        float b2 = forecast_sd_seg(p, float2(-0.10, 0.44), float2(0.06, 0.44));
        float b3 = forecast_sd_seg(p, float2(0.06, 0.44), float2(-0.08, 0.78));
        c = forecast_over(c, float3(1.0, 0.88, 0.24), forecast_cov(min(min(b1, b2), b3) - 0.055) * flash);
    }
    c = forecast_layer_precip(c, p, t, flags);
    if (has_cloud) {
        float cy = (flags & (F_RAIN | F_DRIZZLE | F_SNOW | F_HAIL | F_BOLT | F_FOG)) != 0u ? -0.06 : 0.06;
        c = forecast_layer_cloud(c, p - float2(drift, cy), (flags & F_DARK) != 0u);
    }
    if ((flags & F_FOG) != 0u) {
        for (int i = 0; i < 3; i++) {
            float fi = float(i);
            float y = 0.32 + fi * 0.17;
            float dx = sin(t * 0.9 + fi * 1.4) * 0.09;
            float d = forecast_sd_seg(p, float2(-0.46 + dx, y), float2(0.46 + dx, y)) - 0.042;
            c = forecast_over(c, float3(0.84, 0.89, 0.94), forecast_cov(d) * 0.75);
        }
    }
    return half4(c);
}
