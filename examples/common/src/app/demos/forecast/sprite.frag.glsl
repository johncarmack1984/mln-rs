MLN_LOC(0) in highp vec2 v_uv;

const highp float FORECAST_TAU = 6.2831853;
const highp float FORECAST_AA = 0.025;

const highp uint F_SUN = 1u;
const highp uint F_MOON = 2u;
const highp uint F_BACK = 4u;
const highp uint F_BACK_CLOUD = 8u;
const highp uint F_CLOUD = 16u;
const highp uint F_DARK = 32u;
const highp uint F_RAIN = 64u;
const highp uint F_DRIZZLE = 128u;
const highp uint F_SNOW = 256u;
const highp uint F_HAIL = 512u;
const highp uint F_BOLT = 1024u;
const highp uint F_FOG = 2048u;
const highp uint F_OCEAN = 4096u;

highp vec4 forecast_over(highp vec4 bg, highp vec3 rgb, highp float a) {
    highp vec4 fg = vec4(rgb * a, a);
    return fg + bg * (1.0 - a);
}

highp float forecast_cov(highp float d) {
    return 1.0 - smoothstep(-FORECAST_AA, FORECAST_AA, d);
}

highp float forecast_sd_seg(highp vec2 p, highp vec2 a, highp vec2 b) {
    highp vec2 pa = p - a;
    highp vec2 ba = b - a;
    highp float h = clamp(dot(pa, ba) / dot(ba, ba), 0.0, 1.0);
    return length(pa - ba * h);
}

highp float forecast_sd_cloud(highp vec2 p) {
    highp float d1 = length(p - vec2(-0.26, 0.06)) - 0.21;
    highp float d2 = length(p - vec2(-0.04, -0.07)) - 0.27;
    highp float d3 = length(p - vec2(0.24, 0.02)) - 0.22;
    highp vec2 q = abs(p - vec2(0.0, 0.13)) - vec2(0.26, 0.13);
    highp float d4 = length(max(q, vec2(0.0))) + min(max(q.x, q.y), 0.0);
    return min(min(d1, d2), min(d3, d4));
}

highp vec4 forecast_layer_sun(highp vec4 bg, highp vec2 p, highp float t, highp float r) {
    highp float d = length(p);
    highp float ang = (d > 1e-5 ? atan(p.y, p.x) : 0.0) + t * 0.55;
    highp float s = 0.5 + 0.5 * cos(ang * 8.0);
    highp float s2 = s * s;
    highp float rays = s2 * s2
        * (1.0 - smoothstep(r * 1.12, r * 1.95, d))
        * smoothstep(r * 0.92, r * 1.18, d);
    highp vec4 c = forecast_over(bg, vec3(1.0, 0.80, 0.22), rays * 0.85);
    highp vec3 core = mix(vec3(1.0, 0.90, 0.34), vec3(0.99, 0.60, 0.12), clamp(d / r, 0.0, 1.0));
    return forecast_over(c, core, forecast_cov(d - r));
}

highp vec4 forecast_layer_moon(highp vec4 bg, highp vec2 p, highp float t, highp float r) {
    highp float d = max(length(p) - r, -(length(p - vec2(r * 0.44, -r * 0.20)) - r * 0.84));
    highp vec3 shade = mix(vec3(1.0, 0.95, 0.76), vec3(0.90, 0.78, 0.46), clamp((p.x + r) / (2.0 * r), 0.0, 1.0));
    highp vec4 c = forecast_over(bg, shade, forecast_cov(d));
    highp vec2 sp = p - vec2(r * 0.85, -r * 0.62);
    highp float tw = 0.6 + 0.4 * sin(t * 2.6);
    return forecast_over(c, vec3(1.0, 0.98, 0.86), forecast_cov(length(sp) - 0.055 * tw) * tw);
}

highp vec4 forecast_layer_cloud(highp vec4 bg, highp vec2 p, bool dark) {
    highp float d = forecast_sd_cloud(p);
    highp vec3 top = dark ? vec3(0.54, 0.60, 0.68) : vec3(0.97, 0.98, 1.00);
    highp vec3 bot = dark ? vec3(0.34, 0.39, 0.47) : vec3(0.76, 0.82, 0.90);
    highp vec3 rim = dark ? vec3(0.24, 0.28, 0.35) : vec3(0.56, 0.64, 0.74);
    highp vec3 shade = mix(top, bot, clamp((p.y + 0.28) / 0.54, 0.0, 1.0));
    highp vec4 c = forecast_over(bg, rim, forecast_cov(d - 0.025) * 0.55);
    return forecast_over(c, shade, forecast_cov(d));
}

highp vec4 forecast_layer_precip(highp vec4 bg, highp vec2 p, highp float t, highp uint flags) {
    highp vec4 c = bg;
    if ((flags & (F_RAIN | F_DRIZZLE)) != 0u) {
        bool light = (flags & F_DRIZZLE) != 0u;
        int n = light ? 2 : 3;
        for (int i = 0; i < 3; i++) {
            if (i >= n) { break; }
            highp float fi = float(i);
            highp float cyc = fract(t * (light ? 1.05 : 1.45) + fi * 0.37);
            highp vec2 a = vec2((fi - 0.5 * float(n - 1)) * 0.30, 0.24 + cyc * 0.48);
            highp float d = forecast_sd_seg(p, a, a + vec2(-0.07, 0.17));
            highp float fade = smoothstep(0.0, 0.16, cyc) * (1.0 - smoothstep(0.78, 1.0, cyc));
            c = forecast_over(c, vec3(0.30, 0.68, 0.98), forecast_cov(d - (light ? 0.026 : 0.036)) * fade);
        }
    }
    if ((flags & (F_SNOW | F_HAIL)) != 0u) {
        bool hail = (flags & F_HAIL) != 0u;
        for (int i = 0; i < 3; i++) {
            highp float fi = float(i);
            highp float cyc = fract(t * (hail ? 1.55 : 0.75) + fi * 0.33 + 0.15);
            highp float sway = hail ? 0.0 : sin(t * 2.2 + fi * 2.1) * 0.06;
            highp vec2 ctr = vec2((fi - 1.0) * 0.28 + sway, 0.26 + cyc * 0.52);
            highp float fade = smoothstep(0.0, 0.16, cyc) * (1.0 - smoothstep(0.78, 1.0, cyc));
            highp vec3 col = hail ? vec3(0.76, 0.88, 0.98) : vec3(0.90, 0.96, 1.00);
            c = forecast_over(c, col, forecast_cov(length(p - ctr) - (hail ? 0.055 : 0.062)) * fade);
        }
    }
    return c;
}

highp float forecast_wave_band(highp vec2 uv, highp float y0, highp float amp, highp float phase) {
    highp float curve = y0 + sin(uv.x * FORECAST_TAU + phase) * amp
        + sin(uv.x * FORECAST_TAU * 2.0 - phase * 0.7) * (amp * 0.28);
    highp float dy = fract(uv.y - curve + 0.5) - 0.5;
    highp float k = dy / 0.042;
    highp float crest = exp(-(k * k));
    highp float sheen = 0.55 + 0.45 * sin(uv.x * FORECAST_TAU + phase * 1.3 + y0 * FORECAST_TAU);
    return crest * sheen;
}

highp vec4 forecast_shade_ocean(highp vec2 uv, highp float t) {
    highp float phase = t * 0.9;
    highp float body = 0.5 + 0.5 * sin(uv.y * FORECAST_TAU * 2.0 + sin(uv.x * FORECAST_TAU + phase * 0.6) * 0.55);
    highp float c1 = forecast_wave_band(uv, 0.22, 0.045, phase);
    highp float c2 = forecast_wave_band(vec2(fract(uv.x + 0.5), uv.y), 0.72, 0.040, phase * 1.15 + 1.8);
    highp float crest = clamp(c1 + c2 * 0.85, 0.0, 1.0);
    highp vec3 col = mix(vec3(0.055, 0.105, 0.165), vec3(0.085, 0.155, 0.235), body);
    col = mix(col, vec3(0.20, 0.38, 0.54), crest * 0.55);
    return vec4(col, 1.0);
}

void main() {
    highp float t = props.time;
    highp uint flags = props.flags;
    if ((flags & F_OCEAN) != 0u) {
        fragColor = forecast_shade_ocean(v_uv, t);
        return;
    }
    if (flags == 0u) {
        fragColor = vec4(0.0);
        return;
    }
    highp vec2 p = v_uv * 2.0 - 1.0;
    highp float drift = sin(t * 1.1) * 0.04;
    bool has_cloud = (flags & (F_CLOUD | F_DARK)) != 0u;
    highp vec4 c = vec4(0.0);
    if ((flags & F_SUN) != 0u) {
        highp vec2 off = (flags & F_BACK) != 0u ? vec2(0.24, -0.22) : vec2(0.0);
        c = forecast_layer_sun(c, p - off, t, (flags & F_BACK) != 0u ? 0.28 : 0.38);
    }
    if ((flags & F_MOON) != 0u) {
        highp vec2 off = (flags & F_BACK) != 0u ? vec2(0.24, -0.22) : vec2(0.0);
        c = forecast_layer_moon(c, p - off, t, (flags & F_BACK) != 0u ? 0.30 : 0.42);
    }
    if ((flags & F_BACK_CLOUD) != 0u) {
        c = forecast_layer_cloud(c, (p - vec2(0.18 - drift, -0.18)) * 1.25, (flags & F_DARK) != 0u);
    }
    if ((flags & F_BOLT) != 0u) {
        highp float flash = 0.65 + 0.35 * sin(t * 5.2);
        highp float b1 = forecast_sd_seg(p, vec2(0.05, 0.14), vec2(-0.10, 0.44));
        highp float b2 = forecast_sd_seg(p, vec2(-0.10, 0.44), vec2(0.06, 0.44));
        highp float b3 = forecast_sd_seg(p, vec2(0.06, 0.44), vec2(-0.08, 0.78));
        c = forecast_over(c, vec3(1.0, 0.88, 0.24), forecast_cov(min(min(b1, b2), b3) - 0.055) * flash);
    }
    c = forecast_layer_precip(c, p, t, flags);
    if (has_cloud) {
        highp float cy = (flags & (F_RAIN | F_DRIZZLE | F_SNOW | F_HAIL | F_BOLT | F_FOG)) != 0u ? -0.06 : 0.06;
        c = forecast_layer_cloud(c, p - vec2(drift, cy), (flags & F_DARK) != 0u);
    }
    if ((flags & F_FOG) != 0u) {
        for (int i = 0; i < 3; i++) {
            highp float fi = float(i);
            highp float y = 0.32 + fi * 0.17;
            highp float dx = sin(t * 0.9 + fi * 1.4) * 0.09;
            highp float d = forecast_sd_seg(p, vec2(-0.46 + dx, y), vec2(0.46 + dx, y)) - 0.042;
            c = forecast_over(c, vec3(0.84, 0.89, 0.94), forecast_cov(d) * 0.75);
        }
    }
    fragColor = c;
}
