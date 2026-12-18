// Procedural animated weather sheet: 18 icons (cells 0..17) plus a seamlessly
// tileable ocean wave pattern (cell 18) on a 5x4 grid of 128x128 cells.
// Translated at build time by `examples/common/build.rs` for every backend.

const TAU: f32 = 6.2831853;
const AA: f32 = 0.025;

// Composable layer bits for each WMO weather icon.
const F_SUN: u32 = 1u;
const F_MOON: u32 = 2u;
const F_BACK: u32 = 4u;
const F_BACK_CLOUD: u32 = 8u;
const F_CLOUD: u32 = 16u;
const F_DARK: u32 = 32u;
const F_RAIN: u32 = 64u;
const F_DRIZZLE: u32 = 128u;
const F_SNOW: u32 = 256u;
const F_HAIL: u32 = 512u;
const F_BOLT: u32 = 1024u;
const F_FOG: u32 = 2048u;

fn icon_flags(idx: u32) -> u32 {
    switch idx {
        case 0u: { return F_SUN; }
        case 1u: { return F_MOON; }
        case 2u: { return F_SUN | F_BACK | F_CLOUD; }
        case 3u: { return F_MOON | F_BACK | F_CLOUD; }
        case 4u: { return F_BACK_CLOUD | F_CLOUD; }
        case 5u: { return F_BACK_CLOUD | F_DARK; }
        case 6u: { return F_CLOUD | F_FOG; }
        case 7u: { return F_CLOUD | F_DRIZZLE; }
        case 8u: { return F_CLOUD | F_RAIN; }
        case 9u: { return F_CLOUD | F_RAIN | F_SNOW; }
        case 10u: { return F_CLOUD | F_SNOW; }
        case 11u: { return F_DARK | F_BOLT; }
        case 12u: { return F_DARK | F_RAIN | F_BOLT; }
        case 13u: { return F_DARK | F_HAIL; }
        case 14u: { return F_SUN | F_BACK | F_CLOUD | F_RAIN; }
        case 15u: { return F_MOON | F_BACK | F_CLOUD | F_RAIN; }
        case 16u: { return F_SUN | F_BACK | F_CLOUD | F_SNOW; }
        case 17u: { return F_MOON | F_BACK | F_CLOUD | F_SNOW; }
        default: { return 0u; }
    }
}

fn over(bg: vec4<f32>, rgb: vec3<f32>, a: f32) -> vec4<f32> {
    let fg = vec4<f32>(rgb * a, a);
    return fg + bg * (1.0 - a);
}

fn cov(d: f32) -> f32 {
    return 1.0 - smoothstep(-AA, AA, d);
}

fn sd_seg(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>) -> f32 {
    let pa = p - a;
    let ba = b - a;
    let h = clamp(dot(pa, ba) / dot(ba, ba), 0.0, 1.0);
    return length(pa - ba * h);
}

fn sd_cloud(p: vec2<f32>) -> f32 {
    let d1 = length(p - vec2<f32>(-0.26, 0.06)) - 0.21;
    let d2 = length(p - vec2<f32>(-0.04, -0.07)) - 0.27;
    let d3 = length(p - vec2<f32>(0.24, 0.02)) - 0.22;
    let q = abs(p - vec2<f32>(0.0, 0.13)) - vec2<f32>(0.26, 0.13);
    let d4 = length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0);
    return min(min(d1, d2), min(d3, d4));
}

fn layer_sun(bg: vec4<f32>, p: vec2<f32>, t: f32, r: f32) -> vec4<f32> {
    let d = length(p);
    let ang = atan2(p.y, p.x) + t * 0.55;
    let rays = pow(0.5 + 0.5 * cos(ang * 8.0), 4.0)
        * smoothstep(r * 1.95, r * 1.12, d)
        * smoothstep(r * 0.92, r * 1.18, d);
    var c = over(bg, vec3<f32>(1.0, 0.80, 0.22), rays * 0.85);
    let core = mix(vec3<f32>(1.0, 0.90, 0.34), vec3<f32>(0.99, 0.60, 0.12), clamp(d / r, 0.0, 1.0));
    return over(c, core, cov(d - r));
}

fn layer_moon(bg: vec4<f32>, p: vec2<f32>, t: f32, r: f32) -> vec4<f32> {
    let d = max(length(p) - r, -(length(p - vec2<f32>(r * 0.44, -r * 0.20)) - r * 0.84));
    let shade = mix(vec3<f32>(1.0, 0.95, 0.76), vec3<f32>(0.90, 0.78, 0.46), clamp((p.x + r) / (2.0 * r), 0.0, 1.0));
    var c = over(bg, shade, cov(d));
    let sp = p - vec2<f32>(r * 0.85, -r * 0.62);
    let tw = 0.6 + 0.4 * sin(t * 2.6);
    return over(c, vec3<f32>(1.0, 0.98, 0.86), cov(length(sp) - 0.055 * tw) * tw);
}

fn layer_cloud(bg: vec4<f32>, p: vec2<f32>, dark: bool) -> vec4<f32> {
    let d = sd_cloud(p);
    let top = select(vec3<f32>(0.97, 0.98, 1.00), vec3<f32>(0.54, 0.60, 0.68), dark);
    let bot = select(vec3<f32>(0.76, 0.82, 0.90), vec3<f32>(0.34, 0.39, 0.47), dark);
    let rim = select(vec3<f32>(0.56, 0.64, 0.74), vec3<f32>(0.24, 0.28, 0.35), dark);
    let shade = mix(top, bot, clamp((p.y + 0.28) / 0.54, 0.0, 1.0));
    var c = over(bg, rim, cov(d - 0.025) * 0.55);
    return over(c, shade, cov(d));
}

fn layer_precip(bg: vec4<f32>, p: vec2<f32>, t: f32, flags: u32) -> vec4<f32> {
    var c = bg;
    if ((flags & (F_RAIN | F_DRIZZLE)) != 0u) {
        let light = (flags & F_DRIZZLE) != 0u;
        let n = select(3, 2, light);
        for (var i: i32 = 0; i < n; i = i + 1) {
            let fi = f32(i);
            let cyc = fract(t * select(1.45, 1.05, light) + fi * 0.37);
            let a = vec2<f32>((fi - 0.5 * f32(n - 1)) * 0.30, 0.24 + cyc * 0.48);
            let d = sd_seg(p, a, a + vec2<f32>(-0.07, 0.17));
            let fade = smoothstep(0.0, 0.16, cyc) * smoothstep(1.0, 0.78, cyc);
            c = over(c, vec3<f32>(0.30, 0.68, 0.98), cov(d - select(0.036, 0.026, light)) * fade);
        }
    }
    if ((flags & (F_SNOW | F_HAIL)) != 0u) {
        let hail = (flags & F_HAIL) != 0u;
        for (var i: i32 = 0; i < 3; i = i + 1) {
            let fi = f32(i);
            let cyc = fract(t * select(0.75, 1.55, hail) + fi * 0.33 + 0.15);
            let sway = select(sin(t * 2.2 + fi * 2.1) * 0.06, 0.0, hail);
            let ctr = vec2<f32>((fi - 1.0) * 0.28 + sway, 0.26 + cyc * 0.52);
            let fade = smoothstep(0.0, 0.16, cyc) * smoothstep(1.0, 0.78, cyc);
            let col = select(vec3<f32>(0.90, 0.96, 1.00), vec3<f32>(0.76, 0.88, 0.98), hail);
            c = over(c, col, cov(length(p - ctr) - select(0.062, 0.055, hail)) * fade);
        }
    }
    return c;
}

fn wave_band(uv: vec2<f32>, y0: f32, amp: f32, phase: f32) -> f32 {
    let curve = y0 + sin(uv.x * TAU + phase) * amp + sin(uv.x * TAU * 2.0 - phase * 0.7) * (amp * 0.28);
    let dy = fract(uv.y - curve + 0.5) - 0.5;
    let crest = exp(-pow(dy / 0.042, 2.0));
    let sheen = 0.55 + 0.45 * sin(uv.x * TAU + phase * 1.3 + y0 * TAU);
    return crest * sheen;
}

fn shade_ocean(uv: vec2<f32>, t: f32) -> vec4<f32> {
    let phase = t * 0.9;
    let body = 0.5 + 0.5 * sin(uv.y * TAU * 2.0 + sin(uv.x * TAU + phase * 0.6) * 0.55);
    let c1 = wave_band(uv, 0.22, 0.045, phase);
    let c2 = wave_band(vec2<f32>(fract(uv.x + 0.5), uv.y), 0.72, 0.040, phase * 1.15 + 1.8);
    let crest = clamp(c1 + c2 * 0.85, 0.0, 1.0);
    var col = mix(vec3<f32>(0.055, 0.105, 0.165), vec3<f32>(0.085, 0.155, 0.235), body);
    col = mix(col, vec3<f32>(0.20, 0.38, 0.54), crest * 0.55);
    return vec4<f32>(col, 1.0);
}

fn shade_sheet(px: vec2<f32>, t: f32) -> vec4<f32> {
    let col = u32(px.x / 128.0);
    let row = u32(px.y / 128.0);
    let idx = row * 5u + col;
    let uv = fract(px / 128.0);
    if (idx == 18u) {
        return shade_ocean(uv, t);
    }
    let flags = icon_flags(idx);
    if (flags == 0u) {
        return vec4<f32>(0.0);
    }
    let p = uv * 2.0 - 1.0;
    let drift = sin(t * 1.1) * 0.04;
    let has_cloud = (flags & (F_CLOUD | F_DARK)) != 0u;
    var c = vec4<f32>(0.0);
    if ((flags & F_SUN) != 0u) {
        let off = select(vec2<f32>(0.0), vec2<f32>(0.24, -0.22), (flags & F_BACK) != 0u);
        c = layer_sun(c, p - off, t, select(0.38, 0.28, (flags & F_BACK) != 0u));
    }
    if ((flags & F_MOON) != 0u) {
        let off = select(vec2<f32>(0.0), vec2<f32>(0.24, -0.22), (flags & F_BACK) != 0u);
        c = layer_moon(c, p - off, t, select(0.42, 0.30, (flags & F_BACK) != 0u));
    }
    if ((flags & F_BACK_CLOUD) != 0u) {
        c = layer_cloud(c, (p - vec2<f32>(0.18 - drift, -0.18)) * 1.25, (flags & F_DARK) != 0u);
    }
    if ((flags & F_BOLT) != 0u) {
        let flash = 0.65 + 0.35 * sin(t * 5.2);
        let b1 = sd_seg(p, vec2<f32>(0.05, 0.14), vec2<f32>(-0.10, 0.44));
        let b2 = sd_seg(p, vec2<f32>(-0.10, 0.44), vec2<f32>(0.06, 0.44));
        let b3 = sd_seg(p, vec2<f32>(0.06, 0.44), vec2<f32>(-0.08, 0.78));
        c = over(c, vec3<f32>(1.0, 0.88, 0.24), cov(min(min(b1, b2), b3) - 0.055) * flash);
    }
    c = layer_precip(c, p, t, flags);
    if (has_cloud) {
        let cy = select(0.06, -0.06, (flags & (F_RAIN | F_DRIZZLE | F_SNOW | F_HAIL | F_BOLT | F_FOG)) != 0u);
        c = layer_cloud(c, p - vec2<f32>(drift, cy), (flags & F_DARK) != 0u);
    }
    if ((flags & F_FOG) != 0u) {
        for (var i: i32 = 0; i < 3; i = i + 1) {
            let fi = f32(i);
            let y = 0.32 + fi * 0.17;
            let dx = sin(t * 0.9 + fi * 1.4) * 0.09;
            let d = sd_seg(p, vec2<f32>(-0.46 + dx, y), vec2<f32>(0.46 + dx, y)) - 0.042;
            c = over(c, vec3<f32>(0.84, 0.89, 0.94), cov(d) * 0.75);
        }
    }
    return c;
}
