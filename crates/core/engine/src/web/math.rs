//! Browser Wasm `libm` symbol overrides.
//!
//! On `wasm32-unknown-unknown`, `compiler_builtins` links a pure-Rust `libm`
//! with weak linkage. Overriding the transcendental symbols with browser
//! `Math.*` calls (via `js_sys::Math`) and providing compact pure-Wasm
//! implementations of `round`/`roundf` and `fmod`/`fmodf` avoids bundling
//! `compiler_builtins`' transcendental code and lookup tables in browser
//! builds.
//!
//! Because `#[unsafe(no_mangle)]` symbols are exported from Wasm `cdylib`s and
//! therefore rooted against dead-code elimination, only the subset needed by
//! standalone helper modules is defined unconditionally; map-only overrides
//! are gated behind `feature = "web-exports"`.

#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
#[expect(unsafe_code, reason = "overrides weak compiler_builtins libm symbols on wasm32-unknown-unknown")]
mod symbols {
    use js_sys::Math;

    use super::{fmod_f64, round_f32, round_f64};

    #[inline]
    fn pow_f64(x: f64, y: f64) -> f64 {
        // IEEE 754 / C99 specifies pow(1, NaN) == pow(1, +-Inf) == pow(-1, +-Inf) == 1,
        // whereas ECMAScript Math.pow returns NaN for those cases.
        if x == 1.0 || (x == -1.0 && y.is_infinite()) {
            return 1.0;
        }
        Math::pow(x, y)
    }

    macro_rules! unary_f32 {
        ($($name:ident => $js:ident),* $(,)?) => {
            $(
                #[unsafe(no_mangle)]
                extern "C" fn $name(x: f32) -> f32 {
                    Math::$js(f64::from(x)) as f32
                }
            )*
        };
    }

    // Core subset shared with standalone Wasm helper modules.
    unary_f32!(
        sinf => sin,
        cosf => cos,
        tanf => tan,
        atanf => atan,
    );

    #[unsafe(no_mangle)]
    extern "C" fn atan2f(y: f32, x: f32) -> f32 {
        Math::atan2(f64::from(y), f64::from(x)) as f32
    }

    #[unsafe(no_mangle)]
    extern "C" fn powf(x: f32, y: f32) -> f32 {
        pow_f64(f64::from(x), f64::from(y)) as f32
    }

    #[unsafe(no_mangle)]
    extern "C" fn hypotf(x: f32, y: f32) -> f32 {
        Math::hypot(f64::from(x), f64::from(y)) as f32
    }

    #[unsafe(no_mangle)]
    extern "C" fn round(x: f64) -> f64 {
        round_f64(x)
    }

    #[unsafe(no_mangle)]
    extern "C" fn roundf(x: f32) -> f32 {
        round_f32(x)
    }

    #[unsafe(no_mangle)]
    extern "C" fn fmodf(x: f32, y: f32) -> f32 {
        // Exact IEEE 754 f32 remainder is always representable in f32 without
        // rounding, so computing in f64 and narrowing is bit-identical to fmodf.
        fmod_f64(f64::from(x), f64::from(y)) as f32
    }

    // Additional overrides used by full map builds.
    #[cfg(feature = "web-exports")]
    mod map_symbols {
        use js_sys::Math;

        use super::{fmod_f64, pow_f64};

        macro_rules! unary_f64 {
            ($($name:ident),* $(,)?) => {
                $(
                    #[unsafe(no_mangle)]
                    extern "C" fn $name(x: f64) -> f64 {
                        Math::$name(x)
                    }
                )*
            };
        }

        unary_f64!(
            sin, cos, tan, asin, acos, atan, sinh, cosh, tanh, asinh, acosh, exp, expm1, log, log1p, log2, log10, cbrt,
        );

        unary_f32!(
            expf => exp,
            acosf => acos,
            logf => log,
            log2f => log2,
        );

        #[unsafe(no_mangle)]
        extern "C" fn atan2(y: f64, x: f64) -> f64 {
            Math::atan2(y, x)
        }

        #[unsafe(no_mangle)]
        extern "C" fn hypot(x: f64, y: f64) -> f64 {
            Math::hypot(x, y)
        }

        #[unsafe(no_mangle)]
        extern "C" fn exp2(x: f64) -> f64 {
            Math::pow(2.0, x)
        }

        #[unsafe(no_mangle)]
        extern "C" fn exp2f(x: f32) -> f32 {
            Math::pow(2.0, f64::from(x)) as f32
        }

        #[unsafe(no_mangle)]
        extern "C" fn pow(x: f64, y: f64) -> f64 {
            pow_f64(x, y)
        }

        #[unsafe(no_mangle)]
        extern "C" fn fmod(x: f64, y: f64) -> f64 {
            fmod_f64(x, y)
        }
    }
}

/// Exact IEEE 754 round-half-away-from-zero using native `abs`/`trunc`/`copysign`.
#[cfg_attr(
    not(any(test, all(target_arch = "wasm32", target_os = "unknown"))),
    expect(dead_code, reason = "only used on wasm32-unknown-unknown and unit tests")
)]
fn round_f64(x: f64) -> f64 {
    const INTEGRAL_THRESHOLD: f64 = (1u64 << 52) as f64;
    let a = x.abs();
    if a < INTEGRAL_THRESHOLD {
        let t = a.trunc();
        let r = if a - t >= 0.5 { t + 1.0 } else { t };
        r.copysign(x)
    } else {
        x
    }
}

#[cfg_attr(
    not(any(test, all(target_arch = "wasm32", target_os = "unknown"))),
    expect(dead_code, reason = "only used on wasm32-unknown-unknown and unit tests")
)]
fn round_f32(x: f32) -> f32 {
    const INTEGRAL_THRESHOLD: f32 = (1u32 << 23) as f32;
    let a = x.abs();
    if a < INTEGRAL_THRESHOLD {
        let t = a.trunc();
        let r = if a - t >= 0.5 { t + 1.0 } else { t };
        r.copysign(x)
    } else {
        x
    }
}

/// Exact IEEE 754 binary64 floating-point remainder (`fmod`).
#[cfg_attr(
    not(any(test, all(target_arch = "wasm32", target_os = "unknown"))),
    expect(dead_code, reason = "only used on wasm32-unknown-unknown and unit tests")
)]
fn fmod_f64(x: f64, y: f64) -> f64 {
    const SIGN: u64 = 1 << 63;
    const EXP_MASK: u64 = 0x7ff0_0000_0000_0000;
    const FRAC_MASK: u64 = 0x000f_ffff_ffff_ffff;
    const IMPLICIT_BIT: u64 = 1 << 52;

    let sx = x.to_bits() & SIGN;
    let ux = x.to_bits() & !SIGN;
    let uy = y.to_bits() & !SIGN;

    if uy == 0 || ux >= EXP_MASK || uy > EXP_MASK {
        return f64::NAN;
    }
    if ux <= uy {
        return if ux == uy { f64::from_bits(sx) } else { x };
    }

    let split = |u: u64| -> (i32, u64) {
        let e = (u >> 52) as i32;
        if e == 0 {
            let lz = u.leading_zeros() as i32 - 11;
            (1 - lz, u << lz)
        } else {
            (e, (u & FRAC_MASK) | IMPLICIT_BIT)
        }
    };
    let (mut ex, mut mx) = split(ux);
    let (ey, my) = split(uy);

    while ex > ey {
        if mx >= my {
            mx -= my;
            if mx == 0 {
                return f64::from_bits(sx);
            }
        }
        mx <<= 1;
        ex -= 1;
    }
    if mx >= my {
        mx -= my;
        if mx == 0 {
            return f64::from_bits(sx);
        }
    }

    let shift = mx.leading_zeros() as i32 - 11;
    mx <<= shift;
    ex -= shift;

    if ex > 0 {
        f64::from_bits(sx | ((ex as u64) << 52) | (mx & FRAC_MASK))
    } else {
        f64::from_bits(sx | (mx >> (1 - ex)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_same_f64(actual: f64, expected: f64, label: &str) {
        if expected.is_nan() {
            assert!(actual.is_nan(), "{label}: expected NaN, got {actual}");
        } else {
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "{label}: actual={actual:?} ({:#x}) != expected={expected:?} ({:#x})",
                actual.to_bits(),
                expected.to_bits()
            );
        }
    }

    fn assert_same_f32(actual: f32, expected: f32, label: &str) {
        if expected.is_nan() {
            assert!(actual.is_nan(), "{label}: expected NaN, got {actual}");
        } else {
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "{label}: actual={actual:?} ({:#x}) != expected={expected:?} ({:#x})",
                actual.to_bits(),
                expected.to_bits()
            );
        }
    }

    #[test]
    fn round_matches_std_on_boundary_values() {
        let f64_cases = [
            0.0,
            -0.0,
            0.25,
            -0.25,
            f64::from_bits(0x3fdf_ffff_ffff_ffff), // 0.5 - 2^-54
            -f64::from_bits(0x3fdf_ffff_ffff_ffff),
            0.5,
            -0.5,
            f64::from_bits(0x3fe0_0000_0000_0001), // 0.5 + 2^-53
            1.5,
            -1.5,
            2.5,
            -2.5,
            4_503_599_627_370_495.5, // 2^52 - 0.5
            -4_503_599_627_370_495.5,
            4_503_599_627_370_496.0, // 2^52
            4_503_599_627_370_497.0, // 2^52 + 1 (odd integer)
            -4_503_599_627_370_497.0,
            1e20,
            -1e20,
            f64::MIN_POSITIVE,
            f64::from_bits(1),
            f64::MAX,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ];
        for x in f64_cases {
            assert_same_f64(round_f64(x), x.round(), &format!("round_f64({x:?})"));
        }

        let f32_cases = [
            0.0_f32,
            -0.0,
            0.25,
            -0.25,
            f32::from_bits(0x3eff_ffff), // 0.5 - 2^-25
            -f32::from_bits(0x3eff_ffff),
            0.5,
            -0.5,
            1.5,
            -1.5,
            8_388_607.5, // 2^23 - 0.5
            -8_388_607.5,
            8_388_608.0, // 2^23
            8_388_609.0, // 2^23 + 1
            f32::MIN_POSITIVE,
            f32::from_bits(1),
            f32::MAX,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
        ];
        for x in f32_cases {
            assert_same_f32(round_f32(x), x.round(), &format!("round_f32({x:?})"));
        }
    }

    #[test]
    fn fmod_matches_std_across_special_and_subnormal_values() {
        let f64_vals = [
            0.0,
            -0.0,
            f64::from_bits(1),                     // smallest subnormal
            f64::from_bits(0x000f_ffff_ffff_ffff), // largest subnormal
            f64::MIN_POSITIVE,
            0.1,
            0.3,
            1.0,
            -1.0,
            3.5,
            -3.5,
            360.0,
            -725.25,
            1e15,
            1e100,
            f64::MAX,
            -f64::MAX,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ];
        for &x in &f64_vals {
            for &y in &f64_vals {
                assert_same_f64(fmod_f64(x, y), x % y, &format!("fmod_f64({x:?}, {y:?})"));
            }
        }

        let f32_vals = [
            0.0_f32,
            -0.0,
            f32::from_bits(1),
            f32::from_bits(0x007f_ffff),
            f32::MIN_POSITIVE,
            0.1,
            0.3,
            1.0,
            -1.0,
            3.5,
            -3.5,
            360.0,
            1e20,
            f32::MAX,
            -f32::MAX,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
        ];
        for &x in &f32_vals {
            for &y in &f32_vals {
                let actual = fmod_f64(f64::from(x), f64::from(y)) as f32;
                assert_same_f32(actual, x % y, &format!("fmodf({x:?}, {y:?})"));
            }
        }
    }
}
