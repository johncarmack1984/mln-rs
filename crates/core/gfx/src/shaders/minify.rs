//! Compile-time shader minification for WGSL, GLSL ES, MSL, and HLSL.
//!
//! Strips comments and redundant whitespace at compile time while keeping
//! preprocessor directives (`#ifdef`, `#ifndef`, `#if`, `#elif`, `#else`,
//! `#endif`, `#define`, `#include`, `#extension`, `#pragma`, …) on their own
//! lines and preserving token boundaries. Identifiers are left intact:
//! per-shader renaming breaks cross-shader Brotli matches across variants and
//! layers, and keeping names preserves readable GPU driver diagnostics.

/// Whether this build minifies shaders at compile time: always on in release
/// builds (`!debug_assertions`), and opt-in for debug builds via the
/// `minify-shaders` feature so shader test suites exercise the minified output
/// while local debug builds keep readable shader sources.
pub const ENABLED: bool = !cfg!(debug_assertions) || cfg!(feature = "minify-shaders");

/// Whether `b` can appear in a WGSL, GLSL, MSL, or HLSL identifier or numeric
/// token. Non-ASCII UTF-8 bytes are treated conservatively as identifier bytes
/// so Unicode WGSL identifiers (e.g. `let π = 1.0;`) keep surrounding spaces.
const fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || !b.is_ascii()
}

const fn is_horizontal_space(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\r' | b'\x0b' | b'\x0c')
}

const fn is_space(b: u8) -> bool {
    is_horizontal_space(b) || b == b'\n'
}

/// Whether dropping whitespace between `prev` and `next` outside preprocessor
/// directives could merge two tokens in WGSL, GLSL, MSL, or HLSL.
const fn needs_space(prev: u8, next: u8) -> bool {
    if is_ident_byte(prev) && is_ident_byte(next) {
        return true;
    }
    if (prev == b'.' && is_ident_byte(next)) || (is_ident_byte(prev) && next == b'.') {
        return true;
    }
    matches!(
        (prev, next),
        (b'+', b'+')
            | (b'-', b'-' | b'>')
            | (b'<', b'<')
            | (b'>', b'>')
            | (b'/' | b'*', b'/')
            | (b'/', b'*')
            | (b'&', b'&')
            | (b'|', b'|')
            | (b'#', b'#')
            | (b':', b':')
            | (b'+' | b'-' | b'*' | b'/' | b'%' | b'<' | b'>' | b'=' | b'!' | b'&' | b'|' | b'^', b'=')
    )
}

const fn minify_impl<const N: usize, const WRITE: bool>(src: &[u8], nested_block_comments: bool) -> (usize, [u8; N]) {
    let mut out = [0u8; N];
    let mut out_len = 0usize;
    let mut last = 0u8;
    let mut i = 0usize;
    let len = src.len();
    let mut at_line_start = true;
    let mut in_directive = false;
    let mut pending_space = false;

    macro_rules! push {
        ($b:expr) => {{
            let byte: u8 = $b;
            if WRITE {
                out[out_len] = byte;
            }
            out_len += 1;
        }};
    }

    while i < len {
        let b = src[i];

        // Preserve quoted string/char spans verbatim so `//` or `/*` inside
        // them cannot start a comment.
        if b == b'"' || b == b'\'' {
            let quote = b;
            at_line_start = false;
            if pending_space {
                if in_directive {
                    if last != b'#' && last != b'\n' {
                        push!(b' ');
                    }
                } else if out_len > 0 && last != b'\n' && needs_space(last, quote) {
                    push!(b' ');
                }
                pending_space = false;
            }
            push!(quote);
            last = quote;
            i += 1;
            while i < len {
                let c = src[i];
                push!(c);
                last = c;
                i += 1;
                if c == b'\\' && i < len {
                    let esc = src[i];
                    push!(esc);
                    last = esc;
                    i += 1;
                } else if c == quote {
                    break;
                }
            }
            continue;
        }

        // Line comment: skip until (but not including) '\n', honoring C-family
        // `\` continuations for GLSL/MSL/HLSL (`!nested_block_comments`).
        if b == b'/' && i + 1 < len && src[i + 1] == b'/' {
            i += 2;
            while i < len && src[i] != b'\n' {
                if !nested_block_comments && src[i] == b'\\' {
                    if i + 1 < len && src[i + 1] == b'\n' {
                        i += 2;
                        continue;
                    }
                    if i + 2 < len && src[i + 1] == b'\r' && src[i + 2] == b'\n' {
                        i += 3;
                        continue;
                    }
                }
                i += 1;
            }
            continue;
        }

        // Block comment: nested in WGSL, flat in GLSL/MSL/HLSL.
        if b == b'/' && i + 1 < len && src[i + 1] == b'*' {
            i += 2;
            let mut depth = 1usize;
            while i < len && depth > 0 {
                if nested_block_comments && src[i] == b'/' && i + 1 < len && src[i + 1] == b'*' {
                    depth += 1;
                    i += 2;
                } else if src[i] == b'*' && i + 1 < len && src[i + 1] == b'/' {
                    depth -= 1;
                    i += 2;
                } else {
                    if src[i] == b'\n' && !in_directive {
                        at_line_start = true;
                    }
                    i += 1;
                }
            }
            pending_space = true;
            continue;
        }

        if in_directive {
            // Splice backslash line continuations (`\` + LF/CRLF), matching
            // C/GLSL/MSL/HLSL preprocessor phase 2 so token spacing across
            // the continuation is preserved.
            if b == b'\\' {
                if i + 1 < len && src[i + 1] == b'\n' {
                    i += 2;
                    continue;
                }
                if i + 2 < len && src[i + 1] == b'\r' && src[i + 2] == b'\n' {
                    i += 3;
                    continue;
                }
            }
            if b == b'\n' {
                push!(b'\n');
                last = b'\n';
                in_directive = false;
                at_line_start = true;
                pending_space = false;
                i += 1;
                continue;
            }
            if is_horizontal_space(b) {
                pending_space = true;
                i += 1;
                continue;
            }
            if pending_space && last != b'#' && last != b'\n' {
                push!(b' ');
            }
            pending_space = false;
            push!(b);
            last = b;
            i += 1;
            continue;
        }

        if is_space(b) {
            if b == b'\n' {
                at_line_start = true;
            }
            pending_space = true;
            i += 1;
            continue;
        }

        if at_line_start && b == b'#' {
            if out_len > 0 && last != b'\n' {
                push!(b'\n');
            }
            push!(b'#');
            last = b'#';
            in_directive = true;
            at_line_start = false;
            pending_space = false;
            i += 1;
            continue;
        }

        at_line_start = false;
        if pending_space {
            if out_len > 0 && last != b'\n' && needs_space(last, b) {
                push!(b' ');
            }
            pending_space = false;
        }
        push!(b);
        last = b;
        i += 1;
    }

    if out_len > 0 && last != b'\n' {
        push!(b'\n');
    }

    (out_len, out)
}

/// Byte length of `source` after minification.
#[must_use]
pub const fn minified_len(source: &str, nested_block_comments: bool) -> usize {
    minify_impl::<0, false>(source.as_bytes(), nested_block_comments).0
}

/// Minified bytes of `source`, sized to [`minified_len`].
#[must_use]
pub const fn minify_bytes<const N: usize>(source: &str, nested_block_comments: bool) -> [u8; N] {
    minify_impl::<N, true>(source.as_bytes(), nested_block_comments).1
}

/// Reinterprets minified UTF-8 bytes as `&str`.
///
/// The minifier only drops or inserts ASCII bytes and skips comments bounded
/// by ASCII delimiters, so valid UTF-8 input always produces valid UTF-8 output.
#[must_use]
pub const fn from_utf8(bytes: &[u8]) -> &str {
    match core::str::from_utf8(bytes) {
        Ok(s) => s,
        Err(_) => "",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn minify(source: &str, nested: bool) -> String {
        let len = minified_len(source, nested);
        assert!(len <= 4096);
        let bytes = minify_bytes::<4096>(source, nested);
        String::from_utf8(bytes[..len].to_vec()).expect("valid utf8")
    }

    #[test]
    fn empty_and_comment_only_inputs_become_empty() {
        assert_eq!(minify("", true), "");
        assert_eq!(minify("   \n\t\n", true), "");
        assert_eq!(minify("// just a comment\n/* another */", true), "");
    }

    #[test]
    fn strips_comments_and_compacts_wgsl() {
        let src = r"
// Comment with UTF-8: — π °
fn foo(a: vec2<f32>, b: f32) -> f32 {
    /* block /* nested */ comment */
    let x = a.x + b;
    return x - -1.0;
}
";
        assert_eq!(minify(src, true), "fn foo(a:vec2<f32>,b:f32)->f32{let x=a.x+b;return x- -1.0;}\n");
    }

    #[test]
    fn preserves_preprocessor_directives_on_their_own_lines() {
        let src = r"
struct Out {
    @builtin(position) position: vec4<f32>,
#ifdef PROJECTION_GLOBE // globe only
    @location(0) normal: vec3<f32>,
#  else
    @location(0) flat_uv: vec2<f32>,
#endif
};
";
        assert_eq!(
            minify(src, true),
            "struct Out{@builtin(position)position:vec4<f32>,\n#ifdef PROJECTION_GLOBE\n@location(0)normal:vec3<f32>,\n#else\n@location(0)flat_uv:vec2<f32>,\n#endif\n};\n"
        );
    }

    #[test]
    fn splices_directive_continuations_preserving_token_boundaries() {
        // LF and CRLF continuations with space before or after the splice, plus mid-token splice.
        assert_eq!(minify("#define VALUE\\\n 42\n", false), "#define VALUE 42\n");
        assert_eq!(minify("#define VALUE\\\r\n 42\r\n", false), "#define VALUE 42\n");
        assert_eq!(minify("#define MULTI(a) \\\n    ((a) + 1)\n", false), "#define MULTI(a) ((a) + 1)\n");
        assert_eq!(minify("#define MULTI(a) \\\r\n    ((a) + 1)\r\n", false), "#define MULTI(a) ((a) + 1)\n");
        assert_eq!(minify("#define FO\\\nO 1\n", false), "#define FOO 1\n");
        assert_eq!(
            minify("#define FOO (1 + 2)\n#define BAR(x)   ((x) * 2) // double\nvoid main() {}\n", false),
            "#define FOO (1 + 2)\n#define BAR(x) ((x) * 2)\nvoid main(){}\n"
        );
    }

    #[test]
    fn preserves_token_boundaries_against_merging() {
        assert_eq!(minify("a + + b", true), "a+ +b\n");
        assert_eq!(minify("a - - b", true), "a- -b\n");
        assert_eq!(minify("a - > b", true), "a- >b\n");
        assert_eq!(minify("a < < b", true), "a< <b\n");
        assert_eq!(minify("a > > b", true), "a> >b\n");
        assert_eq!(minify("a / * b", true), "a/ *b\n");
        assert_eq!(minify("a * / b", true), "a* /b\n");
        assert_eq!(minify("a : : b", false), "a: :b\n");
        assert_eq!(minify("return .5;", true), "return .5;\n");
        assert_eq!(minify("a = -1.0;", true), "a=-1.0;\n");
        assert_eq!(minify("int/*sep*/x = 1;", false), "int x=1;\n");
    }

    #[test]
    fn preserves_non_ascii_identifiers_and_quoted_spans() {
        assert_eq!(minify("let π = 1.0;", true), "let π=1.0;\n");
        assert_eq!(
            minify("#include \"a//b/*c*/.h\"\nconst char* s = \"// not a comment /* */\";\n", false),
            "#include \"a//b/*c*/.h\"\nconst char*s=\"// not a comment /* */\";\n"
        );
    }

    #[test]
    fn glsl_block_comments_do_not_nest() {
        assert_eq!(minify("/* a /* b */ int x = 1;", false), "int x=1;\n");
    }

    #[test]
    fn continued_line_comments_do_not_expose_next_line_in_c_family_shaders() {
        assert_eq!(minify("#define SCALE 1 // disabled \\\n#define ENABLE_LIGHTING\n", false), "#define SCALE 1\n");
        assert_eq!(minify("#define SCALE 1 // disabled \\\r\n#define ENABLE_LIGHTING\r\n", false), "#define SCALE 1\n");
        // WGSL has no backslash line continuations.
        assert_eq!(minify("// trailing \\\nlet x = 1;\n", true), "let x=1;\n");
    }

    #[test]
    fn preserves_msl_syntax() {
        let msl = "#include <metal_stdlib>\nusing namespace metal;\nvertex float4 v(float2 p [[attribute(0)]]) {\n    return float4(metal::floor(p), 0.0, 1.0);\n}\n";
        assert_eq!(
            minify(msl, false),
            "#include <metal_stdlib>\nusing namespace metal;vertex float4 v(float2 p[[attribute(0)]]){return float4(metal::floor(p),0.0,1.0);}\n"
        );
    }
}
