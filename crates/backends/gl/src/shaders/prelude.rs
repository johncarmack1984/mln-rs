//! Precision and binding declarations before the shared GLSL helpers.

pub(crate) const VERTEX: &str = mln_gfx::minify_glsl_es!(
    r"#ifdef GL_ES
precision highp float;
#else

#if !defined(lowp)
#define lowp
#endif

#if !defined(mediump)
#define mediump
#endif

#if !defined(highp)
#define highp
#endif

#endif

#define MLN_GL
#define MLN_LOC(n)
#define MLN_SAMPLE_SHADOW(s, p) textureLod(s, p, 0.0)

const float PI = 3.141592653589793;
"
);

pub(crate) const FRAGMENT: &str = mln_gfx::minify_glsl_es!(
    r"#ifdef GL_ES
#ifdef HIGHP_FRAGMENT
precision highp float;
#else
precision mediump float;
#endif
#else

#if !defined(lowp)
#define lowp
#endif

#if !defined(mediump)
#define mediump
#endif

#if !defined(highp)
#define highp
#endif

#endif

#define MLN_GL
#define MLN_LOC(n)
#define MLN_SAMPLE_SHADOW(s, p) textureLod(s, p, 0.0)

const float PI = 3.141592653589793;

out highp vec4 fragColor;
"
);
