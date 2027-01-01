//! A program's shader sources and compiled Vulkan modules. A build keeps
//! each language only with its feature. The offline compiler enables `glsl`
//! and the Vulkan renderer enables `spirv`.

use crate::shaders::block::Block;

/// A program's shaders for each backend, and the defines of the
/// variants that the text alone tells apart.
///
/// It is built from [`NONE`](Sources::NONE) with a setter for each
/// language, which keeps the text only where the language's feature is on.
/// A backend requires the source or modules for its own language.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct Sources {
    /// Shared helpers inserted after the vertex declarations and before
    /// the program text. Metal shares one library between stages.
    pub vertex_prelude: &'static VertexPrelude,
    pub wgsl: Option<&'static WgslSource>,
    pub msl: Option<&'static MslSource>,
    pub hlsl: Option<&'static HlslSource>,
    /// A Vulkan shader pack produced by `mln_glsl`.
    pub spirv: Option<&'static [u8]>,
    pub glsl: Option<&'static GlslSource>,
    pub glsl_es: Option<&'static GlslEsSource>,
    /// The defines that the text tests and a draw adds to its key
    /// ([`ShaderKey::with_define`](crate::gpu::ShaderKey::with_define)),
    /// besides those of the program's items that only some variants read
    /// ([`Variants::Defined`](crate::shaders::program::Variants::Defined)).
    pub defines: &'static [&'static str],
}

impl Sources {
    /// Whether this build compiles WGSL sources (`wgsl` feature).
    pub const WGSL_ENABLED: bool = cfg!(feature = "wgsl");
    /// Whether this build compiles MSL sources (`msl` feature).
    pub const MSL_ENABLED: bool = cfg!(feature = "msl");
    /// Whether this build compiles HLSL sources (`hlsl` feature).
    pub const HLSL_ENABLED: bool = cfg!(feature = "hlsl");
    pub const SPIRV_ENABLED: bool = cfg!(feature = "spirv");
    /// Whether this build compiles GLSL sources (`glsl` feature).
    pub const GLSL_ENABLED: bool = cfg!(feature = "glsl");
    /// Whether this build compiles GLSL ES sources (`glsl-es` feature).
    pub const GLSL_ES_ENABLED: bool = cfg!(feature = "glsl-es");

    /// No text in any language.
    pub const NONE: Sources = Sources {
        vertex_prelude: &VertexPrelude::EMPTY,
        wgsl: None,
        msl: None,
        hlsl: None,
        spirv: None,
        glsl: None,
        glsl_es: None,
        defines: &[],
    };

    /// Adds shared vertex helpers, such as a program's choice of how to
    /// fetch data from a buffer or a texture.
    #[must_use]
    pub const fn vertex_prelude(self, helpers: &'static VertexPrelude) -> Sources {
        Sources { vertex_prelude: helpers, ..self }
    }

    /// It, with `source` as its WGSL where the `wgsl` feature is on.
    #[must_use]
    pub const fn wgsl(self, source: &'static WgslSource) -> Sources {
        if cfg!(feature = "wgsl") { Sources { wgsl: Some(source), ..self } } else { self }
    }

    /// It, with `source` as its MSL where the `msl` feature is on.
    #[must_use]
    pub const fn msl(self, source: &'static MslSource) -> Sources {
        if cfg!(feature = "msl") { Sources { msl: Some(source), ..self } } else { self }
    }

    /// It, with `source` as its HLSL where the `hlsl` feature is on.
    #[must_use]
    pub const fn hlsl(self, source: &'static HlslSource) -> Sources {
        if cfg!(feature = "hlsl") { Sources { hlsl: Some(source), ..self } } else { self }
    }

    /// Attach the offline Vulkan modules on builds that use them.
    #[must_use]
    pub const fn spirv(self, bytes: &'static [u8]) -> Sources {
        if cfg!(feature = "spirv") { Sources { spirv: Some(bytes), ..self } } else { self }
    }

    /// It, with `source` as its GLSL where the `glsl` feature is on.
    #[must_use]
    pub const fn glsl(self, source: &'static GlslSource) -> Sources {
        if cfg!(feature = "glsl") { Sources { glsl: Some(source), ..self } } else { self }
    }

    /// It, with `source` as its GLSL ES where the `glsl-es` feature is on.
    #[must_use]
    pub const fn glsl_es(self, source: &'static GlslEsSource) -> Sources {
        if cfg!(feature = "glsl-es") { Sources { glsl_es: Some(source), ..self } } else { self }
    }

    /// Omits the GL ES stages for a program that pulls vertex buffers,
    /// which GL ES vertex shaders cannot read.
    #[must_use]
    pub const fn without_glsl_es(self) -> Sources {
        Sources { glsl_es: None, ..self }
    }

    /// It, with `defines` as the defines its text tests.
    #[must_use]
    pub const fn defines(self, defines: &'static [&'static str]) -> Sources {
        Sources { defines, ..self }
    }
}

/// Vertex helpers shared by programs in each enabled shader language.
#[derive(Debug)]
pub struct VertexPrelude {
    pub wgsl: &'static str,
    pub msl: &'static str,
    pub hlsl: &'static str,
    pub glsl: &'static str,
    pub glsl_es: &'static str,
}

impl VertexPrelude {
    pub const EMPTY: Self = Self::new("", "", "", "");

    /// Keeps only the languages enabled for this build, as [`Sources`] does.
    #[must_use]
    pub const fn new(wgsl: &'static str, msl: &'static str, hlsl: &'static str, glsl: &'static str) -> Self {
        Self {
            wgsl: if Sources::WGSL_ENABLED { wgsl } else { "" },
            msl: if Sources::MSL_ENABLED { msl } else { "" },
            hlsl: if Sources::HLSL_ENABLED { hlsl } else { "" },
            glsl: if Sources::GLSL_ENABLED { glsl } else { "" },
            glsl_es: if Sources::GLSL_ES_ENABLED { glsl } else { "" },
        }
    }
}

/// A program's WGSL, which `mln_webgpu` and `mln_wgpu` compile.
///
/// Each stage follows the engine's prelude, the declarations of what the
/// program reads, which the backend writes from the program, with the
/// vertex stage's input in the vertex stage, and the program's own
/// prelude, and is preprocessed with the variant's defines (`#ifdef`,
/// `#ifndef`, `#else` and `#endif`).
#[derive(Debug)]
pub struct WgslSource {
    /// Ordered sections of the vertex stage.
    pub vertex: &'static [&'static str],
    /// Ordered sections of the fragment stage.
    pub fragment: &'static [&'static str],
    /// Ordered sections that both stages read after the declarations.
    pub prelude: &'static [&'static str],
}

/// A program's MSL, which `mln_mtl` compiles: its main functions and what
/// they call.
///
/// Each main function's parameters end with a placeholder,
/// `MLN_VERTEX_BINDINGS` or `MLN_FRAGMENT_BINDINGS`, where the backend puts
/// the parameters of what its stage reads. The variant's defines are the
/// library's preprocessor macros.
#[derive(Debug)]
pub struct MslSource {
    pub vertex_main_function: &'static str,
    pub fragment_main_function: &'static str,
    /// Ordered sections of the Metal library source.
    pub source: &'static [&'static str],
    /// Whether its library compiles with fast math, Metal's default, which
    /// lets the compiler fuse and reorder floating-point operations.
    pub fast_math: bool,
}

/// A program's HLSL for D3D12. Each stage has a `main` entry point after
/// the variant's declarations, the engine's helpers and `shared`.
#[derive(Debug)]
pub struct HlslSource {
    /// The interface between the vertex and pixel stages.
    pub shared: &'static str,
    /// Ordered sections following the shared interface in each stage.
    pub vertex: &'static [&'static str],
    pub fragment: &'static [&'static str],
}

/// One section of a GLSL shader, carrying raw GLSL when `glsl` is enabled
/// (for offline Vulkan SPIR-V generation) and compile-time minified GLSL ES
/// when `glsl-es` is enabled.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GlslSection {
    #[cfg(feature = "glsl")]
    glsl: &'static str,
    #[cfg(feature = "glsl-es")]
    glsl_es: &'static str,
}

impl GlslSection {
    /// Creates a section from raw Vulkan GLSL and GLSL ES texts, retaining
    /// only the fields whose features are enabled.
    #[must_use]
    pub const fn from_parts(glsl: &'static str, glsl_es: &'static str) -> Self {
        let _ = (glsl, glsl_es);
        Self {
            #[cfg(feature = "glsl")]
            glsl,
            #[cfg(feature = "glsl-es")]
            glsl_es,
        }
    }

    /// Creates a section carrying only raw Vulkan GLSL.
    #[must_use]
    pub const fn from_glsl(glsl: &'static str) -> Self {
        Self::from_parts(glsl, "")
    }

    /// Creates a section carrying only GLSL ES text.
    #[must_use]
    pub const fn from_es(glsl_es: &'static str) -> Self {
        Self::from_parts("", glsl_es)
    }

    /// The raw Vulkan GLSL text, or `""` when the `glsl` feature is off.
    #[cfg_attr(not(feature = "glsl"), expect(clippy::unused_self, reason = "the text is left out"))]
    #[must_use]
    #[cfg_attr(
        not(feature = "glsl"),
        expect(clippy::unused_self, reason = "returns empty string when glsl feature is off")
    )]
    pub const fn glsl(self) -> &'static str {
        #[cfg(feature = "glsl")]
        {
            self.glsl
        }
        #[cfg(not(feature = "glsl"))]
        {
            ""
        }
    }

    /// The GLSL ES text, or `""` when the `glsl-es` feature is off.
    #[cfg_attr(not(feature = "glsl-es"), expect(clippy::unused_self, reason = "the text is left out"))]
    #[must_use]
    #[cfg_attr(
        not(feature = "glsl-es"),
        expect(clippy::unused_self, reason = "returns empty string when glsl-es feature is off")
    )]
    pub const fn glsl_es(self) -> &'static str {
        #[cfg(feature = "glsl-es")]
        {
            self.glsl_es
        }
        #[cfg(not(feature = "glsl-es"))]
        {
            ""
        }
    }
}

/// A program's GLSL, which `mln_glsl` composes
/// for Vulkan. Its stages read the program's buffers,
/// textures and attributes by the names of the declarations that the
/// backend writes from the program.
#[derive(Debug)]
pub struct GlslSource {
    /// Ordered sections of the vertex stage.
    pub vertex: &'static [GlslSection],
    /// Ordered sections of the fragment stage.
    pub fragment: &'static [GlslSection],
}

impl GlslSource {
    /// This GLSL as a [`GlslEsSource`] with `declarations`.
    #[must_use]
    pub const fn es(&self, declarations: &'static GlslEsDeclarations) -> GlslEsSource {
        GlslEsSource { vertex: self.vertex, fragment: self.fragment, declarations }
    }
}

/// A program's GLSL ES 3.00, which `mln_gl` composes for OpenGL ES, and as
/// GLSL 3.30 for desktop OpenGL: its stages, which read what the program's
/// GL ES declarations name, and how those declarations qualify what it reads.
#[derive(Debug)]
pub struct GlslEsSource {
    /// Ordered sections of the vertex stage.
    pub vertex: &'static [GlslSection],
    /// Ordered sections of the fragment stage.
    pub fragment: &'static [GlslSection],
    pub declarations: &'static GlslEsDeclarations,
}

/// The precisions that GL ES reads a program's values at. They are
/// MapLibre's, which keep paint values that don't need more in `lowp` or
/// `mediump` registers on phones' GPUs. Only GL ES has precision
/// qualifiers. What they don't name is `highp`, but a pad, which no shader
/// reads, is `lowp`, and a sampler has GL ES's default, `lowp`.
#[derive(Debug)]
pub struct GlslEsDeclarations {
    /// The members of the program's blocks that GL ES reads at less than
    /// `highp`, but pads, by block.
    pub members: &'static [(&'static Block, Precision, &'static [&'static str])],
    /// The attributes that GL ES reads at less than `highp`.
    pub attributes: &'static [(Precision, &'static [&'static str])],
    /// The textures that GL ES samples at `highp`, such as DEMs, whose
    /// texels encode heights in their bytes.
    pub highp_samplers: &'static [&'static str],
}

impl GlslEsDeclarations {
    /// Every value at `highp` and every sampler at GL ES's default.
    pub const DEFAULT: GlslEsDeclarations = GlslEsDeclarations { members: &[], attributes: &[], highp_samplers: &[] };
}

/// A GL ES precision qualifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Precision {
    Low,
    Medium,
    High,
}

impl Precision {
    /// Its qualifier.
    #[must_use]
    pub const fn qualifier(self) -> &'static str {
        match self {
            Precision::Low => "lowp",
            Precision::Medium => "mediump",
            Precision::High => "highp",
        }
    }
}
