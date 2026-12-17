//! Shaders for both layers. Star positions are uniform in longitude and
//! sine of latitude. A separate random draw thins that population by the band
//! profile and density image, keeping the stars in place as the profile changes.
//!
//! Each disc fills a screen-aligned square. For antialiasing, measure a pixel
//! along the linear U axis. Coarse and fine derivatives of the distance from
//! the center can disagree across a 2×2 group of fragments on a small star.

pub(crate) struct Sources {
    pub wgsl_vertex: &'static str,
    pub wgsl_fragment: &'static str,
    #[cfg(windows)]
    pub hlsl: mln_plugin::HlslSource<'static>,
    pub glsl_vertex: &'static str,
    pub glsl_fragment: &'static str,
    pub msl: &'static str,
}

pub(crate) const BACKDROP: Sources = Sources {
    #[cfg(windows)]
    hlsl: mln_plugin::HlslSource {
        shared: include_str!("backdrop.shared.hlsl"),
        vertex: include_str!("backdrop.vert.hlsl"),
        fragment: include_str!("backdrop.frag.hlsl"),
    },
    wgsl_vertex: include_str!("backdrop.vert.wgsl"),
    wgsl_fragment: include_str!("backdrop.frag.wgsl"),
    glsl_vertex: include_str!("backdrop.vert.glsl"),
    glsl_fragment: include_str!("backdrop.frag.glsl"),
    msl: include_str!("backdrop.metal"),
};

pub(crate) const STARS: Sources = Sources {
    #[cfg(windows)]
    hlsl: mln_plugin::HlslSource {
        shared: include_str!("stars.shared.hlsl"),
        vertex: include_str!("stars.vert.hlsl"),
        fragment: include_str!("stars.frag.hlsl"),
    },
    wgsl_vertex: include_str!("stars.vert.wgsl"),
    wgsl_fragment: include_str!("stars.frag.wgsl"),
    glsl_vertex: include_str!("stars.vert.glsl"),
    glsl_fragment: include_str!("stars.frag.glsl"),
    msl: include_str!("stars.metal"),
};
