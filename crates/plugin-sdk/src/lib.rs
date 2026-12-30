//! Safe, host-agnostic Rust Plugin SDK for MapLibre Native (`mln-rs`).
//!
//! This crate has zero dependencies on `mln_engine`, `mln_style`, `mln_gfx`,
//! or `mln_c`. A plugin crate written against `mln_plugin` registers directly
//! into `mln_engine::RegistryBuilder` (native and Wasm) or over the C Plugin
//! ABI via `mln_plugin_c`.

#![forbid(unsafe_code)]
#![warn(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
#![cfg_attr(not(test), warn(clippy::unreachable, clippy::print_stdout, clippy::print_stderr))]

#[doc(hidden)]
pub mod backend;
pub mod error;
pub mod expression;
pub mod extension;
pub mod layer;
pub mod program;
pub mod projection;
pub mod shaders;
pub mod source;
pub mod sprite;
pub use sprite::{PreparedSprite, SpriteInstance, SpritePlugin, SpriteRenderCx, SpriteRequest};
pub mod transform;
pub mod types;

pub use error::{Error, Result, Status};

/// Embeds a generated Vulkan SPIR-V pack for in-tree plugins, or `None` while
/// `tools/spirv` is generating the packs before they exist on disk.
#[macro_export]
#[doc(hidden)]
macro_rules! include_spirv {
    ($path:literal) => {{
        #[cfg(not(mln_generate_spirv))]
        const BYTES: &[u8] = include_bytes!($path);
        #[cfg(mln_generate_spirv)]
        const BYTES: &[u8] = &[];
        $crate::program::vulkan_pack(BYTES)
    }};
}
pub use expression::{
    ExprArg, ExprCamera, ExprCapabilities, ExprEvalCx, ExprOverloadDesc, ExprParams, ExprType, ExprValue,
    ExpressionPlugin,
};
pub use extension::{CompiledExpr, ExprCompileCx, MemberPlace, PluginRegistrar, StyleMember, StyleView};
pub use layer::{
    AfterGpu, AfterGpuRef, Composite, DecodedImage, DrawGroup, Draws, EvaluateCx, EvaluatedLayer, Evaluation, Frame,
    FrameQueryCx, FrameShadow, GroundHeights, Hit, HitCx, HitInfo, Host, ImageAlpha, IndexBuffer, LayerBlend,
    LayerDesc, LayerInstance, LayerPlugin, LayoutResource, LendParameters, LoadedFeatureInfo, LoadedResource, Mesh,
    MeshDesc, PaintAttributes, PaintMap, PrepareCx, PropertyDefault, PropertyDesc, PropertyScope, RasterTileInfo,
    ResourceBuilder, ResourceDecodeCx, ResourceId, ResourceUse, Resources, Target, Texture, Tile, TileBuildCx, TileCx,
    TileGeometry, TileGeometryBuilder, UpdateCx, VertexAttribute, VertexBinding, VertexBuffer, View, WeakResource,
};
pub use program::{
    AttributeDesc, AttributeFormat, BlockDesc, BlockMember, BlockMemberType, BufferBinding, BufferDesc, BufferKind,
    GlslEsAttributePrecision, GlslEsMemberPrecision, GlslEsSource, GlslPrecision, HlslSource, MAX_TEXTURES, MslSource,
    Program, ProgramDesc, ProjectionUniforms, ShaderStages, TextureDesc, TextureRead, TextureSlot, Variants,
    WgslSource,
};
pub use projection::{
    CrsBounds, CrsPoint, DistanceMetric, MEAN_EARTH_RADIUS_M, ProjectionDesc, ProjectionPlugin, TileMatrixSet,
};
pub use source::{
    GeometrySourceOptions, RasterDemSourceOptions, SourceKindOptions, SourcePlugin, SourceTypeOptions, TileCancelInfo,
    TileFetchInfo, TileRequest, TileResponse,
};
pub use transform::{
    EmptyAux, FeatureTransform, FeatureTransformBuilder, FeatureTransformCx, TransformAux, TransformFeatureInfo,
    TransformPlan,
};
pub use types::{
    Alignment, AmbientLight, CanonicalTileId, CollisionItem, CollisionShape, CollisionShapeKind, Color, ColorMode,
    CullFaceMode, CullFaceSide, CullFaceWinding, D3d12Encoder, D3d12Pass, DepthMode, DrawMode, DrawOptions, DrawRange,
    DrawTileId, FeatureId, FeatureType, FrameInfo, GpuEnd, GroundFrame, IndexStreamId, LatLng, LatLngBounds,
    LayerInput, LendAt, LendEncoder, LendFrame, LendPass, LendStage, LightAnchor, LightInfo, MapMode, MetalEncoder,
    MetalPass, OpenGlEncoder, OpenGlPass, OverlapMode, PlacementItemState, PlacementParams, PointI16, ProjectedPoint,
    ProjectionUbo, ProjectionVariant, RasterEncoding, RenderBackend, RenderPass, RenderPasses, SamplerState,
    ScreenPoint, ShadowFrameReceiver, ShadowParams, ShadowTileReceiver, SharedTargetInfo, StyleImageInfo, SubLayer,
    TILE_EXTENT, TerrainMode, TextureChannelType, TextureFilter, TextureFormat, TextureWrap, TileChanges, TileId,
    TileMatrix, TileNecessity, TileOrder, TileScheme, TileTimes, TileTransform, Vec2, VertexStreamId, ViewInfo,
    VulkanContextDescriptor, VulkanEncoder, VulkanPass, WebGpuEncoder,
};
