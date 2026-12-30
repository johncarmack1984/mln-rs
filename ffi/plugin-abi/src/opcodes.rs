//! Host and guest RPC opcodes matching `maplibre_plugin_abi.h` 1:1.

/// Guest-to-host RPC opcodes (`MLN_PLUGIN_HOST_OP_*` in `maplibre_plugin_abi.h`).
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HostOp {
    // 0x0000: Registration & global
    RegisterLayer = 0x0001,
    RegisterExpression = 0x0002,
    RegisterProjection = 0x0003,
    RegisterMember = 0x0004,
    RegisterFeatureTransform = 0x0006,
    RegisterSprite = 0x0007,
    ClockNowNs = 0x0010,

    // 0x0100: Shader programs & ground-height caches
    ProgramCreate = 0x0101,
    ProgramRelease = 0x0102,
    ProgramBufferId = 0x0103,
    ProgramTextureSlot = 0x0104,
    GroundHeightsCreate = 0x0105,
    GroundHeightsRelease = 0x0106,
    GroundHeightsApply = 0x0107,

    // 0x0200: EvaluatedLayer & EvaluateCx
    EvaluatedLayerId = 0x0201,
    EvaluatedLayerPaint = 0x0202,
    EvaluatedLayerMember = 0x0203,
    EvaluateCxEvalExpr = 0x0204,

    // 0x0300: View & Frame
    ViewInfo = 0x0301,
    ViewEyeWorld = 0x0302,
    ViewWorldFromLatLng = 0x0303,
    ViewLatLngNearCenter = 0x0304,
    ViewGroundMetersPerWorldUnit = 0x0305,
    ViewWorldCopies = 0x0306,
    ViewProjectTilePoint = 0x0307,
    ViewMapAlignedScaleAt = 0x0308,
    ViewGlobeExtrudeScale = 0x0309,
    ViewTileUnitTranslation = 0x030A,
    ViewTileGroundFrame = 0x030B,
    ViewHeightMetersPerWorldUnit = 0x030C,
    FrameInfo = 0x0310,
    FrameTileProjection = 0x0311,
    FrameCameraRelativeProjection = 0x0312,
    FrameGroundHeight = 0x0313,
    FrameGroundDepthTexture = 0x0314,
    FrameCollisionShapes = 0x0315,
    FrameShadowMapTexture = 0x0317,
    FrameShadowCasterProjection = 0x0318,
    FrameShadowTileReceiver = 0x0319,

    // 0x0400: Tile & TileGeometry
    TileInfo = 0x0401,
    TileGeometryVertices = 0x0402,
    TileGeometryIndexes = 0x0403,
    TilePaintAttributes = 0x0404,
    TileRasterInfo = 0x0405,
    TileResource = 0x0406,
    TilePlacementStates = 0x0407,
    TileGeometryInfo = 0x0410,
    TileGeometryBinderInterpolationFactor = 0x0411,
    TileGeometryBinderStatisticsMaxF32 = 0x0412,

    // 0x0500: UpdateCx, PrepareCx & PaintResources
    UpdateCxInfo = 0x0501,
    UpdateCxPickTiles = 0x0502,
    UpdateCxSetElevationBounds = 0x0503,
    PrepareCxInfo = 0x0510,
    PrepareCxTileResources = 0x0511,
    PrepareCxTakeTileChanges = 0x0512,
    PrepareCxStyleImage = 0x0513,
    PrepareCxReadSharedTarget = 0x0514,
    PrepareCxSharedTargetInfo = 0x0515,
    PrepareCxRequestRepaint = 0x0516,
    PaintResource = 0x0517,
    PrepareCxStyleImageTexture = 0x0518,

    // 0x0600: TileBuildCx & TileGeometryBuilder
    TileBuildCxInfo = 0x0601,
    TileBuildCxEvalLayout = 0x0602,
    TileBuildCxEvalDrawResource = 0x0603,
    TileBuildCxEvalLayoutResource = 0x0604,
    TileBuildCxLoadFeature = 0x0605,
    TileBuildCxFeatureRing = 0x0606,
    TileBuildCxPopulateBinders = 0x0607,
    TileBuildCxIndexCurrentFeature = 0x0608,
    TileBuildCxDependOnImage = 0x0609,
    TileBuildCxGroundFrames = 0x060A,
    TileGeomBuilderAddVertices = 0x0610,
    TileGeomBuilderAddIndexes = 0x0611,
    TileGeomBuilderAddDrawRange = 0x0612,
    TileGeomBuilderSetMetadata = 0x0613,
    TileGeomBuilderSetMaxElevation = 0x0614,
    TileGeomBuilderAddCollisionItem = 0x0615,

    // 0x0700: GPU Resources & handle lifecycle
    ResourcesCreateVertices = 0x0701,
    ResourcesUpdateVertices = 0x0702,
    ResourcesCreateIndexes = 0x0703,
    ResourcesQuadIndexes = 0x0704,
    ResourcesCreateTexture = 0x0705,
    ResourcesWriteTexture = 0x0706,
    ResourcesCreateTarget = 0x0707,
    ResourcesTargetSetSize = 0x0708,
    ResourcesTargetHolds = 0x0709,
    TargetTexture = 0x070A,
    ResourcesCreateMesh = 0x070B,
    ResourcesMeshSetTexture = 0x070C,
    ResourcesMeshSetSampler = 0x070D,
    ResourcesMeshSetPaint = 0x070E,
    ResourcesMeshBindVertices = 0x070F,
    TextureClone = 0x0710,
    VertexBufferRelease = 0x0711,
    IndexBufferRelease = 0x0712,
    TextureRelease = 0x0713,
    TargetRelease = 0x0714,
    PaintAttributesRelease = 0x0715,
    MeshRelease = 0x0716,

    // 0x0800: Draws, DrawGroup & AfterGpu
    DrawsPush = 0x0801,
    DrawsSetBlock = 0x0802,
    DrawsSetComposite = 0x0803,
    DrawsLend = 0x0804,
    AfterGpuClone = 0x0810,
    AfterGpuRelease = 0x0811,
    AfterGpuPush = 0x0812,

    // 0x0900: Decoded resources
    ResourceBuilderSetLayout = 0x0901,
    ResourceBuilderAddBuffer = 0x0902,
    ResourceBuilderAddEncodedImage = 0x0903,
    LoadedResourceBuffer = 0x0911,
    LoadedResourceImage = 0x0912,
    LoadedResourceDowngrade = 0x0913,
    LoadedResourceRelease = 0x0914,
    WeakResourceIsAlive = 0x0915,
    WeakResourceRelease = 0x0916,

    // 0x0A00: Rendered-feature queries (HitCx & FrameQueryCx)
    HitCxInfo = 0x0A01,
    HitCxFeatureRing = 0x0A02,
    HitCxEvalProperty = 0x0A03,
    HitCxGroundHeight = 0x0A04,
    HitCxTranslatedQueryGeometry = 0x0A05,
    HitCxPlaneGeometry = 0x0A06,
    HitCxViewportPoint = 0x0A07,
    HitCxMapAlignedScaleAt = 0x0A08,
    HitCxPitchScaledSize = 0x0A09,
    HitCxShows = 0x0A0A,
    FrameQueryCxInfo = 0x0A10,
    FrameQueryCxGroundHeight = 0x0A11,
    FrameQueryCxGroundVisibility = 0x0A12,
    FrameQueryCxPushFeatureJson = 0x0A13,
    FrameQueryCxPushPointFeature = 0x0A14,

    // 0x0B00: Style extensions (ExprCompileCx, StyleView & FeatureTransform)
    ExprCompile = 0x0B01,
    CompiledExprRelease = 0x0B02,
    StyleViewLayers = 0x0B10,
    StyleViewRootMember = 0x0B11,
    StyleViewLayerMember = 0x0B12,
    StyleViewLayerInfos = 0x0B13,
    TransformPlanAttach = 0x0B30,
    TransformCxInfo = 0x0B40,
    TransformCxLoadFeature = 0x0B41,
    TransformCxFeatureRing = 0x0B42,
    TransformCxLoadAuxFeature = 0x0B43,
    TransformCxAuxFeatureRing = 0x0B44,
    TransformBuilderDropFeature = 0x0B50,
    TransformBuilderReplaceGeometry = 0x0B51,
}

impl HostOp {
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self as u32
    }

    #[must_use]
    pub const fn from_u32(raw: u32) -> Option<Self> {
        match raw {
            0x0001 => Some(Self::RegisterLayer),
            0x0002 => Some(Self::RegisterExpression),
            0x0003 => Some(Self::RegisterProjection),
            0x0004 => Some(Self::RegisterMember),
            0x0006 => Some(Self::RegisterFeatureTransform),
            0x0007 => Some(Self::RegisterSprite),
            0x0010 => Some(Self::ClockNowNs),

            0x0101 => Some(Self::ProgramCreate),
            0x0102 => Some(Self::ProgramRelease),
            0x0103 => Some(Self::ProgramBufferId),
            0x0104 => Some(Self::ProgramTextureSlot),
            0x0105 => Some(Self::GroundHeightsCreate),
            0x0106 => Some(Self::GroundHeightsRelease),
            0x0107 => Some(Self::GroundHeightsApply),

            0x0201 => Some(Self::EvaluatedLayerId),
            0x0202 => Some(Self::EvaluatedLayerPaint),
            0x0203 => Some(Self::EvaluatedLayerMember),
            0x0204 => Some(Self::EvaluateCxEvalExpr),

            0x0301 => Some(Self::ViewInfo),
            0x0302 => Some(Self::ViewEyeWorld),
            0x0303 => Some(Self::ViewWorldFromLatLng),
            0x0304 => Some(Self::ViewLatLngNearCenter),
            0x0305 => Some(Self::ViewGroundMetersPerWorldUnit),
            0x0306 => Some(Self::ViewWorldCopies),
            0x0307 => Some(Self::ViewProjectTilePoint),
            0x0308 => Some(Self::ViewMapAlignedScaleAt),
            0x0309 => Some(Self::ViewGlobeExtrudeScale),
            0x030A => Some(Self::ViewTileUnitTranslation),
            0x030B => Some(Self::ViewTileGroundFrame),
            0x030C => Some(Self::ViewHeightMetersPerWorldUnit),
            0x0310 => Some(Self::FrameInfo),
            0x0311 => Some(Self::FrameTileProjection),
            0x0312 => Some(Self::FrameCameraRelativeProjection),
            0x0313 => Some(Self::FrameGroundHeight),
            0x0314 => Some(Self::FrameGroundDepthTexture),
            0x0315 => Some(Self::FrameCollisionShapes),
            0x0317 => Some(Self::FrameShadowMapTexture),
            0x0318 => Some(Self::FrameShadowCasterProjection),
            0x0319 => Some(Self::FrameShadowTileReceiver),

            0x0401 => Some(Self::TileInfo),
            0x0402 => Some(Self::TileGeometryVertices),
            0x0403 => Some(Self::TileGeometryIndexes),
            0x0404 => Some(Self::TilePaintAttributes),
            0x0405 => Some(Self::TileRasterInfo),
            0x0406 => Some(Self::TileResource),
            0x0407 => Some(Self::TilePlacementStates),
            0x0410 => Some(Self::TileGeometryInfo),
            0x0411 => Some(Self::TileGeometryBinderInterpolationFactor),
            0x0412 => Some(Self::TileGeometryBinderStatisticsMaxF32),

            0x0501 => Some(Self::UpdateCxInfo),
            0x0502 => Some(Self::UpdateCxPickTiles),
            0x0503 => Some(Self::UpdateCxSetElevationBounds),
            0x0510 => Some(Self::PrepareCxInfo),
            0x0511 => Some(Self::PrepareCxTileResources),
            0x0512 => Some(Self::PrepareCxTakeTileChanges),
            0x0513 => Some(Self::PrepareCxStyleImage),
            0x0514 => Some(Self::PrepareCxReadSharedTarget),
            0x0515 => Some(Self::PrepareCxSharedTargetInfo),
            0x0516 => Some(Self::PrepareCxRequestRepaint),
            0x0517 => Some(Self::PaintResource),
            0x0518 => Some(Self::PrepareCxStyleImageTexture),

            0x0601 => Some(Self::TileBuildCxInfo),
            0x0602 => Some(Self::TileBuildCxEvalLayout),
            0x0603 => Some(Self::TileBuildCxEvalDrawResource),
            0x0604 => Some(Self::TileBuildCxEvalLayoutResource),
            0x0605 => Some(Self::TileBuildCxLoadFeature),
            0x0606 => Some(Self::TileBuildCxFeatureRing),
            0x0607 => Some(Self::TileBuildCxPopulateBinders),
            0x0608 => Some(Self::TileBuildCxIndexCurrentFeature),
            0x0609 => Some(Self::TileBuildCxDependOnImage),
            0x060A => Some(Self::TileBuildCxGroundFrames),
            0x0610 => Some(Self::TileGeomBuilderAddVertices),
            0x0611 => Some(Self::TileGeomBuilderAddIndexes),
            0x0612 => Some(Self::TileGeomBuilderAddDrawRange),
            0x0613 => Some(Self::TileGeomBuilderSetMetadata),
            0x0614 => Some(Self::TileGeomBuilderSetMaxElevation),
            0x0615 => Some(Self::TileGeomBuilderAddCollisionItem),

            0x0701 => Some(Self::ResourcesCreateVertices),
            0x0702 => Some(Self::ResourcesUpdateVertices),
            0x0703 => Some(Self::ResourcesCreateIndexes),
            0x0704 => Some(Self::ResourcesQuadIndexes),
            0x0705 => Some(Self::ResourcesCreateTexture),
            0x0706 => Some(Self::ResourcesWriteTexture),
            0x0707 => Some(Self::ResourcesCreateTarget),
            0x0708 => Some(Self::ResourcesTargetSetSize),
            0x0709 => Some(Self::ResourcesTargetHolds),
            0x070A => Some(Self::TargetTexture),
            0x070B => Some(Self::ResourcesCreateMesh),
            0x070C => Some(Self::ResourcesMeshSetTexture),
            0x070D => Some(Self::ResourcesMeshSetSampler),
            0x070E => Some(Self::ResourcesMeshSetPaint),
            0x070F => Some(Self::ResourcesMeshBindVertices),
            0x0710 => Some(Self::TextureClone),
            0x0711 => Some(Self::VertexBufferRelease),
            0x0712 => Some(Self::IndexBufferRelease),
            0x0713 => Some(Self::TextureRelease),
            0x0714 => Some(Self::TargetRelease),
            0x0715 => Some(Self::PaintAttributesRelease),
            0x0716 => Some(Self::MeshRelease),

            0x0801 => Some(Self::DrawsPush),
            0x0802 => Some(Self::DrawsSetBlock),
            0x0803 => Some(Self::DrawsSetComposite),
            0x0804 => Some(Self::DrawsLend),
            0x0810 => Some(Self::AfterGpuClone),
            0x0811 => Some(Self::AfterGpuRelease),
            0x0812 => Some(Self::AfterGpuPush),

            0x0901 => Some(Self::ResourceBuilderSetLayout),
            0x0902 => Some(Self::ResourceBuilderAddBuffer),
            0x0903 => Some(Self::ResourceBuilderAddEncodedImage),
            0x0911 => Some(Self::LoadedResourceBuffer),
            0x0912 => Some(Self::LoadedResourceImage),
            0x0913 => Some(Self::LoadedResourceDowngrade),
            0x0914 => Some(Self::LoadedResourceRelease),
            0x0915 => Some(Self::WeakResourceIsAlive),
            0x0916 => Some(Self::WeakResourceRelease),

            0x0A01 => Some(Self::HitCxInfo),
            0x0A02 => Some(Self::HitCxFeatureRing),
            0x0A03 => Some(Self::HitCxEvalProperty),
            0x0A04 => Some(Self::HitCxGroundHeight),
            0x0A05 => Some(Self::HitCxTranslatedQueryGeometry),
            0x0A06 => Some(Self::HitCxPlaneGeometry),
            0x0A07 => Some(Self::HitCxViewportPoint),
            0x0A08 => Some(Self::HitCxMapAlignedScaleAt),
            0x0A09 => Some(Self::HitCxPitchScaledSize),
            0x0A0A => Some(Self::HitCxShows),
            0x0A10 => Some(Self::FrameQueryCxInfo),
            0x0A11 => Some(Self::FrameQueryCxGroundHeight),
            0x0A12 => Some(Self::FrameQueryCxGroundVisibility),
            0x0A13 => Some(Self::FrameQueryCxPushFeatureJson),
            0x0A14 => Some(Self::FrameQueryCxPushPointFeature),

            0x0B01 => Some(Self::ExprCompile),
            0x0B02 => Some(Self::CompiledExprRelease),
            0x0B10 => Some(Self::StyleViewLayers),
            0x0B11 => Some(Self::StyleViewRootMember),
            0x0B12 => Some(Self::StyleViewLayerMember),
            0x0B13 => Some(Self::StyleViewLayerInfos),
            0x0B30 => Some(Self::TransformPlanAttach),
            0x0B40 => Some(Self::TransformCxInfo),
            0x0B41 => Some(Self::TransformCxLoadFeature),
            0x0B42 => Some(Self::TransformCxFeatureRing),
            0x0B43 => Some(Self::TransformCxLoadAuxFeature),
            0x0B44 => Some(Self::TransformCxAuxFeatureRing),
            0x0B50 => Some(Self::TransformBuilderDropFeature),
            0x0B51 => Some(Self::TransformBuilderReplaceGeometry),

            _ => None,
        }
    }
}

/// Host-to-guest RPC opcodes (`MLN_PLUGIN_GUEST_OP_*` in `maplibre_plugin_abi.h`).
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GuestOp {
    // 0x0000: Registration lifecycle
    ReleaseRegistration = 0x0001,

    // 0x0100: LayerPlugin & LayerInstance
    LayerCreateInstance = 0x0101,
    LayerDestroyInstance = 0x0102,
    LayerEvaluate = 0x0103,
    LayerTileFadeNs = 0x0104,
    LayerUpdate = 0x0105,
    LayerCreateTileResources = 0x0106,
    LayerDestroyTileResources = 0x0107,
    LayerPrepare = 0x0108,
    LayerBuildTileGeometry = 0x0109,
    LayerDecodeResource = 0x010A,
    LayerQueryRadius = 0x010B,
    LayerHit = 0x010C,
    LayerHitFrame = 0x010D,
    LayerLend = 0x010E,
    GpuEnd = 0x010F,

    // 0x0200: ExpressionPlugin
    ExprEval = 0x0201,

    // 0x0300: ProjectionPlugin
    ProjectionForward = 0x0301,
    ProjectionInverse = 0x0302,

    // 0x0400: StyleMember & FeatureTransform
    MemberParse = 0x0401,
    MemberDestroyValue = 0x0402,
    FeatureTransformPlan = 0x0404,
    FeatureTransformRun = 0x0405,

    // 0x0500: SpritePlugin
    SpritePrepare = 0x0501,
    SpriteCreateInstance = 0x0502,
    SpriteRender = 0x0503,
    SpriteDestroyInstance = 0x0504,
}

impl GuestOp {
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self as u32
    }

    #[must_use]
    pub const fn from_u32(raw: u32) -> Option<Self> {
        match raw {
            0x0001 => Some(Self::ReleaseRegistration),

            0x0101 => Some(Self::LayerCreateInstance),
            0x0102 => Some(Self::LayerDestroyInstance),
            0x0103 => Some(Self::LayerEvaluate),
            0x0104 => Some(Self::LayerTileFadeNs),
            0x0105 => Some(Self::LayerUpdate),
            0x0106 => Some(Self::LayerCreateTileResources),
            0x0107 => Some(Self::LayerDestroyTileResources),
            0x0108 => Some(Self::LayerPrepare),
            0x0109 => Some(Self::LayerBuildTileGeometry),
            0x010A => Some(Self::LayerDecodeResource),
            0x010B => Some(Self::LayerQueryRadius),
            0x010C => Some(Self::LayerHit),
            0x010D => Some(Self::LayerHitFrame),
            0x010E => Some(Self::LayerLend),
            0x010F => Some(Self::GpuEnd),

            0x0201 => Some(Self::ExprEval),

            0x0301 => Some(Self::ProjectionForward),
            0x0302 => Some(Self::ProjectionInverse),

            0x0401 => Some(Self::MemberParse),
            0x0402 => Some(Self::MemberDestroyValue),
            0x0404 => Some(Self::FeatureTransformPlan),
            0x0405 => Some(Self::FeatureTransformRun),
            0x0501 => Some(Self::SpritePrepare),
            0x0502 => Some(Self::SpriteCreateInstance),
            0x0503 => Some(Self::SpriteRender),
            0x0504 => Some(Self::SpriteDestroyInstance),

            _ => None,
        }
    }
}
