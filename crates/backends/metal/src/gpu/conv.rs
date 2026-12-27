//! Conversions from `mln_gfx` types to Metal descriptors and enums.

use mln_gfx::Size;
use mln_gfx::color_mode::{BlendFunction, Mask};
use mln_gfx::gfx_types::{AttributeDataType, DrawModeType};
use mln_gfx::gpu::{StoreOp, TextureFormat};
use mln_gfx::types::{
    ColorBlendEquationType, ColorBlendFactorType, CompareFunction, CullFaceSideType, CullFaceWindingType, StencilOpType,
};
use objc2::rc::Retained;
use objc2_metal::{
    MTLBlendFactor, MTLBlendOperation, MTLColorWriteMask, MTLCompareFunction, MTLCullMode, MTLPixelFormat,
    MTLPrimitiveType, MTLRenderPipelineDescriptor, MTLStencilOperation, MTLStoreAction, MTLTextureDescriptor,
    MTLVertexFormat, MTLWinding,
};

/// Sets the color attachment of `descriptor` to `format`, blending with
/// `blend` (none for [`BlendFunction::Replace`]) and writing the channels of
/// `mask`.
pub(crate) fn set_color_target(
    descriptor: &MTLRenderPipelineDescriptor,
    format: MTLPixelFormat,
    blend: BlendFunction,
    mask: Mask,
) {
    // SAFETY: index 0 is in the attachment array's bounds.
    let color = unsafe { descriptor.colorAttachments().objectAtIndexedSubscript(0) };
    let blending = blend != BlendFunction::Replace;
    let (operation, src_factor, dst_factor) = if blending {
        (blend_operation(blend.equation()), blend_factor(blend.src_factor()), blend_factor(blend.dst_factor()))
    } else {
        (MTLBlendOperation::Add, MTLBlendFactor::One, MTLBlendFactor::One)
    };
    color.setPixelFormat(format);
    color.setBlendingEnabled(blending);
    color.setRgbBlendOperation(operation);
    color.setAlphaBlendOperation(operation);
    color.setSourceRGBBlendFactor(src_factor);
    color.setSourceAlphaBlendFactor(src_factor);
    color.setDestinationRGBBlendFactor(dst_factor);
    color.setDestinationAlphaBlendFactor(dst_factor);
    let mut write_mask = MTLColorWriteMask::None;
    for (enabled, bit) in [
        (mask.r, MTLColorWriteMask::Red),
        (mask.g, MTLColorWriteMask::Green),
        (mask.b, MTLColorWriteMask::Blue),
        (mask.a, MTLColorWriteMask::Alpha),
    ] {
        if enabled {
            write_mask |= bit;
        }
    }
    color.setWriteMask(write_mask);
}

fn blend_operation(equation: ColorBlendEquationType) -> MTLBlendOperation {
    match equation {
        ColorBlendEquationType::Add => MTLBlendOperation::Add,
        ColorBlendEquationType::Subtract => MTLBlendOperation::Subtract,
        ColorBlendEquationType::ReverseSubtract => MTLBlendOperation::ReverseSubtract,
        ColorBlendEquationType::Max => MTLBlendOperation::Max,
    }
}

fn blend_factor(factor: ColorBlendFactorType) -> MTLBlendFactor {
    match factor {
        ColorBlendFactorType::Zero => MTLBlendFactor::Zero,
        ColorBlendFactorType::One => MTLBlendFactor::One,
        ColorBlendFactorType::SrcColor => MTLBlendFactor::SourceColor,
        ColorBlendFactorType::OneMinusSrcColor => MTLBlendFactor::OneMinusSourceColor,
        ColorBlendFactorType::SrcAlpha => MTLBlendFactor::SourceAlpha,
        ColorBlendFactorType::OneMinusSrcAlpha => MTLBlendFactor::OneMinusSourceAlpha,
        ColorBlendFactorType::DstAlpha => MTLBlendFactor::DestinationAlpha,
        ColorBlendFactorType::OneMinusDstAlpha => MTLBlendFactor::OneMinusDestinationAlpha,
        ColorBlendFactorType::DstColor => MTLBlendFactor::DestinationColor,
        ColorBlendFactorType::OneMinusDstColor => MTLBlendFactor::OneMinusDestinationColor,
        ColorBlendFactorType::SrcAlphaSaturate => MTLBlendFactor::SourceAlphaSaturated,
        ColorBlendFactorType::ConstantColor => MTLBlendFactor::BlendColor,
        ColorBlendFactorType::OneMinusConstantColor => MTLBlendFactor::OneMinusBlendColor,
        ColorBlendFactorType::ConstantAlpha => MTLBlendFactor::BlendAlpha,
        ColorBlendFactorType::OneMinusConstantAlpha => MTLBlendFactor::OneMinusBlendAlpha,
    }
}

pub(crate) fn map_compare_func(func: CompareFunction) -> MTLCompareFunction {
    match func {
        CompareFunction::Never => MTLCompareFunction::Never,
        CompareFunction::Less => MTLCompareFunction::Less,
        CompareFunction::Equal => MTLCompareFunction::Equal,
        CompareFunction::LessEqual => MTLCompareFunction::LessEqual,
        CompareFunction::Greater => MTLCompareFunction::Greater,
        CompareFunction::NotEqual => MTLCompareFunction::NotEqual,
        CompareFunction::GreaterEqual => MTLCompareFunction::GreaterEqual,
        CompareFunction::Always => MTLCompareFunction::Always,
    }
}

pub(crate) fn map_operation(op: StencilOpType) -> MTLStencilOperation {
    match op {
        StencilOpType::Zero => MTLStencilOperation::Zero,
        StencilOpType::Keep => MTLStencilOperation::Keep,
        StencilOpType::Replace => MTLStencilOperation::Replace,
        StencilOpType::Increment => MTLStencilOperation::IncrementClamp,
        StencilOpType::Decrement => MTLStencilOperation::DecrementClamp,
        StencilOpType::Invert => MTLStencilOperation::Invert,
        StencilOpType::IncrementWrap => MTLStencilOperation::IncrementWrap,
        StencilOpType::DecrementWrap => MTLStencilOperation::DecrementWrap,
    }
}

pub(crate) fn map_cull_mode(side: CullFaceSideType) -> MTLCullMode {
    match side {
        CullFaceSideType::Front => MTLCullMode::Front,
        CullFaceSideType::Back => MTLCullMode::Back,
        CullFaceSideType::FrontAndBack => MTLCullMode::None,
    }
}

pub(crate) fn map_winding_mode(winding: CullFaceWindingType) -> MTLWinding {
    match winding {
        CullFaceWindingType::Clockwise => MTLWinding::Clockwise,
        CullFaceWindingType::CounterClockwise => MTLWinding::CounterClockwise,
    }
}

/// The primitive of `mode`; `None` for the fans and loops Metal lacks.
pub(crate) fn primitive_type(mode: DrawModeType) -> Option<MTLPrimitiveType> {
    match mode {
        DrawModeType::Points => Some(MTLPrimitiveType::Point),
        DrawModeType::Lines => Some(MTLPrimitiveType::Line),
        DrawModeType::LineStrip => Some(MTLPrimitiveType::LineStrip),
        DrawModeType::Triangles => Some(MTLPrimitiveType::Triangle),
        DrawModeType::TriangleStrip => Some(MTLPrimitiveType::TriangleStrip),
        DrawModeType::LineLoop | DrawModeType::TriangleFan => None,
    }
}

pub(crate) fn vertex_format(kind: AttributeDataType) -> MTLVertexFormat {
    use AttributeDataType as A;
    use MTLVertexFormat as F;
    match kind {
        A::Byte => F::Char,
        A::Byte2 => F::Char2,
        A::Byte3 => F::Char3,
        A::Byte4 => F::Char4,
        A::UByte => F::UChar,
        A::UByte2 => F::UChar2,
        A::UByte3 => F::UChar3,
        A::UByte4 => F::UChar4,
        A::UByte4Normalized => F::UChar4Normalized,
        A::Short => F::Short,
        A::Short2 => F::Short2,
        A::Short3 => F::Short3,
        A::Short4 => F::Short4,
        A::UShort => F::UShort,
        A::UShort2 => F::UShort2,
        A::UShort3 => F::UShort3,
        A::UShort4 => F::UShort4,
        A::Int => F::Int,
        A::Int2 => F::Int2,
        A::Int3 => F::Int3,
        A::Int4 => F::Int4,
        A::UInt => F::UInt,
        A::UInt2 => F::UInt2,
        A::UInt3 => F::UInt3,
        A::UInt4 => F::UInt4,
        A::Float => F::Float,
        A::Float2 => F::Float2,
        A::Float3 => F::Float3,
        A::Float4 => F::Float4,
    }
}

/// The format of textures of `pixel_format`, `None` for a format the
/// interface has no name for.
pub(crate) fn texture_format(pixel_format: MTLPixelFormat) -> Option<TextureFormat> {
    TextureFormat::ALL.into_iter().find(|&format| self::pixel_format(format) == pixel_format)
}

/// A descriptor of a 2D texture of `size` pixels, neither of them zero. It's
/// made with `new`: the factory methods would leave it in the caller's
/// autorelease pool.
pub(crate) fn texture_descriptor(format: MTLPixelFormat, size: Size) -> Retained<MTLTextureDescriptor> {
    let descriptor = MTLTextureDescriptor::new();
    descriptor.setPixelFormat(format);
    // SAFETY: the size isn't zero, and a texture past the device's limits
    // fails to be made.
    unsafe {
        descriptor.setWidth(size.width as usize);
        descriptor.setHeight(size.height as usize);
    }
    descriptor
}

pub(super) fn pixel_format(format: TextureFormat) -> MTLPixelFormat {
    match format {
        TextureFormat::R8Unorm => MTLPixelFormat::R8Unorm,
        TextureFormat::Rg8Unorm => MTLPixelFormat::RG8Unorm,
        TextureFormat::R16Float => MTLPixelFormat::R16Float,
        TextureFormat::R32Float => MTLPixelFormat::R32Float,
        TextureFormat::Rgba8Unorm => MTLPixelFormat::RGBA8Unorm,
        TextureFormat::Rgba8UnormSrgb => MTLPixelFormat::RGBA8Unorm_sRGB,
        TextureFormat::Bgra8Unorm => MTLPixelFormat::BGRA8Unorm,
        TextureFormat::Bgra8UnormSrgb => MTLPixelFormat::BGRA8Unorm_sRGB,
        TextureFormat::Rgb10a2Unorm => MTLPixelFormat::RGB10A2Unorm,
        TextureFormat::Rgba16Float => MTLPixelFormat::RGBA16Float,
        TextureFormat::Rgba32Float => MTLPixelFormat::RGBA32Float,
        TextureFormat::Depth16Unorm => MTLPixelFormat::Depth16Unorm,
        TextureFormat::Depth32Float => MTLPixelFormat::Depth32Float,
        // Apple GPUs have no 24-bit depth format.
        TextureFormat::Depth24PlusStencil8 | TextureFormat::Depth32FloatStencil8 => {
            MTLPixelFormat::Depth32Float_Stencil8
        }
    }
}

pub(super) fn store_action(store: StoreOp) -> MTLStoreAction {
    match store {
        StoreOp::Store => MTLStoreAction::Store,
        StoreOp::Discard => MTLStoreAction::DontCare,
    }
}

pub(super) fn color_store_action(store: StoreOp, resolve: bool) -> MTLStoreAction {
    match (resolve, store) {
        (false, StoreOp::Store) => MTLStoreAction::Store,
        (false, StoreOp::Discard) => MTLStoreAction::DontCare,
        (true, StoreOp::Discard) => MTLStoreAction::MultisampleResolve,
        (true, StoreOp::Store) => MTLStoreAction::StoreAndMultisampleResolve,
    }
}

pub(super) fn has_stencil(format: MTLPixelFormat) -> bool {
    matches!(
        format,
        MTLPixelFormat::Depth32Float_Stencil8
            | MTLPixelFormat::Depth24Unorm_Stencil8
            | MTLPixelFormat::Stencil8
            | MTLPixelFormat::X32_Stencil8
            | MTLPixelFormat::X24_Stencil8
    )
}
