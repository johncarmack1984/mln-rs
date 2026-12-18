#![expect(unsafe_code, reason = "Metal compute pipeline and dispatch via objc2-metal")]

use std::ptr::NonNull;

use mln_engine::image::{GpuImage, WeakGpuImage};
use mln_gfx::Size;
use mln_mtl::objc2::Message;
use mln_mtl::objc2::rc::Retained;
use mln_mtl::objc2::runtime::ProtocolObject;
use mln_mtl::objc2_foundation::NSString;
use mln_mtl::objc2_metal::{
    MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue, MTLComputeCommandEncoder, MTLComputePipelineState, MTLDevice,
    MTLEvent, MTLLibrary, MTLSize, MTLTexture,
};
use mln_mtl::{Device, MetalImage};

use super::{SHEET_HEIGHT, SHEET_WIDTH};

const SHADER: &str = include_str!(concat!(env!("OUT_DIR"), "/forecast_sheet.metal"));

struct Slot {
    texture: Retained<ProtocolObject<dyn MTLTexture>>,
    frame: WeakGpuImage,
}

pub(super) struct Painter {
    device: Device,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    event: Retained<ProtocolObject<dyn MTLEvent>>,
    signal_value: u64,
    slots: Vec<Slot>,
}

// SAFETY: Metal queues, pipeline states, events, and textures are thread-safe
// Objective-C objects, and `Painter` is only mutated through `&mut self`.
unsafe impl Send for Painter {}

impl Painter {
    pub(super) fn new(device: &Device) -> Option<Self> {
        let raw = device.device();
        let queue = raw.newCommandQueue()?;
        let event = raw.newEvent()?;
        let source = NSString::from_str(SHADER);
        let library = raw
            .newLibraryWithSource_options_error(&source, None)
            .map_err(|error| tracing::warn!(target: "mln_example::lab", ?error, "Cannot compile Metal forecast shader"))
            .ok()?;
        let cs = library.newFunctionWithName(&NSString::from_str("cs_main"))?;
        let pipeline = raw
            .newComputePipelineStateWithFunction_error(&cs)
            .map_err(|error| tracing::warn!(target: "mln_example::lab", ?error, "Cannot build Metal forecast pipeline"))
            .ok()?;
        Some(Self { device: device.clone(), queue, pipeline, event, signal_value: 0, slots: Vec::new() })
    }

    pub(super) fn matches(&self, device: &Device) -> bool {
        Retained::as_ptr(self.device.device()) == Retained::as_ptr(device.device())
    }

    pub(super) fn render(&mut self, seconds: f32) -> Option<GpuImage> {
        let idx = if let Some(i) = self.slots.iter().position(|slot| !slot.frame.is_live()) {
            i
        } else {
            let allocated = MetalImage::allocate(self.device.device(), Size::new(SHEET_WIDTH, SHEET_HEIGHT)).ok()?;
            let texture = allocated.texture().retain();
            self.slots.push(Slot { texture, frame: WeakGpuImage::default() });
            self.slots.len() - 1
        };
        let slot = &mut self.slots[idx];

        let cmd = self.queue.commandBuffer()?;
        let enc = cmd.computeCommandEncoder()?;
        enc.setComputePipelineState(&self.pipeline);
        let params = [seconds, 0.0f32, 0.0, 0.0];
        // SAFETY: `params` is 16 bytes read synchronously by Metal, and
        // `slot.texture` is a writable 2D RGBA8 texture.
        unsafe {
            enc.setBytes_length_atIndex(NonNull::from(&params).cast(), size_of::<[f32; 4]>(), 0);
            enc.setTexture_atIndex(Some(&slot.texture), 0);
        }
        let groups = MTLSize { width: (SHEET_WIDTH / 8) as usize, height: (SHEET_HEIGHT / 8) as usize, depth: 1 };
        let threads = MTLSize { width: 8, height: 8, depth: 1 };
        enc.dispatchThreadgroups_threadsPerThreadgroup(groups, threads);
        enc.endEncoding();

        self.signal_value += 1;
        cmd.encodeSignalEvent_value(&self.event, self.signal_value);
        cmd.commit();

        let mut image = MetalImage::new(&slot.texture).ok()?;
        image.wait_for(&self.event, self.signal_value);
        let handle = GpuImage::new(image);
        slot.frame = handle.downgrade();
        Some(handle)
    }
}
