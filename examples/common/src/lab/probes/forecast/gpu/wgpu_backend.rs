use mln_engine::image::{GpuImage, WeakGpuImage};
use mln_gfx::Size;
use mln_wgpu::{Device, WebGpuImage};

use super::{SHEET_HEIGHT, SHEET_WIDTH};

const SHADER: &str = include_str!(concat!(env!("OUT_DIR"), "/forecast_sheet.wgsl"));

struct Slot {
    texture: wgpu::Texture,
    bind_group: wgpu::BindGroup,
    frame: WeakGpuImage,
}

pub(super) struct Painter {
    device: Device,
    pipeline: wgpu::ComputePipeline,
    uniform: wgpu::Buffer,
    slots: Vec<Slot>,
}

impl Painter {
    pub(super) fn new(device: &Device) -> Self {
        let gpu = device.device();
        let module = gpu.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Forecast sheet"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let pipeline = gpu.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Forecast sheet"),
            layout: None,
            module: &module,
            entry_point: Some("cs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let uniform = gpu.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Forecast params"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self { device: device.clone(), pipeline, uniform, slots: Vec::new() }
    }

    pub(super) fn matches(&self, device: &Device) -> bool {
        self.device.device() == device.device()
    }

    pub(super) fn render(&mut self, seconds: f32) -> Option<GpuImage> {
        let idx = if let Some(i) = self.slots.iter().position(|slot| !slot.frame.is_live()) {
            i
        } else {
            let allocated = WebGpuImage::allocate(&self.device, Size::new(SHEET_WIDTH, SHEET_HEIGHT)).ok()?;
            let texture = allocated.texture().clone();
            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            let bind_group = self.device.device().create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Forecast sheet"),
                layout: &self.pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.uniform.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&view) },
                ],
            });
            self.slots.push(Slot { texture, bind_group, frame: WeakGpuImage::default() });
            self.slots.len() - 1
        };
        let slot = &mut self.slots[idx];

        let mut bytes = [0u8; 16];
        bytes[..4].copy_from_slice(&seconds.to_le_bytes());
        self.device.queue().write_buffer(&self.uniform, 0, &bytes);

        let mut encoder = self.device.device().create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &slot.bind_group, &[]);
            pass.dispatch_workgroups(SHEET_WIDTH / 8, SHEET_HEIGHT / 8, 1);
        }
        self.device.queue().submit([encoder.finish()]);

        let handle = GpuImage::new(WebGpuImage::new(&self.device, slot.texture.clone()));
        slot.frame = handle.downgrade();
        Some(handle)
    }
}
