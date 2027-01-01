// The controls' overlay on WebGPU. The map has submitted its commands
// when the overlay runs, so a second pass can load the surface and draw
// the controls before the frame is presented.

use mln_style::hash::HashMap;
use mln_wgpu::{Overlay, OverlayTarget};

use crate::overlay::SharedPaint;
use crate::overlay::mesh::{self, VERTEX_STRIDE};

const SHADER: &str = r"
@group(0) @binding(0) var<uniform> screen_size: vec2f;
@group(0) @binding(1) var image: texture_2d<f32>;
@group(0) @binding(2) var image_sampler: sampler;

struct Vertex {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
    @location(1) color: vec4f,
}

@vertex
fn vertex(@location(0) pos: vec2f, @location(1) uv: vec2f, @location(2) color: vec4f) -> Vertex {
    let clip = (pos / screen_size * 2.0 - 1.0) * vec2f(1.0, -1.0);
    return Vertex(vec4f(clip, 0.0, 1.0), uv, color);
}

override srgb_surface: bool;

@fragment
fn fragment(v: Vertex) -> @location(0) vec4f {
    let color = v.color * textureSample(image, image_sampler, v.uv);
    // Interleaved gradient noise (Jimenez) below half a step of an
    // 8-bit channel keeps flat colors intact while dithering gradients.
    let noise = fract(52.9829189 * fract(dot(v.position.xy, vec2f(0.06711056, 0.00583715))));
    var rgb = color.rgb + (noise - 0.5) * (0.95 / 255.0);
    // egui's colors are already in gamma space. Undo the encoding on
    // surfaces that apply it when writing a fragment.
    if srgb_surface {
        rgb = select(pow((rgb + 0.055) / 1.055, vec3f(2.4)), rgb / 12.92, rgb <= vec3f(0.04045));
    }
    return vec4f(rgb, color.a);
}
";

struct Texture {
    image: wgpu::Texture,
    options: egui::TextureOptions,
    group: wgpu::BindGroup,
}

struct Painter {
    pipeline: wgpu::RenderPipeline,
    screen_size: wgpu::Buffer,
    textures: HashMap<egui::TextureId, Texture>,
    vertices: Option<wgpu::Buffer>,
    indices: Option<wgpu::Buffer>,
}

pub(crate) fn webgpu_overlay(paint: SharedPaint) -> Overlay {
    let mut painter = None;
    Box::new(move |target| {
        let painter = painter.get_or_insert_with(|| Painter::new(target.device, target.format));
        let mut paint = paint.borrow_mut();
        let mut textures = std::mem::take(&mut paint.textures);
        for (id, deltas) in &textures.set {
            for delta in deltas {
                painter.update_texture(target, *id, delta);
            }
        }
        painter.paint(target, &paint.primitives, paint.pixels_per_point);
        for id in &textures.free {
            painter.textures.remove(id);
        }
        textures.clear();
    })
}

impl Painter {
    fn new(device: &wgpu::Device, format: wgpu::TextureFormat) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("controls"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("controls"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: None,
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: VERTEX_STRIDE as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &wgpu::vertex_attr_array![0 => Float32x2, 1 => Float32x2, 2 => Unorm8x4],
                })],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: None,
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &[("srgb_surface", f64::from(format.has_srgb_suffix()))],
                    ..Default::default()
                },
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        let screen_size = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("controls screen size"),
            size: size_of::<[f32; 2]>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self { pipeline, screen_size, textures: HashMap::default(), vertices: None, indices: None }
    }

    fn update_texture(&mut self, target: &OverlayTarget<'_>, id: egui::TextureId, delta: &egui::epaint::ImageDelta) {
        let Some(([width, height], pixels)) = mesh::texture_pixels(delta) else {
            return;
        };
        let device = target.device;
        let size = wgpu::Extent3d { width, height, depth_or_array_layers: 1 };
        let image = if delta.pos.is_none() {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some("controls texture"),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                texture_binding_view_dimension: None,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            })
        } else if let Some(texture) = self.textures.get(&id) {
            texture.image.clone()
        } else {
            return;
        };
        let [x, y] = delta.pos.unwrap_or_default();
        target.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                origin: wgpu::Origin3d { x: x as u32, y: y as u32, z: 0 },
                ..image.as_image_copy()
            },
            &pixels,
            wgpu::TexelCopyBufferLayout { bytes_per_row: Some(width * 4), ..Default::default() },
            size,
        );
        let options = delta.options;
        if delta.pos.is_some() && self.textures.get(&id).is_some_and(|texture| texture.options == options) {
            return;
        }
        let view = image.create_view(&wgpu::TextureViewDescriptor::default());
        let sampler = sampler(device, options);
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("controls"),
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.screen_size.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&sampler) },
            ],
        });
        self.textures.insert(id, Texture { image, options, group });
    }

    fn paint(&mut self, target: &OverlayTarget<'_>, primitives: &[egui::ClippedPrimitive], pixels_per_point: f32) {
        let Some(frame) =
            mesh::prepare_frame(primitives, [target.size.width, target.size.height], pixels_per_point, |id| {
                self.textures.contains_key(&id)
            })
        else {
            return;
        };
        target.queue.write_buffer(&self.screen_size, 0, frame.screen_size.map(f32::to_ne_bytes).as_flattened());
        let vertices = upload(target, &mut self.vertices, wgpu::BufferUsages::VERTEX, &frame.vertices);
        let indices = upload(target, &mut self.indices, wgpu::BufferUsages::INDEX, &frame.indices);
        let mut encoder =
            target.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("controls") });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("controls"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target.view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                })],
                ..Default::default()
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_vertex_buffer(0, vertices.slice(..));
            pass.set_index_buffer(indices.slice(..), wgpu::IndexFormat::Uint32);
            for draw in frame.draws {
                let [x0, y0, x1, y1] = draw.clip;
                pass.set_scissor_rect(x0, y0, x1 - x0, y1 - y0);
                pass.set_bind_group(0, &self.textures[&draw.texture_id].group, &[]);
                pass.draw_indexed(
                    draw.first_index..draw.first_index + draw.index_count,
                    draw.first_vertex as i32,
                    0..1,
                );
            }
        }
        target.queue.submit([encoder.finish()]);
    }
}

fn upload<'a>(
    target: &OverlayTarget<'_>,
    buffer: &'a mut Option<wgpu::Buffer>,
    usage: wgpu::BufferUsages,
    data: &[u8],
) -> &'a wgpu::Buffer {
    let size = data.len() as u64;
    if buffer.as_ref().is_some_and(|buffer| buffer.size() < size) {
        *buffer = None;
    }
    let buffer = buffer.get_or_insert_with(|| {
        target.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("controls mesh"),
            size: size.next_power_of_two(),
            usage: usage | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    });
    target.queue.write_buffer(buffer, 0, data);
    buffer
}

fn sampler(device: &wgpu::Device, options: egui::TextureOptions) -> wgpu::Sampler {
    let filter = |filter| match filter {
        egui::TextureFilter::Nearest => wgpu::FilterMode::Nearest,
        egui::TextureFilter::Linear => wgpu::FilterMode::Linear,
    };
    let wrap = match options.wrap_mode {
        egui::TextureWrapMode::ClampToEdge => wgpu::AddressMode::ClampToEdge,
        egui::TextureWrapMode::Repeat => wgpu::AddressMode::Repeat,
        egui::TextureWrapMode::MirroredRepeat => wgpu::AddressMode::MirrorRepeat,
    };
    device.create_sampler(&wgpu::SamplerDescriptor {
        mag_filter: filter(options.magnification),
        min_filter: filter(options.minification),
        address_mode_u: wrap,
        address_mode_v: wrap,
        ..Default::default()
    })
}

#[cfg(test)]
mod tests {
    use std::rc::Rc;

    use egui::epaint::{ImageDelta, Mesh, Primitive};
    use egui::{ClippedPrimitive, Color32, ColorImage, Rect, TextureId, TextureOptions, pos2};
    use mln_gfx::gpu::{Gpu as _, TextureRegion, Wait};
    use mln_gfx::{ErrorKind, Size};
    use mln_wgpu::{Device, WebGpu};

    use super::*;

    #[test]
    fn a_clipped_overlay_draws_the_updated_atlas_and_preserves_the_rest_of_the_frame() {
        let required = std::env::var("MLN_RENDER_BACKEND").is_ok_and(|name| name.eq_ignore_ascii_case("webgpu"));
        let device = match Device::new(None) {
            Ok(device) => device,
            Err(error) if error.kind() == ErrorKind::Unsupported && !required => return,
            Err(error) => panic!("WebGPU device: {error}"),
        };
        let size = Size::new(3, 1);
        let format = wgpu::TextureFormat::Rgba8Unorm;
        let texture = device.device().create_texture(&wgpu::TextureDescriptor {
            label: Some("frame"),
            size: wgpu::Extent3d { width: size.width, height: size.height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            texture_binding_view_dimension: None,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let target = OverlayTarget { device: device.device(), queue: device.queue(), view: &view, format, size };
        let paint = SharedPaint::default();
        let mut overlay = webgpu_overlay(Rc::clone(&paint));
        let id = TextureId::default();
        let bounds = Rect::from_min_max(pos2(0.0, 0.0), pos2(3.0, 1.0));
        let mut mesh = Mesh::with_texture(id);
        mesh.add_rect_with_uv(bounds, Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)), Color32::WHITE);
        {
            let mut paint = paint.borrow_mut();
            paint.pixels_per_point = 1.0;
            paint.primitives.push(ClippedPrimitive { clip_rect: bounds, primitive: Primitive::Mesh(mesh) });
            paint
                .textures
                .push(id, ImageDelta::full(ColorImage::filled([3, 1], Color32::RED), TextureOptions::NEAREST));
        }
        overlay(&target);
        {
            let mut paint = paint.borrow_mut();
            paint.primitives[0].clip_rect.min.x = 2.0;
            paint.textures.push(
                id,
                ImageDelta::partial([1, 0], ColorImage::filled([2, 1], Color32::BLUE), TextureOptions::NEAREST),
            );
            paint.textures.free(id);
        }
        overlay(&target);

        let mut gpu = WebGpu::new(&device);
        let frame = gpu.import_texture(&texture);
        let readback = gpu.read_texture(frame, TextureRegion::whole(size)).expect("readback");
        let pixels = gpu.take_readback(readback, Wait::UntilDone).expect("read back").expect("pixels");
        assert_eq!(pixels, [Color32::RED, Color32::RED, Color32::BLUE].map(|c| c.to_array()).as_flattened());
    }
}
