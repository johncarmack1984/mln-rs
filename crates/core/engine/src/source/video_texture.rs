//! The texture that a video source's frames go into, which raster layers
//! sample as they sample an image source's image.
//!
//! A frame in RGBA memory is written to the texture as it is. A planar YUV
//! frame is drawn into it by the video frame program, which samples the
//! frame's planes and turns YUV into RGB.

use std::sync::Arc;

#[cfg(any(target_family = "wasm", test))]
use mln_gfx::Size;
use mln_gfx::gpu::{Gpu, GpuError, TextureFormat};

use crate::draw::context::Context;
use crate::draw::store::Texture;
use crate::draw::texture2d::texture_size;
use crate::image::ImageFrame;
use crate::source::render_source::UploadStatus;
use crate::video::{FrameSlot, VideoFrame, VideoPixels};

/// A rejection belongs to this renderer and frame. Another device or the
/// next frame may succeed.
enum Upload {
    Empty,
    Drawn(u64),
    Rejected(u64, String),
}

/// Uploads a video source's frames into the shared standalone texture owned by
/// [`ImageTile`](super::render_image_source::ImageTile).
pub(crate) struct VideoTexture {
    frames: Arc<FrameSlot>,
    last: Upload,
    #[cfg(not(target_family = "wasm"))]
    converter: Option<Box<VideoConverter>>,
}

impl VideoTexture {
    pub(crate) fn new(frames: Arc<FrameSlot>) -> VideoTexture {
        VideoTexture {
            frames,
            last: Upload::Empty,
            #[cfg(not(target_family = "wasm"))]
            converter: None,
        }
    }

    /// Whether this uploader tracks the exact same `FrameSlot`.
    pub(crate) fn is_same_stream(&self, frames: &Arc<FrameSlot>) -> bool {
        Arc::ptr_eq(&self.frames, frames)
    }

    /// Resets GPU state on context loss so the next frame re-uploads cleanly.
    pub(crate) fn reset(&mut self) {
        self.last = Upload::Empty;
        #[cfg(not(target_family = "wasm"))]
        {
            self.converter = None;
        }
    }

    /// Writes the slot's newest frame into `target` through `gpu`, if `target`
    /// doesn't hold it yet.
    pub(crate) fn upload(
        &mut self,
        gpu: &mut dyn Gpu,
        context: &mut Context,
        target: &mut Option<Texture>,
    ) -> UploadStatus {
        let newest = match self.frames.current() {
            Ok(Some(newest)) => newest,
            Ok(None) => return UploadStatus::Pending,
            Err(reason) => return UploadStatus::Failed(reason),
        };
        let generation = newest.generation;
        match &self.last {
            Upload::Drawn(id) if *id == generation => return UploadStatus::Unchanged,
            Upload::Rejected(id, reason) if *id == generation => return UploadStatus::Failed(reason.clone()),
            _ => {}
        }
        let size = newest.frame.size;
        // Publish a replacement texture only once it holds a drawable frame.
        let existing = target.as_ref().filter(|texture| context.texture(texture).is_some_and(|t| t.size() == size));
        let rebound = existing.is_none();
        let texture = existing.cloned().unwrap_or_else(|| {
            context.add_texture_with(|texture| {
                texture.set_format(TextureFormat::Rgba8Unorm);
                texture.set_render_target();
            })
        });
        let on_gpu = newest.frame.pixels.on_gpu();
        let result = self.write(gpu, context, &texture, &newest.frame);
        // Release the decoder lease before asking for a CPU replacement.
        drop(newest);
        match result {
            Ok(()) => {
                self.last = Upload::Drawn(generation);
                *target = Some(texture);
                UploadStatus::Updated { rebound }
            }
            Err(error) => {
                if let mln_gfx::gpu::GpuErrorKind::Unsupported(_) = error.kind()
                    && on_gpu
                    && self.frames.try_refuse_gpu_frames().is_some()
                {
                    return UploadStatus::Pending;
                }
                let reason = format!("Drawing a video frame failed: {error}");
                if !matches!(error.kind(), mln_gfx::gpu::GpuErrorKind::OutOfMemory(_)) {
                    self.last = Upload::Rejected(generation, reason.clone());
                }
                context.fail(reason);
                UploadStatus::Unchanged
            }
        }
    }

    #[cfg_attr(
        target_family = "wasm",
        expect(clippy::unused_self, reason = "only native builds convert planar frames via self.converter")
    )]
    fn write(
        &mut self,
        gpu: &mut dyn Gpu,
        context: &mut Context,
        texture: &Texture,
        frame: &VideoFrame,
    ) -> Result<(), GpuError> {
        let size = frame.size;
        if size.is_empty() || size.width.max(size.height) > context.caps().max_texture_size {
            return Err(GpuError::invalid("invalid video frame dimensions"));
        }
        match &frame.pixels {
            VideoPixels::Image(image) => {
                if texture_size(image.size()) != size || matches!(image, ImageFrame::Pixels(pixels) if !pixels.valid())
                {
                    return Err(GpuError::invalid("invalid video image"));
                }
                context.upload_image_frame(gpu, texture, image)
            }
            #[cfg(target_family = "wasm")]
            VideoPixels::Bitmap(bitmap) => {
                let image = bitmap.bitmap().ok_or_else(|| GpuError::invalid("missing video bitmap"))?;
                if Size::new(image.width(), image.height()) != size {
                    return Err(GpuError::invalid("invalid video bitmap"));
                }
                if let Some(mut handle) = context.texture_mut(texture) {
                    handle.set_size(size);
                }
                let dest = context.create_texture(gpu, texture)?;
                gpu.write_texture_from_bitmap(dest, 0, 0, &image)
            }
            #[cfg(not(target_family = "wasm"))]
            pixels => {
                let converter = self.converter.get_or_insert_with(|| Box::new(VideoConverter::new()));
                converter.convert(gpu, context, size, pixels, texture)
            }
            #[cfg(target_family = "wasm")]
            _ => Err(GpuError::unsupported("this kind of video frame")),
        }
    }
}

#[cfg(not(target_family = "wasm"))]
mod converter {
    use std::borrow::Cow;

    use mln_gfx::gpu::{
        BindGroupEntry, BindingsDesc, BindingsId, BufferId, BufferSlice, BufferUsage, ColorAttachment, DepthState,
        Draw, DynamicState, FixedState, GeometryDesc, GeometryId, Gpu, GpuError, LoadOp, PassDesc, PipelineKey,
        SamplerId, Scissor, ShaderId, StencilState, TargetFormats, TextureFormat, TextureId, VertexAttribute,
        VertexBufferBinding, VertexBufferLayout, VertexStep,
    };
    use mln_gfx::projection_variant::ProjectionVariant;
    use mln_gfx::shaders::bindings::{BlockBinding, TextureSlot};
    use mln_gfx::texture2d::SamplerState;
    use mln_gfx::types::{TextureFilterType, TextureWrapType};
    use mln_gfx::video::{CpuPlane, ImportedPlanes, PlaneLayout, YuvColor};
    use mln_gfx::{AttributeDataType, ColorMode, CullFaceMode, DepthMode, DrawModeType, Rgba, Size, StencilMode};

    use crate::draw::buffer::Buffer;
    use crate::draw::context::Context;
    use crate::draw::objects::Entries;
    use crate::draw::owned::Owned;
    use crate::draw::store::Texture;
    use crate::draw::vertex_attribute::Uniforms;
    use crate::render::static_data::RenderStaticData;
    use crate::shaders::programs;
    use crate::shaders::ubo::VideoFramePropsUBO;
    use crate::video::VideoPixels;

    /// The ids of the buffers and the slots of the planes that the conversion
    /// binds.
    const PROPS_ID: BlockBinding = programs::VIDEO_FRAME.block_binding("props");
    const PLANE_SLOTS: [TextureSlot; 3] = [
        programs::VIDEO_FRAME.texture_slot("plane0"),
        programs::VIDEO_FRAME.texture_slot("plane1"),
        programs::VIDEO_FRAME.texture_slot("plane2"),
    ];

    /// The rows of `plane` with no padding between them, `row_bytes` each.
    pub(super) fn tight_rows(plane: &CpuPlane, row_bytes: usize, rows: usize) -> Result<Cow<'_, [u8]>, GpuError> {
        let short =
            || GpuError::invalid(format!("a video plane of {} bytes for {rows} rows of {row_bytes}", plane.data.len()));
        if plane.stride < row_bytes {
            return Err(short());
        }
        let needed = plane
            .stride
            .checked_mul(rows.saturating_sub(1))
            .and_then(|n| n.checked_add(row_bytes))
            .ok_or_else(short)?;
        if rows == 0 || plane.data.len() < needed {
            return Err(short());
        }
        if plane.stride == row_bytes {
            return Ok(Cow::Borrowed(&plane.data[..row_bytes * rows]));
        }
        let mut data = Vec::with_capacity(row_bytes * rows);
        for row in plane.data.chunks(plane.stride).take(rows) {
            data.extend_from_slice(&row[..row_bytes]);
        }
        Ok(Cow::Owned(data))
    }

    /// The size of a 4:2:0 frame's chroma planes: half the frame's, rounded up.
    pub(super) fn chroma_size(size: Size) -> Size {
        Size::new(size.width.div_ceil(2), size.height.div_ceil(2))
    }

    /// The textures a frame's planes are in for its draw.
    enum Planes {
        /// Written from memory to the converter's textures.
        Uploaded(Vec<Texture>),
        /// The backend's import of a GPU frame, which goes after the draw.
        Imported(Vec<Owned<TextureId>>),
    }

    /// The variant, pipeline and geometry of the draws of one layout, of GL ES
    /// external textures or not.
    struct Program {
        layout: PlaneLayout,
        external: bool,
        shader: ShaderId,
        geometry: Owned<GeometryId>,
    }

    /// Key identifying a cached bind group for uploaded CPU plane textures.
    #[derive(Clone, Copy, PartialEq, Eq)]
    struct BindingsKey {
        shader: ShaderId,
        props: BufferId,
        sampler: SamplerId,
        planes: [Option<TextureId>; 3],
    }

    struct CachedBindings {
        key: BindingsKey,
        bindings: Owned<BindingsId>,
    }

    /// What draws a video source's frames that aren't RGBA in memory: the
    /// textures its frames in memory are written to, and the draw that turns
    /// their planes into the source's texture.
    pub(super) struct VideoConverter {
        /// Cached bindings for `self.planes` across frames with identical handles.
        /// Declared before `planes` and `props` so it drops before them.
        bindings: Option<CachedBindings>,
        /// The planes of frames in memory, made with the first such frame.
        planes: [Option<(Texture, TextureFormat, Size)>; 3],
        programs: Vec<Program>,
        /// The unit square the draws cover, and its indices.
        quad: Option<(Buffer, Buffer)>,
        props: Option<Buffer>,
    }

    /// The vertex layout of the square: a corner of the unit square in two
    /// shorts.
    fn layout() -> VertexBufferLayout {
        VertexBufferLayout {
            stride: 4,
            step: VertexStep::Vertex,
            attributes: vec![VertexAttribute {
                location: const { programs::VIDEO_FRAME.location("pos") as u32 },
                format: AttributeDataType::Short2,
                offset: 0,
            }],
        }
    }

    /// How the conversion samples the planes: linearly, which the chroma
    /// planes of half the frame's size need, and clamped at the edges.
    const PLANE_SAMPLER: SamplerState = SamplerState {
        filter: TextureFilterType::Linear,
        wrap_u: TextureWrapType::Clamp,
        wrap_v: TextureWrapType::Clamp,
        max_anisotropy: 1,
        mipmapped: false,
        compare: None,
    };

    impl VideoConverter {
        pub(super) fn new() -> VideoConverter {
            VideoConverter { bindings: None, planes: [None, None, None], programs: Vec::new(), quad: None, props: None }
        }

        /// Draws the frame of `size` with `pixels` into `target`, an RGBA
        /// texture of the context's store, at the frame's size. The backend
        /// holds a decoder frame until the GPU finishes reading it. Fails with
        /// [`GpuError::unsupported`] for a GPU frame the backend doesn't import.
        pub(super) fn convert(
            &mut self,
            gpu: &mut dyn Gpu,
            context: &mut Context,
            size: Size,
            pixels: &VideoPixels,
            target: &Texture,
        ) -> Result<(), GpuError> {
            let chroma = chroma_size(size);
            let (layout, color, external, planes) = match pixels {
                VideoPixels::Nv12 { y, uv, color } => {
                    let luma = tight_rows(y, size.width as usize, size.height as usize)?;
                    let interleaved = tight_rows(uv, chroma.width as usize * 2, chroma.height as usize)?;
                    let planes = vec![
                        self.upload(gpu, context, 0, TextureFormat::R8Unorm, size, &luma)?,
                        self.upload(gpu, context, 1, TextureFormat::Rg8Unorm, chroma, &interleaved)?,
                    ];
                    (PlaneLayout::Nv12, *color, false, Planes::Uploaded(planes))
                }
                VideoPixels::I420 { y, u, v, color } => {
                    let (width, height) = (chroma.width as usize, chroma.height as usize);
                    let luma = tight_rows(y, size.width as usize, size.height as usize)?;
                    let planes = vec![
                        self.upload(gpu, context, 0, TextureFormat::R8Unorm, size, &luma)?,
                        self.upload(gpu, context, 1, TextureFormat::R8Unorm, chroma, &tight_rows(u, width, height)?)?,
                        self.upload(gpu, context, 2, TextureFormat::R8Unorm, chroma, &tight_rows(v, width, height)?)?,
                    ];
                    (PlaneLayout::I420, *color, false, Planes::Uploaded(planes))
                }
                VideoPixels::Gpu(source) => {
                    let ImportedPlanes { layout, planes, color, external } = gpu.import_sampled_planes(source)?;
                    let owned = planes.into_iter().map(|id| context.own(id, Vec::new())).collect();
                    (layout, color, external, Planes::Imported(owned))
                }
                _ => return Err(GpuError::unsupported("this kind of video frame")),
            };
            let cache_bindings = matches!(planes, Planes::Uploaded(_));
            let plane_ids = match &planes {
                Planes::Uploaded(textures) => textures
                    .iter()
                    .map(|texture| context.texture_binding(gpu, texture, Some(PLANE_SAMPLER)).map(|(id, _)| id))
                    .collect::<Result<Vec<_>, _>>()?,
                Planes::Imported(owned) => owned.iter().map(Owned::id).collect(),
            };
            if let Some(mut texture) = context.texture_mut(target) {
                texture.set_size(size);
            }
            let target = context.create_texture(gpu, target)?;
            self.draw(gpu, context, size, (layout, external), color, &plane_ids, cache_bindings, target)
        }

        /// Plane `index`'s texture of `format` and `size`, holding `data`.
        fn upload(
            &mut self,
            gpu: &mut dyn Gpu,
            context: &mut Context,
            index: usize,
            format: TextureFormat,
            size: Size,
            data: &[u8],
        ) -> Result<Texture, GpuError> {
            let entry = self.planes[index].get_or_insert_with(|| {
                let texture = context.add_texture_with(|texture| texture.set_format(format));
                (texture, format, size)
            });
            if entry.1 != format || entry.2 != size {
                self.bindings = None;
                entry.1 = format;
                entry.2 = size;
            }
            let plane = entry.0.clone();
            if let Some(mut texture) = context.texture_mut(&plane) {
                texture.set_format(format);
            }
            context.upload_texture_data(gpu, &plane, data, size)?;
            Ok(plane)
        }

        /// Draws `planes`, of `layout` in `color` (as GL ES external textures if
        /// `external`), into `target`, of `size`.
        #[expect(clippy::too_many_arguments, reason = "the parts of one draw")]
        fn draw(
            &mut self,
            gpu: &mut dyn Gpu,
            context: &mut Context,
            size: Size,
            (layout, external): (PlaneLayout, bool),
            color: YuvColor,
            planes: &[TextureId],
            cache_bindings: bool,
            target: TextureId,
        ) -> Result<(), GpuError> {
            let expected_planes = layout.plane_count();
            if planes.len() != expected_planes {
                return Err(GpuError::invalid(format!(
                    "expected {expected_planes} video planes for {layout:?}, got {}",
                    planes.len()
                )));
            }
            let [to_r, to_g, to_b] = color.to_rgb_rows();
            let props = VideoFramePropsUBO {
                to_rgb: [to_r, to_g, to_b],
                size: [size.width as f32, size.height as f32],
                ..VideoFramePropsUBO::default()
            };
            let data = bytemuck::bytes_of(&props);
            if let Some(buffer) = &self.props {
                context.device().write(gpu, buffer, data)?;
            } else {
                self.props = Some(context.device().buffer(gpu, BufferUsage::Uniform, data)?);
            }
            if self.quad.is_none() {
                let vertices: [[i16; 2]; 4] = [[0, 0], [1, 0], [0, 1], [1, 1]];
                let indices = RenderStaticData::quad_triangle_indices();
                self.quad = Some((
                    context.device().buffer(gpu, BufferUsage::Vertex, bytemuck::cast_slice(&vertices))?,
                    context.device().buffer(gpu, BufferUsage::Index, bytemuck::cast_slice(&indices))?,
                ));
            }
            let (Some(props), Some((vertices, indices))) = (&self.props, &self.quad) else {
                return Err(GpuError::invalid("the video frame program's buffers weren't made"));
            };
            let made =
                self.programs.iter().position(|program| program.layout == layout && program.external == external);
            let index = if let Some(index) = made {
                index
            } else {
                self.programs.push(Self::program(gpu, context, (layout, external), vertices, indices)?);
                self.programs.len() - 1
            };
            let program = &self.programs[index];

            let sampler = context.sampler(gpu, PLANE_SAMPLER)?;
            let make_bindings = |gpu: &mut dyn Gpu, context: &mut Context| -> Result<Owned<BindingsId>, GpuError> {
                let mut entries = Entries::new();
                entries.push(BindGroupEntry::Buffer {
                    id: PROPS_ID.into(),
                    buffer: props.id(),
                    offset: 0,
                    size: props.size() as u64,
                });
                for (&texture, slot) in planes.iter().zip(PLANE_SLOTS) {
                    entries.push(BindGroupEntry::Texture { slot, texture, sampler });
                }
                let bindings = gpu.create_bindings(&BindingsDesc {
                    label: "video frame",
                    shader: program.shader,
                    entries: entries.as_slice(),
                })?;
                Ok(context.own(bindings, Vec::new()))
            };
            let ephemeral_bindings;
            let bindings_id = if cache_bindings {
                let mut plane_ids = [None; 3];
                for (slot, &id) in plane_ids.iter_mut().zip(planes) {
                    *slot = Some(id);
                }
                let key = BindingsKey { shader: program.shader, props: props.id(), sampler, planes: plane_ids };
                if let Some(cached) = &self.bindings
                    && cached.key == key
                {
                    cached.bindings.id()
                } else {
                    let owned = make_bindings(gpu, context)?;
                    let id = owned.id();
                    self.bindings = Some(CachedBindings { key, bindings: owned });
                    id
                }
            } else {
                ephemeral_bindings = make_bindings(gpu, context)?;
                ephemeral_bindings.id()
            };
            let unblended = ColorMode::unblended();
            let pipeline = context.pipeline(
                gpu,
                &PipelineKey {
                    shader: program.shader,
                    vertex_buffers: vec![self::layout()],
                    state: FixedState {
                        primitive: DrawModeType::Triangles,
                        cull: CullFaceMode::disabled(),
                        blend: unblended.blend_function,
                        color_mask: unblended.mask,
                        depth: DepthState::from(&DepthMode::disabled()),
                        stencil: StencilState::from(&StencilMode::disabled()),
                    },
                    targets: TargetFormats::single(Some(TextureFormat::Rgba8Unorm), None),
                },
            )?;
            gpu.begin_pass(&PassDesc {
                label: "video frame",
                color: Some(ColorAttachment::stored(target, LoadOp::Clear(Rgba::new(0.0, 0.0, 0.0, 1.0)))),
                depth_stencil: None,
            })?;
            let drawn = gpu.draw(&Draw {
                pipeline,
                bindings: bindings_id,
                geometry: program.geometry.id(),
                first_index: 0,
                index_count: 6,
                base_vertex: 0,
                first_instance: 0,
                instance_count: 1,
                global_index: 0,
                dynamic: DynamicState {
                    depth_range: (0.0, 1.0),
                    scissor: Scissor { x: 0, y: 0, width: size.width, height: size.height },
                    stencil_reference: 0,
                    blend_constant: Rgba::default(),
                    line_width: 1.0,
                },
            });
            let ended = gpu.end_pass();
            drawn.and(ended)?;
            let stats = context.rendering_stats();
            stats.num_draw_calls += 1;
            stats.total_draw_calls += 1;
            Ok(())
        }

        /// The variant of the program that reads `layout`'s planes, as GL ES
        /// external textures if `external`, and its geometry over `vertices`
        /// and `indices`. An external texture is one plane, which its sampler
        /// reads as RGB.
        fn program(
            gpu: &mut dyn Gpu,
            context: &mut Context,
            (layout, external): (PlaneLayout, bool),
            vertices: &Buffer,
            indices: &Buffer,
        ) -> Result<Program, GpuError> {
            let key = context.shader_key(&programs::VIDEO_FRAME, Uniforms::default(), ProjectionVariant::Mercator);
            let key = match layout {
                PlaneLayout::Rgba => key,
                PlaneLayout::Nv12 => key.with_define(programs::VIDEO_FRAME.define("VIDEO_CHROMA")),
                PlaneLayout::I420 => key
                    .with_define(programs::VIDEO_FRAME.define("VIDEO_CHROMA"))
                    .with_define(programs::VIDEO_FRAME.define("VIDEO_CR")),
            };
            let key = if external { key.with_define(programs::VIDEO_FRAME.define("EXTERNAL_u_plane0")) } else { key };
            let shader = context.shader(gpu, &key)?;
            let geometry = gpu.create_geometry(&GeometryDesc {
                shader,
                vertex_buffers: &[VertexBufferBinding {
                    layout: &self::layout(),
                    slice: BufferSlice { buffer: vertices.id(), offset: 0 },
                }],
                index_buffer: indices.id(),
            })?;
            Ok(Program { layout, external, shader, geometry: context.own(geometry, Vec::new()) })
        }
    }
}

#[cfg(not(target_family = "wasm"))]
use converter::VideoConverter;

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use std::borrow::Cow;

    use mln_gfx::video::CpuPlane;

    use super::converter::{chroma_size, tight_rows};
    use super::*;

    #[test]
    fn tight_rows_drop_the_padding_between_rows() {
        let plane = CpuPlane { data: vec![1, 2, 0, 3, 4, 0], stride: 3 };
        assert_eq!(&[1, 2, 3, 4], &*tight_rows(&plane, 2, 2).unwrap());
        let tight = CpuPlane { data: vec![1, 2, 3, 4], stride: 2 };
        assert!(matches!(tight_rows(&tight, 2, 2).unwrap(), Cow::Borrowed(_)));
    }

    #[test]
    fn a_plane_too_short_for_its_rows_is_invalid() {
        let cases = [CpuPlane { data: vec![0; 4], stride: 3 }, CpuPlane { data: vec![0; 8], stride: 1 }];
        for plane in cases {
            assert!(
                matches!(tight_rows(&plane, 2, 2), Err(ref e) if matches!(e.kind(), mln_gfx::gpu::GpuErrorKind::Invalid(_))),
                "{plane:?}"
            );
        }
    }

    #[test]
    fn chroma_planes_round_up_odd_sizes() {
        assert_eq!(Size::new(3, 2), chroma_size(Size::new(5, 4)));
    }
}
