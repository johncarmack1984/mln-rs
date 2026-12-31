//! A [`Gpu`] that draws nothing: it keeps what it makes and checks each call
//! as a backend does, so that the engine's tests see the lifecycle of what
//! the engine makes, without a device.
//!
//! A call that names a resource it doesn't have fails with
//! [`GpuError::UnknownId`], destroying a resource that live pipelines,
//! bindings or geometry were made of fails with [`GpuError::InUse`] (in
//! debug builds, as every backend's), and a pass, a draw or a flush out of
//! order fails with [`GpuError::Invalid`], as does a draw of a pipeline made for
//! attachments of other formats than its pass's, a pass that loads a depth
//! or stencil that the last pass into its texture discarded, whose draws
//! would test undefined values, or that draws into a depth and stencil
//! paired with another color ([`FakeGpu::pair_attachments`]). A readback
//! reads zeros. Buffers keep what
//! is written to them, for the tests to read ([`FakeGpu::buffer_bytes`]),
//! and it records each draw's scissor ([`FakeGpu::scissors`]).
//! It records the shaders it prepares and makes ([`FakeGpu::shader_calls`]),
//! and hands out a compile job for each it prepares, which reports where it
//! ran, where a test asks for them ([`FakeGpu::send_jobs_to`]), and a job
//! for each pipeline it prepares, which counts the jobs that ran by each
//! pass's beginning. A test can make every shader or pipeline fail to build
//! with an error ([`FakeGpu::fail_builds`]).

use std::any::Any;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::Sender;
use std::thread::ThreadId;

use mln_gfx::gpu::validation::{self, BufferInfo, Dependents, TextureInfo};
use mln_gfx::gpu::{
    BindGroupEntry, BindingsDesc, BindingsId, BufferDesc, BufferId, Caps, ClipDepthRange, CompileJob,
    DepthStencilAttachment, Draw, FramebufferOrigin, GeometryDesc, GeometryId, Gpu, GpuError, LoadOp, PassDesc,
    PipelineDesc, PipelineId, PipelineKey, ReadbackId, ResourceId, SamplerId, Scissor, ShaderId, ShaderKey, SlotMap,
    StencilClearMethod, StoreOp, TargetFormats, TextureCopy, TextureDesc, TextureFormat, TextureId, TextureRegion,
    Wait,
};
use mln_gfx::texture2d::SamplerState;
use mln_gfx::util_hash::{HashMap, HashSet};

/// The fake's capabilities: a WebGPU device's, which clears the stencil by
/// drawing.
const CAPS: Caps = Caps {
    buffer_offset_alignment: 256,
    max_texture_size: 8192,
    half_float_render_targets: true,
    clip_depth: ClipDepthRange::ZeroToOne,
    framebuffer_origin: FramebufferOrigin::TopLeft,
    stencil_clear: StencilClearMethod::Draw,
    cpu_rasterizer: false,
    max_line_width: 1.0,
    binds_vertex_buffers: false,
    shader_tile_clip: false,
    sample_counts: mln_gfx::gpu::SampleCounts::ONE.with(2).with(4),
};

/// What a [`FakeGpu`] can fail to build.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Build {
    Shaders,
    Pipelines,
}

/// A shader call of a [`FakeGpu`], with the key it named.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum ShaderCall {
    Prepare(ShaderKey),
    Create(ShaderKey),
    PreparePipeline(PipelineKey),
    CreatePipeline(PipelineKey),
    /// A pass began, once this many of the prepared pipelines' jobs ran.
    BeginPass(usize),
}

#[derive(Default)]
pub(crate) struct FakeGpu {
    /// Custom capabilities, if overridden from [`CAPS`].
    caps_override: Option<Caps>,
    /// The shader calls, in order.
    shader_calls: Vec<ShaderCall>,
    /// Each pass begun, with its label and depth/stencil attachment.
    passes: Vec<(String, Option<DepthStencilAttachment>)>,
    /// The scissor of each draw, with the index in `passes` of its pass.
    scissors: Vec<(usize, Scissor)>,
    /// Where each prepared shader's job reports the thread it ran on.
    jobs: Option<Sender<(ShaderKey, ThreadId)>>,
    /// Whether it prepares no shaders, as a backend that compiles them only
    /// as they're made.
    prepares_no_shaders: bool,
    /// Whether it prepares no pipelines, as a backend that compiles them only
    /// as they're made.
    prepares_no_pipelines: bool,
    /// How many of the prepared pipelines' jobs ran.
    pipeline_jobs_ran: Arc<AtomicUsize>,
    /// What fails to build from now on, and with what error.
    failing: Option<(Build, GpuError)>,
    buffers: SlotMap<BufferId, BufferInfo>,
    /// The bytes written to each buffer, zeros where nothing was.
    buffer_bytes: HashMap<BufferId, Vec<u8>>,
    pub(crate) next_texture_creation_error: Option<GpuError>,
    pub(crate) next_texture_write_error: Option<GpuError>,
    record_texture_writes: bool,
    texture_writes: Vec<(TextureId, TextureRegion, Vec<u8>)>,
    textures: SlotMap<TextureId, TextureInfo>,
    /// How many times the mips of each texture with mips were generated.
    mip_generations: HashMap<TextureId, usize>,
    samplers: SlotMap<SamplerId, ()>,
    shaders: SlotMap<ShaderId, ()>,
    /// How many shaders were made, destroyed ones too.
    shaders_made: usize,
    /// The attachments' formats that each pipeline was made for.
    pipelines: SlotMap<PipelineId, TargetFormats>,
    /// The shaders that a pipeline was made of.
    piped_shaders: HashSet<ShaderId>,
    bindings: SlotMap<BindingsId, ()>,
    /// The label of each bindings made, and whether a pipeline of its shader
    /// was made before it.
    bound: Vec<(String, bool)>,
    geometry: SlotMap<GeometryId, ()>,
    readbacks: SlotMap<ReadbackId, usize>,
    dependents: Dependents,
    in_pass: bool,
    /// The formats of the open pass's attachments.
    open_targets: Option<TargetFormats>,
    /// The depth and stencil attachment of the open pass.
    open_depth_stencil: Option<DepthStencilAttachment>,
    /// Whether the last pass into each depth texture discarded its depth,
    /// and its stencil.
    discarded: HashMap<TextureId, (bool, bool)>,
    /// The depth and stencil textures that passes draw into only with one
    /// color texture, by that color.
    paired: HashMap<TextureId, TextureId>,
    /// How many times [`Gpu::flush`] succeeded.
    flushes: usize,
}

#[cfg_attr(not(test), expect(dead_code, reason = "inspection hooks used by mln_engine's own unit tests"))]
impl FakeGpu {
    /// How many times [`Gpu::flush`] succeeded.
    pub(crate) fn flushes(&self) -> usize {
        self.flushes
    }

    /// Sets the capabilities reported by [`Gpu::caps`].
    pub(crate) fn set_caps(&mut self, caps: Caps) {
        self.caps_override = Some(caps);
    }

    /// Each pass begun, with its label and depth/stencil attachment.
    pub(crate) fn passes(&self) -> &[(String, Option<DepthStencilAttachment>)] {
        &self.passes
    }

    /// The scissor of each draw, with the index in [`passes`](Self::passes)
    /// of the pass it drew in.
    pub(crate) fn scissors(&self) -> &[(usize, Scissor)] {
        &self.scissors
    }

    /// Each live texture's info.
    pub(crate) fn textures(&self) -> impl Iterator<Item = &TextureInfo> {
        self.textures.values()
    }

    /// How many resources are live: made and not destroyed, readbacks
    /// included.
    pub(crate) fn live(&self) -> usize {
        self.buffers.len()
            + self.textures.len()
            + self.samplers.len()
            + self.shaders.len()
            + self.pipelines.len()
            + self.bindings.len()
            + self.geometry.len()
            + self.readbacks.len()
    }

    /// How many shaders were made, destroyed ones too.
    pub(crate) fn shaders_made(&self) -> usize {
        self.shaders_made
    }

    /// The shader calls made so far, in order.
    pub(crate) fn shader_calls(&self) -> &[ShaderCall] {
        &self.shader_calls
    }

    /// Makes it prepare no shaders from now on
    /// ([`Gpu::prepares_shaders`]).
    pub(crate) fn prepare_no_shaders(&mut self) {
        self.prepares_no_shaders = true;
    }

    /// Makes every build of `what` fail with `error` from now on.
    pub(crate) fn fail_builds(&mut self, what: Build, error: GpuError) {
        self.failing = Some((what, error));
    }

    /// Makes it prepare no pipelines from now on
    /// ([`Gpu::prepares_pipelines`]).
    pub(crate) fn prepare_no_pipelines(&mut self) {
        self.prepares_no_pipelines = true;
    }

    /// Hands out a job for each shader prepared from now on, which sends
    /// its key and the thread it runs on to `jobs`.
    pub(crate) fn send_jobs_to(&mut self, jobs: Sender<(ShaderKey, ThreadId)>) {
        self.jobs = Some(jobs);
    }

    /// The bytes of `buffer`, as its writes left them.
    pub(crate) fn buffer_bytes(&self, buffer: BufferId) -> Option<&[u8]> {
        self.buffer_bytes.get(&buffer).map(Vec::as_slice)
    }

    /// The label of each bindings made, and whether a pipeline of its shader
    /// was made before it, in the order they were made.
    pub(crate) fn bound(&self) -> &[(String, bool)] {
        &self.bound
    }

    /// Makes passes draw into `depth_stencil` only with `color`, as into
    /// the attachments of a framebuffer made elsewhere, such as a window's.
    pub(crate) fn pair_attachments(&mut self, color: TextureId, depth_stencil: TextureId) {
        self.paired.insert(depth_stencil, color);
    }

    /// How many times the mips of `texture` were generated, `None` for a
    /// texture without mips.
    pub(crate) fn mip_generations(&self, texture: TextureId) -> Option<usize> {
        self.mip_generations.get(&texture).copied()
    }

    /// Starts recording every successful [`Gpu::write_texture`] call.
    pub(crate) fn record_texture_writes(&mut self) {
        self.record_texture_writes = true;
    }

    /// Takes the texture writes recorded since the last call.
    pub(crate) fn take_texture_writes(&mut self) -> Vec<(TextureId, TextureRegion, Vec<u8>)> {
        std::mem::take(&mut self.texture_writes)
    }
}

impl FakeGpu {
    /// The error of a build of `what`, if it fails.
    fn build_failure(&self, what: Build) -> Result<(), GpuError> {
        match &self.failing {
            Some((failing, error)) if *failing == what => Err(error.clone()),
            _ => Ok(()),
        }
    }

    fn buffer(&self, buffer: BufferId) -> Result<BufferInfo, GpuError> {
        self.buffers.require(buffer).copied()
    }

    fn texture(&self, texture: TextureId) -> Result<TextureInfo, GpuError> {
        self.textures.require(texture).copied()
    }

    fn shader(&self, shader: ShaderId) -> Result<(), GpuError> {
        self.shaders.check(shader)
    }

    fn outside_pass(&self, call: &str) -> Result<(), GpuError> {
        if self.in_pass {
            return Err(validation::open_pass(call));
        }
        Ok(())
    }
}

impl Gpu for FakeGpu {
    fn caps(&self) -> &Caps {
        self.caps_override.as_ref().unwrap_or(&CAPS)
    }

    fn create_buffer(&mut self, desc: &BufferDesc<'_>) -> Result<BufferId, GpuError> {
        let size = desc.size.next_multiple_of(4);
        let buffer = self.buffers.insert(BufferInfo { usage: desc.usage, size });
        self.buffer_bytes.insert(buffer, vec![0; size as usize]);
        Ok(buffer)
    }

    fn write_buffer(&mut self, buffer: BufferId, offset: u64, data: &[u8]) -> Result<(), GpuError> {
        validation::check_write(offset, data.len(), self.buffer(buffer)?.size)?;
        if let Some(bytes) = self.buffer_bytes.get_mut(&buffer) {
            let offset = offset as usize;
            bytes[offset..offset + data.len()].copy_from_slice(data);
        }
        Ok(())
    }

    fn create_texture(&mut self, desc: &TextureDesc<'_>) -> Result<TextureId, GpuError> {
        if let Some(error) = self.next_texture_creation_error.take() {
            return Err(error);
        }
        validation::check_mips(desc)?;
        let sample_count = validation::check_samples(desc, self.caps().sample_counts)?;
        let texture = self.textures.insert(TextureInfo {
            format: Some(desc.format),
            size: desc.size,
            usage: desc.usage,
            sample_count,
        });
        if desc.mipmapped {
            self.mip_generations.insert(texture, 0);
        }
        Ok(texture)
    }

    fn write_texture(&mut self, texture: TextureId, region: TextureRegion, data: &[u8]) -> Result<(), GpuError> {
        if let Some(error) = self.next_texture_write_error.take() {
            return Err(error);
        }
        let info = self.texture(texture)?;
        let format = info.format.ok_or_else(|| GpuError::Invalid("a texture without a format".to_owned()))?;
        let expected = region.bytes_per_row(info.size, format)? * region.size.height as usize;
        if data.len() != expected {
            return Err(GpuError::Invalid(format!("{} bytes for a region of {expected}", data.len())));
        }
        if self.record_texture_writes {
            self.texture_writes.push((texture, region, data.to_vec()));
        }
        Ok(())
    }

    fn write_texture_from_gpu(
        &mut self,
        texture: TextureId,
        _source: &mln_gfx::gpu::GpuImage,
        _regions: &[TextureCopy],
    ) -> Result<(), GpuError> {
        self.outside_pass("write_texture_from_gpu")?;
        self.texture(texture)?;
        if let Some(error) = self.next_texture_write_error.take() {
            return Err(error);
        }
        Ok(())
    }

    fn generate_mipmaps(&mut self, texture: TextureId) -> Result<(), GpuError> {
        self.outside_pass("generate_mipmaps")?;
        self.texture(texture)?;
        let generations = self
            .mip_generations
            .get_mut(&texture)
            .ok_or_else(|| GpuError::Invalid("generating the mips of a texture without them".to_owned()))?;
        *generations += 1;
        Ok(())
    }

    fn create_sampler(&mut self, _state: SamplerState) -> Result<SamplerId, GpuError> {
        Ok(self.samplers.insert(()))
    }

    fn create_shader(&mut self, key: &ShaderKey) -> Result<ShaderId, GpuError> {
        self.shader_calls.push(ShaderCall::Create(key.clone()));
        self.build_failure(Build::Shaders)?;
        self.shaders_made += 1;
        Ok(self.shaders.insert(()))
    }

    fn prepares_shaders(&self) -> bool {
        !self.prepares_no_shaders
    }

    fn prepares_pipelines(&self) -> bool {
        !self.prepares_no_pipelines
    }

    fn prepare_pipeline(&mut self, desc: &PipelineDesc<'_>) -> Option<CompileJob> {
        self.shader_calls.push(ShaderCall::PreparePipeline(desc.to_key()));
        let ran = Arc::clone(&self.pipeline_jobs_ran);
        Some(Box::new(move || {
            ran.fetch_add(1, Ordering::Relaxed);
        }))
    }

    fn prepare_shader(&mut self, key: &ShaderKey) -> Option<CompileJob> {
        self.shader_calls.push(ShaderCall::Prepare(key.clone()));
        let jobs = self.jobs.clone()?;
        let key = key.clone();
        Some(Box::new(move || {
            let _ = jobs.send((key, std::thread::current().id()));
        }))
    }

    fn create_pipeline(&mut self, desc: &PipelineDesc<'_>) -> Result<PipelineId, GpuError> {
        self.shader(desc.shader)?;
        self.shader_calls.push(ShaderCall::CreatePipeline(desc.to_key()));
        self.build_failure(Build::Pipelines)?;
        self.piped_shaders.insert(desc.shader);
        Ok(self.dependents.insert_pipeline(&mut self.pipelines, desc.shader, desc.targets))
    }

    fn create_bindings(&mut self, desc: &BindingsDesc<'_>) -> Result<BindingsId, GpuError> {
        self.shader(desc.shader)?;
        for entry in desc.entries {
            match *entry {
                BindGroupEntry::Buffer { buffer, .. } => drop(self.buffer(buffer)?),
                BindGroupEntry::Texture { texture, sampler, .. } => {
                    self.texture(texture)?;
                    self.samplers.check(sampler)?;
                }
            }
        }
        self.bound.push((desc.label.to_owned(), self.piped_shaders.contains(&desc.shader)));
        Ok(self.dependents.insert_bindings(&mut self.bindings, desc, ()))
    }

    fn create_geometry(&mut self, desc: &GeometryDesc<'_>) -> Result<GeometryId, GpuError> {
        self.shader(desc.shader)?;
        for binding in desc.vertex_buffers {
            self.buffer(binding.slice.buffer)?;
        }
        self.buffer(desc.index_buffer)?;
        Ok(self.dependents.insert_geometry(&mut self.geometry, desc, ()))
    }

    fn destroy(&mut self, resource: ResourceId) -> Result<(), GpuError> {
        self.dependents.destroy(resource)?;
        match resource {
            ResourceId::Buffer(id) => {
                self.buffers.remove(id);
                self.buffer_bytes.remove(&id);
            }
            ResourceId::Texture(id) => {
                self.textures.remove(id);
                self.mip_generations.remove(&id);
                self.discarded.remove(&id);
            }
            ResourceId::Sampler(id) => drop(self.samplers.remove(id)),
            ResourceId::Shader(id) => drop(self.shaders.remove(id)),
            ResourceId::Pipeline(id) => drop(self.pipelines.remove(id)),
            ResourceId::Bindings(id) => drop(self.bindings.remove(id)),
            ResourceId::Geometry(id) => drop(self.geometry.remove(id)),
            ResourceId::Readback(id) => drop(self.readbacks.remove(id)),
        }
        Ok(())
    }

    fn begin_pass(&mut self, desc: &PassDesc<'_>) -> Result<(), GpuError> {
        self.outside_pass("begin_pass")?;
        self.shader_calls.push(ShaderCall::BeginPass(self.pipeline_jobs_ran.load(Ordering::Relaxed)));
        let color = desc.color.map(|color| self.texture(color.texture)).transpose()?;
        let depth = desc.depth_stencil.map(|depth| self.texture(depth.texture)).transpose()?;
        if color.is_none() && depth.is_none() {
            return Err(GpuError::Invalid("a pass without attachments".to_owned()));
        }
        let targets = validation::check_pass(desc, &|id| self.textures.get(id).copied())?.targets;
        if let Some(attachment) = desc.depth_stencil
            && let Some(&paired) = self.paired.get(&attachment.texture)
            && desc.color.is_none_or(|color| color.texture != paired)
        {
            return Err(GpuError::Invalid(format!("{}: a depth and stencil with another color", desc.label)));
        }
        if let (Some(attachment), Some(info)) = (desc.depth_stencil, depth) {
            let (depth, stencil) = self.discarded.get(&attachment.texture).copied().unwrap_or_default();
            let has_stencil = info.format.is_some_and(TextureFormat::has_stencil);
            if depth && attachment.depth == LoadOp::Load || has_stencil && stencil && attachment.stencil == LoadOp::Load
            {
                return Err(GpuError::Invalid(format!(
                    "{}: loads a depth or stencil that the last pass discarded",
                    desc.label
                )));
            }
        }
        self.in_pass = true;
        self.open_targets = targets;
        self.open_depth_stencil = desc.depth_stencil;
        self.passes.push((desc.label.to_owned(), desc.depth_stencil));
        Ok(())
    }

    fn draw(&mut self, draw: &Draw) -> Result<(), GpuError> {
        if !self.in_pass {
            return Err(validation::no_pass("a draw"));
        }
        let made_for = *self.pipelines.require(draw.pipeline)?;
        if self.open_targets != Some(made_for) {
            let open = self.open_targets;
            return Err(GpuError::Invalid(format!("a pipeline for {made_for:?} in a pass over {open:?}")));
        }
        self.bindings.check(draw.bindings)?;
        self.geometry.check(draw.geometry)?;
        self.scissors.push((self.passes.len().saturating_sub(1), draw.dynamic.scissor));
        Ok(())
    }

    fn lend(&mut self, f: &mut dyn FnMut(&mut dyn Any)) -> Result<(), GpuError> {
        f(&mut ());
        Ok(())
    }

    fn end_pass(&mut self) -> Result<(), GpuError> {
        if !self.in_pass {
            return Err(validation::no_pass("end_pass"));
        }
        self.in_pass = false;
        if let Some(attachment) = self.open_depth_stencil.take() {
            let discarded = (attachment.depth_store == StoreOp::Discard, attachment.stencil_store == StoreOp::Discard);
            self.discarded.insert(attachment.texture, discarded);
        }
        Ok(())
    }

    fn flush(&mut self, _wait: Wait) -> Result<(), GpuError> {
        self.outside_pass("flush")?;
        self.flushes += 1;
        Ok(())
    }

    fn read_texture(&mut self, texture: TextureId, region: TextureRegion) -> Result<ReadbackId, GpuError> {
        self.outside_pass("read_texture")?;
        let readback = validation::check_readback(self.textures.get(texture).copied(), region)?;
        Ok(self.readbacks.insert(readback.len()))
    }

    fn take_readback(&mut self, readback: ReadbackId, _wait: Wait) -> Result<Option<Vec<u8>>, GpuError> {
        let len = self.readbacks.take(readback)?;
        Ok(Some(vec![0; len]))
    }
}
