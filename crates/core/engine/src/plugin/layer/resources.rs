//! Plugin resource decode, paint resource, and GPU resource builder adapters.

use std::rc::Rc;
use std::sync::{Arc, Weak};

use mln_gfx::{Rgba, Size};
use mln_plugin::backend::{
    LoadedResourceHandle, PaintResourcesBackend, ResourceBuilderBackend, ResourceDecodeCxBackend, ResourcesBackend,
    WeakResourceHandle,
};
use mln_plugin::{
    Color as PluginColor, DecodedImage as PluginDecodedImage, Error as PluginError, Frame as PluginFrame,
    GroundHeights as PluginGroundHeights, ImageAlpha, IndexBuffer as PluginIndexBuffer, LoadedResource,
    Mesh as PluginMesh, MeshDesc as PluginMeshDesc, PaintAttributes as PluginPaintAttributes, PointI16, ResourceId,
    Result as PluginResult, SamplerState, Target as PluginTarget, Texture as PluginTexture, TextureChannelType,
    TextureFormat, TextureSlot as PluginTextureSlot, TileId, VertexBinding as PluginVertexBinding,
    VertexBuffer as PluginVertexBuffer, WeakResource,
};

use super::convert::{
    EngineGroundHeights, EngineIndexBuffer, EngineMesh, EngineTarget, EngineTexture, EngineVertexBuffer,
    convert_vertex_binding, downcast_ground_heights_mut, downcast_index_buffer, downcast_mesh,
    downcast_paint_attributes, downcast_program, downcast_target, downcast_texture, downcast_vertex_buffer,
    to_channel_type, to_color_mode, to_cull_face_mode, to_draw_mode, to_draw_range, to_projection_variant, to_sampler,
    to_texture_format, to_texture_slot, unwrapped_tile_id,
};
use crate::draw::ground::{FrameGround, GroundHeights, height_binding};
use crate::draw::{DrawRange, MeshDesc, Resources, Textures, Uniforms};
use crate::layer::layer_resource::{DecodedResource, LayerResource, PaintResources, ResourceDecodeBuilder};
use crate::plugin::program::{create_program, resolve_attribute_name};

#[derive(Debug)]
pub(super) struct EngineWeakResource {
    pub(super) weak: Weak<LayerResource>,
}

impl WeakResourceHandle for EngineWeakResource {
    fn is_alive(&self) -> bool {
        self.weak.strong_count() > 0
    }
}

#[derive(Debug)]
pub(super) struct EngineLoadedResource {
    pub(super) id: ResourceId,
    pub(super) inner: Arc<DecodedResource>,
    pub(super) resource: Weak<LayerResource>,
}

impl LoadedResourceHandle for EngineLoadedResource {
    fn id(&self) -> ResourceId {
        self.id
    }

    fn buffer_count(&self) -> usize {
        self.inner.buffers.len()
    }

    fn buffer(&self, index: usize) -> Option<&[u8]> {
        self.inner.buffers.get(index).map(|b| b.bytes.as_slice())
    }

    fn image_count(&self) -> usize {
        self.inner.images.len()
    }

    fn image(&self, index: usize) -> Option<PluginDecodedImage<'_>> {
        let img = self.inner.images.get(index)?;
        Some(PluginDecodedImage {
            width: img.width,
            height: img.height,
            alpha: if img.premultiplied { ImageAlpha::Premultiplied } else { ImageAlpha::Straight },
            pixels: &img.pixels,
        })
    }

    fn downgrade(&self) -> PluginResult<WeakResource> {
        Ok(WeakResource::from_handle(self.id, Arc::new(EngineWeakResource { weak: Weak::clone(&self.resource) })))
    }
}

pub(super) struct EngineResourceDecodeCx<'a> {
    pub(super) kind: u32,
    pub(super) url: &'a str,
    pub(super) bytes: &'a [u8],
}

impl ResourceDecodeCxBackend for EngineResourceDecodeCx<'_> {
    fn kind(&self) -> u32 {
        self.kind
    }

    fn url(&self) -> &str {
        self.url
    }

    fn bytes(&self) -> &[u8] {
        self.bytes
    }
}

pub(super) struct EngineResourceBuilder<'a> {
    pub(super) out: &'a mut ResourceDecodeBuilder,
}

impl ResourceBuilderBackend for EngineResourceBuilder<'_> {
    fn set_layout(&mut self, bytes: &[u8]) -> PluginResult<()> {
        self.out.set_layout(bytes);
        Ok(())
    }

    fn add_buffer(&mut self, bytes: &[u8]) -> PluginResult<usize> {
        Ok(self.out.add_buffer(bytes))
    }

    fn add_encoded_image(&mut self, bytes: &[u8], alpha: ImageAlpha) -> PluginResult<usize> {
        let premultiplied = match alpha {
            ImageAlpha::Premultiplied => true,
            ImageAlpha::Straight => false,
        };
        Ok(self.out.add_encoded_image(bytes, premultiplied))
    }
}

pub(super) struct EngineResources<'r, 'a> {
    pub(super) inner: &'r mut Resources<'a>,
}

impl ResourcesBackend for EngineResources<'_, '_> {
    fn create_program(&mut self, desc: &mln_plugin::ProgramDesc<'_>) -> PluginResult<mln_plugin::Program> {
        create_program(desc)
    }

    fn create_ground_heights(&mut self) -> PluginResult<PluginGroundHeights> {
        Ok(PluginGroundHeights::from_handle(Box::new(EngineGroundHeights { inner: GroundHeights::default() })))
    }

    fn create_vertices(&mut self, bytes: &[u8], vertex_count: usize, stride: u32) -> PluginResult<PluginVertexBuffer> {
        if stride == 0 {
            return Err(PluginError::invalid_argument("stride must not be zero"));
        }
        let expected = vertex_count
            .checked_mul(stride as usize)
            .ok_or_else(|| PluginError::invalid_argument("vertex_count * stride overflow"))?;
        if bytes.len() != expected {
            return Err(PluginError::invalid_argument(format!(
                "vertex bytes length {} does not match vertex_count ({vertex_count}) * stride ({stride})",
                bytes.len()
            )));
        }
        let buf = self.inner.vertices(bytes);
        Ok(PluginVertexBuffer::from_handle(Box::new(EngineVertexBuffer { inner: buf })))
    }

    fn create_dynamic_vertices(
        &mut self,
        bytes: &[u8],
        vertex_count: usize,
        stride: u32,
    ) -> PluginResult<PluginVertexBuffer> {
        if stride == 0 {
            return Err(PluginError::invalid_argument("stride must not be zero"));
        }
        let expected = vertex_count
            .checked_mul(stride as usize)
            .ok_or_else(|| PluginError::invalid_argument("vertex_count * stride overflow"))?;
        if bytes.len() != expected {
            return Err(PluginError::invalid_argument(format!(
                "vertex bytes length {} does not match vertex_count ({vertex_count}) * stride ({stride})",
                bytes.len()
            )));
        }
        let buf = self.inner.dynamic_vertices(bytes);
        Ok(PluginVertexBuffer::from_handle(Box::new(EngineVertexBuffer { inner: buf })))
    }

    fn update_vertices(&mut self, buffer: &PluginVertexBuffer, bytes: &[u8]) -> bool {
        let Ok(vb) = downcast_vertex_buffer(buffer) else {
            return false;
        };
        self.inner.update_vertices(vb, bytes)
    }

    fn create_indexes(&mut self, indexes: &[u16]) -> PluginResult<PluginIndexBuffer> {
        let buf = self.inner.indexes(indexes);
        Ok(PluginIndexBuffer::from_handle(Box::new(EngineIndexBuffer { inner: buf })))
    }

    fn quad_indexes(&mut self) -> PluginResult<PluginIndexBuffer> {
        let buf = self.inner.quad_indexes();
        Ok(PluginIndexBuffer::from_handle(Box::new(EngineIndexBuffer { inner: buf })))
    }

    fn create_texture(&mut self, format: TextureFormat, sampler: SamplerState) -> PluginResult<PluginTexture> {
        let tex = self.inner.texture(to_texture_format(format), to_sampler(sampler));
        Ok(PluginTexture::from_handle(Box::new(EngineTexture { inner: tex })))
    }

    fn write_texture(&mut self, texture: &PluginTexture, data: &[u8], width: u32, height: u32) -> PluginResult<()> {
        let tex = downcast_texture(texture)?;
        self.inner
            .write_texture(tex, data, Size::new(width, height))
            .map_err(|e| PluginError::native(format!("write_texture failed: {e}")))
    }

    fn write_texture_region(
        &mut self,
        texture: &PluginTexture,
        data: &[u8],
        x: u32,
        y: u32,
        width: u32,
        height: u32,
    ) -> PluginResult<()> {
        let tex = downcast_texture(texture)?;
        self.inner
            .write_texture_region(tex, data, x, y, Size::new(width, height))
            .map_err(|e| PluginError::native(format!("write_texture_region failed: {e}")))
    }

    fn create_target(
        &mut self,
        width: u32,
        height: u32,
        channel_type: TextureChannelType,
        clear_color: PluginColor,
    ) -> PluginResult<PluginTarget> {
        let clear = Rgba::new(clear_color.r, clear_color.g, clear_color.b, clear_color.a);
        let target = self.inner.target(Size::new(width, height), to_channel_type(channel_type), clear);
        Ok(PluginTarget::from_handle(Box::new(EngineTarget { inner: target })))
    }

    fn target_set_size(&mut self, target: &PluginTarget, width: u32, height: u32) -> PluginResult<()> {
        let target = downcast_target(target)?;
        target.set_size(self.inner, Size::new(width, height));
        Ok(())
    }

    fn target_holds(&self, target: &PluginTarget) -> bool {
        let Ok(target) = downcast_target(target) else {
            return false;
        };
        target.holds(self.inner)
    }

    fn create_mesh(&mut self, desc: &PluginMeshDesc<'_>) -> PluginResult<PluginMesh> {
        let program = downcast_program(desc.program)?;
        let variant = to_projection_variant(desc.projection_variant);
        let color_mode = to_color_mode(desc.color_mode);
        let cull_face_mode = to_cull_face_mode(desc.cull_face_mode);
        let mode = to_draw_mode(desc.draw_mode);
        let indexes = downcast_index_buffer(desc.indexes)?.clone();

        let mut vertices = Vec::with_capacity(desc.vertex_bindings.len() + 1);
        for binding in desc.vertex_bindings {
            vertices.push(convert_vertex_binding(program, binding)?);
        }

        let mut instances = if desc.instance_bindings.is_empty() {
            None
        } else {
            let mut inst = Vec::with_capacity(desc.instance_bindings.len() + 1);
            for binding in desc.instance_bindings {
                inst.push(convert_vertex_binding(program, binding)?);
            }
            Some(inst)
        };

        let mut uniforms = Uniforms::default();
        if let Some(paint) = desc.paint_attributes {
            let paint = downcast_paint_attributes(paint)?;
            uniforms = paint.uniforms;
            if let Some(ref paint_binding) = paint.vertices {
                if let Some(ref mut inst) = instances {
                    inst.push(paint_binding.clone());
                } else {
                    vertices.push(paint_binding.clone());
                }
            }
        }

        let mut shader = self.inner.shader_key(program, uniforms, variant);
        for &define in desc.extra_defines {
            if !define.is_empty() {
                let (name, value) = define.split_once('=').unwrap_or((define, ""));
                shader = shader
                    .with_named_define(name, value)
                    .map_err(|error| PluginError::invalid_argument(format!("mesh_desc.extra_defines: {error}")))?;
            }
        }

        let ranges: Vec<DrawRange> = desc.ranges.iter().copied().map(to_draw_range).collect();

        let mut textures = Textures::default();
        for &(slot, texture) in desc.textures {
            if textures[to_texture_slot(slot)?].replace(downcast_texture(texture)?.clone()).is_some() {
                return Err(PluginError::invalid_argument(format!(
                    "mesh_desc.textures binds slot {} twice",
                    slot.get()
                )));
            }
        }

        let mesh = self.inner.mesh(MeshDesc {
            shader,
            color_mode,
            cull_face_mode,
            mode,
            vertices,
            vertex_count: desc.vertex_count,
            instances,
            indexes,
            ranges,
            textures,
        });
        Ok(PluginMesh::from_handle(Box::new(EngineMesh { inner: mesh })))
    }

    fn mesh_set_texture(
        &mut self,
        mesh: &PluginMesh,
        slot: PluginTextureSlot,
        texture: Option<&PluginTexture>,
    ) -> PluginResult<()> {
        let slot = to_texture_slot(slot)?;
        let mesh = downcast_mesh(mesh)?;
        let tex = texture.map(downcast_texture).transpose()?;
        mesh.set_texture(self.inner, slot, tex);
        Ok(())
    }

    fn mesh_set_sampler(
        &mut self,
        mesh: &PluginMesh,
        slot: PluginTextureSlot,
        sampler: SamplerState,
    ) -> PluginResult<()> {
        let slot = to_texture_slot(slot)?;
        let mesh = downcast_mesh(mesh)?;
        mesh.set_sampler(self.inner, slot, Some(to_sampler(sampler)));
        Ok(())
    }

    fn mesh_set_paint(&mut self, mesh: &PluginMesh, paint: &PluginPaintAttributes) -> PluginResult<()> {
        let mesh = downcast_mesh(mesh)?;
        let paint = downcast_paint_attributes(paint)?;
        if let Some(ref binding) = paint.vertices {
            mesh.set_paint(self.inner, binding);
        }
        Ok(())
    }

    fn mesh_bind_vertices(&mut self, mesh: &PluginMesh, binding: &PluginVertexBinding<'_>) -> PluginResult<()> {
        let mesh = downcast_mesh(mesh)?;
        let converted = convert_vertex_binding(mesh.program(), binding)?;
        mesh.bind_vertices(self.inner, &converted);
        Ok(())
    }

    fn apply_ground_heights(
        &mut self,
        heights: &mut PluginGroundHeights,
        mesh: &PluginMesh,
        frame: PluginFrame<'_>,
        tile_id: TileId,
        attribute_name: &str,
        centers: &[PointI16],
    ) -> PluginResult<()> {
        let heights = downcast_ground_heights_mut(heights)?;
        let mesh = downcast_mesh(mesh)?;
        let static_attr = resolve_attribute_name(mesh.program(), attribute_name)?;
        let tile = unwrapped_tile_id(tile_id)?;
        let Some(token) = frame.backend().ground_token() else {
            return Ok(());
        };
        let Some(ground) = token.downcast_ref::<Rc<FrameGround>>() else {
            return Err(PluginError::invalid_argument("frame does not belong to the mln_engine host"));
        };
        if let Some(vb) = heights.stand(self.inner, ground, tile, centers.iter().map(|c| [c.x, c.y])) {
            let binding = height_binding(&vb, static_attr);
            // `set_paint` binds into `instance_attributes` on instanced meshes
            // and `vertex_attributes` otherwise, matching `fill_extrusion`.
            mesh.set_paint(self.inner, &binding);
        }
        Ok(())
    }
}

pub(super) struct EnginePaintResources<'a>(pub(super) &'a PaintResources);

impl PaintResourcesBackend for EnginePaintResources<'_> {
    fn paint_resource(&self, paint_slot: u32) -> Option<LoadedResource> {
        let resource = self.0.get(paint_slot)?;
        let (id, inner) = resource.loaded()?;
        Some(LoadedResource::from_handle(Box::new(EngineLoadedResource {
            id: ResourceId(id),
            inner,
            resource: Arc::downgrade(resource),
        })))
    }
}
