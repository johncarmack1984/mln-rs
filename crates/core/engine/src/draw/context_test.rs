use std::cell::Cell;

use mln_gfx::gpu::GpuError;

use super::Builds;
use crate::draw::indexes::DrawIndexes;
use crate::draw::range::DrawRange;
use crate::draw::vertices::Vertices;
use crate::layer::RasterLayoutVertex;
use crate::tests::with_context;

// Stored vertices free their CPU copy once they are in a buffer.
#[test]
fn stored_vertices_free_their_data_once_they_have_a_buffer() {
    with_context(|gpu, context| {
        let vertices = context.add_vertices(vec![[1i16, 2], [3, 4]]);
        assert!(context.vertices(&vertices).is_some_and(|stored| stored.needs_upload() && stored.bytes().len() == 8));

        context.upload_vertices(gpu, &vertices).expect("uploads").expect("a buffer");
        assert!(context.vertices(&vertices).is_some_and(|stored| !stored.needs_upload() && stored.bytes().is_empty()));
        assert_eq!(vertices.count(), 2);
    });
}

// Dynamic vertices take updates of as many vertices of their type, which
// the next upload writes over their buffer, counted as a buffer update, and
// which the draws that bind them bind again.
#[test]
fn dynamic_vertices_take_updates_of_as_many_vertices() {
    with_context(|gpu, context| {
        let typed = context.add_dynamic_vertices(&[[1i16, 2], [3, 4]]);
        let vertices = typed.clone();
        let buffer = context.upload_vertices(gpu, &vertices).expect("uploads").expect("a buffer");
        assert!(context.vertices(&vertices).is_some_and(|stored| !stored.needs_upload()));

        assert!(!context.update_vertices(&typed, &[[5i16, 6]]), "another count");
        assert!(context.update_vertices(&typed, &[[5i16, 6], [7, 8]]));
        assert!(context.vertices(&vertices).is_some_and(|stored| stored.bytes()
            == bytemuck::cast_slice::<i16, u8>(&[5, 6, 7, 8])
            && stored.needs_upload()));
        let before = context.rendering_stats().clone();
        let rewritten = context.upload_vertices(gpu, &vertices).expect("uploads").expect("a buffer");
        assert_eq!(buffer, rewritten);
        let after = context.rendering_stats().clone();
        assert_eq!(after.vertex_update_bytes, before.vertex_update_bytes + 8);
        assert_eq!(after.buffer_updates, before.buffer_updates + 1);
        assert_eq!(after.num_vertex_buffers, before.num_vertex_buffers);
        assert!(context.vertices(&vertices).is_some_and(|stored| !stored.needs_upload()));

        // An upload without an update writes nothing.
        context.upload_vertices(gpu, &vertices).expect("uploads");
        assert_eq!(context.rendering_stats().buffer_updates, after.buffer_updates);
        assert_eq!(vertices.count(), 2);
    });
}

// An upload after updates of dynamic vertices leaves their buffer holding the
// last update, writing only the bounding span of bytes that changed since it
// last wrote them in a single write; an update that changes none needs no upload.
#[test]
fn dynamic_vertices_write_only_what_changed() {
    use mln_gfx::gpu::Gpu as _;

    let mut gpu = crate::tests::fake_gpu::FakeGpu::default();
    let mut context = crate::draw::context::Context::new(*gpu.caps());
    let mut vertices = vec![[0u32; 4]; 2048];
    let typed = context.add_dynamic_vertices(&vertices);
    let buffer = context.upload_vertices(&mut gpu, &typed).expect("uploads").expect("a buffer");
    let size = size_of_val(vertices.as_slice()) as u64;

    // The vertices each update changes, whether an upload follows it, and
    // the writes that upload makes: two updates combined into one span before
    // upload, a small middle span, and an unchanged update.
    let updates: [(&[usize], bool, u64); 4] =
        [(&[100, 1000], false, 0), (&[100, 107, 300], true, 1), (&[500, 505], true, 1), (&[], true, 0)];
    for (changed, upload, writes) in updates {
        for &index in changed {
            vertices[index][index % 4] += 1;
        }
        assert!(context.update_vertices(&typed, &vertices));
        if !upload {
            continue;
        }
        assert_eq!(context.vertices(&typed).is_some_and(Vertices::needs_upload), !changed.is_empty());
        let before = context.rendering_stats().clone();
        context.upload_vertices(&mut gpu, &typed).expect("uploads");
        let after = context.rendering_stats();
        let written = after.vertex_update_bytes - before.vertex_update_bytes;
        assert!(written < size, "{written} bytes written of {size} for {changed:?}");
        assert_eq!(after.buffer_updates - before.buffer_updates, writes, "{changed:?}");
        assert_eq!(gpu.buffer_bytes(buffer), Some(bytemuck::cast_slice(&vertices)), "{changed:?}");
    }

    // The last byte of vertices whose bytes end inside a 4-byte word.
    let mut odd = vec![[0u8; 3]; 101];
    let typed = context.add_dynamic_vertices(&odd);
    let buffer = context.upload_vertices(&mut gpu, &typed).expect("uploads").expect("a buffer");
    odd[100][2] = 1;
    assert!(context.update_vertices(&typed, &odd));
    context.upload_vertices(&mut gpu, &typed).expect("uploads");
    let bytes: &[u8] = bytemuck::cast_slice(&odd);
    assert_eq!(gpu.buffer_bytes(buffer).map(|written| &written[..bytes.len()]), Some(bytes));

    context.tear_down(&mut gpu);
}

// After a submission that failed, which may have dropped the writes before
// it, the next upload of dynamic vertices writes all of them, though their
// update changes none.
#[test]
fn dynamic_vertices_write_all_again_after_a_failed_submission() {
    with_context(|gpu, context| {
        let vertices = [[1u32; 4]; 8];
        let typed = context.add_dynamic_vertices(&vertices);
        context.upload_vertices(gpu, &typed).expect("uploads");
        context.write_dynamic_vertices_again();
        assert!(context.update_vertices(&typed, &vertices));
        let before = context.rendering_stats().vertex_update_bytes;
        context.upload_vertices(gpu, &typed).expect("uploads");
        assert_eq!(context.rendering_stats().vertex_update_bytes - before, size_of_val(&vertices) as u64);
    });
}

// A draw that binds vertices writes their update in its next upload, however
// soon after its last upload the update comes.
#[test]
fn a_draw_writes_an_update_of_the_vertices_it_binds() {
    use mln_gfx::{AttributeDataType, ColorMode, CullFaceMode, DrawMode};

    use crate::draw::objects::{DrawGeometry, Mesh, Textures};
    use crate::draw::vertex_attribute::{SharedAttribute, Uniforms, VertexAttributeArray};

    with_context(|gpu, context| {
        let variant = mln_gfx::projection_variant::ProjectionVariant::Mercator;
        let shader = context.shader_key(&crate::shaders::programs::CLIPPING_MASK, Uniforms::default(), variant);
        let vertex = |x: i16| RasterLayoutVertex { a1: [x, x], a2: [0, 0] };
        let typed = context.add_dynamic_vertices(&[vertex(0), vertex(1), vertex(2)]);
        let stride = size_of::<RasterLayoutVertex>() as u32;
        let mut attrs = VertexAttributeArray::new();
        attrs.set_shared("pos", SharedAttribute::new(typed.clone(), AttributeDataType::Short2, 0, stride));
        let geometry = DrawGeometry {
            vertices: attrs,
            vertex_count: 3,
            mode: DrawMode::Triangles(),
            indexes: DrawIndexes::new(vec![0, 1, 2]),
            ranges: vec![DrawRange::indexes(0)],
            instances: None,
        };
        let mesh = Mesh::new(
            context,
            shader,
            ColorMode::alpha_blended(),
            CullFaceMode::disabled(),
            geometry,
            Textures::default(),
        );
        mesh.upload(gpu, context);
        let uploaded = context.rendering_stats().buffer_updates;

        for x in 3..6 {
            assert!(context.update_vertices(&typed, &[vertex(x), vertex(x), vertex(x)]));
            mesh.upload(gpu, context);
            assert!(context.vertices(&typed).is_some_and(|stored| !stored.needs_upload()), "{x}");
            assert_eq!(context.rendering_stats().buffer_updates, uploaded + x as u64 - 2, "{x}");
        }
        // Without an update, an upload writes nothing.
        mesh.upload(gpu, context);
        assert_eq!(context.rendering_stats().buffer_updates, uploaded + 3);
    });
}

// What draws share stays in the context's stores while a handle to it lasts,
// and goes once the last one drops and the context destroys what the
// renderer released.
#[test]
fn store_entries_last_as_long_as_their_handles() {
    with_context(|gpu, context| {
        let vertices = context.add_vertices(vec![[1i16, 2]]);
        let held = vertices.clone();
        let texture = context.add_texture_with(|_| {});
        let draw_texture = texture.clone();
        drop(vertices);
        drop(texture);
        context.destroy_released(gpu);
        assert!(context.vertices(&held).is_some());
        assert!(context.texture(&draw_texture).is_some());

        let key = held.key();
        drop(held);
        drop(draw_texture);
        context.destroy_released(gpu);
        assert!(!context.has_vertices(key));
    });
}

// A storage buffer outgrown one block at a time doubles each time it is
// replaced, so 64 blocks replace it 6 times, not 63.
#[test]
fn an_outgrown_storage_buffer_at_least_doubles() {
    with_context(|gpu, context| {
        let block = 64;
        let mut slot = None;
        let replaced = (1..=64)
            .filter(|&blocks| context.device().write_uniforms(gpu, &mut slot, &vec![0; blocks * block], true))
            .count();
        assert_eq!(replaced, 6);
        assert_eq!(slot.as_ref().map(super::super::buffer::Buffer::size), Some(64 * block));
    });
}

// Stored indexes free their CPU copy once uploaded, preserve their count,
// and share the GPU buffer across subsequent draws.
#[test]
fn stored_indexes_free_their_data_and_keep_their_count_once_uploaded() {
    with_context(|gpu, context| {
        let indexes = context.add_indexes(crate::draw::indexes::Indexes::new(vec![0u16, 1, 2, 2, 1, 3]));
        let mut first = DrawIndexes::Shared(indexes.clone());
        first.upload(gpu, context).expect("uploads");
        let buffer = first.buffer(context).expect("a buffer");
        assert!(!first.has_data(context));
        assert_eq!(first.len(context), 6);

        let mut second = DrawIndexes::Shared(indexes);
        second.upload(gpu, context).expect("reuses uploaded buffer");
        assert_eq!(second.buffer(context), Some(buffer));
        assert!(!second.has_data(context));
        assert_eq!(second.len(context), 6);
    });
}

// Dynamic indexes update in place within their initial capacity without
// replacing their GPU buffer, skip unchanged writes, reject static or
// over-capacity updates, and rewrite after a failed submission.
#[test]
fn dynamic_indexes_update_in_place_within_capacity() {
    use mln_gfx::gpu::Gpu as _;

    let mut gpu = crate::tests::fake_gpu::FakeGpu::default();
    let mut context = crate::draw::context::Context::new(*gpu.caps());
    let static_buf = context.add_indexes(crate::draw::indexes::Indexes::new(vec![0u16, 1, 2]));
    assert!(!context.update_indexes(&static_buf, &[0, 1, 2]));

    let dynamic = context.add_indexes(crate::draw::indexes::Indexes::dynamic(&[0u16, 1, 2], 6));
    let mut draw = DrawIndexes::Shared(dynamic.clone());
    draw.upload(&mut gpu, &mut context).expect("uploads initial dynamic indexes");
    let buffer = draw.buffer(&context).expect("a buffer");
    assert_eq!(draw.len(&context), 3);
    assert_eq!(gpu.buffer_bytes(buffer).map(|b| &b[..6]), Some(bytemuck::cast_slice::<u16, u8>(&[0, 1, 2])));

    // Over-capacity update is rejected.
    assert!(!context.update_indexes(&dynamic, &[0, 1, 2, 3, 4, 5, 6]));

    // Updating within capacity rewrites the same GPU buffer in place.
    let before = context.rendering_stats().clone();
    assert!(context.update_indexes(&dynamic, &[0, 1, 2, 2, 1, 3]));
    draw.upload(&mut gpu, &mut context).expect("updates in place");
    assert_eq!(draw.buffer(&context), Some(buffer));
    assert_eq!(draw.len(&context), 6);
    let after = context.rendering_stats().clone();
    assert_eq!(after.buffer_updates, before.buffer_updates + 1);
    assert_eq!(gpu.buffer_bytes(buffer), Some(bytemuck::cast_slice::<u16, u8>(&[0, 1, 2, 2, 1, 3])));

    // An identical update performs no GPU write.
    assert!(context.update_indexes(&dynamic, &[0, 1, 2, 2, 1, 3]));
    draw.upload(&mut gpu, &mut context).expect("skips unchanged update");
    assert_eq!(context.rendering_stats().buffer_updates, after.buffer_updates);

    // After a failed submission, the next upload rewrites the buffer even
    // without a new update.
    context.write_dynamic_vertices_again();
    draw.upload(&mut gpu, &mut context).expect("rewrites after failed submission");
    assert_eq!(context.rendering_stats().buffer_updates, after.buffer_updates + 1);

    context.tear_down(&mut gpu);
}

// A draw binds the buffer of the vertices it reads as a storage buffer,
// writes dynamic updates to the same buffer, and clears the binding when unset.
#[test]
fn a_draw_binds_the_vertices_it_reads_as_a_storage_buffer() {
    use mln_gfx::shaders::bindings::VerticesBinding;
    use mln_gfx::shaders::program::{Program, ProgramBuffer, Projection, VertexWord};
    use mln_gfx::shaders::source::Sources;
    use mln_gfx::{ColorMode, CullFaceMode, DrawMode};

    use crate::draw::objects::{DrawGeometry, Mesh, Textures};
    use crate::draw::resources::Resources;
    use crate::draw::vertex_attribute::{Uniforms, VertexAttributeArray};

    static PULLED: Program = Program {
        name: "PulledTestProgram",
        buffers: &[ProgramBuffer::vertices("wallVertices", 0, VertexWord::Uint)],
        paint_params: None,
        projection: Projection::None,
        clip_layer_depth: false,
        attributes: &[],
        instance_attributes: &[],
        textures: &[],
        properties: &[],
        defines: &[],
        sources: Sources::NONE,
    };
    const ID: VerticesBinding = PULLED.vertices_binding("wallVertices");

    use mln_gfx::gpu::Gpu as _;
    let mut gpu = crate::tests::fake_gpu::FakeGpu::default();
    gpu.set_caps(mln_gfx::gpu::Caps { binds_vertex_buffers: true, ..*gpu.caps() });
    let mut context = crate::draw::context::Context::new(*gpu.caps());
    let (gpu, context) = (&mut gpu, &mut context);
    {
        let variant = mln_gfx::projection_variant::ProjectionVariant::Mercator;
        let shader = context.shader_key(&PULLED, Uniforms::default(), variant);
        let vertices = context.add_dynamic_vertices(&[[0u32; 2], [1; 2]]);
        let geometry = DrawGeometry {
            vertices: VertexAttributeArray::new(),
            vertex_count: 4,
            mode: DrawMode::Triangles(),
            indexes: DrawIndexes::new(vec![0, 2, 1, 1, 2, 3]),
            ranges: vec![DrawRange::indexes(0)],
            instances: None,
        };
        let mesh = Mesh::new(
            context,
            shader,
            ColorMode::alpha_blended(),
            CullFaceMode::back_ccw(),
            geometry,
            Textures::default(),
        );
        {
            let res = &mut Resources::new(gpu, context);
            mesh.read_as_storage(res, ID, Some(vertices.clone()));
        }
        assert!(mesh.storage_buffer(context, ID).is_none(), "bound before the upload");

        mesh.upload(gpu, context);
        let buffer = context.upload_vertices(gpu, &vertices).expect("uploads");
        assert!(buffer.is_some() && mesh.storage_buffer(context, ID) == buffer);
        let uploaded = context.rendering_stats().buffer_updates;

        // An update goes to the same buffer.
        assert!(context.update_vertices(&vertices, &[[2u32; 2], [3; 2]]));
        mesh.upload(gpu, context);
        assert_eq!(context.rendering_stats().buffer_updates, uploaded + 1);
        assert_eq!(mesh.storage_buffer(context, ID), buffer);

        {
            let res = &mut Resources::new(gpu, context);
            mesh.read_as_storage(res, ID, None);
        }
        mesh.upload(gpu, context);
        assert!(mesh.storage_buffer(context, ID).is_none());
    }
    context.tear_down(gpu);
}

// After a mesh has uploaded, subsequent uploads still write updated dynamic
// indexes, re-upload dynamic buffers after a failed submission, and upload
// replaced texture images on otherwise static meshes.
#[test]
fn mesh_upload_still_writes_mutated_dynamic_buffers_and_textures() {
    use std::rc::Rc;

    use mln_gfx::shaders::bindings::TextureSlot;
    use mln_gfx::texture2d::SamplerState;
    use mln_gfx::{AttributeDataType, ColorMode, CullFaceMode, DrawMode};
    use mln_style::bitmap::PremultipliedImage;
    use mln_style::size::Size as StyleSize;

    use crate::draw::objects::{DrawGeometry, Mesh, Textures};
    use crate::draw::resources::Resources;
    use crate::draw::vertex_attribute::{SharedAttribute, Uniforms, VertexAttributeArray};

    with_context(|gpu, context| {
        let variant = mln_gfx::projection_variant::ProjectionVariant::Mercator;
        let shader = context.shader_key(&crate::shaders::programs::CLIPPING_MASK, Uniforms::default(), variant);
        let vertex = |x: i16| RasterLayoutVertex { a1: [x, x], a2: [0, 0] };
        let stride = size_of::<RasterLayoutVertex>() as u32;

        // Static mesh with a texture.
        let static_verts = context.add_vertices(vec![vertex(0), vertex(1), vertex(2)]);
        let static_idx = context.add_indexes(crate::draw::indexes::Indexes::new(vec![0, 1, 2]));
        let image = Rc::new(PremultipliedImage::new(StyleSize::new(2, 2)));
        let texture = {
            let mut res = Resources::new(gpu, context);
            res.image_texture(Rc::clone(&image), SamplerState::default())
        };
        let mut static_attrs = VertexAttributeArray::new();
        static_attrs.set_shared("pos", SharedAttribute::new(static_verts, AttributeDataType::Short2, 0, stride));
        let mut textures = Textures::default();
        textures[TextureSlot::default()] = Some(texture.clone());
        let static_mesh = Mesh::new(
            context,
            shader.clone(),
            ColorMode::alpha_blended(),
            CullFaceMode::disabled(),
            DrawGeometry {
                vertices: static_attrs,
                vertex_count: 3,
                mode: DrawMode::Triangles(),
                indexes: DrawIndexes::Shared(static_idx),
                ranges: vec![DrawRange::indexes(0)],
                instances: None,
            },
            textures,
        );

        // Dynamic mesh with dynamic indexes.
        let dyn_verts = context.add_dynamic_vertices(&[vertex(0), vertex(1), vertex(2)]);
        let dyn_idx = context.add_indexes(crate::draw::indexes::Indexes::dynamic(&[0, 1, 2], 6));
        let mut dyn_attrs = VertexAttributeArray::new();
        dyn_attrs.set_shared("pos", SharedAttribute::new(dyn_verts.clone(), AttributeDataType::Short2, 0, stride));
        let dyn_mesh = Mesh::new(
            context,
            shader,
            ColorMode::alpha_blended(),
            CullFaceMode::disabled(),
            DrawGeometry {
                vertices: dyn_attrs,
                vertex_count: 3,
                mode: DrawMode::Triangles(),
                indexes: DrawIndexes::Shared(dyn_idx.clone()),
                ranges: vec![DrawRange::indexes(0)],
                instances: None,
            },
            Textures::default(),
        );

        static_mesh.upload(gpu, context);
        dyn_mesh.upload(gpu, context);

        // Updating dynamic indexes writes the new indexes on the next upload.
        assert!(context.update_indexes(&dyn_idx, &[0, 2, 1]));
        let updates_before = context.rendering_stats().buffer_updates;
        dyn_mesh.upload(gpu, context);
        assert_eq!(context.rendering_stats().buffer_updates, updates_before + 1);

        // Failed submission forces re-upload of dynamic buffers on the next upload.
        context.write_dynamic_vertices_again();
        let updates_before = context.rendering_stats().buffer_updates;
        dyn_mesh.upload(gpu, context);
        assert!(context.rendering_stats().buffer_updates > updates_before);

        // Updating a texture image uploads the new image on a static mesh.
        let image2 = Rc::new(PremultipliedImage::new(StyleSize::new(2, 2)));
        Resources::new(gpu, context).set_image(&texture, image2);
        let tex_updates_before = context.rendering_stats().num_texture_updates;
        static_mesh.upload(gpu, context);
        assert_eq!(context.rendering_stats().num_texture_updates, tex_updates_before + 1);

        // Repeated upload with no further mutations performs no extra writes.
        let updates_before = context.rendering_stats().buffer_updates;
        let tex_updates_before = context.rendering_stats().num_texture_updates;
        static_mesh.upload(gpu, context);
        dyn_mesh.upload(gpu, context);
        assert_eq!(context.rendering_stats().buffer_updates, updates_before);
        assert_eq!(context.rendering_stats().num_texture_updates, tex_updates_before);

        assert_eq!(dyn_verts.count(), 3);
    });
}

// DrawBuffers caches bind groups past the linear lookup limit, sweeps dropped
// meshes cleanly, and rebuilds bindings when a bound texture resizes or
// changes its sampler.
#[test]
fn draw_buffers_caches_many_meshes_and_invalidates_on_texture_or_sampler_change() {
    use mln_gfx::gpu::TextureFormat;
    use mln_gfx::shaders::bindings::TextureSlot;
    use mln_gfx::shaders::program::{Program, ProgramTexture, Projection, Stages};
    use mln_gfx::shaders::source::Sources;
    use mln_gfx::texture2d::SamplerState;
    use mln_gfx::types::TextureFilterType;
    use mln_gfx::{AttributeDataType, ColorMode, CullFaceMode, DrawMode, Size};

    use crate::draw::POS;
    use crate::draw::objects::{DrawBuffers, DrawGeometry, Mesh, Textures};
    use crate::draw::resources::Resources;
    use crate::draw::vertex_attribute::{SharedAttribute, Uniforms, VertexAttributeArray};

    static TEXTURED: Program = Program {
        name: "TexturedBindTestProgram",
        buffers: &[],
        paint_params: None,
        projection: Projection::None,
        clip_layer_depth: false,
        attributes: &[POS],
        instance_attributes: &[],
        textures: &[ProgramTexture::new("image", Stages::Fragment)],
        properties: &[],
        defines: &[],
        sources: Sources::NONE,
    };

    with_context(|gpu, context| {
        let variant = mln_gfx::projection_variant::ProjectionVariant::Mercator;
        let shader = context.shader_key(&TEXTURED, Uniforms::default(), variant);
        let verts = context.add_vertices(vec![[0i16, 0], [1, 0], [0, 1]]);
        let texture = {
            let mut res = Resources::new(gpu, context);
            let tex = res.texture(TextureFormat::Rgba8Unorm, SamplerState::default());
            res.write_texture(&tex, &[0u8; 16], Size::new(2, 2)).expect("initial write");
            tex
        };

        let make_mesh = |context: &mut crate::draw::context::Context, tex: &crate::draw::store::Texture| {
            let mut attrs = VertexAttributeArray::new();
            attrs.set_shared("pos", SharedAttribute::new(verts.clone(), AttributeDataType::Short2, 0, 4));
            let mut textures = Textures::default();
            textures[TextureSlot::default()] = Some(tex.clone());
            Mesh::new(
                context,
                shader.clone(),
                ColorMode::alpha_blended(),
                CullFaceMode::disabled(),
                DrawGeometry {
                    vertices: attrs,
                    vertex_count: 3,
                    mode: DrawMode::Triangles(),
                    indexes: DrawIndexes::new(vec![0, 1, 2]),
                    ranges: vec![DrawRange::indexes(0)],
                    instances: None,
                },
                textures,
            )
        };

        let mut buffers = DrawBuffers::default();
        let mut meshes: Vec<Mesh> = (0..24).map(|_| make_mesh(context, &texture)).collect();
        let first_id = buffers.bind(gpu, context, &meshes[0]).expect("bind first");
        for mesh in &meshes[1..] {
            buffers.bind(gpu, context, mesh).expect("bind");
        }
        assert_eq!(buffers.bound_meshes(), 24);
        // Re-binding an unchanged mesh reuses its cached BindingsId.
        assert_eq!(buffers.bind(gpu, context, &meshes[0]).expect("rebind"), first_id);

        // Changing the texture's sampler invalidates and rebuilds the bind group.
        let linear = SamplerState { filter: TextureFilterType::Linear, ..SamplerState::default() };
        Resources::new(gpu, context).set_sampler(&texture, linear);
        let after_sampler = buffers.bind(gpu, context, &meshes[0]).expect("rebind after sampler");
        assert_ne!(after_sampler, first_id);

        // Resizing the texture replaces its GPU handle and rebuilds the bind group.
        Resources::new(gpu, context).write_texture(&texture, &[0u8; 64], Size::new(4, 4)).expect("resize write");
        let after_resize = buffers.bind(gpu, context, &meshes[0]).expect("rebind after resize");
        assert_ne!(after_resize, after_sampler);

        // Dropping half the meshes and sweeping removes only dropped entries.
        meshes.truncate(12);
        buffers.sweep();
        assert_eq!(buffers.bound_meshes(), 12);
        assert_eq!(buffers.bind(gpu, context, &meshes[0]).expect("still cached"), after_resize);
    });
}

// A build starts once, whether a prepare or a draw asks for it, and draws
// share what it made until the context takes it back.
#[test]
fn a_build_starts_and_makes_once() {
    let mut builds = Builds::<&str, u32>::default();
    let started = Cell::new(0);
    let start = |_: &&str| started.set(started.get() + 1);

    assert_eq!(builds.prepare("a", start), None);
    assert_eq!(builds.prepare("a", start), None);
    assert_eq!(started.get(), 1);

    assert_eq!(builds.get_or_make(&"a", || Ok(7)).ok(), Some(7));
    assert_eq!(builds.get_or_make(&"a", || Ok(8)).ok(), Some(7));
    assert_eq!(builds.prepare("a", start), Some(7));
    assert_eq!(started.get(), 1);

    assert_eq!(builds.take_made().collect::<Vec<_>>(), [7]);
    assert_eq!(builds.prepare("a", start), None);
    assert_eq!(started.get(), 2);
}

// A refusal stands until it is forgotten, which keeps what was made.
// Running out of memory is no refusal: the next use builds again.
#[test]
fn a_refused_build_fails_until_forgotten_and_an_out_of_memory_one_retries() {
    let mut builds = Builds::<&str, u32>::default();
    assert!(builds.get_or_make(&"made", || Ok(1)).is_ok());

    assert!(builds.get_or_make(&"refused", || Err(GpuError::unsupported("no"))).is_err());
    assert!(builds.get_or_make(&"refused", || Ok(2)).is_err());
    assert_eq!(builds.prepare("refused", |_| panic!("a refused build doesn't start again")), None);
    builds.forget_refused();
    assert_eq!(builds.get_or_make(&"refused", || Ok(2)).ok(), Some(2));
    assert_eq!(builds.get_or_make(&"made", || Ok(3)).ok(), Some(1));

    assert!(builds.get_or_make(&"oom", || Err(GpuError::out_of_memory("full"))).is_err());
    assert_eq!(builds.get_or_make(&"oom", || Ok(4)).ok(), Some(4));
}
