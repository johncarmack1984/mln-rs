// The globe's depth, which hides 3D geometry behind the horizon: a draw of
// each covering tile's mesh into depth only, before the layers' 3D draws.
// Tiles of one zoom share a mesh, unless they touch a pole; the draws'
// projections are entries of one storage buffer of the pass's.
//
// The planet draws a little farther from the camera than its surface
// ([`ground_setback`], [`DEPTH_SETBACK`]). A layer's geometry on the
// ground, such as an extrusion's roof at height 0, bends onto the sphere
// through a coarser mesh than the planet's, whose chords sag deeper below the
// surface, or through a mesh as fine but split along other diagonals. Drawn
// at the surface, the planet would hide that geometry, in patches that depend
// on the GPU's rounding.

use std::collections::BTreeMap;

use glam::{DMat4, DVec3};
use mln_gfx::color_mode::ColorMode;
use mln_gfx::cull_face_mode::CullFaceMode;
use mln_gfx::gpu::{Gpu, ShaderKey};
use mln_gfx::projection_variant::ProjectionVariant;
use mln_gfx::shaders::layer_ubo::ProjectionUBO;
use mln_gfx::{AttributeDataType, DepthMaskType, DrawMode};
use mln_style::range::Range;
use mln_style::subdivision_granularity::SubdivisionGranularitySetting;
use mln_style::tile_id::CanonicalTileID;

use crate::camera::{VerticalPerspectiveProjection, View};
use crate::draw::context::Context;
use crate::draw::draws::{Depth, Draw, Group};
use crate::draw::indexes::DrawIndexes;
use crate::draw::objects::{DrawGeometry, Mesh, Textures, raw_vertices};
use crate::draw::range::DrawRange;
use crate::draw::vertex_attribute::Uniforms;
use crate::render::globe::tile_mesh::tile_mesh;
use crate::render::paint_parameters::PaintParameters;
use crate::render::update_parameters::UpdateParameters;
use crate::shaders::programs;
use crate::tile::OverscaledTileID;
use crate::tile_store::tile_cover::{TileCoverParameters, tile_cover};

/// Writes the planet into the depth buffer ahead of the translucent pass, so
/// that 3D geometry behind the horizon is hidden by the globe the way the 2D
/// layers are by their clip Z.
#[derive(Default)]
pub(crate) struct GlobeDepthPass {
    /// The planet's meshes by [`MeshKey`], each drawn for every tile of the
    /// cover that has its key, with the frame it was last drawn in.
    meshes: BTreeMap<MeshKey, (Mesh, u64)>,
    /// The frames the pass has drawn.
    frames: u64,
    /// The frame's draws of them, which draw into depth in the translucent
    /// pass.
    frame: Group,
}

/// What a tile's grid depends on: its zoom, and whether it touches the north
/// and the south pole.
type MeshKey = (u8, bool, bool);

/// How many meshes the pass keeps: those the frame draws, and as many of the
/// others, those drawn most recently first, as fit.
const MAX_MESHES: usize = 16;

impl GlobeDepthPass {
    /// `needed` is whether any layer draws 3D geometry this frame; without
    /// one the planet's depth is never read. Returns the covering globe tiles
    /// so other globe ground passes (such as ground shadows) can reuse them.
    pub(crate) fn update(
        &mut self,
        gpu: &mut dyn Gpu,
        context: &mut Context,
        state: &View,
        update_parameters: &UpdateParameters,
        needed: bool,
    ) -> Vec<OverscaledTileID> {
        if !state.is_globe() || !needed {
            self.frame.clear();
            self.meshes.clear();
            return Vec::new();
        }

        let shader = context.shader_key(&programs::GLOBE_DEPTH, Uniforms::default(), ProjectionVariant::Globe);
        self.frames += 1;
        let frame = self.frames;

        let cover = globe_ground_cover(state, update_parameters);

        for tile_id in &cover {
            let canonical = &tile_id.canonical;
            let key = (canonical.z, canonical.y == 0, canonical.y == (1u32 << canonical.z) - 1);
            let (draw, last_drawn) =
                self.meshes.entry(key).or_insert_with(|| (globe_depth_mesh(context, &shader, canonical), frame));
            *last_drawn = frame;
            let depth = Depth::Volume { mask: DepthMaskType::ReadWrite };
            let projection = globe_ground_projection(state, None, tile_id, DEPTH_SETBACK);
            // The draws draw in the order their meshes were made, and those of
            // one mesh in the cover's order.
            let frame_draw = Draw { order: draw.seq(), depth, ..Draw::DEFAULT };
            self.frame.push_at(draw, *tile_id, &projection, frame_draw, ());
        }
        self.frame.finish(gpu, context, None, []);
        evict_meshes(&mut self.meshes, frame);
        cover
    }

    /// Uploads the meshes of the frame's draws.
    pub(crate) fn upload(&mut self, gpu: &mut dyn Gpu, context: &mut Context) {
        self.frame.upload(gpu, context, None);
    }

    /// Draws the frame's draws of the pass into the open pass of `gpu`, the
    /// context's.
    pub(crate) fn render(&mut self, gpu: &mut dyn Gpu, parameters: &mut PaintParameters<'_>) {
        self.frame.render(gpu, parameters);
    }
}

/// The globe ground tiles covering `view`.
pub(crate) fn globe_ground_cover(view: &View, update_parameters: &UpdateParameters) -> Vec<OverscaledTileID> {
    let zoom = view.integer_zoom();
    tile_cover(
        &TileCoverParameters {
            view: view.clone(),
            zoom_tolerance: update_parameters.tile_lod_zoom_tolerance,
            requested_zoom: None,
            round_zoom: false,
            max_content_elevation: 0.0,
            content_overflows: false,
        },
        zoom,
        Range::new(0u8, zoom),
        None,
    )
}

/// Subdivided globe surface geometry for `canonical`.
pub(crate) fn globe_ground_geometry(canonical: &CanonicalTileID) -> DrawGeometry {
    let mesh = tile_mesh(canonical, true, SubdivisionGranularitySetting::globe().tile);
    let vertex_count = mesh.vertices.len();
    let bytes = bytemuck::cast_slice(&mesh.vertices).to_vec();
    let indices = mesh.triangles.as_flattened().to_vec();
    DrawGeometry {
        vertices: raw_vertices("pos", bytes, vertex_count, AttributeDataType::Short2),
        vertex_count,
        mode: DrawMode::Triangles(),
        ranges: vec![DrawRange::indexes(indices.len())],
        indexes: DrawIndexes::new(indices),
        instances: None,
    }
}

/// Projects `tile_id` onto the globe surface pushed back by [`ground_setback`]
/// and clip-depth `depth_setback`.
pub(crate) fn globe_ground_projection(
    view: &View,
    proj_matrix: Option<&DMat4>,
    tile_id: &OverscaledTileID,
    depth_setback: f64,
) -> ProjectionUBO {
    let unwrapped = tile_id.to_unwrapped();
    let mut projection = match proj_matrix {
        Some(matrix) => view.projection_data_with(&unwrapped, matrix),
        None => view.projection_data(&unwrapped),
    };
    let setback = ground_setback(tile_id.canonical.z);
    // Away from the camera, in proportion to the distance, so that the
    // planet's outline stays: every point of it at least `setback`
    // back, as the nearest is.
    let camera = projection.camera_position;
    let nearest = (camera.length() - 1.0).max(f64::EPSILON);
    let away = 1.0 + setback / VerticalPerspectiveProjection::GLOBE_RADIUS_METERS / nearest;
    projection.main_matrix *=
        DMat4::from_translation(camera) * DMat4::from_scale(DVec3::splat(away)) * DMat4::from_translation(-camera);
    projection.fallback_matrix *= DMat4::from_translation(DVec3::new(0.0, 0.0, -setback));
    for matrix in [&mut projection.main_matrix, &mut projection.fallback_matrix] {
        // z + setback * w: the pixels the planet covers stay.
        matrix.set_row(2, matrix.row(2) + depth_setback * matrix.row(3));
    }
    projection.ubo()
}

/// The planet's depth mesh of the tiles with the key of `canonical`.
fn globe_depth_mesh(context: &mut Context, shader: &ShaderKey, canonical: &CanonicalTileID) -> Mesh {
    // The far hemisphere is clockwise on screen on every backend, Vulkan
    // included, since its shaders flip Y.
    Mesh::new(
        context,
        shader.clone(),
        ColorMode::disabled(),
        CullFaceMode::back_ccw(),
        globe_ground_geometry(canonical),
        Textures::default(),
    )
}

/// Drops the meshes drawn longest ago, never one drawn in `frame`, until at
/// most [`MAX_MESHES`] remain.
pub(crate) fn evict_meshes<T>(meshes: &mut BTreeMap<MeshKey, (T, u64)>, frame: u64) {
    while meshes.len() > MAX_MESHES {
        let oldest = meshes
            .iter()
            .filter(|(_, (_, last_drawn))| *last_drawn < frame)
            .min_by_key(|(_, (_, last_drawn))| *last_drawn)
            .map(|(key, _)| *key);
        let Some(oldest) = oldest else {
            break;
        };
        meshes.remove(&oldest);
    }
}

/// How much farther the planet's depth draws, in the clip space depth that
/// runs from 0 to 1: 16 steps of a 24-bit depth buffer, which keep its
/// rounding from mixing the planet's depth with that of geometry on the
/// ground, which [`ground_setback`] leaves within rounding of it where it
/// is small, as at high zooms, and where the globe hands over to the flat
/// map, where both lie on one plane.
const DEPTH_SETBACK: f64 = 1.0 / (1 << 20) as f64;

/// How far, in meters, the planet's depth draws behind its surface along the
/// lines of sight, or below it on the flat map, for a tile at `zoom`: as far
/// as the chords of a tile's geometry on the ground
/// (`SubdivisionGranularitySetting::globe().fill`) sag below the sphere, for
/// tiles up to two zoom levels coarser, such as a source's tiles overscaled
/// or a parent's that shows while a tile loads.
pub(crate) fn ground_setback(zoom: u8) -> f64 {
    let zoom = zoom.saturating_sub(2);
    let granularity = SubdivisionGranularitySetting::globe().fill.granularity_for_zoom_level(zoom);
    // The angle across a cell of the grid that splits the geometry; any
    // triangle inside it is within half its diagonal of a vertex.
    let cell = std::f64::consts::TAU / (2f64.powi(i32::from(zoom)) * f64::from(granularity));
    VerticalPerspectiveProjection::GLOBE_RADIUS_METERS * (1.0 - (cell / std::f64::consts::SQRT_2).cos())
}

#[cfg(test)]
#[path = "depth_pass_test.rs"]
mod tests;
