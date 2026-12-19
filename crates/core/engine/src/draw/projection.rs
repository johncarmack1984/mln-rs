//! Where a layer's draws of a tile put its geometry, worked out on the CPU as
//! the shaders work it out: the tile's [`ProjectionData`] in a frame
//! ([`tile_projection`]), the block that programs read it from
//! ([`ProjectionData::ubo`]), the scale of extrusions on the globe
//! ([`globe_extrude_scale`]), and the clip depth of 3D layers on OpenGL
//! ([`zero_to_one_clip_z`]).

use glam::{DMat4, DVec2, DVec3, Vec2};
use mln_gfx::shaders::layer_ubo::ProjectionUBO;
use mln_style::constants::EXTENT;
use mln_style::hash::HashMap;
use mln_style::types::TranslateAnchorType;
use parking_lot::Mutex;

pub use crate::camera::ProjectionData;
use crate::camera::{ClipDepthRange, View};
use crate::draw::draws::LayerFrame;
use crate::geo::constants::M2PI;
use crate::render::paint_parameters::TransformParameters;
use crate::render::tile::RenderTile;
use crate::tile::UnwrappedTileID;

/// Which of the frame's projection matrices projects a tile's geometry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum TileMatrix {
    /// The frame's standard projection matrix.
    #[default]
    Main,
    /// The matrix whose near plane is further out, for the depth precision of
    /// 3D layers.
    NearClipped,
    /// The matrix that aligns the tile to whole pixels, for crisp images while
    /// the camera stands still.
    PixelAligned,
}

/// How a draw places a tile's geometry: moved by a layer's translate
/// property, and projected with one of the frame's projection matrices.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TileTransform {
    /// The pixels the geometry moves by (a `*-translate` property), along
    /// the axes that `anchor` says (its `*-translate-anchor`).
    pub translate: [f32; 2],
    pub anchor: TranslateAnchorType,
    pub matrix: TileMatrix,
}

impl TileTransform {
    /// The tile as it is, projected with the frame's matrix.
    pub const NONE: TileTransform =
        TileTransform { translate: [0.0, 0.0], anchor: TranslateAnchorType::Viewport, matrix: TileMatrix::Main };
}

impl Default for TileTransform {
    fn default() -> Self {
        TileTransform::NONE
    }
}

/// The projection of the tile `tile_id` in `frame`, with its geometry placed
/// as `transform` says. The frame works out each tile's projection for each
/// transform once, for all of its layers.
#[must_use]
pub fn tile_projection(tile_id: &UnwrappedTileID, frame: &LayerFrame<'_>, transform: TileTransform) -> ProjectionData {
    cached_tile_projection(tile_id, frame.view, frame.transform_params, transform, |entry| entry.data)
}

/// The shader block of [`tile_projection`] for `tile_id` in `frame`, with its
/// geometry placed as `transform` says. Cached alongside [`ProjectionData`] so
/// layers sharing a tile do not repeat the `f64` matrix multiply and casts.
#[must_use]
pub fn tile_projection_ubo(
    tile_id: &UnwrappedTileID,
    frame: &LayerFrame<'_>,
    transform: TileTransform,
) -> ProjectionUBO {
    cached_tile_projection(tile_id, frame.view, frame.transform_params, transform, |entry| entry.ubo)
}

/// The tile's projection with a clip-space setback and, for a volume,
/// the same depth as the frame's 3D layers. A positive setback moves the
/// geometry farther from the camera without changing the pixels it covers.
#[must_use]
pub fn tile_projection_ubo_with_depth(
    tile_id: &UnwrappedTileID,
    frame: &LayerFrame<'_>,
    transform: TileTransform,
    volume_depth: bool,
    setback: f64,
) -> ProjectionUBO {
    let remap = volume_depth && needs_depth_remap(frame.view, frame.clip_depth);
    if setback == 0.0 && !remap {
        return tile_projection_ubo(tile_id, frame, transform);
    }
    tile_projection(tile_id, frame, transform).ubo_with_depth(setback, remap)
}

/// The shader block of `tile_id` for `transform_params` with no translation,
/// using the same per-frame cache as [`tile_projection_ubo`].
#[must_use]
pub(crate) fn tile_projection_ubo_for_transform(
    tile_id: &UnwrappedTileID,
    transform_params: &TransformParameters,
    transform: TileTransform,
) -> ProjectionUBO {
    cached_tile_projection(tile_id, &transform_params.view, transform_params, transform, |entry| entry.ubo)
}

fn cached_tile_projection<R>(
    tile_id: &UnwrappedTileID,
    view: &View,
    transform_params: &TransformParameters,
    transform: TileTransform,
    project: impl FnOnce(&CachedProjection) -> R,
) -> R {
    let make = || {
        let matrix = tile_matrix(tile_id, view, transform_params, &transform);
        let mut data = view.projection_data_for_matrix(tile_id, &matrix);
        let translate = RenderTile::tile_unit_translation(tile_id, transform.translate, transform.anchor, view);
        data.translate = DVec2::new(f64::from(translate[0]), f64::from(translate[1]));
        // A draw's depth range keeps the layers apart, so the shader's depth
        // offset stays 0.
        let ubo = data.ubo();
        CachedProjection { data, ubo }
    };
    transform_params.tile_projections.get_or_make(tile_id, &transform, make, project)
}

struct CachedProjection {
    data: ProjectionData,
    ubo: ProjectionUBO,
}

/// The tile projections that the layers of a frame's transform asked for,
/// by tile and [`TileTransform`]. A transform's projection matrices and view
/// don't change, so neither do they.
#[derive(Default)]
pub(crate) struct TileProjections(Mutex<HashMap<(UnwrappedTileID, TransformKey), CachedProjection>>);

impl TileProjections {
    /// No projections, in the storage of `self`'s, for the transform of
    /// another frame.
    pub(crate) fn recycle(self) -> TileProjections {
        let mut projections = self.0.into_inner();
        projections.clear();
        TileProjections(Mutex::new(projections))
    }

    /// Projects the cached entry for `tile_id` placed as `transform` says,
    /// computing it with `make` the first time it is asked for.
    fn get_or_make<R>(
        &self,
        tile_id: &UnwrappedTileID,
        transform: &TileTransform,
        make: impl FnOnce() -> CachedProjection,
        project: impl FnOnce(&CachedProjection) -> R,
    ) -> R {
        let mut projections = self.0.lock();
        let entry = projections.entry((*tile_id, TransformKey::of(transform))).or_insert_with(make);
        project(entry)
    }
}

/// A [`TileTransform`] as a key: its translate by its bits.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct TransformKey {
    translate: [u32; 2],
    anchor: TranslateAnchorType,
    matrix: TileMatrix,
}

impl TransformKey {
    fn of(transform: &TileTransform) -> TransformKey {
        let has_translate = transform.translate[0] != 0.0 || transform.translate[1] != 0.0;
        TransformKey {
            translate: if has_translate { transform.translate.map(f32::to_bits) } else { [0, 0] },
            anchor: if has_translate { transform.anchor } else { TranslateAnchorType::Viewport },
            matrix: transform.matrix,
        }
    }
}

impl ProjectionData {
    /// Apply the same depth adjustment to both sides of a projection transition.
    pub(crate) fn ubo_with_depth(mut self, setback: f64, remap: bool) -> ProjectionUBO {
        adjust_clip_depth(&mut self.main_matrix, setback, remap);
        adjust_clip_depth(&mut self.fallback_matrix, setback, remap);
        self.ubo()
    }

    /// The block that a program reads the projection from.
    #[must_use]
    pub fn ubo(&self) -> ProjectionUBO {
        // The anchor's offset goes into the matrix in f64, where the camera's
        // large translation cancels it exactly; the anchor is zero on
        // Mercator.
        let anchor = self.sphere_anchor;
        let plane = self.clipping_plane;
        let (matrix, anchor_vec) = if anchor == DVec3::ZERO {
            (cast_matrix(&self.main_matrix), [0.0, 0.0, 0.0, plane.w as f32])
        } else {
            (
                cast_matrix(&(self.main_matrix * DMat4::from_translation(anchor))),
                anchor.extend(anchor.dot(plane.truncate()) + plane.w).as_vec4().to_array(),
            )
        };
        ProjectionUBO {
            matrix,
            fallback_matrix: cast_matrix(&self.fallback_matrix),
            tile_mercator_coords: self.tile_mercator_coords.as_vec4().to_array(),
            clipping_plane: plane.as_vec4().to_array(),
            projection_transition: self.projection_transition as f32,
            depth_offset: self.depth_offset as f32,
            translate: self.translate.as_vec2().to_array(),
            anchor: anchor_vec,
            anchor_angles: self.sphere_anchor_angles.as_vec4().to_array(),
        }
    }
}

/// The radians of the sphere that a pixel of what is aligned with the map
/// spans on the globe in `view`, for the draws of `tile_id`, which extrude
/// it there from its center: the same everywhere on the globe, at the
/// center's scale ([`Projection::map_aligned_scale`]).
///
/// [`Projection::map_aligned_scale`]: crate::camera::Projection::map_aligned_scale
#[must_use]
pub fn globe_extrude_scale(view: &View, tile_id: &UnwrappedTileID) -> f32 {
    (f64::from(tile_id.pixels_to_tile_units(1.0, view.zoom() as f32))
        / (f64::from(EXTENT) * (1u64 << tile_id.canonical.z) as f64)
        * M2PI
        * view.projection().map_aligned_scale(view)) as f32
}

/// Makes a 3D layer's OpenGL matrix clip and write depth as Metal, Vulkan,
/// D3D12 and WebGPU do with it: clip z from -w to w becomes `2z - w`, so that
/// OpenGL clips what was below 0 and writes the depth range times the old z
/// over w.
pub fn zero_to_one_clip_z(matrix: &mut DMat4) {
    matrix.set_row(2, 2.0 * matrix.row(2) - matrix.row(3));
}

/// The globe projects in the shader. Only planar volumes need the
/// OpenGL depth conversion in their camera matrices.
pub(crate) fn needs_depth_remap(view: &View, clip_depth: ClipDepthRange) -> bool {
    clip_depth == ClipDepthRange::NegativeOneToOne && !view.is_globe()
}

/// The setback is in units of the frame's 3D depth, before conversion to
/// OpenGL clip coordinates.
pub(crate) fn adjust_clip_depth(matrix: &mut DMat4, setback: f64, remap: bool) {
    if setback != 0.0 {
        matrix.set_row(2, matrix.row(2) + setback * matrix.row(3));
    }
    if remap {
        zero_to_one_clip_z(matrix);
    }
}

/// Computes a column-major world-to-clip matrix in `f64` relative to
/// `origin_world` (`[world_x, world_y, altitude_m]`) before casting to `f32`.
///
/// Accounts for the focal point (the viewport's padding and the camera's
/// focus), center altitude, roll, FOV, and (when `volume_depth` is true)
/// OpenGL `[0, 1]` clip-Z remapping.
#[must_use]
pub fn camera_relative_projection(frame: &LayerFrame<'_>, origin_world: [f64; 3], volume_depth: bool) -> [f32; 16] {
    let state = frame.view;
    let world_size = crate::geo::world_size(state.scale());
    let proj_matrix = if frame.terrain {
        frame.transform_params.proj_matrix
    } else {
        frame.transform_params.near_clipped_proj_matrix
    };
    let mut matrix = proj_matrix
        * DMat4::from_scale(DVec3::new(world_size, world_size, 1.0))
        * DMat4::from_translation(DVec3::from_array(origin_world));
    if volume_depth && needs_depth_remap(state, frame.clip_depth) {
        zero_to_one_clip_z(&mut matrix);
    }
    cast_matrix(&matrix)
}

/// The matrix that draws geometry of the tile `tile_id` in `view`, placed
/// as `transform` says, projected with the matrices of `transform_params`.
fn tile_matrix(
    tile_id: &UnwrappedTileID,
    view: &View,
    transform_params: &TransformParameters,
    transform: &TileTransform,
) -> DMat4 {
    // The near-clipped matrix moves the near plane further out, for the
    // depth buffer's precision.
    let projection = match transform.matrix {
        TileMatrix::Main => &transform_params.proj_matrix,
        TileMatrix::NearClipped => &transform_params.near_clipped_proj_matrix,
        TileMatrix::PixelAligned => &transform_params.aligned_proj_matrix,
    };
    let matrix = *projection * view.tile_matrix(tile_id);
    let [x, y] = transform.translate;
    if x == 0.0 && y == 0.0 {
        return matrix;
    }
    let angle = if transform.anchor == TranslateAnchorType::Viewport { view.bearing_rad() as f32 } else { 0.0 };
    let translate = Vec2::from_angle(angle).rotate(Vec2::new(x, y));
    let zoom = view.zoom() as f32;
    let offset = DVec3::new(
        f64::from(tile_id.pixels_to_tile_units(translate.x, zoom)),
        f64::from(tile_id.pixels_to_tile_units(translate.y, zoom)),
        0.0,
    );
    matrix * DMat4::from_translation(offset)
}

/// `m` as the column-major `f32`s that a block's matrix holds.
fn cast_matrix(m: &DMat4) -> [f32; 16] {
    m.as_mat4().to_cols_array()
}

/// Reciprocal clip w on the sea-level plane as a function of normalized
/// screen coordinates (origin at the top left). A full-screen color pass
/// can use `dot(uv, slope) + intercept` when it has no geometry of its own.
#[must_use]
pub fn ground_inv_w(frame: &LayerFrame<'_>) -> ([f32; 2], f32) {
    use glam::{DMat3, Vec4Swizzles as _};

    // Restrict the projection to z = 0. The last row of its inverse maps
    // (ndc.x, ndc.y, 1) to 1/w, even with roll and an off-center camera.
    let m = frame.transform_params.proj_matrix;
    let plane = DMat3::from_cols(m.x_axis.xyw(), m.y_axis.xyw(), m.w_axis.xyw());
    let row = plane.inverse_or_zero().row(2);
    ([(2.0 * row.x) as f32, (-2.0 * row.y) as f32], (row.z - row.x + row.y) as f32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::transform::Transform;
    use crate::camera::{CameraOptions, ConstrainMode, ViewProjection};

    #[test]
    fn tile_projection_ubo_matches_projection_data_and_canonicalizes_zero_translate() {
        let mut transform = Transform::new(ConstrainMode::HeightOnly);
        transform.set_limits(crate::camera::CameraLimits::fixed()).unwrap();
        transform.resize(mln_style::size::Size::new(512, 512)).unwrap();
        transform.jump_to(&CameraOptions {
            center: Some(mln_style::geo::LatLng::new(37.77, -122.42).unwrap()),
            zoom: Some(12.0),
            bearing: Some(30.0),
            pitch: Some(45.0),
            ..Default::default()
        });
        let mercator = transform.view().clone();
        transform.set_projection(ViewProjection::vertical_perspective());
        transform.jump_to(&CameraOptions { zoom: Some(2.0), ..Default::default() });
        let globe = transform.view().clone();

        for (view, tile) in [(mercator, UnwrappedTileID::new(12, 655, 1583)), (globe, UnwrappedTileID::new(2, 0, 1))] {
            let params = TransformParameters::new(&view);
            let none = tile_projection_ubo_for_transform(&tile, &params, TileTransform::NONE);
            let zero_map = tile_projection_ubo_for_transform(
                &tile,
                &params,
                TileTransform { translate: [-0.0, 0.0], anchor: TranslateAnchorType::Map, ..TileTransform::NONE },
            );
            assert_eq!(none, zero_map);
            // Both zero-translate variants share one cache entry.
            assert_eq!(params.tile_projections.0.lock().len(), 1);

            // Matches uncached ProjectionData::ubo() directly.
            let expected = params.projection_data_for_tile(&tile, false).ubo();
            assert_eq!(none, expected);

            // Non-zero translate with different anchors produces distinct UBOs.
            let shifted_vp = tile_projection_ubo_for_transform(
                &tile,
                &params,
                TileTransform { translate: [10.0, -5.0], anchor: TranslateAnchorType::Viewport, ..TileTransform::NONE },
            );
            let shifted_map = tile_projection_ubo_for_transform(
                &tile,
                &params,
                TileTransform { translate: [10.0, -5.0], anchor: TranslateAnchorType::Map, ..TileTransform::NONE },
            );
            assert_ne!(shifted_vp, none);
            assert_ne!(shifted_vp, shifted_map);
            assert_eq!(params.tile_projections.0.lock().len(), 3);
        }
    }
}
