//! The starfield and panorama use the same orientation at infinity.

use glam::{Mat3, Mat4, Vec3};
use mln_plugin::{DrawTileId, Frame, LatLng, Result, TileId, TileTransform};

// A direction has w = 0, dropping the camera and tile translations. On a flat
// map express that same sphere in the local east, north, up frame at the center.
fn camera(frame: Frame<'_>) -> Result<Mat4> {
    let view = frame.view();
    let info = view.info();
    if info.is_globe {
        let world = DrawTileId::new(TileId::from_canonical(0, 0, 0));
        return Ok(Mat4::from_cols_array(&frame.tile_projection(world, TileTransform::default())?.matrix));
    }
    let m = Mat4::from_cols_array(&frame.camera_relative_projection([0.0; 3], false));
    let scale = Mat4::from_scale(Vec3::new(1.0, -1.0, view.height_meters_per_world_unit() as f32));
    let local = Mat4::from_rotation_x(info.center.latitude.to_radians() as f32)
        * Mat4::from_rotation_y(-info.center.longitude.to_radians() as f32);
    Ok(m * scale * local)
}

pub(crate) fn projection(frame: Frame<'_>, center: LatLng, roll: f32) -> Result<Mat4> {
    let rotation = Mat4::from_rotation_y(center.longitude.to_radians() as f32)
        * Mat4::from_rotation_x(-center.latitude.to_radians() as f32)
        * Mat4::from_rotation_z(roll.to_radians());
    Ok(camera(frame)? * rotation)
}

// A direction projects to (clip.x, clip.y, clip.w). Invert just those rows
// so that the near/far depth convention and camera translation drop out.
// The ray stays unnormalized until after interpolation across the quad.
pub(crate) fn rays(projection: Mat4) -> Option<Mat4> {
    let xyz = |row| projection.row(row).truncate();
    let matrix = Mat3::from_cols(xyz(0), xyz(1), xyz(3)).transpose();
    let det = matrix.determinant();
    if det == 0.0 || !det.is_finite() {
        return None;
    }
    let inverse = matrix.inverse();
    inverse.is_finite().then(|| Mat4::from_mat3(inverse))
}
