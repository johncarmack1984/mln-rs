//! Dual-octave world-locked 3D volume lattice and camera-relative clip-space
//! basis for `org.maplibre.mlnrs.plugin.particle-overlay`.

use mln_plugin::{DrawTileId, Frame, TILE_EXTENT, TileId};

use crate::schema::MAX_OCTAVE_COUNT;

const EXTENT: f64 = TILE_EXTENT as f64;
const TILE_SIZE: f64 = 512.0;

/// Reference viewport area in logical px² for `particle-density` (100 × 100 px).
pub(crate) const DENSITY_CELL_AREA: f64 = 10_000.0;

/// Minimum per-octave quantized instance count to avoid churn at tiny counts.
const MIN_OCTAVE_CAPACITY: u32 = 32;

/// Converts `particle-density` (visible particles per 100×100 logical px of
/// viewport) into a capped per-octave 3D volume slot count, compensating for
/// the fraction of the camera-attached cube that lies inside the view frustum.
#[must_use]
pub(crate) fn target_count_for_viewport(density: f32, viewport_w: f64, viewport_h: f64, cam_dist: f64) -> f32 {
    if !density.is_finite() || density <= 0.0 {
        return 0.0;
    }
    let w = viewport_w.max(1.0);
    let h = viewport_h.max(1.0);
    let visible = f64::from(density) * (w * h) / DENSITY_CELL_AREA;
    // Fraction of the cubic lattice (side B) that falls inside the visible
    // frustum after box-wall and near-camera attenuation: ~0.16 * W*H / d^2.
    let d = cam_dist.max(1.0);
    let frustum_share = (0.16 * (w * h) / (d * d)).clamp(0.03, 0.5);
    ((visible / frustum_share) as f32).clamp(0.0, MAX_OCTAVE_COUNT)
}

/// Number of GPU instances to draw for a dual-octave overlay with `target_count`
/// active slots per octave.
///
/// Quantizes per-octave capacity to powers of two so smooth density transitions
/// and viewport resizes rarely recreate the GPU mesh, while the shader's prefix
/// ramp smoothly fades slots above `target_count`.
#[must_use]
pub(crate) fn quantized_instance_count(target_count: f32) -> u32 {
    let c = target_count.clamp(0.0, MAX_OCTAVE_COUNT);
    if c <= 0.0 {
        return 0;
    }
    let ramp_half = (0.0625 * c).max(0.5);
    let needed = (c - 0.5 + ramp_half).ceil().clamp(1.0, MAX_OCTAVE_COUNT) as u32;
    let octave_cap = needed.next_power_of_two().clamp(MIN_OCTAVE_CAPACITY, MAX_OCTAVE_COUNT as u32);
    2 * octave_cap
}

/// Smooth linear prefix weight in `[0, 1]` for slot `rank` when `goal` of
/// `count` slots should show. Matches `particle_prefix` in the shaders.
#[cfg(test)]
#[must_use]
pub(crate) fn particle_prefix(goal: f32, rank: f32, count: f32) -> f32 {
    let ramp = (0.125 * count).max(1.0);
    (((goal - rank - 0.5) / ramp + 0.5).clamp(0.0, 1.0)) * ((2.0 * goal / ramp).clamp(0.0, 1.0))
}

/// Camera view forward unit vector in local `(east, north, up)` coordinates.
#[must_use]
pub(crate) fn camera_forward_enu(angle_rad: f64, pitch_rad: f64) -> [f32; 3] {
    let bearing = -angle_rad;
    let (sb, cb) = bearing.sin_cos();
    let (sp, cp) = pitch_rad.sin_cos();
    [(sb * sp) as f32, (cb * sp) as f32, (-cp) as f32]
}

/// Camera-relative clip-space basis `(C, X, Y, Z)` plus globe tile anchor
/// parameters for `org.maplibre.mlnrs.plugin.particle-overlay`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CameraBasis {
    pub(crate) center_tile: DrawTileId,
    pub(crate) c: [f32; 4],
    pub(crate) x: [f32; 4],
    pub(crate) y: [f32; 4],
    pub(crate) z: [f32; 4],
    /// Eye anchor in `center_tile` coordinates: `(eye_tile_x, eye_tile_y, eye_alt_m, tu_per_px)`.
    pub(crate) anchor_geo: [f32; 4],
    /// Ground meters per logical ground pixel (used for globe elevation offsets).
    pub(crate) m_per_px: f32,
    /// Eye altitude above sea level in logical px (`>= 0`), or `< 0` when
    /// sea-level clipping is disabled (3D terrain uses `ground_depth`).
    pub(crate) ground_clip_z: f32,
}

/// Dual-octave world-locked volume lattice parameters computed in `f64`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct VolumeLattice {
    /// `(forward_enu.x, forward_enu.y, forward_enu.z, box_px)`.
    pub(crate) eye: [f32; 4],
    /// Pool 0: `(phase_east, phase_north, phase_up, scale0)`.
    pub(crate) pool0: [f32; 4],
    /// Pool 1: `(phase_east, phase_north, phase_up, scale1)`.
    pub(crate) pool1: [f32; 4],
    /// `(weight0, weight1)`.
    pub(crate) weights: [f32; 2],
}

/// Computes the dual-octave world-locked lattice from camera state.
///
/// Even and odd pools anchor at alternating integer zooms (`z0`, `z1`) and
/// crossfade smoothly across zoom so neither pool pops at an integer zoom
/// boundary.
#[must_use]
pub(crate) fn volume_lattice(
    zoom: f64,
    eye_world: [f64; 3],
    meters_per_world_unit: f64,
    box_px: f64,
    angle_rad: f64,
    pitch_rad: f64,
) -> VolumeLattice {
    let zf = zoom.floor();
    let frac = (zoom - zf).clamp(0.0, 1.0);
    let is_even = (zf as i64).rem_euclid(2) == 0;
    let (z0, w0, z1, w1) = if is_even { (zf, 1.0 - frac, zf + 1.0, frac) } else { (zf + 1.0, frac, zf, 1.0 - frac) };

    let m_per_world = meters_per_world_unit.max(1e-6);
    let pool = |z_anchor: f64| -> [f32; 4] {
        let world_size_k = TILE_SIZE * 2f64.powf(z_anchor);
        let box_world = (box_px / world_size_k).max(1e-12);
        let box_meters = (box_world * m_per_world).max(1e-6);
        let pe = (eye_world[0] / box_world).rem_euclid(1.0);
        let pn = (-eye_world[1] / box_world).rem_euclid(1.0);
        let pu = (eye_world[2] / box_meters).rem_euclid(1.0);
        let scale = 2f64.powf(zoom - z_anchor);
        [pe as f32, pn as f32, pu as f32, scale as f32]
    };

    let fwd = camera_forward_enu(angle_rad, pitch_rad);
    VolumeLattice {
        eye: [fwd[0], fwd[1], fwd[2], box_px as f32],
        pool0: pool(z0),
        pool1: pool(z1),
        weights: [w0 as f32, w1 as f32],
    }
}

fn col(m: &[f32; 16], c: usize) -> [f32; 4] {
    let i = c * 4;
    [m[i], m[i + 1], m[i + 2], m[i + 3]]
}

fn scale4(v: [f32; 4], s: f32) -> [f32; 4] {
    [v[0] * s, v[1] * s, v[2] * s, v[3] * s]
}

/// Computes the clip-space basis, globe tile anchor, and world-locked
/// dual-octave lattice for one `org.maplibre.mlnrs.plugin.particle-overlay` frame.
#[must_use]
pub(crate) fn overlay_camera_state(frame: Frame<'_>) -> (CameraBasis, VolumeLattice) {
    let view = frame.view();
    let vinfo = view.info();
    let finfo = frame.info();
    let ratio = f64::from(finfo.pixel_ratio.max(1e-6));
    let viewport_w = f64::from(finfo.width) / ratio;
    let viewport_h = f64::from(finfo.height) / ratio;

    let zoom_u = u32::from(vinfo.integer_zoom);
    let tiles = f64::from(1u32 << zoom_u);
    let (center_unwrapped_wx, center_wy) = view
        .world_from_lat_lng(vinfo.center)
        .ok()
        .filter(|&(wx, wy)| wx.is_finite() && wy.is_finite())
        .unwrap_or((0.5, 0.5));
    let wrap = if vinfo.world_wraps {
        center_unwrapped_wx.floor().clamp(f64::from(i16::MIN), f64::from(i16::MAX)) as i32
    } else {
        0
    };
    let center_wx = center_unwrapped_wx - f64::from(wrap);
    let last = tiles as u32 - 1;
    let cx = ((center_wx * tiles).max(0.0) as u32).min(last);
    let cy = ((center_wy * tiles).max(0.0) as u32).min(last);
    let center_tile = DrawTileId::new(TileId::unwrapped(wrap, zoom_u, cx, cy));

    let eye = view.eye_world();
    let world_size = TILE_SIZE * 2f64.powf(vinfo.zoom);
    let m_per_world = view.height_meters_per_world_unit().max(1e-6);
    let meters_per_px = (m_per_world / world_size).max(1e-9);
    let box_px = vinfo.camera_to_center_distance.max(viewport_w.max(viewport_h)).max(256.0);

    let lattice = volume_lattice(vinfo.zoom, eye, m_per_world, box_px, vinfo.angle_rad, vinfo.pitch_rad);

    // Shortest wrapped longitudinal delta keeps the globe tile anchor continuous
    // across the antimeridian while `center_tile` carries the unwrapped world copy.
    let mut d_wx = (eye[0] - center_unwrapped_wx).rem_euclid(1.0);
    if d_wx > 0.5 {
        d_wx -= 1.0;
    }
    let eye_tile_x = ((center_wx + d_wx) * tiles - f64::from(cx)) * EXTENT;
    let eye_tile_y = (eye[1] * tiles - f64::from(cy)) * EXTENT;
    let tu_per_px = EXTENT / (TILE_SIZE * 2f64.powf(vinfo.zoom - f64::from(zoom_u)));

    let m = frame.camera_relative_projection(eye, false);
    let inv_world = (1.0 / world_size) as f32;
    let ground_clip_z = if finfo.has_ground { -1.0 } else { (eye[2] / meters_per_px).max(0.0) as f32 };
    let basis = CameraBasis {
        center_tile,
        c: col(&m, 3),
        x: scale4(col(&m, 0), inv_world),
        y: scale4(col(&m, 1), -inv_world),
        z: scale4(col(&m, 2), meters_per_px as f32),
        anchor_geo: [eye_tile_x as f32, eye_tile_y as f32, eye[2] as f32, tu_per_px as f32],
        m_per_px: meters_per_px as f32,
        ground_clip_z,
    };

    (basis, lattice)
}

#[cfg(test)]
mod tests {
    use approx::assert_abs_diff_eq;

    use super::*;

    #[test]
    fn viewport_density_scales_with_area_and_caps_cleanly() {
        assert_eq!(target_count_for_viewport(0.0, 800.0, 600.0, 900.0), 0.0);
        assert_eq!(target_count_for_viewport(-5.0, 800.0, 600.0, 900.0), 0.0);
        // 200x200 at cam_dist=300: frustum_share = 0.16 * (40_000 / 90_000) = 0.07111...
        // visible = 5 * 4 = 20 -> volume count = 20 / 0.07111... = 281.25.
        assert_abs_diff_eq!(target_count_for_viewport(5.0, 200.0, 200.0, 300.0), 281.25, epsilon = 1e-2);
        assert_eq!(target_count_for_viewport(1_000_000.0, 3840.0, 2160.0, 3240.0), MAX_OCTAVE_COUNT);
    }

    #[test]
    fn quantized_instance_count_stays_stable_within_power_of_two_bands() {
        assert_eq!(quantized_instance_count(0.0), 0);
        assert_eq!(quantized_instance_count(1.0), 2 * MIN_OCTAVE_CAPACITY);
        assert_eq!(quantized_instance_count(10.0), 2 * MIN_OCTAVE_CAPACITY);
        assert_eq!(quantized_instance_count(100.0), 2 * 128);
        assert_eq!(quantized_instance_count(110.0), 2 * 128);

        for count in [16.0_f32, 100.0, 500.0, 4000.0] {
            let per_octave = quantized_instance_count(count) / 2;
            let sum: f32 = (0..per_octave).map(|i| particle_prefix(count, i as f32, count)).sum();
            assert_abs_diff_eq!(sum, count, epsilon = 1.0);
            assert_eq!(particle_prefix(count, per_octave as f32, count), 0.0);
        }
    }

    #[test]
    fn volume_lattice_crossfades_without_jumps_at_integer_zooms() {
        let eye = [0.5, 0.5, 500.0];
        let m_per_world = 40_075_016.0;
        let box_px = 1024.0;
        for z_int in [8.0_f64, 9.0, 14.0, 15.0] {
            let before = volume_lattice(z_int - 1e-5, eye, m_per_world, box_px, 0.0, 0.5);
            let after = volume_lattice(z_int + 1e-5, eye, m_per_world, box_px, 0.0, 0.5);
            assert_abs_diff_eq!(before.weights[0] + before.weights[1], 1.0, epsilon = 1e-5);
            assert_abs_diff_eq!(after.weights[0] + after.weights[1], 1.0, epsilon = 1e-5);
            if before.weights[0] > 0.9 {
                assert!(after.weights[0] > 0.9);
                for k in 0..4 {
                    assert_abs_diff_eq!(before.pool0[k], after.pool0[k], epsilon = 1e-3);
                }
            } else {
                assert!(after.weights[1] > 0.9);
                for k in 0..4 {
                    assert_abs_diff_eq!(before.pool1[k], after.pool1[k], epsilon = 1e-3);
                }
            }
        }
    }

    #[test]
    fn volume_lattice_phase_advances_proportionally_to_pan() {
        let m_per_world = 40_075_016.0;
        let box_px = 1024.0;
        let z = 12.0;
        let box_world = box_px / (TILE_SIZE * 2f64.powf(z));
        let a = volume_lattice(z, [0.5, 0.5, 100.0], m_per_world, box_px, 0.0, 0.0);
        let b = volume_lattice(z, [0.5 + 0.25 * box_world, 0.5, 100.0], m_per_world, box_px, 0.0, 0.0);
        let delta = (b.pool0[0] - a.pool0[0]).rem_euclid(1.0);
        assert_abs_diff_eq!(delta, 0.25, epsilon = 1e-5);
    }
}
