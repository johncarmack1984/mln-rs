//! Pure `f64` ground-aligned oblique shadow frustum fitting and tile-matrix
//! builders for flat Mercator, terrain, and globe projections.

use glam::{DMat4, DVec2, DVec3, DVec4};
use mln_gfx::gpu::{ClipDepthRange, FramebufferOrigin};
use mln_gfx::shaders::layer_ubo::ProjectionUBO;
use mln_style::geo::WrapMode;
use mln_style::range::Range;
use mln_style::types::LightAnchorType;

use crate::camera::{Elevation, VerticalPerspectiveProjection, View};
use crate::draw::projection::{TileTransform, zero_to_one_clip_z};
use crate::geo::world_size;
use crate::render::light::EvaluatedLight;
use crate::render::terrain::TerrainElevation;
use crate::render::tile::RenderTile;
use crate::tile::UnwrappedTileID;

/// Maximum polar angle (in degrees) used for projecting shadow rays so
/// grazing sunlight does not stretch the shadow footprint to infinity.
const MAX_PROJECTION_POLAR_DEG: f64 = 80.0;

/// Polar angle (in degrees) where shadow intensity starts fading smoothly to
/// zero as the sun approaches the horizon at 90°.
const HORIZON_FADE_START_POLAR_DEG: f64 = 85.0;

/// Cutoff of the camera frustum along the view ray, in multiples of
/// `camera_to_center_distance`, so pitched views concentrate shadow resolution
/// near the camera instead of the far horizon.
const VIEW_DISTANCE_CUTOFF_FACTOR: f64 = 2.5;

/// Vertical padding (in meters) added above `z_hi` and below `z_lo` so tops
/// and bottoms of the elevation slab stay strictly inside `[0, 1]` depth.
const SLAB_PADDING_METERS: f64 = 16.0;

/// Minimum vertical slab thickness (in meters) to prevent degeneracy on flat
/// scenes with no tall extrusions.
const MIN_SLAB_THICKNESS_METERS: f64 = 64.0;

/// Viewport corners and edge midpoints sampled when fitting the visible shadow
/// frustum and terrain elevation range.
const FRUSTUM_NDCS: [(f64, f64); 8] =
    [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0), (0.0, -1.0), (0.0, 1.0), (-1.0, 0.0), (1.0, 0.0)];

/// Scalar shadow parameters passed to shadow-receiving shaders.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ShadowParams {
    /// Effective shadow intensity in `[0, 1]` after horizon fade.
    pub intensity: f32,
    /// Neutral shadow darkening for unlit ground.
    pub ground_darkening: f32,
    /// Receiver normal-offset bias in meters (proportional to one shadow texel).
    pub normal_bias_m: f32,
    /// Constant receiver depth bias in normalized `[0, 1]` light-depth space.
    pub depth_bias: f32,
    /// Additional receiver depth bias scaled by `1 - N·L`.
    pub slope_bias: f32,
    /// Reciprocal of the shadow map resolution (`1.0 / map_size`).
    pub texel_size: f32,
}

impl ShadowParams {
    /// Packed `[intensity, normal_bias_m, depth_bias, slope_bias]` for UBOs.
    #[must_use]
    pub const fn packed(&self) -> [f32; 4] {
        [self.intensity, self.normal_bias_m, self.depth_bias, self.slope_bias]
    }
}

/// Per-frame affine shadow receiver transform shared by all tiles of a frame.
///
/// Paired with [`ShadowTileReceiver`] (`32` bytes per tile instead of `128`
/// bytes for two `mat4`s):
/// - Flat Mercator: `u = flat.x + pos.x * flat.z + flat_z.x * elev`,
///   `v = flat.y + pos.y * flat.w + flat_z.y * elev`,
///   `depth = flat_z.w + flat_z.z * elev`.
/// - Globe: `coord = globe.xyz + vec3(dot(globe_rows[0].xyz, offset), dot(globe_rows[1].xyz, offset), dot(globe_rows[2].xyz, offset))`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ShadowFrameReceiver {
    /// `[shear_u, shear_v, z_scale, z_offset]` for flat Mercator elevation terms.
    pub flat_z: [f32; 4],
    /// Rows 0..2 of the globe shadow linear 3×3 transform (`w = 0`).
    pub globe_rows: [[f32; 4]; 3],
}

/// Per-tile affine shadow receiver coordinates (`32` bytes total).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ShadowTileReceiver {
    /// `[u_offset, v_offset, u_scale, v_scale]` for flat Mercator tile coordinates.
    pub flat: [f32; 4],
    /// `[origin_u, origin_v, origin_z, 0.0]` for globe anchor-relative offsets.
    pub globe: [f32; 4],
}

/// The style's light vector in the map's local tangent frame at `view`'s center
/// (`x` east, `y` south, `z` up), rotated with the viewport when
/// `light.anchor == Viewport` and projected from Earth's fixed 3D frame when
/// `light.anchor == Planet`.
///
/// Note that MapLibre's `Position::cartesian()` stores `x` and `y` pointing
/// *away* from the light (in the shadow direction) and `z` pointing *up*
/// toward the light, matching `fill-extrusion`'s inward normals.
#[must_use]
pub fn light_position(light: &EvaluatedLight, view: &View) -> [f32; 3] {
    let raw = light.position.uniform().cartesian();
    match *light.anchor.uniform() {
        LightAnchorType::Map => raw,
        LightAnchorType::Viewport => {
            let angle = view.bearing_rad() + view.roll() - view.north_orientation_angle();
            (glam::Mat3::from_rotation_z(angle as f32) * glam::Vec3::from_array(raw)).to_array()
        }
        LightAnchorType::Planet => {
            let sun = DVec3::new(-f64::from(raw[0]), f64::from(raw[1]), f64::from(raw[2]));
            let (east, south, up) = globe_tangent_frame(view);
            [(-sun.dot(east)) as f32, (-sun.dot(south)) as f32, sun.dot(up) as f32]
        }
    }
}

/// The vector toward the sun in the globe's unit-sphere frame, preserving
/// the style's radial distance.
#[must_use]
pub fn globe_light_position(light: &EvaluatedLight, view: &View) -> [f32; 3] {
    if *light.anchor.uniform() == LightAnchorType::Planet {
        let [x, y, z] = light.position.uniform().cartesian();
        [-x, y, z]
    } else {
        globe_sun_vector(light_position(light, view), view)
    }
}

pub(crate) fn globe_sun_vector(map_light: [f32; 3], view: &View) -> [f32; 3] {
    let [x, y, z] = map_light.map(f64::from);
    let (east, south, up) = globe_tangent_frame(view);
    // Only the horizontal components of the map light point away from the sun.
    (up * z - east * x - south * y).as_vec3().to_array()
}

/// Orthonormal `(east, south, up)` tangent frame on the unit sphere at `view`'s
/// center. `up` is also the unit-sphere position of the map center.
fn globe_tangent_frame(view: &View) -> (DVec3, DVec3, DVec3) {
    let center = view.center(WrapMode::Unwrapped);
    let (sin_lng, cos_lng) = center.longitude().to_radians().sin_cos();
    let (sin_lat, cos_lat) = center.latitude().to_radians().sin_cos();
    let east = DVec3::new(cos_lng, 0.0, -sin_lng);
    let south = DVec3::new(sin_lng * sin_lat, -cos_lat, cos_lng * sin_lat);
    let up = DVec3::new(sin_lng * cos_lat, sin_lat, cos_lng * cos_lat);
    (east, south, up)
}

/// Unprojected frustum ray in uniform world-pixel coordinates `(wx, wy, z_px)`.
#[derive(Clone, Copy)]
struct FrustumRay {
    origin_px: DVec3,
    unit_dir: DVec3,
    origin_z_m: f64,
    dir_z_m: f64,
}

/// Fitted ground-aligned oblique shadow frustum for one frame.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ShadowFit {
    pub(crate) params: ShadowParams,
    pub(crate) frame_receiver: ShadowFrameReceiver,
    /// Depth bias including the normal offset for a horizontal receiver.
    pub(crate) receiver_bias: f32,
    /// Mercator world `(world_px_x, world_px_y, elev_m)` to light NDC.
    pub(crate) flat_caster_matrix: DMat4,
    /// Mercator world `(world_px_x, world_px_y, elev_m)` to shadow `(u, v, depth)`.
    pub(crate) flat_receiver_matrix: DMat4,
    /// Globe unit-sphere position `P` to light NDC (`IDENTITY` when `!view.is_globe()`).
    pub(crate) globe_caster_matrix: DMat4,
    /// Globe unit-sphere position `P` to shadow `(u, v, depth)` (`IDENTITY` when `!view.is_globe()`).
    pub(crate) globe_receiver_matrix: DMat4,
    /// World-pixel `(min, max)` footprint on the flat `z = 0` plane covered by
    /// the shadow map, used to size the flat ground-shadow quad.
    pub(crate) flat_ground_bounds: (DVec2, DVec2),
    /// World-pixel center and side length of the snapped flat shadow square.
    #[cfg(test)]
    pub(crate) flat_center: DVec2,
    #[cfg(test)]
    pub(crate) flat_side: f64,
}

impl ShadowFit {
    /// Preserve the shadow map's precision near the ground even with orbits
    /// hundreds of kilometers up. Receivers at source heights contribute up
    /// to one camera distance. Higher casters still project their footprints
    /// from the light's near plane.
    pub(crate) fn receiver_bounds(view: &View, content: Range<f32>, raised: Range<f32>) -> (f64, f64) {
        let limit = view.camera_to_center_distance() * view.meters_per_pixel();
        (
            f64::from(content.min).min(f64::from(raised.min).max(-limit)),
            f64::from(content.max).max(f64::from(raised.max).min(limit)),
        )
    }

    /// Fits the ground-aligned oblique shadow frustum for `view` and `light`.
    ///
    /// `content_elevation_m` is the `(min_rel, max_rel)` content height range
    /// relative to the ground surface; when `ground` is `Some`, its visible
    /// terrain elevation range is sampled once using the same unprojected
    /// frustum rays used to fit the shadow footprint.
    ///
    /// Returns `None` when shadows are effectively off (`shadow_intensity <= 0`,
    /// `light.intensity <= 0`, sun at or below the horizon, or degenerate view).
    #[must_use]
    #[expect(clippy::too_many_arguments, reason = "shadow fitting takes frame camera, light, terrain, and target caps")]
    pub(crate) fn compute(
        view: &View,
        light: &EvaluatedLight,
        proj_matrix: &DMat4,
        ground: Option<&TerrainElevation>,
        content_elevation_m: (f64, f64),
        map_size: u32,
        clip_depth: ClipDepthRange,
        framebuffer_origin: FramebufferOrigin,
    ) -> Option<Self> {
        let size = view.size();
        if size.is_empty() || map_size == 0 {
            return None;
        }
        let raw_shadow_intensity = f64::from(light.shadow_intensity.uniform().clamp(0.0, 1.0));
        let light_intensity = f64::from(light.intensity.uniform().clamp(0.0, 1.0));
        if raw_shadow_intensity <= 0.0 || light_intensity <= 0.0 {
            return None;
        }

        let raw_light = DVec3::from_array(light_position(light, view).map(f64::from));
        let len = raw_light.length();
        if !len.is_finite() || len <= 1e-6 {
            return None;
        }
        let unit = raw_light / len;
        // `unit.z == cos(polar)`. Sun is at or below the horizon when <= 0.
        let cos_polar = unit.z;
        if cos_polar <= 0.0 {
            return None;
        }
        let fade_start_cos = HORIZON_FADE_START_POLAR_DEG.to_radians().cos();
        let horizon_fade = (cos_polar / fade_start_cos).clamp(0.0, 1.0);
        let intensity = raw_shadow_intensity * horizon_fade;
        if intensity <= 1e-5 {
            return None;
        }

        // Clamp the projection polar angle at 80° so grazing light rays do not
        // blow up the shadow footprint.
        let min_proj_cos = MAX_PROJECTION_POLAR_DEG.to_radians().cos();
        let (shear_x, shear_y) = if cos_polar < min_proj_cos {
            let horiz_len = unit.x.hypot(unit.y).max(1e-9);
            let max_tan = MAX_PROJECTION_POLAR_DEG.to_radians().tan();
            (unit.x / horiz_len * max_tan, unit.y / horiz_len * max_tan)
        } else {
            (unit.x / cos_polar, unit.y / cos_polar)
        };

        let meters_per_pixel = view.meters_per_pixel();
        if !meters_per_pixel.is_finite() || meters_per_pixel <= 0.0 {
            return None;
        }
        let pixels_per_meter = 1.0 / meters_per_pixel;

        let inv_proj = proj_matrix.inverse();
        if !inv_proj.is_finite() {
            return None;
        }
        let ws = world_size(view.scale());
        let center_px = mercator_center_px(view);
        let max_dist_px = (VIEW_DISTANCE_CUTOFF_FACTOR * view.camera_to_center_distance())
            .max(1.5 * f64::from(size.width.max(size.height)));
        let rays = build_frustum_rays(view, &inv_proj, ws, pixels_per_meter);

        let (ground_lo, ground_hi) = ground.map_or((0.0, 0.0), |ground| {
            let fallback = ground.range().unwrap_or((0.0, 0.0));
            if !ws.is_finite() || ws <= 0.0 {
                return fallback;
            }
            let center_elev = ground.surface_at(center_px / ws).unwrap_or(f64::midpoint(fallback.0, fallback.1));
            let sample_box = |z_range: (f64, f64)| -> Option<(f64, f64)> {
                let (fp_min, fp_max) =
                    visible_light_footprint(&rays, center_px, max_dist_px, pixels_per_meter, z_range, (0.0, 0.0))?;
                let span_px = (fp_max.x - fp_min.x).max(fp_max.y - fp_min.y).max(1.0);
                let slab_px = ((z_range.1 - z_range.0).max(0.0) + content_elevation_m.1) * pixels_per_meter;
                let pad_x = (slab_px * shear_x.abs()).min(0.25 * span_px);
                let pad_y = (slab_px * shear_y.abs()).min(0.25 * span_px);
                ground.range_in_world_box(
                    (fp_min.x - pad_x) / ws,
                    (fp_min.y - pad_y) / ws,
                    (fp_max.x + pad_x) / ws,
                    (fp_max.y + pad_y) / ws,
                )
            };
            let (lo0, hi0) = sample_box((center_elev, center_elev)).unwrap_or(fallback);
            let (lo1, hi1) =
                sample_box((lo0 + content_elevation_m.0, hi0 + content_elevation_m.1)).unwrap_or((lo0, hi0));
            (lo0.min(lo1), hi0.max(hi1))
        });
        let raw_lo = ground_lo + content_elevation_m.0;
        let raw_hi = ground_hi + content_elevation_m.1;
        let z_lo_m = raw_lo - SLAB_PADDING_METERS;
        let z_hi_m = raw_hi.max(z_lo_m + MIN_SLAB_THICKNESS_METERS) + SLAB_PADDING_METERS;
        let slab_m = (z_hi_m - z_lo_m).max(MIN_SLAB_THICKNESS_METERS);

        // Compute the visible footprint in world pixels projected along the
        // light onto the `z = 0` reference plane.
        let (min_xy, max_xy) = visible_light_footprint(
            &rays,
            center_px,
            max_dist_px,
            pixels_per_meter,
            (z_lo_m, z_hi_m),
            (shear_x, shear_y),
        )?;

        // Dilate slightly for shadow casters just outside the frustum edge,
        // capped so grazing sun cannot balloon the footprint.
        let slab_px = slab_m * pixels_per_meter;
        let raw_span = (max_xy.x - min_xy.x).max(max_xy.y - min_xy.y).max(1.0);
        let dilate_x = (slab_px * shear_x.abs()).min(0.25 * raw_span);
        let dilate_y = (slab_px * shear_y.abs()).min(0.25 * raw_span);
        let min_x = min_xy.x - dilate_x;
        let max_x = max_xy.x + dilate_x;
        let min_y = min_xy.y - dilate_y;
        let max_y = max_xy.y + dilate_y;

        let raw_side = (max_x - min_x).max(max_y - min_y).max(1.0);
        // Quantize the side length in 1/4-octave steps so minor pitch or zoom
        // jitter keeps texel size stable.
        let quantized_side = 2.0_f64.powf((raw_side.log2() * 4.0).ceil() / 4.0);
        let texel_px = quantized_side / f64::from(map_size);
        let raw_center = DVec2::new(f64::midpoint(min_x, max_x), f64::midpoint(min_y, max_y));
        let is_globe = view.is_globe();
        // Snap center to exact shadow-texel multiples in world ground space.
        let snapped_center = if is_globe {
            raw_center
        } else {
            DVec2::new((raw_center.x / texel_px).round() * texel_px, (raw_center.y / texel_px).round() * texel_px)
        };

        let half_side = 0.5 * quantized_side;
        let inv_half = 1.0 / half_side;
        let inv_slab = 1.0 / slab_m;

        // Ground-aligned oblique projection for flat Mercator:
        //   nx = (wx + shear_x * ppm * zm - cx) / half_side
        //   ny = -(wy + shear_y * ppm * zm - cy) / half_side
        //   nz_01 = (z_hi_m - zm) / slab_m
        let flat_ndc_01 = DMat4::from_cols(
            DVec4::new(inv_half, 0.0, 0.0, 0.0),
            DVec4::new(0.0, -inv_half, 0.0, 0.0),
            DVec4::new(shear_x * pixels_per_meter * inv_half, -shear_y * pixels_per_meter * inv_half, -inv_slab, 0.0),
            DVec4::new(-snapped_center.x * inv_half, snapped_center.y * inv_half, z_hi_m * inv_slab, 1.0),
        );
        let mut flat_caster_matrix = flat_ndc_01;
        if clip_depth == ClipDepthRange::NegativeOneToOne {
            zero_to_one_clip_z(&mut flat_caster_matrix);
        }
        let ndc_to_uvz = ndc_to_shadow_uvz(framebuffer_origin);
        let flat_receiver_matrix = ndc_to_uvz * flat_ndc_01;

        let (globe_caster_matrix, globe_receiver_matrix, effective_slab_m) = if is_globe {
            // Globe oblique projection in the map-center tangent frame `(E, S, U)`,
            // matched in scale and offset to Mercator at the map center so the
            // globe<->Mercator projection transition blends seamlessly.
            let radius_m = VerticalPerspectiveProjection::GLOBE_RADIUS_METERS;
            let side_radii = (quantized_side * meters_per_pixel / radius_m).clamp(1e-7, 1.4);
            let half_radii = 0.5 * side_radii;
            let inv_half_radii = 1.0 / half_radii;

            // Account for sphere curvature across the diagonal of the shadow box.
            let diag_r = (half_radii * std::f64::consts::SQRT_2).min(0.95);
            let sagitta_radii = 1.0 - (1.0 - diag_r * diag_r).sqrt();
            let h_hi = z_hi_m / radius_m;
            let h_lo = (z_lo_m / radius_m) - sagitta_radii;
            let globe_slab_radii = (h_hi - h_lo).max(MIN_SLAB_THICKNESS_METERS / radius_m);
            let inv_globe_slab = 1.0 / globe_slab_radii;

            let (east, south, up) = globe_tangent_frame(view);
            let offset_u = (snapped_center.x - center_px.x) * meters_per_pixel / radius_m;
            let offset_v = (snapped_center.y - center_px.y) * meters_per_pixel / radius_m;

            // Express `(u, v, h) = (dot(P - up, E), dot(P - up, S), dot(P - up, U))`:
            // note `dot(up, E) == 0`, `dot(up, S) == 0`, `dot(up, U) == 1`.
            //   nx = ((dot(P, E) + shear_x * (dot(P, U) - 1)) - offset_u) / half_radii
            //   ny = -((dot(P, S) + shear_y * (dot(P, U) - 1)) - offset_v) / half_radii
            //   nz_01 = (h_hi - (dot(P, U) - 1)) / globe_slab_radii
            let row_x = (east + up * shear_x) * inv_half_radii;
            let row_y = -(south + up * shear_y) * inv_half_radii;
            let row_z = -up * inv_globe_slab;
            let tx = (-shear_x - offset_u) * inv_half_radii;
            let ty = (shear_y + offset_v) * inv_half_radii;
            let tz = (h_hi + 1.0) * inv_globe_slab;

            let globe_ndc_01 = DMat4::from_cols(
                DVec4::new(row_x.x, row_y.x, row_z.x, 0.0),
                DVec4::new(row_x.y, row_y.y, row_z.y, 0.0),
                DVec4::new(row_x.z, row_y.z, row_z.z, 0.0),
                DVec4::new(tx, ty, tz, 1.0),
            );
            let mut caster = globe_ndc_01;
            if clip_depth == ClipDepthRange::NegativeOneToOne {
                zero_to_one_clip_z(&mut caster);
            }
            let receiver = ndc_to_uvz * globe_ndc_01;
            (caster, receiver, globe_slab_radii * radius_m)
        } else {
            (DMat4::IDENTITY, DMat4::IDENTITY, slab_m)
        };

        let flat_z = [
            flat_receiver_matrix.z_axis.x as f32,
            flat_receiver_matrix.z_axis.y as f32,
            flat_receiver_matrix.z_axis.z as f32,
            flat_receiver_matrix.w_axis.z as f32,
        ];
        let globe_rows = if is_globe {
            let r0 = globe_receiver_matrix.row(0);
            let r1 = globe_receiver_matrix.row(1);
            let r2 = globe_receiver_matrix.row(2);
            [
                [r0.x as f32, r0.y as f32, r0.z as f32, 0.0],
                [r1.x as f32, r1.y as f32, r1.z as f32, 0.0],
                [r2.x as f32, r2.y as f32, r2.z as f32, 0.0],
            ]
        } else {
            [[0.0; 4]; 3]
        };
        let frame_receiver = ShadowFrameReceiver { flat_z, globe_rows };

        let direct = light_intensity * cos_polar;
        let ambient = light.ambient().map_or(1.0 - light_intensity, |(_, i)| f64::from(i.clamp(0.0, 1.0)));
        let total = ambient + direct;
        let ground_darkening = if total > 1e-6 { (intensity * direct / total) as f32 } else { 0.0 };

        let texel_meters = texel_px * meters_per_pixel;
        // Normal offset proportional to 1.5 shadow texels keeps self-shadowing
        // acne off walls and roofs without detaching shadows from ground bases.
        let normal_bias = |slab: f64| (1.5 * texel_meters).min(0.15 * slab);
        let normal_bias_m = normal_bias(effective_slab_m);
        // Depth bias covers 16-bit depth quantization plus residual grazing slope.
        let quant = 2.0 / 65535.0;
        let depth_bias = (quant + 0.15 * texel_meters / effective_slab_m).min(0.01);
        let slope_bias = (2.0 * quant + 0.45 * texel_meters / effective_slab_m).min(0.025);

        // Curvature widens the globe slab. Convert the normal offset to
        // depth in each slab before blending, just as shadow_coord_3d does.
        let t = view.projection_transition();
        let flat = normal_bias(slab_m) / slab_m;
        let globe = normal_bias_m / effective_slab_m;
        let receiver_bias = depth_bias + if t > 0.999 { globe } else { flat * (1.0 - t) + globe * t };

        let params = ShadowParams {
            intensity: intensity as f32,
            ground_darkening,
            normal_bias_m: normal_bias_m as f32,
            depth_bias: depth_bias as f32,
            slope_bias: slope_bias as f32,
            texel_size: 1.0 / map_size as f32,
        };

        let flat_ground_bounds = (
            DVec2::new(snapped_center.x - half_side, snapped_center.y - half_side),
            DVec2::new(snapped_center.x + half_side, snapped_center.y + half_side),
        );

        Some(ShadowFit {
            params,
            frame_receiver,
            receiver_bias: receiver_bias as f32,
            flat_caster_matrix,
            flat_receiver_matrix,
            globe_caster_matrix,
            globe_receiver_matrix,
            flat_ground_bounds,
            #[cfg(test)]
            flat_center: snapped_center,
            #[cfg(test)]
            flat_side: quantized_side,
        })
    }

    /// Builds a [`ProjectionUBO`] that projects `tile_id` (with `transform`'s
    /// layer translation) into the shadow map's clip space.
    #[must_use]
    pub(crate) fn caster_projection(
        &self,
        tile_id: &UnwrappedTileID,
        view: &View,
        transform: TileTransform,
    ) -> ProjectionUBO {
        let tile_to_world = translated_tile_matrix(tile_id, view, &transform);
        let fallback_matrix = self.flat_caster_matrix * tile_to_world;
        let mut data = view.projection_data_for_matrix(tile_id, &fallback_matrix);
        let translate = RenderTile::tile_unit_translation(tile_id, transform.translate, transform.anchor, view);
        data.translate = DVec2::new(f64::from(translate[0]), f64::from(translate[1]));
        if view.is_globe() {
            data.main_matrix = self.globe_caster_matrix;
            data.fallback_matrix = fallback_matrix;
        }
        data.ubo()
    }

    /// Compact per-tile shadow coordinates (`32` bytes) paired with
    /// [`ShadowFrameReceiver`].
    #[must_use]
    pub(crate) fn tile_receiver(
        &self,
        tile_id: &UnwrappedTileID,
        view: &View,
        transform: TileTransform,
    ) -> ShadowTileReceiver {
        let is_globe = view.is_globe();
        let needs_flat = !is_globe || view.projection_transition() <= 0.999;
        let flat = if needs_flat {
            let tile_to_world = translated_tile_matrix(tile_id, view, &transform);
            self.flat_tile_for_world_matrix(&tile_to_world)
        } else {
            [0.0; 4]
        };
        let globe = if is_globe {
            let origin = self.globe_receiver_matrix.transform_point3(tile_sphere_anchor(view, tile_id));
            [origin.x as f32, origin.y as f32, origin.z as f32, 0.0]
        } else {
            [0.0; 4]
        };
        ShadowTileReceiver { flat, globe }
    }

    /// Compact flat shadow tile vector `[u_offset, v_offset, u_scale, v_scale]`
    /// for any axis-aligned tile-to-world matrix `tile_to_world`.
    #[must_use]
    pub(crate) fn flat_tile_for_world_matrix(&self, tile_to_world: &DMat4) -> [f32; 4] {
        let sx = tile_to_world.x_axis.x;
        let sy = tile_to_world.y_axis.y;
        let ox = tile_to_world.w_axis.x;
        let oy = tile_to_world.w_axis.y;
        let ru = self.flat_receiver_matrix.x_axis.x;
        let rv = self.flat_receiver_matrix.y_axis.y;
        let tu = self.flat_receiver_matrix.w_axis.x;
        let tv = self.flat_receiver_matrix.w_axis.y;
        [(ru * ox + tu) as f32, (rv * oy + tv) as f32, (ru * sx) as f32, (rv * sy) as f32]
    }
}

fn tile_sphere_anchor(view: &View, tile_id: &UnwrappedTileID) -> DVec3 {
    let anchor = VerticalPerspectiveProjection::tile_anchor(view, tile_id);
    VerticalPerspectiveProjection::tile_coordinates_to_sphere(&anchor, tile_id)
}

/// Maps light NDC (`x, y ∈ [-1, 1]`, `z ∈ [0, 1]`) to shadow texture `(u, v, depth)`.
fn ndc_to_shadow_uvz(origin: FramebufferOrigin) -> DMat4 {
    let v_scale = match origin {
        FramebufferOrigin::TopLeft => -0.5,
        FramebufferOrigin::BottomLeft => 0.5,
    };
    DMat4::from_cols(
        DVec4::new(0.5, 0.0, 0.0, 0.0),
        DVec4::new(0.0, v_scale, 0.0, 0.0),
        DVec4::new(0.0, 0.0, 1.0, 0.0),
        DVec4::new(0.5, 0.5, 0.0, 1.0),
    )
}

/// Map center in world pixels (`[0, world_size]`).
fn mercator_center_px(view: &View) -> DVec2 {
    let center = view.center(WrapMode::Unwrapped);
    let pt = view.world().project(&center, view.scale());
    DVec2::new(pt.x, pt.y)
}

/// Unprojects the 8 viewport corner/midpoint rays once into world-pixel space.
fn build_frustum_rays(view: &View, inv_proj: &DMat4, ws: f64, pixels_per_meter: f64) -> [Option<FrustumRay>; 8] {
    let is_oblique = view.camera_projection().is_oblique();
    let cam_pos_px = view.camera_pose().position * ws;
    FRUSTUM_NDCS.map(|(nx, ny)| {
        let p0 = unproject(inv_proj, DVec4::new(nx, ny, 0.0, 1.0))?;
        let p1 = unproject(inv_proj, DVec4::new(nx, ny, 0.5, 1.0))?;
        let o_px = DVec3::new(p0.x, p0.y, p0.z * pixels_per_meter);
        let b_px = DVec3::new(p1.x, p1.y, p1.z * pixels_per_meter);
        let dir_px = b_px - o_px;
        let dir_len = dir_px.length();
        if dir_len <= 1e-9 {
            return None;
        }
        let unit_dir = dir_px / dir_len;
        let origin_px = if is_oblique { o_px } else { cam_pos_px };
        Some(FrustumRay {
            origin_px,
            unit_dir,
            origin_z_m: origin_px.z / pixels_per_meter,
            dir_z_m: unit_dir.z / pixels_per_meter,
        })
    })
}

/// Computes the world-pixel bounding box of the visible camera frustum
/// (clamped to `max_dist_px` and elevation slab `z_range_m`) projected along
/// the light onto `z = 0`.
fn visible_light_footprint(
    rays: &[Option<FrustumRay>; 8],
    center_px: DVec2,
    max_dist_px: f64,
    pixels_per_meter: f64,
    (z_lo_m, z_hi_m): (f64, f64),
    (shear_x, shear_y): (f64, f64),
) -> Option<(DVec2, DVec2)> {
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;

    let mut include = |wx: f64, wy: f64, zm: f64| {
        if !wx.is_finite() || !wy.is_finite() || !zm.is_finite() {
            return;
        }
        let z_px = zm * pixels_per_meter;
        let gx = wx + shear_x * z_px;
        let gy = wy + shear_y * z_px;
        min_x = min_x.min(gx);
        min_y = min_y.min(gy);
        max_x = max_x.max(gx);
        max_y = max_y.max(gy);
    };

    // Always include the map center at both ends of the slab so even extreme
    // camera states never yield an empty box.
    include(center_px.x, center_px.y, z_lo_m);
    include(center_px.x, center_px.y, z_hi_m);

    let z_mid_m = f64::midpoint(z_lo_m, z_hi_m);
    for ray in rays.iter().flatten() {
        let mut hit_any = false;
        if ray.dir_z_m.abs() > 1e-9 {
            for plane_z_m in [z_lo_m, z_mid_m, z_hi_m] {
                let t = (plane_z_m - ray.origin_z_m) / ray.dir_z_m;
                if t > 0.0 && t <= max_dist_px {
                    let pt = ray.origin_px + ray.unit_dir * t;
                    include(pt.x, pt.y, plane_z_m);
                    hit_any = true;
                }
            }
        }
        // If a corner ray points above the horizon (doesn't hit the slab within
        // `max_dist_px`), clamp it at `max_dist_px` and project to the slab.
        if !hit_any {
            let far = ray.origin_px + ray.unit_dir * max_dist_px;
            include(far.x, far.y, (far.z / pixels_per_meter).clamp(z_lo_m, z_hi_m));
            include(far.x, far.y, z_lo_m);
            include(far.x, far.y, z_hi_m);
        }
    }

    if !min_x.is_finite() || !max_x.is_finite() || !min_y.is_finite() || !max_y.is_finite() {
        return None;
    }
    Some((DVec2::new(min_x, min_y), DVec2::new(max_x, max_y)))
}

fn unproject(inv_proj: &DMat4, clip: DVec4) -> Option<DVec3> {
    let p = *inv_proj * clip;
    if !p.is_finite() || p.w.abs() <= 1e-12 {
        return None;
    }
    Some(p.truncate() / p.w)
}

fn translated_tile_matrix(tile_id: &UnwrappedTileID, view: &View, transform: &TileTransform) -> DMat4 {
    let mut matrix = view.tile_matrix(tile_id);
    let [tx, ty] = transform.translate;
    if tx != 0.0 || ty != 0.0 {
        let [dx, dy] = RenderTile::tile_unit_translation(tile_id, transform.translate, transform.anchor, view);
        matrix *= DMat4::from_translation(DVec3::new(f64::from(dx), f64::from(dy), 0.0));
    }
    matrix
}

#[cfg(test)]
mod tests {
    use mln_style::PropertyEvaluationParameters;
    use mln_style::geo::LatLng;
    use mln_style::light::Light;
    use mln_style::size::Size;
    use mln_style::tile_id::CanonicalTileID;
    use mln_style::types::Position;

    use super::*;
    use crate::camera::transform::Transform;
    use crate::camera::{CameraOptions, CameraProjection, ConstrainMode, ViewProjection};
    use crate::render::light::RenderLight;

    fn eval_light(pos: [f32; 3], intensity: f32, shadow_intensity: f32, anchor: LightAnchorType) -> EvaluatedLight {
        let mut light = Light::new();
        light.properties.position.value = mln_style::property::value::PropertyValue::Constant(Position::new(pos));
        light.properties.intensity.value = mln_style::property::value::PropertyValue::Constant(intensity);
        light.properties.shadow_intensity.value = mln_style::property::value::PropertyValue::Constant(shadow_intensity);
        light.properties.anchor.value = mln_style::property::value::PropertyValue::Constant(anchor);
        let mut render = RenderLight::new(std::sync::Arc::new(light));
        let params = PropertyEvaluationParameters::new(15.0);
        render.evaluate(&params);
        render.evaluated().clone()
    }

    fn make_view(lat: f64, lng: f64, zoom: f64, pitch: f64, bearing: f64, projection: ViewProjection) -> View {
        let mut transform = Transform::new(ConstrainMode::HeightOnly);
        let _ = transform.resize(Size::new(512, 512));
        transform.set_projection(projection);
        transform.jump_to(&CameraOptions {
            center: Some(LatLng::new(lat, lng).unwrap()),
            zoom: Some(zoom),
            pitch: Some(pitch),
            bearing: Some(bearing),
            ..CameraOptions::default()
        });
        transform.view().clone()
    }

    #[test]
    fn fit_returns_none_when_shadow_or_light_is_off_or_below_horizon() {
        let view = make_view(37.7749, -122.4194, 15.0, 45.0, 0.0, ViewProjection::mercator());
        let proj = view.projection_matrix_with(view.horizon_near_z(), false);
        let zero_shadow = eval_light([1.15, 210.0, 30.0], 0.5, 0.0, LightAnchorType::Map);
        assert!(
            ShadowFit::compute(
                &view,
                &zero_shadow,
                &proj,
                None,
                (0.0, 100.0),
                1024,
                ClipDepthRange::ZeroToOne,
                FramebufferOrigin::TopLeft,
            )
            .is_none()
        );
        let zero_light = eval_light([1.15, 210.0, 30.0], 0.0, 1.0, LightAnchorType::Map);
        assert!(
            ShadowFit::compute(
                &view,
                &zero_light,
                &proj,
                None,
                (0.0, 100.0),
                1024,
                ClipDepthRange::ZeroToOne,
                FramebufferOrigin::TopLeft,
            )
            .is_none()
        );
        let below_horizon = eval_light([1.15, 210.0, 95.0], 0.5, 1.0, LightAnchorType::Map);
        assert!(
            ShadowFit::compute(
                &view,
                &below_horizon,
                &proj,
                None,
                (0.0, 100.0),
                1024,
                ClipDepthRange::ZeroToOne,
                FramebufferOrigin::TopLeft,
            )
            .is_none()
        );
    }

    #[test]
    fn tower_top_casts_shadow_away_from_ssw_sun_to_nne_ground_point() {
        let view = make_view(0.0, 0.0, 15.0, 45.0, 0.0, ViewProjection::mercator());
        let proj = view.projection_matrix_with(view.horizon_near_z(), false);
        // Azimuth 210° (SSW), polar 30° from zenith -> shadow falls NNE (+east, -south).
        let light = eval_light([1.15, 210.0, 30.0], 0.5, 1.0, LightAnchorType::Map);
        let fit = ShadowFit::compute(
            &view,
            &light,
            &proj,
            None,
            (0.0, 200.0),
            2048,
            ClipDepthRange::ZeroToOne,
            FramebufferOrigin::TopLeft,
        )
        .unwrap();

        let center = mercator_center_px(&view);
        let ppm = 1.0 / view.meters_per_pixel();
        let height_m = 100.0;
        let polar = 30.0_f64.to_radians();
        let az = (210.0_f64 + 90.0).to_radians();
        let expected_dx_px = az.cos() * polar.tan() * height_m * ppm;
        let expected_dy_px = az.sin() * polar.tan() * height_m * ppm;
        assert!(expected_dx_px > 0.0 && expected_dy_px < 0.0, "shadow moves east (+x) and north (-y)");

        let tower_top = fit.flat_receiver_matrix * DVec4::new(center.x, center.y, height_m, 1.0);
        let shadow_tip =
            fit.flat_receiver_matrix * DVec4::new(center.x + expected_dx_px, center.y + expected_dy_px, 0.0, 1.0);
        assert!((tower_top.x - shadow_tip.x).abs() < 1e-6, "same shadow u");
        assert!((tower_top.y - shadow_tip.y).abs() < 1e-6, "same shadow v");
        assert!(tower_top.z < shadow_tip.z, "tower top is nearer sun than ground");
        assert!(tower_top.z > 0.0 && shadow_tip.z < 1.0, "both depths strictly inside [0, 1]");
    }

    #[test]
    fn compact_tile_receiver_matches_world_receiver_matrices_on_flat_and_globe() {
        let light = eval_light([1.15, 210.0, 30.0], 0.5, 1.0, LightAnchorType::Map);
        for projection in [ViewProjection::mercator(), ViewProjection::vertical_perspective()] {
            let view = make_view(37.7749, -122.4194, 15.0, 45.0, 20.0, projection);
            let proj = view.projection_matrix_with(view.horizon_near_z(), false);
            let fit = ShadowFit::compute(
                &view,
                &light,
                &proj,
                None,
                (0.0, 200.0),
                2048,
                ClipDepthRange::ZeroToOne,
                FramebufferOrigin::TopLeft,
            )
            .unwrap();
            let tile = UnwrappedTileID::with_wrap(0, CanonicalTileID::new(15, 5240, 12666));
            let tile_rx = fit.tile_receiver(&tile, &view, TileTransform::NONE);
            let frame_rx = fit.frame_receiver;

            if view.is_globe() {
                let offset = glam::Vec3::new(1e-4, -2e-4, 3e-4);
                let anchor = tile_sphere_anchor(&view, &tile);
                let full = fit.globe_receiver_matrix.transform_point3(anchor + offset.as_dvec3()).as_vec3();
                let compact = glam::Vec3::new(tile_rx.globe[0], tile_rx.globe[1], tile_rx.globe[2])
                    + glam::Vec3::new(
                        glam::Vec3::from_slice(&frame_rx.globe_rows[0][..3]).dot(offset),
                        glam::Vec3::from_slice(&frame_rx.globe_rows[1][..3]).dot(offset),
                        glam::Vec3::from_slice(&frame_rx.globe_rows[2][..3]).dot(offset),
                    );
                assert!((full - compact).length() < 1e-6, "globe mismatch: {full:?} vs {compact:?}");
            } else {
                let pos = glam::Vec2::new(2345.0, 6123.0);
                let elev = 75.0_f32;
                let tile_to_world = translated_tile_matrix(&tile, &view, &TileTransform::NONE);
                let full = (fit.flat_receiver_matrix * tile_to_world)
                    .transform_point3(DVec3::new(f64::from(pos.x), f64::from(pos.y), f64::from(elev)))
                    .as_vec3();
                let compact = glam::Vec3::new(
                    tile_rx.flat[0] + pos.x * tile_rx.flat[2] + frame_rx.flat_z[0] * elev,
                    tile_rx.flat[1] + pos.y * tile_rx.flat[3] + frame_rx.flat_z[1] * elev,
                    frame_rx.flat_z[3] + frame_rx.flat_z[2] * elev,
                );
                assert!((full - compact).length() < 1e-6, "flat mismatch: {full:?} vs {compact:?}");
            }
        }
    }

    #[test]
    fn flat_texel_grid_stays_locked_under_sub_texel_pan() {
        let light = eval_light([1.15, 210.0, 30.0], 0.5, 1.0, LightAnchorType::Map);
        let view_a = make_view(37.7749, -122.4194, 15.0, 45.0, 0.0, ViewProjection::mercator());
        let view_b = make_view(37.774_901, -122.419_399, 15.0, 45.0, 0.0, ViewProjection::mercator());
        let proj_a = view_a.projection_matrix_with(view_a.horizon_near_z(), false);
        let proj_b = view_b.projection_matrix_with(view_b.horizon_near_z(), false);
        let fit_a = ShadowFit::compute(
            &view_a,
            &light,
            &proj_a,
            None,
            (0.0, 100.0),
            1024,
            ClipDepthRange::ZeroToOne,
            FramebufferOrigin::TopLeft,
        )
        .unwrap();
        let fit_b = ShadowFit::compute(
            &view_b,
            &light,
            &proj_b,
            None,
            (0.0, 100.0),
            1024,
            ClipDepthRange::ZeroToOne,
            FramebufferOrigin::TopLeft,
        )
        .unwrap();
        assert_eq!(fit_a.flat_side, fit_b.flat_side);
        let texel = fit_a.flat_side / 1024.0;
        let shift_x = (fit_b.flat_center.x - fit_a.flat_center.x) / texel;
        let shift_y = (fit_b.flat_center.y - fit_a.flat_center.y) / texel;
        assert!((shift_x - shift_x.round()).abs() < 1e-9, "x snaps to whole texels: {shift_x}");
        assert!((shift_y - shift_y.round()).abs() < 1e-9, "y snaps to whole texels: {shift_y}");
    }

    #[test]
    fn globe_and_flat_receiver_matrices_agree_at_map_center() {
        let view = make_view(37.7749, -122.4194, 15.0, 45.0, 20.0, ViewProjection::vertical_perspective());
        let proj = view.projection_matrix_with(view.horizon_near_z(), false);
        let light = eval_light([1.15, 210.0, 30.0], 0.5, 1.0, LightAnchorType::Map);
        let fit = ShadowFit::compute(
            &view,
            &light,
            &proj,
            None,
            (0.0, 200.0),
            2048,
            ClipDepthRange::ZeroToOne,
            FramebufferOrigin::TopLeft,
        )
        .unwrap();

        let center_px = mercator_center_px(&view);
        let (_, _, up) = globe_tangent_frame(&view);
        let elev_m = 80.0;
        let flat_pt = fit.flat_receiver_matrix * DVec4::new(center_px.x, center_px.y, elev_m, 1.0);
        let globe_pt = fit.globe_receiver_matrix
            * (up * (1.0 + elev_m / VerticalPerspectiveProjection::GLOBE_RADIUS_METERS)).extend(1.0);
        assert!((flat_pt.x - globe_pt.x).abs() < 1e-4, "u mismatch: {} vs {}", flat_pt.x, globe_pt.x);
        assert!((flat_pt.y - globe_pt.y).abs() < 1e-4, "v mismatch: {} vs {}", flat_pt.y, globe_pt.y);
        assert!(globe_pt.z > 0.0 && globe_pt.z < 1.0);
    }

    #[test]
    fn oblique_camera_and_horizon_fade_stay_valid() {
        let mut transform = Transform::new(ConstrainMode::HeightOnly);
        let _ = transform.resize(Size::new(512, 512));
        transform.set_camera_projection(CameraProjection::Oblique { height_offset: DVec2::new(0.25, -0.5) });
        transform.jump_to(&CameraOptions {
            center: Some(LatLng::new(40.7128, -74.0060).unwrap()),
            zoom: Some(15.0),
            pitch: Some(0.0),
            ..CameraOptions::default()
        });
        let view = transform.view().clone();
        let proj = view.projection_matrix_with(view.horizon_near_z(), false);
        let grazing = eval_light([1.15, 180.0, 87.5], 0.5, 1.0, LightAnchorType::Map);
        let fit = ShadowFit::compute(
            &view,
            &grazing,
            &proj,
            None,
            (0.0, 150.0),
            1024,
            ClipDepthRange::NegativeOneToOne,
            FramebufferOrigin::BottomLeft,
        )
        .unwrap();
        assert!(fit.params.intensity > 0.0 && fit.params.intensity < 1.0, "fades near horizon");
        let tile = UnwrappedTileID::with_wrap(0, CanonicalTileID::new(15, 9649, 12320));
        let ubo = fit.caster_projection(&tile, &view, TileTransform::NONE);
        assert!(ubo.matrix.iter().all(|v| v.is_finite()));
    }
}
