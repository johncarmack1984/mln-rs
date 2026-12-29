//! Pure `f64` sun-aligned shadow frustum fitting and tile-matrix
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

/// The far map covers three times the near width at half the resolution.
/// One far texel spans exactly six near texels, so both grids stay locked
/// as the camera moves. Keep in sync with the shared receiver shaders.
pub(crate) const FAR_SCALE: f64 = 3.0;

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
/// The sun's image plane has one axis across its rays and another along their
/// ground projection, foreshortened by the elevation of the sun.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ShadowFrameReceiver {
    /// `[foreshortening, dv_dz, depth_scale, depth_offset]` for flat Mercator elevation terms.
    pub flat_z: [f32; 4],
    /// Rows 0..2 of the globe shadow linear 3×3 transform (`w = 0`).
    pub globe_rows: [[f32; 4]; 3],
}

/// Per-tile affine shadow receiver coordinates (`32` bytes total).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ShadowTileReceiver {
    /// `[origin_u, origin_v, du_dx, du_dy]` for flat Mercator tile coordinates.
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

/// Horizontal displacement of a shadow per meter of height in map meters.
pub(crate) fn shadow_displacement(light: &EvaluatedLight, view: &View) -> DVec2 {
    if *light.shadow_intensity.uniform() <= 0.0 || *light.intensity.uniform() <= 0.0 {
        return DVec2::ZERO;
    }
    let dir = DVec3::from_array(light_position(light, view).map(f64::from)).normalize_or_zero();
    if dir.z <= 0.0 {
        return DVec2::ZERO;
    }
    (dir.truncate() / dir.z).clamp_length_max(MAX_PROJECTION_POLAR_DEG.to_radians().tan())
}

/// Unprojected frustum ray in uniform world-pixel coordinates `(wx, wy, z_px)`.
#[derive(Clone, Copy)]
struct FrustumRay {
    origin_px: DVec3,
    unit_dir: DVec3,
    origin_z_m: f64,
    dir_z_m: f64,
}

/// Fitted sun-aligned shadow frustum for one frame.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ShadowFit {
    pub(crate) params: ShadowParams,
    pub(crate) frame_receiver: ShadowFrameReceiver,
    /// Depth bias including the normal offset for a horizontal receiver.
    pub(crate) receiver_bias: f32,
    /// Whether the frame needs a second, wider view of the same light.
    pub(crate) cascades: bool,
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
    /// Center in light space and width in world pixels.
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

    /// Fits the sun-aligned orthographic shadow frustum for `view` and `light`.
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
        let [shear_x, shear_y] = shadow_displacement(light, view).to_array();

        let meters_per_pixel = view.meters_per_pixel();
        if !meters_per_pixel.is_finite() || meters_per_pixel <= 0.0 {
            return None;
        }
        let pixels_per_meter = 1.0 / meters_per_pixel;

        let ws = world_size(view.scale());
        let center_px = mercator_center_px(view);
        let inv_proj = proj_matrix.inverse();
        let rays = (inv_proj.is_finite() && ws.is_finite() && ws > 0.0)
            .then(|| build_frustum_rays(view, &inv_proj, ws, pixels_per_meter));
        let (ground_lo, ground_hi) = ground.map_or((0.0, 0.0), |ground| {
            let fallback = ground.range().unwrap_or((0.0, 0.0));
            let Some(rays) = &rays else {
                return fallback;
            };
            let max_dist_px = (VIEW_DISTANCE_CUTOFF_FACTOR * view.camera_to_center_distance())
                .max(1.5 * f64::from(size.width.max(size.height)));

            let center_elev = ground.surface_at(center_px / ws).unwrap_or(f64::midpoint(fallback.0, fallback.1));
            let sample_box = |z_range: (f64, f64)| -> Option<(f64, f64)> {
                let (fp_min, fp_max) = visible_ground_bounds(rays, center_px, max_dist_px, z_range);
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

        // Orthographic image of the scene as seen from the sun. Store height
        // for depth: along any one ray it orders surfaces just like distance
        // from the sun, with much better D16 precision on a wide, flat map.
        let along = unit.truncate().try_normalize().unwrap_or(DVec2::Y);
        let across = DVec2::new(along.y, -along.x);
        let cos = cos_polar.max(min_proj_cos);
        let sin = (1.0 - cos * cos).max(0.0).sqrt();
        // A low sun compresses the ground into a narrow strip of the light
        // image. Recover resolution along V, limiting stretch to 2.5x so tall
        // buildings and ridges stay inside the near square.
        let v_extent = cos.max(0.4);
        let v_scale = cos / v_extent;
        let v_axis = along * v_scale;
        let v_elevation = sin * pixels_per_meter / v_extent;
        let ground_center = ground.and_then(|g| g.surface_at(center_px / ws)).unwrap_or(0.0);
        // Size the near map from viewport diagonal so rotation and tall
        // casters never coarsen XY resolution.
        let diagonal = f64::from(size.width).hypot(f64::from(size.height));
        let side = diagonal * 1.18;
        let texel_px = side / f64::from(map_size);
        let is_globe = view.is_globe();
        // At globe scale the ground curves away from the tangent plane; enable
        // the wider cascade once that drop consumes the near map's margin.
        let curvature = if is_globe {
            let radius = VerticalPerspectiveProjection::GLOBE_RADIUS_METERS;
            let half = (0.5 * diagonal * meters_per_pixel / radius).min(1.0);
            radius * half * half / (1.0 + (1.0 - half * half).sqrt())
        } else {
            0.0
        };
        let offset = view.center_offset();
        let half_span =
            (0.5 * f64::from(size.width) + offset.x.abs()).hypot(0.5 * f64::from(size.height) + offset.y.abs());
        let near_limit = 0.45 * side;
        let viewport_exceeds_near = half_span > near_limit
            || (!is_globe
                && rays.as_ref().is_some_and(|rays| {
                    rays.iter().flatten().any(|ray| {
                        if ray.dir_z_m.abs() <= 1e-9 {
                            return true;
                        }
                        let t = (ground_center - ray.origin_z_m) / ray.dir_z_m;
                        if !t.is_finite() || t <= 0.0 {
                            return true;
                        }
                        let dp = (ray.origin_px + ray.unit_dir * t).truncate() - center_px;
                        !dp.is_finite() || dp.length() > near_limit
                    })
                }));
        let cascades = view.pitch().abs() > 0.25
            || viewport_exceeds_near
            || (raw_hi - ground_center).max(ground_center - raw_lo + curvature) * v_elevation > 0.04 * side;
        let center = DVec2::new(across.dot(center_px), v_axis.dot(center_px) + v_elevation * ground_center);
        let snap = if cascades { 2.0 * FAR_SCALE * texel_px } else { texel_px };
        let snapped_center = if is_globe { center } else { (center / snap).round() * snap };
        let scale = 2.0 / side;
        let flat_ndc_01 = DMat4::from_cols(
            DVec4::new(across.x * scale, -v_axis.x * scale, 0.0, 0.0),
            DVec4::new(across.y * scale, -v_axis.y * scale, 0.0, 0.0),
            DVec4::new(0.0, -v_elevation * scale, -1.0 / slab_m, 0.0),
            DVec4::new(-snapped_center.x * scale, snapped_center.y * scale, z_hi_m / slab_m, 1.0),
        );
        let ndc_to_uvz = ndc_to_shadow_uvz(framebuffer_origin);
        let flat_receiver_matrix = ndc_to_uvz * flat_ndc_01;
        let mut flat_caster_matrix = flat_ndc_01;
        if clip_depth == ClipDepthRange::NegativeOneToOne {
            zero_to_one_clip_z(&mut flat_caster_matrix);
        }

        let outer_side = if cascades { FAR_SCALE * side } else { side };
        let (globe_caster_matrix, globe_receiver_matrix, effective_slab_m) = if is_globe {
            let radius_m = VerticalPerspectiveProjection::GLOBE_RADIUS_METERS;
            let side_radii = (side * meters_per_pixel / radius_m).clamp(1e-7, 1.4);
            let diag = (outer_side * meters_per_pixel / (radius_m * std::f64::consts::SQRT_2 * v_scale)).min(0.95);
            let sagitta = diag * diag / (1.0 + (1.0 - diag * diag).sqrt());
            let globe_slab = slab_m + sagitta * radius_m;
            let (east, south, up) = globe_tangent_frame(view);
            let row_x = (east * across.x + south * across.y) * (2.0 / side_radii);
            let row_y = -(east * v_axis.x + south * v_axis.y + up * (sin / v_extent)) * (2.0 / side_radii);
            let row_z = -up * (radius_m / globe_slab);
            let mut globe_ndc_01 = DMat4::from_cols(
                row_x.extend(0.0),
                row_y.extend(0.0),
                row_z.extend(0.0),
                DVec4::new(0.0, 0.0, 0.0, 1.0),
            )
            .transpose()
                * DMat4::from_translation(-up);
            globe_ndc_01.w_axis.y += 2.0 * sin * ground_center / (side_radii * v_extent * radius_m);
            globe_ndc_01.w_axis.z += z_hi_m / globe_slab;
            let mut caster = globe_ndc_01;
            if clip_depth == ClipDepthRange::NegativeOneToOne {
                zero_to_one_clip_z(&mut caster);
            }
            (caster, ndc_to_uvz * globe_ndc_01, globe_slab)
        } else {
            (DMat4::IDENTITY, DMat4::IDENTITY, slab_m)
        };

        let v_sign = if framebuffer_origin == FramebufferOrigin::TopLeft { 1.0 } else { -1.0 };
        let flat_z = [
            (v_sign * v_scale) as f32,
            flat_receiver_matrix.z_axis.y as f32,
            flat_receiver_matrix.z_axis.z as f32,
            flat_receiver_matrix.w_axis.z as f32,
        ];
        let globe_rows = if is_globe {
            std::array::from_fn(|i| globe_receiver_matrix.row(i).truncate().as_vec3().extend(0.0).to_array())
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

        // Invert the two light axes on the ground using an isotropic square
        // matching vector-tile coordinates.
        let ground_origin = across * snapped_center.x + along * (snapped_center.y / v_scale);
        let half = (across.abs() + along.abs() / v_scale).max_element() * 0.5 * outer_side;
        let flat_ground_bounds = (ground_origin - DVec2::splat(half), ground_origin + DVec2::splat(half));

        Some(ShadowFit {
            params,
            frame_receiver,
            receiver_bias: receiver_bias as f32,
            cascades,
            flat_caster_matrix,
            flat_receiver_matrix,
            globe_caster_matrix,
            globe_receiver_matrix,
            flat_ground_bounds,
            #[cfg(test)]
            flat_center: snapped_center,
            #[cfg(test)]
            flat_side: side,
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

    /// Tile pixels have the same scale on both axes, so the V gradient is a
    /// quarter-turn of the U gradient times the foreshortening.
    #[must_use]
    pub(crate) fn flat_tile_for_world_matrix(&self, tile_to_world: &DMat4) -> [f32; 4] {
        let m = self.flat_receiver_matrix * *tile_to_world;
        [m.w_axis.x as f32, m.w_axis.y as f32, m.x_axis.x as f32, m.y_axis.x as f32]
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

/// Bounds the portion of the elevation grid relevant to the camera.
fn visible_ground_bounds(
    rays: &[Option<FrustumRay>; 8],
    center_px: DVec2,
    max_dist_px: f64,
    (z_lo_m, z_hi_m): (f64, f64),
) -> (DVec2, DVec2) {
    let mut min = center_px;
    let mut max = center_px;
    let mut include = |point: DVec3| {
        if point.is_finite() {
            min = min.min(point.truncate());
            max = max.max(point.truncate());
        }
    };
    let z_mid_m = f64::midpoint(z_lo_m, z_hi_m);
    for ray in rays.iter().flatten() {
        let mut hit_any = false;
        if ray.dir_z_m.abs() > 1e-9 {
            for plane_z_m in [z_lo_m, z_mid_m, z_hi_m] {
                let t = (plane_z_m - ray.origin_z_m) / ray.dir_z_m;
                if t > 0.0 && t <= max_dist_px {
                    let pt = ray.origin_px + ray.unit_dir * t;
                    include(pt);
                    hit_any = true;
                }
            }
        }
        if !hit_any {
            let far = ray.origin_px + ray.unit_dir * max_dist_px;
            include(far);
        }
    }
    (min, max)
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
                    tile_rx.flat[0] + pos.x * tile_rx.flat[2] + pos.y * tile_rx.flat[3],
                    tile_rx.flat[1]
                        + (pos.y * tile_rx.flat[2] - pos.x * tile_rx.flat[3]) * frame_rx.flat_z[0]
                        + frame_rx.flat_z[1] * elev,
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

    #[test]
    fn off_center_focus_enables_far_cascade_to_cover_viewport() {
        let mut transform = Transform::new(ConstrainMode::HeightOnly);
        let _ = transform.resize(Size::new(1200, 600));
        transform.jump_to(&CameraOptions {
            center: Some(LatLng::new(40.7128, -74.0060).unwrap()),
            zoom: Some(16.0),
            pitch: Some(0.0),
            focus: Some(crate::geo::Focus::new(0.25, 0.5)),
            ..CameraOptions::default()
        });
        let view = transform.view().clone();
        let proj = view.projection_matrix_with(view.horizon_near_z(), false);
        let light = eval_light([1.15, 180.0, 30.0], 0.5, 1.0, LightAnchorType::Map);
        let fit = ShadowFit::compute(
            &view,
            &light,
            &proj,
            None,
            (0.0, 10.0),
            2048,
            ClipDepthRange::ZeroToOne,
            FramebufferOrigin::TopLeft,
        )
        .unwrap();
        assert!(fit.cascades, "asymmetric padding extends ground past the near cascade");

        // Wide FOV + moderate pitch also stretches visible ground past the near cascade.
        let mut tall = Transform::new(ConstrainMode::HeightOnly);
        let _ = tall.resize(Size::new(400, 800));
        tall.jump_to(&CameraOptions {
            center: Some(LatLng::new(40.7128, -74.0060).unwrap()),
            zoom: Some(16.0),
            pitch: Some(14.0),
            fov: Some(90.0),
            ..CameraOptions::default()
        });
        let tall_view = tall.view().clone();
        let tall_proj = tall_view.projection_matrix_with(tall_view.horizon_near_z(), false);
        let tall_fit = ShadowFit::compute(
            &tall_view,
            &light,
            &tall_proj,
            None,
            (0.0, 10.0),
            2048,
            ClipDepthRange::ZeroToOne,
            FramebufferOrigin::TopLeft,
        )
        .unwrap();
        assert!(tall_fit.cascades, "wide-FOV perspective reach extends ground past the near cascade");

        // Square viewport at 90° FOV and 14° pitch magnifies far corners laterally.
        let mut square = Transform::new(ConstrainMode::HeightOnly);
        let _ = square.resize(Size::new(800, 800));
        square.jump_to(&CameraOptions {
            center: Some(LatLng::new(40.7128, -74.0060).unwrap()),
            zoom: Some(16.0),
            pitch: Some(14.0),
            fov: Some(90.0),
            ..CameraOptions::default()
        });
        let sq_view = square.view().clone();
        let sq_proj = sq_view.projection_matrix_with(sq_view.horizon_near_z(), false);
        let diag_light = eval_light([1.15, 45.0, 30.0], 0.5, 1.0, LightAnchorType::Map);
        let sq_fit = ShadowFit::compute(
            &sq_view,
            &diag_light,
            &sq_proj,
            None,
            (0.0, 10.0),
            2048,
            ClipDepthRange::ZeroToOne,
            FramebufferOrigin::TopLeft,
        )
        .unwrap();
        assert!(sq_fit.cascades, "wide-FOV far corners extend past the near cascade");
    }
}
