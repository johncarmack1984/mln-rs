use glam::{DMat4, DVec2, DVec3, Vec3};
use mln_gfx::color_mode::ColorMode;
use mln_gfx::cull_face_mode::CullFaceMode;
use mln_gfx::gpu::{Gpu, Scissor, ShaderKey};
use mln_gfx::projection_variant::ProjectionVariant;
use mln_gfx::{AttributeDataType, DepthMaskType, DrawMode, Size};
use mln_style::color::Color;
use mln_style::sky::SkyPaint;

use crate::camera::View;
use crate::draw::context::Context;
use crate::draw::draws::{Depth, Draw, SingleDraw, SubLayer};
use crate::draw::indexes::DrawIndexes;
use crate::draw::objects::{DrawGeometry, Mesh, Textures, raw_vertices};
use crate::draw::projection::globe_ray_matrix;
use crate::draw::range::DrawRange;
use crate::draw::vertex_attribute::Uniforms;
use crate::render::light::GroundLight;
use crate::render::paint_parameters::PaintParameters;
use crate::render::static_data::RenderStaticData;
use crate::shaders::programs;
use crate::shaders::ubo::{AtmospherePropsUBO, SkyPropsUBO};

/// A fullscreen quad in the translucent pass at `depth`.
fn fullscreen_draw(context: &mut Context, shader: ShaderKey, color_mode: ColorMode, depth: Depth) -> SingleDraw {
    let corners: [[i16; 2]; 4] = [[-1, -1], [1, -1], [-1, 1], [1, 1]];
    let vertices = bytemuck::cast_slice(&corners).to_vec();
    let geometry = DrawGeometry {
        vertices: raw_vertices("pos", vertices, corners.len(), AttributeDataType::Short2),
        vertex_count: corners.len(),
        mode: DrawMode::Triangles(),
        indexes: DrawIndexes::new(RenderStaticData::quad_triangle_indices()),
        ranges: vec![DrawRange::indexes(6)],
        instances: None,
    };
    let mesh = Mesh::new(context, shader, color_mode, CullFaceMode::disabled(), geometry, Textures::default());
    SingleDraw::new(mesh, Draw { depth, ..Draw::DEFAULT })
}

/// Padding in device pixels added around computed sky and atmosphere scissor
/// rects so rasterization near the horizon or limb never clips boundary pixels.
const SCISSOR_PAD: f64 = 2.0;

fn intersect_scissor(a: Scissor, b: Scissor) -> Scissor {
    let x0 = a.x.max(b.x);
    let y0 = a.y.max(b.y);
    let x1 = a.x.saturating_add(a.width).min(b.x.saturating_add(b.width));
    let y1 = a.y.saturating_add(a.height).min(b.y.saturating_add(b.height));
    Scissor { x: x0, y: y0, width: x1.saturating_sub(x0), height: y1.saturating_sub(y0) }
}

/// Conservative screen-space scissor covering the flat-Mercator sky half-plane
/// (`dot(pixel - horizon, normal) > 0`), padded by 2 px and intersected with
/// `frame_scissor`. Returns `None` when the horizon lies completely off-screen
/// or outside `frame_scissor`.
fn mercator_sky_scissor(
    viewport_size: Size,
    frame_scissor: Scissor,
    normal: DVec2,
    horizon_distance: f64,
) -> Option<Scissor> {
    let clipped_frame = frame_scissor.clamp(viewport_size);
    if clipped_frame.is_empty() {
        return None;
    }
    let w = f64::from(viewport_size.width);
    let h = f64::from(viewport_size.height);
    let (nx, ny) = (normal.x, normal.y);
    if horizon_distance.is_nan() || !nx.is_finite() || !ny.is_finite() {
        return Some(clipped_frame);
    }
    if 0.5 * w * nx.abs() + 0.5 * h * ny.abs() - horizon_distance <= 0.0 {
        return None;
    }

    let signed = |px: f64, py: f64| (px - 0.5 * w) * nx + (py - 0.5 * h) * ny - horizon_distance;
    let mut min_px = f64::INFINITY;
    let mut max_px = f64::NEG_INFINITY;
    let mut min_py = f64::INFINITY;
    let mut max_py = f64::NEG_INFINITY;
    let mut include = |px: f64, py: f64| {
        min_px = min_px.min(px);
        max_px = max_px.max(px);
        min_py = min_py.min(py);
        max_py = max_py.max(py);
    };
    for (px, py) in [(0.0, 0.0), (w, 0.0), (0.0, h), (w, h)] {
        if signed(px, py) >= 0.0 {
            include(px, py);
        }
    }
    if ny != 0.0 {
        let py_left = 0.5 * h + (horizon_distance + 0.5 * w * nx) / ny;
        if (0.0..=h).contains(&py_left) {
            include(0.0, py_left);
        }
        let py_right = 0.5 * h + (horizon_distance - 0.5 * w * nx) / ny;
        if (0.0..=h).contains(&py_right) {
            include(w, py_right);
        }
    }
    if nx != 0.0 {
        let px_bottom = 0.5 * w + (horizon_distance + 0.5 * h * ny) / nx;
        if (0.0..=w).contains(&px_bottom) {
            include(px_bottom, 0.0);
        }
        let px_top = 0.5 * w + (horizon_distance - 0.5 * h * ny) / nx;
        if (0.0..=w).contains(&px_top) {
            include(px_top, h);
        }
    }
    if !min_px.is_finite() || !min_py.is_finite() {
        return None;
    }

    // Shader `pixel.y` increases bottom-to-top (`(ndc_y * 0.5 + 0.5) * h`),
    // while `Scissor::y` is top-left (`sy = h - py`).
    let sx0 = (min_px.floor() - SCISSOR_PAD).clamp(0.0, w) as u32;
    let sx1 = (max_px.ceil() + SCISSOR_PAD).clamp(0.0, w) as u32;
    let sy0 = ((h - max_py).floor() - SCISSOR_PAD).clamp(0.0, h) as u32;
    let sy1 = ((h - min_py).ceil() + SCISSOR_PAD).clamp(0.0, h) as u32;
    let rect = Scissor { x: sx0, y: sy0, width: sx1.saturating_sub(sx0), height: sy1.saturating_sub(sy0) };
    let scissor = intersect_scissor(rect, clipped_frame);
    (!scissor.is_empty()).then_some(scissor)
}

/// Conservative screen-space scissor covering the globe + atmosphere/halo
/// bounding sphere (`r = 1.0 + extra_radius`), padded by 2 px and intersected
/// with `frame_scissor`. Falls back to `frame_scissor` when the camera is
/// inside or near the sphere or the sphere crosses the camera eye plane.
fn atmosphere_scissor(
    view: &View,
    camera: DVec3,
    viewport_size: Size,
    frame_scissor: Scissor,
    extra_radius: f64,
) -> Scissor {
    let clipped_frame = frame_scissor.clamp(viewport_size);
    let radius = 1.0 + extra_radius.max(0.0);
    if camera.length() <= radius * 1.01 {
        return clipped_frame;
    }
    let vp = view.globe_view_projection_matrix();
    let row_x = vp.row(0);
    let row_y = vp.row(1);
    let row_w = vp.row(3);
    let (mx, tx) = (row_x.truncate(), row_x.w);
    let (my, ty) = (row_y.truncate(), row_y.w);
    let (mw, tw) = (row_w.truncate(), row_w.w);

    // Every point on the sphere must lie strictly in front of the camera eye
    // plane (`W(p) = mw · p + tw > 0` for all `|p| <= radius`).
    let w_min = tw - radius * mw.length();
    if !w_min.is_finite() || w_min <= 1e-6 {
        return clipped_frame;
    }
    let r2 = radius * radius;
    let a = tw * tw - r2 * mw.length_squared();
    if !a.is_finite() || a <= 0.0 {
        return clipped_frame;
    }
    let axis_bounds = |m: DVec3, t: f64| -> Option<(f64, f64)> {
        let b = t * tw - r2 * m.dot(mw);
        let c = t * t - r2 * m.length_squared();
        let root = (b * b - a * c).max(0.0).sqrt();
        let lo = (b - root) / a;
        let hi = (b + root) / a;
        (lo.is_finite() && hi.is_finite()).then_some((lo, hi))
    };
    let (Some((ndc_x0, ndc_x1)), Some((ndc_y0, ndc_y1))) = (axis_bounds(mx, tx), axis_bounds(my, ty)) else {
        return clipped_frame;
    };

    let w = f64::from(viewport_size.width);
    let h = f64::from(viewport_size.height);
    let x0 = (((ndc_x0 * 0.5 + 0.5) * w).floor() - SCISSOR_PAD).clamp(0.0, w) as u32;
    let x1 = (((ndc_x1 * 0.5 + 0.5) * w).ceil() + SCISSOR_PAD).clamp(0.0, w) as u32;
    let y0 = (((0.5 - 0.5 * ndc_y1) * h).floor() - SCISSOR_PAD).clamp(0.0, h) as u32;
    let y1 = (((0.5 - 0.5 * ndc_y0) * h).ceil() + SCISSOR_PAD).clamp(0.0, h) as u32;
    let rect = Scissor { x: x0, y: y0, width: x1.saturating_sub(x0), height: y1.saturating_sub(y0) };
    intersect_scissor(rect, clipped_frame)
}

/// The atmosphere's height in the globe's radii: 100 km over the Earth's.
const ATMOSPHERE_HEIGHT: f64 = 100_000.0 / 6_371_000.0;

/// How much of the atmosphere's glow shows from a camera `altitude` radii
/// above sea level. Seen from inside, the atmosphere is the sky rather than a
/// glow around the planet: none of it shows within its height, and all of it
/// from ten times its height up, eased between.
pub(super) fn atmosphere_altitude_blend(altitude: f64) -> f64 {
    let x = ((altitude - ATMOSPHERE_HEIGHT) / (9.0 * ATMOSPHERE_HEIGHT)).clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

fn color_components(color: Color) -> [f32; 4] {
    color.to_premultiplied()
}

/// Owns the source-independent fullscreen passes used by the root `sky` style property.
///
/// The sky is rendered before style layers: above a flat horizon on Mercator,
/// and above the planet's limb on the globe, where it shows only from within
/// the atmosphere. The physical atmosphere is rendered after them, against the
/// globe depth prepass, so the planet correctly occludes it.
/// A cached fullscreen draw paired with its active scissor for the current frame.
/// `scissor.is_some()` is the single source of truth for whether the draw runs.
#[derive(Default)]
struct ScissoredDraw {
    draw: Option<SingleDraw>,
    scissor: Option<Scissor>,
}

impl ScissoredDraw {
    fn active_mut(&mut self) -> Option<&mut SingleDraw> {
        self.scissor.is_some().then_some(self.draw.as_mut()).flatten()
    }

    fn render(&mut self, gpu: &mut dyn Gpu, parameters: &mut PaintParameters<'_>, layer: u32) {
        let (Some(scissor), Some(draw)) = (self.scissor, &mut self.draw) else {
            return;
        };
        parameters.pass_state.pass = crate::render::pass::Pass::Translucent;
        parameters.pass_state.current_layer = layer;
        let prev_scissor = parameters.pass_state.scissor_rect;
        parameters.pass_state.scissor_rect = scissor;
        draw.render(gpu, parameters);
        parameters.pass_state.scissor_rect = prev_scissor;
    }
}

#[derive(Default)]
pub(crate) struct SkyPass {
    sky: ScissoredDraw,
    atmosphere: ScissoredDraw,
}

impl SkyPass {
    pub(crate) fn update(
        &mut self,
        gpu: &mut dyn Gpu,
        parameters: &mut PaintParameters<'_>,
        evaluated: Option<SkyPaint<'_>>,
    ) {
        let state = parameters.view();
        let viewport_size = parameters.renderable_size;
        let frame_scissor = parameters.frame_scissor;
        let pixel_ratio = parameters.pixel_ratio;
        let light = parameters.light;
        let context = &mut *parameters.context;

        let Some(evaluated) = evaluated.filter(|_| !viewport_size.is_empty()) else {
            self.sky = ScissoredDraw::default();
            self.atmosphere = ScissoredDraw::default();
            return;
        };

        let projection_transition = state.projection_transition().clamp(0.0, 1.0);
        let sky_blend = projection_transition as f32;
        let globe_camera = state.is_globe().then(|| state.globe_camera_position());
        let camera_altitude = globe_camera.map(|camera| camera.length() - 1.0);
        let altitude_fade = camera_altitude.map_or(0.0, atmosphere_altitude_blend) as f32;
        let surface_blend = evaluated.atmosphere_blend().clamp(0.0, 1.0) * altitude_fade;
        let rim_blend = evaluated.resolved_atmosphere_rim_blend() * altitude_fade;
        let sky_atmosphere_blend = surface_blend.max(rim_blend);

        let sky_color = color_components(evaluated.sky_color());
        let horizon_color = color_components(evaluated.horizon_color());
        let horizon_distance = state.sky_horizon() * f64::from(pixel_ratio);
        let normal_dvec = state.up_the_map();

        let sky_transparent = sky_color[3] == 0.0 && horizon_color[3] == 0.0;
        let sky_above_globe_atmosphere =
            sky_blend >= 1.0 && camera_altitude.is_some_and(|alt| alt >= 10.0 * ATMOSPHERE_HEIGHT);

        self.sky.scissor = if sky_transparent || sky_above_globe_atmosphere {
            None
        } else if sky_blend == 0.0 {
            mercator_sky_scissor(viewport_size, frame_scissor, normal_dvec, horizon_distance)
        } else {
            let clipped = frame_scissor.clamp(viewport_size);
            (!clipped.is_empty()).then_some(clipped)
        };

        if self.sky.scissor.is_some() {
            let sky = self.sky.draw.get_or_insert_with(|| {
                let shader = context.shader_key(&programs::SKY, Uniforms::default(), ProjectionVariant::Mercator);
                let depth = Depth::Layer { sub_layer: SubLayer::L0, mask: DepthMaskType::ReadWrite };
                fullscreen_draw(context, shader, ColorMode::alpha_blended(), depth)
            });
            let normal = normal_dvec.as_vec2().to_array();
            let horizon = [
                (f64::from(viewport_size.width) * 0.5 + f64::from(normal[0]) * horizon_distance) as f32,
                (f64::from(viewport_size.height) * 0.5 + f64::from(normal[1]) * horizon_distance) as f32,
            ];
            let (inv_view_projection, globe_center) = match globe_camera {
                Some(camera) => (globe_ray_matrix(state), (-camera).as_vec3().extend(0.0)),
                None => (DMat4::IDENTITY, glam::Vec4::ZERO),
            };
            let props = SkyPropsUBO {
                sky_color,
                horizon_color,
                horizon,
                horizon_normal: normal,
                viewport_size: [viewport_size.width as f32, viewport_size.height as f32],
                sky_horizon_blend: evaluated.sky_horizon_blend() * viewport_size.height as f32 * 0.5,
                sky_blend,
                inv_view_projection: inv_view_projection.as_mat4().to_cols_array(),
                globe_center: globe_center.to_array(),
                pixels_per_radian: state.camera_to_center_distance() as f32,
                pixel_ratio,
                atmosphere_blend: sky_atmosphere_blend,
                pad0: 0.0,
            };
            sky.block(&props).write(gpu, context, ());
        }

        let surface_blend = surface_blend * sky_blend;
        let rim_blend = rim_blend * sky_blend;
        let halo_fade = altitude_fade * sky_blend;
        let halo_raw = color_components(evaluated.atmosphere_halo_color());
        let halo_color =
            [halo_raw[0] * halo_fade, halo_raw[1] * halo_fade, halo_raw[2] * halo_fade, halo_raw[3] * halo_fade];
        let halo_size = if halo_color[3] > 0.0 { evaluated.atmosphere_halo_size().clamp(0.0, 0.5) } else { 0.0 };
        let has_rayleigh = surface_blend > 0.0 || rim_blend > 0.0;
        let has_halo = halo_color[3] > 0.0 && halo_size > 0.0;
        let extra_radius = (if has_rayleigh { ATMOSPHERE_HEIGHT } else { 0.0 }).max(f64::from(halo_size));

        let active_atmosphere = globe_camera.filter(|_| has_rayleigh || has_halo).and_then(|camera| {
            let scissor = atmosphere_scissor(state, camera, viewport_size, frame_scissor, extra_radius);
            (!scissor.is_empty()).then_some((camera, scissor))
        });

        self.atmosphere.scissor = active_atmosphere.map(|(_, scissor)| scissor);
        if let Some((camera, _)) = active_atmosphere {
            let atmosphere = self.atmosphere.draw.get_or_insert_with(|| {
                let shader = context.shader_key(&programs::ATMOSPHERE, Uniforms::default(), ProjectionVariant::Globe);
                // Scattered light can be brighter than the fraction of light absorbed.
                // Screen preserves highlights instead of clipping them to white.
                fullscreen_draw(context, shader, ColorMode::screen(), Depth::Volume { mask: DepthMaskType::ReadOnly })
            });

            let sun = GroundLight::of(light, state);
            let props = AtmospherePropsUBO {
                inv_view_projection: state.inverse_globe_view_projection_matrix().as_mat4().to_cols_array(),
                camera_position: camera.as_vec3().extend(0.0).to_array(),
                sun_position: Vec3::from_array(sun.globe_dir).extend(surface_blend).to_array(),
                halo_color,
                rim_params: [rim_blend, halo_size, 0.0, 0.0],
            };
            atmosphere.block(&props).write(gpu, context, ());
        }
    }

    /// The sky, which draws before the layers, if the frame draws it.
    #[must_use]
    pub(crate) fn sky(&mut self) -> Option<&mut SingleDraw> {
        self.sky.active_mut()
    }

    /// The globe's atmosphere, which draws after the layers, if the frame
    /// draws it.
    #[must_use]
    pub(crate) fn atmosphere(&mut self) -> Option<&mut SingleDraw> {
        self.atmosphere.active_mut()
    }

    /// Renders the sky into the open pass with its computed scissor rect.
    pub(crate) fn render_sky(&mut self, gpu: &mut dyn Gpu, parameters: &mut PaintParameters<'_>, layer: u32) {
        self.sky.render(gpu, parameters, layer);
    }

    /// Renders the atmosphere into the open pass with its computed scissor rect.
    pub(crate) fn render_atmosphere(&mut self, gpu: &mut dyn Gpu, parameters: &mut PaintParameters<'_>, layer: u32) {
        self.atmosphere.render(gpu, parameters, layer);
    }

    #[must_use]
    pub(crate) fn has_atmosphere(&self) -> bool {
        self.atmosphere.scissor.is_some()
    }
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use mln_style::geo::UnwrappedLatLng;
    use mln_style::property::EvalProp;
    use mln_style::sky::slots;
    use rstest::rstest;

    use super::*;
    use crate::camera::{NorthOrientation, TransformState, ViewProjection};
    use crate::geo::EdgeInsets;
    use crate::render::sky::evaluated_sky;

    #[rstest]
    #[case::horizon_at_top_edge(Scissor { x: 0, y: 0, width: 512, height: 512 }, (0.0, 1.0), 256.0, None)]
    #[case::horizon_above_viewport(Scissor { x: 0, y: 0, width: 512, height: 512 }, (0.0, 1.0), 400.0, None)]
    #[case::upright_pitched(
        Scissor { x: 0, y: 0, width: 512, height: 512 },
        (0.0, 1.0),
        100.0,
        Some(Scissor { x: 0, y: 0, width: 512, height: 158 }),
    )]
    #[case::upside_down(
        Scissor { x: 0, y: 0, width: 512, height: 512 },
        (0.0, -1.0),
        100.0,
        Some(Scissor { x: 0, y: 354, width: 512, height: 158 }),
    )]
    #[case::rolled_90_left_edge(
        Scissor { x: 0, y: 0, width: 512, height: 512 },
        (-1.0, 0.0),
        100.0,
        Some(Scissor { x: 0, y: 0, width: 158, height: 512 }),
    )]
    #[case::clipped_by_lower_frame(Scissor { x: 0, y: 200, width: 512, height: 312 }, (0.0, 1.0), 100.0, None)]
    fn mercator_sky_scissor_cases(
        #[case] frame_scissor: Scissor,
        #[case] sky_dir: (f64, f64),
        #[case] horizon_offset: f64,
        #[case] expected: Option<Scissor>,
    ) {
        let size = Size::new(512, 512);
        assert_eq!(
            mercator_sky_scissor(size, frame_scissor, DVec2::new(sky_dir.0, sky_dir.1), horizon_offset),
            expected
        );
    }

    #[test]
    fn mercator_sky_scissor_tightens_diagonal_roll() {
        let size = Size::new(512, 512);
        let diag = DVec2::new(-std::f64::consts::FRAC_1_SQRT_2, std::f64::consts::FRAC_1_SQRT_2);
        let rolled = mercator_sky_scissor(size, Scissor::whole(size), diag, 200.0).expect("visible");
        assert_eq!(rolled.x, 0);
        assert_eq!(rolled.y, 0);
        assert!(rolled.width < 300 && rolled.height < 300, "rolled scissor should be tight: {rolled:?}");
    }

    fn globe_state(zoom: f64, pitch: f64, roll: f64, padding: EdgeInsets, north: NorthOrientation) -> TransformState {
        let mut state = TransformState::default();
        state.set_size(mln_style::size::Size::new(512, 512));
        state.set_projection(ViewProjection::vertical_perspective());
        state.set_padding(&padding);
        state.set_north_orientation(north);
        state.set_lat_lng_zoom(&UnwrappedLatLng::new(20.0, -30.0).unwrap(), zoom);
        state.set_pitch(pitch.to_radians());
        state.set_roll(roll.to_radians());
        state
    }

    #[rstest]
    #[case::upright(0.0, 0.0, EdgeInsets::default(), NorthOrientation::Upwards)]
    #[case::pitched_rolled_padded(30.0, 25.0, EdgeInsets::new(40.0, 80.0, 10.0, 0.0), NorthOrientation::Upwards)]
    #[case::north_rightwards(20.0, 0.0, EdgeInsets::default(), NorthOrientation::Rightwards)]
    fn atmosphere_scissor_bounds_sphere(
        #[case] pitch: f64,
        #[case] roll: f64,
        #[case] padding: EdgeInsets,
        #[case] north: NorthOrientation,
    ) {
        let size = Size::new(512, 512);
        let whole = Scissor::whole(size);

        // Far globe at zoom 0: scissor must be strictly smaller than full screen
        // and must contain every projected point on the r = 1 + ATMOSPHERE_HEIGHT sphere.
        let state = globe_state(0.0, pitch, roll, padding, north);
        let view = state.view();
        let camera = view.globe_camera_position();
        let scissor = atmosphere_scissor(view, camera, size, whole, ATMOSPHERE_HEIGHT);
        assert!(
            scissor.width < size.width || scissor.height < size.height,
            "zoom 0 globe scissor should tighten viewport: {scissor:?}"
        );
        let vp = view.globe_view_projection_matrix();
        let r = 1.0 + ATMOSPHERE_HEIGHT;
        for i in 0..=16 {
            let theta = PI * f64::from(i) / 16.0;
            for j in 0..32 {
                let phi = 2.0 * PI * f64::from(j) / 32.0;
                let p = DVec3::new(r * theta.sin() * phi.cos(), r * theta.cos(), r * theta.sin() * phi.sin());
                let clip = vp * p.extend(1.0);
                if clip.w > 0.0 {
                    let ndc_x = clip.x / clip.w;
                    let ndc_y = clip.y / clip.w;
                    let sx = (ndc_x * 0.5 + 0.5) * f64::from(size.width);
                    let sy = (0.5 - 0.5 * ndc_y) * f64::from(size.height);
                    if (0.0..=f64::from(size.width)).contains(&sx) && (0.0..=f64::from(size.height)).contains(&sy) {
                        assert!(
                            sx >= f64::from(scissor.x)
                                && sx <= f64::from(scissor.x + scissor.width)
                                && sy >= f64::from(scissor.y)
                                && sy <= f64::from(scissor.y + scissor.height),
                            "sphere point ({sx:.2}, {sy:.2}) outside scissor {scissor:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn atmosphere_scissor_falls_back_near_surface() {
        let size = Size::new(512, 512);
        // High zoom (camera very close to/inside atmosphere sphere): falls back to frame_scissor.
        let close = globe_state(10.0, 45.0, 0.0, EdgeInsets::default(), NorthOrientation::Upwards);
        let frame = Scissor { x: 10, y: 20, width: 400, height: 300 };
        assert_eq!(
            atmosphere_scissor(close.view(), close.view().globe_camera_position(), size, frame, ATMOSPHERE_HEIGHT),
            frame
        );
    }

    #[rstest]
    #[case::flat_unpitched_skips_sky(false, 0.0, 1.0, false, false)]
    #[case::pitched_transparent_skips_sky(false, 70.0, 0.0, false, false)]
    #[case::pitched_opaque_draws_scissored_sky(false, 70.0, 1.0, true, false)]
    #[case::high_altitude_globe_skips_sky_and_scissors_atmosphere(true, 0.0, 1.0, false, true)]
    fn sky_pass_visibility_and_scissor(
        #[case] globe: bool,
        #[case] pitch_deg: f64,
        #[case] alpha: f32,
        #[case] expect_sky: bool,
        #[case] expect_atmosphere: bool,
    ) {
        use crate::render::clip_masks::ClipMasks;
        use crate::render::frame::Frame;
        use crate::render::layer_composite::LayerComposite;
        use crate::render::paint_parameters::PaintTarget;

        let sky = evaluated_sky([
            (slots::SKY_COLOR, EvalProp::constant(Color::rgba(0.2, 0.4, 0.8, alpha))),
            (slots::HORIZON_COLOR, EvalProp::constant(Color::rgba(0.8, 0.9, 1.0, alpha))),
            (slots::SKY_HORIZON_BLEND, EvalProp::constant(0.5_f32)),
            (slots::ATMOSPHERE_BLEND, EvalProp::constant(1.0_f32)),
        ]);

        crate::tests::with_context(|gpu, context| {
            let size = Size::new(512, 512);
            let mut clip_masks = ClipMasks::default();
            let mut layer_composite = LayerComposite::default();
            let mut sky_pass = SkyPass::default();
            let target = PaintTarget {
                pixel_ratio: 1.0,
                renderable_size: size,
                scissor_rect: Scissor::whole(size),
                composites_with_frame_depth: false,
            };

            let mut state = TransformState::default();
            state.set_size(mln_style::size::Size::new(512, 512));
            if globe {
                state.set_projection(ViewProjection::vertical_perspective());
                state.set_lat_lng_zoom(&UnwrappedLatLng::new(0.0, 0.0).unwrap(), 0.0);
            }
            state.set_pitch(pitch_deg.to_radians());

            let frame = Frame::of_view(state.view());
            let mut params = PaintParameters::new(context, &mut clip_masks, &mut layer_composite, &frame, target);
            sky_pass.update(gpu, &mut params, Some(SkyPaint::new(&sky)));

            assert_eq!(sky_pass.sky.scissor.is_some(), expect_sky);
            if let Some(scissor) = sky_pass.sky.scissor {
                assert!(
                    scissor.height < size.height,
                    "pitched sky scissor should be tighter than viewport: {scissor:?}"
                );
            }
            assert_eq!(sky_pass.atmosphere.scissor.is_some(), expect_atmosphere);
            if let Some(atmo_scissor) = sky_pass.atmosphere.scissor {
                assert!(atmo_scissor.width < size.width || atmo_scissor.height < size.height);
            }
        });
    }

    #[test]
    fn rim_blend_and_halo_activate_atmosphere_independently_and_widen_scissor() {
        use crate::render::clip_masks::ClipMasks;
        use crate::render::frame::Frame;
        use crate::render::layer_composite::LayerComposite;
        use crate::render::paint_parameters::PaintTarget;

        let mut state = TransformState::default();
        state.set_size(mln_style::size::Size::new(512, 512));
        state.set_projection(ViewProjection::vertical_perspective());
        state.set_lat_lng_zoom(&UnwrappedLatLng::new(0.0, 0.0).unwrap(), 0.0);

        crate::tests::with_context(|gpu, context| {
            let size = Size::new(512, 512);
            let mut clip_masks = ClipMasks::default();
            let mut layer_composite = LayerComposite::default();
            let mut sky_pass = SkyPass::default();
            let target = PaintTarget {
                pixel_ratio: 1.0,
                renderable_size: size,
                scissor_rect: Scissor::whole(size),
                composites_with_frame_depth: false,
            };
            let frame = Frame::of_view(state.view());

            // Interior blend 0 + rim blend 1 still draws the Rayleigh limb.
            let rim_only = evaluated_sky([
                (slots::ATMOSPHERE_BLEND, EvalProp::constant(0.0_f32)),
                (slots::ATMOSPHERE_RIM_BLEND, EvalProp::constant(1.0_f32)),
                (slots::ATMOSPHERE_HALO_COLOR, EvalProp::constant(Color::rgba(0.0, 0.0, 0.0, 0.0))),
                (slots::ATMOSPHERE_HALO_SIZE, EvalProp::constant(0.08_f32)),
            ]);
            let mut params = PaintParameters::new(context, &mut clip_masks, &mut layer_composite, &frame, target);
            sky_pass.update(gpu, &mut params, Some(SkyPaint::new(&rim_only)));
            let rim_scissor = sky_pass.atmosphere.scissor.expect("rim-only should draw atmosphere");

            // Adding an 8% halo widens the scissor beyond the 1.57% Rayleigh shell.
            let with_halo = evaluated_sky([
                (slots::ATMOSPHERE_BLEND, EvalProp::constant(0.0_f32)),
                (slots::ATMOSPHERE_RIM_BLEND, EvalProp::constant(0.0_f32)),
                (slots::ATMOSPHERE_HALO_COLOR, EvalProp::constant(Color::rgba(0.4, 0.7, 1.0, 0.5))),
                (slots::ATMOSPHERE_HALO_SIZE, EvalProp::constant(0.08_f32)),
            ]);
            let mut params = PaintParameters::new(context, &mut clip_masks, &mut layer_composite, &frame, target);
            sky_pass.update(gpu, &mut params, Some(SkyPaint::new(&with_halo)));
            let halo_scissor = sky_pass.atmosphere.scissor.expect("halo-only should draw atmosphere");
            assert!(
                halo_scissor.width > rim_scissor.width && halo_scissor.height > rim_scissor.height,
                "halo scissor {halo_scissor:?} should be wider than Rayleigh scissor {rim_scissor:?}"
            );
        });
    }
}
