//! The parts a layer shows, from the bottom up, and where each lies on the
//! ground or in the viewport around an anchor of its position.

use mln_plugin::{Color, EvaluatedLayer, View};

use crate::anchor::Anchor;
use crate::layer::{
    SLOT_ACCURACY_BORDER_COLOR, SLOT_ACCURACY_BORDER_WIDTH, SLOT_ACCURACY_COLOR, SLOT_ACCURACY_RADIUS, SLOT_BEARING,
    SLOT_BEARING_ACCURACY, SLOT_BEARING_ACCURACY_COLOR, SLOT_BEARING_ACCURACY_RADIUS, SLOT_BEARING_COLOR,
    SLOT_BEARING_IMAGE, SLOT_BEARING_IMAGE_SIZE, SLOT_BEARING_RADIUS, SLOT_BEARING_VISIBLE, SLOT_BORDER_COLOR,
    SLOT_BORDER_WIDTH, SLOT_COLOR, SLOT_IMAGE, SLOT_IMAGE_PITCH_ALIGNMENT, SLOT_IMAGE_SIZE,
    SLOT_PERSPECTIVE_COMPENSATION, SLOT_RADIUS, SLOT_SHADOW_COLOR, SLOT_SHADOW_RADIUS, SLOT_TILT_DISPLACEMENT,
};
use crate::program::PartDraw;
use crate::sprite::ImageMeta;

/// A part's shape, as the program draws it in its unit square.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Shape {
    /// A disc of radius 1 with a border inside its edge.
    Disc = 0,
    /// A sector of the unit disc about north, which fades outward.
    Sector = 1,
    /// A soft disc.
    Shadow = 2,
    /// An arrow pointing north.
    Arrow = 3,
    /// A premultiplied RGBA style image mapped onto `[-1, 1]²`.
    ImageRgba = 4,
    /// A single-channel SDF style image tinted by `fill`.
    ImageSdf = 5,
}

/// Which mesh (and therefore sprite texture binding) draws a [`Part`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MeshSlot {
    Procedural = 0,
    BearingImage = 1,
    PuckImage = 2,
}

/// How `puck-image` aligns when the map is pitched.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum PitchAlignment {
    /// Stands upright facing the camera (billboarded).
    #[default]
    Viewport,
    /// Lies flat on the ground, foreshortened with map pitch.
    Map,
}

impl PitchAlignment {
    const fn from_enum(index: u32) -> Self {
        match index {
            1 => Self::Map,
            _ => Self::Viewport,
        }
    }
}

/// How a part is oriented in the map or viewport.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Orientation {
    /// Fixed to the map's east/north frame (accuracy circle).
    Fixed,
    /// Lies on the ground and turns with `puck-bearing`.
    Bearing,
    /// Lies on the ground, oriented upright relative to the viewport.
    ScreenUp,
    /// Stands upright facing the camera in viewport space.
    Billboard,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Place {
    Ground,
    Lifted,
    Dropped,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Extent {
    Pixels([f32; 2]),
    Meters(f32),
}

impl Extent {
    fn is_positive(self) -> bool {
        match self {
            Self::Pixels([w, h]) => w > 0.0 && h > 0.0,
            Self::Meters(r) => r > 0.0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Border {
    Pixels(f32),
    Share(f32),
}

impl Border {
    fn is_positive(self) -> bool {
        match self {
            Self::Pixels(width) | Self::Share(width) => width > 0.0,
        }
    }
}

/// Resolved style-image metadata for the puck and bearing slots.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ImageInputs {
    pub(crate) puck: Option<ImageMeta>,
    pub(crate) bearing: Option<ImageMeta>,
}

/// One of the shapes a layer draws.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Part {
    pub(crate) shape: Shape,
    pub(crate) mesh: MeshSlot,
    pub(crate) place: Place,
    pub(crate) orientation: Orientation,
    extent: Extent,
    border_width: Border,
    half_width: f32,
    fill: Color,
    border: Color,
    pub(crate) hit: bool,
}

impl Part {
    fn is_visible(&self) -> bool {
        if !self.extent.is_positive() {
            return false;
        }
        match self.shape {
            Shape::ImageRgba => true,
            Shape::ImageSdf => self.fill.a > 0.0,
            Shape::Disc | Shape::Sector | Shape::Shadow | Shape::Arrow => {
                self.fill.a > 0.0 || (self.border.a > 0.0 && self.border_width.is_positive())
            }
        }
    }

    /// Where a query hits the part, in its unit square: the arrow's triangle,
    /// the image's quad, or a polygon inside the disc.
    pub(crate) fn outline(&self) -> Vec<[f64; 2]> {
        match self.shape {
            Shape::Arrow => vec![[0.0, -1.0], [0.39, -0.28], [-0.39, -0.28]],
            Shape::ImageRgba | Shape::ImageSdf => vec![[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]],
            Shape::Disc | Shape::Sector | Shape::Shadow => {
                let sides = 24;
                (0..sides)
                    .map(|i| {
                        let (sin, cos) = (f64::from(i) * std::f64::consts::TAU / f64::from(sides)).sin_cos();
                        [cos, sin]
                    })
                    .collect()
            }
        }
    }
}

/// Snapshot of evaluated paint inputs controlling which parts draw.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct PaintValues {
    pub(crate) bearing_visible: bool,
    pub(crate) bearing_radius: f32,
    pub(crate) bearing_color: Color,
    pub(crate) bearing_image_set: bool,
    pub(crate) bearing_image_size: f32,
    pub(crate) bearing_accuracy: f32,
    pub(crate) bearing_accuracy_radius: f32,
    pub(crate) bearing_accuracy_color: Color,
    pub(crate) accuracy_radius: f32,
    pub(crate) accuracy_color: Color,
    pub(crate) accuracy_border_width: f32,
    pub(crate) accuracy_border_color: Color,
    pub(crate) radius: f32,
    pub(crate) color: Color,
    pub(crate) border_width: f32,
    pub(crate) border_color: Color,
    pub(crate) image_set: bool,
    pub(crate) image_size: f32,
    pub(crate) image_pitch_alignment: PitchAlignment,
    pub(crate) shadow_radius: f32,
    pub(crate) shadow_color: Color,
}

impl PaintValues {
    fn from_evaluated(evaluated: EvaluatedLayer<'_>) -> Self {
        let f = |slot| evaluated.paint_f32(slot).unwrap_or(0.0);
        let c = |slot| evaluated.paint_color(slot).unwrap_or(Color::TRANSPARENT);
        let non_empty = |slot| evaluated.paint_str(slot).is_ok_and(|s| !s.is_empty());
        Self {
            bearing_visible: evaluated.paint_bool(SLOT_BEARING_VISIBLE).unwrap_or(false),
            bearing_radius: f(SLOT_BEARING_RADIUS),
            bearing_color: c(SLOT_BEARING_COLOR),
            bearing_image_set: non_empty(SLOT_BEARING_IMAGE),
            bearing_image_size: f(SLOT_BEARING_IMAGE_SIZE),
            bearing_accuracy: f(SLOT_BEARING_ACCURACY),
            bearing_accuracy_radius: f(SLOT_BEARING_ACCURACY_RADIUS),
            bearing_accuracy_color: c(SLOT_BEARING_ACCURACY_COLOR),
            accuracy_radius: f(SLOT_ACCURACY_RADIUS),
            accuracy_color: c(SLOT_ACCURACY_COLOR),
            accuracy_border_width: f(SLOT_ACCURACY_BORDER_WIDTH),
            accuracy_border_color: c(SLOT_ACCURACY_BORDER_COLOR),
            radius: f(SLOT_RADIUS),
            color: c(SLOT_COLOR),
            border_width: f(SLOT_BORDER_WIDTH),
            border_color: c(SLOT_BORDER_COLOR),
            image_set: non_empty(SLOT_IMAGE),
            image_size: f(SLOT_IMAGE_SIZE),
            image_pitch_alignment: PitchAlignment::from_enum(
                evaluated.paint_enum(SLOT_IMAGE_PITCH_ALIGNMENT).unwrap_or(0),
            ),
            shadow_radius: f(SLOT_SHADOW_RADIUS),
            shadow_color: c(SLOT_SHADOW_COLOR),
        }
    }
}

/// Whether `evaluated` may produce any visible part once images are resolved.
pub(crate) fn has_visible_parts(evaluated: EvaluatedLayer<'_>) -> bool {
    let paint = PaintValues::from_evaluated(evaluated);
    !parts_from_values(&paint, ImageInputs::default()).is_empty()
        || (paint.image_set && paint.image_size > 0.0)
        || (paint.bearing_visible && paint.bearing_image_set && paint.bearing_image_size > 0.0)
}

/// The parts that `evaluated` shows, from the bottom up.
pub(crate) fn parts(evaluated: EvaluatedLayer<'_>, images: ImageInputs) -> Vec<Part> {
    parts_from_values(&PaintValues::from_evaluated(evaluated), images)
}

pub(crate) fn parts_from_values(paint: &PaintValues, images: ImageInputs) -> Vec<Part> {
    let make = |shape, place, extent, fill| Part {
        shape,
        mesh: MeshSlot::Procedural,
        place,
        orientation: Orientation::Bearing,
        extent,
        border_width: Border::Pixels(0.0),
        half_width: 0.0,
        fill,
        border: Color::TRANSPARENT,
        hit: false,
    };

    let accuracy = Part {
        orientation: Orientation::Fixed,
        border_width: Border::Pixels(paint.accuracy_border_width.max(0.0)),
        border: paint.accuracy_border_color,
        ..make(Shape::Disc, Place::Ground, Extent::Meters(paint.accuracy_radius.max(0.0)), paint.accuracy_color)
    };
    let half_width = paint.bearing_accuracy.clamp(0.0, 180.0).to_radians();
    let sector_r = if half_width > 0.0 { paint.bearing_accuracy_radius.max(0.0) } else { 0.0 };
    let sector = Part {
        half_width,
        ..make(Shape::Sector, Place::Ground, Extent::Pixels([sector_r, sector_r]), paint.bearing_accuracy_color)
    };
    let shadow_r = paint.shadow_radius.max(0.0);
    let shadow = make(Shape::Shadow, Place::Dropped, Extent::Pixels([shadow_r, shadow_r]), paint.shadow_color);

    let bearing = if !paint.bearing_visible {
        None
    } else if paint.bearing_image_set {
        images.bearing.map(|meta| Part {
            mesh: MeshSlot::BearingImage,
            hit: true,
            ..make(
                if meta.sdf { Shape::ImageSdf } else { Shape::ImageRgba },
                Place::Lifted,
                Extent::Pixels(meta.logical_half_size(paint.bearing_image_size)),
                paint.bearing_color,
            )
        })
    } else {
        let r = paint.bearing_radius.max(0.0);
        Some(Part { hit: true, ..make(Shape::Arrow, Place::Lifted, Extent::Pixels([r, r]), paint.bearing_color) })
    };

    let puck = if paint.image_set {
        images.puck.map(|meta| {
            let orientation = match paint.image_pitch_alignment {
                PitchAlignment::Viewport => Orientation::Billboard,
                PitchAlignment::Map => Orientation::ScreenUp,
            };
            Part {
                mesh: MeshSlot::PuckImage,
                orientation,
                hit: true,
                ..make(
                    if meta.sdf { Shape::ImageSdf } else { Shape::ImageRgba },
                    Place::Lifted,
                    Extent::Pixels(meta.logical_half_size(paint.image_size)),
                    paint.color,
                )
            }
        })
    } else {
        let (radius, border) = (paint.radius.max(0.0), paint.border_width.max(0.0));
        let outer = if radius > 0.0 { radius + border } else { 0.0 };
        Some(Part {
            border_width: Border::Share(if outer > 0.0 { border / outer } else { 0.0 }),
            border: paint.border_color,
            hit: true,
            ..make(Shape::Disc, Place::Lifted, Extent::Pixels([outer, outer]), paint.color)
        })
    };

    [Some(accuracy), paint.bearing_visible.then_some(sector), Some(shadow), bearing, puck]
        .into_iter()
        .flatten()
        .filter(Part::is_visible)
        .collect()
}

/// Tile extent matching `anchor.rs`.
const EXTENT: f64 = 8192.0;

/// Mean Earth radius in meters, matching the globe projection's unit sphere.
const GLOBE_RADIUS_M: f64 = 6_371_008.8;

/// The ground and viewport frame around an anchor of a layer's position, as a
/// view sees it.
pub(crate) struct Ground {
    is_globe: bool,
    point: [f64; 2],
    height: f64,
    pixel: f64,
    globe_pixel: f64,
    screen_scale: f64,
    east: [f64; 2],
    north: [f64; 2],
    lift: [f64; 2],
    up: (f64, f64),
    heading: (f64, f64),
}

impl Ground {
    pub(crate) fn new(evaluated: EvaluatedLayer<'_>, view: View<'_>, anchor: &Anchor) -> Self {
        let info = view.info();
        let farther = anchor.distance / info.camera_to_center_distance;
        let compensation =
            f64::from(evaluated.paint_f32(SLOT_PERSPECTIVE_COMPENSATION).unwrap_or(0.85).clamp(0.0, 1.0));
        let scale = 1.0 - compensation + farther * compensation;
        let screen_scale = if farther > 0.0 && farther.is_finite() { scale / farther } else { 1.0 };
        let pixel = scale * anchor.pixels_to_tile_units;
        let globe_pixel = scale * anchor.globe_extrude_scale;

        let up = (-info.angle_rad).sin_cos();
        let tilt_disp = f64::from(evaluated.paint_f32(SLOT_TILT_DISPLACEMENT).unwrap_or(0.0).max(0.0));
        let lift = info.pitch_rad * tilt_disp * farther * pixel;
        let bearing_deg = f64::from(evaluated.paint_rotation_degrees(SLOT_BEARING).unwrap_or(0.0));
        Self {
            is_globe: info.is_globe,
            point: anchor.point,
            height: anchor.height,
            pixel,
            globe_pixel,
            screen_scale,
            east: anchor.east,
            north: anchor.north,
            lift: [up.0 * lift, -up.1 * lift],
            up,
            heading: bearing_deg.to_radians().sin_cos(),
        }
    }

    pub(crate) fn center(&self, place: Place) -> [f64; 2] {
        let [x, y] = self.point;
        let [dx, dy] = self.lift;
        match place {
            Place::Ground => [x, y],
            Place::Lifted => [x + dx, y + dy],
            Place::Dropped => [x - dx, y - dy],
        }
    }

    /// Logical-pixel half-extents of a billboarded part on screen, including
    /// perspective compensation.
    pub(crate) fn billboard_half_px(&self, part: &Part) -> [f64; 2] {
        match part.extent {
            Extent::Pixels([hw, hh]) => [f64::from(hw) * self.screen_scale, f64::from(hh) * self.screen_scale],
            Extent::Meters(_) => [0.0, 0.0],
        }
    }

    pub(crate) fn square(&self, part: &Part) -> [[f64; 2]; 3] {
        let center = self.center(part.place);
        match part.extent {
            Extent::Meters(r) => {
                let r = f64::from(r);
                [center, [self.east[0] * r, self.east[1] * r], [-self.north[0] * r, -self.north[1] * r]]
            }
            Extent::Pixels([hw, hh]) => {
                let rx = f64::from(hw) * self.pixel;
                let ry = f64::from(hh) * self.pixel;
                if part.orientation == Orientation::ScreenUp {
                    let (sin, cos) = self.up;
                    return [center, [cos * rx, sin * rx], [-sin * ry, cos * ry]];
                }
                // Project the geographic heading through the ground frame so
                // pixel-sized arrows, images, and sectors point along the
                // projected direction without stretching their shape.
                let (sin, cos) = if part.orientation == Orientation::Bearing { self.heading } else { (0.0, 1.0) };
                let fwd = [sin * self.east[0] + cos * self.north[0], sin * self.east[1] + cos * self.north[1]];
                let len = fwd[0].hypot(fwd[1]);
                let fwd_dir = if len > 0.0 && len.is_finite() { [fwd[0] / len, fwd[1] / len] } else { [sin, -cos] };
                let axis_x = [-fwd_dir[1] * rx, fwd_dir[0] * rx];
                let axis_y = [-fwd_dir[0] * ry, -fwd_dir[1] * ry];
                [center, axis_x, axis_y]
            }
        }
    }

    /// Angular tangent axes `[east_x, south_x, east_y, south_y]` in radians on
    /// the unit globe for the part's unit square.
    fn globe_axes_f64(&self, part: &Part) -> [f64; 4] {
        let (rx, ry, sin, cos) = match part.extent {
            Extent::Meters(r) => {
                let rad = f64::from(r) / GLOBE_RADIUS_M;
                (rad, rad, 0.0, 1.0)
            }
            Extent::Pixels([hw, hh]) => {
                let rx = f64::from(hw) * self.globe_pixel;
                let ry = f64::from(hh) * self.globe_pixel;
                let (sin, cos) = match part.orientation {
                    Orientation::ScreenUp => self.up,
                    Orientation::Bearing => self.heading,
                    Orientation::Fixed | Orientation::Billboard => (0.0, 1.0),
                };
                (rx, ry, sin, cos)
            }
        };
        [cos * rx, sin * rx, -sin * ry, cos * ry]
    }

    fn globe_axes(&self, part: &Part) -> [f32; 4] {
        self.globe_axes_f64(part).map(|v| v as f32)
    }

    /// Maps a unit-square coordinate `[u, v]` of `part` into `tile`'s units,
    /// using the geodesic exponential map on the globe so hit queries match the
    /// vertex shaders.
    pub(crate) fn part_point(&self, part: &Part, tile: mln_plugin::TileId, [u, v]: [f64; 2]) -> [f64; 2] {
        if !self.is_globe {
            let [center, x, y] = self.square(part);
            return [center[0] + u * x[0] + v * y[0], center[1] + u * x[1] + v * y[1]];
        }
        let center = self.center(part.place);
        let tiles = f64::from(1u32 << tile.canonical_z);
        let mx = (f64::from(tile.canonical_x) + center[0] / EXTENT) / tiles;
        let my = (f64::from(tile.canonical_y) + center[1] / EXTENT) / tiles;
        let lng = mx * std::f64::consts::TAU - std::f64::consts::PI;
        let t = (std::f64::consts::PI - my * std::f64::consts::TAU).exp();
        let t2 = t * t;
        let sin_lat = (t2 - 1.0) / (t2 + 1.0);
        let cos_lat = (2.0 * t) / (t2 + 1.0);
        let (sin_lng, cos_lng) = lng.sin_cos();
        let unit_center = [sin_lng * cos_lat, sin_lat, cos_lng * cos_lat];

        let raw_east = [unit_center[2], 0.0, -unit_center[0]];
        let east_len = raw_east[0].hypot(raw_east[2]);
        let axis_east =
            if east_len > 1e-6 { [raw_east[0] / east_len, 0.0, raw_east[2] / east_len] } else { [1.0, 0.0, 0.0] };
        let axis_south = [
            axis_east[1] * unit_center[2] - axis_east[2] * unit_center[1],
            axis_east[2] * unit_center[0] - axis_east[0] * unit_center[2],
            axis_east[0] * unit_center[1] - axis_east[1] * unit_center[0],
        ];

        let [gx_e, gx_s, gy_e, gy_s] = self.globe_axes_f64(part);
        let ang_e = gx_e * u + gy_e * v;
        let ang_s = gx_s * u + gy_s * v;
        let theta = ang_e.hypot(ang_s);
        let (sinc, cos_t) = if theta > 1e-9 { (theta.sin() / theta, theta.cos()) } else { (1.0, 1.0) };
        let px = unit_center[0] * cos_t + (axis_east[0] * ang_e + axis_south[0] * ang_s) * sinc;
        let py = (unit_center[1] * cos_t + (axis_east[1] * ang_e + axis_south[1] * ang_s) * sinc)
            .clamp(-1.0 + 1e-12, 1.0 - 1e-12);
        let pz = unit_center[2] * cos_t + (axis_east[2] * ang_e + axis_south[2] * ang_s) * sinc;

        let raw_mx = px.atan2(pz) / std::f64::consts::TAU + 0.5;
        let out_mx = mx + (raw_mx - mx + 0.5).rem_euclid(1.0) - 0.5;
        let out_my = 0.5 - ((1.0 + py) / (1.0 - py)).ln() / (2.0 * std::f64::consts::TAU);
        [
            (out_mx * tiles - f64::from(tile.canonical_x)) * EXTENT,
            (out_my * tiles - f64::from(tile.canonical_y)) * EXTENT,
        ]
    }

    pub(crate) fn draw(&self, part: &Part, pixel_ratio: f32, pixels_to_gl_units: [f32; 2]) -> PartDraw {
        let (center, axis_x, axis_y, globe_axes, billboard) = if part.orientation == Orientation::Billboard {
            let center = self.center(part.place).map(|c| c as f32);
            let [hw, hh] = self.billboard_half_px(part);
            (center, [hw as f32 * pixels_to_gl_units[0], 0.0], [0.0, hh as f32 * pixels_to_gl_units[1]], [0.0; 4], 1.0)
        } else {
            let [center, axis_x, axis_y] = self.square(part).map(|v| v.map(|c| c as f32));
            (center, axis_x, axis_y, self.globe_axes(part), 0.0)
        };
        let (border_width, share) = match part.border_width {
            Border::Pixels(w) => (w * pixel_ratio, 0.0),
            Border::Share(s) => (s, 1.0),
        };
        let [x, y] = self.point.map(|c| c as f32);
        PartDraw {
            style: [f32::from(part.shape as u8), border_width, part.half_width, share],
            fill: part.fill.to_premultiplied(),
            border: part.border.to_premultiplied(),
            ground: [x, y, self.height as f32, billboard],
            globe_axes,
            center,
            axis_x,
            axis_y,
            pad1: 0.0,
            pad2: 0.0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shapes(paint: &PaintValues) -> Vec<(Shape, bool)> {
        parts_from_values(paint, ImageInputs::default()).into_iter().map(|part| (part.shape, part.hit)).collect()
    }

    #[test]
    fn the_parts_draw_from_the_bottom_up_and_only_with_a_size() {
        let mut paint = PaintValues {
            radius: 8.0,
            color: Color::BLACK,
            bearing_radius: 18.0,
            bearing_color: Color::WHITE,
            ..Default::default()
        };
        assert_eq!(vec![(Shape::Disc, true)], shapes(&paint));

        paint.bearing_visible = true;
        paint.accuracy_radius = 10.0;
        paint.accuracy_color = Color::BLACK;
        assert_eq!(vec![(Shape::Disc, false), (Shape::Arrow, true), (Shape::Disc, true)], shapes(&paint));

        // A sector shows with a width, and a shadow with a radius.
        paint.bearing_accuracy_radius = 30.0;
        paint.bearing_accuracy_color = Color::BLACK;
        paint.shadow_radius = 4.0;
        paint.shadow_color = Color::BLACK;
        assert_eq!(4, shapes(&paint).len());
        paint.bearing_accuracy = 20.0;
        let expected = [Shape::Disc, Shape::Sector, Shape::Shadow, Shape::Arrow, Shape::Disc];
        assert_eq!(expected.to_vec(), shapes(&paint).into_iter().map(|(shape, _)| shape).collect::<Vec<_>>());

        // A transparent puck shows only with a border that has a width.
        paint.color = Color::TRANSPARENT;
        paint.border_color = Color::BLACK;
        paint.border_width = 0.0;
        assert_eq!(Some(&(Shape::Arrow, true)), shapes(&paint).last());
        paint.border_width = 2.0;
        assert_eq!(Some(&(Shape::Disc, true)), shapes(&paint).last());

        paint.radius = 0.0;
        assert_eq!(Some(&(Shape::Arrow, true)), shapes(&paint).last());
    }
}
