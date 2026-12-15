//! One view of a map: the camera, size and projection that a map snapshot or a
//! rendered frame shows.

use mln_style::crs::{MERCATOR, WorldMapping};
use mln_style::error::Error;
use mln_style::geo::LatLng;
use mln_style::size::Size;
use mln_style::types::{ProjectionDefinition, ProjectionName};
use mln_style::{MapProjection, StyleRegistry};

use crate::camera::camera::CameraOptions;
use crate::camera::camera_limits::{CameraLimits, MAX_FIELD_OF_VIEW, MIN_FIELD_OF_VIEW};
use crate::camera::camera_projection::CameraProjection;
use crate::camera::transform_state::TransformState;
use crate::camera::view::{ViewParams, scale_zoom, zoom_scale};
use crate::camera::{VerticalPerspectiveProjection, constants};
use crate::geo::{EdgeInsets, Focus, NorthOrientation};

/// A camera with every member set: the camera that a map has, where
/// [`CameraOptions`] is a change to one.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Camera {
    /// The coordinate at the center. It keeps the copy of the world that the
    /// camera is in, so its longitude can be outside -180 to 180.
    pub center: LatLng,
    /// The altitude of the center, in meters above sea level.
    pub center_altitude: f64,
    /// Where the center draws, as a fraction of the visible area, the view
    /// less the viewport's [`padding`](Viewport::padding): the default, (0.5,
    /// 0.5), is its middle.
    pub focus: Focus,
    pub zoom: f64,
    /// The rotation from north, in degrees clockwise. In a registered
    /// projection, the rotation is from the projection's y axis, which
    /// needn't point north.
    pub bearing: f64,
    /// The tilt toward the horizon, in degrees. 0 looks straight down. A
    /// negative pitch, which a gesture stretching past a flat map reaches,
    /// leans the camera the other way, toward the bottom of the view.
    pub pitch: f64,
    /// The roll, in degrees.
    pub roll: f64,
    /// The vertical field of view, in degrees.
    pub fov: f64,
}

impl From<Camera> for CameraOptions {
    /// Options that set every member of the camera, and no anchor.
    fn from(camera: Camera) -> Self {
        CameraOptions {
            center: Some(camera.center),
            center_altitude: Some(camera.center_altitude),
            focus: Some(camera.focus),
            anchor: None,
            zoom: Some(camera.zoom),
            bearing: Some(camera.bearing),
            pitch: Some(camera.pitch),
            roll: Some(camera.roll),
            fov: Some(camera.fov),
        }
    }
}

/// A size in logical pixels, and the physical pixels in each logical pixel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LogicalExtent {
    pub size: Size,
    pub scale_factor: f64,
}

impl LogicalExtent {
    #[must_use]
    pub fn new(size: Size, scale_factor: f64) -> LogicalExtent {
        LogicalExtent { size, scale_factor }
    }

    /// The size in physical pixels of a target with this extent: each
    /// dimension times the scale factor, rounded to the nearest pixel, so a
    /// dimension under half a pixel has none. `None` for an empty size, a
    /// scale factor that isn't finite and positive, or a dimension too large
    /// for `u32`.
    ///
    /// A host that fits its surface or view to the map's target sizes it by
    /// this, so that the two agree to the pixel. Rounding keeps a product a
    /// hair short of a whole number, as with a scale factor rounded to `f32`
    /// (5/3 as 1.6666666), at that number.
    #[must_use]
    pub fn physical_size(&self) -> Option<Size> {
        if self.size.is_empty() || !self.scale_factor.is_finite() || self.scale_factor <= 0.0 {
            return None;
        }
        let physical = |logical: u32| {
            let pixels = (f64::from(logical) * self.scale_factor).round();
            (pixels <= f64::from(u32::MAX)).then_some(pixels as u32)
        };
        Some(Size::new(physical(self.size.width)?, physical(self.size.height)?))
    }
}

/// How a map orients and projects its view onto the screen.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Viewport {
    /// Insets from the view's edges that leave the visible area: the part of
    /// the view that the host's layout, such as its safe areas, bars, sheets
    /// and keyboard, leaves the map. The camera's
    /// [`focus`](Camera::focus) places the center in it, and fits and flights
    /// size themselves to it. It isn't part of the camera: a change applies
    /// at once, as a resize does. Each inset is finite and at least 0; the
    /// map keeps its padding in place of one that isn't.
    pub padding: EdgeInsets,
    pub north_orientation: NorthOrientation,
    /// Insets that move the vanishing point off the center of the map.
    pub frustum_offset: EdgeInsets,
    /// Whether the center stands on the terrain, at its height under the
    /// center, once that has loaded. The ground decides the altitude, so the
    /// camera ignores the altitude it is given, such as the style's
    /// `centerAltitude`: at rest the center stands on the ground, and a
    /// command eases the altitude onto the ground where it leaves the center.
    /// When this is off, every camera keeps the altitude it is given. Over
    /// terrain, a command's eye stays above the ground either way. Without
    /// terrain it changes nothing. On by default.
    pub center_clamped_to_ground: bool,
    /// How the camera projects the 3D scene onto the screen.
    pub camera_projection: CameraProjection,
}

impl Default for Viewport {
    fn default() -> Self {
        Viewport {
            padding: EdgeInsets::default(),
            north_orientation: NorthOrientation::default(),
            frustum_offset: EdgeInsets::default(),
            center_clamped_to_ground: true,
            camera_projection: CameraProjection::default(),
        }
    }
}

/// Public zoom, which sets the scale at the center and selects the projection.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
pub(crate) struct MercatorZoom(f64);

impl MercatorZoom {
    pub(crate) fn from_public(zoom: f64) -> Self {
        Self(zoom)
    }

    pub(crate) fn from_scale(scale: f64) -> Self {
        Self(scale_zoom(scale))
    }

    pub(crate) fn to_scale(self) -> f64 {
        zoom_scale(self.0)
    }
}

/// The planet's size on screen.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
pub(crate) struct ApparentZoom(f64);

impl ApparentZoom {
    pub(crate) fn from_limit(zoom: f64) -> Self {
        Self(zoom)
    }
}

impl mln_style::interpolate::Interpolate for ApparentZoom {
    fn interpolate(&self, to: &Self, t: f64) -> Self {
        Self(self.0.interpolate(&to.0, t))
    }
}

// Differences are zoom deltas. Absolute levels can only be compared or
// subtracted within one zoom space.
macro_rules! impl_zoom_ops {
    ($zoom:ty) => {
        impl $zoom {
            pub(crate) fn as_f64(self) -> f64 {
                self.0
            }

            pub(crate) fn min(self, other: Self) -> Self {
                Self(self.0.min(other.0))
            }

            pub(crate) fn max(self, other: Self) -> Self {
                Self(self.0.max(other.0))
            }

            pub(crate) fn clamp(self, min: Self, max: Self) -> Self {
                self.max(min).min(max)
            }
        }

        impl std::ops::Sub for $zoom {
            type Output = f64;

            fn sub(self, other: Self) -> f64 {
                self.0 - other.0
            }
        }

        impl std::ops::Sub<f64> for $zoom {
            type Output = Self;

            fn sub(self, delta: f64) -> Self {
                Self(self.0 - delta)
            }
        }

        impl std::ops::Add<f64> for $zoom {
            type Output = Self;

            fn add(self, delta: f64) -> Self {
                Self(self.0 + delta)
            }
        }
    };
}

/// The ground's scale on screen, as the Web Mercator zoom that shows the
/// equator at that scale, which dynamic camera limits read: it measures how
/// much ground a view takes in, also in a registered projection whose world
/// is much smaller or larger than the Earth.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
pub(crate) struct GroundZoom(f64);

impl GroundZoom {
    pub(crate) fn from_limit(zoom: f64) -> Self {
        Self(zoom)
    }

    pub(crate) fn as_f64(self) -> f64 {
        self.0
    }

    pub(crate) fn max(self, other: Self) -> Self {
        Self(self.0.max(other.0))
    }
}

impl std::ops::Add<f64> for GroundZoom {
    type Output = Self;

    fn add(self, delta: f64) -> Self {
        Self(self.0 + delta)
    }
}

impl_zoom_ops!(MercatorZoom);
impl_zoom_ops!(ApparentZoom);

/// What a view draws the map in at one zoom: either a single registered
/// [`MapProjection`] (`from == to`) or a blend between two (`0..=1`).
///
/// Style presets such as `"globe"` are resolved before constructing a
/// `ViewProjection`.
#[derive(Clone, Debug, PartialEq)]
pub struct ViewProjection {
    from: MapProjection,
    to: MapProjection,
    transition: f64,
}

impl Default for ViewProjection {
    fn default() -> Self {
        Self::mercator()
    }
}

impl ViewProjection {
    /// Web Mercator.
    #[must_use]
    pub fn mercator() -> Self {
        Self::single(MapProjection::mercator())
    }

    /// Spherical vertical perspective.
    #[must_use]
    pub fn vertical_perspective() -> Self {
        Self::single(MapProjection::vertical_perspective())
    }

    /// A single map projection (`from == to`, `transition == 1.0`).
    #[must_use]
    pub fn single(projection: MapProjection) -> Self {
        ViewProjection { from: projection.clone(), to: projection, transition: 1.0 }
    }

    /// A single planar map projection wrapping `world`.
    #[must_use]
    pub fn planar(world: WorldMapping) -> Self {
        Self::single(MapProjection::planar(world))
    }

    /// A blend from `from` (at `transition = 0`) to `to` (at `transition = 1`).
    ///
    /// Fails with [`ErrorKind::InvalidArgument`](mln_style::error::ErrorKind)
    /// when `transition` isn't finite, or when `from != to` and the pair isn't
    /// a blend between spherical vertical perspective and Web Mercator.
    pub fn between(from: MapProjection, to: MapProjection, transition: f64) -> Result<Self, Error> {
        if !transition.is_finite() {
            return Err(Error::invalid_argument("view projection transition must be finite"));
        }
        if !from.can_blend_with(&to) {
            return Err(Error::invalid_argument(format!(
                "cannot blend projection \"{}\" into \"{}\"",
                from.name(),
                to.name()
            )));
        }
        Ok(ViewProjection { from, to, transition })
    }

    /// Resolves a style [`ProjectionDefinition`] at `zoom` against `registry`.
    ///
    /// Expands style presets like `"globe"` at `zoom` and looks up both
    /// projection names in `registry` (falling back to built-in Mercator for
    /// `"mercator"` when `registry` excludes built-ins). Fails when a name
    /// isn't registered or the pair cannot be blended.
    pub fn from_definition(
        definition: &ProjectionDefinition,
        zoom: f64,
        registry: &StyleRegistry,
    ) -> Result<Self, Error> {
        if !definition.transition.is_finite() {
            return Err(Error::invalid_argument("view projection transition must be finite"));
        }
        let lookup = |name: &str| {
            registry
                .projection(name)
                .cloned()
                .or_else(|| (name == ProjectionName::MERCATOR.as_str()).then(MapProjection::mercator))
                .ok_or_else(|| Error::invalid_argument(format!("projection \"{name}\" isn't registered")))
        };
        if definition.from == ProjectionName::GLOBE || definition.to == ProjectionName::GLOBE {
            for end in [&definition.from, &definition.to] {
                if *end != ProjectionName::GLOBE {
                    let projection = lookup(end.as_str())?;
                    if projection != MapProjection::mercator() && !projection.is_spherical() {
                        return Err(Error::invalid_argument(format!(
                            "cannot blend projections \"{}\" and \"{}\"",
                            definition.from, definition.to
                        )));
                    }
                }
            }
        }
        let resolved = definition.at_zoom(zoom);
        let from = lookup(resolved.from.as_str())?;
        let to = lookup(resolved.to.as_str())?;
        Self::between(from, to, resolved.transition)
    }

    /// The lower-zoom projection.
    #[must_use]
    pub fn from(&self) -> &MapProjection {
        &self.from
    }

    /// The higher-zoom projection.
    #[must_use]
    pub fn to(&self) -> &MapProjection {
        &self.to
    }

    /// Interpolation from `from` (0) to `to` (1). Ignored when `from == to`.
    #[must_use]
    pub fn transition(&self) -> f64 {
        self.transition
    }

    /// The style-spec `[from, to, transition]` definition for this projection.
    #[must_use]
    pub fn definition(&self) -> ProjectionDefinition {
        ProjectionDefinition::between(
            self.from.projection_name().clone(),
            self.to.projection_name().clone(),
            self.transition,
        )
    }

    /// How lng/lat maps to the world square that the view draws in: Mercator's
    /// for a spherical projection or sphere/Mercator blend, or the planar
    /// projection's own mapping.
    #[must_use]
    pub fn world(&self) -> &WorldMapping {
        if self.from.is_spherical() { self.to.world() } else { self.from.world() }
    }

    fn zoom_offset(&self, latitude: f64) -> f64 {
        if self.globe_transition() > 0.0 { VerticalPerspectiveProjection::planet_scale(latitude).log2() } else { 0.0 }
    }

    /// The zoom that sets the planet's screen size at this Mercator zoom.
    pub(crate) fn apparent_zoom(&self, zoom: MercatorZoom, latitude: f64) -> ApparentZoom {
        ApparentZoom(zoom.0 - self.zoom_offset(latitude))
    }

    /// The Mercator zoom that gives the same planet size at `latitude`.
    pub(crate) fn zoom_for_apparent(&self, apparent: ApparentZoom, latitude: f64) -> MercatorZoom {
        MercatorZoom(apparent.0 + self.zoom_offset(latitude))
    }

    /// The zoom that sets the ground's scale at `apparent`: the same on
    /// Mercator and the globe, and shifted by the size of a registered
    /// projection's world against the Earth's, from its declared meters.
    pub(crate) fn ground_zoom(&self, apparent: ApparentZoom) -> GroundZoom {
        GroundZoom(apparent.0 + self.ground_zoom_offset())
    }

    /// The apparent zoom that gives the ground the scale of `ground`.
    pub(crate) fn apparent_for_ground(&self, ground: GroundZoom) -> ApparentZoom {
        ApparentZoom(ground.0 - self.ground_zoom_offset())
    }

    fn ground_zoom_offset(&self) -> f64 {
        (MERCATOR.world_extent_meters() / self.world().world_extent_meters()).log2()
    }

    /// The change in Mercator zoom between two latitudes at a fixed planet size.
    pub(crate) fn zoom_delta_for_latitudes(&self, from: f64, to: f64) -> f64 {
        self.zoom_offset(to) - self.zoom_offset(from)
    }

    /// 0 on a flat map, 1 on the globe, and in between during the transition
    /// between them.
    #[must_use]
    pub(crate) fn globe_transition(&self) -> f64 {
        let share = || self.transition.clamp(0.0, 1.0);
        match (self.from.is_spherical(), self.to.is_spherical()) {
            (true, false) => 1.0 - share(),
            (false, true) => share(),
            (true, true) => 1.0,
            (false, false) => 0.0,
        }
    }
}

/// One view of a map: its camera, size, viewport, and map projection.
#[derive(Clone, Debug, PartialEq)]
pub struct MapView {
    pub camera: Camera,
    pub extent: LogicalExtent,
    pub viewport: Viewport,
    /// What the view draws the map in.
    pub projection: ViewProjection,
}

impl MapView {
    /// A transform state that shows exactly this view, to convert coordinates
    /// for it.
    ///
    /// The state takes the camera as it is: it keeps the center's copy of the
    /// world, and has no bounds and the widest zoom and pitch limits, so no
    /// constraint of the map that the view came from moves the camera.
    ///
    /// `Err` for a view that no transform can show: a camera member that isn't
    /// finite, a center that the projection has no place for, a zoom, pitch or
    /// field of view outside the limits of every map, a focus that isn't
    /// valid, a padding or frustum offset below zero, an empty size, a scale
    /// factor that isn't positive, or a camera projection whose parameters
    /// aren't finite.
    pub fn to_state(&self) -> Result<TransformState, Error> {
        self.validate()?;
        let camera = &self.camera;
        let viewport = &self.viewport;
        let projection = self.projection.clone();
        let world = projection.world();
        let scale = MercatorZoom::from_public(camera.zoom).to_scale();
        let center_point = world.project_from_center(&camera.center, 1.0 / mln_style::constants::TILE_SIZE_D);
        if !(center_point.x.is_finite() && center_point.y.is_finite()) {
            return Err(Error::invalid_argument(format!(
                "the projection \"{}\" has no place for the view's center",
                world.name()
            )));
        }
        let params = ViewParams {
            size: self.extent.size,
            padding: viewport.padding,
            frustum_offset: viewport.frustum_offset,
            north_orientation: viewport.north_orientation,
            center_clamped_to_ground: viewport.center_clamped_to_ground,
            camera_projection: viewport.camera_projection,
            projection,
            pose: crate::camera::view::Pose {
                focus: camera.focus,
                center_point,
                center_altitude: camera.center_altitude,
                scale,
                bearing: mln_style::math::deg2rad(camera.bearing),
                pitch: mln_style::math::deg2rad(camera.pitch),
                roll: mln_style::math::deg2rad(camera.roll),
                fov: mln_style::math::deg2rad(camera.fov),
            },
            terrain_min_elevation: None,
            min_content_elevation: 0.0,
        };
        Ok(TransformState::from_parts(params, &CameraLimits::widest()))
    }

    /// The view that this describes, to draw it or convert coordinates for
    /// it. `Err`: as [`to_state`](Self::to_state).
    #[cfg(test)]
    pub(crate) fn to_view(&self) -> Result<crate::camera::view::View, Error> {
        Ok(self.to_state()?.view().clone())
    }

    fn validate(&self) -> Result<(), Error> {
        // Slack for `scale_zoom`'s 1e-9 integer rounding at the polar globe floor.
        const GLOBE_MIN_ZOOM_TOLERANCE: f64 = 1e-8;
        let camera = &self.camera;
        let finite = [camera.center_altitude, camera.zoom, camera.bearing, camera.pitch, camera.roll, camera.fov];
        if !finite.iter().all(|value| value.is_finite()) {
            return Err(Error::invalid_argument("view camera members must be finite"));
        }
        let globe = self.projection.globe_transition() > 0.0;
        // A globe can publish zooms down to its polar floor even at lower
        // latitudes (e.g. when `Screen` bounds clamp the center after choosing
        // zoom).
        let min_zoom = if globe {
            self.projection
                .zoom_for_apparent(ApparentZoom::from_limit(constants::MIN_ZOOM), mln_style::constants::LATITUDE_MAX)
                .as_f64()
                - GLOBE_MIN_ZOOM_TOLERANCE
        } else {
            constants::MIN_ZOOM
        };
        if !(min_zoom..=constants::MAX_ZOOM).contains(&camera.zoom)
            || !(-mln_style::math::rad2deg(constants::PITCH_MAX)..=mln_style::math::rad2deg(constants::PITCH_MAX))
                .contains(&camera.pitch)
            || !(mln_style::math::rad2deg(MIN_FIELD_OF_VIEW)..=mln_style::math::rad2deg(MAX_FIELD_OF_VIEW))
                .contains(&camera.fov)
        {
            return Err(Error::invalid_argument(
                "view camera zoom, pitch and field of view must be within the limits of a map",
            ));
        }
        if !camera.focus.is_valid() {
            return Err(Error::invalid_argument("view camera focus must be within 0 and 1"));
        }
        if !self.viewport.padding.is_valid() || !self.viewport.frustum_offset.is_valid() {
            return Err(Error::invalid_argument("view padding and frustum offset must be finite and at least 0"));
        }
        let extent = &self.extent;
        if extent.size.is_empty() || !extent.scale_factor.is_finite() || extent.scale_factor <= 0.0 {
            return Err(Error::invalid_argument("view extent dimensions and scale factor must be positive"));
        }
        if !self.viewport.camera_projection.is_finite() {
            return Err(Error::invalid_argument("view camera projection parameters must be finite"));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn physical_size_rounds_to_the_nearest_pixel() {
        let physical =
            |width, height, scale_factor| LogicalExtent::new(Size::new(width, height), scale_factor).physical_size();
        // Browsers report 5/3 rounded to f32, at which 870 and 615 come a hair
        // short of whole pixels.
        let five_thirds = f64::from(5.0_f32 / 3.0);
        assert_eq!(physical(870, 615, five_thirds), Some(Size::new(1450, 1025)));
        assert_eq!(physical(871, 616, five_thirds), Some(Size::new(1452, 1027)));
        assert_eq!(physical(410, 731, 2.625), Some(Size::new(1076, 1919)));
        assert_eq!(physical(1, 3, 0.25), Some(Size::new(0, 1)));
        assert_eq!(physical(u32::MAX, 1, 1.0), Some(Size::new(u32::MAX, 1)));
        assert_eq!(physical(0x8000_0000, 1, 2.0), None);
        assert_eq!(physical(0, 1, 1.0), None);
        assert_eq!(physical(1, 1, f64::NAN), None);
        assert_eq!(physical(1, 1, 0.0), None);
    }
}
