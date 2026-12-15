//! `camera.h`: the camera's commands, queries and fits, and the viewport,
//! tile and limit settings of `mln_map_options`.

use core::ffi::c_void;
use std::sync::Arc;
use std::time::Duration;

use ::mln_engine::camera::{
    AnimationOptions, AxisElasticity, BearingLimit, Camera, CameraDelta, CameraDetents, CameraElasticity,
    CameraMomentum, CameraNotches, CameraOptions, CameraSettingsOptions, CameraUpdate, CameraUpdateMode, ConstrainMode,
    Detent, FreeCameraOptions, GesturePhase, GlobePanMode, MAX_AXIS_NOTCHES, MomentumDecay, MomentumDecayModel,
    MomentumEasing, NorthOrientation, Notch, PaddingKeep, PitchLimit, TransitionEnd, TransitionOutcome,
};
use mln_engine::geo::ScreenCoordinate;
use mln_runtime::{CameraFitArea, CameraFitOptions, CameraFitUpdate, TileOptions, ViewportOptions};
use mln_style::geo::LatLngBounds;
use mln_style::geometry::for_each_point;
use mln_style::unitbezier::UnitBezier;
use parking_lot::Mutex;

use crate::abi::{self, Fields};
use crate::callback::{Claim, Ownership, Registration};
use crate::completion::Plain;
use crate::error::Error;
use crate::generated::abi::{
    KNOWN_ANIMATION_OPTION_FIELDS, KNOWN_CAMERA_DELTA_FIELDS, KNOWN_CAMERA_FIT_OPTION_FIELDS,
    KNOWN_CAMERA_OPTION_FIELDS, KNOWN_FREE_CAMERA_OPTION_FIELDS,
};
use crate::generated::types::{
    MLN_ANIMATION_OPTION_DURATION, MLN_ANIMATION_OPTION_EASING, MLN_ANIMATION_OPTION_MAX_DURATION,
    MLN_ANIMATION_OPTION_MIN_ZOOM, MLN_ANIMATION_OPTION_TRANSITION_ID, MLN_ANIMATION_OPTION_VELOCITY,
    MLN_BEARING_LIMIT_KIND_FREE, MLN_BEARING_LIMIT_KIND_LOCKED, MLN_BEARING_LIMIT_KIND_LOCKED_BELOW,
    MLN_CAMERA_AXIS_NOTCH_CAPACITY, MLN_CAMERA_DELTA_ANCHOR, MLN_CAMERA_DELTA_BEARING, MLN_CAMERA_DELTA_OFFSET,
    MLN_CAMERA_DELTA_PITCH, MLN_CAMERA_DELTA_SCALE, MLN_CAMERA_FIT_AREA_KIND_BOUNDS,
    MLN_CAMERA_FIT_AREA_KIND_COORDINATES, MLN_CAMERA_FIT_AREA_KIND_GEOMETRY_JSON, MLN_CAMERA_FIT_OPTION_BEARING,
    MLN_CAMERA_FIT_OPTION_CENTER, MLN_CAMERA_FIT_OPTION_FOCUS, MLN_CAMERA_FIT_OPTION_MARGIN,
    MLN_CAMERA_FIT_OPTION_MAX_ZOOM, MLN_CAMERA_FIT_OPTION_PITCH, MLN_CAMERA_OPTION_ANCHOR, MLN_CAMERA_OPTION_BEARING,
    MLN_CAMERA_OPTION_CENTER, MLN_CAMERA_OPTION_CENTER_ALTITUDE, MLN_CAMERA_OPTION_FOCUS, MLN_CAMERA_OPTION_FOV,
    MLN_CAMERA_OPTION_PITCH, MLN_CAMERA_OPTION_ROLL, MLN_CAMERA_OPTION_ZOOM, MLN_CAMERA_TRANSITION_OUTCOME_CANCELLED,
    MLN_CAMERA_TRANSITION_OUTCOME_CLOSED, MLN_CAMERA_TRANSITION_OUTCOME_COMPLETED,
    MLN_CAMERA_TRANSITION_OUTCOME_REPLACED, MLN_CAMERA_UPDATE_MODE_EASE, MLN_CAMERA_UPDATE_MODE_FLY,
    MLN_CAMERA_UPDATE_MODE_JUMP, MLN_CONSTRAIN_MODE_HEIGHT_ONLY, MLN_CONSTRAIN_MODE_NONE, MLN_CONSTRAIN_MODE_SCREEN,
    MLN_CONSTRAIN_MODE_WIDTH_AND_HEIGHT, MLN_FREE_CAMERA_OPTION_ORIENTATION, MLN_FREE_CAMERA_OPTION_POSITION,
    MLN_GLOBE_PAN_MODE_TRACKBALL, MLN_GLOBE_PAN_MODE_TURNTABLE, MLN_MAP_OPTION_BEARING_LIMIT, MLN_MAP_OPTION_BOUNDS,
    MLN_MAP_OPTION_BOUNDS_ANIMATION, MLN_MAP_OPTION_CAMERA_PROJECTION, MLN_MAP_OPTION_CENTER_CLAMPED_TO_GROUND,
    MLN_MAP_OPTION_CONSTRAIN_MODE, MLN_MAP_OPTION_DETENTS, MLN_MAP_OPTION_ELASTICITY, MLN_MAP_OPTION_FRUSTUM_OFFSET,
    MLN_MAP_OPTION_GLOBE_PAN_MODE, MLN_MAP_OPTION_LOD_ZOOM_SHIFT, MLN_MAP_OPTION_LOD_ZOOM_TOLERANCE,
    MLN_MAP_OPTION_MAX_PITCH, MLN_MAP_OPTION_MAX_ZOOM, MLN_MAP_OPTION_MIN_PITCH, MLN_MAP_OPTION_MIN_ZOOM,
    MLN_MAP_OPTION_MOMENTUM, MLN_MAP_OPTION_NORTH_ORIENTATION, MLN_MAP_OPTION_NOTCHES, MLN_MAP_OPTION_PADDING,
    MLN_MAP_OPTION_PADDING_KEEP, MLN_MAP_OPTION_PREFETCH_ZOOM_DELTA, MLN_MAP_OPTION_UNBOUNDED,
    MLN_MOMENTUM_MODEL_CURVE, MLN_MOMENTUM_MODEL_FRICTION, MLN_MOMENTUM_MODEL_NONE, MLN_NORTH_ORIENTATION_DOWN,
    MLN_NORTH_ORIENTATION_LEFT, MLN_NORTH_ORIENTATION_RIGHT, MLN_NORTH_ORIENTATION_UP, MLN_PADDING_KEEP_CENTER,
    MLN_PADDING_KEEP_PICTURE, MLN_PITCH_LIMIT_KIND_CURVE, MLN_PITCH_LIMIT_KIND_FIXED, mln_animation_options,
    mln_axis_detent, mln_axis_elasticity, mln_axis_momentum, mln_axis_notch, mln_axis_notches, mln_bearing_limit,
    mln_bearing_limit_data, mln_bearing_limit_locked_below, mln_camera, mln_camera_delta, mln_camera_detents,
    mln_camera_elasticity, mln_camera_fit_area, mln_camera_fit_options, mln_camera_fit_update, mln_camera_momentum,
    mln_camera_notches, mln_camera_options, mln_camera_query_result, mln_camera_transition_end,
    mln_camera_transition_handler, mln_camera_update, mln_completion, mln_diagnostic, mln_free_camera_options,
    mln_lat_lng, mln_map, mln_map_options, mln_momentum_curve, mln_momentum_friction, mln_momentum_model_data,
    mln_pitch_limit, mln_pitch_limit_curve, mln_pitch_limit_data, mln_status, mln_unit_bezier,
};
use crate::map::{command, query};
use crate::{buffer, geo, handles};

/// The change that a caller's camera options make, with each member that
/// `fields` sets checked.
pub(crate) fn camera_options(camera: &mln_camera_options) -> Result<CameraOptions, Error> {
    let fields = Fields::new(camera.fields, KNOWN_CAMERA_OPTION_FIELDS, "mln_camera_options.fields")?;
    let number = |bit, value: f64| match fields.get(bit, value) {
        Some(value) if !value.is_finite() => {
            Err(Error::invalid_argument("enabled camera numeric fields must be finite"))
        }
        value => Ok(value),
    };
    Ok(CameraOptions {
        center: fields.get(MLN_CAMERA_OPTION_CENTER, camera.center).map(geo::lat_lng).transpose()?,
        center_altitude: number(MLN_CAMERA_OPTION_CENTER_ALTITUDE, camera.center_altitude)?,
        zoom: number(MLN_CAMERA_OPTION_ZOOM, camera.zoom)?,
        bearing: number(MLN_CAMERA_OPTION_BEARING, camera.bearing)?,
        pitch: number(MLN_CAMERA_OPTION_PITCH, camera.pitch)?,
        roll: number(MLN_CAMERA_OPTION_ROLL, camera.roll)?,
        fov: number(MLN_CAMERA_OPTION_FOV, camera.field_of_view)?,
        focus: fields
            .get(MLN_CAMERA_OPTION_FOCUS, camera.focus)
            .map(|focus| geo::focus(focus, "camera"))
            .transpose()?,
        anchor: fields.get(MLN_CAMERA_OPTION_ANCHOR, camera.anchor).map(geo::screen_point).transpose()?,
    })
}

/// [`camera_options`] for a caller's pointer.
///
/// # Safety
///
/// As for [`abi::read_sized`].
pub(crate) unsafe fn read_camera_options(camera: *const mln_camera_options) -> Result<CameraOptions, Error> {
    // SAFETY: the caller's contract.
    camera_options(&unsafe { abi::read_sized(camera) }?)
}

/// Camera options with the members that `camera` sets.
fn from_camera_options(camera: &CameraOptions) -> mln_camera_options {
    let presence = [
        (MLN_CAMERA_OPTION_CENTER, camera.center.is_some()),
        (MLN_CAMERA_OPTION_CENTER_ALTITUDE, camera.center_altitude.is_some()),
        (MLN_CAMERA_OPTION_FOCUS, camera.focus.is_some()),
        (MLN_CAMERA_OPTION_ANCHOR, camera.anchor.is_some()),
        (MLN_CAMERA_OPTION_ZOOM, camera.zoom.is_some()),
        (MLN_CAMERA_OPTION_BEARING, camera.bearing.is_some()),
        (MLN_CAMERA_OPTION_PITCH, camera.pitch.is_some()),
        (MLN_CAMERA_OPTION_ROLL, camera.roll.is_some()),
        (MLN_CAMERA_OPTION_FOV, camera.fov.is_some()),
    ];
    mln_camera_options {
        size: size_of::<mln_camera_options>() as u32,
        fields: presence.iter().filter(|(_, set)| *set).fold(0, |fields, (bit, _)| fields | bit),
        center: camera.center.map_or(mln_lat_lng { latitude: 0.0, longitude: 0.0 }, geo::from_lat_lng),
        center_altitude: camera.center_altitude.unwrap_or_default(),
        focus: geo::from_focus(camera.focus.unwrap_or_default()),
        anchor: geo::from_screen_point(camera.anchor.unwrap_or_default()),
        zoom: camera.zoom.unwrap_or_default(),
        bearing: camera.bearing.unwrap_or_default(),
        pitch: camera.pitch.unwrap_or_default(),
        roll: camera.roll.unwrap_or_default(),
        field_of_view: camera.fov.unwrap_or_default(),
    }
}

/// A camera with every member set.
pub(crate) fn from_camera(camera: Camera) -> mln_camera {
    mln_camera {
        center: geo::from_lat_lng(camera.center),
        center_altitude: camera.center_altitude,
        focus: geo::from_focus(camera.focus),
        zoom: camera.zoom,
        bearing: camera.bearing,
        pitch: camera.pitch,
        roll: camera.roll,
        field_of_view: camera.fov,
    }
}

/// Copies a caller's struct as [`abi::read_sized`] does, failing with
/// `message` when it is null or smaller than the headers' struct.
///
/// # Safety
///
/// As for [`abi::read_sized`].
unsafe fn read_struct<T: abi::Versioned>(pointer: *const T, message: &'static str) -> Result<T, Error> {
    // SAFETY: the caller's contract.
    unsafe { abi::read_sized(pointer) }.map_err(|_| Error::invalid_argument(message))
}

// MARK: - Animations

type EndCallback = unsafe extern "C" fn(*mut c_void, *const mln_camera_transition_end);

/// A camera command's `mln_camera_transition_handler`, which receives the end
/// of the command's camera change once and then releases its user data.
///
/// The command claims it as it sends, and gives it back to the caller when
/// the send fails. An accepted handler whose command drops without ending
/// its change, as when its map is gone, reports the change as cancelled.
struct EndHandler {
    callback: EndCallback,
    registration: Mutex<Option<Registration>>,
    ownership: Ownership,
}

impl EndHandler {
    /// Checks a caller's handler: none when it has neither a callback nor a
    /// queue.
    fn new(handler: &mln_camera_transition_handler) -> Result<Option<Self>, Error> {
        if handler.callback.is_none() {
            if handler.queue != handles::NULL {
                return Err(Error::invalid_argument("camera transition handler requires a callback"));
            }
            if handler.release_user_data.is_some() {
                return Err(Error::invalid_argument("a disabled camera transition handler must not retain user data"));
            }
            return Ok(None);
        }
        let (callback, registration) = Registration::new(
            "camera transition handler",
            handler.callback,
            handler.user_data,
            handler.release_user_data,
            handler.queue,
        )?;
        Ok(Some(Self { callback, registration: Mutex::new(Some(registration)), ownership: Ownership::default() }))
    }

    fn claim(&self) -> Claim<'_> {
        self.ownership.claim()
    }

    fn end(&self, end: &TransitionEnd) {
        let Some(registration) = self.registration.lock().take() else { return };
        if self.ownership.owned() {
            registration.accept();
        }
        let callback = self.callback;
        let end = from_transition_end(end);
        // SAFETY: the host's end callback with its user data, and an end that
        // stays valid until it returns.
        registration.deliver(move |user_data| unsafe { callback(user_data.get(), &raw const end) });
        // The accepted registration drops here, which releases the user data
        // after the call.
    }
}

impl Drop for EndHandler {
    fn drop(&mut self) {
        if self.ownership.is_owned() {
            self.end(&TransitionEnd { outcome: TransitionOutcome::Cancelled, ..TransitionEnd::default() });
        }
    }
}

fn from_transition_end(end: &TransitionEnd) -> mln_camera_transition_end {
    mln_camera_transition_end {
        size: size_of::<mln_camera_transition_end>() as u32,
        outcome: match end.outcome {
            TransitionOutcome::Completed => MLN_CAMERA_TRANSITION_OUTCOME_COMPLETED,
            TransitionOutcome::Cancelled => MLN_CAMERA_TRANSITION_OUTCOME_CANCELLED,
            TransitionOutcome::Replaced => MLN_CAMERA_TRANSITION_OUTCOME_REPLACED,
            TransitionOutcome::Closed => MLN_CAMERA_TRANSITION_OUTCOME_CLOSED,
        },
        generation: end.generation,
    }
}

/// A caller's animation options, checked, and the end handler that they
/// register.
struct Animation {
    options: AnimationOptions,
    handler: Option<EndHandler>,
}

impl Animation {
    fn new(animation: &mln_animation_options) -> Result<Self, Error> {
        let fields = Fields::new(animation.fields, KNOWN_ANIMATION_OPTION_FIELDS, "mln_animation_options.fields")?;
        let duration = fields
            .get(MLN_ANIMATION_OPTION_DURATION, animation.duration_ms)
            .map(|ms| abi::duration_ms(ms, "animation duration_ms"))
            .transpose()?;
        let max_duration = fields
            .get(MLN_ANIMATION_OPTION_MAX_DURATION, animation.max_duration_ms)
            .map(|ms| abi::duration_ms(ms, "animation max_duration_ms"))
            .transpose()?;
        let velocity = fields.get(MLN_ANIMATION_OPTION_VELOCITY, animation.velocity);
        if velocity.is_some_and(|velocity| !velocity.is_finite() || velocity <= 0.0) {
            return Err(Error::invalid_argument("animation velocity must be positive and finite"));
        }
        let min_zoom = fields.get(MLN_ANIMATION_OPTION_MIN_ZOOM, animation.min_zoom);
        if min_zoom.is_some_and(|min_zoom| !min_zoom.is_finite()) {
            return Err(Error::invalid_argument("animation min_zoom must be finite"));
        }
        let easing = fields
            .get(MLN_ANIMATION_OPTION_EASING, animation.easing)
            .map(|easing| abi::unit_bezier(easing, "animation easing"))
            .transpose()?
            .map(|easing| {
                let [x1, y1, x2, y2] = easing.into();
                UnitBezier::new(x1, y1, x2, y2)
            });
        let handler = EndHandler::new(&animation.end_handler)?;
        Ok(Self {
            options: AnimationOptions {
                duration,
                max_duration,
                velocity,
                min_zoom,
                easing,
                transition_id: fields.get(MLN_ANIMATION_OPTION_TRANSITION_ID, animation.transition_id),
            },
            handler,
        })
    }
}

/// Sends a camera command, which takes `handler`'s user data from the caller
/// once it is on its way and gives the handler the command's end on the
/// runtime's thread. `send` sends the command with the end callback it is
/// given. A send that fails gives the user data back to the caller.
fn send_with(
    handler: Option<EndHandler>,
    send: impl FnOnce(EndCallbackFn) -> Result<(), mln_style::error::Error>,
) -> Result<(), mln_style::error::Error> {
    let handler = handler.map(Arc::new);
    let claim = handler.as_ref().map(|handler| handler.claim());
    let ended = handler.clone();
    // A command that drops without an end drops the accepted handler, which
    // reports the change as cancelled.
    let sent = send(Box::new(move |end| {
        if let (Ok(end), Some(handler)) = (end, ended) {
            handler.end(&end);
        }
    }));
    if let Some(claim) = claim {
        if sent.is_ok() {
            claim.commit();
        } else {
            drop(claim);
        }
    }
    sent
}

/// What [`send_with`] gives the command to call with its end.
type EndCallbackFn = Box<dyn FnOnce(Result<TransitionEnd, mln_style::error::Error>) + Send>;

fn update_mode(mode: u32) -> Option<CameraUpdateMode> {
    match mode {
        MLN_CAMERA_UPDATE_MODE_JUMP => Some(CameraUpdateMode::Jump),
        MLN_CAMERA_UPDATE_MODE_EASE => Some(CameraUpdateMode::Ease),
        MLN_CAMERA_UPDATE_MODE_FLY => Some(CameraUpdateMode::Fly),
        _ => None,
    }
}

// MARK: - Settings

fn padding_keep(keep: u32) -> Result<PaddingKeep, Error> {
    match keep {
        MLN_PADDING_KEEP_CENTER => Ok(PaddingKeep::Center),
        MLN_PADDING_KEEP_PICTURE => Ok(PaddingKeep::Picture),
        _ => Err(Error::invalid_argument("padding_keep is invalid")),
    }
}

/// The viewport settings of a caller's map options.
///
/// # Safety
///
/// `options` points to a readable `mln_map_options` whose members that
/// `fields` marks are initialized.
pub(crate) unsafe fn viewport_options(
    fields: Fields,
    options: *const mln_map_options,
) -> Result<ViewportOptions, Error> {
    // SAFETY: the caller's contract; each member is read only when its bit is
    // set.
    let (padding, padding_keep, north_orientation, frustum_offset, center_clamped_to_ground, camera_projection) = unsafe {
        (
            fields.read(MLN_MAP_OPTION_PADDING, &raw const (*options).padding),
            fields.read(MLN_MAP_OPTION_PADDING_KEEP, &raw const (*options).padding_keep),
            fields.read(MLN_MAP_OPTION_NORTH_ORIENTATION, &raw const (*options).north_orientation),
            fields.read(MLN_MAP_OPTION_FRUSTUM_OFFSET, &raw const (*options).frustum_offset),
            fields.read(MLN_MAP_OPTION_CENTER_CLAMPED_TO_GROUND, &raw const (*options).center_clamped_to_ground),
            fields.read(MLN_MAP_OPTION_CAMERA_PROJECTION, &raw const (*options).camera_projection),
        )
    };
    let invalid = |name: &str| Error::invalid_argument(format!("{name} is invalid"));
    let north_orientation = match north_orientation {
        None => None,
        Some(MLN_NORTH_ORIENTATION_UP) => Some(NorthOrientation::Upwards),
        Some(MLN_NORTH_ORIENTATION_RIGHT) => Some(NorthOrientation::Rightwards),
        Some(MLN_NORTH_ORIENTATION_DOWN) => Some(NorthOrientation::Downwards),
        Some(MLN_NORTH_ORIENTATION_LEFT) => Some(NorthOrientation::Leftwards),
        Some(_) => return Err(invalid("north_orientation")),
    };
    let padding = padding.map(|padding| geo::edge_insets(padding, "padding")).transpose()?;
    let padding_keep = padding_keep.map(self::padding_keep).transpose()?.unwrap_or_default();
    let frustum_offset = frustum_offset.map(|offset| geo::edge_insets(offset, "frustum offset")).transpose()?;
    let camera_projection = camera_projection.map(crate::view::camera_projection).transpose()?;
    Ok(ViewportOptions {
        padding,
        padding_keep,
        north_orientation,
        frustum_offset,
        center_clamped_to_ground,
        camera_projection,
    })
}

/// The tile settings of a caller's map options.
///
/// # Safety
///
/// As [`viewport_options`].
pub(crate) unsafe fn tile_options(fields: Fields, options: *const mln_map_options) -> Result<TileOptions, Error> {
    // SAFETY: the caller's contract; each member is read only when its bit is
    // set.
    let (prefetch_zoom_delta, lod_zoom_tolerance, lod_zoom_shift) = unsafe {
        (
            fields.read(MLN_MAP_OPTION_PREFETCH_ZOOM_DELTA, &raw const (*options).prefetch_zoom_delta),
            fields.read(MLN_MAP_OPTION_LOD_ZOOM_TOLERANCE, &raw const (*options).lod_zoom_tolerance),
            fields.read(MLN_MAP_OPTION_LOD_ZOOM_SHIFT, &raw const (*options).lod_zoom_shift),
        )
    };
    let prefetch_zoom_delta = prefetch_zoom_delta
        .map(|delta| {
            u8::try_from(delta).map_err(|_| Error::invalid_argument("prefetch_zoom_delta must be at most 255"))
        })
        .transpose()?;
    if lod_zoom_tolerance.is_some_and(|tolerance| !tolerance.is_finite() || tolerance < 0.0) {
        return Err(Error::invalid_argument("lod_zoom_tolerance must be finite and not negative"));
    }
    if lod_zoom_shift.is_some_and(|shift| !shift.is_finite()) {
        return Err(Error::invalid_argument("lod_zoom_shift must be finite"));
    }
    Ok(TileOptions { prefetch_zoom_delta, lod_zoom_tolerance, lod_zoom_shift })
}

pub(crate) fn pitch_limit(limit: mln_pitch_limit) -> Result<PitchLimit, Error> {
    match limit.kind {
        MLN_PITCH_LIMIT_KIND_FIXED => {
            // SAFETY: `kind` selects `fixed`.
            let pitch = unsafe { limit.data.fixed };
            if !pitch.is_finite() {
                return Err(Error::invalid_argument("max_pitch must be finite"));
            }
            Ok(PitchLimit::Fixed(pitch))
        }
        MLN_PITCH_LIMIT_KIND_CURVE => {
            // SAFETY: `kind` selects `curve`.
            let curve_data = unsafe { limit.data.curve };
            if ![curve_data.low_zoom, curve_data.high_zoom, curve_data.low_pitch, curve_data.high_pitch]
                .iter()
                .all(|v| v.is_finite())
            {
                return Err(Error::invalid_argument("max_pitch curve values must be finite"));
            }
            if curve_data.low_zoom >= curve_data.high_zoom {
                return Err(Error::invalid_argument("max_pitch curve low_zoom must be less than high_zoom"));
            }
            if curve_data.low_pitch > curve_data.high_pitch {
                return Err(Error::invalid_argument("max_pitch curve low_pitch must be at most high_pitch"));
            }
            let curve = abi::unit_bezier(curve_data.curve, "max_pitch.curve")?;
            Ok(PitchLimit::Curve {
                low_zoom: curve_data.low_zoom,
                high_zoom: curve_data.high_zoom,
                low_pitch: curve_data.low_pitch,
                high_pitch: curve_data.high_pitch,
                curve,
            })
        }
        other => Err(Error::invalid_argument(format!("max_pitch kind {other} is invalid"))),
    }
}

pub(crate) fn from_pitch_limit(limit: PitchLimit) -> mln_pitch_limit {
    match limit {
        PitchLimit::Fixed(pitch) => {
            mln_pitch_limit { kind: MLN_PITCH_LIMIT_KIND_FIXED, data: mln_pitch_limit_data { fixed: pitch } }
        }
        PitchLimit::Curve { low_zoom, high_zoom, low_pitch, high_pitch, curve } => {
            let [x1, y1, x2, y2] = curve.control_points();
            mln_pitch_limit {
                kind: MLN_PITCH_LIMIT_KIND_CURVE,
                data: mln_pitch_limit_data {
                    curve: mln_pitch_limit_curve {
                        low_zoom,
                        high_zoom,
                        low_pitch,
                        high_pitch,
                        curve: mln_unit_bezier { x1, y1, x2, y2 },
                    },
                },
            }
        }
    }
}

pub(crate) fn bearing_limit(limit: mln_bearing_limit) -> Result<BearingLimit, Error> {
    match limit.kind {
        MLN_BEARING_LIMIT_KIND_FREE => Ok(BearingLimit::Free),
        MLN_BEARING_LIMIT_KIND_LOCKED => {
            // SAFETY: `kind` selects `locked`.
            let bearing = unsafe { limit.data.locked };
            if !bearing.is_finite() {
                return Err(Error::invalid_argument("bearing_limit must be finite"));
            }
            Ok(BearingLimit::Locked { bearing })
        }
        MLN_BEARING_LIMIT_KIND_LOCKED_BELOW => {
            // SAFETY: `kind` selects `locked_below`.
            let locked = unsafe { limit.data.locked_below };
            if !locked.min_zoom.is_finite() || !locked.bearing.is_finite() {
                return Err(Error::invalid_argument("bearing_limit values must be finite"));
            }
            Ok(BearingLimit::LockedBelow { min_zoom: locked.min_zoom, bearing: locked.bearing })
        }
        other => Err(Error::invalid_argument(format!("bearing_limit kind {other} is invalid"))),
    }
}

pub(crate) fn from_bearing_limit(limit: BearingLimit) -> mln_bearing_limit {
    match limit {
        BearingLimit::Free => mln_bearing_limit {
            kind: MLN_BEARING_LIMIT_KIND_FREE,
            // SAFETY: zeros are a valid `mln_bearing_limit_data`.
            data: unsafe { core::mem::zeroed() },
        },
        BearingLimit::Locked { bearing } => {
            mln_bearing_limit { kind: MLN_BEARING_LIMIT_KIND_LOCKED, data: mln_bearing_limit_data { locked: bearing } }
        }
        BearingLimit::LockedBelow { min_zoom, bearing } => mln_bearing_limit {
            kind: MLN_BEARING_LIMIT_KIND_LOCKED_BELOW,
            data: mln_bearing_limit_data { locked_below: mln_bearing_limit_locked_below { min_zoom, bearing } },
        },
    }
}

pub(crate) fn from_constrain_mode(mode: ConstrainMode) -> u32 {
    match mode {
        ConstrainMode::None => MLN_CONSTRAIN_MODE_NONE,
        ConstrainMode::HeightOnly => MLN_CONSTRAIN_MODE_HEIGHT_ONLY,
        ConstrainMode::WidthAndHeight => MLN_CONSTRAIN_MODE_WIDTH_AND_HEIGHT,
        ConstrainMode::Screen => MLN_CONSTRAIN_MODE_SCREEN,
    }
}

pub(crate) fn from_globe_pan_mode(mode: GlobePanMode) -> u32 {
    match mode {
        GlobePanMode::Turntable => MLN_GLOBE_PAN_MODE_TURNTABLE,
        GlobePanMode::Trackball => MLN_GLOBE_PAN_MODE_TRACKBALL,
    }
}

fn axis_elasticity(axis: mln_axis_elasticity, name: &str) -> Result<AxisElasticity, Error> {
    if !axis.max_overscroll.is_finite() || axis.max_overscroll < 0.0 {
        return Err(Error::invalid_argument(format!("{name}.max_overscroll must be finite and non-negative")));
    }
    if !axis.resistance.is_finite() || axis.resistance < 0.0 || axis.resistance > 1.0 {
        return Err(Error::invalid_argument(format!("{name}.resistance must be finite and in [0, 1]")));
    }
    if !axis.damping_ratio.is_finite() || axis.damping_ratio < 0.0 {
        return Err(Error::invalid_argument(format!("{name}.damping_ratio must be finite and non-negative")));
    }
    if axis.max_overscroll > 0.0 {
        if axis.resistance == 0.0 {
            return Err(Error::invalid_argument(format!(
                "{name}.resistance must be positive when max_overscroll is positive"
            )));
        }
        if axis.response_ms == 0 || axis.damping_ratio == 0.0 {
            return Err(Error::invalid_argument(format!(
                "{name} response_ms and damping_ratio must be positive when max_overscroll is positive"
            )));
        }
    }
    Ok(AxisElasticity {
        max_overscroll: axis.max_overscroll,
        resistance: axis.resistance,
        response: Duration::from_millis(axis.response_ms),
        damping_ratio: axis.damping_ratio,
    })
}

pub(crate) fn camera_elasticity(elasticity: mln_camera_elasticity) -> Result<CameraElasticity, Error> {
    Ok(CameraElasticity {
        zoom: axis_elasticity(elasticity.zoom, "elasticity.zoom")?,
        pitch: axis_elasticity(elasticity.pitch, "elasticity.pitch")?,
        bearing: axis_elasticity(elasticity.bearing, "elasticity.bearing")?,
        pan: axis_elasticity(elasticity.pan, "elasticity.pan")?,
    })
}

fn from_axis_elasticity(axis: AxisElasticity) -> mln_axis_elasticity {
    mln_axis_elasticity {
        max_overscroll: axis.max_overscroll,
        resistance: axis.resistance,
        response_ms: u64::try_from(axis.response.as_millis()).unwrap_or(u64::MAX),
        damping_ratio: axis.damping_ratio,
    }
}

pub(crate) fn from_camera_elasticity(elasticity: CameraElasticity) -> mln_camera_elasticity {
    mln_camera_elasticity {
        zoom: from_axis_elasticity(elasticity.zoom),
        pitch: from_axis_elasticity(elasticity.pitch),
        bearing: from_axis_elasticity(elasticity.bearing),
        pan: from_axis_elasticity(elasticity.pan),
    }
}

fn axis_detent(d: mln_axis_detent, axis: &str) -> Result<Detent, Error> {
    let snap_duration = abi::duration_ms(d.snap_duration_ms, &format!("detents.{axis}.snap_duration_ms"))?;
    let detent = Detent {
        spacing: d.spacing,
        offset: d.offset,
        width: d.width,
        strength: d.strength,
        snap_tolerance: d.snap_tolerance,
        snap_duration,
    };
    detent.validate().map_err(|error| Error::invalid_argument(format!("detents.{axis}: {}", error.message)))?;
    Ok(detent)
}

fn camera_detents(d: mln_camera_detents) -> Result<CameraDetents, Error> {
    Ok(CameraDetents {
        zoom: axis_detent(d.zoom, "zoom")?,
        bearing: axis_detent(d.bearing, "bearing")?,
        pitch: axis_detent(d.pitch, "pitch")?,
    })
}

pub(crate) fn from_camera_detents(d: CameraDetents) -> mln_camera_detents {
    let axis = |detent: Detent| mln_axis_detent {
        spacing: detent.spacing,
        offset: detent.offset,
        width: detent.width,
        strength: detent.strength,
        snap_tolerance: detent.snap_tolerance,
        snap_duration_ms: detent.snap_duration.as_secs_f64() * 1000.0,
    };
    mln_camera_detents { zoom: axis(d.zoom), bearing: axis(d.bearing), pitch: axis(d.pitch) }
}

const _: () = assert!(MAX_AXIS_NOTCHES == MLN_CAMERA_AXIS_NOTCH_CAPACITY as usize);

/// # Safety
///
/// Each count and the entries it names must be initialized.
pub(crate) unsafe fn camera_notches(n: *const mln_camera_notches) -> Result<CameraNotches, Error> {
    let axis = |a: *const mln_axis_notches| {
        // SAFETY: only the initialized prefix is read, after checking its length.
        let values = unsafe {
            let count = (*a).notch_count;
            if count > MAX_AXIS_NOTCHES {
                return Err(Error::invalid_argument("too many notches on a camera axis"));
            }
            core::slice::from_raw_parts((&raw const (*a).notches).cast::<mln_axis_notch>(), count)
        };
        Ok(values.iter().map(|n| Notch { spacing: n.spacing, offset: n.offset, kind: n.kind }).collect())
    };
    // SAFETY: the caller provides all three axes.
    let notches = unsafe {
        CameraNotches {
            zoom: axis(&raw const (*n).zoom)?,
            bearing: axis(&raw const (*n).bearing)?,
            pitch: axis(&raw const (*n).pitch)?,
        }
    };
    notches.validate()?;
    Ok(notches)
}

pub(crate) fn from_camera_notches(n: &CameraNotches) -> mln_camera_notches {
    let axis = |grids: &[Notch]| {
        let mut notches = [mln_axis_notch { spacing: 0.0, offset: 0.0, kind: 0 }; MAX_AXIS_NOTCHES];
        for (out, &Notch { spacing, offset, kind }) in notches.iter_mut().zip(grids) {
            *out = mln_axis_notch { spacing, offset, kind };
        }
        mln_axis_notches { notch_count: grids.len(), notches }
    };
    mln_camera_notches { zoom: axis(&n.zoom), bearing: axis(&n.bearing), pitch: axis(&n.pitch) }
}

/// # Safety
///
/// `m` points to a readable `mln_axis_momentum` whose `model` is initialized.
/// When `model` is not `MLN_MOMENTUM_MODEL_NONE`, the active variant of `data`
/// and `min_speed`, `max_speed`, and `max_distance` must also be initialized.
unsafe fn axis_momentum(m: *const mln_axis_momentum, axis: &str) -> Result<Option<MomentumDecay>, Error> {
    // SAFETY: `model` is always initialized; other members are read only when
    // `model` selects an active decay.
    let model = unsafe { (&raw const (*m).model).read() };
    let model = match model {
        MLN_MOMENTUM_MODEL_NONE => return Ok(None),
        MLN_MOMENTUM_MODEL_FRICTION => {
            // SAFETY: `model` selects the `friction` variant.
            let f = unsafe { (&raw const (*m).data.friction).read() };
            let half_life = abi::positive_duration_ms(f.half_life_ms, &format!("momentum.{axis}.half_life_ms"))?;
            MomentumDecayModel::Friction { half_life, stop_speed: f.stop_speed }
        }
        MLN_MOMENTUM_MODEL_CURVE => {
            // SAFETY: `model` selects the `curve` variant.
            let c = unsafe { (&raw const (*m).data.curve).read() };
            let duration = abi::positive_duration_ms(c.duration_ms, &format!("momentum.{axis}.duration_ms"))?;
            let easing = MomentumEasing { x1: c.easing.x1, y1: c.easing.y1, x2: c.easing.x2, y2: c.easing.y2 };
            MomentumDecayModel::Curve {
                reference_speed: c.reference_speed,
                duration,
                exponent: c.duration_exponent,
                easing,
            }
        }
        other => return Err(Error::invalid_argument(format!("momentum.{axis} has invalid model {other}"))),
    };
    // SAFETY: `model` is an active decay, so the speed/distance bounds are initialized.
    let (min_speed, max_speed, max_distance) = unsafe {
        ((&raw const (*m).min_speed).read(), (&raw const (*m).max_speed).read(), (&raw const (*m).max_distance).read())
    };
    let decay = MomentumDecay { model, min_speed, max_speed, max_distance };
    decay.validate().map_err(|error| Error::invalid_argument(format!("momentum.{axis}: {}", error.message)))?;
    Ok(Some(decay))
}

/// # Safety
///
/// Each axis of `m` satisfies [`axis_momentum`]'s contract.
unsafe fn camera_momentum(m: *const mln_camera_momentum) -> Result<CameraMomentum, Error> {
    // SAFETY: the caller provides all four axes.
    unsafe {
        Ok(CameraMomentum {
            pan: axis_momentum(&raw const (*m).pan, "pan")?,
            zoom: axis_momentum(&raw const (*m).zoom, "zoom")?,
            bearing: axis_momentum(&raw const (*m).bearing, "bearing")?,
            pitch: axis_momentum(&raw const (*m).pitch, "pitch")?,
        })
    }
}

pub(crate) fn from_camera_momentum(m: &CameraMomentum) -> mln_camera_momentum {
    let axis = |decay: Option<MomentumDecay>| match decay {
        None => mln_axis_momentum {
            model: MLN_MOMENTUM_MODEL_NONE,
            data: mln_momentum_model_data { friction: mln_momentum_friction { half_life_ms: 0.0, stop_speed: 0.0 } },
            min_speed: 0.0,
            max_speed: 0.0,
            max_distance: 0.0,
        },
        Some(decay) => {
            let (model, data) = match decay.model {
                MomentumDecayModel::Friction { half_life, stop_speed } => (
                    MLN_MOMENTUM_MODEL_FRICTION,
                    mln_momentum_model_data {
                        friction: mln_momentum_friction { half_life_ms: half_life.as_secs_f64() * 1000.0, stop_speed },
                    },
                ),
                MomentumDecayModel::Curve { reference_speed, duration, exponent, easing } => (
                    MLN_MOMENTUM_MODEL_CURVE,
                    mln_momentum_model_data {
                        curve: mln_momentum_curve {
                            reference_speed,
                            duration_ms: duration.as_secs_f64() * 1000.0,
                            duration_exponent: exponent,
                            easing: mln_unit_bezier { x1: easing.x1, y1: easing.y1, x2: easing.x2, y2: easing.y2 },
                        },
                    },
                ),
            };
            mln_axis_momentum {
                model,
                data,
                min_speed: decay.min_speed,
                max_speed: decay.max_speed,
                max_distance: decay.max_distance,
            }
        }
    };
    mln_camera_momentum { pan: axis(m.pan), zoom: axis(m.zoom), bearing: axis(m.bearing), pitch: axis(m.pitch) }
}

/// The camera settings of a caller's map options.
///
/// # Safety
///
/// As [`viewport_options`].
pub(crate) unsafe fn camera_settings_options(
    fields: Fields,
    options: *const mln_map_options,
) -> Result<CameraSettingsOptions, Error> {
    // SAFETY: the caller's contract; each member is read only when its bit is
    // set. `notches` and `momentum` are parsed directly by pointer so inactive
    // entries/fields are never read.
    let (
        bounds,
        constrain_mode,
        min_zoom,
        max_zoom,
        min_pitch,
        max_pitch,
        bearing,
        globe_pan_mode,
        elasticity,
        detents,
        animation,
    ) = unsafe {
        (
            fields.read(MLN_MAP_OPTION_BOUNDS, &raw const (*options).bounds),
            fields.read(MLN_MAP_OPTION_CONSTRAIN_MODE, &raw const (*options).constrain_mode),
            fields.read(MLN_MAP_OPTION_MIN_ZOOM, &raw const (*options).min_zoom),
            fields.read(MLN_MAP_OPTION_MAX_ZOOM, &raw const (*options).max_zoom),
            fields.read(MLN_MAP_OPTION_MIN_PITCH, &raw const (*options).min_pitch),
            fields.read(MLN_MAP_OPTION_MAX_PITCH, &raw const (*options).max_pitch),
            fields.read(MLN_MAP_OPTION_BEARING_LIMIT, &raw const (*options).bearing_limit),
            fields.read(MLN_MAP_OPTION_GLOBE_PAN_MODE, &raw const (*options).globe_pan_mode),
            fields.read(MLN_MAP_OPTION_ELASTICITY, &raw const (*options).elasticity),
            fields.read(MLN_MAP_OPTION_DETENTS, &raw const (*options).detents),
            fields.read(MLN_MAP_OPTION_BOUNDS_ANIMATION, &raw const (*options).bounds_animation),
        )
    };
    let unbounded = fields.get(MLN_MAP_OPTION_UNBOUNDED, LatLngBounds::infinite());
    if bounds.is_some() && unbounded.is_some() {
        return Err(Error::invalid_argument(
            "MLN_MAP_OPTION_BOUNDS and MLN_MAP_OPTION_UNBOUNDED are mutually exclusive",
        ));
    }
    let bounds = bounds.map(geo::lat_lng_bounds).transpose()?.or(unbounded);
    let constrain_mode = match constrain_mode {
        None => None,
        Some(MLN_CONSTRAIN_MODE_NONE) => Some(ConstrainMode::None),
        Some(MLN_CONSTRAIN_MODE_HEIGHT_ONLY) => Some(ConstrainMode::HeightOnly),
        Some(MLN_CONSTRAIN_MODE_WIDTH_AND_HEIGHT) => Some(ConstrainMode::WidthAndHeight),
        Some(MLN_CONSTRAIN_MODE_SCREEN) => Some(ConstrainMode::Screen),
        Some(_) => return Err(Error::invalid_argument("constrain_mode is invalid")),
    };
    let globe_pan_mode = match globe_pan_mode {
        None => None,
        Some(MLN_GLOBE_PAN_MODE_TURNTABLE) => Some(GlobePanMode::Turntable),
        Some(MLN_GLOBE_PAN_MODE_TRACKBALL) => Some(GlobePanMode::Trackball),
        Some(_) => return Err(Error::invalid_argument("globe_pan_mode is invalid")),
    };
    if ![min_zoom, max_zoom, min_pitch].iter().all(|value| value.is_none_or(f64::is_finite)) {
        return Err(Error::invalid_argument("bound numeric fields must be finite"));
    }
    let max_pitch = max_pitch.map(pitch_limit).transpose()?;
    let bearing = bearing.map(bearing_limit).transpose()?;
    let elasticity = elasticity.map(camera_elasticity).transpose()?;
    let detents = detents.map(camera_detents).transpose()?;
    // SAFETY: `MLN_MAP_OPTION_NOTCHES` / `MLN_MAP_OPTION_MOMENTUM` guarantee
    // the active fields of those members are initialized.
    let notches = unsafe {
        fields.has(MLN_MAP_OPTION_NOTCHES).then(|| camera_notches(&raw const (*options).notches)).transpose()?
    };
    let momentum = unsafe {
        fields.has(MLN_MAP_OPTION_MOMENTUM).then(|| camera_momentum(&raw const (*options).momentum)).transpose()?
    };
    let animation = animation
        .as_ref()
        .map(|anim| {
            if anim.end_handler.callback.is_some() || anim.end_handler.release_user_data.is_some() {
                return Err(Error::invalid_argument("bounds_animation does not support end_handler"));
            }
            Animation::new(anim).map(|parsed| parsed.options)
        })
        .transpose()?;
    if let (Some(min), Some(max)) = (min_zoom, max_zoom)
        && min > max
    {
        return Err(Error::invalid_argument("min_zoom must be less than or equal to max_zoom"));
    }
    if let (Some(min), Some(max)) = (min_pitch, max_pitch)
        && min > max.max()
    {
        return Err(Error::invalid_argument("min_pitch must be less than or equal to max_pitch"));
    }
    Ok(CameraSettingsOptions {
        bounds,
        constrain_mode,
        max_zoom,
        min_zoom,
        max_pitch,
        min_pitch,
        bearing,
        globe_pan_mode,
        elasticity,
        detents,
        notches,
        momentum,
        animation,
    })
}

// MARK: - Camera commands

/// `mln_map_update_camera()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_map_update_camera(
    map: mln_map,
    update: *const mln_camera_update,
    completion: *const mln_completion,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        // SAFETY: the caller's contract.
        let update = unsafe { read_struct(update, "camera update must have a valid size") }?;
        let Some(mode) = update_mode(update.mode) else {
            return Err(Error::invalid_argument("camera update mode is invalid"));
        };
        // The update versions the camera that it holds.
        let camera = camera_options(&update.camera)?;
        let Animation { options: animation, handler } = Animation::new(&update.animation)?;
        let update = CameraUpdate { mode, camera, animation, phase: GesturePhase::None };
        // SAFETY: the caller's contract.
        unsafe {
            command(map, completion, move |map, reply| {
                send_with(handler, |on_end| map.update_camera_then(update, on_end, reply))
            })
        }
    })
}

/// `mln_map_apply_camera_delta()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_map_apply_camera_delta(
    map: mln_map,
    delta: *const mln_camera_delta,
    completion: *const mln_completion,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        // SAFETY: the caller's contract.
        let delta = unsafe { read_struct(delta, "camera delta must have a valid size") }?;
        let fields = Fields::new(delta.fields, KNOWN_CAMERA_DELTA_FIELDS, "mln_camera_delta.fields")?;
        let offset = fields.get(MLN_CAMERA_DELTA_OFFSET, delta.offset).map(geo::screen_point).transpose()?;
        let anchor = fields.get(MLN_CAMERA_DELTA_ANCHOR, delta.anchor);
        let Animation { options: animation, handler } = Animation::new(&delta.animation)?;
        let delta = CameraDelta {
            offset,
            scale: fields.get(MLN_CAMERA_DELTA_SCALE, delta.scale),
            bearing: fields.get(MLN_CAMERA_DELTA_BEARING, delta.bearing),
            pitch: fields.get(MLN_CAMERA_DELTA_PITCH, delta.pitch),
            anchor: anchor.map(|anchor| ScreenCoordinate::new(anchor.x, anchor.y)),
            release: None,
            animation,
            phase: GesturePhase::None,
            interrupt_only: None,
            discrete: false,
        };
        delta.validate().map_err(|error| Error::invalid_argument(error.to_string()))?;
        // SAFETY: the caller's contract.
        unsafe {
            command(map, completion, move |map, reply| {
                send_with(handler, |on_end| map.apply_camera_delta_then(delta, on_end, reply))
            })
        }
    })
}

/// `mln_map_cancel_camera_transitions()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_map_cancel_camera_transitions(
    map: mln_map,
    transition_id: *const u64,
    completion: *const mln_completion,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        // SAFETY: the caller's contract: null, or a readable ID.
        let transition_id = unsafe { transition_id.as_ref() }.copied();
        // SAFETY: the caller's contract.
        unsafe {
            command(map, completion, move |map, reply| match transition_id {
                Some(id) => map.cancel_camera_transitions_with_id(id, reply),
                None => map.cancel_camera_transitions(reply),
            })
        }
    })
}

/// `mln_map_get_camera()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_map_get_camera(
    map: mln_map,
    completion: *const mln_completion,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        // SAFETY: the caller's contract.
        unsafe {
            query(map, completion, ::mln_runtime::Map::camera, |queried| {
                Plain(mln_camera_query_result { generation: queried.generation, camera: from_camera(queried.camera) })
            })
        }
    })
}

/// `mln_map_lat_lng_bounds_for_camera()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_map_lat_lng_bounds_for_camera(
    map: mln_map,
    camera: *const mln_camera_options,
    completion: *const mln_completion,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        // SAFETY: the caller's contract.
        let camera = unsafe { read_camera_options(camera) }?;
        // SAFETY: the caller's contract.
        unsafe {
            query(
                map,
                completion,
                |map, reply| map.lat_lng_bounds_for_camera(camera, reply),
                |bounds| Plain(geo::from_lat_lng_bounds(bounds)),
            )
        }
    })
}

// MARK: - Fits

/// The members of fit options, whose size the struct that holds them
/// versions.
fn fit_fields(fit: &mln_camera_fit_options) -> Result<CameraFitOptions, Error> {
    let fields = Fields::new(fit.fields, KNOWN_CAMERA_FIT_OPTION_FIELDS, "mln_camera_fit_options.fields")?;
    let margin = fields
        .get(MLN_CAMERA_FIT_OPTION_MARGIN, fit.margin)
        .map(|margin| geo::edge_insets(margin, "margin"))
        .transpose()?
        .unwrap_or_default();
    let focus =
        fields.get(MLN_CAMERA_FIT_OPTION_FOCUS, fit.focus).map(|focus| geo::focus(focus, "camera fit")).transpose()?;
    let center = fields.get(MLN_CAMERA_FIT_OPTION_CENTER, fit.center).map(geo::lat_lng).transpose()?;
    let bearing = fields.get(MLN_CAMERA_FIT_OPTION_BEARING, fit.bearing);
    let pitch = fields.get(MLN_CAMERA_FIT_OPTION_PITCH, fit.pitch);
    let max_zoom = fields.get(MLN_CAMERA_FIT_OPTION_MAX_ZOOM, fit.max_zoom);
    if ![bearing, pitch, max_zoom].into_iter().all(|value| value.is_none_or(f64::is_finite)) {
        return Err(Error::invalid_argument("camera fit bearing, pitch and max_zoom must be finite"));
    }
    Ok(CameraFitOptions { margin, focus, center, bearing, pitch, max_zoom })
}

/// A caller's fit options, which may be null for the defaults.
///
/// # Safety
///
/// As for [`abi::read_sized`].
unsafe fn fit_options(options: *const mln_camera_fit_options) -> Result<CameraFitOptions, Error> {
    if options.is_null() {
        return Ok(CameraFitOptions::default());
    }
    // SAFETY: the caller's contract.
    fit_fields(&unsafe { abi::read_sized(options) }?)
}

/// The area of a caller's `mln_camera_fit_area`.
///
/// # Safety
///
/// `area` is null or points to a readable area of the size it declares, whose
/// member for its kind is initialized and whose pointers are valid.
unsafe fn fit_area(area: *const mln_camera_fit_area) -> Result<CameraFitArea, Error> {
    // SAFETY: the caller's contract.
    let area = unsafe { read_struct(area, "camera fit area must have a valid size") }?;
    match area.kind {
        MLN_CAMERA_FIT_AREA_KIND_BOUNDS => {
            // SAFETY: the kind names this member, which the caller's contract
            // initializes.
            geo::lat_lng_bounds(unsafe { area.data.bounds }).map(CameraFitArea::Bounds)
        }
        MLN_CAMERA_FIT_AREA_KIND_COORDINATES => {
            // SAFETY: as above.
            let coordinates = unsafe { area.data.coordinates };
            if coordinates.coordinate_count == 0 {
                return Err(Error::invalid_argument("coordinate_count must be greater than 0"));
            }
            // SAFETY: the caller's contract.
            unsafe { geo::lat_lngs(coordinates.coordinates, coordinates.coordinate_count) }
                .map(CameraFitArea::Coordinates)
        }
        MLN_CAMERA_FIT_AREA_KIND_GEOMETRY_JSON => {
            // SAFETY: as above, and the caller's contract makes the view valid.
            let json = unsafe { buffer::text(area.data.geometry_json, "geometry") }?;
            let geometry = geo::geometry(json, "geometry")?;
            let mut empty = true;
            for_each_point(&geometry, &mut |_| empty = false);
            if empty {
                return Err(Error::invalid_argument("geometry must contain at least one coordinate"));
            }
            Ok(CameraFitArea::Geometry(geometry))
        }
        kind => Err(Error::invalid_argument(format!("camera fit area kind {kind} is invalid"))),
    }
}

/// `mln_map_camera_for_area()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_map_camera_for_area(
    map: mln_map,
    area: *const mln_camera_fit_area,
    fit_options: *const mln_camera_fit_options,
    completion: *const mln_completion,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        // SAFETY: the caller's contract.
        let area = unsafe { fit_area(area) }?;
        // SAFETY: the caller's contract.
        let options = unsafe { self::fit_options(fit_options) }?;
        // SAFETY: the caller's contract.
        unsafe {
            query(
                map,
                completion,
                |map, reply| map.camera_for(area, options, reply),
                |camera| Plain(from_camera_options(&camera)),
            )
        }
    })
}

/// `mln_map_fit_camera()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_map_fit_camera(
    map: mln_map,
    area: *const mln_camera_fit_area,
    update: *const mln_camera_fit_update,
    completion: *const mln_completion,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        // SAFETY: the caller's contract.
        let area = unsafe { fit_area(area) }?;
        // SAFETY: the caller's contract.
        let update = unsafe { read_struct(update, "camera fit update must have a valid size") }?;
        let mode =
            update_mode(update.mode).ok_or_else(|| Error::invalid_argument("camera fit update mode is invalid"))?;
        // The update versions the fit options that it holds.
        let fit = fit_fields(&update.fit)?;
        let Animation { options: animation, handler } = Animation::new(&update.animation)?;
        let update = CameraFitUpdate { mode, fit, animation };
        // SAFETY: the caller's contract.
        unsafe {
            command(map, completion, move |map, reply| {
                send_with(handler, |on_end| map.fit_camera_then(area, &update, on_end, reply))
            })
        }
    })
}

// MARK: - Limits and placement

fn free_camera_options(options: &mln_free_camera_options) -> Result<FreeCameraOptions, Error> {
    let fields = Fields::new(options.fields, KNOWN_FREE_CAMERA_OPTION_FIELDS, "mln_free_camera_options.fields")?;
    let position = fields
        .get(MLN_FREE_CAMERA_OPTION_POSITION, options.position)
        .map(|position| glam::DVec3::new(position.x, position.y, position.z));
    if position.is_some_and(|position| !position.is_finite()) {
        return Err(Error::invalid_argument("free camera position values must be finite"));
    }
    let orientation = fields
        .get(MLN_FREE_CAMERA_OPTION_ORIENTATION, options.orientation)
        .map(|orientation| glam::DQuat::from_xyzw(orientation.x, orientation.y, orientation.z, orientation.w));
    if let Some(orientation) = orientation {
        if !orientation.is_finite() {
            return Err(Error::invalid_argument("free camera orientation values must be finite"));
        }
        if orientation.length_squared() == 0.0 {
            return Err(Error::invalid_argument("free camera orientation must not be zero length"));
        }
    }
    Ok(FreeCameraOptions { position, orientation })
}

/// `mln_map_set_free_camera_options()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_map_set_free_camera_options(
    map: mln_map,
    options: *const mln_free_camera_options,
    completion: *const mln_completion,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        // SAFETY: the caller's contract.
        let options = free_camera_options(&unsafe { abi::read_sized(options) }?)?;
        // SAFETY: the caller's contract.
        unsafe { command(map, completion, |map, reply| map.set_free_camera_options(options, reply)) }
    })
}

#[cfg(test)]
mod tests {
    use mln_engine::geo::Focus;
    use mln_style::geo::LatLng;

    use super::*;
    use crate::generated::types::{mln_buffer_view, mln_focus, mln_screen_point};

    fn options(fields: u32) -> mln_camera_options {
        mln_camera_options {
            size: size_of::<mln_camera_options>() as u32,
            fields,
            center: mln_lat_lng { latitude: 10.0, longitude: 20.0 },
            center_altitude: 0.0,
            focus: mln_focus { x: 0.25, y: 0.75 },
            anchor: mln_screen_point { x: 0.0, y: 0.0 },
            zoom: 3.0,
            bearing: 0.0,
            pitch: 0.0,
            roll: 0.0,
            field_of_view: f64::NAN,
        }
    }

    #[test]
    fn camera_options_set_only_their_fields() {
        let camera = camera_options(&options(MLN_CAMERA_OPTION_CENTER | MLN_CAMERA_OPTION_ZOOM)).unwrap();
        assert_eq!(camera.center.map(|center| center.longitude()), Some(20.0));
        assert_eq!(camera.zoom, Some(3.0));
        assert_eq!((camera.focus, camera.fov), (None, None));

        let error = camera_options(&options(MLN_CAMERA_OPTION_FOV)).unwrap_err();
        assert_eq!(error.message(), "enabled camera numeric fields must be finite");
        let mut past_the_edge = options(MLN_CAMERA_OPTION_FOCUS);
        past_the_edge.focus.y = 1.5;
        assert_eq!(camera_options(&past_the_edge).unwrap_err().message(), "camera focus must be within 0 and 1");
        past_the_edge.focus = mln_focus { x: f64::NAN, y: 0.5 };
        assert!(camera_options(&past_the_edge).is_err());
        assert!(camera_options(&options(1 << 9)).unwrap_err().message().contains("unknown bits"));
        let mut past_the_pole = options(MLN_CAMERA_OPTION_CENTER);
        past_the_pole.center.latitude = 91.0;
        assert!(camera_options(&past_the_pole).is_err());
    }

    #[test]
    fn camera_options_round_trip_their_fields() {
        let sent = options(MLN_CAMERA_OPTION_CENTER | MLN_CAMERA_OPTION_ZOOM | MLN_CAMERA_OPTION_FOCUS);
        let returned = from_camera_options(&camera_options(&sent).unwrap());
        assert_eq!(returned.fields, sent.fields);
        assert_eq!((returned.center.longitude, returned.zoom), (20.0, 3.0));
        assert_eq!((returned.focus.x, returned.focus.y), (0.25, 0.75));
        assert_eq!(from_camera_options(&CameraOptions::default()).fields, 0);
    }

    fn animation(fields: u32) -> mln_animation_options {
        // SAFETY: zeros are valid animation options: no handler.
        let mut animation: mln_animation_options = unsafe { core::mem::zeroed() };
        animation.fields = fields;
        animation
    }

    #[test]
    fn animations_check_the_members_they_set() {
        let mut unread = animation(0);
        unread.duration_ms = f64::NAN;
        unread.velocity = -1.0;
        assert!(Animation::new(&unread).is_ok());
        let cases: [(_, fn(&mut mln_animation_options), _); 6] = [
            (MLN_ANIMATION_OPTION_DURATION, |a| a.duration_ms = 1e300, "native duration range"),
            (MLN_ANIMATION_OPTION_MAX_DURATION, |a| a.max_duration_ms = -1.0, "native duration range"),
            (MLN_ANIMATION_OPTION_VELOCITY, |a| a.velocity = 0.0, "positive and finite"),
            (MLN_ANIMATION_OPTION_MIN_ZOOM, |a| a.min_zoom = f64::INFINITY, "min_zoom must be finite"),
            (MLN_ANIMATION_OPTION_EASING, |a| a.easing.x1 = 1.5, "within [0, 1]"),
            (1 << 31, |_| {}, "unknown bits"),
        ];
        for (fields, edit, expected) in cases {
            let mut options = animation(fields);
            edit(&mut options);
            let message = Animation::new(&options).err().unwrap().message().to_owned();
            assert!(message.contains(expected), "{message}");
        }
        let mut retaining = animation(0);
        retaining.end_handler.release_user_data = Some(crate::delivery::tests::Log::release);
        assert!(Animation::new(&retaining).err().unwrap().message().contains("must not retain user data"));
    }

    #[test]
    fn an_end_handler_ends_once_and_cancels_an_unended_command() {
        use crate::delivery::tests::Log;

        unsafe extern "C" fn record(user_data: *mut c_void, end: *const mln_camera_transition_end) {
            // SAFETY: the log's pointer, and the end that the handler lends.
            let outcome = unsafe { (*end).outcome };
            Log::record(crate::callback::UserData::new(user_data), char::from(b'0' + outcome as u8));
        }
        let log = Log::new();
        let handler = |token| mln_camera_transition_handler {
            callback: Some(record),
            user_data: log.pointer(token),
            release_user_data: Some(Log::release),
            queue: handles::NULL,
        };

        let ended = EndHandler::new(&handler('e')).unwrap().unwrap();
        ended.ownership.accept();
        ended.end(&TransitionEnd { outcome: TransitionOutcome::Replaced, ..TransitionEnd::default() });
        ended.end(&TransitionEnd::default());
        drop(ended);
        assert_eq!(log.take(), "e3er");

        let dropped = EndHandler::new(&handler('d')).unwrap().unwrap();
        dropped.ownership.accept();
        drop(dropped);
        assert_eq!(log.take(), "d1dr");

        let refused = EndHandler::new(&handler('x')).unwrap().unwrap();
        drop(refused.claim());
        drop(refused);
        assert_eq!(log.take(), "");
    }

    #[test]
    fn a_fit_area_needs_a_known_kind_and_a_coordinate() {
        // SAFETY: zeros are a valid area of no kind.
        let area = |kind| mln_camera_fit_area {
            size: size_of::<mln_camera_fit_area>() as u32,
            kind,
            ..unsafe { core::mem::zeroed() }
        };
        let empty_geometry = br#"{"type":"MultiPoint","coordinates":[]}"#;
        let mut geometry = area(MLN_CAMERA_FIT_AREA_KIND_GEOMETRY_JSON);
        geometry.data.geometry_json =
            mln_buffer_view { data: empty_geometry.as_ptr().cast(), size: empty_geometry.len() };
        for (area, expected) in [
            (area(0), "kind 0 is invalid"),
            (area(MLN_CAMERA_FIT_AREA_KIND_COORDINATES), "coordinate_count must be greater than 0"),
            (geometry, "at least one coordinate"),
        ] {
            // SAFETY: a local area whose views name static bytes.
            let message = unsafe { fit_area(&raw const area) }.unwrap_err().message().to_owned();
            assert!(message.contains(expected), "{message}");
        }
    }

    fn fit(fields: u32) -> mln_camera_fit_options {
        mln_camera_fit_options {
            size: size_of::<mln_camera_fit_options>() as u32,
            fields,
            focus: mln_focus { x: 0.5, y: 0.75 },
            center: mln_lat_lng { latitude: 10.0, longitude: 20.0 },
            // SAFETY: zeros are valid fit options.
            ..unsafe { core::mem::zeroed() }
        }
    }

    #[test]
    fn fit_options_read_their_focus_and_center() {
        let read = fit_fields(&fit(MLN_CAMERA_FIT_OPTION_FOCUS | MLN_CAMERA_FIT_OPTION_CENTER)).unwrap();
        assert_eq!(read.focus, Some(Focus::new(0.5, 0.75)));
        assert_eq!(read.center, Some(LatLng::new(10.0, 20.0).unwrap()));

        let mut unread = fit(0);
        unread.focus.x = -1.0;
        unread.center.latitude = 91.0;
        assert_eq!(fit_fields(&unread).unwrap(), CameraFitOptions::default());

        let mut past_the_edge = fit(MLN_CAMERA_FIT_OPTION_FOCUS);
        past_the_edge.focus.x = -0.25;
        assert_eq!(fit_fields(&past_the_edge).unwrap_err().message(), "camera fit focus must be within 0 and 1");
        let mut past_the_pole = fit(MLN_CAMERA_FIT_OPTION_CENTER);
        past_the_pole.center.latitude = 91.0;
        assert!(fit_fields(&past_the_pole).unwrap_err().message().starts_with("latitude"));
    }

    #[test]
    fn bounds_options_keep_unbounded_apart_from_bounds() {
        // SAFETY: zeros are valid map options.
        let mut options: mln_map_options = unsafe { core::mem::zeroed() };
        let bounds = |options: &mln_map_options| {
            // SAFETY: a local struct whose members are all initialized.
            unsafe { camera_settings_options(Fields::new(options.fields, u32::MAX, "fields").unwrap(), options) }
        };
        options.fields = MLN_MAP_OPTION_UNBOUNDED;
        assert_eq!(bounds(&options).unwrap().bounds, Some(LatLngBounds::infinite()));
        options.fields |= MLN_MAP_OPTION_BOUNDS;
        assert!(bounds(&options).unwrap_err().message().contains("mutually exclusive"));
        options.fields = MLN_MAP_OPTION_MIN_PITCH | MLN_MAP_OPTION_MAX_PITCH;
        options.min_pitch = 30.0;
        assert!(bounds(&options).unwrap_err().message().starts_with("min_pitch"));
    }
}
