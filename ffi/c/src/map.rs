//! `map.h`: maps' lifecycle, snapshots, settings, size, styles by URL or
//! JSON, and feature state.

use std::sync::Arc;

use ::mln_engine::map::{MapMode, MapSnapshot, TerrainOptions, TerrainSkirtLength};
use ::mln_runtime::{Applied, EventMask, FeatureState, FeatureStateSelector, MapOptions, MapSettings};
use mln_style::constants::DEFAULT_STYLE_TRANSITION_EASE;
use mln_style::feature::{Identifier, Value};
use mln_style::geo::LatLngBounds;
use mln_style::size::Size;
use parking_lot::Mutex;

use crate::buffer::LentText;
use crate::completion::{self, CompletionValue, Generations, PendingCompletion};
use crate::error::Error;
use crate::generated::abi::{
    KNOWN_FEATURE_STATE_SELECTOR_FIELDS, KNOWN_MAP_CREATE_OPTION_FIELDS, KNOWN_MAP_OPTION_FIELDS,
};
use crate::generated::types::{
    MLN_FEATURE_ID_TYPE_DOUBLE, MLN_FEATURE_ID_TYPE_INT, MLN_FEATURE_ID_TYPE_STRING, MLN_FEATURE_ID_TYPE_UINT,
    MLN_FEATURE_STATE_SELECTOR_FEATURE_ID, MLN_JSON_DOCUMENT_KIND_TEXT, MLN_JSON_DOCUMENT_KIND_URL,
    MLN_JSON_DOCUMENT_KIND_WIRE, MLN_MAP_CREATE_OPTION_ANTIALIASING_SAMPLE_COUNT, MLN_MAP_CREATE_OPTION_EVENT_MASK,
    MLN_MAP_CREATE_OPTION_FALLBACK_FONT_FACES, MLN_MAP_CREATE_OPTION_LOCAL_IDEOGRAPHS_ENABLED,
    MLN_MAP_CREATE_OPTION_SYSTEM_FONTS_ENABLED, MLN_MAP_CREATE_OPTION_TERRAIN_DRAPE_MEMORY_LIMIT,
    MLN_MAP_CREATE_OPTION_TERRAIN_SKIRT_LENGTH, MLN_MAP_CREATE_OPTION_TILE_CACHE_ENABLED, MLN_MAP_MODE_CONTINUOUS,
    MLN_MAP_MODE_STATIC, MLN_MAP_MODE_TILE, MLN_MAP_OPTION_ANTIALIASING_SAMPLE_COUNT, MLN_MAP_OPTION_CLEAR_COLOR,
    MLN_MAP_OPTION_ENABLE_PLACEMENT_TRANSITIONS, MLN_MAP_OPTION_EVENT_MASK, MLN_MAP_OPTION_TRANSITION_EASING,
    MLN_TERRAIN_SKIRT_LENGTH_AUTO, MLN_TERRAIN_SKIRT_LENGTH_NONE, mln_buffer_view, mln_camera_settings, mln_color,
    mln_completion, mln_diagnostic, mln_feature_state_selector, mln_free_camera, mln_json_document, mln_json_value,
    mln_lat_lng_bounds, mln_logical_extent, mln_map, mln_map_create_options, mln_map_options, mln_map_snapshot,
    mln_map_tile_settings, mln_map_transition_settings, mln_quaternion, mln_runtime, mln_runtime_event_flags,
    mln_status, mln_unit_bezier, mln_vec3,
};
use crate::handles::{self, HandleKind, HandleTable};
use crate::runtime::{self, MapHandles};
use crate::{abi, buffer, camera, geo, parse_thread, view};

pub(crate) struct MapObject {
    pub(crate) map: ::mln_runtime::Map,
    /// The handles of the runtime's maps, which this map's entry leaves once
    /// it is released.
    handles: Arc<MapHandles>,
    /// Keeps the runtime's registry callback registrations alive while this map
    /// lives.
    pub(crate) keep_alive: crate::registry::KeepAlive,
    /// The queued wakes of the map's current or most recent attached render
    /// target, if any.
    pub(crate) wakes: Mutex<Option<crate::render_session::TargetWakes>>,
}

impl MapObject {
    pub(crate) fn command_reply(&self, pending: Option<PendingCompletion>) -> ::mln_runtime::Reply<Applied> {
        let Some(pending) = pending else { return completion::discard_reply() };
        let map = self.map.clone();
        completion::reply(Some(pending), move |result| {
            let generations = generations(&map, result.as_ref().ok());
            (result.map(drop).map_err(Error::from), generations)
        })
    }

    /// Returns the queued wakes of the attached render target, or
    /// `InvalidState` when none has been attached yet.
    pub(crate) fn wakes(&self) -> Result<crate::render_session::TargetWakes, Error> {
        self.wakes.lock().clone().ok_or_else(|| Error::invalid_state("the map has no attached render target"))
    }
}

static MAPS: HandleTable<MapObject> = HandleTable::new(HandleKind::Map);

/// The map that `map` names.
pub(crate) fn resolve(map: mln_map) -> Result<Arc<MapObject>, Error> {
    MAPS.get(map)
}

/// The map that `map` names, or `None` when it was retired.
pub(crate) fn find(map: mln_map) -> Result<Option<Arc<MapObject>>, Error> {
    MAPS.find(map)
}

/// The generations of the map's latest snapshot, which a query or a failed
/// command reports, as do the failure's events.
pub(crate) fn snapshot_generations(map: &::mln_runtime::Map) -> Generations {
    map.snapshot().map_or(Generations::default(), |snapshot| Generations {
        snapshot: snapshot.generation,
        render_update: snapshot.update_generation,
    })
}

/// The generations that a command's completion reports: those it applied
/// at, or for a failure, those of the map's latest snapshot.
pub(crate) fn generations(map: &::mln_runtime::Map, applied: Option<&Applied>) -> Generations {
    applied.map_or_else(
        || snapshot_generations(map),
        |applied| Generations { snapshot: applied.generation, render_update: applied.render_update_generation },
    )
}

/// Sends a map command, which takes an optional completion.
///
/// # Safety
///
/// `completion` is null or valid for the header's use of it.
pub(crate) unsafe fn command(
    map: mln_map,
    completion: *const mln_completion,
    send: impl FnOnce(&::mln_runtime::Map, ::mln_runtime::Reply<Applied>) -> Result<(), mln_style::error::Error>,
) -> Result<(), Error> {
    let object = resolve(map)?;
    // SAFETY: the caller's contract.
    let pending = unsafe { PendingCompletion::optional(completion) }?;
    send(&object.map, object.command_reply(pending))?;
    Ok(())
}

/// Sends a map query or render operation. The completion reports the
/// snapshot generations at the time the result is delivered.
///
/// # Safety
///
/// `completion` is null or valid for the header's use of it.
pub(crate) unsafe fn query<T: Send + 'static, V: CompletionValue>(
    map: mln_map,
    completion: *const mln_completion,
    send: impl FnOnce(&::mln_runtime::Map, ::mln_runtime::Reply<T>) -> Result<(), mln_style::error::Error>,
    value: impl FnOnce(T) -> V + Send + 'static,
) -> Result<(), Error> {
    let object = resolve(map)?;
    // SAFETY: the caller's contract.
    let pending = unsafe { PendingCompletion::new(completion) }?;
    let map = object.map.clone();
    let reply = completion::reply(Some(pending), move |result| {
        let generations = snapshot_generations(&map);
        (result.map(value).map_err(Error::from), generations)
    });
    send(&object.map, reply)?;
    Ok(())
}

/// The runtime layer's options for a caller's `mln_map_create_options`.
///
/// # Safety
///
/// `options` is null or points to a readable `mln_map_create_options` of the size it
/// declares, whose views are valid.
unsafe fn map_options(options: *const mln_map_create_options) -> Result<MapOptions, Error> {
    // SAFETY: the caller's contract.
    let raw = unsafe { abi::read_sized_uninit(options) }?;
    let ptr = raw.as_ptr();
    // SAFETY: `size` covers the struct; unmasked fields (`fields`,
    // `initial_extent`, `map_mode`, `text_language`) are always initialized by
    // the caller, while masked fields are read only when their bit is set.
    let fields = abi::Fields::new(
        unsafe { core::ptr::addr_of!((*ptr).fields).read() },
        KNOWN_MAP_CREATE_OPTION_FIELDS,
        "mln_map_create_options.fields",
    )?;
    let event_mask = if fields.has(MLN_MAP_CREATE_OPTION_EVENT_MASK) {
        // SAFETY: bit is set.
        let bits = unsafe { core::ptr::addr_of!((*ptr).event_mask).read() };
        EventMask::from_bits(bits)
            .ok_or_else(|| Error::invalid_argument("mln_map_create_options.event_mask contains unknown bits"))?
    } else {
        EventMask::ALL
    };
    // SAFETY: required field.
    let extent = unsafe { core::ptr::addr_of!((*ptr).initial_extent).read() };
    if extent.width == 0 || extent.height == 0 || !extent.scale_factor.is_finite() || extent.scale_factor <= 0.0 {
        return Err(Error::invalid_argument("initial extent dimensions and scale factor must be positive"));
    }
    // SAFETY: unmasked field.
    let map_mode = unsafe { core::ptr::addr_of!((*ptr).map_mode).read() };
    let mode = match abi::enum_value(map_mode, MLN_MAP_MODE_CONTINUOUS..=MLN_MAP_MODE_TILE, "map_mode")? {
        MLN_MAP_MODE_STATIC => MapMode::Static,
        MLN_MAP_MODE_TILE => MapMode::Tile,
        _ => MapMode::Continuous,
    };
    let mut terrain = TerrainOptions::default();
    if fields.has(MLN_MAP_CREATE_OPTION_TERRAIN_SKIRT_LENGTH) {
        // SAFETY: bit is set.
        let length = unsafe { core::ptr::addr_of!((*ptr).terrain_skirt_length).read() };
        let range = MLN_TERRAIN_SKIRT_LENGTH_AUTO..=MLN_TERRAIN_SKIRT_LENGTH_NONE;
        terrain.skirt_length = match abi::enum_value(length, range, "terrain_skirt_length")? {
            MLN_TERRAIN_SKIRT_LENGTH_NONE => TerrainSkirtLength::None,
            _ => TerrainSkirtLength::Auto,
        };
    }
    terrain.drape_memory_limit = fields
        .has(MLN_MAP_CREATE_OPTION_TERRAIN_DRAPE_MEMORY_LIMIT)
        // SAFETY: bit is set.
        .then(|| unsafe { core::ptr::addr_of!((*ptr).terrain_drape_memory_limit).read() });
    let fallback_font_faces = if fields.has(MLN_MAP_CREATE_OPTION_FALLBACK_FONT_FACES) {
        // SAFETY: bit is set, and the caller's contract.
        let input = unsafe {
            buffer::json_value_embedded(
                core::ptr::addr_of!((*ptr).fallback_font_faces).read(),
                "mln_map_create_options.fallback_font_faces",
            )
        }?;
        // Parsed once here, so that the call fails rather than the map's
        // creation, and on the parse thread, which has the stack for it.
        let parsed = parse_thread::run(move || mln_style::parse_fallback_font_faces(&input))?;
        let faces = parsed.map_err(|error| {
            Error::invalid_argument(format!("mln_map_create_options.fallback_font_faces is invalid: {}", error.message))
        })?;
        let faces: ::mln_engine::text::glyph::FontFaces =
            faces.iter().map(::mln_engine::text::glyph::FontFace::from).collect();
        Some(::mln_engine::map::FallbackFontFaces::Parsed(Arc::new(faces)))
    } else {
        None
    };
    // SAFETY: unmasked field, and the caller's contract.
    let language = unsafe {
        buffer::text(core::ptr::addr_of!((*ptr).text_language).read(), "mln_map_create_options.text_language")
    }?;
    if !language.is_empty() && !is_language_tag(language) {
        return Err(Error::invalid_argument(format!(
            "mln_map_create_options.text_language {language:?} isn't a BCP 47 language tag"
        )));
    }
    let system_fonts = !fields.has(MLN_MAP_CREATE_OPTION_SYSTEM_FONTS_ENABLED)
        // SAFETY: bit is set.
        || unsafe { core::ptr::addr_of!((*ptr).system_fonts_enabled).read() };
    let local_ideographs = !fields.has(MLN_MAP_CREATE_OPTION_LOCAL_IDEOGRAPHS_ENABLED)
        // SAFETY: bit is set.
        || unsafe { core::ptr::addr_of!((*ptr).local_ideographs_enabled).read() };
    let tile_cache_enabled = !fields.has(MLN_MAP_CREATE_OPTION_TILE_CACHE_ENABLED)
        // SAFETY: bit is set.
        || unsafe { core::ptr::addr_of!((*ptr).tile_cache_enabled).read() };
    let antialiasing_sample_count = if fields.has(MLN_MAP_CREATE_OPTION_ANTIALIASING_SAMPLE_COUNT) {
        // SAFETY: bit is set.
        unsafe { core::ptr::addr_of!((*ptr).antialiasing_sample_count).read() }.max(1)
    } else {
        1
    };
    let options = MapOptions {
        map: ::mln_engine::map::MapOptions {
            map_mode: mode,
            size: Size::new(extent.width, extent.height),
            scale_factor: extent.scale_factor,
            terrain,
            fallback_font_faces,
            system_fonts,
            local_ideographs,
            text_language: (!language.is_empty()).then(|| language.to_owned()),
            tile_cache_enabled,
            antialiasing_sample_count,
            ..Default::default()
        },
        event_mask,
    };
    Ok(options)
}

/// Whether `tag` is spelled as a BCP 47 language tag: subtags of one to
/// eight ASCII letters and digits, joined by hyphens. A POSIX locale, such
/// as `en_US.UTF-8`, isn't.
fn is_language_tag(tag: &str) -> bool {
    tag.split('-').all(|subtag| (1..=8).contains(&subtag.len()) && subtag.bytes().all(|b| b.is_ascii_alphanumeric()))
}

/// `mln_runtime_create_map()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_runtime_create_map(
    runtime: mln_runtime,
    options: *const mln_map_create_options,
    out_map: *mut mln_map,
    completion: *const mln_completion,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        // SAFETY: the caller's contract.
        let options = unsafe { map_options(options) }?;
        // SAFETY: the caller's contract.
        let out_map = unsafe { handles::out_handle(out_map, "out_map") }?;
        let runtime = runtime::resolve(runtime)?;
        // SAFETY: the caller's contract.
        let pending = unsafe { PendingCompletion::new(completion) }?;
        let reply = completion::reply(Some(pending), |result: Result<Applied, mln_style::error::Error>| {
            let generations = match &result {
                Ok(applied) => {
                    Generations { snapshot: applied.generation, render_update: applied.render_update_generation }
                }
                Err(_) => Generations::default(),
            };
            (result.map(drop).map_err(Error::from), generations)
        });
        runtime.runtime.create_map_with(options, reply, |map| {
            let id = map.id();
            let handle = MAPS.insert(Arc::new(MapObject {
                map,
                handles: Arc::clone(&runtime.maps),
                keep_alive: Arc::clone(&runtime.keep_alive),
                wakes: Mutex::new(None),
            }))?;
            // Publish the handle before creation posts so creation events and
            // the completion callback both see it.
            runtime.maps.lock().insert(id, handle);
            *out_map = handle;
            Ok::<_, Error>(())
        })?;
        Ok(())
    })
}

/// `mln_map_release()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_map_release(
    map: mln_map,
    completion: *const mln_completion,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        // SAFETY: the caller's contract.
        let pending = unsafe { PendingCompletion::new(completion) }?;
        let object = resolve(map)?;
        let id = object.map.id();
        let handles = Arc::clone(&object.handles);
        let keep_alive = Arc::clone(&object.keep_alive);
        let retiring_id = Arc::new(Mutex::new(None));
        let retiring_cb = Arc::clone(&retiring_id);
        let reply = ::mln_runtime::Reply::callback(move |result| {
            let target_id = retiring_cb.lock().take();
            if let Some(target_id) = target_id {
                crate::render_session::clear_retiring(map, target_id);
            }
            handles.lock().remove(&id);
            drop(keep_alive);
            pending.accept().complete(result.map_err(Error::from), Generations::default());
        });
        object.map.release_with(
            |target_id| {
                if let Some(target_id) = target_id {
                    *retiring_id.lock() = Some(target_id);
                    crate::render_session::mark_retiring(map, target_id);
                } else if let Some(wakes) = object.wakes.lock().as_ref() {
                    crate::render_session::mark_retiring_if_servicing(map, wakes.id);
                }
                let _ = MAPS.remove(map);
            },
            reply,
        )?;
        Ok(())
    })
}

/// Releases `map` whatever its state, without waiting, as
/// `mln_handle_dispose()` does. A map that was released or disposed already
/// leaves nothing to do. With `keep_graphics`, any attached target keeps its
/// graphics objects until process exit, for host GC finalizers.
pub(crate) fn dispose(map: mln_map, keep_graphics: bool) -> Result<(), Error> {
    let Some(object) = MAPS.retire(map)? else { return Ok(()) };
    let id = object.map.id();
    let handles = Arc::clone(&object.handles);
    let keep_alive = Arc::clone(&object.keep_alive);
    let retiring_id = Arc::new(Mutex::new(None));
    let retiring_cb = Arc::clone(&retiring_id);
    let reply = ::mln_runtime::Reply::callback(move |_| {
        let target_id = retiring_cb.lock().take();
        if let Some(target_id) = target_id {
            crate::render_session::clear_retiring(map, target_id);
        }
        handles.lock().remove(&id);
        drop(keep_alive);
    });
    object.map.dispose_with(
        keep_graphics,
        |target_id| {
            let previous = object.wakes.lock().take();
            if let Some(target_id) = target_id {
                *retiring_id.lock() = Some(target_id);
                crate::render_session::mark_retiring(map, target_id);
            } else if let Some(wakes) = previous {
                crate::render_session::mark_retiring_if_servicing(map, wakes.id);
            }
            let _ = MAPS.remove(map);
        },
        reply,
    )?;
    Ok(())
}

fn from_snapshot(snapshot: &MapSnapshot, event_mask: mln_runtime_event_flags) -> mln_map_snapshot {
    let tile = &snapshot.tile;
    let camera_settings = &snapshot.camera_settings;
    let area = camera_settings.bounds.unwrap_or_else(LatLngBounds::world);
    let [x, y, z] = snapshot.free_camera.position.to_array();
    let [qx, qy, qz, qw] = snapshot.free_camera.orientation.to_array();
    mln_map_snapshot {
        size: size_of::<mln_map_snapshot>() as u32,
        generation: snapshot.generation,
        fully_loaded: snapshot.fully_loaded,
        gesture_in_progress: snapshot.gesture_in_progress,
        transition_in_progress: snapshot.transition_in_progress,
        event_mask,
        latest_render_update_generation: snapshot.update_generation,
        tile: mln_map_tile_settings {
            prefetch_zoom_delta: u32::from(tile.prefetch_zoom_delta),
            lod_zoom_tolerance: tile.lod_zoom_tolerance,
            lod_zoom_shift: tile.lod_zoom_shift,
        },
        camera_settings: mln_camera_settings {
            bounds: mln_lat_lng_bounds {
                southwest: geo::from_lat_lng(area.southwest()),
                northeast: geo::from_lat_lng(area.northeast()),
            },
            unbounded: camera_settings.bounds.is_none(),
            constrain_mode: camera::from_constrain_mode(camera_settings.constrain_mode),
            min_zoom: camera_settings.min_zoom,
            max_zoom: camera_settings.max_zoom,
            min_pitch: camera_settings.min_pitch,
            max_pitch: camera::from_pitch_limit(camera_settings.max_pitch),
            bearing: camera::from_bearing_limit(camera_settings.bearing),
            globe_pan_mode: camera::from_globe_pan_mode(camera_settings.globe_pan_mode),
            elasticity: camera::from_camera_elasticity(camera_settings.elasticity),
            detents: camera::from_camera_detents(camera_settings.detents),
            notches: camera::from_camera_notches(&camera_settings.notches),
            momentum: camera::from_camera_momentum(&camera_settings.momentum),
        },
        free_camera: mln_free_camera {
            position: mln_vec3 { x, y, z },
            orientation: mln_quaternion { x: qx, y: qy, z: qz, w: qw },
        },
        view: view::from_map_view(&snapshot.view),
        globe_rendering: snapshot.globe_rendering,
        transitions: mln_map_transition_settings {
            easing: {
                let [x1, y1, x2, y2] =
                    snapshot.host_transition.easing.map_or(DEFAULT_STYLE_TRANSITION_EASE, Into::into);
                mln_unit_bezier { x1, y1, x2, y2 }
            },
            enable_placement_transitions: snapshot.host_transition.placement_transitions,
        },
        north_direction: view::from_north_direction(snapshot.north_direction),
        clear_color: {
            let [r, g, b, a] = snapshot.clear_color.to_srgb();
            mln_color { r, g, b, a }
        },
        antialiasing_sample_count: snapshot.antialiasing_sample_count,
    }
}

/// `mln_map_get_snapshot()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_map_get_snapshot(
    map: mln_map,
    out_snapshot: *mut mln_map_snapshot,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, non_null(out_snapshot), {
        let object = resolve(map)?;
        let (snapshot, event_mask) = object.map.snapshot_and_event_mask()?;
        let snapshot = from_snapshot(&snapshot, event_mask.bits());
        // SAFETY: the caller's contract.
        unsafe { abi::write_sized(out_snapshot, &snapshot) }
    })
}

/// `mln_map_resize()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_map_resize(
    map: mln_map,
    extent: mln_logical_extent,
    completion: *const mln_completion,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        let object = resolve(map)?;
        let logical = ::mln_runtime::LogicalExtent::new(Size::new(extent.width, extent.height), extent.scale_factor);
        // SAFETY: the caller's contract.
        let pending = unsafe { PendingCompletion::optional(completion) }?;
        object.map.resize(logical, object.command_reply(pending))?;
        Ok(())
    })
}

/// `mln_map_request_repaint()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_map_request_repaint(
    map: mln_map,
    completion: *const mln_completion,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        // SAFETY: the caller's contract.
        unsafe { command(map, completion, ::mln_runtime::Map::request_repaint) }
    })
}

/// `mln_map_begin_command_group()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_map_begin_command_group(
    map: mln_map,
    completion: *const mln_completion,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        // SAFETY: the caller's contract.
        unsafe { command(map, completion, ::mln_runtime::Map::begin_command_group) }
    })
}

/// `mln_map_end_command_group()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_map_end_command_group(
    map: mln_map,
    completion: *const mln_completion,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        // SAFETY: the caller's contract.
        unsafe { command(map, completion, ::mln_runtime::Map::end_command_group) }
    })
}

/// The settings that a caller's map options change.
///
/// # Safety
///
/// `options` is null or points to a readable struct of the size it declares,
/// whose members that `fields` marks are initialized.
unsafe fn map_settings(options: *const mln_map_options) -> Result<MapSettings, Error> {
    // SAFETY: the caller's contract.
    let raw = unsafe { abi::read_sized_uninit(options) }?;
    let options = raw.as_ptr();
    // SAFETY: `size` and `fields` are initialized in every caller's struct,
    // and each member below is read only when its bit marks it initialized.
    unsafe {
        let fields =
            abi::Fields::new((&raw const (*options).fields).read(), KNOWN_MAP_OPTION_FIELDS, "mln_map_options.fields")?;
        let event_mask = fields
            .read(MLN_MAP_OPTION_EVENT_MASK, &raw const (*options).event_mask)
            .map(|mask| {
                EventMask::from_bits(mask).ok_or_else(|| Error::invalid_argument("event mask contains unknown bits"))
            })
            .transpose()?;
        let transition_easing = fields
            .read(MLN_MAP_OPTION_TRANSITION_EASING, &raw const (*options).transition_easing)
            .map(|easing| abi::unit_bezier(easing, "transition_easing"))
            .transpose()?;
        let clear_color = fields
            .read(MLN_MAP_OPTION_CLEAR_COLOR, &raw const (*options).clear_color)
            .map(|color| abi::color(color, "clear_color"))
            .transpose()?;
        let antialiasing_sample_count =
            fields.read(MLN_MAP_OPTION_ANTIALIASING_SAMPLE_COUNT, &raw const (*options).antialiasing_sample_count);
        Ok(MapSettings {
            map: ::mln_engine::map::MapSettings {
                viewport: camera::viewport_options(fields, options)?,
                tiles: camera::tile_options(fields, options)?,
                camera: camera::camera_settings_options(fields, options)?,
                transition_easing,
                placement_transitions: fields.read(
                    MLN_MAP_OPTION_ENABLE_PLACEMENT_TRANSITIONS,
                    &raw const (*options).enable_placement_transitions,
                ),
                clear_color,
                antialiasing_sample_count,
            },
            event_mask,
        })
    }
}

/// `mln_map_set_options()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_map_set_options(
    map: mln_map,
    options: *const mln_map_options,
    completion: *const mln_completion,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        // SAFETY: the caller's contract.
        let settings = unsafe { map_settings(options) }?;
        // SAFETY: the caller's contract.
        unsafe { command(map, completion, |map, reply| map.set_settings(&settings, reply)) }
    })
}

/// A caller's JSON document, as `mln_json_document` gives it.
pub(crate) enum JsonDocument {
    /// A URL that holds at least one byte.
    Url(String),
    /// The caller's view of JSON text of at least one byte, which the caller
    /// of [`json_document`] decodes as its function's header says.
    Text(mln_buffer_view),
    /// The caller's view of `mln_wire`-encoded JSON bytes of at least one byte.
    Wire(mln_buffer_view),
}

/// The document at `document`, which `name` names.
///
/// # Safety
///
/// `document` is null or points to a readable struct of the size it
/// declares, whose views are valid for [`buffer::text`].
pub(crate) unsafe fn json_document(document: *const mln_json_document, name: &str) -> Result<JsonDocument, Error> {
    if document.is_null() {
        return Err(Error::invalid_argument(format!("{name} must not be null")));
    }
    // SAFETY: the caller's contract.
    let document = unsafe { abi::read_sized(document) }?;
    // SAFETY: each arm reads the member that `kind` names.
    match document.kind {
        MLN_JSON_DOCUMENT_KIND_URL => {
            let view = unsafe { document.data.url };
            if view.size == 0 {
                return Err(Error::invalid_argument(format!("{name} URL must not be empty")));
            }
            unsafe { buffer::text(view, name) }.map(|url| JsonDocument::Url(url.to_owned()))
        }
        MLN_JSON_DOCUMENT_KIND_TEXT => {
            let view = unsafe { document.data.text };
            if view.size == 0 {
                return Err(Error::invalid_argument(format!("{name} text must not be empty")));
            }
            Ok(JsonDocument::Text(view))
        }
        MLN_JSON_DOCUMENT_KIND_WIRE => {
            let view = unsafe { document.data.wire };
            if view.size == 0 {
                return Err(Error::invalid_argument(format!("{name} wire bytes must not be empty")));
            }
            Ok(JsonDocument::Wire(view))
        }
        _ => Err(Error::invalid_argument(format!("{name} kind is invalid"))),
    }
}

/// `mln_map_set_style()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_map_set_style(
    map: mln_map,
    style: *const mln_json_document,
    completion: *const mln_completion,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        // SAFETY: the caller's contract.
        match unsafe { json_document(style, "style") }? {
            // SAFETY: the caller's contract.
            JsonDocument::Url(url) => unsafe { command(map, completion, |map, reply| map.set_style_url(url, reply)) },
            JsonDocument::Text(text) => {
                // SAFETY: the caller's contract, for the view and the completion.
                unsafe {
                    let json = buffer::text(text, "style")?;
                    command(map, completion, |map, reply| map.set_style_json(json, reply))
                }
            }
            JsonDocument::Wire(wire) => {
                // SAFETY: the caller's contract, for the view and the completion.
                let bytes = unsafe { buffer::bytes(wire, "style") }?.to_vec();
                // SAFETY: the caller's contract.
                unsafe {
                    command(map, completion, |map, reply| {
                        map.set_style_json(mln_wire::json::JsonInput::Wire(bytes), reply)
                    })
                }
            }
        }
    })
}

/// `mln_map_get_loaded_style_json()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_map_get_loaded_style_json(
    map: mln_map,
    completion: *const mln_completion,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        // SAFETY: the caller's contract.
        unsafe { query(map, completion, ::mln_runtime::Map::loaded_style_json, |json| LentText::new(&json)) }
    })
}

/// `mln_map_get_style_url()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_map_get_style_url(
    map: mln_map,
    completion: *const mln_completion,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        // SAFETY: the caller's contract.
        unsafe {
            query(map, completion, ::mln_runtime::Map::style_url, |url| {
                LentText::new(url.as_deref().unwrap_or_default())
            })
        }
    })
}

/// `mln_map_request_still_image()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_map_request_still_image(
    map: mln_map,
    completion: *const mln_completion,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        // SAFETY: the caller's contract.
        unsafe { query(map, completion, ::mln_runtime::Map::request_still_image, |()| ()) }
    })
}

// MARK: - Feature state

/// The text of a caller's view, which may be empty but never null with a
/// size.
///
/// # Safety
///
/// As for [`buffer::text`].
unsafe fn selector_text(view: mln_buffer_view, name: &str) -> Result<String, Error> {
    if view.data.is_null() && view.size != 0 {
        return Err(Error::invalid_argument(format!("{name} must not be null")));
    }
    // SAFETY: the caller's contract.
    unsafe { buffer::text(view, name) }.map(str::to_owned)
}

/// The runtime layer's selector for a caller's `mln_feature_state_selector`.
///
/// # Safety
///
/// `selector` is null or points to a readable selector of the size it
/// declares, whose views are valid.
unsafe fn selector(selector: *const mln_feature_state_selector) -> Result<FeatureStateSelector, Error> {
    if selector.is_null() {
        return Err(Error::invalid_argument("feature state selector must not be null"));
    }
    // SAFETY: the caller's contract.
    let selector = unsafe { abi::read_sized(selector) }?;
    if selector.fields & !KNOWN_FEATURE_STATE_SELECTOR_FIELDS != 0 {
        return Err(Error::invalid_argument("feature state selector has unknown fields"));
    }
    // SAFETY: the caller's contract, for each view.
    let (source_id, source_layer_id, state_key) = unsafe {
        (
            selector_text(selector.source_id, "feature state source_id")?,
            selector_text(selector.source_layer_id, "feature state source_layer_id")?,
            selector_text(selector.state_key, "feature state state_key")?,
        )
    };
    let feature_id = if selector.fields & MLN_FEATURE_STATE_SELECTOR_FEATURE_ID == 0 {
        None
    } else {
        let id = selector.feature_id;
        // SAFETY: each arm reads the member that `type_` names.
        Some(unsafe {
            match id.type_ {
                MLN_FEATURE_ID_TYPE_STRING => {
                    Identifier::String(selector_text(id.data.string_value, "feature_id string_value")?)
                }
                MLN_FEATURE_ID_TYPE_UINT => Identifier::Uint(id.data.uint_value),
                MLN_FEATURE_ID_TYPE_INT => Identifier::Int(id.data.int_value),
                MLN_FEATURE_ID_TYPE_DOUBLE => Identifier::Double(id.data.double_value),
                _ => return Err(Error::invalid_argument("feature_id has an unknown type")),
            }
        })
    };
    Ok(FeatureStateSelector {
        source_id,
        source_layer_id: Some(source_layer_id).filter(|id| !id.is_empty()),
        feature_id,
        state_key: Some(state_key).filter(|key| !key.is_empty()),
    })
}

/// The state that the JSON object `input` holds, parsed on the parse thread.
fn feature_state(input: mln_wire::json::JsonInput) -> Result<FeatureState, Error> {
    parse_thread::run(move || match buffer::parse_json(input, "feature state") {
        Ok(mln_wire::json::Value::Object(members)) => {
            Ok(members.into_iter().map(|(key, member)| (key, mln_style::conversion::json_to_value(&member))).collect())
        }
        Ok(_) => Err(Error::invalid_argument("feature state must be a JSON object")),
        Err(error) => Err(error),
    })?
}

/// `mln_map_set_feature_state()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_map_set_feature_state(
    map: mln_map,
    selector: *const mln_feature_state_selector,
    state: *const mln_json_value,
    completion: *const mln_completion,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        // SAFETY: the caller's contract.
        let selector = unsafe { self::selector(selector) }?;
        // SAFETY: the caller's contract.
        let state = feature_state(unsafe { buffer::json_value(state, "feature state") }?)?;
        // SAFETY: the caller's contract.
        unsafe { command(map, completion, |map, reply| map.set_feature_state(&selector, state, reply)) }
    })
}

/// `mln_map_get_feature_state()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_map_get_feature_state(
    map: mln_map,
    selector: *const mln_feature_state_selector,
    completion: *const mln_completion,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        // SAFETY: the caller's contract.
        let selector = unsafe { self::selector(selector) }?;
        // SAFETY: the caller's contract.
        unsafe {
            query(
                map,
                completion,
                |map, reply| map.feature_state(&selector, reply),
                |state| {
                    let json = mln_style::conversion::value_to_json(&Value::Object(state));
                    LentText::new(&json.to_string())
                },
            )
        }
    })
}

/// `mln_map_remove_feature_state()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_map_remove_feature_state(
    map: mln_map,
    selector: *const mln_feature_state_selector,
    completion: *const mln_completion,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        // SAFETY: the caller's contract.
        let selector = unsafe { self::selector(selector) }?;
        // SAFETY: the caller's contract.
        unsafe { command(map, completion, |map, reply| map.remove_feature_state(&selector, reply)) }
    })
}

/// `mln_map_invalidate_expression_functions()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_map_invalidate_expression_functions(
    map: mln_map,
    function_names: *const mln_buffer_view,
    function_count: usize,
    completion: *const mln_completion,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        let names = if function_count == 0 {
            Vec::new()
        } else if function_names.is_null() {
            return Err(Error::invalid_argument("function_names must not be null when function_count is nonzero"));
        } else {
            // SAFETY: non-null with `function_count > 0`, and caller's contract.
            let views = unsafe { core::slice::from_raw_parts(function_names, function_count) };
            let mut names = Vec::with_capacity(views.len());
            for view in views {
                // SAFETY: caller's contract.
                let name = unsafe { buffer::text(*view, "function_names") }?;
                if name.is_empty() {
                    return Err(Error::invalid_argument("function_names must not contain an empty name"));
                }
                names.push(name.to_owned());
            }
            names
        };
        // SAFETY: the caller's contract.
        unsafe { command(map, completion, move |map, reply| map.invalidate_expression_functions(names, reply)) }
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use mln_engine::camera::PaddingKeep;
    use mln_engine::geo::EdgeInsets;

    use super::*;
    use crate::generated::types::{
        MLN_CAMERA_PROJECTION_KIND_OBLIQUE, MLN_MAP_OPTION_CAMERA_PROJECTION, MLN_MAP_OPTION_DETENTS,
        MLN_MAP_OPTION_MOMENTUM, MLN_MAP_OPTION_NORTH_ORIENTATION, MLN_MAP_OPTION_NOTCHES, MLN_MAP_OPTION_PADDING,
        MLN_MAP_OPTION_PADDING_KEEP, MLN_MAP_OPTION_PREFETCH_ZOOM_DELTA, MLN_MOMENTUM_MODEL_FRICTION,
        MLN_MOMENTUM_MODEL_NONE, MLN_PADDING_KEEP_PICTURE, MLN_STATUS_INVALID_ARGUMENT, MLN_STATUS_OK,
        mln_camera_projection, mln_camera_projection_data, mln_edge_insets, mln_json_document_data,
        mln_momentum_friction, mln_oblique_projection, mln_screen_point,
    };
    use crate::runtime::tests::Waiter;

    const NO_DIAGNOSTIC: *mut mln_diagnostic = core::ptr::null_mut();

    pub(crate) fn options(scale_factor: f64) -> mln_map_create_options {
        // SAFETY: zeros are valid options, which the fields below complete.
        let mut options: mln_map_create_options = unsafe { core::mem::zeroed() };
        options.size = size_of::<mln_map_create_options>() as u32;
        options.initial_extent = mln_logical_extent { width: 64, height: 32, scale_factor };
        options
    }

    pub(crate) fn create_map(runtime: mln_runtime, options: &mln_map_create_options) -> mln_map {
        let waiter = Waiter::new();
        let mut map = 0;
        // SAFETY: local arguments.
        let status = unsafe {
            mln_runtime_create_map(runtime, options, &raw mut map, &raw const waiter.descriptor, NO_DIAGNOSTIC)
        };
        assert_eq!(status, MLN_STATUS_OK);
        assert_eq!(waiter.status(), MLN_STATUS_OK);
        map
    }

    pub(crate) fn release_map(map: mln_map) {
        let waiter = Waiter::new();
        // SAFETY: a local completion.
        assert_eq!(unsafe { mln_map_release(map, &raw const waiter.descriptor, NO_DIAGNOSTIC) }, MLN_STATUS_OK);
        assert_eq!(waiter.status(), MLN_STATUS_OK);
    }

    pub(crate) fn view(text: &str) -> mln_buffer_view {
        mln_buffer_view { data: text.as_ptr().cast(), size: text.len() }
    }

    /// A style document of `json`, for `mln_map_set_style()`.
    pub(crate) fn style_text(json: &str) -> mln_json_document {
        mln_json_document {
            size: size_of::<mln_json_document>() as u32,
            kind: MLN_JSON_DOCUMENT_KIND_TEXT,
            data: mln_json_document_data { text: view(json) },
        }
    }

    /// Each terrain option is read only with its bit, and otherwise takes
    /// the map's default.
    #[test]
    fn terrain_options_take_the_defaults_without_their_bits() {
        let read = |options: mln_map_create_options| {
            // SAFETY: local options without views.
            let options = unsafe { map_options(&raw const options) }.unwrap();
            options.map.terrain
        };
        let garbage = mln_map_create_options { terrain_skirt_length: 9, terrain_drape_memory_limit: 1, ..options(1.0) };
        assert_eq!(read(garbage), TerrainOptions::default());
        let set = mln_map_create_options {
            fields: MLN_MAP_CREATE_OPTION_TERRAIN_SKIRT_LENGTH | MLN_MAP_CREATE_OPTION_TERRAIN_DRAPE_MEMORY_LIMIT,
            terrain_skirt_length: MLN_TERRAIN_SKIRT_LENGTH_NONE,
            terrain_drape_memory_limit: 1 << 20,
            ..options(1.0)
        };
        let expected = TerrainOptions { skirt_length: TerrainSkirtLength::None, drape_memory_limit: Some(1 << 20) };
        assert_eq!(read(set), expected);
    }

    /// The text language is a BCP 47 tag, or none when it's empty.
    #[test]
    fn the_text_language_is_a_language_tag() {
        let read = |language: &str| {
            let options = mln_map_create_options { text_language: view(language), ..options(1.0) };
            // SAFETY: `language` outlives the call.
            unsafe { map_options(&raw const options) }.map(|options| options.map.text_language)
        };
        for (language, expected) in
            [("", Some(None)), ("sr", Some(Some("sr"))), ("zh-Hant-TW", Some(Some("zh-Hant-TW")))]
        {
            assert_eq!(read(language).ok(), expected.map(|tag| tag.map(str::to_owned)), "{language:?}");
        }
        for language in ["en_US.UTF-8", "sr-", "-sr", "sr Latn", "toolongsubtag"] {
            let error = read(language).expect_err(language);
            assert_eq!(error.status(), MLN_STATUS_INVALID_ARGUMENT, "{language:?}");
        }
    }

    /// System fonts and local ideographs are on unless their bit is set
    /// with the setting off.
    #[test]
    fn font_settings_are_on_unless_the_options_turn_them_off() {
        type Setting = (u32, fn(&mut mln_map_create_options), fn(&MapOptions) -> bool);
        let settings: [Setting; 2] = [
            (
                MLN_MAP_CREATE_OPTION_SYSTEM_FONTS_ENABLED,
                |options| options.system_fonts_enabled = true,
                |options| options.map.system_fonts,
            ),
            (
                MLN_MAP_CREATE_OPTION_LOCAL_IDEOGRAPHS_ENABLED,
                |options| options.local_ideographs_enabled = true,
                |options| options.map.local_ideographs,
            ),
        ];
        let read = |options: mln_map_create_options, setting: fn(&MapOptions) -> bool| {
            // SAFETY: local options without views.
            let options = unsafe { map_options(&raw const options) }.unwrap();
            setting(&options)
        };
        for (bit, enable, setting) in settings {
            assert!(read(options(1.0), setting), "{bit:#x}");
            let mut off = mln_map_create_options { fields: bit, ..options(1.0) };
            assert!(!read(off, setting), "{bit:#x}");
            enable(&mut off);
            assert!(read(off, setting), "{bit:#x}");
        }
    }

    fn settings_options(fields: u32) -> mln_map_options {
        // SAFETY: zeros are valid map options.
        mln_map_options { size: size_of::<mln_map_options>() as u32, fields, ..unsafe { core::mem::zeroed() } }
    }

    #[test]
    fn map_options_check_only_the_settings_they_set() {
        let mut unread = settings_options(0);
        unread.event_mask = u64::MAX;
        unread.notches.zoom.notch_count = usize::MAX;
        unread.detents.pitch.width = -1.0;
        unread.detents.pitch.strength = 1.0;
        unread.detents.bearing.snap_tolerance = -1.0;
        unread.momentum.pan.model = 99;
        unread.transition_easing.x1 = 2.0;
        unread.clear_color = mln_color { r: f32::NAN, g: 2.0, b: -1.0, a: 2.0 };
        unread.padding.top = -1.0;
        unread.padding_keep = 99;
        unread.camera_projection = mln_camera_projection {
            kind: MLN_CAMERA_PROJECTION_KIND_OBLIQUE,
            data: mln_camera_projection_data {
                oblique: mln_oblique_projection { height_offset: mln_screen_point { x: f64::NAN, y: 0.0 } },
            },
        };
        // SAFETY: a local struct whose members are all initialized.
        assert_eq!(unsafe { map_settings(&raw const unread) }.unwrap(), MapSettings::default());

        let cases: [(_, fn(&mut mln_map_options), _); 15] = [
            (MLN_MAP_OPTION_PADDING, |o| o.padding.left = f64::NAN, "padding values must be finite"),
            (MLN_MAP_OPTION_PADDING_KEEP, |o| o.padding_keep = 9, "padding_keep is invalid"),
            (MLN_MAP_OPTION_NOTCHES, |o| o.notches.zoom.notch_count = usize::MAX, "too many notches"),
            (MLN_MAP_OPTION_NOTCHES, |o| o.notches.bearing.notch_count = 1, "positive spacing"),
            (
                MLN_MAP_OPTION_DETENTS,
                |o| {
                    o.detents.pitch.spacing = 90.0;
                    o.detents.pitch.width = 10.0;
                    o.detents.pitch.strength = 1.1;
                },
                "strength",
            ),
            (MLN_MAP_OPTION_MOMENTUM, |o| o.momentum.pan.model = 99, "invalid model"),
            (
                MLN_MAP_OPTION_MOMENTUM,
                |o| {
                    o.momentum.pan.model = MLN_MOMENTUM_MODEL_FRICTION;
                    o.momentum.pan.data.friction = mln_momentum_friction { half_life_ms: -1.0, stop_speed: 10.0 };
                    o.momentum.pan.max_speed = 1000.0;
                    o.momentum.pan.max_distance = f64::INFINITY;
                },
                "half_life_ms",
            ),
            (
                MLN_MAP_OPTION_DETENTS,
                |o| {
                    o.detents.bearing.spacing = 360.0;
                    o.detents.bearing.snap_tolerance = -1.0;
                },
                "snap tolerance",
            ),
            (MLN_MAP_OPTION_EVENT_MASK, |o| o.event_mask = 1 << 31, "event mask contains unknown bits"),
            (MLN_MAP_OPTION_TRANSITION_EASING, |o| o.transition_easing.x2 = 1.5, "transition_easing"),
            (MLN_MAP_OPTION_CLEAR_COLOR, |o| o.clear_color.a = 1.5, "clear_color"),
            (
                MLN_MAP_OPTION_CAMERA_PROJECTION,
                |o| {
                    o.camera_projection = mln_camera_projection {
                        kind: MLN_CAMERA_PROJECTION_KIND_OBLIQUE,
                        data: mln_camera_projection_data {
                            oblique: mln_oblique_projection { height_offset: mln_screen_point { x: f64::NAN, y: 0.0 } },
                        },
                    };
                },
                "height_offset must be finite",
            ),
            (MLN_MAP_OPTION_PREFETCH_ZOOM_DELTA, |o| o.prefetch_zoom_delta = 256, "at most 255"),
            (MLN_MAP_OPTION_NORTH_ORIENTATION, |o| o.north_orientation = 9, "is invalid"),
            (1 << 31, |_| {}, "unknown bits"),
        ];
        for (fields, edit, expected) in cases {
            let mut options = settings_options(fields);
            edit(&mut options);
            // SAFETY: a local struct whose members are all initialized.
            let message = unsafe { map_settings(&raw const options) }.unwrap_err().message().to_owned();
            assert!(message.contains(expected), "{message}");
        }

        let mut transitions =
            settings_options(MLN_MAP_OPTION_TRANSITION_EASING | MLN_MAP_OPTION_ENABLE_PLACEMENT_TRANSITIONS);
        transitions.transition_easing = mln_unit_bezier { x1: 0.0, y1: 0.0, x2: 0.25, y2: 1.0 };
        // SAFETY: a local struct whose members are all initialized.
        let settings = unsafe { map_settings(&raw const transitions) }.unwrap();
        assert_eq!(settings.map.transition_easing.map(<[f64; 4]>::from), Some([0.0, 0.0, 0.25, 1.0]));
        assert_eq!(settings.map.placement_transitions, Some(false));

        let mut padding = settings_options(MLN_MAP_OPTION_PADDING | MLN_MAP_OPTION_PADDING_KEEP);
        padding.padding = mln_edge_insets { top: 0.0, left: 0.0, bottom: 300.0, right: 0.0 };
        padding.padding_keep = MLN_PADDING_KEEP_PICTURE;
        // SAFETY: a local struct whose members are all initialized.
        let viewport = unsafe { map_settings(&raw const padding) }.unwrap().map.viewport;
        assert_eq!(viewport.padding, Some(EdgeInsets::new(0.0, 0.0, 300.0, 0.0)));
        assert_eq!(viewport.padding_keep, PaddingKeep::Picture);

        let mut clear = settings_options(MLN_MAP_OPTION_CLEAR_COLOR);
        clear.clear_color = mln_color { r: 0.25, g: 0.5, b: 0.75, a: 1.0 };
        // SAFETY: a local struct whose members are all initialized.
        let settings = unsafe { map_settings(&raw const clear) }.unwrap();
        assert_eq!(settings.map.clear_color, Some(mln_style::color::Color::rgba(0.25, 0.5, 0.75, 1.0)));

        let mut msaa = settings_options(MLN_MAP_OPTION_ANTIALIASING_SAMPLE_COUNT);
        msaa.antialiasing_sample_count = 4;
        // SAFETY: a local struct whose members are all initialized.
        let settings = unsafe { map_settings(&raw const msaa) }.unwrap();
        assert_eq!(settings.map.antialiasing_sample_count, Some(4));
    }

    #[test]
    fn antialiasing_sample_count_create_option_defaults_to_one_and_clamps_zero() {
        let read = |options: mln_map_create_options| {
            // SAFETY: local options without views.
            unsafe { map_options(&raw const options) }.unwrap().map.antialiasing_sample_count
        };
        let unset = mln_map_create_options { antialiasing_sample_count: 8, ..options(1.0) };
        assert_eq!(read(unset), 1);
        let zero = mln_map_create_options {
            fields: MLN_MAP_CREATE_OPTION_ANTIALIASING_SAMPLE_COUNT,
            antialiasing_sample_count: 0,
            ..options(1.0)
        };
        assert_eq!(read(zero), 1);
        let four = mln_map_create_options {
            fields: MLN_MAP_CREATE_OPTION_ANTIALIASING_SAMPLE_COUNT,
            antialiasing_sample_count: 4,
            ..options(1.0)
        };
        assert_eq!(read(four), 4);
    }

    /// `MLN_MOMENTUM_MODEL_NONE` ignores `data`, `min_speed`, `max_speed`, and
    /// `max_distance`, even when the caller leaves them uninitialized.
    #[test]
    fn disabled_axis_momentum_does_not_read_inactive_fields() {
        let mut raw = core::mem::MaybeUninit::<mln_map_options>::uninit();
        let ptr = raw.as_mut_ptr();
        // SAFETY: leave `data`, `min_speed`, `max_speed`, and `max_distance`
        // uninitialized so any whole-struct read is caught under Miri.
        unsafe {
            (&raw mut (*ptr).size).write(size_of::<mln_map_options>() as u32);
            (&raw mut (*ptr).fields).write(MLN_MAP_OPTION_MOMENTUM);
            (&raw mut (*ptr).momentum.pan.model).write(MLN_MOMENTUM_MODEL_NONE);
            (&raw mut (*ptr).momentum.zoom.model).write(MLN_MOMENTUM_MODEL_NONE);
            (&raw mut (*ptr).momentum.bearing.model).write(MLN_MOMENTUM_MODEL_NONE);
            (&raw mut (*ptr).momentum.pitch.model).write(MLN_MOMENTUM_MODEL_NONE);
        }
        // SAFETY: `size`, `fields`, and the active momentum tags are initialized.
        let settings = unsafe { map_settings(ptr.cast_const()) }.unwrap();
        assert_eq!(settings.map.camera.momentum, Some(::mln_engine::camera::CameraMomentum::NONE));
    }

    #[test]
    fn omitted_map_create_options_are_never_materialized() {
        let mut raw = core::mem::MaybeUninit::<mln_map_create_options>::uninit();
        let ptr = raw.as_mut_ptr();
        // SAFETY: initialize only unmasked fields (`size`, `fields = 0`,
        // `initial_extent`, `map_mode`, `text_language`), filling all masked
        // fields (including `fallback_font_faces` and bool flags) with `0xFF`.
        unsafe {
            core::ptr::write_bytes(ptr, 0xFF, 1);
            core::ptr::addr_of_mut!((*ptr).size).write(size_of::<mln_map_create_options>() as u32);
            core::ptr::addr_of_mut!((*ptr).fields).write(0);
            core::ptr::addr_of_mut!((*ptr).initial_extent).write(mln_logical_extent {
                width: 64,
                height: 64,
                scale_factor: 1.0,
            });
            core::ptr::addr_of_mut!((*ptr).map_mode).write(MLN_MAP_MODE_CONTINUOUS);
            core::ptr::addr_of_mut!((*ptr).text_language).write(view(""));
            let parsed = map_options(raw.as_ptr()).unwrap();
            assert!(parsed.map.fallback_font_faces.is_none());
            assert!(parsed.map.system_fonts);
            assert!(parsed.map.local_ideographs);
            assert!(parsed.map.tile_cache_enabled);
            assert_eq!(parsed.map.antialiasing_sample_count, 1);
        }
    }

    #[test]
    fn malformed_wire_style_cancels_pending_url_load() {
        use core::ffi::c_void;

        use parking_lot::Mutex;

        use crate::generated::types::{
            MLN_STATUS_CANCELLED, MLN_STATUS_INVALID_ARGUMENT, mln_resource_provider, mln_resource_request,
            mln_resource_request_info,
        };
        use crate::resources::mln_runtime_set_resource_provider;
        use crate::runtime::tests::{create as create_runtime, release as release_runtime};

        unsafe extern "C" fn hold_request(
            user_data: *mut c_void,
            _request: *const mln_resource_request_info,
            handle: mln_resource_request,
        ) {
            // SAFETY: `user_data` points to `held` which outlives the runtime.
            unsafe { (&*user_data.cast::<Mutex<Vec<mln_resource_request>>>()).lock().push(handle) };
        }

        let held: Mutex<Vec<mln_resource_request>> = Mutex::new(Vec::new());
        let runtime = create_runtime();
        let provider = mln_resource_provider {
            size: size_of::<mln_resource_provider>() as u32,
            callback: Some(hold_request),
            user_data: (&raw const held).cast_mut().cast(),
            release_user_data: None,
            queue: handles::NULL,
            routes: core::ptr::null(),
            route_count: 0,
        };
        let installed = Waiter::new();
        // SAFETY: local provider and waiter.
        assert_eq!(
            unsafe {
                mln_runtime_set_resource_provider(
                    runtime,
                    &raw const provider,
                    &raw const installed.descriptor,
                    NO_DIAGNOSTIC,
                )
            },
            MLN_STATUS_OK
        );
        assert_eq!(installed.status(), MLN_STATUS_OK);

        let map = create_map(runtime, &options(1.0));

        // Start a URL load held open deterministically by our resource provider.
        let url_doc = mln_json_document {
            size: size_of::<mln_json_document>() as u32,
            kind: MLN_JSON_DOCUMENT_KIND_URL,
            data: mln_json_document_data { url: view("https://held.test/style.json") },
        };
        let url_waiter = Waiter::new();
        // SAFETY: local arguments.
        assert_eq!(
            unsafe { mln_map_set_style(map, &raw const url_doc, &raw const url_waiter.descriptor, NO_DIAGNOSTIC) },
            MLN_STATUS_OK
        );

        // Immediately replace it with malformed wire bytes; it must cancel the
        // earlier URL load rather than bypassing style-load replacement.
        let bad_wire = [0xFFu8];
        let wire_doc = mln_json_document {
            size: size_of::<mln_json_document>() as u32,
            kind: MLN_JSON_DOCUMENT_KIND_WIRE,
            data: mln_json_document_data {
                wire: mln_buffer_view { data: bad_wire.as_ptr().cast(), size: bad_wire.len() },
            },
        };
        let wire_waiter = Waiter::new();
        // SAFETY: local arguments.
        assert_eq!(
            unsafe { mln_map_set_style(map, &raw const wire_doc, &raw const wire_waiter.descriptor, NO_DIAGNOSTIC) },
            MLN_STATUS_OK
        );

        assert_eq!(url_waiter.status(), MLN_STATUS_CANCELLED);
        assert_eq!(wire_waiter.status(), MLN_STATUS_INVALID_ARGUMENT);

        release_map(map);
        let cleared = Waiter::new();
        // SAFETY: null provider clears registration before `held` drops.
        assert_eq!(
            unsafe {
                mln_runtime_set_resource_provider(
                    runtime,
                    core::ptr::null(),
                    &raw const cleared.descriptor,
                    NO_DIAGNOSTIC,
                )
            },
            MLN_STATUS_OK
        );
        assert_eq!(cleared.status(), MLN_STATUS_OK);
        for req in held.lock().drain(..) {
            crate::base::tests::dispose(req);
        }
        release_runtime(runtime);
    }
}
