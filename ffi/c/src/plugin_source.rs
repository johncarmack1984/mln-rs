//! C registration, callback delivery and owned tile request handles.

use core::ffi::c_void;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use mln_builtins::sources::custom::{self, Options, Response};
use mln_engine::source::{
    TileNecessity, TileReply, TileRequest, TileSelection, TileSourceOptions, TileSourceType, TileTimes,
};
use mln_engine::storage::chrono::Timestamp;
use mln_style::error::Error as StyleError;
use mln_style::layer::SourceKind;
use mln_style::range::Range;
use mln_style::tile_id::CanonicalTileID;
use mln_style::tileset::{RasterEncoding, Scheme};

use crate::abi::{Fields, read_sized};
use crate::buffer::{self, LentText};
use crate::callback::{Registration, UserData};
use crate::error::Error;
use crate::generated::abi::{
    KNOWN_PLUGIN_GEOMETRY_SOURCE_OPTION_FIELDS, KNOWN_PLUGIN_RASTER_DEM_SOURCE_OPTION_FIELDS,
    KNOWN_PLUGIN_SOURCE_TYPE_OPTION_FIELDS, KNOWN_PLUGIN_TILE_TIMES_FIELDS,
};
use crate::generated::types::{
    MLN_PLUGIN_GEOMETRY_SOURCE_OPTION_BUFFER, MLN_PLUGIN_GEOMETRY_SOURCE_OPTION_CLIP,
    MLN_PLUGIN_GEOMETRY_SOURCE_OPTION_TOLERANCE, MLN_PLUGIN_GEOMETRY_SOURCE_OPTION_WRAP,
    MLN_PLUGIN_RASTER_DEM_SOURCE_OPTION_ENCODING, MLN_PLUGIN_SOURCE_KIND_GEOMETRY, MLN_PLUGIN_SOURCE_KIND_RASTER,
    MLN_PLUGIN_SOURCE_KIND_RASTER_DEM, MLN_PLUGIN_SOURCE_TYPE_OPTION_ATTRIBUTION, MLN_PLUGIN_SOURCE_TYPE_OPTION_BOUNDS,
    MLN_PLUGIN_SOURCE_TYPE_OPTION_FETCHES_OPTIONAL, MLN_PLUGIN_SOURCE_TYPE_OPTION_MAX_ZOOM,
    MLN_PLUGIN_SOURCE_TYPE_OPTION_MIN_ZOOM, MLN_PLUGIN_SOURCE_TYPE_OPTION_SCHEME,
    MLN_PLUGIN_SOURCE_TYPE_OPTION_TILE_SIZE, MLN_PLUGIN_TILE_NECESSITY_OPTIONAL, MLN_PLUGIN_TILE_NECESSITY_REQUIRED,
    MLN_PLUGIN_TILE_RESPONSE_EMPTY, MLN_PLUGIN_TILE_RESPONSE_ENCODED_IMAGE, MLN_PLUGIN_TILE_RESPONSE_ERROR,
    MLN_PLUGIN_TILE_RESPONSE_GEOJSON, MLN_PLUGIN_TILE_RESPONSE_MISSING, MLN_PLUGIN_TILE_RESPONSE_MLT,
    MLN_PLUGIN_TILE_RESPONSE_MVT, MLN_PLUGIN_TILE_TIMES_EXPIRES, MLN_PLUGIN_TILE_TIMES_MODIFIED,
    MLN_SOURCE_TILE_SELECTION_KIND_ALL, MLN_SOURCE_TILE_SELECTION_KIND_REGION, MLN_SOURCE_TILE_SELECTION_KIND_TILE,
    MLN_STATUS_OK, MLN_STYLE_RASTER_DEM_ENCODING_MAPBOX, MLN_STYLE_RASTER_DEM_ENCODING_TERRARIUM,
    MLN_STYLE_TILE_SCHEME_TMS, MLN_STYLE_TILE_SCHEME_XYZ, mln_buffer_view, mln_canonical_tile_id, mln_completion,
    mln_diagnostic, mln_map, mln_plugin_source_handler, mln_plugin_source_kind, mln_plugin_source_type_options,
    mln_plugin_tile_cancel_info, mln_plugin_tile_fetch_info, mln_plugin_tile_necessity, mln_plugin_tile_response,
    mln_plugin_tile_times, mln_registry_builder, mln_source_tile_selection, mln_status, mln_tile_request,
};
use crate::handles::{HandleKind, HandleTable};
use crate::{geo, parse_thread, registry, style};

fn to_plugin_source_kind(kind: mln_plugin_source_kind) -> Result<SourceKind, Error> {
    match kind {
        MLN_PLUGIN_SOURCE_KIND_GEOMETRY => Ok(SourceKind::Geometry),
        MLN_PLUGIN_SOURCE_KIND_RASTER => Ok(SourceKind::Raster),
        MLN_PLUGIN_SOURCE_KIND_RASTER_DEM => Ok(SourceKind::RasterDem),
        other => Err(Error::invalid_argument(format!("unknown mln_plugin_source_kind {other}"))),
    }
}

type FetchTileCallback = unsafe extern "C" fn(*mut c_void, *const mln_plugin_tile_fetch_info, mln_tile_request);
type CancelTileCallback = unsafe extern "C" fn(*mut c_void, *const mln_plugin_tile_cancel_info);

struct SourceCallbacks {
    defaults: Options,
    registration: Registration,
    fetch_tile: FetchTileCallback,
    cancel_tile: Option<CancelTileCallback>,
}

fn to_c_tile_id(tile: CanonicalTileID) -> mln_canonical_tile_id {
    mln_canonical_tile_id { z: u32::from(tile.z), x: tile.x, y: tile.y }
}

fn necessity_to_c(necessity: TileNecessity) -> mln_plugin_tile_necessity {
    match necessity {
        TileNecessity::Required => MLN_PLUGIN_TILE_NECESSITY_REQUIRED,
        TileNecessity::Optional => MLN_PLUGIN_TILE_NECESSITY_OPTIONAL,
    }
}

struct Source {
    callbacks: Arc<SourceCallbacks>,
    id: LentText,
    json: LentText,
    kind: SourceKind,
    options: Options,
}

struct Request {
    source: Arc<Source>,
    tile: TileRequest,
}

static TILE_REQUESTS: HandleTable<Request> = HandleTable::new(HandleKind::TileRequest);

pub(crate) fn dispose_request(request: mln_tile_request) -> Result<(), Error> {
    TILE_REQUESTS.retire(request)?;
    Ok(())
}

/// Carries an `mln_tile_request` handle across a delivery queue; if dropped
/// before the queued callback runs (e.g., queue released), releases the handle
/// so the tile fails cleanly.
struct PendingTileHandle(mln_tile_request);

impl PendingTileHandle {
    fn hand_over(self) -> mln_tile_request {
        let handle = self.0;
        core::mem::forget(self);
        handle
    }
}

impl Drop for PendingTileHandle {
    fn drop(&mut self) {
        let _ = dispose_request(self.0);
    }
}

fn read_tile_times(times: mln_plugin_tile_times) -> Result<TileTimes, Error> {
    let fields = Fields::new(times.fields, KNOWN_PLUGIN_TILE_TIMES_FIELDS, "mln_plugin_tile_times.fields")?;
    Ok(TileTimes {
        modified: fields
            .get(MLN_PLUGIN_TILE_TIMES_MODIFIED, times.modified_unix_ms)
            .map(|ms| Timestamp::from_secs(ms / 1000)),
        expires: fields
            .get(MLN_PLUGIN_TILE_TIMES_EXPIRES, times.expires_unix_ms)
            .map(|ms| Timestamp::from_secs(ms / 1000)),
        usable_until: None,
    })
}

impl Source {
    fn fetch(self: &Arc<Self>, tile: TileRequest) {
        if tile.is_cancelled() {
            return;
        }
        let id = tile.id();
        let tile_id = tile.canonical();
        let projection_name = LentText::new(tile.world().name());
        let tile_bounds = tile.world().tile_matrix_set().tile_bounds(tile_id.z, tile_id.x, tile_id.y);
        let c_tile_id = to_c_tile_id(id);
        let c_necessity = necessity_to_c(tile.necessity());
        let mut cancel_arm = None;
        if self.callbacks.cancel_tile.is_some() {
            let cancel = Arc::clone(self);
            let delivered = Arc::new(AtomicBool::new(false));
            let delivered_in_release = Arc::clone(&delivered);
            tile.on_release(move || {
                if delivered_in_release.swap(true, Ordering::AcqRel) {
                    cancel.dispatch_cancel(id);
                }
            });
            // If `on_release` ran immediately, the tile was invalidated before
            // registration; suppress `fetch_tile` instead of cancelling before it.
            if delivered.load(Ordering::Acquire) {
                return;
            }
            cancel_arm = Some(delivered);
        }
        let Ok(handle) = TILE_REQUESTS.insert(Arc::new(Request { source: Arc::clone(self), tile })) else { return };
        let pending_handle = PendingTileHandle(handle);
        let source = Arc::clone(self);
        let c_tile_bounds = crate::generated::types::mln_crs_bounds {
            min: crate::generated::types::mln_crs_point { x: tile_bounds.min.x, y: tile_bounds.min.y },
            max: crate::generated::types::mln_crs_point { x: tile_bounds.max.x, y: tile_bounds.max.y },
        };
        let fetch_fn = self.callbacks.fetch_tile;
        let delivered = self.callbacks.registration.deliver(move |user_data: UserData| {
            let handle = pending_handle.hand_over();
            let info = mln_plugin_tile_fetch_info {
                size: size_of::<mln_plugin_tile_fetch_info>() as u32,
                source_id: source.id.view(),
                options_json: source.json.view(),
                tile_id: c_tile_id,
                necessity: c_necessity,
                projection_name: projection_name.view(),
                tile_bounds: c_tile_bounds,
            };
            // SAFETY: `info` and its borrowed views live across the call, and
            // ownership of `handle` transfers to the callback.
            unsafe { fetch_fn(user_data.get(), &raw const info, handle) };
        });
        if delivered
            && let Some(arm) = cancel_arm
            && arm.swap(true, Ordering::AcqRel)
        {
            self.dispatch_cancel(id);
        }
    }

    fn dispatch_cancel(self: &Arc<Self>, tile_id: CanonicalTileID) {
        let Some(cancel_fn) = self.callbacks.cancel_tile else {
            return;
        };
        let source = Arc::clone(self);
        let c_tile_id = to_c_tile_id(tile_id);
        let _ = self.callbacks.registration.deliver(move |user_data: UserData| {
            let info = mln_plugin_tile_cancel_info {
                size: size_of::<mln_plugin_tile_cancel_info>() as u32,
                source_id: source.id.view(),
                options_json: source.json.view(),
                tile_id: c_tile_id,
            };
            // SAFETY: `info` and its borrowed views live across the call.
            unsafe { cancel_fn(user_data.get(), &raw const info) };
        });
    }
}

/// # Safety
///
/// `options_ptr` points to a readable sized `mln_plugin_source_type_options`.
unsafe fn validate_options(
    options_ptr: *const mln_plugin_source_type_options,
) -> Result<(String, SourceKind, Options), Error> {
    // SAFETY: caller's contract.
    let options = unsafe { read_sized(options_ptr) }?;
    let fields =
        Fields::new(options.fields, KNOWN_PLUGIN_SOURCE_TYPE_OPTION_FIELDS, "mln_plugin_source_type_options.fields")?;
    // SAFETY: caller's contract.
    let name = unsafe { buffer::text(options.name, "options.name") }?;
    if name.is_empty() {
        return Err(Error::invalid_argument("options.name must not be empty"));
    }
    let layer_kind = to_plugin_source_kind(options.kind)?;

    let defaults = TileSourceOptions::default();
    let min_zoom = match fields.get(MLN_PLUGIN_SOURCE_TYPE_OPTION_MIN_ZOOM, options.min_zoom) {
        Some(z) => custom::zoom(z, "min_zoom")?,
        None => defaults.zoom_range.min,
    };
    let max_zoom = match fields.get(MLN_PLUGIN_SOURCE_TYPE_OPTION_MAX_ZOOM, options.max_zoom) {
        Some(z) => custom::zoom(z, "max_zoom")?,
        None => defaults.zoom_range.max,
    };
    let tile_size = match fields.get(MLN_PLUGIN_SOURCE_TYPE_OPTION_TILE_SIZE, options.tile_size) {
        Some(ts) => TileSourceOptions::tile_size(ts)?,
        None => defaults.tile_size,
    };

    let scheme = match fields.get(MLN_PLUGIN_SOURCE_TYPE_OPTION_SCHEME, options.scheme) {
        None | Some(MLN_STYLE_TILE_SCHEME_XYZ) => Scheme::Xyz,
        Some(MLN_STYLE_TILE_SCHEME_TMS) => Scheme::Tms,
        Some(other) => return Err(Error::invalid_argument(format!("unknown mln_style_tile_scheme {other}"))),
    };

    let bounds = match fields.get(MLN_PLUGIN_SOURCE_TYPE_OPTION_BOUNDS, options.bounds) {
        Some(b) => Some(style::bounds(b)?),
        None => None,
    };

    let attribution = match fields.get(MLN_PLUGIN_SOURCE_TYPE_OPTION_ATTRIBUTION, options.attribution) {
        Some(view) => {
            // SAFETY: caller's contract.
            let text = unsafe { buffer::text(view, "options.attribution") }?;
            (!text.is_empty()).then(|| text.to_owned())
        }
        None => None,
    };

    let fetches_optional =
        fields.get(MLN_PLUGIN_SOURCE_TYPE_OPTION_FETCHES_OPTIONAL, options.fetches_optional).unwrap_or(false);

    let mut dem_encoding = RasterEncoding::Mapbox;
    let mut geometry = custom::GeometryOptions::default();
    match layer_kind {
        SourceKind::Geometry => {
            // SAFETY: `options.kind` is `MLN_PLUGIN_SOURCE_KIND_GEOMETRY`.
            let geo = unsafe { options.kind_options.geometry };
            let geo_fields = Fields::new(
                geo.fields,
                KNOWN_PLUGIN_GEOMETRY_SOURCE_OPTION_FIELDS,
                "mln_plugin_geometry_source_options.fields",
            )?;
            geometry.buffer =
                geo_fields.get(MLN_PLUGIN_GEOMETRY_SOURCE_OPTION_BUFFER, geo.buffer).unwrap_or(geometry.buffer);
            geometry.tolerance = geo_fields
                .get(MLN_PLUGIN_GEOMETRY_SOURCE_OPTION_TOLERANCE, geo.tolerance)
                .unwrap_or(geometry.tolerance);
            geometry.clip = geo_fields.get(MLN_PLUGIN_GEOMETRY_SOURCE_OPTION_CLIP, geo.clip).unwrap_or(geometry.clip);
            geometry.wrap = geo_fields.get(MLN_PLUGIN_GEOMETRY_SOURCE_OPTION_WRAP, geo.wrap).unwrap_or(geometry.wrap);
        }
        SourceKind::RasterDem => {
            // SAFETY: `options.kind` is `MLN_PLUGIN_SOURCE_KIND_RASTER_DEM`.
            let dem = unsafe { options.kind_options.raster_dem };
            let dem_fields = Fields::new(
                dem.fields,
                KNOWN_PLUGIN_RASTER_DEM_SOURCE_OPTION_FIELDS,
                "mln_plugin_raster_dem_source_options.fields",
            )?;
            dem_encoding = match dem_fields.get(MLN_PLUGIN_RASTER_DEM_SOURCE_OPTION_ENCODING, dem.encoding) {
                None | Some(MLN_STYLE_RASTER_DEM_ENCODING_MAPBOX) => RasterEncoding::Mapbox,
                Some(MLN_STYLE_RASTER_DEM_ENCODING_TERRARIUM) => RasterEncoding::Terrarium,
                Some(other) => {
                    return Err(Error::invalid_argument(format!("unknown mln_style_raster_dem_encoding {other}")));
                }
            };
        }
        SourceKind::Raster | SourceKind::None | SourceKind::Any => {}
    }

    let options = Options {
        grid: TileSourceOptions {
            tile_size,
            zoom_range: Range::new(min_zoom, max_zoom),
            scheme,
            bounds,
            attribution,
            dem_encoding,
            fetches_optional,
        },
        geometry,
    };
    options.validate(layer_kind)?;
    Ok((name.to_owned(), layer_kind, options))
}

/// # Safety
///
/// `handler_ptr` points to a readable sized `mln_plugin_source_handler`.
unsafe fn validate_handler(
    handler_ptr: *const mln_plugin_source_handler,
    defaults: Options,
) -> Result<SourceCallbacks, Error> {
    // SAFETY: caller's contract.
    let handler = unsafe { read_sized(handler_ptr) }?;
    let Some(fetch_tile) = handler.fetch_tile else {
        return Err(Error::invalid_argument("plugin source handler requires a fetch_tile callback"));
    };
    let (fetch_tile, registration) = Registration::new(
        "plugin source handler",
        Some(fetch_tile),
        handler.user_data,
        handler.release_user_data,
        handler.queue,
    )?;
    Ok(SourceCallbacks { defaults, registration, fetch_tile, cancel_tile: handler.cancel_tile })
}

/// `mln_registry_builder_register_source_type()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_registry_builder_register_source_type(
    builder: mln_registry_builder,
    options: *const mln_plugin_source_type_options,
    handler: *const mln_plugin_source_handler,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        // Validate completely before acquiring builder or leaking anything.
        // SAFETY: caller's contract.
        let (name, kind, defaults) = unsafe { validate_options(options) }?;
        // SAFETY: caller's contract.
        let callbacks = Arc::new(unsafe { validate_handler(handler, defaults) }?);
        registry::with_builder_and_keep_alive(builder, |inner, keep_alive| {
            let weak = Arc::downgrade(&callbacks);
            TileSourceType::register_json(inner, &name, kind, move |id, value| {
                let callbacks = weak.upgrade().ok_or("the source registration expired")?;
                let options = callbacks.defaults.resolve(kind, value)?;
                let grid = options.grid.clone();
                let json = mln_wire::json::to_string(value);
                let source =
                    Arc::new(Source { callbacks, id: LentText::new(id), json: LentText::new(&json), kind, options });
                Ok((grid, move |tile| source.fetch(tile)))
            })?;
            // Accept ownership of `user_data` only once registration has succeeded.
            callbacks.registration.accept();
            keep_alive.push(callbacks);
            Ok(())
        })
    })
}

// Async tile request answers (`consumes=always`)

/// `mln_tile_request_deliver()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_tile_request_deliver(
    request: mln_tile_request,
    response: *const mln_plugin_tile_response,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    let status = export!(out_diagnostic, {
        // Removing the sole reference consumes the request even on invalid input.
        let Request { source, tile } = Arc::into_inner(TILE_REQUESTS.remove(request)?)
            .ok_or_else(|| Error::invalid_state("tile request is in use"))?;
        // SAFETY: caller's contract.
        let response = unsafe { read_sized(response) }?;
        // SAFETY: the caller initializes the union member named by the kind
        // and lends its buffers for the duration of this call.
        let (data, times) = unsafe {
            match response.kind {
                MLN_PLUGIN_TILE_RESPONSE_GEOJSON => {
                    let payload = response.data.geojson;
                    let input = match payload.json.kind {
                        crate::generated::types::MLN_JSON_VALUE_KIND_TEXT => mln_wire::json::JsonInput::Text(
                            buffer::text(payload.json.data.text, "response.data.geojson.json")?.to_owned(),
                        ),
                        crate::generated::types::MLN_JSON_VALUE_KIND_WIRE => mln_wire::json::JsonInput::Wire(
                            buffer::bytes(payload.json.data.wire, "response.data.geojson.json")?.to_vec(),
                        ),
                        other => {
                            return Err(Error::invalid_argument(format!(
                                "response.data.geojson.json kind {other} is invalid"
                            )));
                        }
                    };
                    let times = read_tile_times(payload.times)?;
                    let kind = source.kind;
                    let options = source.options.clone();
                    // Parse GeoJSON on the parse thread so deeply nested text or
                    // wire payloads never recurse on an arbitrary C caller stack.
                    parse_thread::run(move || {
                        custom::deliver(tile, kind, &options, Response::GeoJson(input.as_slice()), times)
                    })??;
                    return Ok(());
                }
                MLN_PLUGIN_TILE_RESPONSE_MVT => {
                    let payload = response.data.mvt;
                    (Response::Mvt(buffer::bytes(payload.bytes, "response.data.mvt.bytes")?), payload.times)
                }
                MLN_PLUGIN_TILE_RESPONSE_MLT => {
                    let payload = response.data.mlt;
                    (Response::Mlt(buffer::bytes(payload.bytes, "response.data.mlt.bytes")?), payload.times)
                }
                MLN_PLUGIN_TILE_RESPONSE_ENCODED_IMAGE => {
                    let payload = response.data.encoded_image;
                    (Response::Image(buffer::bytes(payload.bytes, "response.data.encoded_image.bytes")?), payload.times)
                }
                MLN_PLUGIN_TILE_RESPONSE_EMPTY => (Response::Empty, response.data.empty),
                MLN_PLUGIN_TILE_RESPONSE_MISSING => {
                    tile.respond(Ok(TileReply::Missing));
                    return Ok(());
                }
                MLN_PLUGIN_TILE_RESPONSE_ERROR => {
                    let err = response.data.error;
                    let error = StyleError::failed(buffer::text(err.message, "response.data.error.message")?);
                    if err.retrying {
                        tile.fail_retrying(error);
                    } else {
                        tile.respond(Err(error));
                    }
                    return Ok(());
                }
                other => return Err(Error::invalid_argument(format!("unknown mln_plugin_tile_response_kind {other}"))),
            }
        };
        custom::deliver(tile, source.kind, &source.options, data, read_tile_times(times)?)?;
        Ok(())
    });
    // The export boundary can reject the call before its body runs.
    if status != MLN_STATUS_OK {
        let _ = dispose_request(request);
    }
    status
}

/// `mln_map_invalidate_source_tiles()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_map_invalidate_source_tiles(
    map: mln_map,
    source_id: mln_buffer_view,
    tiles: *const mln_source_tile_selection,
    completion: *const mln_completion,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        // SAFETY: caller's contract.
        let id = unsafe { style::required_text(source_id, "source_id") }?;
        // SAFETY: caller's contract.
        let tiles = unsafe { read_sized(tiles) }?;
        // SAFETY: each arm reads the member that the kind names, which the
        // caller's contract initializes.
        let selection = match tiles.kind {
            MLN_SOURCE_TILE_SELECTION_KIND_ALL => Ok(TileSelection::All),
            MLN_SOURCE_TILE_SELECTION_KIND_TILE => {
                geo::canonical_tile_id(unsafe { tiles.data.tile }, "tile_id").map(TileSelection::Tile)
            }
            MLN_SOURCE_TILE_SELECTION_KIND_REGION => {
                style::bounds(unsafe { tiles.data.region }).map(TileSelection::Region)
            }
            kind => return Err(Error::invalid_argument(format!("source tile selection kind {kind} is invalid"))),
        };
        // SAFETY: caller's contract.
        unsafe {
            style::command_with(map, completion, selection, |map, selection, reply| {
                map.invalidate_source_tiles(id, selection, reply)
            })
        }
    })
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicUsize;

    use super::*;
    use crate::handles;
    use crate::registry::{mln_registry_builder_build, mln_registry_builder_create};

    const NO_DIAG: *mut mln_diagnostic = core::ptr::null_mut();

    fn bv(s: &str) -> mln_buffer_view {
        mln_buffer_view { data: s.as_ptr().cast(), size: s.len() }
    }

    fn zeroed<T>() -> T {
        // SAFETY: all C descriptor structs are plain-old-data.
        unsafe { core::mem::zeroed() }
    }

    #[cfg(all(feature = "layer-background", feature = "layer-circle", feature = "layer-raster"))]
    mod render_tests {
        use parking_lot::{Condvar, Mutex};

        use super::*;
        use crate::delivery::{mln_delivery_queue_create, mln_delivery_queue_dispatch};
        use crate::generated::types::{
            MLN_FRAME_DEMAND_FORCE, MLN_FRAME_DEMAND_WAIT_FOR_UPDATE, MLN_RENDER_RESULT_RENDERED,
            MLN_STATUS_INVALID_STATE, mln_delivery_queue_options, mln_lat_lng, mln_lat_lng_bounds,
            mln_plugin_tile_bytes, mln_plugin_tile_error, mln_plugin_tile_json, mln_plugin_tile_response_data,
            mln_registry, mln_runtime, mln_runtime_options, mln_source_tile_selection_data,
        };
        use crate::map::mln_map_set_style;
        use crate::map::tests::{create_map, options as map_options, release_map, style_text};
        use crate::render_session::tests::{attach_options, demand, offscreen_target, read_pixel, wait_for_result};
        use crate::render_target::mln_map_attach_target;
        use crate::runtime::mln_runtime_create;
        use crate::runtime::tests::{Waiter, release as release_runtime};

        fn bytes_view<T>(slice: &[T]) -> mln_buffer_view {
            mln_buffer_view { data: slice.as_ptr().cast(), size: size_of_val(slice) }
        }

        unsafe fn deliver_response(request: mln_tile_request, response: mln_plugin_tile_response) -> mln_status {
            // SAFETY: caller upholds handle validity.
            unsafe { mln_tile_request_deliver(request, &raw const response, NO_DIAG) }
        }

        /// Invalidates `tiles` of the source "qs": the call's status and the
        /// command's.
        fn invalidate(map: mln_map, tiles: &mln_source_tile_selection) -> (mln_status, mln_status) {
            let invalidated = Waiter::new();
            // SAFETY: local arguments.
            let status = unsafe {
                mln_map_invalidate_source_tiles(map, bv("qs"), tiles, &raw const invalidated.descriptor, NO_DIAG)
            };
            (status, invalidated.status())
        }

        fn tile_response_geojson(json: &str, times: mln_plugin_tile_times) -> mln_plugin_tile_response {
            mln_plugin_tile_response {
                size: size_of::<mln_plugin_tile_response>() as u32,
                kind: MLN_PLUGIN_TILE_RESPONSE_GEOJSON,
                data: mln_plugin_tile_response_data {
                    geojson: mln_plugin_tile_json { json: buffer::json_text(json), times },
                },
            }
        }

        fn tile_response_mvt(bytes: &[u8], times: mln_plugin_tile_times) -> mln_plugin_tile_response {
            mln_plugin_tile_response {
                size: size_of::<mln_plugin_tile_response>() as u32,
                kind: MLN_PLUGIN_TILE_RESPONSE_MVT,
                data: mln_plugin_tile_response_data { mvt: mln_plugin_tile_bytes { bytes: bytes_view(bytes), times } },
            }
        }

        fn tile_response_mlt(bytes: &[u8], times: mln_plugin_tile_times) -> mln_plugin_tile_response {
            mln_plugin_tile_response {
                size: size_of::<mln_plugin_tile_response>() as u32,
                kind: MLN_PLUGIN_TILE_RESPONSE_MLT,
                data: mln_plugin_tile_response_data { mlt: mln_plugin_tile_bytes { bytes: bytes_view(bytes), times } },
            }
        }

        fn tile_response_encoded_image(bytes: &[u8], times: mln_plugin_tile_times) -> mln_plugin_tile_response {
            mln_plugin_tile_response {
                size: size_of::<mln_plugin_tile_response>() as u32,
                kind: MLN_PLUGIN_TILE_RESPONSE_ENCODED_IMAGE,
                data: mln_plugin_tile_response_data {
                    encoded_image: mln_plugin_tile_bytes { bytes: bytes_view(bytes), times },
                },
            }
        }

        fn tile_response_empty(times: mln_plugin_tile_times) -> mln_plugin_tile_response {
            mln_plugin_tile_response {
                size: size_of::<mln_plugin_tile_response>() as u32,
                kind: MLN_PLUGIN_TILE_RESPONSE_EMPTY,
                data: mln_plugin_tile_response_data { empty: times },
            }
        }

        fn tile_response_missing() -> mln_plugin_tile_response {
            mln_plugin_tile_response {
                size: size_of::<mln_plugin_tile_response>() as u32,
                kind: MLN_PLUGIN_TILE_RESPONSE_MISSING,
                data: zeroed(),
            }
        }

        fn tile_response_error(message: &str, retrying: bool) -> mln_plugin_tile_response {
            mln_plugin_tile_response {
                size: size_of::<mln_plugin_tile_response>() as u32,
                kind: MLN_PLUGIN_TILE_RESPONSE_ERROR,
                data: mln_plugin_tile_response_data { error: mln_plugin_tile_error { message: bv(message), retrying } },
            }
        }

        fn render_until_pixel(map: mln_map, token: &mut u64, size: u32, color: [u8; 4]) {
            while read_pixel(map) != (MLN_STATUS_OK, Some((size, size, color))) {
                *token += 1;
                assert_eq!(demand(map, MLN_FRAME_DEMAND_WAIT_FOR_UPDATE, *token), MLN_STATUS_OK);
                let _ = wait_for_result(map);
            }
        }

        #[derive(Default)]
        struct Releases {
            count: Mutex<usize>,
            changed: Condvar,
        }

        impl Releases {
            fn add(&self) {
                *self.count.lock() += 1;
                self.changed.notify_all();
            }

            fn wait(&self) -> usize {
                let mut count = self.count.lock();
                self.changed.wait_while(&mut count, |count| *count == 0);
                *count
            }
        }

        fn create_runtime_with_registry(registry: mln_registry) -> mln_runtime {
            let opts = mln_runtime_options { size: size_of::<mln_runtime_options>() as u32, registry, ..zeroed() };
            let mut runtime = handles::NULL;
            // SAFETY: local options and out-handle.
            assert_eq!(unsafe { mln_runtime_create(&raw const opts, &raw mut runtime, NO_DIAG) }, MLN_STATUS_OK);
            runtime
        }

        fn attach_offscreen(map: mln_map, width: u32, height: u32) {
            let target = offscreen_target(width, height);
            let opts = attach_options();
            let attached = Waiter::new();
            // SAFETY: local arguments.
            let status = unsafe {
                mln_map_attach_target(
                    map,
                    &raw const target,
                    0,
                    &raw const opts,
                    &raw const attached.descriptor,
                    NO_DIAG,
                )
            };
            assert_eq!((status, attached.status()), (MLN_STATUS_OK, MLN_STATUS_OK));
        }

        const MVT_POINT_TILE: &[u8] = &[
            0x1a, 0x1a, 0x78, 0x02, 0x0a, 0x06, b'p', b'o', b'i', b'n', b't', b's', 0x12, 0x0b, 0x08, 0x01, 0x18, 0x01,
            0x22, 0x05, 0x09, 0x80, 0x20, 0x80, 0x20, 0x28, 0x80, 0x20,
        ];

        struct QueuedSourceState {
            pending: Mutex<Vec<(mln_canonical_tile_id, mln_tile_request)>>,
            cancels: AtomicUsize,
            releases: AtomicUsize,
        }

        unsafe extern "C" fn queued_fetch(
            ud: *mut c_void,
            info: *const mln_plugin_tile_fetch_info,
            request: mln_tile_request,
        ) {
            // SAFETY: `ud` is `&QueuedSourceState`, `info` is valid for this call.
            unsafe {
                let state = &*ud.cast::<QueuedSourceState>();
                state.pending.lock().push(((*info).tile_id, request));
            }
        }

        unsafe extern "C" fn queued_cancel(ud: *mut c_void, _info: *const mln_plugin_tile_cancel_info) {
            // SAFETY: `ud` is `&QueuedSourceState`.
            unsafe {
                (*ud.cast::<QueuedSourceState>()).cancels.fetch_add(1, Ordering::SeqCst);
            }
        }

        unsafe extern "C" fn queued_release(ud: *mut c_void) {
            // SAFETY: `ud` is `&QueuedSourceState`.
            unsafe {
                (*ud.cast::<QueuedSourceState>()).releases.fetch_add(1, Ordering::SeqCst);
            }
        }

        #[test]
        fn plugin_source_delivery_queue_formats_and_invalidation() {
            let state: &'static QueuedSourceState = Box::leak(Box::new(QueuedSourceState {
                pending: Mutex::new(Vec::new()),
                cancels: AtomicUsize::new(0),
                releases: AtomicUsize::new(0),
            }));

            let mut queue = handles::NULL;
            let queue_opts =
                mln_delivery_queue_options { size: size_of::<mln_delivery_queue_options>() as u32, ..zeroed() };
            let (mut builder, mut reg) = (handles::NULL, handles::NULL);
            // SAFETY: local handles and descriptors.
            unsafe {
                assert_eq!(mln_delivery_queue_create(&raw const queue_opts, &raw mut queue, NO_DIAG), MLN_STATUS_OK);
                assert_eq!(mln_registry_builder_create(true, &raw mut builder, NO_DIAG), MLN_STATUS_OK);
                let opts = mln_plugin_source_type_options {
                    size: size_of::<mln_plugin_source_type_options>() as u32,
                    name: bv("test.queued-source"),
                    kind: MLN_PLUGIN_SOURCE_KIND_GEOMETRY,
                    ..zeroed()
                };
                let handler = mln_plugin_source_handler {
                    size: size_of::<mln_plugin_source_handler>() as u32,
                    fetch_tile: Some(queued_fetch),
                    cancel_tile: Some(queued_cancel),
                    user_data: core::ptr::from_ref(state).cast_mut().cast(),
                    release_user_data: Some(queued_release),
                    queue,
                };
                assert_eq!(
                    mln_registry_builder_register_source_type(builder, &raw const opts, &raw const handler, NO_DIAG),
                    MLN_STATUS_OK
                );
                assert_eq!(mln_registry_builder_build(builder, &raw mut reg, NO_DIAG), MLN_STATUS_OK);
                crate::base::tests::dispose(builder);
            }

            let runtime = create_runtime_with_registry(reg);
            let map = create_map(runtime, &map_options(1.0));
            let style = r#"{
                "version": 8,
                "sources": { "qs": { "type": "test.queued-source" } },
                "layers": [
                    { "id": "bg", "type": "background", "paint": { "background-color": "black" } },
                    { "id": "dots", "type": "circle", "source": "qs", "source-layer": "points", "paint": { "circle-radius": 32, "circle-color": "rgb(0, 255, 0)" } }
                ]
            }"#;
            let styled = Waiter::new();
            // SAFETY: local arguments.
            let status = unsafe { mln_map_set_style(map, &style_text(style), &raw const styled.descriptor, NO_DIAG) };
            assert_eq!((status, styled.status()), (MLN_STATUS_OK, MLN_STATUS_OK));

            attach_offscreen(map, 32, 32);
            let mut token = 1u64;
            assert_eq!(demand(map, MLN_FRAME_DEMAND_FORCE, token), MLN_STATUS_OK);
            assert_eq!(wait_for_result(map).disposition, MLN_RENDER_RESULT_RENDERED);

            assert!(state.pending.lock().is_empty(), "queued fetch must wait for dispatch");
            while state.pending.lock().is_empty() {
                // SAFETY: live queue handle.
                assert_eq!(unsafe { mln_delivery_queue_dispatch(queue, NO_DIAG) }, MLN_STATUS_OK);
                if state.pending.lock().is_empty() {
                    std::thread::yield_now();
                }
            }

            let (tile_id, req1) = state.pending.lock().remove(0);
            // SAFETY: live request handle.
            assert_eq!(unsafe { deliver_response(req1, tile_response_error("temporary", false)) }, MLN_STATUS_OK);
            // SAFETY: consumed handle.
            assert_eq!(unsafe { deliver_response(req1, tile_response_missing()) }, MLN_STATUS_INVALID_STATE);

            let tile = mln_source_tile_selection {
                size: size_of::<mln_source_tile_selection>() as u32,
                kind: MLN_SOURCE_TILE_SELECTION_KIND_TILE,
                data: mln_source_tile_selection_data { tile: tile_id },
            };
            assert_eq!(invalidate(map, &tile), (MLN_STATUS_OK, MLN_STATUS_OK));

            token += 1;
            assert_eq!(demand(map, MLN_FRAME_DEMAND_FORCE, token), MLN_STATUS_OK);
            let _ = wait_for_result(map);
            while state.pending.lock().is_empty() {
                // SAFETY: live queue handle.
                assert_eq!(unsafe { mln_delivery_queue_dispatch(queue, NO_DIAG) }, MLN_STATUS_OK);
                if state.pending.lock().is_empty() {
                    std::thread::yield_now();
                }
            }

            let (_, req2) = state.pending.lock().remove(0);
            // SAFETY: live request handle.
            assert_eq!(unsafe { deliver_response(req2, tile_response_empty(zeroed())) }, MLN_STATUS_OK);

            let region = mln_lat_lng_bounds {
                southwest: mln_lat_lng { latitude: -10.0, longitude: -10.0 },
                northeast: mln_lat_lng { latitude: 10.0, longitude: 10.0 },
            };
            let region = mln_source_tile_selection {
                kind: MLN_SOURCE_TILE_SELECTION_KIND_REGION,
                data: mln_source_tile_selection_data { region },
                ..tile
            };
            assert_eq!(invalidate(map, &region), (MLN_STATUS_OK, MLN_STATUS_OK));

            token += 1;
            assert_eq!(demand(map, MLN_FRAME_DEMAND_FORCE, token), MLN_STATUS_OK);
            let _ = wait_for_result(map);
            while state.pending.lock().is_empty() {
                // SAFETY: live queue handle.
                assert_eq!(unsafe { mln_delivery_queue_dispatch(queue, NO_DIAG) }, MLN_STATUS_OK);
                if state.pending.lock().is_empty() {
                    std::thread::yield_now();
                }
            }

            let (_, req3) = state.pending.lock().remove(0);
            let times = mln_plugin_tile_times {
                fields: MLN_PLUGIN_TILE_TIMES_MODIFIED | MLN_PLUGIN_TILE_TIMES_EXPIRES,
                modified_unix_ms: 1_700_000_000_000,
                expires_unix_ms: 1_800_000_000_000,
            };
            // SAFETY: live request handle and static MVT bytes.
            assert_eq!(unsafe { deliver_response(req3, tile_response_mvt(MVT_POINT_TILE, times)) }, MLN_STATUS_OK);

            render_until_pixel(map, &mut token, 32, [0, 255, 0, 255]);

            let all = mln_source_tile_selection { kind: MLN_SOURCE_TILE_SELECTION_KIND_ALL, ..tile };
            assert_eq!(invalidate(map, &all), (MLN_STATUS_OK, MLN_STATUS_OK));

            token += 1;
            assert_eq!(demand(map, MLN_FRAME_DEMAND_FORCE, token), MLN_STATUS_OK);
            let _ = wait_for_result(map);
            while state.pending.lock().is_empty() {
                // SAFETY: live queue handle.
                assert_eq!(unsafe { mln_delivery_queue_dispatch(queue, NO_DIAG) }, MLN_STATUS_OK);
                if state.pending.lock().is_empty() {
                    std::thread::yield_now();
                }
            }
            let (_, req4) = state.pending.lock().remove(0);
            // Deliver a deeply nested wire GeoJSON feature from a small (128 KiB)
            // C caller stack to verify GeoJSON wire decoding runs on `parse_thread`.
            let mut nested = mln_wire::json::Value::Null;
            for _ in 0..(mln_wire::json::MAX_DEPTH - 4) {
                nested = mln_wire::json::Value::Array(vec![nested]);
            }
            let feature = mln_wire::json!({
                "type": "Feature",
                "geometry": { "type": "Point", "coordinates": [0.0, 0.0] },
                "properties": { "deep": nested }
            });
            let wire = mln_wire::json::to_wire(&feature);
            let wire_status = std::thread::Builder::new()
                .stack_size(128 << 10)
                .spawn(move || {
                    let resp = mln_plugin_tile_response {
                        size: size_of::<mln_plugin_tile_response>() as u32,
                        kind: MLN_PLUGIN_TILE_RESPONSE_GEOJSON,
                        data: mln_plugin_tile_response_data {
                            geojson: mln_plugin_tile_json { json: buffer::json_wire(&wire), times: zeroed() },
                        },
                    };
                    // SAFETY: live request handle and local wire bytes.
                    unsafe { deliver_response(req4, resp) }
                })
                .unwrap()
                .join()
                .unwrap();
            assert_eq!(wire_status, MLN_STATUS_OK);

            assert_eq!(invalidate(map, &all), (MLN_STATUS_OK, MLN_STATUS_OK));
            token += 1;
            assert_eq!(demand(map, MLN_FRAME_DEMAND_FORCE, token), MLN_STATUS_OK);
            let _ = wait_for_result(map);
            while state.pending.lock().is_empty() {
                // SAFETY: live queue handle.
                assert_eq!(unsafe { mln_delivery_queue_dispatch(queue, NO_DIAG) }, MLN_STATUS_OK);
                if state.pending.lock().is_empty() {
                    std::thread::yield_now();
                }
            }
            let (_, req5) = state.pending.lock().remove(0);
            // SAFETY: live request handle.
            assert_eq!(unsafe { deliver_response(req5, tile_response_mlt(b"", zeroed())) }, MLN_STATUS_OK);

            for (_, leftover) in state.pending.lock().drain(..) {
                crate::base::tests::dispose(leftover);
            }
            release_map(map);
            release_runtime(runtime);
            crate::base::tests::dispose(reg);
            while state.releases.load(Ordering::SeqCst) == 0 {
                // SAFETY: live queue handle.
                assert_eq!(unsafe { mln_delivery_queue_dispatch(queue, NO_DIAG) }, MLN_STATUS_OK);
                if state.releases.load(Ordering::SeqCst) == 0 {
                    std::thread::yield_now();
                }
            }
            assert_eq!(state.releases.load(Ordering::SeqCst), 1);
            assert!(state.cancels.load(Ordering::SeqCst) >= 1);
            crate::base::tests::dispose(queue);
        }

        const GREEN_PNG_1X1: &[u8] = &[
            137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 1, 0, 0, 0, 1, 8, 6, 0, 0, 0, 31,
            21, 196, 137, 0, 0, 0, 13, 73, 68, 65, 84, 120, 156, 99, 96, 248, 207, 240, 31, 0, 4, 1, 1, 255, 113, 235,
            71, 229, 0, 0, 0, 0, 73, 69, 78, 68, 174, 66, 96, 130,
        ];

        struct RasterSourceState {
            fetches: AtomicUsize,
            releases: Releases,
        }

        unsafe extern "C" fn raster_source_fetch(
            ud: *mut c_void,
            _info: *const mln_plugin_tile_fetch_info,
            request: mln_tile_request,
        ) {
            // SAFETY: `ud` is `&RasterSourceState`.
            unsafe {
                (*ud.cast::<RasterSourceState>()).fetches.fetch_add(1, Ordering::SeqCst);
                let _ = deliver_response(request, tile_response_encoded_image(GREEN_PNG_1X1, zeroed()));
            }
        }

        unsafe extern "C" fn raster_source_release(ud: *mut c_void) {
            // SAFETY: `ud` is `&RasterSourceState`.
            unsafe {
                (*ud.cast::<RasterSourceState>()).releases.add();
            }
        }

        #[test]
        fn plugin_source_raster_delivers_encoded_image() {
            let state: &'static RasterSourceState =
                Box::leak(Box::new(RasterSourceState { fetches: AtomicUsize::new(0), releases: Releases::default() }));

            let (mut builder, mut reg) = (handles::NULL, handles::NULL);
            // SAFETY: local handles and descriptors.
            unsafe {
                assert_eq!(mln_registry_builder_create(true, &raw mut builder, NO_DIAG), MLN_STATUS_OK);
                let opts = mln_plugin_source_type_options {
                    size: size_of::<mln_plugin_source_type_options>() as u32,
                    fields: MLN_PLUGIN_SOURCE_TYPE_OPTION_TILE_SIZE,
                    name: bv("test.raster-plugin"),
                    kind: MLN_PLUGIN_SOURCE_KIND_RASTER,
                    tile_size: 256,
                    ..zeroed()
                };
                let handler = mln_plugin_source_handler {
                    size: size_of::<mln_plugin_source_handler>() as u32,
                    fetch_tile: Some(raster_source_fetch),
                    cancel_tile: None,
                    user_data: core::ptr::from_ref(state).cast_mut().cast(),
                    release_user_data: Some(raster_source_release),
                    queue: handles::NULL,
                };
                assert_eq!(
                    mln_registry_builder_register_source_type(builder, &raw const opts, &raw const handler, NO_DIAG),
                    MLN_STATUS_OK
                );
                assert_eq!(mln_registry_builder_build(builder, &raw mut reg, NO_DIAG), MLN_STATUS_OK);
                crate::base::tests::dispose(builder);
            }

            let runtime = create_runtime_with_registry(reg);
            let map = create_map(runtime, &map_options(1.0));
            let style = r#"{
                "version": 8,
                "sources": { "rs": { "type": "test.raster-plugin" } },
                "layers": [
                    { "id": "bg", "type": "background", "paint": { "background-color": "red" } },
                    { "id": "ras", "type": "raster", "source": "rs" }
                ]
            }"#;
            let styled = Waiter::new();
            // SAFETY: local arguments.
            let status = unsafe { mln_map_set_style(map, &style_text(style), &raw const styled.descriptor, NO_DIAG) };
            assert_eq!((status, styled.status()), (MLN_STATUS_OK, MLN_STATUS_OK));

            attach_offscreen(map, 16, 16);
            let mut token = 1u64;
            assert_eq!(demand(map, MLN_FRAME_DEMAND_FORCE, token), MLN_STATUS_OK);
            assert_eq!(wait_for_result(map).disposition, MLN_RENDER_RESULT_RENDERED);

            render_until_pixel(map, &mut token, 16, [0, 255, 0, 255]);
            assert!(state.fetches.load(Ordering::SeqCst) >= 1);

            release_map(map);
            release_runtime(runtime);
            crate::base::tests::dispose(reg);
            assert_eq!(state.releases.wait(), 1);
        }

        unsafe extern "C" fn custom_json_fetch(
            _ud: *mut c_void,
            info: *const mln_plugin_tile_fetch_info,
            request: mln_tile_request,
        ) {
            // SAFETY: `info` is valid for this call.
            unsafe {
                let info = &*info;
                let opts = if !info.options_json.data.is_null() && info.options_json.size > 0 {
                    core::str::from_utf8(core::slice::from_raw_parts(
                        info.options_json.data.cast::<u8>(),
                        info.options_json.size,
                    ))
                    .unwrap_or("")
                } else {
                    ""
                };
                let color = if opts.contains("\"green\"") { "green" } else { "blue" };
                let geojson = format!(
                    r#"{{"type":"FeatureCollection","features":[{{"type":"Feature","geometry":{{"type":"Point","coordinates":[0,0]}},"properties":{{"color":"{color}"}}}}]}}"#
                );
                let _ = deliver_response(request, tile_response_geojson(&geojson, zeroed()));
            }
        }

        #[test]
        fn plugin_source_restyle_with_changed_custom_json_clears_tiles_and_updates_options() {
            let (mut builder, mut reg) = (handles::NULL, handles::NULL);
            // SAFETY: local handles and descriptors.
            unsafe {
                assert_eq!(mln_registry_builder_create(true, &raw mut builder, NO_DIAG), MLN_STATUS_OK);
                let opts = mln_plugin_source_type_options {
                    size: size_of::<mln_plugin_source_type_options>() as u32,
                    name: bv("test.custom-json-source"),
                    kind: MLN_PLUGIN_SOURCE_KIND_GEOMETRY,
                    ..zeroed()
                };
                let handler = mln_plugin_source_handler {
                    size: size_of::<mln_plugin_source_handler>() as u32,
                    fetch_tile: Some(custom_json_fetch),
                    ..zeroed()
                };
                assert_eq!(
                    mln_registry_builder_register_source_type(builder, &raw const opts, &raw const handler, NO_DIAG),
                    MLN_STATUS_OK
                );
                assert_eq!(mln_registry_builder_build(builder, &raw mut reg, NO_DIAG), MLN_STATUS_OK);
                crate::base::tests::dispose(builder);
            }

            let runtime = create_runtime_with_registry(reg);
            let map = create_map(runtime, &map_options(1.0));
            let style_for = |tag: &str| {
                format!(
                    r#"{{
                        "version": 8,
                        "sources": {{ "s": {{ "type": "test.custom-json-source", "color_tag": "{tag}" }} }},
                        "layers": [
                            {{ "id": "bg", "type": "background", "paint": {{ "background-color": "black" }} }},
                            {{
                                "id": "dots",
                                "type": "circle",
                                "source": "s",
                                "paint": {{
                                    "circle-radius": 32,
                                    "circle-color": ["match", ["get", "color"], "green", "rgb(0, 255, 0)", "rgb(0, 0, 255)"]
                                }}
                            }}
                        ]
                    }}"#
                )
            };

            let styled1 = Waiter::new();
            let s1 = style_for("blue");
            // SAFETY: local arguments.
            let status = unsafe { mln_map_set_style(map, &style_text(&s1), &raw const styled1.descriptor, NO_DIAG) };
            assert_eq!((status, styled1.status()), (MLN_STATUS_OK, MLN_STATUS_OK));

            attach_offscreen(map, 16, 16);
            let mut token = 1u64;
            assert_eq!(demand(map, MLN_FRAME_DEMAND_FORCE, token), MLN_STATUS_OK);
            assert_eq!(wait_for_result(map).disposition, MLN_RENDER_RESULT_RENDERED);
            render_until_pixel(map, &mut token, 16, [0, 0, 255, 255]);

            let styled2 = Waiter::new();
            let s2 = style_for("green");
            // SAFETY: local arguments.
            let status = unsafe { mln_map_set_style(map, &style_text(&s2), &raw const styled2.descriptor, NO_DIAG) };
            assert_eq!((status, styled2.status()), (MLN_STATUS_OK, MLN_STATUS_OK));

            token += 1;
            assert_eq!(demand(map, MLN_FRAME_DEMAND_FORCE, token), MLN_STATUS_OK);
            let _ = wait_for_result(map);
            render_until_pixel(map, &mut token, 16, [0, 255, 0, 255]);

            release_map(map);
            release_runtime(runtime);
            crate::base::tests::dispose(reg);
        }
    }

    unsafe extern "C" fn dummy_source_fetch(
        _ud: *mut c_void,
        _info: *const mln_plugin_tile_fetch_info,
        request: mln_tile_request,
    ) {
        crate::base::tests::dispose(request);
    }

    unsafe extern "C" fn count_release_user_data(ud: *mut c_void) {
        // SAFETY: `ud` points to `&AtomicUsize`.
        unsafe { (*ud.cast::<AtomicUsize>()).fetch_add(1, Ordering::SeqCst) };
    }

    #[test]
    fn extract_registry_retains_source_callbacks_after_handle_disposal() {
        let releases = AtomicUsize::new(0);
        let (mut builder, mut reg) = (handles::NULL, handles::NULL);
        // SAFETY: local handles and descriptors.
        unsafe {
            assert_eq!(mln_registry_builder_create(false, &raw mut builder, NO_DIAG), MLN_STATUS_OK);
            let opts = mln_plugin_source_type_options {
                size: size_of::<mln_plugin_source_type_options>() as u32,
                name: bv("test.extracted-source"),
                kind: MLN_PLUGIN_SOURCE_KIND_GEOMETRY,
                ..zeroed()
            };
            let handler = mln_plugin_source_handler {
                size: size_of::<mln_plugin_source_handler>() as u32,
                fetch_tile: Some(dummy_source_fetch),
                cancel_tile: None,
                user_data: (&raw const releases).cast_mut().cast(),
                release_user_data: Some(count_release_user_data),
                queue: handles::NULL,
            };
            assert_eq!(
                mln_registry_builder_register_source_type(builder, &raw const opts, &raw const handler, NO_DIAG),
                MLN_STATUS_OK
            );
            assert_eq!(mln_registry_builder_build(builder, &raw mut reg, NO_DIAG), MLN_STATUS_OK);
            crate::base::tests::dispose(builder);
        }

        let extracted = crate::extract_registry(reg).expect("extract live registry");
        crate::base::tests::dispose(reg);
        assert_eq!(
            releases.load(Ordering::SeqCst),
            0,
            "source callbacks must remain alive while ExtractedRegistry is held"
        );
        let _arc = extracted.registry();
        drop(extracted);
        assert_eq!(releases.load(Ordering::SeqCst), 1);
    }
}
