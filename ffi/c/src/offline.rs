//! `map.h`'s offline regions: the regions in a runtime's cache database,
//! their downloads, and the events that a download reports.

#[cfg(has_cache_database)]
use ::mln_runtime::{EventMask, Offline, OfflineRegionUpdate};
#[cfg(has_cache_database)]
use geo_types::Geometry;
#[cfg(has_cache_database)]
use mln_engine::storage::chrono::Timestamp;
#[cfg(has_cache_database)]
use mln_engine::storage::offline::{
    OfflineGeometryRegionDefinition, OfflineRegion, OfflineRegionDefinition, OfflineRegionDownloadState,
    OfflineRegionExpiry, OfflineRegionStatus, OfflineTilePyramidRegionDefinition,
};
#[cfg(not(has_cache_database))]
use mln_style::error::ErrorKind;
#[cfg(has_cache_database)]
use mln_style::geo::LatLngBounds;
#[cfg(has_cache_database)]
use mln_style::geometry::for_each_point;

#[cfg(has_cache_database)]
use crate::buffer::LentText;
use crate::completion::PendingCompletion;
#[cfg(has_cache_database)]
use crate::completion::{self, CompletionValue, Generations};
use crate::error::Error;
#[cfg(has_cache_database)]
use crate::events::offline_status;
#[cfg(has_cache_database)]
use crate::generated::abi::KNOWN_OFFLINE_REGION_UPDATE_FIELDS;
#[cfg(has_cache_database)]
use crate::generated::types::{
    MLN_JSON_VALUE_KIND_TEXT, MLN_OFFLINE_REGION_DEFINITION_GEOMETRY, MLN_OFFLINE_REGION_DEFINITION_TILE_PYRAMID,
    MLN_OFFLINE_REGION_DOWNLOAD_ACTIVE, MLN_OFFLINE_REGION_DOWNLOAD_INACTIVE, MLN_OFFLINE_REGION_EXPIRY_STALE_AFTER,
    MLN_OFFLINE_REGION_EXPIRY_USABLE_OFFLINE_UNTIL, MLN_OFFLINE_REGION_UPDATE_DOWNLOAD_STATE,
    MLN_OFFLINE_REGION_UPDATE_METADATA, MLN_OFFLINE_REGION_UPDATE_OBSERVED_EVENTS, mln_json_value, mln_json_value_data,
    mln_lat_lng_bounds, mln_offline_region_expiry, mln_offline_region_info, mln_offline_region_shape,
    mln_offline_region_status,
};
use crate::generated::types::{
    mln_buffer_view, mln_completion, mln_diagnostic, mln_offline_region_definition, mln_offline_region_id,
    mln_offline_region_update, mln_runtime, mln_status,
};
use crate::runtime;
#[cfg(has_cache_database)]
use crate::{abi, buffer, geo};

/// Validates `runtime` and `completion`, then fails with `MLN_STATUS_UNSUPPORTED`.
///
/// # Safety
///
/// `completion` is null or valid for the header's use of it.
#[cfg(not(has_cache_database))]
unsafe fn unsupported_offline(runtime: mln_runtime, completion: *const mln_completion) -> Result<(), Error> {
    let _ = runtime::resolve(runtime)?;
    // SAFETY: the caller's contract.
    let _ = unsafe { PendingCompletion::new(completion) }?;
    Err(Error::new(ErrorKind::Unsupported, "offline regions require a SQLite cache database"))
}

/// What a region's definition covers, as a completion lends it.
#[cfg(has_cache_database)]
enum Shape {
    TilePyramid(mln_lat_lng_bounds),
    /// The geometry as GeoJSON text.
    Geometry(LentText),
}

/// A region that a completion lends as an `mln_offline_region_info`, with the
/// text and bytes that its views point into.
#[cfg(has_cache_database)]
struct LentRegion {
    id: mln_offline_region_id,
    shape: Shape,
    style_url: LentText,
    min_zoom: f64,
    max_zoom: f64,
    pixel_ratio: f32,
    include_ideographs: bool,
    metadata: Vec<u8>,
}

#[cfg(has_cache_database)]
impl LentRegion {
    fn new(region: &OfflineRegion) -> Self {
        Self::from_parts(region.id, &region.definition, &region.metadata)
    }

    fn from_parts(id: mln_offline_region_id, definition: &OfflineRegionDefinition, metadata: &[u8]) -> Self {
        let shape = match definition {
            OfflineRegionDefinition::TilePyramid(pyramid) => Shape::TilePyramid(mln_lat_lng_bounds {
                southwest: geo::from_lat_lng(pyramid.bounds.southwest()),
                northeast: geo::from_lat_lng(pyramid.bounds.northeast()),
            }),
            OfflineRegionDefinition::Geometry(shaped) => {
                Shape::Geometry(LentText::new(&mln_style::feature::geojson::geometry_to_string(&shaped.geometry)))
            }
        };
        LentRegion {
            id,
            shape,
            style_url: LentText::new(definition.style_url()),
            min_zoom: definition.min_zoom(),
            max_zoom: definition.max_zoom(),
            pixel_ratio: definition.pixel_ratio(),
            include_ideographs: definition.include_ideographs(),
            metadata: metadata.to_vec(),
        }
    }

    /// The region's C view, valid while `self` is.
    fn info(&self) -> mln_offline_region_info {
        let (kind, shape) = match &self.shape {
            Shape::TilePyramid(bounds) => {
                (MLN_OFFLINE_REGION_DEFINITION_TILE_PYRAMID, mln_offline_region_shape { bounds: *bounds })
            }
            Shape::Geometry(geometry) => (
                MLN_OFFLINE_REGION_DEFINITION_GEOMETRY,
                mln_offline_region_shape {
                    geometry: mln_json_value {
                        size: size_of::<mln_json_value>() as u32,
                        kind: MLN_JSON_VALUE_KIND_TEXT,
                        data: mln_json_value_data { text: geometry.view() },
                    },
                },
            ),
        };
        mln_offline_region_info {
            id: self.id,
            definition: mln_offline_region_definition {
                size: size_of::<mln_offline_region_definition>() as u32,
                style_url: self.style_url.view(),
                min_zoom: self.min_zoom,
                max_zoom: self.max_zoom,
                pixel_ratio: self.pixel_ratio,
                include_ideographs: self.include_ideographs,
                type_: kind,
                shape,
            },
            metadata: if self.metadata.is_empty() { core::ptr::null() } else { self.metadata.as_ptr() },
            metadata_size: self.metadata.len(),
        }
    }
}

/// Regions: `value` holds one `mln_offline_region_info` for each, or is null
/// for none.
#[cfg(has_cache_database)]
struct Regions(Vec<LentRegion>);

#[cfg(has_cache_database)]
impl Regions {
    fn new<'a>(regions: impl IntoIterator<Item = &'a OfflineRegion>) -> Self {
        Regions(regions.into_iter().map(LentRegion::new).collect())
    }
}

#[cfg(has_cache_database)]
impl CompletionValue for Regions {
    type Item = mln_offline_region_info;

    fn lend<R>(&self, f: impl FnOnce(&[mln_offline_region_info]) -> R) -> R {
        let infos: Vec<_> = self.0.iter().map(LentRegion::info).collect();
        f(&infos)
    }
}

/// A download's progress: `value` is one `mln_offline_region_status`.
#[cfg(has_cache_database)]
impl CompletionValue for mln_offline_region_status {
    type Item = mln_offline_region_status;

    fn lend<R>(&self, f: impl FnOnce(&[mln_offline_region_status]) -> R) -> R {
        f(core::slice::from_ref(self))
    }
}

/// How long a region's resources stay usable: `value` is one
/// `mln_offline_region_expiry`.
#[cfg(has_cache_database)]
impl CompletionValue for mln_offline_region_expiry {
    type Item = mln_offline_region_expiry;

    fn lend<R>(&self, f: impl FnOnce(&[mln_offline_region_expiry]) -> R) -> R {
        f(core::slice::from_ref(self))
    }
}

#[cfg(has_cache_database)]
fn expiry(expiry: &OfflineRegionExpiry) -> mln_offline_region_expiry {
    let unix_ms = |time: Timestamp| time.secs_since_epoch().saturating_mul(1000);
    let mut fields = 0;
    if expiry.stale_after.is_some() {
        fields |= MLN_OFFLINE_REGION_EXPIRY_STALE_AFTER;
    }
    if expiry.usable_offline_until.is_some() {
        fields |= MLN_OFFLINE_REGION_EXPIRY_USABLE_OFFLINE_UNTIL;
    }
    mln_offline_region_expiry {
        fields,
        stale_after_unix_ms: expiry.stale_after.map_or(0, unix_ms),
        usable_offline_until_unix_ms: expiry.usable_offline_until.map_or(0, unix_ms),
        stale_resource_count: expiry.stale_resource_count,
        unusable_resource_count: expiry.unusable_resource_count,
    }
}

/// Sends an operation on the runtime's offline regions, whose completion
/// receives `value` of its result. The result converts on the thread that
/// resolves it, the runtime's own.
///
/// # Safety
///
/// `completion` is null or valid for the header's use of it.
#[cfg(has_cache_database)]
unsafe fn operation<T: Send + 'static, V: CompletionValue>(
    runtime: mln_runtime,
    completion: *const mln_completion,
    send: impl FnOnce(Offline<'_>, ::mln_runtime::Reply<T>) -> Result<(), Error>,
    value: impl FnOnce(T) -> V + Send + 'static,
) -> Result<(), Error> {
    let object = runtime::resolve(runtime)?;
    // SAFETY: the caller's contract.
    let pending = unsafe { PendingCompletion::new(completion) }?;
    let reply = completion::reply(Some(pending), move |result| (result.map(value), Generations::default()));
    send(object.runtime.offline(), reply)?;
    Ok(())
}

/// A caller's metadata bytes: `size` of them at `metadata`, which may be
/// null only when `size` is 0.
///
/// # Safety
///
/// `metadata` is null or points to `size` readable bytes.
#[cfg(has_cache_database)]
unsafe fn metadata(metadata: *const u8, size: usize) -> Result<Vec<u8>, Error> {
    let view = mln_buffer_view { data: metadata.cast(), size };
    // SAFETY: the caller's contract.
    Ok(unsafe { buffer::bytes(view, "offline region metadata") }?.to_vec())
}

/// The style URL of a caller's definition, which must not be empty.
///
/// # Safety
///
/// As for [`buffer::text`].
#[cfg(has_cache_database)]
unsafe fn style_url(view: mln_buffer_view) -> Result<String, Error> {
    // SAFETY: the caller's contract.
    let url = unsafe { buffer::text(view, "offline region style URL") }?;
    if url.is_empty() {
        return Err(Error::invalid_argument("offline region style URL must not be empty"));
    }
    Ok(url.to_owned())
}

/// The bounds of a tile pyramid, whose southwest corner must not be north or
/// east of its northeast corner.
#[cfg(has_cache_database)]
fn bounds(bounds: mln_lat_lng_bounds) -> Result<LatLngBounds, Error> {
    let invalid = || Error::invalid_argument("offline region bounds are invalid");
    let southwest = geo::lat_lng(bounds.southwest).map_err(|_| invalid())?;
    let northeast = geo::lat_lng(bounds.northeast).map_err(|_| invalid())?;
    if southwest.latitude() > northeast.latitude() || southwest.longitude() > northeast.longitude() {
        return Err(invalid());
    }
    Ok(LatLngBounds::hull(southwest, northeast))
}

/// The GeoJSON geometry of a geometry region, parsed on the parse thread. It
/// must have at least one coordinate.
#[cfg(has_cache_database)]
fn geometry(input: mln_wire::json::JsonInput) -> Result<Geometry<f64>, Error> {
    let geometry = geo::geometry(input, "geometry")?;
    let mut points = 0usize;
    for_each_point(&geometry, &mut |_| points += 1);
    if points == 0 {
        return Err(Error::invalid_argument("offline region geometry must contain at least one coordinate"));
    }
    Ok(geometry)
}

/// The definition that a caller's `mln_offline_region_definition` gives.
///
/// # Safety
///
/// `definition` is null or points to a readable definition of the size it
/// declares, whose member for its type is initialized and whose views are
/// valid.
#[cfg(has_cache_database)]
unsafe fn definition(definition: *const mln_offline_region_definition) -> Result<OfflineRegionDefinition, Error> {
    // SAFETY: the caller's contract.
    let definition = unsafe { abi::read_sized(definition) }?;
    // SAFETY: the caller's contract.
    let style_url = unsafe { style_url(definition.style_url) }?;
    let mln_offline_region_definition { min_zoom, max_zoom, pixel_ratio, include_ideographs, .. } = definition;
    match definition.type_ {
        MLN_OFFLINE_REGION_DEFINITION_TILE_PYRAMID => {
            // SAFETY: the type names this member, which the caller's contract
            // initializes.
            let bounds = bounds(unsafe { definition.shape.bounds })?;
            Ok(OfflineTilePyramidRegionDefinition::new(
                style_url,
                bounds,
                min_zoom,
                max_zoom,
                pixel_ratio,
                include_ideographs,
            )?
            .into())
        }
        MLN_OFFLINE_REGION_DEFINITION_GEOMETRY => {
            // SAFETY: as above, and the caller's contract makes the view
            // valid.
            let geometry = geometry(unsafe { buffer::json_value_embedded(definition.shape.geometry, "geometry") }?)?;
            Ok(OfflineGeometryRegionDefinition::new(
                style_url,
                geometry,
                min_zoom,
                max_zoom,
                pixel_ratio,
                include_ideographs,
            )?
            .into())
        }
        other => Err(Error::invalid_argument(format!("offline region definition type {other} names no type"))),
    }
}

/// `mln_runtime_create_offline_region()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_runtime_create_offline_region(
    runtime: mln_runtime,
    definition: *const mln_offline_region_definition,
    metadata: *const u8,
    metadata_size: usize,
    completion: *const mln_completion,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        #[cfg(has_cache_database)]
        {
            // SAFETY: the caller's contract.
            let definition = unsafe { self::definition(definition) }?;
            // SAFETY: the caller's contract.
            let metadata = unsafe { self::metadata(metadata, metadata_size) }?;
            // SAFETY: the caller's contract.
            unsafe {
                operation(
                    runtime,
                    completion,
                    |offline, reply| offline.create_region(definition, metadata, reply),
                    |region| Regions::new([&region]),
                )
            }
        }
        #[cfg(not(has_cache_database))]
        {
            let _ = (definition, metadata, metadata_size);
            // SAFETY: the caller's contract.
            unsafe { unsupported_offline(runtime, completion) }
        }
    })
}

/// `mln_runtime_list_offline_regions()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_runtime_list_offline_regions(
    runtime: mln_runtime,
    completion: *const mln_completion,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        #[cfg(has_cache_database)]
        // SAFETY: the caller's contract.
        unsafe {
            operation(runtime, completion, |offline, reply| offline.regions(reply), |regions| Regions::new(&regions))
        }
        #[cfg(not(has_cache_database))]
        // SAFETY: the caller's contract.
        unsafe {
            unsupported_offline(runtime, completion)
        }
    })
}

/// `mln_runtime_merge_offline_regions()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_runtime_merge_offline_regions(
    runtime: mln_runtime,
    side_database_path: mln_buffer_view,
    completion: *const mln_completion,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        #[cfg(has_cache_database)]
        {
            // SAFETY: the caller's contract.
            let path = unsafe { buffer::text(side_database_path, "side_database_path") }?.to_owned();
            // SAFETY: the caller's contract.
            unsafe {
                operation(
                    runtime,
                    completion,
                    |offline, reply| offline.merge_regions(path, reply),
                    |regions| Regions::new(&regions),
                )
            }
        }
        #[cfg(not(has_cache_database))]
        {
            let _ = side_database_path;
            // SAFETY: the caller's contract.
            unsafe { unsupported_offline(runtime, completion) }
        }
    })
}

/// The changes that a caller's `mln_offline_region_update` makes.
///
/// # Safety
///
/// `update` is null or points to a readable update of the size it declares,
/// whose members that `fields` marks are initialized, and whose metadata
/// pointer is valid when its bit is set.
#[cfg(has_cache_database)]
unsafe fn region_update(update: *const mln_offline_region_update) -> Result<OfflineRegionUpdate, Error> {
    // SAFETY: the caller's contract.
    let raw = unsafe { abi::read_sized_uninit(update) }?;
    let update = raw.as_ptr();
    // SAFETY: `size` and `fields` are initialized in every caller's struct,
    // and each member below is read only when its bit marks it initialized.
    let (metadata, download_state, observed_events) = unsafe {
        let fields = abi::Fields::new(
            (&raw const (*update).fields).read(),
            KNOWN_OFFLINE_REGION_UPDATE_FIELDS,
            "mln_offline_region_update.fields",
        )?;
        let metadata = fields.read(MLN_OFFLINE_REGION_UPDATE_METADATA, &raw const (*update).metadata);
        let metadata_size = fields.read(MLN_OFFLINE_REGION_UPDATE_METADATA, &raw const (*update).metadata_size);
        (
            metadata.zip(metadata_size),
            fields.read(MLN_OFFLINE_REGION_UPDATE_DOWNLOAD_STATE, &raw const (*update).download_state),
            fields.read(MLN_OFFLINE_REGION_UPDATE_OBSERVED_EVENTS, &raw const (*update).observed_events),
        )
    };
    let metadata = match metadata {
        // SAFETY: the caller's contract.
        Some((bytes, size)) => Some(unsafe { self::metadata(bytes, size) }?),
        None => None,
    };
    let download_state = download_state
        .map(|state| {
            abi::enum_value(
                state,
                MLN_OFFLINE_REGION_DOWNLOAD_INACTIVE..=MLN_OFFLINE_REGION_DOWNLOAD_ACTIVE,
                "offline region download state",
            )
        })
        .transpose()?
        .map(|state| match state {
            MLN_OFFLINE_REGION_DOWNLOAD_ACTIVE => OfflineRegionDownloadState::Active,
            _ => OfflineRegionDownloadState::Inactive,
        });
    let observed_events = observed_events
        .map(|events| {
            EventMask::from_bits(events).ok_or_else(|| Error::invalid_argument("event mask contains unknown bits"))
        })
        .transpose()?;
    Ok(OfflineRegionUpdate { metadata, download_state, observed_events })
}

/// `mln_runtime_update_offline_region()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_runtime_update_offline_region(
    runtime: mln_runtime,
    region_id: mln_offline_region_id,
    update: *const mln_offline_region_update,
    completion: *const mln_completion,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        #[cfg(has_cache_database)]
        {
            // SAFETY: the caller's contract.
            let update = unsafe { region_update(update) }?;
            // SAFETY: the caller's contract.
            unsafe {
                operation(
                    runtime,
                    completion,
                    |offline, reply| offline.update_region(region_id, update, reply),
                    |region| Regions::new([&region]),
                )
            }
        }
        #[cfg(not(has_cache_database))]
        {
            let _ = (region_id, update);
            // SAFETY: the caller's contract.
            unsafe { unsupported_offline(runtime, completion) }
        }
    })
}

/// `mln_runtime_get_offline_region_status()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_runtime_get_offline_region_status(
    runtime: mln_runtime,
    region_id: mln_offline_region_id,
    completion: *const mln_completion,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        #[cfg(has_cache_database)]
        // SAFETY: the caller's contract.
        unsafe {
            operation(
                runtime,
                completion,
                |offline, reply| offline.region_status(region_id, reply),
                |status: OfflineRegionStatus| offline_status(&status),
            )
        }
        #[cfg(not(has_cache_database))]
        {
            let _ = region_id;
            // SAFETY: the caller's contract.
            unsafe { unsupported_offline(runtime, completion) }
        }
    })
}

/// `mln_runtime_get_offline_region_expiry()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_runtime_get_offline_region_expiry(
    runtime: mln_runtime,
    region_id: mln_offline_region_id,
    completion: *const mln_completion,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        #[cfg(has_cache_database)]
        // SAFETY: the caller's contract.
        unsafe {
            operation(
                runtime,
                completion,
                |offline, reply| offline.region_expiry(region_id, reply),
                |expiry| self::expiry(&expiry),
            )
        }
        #[cfg(not(has_cache_database))]
        {
            let _ = region_id;
            // SAFETY: the caller's contract.
            unsafe { unsupported_offline(runtime, completion) }
        }
    })
}

/// `mln_runtime_invalidate_offline_region()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_runtime_invalidate_offline_region(
    runtime: mln_runtime,
    region_id: mln_offline_region_id,
    completion: *const mln_completion,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        #[cfg(has_cache_database)]
        // SAFETY: the caller's contract.
        unsafe {
            operation(runtime, completion, |offline, reply| offline.invalidate_region(region_id, reply), |()| ())
        }
        #[cfg(not(has_cache_database))]
        {
            let _ = region_id;
            // SAFETY: the caller's contract.
            unsafe { unsupported_offline(runtime, completion) }
        }
    })
}

/// `mln_runtime_delete_offline_region()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_runtime_delete_offline_region(
    runtime: mln_runtime,
    region_id: mln_offline_region_id,
    completion: *const mln_completion,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        #[cfg(has_cache_database)]
        // SAFETY: the caller's contract.
        unsafe {
            operation(runtime, completion, |offline, reply| offline.delete_region(region_id, reply), |()| ())
        }
        #[cfg(not(has_cache_database))]
        {
            let _ = region_id;
            // SAFETY: the caller's contract.
            unsafe { unsupported_offline(runtime, completion) }
        }
    })
}

#[cfg(test)]
#[cfg(has_cache_database)]
mod tests {
    use super::*;
    use crate::generated::types::mln_lat_lng;

    fn view(text: &'static str) -> mln_buffer_view {
        mln_buffer_view { data: text.as_ptr().cast(), size: text.len() }
    }

    fn pyramid() -> mln_offline_region_definition {
        mln_offline_region_definition {
            size: size_of::<mln_offline_region_definition>() as u32,
            style_url: view("custom://style.json"),
            min_zoom: 0.0,
            max_zoom: f64::INFINITY,
            pixel_ratio: 2.0,
            include_ideographs: true,
            type_: MLN_OFFLINE_REGION_DEFINITION_TILE_PYRAMID,
            shape: mln_offline_region_shape {
                bounds: mln_lat_lng_bounds {
                    southwest: mln_lat_lng { latitude: 1.0, longitude: 2.0 },
                    northeast: mln_lat_lng { latitude: 3.0, longitude: 4.0 },
                },
            },
        }
    }

    fn shaped(geometry: &'static str) -> mln_offline_region_definition {
        mln_offline_region_definition {
            min_zoom: 5.0,
            max_zoom: 6.0,
            pixel_ratio: 1.0,
            include_ideographs: false,
            type_: MLN_OFFLINE_REGION_DEFINITION_GEOMETRY,
            shape: mln_offline_region_shape { geometry: buffer::json_text(geometry) },
            ..pyramid()
        }
    }

    fn convert(descriptor: &mln_offline_region_definition) -> Result<OfflineRegionDefinition, Error> {
        // SAFETY: a local definition whose views name static text.
        unsafe { definition(descriptor) }
    }

    #[test]
    fn an_expiry_sets_the_times_it_has() {
        let none = expiry(&OfflineRegionExpiry::default());
        assert_eq!(none.fields, 0);
        let stale = expiry(&OfflineRegionExpiry {
            stale_after: Some(Timestamp::from_secs(10)),
            stale_resource_count: 3,
            unusable_resource_count: 1,
            ..OfflineRegionExpiry::default()
        });
        assert_eq!(stale.fields, MLN_OFFLINE_REGION_EXPIRY_STALE_AFTER);
        assert_eq!(
            (stale.stale_after_unix_ms, stale.stale_resource_count, stale.unusable_resource_count),
            (10_000, 3, 1)
        );
        let offline = expiry(&OfflineRegionExpiry {
            usable_offline_until: Some(Timestamp::from_secs(20)),
            ..OfflineRegionExpiry::default()
        });
        assert_eq!(offline.fields, MLN_OFFLINE_REGION_EXPIRY_USABLE_OFFLINE_UNTIL);
        assert_eq!(offline.usable_offline_until_unix_ms, 20_000);
    }

    fn message(descriptor: &mln_offline_region_definition) -> String {
        convert(descriptor).unwrap_err().message().to_owned()
    }

    #[test]
    fn a_region_lends_the_definition_it_was_created_with() {
        let line = r#"{"type":"LineString","coordinates":[[2,1],[4,3]]}"#;
        for descriptor in [pyramid(), shaped(line)] {
            let lent = LentRegion::from_parts(7, &convert(&descriptor).unwrap(), &[1, 2]);
            let info = lent.info();
            assert_eq!((info.id, info.metadata_size), (7, 2));
            let lent = info.definition;
            assert_eq!(lent.type_, descriptor.type_);
            assert_eq!(
                (lent.min_zoom, lent.max_zoom, lent.pixel_ratio, lent.include_ideographs),
                (descriptor.min_zoom, descriptor.max_zoom, descriptor.pixel_ratio, descriptor.include_ideographs)
            );
            // SAFETY: the info's views point into `lent`, which is live, and
            // each union read is of the member that the type names.
            unsafe {
                assert_eq!(*info.metadata.add(1), 2);
                assert_eq!(buffer::text(lent.style_url, "url").unwrap(), "custom://style.json");
                if descriptor.type_ == MLN_OFFLINE_REGION_DEFINITION_TILE_PYRAMID {
                    let (given, lent) = (descriptor.shape.bounds, lent.shape.bounds);
                    assert_eq!(lent.southwest.longitude, given.southwest.longitude);
                    assert_eq!(lent.northeast.latitude, given.northeast.latitude);
                } else {
                    assert_eq!(lent.shape.geometry.kind, MLN_JSON_VALUE_KIND_TEXT);
                    assert!(buffer::text(lent.shape.geometry.data.text, "geometry").unwrap().contains("LineString"));
                }
            }
        }
        let empty = LentRegion::from_parts(8, &convert(&pyramid()).unwrap(), &[]);
        assert!(empty.info().metadata.is_null());
    }

    #[test]
    fn a_definition_needs_ordered_bounds_and_zooms() {
        let mut inverted = pyramid();
        let mut off_globe = pyramid();
        let mut zooms = pyramid();
        let mut ratio = pyramid();
        let mut no_style = pyramid();
        inverted.shape.bounds.southwest.longitude = 5.0;
        off_globe.shape.bounds.northeast.latitude = 91.0;
        zooms.min_zoom = 4.0;
        zooms.max_zoom = 2.0;
        ratio.pixel_ratio = f32::NAN;
        no_style.style_url = mln_buffer_view { data: core::ptr::null(), size: 0 };
        assert_eq!(message(&inverted), "offline region bounds are invalid");
        assert_eq!(message(&off_globe), "offline region bounds are invalid");
        assert_eq!(message(&zooms), "offline region zoom range is invalid");
        assert_eq!(message(&ratio), "offline region pixel ratio is invalid");
        assert_eq!(message(&no_style), "offline region style URL must not be empty");
        assert!(message(&mln_offline_region_definition { type_: 3, ..pyramid() }).contains("names no type"));
    }

    #[test]
    fn a_geometry_is_one_geojson_geometry_with_a_coordinate() {
        assert!(message(&shaped("not json")).starts_with("geometry is not valid JSON"));
        assert!(message(&shaped(r#"{"type":"Point"}"#)).starts_with("geometry is invalid"));
        let feature = r#"{"type":"Feature","properties":{},"geometry":{"type":"Point","coordinates":[1,2]}}"#;
        assert_eq!(message(&shaped(feature)), "geometry must contain one GeoJSON Geometry");
        assert_eq!(
            message(&shaped(r#"{"type":"GeometryCollection","geometries":[]}"#)),
            "offline region geometry must contain at least one coordinate"
        );
        assert_eq!(message(&shaped("")), "geometry must not be empty");
    }

    #[test]
    fn an_update_checks_only_the_settings_it_sets() {
        let update = |fields| mln_offline_region_update {
            size: size_of::<mln_offline_region_update>() as u32,
            fields,
            metadata: core::ptr::null(),
            metadata_size: 3,
            download_state: 9,
            observed_events: u64::MAX,
        };
        // SAFETY: local updates, whose null metadata is read only when set.
        unsafe {
            assert_eq!(region_update(&update(0)).unwrap(), OfflineRegionUpdate::default());
            for (fields, expected) in [
                (MLN_OFFLINE_REGION_UPDATE_METADATA, "metadata"),
                (MLN_OFFLINE_REGION_UPDATE_DOWNLOAD_STATE, "download state"),
                (MLN_OFFLINE_REGION_UPDATE_OBSERVED_EVENTS, "unknown bits"),
                (1 << 31, "unknown bits"),
            ] {
                let message = region_update(&update(fields)).unwrap_err().message().to_owned();
                assert!(message.contains(expected), "{message}");
            }
        }
    }
}
