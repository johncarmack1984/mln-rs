//! `query.h`: the features that a render session drew or loaded, and the
//! clusters of its clustered GeoJSON sources.

use std::sync::Arc;

use ::mln_runtime::{RenderedQueryGeometry, RenderedQueryOptions, SourceQueryOptions};
use mln_builtins::sources::Page;
use mln_engine::geo::ScreenCoordinate;
use mln_style::expression::Functions;
use mln_style::filter::Filter;

use crate::abi::{self, Fields};
use crate::buffer::LentText;
use crate::completion::CompletionValue;
use crate::error::Error;
use crate::generated::abi::{KNOWN_RENDERED_FEATURE_QUERY_OPTION_FIELDS, KNOWN_SOURCE_FEATURE_QUERY_OPTION_FIELDS};
use crate::generated::types::{
    MLN_CLUSTER_FEATURE_KIND_CHILDREN, MLN_CLUSTER_FEATURE_KIND_LEAVES, MLN_RENDERED_FEATURE_QUERY_OPTION_FILTER,
    MLN_RENDERED_FEATURE_QUERY_OPTION_LAYER_IDS, MLN_RENDERED_QUERY_GEOMETRY_TYPE_BOX,
    MLN_RENDERED_QUERY_GEOMETRY_TYPE_LINE_STRING, MLN_RENDERED_QUERY_GEOMETRY_TYPE_POINT,
    MLN_SOURCE_FEATURE_QUERY_OPTION_FILTER, MLN_SOURCE_FEATURE_QUERY_OPTION_SOURCE_LAYER_IDS, mln_buffer_view,
    mln_cluster_feature_selection, mln_completion, mln_diagnostic, mln_json_value, mln_map, mln_rendered_feature,
    mln_rendered_feature_query_options, mln_rendered_query_geometry, mln_screen_point, mln_source_feature,
    mln_source_feature_query_options, mln_status,
};
use crate::{buffer, map, parse_thread};

fn point(point: mln_screen_point) -> ScreenCoordinate {
    ScreenCoordinate::new(point.x, point.y)
}

/// The runtime's form of a caller's query geometry. The runtime checks its
/// points.
///
/// # Safety
///
/// `geometry` is null or points to a readable struct of the size it
/// declares, whose line string points are valid.
unsafe fn geometry(geometry: *const mln_rendered_query_geometry) -> Result<RenderedQueryGeometry, Error> {
    // SAFETY: the caller's contract.
    let geometry = unsafe { abi::read_sized(geometry) }?;
    // SAFETY: each arm reads the member that `type_` names.
    Ok(unsafe {
        match geometry.type_ {
            MLN_RENDERED_QUERY_GEOMETRY_TYPE_POINT => RenderedQueryGeometry::Point(point(geometry.data.point)),
            MLN_RENDERED_QUERY_GEOMETRY_TYPE_BOX => {
                let screen_box = geometry.data.box_;
                RenderedQueryGeometry::Box { min: point(screen_box.min), max: point(screen_box.max) }
            }
            MLN_RENDERED_QUERY_GEOMETRY_TYPE_LINE_STRING => {
                let line = geometry.data.line_string;
                if line.point_count == 0 {
                    return Err(Error::invalid_argument("query line string must contain points"));
                }
                if line.points.is_null() {
                    return Err(Error::invalid_argument("query line string points must not be null"));
                }
                // SAFETY: non-null, and the caller's contract.
                let points = core::slice::from_raw_parts(line.points, line.point_count);
                RenderedQueryGeometry::LineString(points.iter().copied().map(point).collect())
            }
            _ => return Err(Error::invalid_argument("rendered query geometry type is invalid")),
        }
    })
}

/// The texts of `count` views at `views`, which `name` names.
///
/// # Safety
///
/// `views` is null or points to `count` readable views, each valid for
/// [`buffer::text`].
unsafe fn texts(views: *const mln_buffer_view, count: usize, name: &str) -> Result<Vec<String>, Error> {
    if count == 0 {
        return Ok(Vec::new());
    }
    if views.is_null() {
        return Err(Error::invalid_argument(format!("{name} must not be null")));
    }
    // SAFETY: non-null, and the caller's contract.
    let views = unsafe { core::slice::from_raw_parts(views, count) };
    views
        .iter()
        .map(|view| {
            if view.data.is_null() && view.size != 0 {
                return Err(Error::invalid_argument(format!("{name} has a view without bytes")));
            }
            // SAFETY: the caller's contract.
            unsafe { buffer::text(*view, name) }.map(str::to_owned)
        })
        .collect()
}

/// The filter that a caller's JSON names, parsed against `functions` on the
/// parse thread.
///
/// # Safety
///
/// As for [`buffer::json_value_embedded`].
unsafe fn filter(value: mln_json_value, functions: &Arc<Functions>) -> Result<Filter, Error> {
    // SAFETY: the caller's contract.
    let input = unsafe { buffer::json_value_embedded(value, "query filter") }?;
    let functions = Arc::clone(functions);
    parse_thread::run(move || {
        let document = buffer::parse_json(input, "query filter")?;
        let mut error = mln_style::conversion::Error::default();
        mln_style::filter::convert_filter(&mln_style::conversion::Convertible::from(&document), &functions, &mut error)
            .ok_or_else(|| Error::invalid_argument(format!("query filter is invalid: {}", error.message)))
    })?
}

/// The options that `options` names, its filter parsed against `functions`.
///
/// # Safety
///
/// `options` is null or points to a readable struct of the size it
/// declares, whose views are valid.
unsafe fn rendered_options(
    options: *const mln_rendered_feature_query_options,
    functions: &Arc<Functions>,
) -> Result<RenderedQueryOptions, Error> {
    if options.is_null() {
        return Ok(RenderedQueryOptions::default());
    }
    // SAFETY: non-null, and the caller's contract.
    let raw = unsafe { abi::read_sized_uninit(options) }?;
    let ptr = raw.as_ptr();
    // SAFETY: `size` covers `fields`, and each masked member is read only when
    // its `fields` bit is set so callers may leave omitted members uninitialized.
    let fields = Fields::new(
        unsafe { core::ptr::addr_of!((*ptr).fields).read() },
        KNOWN_RENDERED_FEATURE_QUERY_OPTION_FIELDS,
        "mln_rendered_feature_query_options.fields",
    )?;
    let layer_ids = fields
        .has(MLN_RENDERED_FEATURE_QUERY_OPTION_LAYER_IDS)
        .then(|| unsafe {
            texts(
                core::ptr::addr_of!((*ptr).layer_ids).read(),
                core::ptr::addr_of!((*ptr).layer_id_count).read(),
                "query layer IDs",
            )
        })
        .transpose()?;
    let filter = fields
        .has(MLN_RENDERED_FEATURE_QUERY_OPTION_FILTER)
        .then(|| unsafe { filter(core::ptr::addr_of!((*ptr).filter).read(), functions) })
        .transpose()?;
    Ok(RenderedQueryOptions::new(layer_ids, filter))
}

/// The options that `options` names, its filter parsed against `functions`.
///
/// # Safety
///
/// `options` is null or points to a readable struct of the size it
/// declares, whose views are valid.
unsafe fn source_options(
    options: *const mln_source_feature_query_options,
    functions: &Arc<Functions>,
) -> Result<SourceQueryOptions, Error> {
    if options.is_null() {
        return Ok(SourceQueryOptions::default());
    }
    // SAFETY: non-null, and the caller's contract.
    let raw = unsafe { abi::read_sized_uninit(options) }?;
    let ptr = raw.as_ptr();
    // SAFETY: `size` covers `fields`, and each masked member is read only when
    // its `fields` bit is set.
    let fields = Fields::new(
        unsafe { core::ptr::addr_of!((*ptr).fields).read() },
        KNOWN_SOURCE_FEATURE_QUERY_OPTION_FIELDS,
        "mln_source_feature_query_options.fields",
    )?;
    let source_layers = fields
        .has(MLN_SOURCE_FEATURE_QUERY_OPTION_SOURCE_LAYER_IDS)
        .then(|| unsafe {
            texts(
                core::ptr::addr_of!((*ptr).source_layer_ids).read(),
                core::ptr::addr_of!((*ptr).source_layer_id_count).read(),
                "query source layer IDs",
            )
        })
        .transpose()?;
    let filter = fields
        .has(MLN_SOURCE_FEATURE_QUERY_OPTION_FILTER)
        .then(|| unsafe { filter(core::ptr::addr_of!((*ptr).filter).read(), functions) })
        .transpose()?;
    Ok(SourceQueryOptions::new(source_layers, filter))
}

/// A source ID that a query names, which must not be empty.
///
/// # Safety
///
/// As for [`buffer::text`].
unsafe fn source_id(view: mln_buffer_view) -> Result<String, Error> {
    // SAFETY: the caller's contract.
    let source_id = unsafe { buffer::text(view, "source_id") }?;
    if source_id.is_empty() {
        return Err(Error::invalid_argument("source_id must not be empty"));
    }
    Ok(source_id.to_owned())
}

fn feature_json(feature: &mln_engine::tile::feature::Feature) -> LentText {
    LentText::new(&mln_style::feature::geojson::feature_to_string(&feature.to_geojson_feature()))
}

/// The texts of rendered features, which their result lends.
struct RenderedFeatures(Vec<[LentText; 5]>);

impl RenderedFeatures {
    fn new(features: &[mln_engine::tile::feature::Feature]) -> Self {
        Self(
            features
                .iter()
                .map(|feature| {
                    let state = if feature.state.is_empty() {
                        LentText::default()
                    } else {
                        let state = mln_style::feature::Value::Object(feature.state.clone());
                        LentText::new(&mln_style::conversion::value_to_json(&state).to_string())
                    };
                    [
                        feature_json(feature),
                        LentText::new(&feature.layer),
                        LentText::new(&feature.source),
                        LentText::new(&feature.source_layer),
                        state,
                    ]
                })
                .collect(),
        )
    }
}

impl CompletionValue for RenderedFeatures {
    type Item = mln_rendered_feature;

    fn lend<R>(&self, f: impl FnOnce(&[mln_rendered_feature]) -> R) -> R {
        let items: Vec<_> = self
            .0
            .iter()
            .map(|[feature, layer_id, source_id, source_layer_id, state]| mln_rendered_feature {
                feature: feature.view(),
                layer_id: layer_id.view(),
                source_id: source_id.view(),
                source_layer_id: source_layer_id.view(),
                state: state.view(),
            })
            .collect();
        f(&items)
    }
}

/// The texts of source features, which their result lends.
struct SourceFeatures(Vec<[LentText; 2]>);

impl CompletionValue for SourceFeatures {
    type Item = mln_source_feature;

    fn lend<R>(&self, f: impl FnOnce(&[mln_source_feature]) -> R) -> R {
        let items: Vec<_> = self
            .0
            .iter()
            .map(|[feature, source_layer_id]| mln_source_feature {
                feature: feature.view(),
                source_layer_id: source_layer_id.view(),
            })
            .collect();
        f(&items)
    }
}

fn feature_collection(features: &[mln_style::feature::Feature<f64>]) -> LentText {
    LentText::new(&mln_style::feature::geojson::feature_collection_to_string(features))
}

/// `mln_map_query_rendered_features()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_map_query_rendered_features(
    map: mln_map,
    geometry: *const mln_rendered_query_geometry,
    options: *const mln_rendered_feature_query_options,
    completion: *const mln_completion,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        let functions = Arc::clone(map::resolve(map)?.map.registry().functions());
        // SAFETY: the caller's contract.
        let (geometry, options) = unsafe { (self::geometry(geometry)?, rendered_options(options, &functions)?) };
        // SAFETY: the caller's contract.
        unsafe {
            map::query(
                map,
                completion,
                |session, reply| session.query_rendered_features(geometry, options, reply),
                |features| RenderedFeatures::new(&features),
            )
        }
    })
}

/// `mln_map_query_source_features()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_map_query_source_features(
    map: mln_map,
    source_id: mln_buffer_view,
    options: *const mln_source_feature_query_options,
    completion: *const mln_completion,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        let functions = Arc::clone(map::resolve(map)?.map.registry().functions());
        // SAFETY: the caller's contract.
        let (source_id, options) = unsafe { (self::source_id(source_id)?, source_options(options, &functions)?) };
        // SAFETY: the caller's contract.
        unsafe {
            map::query(
                map,
                completion,
                |session, reply| session.query_source_features(source_id, options, reply),
                |features| {
                    SourceFeatures(
                        features
                            .iter()
                            .map(|feature| [feature_json(feature), LentText::new(&feature.source_layer)])
                            .collect(),
                    )
                },
            )
        }
    })
}

/// `mln_map_get_cluster_features()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_map_get_cluster_features(
    map: mln_map,
    source_id: mln_buffer_view,
    cluster_id: u32,
    selection: *const mln_cluster_feature_selection,
    completion: *const mln_completion,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        // SAFETY: the caller's contract.
        let source_id = unsafe { self::source_id(source_id) }?;
        // SAFETY: the caller's contract.
        let selection = unsafe { abi::read_sized(selection) }?;
        let leaves = match selection.kind {
            MLN_CLUSTER_FEATURE_KIND_CHILDREN => None,
            // SAFETY: the kind names this member, which the caller's contract
            // initializes.
            MLN_CLUSTER_FEATURE_KIND_LEAVES => Some(unsafe { selection.data.leaves }),
            kind => return Err(Error::invalid_argument(format!("cluster feature kind {kind} is invalid"))),
        };
        // SAFETY: the caller's contract.
        unsafe {
            map::query(
                map,
                completion,
                move |session, reply| match leaves {
                    None => session.cluster_children(source_id, cluster_id, reply),
                    Some(page) => session.cluster_leaves(
                        source_id,
                        cluster_id,
                        Page { limit: page.limit, offset: page.offset },
                        reply,
                    ),
                },
                |features| feature_collection(&features),
            )
        }
    })
}

/// `mln_map_get_cluster_expansion_zoom()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_map_get_cluster_expansion_zoom(
    map: mln_map,
    source_id: mln_buffer_view,
    cluster_id: u32,
    completion: *const mln_completion,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        // SAFETY: the caller's contract.
        let source_id = unsafe { self::source_id(source_id) }?;
        // SAFETY: the caller's contract.
        unsafe {
            map::query(
                map,
                completion,
                |map: &::mln_runtime::Map, reply| map.cluster_expansion_zoom(source_id, cluster_id, reply),
                u32::from,
            )
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generated::types::{
        MLN_STATUS_INVALID_ARGUMENT, mln_rendered_query_geometry_data, mln_screen_box, mln_screen_line_string,
    };

    fn view(text: &'static str) -> mln_buffer_view {
        mln_buffer_view { data: text.as_ptr().cast(), size: text.len() }
    }

    fn query_geometry(kind: u32, data: mln_rendered_query_geometry_data) -> mln_rendered_query_geometry {
        mln_rendered_query_geometry { size: size_of::<mln_rendered_query_geometry>() as u32, type_: kind, data }
    }

    fn message(result: Result<impl Sized, Error>) -> String {
        let error = result.err().unwrap();
        assert_eq!(error.status(), MLN_STATUS_INVALID_ARGUMENT);
        error.message().to_owned()
    }

    #[test]
    fn cluster_feature_collections_have_no_bounding_box() {
        let json = |features: &[mln_style::feature::Feature<f64>]| {
            let collection = feature_collection(features);
            // SAFETY: the view of a live `LentText`.
            unsafe { buffer::text(collection.view(), "collection") }.unwrap().to_owned()
        };
        assert_eq!(json(&[]), r#"{"type":"FeatureCollection","features":[]}"#);
        let point = mln_style::feature::Feature {
            geometry: Some(geo_types::Geometry::Point(geo_types::Point::new(1.0, 2.0))),
            ..mln_style::feature::Feature::default()
        };
        assert_eq!(
            json(&[point]),
            r#"{"type":"FeatureCollection","features":[{"type":"Feature","geometry":{"type":"Point","coordinates":[1.0,2.0]},"properties":{}}]}"#
        );
    }

    #[test]
    fn geometries_become_the_runtimes() {
        let min = mln_screen_point { x: 1.0, y: 2.0 };
        let max = mln_screen_point { x: 3.0, y: 4.0 };
        let points = [min, max];
        // SAFETY: local geometries, whose points outlive the calls.
        unsafe {
            let screen_box = query_geometry(
                MLN_RENDERED_QUERY_GEOMETRY_TYPE_BOX,
                mln_rendered_query_geometry_data { box_: mln_screen_box { min, max } },
            );
            assert_eq!(
                geometry(&raw const screen_box).unwrap(),
                RenderedQueryGeometry::Box { min: point(min), max: point(max) }
            );
            let line = query_geometry(
                MLN_RENDERED_QUERY_GEOMETRY_TYPE_LINE_STRING,
                mln_rendered_query_geometry_data {
                    line_string: mln_screen_line_string { points: points.as_ptr(), point_count: 2 },
                },
            );
            assert_eq!(
                geometry(&raw const line).unwrap(),
                RenderedQueryGeometry::LineString(vec![point(min), point(max)])
            );
            let empty = query_geometry(
                MLN_RENDERED_QUERY_GEOMETRY_TYPE_LINE_STRING,
                mln_rendered_query_geometry_data {
                    line_string: mln_screen_line_string { points: points.as_ptr(), point_count: 0 },
                },
            );
            assert!(message(geometry(&raw const empty)).contains("must contain points"));
            let unknown = query_geometry(9, mln_rendered_query_geometry_data { point: min });
            assert!(message(geometry(&raw const unknown)).contains("geometry type is invalid"));
        }
    }

    #[test]
    fn options_name_layers_and_parse_filters() {
        let layers = [view("circles")];
        let mut options = mln_rendered_feature_query_options {
            size: size_of::<mln_rendered_feature_query_options>() as u32,
            fields: MLN_RENDERED_FEATURE_QUERY_OPTION_LAYER_IDS | MLN_RENDERED_FEATURE_QUERY_OPTION_FILTER,
            layer_ids: layers.as_ptr(),
            layer_id_count: 1,
            filter: buffer::json_text(r#"["==",["get","kind"],"a"]"#),
        };
        let functions = Functions::with_builtins();
        // SAFETY: local options, whose views outlive the calls.
        unsafe {
            let parsed = rendered_options(&raw const options, &functions).unwrap();
            assert_eq!(parsed.layer_ids, Some(vec!["circles".to_owned()]));
            assert!(parsed.filter.is_some());
            // Wire-encoded filter works identically.
            let wire_bytes = mln_wire::json::to_wire(&mln_wire::json!(["==", ["get", "kind"], "a"]));
            options.filter = buffer::json_wire(&wire_bytes);
            assert!(rendered_options(&raw const options, &functions).unwrap().filter.is_some());
            options.fields = MLN_RENDERED_FEATURE_QUERY_OPTION_LAYER_IDS;
            assert!(rendered_options(&raw const options, &functions).unwrap().filter.is_none());
            options.fields = MLN_RENDERED_FEATURE_QUERY_OPTION_LAYER_IDS | MLN_RENDERED_FEATURE_QUERY_OPTION_FILTER;
            options.filter = buffer::json_text(r#"["=="#);
            assert!(message(rendered_options(&raw const options, &functions)).contains("query filter"));
            options.fields = MLN_RENDERED_FEATURE_QUERY_OPTION_LAYER_IDS;
            options.layer_ids = core::ptr::null();
            message(rendered_options(&raw const options, &functions));
            let no_bytes = [mln_buffer_view { data: core::ptr::null(), size: 1 }];
            options.layer_ids = no_bytes.as_ptr();
            message(rendered_options(&raw const options, &functions));
            assert!(rendered_options(core::ptr::null(), &functions).unwrap().layer_ids.is_none());
            assert_eq!(message(source_id(view(""))), "source_id must not be empty");
        }
    }

    #[test]
    fn omitted_query_options_are_never_materialized() {
        let functions = Functions::with_builtins();
        let mut raw_rendered = core::mem::MaybeUninit::<mln_rendered_feature_query_options>::uninit();
        let ptr = raw_rendered.as_mut_ptr();
        // SAFETY: initialize only `size` and `fields = 0`, leaving `layer_ids`,
        // `layer_id_count`, and `filter` uninitialized.
        unsafe {
            core::ptr::addr_of_mut!((*ptr).size).write(size_of::<mln_rendered_feature_query_options>() as u32);
            core::ptr::addr_of_mut!((*ptr).fields).write(0);
            let parsed = rendered_options(raw_rendered.as_ptr(), &functions).unwrap();
            assert!(parsed.layer_ids.is_none());
            assert!(parsed.filter.is_none());
        }

        let mut raw_source = core::mem::MaybeUninit::<mln_source_feature_query_options>::uninit();
        let ptr = raw_source.as_mut_ptr();
        // SAFETY: initialize only `size` and `fields = 0`, leaving omitted members uninitialized.
        unsafe {
            core::ptr::addr_of_mut!((*ptr).size).write(size_of::<mln_source_feature_query_options>() as u32);
            core::ptr::addr_of_mut!((*ptr).fields).write(0);
            assert!(source_options(raw_source.as_ptr(), &functions).is_ok());
        }
    }
}
