use std::time::Duration;

use super::*;
use crate::feature::{PropertyMap, Value};
use crate::property::set::TransitionableValue;
use crate::registry::StyleRegistry;
use crate::style::Style;
use crate::tests::util::StubGeometryTileFeature;
use crate::time::Instant;

fn prop(name: impl Into<Cow<'static, str>>, scope: PropertyScope, default: DynamicDefault) -> DynamicPropertyDesc {
    let transitions = default.default_transitions();
    DynamicPropertyDesc {
        name: name.into(),
        scope,
        data_driven: false,
        default,
        attribute: None,
        paint_lays_out: false,
        resource: None,
        transitions,
    }
}

fn enum_default(variants: &[&'static str], default: u32) -> DynamicDefault {
    DynamicDefault::Enum { variants: variants.iter().copied().map(Cow::Borrowed).collect(), default }
}

fn base_desc(properties: Vec<DynamicPropertyDesc>) -> DynamicLayerDesc {
    DynamicLayerDesc {
        info: LayerTypeInfo::borrowed("test:dynamic", SourceKind::Geometry, true),
        properties,
        reports_content_elevation: false,
    }
}

#[test]
fn validation_rejects_invalid_descriptors() {
    let too_many_props: Vec<DynamicPropertyDesc> = (0..=MAX_DYNAMIC_PROPERTIES)
        .map(|i| prop(format!("p-{i}"), PropertyScope::Layout, DynamicDefault::Float(0.0)))
        .collect();
    let too_many_dd: Vec<DynamicPropertyDesc> = (0..=MAX_DYNAMIC_DATA_DRIVEN_PAINT)
        .map(|i| DynamicPropertyDesc {
            name: Cow::Owned(format!("dd-{i}")),
            scope: PropertyScope::Paint,
            data_driven: true,
            default: DynamicDefault::Float(0.0),
            attribute: None,
            paint_lays_out: false,
            resource: None,
            transitions: true,
        })
        .collect();
    let resource = |scope, default| DynamicPropertyDesc {
        data_driven: true,
        resource: Some(ResourceSpec { usage: ResourceUse::DRAW, kind: 0 }),
        ..prop("model", scope, default)
    };
    let invalid_resource = |reason| DynamicLayerError::InvalidResource { property: "model".to_owned(), reason };

    let cases: [(&str, DynamicLayerDesc, DynamicLayerError); 20] = [
        (
            "empty layer name",
            DynamicLayerDesc {
                info: LayerTypeInfo::borrowed("", SourceKind::None, true),
                properties: vec![],
                reports_content_elevation: false,
            },
            DynamicLayerError::EmptyLayerName,
        ),
        (
            "empty property name",
            base_desc(vec![prop("", PropertyScope::Paint, DynamicDefault::Float(1.0))]),
            DynamicLayerError::EmptyPropertyName,
        ),
        (
            "duplicate property name across scopes",
            base_desc(vec![
                prop("radius", PropertyScope::Paint, DynamicDefault::Float(1.0)),
                prop("radius", PropertyScope::Layout, DynamicDefault::Float(2.0)),
            ]),
            DynamicLayerError::DuplicatePropertyName("radius".to_owned()),
        ),
        (
            "transition name collision",
            base_desc(vec![
                prop("radius", PropertyScope::Paint, DynamicDefault::Float(1.0)),
                prop("radius-transition", PropertyScope::Layout, DynamicDefault::Float(2.0)),
            ]),
            DynamicLayerError::TransitionNameCollision("radius-transition".to_owned()),
        ),
        (
            "too many properties",
            base_desc(too_many_props),
            DynamicLayerError::TooManyProperties(MAX_DYNAMIC_PROPERTIES + 1),
        ),
        (
            "too many data-driven paint properties",
            base_desc(too_many_dd),
            DynamicLayerError::TooManyDataDrivenPaintProperties(MAX_DYNAMIC_DATA_DRIVEN_PAINT + 1),
        ),
        (
            "empty enum variants",
            base_desc(vec![prop("mode", PropertyScope::Paint, enum_default(&[], 0))]),
            DynamicLayerError::EmptyEnumVariants("mode".to_owned()),
        ),
        (
            "duplicate enum variant",
            base_desc(vec![prop("mode", PropertyScope::Paint, enum_default(&["a", "a"], 0))]),
            DynamicLayerError::DuplicateEnumVariant { property: "mode".to_owned(), variant: "a".to_owned() },
        ),
        (
            "enum default out of range",
            base_desc(vec![prop("mode", PropertyScope::Paint, enum_default(&["a", "b"], 2))]),
            DynamicLayerError::InvalidEnumDefault { property: "mode".to_owned(), default: 2, count: 2 },
        ),
        (
            "attribute on non-data-driven property",
            base_desc(vec![DynamicPropertyDesc {
                attribute: Some("a_r"),
                ..prop("radius", PropertyScope::Paint, DynamicDefault::Float(1.0))
            }]),
            DynamicLayerError::InvalidAttribute {
                property: "radius".to_owned(),
                reason: "attributes require a data-driven paint property",
            },
        ),
        (
            "attribute on unsupported type",
            base_desc(vec![DynamicPropertyDesc {
                data_driven: true,
                attribute: Some("a_label"),
                ..prop("label", PropertyScope::Paint, DynamicDefault::String(Cow::Borrowed("x")))
            }]),
            DynamicLayerError::InvalidAttribute {
                property: "label".to_owned(),
                reason: "attributes are not supported on String or LatLng paint properties",
            },
        ),
        (
            "empty attribute name",
            base_desc(vec![DynamicPropertyDesc {
                data_driven: true,
                attribute: Some(""),
                ..prop("radius", PropertyScope::Paint, DynamicDefault::Float(1.0))
            }]),
            DynamicLayerError::InvalidAttribute {
                property: "radius".to_owned(),
                reason: "attribute name must not be empty",
            },
        ),
        (
            "duplicate attribute name",
            base_desc(vec![
                DynamicPropertyDesc {
                    data_driven: true,
                    attribute: Some("a_val"),
                    ..prop("radius", PropertyScope::Paint, DynamicDefault::Float(1.0))
                },
                DynamicPropertyDesc {
                    data_driven: true,
                    attribute: Some("a_val"),
                    ..prop("width", PropertyScope::Paint, DynamicDefault::Float(2.0))
                },
            ]),
            DynamicLayerError::DuplicateAttributeName("a_val".to_owned()),
        ),
        (
            "resource with empty usage",
            base_desc(vec![DynamicPropertyDesc {
                resource: Some(ResourceSpec { usage: ResourceUse::NONE, kind: 0 }),
                ..resource(PropertyScope::Layout, DynamicDefault::String(Cow::Borrowed("")))
            }]),
            invalid_resource("resource properties must name at least one stage"),
        ),
        (
            "resource that isn't a string",
            base_desc(vec![resource(PropertyScope::Layout, DynamicDefault::Float(0.0))]),
            invalid_resource("resource properties hold a URL string"),
        ),
        (
            "data-driven resource in paint",
            base_desc(vec![resource(PropertyScope::Paint, DynamicDefault::String(Cow::Borrowed("")))]),
            invalid_resource("paint resource properties name one file for the layer"),
        ),
        (
            "resource in paint that layout reads",
            base_desc(vec![DynamicPropertyDesc {
                data_driven: false,
                resource: Some(ResourceSpec { usage: ResourceUse::LAYOUT.union(ResourceUse::DRAW), kind: 0 }),
                ..resource(PropertyScope::Paint, DynamicDefault::String(Cow::Borrowed("")))
            }]),
            invalid_resource("only drawing reads a paint resource property"),
        ),
        (
            "resource on a layer without geometry",
            DynamicLayerDesc {
                info: LayerTypeInfo::borrowed("test:dynamic", SourceKind::Raster, true),
                properties: vec![resource(PropertyScope::Layout, DynamicDefault::String(Cow::Borrowed("")))],
                reports_content_elevation: false,
            },
            invalid_resource("layout resource properties need a geometry layer"),
        ),
        (
            "resource with an attribute",
            base_desc(vec![DynamicPropertyDesc {
                attribute: Some("a_model"),
                ..resource(PropertyScope::Layout, DynamicDefault::String(Cow::Borrowed("")))
            }]),
            invalid_resource("resource properties take no attribute and don't lay out paint"),
        ),
        (
            "resource with transitions enabled",
            base_desc(vec![DynamicPropertyDesc {
                data_driven: false,
                transitions: true,
                ..resource(PropertyScope::Paint, DynamicDefault::String(Cow::Borrowed("")))
            }]),
            invalid_resource("resource properties do not support transitions"),
        ),
    ];

    for (label, desc, expected) in cases {
        assert_eq!(DynamicStyleLayerType::new(desc).unwrap_err(), expected, "case: {label}");
    }
}

fn all_types_layer_type() -> DynamicStyleLayerType {
    DynamicStyleLayerType::new(DynamicLayerDesc {
        info: LayerTypeInfo::borrowed("test:all-types", SourceKind::Geometry, true),
        properties: vec![
            DynamicPropertyDesc {
                data_driven: true,
                attribute: Some("a_radius"),
                ..prop("p-float", PropertyScope::Paint, DynamicDefault::Float(4.0))
            },
            prop("p-bool", PropertyScope::Paint, DynamicDefault::Bool(false)),
            DynamicPropertyDesc {
                data_driven: true,
                attribute: Some("a_color"),
                ..prop("p-color", PropertyScope::Paint, DynamicDefault::Color(Color::red()))
            },
            prop("p-vec2", PropertyScope::Paint, DynamicDefault::Vec2([1.0, 2.0])),
            prop("p-latlng", PropertyScope::Paint, DynamicDefault::LatLng(LatLng::new(10.0, 20.0).unwrap())),
            prop("p-rot", PropertyScope::Paint, DynamicDefault::Rotation(Rotation::new(0.0))),
            prop("p-str", PropertyScope::Paint, DynamicDefault::String(Cow::Borrowed("hi"))),
            DynamicPropertyDesc {
                data_driven: true,
                ..prop("p-enum", PropertyScope::Paint, enum_default(&["flat", "raised"], 0))
            },
            DynamicPropertyDesc {
                paint_lays_out: true,
                ..prop("p-layout-paint", PropertyScope::Paint, DynamicDefault::Float(1.0))
            },
            prop("l-size", PropertyScope::Layout, DynamicDefault::Float(8.0)),
        ],
        reports_content_elevation: false,
    })
    .unwrap()
}

fn registry_with(layer_type: &DynamicStyleLayerType) -> Arc<StyleRegistry> {
    let types: [Arc<dyn ErasedStyleLayerType>; 1] = [Arc::new(layer_type.clone())];
    Arc::new(StyleRegistry::new(Functions::with_builtins(), types, [], [], []))
}

#[test]
fn style_json_parsing_serialization_wire_and_layout_diff_work_for_dynamic_layers() {
    let layer_type = all_types_layer_type();
    let registry = registry_with(&layer_type);
    let style_json = r##"{
        "version": 8,
        "sources": {},
        "layers": [{
            "id": "dyn-1",
            "type": "test:all-types",
            "source": "src",
            "layout": { "l-size": 12 },
            "paint": {
                "p-float": 10,
                "p-float-transition": { "duration": 200 },
                "p-bool": true,
                "p-color": "#00ff00",
                "p-vec2": [3, 4],
                "p-latlng": [45, -122],
                "p-rot": 90,
                "p-str": "hello",
                "p-enum": "raised"
            }
        }]
    }"##;
    let style = Style::from_json(&registry, style_json).unwrap();
    let layer = style.layer("dyn-1").unwrap();
    let dyn_style = DynamicLayerStyle::recover(layer.style()).unwrap();
    assert_eq!(dyn_style.dynamic_type().info().name, "test:all-types");
    assert_eq!(layer_type.resolve("p-float"), Some((PropertyScope::Paint, 0, false)));
    assert_eq!(layer_type.resolve("l-size"), Some((PropertyScope::Layout, 0, false)));

    // Property readback & serialization.
    assert_ne!(dyn_style.property("p-float").kind(), Kind::Undefined);
    assert_ne!(dyn_style.property("p-float-transition").kind(), Kind::Undefined);
    assert_eq!(dyn_style.property("unknown").kind(), Kind::Undefined);

    let mut serialized = ValueObject::new();
    dyn_style.serialize_properties(&mut serialized);
    let Some(Value::Object(paint_obj)) = serialized.get("paint") else {
        panic!("expected serialized paint object");
    };
    assert!(paint_obj.contains_key("p-float"));
    assert!(paint_obj.contains_key("p-float-transition"));
    assert!(paint_obj.contains_key("p-enum"));
    let Some(Value::Object(layout_obj)) = serialized.get("layout") else {
        panic!("expected serialized layout object");
    };
    assert!(layout_obj.contains_key("l-size"));

    // copy_without_paint resets paint while preserving layout.
    let no_paint = dyn_style.copy_without_paint("dyn-copy");
    let no_paint_dyn = DynamicLayerStyle::recover(&no_paint).unwrap();
    assert_eq!(no_paint_dyn.base.id, "dyn-copy");
    assert_eq!(no_paint_dyn.property("p-float").kind(), Kind::Undefined);
    assert_ne!(no_paint_dyn.property("l-size").kind(), Kind::Undefined);

    // Wire roundtrip.
    let mut w = Writer::new();
    dyn_style.write(&mut w);
    let bytes = w.finish().unwrap();
    let mut r = Reader::new(&bytes);
    let decoded = layer_type.read_style(&mut r).unwrap();
    let decoded_dyn = DynamicLayerStyle::recover(&decoded).unwrap();
    assert_eq!(decoded_dyn.layout, dyn_style.layout);
    assert_eq!(decoded_dyn.paint, dyn_style.paint);

    // Invalid enum constant is rejected.
    let bad_enum = r#"{
        "version": 8,
        "sources": {},
        "layers": [{
            "id": "dyn-bad",
            "type": "test:all-types",
            "source": "src",
            "paint": { "p-enum": "invalid-variant" }
        }]
    }"#;
    let bad_style = Style::from_json(&registry, bad_enum).unwrap();
    let bad_layer = bad_style.layer("dyn-bad").unwrap();
    assert_eq!(bad_layer.style().property("p-enum").kind(), Kind::Undefined);

    // layout_difference reacts to layout, data-driven paint, and paint_lays_out, not plain paint.
    let mut updated = layer.clone();
    assert!(updated.set_property("p-bool", &Convertible::from(&serde_json::json!(false)), None).is_none());
    assert!(!dyn_style.layout_difference(updated.style().as_ref()));

    assert!(updated.set_property("p-layout-paint", &Convertible::from(&serde_json::json!(5.0)), None).is_none());
    assert!(dyn_style.layout_difference(updated.style().as_ref()));

    let mut dd_updated = layer.clone();
    assert!(dd_updated.set_property("p-float", &Convertible::from(&serde_json::json!(["get", "r"])), None).is_none());
    assert!(dyn_style.layout_difference(dd_updated.style().as_ref()));

    // The source and the source layer are what the tiles lay out.
    for (name, value) in [("source", "other"), ("source-layer", "water")] {
        let mut moved = layer.clone();
        assert!(moved.set_property(name, &Convertible::from(&serde_json::json!(value)), None).is_none());
        assert!(dyn_style.layout_difference(moved.style().as_ref()), "{name}");
    }

    // Scope mismatches are rejected for dynamic layer properties too.
    let mut scoped = layer.clone();
    assert!(
        scoped
            .set_property("p-bool", &Convertible::from(&serde_json::json!(false)), Some(PropertyScope::Layout))
            .is_some()
    );
    assert!(
        scoped
            .set_property(
                "p-float-transition",
                &Convertible::from(&serde_json::json!({"duration": 100})),
                Some(PropertyScope::Layout),
            )
            .is_some()
    );
    assert!(
        scoped
            .set_property("l-size", &Convertible::from(&serde_json::json!(12.0)), Some(PropertyScope::Paint))
            .is_some()
    );
    assert!(
        scoped
            .set_property("p-bool", &Convertible::from(&serde_json::json!(false)), Some(PropertyScope::Paint))
            .is_none()
    );
    assert!(
        scoped
            .set_property("l-size", &Convertible::from(&serde_json::json!(12.0)), Some(PropertyScope::Layout))
            .is_none()
    );
}

fn eval_params(now: Instant) -> PropertyEvaluationParameters {
    PropertyEvaluationParameters { now: Some(now), ..PropertyEvaluationParameters::new(0.0) }
}

#[test]
fn a_string_property_says_where_its_url_comes_from() {
    let desc = DynamicPropertyDesc {
        data_driven: true,
        ..prop("model", PropertyScope::Paint, DynamicDefault::String(Cow::Borrowed("")))
    };
    let functions = Arc::new(Functions::with_builtins());
    let origin = |json: serde_json::Value| {
        DynamicPropertyValue::convert(&desc, &Convertible::from(&json), &functions).unwrap().url_origin()
    };
    assert_eq!(origin(serde_json::json!(["get", "url"])), UrlOrigin::TileData);
    assert_eq!(origin(serde_json::json!("car.glb")), UrlOrigin::Style);
    assert_eq!(origin(serde_json::json!(["match", ["get", "kind"], "car", "car.glb", "truck.glb"])), UrlOrigin::Style);
}

#[test]
fn a_paint_resource_switches_urls_at_once_and_cant_follow_the_camera() {
    let layer_type = DynamicStyleLayerType::new(DynamicLayerDesc {
        info: LayerTypeInfo::borrowed("test:paint-resource", SourceKind::None, true),
        properties: vec![DynamicPropertyDesc {
            resource: Some(ResourceSpec { usage: ResourceUse::DRAW, kind: 3 }),
            ..prop("model", PropertyScope::Paint, DynamicDefault::String(Cow::Borrowed("")))
        }],
        reports_content_elevation: false,
    })
    .unwrap();
    let registry = registry_with(&layer_type);
    let style_of = |model: &str| {
        let json = format!(
            r#"{{"version": 8, "sources": {{}}, "transition": {{"duration": 1000}},
                "layers": [{{"id": "l", "type": "test:paint-resource", "paint": {{"model": {model}}}}}]}}"#
        );
        DynamicLayerStyle::recover(Style::from_json(&registry, &json).unwrap().layer("l").unwrap().style()).unwrap()
    };

    let t0 = Instant::now();
    let parameters = TransitionParameters {
        now: Some(t0),
        transition: PropertyTransition::with_duration(Duration::from_millis(1000)),
        easing: None,
        global_state_change: None,
    };
    let car = style_of(r#""car.glb""#);
    let truck = style_of(r#"["step", ["zoom"], "truck.glb", 10, "car.glb"]"#);
    let mut transitioned = truck.transitioned_paint(&parameters, car.untransitioned_paint());
    assert!(!transitioned.has_transition(), "the URL switches at once");
    let evaluated = transitioned.evaluate_with_previous(
        &layer_type,
        &eval_params(t0 + Duration::from_millis(1)),
        &layer_type.default_evaluated_paint(),
    );
    assert_eq!(evaluated.get(0).and_then(DynamicEvaluated::uniform_str), Some("truck.glb"));

    let pitched = style_of(r#"["case", [">", ["pitch"], 30], "car.glb", "truck.glb"]"#);
    assert_eq!(
        pitched.paint[0],
        DynamicTransitionable::String(TransitionableValue::default()),
        "camera URLs are refused"
    );
}

#[test]
fn transitions_constants_mask_and_feature_evaluation_use_held_clock() {
    let layer_type = all_types_layer_type();
    let registry = registry_with(&layer_type);
    let json_a = r##"{
        "version": 8,
        "sources": {},
        "layers": [{
            "id": "l",
            "type": "test:all-types",
            "source": "s",
            "paint": {
                "p-float": 0,
                "p-float-transition": { "duration": 1000 },
                "p-color": "#ff0000",
                "p-enum": ["get", "mode"]
            }
        }]
    }"##;
    let json_b = r#"{
        "version": 8,
        "sources": {},
        "layers": [{
            "id": "l",
            "type": "test:all-types",
            "source": "s",
            "paint": {
                "p-float": 100,
                "p-float-transition": { "duration": 1000 },
                "p-color": ["get", "color"],
                "p-enum": ["get", "mode"]
            }
        }]
    }"#;
    let style_a =
        DynamicLayerStyle::recover(Style::from_json(&registry, json_a).unwrap().layer("l").unwrap().style()).unwrap();
    let style_b =
        DynamicLayerStyle::recover(Style::from_json(&registry, json_b).unwrap().layer("l").unwrap().style()).unwrap();

    let t0 = Instant::now();
    let default_eval = layer_type.default_evaluated_paint();
    let mut uneval = style_a.untransitioned_paint();
    let eval_t0 = uneval.evaluate_with_previous(&layer_type, &eval_params(t0), &default_eval);
    assert_eq!(eval_t0.get(0).and_then(DynamicEvaluated::uniform_float), Some(0.0));
    // p-float (dd bit 0) constant, p-color (dd bit 1) constant, p-enum (dd bit 2) data-driven.
    assert_eq!(eval_t0.constants_mask(&layer_type), 0b011);

    let trans_params = TransitionParameters {
        now: Some(t0),
        transition: PropertyTransition::with_duration(Duration::from_millis(1000)),
        easing: None,
        global_state_change: None,
    };
    let mut transitioned = style_b.transitioned_paint(&trans_params, uneval);
    assert!(transitioned.has_transition());

    // Midpoint at t0 + 500ms -> ~50.0.
    let eval_mid =
        transitioned.evaluate_with_previous(&layer_type, &eval_params(t0 + Duration::from_millis(500)), &eval_t0);
    let mid_float = eval_mid.get(0).and_then(DynamicEvaluated::uniform_float).unwrap();
    assert!((mid_float - 50.0).abs() < 1.0, "expected midpoint near 50, got {mid_float}");
    // p-color is now data-driven so only bit 0 (p-float) is constant.
    assert_eq!(eval_mid.constants_mask(&layer_type), 0b001);

    // End of transition at t0 + 1000ms -> 100.0 and no active transition.
    let eval_end =
        transitioned.evaluate_with_previous(&layer_type, &eval_params(t0 + Duration::from_millis(1000)), &eval_mid);
    assert_eq!(eval_end.get(0).and_then(DynamicEvaluated::uniform_float), Some(100.0));
    assert!(!transitioned.has_transition());

    // Feature evaluation of p-enum: known variant resolves to index, unknown falls back to default (0).
    let mut props_known = PropertyMap::new();
    props_known.insert("mode".to_owned(), Value::String("raised".to_owned()));
    let f_known = StubGeometryTileFeature::new(props_known);
    let ctx_known = EvaluationContext::with_zoom_feature(0.0, Some(&f_known));
    let variants = ["flat", "raised"];
    assert_eq!(eval_end.get(7).and_then(|v| v.evaluate_enum_index(&ctx_known, &variants, 0)), Some(1));

    let mut props_bad = PropertyMap::new();
    props_bad.insert("mode".to_owned(), Value::String("bogus".to_owned()));
    let f_bad = StubGeometryTileFeature::new(props_bad);
    let ctx_bad = EvaluationContext::with_zoom_feature(0.0, Some(&f_bad));
    assert_eq!(eval_end.get(7).and_then(|v| v.evaluate_enum_index(&ctx_bad, &variants, 0)), Some(0));
}

#[test]
fn transitions_disabled_snaps_immediately_and_reports_content_elevation() {
    let layer_type = DynamicStyleLayerType::new(DynamicLayerDesc {
        info: LayerTypeInfo::borrowed("test:snap-and-elev", SourceKind::Geometry, true),
        properties: vec![
            DynamicPropertyDesc {
                name: Cow::Borrowed("snap-val"),
                scope: PropertyScope::Paint,
                data_driven: false,
                default: DynamicDefault::Float(0.0),
                attribute: None,
                paint_lays_out: false,
                resource: None,
                transitions: false,
            },
            DynamicPropertyDesc {
                name: Cow::Borrowed("smooth-val"),
                scope: PropertyScope::Paint,
                data_driven: false,
                default: DynamicDefault::Float(0.0),
                attribute: None,
                paint_lays_out: false,
                resource: None,
                transitions: true,
            },
        ],
        reports_content_elevation: true,
    })
    .unwrap();
    let registry = registry_with(&layer_type);
    let style_a = Style::from_json(
        &registry,
        r#"{"version":8,"sources":{},"layers":[{"id":"l","type":"test:snap-and-elev","source":"s","paint":{"snap-val":0,"smooth-val":0}}]}"#,
    )
    .unwrap();
    let style_b = Style::from_json(
        &registry,
        r#"{"version":8,"sources":{},"layers":[{"id":"l","type":"test:snap-and-elev","source":"s","paint":{"snap-val":100,"smooth-val":100}}]}"#,
    )
    .unwrap();
    let layer_a = style_a.layer("l").unwrap();
    assert!(layer_a.style().reports_bucket_elevation());

    let dyn_a = DynamicLayerStyle::recover(layer_a.style()).unwrap();
    let dyn_b = DynamicLayerStyle::recover(style_b.layer("l").unwrap().style()).unwrap();

    let t0 = Instant::now();
    let default_eval = layer_type.default_evaluated_paint();
    let mut uneval = dyn_a.untransitioned_paint();
    let eval_t0 = uneval.evaluate_with_previous(&layer_type, &eval_params(t0), &default_eval);

    let trans_params = TransitionParameters {
        now: Some(t0),
        transition: PropertyTransition::with_duration(Duration::from_millis(1000)),
        easing: None,
        global_state_change: None,
    };
    let mut transitioned = dyn_b.transitioned_paint(&trans_params, uneval);
    let eval_mid =
        transitioned.evaluate_with_previous(&layer_type, &eval_params(t0 + Duration::from_millis(500)), &eval_t0);
    // `snap-val` has transitions: false, so it snaps to 100 immediately.
    assert_eq!(eval_mid.get(0).and_then(DynamicEvaluated::uniform_float), Some(100.0));
    // `smooth-val` interpolates to ~50 at midpoint.
    let smooth_mid = eval_mid.get(1).and_then(DynamicEvaluated::uniform_float).unwrap();
    assert!((smooth_mid - 50.0).abs() < 1.0, "expected midpoint near 50, got {smooth_mid}");
}
