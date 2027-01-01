use proc_macro2::{Literal, TokenStream};
use quote::{format_ident, quote};

use crate::defaults::const_default;
use crate::rust::{file, tokens};
use crate::spec::{LayerSpec, Property, Scope};
use crate::types::{
    EvaluatedType, camelize, evaluated_type, imports_for, is_color_ramp, is_data_driven, screaming_snake, snake,
};

/// Evaluation category of a property.
#[derive(Clone, Copy, PartialEq, Eq)]
enum PropKind {
    Constant,
    DataDriven,
    CrossFaded,
    CrossFadedDataDriven,
    CrossFadedOrDataDriven,
    ColorRamp,
}

fn prop_kind(property: &Property, scope: Scope) -> PropKind {
    if is_color_ramp(property) {
        return PropKind::ColorRamp;
    }
    match scope {
        Scope::Layout if is_data_driven(property) => PropKind::DataDriven,
        Scope::Layout => PropKind::Constant,
        Scope::Paint => match property.property_type() {
            Some("data-driven") => PropKind::DataDriven,
            Some("cross-faded-data-driven") if evaluated_type(property) == EvaluatedType::Image => {
                PropKind::CrossFadedDataDriven
            }
            Some("cross-faded-data-driven") => PropKind::CrossFadedOrDataDriven,
            Some("cross-faded") => PropKind::CrossFaded,
            _ => PropKind::Constant,
        },
    }
}

/// Layout properties read only from `LayoutValues` (not evaluated into buckets).
const UNEVALUATED_LAYOUT: [&str; 1] = ["symbol-collision-groups"];

/// Enum types that fall back to variant 0 for unknown strings.
const UNKNOWN_FALLBACK_ENUMS: [&str; 2] = ["FillExtrusionRoofShapeType", "FillExtrusionRoofOrientationType"];

fn unqualified_name(property: &Property) -> &str {
    property.name.rsplit_once(':').map_or(property.name.as_str(), |(_, u)| u)
}

/// Layer types and scopes whose unevaluated values have a typed view: those
/// that something reads other than by the schema.
const STYLE_VIEWS: [(&str, Scope); 10] = [
    ("circle", Scope::Layout),
    ("fill", Scope::Layout),
    ("fill", Scope::Paint),
    ("fill-extrusion", Scope::Layout),
    ("fill-extrusion", Scope::Paint),
    ("heatmap", Scope::Layout),
    ("line", Scope::Layout),
    ("line", Scope::Paint),
    ("symbol", Scope::Layout),
    ("symbol", Scope::Paint),
];

/// The names of the `PropertyFlags` of a property.
fn property_flags(property: &Property, scope: Scope) -> Vec<&'static str> {
    let kind = prop_kind(property, scope);
    let mut flags = match kind {
        PropKind::DataDriven => vec!["DATA_DRIVEN"],
        PropKind::CrossFaded => vec!["CROSS_FADED"],
        PropKind::CrossFadedDataDriven => vec!["DATA_DRIVEN", "CROSS_FADED"],
        PropKind::CrossFadedOrDataDriven => vec!["DATA_DRIVEN", "CROSS_FADED_OR_DATA_DRIVEN"],
        PropKind::Constant | PropKind::ColorRamp => Vec::new(),
    };
    if property.flag("tokens") {
        flags.push("TOKENS");
    }
    if property.flag("overridable") {
        flags.push("OVERRIDABLE");
    }
    if property.interpolated() {
        flags.push("INTERPOLATED");
    }
    if property.expression_parameter("elevation") {
        flags.push("ELEVATION");
    }
    if scope == Scope::Paint && kind != PropKind::ColorRamp {
        flags.push("TRANSITIONS");
    }
    if property.flag("keyed") {
        flags.extend(["IS_MAP", "PAINT_ROWS_MAP"]);
    }
    if is_unevaluated(property, scope) {
        flags.push("UNEVALUATED");
    }
    if evaluated_type(property).enum_type().is_some_and(|name| UNKNOWN_FALLBACK_ENUMS.contains(&name)) {
        flags.push("UNKNOWN_ENUM_FALLBACK");
    }
    flags
}

fn is_unevaluated(property: &Property, scope: Scope) -> bool {
    scope == Scope::Layout && UNEVALUATED_LAYOUT.contains(&unqualified_name(property))
}

/// The `PropertySpec` constructor call for a property, adding what it names
/// of `crate::property` to `uses`.
fn property_spec_tokens(property: &Property, scope: Scope, uses: &mut Vec<&'static str>) -> TokenStream {
    let name = &property.name;
    let t = evaluated_type(property);
    let constructor = if is_color_ramp(property) {
        uses.extend(["ConstDefault", "ValueKind"]);
        let scope = format_ident!("{}", scope.name());
        quote! { PropertySpec::#scope(#name, ValueKind::ColorRamp, ConstDefault::ColorRamp) }
    } else if let Some(enum_type) = t.enum_type() {
        let enum_type = format_ident!("{enum_type}");
        if matches!(t, EvaluatedType::Vector(_)) {
            quote! { PropertySpec::layout_enum_vec(#name, #enum_type::SPEC) }
        } else {
            let constructor = format_ident!("{}_enum", scope.name());
            let default = property.default().and_then(serde_json::Value::as_str).unwrap_or("undefined");
            let default = format_ident!("{}", camelize(default));
            quote! { PropertySpec::#constructor(#name, #enum_type::#default as u16, #enum_type::SPEC) }
        }
    } else {
        uses.extend(["ConstDefault", "Scalar", "ValueKind"]);
        let (scope, kind) = (format_ident!("{}", scope.name()), format_ident!("{}", t.value_kind()));
        let default = const_default(property);
        quote! { PropertySpec::#scope(#name, ValueKind::#kind, #default) }
    };
    let with_experimental = (t.enum_type() == Some("FillExtrusionRoofShapeType")).then(|| {
        quote! { .with_experimental_enum_from(FillExtrusionRoofShapeType::SideHipped as u8) }
    });
    let flags = property_flags(property, scope).into_iter().map(|flag| format_ident!("{flag}"));
    let with_flags =
        flags.map(|flag| quote! { PropertyFlags::#flag }).reduce(|a, b| quote! { #a.union(#b) }).map(|flags| {
            uses.push("PropertyFlags");
            quote! { .with_flags(#flags) }
        });
    quote! { #constructor #with_experimental #with_flags }
}

/// The getter of a property on its scope's view of evaluated values, adding
/// what it names of `crate::property` to `uses`.
fn evaluated_getter(property: &Property, scope: Scope, uses: &mut Vec<&'static str>) -> TokenStream {
    let t = evaluated_type(property);
    let ty = tokens(&t.rust());
    let slot = slot_path(property, scope);
    let value = quote! { self.values.slot(#slot) };
    let mut view = |view: &'static str, ty: &TokenStream| {
        uses.push(view);
        let view = format_ident!("{view}");
        (quote! { #view<'a, #ty> }, quote! { #view::new(#value) })
    };
    let (returns, body) = match (prop_kind(property, scope), &t) {
        (PropKind::ColorRamp, _) => {
            uses.push("ColorRampRef");
            (quote! { ColorRampRef<'a> }, quote! { ColorRampRef::from_eval(#value) })
        }
        _ if property.flag("keyed") => view("PropMapView", &ty),
        (PropKind::CrossFaded | PropKind::CrossFadedDataDriven | PropKind::CrossFadedOrDataDriven, _) => {
            view("CrossFaded", &ty)
        }
        (PropKind::DataDriven, _) => view("DataDriven", &ty),
        (PropKind::Constant, EvaluatedType::Vector(element)) if element.enum_type().is_some() => {
            view("EnumVecView", &tokens(&element.rust()))
        }
        (PropKind::Constant, t) if t.is_copy() => (ty, quote! { #value.uniform_copy() }),
        (PropKind::Constant, _) => (quote! { &'a #ty }, quote! { #value.uniform_ref() }),
    };
    let field = format_ident!("{}", snake(unqualified_name(property)));
    quote! {
        #[inline]
        #[must_use]
        pub fn #field(self) -> #returns {
            #body
        }
    }
}

fn slot_path(property: &Property, scope: Scope) -> TokenStream {
    let module = format_ident!("{}_slots", scope.name());
    let slot = format_ident!("{}", screaming_snake(unqualified_name(property)));
    quote! { #module::#slot }
}

/// A `Copy` view named `name` of `values`, a set of property values, with
/// `getters`.
fn view_tokens(name: &str, doc: &str, values: &TokenStream, getters: &[TokenStream]) -> TokenStream {
    let name = format_ident!("{name}");
    quote! {
        #[doc = #doc]
        #[derive(Clone, Copy, Debug)]
        pub struct #name<'a> {
            values: &'a #values,
        }

        impl<'a> #name<'a> {
            #[inline]
            #[must_use]
            pub const fn new(values: &'a #values) -> Self {
                Self { values }
            }

            #[inline]
            #[must_use]
            pub const fn raw(self) -> &'a #values {
                self.values
            }

            #(#getters)*
        }
    }
}

/// The view of a scope's unevaluated values, if one is read.
fn style_view(layer: &LayerSpec, scope: Scope, uses: &mut Vec<&'static str>) -> Option<TokenStream> {
    if !STYLE_VIEWS.contains(&(layer.kind.as_str(), scope)) {
        return None;
    }
    let values = if scope == Scope::Paint { "PaintValues" } else { "LayoutValues" };
    uses.extend(["PropValue", values]);
    let getters: Vec<TokenStream> = layer
        .properties(scope)
        .iter()
        .map(|property| {
            let doc = format!(" The style value of `{}`.", property.name);
            let field = format_ident!("{}", snake(unqualified_name(property)));
            let slot = slot_path(property, scope);
            quote! {
                #[doc = #doc]
                #[inline]
                #[must_use]
                pub fn #field(self) -> &'a PropValue {
                    self.values.slot(#slot)
                }
            }
        })
        .collect();
    let values = format_ident!("{values}");
    Some(view_tokens(
        &format!("{}{}Style", camelize(&layer.kind), camelize(scope.name())),
        &format!(" Zero-cost typed view of a {} layer's unevaluated {} properties.", layer.kind, scope.name()),
        &quote! { #values },
        &getters,
    ))
}

/// A scope's slots, schema and views, adding what they name of
/// `crate::property` to `uses`.
fn emit_scope(layer: &LayerSpec, scope: Scope, uses: &mut Vec<&'static str>) -> TokenStream {
    let properties = layer.properties(scope);
    let scope_name = scope.name();
    let slots_mod = format_ident!("{scope_name}_slots");
    uses.extend(["EvaluatedProperties", "PropertySetSchema", "PropertySpec"]);

    let mut slot_consts = Vec::new();
    let mut specs = Vec::new();
    let mut getters = Vec::new();
    for (index, property) in properties.iter().enumerate() {
        let slot = format_ident!("{}", screaming_snake(unqualified_name(property)));
        let index = Literal::usize_unsuffixed(index);
        slot_consts.push(quote! { pub const #slot: usize = #index; });
        specs.push(property_spec_tokens(property, scope, uses));
        if !is_unevaluated(property, scope) {
            getters.push(evaluated_getter(property, scope, uses));
        }
    }
    if scope == Scope::Paint && properties.iter().any(|property| property.name == "line-width") {
        uses.extend(["ConstDefault", "DataDriven", "PropertyFlags", "Scalar", "ValueKind"]);
        let index = Literal::usize_unsuffixed(properties.len());
        slot_consts.push(quote! { pub const LINE_FLOOR_WIDTH: usize = #index; });
        specs.push(quote! {
            PropertySpec::paint("line-floor-width", ValueKind::Float, ConstDefault::Value(Scalar::Float(1.0_f32)))
                .with_derived_from(#slots_mod::LINE_WIDTH as u8)
                .with_flags(
                    PropertyFlags::DATA_DRIVEN
                        .union(PropertyFlags::INTEGER_ZOOM)
                        .union(PropertyFlags::INTERPOLATED)
                        .union(PropertyFlags::TRANSITIONS)
                )
        });
        getters.push(quote! {
            /// `line-width` at the integer zoom below.
            #[inline]
            #[must_use]
            pub fn line_floor_width(self) -> DataDriven<'a, f32> {
                DataDriven::new(self.values.slot(#slots_mod::LINE_FLOOR_WIDTH))
            }
        });
    }

    let mut by_name: Vec<usize> = (0..properties.len()).collect();
    by_name.sort_by_key(|&slot| properties[slot].name.as_str());
    let by_name_count = Literal::usize_unsuffixed(by_name.len());
    let by_name = by_name.iter().map(|&slot| Literal::u8_unsuffixed(u8::try_from(slot).expect("<= 256 props")));
    let count = Literal::usize_unsuffixed(specs.len());

    let prefix = format!("{}_{}", screaming_snake(&layer.kind), scope_name.to_ascii_uppercase());
    let properties_static = format_ident!("{prefix}_PROPERTIES");
    let by_name_static = format_ident!("{prefix}_BY_NAME");
    let schema_static = format_ident!("{prefix}_SCHEMA");
    let evaluated_view = view_tokens(
        &format!("{}{}", camelize(&layer.kind), camelize(scope_name)),
        &format!(" Zero-cost typed view of a {} layer's evaluated {scope_name} properties.", layer.kind),
        &quote! { EvaluatedProperties },
        &getters,
    );
    let style_view = style_view(layer, scope, uses);
    quote! {
        pub mod #slots_mod {
            #(#slot_consts)*
        }

        pub(crate) static #properties_static: [PropertySpec; #count] = [
            #(#specs,)*
        ];

        pub(crate) static #by_name_static: [u8; #by_name_count] = [#(#by_name),*];

        pub static #schema_static: PropertySetSchema =
            crate::static_property_set_schema!(&#properties_static, &#by_name_static);

        #evaluated_view
        #style_view
    }
}

fn json_value_tokens(value: &serde_json::Value) -> TokenStream {
    match value {
        serde_json::Value::Null => quote! { mln_wire::json::Value::Null },
        serde_json::Value::Bool(b) => quote! { mln_wire::json::Value::Bool(#b) },
        serde_json::Value::Number(n) => {
            if let Some(u) = n.as_u64() {
                quote! { mln_wire::json::Value::Uint(#u) }
            } else if let Some(i) = n.as_i64() {
                quote! { mln_wire::json::Value::Int(#i) }
            } else {
                let d = n.as_f64().expect("finite float");
                quote! { mln_wire::json::Value::Double(#d) }
            }
        }
        serde_json::Value::String(s) => quote! { mln_wire::json::Value::String(#s.to_owned()) },
        serde_json::Value::Array(items) => {
            let items = items.iter().map(json_value_tokens);
            quote! { mln_wire::json::Value::Array(vec![#(#items),*]) }
        }
        serde_json::Value::Object(map) => {
            let entries = map.iter().map(|(k, v)| {
                let v = json_value_tokens(v);
                quote! { (#k.to_owned(), #v) }
            });
            quote! { mln_wire::json::Value::Object(mln_wire::json::Object::from_pairs(vec![#(#entries),*])) }
        }
    }
}

/// `heatmap-color`'s default, cached once and returned as a zero-cost `Copy`
/// `ColorRampRef<'static>`.
fn default_heatmap_color(property: &Property) -> TokenStream {
    let default = property.default().expect("heatmap-color has a default");
    assert!(default.is_array(), "heatmap-color's default is not an array");
    let default = json_value_tokens(default);
    quote! {
        /// The default `heatmap-color`.
        #[must_use]
        #[expect(clippy::expect_used, reason = "the generated style-spec default always converts")]
        pub fn default_heatmap_color() -> ColorRampRef<'static> {
            static DEFAULT: OnceLock<Arc<Expr>> = OnceLock::new();
            let expr = DEFAULT.get_or_init(|| {
                let mut error = Error::default();
                let raw_value = #default;
                parse_color_ramp_expr(&Convertible::from(&raw_value), &mut error, &Functions::with_builtins())
                    .expect("the heatmap-color default converts")
            });
            ColorRampRef::new(Some(expr))
        }
    }
}

pub(crate) fn emit(layer: &LayerSpec) -> String {
    let mut uses = Vec::new();
    let layout = (!layer.layout_properties.is_empty()).then(|| emit_scope(layer, Scope::Layout, &mut uses));
    let paint = emit_scope(layer, Scope::Paint, &mut uses);
    let heatmap_color = layer.paint_properties.iter().find(|p| p.name == "heatmap-color").map(default_heatmap_color);

    let mut imports: Vec<String> = uses.iter().map(|name| format!("crate::property::{name}")).collect();
    imports.extend(imports_for(layer.paint_properties.iter().chain(&layer.layout_properties)));
    if heatmap_color.is_some() {
        imports.extend(
            [
                "std::sync::Arc",
                "std::sync::OnceLock",
                "crate::conversion::Convertible",
                "crate::conversion::Error",
                "crate::expression::Expr",
                "crate::expression::Functions",
                "crate::property::convert::parse_color_ramp_expr",
            ]
            .map(str::to_owned),
        );
    }
    file(imports, &quote! { #layout #paint #heatmap_color })
}

/// The row of the spec table for `property`, a call of the constructors in
/// `table_test.rs`.
fn spec_row(property: &Property, scope: Scope) -> TokenStream {
    let (scope, name) = (format_ident!("{}", scope.name()), &property.name);
    let flags = [
        ("data_driven", is_data_driven(property)),
        ("tokens", property.flag("tokens")),
        ("overridable", property.flag("overridable")),
        ("cross_faded", property.property_type() == Some("cross-faded-data-driven")),
        ("interpolated", property.interpolated()),
        ("elevation", property.expression_parameter("elevation")),
    ];
    let flags = flags.iter().filter(|(_, set)| *set).map(|(flag, _)| format_ident!("{flag}"));
    quote! { #scope(#name) #(.#flags())* }
}

pub(crate) fn emit_spec_tables(layers: &[LayerSpec], light: &[Property], sky: &[Property]) -> String {
    let mut imports = ["super::SpecTable", "super::layout", "super::paint"].map(str::to_owned).to_vec();
    imports.extend(["crate::light::LIGHT_SCHEMA", "crate::sky::SKY_SCHEMA"].map(str::to_owned));
    imports.push("crate::property::PropertySetSchema".to_owned());
    let mut tables: Vec<TokenStream> = layers
        .iter()
        .map(|layer| {
            let module = format!("{}_layer", layer.kind.replace('-', "_"));
            imports.push(format!("crate::layers::{module}"));
            let (kind, module) = (&layer.kind, format_ident!("{module}"));
            let paint = layer.paint_properties.iter().map(|p| spec_row(p, Scope::Paint));
            let rows = paint.chain(layer.layout_properties.iter().map(|p| spec_row(p, Scope::Layout)));
            quote! { (#kind, &#module::SCHEMA.paint, &#module::SCHEMA.layout, &[#(#rows),*]) }
        })
        .collect();
    for (name, schema, properties) in [("light", "LIGHT_SCHEMA", light), ("sky", "SKY_SCHEMA", sky)] {
        let schema = format_ident!("{schema}");
        let rows = properties.iter().map(|p| spec_row(p, Scope::Paint));
        tables.push(quote! { (#name, &#schema, &PropertySetSchema::EMPTY, &[#(#rows),*]) });
    }
    let count = Literal::usize_unsuffixed(tables.len());
    file(imports, &quote! { pub(super) static SPEC_TABLES: [SpecTable; #count] = [#(#tables),*]; })
}
