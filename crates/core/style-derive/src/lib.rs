//! Derives the stages of a property set from one struct.
//!
//! A layer type keeps its paint properties in one set and its layout
//! properties in another. Each set is a struct with a type parameter for the
//! stage, and each field holds one property at that stage.
//!
//! ```ignore
//! #[derive(Clone, Debug, Default, PartialEq, PropertySet)]
//! #[property_set(paint)]
//! pub struct DotPaintProperties<S: Stage = Transitionable> {
//!     #[property(data_driven, default = 5.0_f32)]
//!     pub dot_radius: S::Of<f32>,
//!     #[property(default = Color::black())]
//!     pub dot_color: S::Of<Color>,
//! }
//! ```
//!
//! # Stages
//!
//! A paint set starts as `Transitionable`, the values the style sets. While
//! it moves from earlier values it is `Transitioning`, and once evaluated at
//! a zoom it is `PossiblyEvaluated`.
//!
//! A layout set starts as `Unevaluated` and is `PossiblyEvaluated` at a zoom.
//!
//! The stage parameter defaults to the first stage, `Transitionable` for
//! paint and `Unevaluated` for layout.
//!
//! # Fields
//!
//! - `S::Of<T>` holds a property whose values evaluate to `T`.
//! - `S::Unevaluated<T>` holds a layout property read only from `Unevaluated`
//!   (not evaluated into buckets). It takes no space at `PossiblyEvaluated`.
//!   Only layout sets have them.
//! - `S::ColorRamp` holds a colour ramp. Only paint sets have them.
//! - `S::Derived<T>` holds a value the style doesn't set. It copies another
//!   paint property, named with `derived_from`, and transitions with that
//!   property's transition options. It takes no space at `Transitionable`.
//!
//! # What the derive writes
//!
//! - a `default_<field>()` function for each property
//! - an implementation of `PaintSet` or `LayoutSet`, with the set's half of
//!   the layer type's property table and a way to reach the field in each
//!   of its slots
//! - `Wire` for the first stage and for `PossiblyEvaluated`
//! - the methods that take the set from one stage to the next
//!
//! The struct also has to derive `Clone`, `Debug`, `Default` and
//! `PartialEq`, because `PaintSet` and `LayoutSet` require them.
//!
//! # Attributes
//!
//! - `#[property_set(paint)]` or `#[property_set(layout)]` on the struct says
//!   which kind of set it is.
//! - `#[property_set(crate = path)]` tells the derive where to find
//!   `mln_style`. Without it, the derive looks for mln-rs-style,
//!   mln-rs-engine or mln-rs among the package's dependencies, in that order.
//! - `#[property(default = expr)]` gives a property's default value. A
//!   colour ramp's default is a `Color`.
//! - `#[property(kind)]` gives the property's kind in the style spec. It is
//!   `constant` unless you name another. The others are `data_driven`,
//!   `integer_zoom` (data-driven, evaluated at the whole zoom level below),
//!   `cross_faded`, `cross_faded_data_driven`, `cross_faded_or_data_driven`
//!   (cross-fades when the value doesn't depend on the feature) and
//!   `color_ramp` (an `S::ColorRamp` field, which needs no kind).
//! - `#[property(derived_from = field)]` names the property that an
//!   `S::Derived<T>` field copies.
//!
//! These describe the property's entry in the table. A derived value has no
//! entry, so it takes none of them.
//!
//! - `#[property(name = "...")]` gives the property's name in the style
//!   spec. Without it, the name is the field's with each `_` turned into a
//!   `-`.
//! - `#[property(interpolated = false)]` or `true` says whether the property
//!   interpolates between zoom levels. Without it, the property follows its
//!   value type.
//! - `#[property(tokens)]`, `#[property(overridable)]` and
//!   `#[property(elevation)]` set the table flags of the same names.
//!
//! A set needs at least one property. It can have at most 256 properties
//! that the style sets, no two with the same name, and at most 64
//! data-driven ones, because `constants_mask` has a bit for each.

#![warn(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
#![cfg_attr(not(test), warn(clippy::unreachable, clippy::print_stdout, clippy::print_stderr))]

use proc_macro::TokenStream;
use proc_macro_crate::{FoundCrate, crate_name};
use proc_macro2::{Span, TokenStream as TokenStream2};
use quote::{format_ident, quote, quote_spanned};
use syn::spanned::Spanned;
use syn::{
    Data, DeriveInput, Error, Expr, Fields, GenericArgument, GenericParam, Ident, LitBool, LitStr, Path, PathArguments,
    Type, parse_macro_input,
};

#[proc_macro_derive(PropertySet, attributes(property_set, property))]
pub fn derive_property_set(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    match parse(&input) {
        Ok(set) => expand(&set).into(),
        Err(error) => error.to_compile_error().into(),
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Scope {
    Paint,
    Layout,
}

impl Scope {
    fn name(self) -> &'static str {
        match self {
            Scope::Paint => "paint",
            Scope::Layout => "layout",
        }
    }

    fn default_stage(self) -> &'static str {
        match self {
            Scope::Paint => "Transitionable",
            Scope::Layout => "Unevaluated",
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Constant,
    DataDriven,
    IntegerZoom,
    CrossFaded,
    CrossFadedDataDriven,
    CrossFadedOrDataDriven,
    ColorRamp,
}

impl Kind {
    const NAMES: [(&str, Kind); 7] = [
        ("constant", Kind::Constant),
        ("data_driven", Kind::DataDriven),
        ("integer_zoom", Kind::IntegerZoom),
        ("cross_faded", Kind::CrossFaded),
        ("cross_faded_data_driven", Kind::CrossFadedDataDriven),
        ("cross_faded_or_data_driven", Kind::CrossFadedOrDataDriven),
        ("color_ramp", Kind::ColorRamp),
    ];

    fn named(ident: &Ident) -> Option<Kind> {
        Kind::NAMES.iter().find(|(name, _)| ident == name).map(|(_, kind)| *kind)
    }

    fn data_driven(self) -> bool {
        matches!(self, Kind::DataDriven | Kind::IntegerZoom | Kind::CrossFadedDataDriven | Kind::CrossFadedOrDataDriven)
    }

    /// The `Evaluated` constructor that evaluates a property of the kind.
    fn constructor(self) -> Ident {
        let name = match self {
            Kind::IntegerZoom => "integer_zoom",
            Kind::CrossFaded => "cross_faded",
            Kind::CrossFadedDataDriven => "cross_faded_per_feature",
            Kind::CrossFadedOrDataDriven => "cross_faded_or_per_feature",
            Kind::Constant | Kind::DataDriven | Kind::ColorRamp => "plain",
        };
        Ident::new(name, Span::call_site())
    }
}

enum FieldType {
    Of(Type),
    MapOf(Type),
    Unevaluated(Type),
    ColorRamp,
    Derived(Type),
}

/// The table flags that `#[property(..)]` sets by name.
const FLAGS: [&str; 3] = ["tokens", "overridable", "elevation"];

struct Property {
    field: Ident,
    /// The style-spec name.
    name: String,
    kind: Kind,
    default: Expr,
    field_type: FieldType,
    source: Option<Ident>,
    /// `tokens`, `overridable` and `elevation`, as given.
    flags: Vec<Ident>,
    interpolated: Option<bool>,
}

struct PropertySet {
    name: Ident,
    scope: Scope,
    krate: TokenStream2,
    properties: Vec<Property>,
}

/// Records `value` in `slot`, or fails at `span` if an earlier attribute
/// already gave it.
fn set_once<T>(slot: &mut Option<T>, value: T, span: Span, what: &str) -> syn::Result<()> {
    if slot.is_some() {
        return Err(Error::new(span, format!("a second {what}")));
    }
    *slot = Some(value);
    Ok(())
}

fn parse(input: &DeriveInput) -> syn::Result<PropertySet> {
    let mut scope = None;
    let mut krate = None;
    for attr in input.attrs.iter().filter(|attr| attr.path().is_ident("property_set")) {
        attr.parse_nested_meta(|meta| {
            let span = meta.path.span();
            if meta.path.is_ident("paint") {
                set_once(&mut scope, Scope::Paint, span, "`paint` or `layout`")
            } else if meta.path.is_ident("layout") {
                set_once(&mut scope, Scope::Layout, span, "`paint` or `layout`")
            } else if meta.path.is_ident("crate") {
                let path: Path = meta.value()?.parse()?;
                set_once(&mut krate, quote! { #path }, span, "`crate`")
            } else {
                Err(meta.error("expected `paint`, `layout` or `crate`"))
            }
        })?;
    }
    let name = input.ident.clone();
    let scope = scope.ok_or_else(|| {
        Error::new_spanned(&name, "a property set needs `#[property_set(paint)]` or `#[property_set(layout)]`")
    })?;
    let krate = match krate {
        Some(krate) => krate,
        None => style_path()?,
    };
    let stage = stage_parameter(input, scope)?;

    let Data::Struct(data) = &input.data else {
        return Err(Error::new_spanned(&name, "a property set is a struct"));
    };
    let Fields::Named(fields) = &data.fields else {
        return Err(Error::new_spanned(&name, "a property set has named fields"));
    };
    let mut properties = Vec::new();
    for field in &fields.named {
        let Some(ident) = field.ident.clone() else { continue };
        properties.push(property(ident, field, &stage, scope)?);
    }
    if properties.is_empty() {
        return Err(Error::new_spanned(&name, "a property set has at least one property"));
    }
    check_sources(&properties)?;
    if let Some(property) = properties.iter().filter(|property| property.kind.data_driven()).nth(64) {
        return Err(Error::new_spanned(&property.field, "a property set has at most 64 data-driven properties"));
    }
    let styled: Vec<&Property> = properties.iter().filter(|property| property.source.is_none()).collect();
    if let Some(property) = styled.get(256) {
        return Err(Error::new_spanned(&property.field, "a property set has at most 256 properties"));
    }
    for (i, property) in styled.iter().enumerate() {
        if styled[..i].iter().any(|other| other.name == property.name) {
            let message = format!("a second property named `{}`", property.name);
            return Err(Error::new_spanned(&property.field, message));
        }
    }
    if scope == Scope::Paint {
        for property in &styled {
            if let Some(base) = property.name.strip_suffix("-transition")
                && styled.iter().any(|other| other.name == base)
            {
                let message = format!("property `{}` collides with `{base}`'s transition", property.name);
                return Err(Error::new_spanned(&property.field, message));
            }
        }
    }
    Ok(PropertySet { name, scope, krate, properties })
}

/// The struct's one type parameter, the stage, with the default stage for its
/// scope.
fn stage_parameter(input: &DeriveInput, scope: Scope) -> syn::Result<Ident> {
    let message = "a property set has one type parameter, the stage: `<S: Stage = Transitionable>` for paint or \
                   `<S: Stage = Unevaluated>` for layout";
    let mut params = input.generics.params.iter();
    let param = match (params.next(), params.next()) {
        (Some(GenericParam::Type(param)), None) => param,
        (_, Some(param)) | (Some(param), None) => return Err(Error::new_spanned(param, message)),
        (None, None) => return Err(Error::new_spanned(&input.ident, message)),
    };
    let expected = scope.default_stage();
    let Some((_, default_ty)) = &param.default else {
        let ident = &param.ident;
        return Err(Error::new_spanned(
            param,
            format!("a {} set's stage parameter needs a default: `<{ident}: Stage = {expected}>`", scope.name()),
        ));
    };
    let matches_expected = matches!(
        default_ty,
        Type::Path(path)
            if path.qself.is_none()
                && path.path.segments.last().is_some_and(|seg| seg.ident == expected && seg.arguments.is_none())
    );
    if !matches_expected {
        return Err(Error::new_spanned(
            default_ty,
            format!("a {} set's stage parameter defaults to `{expected}`", scope.name()),
        ));
    }
    Ok(param.ident.clone())
}

fn property(field: Ident, input: &syn::Field, stage: &Ident, scope: Scope) -> syn::Result<Property> {
    let mut kind = None;
    let mut default = None;
    let mut source = None;
    let mut name = None;
    let mut interpolated = None;
    let mut flags: Vec<Ident> = Vec::new();
    let mut table_attribute = None;
    for attr in input.attrs.iter().filter(|attr| attr.path().is_ident("property")) {
        attr.parse_nested_meta(|meta| {
            let span = meta.path.span();
            if ["name", "interpolated"].iter().chain(&FLAGS).any(|key| meta.path.is_ident(key)) {
                table_attribute.get_or_insert(span);
            }
            if meta.path.is_ident("default") {
                set_once(&mut default, meta.value()?.parse::<Expr>()?, span, "`default`")
            } else if meta.path.is_ident("derived_from") {
                set_once(&mut source, meta.value()?.parse::<Ident>()?, span, "`derived_from`")
            } else if meta.path.is_ident("name") {
                set_once(&mut name, meta.value()?.parse::<LitStr>()?.value(), span, "`name`")
            } else if meta.path.is_ident("interpolated") {
                set_once(&mut interpolated, meta.value()?.parse::<LitBool>()?.value, span, "`interpolated`")
            } else if let Some(flag) = FLAGS.iter().find(|flag| meta.path.is_ident(flag)) {
                if flags.iter().any(|given| given == flag) {
                    return Err(Error::new(span, format!("a second `{flag}`")));
                }
                flags.push(format_ident!("{flag}", span = span));
                Ok(())
            } else if let Some(named) = meta.path.get_ident().and_then(Kind::named) {
                set_once(&mut kind, (named, span), span, "kind")
            } else {
                Err(meta.error(
                    "expected `default`, `derived_from`, `name`, `interpolated`, `tokens`, `overridable`, \
                     `elevation` or a kind: `constant`, `data_driven`, `integer_zoom`, `cross_faded`, \
                     `cross_faded_data_driven`, `cross_faded_or_data_driven` or `color_ramp`",
                ))
            }
        })?;
    }
    let default = default.ok_or_else(|| Error::new_spanned(&field, "a property needs `#[property(default = ..)]`"))?;
    let field_type = field_type(&input.ty, stage)?;
    let kind = match (&field_type, kind) {
        (FieldType::ColorRamp, None | Some((Kind::ColorRamp, _))) => Kind::ColorRamp,
        (FieldType::ColorRamp, Some((_, span))) => {
            return Err(Error::new(span, "an `S::ColorRamp` field is a `color_ramp` property"));
        }
        (_, Some((Kind::ColorRamp, _))) => {
            return Err(Error::new_spanned(&input.ty, "a `color_ramp` property is an `S::ColorRamp` field"));
        }
        (FieldType::Unevaluated(_), None | Some((Kind::Constant, _))) => Kind::Constant,
        (FieldType::Unevaluated(_), Some((_, span))) => {
            return Err(Error::new(span, "an `S::Unevaluated<T>` field is a `constant` property"));
        }
        (_, kind) => kind.map_or(Kind::Constant, |(kind, _)| kind),
    };
    match (&field_type, &source) {
        (FieldType::Derived(_), None) => {
            return Err(Error::new_spanned(&field, "an `S::Derived<T>` field needs `#[property(derived_from = ..)]`"));
        }
        (FieldType::Of(_) | FieldType::MapOf(_) | FieldType::Unevaluated(_) | FieldType::ColorRamp, Some(source)) => {
            return Err(Error::new_spanned(source, "only an `S::Derived<T>` field is derived from another"));
        }
        (FieldType::Derived(_), Some(_)) => {
            if let Some(span) = table_attribute {
                return Err(Error::new(
                    span,
                    "a derived value isn't a style property: it has no `name`, `interpolated`, `tokens`, `overridable` or `elevation`",
                ));
            }
        }
        _ => {}
    }
    match (scope, &field_type) {
        (Scope::Layout, FieldType::MapOf(_)) => {
            return Err(Error::new_spanned(&input.ty, "a keyed map requires paint"));
        }
        (Scope::Layout, FieldType::ColorRamp) => {
            return Err(Error::new_spanned(&input.ty, "a layout set has no `S::ColorRamp` field"));
        }
        (Scope::Layout, FieldType::Derived(_)) => {
            return Err(Error::new_spanned(&input.ty, "a layout set has no `S::Derived<T>` field"));
        }
        (Scope::Paint, FieldType::Unevaluated(_)) => {
            return Err(Error::new_spanned(&input.ty, "a paint set has no `S::Unevaluated<T>` field"));
        }
        _ => {}
    }
    let name = name.unwrap_or_else(|| field.to_string().replace('_', "-"));
    Ok(Property { field, name, kind, default, field_type, source, flags, interpolated })
}

/// What a field's type, `S::Of<T>`, `S::Unevaluated<T>`, `S::ColorRamp` or
/// `S::Derived<T>`, holds.
fn field_type(ty: &Type, stage: &Ident) -> syn::Result<FieldType> {
    let error = || {
        Error::new_spanned(
            ty,
            format!(
                "expected `{stage}::Of<T>`, `{stage}::Unevaluated<T>`, `{stage}::ColorRamp` or `{stage}::Derived<T>`"
            ),
        )
    };
    let Type::Path(path) = ty else { return Err(error()) };
    let segments = &path.path.segments;
    if path.qself.is_some()
        || path.path.leading_colon.is_some()
        || segments.len() != 2
        || segments[0].ident != *stage
        || !segments[0].arguments.is_none()
    {
        return Err(error());
    }
    let last = &segments[1];
    let argument = || match &last.arguments {
        PathArguments::AngleBracketed(arguments) if arguments.args.len() == 1 => match &arguments.args[0] {
            GenericArgument::Type(ty) => Ok(ty.clone()),
            _ => Err(error()),
        },
        _ => Err(error()),
    };
    if last.ident == "Of" {
        Ok(FieldType::Of(argument()?))
    } else if last.ident == "MapOf" {
        Ok(FieldType::MapOf(argument()?))
    } else if last.ident == "Unevaluated" {
        Ok(FieldType::Unevaluated(argument()?))
    } else if last.ident == "Derived" {
        Ok(FieldType::Derived(argument()?))
    } else if last.ident == "ColorRamp" && last.arguments.is_none() {
        Ok(FieldType::ColorRamp)
    } else {
        Err(error())
    }
}

/// Each `derived_from` names an `S::Of<T>` field of the set.
fn check_sources(properties: &[Property]) -> syn::Result<()> {
    for source in properties.iter().filter_map(|property| property.source.as_ref()) {
        match properties.iter().find(|property| property.field == *source) {
            Some(Property { field_type: FieldType::Of(_), .. }) => {}
            Some(_) => return Err(Error::new_spanned(source, "a value is derived from an `S::Of<T>` field")),
            None => return Err(Error::new_spanned(source, format!("no field `{source}` in this set"))),
        }
    }
    Ok(())
}

/// A package that reaches `mln_style`, its library's name, and the path of
/// `mln_style` within that library.
struct StyleSource {
    package: &'static str,
    library: &'static str,
    within: &'static str,
}

/// The path of `mln_style` from the package that derives `PropertySet`: its
/// own dependency on `mln-rs-style`, or the re-export of `mln-rs-engine` or
/// `mln-rs`, by the name the package gives the dependency, or by its
/// library's name where the package doesn't rename it. `::mln_style` where
/// it depends on none of them, which the compiler then reports as a missing
/// crate.
fn style_path() -> syn::Result<TokenStream2> {
    const SOURCES: [StyleSource; 3] = [
        StyleSource { package: "mln-rs-style", library: "mln_style", within: "" },
        StyleSource { package: "mln-rs-engine", library: "mln_engine", within: "::__private::mln_style" },
        StyleSource { package: "mln-rs", library: "mln_rs", within: "::mln_style" },
    ];
    for StyleSource { package, library, within } in SOURCES {
        let name = match crate_name(package) {
            Ok(FoundCrate::Name(name)) if name != package.replace('-', "_") => name,
            Ok(_) => library.to_owned(),
            Err(_) => continue,
        };
        let path: Path = syn::parse_str(&format!("::{name}{within}"))?;
        return Ok(quote! { #path });
    }
    Ok(quote! { ::mln_style })
}

fn expand(set: &PropertySet) -> TokenStream2 {
    let body = match set.scope {
        Scope::Paint => expand_paint(set),
        Scope::Layout => expand_layout(set),
    };
    let krate = &set.krate;
    quote! {
        const _: () = {
            use #krate::property::value::StyleValue as _;
            #body
        };
    }
}

/// The type of a property's values.
fn value_type(krate: &TokenStream2, property: &Property) -> TokenStream2 {
    match &property.field_type {
        FieldType::Of(ty) | FieldType::MapOf(ty) | FieldType::Unevaluated(ty) | FieldType::Derived(ty) => {
            quote! { #ty }
        }
        FieldType::ColorRamp => quote! { #krate::color::Color },
    }
}

fn evaluation(krate: &TokenStream2, property: &Property) -> TokenStream2 {
    let constructor = property.kind.constructor();
    quote! { #krate::property::evaluated::Evaluated::#constructor }
}

fn default_fn(property: &Property) -> Ident {
    format_ident!("default_{}", property.field)
}

/// `default_<field>()` for each property.
fn defaults(krate: &TokenStream2, properties: &[Property]) -> TokenStream2 {
    let defaults = properties.iter().map(|property| {
        let (name, ty, default) = (default_fn(property), value_type(krate, property), &property.default);
        let doc = format!("The default of `{}`.", property.name);
        quote! {
            #[doc = #doc]
            #[must_use]
            pub fn #name() -> #ty {
                #default
            }
        }
    });
    quote! { #(#defaults)* }
}

/// The methods of a stage whose fields each evaluate to a value or one per
/// feature: `value` reads that from a field.
fn evaluated_methods(krate: &TokenStream2, properties: &[&Property], value: &TokenStream2) -> TokenStream2 {
    let (maps, fields): (Vec<&Property>, Vec<&Property>) =
        properties.iter().copied().partition(|p| matches!(p.field_type, FieldType::MapOf(_)));
    let fields: Vec<_> = fields.iter().map(|p| &p.field).collect();
    let maps: Vec<_> = maps.iter().map(|p| &p.field).collect();
    let refs = if fields.is_empty() && maps.is_empty() { format_ident!("_refs") } else { format_ident!("refs") };
    quote! {
        /// The combined dependencies of the values.
        pub fn dependencies(&self) -> #krate::expression::Dependency {
            #krate::expression::Dependency::NONE #(| self.#fields #value.dependencies())* #(| self.#maps.dependencies())*
        }

        /// Adds the global-state keys that the values read to `refs`.
        pub fn collect_global_state_refs(&self, #refs: &mut #krate::collections::VecSet<::std::string::String>) {
            #(self.#maps.collect_global_state_refs(#refs);)*
            #(if let ::core::option::Option::Some(property_refs) = self.#fields #value.global_state_refs() {
                #refs.extend(property_refs.iter().cloned());
            })*
        }

        /// Adds the host functions that the values call to `refs`.
        pub fn collect_host_function_refs(&self, #refs: &mut #krate::collections::VecSet<::std::string::String>) {
            #(self.#maps.collect_host_function_refs(#refs);)*
            #(if let ::core::option::Option::Some(property_refs) = self.#fields #value.host_function_refs() {
                #refs.extend(property_refs.iter().cloned());
            })*
        }
    }
}

/// `constants_mask` of the `PossiblyEvaluated` stage.
fn constants_mask(properties: &[&Property]) -> TokenStream2 {
    let data_driven: Vec<_> =
        properties.iter().filter(|property| property.kind.data_driven()).map(|property| &property.field).collect();
    let bits = 0..data_driven.len() as u32;
    quote! {
        /// Bit i is set when the i-th data-driven property is the same for
        /// every feature.
        #[must_use]
        pub fn constants_mask(&self) -> u64 {
            0 #(| (u64::from(self.#data_driven.is_constant()) << #bits))*
        }
    }
}

/// The paths into `mln_style` that the paint and layout expansions name.
struct Paths {
    stage: TokenStream2,
    dependency: TokenStream2,
    refs: TokenStream2,
    parameters: TokenStream2,
}

impl Paths {
    fn new(krate: &TokenStream2) -> Paths {
        Paths {
            stage: quote! { #krate::property::stage },
            dependency: quote! { #krate::expression::Dependency },
            refs: quote! { #krate::collections::VecSet<::std::string::String> },
            parameters: quote! { #krate::property::evaluation::PropertyEvaluationParameters },
        }
    }
}

/// Each property's field, `Evaluated` constructor and default function, in
/// the set's order.
struct PerProperty<'a> {
    fields: Vec<&'a Ident>,
    evaluations: Vec<TokenStream2>,
    default_fns: Vec<Ident>,
}

impl<'a> PerProperty<'a> {
    fn new(krate: &TokenStream2, properties: &'a [Property]) -> PerProperty<'a> {
        PerProperty {
            fields: properties.iter().map(|property| &property.field).collect(),
            evaluations: properties.iter().map(|property| evaluation(krate, property)).collect(),
            default_fns: properties.iter().map(default_fn).collect(),
        }
    }
}

/// `Wire` for `name<stage>`, which writes `properties` in order.
fn wire(set: &PropertySet, stage: &TokenStream2, properties: &[&Property]) -> TokenStream2 {
    let (krate, name) = (&set.krate, &set.name);
    let wire = quote! { #krate::__private::mln_wire };
    let fields: Vec<_> = properties.iter().map(|property| &property.field).collect();
    quote! {
        #[automatically_derived]
        impl #wire::Wire for #name<#stage> {
            fn write(&self, w: &mut #wire::Writer<'_>) {
                #(#wire::Wire::write(&self.#fields, w);)*
            }

            fn read(r: &mut #wire::Reader<'_>) -> ::core::option::Option<Self> {
                let mut value: Self = ::core::default::Default::default();
                #(#wire::read_into(&mut value.#fields, r)?;)*
                ::core::option::Option::Some(value)
            }
        }
    }
}

/// `TABLE`, `field`, and `field_mut` of `PaintSet` or `LayoutSet`: the set's
/// style properties, and type-erased access to the field of each.
fn table(set: &PropertySet) -> TokenStream2 {
    let krate = &set.krate;
    let table = quote! { #krate::property::table };
    let scope = match set.scope {
        Scope::Paint => format_ident!("paint"),
        Scope::Layout => format_ident!("layout"),
    };
    let styled: Vec<&Property> = set.properties.iter().filter(|property| property.source.is_none()).collect();
    let count = styled.len();
    let mut by_name: Vec<usize> = (0..count).collect();
    by_name.sort_by_key(|&slot| styled[slot].name.as_str());
    let by_name = by_name.iter().map(|&slot| u8::try_from(slot).unwrap_or(u8::MAX));
    let infos = styled.iter().map(|property| {
        let name = &property.name;
        let data_driven = property.kind.data_driven().then(|| quote! { .data_driven() });
        let cross_faded = matches!(property.kind, Kind::CrossFadedDataDriven | Kind::CrossFadedOrDataDriven)
            .then(|| quote! { .cross_faded() });
        let flags = &property.flags;
        let ty = value_type(krate, property);
        let interpolated = property.interpolated.map_or_else(
            || quote! { <#ty as #krate::expression::ValueConverter>::INTERPOLATED },
            |interpolated| quote! { #interpolated },
        );
        quote! {{
            let info = #table::PropertyInfo::#scope(#name) #data_driven #cross_faded #(.#flags())*;
            if #interpolated { info.interpolated() } else { info }
        }}
    });
    let fields = match set.scope {
        Scope::Paint => {
            let transition = quote! { #krate::property::transition::PropertyTransition };
            let read_arms = styled.iter().enumerate().map(|(slot, property)| {
                let field = &property.field;
                quote! { #slot => self.#field.as_property_field(), }
            });
            let write_arms = styled.iter().enumerate().map(|(slot, property)| {
                let field = &property.field;
                quote! { #slot => self.#field.as_property_field_mut(), }
            });
            quote! {
                fn field(&self, slot: usize) -> ::core::option::Option<(&dyn #table::StyleValueField, &#transition)> {
                    ::core::option::Option::Some(match slot {
                        #(#read_arms)*
                        _ => return ::core::option::Option::None,
                    })
                }

                fn field_mut(
                    &mut self,
                    slot: usize,
                ) -> ::core::option::Option<(&mut dyn #table::StyleValueField, &mut #transition)> {
                    ::core::option::Option::Some(match slot {
                        #(#write_arms)*
                        _ => return ::core::option::Option::None,
                    })
                }
            }
        }
        Scope::Layout => {
            let read_arms = styled.iter().enumerate().map(|(slot, property)| {
                let field = &property.field;
                quote! { #slot => &self.#field, }
            });
            let write_arms = styled.iter().enumerate().map(|(slot, property)| {
                let field = &property.field;
                quote! { #slot => &mut self.#field, }
            });
            quote! {
                fn field(&self, slot: usize) -> ::core::option::Option<&dyn #table::StyleValueField> {
                    ::core::option::Option::Some(match slot {
                        #(#read_arms)*
                        _ => return ::core::option::Option::None,
                    })
                }

                fn field_mut(&mut self, slot: usize) -> ::core::option::Option<&mut dyn #table::StyleValueField> {
                    ::core::option::Option::Some(match slot {
                        #(#write_arms)*
                        _ => return ::core::option::Option::None,
                    })
                }
            }
        }
    };
    quote! {
        const TABLE: #table::SetTable = {
            const PROPERTIES: [#table::PropertyInfo; #count] = [#(#infos),*];
            #table::SetTable::new(&PROPERTIES, &[#(#by_name),*])
        };

        #fields
    }
}

fn expand_paint(set: &PropertySet) -> TokenStream2 {
    let (krate, name, properties) = (&set.krate, &set.name, set.properties.as_slice());
    let Paths { stage, dependency, refs, parameters } = Paths::new(krate);
    let PerProperty { fields, evaluations, default_fns } = PerProperty::new(krate, properties);
    let evaluate_fields =
        |reuse: bool| {
            properties.iter().zip(&evaluations).zip(&default_fns).map(|((p, evaluation), default_fn)| {
            let field = &p.field;
            let default = quote! { #name::<#stage::Transitionable>::#default_fn() };
            let value = if matches!(p.field_type, FieldType::MapOf(_)) {
                let previous = if reuse { quote! { Some(&previous.#field) } } else { quote! { None } };
                quote! { self.#field.evaluate_rows(#evaluation, parameters, &#default, #previous) }
            } else if reuse {
                quote! { self.#field.evaluate_with_previous(#evaluation, parameters, #default, &previous.#field) }
            } else {
                quote! { self.#field.evaluate(#evaluation, parameters, #default) }
            };
            quote! { #field: #value }
        }).collect::<Vec<_>>()
        };
    let evaluated = evaluate_fields(false);
    let reused = evaluate_fields(true);
    let transition_parameters = quote! { #krate::property::transition::TransitionParameters };
    let transitioning = quote! { #krate::property::set::TransitioningValue };

    let styled: Vec<&Property> = properties.iter().filter(|property| property.source.is_none()).collect();
    let styled_fields: Vec<_> = styled.iter().map(|property| &property.field).collect();

    let transitioned = properties.iter().map(|property| {
        let field = &property.field;
        if matches!(property.field_type, FieldType::MapOf(_)) {
            return quote! { #field: self.#field.transition_rows(parameters, prior.#field) };
        }
        match &property.source {
            None => quote! { #field: self.#field.transition(parameters, prior.#field) },
            Some(source) => quote_spanned! {source.span()=>
                #field: self.#source.transition(parameters, prior.#field)
            },
        }
    });
    let untransitioned = properties.iter().map(|property| {
        let field = &property.field;
        if matches!(property.field_type, FieldType::MapOf(_)) {
            return quote! { #field: self.#field.untransitioned() };
        }
        let source = property.source.as_ref().unwrap_or(field);
        quote_spanned! {source.span()=> #field: #transitioning::new(self.#source.value.clone()) }
    });

    let all: Vec<&Property> = properties.iter().collect();
    let defaults = defaults(krate, properties);
    let transitioning_methods = evaluated_methods(krate, &all, &quote! { .value() });
    let possibly_evaluated_methods = evaluated_methods(krate, &all, &quote! {});
    let constants_mask = constants_mask(&all);
    let maps = properties.iter().filter(|p| matches!(p.field_type, FieldType::MapOf(_))).map(|p| &p.field);
    let row_transitions = properties.iter().filter(|p| p.kind.data_driven()).map(|p| {
        let field = &p.field;
        if matches!(p.field_type, FieldType::MapOf(_)) {
            quote! { _evaluated.#field.entries.values().any(|v| v.transition_progress().is_some()) }
        } else {
            quote! { _evaluated.#field.transition_progress().is_some() }
        }
    });
    let layout_checks: Vec<_> = properties
        .iter()
        .filter(|p| p.kind.data_driven())
        .map(|p| {
            let field = &p.field;
            if p.kind == Kind::CrossFadedDataDriven {
                quote! { _a.#field.same_for_pattern_layout(&_b.#field) }
            } else {
                quote! { _a.#field.same_for_layout(&_b.#field) }
            }
        })
        .collect();
    let wire_transitionable = wire(set, &quote! { #stage::Transitionable }, &styled);
    let table = table(set);
    let wire_possibly_evaluated = wire(set, &quote! { #stage::PossiblyEvaluated }, &all);

    quote! {
        impl #name<#stage::Transitionable> {
            #defaults

            /// The set's values in transition from `prior`.
            pub fn transitioned(&self, parameters: &#transition_parameters, prior: #name<#stage::Transitioning>) -> #name<#stage::Transitioning> {
                #name { #(#transitioned,)* }
            }

            /// The set's values, with nothing to transition from.
            pub fn untransitioned(&self) -> #name<#stage::Transitioning> {
                #name { #(#untransitioned,)* }
            }

            /// The combined dependencies of the values.
            pub fn dependencies(&self) -> #dependency {
                #dependency::NONE #(| self.#styled_fields.value.dependencies())*
            }
        }

        #[automatically_derived]
        impl #krate::layer::PaintSet for #name<#stage::Transitionable> {
            #table
            type PossiblyEvaluated = #name<#stage::PossiblyEvaluated>;
            type Transitioning = #name<#stage::Transitioning>;

            fn untransitioned(&self) -> Self::Transitioning {
                Self::untransitioned(self)
            }

            fn transitioned(&self, parameters: &#transition_parameters, prior: Self::Transitioning) -> Self::Transitioning {
                Self::transitioned(self, parameters, prior)
            }

            fn evaluate_with_previous(
                transitioning: &mut Self::Transitioning,
                parameters: &#parameters,
                previous: &Self::PossiblyEvaluated,
            ) -> Self::PossiblyEvaluated {
                transitioning.evaluate_with_previous(parameters, previous)
            }

            fn has_transition(transitioning: &Self::Transitioning) -> bool {
                transitioning.has_transition()
            }

            fn dependencies(transitioning: &Self::Transitioning) -> #dependency {
                transitioning.dependencies()
            }

            fn evaluated_dependencies(evaluated: &Self::PossiblyEvaluated) -> #dependency {
                evaluated.dependencies()
            }

            fn constants_mask(evaluated: &Self::PossiblyEvaluated) -> u64 {
                evaluated.constants_mask()
            }

            fn has_same_constants(a: &Self::PossiblyEvaluated, b: &Self::PossiblyEvaluated) -> bool {
                a.constants_mask() == b.constants_mask() #(&& a.#maps.non_constant_keys_eq(&b.#maps))*
            }

            fn has_feature_transition(_evaluated: &Self::PossiblyEvaluated) -> bool {
                false #(|| #row_transitions)*
            }

            fn same_for_layout(_a: &Self::PossiblyEvaluated, _b: &Self::PossiblyEvaluated) -> bool {
                true #(&& #layout_checks)*
            }

            fn collect_evaluated_global_state_refs(evaluated: &Self::PossiblyEvaluated, refs: &mut #refs) {
                #(evaluated.#fields.collect_global_state_refs(refs);)*
            }

            fn collect_evaluated_host_function_refs(evaluated: &Self::PossiblyEvaluated, refs: &mut #refs) {
                #(evaluated.#fields.collect_host_function_refs(refs);)*
            }
        }

        impl #name<#stage::Transitioning> {
            /// Whether a value is still in transition.
            pub fn has_transition(&self) -> bool {
                #(self.#fields.has_transition())||*
            }

            /// Evaluates each property at a zoom.
            pub fn evaluate(&mut self, parameters: &#parameters) -> #name<#stage::PossiblyEvaluated> {
                #name { #(#evaluated,)* }
            }

            /// Evaluates each property, or copies its value from
            /// `previous` where it can't have changed.
            pub fn evaluate_with_previous(&mut self, parameters: &#parameters, previous: &#name<#stage::PossiblyEvaluated>) -> #name<#stage::PossiblyEvaluated> {
                #name { #(#reused,)* }
            }

            #transitioning_methods
        }

        impl #name<#stage::PossiblyEvaluated> {
            #possibly_evaluated_methods
            #constants_mask
        }

        #wire_transitionable
        #wire_possibly_evaluated
    }
}

fn expand_layout(set: &PropertySet) -> TokenStream2 {
    let (krate, name, properties) = (&set.krate, &set.name, set.properties.as_slice());
    let Paths { stage, dependency, refs, parameters } = Paths::new(krate);

    let all: Vec<&Property> = properties.iter().collect();
    let evaluated: Vec<&Property> =
        properties.iter().filter(|property| !matches!(property.field_type, FieldType::Unevaluated(_))).collect();
    let params_ident = if evaluated.is_empty() { format_ident!("_parameters") } else { format_ident!("parameters") };
    let evaluate_fields = properties.iter().map(|property| {
        let field = &property.field;
        if let FieldType::Unevaluated(_) = property.field_type {
            quote! { #field: () }
        } else {
            let evaluation = evaluation(krate, property);
            let default_fn = default_fn(property);
            quote! { #field: self.#field.evaluate(#evaluation, #params_ident, Self::#default_fn()) }
        }
    });

    let defaults = defaults(krate, properties);
    let unevaluated_methods = evaluated_methods(krate, &all, &quote! {});
    let possibly_evaluated_methods = evaluated_methods(krate, &evaluated, &quote! {});
    let constants_mask = constants_mask(&evaluated);
    let wire_unevaluated = wire(set, &quote! { #stage::Unevaluated }, &all);
    let table = table(set);
    let wire_possibly_evaluated = wire(set, &quote! { #stage::PossiblyEvaluated }, &all);

    quote! {
        impl #name<#stage::Unevaluated> {
            #defaults

            /// Evaluates each property at a zoom.
            pub fn evaluate(&self, #params_ident: &#parameters) -> #name<#stage::PossiblyEvaluated> {
                #name { #(#evaluate_fields,)* }
            }

            #unevaluated_methods
        }

        #[automatically_derived]
        impl #krate::layer::LayoutSet for #name<#stage::Unevaluated> {
            #table
            fn dependencies(&self) -> #dependency {
                Self::dependencies(self)
            }

            fn collect_global_state_refs(&self, refs: &mut #refs) {
                Self::collect_global_state_refs(self, refs);
            }

            fn collect_host_function_refs(&self, refs: &mut #refs) {
                Self::collect_host_function_refs(self, refs);
            }
        }

        impl #name<#stage::PossiblyEvaluated> {
            #possibly_evaluated_methods
            #constants_mask
        }

        #wire_unevaluated
        #wire_possibly_evaluated
    }
}

#[cfg(test)]
#[path = "lib_test.rs"]
mod tests;
