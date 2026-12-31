//! `#[derive(Wire)]` for `mln_wire`: a struct's fields in order, or an
//! enum's variant index and then its fields.
//!
//! Attributes:
//!
//! - `#[wire(bound = "...")]` on the type replaces the `T: Wire` bound that
//!   each type parameter gets otherwise.
//! - `#[wire(crate = path)]` on the type names the `mln_wire` crate by
//!   `path`, for a macro that derives `Wire` in a crate it doesn't know.
//!   Without it, the impl names `mln_wire` through the first of the
//!   deriving package's dependencies that reaches it: `mln-rs-wire` itself,
//!   `mln-rs-engine` or `mln-rs`, under the name the package gives it.
//! - `#[wire(default)]` on a struct that implements `Default` reads it into
//!   its default, one field after another. A struct literal of the fields
//!   read drops those read so far at each place reading can fail, which
//!   for a struct of many fields compiles to much more code.
//!   Skipped fields keep the struct's default, unless they set their own `default`.
//! - `#[wire(with = "path")]` on a field writes it with `path::write(&field,
//!   writer)` and reads it with `path::read(reader)`.
//! - `#[wire(skip)]` on a field leaves it out; it reads as its `Default`, or
//!   with `#[wire(skip, default = "path")]` as what `path()` returns.
//!
//! Repeating an attribute on a field, or combining ones that conflict, is a compile error.

#![warn(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
#![cfg_attr(not(test), warn(clippy::unreachable, clippy::print_stdout, clippy::print_stderr))]

use proc_macro::TokenStream;
use proc_macro_crate::{FoundCrate, crate_name};
use proc_macro2::{Ident, Span, TokenStream as TokenStream2};
use quote::{format_ident, quote};
use syn::{Data, DeriveInput, Fields, Index, LitStr, Path, WherePredicate, parse_macro_input, parse_quote};

#[proc_macro_derive(Wire, attributes(wire))]
pub fn derive_wire(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    match expand(&input) {
        Ok(tokens) => tokens.into(),
        Err(error) => error.to_compile_error().into(),
    }
}

/// How to write and read a field.
enum FieldMode {
    /// With the field type's own `Wire` impl.
    Wire,
    /// With the `write` and `read` functions at this path.
    With(Path),
    /// The field is never written.
    /// When reading, `default` provides its value, if given.
    Skip { default: Option<Path> },
}

fn field_mode(attrs: &[syn::Attribute]) -> syn::Result<FieldMode> {
    let mut with: Option<Path> = None;
    let mut skip = false;
    let mut default: Option<Path> = None;
    for attr in attrs.iter().filter(|attr| attr.path().is_ident("wire")) {
        attr.parse_nested_meta(|meta| {
            let repeated = if meta.path.is_ident("with") {
                with.replace(meta.value()?.parse::<LitStr>()?.parse()?).is_some()
            } else if meta.path.is_ident("skip") {
                std::mem::replace(&mut skip, true)
            } else if meta.path.is_ident("default") {
                default.replace(meta.value()?.parse::<LitStr>()?.parse()?).is_some()
            } else {
                return Err(meta.error("expected `with`, `skip` or `default`"));
            };
            if repeated { Err(meta.error("repeated attribute")) } else { Ok(()) }
        })?;
    }
    match (with, skip, default) {
        (None, false, None) => Ok(FieldMode::Wire),
        (Some(with), false, None) => Ok(FieldMode::With(with)),
        (None, true, default) => Ok(FieldMode::Skip { default }),
        (Some(with), true, _) => Err(syn::Error::new_spanned(with, "`with` has no effect on a field with `skip`")),
        (_, false, Some(default)) => Err(syn::Error::new_spanned(default, "`default` has no effect without `skip`")),
    }
}

#[derive(Default)]
struct ContainerAttrs {
    bound: Option<Vec<WherePredicate>>,
    default: bool,
    krate: Option<Path>,
}

fn container_attrs(attrs: &[syn::Attribute]) -> syn::Result<ContainerAttrs> {
    let mut result = ContainerAttrs::default();
    for attr in attrs.iter().filter(|attr| attr.path().is_ident("wire")) {
        attr.parse_nested_meta(|meta| {
            if meta.path.is_ident("default") {
                result.default = true;
                Ok(())
            } else if meta.path.is_ident("crate") {
                result.krate = Some(meta.value()?.parse()?);
                Ok(())
            } else if meta.path.is_ident("bound") {
                let bound: LitStr = meta.value()?.parse()?;
                let predicates = if bound.value().trim().is_empty() {
                    Vec::new()
                } else {
                    bound
                        .parse_with(syn::punctuated::Punctuated::<WherePredicate, syn::Token![,]>::parse_terminated)?
                        .into_iter()
                        .collect()
                };
                result.bound = Some(predicates);
                Ok(())
            } else {
                Err(meta.error("expected `bound`, `crate` or `default`"))
            }
        })?;
    }
    Ok(result)
}

/// The path of `mln_wire` from the package that derives `Wire`: its own
/// dependency on `mln-rs-wire`, or the re-export of `mln-rs-engine` or
/// `mln-rs`. `::mln_wire` where it depends on none of them, which the
/// compiler then reports as a missing crate.
fn wire_path() -> syn::Result<TokenStream2> {
    // Each package, its library's name and the path of `mln_wire` in it.
    const PATHS: [(&str, &str, &str); 3] = [
        ("mln-rs-wire", "mln_wire", ""),
        ("mln-rs-engine", "mln_engine", "::__private::mln_wire"),
        ("mln-rs", "mln_rs", "::mln_engine::__private::mln_wire"),
    ];
    for (package, library, rest) in PATHS {
        let name = match crate_name(package) {
            // Not `crate`, which the package's tests and examples can't
            // name it by.
            Ok(FoundCrate::Itself) => library.to_owned(),
            Ok(FoundCrate::Name(name)) => name,
            Err(_) => continue,
        };
        let path: Path = syn::parse_str(&format!("::{name}{rest}"))?;
        return Ok(quote! { #path });
    }
    Ok(quote! { ::mln_wire })
}

/// How a field is written, given an expression that borrows it.
fn write_field(wire: &TokenStream2, mode: &FieldMode, field: &TokenStream2) -> TokenStream2 {
    match mode {
        FieldMode::Wire => quote! { #wire::Wire::write(#field, w); },
        FieldMode::With(path) => quote! { #path::write(#field, w); },
        FieldMode::Skip { .. } => quote! {},
    }
}

/// How a field is read: an expression of its value.
fn read_field(wire: &TokenStream2, mode: &FieldMode) -> TokenStream2 {
    match mode {
        FieldMode::Wire => quote! { #wire::Wire::read(r)? },
        FieldMode::With(path) => quote! { #path::read(r)? },
        FieldMode::Skip { default: Some(default) } => quote! { #default() },
        FieldMode::Skip { default: None } => quote! { ::core::default::Default::default() },
    }
}

/// The write statements and the read constructor of `fields`, whose values
/// the write statements borrow through `bindings`.
fn fields_code(
    wire: &TokenStream2,
    fields: &Fields,
    bindings: &[TokenStream2],
) -> syn::Result<(TokenStream2, TokenStream2)> {
    let mut writes = Vec::new();
    let mut reads = Vec::new();
    for (field, binding) in fields.iter().zip(bindings) {
        let mode = field_mode(&field.attrs)?;
        writes.push(write_field(wire, &mode, binding));
        let read = read_field(wire, &mode);
        reads.push(match &field.ident {
            Some(name) => quote! { #name: #read },
            None => read,
        });
    }
    let read = match fields {
        Fields::Named(_) => quote! { { #(#reads,)* } },
        Fields::Unnamed(_) => quote! { ( #(#reads,)* ) },
        Fields::Unit => quote! {},
    };
    Ok((quote! { #(#writes)* }, read))
}

fn bindings(fields: &Fields) -> Vec<Ident> {
    fields.iter().enumerate().map(|(i, field)| field.ident.clone().unwrap_or_else(|| format_ident!("f{i}"))).collect()
}

fn pattern(fields: &Fields, bindings: &[Ident]) -> TokenStream2 {
    match fields {
        Fields::Named(_) => quote! { { #(#bindings,)* } },
        Fields::Unnamed(_) => quote! { ( #(#bindings,)* ) },
        Fields::Unit => quote! {},
    }
}

fn expand(input: &DeriveInput) -> syn::Result<TokenStream2> {
    let name = &input.ident;
    let mut generics = input.generics.clone();
    let container = container_attrs(&input.attrs)?;
    let wire = match &container.krate {
        Some(path) => quote! { #path },
        None => wire_path()?,
    };
    if let Some(predicates) = container.bound {
        generics.make_where_clause().predicates.extend(predicates);
    } else {
        let params: Vec<_> = generics.type_params().map(|param| param.ident.clone()).collect();
        let where_clause = generics.make_where_clause();
        for param in params {
            where_clause.predicates.push(parse_quote! { #param: #wire::Wire });
        }
    }
    let (impl_generics, type_generics, where_clause) = generics.split_for_impl();

    let (write, read) = match &input.data {
        Data::Struct(data) => {
            let bindings: Vec<TokenStream2> = data
                .fields
                .iter()
                .enumerate()
                .map(|(i, field)| {
                    if let Some(name) = &field.ident {
                        quote! { &self.#name }
                    } else {
                        let index = Index::from(i);
                        quote! { &self.#index }
                    }
                })
                .collect();
            let (write, read) = fields_code(&wire, &data.fields, &bindings)?;
            if container.default {
                // `mixed_site` keeps this from hiding a user's `default` function named `value`.
                let value = Ident::new("value", Span::mixed_site());
                let mut reads = Vec::new();
                for (i, field) in data.fields.iter().enumerate() {
                    let member = if let Some(name) = &field.ident {
                        quote! { #name }
                    } else {
                        let index = Index::from(i);
                        quote! { #index }
                    };
                    reads.push(match field_mode(&field.attrs)? {
                        FieldMode::Wire => quote! { #wire::read_into(&mut #value.#member, r)?; },
                        FieldMode::Skip { default: None } => continue,
                        mode => {
                            let read = read_field(&wire, &mode);
                            quote! { #value.#member = #read; }
                        }
                    });
                }
                let read = quote! {
                    let mut #value: Self = ::core::default::Default::default();
                    #(#reads)*
                    ::core::option::Option::Some(#value)
                };
                (write, read)
            } else {
                (write, quote! { ::core::option::Option::Some(Self #read) })
            }
        }
        Data::Enum(data) => {
            let mut tag_arms = Vec::new();
            let mut write_arms = Vec::new();
            let mut read_arms = Vec::new();
            let has_variant_cfg =
                data.variants.iter().any(|variant| variant.attrs.iter().any(|attr| attr.path().is_ident("cfg")));
            let unit_only = data.variants.iter().all(|variant| matches!(variant.fields, Fields::Unit));
            for (index, variant) in data.variants.iter().enumerate() {
                let index =
                    u32::try_from(index).map_err(|_| syn::Error::new(Span::call_site(), "too many variants"))?;
                let cfgs: Vec<_> = variant.attrs.iter().filter(|attr| attr.path().is_ident("cfg")).collect();
                let variant_name = &variant.ident;
                let names = bindings(&variant.fields);
                let pattern = pattern(&variant.fields, &names);
                let borrowed: Vec<TokenStream2> = names.iter().map(|name| quote! { #name }).collect();
                let (write, read) = fields_code(&wire, &variant.fields, &borrowed)?;
                let ignore = match &variant.fields {
                    Fields::Named(_) => quote! { { .. } },
                    Fields::Unnamed(_) => quote! { (..) },
                    Fields::Unit => quote! {},
                };
                tag_arms.push(quote! { #(#cfgs)* Self::#variant_name #ignore => #index, });
                if !write.is_empty() {
                    write_arms.push(quote! { #(#cfgs)* Self::#variant_name #pattern => { #write } });
                }
                read_arms.push(quote! { #(#cfgs)* #index => ::core::option::Option::Some(Self::#variant_name #read), });
            }
            // The tag is written once, after a match that only finds it.
            let write = if data.variants.is_empty() {
                quote! { match *self {} }
            } else if write_arms.is_empty() {
                quote! { #wire::write_tag(w, match self { #(#tag_arms)* }); }
            } else {
                quote! {
                    #wire::write_tag(w, match self { #(#tag_arms)* });
                    #[allow(unreachable_patterns)]
                    match self { #(#write_arms)* _ => {} }
                }
            };
            // A fieldless enum is read from a table of its variants.
            let read = if unit_only && !has_variant_cfg && !data.variants.is_empty() && input.generics.params.is_empty()
            {
                let variants = data.variants.iter().map(|variant| &variant.ident);
                quote! {
                    const VARIANTS: &[#name] = &[#(#name::#variants),*];
                    match VARIANTS.get(r.tag()? as usize) {
                        ::core::option::Option::Some(variant) => ::core::option::Option::Some(::core::clone::Clone::clone(variant)),
                        ::core::option::Option::None => r.fail_tag(),
                    }
                }
            } else {
                quote! {
                    match r.tag()? {
                        #(#read_arms)*
                        _ => r.fail_tag(),
                    }
                }
            };
            (write, read)
        }
        Data::Union(_) => return Err(syn::Error::new(Span::call_site(), "unions can't derive Wire")),
    };

    Ok(quote! {
        #[automatically_derived]
        impl #impl_generics #wire::Wire for #name #type_generics #where_clause {
            #[allow(unused_variables)]
            fn write(&self, w: &mut #wire::Writer<'_>) {
                #write
            }

            #[allow(unused_variables)]
            fn read(r: &mut #wire::Reader<'_>) -> ::core::option::Option<Self> {
                #read
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn error(attr: syn::Attribute) -> Option<String> {
        field_mode(&[attr]).err().map(|error| error.to_string())
    }

    #[test]
    fn field_attributes_without_an_effect_are_errors() {
        let with = Some("`with` has no effect on a field with `skip`".to_owned());
        assert_eq!(error(parse_quote!(#[wire(with = "a", skip)])), with);
        assert_eq!(error(parse_quote!(#[wire(skip, default = "b", with = "a")])), with);

        let default = Some("`default` has no effect without `skip`".to_owned());
        assert_eq!(error(parse_quote!(#[wire(default = "b")])), default);
        assert_eq!(error(parse_quote!(#[wire(with = "a", default = "b")])), default);
    }

    #[test]
    fn repeated_field_attributes_are_errors() {
        let repeated = Some("repeated attribute".to_owned());
        assert_eq!(error(parse_quote!(#[wire(with = "a", with = "b")])), repeated);
        assert_eq!(error(parse_quote!(#[wire(skip, skip)])), repeated);
        assert_eq!(error(parse_quote!(#[wire(skip, default = "a", default = "b")])), repeated);

        let attrs = [parse_quote!(#[wire(with = "a")]), parse_quote!(#[wire(with = "b")])];
        assert_eq!(field_mode(&attrs).err().map(|error| error.to_string()), repeated);
    }
}
