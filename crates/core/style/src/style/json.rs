//! The style's JSON entry points: they take style-spec JSON as UTF-8 text or
//! as a [`mln_wire::json::Value`], and return style-spec JSON as text.

use std::sync::Arc;
use std::time::Duration;

use mln_wire::json::{JsonSlice, Object as JsonObject, Value as Json};

use crate::constants::DEFAULT_TRANSITION_DURATION;
use crate::conversion::{Converter, Convertible, value_to_json};
use crate::error::Error;
use crate::expression::GlobalStateMap;
use crate::feature::Value;
use crate::layer::{Layer, SourceKind, convert_layer};
use crate::light::{LIGHT_SCHEMA, Light, convert_light_with};
use crate::member::is_extension_member;
use crate::projection::{Projection, convert_projection};
use crate::property::schema::{Kind, PropertySetSchema, StyleProperty};
use crate::property::set::PaintValues;
use crate::property::transition::PropertyTransition;
use crate::sky::{SKY_SCHEMA, convert_sky_with};
use crate::style::Style;
use crate::style::edit::Edit;
use crate::terrain::convert_terrain;

impl Style {
    /// Adds the [layer](https://maplibre.org/maplibre-style-spec/layers/)
    /// that `input` describes, below the layer named `before_layer_id`, or
    /// above every layer when it is `None`.
    pub fn add_layer_json<'a>(
        &mut self,
        input: impl Into<JsonSlice<'a>>,
        before_layer_id: Option<&str>,
    ) -> Result<(), Error> {
        if let Some(before) = before_layer_id
            && self.layer(before).is_none()
        {
            return Err(Error::not_found(format!("before_layer_id {} does not exist", quote(before))));
        }

        let value = parse_slice_cow(input.into(), "style layer")?;
        let mut error = crate::conversion::Error::default();
        let Some(layer) = convert_layer(self.registry(), &Convertible::from(value.as_ref()), &mut error) else {
            return Err(conversion_error("style layer", &error));
        };

        self.add_layer(layer, before_layer_id)
    }

    /// Adds `layer` below the layer named `before_layer_id`, or above every
    /// layer when it is `None`.
    ///
    /// Fails as [`Style::add_layer_json`] does for a valid layer. The style
    /// drops `layer`, and what it keeps alive, when it fails.
    pub fn add_layer(&mut self, layer: Layer, before_layer_id: Option<&str>) -> Result<(), Error> {
        if let Some(before) = before_layer_id
            && self.layer(before).is_none()
        {
            return Err(Error::not_found(format!("before_layer_id {} does not exist", quote(before))));
        }
        let id = layer.id();
        if self.layer(id).is_some() {
            return Err(Error::already_exists(format!("layer {} already exists", quote(id))));
        }
        let type_info = layer.info();
        if type_info.source != SourceKind::None {
            let source_id = layer.source_id();
            let Some(source) = self.source(source_id) else {
                return Err(Error::not_found(format!(
                    "layer {} uses source {}, which does not exist",
                    quote(id),
                    quote(source_id)
                )));
            };
            if type_info.source != SourceKind::Any && source.info().layer_kind != type_info.source {
                return Err(Error::invalid_argument(format!(
                    "source {} does not support {} layer {}",
                    quote(source_id),
                    type_info.name,
                    quote(id)
                )));
            }
        }
        self.apply(Edit::AddLayer { layer, before: before_layer_id.map(str::to_owned) })
    }

    /// Moves the layer named `id` below the layer named `before_layer_id`,
    /// or above every layer when it is `None`. A move below itself changes
    /// nothing.
    ///
    /// Fails with [`ErrorKind::NotFound`](crate::error::ErrorKind) if the style has no layer
    /// named `id` or `before_layer_id`.
    pub fn move_layer(&mut self, id: &str, before_layer_id: Option<&str>) -> Result<(), Error> {
        if self.layer(id).is_none() {
            return Err(layer_not_found(id));
        }
        if let Some(before) = before_layer_id {
            if before == id {
                return Ok(());
            }
            if self.layer(before).is_none() {
                return Err(Error::not_found(format!("before_layer_id {} does not exist", quote(before))));
            }
        }
        self.apply(Edit::MoveLayer { id: id.to_owned(), before: before_layer_id.map(str::to_owned) })
    }

    /// The layer named `id` as a
    /// [layer](https://maplibre.org/maplibre-style-spec/layers/) object, or
    /// `None` if the style has no such layer. Adding the JSON back gives the
    /// same layer.
    #[must_use]
    pub fn layer_json(&self, id: &str) -> Option<String> {
        self.layer(id).map(|layer| json_text(&layer.serialize()))
    }

    /// Sets the property `name` of the layer named `layer_id` to `input`.
    pub fn set_layer_property_json<'a>(
        &mut self,
        layer_id: &str,
        name: &str,
        input: impl Into<JsonSlice<'a>>,
    ) -> Result<(), Error> {
        let context = format!("property {} of layer {}", quote(name), quote(layer_id));
        let value = parse_slice(input.into(), &context)?;
        self.apply(Edit::SetLayerProperty { layer: layer_id.to_owned(), name: name.to_owned(), value })
    }

    /// The JSON value of the property `name` of the layer named `layer_id`,
    /// or `None` if the layer doesn't set it.
    pub fn layer_property_json(&self, layer_id: &str, name: &str) -> Result<Option<String>, Error> {
        let Some(layer) = self.layer(layer_id) else {
            return Err(layer_not_found(layer_id));
        };
        let value = match name {
            "filter" => {
                let filter = layer.filter();
                filter.is_set().then(|| filter.serialize())
            }
            "source" | "source-layer" => {
                let source = if name == "source" { layer.source_id() } else { layer.source_layer() };
                (!source.is_empty()).then(|| Value::String(source.to_owned()))
            }
            "minzoom" => {
                let zoom = layer.min_zoom();
                (zoom != f64::NEG_INFINITY).then_some(Value::Double(zoom))
            }
            "maxzoom" => {
                let zoom = layer.max_zoom();
                (zoom != f64::INFINITY).then_some(Value::Double(zoom))
            }
            "visibility" => layer.visibility_value(),
            _ => {
                let property = layer.property(name);
                if property.kind() != Kind::Undefined {
                    Some(property.value().clone())
                } else if is_extension_member(name) {
                    layer.members().json(name).cloned()
                } else {
                    None
                }
            }
        };
        Ok(value.as_ref().map(json_text))
    }

    /// Sets the [root property](https://maplibre.org/maplibre-style-spec/root/)
    /// `name` to `input`, without reloading the style.
    pub fn set_root_property_json<'a>(&mut self, name: &str, input: impl Into<JsonSlice<'a>>) -> Result<(), Error> {
        require_root_property(name)?;
        let context = format!("style root property {}", quote(name));
        let value = parse_slice(input.into(), &context)?;
        if is_extension_member(name) {
            return self.apply(Edit::SetMember { name: name.to_owned(), value });
        }
        let convertible = Convertible::from(&value);
        let mut error = crate::conversion::Error::default();
        let functions = Arc::clone(self.registry().functions());
        match name {
            "light" => {
                let light = if value.is_null() {
                    Light::default()
                } else {
                    convert_light_with(&convertible, &functions, self.registry().experimental_style(), None, &mut error)
                        .ok_or_else(|| conversion_error(&context, &error))?
                };
                self.apply(Edit::SetLight(Box::new(light)))?;
            }
            "sky" => {
                let sky = if value.is_null() {
                    None
                } else {
                    Some(
                        convert_sky_with(
                            &convertible,
                            &functions,
                            self.registry().experimental_style(),
                            None,
                            &mut error,
                        )
                        .ok_or_else(|| conversion_error(&context, &error))?,
                    )
                };
                self.apply(Edit::SetSky(sky.map(Box::new)))?;
            }
            "terrain" => {
                let terrain = if value.is_null() {
                    None
                } else {
                    Some(convert_terrain(&convertible, &mut error).ok_or_else(|| conversion_error(&context, &error))?)
                };
                self.apply(Edit::SetTerrain(terrain))?;
            }
            "projection" => {
                let projection = if value.is_null() {
                    Projection::default()
                } else {
                    convert_projection(&convertible, &functions, &mut error)
                        .ok_or_else(|| conversion_error(&context, &error))?
                };
                self.apply(Edit::SetProjection(projection))?;
            }
            "state" => {
                let defaults = if value.is_null() { GlobalStateMap::new() } else { state_defaults(&value, &context)? };
                self.apply(Edit::SetGlobalStateDefaults(defaults))?;
            }
            "transition" => {
                let transition = if value.is_null() {
                    PropertyTransition::with_duration(DEFAULT_TRANSITION_DURATION)
                } else {
                    PropertyTransition::convert(&convertible, &mut error)
                        .ok_or_else(|| conversion_error(&context, &error))?
                };
                self.apply(Edit::SetTransition(transition))?;
            }
            _ => return Err(Error::unsupported(format!("{context} can't change while the style is loaded"))),
        }
        Ok(())
    }

    /// The JSON value of the [root property](https://maplibre.org/maplibre-style-spec/root/)
    /// `name`, or `None` if neither the style nor the map sets it.
    pub fn root_property_json(&self, name: &str) -> Result<Option<String>, Error> {
        require_root_property(name)?;
        if is_extension_member(name) {
            return Ok(self.members().json(name).map(json_text));
        }
        let value = match name {
            "light" => defined_paint_properties_json(&self.light().properties, &LIGHT_SCHEMA),
            "sky" => self.sky().map(|sky| {
                defined_paint_properties_json(&sky.properties, &SKY_SCHEMA)
                    .unwrap_or_else(|| Json::Object(JsonObject::new()))
            }),
            "terrain" => self.terrain().map(|terrain| {
                let mut obj = JsonObject::with_capacity(2);
                obj.insert("source".to_owned(), Json::String(terrain.source.clone()));
                obj.insert("exaggeration".to_owned(), Json::Double(shortest_f64(terrain.exaggeration)));
                Json::Object(obj)
            }),
            "projection" => {
                let projection = self.projection();
                properties_json(&["type"], |name| projection.property(name))
            }
            "state" => {
                let defaults = self.global_state_defaults();
                (!defaults.is_empty()).then(|| {
                    let definitions = defaults.iter().map(|(name, default)| {
                        let mut def = JsonObject::with_capacity(1);
                        def.insert("default".to_owned(), value_to_json(default));
                        (name.clone(), Json::Object(def))
                    });
                    Json::Object(definitions.collect())
                })
            }
            "transition" => {
                let transition = self.transition();
                let members: JsonObject = [("duration", transition.duration), ("delay", transition.delay)]
                    .into_iter()
                    .filter_map(|(name, duration)| Some((name.to_owned(), milliseconds_json(duration?))))
                    .collect();
                (!members.is_empty()).then_some(Json::Object(members))
            }
            _ => self.document().root_member(name),
        };
        Ok(value.map(|value| mln_wire::json::to_string(&value)))
    }

    /// Sets the value `name` that the style's `global-state` expressions
    /// read to `input`. A `null` resets it to the default that the style's
    /// `state` gives it.
    pub fn set_global_state_property_json<'a>(
        &mut self,
        name: &str,
        input: impl Into<JsonSlice<'a>>,
    ) -> Result<(), Error> {
        let context = format!("global state property {}", quote(name));
        let value = match parse_slice_cow(input.into(), &context)? {
            std::borrow::Cow::Owned(v) => crate::conversion::into_feature_value(v),
            std::borrow::Cow::Borrowed(v) => crate::conversion::json_to_value(v),
        };
        self.apply(Edit::SetGlobalState { name: name.to_owned(), value })
    }

    /// The values that the style's `global-state` expressions read, as a
    /// JSON object.
    #[must_use]
    pub fn global_state_json(&self) -> String {
        crate::conversion::feature_object_to_string(self.global_state())
    }
}

/// The style spec's root properties, other than `sources` and `layers`,
/// which the source and layer calls change.
const ROOT_PROPERTIES: &[&str] = &[
    "version",
    "name",
    "metadata",
    "center",
    "centerAltitude",
    "zoom",
    "bearing",
    "pitch",
    "roll",
    "state",
    "light",
    "sky",
    "projection",
    "terrain",
    "sprite",
    "glyphs",
    "font-faces",
    "transition",
];

fn require_root_property(name: &str) -> Result<(), Error> {
    if ROOT_PROPERTIES.contains(&name) || is_extension_member(name) {
        Ok(())
    } else {
        Err(Error::invalid_argument(format!("{} is not a style root property that this call takes", quote(name))))
    }
}

/// An object of the paint properties that are set, or `None` when none is.
fn defined_paint_properties_json(paint: &PaintValues, schema: &PropertySetSchema) -> Option<Json> {
    let values = schema.styled_properties().iter().zip(paint.as_slice()).filter_map(|(spec, prop)| {
        let property = prop.style_property(spec.enum_spec.as_ref(), false);
        (property.kind() != Kind::Undefined).then(|| (spec.name.as_ref().to_owned(), value_to_json(property.value())))
    });
    let transitions = schema.styled_properties().iter().zip(paint.as_slice()).filter_map(|(spec, prop)| {
        let property = prop.style_property(spec.enum_spec.as_ref(), true);
        (property.kind() != Kind::Undefined)
            .then(|| (format!("{}-transition", spec.name), value_to_json(property.value())))
    });
    let members: JsonObject = values.chain(transitions).collect();
    (!members.is_empty()).then_some(Json::Object(members))
}

/// An object of the properties that are set, or `None` when none is.
fn properties_json<'a>(names: &[&'a str], property: impl Fn(&'a str) -> StyleProperty) -> Option<Json> {
    let members: JsonObject = names
        .iter()
        .filter_map(|&name| {
            let property = property(name);
            (property.kind() != Kind::Undefined).then(|| (name.to_owned(), value_to_json(property.value())))
        })
        .collect();
    (!members.is_empty()).then_some(Json::Object(members))
}

/// Whole milliseconds as an integer, and finer durations with their
/// fraction.
fn milliseconds_json(duration: Duration) -> Json {
    if duration.subsec_nanos().is_multiple_of(1_000_000) {
        Json::Uint(u64::try_from(duration.as_millis()).unwrap_or(u64::MAX))
    } else {
        Json::Double(duration.as_nanos() as f64 / 1e6)
    }
}

/// `value` as the `f64` with the same shortest decimal digits, so that an
/// `f32` of 0.3 reads back as 0.3.
fn shortest_f64(value: f32) -> f64 {
    mln_wire::json::f32_to_shortest_f64(value)
}

/// The defaults of a root `state` object: each member is an object, whose
/// `default` is the property's default.
fn state_defaults(value: &Json, context: &str) -> Result<GlobalStateMap, Error> {
    let Some(object) = value.as_object() else {
        return Err(Error::invalid_argument(format!("{context}: state must be an object")));
    };
    let mut defaults = GlobalStateMap::new();
    for (name, definition) in object.iter() {
        let Some(definition) = definition.as_object() else {
            return Err(Error::invalid_argument(format!(
                "{context}: state property {} must be an object",
                quote(name)
            )));
        };
        if let Some(default) = definition.get("default") {
            defaults.insert(name.to_owned(), crate::conversion::json_to_value(default));
        }
    }
    Ok(defaults)
}

fn quote(id: &str) -> String {
    format!("\"{id}\"")
}

fn parse_slice(input: JsonSlice<'_>, context: &str) -> Result<Json, Error> {
    let what = match input {
        JsonSlice::Wire(_) => "is not valid wire JSON",
        _ => "is not valid JSON",
    };
    input.parse().map_err(|error| Error::invalid_argument(format!("{context} {what}: {error}")))
}

fn parse_slice_cow<'a>(input: JsonSlice<'a>, context: &str) -> Result<std::borrow::Cow<'a, Json>, Error> {
    let what = match input {
        JsonSlice::Wire(_) => "is not valid wire JSON",
        _ => "is not valid JSON",
    };
    input.to_cow().map_err(|error| Error::invalid_argument(format!("{context} {what}: {error}")))
}

fn conversion_error(context: &str, error: &crate::conversion::Error) -> Error {
    Error::invalid_argument(format!("{context}: {}", error.message))
}

fn layer_not_found(id: &str) -> Error {
    Error::not_found(format!("layer {} does not exist", quote(id)))
}

fn json_text(value: &Value) -> String {
    crate::conversion::feature_value_to_string(value)
}

#[cfg(test)]
#[path = "json_test.rs"]
mod tests;
