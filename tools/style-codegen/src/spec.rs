use serde_json::{Map, Value, json};

/// One layout, paint, light or sky property: the spec entry plus its name.
#[derive(Clone, Debug)]
pub(crate) struct Property {
    pub(crate) name: String,
    pub(crate) spec: Map<String, Value>,
    /// Whether this is a light property, whose enum types are named
    /// `Light...Type`.
    pub(crate) light: bool,
}

impl Property {
    pub(crate) fn kind(&self) -> &str {
        self.spec.get("type").and_then(Value::as_str).unwrap_or_else(|| panic!("{}: no type", self.name))
    }

    /// The element type of an array.
    pub(crate) fn value(&self) -> Option<&str> {
        self.spec.get("value").and_then(Value::as_str)
    }

    /// The length of a fixed-length array.
    pub(crate) fn length(&self) -> Option<usize> {
        self.spec.get("length").and_then(Value::as_u64).map(|n| n as usize)
    }

    /// How the property is evaluated: `data-driven`, `cross-faded`, ....
    pub(crate) fn property_type(&self) -> Option<&str> {
        self.spec.get("property-type").and_then(Value::as_str)
    }

    /// Whether the spec sets the boolean `key` true.
    #[must_use]
    pub(crate) fn flag(&self, key: &str) -> bool {
        self.spec.get(key).and_then(Value::as_bool) == Some(true)
    }

    /// Whether `expression.interpolated` is true in the spec.
    #[must_use]
    pub(crate) fn interpolated(&self) -> bool {
        self.spec.get("expression").and_then(|e| e.get("interpolated")).and_then(Value::as_bool) == Some(true)
    }

    /// The spec's default, if it has one.
    #[must_use]
    pub(crate) fn default(&self) -> Option<&Value> {
        self.spec.get("default")
    }

    #[must_use]
    pub(crate) fn period(&self) -> Option<&Value> {
        self.spec.get("period")
    }

    /// Whether the property's expressions may read `parameter`, one of the
    /// spec's `expression.parameters`.
    #[must_use]
    pub(crate) fn expression_parameter(&self, parameter: &str) -> bool {
        self.spec
            .get("expression")
            .and_then(|expression| expression.get("parameters"))
            .and_then(Value::as_array)
            .is_some_and(|parameters| parameters.iter().any(|p| p == parameter))
    }

    pub(crate) fn units(&self) -> Option<&str> {
        self.spec.get("units").and_then(Value::as_str)
    }
}

/// Whether a property is a paint or a layout property.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Scope {
    Paint,
    Layout,
}

impl Scope {
    /// `paint` or `layout`, as `#[property_set(..)]` and `PropertyInfo` spell
    /// it.
    pub(crate) fn name(self) -> &'static str {
        match self {
            Scope::Paint => "paint",
            Scope::Layout => "layout",
        }
    }

    /// The stage that a set of the scope's properties defaults to.
    pub(crate) fn home_stage(self) -> &'static str {
        match self {
            Scope::Paint => "Transitionable",
            Scope::Layout => "Unevaluated",
        }
    }
}

/// A layer type's properties.
#[derive(Clone, Debug)]
pub(crate) struct LayerSpec {
    pub(crate) kind: String,
    /// Layout properties without `visibility`, sorted.
    pub(crate) layout_properties: Vec<Property>,
    /// Paint properties, sorted.
    pub(crate) paint_properties: Vec<Property>,
}

/// Parses the style spec and adds the experimental style properties.
pub(crate) fn load(text: &str) -> Result<Value, String> {
    let mut spec: Value = serde_json::from_str(text).map_err(|e| format!("v8.json: {e}"))?;

    spec["layout_symbol"]["org.maplibre.mlnrs:symbol-collision-groups"] = json!({
        "type": "array",
        "value": "string",
        "default": ["default"],
        "property-type": "data-constant",
        "expression": {
            "interpolated": false,
            "parameters": ["zoom"]
        },
        "doc": "The collision groups the layer is in, by name. Its symbols collide with those of the layers that share a group with it."
    });

    spec["layout_symbol"]["org.maplibre.mlnrs:text-language"] = json!({
        "type": "string",
        "default": "",
        "property-type": "data-driven",
        "expression": {
            "interpolated": false,
            "parameters": ["zoom", "feature"]
        },
        "doc": "The BCP 47 language tag of the label, used to select localized glyph forms when shaping text. An empty string uses the map's text language."
    });

    spec["layout_fill-extrusion"]["org.maplibre.mlnrs:fill-extrusion-roof-orientation"] = json!({
        "type": "enum",
        "values": {
            "along": {
                "doc": "Aligns the roof ridge with the longest axis of the building footprint."
            },
            "across": {
                "doc": "Aligns the roof ridge perpendicular to the longest axis of the building footprint (along its shorter axis)."
            }
        },
        "default": "along",
        "doc": "Controls how the roof ridge is oriented relative to the building footprint when `fill-extrusion-roof-direction` is omitted. Matches OSM `roof:orientation` and Overture Maps `roof_orientation`. Unknown values fall back to `along`. Ignored when `fill-extrusion-roof-direction` is set, and has no effect on non-directional shapes (`flat`, `hipped`, `mansard`, `quadruple_saltbox`, `pyramidal`, `cone`, `dome`, `onion`). Without a direction, `side_hipped` falls back to `hipped` and `side_half_hipped` to `half_hipped`.",
        "expression": {
            "interpolated": false,
            "parameters": ["zoom", "feature"]
        },
        "property-type": "data-driven"
    });

    spec["layout_line"]["org.maplibre.mlnrs:line-pitch-alignment"] = json!({
        "type": "enum",
        "values": {
            "map": {
                "doc": "The width of the line follows the map plane."
            },
            "viewport": {
                "doc": "The width of the line follows the screen normal to its projected path."
            }
        },
        "default": "map",
        "doc": "Orientation of lines with source heights. Other lines stay aligned to the map.",
        "expression": {
            "interpolated": false,
            "parameters": ["zoom"]
        },
        "property-type": "data-constant"
    });

    spec["light"]["org.maplibre.mlnrs:ground-lighting-mix"] = json!({
        "type": "number",
        "property-type": "data-constant",
        "default": 0,
        "minimum": 0,
        "maximum": 1,
        "expression": {
            "interpolated": true,
            "parameters": ["zoom"]
        },
        "transition": true,
        "doc": "Default lighting mix applied to draped ground layers (0 = unlit, 1 = fully lit by ambient and directional light)."
    });

    spec["sky"]["org.maplibre.mlnrs:atmosphere-rim-blend"] = json!({
        "type": "number",
        "property-type": "data-constant",
        "minimum": 0,
        "maximum": 1,
        "expression": {
            "interpolated": true,
            "parameters": ["zoom"]
        },
        "transition": true,
        "doc": "Physical Rayleigh atmosphere visibility along the planet's limb and outer shell (0 = hidden, 1 = full). Inherits `atmosphere-blend` when unset."
    });

    spec["sky"]["org.maplibre.mlnrs:atmosphere-halo-color"] = json!({
        "type": "color",
        "property-type": "data-constant",
        "default": "rgba(0, 0, 0, 0)",
        "expression": {
            "interpolated": true,
            "parameters": ["zoom"]
        },
        "transition": true,
        "doc": "Soft atmospheric halo glow color around the globe's limb."
    });

    spec["sky"]["org.maplibre.mlnrs:atmosphere-halo-size"] = json!({
        "type": "number",
        "property-type": "data-constant",
        "default": 0.08,
        "minimum": 0,
        "maximum": 0.5,
        "expression": {
            "interpolated": true,
            "parameters": ["zoom"]
        },
        "transition": true,
        "doc": "Extent of the soft outer atmospheric halo in planet radii."
    });

    for kind in ["background", "fill", "line", "raster", "hillshade", "color-relief"] {
        let key = format!("paint_{kind}");
        let prop = format!("org.maplibre.mlnrs:{kind}-lighting-mix");
        spec[&key][&prop] = json!({
            "type": "number",
            "property-type": "data-constant",
            "minimum": 0,
            "maximum": 1,
            "expression": {
                "interpolated": true,
                "parameters": ["zoom"]
            },
            "transition": true,
            "doc": "How strongly global lighting affects this layer (0 = unlit, 1 = fully lit). Inherits `light.org.maplibre.mlnrs:ground-lighting-mix` when unset."
        });
    }

    for kind in ["circle", "heatmap", "symbol"] {
        let key = format!("paint_{kind}");
        let prop = format!("org.maplibre.mlnrs:{kind}-lighting-mix");
        spec[&key][&prop] = json!({
            "type": "number",
            "property-type": "data-constant",
            "default": 0,
            "minimum": 0,
            "maximum": 1,
            "expression": {
                "interpolated": true,
                "parameters": ["zoom"]
            },
            "transition": true,
            "doc": "How strongly global lighting affects this layer (0 = unlit, 1 = fully lit)."
        });
    }

    spec["paint_symbol"]["org.maplibre.mlnrs:text-override-colors"] = json!({
        "type": "color",
        "keyed": true,
        "overridable": true,
        "default": "#000000",
        "property-type": "data-driven",
        "expression": {
            "interpolated": true,
            "parameters": ["zoom", "feature", "feature-state"]
        },
        "transition": true,
        "doc": "Overrides by CPAL entry index. Each entry accepts a color or color expression."
    });

    Ok(spec)
}

/// Sorts properties by name, so that their order doesn't depend on the
/// spec's.
fn sort_by_name(properties: &mut [Property]) {
    properties.sort_by(|a, b| a.name.cmp(&b.name));
}

/// The properties under `key`, in the spec's order.
fn spec_properties(spec: &Value, key: &str, skip_visibility: bool) -> Result<Vec<Property>, String> {
    let object = spec[key].as_object().ok_or_else(|| format!("spec has no {key}"))?;
    let mut result = Vec::new();
    for (name, value) in object {
        if skip_visibility && name == "visibility" {
            continue;
        }
        let spec = value.as_object().ok_or_else(|| format!("{key}.{name} is not an object"))?.clone();
        result.push(Property { name: name.clone(), spec, light: false });
    }
    Ok(result)
}

fn properties_of(spec: &Value, key: &str, skip_visibility: bool) -> Result<Vec<Property>, String> {
    let mut result = spec_properties(spec, key, skip_visibility)?;
    sort_by_name(&mut result);
    Ok(result)
}

/// Each layer type's properties, in the spec's order of layer types.
pub(crate) fn layers(spec: &Value) -> Result<Vec<LayerSpec>, String> {
    let types = spec["layer"]["type"]["values"].as_object().ok_or("spec has no layer.type.values")?;
    let mut result = Vec::new();
    for kind in types.keys() {
        result.push(LayerSpec {
            kind: kind.clone(),
            layout_properties: properties_of(spec, &format!("layout_{kind}"), true)?,
            paint_properties: properties_of(spec, &format!("paint_{kind}"), false)?,
        });
    }
    Ok(result)
}

/// The light's properties, in the spec's order.
pub(crate) fn light_properties(spec: &Value) -> Result<Vec<Property>, String> {
    let mut result = spec_properties(spec, "light", false)?;
    for p in &mut result {
        p.light = true;
    }
    Ok(result)
}

/// The sky's properties, in the spec's order.
pub(crate) fn sky_properties(spec: &Value) -> Result<Vec<Property>, String> {
    spec_properties(spec, "sky", false)
}
