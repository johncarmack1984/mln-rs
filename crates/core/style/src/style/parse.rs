// Parses a style document from any [`Convertible`] front end
// (`mln_wire::json::BorrowedValue` on native, `mln_wire::json::Value` on web
// or from wire bytes).

use std::sync::Arc;

use mln_wire::json::{Object as JsonObject, Value as Json};

use crate::collections::VecSet;
use crate::constants::DEFAULT_TRANSITION_DURATION;
use crate::conversion::{Convertible, Error, convert};
use crate::expression::GlobalStateMap;
use crate::font_face::{FontFace, FontFaceRange, FontFaces, FontVariation};
use crate::geo::LatLng;
use crate::hash::{HashMap, HashSet};
use crate::layer::{FontStack, InvalidProperty, Layer, convert_layer_with, set_paint_properties};
use crate::light::{Light, convert_light_with};
use crate::log_target;
use crate::member::{Members, Place, is_extension_member};
use crate::projection::{Projection, convert_projection};
use crate::property::transition::PropertyTransition;
use crate::registry::StyleRegistry;
use crate::sky::{Sky, convert_sky_with};
use crate::source::{Source, convert_source};
use crate::sprite::Sprite;
use crate::terrain::{Terrain, convert_terrain};

/// What `Parser::parse` returns: a style that isn't one fails with
/// [`ErrorKind::InvalidArgument`](crate::error::ErrorKind).
pub(crate) type StyleParseResult = Result<(), crate::error::Error>;

/// Reads a style's JSON, against the expression functions and layer types of
/// a [`StyleRegistry`].
pub struct Parser {
    registry: Arc<StyleRegistry>,
    pub sprites: Vec<Sprite>,
    pub glyph_url: String,
    pub font_faces: Option<Arc<FontFaces>>,
    pub sources: Vec<Source>,
    pub(crate) layers: Vec<Layer>,

    pub(crate) transition: PropertyTransition,
    pub(crate) light: Light,
    pub(crate) sky: Option<Sky>,
    pub(crate) terrain: Option<Terrain>,
    pub(crate) projection: Projection,
    /// The root's extension members.
    pub(crate) members: Members,

    /// Default values of the root "state" property, keyed by state property
    /// name, used by the "global-state" expression.
    pub(crate) global_state_defaults: GlobalStateMap,

    pub(crate) name: String,
    pub(crate) lat_lng: LatLng,
    pub(crate) zoom: f64,
    pub(crate) bearing: f64,
    pub(crate) pitch: f64,
    pub(crate) roll: f64,
    pub(crate) center_altitude: f64,
}

impl Parser {
    /// A parser of styles whose layers and expressions are `registry`'s.
    #[must_use]
    pub fn new(registry: &Arc<StyleRegistry>) -> Self {
        Parser {
            registry: Arc::clone(registry),
            sprites: Vec::new(),
            glyph_url: String::new(),
            font_faces: None,
            sources: Vec::new(),
            layers: Vec::new(),
            transition: PropertyTransition::with_duration(DEFAULT_TRANSITION_DURATION),
            light: Light::new(),
            sky: None,
            terrain: None,
            projection: Projection::new(),
            members: Members::default(),
            global_state_defaults: GlobalStateMap::new(),
            name: String::new(),
            lat_lng: LatLng::default(),
            zoom: 0.0,
            bearing: 0.0,
            pitch: 0.0,
            roll: 0.0,
            center_altitude: 0.0,
        }
    }

    /// The style's projection.
    #[must_use]
    pub fn projection(&self) -> &Projection {
        &self.projection
    }

    pub fn parse(&mut self, json: &str) -> StyleParseResult {
        #[cfg(not(target_family = "wasm"))]
        {
            let document = mln_wire::json::parse_borrowed(json)
                .map_err(|error| crate::error::Error::invalid_argument(error.to_string()))?;
            self.parse_convertible(&Convertible::from(&document))
        }
        #[cfg(target_family = "wasm")]
        {
            let document = mln_wire::json::parse_str(json)
                .map_err(|error| crate::error::Error::invalid_argument(error.to_string()))?;
            self.parse_convertible(&Convertible::from(&document))
        }
    }

    /// Parses a style document from any [`Convertible`] value (such as
    /// [`mln_wire::json::Value`]).
    pub fn parse_convertible(&mut self, document: &Convertible<'_>) -> StyleParseResult {
        if !document.is_object() {
            return Err(crate::error::Error::invalid_argument("style must be an object"));
        }

        if let Some(version_value) = document.object_member("version") {
            let version = match version_value.to_value() {
                Some(crate::feature::Value::Uint(u)) => i64::try_from(u).unwrap_or(0),
                Some(crate::feature::Value::Int(i)) => i,
                Some(crate::feature::Value::Double(d)) => d as i64,
                _ => 0,
            };
            if version != 8 {
                tracing::warn!(
                    target: log_target::PARSE_STYLE,
                    "current renderer implementation only supports style spec version 8; using an outdated style will cause rendering errors"
                );
            }
        }

        if let Some(value) = document.object_member("name")
            && let Some(name) = value.as_str()
        {
            self.name = name.to_owned();
        }

        if let Some(value) = document.object_member("center") {
            let mut error = Error::default();
            match convert::<LatLng>(&value, &mut error) {
                Some(lat_lng) => self.lat_lng = lat_lng,
                None => {
                    tracing::warn!(target: log_target::PARSE_STYLE, "center coordinate must be a longitude, latitude pair");
                }
            }
        }

        if let Some(value) = document.object_member("centerAltitude")
            && let Some(v) = value.to_double()
        {
            self.center_altitude = v;
        }

        if let Some(value) = document.object_member("zoom")
            && let Some(v) = value.to_double()
        {
            self.zoom = v;
        }

        if let Some(value) = document.object_member("bearing")
            && let Some(v) = value.to_double()
        {
            self.bearing = v;
        }

        if let Some(value) = document.object_member("pitch")
            && let Some(v) = value.to_double()
        {
            self.pitch = v;
        }

        if let Some(value) = document.object_member("roll")
            && let Some(v) = value.to_double()
        {
            self.roll = v;
        }

        if let Some(value) = document.object_member("transition") {
            self.parse_transition(&value);
        }

        if let Some(value) = document.object_member("light") {
            self.parse_light(&value);
        }

        if let Some(value) = document.object_member("terrain") {
            self.parse_terrain(&value);
        }
        if let Some(value) = document.object_member("sky") {
            self.parse_sky(&value);
        }

        if let Some(value) = document.object_member("projection") {
            self.parse_projection(&value);
        }

        if let Some(value) = document.object_member("state") {
            self.parse_state(&value);
        }

        if let Some(value) = document.object_member("sources") {
            self.parse_sources(&value);
        }

        if let Some(value) = document.object_member("layers") {
            self.parse_layers(&value);
        }

        if let Some(value) = document.object_member("sprite") {
            self.parse_sprites(&value);
        }

        if let Some(glyphs) = document.object_member("glyphs")
            && let Some(glyphs) = glyphs.as_str()
        {
            self.glyph_url = glyphs.to_owned();
        }

        if let Some(faces) = document.object_member("font-faces")
            && faces.is_object()
        {
            self.font_faces = Some(Arc::new(parse_font_faces(&faces, self.registry.experimental_style())));
        }

        document.each_member(|name, value| {
            if is_extension_member(name) {
                self.parse_member(name, value);
            }
            None
        });

        // Call for side effect of logging warnings for invalid values.
        let _ = self.font_stacks();

        Ok(())
    }

    fn parse_transition(&mut self, value: &Convertible<'_>) {
        let mut error = Error::default();
        let Some(converted) = convert::<PropertyTransition>(value, &mut error) else {
            tracing::warn!(target: log_target::PARSE_STYLE, error = %error.message, "Style transition is invalid");
            return;
        };

        self.transition = converted;
    }

    fn parse_light(&mut self, value: &Convertible<'_>) {
        let mut error = Error::default();
        let Some(converted) =
            convert_light_with(value, self.registry.functions(), self.registry.experimental_style(), true, &mut error)
        else {
            tracing::warn!(target: log_target::PARSE_STYLE, error = %error.message, "Style light is invalid");
            return;
        };

        self.light = converted;
    }

    fn parse_sky(&mut self, value: &Convertible<'_>) {
        let mut error = Error::default();
        let Some(converted) =
            convert_sky_with(value, self.registry.functions(), self.registry.experimental_style(), true, &mut error)
        else {
            tracing::warn!(target: log_target::PARSE_STYLE, error = %error.message, "Style sky is invalid");
            return;
        };

        self.sky = Some(converted);
    }

    fn parse_terrain(&mut self, value: &Convertible<'_>) {
        let mut error = Error::default();
        let Some(converted) = convert_terrain(value, &mut error) else {
            tracing::warn!(target: log_target::PARSE_STYLE, error = %error.message, "Style terrain is invalid");
            return;
        };

        self.terrain = Some(converted);
    }

    fn parse_projection(&mut self, value: &Convertible<'_>) {
        let mut error = Error::default();
        let Some(converted) = convert_projection(value, self.registry.functions(), &mut error) else {
            tracing::warn!(target: log_target::PARSE_STYLE, error = %error.message, "Style projection is invalid");
            return;
        };

        self.projection = converted;
    }

    fn parse_member(&mut self, name: &str, value: &Convertible<'_>) {
        match self.registry.member_value(Place::Root, name, value) {
            Ok(value) => self.members.set(name, value),
            Err(error) => {
                tracing::warn!(target: log_target::PARSE_STYLE, error = %error.message, "Style member is invalid");
            }
        }
    }

    fn parse_state(&mut self, value: &Convertible<'_>) {
        if !value.is_object() {
            tracing::warn!(target: log_target::PARSE_STYLE, "state must be an object");
            return;
        }

        value.each_member(|property_name, definition| {
            if !definition.is_object() {
                tracing::warn!(target: log_target::PARSE_STYLE, property = property_name, "state property must be an object");
                return None;
            }
            let default = definition.object_member("default")?;
            // emplace: the first definition wins.
            self.global_state_defaults
                .entry(property_name.to_owned())
                .or_insert_with(|| default.to_owned_value());
            None
        });
    }

    fn parse_sources(&mut self, value: &Convertible<'_>) {
        if !value.is_object() {
            tracing::warn!(target: log_target::PARSE_STYLE, "sources must be an object");
            return;
        }

        value.each_member(|id, property| {
            let mut error = Error::default();
            let Some(source) = convert_source(property, &mut error, id, &self.registry) else {
                tracing::warn!(target: log_target::PARSE_STYLE, error = %error.message, "Style source is invalid");
                return None;
            };

            self.sources.push(source);
            None
        });
    }

    fn parse_sprites(&mut self, value: &Convertible<'_>) {
        if let Some(url) = value.as_str() {
            let sprite = Sprite::new("default", url);
            self.sprites.push(sprite);
        } else if value.is_array() {
            let mut sprite_ids = HashSet::default();
            for i in 0..value.array_length() {
                let sprite_value = value.array_member(i);
                if !sprite_value.is_object() {
                    tracing::warn!(target: log_target::PARSE_STYLE, "sprite child must be an object");
                    continue;
                }

                let sprite = if let Some(kind_val) = sprite_value.object_member("org.maplibre.mlnrs:type") {
                    let Some(kind) = kind_val.as_str().filter(|kind| !kind.is_empty()) else {
                        tracing::warn!(target: log_target::PARSE_STYLE, "Invalid sprite type");
                        continue;
                    };
                    if kind == "font" && !self.registry.experimental_style() {
                        tracing::warn!(target: log_target::PARSE_STYLE, "Experimental font sprites disabled");
                        continue;
                    }
                    let Some(id_val) = sprite_value.object_member("id") else {
                        tracing::warn!(target: log_target::PARSE_STYLE, "Invalid typed sprite id");
                        continue;
                    };
                    let Some(id) = id_val.as_str().filter(|id| !id.is_empty() && !id.contains(':')) else {
                        tracing::warn!(target: log_target::PARSE_STYLE, "Invalid typed sprite id");
                        continue;
                    };
                    let Some(sprite) = sprite_collection(&sprite_value, id, kind) else {
                        tracing::warn!(target: log_target::PARSE_STYLE, id, kind, "Invalid sprite collection");
                        continue;
                    };
                    sprite
                } else {
                    let mut error = Error::default();
                    let Some(sprite) = convert::<Sprite>(&sprite_value, &mut error) else {
                        tracing::warn!(target: log_target::PARSE_STYLE, error = %error.message, "Style sprite is invalid");
                        continue;
                    };
                    sprite
                };

                if sprite_ids.contains(&sprite.id) {
                    tracing::warn!(target: log_target::PARSE_STYLE, "sprite ids must be unique");
                    continue;
                }

                sprite_ids.insert(sprite.id.clone());
                self.sprites.push(sprite);
            }
        } else {
            tracing::warn!(target: log_target::PARSE_STYLE, "sprite must be an object or string");
        }
    }

    fn parse_layers(&mut self, value: &Convertible<'_>) {
        if !value.is_array() {
            tracing::warn!(target: log_target::PARSE_STYLE, "layers must be an array");
            return;
        }

        let mut ids: Vec<String> = Vec::new();
        let mut layers_map: HashMap<String, LayerEntry> = HashMap::default();

        for index in 0..value.array_length() {
            let layer_value = value.array_member(index);
            if !layer_value.is_object() {
                tracing::warn!(target: log_target::PARSE_STYLE, "layer must be an object");
                continue;
            }

            let Some(id) = layer_value.object_member("id") else {
                tracing::warn!(target: log_target::PARSE_STYLE, "layer must have an id");
                continue;
            };

            let Some(id) = id.as_str() else {
                tracing::warn!(target: log_target::PARSE_STYLE, "layer id must be a string");
                continue;
            };

            let layer_id = id.to_owned();
            if layers_map.contains_key(&layer_id) {
                tracing::warn!(target: log_target::PARSE_STYLE, layer_id = %layer_id, "duplicate layer id");
                continue;
            }

            layers_map.insert(layer_id.clone(), LayerEntry { index, layer: None });
            ids.push(layer_id);
        }

        // Store a stack of layer IDs we're parsing right now. This is to
        // prevent reference cycles.
        let mut stack: Vec<String> = Vec::new();

        for id in &ids {
            if layers_map.contains_key(id) {
                parse_layer(&self.registry, value, id, &mut layers_map, &mut stack);
            }
        }

        for id in &ids {
            if let Some(entry) = layers_map.get_mut(id)
                && let Some(layer) = entry.layer.take()
            {
                self.layers.push(layer);
            }
        }
    }

    /// Statically evaluate layer properties to determine what font stacks are used.
    #[must_use]
    pub fn font_stacks(&self) -> VecSet<FontStack> {
        crate::layer::font_stacks(self.layers.iter().map(Layer::style))
    }

    /// File URLs declared by layer properties and named assets of registered
    /// sprite plugins. Sprite templates need a concrete image name and are
    /// excluded.
    #[must_use]
    pub fn resource_urls(&self) -> VecSet<String> {
        let mut urls = crate::layer::resource_urls(self.layers.iter().map(Layer::style));
        for sprite in &self.sprites {
            if let crate::sprite::SpriteSource::Plugin { kind, assets, .. } = sprite.source()
                && self.registry.has_sprite_type(kind)
            {
                urls.extend(assets.values().filter_map(|a| a.url.clone()));
            }
        }
        urls
    }
}

fn sprite_collection(value: &Convertible<'_>, id: &str, kind: &str) -> Option<Sprite> {
    use crate::sprite::{SpriteSource, SpriteTemplate};
    if !value.is_object() {
        return None;
    }
    let template = match value.object_member("url") {
        Some(v) => Some(v.as_str().filter(|s| s.contains("{name}"))?.to_owned()),
        None => None,
    };
    let items = value.object_member("org.maplibre.mlnrs:assets");
    let raw_options = value.object_member("org.maplibre.mlnrs:options");
    let source = if kind == "font" {
        if template.is_some() || raw_options.is_some() {
            return None;
        }
        let family = value.object_member("org.maplibre.mlnrs:font")?.as_str().filter(|s| !s.is_empty())?.to_owned();
        let assets = match items {
            Some(items) => {
                if !items.is_object() {
                    return None;
                }
                let mut map = HashMap::default();
                items.each_member(|name, item| {
                    let Some(text) = item.as_str().filter(|s| !name.is_empty() && SpriteSource::is_valid_font_text(s))
                    else {
                        tracing::warn!(
                            target: log_target::PARSE_STYLE,
                            sprite = id,
                            asset = name,
                            "Invalid font sprite asset"
                        );
                        return None;
                    };
                    map.insert(name.to_owned(), text.to_owned());
                    None
                });
                if map.is_empty() {
                    return None;
                }
                Some(map)
            }
            None => None,
        };
        SpriteSource::Font { family, assets }
    } else {
        let defaults = match raw_options {
            Some(v) => {
                let Json::Object(map) = v.to_json_value() else {
                    return None;
                };
                if map.contains_key("url") {
                    return None;
                }
                map
            }
            None => JsonObject::new(),
        };
        let mut assets = HashMap::default();
        if let Some(items) = items {
            if !items.is_object() {
                return None;
            }
            items.each_member(|name, item| {
                if name.is_empty() {
                    tracing::warn!(target: log_target::PARSE_STYLE, sprite = id, "Invalid sprite asset name");
                    return None;
                }
                let Some(asset) = parse_plugin_sprite_asset(item, &defaults) else {
                    tracing::warn!(target: log_target::PARSE_STYLE, sprite = id, asset = name, "Invalid sprite asset");
                    return None;
                };
                assets.insert(name.to_owned(), asset);
                None
            });
        }
        if assets.is_empty() && template.is_none() {
            return None;
        }
        let template = template
            .map(|url| Box::new(SpriteTemplate { url, options: mln_wire::json::to_string(&Json::Object(defaults)) }));
        SpriteSource::Plugin { kind: kind.to_owned(), template, assets }
    };
    Some(Sprite::from_source(id, source))
}

fn parse_plugin_sprite_asset(item: &Convertible<'_>, defaults: &JsonObject) -> Option<crate::sprite::SpriteAsset> {
    let Json::Object(mut asset) = item.to_json_value() else {
        return None;
    };
    let url = match asset.remove("url") {
        Some(v) => Some(v.as_str().filter(|s| !s.is_empty())?.to_owned()),
        None => None,
    };
    let options = if defaults.is_empty() {
        mln_wire::json::to_string(&Json::Object(asset))
    } else {
        let mut merged = defaults.clone();
        merged.extend(asset);
        mln_wire::json::to_string(&Json::Object(merged))
    };
    Some(crate::sprite::SpriteAsset { url, options })
}

struct LayerEntry {
    index: usize,
    layer: Option<Layer>,
}

fn parse_layer(
    registry: &StyleRegistry,
    layers_array: &Convertible<'_>,
    id: &str,
    layers_map: &mut HashMap<String, LayerEntry>,
    stack: &mut Vec<String>,
) {
    let Some(entry) = layers_map.get(id) else {
        return;
    };
    if entry.layer.is_some() {
        return;
    }
    let value = layers_array.array_member(entry.index);

    // Make sure we have not previously attempted to parse this layer.
    if stack.iter().any(|s| s == id) {
        tracing::warn!(target: log_target::PARSE_STYLE, layer_id = id, "layer reference is circular");
        return;
    }

    if let Some(ref_val) = value.object_member("ref") {
        let Some(ref_) = ref_val.as_str() else {
            tracing::warn!(target: log_target::PARSE_STYLE, layer_id = id, "layer ref must be a string");
            return;
        };

        if !layers_map.contains_key(ref_) {
            tracing::warn!(target: log_target::PARSE_STYLE, layer_id = id, ref_layer_id = ref_, "layer references an unknown layer");
            return;
        }

        // Recursively parse the referenced layer.
        stack.insert(0, id.to_owned());
        parse_layer(registry, layers_array, ref_, layers_map, stack);
        stack.remove(0);

        let Some(reference) = layers_map.get(ref_).and_then(|e| e.layer.as_ref()) else {
            return;
        };

        let mut layer = reference.clone_ref(id);
        if let Some(error) = set_paint_properties(&mut layer, &value, InvalidProperty::Skip) {
            tracing::warn!(target: log_target::PARSE_STYLE, error = %error.message, "Layer paint properties are invalid");
        }
        if let Some(entry) = layers_map.get_mut(id) {
            entry.layer = Some(layer);
        }
    } else {
        let mut error = Error::default();
        let Some(converted) = convert_layer_with(registry, &value, &mut error, InvalidProperty::Skip) else {
            tracing::warn!(target: log_target::PARSE_STYLE, error = %error.message, "Style layer is invalid");
            return;
        };
        if let Some(entry) = layers_map.get_mut(id) {
            entry.layer = Some(converted);
        }
    }
}

fn as_u64(value: &Convertible<'_>) -> Option<u64> {
    match value.to_value() {
        Some(crate::feature::Value::Uint(u)) => Some(u),
        Some(crate::feature::Value::Int(i)) => u64::try_from(i).ok(),
        _ => None,
    }
}

fn parse_font_settings<T>(
    name: &str,
    settings: &Convertible<'_>,
    warnings: &mut Vec<String>,
    parse: impl Fn([u8; 4], &Convertible<'_>) -> Option<T>,
) -> Vec<T> {
    if !settings.is_object() {
        warnings.push(format!("Invalid {name} in font-face: must be an object"));
        return Vec::new();
    }
    let mut values = Vec::new();
    settings.each_member(|key, value| {
        if let Some(setting) = key.as_bytes().try_into().ok().and_then(|tag| parse(tag, value)) {
            values.push(setting);
        } else {
            warnings.push(format!("Invalid {name} entry: {key}"));
        }
        None
    });
    values
}

/// Parses one file, skipping invalid or disabled options with a warning.
fn parse_font_file(
    face_name: &str,
    font_file: &Convertible<'_>,
    experimental: bool,
    warnings: &mut Vec<String>,
) -> FontFace {
    let mut font_face = FontFace { name: face_name.to_owned(), ranges: vec![ALL_CODE_POINTS], ..FontFace::default() };

    if let Some(url) = font_file.object_member("url").and_then(|v| v.to_string()) {
        font_face.url = url;
    }

    let mut option = |name: &str| {
        let value = font_file.object_member(name)?;
        if experimental {
            Some(value)
        } else {
            warnings.push(format!("enable experimental style features to use '{name}'"));
            None
        }
    };
    let palette = option("org.maplibre.mlnrs:base-palette");
    let overrides = option("org.maplibre.mlnrs:override-colors");
    let variations = option("org.maplibre.mlnrs:font-variation-settings");
    let features = option("org.maplibre.mlnrs:font-feature-settings");
    // Object order doesn't affect the font's identity.
    if let Some(settings) = variations {
        font_face.variations = parse_font_settings("font-variation-settings", &settings, warnings, |tag, value| {
            FontVariation::new(tag, value.to_double()? as f32)
        });
        font_face.variations.sort_unstable_by_key(|axis| axis.tag);
    }
    if let Some(settings) = features {
        font_face.features = parse_font_settings("font-feature-settings", &settings, warnings, |tag, value| {
            let value = u32::try_from(as_u64(value)?).ok()?;
            crate::font_face::valid_font_tag(tag).then_some((tag, value))
        });
        font_face.features.sort_unstable_by_key(|&(tag, _)| tag);
    }
    if let Some(palette) = palette {
        if let Some(index) = as_u64(&palette).and_then(|v| u16::try_from(v).ok()) {
            font_face.palette = crate::font_face::FontPalette::Index(index);
        } else if let Some(name) = palette.as_str() {
            match name {
                "light" => font_face.palette = crate::font_face::FontPalette::Light,
                "dark" => font_face.palette = crate::font_face::FontPalette::Dark,
                _ => warnings.push(format!("Invalid base-palette in font-face: {name}")),
            }
        } else {
            warnings
                .push("Invalid base-palette in font-face: must be a palette index, \"light\", or \"dark\"".to_owned());
        }
    }

    if let Some(overrides) = overrides {
        if overrides.is_object() {
            let mut colors = Vec::new();
            overrides.each_member(|key, value| {
                let Ok(index) = crate::font_face::palette_index(key) else {
                    warnings.push(format!("Invalid override-colors index in font-face: {key}"));
                    return None;
                };
                let Some(color) = value.as_str().and_then(crate::color::Color::parse) else {
                    warnings.push(format!("Invalid override-colors color in font-face for index {index}"));
                    return None;
                };
                colors.push((index, color));
                None
            });
            font_face.palette_overrides = crate::font_face::palette_overrides(colors);
        } else {
            warnings.push("Invalid override-colors in font-face: must be an object".to_owned());
        }
    }

    if let Some(unicode_range) = font_file.object_member("unicode-range") {
        font_face.ranges.clear();
        if unicode_range.is_array() {
            for i in 0..unicode_range.array_length() {
                let range = unicode_range.array_member(i);
                let Some(range_string) = range.as_str() else {
                    continue;
                };
                if range_string.len() <= 2 {
                    continue;
                }
                // Skips the `U+` prefix's bytes; the range is ASCII if it's
                // valid.
                let range_string = &range_string.as_bytes()[2..];
                let Some(pos) = range_string.iter().position(|&b| b == b'-') else {
                    continue;
                };
                let (start, end) = (&range_string[..pos], &range_string[pos + 1..]);
                if start.is_empty() || end.is_empty() {
                    continue;
                }
                // Each end is a whole hex number.
                let parse = |s: &[u8]| {
                    let s = std::str::from_utf8(s).ok()?;
                    u32::from_str_radix(s, 16).ok()
                };
                match (parse(start), parse(end)) {
                    (Some(start), Some(end)) => font_face.ranges.push((start, end)),
                    _ => warnings
                        .push(format!("Invalid unicode-range in font-face: {}", String::from_utf8_lossy(range_string))),
                }
            }
        }
    }

    font_face
}

/// Parses fallback font faces from `input`, an array of font files in the
/// format of a font face in a style's `font-faces`, without a font name. It
/// fails with [`ErrorKind::InvalidArgument`](crate::error::ErrorKind) if
/// `input` isn't such an array.
pub fn parse_fallback_font_faces<'a>(
    input: impl Into<mln_wire::json::JsonSlice<'a>>,
) -> Result<FontFaces, crate::error::Error> {
    let value = input.into().to_cow().map_err(|error| crate::error::Error::invalid_argument(error.to_string()))?;
    let document = Convertible::from(value.as_ref());
    if !document.is_array() {
        return Err(crate::error::Error::invalid_argument("fallback font faces must be an array"));
    }

    let mut font_faces = FontFaces::new();
    for i in 0..document.array_length() {
        let font_file = document.array_member(i);
        if !font_file.is_object() {
            return Err(crate::error::Error::invalid_argument("each fallback font face must be an object"));
        }
        let mut warnings = Vec::new();
        let font_face = parse_font_file("", &font_file, false, &mut warnings);
        if let Some(warning) = warnings.into_iter().next() {
            return Err(crate::error::Error::invalid_argument(warning));
        }
        if font_face.url.is_empty() {
            return Err(crate::error::Error::invalid_argument("each fallback font face must have a url"));
        }
        if font_face.ranges.is_empty() {
            return Err(crate::error::Error::invalid_argument("each fallback font face must cover a unicode-range"));
        }
        font_faces.push(font_face);
    }
    Ok(font_faces)
}

/// The "font-faces" block of `Parser::parse` (`MLN_TEXT_SHAPING_HARFBUZZ`).
fn parse_font_faces(faces: &Convertible<'_>, experimental: bool) -> FontFaces {
    let mut font_faces = FontFaces::new();
    faces.each_member(|face_name, face_value| {
        if face_value.is_array() {
            for i in 0..face_value.array_length() {
                let font_file = face_value.array_member(i);
                if !font_file.is_object() {
                    continue;
                }
                let mut warnings = Vec::new();
                let font_face = parse_font_file(face_name, &font_file, experimental, &mut warnings);
                for warning in warnings {
                    tracing::warn!(target: log_target::PARSE_STYLE, warning = %warning, "Font-face definition is invalid");
                }

                if !font_face.name.is_empty() && !font_face.url.is_empty() && !font_face.ranges.is_empty() {
                    font_faces.push(font_face);
                } else {
                    tracing::warn!(target: log_target::PARSE_STYLE, font_face = face_name, "Invalid font-face definition");
                }
            }
        } else if let Some(url) = face_value.as_str() {
            font_faces.push(FontFace {
                name: face_name.to_owned(),
                url: url.to_owned(),
                ranges: vec![ALL_CODE_POINTS],
                ..FontFace::default()
            });
        } else {
            tracing::warn!(target: log_target::PARSE_STYLE, "font-face must be a URL or an array");
        }
        None
    });
    font_faces
}

/// The range of a font face without a `unicode-range`: every code point.
const ALL_CODE_POINTS: FontFaceRange = (0, 0x0010_FFFF);

#[cfg(test)]
#[path = "parse_test.rs"]
mod tests;
