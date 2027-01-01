//! The registrations that a style parses against: its expression functions,
//! its layer types, its source types and its extension members, and the
//! projections that its `projection.type` can name.

use std::sync::Arc;

use crate::collections::{VecMap, VecSet};
use crate::conversion::{Convertible, Error};
use crate::crs::WorldMapping;
use crate::expression::{Dependency, Functions};
use crate::feature::Value;
use crate::layer::{Layer, LayerStyle, SourceKind, StyleLayerType};
use crate::member::{ErasedMember, Place};
use crate::projection::{MapProjection, Projection};
use crate::source::ErasedStyleSourceType;

/// The part of the registry a layer keeps for subsequent edits. Shared so
/// that adding a parsing option doesn't grow every entry in the layer list.
#[derive(Clone)]
pub(crate) struct LayerParser {
    pub(crate) functions: Arc<Functions>,
    pub(crate) experimental_style: bool,
}

/// The expression functions, layer types, source types and extension
/// members that a style's JSON, its layers' property values and its filters
/// parse against, and the registered projections that its `projection.type`
/// can name.
pub struct StyleRegistry {
    pub(crate) parser: Arc<LayerParser>,
    layer_types: VecMap<Arc<str>, Arc<dyn StyleLayerType>>,
    source_types: VecMap<Arc<str>, Arc<dyn ErasedStyleSourceType>>,
    root_members: VecMap<Arc<str>, Arc<dyn ErasedMember>>,
    layer_members: VecMap<Arc<str>, Arc<dyn ErasedMember>>,
    projections: VecMap<String, MapProjection>,
    sprite_types: VecSet<Arc<str>>,
}

/// A member's JSON value, and its parsed value + expression dependencies where
/// the registry has the member.
pub(crate) type MemberValue = (Value, Option<(Arc<dyn std::any::Any + Send + Sync>, Dependency)>);

impl StyleRegistry {
    /// The registry of `functions`, `layer_types`, `source_types`, `members`
    /// and `projections`, each projection with the one entry that every map
    /// drawn in it shares. A type or a projection is known by its name, and a
    /// member by its place and name: of two of one name, the first counts.
    #[must_use]
    pub fn new(
        functions: Arc<Functions>,
        layer_types: impl IntoIterator<Item = Arc<dyn StyleLayerType>>,
        source_types: impl IntoIterator<Item = Arc<dyn ErasedStyleSourceType>>,
        members: impl IntoIterator<Item = Arc<dyn ErasedMember>>,
        projections: impl IntoIterator<Item = MapProjection>,
    ) -> Self {
        let mut layers_by_name = VecMap::new();
        for layer_type in layer_types {
            layers_by_name.entry(Arc::from(layer_type.name())).or_insert(layer_type);
        }
        let mut sources_by_name = VecMap::new();
        for source_type in source_types {
            sources_by_name.entry(Arc::from(source_type.info().name())).or_insert(source_type);
        }
        let (mut root_members, mut layer_members) = (VecMap::new(), VecMap::new());
        for member in members {
            let by_name = match member.place() {
                Place::Root => &mut root_members,
                Place::Layer => &mut layer_members,
            };
            by_name.entry(Arc::from(member.name())).or_insert(member);
        }
        let mut projections_by_name = VecMap::new();
        for projection in projections {
            projections_by_name.entry(projection.name().to_owned()).or_insert(projection);
        }
        StyleRegistry {
            parser: Arc::new(LayerParser { functions, experimental_style: false }),
            layer_types: layers_by_name,
            source_types: sources_by_name,
            root_members,
            layer_members,
            projections: projections_by_name,
            sprite_types: VecSet::new(),
        }
    }

    /// Registers a sprite provider type name so style parsing and offline
    /// resource enumeration recognize its collections.
    pub fn add_sprite_type(&mut self, name: impl Into<Arc<str>>) {
        self.sprite_types.insert(name.into());
    }

    /// Whether a sprite provider type named `name` is registered.
    #[must_use]
    pub fn has_sprite_type(&self, name: &str) -> bool {
        self.sprite_types.contains(name)
    }

    /// Allows experimental core style syntax when parsing styles and edits.
    /// Off by default. Experimental syntax can change or disappear.
    pub fn enable_experimental_style(&mut self) {
        Arc::make_mut(&mut self.parser).experimental_style = true;
    }

    #[must_use]
    pub fn experimental_style(&self) -> bool {
        self.parser.experimental_style
    }

    /// The built-in expression functions, the style halves of the built-in
    /// layer and source types, and the built-in projections (`mercator`,
    /// `vertical-perspective`, `identity`), for this crate's tests, which can't
    /// reach `mln_builtins::registry`.
    #[cfg(test)]
    pub(crate) fn with_builtins() -> Arc<Self> {
        Arc::new(Self::builtins())
    }

    #[cfg(test)]
    pub(crate) fn builtins() -> Self {
        use crate::layer::style_entry;
        use crate::layers::{
            Background, Circle, ColorRelief, Fill, FillExtrusion, Heatmap, Hillshade, Line, Raster, Symbol,
        };
        use crate::source::style_source_entry;
        use crate::sources::{
            GeoJsonSourceType, ImageSourceType, RasterDemSourceType, RasterSourceType, VectorSourceType,
            VideoSourceType,
        };
        let layer_types = [
            style_entry::<Fill>(),
            style_entry::<Line>(),
            style_entry::<Circle>(),
            style_entry::<Symbol>(),
            style_entry::<Raster>(),
            style_entry::<Background>(),
            style_entry::<Hillshade>(),
            style_entry::<ColorRelief>(),
            style_entry::<FillExtrusion>(),
            style_entry::<Heatmap>(),
        ];
        let source_types = [
            style_source_entry::<VectorSourceType>(),
            style_source_entry::<RasterSourceType>(),
            style_source_entry::<RasterDemSourceType>(),
            style_source_entry::<GeoJsonSourceType>(),
            style_source_entry::<ImageSourceType>(),
            style_source_entry::<VideoSourceType>(),
        ];
        let projections = [MapProjection::mercator(), MapProjection::vertical_perspective(), MapProjection::identity()];
        StyleRegistry::new(Functions::with_builtins(), layer_types, source_types, [], projections)
    }

    #[cfg(test)]
    pub(crate) fn experimental_builtins() -> Arc<Self> {
        let mut registry = Self::builtins();
        registry.enable_experimental_style();
        Arc::new(registry)
    }

    #[must_use]
    pub fn functions(&self) -> &Arc<Functions> {
        &self.parser.functions
    }

    #[must_use]
    pub fn layer_type(&self, name: &str) -> Option<Arc<dyn StyleLayerType>> {
        self.layer_types.get(name).cloned()
    }

    /// The layer types, in name order.
    pub fn layer_types(&self) -> impl Iterator<Item = Arc<dyn StyleLayerType>> + '_ {
        self.layer_types.values().cloned()
    }

    #[must_use]
    pub fn source_type(&self, name: &str) -> Option<&dyn ErasedStyleSourceType> {
        self.source_types.get(name).map(|source_type| &**source_type)
    }

    /// The source types, in name order.
    pub fn source_types(&self) -> impl Iterator<Item = Arc<dyn ErasedStyleSourceType>> + '_ {
        self.source_types.values().cloned()
    }

    /// The registered projection `name`, which a style's `projection.type` can
    /// name.
    #[must_use]
    pub fn projection(&self, name: &str) -> Option<&MapProjection> {
        self.projections.get(name)
    }

    /// How lng/lat maps to the world square of a style drawn in `projection`:
    /// the planar mapping of the projection it names, if the registry has it,
    /// else Mercator's.
    #[must_use]
    pub fn world(&self, projection: &Projection) -> WorldMapping {
        projection
            .plain_name()
            .and_then(|name| self.projection(name))
            .map_or_default(|projection| projection.world().clone())
    }

    /// The extension member `name` at `place`, if the registry has it.
    #[must_use]
    pub fn member(&self, place: Place, name: &str) -> Option<&dyn ErasedMember> {
        if let Some(member) = crate::targets::member(place, name) {
            return self.experimental_style().then_some(member);
        }
        let by_name = match place {
            Place::Root => &self.root_members,
            Place::Layer => &self.layer_members,
        };
        by_name.get(name).map(Arc::as_ref)
    }

    /// The value of the extension member `name` at `place` from `value`, or
    /// `None` for null or undefined, which unsets it. A member the registry
    /// lacks keeps `value` as it is, with a warning.
    ///
    /// # Errors
    ///
    /// When the registry has the member and `value` isn't one of it.
    pub(crate) fn member_value(
        &self,
        place: Place,
        name: &str,
        value: &Convertible<'_>,
        warnings: Option<&mut Vec<String>>,
    ) -> Result<Option<MemberValue>, Error> {
        if value.is_undefined() {
            return Ok(None);
        }
        let json = value.to_owned_value();
        let Some(member) = self.member(place, name) else {
            if crate::targets::member(place, name).is_some() {
                return Err(Error::new(format!("member \"{name}\" requires experimental style features")));
            }
            if let Some(warnings) = warnings {
                let at = match place {
                    Place::Root => "the style's root",
                    Place::Layer => "a layer",
                };
                warnings.push(format!("no extension registered the style member \"{name}\" on {at}"));
            }
            return Ok(Some((json, None)));
        };
        match member.parse_with_dependencies(&Convertible::from(&json), self.functions()) {
            Ok(parsed) => Ok(Some((json, Some(parsed)))),
            Err(error) => Err(Error::new(format!("member \"{name}\": {}", error.message))),
        }
    }

    /// A layer of the type `kind` from its style JSON `value`, without its
    /// properties.
    pub(crate) fn create_layer(
        &self,
        kind: &str,
        id: &str,
        value: &Convertible<'_>,
        error: &mut Error,
    ) -> Option<Layer> {
        let Some(layer_type) = self.layer_type(kind) else {
            error.message = format!("Unsupported layer type! Null factory for type: {kind}");
            return None;
        };
        let info = layer_type.info();
        if !info.from_json {
            error.message = format!("layer type '{kind}' can't be created from style JSON");
            return None;
        }
        let source = if info.source == SourceKind::None {
            String::new()
        } else {
            let Some(source) = value.object_member("source").and_then(|source| source.to_string()) else {
                error.message = format!("Error parsing layer {id} of type: {kind}");
                return None;
            };
            source
        };
        let style = Arc::new(LayerStyle::new(layer_type, id.to_owned(), source));
        Some(Layer::from_style(style, self))
    }
}

impl std::fmt::Debug for StyleRegistry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StyleRegistry")
            .field("layer_types", &self.layer_types.keys().collect::<Vec<_>>())
            .field("source_types", &self.source_types.keys().collect::<Vec<_>>())
            .field("root_members", &self.root_members.keys().collect::<Vec<_>>())
            .field("layer_members", &self.layer_members.keys().collect::<Vec<_>>())
            .field("projections", &self.projections.keys().collect::<Vec<_>>())
            .field("sprite_types", &self.sprite_types.iter().collect::<Vec<_>>())
            .finish_non_exhaustive()
    }
}

/// A context in which layers read with [`mln_wire`] resolve their type's
/// name against this registry, and compound expressions their function's
/// against its functions.
impl mln_wire::Context for &StyleRegistry {
    fn provide<'a>(&'a mut self, request: &mut mln_wire::Request<'a>) {
        let registry: &'a StyleRegistry = self;
        request.give(registry).give::<Functions>(registry.functions());
    }
}
