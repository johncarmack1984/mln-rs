//! The registrations that a runtime, its renderers and its tile workers
//! share: the expression functions, the layer types, the source types, the
//! extension members, feature transforms and projections.
//!
//! An app fills a [`RegistryBuilder`] by explicit calls, `mln_builtins`'s
//! `register_builtins` first, and builds the [`Registry`] once. Tile workers
//! in other wasm instances make the same calls, since they run the app's own
//! module.

use std::sync::Arc;

use mln_style::collections::VecMap;
use mln_style::crs::Crs;
use mln_style::expression::Functions;
use mln_style::expression::functions::RegisterError;
use mln_style::layer::{ErasedStyleLayerType, layer_type_name, layer_type_source};
use mln_style::member::{ErasedMember, Member, Place};
use mln_style::{MapProjection, Source, StyleRegistry};

use crate::layer::dynamic::DynamicLayerType;
use crate::layer::feature_transform::FeatureTransformer;
use crate::layer::layer_type::{ErasedLayerType, entry};
use crate::layer::render_layer::Layer;
use crate::layer::tile_input::input::Find;
use crate::placement::{DynamicPlacement, ErasedPlacement, Placement, participant};
use crate::source::SourceType;
use crate::source::erased::{self, ErasedSourceType};

/// Makes a renderer's participant of a placing layer type.
#[derive(Clone)]
pub(crate) enum PlacementFactory {
    Static(fn() -> Box<dyn ErasedPlacement>),
    Dynamic(Arc<str>),
}

impl PlacementFactory {
    pub(crate) fn make(self) -> Box<dyn ErasedPlacement> {
        match self {
            Self::Static(make) => make(),
            Self::Dynamic(name) => Box::new(DynamicPlacement::new(name)),
        }
    }
}

/// What a [`Registry`] is built from.
#[derive(Default)]
pub struct RegistryBuilder {
    experimental_style: bool,
    functions: Functions,
    layer_types: VecMap<Arc<str>, Arc<dyn ErasedLayerType>>,
    placing_types: VecMap<Arc<str>, PlacementFactory>,
    source_types: VecMap<Arc<str>, Arc<dyn ErasedSourceType>>,
    members: Vec<Arc<dyn ErasedMember>>,
    feature_transforms: Vec<Arc<dyn FeatureTransformer>>,
    projections: VecMap<String, MapProjection>,
    sprite_types: VecMap<String, Arc<dyn crate::plugin::host::SpriteProvider>>,
}

impl std::fmt::Debug for RegistryBuilder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RegistryBuilder")
            .field("functions", &self.functions)
            .field("experimental_style", &self.experimental_style)
            .field("layer_types", &self.layer_types.keys().collect::<Vec<_>>())
            .field("placing_types", &self.placing_types.keys().collect::<Vec<_>>())
            .field("source_types", &self.source_types.keys().collect::<Vec<_>>())
            .field("members", &self.members.iter().map(|member| member.name()).collect::<Vec<_>>())
            .field(
                "feature_transforms",
                &self.feature_transforms.iter().map(|transform| transform.name()).collect::<Vec<_>>(),
            )
            .field("sprite_types", &self.sprite_types.keys().collect::<Vec<_>>())
            .field("projections", &self.projections.keys().collect::<Vec<_>>())
            .finish()
    }
}

impl RegistryBuilder {
    #[must_use]
    pub fn new() -> Self {
        RegistryBuilder::default()
    }

    #[must_use]
    pub fn functions(&self) -> &Functions {
        &self.functions
    }

    /// Enables experimental extensions to the MapLibre Style Spec for every
    /// map using this registry. Off by default. Their syntax and behavior
    /// may change or disappear without notice. Plugins register independently.
    pub fn enable_experimental_style(&mut self) {
        self.experimental_style = true;
    }

    pub fn functions_mut(&mut self) -> &mut Functions {
        &mut self.functions
    }

    /// Adds the layer type `L`, both its halves, under its style half's
    /// name. Fails for a name that an earlier type took. A type whose input
    /// is of another kind of source than its style half names doesn't
    /// compile.
    pub fn add_layer_type<L: Layer>(&mut self) -> Result<(), RegisterError> {
        const {
            assert!(
                layer_type_source::<L::Style>() as u8 == <L::Input as Find<L::Style>>::KIND as u8,
                "a layer type draws from the kind of source its style half names"
            );
        }
        let name = layer_type_name::<L::Style>();
        if self.layer_types.contains_key(name) {
            return Err(RegisterError::Duplicate(name.to_owned()));
        }
        self.layer_types.insert(Arc::from(name), entry::<L>());
        Ok(())
    }

    /// Adds the layer type of `P`, a placement participant, both its
    /// halves, whose layers place with `P` ([`Placement`]). Fails for a name
    /// that an earlier type took.
    pub fn add_placing_layer_type<P: Placement>(&mut self) -> Result<(), RegisterError> {
        const { assert!(<P::Layer as Layer>::PLACES, "a placing layer type says that it places") }
        self.add_layer_type::<P::Layer>()?;
        self.placing_types.insert(
            Arc::from(layer_type_name::<<P::Layer as Layer>::Style>()),
            PlacementFactory::Static(participant::<P>),
        );
        Ok(())
    }

    /// Whether a layer type named `name` has already been registered.
    #[must_use]
    pub fn has_layer_type(&self, name: &str) -> bool {
        self.layer_types.contains_key(name)
    }

    /// Whether a source type named `name` has already been registered.
    #[must_use]
    pub fn has_source_type(&self, name: &str) -> bool {
        self.source_types.contains_key(name)
    }

    /// Whether an expression function named `name` has already been registered.
    #[must_use]
    pub fn has_function(&self, name: &str) -> bool {
        self.functions.contains(name)
    }

    #[must_use]
    pub fn has_sprite_type(&self, name: &str) -> bool {
        self.sprite_types.contains_key(name)
    }

    /// Checks a sprite type name before staging an external registration.
    pub fn validate_sprite_type(name: &str) -> mln_plugin::Result<()> {
        if name == "font"
            || name.is_empty()
            || name.len() > 127
            || name.chars().any(char::is_whitespace)
            || name.contains('\0')
        {
            return Err(mln_plugin::Error::invalid_argument("invalid sprite type name"));
        }
        Ok(())
    }

    /// Registers a [`mln_plugin::SpritePlugin`] directly in-process.
    pub fn add_sprite_plugin<P: mln_plugin::SpritePlugin>(&mut self, plugin: P) -> mln_plugin::Result<()> {
        self.add_sprite_provider(plugin)
    }

    #[doc(hidden)]
    pub fn add_sprite_provider(&mut self, plugin: impl crate::plugin::host::SpriteProvider) -> mln_plugin::Result<()> {
        let name = plugin.name();
        Self::validate_sprite_type(name)?;
        if self.has_sprite_type(name) {
            return Err(mln_plugin::Error::already_exists(format!("sprite type '{name}' is already registered")));
        }
        self.sprite_types.insert(name.to_owned(), Arc::new(plugin));
        Ok(())
    }

    /// Whether a projection named `name` has already been registered.
    #[must_use]
    pub fn has_projection(&self, name: &str) -> bool {
        self.projections.contains_key(name)
    }

    /// Adds a runtime-defined layer type under its style half's name. Fails
    /// for a name that an earlier type took.
    pub fn add_dynamic_layer_type(&mut self, layer_type: DynamicLayerType) -> Result<(), RegisterError> {
        let name: Arc<str> = Arc::from(layer_type.style_type().name());
        if self.layer_types.contains_key(name.as_ref()) {
            return Err(RegisterError::Duplicate(name.to_string()));
        }
        let participates_in_placement = layer_type.config().participates_in_placement;
        self.layer_types.insert(Arc::clone(&name), Arc::new(layer_type));
        if participates_in_placement {
            self.placing_types.insert(Arc::clone(&name), PlacementFactory::Dynamic(name));
        }
        Ok(())
    }

    /// Registers a [`mln_plugin::LayerPlugin`] directly in-process (for native
    /// and Wasm builds without crossing the C Plugin ABI).
    pub fn add_layer_plugin<P: mln_plugin::LayerPlugin>(&mut self, plugin: P) -> mln_plugin::Result<()> {
        let desc_name = plugin.desc().name;
        if self.layer_types.contains_key(desc_name) {
            return Err(mln_plugin::Error::already_exists(format!("layer type '{desc_name}' is already registered")));
        }
        let layer_type = crate::plugin::build_layer_type(plugin)?;
        self.add_dynamic_layer_type(layer_type).map_err(|err| mln_plugin::Error::already_exists(err.to_string()))
    }

    /// Registers an [`mln_plugin::ExpressionPlugin`] directly in-process (for
    /// native and Wasm builds without crossing the C Plugin ABI).
    pub fn add_expression_plugin<P: mln_plugin::ExpressionPlugin>(&mut self, plugin: P) -> mln_plugin::Result<()> {
        crate::plugin::register_expression_plugin(&mut self.functions, plugin)
    }

    /// Registers an [`mln_plugin::ProjectionPlugin`] directly in-process (for
    /// native and Wasm builds without crossing the C Plugin ABI).
    pub fn add_projection_plugin<P: mln_plugin::ProjectionPlugin>(&mut self, plugin: P) -> mln_plugin::Result<()> {
        crate::plugin::register_projection_plugin(self, plugin)
    }

    /// Adds a type-erased source type under its style half's name. Fails for
    /// a name that an earlier type took.
    pub(crate) fn add_erased_source_type(
        &mut self,
        source_type: Arc<dyn ErasedSourceType>,
    ) -> Result<(), RegisterError> {
        let name = source_type.style().info().name().to_owned();
        if self.source_types.contains_key(name.as_str()) {
            return Err(RegisterError::Duplicate(name));
        }
        self.source_types.insert(Arc::from(name), source_type);
        Ok(())
    }

    /// Adds the source type `T`, both its halves. Fails for a name that an
    /// earlier type took.
    pub fn add_source_type<T: SourceType>(&mut self) -> Result<(), RegisterError> {
        self.add_erased_source_type(erased::entry::<T>())
    }

    /// Whether an extension member with `place` and `name` has already been registered.
    #[must_use]
    pub fn has_member(&self, place: Place, name: &str) -> bool {
        mln_style::targets::member(place, name).is_some()
            || self.members.iter().any(|added| added.place() == place && added.name() == name)
    }

    /// Adds the extension member `member`, which gives the style's members
    /// of its place and name a type. Fails for a place and name that an
    /// earlier member took.
    pub fn add_member<T: Send + Sync + 'static>(&mut self, member: &'static Member<T>) -> Result<(), RegisterError> {
        let erased: &'static dyn ErasedMember = member;
        self.add_erased_member(Arc::new(erased))
    }

    /// Adds a dynamically constructed extension member. Fails for a place and
    /// name that an earlier member took.
    pub fn add_erased_member(&mut self, member: Arc<dyn ErasedMember>) -> Result<(), RegisterError> {
        if self.has_member(member.place(), member.name()) {
            let place = match member.place() {
                Place::Root => "root",
                Place::Layer => "layer",
            };
            return Err(RegisterError::Duplicate(format!("{place} member {}", member.name())));
        }
        self.members.push(member);
        Ok(())
    }

    /// Registers an [`mln_plugin::StyleMember`] directly in-process.
    pub fn add_member_plugin<M: mln_plugin::StyleMember>(&mut self, member: M) -> mln_plugin::Result<()> {
        let erased = crate::plugin::build_member_plugin(member)?;
        self.add_erased_member(erased).map_err(|err| mln_plugin::Error::already_exists(err.to_string()))
    }

    /// Whether a feature transform named `name` has already been registered.
    #[must_use]
    pub fn has_feature_transform(&self, name: &str) -> bool {
        self.feature_transforms.iter().any(|transform| transform.name() == name)
    }

    /// Adds a [`FeatureTransformer`] under its name. Fails for a name that an
    /// earlier transform took.
    pub fn add_feature_transform(&mut self, transform: &'static dyn FeatureTransformer) -> Result<(), RegisterError> {
        self.add_arc_feature_transform(Arc::new(StaticFeatureTransformer(transform)))
    }

    /// Adds a dynamically constructed [`FeatureTransformer`]. Fails for a name
    /// that an earlier transform took.
    pub fn add_arc_feature_transform(&mut self, transform: Arc<dyn FeatureTransformer>) -> Result<(), RegisterError> {
        let name = transform.name();
        if self.has_feature_transform(name) {
            return Err(RegisterError::Duplicate(name.to_owned()));
        }
        self.feature_transforms.push(transform);
        Ok(())
    }

    /// Registers an [`mln_plugin::FeatureTransform`] directly in-process.
    pub fn add_feature_transform_plugin<T: mln_plugin::FeatureTransform>(
        &mut self,
        transform: T,
    ) -> mln_plugin::Result<()> {
        let adapted = crate::plugin::build_feature_transform_plugin(transform)?;
        self.add_arc_feature_transform(adapted).map_err(|err| mln_plugin::Error::already_exists(err.to_string()))
    }

    /// Adds the projection `crs`, which a style's `projection.type` names.
    /// Fails for an invalid name (must contain a colon or dot and be at most
    /// 127 bytes), a name that an earlier projection took, or invalid CRS
    /// parameters (tile matrix set, `valid_bounds`, `latitude_range`,
    /// `meters_per_unit`, `wraps`, or `distance_metric`).
    pub fn add_projection(&mut self, crs: Crs) -> Result<(), RegisterError> {
        crs.validate()?;
        self.insert_projection(MapProjection::from_crs(Arc::new(crs)))
    }

    fn insert_projection(&mut self, projection: MapProjection) -> Result<(), RegisterError> {
        if self.projections.contains_key(projection.name()) {
            return Err(RegisterError::Duplicate(projection.name().to_owned()));
        }
        self.projections.insert(projection.name().to_owned(), projection);
        Ok(())
    }

    #[must_use]
    pub fn build(self) -> Arc<Registry> {
        let RegistryBuilder {
            experimental_style,
            functions,
            layer_types,
            placing_types,
            source_types,
            members,
            feature_transforms,
            projections,
            sprite_types,
        } = self;
        let projections = projections.into_iter().map(|(_, projection)| projection);
        Registry::new(
            experimental_style,
            Arc::new(functions),
            layer_types,
            placing_types,
            source_types,
            members,
            feature_transforms,
            projections,
            sprite_types,
        )
    }
}

struct StaticFeatureTransformer(&'static dyn FeatureTransformer);

impl FeatureTransformer for StaticFeatureTransformer {
    fn name(&self) -> &str {
        self.0.name()
    }

    fn plan(&self, style: &mln_style::Style, plan: &mut crate::layer::feature_transform::TransformPlanner) {
        self.0.plan(style, plan);
    }

    fn transform(
        &self,
        cx: &mut crate::layer::feature_transform::TransformContext<'_>,
        out: &mut crate::layer::feature_transform::TransformEdits,
    ) -> Result<(), mln_style::error::Error> {
        self.0.transform(cx, out)
    }
}

impl mln_plugin::PluginRegistrar for RegistryBuilder {
    fn add_sprite_plugin<P: mln_plugin::SpritePlugin>(&mut self, plugin: P) -> mln_plugin::Result<()> {
        RegistryBuilder::add_sprite_plugin(self, plugin)
    }

    fn add_layer_plugin<P: mln_plugin::LayerPlugin>(&mut self, plugin: P) -> mln_plugin::Result<()> {
        RegistryBuilder::add_layer_plugin(self, plugin)
    }

    fn add_expression_plugin<P: mln_plugin::ExpressionPlugin>(&mut self, plugin: P) -> mln_plugin::Result<()> {
        RegistryBuilder::add_expression_plugin(self, plugin)
    }

    fn add_projection_plugin<P: mln_plugin::ProjectionPlugin>(&mut self, plugin: P) -> mln_plugin::Result<()> {
        RegistryBuilder::add_projection_plugin(self, plugin)
    }

    fn add_member_plugin<M: mln_plugin::StyleMember>(&mut self, member: M) -> mln_plugin::Result<()> {
        RegistryBuilder::add_member_plugin(self, member)
    }

    fn add_feature_transform_plugin<T: mln_plugin::FeatureTransform>(
        &mut self,
        transform: T,
    ) -> mln_plugin::Result<()> {
        RegistryBuilder::add_feature_transform_plugin(self, transform)
    }
}

/// Adds the style specification's built-in projections: `mercator`,
/// `vertical-perspective`, and `identity`. Fails when an earlier call added
/// them.
pub fn register_builtin_projections(builder: &mut RegistryBuilder) -> Result<(), RegisterError> {
    builder.insert_projection(MapProjection::mercator())?;
    builder.insert_projection(MapProjection::vertical_perspective())?;
    builder.insert_projection(MapProjection::identity())
}

fn style_half(layer_type: &Arc<dyn ErasedLayerType>) -> Arc<dyn ErasedStyleLayerType> {
    layer_type.style()
}

/// The expression functions, layer types, source types and extension
/// members that a style parses against, its renderer draws and its tile
/// workers lay out, and the projections that the style's `projection.type`
/// names, built by a [`RegistryBuilder`]. It doesn't change once built.
///
/// A map and the renderer and tile workers that draw it must be given
/// registries filled by the same calls: they identify functions, layer
/// types and source types by name.
pub struct Registry {
    sprite_types: VecMap<String, Arc<dyn crate::plugin::host::SpriteProvider>>,
    style: Arc<StyleRegistry>,
    layer_types: VecMap<Arc<str>, Arc<dyn ErasedLayerType>>,
    placing_types: VecMap<Arc<str>, PlacementFactory>,
    source_types: VecMap<Arc<str>, Arc<dyn ErasedSourceType>>,
    feature_transforms: Vec<Arc<dyn FeatureTransformer>>,
}

impl std::fmt::Debug for Registry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Registry").field("style", &self.style).finish_non_exhaustive()
    }
}

impl Registry {
    #[expect(clippy::too_many_arguments, reason = "constructor gathers all RegistryBuilder fields")]
    fn new(
        experimental_style: bool,
        functions: Arc<Functions>,
        layer_types: VecMap<Arc<str>, Arc<dyn ErasedLayerType>>,
        placing_types: VecMap<Arc<str>, PlacementFactory>,
        source_types: VecMap<Arc<str>, Arc<dyn ErasedSourceType>>,
        members: Vec<Arc<dyn ErasedMember>>,
        feature_transforms: Vec<Arc<dyn FeatureTransformer>>,
        projections: impl IntoIterator<Item = MapProjection>,
        sprite_types: VecMap<String, Arc<dyn crate::plugin::host::SpriteProvider>>,
    ) -> Arc<Registry> {
        let style_halves = layer_types.values().map(style_half);
        let style_source_halves = source_types.values().map(|source_type| source_type.style());
        let mut style = StyleRegistry::new(functions, style_halves, style_source_halves, members, projections);
        if experimental_style {
            style.enable_experimental_style();
        }
        for name in sprite_types.keys() {
            style.add_sprite_type(name.as_str());
        }
        Arc::new(Registry {
            sprite_types,
            style: Arc::new(style),
            layer_types,
            placing_types,
            source_types,
            feature_transforms,
        })
    }

    #[must_use]
    pub fn sprite_type(&self, name: &str) -> Option<Arc<dyn crate::plugin::host::SpriteProvider>> {
        self.sprite_types.get(name).cloned()
    }

    #[must_use]
    pub fn style(&self) -> &Arc<StyleRegistry> {
        &self.style
    }

    #[must_use]
    pub fn functions(&self) -> &Arc<Functions> {
        self.style.functions()
    }

    #[must_use]
    pub fn layer_type(&self, name: &str) -> Option<Arc<dyn ErasedLayerType>> {
        self.layer_types.get(name).map(Arc::clone)
    }

    /// The makers of the participants of the placing layer types, in the
    /// order they registered.
    pub(crate) fn placing_types(&self) -> impl Iterator<Item = PlacementFactory> + '_ {
        self.placing_types.values().cloned()
    }

    /// The feature transforms, in the order they were added.
    pub(crate) fn feature_transforms(&self) -> &[Arc<dyn FeatureTransformer>] {
        &self.feature_transforms
    }

    /// The feature transform registered under `name`, if any.
    pub(crate) fn feature_transform(&self, name: &str) -> Option<Arc<dyn FeatureTransformer>> {
        self.feature_transforms.iter().find(|transform| transform.name() == name).map(Arc::clone)
    }

    pub(crate) fn source_type(&self, name: &str) -> Option<&Arc<dyn ErasedSourceType>> {
        self.source_types.get(name)
    }

    /// The attribution of `source`, as its type gives it: `None` for a type
    /// the registry lacks.
    #[must_use]
    pub fn source_attribution(&self, source: &Source) -> Option<String> {
        self.source_type(source.info().name())?.attribution(source)
    }
}

/// A context in which the values that the worker codec reads resolve the
/// registrations they name against this registry: layers' evaluated values
/// their layer type, and as for a [`StyleRegistry`], layers' style data and
/// compound expressions.
impl mln_wire::Context for &Registry {
    fn provide<'a>(&'a mut self, request: &mut mln_wire::Request<'a>) {
        let registry: &'a Registry = self;
        request.give(registry).give::<StyleRegistry>(registry.style()).give::<Functions>(registry.functions());
    }
}

#[cfg(test)]
mod tests {
    use mln_style::crs::{CrsBounds, CrsLatLng, CrsPoint, DistanceMetric, TileMatrixSet};

    use super::*;

    #[test]
    fn shared_target_names_are_reserved_even_without_experimental_style() {
        let mut builder = RegistryBuilder::new();
        assert!(builder.add_member(&mln_style::targets::TARGETS).is_err());
        assert!(builder.add_member(&mln_style::targets::DESTINATION).is_err());
    }

    #[test]
    fn a_layer_type_registers_once() {
        type Circles = crate::tests::types::layers::TestFeatures<mln_style::layers::Circle>;
        let mut builder = RegistryBuilder::new();
        builder.add_layer_type::<Circles>().unwrap();
        assert_eq!(builder.add_layer_type::<Circles>(), Err(RegisterError::Duplicate("circle".to_owned())));
    }

    fn named_crs(name: &str) -> Crs {
        Crs { name: name.to_owned(), ..Crs::identity() }
    }

    #[test]
    fn a_projection_registers_under_its_name() {
        let mut builder = RegistryBuilder::new();
        builder.add_projection(named_crs("test:crs")).unwrap();
        builder.add_projection(named_crs("org.maplibre.mlnrs.plugin.planar")).unwrap();
        let registry = builder.build();
        assert_eq!(registry.style().projection("test:crs").expect("registered").name(), "test:crs");
        assert_eq!(
            registry.style().projection("org.maplibre.mlnrs.plugin.planar").expect("registered").name(),
            "org.maplibre.mlnrs.plugin.planar"
        );
        assert!(registry.style().projection("test:other").is_none());
    }

    #[test]
    fn a_projection_name_registers_once() {
        let mut builder = RegistryBuilder::new();
        builder.add_projection(named_crs("test:crs")).unwrap();
        assert_eq!(builder.add_projection(named_crs("test:crs")), Err(RegisterError::Duplicate("test:crs".to_owned())));
    }

    #[test]
    fn a_projection_name_needs_a_colon_or_dot() {
        let mut builder = RegistryBuilder::new();
        let names = ["", "mercator", "globe", "vertical-perspective", "identity", "equal-earth"];
        for name in names {
            assert_eq!(builder.add_projection(named_crs(name)), Err(RegisterError::ProjectionName(name.to_owned())));
        }
        let registry = builder.build();
        for name in names {
            assert!(registry.style().projection(name).is_none(), "{name:?}");
        }
    }

    #[test]
    fn a_projection_validates_grid_bounds_units_and_metric() {
        type MutateCrs = fn(&mut Crs);
        let cases: [(&str, MutateCrs); 18] = [
            ("zero extent", |c| c.tile_matrix_set = TileMatrixSet::new(CrsPoint::new(0.0, 0.0), 0.0)),
            ("negative extent", |c| c.tile_matrix_set = TileMatrixSet::new(CrsPoint::new(0.0, 0.0), -1.0)),
            ("nan extent", |c| c.tile_matrix_set = TileMatrixSet::new(CrsPoint::new(0.0, 0.0), f64::NAN)),
            ("inf extent", |c| c.tile_matrix_set = TileMatrixSet::new(CrsPoint::new(0.0, 0.0), f64::INFINITY)),
            ("nan origin x", |c| c.tile_matrix_set = TileMatrixSet::new(CrsPoint::new(f64::NAN, 0.0), 1.0)),
            ("inf origin y", |c| c.tile_matrix_set = TileMatrixSet::new(CrsPoint::new(0.0, f64::NEG_INFINITY), 1.0)),
            ("empty lat range", |c| c.latitude_range = [10.0, 10.0]),
            ("inverted lat range", |c| c.latitude_range = [20.0, -10.0]),
            ("south below -90", |c| c.latitude_range = [-95.0, 90.0]),
            ("north above 90", |c| c.latitude_range = [-90.0, 91.0]),
            ("nan lat range", |c| c.latitude_range = [f64::NAN, 90.0]),
            ("zero meters_per_unit", |c| c.meters_per_unit = 0.0),
            ("negative meters_per_unit", |c| c.meters_per_unit = -1.0),
            ("nan meters_per_unit", |c| c.meters_per_unit = f64::NAN),
            ("inf meters_per_unit", |c| c.meters_per_unit = f64::INFINITY),
            ("zero spherical radius", |c| c.distance_metric = DistanceMetric::Spherical { radius_m: 0.0 }),
            ("valid_bounds outside grid", |c| {
                c.valid_bounds = CrsBounds::new(CrsPoint::new(-100.0, -90.0), CrsPoint::new(90.0, 90.0));
            }),
            ("wrapping valid_bounds narrower than grid", |c| {
                c.wraps = true;
                c.valid_bounds = CrsBounds::new(CrsPoint::new(-45.0, -90.0), CrsPoint::new(45.0, 90.0));
            }),
        ];
        let mut builder = RegistryBuilder::new();
        for (label, mutate) in cases {
            let mut crs = named_crs("test:crs");
            mutate(&mut crs);
            assert!(matches!(builder.add_projection(crs), Err(RegisterError::InvalidProjection(..))), "{label}");
        }
        assert!(builder.build().style().projection("test:crs").is_none());
    }

    #[test]
    fn the_builtin_projections_are_mercator_vertical_perspective_and_identity() {
        let mut builder = RegistryBuilder::new();
        register_builtin_projections(&mut builder).unwrap();
        assert_eq!(register_builtin_projections(&mut builder), Err(RegisterError::Duplicate("mercator".to_owned())));
        let registry = builder.build();
        assert_eq!(registry.style().projection("mercator").expect("mercator").world(), &mln_style::crs::MERCATOR);
        assert!(registry.style().projection("vertical-perspective").expect("vertical-perspective").is_spherical());
        let identity = registry.style().projection("identity").expect("identity").world();
        assert_eq!(identity.tile_matrix_set(), TileMatrixSet::new(CrsPoint::new(-90.0, 90.0), 180.0));
        // Its coordinates are lng/lat unchanged, from -90 to 90 across the
        // world square and from 90 to -90 down it.
        let mut world = [[0.0; 2]; 2];
        identity.world_from_lat_lngs(&[CrsLatLng::new(45.0, 45.0), CrsLatLng::new(-90.0, -90.0)], &mut world);
        assert_eq!(world, [[0.75, 0.25], [0.0, 1.0]]);
        let mut coords = [CrsLatLng::INVALID; 1];
        identity.lat_lngs_from_world(&[[0.75, 0.25]], &mut coords);
        assert_eq!(coords, [CrsLatLng::new(45.0, 45.0)]);
        assert!(RegistryBuilder::new().build().style().projection("identity").is_none());
    }
}
