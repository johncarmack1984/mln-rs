use std::sync::Arc;

use crate::conversion::to_value::make_style_property;
use crate::conversion::{Convertible, Error};
use crate::crs::{Crs, MERCATOR, WorldMapping};
use crate::expression::{EvaluationContext, Functions, GlobalStateMap};
use crate::property::convert::{ParseOptions, check_elevation, convert_property_value};
use crate::property::table::StyleProperty;
use crate::property::value::{PropertyValue, StyleValue as _};
use crate::subdivision_granularity::SubdivisionGranularitySetting;
use crate::types::{
    ProjectionDefinition, ProjectionName, is_interpolable_projection_name, is_plain_only_projection_name,
    is_valid_projection_name,
};

/// The geometric surface a [`MapProjection`] maps geographic coordinates onto.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProjectionSurface {
    /// A planar projection mapping longitude and latitude onto the `[0, 1] ×
    /// [0, 1]` world square (`mercator`, `identity`, and custom CRS plugins).
    Planar(WorldMapping),
    /// The 3D sphere (`vertical-perspective`).
    Spherical,
}

/// A map projection registered in a [`StyleRegistry`](crate::StyleRegistry):
/// one of the style spec's built-in projections (`mercator`,
/// `vertical-perspective`, `identity`) or a custom planar CRS plugin.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MapProjection {
    name: ProjectionName,
    surface: ProjectionSurface,
}

impl Default for MapProjection {
    fn default() -> Self {
        Self::mercator()
    }
}

impl MapProjection {
    /// Built-in Web Mercator projection (`"mercator"`).
    #[must_use]
    pub fn mercator() -> Self {
        Self { name: ProjectionName::MERCATOR, surface: ProjectionSurface::Planar(WorldMapping::default()) }
    }

    /// Built-in spherical vertical perspective projection (`"vertical-perspective"`).
    #[must_use]
    pub fn vertical_perspective() -> Self {
        Self { name: ProjectionName::VERTICAL_PERSPECTIVE, surface: ProjectionSurface::Spherical }
    }

    /// Built-in identity planar projection (`"identity"`).
    #[must_use]
    pub fn identity() -> Self {
        Self::from_crs(Arc::new(Crs::identity()))
    }

    /// A planar projection backed by a registered [`Crs`].
    #[must_use]
    pub fn from_crs(crs: Arc<Crs>) -> Self {
        let name = ProjectionName::from(crs.name.as_str());
        Self { name, surface: ProjectionSurface::Planar(WorldMapping::new(crs)) }
    }

    /// A planar projection wrapping a [`WorldMapping`].
    #[must_use]
    pub fn planar(world: WorldMapping) -> Self {
        let name = ProjectionName::from(world.name());
        Self { name, surface: ProjectionSurface::Planar(world) }
    }

    /// The projection's registered name (`"mercator"`, `"vertical-perspective"`,
    /// `"identity"`, `"EPSG:3413"`, etc.).
    #[must_use]
    pub fn name(&self) -> &str {
        self.name.as_str()
    }

    /// The projection's name as a [`ProjectionName`].
    #[must_use]
    pub fn projection_name(&self) -> &ProjectionName {
        &self.name
    }

    /// The surface this projection draws onto.
    #[must_use]
    pub fn surface(&self) -> &ProjectionSurface {
        &self.surface
    }

    /// Whether this projection draws onto the 3D sphere.
    #[must_use]
    pub fn is_spherical(&self) -> bool {
        matches!(self.surface, ProjectionSurface::Spherical)
    }

    /// Whether this projection can blend smoothly with `other` (identical, or a
    /// blend between spherical vertical perspective and Web Mercator).
    #[must_use]
    pub fn can_blend_with(&self, other: &Self) -> bool {
        self == other
            || (self.is_spherical() && matches!(&other.surface, ProjectionSurface::Planar(w) if *w == MERCATOR))
            || (other.is_spherical() && matches!(&self.surface, ProjectionSurface::Planar(w) if *w == MERCATOR))
    }

    /// How longitude and latitude map to the world square: this projection's
    /// planar mapping, or Web Mercator's for a spherical projection.
    #[must_use]
    pub fn world(&self) -> &WorldMapping {
        match &self.surface {
            ProjectionSurface::Planar(world) => world,
            ProjectionSurface::Spherical => &MERCATOR,
        }
    }
}

/// The style's root `projection` object.
///
/// Its `type` is a projection name, the `globe` preset, or a transition or
/// zoom expression between `mercator`, `vertical-perspective`, and `globe`.
/// `identity` and custom namespaced projections (`EPSG:3413`,
/// `org.maplibre.mlnrs.plugin.planar`, ...) are accepted as plain constant names only,
/// never inside transitions or expressions.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Projection {
    kind: PropertyValue<ProjectionDefinition>,
}

impl Projection {
    #[must_use]
    pub fn new() -> Self {
        Projection::default()
    }

    #[cfg(test)]
    pub(crate) fn set_property(
        &mut self,
        name: &str,
        value: &Convertible<'_>,
        functions: &Arc<Functions>,
    ) -> Option<Error> {
        if name != "type" {
            return Some(Error::new("projection doesn't support this property"));
        }
        let mut error = Error::default();
        if self.set_type_json(value, functions, &mut error).is_none() {
            return Some(error);
        }
        None
    }

    #[must_use]
    pub(crate) fn property(&self, name: &str) -> StyleProperty {
        if name != "type" {
            return StyleProperty::default();
        }
        make_style_property(&self.kind)
    }

    #[must_use]
    pub(crate) fn default_type() -> ProjectionDefinition {
        ProjectionDefinition::default()
    }

    /// The `type` property value: undefined (defaults to `mercator`), a
    /// constant [`ProjectionDefinition`], or an expression.
    #[must_use]
    pub fn kind(&self) -> PropertyValue<ProjectionDefinition> {
        self.kind.clone()
    }

    /// Sets `type` to a constant projection definition or an expression.
    pub fn set_type(&mut self, kind: PropertyValue<ProjectionDefinition>) {
        self.kind = kind;
    }

    /// If `type` is a plain single projection name (`from == to`, `transition ==
    /// 1.0`), returns that name; `None` when unset, a transition, or an
    /// expression.
    #[must_use]
    pub fn plain_name(&self) -> Option<&str> {
        let def = self.kind.as_constant()?;
        (def.from == def.to && def.transition == 1.0).then_some(def.from.as_str())
    }

    /// Sets `type` to a single projection name (built-in, `globe` preset, or
    /// namespaced plugin name). Fails with
    /// [`ErrorKind::InvalidArgument`](crate::error::ErrorKind) for an invalid
    /// name.
    pub fn set_name(&mut self, name: &str) -> Result<(), crate::error::Error> {
        if !is_valid_projection_name(name) {
            return Err(crate::error::Error::invalid_argument(format!(
                "\"{name}\" is not a valid projection name: use mercator, vertical-perspective, globe, identity, or a \
                 namespaced name with a colon or dot"
            )));
        }
        self.kind = PropertyValue::Constant(ProjectionDefinition::new(name));
        Ok(())
    }

    /// Whether the type reads the global state property `name`, or any
    /// global state property when `name` is `None`.
    #[must_use]
    pub(crate) fn reads_global_state(&self, name: Option<&str>) -> bool {
        let refs = self.kind.as_expression().and_then(|expression| expression.global_state_refs());
        match (refs, name) {
            (None, _) => false,
            (Some(_), None) => true,
            (Some(refs), Some(name)) => refs.contains(name),
        }
    }

    /// Makes [`evaluate`](Self::evaluate) read `global-state` from
    /// `global_state`.
    pub(crate) fn capture_global_state(&mut self, global_state: &Arc<GlobalStateMap>) {
        if let Some(expression) = self.kind.as_expression_mut() {
            expression.capture_global_state(Some(Arc::clone(global_state)));
        }
    }

    /// How finely tiles are subdivided while this projection shows any of
    /// the sphere: the globe granularity for a projection that can draw the
    /// sphere at some zoom, none for any constant planar projection.
    #[must_use]
    pub fn subdivision_granularity(&self) -> SubdivisionGranularitySetting {
        if self.kind.is_undefined()
            || self.kind.as_constant().is_some_and(|def| {
                def.from == def.to
                    && def.from != ProjectionName::GLOBE
                    && def.from != ProjectionName::VERTICAL_PERSPECTIVE
            })
        {
            return SubdivisionGranularitySetting::none();
        }
        SubdivisionGranularitySetting::globe()
    }

    /// The definition at `zoom` and the style's global state, with the `globe`
    /// preset resolved; `mercator` when the style does not set one.
    #[must_use]
    pub fn evaluate(&self, zoom: f64) -> ProjectionDefinition {
        let definition = match &self.kind {
            PropertyValue::Undefined => Projection::default_type(),
            PropertyValue::Constant(definition) => definition.clone(),
            PropertyValue::Expression(expression) => {
                expression.evaluate(&EvaluationContext::new(zoom), Projection::default_type())
            }
        };
        definition.at_zoom(zoom)
    }

    /// Sets `type` from its style JSON `value`, whose expressions parse
    /// against `functions`. `None`, with `error` set, for a value that is no
    /// projection.
    fn set_type_json(&mut self, value: &Convertible<'_>, functions: &Arc<Functions>, error: &mut Error) -> Option<()> {
        if let Some(name) = value.to_string()
            && !is_interpolable_projection_name(&name)
            && is_plain_only_projection_name(&name)
        {
            self.kind = PropertyValue::Constant(ProjectionDefinition::new(name));
            return Some(());
        }
        let kind = convert_property_value::<ProjectionDefinition>(
            value,
            error,
            ParseOptions { allow_data_expressions: false, convert_tokens: false, interpolated: true },
            functions,
        )?;
        if let Err(elevation) = check_elevation(kind.dependencies(), false) {
            *error = elevation;
            return None;
        }
        self.set_type(kind);
        Some(())
    }
}

/// Converts the style's `projection`, whose expressions parse against
/// `functions`.
pub fn convert_projection(
    value: &Convertible<'_>,
    functions: &Arc<Functions>,
    error: &mut Error,
) -> Option<Projection> {
    if !value.is_object() {
        error.message = "projection must be an object".to_owned();
        return None;
    }

    let mut projection = Projection::new();

    if let Some(kind) = value.object_member("type") {
        projection.set_type_json(&kind, functions, error)?;
    }

    Some(projection)
}

#[cfg(test)]
#[path = "projection_test.rs"]
mod tests;
