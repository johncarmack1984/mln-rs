use std::sync::Arc;

use crate::collections::VecSet;
use crate::conversion::to_value::ValueFactory;
use crate::conversion::{Convertible, Error};
use crate::crs::{Crs, MERCATOR, WorldMapping};
use crate::expression::{
    Dependency, EvaluationContext, Expr, Functions, GlobalStateMap, Value, ValueConverter, collect_global_state_refs,
};
use crate::property::convert::{ParseOptions, ParsedTyped, check_elevation, parse_typed_value};
use crate::property::schema::{Kind, StyleProperty};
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

/// Expression-valued `projection.type`.
#[derive(Clone, Debug)]
pub struct ProjectionExpr {
    expression: Arc<Expr>,
    default_value: Option<Value>,
    captured_global_state: Option<Arc<GlobalStateMap>>,
    global_state_refs: Option<Arc<VecSet<String>>>,
}

impl PartialEq for ProjectionExpr {
    fn eq(&self, other: &Self) -> bool {
        let same_gs = match (&self.captured_global_state, &other.captured_global_state) {
            (None, None) => true,
            (Some(a), Some(b)) => Arc::ptr_eq(a, b) || a == b,
            _ => false,
        };
        same_gs
            && self.default_value == other.default_value
            && (Arc::ptr_eq(&self.expression, &other.expression) || self.expression == other.expression)
    }
}

impl ProjectionExpr {
    fn new(expression: Arc<Expr>, default_value: Option<Value>) -> Self {
        let global_state_refs = if expression.has(Dependency::GLOBAL_STATE) {
            let mut refs = VecSet::new();
            collect_global_state_refs(expression.as_ref(), &mut refs);
            Some(Arc::new(refs))
        } else {
            None
        };
        Self { expression, default_value, captured_global_state: None, global_state_refs }
    }

    #[must_use]
    pub fn expression(&self) -> &Expr {
        self.expression.as_ref()
    }

    #[must_use]
    pub fn is_zoom_constant(&self) -> bool {
        !self.expression.has(Dependency::ZOOM)
    }

    fn evaluate(&self, zoom: f64) -> ProjectionDefinition {
        let context = EvaluationContext::new(zoom).with_global_state(self.captured_global_state.as_deref());
        ProjectionDefinition::evaluate(&self.expression, &context)
            .or_else(|| self.default_value.as_ref().and_then(ProjectionDefinition::from_expression_value))
            .unwrap_or_default()
    }
}

/// Value of the style's `projection.type` property.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum ProjectionKind {
    #[default]
    Undefined,
    Constant(ProjectionDefinition),
    Expression(ProjectionExpr),
}

impl ProjectionKind {
    #[must_use]
    pub const fn is_undefined(&self) -> bool {
        matches!(self, Self::Undefined)
    }

    #[must_use]
    pub fn as_constant(&self) -> Option<&ProjectionDefinition> {
        match self {
            Self::Constant(def) => Some(def),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_expression(&self) -> Option<&ProjectionExpr> {
        match self {
            Self::Expression(expr) => Some(expr),
            _ => None,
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
    kind: ProjectionKind,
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
        match &self.kind {
            ProjectionKind::Undefined => StyleProperty::default(),
            ProjectionKind::Constant(def) => StyleProperty::new(def.make_value(), Kind::Constant),
            ProjectionKind::Expression(expr) => StyleProperty::new(expr.expression.serialize(), Kind::Expression),
        }
    }

    #[must_use]
    pub(crate) fn default_type() -> ProjectionDefinition {
        ProjectionDefinition::default()
    }

    /// The `type` property value: undefined (defaults to `mercator`), a
    /// constant [`ProjectionDefinition`], or an expression.
    #[must_use]
    pub fn kind(&self) -> ProjectionKind {
        self.kind.clone()
    }

    /// Sets `type` to a constant projection definition or an expression.
    pub fn set_type(&mut self, kind: ProjectionKind) {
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
        self.kind = ProjectionKind::Constant(ProjectionDefinition::new(name));
        Ok(())
    }

    /// Whether the type reads the global state property `name`, or any
    /// global state property when `name` is `None`.
    #[must_use]
    pub(crate) fn reads_global_state(&self, name: Option<&str>) -> bool {
        let refs = self.kind.as_expression().and_then(|e| e.global_state_refs.as_deref());
        match (refs, name) {
            (None, _) => false,
            (Some(_), None) => true,
            (Some(refs), Some(name)) => refs.contains(name),
        }
    }

    /// Makes [`evaluate`](Self::evaluate) read `global-state` from
    /// `global_state`.
    pub(crate) fn capture_global_state(&mut self, global_state: &Arc<GlobalStateMap>) {
        if let ProjectionKind::Expression(expr) = &mut self.kind
            && expr.expression.has(Dependency::GLOBAL_STATE)
        {
            expr.captured_global_state = Some(Arc::clone(global_state));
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
            ProjectionKind::Undefined => Projection::default_type(),
            ProjectionKind::Constant(definition) => definition.clone(),
            ProjectionKind::Expression(expression) => expression.evaluate(zoom),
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
            self.kind = ProjectionKind::Constant(ProjectionDefinition::new(name));
            return Some(());
        }
        let parsed = parse_typed_value::<ProjectionDefinition>(
            value,
            ParseOptions { allow_data_expressions: false, convert_tokens: false, interpolated: true },
            functions,
            error,
        )?;
        match parsed {
            ParsedTyped::Undefined => self.kind = ProjectionKind::Undefined,
            ParsedTyped::Constant(def) => self.kind = ProjectionKind::Constant(def),
            ParsedTyped::Expression { expr, default } => {
                if let Err(elevation) = check_elevation(expr.dependencies(), false) {
                    *error = elevation;
                    return None;
                }
                self.kind = ProjectionKind::Expression(ProjectionExpr::new(expr, default));
            }
        }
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
