use std::fmt;
use std::ops::Deref;
use std::sync::Arc;

use crate::feature::Value;
use crate::interpolate::{Interpolate, interpolate};

/// Maximum UTF-8 byte length of a projection name (excluding NUL terminator).
pub const MAX_PROJECTION_NAME_LEN: usize = 127;

const MERCATOR_NAME: &str = "mercator";
const VERTICAL_PERSPECTIVE_NAME: &str = "vertical-perspective";
const GLOBE_NAME: &str = "globe";
const IDENTITY_NAME: &str = "identity";

/// The name of a map projection (or the style spec's `globe` preset).
///
/// Built-in names (`mercator`, `vertical-perspective`, `globe`, `identity`)
/// borrow static strings with zero allocation; custom namespaced names share an
/// `Arc<str>` so cloning is O(1).
#[derive(Clone)]
pub struct ProjectionName(NameInner);

#[derive(Clone)]
enum NameInner {
    Static(&'static str),
    Owned(Arc<str>),
}

impl ProjectionName {
    /// Built-in Web Mercator projection (`"mercator"`).
    pub const MERCATOR: Self = Self(NameInner::Static(MERCATOR_NAME));
    /// Built-in spherical vertical perspective projection (`"vertical-perspective"`).
    pub const VERTICAL_PERSPECTIVE: Self = Self(NameInner::Static(VERTICAL_PERSPECTIVE_NAME));
    /// Style-spec globe preset (`"globe"`), which expands to
    /// `vertical-perspective` handing over to `mercator` between zoom 11 and 12.
    pub const GLOBE: Self = Self(NameInner::Static(GLOBE_NAME));
    /// Built-in identity planar projection (`"identity"`).
    pub const IDENTITY: Self = Self(NameInner::Static(IDENTITY_NAME));

    #[must_use]
    pub fn as_str(&self) -> &str {
        match &self.0 {
            NameInner::Static(s) => s,
            NameInner::Owned(s) => s,
        }
    }

    fn from_str_or_static(name: &str) -> Self {
        match name {
            MERCATOR_NAME => Self::MERCATOR,
            VERTICAL_PERSPECTIVE_NAME => Self::VERTICAL_PERSPECTIVE,
            GLOBE_NAME => Self::GLOBE,
            IDENTITY_NAME => Self::IDENTITY,
            other => Self(NameInner::Owned(Arc::from(other))),
        }
    }
}

impl Default for ProjectionName {
    fn default() -> Self {
        Self::MERCATOR
    }
}

impl Deref for ProjectionName {
    type Target = str;

    fn deref(&self) -> &str {
        self.as_str()
    }
}

impl AsRef<str> for ProjectionName {
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

impl fmt::Debug for ProjectionName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self.as_str(), f)
    }
}

impl fmt::Display for ProjectionName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl Eq for ProjectionName {}

impl PartialEq for ProjectionName {
    fn eq(&self, other: &Self) -> bool {
        self.as_str() == other.as_str()
    }
}

impl PartialEq<str> for ProjectionName {
    fn eq(&self, other: &str) -> bool {
        self.as_str() == other
    }
}

impl PartialEq<&str> for ProjectionName {
    fn eq(&self, other: &&str) -> bool {
        self.as_str() == *other
    }
}

impl From<&str> for ProjectionName {
    fn from(name: &str) -> Self {
        Self::from_str_or_static(name)
    }
}

impl From<String> for ProjectionName {
    fn from(name: String) -> Self {
        match name.as_str() {
            MERCATOR_NAME => Self::MERCATOR,
            VERTICAL_PERSPECTIVE_NAME => Self::VERTICAL_PERSPECTIVE,
            GLOBE_NAME => Self::GLOBE,
            IDENTITY_NAME => Self::IDENTITY,
            _ => Self(NameInner::Owned(Arc::from(name))),
        }
    }
}

impl mln_wire::Wire for ProjectionName {
    fn write(&self, w: &mut mln_wire::Writer<'_>) {
        mln_wire::write_str(w, self.as_str());
    }

    fn read(r: &mut mln_wire::Reader<'_>) -> Option<Self> {
        Some(Self::from_str_or_static(mln_wire::read_str(r)?))
    }
}

/// Whether `name` is one of the style-spec projection names allowed inside
/// transitions and expressions (`mercator`, `vertical-perspective`, or the
/// `globe` preset).
#[must_use]
pub(crate) fn is_interpolable_projection_name(name: &str) -> bool {
    matches!(name, MERCATOR_NAME | VERTICAL_PERSPECTIVE_NAME | GLOBE_NAME)
}

/// Whether `name` is a valid custom namespaced projection name: non-empty,
/// at most [`MAX_PROJECTION_NAME_LEN`] UTF-8 bytes, free of NUL bytes, and
/// containing a colon (such as `EPSG:3413`) or a dot (such as
/// `org.maplibre.mlnrs.plugin.planar`).
#[must_use]
pub(crate) fn is_namespaced_projection_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= MAX_PROJECTION_NAME_LEN
        && !name.as_bytes().contains(&0)
        && (name.contains(':') || name.contains('.'))
}

/// Whether `name` is allowed only as a plain constant `projection.type`
/// (never inside an expression or transition): built-in `identity` or a
/// custom namespaced name.
#[must_use]
pub(crate) fn is_plain_only_projection_name(name: &str) -> bool {
    name == IDENTITY_NAME || is_namespaced_projection_name(name)
}

/// Whether `name` is any syntactically valid style-spec `projection.type`
/// string.
#[must_use]
pub(crate) fn is_valid_projection_name(name: &str) -> bool {
    is_interpolable_projection_name(name) || is_plain_only_projection_name(name)
}

/// The value of the style's `projection.type`: a single projection (`from ==
/// to`), or a transition between two, matching the style spec's
/// `[from, to, transition]: [string, string, number]`.
#[derive(Clone, Debug, PartialEq, mln_wire::Wire)]
pub struct ProjectionDefinition {
    pub from: ProjectionName,
    pub to: ProjectionName,
    pub transition: f64,
}

impl Default for ProjectionDefinition {
    fn default() -> Self {
        ProjectionDefinition { from: ProjectionName::MERCATOR, to: ProjectionName::MERCATOR, transition: 1.0 }
    }
}

impl ProjectionDefinition {
    #[must_use]
    pub fn new(name: impl Into<ProjectionName>) -> Self {
        let name = name.into();
        ProjectionDefinition { from: name.clone(), to: name, transition: 1.0 }
    }

    #[must_use]
    pub fn between(from: impl Into<ProjectionName>, to: impl Into<ProjectionName>, transition: f64) -> Self {
        ProjectionDefinition { from: from.into(), to: to.into(), transition }
    }

    /// The definition that draws this one at `zoom`, with the `globe` preset
    /// resolved: `globe` is `vertical-perspective` up to zoom 11 and `mercator`
    /// from zoom 12, blended in between.
    #[must_use]
    pub fn at_zoom(&self, zoom: f64) -> ProjectionDefinition {
        const GLOBE_TO_MERCATOR_START_ZOOM: f64 = 11.0;
        const GLOBE_TO_MERCATOR_END_ZOOM: f64 = 12.0;
        if self.from != ProjectionName::GLOBE && self.to != ProjectionName::GLOBE {
            return self.clone();
        }
        let globe_share = 1.0
            - ((zoom - GLOBE_TO_MERCATOR_START_ZOOM) / (GLOBE_TO_MERCATOR_END_ZOOM - GLOBE_TO_MERCATOR_START_ZOOM))
                .clamp(0.0, 1.0);
        let share = |end: &ProjectionName| match end.as_str() {
            GLOBE_NAME => globe_share,
            VERTICAL_PERSPECTIVE_NAME => 1.0,
            _ => 0.0,
        };
        let globe = if self.from == self.to {
            share(&self.from)
        } else {
            interpolate(&share(&self.from), &share(&self.to), self.transition.clamp(0.0, 1.0))
        };
        if globe >= 1.0 {
            return ProjectionDefinition::new(ProjectionName::VERTICAL_PERSPECTIVE);
        }
        if globe <= 0.0 {
            return ProjectionDefinition::new(ProjectionName::MERCATOR);
        }
        ProjectionDefinition::between(ProjectionName::VERTICAL_PERSPECTIVE, ProjectionName::MERCATOR, 1.0 - globe)
    }

    /// How far the definition is toward the sphere: 0 is flat, 1 is the sphere.
    #[must_use]
    pub fn transition_state(&self) -> f64 {
        let is_sphere = |name: &ProjectionName| matches!(name.as_str(), VERTICAL_PERSPECTIVE_NAME | GLOBE_NAME);
        if self.from == self.to {
            return if is_sphere(&self.from) { 1.0 } else { 0.0 };
        }
        // A transition past either end, from a literal or an overshooting
        // curve, holds at that end's projection.
        let share = self.transition.clamp(0.0, 1.0);
        match (is_sphere(&self.from), is_sphere(&self.to)) {
            (true, false) => 1.0 - share,
            (false, true) => share,
            (true, true) => 1.0,
            (false, false) => 0.0,
        }
    }

    #[must_use]
    pub fn serialize(&self) -> Value {
        if self.from == self.to && self.transition == 1.0 {
            return Value::String(self.from.as_str().to_owned());
        }
        Value::Array(vec![
            Value::String(self.from.as_str().to_owned()),
            Value::String(self.to.as_str().to_owned()),
            Value::Double(self.transition),
        ])
    }
}

impl Interpolate for ProjectionDefinition {
    fn interpolate(&self, to: &Self, t: f64) -> Self {
        if self.from == self.to && to.from == to.to {
            return ProjectionDefinition::between(self.from.clone(), to.to.clone(), t);
        }
        // A stop that is already between two projections keeps its share of
        // the globe.
        ProjectionDefinition::between(
            ProjectionName::MERCATOR,
            ProjectionName::VERTICAL_PERSPECTIVE,
            interpolate(&self.transition_state(), &to.transition_state(), t),
        )
    }
}
