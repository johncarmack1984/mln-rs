//! Style extension members, compiled camera/zoom expressions, and multi-part plugin registration.

use std::any::Any;

use crate::backend::{CompiledExprHandle, ExprCompileCxBackend, StyleViewBackend};
use crate::error::Result;
use crate::layer::LayerPlugin;
use crate::types::{Color, Vec2};

/// Where a style extension member appears in style JSON.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemberPlace {
    /// The style's root object.
    Root,
    /// Any layer object in the style.
    Layer,
}

#[derive(Debug)]
enum ExprInner<T> {
    Constant(T),
    Host(Box<dyn CompiledExprHandle>),
}

/// A compiled constant or camera/zoom/global-state expression for a style
/// extension member.
///
/// Built via [`ExprCompileCx`] during [`StyleMember::parse`] (or inline via
/// [`CompiledExpr::constant`]) and evaluated in [`crate::EvaluateCx`].
#[derive(Debug)]
pub struct CompiledExpr<T> {
    inner: ExprInner<T>,
}

impl<T> CompiledExpr<T> {
    /// Creates an inline constant expression that requires no host evaluation.
    #[must_use]
    pub const fn constant(value: T) -> Self {
        Self { inner: ExprInner::Constant(value) }
    }

    #[doc(hidden)]
    #[must_use]
    pub fn from_handle(inner: Box<dyn CompiledExprHandle>) -> Self {
        Self { inner: ExprInner::Host(inner) }
    }

    #[doc(hidden)]
    #[must_use]
    pub fn constant_value(&self) -> Option<&T> {
        match &self.inner {
            ExprInner::Constant(value) => Some(value),
            ExprInner::Host(_) => None,
        }
    }

    #[doc(hidden)]
    #[must_use]
    pub fn handle(&self) -> Option<&dyn CompiledExprHandle> {
        match &self.inner {
            ExprInner::Constant(_) => None,
            ExprInner::Host(handle) => Some(&**handle),
        }
    }
}

/// Host context passed to [`StyleMember::parse`] for compiling embedded
/// camera/zoom/global-state expressions.
pub struct ExprCompileCx<'a> {
    backend: &'a mut dyn ExprCompileCxBackend,
}

impl<'a> ExprCompileCx<'a> {
    #[doc(hidden)]
    #[must_use]
    pub fn from_backend(backend: &'a mut dyn ExprCompileCxBackend) -> Self {
        Self { backend }
    }

    /// Compiles a JSON number constant, legacy stops object, or
    /// camera/zoom/global-state expression into a [`CompiledExpr<f32>`].
    ///
    /// Data expressions (`["get", ...]`, feature-state, etc.) are rejected.
    pub fn compile_f32(&mut self, json: &str) -> Result<CompiledExpr<f32>> {
        self.backend.compile_f32(json)
    }

    /// Compiles a JSON color string, legacy stops object, or
    /// camera/zoom/global-state expression into a [`CompiledExpr<Color>`].
    ///
    /// Data expressions (`["get", ...]`, feature-state, etc.) are rejected.
    pub fn compile_color(&mut self, json: &str) -> Result<CompiledExpr<Color>> {
        self.backend.compile_color(json)
    }

    /// Compiles a JSON 2-element number array, legacy stops object, or
    /// camera/zoom/global-state expression into a [`CompiledExpr<Vec2>`].
    ///
    /// Data expressions (`["get", ...]`, feature-state, etc.) are rejected.
    pub fn compile_vec2(&mut self, json: &str) -> Result<CompiledExpr<Vec2>> {
        self.backend.compile_vec2(json)
    }
}

/// A namespaced style extension member (`<namespace>:<name>`) on the style root
/// or on every layer.
pub trait StyleMember: Send + Sync + 'static {
    /// Namespaced JSON key, e.g. `"org.example:weight"`.
    fn name(&self) -> &str;

    /// Whether this member appears on the style root or on any layer.
    fn place(&self) -> MemberPlace;

    /// Parses and validates `json` once when the style is loaded or edited.
    fn parse(&self, json: &str, cx: &mut ExprCompileCx<'_>) -> Result<Box<dyn Any + Send + Sync>>;
}

/// Read-only view of a style for feature transforms.
pub struct StyleView<'a> {
    backend: &'a dyn StyleViewBackend,
}

impl<'a> StyleView<'a> {
    #[doc(hidden)]
    #[must_use]
    pub fn from_backend(backend: &'a dyn StyleViewBackend) -> Self {
        Self { backend }
    }

    /// Returns the parsed value of root extension member `name`, if set and of type `T`.
    #[must_use]
    pub fn root_member<T: 'static>(&self, name: &str) -> Option<&T> {
        self.backend.root_member_any(name)?.downcast_ref()
    }

    /// Returns the number of layers in the style.
    #[must_use]
    pub fn layer_count(&self) -> usize {
        self.backend.layer_count()
    }

    /// Returns the ID of the layer at `index`, if in range.
    #[must_use]
    pub fn layer_id(&self, index: usize) -> Option<&str> {
        self.backend.layer_id(index)
    }

    /// Returns the style layer type name of the layer at `index` (e.g.
    /// `"fill-extrusion"`, `"org.maplibre.mlnrs.plugin.clip"`), if in range.
    #[must_use]
    pub fn layer_type(&self, index: usize) -> Option<&str> {
        self.backend.layer_type(index)
    }

    /// Returns the source ID of the layer at `index`, if in range and set.
    #[must_use]
    pub fn layer_source(&self, index: usize) -> Option<&str> {
        self.backend.layer_source(index)
    }

    /// Returns the source-layer name of the layer at `index`, if in range and set.
    #[must_use]
    pub fn layer_source_layer(&self, index: usize) -> Option<&str> {
        self.backend.layer_source_layer(index)
    }

    /// Returns whether the layer at `index` has `visibility != "none"`.
    #[must_use]
    pub fn layer_visible(&self, index: usize) -> bool {
        self.backend.layer_visible(index)
    }

    /// Returns `(minzoom, maxzoom)` of the layer at `index`, if in range.
    #[must_use]
    pub fn layer_zoom_range(&self, index: usize) -> Option<(f32, f32)> {
        self.backend.layer_zoom_range(index)
    }

    /// Returns the parsed value of layer extension member `name` on layer `index`,
    /// if in range, set, and of type `T`.
    #[must_use]
    pub fn layer_member<T: 'static>(&self, index: usize, name: &str) -> Option<&T> {
        self.backend.layer_member_any(index, name)?.downcast_ref()
    }
}

/// Host-agnostic registration surface implemented by both in-process
/// (`mln_engine::RegistryBuilder`) and C ABI (`mln_plugin_c::RegistryBuilder`)
/// registry builders.
pub trait PluginRegistrar {
    /// Registers a sprite type, unique within this registry.
    fn add_sprite_plugin<P: crate::SpritePlugin>(&mut self, plugin: P) -> Result<()> {
        let _ = plugin;
        Err(crate::Error::unsupported("sprite plugins are unavailable"))
    }

    /// Registers a custom [`LayerPlugin`].
    fn add_layer_plugin<P: LayerPlugin>(&mut self, plugin: P) -> Result<()>;

    /// Registers a custom [`ExpressionPlugin`](crate::ExpressionPlugin).
    fn add_expression_plugin<P: crate::ExpressionPlugin>(&mut self, plugin: P) -> Result<()>;

    /// Registers a custom [`ProjectionPlugin`](crate::ProjectionPlugin).
    fn add_projection_plugin<P: crate::ProjectionPlugin>(&mut self, plugin: P) -> Result<()>;

    /// Registers a style extension [`StyleMember`].
    fn add_member_plugin<M: StyleMember>(&mut self, member: M) -> Result<()>;

    /// Registers a tile-layout [`FeatureTransform`](crate::FeatureTransform).
    fn add_feature_transform_plugin<T: crate::FeatureTransform>(&mut self, transform: T) -> Result<()>;
}
