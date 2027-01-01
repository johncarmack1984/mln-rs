// Identical style-spec enums share one `#[repr(u8)]` definition via `pub type`
// aliases (`RasterResamplingType`, `HillshadeIlluminationAnchorType`,
// `CirclePitchScaleType`, `LightAnchorType`, `TextVariableAnchorType`,
// `TextOverlapType`), so each set of values has one definition.

use std::str::FromStr;

use crate::error::ParseEnumError;

#[inline(never)]
fn parse_enum_index(s: &str, names: &[&str]) -> Option<u8> {
    let i = names.iter().position(|&name| name == s)?;
    u8::try_from(i).ok()
}

#[inline(never)]
fn write_enum_tag(w: &mut mln_wire::Writer<'_>, index: u8) {
    mln_wire::write_tag(w, u32::from(index));
}

#[inline(never)]
fn read_enum_tag(r: &mut mln_wire::Reader<'_>, count: usize) -> Option<u8> {
    let tag = r.tag()? as usize;
    if tag < count { u8::try_from(tag).ok() } else { r.fail_tag::<u8>() }
}

#[inline(never)]
fn enum_make_value(name: &'static str) -> crate::feature::Value {
    crate::feature::Value::String(name.to_owned())
}

#[inline(never)]
fn enum_to_expression_value(name: &'static str) -> crate::expression::Value {
    crate::expression::Value::String(name.to_owned())
}

#[inline(never)]
fn enum_from_expression_value(value: &crate::expression::Value, names: &[&str]) -> Option<u8> {
    match value {
        crate::expression::Value::String(v) => parse_enum_index(v, names),
        _ => None,
    }
}

#[inline(never)]
fn evaluate_enum_index(
    expression: &crate::expression::Expr,
    context: &crate::expression::EvaluationContext<'_>,
    names: &[&str],
) -> Option<u8> {
    if !expression.has_type(&crate::expression::Type::String) {
        return enum_from_expression_value(&expression.evaluate(context).ok()?, names);
    }
    parse_enum_index(&expression.eval_str(context).ok()?, names)
}

#[inline(never)]
fn convert_enum_index(
    value: &crate::conversion::Convertible<'_>,
    names: &[&str],
    error: &mut crate::conversion::Error,
) -> Option<u8> {
    let Some(string) = value.as_str() else {
        error.message = "value must be a string".to_owned();
        return None;
    };
    let result = parse_enum_index(string, names);
    if result.is_none() {
        error.message = "value must be a valid enumeration value".to_owned();
    }
    result
}

#[inline(never)]
fn convert_enum_index_with_fallback(
    value: &crate::conversion::Convertible<'_>,
    names: &[&str],
    fallback: u8,
    error: &mut crate::conversion::Error,
) -> Option<u8> {
    let Some(string) = value.as_str() else {
        error.message = "value must be a string".to_owned();
        return None;
    };
    Some(parse_enum_index(string, names).unwrap_or(fallback))
}

/// Defines a `#[repr(u8)]` style-spec enum with its `as_str` / `FromStr`
/// mapping, `Wire` encoding, and for style properties its `Interpolate`,
/// `Converter`, `ValueFactory`, and `ValueConverter` implementations.
macro_rules! style_enum {
    (
        @define
        $(#[$meta:meta])*
        pub enum $t:ident {
            $($(#[$vmeta:meta])* $variant:ident => $name:literal),* $(,)?
        }
    ) => {
        $(#[$meta])*
        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
        #[repr(u8)]
        pub enum $t {
            $($(#[$vmeta])* $variant,)*
        }

        impl $t {
            pub const NAMES: &'static [&'static str] = &[$($name,)*];
            pub const VARIANTS: &'static [Self] = &[$(Self::$variant,)*];
            pub const SPEC: crate::property::scalar::EnumSpec =
                crate::property::scalar::EnumSpec::Static(Self::NAMES);

            #[inline]
            fn from_index(index: u8) -> Option<Self> {
                Self::VARIANTS.get(usize::from(index)).copied()
            }

            /// The value's name in a style.
            #[must_use]
            pub const fn as_str(self) -> &'static str {
                match self {
                    $(Self::$variant => $name,)*
                }
            }
        }

        impl FromStr for $t {
            type Err = ParseEnumError;

            fn from_str(s: &str) -> Result<Self, Self::Err> {
                parse_enum_index(s, Self::NAMES).and_then(Self::from_index).ok_or(ParseEnumError)
            }
        }

        impl mln_wire::Wire for $t {
            fn write(&self, w: &mut mln_wire::Writer<'_>) {
                write_enum_tag(w, *self as u8);
            }

            fn read(r: &mut mln_wire::Reader<'_>) -> Option<Self> {
                read_enum_tag(r, Self::VARIANTS.len()).and_then(Self::from_index)
            }
        }
    };

    (@property_traits $t:ident $(, experimental($fallback:ident, $($extra:ident),+))?) => {
        impl crate::interpolate::Interpolate for $t {
            fn interpolate(&self, _to: &Self, _t: f64) -> Self {
                *self
            }
        }

        impl crate::conversion::to_value::ValueFactory for $t {
            fn make_value(&self) -> crate::feature::Value {
                enum_make_value(self.as_str())
            }
        }

        impl crate::property::scalar::ScalarType for $t {
            const KIND: crate::property::scalar::ValueKind = crate::property::scalar::ValueKind::Enum;

            #[inline]
            fn borrow_scalar(scalar: &crate::property::scalar::Scalar) -> Option<&Self> {
                match scalar {
                    crate::property::scalar::Scalar::Enum(index) => Self::VARIANTS.get(usize::from(*index)),
                    _ => None,
                }
            }

            #[inline]
            fn into_scalar(self) -> crate::property::scalar::Scalar {
                crate::property::scalar::Scalar::Enum(u16::from(self as u8))
            }

            #[inline]
            fn default_ref() -> &'static Self {
                &Self::VARIANTS[0]
            }
        }

        impl crate::property::scalar::StyleEnum for $t {
            #[inline]
            fn from_u8(index: u8) -> Option<Self> {
                Self::from_index(index)
            }
        }

        impl crate::expression::ValueConverter for $t {
            $(
                fn experimental_fallback(&self) -> Option<Self> {
                    matches!(self, $(Self::$extra)|+).then_some(Self::$fallback)
                }
            )?

            fn expression_type() -> crate::expression::Type {
                crate::expression::Type::String
            }

            fn evaluate(
                expression: &crate::expression::Expr,
                context: &crate::expression::EvaluationContext<'_>,
            ) -> Option<Self> {
                evaluate_enum_index(expression, context, Self::NAMES).and_then(Self::from_index)
            }

            fn to_expression_value(&self) -> crate::expression::Value {
                enum_to_expression_value(self.as_str())
            }

            fn from_expression_value(value: &crate::expression::Value) -> Option<Self> {
                enum_from_expression_value(value, Self::NAMES).and_then(Self::from_index)
            }
        }
    };

    (
        @names_only
        $(#[$meta:meta])*
        pub enum $t:ident {
            $($body:tt)*
        }
    ) => {
        style_enum!(@define $(#[$meta])* pub enum $t { $($body)* });
    };

    (
        @unknown_fallback($fallback:ident) $( @experimental($($extra:ident),+) )?
        $(#[$meta:meta])*
        pub enum $t:ident {
            $($body:tt)*
        }
    ) => {
        style_enum!(@define $(#[$meta])* pub enum $t { $($body)* });
        style_enum!(@property_traits $t $(, experimental($fallback, $($extra),+))?);

        impl crate::conversion::Converter for $t {
            fn convert(
                value: &crate::conversion::Convertible<'_>,
                error: &mut crate::conversion::Error,
            ) -> Option<Self> {
                convert_enum_index_with_fallback(value, Self::NAMES, Self::$fallback as u8, error)
                    .and_then(Self::from_index)
            }
        }
    };

    (
        $(#[$meta:meta])*
        pub enum $t:ident {
            $($body:tt)*
        }
    ) => {
        style_enum!(@define $(#[$meta])* pub enum $t { $($body)* });
        style_enum!(@property_traits $t);

        impl crate::conversion::Converter for $t {
            fn convert(
                value: &crate::conversion::Convertible<'_>,
                error: &mut crate::conversion::Error,
            ) -> Option<Self> {
                convert_enum_index(value, Self::NAMES, error).and_then(Self::from_index)
            }
        }
    };
}

style_enum! {
    pub enum VisibilityType {
        #[default]
        Visible => "visible",
        None => "none",
    }
}

style_enum! {
    pub enum LineCapType {
        #[default]
        Round => "round",
        Butt => "butt",
        Square => "square",
    }
}

style_enum! {
    pub enum LineJoinType {
        #[default]
        Miter => "miter",
        Bevel => "bevel",
        Round => "round",
    }
}

style_enum! {
    /// How a layer composites onto what's drawn beneath it: `*-layer-blend`.
    pub enum LayerBlendType {
        #[default]
        Normal => "normal",
        Multiply => "multiply",
        Color => "color",
        Luminosity => "luminosity",
        PlusLighter => "plus-lighter",
        Screen => "screen",
        Overlay => "overlay",
        Difference => "difference",
        Exclusion => "exclusion",
        SoftLight => "soft-light",
        HardLight => "hard-light",
        Darken => "darken",
        Lighten => "lighten",
        ColorDodge => "color-dodge",
        ColorBurn => "color-burn",
        Hue => "hue",
        Saturation => "saturation",
    }
}

style_enum! {
    pub enum ResamplingType {
        #[default]
        Linear => "linear",
        Nearest => "nearest",
    }
}

pub type RasterResamplingType = ResamplingType;

style_enum! {
    /// `heatmap-geometry-mode`: the most a line or a polygon is spread out as.
    pub enum HeatmapGeometryModeType {
        /// Every vertex as a point.
        #[default]
        Point => "point",
        /// Lines and polygon outlines along their length.
        Line => "line",
        /// Lines along their length, and polygons over their area.
        Polygon => "polygon",
    }
}

style_enum! {
    pub enum HillshadeMethodType {
        #[default]
        Standard => "standard",
        Combined => "combined",
        Igor => "igor",
        Multidirectional => "multidirectional",
        Basic => "basic",
    }
}

style_enum! {
    @unknown_fallback(Flat)
    @experimental(SideHipped, SideHalfHipped, DoubleSaltbox, QuadrupleSaltbox, Cone, Onion)
    /// A roof shape that isn't one of the spec's is a flat roof, so that a style
    /// with a shape of a later spec still draws.
    pub enum FillExtrusionRoofShapeType {
        #[default]
        Flat => "flat",
        Skillion => "skillion",
        Gabled => "gabled",
        Hipped => "hipped",
        HalfHipped => "half_hipped",
        Pyramidal => "pyramidal",
        Mansard => "mansard",
        Gambrel => "gambrel",
        Saltbox => "saltbox",
        Round => "round",
        Dome => "dome",
        SideHipped => "side_hipped",
        SideHalfHipped => "side_half_hipped",
        DoubleSaltbox => "double_saltbox",
        QuadrupleSaltbox => "quadruple_saltbox",
        Cone => "cone",
        Onion => "onion",
    }
}

style_enum! {
    @unknown_fallback(Along)
    /// How a roof ridge is oriented relative to its footprint when
    /// `fill-extrusion-roof-direction` is omitted. Unknown values fall back to
    /// `along`.
    pub enum FillExtrusionRoofOrientationType {
        #[default]
        Along => "along",
        Across => "across",
    }
}

style_enum! {
    pub enum TranslateAnchorType {
        #[default]
        Map => "map",
        Viewport => "viewport",
    }
}

pub type CirclePitchScaleType = TranslateAnchorType;
pub type HillshadeIlluminationAnchorType = TranslateAnchorType;

style_enum! {
    /// Coordinate frame that the style's directional `light` is anchored to.
    pub enum LightAnchorType {
        /// Aligned to the map's local compass (north and zenith at the center).
        #[default]
        Map => "map",
        /// Aligned to the viewport's rotation.
        Viewport => "viewport",
        /// Experimental: fixed in Earth's 3D planetary frame (subsolar direction
        /// referenced at 0°N, 0°E), independent of camera position and rotation.
        Planet => "org.maplibre.mlnrs:planet",
    }
}

style_enum! {
    pub enum SymbolPlacementType {
        #[default]
        Point => "point",
        Line => "line",
        LineCenter => "line-center",
    }
}

style_enum! {
    /// What a height in meters is measured from.
    pub enum HeightMode {
        /// The terrain beneath the position, or zero without terrain.
        #[default]
        Ground => "ground",
        /// Zero, independently of the terrain.
        Absolute => "absolute",
    }
}

/// What `symbol-height-offset` is measured from.
pub use HeightMode as SymbolHeightAnchorType;

style_enum! {
    pub enum SymbolZOrderType {
        #[default]
        Auto => "auto",
        ViewportY => "viewport-y",
        Source => "source",
    }
}

style_enum! {
    pub enum AlignmentType {
        #[default]
        Map => "map",
        Viewport => "viewport",
        Auto => "auto",
    }
}

style_enum! {
    /// `text-rotation-alignment`: [`AlignmentType`] plus `viewport-glyph`, which
    /// places line labels' glyphs along the line but keeps each one level with
    /// the viewport.
    pub enum TextRotationAlignmentType {
        #[default]
        Map => "map",
        Viewport => "viewport",
        ViewportGlyph => "viewport-glyph",
        Auto => "auto",
    }
}

style_enum! {
    pub enum TextJustifyType {
        #[default]
        Auto => "auto",
        Center => "center",
        Left => "left",
        Right => "right",
    }
}

style_enum! {
    pub enum SymbolAnchorType {
        #[default]
        Center => "center",
        Left => "left",
        Right => "right",
        Top => "top",
        Bottom => "bottom",
        TopLeft => "top-left",
        TopRight => "top-right",
        BottomLeft => "bottom-left",
        BottomRight => "bottom-right",
    }
}

pub type TextVariableAnchorType = SymbolAnchorType;

style_enum! {
    pub enum TextTransformType {
        #[default]
        None => "none",
        Uppercase => "uppercase",
        Lowercase => "lowercase",
    }
}

style_enum! {
    pub enum IconTextFitType {
        #[default]
        None => "none",
        Both => "both",
        Width => "width",
        Height => "height",
    }
}

style_enum! {
    /// The `icon-overlap` and `text-overlap` layout properties.
    pub enum IconOverlapType {
        /// The property isn't set: `icon-allow-overlap` or `text-allow-overlap`
        /// decides instead.
        #[default]
        Undefined => "undefined",
        /// Hidden when it collides with any symbol placed before it.
        Never => "never",
        /// Shown even when it collides with symbols placed before it.
        Always => "always",
        /// Hidden only when it collides with a symbol placed before it with
        /// `Never`.
        Cooperative => "cooperative",
    }
}

pub type TextOverlapType = IconOverlapType;

style_enum! {
    @names_only
    /// The `vertical-align` option of a `format` section: where a text or image
    /// section sits in a line that's taller than it.
    pub enum VerticalAlign {
        /// On the line's baseline.
        #[default]
        Bottom => "bottom",
        Center => "center",
        Top => "top",
    }
}

style_enum! {
    pub enum TextWritingModeType {
        #[default]
        Horizontal => "horizontal",
        Vertical => "vertical",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn visibility_parses_and_prints_its_names() {
        assert_eq!("visible".parse(), Ok(VisibilityType::Visible));
        assert_eq!("none".parse(), Ok(VisibilityType::None));
        assert_eq!("hidden".parse::<VisibilityType>(), Err(ParseEnumError));
        assert_eq!(VisibilityType::None.as_str(), "none");
    }

    #[test]
    fn anchors_parse_and_print_their_names() {
        assert_eq!("bottom-right".parse(), Ok(SymbolAnchorType::BottomRight));
        assert_eq!(TextVariableAnchorType::TopLeft.as_str(), "top-left");
    }

    #[test]
    fn aliased_enums_share_parsing_and_wire_encoding() {
        assert_eq!("nearest".parse(), Ok(RasterResamplingType::Nearest));
        assert_eq!(RasterResamplingType::Nearest, ResamplingType::Nearest);
        assert_eq!("viewport".parse(), Ok(LightAnchorType::Viewport));
        assert_eq!("org.maplibre.mlnrs:planet".parse(), Ok(LightAnchorType::Planet));
        assert_eq!(LightAnchorType::Planet.as_str(), "org.maplibre.mlnrs:planet");
        assert_eq!(CirclePitchScaleType::Map, TranslateAnchorType::Map);
        assert_eq!(HillshadeIlluminationAnchorType::Viewport, TranslateAnchorType::Viewport);

        let bytes = mln_wire::to_vec(&LayerBlendType::Saturation).unwrap();
        assert_eq!(mln_wire::from_slice::<LayerBlendType>(&bytes).unwrap(), LayerBlendType::Saturation);
    }
}
