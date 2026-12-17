// `TextVariableAnchorType` is an alias of `SymbolAnchorType`: a variable
// anchor takes the values of `text-anchor`.

use std::str::FromStr;

use crate::error::ParseEnumError;

/// Defines a `#[repr(u8)]` style-spec enum with its `as_str` / `FromStr`
/// mapping, and for style properties its `Interpolate`, `Converter`,
/// `ValueFactory`, and `ValueConverter` implementations.
macro_rules! style_enum {
    (
        @define
        $(#[$meta:meta])*
        pub enum $t:ident {
            $($(#[$vmeta:meta])* $variant:ident => $name:literal),* $(,)?
        }
    ) => {
        $(#[$meta])*
        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, mln_wire::Wire)]
        #[repr(u8)]
        pub enum $t {
            $($(#[$vmeta])* $variant,)*
        }

        impl $t {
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
                match s {
                    $($name => Ok(Self::$variant),)*
                    _ => Err(ParseEnumError),
                }
            }
        }
    };

    (@property_traits $t:ident) => {
        impl crate::interpolate::Interpolate for $t {
            fn interpolate(&self, _to: &Self, _t: f64) -> Self {
                *self
            }
        }

        impl crate::conversion::to_value::ValueFactory for $t {
            fn make_value(&self) -> crate::feature::Value {
                crate::feature::Value::String(self.as_str().to_owned())
            }
        }

        impl crate::expression::ValueConverter for $t {
            fn expression_type() -> crate::expression::Type {
                crate::expression::Type::String
            }

            fn evaluate(
                expression: &crate::expression::Expr,
                context: &crate::expression::EvaluationContext<'_>,
            ) -> Option<Self> {
                if !expression.has_type(&crate::expression::Type::String) {
                    return Self::from_expression_value(&expression.evaluate(context).ok()?);
                }
                expression.eval_str(context).ok()?.parse().ok()
            }

            fn to_expression_value(&self) -> crate::expression::Value {
                crate::expression::Value::String(self.as_str().to_owned())
            }

            fn from_expression_value(value: &crate::expression::Value) -> Option<Self> {
                match value {
                    crate::expression::Value::String(v) => v.parse().ok(),
                    _ => None,
                }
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
        @unknown_fallback($fallback:ident)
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
                let Some(string) = value.to_string() else {
                    error.message = "value must be a string".to_owned();
                    return None;
                };
                Some(string.parse().unwrap_or(Self::$fallback))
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
                crate::conversion::constant::convert_enum(value, error)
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
    pub enum RasterResamplingType {
        #[default]
        Linear => "linear",
        Nearest => "nearest",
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
    pub enum HillshadeIlluminationAnchorType {
        #[default]
        Map => "map",
        Viewport => "viewport",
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
    }
}

style_enum! {
    pub enum TranslateAnchorType {
        #[default]
        Map => "map",
        Viewport => "viewport",
    }
}

style_enum! {
    pub enum RotateAnchorType {
        #[default]
        Map => "map",
        Viewport => "viewport",
    }
}

style_enum! {
    pub enum CirclePitchScaleType {
        #[default]
        Map => "map",
        Viewport => "viewport",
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
    /// `symbol-height-anchor`: what `symbol-height-offset` is measured from.
    pub enum SymbolHeightAnchorType {
        /// The ground under the symbol: the terrain's height there, or sea level
        /// without terrain.
        #[default]
        Ground => "ground",
        /// Sea level.
        Absolute => "absolute",
    }
}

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

style_enum! {
    pub enum LightAnchorType {
        #[default]
        Map => "map",
        Viewport => "viewport",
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
}
