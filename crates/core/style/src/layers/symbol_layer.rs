// A section can override the foreground and individual palette entries.

use std::borrow::Cow;
use std::sync::Arc;

use crate::collections::{VecMap, VecSet};
use crate::color::Color;
use crate::constants::{LAST_RESORT_ALPHABETIC_FONT, LAST_RESORT_PAN_UNICODE_FONT};
use crate::conversion::{Convertible, Error};
use crate::expression::formatted::TEXT_OVERRIDE_COLORS;
use crate::expression::forms::format_section_override::{FormatSectionOverride, OverrideDefault};
use crate::expression::value::from_expression_value;
use crate::expression::{Expr, Formatted, Functions, Type};
use crate::layer::{FontStack, LayerStyle, PropertyScope, SourceKind, StyleLayerType};
use crate::layers::symbol_layer_properties::{
    SYMBOL_LAYOUT_BY_NAME, SYMBOL_LAYOUT_PROPERTIES, SYMBOL_PAINT_BY_NAME, SYMBOL_PAINT_PROPERTIES, SymbolLayoutStyle,
    SymbolPaint, SymbolPaintStyle, layout_slots, paint_slots,
};
use crate::property::convert::convert_prop_value;
use crate::property::{
    DataDriven, EvalProp, LayerSchema, PaintValues, PropValue, PropertyExpressionInner, Scalar, StyleExpr, ValueKind,
};

/// The `symbol` layer type.
#[derive(Clone, Copy, Debug, Default)]
pub struct Symbol;

pub static SCHEMA: LayerSchema = crate::static_layer_schema!(
    "symbol",
    SourceKind::Geometry,
    true,
    &SYMBOL_PAINT_PROPERTIES,
    &SYMBOL_PAINT_BY_NAME,
    &SYMBOL_LAYOUT_PROPERTIES,
    &SYMBOL_LAYOUT_BY_NAME
)
.with_repaint_rows()
.with_filter_reading_camera();

impl Symbol {
    #[must_use]
    pub fn schema() -> &'static LayerSchema {
        &SCHEMA
    }
}

impl StyleLayerType for Symbol {
    fn schema(&self) -> &LayerSchema {
        &SCHEMA
    }

    fn paint_for_evaluation<'a>(&self, style: &'a LayerStyle) -> Cow<'a, PaintValues> {
        let text_field = SymbolLayoutStyle::new(style.layout()).text_field();
        let sections = SymbolLayerPaintPropertyOverrides::of(text_field);
        let mut paint = Cow::Borrowed(style.paint());
        if sections.foreground
            && let Some(slot) = paint.to_mut().get_mut(paint_slots::TEXT_COLOR)
        {
            slot.value = format_section_override(&slot.value, "text-color".to_owned());
        }
        if !sections.palette.is_empty()
            && let Some(slot) = paint.to_mut().get_mut(paint_slots::TEXT_OVERRIDE_COLORS)
        {
            let mut entries = match std::mem::take(&mut slot.value) {
                PropValue::Map(map) => *map,
                _ => VecMap::new(),
            };
            for key in sections.palette {
                let color = entries.entry(key.clone()).or_default();
                *color = format_section_override(color, key);
            }
            slot.value = PropValue::Map(Box::new(entries));
        }
        paint
    }

    fn paint_lays_out(&self, a: &LayerStyle, b: &LayerStyle) -> bool {
        let left = SymbolPaintStyle::new(a.paint()).text_override_colors().as_map();
        let right = SymbolPaintStyle::new(b.paint()).text_override_colors().as_map();
        !left.into_iter().flat_map(|m| m.keys()).eq(right.into_iter().flat_map(|m| m.keys()))
    }

    fn has_section_overrides(&self, style: &LayerStyle) -> bool {
        SymbolLayerPaintPropertyOverrides::has_overrides(SymbolLayoutStyle::new(style.layout()).text_field())
    }

    fn content_elevation<'a>(&self, style: &'a LayerStyle) -> Option<&'a PropValue> {
        Some(SymbolLayoutStyle::new(style.layout()).symbol_height_offset())
    }

    fn collision_groups<'a>(&self, style: &'a LayerStyle) -> Option<&'a PropValue> {
        Some(SymbolLayoutStyle::new(style.layout()).symbol_collision_groups())
    }

    fn populate_font_stack(&self, style: &LayerStyle, font_stack: &mut VecSet<FontStack>) {
        let layout = SymbolLayoutStyle::new(style.layout());
        if layout.text_field().is_undefined() {
            return;
        }

        match layout.text_font() {
            PropValue::Undefined => {
                font_stack
                    .insert(vec![LAST_RESORT_ALPHABETIC_FONT.to_owned(), LAST_RESORT_PAN_UNICODE_FONT.to_owned()]);
            }
            PropValue::Constant(Scalar::StringVec(constant)) => {
                font_stack.insert(constant.clone());
            }
            PropValue::Expression(function) => {
                for value in function.possible_outputs::<Vec<String>>() {
                    if let Some(value) = value {
                        font_stack.insert(value);
                    } else {
                        break;
                    }
                }
            }
            _ => {}
        }
    }

    fn validate(&self, style: &LayerStyle, warnings: &mut Vec<String>) {
        let layout = SymbolLayoutStyle::new(style.layout());
        if layout.text_field().is_undefined() {
            return;
        }
        if let PropValue::Expression(function) = layout.text_font()
            && function.possible_outputs::<Vec<String>>().into_iter().any(|value| value.is_none())
        {
            warnings.push(format!(
                "Layer '{}' has an invalid value for text-font and will not render text. \
                 Output values must be contained as literals within the expression.",
                style.id
            ));
        }
    }

    fn set_custom_property(
        &self,
        style: &mut Arc<LayerStyle>,
        name: &str,
        scope: Option<PropertyScope>,
        value: &Convertible<'_>,
        functions: &Arc<Functions>,
        experimental_style: bool,
    ) -> Option<Result<(), Error>> {
        if !experimental_style || !matches!(name, TEXT_OVERRIDE_COLORS | "text-field") {
            return None;
        }
        let (prop_scope, slot) = SCHEMA.find(name, scope)?;
        let text = SymbolLayoutStyle::new(style.layout()).text_field();
        let paint = SymbolPaintStyle::new(style.paint()).text_override_colors();
        if prop_scope == PropertyScope::Layout && slot == layout_slots::TEXT_FIELD {
            let spec = SCHEMA.layout.get(slot)?;
            let field = convert_prop_value(spec, value, functions, true).and_then(|field| {
                validate_palette(&field, paint)?;
                Ok(field)
            });
            match field {
                Ok(field) if field != *text => {
                    if let Some(target) = Arc::make_mut(style).layout_mut().get_mut(slot) {
                        *target = field;
                    }
                }
                Err(error) => return Some(Err(error)),
                Ok(_) => {}
            }
            Some(Ok(()))
        } else if prop_scope == PropertyScope::Paint && slot == paint_slots::TEXT_OVERRIDE_COLORS {
            if value.is_object()
                && let Some(error) = value.each_member(|key, _| crate::font_face::palette_index(key).err())
            {
                return Some(Err(error));
            }
            let spec = SCHEMA.paint.get(slot)?;
            let colors = convert_prop_value(spec, value, functions, true).and_then(|colors| {
                validate_palette(text, &colors)?;
                Ok(colors)
            });
            match colors {
                Ok(colors) if colors != *paint => {
                    if let Some(target) = Arc::make_mut(style).paint_mut().get_mut(slot) {
                        target.value = colors;
                    }
                }
                Err(error) => return Some(Err(error)),
                Ok(_) => {}
            }
            Some(Ok(()))
        } else {
            None
        }
    }
}

/// The alternatives of a formatted [`PropValue`], [`EvalProp`], or
/// [`DataDriven<Formatted>`] that section-override analysis reads.
pub enum FormattedValue<'a> {
    Undefined,
    Constant(&'a Formatted),
    Expression(&'a StyleExpr),
}

pub trait AsFormattedValue {
    fn as_formatted_value(&self) -> FormattedValue<'_>;
}

impl AsFormattedValue for PropValue {
    fn as_formatted_value(&self) -> FormattedValue<'_> {
        match self {
            PropValue::Constant(Scalar::Formatted(c)) => FormattedValue::Constant(c),
            PropValue::Expression(e) => FormattedValue::Expression(e),
            _ => FormattedValue::Undefined,
        }
    }
}

impl AsFormattedValue for EvalProp {
    fn as_formatted_value(&self) -> FormattedValue<'_> {
        match self {
            EvalProp::Constant(Scalar::Formatted(c)) => FormattedValue::Constant(c),
            EvalProp::CrossFaded(faded) => match &faded.to {
                Scalar::Formatted(c) => FormattedValue::Constant(c),
                _ => FormattedValue::Undefined,
            },
            EvalProp::PerFeature { expression, .. } => FormattedValue::Expression(expression),
            EvalProp::Transition(transition) => transition.to.as_formatted_value(),
            _ => FormattedValue::Undefined,
        }
    }
}

impl AsFormattedValue for DataDriven<'_, Formatted> {
    fn as_formatted_value(&self) -> FormattedValue<'_> {
        self.raw().as_formatted_value()
    }
}

/// The overrides that any branch of a formatted text expression can supply.
#[derive(Default)]
pub struct SymbolLayerPaintPropertyOverrides {
    foreground: bool,
    palette: VecSet<String>,
}

impl SymbolLayerPaintPropertyOverrides {
    fn literal(&mut self, formatted: &Formatted) {
        for section in &formatted.sections {
            self.foreground |= section.text_color.is_some();
            if let Some(colors) = &section.override_colors {
                self.palette.extend(colors.keys().cloned());
            }
        }
    }

    fn expression(&mut self, expr: &Expr) {
        if let Some(format) = expr.as_format() {
            for section in format.sections() {
                self.foreground |= section.text_color.is_some();
                self.palette.extend(section.override_colors.keys().cloned());
            }
        } else if let Some(value) = expr.literal_value() {
            if expr.ty() == Type::Formatted
                && let Some(formatted) = from_expression_value::<Formatted>(value)
            {
                self.literal(&formatted);
            }
        } else {
            expr.each_child(&mut |child| self.expression(child));
        }
    }

    fn of(formatted: &dyn AsFormattedValue) -> Self {
        let mut result = Self::default();
        match formatted.as_formatted_value() {
            FormattedValue::Constant(value) => result.literal(value),
            FormattedValue::Expression(value) => result.expression(value.expression()),
            FormattedValue::Undefined => {}
        }
        result
    }

    pub fn has_overrides(formatted: &dyn AsFormattedValue) -> bool {
        let overrides = Self::of(formatted);
        overrides.foreground || !overrides.palette.is_empty()
    }
}

/// The layer and all sections share the three RGB coverage channels.
fn validate_palette(text: &PropValue, paint: &PropValue) -> Result<(), Error> {
    let mut keys = SymbolLayerPaintPropertyOverrides::of(text).palette;
    if let Some(map) = paint.as_map() {
        keys.extend(map.keys().cloned());
    }
    if keys.len() > 3 {
        return Err(Error::new(format!(
            "'{TEXT_OVERRIDE_COLORS}' supports at most three distinct indices across the layer and its sections"
        )));
    }
    Ok(())
}

impl<'a> SymbolPaint<'a> {
    /// Paint rows and coverage masks use the same sorted key order.
    #[must_use]
    pub fn palette_color(self, channel: usize) -> DataDriven<'a, Color> {
        static UNUSED: EvalProp = EvalProp::Constant(Scalar::Color(Color::black()));
        self.text_override_colors().get_index(channel).map_or(DataDriven::new(&UNUSED), |(_, v)| v)
    }
}

/// A section overrides this paint input wherever it supplies its own color.
pub(crate) fn format_section_override(value: &PropValue, key: String) -> PropValue {
    let default = match value {
        PropValue::Constant(Scalar::Color(color)) => OverrideDefault::Constant(*color),
        PropValue::Expression(expression) => OverrideDefault::Expression {
            expression: Arc::clone(expression.shared_expression()),
            captured_global_state: expression.captured_global_state().cloned(),
        },
        _ => OverrideDefault::Undefined,
    };
    PropValue::Expression(PropertyExpressionInner::from_expr(
        FormatSectionOverride::new_expr(default, key),
        ValueKind::Color,
    ))
}
