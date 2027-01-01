// A section can override the foreground and individual palette entries.

use std::borrow::Cow;
use std::sync::Arc;

use crate::collections::VecSet;
use crate::color::Color;
use crate::constants::{LAST_RESORT_ALPHABETIC_FONT, LAST_RESORT_PAN_UNICODE_FONT};
use crate::conversion::{Convertible, Error};
use crate::expression::formatted::TEXT_OVERRIDE_COLORS;
use crate::expression::forms::format_section_override::{FormatSectionOverride, OverrideDefault};
use crate::expression::value::from_expression_value;
use crate::expression::{Expr, Formatted, Functions, Type};
use crate::layer::{FontStack, LayerStyle, LayerTypeInfo, PropertyScope, SourceKind, StyleLayerType};
use crate::layers::symbol_layer_properties::{SymbolLayoutProperties, SymbolPaintProperties};
use crate::property::evaluated::Evaluated;
use crate::property::expression::PropertyExpression;
use crate::property::map::PropertyMapValue;
use crate::property::stage::{PossiblyEvaluated, Transitionable, Unevaluated};
use crate::property::table::{OwnerSlot, Properties};
use crate::property::value::{PropertyValue, StyleValue as _};

/// The `symbol` layer type.
pub struct Symbol;

impl StyleLayerType for Symbol {
    const REPAINT_ROWS: bool = true;
    const INFO: LayerTypeInfo = LayerTypeInfo::borrowed("symbol", SourceKind::Geometry, true);
    const FILTER_READS_CAMERA: bool = true;

    type LayoutProperties = SymbolLayoutProperties<Unevaluated>;
    type PaintProperties = SymbolPaintProperties<Transitionable>;
    type Extra = ();

    fn paint_for_evaluation(style: &LayerStyle<Self>) -> Cow<'_, Self::PaintProperties> {
        let sections = SymbolLayerPaintPropertyOverrides::of(&style.layout.text_field);
        let mut paint = Cow::Borrowed(&style.paint);
        if sections.foreground {
            let color = &mut paint.to_mut().text_color.value;
            *color = format_section_override(color, "text-color".to_owned());
        }
        if !sections.palette.is_empty() {
            let colors = &mut paint.to_mut().text_override_colors.value;
            let mut entries = match std::mem::take(colors) {
                PropertyMapValue::Defined(map) => map,
                PropertyMapValue::Undefined => crate::collections::VecMap::new(),
            };
            for key in sections.palette {
                let color = entries.entry(key.clone()).or_default();
                *color = format_section_override(color, key);
            }
            *colors = PropertyMapValue::Defined(entries);
        }
        paint
    }

    fn paint_lays_out(a: &LayerStyle<Self>, b: &LayerStyle<Self>) -> bool {
        let left = a.paint.text_override_colors.value.entries();
        let right = b.paint.text_override_colors.value.entries();
        !left.into_iter().flat_map(|m| m.keys()).eq(right.into_iter().flat_map(|m| m.keys()))
    }

    fn has_section_overrides(style: &LayerStyle<Self>) -> bool {
        SymbolLayerPaintPropertyOverrides::has_overrides(&style.layout.text_field)
    }

    fn content_elevation(style: &LayerStyle<Self>) -> Option<&PropertyValue<f32>> {
        Some(&style.layout.symbol_height_offset)
    }

    fn collision_groups(style: &LayerStyle<Self>) -> Option<&PropertyValue<Vec<String>>> {
        Some(&style.layout.symbol_collision_groups)
    }

    fn populate_font_stack(style: &LayerStyle<Self>, font_stack: &mut VecSet<FontStack>) {
        if style.layout.text_field.is_undefined() {
            return;
        }

        match &style.layout.text_font {
            PropertyValue::Undefined => {
                font_stack
                    .insert(vec![LAST_RESORT_ALPHABETIC_FONT.to_owned(), LAST_RESORT_PAN_UNICODE_FONT.to_owned()]);
            }
            PropertyValue::Constant(constant) => {
                font_stack.insert(constant.clone());
            }
            PropertyValue::Expression(function) => {
                for value in function.possible_outputs() {
                    if let Some(value) = value {
                        font_stack.insert(value);
                    } else {
                        break;
                    }
                }
            }
        }
    }

    fn validate(style: &LayerStyle<Self>, warnings: &mut Vec<String>) {
        if style.layout.text_field.is_undefined() {
            return;
        }
        if let PropertyValue::Expression(function) = &style.layout.text_font
            && function.possible_outputs().into_iter().any(|value| value.is_none())
        {
            warnings.push(format!(
                "Layer '{}' has an invalid value for text-font and will not render text. \
                 Output values must be contained as literals within the expression.",
                style.id
            ));
        }
    }
}

/// The alternatives of a `PropertyValue<Formatted>` or an
/// `Evaluated<Formatted>` that `has_override` reads.
pub enum FormattedValue<'a> {
    Undefined,
    Constant(&'a Formatted),
    Expression(&'a PropertyExpression<Formatted>),
}

pub trait AsFormattedValue {
    fn as_formatted_value(&self) -> FormattedValue<'_>;
}

impl AsFormattedValue for PropertyValue<Formatted> {
    fn as_formatted_value(&self) -> FormattedValue<'_> {
        match self {
            PropertyValue::Undefined => FormattedValue::Undefined,
            PropertyValue::Constant(c) => FormattedValue::Constant(c),
            PropertyValue::Expression(e) => FormattedValue::Expression(e),
        }
    }
}

impl AsFormattedValue for Evaluated<Formatted> {
    fn as_formatted_value(&self) -> FormattedValue<'_> {
        match self {
            Evaluated::Constant(c) => FormattedValue::Constant(c),
            Evaluated::CrossFaded(faded) => FormattedValue::Constant(&faded.to),
            Evaluated::PerFeature { expression, .. } => FormattedValue::Expression(expression),
            Evaluated::Transition(transition) => transition.to.as_formatted_value(),
        }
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

/// Validate the combined palette before copying or mutating a shared style.
pub(crate) fn set_palette_property(
    slot: &mut impl OwnerSlot<LayerStyle<Symbol>>,
    name: &str,
    scope: Option<PropertyScope>,
    value: &Convertible<'_>,
    functions: &Arc<Functions>,
) -> Option<Result<(), Error>> {
    let current = slot.get()?;
    let table = LayerStyle::<Symbol>::TABLE;
    let info = table.info(table.find(name, scope)?);
    let text = &current.layout.text_field;
    let paint = &current.paint.text_override_colors.value;
    if name == "text-field" {
        let field = PropertyValue::parse(value, info, functions, true).and_then(|field| {
            validate_palette(&field, paint)?;
            Ok(field)
        });
        match field {
            Ok(field) if field != *text => slot.make_mut()?.layout.text_field = field,
            Err(error) => return Some(Err(error)),
            Ok(_) => {}
        }
    } else {
        if value.is_object()
            && let Some(error) = value.each_member(|key, _| crate::font_face::palette_index(key).err())
        {
            return Some(Err(error));
        }
        let colors = PropertyMapValue::convert(value, info, functions).and_then(|colors| {
            validate_palette(text, &colors)?;
            Ok(colors)
        });
        match colors {
            Ok(colors) if colors != *paint => slot.make_mut()?.paint.text_override_colors.value = colors,
            Err(error) => return Some(Err(error)),
            Ok(_) => {}
        }
    }
    Some(Ok(()))
}

/// The layer and all sections share the three RGB coverage channels. A
/// section that omits a section-only key leaves its font color baked in.
fn validate_palette(text: &PropertyValue<Formatted>, paint: &PropertyMapValue<Color>) -> Result<(), Error> {
    let mut keys = SymbolLayerPaintPropertyOverrides::of(text).palette;
    if let Some(map) = paint.entries() {
        keys.extend(map.keys().cloned());
    }
    if keys.len() > 3 {
        return Err(Error::new(format!(
            "'{TEXT_OVERRIDE_COLORS}' supports at most three distinct indices across the layer and its sections"
        )));
    }
    Ok(())
}

impl SymbolPaintProperties<PossiblyEvaluated> {
    /// Paint rows and coverage masks use the same sorted key order.
    #[must_use]
    pub fn palette_color(&self, channel: usize) -> &Evaluated<Color> {
        static UNUSED: Evaluated<Color> = Evaluated::Constant(Color::black());
        self.text_override_colors.entries.get_index(channel).map_or(&UNUSED, |(_, v)| v)
    }
}

/// A section overrides this paint input wherever it supplies its own color.
pub(crate) fn format_section_override(value: &PropertyValue<Color>, key: String) -> PropertyValue<Color> {
    let default = match value {
        PropertyValue::Undefined => OverrideDefault::Undefined,
        PropertyValue::Constant(color) => OverrideDefault::Constant(*color),
        PropertyValue::Expression(expression) => OverrideDefault::Expression {
            expression: Arc::clone(expression.shared_expression()),
            captured_global_state: expression.captured_global_state().cloned(),
        },
    };
    PropertyValue::Expression(PropertyExpression::from_expr(FormatSectionOverride::new_expr(default, key)))
}
