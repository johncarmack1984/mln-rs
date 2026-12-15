use std::hash::Hasher;
use std::sync::{Arc, OnceLock};

use crate::conversion::{Convertible, Error};
use crate::expression::{
    Dependency, EvaluationContext, Expr, Functions, ParsingContext, Type, Value as ExpressionValue,
    feature_property_keys,
};
use crate::feature::Value;
use crate::property::function::{conversion_errors, get, literal, matchable, number, op};
use crate::wire::optional_expression;

#[derive(Clone, Debug, Default, mln_wire::Wire)]
pub struct Filter {
    #[wire(with = "optional_expression")]
    pub expression: Option<Arc<Expr>>,
    legacy_filter: Option<Value>,
    /// [`Filter::property_keys`], found on first use.
    #[wire(skip)]
    property_keys: OnceLock<Option<Box<[String]>>>,
    /// [`Filter::expression_hash`], found on first use.
    #[wire(skip)]
    expression_hash: OnceLock<u64>,
    /// The hash of [`Filter::equality`]'s operand, found on first use.
    #[wire(skip)]
    operand_hash: OnceLock<Option<u64>>,
    /// [`Filter::tile_filter`] and [`Filter::camera_expression`] of a filter
    /// that reads the camera, found on first use.
    #[wire(skip)]
    camera_split: OnceLock<Option<Box<CameraSplit>>>,
}

/// A filter that reads the camera, as tiles and placement evaluate it.
#[derive(Clone, Debug)]
struct CameraSplit {
    tile: Filter,
    camera: Arc<Expr>,
}

/// A filter that holds where an operand equals a literal
/// ([`Filter::equality`]).
pub struct Equality<'a> {
    pub operand: &'a Expr,
    pub value: &'a ExpressionValue,
    /// A hash of the operand's structure, alike for equal operands.
    pub operand_hash: u64,
}

impl Filter {
    #[must_use]
    pub fn new(expression: Option<Arc<Expr>>, legacy_filter: Option<Value>) -> Self {
        Filter {
            expression,
            legacy_filter,
            property_keys: OnceLock::new(),
            expression_hash: OnceLock::new(),
            operand_hash: OnceLock::new(),
            camera_split: OnceLock::new(),
        }
    }

    pub(crate) fn is_set(&self) -> bool {
        self.expression.is_some() || self.legacy_filter.is_some()
    }

    pub fn evaluate(&self, context: &EvaluationContext<'_>) -> bool {
        let Some(expression) = &self.expression else {
            return true;
        };

        expression.eval_bool(context).unwrap_or(false)
    }

    /// Whether the filter reads the camera, as only a symbol layer's can:
    /// its tiles lay out with [`tile_filter`](Self::tile_filter), and
    /// placement evaluates [`camera_expression`](Self::camera_expression)
    /// for each symbol.
    #[must_use]
    pub fn reads_camera(&self) -> bool {
        self.expression.as_ref().is_some_and(|expression| expression.has(Dependency::CAMERA))
    }

    /// What a tile's layout evaluates of the filter: all of it, unless it
    /// reads the camera. Then it is the operands of a top-level `all` that
    /// don't, or nothing, which selects every feature.
    #[must_use]
    pub fn tile_filter(&self) -> &Filter {
        self.camera_split().map_or(self, |split| &split.tile)
    }

    /// What placement evaluates of a filter that reads the camera: the
    /// operands of a top-level `all` that do, or all of it. A feature passes
    /// the filter where it passes both this and
    /// [`tile_filter`](Self::tile_filter). `None` for a filter that doesn't
    /// read the camera.
    #[must_use]
    pub fn camera_expression(&self) -> Option<&Arc<Expr>> {
        self.camera_split().map(|split| &split.camera)
    }

    fn camera_split(&self) -> Option<&CameraSplit> {
        let split = self.camera_split.get_or_init(|| {
            let expression = self.expression.as_ref().filter(|expression| expression.has(Dependency::CAMERA))?;
            let Some(operands) = expression.as_all() else {
                return Some(Box::new(CameraSplit { tile: Filter::default(), camera: Arc::clone(expression) }));
            };
            // `all` evaluates its operands in order, and fails, or is false,
            // where one is: in any order, as here, it is the same.
            let (camera, tile): (Vec<&Expr>, Vec<&Expr>) =
                operands.iter().partition(|operand| operand.has(Dependency::CAMERA));
            let conjunction = |mut operands: Vec<&Expr>| match operands.len() {
                1 => operands.pop().cloned(),
                _ => Some(Expr::all(operands.into_iter().cloned().collect())),
            };
            let tile = if tile.is_empty() { None } else { conjunction(tile).map(Arc::new) };
            let camera = conjunction(camera).map_or_else(|| Arc::clone(expression), Arc::new);
            Some(Box::new(CameraSplit { tile: Filter::new(tile, None), camera }))
        });
        split.as_deref()
    }

    /// The property keys the filter reads, sorted, if they and
    /// the geometry type are all it reads of a feature
    /// ([`feature_property_keys`]). The filter then selects features with
    /// the same geometry type and the same values under those keys alike.
    /// `None` without an expression.
    pub fn property_keys(&self) -> Option<&[String]> {
        let keys = self.property_keys.get_or_init(|| {
            let expression = self.expression.as_ref()?;
            feature_property_keys(expression).map(Vec::into_boxed_slice)
        });
        keys.as_deref()
    }

    /// A hash of the expression's structure
    /// ([`Expr::hash_structure`]), so that filters whose expressions
    /// are equal hash alike, whether or not they share them.
    pub fn expression_hash(&self) -> u64 {
        *self.expression_hash.get_or_init(|| {
            let mut state = std::hash::DefaultHasher::new();
            if let Some(expression) = &self.expression {
                expression.hash_structure(&mut state);
            }
            state.finish()
        })
    }

    /// The operand and literal of a filter `["==", operand,
    /// literal]`, which selects the features whose operand evaluates to a
    /// value equal to the literal. Filters over one source layer that
    /// compare the same operand can then share its value for each feature.
    pub fn equality(&self) -> Option<Equality<'_>> {
        let (operand, value) = self.expression.as_ref()?.as_equality()?;
        let operand_hash = (*self.operand_hash.get_or_init(|| {
            let mut state = std::hash::DefaultHasher::new();
            operand.hash_structure(&mut state);
            Some(state.finish())
        }))?;
        Some(Equality { operand, value, operand_hash })
    }

    pub(crate) fn serialize(&self) -> Value {
        if let Some(legacy_filter) = &self.legacy_filter {
            legacy_filter.clone()
        } else if let Some(expression) = &self.expression {
            Expr::serialize(expression)
        } else {
            Value::Null
        }
    }
}

impl PartialEq for Filter {
    /// Two filters are equal when their expressions are, whether or not
    /// they share them.
    fn eq(&self, other: &Self) -> bool {
        match (&self.expression, &other.expression) {
            (Some(a), Some(b)) => Arc::ptr_eq(a, b) || **a == **b,
            (None, None) => true,
            _ => false,
        }
    }
}

/// Converts a filter: an expression, which parses against `functions`, or a
/// legacy filter, which becomes the expression it stands for. It may not
/// read the camera.
pub fn convert_filter(value: &Convertible<'_>, functions: &Arc<Functions>, error: &mut Error) -> Option<Filter> {
    convert_filter_reading_camera(value, functions, false, error)
}

/// Converts a filter as [`convert_filter`] does, which may read the camera
/// where `reads_camera`, as a symbol layer's may
/// ([`Filter::reads_camera`]).
pub fn convert_filter_reading_camera(
    value: &Convertible<'_>,
    functions: &Arc<Functions>,
    reads_camera: bool,
    error: &mut Error,
) -> Option<Filter> {
    let legacy = if is_expression(value) { None } else { Some(legacy_filter_expression(value, error)?) };
    let mut parsing_context = ParsingContext::with_expected(functions, Type::Boolean);
    let parsed = match &legacy {
        Some(legacy) => parsing_context.parse_expression(&Convertible::from(legacy), None),
        None => parsing_context.parse_expression(value, None),
    };
    let Some(parsed) = parsed else {
        error.message =
            if legacy.is_some() { conversion_errors(&parsing_context) } else { parsing_context.combined_errors() };
        return None;
    };
    if !reads_camera && parsed.has(Dependency::CAMERA) {
        error.message = "camera expressions are only supported in symbol layer filters".to_owned();
        return None;
    }
    let legacy_filter = legacy.is_some().then(|| value.to_owned_value()).filter(|_| !value.is_undefined());
    Some(Filter::new(Some(Arc::new(parsed)), legacy_filter))
}

/// Which of the two filter syntaxes a filter belongs to, as the style
/// specification classifies them.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Syntax {
    /// Valid only as an expression, such as `["==", ["get", "x"], 1]`.
    Expression,
    /// Valid only as a legacy filter, such as `["!in", "x", 1]`.
    Legacy,
    /// Valid as both with the same meaning, such as `true` or
    /// `["has", "x"]`, so no evidence of either.
    Neutral,
}

fn is_expression(filter: &Convertible<'_>) -> bool {
    classify(filter) != Syntax::Legacy
}

fn classify(filter: &Convertible<'_>) -> Syntax {
    if filter.to_bool().is_some() {
        return Syntax::Neutral;
    }
    if !filter.is_array() || filter.array_length() == 0 {
        return Syntax::Legacy;
    }
    let Some(op) = filter.array_member(0).to_string() else {
        return Syntax::Expression;
    };
    let expression_if = |is_expression: bool| if is_expression { Syntax::Expression } else { Syntax::Legacy };
    match op.as_str() {
        "has" => match filter.array_member(1).to_string().as_deref() {
            _ if filter.array_length() < 2 => Syntax::Legacy,
            Some("$id" | "$type") => Syntax::Legacy,
            _ if filter.array_length() == 2 => Syntax::Neutral,
            _ => Syntax::Expression,
        },
        // Legacy `in` tests a property against a set of values, the `in`
        // expression for a substring, so the scalar form stays legacy.
        "in" => expression_if(
            filter.array_length() >= 3
                && (filter.array_member(1).to_string().is_none() || filter.array_member(2).is_array()),
        ),
        "!in" | "!has" | "none" => Syntax::Legacy,
        "==" | "!=" | ">" | ">=" | "<" | "<=" => expression_if(
            filter.array_length() != 3 || filter.array_member(1).is_array() || filter.array_member(2).is_array(),
        ),
        // One expression child makes the whole tree an expression.
        "any" | "all" => {
            let mut syntax = Syntax::Neutral;
            for i in 1..filter.array_length() {
                match classify(&filter.array_member(i)) {
                    Syntax::Expression => return Syntax::Expression,
                    Syntax::Legacy => syntax = Syntax::Legacy,
                    Syntax::Neutral => {}
                }
            }
            syntax
        }
        _ => Syntax::Expression,
    }
}

fn fail(error: &mut Error, message: &str) -> Option<Value> {
    error.message = message.to_owned();
    None
}

/// What a legacy filter compares: the feature's geometry type, its id or
/// one of its properties.
fn operand(property: &str) -> Value {
    match property {
        "$type" => op("geometry-type", []),
        "$id" => op("id", []),
        key => get(key),
    }
}

/// Whether the feature's `property` equals `value`. A property equals null
/// only where the feature has it.
fn equals(property: &str, value: Value) -> Value {
    if value == Value::Null && property != "$id" && property != "$type" {
        return op("all", [op("has", [property.into()]), op("==", [get(property), Value::Null])]);
    }
    op("==", [operand(property), literal(value)])
}

/// `["==", key, value]` and the other comparisons. An ordering holds only
/// between two numbers or two strings, where an expression would fail.
fn comparison(name: &str, filter: &Convertible<'_>, error: &mut Error) -> Option<Value> {
    let Some(property) = filter.array_member(1).to_string() else {
        return fail(error, "filter property must be a string");
    };
    if filter.array_length() != 3 {
        return fail(error, "filter must compare a property with one value");
    }
    let value = filter.array_member(2).to_owned_value();
    match name {
        "==" => Some(equals(&property, value)),
        "!=" => Some(op("!", [equals(&property, value)])),
        _ if property == "$type" => fail(error, "a geometry type can only be compared for equality"),
        _ => {
            let ty = match value {
                Value::String(_) => "string",
                _ if number(&value).is_some() => "number",
                _ => return Some(false.into()),
            };
            let operand = operand(&property);
            let is_type = op("==", [op("typeof", [operand.clone()]), ty.into()]);
            Some(op("case", [is_type, op(name, [operand, value]), false.into()]))
        }
    }
}

fn has(filter: &Convertible<'_>, error: &mut Error) -> Option<Value> {
    match filter.array_member(1).to_string().as_deref() {
        None => fail(error, "filter property must be a string"),
        Some("$type") => Some(true.into()),
        Some("$id") => Some(op("!=", [op("id", []), Value::Null])),
        Some(key) => Some(op("has", [key.into()])),
    }
}

fn in_(filter: &Convertible<'_>, error: &mut Error) -> Option<Value> {
    let Some(property) = filter.array_member(1).to_string() else {
        return fail(error, "filter property must be a string");
    };
    let mut values: Vec<Value> = Vec::new();
    for i in 2..filter.array_length() {
        let value = filter.array_member(i).to_owned_value();
        let value = number(&value).map_or(value, Value::Double);
        if !values.contains(&value) {
            values.push(value);
        }
    }
    if values.is_empty() {
        return Some(false.into());
    }
    if matchable(&values) {
        return Some(op("match", [operand(&property), Value::Array(values), true.into(), false.into()]));
    }
    Some(op("any", values.into_iter().map(|value| equals(&property, value))))
}

/// A legacy filter, as the expression the style specification defines it
/// by.
fn legacy_filter_expression(filter: &Convertible<'_>, error: &mut Error) -> Option<Value> {
    if filter.is_undefined() {
        return Some(true.into());
    }
    // A boolean means itself in either syntax.
    if let Some(value) = filter.to_bool() {
        return Some(value.into());
    }
    if !filter.is_array() || filter.array_length() == 0 {
        return fail(error, "filter value must be a non empty array");
    }
    let Some(name) = filter.array_member(0).to_string() else {
        return fail(error, "filter operator must be a string");
    };
    if filter.array_length() <= 1 {
        return Some((name != "any").into());
    }
    let children = |error: &mut Error| -> Option<Vec<Value>> {
        (1..filter.array_length()).map(|i| legacy_filter_expression(&filter.array_member(i), error)).collect()
    };
    match name.as_str() {
        "within" => Some(filter.to_owned_value()),
        "==" | "!=" | "<" | ">" | "<=" | ">=" => comparison(&name, filter, error),
        "any" | "all" => Some(op(&name, children(error)?)),
        "none" => Some(op("!", [op("any", children(error)?)])),
        "in" => in_(filter, error),
        "!in" => Some(op("!", [in_(filter, error)?])),
        "has" => has(filter, error),
        "!has" => Some(op("!", [has(filter, error)?])),
        _ => Some(true.into()),
    }
}

#[cfg(test)]
#[path = "filter_test.rs"]
mod tests;
