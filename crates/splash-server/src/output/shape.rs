//! Which parameters a tool's schema declares, and the schema of each, when
//! they are spread over `allOf`, `anyOf`, `$ref` and the like.
//!
//! Translated from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! server/tool_schema.py, `_argument_shape` (Apache-2.0; see NOTICE).
//! Changes: the required names are not kept.

use std::collections::{HashMap, HashSet};

use serde_json::{Map, Value, json};

use super::schema::{JsonType, MAX_CHAIN, Unreadable, resolve};

/// The most property schemas one combination may look at.
const MAX_COMBINED: usize = 1 << 20;

#[derive(Debug, Clone)]
pub struct Shape {
    pub properties: Map<String, Value>,
    /// The schema of any other parameter.
    pub additional: Value,
}

/// How schemas that apply together combine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Combine {
    All,
    Any,
}

/// The shape of the arguments `parameters` describes; none if they cannot be
/// an object.
pub fn project(parameters: &Value) -> Result<Option<Shape>, Unreadable> {
    let mut projection = Projection {
        root: parameters,
        references: HashMap::new(),
        visiting: HashSet::new(),
        chain: 0,
    };
    projection.shape(parameters)
}

struct Projection<'a> {
    root: &'a Value,
    references: HashMap<String, Option<Shape>>,
    visiting: HashSet<String>,
    chain: usize,
}

impl Projection<'_> {
    fn shape(&mut self, schema: &Value) -> Result<Option<Shape>, Unreadable> {
        if schema == &Value::Bool(false) {
            return Ok(None);
        }
        let empty = Map::new();
        let node = schema.as_object().unwrap_or(&empty);
        if !may_be_object(node.get("type")) {
            return Ok(None);
        }
        self.chain += 1;
        if self.chain > MAX_CHAIN {
            return Err(Unreadable);
        }
        let mut shapes = vec![Some(own(node))];
        if let Some(Value::String(reference)) = node.get("$ref") {
            shapes.push(self.referenced(reference)?);
        }
        for child in array(node, "allOf") {
            shapes.push(self.shape(child)?);
        }
        for key in ["anyOf", "oneOf"] {
            let children = array(node, key);
            if !children.is_empty() {
                shapes.push(self.either(children)?);
            }
        }
        let anything = json!({});
        if node.contains_key("if") {
            let branch = |key| node.get(key).unwrap_or(&anything);
            shapes.push(self.either([branch("then"), branch("else")])?);
        }
        let dependent = node.get("dependentSchemas").and_then(Value::as_object);
        for child in dependent.into_iter().flat_map(Map::values) {
            shapes.push(self.either([child, &anything])?);
        }
        if let Some(choices) = choices(node) {
            shapes.push(combine(choices, Combine::Any)?);
        }
        self.chain -= 1;
        combine(shapes, Combine::All)
    }

    fn either<'s>(
        &mut self,
        schemas: impl IntoIterator<Item = &'s Value>,
    ) -> Result<Option<Shape>, Unreadable> {
        let shapes = schemas.into_iter().map(|schema| self.shape(schema));
        let shapes = shapes.collect::<Result<_, _>>()?;
        combine(shapes, Combine::Any)
    }

    fn referenced(&mut self, reference: &str) -> Result<Option<Shape>, Unreadable> {
        if let Some(shape) = self.references.get(reference) {
            return Ok(shape.clone());
        }
        if !self.visiting.insert(reference.to_owned()) {
            return Err(Unreadable);
        }
        let anything = json!({});
        let target = resolve(self.root, reference).unwrap_or(&anything);
        let shape = self.shape(target)?;
        self.visiting.remove(reference);
        self.references.insert(reference.to_owned(), shape.clone());
        Ok(shape)
    }
}

fn array<'a>(node: &'a Map<String, Value>, key: &str) -> &'a [Value] {
    node.get(key)
        .and_then(Value::as_array)
        .map_or(&[], Vec::as_slice)
}

fn may_be_object(kind: Option<&Value>) -> bool {
    let other = |name: &Value| {
        let kind = name.as_str().and_then(JsonType::named);
        kind.is_some_and(|kind| kind != JsonType::Object)
    };
    match kind {
        Some(Value::Array(names)) => !names.iter().all(other),
        Some(name) => !other(name),
        None => true,
    }
}

/// What a schema says of its parameters itself.
fn own(node: &Map<String, Value>) -> Shape {
    let properties = node.get("properties").and_then(Value::as_object);
    let mut additional = node
        .get("additionalProperties")
        .cloned()
        .unwrap_or(Value::Bool(true));
    if let Some(patterns) = node.get("patternProperties").and_then(Value::as_object) {
        let schemas = std::iter::once(&additional).chain(patterns.values());
        additional = combination(Combine::Any, schemas);
    }
    Shape {
        properties: properties.cloned().unwrap_or_default(),
        additional,
    }
}

/// The shapes of the objects `const` or `enum` allow, if either is there.
fn choices(node: &Map<String, Value>) -> Option<Vec<Option<Shape>>> {
    let values = match node.get("const") {
        Some(value) => std::slice::from_ref(value),
        None => node.get("enum")?.as_array()?,
    };
    let shape = |members: &Map<String, Value>| {
        let fixed = members
            .iter()
            .map(|(name, value)| (name.clone(), json!({"const": value})));
        Some(Shape {
            properties: fixed.collect(),
            additional: Value::Bool(false),
        })
    };
    let objects = values.iter().filter_map(Value::as_object);
    Some(objects.map(shape).collect())
}

/// One shape for all of `shapes`, or for any of them. A `None` among them
/// admits no object: it empties the whole, or drops out of the choice.
fn combine(shapes: Vec<Option<Shape>>, how: Combine) -> Result<Option<Shape>, Unreadable> {
    let all = how == Combine::All;
    if all && shapes.iter().any(Option::is_none) {
        return Ok(None);
    }
    let shapes: Vec<Shape> = shapes.into_iter().flatten().collect();
    if shapes.is_empty() {
        return Ok(None);
    }
    let names = shapes.iter().flat_map(|shape| shape.properties.keys());
    let mut properties: Map<String, Value> =
        names.map(|name| (name.clone(), Value::Null)).collect();
    if properties.len().saturating_mul(shapes.len()) > MAX_COMBINED {
        return Err(Unreadable);
    }
    for (name, schema) in &mut properties {
        let schemas = shapes
            .iter()
            .map(|shape| shape.properties.get(name).unwrap_or(&shape.additional));
        *schema = combination(how, schemas);
    }
    let additional = combination(how, shapes.iter().map(|shape| &shape.additional));
    Ok(Some(Shape {
        properties,
        additional,
    }))
}

/// The schema that means all of `schemas`, or any of them.
fn combination<'a>(how: Combine, schemas: impl Iterator<Item = &'a Value>) -> Value {
    // The schema that changes nothing: `true` among all, `false` among any.
    let identity = Value::Bool(how == Combine::All);
    let mut seen = HashSet::new();
    let mut kept: Vec<&Value> = schemas
        .filter(|&schema| *schema != identity && seen.insert(schema.to_string()))
        .collect();
    if kept.iter().any(|schema| schema.is_boolean()) {
        return Value::Bool(how != Combine::All);
    }
    match kept.len() {
        0 => identity,
        1 => kept.remove(0).clone(),
        _ => {
            let key = match how {
                Combine::All => "allOf",
                Combine::Any => "anyOf",
            };
            json!({ key: kept })
        }
    }
}
