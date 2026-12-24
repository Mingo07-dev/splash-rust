//! The JSON types a tool's schema gives each of its parameters.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! server/tool_schema.py (Apache-2.0; see NOTICE). Changes: a `$ref` is
//! followed only as a JSON pointer into the same schema, not by `$anchor`
//! or with percent-encoding.

use std::collections::HashMap;

use serde_json::Value;

use super::shape;

/// The deepest a schema may nest.
const MAX_SCHEMA_DEPTH: usize = 64;
/// The longest chain of schemas followed through references.
pub const MAX_CHAIN: usize = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JsonType {
    Null,
    Boolean,
    Integer,
    Number,
    String,
    Array,
    Object,
}

impl JsonType {
    pub fn of(value: &Value) -> JsonType {
        match value {
            Value::Null => JsonType::Null,
            Value::Bool(_) => JsonType::Boolean,
            Value::Number(number) if number.is_f64() => JsonType::Number,
            Value::Number(_) => JsonType::Integer,
            Value::String(_) => JsonType::String,
            Value::Array(_) => JsonType::Array,
            Value::Object(_) => JsonType::Object,
        }
    }

    /// The type a schema names, with the names of other languages that tool
    /// writers use.
    pub fn named(name: &str) -> Option<JsonType> {
        Some(match name.trim().to_lowercase().as_str() {
            "null" => JsonType::Null,
            "boolean" | "bool" => JsonType::Boolean,
            "integer" | "int" => JsonType::Integer,
            "number" | "float" => JsonType::Number,
            "string" | "str" | "text" => JsonType::String,
            "array" | "list" => JsonType::Array,
            "object" | "dict" => JsonType::Object,
            _ => return None,
        })
    }
}

/// A set of types.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Types(u8);

impl Types {
    pub fn of(types: impl IntoIterator<Item = JsonType>) -> Types {
        Types(types.into_iter().fold(0, |set, kind| set | 1 << kind as u8))
    }

    pub fn contains(self, kind: JsonType) -> bool {
        self.0 & (1 << kind as u8) != 0
    }

    pub fn is_empty(self) -> bool {
        self.0 == 0
    }

    fn union(self, other: Types) -> Types {
        Types(self.0 | other.0)
    }

    /// The types both admit; every integer is a number.
    fn narrow(self, other: Types) -> Types {
        let integer = (self.contains(JsonType::Number) && other.contains(JsonType::Integer))
            || (other.contains(JsonType::Number) && self.contains(JsonType::Integer));
        let both = Types(self.0 & other.0);
        if integer {
            both.union(Types::of([JsonType::Integer]))
        } else {
            both
        }
    }
}

/// A schema too deep, too long or circular to be read.
#[derive(Debug)]
pub struct Unreadable;

/// The schema a local `$ref` points at.
pub fn resolve<'a>(root: &'a Value, reference: &str) -> Option<&'a Value> {
    root.pointer(reference.strip_prefix('#')?)
}

/// What a tool's parameters may be; `None` admits any type.
#[derive(Debug, Default)]
pub struct Signature {
    named: HashMap<String, Option<Types>>,
    other: Option<Types>,
}

impl Signature {
    /// Reads the schema of a tool's arguments; one that cannot be read gives
    /// no types.
    pub fn read(parameters: &Value) -> Signature {
        if !within_depth(parameters, MAX_SCHEMA_DEPTH) {
            return Signature::default();
        }
        Signature::project(parameters).unwrap_or_default()
    }

    fn project(parameters: &Value) -> Result<Signature, Unreadable> {
        let Some(shape) = shape::project(parameters)? else {
            return Ok(Signature::default());
        };
        let mut reader = Reader {
            root: parameters,
            references: HashMap::new(),
            chain: 0,
        };
        let mut named = HashMap::new();
        for (name, schema) in &shape.properties {
            named.insert(name.clone(), reader.types(schema)?);
        }
        Ok(Signature {
            named,
            other: reader.types(&shape.additional)?,
        })
    }

    pub fn types(&self, name: &str) -> Option<Types> {
        self.named.get(name).copied().unwrap_or(self.other)
    }
}

fn within_depth(value: &Value, depth: usize) -> bool {
    let mut children: Box<dyn Iterator<Item = &Value>> = match value {
        Value::Array(items) => Box::new(items.iter()),
        Value::Object(members) => Box::new(members.values()),
        _ => return true,
    };
    depth > 0 && children.all(|child| within_depth(child, depth - 1))
}

struct Reader<'a> {
    root: &'a Value,
    /// The types behind each reference followed; `None` while it is read.
    references: HashMap<String, Option<Types>>,
    chain: usize,
}

impl Reader<'_> {
    fn types(&mut self, schema: &Value) -> Result<Option<Types>, Unreadable> {
        let Value::Object(node) = schema else {
            let never = schema == &Value::Bool(false);
            return Ok(never.then(Types::default));
        };
        self.chain += 1;
        if self.chain > MAX_CHAIN {
            return Err(Unreadable);
        }
        let mut types = match (node.get("type"), node.get("const"), node.get("enum")) {
            (Some(Value::String(name)), ..) => JsonType::named(name).map(|kind| Types::of([kind])),
            (Some(Value::Array(names)), ..) => {
                let kinds = names
                    .iter()
                    .map(|name| name.as_str().and_then(JsonType::named));
                kinds.collect::<Option<Vec<_>>>().map(Types::of)
            }
            (_, Some(value), _) => Some(Types::of([JsonType::of(value)])),
            (_, _, Some(Value::Array(values))) => Some(Types::of(values.iter().map(JsonType::of))),
            _ => self.alternatives(node.get("anyOf").or_else(|| node.get("oneOf")))?,
        };
        if let Some(Value::Array(members)) = node.get("allOf") {
            for member in members {
                types = narrow(types, self.types(member)?);
            }
        }
        if let Some(Value::String(reference)) = node.get("$ref") {
            types = narrow(types, self.referenced(reference)?);
        }
        self.chain -= 1;
        Ok(types)
    }

    /// The union of what the alternatives that say anything admit.
    fn alternatives(&mut self, members: Option<&Value>) -> Result<Option<Types>, Unreadable> {
        let mut union: Option<Types> = None;
        for member in members.and_then(Value::as_array).into_iter().flatten() {
            if let Some(types) = self.types(member)? {
                union = Some(union.unwrap_or_default().union(types));
            }
        }
        Ok(union)
    }

    fn referenced(&mut self, reference: &str) -> Result<Option<Types>, Unreadable> {
        if let Some(&types) = self.references.get(reference) {
            return Ok(types);
        }
        let Some(target) = resolve(self.root, reference) else {
            return Ok(None);
        };
        self.references.insert(reference.to_owned(), None);
        let types = self.types(target)?;
        self.references.insert(reference.to_owned(), types);
        Ok(types)
    }
}

fn narrow(left: Option<Types>, right: Option<Types>) -> Option<Types> {
    match (left, right) {
        (Some(left), Some(right)) => Some(left.narrow(right)),
        (types, None) | (None, types) => types,
    }
}
