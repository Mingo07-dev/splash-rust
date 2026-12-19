//! GGUF header, metadata and value parsing.

use crate::error::{GgufError, Result};
use crate::reader::Reader;

/// Key that carries the tensor data alignment.
const ALIGNMENT_KEY: &str = "general.alignment";

/// Alignment used when `general.alignment` is absent.
const DEFAULT_ALIGNMENT: u64 = 32;

/// Deepest array nesting accepted; deeper arrays are an error.
const MAX_ARRAY_DEPTH: usize = 4;

/// Type of a GGUF metadata value or array element.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum ValueType {
    /// Unsigned 8-bit integer, id 0.
    U8 = 0,
    /// Signed 8-bit integer, id 1.
    I8 = 1,
    /// Unsigned 16-bit integer, id 2.
    U16 = 2,
    /// Signed 16-bit integer, id 3.
    I16 = 3,
    /// Unsigned 32-bit integer, id 4.
    U32 = 4,
    /// Signed 32-bit integer, id 5.
    I32 = 5,
    /// 32-bit float, id 6.
    F32 = 6,
    /// Boolean stored as one byte, id 7.
    Bool = 7,
    /// UTF-8 string, id 8.
    String = 9 - 1,
    /// Homogeneous array, id 9.
    Array = 9,
    /// Unsigned 64-bit integer, id 10.
    U64 = 10,
    /// Signed 64-bit integer, id 11.
    I64 = 11,
    /// 64-bit float, id 12.
    F64 = 12,
}

impl ValueType {
    /// Maps a raw GGUF type id to its [`ValueType`].
    pub fn from_u32(v: u32) -> Option<ValueType> {
        Some(match v {
            0 => ValueType::U8,
            1 => ValueType::I8,
            2 => ValueType::U16,
            3 => ValueType::I16,
            4 => ValueType::U32,
            5 => ValueType::I32,
            6 => ValueType::F32,
            7 => ValueType::Bool,
            8 => ValueType::String,
            9 => ValueType::Array,
            10 => ValueType::U64,
            11 => ValueType::I64,
            12 => ValueType::F64,
            _ => return None,
        })
    }
}

/// A parsed metadata value.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    /// Unsigned 8-bit integer.
    U8(u8),
    /// Signed 8-bit integer.
    I8(i8),
    /// Unsigned 16-bit integer.
    U16(u16),
    /// Signed 16-bit integer.
    I16(i16),
    /// Unsigned 32-bit integer.
    U32(u32),
    /// Signed 32-bit integer.
    I32(i32),
    /// 32-bit float.
    F32(f32),
    /// Boolean.
    Bool(bool),
    /// UTF-8 string.
    String(String),
    /// Array of `values`, all of the declared `elem_type`.
    Array {
        /// Declared element type of the array.
        elem_type: ValueType,
        /// Parsed elements, in file order.
        values: Vec<Value>,
    },
    /// Unsigned 64-bit integer.
    U64(u64),
    /// Signed 64-bit integer.
    I64(i64),
    /// 64-bit float.
    F64(f64),
}

impl Value {
    /// Returns the value as an unsigned integer.
    ///
    /// Signed values are converted only when they are not negative.
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Value::U8(v) => Some(u64::from(*v)),
            Value::I8(v) => u64::try_from(*v).ok(),
            Value::U16(v) => Some(u64::from(*v)),
            Value::I16(v) => u64::try_from(*v).ok(),
            Value::U32(v) => Some(u64::from(*v)),
            Value::I32(v) => u64::try_from(*v).ok(),
            Value::U64(v) => Some(*v),
            Value::I64(v) => u64::try_from(*v).ok(),
            _ => None,
        }
    }

    /// Returns the value as a string slice when it holds a string.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::String(v) => Some(v),
            _ => None,
        }
    }

    /// Returns the elements of an array value.
    pub fn as_array(&self) -> Option<&[Value]> {
        match self {
            Value::Array { values, .. } => Some(values),
            _ => None,
        }
    }
}

/// All metadata key/value pairs of a GGUF file, kept in file order.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Metadata {
    entries: Vec<(String, Value)>,
}

impl Metadata {
    /// Returns the value stored under `key`.
    pub fn get(&self, key: &str) -> Option<&Value> {
        self.entries.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    /// Number of metadata entries.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the file carries no metadata at all.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Iterates over the entries in file order.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &Value)> {
        self.entries.iter().map(|(k, v)| (k.as_str(), v))
    }

    /// Returns the value of `key` as an unsigned integer.
    ///
    /// Returns [`GgufError::WrongType`] when the key exists with another type.
    pub fn get_u64(&self, key: &str) -> Result<Option<u64>> {
        match self.get(key) {
            None => Ok(None),
            Some(value) => value.as_u64().map(Some).ok_or(GgufError::WrongType {
                key: key.to_owned(),
                expected: "u64",
            }),
        }
    }

    /// Returns the value of `key` as a string.
    ///
    /// Returns [`GgufError::WrongType`] when the key exists with another type.
    pub fn get_str(&self, key: &str) -> Result<Option<&str>> {
        match self.get(key) {
            None => Ok(None),
            Some(value) => value.as_str().map(Some).ok_or(GgufError::WrongType {
                key: key.to_owned(),
                expected: "string",
            }),
        }
    }

    /// Appends an entry, rejecting a key that is already present.
    fn push(&mut self, key: String, value: Value) -> Result<()> {
        if self.entries.iter().any(|(k, _)| *k == key) {
            return Err(GgufError::DuplicateKey(key));
        }
        self.entries.push((key, value));
        Ok(())
    }
}

/// A parsed GGUF header: version, metadata and the offset of the tensor infos.
#[derive(Debug, Clone, PartialEq)]
pub struct Header {
    /// GGUF version of the file, 2 or 3.
    pub version: u32,
    /// Number of tensors the file declares.
    pub tensor_count: u64,
    /// Metadata key/value pairs.
    pub metadata: Metadata,
    /// Tensor data alignment, from `general.alignment` (default 32).
    pub alignment: u64,
    /// Byte offset where the tensor infos start.
    pub tensor_infos_offset: usize,
}

/// Parses the GGUF header and metadata of `buf`.
///
/// The tensor infos themselves are not read: their offset is returned instead.
pub fn parse_header(buf: &[u8]) -> Result<Header> {
    let mut reader = Reader::new(buf);
    let magic = reader.take::<4>()?;
    if magic != *b"GGUF" {
        return Err(GgufError::BadMagic(magic));
    }
    let version = reader.u32()?;
    if version != 2 && version != 3 {
        return Err(GgufError::UnsupportedVersion(version));
    }
    let tensor_count = reader.u64()?;
    let kv_count = reader.u64()?;
    let metadata = parse_metadata(&mut reader, kv_count)?;
    let alignment = alignment_of(&metadata)?;
    Ok(Header {
        version,
        tensor_count,
        metadata,
        alignment,
        tensor_infos_offset: reader.pos(),
    })
}

/// Reads `kv_count` key/value pairs.
fn parse_metadata(reader: &mut Reader<'_>, kv_count: u64) -> Result<Metadata> {
    let mut metadata = Metadata::default();
    for _ in 0..kv_count {
        let key = reader.string()?;
        let value_type_offset = reader.pos();
        let raw_type = reader.u32()?;
        let value_type = ValueType::from_u32(raw_type).ok_or(GgufError::InvalidValueType {
            offset: value_type_offset,
            value_type: raw_type,
        })?;
        let value = parse_value(reader, value_type, 0)?;
        metadata.push(key, value)?;
    }
    Ok(metadata)
}

/// Reads one value of `value_type`; `array_depth` is the enclosing array depth.
fn parse_value(
    reader: &mut Reader<'_>,
    value_type: ValueType,
    array_depth: usize,
) -> Result<Value> {
    match value_type {
        ValueType::U8 => Ok(Value::U8(reader.u8()?)),
        ValueType::I8 => Ok(Value::I8(reader.i8()?)),
        ValueType::U16 => Ok(Value::U16(reader.u16()?)),
        ValueType::I16 => Ok(Value::I16(reader.i16()?)),
        ValueType::U32 => Ok(Value::U32(reader.u32()?)),
        ValueType::I32 => Ok(Value::I32(reader.i32()?)),
        ValueType::F32 => Ok(Value::F32(reader.f32()?)),
        ValueType::F64 => Ok(Value::F64(reader.f64()?)),
        ValueType::U64 => Ok(Value::U64(reader.u64()?)),
        ValueType::I64 => Ok(Value::I64(reader.i64()?)),
        ValueType::Bool => {
            let offset = reader.pos();
            match reader.u8()? {
                0 => Ok(Value::Bool(false)),
                1 => Ok(Value::Bool(true)),
                byte => Err(GgufError::InvalidBool {
                    offset,
                    value: byte,
                }),
            }
        }
        ValueType::String => Ok(Value::String(reader.string()?)),
        ValueType::Array => parse_array(reader, array_depth + 1),
    }
}

/// Reads an array whose own depth is `depth`.
fn parse_array(reader: &mut Reader<'_>, depth: usize) -> Result<Value> {
    if depth > MAX_ARRAY_DEPTH {
        return Err(GgufError::ArrayTooDeep {
            offset: reader.pos(),
        });
    }
    let elem_type_offset = reader.pos();
    let raw_type = reader.u32()?;
    let elem_type = ValueType::from_u32(raw_type).ok_or(GgufError::InvalidValueType {
        offset: elem_type_offset,
        value_type: raw_type,
    })?;
    let count = reader.u64()?;
    // Every element needs at least one byte (a string at least eight), so a
    // count larger than the remaining bytes cannot be satisfied: report it
    // before reserving anything.
    let available = u64::try_from(reader.remaining()).unwrap_or(u64::MAX);
    if count > available {
        return Err(GgufError::Truncated {
            offset: reader.pos(),
            needed: count - available,
        });
    }
    let mut values = Vec::with_capacity(count as usize);
    for _ in 0..count {
        values.push(parse_value(reader, elem_type, depth)?);
    }
    Ok(Value::Array { elem_type, values })
}

/// Reads the tensor data alignment from the metadata.
fn alignment_of(metadata: &Metadata) -> Result<u64> {
    let Some(value) = metadata.get(ALIGNMENT_KEY) else {
        return Ok(DEFAULT_ALIGNMENT);
    };
    let alignment = value.as_u64().ok_or(GgufError::WrongType {
        key: ALIGNMENT_KEY.to_owned(),
        expected: "u32",
    })?;
    if alignment == 0 || !alignment.is_power_of_two() {
        return Err(GgufError::BadAlignment(alignment));
    }
    Ok(alignment)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::GgufError;

    /// Test-only writer that appends little-endian values to a buffer.
    #[derive(Default)]
    struct Writer {
        buf: Vec<u8>,
    }

    impl Writer {
        fn raw(&mut self, byte: u8) -> &mut Self {
            self.buf.push(byte);
            self
        }

        fn bytes(&mut self, value: &[u8]) -> &mut Self {
            self.buf.extend_from_slice(value);
            self
        }

        fn string(&mut self, value: &str) -> &mut Self {
            self.u64(value.len() as u64).bytes(value.as_bytes())
        }

        fn u8(&mut self, value: u8) -> &mut Self {
            self.raw(value)
        }

        fn i8(&mut self, value: i8) -> &mut Self {
            self.raw(value as u8)
        }

        fn u16(&mut self, value: u16) -> &mut Self {
            self.bytes(&value.to_le_bytes())
        }

        fn i16(&mut self, value: i16) -> &mut Self {
            self.bytes(&value.to_le_bytes())
        }

        fn u32(&mut self, value: u32) -> &mut Self {
            self.bytes(&value.to_le_bytes())
        }

        fn i32(&mut self, value: i32) -> &mut Self {
            self.bytes(&value.to_le_bytes())
        }

        fn u64(&mut self, value: u64) -> &mut Self {
            self.bytes(&value.to_le_bytes())
        }

        fn i64(&mut self, value: i64) -> &mut Self {
            self.bytes(&value.to_le_bytes())
        }

        fn f32(&mut self, value: f32) -> &mut Self {
            self.bytes(&value.to_le_bytes())
        }

        fn f64(&mut self, value: f64) -> &mut Self {
            self.bytes(&value.to_le_bytes())
        }

        fn finish(self) -> Vec<u8> {
            self.buf
        }
    }

    /// Writes a `GGUF` magic, a version and empty counts.
    fn file(version: u32, kv_count: u64) -> Writer {
        let mut writer = Writer::default();
        writer.bytes(b"GGUF").u32(version).u64(0).u64(kv_count);
        writer
    }

    /// Writes one metadata key with its value type.
    fn key<'w>(writer: &'w mut Writer, name: &str, value_type: ValueType) -> &'w mut Writer {
        writer.string(name).u32(value_type as u32)
    }

    /// v3 header with `tensor_count` 7 and one key per value type.
    fn all_types_header() -> Vec<u8> {
        let mut writer = Writer::default();
        writer.bytes(b"GGUF").u32(3).u64(7).u64(14);
        key(&mut writer, "u8", ValueType::U8).u8(7);
        key(&mut writer, "i8", ValueType::I8).i8(-3);
        key(&mut writer, "u16", ValueType::U16).u16(512);
        key(&mut writer, "i16", ValueType::I16).i16(-1000);
        key(&mut writer, "u32", ValueType::U32).u32(42);
        key(&mut writer, "i32", ValueType::I32).i32(-1);
        key(&mut writer, "f32", ValueType::F32).f32(1.5);
        key(&mut writer, "bool", ValueType::Bool).raw(u8::from(true));
        key(&mut writer, "string", ValueType::String).string("llama");
        key(&mut writer, "array.u32", ValueType::Array)
            .u32(ValueType::U32 as u32)
            .u64(3)
            .u32(1)
            .u32(2)
            .u32(3);
        key(&mut writer, "array.string", ValueType::Array)
            .u32(ValueType::String as u32)
            .u64(2)
            .string("a")
            .string("bb");
        key(&mut writer, "u64", ValueType::U64).u64(u64::MAX);
        key(&mut writer, "i64", ValueType::I64).i64(i64::MIN);
        key(&mut writer, "f64", ValueType::F64).f64(-2.25);
        writer.finish()
    }

    #[test]
    fn parses_every_value_type() {
        let buf = all_types_header();
        let header = parse_header(&buf).expect("a valid header");

        assert_eq!(header.version, 3);
        assert_eq!(header.tensor_count, 7);
        assert_eq!(header.alignment, 32);
        assert_eq!(header.tensor_infos_offset, buf.len());
        assert_eq!(header.metadata.len(), 14);
        assert!(!header.metadata.is_empty());
        assert_eq!(
            header.metadata.iter().map(|(k, _)| k).collect::<Vec<_>>(),
            vec![
                "u8",
                "i8",
                "u16",
                "i16",
                "u32",
                "i32",
                "f32",
                "bool",
                "string",
                "array.u32",
                "array.string",
                "u64",
                "i64",
                "f64",
            ]
        );

        assert_eq!(header.metadata.get("u8"), Some(&Value::U8(7)));
        assert_eq!(header.metadata.get("i8"), Some(&Value::I8(-3)));
        assert_eq!(header.metadata.get("u16"), Some(&Value::U16(512)));
        assert_eq!(header.metadata.get("i16"), Some(&Value::I16(-1000)));
        assert_eq!(header.metadata.get("u32"), Some(&Value::U32(42)));
        assert_eq!(header.metadata.get("i32"), Some(&Value::I32(-1)));
        assert_eq!(header.metadata.get("f32"), Some(&Value::F32(1.5)));
        assert_eq!(header.metadata.get("bool"), Some(&Value::Bool(true)));
        assert_eq!(
            header.metadata.get("string"),
            Some(&Value::String("llama".to_owned()))
        );
        assert_eq!(
            header.metadata.get("array.u32"),
            Some(&Value::Array {
                elem_type: ValueType::U32,
                values: vec![Value::U32(1), Value::U32(2), Value::U32(3)],
            })
        );
        assert_eq!(
            header.metadata.get("array.string"),
            Some(&Value::Array {
                elem_type: ValueType::String,
                values: vec![
                    Value::String("a".to_owned()),
                    Value::String("bb".to_owned())
                ],
            })
        );
        assert_eq!(header.metadata.get("u64"), Some(&Value::U64(u64::MAX)));
        assert_eq!(header.metadata.get("i64"), Some(&Value::I64(i64::MIN)));
        assert_eq!(header.metadata.get("f64"), Some(&Value::F64(-2.25)));
        assert_eq!(header.metadata.get("missing"), None);

        assert_eq!(header.metadata.get_u64("u32"), Ok(Some(42)));
        assert_eq!(header.metadata.get_u64("u64"), Ok(Some(u64::MAX)));
        assert_eq!(header.metadata.get_str("string"), Ok(Some("llama")));
        assert_eq!(header.metadata.get_str("missing"), Ok(None));
        assert_eq!(
            header
                .metadata
                .get("array.u32")
                .and_then(Value::as_array)
                .map(<[Value]>::len),
            Some(3)
        );
    }

    #[test]
    fn nested_arrays_stop_at_depth_four() {
        let mut writer = file(3, 1);
        key(&mut writer, "nested", ValueType::Array)
            .u32(ValueType::Array as u32)
            .u64(1)
            .u32(ValueType::I32 as u32)
            .u64(2)
            .i32(-7)
            .i32(8);
        let buf = writer.finish();
        let header = parse_header(&buf).expect("depth 2 is accepted");
        assert_eq!(
            header.metadata.get("nested"),
            Some(&Value::Array {
                elem_type: ValueType::Array,
                values: vec![Value::Array {
                    elem_type: ValueType::I32,
                    values: vec![Value::I32(-7), Value::I32(8)],
                }],
            })
        );

        // Five nested arrays: the innermost one is one level too deep.
        let mut writer = file(3, 1);
        key(&mut writer, "deep", ValueType::Array)
            .u32(ValueType::Array as u32)
            .u64(1);
        for _ in 0..3 {
            writer.u32(ValueType::Array as u32).u64(1);
        }
        writer.u32(ValueType::U8 as u32).u64(0);
        let buf = writer.finish();
        assert!(matches!(
            parse_header(&buf),
            Err(GgufError::ArrayTooDeep { .. })
        ));
    }

    #[test]
    fn version_and_magic_are_checked() {
        let writer = file(2, 0);
        let buf = writer.finish();
        let header = parse_header(&buf).expect("version 2 is accepted");
        assert_eq!(header.version, 2);
        assert_eq!(header.tensor_count, 0);
        assert!(header.metadata.is_empty());
        assert_eq!(header.tensor_infos_offset, buf.len());

        for version in [1_u32, 4] {
            let writer = file(version, 0);
            let buf = writer.finish();
            assert_eq!(
                parse_header(&buf),
                Err(GgufError::UnsupportedVersion(version))
            );
        }

        let mut writer = Writer::default();
        writer.bytes(b"XGUF").u32(3).u64(0).u64(0);
        let buf = writer.finish();
        assert_eq!(parse_header(&buf), Err(GgufError::BadMagic(*b"XGUF")));
    }

    #[test]
    fn every_truncated_prefix_is_reported() {
        let buf = all_types_header();
        for end in 0..buf.len() {
            let error = parse_header(&buf[..end]).expect_err("a prefix must not parse");
            assert!(
                matches!(error, GgufError::Truncated { .. }),
                "prefix of {end} bytes gave {error:?}"
            );
        }
    }

    #[test]
    fn huge_lengths_are_truncated_before_allocating() {
        // A `Vec::with_capacity(u64::MAX)` would abort, so reaching the
        // assertion proves the count was checked first.
        let mut writer = file(3, 1);
        key(&mut writer, "s", ValueType::String).u64(u64::MAX);
        let buf = writer.finish();
        assert!(matches!(
            parse_header(&buf),
            Err(GgufError::Truncated { .. })
        ));

        let mut writer = file(3, 1);
        key(&mut writer, "a", ValueType::Array)
            .u32(ValueType::U8 as u32)
            .u64(u64::MAX);
        let buf = writer.finish();
        assert!(matches!(
            parse_header(&buf),
            Err(GgufError::Truncated { .. })
        ));
    }

    #[test]
    fn malformed_metadata_is_rejected() {
        // Invalid UTF-8 in a key: the key bytes start after the 24-byte header
        // and the 8-byte length prefix.
        let mut writer = file(3, 1);
        writer
            .u64(2)
            .bytes(&[0xff, 0xfe])
            .u32(ValueType::U8 as u32)
            .u8(1);
        let buf = writer.finish();
        assert_eq!(
            parse_header(&buf),
            Err(GgufError::InvalidUtf8 { offset: 32 })
        );

        // Unknown value type, read right after the one-byte key "k".
        let mut writer = file(3, 1);
        key(&mut writer, "k", ValueType::U8);
        let mut writer = file(3, 1);
        writer.string("k").u32(13);
        let buf = writer.finish();
        assert_eq!(
            parse_header(&buf),
            Err(GgufError::InvalidValueType {
                offset: 33,
                value_type: 13,
            })
        );

        // Boolean byte other than 0 or 1.
        let mut writer = file(3, 1);
        writer.string("k").u32(ValueType::Bool as u32).raw(2);
        let buf = writer.finish();
        assert_eq!(
            parse_header(&buf),
            Err(GgufError::InvalidBool {
                offset: 37,
                value: 2
            })
        );

        // The same key twice.
        let mut writer = file(3, 2);
        key(&mut writer, "k", ValueType::U8).u8(1);
        key(&mut writer, "k", ValueType::U8).u8(2);
        let buf = writer.finish();
        assert_eq!(
            parse_header(&buf),
            Err(GgufError::DuplicateKey("k".to_owned()))
        );
    }

    #[test]
    fn alignment_is_validated() {
        let header = parse_header(&all_types_header()).expect("a valid header");
        assert_eq!(header.alignment, DEFAULT_ALIGNMENT);

        let mut writer = file(3, 1);
        key(&mut writer, ALIGNMENT_KEY, ValueType::U32).u32(64);
        let buf = writer.finish();
        assert_eq!(
            parse_header(&buf).expect("64 is a power of two").alignment,
            64
        );

        for alignment in [0_u32, 48] {
            let mut writer = file(3, 1);
            key(&mut writer, ALIGNMENT_KEY, ValueType::U32).u32(alignment);
            let buf = writer.finish();
            assert_eq!(
                parse_header(&buf),
                Err(GgufError::BadAlignment(u64::from(alignment)))
            );
        }

        let mut writer = file(3, 1);
        key(&mut writer, ALIGNMENT_KEY, ValueType::String).string("64");
        let buf = writer.finish();
        assert_eq!(
            parse_header(&buf),
            Err(GgufError::WrongType {
                key: ALIGNMENT_KEY.to_owned(),
                expected: "u32",
            })
        );
    }

    #[test]
    fn typed_accessors_reject_wrong_types() {
        let header = parse_header(&all_types_header()).expect("a valid header");
        assert_eq!(
            header.metadata.get_u64("string"),
            Err(GgufError::WrongType {
                key: "string".to_owned(),
                expected: "u64",
            })
        );
        assert_eq!(
            header.metadata.get_str("u32"),
            Err(GgufError::WrongType {
                key: "u32".to_owned(),
                expected: "string",
            })
        );

        assert_eq!(Value::I32(-1).as_u64(), None);
        assert_eq!(Value::I64(i64::MIN).as_u64(), None);
        assert_eq!(Value::I32(3).as_u64(), Some(3));
        assert_eq!(Value::Bool(true).as_str(), None);
        assert_eq!(Value::String("x".to_owned()).as_str(), Some("x"));
        assert_eq!(Value::U8(1).as_array(), None);
        let empty = Value::Array {
            elem_type: ValueType::U8,
            values: vec![],
        };
        assert_eq!(empty.as_array(), Some(&[][..]));
    }
}
