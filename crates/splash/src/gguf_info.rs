//! Summary of a mapped GGUF file: header, tensor types and name patterns.

use std::collections::HashMap;
use std::fmt::Write;

use splash_gguf::{GgufFile, TensorType};

/// Binary units, from KiB up to PiB.
const UNITS: [&str; 5] = ["KiB", "MiB", "GiB", "TiB", "PiB"];

/// One step of the binary units, in bytes.
const STEP: u64 = 1024;

/// One step of the binary units, as an `f64`, for the division.
const STEP_F64: f64 = 1024.0;

/// Builds the `gguf-info` report of an opened GGUF file.
pub fn report(file: &GgufFile) -> String {
    let mut out = String::new();
    write_report(&mut out, file).expect("writing to a String cannot fail");
    out
}

/// Writes the `gguf-info` report of `file` into `out`.
fn write_report(out: &mut String, file: &GgufFile) -> std::fmt::Result {
    let header = file.header();
    writeln!(
        out,
        "GGUF v{}, {} tensors, {} metadata keys, alignment {}",
        header.version,
        file.tensors().len(),
        header.metadata.len(),
        header.alignment
    )?;
    if let Ok(Some(architecture)) = header.metadata.get_str("general.architecture") {
        writeln!(out, "architecture: {architecture}")?;
    }
    writeln!(
        out,
        "data offset: {}, tensor data: {}",
        file.tensors().data_offset(),
        format_bytes(tensor_bytes(file))
    )?;
    out.push('\n');
    by_type(out, file)?;
    by_pattern(out, file)
}

/// Replaces every all-digit dot-separated segment of a tensor name with `*`.
pub fn name_pattern(name: &str) -> String {
    name.split('.')
        .map(|segment| {
            if !segment.is_empty() && segment.bytes().all(|byte| byte.is_ascii_digit()) {
                "*"
            } else {
                segment
            }
        })
        .collect::<Vec<_>>()
        .join(".")
}

/// Formats a byte count with binary units: `512 B`, `1.50 KiB`, `34.10 GiB`.
pub fn format_bytes(n: u64) -> String {
    if n < STEP {
        return format!("{n} B");
    }
    // Rounded display only: precision loss above 2^53 bytes does not matter.
    let mut value = n as f64 / STEP_F64;
    let mut index = 0;
    while value >= STEP_F64 && index + 1 < UNITS.len() {
        value /= STEP_F64;
        index += 1;
    }
    format!("{value:.2} {}", UNITS[index])
}

/// Total number of bytes of tensor data in `file`.
fn tensor_bytes(file: &GgufFile) -> u64 {
    file.tensors().iter().map(|tensor| tensor.n_bytes).sum()
}

/// One row of the per-type table.
#[derive(Default)]
struct TypeRow {
    /// Index of the first tensor of this type, to break ties deterministically.
    first: usize,
    /// Number of tensors of this type.
    count: usize,
    /// Total size in bytes of the tensors of this type.
    bytes: u64,
}

/// Writes the per-type table: one row per ggml type, largest first.
fn by_type(out: &mut String, file: &GgufFile) -> std::fmt::Result {
    let mut rows: HashMap<TensorType, TypeRow> = HashMap::new();
    for (index, tensor) in file.tensors().iter().enumerate() {
        let row = rows.entry(tensor.dtype).or_insert_with(|| TypeRow {
            first: index,
            ..TypeRow::default()
        });
        row.count += 1;
        row.bytes += tensor.n_bytes;
    }

    let mut rows: Vec<(TensorType, TypeRow)> = rows.into_iter().collect();
    rows.sort_by_key(|(_, row)| (std::cmp::Reverse(row.bytes), row.first));

    let name_width = column_width(rows.iter().map(|(dtype, _)| dtype.name()));
    writeln!(out, "by type:")?;
    for (dtype, row) in &rows {
        writeln!(
            out,
            "  {:<name_width$} {:>6} {:>11}",
            dtype.name(),
            row.count,
            format_bytes(row.bytes)
        )?;
    }
    Ok(())
}

/// One row of the per-name-pattern table.
#[derive(Default)]
struct PatternRow {
    /// Index of the first tensor of this pattern, which fixes the row order.
    first: usize,
    /// Number of tensors matching this pattern.
    count: usize,
    /// Distinct types of the group, in order of appearance.
    dtypes: Vec<TensorType>,
    /// Shape of the first tensor of the group.
    dims: Vec<u64>,
    /// Number of tensors of the group whose shape differs from that one.
    other_shapes: usize,
}

/// Writes the per-name-pattern table, in order of first appearance.
fn by_pattern(out: &mut String, file: &GgufFile) -> std::fmt::Result {
    let mut rows: HashMap<String, PatternRow> = HashMap::new();
    for (index, tensor) in file.tensors().iter().enumerate() {
        let row = rows
            .entry(name_pattern(&tensor.name))
            .or_insert_with(|| PatternRow {
                first: index,
                dims: tensor.dims.clone(),
                ..PatternRow::default()
            });
        row.count += 1;
        if !row.dtypes.contains(&tensor.dtype) {
            row.dtypes.push(tensor.dtype);
        }
        if tensor.dims != row.dims {
            row.other_shapes += 1;
        }
    }

    let mut rows: Vec<(String, PatternRow)> = rows.into_iter().collect();
    rows.sort_by_key(|(_, row)| row.first);

    let types: Vec<String> = rows.iter().map(|(_, row)| types_of(&row.dtypes)).collect();
    let pattern_width = column_width(rows.iter().map(|(pattern, _)| pattern.as_str()));
    let types_width = column_width(types.iter().map(String::as_str));
    writeln!(out, "by name pattern:")?;
    for ((pattern, row), types) in rows.iter().zip(&types) {
        let note = if row.other_shapes > 0 {
            format!(" (+{} other shapes)", row.other_shapes)
        } else {
            String::new()
        };
        writeln!(
            out,
            "  {:<pattern_width$} {:>6}  {:<types_width$} {}{note}",
            pattern,
            row.count,
            types,
            shape(&row.dims)
        )?;
    }
    Ok(())
}

/// Width of a left-aligned text column: its longest cell.
fn column_width<'a>(cells: impl Iterator<Item = &'a str>) -> usize {
    cells.map(str::len).max().unwrap_or(0)
}

/// Joins the distinct types of a pattern group with `/`.
fn types_of(dtypes: &[TensorType]) -> String {
    let mut text = String::new();
    for dtype in dtypes {
        if !text.is_empty() {
            text.push('/');
        }
        text.push_str(dtype.name());
    }
    text
}

/// Renders the shape of a tensor as `[d0, d1]`, in file order.
fn shape(dims: &[u64]) -> String {
    let dims = dims
        .iter()
        .map(u64::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    format!("[{dims}]")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_digit_segments_become_a_star() {
        assert_eq!(name_pattern("blk.12.ffn_up.weight"), "blk.*.ffn_up.weight");
        assert_eq!(name_pattern("token_embd.weight"), "token_embd.weight");
        assert_eq!(name_pattern("blk.3.exps.0.w"), "blk.*.exps.*.w");
        assert_eq!(name_pattern("a.b1.c"), "a.b1.c");
    }

    #[test]
    fn byte_counts_use_binary_units() {
        assert_eq!(format_bytes(0), "0 B");
        assert_eq!(format_bytes(512), "512 B");
        assert_eq!(format_bytes(1536), "1.50 KiB");
        assert_eq!(format_bytes(2 * 1024 * 1024), "2.00 MiB");
        assert_eq!(
            format_bytes(34 * 1024 * 1024 * 1024 + 107_374_182),
            "34.10 GiB"
        );
    }
}
