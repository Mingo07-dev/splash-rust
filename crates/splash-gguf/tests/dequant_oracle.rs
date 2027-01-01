//! Checks `splash_gguf::dequantize` against the gguf-py oracle, bit for bit.
//!
//! Run, in order (the other models' variables and folders for their own tests):
//!
//! 1. `scripts/fetch-oracle-tools.sh`
//! 2. `.venv-oracle/bin/python -I scripts/oracle/dump_dequant.py --gguf "$SPLASH_RUST_M6_GGUF"`,
//!    for Muse Glimmer with `--out testdata/oracle/glimmer/dequant`, for its projector with
//!    `--blocks 16 --out testdata/oracle/glimmer/vision/dequant`, for NemoChonk with
//!    `--blocks 200 --out testdata/oracle/nemo/dequant`, for its file of mixed types with
//!    `--blocks 100 --out testdata/oracle/gsq/nemo/dequant`, for a Qwen4 in two parts
//!    each with `--out testdata/oracle/unsloth/dequant/<1 or 2>`
//! 3. `SPLASH_RUST_M6_GGUF=<path> cargo test -p splash-gguf --test dequant_oracle -- --ignored`

use std::collections::BTreeMap;
use std::path::Path;

use splash_gguf::{GgufFile, dequantize_to_vec};

#[test]
#[ignore = "needs the M6 GGUF (SPLASH_RUST_M6_GGUF) and the gguf-py oracle output"]
fn m6_matches_gguf_py_bit_for_bit() {
    let types = [
        "F32", "F16", "BF16", "Q8_0", "Q4_K", "Q5_K", "Q6_K", "IQ4_NL",
    ];
    check("SPLASH_RUST_M6_GGUF", "dequant", &types);
}

#[test]
#[ignore = "needs a Muse Glimmer GGUF (SPLASH_RUST_GLIMMER_GGUF) and the gguf-py oracle output"]
fn glimmer_matches_gguf_py_bit_for_bit() {
    check(
        "SPLASH_RUST_GLIMMER_GGUF",
        "glimmer/dequant",
        &["F32", "Q4_K"],
    );
}

#[test]
#[ignore = "needs Muse Glimmer's projector (SPLASH_RUST_GLIMMER_MMPROJ) and the gguf-py oracle output"]
fn glimmer_projector_matches_gguf_py_bit_for_bit() {
    check(
        "SPLASH_RUST_GLIMMER_MMPROJ",
        "glimmer/vision/dequant",
        &["F32", "BF16", "Q8_0", "Q4_1"],
    );
}

#[test]
#[ignore = "needs a NemoChonk GGUF (SPLASH_RUST_NEMO_GGUF) and the gguf-py oracle output"]
fn nemochonk_matches_gguf_py_bit_for_bit() {
    check(
        "SPLASH_RUST_NEMO_GGUF",
        "nemo/dequant",
        &["F32", "Q8_0", "IQ3_XXS"],
    );
}

#[test]
#[ignore = "needs the published NemoChonk GGUF of mixed types (SPLASH_RUST_NEMO_GSQ_GGUF) and the gguf-py oracle output"]
fn nemochonk_of_mixed_types_matches_gguf_py_bit_for_bit() {
    let types = [
        "F32", "BF16", "Q8_0", "Q4_K", "IQ4_XS", "IQ3_S", "IQ3_XXS", "IQ2_S", "IQ2_XS", "IQ2_XXS",
    ];
    check("SPLASH_RUST_NEMO_GSQ_GGUF", "gsq/nemo/dequant", &types);
}

#[test]
#[ignore = "needs unsloth's Qwen4 GGUF, its first part (SPLASH_RUST_QWEN4_SPLIT_GGUF), and the gguf-py oracle output"]
fn split_qwen4_matches_gguf_py_bit_for_bit() {
    let types = ["F32", "F16", "BF16", "Q8_0", "Q4_K", "Q5_K", "Q6_K"];
    check("SPLASH_RUST_QWEN4_SPLIT_GGUF", "unsloth/dequant/1", &types);
    check(
        "SPLASH_RUST_QWEN4_SPLIT_GGUF",
        "unsloth/dequant/2",
        &["IQ4_NL"],
    );
}

/// Dequantizes the blocks of `folder`'s `samples.tsv`, which must hold every
/// type of `types`, from the GGUF that `variable` names.
fn check(variable: &str, folder: &str, types: &[&str]) {
    let path = std::env::var(variable).unwrap_or_else(|_| panic!("set {variable}"));
    let file = GgufFile::open(&path).expect("the GGUF opens");

    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata/oracle")
        .join(folder);
    let tsv_path = dir.join("samples.tsv");
    let tsv = std::fs::read_to_string(tsv_path)
        .expect("run scripts/oracle/dump_dequant.py to produce samples.tsv");

    let mut checked: BTreeMap<&str, usize> = BTreeMap::new();
    let mut bad: BTreeMap<&str, usize> = BTreeMap::new();
    let mut first: Vec<String> = Vec::new();

    for line in tsv.lines() {
        if line.is_empty() {
            continue;
        }
        let mut it = line.split('\t');
        let name = it.next().expect("tensor name");
        let type_name = it.next().expect("type name");
        let idx: usize = it.next().expect("block index").parse().expect("number");
        let fname = it.next().expect("sample file");

        let view = file.tensor(name).expect("tensor is in the GGUF");
        assert_eq!(view.dtype.name(), type_name, "type mismatch for {name}");

        let type_size = view.dtype.type_size() as usize;
        let block = &view.bytes[idx * type_size..(idx + 1) * type_size];
        let got = dequantize_to_vec(view.dtype, block).expect("dequantize");

        let exp_path = dir.join(fname);
        let exp_bytes = std::fs::read(&exp_path).expect("read sample file");
        let expected: Vec<f32> = exp_bytes
            .chunks(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();

        assert_eq!(
            got.len(),
            expected.len(),
            "length mismatch for {name} block {idx}"
        );

        let mut bad_n = 0usize;
        for (i, (g, e)) in got.iter().zip(expected.iter()).enumerate() {
            if g.to_bits() != e.to_bits() {
                bad_n += 1;
                if first.len() < 5 {
                    first.push(format!(
                        "{name} block {idx} element {i}: got {:#010x}, expected {:#010x}",
                        g.to_bits(),
                        e.to_bits()
                    ));
                }
            }
        }

        *checked.entry(type_name).or_insert(0) += 1;
        if bad_n > 0 {
            *bad.entry(type_name).or_insert(0) += 1;
        }
    }

    eprintln!("checked blocks per type: {checked:?}");

    for t in types {
        assert!(checked.contains_key(*t), "type {t} was not checked");
    }

    assert!(
        bad.is_empty(),
        "dequant mismatches per type: {bad:?}\nfirst messages:\n{}",
        first.join("\n")
    );
}
