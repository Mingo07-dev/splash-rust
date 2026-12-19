//! Tensor table of the real M6 GGUF. Needs the model: run with
//! `SPLASH_RUST_M6_GGUF=<path> cargo test -p splash-gguf -- --ignored`.

use std::collections::HashMap;

use splash_gguf::{GgufFile, TensorType};

/// Type counts of the M6 model; any other type in the file fails the test.
fn expected_types() -> HashMap<TensorType, usize> {
    HashMap::from([
        (TensorType::F32, 335),
        (TensorType::Q8_0, 384),
        (TensorType::Q5_K, 57),
        (TensorType::Q4_K, 48),
        (TensorType::F16, 57),
        (TensorType::BF16, 24),
        (TensorType::Q6_K, 5),
        (TensorType::IQ4_NL, 2),
    ])
}

#[test]
#[ignore = "needs the M6 GGUF (SPLASH_RUST_M6_GGUF)"]
fn maps_the_m6_tensors() {
    let path = std::env::var("SPLASH_RUST_M6_GGUF").expect("SPLASH_RUST_M6_GGUF is set");
    let file = GgufFile::open(path).expect("the M6 GGUF maps");

    assert_eq!(file.tensors().len(), 912);

    let mut counts: HashMap<TensorType, usize> = HashMap::new();
    for tensor in file.tensors().iter() {
        *counts.entry(tensor.dtype).or_default() += 1;
        let view = file
            .tensor(&tensor.name)
            .expect("every tensor is in the file");
        assert_eq!(view.bytes.len() as u64, tensor.n_bytes);
    }
    assert_eq!(counts, expected_types());

    let token_embd = file
        .tensor("token_embd.weight")
        .expect("token_embd.weight is in the file");
    assert_eq!(token_embd.dtype, TensorType::IQ4_NL);
}
