//! NVFP4 weights decoded apart from the crate's own, by the formats' values.

use splash_model::safetensors::{Dtype, Safetensors};

/// A module's row of weights: each code's value times the scale of its 16
/// weights times the tensor's.
pub fn nvfp4_row(files: &Safetensors, module: &str, shape: [usize; 2], row: usize) -> Vec<f32> {
    let [rows, columns] = shape.map(|n| n as u32);
    let part = |suffix: &str, columns: u32, dtype| {
        let name = format!("{module}.weight{suffix}");
        let bytes = files.bytes(&name, &[rows, columns], dtype).unwrap();
        &bytes[row * columns as usize..][..columns as usize]
    };
    let codes = part("", columns / 2, Dtype::U8);
    let scales = part("_scale", columns / 16, Dtype::F8E4M3);
    let whole = f64::from(files.number(&format!("{module}.weight_scale_2")).unwrap());
    let weight = |i: usize| {
        let code = codes[i / 2] >> (4 * (i % 2)) & 15;
        (float(code, 1) * float(scales[i / 16], 3) * whole) as f32
    };
    (0..shape[1]).map(weight).collect()
}

/// A number of a sign, an exponent and `mantissa` bits: of two exponent bits
/// where there is one of mantissa, else of four.
fn float(bits: u8, mantissa: u32) -> f64 {
    let (width, bias) = if mantissa == 1 { (2, 1) } else { (4, 7) };
    let exponent = i32::from(bits >> mantissa & ((1 << width) - 1));
    let fraction = f64::from(bits & ((1 << mantissa) - 1)) / f64::from(1 << mantissa);
    let magnitude = if exponent == 0 {
        fraction * 2f64.powi(1 - bias)
    } else {
        (1.0 + fraction) * 2f64.powi(exponent - bias)
    };
    if bits >> (mantissa + width) == 0 {
        magnitude
    } else {
        -magnitude
    }
}
