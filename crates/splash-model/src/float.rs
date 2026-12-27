//! bf16 as the kernels round it, and f16: to nearest, ties to even.

pub use splash_gguf::dequant::{bf16_to_f32, f16_to_f32};

/// The bits of the bf16 nearest `value`, which must not be NaN.
pub fn bf16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) as u16
}

/// The bits of the f16 nearest `value`, which must not be NaN: infinity beyond
/// the largest.
pub fn f16_bits(value: f64) -> u16 {
    const LEAST_EXPONENT: i32 = -14;
    const MANTISSA: i32 = 10;
    const INFINITY: u16 = 0x7C00;
    let sign = u16::from(value.is_sign_negative()) << 15;
    let value = value.abs();
    let exponent = (value.to_bits() >> (f64::MANTISSA_DIGITS - 1)) as i32 - (f64::MAX_EXP - 1);
    if exponent >= -LEAST_EXPONENT + 2 {
        return sign | INFINITY;
    }
    // Subnormal values are as far apart as those of the least exponent.
    let exponent = exponent.max(LEAST_EXPONENT);
    let steps = (value * 2f64.powi(MANTISSA - exponent)).round_ties_even();
    // The mantissa's implicit bit adds the one the exponent lacks here.
    sign | (((exponent - LEAST_EXPONENT) << MANTISSA) as u16 + steps as u16)
}

/// `value` rounded to bf16.
pub fn bf16_round(value: f32) -> f32 {
    bf16_to_f32(bf16_bits(value))
}

/// Whether bf16 represents `value` exactly.
pub fn bf16_exact(value: f32) -> bool {
    value.to_bits() & 0xFFFF == 0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ties_round_to_the_even_neighbour() {
        let halfway = |bits: u32| f32::from_bits(bits << 16 | 0x8000);
        assert_eq!(bf16_bits(halfway(0x3F80)), 0x3F80);
        assert_eq!(bf16_bits(halfway(0x3F81)), 0x3F82);
        assert_eq!(bf16_bits(-1.0), 0xBF80);
    }

    #[test]
    fn every_f16_is_its_own_nearest() {
        for bits in (0..=0xFFFF).filter(|bits| bits & 0x7FFF <= 0x7C00) {
            assert_eq!(f16_bits(f64::from(f16_to_f32(bits))), bits, "{bits:#x}");
        }
    }

    #[test]
    fn values_between_two_f16_go_to_the_nearest() {
        for low in [0, 1, 0x3FF, 0x400, 0x3BFF, 0x3C00, 0x7BFE] {
            let [below, above] = [low, low + 1].map(|bits| f64::from(f16_to_f32(bits)));
            let halfway = (below + above) / 2.0;
            assert_eq!(f16_bits(halfway), low + low % 2, "halfway after {low:#x}");
            assert_eq!(f16_bits(halfway.next_down()), low);
            assert_eq!(f16_bits(-halfway.next_up()), 0x8000 | (low + 1));
        }
        assert_eq!(f16_bits(65519.9), 0x7BFF);
        assert_eq!(f16_bits(65520.0), 0x7C00);
        assert_eq!(f16_bits(-1e300), 0xFC00);
        assert_eq!(f16_bits(1e-300), 0);
    }

    #[test]
    fn only_values_without_low_bits_are_exact() {
        assert!(bf16_exact(1.5));
        assert!(!bf16_exact(0.1));
        assert_eq!(bf16_round(0.1), bf16_round(bf16_round(0.1)));
    }
}
