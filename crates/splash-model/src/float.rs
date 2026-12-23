//! bf16 as the kernels round it: to nearest, ties to even.

pub use splash_gguf::dequant::bf16_to_f32;

/// The bits of the bf16 nearest `value`, which must not be NaN.
pub fn bf16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) as u16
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
    fn only_values_without_low_bits_are_exact() {
        assert!(bf16_exact(1.5));
        assert!(!bf16_exact(0.1));
        assert_eq!(bf16_round(0.1), bf16_round(bf16_round(0.1)));
    }
}
