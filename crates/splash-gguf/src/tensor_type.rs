//! ggml tensor types and the byte layout of their blocks.

/// A ggml tensor type, tagged with its GGUF id.
///
/// The variant names follow ggml and `gguf-py`; ids 4, 5, 31 to 33 and 36 to
/// 38 are unassigned.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
#[allow(non_camel_case_types)]
pub enum TensorType {
    /// 32-bit float, id 0.
    F32 = 0,
    /// 16-bit float, id 1.
    F16 = 1,
    /// 4-bit quantisation, 32 elements per block, id 2.
    Q4_0 = 2,
    /// 4-bit quantisation with a minimum, 32 elements per block, id 3.
    Q4_1 = 3,
    /// 5-bit quantisation, 32 elements per block, id 6.
    Q5_0 = 6,
    /// 5-bit quantisation with a minimum, 32 elements per block, id 7.
    Q5_1 = 7,
    /// 8-bit quantisation, 32 elements per block, id 8.
    Q8_0 = 8,
    /// 8-bit quantisation with a minimum, 32 elements per block, id 9.
    Q8_1 = 9,
    /// K-quant 2-bit, 256 elements per super-block, id 10.
    Q2_K = 10,
    /// K-quant 3-bit, 256 elements per super-block, id 11.
    Q3_K = 11,
    /// K-quant 4-bit, 256 elements per super-block, id 12.
    Q4_K = 12,
    /// K-quant 5-bit, 256 elements per super-block, id 13.
    Q5_K = 13,
    /// K-quant 6-bit, 256 elements per super-block, id 14.
    Q6_K = 14,
    /// K-quant 8-bit, 256 elements per super-block, id 15.
    Q8_K = 15,
    /// Importance-matrix 2-bit, 256 elements per super-block, id 16.
    IQ2_XXS = 16,
    /// Importance-matrix 2-bit, 256 elements per super-block, id 17.
    IQ2_XS = 17,
    /// Importance-matrix 3-bit, 256 elements per super-block, id 18.
    IQ3_XXS = 18,
    /// Importance-matrix 1-bit, 256 elements per super-block, id 19.
    IQ1_S = 19,
    /// Non-linear 4-bit quantisation, 32 elements per block, id 20.
    IQ4_NL = 20,
    /// Importance-matrix 3-bit, 256 elements per super-block, id 21.
    IQ3_S = 21,
    /// Importance-matrix 2-bit, 256 elements per super-block, id 22.
    IQ2_S = 22,
    /// Importance-matrix 4-bit, 256 elements per super-block, id 23.
    IQ4_XS = 23,
    /// Signed 8-bit integer, id 24.
    I8 = 24,
    /// Signed 16-bit integer, id 25.
    I16 = 25,
    /// Signed 32-bit integer, id 26.
    I32 = 26,
    /// Signed 64-bit integer, id 27.
    I64 = 27,
    /// 64-bit float, id 28.
    F64 = 28,
    /// Importance-matrix 1-bit, 256 elements per super-block, id 29.
    IQ1_M = 29,
    /// Brain floating point 16-bit, id 30.
    BF16 = 30,
    /// Ternary 1.69-bit, 256 elements per block, id 34.
    TQ1_0 = 34,
    /// Ternary 2.06-bit, 256 elements per block, id 35.
    TQ2_0 = 35,
    /// MX floating point 4-bit, 32 elements per block, id 39.
    MXFP4 = 39,
}

impl TensorType {
    /// Maps a raw GGUF type id to its [`TensorType`].
    pub fn from_u32(id: u32) -> Option<TensorType> {
        Some(match id {
            0 => TensorType::F32,
            1 => TensorType::F16,
            2 => TensorType::Q4_0,
            3 => TensorType::Q4_1,
            6 => TensorType::Q5_0,
            7 => TensorType::Q5_1,
            8 => TensorType::Q8_0,
            9 => TensorType::Q8_1,
            10 => TensorType::Q2_K,
            11 => TensorType::Q3_K,
            12 => TensorType::Q4_K,
            13 => TensorType::Q5_K,
            14 => TensorType::Q6_K,
            15 => TensorType::Q8_K,
            16 => TensorType::IQ2_XXS,
            17 => TensorType::IQ2_XS,
            18 => TensorType::IQ3_XXS,
            19 => TensorType::IQ1_S,
            20 => TensorType::IQ4_NL,
            21 => TensorType::IQ3_S,
            22 => TensorType::IQ2_S,
            23 => TensorType::IQ4_XS,
            24 => TensorType::I8,
            25 => TensorType::I16,
            26 => TensorType::I32,
            27 => TensorType::I64,
            28 => TensorType::F64,
            29 => TensorType::IQ1_M,
            30 => TensorType::BF16,
            34 => TensorType::TQ1_0,
            35 => TensorType::TQ2_0,
            39 => TensorType::MXFP4,
            _ => return None,
        })
    }

    /// Number of elements stored in one block of this type.
    pub fn block_size(self) -> u64 {
        self.layout().0
    }

    /// Number of bytes one block of this type occupies.
    pub fn type_size(self) -> u64 {
        self.layout().1
    }

    /// Spelling of this type in ggml and `gguf-py`.
    pub fn name(self) -> &'static str {
        match self {
            TensorType::F32 => "F32",
            TensorType::F16 => "F16",
            TensorType::Q4_0 => "Q4_0",
            TensorType::Q4_1 => "Q4_1",
            TensorType::Q5_0 => "Q5_0",
            TensorType::Q5_1 => "Q5_1",
            TensorType::Q8_0 => "Q8_0",
            TensorType::Q8_1 => "Q8_1",
            TensorType::Q2_K => "Q2_K",
            TensorType::Q3_K => "Q3_K",
            TensorType::Q4_K => "Q4_K",
            TensorType::Q5_K => "Q5_K",
            TensorType::Q6_K => "Q6_K",
            TensorType::Q8_K => "Q8_K",
            TensorType::IQ2_XXS => "IQ2_XXS",
            TensorType::IQ2_XS => "IQ2_XS",
            TensorType::IQ3_XXS => "IQ3_XXS",
            TensorType::IQ1_S => "IQ1_S",
            TensorType::IQ4_NL => "IQ4_NL",
            TensorType::IQ3_S => "IQ3_S",
            TensorType::IQ2_S => "IQ2_S",
            TensorType::IQ4_XS => "IQ4_XS",
            TensorType::I8 => "I8",
            TensorType::I16 => "I16",
            TensorType::I32 => "I32",
            TensorType::I64 => "I64",
            TensorType::F64 => "F64",
            TensorType::IQ1_M => "IQ1_M",
            TensorType::BF16 => "BF16",
            TensorType::TQ1_0 => "TQ1_0",
            TensorType::TQ2_0 => "TQ2_0",
            TensorType::MXFP4 => "MXFP4",
        }
    }

    /// Byte size of `n_elements` elements of this type.
    ///
    /// Returns [`None`] when the count is not a multiple of
    /// [`block_size`](Self::block_size) or the size does not fit a `u64`.
    pub fn row_bytes(self, n_elements: u64) -> Option<u64> {
        let (block_size, type_size) = self.layout();
        if !n_elements.is_multiple_of(block_size) {
            return None;
        }
        (n_elements / block_size).checked_mul(type_size)
    }

    /// Returns `(block_size, type_size)`: elements per block and bytes per block.
    fn layout(self) -> (u64, u64) {
        match self {
            TensorType::F32 => (1, 4),
            TensorType::F16 => (1, 2),
            TensorType::Q4_0 => (32, 18),
            TensorType::Q4_1 => (32, 20),
            TensorType::Q5_0 => (32, 22),
            TensorType::Q5_1 => (32, 24),
            TensorType::Q8_0 => (32, 34),
            TensorType::Q8_1 => (32, 36),
            TensorType::Q2_K => (256, 84),
            TensorType::Q3_K => (256, 110),
            TensorType::Q4_K => (256, 144),
            TensorType::Q5_K => (256, 176),
            TensorType::Q6_K => (256, 210),
            TensorType::Q8_K => (256, 292),
            TensorType::IQ2_XXS => (256, 66),
            TensorType::IQ2_XS => (256, 74),
            TensorType::IQ3_XXS => (256, 98),
            TensorType::IQ1_S => (256, 50),
            TensorType::IQ4_NL => (32, 18),
            TensorType::IQ3_S => (256, 110),
            TensorType::IQ2_S => (256, 82),
            TensorType::IQ4_XS => (256, 136),
            TensorType::I8 => (1, 1),
            TensorType::I16 => (1, 2),
            TensorType::I32 => (1, 4),
            TensorType::I64 => (1, 8),
            TensorType::F64 => (1, 8),
            TensorType::IQ1_M => (256, 56),
            TensorType::BF16 => (1, 2),
            TensorType::TQ1_0 => (256, 54),
            TensorType::TQ2_0 => (256, 66),
            TensorType::MXFP4 => (32, 17),
        }
    }
}

impl std::fmt::Display for TensorType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every variant, in declaration order.
    const ALL: [TensorType; 32] = [
        TensorType::F32,
        TensorType::F16,
        TensorType::Q4_0,
        TensorType::Q4_1,
        TensorType::Q5_0,
        TensorType::Q5_1,
        TensorType::Q8_0,
        TensorType::Q8_1,
        TensorType::Q2_K,
        TensorType::Q3_K,
        TensorType::Q4_K,
        TensorType::Q5_K,
        TensorType::Q6_K,
        TensorType::Q8_K,
        TensorType::IQ2_XXS,
        TensorType::IQ2_XS,
        TensorType::IQ3_XXS,
        TensorType::IQ1_S,
        TensorType::IQ4_NL,
        TensorType::IQ3_S,
        TensorType::IQ2_S,
        TensorType::IQ4_XS,
        TensorType::I8,
        TensorType::I16,
        TensorType::I32,
        TensorType::I64,
        TensorType::F64,
        TensorType::IQ1_M,
        TensorType::BF16,
        TensorType::TQ1_0,
        TensorType::TQ2_0,
        TensorType::MXFP4,
    ];

    #[test]
    fn every_id_round_trips() {
        for &dtype in &ALL {
            assert_eq!(TensorType::from_u32(dtype as u32), Some(dtype));
            assert_eq!(dtype.to_string(), dtype.name());
        }
    }

    #[test]
    fn unassigned_ids_have_no_type() {
        for id in [4_u32, 5, 31, 40, u32::MAX] {
            assert_eq!(TensorType::from_u32(id), None, "id {id}");
        }
    }

    #[test]
    fn block_layouts_match_ggml() {
        let cases = [
            (TensorType::F32, 1, 4),
            (TensorType::F16, 1, 2),
            (TensorType::BF16, 1, 2),
            (TensorType::Q8_0, 32, 34),
            (TensorType::Q4_K, 256, 144),
            (TensorType::Q5_K, 256, 176),
            (TensorType::Q6_K, 256, 210),
            (TensorType::IQ4_NL, 32, 18),
        ];
        for (dtype, block_size, type_size) in cases {
            assert_eq!(dtype.block_size(), block_size);
            assert_eq!(dtype.type_size(), type_size);
        }
    }

    #[test]
    fn row_bytes_follow_the_layout() {
        assert_eq!(TensorType::Q8_0.row_bytes(64), Some(68));
        assert_eq!(TensorType::Q4_K.row_bytes(512), Some(288));
        assert_eq!(TensorType::F32.row_bytes(3), Some(12));
        assert_eq!(TensorType::Q8_0.row_bytes(33), None);
        assert_eq!(TensorType::F64.row_bytes(u64::MAX), None);
    }
}
