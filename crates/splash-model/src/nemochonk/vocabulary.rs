//! The part of the NemoChonk vocabulary that a draft proposes from.

use splash_gguf::{GgufFile, TensorView, dequantize_to_vec};
use splash_metal::Device;
use splash_tokenizer::Tokenizer;

use crate::Result;
use crate::affine::quantize_affine4;
use crate::draft::vocabulary::{DraftHead, Part, latin};
use crate::float::bf16_bits;
use crate::planes::{Planes, tensor_of};
use crate::quant::{AFFINE4, TILE_ROWS};

/// The first tokens, which the part has whatever their script: the special ones
/// and the commonest.
const COMMON: u32 = 16_384;
/// Rows rounded at a time.
const RUN: usize = 64 * TILE_ROWS as usize;

/// The head over the tokens of Latin scripts of `whole`, that of the model in
/// `file`. Its weights are rounded to 4 bits, half of what they are stored in:
/// a draft only guesses.
pub(super) fn narrower_heads(
    device: &Device,
    file: &GgufFile,
    whole: &Planes,
) -> Result<Vec<DraftHead>> {
    let texts = Tokenizer::vocabulary_bytes(&file.header().metadata)?;
    let tokens = part_tokens(&texts);
    let stored = tensor_of(file, "output.weight", whole.rows, whole.columns)?;
    let weights = Planes::empty(device, &AFFINE4, tokens.len() as u32, whole.columns)?;
    for (index, run) in tokens.chunks(RUN).enumerate() {
        let first = (index * RUN) as u32;
        let place = weights.rows_in(first..first + run.len() as u32)?;
        place.fill(device, &rounded(&stored, whole.rows, run)?)?;
    }
    let part = Part::new(tokens.into_iter());
    Ok(vec![DraftHead::new(device, vec![weights], part)?])
}

/// The rows of `tokens`, of the `rows` in `stored`, in affine groups.
fn rounded(stored: &TensorView, rows: u32, tokens: &[u32]) -> Result<Vec<u8>> {
    let row_bytes = stored.bytes.len() / rows as usize;
    let native: Vec<u8> = tokens
        .iter()
        .flat_map(|&token| &stored.bytes[token as usize * row_bytes..][..row_bytes])
        .copied()
        .collect();
    let weights = dequantize_to_vec(stored.dtype, &native)?;
    let halves = weights.iter().flat_map(|&w| bf16_bits(w).to_le_bytes());
    quantize_affine4(&halves.collect::<Vec<_>>())
}

/// The first tokens and, of the others, those whose text, of all the `texts`,
/// is of Latin scripts or a part of a character, with as many more as fill
/// whole tiles.
fn part_tokens(texts: &[Vec<u8>]) -> Vec<u32> {
    let is_held = |&token: &u32| {
        let text = &texts[token as usize];
        token < COMMON || latin(text) || std::str::from_utf8(text).is_err()
    };
    let (mut tokens, others): (Vec<u32>, Vec<u32>) = (0..texts.len() as u32).partition(is_held);
    let missing = tokens.len().next_multiple_of(TILE_ROWS as usize) - tokens.len();
    tokens.extend(others.into_iter().take(missing));
    tokens.sort_unstable();
    tokens
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_part_fills_whole_tiles_in_order() {
        let mut texts = vec!["это".as_bytes().to_vec(); 2 * COMMON as usize];
        texts[20_000] = b"perch".to_vec();
        texts[30_000] = b"\xe6\x97".to_vec();
        let fill = COMMON..COMMON + TILE_ROWS - 2;
        let expected = (0..COMMON).chain(fill).chain([20_000, 30_000]);
        assert_eq!(part_tokens(&texts), expected.collect::<Vec<_>>());
    }

    #[test]
    fn a_vocabulary_that_ends_early_is_held_whole() {
        let texts = vec![b"a".to_vec(); 2 * TILE_ROWS as usize];
        assert_eq!(part_tokens(&texts).len(), texts.len());
    }
}
