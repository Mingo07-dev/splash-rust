//! What a scan adds to the coefficients of a block, in a sequential file and in
//! each of the four kinds of a progressive one (libjpeg's `jdhuff.c` and
//! `jdphuff.c`; see THIRD_PARTY_NOTICES.md).

use super::Refused;
use super::huffman::{Bits, Table};

/// The place of each coefficient of the zigzag order in an 8 by 8 block.
pub(super) const ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

pub(super) type Block = [i16; 64];

/// Which coefficients a scan gives, in zigzag order, and to which bits.
#[derive(Debug, Clone, Copy)]
pub(super) struct Band {
    pub(super) first: usize,
    pub(super) last: usize,
    /// The bit the band was given down to before, 0 for a first scan of it.
    pub(super) high: u32,
    /// The bit this scan gives it down to.
    pub(super) low: u32,
}

/// The tables a component's blocks are decoded with.
#[derive(Clone, Copy)]
pub(super) struct Tables<'a> {
    pub(super) dc: Option<&'a Table>,
    pub(super) ac: Option<&'a Table>,
}

/// What passes from a block of a scan to the next.
#[derive(Default)]
pub(super) struct State {
    /// The last DC value of each component of the scan.
    pub(super) predictors: [i32; 3],
    /// The blocks still to come in which the band has nothing more.
    ended: u32,
}

/// One block of a sequential scan: all of its coefficients.
pub(super) fn sequential(
    bits: &mut Bits<'_>,
    tables: Tables<'_>,
    predictor: &mut i32,
    block: &mut Block,
) -> Result<(), Refused> {
    block[0] = difference(bits, tables.dc, predictor)?;
    let ac = tables.ac.ok_or(Refused)?;
    let mut k = 1;
    while k < 64 {
        let symbol = bits.symbol(ac)?;
        let (run, size) = (usize::from(symbol >> 4), symbol & 15);
        if size == 0 {
            if run != 15 {
                break;
            }
            k += 16;
            continue;
        }
        k += run;
        let value = bits.signed(size)?;
        *block
            .get_mut(*ZIGZAG.get(k).ok_or(Refused)?)
            .ok_or(Refused)? = value as i16;
        k += 1;
    }
    Ok(())
}

/// The DC value that the difference coded next gives.
fn difference(
    bits: &mut Bits<'_>,
    table: Option<&Table>,
    predictor: &mut i32,
) -> Result<i16, Refused> {
    let size = bits.symbol(table.ok_or(Refused)?)?;
    if size > 15 {
        return Err(Refused);
    }
    *predictor = predictor.wrapping_add(bits.signed(size)?);
    Ok(*predictor as i16)
}

/// One block of a progressive scan.
pub(super) fn progressive(
    bits: &mut Bits<'_>,
    tables: Tables<'_>,
    band: Band,
    state: &mut State,
    component: usize,
    block: &mut Block,
) -> Result<(), Refused> {
    match (band.first, band.high) {
        (0, 0) => {
            let value = difference(bits, tables.dc, &mut state.predictors[component])?;
            block[0] = (i32::from(value) << band.low) as i16;
        }
        (0, _) => {
            if bits.take(1)? != 0 {
                block[0] |= (1i32 << band.low) as i16;
            }
        }
        (_, 0) => first_of_band(bits, tables.ac.ok_or(Refused)?, band, state, block)?,
        _ => more_of_band(bits, tables.ac.ok_or(Refused)?, band, state, block)?,
    }
    Ok(())
}

/// The blocks an end-of-band symbol of `run` covers, this one included.
fn end_run(bits: &mut Bits<'_>, run: u32) -> Result<u32, Refused> {
    Ok((1 << run) + bits.take(run)?)
}

fn first_of_band(
    bits: &mut Bits<'_>,
    table: &Table,
    band: Band,
    state: &mut State,
    block: &mut Block,
) -> Result<(), Refused> {
    if state.ended > 0 {
        state.ended -= 1;
        return Ok(());
    }
    let mut k = band.first;
    while k <= band.last {
        let symbol = bits.symbol(table)?;
        let (run, size) = (u32::from(symbol >> 4), symbol & 15);
        if size == 0 {
            if run != 15 {
                state.ended = end_run(bits, run)? - 1;
                break;
            }
            k += 16;
            continue;
        }
        k += run as usize;
        let value = bits.signed(size)? << band.low;
        block[*ZIGZAG.get(k).ok_or(Refused)?] = value as i16;
        k += 1;
    }
    Ok(())
}

/// A further bit of a band: new coefficients of magnitude one, and a
/// correction bit for each one already there.
fn more_of_band(
    bits: &mut Bits<'_>,
    table: &Table,
    band: Band,
    state: &mut State,
    block: &mut Block,
) -> Result<(), Refused> {
    let one = 1i16 << band.low;
    let mut k = band.first;
    if state.ended == 0 {
        while k <= band.last {
            let symbol = bits.symbol(table)?;
            let (mut run, size) = (u32::from(symbol >> 4), symbol & 15);
            let mut value = 0;
            if size != 0 {
                if size != 1 {
                    return Err(Refused);
                }
                value = if bits.take(1)? != 0 { one } else { -one };
            } else if run != 15 {
                state.ended = end_run(bits, run)?;
                break;
            }
            // Passes `run` zero coefficients, correcting the others on the way.
            while k <= band.last {
                let coefficient = &mut block[ZIGZAG[k]];
                if *coefficient != 0 {
                    correct(bits, coefficient, one)?;
                } else if run == 0 {
                    break;
                } else {
                    run -= 1;
                }
                k += 1;
            }
            if value != 0 {
                block[*ZIGZAG.get(k).ok_or(Refused)?] = value;
            }
            k += 1;
        }
    }
    if state.ended > 0 {
        for &at in ZIGZAG.iter().take(band.last + 1).skip(k) {
            if block[at] != 0 {
                correct(bits, &mut block[at], one)?;
            }
        }
        state.ended -= 1;
    }
    Ok(())
}

fn correct(bits: &mut Bits<'_>, coefficient: &mut i16, one: i16) -> Result<(), Refused> {
    if bits.take(1)? != 0 && *coefficient & one == 0 {
        *coefficient = coefficient.wrapping_add(if *coefficient >= 0 { one } else { -one });
    }
    Ok(())
}
