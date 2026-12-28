//! The entropy-coded bytes of a scan: their bits and the Huffman codes in them.
//! The rules are libjpeg's (see THIRD_PARTY_NOTICES.md).

use super::Refused;

/// The bits a lookup table resolves at once.
const LOOKUP: u32 = 9;

/// A Huffman table as `DHT` gives it.
#[derive(Clone)]
pub(super) struct Table {
    /// For the next `LOOKUP` bits: the code's length and symbol, if it is that short.
    lookup: [(u8, u8); 1 << LOOKUP],
    /// The largest code of each length, -1 where there is none.
    largest: [i32; 17],
    /// What added to a code of a length gives its symbol's place.
    offset: [i32; 17],
    symbols: Vec<u8>,
}

impl Table {
    /// `counts[i]` codes of length `i + 1`, standing for `symbols` in turn.
    pub(super) fn new(counts: &[u8], symbols: &[u8]) -> Result<Self, Refused> {
        let mut table = Self {
            lookup: [(0, 0); 1 << LOOKUP],
            largest: [-1; 17],
            offset: [0; 17],
            symbols: symbols.to_vec(),
        };
        let (mut code, mut place) = (0u32, 0usize);
        for (length, &count) in (1u32..=16).zip(counts) {
            let count = u32::from(count);
            // The codes of a length must fit in it, the all-ones one left free.
            if code + count >= 1 << length {
                return Err(Refused);
            }
            if count > 0 {
                table.offset[length as usize] = place as i32 - code as i32;
                for _ in 0..count {
                    let symbol = *symbols.get(place).ok_or(Refused)?;
                    if length <= LOOKUP {
                        let first = (code << (LOOKUP - length)) as usize;
                        let entries = 1 << (LOOKUP - length);
                        table.lookup[first..first + entries].fill((length as u8, symbol));
                    }
                    code += 1;
                    place += 1;
                }
                table.largest[length as usize] = code as i32 - 1;
            }
            code <<= 1;
        }
        Ok(table)
    }

    /// Whether it can code DC differences: none takes more than 15 bits.
    pub(super) fn codes_differences(&self) -> bool {
        self.symbols.iter().all(|&symbol| symbol <= 15)
    }
}

/// The bits of a scan, up to the marker that ends them. Asking for a bit past
/// it is refused: libjpeg would make up zeros for a cut file.
pub(super) struct Bits<'a> {
    data: &'a [u8],
    at: usize,
    /// The bits read and not yet taken, at the low end.
    held: u64,
    count: u32,
}

impl<'a> Bits<'a> {
    /// The bits from `at` of `data`.
    pub(super) fn new(data: &'a [u8], at: usize) -> Self {
        Self {
            data,
            at,
            held: 0,
            count: 0,
        }
    }

    /// Where the bytes not yet read begin.
    pub(super) fn position(&self) -> usize {
        self.at
    }

    fn fill(&mut self) {
        while self.count <= 56 {
            let byte = match self.data.get(self.at) {
                Some(&0xff) if self.data.get(self.at + 1) == Some(&0) => {
                    self.at += 2;
                    0xff
                }
                Some(&0xff) | None => return,
                Some(&byte) => {
                    self.at += 1;
                    byte
                }
            };
            self.held = self.held << 8 | u64::from(byte);
            self.count += 8;
        }
    }

    /// The next `count` bits, at most 16, the first of them highest.
    pub(super) fn take(&mut self, count: u32) -> Result<u32, Refused> {
        if count > self.count {
            self.fill();
            if count > self.count {
                return Err(Refused);
            }
        }
        self.count -= count;
        Ok((self.held >> self.count) as u32 & ((1 << count) - 1))
    }

    /// The symbol of the code that comes next.
    pub(super) fn symbol(&mut self, table: &Table) -> Result<u8, Refused> {
        if self.count < 16 {
            self.fill();
        }
        let ahead = if self.count >= LOOKUP {
            self.held >> (self.count - LOOKUP)
        } else {
            self.held << (LOOKUP - self.count)
        };
        let (length, symbol) = table.lookup[ahead as usize & ((1 << LOOKUP) - 1)];
        if length > 0 {
            self.take(u32::from(length))?;
            return Ok(symbol);
        }
        let mut code = self.take(LOOKUP)? as i32;
        for length in LOOKUP as usize + 1..=16 {
            code = code << 1 | self.take(1)? as i32;
            if code <= table.largest[length] {
                let place = usize::try_from(code + table.offset[length]).map_err(|_| Refused)?;
                return table.symbols.get(place).copied().ok_or(Refused);
            }
        }
        Err(Refused)
    }

    /// The number of `size` bits that follows a symbol: negative if its
    /// highest bit is zero.
    pub(super) fn signed(&mut self, size: u8) -> Result<i32, Refused> {
        if size == 0 {
            return Ok(0);
        }
        let value = self.take(u32::from(size))? as i32;
        Ok(if value < 1 << (size - 1) {
            value - (1 << size) + 1
        } else {
            value
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codes_are_read_up_to_the_marker_and_no_further() {
        // Codes 0 (symbol 5), 10 (symbol 6).
        let table = Table::new(&[1, 1], &[5, 6]).unwrap();
        // 0 10 11111 111..., then a stuffed 0xFF and a marker.
        let data = [0b0101_1111, 0xff, 0x00, 0xff, 0xd9];
        let mut bits = Bits::new(&data, 0);
        assert_eq!(bits.symbol(&table), Ok(5));
        assert_eq!(bits.symbol(&table), Ok(6));
        assert_eq!(bits.take(13), Ok(0x1fff));
        assert_eq!(bits.take(1), Err(Refused));
        assert_eq!(bits.position(), 3);
    }

    #[test]
    fn a_table_with_more_codes_than_fit_is_refused() {
        assert!(Table::new(&[2], &[1, 2]).is_err());
        assert!(Table::new(&[1, 3], &[1, 2, 3, 4]).is_err());
    }

    #[test]
    fn a_number_whose_first_bit_is_zero_is_negative() {
        let data = [0b0101_0000];
        let mut bits = Bits::new(&data, 0);
        assert_eq!(bits.signed(3), Ok(-5));
        assert_eq!(bits.signed(2), Ok(2));
    }
}
