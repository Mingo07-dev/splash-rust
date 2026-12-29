//! The pictures of a prompt: which of its tokens they stand for, and their rows
//! for as long as its steps take them.

use std::collections::VecDeque;
use std::ops::Range;

use splash_metal::{Buffer, Device};
use splash_model::target::PictureRows;
use splash_model::vision::{PatchGrid, VisionTower};
use splash_model::{ModelError, Result};

/// A picture of a prompt, whose rows stand for as many of its tokens as the
/// grid has.
#[derive(Clone, Debug)]
pub struct Picture {
    /// The first of those tokens, counted from the prompt's first.
    pub offset: usize,
    pub grid: PatchGrid,
    /// The same for the same grid and pixels alone: by it a prompt goes on from
    /// one with the same picture and not from one with another.
    pub digest: [u8; 16],
    /// Red, green and blue of the picture's rows from the top.
    pub pixels: Vec<u8>,
}

/// What makes the rows that stand for a picture: a vision tower.
pub trait Encoder {
    /// The rows of `picture`, bf16 and as wide as the model, one for each of
    /// its tokens.
    fn encode(&self, device: &Device, picture: &Picture) -> Result<Buffer>;
}

impl Encoder for VisionTower {
    fn encode(&self, device: &Device, picture: &Picture) -> Result<Buffer> {
        self.encode(device, &picture.pixels, picture.grid)
    }
}

/// Which picture stands where.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Place {
    pub(crate) offset: usize,
    pub(crate) grid: PatchGrid,
    pub(crate) digest: [u8; 16],
}

impl Picture {
    pub(crate) fn place(&self) -> Place {
        Place {
            offset: self.offset,
            grid: self.grid,
            digest: self.digest,
        }
    }

    /// The prompt's tokens that it stands for.
    fn span(&self) -> Range<usize> {
        self.offset..self.offset + self.grid.tokens() as usize
    }
}

/// The pictures of the prompt that a sequence reads.
#[derive(Default)]
pub(crate) struct Pictures<'a> {
    pub(crate) encoder: Option<&'a dyn Encoder>,
    /// Those with tokens to come, in their order.
    unread: VecDeque<Picture>,
    /// The rows of the first of them, once a step has taken some.
    encoded: Option<Buffer>,
}

impl Pictures<'_> {
    /// Refuses `pictures` that a prompt of `tokens` tokens cannot have.
    pub(crate) fn check(&self, pictures: &[Picture], tokens: usize) -> Result<()> {
        if !pictures.is_empty() && self.encoder.is_none() {
            let what = "a picture without a vision tower".into();
            return Err(ModelError::Unsupported(what));
        }
        let mut free = 0;
        for span in pictures.iter().map(Picture::span) {
            if span.start < free || span.end > tokens {
                let what = format!("a picture for the tokens {span:?} of {free}..{tokens}");
                return Err(ModelError::Unsupported(what));
            }
            free = span.end;
        }
        Ok(())
    }

    /// Takes the `pictures` of another prompt, of which `read` tokens need not
    /// be read.
    pub(crate) fn begin(&mut self, pictures: Vec<Picture>, read: usize) {
        self.encoded = None;
        self.unread = pictures.into();
        self.unread.retain(|picture| picture.span().end > read);
    }

    /// Whether no token to come is a picture's.
    pub(crate) fn are_read(&self) -> bool {
        self.unread.is_empty()
    }

    /// The rows for the tokens `step` of the prompt, which follow those of the
    /// call before: `None` if it is `cancelled` before a picture is encoded or
    /// while it is, which may take the GPU half a minute.
    pub(crate) fn rows(
        &mut self,
        device: &Device,
        step: Range<usize>,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Option<Vec<PictureRows>>> {
        let mut found = Vec::new();
        while let (Some(picture), Some(encoder)) = (self.unread.front(), self.encoder) {
            let span = picture.span();
            if span.start >= step.end {
                break;
            }
            let rows = match self.encoded.take() {
                Some(rows) => rows,
                None if cancelled() => return Ok(None),
                None => {
                    let rows = encoder.encode(device, picture)?;
                    if cancelled() {
                        return Ok(None);
                    }
                    rows
                }
            };
            let part = span.start.max(step.start)..span.end.min(step.end);
            let bytes = rows.len() / span.len();
            found.push(PictureRows {
                first: (part.start - step.start) as u32,
                count: part.len() as u32,
                rows: rows.view((part.start - span.start) * bytes, part.len() * bytes)?,
            });
            if span.end > step.end {
                self.encoded = Some(rows);
                break;
            }
            self.unread.pop_front();
        }
        Ok(Some(found))
    }
}

// Buffers need an Apple-silicon Mac.
#[cfg(all(test, target_os = "macos", target_arch = "aarch64"))]
mod tests {
    use std::cell::RefCell;

    use super::*;

    /// Leaves a row of one value for each token, of the digest's first byte
    /// and the token, and says what it encoded.
    #[derive(Default)]
    struct Numbering {
        encoded: RefCell<Vec<u8>>,
    }

    impl Encoder for Numbering {
        fn encode(&self, device: &Device, picture: &Picture) -> Result<Buffer> {
            let name = picture.digest[0];
            self.encoded.borrow_mut().push(name);
            let rows = (0..picture.grid.tokens() as u16).map(|row| u16::from(name) * 100 + row);
            Ok(device.buffer_with(&rows.collect::<Vec<_>>())?)
        }
    }

    /// The picture `name` of eight tokens at `offset`.
    fn picture(offset: usize, name: u8) -> Picture {
        Picture {
            offset,
            grid: PatchGrid::new(4, 8).unwrap(),
            digest: [name; 16],
            pixels: Vec::new(),
        }
    }

    fn pictures(encoder: &Numbering) -> Pictures<'_> {
        Pictures {
            encoder: Some(encoder),
            ..Pictures::default()
        }
    }

    /// Each part's first row in the step, and its rows.
    fn parts(pictures: &mut Pictures<'_>, step: Range<usize>) -> Vec<(u32, Vec<u16>)> {
        let device = Device::new().unwrap();
        let rows = pictures.rows(&device, step, &|| false).unwrap().unwrap();
        let part = |part: &PictureRows| (part.first, part.rows.read().unwrap());
        let parts: Vec<(u32, Vec<u16>)> = rows.iter().map(part).collect();
        for (part, (_, values)) in rows.iter().zip(&parts) {
            assert_eq!(part.count as usize, values.len());
        }
        parts
    }

    #[test]
    fn each_step_takes_the_rows_of_its_tokens() {
        let encoder = Numbering::default();
        let mut pictures = pictures(&encoder);
        pictures.begin(vec![picture(2, 1), picture(10, 2), picture(20, 3)], 0);
        assert_eq!(parts(&mut pictures, 0..2), []);
        assert_eq!(parts(&mut pictures, 2..5), [(0, vec![100, 101, 102])]);
        assert_eq!(parts(&mut pictures, 5..7), [(0, vec![103, 104])]);
        // The end of one picture and the start of the next.
        let both = [(0, vec![105, 106, 107]), (3, vec![200, 201])];
        assert_eq!(parts(&mut pictures, 7..12), both);
        assert!(!pictures.are_read());
        let whole = (300..308).collect();
        let rest = [(0, (202..208).collect()), (8, whole)];
        assert_eq!(parts(&mut pictures, 12..40), rest);
        assert!(pictures.are_read() && pictures.encoded.is_none());
        assert_eq!(*encoder.encoded.borrow(), [1, 2, 3]);
    }

    #[test]
    fn what_is_held_is_not_encoded() {
        let encoder = Numbering::default();
        let mut pictures = pictures(&encoder);
        pictures.begin(vec![picture(2, 1), picture(10, 2)], 10);
        assert_eq!(parts(&mut pictures, 10..30), [(0, (200..208).collect())]);
        // One that is held in part is, for the rest of it.
        pictures.begin(vec![picture(2, 1), picture(10, 2)], 16);
        assert_eq!(parts(&mut pictures, 16..30), [(0, vec![206, 207])]);
        pictures.begin(vec![picture(2, 1), picture(10, 2)], 18);
        assert!(pictures.are_read());
        assert_eq!(*encoder.encoded.borrow(), [2, 2]);
    }

    #[test]
    fn nothing_is_encoded_for_a_client_that_left() {
        let device = Device::new().unwrap();
        let encoder = Numbering::default();
        let mut pictures = pictures(&encoder);
        pictures.begin(vec![picture(2, 1), picture(10, 2)], 0);
        // It leaves while the first is encoded.
        let gone = || !encoder.encoded.borrow().is_empty();
        assert!(pictures.rows(&device, 0..20, &gone).unwrap().is_none());
        assert_eq!(*encoder.encoded.borrow(), [1]);
        // Nor is the step begun that a last picture was encoded for.
        pictures.begin(vec![picture(2, 1)], 0);
        encoder.encoded.borrow_mut().clear();
        assert!(pictures.rows(&device, 0..4, &gone).unwrap().is_none());
        // A step without a new picture is not given up here.
        pictures.begin(vec![picture(2, 1)], 0);
        assert_eq!(parts(&mut pictures, 0..4), [(2, vec![100, 101])]);
        assert!(pictures.rows(&device, 4..20, &gone).unwrap().is_some());
        // Another prompt has nothing of the one before.
        pictures.begin(Vec::new(), 0);
        assert!(pictures.are_read());
    }

    #[test]
    fn pictures_out_of_place_are_refused() {
        let encoder = Numbering::default();
        let pictures = pictures(&encoder);
        let refused = |given: &[Picture]| pictures.check(given, 20).is_err();
        assert!(!refused(&[picture(0, 1), picture(8, 2)]));
        assert!(!refused(&[picture(12, 1)]));
        assert!(refused(&[picture(13, 1)]));
        assert!(refused(&[picture(0, 1), picture(7, 2)]));
        assert!(refused(&[picture(8, 1), picture(0, 2)]));
        assert!(Pictures::default().check(&[], 20).is_ok());
        assert!(Pictures::default().check(&[picture(0, 1)], 20).is_err());
    }
}
