//! ImageIO, which decodes the files this crate rebuilds: the samples of the
//! first image as it holds them, turned to RGB as Pillow 13.0.0 converts its
//! own modes. No colour profile is applied, and what is transparent is laid on
//! white only when asked.

use std::ffi::c_void;
use std::ptr::NonNull;

use crate::picture::{Rgb, over_white};

type Ref = *const c_void;

#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    fn CFRelease(object: Ref);
    fn CFDataCreate(allocator: Ref, bytes: *const u8, length: isize) -> Ref;
    fn CFDataGetBytePtr(data: Ref) -> *const u8;
    fn CFDataGetLength(data: Ref) -> isize;
}

#[link(name = "ImageIO", kind = "framework")]
unsafe extern "C" {
    fn CGImageSourceCreateWithData(data: Ref, options: Ref) -> Ref;
    fn CGImageSourceCreateImageAtIndex(source: Ref, index: usize, options: Ref) -> Ref;
}

#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {
    fn CGImageGetWidth(image: Ref) -> usize;
    fn CGImageGetHeight(image: Ref) -> usize;
    fn CGImageGetBitsPerComponent(image: Ref) -> usize;
    fn CGImageGetBitsPerPixel(image: Ref) -> usize;
    fn CGImageGetBytesPerRow(image: Ref) -> usize;
    fn CGImageGetBitmapInfo(image: Ref) -> u32;
    fn CGImageGetColorSpace(image: Ref) -> Ref;
    fn CGImageGetDataProvider(image: Ref) -> Ref;
    fn CGDataProviderCopyData(provider: Ref) -> Ref;
    fn CGColorSpaceGetModel(space: Ref) -> i32;
    fn CGColorSpaceGetBaseColorSpace(space: Ref) -> Ref;
    fn CGColorSpaceGetColorTableCount(space: Ref) -> usize;
    fn CGColorSpaceGetColorTable(space: Ref, table: *mut u8);
}

const MODEL_GREY: i32 = 0;
const MODEL_RGB: i32 = 1;
const MODEL_INDEXED: i32 = 5;

/// A Core Foundation object this code owns, released when dropped.
struct Owned(NonNull<c_void>);

impl Owned {
    /// Takes the reference a `Create` or `Copy` function returned.
    fn new(object: Ref) -> Option<Self> {
        NonNull::new(object.cast_mut()).map(Self)
    }

    fn get(&self) -> Ref {
        self.0.as_ptr()
    }
}

impl Drop for Owned {
    fn drop(&mut self) {
        // SAFETY: the object holds the one reference `new` was given.
        unsafe { CFRelease(self.get()) };
    }
}

/// How much of each pixel shows; the rest is white.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Opacity {
    /// All of it, whatever alpha the file stores.
    Full,
    /// What its alpha sample says, if it has one.
    Stored,
    /// Nothing of the pixels of this colour, all of the others.
    Keyed([u8; 3]),
}

/// How the samples of an image lie in its bytes.
struct Layout {
    width: usize,
    height: usize,
    bits: usize,
    per_pixel: usize,
    per_row: usize,
    /// The bytes of each 16-bit sample are little-endian.
    little_endian: bool,
    /// An alpha or a filler sample stands before the colour.
    alpha_first: bool,
    /// The sample that is not colour is an alpha, not multiplied into it.
    straight_alpha: bool,
    colours: Colours,
}

enum Colours {
    Grey { alpha: bool },
    Rgb,
    Indexed(Vec<u8>),
}

impl Layout {
    /// The layout of `image`, or `None` for one this code does not read.
    fn of(image: Ref) -> Option<Self> {
        // SAFETY: `image` is a live image; the getters only read it, and the
        // colour space they return is borrowed from it.
        let (width, height, bits, per_pixel, per_row, info, space) = unsafe {
            (
                CGImageGetWidth(image),
                CGImageGetHeight(image),
                CGImageGetBitsPerComponent(image),
                CGImageGetBitsPerPixel(image),
                CGImageGetBytesPerRow(image),
                CGImageGetBitmapInfo(image),
                CGImageGetColorSpace(image),
            )
        };
        if space.is_null() || !matches!(bits, 1 | 2 | 4 | 8 | 16) {
            return None;
        }
        // The alpha kind, the float flag and the byte order of the bitmap info.
        let (alpha, float, order) = (info & 0x1f, info & 0xf00, info & 0x7000);
        let little_endian = match order {
            0 | 0x3000 | 0x4000 => false,
            0x1000 => true,
            _ => return None,
        };
        // SAFETY: `space` is the live image's colour space.
        let colours = match unsafe { CGColorSpaceGetModel(space) } {
            MODEL_GREY => Colours::Grey {
                alpha: per_pixel > bits,
            },
            MODEL_RGB => Colours::Rgb,
            MODEL_INDEXED => Colours::Indexed(colour_table(space)?),
            _ => return None,
        };
        let channels = match colours {
            Colours::Rgb => 3,
            _ => 1,
        };
        let layout = Self {
            width,
            height,
            bits,
            per_pixel,
            per_row,
            little_endian,
            alpha_first: matches!(alpha, 2 | 4 | 6),
            straight_alpha: matches!(alpha, 3 | 4),
            colours,
        };
        let samples = per_pixel / bits;
        (float == 0 && per_pixel % bits == 0 && samples >= channels && samples <= 4)
            .then_some(layout)
    }

    /// The bytes the layout reads, or `None` if it does not fit in a `usize`.
    fn length(&self) -> Option<usize> {
        let row = self.width.checked_mul(self.per_pixel)?.div_ceil(8);
        let before = self.height.checked_sub(1)?.checked_mul(self.per_row)?;
        (row <= self.per_row).then(|| before.checked_add(row))?
    }

    /// The sample at `bit` of `row`.
    fn sample(&self, row: &[u8], bit: usize) -> u16 {
        match self.bits {
            16 => {
                let bytes = [row[bit / 8], row[bit / 8 + 1]];
                if self.little_endian {
                    u16::from_le_bytes(bytes)
                } else {
                    u16::from_be_bytes(bytes)
                }
            }
            8 => u16::from(row[bit / 8]),
            bits => u16::from(row[bit / 8] >> (8 - bits - bit % 8)) & ((1 << bits) - 1),
        }
    }

    /// One 8-bit channel of a sample of `self.bits` bits.
    fn channel(&self, value: u16, clipped: bool) -> u8 {
        match self.bits {
            16 if clipped => value.min(255) as u8,
            16 => (value >> 8) as u8,
            8 => value as u8,
            bits => (value * (255 / ((1 << bits) - 1))) as u8,
        }
    }

    fn pixel(&self, row: &[u8], x: usize) -> [u8; 3] {
        let start = x * self.per_pixel;
        let samples = self.per_pixel / self.bits;
        match &self.colours {
            Colours::Indexed(table) => {
                let at = usize::from(self.sample(row, start)) * 3;
                table.get(at..at + 3).map_or([0; 3], |c| [c[0], c[1], c[2]])
            }
            Colours::Grey { alpha } => {
                let skip = usize::from(self.alpha_first && samples > 1);
                let value = self.sample(row, start + skip * self.bits);
                // Pillow clips 16-bit grey that has no alpha, and takes the
                // high byte of all other 16-bit samples.
                [self.channel(value, !alpha); 3]
            }
            Colours::Rgb => {
                let skip = usize::from(self.alpha_first && samples > 3);
                std::array::from_fn(|c| {
                    let value = self.sample(row, start + (skip + c) * self.bits);
                    self.channel(value, false)
                })
            }
        }
    }

    /// The pixel at `x` of `row`, what `opacity` hides of it white.
    fn shown(&self, row: &[u8], x: usize, opacity: Opacity) -> [u8; 3] {
        let colour = self.pixel(row, x);
        let alpha = match opacity {
            Opacity::Full => return colour,
            Opacity::Stored if !self.straight_alpha => return colour,
            Opacity::Stored => {
                let samples = self.per_pixel / self.bits;
                let at = if self.alpha_first { 0 } else { samples - 1 };
                self.channel(self.sample(row, x * self.per_pixel + at * self.bits), false)
            }
            Opacity::Keyed(key) => u8::from(colour != key) * 255,
        };
        over_white(colour, alpha)
    }
}

/// The RGB colours of an indexed space.
fn colour_table(space: Ref) -> Option<Vec<u8>> {
    // SAFETY: `space` is a live indexed colour space, whose table of `count`
    // entries of as many bytes as its base has components fills the buffer.
    unsafe {
        let base = CGColorSpaceGetBaseColorSpace(space);
        if base.is_null() || CGColorSpaceGetModel(base) != MODEL_RGB {
            return None;
        }
        let count = CGColorSpaceGetColorTableCount(space);
        if count > 256 {
            return None;
        }
        let mut table = vec![0; count * 3];
        CGColorSpaceGetColorTable(space, table.as_mut_ptr());
        Some(table)
    }
}

/// The first image of `file` in RGB, if ImageIO reads it at `width` by `height`.
pub(crate) fn decode(file: &[u8], width: usize, height: usize, opacity: Opacity) -> Option<Rgb> {
    // SAFETY: the data copies the bytes of a live slice of that length; the
    // source and the image are made from live objects and take no options.
    let (image, _source, _data) = unsafe {
        let length = isize::try_from(file.len()).ok()?;
        let data = Owned::new(CFDataCreate(std::ptr::null(), file.as_ptr(), length))?;
        let source = Owned::new(CGImageSourceCreateWithData(data.get(), std::ptr::null()))?;
        let image = CGImageSourceCreateImageAtIndex(source.get(), 0, std::ptr::null());
        (Owned::new(image)?, source, data)
    };
    let layout = Layout::of(image.get())?;
    if (layout.width, layout.height) != (width, height) {
        return None;
    }
    // SAFETY: the provider is borrowed from the live image; its copy is owned.
    let samples =
        Owned::new(unsafe { CGDataProviderCopyData(CGImageGetDataProvider(image.get())) })?;
    // SAFETY: a CFData holds `length` bytes at its pointer while it lives.
    let bytes = unsafe {
        let pointer = CFDataGetBytePtr(samples.get());
        let length = usize::try_from(CFDataGetLength(samples.get())).ok()?;
        if pointer.is_null() {
            return None;
        }
        std::slice::from_raw_parts(pointer, length)
    };
    if bytes.len() < layout.length()? {
        return None;
    }
    let mut data = Vec::with_capacity(width.checked_mul(height)?.checked_mul(3)?);
    for row in bytes.chunks(layout.per_row).take(height) {
        for x in 0..width {
            data.extend(layout.shown(row, x, opacity));
        }
    }
    Some(Rgb {
        width,
        height,
        data,
    })
}
