//! Every case of the image oracle against this crate (`dump_vision.py pixels`
//! writes it). Run with `-- --ignored`; needs no environment variable.

use std::path::{Path, PathBuf};

use serde_json::Value;
use splash_image::{Budget, Processor, decode_data_url, prepare};

/// A family's processor and the folder of its references.
struct Family {
    processor: Processor,
    folder: &'static str,
    /// How far a value may be from the reference's, on the scale of a byte:
    /// none for pixels in bytes, which are equal.
    fp32: Option<f32>,
}

impl Family {
    fn oracle(&self) -> PathBuf {
        let oracle = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/oracle");
        oracle.join(self.folder).join("vision")
    }

    /// The payload of a case: a file, or a URL that is refused.
    fn payload(&self, case: &Value) -> Result<Vec<u8>, splash_image::ImageError> {
        if let Some(file) = case["file"].as_str() {
            return Ok(std::fs::read(self.oracle().join(file)).expect(file));
        }
        let base64 = "data:image/png;base64,";
        let url = if let Some(url) = case["url"].as_str() {
            url.to_owned()
        } else if let Some(zeros) = case["zeros"].as_u64() {
            // Zero bytes are "A"s, padded as their number asks.
            let zeros = zeros as usize;
            let padding = (3 - zeros % 3) % 3;
            format!(
                "{base64}{}{}",
                "A".repeat(zeros.div_ceil(3) * 4 - padding),
                "=".repeat(padding)
            )
        } else {
            format!(
                "{base64}{}",
                "A".repeat(case["letters"].as_u64().unwrap() as usize)
            )
        };
        decode_data_url(&url)
    }

    /// How this crate's answer to a case differs from upstream's.
    fn difference(&self, case: &Value) -> Option<String> {
        let found = self
            .payload(case)
            .and_then(|bytes| prepare(&bytes, self.processor, Budget::default()));
        match (found, case["error"].as_str()) {
            (Err(found), Some(expected)) => {
                (found.to_string() != expected).then(|| format!("says {found}, not {expected}"))
            }
            (Err(found), None) => Some(format!("refused: {found}")),
            (Ok(_), Some(expected)) => Some(format!("accepted, upstream says {expected}")),
            (Ok(found), None) => {
                let grid = [found.grid.height, found.grid.width];
                let expected: Vec<u64> = case["grid"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_u64().unwrap())
                    .collect();
                if grid.map(u64::from).as_slice() != expected {
                    return Some(format!("grid {grid:?}, not {expected:?}"));
                }
                assert_eq!(
                    u64::from(found.grid.tokens()),
                    case["tokens"].as_u64().unwrap()
                );
                let pixels =
                    std::fs::read(self.oracle().join(case["pixels"].as_str().unwrap())).unwrap();
                if let Some(most) = self.fp32 {
                    let worst = furthest(&found.pixels, &pixels);
                    return (worst > most).then(|| format!("a value is {worst} off"));
                }
                if found.pixels != pixels {
                    let differing = found.pixels.iter().zip(&pixels).filter(|(a, b)| a != b);
                    let worst = differing.clone().map(|(a, b)| a.abs_diff(*b)).max();
                    return Some(format!(
                        "{} of {} bytes differ, by at most {worst:?}",
                        differing.count(),
                        pixels.len()
                    ));
                }
                let digest: String = found.digest.iter().map(|b| format!("{b:02x}")).collect();
                (digest != case["digest"]).then(|| format!("digest {digest}"))
            }
        }
    }

    fn compare(&self, group: &str) {
        let cases = std::fs::read(self.oracle().join("cases.json")).expect("the oracle");
        let cases: Value = serde_json::from_slice(&cases).expect("cases");
        let cases = cases[group].as_array().unwrap();
        let differences: Vec<String> = cases
            .iter()
            .filter_map(|case| {
                let name = case["name"].as_str().unwrap();
                self.difference(case).map(|why| format!("{name}: {why}"))
            })
            .collect();
        println!(
            "{group}: {} cases, {} differ",
            cases.len(),
            differences.len()
        );
        assert!(differences.is_empty(), "{}", differences.join("\n"));
    }
}

/// The largest difference between two lists of little-endian fp32 values.
fn furthest(found: &[u8], expected: &[u8]) -> f32 {
    assert_eq!(found.len(), expected.len());
    let value = |bytes: &[u8]| f32::from_le_bytes(bytes.try_into().unwrap());
    let pairs = found
        .as_chunks::<4>()
        .0
        .iter()
        .zip(expected.as_chunks::<4>().0);
    pairs
        .map(|(a, b)| (value(a) - value(b)).abs())
        .fold(0.0, |worst, off| {
            if off.is_nan() {
                f32::INFINITY
            } else {
                off.max(worst)
            }
        })
}

const GLIMMER: Family = Family {
    processor: Processor::Glimmer,
    folder: "glimmer",
    fp32: None,
};
const QWEN4: Family = Family {
    processor: Processor::Qwen4,
    folder: "qwen4",
    fp32: None,
};
const NEMOCHONK: Family = Family {
    processor: Processor::NemoChonk,
    folder: "nemo",
    fp32: Some(1e-3),
};

#[test]
#[ignore = "needs testdata/oracle/glimmer/vision"]
fn pictures_are_byte_equal() {
    GLIMMER.compare("pictures");
}

#[test]
#[ignore = "needs testdata/oracle/glimmer/vision"]
fn random_jpegs_are_byte_equal() {
    GLIMMER.compare("sweep");
}

#[test]
#[ignore = "needs testdata/oracle/glimmer/vision"]
fn refused_files_say_what_upstream_says() {
    GLIMMER.compare("refused");
}

#[test]
#[ignore = "needs testdata/oracle/qwen4/vision"]
fn qwens_pictures_are_byte_equal_and_its_refusals_the_same() {
    for group in ["pictures", "sweep", "refused"] {
        QWEN4.compare(group);
    }
}

#[test]
#[ignore = "needs testdata/oracle/nemo/vision"]
fn nemochonks_pictures_are_the_references_and_its_refusals_the_same() {
    for group in ["pictures", "sweep", "refused"] {
        NEMOCHONK.compare(group);
    }
}
