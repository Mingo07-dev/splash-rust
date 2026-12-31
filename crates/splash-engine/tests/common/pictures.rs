//! The oracle's pictures, and what splash-m1 answered about them.

use std::cell::Cell;

use serde_json::Value;
use splash_engine::picture::{Encoder, Picture};
use splash_gguf::GgufFile;
use splash_metal::{Buffer, Device};
use splash_model::Result;
use splash_model::vision::{PatchGrid, VisionTower};

use super::{folder, ids};

/// A prompt with pictures, and splash-m1's greedy answer.
pub struct Case {
    pub name: String,
    pub prompt: Vec<u32>,
    pub pictures: Vec<Picture>,
    /// Without the token that ends it.
    pub answer: Vec<u32>,
}

/// What splash-m1 writes in `tool_picture` before the text its server shows: a
/// message to itself, between the headers of the two. The message is splash-m1's
/// own, not ours: its server leaves it out of the oracle's answer, but gives it
/// as `reasoning_content` for the same prompt asked with a `reasoning_effort` of
/// "low", whose answer has the same text and as many tokens.
const HIDDEN: [&[u32]; 3] = [
    &[328, 19_669, 200_023],
    &[
        33_455, 13_491, 24, 10_676, 1780, 23_374, 436, 536, 26, 8198, 5689, 4242, 11_338, 2799,
        3632, 24, 10_950, 5357, 11_659, 2433, 24, 10_394, 10_757, 8941, 1574, 180_574, 3168, 1750,
        1574,
    ],
    &[200_007, 200_022, 140_680, 328, 76_976, 200_023],
];

/// The pictures that `scripts/oracle/dump_vision.py` left.
pub struct Oracle {
    pictures: Value,
    prompts: Value,
    answers: Value,
}

impl Oracle {
    pub fn read() -> Self {
        let read = |name: &str| {
            let text = std::fs::read_to_string(format!("{}/glimmer/vision/{name}.json", folder()));
            serde_json::from_str(&text.expect("a file of dump_vision.py")).unwrap()
        };
        Self {
            pictures: read("cases"),
            prompts: read("prompts"),
            answers: read("answers"),
        }
    }

    pub fn cases(&self) -> Vec<Case> {
        let prompts = self.prompts.as_array().unwrap();
        let name = |prompt: &Value| prompt["name"].as_str().unwrap().to_owned();
        prompts.iter().map(|p| self.case(&name(p))).collect()
    }

    pub fn case(&self, name: &str) -> Case {
        let (prompt, answer) = (named(&self.prompts, name), named(&self.answers, name));
        let mut tokens = ids(&answer["tokens"]);
        if name == "tool_picture" {
            tokens = [&HIDDEN.concat()[..], &tokens].concat();
        }
        let all = answer["completion_tokens"].as_u64().unwrap() as usize;
        assert_eq!(tokens.len() + 1, all, "the tokens of {name}'s answer");
        let picture = |span: &Value| {
            let offset = span["offset"].as_u64().unwrap() as usize;
            self.picture(span["picture"].as_str().unwrap(), offset)
        };
        Case {
            name: name.to_owned(),
            prompt: ids(&prompt["ids"]),
            pictures: prompt["spans"]
                .as_array()
                .unwrap()
                .iter()
                .map(picture)
                .collect(),
            answer: tokens,
        }
    }

    /// The picture `name`, for the tokens from `offset` on.
    pub fn picture(&self, name: &str, offset: usize) -> Picture {
        let of = named(&self.pictures["pictures"], name);
        let [height, width] = serde_json::from_value(of["grid"].clone()).unwrap();
        let digest = u128::from_str_radix(of["digest"].as_str().unwrap(), 16).unwrap();
        let pixels = of["pixels"].as_str().unwrap();
        Picture {
            offset,
            grid: PatchGrid::new(height, width).unwrap(),
            digest: digest.to_be_bytes(),
            pixels: std::fs::read(format!("{}/glimmer/vision/{pixels}", folder())).unwrap(),
        }
    }
}

fn named<'a>(list: &'a Value, name: &str) -> &'a Value {
    let mut list = list.as_array().unwrap().iter();
    list.find(|value| value["name"] == name).expect(name)
}

/// The tower, which counts what it encodes.
pub struct Tower {
    tower: VisionTower,
    encoded: Cell<usize>,
}

impl Tower {
    pub fn load(device: &Device) -> Self {
        let path =
            std::env::var("SPLASH_RUST_GLIMMER_MMPROJ").expect("set SPLASH_RUST_GLIMMER_MMPROJ");
        let file = GgufFile::open(path).expect("the projector opens");
        Self {
            tower: VisionTower::load(device, &file).unwrap(),
            encoded: Cell::new(0),
        }
    }

    /// The pictures encoded since this was last asked.
    pub fn encoded(&self) -> usize {
        self.encoded.take()
    }

    /// Whether it has encoded any since then.
    pub fn has_encoded(&self) -> bool {
        self.encoded.get() > 0
    }
}

impl Encoder for Tower {
    fn encode(
        &self,
        device: &Device,
        picture: &Picture,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Option<Buffer>> {
        let rows = Encoder::encode(&self.tower, device, picture, cancelled)?;
        self.encoded
            .set(self.encoded.get() + usize::from(rows.is_some()));
        Ok(rows)
    }
}
