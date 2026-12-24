//! How a request's tokens are chosen, and the random numbers they are drawn
//! with.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! runtime/model/Model.hpp and runtime/model/Runtime.cpp (Apache-2.0; see
//! NOTICE). Changes: the ranges are those of its HTTP API.

/// The verify rows a lane has at most in a decode cycle.
pub const VERIFY_ROWS: usize = 16;
/// The children each of them tests at most.
pub(crate) const TREE_CHILDREN: usize = 4;
/// The uniforms of a lane's decode cycle, `SPLASH_SAMPLING_UNIFORMS`: one to
/// draw each verify row with, then one for each child it tests.
pub const UNIFORMS: usize = VERIFY_ROWS * (1 + TREE_CHILDREN);
/// Requests sample no colder than this.
const MIN_TEMPERATURE: f32 = 0.01;

/// How a token is chosen from its row of logits. The penalties come first,
/// then the temperature, `min_p`, `top_k` and `top_p`, each over what the one
/// before it left.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sampling {
    /// Divides the logits; 0 takes the likeliest token.
    pub temperature: f32,
    /// Keeps the fewest likeliest tokens whose share of the mass exceeds it.
    pub top_p: f32,
    /// Keeps as many of the likeliest tokens; 0 keeps all.
    pub top_k: u32,
    /// Drops the tokens less likely than this share of the likeliest one.
    pub min_p: f32,
    /// Divides the positive logits and multiplies the negative ones of the
    /// tokens in the prompt or the output.
    pub repetition: f32,
    /// Lowers the logits of the tokens in the output.
    pub presence: f32,
    /// Lowers them by this for each time they are in it.
    pub frequency: f32,
}

impl Sampling {
    /// The likeliest token, whatever came before.
    pub const GREEDY: Self = Self {
        temperature: 0.0,
        top_p: 1.0,
        top_k: 0,
        min_p: 0.0,
        repetition: 1.0,
        presence: 0.0,
        frequency: 0.0,
    };

    /// Whether tokens are drawn, and not the likeliest one taken.
    pub fn samples(&self) -> bool {
        self.temperature > 0.0 && self.min_p < 1.0 && self.top_k != 1
    }

    /// Whether earlier tokens change the logits.
    pub fn penalizes(&self) -> bool {
        self.repetition != 1.0 || self.presence != 0.0 || self.frequency != 0.0
    }

    /// The sampling a request gets that asks for this one, or the first field
    /// out of its range.
    pub fn requested(self) -> Result<Self, String> {
        let within = |name, value: f32, valid: bool, range| match valid {
            true => Ok(()),
            false => Err(format!("{name} {value} is not {range}")),
        };
        let penalty = |value: f32| (-2.0..=2.0).contains(&value);
        let Self {
            temperature, top_p, ..
        } = self;
        let warm = (0.0..=2.0).contains(&temperature);
        within("temperature", temperature, warm, "in [0, 2]")?;
        within("top_p", top_p, top_p > 0.0 && top_p <= 1.0, "in (0, 1]")?;
        let share = (0.0..=1.0).contains(&self.min_p);
        within("min_p", self.min_p, share, "in [0, 1]")?;
        let positive = self.repetition > 0.0 && self.repetition.is_finite();
        within("repetition_penalty", self.repetition, positive, "positive")?;
        let (presence, frequency) = (self.presence, self.frequency);
        within(
            "presence_penalty",
            presence,
            penalty(presence),
            "in [-2, 2]",
        )?;
        within(
            "frequency_penalty",
            frequency,
            penalty(frequency),
            "in [-2, 2]",
        )?;
        Ok(Self {
            temperature: match temperature {
                0.0 => 0.0,
                _ => temperature.max(MIN_TEMPERATURE),
            },
            ..self
        })
    }
}

/// What splitmix64 adds to its state for each number.
pub(crate) const SPLITMIX_STEP: u64 = 0x9E37_79B9_7F4A_7C15;

/// splitmix64's number of a state.
pub(crate) fn splitmix(mut state: u64) -> u64 {
    state = (state ^ (state >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    state = (state ^ (state >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    state ^ (state >> 31)
}

/// The random numbers of one request: splitmix64 of its seed and a counter,
/// which moves as upstream's does, so that a seed draws the same numbers.
#[derive(Clone, Debug)]
pub struct Random {
    seed: u64,
    counter: u64,
}

impl Random {
    pub fn new(seed: u64) -> Self {
        Self { seed, counter: 0 }
    }

    fn bits(&mut self) -> u64 {
        self.counter += 1;
        let step = self.counter.wrapping_mul(SPLITMIX_STEP);
        splitmix(self.seed.wrapping_add(step))
    }

    /// In [0, 1), of 24 bits.
    fn uniform(&mut self) -> f32 {
        (self.bits() >> 40) as f32 / (1 << 24) as f32
    }

    /// The uniforms of the token after a prompt, which takes only the first.
    pub fn first(&mut self) -> [f32; UNIFORMS] {
        let mut uniforms = [0.0; UNIFORMS];
        uniforms[0] = self.uniform();
        uniforms
    }

    /// The uniforms of the next decode cycle, and the noise its draft draws
    /// with.
    pub fn cycle(&mut self) -> ([f32; UNIFORMS], u64) {
        (std::array::from_fn(|_| self.uniform()), self.bits())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const WARM: Sampling = Sampling {
        temperature: 1.0,
        ..Sampling::GREEDY
    };

    #[test]
    fn the_bits_are_splitmix64s() {
        let mut random = Random::new(1_234_567);
        let bits: Vec<u64> = (0..5).map(|_| random.bits()).collect();
        let known = [
            6_457_827_717_110_365_317,
            3_203_168_211_198_807_973,
            9_817_491_932_198_370_423,
            4_593_380_528_125_082_431,
            16_408_922_859_458_223_821,
        ];
        assert_eq!(bits, known);
        // The seed and the counter's step wrap around.
        assert_ne!(Random::new(u64::MAX).bits(), Random::new(0).bits());
    }

    #[test]
    fn a_uniform_is_the_highest_24_bits() {
        let uniform = Random::new(0).uniform();
        assert_eq!(uniform, 0x00E2_20A8 as f32 / 16_777_216.0);
        let mut random = Random::new(7);
        assert!((0..10_000).all(|_| (0.0..1.0).contains(&random.uniform())));
    }

    /// One number for the token after the prompt, then 80 uniforms and the
    /// draft's noise a cycle.
    #[test]
    fn the_counter_moves_by_upstreams_cycles() {
        let mut numbers = Random::new(42);
        let mut plain = || numbers.uniform();
        let mut random = Random::new(42);
        let first = random.first();
        assert_eq!(first[0], plain());
        assert_eq!(first[1..], [0.0; UNIFORMS - 1]);
        for _ in 0..2 {
            let want: Vec<f32> = (0..81).map(|_| plain()).collect();
            let (uniforms, noise) = random.cycle();
            assert_eq!(uniforms, want[..80]);
            assert_eq!((noise >> 40) as f32 / (1 << 24) as f32, want[80]);
        }
        assert_eq!(random.counter, 1 + 2 * 81);
    }

    #[test]
    fn a_single_choice_is_greedy() {
        let greedy = |sampling: Sampling| !sampling.samples();
        assert!(greedy(Sampling::GREEDY) && !greedy(WARM));
        assert!(greedy(Sampling { top_k: 1, ..WARM }));
        assert!(greedy(Sampling { min_p: 1.0, ..WARM }));
        assert!(!WARM.penalizes());
        let presence = -0.5;
        assert!(Sampling { presence, ..WARM }.penalizes());
    }

    #[test]
    fn a_request_is_checked_field_by_field() {
        assert_eq!(WARM.requested(), Ok(WARM));
        assert_eq!(Sampling::GREEDY.requested(), Ok(Sampling::GREEDY));
        let temperature = |temperature| {
            Sampling {
                temperature,
                ..WARM
            }
            .requested()
        };
        assert_eq!(temperature(0.001).unwrap().temperature, 0.01);
        assert_eq!(
            temperature(2.5).unwrap_err(),
            "temperature 2.5 is not in [0, 2]"
        );
        assert!(temperature(f32::NAN).is_err() && temperature(-0.1).is_err());
        let error = |sampling: Sampling| sampling.requested().unwrap_err();
        let top_p = 0.0;
        assert_eq!(
            error(Sampling { top_p, ..WARM }),
            "top_p 0 is not in (0, 1]"
        );
        let min_p = 1.5;
        assert_eq!(
            error(Sampling { min_p, ..WARM }),
            "min_p 1.5 is not in [0, 1]"
        );
        let repetition = 0.0;
        let repeated = error(Sampling { repetition, ..WARM });
        assert_eq!(repeated, "repetition_penalty 0 is not positive");
        let presence = -3.0;
        let present = error(Sampling { presence, ..WARM });
        assert_eq!(present, "presence_penalty -3 is not in [-2, 2]");
        let frequency = f32::INFINITY;
        let frequent = error(Sampling { frequency, ..WARM });
        assert_eq!(frequent, "frequency_penalty inf is not in [-2, 2]");
    }
}
