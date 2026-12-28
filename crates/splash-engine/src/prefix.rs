//! What a sequence can take up again for a prompt that begins as the one
//! before: the tokens it has read and copies of its states on the way.

/// Tokens between two copies on the way through a prompt, which costs Qwen4
/// each about 15 ms: rereading so many takes it about 12 s.
const APART: usize = 8192;

/// The prompt a sequence has read, with copies `C` of its states.
pub(crate) struct Prefix<C> {
    read: Vec<u32>,
    /// By how many tokens of `read` they hold, all different.
    copies: Vec<(usize, C)>,
    /// How many are kept.
    most: usize,
}

impl<C> Prefix<C> {
    /// With `most` copies at most, one at least.
    pub(crate) fn new(most: usize) -> Self {
        Self {
            read: Vec::new(),
            copies: Vec::new(),
            most,
        }
    }

    /// Takes in more of the prompt.
    pub(crate) fn read(&mut self, tokens: &[u32]) {
        self.read.extend_from_slice(tokens);
    }

    /// Whether a prompt with more to come wants a copy here.
    pub(crate) fn is_copy_due(&self) -> bool {
        let last = self.copies.last().map_or(0, |(tokens, _)| *tokens);
        self.read.len() >= last + APART
    }

    /// Drops a copy if [`Self::keep`] would be one too many: before the new one
    /// is made, whose memory then is that of the old.
    pub(crate) fn make_room(&mut self) {
        if self.copies.len() >= self.most {
            self.copies.remove(self.least_missed());
        }
    }

    /// Keeps a copy of the states after all that was read, for which there is
    /// room.
    pub(crate) fn keep(&mut self, copy: C) {
        self.copies.push((self.read.len(), copy));
    }

    /// The copy without which the least is read again, if there is one of all
    /// that was read.
    fn least_missed(&self) -> usize {
        let tokens = |index: usize| self.copies.get(index).map_or(self.read.len(), |c| c.0);
        let gap = |&index: &usize| {
            let before = index.checked_sub(1).map_or(0, tokens);
            tokens(index + 1) - before
        };
        (0..self.copies.len()).min_by_key(gap).unwrap_or(0)
    }

    /// Goes back to the last copy that `prompt` begins with, if there is one,
    /// and forgets what came after it: how many tokens it holds, and the copy.
    /// At least one token of `prompt` stays to be read.
    pub(crate) fn resume(&mut self, prompt: &[u32]) -> Option<(usize, &C)> {
        let same = self.read.iter().zip(prompt);
        let shared = same.take_while(|(one, other)| one == other).count();
        let most = shared.min(prompt.len().saturating_sub(1));
        self.copies.retain(|(tokens, _)| *tokens <= most);
        let last = self.copies.last();
        self.read.truncate(last.map_or(0, |(tokens, _)| *tokens));
        last.map(|(tokens, copy)| (*tokens, copy))
    }

    pub(crate) fn forget(&mut self) {
        *self = Self::new(self.most);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MOST: usize = 8;

    /// A prefix with a copy after each of `reads` more tokens, all of them 1,
    /// that says how many it holds.
    fn after(reads: &[usize]) -> Prefix<usize> {
        let mut prefix = Prefix::new(MOST);
        for &tokens in reads {
            prefix.read(&vec![1; tokens]);
            prefix.keep(prefix.read.len());
        }
        prefix
    }

    fn kept(prefix: &Prefix<usize>) -> Vec<usize> {
        prefix.copies.iter().map(|&(_, copy)| copy).collect()
    }

    #[test]
    fn a_longer_prompt_goes_on_from_the_last_copy() {
        let mut prefix = after(&[3, 4]);
        assert_eq!(prefix.resume(&[1; 9]), Some((7, &7)));
        prefix.read(&[1; 2]);
        prefix.keep(9);
        assert_eq!(kept(&prefix), [3, 7, 9]);
    }

    #[test]
    fn another_prompt_goes_on_from_before_the_difference() {
        let mut prefix = after(&[3, 4, 5]);
        let mut prompt = [1; 20];
        prompt[6] = 2;
        assert_eq!(prefix.resume(&prompt), Some((3, &3)));
        // What came after is gone, also for the prompt from before.
        prefix.read(&prompt[3..]);
        assert_eq!(prefix.resume(&[1; 20]), Some((3, &3)));
        assert_eq!(prefix.resume(&[2, 1, 1, 1]), None);
        assert!(prefix.read.is_empty());
        assert_eq!(prefix.resume(&[1; 20]), None);
    }

    #[test]
    fn a_token_is_left_to_read() {
        assert_eq!(after(&[3, 4]).resume(&[1; 7]), Some((3, &3)));
        assert_eq!(after(&[3, 4]).resume(&[1; 3]), None);
        assert_eq!(after(&[3, 4]).resume(&[]), None);
    }

    #[test]
    fn tokens_read_after_the_last_copy_are_no_part_of_it() {
        let mut prefix = after(&[3]);
        prefix.read(&[1; 4]);
        assert_eq!(prefix.resume(&[1; 9]), Some((3, &3)));
        assert_eq!(prefix.read.len(), 3);
    }

    #[test]
    fn copies_on_the_way_are_far_apart() {
        let mut prefix = after(&[]);
        prefix.read(&vec![1; APART - 1]);
        assert!(!prefix.is_copy_due());
        prefix.read(&[1]);
        assert!(prefix.is_copy_due());
        prefix.keep(0);
        assert!(!prefix.is_copy_due());
        prefix.read(&vec![1; APART]);
        assert!(prefix.is_copy_due());
    }

    #[test]
    fn of_too_many_copies_the_least_missed_goes() {
        let mut prefix = after(&[10; MOST]);
        prefix.make_room();
        assert_eq!(kept(&prefix), [10, 20, 30, 40, 50, 60, 70]);
        prefix.keep(82);
        // As near as the next is to the last, that one goes again.
        prefix.read(&[1; 1]);
        prefix.make_room();
        prefix.keep(83);
        assert_eq!(kept(&prefix), [10, 20, 30, 40, 50, 60, 70, 83]);
        // Without need of room none goes.
        let mut prefix = after(&[10; MOST - 1]);
        prefix.make_room();
        assert_eq!(kept(&prefix), [10, 20, 30, 40, 50, 60, 70]);
    }

    #[test]
    fn nothing_is_left_of_what_is_forgotten() {
        let mut prefix = after(&[3, 4]);
        prefix.forget();
        assert_eq!(prefix.resume(&[1; 9]), None);
    }
}
