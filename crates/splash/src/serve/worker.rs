//! The engine as the server sees it, and the thread behind it that answers one
//! job after another.

use std::fmt;
use std::mem;
use std::ops::ControlFlow;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender, SyncSender, TrySendError};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use splash_engine::decode::{Finish, generate};
use splash_server::{Engine, Event, FinishReason, Job, Picture, Sampling, SubmitError};

/// Jobs that may wait for their turn, as upstream's.
const MOST_WAITING: usize = 32;

/// What takes a job's tokens and chooses the next ones.
pub trait Decoder {
    type Error: fmt::Display;

    /// The tokens that end an answer.
    const STOP_TOKENS: &'static [u32];

    /// Has the next job begin with nothing of those before.
    fn forget(&mut self);

    /// Goes on from the job before, whatever became of it, as far as `prompt`
    /// begins as that one did, with the same `pictures`. Returns how many of its
    /// tokens that spares: the rest, one at least, is fed next.
    fn resume(
        &mut self,
        prompt: &[u32],
        pictures: Vec<Picture>,
        sampling: Sampling,
    ) -> Result<usize, Self::Error>;

    /// Appends `tokens` and returns those chosen after them: none if it was
    /// `cancelled` before it had any.
    fn feed(
        &mut self,
        tokens: &[u32],
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Vec<u32>, Self::Error>;
}

/// The server's end: queues jobs for the [`Inbox`].
pub struct Worker {
    context: u32,
    jobs: SyncSender<Queued>,
    status: Arc<Status>,
}

/// The working end, for the thread with the model.
pub struct Inbox {
    jobs: Receiver<Queued>,
    status: Arc<Status>,
}

struct Queued {
    job: Job,
    events: Sender<Event>,
}

#[derive(Default)]
struct Status {
    ready: AtomicBool,
    stopping: AtomicBool,
    busy: Mutex<bool>,
    /// Told when `busy` ends.
    idle: Condvar,
}

/// The two ends, for jobs of at most `context` tokens with their answer.
pub fn channel(context: u32) -> (Worker, Inbox) {
    let (sender, receiver) = mpsc::sync_channel(MOST_WAITING);
    let status = Arc::<Status>::default();
    let worker = Worker {
        context,
        jobs: sender,
        status: Arc::clone(&status),
    };
    let inbox = Inbox {
        jobs: receiver,
        status,
    };
    (worker, inbox)
}

impl Engine for Worker {
    fn is_ready(&self) -> bool {
        self.status.ready.load(Ordering::Acquire)
    }

    fn context_length(&self) -> u32 {
        self.context
    }

    fn submit(&self, job: Job) -> Result<Receiver<Event>, SubmitError> {
        if !self.is_ready() {
            return Err(SubmitError::Unavailable);
        }
        let (events, received) = mpsc::channel();
        match self.jobs.try_send(Queued { job, events }) {
            Ok(()) => Ok(received),
            Err(TrySendError::Full(_)) => Err(SubmitError::Full),
            Err(TrySendError::Disconnected(_)) => Err(SubmitError::Unavailable),
        }
    }
}

impl Worker {
    /// Gives every job up, and returns once the running one is over or
    /// `patience` is.
    pub fn stop(&self, patience: Duration) {
        self.status.stopping.store(true, Ordering::Relaxed);
        let busy = self.status.busy();
        // Over either way: the process ends next.
        let _ = self
            .status
            .idle
            .wait_timeout_while(busy, patience, |busy| *busy);
    }
}

impl Status {
    fn busy(&self) -> MutexGuard<'_, bool> {
        self.busy.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn set_busy(&self, busy: bool) {
        *self.busy() = busy;
        self.idle.notify_all();
    }
}

impl Inbox {
    /// Answers jobs with `decoder`, for as long as the other end is there.
    pub fn work(self, decoder: &mut impl Decoder) {
        self.status.ready.store(true, Ordering::Release);
        let mut salt = None;
        for Queued { job, events } in self.jobs {
            self.status.set_busy(true);
            if job.cache_salt != salt {
                decoder.forget();
                salt.clone_from(&job.cache_salt);
            }
            answer(decoder, job, &events, &self.status.stopping);
            self.status.set_busy(false);
        }
    }
}

/// Runs `job`, and holds the memory of its pictures until it is over. One that
/// is cancelled ends without an event: nobody waits for it.
fn answer(decoder: &mut impl Decoder, mut job: Job, events: &Sender<Event>, stopping: &AtomicBool) {
    let cancelled = || job.cancel.load(Ordering::Relaxed) || stopping.load(Ordering::Relaxed);
    if cancelled() {
        return;
    }
    let pictures = mem::take(&mut job.pictures);
    let end = match decode(decoder, &job, pictures, events, &cancelled) {
        Ok(Finish::Stop) => Event::Finished(FinishReason::Stop),
        Ok(Finish::Length) => Event::Finished(FinishReason::Length),
        Ok(Finish::Cancelled) => return,
        Err(error) => Event::Failed(error.to_string()),
    };
    // Without a listener there is nobody to tell.
    let _ = events.send(end);
}

fn decode<D: Decoder>(
    decoder: &mut D,
    job: &Job,
    pictures: Vec<Picture>,
    events: &Sender<Event>,
    cancelled: &dyn Fn() -> bool,
) -> Result<Finish, D::Error> {
    let cached = decoder.resume(&job.prompt, pictures, job.sampling)?;
    let started = Event::Started {
        cached_tokens: cached as u32,
    };
    if events.send(started).is_err() {
        return Ok(Finish::Cancelled);
    }
    let feed = |tokens: &[u32]| decoder.feed(tokens, cancelled);
    let emit = |token| {
        if cancelled() || events.send(Event::Tokens(vec![token])).is_err() {
            return ControlFlow::Break(());
        }
        ControlFlow::Continue(())
    };
    generate(
        &job.prompt[cached..],
        job.max_tokens as usize,
        D::STOP_TOKENS,
        feed,
        emit,
    )
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc::RecvTimeoutError;
    use std::thread;
    use std::time::Instant;

    use splash_image::{Grid, PreparedImage};

    use super::*;

    /// How long anything here may take before the test is lost.
    const PATIENCE: Duration = Duration::from_secs(10);

    type Step = Result<Vec<u32>, &'static str>;

    #[derive(Debug, PartialEq)]
    enum Call {
        Forget,
        /// With where the pictures are.
        Resume(Vec<u32>, Vec<usize>, Sampling),
        Feed(Vec<u32>),
    }

    const STOP_TOKENS: [u32; 2] = [98, 99];

    /// Chooses what the test says, and tells it what it is called with.
    struct Scripted {
        calls: Sender<Call>,
        steps: Receiver<Step>,
        /// Whether it looks at `cancelled`, as only a prompt does.
        heeds: bool,
        /// Tokens it has of every prompt.
        cached: usize,
    }

    impl Decoder for Scripted {
        type Error = &'static str;

        const STOP_TOKENS: &'static [u32] = &STOP_TOKENS;

        fn forget(&mut self) {
            let _ = self.calls.send(Call::Forget);
        }

        fn resume(
            &mut self,
            prompt: &[u32],
            pictures: Vec<Picture>,
            sampling: Sampling,
        ) -> Result<usize, Self::Error> {
            let places = pictures.iter().map(|picture| picture.offset).collect();
            let resumed = Call::Resume(prompt.to_vec(), places, sampling);
            let _ = self.calls.send(resumed);
            Ok(self.cached)
        }

        fn feed(&mut self, tokens: &[u32], cancelled: &dyn Fn() -> bool) -> Step {
            let _ = self.calls.send(Call::Feed(tokens.to_vec()));
            while !(self.heeds && cancelled()) {
                match self.steps.recv_timeout(Duration::from_millis(1)) {
                    Ok(step) => return step,
                    Err(RecvTimeoutError::Timeout) => {}
                    Err(RecvTimeoutError::Disconnected) => return Err("no more steps"),
                }
            }
            Ok(Vec::new())
        }
    }

    /// A worker whose thread runs a [`Scripted`] decoder.
    struct Bench {
        worker: Worker,
        calls: Receiver<Call>,
        steps: Sender<Step>,
    }

    impl Bench {
        fn new(heeds: bool) -> Self {
            Self::with_cached(heeds, 0)
        }

        fn with_cached(heeds: bool, cached: usize) -> Self {
            let (worker, inbox) = channel(100);
            let (calls, called) = mpsc::channel();
            let (steps, given) = mpsc::channel();
            let mut decoder = Scripted {
                calls,
                steps: given,
                heeds,
                cached,
            };
            thread::spawn(move || inbox.work(&mut decoder));
            let start = Instant::now();
            while !worker.is_ready() {
                assert!(start.elapsed() < PATIENCE, "never ready");
                thread::yield_now();
            }
            Self {
                worker,
                calls: called,
                steps,
            }
        }

        fn submit(&self, job: &Job) -> Receiver<Event> {
            self.worker.submit(job.clone()).expect("taken")
        }

        fn choose(&self, step: Step) {
            self.steps.send(step).expect("the thread is there");
        }

        fn call(&self) -> Call {
            self.calls.recv_timeout(PATIENCE).expect("a call")
        }

        /// Checks that `job` is what the decoder begins next.
        fn begins(&self, job: &Job) {
            self.resumes(job);
            assert_eq!(self.call(), Call::Feed(job.prompt.clone()));
        }

        fn resumes(&self, job: &Job) {
            let places = job.pictures.iter().map(|picture| picture.offset);
            let resumed = Call::Resume(job.prompt.clone(), places.collect(), job.sampling);
            assert_eq!(self.call(), resumed);
        }
    }

    /// A job told from others by its first token, which is its seed too.
    fn job(first: u32) -> Job {
        Job {
            prompt: vec![first, 2],
            pictures: Vec::new(),
            held: None,
            sampling: Sampling {
                temperature: 0.5,
                top_p: 0.9,
                top_k: 20,
                min_p: 0.1,
                repetition_penalty: 1.1,
                presence_penalty: 0.2,
                frequency_penalty: 0.3,
                seed: Some(first.into()),
            },
            max_tokens: 3,
            cache_salt: None,
            cancel: Arc::default(),
        }
    }

    /// The next event, or none if there will be no more.
    fn event(events: &Receiver<Event>) -> Option<Event> {
        match events.recv_timeout(PATIENCE) {
            Ok(event) => Some(event),
            Err(RecvTimeoutError::Disconnected) => None,
            Err(RecvTimeoutError::Timeout) => panic!("no event came"),
        }
    }

    fn all(events: &Receiver<Event>) -> Vec<Event> {
        std::iter::from_fn(|| event(events)).collect()
    }

    const STARTED: Event = Event::Started { cached_tokens: 0 };

    #[test]
    fn a_job_is_taken_only_once_there_is_a_model() {
        let (worker, _inbox) = channel(100);
        assert!(!worker.is_ready());
        assert_eq!(worker.context_length(), 100);
        assert_eq!(worker.submit(job(1)).unwrap_err(), SubmitError::Unavailable);
        assert!(Bench::new(true).worker.submit(job(1)).is_ok());
    }

    #[test]
    fn an_answer_comes_a_token_at_a_time() {
        let bench = Bench::new(true);
        let events = bench.submit(&job(1));
        bench.choose(Ok(vec![5]));
        bench.choose(Ok(vec![6, 7, 8]));
        let token = |id| Event::Tokens(vec![id]);
        let length = Event::Finished(FinishReason::Length);
        assert_eq!(
            all(&events),
            [STARTED, token(5), token(6), token(7), length]
        );
        bench.begins(&job(1));
        assert_eq!(bench.call(), Call::Feed(vec![5]));
    }

    #[test]
    fn only_what_the_decoder_lacks_is_fed() {
        let bench = Bench::with_cached(true, 1);
        let job = job(1);
        let events = bench.submit(&job);
        bench.choose(Ok(vec![STOP_TOKENS[0]]));
        assert_eq!(event(&events), Some(Event::Started { cached_tokens: 1 }));
        bench.resumes(&job);
        assert_eq!(bench.call(), Call::Feed(job.prompt[1..].to_vec()));
    }

    #[test]
    fn the_decoder_gets_the_pictures_of_a_job() {
        let bench = Bench::new(true);
        let image = PreparedImage {
            grid: Grid {
                height: 2,
                width: 2,
                breaks: false,
            },
            pixels: Vec::new(),
            digest: [0; 16],
        };
        let job = Job {
            pictures: vec![Picture { offset: 1, image }],
            ..job(1)
        };
        let events = bench.submit(&job);
        bench.begins(&job);
        bench.choose(Ok(vec![STOP_TOKENS[0]]));
        assert_eq!(all(&events).len(), 2);
    }

    #[test]
    fn a_prompt_goes_on_only_from_one_of_the_same_salt() {
        let bench = Bench::new(true);
        let salted = |salt: &str| Job {
            cache_salt: Some(salt.to_owned()),
            ..job(1)
        };
        let run = |job: &Job| {
            let events = bench.submit(job);
            bench.choose(Ok(vec![STOP_TOKENS[0]]));
            assert_eq!(all(&events).len(), 2);
        };
        for (job, forgets) in [
            (job(1), false),
            (salted("a"), true),
            (salted("a"), false),
            (salted("b"), true),
            (job(1), true),
            (job(1), false),
        ] {
            run(&job);
            if forgets {
                assert_eq!(bench.call(), Call::Forget);
            }
            bench.begins(&job);
        }
    }

    #[test]
    fn a_stop_token_ends_it() {
        let bench = Bench::new(true);
        for stop in STOP_TOKENS {
            let events = bench.submit(&job(1));
            bench.choose(Ok(vec![5, stop, 6]));
            let stopped = Event::Finished(FinishReason::Stop);
            assert_eq!(all(&events), [STARTED, Event::Tokens(vec![5]), stopped]);
        }
    }

    #[test]
    fn jobs_wait_for_their_turn() {
        let bench = Bench::new(true);
        let (first, second) = (job(1), job(2));
        let (first_events, second_events) = (bench.submit(&first), bench.submit(&second));
        bench.begins(&first);
        assert!(second_events.try_recv().is_err());
        bench.choose(Ok(vec![5, 6, 7]));
        assert_eq!(all(&first_events).len(), 5);
        bench.begins(&second);
        assert_eq!(event(&second_events), Some(STARTED));
    }

    #[test]
    fn the_queue_has_an_end() {
        let bench = Bench::new(true);
        let _running = bench.submit(&job(0));
        bench.begins(&job(0));
        let waiting = (0..MOST_WAITING).map(|_| bench.submit(&job(1)));
        let _waiting: Vec<_> = waiting.collect();
        let refusal = bench.worker.submit(job(2)).unwrap_err();
        assert_eq!(refusal, SubmitError::Full);
    }

    #[test]
    fn a_cancelled_job_makes_room_for_the_next() {
        let bench = Bench::new(true);
        let jobs = [job(1), job(2), job(3)];
        let events = jobs.each_ref().map(|job| bench.submit(job));
        bench.begins(&jobs[0]);
        // One waiting, and one in its prompt.
        jobs[1].cancel.store(true, Ordering::Relaxed);
        jobs[0].cancel.store(true, Ordering::Relaxed);
        assert_eq!(all(&events[0]), [STARTED]);
        assert_eq!(all(&events[1]), []);
        bench.begins(&jobs[2]);
    }

    #[test]
    fn a_job_cancelled_between_two_tokens_says_no_more() {
        let bench = Bench::new(false);
        let job = job(1);
        let events = bench.submit(&job);
        bench.begins(&job);
        job.cancel.store(true, Ordering::Relaxed);
        bench.choose(Ok(vec![5]));
        assert_eq!(all(&events), [STARTED]);
    }

    #[test]
    fn a_job_nobody_listens_to_ends() {
        let bench = Bench::new(true);
        let events = bench.submit(&job(1));
        bench.begins(&job(1));
        drop(events);
        let _next = bench.submit(&job(2));
        bench.choose(Ok(vec![5]));
        bench.begins(&job(2));
    }

    #[test]
    fn a_failure_ends_one_job_alone() {
        let bench = Bench::new(true);
        let failed = bench.submit(&job(1));
        let next = bench.submit(&job(2));
        bench.choose(Ok(vec![5]));
        bench.choose(Err("the GPU is gone"));
        bench.choose(Ok(vec![STOP_TOKENS[0]]));
        let failure = Event::Failed("the GPU is gone".to_owned());
        assert_eq!(all(&failed), [STARTED, Event::Tokens(vec![5]), failure]);
        let stopped = Event::Finished(FinishReason::Stop);
        assert_eq!(all(&next), [STARTED, stopped]);
    }

    #[test]
    fn a_stop_gives_every_job_up() {
        let bench = Bench::new(true);
        let (running, waiting) = (bench.submit(&job(1)), bench.submit(&job(2)));
        bench.begins(&job(1));
        let start = Instant::now();
        bench.worker.stop(PATIENCE);
        assert!(start.elapsed() < PATIENCE / 2);
        assert_eq!(all(&running), [STARTED]);
        assert_eq!(all(&waiting), []);
        assert!(bench.calls.try_recv().is_err());
    }

    #[test]
    fn a_stop_waits_only_for_a_job_and_not_for_ever() {
        let bench = Bench::new(false);
        let start = Instant::now();
        bench.worker.stop(PATIENCE);
        assert!(start.elapsed() < PATIENCE / 2);

        let stuck = Bench::new(false);
        let _events = stuck.submit(&job(1));
        stuck.begins(&job(1));
        let patience = Duration::from_millis(20);
        let start = Instant::now();
        stuck.worker.stop(patience);
        assert!((patience..PATIENCE).contains(&start.elapsed()));
    }
}
