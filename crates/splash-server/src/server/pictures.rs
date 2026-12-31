//! Reads the pictures of a request: first how much of the prompt each takes,
//! from its headers alone, then their pixels.
//!
//! Translated in part from paperniuk/splash 1.9.1-m1.1 (353ce8f3),
//! server/frontend.py (Apache-2.0; see NOTICE). Changes: one picture at a time
//! in the whole server, all pixels before the engine gets the job, no cache.

use std::collections::VecDeque;
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};

use splash_image::{Grid, ImageError, decode_data_url};

use super::State;
use super::client::{Client, Interruption};
use crate::engine::Picture;
use crate::error::ApiError;
use crate::memory::Reserved;

/// The requests that want to read a picture, in the order they came. Only the
/// first does: a file can make its decoder take 0.8 GB (a PNG of 16 bits a
/// sample whose data was cut), so the whole server reads one at a time.
#[derive(Default)]
pub(super) struct Line {
    waiting: Mutex<VecDeque<u64>>,
    moved: Condvar,
}

/// A place in the line, given up when dropped, also by a panic.
struct Place<'a> {
    line: &'a Line,
    number: u64,
}

impl Line {
    /// Waits for its turn to read one picture; a client that leaves meanwhile
    /// gets none.
    fn turn(&self, client: &mut Client) -> Result<Place<'_>, Interruption> {
        let place = self.join();
        let mut waiting = self.places();
        while waiting.front() != Some(&place.number) {
            client.check()?;
            let woken = self.moved.wait_timeout(waiting, client.patience());
            waiting = woken.unwrap_or_else(PoisonError::into_inner).0;
        }
        drop(waiting);
        client.look()?;
        Ok(place)
    }

    fn join(&self) -> Place<'_> {
        let mut waiting = self.places();
        let number = waiting.back().map_or(0, |last| last + 1);
        waiting.push_back(number);
        Place { line: self, number }
    }

    /// Whoever panicked with it left it whole.
    fn places(&self) -> MutexGuard<'_, VecDeque<u64>> {
        self.waiting.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl Drop for Place<'_> {
    fn drop(&mut self) {
        self.line.places().retain(|&number| number != self.number);
        self.line.moved.notify_all();
    }
}

/// The grid of each of a prompt's pictures, read from their headers. No
/// more headers are read once the pictures alone fill the context.
pub(super) fn measure(
    state: &State,
    urls: &[&str],
    client: &mut Client,
) -> Result<Vec<Grid>, Interruption> {
    let context = state.engine.context_length();
    let mut grids = Vec::with_capacity(urls.len());
    let mut total = 0;
    for url in urls {
        let grid = read(state, url, client, |picture| Ok(picture.grid()))?;
        // Less than a context and a picture's tokens: no overflow.
        total += grid.tokens();
        if total >= context {
            let most = context.saturating_sub(1);
            return Err(ApiError::new(
                400,
                "context_length_exceeded",
                format!(
                    "prompt exceeds the context window: {total} tokens > {most} maximum input \
                     tokens (image tokens alone; text not yet counted)"
                ),
            )
            .into());
        }
        grids.push(grid);
    }
    Ok(grids)
}

/// The pixels of a prompt's pictures, of the grids `grids`, for
/// the places that `offsets` gives, and the memory they take, if any.
pub(super) fn prepare(
    state: &State,
    urls: &[&str],
    grids: &[Grid],
    offsets: &[usize],
    client: &mut Client,
) -> Result<(Vec<Picture>, Option<Reserved>), Interruption> {
    if urls.is_empty() {
        return Ok((Vec::new(), None));
    }
    let bytes = state.chat.pixel_bytes(grids);
    let held = state.memory.reserve(bytes, "retained input")?;
    let places = urls.iter().zip(offsets);
    let pictures = places.map(|(url, &offset)| {
        let image = read(state, url, client, |picture| picture.prepare())?;
        Ok(Picture { offset, image })
    });
    let pictures = pictures.collect::<Result<_, Interruption>>()?;
    Ok((pictures, Some(held)))
}

/// What `take` makes of the picture at `url`, when its turn comes. Its file is
/// decoded from the URL each time and kept no longer.
fn read<T>(
    state: &State,
    url: &str,
    client: &mut Client,
    take: impl FnOnce(&splash_image::Picture) -> Result<T, ImageError>,
) -> Result<T, Interruption> {
    let refused = |error: ImageError| ApiError::invalid(error.to_string());
    let _place = state.reading.turn(client)?;
    let file = decode_data_url(url).map_err(refused)?;
    let picture = state.chat.open_picture(&file).map_err(refused)?;
    Ok(take(&picture).map_err(refused)?)
}

#[cfg(test)]
mod tests {
    use std::net::{IpAddr, TcpListener, TcpStream};
    use std::sync::Arc;
    use std::sync::mpsc::{self, Receiver};
    use std::thread;
    use std::time::{Duration, Instant};

    use super::*;
    use crate::access::Access;
    use crate::engine::{Engine, Event, Job, SubmitError};
    use crate::log::Log;
    use crate::memory::Memory;
    use crate::tiny::{self, EIGHT_TOKENS, ONE_TOKEN};
    use crate::{Chat, ChatFormat};

    /// How long anything here may take before the test is lost.
    const PATIENCE: Duration = Duration::from_secs(10);

    /// The grids of `ONE_TOKEN` and `EIGHT_TOKENS`.
    const ONE: Grid = Grid {
        height: 2,
        width: 2,
        breaks: false,
    };
    const EIGHT: Grid = Grid {
        height: 4,
        width: 8,
        breaks: false,
    };

    /// The pixels behind a token of Muse Glimmer: 28 each way, of three bytes.
    const TOKEN_BYTES: usize = 28 * 28 * 3;

    /// An engine of 20 tokens that is asked nothing.
    struct Idle;

    impl Engine for Idle {
        fn is_ready(&self) -> bool {
            true
        }

        fn context_length(&self) -> u32 {
            20
        }

        fn submit(&self, _: Job) -> Result<Receiver<Event>, SubmitError> {
            Err(SubmitError::Unavailable)
        }
    }

    /// A server's state, with `bytes` of memory for its requests.
    fn state(bytes: usize) -> State {
        let chat = Chat::new(
            ChatFormat::Glimmer,
            tiny::glimmer_tokenizer(),
            tiny::glimmer_template(),
        );
        State {
            access: Access::new("127.0.0.1", &[], None),
            served_name: "m".to_owned(),
            chat: chat.with_pictures(splash_image::Budget::default()).unwrap(),
            engine: Arc::new(Idle),
            log: Log::new(std::io::sink()),
            memory: Memory::new(bytes),
            reading: Line::default(),
            requests: Default::default(),
        }
    }

    /// A client's end of a connection and the server's.
    fn connection() -> (TcpStream, TcpStream) {
        let local = IpAddr::from([127, 0, 0, 1]);
        let listener = TcpListener::bind((local, 0)).unwrap();
        let client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        (client, listener.accept().unwrap().0)
    }

    fn await_waiting(line: &Line, count: usize) {
        let start = Instant::now();
        while line.places().len() != count {
            assert!(start.elapsed() < PATIENCE, "never {count} in the line");
            thread::sleep(Duration::from_millis(1));
        }
    }

    fn failure<T>(result: Result<T, Interruption>) -> ApiError {
        match result {
            Err(Interruption::Failed(error)) => error,
            Err(Interruption::ClientGone) => panic!("the client is there"),
            Ok(_) => panic!("no failure"),
        }
    }

    #[test]
    fn one_picture_is_read_at_a_time_in_the_order_they_came() {
        let line = Line::default();
        let first = line.join();
        let (told, order) = mpsc::channel();
        thread::scope(|scope| {
            for name in 1..=3 {
                let (line, told) = (&line, told.clone());
                scope.spawn(move || {
                    let (_there, served) = connection();
                    let place = line.turn(&mut Client::new(&served));
                    assert!(place.is_ok());
                    told.send(name).unwrap();
                    // Whoever comes next waits for this one.
                    thread::sleep(Duration::from_millis(20));
                    told.send(name).unwrap();
                });
                await_waiting(line, name + 1);
            }
            assert!(order.try_recv().is_err());
            drop(first);
        });
        drop(told);
        assert_eq!(order.iter().collect::<Vec<_>>(), [1, 1, 2, 2, 3, 3]);
        assert!(line.places().is_empty());
    }

    #[test]
    fn a_picture_that_ends_its_thread_stops_no_other() {
        let state = state(0);
        let panicked = thread::scope(|scope| {
            let reading = scope.spawn(|| {
                let (_there, served) = connection();
                let mut client = Client::new(&served);
                let _ = read(&state, ONE_TOKEN, &mut client, |_| -> Result<(), _> {
                    // With the line itself, too.
                    let _places = state.reading.places();
                    panic!("a decoder's");
                });
            });
            reading.join().is_err()
        });
        assert!(panicked && state.reading.waiting.is_poisoned());
        let (_there, served) = connection();
        let tokens = measure(&state, &[ONE_TOKEN], &mut Client::new(&served));
        assert_eq!(tokens.ok(), Some(vec![ONE]));
    }

    #[test]
    fn a_picture_is_not_read_for_a_client_that_left_or_waited_enough() {
        let state = state(0);
        let first = state.reading.join();
        thread::scope(|scope| {
            let (there, served) = connection();
            let state = &state;
            let left = scope.spawn(move || {
                let mut client = Client::new(&served);
                read(state, ONE_TOKEN, &mut client, |_| -> Result<(), _> {
                    panic!("nobody waits for it")
                })
            });
            await_waiting(&state.reading, 2);
            drop(there);
            let left = left.join().unwrap();
            assert!(matches!(left, Err(Interruption::ClientGone)));
        });

        let (_there, served) = connection();
        let mut client = Client::new(&served);
        client.waits(Some(Duration::from_millis(10)));
        let error = failure(measure(&state, &[ONE_TOKEN], &mut client));
        assert_eq!((error.status, error.code), (504, "request_timeout"));

        // One that leaves just before its turn gets none either.
        drop(first);
        let (there, served) = connection();
        drop(there);
        assert_eq!(served.peek(&mut [0]).unwrap(), 0);
        let left = measure(&state, &[ONE_TOKEN], &mut Client::new(&served));
        assert!(matches!(left, Err(Interruption::ClientGone)));
        assert!(state.reading.places().is_empty());
    }

    #[test]
    fn the_pictures_alone_must_leave_room_in_the_context() {
        let state = state(0);
        let (_there, served) = connection();
        let mut client = Client::new(&served);
        let fits = [EIGHT_TOKENS, EIGHT_TOKENS, ONE_TOKEN, ONE_TOKEN, ONE_TOKEN];
        let grids = measure(&state, &fits, &mut client);
        assert_eq!(grids.ok(), Some(vec![EIGHT, EIGHT, ONE, ONE, ONE]));
        // What comes after the one that fills it is not looked at.
        let fills = [EIGHT_TOKENS, EIGHT_TOKENS, EIGHT_TOKENS, "no picture"];
        let error = failure(measure(&state, &fills, &mut client));
        assert_eq!((error.status, error.code), (400, "context_length_exceeded"));
        assert_eq!(
            error.message,
            "prompt exceeds the context window: 24 tokens > 19 maximum input tokens \
             (image tokens alone; text not yet counted)"
        );
    }

    #[test]
    fn the_memory_of_the_pixels_is_taken_before_they_are_decoded() {
        let state = state(9 * TOKEN_BYTES);
        let (_there, served) = connection();
        let mut client = Client::new(&served);
        let urls = [EIGHT_TOKENS, ONE_TOKEN];
        let mut both = || prepare(&state, &urls, &[EIGHT, ONE], &[1, 11], &mut client);
        let (pictures, held) = both().ok().expect("room for both");
        let read = pictures
            .iter()
            .map(|picture| (picture.offset, picture.image.pixels.len()));
        assert!(read.eq([(1, 8 * TOKEN_BYTES), (11, TOKEN_BYTES)]));

        let busy = failure(both());
        assert_eq!((busy.status, busy.code), (503, "frontend_overloaded"));
        drop(held);
        assert!(both().is_ok());
        assert!(state.memory.reserve(9 * TOKEN_BYTES, "all").is_ok());
    }
}
