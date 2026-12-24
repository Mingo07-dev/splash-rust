//! The signals that ask the process to end.

use std::{io, mem, ptr};

/// SIGINT and SIGTERM, held until somebody waits for them.
pub struct EndSignals(libc::sigset_t);

impl EndSignals {
    /// Holds them back from this thread and from those it starts from now on:
    /// any other thread would still end the process at once.
    pub fn hold() -> io::Result<Self> {
        // SAFETY: a signal set is plain integers that `sigemptyset` sets, and
        // every pointer is to it, alive for the calls, or null where the mask
        // before is not asked for.
        let (set, error) = unsafe {
            let mut set = mem::zeroed::<libc::sigset_t>();
            libc::sigemptyset(&mut set);
            libc::sigaddset(&mut set, libc::SIGINT);
            libc::sigaddset(&mut set, libc::SIGTERM);
            let error = libc::pthread_sigmask(libc::SIG_BLOCK, &set, ptr::null_mut());
            (set, error)
        };
        match error {
            0 => Ok(Self(set)),
            error => Err(io::Error::from_raw_os_error(error)),
        }
    }

    /// Returns when one of them has come.
    pub fn wait(&self) {
        let mut signal = 0;
        // It fails only for a set with no valid signal, which this is not.
        // SAFETY: both pointers are to values alive for the call.
        unsafe { libc::sigwait(&self.0, &mut signal) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_signal_that_came_before_the_wait_ends_it() {
        let signals = EndSignals::hold().unwrap();
        for signal in [libc::SIGTERM, libc::SIGINT] {
            // SAFETY: the signal goes to this thread, which holds it back.
            assert_eq!(unsafe { libc::raise(signal) }, 0);
            signals.wait();
        }
    }
}
