//! The title's Bink2 DLL owns playback and audio. Its player calls mark
//! non-looping movies for the frame clock when faster pacing is enabled.
//! Looping movies can be in-world textures, so their handles do not hold
//! the whole scene to the movie rate.

use std::collections::HashSet;
use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{LazyLock, Mutex};

use victory_loader::{ImportResolver, Provenance, Resolution};
use victory_pe::ImportSymbol;

type Movie = *mut c_void;
type Wait = extern "system" fn(Movie) -> i32;
type Advance = extern "system" fn(Movie);
static WAIT: AtomicUsize = AtomicUsize::new(0);
static NEXT: AtomicUsize = AtomicUsize::new(0);
static CLOSE: AtomicUsize = AtomicUsize::new(0);
static ACTIVE: LazyLock<Mutex<HashSet<usize>>> = LazyLock::new(Default::default);

/// The Bink2Scarlett handle's open flags, as read by the movie player
/// hooks in e31f47406, after the title has had a chance to set looping.
const FLAGS_OFFSET: usize = 0x20;
const WILL_LOOP: u32 = 0x80;

fn note(movie: Movie) {
    if movie.is_null() {
        return;
    }
    // SAFETY: this call is reached through a player's call on a live
    // Bink2Scarlett handle. The open flags are in its public header.
    let flags = unsafe { movie.cast::<u8>().add(FLAGS_OFFSET).cast::<u32>().read() };
    let mut active = ACTIVE.lock().unwrap_or_else(|e| e.into_inner());
    if flags & WILL_LOOP == 0 {
        if active.insert(movie as usize) {
            victory_gpu::frame::bink_movie(true);
        }
    } else if active.remove(&(movie as usize)) {
        victory_gpu::frame::bink_movie(false);
    }
}

extern "system" fn wait(movie: Movie) -> i32 {
    note(movie);
    // SAFETY: only bound after saving the DLL's BinkWait.
    let original: Wait = unsafe { std::mem::transmute(WAIT.load(Ordering::Acquire)) };
    original(movie)
}

extern "system" fn next(movie: Movie) {
    note(movie);
    // SAFETY: only bound after saving the DLL's BinkNextFrame.
    let original: Advance = unsafe { std::mem::transmute(NEXT.load(Ordering::Acquire)) };
    original(movie);
}

extern "system" fn close(movie: Movie) {
    {
        let mut active = ACTIVE.lock().unwrap_or_else(|e| e.into_inner());
        if active.remove(&(movie as usize)) {
            victory_gpu::frame::bink_movie(false);
        }
    }
    // SAFETY: only bound after saving the DLL's BinkClose.
    let original: Advance = unsafe { std::mem::transmute(CLOSE.load(Ordering::Acquire)) };
    original(movie);
}

/// Bind the movie calls and keep the DLL's originals. All other exports
/// and all imports without protected pacing go straight to the title DLL.
pub(crate) fn wrap(dll: &str, name: &str, address: usize) -> usize {
    if !dll.eq_ignore_ascii_case("Bink2Scarlett.dll")
        || address == 0
        || victory_gpu::frame::protected_interval_us().is_none()
    {
        return address;
    }
    let (slot, wrapper) = match name {
        "BinkWait" => (&WAIT, wait as *const () as usize),
        "BinkNextFrame" => (&NEXT, next as *const () as usize),
        "BinkClose" => (&CLOSE, close as *const () as usize),
        _ => return address,
    };
    match slot.compare_exchange(0, address, Ordering::AcqRel, Ordering::Acquire) {
        Ok(_) => wrapper,
        Err(bound) if bound == address => wrapper,
        Err(_) => address,
    }
}

/// Observe Bink playback in the title's imports, including those bound
/// when a DLL is loaded after startup.
pub struct Movies<'a> {
    pub inner: &'a dyn ImportResolver,
}

impl ImportResolver for Movies<'_> {
    fn resolve(&self, dll: &str, symbol: &ImportSymbol) -> Resolution {
        match (self.inner.resolve(dll, symbol), symbol) {
            (
                Resolution::Found {
                    address,
                    provenance: Provenance::Title,
                },
                ImportSymbol::Name { name, .. },
            ) => Resolution::Found {
                address: wrap(dll, name, address),
                provenance: Provenance::Title,
            },
            (found, _) => found,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeated_player_calls_hold_one_movie_until_close() {
        extern "system" fn original_wait(_: Movie) -> i32 {
            7
        }
        extern "system" fn original_close(_: Movie) {}
        WAIT.store(original_wait as *const () as usize, Ordering::Release);
        CLOSE.store(original_close as *const () as usize, Ordering::Release);
        let mut once_header = [0u32; FLAGS_OFFSET / 4 + 1];
        let mut loop_header = once_header;
        loop_header[FLAGS_OFFSET / 4] = WILL_LOOP;
        let once = once_header.as_mut_ptr().cast();
        let looping = loop_header.as_mut_ptr().cast();

        assert_eq!(wait(once), 7);
        assert_eq!(wait(once), 7);
        assert_eq!(wait(looping), 7);
        assert_eq!(*ACTIVE.lock().unwrap(), HashSet::from([once as usize]));
        close(looping);
        close(once);
        assert!(ACTIVE.lock().unwrap().is_empty());
    }
}
