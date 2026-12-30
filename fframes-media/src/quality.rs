//! How much time a frame may take. Pictures that take seconds, such as path traced ones, look
//! here. The command line and the player say what they need, so a video does not have to.
//!
//! The commands set the quality for the whole process with [`set`]. A player sets it for the
//! frame that its thread makes with [`preview`], which also tells whether the frame can get
//! better.

use std::cell::{Cell, RefCell};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, Ordering};

/// How good the pictures have to be.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Quality {
    /// For the final film. This is the default.
    Full,
    /// For a look at the whole film in motion.
    Draft,
    /// For a few frames, each on its own.
    Glance,
    /// For a check of what is around the pictures. Nobody looks at them.
    Nothing,
    /// For a player. 0 is for playback. While a frame stays on the screen, the steps after it
    /// make it better.
    Step(u32),
}

static QUALITY: AtomicU8 = AtomicU8::new(0);
static SAMPLES: AtomicU32 = AtomicU32::new(0);

thread_local! {
    static STEP: Cell<Option<u32>> = const { Cell::new(None) };
    static UNFINISHED: Cell<bool> = const { Cell::new(false) };
    static STOP: RefCell<Option<Arc<AtomicBool>>> = const { RefCell::new(None) };
}

/// Sets the quality for this process. [`Quality::Step`] is only for [`preview`], and counts as
/// [`Quality::Glance`] here.
pub fn set(quality: Quality) {
    let value = match quality {
        Quality::Full => 0,
        Quality::Draft => 1,
        Quality::Glance | Quality::Step(_) => 2,
        Quality::Nothing => 3,
    };
    QUALITY.store(value, Ordering::Relaxed);
}

/// The quality that the frame of this thread needs.
pub fn get() -> Quality {
    if let Some(step) = STEP.get() {
        return Quality::Step(step);
    }
    match QUALITY.load(Ordering::Relaxed) {
        0 => Quality::Full,
        1 => Quality::Draft,
        2 => Quality::Glance,
        _ => Quality::Nothing,
    }
}

/// Replaces the number of light paths for each pixel of all path traced pictures. `None` leaves
/// it to the video.
pub fn set_samples(samples: Option<u32>) {
    SAMPLES.store(samples.unwrap_or(0), Ordering::Relaxed);
}

/// The number of light paths from [`set_samples`].
pub fn samples() -> Option<u32> {
    Some(SAMPLES.load(Ordering::Relaxed)).filter(|&n| n > 0)
}

/// Makes a frame for a player at `step`. The second result tells whether the next step would be
/// better. `stop` ends the work early when nobody needs the frame any more.
pub fn preview<R>(step: u32, stop: Arc<AtomicBool>, make: impl FnOnce() -> R) -> (R, bool) {
    /// Puts the thread back, also after a panic.
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            STEP.set(None);
            STOP.set(None);
        }
    }
    let _reset = Reset;
    STEP.set(Some(step));
    STOP.set(Some(stop));
    UNFINISHED.set(false);
    let made = make();
    (made, UNFINISHED.get())
}

/// A picture tells that it would be better at the next step.
pub fn report_unfinished() {
    UNFINISHED.set(true);
}

/// What stops the frame of this thread early, to look at from other threads.
pub fn stop_signal() -> Option<Arc<AtomicBool>> {
    STOP.with_borrow(Clone::clone)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_preview_only_changes_its_own_thread_and_ends() {
        let stop = Arc::new(AtomicBool::new(false));
        let (found, better) = preview(3, stop.clone(), || {
            report_unfinished();
            stop.store(true, Ordering::Relaxed);
            let other = std::thread::spawn(get).join().unwrap();
            assert_ne!(other, Quality::Step(3));
            assert!(stop_signal().unwrap().load(Ordering::Relaxed));
            get()
        });
        assert_eq!((found, better), (Quality::Step(3), true));
        assert!(stop_signal().is_none());
        assert!(!preview(0, stop.clone(), || ()).1);
        let failed = std::panic::catch_unwind(|| preview(1, stop, || panic!("a frame failed")));
        assert!(failed.is_err());
        assert!(!matches!(get(), Quality::Step(_)));
    }
}
