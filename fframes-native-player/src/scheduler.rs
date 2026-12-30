//! Generates `usvgr::Tree`s ahead of the playhead on worker threads.
//!
//! Playback is expressed in *positions*: a monotonic frame counter that starts at the
//! seek target. Without looping a position is the frame index; with looping the frame is
//! `position % duration`, so frames prefetched across the loop boundary stay ordered.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};

use crate::{app::FrameReady, studio::thumbnail};
use fframes::media::quality;
use fframes::{FFramesContext, TextCache, Video, VideoDecodersWorker, usvgr};

pub(crate) const MAX_STAGED_TREES: usize = 4;

pub(crate) struct Scheduler {
    state: Mutex<State>,
    workers_wakeup: Condvar,
    duration: u64,
    lookahead: u64,
    thumbnails: usize,
    playback_decoders: VideoDecodersWorker,
    software_decode: bool,
}

struct State {
    /// Bumped on every seek so that frames rendered for a previous playhead are dropped.
    epoch: u64,
    /// Next position a worker should render.
    next: u64,
    /// Position the player wants to show now.
    playhead: u64,
    /// Last position handed to the player, anything at or before it is stale.
    displayed: Option<u64>,
    looping: bool,
    /// A timeline drag is in progress: prepare only the frame under the pointer.
    scrubbing: bool,
    ready: BTreeMap<u64, Made>,
    /// The frame on the screen can get better. This is the next step for it.
    better: Option<u32>,
    /// A better picture of the frame at this position.
    refined: Option<(u64, Made)>,
    refining: bool,
    /// Nothing moves, so there is time for better pictures.
    paused: bool,
    /// Ends the work on a picture that is not needed any more.
    stop: Arc<AtomicBool>,
    in_flight: usize,
    shutdown: bool,
    next_thumbnail: usize,
}

/// A frame, and whether it can get better, see `fframes::media::quality`.
struct Made {
    tree: usvgr::Tree,
    unfinished: bool,
}

struct Job {
    frame: usize,
    kind: JobKind,
}

enum JobKind {
    Playback {
        position: u64,
        epoch: u64,
    },
    Thumbnail(usize),
    Refine {
        position: u64,
        epoch: u64,
        step: u32,
        stop: Arc<AtomicBool>,
    },
}

#[derive(Clone, Copy)]
pub(crate) enum WorkerKind {
    Playback,
    Thumbnails,
    /// Makes the frame on the screen better while nothing moves.
    Refine,
}

impl Scheduler {
    pub(crate) fn new(
        duration_in_frames: usize,
        lookahead: usize,
        looping: bool,
        thumbnails: usize,
        software_decode: bool,
    ) -> Self {
        Self {
            state: Mutex::new(State {
                epoch: 0,
                next: 0,
                playhead: 0,
                displayed: None,
                looping,
                scrubbing: false,
                ready: BTreeMap::new(),
                better: None,
                refined: None,
                refining: false,
                paused: true,
                stop: Arc::default(),
                in_flight: 0,
                shutdown: false,
                next_thumbnail: 0,
            }),
            workers_wakeup: Condvar::new(),
            duration: duration_in_frames.max(1) as u64,
            lookahead: lookahead.min(duration_in_frames) as u64,
            thumbnails,
            playback_decoders: VideoDecodersWorker::for_preview(software_decode),
            software_decode,
        }
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        // A panicking worker must not take the player down with a poisoned lock.
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    pub(crate) fn frame_of(&self, position: u64, looping: bool) -> usize {
        if looping {
            (position % self.duration) as usize
        } else {
            position.min(self.duration - 1) as usize
        }
    }

    /// Drops everything that was scheduled and restarts generation at `position`.
    pub(crate) fn seek(&self, position: u64, looping: bool) {
        let mut state = self.lock();
        state.epoch += 1;
        state.next = position;
        state.playhead = position;
        state.displayed = None;
        state.looping = looping;
        // Trees hold video frames. Free them after the workers can continue.
        let stale = (std::mem::take(&mut state.ready), state.refined.take());
        state.stop_refining();
        drop(state);
        self.workers_wakeup.notify_all();
        drop(stale);
    }

    /// A forward seek within the finished buffer can show its target immediately.
    pub(crate) fn seek_buffered(&self, position: u64, looping: bool) -> bool {
        let mut state = self.lock();
        if state.looping != looping
            || position < state.playhead
            || !state.ready.contains_key(&position)
        {
            return false;
        }
        state.playhead = position;
        state.stop_refining();
        let kept = state.ready.split_off(&position);
        let stale = std::mem::replace(&mut state.ready, kept);
        drop(state);
        self.workers_wakeup.notify_all();
        drop(stale);
        true
    }

    /// While nothing moves, the frame on the screen gets better.
    pub(crate) fn set_paused(&self, paused: bool) {
        let mut state = self.lock();
        if state.paused == paused {
            return;
        }
        state.paused = paused;
        if !paused {
            state.stop_refining();
        }
        drop(state);
        self.workers_wakeup.notify_all();
    }

    /// While a drag is in progress only the frame under the pointer is prepared, so a
    /// scrub never waits for lookahead frames the next pointer position discards.
    pub(crate) fn set_scrubbing(&self, scrubbing: bool) {
        let mut state = self.lock();
        if state.scrubbing == scrubbing {
            return;
        }
        state.scrubbing = scrubbing;
        drop(state);
        self.workers_wakeup.notify_all();
    }

    /// Moves the playhead and returns the newest ready frame at or before it.
    /// Frames that are late are still returned so heavy videos degrade to a lower
    /// frame rate instead of freezing.
    pub(crate) fn take(&self, playhead: u64) -> Option<(u64, usvgr::Tree)> {
        let mut state = self.lock();
        let advanced = state.playhead != playhead;
        state.playhead = playhead;

        let (mut taken, skipped) = take_due(&mut state.ready, playhead);
        if let Some((position, made)) = &taken {
            state.displayed = Some(*position);
            state.better = made.unfinished.then_some(1);
        } else if let Some((position, made)) = state.refined.take()
            && state.displayed == Some(position)
        {
            state.better = state
                .better
                .filter(|_| made.unfinished)
                .map(|step| step + 1);
            taken = Some((position, made));
        }
        drop(state);

        if advanced || taken.is_some() {
            self.workers_wakeup.notify_all();
        }
        drop(skipped);
        taken.map(|(position, made)| (position, made.tree))
    }

    pub(crate) fn shutdown(&self) {
        let mut state = self.lock();
        state.shutdown = true;
        state.stop_refining();
        drop(state);
        self.workers_wakeup.notify_all();
    }

    fn next_job(&self) -> Option<Job> {
        let mut state = self.lock();
        loop {
            if state.shutdown {
                return None;
            }

            if let Some(job) = self.claim_playback(&mut state) {
                return Some(job);
            }

            state = self
                .workers_wakeup
                .wait(state)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    }

    /// The next position a playback worker can prepare, if any. Prepared trees and
    /// in-flight work are bounded. A new live position bypasses that bound when the
    /// clock jumped ahead of all assigned work.
    fn claimable_position(&self, state: &State) -> Option<u64> {
        let lookahead = if state.scrubbing { 0 } else { self.lookahead };
        let position = state.next.max(state.playhead);
        let staged = state.ready.len() + state.in_flight;
        if position > state.playhead.saturating_add(lookahead)
            || (!state.looping && position >= self.duration)
            || (position > state.playhead && staged >= lookahead.max(1) as usize)
        {
            return None;
        }
        Some(position)
    }

    fn claim_playback(&self, state: &mut State) -> Option<Job> {
        let position = self.claimable_position(state)?;
        state.next = position + 1;
        state.in_flight += 1;
        Some(Job {
            frame: self.frame_of(position, state.looping),
            kind: JobKind::Playback {
                position,
                epoch: state.epoch,
            },
        })
    }

    // The filmstrip seeks across the video with its own decoder. It waits until the
    // first frame is shown, no drag is in progress, a paused frame is as good as it gets and
    // the playback workers have nothing left to prepare, so thumbnails never compete with them.
    fn next_thumbnail_job(&self) -> Option<Job> {
        let mut state = self.lock();
        while !state.shutdown
            && (state.displayed.is_none()
                || state.scrubbing
                || (state.paused && state.better.is_some())
                || self.claimable_position(&state).is_some())
        {
            state = self
                .workers_wakeup
                .wait(state)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        if state.shutdown || state.next_thumbnail >= self.thumbnails {
            return None;
        }
        let slot = state.next_thumbnail;
        state.next_thumbnail += 1;
        let frame = ((2 * slot + 1) as u128 * u128::from(self.duration)
            / (2 * self.thumbnails) as u128) as usize;
        Some(Job {
            frame,
            kind: JobKind::Thumbnail(slot),
        })
    }

    /// The next step for the frame on the screen, once nothing moves and it can get better.
    fn next_refine_job(&self) -> Option<Job> {
        let mut state = self.lock();
        loop {
            if state.shutdown {
                return None;
            }
            if let Some(job) = self.claim_refine(&mut state) {
                return Some(job);
            }
            state = self
                .workers_wakeup
                .wait(state)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    }

    fn claim_refine(&self, state: &mut State) -> Option<Job> {
        let position = state.playhead;
        let step = state.better?;
        let waits = !state.paused
            || state.scrubbing
            || state.refining
            || state.refined.is_some()
            || state.displayed != Some(position);
        if waits {
            return None;
        }
        state.refining = true;
        state.stop = Arc::default();
        Some(Job {
            frame: self.frame_of(position, state.looping),
            kind: JobKind::Refine {
                position,
                epoch: state.epoch,
                step,
                stop: state.stop.clone(),
            },
        })
    }

    /// Takes the better picture, unless the player has moved on.
    fn complete_refine(&self, position: u64, epoch: u64, made: Option<Made>) -> bool {
        let mut state = self.lock();
        state.refining = false;
        let is_current = state.epoch == epoch
            && state.displayed == Some(position)
            && !state.stop.load(Ordering::Relaxed);
        let inserted = is_current && made.is_some();
        if inserted {
            state.refined = made.map(|made| (position, made));
        } else if is_current {
            // It failed. The picture stays as it is.
            state.better = None;
        }
        drop(state);
        self.workers_wakeup.notify_all();
        inserted
    }

    #[cfg(test)]
    pub(crate) fn is_scrubbing(&self) -> bool {
        self.lock().scrubbing
    }

    pub(crate) fn is_current_seek(&self, position: u64, epoch: u64) -> bool {
        let state = self.lock();
        state.playhead == position && state.epoch == epoch
    }

    fn complete(&self, position: u64, epoch: u64, tree: Option<Made>) -> bool {
        let mut state = self.lock();
        state.in_flight -= 1;
        let is_stale = state.epoch != epoch
            || state
                .displayed
                .is_some_and(|displayed| position <= displayed);

        let tree = tree.filter(|_| !is_stale);
        let inserted = tree.is_some();
        if let Some(tree) = tree {
            state.ready.insert(position, tree);
        }
        drop(state);
        // A full buffer lets the filmstrip worker start, a freed slot the playback workers.
        self.workers_wakeup.notify_all();
        inserted
    }

    pub(crate) fn run_worker<'a, 'media: 'a, TVideo: Video + Sync>(
        &self,
        video: &'a TVideo,
        ctx: &FFramesContext<'a, 'media>,
        usvg_options: &usvgr::Options<'_>,
        font_db: &usvgr::fontdb::Database,
        kind: WorkerKind,
        on_frame_ready: &(dyn Fn(FrameReady) + Sync),
    ) {
        // Text caches are `Rc` based and therefore owned by the worker. The entries are
        // small. Fewer than the text nodes of one frame makes every frame lay out all
        // its text again: 8 entries cost teej-podcast eight times the worker CPU.
        const TEXT_CACHE_ENTRIES: usize = 100;
        let text_cache = TextCache::new(TEXT_CACHE_ENTRIES);
        let mut converter_cache = usvgr::Cache::new_with_text_cache(TEXT_CACHE_ENTRIES);
        let video_decoders = match kind {
            WorkerKind::Playback | WorkerKind::Refine => self.playback_decoders.clone(),
            WorkerKind::Thumbnails => VideoDecodersWorker::for_preview(self.software_decode),
        };

        while let Some(job) = match kind {
            WorkerKind::Playback => self.next_job(),
            WorkerKind::Thumbnails => self.next_thumbnail_job(),
            WorkerKind::Refine => self.next_refine_job(),
        } {
            let frame = fframes::Frame::__internal_make_for_renderer(
                job.frame,
                job.frame,
                ctx.time_base.fps,
                text_cache.clone(),
                video_decoders.clone(),
            );

            // A panicking frame is reported with its time and scene and skipped.
            let (step, stop) = match &job.kind {
                JobKind::Refine { step, stop, .. } => (*step, stop.clone()),
                _ => (0, Arc::default()),
            };
            let started = std::time::Instant::now();
            let (tree, unfinished) = quality::preview(step, stop, || {
                fframes::render_frame_guarded(video, frame, ctx)
                    .map_err(fframes::FFramesRendererError::from)
                    .and_then(|svgr| {
                        Ok(svgr.into_svg_tree(usvg_options, &mut converter_cache, font_db)?)
                    })
            });
            let tree = tree.map(|tree| Made { tree, unfinished });
            if unfinished || step > 0 {
                fframes::log::debug!(
                    "frame {} at step {step} in {:.2?}{}",
                    job.frame,
                    started.elapsed(),
                    if unfinished { "" } else { ", finished" }
                );
            }

            let concurrent_jobs = match kind {
                WorkerKind::Playback => self.lock().in_flight,
                WorkerKind::Thumbnails | WorkerKind::Refine => 1,
            };
            video_decoders.finish_preview_frame(concurrent_jobs);
            match (tree, job.kind) {
                (Ok(made), JobKind::Thumbnail(slot)) => {
                    if let Some(image) = thumbnail(&made.tree, TVideo::BACKGROUND_COLOR) {
                        on_frame_ready(FrameReady::Thumbnail(slot, image));
                    }
                }
                (Ok(tree), JobKind::Playback { position, epoch }) => {
                    if self.complete(position, epoch, Some(tree)) {
                        on_frame_ready(FrameReady::Playback);
                    }
                }
                (
                    Ok(made),
                    JobKind::Refine {
                        position, epoch, ..
                    },
                ) => {
                    if self.complete_refine(position, epoch, Some(made)) {
                        on_frame_ready(FrameReady::Playback);
                    }
                }
                (Err(err), kind) => {
                    fframes::log::error!("failed to render frame {}: {err}", job.frame);
                    match kind {
                        JobKind::Playback { position, epoch } => {
                            self.complete(position, epoch, None);
                            on_frame_ready(FrameReady::Failed { position, epoch });
                        }
                        JobKind::Refine {
                            position, epoch, ..
                        } => {
                            self.complete_refine(position, epoch, None);
                        }
                        JobKind::Thumbnail(_) => {}
                    }
                }
            }
        }
    }
}

impl State {
    fn stop_refining(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        self.refined = None;
    }
}

/// Removes the frames at or before `playhead`. Returns the newest of them and the ones
/// it skipped, so the caller can drop those after releasing the lock.
fn take_due<T>(
    ready: &mut BTreeMap<u64, T>,
    playhead: u64,
) -> (Option<(u64, T)>, BTreeMap<u64, T>) {
    let future = ready.split_off(&playhead.saturating_add(1));
    let mut due = std::mem::replace(ready, future);
    let latest = due.pop_last();
    (latest, due)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tree() -> Made {
        made(false)
    }

    fn made(unfinished: bool) -> Made {
        let tree = usvgr::Tree::from_str(
            r#"<svg xmlns="http://www.w3.org/2000/svg" width="8" height="8"/>"#,
            &usvgr::Options::default(),
            &usvgr::fontdb::Database::new(),
        )
        .unwrap();
        Made { tree, unfinished }
    }

    /// The step of the next refine job and what stops it.
    fn refine(scheduler: &Scheduler) -> Option<(u32, Arc<AtomicBool>)> {
        match scheduler.claim_refine(&mut scheduler.lock())?.kind {
            JobKind::Refine { step, stop, .. } => Some((step, stop)),
            _ => None,
        }
    }

    #[test]
    fn a_paused_frame_gets_better_step_by_step() {
        let scheduler = Scheduler::new(100, 0, false, 0, false);
        scheduler.set_paused(false);
        assert_eq!(scheduler.next_job().unwrap().frame, 0);
        assert!(scheduler.complete(0, 0, Some(made(true))));
        assert!(refine(&scheduler).is_none(), "nothing is on the screen");
        assert_eq!(scheduler.take(0).unwrap().0, 0);
        assert!(refine(&scheduler).is_none(), "it plays");
        scheduler.set_paused(true);
        assert_eq!(refine(&scheduler).unwrap().0, 1);
        assert!(refine(&scheduler).is_none(), "one at a time");
        assert!(scheduler.complete_refine(0, 0, Some(made(true))));
        assert_eq!(scheduler.take(0).unwrap().0, 0);
        assert!(scheduler.take(0).is_none());
        assert_eq!(refine(&scheduler).unwrap().0, 2);
        assert!(scheduler.complete_refine(0, 0, Some(made(false))));
        assert_eq!(scheduler.take(0).unwrap().0, 0);
        assert!(refine(&scheduler).is_none(), "it is finished");
    }

    #[test]
    fn moving_on_stops_the_work_on_a_better_picture() {
        let scheduler = Scheduler::new(100, 0, false, 0, false);
        let show = |position, epoch| {
            scheduler.next_job().unwrap();
            scheduler.complete(position, epoch, Some(made(true)));
            scheduler.take(position).unwrap();
        };
        show(0, 0);
        let (_, stop) = refine(&scheduler).unwrap();
        scheduler.seek(40, false);
        assert!(stop.load(Ordering::Relaxed));
        // Its picture comes too late.
        assert!(!scheduler.complete_refine(0, 0, Some(made(true))));
        assert!(refine(&scheduler).is_none());
        show(40, 1);
        let (step, stop) = refine(&scheduler).unwrap();
        assert_eq!(step, 1);
        scheduler.set_paused(false);
        assert!(stop.load(Ordering::Relaxed));
        assert!(!scheduler.complete_refine(40, 1, Some(made(true))));
        scheduler.set_paused(true);
        // A frame that fails is not tried again.
        assert_eq!(refine(&scheduler).unwrap().0, 1);
        assert!(!scheduler.complete_refine(40, 1, None));
        assert!(refine(&scheduler).is_none());
    }

    #[test]
    fn taking_out_of_order_frames_preserves_future_frames_and_rejects_stale_jobs() {
        let scheduler = Scheduler::new(100, 4, false, 2, false);
        for index in 0..=3 {
            assert_eq!(scheduler.next_job().unwrap().frame, index);
        }
        for index in [2, 1] {
            assert!(scheduler.complete(index, 0, Some(tree())));
        }
        assert_eq!(scheduler.take(1).unwrap().0, 1);
        assert!(scheduler.take(1).is_none());
        assert!(!scheduler.complete(0, 0, Some(tree())));
        assert_eq!(scheduler.take(2).unwrap().0, 2);
        scheduler.seek(50, false);
        assert!(!scheduler.complete(3, 0, Some(tree())));
        assert_eq!(scheduler.next_job().unwrap().frame, 50);
        assert!(scheduler.complete(50, 1, Some(tree())));
        assert_eq!(scheduler.take(50).unwrap().0, 50);
        scheduler.shutdown();
        assert!(scheduler.next_job().is_none());
    }

    #[test]
    fn prepared_frames_are_bounded_and_forward_seeks_reuse_trees() {
        let scheduler = Scheduler::new(100, 4, false, 0, false);
        for p in 0..4 {
            assert_eq!(scheduler.next_job().unwrap().frame, p);
            assert!(scheduler.complete(p as u64, 0, Some(tree())));
        }
        assert!(scheduler.claim_playback(&mut scheduler.lock()).is_none());
        assert_eq!(scheduler.take(0).unwrap().0, 0);
        assert_eq!(scheduler.next_job().unwrap().frame, 4);
        scheduler.complete(4, 0, Some(tree()));
        assert!(scheduler.seek_buffered(3, false));
        assert_eq!(scheduler.take(3).unwrap().0, 3);
        assert!(!scheduler.seek_buffered(4, true));
        assert!(!scheduler.seek_buffered(0, false));
        assert_eq!(scheduler.take(4).unwrap().0, 4);
    }

    #[test]
    fn live_frames_take_priority_over_queued_trees() {
        let scheduler = Scheduler::new(100, 4, false, 0, false);
        for p in 0..4 {
            assert_eq!(scheduler.next_job().unwrap().frame as u64, p);
            scheduler.complete(p, 0, Some(tree()));
        }
        assert!(scheduler.claim_playback(&mut scheduler.lock()).is_none());
        assert_eq!(scheduler.take(30).unwrap().0, 3);
        assert_eq!(scheduler.next_job().unwrap().frame, 30);
        scheduler.complete(30, 0, Some(tree()));
        assert_eq!(scheduler.take(30).unwrap().0, 30);
    }

    #[test]
    fn workers_bound_in_flight_frames_and_release_failed_jobs() {
        let scheduler = Scheduler::new(100, 4, false, 0, false);
        for p in 0..4 {
            assert_eq!(scheduler.next_job().unwrap().frame, p);
        }
        assert!(scheduler.claim_playback(&mut scheduler.lock()).is_none());
        scheduler.complete(2, 0, None);
        assert_eq!(scheduler.next_job().unwrap().frame, 4);
        scheduler.take(30);
        assert_eq!(scheduler.next_job().unwrap().frame, 30);
        scheduler.seek(60, false);
        assert!(!scheduler.complete(1, 0, Some(tree())));
        assert_eq!(scheduler.next_job().unwrap().frame, 60);
    }

    #[test]
    fn zero_prefetch_only_prepares_the_live_frame() {
        let scheduler = Scheduler::new(3, 0, false, 0, false);
        for p in 0..3 {
            scheduler.take(p);
            assert_eq!(scheduler.next_job().unwrap().frame as u64, p);
            assert!(scheduler.claim_playback(&mut scheduler.lock()).is_none());
            assert!(scheduler.complete(p, 0, Some(tree())));
            assert_eq!(scheduler.take(p).unwrap().0, p);
        }
        assert!(scheduler.claim_playback(&mut scheduler.lock()).is_none());
    }

    #[test]
    fn looping_buffer_uses_monotonic_positions_across_the_end() {
        let scheduler = Scheduler::new(3, 2, true, 0, false);
        scheduler.seek(2, true);
        for p in 2..4 {
            let job = scheduler.next_job().unwrap();
            assert_eq!(job.frame, p % 3);
            assert!(scheduler.complete(p as u64, 1, Some(tree())));
        }
        assert_eq!(scheduler.take(2).unwrap().0, 2);
        assert!(scheduler.seek_buffered(3, true));
        assert_eq!(scheduler.take(3).unwrap().0, 3);
        assert_eq!(scheduler.next_job().unwrap().frame, 1);
    }

    #[test]
    fn scrubbing_prepares_only_the_frame_under_the_pointer() {
        let scheduler = Scheduler::new(100, 4, false, 0, false);
        scheduler.set_scrubbing(true);
        scheduler.seek(10, false);
        assert_eq!(scheduler.next_job().unwrap().frame, 10);
        assert!(scheduler.claim_playback(&mut scheduler.lock()).is_none());
        assert!(scheduler.complete(10, 1, Some(tree())));
        assert_eq!(scheduler.take(10).unwrap().0, 10);
        assert!(scheduler.claim_playback(&mut scheduler.lock()).is_none());
        scheduler.set_scrubbing(false);
        assert_eq!(scheduler.next_job().unwrap().frame, 11);
    }

    #[test]
    fn thumbnails_wait_for_a_full_playback_buffer_and_stop_when_finished() {
        let scheduler = Scheduler::new(100, 3, false, 2, false);
        assert_eq!(scheduler.next_job().unwrap().frame, 0);
        scheduler.complete(0, 0, Some(tree()));
        scheduler.take(0).unwrap();
        let (sender, thumbnails) = std::sync::mpsc::channel();
        let scheduler = &scheduler;
        std::thread::scope(|scope| {
            // The channel closes when the filmstrip worker runs out of jobs.
            scope.spawn(move || {
                while let Some(job) = scheduler.next_thumbnail_job() {
                    sender.send(job.frame).unwrap();
                }
            });
            // Playback jobs come first while the buffer has room.
            for p in 1..=3 {
                assert_eq!(scheduler.next_job().unwrap().frame, p);
                if p < 3 {
                    assert!(thumbnails.try_recv().is_err());
                }
                assert!(scheduler.complete(p as u64, 0, Some(tree())));
            }
            assert_eq!(thumbnails.recv().unwrap(), 25);
            assert_eq!(thumbnails.recv().unwrap(), 75);
            assert!(thumbnails.recv().is_err());
        });
        assert!(scheduler.claim_playback(&mut scheduler.lock()).is_none());
        let stopped = Scheduler::new(100, 3, false, 2, false);
        stopped.shutdown();
        assert!(stopped.next_thumbnail_job().is_none());
    }
}
