//! How several frames share the computer. Exports render many frames at the same time.

use std::collections::HashSet;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use crate::{Camera, Object, Scene};

/// A scene with more triangles than this takes hundreds of megabytes while it is prepared.
const LARGE: usize = 400_000;

/// The triangles that have to be in the memory. On the GPU, copies share theirs.
fn triangles(scene: &Scene, gpu: bool) -> usize {
    let mut seen = HashSet::new();
    let mut count = |object: &Object| match object {
        Object::Mesh(mesh) => {
            let copies = mesh.instances.as_ref().map_or(1, |i| i.transforms.len());
            let triangles = mesh.geometry.triangle_count();
            if !gpu {
                triangles * copies
            } else if seen.insert(Arc::as_ptr(&mesh.geometry)) {
                triangles + copies
            } else {
                copies
            }
        }
        _ => 0,
    };
    scene.nodes().map(|(_, node)| count(&node.object)).sum()
}

fn is_large(moments: &[(&Scene, &Camera)], gpu: bool) -> bool {
    moments
        .first()
        .is_some_and(|(s, _)| triangles(s, gpu) > LARGE)
}

/// Large scenes are traced one after the other, so that they fit into the memory. They would
/// wait for the GPU anyway.
pub(crate) fn take(moments: &[(&Scene, &Camera)], gpu: bool) -> Option<MutexGuard<'static, ()>> {
    static TURN: Mutex<()> = Mutex::new(());
    is_large(moments, gpu).then(|| TURN.lock().unwrap_or_else(PoisonError::into_inner))
}

/// How many moments of a frame are prepared at the same time.
#[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
pub(crate) fn prepared(moments: &[(&Scene, &Camera)]) -> usize {
    if is_large(moments, true) { 1 } else { 4 }
}

// Frames hold locks: that of the GPU, that of the denoiser, and their place in a shot. A thread of
// a pool that waits for a part of its work takes other work meanwhile. If that is another frame,
// it waits for a lock that the thread itself holds, forever. So there is one rule here: what takes
// locks runs on a thread outside of all pools, see `apart`, and only parts that take none run on
// many threads, see `on_all`.

/// Runs `work`, which may take locks, outside of all thread pools.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn apart<R: Send>(work: impl FnOnce() -> R + Send) -> R {
    if rayon::current_thread_index().is_none() {
        return work();
    }
    std::thread::scope(|scope| {
        let work = scope.spawn(work).join();
        work.unwrap_or_else(|panic| std::panic::resume_unwind(panic))
    })
}

/// Runs `part` with a pool of its own, so that it goes on also when all threads of the common pool
/// wait for frames. It must not take a lock that is held while other parts run.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn on_all<R: Send>(part: impl FnOnce() -> R + Send) -> R {
    use std::sync::OnceLock;
    static POOL: OnceLock<Option<rayon::ThreadPool>> = OnceLock::new();
    let pool = POOL.get_or_init(|| {
        rayon::ThreadPoolBuilder::new()
            .thread_name(|i| format!("path tracer {i}"))
            .build()
            .ok()
    });
    match pool {
        // A thread of another pool would take other work while it waits here.
        Some(pool) if pool.current_thread_index().is_none() => apart(|| pool.install(part)),
        _ => part(),
    }
}

#[cfg(target_arch = "wasm32")]
pub(crate) fn apart<R>(work: impl FnOnce() -> R) -> R {
    work()
}

#[cfg(target_arch = "wasm32")]
pub(crate) fn on_all<R>(part: impl FnOnce() -> R) -> R {
    part()
}
