//! How several frames share the computer. Exports render many frames at the same time.

use std::sync::{Mutex, MutexGuard, PoisonError};

use crate::{Camera, Object, Scene};

/// A scene with more triangles than this takes hundreds of megabytes while it is prepared.
const LARGE: usize = 400_000;

fn triangles(scene: &Scene) -> usize {
    let count = |object: &Object| match object {
        Object::Mesh(mesh) => {
            let copies = mesh.instances.as_ref().map_or(1, |i| i.transforms.len());
            mesh.geometry.indices.len() / 3 * copies
        }
        _ => 0,
    };
    scene.nodes().map(|(_, node)| count(&node.object)).sum()
}

fn is_large(moments: &[(&Scene, &Camera)]) -> bool {
    moments.first().is_some_and(|(s, _)| triangles(s) > LARGE)
}

/// Large scenes are traced one after the other, so that they fit into the memory. They would
/// wait for the GPU anyway.
pub(crate) fn take(moments: &[(&Scene, &Camera)]) -> Option<MutexGuard<'static, ()>> {
    static TURN: Mutex<()> = Mutex::new(());
    is_large(moments).then(|| TURN.lock().unwrap_or_else(PoisonError::into_inner))
}

/// How many moments of a frame are prepared at the same time.
#[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
pub(crate) fn prepared(moments: &[(&Scene, &Camera)]) -> usize {
    if is_large(moments) { 1 } else { 4 }
}

/// Runs `work` with threads of its own. A thread of the common pool that waits for a part of its
/// work takes other work meanwhile. That can be another frame, which then waits for a lock that
/// the thread itself holds.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn apart<R: Send>(work: impl FnOnce() -> R + Send) -> R {
    use std::sync::OnceLock;
    static POOL: OnceLock<Option<rayon::ThreadPool>> = OnceLock::new();
    let pool = POOL.get_or_init(|| {
        rayon::ThreadPoolBuilder::new()
            .thread_name(|i| format!("path tracer {i}"))
            .build()
            .ok()
    });
    let Some(pool) = pool else {
        return work();
    };
    // `install` from a thread of another pool would let that thread take other work too.
    std::thread::scope(|scope| {
        let run = || {
            // The tables use all threads too, so they come before anything that needs them.
            static TABLES: std::sync::Once = std::sync::Once::new();
            TABLES.call_once(|| pool.install(super::bsdf::prepare_tables));
            pool.install(work)
        };
        let work = scope.spawn(run).join();
        work.unwrap_or_else(|panic| std::panic::resume_unwind(panic))
    })
}

#[cfg(target_arch = "wasm32")]
pub(crate) fn apart<R>(work: impl FnOnce() -> R) -> R {
    work()
}
