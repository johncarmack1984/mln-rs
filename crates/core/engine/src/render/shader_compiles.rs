//! Where the renderer runs the compiles its backend starts ahead of the
//! draws: a style's shaders on the renderer's pool (`Gpu::prepare_shader`),
//! and a frame's new pipelines at once, before its passes
//! (`Gpu::prepare_pipeline`, [`run_now`]).

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use mln_gfx::gpu::CompileJob;

use crate::exec::pool::{Pool, TaskGroup};

/// Runs a renderer's shader compiles on its pool, in a lane of their own,
/// which shares the workers with the tiles' work, until the renderer goes:
/// a compile that hasn't started by then doesn't run, and leaves its shader
/// to the draw that makes it, if any.
pub(crate) struct ShaderCompiles {
    lane: TaskGroup,
    live: Arc<AtomicBool>,
}

impl ShaderCompiles {
    pub(crate) fn new(pool: &Pool) -> ShaderCompiles {
        ShaderCompiles { lane: TaskGroup::new(pool), live: Arc::new(AtomicBool::new(true)) }
    }

    /// Keeps the compiles that haven't started from running, as when the
    /// renderer goes: for a renderer whose GPU context went.
    pub(crate) fn cancel_queued(&mut self) {
        self.live.store(false, Ordering::Release);
        self.live = Arc::new(AtomicBool::new(true));
    }

    /// Runs `job` on the pool.
    pub(crate) fn spawn(&self, job: CompileJob) {
        let live = Arc::clone(&self.live);
        self.lane.spawn(move || {
            if live.load(Ordering::Acquire) {
                job();
            }
        });
    }
}

impl Drop for ShaderCompiles {
    fn drop(&mut self) {
        self.live.store(false, Ordering::Release);
    }
}

/// The most threads, besides the calling one, that [`run_now`] runs compiles
/// on: more only add contention once the driver's cache is warm.
#[cfg(not(target_family = "wasm"))]
const MAX_HELPERS: usize = 2;

/// Runs `job`, catching and logging any panic so its draw falls back to
/// compiling inline.
fn run_job(job: CompileJob) {
    if let Err(message) = crate::exec::panic::catch(job) {
        tracing::error!(
            target: crate::log_target::RENDER,
            %message,
            "A prepared compile job panicked; its draw compiles inline"
        );
    }
}

/// Runs `jobs` and returns once they're done: compiles that a frame needs
/// before its passes, such as its new pipelines'. Rather than queue them
/// behind the pool's tile work, they run at once on a dedicated persistent
/// display-priority pool of up to [`MAX_HELPERS`] threads plus the calling
/// thread. Reusing persistent workers avoids OS thread churn on cold frames
/// and avoids drivers that leak per-thread state on thread exit (such as the
/// Android emulator's `vulkan.ranchu.so` `QemuPipeStream`). Without threads,
/// as in the browser, they run on the calling thread.
pub(crate) fn run_now(jobs: Vec<CompileJob>) {
    #[cfg(not(target_family = "wasm"))]
    if jobs.len() > 1 {
        static HELPERS: std::sync::LazyLock<Pool> = std::sync::LazyLock::new(|| {
            let parallel = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
            // The render thread waits on these helpers before the frame's
            // passes, so they share its display priority.
            Pool::with_priority(
                parallel.saturating_sub(1).min(MAX_HELPERS),
                "mln-compile",
                crate::exec::thread::Priority::Display,
            )
        });
        if HELPERS.threads() > 0 && !HELPERS.is_worker() {
            let group = TaskGroup::new(&HELPERS);
            for job in jobs {
                group.spawn(move || run_job(job));
            }
            group.wait();
            return;
        }
    }
    for job in jobs {
        run_job(job);
    }
}

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use std::sync::Barrier;
    use std::sync::atomic::AtomicUsize;

    use super::*;

    #[test]
    fn run_now_completes_when_a_job_panics_and_under_concurrent_callers() {
        let completed = Arc::new(AtomicUsize::new(0));
        let start = Arc::new(Barrier::new(2));
        std::thread::scope(|scope| {
            for caller in 0..2 {
                let completed = Arc::clone(&completed);
                let start = Arc::clone(&start);
                scope.spawn(move || {
                    start.wait();
                    let jobs: Vec<CompileJob> = (0..4)
                        .map(|index| {
                            let completed = Arc::clone(&completed);
                            let job: CompileJob = Box::new(move || {
                                if caller == 0 && index == 1 {
                                    panic!("simulated compile failure");
                                }
                                completed.fetch_add(1, Ordering::Relaxed);
                            });
                            job
                        })
                        .collect();
                    run_now(jobs);
                });
            }
        });
        assert_eq!(completed.load(Ordering::Relaxed), 7);
    }
}
