//! What the orchestrator drops on its workers, and that it waits for them.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::thread;

use super::orchestrator;
use crate::exec::pool::Pool;

/// Calls its function as it drops.
struct OnDrop<F: FnOnce()>(Option<F>);

impl<F: FnOnce()> Drop for OnDrop<F> {
    fn drop(&mut self) {
        if let Some(f) = self.0.take() {
            f();
        }
    }
}

#[test]
fn a_value_dropped_on_the_workers_drops_on_a_worker() {
    let orchestrator = orchestrator(&crate::tests::pool());
    let (sender, dropped_on) = mpsc::channel();
    orchestrator.drop_on_workers(OnDrop(Some(move || sender.send(thread::current().id()).unwrap())));
    assert_ne!(dropped_on.recv().unwrap(), thread::current().id());
}

/// The drop waits for a value that a worker drops, and drops one that no
/// worker took yet itself.
#[test]
fn the_orchestrator_waits_for_what_it_drops_on_workers() {
    let orchestrator = orchestrator(&Pool::new(1));
    // The pool's one worker drops the first value, which waits for the
    // second to drop.
    let (started, worker_started) = mpsc::channel();
    let (open, gate) = mpsc::channel();
    let worker_done = Arc::new(AtomicBool::new(false));
    let done = Arc::clone(&worker_done);
    orchestrator.drop_on_workers(OnDrop(Some(move || {
        started.send(()).unwrap();
        gate.recv().unwrap();
        done.store(true, Ordering::SeqCst);
    })));
    worker_started.recv().unwrap();
    let (sender, queued_dropped_on) = mpsc::channel();
    orchestrator.drop_on_workers(OnDrop(Some(move || {
        sender.send(thread::current().id()).unwrap();
        open.send(()).unwrap();
    })));

    drop(orchestrator);
    assert_eq!(queued_dropped_on.recv().unwrap(), thread::current().id(), "the drop dropped the queued value");
    assert!(worker_done.load(Ordering::SeqCst), "the drop waited for the worker's");
}

#[test]
fn a_still_image_waits_for_deferred_drops_before_finishing() {
    use mln_style::size::Size;

    use super::{TestRenderer, still, style_of, update_parameters};
    use crate::camera::ConstrainMode;
    use crate::camera::transform::Transform;
    use crate::map::MapMode;
    use crate::render::update_parameters::UpdateParameters;

    let pool = Pool::local();
    let mut renderer = TestRenderer::new(Size::new(64, 64), &pool);
    let dropped = Arc::new(AtomicBool::new(false));
    let flag = Arc::clone(&dropped);
    renderer.renderer.drop_on_workers(OnDrop(Some(move || flag.store(true, Ordering::SeqCst))));
    assert!(!dropped.load(Ordering::SeqCst), "deferred drop stays queued on the local pool");

    let mut transform = Transform::new(ConstrainMode::HeightOnly);
    transform.resize(Size::new(64, 64)).unwrap();
    let style = Arc::new(style_of(r#"{"version":8,"sources":{},"layers":[]}"#));
    let params = UpdateParameters {
        still_image: Some(still(1)),
        ..update_parameters(style, transform.view().clone(), MapMode::Static)
    };
    renderer.frame(&Arc::new(params));
    assert!(dropped.load(Ordering::SeqCst), "still image drained deferred drops before finishing");
}

#[test]
fn clear_data_and_native_lose_context_keep_tile_workers() {
    use mln_style::size::Size;

    use super::TestRenderer;
    use crate::RegistryBuilder;
    use crate::worker::worker_codec::{Encoded, RemoteWorkers, WorkerInstances};

    struct DropInstances {
        _guard: OnDrop<Box<dyn FnOnce()>>,
    }
    impl WorkerInstances for DropInstances {
        fn count(&self) -> usize {
            1
        }
        fn post(&mut self, _: usize, _: Encoded) {}
    }

    let pool = Pool::local();
    let mut renderer = TestRenderer::new(Size::new(64, 64), &pool);
    let dropped = Arc::new(AtomicBool::new(false));
    let flag = Arc::clone(&dropped);
    renderer.renderer.set_tile_workers(RemoteWorkers::new(RegistryBuilder::new().build(), move |_| {
        Box::new(DropInstances { _guard: OnDrop(Some(Box::new(move || flag.store(true, Ordering::SeqCst)))) })
    }));

    renderer.renderer.clear_data(&mut renderer.gpu);
    assert!(!dropped.load(Ordering::SeqCst), "clear_data must keep attached tile workers");

    renderer.renderer.lose_context();
    assert!(!dropped.load(Ordering::SeqCst), "native lose_context must not block joining tile worker threads");
}

#[rstest::rstest]
#[case::tear_down(true)]
#[case::lose_context(false)]
fn renderer_teardown_and_context_loss_release_gpu_image_frames(#[case] tear_down: bool) {
    use mln_gfx::gpu::TextureRegion;
    use mln_style::image::{StyleImage, StyleImageSource};
    use mln_style::size::Size;

    use super::{TestRenderer, style_of, update_parameters};
    use crate::camera::transform::Transform;
    use crate::image::{GpuImage, GpuImageSource, ImageFrame, ImageFrames};
    use crate::map::MapMode;
    use crate::render::update_parameters::UpdateParameters;

    struct StubImage;
    impl GpuImageSource for StubImage {}

    let pool = Pool::local();
    let mut test_renderer = TestRenderer::new(Size::new(64, 64), &pool);
    let mut transform = Transform::new(crate::camera::ConstrainMode::HeightOnly);
    transform.resize(Size::new(64, 64)).unwrap();

    let mut style = style_of(r#"{"version":8,"sources":{},"layers":[]}"#);
    style
        .apply(mln_style::Edit::AddImage(Arc::new(
            StyleImage::new(
                "badge".into(),
                StyleImageSource::Dynamic(Size::new(4, 4)),
                1.0,
                false,
                vec![],
                vec![],
                None,
                None,
                None,
            )
            .unwrap(),
        )))
        .unwrap();

    let source = GpuImage::new(StubImage);
    let weak = source.downgrade();
    let frame = Arc::new(ImageFrame::texture(source, TextureRegion { x: 0, y: 0, size: mln_gfx::Size::new(4, 4) }));
    let frames = Arc::new(ImageFrames::from_iter([("badge".into(), frame)]));
    let params = Arc::new(UpdateParameters {
        image_frames: frames,
        ..update_parameters(Arc::new(style), transform.view().clone(), MapMode::Continuous)
    });

    test_renderer.frame(&params);
    drop(params);
    assert!(weak.upgrade().is_some(), "renderer keeps the latest dynamic frame while active");

    if tear_down {
        drop(test_renderer);
        assert!(weak.upgrade().is_none(), "tear_down must release all GPU image references");
    } else {
        test_renderer.renderer.lose_context();
        assert!(weak.upgrade().is_none(), "lose_context must release all GPU image references");
    }
}
