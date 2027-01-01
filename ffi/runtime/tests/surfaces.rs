// Surface sessions without a display: what a session does when its window
// has no surface to give, and what an offscreen session refuses. A window
// that presents frames is in surfaces_window.rs, which needs a display.

use mln_gfx::window::raw_window_handle::{DisplayHandle, HandleError, HasDisplayHandle, HasWindowHandle, WindowHandle};
use mln_runtime::{AttachOptions, Driver, ErrorKind, RenderSessionState, RenderTarget, Reply, ServiceOutcome, Surface};
use mln_style::size::Size;

use crate::support::{map, offscreen, runtime, start, wait};

const SIZE: Size = Size { width: 64, height: 64 };

/// A window whose handles are gone, as after the platform destroyed it.
struct GoneWindow;

impl HasWindowHandle for GoneWindow {
    fn window_handle(&self) -> Result<WindowHandle<'_>, HandleError> {
        Err(HandleError::Unavailable)
    }
}

impl HasDisplayHandle for GoneWindow {
    fn display_handle(&self) -> Result<DisplayHandle<'_>, HandleError> {
        Err(HandleError::Unavailable)
    }
}

fn gone_window() -> RenderTarget {
    RenderTarget::Surface { size: SIZE, surface: Surface::window(GoneWindow), device: None }
}

#[test]
fn a_surface_session_without_a_surface_fails_and_frees_its_map() {
    let runtime = runtime();
    let map = map(&runtime);
    let attached = start(|r| map.attach_target(gone_window(), AttachOptions::default(), r));
    let capabilities = map.render_capabilities().unwrap();
    assert!(capabilities.presentation);
    assert!(!capabilities.readback);
    let error = attached.wait().unwrap_err();
    // Without a GPU the session can't get as far as the window.
    assert!(matches!(error.kind(), ErrorKind::Failed | ErrorKind::Unsupported), "{error:?}");
    let snapshot = map.render_snapshot().unwrap().unwrap();
    assert_eq!(RenderSessionState::Failed, snapshot.state);
    assert_eq!(Some(error.clone()), snapshot.failure);
    assert!(!snapshot.has_target);
    assert_eq!(error, map.release_target(Reply::ignore()).unwrap_err());

    wait(|r| map.detach_target(r));
    let attached = start(|r| map.attach_target(gone_window(), AttachOptions::default(), r));
    assert!(attached.wait().is_err());
    wait(|r| map.release(r));
}

#[test]
fn a_caller_driven_surface_session_fails_in_its_first_service() {
    let runtime = runtime();
    let map = map(&runtime);
    let options = AttachOptions { driver: Driver::CallerThread, ..AttachOptions::default() };
    let attached = start(|r| map.attach_target(gone_window(), options, r));
    let driver = map.take_driver_work().unwrap();
    assert_eq!(RenderSessionState::Attaching, map.render_snapshot().unwrap().unwrap().state);
    driver.service().unwrap();
    assert!(attached.wait().is_err());
    assert_eq!(RenderSessionState::Failed, map.render_snapshot().unwrap().unwrap().state);
    // A failed caller-driven target is abandoned when the map is released.
    wait(|r| map.release(r));
    assert_eq!(ServiceOutcome::Ended, driver.service().unwrap());
}

#[test]
fn an_offscreen_session_keeps_its_target() {
    let runtime = runtime();
    let map = map(&runtime);
    wait(|r| map.attach_target(offscreen(SIZE), AttachOptions::default(), r));
    assert!(!map.render_capabilities().unwrap().presentation);
    assert_eq!(ErrorKind::Unsupported, map.release_target(Reply::ignore()).unwrap_err().kind());
    let replaced = map.set_surface(SIZE, Surface::window(GoneWindow), Reply::ignore()).unwrap_err();
    assert_eq!(ErrorKind::Unsupported, replaced.kind());
    assert!(map.render_snapshot().unwrap().unwrap().has_target);
    wait(|r| map.release(r));
}

#[test]
fn attach_rejects_an_empty_surface() {
    let runtime = runtime();
    let map = map(&runtime);
    let target = RenderTarget::Surface { size: Size::new(0, 64), surface: Surface::window(GoneWindow), device: None };
    assert_eq!(
        ErrorKind::InvalidArgument,
        map.attach_target(target, AttachOptions::default(), Reply::ignore()).unwrap_err().kind()
    );
}

#[test]
fn an_oversized_attachment_leaves_the_map_free() {
    let runtime = runtime();
    let map = map(&runtime);
    wait(|r| map.resize(mln_engine::camera::LogicalExtent::new(SIZE, 2.0), r));
    let target = offscreen(Size::new(u32::MAX, 64));
    assert_eq!(
        ErrorKind::InvalidArgument,
        map.attach_target(target, AttachOptions::default(), Reply::ignore()).unwrap_err().kind()
    );
    assert!(map.render_snapshot().unwrap().is_none());
}
