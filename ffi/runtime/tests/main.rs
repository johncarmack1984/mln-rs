// The integration tests, in one binary rather than one per file: each binary
// links the renderer and every backend, which makes many large ones.

mod support;

// The runtime's threads, commands, events and resources, through maps that
// draw nothing. CI's backend jobs leave them out (.config/nextest.toml's
// `backend` profile), since no backend runs them: a test that draws belongs
// outside it.
mod actor;
mod devices;
// Continuous maps that the tests draw as a display does, on a held clock.
mod display;
mod driver;
mod exported;
mod failures;
// Rings and surfaces of the backends that report a frame's depth.
#[cfg(any(has_native_webgpu, has_vulkan, all(has_native_gl, target_os = "linux")))]
mod frame_depth;
mod gestures;
// A layer that draws with the backend's own commands, which the frame lends it.
mod lent_commands;
// Sessions that a frame pacer demands frames of.
mod pacing;
mod placement;
mod sessions;
mod surfaces;
mod surfaces_win32;
mod surfaces_window;
mod teardown;
#[cfg(feature = "video")]
mod video_sources;
