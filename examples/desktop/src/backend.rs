// The window's render target: Metal on macOS, Vulkan elsewhere than on
// Apple's platforms, D3D12 on Windows, OpenGL ES on Linux, and WebGPU
// (through wgpu) everywhere, picked with --backend and switched in the
// controls. Without --backend, the map renders on the device that the
// library picks (`Device::new`). Each backend renders on a device of its own
// on the render thread so that the controls' overlay (overlay.rs) draws
// over each frame on that thread. On macOS both backends present to the
// window's one CAMetalLayer (metal_layer.rs). Elsewhere each makes its own
// surface of the window, which takes one target's frames at a time: the
// target that goes gives it up before the next one takes it.
//
// OpenGL ES is Linux's only: EGL is no system library on Windows, and macOS
// has neither it nor OpenGL ES.

#[cfg(not(target_os = "macos"))]
use std::sync::Arc;
use std::time::{Duration, Instant};

use mln_engine::target::{BackendType, DemandMode, Device, DeviceOptions, FrameDisposition, Surface, SurfaceOverlay};
use mln_engine::{Map, MapTarget, RenderMode};
use mln_style::bitmap::PremultipliedImage;
use mln_style::error::Error;
use mln_style::size::Size;

use crate::overlay::{Paint, SharedPaint};

/// A backend --backend names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    #[cfg(target_os = "macos")]
    Metal,
    #[cfg(not(target_vendor = "apple"))]
    Vulkan,
    #[cfg(windows)]
    D3d12,
    WebGpu,
    #[cfg(target_os = "linux")]
    OpenGl,
}

impl Kind {
    /// The backend of a --backend value.
    pub(crate) fn parse(name: &str) -> Result<Kind, String> {
        match name {
            #[cfg(target_os = "macos")]
            "metal" => Ok(Kind::Metal),
            #[cfg(not(target_vendor = "apple"))]
            "vulkan" => Ok(Kind::Vulkan),
            #[cfg(windows)]
            "d3d12" => Ok(Kind::D3d12),
            "webgpu" => Ok(Kind::WebGpu),
            #[cfg(target_os = "linux")]
            "opengl" => Ok(Kind::OpenGl),
            _ => Err(format!("Unknown backend '{name}' (available: {})", Kind::NAMES)),
        }
    }

    #[cfg(target_os = "macos")]
    const NAMES: &str = "metal, webgpu";
    #[cfg(target_os = "linux")]
    const NAMES: &str = "vulkan, opengl, webgpu";
    #[cfg(windows)]
    const NAMES: &str = "vulkan, d3d12, webgpu";
    #[cfg(all(not(target_vendor = "apple"), not(target_os = "linux"), not(windows)))]
    const NAMES: &str = "vulkan, webgpu";
    #[cfg(all(target_vendor = "apple", not(target_os = "macos")))]
    const NAMES: &str = "webgpu";

    /// The backends this platform has.
    pub(crate) const ALL: &[Kind] = &[
        #[cfg(target_os = "macos")]
        Kind::Metal,
        #[cfg(not(target_vendor = "apple"))]
        Kind::Vulkan,
        #[cfg(windows)]
        Kind::D3d12,
        #[cfg(target_os = "linux")]
        Kind::OpenGl,
        Kind::WebGpu,
    ];

    /// The backend after this one in `ALL`, around to the first.
    pub(crate) fn next(self) -> Kind {
        let index = Kind::ALL.iter().position(|&kind| kind == self).unwrap_or(0);
        Kind::ALL[(index + 1) % Kind::ALL.len()]
    }

    /// The backend's name in the controls.
    pub(crate) fn name(self) -> &'static str {
        match self {
            #[cfg(target_os = "macos")]
            Kind::Metal => "Metal",
            #[cfg(not(target_vendor = "apple"))]
            Kind::Vulkan => "Vulkan",
            #[cfg(windows)]
            Kind::D3d12 => "D3D12",
            Kind::WebGpu => "WebGPU",
            #[cfg(target_os = "linux")]
            Kind::OpenGl => "OpenGL ES",
        }
    }

    /// The kind of a device of `backend`, if the app renders with it.
    fn of(backend: BackendType) -> Option<Kind> {
        Kind::ALL.iter().copied().find(|kind| kind.backend_type() == backend)
    }

    fn backend_type(self) -> BackendType {
        match self {
            #[cfg(target_os = "macos")]
            Kind::Metal => BackendType::Metal,
            #[cfg(not(target_vendor = "apple"))]
            Kind::Vulkan => BackendType::Vulkan,
            #[cfg(windows)]
            Kind::D3d12 => BackendType::D3D12,
            Kind::WebGpu => BackendType::WebGPU,
            #[cfg(target_os = "linux")]
            Kind::OpenGl => BackendType::OpenGL,
        }
    }

    /// The overlay that paints the controls' `paint` over each frame.
    fn overlay(self, paint: SharedPaint) -> SurfaceOverlay {
        match self {
            #[cfg(target_os = "macos")]
            Kind::Metal => SurfaceOverlay::Metal(crate::metal_overlay::metal_overlay(paint)),
            #[cfg(not(target_vendor = "apple"))]
            Kind::Vulkan => SurfaceOverlay::Vulkan(crate::vulkan_overlay::vulkan_overlay(paint)),
            #[cfg(windows)]
            Kind::D3d12 => SurfaceOverlay::D3d12(crate::d3d12_overlay::d3d12_overlay(paint)),
            Kind::WebGpu => SurfaceOverlay::WebGpu(crate::webgpu_overlay::webgpu_overlay(paint)),
            #[cfg(target_os = "linux")]
            Kind::OpenGl => SurfaceOverlay::Gl(crate::gl_overlay::gl_overlay(paint)),
        }
    }
}

/// The device that the library picks when the host names no backend, and
/// its kind. Fails when the app has no overlay for its backend.
pub(crate) fn default_device() -> Result<(Kind, Device), Error> {
    let device = Device::new(DeviceOptions::default())?;
    let backend = device.backend();
    let kind = Kind::of(backend).ok_or_else(|| {
        Error::unsupported(format!(
            "The library picked {backend:?}, which this app doesn't render with (available: {})",
            Kind::NAMES
        ))
    })?;
    Ok((kind, device))
}

/// The window that sessions make their surfaces of, off the window's thread:
/// on Windows with the handles that the window's thread took
/// (`win32_window.rs`).
#[cfg(all(not(target_os = "macos"), not(windows)))]
pub(crate) type SessionWindow = Arc<winit::window::Window>;
#[cfg(windows)]
pub(crate) type SessionWindow = Arc<crate::win32_window::SurfaceWindow>;

/// Makes the window's surfaces: on macOS through the window's thread, which
/// makes the window's Metal layer and the wgpu surfaces of it, and elsewhere
/// from the window itself.
pub(crate) struct WindowSurfaces {
    #[cfg(target_os = "macos")]
    pub(crate) proxy: winit::event_loop::EventLoopProxy<crate::host::UserEvent>,
    #[cfg(not(target_os = "macos"))]
    pub(crate) window: SessionWindow,
    /// Whether the sessions present a frame per refresh of the display:
    /// off in benchmark mode, which measures frame times.
    pub(crate) cap_frame_rate: bool,
}

impl WindowSurfaces {
    /// A surface of the window that a session of `kind` on `device`
    /// presents to.
    #[cfg(target_os = "macos")]
    fn surface(&self, kind: Kind, device: &Device) -> Result<Surface, Error> {
        use std::sync::mpsc;

        use crate::host::UserEvent;

        let closed = || Error::cancelled("The window closed before it had a surface");
        match kind {
            Kind::Metal => {
                let (reply, layer) = mpsc::channel();
                self.proxy.send_event(UserEvent::MakeLayer(reply)).map_err(|_| closed())?;
                let layer = layer.recv().map_err(|_| closed())?.map_err(Error::failed)?;
                Ok(Surface::metal_layer(mln_mtl::Layer::new(layer.into_layer())))
            }
            Kind::WebGpu => {
                let Device::WebGpu(device) = device else {
                    return Err(Error::invalid_argument("A WebGPU surface needs a WebGPU device"));
                };
                let instance = device.instance().cloned().ok_or_else(|| Error::failed("The device has no instance"))?;
                let (reply, surface) = mpsc::channel();
                self.proxy.send_event(UserEvent::MakeSurface(instance, reply)).map_err(|_| closed())?;
                Ok(Surface::wgpu(surface.recv().map_err(|_| closed())?.map_err(Error::failed)?))
            }
        }
    }

    /// A surface of the window that a session of `kind` on `device`
    /// presents to.
    #[cfg(not(target_os = "macos"))]
    #[expect(clippy::unnecessary_wraps, reason = "macOS's surfaces come from the window's thread, which can fail")]
    fn surface(&self, kind: Kind, device: &Device) -> Result<Surface, Error> {
        let _ = (kind, device);
        Ok(Surface::window(Arc::clone(&self.window)))
    }
}

/// Attaches a surface target of `kind` to `map`, on `device` or a new device
/// of the backend, presenting to the window at `size` logical pixels with the
/// controls' `paint` over each frame.
pub(crate) fn attach_surface(
    map: &mut Map,
    kind: Kind,
    device: Option<Device>,
    surfaces: &WindowSurfaces,
    size: Size,
    paint: SharedPaint,
) -> Result<(), Error> {
    let device = match device {
        Some(device) => device,
        None => Device::with_backend(kind.backend_type(), DeviceOptions::default())?,
    };
    let mut surface = surfaces.surface(kind, &device)?;
    if !surfaces.cap_frame_rate {
        surface = surface.without_frame_rate_cap();
    }
    map.set_overlay(Some(kind.overlay(paint)));
    map.set_target(MapTarget::Surface { size, surface, device: Some(device) })
}

/// The GPU and how the map renders on it, for the status line. OpenGL names
/// its GPU only in a context, which the controls' overlay has.
pub(crate) fn adapter_name(kind: Kind, device: &Device, paint: &Paint) -> String {
    match device {
        Device::WebGpu(device) => {
            let info = device.adapter_info();
            format!("{} (wgpu {:?})", info.name, info.backend)
        }
        #[cfg(target_os = "macos")]
        Device::Metal(device) => format!("{} (Metal)", device.name()),
        #[cfg(not(target_vendor = "apple"))]
        Device::Vulkan(device) => format!("{} (Vulkan)", crate::vulkan_overlay::device_name(device)),
        #[cfg(windows)]
        Device::D3d12(device) => format!("{} (D3D12)", crate::d3d12_overlay::device_name(device)),
        _ => match &paint.renderer {
            Some(renderer) => format!("{renderer} ({})", kind.name()),
            None => kind.name().to_owned(),
        },
    }
}

/// Renders `map` at `size` logical pixels into an offscreen target on `device`
/// once everything it shows has loaded or `timeout` passed, reads the frame's
/// pixels, and detaches the offscreen target.
pub(crate) fn read_offscreen(
    map: &mut Map,
    device: Device,
    size: Size,
    timeout: Duration,
) -> Result<PremultipliedImage, Error> {
    map.set_target(MapTarget::Offscreen { size, device: Some(device) })?;
    let deadline = Instant::now() + timeout;
    // The first frame draws what the renderer has; subsequent iterations wait
    // for updates or label fades to settle.
    let mut mode = DemandMode::Force;
    loop {
        map.process_events();
        let result = match map.render(mode) {
            Ok(result) => result,
            Err(error) => {
                map.clear_target();
                return Err(error);
            }
        };
        if result.disposition == FrameDisposition::Rendered {
            // Labels fade in after the frame that has everything loaded.
            if result.mode == RenderMode::Full && !result.needs_repaint {
                break;
            }
            mode = DemandMode::IfChanged;
        }
        if Instant::now() >= deadline {
            break;
        }
        if !map.has_pending_update() {
            std::thread::sleep(Duration::from_millis(1));
        }
    }
    let image = map.read_pixels();
    map.clear_target();
    image
}
