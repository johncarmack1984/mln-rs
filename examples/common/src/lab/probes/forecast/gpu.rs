//! Renders all 18 animated weather icons plus a seamlessly tileable ocean wave
//! pattern into one shared GPU texture sheet on whichever backend the map uses.

use mln_engine::Map;
use mln_engine::image::{GpuImage, ImageFrame};
use mln_gfx::Size;
use mln_gfx::gpu::TextureRegion;

#[cfg(all(feature = "d3d12", target_os = "windows"))]
mod d3d12;
#[cfg(all(feature = "gl", not(target_family = "wasm")))]
mod gl_native;
#[cfg(all(feature = "metal", target_os = "macos"))]
mod metal;
#[cfg(all(
    feature = "vulkan",
    not(any(all(target_vendor = "apple", not(target_os = "macos")), target_family = "wasm"))
))]
mod vulkan;
#[cfg(all(feature = "gl", target_family = "wasm"))]
mod webgl;
#[cfg(all(feature = "webgpu", target_family = "wasm"))]
mod webgpu_wasm;
#[cfg(all(feature = "webgpu", not(target_family = "wasm")))]
mod wgpu_backend;

pub(super) const SIDE: u32 = 128;
pub(super) const COLS: u32 = 5;
pub(super) const ROWS: u32 = 4;
pub(super) const SHEET_WIDTH: u32 = COLS * SIDE;
pub(super) const SHEET_HEIGHT: u32 = ROWS * SIDE;
pub(super) const PATTERN_CELL: usize = 18;

const _: () =
    assert!(PATTERN_CELL < (COLS * ROWS) as usize && SHEET_WIDTH == COLS * SIDE && SHEET_HEIGHT == ROWS * SIDE);

pub(super) struct Painter {
    inner: BackendPainter,
}

enum BackendPainter {
    #[cfg(all(feature = "metal", target_os = "macos"))]
    Metal(Box<metal::Painter>),
    #[cfg(all(feature = "webgpu", not(target_family = "wasm")))]
    Wgpu(Box<wgpu_backend::Painter>),
    #[cfg(all(feature = "webgpu", target_family = "wasm"))]
    WebGpu(Box<webgpu_wasm::Painter>),
    #[cfg(all(feature = "gl", target_family = "wasm"))]
    WebGl(Box<webgl::Painter>),
    #[cfg(all(feature = "gl", not(target_family = "wasm")))]
    Gl(Box<gl_native::Painter>),
    #[cfg(all(
        feature = "vulkan",
        not(any(all(target_vendor = "apple", not(target_os = "macos")), target_family = "wasm"))
    ))]
    Vulkan(Box<vulkan::Painter>),
    #[cfg(all(feature = "d3d12", target_os = "windows"))]
    D3d12(Box<d3d12::Painter>),
    #[cfg(not(any(
        all(feature = "metal", target_os = "macos"),
        feature = "webgpu",
        feature = "gl",
        all(
            feature = "vulkan",
            not(any(all(target_vendor = "apple", not(target_os = "macos")), target_family = "wasm"))
        ),
        all(feature = "d3d12", target_os = "windows"),
    )))]
    #[expect(dead_code, reason = "inhabits BackendPainter when built without backend features")]
    Disabled,
}

impl Painter {
    /// Creates a GPU sheet painter matching `map`'s attached backend, or `None`
    /// when `map` has no GPU target (such as a headless unit test).
    pub(super) fn new(map: &Map) -> Option<Self> {
        let device = map.device()?;
        let inner = match device {
            #[cfg(all(feature = "metal", target_os = "macos"))]
            mln_engine::target::Device::Metal(dev) => Some(BackendPainter::Metal(Box::new(metal::Painter::new(dev)?))),
            #[cfg(all(feature = "webgpu", not(target_family = "wasm")))]
            mln_engine::target::Device::WebGpu(dev) => {
                Some(BackendPainter::Wgpu(Box::new(wgpu_backend::Painter::new(dev))))
            }
            #[cfg(all(feature = "webgpu", target_family = "wasm"))]
            mln_engine::target::Device::WebGpu(dev) => {
                Some(BackendPainter::WebGpu(Box::new(webgpu_wasm::Painter::new(dev)?)))
            }
            #[cfg(all(feature = "gl", target_family = "wasm"))]
            mln_engine::target::Device::WebGl { .. } => {
                let mln_engine::target::BackendRef::Gl(backend) = map.backend()? else { return None };
                Some(BackendPainter::WebGl(Box::new(webgl::Painter::new(backend)?)))
            }
            #[cfg(all(feature = "gl", not(target_family = "wasm")))]
            mln_engine::target::Device::Gl(dev) => Some(BackendPainter::Gl(Box::new(gl_native::Painter::new(dev)?))),
            #[cfg(all(
                feature = "vulkan",
                not(any(all(target_vendor = "apple", not(target_os = "macos")), target_family = "wasm"))
            ))]
            mln_engine::target::Device::Vulkan(dev) => {
                Some(BackendPainter::Vulkan(Box::new(vulkan::Painter::new(dev)?)))
            }
            #[cfg(all(feature = "d3d12", target_os = "windows"))]
            mln_engine::target::Device::D3d12(dev) => Some(BackendPainter::D3d12(Box::new(d3d12::Painter::new(dev)?))),
            _ => None,
        }?;
        Some(Self { inner })
    }

    pub(super) fn matches(&self, map: &Map) -> bool {
        let Some(device) = map.device() else { return false };
        match (&self.inner, device) {
            #[cfg(all(feature = "metal", target_os = "macos"))]
            (BackendPainter::Metal(p), mln_engine::target::Device::Metal(dev)) => p.matches(dev),
            #[cfg(all(feature = "webgpu", not(target_family = "wasm")))]
            (BackendPainter::Wgpu(p), mln_engine::target::Device::WebGpu(dev)) => p.matches(dev),
            #[cfg(all(feature = "webgpu", target_family = "wasm"))]
            (BackendPainter::WebGpu(p), mln_engine::target::Device::WebGpu(dev)) => p.matches(dev),
            #[cfg(all(feature = "gl", target_family = "wasm"))]
            (BackendPainter::WebGl(p), mln_engine::target::Device::WebGl { .. }) => {
                matches!(map.backend(), Some(mln_engine::target::BackendRef::Gl(b)) if p.matches(b))
            }
            #[cfg(all(feature = "gl", not(target_family = "wasm")))]
            (BackendPainter::Gl(p), mln_engine::target::Device::Gl(dev)) => p.matches(dev),
            #[cfg(all(
                feature = "vulkan",
                not(any(all(target_vendor = "apple", not(target_os = "macos")), target_family = "wasm"))
            ))]
            (BackendPainter::Vulkan(p), mln_engine::target::Device::Vulkan(dev)) => p.matches(dev),
            #[cfg(all(feature = "d3d12", target_os = "windows"))]
            (BackendPainter::D3d12(p), mln_engine::target::Device::D3d12(dev)) => p.matches(dev),
            _ => false,
        }
    }

    fn render_source(&mut self, map: &Map, seconds: f32) -> Option<GpuImage> {
        let _ = (map, seconds);
        match &mut self.inner {
            #[cfg(all(feature = "metal", target_os = "macos"))]
            BackendPainter::Metal(p) => p.render(seconds),
            #[cfg(all(feature = "webgpu", not(target_family = "wasm")))]
            BackendPainter::Wgpu(p) => p.render(seconds),
            #[cfg(all(feature = "webgpu", target_family = "wasm"))]
            BackendPainter::WebGpu(p) => p.render(seconds),
            #[cfg(all(feature = "gl", target_family = "wasm"))]
            BackendPainter::WebGl(p) => {
                let mln_engine::target::BackendRef::Gl(backend) = map.backend()? else { return None };
                p.render(backend, seconds)
            }
            #[cfg(all(feature = "gl", not(target_family = "wasm")))]
            BackendPainter::Gl(p) => p.render(seconds),
            #[cfg(all(
                feature = "vulkan",
                not(any(all(target_vendor = "apple", not(target_os = "macos")), target_family = "wasm"))
            ))]
            BackendPainter::Vulkan(p) => p.render(seconds),
            #[cfg(all(feature = "d3d12", target_os = "windows"))]
            BackendPainter::D3d12(p) => p.render(seconds),
            #[cfg(not(any(
                all(feature = "metal", target_os = "macos"),
                feature = "webgpu",
                feature = "gl",
                all(
                    feature = "vulkan",
                    not(any(all(target_vendor = "apple", not(target_os = "macos")), target_family = "wasm"))
                ),
                all(feature = "d3d12", target_os = "windows"),
            )))]
            BackendPainter::Disabled => None,
        }
    }

    /// Renders all cells of the sheet for `seconds` and returns one
    /// [`ImageFrame`] per icon ID plus the animated water pattern, all sharing
    /// the same [`GpuImage`].
    pub(super) fn render_frames<'a>(
        &mut self,
        map: &Map,
        ids: &'a [String],
        pattern_id: &'a str,
        seconds: f32,
    ) -> Option<Vec<(&'a str, ImageFrame)>> {
        let source = self.render_source(map, seconds)?;
        let cell = |i: usize| TextureRegion {
            x: (i as u32 % COLS) * SIDE,
            y: (i as u32 / COLS) * SIDE,
            size: Size::new(SIDE, SIDE),
        };
        let mut frames = Vec::with_capacity(ids.len() + 1);
        for (i, id) in ids.iter().enumerate() {
            frames.push((id.as_str(), ImageFrame::texture(source.clone(), cell(i))));
        }
        frames.push((pattern_id, ImageFrame::texture(source, cell(PATTERN_CELL))));
        Some(frames)
    }
}
