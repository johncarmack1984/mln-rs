// The Windows DXGI shared textures of an exported ring on WGL, allocated as
// BGRA8 D3D11 textures with NT shared handles and registered into the
// renderer's WGL context through WGL_NV_DX_interop2.
//
// Each generation creates its own ID3D11Device on the WGL adapter's LUID and
// opens its own WGL interop device handle, so concurrent generations (such as
// across a resize while a frame is held, or multiple sessions on one WGL
// device) never call wglDXOpenDeviceNV twice on the same ID3D11Device.
//
// d3d11.dll and dxgi.dll load at run time so the library still loads on a
// Windows installation without them.

use std::ffi::c_void;
use std::os::windows::io::{FromRawHandle as _, OwnedHandle};
use std::sync::{Arc, OnceLock};

use glow::HasContext;
use mln_gfx::{Error, ExportKind, ExportedImage, ExportedRing, SharedHandle, Size, SyncKind, SyncKinds, SyncPlan};
use windows::Win32::Foundation::{HMODULE, LUID};
use windows::Win32::Graphics::Direct3D::{D3D_DRIVER_TYPE, D3D_DRIVER_TYPE_UNKNOWN, D3D_FEATURE_LEVEL};
use windows::Win32::Graphics::Direct3D11::{
    D3D11_BIND_RENDER_TARGET, D3D11_BIND_SHADER_RESOURCE, D3D11_QUERY_DESC, D3D11_QUERY_EVENT,
    D3D11_RESOURCE_MISC_SHARED, D3D11_RESOURCE_MISC_SHARED_NTHANDLE, D3D11_SDK_VERSION, D3D11_TEXTURE2D_DESC,
    D3D11_USAGE_DEFAULT, ID3D11Device, ID3D11DeviceContext, ID3D11Query, ID3D11Texture2D,
};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_SAMPLE_DESC};
use windows::Win32::Graphics::Dxgi::{
    DXGI_ADAPTER_FLAG_SOFTWARE, DXGI_SHARED_RESOURCE_READ, DXGI_SHARED_RESOURCE_WRITE, IDXGIAdapter1, IDXGIFactory4,
    IDXGIResource1,
};
use windows::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
use windows::core::{BOOL, GUID, HRESULT, Interface as _, PCWSTR, s, w};

use super::{
    PlatformBlit, PlatformExporter, PlatformGeneration, PlatformMemory, delete_framebuffer, delete_texture,
    framebuffer_of,
};
use crate::device::Device;
use crate::log_target;
use crate::state::State;
use crate::types::{Gl, TextureID};
use crate::wgl::{self, Loader};

/// The `DXGI_FORMAT` of the ring's textures, matching D3D12 and Vulkan.
const FORMAT: u32 = DXGI_FORMAT_B8G8R8A8_UNORM.0 as u32;
/// `WGL_ACCESS_READ_WRITE_NV` (`WGL_NV_DX_interop`).
const WGL_ACCESS_READ_WRITE_NV: u32 = 0x0001;
/// `GL_DEVICE_LUID_EXT` (`GL_EXT_memory_object`).
const GL_DEVICE_LUID_EXT: u32 = 0x9599;

type CreateFactory = unsafe extern "system" fn(riid: *const GUID, factory: *mut *mut c_void) -> HRESULT;
type CreateDevice = unsafe extern "system" fn(
    adapter: *mut c_void,
    driver_type: D3D_DRIVER_TYPE,
    software: HMODULE,
    flags: u32,
    feature_levels: *const D3D_FEATURE_LEVEL,
    feature_level_count: u32,
    sdk_version: u32,
    device: *mut *mut c_void,
    feature_level: *mut D3D_FEATURE_LEVEL,
    context: *mut *mut c_void,
) -> HRESULT;

type DxOpenDevice = unsafe extern "system" fn(dx_device: *mut c_void) -> *mut c_void;
type DxCloseDevice = unsafe extern "system" fn(interop_device: *mut c_void) -> i32;
type DxRegisterObject = unsafe extern "system" fn(
    interop_device: *mut c_void,
    dx_object: *mut c_void,
    name: u32,
    ty: u32,
    access: u32,
) -> *mut c_void;
type DxUnregisterObject = unsafe extern "system" fn(interop_device: *mut c_void, interop_object: *mut c_void) -> i32;
type DxLockObjects =
    unsafe extern "system" fn(interop_device: *mut c_void, count: i32, objects: *mut *mut c_void) -> i32;
type DxUnlockObjects =
    unsafe extern "system" fn(interop_device: *mut c_void, count: i32, objects: *mut *mut c_void) -> i32;
type GetUnsignedBytev = unsafe extern "system" fn(pname: u32, data: *mut u8);

struct D3dFunctions {
    create_factory: CreateFactory,
    create_device: CreateDevice,
}

fn d3d_functions() -> Result<&'static D3dFunctions, Error> {
    static FUNCTIONS: OnceLock<Option<D3dFunctions>> = OnceLock::new();
    FUNCTIONS
        .get_or_init(|| {
            // SAFETY: system DLLs whose initializers any process may run, and
            // functions matching these Win32 signatures.
            unsafe {
                let dxgi = LoadLibraryW(w!("dxgi.dll")).ok()?;
                let d3d11 = LoadLibraryW(w!("d3d11.dll")).ok()?;
                let create_factory = GetProcAddress(dxgi, s!("CreateDXGIFactory1"))?;
                let create_device = GetProcAddress(d3d11, s!("D3D11CreateDevice"))?;
                Some(D3dFunctions {
                    create_factory: std::mem::transmute::<unsafe extern "system" fn() -> isize, CreateFactory>(
                        create_factory,
                    ),
                    create_device: std::mem::transmute::<unsafe extern "system" fn() -> isize, CreateDevice>(
                        create_device,
                    ),
                })
            }
        })
        .as_ref()
        .ok_or_else(|| Error::unsupported("this Windows has no D3D11"))
}

/// The `WGL_NV_DX_interop2` entry points of a WGL share group.
#[derive(Clone, Copy)]
struct InteropFunctions {
    open_device: DxOpenDevice,
    close_device: DxCloseDevice,
    register_object: DxRegisterObject,
    unregister_object: DxUnregisterObject,
    lock_objects: DxLockObjects,
    unlock_objects: DxUnlockObjects,
}

impl InteropFunctions {
    fn load(loader: Option<Loader>) -> Option<InteropFunctions> {
        let lookup = |name: &str| wgl::proc_address(loader, name);
        // SAFETY: each symbol has its WGL_NV_DX_interop2 signature.
        unsafe {
            Some(InteropFunctions {
                open_device: std::mem::transmute::<*const c_void, DxOpenDevice>(lookup("wglDXOpenDeviceNV")?),
                close_device: std::mem::transmute::<*const c_void, DxCloseDevice>(lookup("wglDXCloseDeviceNV")?),
                register_object: std::mem::transmute::<*const c_void, DxRegisterObject>(lookup(
                    "wglDXRegisterObjectNV",
                )?),
                unregister_object: std::mem::transmute::<*const c_void, DxUnregisterObject>(lookup(
                    "wglDXUnregisterObjectNV",
                )?),
                lock_objects: std::mem::transmute::<*const c_void, DxLockObjects>(lookup("wglDXLockObjectsNV")?),
                unlock_objects: std::mem::transmute::<*const c_void, DxUnlockObjects>(lookup("wglDXUnlockObjectsNV")?),
            })
        }
    }

    fn open_device(self, d3d_device: &ID3D11Device) -> Option<*mut c_void> {
        // SAFETY: a WGL context is current and `d3d_device` is live.
        let handle = unsafe { (self.open_device)(d3d_device.as_raw()) };
        (!handle.is_null()).then_some(handle)
    }

    fn close_device(self, interop_device: *mut c_void) {
        // SAFETY: a WGL context is current and no registered objects remain.
        unsafe { (self.close_device)(interop_device) };
    }

    fn register_texture(
        self,
        interop_device: *mut c_void,
        texture: &ID3D11Texture2D,
        gl_name: u32,
    ) -> Option<*mut c_void> {
        // SAFETY: a WGL context is current, `interop_device` and `texture` are
        // live, and `gl_name` is a fresh GL texture name.
        let handle = unsafe {
            (self.register_object)(
                interop_device,
                texture.as_raw(),
                gl_name,
                glow::TEXTURE_2D,
                WGL_ACCESS_READ_WRITE_NV,
            )
        };
        (!handle.is_null()).then_some(handle)
    }

    fn unregister_object(self, interop_device: *mut c_void, interop_object: *mut c_void) {
        // SAFETY: a WGL context is current and the object is unlocked.
        unsafe { (self.unregister_object)(interop_device, interop_object) };
    }

    fn lock(self, interop_device: *mut c_void, mut interop_object: *mut c_void) -> bool {
        // SAFETY: a WGL context is current and `interop_object` is registered.
        unsafe { (self.lock_objects)(interop_device, 1, &raw mut interop_object) != 0 }
    }

    fn unlock(self, interop_device: *mut c_void, mut interop_object: *mut c_void) -> bool {
        // SAFETY: a WGL context is current and `interop_object` is locked.
        unsafe { (self.unlock_objects)(interop_device, 1, &raw mut interop_object) != 0 }
    }
}

/// The 8-byte DXGI adapter LUID reported by `GL_EXT_memory_object`, if the
/// current WGL context exposes it.
fn gl_device_luid(gl: &Gl, loader: Option<Loader>) -> Option<[u8; 8]> {
    let function = wgl::proc_address(loader, "glGetUnsignedBytevEXT")?;
    // SAFETY: a WGL context is current; clear sticky errors before querying.
    unsafe {
        while gl.get_error() != glow::NO_ERROR {}
        let get = std::mem::transmute::<*const c_void, GetUnsignedBytev>(function);
        let mut luid = [0u8; 8];
        get(GL_DEVICE_LUID_EXT, luid.as_mut_ptr());
        (gl.get_error() == glow::NO_ERROR && luid != [0u8; 8]).then_some(luid)
    }
}

fn dxgi_factory(functions: &D3dFunctions) -> Result<IDXGIFactory4, Error> {
    // SAFETY: plain DXGI factory creation.
    unsafe {
        let mut factory = std::ptr::null_mut();
        (functions.create_factory)(&IDXGIFactory4::IID, &raw mut factory)
            .ok()
            .map_err(|e| Error::unsupported(format!("DXGI has no factory: {e}")))?;
        Ok(IDXGIFactory4::from_raw(factory))
    }
}

fn luid_from_bytes([l0, l1, l2, l3, h0, h1, h2, h3]: [u8; 8]) -> LUID {
    LUID { LowPart: u32::from_le_bytes([l0, l1, l2, l3]), HighPart: i32::from_le_bytes([h0, h1, h2, h3]) }
}

/// Flushes and waits for a D3D11 device context to finish queued work on the GPU.
#[derive(Clone)]
struct D3d11Sync {
    context: ID3D11DeviceContext,
    query: ID3D11Query,
}

impl D3d11Sync {
    fn new(device: &ID3D11Device, context: ID3D11DeviceContext) -> Result<Self, Error> {
        let mut query = None;
        let done = D3D11_QUERY_DESC { Query: D3D11_QUERY_EVENT, MiscFlags: 0 };
        // SAFETY: plain D3D11 call on a live device with a local out pointer.
        unsafe { device.CreateQuery(&raw const done, Some(&raw mut query)) }
            .map_err(|e| Error::failed(format!("D3D11 can't make a query: {e}")))?;
        let query = query.ok_or_else(|| Error::failed("D3D11 made no query"))?;
        Ok(Self { context, query })
    }

    fn wait_idle(&self) -> Result<(), Error> {
        // SAFETY: live D3D11 immediate context and event query on its device.
        unsafe {
            self.context.End(&self.query);
            self.context.Flush();
            let mut finished = BOOL(0);
            while !finished.as_bool() {
                self.context
                    .GetData(&self.query, Some((&raw mut finished).cast()), size_of::<BOOL>() as u32, 0)
                    .map_err(|e| Error::failed(format!("Waiting for D3D11 failed: {e}")))?;
                std::thread::yield_now();
            }
        }
        Ok(())
    }
}

/// A D3D11 device on one DXGI adapter, owning one generation's shared textures.
struct TextureDevice {
    device: ID3D11Device,
    sync: D3d11Sync,
    luid: [u8; 8],
}

impl TextureDevice {
    fn on_adapter(functions: &D3dFunctions, adapter: &IDXGIAdapter1) -> Result<TextureDevice, Error> {
        // SAFETY: plain DXGI and D3D11 calls on live objects.
        unsafe {
            let desc = adapter.GetDesc1().map_err(|e| Error::failed(format!("IDXGIAdapter1::GetDesc1: {e}")))?;
            let mut luid = [0u8; 8];
            luid[..4].copy_from_slice(&desc.AdapterLuid.LowPart.to_le_bytes());
            luid[4..].copy_from_slice(&desc.AdapterLuid.HighPart.to_le_bytes());
            let (mut device, mut context) = (std::ptr::null_mut(), std::ptr::null_mut());
            (functions.create_device)(
                adapter.as_raw(),
                D3D_DRIVER_TYPE_UNKNOWN,
                HMODULE::default(),
                0,
                std::ptr::null(),
                0,
                D3D11_SDK_VERSION,
                &raw mut device,
                std::ptr::null_mut(),
                &raw mut context,
            )
            .ok()
            .map_err(|e| Error::failed(format!("D3D11CreateDevice failed: {e}")))?;
            let device = ID3D11Device::from_raw(device);
            let context = ID3D11DeviceContext::from_raw(context);
            let sync = D3d11Sync::new(&device, context)?;
            Ok(TextureDevice { device, sync, luid })
        }
    }

    fn on_luid(functions: &D3dFunctions, luid: [u8; 8]) -> Result<TextureDevice, Error> {
        let factory = dxgi_factory(functions)?;
        // SAFETY: plain DXGI query on the live factory.
        let adapter: IDXGIAdapter1 = unsafe { factory.EnumAdapterByLuid(luid_from_bytes(luid)) }
            .map_err(|e| Error::failed(format!("DXGI lost the WGL adapter: {e}")))?;
        Self::on_adapter(functions, &adapter)
    }

    /// A shared BGRA8 D3D11 texture of `size` pixels and its NT handle, once
    /// D3D11 has finished any initialization work on it.
    fn texture(&self, size: Size) -> Result<Memory, Error> {
        let description = D3D11_TEXTURE2D_DESC {
            Width: size.width,
            Height: size.height,
            MipLevels: 1,
            ArraySize: 1,
            Format: DXGI_FORMAT_B8G8R8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: (D3D11_BIND_RENDER_TARGET.0 | D3D11_BIND_SHADER_RESOURCE.0) as u32,
            CPUAccessFlags: 0,
            MiscFlags: (D3D11_RESOURCE_MISC_SHARED.0 | D3D11_RESOURCE_MISC_SHARED_NTHANDLE.0) as u32,
        };
        let native = |what: &'static str| move |e: windows::core::Error| Error::failed(format!("{what}: {e}"));
        // SAFETY: plain calls of the live device, with out pointers that they
        // fill.
        unsafe {
            let mut texture: Option<ID3D11Texture2D> = None;
            self.device
                .CreateTexture2D(&raw const description, None, Some(&raw mut texture))
                .map_err(native("D3D11 can't make a shared texture"))?;
            let texture = texture.ok_or_else(|| Error::failed("D3D11 made no texture"))?;
            let resource: IDXGIResource1 = texture.cast().map_err(native("The texture is no DXGI resource"))?;
            let handle = resource
                .CreateSharedHandle(None, (DXGI_SHARED_RESOURCE_READ | DXGI_SHARED_RESOURCE_WRITE).0, PCWSTR::null())
                .map_err(native("D3D11 can't share the texture"))?;
            let shared = Memory { texture, handle: SharedHandle::new(OwnedHandle::from_raw_handle(handle.0)) };
            // Flush any implicit driver initialization before WGL locks it.
            self.sync.wait_idle()?;
            Ok(shared)
        }
    }
}

fn candidate_adapters(functions: &D3dFunctions, preferred_luid: Option<[u8; 8]>) -> Result<Vec<IDXGIAdapter1>, Error> {
    let factory = dxgi_factory(functions)?;
    // SAFETY: plain DXGI enumeration on the live factory.
    unsafe {
        if let Some(luid) = preferred_luid
            && let Ok(adapter) = factory.EnumAdapterByLuid::<IDXGIAdapter1>(luid_from_bytes(luid))
        {
            return Ok(vec![adapter]);
        }
        let mut hardware = Vec::new();
        let mut software = Vec::new();
        for index in 0.. {
            let Ok(adapter) = factory.EnumAdapters1(index) else { break };
            if adapter.GetDesc1().is_ok_and(|desc| desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0) {
                software.push(adapter);
            } else {
                hardware.push(adapter);
            }
        }
        hardware.extend(software);
        Ok(hardware)
    }
}

/// A shared D3D11 texture and the NT handle that shares it.
pub(super) struct Memory {
    texture: ID3D11Texture2D,
    handle: SharedHandle,
}

/// No per-ring layout choices: DXGI shared textures are always BGRA8.
pub(super) struct Layout;

impl PlatformMemory<Layout> for Memory {
    fn exported(&self, _layout: &Layout) -> ExportedImage {
        ExportedImage::DxgiSharedTexture { handle: self.handle.clone(), format: FORMAT }
    }
}

/// The `WGL_NV_DX_interop2` entry points and DXGI adapter LUID probed on a WGL
/// device.
pub(crate) struct Exporter {
    interop: InteropFunctions,
    luid: [u8; 8],
}

// SAFETY: `InteropFunctions` holds plain function pointers and `luid` is plain
// data.
unsafe impl Send for Exporter {}
// SAFETY: as above.
unsafe impl Sync for Exporter {}

impl Exporter {
    /// Probes `device` for `WGL_NV_DX_interop2` + shared D3D11 NT handles on a
    /// matching DXGI adapter, returning `None` when the driver lacks support.
    pub(crate) fn probe(device: &Device) -> Option<Exporter> {
        let loader = device.wgl_group()?.loader();
        let functions = match d3d_functions() {
            Ok(functions) => functions,
            Err(error) => {
                tracing::info!(
                    target: log_target::GRAPHICS_BACKEND,
                    error = %error.message(),
                    "WGL shares no DXGI textures without D3D11"
                );
                return None;
            }
        };
        let (gl, mut platform) = match device.create_context() {
            Ok(context) => context,
            Err(error) => {
                tracing::info!(
                    target: log_target::GRAPHICS_BACKEND,
                    error = %error.message(),
                    "WGL made no probe context for DXGI export"
                );
                return None;
            }
        };
        platform.make_current();
        let result = Self::probe_current(&gl, loader, functions);
        platform.done_current();
        result
    }

    fn probe_current(gl: &Gl, loader: Option<Loader>, functions: &D3dFunctions) -> Option<Exporter> {
        let Some(interop) = InteropFunctions::load(loader) else {
            tracing::info!(target: log_target::GRAPHICS_BACKEND, "The WGL driver has no WGL_NV_DX_interop2");
            return None;
        };
        let preferred_luid = gl_device_luid(gl, loader);
        let adapters = match candidate_adapters(functions, preferred_luid) {
            Ok(adapters) => adapters,
            Err(error) => {
                tracing::info!(target: log_target::GRAPHICS_BACKEND, error = %error.message(), "DXGI found no adapters");
                return None;
            }
        };
        for adapter in adapters {
            let Ok(textures) = TextureDevice::on_adapter(functions, &adapter) else { continue };
            let Ok(sample) = textures.texture(Size::new(1, 1)) else { continue };
            let Some(interop_device) = interop.open_device(&textures.device) else { continue };
            let ok = probe_slot(gl, interop, interop_device, &sample.texture);
            interop.close_device(interop_device);
            drop(sample);
            if ok {
                return Some(Exporter { interop, luid: textures.luid });
            }
        }
        tracing::info!(
            target: log_target::GRAPHICS_BACKEND,
            "No DXGI adapter interoperates with the WGL context through WGL_NV_DX_interop2"
        );
        None
    }

    pub(crate) fn adapter_luid(&self) -> [u8; 8] {
        self.luid
    }
}

impl PlatformExporter for Exporter {
    type Layout = Layout;
    type Memory = Memory;
    type Generation = GenerationBackend;

    const KIND: ExportKind = ExportKind::DxgiSharedHandle;
    const EXPOSES_GL_TEXTURE: bool = false;

    fn layout(&self, ring: &ExportedRing) -> Result<Layout, Error> {
        if ring.keep_depth {
            return Err(Error::unsupported("a WGL exported ring keeps no depth"));
        }
        Ok(Layout)
    }

    fn sync_kinds(&self) -> SyncPlan {
        let kinds = SyncKinds::of(&[SyncKind::CpuComplete]);
        SyncPlan { producer: kinds, consumer: kinds }
    }

    fn begin_generation(self: &Arc<Self>) -> Result<GenerationBackend, Error> {
        let functions = d3d_functions()?;
        let textures = TextureDevice::on_luid(functions, self.luid)?;
        let interop_device =
            self.interop.open_device(&textures.device).ok_or_else(|| Error::failed("wglDXOpenDeviceNV failed"))?;
        Ok(GenerationBackend { interop: self.interop, textures, interop_device })
    }
}

fn probe_slot(gl: &Gl, interop: InteropFunctions, interop_device: *mut c_void, d3d_texture: &ID3D11Texture2D) -> bool {
    // SAFETY: a WGL context is current.
    let Ok(texture) = (unsafe { gl.create_texture() }) else {
        return false;
    };
    let Some(interop_object) = interop.register_texture(interop_device, d3d_texture, texture.0.get()) else {
        // SAFETY: the context is current and `texture` is live.
        unsafe { gl.delete_texture(texture) };
        return false;
    };
    let mut state = State::default();
    let complete = if interop.lock(interop_device, interop_object) {
        let framebuffer = framebuffer_of(gl, &mut state, texture);
        if let Ok(framebuffer) = framebuffer {
            delete_framebuffer(gl, &mut state, framebuffer);
        }
        let unlocked = interop.unlock(interop_device, interop_object);
        framebuffer.is_ok() && unlocked
    } else {
        false
    };
    interop.unregister_object(interop_device, interop_object);
    delete_texture(gl, &mut state, texture);
    complete
}

/// Per-generation D3D11 device and WGL interop handle.
pub(super) struct GenerationBackend {
    interop: InteropFunctions,
    textures: TextureDevice,
    interop_device: *mut c_void,
}

/// Handles for locking and unlocking a slot around the frame blit, and flushing
/// the owning D3D11 device so cross-device DXGI readers see the blitted pixels.
#[derive(Clone)]
pub(super) struct BlitBackend {
    interop: InteropFunctions,
    interop_device: *mut c_void,
    sync: D3d11Sync,
}

impl PlatformBlit for BlitBackend {
    type Slot = *mut c_void;
    const NEEDS_UNBIND: bool = true;

    fn lock(&self, slot: *mut c_void) -> bool {
        let ok = self.interop.lock(self.interop_device, slot);
        if !ok {
            tracing::error!(target: log_target::RENDER, "wglDXLockObjectsNV failed before exported blit");
        }
        ok
    }

    fn unlock(&self, slot: *mut c_void) -> bool {
        let ok = self.interop.unlock(self.interop_device, slot);
        if !ok {
            tracing::error!(target: log_target::RENDER, "wglDXUnlockObjectsNV failed after exported blit");
            return false;
        }
        // `wglDXUnlockObjectsNV` returns the texture to the owning D3D11 device
        // without necessarily flushing that D3D11 context; wait for D3D11 to
        // complete so another DXGI device sees the blitted frame immediately
        // under `SyncKind::CpuComplete`.
        if let Err(error) = self.sync.wait_idle() {
            tracing::error!(
                target: log_target::RENDER,
                error = %error.message(),
                "Flushing D3D11 after exported WGL blit failed"
            );
            return false;
        }
        true
    }
}

impl PlatformGeneration<Layout, Memory> for GenerationBackend {
    type Slot = *mut c_void;
    type Blit = BlitBackend;

    fn create_slot(
        &mut self,
        gl: &Gl,
        state: &mut State,
        _layout: &Layout,
        size: Size,
    ) -> Result<(Memory, *mut c_void, TextureID), Error> {
        let memory = self.textures.texture(size)?;
        // SAFETY: the context is current.
        let texture = unsafe { gl.create_texture() }.map_err(Error::failed)?;
        let Some(interop_object) = self.interop.register_texture(self.interop_device, &memory.texture, texture.0.get())
        else {
            delete_texture(gl, state, texture);
            return Err(Error::failed("wglDXRegisterObjectNV failed"));
        };
        Ok((memory, interop_object, texture))
    }

    fn lock_slot(&self, slot: *mut c_void) -> bool {
        self.interop.lock(self.interop_device, slot)
    }

    fn unlock_slot(&self, slot: *mut c_void) -> bool {
        self.interop.unlock(self.interop_device, slot)
    }

    fn delete_slot(&mut self, gl: &Gl, state: &mut State, slot: *mut c_void, texture: TextureID) {
        if !self.interop_device.is_null() {
            self.interop.unregister_object(self.interop_device, slot);
        }
        delete_texture(gl, state, texture);
    }

    fn close(&mut self) {
        if !self.interop_device.is_null() {
            self.interop.close_device(self.interop_device);
            self.interop_device = std::ptr::null_mut();
        }
    }

    fn blit_backend(&self) -> BlitBackend {
        BlitBackend { interop: self.interop, interop_device: self.interop_device, sync: self.textures.sync.clone() }
    }

    fn blit_slot(slot: *mut c_void) -> *mut c_void {
        slot
    }
}
