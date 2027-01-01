//! The D3D12 device and its direct queue, which backends on any thread
//! share.

use std::ffi::c_void;
use std::sync::{Arc, OnceLock};

use mln_gfx::gpu::{FixedState, GpuError, ShaderKey, TargetFormats, VertexBufferLayout};
use mln_gfx::util_hash::HashMap;
use mln_gfx::{Error, ExportKinds, PowerPreference};
use parking_lot::Mutex;
use windows::Win32::Foundation::LUID;
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
use windows::Win32::Graphics::Direct3D12::{
    D3D_SHADER_MODEL_6_0, D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_DESC, D3D12_DRED_ENABLEMENT_FORCED_ON,
    D3D12_FEATURE_DATA_SHADER_MODEL, D3D12_FEATURE_SHADER_MODEL, D3D12_MESSAGE_CALLBACK_FLAG_NONE,
    D3D12_MESSAGE_CATEGORY, D3D12_MESSAGE_ID, D3D12_MESSAGE_SEVERITY, D3D12_MESSAGE_SEVERITY_CORRUPTION,
    D3D12_MESSAGE_SEVERITY_ERROR, D3D12CreateDevice, D3D12GetDebugInterface, ID3D12CommandQueue, ID3D12Debug,
    ID3D12Debug1, ID3D12Device, ID3D12DeviceRemovedExtendedData, ID3D12DeviceRemovedExtendedDataSettings,
    ID3D12InfoQueue, ID3D12InfoQueue1, ID3D12PipelineState, ID3D12RootSignature,
};
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory2, DXGI_ADAPTER_FLAG_SOFTWARE, DXGI_CREATE_FACTORY_DEBUG, DXGI_CREATE_FACTORY_FLAGS,
    DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, DXGI_GPU_PREFERENCE_MINIMUM_POWER, IDXGIAdapter1, IDXGIFactory4,
    IDXGIFactory6,
};
use windows::core::{Interface, PCSTR};

use crate::root_signature;
use crate::shaders::ShaderCompiler;

/// What `MLN_D3D12_VALIDATION` asks for: `abort` enables D3D12's debug layer
/// with GPU-based validation and DRED, prints the first error to stderr, and
/// aborts the process.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Validation {
    Off,
    Abort,
}

impl Validation {
    fn from_env() -> Validation {
        match std::env::var("MLN_D3D12_VALIDATION").as_deref() {
            Ok("abort") => Validation::Abort,
            _ => Validation::Off,
        }
    }
}

/// The pipeline states of a device, by what made them: the program and its
/// defines, the vertex buffers' layouts, the fixed state and the formats.
pub(crate) type PipelineKey = (ShaderKey, Vec<VertexBufferLayout>, FixedState, TargetFormats);

struct Shared {
    device: ID3D12Device,
    queue: ID3D12CommandQueue,
    /// The factory that found the adapter, which makes swap chains.
    factory: IDXGIFactory4,
    /// The adapter's name and whether it rasterizes on the CPU, as WARP
    /// does.
    name: String,
    software: bool,
    /// The root signature of every pipeline on the device.
    root_signature: ID3D12RootSignature,
    /// The pipeline states that the device's backends made, which the next
    /// backend to need one takes: a renderer for each map makes the same.
    pipelines: Mutex<HashMap<PipelineKey, ID3D12PipelineState>>,
    /// The kinds of exported ring that the device shares textures in, found
    /// when first asked for.
    export_kinds: OnceLock<ExportKinds>,
}

/// A D3D12 device on one adapter, and its direct queue. Clones share them.
#[derive(Clone)]
pub struct Device {
    shared: Arc<Shared>,
}

impl std::fmt::Debug for Device {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Device").field("adapter", &self.shared.name).finish_non_exhaustive()
    }
}

/// How [`Device::create`] picks its adapter.
#[derive(Clone, Copy)]
enum Selector {
    /// An index into the hardware adapters in DXGI's order, then WARP.
    Index(usize),
    /// The first adapter that makes a device, in the order [`adapters`]
    /// gives for the preference.
    Preferred(PowerPreference),
    Luid([u8; 8]),
}

fn native(what: &str) -> impl Fn(windows::core::Error) -> Error + '_ {
    move |error| Error::failed(format!("{what}: {error}"))
}

impl Device {
    /// A device on the hardware adapter at `adapter_index` in DXGI's order,
    /// where WARP follows the hardware ones, or with `None` on the first
    /// adapter that makes one.
    ///
    /// Fails with [`ErrorKind::Unsupported`](mln_gfx::ErrorKind) where
    /// there is no D3D12 device of feature level 11.0 and shader model 6.0,
    /// or no DXC (`dxcompiler.dll`) to compile its shaders, with
    /// [`ErrorKind::NotFound`](mln_gfx::ErrorKind) when there is no adapter
    /// at `adapter_index`, and with [`ErrorKind::Failed`](mln_gfx::ErrorKind)
    /// when a D3D12 call fails.
    pub fn new(adapter_index: Option<usize>) -> Result<Device, Error> {
        Self::create(adapter_index.map_or(Selector::Preferred(PowerPreference::Default), Selector::Index))
    }

    /// A device on the first adapter that makes one: for
    /// [`PowerPreference::LowPower`] or
    /// [`PowerPreference::HighPerformance`], in the order that DXGI gives for
    /// that preference (`EnumAdapterByGpuPreference`), which follows the
    /// user's graphics settings; otherwise in DXGI's order. WARP comes last.
    /// Fails as [`new`](Self::new) does.
    pub fn with_power_preference(preference: PowerPreference) -> Result<Device, Error> {
        Self::create(Selector::Preferred(preference))
    }

    /// A device on the adapter of `luid`, its 8 bytes as Vulkan's
    /// `deviceLUID` has them. Fails as [`new`](Self::new) does.
    pub fn with_luid(luid: [u8; 8]) -> Result<Device, Error> {
        Self::create(Selector::Luid(luid))
    }

    fn create(selector: Selector) -> Result<Device, Error> {
        // DXC compiles every shader; without it the device draws nothing.
        ShaderCompiler::new().map_err(|error| Error::unsupported(error.to_string()))?;
        let mut validation = Validation::from_env();
        if validation != Validation::Off {
            let mut debug: Option<ID3D12Debug> = None;
            // SAFETY: plain calls, before any device is made.
            unsafe {
                if D3D12GetDebugInterface(&raw mut debug).is_ok()
                    && let Some(debug) = debug
                {
                    debug.EnableDebugLayer();
                    if let Ok(debug) = debug.cast::<ID3D12Debug1>() {
                        debug.SetEnableGPUBasedValidation(true);
                    }
                    let mut dred: Option<ID3D12DeviceRemovedExtendedDataSettings> = None;
                    if D3D12GetDebugInterface(&raw mut dred).is_ok()
                        && let Some(dred) = dred
                    {
                        dred.SetAutoBreadcrumbsEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
                        dred.SetPageFaultEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
                    }
                } else {
                    validation = Validation::Off;
                }
            }
        }
        let flags =
            if validation == Validation::Off { DXGI_CREATE_FACTORY_FLAGS(0) } else { DXGI_CREATE_FACTORY_DEBUG };
        // SAFETY: plain calls.
        let factory: IDXGIFactory4 = unsafe { CreateDXGIFactory2(flags) }.map_err(native("CreateDXGIFactory2"))?;
        let (adapter, device) = match selector {
            Selector::Luid(luid) => {
                let luid = LUID {
                    LowPart: u32::from_le_bytes([luid[0], luid[1], luid[2], luid[3]]),
                    HighPart: i32::from_le_bytes([luid[4], luid[5], luid[6], luid[7]]),
                };
                // SAFETY: plain calls.
                let adapter: IDXGIAdapter1 = unsafe { factory.EnumAdapterByLuid(luid) }
                    .map_err(|_| Error::not_found("no DXGI adapter has the LUID"))?;
                let device = create_device(&adapter)?;
                (adapter, device)
            }
            Selector::Index(index) => {
                let adapter = adapters(&factory, PowerPreference::Default)
                    .into_iter()
                    .nth(index)
                    .ok_or_else(|| Error::not_found(format!("no D3D12 adapter at index {index}")))?;
                let device = create_device(&adapter)?;
                (adapter, device)
            }
            Selector::Preferred(preference) => {
                let mut error = Error::unsupported("there is no DXGI adapter");
                let mut found = None;
                for adapter in adapters(&factory, preference) {
                    match create_device(&adapter) {
                        Ok(device) => {
                            found = Some((adapter, device));
                            break;
                        }
                        Err(e) => error = e,
                    }
                }
                found.ok_or(error)?
            }
        };
        if validation == Validation::Abort {
            abort_on_validation_error(&device);
        }
        let queue_desc = D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() };
        // SAFETY: plain calls.
        let queue: ID3D12CommandQueue =
            unsafe { device.CreateCommandQueue(&raw const queue_desc) }.map_err(native("CreateCommandQueue"))?;
        Self::finish(device, queue, factory, &adapter)
    }

    /// The host's `device` and direct `queue` on it, which the device keeps
    /// references to. The debug layer is the host's to turn on.
    ///
    /// Fails with [`ErrorKind::Unsupported`](mln_gfx::ErrorKind) for a
    /// device that runs no shader model 6.0, a queue that isn't a direct
    /// queue of the device, or without DXC (`dxcompiler.dll`), and with
    /// [`ErrorKind::Failed`](mln_gfx::ErrorKind) when a D3D12 or DXGI call
    /// fails.
    pub fn wrap(device: ID3D12Device, queue: ID3D12CommandQueue) -> Result<Device, Error> {
        ShaderCompiler::new().map_err(|error| Error::unsupported(error.to_string()))?;
        check_shader_model(&device)?;
        // SAFETY: plain queries.
        let (queue_desc, queue_device) = unsafe {
            let mut owner: Option<ID3D12Device> = None;
            let _ = queue.GetDevice(&raw mut owner);
            (queue.GetDesc(), owner)
        };
        if queue_device.as_ref() != Some(&device) || queue_desc.Type != D3D12_COMMAND_LIST_TYPE_DIRECT {
            return Err(Error::unsupported("a D3D12 device's queue is a direct queue of the device"));
        }
        // SAFETY: plain calls.
        let factory: IDXGIFactory4 =
            unsafe { CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)) }.map_err(native("CreateDXGIFactory2"))?;
        // SAFETY: plain calls.
        let adapter: IDXGIAdapter1 = unsafe { factory.EnumAdapterByLuid(device.GetAdapterLuid()) }
            .map_err(native("finding the device's DXGI adapter"))?;
        Self::finish(device, queue, factory, &adapter)
    }

    /// A device on `adapter`, with its root signature.
    fn finish(
        device: ID3D12Device,
        queue: ID3D12CommandQueue,
        factory: IDXGIFactory4,
        adapter: &IDXGIAdapter1,
    ) -> Result<Device, Error> {
        // SAFETY: plain calls.
        let desc = unsafe { adapter.GetDesc1() }.map_err(native("IDXGIAdapter1::GetDesc1"))?;
        let name_len = desc.Description.iter().position(|&c| c == 0).unwrap_or(desc.Description.len());
        let name = String::from_utf16_lossy(&desc.Description[..name_len]);
        let software = desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0;
        let root_signature = root_signature::create(&device).map_err(|error| Error::failed(error.to_string()))?;
        Ok(Device {
            shared: Arc::new(Shared {
                device,
                queue,
                factory,
                name,
                software,
                root_signature,
                pipelines: Mutex::default(),
                export_kinds: OnceLock::new(),
            }),
        })
    }

    /// The device.
    #[must_use]
    pub fn device(&self) -> &ID3D12Device {
        &self.shared.device
    }

    /// The direct queue that backends on the device submit to.
    #[must_use]
    pub fn queue(&self) -> &ID3D12CommandQueue {
        &self.shared.queue
    }

    /// The adapter's name.
    #[must_use]
    pub fn adapter_name(&self) -> &str {
        &self.shared.name
    }

    /// The adapter's 8-byte LUID, as Vulkan's `deviceLUID` has it and
    /// [`with_luid`](Self::with_luid) takes it.
    #[must_use]
    pub fn adapter_luid(&self) -> [u8; 8] {
        // SAFETY: a plain query.
        let luid = unsafe { self.shared.device.GetAdapterLuid() };
        let mut bytes = [0; 8];
        bytes[..4].copy_from_slice(&luid.LowPart.to_le_bytes());
        bytes[4..].copy_from_slice(&luid.HighPart.to_le_bytes());
        bytes
    }

    /// Whether the adapter rasterizes on the CPU, as WARP does.
    #[must_use]
    pub fn is_software(&self) -> bool {
        self.shared.software
    }
}

/// The hardware adapters in the order DXGI gives for `preference`, then
/// WARP. A factory without `EnumAdapterByGpuPreference`, from before
/// Windows 10 1803, gives its plain order.
fn adapters(factory: &IDXGIFactory4, preference: PowerPreference) -> Vec<IDXGIAdapter1> {
    let by_preference = match preference {
        PowerPreference::Default => None,
        PowerPreference::LowPower => Some(DXGI_GPU_PREFERENCE_MINIMUM_POWER),
        PowerPreference::HighPerformance => Some(DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE),
    }
    .and_then(|preference| Some((factory.cast::<IDXGIFactory6>().ok()?, preference)));
    let mut adapters = Vec::new();
    // SAFETY: plain calls.
    unsafe {
        for index in 0.. {
            let adapter = match &by_preference {
                Some((factory, preference)) => factory.EnumAdapterByGpuPreference::<IDXGIAdapter1>(index, *preference),
                None => factory.EnumAdapters1(index),
            };
            let Ok(adapter) = adapter else { break };
            let software = adapter.GetDesc1().is_ok_and(|desc| desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0);
            if !software {
                adapters.push(adapter);
            }
        }
        if let Ok(warp) = factory.EnumWarpAdapter::<IDXGIAdapter1>() {
            adapters.push(warp);
        }
    }
    adapters
}

/// A device of feature level 11.0 on `adapter` that runs shader model 6.0.
fn create_device(adapter: &IDXGIAdapter1) -> Result<ID3D12Device, Error> {
    let mut device: Option<ID3D12Device> = None;
    // SAFETY: plain calls.
    unsafe { D3D12CreateDevice(adapter, D3D_FEATURE_LEVEL_11_0, &raw mut device) }
        .map_err(|error| Error::unsupported(format!("D3D12CreateDevice: {error}")))?;
    let device = device.ok_or_else(|| Error::unsupported("D3D12CreateDevice made no device"))?;
    check_shader_model(&device)?;
    Ok(device)
}

/// Fails with `Unsupported` for a device that runs no shader model 6.0.
fn check_shader_model(device: &ID3D12Device) -> Result<(), Error> {
    let mut model = D3D12_FEATURE_DATA_SHADER_MODEL { HighestShaderModel: D3D_SHADER_MODEL_6_0 };
    // SAFETY: the data is of the feature's type and size.
    let supported = unsafe {
        device.CheckFeatureSupport(
            D3D12_FEATURE_SHADER_MODEL,
            (&raw mut model).cast(),
            size_of::<D3D12_FEATURE_DATA_SHADER_MODEL>() as u32,
        )
    }
    .is_ok();
    if !supported || model.HighestShaderModel.0 < D3D_SHADER_MODEL_6_0.0 {
        return Err(Error::unsupported("the D3D12 device runs no shader model 6.0"));
    }
    Ok(())
}

impl Device {
    /// Why the device was removed, with the address of the page fault that
    /// DRED recorded, if any; `None` while it works.
    #[must_use]
    pub fn removed_reason(&self) -> Option<String> {
        // SAFETY: plain queries.
        unsafe {
            let error = self.shared.device.GetDeviceRemovedReason().err()?;
            let fault = self
                .shared
                .device
                .cast::<ID3D12DeviceRemovedExtendedData>()
                .and_then(|dred| dred.GetPageFaultAllocationOutput())
                .ok()
                .filter(|output| output.PageFaultVA != 0)
                .map_or_else(String::new, |output| format!(", a page fault at {:#x}", output.PageFaultVA));
            Some(format!("the D3D12 device was removed: {error}{fault}"))
        }
    }
}

/// Aborts the process on the first D3D12 debug-layer error or corruption,
/// writing the message to stderr. Without `ID3D12InfoQueue1`, breaks in the
/// debugger via `ID3D12InfoQueue`.
fn abort_on_validation_error(device: &ID3D12Device) {
    unsafe extern "system" fn message(
        _: D3D12_MESSAGE_CATEGORY,
        severity: D3D12_MESSAGE_SEVERITY,
        _: D3D12_MESSAGE_ID,
        description: PCSTR,
        _: *mut c_void,
    ) {
        if !matches!(severity, D3D12_MESSAGE_SEVERITY_CORRUPTION | D3D12_MESSAGE_SEVERITY_ERROR) {
            return;
        }
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            use std::io::Write as _;
            // SAFETY: the debug layer passes a valid NUL-terminated string or null.
            let text = unsafe {
                (!description.is_null())
                    .then(|| std::ffi::CStr::from_ptr(description.0.cast()))
                    .map_or_default(|s| s.to_string_lossy().into_owned())
            };
            let _ = writeln!(std::io::stderr(), "D3D12 validation error: {text}");
            std::process::abort();
        }));
    }
    // SAFETY: the callback takes the arguments the debug layer passes.
    unsafe {
        if let Ok(queue) = device.cast::<ID3D12InfoQueue1>() {
            let mut cookie = 0;
            if queue
                .RegisterMessageCallback(
                    Some(message),
                    D3D12_MESSAGE_CALLBACK_FLAG_NONE,
                    std::ptr::null_mut(),
                    &raw mut cookie,
                )
                .is_ok()
            {
                return;
            }
        }
        if let Ok(queue) = device.cast::<ID3D12InfoQueue>() {
            let _ = queue.SetBreakOnSeverity(D3D12_MESSAGE_SEVERITY_ERROR, true);
            let _ = queue.SetBreakOnSeverity(D3D12_MESSAGE_SEVERITY_CORRUPTION, true);
        }
    }
}

impl Device {
    /// The kinds of exported ring that sessions on the device share their
    /// textures in: DXGI shared handles, once the device has shared one.
    #[must_use]
    pub fn export_kinds(&self) -> ExportKinds {
        *self.shared.export_kinds.get_or_init(|| crate::exported_target::probe(&self.shared.device))
    }

    /// The DXGI factory of the device's adapter.
    pub(crate) fn factory(&self) -> &IDXGIFactory4 {
        &self.shared.factory
    }

    /// The root signature of every pipeline on the device.
    pub(crate) fn root_signature(&self) -> &ID3D12RootSignature {
        &self.shared.root_signature
    }

    /// Whether the device already has a pipeline state for `key`.
    pub(crate) fn has_pipeline(&self, key: &PipelineKey) -> bool {
        self.shared.pipelines.lock().contains_key(key)
    }

    /// The pipeline state of `key` that a backend on the device made, or
    /// the one `create` makes.
    pub(crate) fn pipeline(
        &self,
        key: PipelineKey,
        create: impl FnOnce() -> Result<ID3D12PipelineState, GpuError>,
    ) -> Result<ID3D12PipelineState, GpuError> {
        if let Some(pipeline) = self.shared.pipelines.lock().get(&key) {
            return Ok(pipeline.clone());
        }
        let pipeline = create()?;
        self.shared.pipelines.lock().insert(key, pipeline.clone());
        Ok(pipeline)
    }
}
