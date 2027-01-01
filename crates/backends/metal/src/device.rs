// The GPU and command queue that Metal renderers share.
use std::ffi::c_void;
use std::sync::{Arc, OnceLock};

use mln_gfx::{Error, ExportKinds, PowerPreference};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLCommandQueue, MTLCreateSystemDefaultDevice, MTLDevice};

use crate::Id;

/// A Metal device and the command queue that renderers on any thread
/// submit to: the library's, or the host's. Clones share them.
#[derive(Clone, Debug)]
pub struct Device {
    device: Id<dyn MTLDevice>,
    queue: Id<dyn MTLCommandQueue>,
    /// Whether the queue is the host's, which the host submits to too.
    host_queue: bool,
    /// The kinds that the device has exported an image of, probed once.
    export_kinds: Arc<OnceLock<ExportKinds>>,
    /// Why the device was lost, once Metal rejected a command buffer of it.
    lost: Arc<OnceLock<String>>,
}

impl Device {
    /// The library's device: the GPU at `adapter_index` in
    /// `MTLCopyAllDevices` order on macOS, or the system's default GPU when
    /// `None`, with a command queue of its own. It logs the GPU it is on.
    ///
    /// Fails with [`ErrorKind::NotFound`](mln_gfx::ErrorKind) when there is
    /// no GPU at `adapter_index`, with
    /// [`ErrorKind::Unsupported`](mln_gfx::ErrorKind) when there is no
    /// Metal device, and with [`ErrorKind::Failed`](mln_gfx::ErrorKind)
    /// when the device makes no command queue.
    pub fn new(adapter_index: Option<usize>) -> Result<Device, Error> {
        let device = match adapter_index {
            None => return Self::with_power_preference(PowerPreference::Default),
            Some(index) => {
                #[cfg(target_os = "macos")]
                let devices = objc2_metal::MTLCopyAllDevices().to_vec();
                #[cfg(not(target_os = "macos"))]
                let devices: Vec<_> = MTLCreateSystemDefaultDevice().into_iter().collect();
                let count = devices.len();
                devices
                    .into_iter()
                    .nth(index)
                    .ok_or_else(|| Error::not_found(format!("adapter_index {index} is past the {count} GPUs")))?
            }
        };
        Self::library(device)
    }

    /// The library's device. On macOS, it is on the first GPU in
    /// `MTLCopyAllDevices` order that is low-power (`isLowPower`) for
    /// [`PowerPreference::LowPower`], or that isn't for
    /// [`PowerPreference::HighPerformance`]. Otherwise, and on other
    /// platforms, it is on the system's default GPU. Fails as
    /// [`new`](Self::new) does.
    pub fn with_power_preference(preference: PowerPreference) -> Result<Device, Error> {
        #[cfg(target_os = "macos")]
        let preferred = match preference {
            PowerPreference::Default => None,
            PowerPreference::LowPower => {
                objc2_metal::MTLCopyAllDevices().to_vec().into_iter().find(|device| device.isLowPower())
            }
            PowerPreference::HighPerformance => {
                objc2_metal::MTLCopyAllDevices().to_vec().into_iter().find(|device| !device.isLowPower())
            }
        };
        #[cfg(not(target_os = "macos"))]
        let preferred = {
            let _ = preference;
            None
        };
        let device = match preferred {
            Some(device) => device,
            None => MTLCreateSystemDefaultDevice().ok_or_else(|| Error::unsupported("No Metal device"))?,
        };
        Self::library(device)
    }

    /// The library's device on `device`, with a command queue of its own.
    fn library(device: Id<dyn MTLDevice>) -> Result<Device, Error> {
        let queue = device.newCommandQueue().ok_or_else(|| Error::failed("Failed to create a Metal command queue"))?;
        Ok(Device { device, queue, host_queue: false, export_kinds: Arc::default(), lost: Arc::default() })
    }

    /// The host's device and command queue, or a queue of the device's own
    /// when `queue` is null.
    ///
    /// Fails with [`ErrorKind::InvalidArgument`](mln_gfx::ErrorKind) for a
    /// null device, and with [`ErrorKind::Failed`](mln_gfx::ErrorKind) when
    /// the device makes no command queue.
    ///
    /// # Safety
    ///
    /// `device` is null or an `id<MTLDevice>`, and `queue` null or an
    /// `id<MTLCommandQueue>` of it. The device retains both.
    pub unsafe fn from_raw(device: *mut c_void, queue: *mut c_void) -> Result<Device, Error> {
        // SAFETY: the caller's contract: live objects of these protocols.
        let device: Id<dyn MTLDevice> = unsafe { Retained::retain(device.cast()) }
            .ok_or_else(|| Error::invalid_argument("the Metal device must not be null"))?;
        // SAFETY: as above.
        if let Some(queue) = unsafe { Retained::retain(queue.cast()) } {
            Ok(Device { device, queue, host_queue: true, export_kinds: Arc::default(), lost: Arc::default() })
        } else {
            let queue =
                device.newCommandQueue().ok_or_else(|| Error::failed("Failed to create a Metal command queue"))?;
            Ok(Device { device, queue, host_queue: false, export_kinds: Arc::default(), lost: Arc::default() })
        }
    }

    /// Whether the queue is the host's, so that frames handed to the host can
    /// be ordered by the queue alone.
    pub(crate) fn has_host_queue(&self) -> bool {
        self.host_queue
    }

    #[must_use]
    pub fn device(&self) -> &Retained<ProtocolObject<dyn MTLDevice>> {
        &self.device
    }

    #[must_use]
    pub(crate) fn queue(&self) -> &Id<dyn MTLCommandQueue> {
        &self.queue
    }

    /// The kinds of exported ring that sessions on the device share their
    /// images in: those it exported an image of, once, when first asked.
    pub(crate) fn export_kinds(&self) -> ExportKinds {
        *self.export_kinds.get_or_init(|| crate::exported_target::probe(self))
    }

    /// Why the device was lost, once Metal rejected a command buffer of it,
    /// as iOS does for one committed while the app is in the background:
    /// what it would have uploaded is gone, so nothing renders on the device
    /// again.
    #[must_use]
    pub fn lost(&self) -> Option<&str> {
        self.lost.get().map(String::as_str)
    }

    /// Where a command buffer's completed handler records that Metal
    /// rejected it.
    pub(crate) fn loss(&self) -> Arc<OnceLock<String>> {
        Arc::clone(&self.lost)
    }

    /// The name of the GPU.
    #[must_use]
    pub fn name(&self) -> String {
        self.device.name().to_string()
    }
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;

    #[test]
    fn a_power_preference_picks_a_gpu_of_its_kind_or_else_the_default_one() {
        let all = objc2_metal::MTLCopyAllDevices().to_vec();
        let default = MTLCreateSystemDefaultDevice().unwrap().registryID();
        for (preference, low_power) in [(PowerPreference::LowPower, true), (PowerPreference::HighPerformance, false)] {
            let picked = Device::with_power_preference(preference).unwrap().device;
            if all.iter().any(|device| device.isLowPower() == low_power) {
                assert_eq!(picked.isLowPower(), low_power, "{preference:?}");
            } else {
                assert_eq!(picked.registryID(), default, "{preference:?}");
            }
        }
    }
}
