//! Windows network reachability via the Win32 IP Helper API (`iphlpapi.dll`).
//!
//! Uses `NotifyRouteChange2` and `NotifyIpInterfaceChange` to avoid COM
//! apartment / message-pump requirements and NCSI active internet probes.
//! A worker thread registers for them, probes the initial state, and cancels
//! them when it stops; callbacks only signal it, and it debounces bursts and
//! snapshots `GetIfTable2` + `GetIpForwardTable2` outside the IP Helper
//! callback lock.

#![expect(unsafe_code, reason = "Win32 IP Helper API (iphlpapi.dll) is the FFI here")]

use std::ffi::c_void;
use std::ptr::null_mut;
use std::slice;
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::Duration;

use parking_lot::{Condvar, Mutex};
use windows_sys::Win32::Foundation::{HANDLE, NO_ERROR};
use windows_sys::Win32::NetworkManagement::IpHelper::{
    CancelMibChangeNotify2, FreeMibTable, GetIfTable2, GetIpForwardTable2, IF_TYPE_SOFTWARE_LOOPBACK, MIB_IF_TABLE2,
    MIB_IPFORWARD_ROW2, MIB_IPFORWARD_TABLE2, MIB_IPINTERFACE_ROW, MIB_NOTIFICATION_TYPE, NotifyIpInterfaceChange,
    NotifyRouteChange2,
};
use windows_sys::Win32::NetworkManagement::Ndis::IfOperStatusUp;
use windows_sys::Win32::Networking::WinSock::AF_UNSPEC;

use crate::exec::{panic, thread};
use crate::storage::network_monitor::{MonitorCallback, PlatformMonitor};
use crate::storage::network_status::Status;

const DEBOUNCE: Duration = Duration::from_millis(50);

struct WakeState {
    control: Mutex<WorkerControl>,
    condvar: Condvar,
}

#[derive(Default)]
struct WorkerControl {
    dirty: bool,
    stop: bool,
}

impl WakeState {
    fn new() -> Self {
        Self { control: Mutex::new(WorkerControl::default()), condvar: Condvar::new() }
    }

    fn mark_dirty(&self) {
        self.control.lock().dirty = true;
        self.condvar.notify_one();
    }

    fn stop(&self) {
        self.control.lock().stop = true;
        self.condvar.notify_all();
    }
}

unsafe extern "system" fn on_route_change(
    caller_context: *const c_void,
    _row: *const MIB_IPFORWARD_ROW2,
    _notification_type: MIB_NOTIFICATION_TYPE,
) {
    let _ = panic::catch(|| {
        if !caller_context.is_null() {
            // SAFETY: `caller_context` is an `Arc<WakeState>` kept alive until
            // `CancelMibChangeNotify2` returns in `run_worker`.
            let state = unsafe { &*caller_context.cast::<WakeState>() };
            state.mark_dirty();
        }
    });
}

unsafe extern "system" fn on_interface_change(
    caller_context: *const c_void,
    _row: *const MIB_IPINTERFACE_ROW,
    _notification_type: MIB_NOTIFICATION_TYPE,
) {
    let _ = panic::catch(|| {
        if !caller_context.is_null() {
            // SAFETY: `caller_context` is an `Arc<WakeState>` kept alive until
            // `CancelMibChangeNotify2` returns in `run_worker`.
            let state = unsafe { &*caller_context.cast::<WakeState>() };
            state.mark_dirty();
        }
    });
}

/// The worker that registers for IP Helper notifications, reports what they
/// change, and cancels them when it stops, so that starting and stopping the
/// monitor never waits for IP Helper.
struct WindowsMonitor {
    wake: Arc<WakeState>,
    worker: Option<JoinHandle<()>>,
}

impl PlatformMonitor for WindowsMonitor {
    fn is_alive(&self) -> bool {
        self.worker.as_ref().is_some_and(|worker| !worker.is_finished())
    }
}

impl Drop for WindowsMonitor {
    fn drop(&mut self) {
        self.wake.stop();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

pub(super) fn start(callback: MonitorCallback) -> Option<Box<dyn PlatformMonitor>> {
    let wake = Arc::new(WakeState::new());
    let worker_wake = Arc::clone(&wake);
    let worker = thread::spawn("NetworkMonitor", move || run_worker(&worker_wake, &callback)).ok()?;
    Some(Box::new(WindowsMonitor { wake, worker: Some(worker) }))
}

/// Registers for route and interface changes, reports the initial state, and
/// reports each burst of changes until `wake` stops, then cancels the
/// registrations.
fn run_worker(wake: &Arc<WakeState>, callback: &MonitorCallback) {
    let callback_ctx = Arc::into_raw(Arc::clone(wake));

    let mut route_handle: HANDLE = null_mut();
    // SAFETY: `callback_ctx` stays valid until `CancelMibChangeNotify2` returns.
    let route_err = unsafe {
        NotifyRouteChange2(AF_UNSPEC, Some(on_route_change), callback_ctx.cast(), false, &raw mut route_handle)
    };
    if route_err != NO_ERROR {
        // SAFETY: `NotifyRouteChange2` failed, so reclaim `callback_ctx`.
        unsafe { drop(Arc::from_raw(callback_ctx)) };
        return;
    }

    let mut iface_handle: HANDLE = null_mut();
    // SAFETY: `callback_ctx` stays valid until `CancelMibChangeNotify2` returns.
    let iface_err = unsafe {
        NotifyIpInterfaceChange(AF_UNSPEC, Some(on_interface_change), callback_ctx.cast(), false, &raw mut iface_handle)
    };
    if iface_err != NO_ERROR {
        // SAFETY: cancel `route_handle` before reclaiming `callback_ctx`.
        unsafe {
            let _ = CancelMibChangeNotify2(route_handle);
            drop(Arc::from_raw(callback_ctx));
        }
        return;
    }

    // Probe the initial state, which Wine reports here even where it stubs
    // the Notify* callbacks.
    if let Some(online) = has_default_route() {
        callback(if online { Status::Online } else { Status::Offline }, false);
    }

    report_changes(wake, callback);

    // `CancelMibChangeNotify2` waits for any in-flight callback to return, so
    // `callback_ctx` is unused after both return.
    // SAFETY: both handles were registered above and are cancelled once.
    unsafe {
        let _ = CancelMibChangeNotify2(route_handle);
        let _ = CancelMibChangeNotify2(iface_handle);
        // SAFETY: pairs with `Arc::into_raw` above.
        drop(Arc::from_raw(callback_ctx));
    }
}

fn report_changes(wake: &WakeState, callback: &MonitorCallback) {
    let mut control = wake.control.lock();
    loop {
        while !control.dirty && !control.stop {
            wake.condvar.wait(&mut control);
        }
        if control.stop {
            return;
        }
        // Debounce rapid bursts of route/interface notifications.
        control.dirty = false;
        let _ = wake.condvar.wait_for(&mut control, DEBOUNCE);
        if control.stop {
            return;
        }
        control.dirty = false;
        drop(control);

        if let Some(online) = has_default_route() {
            callback(if online { Status::Online } else { Status::Offline }, true);
        }

        control = wake.control.lock();
    }
}

/// Checks `GetIfTable2` + `GetIpForwardTable2` for a default route (`0.0.0.0/0`,
/// `::/0`, or `/1` split-default VPN route) on an operational non-loopback
/// interface.
fn has_default_route() -> Option<bool> {
    let mut if_table: *mut MIB_IF_TABLE2 = null_mut();
    // SAFETY: `if_table` is allocated by IP Helper and freed with `FreeMibTable`.
    if unsafe { GetIfTable2(&raw mut if_table) } != NO_ERROR || if_table.is_null() {
        return None;
    }
    let mut active_luids = Vec::new();
    // SAFETY: `if_table` is valid with `NumEntries` rows in its flexible array.
    unsafe {
        let count = (*if_table).NumEntries as usize;
        let rows = slice::from_raw_parts((*if_table).Table.as_ptr(), count);
        for row in rows {
            if row.OperStatus == IfOperStatusUp && row.Type != IF_TYPE_SOFTWARE_LOOPBACK {
                active_luids.push(row.InterfaceLuid.Value);
            }
        }
        FreeMibTable(if_table.cast());
    }
    if active_luids.is_empty() {
        return Some(false);
    }

    let mut route_table: *mut MIB_IPFORWARD_TABLE2 = null_mut();
    // SAFETY: `route_table` is allocated by IP Helper and freed below.
    if unsafe { GetIpForwardTable2(AF_UNSPEC, &raw mut route_table) } != NO_ERROR || route_table.is_null() {
        return None;
    }
    let mut found = false;
    // SAFETY: `route_table` is valid with `NumEntries` rows in its flexible array.
    unsafe {
        let count = (*route_table).NumEntries as usize;
        let rows = slice::from_raw_parts((*route_table).Table.as_ptr(), count);
        for row in rows {
            if row.DestinationPrefix.PrefixLength <= 1 && active_luids.contains(&row.InterfaceLuid.Value) {
                found = true;
                break;
            }
        }
        FreeMibTable(route_table.cast());
    }
    Some(found)
}
