//! WebAssembly (`wasm32-unknown-unknown`) JavaScript bridge for standalone
//! `WEB_MODULE` plugins (`maplibre_plugin_abi.h`).

#[cfg(target_family = "wasm")]
mod inner {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU32, Ordering};

    use js_sys::{Function, Object, Reflect, Uint8Array};
    use mln_plugin_abi::{ABI_VERSION, GuestOp, raw};
    use wasm_bindgen::JsCast as _;
    use wasm_bindgen::prelude::*;

    use crate::error::Error;
    use crate::log_target;
    use crate::plugin_host::{CommitAction, GuestReply, HandleOwner, active_wasm_instance, dispatch, status_to_error};

    static NEXT_INSTANCE_ID: AtomicU32 = AtomicU32::new(1);

    thread_local! {
        #[expect(clippy::disallowed_types, reason = "thread-local !Send JS bridge handle on single-threaded wasm32")]
        static BRIDGE: core::cell::RefCell<Option<JsValue>> = const { core::cell::RefCell::new(None) };
        /// The commits of the host calls whose replies the bridge is still
        /// writing into their plugins' memory, the latest last.
        #[expect(clippy::disallowed_types, reason = "thread-local pending commit stack on single-threaded wasm32")]
        static PENDING_COMMITS: core::cell::RefCell<Vec<Option<CommitAction>>> =
            const { core::cell::RefCell::new(Vec::new()) };
    }

    pub(crate) fn set_bridge(bridge: JsValue) {
        let next = (!bridge.is_null() && !bridge.is_undefined()).then_some(bridge);
        let prev = BRIDGE.with(|cell| core::mem::replace(&mut *cell.borrow_mut(), next));
        drop(prev);
    }

    fn get_bridge() -> Result<JsValue, Error> {
        BRIDGE.with(|cell| cell.borrow().clone()).ok_or_else(|| {
            Error::invalid_state("WebAssembly plugin bridge is not installed (call mlnWebSetPluginBridge first)")
        })
    }

    fn call_method(bridge: &JsValue, name: &str, args: &js_sys::Array) -> Result<JsValue, Error> {
        let method = Reflect::get(bridge, &JsValue::from_str(name))
            .map_err(|err| Error::failed(format!("failed to read plugin bridge.{name}: {err:?}")))?;
        let func: Function =
            method.dyn_into().map_err(|_| Error::invalid_state(format!("plugin bridge.{name} is not a function")))?;
        Reflect::apply(&func, bridge, args).map_err(|err| Error::failed(format!("plugin bridge.{name} threw: {err:?}")))
    }

    fn read_status_and_diag(result: &JsValue, op_label: &str) -> Result<(raw::Status, String), Error> {
        let status_val = Reflect::get(result, &JsValue::from_str("status"))
            .map_err(|err| Error::failed(format!("{op_label}: missing status: {err:?}")))?;
        let status = status_val
            .as_f64()
            .map(|v| v as raw::Status)
            .ok_or_else(|| Error::failed(format!("{op_label}: status is not a number")))?;
        let diag =
            Reflect::get(result, &JsValue::from_str("diagnostic")).ok().and_then(|v| v.as_string()).unwrap_or_default();
        Ok((status, diag))
    }

    fn read_optional_bytes(result: &JsValue, field: &str) -> Result<Vec<u8>, Error> {
        let val = Reflect::get(result, &JsValue::from_str(field))
            .map_err(|err| Error::failed(format!("failed to read {field}: {err:?}")))?;
        if val.is_null() || val.is_undefined() {
            return Ok(Vec::new());
        }
        let arr: Uint8Array =
            val.dyn_into().map_err(|_| Error::failed(format!("plugin bridge {field} is not a Uint8Array")))?;
        Ok(arr.to_vec())
    }

    pub(crate) fn allocate_instance_id() -> u32 {
        NEXT_INSTANCE_ID.fetch_add(1, Ordering::Relaxed)
    }

    pub(crate) fn ensure_bridge_installed() -> Result<(), Error> {
        let _ = get_bridge()?;
        Ok(())
    }

    /// Calls `bridge.loadModule(instanceId, wasmModule, MLN_PLUGIN_ABI_VERSION, config)`.
    pub(crate) fn load_module(instance_id: u32, wasm_module: &JsValue, config: &[u8]) -> Result<(), Error> {
        let bridge = get_bridge()?;
        let args = js_sys::Array::new();
        args.push(&JsValue::from(instance_id));
        args.push(wasm_module);
        args.push(&JsValue::from(ABI_VERSION));
        args.push(&Uint8Array::from(config).into());
        let result = call_method(&bridge, "loadModule", &args)?;
        let (status, diag) = read_status_and_diag(&result, "loadModule")?;
        if status == raw::STATUS_OK {
            Ok(())
        } else {
            let msg = if diag.is_empty() { format!("plugin loadModule failed with status {status}") } else { diag };
            Err(status_to_error(status, msg))
        }
    }

    /// Calls `bridge.invoke(instanceId, opcode, handle, req, payload)`.
    pub(crate) fn invoke(
        instance_id: u32,
        op: GuestOp,
        handle: u64,
        req: &[u8],
        payload: &[u8],
    ) -> Result<GuestReply, Error> {
        let bridge = get_bridge()?;
        let args = js_sys::Array::new();
        args.push(&JsValue::from(instance_id));
        args.push(&JsValue::from(op.as_u32()));
        args.push(&JsValue::from(handle));
        args.push(&Uint8Array::from(req).into());
        args.push(&Uint8Array::from(payload).into());
        let result = call_method(&bridge, "invoke", &args)?;
        let (status, diag) = read_status_and_diag(&result, "invoke")?;
        if status != raw::STATUS_OK {
            let msg = if diag.is_empty() { format!("plugin invoke {op:?} failed with status {status}") } else { diag };
            return Err(status_to_error(status, msg));
        }
        let reply = read_optional_bytes(&result, "reply")?;
        let payload = read_optional_bytes(&result, "payload")?;
        Ok(GuestReply { reply, payload })
    }

    /// Calls `bridge.dropInstance(instanceId)`.
    pub(crate) fn drop_instance(instance_id: u32) {
        let Ok(bridge) = get_bridge() else { return };
        let args = js_sys::Array::new();
        args.push(&JsValue::from(instance_id));
        if let Err(err) = call_method(&bridge, "dropInstance", &args) {
            tracing::warn!(
                target: log_target::GENERAL,
                instance_id,
                error = err.message(),
                "plugin bridge dropInstance failed"
            );
        }
    }

    /// Registry-lifetime teardown guard stored only in `RegistryEntry.keep_alive`
    /// (never retained by `GuestTarget` or `CompiledExpr`), so draining the
    /// instance's host-owned handles runs deterministically when the registry
    /// and all maps/sessions/workers built from it drop — breaking any cycle
    /// where a leaked compiled expression holds `Arc<GuestTarget>` ->
    /// `Arc<WasmInstanceGuard>`.
    pub(crate) struct WasmOwnerTeardownGuard {
        instance_id: u32,
    }

    impl WasmOwnerTeardownGuard {
        pub(crate) fn new(instance_id: u32) -> Arc<Self> {
            Arc::new(Self { instance_id })
        }
    }

    impl Drop for WasmOwnerTeardownGuard {
        fn drop(&mut self) {
            if !crate::process_exit::exiting() {
                crate::plugin_host::drain_owner_handles(HandleOwner::Wasm(self.instance_id));
            }
        }
    }

    /// Owns the lifetime of one instantiated standalone Wasm plugin instance.
    pub(crate) struct WasmInstanceGuard {
        instance_id: u32,
    }

    impl WasmInstanceGuard {
        pub(crate) fn new(instance_id: u32) -> Arc<Self> {
            Arc::new(Self { instance_id })
        }

        pub(crate) fn instance_id(&self) -> u32 {
            self.instance_id
        }
    }

    impl Drop for WasmInstanceGuard {
        fn drop(&mut self) {
            if !crate::process_exit::exiting() {
                crate::plugin_host::drain_owner_handles(HandleOwner::Wasm(self.instance_id));
                drop_instance(self.instance_id);
            }
        }
    }

    fn make_host_call_result(
        status: raw::Status,
        reply: Option<&[u8]>,
        payload: Option<&[u8]>,
        diagnostic: Option<&str>,
    ) -> JsValue {
        let obj = Object::new();
        let _ = Reflect::set(&obj, &JsValue::from_str("status"), &JsValue::from(status));
        let reply_js = match reply {
            Some(bytes) if !bytes.is_empty() => Uint8Array::from(bytes).into(),
            _ => JsValue::NULL,
        };
        let payload_js = match payload {
            Some(bytes) if !bytes.is_empty() => Uint8Array::from(bytes).into(),
            _ => JsValue::NULL,
        };
        let diag_js = match diagnostic {
            Some(msg) if !msg.is_empty() => JsValue::from_str(msg),
            _ => JsValue::NULL,
        };
        let _ = Reflect::set(&obj, &JsValue::from_str("reply"), &reply_js);
        let _ = Reflect::set(&obj, &JsValue::from_str("payload"), &payload_js);
        let _ = Reflect::set(&obj, &JsValue::from_str("diagnostic"), &diag_js);
        obj.into()
    }

    /// Entry point invoked by `mlnWebPluginHostCall`.
    ///
    /// What the call registers takes effect only at the
    /// [commit](commit_plugin_host_call) that the bridge makes once it has
    /// written the reply into the plugin's memory, so that a plugin that never
    /// gets its reply keeps what it registered, as with a native host's reply
    /// writer. The bridge commits or abandons each call that returns, in the
    /// order the calls return.
    pub(crate) fn handle_plugin_host_call(opcode: u32, handle: u64, req: &[u8], payload: &[u8]) -> JsValue {
        crate::logging::install_logger();
        let outcome = crate::export::catch(|| {
            let guard = active_wasm_instance().ok_or_else(|| {
                Error::invalid_state("WebAssembly plugin host call outside an active WebAssembly plugin call")
            })?;
            let owner = HandleOwner::Wasm(guard.instance_id());
            dispatch::handle_host_call(owner, opcode, handle, req, payload)
        });
        let (result, commit) = match outcome {
            Ok(reply) => {
                (make_host_call_result(raw::STATUS_OK, Some(&reply.reply), Some(&reply.payload), None), reply.on_commit)
            }
            Err(err) => {
                (make_host_call_result(crate::error::error_status(&err), None, None, Some(err.message())), None)
            }
        };
        PENDING_COMMITS.with(|pending| pending.borrow_mut().push(commit));
        result
    }

    /// Entry point invoked by `mlnWebPluginHostCommit`.
    ///
    /// Commits what the latest uncommitted [host call](handle_plugin_host_call)
    /// registered, once the bridge has written its reply into the plugin's
    /// memory, or abandons it, for `commit` false, when the bridge couldn't.
    /// Returns `{status, diagnostic}`: the commit's failure, which the plugin
    /// gets as the call's.
    pub(crate) fn commit_plugin_host_call(commit: bool) -> JsValue {
        let action = PENDING_COMMITS.with(|pending| pending.borrow_mut().pop()).flatten();
        let outcome = match action {
            Some(action) if commit => crate::export::catch(action),
            // Dropping the action leaves what the call registered with the
            // plugin.
            _ => Ok(()),
        };
        match outcome {
            Ok(()) => make_host_call_result(raw::STATUS_OK, None, None, None),
            Err(err) => make_host_call_result(crate::error::error_status(&err), None, None, Some(err.message())),
        }
    }
}

#[cfg(target_family = "wasm")]
pub(crate) use inner::{
    WasmInstanceGuard, WasmOwnerTeardownGuard, allocate_instance_id, commit_plugin_host_call, ensure_bridge_installed,
    handle_plugin_host_call, invoke, load_module, set_bridge,
};
