//! `registry.h`: build immutable registries of layer types, source types,
//! expression functions, and projections for runtimes, and load compiled plugin
//! modules.

use std::any::Any;
use std::sync::{Arc, LazyLock};

use mln_builtins::register_builtins;
use mln_engine::{Registry, RegistryBuilder};
use mln_style::error::ErrorKind;
use mln_style::expression::functions::RegisterError;
use parking_lot::Mutex;

use crate::error::Error;
use crate::generated::types::{mln_diagnostic, mln_plugin_module, mln_registry, mln_registry_builder, mln_status};
use crate::handles::{self, HandleKind, HandleTable};

/// Type-erased callback registrations held alive by a registry builder,
/// built registry, runtime, or map so `release_user_data` runs once after
/// every owner drops.
pub(crate) type KeepAlive = Arc<Vec<Arc<dyn Any + Send + Sync>>>;

#[cfg(target_family = "wasm")]
pub(crate) mod web_plugins {
    use std::sync::Arc;

    use mln_runtime::web::WebWorkerRegistryStep;
    use mln_style::hash::HashMap;

    #[derive(Default)]
    struct Table {
        next_id: u64,
        entries: HashMap<u64, Vec<WebWorkerRegistryStep>>,
    }

    thread_local! {
        #[expect(clippy::disallowed_types, reason = "thread-local !Send JS WebWorkerRegistryStep table on single-threaded wasm32")]
        static TABLE: std::cell::RefCell<Table> = std::cell::RefCell::default();
    }

    fn with_table<R>(f: impl FnOnce(&mut Table) -> R) -> Option<R> {
        TABLE.try_with(|table| f(&mut table.borrow_mut())).ok()
    }

    struct Slot {
        id: u64,
    }

    impl Drop for Slot {
        fn drop(&mut self) {
            let _ = with_table(|table| table.entries.remove(&self.id));
        }
    }

    /// A `Send + Sync` handle to the ordered [`WebWorkerRegistryStep`]s stored
    /// on this single-threaded wasm32 instance.
    #[derive(Clone, Default)]
    pub(crate) struct WebRegistrySteps {
        slot: Option<Arc<Slot>>,
    }

    impl WebRegistrySteps {
        pub(crate) fn from_vec(steps: Vec<WebWorkerRegistryStep>) -> Self {
            if steps.is_empty() {
                return Self::default();
            }
            let slot = with_table(|table| {
                let id = table.next_id;
                table.next_id += 1;
                table.entries.insert(id, steps);
                Arc::new(Slot { id })
            });
            Self { slot }
        }

        pub(crate) fn push(&mut self, step: WebWorkerRegistryStep) {
            if let Some(slot) = &self.slot {
                let _ = with_table(|table| {
                    if let Some(list) = table.entries.get_mut(&slot.id) {
                        list.push(step);
                    }
                });
            } else {
                *self = Self::from_vec(vec![step]);
            }
        }

        pub(crate) fn clone_all(&self) -> Vec<WebWorkerRegistryStep> {
            let Some(slot) = &self.slot else {
                return Vec::new();
            };
            with_table(|table| table.entries.get(&slot.id).cloned()).flatten().unwrap_or_default()
        }
    }
}

struct BuilderState {
    builder: Option<RegistryBuilder>,
    loading: bool,
    keep_alive: Vec<Arc<dyn Any + Send + Sync>>,
    #[cfg(target_family = "wasm")]
    web_steps: web_plugins::WebRegistrySteps,
    #[cfg(target_family = "wasm")]
    has_in_process_plugins: bool,
}

pub(crate) struct RegistryEntry {
    pub(crate) registry: Arc<Registry>,
    pub(crate) keep_alive: KeepAlive,
    #[cfg(target_family = "wasm")]
    pub(crate) web_steps: web_plugins::WebRegistrySteps,
    #[cfg(target_family = "wasm")]
    pub(crate) has_in_process_plugins: bool,
}

static BUILDERS: HandleTable<Mutex<BuilderState>> = HandleTable::new(HandleKind::RegistryBuilder);
static REGISTRIES: HandleTable<RegistryEntry> = HandleTable::new(HandleKind::Registry);

/// Empty keep-alive list shared by the default registry.
pub(crate) fn empty_keep_alive() -> KeepAlive {
    static EMPTY: LazyLock<KeepAlive> = LazyLock::new(|| Arc::new(Vec::new()));
    Arc::clone(&EMPTY)
}

/// The default registry used when `mln_runtime_options.registry` is
/// `MLN_HANDLE_NULL`: the MapLibre Style Spec built-ins.
pub(crate) fn registry() -> Arc<Registry> {
    static REGISTRY: LazyLock<Arc<Registry>> = LazyLock::new(|| {
        let mut builder = RegistryBuilder::new();
        // Into an empty builder, the built-ins register cleanly.
        let registered = register_builtins(&mut builder);
        debug_assert!(registered.is_ok(), "built-in registration failed: {registered:?}");
        builder.build()
    });
    Arc::clone(&REGISTRY)
}

/// Resolves a live `mln_registry` handle to its `RegistryEntry`.
pub(crate) fn resolve(handle: mln_registry) -> Result<Arc<RegistryEntry>, Error> {
    REGISTRIES.get(handle)
}

/// Borrows the mutable `RegistryBuilder` and its callback keep-alive list
/// behind `handle`, returning `MLN_STATUS_INVALID_STATE` if already built or
/// currently loading a plugin.
pub(crate) fn with_builder_and_keep_alive<R>(
    handle: mln_registry_builder,
    f: impl FnOnce(&mut RegistryBuilder, &mut Vec<Arc<dyn Any + Send + Sync>>) -> Result<R, Error>,
) -> Result<R, Error> {
    let entry = BUILDERS.get(handle)?;
    let mut state = entry.lock();
    if state.loading {
        return Err(Error::invalid_state("mln_registry_builder is currently loading a plugin"));
    }
    let BuilderState { builder, keep_alive, .. } = &mut *state;
    let Some(builder) = builder.as_mut() else {
        return Err(Error::invalid_state("mln_registry_builder has already been built"));
    };
    f(builder, keep_alive)
}

/// Mutable builder state temporarily checked out during
/// `mln_registry_builder_load_plugin`.
#[cfg(feature = "plugins")]
pub(crate) struct LoadTarget<'a> {
    pub(crate) builder: &'a mut RegistryBuilder,
    pub(crate) keep_alive: &'a mut Vec<Arc<dyn Any + Send + Sync>>,
    #[cfg(target_family = "wasm")]
    pub(crate) web_steps: &'a mut web_plugins::WebRegistrySteps,
    #[cfg(target_family = "wasm")]
    pub(crate) has_in_process_plugins: &'a mut bool,
}

/// Temporarily checks out a builder's mutable state for a synchronous plugin
/// load so the plugin's entry point can register types without holding the
/// builder mutex across foreign code. Restores the builder state on return or
/// unwind.
#[cfg(feature = "plugins")]
pub(crate) fn checkout_builder_for_load<R>(
    handle: mln_registry_builder,
    f: impl FnOnce(&mut LoadTarget<'_>) -> Result<R, Error>,
) -> Result<R, Error> {
    struct RestoreGuard {
        entry: Arc<Mutex<BuilderState>>,
        builder: Option<RegistryBuilder>,
        keep_alive: Vec<Arc<dyn Any + Send + Sync>>,
        #[cfg(target_family = "wasm")]
        web_steps: web_plugins::WebRegistrySteps,
        #[cfg(target_family = "wasm")]
        has_in_process_plugins: bool,
    }

    impl Drop for RestoreGuard {
        fn drop(&mut self) {
            let mut state = self.entry.lock();
            state.builder = self.builder.take();
            state.keep_alive = core::mem::take(&mut self.keep_alive);
            #[cfg(target_family = "wasm")]
            {
                state.web_steps = core::mem::take(&mut self.web_steps);
                state.has_in_process_plugins = self.has_in_process_plugins;
            }
            state.loading = false;
        }
    }

    let entry = BUILDERS.get(handle)?;
    let (builder, keep_alive) = {
        let mut state = entry.lock();
        if state.loading {
            return Err(Error::invalid_state("mln_registry_builder is already loading a plugin"));
        }
        let Some(builder) = state.builder.take() else {
            return Err(Error::invalid_state("mln_registry_builder has already been built"));
        };
        state.loading = true;
        let keep_alive = core::mem::take(&mut state.keep_alive);
        (builder, keep_alive)
    };
    #[cfg(target_family = "wasm")]
    let (web_steps, has_in_process_plugins) = {
        let mut state = entry.lock();
        (core::mem::take(&mut state.web_steps), state.has_in_process_plugins)
    };

    let mut guard = RestoreGuard {
        entry,
        builder: Some(builder),
        keep_alive,
        #[cfg(target_family = "wasm")]
        web_steps,
        #[cfg(target_family = "wasm")]
        has_in_process_plugins,
    };
    let Some(builder) = guard.builder.as_mut() else {
        return Err(Error::invalid_state("mln_registry_builder missing during plugin load"));
    };
    let mut target = LoadTarget {
        builder,
        keep_alive: &mut guard.keep_alive,
        #[cfg(target_family = "wasm")]
        web_steps: &mut guard.web_steps,
        #[cfg(target_family = "wasm")]
        has_in_process_plugins: &mut guard.has_in_process_plugins,
    };
    let result = f(&mut target);
    drop(guard);
    result
}

pub(crate) fn map_register_error(err: RegisterError) -> Error {
    match err {
        RegisterError::Duplicate(name) => {
            Error::new(ErrorKind::AlreadyExists, format!("registration '{name}' already exists"))
        }
        other => Error::invalid_argument(other.to_string()),
    }
}

/// `mln_registry_builder_create()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_registry_builder_create(
    include_builtins: bool,
    out_builder: *mut mln_registry_builder,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        // SAFETY: the caller's contract.
        let out_builder = unsafe { handles::out_handle(out_builder, "out_builder") }?;
        let mut builder = RegistryBuilder::new();
        #[cfg(target_family = "wasm")]
        let mut web_steps = web_plugins::WebRegistrySteps::default();
        if include_builtins {
            register_builtins(&mut builder).map_err(map_register_error)?;
            #[cfg(target_family = "wasm")]
            web_steps.push(mln_runtime::web::WebWorkerRegistryStep::Builtins);
        }
        let state = BuilderState {
            builder: Some(builder),
            loading: false,
            keep_alive: Vec::new(),
            #[cfg(target_family = "wasm")]
            web_steps,
            #[cfg(target_family = "wasm")]
            has_in_process_plugins: false,
        };
        *out_builder = BUILDERS.insert(Arc::new(Mutex::new(state)))?;
        Ok(())
    })
}

/// # Safety
///
/// The diagnostic pointer is null or writable as the header requires.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_registry_builder_enable_experimental_style(
    builder: mln_registry_builder,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        with_builder_and_keep_alive(builder, |builder, _| {
            builder.enable_experimental_style();
            Ok(())
        })
    })
}

/// Disposes of `builder`, as `mln_handle_dispose()` does.
pub(crate) fn dispose_builder(builder: mln_registry_builder) -> Result<(), Error> {
    BUILDERS.retire(builder).map(drop)
}

/// `mln_registry_builder_load_plugin()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_registry_builder_load_plugin(
    builder: mln_registry_builder,
    plugin: *const mln_plugin_module,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, non_null(plugin), {
        #[cfg(feature = "plugins")]
        {
            // SAFETY: non-null and the caller's contract.
            unsafe { crate::plugin_host::loader::load_plugin(builder, plugin) }
        }
        #[cfg(not(feature = "plugins"))]
        {
            let _ = (builder, plugin);
            Err(Error::new(
                ErrorKind::Unsupported,
                "plugin loading is not enabled in this build (enable the `plugins` feature)",
            ))
        }
    })
}

/// `mln_registry_builder_build()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_registry_builder_build(
    builder: mln_registry_builder,
    out_registry: *mut mln_registry,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        // Validate `out_registry` before consuming the inner builder so an
        // invalid out-pointer leaves the builder intact.
        // SAFETY: the caller's contract.
        let out_registry = unsafe { handles::out_handle(out_registry, "out_registry") }?;
        let entry = BUILDERS.get(builder)?;
        let mut state = entry.lock();
        if state.loading {
            return Err(Error::invalid_state("mln_registry_builder is currently loading a plugin"));
        }
        let Some(inner) = state.builder.take() else {
            return Err(Error::invalid_state("mln_registry_builder has already been built"));
        };
        let keep_alive = Arc::new(core::mem::take(&mut state.keep_alive));
        #[cfg(target_family = "wasm")]
        let (web_steps, has_in_process_plugins) = (core::mem::take(&mut state.web_steps), state.has_in_process_plugins);
        let built = inner.build();
        *out_registry = REGISTRIES.insert(Arc::new(RegistryEntry {
            registry: built,
            keep_alive,
            #[cfg(target_family = "wasm")]
            web_steps,
            #[cfg(target_family = "wasm")]
            has_in_process_plugins,
        }))?;
        Ok(())
    })
}

/// Disposes of `registry`, as `mln_handle_dispose()` does. Runtimes made
/// with it keep their own reference.
pub(crate) fn dispose(registry: mln_registry) -> Result<(), Error> {
    REGISTRIES.retire(registry).map(drop)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generated::types::{
        MLN_STATUS_INVALID_ARGUMENT, MLN_STATUS_INVALID_STATE, MLN_STATUS_OK, mln_buffer_view, mln_runtime,
        mln_runtime_options,
    };
    use crate::runtime::{mln_runtime_create, tests as runtime_tests};

    const NO_DIAG: *mut mln_diagnostic = core::ptr::null_mut();

    #[test]
    fn builder_lifecycle_and_error_atomicity() {
        let mut builder = handles::NULL;
        // Null out-handle rejected.
        // SAFETY: intentionally passing null out pointer for validation test.
        assert_eq!(
            unsafe { mln_registry_builder_create(true, core::ptr::null_mut(), NO_DIAG) },
            MLN_STATUS_INVALID_ARGUMENT
        );

        // Create builder.
        // SAFETY: valid out-handle initialized to MLN_HANDLE_NULL.
        assert_eq!(unsafe { mln_registry_builder_create(true, &raw mut builder, NO_DIAG) }, MLN_STATUS_OK);
        assert_ne!(builder, handles::NULL);

        // Non-null initial out-handle rejected.
        let mut already_set = builder;
        // SAFETY: valid pointer holding non-null handle.
        assert_eq!(
            unsafe { mln_registry_builder_create(true, &raw mut already_set, NO_DIAG) },
            MLN_STATUS_INVALID_ARGUMENT
        );

        // Built-ins include strictly the enabled MapLibre Style Spec layer and source types.
        with_builder_and_keep_alive(builder, |inner, _| {
            assert_eq!(inner.has_layer_type("fill"), cfg!(feature = "layer-fill"));
            assert_eq!(inner.has_layer_type("symbol"), cfg!(feature = "layer-symbol"));
            assert!(!inner.has_layer_type("org.maplibre.mlnrs.plugin.location-puck"));
            assert!(inner.has_source_type("vector"));
            Ok(())
        })
        .unwrap();

        // Build with null out_registry fails and leaves builder intact.
        // SAFETY: intentionally passing null out pointer for validation test.
        assert_eq!(
            unsafe { mln_registry_builder_build(builder, core::ptr::null_mut(), NO_DIAG) },
            MLN_STATUS_INVALID_ARGUMENT
        );

        // Subsequent build succeeds.
        let mut reg = handles::NULL;
        // SAFETY: valid out-handle initialized to MLN_HANDLE_NULL.
        assert_eq!(unsafe { mln_registry_builder_build(builder, &raw mut reg, NO_DIAG) }, MLN_STATUS_OK);
        assert_ne!(reg, handles::NULL);

        // Builder stays in handle table after build(), returning INVALID_STATE on further operations.
        let mut reg2 = handles::NULL;
        // SAFETY: live (built) builder handle.
        assert_eq!(unsafe { mln_registry_builder_build(builder, &raw mut reg2, NO_DIAG) }, MLN_STATUS_INVALID_STATE);
        assert_eq!(reg2, handles::NULL);
        assert!(with_builder_and_keep_alive(builder, |_, _| Ok(())).is_err());

        // Dispose of both handles; disposing again does nothing.
        crate::base::tests::dispose(builder);
        crate::base::tests::dispose(builder);
        crate::base::tests::dispose(reg);
        crate::base::tests::dispose(reg);
    }

    #[test]
    fn a_builder_starts_with_the_built_ins_only_when_asked() {
        for include_builtins in [false, true] {
            let mut builder = handles::NULL;
            // SAFETY: valid out-handle initialized to MLN_HANDLE_NULL.
            assert_eq!(
                unsafe { mln_registry_builder_create(include_builtins, &raw mut builder, NO_DIAG) },
                MLN_STATUS_OK
            );
            with_builder_and_keep_alive(builder, |inner, _| {
                assert_eq!(inner.has_layer_type("fill"), include_builtins && cfg!(feature = "layer-fill"));
                assert_eq!(inner.has_source_type("geojson"), include_builtins);
                Ok(())
            })
            .unwrap();
            crate::base::tests::dispose(builder);
        }
    }

    #[test]
    fn experimental_style_is_local_to_the_built_registry() {
        let mut builder = handles::NULL;
        let mut reg = handles::NULL;
        // SAFETY: live handles and valid output pointers.
        unsafe {
            assert_eq!(mln_registry_builder_create(true, &raw mut builder, NO_DIAG), MLN_STATUS_OK);
            assert_eq!(mln_registry_builder_enable_experimental_style(builder, NO_DIAG), MLN_STATUS_OK);
            assert_eq!(mln_registry_builder_build(builder, &raw mut reg, NO_DIAG), MLN_STATUS_OK);
            assert_eq!(mln_registry_builder_enable_experimental_style(builder, NO_DIAG), MLN_STATUS_INVALID_STATE);
        }
        assert!(resolve(reg).unwrap().registry.style().experimental_style());
        assert!(!registry().style().experimental_style());
        crate::base::tests::dispose(builder);
        crate::base::tests::dispose(reg);
    }

    #[test]
    fn default_registry_contains_style_spec_builtins_only() {
        let default_reg = registry();
        assert_eq!(default_reg.style().layer_type("fill").is_some(), cfg!(feature = "layer-fill"));
        assert!(default_reg.style().layer_type("org.maplibre.mlnrs.plugin.location-puck").is_none());
    }

    #[cfg(not(feature = "plugins"))]
    #[test]
    fn load_plugin_returns_unsupported_without_plugins_feature() {
        use crate::generated::types::{MLN_STATUS_UNSUPPORTED, mln_plugin_module};

        let mut builder = handles::NULL;
        // SAFETY: valid out-handle initialized to MLN_HANDLE_NULL.
        assert_eq!(unsafe { mln_registry_builder_create(false, &raw mut builder, NO_DIAG) }, MLN_STATUS_OK);
        // SAFETY: zeroed descriptor; feature check runs before inspecting fields.
        let module: mln_plugin_module = unsafe { core::mem::zeroed() };
        // SAFETY: live builder and valid pointer to `module`.
        assert_eq!(
            unsafe { mln_registry_builder_load_plugin(builder, &raw const module, NO_DIAG) },
            MLN_STATUS_UNSUPPORTED
        );
        crate::base::tests::dispose(builder);
    }

    #[test]
    fn runtime_create_accepts_custom_registry_and_survives_registry_disposal() {
        let mut builder = handles::NULL;
        let mut reg = handles::NULL;
        // SAFETY: valid out-handles initialized to MLN_HANDLE_NULL.
        unsafe {
            assert_eq!(mln_registry_builder_create(true, &raw mut builder, NO_DIAG), MLN_STATUS_OK);
            assert_eq!(mln_registry_builder_build(builder, &raw mut reg, NO_DIAG), MLN_STATUS_OK);
            crate::base::tests::dispose(builder);
        }

        let options = mln_runtime_options {
            size: size_of::<mln_runtime_options>() as u32,
            asset_path: mln_buffer_view { data: core::ptr::null(), size: 0 },
            cache_path: mln_buffer_view { data: core::ptr::null(), size: 0 },
            registry: reg,
            user_agent: mln_buffer_view { data: core::ptr::null(), size: 0 },
        };
        let mut runtime: mln_runtime = handles::NULL;
        // SAFETY: valid options and out-handle.
        assert_eq!(unsafe { mln_runtime_create(&raw const options, &raw mut runtime, NO_DIAG) }, MLN_STATUS_OK);
        assert_ne!(runtime, handles::NULL);

        // Disposing of the registry handle does not tear down the running runtime.
        crate::base::tests::dispose(reg);

        // Creating another runtime with the released registry handle fails.
        let mut runtime2: mln_runtime = handles::NULL;
        // SAFETY: valid options referencing a released registry handle.
        assert_ne!(unsafe { mln_runtime_create(&raw const options, &raw mut runtime2, NO_DIAG) }, MLN_STATUS_OK);
        assert_eq!(runtime2, handles::NULL);

        runtime_tests::release(runtime);
    }
}
