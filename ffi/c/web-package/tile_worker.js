// The script of the library's tile worker Web Workers in the browser package
// (`mise run c-web:build`), beside the module's bindings. Sessions multiplex
// over `Worker.postMessage` (no transferred `MessagePort`s): each map sends
// `{session, module, dataCacheBytes}` (with optional `registrySteps`), then
// `[session, frame]` requests and `[session, null]` disconnects, plus `{ping}`
// liveness checks.
//
// A panic aborts the instance, and nothing may call into it after that: the
// Web Worker sends `{fatal: message}` instead.

import init, {
  mlnWebServeTileWorker,
  mlnWebSetPanicHook,
  mlnWebSetPluginBridge,
  mlnWebTileWorkerMessage,
} from "./maplibre_native_c.js";
import * as bindings from "./maplibre_native_c.js";
import { createPluginBridge, loadWebPlugin } from "./plugin_bridge.js";

const DIAGNOSTIC_SIZE = 4 + 4096;
const decoder = new TextDecoder();

let ready = null;
let wasmInstance = null;
let dead = false;
const pending = [];

function fatal(error) {
  if (dead) return;
  dead = true;
  pending.length = 0;
  const activeJob = self.mlnActiveJob;
  self.mlnActiveJob = undefined;
  const message = self.mlnPanic ?? String(error);
  postMessage(
    activeJob !== undefined
      ? { fatal: message, activeJob }
      : { fatal: message },
  );
}

addEventListener("error", (event) => fatal(event.error ?? event.message));
addEventListener("unhandledrejection", (event) => fatal(event.reason));

function buildCustomRegistry(wasm, steps) {
  let outHandle = 0;
  let diagnostic = 0;
  let builder = 0n;
  const cleanup = () => {
    if (builder !== 0n) wasm.mln_handle_dispose(builder, 0);
    if (diagnostic !== 0) wasm.mln_web_free(diagnostic, DIAGNOSTIC_SIZE, 4);
    if (outHandle !== 0) wasm.mln_web_free(outHandle, 8, 8);
  };

  outHandle = wasm.mln_web_alloc(8, 8) >>> 0;
  diagnostic = wasm.mln_web_alloc(DIAGNOSTIC_SIZE, 4) >>> 0;
  if (outHandle === 0 || diagnostic === 0) {
    cleanup();
    return { setupError: "tile worker mln_web_alloc failed" };
  }

  const prepare = () => {
    new DataView(wasm.memory.buffer).setUint32(
      diagnostic,
      DIAGNOSTIC_SIZE,
      true,
    );
    return diagnostic;
  };
  const failStatus = (status, what) => {
    const bytes = new Uint8Array(
      wasm.memory.buffer,
      diagnostic + 4,
      DIAGNOSTIC_SIZE - 4,
    );
    const nul = bytes.indexOf(0);
    const message = decoder.decode(nul === -1 ? bytes : bytes.subarray(0, nul));
    cleanup();
    return { setupError: `${what} failed with status ${status}: ${message}` };
  };

  // A builder gets the built-ins when it's created, so they come first.
  const includeBuiltins = steps.some((step) => step.kind === "builtins");
  new DataView(wasm.memory.buffer).setBigUint64(outHandle, 0n, true);
  let status =
    wasm.mln_registry_builder_create(
      includeBuiltins ? 1 : 0,
      outHandle,
      prepare(),
    ) | 0;
  if (status !== 0) {
    return failStatus(status, "tile worker mln_registry_builder_create");
  }
  builder = new DataView(wasm.memory.buffer).getBigUint64(outHandle, true);

  for (const step of steps) {
    if (step.kind === "builtins") {
      continue;
    } else if (step.kind === "experimentalStyle") {
      status =
        wasm.mln_registry_builder_enable_experimental_style(
          builder,
          prepare(),
        ) | 0;
      if (status !== 0) {
        return failStatus(
          status,
          "tile worker mln_registry_builder_enable_experimental_style",
        );
      }
    } else if (step.kind === "plugin") {
      status =
        loadWebPlugin(
          bindings,
          wasm,
          builder,
          step.module,
          step.config,
          prepare(),
        ) | 0;
      if (status !== 0) {
        return failStatus(
          status,
          "tile worker mln_registry_builder_load_plugin",
        );
      }
    } else {
      cleanup();
      return {
        setupError: `tile worker unknown registry step kind: ${step?.kind}`,
      };
    }
  }

  new DataView(wasm.memory.buffer).setBigUint64(outHandle, 0n, true);
  status = wasm.mln_registry_builder_build(builder, outHandle, prepare()) | 0;
  if (status !== 0) {
    return failStatus(status, "tile worker mln_registry_builder_build");
  }
  const registry = new DataView(wasm.memory.buffer).getBigUint64(
    outHandle,
    true,
  );
  cleanup();
  return { registry };
}

function openSession(wasm, data) {
  if (dead) return;
  if (!Array.isArray(data.registrySteps)) {
    mlnWebServeTileWorker(data.session, undefined, data.dataCacheBytes);
    return;
  }
  const built = buildCustomRegistry(wasm, data.registrySteps);
  if (self.mlnPanic != null) {
    fatal(self.mlnPanic);
    return;
  }
  if (built.setupError) {
    postMessage({ session: data.session, setupError: built.setupError });
    return;
  }
  mlnWebServeTileWorker(data.session, built.registry, data.dataCacheBytes);
  wasm.mln_handle_dispose(built.registry, 0);
}

function handleMessage(data) {
  if (dead) return;
  if (Array.isArray(data) || data?.ping !== undefined) {
    mlnWebTileWorkerMessage(data);
  } else if (data?.session !== undefined) {
    openSession(wasmInstance, data);
  }
}

onmessage = ({ data }) => {
  if (dead) {
    postMessage({ fatal: self.mlnPanic ?? "tile worker died" });
    return;
  }
  if (wasmInstance !== null) {
    handleMessage(data);
    return;
  }
  pending.push(data);
  if (ready === null && data?.module) {
    ready = init({ module_or_path: data.module })
      .then((wasm) => {
        if (dead) return;
        mlnWebSetPanicHook();
        mlnWebSetPluginBridge(createPluginBridge(bindings));
        wasmInstance = wasm;
        for (const queued of pending.splice(0)) handleMessage(queued);
      })
      .catch(fatal);
  }
};
