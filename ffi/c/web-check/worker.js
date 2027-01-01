// Drives the browser package's raw C ABI as a JavaScript host does, in a
// module Web Worker: a runtime, a map with a GeoJSON style, and sessions one
// after another, each on a new OffscreenCanvas and a device of its own, that
// render until the canvas shows the style. The sessions run on a core worker,
// or with `?driver=caller` on this thread's services of their driver work. A
// session that fails reports its failure. With WebGL2, a session also loses
// its context and must fail, and a new session on its canvas must render
// once the browser restores the context. Struct
// offsets are wasm32's (clang's layout of the headers). Posts the outcome to
// the page.

const params = new URL(self.location.href).searchParams;
// The page logs what this worker logs, and the check prints it.
const log = (...args) => postMessage({ log: args.map(String) });
const pkg = params.get("pkg");
const driver = params.get("driver") ?? "core";

// Tracks the tile workers' Web Workers that the library starts and terminates,
// and wraps each module worker script with a test-only channel tracker so the
// `closed-ports` case can close every tile worker's local pump MessageChannel
// as well as this worker's own.
let spawned = 0;
let tileWorkerReplies = 0;
const liveWorkers = new Set();
const workerChannelCloseResolvers = new WeakMap();
const workerPatchUrl = URL.createObjectURL(
  new Blob(
    [
      `const channels = new Set();
const NativeMC = globalThis.MessageChannel;
globalThis.MessageChannel = class extends NativeMC {
  constructor() {
    super();
    channels.add(this);
  }
};
addEventListener("message", (event) => {
  if (event.data && event.data.__testCloseChannels) {
    event.stopImmediatePropagation();
    const count = channels.size;
    for (const ch of channels) {
      ch.port1.close();
      ch.port2.close();
    }
    channels.clear();
    postMessage({ __testChannelsClosed: count });
  }
});
`,
    ],
    { type: "text/javascript" },
  ),
);
const NativeWorker = globalThis.Worker;
globalThis.Worker = class extends NativeWorker {
  constructor(url, options) {
    const resolved = new URL(url, self.location.href).href;
    let wrapperUrl = null;
    if (options?.type === "module") {
      wrapperUrl = URL.createObjectURL(
        new Blob(
          [
            `import ${JSON.stringify(workerPatchUrl)};\nimport ${JSON.stringify(resolved)};\n`,
          ],
          { type: "text/javascript" },
        ),
      );
      super(wrapperUrl, options);
    } else {
      super(url, options);
    }
    this._wrapperUrl = wrapperUrl;
    this.addEventListener("message", (event) => {
      if (
        event.data &&
        typeof event.data === "object" &&
        "__testChannelsClosed" in event.data
      ) {
        event.stopImmediatePropagation();
        const resolve = workerChannelCloseResolvers.get(this);
        if (resolve) {
          workerChannelCloseResolvers.delete(this);
          resolve(event.data.__testChannelsClosed);
        }
        return;
      }
      if (Array.isArray(event.data) && Array.isArray(event.data[1])) {
        tileWorkerReplies += event.data[1].length;
      }
    });
    spawned++;
    liveWorkers.add(this);
  }
  terminate() {
    liveWorkers.delete(this);
    if (this._wrapperUrl) {
      URL.revokeObjectURL(this._wrapperUrl);
      this._wrapperUrl = null;
    }
    return super.terminate();
  }
};
function closeWorkerChannels(worker) {
  return new Promise((resolve, reject) => {
    const timer = setTimeout(
      () => reject(new Error("timed out closing tile worker MessageChannels")),
      10000,
    );
    workerChannelCloseResolvers.set(worker, (count) => {
      clearTimeout(timer);
      resolve(count);
    });
    worker.postMessage({ __testCloseChannels: true });
  });
}

// Tracks MessageChannels created by this worker (the pump's local channel) so
// tests can simulate WebKit closing every MessagePort on Networking restart.
const activeChannels = new Set();
const NativeMessageChannel = globalThis.MessageChannel;
globalThis.MessageChannel = class extends NativeMessageChannel {
  constructor() {
    super();
    activeChannels.add(this);
  }
};

const glue = await import(`${pkg}/index.js`);
const wasm = await glue.default();
// A panic logs its message before it aborts the instance, which fails the
// check.
glue.mlnWebSetPanicHook();

const SIZE = 256;
const view = () => new DataView(wasm.memory.buffer);
function alloc(size, align = 8) {
  const pointer = wasm.mln_web_alloc(size, align);
  new Uint8Array(wasm.memory.buffer, pointer, size).fill(0);
  return pointer;
}
/** A mln_buffer_view of `text`'s UTF-8, by address. */
function text(string) {
  const bytes = new TextEncoder().encode(string);
  const data = alloc(bytes.length, 1);
  new Uint8Array(wasm.memory.buffer, data, bytes.length).set(bytes);
  const pointer = alloc(8, 4);
  view().setUint32(pointer, data, true);
  view().setUint32(pointer + 4, bytes.length, true);
  return pointer;
}
// wasm32 layout of mln_json_document (align 4): size @ 0, kind @ 4, then the
// mln_buffer_view, data @ 8 and size @ 12.
const MLN_JSON_DOCUMENT_SIZE = 16;
const MLN_JSON_DOCUMENT_KIND_TEXT = 2;
const MLN_JSON_DOCUMENT_KIND_WIRE = 3;
/** A mln_json_document of the JSON text `string`, by address. */
function jsonText(string) {
  const bytes = new TextEncoder().encode(string);
  const data = alloc(bytes.length, 1);
  new Uint8Array(wasm.memory.buffer, data, bytes.length).set(bytes);
  const pointer = alloc(MLN_JSON_DOCUMENT_SIZE, 4);
  view().setUint32(pointer, MLN_JSON_DOCUMENT_SIZE, true);
  view().setUint32(pointer + 4, MLN_JSON_DOCUMENT_KIND_TEXT, true);
  view().setUint32(pointer + 8, data, true);
  view().setUint32(pointer + 12, bytes.length, true);
  return pointer;
}
/** A mln_json_document of `value` encoded as `mln_wire` JSON, by address. */
function jsonWireDoc(value) {
  const bytes = glue.encodeJsonWire(value);
  const data = alloc(bytes.length, 1);
  new Uint8Array(wasm.memory.buffer, data, bytes.length).set(bytes);
  const pointer = alloc(MLN_JSON_DOCUMENT_SIZE, 4);
  view().setUint32(pointer, MLN_JSON_DOCUMENT_SIZE, true);
  view().setUint32(pointer + 4, MLN_JSON_DOCUMENT_KIND_WIRE, true);
  view().setUint32(pointer + 8, data, true);
  view().setUint32(pointer + 12, bytes.length, true);
  return pointer;
}
// wasm32 layout of mln_json_value (align 4): size @ 0, kind @ 4, data @ 8, size @ 12.
const MLN_JSON_VALUE_SIZE = 16;
const MLN_JSON_VALUE_KIND_TEXT = 1;
const MLN_JSON_VALUE_KIND_WIRE = 2;
/** A mln_json_value of UTF-8 JSON text `string`, by address. */
function jsonValueText(string) {
  const bytes = new TextEncoder().encode(string);
  const data = alloc(bytes.length, 1);
  new Uint8Array(wasm.memory.buffer, data, bytes.length).set(bytes);
  const pointer = alloc(MLN_JSON_VALUE_SIZE, 4);
  view().setUint32(pointer, MLN_JSON_VALUE_SIZE, true);
  view().setUint32(pointer + 4, MLN_JSON_VALUE_KIND_TEXT, true);
  view().setUint32(pointer + 8, data, true);
  view().setUint32(pointer + 12, bytes.length, true);
  return pointer;
}
/** A mln_json_value of `value` encoded as `mln_wire` JSON, by address. */
function jsonValueWire(value) {
  const bytes = glue.encodeJsonWire(value);
  const data = alloc(bytes.length, 1);
  new Uint8Array(wasm.memory.buffer, data, bytes.length).set(bytes);
  const pointer = alloc(MLN_JSON_VALUE_SIZE, 4);
  view().setUint32(pointer, MLN_JSON_VALUE_SIZE, true);
  view().setUint32(pointer + 4, MLN_JSON_VALUE_KIND_WIRE, true);
  view().setUint32(pointer + 8, data, true);
  view().setUint32(pointer + 12, bytes.length, true);
  return pointer;
}
// wasm32 layout of mln_runtime_options (align 8):
// size @ 0, fields @ 4, asset_path @ 8, cache_path @ 16, registry @ 24,
// user_agent @ 32, worker_thread_count @ 40.
const MLN_RUNTIME_OPTIONS_SIZE = 48;
const MLN_RUNTIME_OPTIONS_REGISTRY_OFFSET = 24;
// A mln_diagnostic for each call, whose message a failure reports.
const DIAGNOSTIC_SIZE = 4 + 4096;
const diagnostic = alloc(DIAGNOSTIC_SIZE, 4);
function check(status, what) {
  if (status === 0) return;
  const bytes = new Uint8Array(
    wasm.memory.buffer,
    diagnostic + 4,
    DIAGNOSTIC_SIZE - 4,
  );
  const message = new TextDecoder().decode(bytes.subarray(0, bytes.indexOf(0)));
  throw new Error(`${what} failed with status ${status}: ${message}`);
}
function prepare() {
  view().setUint32(diagnostic, DIAGNOSTIC_SIZE, true);
  return diagnostic;
}

// Settles the check once the canvas shows the layer, or the check fails.
let settled = null;

// Callbacks, by the key in their user data.
const handlers = new Map();
let nextKey = 1;
// A handler that throws fails the check: the library logs and drops it.
glue.mlnWebSetUpcallDispatcher((name, userData, ...args) => {
  try {
    return handlers.get(userData)?.(name, ...args);
  } catch (error) {
    console.error(`${name}: ${error}`);
    settled?.reject(error);
  }
});
function callback(handler) {
  const key = nextKey++;
  handlers.set(key, handler);
  return key;
}
/** A mln_completion that resolves the returned promise with its status. */
function completion() {
  let resolve;
  const done = new Promise((r) => (resolve = r));
  const pointer = alloc(24);
  view().setUint32(pointer, 24, true);
  view().setUint32(
    pointer + 4,
    glue.mlnWebUpcallPointer("mln_completion_callback"),
    true,
  );
  view().setUint32(
    pointer + 8,
    callback((_, result) => resolve(view().getUint32(result + 4, true))),
    true,
  );
  return { pointer, done };
}

let out = alloc(8);
check(wasm.mln_runtime_create(0, out, prepare()), "mln_runtime_create");
const runtime = view().getBigUint64(out, true);
log("runtime", runtime);

const options = alloc(96);
view().setUint32(options, 96, true);
view().setUint32(options + 8, SIZE, true);
view().setUint32(options + 12, SIZE, true);
view().setFloat64(options + 16, 1, true);
let created = completion();
out = alloc(8);
check(
  wasm.mln_runtime_create_map(
    runtime,
    options,
    out,
    created.pointer,
    prepare(),
  ),
  "mln_runtime_create_map",
);
const map = view().getBigUint64(out, true);
check(await created.done, "the map");
log("map", map);

// Red, with a blue polygon over most of the world that tile workers lay out,
// and a white CJK label below the center, which the browser draws in its
// sans-serif font: the map has system fonts by default, and no glyph PBF is
// fetched for it. The label needs a CJK font on the system.
const style = {
  version: 8,
  glyphs: "https://glyphs.invalid/{fontstack}/{range}.pbf",
  sources: {
    label: {
      type: "geojson",
      data: { type: "Point", coordinates: [0, -40] },
    },
    shape: {
      type: "geojson",
      data: {
        type: "Polygon",
        coordinates: [
          [
            [-170, -80],
            [170, -80],
            [170, 80],
            [-170, 80],
            [-170, -80],
          ],
        ],
      },
    },
  },
  layers: [
    {
      id: "background",
      type: "background",
      paint: { "background-color": "#ff0000" },
    },
    {
      id: "shape",
      type: "fill",
      source: "shape",
      paint: { "fill-color": "#0000ff" },
    },
    {
      id: "label",
      type: "symbol",
      source: "label",
      layout: {
        "text-field": "中文地图",
        "text-font": ["Noto Sans Regular"],
        "text-size": 24,
      },
      paint: { "text-color": "#ffffff" },
    },
  ],
};

/** Whether the scratch canvas shows the label: white pixels. */
function showsLabel() {
  const pixels = scratch.getImageData(0, 0, SIZE, SIZE).data;
  let white = 0;
  for (let i = 0; i < pixels.length; i += 4)
    if (pixels[i] > 200 && pixels[i + 1] > 200 && pixels[i + 2] > 200) white++;
  return white > 20;
}
const styled = completion();
check(
  wasm.mln_map_set_style(map, jsonWireDoc(style), styled.pointer, prepare()),
  "mln_map_set_style",
);

const demand = alloc(16);
view().setUint32(demand, 16, true);
const scratch = new OffscreenCanvas(SIZE, SIZE).getContext("2d", {
  willReadFrequently: true,
});
const batch = alloc(8);
const results = alloc(16);
const abandoned = alloc(16);
const failure = alloc(1024, 1);
const failureLength = alloc(8);
const wake = glue.mlnWebUpcallPointer("mln_wake_callback");
let frames = 0;

/** The message of a failed render target on `targetMap`. */
function failureOf(targetMap) {
  check(
    wasm.mln_map_get_render_failure(
      targetMap,
      failure,
      1024,
      failureLength,
      prepare(),
    ),
    "mln_map_get_render_failure",
  );
  const length = Math.min(view().getUint32(failureLength, true), 1023);
  return new TextDecoder().decode(
    new Uint8Array(wasm.memory.buffer, failure, length),
  );
}

const MLN_STATUS_TARGET_LOST = -8;

/** The status of `targetMap`'s render failure, from its render snapshot. */
function failureStatusOf(targetMap) {
  const snapshot = alloc(56);
  view().setUint32(snapshot, 56, true);
  check(
    wasm.mln_map_get_render_snapshot(targetMap, snapshot, prepare()),
    "mln_map_get_render_snapshot",
  );
  return view().getInt32(snapshot + 44, true); // failure_status
}

/**
 * Attaches an OffscreenCanvas render target to `targetMap` and wires the
 * frame-result drain, demand wake, and (for the caller driver) driver-work
 * service loop. Returns a session controller for demanding frames and ending
 * the attachment cleanly.
 */
function startCanvasSession(
  targetMap,
  { label, canvas = new OffscreenCanvas(SIZE, SIZE), onFrame },
) {
  const handle = glue.mlnWebObjectInsert(canvas);
  const target = alloc(64);
  view().setUint32(target, 64, true);
  view().setUint32(target + 4, 17, true); // MLN_RENDER_TARGET_KIND_WEB_CANVAS
  view().setUint32(target + 8, SIZE, true);
  view().setUint32(target + 12, SIZE, true);
  view().setUint32(target + 16, handle, true);

  let currentLabel = label;
  let currentOnFrame = onFrame;
  let detaching = false;
  let released = false;

  const demandFrame = () => {
    if (!released && !detaching)
      check(
        wasm.mln_map_demand_frame(targetMap, demand, prepare()),
        `${currentLabel}: demand`,
      );
  };

  const attach = alloc(96);
  view().setUint32(attach, 96, true);
  // MLN_RENDER_DRIVER_CALLER_GRAPHICS_THREAD or MLN_RENDER_DRIVER_CORE_WORKER.
  view().setUint32(attach + 4, driver === "caller" ? 2 : 1, true);
  // The frame wake runs in the task that rendered, while the canvas still has
  // the frame.
  view().setUint32(attach + 16, wake, true);
  view().setUint32(
    attach + 20,
    callback(() => {
      if (released || detaching) return;
      view().setBigUint64(batch, 0n, true);
      view().setUint32(results, 16, true);
      check(
        wasm.mln_map_drain_frame_results(targetMap, batch, results, prepare()),
        `${currentLabel}: drain`,
      );
      const count = view().getUint32(results + 12, true);
      const stride = view().getUint32(results + 4, true);
      const first = view().getUint32(results + 8, true);
      let rendered = false;
      let failed = false;
      for (let i = 0; i < count; i++) {
        const disposition = view().getUint32(first + i * stride + 4, true);
        rendered ||= disposition === 0; // MLN_RENDER_RESULT_RENDERED
        failed ||= disposition === 4; // MLN_RENDER_RESULT_FAILED
      }
      wasm.mln_handle_dispose(view().getBigUint64(batch, true), 0);
      if (failed)
        settled?.reject(
          new Error(`${currentLabel} failed: ${failureOf(targetMap)}`),
        );
      if (!rendered) return;
      frames++;
      scratch.clearRect(0, 0, SIZE, SIZE);
      scratch.drawImage(canvas, 0, 0);
      currentOnFrame();
    }),
    true,
  );
  view().setUint32(attach + 40, wake, true);
  view().setUint32(attach + 44, callback(demandFrame), true);
  if (driver === "caller") {
    // The driver-work wake can run inside a library call, so the service runs
    // in a microtask of its own.
    let queued = false;
    view().setUint32(attach + 64, wake, true);
    view().setUint32(
      attach + 68,
      callback(() => {
        if (queued) return;
        queued = true;
        queueMicrotask(() => {
          queued = false;
          if (!released)
            check(
              wasm.mln_map_service_driver_work(targetMap, prepare()),
              `${currentLabel}: service`,
            );
        });
      }),
      true,
    );
  }

  const attached = completion();
  check(
    wasm.mln_map_attach_target(
      targetMap,
      target,
      0n,
      attach,
      attached.pointer,
      prepare(),
    ),
    `${currentLabel}: mln_map_attach_target`,
  );

  return {
    attached: attached.done,
    demandFrame,
    setLabel(nextLabel) {
      currentLabel = nextLabel;
    },
    setOnFrame(nextOnFrame) {
      currentOnFrame = nextOnFrame;
    },
    async detach() {
      detaching = true;
      const detached = completion();
      check(
        wasm.mln_map_detach_target(targetMap, detached.pointer, prepare()),
        `${currentLabel}: mln_map_detach_target`,
      );
      check(await detached.done, `${currentLabel}: the detach`);
      released = true;
      wasm.mln_web_object_release(handle);
    },
    async cancel(outcome, timer) {
      const detached = completion();
      check(
        wasm.mln_map_detach_target(targetMap, detached.pointer, prepare()),
        `${currentLabel}: mln_map_detach_target`,
      );
      check(
        await Promise.race([detached.done, outcome]).finally(() =>
          clearTimeout(timer),
        ),
        `${currentLabel}: the detach`,
      );
      released = true;
      wasm.mln_web_object_release(handle);
    },
    abandon() {
      detaching = true;
      view().setUint32(abandoned, 16, true);
      check(
        wasm.mln_map_abandon_target(targetMap, false, abandoned, prepare()),
        `${currentLabel}: mln_map_abandon_target`,
      );
      released = true;
      wasm.mln_web_object_release(handle);
    },
  };
}

/**
 * Attaches a target on a device of its own to `canvas`, renders until the
 * canvas shows the layer, and ends the target by `end`: "detach" detaches it,
 * "abandon" abandons it, and "lose" loses its WebGL2 context, waits for the
 * session to fail, and detaches it. "cancel" detaches it before its attach
 * completes, which must not wait for the attach. `attaching` runs once the
 * attach call returns, before the attach completes.
 */
async function show(
  label,
  end,
  canvas = new OffscreenCanvas(SIZE, SIZE),
  attaching = () => {},
) {
  let isShown = (r, g, b) => b > 200 && r < 50 && showsLabel();
  // What the last frame showed. A map that is done drawing renders no more
  // frames, so a timer, not a frame, fails the check.
  let seen = "no frame";
  const outcome = new Promise(
    (resolve, reject) => (settled = { resolve, reject }),
  );
  const timer = setTimeout(
    () => settled.reject(new Error(`${label}: after 60 s, ${seen}`)),
    60000,
  );
  outcome.finally(() => clearTimeout(timer)).catch(() => {});

  const session = startCanvasSession(map, {
    label,
    canvas,
    onFrame() {
      const [r, g, b] = scratch.getImageData(SIZE / 2, SIZE / 2, 1, 1).data;
      if (isShown(r, g, b)) settled.resolve();
      seen = `the center ${[r, g, b]}`;
    },
  });
  attaching();
  if (end === "cancel") {
    await session.cancel(outcome, timer);
    log(label, "detached before its attach completed");
    return;
  }
  // The session's timer also ends an attach that never completes.
  check(
    await Promise.race([session.attached, outcome]),
    `${label}: the attach`,
  );
  log(label, "attached");
  check(await styled.done, "the style");
  session.demandFrame();
  await outcome;
  log(label, "shown; ending it with", end);

  if (end === "lose") {
    // The library's context on the canvas.
    lostContext = canvas
      .getContext("webgl2")
      .getExtension("WEBGL_lose_context");
    const failed = new Promise(
      (resolve) => (settled = { resolve: () => {}, reject: resolve }),
    );
    const timer = setTimeout(
      () =>
        settled.reject(
          new Error(`${label}: no failure 60 s after losing its context`),
        ),
      60000,
    );
    lostContext.loseContext();
    session.demandFrame();
    const error = await failed.finally(() => clearTimeout(timer));
    if (failureStatusOf(map) !== MLN_STATUS_TARGET_LOST) throw error;
    log(label, "failed with its context lost");
  }
  if (end === "preempt" || end === "closed-ports") {
    const preempted = [...liveWorkers];
    if (preempted.length === 0)
      throw new Error(`${label}: expected live tile workers`);
    const spawnedBefore = spawned;
    let repliesBefore = tileWorkerReplies;
    if (end === "preempt") {
      for (const w of preempted) NativeWorker.prototype.terminate.call(w);
    } else {
      // Simulate WebKit Networking process restart: close every MessagePort in
      // this worker AND in every tile worker (each context's local pump
      // MessageChannel). Tile workers multiplex over Worker.postMessage, so
      // both pumps self-heal without respawning any worker.
      const workerClosed = await Promise.all(
        preempted.map((w) => closeWorkerChannels(w)),
      );
      if (workerClosed.some((count) => count === 0)) {
        throw new Error(
          `${label}: expected active MessageChannels in every tile worker (${workerClosed.join(", ")})`,
        );
      }
      const channels = [...activeChannels];
      activeChannels.clear();
      if (channels.length === 0)
        throw new Error(`${label}: expected active MessageChannels`);
      for (const ch of channels) {
        ch.port1.close();
        ch.port2.close();
      }
      repliesBefore = tileWorkerReplies;
    }
    isShown = (r, g, b) => g > 200 && r < 50 && b < 50;
    const recovered = new Promise(
      (resolve, reject) => (settled = { resolve, reject }),
    );
    const recoveryTimer = setTimeout(
      () => settled.reject(new Error(`${label}: after 60 s, ${seen}`)),
      60000,
    );
    const greenStyle = {
      ...style,
      sources: { recovered: style.sources.shape },
      layers: [
        {
          id: "recovered",
          type: "fill",
          source: "recovered",
          paint: { "fill-color": "#00ff00" },
        },
      ],
    };
    if (end === "preempt") {
      await glue.mlnWebEnsureTileWorkers(150);
      if (spawned <= spawnedBefore)
        throw new Error(
          `${label}: expected replacement workers (${spawnedBefore} -> ${spawned})`,
        );
    }
    const restyled = completion();
    check(
      wasm.mln_map_set_style(
        map,
        jsonText(JSON.stringify(greenStyle)),
        restyled.pointer,
        prepare(),
      ),
      `${label}: set green style`,
    );
    check(await restyled.done, `${label}: green style`);
    session.demandFrame();
    await recovered.finally(() => clearTimeout(recoveryTimer));
    if (end === "preempt") {
      if (preempted.some((w) => liveWorkers.has(w)))
        throw new Error(`${label}: preempted worker was not terminated`);
    } else {
      if (spawned !== spawnedBefore)
        throw new Error(
          `${label}: tile workers should not respawn on closed MessagePorts (${spawnedBefore} -> ${spawned})`,
        );
      if (!preempted.every((w) => liveWorkers.has(w)))
        throw new Error(`${label}: tile worker unexpectedly terminated`);
      if (tileWorkerReplies <= repliesBefore)
        throw new Error(
          `${label}: expected fresh tile worker replies after closing MessageChannels (${repliesBefore} -> ${tileWorkerReplies})`,
        );
    }
    const restored = completion();
    check(
      wasm.mln_map_set_style(
        map,
        jsonText(JSON.stringify(style)),
        restored.pointer,
        prepare(),
      ),
      `${label}: restore style`,
    );
    check(await restored.done, `${label}: restore style`);
    log(label, "recovered");
  }

  if (
    end === "detach" ||
    end === "lose" ||
    end === "preempt" ||
    end === "closed-ports"
  ) {
    await session.detach();
  } else {
    session.abandon();
  }
}

// The `WEBGL_lose_context` of the context that a "lose" session lost.
let lostContext = null;

/**
 * A session whose WebGL2 context the browser loses fails. A session attached
 * to the canvas while the context is lost detaches without waiting for it,
 * and another renders once the browser restores it.
 */
async function showAfterContextLoss() {
  const canvas = new OffscreenCanvas(SIZE, SIZE);
  await show("the session that loses its context", "lose", canvas);
  if (!canvas.getContext("webgl2").isContextLost())
    throw new Error("the lost context was restored before a session asked");
  await show("a session detached while its context is lost", "cancel", canvas);
  await show("the session after the restore", "detach", canvas, () =>
    setTimeout(() => lostContext.restoreContext()),
  );
}

// Each session asks the browser for a device of its own, which must render
// after the sessions before it ended either way.
/**
 * Wraps a host WebGL2RenderingContext, attaches a borrowed WebGLTexture ring
 * (with depth textures and QueueOrder sync), dirties host GL state before each
 * service/frame, checks that the map renders into the borrowed texture without
 * clearing the host canvas's default framebuffer, and replaces the ring once.
 */
async function showBorrowedWebGl() {
  const canvas = new OffscreenCanvas(SIZE, SIZE);
  const gl = canvas.getContext("webgl2", {
    alpha: true,
    premultipliedAlpha: true,
    preserveDrawingBuffer: true,
  });
  if (!gl) throw new Error("borrowed WebGL: no webgl2 context");

  // Paint the host canvas's default framebuffer pure green so we can verify
  // mln-rs never clobbers FBO 0.
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  gl.viewport(0, 0, SIZE, SIZE);
  gl.clearColor(0, 1, 0, 1);
  gl.clear(gl.COLOR_BUFFER_BIT);

  // Cover both paths across the driver matrix: `caller` uses QueueOrder with
  // host-provided depth textures (matching maplibre-compose/Skiko), and `core`
  // uses CpuComplete with a color-only ring (target-owned depth texture).
  const withHostDepth = driver === "caller";
  const expectedSyncKind = withHostDepth ? 2 : 0; // QueueOrder vs CpuComplete
  const producerSyncFlag = withHostDepth ? 1 << 2 : 1 << 0;

  const makeRing = () => {
    const colors = [];
    const depths = [];
    for (let i = 0; i < 2; i++) {
      const color = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, color);
      gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA8, SIZE, SIZE);
      colors.push(color);

      if (withHostDepth) {
        const depth = gl.createTexture();
        gl.bindTexture(gl.TEXTURE_2D, depth);
        gl.texStorage2D(gl.TEXTURE_2D, 1, gl.DEPTH24_STENCIL8, SIZE, SIZE);
        depths.push(depth);
      }
    }
    gl.bindTexture(gl.TEXTURE_2D, null);
    return { colors, depths };
  };

  // A dummy PBO and FBO to dirty host WebGL2 state like Skiko does.
  const pbo = gl.createBuffer();
  gl.bindBuffer(gl.PIXEL_UNPACK_BUFFER, pbo);
  gl.bufferData(gl.PIXEL_UNPACK_BUFFER, 64, gl.STATIC_DRAW);
  gl.bindBuffer(gl.PIXEL_UNPACK_BUFFER, null);
  const readFbo = gl.createFramebuffer();
  const dirtyHostState = () => {
    gl.bindBuffer(gl.PIXEL_UNPACK_BUFFER, pbo);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, 1);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, 1);
    gl.pixelStorei(gl.UNPACK_ROW_LENGTH, 17);
    gl.enable(gl.POLYGON_OFFSET_FILL);
    gl.bindFramebuffer(gl.FRAMEBUFFER, readFbo);
  };

  const contextHandle = glue.mlnWebObjectInsert(gl);
  const deviceDesc = alloc(64);
  view().setUint32(deviceDesc, 64, true); // sizeof(mln_gpu_device_descriptor) on wasm32
  view().setUint32(deviceDesc + 4, 6, true); // MLN_GPU_DEVICE_KIND_WEB_GL
  view().setUint32(deviceDesc + 8, contextHandle, true);
  out = alloc(8);
  check(
    wasm.mln_gpu_device_wrap(deviceDesc, out, prepare()),
    "borrowed WebGL: wrap",
  );
  const device = view().getBigUint64(out, true);
  wasm.mln_web_object_release(contextHandle);

  const caps = alloc(28);
  view().setUint32(caps, 28, true);
  check(
    wasm.mln_gpu_device_get_capabilities(device, caps, prepare()),
    "borrowed WebGL: capabilities",
  );
  const targetKinds = view().getUint32(caps + 8, true);
  const syncKinds = view().getUint32(caps + 16, true);
  const depthFormats = view().getUint32(caps + 20, true);
  if ((targetKinds & (1 << 19)) === 0)
    throw new Error(`borrowed WebGL: missing target kind (${targetKinds})`);
  if ((syncKinds & (1 << 2)) === 0)
    throw new Error(`borrowed WebGL: missing QueueOrder sync (${syncKinds})`);
  if (depthFormats === 0)
    throw new Error("borrowed WebGL: missing depth formats");

  const makeTarget = (ring) => {
    const colorHandles = ring.colors.map((t) => glue.mlnWebObjectInsert(t));
    const depthHandles = ring.depths.map((t) => glue.mlnWebObjectInsert(t));
    const colorArray = alloc(colorHandles.length * 4, 4);
    const depthArray = depthHandles.length
      ? alloc(depthHandles.length * 4, 4)
      : 0;
    colorHandles.forEach((h, i) =>
      view().setUint32(colorArray + i * 4, h, true),
    );
    depthHandles.forEach((h, i) =>
      view().setUint32(depthArray + i * 4, h, true),
    );
    const target = alloc(64);
    view().setUint32(target, 64, true);
    view().setUint32(target + 4, 20, true); // MLN_RENDER_TARGET_KIND_WEB_GL_BORROWED_TEXTURES
    view().setUint32(target + 8, SIZE, true);
    view().setUint32(target + 12, SIZE, true);
    view().setUint32(target + 16, SIZE, true);
    view().setUint32(target + 20, SIZE, true);
    view().setUint32(target + 24, colorArray, true);
    view().setUint32(target + 28, colorHandles.length, true);
    view().setUint32(target + 32, depthArray, true);
    view().setUint32(target + 36, depthHandles.length, true);
    return { target, handles: [...colorHandles, ...depthHandles] };
  };

  let activeRing = makeRing();
  const initialTarget = makeTarget(activeRing);

  let detaching = false;
  let released = false;
  let swapping = false;
  let replaced = false;
  let seen = "no borrowed frame";
  const outcome = new Promise(
    (resolve, reject) => (settled = { resolve, reject }),
  );
  const timer = setTimeout(
    () => settled.reject(new Error(`borrowed WebGL: after 60 s, ${seen}`)),
    60000,
  );
  outcome.finally(() => clearTimeout(timer)).catch(() => {});

  const demandFrame = () => {
    if (!released && !detaching) {
      dirtyHostState();
      check(
        wasm.mln_map_demand_frame(map, demand, prepare()),
        "borrowed WebGL: demand",
      );
    }
  };

  const syncBuf = alloc(24);
  const frameInfo = alloc(32);
  const textureBuf = alloc(64);
  const acquiredOut = alloc(8);
  const pixels = new Uint8Array(SIZE * SIZE * 4);
  const hostPixel = new Uint8Array(4);

  const attach = alloc(96);
  view().setUint32(attach, 96, true);
  view().setUint32(attach + 4, driver === "caller" ? 2 : 1, true);
  view().setUint32(attach + 8, producerSyncFlag, true);
  view().setUint32(attach + 16, wake, true);
  view().setUint32(
    attach + 20,
    callback(() => {
      if (released || detaching) return;
      view().setBigUint64(batch, 0n, true);
      view().setUint32(results, 16, true);
      check(
        wasm.mln_map_drain_frame_results(map, batch, results, prepare()),
        "borrowed WebGL: drain",
      );
      const count = view().getUint32(results + 12, true);
      const stride = view().getUint32(results + 4, true);
      const first = view().getUint32(results + 8, true);
      let rendered = false;
      let failed = false;
      for (let i = 0; i < count; i++) {
        const disposition = view().getUint32(first + i * stride + 4, true);
        rendered ||= disposition === 0;
        failed ||= disposition === 4;
      }
      wasm.mln_handle_dispose(view().getBigUint64(batch, true), 0);
      if (failed)
        settled.reject(new Error(`borrowed WebGL failed: ${failureOf(map)}`));
      if (!rendered) return;

      view().setBigUint64(acquiredOut, 0n, true);
      check(
        wasm.mln_map_acquire_frame(map, acquiredOut, prepare()),
        "borrowed WebGL: acquire",
      );
      const frame = view().getBigUint64(acquiredOut, true);
      if (frame === 0n) return;

      view().setUint32(syncBuf, 24, true);
      check(
        wasm.mln_acquired_frame_get_producer_sync(frame, syncBuf, prepare()),
        "borrowed WebGL: producer sync",
      );
      const producerSync = view().getUint32(syncBuf + 4, true);
      if (producerSync !== expectedSyncKind)
        throw new Error(
          `expected sync ${expectedSyncKind}, got ${producerSync}`,
        );

      view().setUint32(frameInfo, 32, true);
      check(
        wasm.mln_acquired_frame_get_info(frame, frameInfo, prepare()),
        "borrowed WebGL: get info",
      );
      const slot = view().getUint32(frameInfo + 24, true);
      view().setUint32(textureBuf, 64, true); // sizeof(mln_acquired_frame_texture) on wasm32
      check(
        wasm.mln_acquired_frame_get_texture(
          frame,
          4, // MLN_ACQUIRED_FRAME_TEXTURE_KIND_WEB_GL
          textureBuf,
          prepare(),
        ),
        "borrowed WebGL: get texture",
      );
      const texHandle = view().getUint32(textureBuf + 8, true);
      const glTarget = view().getUint32(textureBuf + 12, true);
      const depthHandle = view().getUint32(textureBuf + 16, true);
      const colorTexture = glue.mlnWebObjectGet(texHandle);
      const depthTexture = depthHandle
        ? glue.mlnWebObjectGet(depthHandle)
        : null;
      if (glTarget !== gl.TEXTURE_2D)
        throw new Error(`unexpected target ${glTarget}`);
      if (!swapping) {
        if (colorTexture !== activeRing.colors[slot])
          throw new Error("color texture mismatch");
        if (withHostDepth) {
          if (depthTexture !== activeRing.depths[slot])
            throw new Error("depth texture mismatch");
        } else if (depthHandle !== 0) {
          throw new Error(`unexpected depth handle ${depthHandle}`);
        }
      }

      // Read back the borrowed texture through our own FBO.
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
      gl.bindFramebuffer(gl.FRAMEBUFFER, readFbo);
      gl.framebufferTexture2D(
        gl.FRAMEBUFFER,
        gl.COLOR_ATTACHMENT0,
        gl.TEXTURE_2D,
        colorTexture,
        0,
      );
      gl.readPixels(0, 0, SIZE, SIZE, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
      gl.framebufferTexture2D(
        gl.FRAMEBUFFER,
        gl.COLOR_ATTACHMENT0,
        gl.TEXTURE_2D,
        null,
        0,
      );

      // Verify host default framebuffer (FBO 0) stayed green.
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, hostPixel);
      if (hostPixel[0] !== 0 || hostPixel[1] !== 255 || hostPixel[2] !== 0)
        throw new Error(`host FBO 0 was clobbered: [${hostPixel}]`);

      view().setUint32(syncBuf, 24, true);
      view().setUint32(syncBuf + 4, expectedSyncKind, true);
      view().setBigUint64(syncBuf + 8, 0n, true);
      view().setBigUint64(syncBuf + 16, 0n, true);
      check(
        wasm.mln_acquired_frame_release(frame, syncBuf, prepare()),
        "borrowed WebGL: release frame",
      );

      frames++;
      const center = ((SIZE / 2) * SIZE + SIZE / 2) * 4;
      const [r, g, b] = [
        pixels[center],
        pixels[center + 1],
        pixels[center + 2],
      ];
      let white = 0;
      for (let i = 0; i < pixels.length; i += 4)
        if (pixels[i] > 200 && pixels[i + 1] > 200 && pixels[i + 2] > 200)
          white++;
      seen = `borrowed center ${[r, g, b]}, white=${white}, replaced=${replaced}`;
      if (b > 200 && r < 50 && white > 20) {
        if (!swapping && !replaced) {
          swapping = true;
          const nextRing = makeRing();
          const nextTarget = makeTarget(nextRing);
          const swapDone = completion();
          dirtyHostState();
          check(
            wasm.mln_map_set_target(
              map,
              nextTarget.target,
              swapDone.pointer,
              prepare(),
            ),
            "borrowed WebGL: set_target",
          );
          nextTarget.handles.forEach((h) => wasm.mln_web_object_release(h));
          swapDone.done
            .then((status) => {
              check(status, "borrowed WebGL: set_target completion");
              activeRing = nextRing;
              swapping = false;
              replaced = true;
              demandFrame();
            })
            .catch((error) => settled.reject(error));
        } else if (replaced && colorTexture === activeRing.colors[slot]) {
          settled.resolve();
        }
      }
    }),
    true,
  );
  view().setUint32(attach + 40, wake, true);
  view().setUint32(attach + 44, callback(demandFrame), true);
  if (driver === "caller") {
    let queued = false;
    view().setUint32(attach + 64, wake, true);
    view().setUint32(
      attach + 68,
      callback(() => {
        if (queued) return;
        queued = true;
        queueMicrotask(() => {
          queued = false;
          if (!released) {
            dirtyHostState();
            check(
              wasm.mln_map_service_driver_work(map, prepare()),
              "borrowed WebGL: service",
            );
          }
        });
      }),
      true,
    );
  }

  const attached = completion();
  dirtyHostState();
  check(
    wasm.mln_map_attach_target(
      map,
      initialTarget.target,
      device,
      attach,
      attached.pointer,
      prepare(),
    ),
    "borrowed WebGL: attach",
  );
  initialTarget.handles.forEach((h) => wasm.mln_web_object_release(h));
  check(await attached.done, "borrowed WebGL: the attach");
  log("borrowed WebGL attached");
  check(await styled.done, "the style");
  demandFrame();
  await outcome;
  detaching = true;
  log("borrowed WebGL shown and replaced; detaching");

  const detached = completion();
  check(
    wasm.mln_map_detach_target(map, detached.pointer, prepare()),
    "borrowed WebGL: detach",
  );
  check(await detached.done, "borrowed WebGL: the detach");
  released = true;
  wasm.mln_handle_dispose(device, 0);
}

/**
 * Registers an async `plugin_source.h` GeoJSON source and loads the separately
 * compiled WebAssembly test plugin (`/test-plugin.wasm`) into a custom
 * `mln_registry` via `MLN_PLUGIN_MODULE_KIND_WEB_MODULE` using the stock
 * `tile_worker.js`. Verifies invalid `WEB_MODULE` error handling, expression
 * evaluation (`test.double`, `test.config-tag`), projection propagation
 * (`test:dynamic-planar`), two-memory `GEOMETRY_TILES` layout & rendering
 * (`test.dynamic-layer` painting green over red), and clean teardown.
 */
async function showPluginSourceAndLayer() {
  const bytesView = (bytes) => {
    const data = alloc(bytes.length, 4);
    new Uint8Array(wasm.memory.buffer, data, bytes.length).set(bytes);
    const pointer = alloc(8, 4);
    view().setUint32(pointer, data, true);
    view().setUint32(pointer + 4, bytes.length, true);
    return { pointer, data, size: bytes.length };
  };
  const strView = (s) => bytesView(new TextEncoder().encode(s));
  const readDiagnostic = () => {
    const bytes = new Uint8Array(
      wasm.memory.buffer,
      diagnostic + 4,
      DIAGNOSTIC_SIZE - 4,
    );
    const nul = bytes.indexOf(0);
    return new TextDecoder().decode(
      nul === -1 ? bytes : bytes.subarray(0, nul),
    );
  };

  const pluginResponse = await fetch("/test-plugin.wasm");
  if (!pluginResponse.ok)
    throw new Error(
      `plugin: failed to fetch /test-plugin.wasm (${pluginResponse.status})`,
    );
  const pluginModule = await WebAssembly.compileStreaming(pluginResponse);

  const outHandle = alloc(8, 8);

  // Verify invalid `WEB_MODULE` inputs return clean diagnostic errors.
  {
    view().setBigUint64(outHandle, 0n, true);
    check(
      wasm.mln_registry_builder_create(0, outHandle, prepare()),
      "plugin error check: mln_registry_builder_create",
    );
    const errBuilder = view().getBigUint64(outHandle, true);
    try {
      const badObjStatus = glue.loadWebPlugin(
        glue,
        wasm,
        errBuilder,
        { notAModule: true },
        null,
        prepare(),
      );
      if (badObjStatus === 0)
        throw new Error("plugin: non-WebAssembly.Module unexpectedly loaded");
      if (!readDiagnostic())
        throw new Error(
          "plugin: non-WebAssembly.Module returned empty diagnostic",
        );

      const emptyModule = await WebAssembly.compile(
        new Uint8Array([0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00]),
      );
      const missingExportsStatus = glue.loadWebPlugin(
        glue,
        wasm,
        errBuilder,
        emptyModule,
        null,
        prepare(),
      );
      if (missingExportsStatus === 0)
        throw new Error("plugin: empty WebAssembly.Module unexpectedly loaded");
      if (!readDiagnostic())
        throw new Error(
          "plugin: empty WebAssembly.Module returned empty diagnostic",
        );

      const nullModDesc = alloc(32, 4);
      view().setUint32(nullModDesc + 0, 32, true);
      view().setUint32(nullModDesc + 4, 3, true); // MLN_PLUGIN_MODULE_KIND_WEB_MODULE
      view().setUint32(nullModDesc + 8, 0, true); // MLN_WEB_OBJECT_NULL
      const nullModStatus = wasm.mln_registry_builder_load_plugin(
        errBuilder,
        nullModDesc,
        prepare(),
      );
      if (nullModStatus === 0)
        throw new Error("plugin: null web_module handle unexpectedly loaded");
    } finally {
      wasm.mln_handle_dispose(errBuilder, 0);
    }
  }

  // Plugin source: asynchronously delivers a GeoJSON feature for every requested tile
  // encoded directly from a JS object via `encodeJsonWire` (no `JSON.stringify`).
  const tileGeoJsonBytes = glue.encodeJsonWire({
    type: "FeatureCollection",
    features: [
      {
        type: "Feature",
        properties: {},
        geometry: { type: "Point", coordinates: [0, 0] },
      },
    ],
  });
  const tileGeoJsonPtr = alloc(tileGeoJsonBytes.length, 1);
  new Uint8Array(
    wasm.memory.buffer,
    tileGeoJsonPtr,
    tileGeoJsonBytes.length,
  ).set(tileGeoJsonBytes);
  // wasm32 layout of mln_plugin_tile_response (size 48, align 8):
  // size @ 0, kind @ 4, data.geojson.json (mln_json_value) @ 8..24, times @ 24..48.
  const tileResponse = alloc(48, 8);
  view().setUint32(tileResponse + 0, 48, true);
  view().setUint32(tileResponse + 4, 1, true); // MLN_PLUGIN_TILE_RESPONSE_GEOJSON
  view().setUint32(tileResponse + 8, MLN_JSON_VALUE_SIZE, true);
  view().setUint32(tileResponse + 12, MLN_JSON_VALUE_KIND_WIRE, true);
  view().setUint32(tileResponse + 16, tileGeoJsonPtr, true);
  view().setUint32(tileResponse + 20, tileGeoJsonBytes.length, true);

  let fetchCount = 0;
  let seenProjection = "";
  let sourceReleased = false;
  const sourceKey = callback((name, ...args) => {
    if (name === "mln_plugin_source_fetch_tile_callback") {
      const [info, request] = args;
      // wasm32 layout of mln_plugin_tile_fetch_info: projection_name @ 36.
      const projPtr = view().getUint32(info + 36, true);
      const projLen = view().getUint32(info + 40, true);
      if (projPtr !== 0 && projLen > 0) {
        seenProjection = new TextDecoder().decode(
          new Uint8Array(wasm.memory.buffer, projPtr, projLen),
        );
      }
      fetchCount++;
      queueMicrotask(() => {
        check(
          wasm.mln_tile_request_deliver(request, tileResponse, prepare()),
          "plugin source: deliver",
        );
      });
    } else if (name === "mln_user_data_release") {
      sourceReleased = true;
    }
  });

  const sourceName = strView("test.web-plugin-source");
  const sourceOpts = alloc(120, 8);
  view().setUint32(sourceOpts + 0, 120, true);
  view().setUint32(sourceOpts + 8, sourceName.data, true);
  view().setUint32(sourceOpts + 12, sourceName.size, true);
  view().setUint32(sourceOpts + 16, 1, true); // MLN_PLUGIN_SOURCE_KIND_GEOMETRY

  const sourceHandler = alloc(32, 8);
  view().setUint32(sourceHandler + 0, 32, true);
  view().setUint32(
    sourceHandler + 4,
    glue.mlnWebUpcallPointer("mln_plugin_source_fetch_tile_callback"),
    true,
  );
  view().setUint32(
    sourceHandler + 8,
    glue.mlnWebUpcallPointer("mln_plugin_source_cancel_tile_callback"),
    true,
  );
  view().setUint32(sourceHandler + 12, sourceKey, true);
  view().setUint32(
    sourceHandler + 16,
    glue.mlnWebUpcallPointer("mln_user_data_release"),
    true,
  );

  const pluginConfig = new TextEncoder().encode(
    JSON.stringify({ color: [0, 1, 0, 1], tag: "wasm-ok" }),
  );

  view().setBigUint64(outHandle, 0n, true);
  check(
    wasm.mln_registry_builder_create(1, outHandle, prepare()),
    "plugin: mln_registry_builder_create",
  );
  const builder = view().getBigUint64(outHandle, true);
  check(
    wasm.mln_registry_builder_register_source_type(
      builder,
      sourceOpts,
      sourceHandler,
      prepare(),
    ),
    "plugin: mln_registry_builder_register_source_type",
  );
  check(
    glue.loadWebPlugin(
      glue,
      wasm,
      builder,
      pluginModule,
      pluginConfig,
      prepare(),
    ),
    "plugin: mln_registry_builder_load_plugin",
  );

  view().setBigUint64(outHandle, 0n, true);
  check(
    wasm.mln_registry_builder_build(builder, outHandle, prepare()),
    "plugin: mln_registry_builder_build",
  );
  const registry = view().getBigUint64(outHandle, true);
  wasm.mln_handle_dispose(builder, 0);

  // Verify expression plugins and config propagation via standalone expression evaluation
  // (exercising both JSON text and `mln_wire` binary JSON inputs).
  const evalExpr = (exprJson, useWire = false) => {
    // wasm32 layout of mln_style_expression_options (size 32, align 8):
    // size @ 0, fields @ 4, expected_type @ 8, registry @ 24.
    const exprOpts = alloc(32, 8);
    view().setUint32(exprOpts + 0, 32, true);
    view().setUint32(exprOpts + 4, 1 << 1, true); // MLN_STYLE_EXPRESSION_OPTION_REGISTRY
    view().setBigUint64(exprOpts + 24, registry, true);
    view().setBigUint64(outHandle, 0n, true);
    const exprInput = useWire
      ? jsonValueWire(JSON.parse(exprJson))
      : jsonValueText(exprJson);
    check(
      wasm.mln_style_expression_create(
        exprInput,
        exprOpts,
        outHandle,
        prepare(),
      ),
      `plugin expr create (${exprJson})`,
    );
    const expr = view().getBigUint64(outHandle, true);
    try {
      const outBuf = alloc(256, 1);
      const outLen = alloc(4, 4);
      check(
        wasm.mln_style_expression_evaluate(
          expr,
          0,
          outBuf,
          256,
          outLen,
          prepare(),
        ),
        `plugin expr evaluate (${exprJson})`,
      );
      const len = view().getUint32(outLen, true);
      return JSON.parse(
        new TextDecoder().decode(
          new Uint8Array(wasm.memory.buffer, outBuf, len),
        ),
      );
    } finally {
      wasm.mln_handle_dispose(expr, 0);
    }
  };

  const doubled = evalExpr('["test.double", 21]', false);
  const doubledWire = evalExpr('["test.double", 21]', true);
  if (doubled !== 42 || doubledWire !== 42)
    throw new Error(
      `plugin expr test.double(21) returned text=${JSON.stringify(doubled)} wire=${JSON.stringify(doubledWire)}, expected 42`,
    );
  const configTag = evalExpr('["test.config-tag"]', true);
  if (configTag !== "wasm-ok")
    throw new Error(
      `plugin expr test.config-tag() returned ${JSON.stringify(configTag)}, expected "wasm-ok"`,
    );
  log("plugin expressions evaluated", { doubled, configTag });

  const runtimeOpts = alloc(MLN_RUNTIME_OPTIONS_SIZE, 8);
  view().setUint32(runtimeOpts + 0, MLN_RUNTIME_OPTIONS_SIZE, true);
  view().setBigUint64(
    runtimeOpts + MLN_RUNTIME_OPTIONS_REGISTRY_OFFSET,
    registry,
    true,
  );
  view().setBigUint64(outHandle, 0n, true);
  check(
    wasm.mln_runtime_create(runtimeOpts, outHandle, prepare()),
    "plugin: mln_runtime_create",
  );
  const pluginRuntime = view().getBigUint64(outHandle, true);
  wasm.mln_handle_dispose(registry, 0);

  const mapCreated = completion();
  view().setBigUint64(outHandle, 0n, true);
  check(
    wasm.mln_runtime_create_map(
      pluginRuntime,
      options,
      outHandle,
      mapCreated.pointer,
      prepare(),
    ),
    "plugin: mln_runtime_create_map",
  );
  const pluginMap = view().getBigUint64(outHandle, true);
  check(await mapCreated.done, "plugin: the map");

  const pluginStyle = {
    version: 8,
    projection: { type: "test:dynamic-planar" },
    sprite: [
      {
        id: "marker",
        "org.maplibre.mlnrs:type": "test.pulse",
        "org.maplibre.mlnrs:assets": { gpu: {}, cpu: {} },
      },
      {
        id: "art",
        "org.maplibre.mlnrs:type": "svg",
        "org.maplibre.mlnrs:assets": {
          dot: {
            inline:
              '<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24"><circle cx="12" cy="12" r="11" fill="yellow"/></svg>',
          },
        },
      },
    ],
    sources: {
      "plugin-src": { type: "test.web-plugin-source" },
    },
    layers: [
      {
        id: "bg",
        type: "background",
        paint: {
          "background-color": [
            "case",
            ["==", ["test.config-tag"], "wasm-ok"],
            "#ff0000",
            "#0000ff",
          ],
          "background-opacity": ["test.double", 0.5],
        },
      },
      {
        id: "plugin-quad",
        type: "test.dynamic-layer",
        source: "plugin-src",
      },
      ...["marker:cpu", "marker:gpu", "art:dot"].map((name, index) => ({
        id: name,
        type: "symbol",
        source: "plugin-src",
        layout: {
          "icon-image": name,
          "icon-allow-overlap": true,
          "icon-offset": [
            [-40, 0],
            [40, 0],
            [0, 40],
          ][index],
        },
      })),
    ],
  };
  const pluginStyled = completion();
  check(
    wasm.mln_map_set_style(
      pluginMap,
      jsonText(JSON.stringify(pluginStyle)),
      pluginStyled.pointer,
      prepare(),
    ),
    "plugin: mln_map_set_style",
  );

  const canvas = new OffscreenCanvas(SIZE, SIZE);
  const handle = glue.mlnWebObjectInsert(canvas);
  const target = alloc(64);
  view().setUint32(target, 64, true);
  view().setUint32(target + 4, 17, true); // MLN_RENDER_TARGET_KIND_WEB_CANVAS
  view().setUint32(target + 8, SIZE, true);
  view().setUint32(target + 12, SIZE, true);
  view().setUint32(target + 16, handle, true);

  let detaching = false;
  let released = false;
  let seen = "no plugin frame";
  const outcome = new Promise(
    (resolve, reject) => (settled = { resolve, reject }),
  );
  const timer = setTimeout(
    () => settled.reject(new Error(`plugin: after 60 s, ${seen}`)),
    60000,
  );
  outcome.finally(() => clearTimeout(timer)).catch(() => {});

  const demandFrame = () => {
    if (!released && !detaching)
      check(
        wasm.mln_map_demand_frame(pluginMap, demand, prepare()),
        "plugin: demand",
      );
  };

  const attach = alloc(96);
  view().setUint32(attach, 96, true);
  view().setUint32(attach + 4, driver === "caller" ? 2 : 1, true);
  view().setUint32(attach + 16, wake, true);
  view().setUint32(
    attach + 20,
    callback(() => {
      if (released || detaching) return;
      view().setBigUint64(batch, 0n, true);
      view().setUint32(results, 16, true);
      check(
        wasm.mln_map_drain_frame_results(pluginMap, batch, results, prepare()),
        "plugin: drain",
      );
      const count = view().getUint32(results + 12, true);
      const stride = view().getUint32(results + 4, true);
      const first = view().getUint32(results + 8, true);
      let rendered = false;
      let failed = false;
      for (let i = 0; i < count; i++) {
        const disposition = view().getUint32(first + i * stride + 4, true);
        rendered ||= disposition === 0;
        failed ||= disposition === 4;
      }
      wasm.mln_handle_dispose(view().getBigUint64(batch, true), 0);
      if (failed)
        settled.reject(new Error(`plugin failed: ${failureOf(pluginMap)}`));
      if (!rendered) return;
      frames++;
      scratch.clearRect(0, 0, SIZE, SIZE);
      scratch.drawImage(canvas, 0, 0);
      const [r, g, b] = scratch.getImageData(SIZE / 2, SIZE / 2, 1, 1).data;
      const svg = scratch.getImageData(SIZE / 2, SIZE / 2 + 40, 1, 1).data;
      const cpu = scratch.getImageData(SIZE / 2 - 40, SIZE / 2, 1, 1).data;
      const gpu = scratch.getImageData(SIZE / 2 + 40, SIZE / 2 - 9, 1, 1).data;
      seen = `plugin center ${[r, g, b]}, svg=${svg}, cpu=${cpu}, gpu=${gpu}, fetches=${fetchCount}, projection=${seenProjection}`;
      if (
        g > 200 &&
        r < 50 &&
        b < 50 &&
        svg[0] > 200 &&
        svg[1] > 200 &&
        svg[2] < 50 &&
        cpu[2] > 100 &&
        cpu[1] < 50 &&
        gpu[1] > 100 &&
        gpu[2] > 100 &&
        fetchCount > 0 &&
        seenProjection === "test:dynamic-planar"
      )
        settled.resolve();
    }),
    true,
  );
  view().setUint32(attach + 40, wake, true);
  view().setUint32(attach + 44, callback(demandFrame), true);
  if (driver === "caller") {
    let queued = false;
    view().setUint32(attach + 64, wake, true);
    view().setUint32(
      attach + 68,
      callback(() => {
        if (queued) return;
        queued = true;
        queueMicrotask(() => {
          queued = false;
          if (!released)
            check(
              wasm.mln_map_service_driver_work(pluginMap, prepare()),
              "plugin: service",
            );
        });
      }),
      true,
    );
  }

  const attached = completion();
  check(
    wasm.mln_map_attach_target(
      pluginMap,
      target,
      0n,
      attach,
      attached.pointer,
      prepare(),
    ),
    "plugin: mln_map_attach_target",
  );
  check(await attached.done, "plugin: the attach");
  check(await pluginStyled.done, "plugin: the style");
  demandFrame();
  await outcome;
  detaching = true;
  log("plugin source + wasm dynamic layer rendered", seen);

  const detached = completion();
  check(
    wasm.mln_map_detach_target(pluginMap, detached.pointer, prepare()),
    "plugin: detach",
  );
  check(await detached.done, "plugin: the detach");
  released = true;
  wasm.mln_web_object_release(handle);

  const mapRel = completion();
  check(
    wasm.mln_map_release(pluginMap, mapRel.pointer, prepare()),
    "plugin: map release",
  );
  check(await mapRel.done, "plugin: the map release");

  const rtRel = completion();
  check(
    wasm.mln_runtime_release(pluginRuntime, rtRel.pointer, prepare()),
    "plugin: runtime release",
  );
  check(await rtRel.done, "plugin: the runtime release");

  if (!sourceReleased)
    throw new Error("plugin source release_user_data did not run on teardown");
}

/**
 * Verifies the browser FontFace + OffscreenCanvas fast path and lazy fallback
 * to `mln_web_shaper_bg.wasm`:
 * 1. Simple monochrome LTR (`fraction.ttf`, `"12"`): 0 shaper Wasm fetches.
 * 2. Complex script (`khmer.woff2`, `"ខ្មែរ"`): upgrades lazily to shaper Wasm.
 * 3. Color font (`colr-mvg.ttf`, `"V"`): bypasses monochrome canvas for color.
 */
async function showFontFaces() {
  const origin = new URL(self.location.href).origin;
  const fetches = async () => (await fetch(`${origin}/__wasm_fetches`)).json();
  const countPixels = (data, pred) => {
    let n = 0;
    for (let i = 0; i < data.length; i += 4)
      if (pred(data[i], data[i + 1], data[i + 2])) n++;
    return n > 20;
  };
  const isWhite = (r, g, b) => r > 180 && g > 180 && b > 180;
  const isColored = (r, g, b) =>
    r > 80 && (Math.abs(r - g) > 40 || Math.abs(r - b) > 40);

  const cases = [
    {
      name: "canvas-monochrome",
      file: "fraction.ttf",
      bg: "#000000",
      text: "12",
      expectWasm: false,
      checkPixels: (d) =>
        d[0] < 10 && d[1] < 10 && d[2] < 10 && countPixels(d, isWhite),
    },
    {
      name: "lazy-complex-upgrade",
      file: "khmer.woff2",
      bg: "#002010",
      text: "ខ្មែរ",
      expectWasm: true,
      checkPixels: (d) =>
        d[0] < 10 && d[1] >= 20 && d[2] >= 10 && countPixels(d, isWhite),
    },
    {
      name: "lazy-color-font",
      file: "colr-mvg.ttf",
      bg: "#001830",
      text: "V",
      expectWasm: true,
      checkPixels: (d) =>
        d[0] < 10 &&
        d[1] >= 15 &&
        d[1] <= 35 &&
        d[2] >= 35 &&
        countPixels(d, isColored),
    },
  ];

  let checkPixels = () => false;
  let seen = "no frame";
  const session = startCanvasSession(map, {
    label: "font-faces",
    onFrame() {
      const data = scratch.getImageData(0, 0, SIZE, SIZE).data;
      if (checkPixels(data)) settled?.resolve();
      seen = `bg=${[data[0], data[1], data[2]]}`;
    },
  });
  check(await session.attached, "font-faces: the attach");

  const setMapStyle = async (s, label) => {
    const done = completion();
    check(
      wasm.mln_map_set_style(
        map,
        jsonText(JSON.stringify(s)),
        done.pointer,
        prepare(),
      ),
      `${label}: set_style`,
    );
    check(await done.done, `${label}: style`);
  };

  try {
    for (const c of cases) {
      session.setLabel(c.name);
      checkPixels = c.checkPixels;
      seen = "no frame";
      const outcome = new Promise(
        (resolve, reject) => (settled = { resolve, reject }),
      );
      const timer = setTimeout(
        () => settled.reject(new Error(`${c.name}: timed out (${seen})`)),
        15000,
      );
      await setMapStyle(
        {
          version: 8,
          "font-faces": { [c.name]: `${origin}/fonts/${c.file}` },
          sources: {
            pt: {
              type: "geojson",
              data: { type: "Point", coordinates: [0, 0] },
            },
          },
          layers: [
            {
              id: "bg",
              type: "background",
              paint: { "background-color": c.bg },
            },
            {
              id: "lbl",
              type: "symbol",
              source: "pt",
              layout: {
                "text-field": c.text,
                "text-font": [c.name],
                "text-size": 48,
              },
              paint: { "text-color": "#ffffff" },
            },
          ],
        },
        c.name,
      );
      session.demandFrame();
      await outcome.finally(() => clearTimeout(timer));
      const { wasm: wasmList, fonts: fontList } = await fetches();
      if (!fontList.includes(c.file))
        throw new Error(
          `${c.name}: font ${c.file} not fetched (${fontList.join(", ")})`,
        );
      const loadedShaper = wasmList.includes("mln_web_shaper_bg.wasm");
      if (loadedShaper !== c.expectWasm)
        throw new Error(
          `${c.name}: expected mln_web_shaper_bg.wasm=${c.expectWasm}, got: ${wasmList.join(", ") || "none"}`,
        );
      log(c.name, "passed; wasm fetches:", wasmList.join(", ") || "(none)");
    }
  } finally {
    await session.detach();
    await setMapStyle(style, "font-faces: restore");
  }
}

try {
  await show("the first session", "detach");
  if (liveWorkers.size !== 0)
    throw new Error(`tile workers leaked after detach (${liveWorkers.size})`);
  const spawnedAfterFirst = spawned;
  await show("the second session", "abandon");
  if (spawned <= spawnedAfterFirst)
    throw new Error("expected fresh tile workers after pool drained");
  await show("the third session", "detach");
  if (liveWorkers.size !== 0)
    throw new Error(
      `tile workers leaked after abandon+detach (${liveWorkers.size})`,
    );
  if (params.get("backend") === "gl") {
    await showBorrowedWebGl();
    await showAfterContextLoss();
  }
  await show("after silent worker preemption", "preempt");
  await show("after closed MessagePorts", "closed-ports");
  await showFontFaces();
  await showPluginSourceAndLayer();
  if (liveWorkers.size !== 0)
    throw new Error(
      `tile workers leaked on exit (${liveWorkers.size} still live)`,
    );
  postMessage({
    ok: true,
    backend: params.get("backend"),
    sessions: params.get("backend") === "gl" ? 11 : 7,
    frames,
    spawned,
  });
} catch (error) {
  postMessage({ ok: false, error: String(error), frames, spawned });
}
