// The map's Web Worker: its own instance of the page's module, whose
// runtime renders the map into the page's canvas (an OffscreenCanvas), so
// that the map's work never runs on the page's thread. This worker spawns its
// own nested tile workers' Web Workers (worker.ts) through
// `mlnWebConfigureTileWorkers`, communicating directly over `Worker.postMessage`
// (no shipped `MessagePort`s).
//
// The page sends a preload as soon as it starts, the start once the module
// compiled, then the rest of ToMap (protocol.ts); this worker answers with
// FromMap.
//
// A panic aborts the instance it happens in (wasm32-unknown-unknown can't
// unwind), and nothing may call into it after that. When this instance or a
// tile worker's panics, the map stops: no more frames or work between them, and
// a fatal message goes to the page, with the message the panic hook left in
// `mlnPanic` (src/lib.rs) or a tile worker sent. `panic`, if given, is a
// message to panic with once the map exists (`panic_for_check`), for
// check/check.mjs. So is the count of every URL this worker fetched, which
// the page asks for with `fetches`.
//
// The page names this worker `webgl2` where the map draws with WebGL2: it
// then runs that build of the module (pkg/webgl). When the browser's API
// can't start the map, the worker says `unsupported` rather than `fatal`,
// and when the map lost its device, `lost` (src/map.rs's `WebMap::frame`).

import type { VideoHandle, VideoHost, WebMap } from "./pkg/mln_web.js";
import type {
  Bindings,
  Box,
  Camera,
  CameraFull,
  CheckBindings,
  CheckWebMap,
  FromMap,
  FromTileWorker,
  Input,
  AppSnapshot,
  FrameSample,
  Gallery,
  Loaded,
  Start,
  StyleSource,
  ToMap,
  WebRequest,
} from "./protocol.ts";

// Every URL this worker fetched, and how many times, and how many fetches
// are still transferring: the map's fetches look the global `fetch` up at
// each call, and so do the preloads below. A fetch is pending until it fails
// or its body is read (mln_engine reads each with `arrayBuffer()`); a
// preload, which the map may never claim, until a copy of its body is
// (`settle`).
const fetches = new Map<string, number>();
let requests = 0;
let pending = 0;
const settle = new WeakMap<Response, () => void>();
const globalFetch = globalThis.fetch.bind(globalThis);
globalThis.fetch = (input: RequestInfo | URL, init?: RequestInit) => {
  const url = input instanceof Request ? input.url : String(input);
  fetches.set(url, (fetches.get(url) ?? 0) + 1);
  requests++;
  pending++;
  let settled = false;
  const done = () => {
    if (settled) return;
    settled = true;
    pending--;
  };
  return globalFetch(input, init).then(
    (response) => {
      if (response.type === "opaqueredirect") {
        done(); // mln_engine reads no body from it
        return response;
      }
      const read = response.arrayBuffer.bind(response);
      response.arrayBuffer = () => read().finally(done);
      settle.set(response, done);
      return response;
    },
    (error: unknown) => {
      done();
      throw error;
    },
  );
};

// Vite gives these files content hashes. Fetch and decode only the selected
// showcase's images so they stay out of the Wasm loaded by every worker.
async function styleImage(demo: string, file: string) {
  const url = new URL(`../../common/assets/${demo}/${file}`, import.meta.url);
  const response = await fetch(url);
  const bytes = await response.arrayBuffer();
  if (!response.ok) throw new Error(`HTTP ${response.status} for ${url}`);
  const bitmap = await createImageBitmap(new Blob([bytes]));
  try {
    const { width, height } = bitmap;
    const ctx = new OffscreenCanvas(width, height).getContext("2d");
    if (!ctx) throw new Error("Could not read showcase image pixels");
    ctx.drawImage(bitmap, 0, 0);
    return ctx.getImageData(0, 0, width, height);
  } finally {
    bitmap.close();
  }
}

const webgl2 = self.name === "webgl2";

// Imported rather than a static import, so that the preloads below don't
// wait for it.
const bindings: Promise<
  Bindings<
    | "WebMap"
    | "set_preloads"
    | "mlnWebStopPump"
    | "mlnWebConfigureTileWorkers"
    | "mlnWebEnsureTileWorkers"
  > &
    CheckBindings
> = webgl2 ? import("./pkg/webgl/mln_web.js") : import("./pkg/mln_web.js");

type Handle = (message: ToMap) => void;

// Extra animation frames to run after the last one that drew. They draw
// nothing.
//
// A workaround for a browser bug, seen in Huawei Browser 14 (an Android
// WebView on Chromium 99): the frame a worker draws to its canvas may never
// reach the screen unless another animation frame follows it. Without the
// extra frames, a map that stops asking for frames once it has loaded can
// stay stuck showing a half-loaded map until it next draws. One extra
// frame is not always enough.
const SETTLE_FRAMES = 2;
// How often a map that hasn't loaded yet looks again whether it has, and how
// long a status report waits after the last one.
const LOADING_POLL_MS = 100;
const REPORT_MS = 250;

let start: Promise<Handle | undefined> | null = null;
const early: ToMap[] = []; // messages before the map exists
onmessage = ({ data }: MessageEvent<ToMap>) => {
  if (data.type === "ping") {
    post({ type: "pong", id: data.id });
  } else if (data.type === "preload")
    preloadStyle(data.style, data.ratio, data.zoom);
  else if (data.type === "fetches")
    post({ type: "fetches", fetches: Object.fromEntries(fetches) });
  else if (data.type === "start")
    start = run(data).catch((error: unknown) => fatal("map", error));
  else if (start) start.then((handle) => handle?.(data));
  else early.push(data);
};

const post = (message: FromMap, transfer: Transferable[] = []) =>
  postMessage(message, transfer);

// The map's video players (mln_builtins' WebPlayers): this worker has no
// `<video>`, so the page plays each video (video.ts) and sends its frames
// and failures back here, by the id this worker gave it.
type VideoCallbacks = Parameters<VideoHost["open"]>;
const videos = new Map<
  number,
  { onFrame: VideoCallbacks[1]; onError: VideoCallbacks[2] }
>();
let nextVideo = 0;
const videoHost: VideoHost = {
  open(urls, onFrame, onError): VideoHandle {
    const id = nextVideo++;
    videos.set(id, { onFrame, onError });
    post({ type: "videoOpen", id, urls });
    return {
      play: () => post({ type: "videoControl", id, control: "play" }),
      pause: () => post({ type: "videoControl", id, control: "pause" }),
      seek: (seconds) => post({ type: "videoSeek", id, seconds }),
      close: () => {
        videos.delete(id);
        post({ type: "videoControl", id, control: "close" });
      },
    };
  },
};

let stopped = false;
// Stops the instance's work between frames, once it has started.
let stopPump = () => {};

function fatal(where: string, error: unknown): undefined {
  if (stopped) return;
  stopped = true;
  try {
    stopPump();
  } catch {
    // The instance panicked: nothing runs in it any more.
  }
  post({
    type: "fatal",
    message: `${where}: ${self.mlnPanic ?? String(error)}`,
  });
}

// Stops the map, for the page to start it again, when `error` is WebMap's
// `NotSupportedError` or `DeviceLostError` (src/map.rs); returns whether it
// is either.
function stopToRestart(error: unknown): boolean {
  if (self.mlnPanic !== undefined || !(error instanceof Error)) return false;
  let type: "unsupported" | "lost";
  if (error.name === "NotSupportedError") type = "unsupported";
  else if (error.name === "DeviceLostError") type = "lost";
  else return false;
  if (!stopped) {
    stopped = true;
    stopPump();
    post({ type, message: error.message });
  }
  return true;
}

// Calls into the instance, unless the map has stopped.
function guard(f: () => void) {
  if (stopped) return;
  try {
    f();
  } catch (error) {
    if (!stopToRestart(error)) fatal("map", error);
  }
}

// What throws outside `guard`: a fetch's or an image decode's completion.
addEventListener("error", (event) =>
  fatal("map", event.error ?? event.message),
);
addEventListener("unhandledrejection", (event) => fatal("map", event.reason));

// What the map fetches first, fetched while the module downloads and
// compiles: the style, then its sources' TileJSON, its sprite and its
// labels' first glyphs, at the URLs the map asks for them by. The map's
// fetches take these responses (mln_runtime's `RuntimeOptions::fetch_preloads`), each
// once, when they ask for the same URL; one never asked for is dropped
// after a minute. Only absolute http(s) URLs: the map's file source maps
// the others first.
const preloads = new Map<
  string,
  { response: Promise<Response>; expiry: ReturnType<typeof setTimeout> }
>();

function takePreload(url: string): Promise<Response> | undefined {
  const preloaded = preloads.get(url);
  if (preloaded === undefined) return undefined;
  preloads.delete(url);
  clearTimeout(preloaded.expiry);
  return preloaded.response;
}

function preload(url: unknown): Promise<Response> | undefined {
  if (typeof url !== "string" || !/^https?:\/\//.test(url) || preloads.has(url))
    return undefined;
  const response = fetch(url);
  // Unclaimed, a failure is quiet; claimed, the map fetches again.
  response.catch(() => {});
  response
    .then((r) =>
      r
        .clone()
        .arrayBuffer()
        .finally(() => settle.get(r)?.()),
    )
    .catch(() => {});
  const expiry = setTimeout(() => preloads.delete(url), 60_000);
  preloads.set(url, { response, expiry });
  return response;
}

function preloadStyle(style: StyleSource, ratio: number, zoom: number) {
  if ("json" in style) {
    try {
      const parsed: unknown = JSON.parse(style.json);
      if (isRecord(parsed)) preloadParts(parsed, ratio, zoom);
    } catch {
      // Malformed JSON is reported when the map loads it.
    }
    return;
  }
  // A clone to read: the map takes the original.
  preload(style.url)
    ?.then((response): Promise<unknown> | undefined =>
      response.ok ? response.clone().json() : undefined,
    )
    .then((parsed) => {
      if (isRecord(parsed)) preloadParts(parsed, ratio, zoom);
    })
    .catch(() => {});
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function preloadParts(
  style: Record<string, unknown>,
  ratio: number,
  zoom: number,
) {
  for (const source of Object.values(
    isRecord(style.sources) ? style.sources : {},
  )) {
    if (isRecord(source)) preload(source.url);
  }
  const sprites =
    typeof style.sprite === "string"
      ? [style.sprite]
      : Array.isArray(style.sprite)
        ? style.sprite.map((sprite: unknown) =>
            isRecord(sprite) ? sprite.url : undefined,
          )
        : [];
  for (const sprite of sprites) {
    // mln_engine's `Resource::sprite_json` and `sprite_image`.
    if (typeof sprite !== "string" || sprite.includes("#")) continue;
    const query = sprite.includes("?") ? sprite.indexOf("?") : sprite.length;
    const scale = ratio > 1 ? "@2x" : "";
    for (const extension of [".json", ".png"]) {
      preload(
        `${sprite.slice(0, query)}${scale}${extension}${sprite.slice(query)}`,
      );
    }
  }
  const glyphs = style.glyphs;
  if (typeof glyphs === "string") {
    for (const stack of firstFontStacks(style, zoom)) {
      // mln_engine's `Resource::glyphs`, for the first range.
      preload(
        glyphs
          .replaceAll("{fontstack}", percentEncode(stack))
          .replaceAll("{range}", "0-255"),
      );
    }
  }
}

// The style spec's default `text-font`.
const DEFAULT_FONT = ["Open Sans Regular", "Arial Unicode MS Regular"];
// Expressions whose arguments are all strings, unlike a font stack's.
const STRING_EXPRESSIONS = new Set([
  "get",
  "has",
  "var",
  "feature-state",
  "global-state",
  "properties",
]);

// The font stacks, joined, of the symbol layers with text shown at `zoom`
// whose `text-font` is a constant: the glyphs their tiles' labels ask for
// first.
function firstFontStacks(
  style: Record<string, unknown>,
  zoom: number,
): Set<string> {
  const stacks = new Set<string>();
  for (const layer of Array.isArray(style.layers) ? style.layers : []) {
    if (!isRecord(layer)) continue;
    const layout = isRecord(layer.layout) ? layer.layout : {};
    const shown =
      layer.type === "symbol" &&
      layout.visibility !== "none" &&
      (typeof layer.minzoom !== "number" || zoom >= layer.minzoom) &&
      (typeof layer.maxzoom !== "number" || zoom < layer.maxzoom);
    if (
      !shown ||
      layout["text-field"] === undefined ||
      layout["text-field"] === ""
    )
      continue;
    const font = layout["text-font"];
    const fonts: unknown =
      font === undefined
        ? DEFAULT_FONT
        : Array.isArray(font) && font[0] === "literal"
          ? font[1]
          : font;
    if (!Array.isArray(fonts) || fonts.length === 0) continue;
    const names = fonts.filter((name: unknown) => typeof name === "string");
    if (
      names.length === fonts.length &&
      !STRING_EXPRESSIONS.has(names[0] ?? "")
    )
      stacks.add(names.join(","));
  }
  return stacks;
}

// Match Resource::glyphs: percent-encode every non-unreserved UTF-8 byte with
// lowercase hex.
function percentEncode(text: string): string {
  let encoded = "";
  for (const byte of new TextEncoder().encode(text)) {
    const char = String.fromCharCode(byte);
    encoded += /[A-Za-z0-9\-_.~]/.test(char)
      ? char
      : `%${byte.toString(16).padStart(2, "0")}`;
  }
  return encoded;
}

async function run({
  module,
  canvas,
  tileWorkers: tileWorkerCount,
  width,
  height,
  ratio,
  style,
  view,
  fallbackFontFaces,
  localIdeographs,
  capDrapeMemory,
  fixedLimits,
  panic,
  panicTile,
}: Start): Promise<Handle> {
  const {
    default: init,
    WebMap,
    set_preloads,
    panic_for_check,
    mlnWebStopPump,
    mlnWebConfigureTileWorkers,
    mlnWebEnsureTileWorkers,
  } = await bindings;
  const exports = (await init({ module_or_path: module })) as {
    memory?: WebAssembly.Memory;
  };
  stopPump = mlnWebStopPump;
  set_preloads(takePreload);

  // Nested tile workers communicate directly over Worker.postMessage (no
  // shipped MessagePorts), reporting reply counts, clock-sync acks, and panics.
  let replies = 0;
  let clockSeq = 0;
  const pendingClockAcks = new Set<number>();
  let lastClockUnixSeconds: number | null = null;
  let clockMap: WebMap | undefined;
  let pendingTilePanic = panicTile;
  const liveTileWorkers = new Map<number, Worker>();
  const spawnTileWorker = (i: number): Worker => {
    const worker = webgl2
      ? new Worker(new URL("./worker-webgl.ts", import.meta.url), {
          type: "module",
        })
      : new Worker(new URL("./worker.ts", import.meta.url), { type: "module" });
    worker.addEventListener(
      "message",
      ({ data }: MessageEvent<FromTileWorker>) => {
        if (Array.isArray(data) && Array.isArray(data[1])) {
          replies += data[1].length;
        } else if (typeof data === "object" && data !== null) {
          if ("fatal" in data) {
            const tile = data.activeJob?.tile;
            fatal(
              tile !== undefined
                ? `tile worker ${i} (${tile})`
                : `tile worker ${i}`,
              data.fatal,
            );
          } else if ("type" in data && data.type === "clockAck") {
            if (
              liveTileWorkers.get(i) === worker &&
              data.seq === clockSeq &&
              pendingClockAcks.delete(i)
            ) {
              if (pendingClockAcks.size === 0) {
                guard(() => clockMap?.app_clock_synced());
                requestFrame();
              }
            }
          }
        }
      },
    );
    const terminate = worker.terminate.bind(worker);
    worker.terminate = () => {
      if (liveTileWorkers.get(i) === worker) {
        liveTileWorkers.delete(i);
        if (pendingClockAcks.delete(i) && pendingClockAcks.size === 0) {
          const seq = clockSeq;
          queueMicrotask(() => {
            if (seq === clockSeq && pendingClockAcks.size === 0) {
              guard(() => clockMap?.app_clock_synced());
              requestFrame();
            }
          });
        }
      }
      terminate();
    };
    liveTileWorkers.set(i, worker);
    if (pendingTilePanic !== undefined && i === 0) {
      const message = pendingTilePanic;
      pendingTilePanic = undefined;
      worker.postMessage({ type: "panic", message });
    }
    if (lastClockUnixSeconds !== null) {
      worker.postMessage({
        type: "syncClock",
        unixSeconds: lastClockUnixSeconds,
        seq: clockSeq,
      });
    }
    return worker;
  };
  mlnWebConfigureTileWorkers(tileWorkerCount, spawnTileWorker);

  // The map's work (finished fetches, worker replies, queued tasks, its
  // frames) runs as soon as the map asks for it, in a task of its own
  // (mln_runtime::web's pump), rather than waiting for the next animation frame:
  // each step of a load (a tile's response, its parsing, the next request)
  // would otherwise wait a frame.
  //
  // A style's font faces are shaped by a second module, which only this
  // worker loads, the first time a style declares them.
  const loadShaper = async () => {
    const shaper = await import("./pkg/mln_web_shaper.js");
    await shaper.default();
    return shaper;
  };
  // Animation frames run only while the map has work for them: the map
  // says when it next needs one after each (`next_frame`), and asks for one
  // when work arrives between them (`set_wake`), as the page's messages and
  // rendered frames do. A frame that drew is followed by `SETTLE_FRAMES`
  // more, so that browsers with the bug described there show it.
  let frameRequest: number | null = null;
  let frameTimer: { at: number; id: ReturnType<typeof setTimeout> } | null =
    null;
  let ready = false;
  let pumpScheduled = false;
  const pumpChannel = new MessageChannel();
  stopPump = () => {
    mlnWebStopPump();
    pumpChannel.port1.onmessage = null;
    pumpChannel.port1.close();
    pumpChannel.port2.close();
  };
  function requestFrame() {
    if (stopped || frameRequest !== null || !ready) return;
    frameRequest = requestAnimationFrame(frame);
  }
  function wake() {
    if (stopped || !ready || pumpScheduled) return;
    pumpScheduled = true;
    pumpChannel.port2.postMessage(null);
  }
  // Asks for an animation frame at `time`, on performance.now()'s clock.
  function requestFrameAt(time: number) {
    const delay = time - performance.now();
    if (delay <= 0) return requestFrame();
    if (stopped || (frameTimer !== null && frameTimer.at <= time)) return;
    if (frameTimer !== null) clearTimeout(frameTimer.id);
    frameTimer = {
      at: time,
      id: setTimeout(() => {
        frameTimer = null;
        requestFrame();
      }, delay),
    };
  }
  let map: WebMap;
  try {
    map = await WebMap.create(
      canvas,
      width,
      height,
      ratio,
      loadShaper,
      fallbackFontFaces,
      localIdeographs,
      style,
      capDrapeMemory,
      videoHost,
    );
  } catch (error) {
    if (!stopToRestart(error)) throw error;
    return () => {};
  }
  ready = true;
  clockMap = map;
  map.app_set_asset_url(
    "highway-shields/americana-shields.woff2",
    new URL(
      "../../common/assets/highway-shields/americana-shields.woff2",
      import.meta.url,
    ).href,
  );
  pumpChannel.port1.onmessage = () => {
    pumpScheduled = false;
    guard(() => {
      map.pump();
      syncApp();
      scheduleFrame();
    });
  };
  map.set_wake(wake);
  let publishedAppRev = -1n;
  let syncingApp = false;
  const syncApp = () => {
    if (!syncingApp) return;
    const effectsJson = map.app_take_host_effects_json();
    if (effectsJson !== undefined) {
      const effects = JSON.parse(effectsJson) as WebRequest[];
      for (const effect of effects) {
        if (effect.type === "syncClock") {
          clockSeq++;
          lastClockUnixSeconds = effect.unix_seconds;
          if (liveTileWorkers.size === 0) {
            map.app_clock_synced();
          } else {
            const seq = clockSeq;
            pendingClockAcks.clear();
            for (const [i, worker] of liveTileWorkers) {
              pendingClockAcks.add(i);
              worker.postMessage({
                type: "syncClock",
                unixSeconds: effect.unix_seconds,
                seq,
              });
            }
          }
        } else if (effect.type === "styleChanged") {
          started = performance.now();
          loaded = null;
          attribution = "";
          styleName = "";
          projectionOverridable = null;
          post({ type: "appHostEffect", effect });
        } else if (effect.type === "loadStyleImage") {
          const { demo, id, file } = effect;
          styleImage(demo, file).then(
            ({ width, height, data }) => {
              guard(() =>
                map.app_style_image(
                  demo,
                  id,
                  width,
                  height,
                  new Uint8Array(data.buffer),
                ),
              );
              requestFrame();
            },
            (err: unknown) => console.error("Showcase image failed", err),
          );
        } else if (effect.type === "fetchJson") {
          const { request_id, url } = effect;
          fetch(url)
            .then(async (response) => {
              const buffer = await response.arrayBuffer();
              if (!response.ok) {
                throw new Error(`HTTP ${response.status}`);
              }
              return new TextDecoder().decode(buffer);
            })
            .then(
              (text) => {
                guard(() => {
                  map.app_fetch_result(request_id, true, text);
                  syncApp();
                });
                requestFrame();
              },
              (err: unknown) => {
                guard(() => {
                  map.app_fetch_result(
                    request_id,
                    false,
                    err instanceof Error ? err.message : String(err),
                  );
                  syncApp();
                });
              },
            );
        } else {
          post({ type: "appHostEffect", effect });
        }
      }
    }
    const rev = map.app_revision();
    if (rev !== publishedAppRev) {
      publishedAppRev = rev;
      const snapshot = JSON.parse(map.app_snapshot_json()) as AppSnapshot;
      post({ type: "appSnapshot", snapshot });
    }
  };
  const reportCanvasSize = () => {
    const [width = 0, height = 0] = map.canvas_size();
    post({ type: "canvasSize", width, height, ratio: map.scale_factor() });
  };
  reportCanvasSize();

  if (panic) {
    if (!panic_for_check) {
      throw new Error("panic_for_check requires a gpu-check build");
    }
    panic_for_check(panic);
  }
  const checkMap: WebMap & CheckWebMap = map;

  if (fixedLimits) map.use_fixed_limits();
  map.restore_view(JSON.stringify(view));
  post({
    type: "appGallery",
    gallery: JSON.parse(WebMap.app_gallery_json()) as Gallery,
  });

  let started = performance.now();
  let loaded: Loaded | null = null;
  let readPixels = 0;
  let idle = 0; // `idle` requests to answer
  let nextFrames = 0; // `nextFrame` requests to answer
  let gpuChecks = 0; // `checkGpu` requests to answer
  let settleFrames = 0; // extra frames still to run (`SETTLE_FRAMES`)
  let reported = 0;
  let attribution = "";
  let styleName = "";
  let projectionOverridable: boolean | null = null;
  // Whether the page shows its debug overlay, and optional sample batching
  // interval (ms) to avoid per-frame postMessage wakeups on the main thread.
  let debug = false;
  let debugBatchMs = 0;
  let pendingSamples: FrameSample[] = [];
  let sampleFlushTimer: ReturnType<typeof setTimeout> | null = null;
  const flushSamples = () => {
    if (sampleFlushTimer !== null) {
      clearTimeout(sampleFlushTimer);
      sampleFlushTimer = null;
    }
    if (stopped || pendingSamples.length === 0) return;
    const samples = pendingSamples;
    pendingSamples = [];
    post({ type: "frames", samples });
  };
  const scheduleSampleFlush = () => {
    if (sampleFlushTimer !== null || stopped) return;
    sampleFlushTimer = setTimeout(flushSamples, debugBatchMs);
  };
  // A report put off by `report`'s pace, for when its time comes.
  let reportTimer: ReturnType<typeof setTimeout> | null = null;
  const reportLater = (delay: number) => {
    if (reportTimer !== null || stopped) return;
    reportTimer = setTimeout(() => {
      reportTimer = null;
      guard(() => report(true));
    }, delay);
  };
  const report = (force: boolean) => {
    const now = performance.now();
    if (!force && now - reported < REPORT_MS) {
      // The last of a burst of frames still reports, idle or not.
      reportLater(REPORT_MS - (now - reported));
      return;
    }
    reported = now;
    // The debug strip's requests finish without the map's frames.
    if (debug && pending > 0) reportLater(REPORT_MS);
    post({
      type: "status",
      text:
        `${liveTileWorkers.size} tile workers, ${replies} replies` +
        (webgl2 ? ", WebGL2" : "") +
        (loaded === null
          ? ""
          : `, loaded in ${Math.round(loaded.loadedMs)} ms`),
    });
    // A source's attribution can come later than its style, with its
    // TileJSON. They come from the last read, a report ago. Always publish
    // attributions for the currently rendered style, and gate `styleName` on
    // `style_document_loaded()` so an outgoing style's name isn't attached to a
    // replacement URL while it loads or if it fails.
    map.read_style_info();
    const next = map.attributions();
    if (next.join("\n") !== attribution) {
      attribution = next.join("\n");
      post({ type: "attribution", attribution: next });
    }
    if (map.style_document_loaded()) {
      const name = map.style_name();
      if (name !== styleName) {
        styleName = name;
        post({ type: "styleName", name });
      }
      const overridable = map.projection_overridable();
      if (overridable !== projectionOverridable) {
        projectionOverridable = overridable;
        post({ type: "projectionOverridable", overridable });
      }
    }
    if (debug) {
      flushSamples();
      const [drawCalls = 0, textures = 0, buffers = 0] = map.render_stats();
      post({
        type: "stats",
        stats: {
          drawCalls,
          memory: exports.memory?.buffer.byteLength ?? 0,
          gpuMemory: textures + buffers,
          pending,
          requests,
          loadedMs: loaded?.loadedMs ?? null,
        },
      });
    }
  };
  function frame(time: number) {
    frameRequest = null;
    guard(() => {
      drawFrame(time);
      scheduleFrame();
    });
  }
  // Asks for the next animation frame if the map or the page's requests
  // need one, or for one at the time the map waits for.
  function scheduleFrame() {
    const next = map.next_frame();
    const now = performance.now();
    // An idle request waits for the map's own frames. A frame that drew
    // is followed by `SETTLE_FRAMES` more.
    if (
      nextFrames > 0 ||
      gpuChecks > 0 ||
      readPixels > 0 ||
      settleFrames > 0 ||
      (next !== undefined && next <= now)
    ) {
      requestFrame();
      return;
    }
    if (next !== undefined) requestFrameAt(next);
    // Loading ends with an event that wakes the map, but `is_fully_loaded`
    // reads the map's snapshot, which may lag it.
    if (loaded === null) requestFrameAt(now + LOADING_POLL_MS);
    // Frames to come start a new run: the time since this one isn't a
    // frame interval.
    if (frameRequest === null) {
      lastDrawn = null;
      flushSamples();
    }
  }
  let shownCamera = "";
  // When the last animation frame that found a frame drawn began, for the
  // debug overlay.
  let lastDrawn: number | null = null;
  function drawFrame(time: number) {
    const drew = map.frame(performance.now());
    if (drew) settleFrames = SETTLE_FRAMES;
    else if (settleFrames > 0) settleFrames--;
    if (drew && readPixels > 0) {
      const pixels = canvasPixels(canvas);
      if (pixels !== undefined) {
        readPixels--;
        post(
          {
            type: "pixels",
            pixels: { width: canvas.width, height: canvas.height, pixels },
          },
          [pixels.buffer],
        );
        if (readPixels > 0) map.request_pixels();
      }
    }
    syncApp();
    if (map.take_notch()) post({ type: "notch" });
    if (map.take_map_tap()) post({ type: "mapTap" });
    if (drew) {
      if (debug && lastDrawn !== null) {
        const sample: FrameSample = {
          interval: time - lastDrawn,
          phases: Array.from(map.frame_timings()),
        };
        if (debugBatchMs > 0) {
          pendingSamples.push(sample);
          scheduleSampleFlush();
        } else {
          post({ type: "frame", sample });
        }
      }
      lastDrawn = time;
    }
    const [
      lat = 0,
      lon = 0,
      zoom = 0,
      bearing = 0,
      pitch = 0,
      roll = 0,
      fov = 36.87,
    ] = map.camera_full();
    const full: CameraFull = [lat, lon, zoom, bearing, pitch, roll, fov];
    const [ndKind = 0, ndVal = 0] = map.north_direction();
    const northDirection =
      ndKind === 1
        ? ({ kind: "angle", degrees: ndVal } as const)
        : ndKind === 2
          ? ({ kind: "atPole", pole: ndVal === 0 ? "north" : "south" } as const)
          : ({ kind: "unavailable" } as const);
    const next = `${full.join()}|${ndKind},${ndVal}`;
    const camera: Camera = [lat, lon, zoom, bearing, pitch];
    if (next !== shownCamera) {
      shownCamera = next;
      post({ type: "camera", camera, full, northDirection });
    }
    // Even with all tiles loaded the map can have more frames to draw,
    // for example to finish terrain drapes or fade in labels.
    if (idle > 0 && map.is_fully_loaded() && map.next_frame() === undefined) {
      for (; idle > 0; idle--) post({ type: "idle", camera });
    }
    for (; nextFrames > 0; nextFrames--) post({ type: "nextFrame" });
    if (gpuChecks > 0 && checkMap.take_gpu_check?.()) {
      for (; gpuChecks > 0; gpuChecks--) post({ type: "gpuChecked" });
    }
    if (loaded === null && map.is_fully_loaded()) {
      loaded = {
        loadedMs: performance.now() - started,
        replies,
      };
      post({ type: "loaded", loaded });
      report(true);
    }
    report(false);
  }
  requestFrame();

  let box: Box | null = null;
  const handle = (data: ToMap) => {
    handleMessage(data);
    requestFrame();
  };
  const handleMessage = (data: ToMap) =>
    guard(() => {
      switch (data.type) {
        case "readPixels":
          if (readPixels++ === 0) map.request_pixels();
          break;
        case "idle":
          idle++;
          break;
        case "nextFrame":
          nextFrames++;
          break;
        case "checkGpu":
          if (!checkMap.start_gpu_check || !checkMap.take_gpu_check) {
            throw new Error("GPU check requires a gpu-check build");
          }
          if (gpuChecks++ === 0) checkMap.start_gpu_check();
          break;
        case "resize":
          map.resize(data.width, data.height);
          reportCanvasSize();
          break;
        case "pixelRatio":
          map.set_pixel_ratio(data.ratio);
          reportCanvasSize();
          break;
        case "style":
          map.pick_style(data.style);
          syncApp();
          report(true);
          break;
        case "jumpTo":
          map.jump_to(...data.camera);
          break;
        case "resetNorth":
          map.reset_north();
          break;
        case "projection":
          map.set_projection(data.projection ?? undefined);
          syncApp();
          break;
        case "follow":
          map.follow(...data.camera);
          break;
        case "stop": {
          const [lat = 0, lon = 0, zoom = 0, bearing = 0, pitch = 0] =
            map.camera();
          map.follow(lat, lon, zoom, bearing, pitch);
          break;
        }
        case "input": {
          for (const input of data.inputs) applyInput(map, input);
          const [x0, y0, x1, y1] = map.box_zoom() ?? [];
          const next: Box | null =
            x0 === undefined ||
            y0 === undefined ||
            x1 === undefined ||
            y1 === undefined
              ? null
              : [x0, y0, x1, y1];
          if (String(next) !== String(box)) {
            box = next;
            post({ type: "box", box });
          }
          if (map.take_notch()) post({ type: "notch" });
          if (map.take_map_tap()) post({ type: "mapTap" });
          break;
        }
        case "debug":
          debug = data.on;
          debugBatchMs = data.on ? (data.batchMs ?? 0) : 0;
          if (!debug) {
            if (sampleFlushTimer !== null) {
              clearTimeout(sampleFlushTimer);
              sampleFlushTimer = null;
            }
            pendingSamples = [];
          }
          report(true);
          break;
        case "appSelectDemo":
          map.app_select_demo(data.id ?? undefined);
          syncApp();
          break;
        case "appControl":
          map.app_edit(JSON.stringify(data.edit));
          syncApp();
          break;
        case "appClearPopup":
          map.app_clear_popup();
          syncApp();
          break;
        case "videoFrame": {
          const video = videos.get(data.id);
          if (video) {
            video.onFrame(data.frame, data.time);
            post({
              type: "videoControl",
              id: data.id,
              control: "frameConsumed",
            });
          } else data.frame.close(); // closed since the page sent it
          break;
        }
        case "videoError":
          videos.get(data.id)?.onError(data.message);
          break;
        case "ensureTileWorkers":
          void mlnWebEnsureTileWorkers();
          break;
        case "ping":
        case "preload":
        case "start":
        case "fetches":
          break;
      }
    });
  for (const data of early.splice(0)) handle(data);
  syncingApp = true;
  guard(syncApp);
  return handle;
}

// The frame just drawn, in the task that drew it: the canvas keeps its frame
// only until it is shown. The rows are RGBA, not premultiplied.
function canvasPixels(canvas: OffscreenCanvas): Uint8Array | undefined {
  const copy = new OffscreenCanvas(canvas.width, canvas.height).getContext(
    "2d",
  );
  if (copy === null) return undefined;
  copy.drawImage(canvas, 0, 0);
  return new Uint8Array(
    copy.getImageData(0, 0, canvas.width, canvas.height).data.buffer,
  );
}

// The page's events, on this worker's clock: the one frames run on.
function applyInput(map: WebMap, input: Input) {
  const time = input.time - performance.timeOrigin;
  switch (input.kind) {
    case "pointer_down":
      map.pointer_down(
        input.id,
        input.pointerType,
        input.button,
        input.x,
        input.y,
        input.modifiers,
        time,
      );
      break;
    case "pointer_move":
      map.pointer_move(input.id, input.x, input.y, time, input.hovering);
      break;
    case "pointer_leave":
      map.pointer_leave();
      break;
    case "pointer_up":
      map.pointer_up(input.id, input.x, input.y, time);
      break;
    case "pointer_cancel":
      map.pointer_cancel(input.id, time);
      break;
    case "wheel":
      map.wheel(
        input.x,
        input.y,
        input.wheel,
        input.amount,
        input.modifiers,
        time,
      );
      break;
    case "key":
      map.key(input.key, input.modifiers, input.repeat, time);
      break;
    case "modifiers":
      map.modifiers(input.modifiers, time);
      break;
    case "blur":
      map.blur(time);
      break;
  }
}
