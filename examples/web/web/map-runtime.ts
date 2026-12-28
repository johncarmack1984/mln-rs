// Map runtime on the page's main thread: drives `WebMap` directly on the
// page's `<canvas>` (synced to display VSync and input delivery, avoiding
// OffscreenCanvas worker commit hitches) while keeping tile parsing, decoding,
// and layout in dedicated Web Workers.

import type { VideoHandle, VideoHost, WebMap } from "./pkg/mln_web.js";
import type {
  AppSnapshot,
  Bindings,
  Box,
  Camera,
  CameraFull,
  CheckBindings,
  CheckWebMap,
  FrameSample,
  FromMap,
  FromTileWorker,
  Gallery,
  Input,
  Loaded,
  MapCanvas,
  Start,
  StyleSource,
  ToMap,
  WebRequest,
} from "./protocol.ts";

// How often a map that hasn't loaded yet looks again whether it has, and how
// long a status report waits after the last one.
const LOADING_POLL_MS = 100;
const REPORT_MS = 250;

export interface MapRuntimeHost {
  webgl2: boolean;
  post: (message: FromMap) => void;
}

export interface MapRuntime {
  send: (data: ToMap) => void;
  fatal: (where: string, error: unknown) => void;
  stop: () => void;
}

export function createMapRuntime({ webgl2, post }: MapRuntimeHost): MapRuntime {
  // Every URL fetched since the map runtime started, and how many fetches are
  // still transferring.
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

  let start: Promise<Handle | undefined> | null = null;
  const early: ToMap[] = []; // messages before the map exists

  const videos = new Map<
    number,
    {
      onFrame: Parameters<VideoHost["open"]>[1];
      onError: Parameters<VideoHost["open"]>[2];
    }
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
  let stopRuntime = () => {};

  function stop() {
    if (stopped) return;
    stopped = true;
    try {
      stopRuntime();
    } catch {
      // The instance panicked: nothing runs in it any more.
    }
  }

  function fatal(where: string, error: unknown): undefined {
    if (stopped) return;
    stop();
    post({
      type: "fatal",
      message: `${where}: ${globalThis.mlnPanic ?? String(error)}`,
    });
  }

  function stopToRestart(error: unknown): boolean {
    if (globalThis.mlnPanic !== undefined || !(error instanceof Error))
      return false;
    let type: "unsupported" | "lost";
    if (error.name === "NotSupportedError") type = "unsupported";
    else if (error.name === "DeviceLostError") type = "lost";
    else return false;
    if (!stopped) {
      stop();
      post({ type, message: error.message });
    }
    return true;
  }

  function guard(f: () => void) {
    if (stopped) return;
    try {
      f();
    } catch (error) {
      if (!stopToRestart(error)) fatal("map", error);
    }
  }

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
    if (
      typeof url !== "string" ||
      !/^https?:\/\//.test(url) ||
      preloads.has(url)
    )
      return undefined;
    const response = fetch(url);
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
    preload(style.url)
      ?.then((response): Promise<unknown> | undefined =>
        response.ok ? response.clone().json() : undefined,
      )
      .then((parsed) => {
        if (isRecord(parsed)) preloadParts(parsed, ratio, zoom);
      })
      .catch(() => {});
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
        preload(
          glyphs
            .replaceAll("{fontstack}", percentEncode(stack))
            .replaceAll("{range}", "0-255"),
        );
      }
    }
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
    stopRuntime = () => {
      mlnWebStopPump();
      for (const worker of [...liveTileWorkers.values()]) worker.terminate();
      liveTileWorkers.clear();
    };
    set_preloads(takePreload);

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
        : new Worker(new URL("./worker.ts", import.meta.url), {
            type: "module",
          });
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

    const loadShaper = async () => {
      const shaper = await import("./pkg/mln_web_shaper.js");
      await shaper.default();
      return shaper;
    };

    let frameRequest: number | null = null;
    let frameTimer: { at: number; id: ReturnType<typeof setTimeout> } | null =
      null;
    let sampleFlushTimer: ReturnType<typeof setTimeout> | null = null;
    let reportTimer: ReturnType<typeof setTimeout> | null = null;
    let ready = false;
    let pumpScheduled = false;
    const pumpChannel = new MessageChannel();
    stopRuntime = () => {
      if (frameRequest !== null) {
        cancelAnimationFrame(frameRequest);
        frameRequest = null;
      }
      if (frameTimer !== null) {
        clearTimeout(frameTimer.id);
        frameTimer = null;
      }
      if (sampleFlushTimer !== null) {
        clearTimeout(sampleFlushTimer);
        sampleFlushTimer = null;
      }
      if (reportTimer !== null) {
        clearTimeout(reportTimer);
        reportTimer = null;
      }
      for (const worker of [...liveTileWorkers.values()]) worker.terminate();
      liveTileWorkers.clear();
      pumpChannel.port1.onmessage = null;
      pumpChannel.port1.close();
      pumpChannel.port2.close();
      mlnWebStopPump();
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

    const openMap = (target: MapCanvas) =>
      WebMap.create(
        target,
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

    let map: WebMap;
    try {
      try {
        map = await openMap(canvas);
      } catch (error) {
        // After repeated GPU process crashes, Chromium blocks WebGL2 on
        // HTMLCanvasElement for the origin while still allowing OffscreenCanvas.
        if (
          webgl2 &&
          error instanceof Error &&
          error.name === "NotSupportedError" &&
          canvas instanceof HTMLCanvasElement &&
          typeof canvas.transferControlToOffscreen === "function"
        ) {
          let transferred: OffscreenCanvas;
          try {
            transferred = canvas.transferControlToOffscreen();
          } catch {
            // Canvas already has an established (e.g. lost) context; preserve
            // the original NotSupportedError for backend fallback.
            throw error;
          }
          canvas = transferred;
          map = await openMap(canvas);
        } else {
          throw error;
        }
      }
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
        const workStart = debug && lastDrawn !== null ? performance.now() : 0;
        map.pump();
        syncApp();
        if (workStart > 0) runtimeTasksMs += performance.now() - workStart;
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
    let idle = 0;
    let nextFrames = 0;
    let gpuChecks = 0;
    let reported = 0;
    let attribution = "";
    let styleName = "";
    let projectionOverridable: boolean | null = null;
    let debug = false;
    let debugBatchMs = 0;
    let pendingSamples: FrameSample[] = [];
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
        reportLater(REPORT_MS - (now - reported));
        return;
      }
      reported = now;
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
    function scheduleFrame() {
      const next = map.next_frame();
      const now = performance.now();
      if (
        nextFrames > 0 ||
        gpuChecks > 0 ||
        readPixels > 0 ||
        (next !== undefined && next <= now)
      ) {
        requestFrame();
        return;
      }
      if (next !== undefined) requestFrameAt(next);
      if (loaded === null) requestFrameAt(now + LOADING_POLL_MS);
      if (frameRequest === null) {
        lastDrawn = null;
        runtimeTasksMs = 0;
        flushSamples();
      }
    }

    let shownCamera = "";
    // When the last animation frame that found a frame drawn began, and
    // map-runtime CPU time spent outside render/submit since then, for the
    // debug overlay.
    let lastDrawn: number | null = null;
    let runtimeTasksMs = 0;
    function drawFrame(time: number) {
      const frameStart = performance.now();
      const drew = map.frame(frameStart);
      let readPixelsMs = 0;
      if (drew && readPixels > 0) {
        const readStart = debug ? performance.now() : 0;
        const pixels = canvasPixels(canvas);
        if (pixels !== undefined) {
          readPixels--;
          post({
            type: "pixels",
            pixels: { width: canvas.width, height: canvas.height, pixels },
          });
          if (readPixels > 0) map.request_pixels();
        }
        if (readStart > 0) readPixelsMs = performance.now() - readStart;
      }
      syncApp();
      if (map.take_notch()) post({ type: "notch" });
      if (map.take_map_tap()) post({ type: "mapTap" });
      const frameEnd = debug ? performance.now() : 0;
      if (drew) {
        if (debug && lastDrawn !== null) {
          const [render = 0, submit = 0, poolTasks = 0] = map.frame_timings();
          const frameOverhead = Math.max(
            0,
            frameEnd - frameStart - readPixelsMs - (render + submit),
          );
          const sample: FrameSample = {
            interval: Math.max(0, time - lastDrawn),
            phases: [
              render,
              submit,
              poolTasks + runtimeTasksMs + frameOverhead,
            ],
          };
          if (debugBatchMs > 0) {
            pendingSamples.push(sample);
            scheduleSampleFlush();
          } else {
            post({ type: "frame", sample });
          }
        }
        runtimeTasksMs = 0;
        lastDrawn = time;
      } else if (debug && lastDrawn !== null) {
        runtimeTasksMs += frameEnd - frameStart;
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
            ? ({
                kind: "atPole",
                pole: ndVal === 0 ? "north" : "south",
              } as const)
            : ({ kind: "unavailable" } as const);
      const next = `${full.join()}|${ndKind},${ndVal}`;
      const camera: Camera = [lat, lon, zoom, bearing, pitch];
      if (next !== shownCamera) {
        shownCamera = next;
        post({ type: "camera", camera, full, northDirection });
      }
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
        const workStart = debug && lastDrawn !== null ? performance.now() : 0;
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
            runtimeTasksMs = 0;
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
            } else data.frame.close();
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
        if (workStart > 0 && debug && lastDrawn !== null) {
          runtimeTasksMs += performance.now() - workStart;
        }
      });
    for (const data of early.splice(0)) handle(data);
    syncingApp = true;
    guard(syncApp);
    return handle;
  }

  return {
    fatal,
    stop,
    send(data: ToMap) {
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
    },
  };
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

const DEFAULT_FONT = ["Open Sans Regular", "Arial Unicode MS Regular"];
const STRING_EXPRESSIONS = new Set([
  "get",
  "has",
  "var",
  "feature-state",
  "global-state",
  "properties",
]);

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

function canvasPixels(canvas: MapCanvas): Uint8Array | undefined {
  const copy = new OffscreenCanvas(canvas.width, canvas.height).getContext(
    "2d",
  );
  if (copy === null) return undefined;
  copy.drawImage(canvas, 0, 0);
  return new Uint8Array(
    copy.getImageData(0, 0, canvas.width, canvas.height).data.buffer,
  );
}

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
