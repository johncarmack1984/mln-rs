// Page entry point: keeps OffscreenCanvas, Web Workers, window.mln, and GL JS
// comparison outside React so check/page.mjs invariants never depend on React
// hydration, and mounts the Survey Ink React shell into #ui-root.

import "./app.css";
import { createRoot } from "react-dom/client";

import type { Comparison } from "./compare.ts";
import { App } from "./components/App.tsx";
import { MapBridge } from "./map-bridge.ts";
import wasmUrl from "./pkg/mln_web_bg.wasm?url";
import webglWasmUrl from "./pkg/webgl/mln_web_bg.wasm?url";
import {
  type Backend,
  type Box,
  type Camera,
  type CameraFull,
  type FromMap,
  type Input,
  type LabSnapshot,
  type Loaded,
  type Pixels,
  type ProjectionType,
  type ToMap,
  type WebLabHostEffect,
} from "./protocol.ts";
import {
  type SavedStyle,
  loadSavedStyles,
  persistSavedStyles,
  removeSavedStyle,
  setSavedStyleDark,
  updateLoadedStyleName,
  upsertSavedStyle,
} from "./saved-styles.ts";
import {
  DEFAULT_STYLE_KEY,
  type Style,
  type StyleCamera,
  customStyleFor,
  sameStyle,
  styleFor,
  styleUrlParam,
} from "./styles.ts";
import {
  DEFAULT_FOV,
  UrlStateController,
  cameraFromHash,
  extractLodFromControls,
  parseUrl,
} from "./url-state.ts";
import { serveVideos } from "./video.ts";
import { wheelDelta } from "./wheel.ts";
import { watchWorkers } from "./workers.ts";

declare global {
  interface Window {
    mln: {
      backend: Backend;
      loaded: Promise<Loaded>;
      fatal: Promise<Error>;
      readPixels(): Promise<Pixels>;
      fetches(): Promise<Record<string, number>>;
      idle(): Promise<Camera>;
      nextFrame(): Promise<void>;
      checkGpu(): Promise<void>;
    };
  }
}

function element<T extends Element>(
  id: string,
  type: abstract new (...args: never[]) => T,
): T {
  const found = document.getElementById(id);
  if (!(found instanceof type)) throw new Error(`#${id} is not a ${type.name}`);
  return found;
}

function getLocalStorage(): Storage | null {
  try {
    return window.localStorage;
  } catch {
    return null;
  }
}

const parsedUrl = parseUrl(location.search, location.hash);
const banner = element("error", HTMLElement);
const mapBox = element("map-box", HTMLElement);
const canvas = element("map", HTMLCanvasElement);
const box = element("box", HTMLElement);
const uiRoot = element("ui-root", HTMLElement);

const fixedViewport = parsedUrl.fixedViewport !== null;
if (parsedUrl.fixedViewport) {
  mapBox.classList.add("fixed");
  mapBox.style.width = `${parsedUrl.fixedViewport.width}px`;
  mapBox.style.height = `${parsedUrl.fixedViewport.height}px`;
}
let ratio = parsedUrl.ratio ?? (window.devicePixelRatio || 1);
let size: [number, number] = [mapBox.clientWidth, mapBox.clientHeight];

function fitCanvas(width: number, height: number, drawnRatio: number) {
  canvas.style.width = `${width / drawnRatio}px`;
  canvas.style.height = `${height / drawnRatio}px`;
}
fitCanvas(size[0], size[1], 1);

const localIdeographs = parsedUrl.localIdeographs;
const fallbackFontFaces = parsedUrl.fallbackFontFaces;

const OTHER_BACKEND: Record<Backend, Backend> = {
  webgpu: "webgl2",
  webgl2: "webgpu",
};

const FAILED_KEY = "mln-failed-backends";
function failedBackends(): Backend[] {
  try {
    return (sessionStorage.getItem(FAILED_KEY)?.split(",") ?? []).filter(
      (name): name is Backend => name === "webgpu" || name === "webgl2",
    );
  } catch {
    return [];
  }
}
const failed = failedBackends();
function hasApi(b: Backend): boolean {
  return b === "webgpu"
    ? "gpu" in navigator
    : "WebGL2RenderingContext" in window;
}
function canDraw(b: Backend): boolean {
  return hasApi(b) && !failed.includes(b);
}
const backend: Backend =
  parsedUrl.backend ?? (canDraw("webgpu") ? "webgpu" : "webgl2");

const compiling = WebAssembly.compileStreaming(
  fetch(backend === "webgl2" ? webglWasmUrl : wasmUrl),
);

const count =
  parsedUrl.workers ??
  Math.max(1, Math.min(4, (navigator.hardwareConcurrency || 2) - 1));
const map =
  backend === "webgl2"
    ? new Worker(new URL("./map-worker.ts", import.meta.url), {
        type: "module",
        name: "webgl2",
      })
    : new Worker(new URL("./map-worker.ts", import.meta.url), {
        type: "module",
      });

let inputs: Input[] = [];
function sendInputs() {
  if (inputs.length === 0) return;
  map.postMessage({ type: "input", inputs } satisfies ToMap);
  inputs = [];
}
const toMap = (message: ToMap, transfer: Transferable[] = []) => {
  sendInputs();
  map.postMessage(message, transfer);
};
// The videos of the map's video sources, which the map's Web Worker can't
// play itself.
const videos = serveVideos(toMap);

let savedStyles: SavedStyle[] = loadSavedStyles(getLocalStorage());
let current = styleFor(parsedUrl.view.style, savedStyles);
let customStyleDark = Boolean(current.dark);
const place: StyleCamera = current.camera ?? {
  center: [4.89, 52.37],
  zoom: 13,
};
const initialCamera: Camera = parsedUrl.hashCamera ?? [
  parsedUrl.queryCamera.lat ?? place.center[1],
  parsedUrl.queryCamera.lon ?? place.center[0],
  parsedUrl.queryCamera.zoom ?? place.zoom,
  parsedUrl.queryCamera.bearing ?? 0,
  parsedUrl.queryCamera.pitch ?? 0,
];
let latestCamera: Camera = initialCamera;
let latestCameraFull: CameraFull = [
  ...initialCamera,
  parsedUrl.view.roll,
  parsedUrl.view.fov,
];

const urlState = new UrlStateController(
  {
    ...parsedUrl.view,
    style: styleUrlParam(current),
  },
  DEFAULT_STYLE_KEY,
  initialCamera,
  location.hash,
);

const { source: initialStyle, terrain: initialTerrain } = current;
toMap({ type: "preload", style: initialStyle, ratio, zoom: initialCamera[2] });

// Firefox lazily populates each system font family on the main thread; a
// Worker drawing a family first gets a fallback until that main-thread task
// runs (https://bugzilla.mozilla.org/show_bug.cgi?id=1759688). Measure CSS
// generic families on the main thread before the map worker draws so cached
// local glyphs use the right font.
const GENERIC_FONT_FAMILIES = [
  "serif",
  "sans-serif",
  "monospace",
  "cursive",
  "fantasy",
  "system-ui",
  "ui-serif",
  "ui-sans-serif",
  "ui-monospace",
  "ui-rounded",
  "math",
  "emoji",
  "fangsong",
] as const;

function warmGenericFonts() {
  const ctx = document.createElement("canvas").getContext("2d");
  if (!ctx) return;
  for (const family of GENERIC_FONT_FAMILIES) {
    ctx.font = `16px ${family}`;
    ctx.measureText("a");
  }
}
warmGenericFonts();

const panic = parsedUrl.panic;
const panicMessage = "panic=<map|tile> asked for this panic";
const capDrapeMemory = parsedUrl.view.capDrapeMemory;
const fixedLimits =
  new URLSearchParams(location.search).get("fixedLimits") === "true";

let started = false;

compiling.then(
  (module) => {
    started = true;
    const offscreen = canvas.transferControlToOffscreen();
    toMap(
      {
        type: "start",
        module,
        canvas: offscreen,
        tileWorkers: count,
        width: size[0],
        height: size[1],
        ratio,
        style: initialStyle,
        terrain: initialTerrain,
        fallbackFontFaces,
        camera: initialCamera,
        localIdeographs,
        capDrapeMemory,
        fixedLimits,
        panic: panic === "map" ? panicMessage : undefined,
        panicTile: panic === "tile" ? panicMessage : undefined,
      },
      [offscreen],
    );
  },
  (error: unknown) =>
    stop(
      `the module didn't compile: ${error instanceof Error ? error.message : String(error)}`,
    ),
);

function showBanner(text: string) {
  banner.textContent = text;
  banner.hidden = false;
}

function unsupported(message: string) {
  const other = OTHER_BACKEND[backend];
  if (!canDraw(other)) {
    stop(
      `this browser has neither WebGPU nor WebGL2 for the map to draw with (${message})`,
    );
    return;
  }
  const url = new URL(location.href);
  try {
    sessionStorage.setItem(
      FAILED_KEY,
      [...new Set([...failed, backend])].join(","),
    );
    url.searchParams.delete("backend");
  } catch {
    url.searchParams.set("backend", other);
  }
  if (url.href === location.href) location.reload();
  else location.replace(url);
}

const LOST_KEY = "mln-lost-device";
const LOST_AGAIN_MS = 60_000;

function lost(message: string) {
  urlState.flush();
  try {
    const last = Number(sessionStorage.getItem(LOST_KEY));
    if (Date.now() - last >= LOST_AGAIN_MS) {
      sessionStorage.setItem(LOST_KEY, String(Date.now()));
      location.reload();
      return;
    }
  } catch {
    // ignore storage failures
  }
  unsupported(message);
}

let markLoaded: (loaded: Loaded) => void = () => {};
let failLoaded: (error: Error) => void = () => {};
let markFatal: (error: Error) => void = () => {};
let fatal: Error | null = null;

interface Pending<T> {
  resolve: (value: T) => void;
  reject: (error: Error) => void;
}
const pixelRequests: Pending<Pixels>[] = [];
const fetchesRequests: Pending<Record<string, number>>[] = [];
const idleRequests: Pending<Camera>[] = [];
const nextFrameRequests: Pending<void>[] = [];
const gpuCheckRequests: Pending<void>[] = [];

function ask<T>(queue: Pending<T>[], message: ToMap): Promise<T> {
  return new Promise((resolve, reject) => {
    if (fatal) {
      reject(fatal);
      return;
    }
    queue.push({ resolve, reject });
    toMap(message);
  });
}

window.mln = {
  backend,
  loaded: new Promise((resolve, reject) => {
    markLoaded = resolve;
    failLoaded = reject;
  }),
  fatal: new Promise((resolve) => {
    markFatal = resolve;
  }),
  readPixels: () => ask(pixelRequests, { type: "readPixels" }),
  fetches: () => ask(fetchesRequests, { type: "fetches" }),
  idle: () => ask(idleRequests, { type: "idle" }),
  nextFrame: () => ask(nextFrameRequests, { type: "nextFrame" }),
  checkGpu: () => ask(gpuCheckRequests, { type: "checkGpu" }),
};
window.mln.loaded.catch(() => {});

function stop(message: string) {
  const error = new Error(message);
  fatal = error;
  console.error(`the map stopped: ${message}`);
  videos.closeAll();
  showBanner(`The map stopped: ${message}`);
  failLoaded(error);
  markFatal(error);
  for (const queue of [
    pixelRequests,
    fetchesRequests,
    idleRequests,
    nextFrameRequests,
    gpuCheckRequests,
  ]) {
    for (const request of queue.splice(0)) request.reject(error);
  }
}

function currentCustomUrl(): string | null {
  return current.key === null && "url" in current.source
    ? current.source.url
    : null;
}

function updateSavedStyles(next: SavedStyle[]) {
  savedStyles = next;
  persistSavedStyles(getLocalStorage(), savedStyles);
  bridge.update({ savedStyles });
}

function sanitizeAttribution(entries: string[]): string[] {
  const cleaned = entries.map((entry) => {
    const doc = new DOMParser().parseFromString(entry, "text/html");
    const container = document.createElement("span");
    const walk = (node: Node, target: HTMLElement) => {
      for (const child of node.childNodes) {
        if (child instanceof Text) {
          target.append(child.data);
        } else if (
          child instanceof HTMLAnchorElement &&
          /^https?:\/\//.test(child.getAttribute("href") ?? "")
        ) {
          const link = document.createElement("a");
          link.href = child.href;
          link.target = "_blank";
          link.rel = "noopener";
          link.textContent = child.textContent;
          target.append(link);
        } else if (child instanceof Element) {
          walk(child, target);
        }
      }
    };
    walk(doc.body, container);
    return { html: container.innerHTML, text: container.textContent.trim() };
  });
  return cleaned
    .filter(
      ({ text }, i) =>
        text &&
        !cleaned.some(
          (other, j) =>
            j !== i &&
            other.text.includes(text) &&
            (other.text.length > text.length || j < i),
        ),
    )
    .map(({ html }) => html);
}

let comparison: Comparison | null = null;
let comparing = false;
let currentProjection: ProjectionType | null = null;
let styleName = "";
let styleSeq = 0;
let probeOwnsStyle = false;
let probeStyleDark: boolean | null = null;

const initialShowcaseId = parsedUrl.view.probe;

const bridge = new MapBridge(
  {
    theme: current.dark ? "dark" : "light",
    backend,
    canSwitchBackend: false,
    styleKey: current.key,
    styleUrl: currentCustomUrl(),
    styleName: current.name,
    savedStyles,
    customStyleDark,
    attributions: [],
    projection: null,
    projectionOverridable: true,
    camera: initialCamera,
    cameraFull: latestCameraFull,
    northDirection: { kind: "angle", degrees: -initialCamera[3] },
    mapSize: size,
    ratio,
    lab: null,
    hover: null,
    compare: false,
    capDrapeMemory,
    telemetry: {
      enabled: false,
      fps: null,
      frameMs: null,
      budgetMs: null,
      stats: null,
      samples: [],
    },
    initialShowcaseId,
    fixedViewport,
    mapTapCount: 0,
  },
  {
    selectShowcase(id) {
      urlState.patch({ probe: id });
      toMap({ type: "labSelectProbe", id });
    },
    setControl(id, value) {
      toMap({ type: "labControl", id, value });
    },
    setCameraControl(id, value) {
      toMap({ type: "labCameraControl", id, value });
    },
    setLodControl(id, value) {
      toMap({ type: "labLodControl", id, value });
    },
    setTool(id, on) {
      toMap({ type: "labTool", id, on });
    },
    clearPopup() {
      toMap({ type: "labClearPopup" });
    },
    setProjection(projection) {
      applyProjection(projection, true);
    },
    selectStyle(next) {
      if (probeOwnsStyle) {
        const [, , , bearing, pitch] = latestCamera;
        const nextCamera: Camera | undefined = next.camera
          ? [
              next.camera.center[1],
              next.camera.center[0],
              next.camera.zoom,
              bearing,
              pitch,
            ]
          : undefined;
        toMap({ type: "labDismissStyleProbe", nextCamera });
        urlState.patch({ probe: null });
        loadCatalogStyle(next, false);
        return;
      }
      if (sameStyle(next, current)) {
        return;
      }
      loadCatalogStyle(next, true);
    },
    selectStyleUrl(url) {
      const next = customStyleFor(url, savedStyles, location.href);
      if (!next) return false;
      if (probeOwnsStyle) {
        toMap({ type: "labDismissStyleProbe" });
        urlState.patch({ probe: null });
      }
      loadCatalogStyle(next, false);
      return true;
    },
    saveCurrentCustomStyle() {
      const url = currentCustomUrl();
      if (!url) return;
      const nextName = styleName || current.name;
      updateSavedStyles(
        upsertSavedStyle(savedStyles, {
          url,
          name: nextName,
          dark: customStyleDark,
        }),
      );
    },
    removeSavedStyle(url) {
      updateSavedStyles(removeSavedStyle(savedStyles, url));
    },
    setCustomStyleDark(url, dark) {
      const updated = setSavedStyleDark(savedStyles, url, dark);
      if (updated) {
        updateSavedStyles(updated);
      }
      if (currentCustomUrl() === url) {
        customStyleDark = dark;
        current = { ...current, dark };
        syncThemeAndStyle();
      }
    },
    getShareUrl() {
      return urlState.buildReloadUrl().href;
    },
    zoomBy(delta) {
      comparison?.lead();
      send({
        kind: "key",
        key: delta > 0 ? "+" : "-",
        modifiers: 0,
        repeat: false,
        time: performance.timeOrigin + performance.now(),
      });
    },
    resetNorth() {
      comparison?.lead();
      toMap({ type: "resetNorth" });
    },
    setCompare(on) {
      void setComparing(on);
    },
    setCapDrapeMemory(on) {
      const url = urlState.buildReloadUrl((nextUrl) => {
        if (on) nextUrl.searchParams.set("drape-cap", "");
        else nextUrl.searchParams.delete("drape-cap");
      });
      location.assign(url);
    },
    setTelemetry(on) {
      setTelemetry(on);
    },
    switchBackend() {
      const url = urlState.buildReloadUrl((nextUrl) => {
        nextUrl.searchParams.set("backend", OTHER_BACKEND[backend]);
      });
      location.assign(url);
    },
    getPreviewModule() {
      return compiling;
    },
    getPreviewConfig() {
      return {
        backend,
        tileWorkers: Math.min(count, 2),
        fallbackFontFaces,
        localIdeographs,
      };
    },
  },
);

document.documentElement.dataset.theme = current.dark ? "dark" : "light";

function syncThemeAndStyle() {
  const isDark = probeOwnsStyle
    ? (probeStyleDark ?? true)
    : current.key === null
      ? customStyleDark
      : Boolean(current.dark);
  const name = probeOwnsStyle
    ? styleName || current.name
    : current.key === null
      ? styleName || current.name
      : current.name;
  bridge.update({
    theme: isDark ? "dark" : "light",
    styleKey: current.key,
    styleUrl: currentCustomUrl(),
    styleName: name,
    customStyleDark,
  });
}

function loadCatalogStyle(next: Style, jumpToStyleCamera: boolean) {
  current = next;
  customStyleDark = Boolean(next.dark);
  probeOwnsStyle = false;
  probeStyleDark = null;
  styleName = "";
  const seq = ++styleSeq;
  bridge.update({ attributions: [] });
  syncThemeAndStyle();
  toMap({ type: "style", seq, style: next.source, terrain: next.terrain });
  if (jumpToStyleCamera && next.camera) {
    const [, , , bearing, pitch] = latestCamera;
    const { center, zoom } = next.camera;
    comparison?.lead();
    toMap({
      type: "jumpTo",
      camera: [center[1], center[0], zoom, bearing, pitch],
    });
  }
  comparison?.setStyle(next);
  urlState.patch({ style: styleUrlParam(next) });
}

function applyProjection(
  projection: ProjectionType | null,
  notifyMap: boolean,
) {
  currentProjection = projection;
  urlState.patch({ projection });
  comparison?.setProjection(projection);
  bridge.update({ projection });
  if (notifyMap) toMap({ type: "projection", projection });
}

async function setComparing(on: boolean) {
  if (on === comparing) return;
  comparing = on;
  bridge.update({ compare: on });
  urlState.patch({ compare: on });
  if (!on) {
    comparison?.remove();
    comparison = null;
    return;
  }
  try {
    const { compare } = await import("./compare.ts");
    const style = current;
    const projection = currentProjection;
    const opened = compare(canvas, {
      style,
      projection,
      camera: latestCamera,
      follow: (next) => toMap({ type: "follow", camera: next }),
      stop: () => toMap({ type: "stop" }),
    });
    if (!comparing) {
      opened.remove();
      return;
    }
    comparison = opened;
    if (!sameStyle(current, style)) comparison.setStyle(current);
    if (currentProjection !== projection)
      comparison.setProjection(currentProjection);
  } catch (error) {
    console.error("the comparison failed to open:", error);
    if (comparing) void setComparing(false);
  }
}

function setTelemetry(on: boolean) {
  urlState.patch({ debug: on });
  bridge.setTelemetryEnabled(on);
  toMap({ type: "debug", on });
}

function applyLabSnapshot(snapshot: LabSnapshot) {
  probeOwnsStyle = Boolean(snapshot.active?.owns_style);
  if (!probeOwnsStyle) probeStyleDark = null;
  urlState.patch({
    lod: extractLodFromControls(snapshot.lod),
    tools: snapshot.tools,
  });
  bridge.update({ lab: snapshot });
  syncThemeAndStyle();
}

function applyLabHostEffect(effect: WebLabHostEffect) {
  switch (effect.type) {
    case "hover":
      bridge.update({ hover: effect.popup });
      break;
    case "loadCatalogStyle": {
      const next = styleFor(effect.key, savedStyles);
      if (probeOwnsStyle || !sameStyle(next, current)) {
        loadCatalogStyle(next, false);
      }
      break;
    }
    case "restoreCatalogStyle":
      loadCatalogStyle(current, false);
      break;
    case "probeStyleDark":
      probeOwnsStyle = true;
      probeStyleDark = effect.dark;
      styleName = "";
      syncThemeAndStyle();
      break;
    case "projection":
      applyProjection(effect.projection, false);
      break;
    case "freeBearing":
      urlState.patch({ freeBearing: effect.on });
      break;
    case "syncClock":
      break;
  }
}

function showBox(corners: Box | null) {
  box.hidden = !corners;
  if (!corners) return;
  const [x0, y0, x1, y1] = corners;
  Object.assign(box.style, {
    left: `${origin.left + window.scrollX + Math.min(x0, x1)}px`,
    top: `${origin.top + window.scrollY + Math.min(y0, y1)}px`,
    width: `${Math.abs(x1 - x0)}px`,
    height: `${Math.abs(y1 - y0)}px`,
  });
}

map.onmessage = ({ data }: MessageEvent<FromMap>) => {
  switch (data.type) {
    case "canvasSize":
      fitCanvas(data.width, data.height, data.ratio);
      break;
    case "box":
      showBox(data.box);
      break;
    case "notch":
      navigator.vibrate?.(10);
      break;
    case "mapTap":
      bridge.notifyMapTap();
      break;
    case "status":
      break;
    case "loaded":
      markLoaded(data.loaded);
      syncThemeAndStyle();
      break;
    case "pixels":
      pixelRequests.shift()?.resolve(data.pixels);
      break;
    case "fetches":
      fetchesRequests.shift()?.resolve(data.fetches);
      break;
    case "idle":
      idleRequests.shift()?.resolve(data.camera);
      break;
    case "nextFrame":
      nextFrameRequests.shift()?.resolve();
      break;
    case "gpuChecked":
      for (const request of gpuCheckRequests.splice(0)) request.resolve();
      break;
    case "fatal":
      stop(data.message);
      break;
    case "unsupported":
      unsupported(data.message);
      break;
    case "lost":
      lost(data.message);
      break;
    case "pong":
      break;
    case "camera":
      latestCamera = data.camera;
      latestCameraFull = data.full;
      comparison?.cameraChanged(data.camera);
      bridge.update({
        camera: data.camera,
        cameraFull: data.full,
        northDirection: data.northDirection,
      });
      urlState.onCameraChange(data.full);
      break;
    case "attribution":
      bridge.update({ attributions: sanitizeAttribution(data.attribution) });
      break;
    case "projectionOverridable":
      if (data.seq !== styleSeq) break;
      bridge.update({ projectionOverridable: data.overridable });
      break;
    case "styleName": {
      if (data.seq !== styleSeq) break;
      styleName = data.name;
      const customUrl = currentCustomUrl();
      if (!probeOwnsStyle && customUrl && data.name) {
        const updated = updateLoadedStyleName(
          savedStyles,
          customUrl,
          data.name,
        );
        if (updated) updateSavedStyles(updated);
      }
      syncThemeAndStyle();
      break;
    }
    case "frame":
      bridge.pushSample(data.sample);
      break;
    case "stats":
      bridge.setStats(data.stats);
      break;
    case "videoOpen":
    case "videoControl":
    case "videoSeek":
      videos.handle(data);
      break;
    case "labSnapshot":
      applyLabSnapshot(data.snapshot);
      break;
    case "labHostEffect":
      applyLabHostEffect(data.effect);
      break;
  }
};

// Map canvas input forwarding (runs directly on #map outside React).
const send = (input: Input) => {
  if (inputs.push(input) === 1) queueMicrotask(sendInputs);
};
const time = (e: Event) => performance.timeOrigin + e.timeStamp;
const modifiers = (e: MouseEvent | KeyboardEvent) =>
  (e.shiftKey ? 1 : 0) |
  (e.ctrlKey ? 2 : 0) |
  (e.altKey ? 4 : 0) |
  (e.metaKey ? 8 : 0);
const KEYS = new Set([
  "ArrowLeft",
  "ArrowRight",
  "ArrowUp",
  "ArrowDown",
  "+",
  "=",
  "-",
  "_",
]);
let origin = canvas.getBoundingClientRect();
const at = (e: MouseEvent) => ({
  x: e.clientX - origin.left,
  y: e.clientY - origin.top,
});

canvas.addEventListener("pointerdown", (e) => {
  canvas.focus({ preventScroll: true });
  origin = canvas.getBoundingClientRect();
  send({
    kind: "pointer_down",
    id: e.pointerId,
    pointerType: e.pointerType,
    button: e.button,
    ...at(e),
    modifiers: modifiers(e),
    time: time(e),
  });
  if (e.button === 0 || e.button === 2) canvas.setPointerCapture(e.pointerId);
});

const raw = "onpointerrawupdate" in HTMLElement.prototype;
const hovering = (e: PointerEvent) =>
  e.pointerType !== "touch" && e.buttons === 0;
const move = (e: PointerEvent) =>
  send({
    kind: "pointer_move",
    id: e.pointerId,
    ...at(e),
    time: time(e),
    hovering: hovering(e),
  });
if (raw) {
  canvas.addEventListener("pointerrawupdate", (e) => {
    if (e instanceof PointerEvent && e.pointerType !== "touch") move(e);
  });
}
canvas.addEventListener("pointermove", (e) => {
  if (!raw || e.pointerType === "touch") move(e);
  // Move the tooltip on coalesced events even when its content hasn't changed.
  const lab = bridge.getSnapshot().lab;
  if (hovering(e) && lab?.tools.inspect && !lab.popup) {
    const below = e.clientY < window.innerHeight / 2;
    uiRoot.style.setProperty("--inspect-x", `${e.clientX}px`);
    uiRoot.style.setProperty(
      "--inspect-y",
      `${e.clientY + (below ? 16 : -16)}px`,
    );
    uiRoot.style.setProperty("--inspect-offset", below ? "0%" : "-100%");
  }
});
const leave = (e: Event) => send({ kind: "pointer_leave", time: time(e) });
canvas.addEventListener("pointerleave", leave);
window.addEventListener("blur", leave);
canvas.addEventListener("pointerup", (e) =>
  send({ kind: "pointer_up", id: e.pointerId, ...at(e), time: time(e) }),
);
canvas.addEventListener("pointercancel", (e) =>
  send({ kind: "pointer_cancel", id: e.pointerId, time: time(e) }),
);
canvas.addEventListener(
  "wheel",
  (e) => {
    e.preventDefault();
    const delta = wheelDelta(e);
    if (delta.amount !== 0)
      send({
        kind: "wheel",
        ...at(e),
        ...delta,
        modifiers: modifiers(e),
        time: time(e),
      });
  },
  { passive: false },
);

const MODIFIER_KEYS = new Set(["Shift", "Control"]);
const keyEvent = (e: KeyboardEvent) => {
  if (MODIFIER_KEYS.has(e.key))
    send({ kind: "modifiers", modifiers: modifiers(e), time: time(e) });
};
canvas.addEventListener("keydown", (e) => {
  keyEvent(e);
  if (KEYS.has(e.key)) e.preventDefault();
  if (KEYS.has(e.key) || e.key === "Escape")
    send({
      kind: "key",
      key: e.key,
      modifiers: modifiers(e),
      repeat: e.repeat,
      time: time(e),
    });
});
canvas.addEventListener("keyup", keyEvent);
canvas.addEventListener("blur", (e) => send({ kind: "blur", time: time(e) }));
canvas.addEventListener("contextmenu", (e) => e.preventDefault());

new ResizeObserver(() => {
  origin = canvas.getBoundingClientRect();
  const next: [number, number] = [mapBox.clientWidth, mapBox.clientHeight];
  if (next[0] === size[0] && next[1] === size[1]) return;
  size = next;
  toMap({ type: "resize", width: size[0], height: size[1] });
  bridge.update({ mapSize: size });
}).observe(mapBox);

if (parsedUrl.ratio === null) {
  const watchRatio = (currentRatio: number) => {
    matchMedia(`(resolution: ${currentRatio}dppx)`).addEventListener(
      "change",
      () => {
        ratio = window.devicePixelRatio || 1;
        toMap({ type: "pixelRatio", ratio });
        bridge.update({ ratio });
        watchRatio(ratio);
      },
      { once: true },
    );
  };
  watchRatio(ratio);
}

const WORKER_LOST_KEY = "mln-lost-worker";
const WORKER_LOST_AGAIN_MS = 10_000;
watchWorkers({
  owner: map,
  isActive: () => started && fatal === null,
  onOwnerLost: () => {
    urlState.flush();
    try {
      const last = Number(sessionStorage.getItem(WORKER_LOST_KEY));
      if (Date.now() - last >= WORKER_LOST_AGAIN_MS) {
        sessionStorage.setItem(WORKER_LOST_KEY, String(Date.now()));
        location.reload();
        return;
      }
    } catch {
      // ignore storage failures
    }
    stop("the map worker stopped responding");
  },
  onEnsureTileWorkers: () => toMap({ type: "ensureTileWorkers" }),
});

window.addEventListener("hashchange", () => {
  if (urlState.isOwnHash(location.hash)) return;
  const next = cameraFromHash(location.hash);
  if (next) {
    urlState.acceptExternalHash(location.hash, next);
    toMap({ type: "jumpTo", camera: next });
  }
});

async function otherBackendCanDraw(): Promise<boolean> {
  const other = OTHER_BACKEND[backend];
  if (!canDraw(other)) return false;
  if (other !== "webgpu") return true;
  try {
    const options = { powerPreference: "high-performance" } as const;
    return (await navigator.gpu.requestAdapter(options)) !== null;
  } catch {
    return false;
  }
}
void otherBackendCanDraw().then((can) => {
  if (can) bridge.update({ canSwitchBackend: true });
});

// Apply initial URL parameters.
if (parsedUrl.view.compare) void setComparing(true);
if (parsedUrl.view.freeBearing) {
  toMap({ type: "globeFreeBearing", on: true });
}
if (parsedUrl.view.projection !== null) {
  applyProjection(parsedUrl.view.projection, true);
}
if (parsedUrl.view.debug) setTelemetry(true);
if (Math.abs(parsedUrl.view.roll) >= 0.05) {
  toMap({
    type: "labCameraControl",
    id: "roll",
    value: { type: "number", value: parsedUrl.view.roll },
  });
}
if (Math.abs(parsedUrl.view.fov - DEFAULT_FOV) >= 0.05) {
  toMap({
    type: "labCameraControl",
    id: "fov",
    value: { type: "number", value: parsedUrl.view.fov },
  });
}
if (parsedUrl.view.tools.label_boxes) {
  toMap({ type: "labTool", id: "label-boxes", on: true });
}
if (parsedUrl.view.tools.inspect) {
  toMap({ type: "labTool", id: "inspect", on: true });
}
if (parsedUrl.view.tools.tile_borders) {
  toMap({
    type: "labLodControl",
    id: "tile-borders",
    value: { type: "bool", value: true },
  });
}
if (parsedUrl.view.tools.tile_colors) {
  toMap({
    type: "labLodControl",
    id: "tile-colors",
    value: { type: "bool", value: true },
  });
}
if (
  parsedUrl.view.lod.preset !== null &&
  parsedUrl.view.lod.preset !== "default"
) {
  toMap({
    type: "labLodControl",
    id: "preset",
    value: { type: "string", value: parsedUrl.view.lod.preset },
  });
} else if (
  parsedUrl.view.lod.preset === null &&
  parsedUrl.view.lod.zoomTolerance !== null
) {
  toMap({
    type: "labLodControl",
    id: "zoom-tolerance",
    value: { type: "number", value: parsedUrl.view.lod.zoomTolerance },
  });
}
if (Math.abs(parsedUrl.view.lod.zoomShift) >= 0.01) {
  toMap({
    type: "labLodControl",
    id: "zoom-shift",
    value: { type: "number", value: parsedUrl.view.lod.zoomShift },
  });
}
if (initialShowcaseId) {
  toMap({ type: "labSelectProbe", id: initialShowcaseId });
}

createRoot(uiRoot).render(<App bridge={bridge} />);
