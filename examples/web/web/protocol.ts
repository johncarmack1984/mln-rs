// The messages between the page (main.tsx), the map's Web Worker
// (map-worker.ts), the style picker's previews' (preview-worker.ts), and
// their nested tile workers' Web Workers (tile-worker.ts).

import type { Terrain } from "./styles.ts";

/** A projection type of the style spec. */
export type ProjectionType = "mercator" | "globe";

/** One segment in a segmented control. */
export interface SegmentOption {
  value: string;
  label: string;
  icon?: string;
}

/** Camera field bound to a live-synced slider. */
export type CameraField = "pitch" | "bearing" | "roll" | "fov";

/** One destination row in a places list. */
export interface PlaceItem {
  id: string;
  name: string;
  subtitle?: string;
}

/** One control row in an active showcase's sheet. */
export type LabControl =
  | {
      id: string;
      label: string;
      type: "segmented";
      value: string;
      options: SegmentOption[];
      style?: "pills" | "compact";
    }
  | {
      id: string;
      label: string;
      type: "slider";
      value: number;
      min: number;
      max: number;
      step: number;
      unit: string;
      display?: string;
      live?: CameraField;
    }
  | { id: string; label: string; type: "switch"; value: boolean }
  | {
      id: string;
      label: string;
      type: "swatches";
      value: string;
      presets: string[];
    }
  | {
      id: string;
      label: string;
      type: "search";
      value: string;
      placeholder: string;
    }
  | {
      id: string;
      label: string;
      type: "places";
      items: PlaceItem[];
      active?: string;
    }
  | {
      id: string;
      label: string;
      type: "play";
      playing: boolean;
      play_label: string;
      pause_label: string;
    }
  | {
      id: string;
      label: string;
      type: "stat";
      text: string;
    };

/** Value sent back to Rust when the user interacts with a showcase control. */
export type LabControlValue =
  | { type: "bool"; value: boolean }
  | { type: "number"; value: number }
  | { type: "string"; value: string }
  | { type: "trigger" };

export interface ShowcaseListItem {
  id: string;
  title: string;
  icon: string;
  description: string;
}

export interface ActiveShowcase {
  id: string;
  title: string;
  icon: string;
  description: string;
  controls: LabControl[];
  needs_tap: boolean;
  owns_style: boolean;
}

export interface ToolState {
  tile_borders: boolean;
  tile_colors: boolean;
  label_boxes: boolean;
  inspect: boolean;
}

export interface MapPopup {
  screen_x: number;
  screen_y: number;
  title: string;
  subtitle: string;
  rows: [string, string][];
}

export interface LabSnapshot {
  showcases: ShowcaseListItem[];
  active: ActiveShowcase | null;
  /** The Camera popover's controls, independent of the active showcase. */
  camera: LabControl[];
  /** The Level of detail popover's controls, as independent of it. */
  lod: LabControl[];
  tools: ToolState;
  popup?: MapPopup;
}

/** Full live camera including roll and FOV. */
export type CameraFull = [
  lat: number,
  lon: number,
  zoom: number,
  bearing: number,
  pitch: number,
  roll: number,
  fov: number,
];

/** Host-level effect emitted by the Rust Lab inside the map worker. */
export type WebLabHostEffect =
  | { type: "hover"; popup: MapPopup | null }
  | { type: "syncClock"; unix_seconds: number }
  | { type: "fetchJson"; request_id: number; url: string }
  | { type: "loadStyleImage"; probe: string; id: string; file: string }
  | { type: "loadCatalogStyle"; key: string }
  | { type: "restoreCatalogStyle" }
  | { type: "probeStyleDark"; dark: boolean }
  | { type: "projection"; projection: ProjectionType | null }
  | { type: "freeBearing"; on: boolean };

/** What the map draws with, each a build of the module. */
export type Backend = "webgpu" | "webgl2";

/** The module's bindings (pkg/mln_web.js). */
type Module = typeof import("./pkg/mln_web.js");
/** `names` of the bindings of either build of the module, and its start. */
export type Bindings<Names extends keyof Module> = Pick<Module, Names> & {
  default: (options: {
    module_or_path: WebAssembly.Module;
  }) => Promise<unknown>;
};

/** Optional check-only bindings present only in `gpu-check` builds. */
export interface CheckBindings {
  panic_for_check?: (message: string) => void;
}

/** Optional check-only methods on `WebMap`, present only in `gpu-check` builds. */
export interface CheckWebMap {
  start_gpu_check?: () => void;
  take_gpu_check?: () => boolean;
}

/** A camera: degrees, but for the zoom. */
export type Camera = [
  lat: number,
  lon: number,
  zoom: number,
  bearing: number,
  pitch: number,
];

/**
 * A call of one of WebMap's input methods, by the event's time as
 * performance.timeOrigin + timeStamp, which the map's Web Worker turns into
 * its own performance.now(). Positions are CSS pixels from the canvas's
 * top-left corner; modifiers are bits: Shift 1, Ctrl 2, Alt 4, Meta 8.
 */
export type Input =
  | {
      kind: "pointer_down";
      id: number;
      pointerType: string;
      button: number;
      x: number;
      y: number;
      modifiers: number;
      time: number;
    }
  | {
      kind: "pointer_move";
      id: number;
      x: number;
      y: number;
      time: number;
      hovering: boolean;
    }
  | { kind: "pointer_leave"; time: number }
  | { kind: "pointer_up"; id: number; x: number; y: number; time: number }
  | { kind: "pointer_cancel"; id: number; time: number }
  // `wheel` is WebMap::wheel's kind: WHEEL_NOTCHES or WHEEL_PIXELS.
  | {
      kind: "wheel";
      x: number;
      y: number;
      wheel: number;
      amount: number;
      modifiers: number;
      time: number;
    }
  | {
      kind: "key";
      key: string;
      modifiers: number;
      repeat: boolean;
      time: number;
    }
  // A modifier key went down or up: the modifiers held now.
  | { kind: "modifiers"; modifiers: number; time: number }
  | { kind: "blur"; time: number };

/** WebMap::wheel's `kind`: continuous scrolling, in pixels. */
export const WHEEL_PIXELS = 0;
/** WebMap::wheel's `kind`: a mouse wheel's detents, which the map eases. */
export const WHEEL_NOTCHES = 1;

/** Where a style loads from: a URL, or a style document's JSON text. */
export type StyleSource = { url: string } | { json: string };

/** What starts the map, once the module compiled. */
export interface Start {
  type: "start";
  module: WebAssembly.Module;
  canvas: OffscreenCanvas;
  /** Number of nested tile workers' Web Workers to start. */
  tileWorkers: number;
  /** CSS pixels. */
  width: number;
  height: number;
  ratio: number;
  style: StyleSource;
  /** The terrain the map adds to the style (styles.ts). */
  terrain: Terrain | undefined;
  /** JSON: font files that every font stack falls back to. */
  fallbackFontFaces: string | null;
  camera: Camera;
  /**
   * Whether the map draws CJK glyphs with the browser's fonts rather than
   * downloading them.
   */
  localIdeographs: boolean;
  /** Whether to enable the demo's optional terrain drape GPU memory cap. */
  capDrapeMemory: boolean;
  /** Whether to start with fixed pitch and free bearing limits (for check/check.mjs). */
  fixedLimits: boolean;
  /** A message to panic with once the map exists, for check/check.mjs. */
  panic: string | undefined;
  /** A message to panic tile worker 0 with once it starts, for check/check.mjs. */
  panicTile: string | undefined;
}

/** From the page to the map's Web Worker. */
export type ToMap =
  | { type: "preload"; style: StyleSource; ratio: number; zoom: number }
  | Start
  | { type: "ping"; id: number }
  | { type: "ensureTileWorkers" }
  | { type: "readPixels" }
  // Run mln_engine's conformance cases of writes from JS arrays, and of
  // writes while the instance's memory grows, on a GPU of the map's backend
  // (WebMap::start_gpu_check), for check/check.mjs.
  | { type: "checkGpu" }
  | { type: "fetches" }
  | { type: "idle" }
  | { type: "nextFrame" }
  | { type: "resize"; width: number; height: number }
  | { type: "pixelRatio"; ratio: number }
  | {
      type: "style";
      seq: number;
      style: StyleSource;
      terrain: Terrain | undefined;
    }
  | { type: "jumpTo"; camera: Camera }
  | { type: "resetNorth" }
  // The projection the map draws with in place of the style's
  // (WebMap::set_projection): a style spec projection type, or null for the
  // style's own.
  | { type: "projection"; projection: ProjectionType | null }
  // Whether drags and zooms on the globe turn the bearing
  // (WebMap::set_globe_free_bearing).
  | { type: "globeFreeBearing"; on: boolean }
  // Another map's camera, which this one follows.
  | { type: "follow"; camera: Camera }
  // Stop the camera's own motion: an ease, momentum, a wheel's eased zoom.
  | { type: "stop" }
  // The page's inputs of one task, such as the moves of a touch's fingers,
  // which the map applies before it draws again.
  | { type: "input"; inputs: Input[] }
  // Whether the page shows its debug overlay (debug.ts): while it does, the
  // map's Web Worker reports each frame that draws.
  | { type: "debug"; on: boolean }
  // Showcase & Tools interactions forwarded to the shared Rust Lab core.
  | { type: "labSelectProbe"; id: string | null }
  | { type: "labDismissStyleProbe"; nextCamera?: Camera }
  | { type: "labControl"; id: string; value: LabControlValue }
  | { type: "labCameraControl"; id: string; value: LabControlValue }
  | { type: "labLodControl"; id: string; value: LabControlValue }
  | { type: "labTool"; id: string; on: boolean }
  | { type: "labClearPopup" }
  // A frame of the video that a VideoRequest opened and its time in seconds,
  // or why the video doesn't play (video.ts).
  | {
      type: "videoFrame";
      id: number;
      frame: ImageBitmap;
      time: number;
    }
  | { type: "videoError"; id: number; message: string };

/**
 * What the map's video players ask of the page, which plays their videos
 * (video.ts): a video to open, by an id of the map's Web Worker, and its
 * controls.
 */
export type VideoRequest =
  | { type: "videoOpen"; id: number; urls: string[] }
  | {
      type: "videoControl";
      id: number;
      control: "play" | "pause" | "close" | "frameConsumed";
    }
  | { type: "videoSeek"; id: number; seconds: number };

export interface Loaded {
  loadedMs: number;
  replies: number;
}

export interface Pixels {
  width: number;
  height: number;
  /** RGBA rows of the canvas's physical size. */
  pixels: Uint8Array;
}

/** A box-zoom drag's box, [x0, y0, x1, y1] in CSS pixels. */
export type Box = [number, number, number, number];

/** A frame that the map's Web Worker drew, for the debug overlay. */
export interface FrameSample {
  /** Milliseconds since the frame that drew before it. */
  interval: number;
  /**
   * Milliseconds of work since the frame before it, by phase, in PHASES's
   * order (WebMap::frame_timings).
   */
  phases: number[];
}

/** The phases of FrameSample's `phases`, in order. */
export const PHASES = ["render", "submit", "tasks"] as const;

/** What the debug overlay shows of the map beside its frames. */
export interface DebugStats {
  /** Draw calls of the last frame drawn. */
  drawCalls: number;
  /** Bytes of the map's wasm instance's memory. */
  memory: number;
  /** Bytes of the live textures and buffers on the GPU. */
  gpuMemory: number;
  /** Requests the map's Web Worker is waiting on, and all it has made. */
  pending: number;
  requests: number;
  /** Milliseconds the current style took to load fully, once it has. */
  loadedMs: number | null;
}

/** Where true geographic North points on screen at the camera's center. */
export type NorthDirection =
  | { kind: "angle"; degrees: number }
  | { kind: "atPole"; pole: "north" | "south" }
  | { kind: "unavailable" };

/** From the map's Web Worker to the page. */
export type FromMap =
  | { type: "status"; text: string }
  // The canvas's size in device pixels, which the map draws at `ratio`
  // device pixels per CSS pixel: at the start, and after each resize.
  | { type: "canvasSize"; width: number; height: number; ratio: number }
  // Once the map is fully loaded, and again once each later style is.
  | { type: "loaded"; loaded: Loaded }
  | { type: "pixels"; pixels: Pixels }
  // The GPU check passed; a failed one panics.
  | { type: "gpuChecked" }
  // Every URL the map's Web Worker fetched, and how many times.
  | { type: "fetches"; fetches: Record<string, number> }
  // The camera, once the map is fully loaded and has stopped moving.
  | { type: "idle"; camera: Camera }
  // The map's next animation frame has run, with the inputs before it.
  | { type: "nextFrame" }
  | { type: "box"; box: Box | null }
  // A gesture reached a notch: the page plays its haptic.
  | { type: "notch" }
  // A primary single-tap occurred on the map (never on drags or right-clicks).
  | { type: "mapTap" }
  | {
      type: "camera";
      camera: Camera;
      full: CameraFull;
      northDirection: NorthDirection;
    }
  | { type: "attribution"; attribution: string[] }
  | { type: "styleName"; seq: number; name: string }
  // Whether the loaded style can be drawn in another projection: its own puts
  // its features on the Earth.
  | { type: "projectionOverridable"; seq: number; overridable: boolean }
  // While the page shows its debug overlay.
  | { type: "frame"; sample: FrameSample }
  | { type: "stats"; stats: DebugStats }
  // Lab UI snapshot and host-coordinated effects.
  | { type: "labSnapshot"; snapshot: LabSnapshot }
  | { type: "labHostEffect"; effect: WebLabHostEffect }
  // The map stopped: a panic, or it failed to start.
  | { type: "fatal"; message: string }
  // The map didn't start: the browser's API couldn't draw it.
  | { type: "unsupported"; message: string }
  // The map lost its device, as when the browser's GPU process restarts.
  | { type: "lost"; message: string }
  // Liveness reply to `{ type: "ping", id }`.
  | { type: "pong"; id: number }
  | VideoRequest;

/** A style's preview in the style picker (previews.ts). */
export interface Preview {
  id: string;
  canvas: OffscreenCanvas;
  style: StyleSource;
  /** The terrain the map adds to the style (styles.ts). */
  terrain: Terrain | undefined;
  /** Initial camera for this preview. */
  camera: Camera;
}

/**
 * Starts the style picker's preview Web Worker (preview-worker.ts). Individual
 * previews are attached lazily via `add` as cards enter the viewport.
 */
export interface StartPreviews {
  type: "start";
  module: WebAssembly.Module;
  /** Number of nested tile workers' Web Workers to start. */
  tileWorkers: number;
  /** Every preview's size, in CSS pixels. */
  width: number;
  height: number;
  ratio: number;
  /** The projection in place of the styles' own, as ToMap's. */
  projection: ProjectionType | null;
  /** As Start's. */
  fallbackFontFaces: string | null;
  localIdeographs: boolean;
}

/** From the page to the previews' Web Worker. */
export type ToPreviews =
  | StartPreviews
  | { type: "ping"; id: number }
  | { type: "ensureTileWorkers" }
  | { type: "add"; preview: Preview }
  | { type: "remove"; id: string }
  | { type: "visibility"; id: string; visible: boolean }
  // Updated cameras keyed by preview `id`, applied on the next visible frame.
  | { type: "cameras"; cameras: Record<string, Camera> }
  | { type: "projection"; projection: ProjectionType | null }
  | { type: "resize"; width: number; height: number }
  | { type: "pixelRatio"; ratio: number };

/**
 * From the previews' Web Worker to the page: the previews stopped, or a
 * liveness reply.
 */
export type FromPreviews =
  | { type: "fatal"; message: string }
  | { type: "pong"; id: number };

/** Messages sent directly to a nested tile worker over `Worker.postMessage`. */
export type ToTileWorker =
  | {
      session: number;
      module: WebAssembly.Module;
      dataCacheBytes: number;
    }
  | [number, unknown]
  | { ping: number }
  | { type: "syncClock"; unixSeconds: number; seq: number }
  | { type: "panic"; message: string };

/** Messages sent back by a tile worker over `Worker.postMessage`. */
export type FromTileWorker =
  | [number, (Uint8Array | ImageBitmap)[][]]
  | { pong: number }
  | { type: "clockAck"; seq: number }
  | { fatal: string };

declare global {
  /** The message of the panic that aborted this instance (src/lib.rs). */
  var mlnPanic: string | undefined;
}
