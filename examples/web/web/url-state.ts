// Centralized URL state parsing and History synchronization for the web demo.
// Keeps shareable view state (style, camera, projection, tools, LOD, showcase)
// in the URL while leaving harness/test parameters untouched.

import type {
  Backend,
  Camera,
  CameraFull,
  LodPreset,
  ProjectionType,
  ToolState,
} from "./protocol.ts";

/** Default camera vertical field of view in degrees (matches WebMap::live_camera). */
export const DEFAULT_FOV = 36.87;

/** Default LOD zoom tolerance (matches mln_engine::tile_store::DEFAULT_ZOOM_TOLERANCE). */
export const DEFAULT_ZOOM_TOLERANCE = 2.5;

export const LOD_PRESETS = [
  "default",
  "gl-js",
  "by-size",
  "one-zoom",
] as const satisfies readonly LodPreset[];

export interface UrlLodState {
  /** Named preset, or `null` when zoom tolerance is set to a custom value. */
  preset: LodPreset | null;
  /** Custom zoom tolerance when `preset === null` (0..8). */
  zoomTolerance: number | null;
  /** Tile LOD zoom shift (-3..3, default 0). */
  zoomShift: number;
}

export interface UrlViewState {
  /** Catalog style key, custom style URL, or `null` for the catalog default. */
  style: string | null;
  probe: string | null;
  projection: ProjectionType | null;
  freeBearing: boolean;
  compare: boolean;
  debug: boolean;
  capDrapeMemory: boolean;
  tools: ToolState;
  lod: UrlLodState;
  roll: number;
  fov: number;
}

export interface QueryCamera {
  lat?: number;
  lon?: number;
  zoom?: number;
  bearing?: number;
  pitch?: number;
}

export interface ParsedUrl {
  view: UrlViewState;
  hashCamera: Camera | null;
  queryCamera: QueryCamera;
  backend: Backend | null;
  workers: number | null;
  fixedViewport: { width: number; height: number } | null;
  ratio: number | null;
  localIdeographs: boolean;
  fallbackFontFaces: string | null;
  panic: string | null;
}

const PROJECTION_FROM_PARAM: Record<string, ProjectionType | null> = {
  style: null,
  flat: "mercator",
  mercator: "mercator",
  globe: "globe",
};

function projectionToParam(projection: ProjectionType | null): string | null {
  if (projection === "mercator") return "flat";
  if (projection === "globe") return "globe";
  return null;
}

function parseBoolFlag(params: URLSearchParams, name: string): boolean {
  const value = params.get(name);
  if (value === null) return false;
  const lower = value.toLowerCase();
  return lower !== "false" && lower !== "0";
}

function parseFiniteNumber(
  params: URLSearchParams,
  name: string,
): number | undefined {
  const raw = params.get(name);
  if (raw === null || raw.trim() === "") return undefined;
  const value = Number(raw);
  return Number.isFinite(value) ? value : undefined;
}

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

function roundStr(value: number, places: number): string {
  const rounded = Number(value.toFixed(places));
  return String(Object.is(rounded, -0) ? 0 : rounded);
}

function isLodPreset(value: string): value is LodPreset {
  return (LOD_PRESETS as readonly string[]).includes(value);
}

export function cameraFromHash(hash: string): Camera | null {
  if (!hash || hash === "#") return null;
  const parts = hash.slice(1).split("/").map(Number);
  if (parts.some((part) => !Number.isFinite(part))) return null;
  const [zoom, lat, lon, bearing = 0, pitch = 0, ...rest] = parts;
  if (
    zoom === undefined ||
    lat === undefined ||
    lon === undefined ||
    rest.length > 0
  ) {
    return null;
  }
  return [lat, lon, zoom, bearing, pitch];
}

export function hashFromCamera([
  lat,
  lon,
  zoom,
  bearing,
  pitch,
]: Camera): string {
  const digits = Math.max(
    0,
    Math.ceil(Math.log10((2 ** zoom * 512) / 360 / 0.5)),
  );
  let hash = `#${roundStr(zoom, 2)}/${roundStr(lat, digits)}/${roundStr(lon, digits)}`;
  if (Math.abs(bearing) >= 0.05 || Math.abs(pitch) >= 0.5) {
    hash += `/${roundStr(bearing, 1)}/${roundStr(pitch, 0)}`;
  }
  return hash;
}

export function parseUrl(search: string, hash: string): ParsedUrl {
  const params = new URLSearchParams(search);

  const requestedBackend = params.get("backend");
  const backend: Backend | null =
    requestedBackend === "webgpu" || requestedBackend === "webgl2"
      ? requestedBackend
      : null;

  const width = parseFiniteNumber(params, "width");
  const height = parseFiniteNumber(params, "height");
  const fixedViewport =
    width !== undefined && height !== undefined ? { width, height } : null;

  const ratio = parseFiniteNumber(params, "ratio") ?? null;
  const workers = parseFiniteNumber(params, "workers") ?? null;

  const localFamily = params.get("localIdeographFontFamily");
  const localIdeographs = localFamily !== "" && localFamily !== "false";
  const fallbackFontFaces = params.get("fallbackFontFaces");
  const panic = params.get("panic");

  const projectionRaw = params.get("projection");
  const projection =
    projectionRaw !== null
      ? (PROJECTION_FROM_PARAM[projectionRaw] ?? null)
      : null;

  const lodRaw = params.get("lod");
  const zoomToleranceRaw = parseFiniteNumber(params, "zoom-tolerance");
  const zoomShiftRaw = parseFiniteNumber(params, "zoom-shift");
  const zoomShift = zoomShiftRaw !== undefined ? clamp(zoomShiftRaw, -3, 3) : 0;

  let lod: UrlLodState;
  if (lodRaw !== null && isLodPreset(lodRaw)) {
    lod = { preset: lodRaw, zoomTolerance: null, zoomShift };
  } else if (zoomToleranceRaw !== undefined) {
    const clamped = clamp(zoomToleranceRaw, 0, 8);
    lod =
      Math.abs(clamped - DEFAULT_ZOOM_TOLERANCE) < 0.01
        ? { preset: "default", zoomTolerance: null, zoomShift }
        : { preset: null, zoomTolerance: clamped, zoomShift };
  } else {
    lod = { preset: "default", zoomTolerance: null, zoomShift };
  }

  const rollRaw = parseFiniteNumber(params, "roll");
  const fovRaw = parseFiniteNumber(params, "fov");

  const queryCamera: QueryCamera = {};
  const lat = parseFiniteNumber(params, "lat");
  const lon = parseFiniteNumber(params, "lon");
  const zoom = parseFiniteNumber(params, "zoom");
  const bearing = parseFiniteNumber(params, "bearing");
  const pitch = parseFiniteNumber(params, "pitch");
  if (lat !== undefined) queryCamera.lat = lat;
  if (lon !== undefined) queryCamera.lon = lon;
  if (zoom !== undefined) queryCamera.zoom = zoom;
  if (bearing !== undefined) queryCamera.bearing = bearing;
  if (pitch !== undefined) queryCamera.pitch = pitch;

  const styleRaw = params.get("style");
  const probeRaw = params.get("probe");

  return {
    view: {
      style: styleRaw && styleRaw.trim() !== "" ? styleRaw.trim() : null,
      probe: probeRaw && probeRaw.trim() !== "" ? probeRaw.trim() : null,
      projection,
      freeBearing: parseBoolFlag(params, "freeBearing"),
      compare: parseBoolFlag(params, "compare"),
      debug: parseBoolFlag(params, "debug"),
      capDrapeMemory: parseBoolFlag(params, "drape-cap"),
      tools: {
        label_boxes: parseBoolFlag(params, "label-boxes"),
        inspect: parseBoolFlag(params, "inspect"),
        tile_borders: parseBoolFlag(params, "tile-borders"),
        tile_colors: parseBoolFlag(params, "tile-colors"),
      },
      lod,
      roll: rollRaw !== undefined ? clamp(rollRaw, -45, 45) : 0,
      fov: fovRaw !== undefined ? clamp(fovRaw, 20, 70) : DEFAULT_FOV,
    },
    hashCamera: cameraFromHash(hash),
    queryCamera,
    backend,
    workers,
    fixedViewport,
    ratio,
    localIdeographs,
    fallbackFontFaces,
    panic,
  };
}

function setBoolParam(params: URLSearchParams, name: string, on: boolean) {
  if (on) params.set(name, "");
  else params.delete(name);
}

/**
 * Produces a new URL from `baseUrl` with the managed `view` state applied,
 * preserving unmanaged query params (e.g. `backend`, `workers`, `width`, `height`).
 */
export function applyViewStateToUrl(
  baseUrl: URL,
  view: UrlViewState,
  defaultStyleKey: string,
  cameraHash?: string,
): URL {
  const url = new URL(baseUrl.href);
  const params = url.searchParams;

  if (view.style === null || view.style === defaultStyleKey) {
    params.delete("style");
  } else {
    params.set("style", view.style);
  }

  if (view.probe === null) params.delete("probe");
  else params.set("probe", view.probe);

  const proj = projectionToParam(view.projection);
  if (proj === null) params.delete("projection");
  else params.set("projection", proj);

  setBoolParam(params, "freeBearing", view.freeBearing);
  setBoolParam(params, "compare", view.compare);
  setBoolParam(params, "debug", view.debug);
  setBoolParam(params, "drape-cap", view.capDrapeMemory);
  setBoolParam(params, "label-boxes", view.tools.label_boxes);
  setBoolParam(params, "inspect", view.tools.inspect);
  setBoolParam(params, "tile-borders", view.tools.tile_borders);
  setBoolParam(params, "tile-colors", view.tools.tile_colors);

  if (view.lod.preset !== null && view.lod.preset !== "default") {
    params.set("lod", view.lod.preset);
    params.delete("zoom-tolerance");
  } else if (
    view.lod.preset === null &&
    view.lod.zoomTolerance !== null &&
    Math.abs(view.lod.zoomTolerance - DEFAULT_ZOOM_TOLERANCE) >= 0.01
  ) {
    params.delete("lod");
    params.set("zoom-tolerance", roundStr(view.lod.zoomTolerance, 2));
  } else {
    params.delete("lod");
    params.delete("zoom-tolerance");
  }

  if (Math.abs(view.lod.zoomShift) >= 0.01) {
    params.set("zoom-shift", roundStr(view.lod.zoomShift, 2));
  } else {
    params.delete("zoom-shift");
  }

  if (Math.abs(view.roll) >= 0.05) {
    params.set("roll", roundStr(view.roll, 1));
  } else {
    params.delete("roll");
  }

  if (Math.abs(view.fov - DEFAULT_FOV) >= 0.05) {
    params.set("fov", roundStr(view.fov, 1));
  } else {
    params.delete("fov");
  }

  if (cameraHash !== undefined) {
    url.hash = cameraHash;
  }

  return url;
}

/**
 * Single owner of browser URL synchronization via `history.replaceState`.
 * Prevents races between query-parameter updates and debounced camera hash writes.
 */
export class UrlStateController {
  private view: UrlViewState;
  private readonly defaultStyleKey: string;
  private latestCamera: Camera;
  private hasCameraMoved = false;
  private writtenHash: string;
  private cameraTimer: ReturnType<typeof setTimeout> | null = null;

  constructor(
    initialView: UrlViewState,
    defaultStyleKey: string,
    initialCamera: Camera,
    initialHash: string,
  ) {
    this.view = {
      ...initialView,
      tools: { ...initialView.tools },
      lod: { ...initialView.lod },
    };
    this.defaultStyleKey = defaultStyleKey;
    this.latestCamera = initialCamera;
    this.writtenHash = initialHash;
  }

  /** Updates one or more managed URL fields and writes immediately. */
  patch(update: Partial<UrlViewState>) {
    this.view = {
      ...this.view,
      ...update,
      tools: update.tools ? { ...update.tools } : this.view.tools,
      lod: update.lod ? { ...update.lod } : this.view.lod,
    };
    this.flush();
  }

  /**
   * Records a live camera update and schedules a debounced URL sync for both
   * the `#zoom/lat/lon[/bearing/pitch]` hash and `?roll=`/`?fov=` query params.
   */
  onCameraChange(full: CameraFull) {
    this.latestCamera = [full[0], full[1], full[2], full[3], full[4]];
    this.hasCameraMoved = true;
    this.view.roll = full[5];
    this.view.fov = full[6];
    this.cameraTimer ??= setTimeout(() => {
      this.cameraTimer = null;
      this.flush();
    }, 300);
  }

  private buildUrl(hash: string): URL {
    return applyViewStateToUrl(
      new URL(location.href),
      this.view,
      this.defaultStyleKey,
      hash,
    );
  }

  /** Flushes any pending camera hash and current query state immediately. */
  flush() {
    if (this.cameraTimer !== null) {
      clearTimeout(this.cameraTimer);
      this.cameraTimer = null;
    }
    const nextHash = this.hasCameraMoved
      ? hashFromCamera(this.latestCamera)
      : this.writtenHash;
    this.writtenHash = nextHash;
    const url = this.buildUrl(nextHash);
    if (url.href !== location.href) {
      history.replaceState(history.state, "", url);
    }
  }

  /** Whether `hash` matches the hash this controller last wrote. */
  isOwnHash(hash: string): boolean {
    return hash === this.writtenHash;
  }

  /** Records an external hashchange so subsequent flushes keep it. */
  acceptExternalHash(hash: string, camera: Camera) {
    this.writtenHash = hash;
    this.latestCamera = camera;
    this.hasCameraMoved = true;
  }

  /** Builds a full URL for hard reloads (e.g. backend switch or drape cap). */
  buildReloadUrl(mutate?: (url: URL) => void): URL {
    const url = this.buildUrl(hashFromCamera(this.latestCamera));
    mutate?.(url);
    return url;
  }
}
