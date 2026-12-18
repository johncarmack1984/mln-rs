// The comparison with MapLibre GL JS: a GL JS map of the same style over the
// page's canvas, clipped to the right of a divider, so that each side shows
// one map and takes the input on its own side. GL JS's map has the terrain
// and the projection that the page's map adds to the style. The page imports
// this module the first time a comparison opens, so GL JS loads only then.
//
// GL JS's side never shows the page's map: it has a backdrop of its own, and
// when GL JS rejects the style or can't fetch it, a notice there says so.
//
// The map that last took input leads, and the other jumps to its camera. A
// follower's camera changes don't move the leader, so the maps don't echo
// each other's moves. When the lead changes hands, the new follower only
// stops its own motion: the new leader keeps the camera it has.
//
// GL JS's map lives in a box of its own inside the clipped layer: GL JS's
// stylesheet makes its container `position: relative`, which would undo the
// layer's fixed inset and leave the map no height.

import {
  Map as GlMap,
  getVersion,
  type LayerSpecification,
  type ProjectionSpecification,
  setWorkerUrl,
  type StyleSpecification,
} from "maplibre-gl";

import "maplibre-gl/dist/maplibre-gl.css";
import workerUrl from "maplibre-gl/dist/maplibre-gl-worker.mjs?url";

import type { Camera, ProjectionType, StyleSource } from "./protocol.ts";
import type { Style, Terrain } from "./styles.ts";

// The bundle moves GL JS away from its worker, so the page says where it is.
setWorkerUrl(workerUrl);

export interface Comparison {
  /** Moves GL JS's map to the page's map's camera, if the page's map leads. */
  cameraChanged(camera: Camera): void;
  /** Makes the page's map lead without input on its canvas: its zoom buttons and compass. */
  lead(): void;
  setStyle(style: Style): void;
  /** Draws with `projection`, or for null with the style's own. */
  setProjection(projection: ProjectionType | null): void;
  /** Removes GL JS's map and the divider. */
  remove(): void;
}

/**
 * `style` with `terrain` added as the page's map adds it (styles.ts's
 * `Terrain`, WebMap's `add_terrain`), drawn with `projection` unless that is
 * undefined.
 */
function withTerrain(
  style: StyleSpecification,
  terrain: Terrain | undefined,
  projection: ProjectionSpecification | undefined,
): StyleSpecification {
  const next = { ...style };
  if (projection) next.projection = projection;
  if (!terrain || "terrain" in style.sources) return next;
  next.sources = { ...style.sources, terrain: terrain.source };
  if (terrain.hillshade) {
    const { paint, before } = terrain.hillshade;
    const hillshade: LayerSpecification = {
      id: "terrain-hillshade",
      type: "hillshade",
      source: "terrain",
      paint,
    };
    const at = style.layers.findIndex((layer) => layer.id === before);
    next.layers = style.layers.toSpliced(
      at < 0 ? style.layers.length : at,
      0,
      hillshade,
    );
  }
  next.terrain = { source: "terrain", exaggeration: terrain.exaggeration };
  next.sky ??= terrain.sky;
  return next;
}

/**
 * `style` without mln-rs's `sparse` tileset property, which GL JS's validator
 * rejects; GL JS draws such a source as it would without it.
 */
function withoutSparse(style: StyleSpecification): StyleSpecification {
  if (!Object.values(style.sources).some((source) => "sparse" in source))
    return style;
  const sources = Object.fromEntries(
    Object.entries(style.sources).map(([id, source]) => {
      if (!("sparse" in source)) return [id, source];
      const { sparse: _, ...rest } = source as typeof source & {
        sparse: unknown;
      };
      return [id, rest];
    }),
  ) as StyleSpecification["sources"];
  return { ...style, sources };
}

// Where the divider sits, as a fraction of the page's width. It stays when the
// comparison closes, for the next time it opens.
let split = 0.5;

function glStyle(source: StyleSource): string | StyleSpecification {
  return "url" in source
    ? source.url
    : (JSON.parse(source.json) as StyleSpecification);
}

/**
 * Opens a comparison over `canvas` (the page's map) with `style` drawn with
 * `projection` (null: the style's own), at `camera`. `follow(camera)` moves
 * the page's map to GL JS's camera while GL JS leads; `stop()` stops the
 * page's map's own motion when GL JS takes the lead.
 */
export function compare(
  canvas: HTMLCanvasElement,
  {
    style,
    projection,
    camera,
    follow,
    stop,
  }: {
    style: Style;
    projection: ProjectionType | null;
    camera: Camera;
    follow: (camera: Camera) => void;
    stop: () => void;
  },
): Comparison {
  const layer = document.createElement("div");
  layer.className = "gl-layer";
  const container = document.createElement("div");
  container.className = "gl-map";
  layer.append(container);
  const divider = document.createElement("div");
  divider.className = "divider";
  divider.tabIndex = 0;
  divider.role = "slider";
  divider.ariaLabel = "Divider between the maps";
  divider.ariaValueMin = "0";
  divider.ariaValueMax = "100";
  const labels = [
    label("compare-label mln", "mln-rs"),
    label("compare-label gl", `GL JS ${getVersion()}`),
  ];
  canvas.after(layer, divider, ...labels);

  const notice = document.createElement("div");
  notice.className = "gl-failure";
  notice.hidden = true;
  layer.append(notice);

  // Whether GL JS draws the page's style: "empty" before the map has one,
  // "loading" until GL JS accepts it, "failed" once it rejects the style or
  // can't fetch it.
  let state: "empty" | "loading" | "drawing" | "failed" = "empty";
  // The errors GL JS reports while it checks a style, or null outside a check.
  let checking: string[] | null = null;
  const fail = (errors: string[]) => {
    state = "failed";
    notice.replaceChildren(
      label("gl-failure-title", "GL JS can't draw this style"),
      ...errors.map((error) => label("gl-failure-error", error)),
    );
    notice.hidden = false;
  };
  // GL JS checks a style right after `transformStyle` gives it one, in the
  // same task, and loads or diffs it in that task if it passes, so a
  // microtask after the transform sees the check's verdict.
  const transformStyle = (
    _: StyleSpecification | undefined,
    next: StyleSpecification,
  ) => {
    checking = [];
    queueMicrotask(() => {
      const errors = checking ?? [];
      checking = null;
      if (errors.length > 0) {
        fail(errors);
      } else {
        state = "drawing";
        notice.hidden = true;
      }
    });
    return withoutSparse(
      withTerrain(
        next,
        style.terrain,
        projection === null ? undefined : { type: projection },
      ),
    );
  };

  let leader: "mln" | "gl" = "mln";
  const createMap = ([lat, lon, zoom, bearing, pitch]: Camera) => {
    const map = new GlMap({
      container,
      center: [lon, lat],
      zoom,
      bearing,
      pitch,
      // The page's map's (map.rs's MAX_PITCH).
      maxPitch: 85,
      // The page shows the style's attribution for both maps.
      attributionControl: false,
    });
    map.on("error", (event) => {
      const { error } = event;
      console.warn("MapLibre GL JS:", error);
      if (checking) {
        checking.push(error.message);
      } else if (
        state === "loading" &&
        !("tile" in event || "sourceId" in event)
      ) {
        // The style's own request failed: GL JS never got to check it.
        fail([error.message]);
      }
    });
    map.on("move", () => {
      if (leader === "gl") follow(glCamera());
    });
    return map;
  };
  let map = createMap(camera);
  const glCamera = (): Camera => {
    const center = map.getCenter();
    return [
      center.lat,
      center.lng,
      map.getZoom(),
      map.getBearing(),
      map.getPitch(),
    ];
  };
  // The style and projection of the page's map, which a change of either
  // loads again: GL JS diffs the new style against the one it draws. A map
  // that never drew a style would wait for that style to load before taking
  // the next one, so a new map takes it instead.
  const show = () => {
    if (state === "loading" || state === "failed") {
      const at = glCamera();
      map.remove();
      map = createMap(at);
    }
    state = "loading";
    notice.hidden = true;
    map.setStyle(glStyle(style.source), { transformStyle });
  };
  show();

  const listening = new AbortController();
  const { signal } = listening;
  const lead = (next: "mln" | "gl") => {
    if (next === leader) return;
    leader = next;
    if (next === "mln") map.stop();
    else stop();
  };
  // Input on a map makes it lead and stops the other's motion, such as the
  // momentum after a drag. The capture phase sees the input before either
  // map's own handlers do.
  for (const type of ["pointerdown", "wheel", "keydown"] as const) {
    canvas.addEventListener(type, () => lead("mln"), {
      capture: true,
      passive: true,
      signal,
    });
    layer.addEventListener(type, () => lead("gl"), {
      capture: true,
      passive: true,
      signal,
    });
  }
  // A press keeps its pointer on GL JS's map, so a drag that crosses the
  // divider or ends over the controls is still GL JS's.
  layer.addEventListener(
    "pointerdown",
    (e) => {
      if (
        e.target instanceof Element &&
        !e.target.hasPointerCapture(e.pointerId)
      ) {
        e.target.setPointerCapture(e.pointerId);
      }
    },
    { capture: true, signal },
  );
  addDividerHandlers(divider, signal);

  return {
    cameraChanged([lat, lon, zoom, bearing, pitch]) {
      if (leader === "mln")
        map.jumpTo({ center: [lon, lat], zoom, bearing, pitch });
    },
    lead() {
      lead("mln");
    },
    setStyle(next) {
      style = next;
      show();
    },
    setProjection(next) {
      projection = next;
      show();
    },
    remove() {
      listening.abort();
      map.remove();
      for (const element of [layer, divider, ...labels]) element.remove();
    },
  };
}

function setSplit(divider: HTMLElement, fraction: number) {
  split = Math.min(1, Math.max(0, fraction));
  document.documentElement.style.setProperty("--split", `${split * 100}%`);
  divider.ariaValueNow = String(Math.round(split * 100));
}

// A drag or the arrow keys move the divider.
function addDividerHandlers(divider: HTMLElement, signal: AbortSignal) {
  setSplit(divider, split);
  divider.addEventListener(
    "pointerdown",
    (e) => divider.setPointerCapture(e.pointerId),
    { signal },
  );
  divider.addEventListener(
    "pointermove",
    (e) => {
      if (divider.hasPointerCapture(e.pointerId))
        setSplit(divider, e.clientX / innerWidth);
    },
    { signal },
  );
  divider.addEventListener(
    "keydown",
    (e) => {
      const step = e.shiftKey ? 0.1 : 0.02;
      const steps: Record<string, number> = {
        ArrowLeft: split - step,
        ArrowRight: split + step,
        Home: 0,
        End: 1,
      };
      const next = steps[e.key];
      if (next === undefined) return;
      e.preventDefault();
      setSplit(divider, next);
    },
    { signal },
  );
}

function label(className: string, text: string): HTMLElement {
  const element = document.createElement("div");
  element.className = className;
  element.textContent = text;
  return element;
}
