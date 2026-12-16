// The styles the page offers, from the shared catalog (examples/styles.json):
// vector tiles across several schemas (OpenMapTiles, Protomaps, Shortbread,
// and Mapeak), raster-dem hillshade, raster tiles (satellite imagery and
// OpenStreetMap Carto), Mapterhorn's terrain under the satellite imagery, and
// NASA GIBS's imagery of the Arctic in EPSG:3413, a projection that the map
// registers (src/lib.rs). `dark` turns the page's controls dark.
//
// The satellite styles inline VersaTiles' satellite style to mark its tileset
// `sparse`: it leaves out high-zoom tiles where it has no imagery, and a
// lower zoom's tiles stand in for them. Mapterhorn's terrain source is
// `sparse` for the same reason: it has tiles past zoom 12 only where it has
// finer elevation data.

import type {
  HillshadeLayerSpecification,
  RasterDEMSourceSpecification,
  SkySpecification,
} from "maplibre-gl";

import catalog from "../../styles.json";
import type { StyleSource } from "./protocol.ts";
import {
  type SavedStyle,
  fallbackStyleName,
  findSavedStyle,
  normalizeStyleUrl,
} from "./saved-styles.ts";

/**
 * 3D terrain that the map adds to a style that has none once it loads
 * (WebMap::set_style_url), as does GL JS's map in the comparison
 * (compare.ts): the `raster-dem` source, the style's `terrain` on it at
 * `exaggeration`, with `hillshade`, a hillshade of it with that paint
 * under the layer `before` if the style has it, else on top, and with `sky`,
 * that sky if the style has none.
 */
export interface Terrain {
  source: RasterDEMSourceSpecification;
  exaggeration: number;
  hillshade?: {
    paint?: HillshadeLayerSpecification["paint"];
    before?: string;
  };
  sky?: SkySpecification;
}

/**
 * Where the camera goes when the page opens a style or the picker picks it:
 * `center`, a longitude and a latitude as in a style, and `zoom`. The
 * bearing and pitch stay as they are.
 */
export interface StyleCamera {
  center: [number, number];
  zoom: number;
}

/**
 * A style the page can show; `key` is null for one from a URL. Without a
 * `camera`, the camera stays where it is.
 */
export interface Style {
  key: string | null;
  name: string;
  provider: string;
  source: StyleSource;
  dark?: boolean;
  terrain?: Terrain;
  camera?: StyleCamera;
}

interface CatalogEntry {
  key: string;
  name: string;
  provider: string;
  url?: string;
  json?: object;
  dark?: boolean;
  terrain?: Terrain;
  camera?: StyleCamera;
}

export const STYLES: Style[] = (catalog.styles as CatalogEntry[]).map(
  (entry) => ({
    key: entry.key,
    name: entry.name,
    provider: entry.provider,
    source:
      entry.url !== undefined
        ? { url: entry.url }
        : { json: JSON.stringify(entry.json) },
    dark: entry.dark,
    terrain: entry.terrain,
    camera: entry.camera,
  }),
);

export const DEFAULT_STYLE: Style =
  STYLES.find((style) => style.key === catalog.default) ?? STYLES[0]!;

export const DEFAULT_STYLE_KEY: string = DEFAULT_STYLE.key ?? catalog.default;

/** Stable identifier for a catalog or custom style. */
export function styleId(style: Style): string {
  if (style.key !== null) return style.key;
  if ("url" in style.source) return style.source.url;
  return style.name;
}

/** Value to store in `?style=`, or `null` for inline JSON styles without a key. */
export function styleUrlParam(style: Style): string | null {
  if (style.key !== null) return style.key;
  if ("url" in style.source) return style.source.url;
  return null;
}

/** Builds a `Style` object for a user-saved custom style URL. */
export function styleFromSaved(saved: SavedStyle): Style {
  let host = "";
  try {
    host = new URL(saved.url).host;
  } catch {
    host = "Custom";
  }
  return {
    key: null,
    name: saved.name,
    provider: host,
    source: { url: saved.url },
    dark: saved.dark,
  };
}

/**
 * Whether two styles show the same: the same style document, and the same
 * terrain. A catalog entry can share another's URL and add terrain to it,
 * so styles with keys compare by them.
 */
export function sameStyle(a: Style, b: Style): boolean {
  if (a.key !== null && b.key !== null) return a.key === b.key;
  if ("url" in a.source && "url" in b.source)
    return a.source.url === b.source.url;
  if ("json" in a.source && "json" in b.source)
    return a.source.json === b.source.json;
  return false;
}

/**
 * Resolves a user-entered URL or catalog key from the style picker form.
 * Requires an explicit `http(s)://` scheme or path prefix (`/`, `./`, `../`)
 * so typos aren't silently resolved as relative URLs.
 */
export function customStyleFor(
  input: string,
  savedStyles: readonly SavedStyle[] = [],
  baseHref?: string,
): Style | null {
  const trimmed = input.trim();
  if (!trimmed) return null;
  const knownByKey = STYLES.find((style) => style.key === trimmed);
  if (knownByKey) return knownByKey;
  if (!/^(https?:\/\/|\/|\.\.?\/)/i.test(trimmed)) return null;
  return resolveStyleUrl(trimmed, savedStyles, baseHref);
}

function resolveStyleUrl(
  input: string,
  savedStyles: readonly SavedStyle[],
  baseHref?: string,
): Style | null {
  const normalized = normalizeStyleUrl(input, baseHref);
  if (!normalized) return null;

  const knownByUrl = STYLES.find(
    (style) => "url" in style.source && style.source.url === normalized,
  );
  if (knownByUrl) return knownByUrl;

  const saved = findSavedStyle(savedStyles, normalized);
  if (saved) return styleFromSaved(saved);

  return {
    key: null,
    name: fallbackStyleName(normalized),
    provider: new URL(normalized).host,
    source: { url: normalized },
    dark: false,
  };
}

// The style for `?style=`: a key of STYLES, a saved custom URL, or any valid
// http(s) style URL (including relative paths resolved against the page URL),
// falling back to DEFAULT_STYLE when omitted or invalid.
export function styleFor(
  param: string | null,
  savedStyles: readonly SavedStyle[] = [],
): Style {
  if (param === null) return DEFAULT_STYLE;
  const trimmed = param.trim();
  if (!trimmed) return DEFAULT_STYLE;
  const knownByKey = STYLES.find((style) => style.key === trimmed);
  if (knownByKey) return knownByKey;
  const baseHref = typeof location !== "undefined" ? location.href : undefined;
  return resolveStyleUrl(trimmed, savedStyles, baseHref) ?? DEFAULT_STYLE;
}
