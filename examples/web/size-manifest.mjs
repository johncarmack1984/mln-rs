// Writes `manifest.json` inside a directory of `binary-size --emit-json`
// WebAssembly snapshots so `size.html` can list and load them in a stable order.
import { readdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";

const ORDER = [
  "maplibre_native_c_bg.json",
  "maplibre_native_c_gl_bg.json",
  "mln_web_shaper_bg.json",
];

const LABELS = {
  "maplibre_native_c_bg.json": "maplibre_native_c (WebGPU)",
  "maplibre_native_c_gl_bg.json": "maplibre_native_c (WebGL 2)",
  "mln_web_shaper_bg.json": "mln_web_shaper",
};

const dir = process.argv[2];
if (!dir) {
  console.error("usage: node size-manifest.mjs <dir>");
  process.exit(1);
}

const files = readdirSync(dir)
  .filter((f) => f.endsWith(".json") && f !== "manifest.json")
  .sort((a, b) => {
    const ia = ORDER.indexOf(a);
    const ib = ORDER.indexOf(b);
    if (ia !== -1 && ib !== -1) return ia - ib;
    if (ia !== -1) return -1;
    if (ib !== -1) return 1;
    return a.localeCompare(b);
  });

const modules = [];
for (const file of files) {
  const data = JSON.parse(readFileSync(join(dir, file), "utf8"));
  if (data?.format !== 1 || data?.kind !== "wasm") continue;
  const id = file.replace(/\.json$/, "");
  modules.push({
    id,
    label: LABELS[file] ?? String(data.name || id).replace(/_bg\.wasm$/, ""),
    file,
    total: typeof data.total === "number" ? data.total : undefined,
    brotli: typeof data.brotli === "number" ? data.brotli : undefined,
  });
}

writeFileSync(
  join(dir, "manifest.json"),
  `${JSON.stringify({ modules }, null, 2)}\n`,
);
