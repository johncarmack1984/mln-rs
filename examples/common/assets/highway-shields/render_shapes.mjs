#!/usr/bin/env node
// Renders every unique `shapeBlank` config in Americana's `shields.json` into
// SVG using `@americana/maplibre-shield-generator` directly, recording Canvas2D
// vector calls instead of rasterizing pixels.
//
// Usage: node render_shapes.mjs <shields.json> <out-shapes.json>

import fs from "node:fs";

import {
  InMemorySpriteRepository,
  ShieldRenderer,
} from "@americana/maplibre-shield-generator";

function makeSvgContext(w, h) {
  let cmds = [];
  let cur = [0, 0];
  let start = [0, 0];
  let ty = 0;
  const elems = [];

  const ctx = {
    canvas: { width: w, height: h },
    fillStyle: "#000",
    strokeStyle: "#000",
    lineWidth: 1,
    font: "",
    textAlign: "center",
    textBaseline: "top",
    shadowColor: null,
    shadowBlur: 0,
    save() {},
    restore() {
      ty = 0;
    },
    translate(_x, y) {
      ty += y;
    },
    measureText(text) {
      return { width: text.length * 6.8 };
    },
    fillText() {},
    strokeText() {},
    beginPath() {
      cmds = [];
    },
    moveTo(x, y) {
      cmds.push(`M ${x} ${y + ty}`);
      cur = [x, y + ty];
      start = [x, y + ty];
    },
    lineTo(x, y) {
      cmds.push(`L ${x} ${y + ty}`);
      cur = [x, y + ty];
    },
    bezierCurveTo(x1, y1, x2, y2, x, y) {
      cmds.push(`C ${x1} ${y1 + ty} ${x2} ${y2 + ty} ${x} ${y + ty}`);
      cur = [x, y + ty];
    },
    arcTo(x1, y1, x2, y2, r) {
      y1 += ty;
      y2 += ty;
      const [x0, y0] = cur;
      const ux = x0 - x1,
        uy = y0 - y1,
        vx = x2 - x1,
        vy = y2 - y1;
      const lu = Math.hypot(ux, uy),
        lv = Math.hypot(vx, vy);
      if (r <= 1e-6 || lu < 1e-7 || lv < 1e-7) return this.lineTo(x1, y1 - ty);
      const ax = ux / lu,
        ay = uy / lu,
        bx = vx / lv,
        by = vy / lv;
      const cross = ax * by - ay * bx;
      if (Math.abs(cross) < 1e-7) return this.lineTo(x1, y1 - ty);
      const dist =
        r /
        Math.tan(Math.acos(Math.max(-1, Math.min(1, ax * bx + ay * by))) / 2);
      const t1x = x1 + dist * ax,
        t1y = y1 + dist * ay;
      const t2x = x1 + dist * bx,
        t2y = y1 + dist * by;
      cmds.push(
        `L ${t1x} ${t1y} A ${r} ${r} 0 0 ${cross < 0 ? 1 : 0} ${t2x} ${t2y}`,
      );
      cur = [t2x, t2y];
    },
    arc(x, y, r) {
      elems.push({ tag: "circle", cx: x, cy: y + ty, r });
      cmds = [];
    },
    ellipse(x, y, rx, ry) {
      elems.push({ tag: "ellipse", cx: x, cy: y + ty, rx, ry });
      cmds = [];
    },
    rect(x, y, rw, rh) {
      elems.push({ tag: "rect", x, y: y + ty, width: rw, height: rh });
      cmds = [];
    },
    closePath() {
      cmds.push("Z");
      cur = start;
    },
    fill() {
      if (cmds.length)
        elems.push({ tag: "path", d: cmds.join(" "), fill: ctx.fillStyle });
      else if (elems.length) elems[elems.length - 1].fill = ctx.fillStyle;
    },
    stroke() {
      const s = { stroke: ctx.strokeStyle, sw: ctx.lineWidth };
      if (cmds.length)
        elems.push({ tag: "path", d: cmds.join(" "), fill: "none", ...s });
      else if (elems.length) Object.assign(elems[elems.length - 1], s);
    },
    toSvg() {
      const body = elems
        .map((e) => {
          const stroke = e.stroke
            ? ` stroke="${e.stroke}" stroke-width="${e.sw}" stroke-linejoin="round"`
            : ' stroke="none"';
          const fill = `fill="${e.fill ?? "none"}"`;
          if (e.tag === "path") return `<path d="${e.d}" ${fill}${stroke}/>`;
          if (e.tag === "circle")
            return `<circle cx="${e.cx}" cy="${e.cy}" r="${e.r}" ${fill}${stroke}/>`;
          if (e.tag === "ellipse")
            return `<ellipse cx="${e.cx}" cy="${e.cy}" rx="${e.rx}" ry="${e.ry}" ${fill}${stroke}/>`;
          return `<rect x="${e.x}" y="${e.y}" width="${e.width}" height="${e.height}" ${fill}${stroke}/>`;
        })
        .join("");
      return `<svg xmlns="http://www.w3.org/2000/svg" width="${w}" height="${h}" viewBox="0 0 ${w} ${h}">${body}</svg>`;
    },
  };
  return ctx;
}

const [shieldsPath, outPath] = process.argv.slice(2);
const data = JSON.parse(fs.readFileSync(shieldsPath, "utf8"));
const shapes = new Map();

function canonical(v) {
  if (Array.isArray(v)) return v.map(canonical);
  if (v && typeof v === "object") {
    return Object.fromEntries(
      Object.keys(v)
        .sort()
        .map((k) => [k, canonical(v[k])]),
    );
  }
  return v;
}

function collect(spec) {
  if (!spec || typeof spec !== "object") return;
  if (spec.shapeBlank) {
    const key = JSON.stringify(canonical(spec.shapeBlank));
    if (!shapes.has(key)) shapes.set(key, spec.shapeBlank);
  }
  if (spec.noref) collect(spec.noref);
  for (const field of ["overrideByRef", "overrideByName"]) {
    if (spec[field]) Object.values(spec[field]).forEach(collect);
  }
}
Object.values(data.networks).forEach(collect);

// Suppress `@americana/maplibre-shield-generator`'s noisy per-instance log line.
const origLog = console.log;
console.log = () => {};

const out = {};
for (const [key, shapeBlank] of shapes) {
  const fixed =
    shapeBlank.params?.rectWidth != null ||
    shapeBlank.drawFunc === "paBelt" ||
    shapeBlank.drawFunc === "branson";
  const buckets = fixed
    ? [[2, "88"]]
    : [
        [2, "88"],
        [3, "888"],
        [4, "8888"],
      ];
  const r = new ShieldRenderer(
    { options: data.options, networks: { _s: { shapeBlank } } },
    { parse: () => ({}), format: () => "" },
  )
    .graphicsFactory({
      createGraphics: ({ width, height }) => makeSvgContext(width, height),
      pixelRatio: () => 1,
    })
    .renderOnRepository(new InMemorySpriteRepository());

  for (const [wb, sampleRef] of buckets) {
    const ctx = r.getGraphicForRoute("_s", sampleRef, "");
    out[`${wb}:${key}`] = {
      svg: ctx.toSvg(),
      width: ctx.canvas.width,
      height: ctx.canvas.height,
    };
  }
}

console.log = origLog;
fs.writeFileSync(outPath, JSON.stringify(out));
console.log(
  `Rendered ${Object.keys(out).length} geometric shape variants from ${shapes.size} shapeBlank specs.`,
);
