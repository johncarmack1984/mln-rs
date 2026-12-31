import assert from "node:assert/strict";
import { test } from "node:test";

import {
  buildSizeTree,
  canonicalGenericFamily,
  findNodeTrail,
  formatBytes,
  formatDelta,
  parseWasmSnapshot,
  searchTree,
  symbolPathSegments,
} from "./size/tree.ts";

const SAMPLE = {
  format: 1,
  kind: "wasm",
  name: "sample_bg.wasm",
  total: 1000,
  brotli: 300,
  sections: {
    code: 700,
    data: 250,
    other: 50,
  },
  crates: {
    mln_engine: 500,
    mln_style: 200,
    "(data segments)": 250,
    "(other sections)": 50,
  },
  items: {
    "mln_engine::render::draw::<u8>": { bytes: 300, crate: "mln_engine" },
    "mln_engine::render::draw::<u16>": { bytes: 200, crate: "mln_engine" },
    "<mln_style::Color as core::clone::Clone>::clone": {
      bytes: 200,
      crate: "mln_style",
    },
    "(data segments)": { bytes: 250, crate: null },
    "(other sections)": { bytes: 50, crate: null },
  },
};

test("symbolPathSegments drops generics and follows self type", () => {
  assert.deepEqual(
    symbolPathSegments(
      "<mln_engine::layers::Fill<T> as mln_engine::Layer>::update::<U>",
      "mln_engine",
    ),
    ["mln_engine", "layers", "Fill", "update"],
  );
  assert.deepEqual(
    symbolPathSegments("core::ptr::drop_glue::<mln_map::Map>", "mln_map"),
    ["mln_map", "core", "ptr", "drop_glue"],
  );
  assert.deepEqual(symbolPathSegments("(data segments)", null), [
    "(data segments)",
  ]);
});

test("canonicalGenericFamily collapses generic arguments while keeping impl shape", () => {
  assert.equal(
    canonicalGenericFamily(
      "<hashbrown::raw::RawTable<u8>>::reserve_rehash::<A>",
    ),
    "<hashbrown::raw::RawTable>::reserve_rehash::",
  );
});

test("buildSizeTree groups instances and preserves non-crate sections in hierarchy mode", () => {
  const snap = parseWasmSnapshot(SAMPLE);
  assert.ok(snap);
  const tree = buildSizeTree(snap, null, "hierarchy");
  assert.equal(tree.size, 1000);
  const dataNode = tree.children?.find((c) => c.name === "(data segments)");
  assert.ok(dataNode);
  assert.equal(dataNode.size, 250);
  assert.equal(dataNode.children, undefined);

  const trail = findNodeTrail(tree, "mln_engine/render/draw");
  assert.deepEqual(
    trail.map((n) => n.name),
    ["sample_bg.wasm", "mln_engine", "render", "draw"],
  );
  assert.equal(trail.at(-1)?.children?.length, 2);
});

test("buildSizeTree separates monomorphized families in generics mode", () => {
  const snap = parseWasmSnapshot(SAMPLE);
  assert.ok(snap);
  const tree = buildSizeTree(snap, null, "generics");
  const mono = tree.children?.find((c) => c.name.startsWith("Monomorphized"));
  assert.ok(mono);
  assert.equal(mono.size, 500);
  assert.equal(mono.children?.[0]?.name, "mln_engine::render::draw::");
  assert.equal(mono.children?.[0]?.children?.length, 2);
});

test("searchTree finds nested symbols and formats bytes/deltas", () => {
  const snap = parseWasmSnapshot(SAMPLE);
  assert.ok(snap);
  const tree = buildSizeTree(snap, null, "hierarchy");
  const hits = searchTree(tree, "clone");
  assert.equal(hits.length, 1);
  assert.equal(hits[0]?.node.size, 200);
  assert.equal(formatBytes(512), "512 B");
  assert.equal(formatBytes(2048), "2.0 KiB");
  assert.equal(formatDelta(100, 150), "+50 B (+50.0%)");
  assert.equal(formatDelta(100, 100), "0 B");
});

test("buildSizeTree preserves removed baseline-only nodes without misattributing sibling deltas", () => {
  const base = parseWasmSnapshot(SAMPLE);
  const current = parseWasmSnapshot({
    ...SAMPLE,
    total: 600,
    crates: {
      mln_engine: 300,
      "(data segments)": 250,
      "(other sections)": 50,
    },
    items: {
      "mln_engine::render::draw::<u8>": { bytes: 300, crate: "mln_engine" },
      "(data segments)": { bytes: 250, crate: null },
      "(other sections)": { bytes: 50, crate: null },
    },
  });
  assert.ok(base && current);
  const tree = buildSizeTree(current, base, "hierarchy");

  // Removed crate survives with size 0 and baseSize 200 and is searchable.
  const removedCrate = tree.children?.find((c) => c.name === "mln_style");
  assert.ok(removedCrate);
  assert.equal(removedCrate.size, 0);
  assert.equal(removedCrate.baseSize, 200);
  assert.equal(searchTree(tree, "clone").length, 1);

  // Removed generic instantiation stays separate from surviving sibling.
  const drawGroup = findNodeTrail(tree, "mln_engine/render/draw").at(-1);
  assert.ok(drawGroup?.children);
  assert.equal(drawGroup.children.length, 2);
  const u8 = drawGroup.children.find((c) => c.fullName?.endsWith("<u8>"));
  const u16 = drawGroup.children.find((c) => c.fullName?.endsWith("<u16>"));
  assert.equal(u8?.size, 300);
  assert.equal(u8?.baseSize, 300);
  assert.equal(u16?.size, 0);
  assert.equal(u16?.baseSize, 200);
});
