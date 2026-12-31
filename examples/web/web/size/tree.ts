import type {
  GroupingMode,
  SearchHit,
  SizeNode,
  WasmSnapshot,
} from "./types.ts";

/** Validates an untrusted JSON object as a `binary-size --emit-json` Wasm snapshot. */
export function parseWasmSnapshot(raw: unknown): WasmSnapshot | null {
  if (typeof raw !== "object" || raw === null) return null;
  const obj = raw as Record<string, unknown>;
  if (
    obj.format !== 1 ||
    obj.kind !== "wasm" ||
    typeof obj.name !== "string" ||
    typeof obj.total !== "number" ||
    typeof obj.brotli !== "number" ||
    typeof obj.items !== "object" ||
    obj.items === null
  ) {
    return null;
  }
  const rawItems = obj.items as Record<string, unknown>;
  const items: WasmSnapshot["items"] = {};
  for (const [key, value] of Object.entries(rawItems)) {
    if (typeof value !== "object" || value === null) continue;
    const item = value as Record<string, unknown>;
    if (
      typeof item.bytes === "number" &&
      (item.crate === null || typeof item.crate === "string")
    ) {
      items[key] = { bytes: item.bytes, crate: item.crate };
    }
  }
  const crates: Record<string, number> = {};
  if (typeof obj.crates === "object" && obj.crates !== null) {
    for (const [k, v] of Object.entries(
      obj.crates as Record<string, unknown>,
    )) {
      if (typeof v === "number") crates[k] = v;
    }
  }
  let sections: WasmSnapshot["sections"];
  if (typeof obj.sections === "object" && obj.sections !== null) {
    const s = obj.sections as Record<string, unknown>;
    if (
      typeof s.code === "number" &&
      typeof s.data === "number" &&
      typeof s.other === "number"
    ) {
      sections = {
        code: s.code,
        data: s.data,
        other: s.other,
      };
    }
  }
  return {
    format: 1,
    kind: "wasm",
    name: obj.name,
    total: obj.total,
    brotli: obj.brotli,
    sections,
    crates,
    items,
  };
}

/** Index of the `>` closing an already opened `<`, ignoring `->`. */
function findClosingAngle(text: string): number {
  let depth = 0;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (ch === "<") {
      depth += 1;
    } else if (ch === ">" && (i === 0 || text[i - 1] !== "-")) {
      if (depth === 0) return i;
      depth -= 1;
    }
  }
  return -1;
}

/** Index of `needle` at bracket depth 0. */
function findTopLevel(text: string, needle: string): number {
  let depth = 0;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (ch === "<" || ch === "(" || ch === "[") {
      depth += 1;
    } else if (ch === ">" && (i === 0 || text[i - 1] !== "-")) {
      depth -= 1;
    } else if (ch === ")" || ch === "]") {
      depth -= 1;
    } else if (depth === 0 && text.startsWith(needle, i)) {
      return i;
    }
  }
  return -1;
}

/** Removes all balanced `<...>` generic argument lists, ignoring `->`. */
export function stripGenerics(text: string): string {
  let out = "";
  let depth = 0;
  let prev = "";
  for (let i = 0; i < text.length; i++) {
    const ch = text[i] ?? "";
    if (ch === "<") {
      depth += 1;
    } else if (ch === ">" && prev !== "-") {
      depth = Math.max(0, depth - 1);
    } else if (depth === 0) {
      out += ch;
    }
    prev = ch;
  }
  return out;
}

/** Canonical generic family signature: preserves `<Type as Trait>::method` shape without type args. */
export function canonicalGenericFamily(name: string): string {
  if (name.startsWith("<")) {
    const inner = name.slice(1);
    const end = findClosingAngle(inner);
    if (end !== -1) {
      return `<${stripGenerics(inner.slice(0, end))}>${stripGenerics(inner.slice(end + 1))}`;
    }
  }
  return stripGenerics(name);
}

/** Splits a Rust symbol into crate -> module -> type -> fn path segments. */
export function symbolPathSegments(
  name: string,
  krate: string | null,
): string[] {
  if (krate === null) return [name];
  let path = "";
  let rest = name;
  if (name.startsWith("<")) {
    const inner = name.slice(1);
    const end = findClosingAngle(inner);
    if (end !== -1) {
      const qualified = inner.slice(0, end);
      const asAt = findTopLevel(qualified, " as ");
      const selfType = asAt === -1 ? qualified : qualified.slice(0, asAt);
      path += selfType
        .replace(/^&+/, "")
        .replace(/^mut /, "")
        .replace(/^dyn /, "");
      rest = inner.slice(end + 1);
    }
  }
  path += rest;
  const cleaned = stripGenerics(path);
  const segments: string[] = [];
  let depth = 0;
  let start = 0;
  for (let i = 0; i < cleaned.length; i++) {
    const ch = cleaned[i];
    if (ch === "(" || ch === "[" || ch === "{") {
      depth += 1;
    } else if (ch === ")" || ch === "]" || ch === "}") {
      depth -= 1;
    } else if (ch === ":" && depth === 0 && cleaned[i + 1] === ":") {
      const seg = cleaned.slice(start, i);
      if (seg.length > 0) segments.push(seg);
      start = i + 2;
      i += 1;
    }
  }
  const tail = cleaned.slice(start);
  if (tail.length > 0) segments.push(tail);
  if (segments[0] === krate) {
    segments.shift();
  }
  if (segments.length === 0) {
    segments.push(name);
  }
  return [krate, ...segments];
}

interface MutableNode {
  name: string;
  size: number;
  baseSize: number;
  itemCount: number;
  groups: Map<string, MutableNode>;
  leaves: Map<string, { size: number; baseSize: number }>;
}

function makeMutable(name: string): MutableNode {
  return {
    name,
    size: 0,
    baseSize: 0,
    itemCount: 0,
    groups: new Map(),
    leaves: new Map(),
  };
}

function insertPath(
  root: MutableNode,
  groups: string[],
  fullName: string,
  size: number,
  baseSize: number,
): void {
  let node = root;
  node.size += size;
  node.baseSize += baseSize;
  if (size > 0) node.itemCount += 1;
  for (const segment of groups) {
    let child = node.groups.get(segment);
    if (!child) {
      child = makeMutable(segment);
      node.groups.set(segment, child);
    }
    child.size += size;
    child.baseSize += baseSize;
    if (size > 0) child.itemCount += 1;
    node = child;
  }
  const prev = node.leaves.get(fullName);
  if (prev) {
    prev.size += size;
    prev.baseSize += baseSize;
  } else {
    node.leaves.set(fullName, { size, baseSize });
  }
}

/** Deterministic, perceptually balanced hue per top-level group name. */
export function hueForName(name: string): number {
  let hash = 7;
  for (let i = 0; i < name.length; i++) {
    hash = (hash * 31 + name.charCodeAt(i)) % 360;
  }
  return hash;
}

function finalizeNode(
  node: MutableNode,
  parentId: string,
  isRoot: boolean,
  inheritedHue: number,
  inheritedMuted: boolean,
): SizeNode {
  const id = isRoot ? "" : parentId ? `${parentId}/${node.name}` : node.name;
  const isTopGroup = !isRoot && parentId === "";
  const muted = isRoot
    ? true
    : isTopGroup
      ? node.name.startsWith("(")
      : inheritedMuted;
  const hue = isTopGroup ? hueForName(node.name) : inheritedHue;

  const liveGroups: SizeNode[] = [];
  for (const child of node.groups.values()) {
    if (child.size > 0 || child.baseSize > 0) {
      liveGroups.push(finalizeNode(child, id, false, hue, muted));
    }
  }
  const liveLeaves: [string, { size: number; baseSize: number }][] = [];
  for (const entry of node.leaves.entries()) {
    if (entry[1].size > 0 || entry[1].baseSize > 0) liveLeaves.push(entry);
  }

  // Collapse a group that holds only a single concrete symbol (live or removed).
  if (liveGroups.length === 0 && liveLeaves.length === 1) {
    const only = liveLeaves[0];
    if (only) {
      return {
        id,
        name: node.name,
        fullName: only[0] !== node.name ? only[0] : undefined,
        size: only[1].size,
        baseSize: only[1].baseSize,
        itemCount: 1,
        hue,
        muted,
      };
    }
  }

  const children: SizeNode[] = [...liveGroups];
  for (const [fullName, stats] of liveLeaves) {
    const cut = fullName.lastIndexOf(node.name);
    const shortName = cut >= 0 ? fullName.slice(cut) : fullName;
    children.push({
      id: `${id}/${fullName}`,
      name: shortName,
      fullName,
      size: stats.size,
      baseSize: stats.baseSize,
      itemCount: 1,
      hue,
      muted,
    });
  }
  children.sort(
    (a, b) =>
      b.size - a.size ||
      b.baseSize - a.baseSize ||
      a.name.localeCompare(b.name),
  );

  return {
    id,
    name: node.name,
    size: node.size,
    baseSize: node.baseSize,
    itemCount: Math.max(1, node.itemCount),
    hue,
    muted,
    children: children.length > 0 ? children : undefined,
  };
}

function addSnapshotItems(
  root: MutableNode,
  snapshot: WasmSnapshot,
  mode: GroupingMode,
  isBase: boolean,
  familyCounts: Map<string, number>,
): void {
  for (const [name, item] of Object.entries(snapshot.items)) {
    const size = isBase ? 0 : item.bytes;
    const baseSize = isBase ? item.bytes : 0;

    if (mode === "hierarchy") {
      const path = symbolPathSegments(name, item.crate);
      insertPath(root, path, name, size, baseSize);
    } else if (item.crate === null) {
      insertPath(root, [name], name, size, baseSize);
    } else {
      const family = canonicalGenericFamily(name);
      const count = familyCounts.get(family) ?? 1;
      if (count >= 2) {
        insertPath(
          root,
          ["Monomorphized generics (≥ 2×)", family],
          name,
          size,
          baseSize,
        );
      } else {
        insertPath(
          root,
          ["Unique functions (1×)", item.crate],
          name,
          size,
          baseSize,
        );
      }
    }
  }
}

/** Builds a hierarchical size tree from a snapshot and optional baseline. */
export function buildSizeTree(
  current: WasmSnapshot,
  base: WasmSnapshot | null,
  mode: GroupingMode,
): SizeNode {
  const familyCounts = new Map<string, number>();
  if (mode === "generics") {
    const seen = new Set<string>();
    for (const snap of base ? [current, base] : [current]) {
      for (const [name, item] of Object.entries(snap.items)) {
        if (item.crate === null || seen.has(name)) continue;
        seen.add(name);
        const fam = canonicalGenericFamily(name);
        familyCounts.set(fam, (familyCounts.get(fam) ?? 0) + 1);
      }
    }
  }

  const root = makeMutable(current.name);
  addSnapshotItems(root, current, mode, false, familyCounts);
  if (base) {
    addSnapshotItems(root, base, mode, true, familyCounts);
  }
  return finalizeNode(root, "", true, 0, true);
}

/** Looks up a node by its `id` and returns the breadcrumb chain from root to node. */
export function findNodeTrail(root: SizeNode, targetId: string): SizeNode[] {
  if (targetId === "" || root.id === targetId) return [root];
  const stack: { node: SizeNode; trail: SizeNode[] }[] = [
    { node: root, trail: [root] },
  ];
  while (stack.length > 0) {
    const entry = stack.pop();
    if (!entry) break;
    if (entry.node.id === targetId) return entry.trail;
    if (entry.node.children) {
      for (const child of entry.node.children) {
        if (targetId === child.id || targetId.startsWith(`${child.id}/`)) {
          stack.push({ node: child, trail: [...entry.trail, child] });
        }
      }
    }
  }
  return [root];
}

/** Searches all nodes matching a query substring (case-insensitive), largest first. */
export function searchTree(
  root: SizeNode,
  query: string,
  limit = 100,
): SearchHit[] {
  const needle = query.trim().toLowerCase();
  if (needle.length === 0) return [];
  const hits: SearchHit[] = [];

  function walk(node: SizeNode, path: string[], parentId: string): void {
    const hay = (node.fullName ?? node.name).toLowerCase();
    const isLeaf = !node.children || node.children.length === 0;
    if (path.length > 0 && hay.includes(needle)) {
      // Prefer leaves or exact group name hits to keep results sharp.
      if (isLeaf || node.name.toLowerCase().includes(needle)) {
        hits.push({ node, path, parentId });
      }
    }
    if (node.children) {
      for (const child of node.children) {
        walk(child, [...path, child.name], node.id);
      }
    }
  }

  walk(root, [], "");
  hits.sort(
    (a, b) => b.node.size - a.node.size || b.node.baseSize - a.node.baseSize,
  );
  return hits.slice(0, limit);
}

/** Counts named function items in a snapshot. */
export function countFunctions(snapshot: WasmSnapshot): number {
  let count = 0;
  for (const item of Object.values(snapshot.items)) {
    if (item.crate !== null) count += 1;
  }
  return count;
}

export function formatBytes(bytes: number): string {
  const abs = Math.abs(bytes);
  if (abs < 1024) return `${bytes.toLocaleString("en-US")} B`;
  if (abs < 1024 * 1024) {
    return `${(bytes / 1024).toLocaleString("en-US", {
      minimumFractionDigits: 1,
      maximumFractionDigits: 1,
    })} KiB`;
  }
  return `${(bytes / (1024 * 1024)).toLocaleString("en-US", {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  })} MiB`;
}

export function formatKiB(bytes: number): string {
  return `${(bytes / 1024).toLocaleString("en-US", {
    minimumFractionDigits: 1,
    maximumFractionDigits: 1,
  })} KiB`;
}

export function formatPercent(part: number, whole: number): string {
  if (whole <= 0) return "—";
  return `${((100 * part) / whole).toFixed(1)}%`;
}

export function formatDelta(baseSize: number, size: number): string {
  const diff = size - baseSize;
  if (diff === 0) return "0 B";
  const sign = diff > 0 ? "+" : "−";
  const rel =
    baseSize > 0
      ? ` (${sign}${((100 * Math.abs(diff)) / baseSize).toFixed(1)}%)`
      : " (new)";
  return `${sign}${formatBytes(Math.abs(diff))}${rel}`;
}

/** Color for a node in single-module or diff mode, adapted to light/dark themes. */
export function nodeFillColor(
  node: SizeNode,
  compare: boolean,
  dark: boolean,
  depth = 0,
): string {
  if (compare) {
    const diff = node.size - node.baseSize;
    if (diff === 0) {
      return dark ? "hsl(214 16% 24%)" : "hsl(214 16% 86%)";
    }
    const ratio = node.baseSize > 0 ? node.size / node.baseSize : 4;
    const strength = Math.min(
      1,
      Math.abs(Math.log2(Math.max(ratio, 0.0625))) * 0.75,
    );
    const hue = diff > 0 ? 6 : 148;
    const sat = Math.round(28 + strength * 48);
    const light = dark
      ? Math.round(24 + strength * 16)
      : Math.round(86 - strength * 24);
    return `hsl(${hue} ${sat}% ${light}%)`;
  }

  if (node.muted) {
    const light = dark
      ? Math.min(36, 22 + depth * 3)
      : Math.max(76, 86 - depth * 3);
    return `hsl(215 12% ${light}%)`;
  }

  const sat = dark ? 44 : 52;
  const light = dark
    ? Math.min(44, 27 + depth * 4)
    : Math.max(66, 83 - depth * 4);
  return `hsl(${node.hue} ${sat}% ${light}%)`;
}
