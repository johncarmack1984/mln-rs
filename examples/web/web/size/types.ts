export interface SnapshotItem {
  bytes: number;
  crate: string | null;
}

export interface SectionSizes {
  code: number;
  data: number;
  other: number;
}

export interface WasmSnapshot {
  format: number;
  kind: "wasm";
  name: string;
  total: number;
  brotli: number;
  sections?: SectionSizes;
  crates: Record<string, number>;
  items: Record<string, SnapshotItem>;
}

export interface ManifestEntry {
  id: string;
  label: string;
  file: string;
  total?: number;
  brotli?: number;
}

export interface SizeManifest {
  modules: ManifestEntry[];
}

export type ViewMode = "treemap" | "sunburst" | "icicle";
export type GroupingMode = "hierarchy" | "generics";
export type SortMode = "size" | "delta";

export interface SizeNode {
  /** Stable path key from root (`""` for root, `"mln_engine/render"` for descendants). */
  id: string;
  /** Short display name for this tree level. */
  name: string;
  /** Full uncollapsed symbol name for leaves or single-instance functions. */
  fullName?: string;
  /** Current size in bytes. */
  size: number;
  /** Base size in bytes when comparing against a baseline snapshot. */
  baseSize: number;
  /** Number of leaf items / instances aggregated under this node. */
  itemCount: number;
  /** Deterministic color hue (0..359) shared across a top-level crate's subtree. */
  hue: number;
  /** Whether this node is a synthetic non-crate group (like `(data segments)`). */
  muted: boolean;
  /** Child nodes sorted descending by size. */
  children?: SizeNode[];
}

export interface SearchHit {
  node: SizeNode;
  path: string[];
  parentId: string;
}
