import { useEffect, useMemo, useRef, useState } from "react";

import {
  formatBytes,
  formatDelta,
  formatPercent,
  nodeFillColor,
} from "./tree.ts";
import type { SizeNode } from "./types.ts";

interface RectItem {
  node: SizeNode;
  x: number;
  y: number;
  w: number;
  h: number;
  depth: number;
}

const ROW_HEIGHT = 28;
const ROW_GAP = 2;
const MAX_DEPTH = 10;

function layoutIcicle(root: SizeNode, width: number): RectItem[] {
  const rects: RectItem[] = [];
  if (width <= 0 || root.size <= 0) return rects;

  function visit(node: SizeNode, x: number, w: number, depth: number): void {
    if (depth >= MAX_DEPTH || w < 1.2) return;
    rects.push({
      node,
      x,
      y: depth * (ROW_HEIGHT + ROW_GAP),
      w,
      h: ROW_HEIGHT,
      depth,
    });
    if (!node.children || node.children.length === 0) return;
    let cursor = x;
    for (const child of node.children) {
      if (child.size <= 0) continue;
      const cw = (child.size / node.size) * w;
      if (cw >= 1.2) {
        visit(child, cursor, cw, depth + 1);
      }
      cursor += cw;
    }
  }

  visit(root, 0, width, 0);
  return rects;
}

export function IcicleCanvas({
  current,
  moduleTotal,
  compare,
  dark,
  onFocusNode,
  onGoUp,
}: {
  current: SizeNode;
  moduleTotal: number;
  compare: boolean;
  dark: boolean;
  onFocusNode: (id: string) => void;
  onGoUp: () => void;
}) {
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [dims, setDims] = useState({ width: 0, height: 0 });
  const [hoveredRect, setHoveredRect] = useState<RectItem | null>(null);
  const [tipPos, setTipPos] = useState<{ x: number; y: number } | null>(null);

  useEffect(() => {
    const el = wrapRef.current;
    if (!el) return;
    const update = () => {
      const r = el.getBoundingClientRect();
      setDims({ width: Math.floor(r.width), height: Math.floor(r.height) });
    };
    update();
    const ro = new ResizeObserver(update);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const rects = useMemo(
    () => layoutIcicle(current, dims.width),
    [current, dims.width],
  );

  const maxDepthUsed = useMemo(
    () => rects.reduce((acc, r) => Math.max(acc, r.depth + 1), 1),
    [rects],
  );
  const canvasHeight = Math.max(
    dims.height,
    maxDepthUsed * (ROW_HEIGHT + ROW_GAP) + 12,
  );

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || dims.width <= 0 || canvasHeight <= 0) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.floor(dims.width * dpr);
    canvas.height = Math.floor(canvasHeight * dpr);
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, dims.width, canvasHeight);

    const ink = dark ? "#eaf0f6" : "#141b24";
    const muted = dark ? "#8b9aa9" : "#556272";
    const border = dark ? "#0e131a" : "#ffffff";
    const hoveredId = hoveredRect?.node.id ?? null;

    ctx.font = "11.5px 'IBM Plex Sans', system-ui, sans-serif";
    ctx.textBaseline = "middle";

    for (const r of rects) {
      const fill = nodeFillColor(
        r.node,
        compare,
        dark,
        Math.max(0, r.depth - 1),
      );
      ctx.fillStyle = fill;
      const rw = Math.max(0.75, r.w - 1);
      ctx.fillRect(r.x, r.y, rw, r.h);

      if (hoveredId !== null && hoveredId === r.node.id) {
        ctx.strokeStyle = ink;
        ctx.lineWidth = 1.5;
        ctx.strokeRect(
          r.x + 0.75,
          r.y + 0.75,
          Math.max(0, rw - 1.5),
          r.h - 1.5,
        );
      } else {
        ctx.strokeStyle = border;
        ctx.lineWidth = 1;
        ctx.strokeRect(r.x, r.y, rw, r.h);
      }

      if (rw > 42) {
        const label = r.depth === 0 && r.node.id === "" ? "all" : r.node.name;
        const sizeLabel = rw > 125 ? `  ${formatBytes(r.node.size)}` : "";
        const full = label + sizeLabel;
        const maxTextW = rw - 10;

        ctx.save();
        ctx.beginPath();
        ctx.rect(r.x + 4, r.y, Math.max(0, rw - 8), r.h);
        ctx.clip();

        ctx.fillStyle = ink;
        let text = full;
        if (ctx.measureText(text).width > maxTextW) {
          let lo = 1;
          let hi = label.length;
          while (lo < hi) {
            const mid = Math.ceil((lo + hi) / 2);
            if (ctx.measureText(`${label.slice(0, mid)}…`).width <= maxTextW) {
              lo = mid;
            } else {
              hi = mid - 1;
            }
          }
          text = `${label.slice(0, lo)}…`;
        }
        ctx.fillText(text, r.x + 5, r.y + r.h / 2 + 0.5);
        if (text === full && sizeLabel) {
          const nameW = ctx.measureText(label).width;
          ctx.fillStyle = muted;
          ctx.fillText(sizeLabel, r.x + 5 + nameW, r.y + r.h / 2 + 0.5);
        }
        ctx.restore();
      }
    }
  }, [rects, dims.width, canvasHeight, compare, dark, hoveredRect]);

  const hitTest = (e: React.MouseEvent<HTMLCanvasElement>): RectItem | null => {
    const canvas = canvasRef.current;
    if (!canvas) return null;
    const box = canvas.getBoundingClientRect();
    const x = e.clientX - box.left;
    const y = e.clientY - box.top;
    for (let i = rects.length - 1; i >= 0; i--) {
      const r = rects[i];
      if (r && x >= r.x && x <= r.x + r.w && y >= r.y && y <= r.y + r.h) {
        return r;
      }
    }
    return null;
  };

  return (
    <div ref={wrapRef} className="relative h-full w-full overflow-auto">
      <canvas
        ref={canvasRef}
        style={{ width: dims.width, height: canvasHeight }}
        className="block cursor-pointer"
        onMouseMove={(e) => {
          const hit = hitTest(e);
          setHoveredRect((prev) =>
            prev?.node.id === hit?.node.id ? prev : hit,
          );
          setTipPos(hit ? { x: e.clientX, y: e.clientY } : null);
        }}
        onMouseLeave={() => {
          setHoveredRect(null);
          setTipPos(null);
        }}
        onClick={(e) => {
          const hit = hitTest(e);
          if (!hit) return;
          if (hit.depth === 0) {
            if (current.id !== "") onGoUp();
          } else if (hit.node.children && hit.node.children.length > 0) {
            onFocusNode(hit.node.id);
          }
        }}
      />

      {hoveredRect && tipPos && (
        <div
          className="pointer-events-none fixed z-50 max-w-[440px] rounded-[8px] border border-rule bg-surface px-2.5 py-2 text-[12px] text-ink shadow-md"
          style={{
            left: Math.max(8, Math.min(tipPos.x + 14, window.innerWidth - 360)),
            top:
              tipPos.y + 120 > window.innerHeight
                ? Math.max(8, tipPos.y - 104)
                : tipPos.y + 14,
          }}
        >
          <div className="mb-1 font-mono text-[11.5px] break-all text-ink">
            {hoveredRect.node.fullName ?? hoveredRect.node.name}
          </div>
          <div className="text-ink-muted tabular-nums">
            <span className="font-semibold text-ink">
              {formatBytes(hoveredRect.node.size)}
            </span>{" "}
            · {formatPercent(hoveredRect.node.size, moduleTotal)} of module
            {current.id !== "" && hoveredRect.depth > 0
              ? ` · ${formatPercent(hoveredRect.node.size, current.size)} of ${current.name}`
              : ""}
          </div>
          {compare && (
            <div className="mt-0.5 text-ink-muted tabular-nums">
              base {formatBytes(hoveredRect.node.baseSize)} →{" "}
              <span
                className={
                  hoveredRect.node.size > hoveredRect.node.baseSize
                    ? "font-semibold text-signal"
                    : hoveredRect.node.size < hoveredRect.node.baseSize
                      ? "font-semibold text-emerald-600 dark:text-emerald-400"
                      : ""
                }
              >
                {formatDelta(hoveredRect.node.baseSize, hoveredRect.node.size)}
              </span>
            </div>
          )}
          {hoveredRect.node.children &&
            hoveredRect.node.children.length > 0 && (
              <div className="mt-0.5 text-[11px] text-ink-muted">
                {hoveredRect.depth === 0
                  ? current.id === ""
                    ? `${hoveredRect.node.itemCount.toLocaleString("en-US")} items`
                    : "Click to go up one level"
                  : `${hoveredRect.node.itemCount.toLocaleString("en-US")} items · click to zoom in`}
              </div>
            )}
        </div>
      )}
    </div>
  );
}
