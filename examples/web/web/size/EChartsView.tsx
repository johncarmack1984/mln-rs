import { SunburstChart, TreemapChart } from "echarts/charts";
import { TooltipComponent } from "echarts/components";
import * as echarts from "echarts/core";
import { CanvasRenderer } from "echarts/renderers";
import { useEffect, useMemo, useRef, useState } from "react";

import {
  formatBytes,
  formatDelta,
  formatPercent,
  nodeFillColor,
} from "./tree.ts";
import type { SizeNode } from "./types.ts";

echarts.use([TreemapChart, SunburstChart, TooltipComponent, CanvasRenderer]);

interface EChartNode {
  name: string;
  value: number;
  nodeId: string;
  fullName?: string;
  baseSize: number;
  itemCount: number;
  hasChildren: boolean;
  isOther?: boolean;
  itemStyle: {
    color: string;
    borderColor?: string;
    borderWidth?: number;
  };
  children?: EChartNode[];
}

function escapeHtml(text: string): string {
  return text
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

/**
 * Projects a subtree for ECharts Canvas rendering, bounding depth and folding
 * tiny tail siblings into a single "other" bucket so 20k-function binaries stay
 * instantaneous while the sidebar keeps every symbol searchable.
 */
function buildChartData(
  node: SizeNode,
  compare: boolean,
  dark: boolean,
  maxDepth: number,
  minFraction: number,
  rootSize: number,
  depth = 0,
): EChartNode[] {
  const children = node.children;
  if (!children || children.length === 0 || depth >= maxDepth) return [];

  const minBytes = Math.max(1, Math.floor(rootSize * minFraction));
  const out: EChartNode[] = [];
  let otherBytes = 0;
  let otherBase = 0;
  let otherCount = 0;
  let otherItems = 0;

  for (const child of children) {
    if (child.size <= 0) continue;
    if (child.size < minBytes && out.length >= 10) {
      otherBytes += child.size;
      otherBase += child.baseSize;
      otherCount += 1;
      otherItems += child.itemCount;
      continue;
    }
    const sub =
      depth + 1 < maxDepth && child.children && child.children.length > 0
        ? buildChartData(
            child,
            compare,
            dark,
            maxDepth,
            minFraction,
            rootSize,
            depth + 1,
          )
        : undefined;
    out.push({
      name: child.name,
      value: child.size,
      nodeId: child.id,
      fullName: child.fullName,
      baseSize: child.baseSize,
      itemCount: child.itemCount,
      hasChildren: Boolean(child.children && child.children.length > 0),
      itemStyle: {
        color: nodeFillColor(child, compare, dark, depth),
      },
      children: sub && sub.length > 0 ? sub : undefined,
    });
  }

  if (otherBytes > 0) {
    out.push({
      name: `${otherCount.toLocaleString("en-US")} smaller items`,
      value: otherBytes,
      nodeId: "",
      baseSize: otherBase,
      itemCount: otherItems,
      hasChildren: false,
      isOther: true,
      itemStyle: {
        color: dark ? "hsl(215 12% 24%)" : "hsl(215 12% 84%)",
      },
    });
  }
  return out;
}

export function EChartsView({
  mode,
  current,
  moduleTotal,
  compare,
  dark,
  onFocusNode,
  onGoUp,
}: {
  mode: "treemap" | "sunburst";
  current: SizeNode;
  moduleTotal: number;
  compare: boolean;
  dark: boolean;
  onFocusNode: (id: string) => void;
  onGoUp: () => void;
}) {
  const hostRef = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<echarts.ECharts | null>(null);
  const [hubDiameter, setHubDiameter] = useState(88);
  const callbacksRef = useRef({ onFocusNode, onGoUp });
  callbacksRef.current = { onFocusNode, onGoUp };

  const chartData = useMemo(() => {
    if (mode === "treemap") {
      return buildChartData(current, compare, dark, 2, 0.0012, current.size);
    }
    return buildChartData(current, compare, dark, 3, 0.003, current.size);
  }, [mode, current, compare, dark]);

  useEffect(() => {
    const el = hostRef.current;
    if (!el) return;
    const chart = echarts.init(el, undefined, { renderer: "canvas" });
    chartRef.current = chart;

    const updateHub = () => {
      const rect = el.getBoundingClientRect();
      const minDim = Math.min(rect.width, rect.height);
      if (minDim > 0) {
        setHubDiameter(Math.max(56, Math.min(108, Math.floor(minDim * 0.24))));
      }
    };
    updateHub();

    const ro = new ResizeObserver(() => {
      chart.resize();
      updateHub();
    });
    ro.observe(el);

    chart.on("click", (params) => {
      const data = params.data as EChartNode | undefined;
      if (!data || data.isOther) {
        if (mode === "sunburst" && !data?.nodeId) {
          callbacksRef.current.onGoUp();
        }
        return;
      }
      if (data.hasChildren && data.nodeId) {
        callbacksRef.current.onFocusNode(data.nodeId);
      }
    });

    return () => {
      ro.disconnect();
      chart.dispose();
      chartRef.current = null;
    };
  }, [mode]);

  useEffect(() => {
    const chart = chartRef.current;
    if (!chart) return;

    const ink = dark ? "#eaf0f6" : "#141b24";
    const muted = dark ? "#8b9aa9" : "#556272";
    const border = dark ? "#0e131a" : "#ffffff";
    const upperBg = dark ? "#18202a" : "#eef2f6";
    const tipBg = dark ? "#1d2631" : "#ffffff";
    const tipBorder = dark ? "#2a3544" : "#d6dce5";
    const growColor = dark ? "#f06455" : "#c93b2b";
    const shrinkColor = dark ? "#4ade80" : "#1b7f4b";

    const tooltipFormatter = (params: unknown) => {
      const p = params as { data?: EChartNode };
      const d = p.data;
      if (!d) return "";
      const title = escapeHtml(d.fullName ?? d.name);
      const sizeStr = formatBytes(d.value);
      const ofMod = formatPercent(d.value, moduleTotal);
      const ofView =
        current.id !== ""
          ? ` · ${formatPercent(d.value, current.size)} of ${escapeHtml(current.name)}`
          : "";
      let deltaLine = "";
      if (compare) {
        const diff = d.value - d.baseSize;
        const tone = diff > 0 ? growColor : diff < 0 ? shrinkColor : muted;
        deltaLine = `<div style="margin-top:3px;color:${muted}">base ${formatBytes(d.baseSize)} → <span style="color:${tone};font-weight:600">${escapeHtml(formatDelta(d.baseSize, d.value))}</span></div>`;
      }
      const hint = d.hasChildren
        ? `<div style="margin-top:3px;color:${muted}">${d.itemCount.toLocaleString("en-US")} items · click to zoom in</div>`
        : "";
      return `<div style="max-width:460px;font-family:'IBM Plex Sans',sans-serif;font-size:12px;line-height:1.4">
        <div style="font-family:'IBM Plex Mono',monospace;font-size:11.5px;word-break:break-all;margin-bottom:4px;color:${ink}">${title}</div>
        <div style="color:${muted};font-variant-numeric:tabular-nums"><b style="color:${ink}">${sizeStr}</b> · ${ofMod} of module${ofView}</div>
        ${deltaLine}
        ${hint}
      </div>`;
    };

    if (mode === "treemap") {
      chart.clear();
      chart.setOption(
        {
          animation: false,
          tooltip: {
            confine: true,
            backgroundColor: tipBg,
            borderColor: tipBorder,
            borderWidth: 1,
            padding: [8, 10],
            textStyle: { color: ink },
            formatter: tooltipFormatter,
          },
          series: [
            {
              type: "treemap",
              left: 0,
              right: 0,
              top: 0,
              bottom: 0,
              roam: false,
              nodeClick: false,
              breadcrumb: { show: false },
              squareRatio: 0.5 * (1 + Math.sqrt(5)),
              visibleMin: 24,
              childrenVisibleMin: 400,
              data: chartData,
              label: {
                show: true,
                position: "insideTopLeft",
                color: ink,
                fontFamily: "'IBM Plex Sans', sans-serif",
                fontSize: 11.5,
                overflow: "truncate",
                formatter: (info: { name: string; value: number }) =>
                  `${info.name}  ${formatBytes(info.value)}`,
              },
              upperLabel: {
                show: true,
                height: 22,
                color: ink,
                backgroundColor: upperBg,
                fontFamily: "'IBM Plex Sans', sans-serif",
                fontWeight: 600,
                fontSize: 11.5,
                padding: [2, 6],
                overflow: "truncate",
                formatter: (info: { name: string; value: number }) =>
                  `${info.name}  (${formatBytes(info.value)})`,
              },
              levels: [
                {
                  // Synthetic ECharts root node: hide its upper header bar.
                  itemStyle: {
                    borderColor: border,
                    borderWidth: 0,
                    gapWidth: 2,
                  },
                  upperLabel: { show: false },
                },
                {
                  // Top-level groups (crates, data segments, generic families).
                  itemStyle: {
                    borderColor: border,
                    borderWidth: 2,
                    gapWidth: 2,
                  },
                  upperLabel: { show: true },
                },
                {
                  // Second level (modules / data categories).
                  itemStyle: {
                    borderColor: border,
                    borderWidth: 1,
                    gapWidth: 1,
                  },
                  upperLabel: { show: false },
                },
              ],
            },
          ],
        },
        true,
      );
    } else {
      chart.setOption(
        {
          animationDuration: 220,
          animationDurationUpdate: 220,
          tooltip: {
            confine: true,
            backgroundColor: tipBg,
            borderColor: tipBorder,
            borderWidth: 1,
            padding: [8, 10],
            textStyle: { color: ink },
            formatter: tooltipFormatter,
          },
          series: [
            {
              type: "sunburst",
              radius: ["25%", "95%"],
              center: ["50%", "50%"],
              sort: "desc",
              nodeClick: false,
              minAngle: 1.8,
              emphasis: { focus: "ancestor" },
              data: chartData,
              itemStyle: {
                borderColor: border,
                borderWidth: 1.2,
                borderRadius: 2,
              },
              label: {
                color: ink,
                fontFamily: "'IBM Plex Sans', sans-serif",
                fontSize: 11,
                minAngle: 10,
                overflow: "truncate",
                ellipsis: "…",
              },
              levels: [
                {},
                {
                  r0: "25%",
                  r: "53%",
                  label: {
                    fontWeight: 600,
                    minAngle: 10,
                    rotate: "radial",
                    width: 68,
                    overflow: "truncate",
                  },
                },
                {
                  r0: "53%",
                  r: "76%",
                  label: {
                    minAngle: 11,
                    rotate: "radial",
                    width: 58,
                    overflow: "truncate",
                  },
                },
                {
                  r0: "76%",
                  r: "95%",
                  label: {
                    minAngle: 14,
                    rotate: "radial",
                    width: 48,
                    overflow: "truncate",
                  },
                },
              ],
            },
          ],
        },
        true,
      );
    }
  }, [mode, chartData, current, moduleTotal, compare, dark]);

  return (
    <div className="relative h-full w-full overflow-hidden">
      <div ref={hostRef} className="h-full w-full" />
      {mode === "sunburst" && (
        <button
          type="button"
          onClick={onGoUp}
          disabled={current.id === ""}
          title={current.id === "" ? current.name : "Go up one level (Esc)"}
          style={{ width: hubDiameter, height: hubDiameter }}
          className="pointer-events-auto absolute top-1/2 left-1/2 flex -translate-x-1/2 -translate-y-1/2 flex-col items-center justify-center rounded-full border border-rule bg-surface px-1.5 text-center shadow-xs transition-colors hover:bg-hover disabled:cursor-default disabled:hover:bg-surface"
        >
          <span className="max-w-full truncate text-[11px] font-semibold text-ink">
            {current.id === "" ? "all" : current.name}
          </span>
          <span className="font-mono text-[10px] text-ink-muted tabular-nums">
            {formatBytes(current.size)}
          </span>
          {current.id !== "" && (
            <span className="mt-0.5 text-[9.5px] text-accent">↑ Up</span>
          )}
        </button>
      )}
    </div>
  );
}
