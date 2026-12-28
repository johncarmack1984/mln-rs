import { Cpu } from "lucide-react";
import { Popover } from "radix-ui";
import { memo, useEffect, useState, useSyncExternalStore } from "react";

import {
  computeChartScale,
  hitchThresholdMs,
  isHitchSample,
  MAX_SAMPLES,
  type MapBridge,
  SPARKLINE_SAMPLES,
} from "../map-bridge.ts";
import { type Backend, PHASES } from "../protocol.ts";

function formatBytes(bytes: number): string {
  if (bytes <= 0) return "0 MB";
  return `${(bytes / (1024 * 1024)).toFixed(0)} MB`;
}

function formatMs(ms: number | null): string {
  if (ms === null) return "--";
  return `${ms >= 100 ? ms.toFixed(0) : ms.toFixed(1)} ms`;
}

const PHASE_COLORS = ["var(--accent)", "#0d9488", "#f59e0b"] as const;

export const TelemetryStrip = memo(function TelemetryStrip({
  bridge,
  backend,
  canSwitchBackend,
  webgpuUnavailableReason,
  mapTapCount,
}: {
  bridge: MapBridge;
  backend: Backend;
  canSwitchBackend: boolean;
  webgpuUnavailableReason: string | null;
  mapTapCount: number;
}) {
  const telemetry = useSyncExternalStore(
    bridge.subscribeTelemetry,
    bridge.getTelemetrySnapshot,
  );
  const [open, setOpen] = useState(false);

  // Dismiss only on a confirmed primary single-tap on the map (never on
  // right-click rotate/tilt drags or left-click panning).
  useEffect(() => {
    if (mapTapCount > 0) {
      setOpen(false);
    }
  }, [mapTapCount]);

  const label = backend === "webgpu" ? "WebGPU" : "WebGL 2";
  const buttonTitle = canSwitchBackend
    ? `Switch to ${backend === "webgpu" ? "WebGL 2" : "WebGPU"}`
    : backend === "webgl2" && webgpuUnavailableReason
      ? `${label} (${webgpuUnavailableReason})`
      : label;

  if (!telemetry.enabled) {
    return (
      <button
        type="button"
        disabled={!canSwitchBackend}
        onClick={() => bridge.actions.switchBackend()}
        title={buttonTitle}
        className="survey-surface pointer-events-auto flex h-8 items-center gap-1.5 rounded-[10px] px-2.5 text-[12px] font-medium text-ink transition-colors hover:bg-surface disabled:cursor-default disabled:hover:bg-paper"
      >
        <Cpu className="size-3.5 text-accent" strokeWidth={1.75} />
        <span>{label}</span>
      </button>
    );
  }

  const samples = telemetry.samples;
  const budgetMs = telemetry.budgetMs;
  const thresholdMs = hitchThresholdMs(budgetMs);
  const spark = samples.slice(-SPARKLINE_SAMPLES);
  const sparkMaxMs = computeChartScale(spark, budgetMs);
  const maxMs = computeChartScale(samples, budgetMs);
  const hasRecentHitches = telemetry.recentHitchCount > 0;
  const pillTitle = hasRecentHitches
    ? `Frame timing — ${telemetry.recentHitchCount} recent ${telemetry.recentHitchCount === 1 ? "hitch" : "hitches"} (worst ${formatMs(telemetry.maxIntervalMs)})`
    : "Frame timing";
  const p95Over =
    telemetry.p95IntervalMs !== null && telemetry.p95IntervalMs > thresholdMs;
  const maxOver =
    telemetry.maxIntervalMs !== null && telemetry.maxIntervalMs > thresholdMs;

  return (
    <Popover.Root open={open} onOpenChange={setOpen}>
      <Popover.Trigger asChild>
        <button
          type="button"
          title={pillTitle}
          className="survey-surface pointer-events-auto flex h-8 items-center gap-2.5 rounded-[10px] px-2.5 text-[12px] text-ink transition-colors hover:bg-surface"
        >
          <span className="flex items-center gap-1.5 font-medium">
            <Cpu className="size-3.5 text-accent" strokeWidth={1.75} />
            <span>{label}</span>
          </span>
          <span className="h-3.5 w-px bg-rule" aria-hidden="true" />
          <span
            className={`font-mono text-[11px] font-medium tabular-nums ${
              hasRecentHitches ? "text-signal" : ""
            }`}
          >
            {telemetry.fps !== null ? `${telemetry.fps} fps` : "-- fps"}
          </span>
          <span className="font-mono text-[11px] text-ink-muted tabular-nums">
            {telemetry.frameMs !== null
              ? `${telemetry.frameMs.toFixed(1)} ms`
              : "-- ms"}
          </span>
          {telemetry.stats && (
            <span className="hidden font-mono text-[11px] text-ink-muted tabular-nums sm:inline">
              {telemetry.stats.drawCalls} draws
            </span>
          )}
          <svg
            width={42}
            height={14}
            viewBox="0 0 42 14"
            className="shrink-0"
            aria-hidden="true"
          >
            {budgetMs !== null && (
              <line
                x1={0}
                y1={14 - Math.min(14, (budgetMs / sparkMaxMs) * 14)}
                x2={42}
                y2={14 - Math.min(14, (budgetMs / sparkMaxMs) * 14)}
                stroke="var(--ink-muted)"
                strokeOpacity={0.32}
                strokeWidth={0.75}
              />
            )}
            {spark.map((s, idx) => {
              const x = (SPARKLINE_SAMPLES - spark.length + idx) * 1.5;
              const hitch = isHitchSample(s, budgetMs);
              const intervalH = Math.max(
                1.5,
                Math.min(14, (s.interval / sparkMaxMs) * 14),
              );
              let cpu = 0;
              for (const p of s.phases) cpu += p;
              const rawCpuH =
                cpu > 0
                  ? Math.max(1, Math.min(14, (cpu / sparkMaxMs) * 14))
                  : 0;
              // Leave a visible signal cap at the top of hitch bars even when CPU fills the frame.
              const cpuH = hitch
                ? Math.min(rawCpuH, Math.max(0, intervalH - 2))
                : Math.min(rawCpuH, intervalH);
              return (
                <g key={idx}>
                  <rect
                    x={x}
                    y={14 - intervalH}
                    width={1.1}
                    height={intervalH}
                    rx={0.4}
                    fill={hitch ? "var(--signal)" : "var(--ink-muted)"}
                    opacity={hitch ? 0.9 : 0.28}
                  />
                  {cpuH > 0 && (
                    <rect
                      x={x}
                      y={14 - cpuH}
                      width={1.1}
                      height={cpuH}
                      rx={0.4}
                      fill="var(--accent)"
                      opacity={0.9}
                    />
                  )}
                </g>
              );
            })}
          </svg>
        </button>
      </Popover.Trigger>

      <Popover.Portal>
        <Popover.Content
          side="top"
          align="start"
          sideOffset={8}
          onOpenAutoFocus={(e) => e.preventDefault()}
          onPointerDownOutside={(e) => e.preventDefault()}
          onFocusOutside={(e) => e.preventDefault()}
          onInteractOutside={(e) => e.preventDefault()}
          className="survey-surface pointer-events-auto z-50 w-[300px] rounded-[12px] p-3 text-ink"
        >
          <div className="mb-2 flex items-center justify-between">
            <span className="text-[13px] font-semibold">Frame timing</span>
            <span className="font-mono text-[11px] text-ink-muted tabular-nums">
              {budgetMs !== null
                ? `${budgetMs.toFixed(1)} ms budget`
                : "-- ms budget"}
            </span>
          </div>

          <div className="relative h-20 w-full overflow-hidden rounded-[8px] bg-well p-1.5">
            <span
              className="pointer-events-none absolute top-1 right-1 z-10 rounded bg-well/85 px-1 py-0.5 font-mono text-[9px] leading-none text-ink-muted tabular-nums"
              aria-hidden="true"
            >
              {Math.round(maxMs)} ms
            </span>
            <svg
              viewBox="0 0 240 64"
              preserveAspectRatio="none"
              className="size-full"
            >
              {samples.map((s, idx) => {
                const x = (MAX_SAMPLES - samples.length + idx) * 2;
                const hitch = isHitchSample(s, budgetMs);
                const intervalH = Math.max(
                  1,
                  Math.min(64, (s.interval / maxMs) * 64),
                );
                return (
                  <rect
                    key={`i-${idx}`}
                    x={x}
                    y={64 - intervalH}
                    width={1.6}
                    height={intervalH}
                    fill={hitch ? "var(--signal)" : "var(--ink-muted)"}
                    opacity={hitch ? 0.45 : 0.18}
                  />
                );
              })}
              {budgetMs !== null && budgetMs <= maxMs && (
                <line
                  x1={0}
                  y1={64 - (budgetMs / maxMs) * 64}
                  x2={240}
                  y2={64 - (budgetMs / maxMs) * 64}
                  stroke="var(--ink-muted)"
                  strokeOpacity={0.45}
                  strokeDasharray="3 3"
                  strokeWidth={1}
                />
              )}
              {samples.map((s, idx) => {
                let yCursor = 64;
                const x = (MAX_SAMPLES - samples.length + idx) * 2;
                const phaseRects = s.phases.map((p, pi) => {
                  if (p <= 0.01) return null;
                  const h = Math.max(0.6, (p / maxMs) * 64);
                  const nextY = Math.max(0, yCursor - h);
                  const rectH = yCursor - nextY;
                  yCursor = nextY;
                  if (rectH <= 0) return null;
                  return (
                    <rect
                      key={`${idx}-${pi}`}
                      x={x}
                      y={yCursor}
                      width={1.6}
                      height={rectH}
                      fill={PHASE_COLORS[pi] ?? "var(--accent)"}
                    />
                  );
                });
                const hitch = isHitchSample(s, budgetMs);
                const capY = hitch
                  ? Math.min(
                      64 - Math.max(1, Math.min(64, (s.interval / maxMs) * 64)),
                      yCursor,
                    )
                  : 64;
                return (
                  <g key={`p-${idx}`}>
                    {phaseRects}
                    {hitch && (
                      <rect
                        x={x}
                        y={capY}
                        width={1.6}
                        height={Math.min(2, 64 - capY)}
                        fill="var(--signal)"
                        opacity={0.95}
                      />
                    )}
                  </g>
                );
              })}
            </svg>
          </div>

          <div className="mt-2 space-y-1 text-[11px] text-ink-muted">
            <div className="flex items-center gap-3">
              {PHASES.map((phase, idx) => (
                <span key={phase} className="flex items-center gap-1">
                  <span
                    className="inline-block size-2 rounded-full"
                    style={{ background: PHASE_COLORS[idx] }}
                  />
                  {phase}
                </span>
              ))}
            </div>
            <div className="flex items-center gap-3">
              <span
                className="flex items-center gap-1"
                title="Total frame-to-frame interval"
              >
                <span
                  className="inline-block h-2.5 w-1.5 rounded-[1px]"
                  style={{ background: "var(--ink-muted)", opacity: 0.3 }}
                />
                frame interval
              </span>
              <span
                className="flex items-center gap-1"
                title={`Frame interval over ${thresholdMs.toFixed(1)} ms`}
              >
                <span className="relative inline-block h-2.5 w-1.5 overflow-hidden rounded-[1px]">
                  <span
                    className="absolute inset-0"
                    style={{ background: "var(--signal)", opacity: 0.45 }}
                  />
                  <span
                    className="absolute inset-x-0 top-0 h-[2px]"
                    style={{ background: "var(--signal)" }}
                  />
                </span>
                over budget
              </span>
            </div>
          </div>

          <dl className="mt-2.5 grid grid-cols-3 gap-2 border-t border-rule pt-2.5">
            <div>
              <dt className="text-[10.5px] text-ink-muted">p95</dt>
              <dd
                className={`mt-0.5 font-mono text-[11.5px] tabular-nums ${
                  p95Over ? "font-medium text-signal" : ""
                }`}
              >
                {formatMs(telemetry.p95IntervalMs)}
              </dd>
            </div>
            <div>
              <dt className="text-[10.5px] text-ink-muted">Worst</dt>
              <dd
                className={`mt-0.5 font-mono text-[11.5px] tabular-nums ${
                  maxOver ? "font-medium text-signal" : ""
                }`}
              >
                {formatMs(telemetry.maxIntervalMs)}
              </dd>
            </div>
            <div
              title={`Frames slower than ${thresholdMs.toFixed(1)} ms in the current window`}
            >
              <dt className="text-[10.5px] text-ink-muted">Hitches</dt>
              <dd className="mt-0.5 font-mono text-[11.5px] tabular-nums">
                {samples.length === 0 ? (
                  "--"
                ) : (
                  <>
                    <span
                      className={
                        telemetry.hitchCount > 0
                          ? "font-medium text-signal"
                          : ""
                      }
                    >
                      {telemetry.hitchCount}
                    </span>
                    <span className="text-ink-muted">/{samples.length}</span>
                  </>
                )}
              </dd>
            </div>
          </dl>

          {telemetry.stats && (
            <dl className="mt-2.5 grid grid-cols-2 gap-x-3 gap-y-1.5 border-t border-rule pt-2.5 text-[12px]">
              <div className="flex justify-between">
                <dt className="text-ink-muted">Draws</dt>
                <dd className="font-mono text-[11px] tabular-nums">
                  {telemetry.stats.drawCalls}
                </dd>
              </div>
              <div className="flex justify-between">
                <dt className="text-ink-muted">GPU</dt>
                <dd className="font-mono text-[11px] tabular-nums">
                  {formatBytes(telemetry.stats.gpuMemory)}
                </dd>
              </div>
              <div className="flex justify-between">
                <dt className="text-ink-muted">Wasm</dt>
                <dd className="font-mono text-[11px] tabular-nums">
                  {formatBytes(telemetry.stats.memory)}
                </dd>
              </div>
              <div className="flex justify-between">
                <dt className="text-ink-muted">Requests</dt>
                <dd className="font-mono text-[11px] tabular-nums">
                  {telemetry.stats.requests}
                </dd>
              </div>
            </dl>
          )}
        </Popover.Content>
      </Popover.Portal>
    </Popover.Root>
  );
});
