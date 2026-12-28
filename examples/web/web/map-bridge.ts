// External reactive store bridging the non-React map worker engine to React
// via useSyncExternalStore, keeping canvas and window.mln lifecycle outside
// React rendering.

import type {
  Backend,
  Camera,
  CameraFull,
  DebugStats,
  FrameSample,
  ControlEdit,
  AppSnapshot,
  Gallery,
  MapPopup,
  NorthDirection,
  ProjectionType,
} from "./protocol.ts";
import type { SavedStyle } from "./saved-styles.ts";
import type { Style } from "./styles.ts";
import { DEFAULT_FOV } from "./url-state.ts";

export interface TelemetryState {
  enabled: boolean;
  fps: number | null;
  frameMs: number | null;
  /**
   * The display's refresh interval in milliseconds, which a frame's work
   * must fit in, or null before the page has timed enough refreshes.
   */
  budgetMs: number | null;
  /** 95th-percentile frame-to-frame interval across `samples` (ms). */
  p95IntervalMs: number | null;
  /** Longest frame-to-frame interval across `samples` (ms). */
  maxIntervalMs: number | null;
  /** Frames in `samples` whose interval exceeded the hitch threshold. */
  hitchCount: number;
  /** Frames in the recent sparkline window whose interval exceeded the hitch threshold. */
  recentHitchCount: number;
  stats: DebugStats | null;
  samples: FrameSample[];
}

export interface CameraSnapshot {
  camera: Camera;
  cameraFull: CameraFull;
  northDirection: NorthDirection;
}

export interface BridgeState {
  theme: "light" | "dark";
  backend: Backend;
  canSwitchBackend: boolean;
  /** Human-readable explanation when WebGPU cannot be used (e.g. insecure origin). */
  webgpuUnavailableReason: string | null;
  styleKey: string | null;
  /** Active custom style URL when `styleKey` is `null`, otherwise `null`. */
  styleUrl: string | null;
  styleName: string;
  /** User-saved custom styles persisted in localStorage. */
  savedStyles: SavedStyle[];
  /** Dark UI preference for the active custom style (even before saving). */
  customStyleDark: boolean;
  attributions: string[];
  projection: ProjectionType | null;
  /** Whether the style can be drawn in another projection: its own puts its
   * features on the Earth. */
  projectionOverridable: boolean;
  /** Whether roll or FOV differs from defaults (drives Camera instrument badge). */
  cameraAdjusted: boolean;
  mapSize: [number, number];
  ratio: number;
  gallery: Gallery | null;
  app: AppSnapshot | null;
  hover: MapPopup | null;
  compare: boolean;
  capDrapeMemory: boolean;
  telemetryEnabled: boolean;
  initialShowcaseId: string | null;
  fixedViewport: boolean;
  /** Incremented on each confirmed primary single-tap on the map canvas. */
  mapTapCount: number;
}

export interface BridgeActions {
  selectShowcase(id: string | null): void;
  edit(control: ControlEdit): void;
  clearPopup(): void;
  setProjection(projection: ProjectionType | null): void;
  selectStyle(style: Style): void;
  /** Loads a style from a URL or catalog key; returns `false` if invalid. */
  selectStyleUrl(url: string): boolean;
  saveCurrentCustomStyle(): void;
  removeSavedStyle(url: string): void;
  setCustomStyleDark(url: string, dark: boolean): void;
  /** Returns a shareable URL reflecting the latest camera and view state. */
  getShareUrl(): string;
  zoomBy(delta: number): void;
  resetNorth(): void;
  setCompare(on: boolean): void;
  setCapDrapeMemory(on: boolean): void;
  setTelemetry(on: boolean): void;
  switchBackend(): void;
  getPreviewModule(): Promise<WebAssembly.Module>;
  getPreviewConfig(): {
    backend: Backend;
    tileWorkers: number;
    fallbackFontFaces: string | null;
    localIdeographs: boolean;
  };
}

export const MAX_SAMPLES = 120;
export const SPARKLINE_SAMPLES = 28;
export const FALLBACK_BUDGET_MS = 1000 / 60;
export const HITCH_BUDGET_FACTOR = 1.5;
export const FALLBACK_HITCH_MS = 25;

// Flush batched frame timing samples to React at ~4 Hz (250 ms), aligned with
// map-worker's stats cadence so continuous 60–120 Hz drags trigger at most one
// TelemetryStrip commit per interval.
const TELEMETRY_FLUSH_MS = 250;

// Shared throttle interval for React-driven live camera sliders (Camera popover)
// so multiple mounted sliders coalesce into a single commit at ~16 Hz.
const CAMERA_THROTTLE_MS = 60;

// Collect enough main-thread animation frame intervals to determine the
// display's refresh budget, then stop probing until telemetry re-enables or
// display density changes.
const REFRESH_PROBE_SAMPLES = 24;
const REFRESH_PROBE_TIMEOUT_MS = 1000;

function percentile(sorted: readonly number[], p: number): number | null {
  if (sorted.length === 0) return null;
  const idx = Math.min(sorted.length - 1, Math.floor(p * sorted.length));
  return sorted[idx] ?? null;
}

/**
 * Interval threshold (ms) above which a frame is counted as a hitch (missed
 * refresh): 1.5x the display refresh budget once known, or 25 ms (~1.5x 60 Hz)
 * before the refresh probe completes.
 */
export function hitchThresholdMs(budgetMs: number | null): number {
  return budgetMs !== null && budgetMs > 0
    ? budgetMs * HITCH_BUDGET_FACTOR
    : FALLBACK_HITCH_MS;
}

export function isHitchSample(
  sample: FrameSample,
  budgetMs: number | null,
): boolean {
  return sample.interval > hitchThresholdMs(budgetMs);
}

/**
 * Computes a readable Y-axis ceiling (ms) for a window of frame samples so
 * the budget line, CPU phase stacks, and hitch spikes all remain legible
 * without a single extreme outlier squashing the rest of the window.
 */
export function computeChartScale(
  samples: readonly FrameSample[],
  budgetMs: number | null,
): number {
  const refBudget =
    budgetMs !== null && budgetMs > 0 ? budgetMs : FALLBACK_BUDGET_MS;
  const minScale = refBudget * HITCH_BUDGET_FACTOR;
  if (samples.length === 0) return minScale;

  let rawMax = 0;
  const heights: number[] = [];
  for (const s of samples) {
    let cpu = 0;
    for (const p of s.phases) cpu += p;
    const h = Math.max(s.interval, cpu);
    heights.push(h);
    if (h > rawMax) rawMax = h;
  }
  heights.sort((a, b) => a - b);
  const p95 = percentile(heights, 0.95) ?? rawMax;
  const outlierCap = Math.max(refBudget * 4, p95 * 1.25);
  return Math.max(minScale, Math.min(rawMax, outlierCap));
}

// Animation frames in a row are one or more refresh intervals apart (more when
// the thread was busy), so the shortest intervals are each one refresh
// interval, give or take the jitter of when a frame starts. Their median is
// the display's refresh interval; a frame that skipped a refresh is at least
// half an interval longer.
function refreshInterval(intervals: number[]): number | null {
  const sorted = intervals.toSorted((a, b) => a - b);
  const short = sorted[Math.floor(sorted.length * 0.1)];
  if (short === undefined) return null;
  const single = sorted.filter((i) => i < short * 1.5);
  const median = single[Math.floor(single.length / 2)];
  return median === undefined ? null : Math.round(median * 10) / 10;
}

function isCameraAdjusted(full: CameraFull): boolean {
  return Math.abs(full[5]) >= 0.05 || Math.abs(full[6] - DEFAULT_FOV) >= 0.05;
}

const EMPTY_TELEMETRY: TelemetryState = {
  enabled: false,
  fps: null,
  frameMs: null,
  budgetMs: null,
  p95IntervalMs: null,
  maxIntervalMs: null,
  hitchCount: 0,
  recentHitchCount: 0,
  stats: null,
  samples: [],
};

export class MapBridge {
  private state: BridgeState;
  private cameraState: CameraSnapshot;
  private telemetry: TelemetryState = EMPTY_TELEMETRY;
  private listeners = new Set<() => void>();
  private cameraListeners = new Set<(camera: CameraSnapshot) => void>();
  private throttledCameraListeners = new Set<() => void>();
  private telemetryListeners = new Set<() => void>();
  readonly actions: BridgeActions;

  // Shared throttled camera snapshot for React subscribers (e.g. live sliders).
  private throttledCameraState: CameraSnapshot;
  private lastThrottledCameraEmit = -Infinity;
  private throttledCameraTimer: ReturnType<typeof setTimeout> | null = null;

  // Batched telemetry state: samples accumulate in-place and commit to React
  // on TELEMETRY_FLUSH_MS intervals or alongside periodic stats reports.
  private sampleBuffer: FrameSample[] = [];
  private latestStats: DebugStats | null = null;
  private latestBudgetMs: number | null = null;
  private telemetryDirty = false;
  private telemetryTimer: ReturnType<typeof setTimeout> | null = null;

  // The frame budget comes from this thread's animation frames rather than
  // the map's: the map's worker reports only the frames it drew, so a map
  // that keeps missing refreshes would read as a slower display. It runs only
  // once until REFRESH_PROBE_SAMPLES intervals are collected, so continuous
  // drags run no main-thread rAF loop.
  private refreshes: number[] = [];
  private refreshProbe: number | null = null;
  private lastRefresh: number | null = null;
  private probeUntil = 0;
  private refreshProbed = false;

  constructor(
    initial: BridgeState,
    initialCamera: CameraSnapshot,
    actions: BridgeActions,
  ) {
    this.state = {
      ...initial,
      cameraAdjusted: isCameraAdjusted(initialCamera.cameraFull),
    };
    this.cameraState = initialCamera;
    this.throttledCameraState = initialCamera;
    if (initial.telemetryEnabled) {
      this.telemetry = { ...EMPTY_TELEMETRY, enabled: true };
    }
    this.actions = actions;
  }

  subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  };

  getSnapshot = (): BridgeState => this.state;

  subscribeCamera = (
    listener: (camera: CameraSnapshot) => void,
  ): (() => void) => {
    this.cameraListeners.add(listener);
    return () => this.cameraListeners.delete(listener);
  };

  getCameraSnapshot = (): CameraSnapshot => this.cameraState;

  subscribeCameraThrottled = (listener: () => void): (() => void) => {
    this.throttledCameraListeners.add(listener);
    if (this.throttledCameraListeners.size === 1) {
      this.throttledCameraState = this.cameraState;
    }
    return () => {
      this.throttledCameraListeners.delete(listener);
      if (
        this.throttledCameraListeners.size === 0 &&
        this.throttledCameraTimer !== null
      ) {
        clearTimeout(this.throttledCameraTimer);
        this.throttledCameraTimer = null;
      }
    };
  };

  getThrottledCameraSnapshot = (): CameraSnapshot =>
    this.throttledCameraListeners.size > 0
      ? this.throttledCameraState
      : this.cameraState;

  private emitThrottledCamera() {
    if (this.throttledCameraTimer !== null) {
      clearTimeout(this.throttledCameraTimer);
      this.throttledCameraTimer = null;
    }
    if (this.throttledCameraState === this.cameraState) return;
    this.throttledCameraState = this.cameraState;
    this.lastThrottledCameraEmit = performance.now();
    for (const listener of this.throttledCameraListeners) listener();
  }

  subscribeTelemetry = (listener: () => void): (() => void) => {
    this.telemetryListeners.add(listener);
    return () => this.telemetryListeners.delete(listener);
  };

  getTelemetrySnapshot = (): TelemetryState => this.telemetry;

  update(patch: Partial<BridgeState>) {
    const prevTheme = this.state.theme;
    this.state = { ...this.state, ...patch };
    if (this.state.theme !== prevTheme && typeof document !== "undefined") {
      document.documentElement.dataset.theme = this.state.theme;
    }
    for (const listener of this.listeners) listener();
  }

  setCamera(
    camera: Camera,
    cameraFull: CameraFull,
    northDirection: NorthDirection,
  ) {
    this.cameraState = { camera, cameraFull, northDirection };
    const adjusted = isCameraAdjusted(cameraFull);
    if (adjusted !== this.state.cameraAdjusted) {
      this.update({ cameraAdjusted: adjusted });
    }
    for (const listener of this.cameraListeners) listener(this.cameraState);
    if (this.throttledCameraListeners.size > 0) {
      const elapsed = performance.now() - this.lastThrottledCameraEmit;
      if (elapsed >= CAMERA_THROTTLE_MS && this.throttledCameraTimer === null) {
        this.emitThrottledCamera();
      } else {
        this.throttledCameraTimer ??= setTimeout(
          () => {
            this.throttledCameraTimer = null;
            this.emitThrottledCamera();
          },
          Math.max(0, CAMERA_THROTTLE_MS - elapsed),
        );
      }
    }
  }

  notifyMapTap() {
    this.update({ mapTapCount: this.state.mapTapCount + 1 });
  }

  pushSample(sample: FrameSample) {
    this.pushSamples([sample]);
  }

  pushSamples(samples: FrameSample[]) {
    if (!this.telemetry.enabled || samples.length === 0) return;
    for (const sample of samples) {
      if (this.sampleBuffer.length >= MAX_SAMPLES) this.sampleBuffer.shift();
      this.sampleBuffer.push(sample);
    }
    this.telemetryDirty = true;
    this.telemetryTimer ??= setTimeout(() => {
      this.telemetryTimer = null;
      this.flushTelemetry();
    }, TELEMETRY_FLUSH_MS);
    if (
      !this.refreshProbed &&
      this.refreshProbe === null &&
      typeof requestAnimationFrame === "function"
    ) {
      this.probeUntil = performance.now() + REFRESH_PROBE_TIMEOUT_MS;
      this.refreshProbe = requestAnimationFrame(this.onRefresh);
    }
  }

  flushTelemetry() {
    if (this.telemetryTimer !== null) {
      clearTimeout(this.telemetryTimer);
      this.telemetryTimer = null;
    }
    if (!this.telemetryDirty || !this.telemetry.enabled) return;
    this.telemetryDirty = false;
    const count = this.sampleBuffer.length;
    let fps: number | null = null;
    let frameMs: number | null = null;
    let p95IntervalMs: number | null = null;
    let maxIntervalMs: number | null = null;
    let hitchCount = 0;
    let recentHitchCount = 0;
    if (count > 0) {
      const start = Math.max(0, count - 24);
      let intervalSum = 0;
      for (let i = start; i < count; i++) {
        intervalSum += this.sampleBuffer[i]!.interval;
      }
      const avgInterval = intervalSum / (count - start);
      fps = avgInterval > 0 ? Math.round(1000 / avgInterval) : null;
      const latest = this.sampleBuffer[count - 1]!;
      let total = 0;
      for (const p of latest.phases) total += p;
      frameMs = total;

      const threshold = hitchThresholdMs(this.latestBudgetMs);
      const recentStart = Math.max(0, count - SPARKLINE_SAMPLES);
      const sortedIntervals: number[] = [];
      for (let i = 0; i < count; i++) {
        const interval = this.sampleBuffer[i]!.interval;
        sortedIntervals.push(interval);
        if (interval > threshold) {
          hitchCount++;
          if (i >= recentStart) recentHitchCount++;
        }
      }
      sortedIntervals.sort((a, b) => a - b);
      p95IntervalMs = percentile(sortedIntervals, 0.95);
      maxIntervalMs = sortedIntervals[count - 1] ?? null;
    }
    this.telemetry = {
      enabled: true,
      fps,
      frameMs,
      budgetMs: this.latestBudgetMs,
      p95IntervalMs,
      maxIntervalMs,
      hitchCount,
      recentHitchCount,
      stats: this.latestStats,
      samples: this.sampleBuffer.slice(),
    };
    for (const listener of this.telemetryListeners) listener();
  }

  private onRefresh = (time: number) => {
    if (this.lastRefresh !== null) {
      this.refreshes.push(time - this.lastRefresh);
    }
    const done =
      this.refreshes.length >= REFRESH_PROBE_SAMPLES || time >= this.probeUntil;
    if (!done) {
      this.lastRefresh = time;
      this.refreshProbe = requestAnimationFrame(this.onRefresh);
      return;
    }
    this.lastRefresh = null;
    this.refreshProbe = null;
    if (this.refreshes.length >= 2) {
      this.refreshProbed = true;
      const budgetMs = refreshInterval(this.refreshes);
      if (budgetMs !== this.latestBudgetMs) {
        this.latestBudgetMs = budgetMs;
        this.telemetryDirty = true;
        this.flushTelemetry();
      }
    }
  };

  resetRefreshProbe() {
    if (this.refreshProbe !== null) cancelAnimationFrame(this.refreshProbe);
    this.refreshProbe = null;
    this.lastRefresh = null;
    this.refreshes = [];
    this.refreshProbed = false;
  }

  setStats(stats: DebugStats) {
    if (!this.telemetry.enabled) return;
    this.latestStats = stats;
    this.telemetryDirty = true;
    // Commit stats immediately alongside any buffered samples so both update
    // together without triggering separate React renders.
    this.flushTelemetry();
  }

  setTelemetryEnabled(enabled: boolean) {
    if (this.telemetryTimer !== null) {
      clearTimeout(this.telemetryTimer);
      this.telemetryTimer = null;
    }
    this.telemetryDirty = false;
    if (!enabled) {
      this.resetRefreshProbe();
      this.sampleBuffer = [];
      this.latestStats = null;
      this.latestBudgetMs = null;
      this.telemetry = EMPTY_TELEMETRY;
    } else if (!this.telemetry.enabled) {
      this.resetRefreshProbe();
      this.telemetry = { ...EMPTY_TELEMETRY, enabled: true };
    }
    for (const listener of this.telemetryListeners) listener();
    if (this.state.telemetryEnabled !== enabled) {
      this.update({ telemetryEnabled: enabled });
    }
  }
}
