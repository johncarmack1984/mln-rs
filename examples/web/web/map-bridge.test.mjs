import assert from "node:assert/strict";
import { test } from "node:test";

import {
  computeChartScale,
  FALLBACK_HITCH_MS,
  hitchThresholdMs,
  isHitchSample,
  MapBridge,
  SPARKLINE_SAMPLES,
} from "./map-bridge.ts";
import { DEFAULT_FOV } from "./url-state.ts";

function createTestBridge(telemetryEnabled = false) {
  const initialCamera = [52.37, 4.89, 13, 0, 0];
  const initialFull = [52.37, 4.89, 13, 0, 0, 0, DEFAULT_FOV];
  return new MapBridge(
    {
      theme: "light",
      backend: "webgpu",
      canSwitchBackend: false,
      webgpuUnavailableReason: null,
      styleKey: "liberty",
      styleUrl: null,
      styleName: "Liberty",
      savedStyles: [],
      customStyleDark: false,
      attributions: [],
      projection: null,
      projectionOverridable: true,
      cameraAdjusted: false,
      mapSize: [1024, 768],
      ratio: 2,
      gallery: null,
      app: null,
      hover: null,
      compare: false,
      capDrapeMemory: false,
      telemetryEnabled,
      initialShowcaseId: null,
      fixedViewport: false,
      mapTapCount: 0,
    },
    {
      camera: initialCamera,
      cameraFull: initialFull,
      northDirection: { kind: "angle", degrees: 0 },
    },
    /** @type {any} */ ({}),
  );
}

test("setCamera notifies camera subscribers without re-rendering shell unless roll/fov badge flips", () => {
  const bridge = createTestBridge();
  let shellNotifications = 0;
  let cameraNotifications = 0;
  bridge.subscribe(() => shellNotifications++);
  bridge.subscribeCamera(() => cameraNotifications++);

  // Normal pan/rotate/pitch updates must not trigger full shell updates.
  for (let i = 1; i <= 10; i++) {
    bridge.setCamera(
      [52.37 + i * 0.001, 4.89, 13, i * 10, i * 4],
      [52.37 + i * 0.001, 4.89, 13, i * 10, i * 4, 0, DEFAULT_FOV],
      { kind: "angle", degrees: -i * 10 },
    );
  }
  assert.equal(cameraNotifications, 10);
  assert.equal(shellNotifications, 0);
  assert.equal(bridge.getSnapshot().cameraAdjusted, false);

  // Adjusting roll past the 0.05 threshold flips cameraAdjusted once.
  bridge.setCamera(
    [52.38, 4.89, 13, 100, 40],
    [52.38, 4.89, 13, 100, 40, 15, DEFAULT_FOV],
    { kind: "angle", degrees: -100 },
  );
  assert.equal(shellNotifications, 1);
  assert.equal(bridge.getSnapshot().cameraAdjusted, true);

  // Further roll adjustments stay adjusted without notifying shell again.
  bridge.setCamera(
    [52.38, 4.89, 13, 100, 40],
    [52.38, 4.89, 13, 100, 40, 20, DEFAULT_FOV],
    { kind: "angle", degrees: -100 },
  );
  assert.equal(shellNotifications, 1);
});

test("pushSamples batches frame samples and commits alongside setStats without shell re-renders", () => {
  const bridge = createTestBridge(true);
  let shellNotifications = 0;
  let telemetryNotifications = 0;
  bridge.subscribe(() => shellNotifications++);
  bridge.subscribeTelemetry(() => telemetryNotifications++);

  bridge.pushSamples([
    { interval: 10, phases: [1, 0.5, 0.2] },
    { interval: 10, phases: [1.5, 0.5, 0.5] },
  ]);
  // Buffered until flush timer or stats arrival.
  assert.equal(telemetryNotifications, 0);
  assert.equal(shellNotifications, 0);

  bridge.setStats({
    drawCalls: 120,
    memory: 16_000_000,
    gpuMemory: 64_000_000,
    pending: 0,
    requests: 42,
    loadedMs: 500,
  });
  // Stats and buffered samples commit together in one telemetry notification.
  assert.equal(telemetryNotifications, 1);
  assert.equal(shellNotifications, 0);

  const snap = bridge.getTelemetrySnapshot();
  assert.equal(snap.samples.length, 2);
  assert.equal(snap.fps, 100);
  assert.equal(snap.frameMs, 2.5);
  assert.equal(snap.stats?.drawCalls, 120);

  // Clean up any timers via disabling telemetry.
  bridge.setTelemetryEnabled(false);
});

test("subscribeCameraThrottled coalesces rapid camera updates and flushes trailing state", (t) => {
  let now = 1000;
  t.mock.timers.enable({ apis: ["setTimeout"] });
  t.mock.method(performance, "now", () => now);

  const bridge = createTestBridge();
  let throttledNotifications = 0;
  const unsub = bridge.subscribeCameraThrottled(() => throttledNotifications++);

  const advance = (ms) => {
    now += ms;
    t.mock.timers.tick(ms);
  };

  for (let i = 1; i <= 20; i++) {
    if (i > 1) advance(2);
    bridge.setCamera(
      [52.37, 4.89, 13, i * 5, 0],
      [52.37, 4.89, 13, i * 5, 0, 0, DEFAULT_FOV],
      { kind: "angle", degrees: -i * 5 },
    );
  }
  // Leading emission fires once immediately; updates within the 60 ms window
  // (38 ms elapsed) coalesce into a single trailing timer.
  assert.equal(throttledNotifications, 1);
  assert.equal(bridge.getThrottledCameraSnapshot().camera[3], 5);

  advance(21);
  assert.equal(throttledNotifications, 1);

  advance(1);
  assert.equal(throttledNotifications, 2);
  assert.equal(bridge.getThrottledCameraSnapshot().camera[3], 100);

  unsub();
});

test("hitch metrics track p95, worst interval, and window-scoped hitch counts", () => {
  const bridge = createTestBridge(true);
  const samples = [];
  for (let i = 0; i < 40; i++) {
    // Two hitches early (outside the 28-frame sparkline window) and one recent hitch.
    const interval = i === 2 ? 52 : i === 5 ? 38 : i === 35 ? 44 : 16.7;
    samples.push({ interval, phases: [1.1, 0.4, 0.2] });
  }
  bridge.pushSamples(samples);
  bridge.flushTelemetry();

  const snap = bridge.getTelemetrySnapshot();
  assert.equal(snap.hitchCount, 3);
  assert.equal(snap.recentHitchCount, 1);
  assert.equal(snap.maxIntervalMs, 52);
  assert.equal(snap.p95IntervalMs, 44);

  // Pushing a full sparkline of smooth frames clears recentHitchCount while
  // keeping the earlier hitches in the 120-sample popover window.
  const smooth = Array.from({ length: SPARKLINE_SAMPLES }, () => ({
    interval: 16.7,
    phases: [1.0, 0.3, 0.1],
  }));
  bridge.pushSamples(smooth);
  bridge.flushTelemetry();

  const afterSmooth = bridge.getTelemetrySnapshot();
  assert.equal(afterSmooth.recentHitchCount, 0);
  assert.equal(afterSmooth.hitchCount, 3);
  assert.equal(afterSmooth.maxIntervalMs, 52);

  bridge.setTelemetryEnabled(false);
});

test("refresh probe recomputes hitch counts against the display's real refresh budget", (t) => {
  let now = 1000;
  let nextRafId = 1;
  /** @type {Map<number, (time: number) => void>} */
  const rafQueue = new Map();
  const prevRaf = globalThis.requestAnimationFrame;
  const prevCancelRaf = globalThis.cancelAnimationFrame;
  globalThis.requestAnimationFrame = (cb) => {
    const id = nextRafId++;
    rafQueue.set(id, cb);
    return id;
  };
  globalThis.cancelAnimationFrame = (id) => {
    rafQueue.delete(id);
  };
  t.after(() => {
    globalThis.requestAnimationFrame = prevRaf;
    globalThis.cancelAnimationFrame = prevCancelRaf;
  });
  t.mock.timers.enable({ apis: ["setTimeout"] });
  t.mock.method(performance, "now", () => now);

  const bridge = createTestBridge(true);
  // Before the probe finishes, 16.7 ms is below the 25 ms fallback threshold.
  bridge.pushSamples([
    { interval: 8.3, phases: [1, 0.3, 0.1] },
    { interval: 16.7, phases: [1, 0.3, 0.1] },
    { interval: 16.7, phases: [1, 0.3, 0.1] },
  ]);
  bridge.flushTelemetry();
  assert.equal(bridge.getTelemetrySnapshot().budgetMs, null);
  assert.equal(bridge.getTelemetrySnapshot().hitchCount, 0);

  // Drive a deterministic 120 Hz (8.33 ms) refresh probe.
  for (let i = 0; i < 25; i++) {
    const callbacks = [...rafQueue.values()];
    rafQueue.clear();
    for (const cb of callbacks) cb(now);
    now += 1000 / 120;
  }

  const snap = bridge.getTelemetrySnapshot();
  assert.equal(snap.budgetMs, 8.3);
  // At 8.3 ms budget (12.45 ms threshold), the two 16.7 ms frames are hitches.
  assert.equal(snap.hitchCount, 2);
  assert.equal(snap.recentHitchCount, 2);

  bridge.setTelemetryEnabled(false);
});

test("hitchThresholdMs and computeChartScale keep normal frames and hitches legible", () => {
  assert.equal(hitchThresholdMs(null), FALLBACK_HITCH_MS);
  assert.equal(hitchThresholdMs(16.7), 16.7 * 1.5);
  assert.equal(isHitchSample({ interval: 26, phases: [1, 0, 0] }, null), true);
  assert.equal(
    isHitchSample({ interval: 16.7, phases: [1, 0, 0] }, 16.7),
    false,
  );
  assert.equal(isHitchSample({ interval: 16.7, phases: [1, 0, 0] }, 8.3), true);

  // Smooth 60 Hz window keeps headroom above the 16.7 ms budget line.
  const smooth = Array.from({ length: 30 }, () => ({
    interval: 16.7,
    phases: [1.2, 0.4, 0.2],
  }));
  assert.equal(computeChartScale(smooth, 16.7), 16.7 * 1.5);

  // Moderate 50 ms hitch scales cleanly to 50 ms without clipping.
  const withModerateHitch = [
    ...smooth,
    { interval: 50, phases: [1.2, 0.4, 0.2] },
  ];
  assert.equal(computeChartScale(withModerateHitch, 16.7), 50);

  // A single 500 ms cold spike is capped so normal frames and 35 ms hitches stay readable.
  const withColdSpike = [
    ...smooth,
    { interval: 35, phases: [1.2, 0.4, 0.2] },
    { interval: 500, phases: [1.2, 0.4, 0.2] },
  ];
  const capped = computeChartScale(withColdSpike, 16.7);
  assert.ok(
    capped >= 66 && capped <= 67,
    `expected ~66.8 ms cap, got ${capped}`,
  );

  // Sustained slow frames (every frame 100 ms) scale up to 100 ms.
  const sustainedSlow = Array.from({ length: 30 }, () => ({
    interval: 100,
    phases: [40, 20, 10],
  }));
  assert.equal(computeChartScale(sustainedSlow, 16.7), 100);
});
