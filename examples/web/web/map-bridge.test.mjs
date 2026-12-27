import assert from "node:assert/strict";
import { test } from "node:test";

import { MapBridge } from "./map-bridge.ts";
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
