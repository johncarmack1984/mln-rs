import assert from "node:assert/strict";
import { test } from "node:test";

import {
  unsupportedBackendMessage,
  webgpuUnavailableReason,
} from "./backend.ts";

test("webgpuUnavailableReason explains insecure context when navigator.gpu is absent", () => {
  assert.equal(
    webgpuUnavailableReason(false, false),
    "WebGPU requires HTTPS or localhost",
  );
  assert.equal(webgpuUnavailableReason(true, false), null);
  assert.equal(webgpuUnavailableReason(true, true), null);
  assert.equal(webgpuUnavailableReason(false, true), null);
});

test("unsupportedBackendMessage appends the secure-context hint when present", () => {
  const reason = webgpuUnavailableReason(false, false);
  assert.equal(
    unsupportedBackendMessage("webgpu", "no adapter", reason),
    "this browser has neither WebGPU nor WebGL2 for the map to draw with (no adapter; WebGPU requires HTTPS or localhost)",
  );
  assert.equal(
    unsupportedBackendMessage("webgl2", "no context", reason),
    "this browser has neither WebGPU nor WebGL2 for the map to draw with (no context; WebGPU requires HTTPS or localhost)",
  );
  assert.equal(
    unsupportedBackendMessage("webgpu", "no adapter", null),
    "this browser has neither WebGPU nor WebGL2 for the map to draw with (no adapter)",
  );
});
