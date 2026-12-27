import type { Backend } from "./protocol.ts";

/** Why WebGPU is unavailable before probing an adapter, or `null` if unknown. */
export function webgpuUnavailableReason(
  isSecureContext: boolean,
  hasWebGpu: boolean,
): string | null {
  if (!hasWebGpu && !isSecureContext) {
    return "WebGPU requires HTTPS or localhost";
  }
  return null;
}

/** Formats the fatal banner when neither WebGPU nor WebGL 2 can draw. */
export function unsupportedBackendMessage(
  backend: Backend,
  detail: string,
  webgpuReason: string | null,
): string {
  const hint =
    webgpuReason && (backend === "webgpu" || !detail.includes(webgpuReason))
      ? `; ${webgpuReason}`
      : "";
  return `this browser has neither WebGPU nor WebGL2 for the map to draw with (${detail}${hint})`;
}
