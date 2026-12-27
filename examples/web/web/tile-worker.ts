// A nested Web Worker running tile workers: its own instance of the page's
// module, with its own memory. worker.ts and worker-webgl.ts start it, each on
// its build of the module. Sessions multiplex directly over `Worker.postMessage`
// (no transferred `MessagePort`s), so WebKit Networking process restarts cannot
// close the channel.
//
// A panic aborts the instance (wasm32-unknown-unknown can't unwind), and
// nothing may call into it after that. The worker then sends `{fatal: message}`
// instead of replies, with the message the panic hook left in `mlnPanic`
// (src/lib.rs), and the map stops.

import type {
  Bindings,
  CheckBindings,
  FromTileWorker,
  ToTileWorker,
} from "./protocol.ts";

/** Runs tile workers in this Web Worker, on a build of the module. */
export function serve({
  default: init,
  mlnWebServeTileWorker,
  mlnWebTileWorkerMessage,
  mlnWebSetOpeningHoursClock,
  panic_for_check,
}: Bindings<
  | "mlnWebServeTileWorker"
  | "mlnWebTileWorkerMessage"
  | "mlnWebSetOpeningHoursClock"
> &
  CheckBindings) {
  let ready: Promise<void> | null = null;
  let initialized = false;
  let dead: string | null = null;
  const pending: ToTileWorker[] = [];

  function fatal(error: unknown) {
    if (dead !== null) return;
    dead = self.mlnPanic ?? String(error);
    const activeJob = self.mlnActiveJob;
    self.mlnActiveJob = undefined;
    pending.length = 0;
    postMessage(
      (activeJob !== undefined
        ? { fatal: dead, activeJob }
        : { fatal: dead }) satisfies FromTileWorker,
    );
  }

  function call(f: () => void) {
    if (dead !== null) return;
    try {
      f();
    } catch (error) {
      fatal(error);
    }
  }

  // What throws outside `call`: the instance's work between requests, a
  // reply's image decode, the instance's start.
  addEventListener("error", (event) => fatal(event.error ?? event.message));
  addEventListener("unhandledrejection", (event) => fatal(event.reason));

  function handleMessage(data: ToTileWorker) {
    if (dead !== null) return;
    if (Array.isArray(data) || "ping" in data) {
      call(() => mlnWebTileWorkerMessage(data));
    } else if ("session" in data) {
      call(() => mlnWebServeTileWorker(data.session, data.dataCacheBytes));
    } else if (data.type === "syncClock") {
      call(() => mlnWebSetOpeningHoursClock(data.unixSeconds));
      if (dead === null) {
        postMessage({
          type: "clockAck",
          seq: data.seq,
        } satisfies FromTileWorker);
      }
    } else if (data.type === "panic") {
      const message = data.message;
      call(() => {
        if (!panic_for_check) {
          throw new Error("panic_for_check requires a gpu-check build");
        }
        panic_for_check(message);
      });
    }
  }

  onmessage = ({ data }: MessageEvent<ToTileWorker>) => {
    if (dead !== null) {
      postMessage({ fatal: dead } satisfies FromTileWorker);
      return;
    }
    if (initialized) {
      handleMessage(data);
      return;
    }
    pending.push(data);
    if (ready === null && !Array.isArray(data) && "module" in data) {
      ready = init({ module_or_path: data.module })
        .then(() => {
          if (dead !== null) return;
          initialized = true;
          for (const queued of pending.splice(0)) handleMessage(queued);
        })
        .catch(fatal);
    }
  };
}
