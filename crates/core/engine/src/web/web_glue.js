// Shared browser async glue for mln-rs-engine: promise settlement, image
// decoding (VideoFrame + OffscreenCanvas readback), fetch transport, and
// DecompressionStream inflation.

export function settlePromise(promise, cb) {
  return promise.then(
    (v) => cb(true, v),
    (e) => cb(false, e),
  );
}

const PROBE =
  "iVBORw0KGgoAAAANSUhEUgAAAAQAAAAECAYAAACp8Z5+AAAAT0lEQVR42gFEALv/AAswVXqfxOkOM1h9osfsETYAW4Clyu8UOV6DqM3yFzxhhgCr0PUaP2SJrtP4HUJnjLHWAPsgRWqPtNn+I0htkrfcASYmMCAhKZAw6QAAAABJRU5ErkJggg==";
let exactFrame;
let readbackCanvas;
let readbackCtx;

async function readFrameRaw(bitmap) {
  const frame = new VideoFrame(bitmap, { timestamp: 0 });
  try {
    const { width, height } = bitmap;
    const format = frame.format ?? "";
    const bgr = format.startsWith("BGR");
    if (!bgr && !format.startsWith("RGB")) {
      throw new Error(`frame format ${format}`);
    }
    const data = new Uint8Array(width * height * 4);
    await frame.copyTo(data, { layout: [{ offset: 0, stride: width * 4 }] });
    const opaque = format.endsWith("X");
    if (bgr || opaque) {
      for (let i = 0; i < data.length; i += 4) {
        if (bgr) [data[i], data[i + 2]] = [data[i + 2], data[i]];
        if (opaque) data[i + 3] = 255;
      }
    }
    return data;
  } finally {
    frame.close();
  }
}

async function readFrame(bitmap) {
  exactFrame ??= createImageBitmap(
    new Blob([Uint8Array.from(atob(PROBE), (c) => c.charCodeAt(0))]),
    { premultiplyAlpha: "none", colorSpaceConversion: "none" },
  )
    .then((probe) => readFrameRaw(probe).finally(() => probe.close()))
    .then(
      (data) => data.every((v, i) => v === (11 + 37 * i) % 256),
      () => false,
    );
  return (await exactFrame)
    ? readFrameRaw(bitmap).catch(() => undefined)
    : undefined;
}

function readCanvas(bitmap) {
  const { width, height } = bitmap;
  if (!readbackCanvas) {
    readbackCanvas = new OffscreenCanvas(width, height);
    readbackCtx = readbackCanvas.getContext("2d", { willReadFrequently: true });
    if (!readbackCtx) throw new Error("no 2d context");
  } else if (
    readbackCanvas.width === width &&
    readbackCanvas.height === height
  ) {
    readbackCtx.clearRect(0, 0, width, height);
  } else {
    readbackCanvas.width = width;
    readbackCanvas.height = height;
  }
  readbackCtx.drawImage(bitmap, 0, 0);
  const d = readbackCtx.getImageData(0, 0, width, height).data;
  return new Uint8Array(d.buffer, d.byteOffset, d.byteLength);
}

export function decodeBitmap(bytes, premultiply) {
  const blob = new Blob([bytes]);
  return createImageBitmap(blob, {
    premultiplyAlpha: premultiply ? "premultiply" : "none",
    colorSpaceConversion: "none",
  });
}

export async function decodeStraight(bytes) {
  const bitmap = await decodeBitmap(bytes, false);
  try {
    const width = bitmap.width;
    const height = bitmap.height;
    const data = (await readFrame(bitmap)) ?? readCanvas(bitmap);
    return [width, height, data];
  } finally {
    bitmap.close();
  }
}

export async function decompressBytes(bytes, format) {
  const input = new Response(bytes);
  if (!input.body) throw new Error("decompression stream unavailable");
  const out = input.body.pipeThrough(new DecompressionStream(format));
  return new Uint8Array(await new Response(out).arrayBuffer());
}

export function startFetch(
  url,
  range,
  accept,
  extraHeaders,
  preload,
  revalidate,
  hasRange,
) {
  const controller =
    typeof AbortController !== "undefined" ? new AbortController() : null;
  const signal = controller?.signal;
  const send = (cache) => {
    const init = { signal, cache };
    const hasExtra = extraHeaders && extraHeaders.length > 0;
    if (range != null || accept != null || hasExtra) {
      const h = new Headers();
      if (range != null) h.set("Range", range);
      if (accept != null) h.set("Accept", accept);
      if (hasExtra) {
        for (let i = 0; i < extraHeaders.length; i += 2) {
          h.set(extraHeaders[i], extraHeaders[i + 1]);
        }
      }
      init.headers = h;
    }
    if (hasExtra) init.redirect = "manual";
    return fetch(url, init);
  };

  const promise = (async () => {
    let response = null;
    let stale = false;
    if (preload && range == null && !revalidate) {
      try {
        const p = preload(url);
        if (p instanceof Promise) {
          const r = await p;
          if (r instanceof Response) response = r;
        }
      } catch {
        // Preload failed; fall through to fetch.
      }
    }
    if (!response) {
      try {
        response = await send(revalidate ? "no-cache" : "default");
      } catch (err) {
        if (revalidate || signal?.aborted) {
          return [1, 0, false, null, err];
        }
        try {
          const cached = await send("force-cache");
          const cc = cached.headers.get("Cache-Control") ?? "";
          const mustCheck =
            /(?:^|[\s,])(?:must-revalidate|no-cache)(?=[\s,]|$)/i.test(cc);
          if ((range != null && cached.status !== 206) || mustCheck) {
            return [1, 0, false, null, err];
          }
          response = cached;
          stale = true;
        } catch {
          return [1, 0, false, null, err];
        }
      }
    }
    if (response.type === "opaqueredirect") {
      return [2];
    }
    if (hasRange && response.status === 200) {
      controller?.abort();
      return [3];
    }
    const headers = [];
    for (const [k, v] of response.headers) {
      headers.push(k, v);
    }
    try {
      const body = new Uint8Array(await response.arrayBuffer());
      return [0, response.status, stale, headers, body];
    } catch (err) {
      return [4, response.status, stale, headers, err];
    }
  })();

  return [controller, promise];
}

export function abortFetch(controller) {
  controller?.abort();
}
