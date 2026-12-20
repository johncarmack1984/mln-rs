import assert from "node:assert/strict";
import { test } from "node:test";

class Video extends EventTarget {
  readyState = 2;
  currentTime = 0;
  requestVideoFrameCallback(show) {
    this.show = show;
    return 1;
  }
  async play() {}
  pause() {}
  append() {}
  cancelVideoFrameCallback() {}
  replaceChildren() {}
  load() {}
}

test("a busy worker gets only the latest frame, including a paused seek", async () => {
  const video = new Video();
  globalThis.HTMLVideoElement = Video;
  globalThis.HTMLMediaElement = { HAVE_CURRENT_DATA: 2 };
  globalThis.document = {
    createElement: (name) => (name === "video" ? video : {}),
  };
  globalThis.createImageBitmap = async () => ({});
  const { serveVideos } = await import("./video.ts");
  const times = [];
  const videos = serveVideos((message) => times.push(message.time));
  const control = (control) =>
    videos.handle({ type: "videoControl", id: 1, control });
  videos.handle({ type: "videoOpen", id: 1, urls: ["clip.mp4"] });
  for (let i = 0; i < 120; i++) {
    video.currentTime = i / 30;
    video.show();
    await Promise.resolve();
  }
  assert.deepEqual(times, [0]);
  control("pause");
  videos.handle({ type: "videoSeek", id: 1, seconds: 2 });
  video.dispatchEvent(new Event("seeked"));
  control("frameConsumed");
  await Promise.resolve();
  assert.deepEqual(times, [0, 2]);
  video.show();
  videos.closeAll();
  control("frameConsumed");
  await Promise.resolve();
  assert.deepEqual(times, [0, 2]);
});
