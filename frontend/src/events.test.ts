import { afterEach, expect, it, vi } from "vitest";
import { api } from "./api";

const streamOf = (...parts: string[]) =>
  new Response(
    new ReadableStream({
      start(out) {
        for (const part of parts) out.enqueue(new TextEncoder().encode(part));
        out.close();
      },
    }),
    { headers: { "Content-Type": "text/event-stream; charset=utf-8" } },
  );

afterEach(() => vi.unstubAllGlobals());

it("hears each change, however the network cuts the stream, and ignores heartbeats", async () => {
  const parts = ["event: change\nda", "ta:\n\n: waiting\n", "\nevent: change\ndata:\n\n", "event: ch"];
  vi.stubGlobal("fetch", () => Promise.resolve(streamOf(...parts)));
  const heard = vi.fn();
  await api.events("/content/courses/1/events", new AbortController().signal, heard);
  expect(heard).toHaveBeenCalledTimes(2);
});

it("hears nothing from an answer that is not a stream", async () => {
  vi.stubGlobal("fetch", () => Promise.resolve(new Response("{}")));
  const heard = vi.fn();
  await api.events("/content/courses/1/events", new AbortController().signal, heard);
  expect(heard).not.toHaveBeenCalled();
});
