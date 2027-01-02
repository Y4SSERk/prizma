import { afterEach, beforeEach, expect, it, vi } from "vitest";

const reply = (status: number, body: unknown = {}) =>
  new Response(JSON.stringify(body), { status });

let api: typeof import("./api");
let calls: [string, RequestInit][];
let answer: (path: string, init: RequestInit) => Response;

beforeEach(async () => {
  vi.resetModules();
  calls = [];
  vi.stubGlobal("navigator", {});
  vi.stubGlobal("fetch", async (path: string, init: RequestInit = {}) => {
    calls.push([path, init]);
    return answer(path, init);
  });
  api = await import("./api");
});
afterEach(() => vi.unstubAllGlobals());

const bearer = (init: RequestInit) => new Headers(init.headers).get("Authorization");

it("refreshes once for several expired calls, then repeats them", async () => {
  answer = (path, init) =>
    path.endsWith("/auth/refresh")
      ? reply(200, { access_token: "new" })
      : bearer(init) === "Bearer new"
        ? reply(200, { ok: true })
        : reply(401);
  const results = await Promise.all([api.api.get("/core/a"), api.api.get("/core/b")]);
  expect(results).toEqual([{ ok: true }, { ok: true }]);
  // A second refresh with the same cookie would look like a stolen token to the server.
  expect(calls.filter(([path]) => path.endsWith("/auth/refresh"))).toHaveLength(1);
});

it("signs out when the refresh token is refused", async () => {
  answer = () => reply(401, { detail: "Invalid refresh token" });
  const signedOut = vi.fn();
  api.setSignedOutHandler(signedOut);
  await expect(api.api.get("/core/a")).rejects.toMatchObject({ status: 401 });
  expect(signedOut).toHaveBeenCalledOnce();
});

it("does not refresh after a wrong password", async () => {
  answer = () => reply(401, { detail: "Invalid email or password" });
  await expect(api.signIn("a@b.co", "x")).rejects.toThrow("Invalid email or password");
  expect(calls).toHaveLength(1);
});

it("gives readable errors for proxy pages and validation errors", async () => {
  expect(await api.errorText(new Response("<html>", { status: 429 }))).toMatch(/Wait a minute/);
  expect(await api.errorText(reply(422, { detail: [{ msg: "Too short" }] }))).toBe("Too short");
  expect(await api.errorText(new Response("", { status: 502 }))).toMatch(/Try again/);
});

it("renews the sign-in before it sends a file", async () => {
  answer = (path, init) =>
    path.endsWith("/auth/refresh")
      ? reply(200, { access_token: "new" })
      : bearer(init) === "Bearer new"
        ? reply(200, { job_id: "1" })
        : reply(401);
  expect(await api.api.upload("/content/courses", new FormData())).toEqual({ job_id: "1" });
  const uploads = calls.filter(([path]) => path.endsWith("/courses"));
  expect(uploads.map(([, init]) => bearer(init))).toEqual(["Bearer new"]); // sent once
});
