// The access token lives in memory only; the refresh token is an httpOnly cookie we never see.

let accessToken: string | null = null;
let refreshing: Promise<boolean> | null = null;
let onSignedOut: () => void = () => {};

export class ApiError extends Error {
  constructor(
    readonly status: number,
    message: string,
  ) {
    super(message);
  }
}

export const setSignedOutHandler = (handler: () => void) => {
  onSignedOut = handler;
};

async function requestRefresh(): Promise<boolean> {
  const response = await fetch("/api/core/auth/refresh", { method: "POST" });
  if (!response.ok) {
    accessToken = null;
    if (response.status === 401) return false;
    throw new ApiError(response.status, await errorText(response));
  }
  accessToken = (await response.json()).access_token;
  return true;
}

/** One refresh at a time, across tabs too: a rotated token used twice signs the user out. */
export function refresh(): Promise<boolean> {
  refreshing ??= (async () =>
    "locks" in navigator
      ? await navigator.locks.request("prizma-refresh", requestRefresh)
      : await requestRefresh())().finally(() => {
    refreshing = null;
  });
  return refreshing;
}

export async function errorText(response: Response): Promise<string> {
  try {
    const { detail } = await response.json();
    if (typeof detail === "string") return detail;
    if (Array.isArray(detail) && detail[0]?.msg) return String(detail[0].msg);
  } catch {
    // Not JSON: an error page from the proxy.
  }
  if (response.status === 413) return "This file is too large. The limit is 50 MB.";
  if (response.status === 429) return "Too many attempts. Wait a minute, then try again.";
  return "The server did not answer. Try again in a moment.";
}

async function send(path: string, init: RequestInit): Promise<Response> {
  const headers = new Headers(init.headers);
  if (accessToken) headers.set("Authorization", `Bearer ${accessToken}`);
  try {
    return await fetch(`/api${path}`, { ...init, headers });
  } catch (error) {
    if ((error as Error).name === "AbortError") throw error;
    throw new ApiError(0, "No connection to Prizma. Check your network, then try again.");
  }
}

async function request(path: string, init: RequestInit = {}): Promise<Response> {
  let response = await send(path, init);
  if (response.status === 401 && !path.startsWith("/core/auth/log")) {
    if (await refresh()) response = await send(path, init);
    else onSignedOut();
  }
  if (!response.ok) throw new ApiError(response.status, await errorText(response));
  return response;
}

const json = (method: string, body?: unknown): RequestInit => ({
  method,
  ...(body === undefined
    ? {}
    : { body: JSON.stringify(body), headers: { "Content-Type": "application/json" } }),
});

export const api = {
  get: async <T>(path: string, signal?: AbortSignal): Promise<T> =>
    (await request(path, { signal })).json(),
  /** Server-sent events, read with fetch: EventSource cannot send the token. Resolves when the
   * stream ends. */
  events: async (path: string, signal: AbortSignal, heard: () => void): Promise<void> => {
    const response = await request(path, { signal });
    if (!response.headers.get("Content-Type")?.startsWith("text/event-stream")) return;
    const reader = response.body!.pipeThrough(new TextDecoderStream()).getReader();
    for (let rest = ""; ; ) {
      const { done, value } = await reader.read();
      if (done) return;
      const events = (rest + value).split("\n\n");
      rest = events.pop()!;
      if (events.some((e) => e.startsWith("event: change"))) heard();
    }
  },
  text: async (path: string): Promise<string> => (await request(path)).text(),
  post: async <T>(path: string, body?: unknown): Promise<T> =>
    (await request(path, json("POST", body))).json(),
  /** A POST that answers nothing. */
  send: async (path: string): Promise<void> => {
    await request(path, json("POST"));
  },
  /** A file with an expired token is refused before it is received, which a browser can report as
   * a lost connection. A small request first renews the token. */
  upload: async <T>(path: string, form: FormData): Promise<T> => {
    await request("/core/auth/me");
    return (await request(path, { method: "POST", body: form })).json();
  },
  remove: async (path: string, body?: unknown): Promise<void> => {
    await request(path, json("DELETE", body));
  },
};

export async function signIn(email: string, password: string): Promise<void> {
  const token = await api.post<{ access_token: string }>("/core/auth/login", { email, password });
  accessToken = token.access_token;
}

export async function signOut(): Promise<void> {
  try {
    await request("/core/auth/logout", { method: "POST" });
  } finally {
    accessToken = null;
    onSignedOut();
  }
}
