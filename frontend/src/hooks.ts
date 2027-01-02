import { useCallback, useEffect, useRef, useState, useSyncExternalStore } from "react";
import { api, ApiError } from "./api";

const subscribe = (notify: () => void) => {
  window.addEventListener("popstate", notify);
  return () => window.removeEventListener("popstate", notify);
};

export const usePath = () => useSyncExternalStore(subscribe, () => location.pathname);

export function go(path: string, replace = false) {
  history[replace ? "replaceState" : "pushState"](null, "", path);
  window.dispatchEvent(new PopStateEvent("popstate"));
  window.scrollTo(0, 0);
}

export interface Loaded<T> {
  data: T | undefined;
  error: ApiError | undefined;
  reload: () => void;
}

const LIVE_CHECK = 30_000; // a slow poll stays underneath the live updates

/** Load on mount and when `key` changes; `again` returns the delay before the next poll. With
 * `events`, the server says when to load again and polling is only the fallback. */
export function useLoad<T>(
  key: string,
  load: (signal: AbortSignal) => Promise<T>,
  again?: (data: T) => number | null,
  events?: string,
): Loaded<T> {
  const [state, setState] = useState<{ key: string; data?: T; error?: ApiError }>({ key });
  const [turn, setTurn] = useState(0);
  const latest = useRef({ load, again });
  latest.current = { load, again };

  useEffect(() => {
    const abort = new AbortController();
    let timer: number | undefined;
    let failures = 0;
    let running = false;
    let missed = false; // something changed while a request was on its way
    let stream: AbortController | undefined;
    let live = false;

    const listen = () => {
      if (!events || stream) return;
      const own = (stream = new AbortController());
      const heard = () => {
        live = true;
        if (running) missed = true;
        else {
          window.clearTimeout(timer);
          void run();
        }
      };
      api
        .events(events, own.signal, heard)
        .catch(() => {})
        .finally(() => {
          if (stream !== own || abort.signal.aborted) return;
          // Ended or refused: poll, and try to listen again at the next answer.
          live = false;
          stream = undefined;
          if (!running) {
            window.clearTimeout(timer);
            timer = window.setTimeout(run, 2000);
          }
        });
    };
    const hangUp = () => {
      const old = stream;
      stream = undefined;
      live = false;
      old?.abort();
    };

    const run = async () => {
      let delay: number | null = null;
      running = true;
      missed = false;
      try {
        const data = await latest.current.load(abort.signal);
        if (abort.signal.aborted) return;
        failures = 0;
        setState({ key, data });
        delay = latest.current.again?.(data) ?? null;
      } catch (cause) {
        if (abort.signal.aborted) return;
        const error = cause instanceof ApiError ? cause : new ApiError(0, "Something went wrong.");
        const passing = error.status === 0 || error.status >= 500;
        // A poll survives a short outage; anything else is shown.
        if (latest.current.again && passing && ++failures < 5) delay = 2000 * failures;
        else setState((old) => ({ key, data: old.key === key ? old.data : undefined, error }));
      }
      running = false;
      if (delay === null) return hangUp();
      listen();
      timer = window.setTimeout(run, missed ? 0 : live ? LIVE_CHECK : delay);
    };
    void run();
    return () => {
      abort.abort();
      hangUp();
      window.clearTimeout(timer);
    };
  }, [key, turn, events]);

  const reload = useCallback(() => setTurn((n) => n + 1), []);
  const current = state.key === key;
  return { data: current ? state.data : undefined, error: current ? state.error : undefined, reload };
}

/** Run an action from a button or form: busy flag and a readable error. */
export function useAction() {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string>();
  const run = async (action: () => Promise<void>) => {
    setBusy(true);
    setError(undefined);
    try {
      await action();
    } catch (cause) {
      setError(cause instanceof ApiError ? cause.message : "Something went wrong. Try again.");
    } finally {
      setBusy(false);
    }
  };
  return { busy, error, run };
}
