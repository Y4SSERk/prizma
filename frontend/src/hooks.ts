import { useCallback, useEffect, useRef, useState, useSyncExternalStore } from "react";
import { ApiError } from "./api";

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

/** Load on mount and when `key` changes; `again` returns the delay before the next poll. */
export function useLoad<T>(
  key: string,
  load: (signal: AbortSignal) => Promise<T>,
  again?: (data: T) => number | null,
): Loaded<T> {
  const [state, setState] = useState<{ key: string; data?: T; error?: ApiError }>({ key });
  const [turn, setTurn] = useState(0);
  const latest = useRef({ load, again });
  latest.current = { load, again };

  useEffect(() => {
    const abort = new AbortController();
    let timer: number | undefined;
    let failures = 0;
    const run = async () => {
      let delay: number | null = null;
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
      if (delay !== null) timer = window.setTimeout(run, delay);
    };
    void run();
    return () => {
      abort.abort();
      window.clearTimeout(timer);
    };
  }, [key, turn]);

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
