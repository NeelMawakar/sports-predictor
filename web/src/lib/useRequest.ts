import { useEffect, useState } from "react";

export type RequestState<T> =
  | { status: "loading" }
  | { status: "error"; error: unknown }
  | { status: "ready"; data: T };

/**
 * Loads data for `key`, which must identify what `load` fetches. A changed key or an unmount
 * aborts the running request, and a result is only returned for the key it was requested with.
 */
export function useRequest<T>(key: string, load: (signal: AbortSignal) => Promise<T>) {
  const [attempt, setAttempt] = useState(0);
  const [settled, setSettled] = useState<{ id: string; state: RequestState<T> } | null>(null);
  const requestId = `${attempt} ${key}`;

  useEffect(() => {
    const controller = new AbortController();
    const settle = (state: RequestState<T>) => {
      if (!controller.signal.aborted) setSettled({ id: requestId, state });
    };
    load(controller.signal).then(
      (data) => settle({ status: "ready", data }),
      (error: unknown) => settle({ status: "error", error }),
    );
    return () => controller.abort();
    // `load` is left out on purpose: it is a new function on every render.
  }, [requestId]);

  const state: RequestState<T> = settled?.id === requestId ? settled.state : { status: "loading" };
  return { state, retry: () => setAttempt((count) => count + 1) };
}
