// Live data: the run list, and for each open run its metadata plus three append-only
// streams fetched incrementally (the server returns only lines after a byte offset).

import { useEffect, useRef, useState } from "react";
import { api, EventRecord, MediaRecord, RunMeta, RunSummary, ScalarRecord } from "./api";

export interface Series {
  steps: number[];
  times: number[];
  values: number[];
  stages: (string | null)[];
}

export interface RunData {
  id: string;
  meta: RunMeta | null;
  series: Map<string, Series>;
  events: EventRecord[];
  media: MediaRecord[];
  error: string | null;
  loaded: boolean;
}

const FINISHED = new Set(["done", "failed", "stopped"]);

function emptyRun(id: string): RunData {
  return { id, meta: null, series: new Map(), events: [], media: [], error: null, loaded: false };
}

function addScalars(run: RunData, recs: ScalarRecord[]) {
  for (const r of recs) {
    for (const [k, v] of Object.entries(r.values)) {
      if (v === null || v === undefined || !Number.isFinite(v)) continue;
      let s = run.series.get(k);
      if (!s) {
        s = { steps: [], times: [], values: [], stages: [] };
        run.series.set(k, s);
      }
      s.steps.push(r.step);
      s.times.push(r.t);
      s.values.push(v);
      s.stages.push(r.stage);
    }
  }
}

/** Polls /api/runs. */
export function useRuns(intervalMs = 3000) {
  const [runs, setRuns] = useState<RunSummary[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    let stop = false;
    let timer: number | undefined;
    const ctrl = new AbortController();
    const tick = async () => {
      try {
        const r = await api.runs(ctrl.signal);
        if (!stop) {
          setRuns(r);
          setError(null);
        }
      } catch (e) {
        if (!stop && !(e instanceof DOMException && e.name === "AbortError")) setError(String(e));
      }
      if (!stop) timer = window.setTimeout(tick, intervalMs);
    };
    tick();
    return () => {
      stop = true;
      ctrl.abort();
      window.clearTimeout(timer);
    };
  }, [intervalMs]);
  return { runs, error };
}

/**
 * Keeps the given runs up to date. Each run is polled every `intervalMs` while it is
 * running, and every 15 s once finished (it could be resumed). Returns a map that is
 * mutated in place plus a version number that changes whenever new data arrived.
 */
export function useRunData(ids: string[], intervalMs = 2000) {
  const store = useRef(new Map<string, RunData>());
  const offsets = useRef(new Map<string, { scalars: number; events: number; media: number }>());
  const [version, setVersion] = useState(0);
  const key = ids.join("|");

  useEffect(() => {
    let stop = false;
    const ctrl = new AbortController();
    const timers: number[] = [];
    for (const id of ids) {
      if (!store.current.has(id)) store.current.set(id, emptyRun(id));
      if (!offsets.current.has(id)) offsets.current.set(id, { scalars: 0, events: 0, media: 0 });
    }

    const pollOne = async (id: string): Promise<number> => {
      const run = store.current.get(id)!;
      const off = offsets.current.get(id)!;
      let changed = false;
      try {
        const meta = await api.run(id, ctrl.signal);
        if (stop) return intervalMs; // a newer poller owns this run now: never apply stale pages
        if (!run.meta || meta.updated !== run.meta.updated || meta.status !== run.meta.status) changed = true;
        run.meta = meta;
        for (const kind of ["scalars", "events", "media"] as const) {
          // keep reading while the server returns full pages
          for (let i = 0; i < 50; i++) {
            const page = await api.stream<unknown>(id, kind, off[kind], ctrl.signal);
            if (stop) return intervalMs;
            if (page.offset < off[kind]) {
              // file was replaced: start this stream over
              if (kind === "scalars") run.series = new Map();
              if (kind === "events") run.events = [];
              if (kind === "media") run.media = [];
            }
            if (page.records.length === 0 && page.offset === off[kind]) break;
            off[kind] = page.offset;
            if (page.records.length) changed = true;
            if (kind === "scalars") addScalars(run, page.records as ScalarRecord[]);
            if (kind === "events") run.events.push(...(page.records as EventRecord[]));
            if (kind === "media") run.media.push(...(page.records as MediaRecord[]));
            if (page.records.length < 1000) break;
          }
        }
        run.error = null;
      } catch (e) {
        if (e instanceof DOMException && e.name === "AbortError") return intervalMs;
        run.error = String(e);
        changed = true;
      }
      if (!run.loaded) {
        run.loaded = true;
        changed = true;
      }
      if (changed && !stop) setVersion((v) => v + 1);
      return run.meta && FINISHED.has(run.meta.status) ? 15000 : intervalMs;
    };

    ids.forEach((id, i) => {
      const loop = async () => {
        const wait = await pollOne(id);
        if (!stop) timers[i] = window.setTimeout(loop, wait);
      };
      loop();
    });
    return () => {
      stop = true;
      ctrl.abort();
      timers.forEach((t) => window.clearTimeout(t));
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key, intervalMs]);

  return { data: store.current, version };
}
