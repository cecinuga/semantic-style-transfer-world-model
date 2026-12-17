// Turning logged series into chart series: stage filtering, a global step axis
// across stages, smoothing and colours that follow the run (never its rank).

import type { MetricDef } from "./api";
import type { ChartSeries } from "./components/LineChart";
import { seriesColor } from "./components/common";
import { smooth } from "./format";
import type { RunData } from "./store";

export type XMode = "step" | "time";

export interface ChartOptions {
  smoothing: number;
  xMode: XMode;
  stage: string; // "all" or a stage name
}

export interface ChartSpec {
  key: string;
  metrics: string[];
  title: string;
  description: string;
  unit: string;
  goal: MetricDef["goal"];
  scale: "linear" | "log";
  group: string;
  target: number | null;
  headline: boolean;
}

/** Definition of a metric the run never described, grouped by its name's prefix ("val/psnr" -> "val"). */
export const DEFAULT_DEF = (name: string): MetricDef => ({
  name,
  title: name,
  description: "",
  goal: null,
  group: name.includes("/") ? name.split("/")[0] : "Metrics",
  unit: "",
  scale: "linear",
  headline: false,
  chart: null,
});

/** Metric definitions across the shown runs (the selected run wins on conflicts). */
export function metricDefs(runs: RunData[]): Map<string, MetricDef> {
  const defs = new Map<string, MetricDef>();
  for (const r of [...runs].reverse()) {
    for (const [k, d] of Object.entries(r.meta?.metrics ?? {})) defs.set(k, d);
  }
  for (const r of runs) for (const k of r.series.keys()) if (!defs.has(k)) defs.set(k, DEFAULT_DEF(k));
  return defs;
}

/** Group metrics into charts. When several runs are compared, every metric gets its own chart. */
export function chartSpecs(defs: Map<string, MetricDef>, runs: RunData[], comparing: boolean): ChartSpec[] {
  const present = new Set<string>();
  for (const r of runs) for (const k of r.series.keys()) present.add(k);
  const specs = new Map<string, ChartSpec>();
  for (const [name, d] of defs) {
    if (!present.has(name)) continue;
    const key = !comparing && d.chart ? `chart:${d.chart}` : name;
    const s = specs.get(key);
    if (s) {
      s.metrics.push(name);
      s.headline ||= d.headline;
    } else {
      specs.set(key, {
        key,
        metrics: [name],
        title: d.chart && !comparing ? d.chart : d.title || name,
        description: d.description,
        unit: d.unit,
        goal: d.goal,
        scale: d.scale === "log" ? "log" : "linear",
        group: d.group || "Metrics",
        target: d.target ?? null,
        headline: d.headline,
      });
    }
  }
  // a combined chart takes the title of its first metric when the chart key is an id
  for (const s of specs.values()) {
    if (s.metrics.length > 1) {
      const first = defs.get(s.metrics[0])!;
      s.description = s.metrics.map((m) => {
        const d = defs.get(m)!;
        return d.description ? `${d.title}: ${d.description}` : "";
      }).filter(Boolean).join(" ");
      s.title = first.chart ?? s.title;
    }
  }
  return [...specs.values()];
}

/** For the global step axis: each stage's steps start after the previous stages' last step. */
function stageOffsets(run: RunData): Map<string | null, number> {
  const maxStep = new Map<string | null, number>();
  const order: (string | null)[] = (run.meta?.stages ?? []).map((s) => s.name);
  for (const s of run.series.values()) {
    for (let i = 0; i < s.steps.length; i++) {
      const st = s.stages[i];
      if (!order.includes(st)) order.push(st);
      maxStep.set(st, Math.max(maxStep.get(st) ?? 0, s.steps[i]));
    }
  }
  const off = new Map<string | null, number>();
  let acc = 0;
  for (const st of order) {
    off.set(st, acc);
    if (maxStep.has(st)) acc += (maxStep.get(st) ?? 0) + 1;
  }
  return off;
}

/** A run's name, plus its start time when another shown run has the same name. */
export function runLabel(run: RunData, runs: RunData[]): string {
  const name = run.meta?.name ?? run.id;
  const dup = runs.some((r) => r !== run && (r.meta?.name ?? r.id) === name);
  if (!dup || !run.meta) return name;
  const t = new Date(run.meta.created * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
  return `${name} · ${t}`;
}

/** One series per (run, metric) of a chart: only the chosen stage, on the chosen x axis, smoothed. */
export function buildSeries(spec: ChartSpec, runs: RunData[], defs: Map<string, MetricDef>, opt: ChartOptions): ChartSeries[] {
  const out: ChartSeries[] = [];
  const comparing = runs.length > 1;
  runs.forEach((run, slot) => {
    const offsets = opt.stage === "all" && opt.xMode === "step" ? stageOffsets(run) : null;
    const t0 = run.meta?.created ?? 0;
    spec.metrics.forEach((m, mi) => {
      const s = run.series.get(m);
      if (!s) return;
      const xs: number[] = [];
      const raw: number[] = [];
      for (let i = 0; i < s.values.length; i++) {
        if (opt.stage !== "all" && s.stages[i] !== opt.stage) continue;
        const x = opt.xMode === "time" ? s.times[i] - t0 : s.steps[i] + (offsets?.get(s.stages[i]) ?? 0);
        xs.push(x);
        raw.push(s.values[i]);
      }
      if (!xs.length) return;
      // guarantee increasing x (late lines from a background thread can arrive out of order)
      let sorted = true;
      for (let i = 1; i < xs.length; i++) if (xs[i] < xs[i - 1]) { sorted = false; break; }
      if (!sorted) {
        const idx = xs.map((_, i) => i).sort((a, b) => xs[a] - xs[b]);
        const xs2 = idx.map((i) => xs[i]);
        const raw2 = idx.map((i) => raw[i]);
        xs.splice(0, xs.length, ...xs2);
        raw.splice(0, raw.length, ...raw2);
      }
      const title = defs.get(m)?.title ?? m;
      out.push({
        key: `${run.id}:${m}`,
        label: comparing ? runLabel(run, runs) : title,
        color: seriesColor(comparing ? slot : mi),
        xs,
        raw,
        smooth: smooth(raw, opt.smoothing),
      });
    });
  });
  return out;
}

export function stagesWithData(runs: RunData[]): { name: string; title: string }[] {
  const seen = new Map<string, string>();
  for (const r of runs) {
    for (const st of r.meta?.stages ?? []) seen.set(st.name, st.title);
    for (const s of r.series.values()) for (const st of s.stages) if (st && !seen.has(st)) seen.set(st, st);
  }
  return [...seen.entries()].map(([name, title]) => ({ name, title }));
}
