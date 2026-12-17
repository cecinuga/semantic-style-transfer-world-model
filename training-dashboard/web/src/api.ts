// Types of the files a run writes (see training-dashboard/README.md) and the API calls that read them.

export type Goal = "min" | "max" | null;
export type RunStatus = "running" | "done" | "failed" | "stopped" | "stalled" | string;
export type GateStatus = "pass" | "fail" | "pending" | "warn";

export interface MetricDef {
  name: string;
  title: string;
  description: string;
  goal: Goal;
  group: string;
  unit: string;
  scale: "linear" | "log";
  headline: boolean;
  chart: string | null;
  target?: number | null;
}

export interface Stage {
  name: string;
  title: string;
  description: string;
  total_steps: number | null;
  status: string;
  started: number | null;
  ended: number | null;
  optional?: boolean;
}

export interface ModelInfo {
  name: string;
  role: string;
  params: number;
  trainable_params: number;
  source: string;
  description: string;
}

export interface Gate {
  name: string;
  status: GateStatus;
  value: unknown;
  threshold: string;
  description: string;
  stage: string | null;
  updated: number;
}

export interface Progress {
  step: number;
  total_steps: number | null;
  steps_per_s: number | null;
  eta_s: number | null;
}

export interface Latest {
  value: number;
  step: number;
  stage: string | null;
}

export interface RunMeta {
  id: string;
  name: string;
  experiment: string;
  description: string;
  tags: string[];
  created: number;
  updated: number;
  ended: number | null;
  status: RunStatus;
  stage: string | null;
  config: Record<string, unknown>;
  metrics: Record<string, MetricDef>;
  stages: Stage[];
  models: ModelInfo[];
  gates: Gate[];
  notes: { title: string; body: string }[];
  latest: Record<string, Latest>;
  progress: Progress;
  environment: Record<string, unknown>;
  /** Folder holding the run's log dir (project or version), added by the server. */
  source?: string;
}

export interface RunSummary {
  id: string;
  name: string;
  experiment: string;
  description: string;
  tags: string[];
  created: number;
  updated: number;
  ended: number | null;
  status: RunStatus;
  stage: string | null;
  progress: Progress;
  stages: Stage[];
  logdir: string;
  /** Folder holding the run's log dir (one project of several watched with --root), e.g. my-project. */
  source: string;
  headline: Record<string, Latest>;
  gates: Record<GateStatus, number>;
}

export interface ScalarRecord {
  t: number;
  step: number;
  stage: string | null;
  values: Record<string, number | null>;
}

export interface EventRecord {
  t: number;
  level: "info" | "warn" | "error" | string;
  msg: string;
  stage: string | null;
}

export interface MediaRecord {
  t: number;
  step: number;
  stage: string | null;
  tag: string;
  path: string;
  caption: string;
}

export interface StreamPage<T> {
  records: T[];
  offset: number;
}

async function getJSON<T>(url: string, signal?: AbortSignal): Promise<T> {
  const res = await fetch(url, { signal, cache: "no-store" });
  if (!res.ok) throw new Error(`${res.status} ${res.statusText} for ${url}`);
  return (await res.json()) as T;
}

export const api = {
  runs: (signal?: AbortSignal) => getJSON<RunSummary[]>("/api/runs", signal),
  run: (id: string, signal?: AbortSignal) => getJSON<RunMeta>(`/api/runs/${encodeURIComponent(id)}`, signal),
  stream: <T>(id: string, kind: "scalars" | "events" | "media", offset: number, signal?: AbortSignal) =>
    getJSON<StreamPage<T>>(`/api/runs/${encodeURIComponent(id)}/${kind}?offset=${offset}`, signal),
  mediaUrl: (id: string, path: string) =>
    `/runs/${encodeURIComponent(id)}/${path.split("/").map(encodeURIComponent).join("/")}`,
};
