import { useEffect, useMemo, useState } from "react";
import { ChartsView, ViewOptions } from "./components/ChartsView";
import { ConfigView, GatesView, LogView, ModelView, OverviewView, SamplesView } from "./components/Panels";
import { RunHeader } from "./components/RunHeader";
import { MAX_RUNS_SHOWN, Sidebar } from "./components/Sidebar";
import { useRunData, useRuns } from "./store";

const TABS = ["overview", "charts", "samples", "gates", "hyperparameters", "model", "log"] as const;
type Tab = (typeof TABS)[number];
const TAB_LABEL: Record<Tab, string> = {
  overview: "Overview", charts: "Charts", samples: "Samples", gates: "Gates",
  hyperparameters: "Hyperparameters", model: "Model", log: "Log",
};

// URL: #/run/<id>/<tab>?vs=<id>,<id>  (so a view can be bookmarked or reloaded)
function readHash(): { id: string | null; tab: Tab; vs: string[] } {
  const [path, query] = window.location.hash.replace(/^#/, "").split("?");
  const parts = path.split("/").filter(Boolean).map(decodeURIComponent);
  const vs = new URLSearchParams(query ?? "").get("vs");
  const tab = (TABS as readonly string[]).includes(parts[2]) ? (parts[2] as Tab) : "overview";
  return { id: parts[0] === "run" ? parts[1] ?? null : null, tab, vs: vs ? vs.split(",").filter(Boolean) : [] };
}

function writeHash(id: string | null, tab: Tab, vs: string[]) {
  const h = id ? `#/run/${encodeURIComponent(id)}/${tab}${vs.length ? `?vs=${vs.map(encodeURIComponent).join(",")}` : ""}` : "#/";
  if (window.location.hash !== h) window.history.replaceState(null, "", h);
}

function useTheme() {
  const [theme, setTheme] = useState(() => localStorage.getItem("trainboard-theme") ?? "auto");
  useEffect(() => {
    localStorage.setItem("trainboard-theme", theme);
    if (theme === "auto") document.documentElement.removeAttribute("data-theme");
    else document.documentElement.setAttribute("data-theme", theme);
  }, [theme]);
  return [theme, setTheme] as const;
}

const DEFAULT_OPT: ViewOptions = { smoothing: 0.6, xMode: "step", stage: "all", ignoreOutliers: false, showRaw: true };

export default function App() {
  const initial = useMemo(readHash, []);
  const [selected, setSelected] = useState<string | null>(initial.id);
  const [tab, setTab] = useState<Tab>(initial.tab);
  const [compare, setCompare] = useState<string[]>(initial.vs);
  const [opt, setOpt] = useState<ViewOptions>(() => {
    try {
      return { ...DEFAULT_OPT, ...JSON.parse(localStorage.getItem("trainboard-opt") ?? "{}"), stage: "all" };
    } catch {
      return DEFAULT_OPT;
    }
  });
  const [theme, setTheme] = useTheme();
  const { runs, error } = useRuns();

  useEffect(() => {
    const { stage: _stage, ...keep } = opt;
    localStorage.setItem("trainboard-opt", JSON.stringify(keep));
  }, [opt]);

  // default to the newest run
  useEffect(() => {
    if (!selected && runs && runs.length) setSelected(runs[0].id);
  }, [runs, selected]);

  useEffect(() => writeHash(selected, tab, compare), [selected, tab, compare]);

  const ids = useMemo(() => (selected ? [selected, ...compare.filter((c) => c !== selected)] : []), [selected, compare]);
  const { data, version } = useRunData(ids);
  // new array identity whenever data arrives, so memoised charts recompute
  const shown = useMemo(() => ids.map((id) => data.get(id)).filter((r) => r && r.meta) as NonNullable<ReturnType<typeof data.get>>[],
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [ids, version]);
  const primary = shown.find((r) => r.id === selected) ?? null;

  const select = (id: string) => {
    setSelected(id);
    setCompare((c) => c.filter((x) => x !== id));
    setOpt((o) => ({ ...o, stage: "all" }));
  };
  const toggleCompare = (id: string) =>
    setCompare((c) => (c.includes(id) ? c.filter((x) => x !== id) : c.length < MAX_RUNS_SHOWN - 1 ? [...c, id] : c));

  const counts: Partial<Record<Tab, number>> = primary
    ? {
        samples: new Set(primary.media.map((m) => m.tag)).size,
        gates: primary.meta?.gates?.length ?? 0,
        log: primary.events.filter((e) => e.level !== "info").length,
      }
    : {};

  return (
    <div className="app">
      <Sidebar runs={runs} error={error} selected={selected} compare={compare} onSelect={select}
        onToggleCompare={toggleCompare} theme={theme} onTheme={setTheme} />
      <main className="main">
        <div className="main-inner">
          {!runs ? (
            <p className="muted">Loading…</p>
          ) : runs.length === 0 ? (
            <Empty />
          ) : !primary ? (
            <p className="muted">{selected && data.get(selected)?.error ? `Cannot load run: ${data.get(selected)?.error}` : "Loading run…"}</p>
          ) : (
            <>
              <RunHeader run={primary} />
              {shown.length > 1 && (
                <p className="muted" style={{ marginTop: -6 }}>
                  Comparing with {shown.length - 1} other run{shown.length > 2 ? "s" : ""}: charts and hyperparameters show every run; the other tabs show the selected run.
                </p>
              )}
              <nav className="tabs" role="tablist" aria-label="Run views">
                {TABS.map((t) => (
                  <button key={t} role="tab" className="tab" aria-selected={tab === t} onClick={() => setTab(t)}>
                    {TAB_LABEL[t]}
                    {counts[t] ? <span className="count">{counts[t]}</span> : null}
                  </button>
                ))}
              </nav>
              <div role="tabpanel">
                {tab === "overview" && <OverviewView run={primary} runs={shown} opt={opt} setOpt={setOpt} />}
                {tab === "charts" && <ChartsView runs={shown} opt={opt} setOpt={setOpt} />}
                {tab === "samples" && <SamplesView run={primary} />}
                {tab === "gates" && <GatesView run={primary} />}
                {tab === "hyperparameters" && <ConfigView runs={shown} />}
                {tab === "model" && <ModelView run={primary} />}
                {tab === "log" && <LogView run={primary} />}
              </div>
            </>
          )}
        </div>
      </main>
    </div>
  );
}

function Empty() {
  return (
    <div className="empty">
      <h1>No runs yet</h1>
      <p className="muted">Log a run from Python and it appears here within two seconds.</p>
      <pre>{`from trainboard import Run

with Run("runs", name="my-run", config={"lr": 1e-3}) as run:
    run.define_metric("loss", description="what it measures", goal="min")
    run.start_stage("train", total_steps=1000)
    for step in range(1000):
        run.log({"loss": 1 / (step + 1)}, step=step)`}</pre>
      <p className="muted">Or try <code>trainboard demo --logdir runs</code> to watch a simulated run.</p>
    </div>
  );
}
