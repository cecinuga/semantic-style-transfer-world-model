import type { MetricDef, RunMeta, Stage } from "../api";
import { fmtDate, fmtDuration, fmtInt, fmtNum } from "../format";
import type { RunData } from "../store";
import { Icon, StatusBadge } from "./common";
import { Sparkline } from "./LineChart";

function StageCard({ st, meta }: { st: Stage; meta: RunMeta }) {
  const running = st.status === "running" && meta.stage === st.name;
  const icon =
    st.status === "done" ? <Icon kind="check" color="var(--good)" /> :
    st.status === "failed" ? <Icon kind="cross" color="var(--critical)" /> :
    st.status === "stopped" ? <Icon kind="square" color="var(--serious)" /> :
    running ? <Icon kind="dot" color="var(--accent)" pulse /> :
    <Icon kind="ring" color="var(--neutral)" />;
  const label =
    st.status === "done" ? "done" : st.status === "failed" ? "failed" : st.status === "stopped" ? "stopped" :
    running ? "running" : st.optional ? "optional, not run" : "not started";
  const dur = st.started ? ((st.ended ?? Date.now() / 1000) - st.started) : null;
  const pct = running && meta.progress.total_steps ? Math.min(1, meta.progress.step / meta.progress.total_steps) : null;
  return (
    <div className={"stage" + (running ? " running" : "")}>
      <div style={{ paddingTop: 1 }}>{icon}</div>
      <div style={{ minWidth: 0, flex: 1 }}>
        <div className="stage-title">{st.title}</div>
        <div className="stage-desc">
          {label}
          {dur !== null && ` · ${fmtDuration(dur)}`}
          {st.total_steps ? ` · ${fmtInt(st.total_steps)} steps` : ""}
        </div>
        {st.description && <div className="stage-desc" style={{ marginTop: 2 }}>{st.description}</div>}
        {pct !== null && (
          <div className="meter" role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(pct * 100)}>
            <div style={{ width: `${pct * 100}%` }} />
          </div>
        )}
      </div>
    </div>
  );
}

/** Change of a metric: mean of the last ~10% of its points vs the same window a quarter of the run earlier. */
function deltaOf(run: RunData, name: string): { delta: number; base: number; sinceStep: number } | null {
  const s = run.series.get(name);
  if (!s || s.values.length < 3) return null;
  const n = s.values.length;
  const k = Math.max(1, Math.round(n * 0.1));
  const lag = Math.max(k, Math.round(n * 0.25));
  const mean = (a: number[]) => a.reduce((x, y) => x + y, 0) / a.length;
  const recent = s.values.slice(n - k);
  const before = s.values.slice(Math.max(0, n - k - lag), n - lag);
  if (!before.length) return null;
  return { delta: mean(recent) - mean(before), base: mean(before), sinceStep: s.steps[Math.max(0, n - lag - 1)] };
}

function MetricTile({ run, def }: { run: RunData; def: MetricDef }) {
  const latest = run.meta?.latest?.[def.name];
  const s = run.series.get(def.name);
  const d = deltaOf(run, def.name);
  let cls = "";
  if (d && def.goal) {
    const better = def.goal === "min" ? d.delta < 0 : d.delta > 0;
    cls = better ? "delta-good" : "delta-bad";
  }
  const pct = d && d.base !== 0 ? (d.delta / Math.abs(d.base)) * 100 : null;
  return (
    <div className="tile" title={`${def.description}${d ? ` Change: average of the latest points vs around step ${fmtInt(d.sinceStep)}.` : ""}`}>
      <div className="tile-label">{def.title}</div>
      <div className="tile-value num">
        {fmtNum(latest?.value)}
        {def.unit && <span className="tile-unit">{def.unit}</span>}
      </div>
      <div className="tile-foot">
        <span className={cls}>
          {pct !== null && Number.isFinite(pct)
            ? `${d!.delta > 0 ? "▲" : "▼"} ${Math.abs(pct) < 0.1 ? "<0.1" : Math.abs(pct).toFixed(Math.abs(pct) < 10 ? 1 : 0)}% since step ${fmtInt(d!.sinceStep)}`
            : latest ? `step ${fmtInt(latest.step)}` : "no data yet"}
        </span>
        {s && <Sparkline values={s.values} color="var(--series-1)" />}
      </div>
    </div>
  );
}

export function RunHeader({ run }: { run: RunData }) {
  const meta = run.meta!;
  const now = Date.now() / 1000;
  const elapsed = (meta.ended ?? now) - meta.created;
  const p = meta.progress;
  const stage = meta.stages.find((s) => s.name === meta.stage);
  const stageTitle = stage?.title ?? meta.stage;
  // Steps are usually logged 0-based, so a finished 400-step stage last logged
  // step 399: once the stage says it is done, show it as complete.
  const step = stage?.status === "done" && p.total_steps ? Math.max(p.step, p.total_steps) : p.step;
  const pct = p.total_steps ? Math.min(1, step / p.total_steps) : null;
  const running = meta.status === "running";
  const headline = Object.values(meta.metrics ?? {}).filter((d) => d.headline && meta.latest?.[d.name]);
  return (
    <>
      <header className="run-header">
        <div className="run-title-row">
          <h1>{meta.name}</h1>
          <StatusBadge status={meta.status} />
          {meta.source && <span className="chip" title="Folder the run was logged from">{meta.source}</span>}
          {meta.experiment && <span className="chip">{meta.experiment}</span>}
          {(meta.tags ?? []).map((t) => <span key={t} className="chip">{t}</span>)}
        </div>
        {meta.description && <div className="muted">{meta.description}</div>}
        <div className="run-meta-line">
          <span>Started {fmtDate(meta.created)}</span>
          {meta.ended && <span>Ended {fmtDate(meta.ended)}</span>}
          <span className="faint" title="Run folder name">{meta.id}</span>
        </div>
      </header>

      {meta.stages.length > 0 && (
        <div className="stages" aria-label="Stages">
          {meta.stages.map((st) => <StageCard key={st.name} st={st} meta={meta} />)}
        </div>
      )}

      <div className="tiles">
        <div className="tile">
          <div className="tile-label">Progress{stageTitle ? ` · ${stageTitle}` : ""}</div>
          <div className="tile-value num">
            {fmtInt(step)}
            {p.total_steps ? <span className="tile-unit">/ {fmtInt(p.total_steps)}</span> : null}
          </div>
          {pct !== null ? (
            <div className="meter" role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(pct * 100)}>
              <div style={{ width: `${pct * 100}%` }} />
            </div>
          ) : <div className="tile-foot">steps</div>}
        </div>
        <div className="tile">
          <div className="tile-label">Elapsed</div>
          <div className="tile-value num">{fmtDuration(elapsed)}</div>
          <div className="tile-foot">since start</div>
        </div>
        <div className="tile">
          <div className="tile-label">Time left (stage)</div>
          <div className="tile-value num">{running ? fmtDuration(p.eta_s) : "–"}</div>
          <div className="tile-foot">{running ? "at the current speed" : `run ${meta.status}`}</div>
        </div>
        <div className="tile">
          <div className="tile-label">Speed</div>
          <div className="tile-value num">
            {p.steps_per_s ? fmtNum(p.steps_per_s, 3) : "–"}
            <span className="tile-unit">steps/s</span>
          </div>
          <div className="tile-foot">
            {p.steps_per_s
              ? `${fmtNum(1 / p.steps_per_s, 3)} s per step${running ? "" : " (last measured)"}`
              : running ? "measuring…" : "not running"}
          </div>
        </div>
        {headline.map((d) => <MetricTile key={d.name} run={run} def={d} />)}
      </div>
    </>
  );
}
