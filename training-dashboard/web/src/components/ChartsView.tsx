import { useMemo, useState } from "react";
import type { MetricDef } from "../api";
import { buildSeries, ChartOptions, chartSpecs, ChartSpec, metricDefs, stagesWithData, XMode } from "../charts";
import { fmtDuration, fmtInt, fmtNum } from "../format";
import type { RunData } from "../store";
import { GoalChip } from "./common";
import { LineChart } from "./LineChart";

export interface ViewOptions extends ChartOptions {
  ignoreOutliers: boolean;
  showRaw: boolean;
}

export function ChartControls({ opt, setOpt, runs, filter, setFilter }: {
  opt: ViewOptions;
  setOpt: (o: ViewOptions) => void;
  runs: RunData[];
  filter?: string;
  setFilter?: (s: string) => void;
}) {
  const stages = stagesWithData(runs);
  return (
    <div className="controls" role="group" aria-label="Chart options">
      {setFilter && (
        <input className="input" style={{ width: 200 }} placeholder="Find a metric" value={filter}
          onChange={(e) => setFilter(e.target.value)} aria-label="Find a metric" />
      )}
      <label className="control" title="Exponential moving average, as in TensorBoard. 0 shows the raw values only.">
        Smoothing
        <input type="range" min={0} max={0.99} step={0.01} value={opt.smoothing}
          onChange={(e) => setOpt({ ...opt, smoothing: Number(e.target.value) })} />
        <span className="num" style={{ width: 32 }}>{opt.smoothing.toFixed(2)}</span>
      </label>
      <div className="control">
        X axis
        <div className="segmented" role="group" aria-label="X axis">
          {(["step", "time"] as XMode[]).map((m) => (
            <button key={m} aria-pressed={opt.xMode === m} onClick={() => setOpt({ ...opt, xMode: m })}>
              {m === "step" ? "Step" : "Time"}
            </button>
          ))}
        </div>
      </div>
      {stages.length > 1 && (
        <label className="control">
          Stage
          <select className="input" value={opt.stage} onChange={(e) => setOpt({ ...opt, stage: e.target.value })}>
            <option value="all">All stages</option>
            {stages.map((s) => <option key={s.name} value={s.name}>{s.title}</option>)}
          </select>
        </label>
      )}
      <label className="control" title="Scale the y axis to the 2nd-98th percentile, so early spikes don't flatten the curve">
        <input type="checkbox" checked={opt.ignoreOutliers} onChange={(e) => setOpt({ ...opt, ignoreOutliers: e.target.checked })} />
        Ignore outliers
      </label>
      <label className="control">
        <input type="checkbox" checked={opt.showRaw} onChange={(e) => setOpt({ ...opt, showRaw: e.target.checked })} />
        Show raw values
      </label>
    </div>
  );
}

export function MetricCard({ spec, runs, defs, opt }: {
  spec: ChartSpec;
  runs: RunData[];
  defs: Map<string, MetricDef>;
  opt: ViewOptions;
}) {
  const [scale, setScale] = useState<"linear" | "log">(spec.scale);
  const [table, setTable] = useState(false);
  const series = useMemo(() => buildSeries(spec, runs, defs, opt), [spec, runs, defs, opt]);
  const primary = runs[0];
  const latest = spec.metrics.length === 1 ? primary?.meta?.latest?.[spec.metrics[0]] : undefined;
  const xFormat = opt.xMode === "time" ? (x: number) => fmtDuration(x) : (x: number) => fmtNum(x, 3);
  const unit = spec.unit ? ` ${spec.unit}` : "";
  const scaleUsable = series.some((s) => s.raw.some((v) => v > 0));

  return (
    <section className="card" aria-label={spec.title}>
      <div className="card-head">
        <div style={{ minWidth: 0 }}>
          <div className="card-title">
            {spec.title}
            {spec.unit && <span className="muted" style={{ fontWeight: 400 }}> ({spec.unit})</span>}
          </div>
          <GoalChip goal={spec.goal} />
        </div>
        {latest && (
          <div className="card-latest" title={`Latest value, step ${fmtInt(latest.step)}`}>
            <div className="v num">{fmtNum(latest.value)}<span className="tile-unit">{spec.unit}</span></div>
            <div className="faint" style={{ fontSize: 11.5 }}>latest · step {fmtInt(latest.step)}</div>
          </div>
        )}
      </div>
      {spec.description && <p className="card-desc">{spec.description}</p>}
      {series.length > 1 && (
        <div className="legend">
          {series.map((s) => (
            <span key={s.key} className="legend-item">
              <span className="swatch-line" style={{ background: s.color }} />
              {s.label}
            </span>
          ))}
        </div>
      )}
      {table ? (
        <div className="table-wrap" style={{ maxHeight: 210 }}>
          <table>
            <thead>
              <tr>
                {series.length > 1 && <th>Series</th>}
                <th className="num">{opt.xMode === "time" ? "Time" : "Step"}</th>
                <th className="num">Value</th>
                <th className="num">Smoothed</th>
              </tr>
            </thead>
            <tbody>
              {series.flatMap((s) =>
                s.xs.slice(-12).map((x, j) => {
                  const i = s.xs.length - Math.min(12, s.xs.length) + j;
                  return (
                    <tr key={s.key + i}>
                      {series.length > 1 && <td>{s.label}</td>}
                      <td className="num">{xFormat(x)}</td>
                      <td className="num">{fmtNum(s.raw[i])}{unit}</td>
                      <td className="num">{fmtNum(s.smooth[i])}{unit}</td>
                    </tr>
                  );
                }),
              )}
            </tbody>
          </table>
        </div>
      ) : (
        <LineChart
          series={series}
          xFormat={xFormat}
          xTitle={opt.xMode === "time" ? "Time" : "Step"}
          yScale={scale === "log" && scaleUsable ? "log" : "linear"}
          unit={spec.unit}
          target={spec.target}
          ignoreOutliers={opt.ignoreOutliers}
          showRaw={opt.showRaw && opt.smoothing > 0}
          ariaLabel={`${spec.title} over ${opt.xMode === "time" ? "time" : "steps"}`}
        />
      )}
      <div className="card-tools">
        <div className="segmented" role="group" aria-label="Y scale">
          <button aria-pressed={scale === "linear"} onClick={() => setScale("linear")}>Linear</button>
          <button aria-pressed={scale === "log"} onClick={() => setScale("log")} disabled={!scaleUsable}>Log</button>
        </div>
        <button className="btn" onClick={() => setTable(!table)} aria-pressed={table}>
          {table ? "Show chart" : "Show table"}
        </button>
      </div>
    </section>
  );
}

const GROUP_LAST = ["System"];

export function ChartsView({ runs, opt, setOpt, onlyHeadline = false }: {
  runs: RunData[];
  opt: ViewOptions;
  setOpt: (o: ViewOptions) => void;
  onlyHeadline?: boolean;
}) {
  const [filter, setFilter] = useState("");
  const defs = useMemo(() => metricDefs(runs), [runs]);
  const specs = useMemo(() => chartSpecs(defs, runs, runs.length > 1), [defs, runs]);
  const shown = specs.filter((s) =>
    (!onlyHeadline || s.headline) &&
    (!filter || `${s.title} ${s.metrics.join(" ")} ${s.group}`.toLowerCase().includes(filter.toLowerCase())),
  );
  const groups = new Map<string, ChartSpec[]>();
  for (const s of shown) {
    if (!groups.has(s.group)) groups.set(s.group, []);
    groups.get(s.group)!.push(s);
  }
  const ordered = [...groups.entries()].sort(
    (a, b) => (GROUP_LAST.includes(a[0]) ? 1 : 0) - (GROUP_LAST.includes(b[0]) ? 1 : 0),
  );

  if (onlyHeadline) {
    if (!shown.length) return null;
    return (
      <div className="chart-grid">
        {shown.map((s) => <MetricCard key={s.key} spec={s} runs={runs} defs={defs} opt={opt} />)}
      </div>
    );
  }

  return (
    <div>
      <ChartControls opt={opt} setOpt={setOpt} runs={runs} filter={filter} setFilter={setFilter} />
      {!specs.length && <p className="muted">No metrics logged yet.</p>}
      {ordered.map(([group, ss]) => (
        <div key={group}>
          <div className="group-title">
            <h2>{group}</h2>
            <span className="faint">{ss.length} chart{ss.length > 1 ? "s" : ""}</span>
          </div>
          <div className="chart-grid">
            {ss.map((s) => <MetricCard key={s.key} spec={s} runs={runs} defs={defs} opt={opt} />)}
          </div>
        </div>
      ))}
    </div>
  );
}
