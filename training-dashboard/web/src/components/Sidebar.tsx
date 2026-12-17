import { useMemo, useState } from "react";
import type { RunSummary } from "../api";
import { fmtAgo } from "../format";
import { StatusBadge, seriesColor } from "./common";

export const MAX_RUNS_SHOWN = 8; // one categorical colour per run, never cycled

interface Props {
  runs: RunSummary[] | null;
  error: string | null;
  selected: string | null;
  compare: string[];
  onSelect: (id: string) => void;
  onToggleCompare: (id: string) => void;
  theme: string;
  onTheme: (t: string) => void;
}

export function Sidebar({ runs, error, selected, compare, onSelect, onToggleCompare, theme, onTheme }: Props) {
  const [q, setQ] = useState("");
  const groups = useMemo(() => {
    // Watching several projects (e.g. `serve --root ..`): group by the folder each run came from,
    // since several copies of one project can share an experiment name. One project: group by experiment.
    const bySource = new Set((runs ?? []).map((r) => r.source)).size > 1;
    const m = new Map<string, RunSummary[]>();
    for (const r of runs ?? []) {
      const hay = `${r.name} ${r.experiment} ${r.source} ${r.id} ${(r.tags ?? []).join(" ")}`.toLowerCase();
      if (q && !hay.includes(q.toLowerCase())) continue;
      const k = (bySource ? r.source : r.experiment) || "Other runs";
      if (!m.has(k)) m.set(k, []);
      m.get(k)!.push(r);
    }
    return [...m.entries()];
  }, [runs, q]);

  const slotOf = (id: string) => (id === selected ? 0 : compare.indexOf(id) + 1);

  return (
    <aside className="sidebar" aria-label="Runs">
      <div className="brand">
        <svg width="22" height="22" viewBox="0 0 16 16" aria-hidden="true">
          <path d="M1 13 L5 7 L9 10 L15 3" fill="none" stroke="var(--accent)" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
        </svg>
        <span className="brand-name">trainboard</span>
        <span className="spacer" />
        <div className="segmented" role="group" aria-label="Theme">
          {["auto", "light", "dark"].map((t) => (
            <button key={t} aria-pressed={theme === t} onClick={() => onTheme(t)} style={{ padding: "2px 8px", fontSize: 12 }}>
              {t[0].toUpperCase() + t.slice(1)}
            </button>
          ))}
        </div>
      </div>
      <div className="sidebar-search">
        <input className="input" placeholder="Filter runs" value={q} onChange={(e) => setQ(e.target.value)} aria-label="Filter runs" />
      </div>
      <div className="run-list">
        {error && <p className="muted" style={{ padding: 8 }}>Cannot reach the server: {error}</p>}
        {runs && runs.length === 0 && <p className="muted" style={{ padding: 8 }}>No runs yet in the watched folders.</p>}
        {groups.map(([exp, rs]) => (
          <div key={exp}>
            <div className="run-group-title">{exp}</div>
            {rs.map((r) => {
              const isSel = r.id === selected;
              const inCmp = compare.includes(r.id);
              const pct = r.progress?.total_steps ? Math.min(1, r.progress.step / r.progress.total_steps) : null;
              return (
                <div
                  key={r.id}
                  className={"run-item" + (isSel ? " selected" : "")}
                  onClick={() => onSelect(r.id)}
                  role="button"
                  tabIndex={0}
                  aria-current={isSel}
                  onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && (e.preventDefault(), onSelect(r.id))}
                >
                  <span className="run-name" title={r.id}>
                    {(isSel || inCmp) && (
                      <span className="swatch-line" style={{ background: seriesColor(slotOf(r.id)), marginRight: 6 }} />
                    )}
                    {r.name}
                  </span>
                  <StatusBadge status={r.status} compact />
                  <div className="run-sub">
                    <span>{fmtAgo(r.created)}</span>
                    {r.stage && <span>· {r.stages?.find((s) => s.name === r.stage)?.title ?? r.stage}</span>}
                    {pct !== null && r.status === "running" && <span className="num">· {Math.round(pct * 100)}%</span>}
                    <span style={{ flex: 1 }} />
                    {!isSel && (
                      <label className="compare-toggle" onClick={(e) => e.stopPropagation()} title="Overlay this run on the charts">
                        <input
                          type="checkbox"
                          checked={inCmp}
                          disabled={!inCmp && compare.length >= MAX_RUNS_SHOWN - 1}
                          onChange={() => onToggleCompare(r.id)}
                        />
                        compare
                      </label>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        ))}
      </div>
    </aside>
  );
}
