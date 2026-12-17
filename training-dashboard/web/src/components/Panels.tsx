// The non-chart tabs: samples, gates, hyperparameters, model, log, and the overview.

import { useEffect, useMemo, useState } from "react";
import { api, EventRecord, MediaRecord } from "../api";
import { fmtClock, fmtDate, fmtInt, fmtNum, fmtParams } from "../format";
import type { RunData } from "../store";
import { runLabel } from "../charts";
import { ChartsView, ViewOptions } from "./ChartsView";
import { GateBadge, Icon, seriesColor } from "./common";

// ---------------------------------------------------------------- samples

function SampleCard({ runId, tag, items, compact = false }: { runId: string; tag: string; items: MediaRecord[]; compact?: boolean }) {
  const [idx, setIdx] = useState<number | null>(null); // null = follow the latest
  const i = idx === null ? items.length - 1 : Math.min(idx, items.length - 1);
  const it = items[i];
  return (
    <section className="card" aria-label={`Samples: ${tag}`}>
      <div className="card-head">
        <div className="card-title">{tag}</div>
        <div className="faint num" style={{ fontSize: 12 }}>step {fmtInt(it.step)}{it.stage ? ` · ${it.stage}` : ""}</div>
      </div>
      {it.caption && <p className="card-desc">{it.caption}</p>}
      <a href={api.mediaUrl(runId, it.path)} target="_blank" rel="noreferrer" title="Open full size">
        <img className="sample-img" src={api.mediaUrl(runId, it.path)} alt={`${tag} at step ${it.step}${it.caption ? `: ${it.caption}` : ""}`} loading="lazy" />
      </a>
      {!compact && items.length > 1 && (
        <div className="sample-nav">
          <button className="btn btn-icon" aria-label="Previous" onClick={() => setIdx(Math.max(0, i - 1))} disabled={i === 0}>‹</button>
          <input type="range" min={0} max={items.length - 1} value={i} aria-label="Step"
            onChange={(e) => {
              const v = Number(e.target.value);
              setIdx(v === items.length - 1 ? null : v);
            }} />
          <button className="btn btn-icon" aria-label="Next" onClick={() => setIdx(i + 1 >= items.length - 1 ? null : i + 1)} disabled={i === items.length - 1}>›</button>
          <span className="num" style={{ whiteSpace: "nowrap" }}>{i + 1} / {items.length}</span>
          {idx !== null && <button className="btn" onClick={() => setIdx(null)}>Latest</button>}
        </div>
      )}
    </section>
  );
}

function byTag(media: MediaRecord[]) {
  const m = new Map<string, MediaRecord[]>();
  for (const r of media) {
    if (!m.has(r.tag)) m.set(r.tag, []);
    m.get(r.tag)!.push(r);
  }
  return m;
}

export function SamplesView({ run, compact = false }: { run: RunData; compact?: boolean }) {
  const tags = useMemo(() => byTag(run.media), [run.media, run.media.length]);
  if (!tags.size) return compact ? null : <p className="muted">This run has not logged any images yet.</p>;
  return (
    <div className="sample-grid">
      {[...tags.entries()].map(([tag, items]) => <SampleCard key={tag} runId={run.id} tag={tag} items={items} compact={compact} />)}
    </div>
  );
}

// ---------------------------------------------------------------- gates

export function GatesView({ run }: { run: RunData }) {
  const gates = run.meta?.gates ?? [];
  if (!gates.length) return <p className="muted">This run defines no gates (pass/fail checks).</p>;
  return (
    <div className="table-wrap">
      <table>
        <thead>
          <tr><th>Result</th><th>Check</th><th className="num">Value</th><th>Threshold</th><th>Stage</th><th>What it tells you</th><th>Updated</th></tr>
        </thead>
        <tbody>
          {gates.map((g) => (
            <tr key={g.name}>
              <td><GateBadge status={g.status} /></td>
              <td style={{ fontWeight: 550 }}>{g.name}</td>
              <td className="num">{typeof g.value === "number" ? fmtNum(g.value) : g.value === null || g.value === undefined ? "–" : String(g.value)}</td>
              <td>{g.threshold}</td>
              <td className="muted">{g.stage ?? ""}</td>
              <td className="muted" style={{ maxWidth: 420 }}>{g.description}</td>
              <td className="muted num" style={{ whiteSpace: "nowrap" }}>{fmtClock(g.updated)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

// ---------------------------------------------------------------- hyperparameters

/** Nested config as dotted keys: {a: {b: 1}} -> [["a.b", 1]]. */
function flatten(obj: unknown, prefix = "", out: [string, unknown][] = []): [string, unknown][] {
  if (obj && typeof obj === "object" && !Array.isArray(obj)) {
    for (const [k, v] of Object.entries(obj as Record<string, unknown>)) flatten(v, prefix ? `${prefix}.${k}` : k, out);
  } else {
    out.push([prefix, obj]);
  }
  return out;
}

function show(v: unknown): string {
  if (v === undefined) return "";
  if (typeof v === "number") return Number.isInteger(v) ? String(v) : fmtNum(v, 6);
  if (typeof v === "string") return v;
  return JSON.stringify(v);
}

/** Hyperparameters of one or more runs side by side: searchable, optionally only the keys that differ. */
export function ConfigView({ runs }: { runs: RunData[] }) {
  const [q, setQ] = useState("");
  const [onlyDiff, setOnlyDiff] = useState(false);
  const flats = runs.map((r) => new Map(flatten(r.meta?.config ?? {})));
  const keys: string[] = [];
  for (const f of flats) for (const k of f.keys()) if (!keys.includes(k)) keys.push(k);
  const comparing = runs.length > 1;
  const rows = keys.filter((k) => {
    if (q && !k.toLowerCase().includes(q.toLowerCase()) && !flats.some((f) => show(f.get(k)).toLowerCase().includes(q.toLowerCase()))) return false;
    const vals = flats.map((f) => show(f.get(k)));
    const diff = new Set(vals).size > 1;
    return !onlyDiff || diff;
  });
  const sections = new Map<string, string[]>();
  for (const k of rows) {
    const sec = k.includes(".") ? k.split(".")[0] : "";
    if (!sections.has(sec)) sections.set(sec, []);
    sections.get(sec)!.push(k);
  }
  if (!keys.length) return <p className="muted">This run logged no hyperparameters.</p>;
  return (
    <div>
      <div className="controls">
        <input className="input" style={{ width: 240 }} placeholder="Find a hyperparameter" value={q} onChange={(e) => setQ(e.target.value)} aria-label="Find a hyperparameter" />
        {comparing && (
          <label className="control">
            <input type="checkbox" checked={onlyDiff} onChange={(e) => setOnlyDiff(e.target.checked)} />
            Only rows that differ
          </label>
        )}
        <span className="faint">{rows.length} of {keys.length} values</span>
      </div>
      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Hyperparameter</th>
              {runs.map((r, i) => (
                <th key={r.id}>
                  {comparing && <span className="swatch-line" style={{ background: seriesColor(i), marginRight: 6 }} />}
                  {comparing ? runLabel(r, runs) : "Value"}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {[...sections.entries()].map(([sec, ks]) => (
              <SectionRows key={sec} sec={sec} ks={ks} flats={flats} comparing={comparing} />
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function SectionRows({ sec, ks, flats, comparing }: { sec: string; ks: string[]; flats: Map<string, unknown>[]; comparing: boolean }) {
  return (
    <>
      {sec && (
        <tr className="section-row"><td colSpan={flats.length + 1}>{sec}</td></tr>
      )}
      {ks.map((k) => {
        const vals = flats.map((f) => show(f.get(k)));
        const diff = comparing && new Set(vals).size > 1;
        return (
          <tr key={k} className={diff ? "diff" : ""} title={diff ? "Differs between the compared runs" : undefined}>
            <td className="key-cell">{sec ? k.slice(sec.length + 1) : k}</td>
            {vals.map((v, i) => <td key={i} className="key-cell" style={{ wordBreak: "break-word" }}>{v}</td>)}
          </tr>
        );
      })}
    </>
  );
}

// ---------------------------------------------------------------- model

export function ModelView({ run }: { run: RunData }) {
  const models = run.meta?.models ?? [];
  if (!models.length) return <p className="muted">This run described no modules.</p>;
  const total = models.reduce((a, m) => a + m.params, 0);
  const trained = models.reduce((a, m) => a + m.trainable_params, 0);
  const sorted = [...models].sort((a, b) => b.params - a.params);
  const parts = sorted.length > 6
    ? [...sorted.slice(0, 5), { name: "Other", params: sorted.slice(5).reduce((a, m) => a + m.params, 0) }]
    : sorted;
  return (
    <div>
      <div className="tiles">
        <div className="tile"><div className="tile-label">Parameters, all modules</div><div className="tile-value num">{fmtParams(total)}</div><div className="tile-foot">{models.length} modules</div></div>
        <div className="tile"><div className="tile-label">Trained in this run</div><div className="tile-value num">{fmtParams(trained)}</div><div className="tile-foot">{total ? Math.round((trained / total) * 100) : 0}% of all weights</div></div>
        <div className="tile"><div className="tile-label">Reused, frozen</div><div className="tile-value num">{fmtParams(total - trained)}</div><div className="tile-foot">not updated by this run</div></div>
        <div className="tile"><div className="tile-label">Weights in memory (fp32)</div><div className="tile-value num">{fmtNum((total * 4) / 2 ** 20, 3)}<span className="tile-unit">MB</span></div><div className="tile-foot">+ Adam state {fmtNum((trained * 12) / 2 ** 20, 3)} MB</div></div>
      </div>
      <section className="card" style={{ marginBottom: 14 }}>
        <div className="card-title">Where the parameters are</div>
        <div className="segbar" role="img" aria-label={parts.map((p) => `${p.name} ${fmtParams(p.params)}`).join(", ")}>
          {parts.map((p, i) => {
            const share = total ? p.params / total : 0;
            if (share <= 0) return null;
            return (
              <div key={p.name} style={{ flex: share, background: seriesColor(i), color: i === 3 ? "#0b0b0b" : "#fff" }} title={`${p.name}: ${fmtParams(p.params)} (${Math.round(share * 100)}%)`}>
                {share > 0.08 ? `${Math.round(share * 100)}%` : ""}
              </div>
            );
          })}
        </div>
        <div className="legend">
          {parts.map((p, i) => (
            <span key={p.name} className="legend-item"><span className="swatch-dot" style={{ background: seriesColor(i), borderRadius: 2 }} />{p.name}</span>
          ))}
        </div>
      </section>
      <div className="table-wrap">
        <table>
          <thead><tr><th>Module</th><th>Role</th><th className="num">Parameters</th><th className="num">Trained here</th><th>Weights come from</th><th>Notes</th></tr></thead>
          <tbody>
            {sorted.map((m) => (
              <tr key={m.name}>
                <td style={{ fontWeight: 550 }}>{m.name}</td>
                <td className="muted">{m.role}</td>
                <td className="num">{fmtInt(m.params)}</td>
                <td className="num">{m.trainable_params ? fmtInt(m.trainable_params) : "frozen"}</td>
                <td>{m.source}</td>
                <td className="muted" style={{ maxWidth: 420 }}>{m.description}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

// ---------------------------------------------------------------- log

const LEVEL = {
  info: { kind: "ring" as const, color: "var(--neutral)", label: "info" },
  warn: { kind: "bang" as const, color: "var(--warning)", label: "warning" },
  error: { kind: "cross" as const, color: "var(--critical)", label: "error" },
};

export function LogView({ run }: { run: RunData }) {
  const [levels, setLevels] = useState<Record<string, boolean>>({ info: true, warn: true, error: true });
  const [newestFirst, setNewestFirst] = useState(true);
  const ev: EventRecord[] = run.events.filter((e) => levels[e.level] ?? true);
  const list = newestFirst ? [...ev].reverse() : ev;
  return (
    <div>
      <div className="controls">
        {(["info", "warn", "error"] as const).map((l) => (
          <label key={l} className="control">
            <input type="checkbox" checked={levels[l]} onChange={(e) => setLevels({ ...levels, [l]: e.target.checked })} />
            <Icon kind={LEVEL[l].kind} color={LEVEL[l].color} /> {LEVEL[l].label} ({run.events.filter((e) => e.level === l).length})
          </label>
        ))}
        <label className="control">
          <input type="checkbox" checked={newestFirst} onChange={(e) => setNewestFirst(e.target.checked)} /> Newest first
        </label>
      </div>
      {!list.length ? <p className="muted">Nothing logged.</p> : (
        <div className="table-wrap log">
          {list.map((e, i) => {
            const L = LEVEL[e.level as keyof typeof LEVEL] ?? LEVEL.info;
            return (
              <div key={i} className="log-row">
                <span title={L.label}><Icon kind={L.kind} color={L.color} /></span>
                <span className="faint">{fmtClock(e.t)}</span>
                <span className="faint" style={{ overflow: "hidden", textOverflow: "ellipsis" }}>{e.stage ?? ""}</span>
                <pre>{e.msg}</pre>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}

// ---------------------------------------------------------------- overview

export function OverviewView({ run, runs, opt, setOpt }: { run: RunData; runs: RunData[]; opt: ViewOptions; setOpt: (o: ViewOptions) => void }) {
  const meta = run.meta!;
  const gates = meta.gates ?? [];
  const env = meta.environment ?? {};
  const [, tick] = useState(0);
  useEffect(() => {
    const t = window.setInterval(() => tick((x) => x + 1), 5000);
    return () => window.clearInterval(t);
  }, []);
  return (
    <div>
      {meta.notes?.length > 0 && (
        <div className="notes">
          {meta.notes.map((n, i) => (
            <section key={i} className="card">
              <div className="card-title">{n.title}</div>
              <div className="note-body">
                {n.body.split(/\n\s*\n/).map((para, j) => <p key={j} style={{ margin: "6px 0 0" }}>{para.replace(/\s*\n\s*/g, " ")}</p>)}
              </div>
            </section>
          ))}
        </div>
      )}
      {gates.length > 0 && (
        <>
          <div className="group-title"><h2>Gates</h2><span className="faint">checks this experiment must pass before moving on</span></div>
          <GatesView run={run} />
        </>
      )}
      <div className="group-title"><h2>Key metrics</h2><span className="faint">all charts are in the Charts tab</span></div>
      <ChartsView runs={runs} opt={opt} setOpt={setOpt} onlyHeadline />
      {run.media.length > 0 && (
        <>
          <div className="group-title"><h2>Latest samples</h2></div>
          <SamplesView run={run} compact />
        </>
      )}
      <p className="faint" style={{ marginTop: 24, fontSize: 12 }}>
        {Object.entries(env).map(([k, v]) => `${k} ${String(v)}`).join(" · ")} · last write {fmtDate(meta.updated)}
      </p>
    </div>
  );
}
