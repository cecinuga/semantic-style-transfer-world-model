// A dependency-free SVG line chart made for training curves: raw values as a faint
// line, the smoothed curve on top, a crosshair that snaps to the nearest logged step
// and one tooltip listing every series there. Keyboard: focus the chart, then use
// the arrow keys to move the crosshair and Escape to leave.

import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { fmtNum, logTicks, nearestIndex, niceDomain, niceTicks, quantile } from "../format";

export interface ChartSeries {
  key: string;
  label: string;
  color: string;
  xs: number[];
  raw: number[];
  smooth: number[];
}

interface Props {
  series: ChartSeries[];
  xFormat: (x: number) => string;
  xTitle: string;
  yScale: "linear" | "log";
  unit?: string;
  target?: number | null;
  ignoreOutliers?: boolean;
  showRaw?: boolean;
  height?: number;
  ariaLabel: string;
}

const M = { top: 10, right: 14, bottom: 26, left: 54 };

function useWidth(ref: React.RefObject<HTMLDivElement | null>) {
  const [w, setW] = useState(0);
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    setW(el.clientWidth);
    const ro = new ResizeObserver((entries) => setW(entries[0].contentRect.width));
    ro.observe(el);
    return () => ro.disconnect();
  }, [ref]);
  return w;
}

/** Keep at most ~2 points per pixel: first, min, max and last of each pixel bucket. */
function decimate(xs: number[], ys: number[], toPx: (x: number) => number, maxPx: number) {
  if (xs.length <= maxPx * 2) return { xs, ys };
  const ox: number[] = [];
  const oy: number[] = [];
  let bucket = -1;
  let first = -1, lo = -1, hi = -1, last = -1;
  const flush = () => {
    if (first < 0) return;
    const idx = Array.from(new Set([first, lo, hi, last])).sort((a, b) => a - b);
    for (const i of idx) {
      ox.push(xs[i]);
      oy.push(ys[i]);
    }
  };
  for (let i = 0; i < xs.length; i++) {
    const b = Math.floor(toPx(xs[i]));
    if (b !== bucket) {
      flush();
      bucket = b;
      first = lo = hi = last = i;
    } else {
      if (ys[i] < ys[lo]) lo = i;
      if (ys[i] > ys[hi]) hi = i;
      last = i;
    }
  }
  flush();
  return { xs: ox, ys: oy };
}

function pathFor(xs: number[], ys: number[], sx: (x: number) => number, sy: (y: number) => number, log: boolean) {
  let d = "";
  let pen = false;
  let prevX = -Infinity;
  for (let i = 0; i < xs.length; i++) {
    const y = ys[i];
    if (!Number.isFinite(y) || (log && y <= 0)) {
      pen = false;
      continue;
    }
    const x = xs[i];
    const cmd = pen && x >= prevX ? "L" : "M";
    d += `${cmd}${sx(x).toFixed(1)},${sy(y).toFixed(1)}`;
    pen = true;
    prevX = x;
  }
  return d;
}

export function LineChart({
  series, xFormat, xTitle, yScale, unit = "", target, ignoreOutliers = false, showRaw = true,
  height = 210, ariaLabel,
}: Props) {
  const wrapRef = useRef<HTMLDivElement>(null);
  const width = useWidth(wrapRef);
  const [hoverX, setHoverX] = useState<number | null>(null);
  const clipId = useMemo(() => "clip-" + Math.random().toString(36).slice(2), []);
  const log = yScale === "log";

  const plotW = Math.max(10, width - M.left - M.right);
  const plotH = height - M.top - M.bottom;

  const dom = useMemo(() => {
    let xMin = Infinity, xMax = -Infinity;
    const ys: number[] = [];
    for (const s of series) {
      if (!s.xs.length) continue;
      xMin = Math.min(xMin, s.xs[0]);
      xMax = Math.max(xMax, s.xs[s.xs.length - 1]);
      const src = showRaw ? s.raw : s.smooth;
      for (const v of src) if (Number.isFinite(v) && (!log || v > 0)) ys.push(v);
      if (showRaw) for (const v of s.smooth) if (Number.isFinite(v) && (!log || v > 0)) ys.push(v);
    }
    if (!ys.length || !Number.isFinite(xMin)) return null;
    ys.sort((a, b) => a - b);
    let yMin = ys[0], yMax = ys[ys.length - 1];
    if (ignoreOutliers && ys.length > 20) {
      const qlo = quantile(ys, 0.02), qhi = quantile(ys, 0.98);
      const pad = (qhi - qlo) * 0.1;
      yMin = Math.max(yMin, log ? qlo / 1.2 : qlo - pad);
      yMax = Math.min(yMax, log ? qhi * 1.2 : qhi + pad);
    }
    if (target !== null && target !== undefined && Number.isFinite(target) && (!log || target > 0)) {
      yMin = Math.min(yMin, target);
      yMax = Math.max(yMax, target);
    }
    if (xMin === xMax) { xMin -= 1; xMax += 1; }
    let y0: number, y1: number, yt: number[];
    if (log) {
      if (yMax / yMin < 1.05) { yMin /= 1.05; yMax *= 1.05; }
      const pad = Math.pow(yMax / yMin, 0.04);
      y0 = yMin / pad;
      y1 = yMax * pad;
      yt = logTicks(y0, y1);
      if (yt.length < 2) {
        const l0 = Math.log10(y0), l1 = Math.log10(y1);
        yt = [0.15, 0.5, 0.85].map((f) => Math.pow(10, l0 + f * (l1 - l0)));
      }
    } else {
      [y0, y1] = niceDomain(yMin, yMax, Math.max(3, Math.round(plotH / 45)));
      yt = niceTicks(y0, y1, Math.max(3, Math.round(plotH / 45)));
    }
    return { xMin, xMax, y0, y1, yt };
  }, [series, showRaw, log, ignoreOutliers, target, plotH]);

  const sx = (x: number) => (dom ? M.left + ((x - dom.xMin) / (dom.xMax - dom.xMin)) * plotW : 0);
  const sy = (y: number) => {
    if (!dom) return 0;
    const f = log
      ? (Math.log10(y) - Math.log10(dom.y0)) / (Math.log10(dom.y1) - Math.log10(dom.y0))
      : (y - dom.y0) / (dom.y1 - dom.y0);
    return M.top + (1 - f) * plotH;
  };

  const paths = useMemo(() => {
    if (!dom || width === 0) return [];
    const toPx = (x: number) => ((x - dom.xMin) / (dom.xMax - dom.xMin)) * plotW;
    return series.map((s) => {
      const r = decimate(s.xs, s.raw, toPx, plotW);
      const m = decimate(s.xs, s.smooth, toPx, plotW);
      return { key: s.key, color: s.color, raw: pathFor(r.xs, r.ys, sx, sy, log), smooth: pathFor(m.xs, m.ys, sx, sy, log) };
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [series, dom, width, plotW, plotH, log]);

  useEffect(() => setHoverX(null), [series.length]);

  if (!series.some((s) => s.xs.length)) {
    return <div className="chart-empty">No data yet</div>;
  }

  const xTicks = dom ? niceTicks(dom.xMin, dom.xMax, Math.max(2, Math.floor(plotW / 95))) : [];

  // hover: snap to the logged x nearest to the pointer, across all series
  const snap = (x: number) => {
    let best: number | null = null;
    for (const s of series) {
      const i = nearestIndex(s.xs, x);
      if (i >= 0 && (best === null || Math.abs(s.xs[i] - x) < Math.abs(best - x))) best = s.xs[i];
    }
    return best;
  };
  const onMove = (e: React.PointerEvent<SVGRectElement>) => {
    if (!dom) return;
    const rect = (e.currentTarget.ownerSVGElement as SVGSVGElement).getBoundingClientRect();
    const px = e.clientX - rect.left;
    const x = dom.xMin + ((px - M.left) / plotW) * (dom.xMax - dom.xMin);
    setHoverX(snap(x));
  };
  const onKey = (e: React.KeyboardEvent<SVGSVGElement>) => {
    const main = series.find((s) => s.xs.length);
    if (!main) return;
    if (e.key === "Escape") return setHoverX(null);
    if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
    e.preventDefault();
    const i = hoverX === null ? main.xs.length - 1 : nearestIndex(main.xs, hoverX);
    const j = Math.min(main.xs.length - 1, Math.max(0, i + (e.key === "ArrowRight" ? 1 : -1) * (e.shiftKey ? 10 : 1)));
    setHoverX(main.xs[j]);
  };

  const rows = hoverX === null ? [] : series.flatMap((s) => {
    const i = nearestIndex(s.xs, hoverX);
    if (i < 0) return [];
    return [{ s, i, x: s.xs[i] }];
  });
  const hx = hoverX === null ? 0 : sx(hoverX);
  const tipLeft = hx + 14 + 220 > width ? Math.max(0, hx - 14 - 220) : hx + 14;
  const u = unit ? ` ${unit}` : "";

  return (
    <div className="chart-wrap" ref={wrapRef}>
      {width > 0 && dom && (
        <svg
          className="chart-svg"
          width={width}
          height={height}
          role="img"
          aria-label={ariaLabel}
          tabIndex={0}
          onKeyDown={onKey}
          onBlur={() => setHoverX(null)}
        >
          <defs>
            <clipPath id={clipId}>
              <rect x={M.left} y={M.top - 2} width={plotW} height={plotH + 4} />
            </clipPath>
          </defs>
          <g className="grid">
            {dom.yt.map((t) => (
              <line key={t} x1={M.left} x2={M.left + plotW} y1={sy(t)} y2={sy(t)} />
            ))}
          </g>
          <line className="axis-line" x1={M.left} x2={M.left + plotW} y1={M.top + plotH} y2={M.top + plotH} />
          {dom.yt.map((t) => (
            <text key={t} x={M.left - 8} y={sy(t)} textAnchor="end" dominantBaseline="middle">
              {fmtNum(t, 3)}
            </text>
          ))}
          {xTicks.map((t) => (
            <text key={t} x={sx(t)} y={M.top + plotH + 17} textAnchor="middle">
              {xFormat(t)}
            </text>
          ))}
          <g clipPath={`url(#${clipId})`}>
            {target !== null && target !== undefined && Number.isFinite(target) && (!log || target > 0) && (
              <>
                <line className="target" x1={M.left} x2={M.left + plotW} y1={sy(target)} y2={sy(target)} />
                <text x={M.left + 4} y={sy(target) - 4} style={{ fontSize: 10.5 }}>
                  target {fmtNum(target)}
                </text>
              </>
            )}
            {showRaw && paths.map((p) => <path key={p.key + "-raw"} className="raw" d={p.raw} style={{ stroke: p.color }} />)}
            {paths.map((p) => <path key={p.key} className="smooth" d={p.smooth} style={{ stroke: p.color }} />)}
          </g>
          {hoverX !== null && (
            <g>
              <line className="crosshair" x1={hx} x2={hx} y1={M.top} y2={M.top + plotH} />
              {rows.map(({ s, i }) => {
                const y = s.smooth[i];
                if (!Number.isFinite(y) || (log && y <= 0)) return null;
                return <circle key={s.key} className="hover-dot" cx={sx(s.xs[i])} cy={sy(y)} r={4.5} style={{ fill: s.color }} />;
              })}
            </g>
          )}
          <rect
            x={M.left}
            y={M.top}
            width={plotW}
            height={plotH}
            fill="transparent"
            onPointerMove={onMove}
            onPointerLeave={() => setHoverX(null)}
          />
        </svg>
      )}
      {hoverX !== null && rows.length > 0 && (
        <div className="tooltip" style={{ left: tipLeft, top: 8 }}>
          <div className="tooltip-head">
            {xTitle} {xFormat(hoverX)}
          </div>
          {rows.map(({ s, i }) => (
            <div key={s.key}>
              <div className="tooltip-row">
                <span className="swatch-line" style={{ background: s.color }} />
                <span className="l">{s.label}</span>
                <span className="v">{fmtNum(s.smooth[i])}{u}</span>
              </div>
              {showRaw && s.raw[i] !== s.smooth[i] && (
                <div className="tooltip-row">
                  <span />
                  <span className="raw">raw {fmtNum(s.raw[i])}{u}</span>
                </div>
              )}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

/** A 12-point trend line for stat tiles. */
export function Sparkline({ values, color = "var(--series-1)", width = 72, height = 22 }: {
  values: number[]; color?: string; width?: number; height?: number;
}) {
  if (values.length < 2) return null;
  const n = 12;
  const step = Math.max(1, Math.floor(values.length / n));
  const pts: number[] = [];
  for (let i = Math.max(0, values.length - n * step); i < values.length; i += step) pts.push(values[i]);
  if (pts[pts.length - 1] !== values[values.length - 1]) pts.push(values[values.length - 1]);
  const lo = Math.min(...pts), hi = Math.max(...pts);
  const sy = (v: number) => (hi === lo ? height / 2 : 2 + (1 - (v - lo) / (hi - lo)) * (height - 4));
  const d = pts.map((v, i) => `${i ? "L" : "M"}${((i / (pts.length - 1)) * (width - 4) + 2).toFixed(1)},${sy(v).toFixed(1)}`).join("");
  return (
    <svg width={width} height={height} aria-hidden="true">
      <path d={d} fill="none" style={{ stroke: color }} strokeWidth={1.5} strokeLinejoin="round" strokeLinecap="round" />
      <circle cx={width - 2} cy={sy(pts[pts.length - 1])} r={2.5} style={{ fill: color }} />
    </svg>
  );
}
