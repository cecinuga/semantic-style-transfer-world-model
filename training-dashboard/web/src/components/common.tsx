// Small shared pieces: status icons with labels (never colour alone), goal chips, tiles.

import type { GateStatus, Goal, RunStatus } from "../api";

type IconKind = "check" | "cross" | "bang" | "dot" | "ring" | "square" | "clock";

export function Icon({ kind, color, pulse = false }: { kind: IconKind; color: string; pulse?: boolean }) {
  const common = { className: "status-icon" + (pulse ? " pulse" : ""), viewBox: "0 0 16 16", "aria-hidden": true };
  switch (kind) {
    case "check":
      return (
        <svg {...common}>
          <circle cx="8" cy="8" r="7" style={{ fill: color }} />
          <path d="M4.8 8.3 7 10.4 11.2 5.9" fill="none" stroke="#fff" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
        </svg>
      );
    case "cross":
      return (
        <svg {...common}>
          <circle cx="8" cy="8" r="7" style={{ fill: color }} />
          <path d="M5.5 5.5 10.5 10.5M10.5 5.5 5.5 10.5" stroke="#fff" strokeWidth="1.8" strokeLinecap="round" />
        </svg>
      );
    case "bang":
      return (
        <svg {...common}>
          <path d="M8 1.2 15 14H1z" style={{ fill: color }} strokeLinejoin="round" />
          <path d="M8 6v3.6" stroke="#0b0b0b" strokeWidth="1.7" strokeLinecap="round" />
          <circle cx="8" cy="11.7" r="0.95" fill="#0b0b0b" />
        </svg>
      );
    case "square":
      return (
        <svg {...common}>
          <circle cx="8" cy="8" r="7" style={{ fill: color }} />
          <rect x="5.3" y="5.3" width="5.4" height="5.4" rx="1" fill="#fff" />
        </svg>
      );
    case "dot":
      return (
        <svg {...common}>
          <circle cx="8" cy="8" r="7" style={{ fill: color, opacity: 0.2 }} />
          <circle cx="8" cy="8" r="3.6" style={{ fill: color }} />
        </svg>
      );
    case "clock":
      return (
        <svg {...common}>
          <circle cx="8" cy="8" r="6.2" fill="none" style={{ stroke: color }} strokeWidth="1.6" />
          <path d="M8 4.6V8l2.2 1.6" fill="none" style={{ stroke: color }} strokeWidth="1.6" strokeLinecap="round" />
        </svg>
      );
    default:
      return (
        <svg {...common}>
          <circle cx="8" cy="8" r="6.2" fill="none" style={{ stroke: color }} strokeWidth="1.6" />
        </svg>
      );
  }
}

const RUN_STATUS: Record<string, { kind: IconKind; color: string; label: string; pulse?: boolean }> = {
  running: { kind: "dot", color: "var(--accent)", label: "Running", pulse: true },
  done: { kind: "check", color: "var(--good)", label: "Done" },
  failed: { kind: "cross", color: "var(--critical)", label: "Failed" },
  stopped: { kind: "square", color: "var(--serious)", label: "Stopped" },
  stalled: { kind: "bang", color: "var(--warning)", label: "No updates for 2+ min" },
  pending: { kind: "ring", color: "var(--neutral)", label: "Pending" },
};

export function StatusBadge({ status, compact = false }: { status: RunStatus; compact?: boolean }) {
  const s = RUN_STATUS[status] ?? { kind: "ring" as IconKind, color: "var(--neutral)", label: status };
  return (
    <span className="status" title={s.label}>
      <Icon kind={s.kind} color={s.color} pulse={s.pulse} />
      {compact ? <span className="sr-only">{s.label}</span> : <span>{s.label}</span>}
    </span>
  );
}

const GATE: Record<GateStatus, { kind: IconKind; color: string; label: string }> = {
  pass: { kind: "check", color: "var(--good)", label: "Pass" },
  fail: { kind: "cross", color: "var(--critical)", label: "Fail" },
  warn: { kind: "bang", color: "var(--warning)", label: "Warning" },
  pending: { kind: "clock", color: "var(--neutral)", label: "Not measured yet" },
};

export function GateBadge({ status }: { status: GateStatus }) {
  const g = GATE[status] ?? GATE.pending;
  return (
    <span className="status">
      <Icon kind={g.kind} color={g.color} />
      <span>{g.label}</span>
    </span>
  );
}

export function GoalChip({ goal }: { goal: Goal }) {
  if (!goal) return null;
  return (
    <span className="goal" title={goal === "min" ? "Lower is better" : "Higher is better"}>
      <svg width="10" height="10" viewBox="0 0 10 10" aria-hidden="true">
        <path d={goal === "min" ? "M5 1v7M2 5.5 5 8.5 8 5.5" : "M5 9V2M2 4.5 5 1.5 8 4.5"} fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
      </svg>
      {goal === "min" ? "lower is better" : "higher is better"}
    </span>
  );
}

/** Categorical colour of a run's slot; at most 8 runs are shown, so no colour is reused. */
export function seriesColor(slot: number): string {
  return `var(--series-${(slot % 8) + 1})`;
}
