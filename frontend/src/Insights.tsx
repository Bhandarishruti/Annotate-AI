import { useEffect, useState } from "react";
import { api, ProjectStats } from "./api";

const SRC: [keyof ProjectStats["sources"], string, string][] = [
  ["manual", "Drawn by hand", "#94a3b8"],
  ["sam", "SAM outline", "#22d3ee"],
  ["model", "AI box, accepted", "#34d399"],
  ["model_edited", "AI box, corrected", "#fbbf24"],
];

/** Donut: how the accepted boxes were made (by hand, SAM, AI accepted, AI corrected). */
export function Donut({ stats, size = 92 }: { stats: ProjectStats; size?: number }) {
  const total = stats.n_boxes || 1;
  const r = 34, c = 2 * Math.PI * r;
  let off = 0;
  const ai = stats.sources.sam + stats.sources.model + stats.sources.model_edited;
  return (
    <svg width={size} height={size} viewBox="0 0 90 90" className="donut" aria-label="how boxes were made">
      <circle cx="45" cy="45" r={r} fill="none" stroke="#ffffff14" strokeWidth="11" />
      {SRC.map(([k, , col]) => {
        const len = (stats.sources[k] / total) * c;
        const el = (
          <circle key={k} cx="45" cy="45" r={r} fill="none" stroke={col} strokeWidth="11"
                  strokeDasharray={`${len} ${c - len}`} strokeDashoffset={-off} transform="rotate(-90 45 45)" />
        );
        off += len;
        return el;
      })}
      <text x="45" y="43" textAnchor="middle" className="dn">{stats.n_boxes ? Math.round((100 * ai) / stats.n_boxes) : 0}%</text>
      <text x="45" y="56" textAnchor="middle" className="dk">with AI</text>
    </svg>
  );
}

/** Stacked bar: accepted boxes per label in the label colours. */
export function LabelBar({ stats }: { stats: ProjectStats }) {
  const total = stats.n_boxes || 1;
  return (
    <div className="stackbar" title="accepted boxes per label">
      {stats.labels.filter((l) => l.n > 0).map((l) => (
        <i key={l.id} style={{ width: `${(100 * l.n) / total}%`, background: l.color }} title={`${l.name}: ${l.n}`} />
      ))}
    </div>
  );
}

/** Insights panel in the editor: boxes per label (bars) and how the boxes were made (donut). Reloads when `refresh` changes. */
export default function Insights({ projectId, refresh }: { projectId: number; refresh: unknown }) {
  const [s, setS] = useState<ProjectStats | null>(null);
  useEffect(() => { api.stats(projectId).then(setS).catch(() => undefined); }, [projectId, refresh]);
  if (!s) return null;
  const max = Math.max(1, ...s.labels.map((l) => l.n));
  return (
    <div className="insights">
      <h3>Insights</h3>
      <div className="ins-top">
        <Donut stats={s} />
        <div className="ins-legend">
          {SRC.map(([k, name, col]) => (
            <div key={k}><i style={{ background: col }} />{name} <b>{s.sources[k]}</b></div>
          ))}
        </div>
      </div>
      <div className="ins-bars">
        {s.labels.map((l) => (
          <div key={l.id} className="ins-row">
            <span className="ins-name">{l.name}</span>
            <span className="ins-track"><i style={{ width: `${(100 * l.n) / max}%`, background: l.color, boxShadow: `0 0 8px ${l.color}88` }} /></span>
            <b>{l.n}</b>
          </div>
        ))}
      </div>
    </div>
  );
}
