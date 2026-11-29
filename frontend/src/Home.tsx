import { useEffect, useMemo, useState } from "react";
import { api, ClassMeta, Project, ProjectStats } from "./api";
import { Donut, LabelBar } from "./Insights";
import "./home.css";

/** Animated hero graphic: an image gets scanned, then boxes and a mask appear (what the AI does for the user). */
function Hero() {
  return (
    <svg className="hero-svg" viewBox="0 0 380 240" role="img" aria-label="AI proposes boxes and masks on an image">
      <defs>
        <linearGradient id="sky" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor="#1e3a8a" /><stop offset="1" stopColor="#7c3aed" />
        </linearGradient>
        <linearGradient id="scan" x1="0" y1="0" x2="1" y2="0">
          <stop offset="0" stopColor="#22d3ee" stopOpacity="0" />
          <stop offset=".5" stopColor="#22d3ee" stopOpacity=".9" />
          <stop offset="1" stopColor="#22d3ee" stopOpacity="0" />
        </linearGradient>
        <clipPath id="frame"><rect x="20" y="20" width="340" height="200" rx="14" /></clipPath>
      </defs>
      <g clipPath="url(#frame)">
        <rect x="20" y="20" width="340" height="200" fill="url(#sky)" />
        <circle cx="300" cy="70" r="26" fill="#fbbf24" opacity=".85" />
        <path d="M20 170 L90 110 L140 150 L210 95 L290 160 L360 120 L360 220 L20 220Z" fill="#0f172a" opacity=".8" />
        <rect x="20" y="180" width="340" height="40" fill="#0b1220" />
        {/* a car, a person, a tree: simple shapes the AI "finds" */}
        <rect x="70" y="150" width="80" height="30" rx="8" fill="#f472b6" />
        <circle cx="90" cy="182" r="8" fill="#111827" /><circle cx="130" cy="182" r="8" fill="#111827" />
        <circle cx="230" cy="128" r="9" fill="#fde68a" /><rect x="222" y="138" width="16" height="40" rx="6" fill="#34d399" />
        <polygon points="300,178 288,150 296,150 284,128 316,128 304,150 312,150" fill="#16a34a" />
        <rect className="scanline" x="20" y="20" width="60" height="200" fill="url(#scan)" />
      </g>
      <rect x="20" y="20" width="340" height="200" rx="14" fill="none" stroke="#475569" strokeWidth="1.5" />

      <g className="bx b1"><rect x="64" y="142" width="92" height="46" rx="3" /><text x="64" y="136">car 0.94</text></g>
      <g className="bx b2"><rect x="214" y="116" width="40" height="66" rx="3" /><text x="214" y="110">person 0.91</text></g>
      <polygon className="mask" points="300,180 286,150 294,150 282,126 318,126 306,150 314,150" />
      <g className="bx b3"><rect x="278" y="118" width="48" height="66" rx="3" /><text x="278" y="112">tree 0.88</text></g>
    </svg>
  );
}

/** Progress ring (labeled images / all images). */
function Ring({ value, total }: { value: number; total: number }) {
  const pct = total ? Math.min(1, value / total) : 0;
  const r = 24, c = 2 * Math.PI * r;
  return (
    <svg className="ring" viewBox="0 0 60 60" aria-label={`${Math.round(pct * 100)}% labeled`}>
      <circle cx="30" cy="30" r={r} className="ring-bg" />
      <circle cx="30" cy="30" r={r} className="ring-fg" strokeDasharray={`${c * pct} ${c}`} transform="rotate(-90 30 30)" />
      <text x="30" y="34" textAnchor="middle">{Math.round(pct * 100)}%</text>
    </svg>
  );
}

const ACCENTS = ["#22d3ee", "#a78bfa", "#f472b6", "#34d399", "#fbbf24", "#60a5fa"];

/** Start page: stats over all projects, one card per project. Each project has its own images and labels. */
export default function Home({ onOpen }: { onOpen: (id: number) => void }) {
  const [projects, setProjects] = useState<Project[]>([]);
  const [labels, setLabels] = useState<Record<number, ClassMeta[]>>({});
  const [stats, setStats] = useState<Record<number, ProjectStats>>({});
  const [name, setName] = useState("");
  const [desc, setDesc] = useState("");
  const [err, setErr] = useState("");

  const load = () =>
    api.projects().then((ps) => {
      setProjects(ps);
      ps.forEach((p) => {
        api.classes(p.id).then((cs) => setLabels((m) => ({ ...m, [p.id]: cs }))).catch(() => undefined);
        api.stats(p.id).then((st) => setStats((m) => ({ ...m, [p.id]: st }))).catch(() => undefined);
      });
    }).catch((e) => setErr(e.message));
  useEffect(() => { load(); }, []);

  const totals = useMemo(() => ({
    projects: projects.length,
    images: projects.reduce((a, p) => a + p.n_images, 0),
    labeled: projects.reduce((a, p) => a + p.n_labeled, 0),
    labels: projects.reduce((a, p) => a + p.n_labels, 0),
    boxes: Object.values(stats).reduce((a, s) => a + s.n_boxes, 0),
    own: projects.filter((p) => p.model_dir).length,
  }), [projects, stats]);

  const create = async () => {
    if (!name.trim()) return;
    try {
      const p = await api.createProject(name.trim(), desc.trim());
      setName(""); setDesc(""); setErr("");
      onOpen(p.id);
    } catch (e) { setErr((e as Error).message); }
  };

  const remove = async (p: Project) => {
    if (!window.confirm(`Delete project "${p.name}" with ${p.n_images} images and all its labels? This cannot be undone.`)) return;
    await api.deleteProject(p.id);
    load();
  };

  const tiles: [string, string | number, string][] = [
    ["Projects", totals.projects, "#22d3ee"],
    ["Images", totals.images.toLocaleString(), "#a78bfa"],
    ["Labeled", totals.images ? `${Math.round((100 * totals.labeled) / totals.images)}%` : "0%", "#34d399"],
    ["Boxes", totals.boxes.toLocaleString(), "#f472b6"],
    ["Labels", totals.labels, "#fb7185"],
    ["Own AI models", totals.own, "#fbbf24"],
  ];

  return (
    <div className="dash">
      <div className="glow g1" /><div className="glow g2" />
      <section className="hero">
        <div className="hero-text">
          <span className="pill">AI-assisted annotation</span>
          <h1>Annota<span className="grad">to</span></h1>
          <p>
            Annotate <b>any kind of image</b>. Define your own labels, let the AI propose boxes and masks,
            review them in seconds, and export COCO, YOLO or Pascal VOC.
          </p>
          <div className="chips">
            <span>SAM masks</span><span>Zero-shot detection</span><span>Train on your labels</span><span>Runs locally</span>
          </div>
        </div>
        <Hero />
      </section>

      <section className="tiles">
        {tiles.map(([k, v, c]) => (
          <div key={k} className="tile" style={{ ["--c" as string]: c }}>
            <div className="tv">{v}</div><div className="tk">{k}</div>
          </div>
        ))}
      </section>

      <section className="newp">
        <h2>New project</h2>
        <div className="newrow">
          <input placeholder="Project name (e.g. Street scenes, Chest X-rays, Product photos)" value={name}
                 onChange={(e) => setName(e.target.value)} onKeyDown={(e) => e.key === "Enter" && create()} />
          <input placeholder="Description (optional)" value={desc} onChange={(e) => setDesc(e.target.value)} />
          <button onClick={create} disabled={!name.trim()}>Create project</button>
        </div>
        {err && <div className="error">{err}</div>}
      </section>

      <h2 className="sect">Your projects</h2>
      <section className="pgrid">
        {projects.map((p, i) => {
          const accent = ACCENTS[i % ACCENTS.length];
          const cs = labels[p.id] ?? [];
          return (
            <article key={p.id} className="pcard" style={{ ["--a" as string]: accent }} onClick={() => onOpen(p.id)}>
              <div className="ptop">
                <Ring value={p.n_labeled} total={p.n_images} />
                <div className="pinfo">
                  <div className="pname">{p.name}</div>
                  <div className="pmeta">{p.n_images} images · {p.n_labeled} labeled</div>
                </div>
              </div>
              {p.description && <div className="pdesc2">{p.description}</div>}
              {stats[p.id] && stats[p.id].n_boxes > 0 && (
                <div className="pchart">
                  <Donut stats={stats[p.id]} size={64} />
                  <div className="pchart-r">
                    <div className="pchart-t">{stats[p.id].n_boxes.toLocaleString()} boxes · {stats[p.id].n_test} test images</div>
                    <LabelBar stats={stats[p.id]} />
                  </div>
                </div>
              )}
              <div className="lchips">
                {cs.slice(0, 8).map((c) => (
                  <span key={c.id} className="lchip"><i style={{ background: c.color }} />{c.name}</span>
                ))}
                {cs.length > 8 && <span className="lchip more">+{cs.length - 8}</span>}
                {!cs.length && <span className="lchip more">no labels yet</span>}
              </div>
              <div className="pfoot">
                {p.model_dir ? <span className="own">● own model active</span> : <span className="zs">○ zero-shot AI</span>}
                <button className="ghost" onClick={(e) => { e.stopPropagation(); remove(p); }}>Delete</button>
              </div>
            </article>
          );
        })}
        {!projects.length && <div className="empty2">No projects yet. Create your first project above.</div>}
      </section>
      <footer className="foot">All models are open source and run locally. No image leaves your computer.</footer>
    </div>
  );
}
