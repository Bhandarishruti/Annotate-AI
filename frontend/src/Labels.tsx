import { useEffect, useState } from "react";
import { api, ClassMeta, ModelInfo, Project, TrainStatus } from "./api";

/** Label manager: the user creates, renames, recolours and deletes labels. The optional "AI prompt" tells the
 *  open-vocabulary detector what to look for (default: the label name). */
export function LabelPanel(props: {
  projectId: number;
  classes: ClassMeta[];
  activeClass: number;
  setActiveClass: (id: number) => void;
  reload: () => Promise<void> | void;
}) {
  const { projectId, classes, activeClass, setActiveClass, reload } = props;
  const [adding, setAdding] = useState("");
  const [editing, setEditing] = useState<number | null>(null);
  const [draft, setDraft] = useState({ name: "", prompt: "", color: "#ff0000" });
  const [err, setErr] = useState("");

  const add = async () => {
    const names = adding.split(",").map((s) => s.trim()).filter(Boolean); // "cat, dog, bird" adds three labels
    try {
      for (const n of names) await api.addClass(projectId, n);
      setAdding(""); setErr("");
      await reload();
    } catch (e) { setErr((e as Error).message); await reload(); }
  };

  const startEdit = (c: ClassMeta) => {
    setEditing(c.id);
    setDraft({ name: c.name, prompt: c.prompt ?? "", color: c.color });
  };

  const save = async () => {
    if (editing === null) return;
    try {
      await api.patchClass(editing, { name: draft.name, prompt: draft.prompt, color: draft.color });
      setEditing(null); setErr("");
      await reload();
    } catch (e) { setErr((e as Error).message); }
  };

  const remove = async (c: ClassMeta) => {
    try {
      await api.deleteClass(c.id);
    } catch (e) {
      const m = (e as Error).message;
      if (!/annotations use this label/.test(m)) { setErr(m); return; }
      if (!window.confirm(`${m}. Delete the label "${c.name}" and all of those boxes?`)) return;
      await api.deleteClass(c.id, true);
    }
    setEditing(null);
    await reload();
  };

  return (
    <div>
      <h3>Labels</h3>
      {!classes.length && <div className="hint">No labels yet. Add the objects you want to annotate, for example <i>cat, dog</i>.</div>}
      {classes.map((c, i) => (
        <div key={c.id}>
          <div className={`cls ${activeClass === c.id ? "active" : ""}`} onClick={() => setActiveClass(c.id)}>
            <span className="swatch" style={{ background: c.color }} />
            <span className="clsname">{c.name}</span>
            <span className="key">{i < 9 ? i + 1 : ""}</span>
            <button className="icon" title="Edit label" onClick={(e) => { e.stopPropagation(); editing === c.id ? setEditing(null) : startEdit(c); }}>✎</button>
          </div>
          {editing === c.id && (
            <div className="editbox">
              <label>Name<input value={draft.name} onChange={(e) => setDraft({ ...draft, name: e.target.value })} /></label>
              <label>AI prompt<input placeholder={`default: "${c.name.replace(/[_-]+/g, " ")}"`} value={draft.prompt}
                                     onChange={(e) => setDraft({ ...draft, prompt: e.target.value })} /></label>
              <label>Colour<input type="color" value={draft.color} onChange={(e) => setDraft({ ...draft, color: e.target.value })} /></label>
              <div className="row">
                <button onClick={save}>Save</button>
                <button className="secondary" onClick={() => remove(c)}>Delete label</button>
              </div>
            </div>
          )}
        </div>
      ))}
      <div className="addlabel">
        <input placeholder="New label(s), comma separated" value={adding} onChange={(e) => setAdding(e.target.value)}
               onKeyDown={(e) => { e.stopPropagation(); if (e.key === "Enter") add(); }} />
        <button onClick={add} disabled={!adding.trim()}>Add</button>
      </div>
      {err && <div className="error">{err}</div>}
    </div>
  );
}

/** AI model of the project: zero-shot (works for any label from its text prompt) or a detector fine-tuned on
 *  the project's own accepted boxes (one click). */
export function ModelPanel(props: { project: Project; reloadProject: () => Promise<void> | void }) {
  const { project, reloadProject } = props;
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [status, setStatus] = useState<TrainStatus>({ state: "idle", log: "" });
  const [epochs, setEpochs] = useState(30);
  const [err, setErr] = useState("");

  const loadModels = () => api.models(project.id).then(setModels).catch(() => undefined);
  useEffect(() => { loadModels(); api.trainStatus(project.id).then(setStatus).catch(() => undefined); }, [project.id]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (status.state !== "running") return;
    const t = window.setInterval(async () => {
      const s = await api.trainStatus(project.id);
      setStatus(s);
      if (s.state !== "running") { await loadModels(); await reloadProject(); }
    }, 3000);
    return () => window.clearInterval(t);
  }, [status.state, project.id]); // eslint-disable-line react-hooks/exhaustive-deps

  const start = async () => {
    try {
      await api.train(project.id, epochs);
      setErr("");
      setStatus(await api.trainStatus(project.id));
    } catch (e) { setErr((e as Error).message); }
  };

  const choose = async (dir: string) => {
    try { await api.patchProject(project.id, { model_dir: dir }); await reloadProject(); } catch (e) { setErr((e as Error).message); }
  };

  return (
    <div className="modelpanel">
      <h3>AI model</h3>
      <select value={project.model_dir ?? ""} onChange={(e) => choose(e.target.value)}>
        <option value="">Zero-shot (any label)</option>
        {models.map((m) => (
          <option key={m.dir} value={m.dir}>{m.name} ({m.n_train} images)</option>
        ))}
      </select>
      <div className="hint" style={{ marginTop: 6 }}>
        Zero-shot proposes boxes for any label from its name or AI prompt. Train a detector on your own
        accepted boxes to improve it for this project.
      </div>
      <div className="row" style={{ marginTop: 8 }}>
        <label className="thr">epochs
          <input type="number" min={5} max={100} value={epochs} onChange={(e) => setEpochs(parseInt(e.target.value) || 30)} />
        </label>
        <button onClick={start} disabled={status.state === "running"}>
          {status.state === "running" ? "Training…" : "Train on my labels"}
        </button>
      </div>
      <div className="hint">Test images (marked T) are never used for training.</div>
      {status.state !== "idle" && (
        <pre className="log">{status.state === "failed" ? "Training failed:\n" : ""}{status.log.split("\n").slice(-8).join("\n")}</pre>
      )}
      {err && <div className="error">{err}</div>}
    </div>
  );
}
