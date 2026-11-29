import { useCallback, useEffect, useRef, useState } from "react";
import { Circle, Image as KImage, Layer, Line, Rect, Stage, Text, Transformer } from "react-konva";
import useImage from "use-image";
import type Konva from "konva";
import { Ann, api, ClassMeta, ImageMeta, Project, SamResult, SamStatus } from "./api";
import Home from "./Home";
import Insights from "./Insights";
import "./workspace.css";
import { LabelPanel, ModelPanel } from "./Labels";

const IDLE_MS = 20_000; // gaps longer than this are not counted as working time

const newTele = (imageId = 0) => ({
  imageId, seconds: 0, last: imageId ? Date.now() : 0,
  boxes: 0, edits: 0, deletes: 0, samClicks: 0, samAccepted: 0,
  proposals: 0, accepted: 0, rejected: 0, edited: 0,
});

function iou(a: number[], b: number[]): number {
  const iw = Math.max(0, Math.min(a[0] + a[2], b[0] + b[2]) - Math.max(a[0], b[0]));
  const ih = Math.max(0, Math.min(a[1] + a[3], b[1] + b[3]) - Math.max(a[1], b[1]));
  const inter = iw * ih;
  const uni = a[2] * a[3] + b[2] * b[3] - inter;
  return uni > 0 ? inter / uni : 0;
}

type Mode = "box" | "sam";
interface Pt { x: number; y: number; label: 0 | 1 }
interface View { scale: number; x: number; y: number }

function Workspace({ projectId, onHome }: { projectId: number; onHome: () => void }) {
  const [project, setProject] = useState<Project | null>(null);
  const [images, setImages] = useState<ImageMeta[]>([]);
  const [classes, setClasses] = useState<ClassMeta[]>([]);
  const [current, setCurrent] = useState<ImageMeta | null>(null);
  const [anns, setAnns] = useState<Ann[]>([]);
  const [selected, setSelected] = useState<number | null>(null);
  const [activeClass, setActiveClass] = useState<number>(0);
  const [draft, setDraft] = useState<{ x: number; y: number; w: number; h: number } | null>(null);
  const [size, setSize] = useState({ w: 800, h: 600 });
  const [loaded, setLoaded] = useState(false);
  const [view, setView] = useState<View>({ scale: 1, x: 0, y: 0 });
  const [mode, setMode] = useState<Mode>("box");
  const [samStatus, setSamStatus] = useState<SamStatus | null>(null);
  const [points, setPoints] = useState<Pt[]>([]);
  const [preview, setPreview] = useState<SamResult | null>(null);
  const [samBusy, setSamBusy] = useState(false);
  const [samMsg, setSamMsg] = useState<string>("");
  const [thr, setThr] = useState(0.3);
  const [detBusy, setDetBusy] = useState(false);
  const [detMsg, setDetMsg] = useState("");
  const [samBox, setSamBox] = useState<[number, number, number, number] | null>(null); // prompt box x1,y1,x2,y2
  const [samDrag, setSamDrag] = useState<{ x: number; y: number; w: number; h: number } | null>(null);

  const wrapRef = useRef<HTMLDivElement>(null);
  const trRef = useRef<Konva.Transformer>(null);
  const rectRefs = useRef<Record<number, Konva.Rect | null>>({});
  const history = useRef<Ann[][]>([]);
  const saveTimer = useRef<number | undefined>(undefined);
  const spaceHeld = useRef(false);
  const pan = useRef<{ sx: number; sy: number; vx: number; vy: number } | null>(null);
  const predictSeq = useRef(0);

  // --- telemetry: active working time + actions per image ---
  const tele = useRef(newTele());
  const touch = useCallback(() => {
    const t = Date.now();
    const s = tele.current;
    if (s.last && t - s.last < IDLE_MS) s.seconds += (t - s.last) / 1000;
    s.last = t;
  }, []);
  const flushTelemetry = useCallback(() => {
    const s = tele.current;
    if (s.imageId) {
      touch();
      api.event("image_session", s.imageId, {
        mode: s.samClicks > 0 || s.proposals > 0 ? "assisted" : "manual",
        seconds: Math.round(s.seconds * 10) / 10,
        boxes_drawn: s.boxes,
        boxes_edited: s.edits,
        boxes_deleted: s.deletes,
        sam_clicks: s.samClicks,
        sam_accepted: s.samAccepted,
        proposals_shown: s.proposals,
        proposals_accepted: s.accepted,
        proposals_rejected: s.rejected,
        proposals_edited: s.edited,
      });
    }
    tele.current = newTele();
  }, [touch]);

  // --- load data ---
  const reloadClasses = useCallback(async () => {
    const c = await api.classes(projectId);
    setClasses(c);
    setActiveClass((cur) => (c.some((x) => x.id === cur) ? cur : c[0]?.id ?? 0));
  }, [projectId]);
  const reloadProject = useCallback(async () => {
    const p = (await api.projects()).find((x) => x.id === projectId) ?? null;
    setProject(p);
  }, [projectId]);

  useEffect(() => {
    reloadClasses();
    reloadProject();
    api.images(projectId).then(setImages);
    api.samStatus().then(setSamStatus).catch(() => undefined);
  }, [projectId, reloadClasses, reloadProject]);

  useEffect(() => {
    const ro = new ResizeObserver(() => {
      if (wrapRef.current) setSize({ w: wrapRef.current.clientWidth, h: wrapRef.current.clientHeight });
    });
    if (wrapRef.current) ro.observe(wrapRef.current);
    return () => ro.disconnect();
  }, []);

  const fitView = useCallback(() => {
    if (!current) return;
    const s = Math.min(size.w / current.width, size.h / current.height);
    setView({ scale: s, x: (size.w - current.width * s) / 2, y: (size.h - current.height * s) / 2 });
  }, [current, size.w, size.h]);
  useEffect(() => { fitView(); }, [fitView]);

  const clearSam = useCallback(() => {
    predictSeq.current += 1;
    setPoints([]);
    setPreview(null);
    setSamBox(null);
    setSamDrag(null);
    setSamMsg("");
    setSamBusy(false);
  }, []);

  const openImage = useCallback(
    async (img: ImageMeta) => {
      flushTelemetry();
      clearSam();
      setLoaded(false);
      setSelected(null);
      history.current = [];
      setCurrent(img);
      const a = await api.annotations(img.id);
      setAnns(a);
      setLoaded(true);
      tele.current = newTele(img.id);
    },
    [flushTelemetry, clearSam]
  );

  useEffect(() => {
    const h = () => flushTelemetry();
    window.addEventListener("beforeunload", h);
    return () => window.removeEventListener("beforeunload", h);
  }, [flushTelemetry]);

  // pre-compute the SAM embedding when SAM mode is active, so the first click is fast
  useEffect(() => {
    if (mode !== "sam" || !current) return;
    setSamMsg("preparing image…");
    api.samEmbed(current.id)
      .then((r) => setSamMsg(r.cached ? "" : `ready (${Math.round(r.embed_ms)} ms)`))
      .catch((e) => setSamMsg(`SAM unavailable: ${e.message}`));
  }, [mode, current?.id]); // eslint-disable-line react-hooks/exhaustive-deps

  // --- autosave (debounced) ---
  useEffect(() => {
    if (!current || !loaded) return;
    window.clearTimeout(saveTimer.current);
    saveTimer.current = window.setTimeout(async () => {
      await api.saveAnnotations(current.id, anns);
      setImages((prev) =>
        prev.map((i) => (i.id === current.id ? { ...i, n_ann: anns.filter((a) => a.status === "accepted").length } : i))
      );
    }, 500);
    return () => window.clearTimeout(saveTimer.current);
  }, [anns, current, loaded]);

  const commit = useCallback((next: Ann[]) => {
    setAnns((prev) => {
      history.current.push(prev);
      if (history.current.length > 100) history.current.shift();
      return next;
    });
  }, []);

  const [bitmap] = useImage(current ? api.imageUrl(current.id) : "");

  const toImg = (stage: Konva.Stage) => {
    const p = stage.getPointerPosition()!;
    return {
      x: Math.min(Math.max((p.x - view.x) / view.scale, 0), current!.width),
      y: Math.min(Math.max((p.y - view.y) / view.scale, 0), current!.height),
    };
  };

  // --- SAM ---
  const runPredict = useCallback(
    async (pts: Pt[], box: [number, number, number, number] | null) => {
      if (!current) return;
      if (!pts.length && !box) { setPreview(null); return; }
      const seq = ++predictSeq.current;
      setSamBusy(true);
      try {
        const r = await api.samPredict(current.id, pts.map((p) => [p.x, p.y]), pts.map((p) => p.label), box);
        if (seq !== predictSeq.current) return; // a newer click superseded this one
        setPreview(r.polygon ? r : null);
        setSamMsg(r.polygon ? `IoU est. ${r.score.toFixed(2)} · ${Math.round(r.decode_ms + r.embed_ms)} ms` : "empty mask – add a click");
      } catch (e) {
        if (seq === predictSeq.current) setSamMsg(`SAM error: ${(e as Error).message}`);
      } finally {
        if (seq === predictSeq.current) setSamBusy(false);
      }
    },
    [current]
  );

  const addPoint = (x: number, y: number, label: 0 | 1) => {
    touch();
    tele.current.samClicks += 1;
    const next = [...points, { x, y, label }];
    setPoints(next);
    runPredict(next, samBox);
  };

  const acceptSam = useCallback(() => {
    if (!preview || !preview.polygon || !preview.bbox) return;
    touch();
    tele.current.samAccepted += 1;
    commit([
      ...anns,
      { class_id: activeClass, bbox: preview.bbox, polygon: preview.polygon, source: "sam", status: "accepted", score: preview.score },
    ]);
    setSelected(anns.length);
    clearSam();
  }, [preview, anns, activeClass, commit, clearSam, touch]);

  // --- mouse handling (draw / SAM click / pan / zoom) ---
  const onDown = (e: Konva.KonvaEventObject<MouseEvent>) => {
    if (!current) return;
    const stage = e.target.getStage()!;
    if (e.evt.button === 1 || spaceHeld.current) {
      const p = stage.getPointerPosition()!;
      pan.current = { sx: p.x, sy: p.y, vx: view.x, vy: view.y };
      return;
    }
    if (mode === "sam") {
      const p = toImg(stage);
      if (e.evt.button === 2) addPoint(p.x, p.y, 0); // right-click = background point
      else setSamDrag({ x: p.x, y: p.y, w: 0, h: 0 }); // click = point, drag = box prompt
      return;
    }
    if (e.evt.button !== 0) return;
    if (e.target !== stage && e.target.name() !== "bg") return;
    touch();
    setSelected(null);
    const p = toImg(stage);
    setDraft({ x: p.x, y: p.y, w: 0, h: 0 });
  };
  const onMove = (e: Konva.KonvaEventObject<MouseEvent>) => {
    const stage = e.target.getStage()!;
    if (pan.current) {
      const p = stage.getPointerPosition()!;
      setView((v) => ({ ...v, x: pan.current!.vx + p.x - pan.current!.sx, y: pan.current!.vy + p.y - pan.current!.sy }));
      return;
    }
    if (samDrag) {
      const p = toImg(stage);
      setSamDrag({ ...samDrag, w: p.x - samDrag.x, h: p.y - samDrag.y });
      return;
    }
    if (!draft) return;
    const p = toImg(stage);
    setDraft({ ...draft, w: p.x - draft.x, h: p.y - draft.y });
  };
  const onUp = () => {
    if (pan.current) { pan.current = null; return; }
    if (samDrag) {
      const d = samDrag;
      setSamDrag(null);
      if (Math.abs(d.w) * view.scale < 6 && Math.abs(d.h) * view.scale < 6) {
        addPoint(d.x, d.y, 1); // a plain click
      } else {
        const box: [number, number, number, number] = [
          Math.min(d.x, d.x + d.w), Math.min(d.y, d.y + d.h), Math.max(d.x, d.x + d.w), Math.max(d.y, d.y + d.h),
        ];
        touch();
        tele.current.samClicks += 1; // a box prompt counts as one assisted action
        setSamBox(box);
        runPredict(points, box);
      }
      return;
    }
    if (!draft) return;
    const x = draft.w < 0 ? draft.x + draft.w : draft.x;
    const y = draft.h < 0 ? draft.y + draft.h : draft.y;
    const w = Math.abs(draft.w);
    const h = Math.abs(draft.h);
    setDraft(null);
    if (w * view.scale < 4 || h * view.scale < 4) return;
    touch();
    tele.current.boxes += 1;
    commit([...anns, { class_id: activeClass, bbox: [x, y, w, h], source: "manual", status: "accepted" }]);
    setSelected(anns.length);
  };
  const onWheel = (e: Konva.KonvaEventObject<WheelEvent>) => {
    e.evt.preventDefault();
    if (!current) return;
    const stage = e.target.getStage()!;
    const p = stage.getPointerPosition()!;
    const fit = Math.min(size.w / current.width, size.h / current.height);
    const factor = Math.exp(-e.evt.deltaY * 0.0015);
    const ns = Math.min(Math.max(view.scale * factor, fit * 0.5), fit * 40);
    setView({ scale: ns, x: p.x - ((p.x - view.x) / view.scale) * ns, y: p.y - ((p.y - view.y) / view.scale) * ns });
  };

  // --- selection / transformer (rectangles only) ---
  useEffect(() => {
    const tr = trRef.current;
    if (!tr) return;
    const node = selected !== null ? rectRefs.current[selected] : null;
    tr.nodes(node ? [node] : []);
    tr.getLayer()?.batchDraw();
  }, [selected, anns]);

  const updateBox = (i: number, node: Konva.Rect) => {
    touch();
    tele.current.edits += 1;
    const w = node.width() * node.scaleX();
    const h = node.height() * node.scaleY();
    node.scaleX(1);
    node.scaleY(1);
    commit(
      anns.map((a, k) => {
        if (k !== i) return a;
        if (a.source === "model") tele.current.edited += 1;
        return {
          ...a,
          bbox: [node.x(), node.y(), w, h] as Ann["bbox"],
          status: "accepted" as const,
          source: a.source === "model" ? ("model_edited" as const) : a.source,
        };
      })
    );
  };

  const deleteSelected = useCallback(() => {
    if (selected === null) return;
    if (anns[selected]?.status === "proposed") tele.current.rejected += 1;
    else tele.current.deletes += 1;
    commit(anns.filter((_, k) => k !== selected));
    setSelected(null);
  }, [anns, commit, selected]);

  const undo = useCallback(() => {
    const prev = history.current.pop();
    if (prev) { setAnns(prev); setSelected(null); }
  }, []);

  // --- pre-labeling (OWLv2 text-prompt detector) ---
  const nProposals = anns.filter((x) => x.status === "proposed").length;
  const runPrelabel = useCallback(async () => {
    if (!current || detBusy) return;
    setDetBusy(true);
    setDetMsg("detecting…");
    try {
      const r = await api.detect(current.id, thr);
      const keep = anns.filter((x) => x.status === "accepted");
      const fresh: Ann[] = r.detections
        .filter((d) => !keep.some((x) => x.class_id === d.class_id && iou(x.bbox, d.bbox) > 0.5))
        .map((d) => ({ class_id: d.class_id, bbox: d.bbox, source: "model" as const, status: "proposed" as const, score: d.score }));
      touch();
      tele.current.proposals = fresh.length;
      commit([...keep, ...fresh]);
      setSelected(null);
      setDetMsg(`${fresh.length} proposals · ${Math.round(r.ms)} ms${r.cached ? " (cached)" : ""} · ${r.model ?? ""}`);
    } catch (e) {
      setDetMsg(`Detector error: ${(e as Error).message}`);
    } finally {
      setDetBusy(false);
    }
  }, [current, detBusy, thr, anns, commit, touch]);

  const acceptAll = useCallback(() => {
    if (!nProposals) return;
    touch();
    tele.current.accepted += nProposals;
    commit(anns.map((x) => (x.status === "proposed" ? { ...x, status: "accepted" as const } : x)));
  }, [anns, commit, nProposals, touch]);

  const clearProposals = useCallback(() => {
    if (!nProposals) return;
    tele.current.rejected += nProposals;
    commit(anns.filter((x) => x.status !== "proposed"));
    setSelected(null);
  }, [anns, commit, nProposals]);

  const acceptSelected = useCallback(() => {
    if (selected === null || anns[selected]?.status !== "proposed") return;
    touch();
    tele.current.accepted += 1;
    const next = anns.map((x, i) => (i === selected ? { ...x, status: "accepted" as const } : x));
    commit(next);
    const nextProp = next.findIndex((x, i) => i > selected && x.status === "proposed");
    setSelected(nextProp >= 0 ? nextProp : null);
  }, [anns, commit, selected, touch]);

  const clearAll = useCallback(() => {
    if (!anns.length || !window.confirm("Delete ALL boxes on this image?")) return;
    commit([]);
    setSelected(null);
  }, [anns, commit]);

  const go = useCallback(
    (d: number) => {
      if (!current || !images.length) return;
      const idx = images.findIndex((i) => i.id === current.id);
      const next = images[idx + d];
      if (next) openImage(next);
    },
    [current, images, openImage]
  );

  // test image: never used for training (T); shown with a purple T tag
  const toggleHoldout = useCallback(async () => {
    if (!current) return;
    const upd = await api.setHoldout(current.id, !current.holdout);
    setCurrent((c) => (c && c.id === upd.id ? { ...c, holdout: upd.holdout } : c));
    setImages((prev) => prev.map((i) => (i.id === upd.id ? { ...i, holdout: upd.holdout } : i)));
  }, [current]);

  // --- keyboard ---
  useEffect(() => {
    const down = (e: KeyboardEvent) => {
      if (["INPUT", "SELECT", "TEXTAREA"].includes((e.target as HTMLElement).tagName)) return;
      touch();
      if (e.key === " ") { e.preventDefault(); spaceHeld.current = true; return; }
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "z") { e.preventDefault(); undo(); return; }
      if (e.key === "Enter") { acceptSam(); return; }
      if (e.key === "Escape") { clearSam(); setSelected(null); return; }
      if (e.key === "Delete" || e.key === "Backspace") {
        if (points.length) {
          const next = points.slice(0, -1);
          setPoints(next);
          runPredict(next, samBox);
        } else if (samBox) clearSam();
        else deleteSelected();
        return;
      }
      const k = e.key.toLowerCase();
      if (k === "s") { setMode("sam"); clearSam(); }
      else if (k === "b") { setMode("box"); clearSam(); }
      else if (k === "0") fitView();
      else if (k === "p") runPrelabel();
      else if (k === "y") acceptSelected();
      else if (k === "t") toggleHoldout();
      else if (k === "d" || e.key === "ArrowRight") go(1);
      else if (k === "a" || e.key === "ArrowLeft") go(-1);
      else if (/^[1-9]$/.test(e.key)) {
        const c = classes[parseInt(e.key, 10) - 1];
        if (c) {
          setActiveClass(c.id);
          if (selected !== null) {
            commit(anns.map((a, i) => {
              if (i !== selected) return a;
              if (a.status === "proposed") tele.current.edited += 1;
              return { ...a, class_id: c.id, status: "accepted" as const, source: a.source === "model" ? ("model_edited" as const) : a.source };
            }));
          }
        }
      }
    };
    const up = (e: KeyboardEvent) => { if (e.key === " ") spaceHeld.current = false; };
    window.addEventListener("keydown", down);
    window.addEventListener("keyup", up);
    return () => { window.removeEventListener("keydown", down); window.removeEventListener("keyup", up); };
  }, [anns, classes, commit, deleteSelected, go, selected, touch, undo, acceptSam, clearSam, points, samBox, runPredict, fitView, runPrelabel, acceptSelected, toggleHoldout]);

  const onUpload = async (files: FileList | null) => {
    if (!files || !files.length) return;
    await api.upload(projectId, files);
    const list = await api.images(projectId);
    setImages(list);
    reloadProject();
    if (!current && list.length) openImage(list[0]);
  };

  const color = (id: number) => classes.find((c) => c.id === id)?.color ?? "#fff";
  const name = (id: number) => classes.find((c) => c.id === id)?.name ?? "?";
  const sw = 2 / view.scale; // stroke width that stays 2 screen-pixels at any zoom
  const flat = (poly: number[][]) => poly.flat();
  const interactive = mode === "box";

  return (
    <div className="app">
      <div className="panel">
        <div className="projbar">
          <button className="secondary small" onClick={onHome}>← Projects</button>
          <span className="pname" title={project?.name}>{project?.name}</span>
        </div>
        <div className="proj-progress">
          <div className="bar"><i style={{ width: `${images.length ? (100 * images.filter((i) => i.n_ann > 0).length) / images.length : 0}%` }} /></div>
          <div className="txt">
            <span><b>{images.filter((i) => i.n_ann > 0).length}</b> / {images.length} labeled</span>
            <span><b>{images.filter((i) => i.holdout).length}</b> test</span>
          </div>
        </div>
        <h3>Images ({images.length})</h3>
        {images.length > 0 && (
          <button className="secondary small" style={{ marginBottom: 8 }} title="For a small hand-labeled evaluation set: mark every image of this project as a test image"
                  onClick={async () => { if (window.confirm("Mark ALL images of this project as test images? They will not be used for training.")) { await api.setHoldoutAll(projectId, true); setImages(await api.images(projectId)); setCurrent((c) => (c ? { ...c, holdout: true } : c)); } }}>
            Mark all as test images
          </button>
        )}
        <label className="btn" style={{ display: "block", textAlign: "center", marginBottom: 10 }}>
          Upload images
          <input type="file" multiple accept="image/*" hidden onChange={(e) => onUpload(e.target.files)} />
        </label>
        {images.map((i) => (
          <div key={i.id} className={`thumb ${current?.id === i.id ? "active" : ""}`} onClick={() => openImage(i)}>
            {i.holdout && <span className="tag test" title="Test image: not used for training">T</span>}
            <span style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap", flex: 1 }}>{i.original_name}</span>
            <span className={`badge ${i.n_ann ? "" : "zero"}`}>{i.n_ann}</span>
          </div>
        ))}
      </div>

      <div className="center">
        <div className="toolbar">
          <button className={mode === "box" ? "" : "secondary"} onClick={() => { setMode("box"); clearSam(); }}>Box (B)</button>
          <button className={mode === "sam" ? "" : "secondary"} onClick={() => { setMode("sam"); clearSam(); }}>
            ✨ SAM click (S)
          </button>
          <button className="secondary" onClick={() => go(-1)}>◀</button>
          <button className="secondary" onClick={() => go(1)}>▶</button>
          <button className="secondary" onClick={undo}>Undo</button>
          <button className="secondary" onClick={fitView}>Fit (0)</button>
          <button className="secondary" onClick={deleteSelected} disabled={selected === null}>Delete</button>
          <button className="secondary" onClick={clearAll} disabled={!anns.length}>Clear all</button>
          <button className={current?.holdout ? "" : "secondary"} onClick={toggleHoldout} disabled={!current}
                  title="Test images are never used for training and measure the quality of your model">Test image (T)</button>
          <span className="sep" />
          <button onClick={runPrelabel} disabled={detBusy || !current}>🤖 Pre-label (P)</button>
          <label className="thr">min score
            <input type="text" inputMode="decimal" defaultValue={String(thr)} key={thr}
                   onBlur={(e) => {
                     const v = parseFloat(e.target.value.replace(",", "."));
                     setThr(Math.min(0.95, Math.max(0.05, isNaN(v) ? 0.3 : v)));
                   }}
                   onKeyDown={(e) => { if (e.key === "Enter") (e.target as HTMLInputElement).blur(); }} />
          </label>
          <button className="secondary" onClick={acceptAll} disabled={!nProposals}>Accept all ({nProposals})</button>
          <button className="secondary" onClick={clearProposals} disabled={!nProposals}>Reject all</button>
          <span className="samstat">{detMsg}</span>
          <span className="samstat">
            {mode === "sam"
              ? samBusy ? "segmenting…" : samMsg || (samStatus?.available ? "click on an object" : "")
              : ""}
            {samStatus && !samStatus.available && mode === "sam" ? " SAM not installed (see README)" : ""}
          </span>
          <span style={{ marginLeft: "auto" }} />
          Export:
          {(["coco", "yolo", "voc"] as const).map((f) => (
            <a key={f} className="btn" href={api.exportUrl(projectId, f)} style={{ textDecoration: "none" }}>{f.toUpperCase()}</a>
          ))}
        </div>
        <div
          className="stage-wrap"
          ref={wrapRef}
          style={{ cursor: spaceHeld.current ? "grab" : mode === "sam" ? "crosshair" : "default" }}
          onContextMenu={(e) => e.preventDefault()}
        >
          {current && (detBusy || samBusy) && <div className="scan-overlay"><i /><span>{detBusy ? "AI is looking for your labels…" : "SAM is outlining…"}</span></div>}
          {!current && <div className="empty">{classes.length ? "Upload images to start" : "1. Add your labels (right)   2. Upload images (left)"}</div>}
          {current && !classes.length && <div className="nolabels">This project has no labels yet. Add them in the panel on the right (for example: cat, dog), then draw boxes or press P for AI proposals.</div>}
          {current && (
            <Stage width={size.w} height={size.h} onMouseDown={onDown} onMouseMove={onMove} onMouseUp={onUp} onWheel={onWheel}>
              <Layer x={view.x} y={view.y} scaleX={view.scale} scaleY={view.scale}>
                <KImage name="bg" image={bitmap} x={0} y={0} width={current.width} height={current.height} />
                {anns.map((a, i) =>
                  a.polygon ? (
                    <Line
                      key={i}
                      points={flat(a.polygon)}
                      closed
                      stroke={color(a.class_id)}
                      strokeWidth={sw}
                      fill={color(a.class_id) + (selected === i ? "66" : "33")}
                      hitStrokeWidth={8 / view.scale}
                      listening={interactive}
                      onClick={() => setSelected(i)}
                    />
                  ) : (
                    <Rect
                      key={i}
                      ref={(n) => { rectRefs.current[i] = n; }}
                      x={a.bbox[0]} y={a.bbox[1]} width={a.bbox[2]} height={a.bbox[3]}
                      stroke={color(a.class_id)}
                      dash={a.status === "proposed" ? [6 / view.scale, 4 / view.scale] : undefined}
                      strokeWidth={a.status === "proposed" ? sw * 1.5 : sw}
                      fill={selected === i ? color(a.class_id) + "33" : undefined}
                      draggable={interactive}
                      listening={interactive}
                      onClick={() => setSelected(i)}
                      onDragEnd={(e) => updateBox(i, e.target as Konva.Rect)}
                      onTransformEnd={(e) => updateBox(i, e.target as Konva.Rect)}
                    />
                  )
                )}
                {anns.map((a, i) => (
                  <Text key={`t${i}`} x={a.bbox[0]} y={a.bbox[1] - 14 / view.scale} text={name(a.class_id) + (a.status === "proposed" && a.score ? ` ${Math.round(a.score * 100)}%` : "")}
                        fontSize={12 / view.scale} fontStyle="600" fill={color(a.class_id)} shadowColor="#000" shadowBlur={3 / view.scale} shadowOpacity={0.95} listening={false} />
                ))}
                {draft && <Rect x={draft.x} y={draft.y} width={draft.w} height={draft.h}
                                stroke={color(activeClass)} strokeWidth={sw} dash={[4 / view.scale, 4 / view.scale]} />}
                {preview?.polygon && (
                  <Line points={flat(preview.polygon)} closed stroke={color(activeClass)} strokeWidth={sw}
                        fill={color(activeClass) + "66"} dash={[6 / view.scale, 3 / view.scale]} listening={false} />
                )}
                {samBox && (
                  <Rect x={samBox[0]} y={samBox[1]} width={samBox[2] - samBox[0]} height={samBox[3] - samBox[1]}
                        stroke="#f1c40f" strokeWidth={sw} dash={[8 / view.scale, 4 / view.scale]} listening={false} />
                )}
                {samDrag && (
                  <Rect x={samDrag.x} y={samDrag.y} width={samDrag.w} height={samDrag.h}
                        stroke="#f1c40f" strokeWidth={sw} dash={[4 / view.scale, 4 / view.scale]} listening={false} />
                )}
                {points.map((p, i) => (
                  <Circle key={`p${i}`} x={p.x} y={p.y} radius={6 / view.scale}
                          fill={p.label ? "#2ecc71" : "#e74c3c"} stroke="#fff" strokeWidth={1.5 / view.scale} listening={false} />
                ))}
                <Transformer ref={trRef} rotateEnabled={false} keepRatio={false} ignoreStroke />
              </Layer>
            </Stage>
          )}
        </div>
      </div>

      <div className="panel right">
        <LabelPanel projectId={projectId} classes={classes} activeClass={activeClass} setActiveClass={setActiveClass} reload={reloadClasses} />
        <Insights projectId={projectId} refresh={`${images.reduce((a, i) => a + i.n_ann, 0)}-${classes.length}`} />
        {project && <ModelPanel project={project} reloadProject={reloadProject} />}
        <div className="hint">
          <b>Box mode</b><br />
          <kbd>drag</kbd> draw box<br />
          <kbd>1–9</kbd> pick class / relabel selected<br />
          <kbd>⌫</kbd> delete selected<br /><br />
          <b>✨ SAM mode</b><br />
          <kbd>drag</kbd> box around ONE object<br />
          <kbd>click</kbd> object (green point)<br />
          <kbd>right-click</kbd> background (red)<br />
          <kbd>↵</kbd> accept · <kbd>esc</kbd> cancel<br />
          <kbd>⌫</kbd> remove last point<br /><br />
          <b>🤖 Pre-label</b><br />
          <kbd>P</kbd> propose boxes (dashed)<br />
          <kbd>Y</kbd> accept selected · <kbd>⌫</kbd> reject<br />
          <kbd>1–9</kbd> fix class &amp; accept<br />
          drag/resize = fix &amp; accept<br />
          <kbd>T</kbd> mark as test image<br /><br />
          <b>View</b><br />
          <kbd>scroll</kbd> zoom · <kbd>space</kbd>+drag pan<br />
          <kbd>0</kbd> fit · <kbd>A</kbd>/<kbd>D</kbd> prev/next<br />
          <kbd>⌘Z</kbd> undo · autosave on
        </div>
      </div>
    </div>
  );
}

/** Project list or the annotation workspace of one project (the project id is kept in the URL hash). */
export default function App() {
  const [pid, setPid] = useState<number | null>(() => {
    const m = window.location.hash.match(/#\/p\/(\d+)/);
    return m ? parseInt(m[1], 10) : null;
  });
  useEffect(() => { window.location.hash = pid ? `#/p/${pid}` : ""; }, [pid]);
  return pid ? <Workspace key={pid} projectId={pid} onHome={() => setPid(null)} /> : <Home onOpen={setPid} />;
}
