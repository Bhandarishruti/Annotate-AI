export interface ImageMeta {
  id: number;
  filename: string;
  original_name: string;
  width: number;
  height: number;
  n_ann: number;
  holdout: boolean; // test image: never used for training
}
export interface ClassMeta {
  id: number;
  project_id: number;
  name: string;
  color: string;
  prompt: string | null; // text prompt for the AI detector (null = the label name)
}
export interface Project {
  id: number;
  name: string;
  description: string;
  created_at: number;
  model_dir: string | null; // fine-tuned pre-labeling model (null = zero-shot)
  n_images: number;
  n_labeled: number;
  n_labels: number;
}
export interface ProjectStats {
  labels: { id: number; name: string; color: string; n: number }[];
  sources: { manual: number; sam: number; model: number; model_edited: number };
  n_boxes: number;
  n_test: number;
}
export interface ModelInfo {
  dir: string;
  name: string;
  n_train: number;
  n_val: number;
  epochs: number;
  best_epoch: number;
  classes: string[];
  base: string;
}
export interface TrainStatus {
  state: "idle" | "running" | "done" | "failed";
  name?: string;
  seconds?: number;
  log: string;
}
export interface Ann {
  id?: number;
  class_id: number;
  bbox: [number, number, number, number]; // x, y, w, h in image pixels
  polygon?: number[][] | null;
  source: "manual" | "sam" | "model" | "model_edited";
  status: "accepted" | "proposed";
  score?: number | null;
}

export interface SamResult {
  polygon: number[][] | null;
  bbox: [number, number, number, number] | null;
  score: number;
  cached: boolean;
  embed_ms: number;
  decode_ms: number;
}
export interface DetectResult {
  detections: { class_id: number; bbox: [number, number, number, number]; score: number }[];
  ms: number;
  cached: boolean;
  model?: string;
}
export interface SamStatus {
  available: boolean;
  loaded: boolean;
  model: string;
  device: string | null;
  error: string | null;
}

async function j<T>(r: Response): Promise<T> {
  if (!r.ok) {
    let msg = `${r.status}`;
    try { msg = (await r.json()).detail ?? msg; } catch { /* ignore */ }
    throw new Error(msg);
  }
  return r.json();
}

const send = (method: string, url: string, body?: unknown) =>
  fetch(url, {
    method,
    headers: { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });

export const api = {
  // projects
  projects: () => fetch("/api/projects").then((r) => j<Project[]>(r)),
  createProject: (name: string, description: string) => send("POST", "/api/projects", { name, description }).then((r) => j<Project>(r)),
  patchProject: (pid: number, body: Partial<Pick<Project, "name" | "description">> & { model_dir?: string }) =>
    send("PATCH", `/api/projects/${pid}`, body).then((r) => j<Project>(r)),
  deleteProject: (pid: number) => send("DELETE", `/api/projects/${pid}`).then((r) => j(r)),
  stats: (pid: number) => fetch(`/api/projects/${pid}/stats`).then((r) => j<ProjectStats>(r)),
  // labels (user-defined, per project)
  classes: (pid: number) => fetch(`/api/projects/${pid}/classes`).then((r) => j<ClassMeta[]>(r)),
  addClass: (pid: number, name: string, prompt?: string) =>
    send("POST", `/api/projects/${pid}/classes`, { name, prompt: prompt || null }).then((r) => j<ClassMeta>(r)),
  patchClass: (cid: number, body: { name?: string; color?: string; prompt?: string }) =>
    send("PATCH", `/api/classes/${cid}`, body).then((r) => j<ClassMeta>(r)),
  deleteClass: (cid: number, force = false) => send("DELETE", `/api/classes/${cid}?force=${force}`).then((r) => j(r)),
  // images
  images: (pid: number) => fetch(`/api/projects/${pid}/images`).then((r) => j<ImageMeta[]>(r)),
  upload: (pid: number, files: FileList | File[]) => {
    const fd = new FormData();
    Array.from(files).forEach((f) => fd.append("files", f));
    return fetch(`/api/projects/${pid}/images`, { method: "POST", body: fd }).then((r) => j<ImageMeta[]>(r));
  },
  setHoldoutAll: (pid: number, holdout: boolean) => send("POST", `/api/projects/${pid}/holdout`, { holdout }).then((r) => j(r)),
  setHoldout: (id: number, holdout: boolean) => send("PATCH", `/api/images/${id}`, { holdout }).then((r) => j<ImageMeta>(r)),
  deleteImage: (id: number) => fetch(`/api/images/${id}`, { method: "DELETE" }).then((r) => j(r)),
  imageUrl: (id: number) => `/api/images/${id}/file`,
  annotations: (id: number) => fetch(`/api/images/${id}/annotations`).then((r) => j<Ann[]>(r)),
  saveAnnotations: (id: number, anns: Ann[]) => send("PUT", `/api/images/${id}/annotations`, anns).then((r) => j<Ann[]>(r)),
  // AI model of the project
  models: (pid: number) => fetch(`/api/projects/${pid}/models`).then((r) => j<ModelInfo[]>(r)),
  train: (pid: number, epochs: number) => send("POST", `/api/projects/${pid}/train`, { epochs }).then((r) => j<{ ok: boolean; images: number }>(r)),
  trainStatus: (pid: number) => fetch(`/api/projects/${pid}/train`).then((r) => j<TrainStatus>(r)),
  event: (kind: string, image_id: number | null, payload: Record<string, unknown> = {}) =>
    fetch("/api/events", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ kind, image_id, payload }),
      keepalive: true,
    }).catch(() => undefined),
  samStatus: () => fetch("/api/sam/status").then((r) => j<SamStatus>(r)),
  samEmbed: (image_id: number) =>
    fetch("/api/sam/embed", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image_id }),
    }).then((r) => j<{ cached: boolean; embed_ms: number }>(r)),
  samPredict: async (
    image_id: number,
    points: number[][],
    labels: number[],
    box: [number, number, number, number] | null = null
  ) => {
    const r = await fetch("/api/sam/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image_id, points, labels, box }),
    });
    if (!r.ok) {
      let msg = `${r.status}`;
      try { msg = (await r.json()).detail ?? msg; } catch { /* ignore */ }
      throw new Error(msg);
    }
    return (await r.json()) as SamResult;
  },
  detect: async (image_id: number, threshold: number) => {
    const r = await fetch("/api/detect", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image_id, threshold }),
    });
    if (!r.ok) {
      let msg = `${r.status}`;
      try { msg = (await r.json()).detail ?? msg; } catch { /* ignore */ }
      throw new Error(msg);
    }
    return (await r.json()) as DetectResult;
  },
  exportUrl: (pid: number, format: "coco" | "yolo" | "voc") => `/api/projects/${pid}/export?format=${format}`,
};
