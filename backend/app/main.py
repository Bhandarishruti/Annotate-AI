"""annotate-ai backend: projects, user-defined labels, images, annotations, telemetry, export, AI assistance.

A general-purpose annotation platform: every project has its own images and its own label set, created by the
user in the app. AI assistance (SAM segmentation, open-vocabulary detection, optional per-project fine-tuning)
does not depend on any particular labels or image domain.
"""
import io
import json
import re
import subprocess
import sys
import time
import uuid
import zipfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from PIL import Image, ImageOps
from pydantic import BaseModel, Field

from . import db, exporters
from .detector import DetectorService, prompt_for
from .sam import SamService, SamUnavailable


@asynccontextmanager
async def lifespan(_app):
    db.init()
    yield


app = FastAPI(title="annotate-ai", lifespan=lifespan)
sam_service = SamService()
detector_service = DetectorService()

# distinct colours for new labels (only a default; the user can change every colour)
PALETTE = ["#e6194b", "#3cb44b", "#ffe119", "#4363d8", "#f58231", "#911eb4", "#46f0f0", "#f032e6",
           "#bcf60c", "#fabebe", "#008080", "#e6beff", "#9a6324", "#fffac8", "#800000", "#aaffc3"]


# ---------- schemas ----------
class ProjectIn(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    description: str = ""


class ProjectPatch(BaseModel):
    name: Optional[str] = Field(None, min_length=1, max_length=80)
    description: Optional[str] = None
    model_dir: Optional[str] = None  # a model from /models; "" = back to zero-shot


class ClassIn(BaseModel):
    name: str = Field(min_length=1, max_length=64)
    color: Optional[str] = None
    prompt: Optional[str] = Field(None, max_length=200)


class ClassPatch(BaseModel):
    name: Optional[str] = Field(None, min_length=1, max_length=64)
    color: Optional[str] = None
    prompt: Optional[str] = Field(None, max_length=200)


class ImagePatch(BaseModel):
    holdout: Optional[bool] = None


class AnnIn(BaseModel):
    class_id: int
    bbox: list[float] = Field(min_length=4, max_length=4)  # x, y, w, h (pixels)
    polygon: Optional[list[list[float]]] = None
    source: str = "manual"
    status: str = "accepted"
    score: Optional[float] = None


class EventIn(BaseModel):
    image_id: Optional[int] = None
    kind: str
    payload: dict = {}


class SamIn(BaseModel):
    image_id: int
    points: list[list[float]] = []  # [[x, y], ...] in image pixels
    labels: list[int] = []  # 1 = foreground click, 0 = background click
    box: Optional[list[float]] = None  # optional [x1, y1, x2, y2]


class DetectIn(BaseModel):
    image_id: int
    threshold: float = Field(0.3, ge=0.01, le=0.99)
    class_ids: Optional[list[int]] = None  # default: all labels of the project


class TrainIn(BaseModel):
    epochs: int = Field(40, ge=1, le=200)
    base: str = "auto"


def _ann_row(r) -> dict:
    return {
        "id": r["id"],
        "image_id": r["image_id"],
        "class_id": r["class_id"],
        "bbox": json.loads(r["bbox"]),
        "polygon": json.loads(r["polygon"]) if r["polygon"] else None,
        "source": r["source"],
        "status": r["status"],
        "score": r["score"],
    }


def _class_row(r) -> dict:
    return {"id": r["id"], "project_id": r["project_id"], "name": r["name"], "color": r["color"], "prompt": r["prompt"]}


def _need_project(c, pid: int):
    r = c.execute("SELECT * FROM projects WHERE id=?", (pid,)).fetchone()
    if not r:
        raise HTTPException(404, "project not found")
    return r


def _is_unique_error(e: Exception) -> bool:
    return "UNIQUE" in str(e).upper()


# ---------- projects ----------
def _project_out(c, r) -> dict:
    return {
        "id": r["id"],
        "name": r["name"],
        "description": r["description"],
        "created_at": r["created_at"],
        "model_dir": r["model_dir"],
        "n_images": c.execute("SELECT COUNT(*) FROM images WHERE project_id=?", (r["id"],)).fetchone()[0],
        "n_labeled": c.execute(
            """SELECT COUNT(DISTINCT a.image_id) FROM annotations a JOIN images i ON i.id=a.image_id
               WHERE i.project_id=? AND a.status='accepted'""", (r["id"],)).fetchone()[0],
        "n_labels": c.execute("SELECT COUNT(*) FROM classes WHERE project_id=?", (r["id"],)).fetchone()[0],
    }


@app.get("/api/projects")
def list_projects():
    with db.connect() as c:
        return [_project_out(c, r) for r in c.execute("SELECT * FROM projects ORDER BY id")]


@app.post("/api/projects")
def create_project(body: ProjectIn):
    with db.connect() as c:
        try:
            cur = c.execute(
                "INSERT INTO projects (name, description, created_at) VALUES (?,?,?)",
                (body.name.strip(), body.description, time.time()),
            )
        except Exception as e:
            if _is_unique_error(e):
                raise HTTPException(409, "a project with this name already exists")
            raise
        return _project_out(c, _need_project(c, cur.lastrowid))


@app.patch("/api/projects/{pid}")
def patch_project(pid: int, body: ProjectPatch):
    with db.connect() as c:
        _need_project(c, pid)
        try:
            if body.name is not None:
                c.execute("UPDATE projects SET name=? WHERE id=?", (body.name.strip(), pid))
            if body.description is not None:
                c.execute("UPDATE projects SET description=? WHERE id=?", (body.description, pid))
            if body.model_dir is not None:
                if body.model_dir and not (db.DATA_DIR / body.model_dir / "config.json").exists():
                    raise HTTPException(400, "model not found")
                c.execute("UPDATE projects SET model_dir=? WHERE id=?", (body.model_dir or None, pid))
        except HTTPException:
            raise
        except Exception as e:
            if _is_unique_error(e):
                raise HTTPException(409, "a project with this name already exists")
            raise
        return _project_out(c, _need_project(c, pid))


@app.delete("/api/projects/{pid}")
def delete_project(pid: int):
    with db.connect() as c:
        _need_project(c, pid)
        files = [r["filename"] for r in c.execute("SELECT filename FROM images WHERE project_id=?", (pid,))]
        c.execute("DELETE FROM annotations WHERE image_id IN (SELECT id FROM images WHERE project_id=?)", (pid,))
        c.execute("DELETE FROM images WHERE project_id=?", (pid,))
        c.execute("DELETE FROM classes WHERE project_id=?", (pid,))
        c.execute("DELETE FROM projects WHERE id=?", (pid,))
    for f in files:
        (db.IMAGE_DIR / f).unlink(missing_ok=True)
    return {"ok": True}


@app.get("/api/projects/{pid}/stats")
def project_stats(pid: int):
    """Numbers for the dashboard charts: accepted boxes per label, where the boxes came from, test images."""
    with db.connect() as c:
        _need_project(c, pid)
        labels = [
            {"id": r["id"], "name": r["name"], "color": r["color"], "n": r["n"]}
            for r in c.execute(
                """SELECT c.id, c.name, c.color, COUNT(a.id) AS n FROM classes c
                   LEFT JOIN annotations a ON a.class_id=c.id AND a.status='accepted'
                   WHERE c.project_id=? GROUP BY c.id ORDER BY c.id""", (pid,))
        ]
        sources = {"manual": 0, "sam": 0, "model": 0, "model_edited": 0}
        for r in c.execute(
            """SELECT a.source, COUNT(*) AS n FROM annotations a JOIN images i ON i.id=a.image_id
               WHERE i.project_id=? AND a.status='accepted' GROUP BY a.source""", (pid,)):
            sources[r["source"]] = r["n"]
        n_test = c.execute("SELECT COUNT(*) FROM images WHERE project_id=? AND holdout=1", (pid,)).fetchone()[0]
    return {"labels": labels, "sources": sources, "n_boxes": sum(sources.values()), "n_test": n_test}


# ---------- labels (classes) ----------
@app.get("/api/projects/{pid}/classes")
def list_classes(pid: int):
    with db.connect() as c:
        _need_project(c, pid)
        return [_class_row(r) for r in c.execute("SELECT * FROM classes WHERE project_id=? ORDER BY id", (pid,))]


@app.post("/api/projects/{pid}/classes")
def add_class(pid: int, body: ClassIn):
    with db.connect() as c:
        _need_project(c, pid)
        n = c.execute("SELECT COUNT(*) FROM classes WHERE project_id=?", (pid,)).fetchone()[0]
        color = body.color or PALETTE[n % len(PALETTE)]
        prompt = (body.prompt or "").strip() or None
        try:
            cur = c.execute(
                "INSERT INTO classes (project_id, name, color, prompt) VALUES (?,?,?,?)",
                (pid, body.name.strip(), color, prompt),
            )
        except Exception as e:
            if _is_unique_error(e):
                raise HTTPException(409, "this label already exists in the project")
            raise
        return _class_row(c.execute("SELECT * FROM classes WHERE id=?", (cur.lastrowid,)).fetchone())


@app.patch("/api/classes/{cid}")
def patch_class(cid: int, body: ClassPatch):
    with db.connect() as c:
        if not c.execute("SELECT 1 FROM classes WHERE id=?", (cid,)).fetchone():
            raise HTTPException(404, "label not found")
        try:
            if body.name is not None:
                c.execute("UPDATE classes SET name=? WHERE id=?", (body.name.strip(), cid))
            if body.color is not None:
                c.execute("UPDATE classes SET color=? WHERE id=?", (body.color, cid))
            if body.prompt is not None:
                c.execute("UPDATE classes SET prompt=? WHERE id=?", ((body.prompt.strip() or None), cid))
        except Exception as e:
            if _is_unique_error(e):
                raise HTTPException(409, "this label already exists in the project")
            raise
        return _class_row(c.execute("SELECT * FROM classes WHERE id=?", (cid,)).fetchone())


@app.delete("/api/classes/{cid}")
def delete_class(cid: int, force: bool = False):
    with db.connect() as c:
        if not c.execute("SELECT 1 FROM classes WHERE id=?", (cid,)).fetchone():
            raise HTTPException(404, "label not found")
        n = c.execute("SELECT COUNT(*) FROM annotations WHERE class_id=?", (cid,)).fetchone()[0]
        if n and not force:
            raise HTTPException(409, f"{n} annotations use this label")
        c.execute("DELETE FROM annotations WHERE class_id=?", (cid,))
        c.execute("DELETE FROM classes WHERE id=?", (cid,))
    return {"ok": True, "deleted_annotations": n}


# ---------- images ----------
@app.post("/api/projects/{pid}/images")
async def upload_images(pid: int, files: list[UploadFile] = File(...)):
    with db.connect() as c:
        _need_project(c, pid)
    out = []
    for f in files:
        raw = await f.read()
        try:
            img = Image.open(io.BytesIO(raw))
            img = ImageOps.exif_transpose(img)  # phone photos: respect orientation
            img = img.convert("RGB")
        except Exception:
            raise HTTPException(400, f"{f.filename}: not a valid image")
        name = f"{uuid.uuid4().hex[:12]}.jpg"
        img.save(db.IMAGE_DIR / name, quality=95)
        with db.connect() as c:
            cur = c.execute(
                "INSERT INTO images (project_id, filename, original_name, width, height, created_at) VALUES (?,?,?,?,?,?)",
                (pid, name, f.filename or name, img.width, img.height, time.time()),
            )
            out.append({"id": cur.lastrowid, "filename": name, "width": img.width, "height": img.height})
    return out


@app.get("/api/projects/{pid}/images")
def list_images(pid: int):
    with db.connect() as c:
        _need_project(c, pid)
        rows = c.execute(
            """SELECT i.*,
                      (SELECT COUNT(*) FROM annotations a WHERE a.image_id=i.id AND a.status='accepted') AS n_ann
               FROM images i WHERE i.project_id=? ORDER BY i.id""",
            (pid,),
        ).fetchall()
        return [{**dict(r), "holdout": bool(r["holdout"])} for r in rows]


@app.patch("/api/images/{image_id}")
def patch_image(image_id: int, body: ImagePatch):
    with db.connect() as c:
        if not c.execute("SELECT 1 FROM images WHERE id=?", (image_id,)).fetchone():
            raise HTTPException(404)
        if body.holdout is not None:
            c.execute("UPDATE images SET holdout=? WHERE id=?", (1 if body.holdout else 0, image_id))
        r = c.execute("SELECT * FROM images WHERE id=?", (image_id,)).fetchone()
        return {**dict(r), "holdout": bool(r["holdout"])}


class HoldoutAll(BaseModel):
    holdout: bool


@app.post("/api/projects/{pid}/holdout")
def set_holdout_all(pid: int, body: HoldoutAll):
    """Mark every image of the project as test image (or none). Handy for small hand-labeled evaluation sets."""
    with db.connect() as c:
        _need_project(c, pid)
        c.execute("UPDATE images SET holdout=? WHERE project_id=?", (1 if body.holdout else 0, pid))
        return {"ok": True, "images": c.execute("SELECT COUNT(*) FROM images WHERE project_id=?", (pid,)).fetchone()[0]}


@app.get("/api/images/{image_id}/file")
def image_file(image_id: int):
    with db.connect() as c:
        r = c.execute("SELECT filename FROM images WHERE id=?", (image_id,)).fetchone()
    if not r:
        raise HTTPException(404)
    return FileResponse(db.IMAGE_DIR / r["filename"], media_type="image/jpeg")


@app.delete("/api/images/{image_id}")
def delete_image(image_id: int):
    with db.connect() as c:
        r = c.execute("SELECT filename FROM images WHERE id=?", (image_id,)).fetchone()
        if not r:
            raise HTTPException(404)
        c.execute("DELETE FROM annotations WHERE image_id=?", (image_id,))
        c.execute("DELETE FROM images WHERE id=?", (image_id,))
    (db.IMAGE_DIR / r["filename"]).unlink(missing_ok=True)
    return {"ok": True}


# ---------- annotations ----------
@app.get("/api/images/{image_id}/annotations")
def get_annotations(image_id: int):
    with db.connect() as c:
        return [_ann_row(r) for r in c.execute("SELECT * FROM annotations WHERE image_id=? ORDER BY id", (image_id,))]


@app.put("/api/images/{image_id}/annotations")
def put_annotations(image_id: int, body: list[AnnIn]):
    """Replace all annotations of an image (simple, idempotent autosave)."""
    with db.connect() as c:
        img = c.execute("SELECT project_id FROM images WHERE id=?", (image_id,)).fetchone()
        if not img:
            raise HTTPException(404)
        valid = {r["id"] for r in c.execute("SELECT id FROM classes WHERE project_id=?", (img["project_id"],))}
        for a in body:
            if a.class_id not in valid:
                raise HTTPException(400, f"unknown class_id {a.class_id}")
        c.execute("DELETE FROM annotations WHERE image_id=?", (image_id,))
        c.executemany(
            "INSERT INTO annotations (image_id, class_id, bbox, polygon, source, status, score) VALUES (?,?,?,?,?,?,?)",
            [
                (image_id, a.class_id, json.dumps(a.bbox), json.dumps(a.polygon) if a.polygon else None,
                 a.source, a.status, a.score)
                for a in body
            ],
        )
        return [_ann_row(r) for r in c.execute("SELECT * FROM annotations WHERE image_id=? ORDER BY id", (image_id,))]


# ---------- telemetry ----------
@app.post("/api/events")
def add_event(e: EventIn):
    with db.connect() as c:
        c.execute(
            "INSERT INTO events (ts, image_id, kind, payload) VALUES (?,?,?,?)",
            (time.time(), e.image_id, e.kind, json.dumps(e.payload)),
        )
    return {"ok": True}


@app.get("/api/events")
def list_events():
    with db.connect() as c:
        return [
            {**dict(r), "payload": json.loads(r["payload"])}
            for r in c.execute("SELECT * FROM events ORDER BY id")
        ]


# ---------- export ----------
@app.get("/api/projects/{pid}/export")
def export(pid: int, format: str = Query("coco", pattern="^(coco|yolo|voc)$")):
    with db.connect() as c:
        proj = _need_project(c, pid)
        classes = [_class_row(r) for r in c.execute("SELECT * FROM classes WHERE project_id=? ORDER BY id", (pid,))]
        images = [dict(r) for r in c.execute("SELECT * FROM images WHERE project_id=? ORDER BY id", (pid,))]
        anns = [
            _ann_row(r)
            for r in c.execute(
                """SELECT a.* FROM annotations a JOIN images i ON i.id=a.image_id
                   WHERE i.project_id=? AND a.status='accepted' ORDER BY a.id""", (pid,))
        ]
    files = exporters.build(format, classes, images, anns)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for path, data in files.items():
            z.writestr(path, data)
        for img in images:  # ship the images together with the labels
            z.write(db.IMAGE_DIR / img["filename"], f"images/{img['filename']}")
    buf.seek(0)
    slug = re.sub(r"[^A-Za-z0-9]+", "_", proj["name"]).strip("_") or "project"
    return StreamingResponse(
        buf,
        media_type="application/zip",
        headers={"Content-Disposition": f"attachment; filename={slug}_{format}.zip"},
    )


# ---------- SAM (click-to-segment, works on any image) ----------
def _image_path(image_id: int) -> str:
    with db.connect() as c:
        r = c.execute("SELECT filename FROM images WHERE id=?", (image_id,)).fetchone()
    if not r:
        raise HTTPException(404, "image not found")
    return str(db.IMAGE_DIR / r["filename"])


@app.get("/api/sam/status")
def sam_status():
    return sam_service.status()


@app.post("/api/sam/embed")
def sam_embed(body: SamIn):
    """Pre-compute the image embedding so the first click is instant."""
    try:
        return sam_service.embed(body.image_id, _image_path(body.image_id))
    except SamUnavailable as e:
        raise HTTPException(503, str(e))


@app.post("/api/sam/predict")
def sam_predict(body: SamIn):
    try:
        return sam_service.predict(body.image_id, _image_path(body.image_id), body.points, body.labels, body.box)
    except SamUnavailable as e:
        raise HTTPException(503, str(e))
    except ValueError as e:
        raise HTTPException(400, str(e))


# ---------- pre-labeling (open-vocabulary detector, or the project's fine-tuned model) ----------
@app.get("/api/detect/status")
def detect_status():
    return detector_service.status()


@app.post("/api/detect")
def detect(body: DetectIn):
    path = _image_path(body.image_id)
    with db.connect() as c:
        img = c.execute("SELECT project_id FROM images WHERE id=?", (body.image_id,)).fetchone()
        proj = c.execute("SELECT * FROM projects WHERE id=?", (img["project_id"],)).fetchone()
        classes = [dict(r) for r in c.execute("SELECT * FROM classes WHERE project_id=? ORDER BY id", (proj["id"],))]
    if body.class_ids is not None:
        classes = [c for c in classes if c["id"] in body.class_ids]
    if not classes:
        raise HTTPException(400, "this project has no labels yet: add labels first")
    prompts = {c["id"]: prompt_for(c) for c in classes}
    names = {c["id"]: c["name"] for c in classes}
    model_dir = None
    if proj["model_dir"] and (db.DATA_DIR / proj["model_dir"] / "config.json").exists():
        model_dir = str(db.DATA_DIR / proj["model_dir"])
    try:
        r = detector_service.detect(body.image_id, path, prompts, body.threshold, model_dir=model_dir, names=names)
    except SamUnavailable as e:
        raise HTTPException(503, str(e))
    return {**r, "model": proj["model_dir"] if model_dir else "zero-shot OWLv2"}


# ---------- fine-tuning a detector on the project's own labels ----------
_jobs: dict = {}  # project id -> {"proc", "log", "name", "started"}
BACKEND_DIR = Path(__file__).resolve().parent.parent


def _models_of(pid: int) -> list[dict]:
    out = []
    for d in sorted(db.MODEL_DIR.glob("*/train_info.json")):
        info = json.loads(d.read_text())
        if info.get("project_id") == pid:
            out.append({"dir": f"models/{d.parent.name}", "name": d.parent.name, **info})
    return out


@app.get("/api/projects/{pid}/models")
def list_models(pid: int):
    with db.connect() as c:
        _need_project(c, pid)
    return _models_of(pid)


@app.post("/api/projects/{pid}/train")
def start_training(pid: int, body: TrainIn):
    with db.connect() as c:
        _need_project(c, pid)
        n = c.execute(
            """SELECT COUNT(DISTINCT a.image_id) FROM annotations a JOIN images i ON i.id=a.image_id
               WHERE i.project_id=? AND i.holdout=0 AND a.status='accepted'""", (pid,)).fetchone()[0]
    job = _jobs.get(pid)
    if job and job["proc"].poll() is None:
        raise HTTPException(409, "training is already running for this project")
    if n < 6:
        raise HTTPException(400, f"need at least 6 labeled images that are not test images (found {n})")
    name = f"project{pid}_{time.strftime('%Y%m%d_%H%M%S')}"
    log = db.MODEL_DIR / f"train_{pid}.log"
    f = open(log, "w")
    proc = subprocess.Popen(
        [sys.executable, "-u", "-m", "app.train", "--project", str(pid), "--epochs", str(body.epochs),
         "--base", body.base, "--name", name, "--activate"],
        cwd=BACKEND_DIR, stdout=f, stderr=subprocess.STDOUT,
    )
    _jobs[pid] = {"proc": proc, "log": log, "name": name, "started": time.time()}
    return {"ok": True, "name": name, "images": n}


@app.get("/api/projects/{pid}/train")
def training_status(pid: int):
    job = _jobs.get(pid)
    if not job:
        return {"state": "idle", "log": ""}
    rc = job["proc"].poll()
    state = "running" if rc is None else "done" if rc == 0 else "failed"
    try:
        tail = job["log"].read_text()[-1800:]
    except OSError:
        tail = ""
    return {"state": state, "name": job["name"], "seconds": round(time.time() - job["started"]), "log": tail}
