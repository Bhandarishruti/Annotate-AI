#!/usr/bin/env python3
"""Pseudo-label the unlabeled images of a project with OUR OWN local model (no external service).

Works for any project and any labels: the detector is either zero-shot OWLv2 (each label's AI prompt, or its
name) or a fine-tuned model of that project (--model). Boxes are stored as *proposed* (dashed in the app,
source=model). A human must review them in the app: nothing is exported or trained on until it is accepted.
Test (hold-out) images are never touched.

    backend/.venv/bin/python scripts/autolabel.py --project "My project" [--model rtdetr_r50_b2] [--cutoff 0.3]
    ... --cutoff-for person=0.25 --cutoff-for traffic_light=0.2     (per-label cut-offs; lower = more proposals)
"""
import argparse
import json
import os
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))
DATA_DIR = Path(os.environ.get("DATA_DIR", ROOT / "data")).resolve()

from app.detector import DetectorService, prompt_for  # noqa: E402


def resolve_project(conn, arg):
    rows = conn.execute("SELECT id, name FROM projects ORDER BY id").fetchall()
    if arg:
        for r in rows:
            if str(r["id"]) == str(arg) or r["name"] == arg:
                return r["id"]
        raise SystemExit(f"unknown project {arg!r}; known: {[(r['id'], r['name']) for r in rows]}")
    if len(rows) == 1:
        return rows[0]["id"]
    raise SystemExit(f"several projects, choose one with --project: {[(r['id'], r['name']) for r in rows]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default=None, help="project id or name")
    ap.add_argument("--model", default="", help="fine-tuned model folder in data/models (default: zero-shot OWLv2)")
    ap.add_argument("--cutoff", type=float, default=0.3, help="minimum score of a proposal (lower = more, noisier proposals)")
    ap.add_argument("--cutoff-for", action="append", default=[], metavar="LABEL=VALUE", help="cut-off of one label")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    conn = sqlite3.connect(DATA_DIR / "annotate.db")
    conn.row_factory = sqlite3.Row
    pid = resolve_project(conn, a.project)
    labels = conn.execute("SELECT * FROM classes WHERE project_id=? ORDER BY id", (pid,)).fetchall()
    if not labels:
        raise SystemExit("this project has no labels yet")
    per_label = {k: float(v) for k, v in (p.split("=", 1) for p in a.cutoff_for)}
    unknown = set(per_label) - {r["name"] for r in labels}
    if unknown:
        raise SystemExit(f"unknown label(s) in --cutoff-for: {sorted(unknown)}")
    prompts = {r["id"]: prompt_for(r) for r in labels}
    names = {r["id"]: r["name"] for r in labels}
    cutoffs = {r["id"]: per_label.get(r["name"], a.cutoff) for r in labels}

    model_dir = None
    if a.model:
        model_dir = str(DATA_DIR / "models" / a.model)
        if not Path(model_dir, "config.json").exists():
            raise SystemExit(f"model not found: {model_dir}")

    todo = conn.execute(
        """SELECT id, filename FROM images i WHERE project_id=? AND holdout=0
           AND NOT EXISTS (SELECT 1 FROM annotations a WHERE a.image_id=i.id) ORDER BY id""", (pid,)).fetchall()
    if a.limit:
        todo = todo[: a.limit]
    print(f"{len(todo)} unlabeled non-test images, {len(labels)} labels, model: {a.model or 'zero-shot OWLv2'}")
    if not todo:
        return

    svc = DetectorService()
    n_boxes = 0
    for k, im in enumerate(todo, 1):
        r = svc.detect(im["id"], str(DATA_DIR / "images" / im["filename"]), prompts, 0.0, max_det=200,
                       offsets=cutoffs, model_dir=model_dir, names=names)
        with conn:
            for d in r["detections"]:
                conn.execute("INSERT INTO annotations (image_id, class_id, bbox, polygon, source, status, score) VALUES (?,?,?,?,?,?,?)",
                             (im["id"], d["class_id"], json.dumps(d["bbox"]), None, "model", "proposed", d["score"]))
        n_boxes += len(r["detections"])
        print(f"\r  {k}/{len(todo)}  ({n_boxes} proposals)", end="", flush=True)
    print("\nDone. Open the app and review: accept the right boxes (Y / Accept all), delete the wrong ones.")


if __name__ == "__main__":
    main()
