"""Print the top detector scores per label for one image (diagnostic; zero-shot OWLv2 or a fine-tuned model).

Usage (from the project folder, native env):
    backend/.venv/bin/python scripts/probe_scores.py data/images/<file> --project "My project" [--top 8]
    ... --try "a pedestrian" "a person on foot"      (extra text prompts to compare)
"""
import argparse
import os
import sqlite3
import sys

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "backend"))
from PIL import Image  # noqa: E402

from app.detector import HFOwlBackend, prompt_for  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--project", default=None, help="project id or name (its labels and AI prompts are used)")
    ap.add_argument("--top", type=int, default=8)
    ap.add_argument("--try", dest="extra", nargs="*", default=[], help="extra text prompts to compare")
    a = ap.parse_args()
    data = os.environ.get("DATA_DIR", os.path.join(ROOT, "data"))
    conn = sqlite3.connect(os.path.join(data, "annotate.db"))
    conn.row_factory = sqlite3.Row
    projs = conn.execute("SELECT id, name FROM projects").fetchall()
    pid = next((p["id"] for p in projs if a.project in (str(p["id"]), p["name"])), None) if a.project else (projs[0]["id"] if len(projs) == 1 else None)
    if pid is None:
        raise SystemExit(f"choose a project with --project: {[(p['id'], p['name']) for p in projs]}")
    labels = conn.execute("SELECT * FROM classes WHERE project_id=? ORDER BY id", (pid,)).fetchall()
    names = [r["name"] for r in labels] + [f'"{q}"' for q in a.extra]
    prompts = [prompt_for(r) for r in labels] + list(a.extra)
    raw = HFOwlBackend().detect(Image.open(a.image).convert("RGB"), prompts)
    for qi, n in enumerate(names):
        sc = sorted((float(s) for s, l in zip(raw["scores"], raw["labels"]) if l == qi), reverse=True)[: a.top]
        print(f"{n:14s}", " ".join(f"{s:.2f}" for s in sc) or "-")


if __name__ == "__main__":
    main()
