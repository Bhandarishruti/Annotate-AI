"""Shared helpers for the evaluation scripts (read the annotation DB, test images, paths)."""
import json
import os
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

DATA_DIR = Path(os.environ.get("DATA_DIR", ROOT / "data")).resolve()
OUT_DIR = ROOT / "eval" / "out"


def connect() -> sqlite3.Connection:
    db = DATA_DIR / "annotate.db"
    if not db.exists():
        raise SystemExit(f"database not found: {db} (run the app once, or set DATA_DIR)")
    c = sqlite3.connect(db)
    c.row_factory = sqlite3.Row
    return c


def project_id(conn, arg=None) -> int:
    """Project to evaluate: --project ID or name; default = the only project, else the one with most test images."""
    rows = conn.execute("SELECT id, name FROM projects ORDER BY id").fetchall()
    if not rows:
        raise SystemExit("no projects in the database")
    if arg:
        for r in rows:
            if str(r["id"]) == str(arg) or r["name"] == arg:
                return r["id"]
        raise SystemExit(f"unknown project {arg!r}; known: {[(r['id'], r['name']) for r in rows]}")
    if len(rows) == 1:
        return rows[0]["id"]
    best = conn.execute(
        "SELECT project_id FROM images WHERE holdout=1 GROUP BY project_id ORDER BY COUNT(*) DESC LIMIT 1").fetchone()
    pid = best["project_id"] if best else rows[0]["id"]
    print(f"several projects: using #{pid} (choose another with --project)")
    return pid


def class_rows(conn, pid):
    """-> ({class id: name}, {class id: AI prompt: its own prompt or the label name}); labels come from the project."""
    from app.detector import prompt_for

    rows = conn.execute("SELECT * FROM classes WHERE project_id=? ORDER BY id", (pid,)).fetchall()
    return {r["id"]: r["name"] for r in rows}, {r["id"]: prompt_for(r) for r in rows}


def images_with_split(conn, pid=None):
    """Images of a project. split = 'gold' for test (hold-out) images, which are labeled completely by hand and
    never trained on; 'assisted' for all other images."""
    pid = pid if pid is not None else project_id(conn)
    rows = conn.execute(
        "SELECT id, filename, original_name, width, height, holdout FROM images WHERE project_id=? ORDER BY id", (pid,)
    ).fetchall()
    return [dict(r, split="gold" if r["holdout"] else "assisted") for r in rows]


def model_dir_for(name):
    """--model NAME (a folder in data/models) -> path, or None for the zero-shot detector."""
    if not name:
        return None
    p = DATA_DIR / "models" / name
    if not (p / "config.json").exists():
        raise SystemExit(f"model not found: {p}")
    return str(p)


def save(name: str, text: str):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / name).write_text(text)
    print(f"wrote eval/out/{name}")
