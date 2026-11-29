"""SQLite persistence (stdlib only, no ORM).

Data model: a *project* owns its images and its own label set (classes). Labels are data created by the user
in the app; there are no labels in the source code. Each label can carry an optional text prompt that tells
the open-vocabulary detector what to look for (default: the label name itself).
"""
import os
import sqlite3
import time
from pathlib import Path

DATA_DIR = Path(os.environ.get("DATA_DIR", "./data")).resolve()
IMAGE_DIR = DATA_DIR / "images"
MODEL_DIR = DATA_DIR / "models"
DB_PATH = DATA_DIR / "annotate.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS projects (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE,
    description TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL,
    model_dir TEXT              -- fine-tuned detector used for pre-labeling (NULL = zero-shot OWLv2)
);
CREATE TABLE IF NOT EXISTS classes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    color TEXT NOT NULL DEFAULT '#ff0000',
    prompt TEXT,                -- text prompt for the detector; NULL = use the label name
    UNIQUE (project_id, name)
);
CREATE TABLE IF NOT EXISTS images (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    filename TEXT NOT NULL UNIQUE,
    original_name TEXT NOT NULL,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    created_at REAL NOT NULL,
    holdout INTEGER NOT NULL DEFAULT 0   -- 1 = test image: never used for training, used to measure quality
);
CREATE INDEX IF NOT EXISTS idx_img_project ON images(project_id);
CREATE TABLE IF NOT EXISTS annotations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    image_id INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
    class_id INTEGER NOT NULL REFERENCES classes(id) ON DELETE CASCADE,
    bbox TEXT NOT NULL,            -- JSON [x, y, w, h] in image pixels
    polygon TEXT,                  -- JSON [[x, y], ...] or NULL
    source TEXT NOT NULL DEFAULT 'manual',    -- manual | sam | model | model_edited
    status TEXT NOT NULL DEFAULT 'accepted',  -- accepted | proposed
    score REAL
);
CREATE INDEX IF NOT EXISTS idx_ann_image ON annotations(image_id);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    image_id INTEGER,
    kind TEXT NOT NULL,
    payload TEXT NOT NULL DEFAULT '{}'
);
"""

LEGACY_PROJECT_NAME = "Imported data (single-project version)"


def connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def _columns(conn, table: str) -> list[str]:
    return [r[1] for r in conn.execute(f"PRAGMA table_info({table})")]


def _migrate_legacy(conn) -> None:
    """Databases from the single-project version (global classes, no projects): keep every image, label and
    annotation by moving them into one project. Class ids stay the same, so annotations remain valid."""
    now = time.time()
    n_images = conn.execute("SELECT COUNT(*) FROM images").fetchone()[0]
    n_classes = conn.execute("SELECT COUNT(*) FROM classes").fetchone()[0]
    conn.execute("PRAGMA foreign_keys = OFF")
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS projects (
            id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL UNIQUE,
            description TEXT NOT NULL DEFAULT '', created_at REAL NOT NULL, model_dir TEXT);
        """
    )
    pid = None
    if n_images or n_classes:
        pid = conn.execute(
            "INSERT INTO projects (name, description, created_at) VALUES (?,?,?)",
            (LEGACY_PROJECT_NAME, "Images and labels created before projects existed.", now),
        ).lastrowid
    conn.executescript(
        """
        CREATE TABLE classes_new (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
            name TEXT NOT NULL, color TEXT NOT NULL DEFAULT '#ff0000', prompt TEXT,
            UNIQUE (project_id, name));
        """
    )
    if pid is not None:
        conn.execute("INSERT INTO classes_new (id, project_id, name, color) SELECT id, ?, name, color FROM classes", (pid,))
    conn.executescript("DROP TABLE classes; ALTER TABLE classes_new RENAME TO classes;")
    if "project_id" not in _columns(conn, "images"):
        conn.execute("ALTER TABLE images ADD COLUMN project_id INTEGER REFERENCES projects(id) ON DELETE CASCADE")
        if pid is not None:
            conn.execute("UPDATE images SET project_id=?", (pid,))
    conn.execute("PRAGMA foreign_keys = ON")


def _import_gold_split(conn) -> None:
    """Old versions kept the test images in data/gold_split.json; they become hold-out images in the database."""
    import json

    f = DATA_DIR / "gold_split.json"
    if not f.exists():
        return
    gold = json.loads(f.read_text()).get("gold", [])
    conn.executemany("UPDATE images SET holdout=1 WHERE original_name=?", [(n,) for n in gold])


def init() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    with connect() as conn:
        has_classes = bool(conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='classes'").fetchone())
        if has_classes and "project_id" not in _columns(conn, "classes"):
            _migrate_legacy(conn)
        conn.executescript(SCHEMA)  # creates whatever is missing (all tables on a fresh install)
        if "holdout" not in _columns(conn, "images"):
            conn.execute("ALTER TABLE images ADD COLUMN holdout INTEGER NOT NULL DEFAULT 0")
            _import_gold_split(conn)


def find_project(conn, arg) -> int:
    """Project id from an id or a name (command-line tools). None = the only project."""
    rows = conn.execute("SELECT id, name FROM projects ORDER BY id").fetchall()
    if arg is not None and str(arg) != "":
        for r in rows:
            if str(r["id"]) == str(arg) or r["name"] == str(arg):
                return r["id"]
        raise SystemExit(f"unknown project {arg!r}; known: {[(r['id'], r['name']) for r in rows]}")
    if len(rows) == 1:
        return rows[0]["id"]
    raise SystemExit(f"choose a project with --project: {[(r['id'], r['name']) for r in rows]}")
