#!/usr/bin/env python3
"""Case study set-up: restore the AI prompts of the street-scene project (they were typed in the source code
before labels became user data). Renames the imported project and sets one prompt per label.

    python3 scripts/case_study_prompts.py            # from the project folder; DATA_DIR defaults to ./data

The app itself has no label list: this file is only the configuration of the street-scene case study. You can
set the same prompts by hand in the app (pencil icon next to a label).
"""
import os
import sqlite3
from pathlib import Path

DATA = Path(os.environ.get("DATA_DIR", Path(__file__).resolve().parent.parent / "data"))
NAME = "German urban mobility (case study)"
PROMPTS = {
    "person": "a pedestrian", "bicycle": "a bicycle", "cargo_bike": "a cargo bike", "e_scooter": "an electric scooter",
    "car": "a car", "tram": "a tram", "traffic_sign": "a traffic sign", "traffic_light": "a traffic light",
}

conn = sqlite3.connect(DATA / "annotate.db")
rows = conn.execute("SELECT id, name FROM projects ORDER BY id").fetchall()
legacy = [r for r in rows if r[1].startswith("Imported data")]
pid = (legacy or rows or [(None, None)])[0][0]
if pid is None:
    raise SystemExit("no project found: start the app once so the database is migrated")
with conn:
    if legacy:
        conn.execute("UPDATE projects SET name=?, description=? WHERE id=?",
                     (NAME, "Street-scene case study: 8 labels, hand-labeled test images, fine-tuned detector.", pid))
    n = 0
    for name, prompt in PROMPTS.items():
        n += conn.execute("UPDATE classes SET prompt=? WHERE project_id=? AND name=?", (prompt, pid, name)).rowcount
print(f"project #{pid}: {n} prompts set")
