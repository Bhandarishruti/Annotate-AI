#!/usr/bin/env python3
"""Pick the most useful new images for labeling (non-destructive: copies the winners to data/upload_batch_1/, _2/, ...).

New image = a file in data/raw that is not in the database yet. Steps:
  1. drop near-duplicates (perceptual dHash, Hamming distance <= --dup-dist)
  2. run the zero-shot detector (OWLv2, local) and count detections per class
  3. score images: rare classes count more (e_scooter, cargo_bike ...); images with nothing relevant are dropped,
     very crowded images (> --max-det detections) are dropped because they take long to review
  4. copy the best --n images (in batches, best first) to data/upload_batch_<k>/ and write data/triage.csv
Then upload the files of data/upload_batch_1 in the app, run `make autolabel`, review.

    backend/.venv/bin/python scripts/triage.py --n 300
"""
import argparse
import csv
import os
import shutil
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))
DATA_DIR = Path(os.environ.get("DATA_DIR", ROOT / "data")).resolve()

# Street-scene case study only: which objects the triage looks for. (Not used by the app itself.)
TRIAGE_PROMPTS = {
    "person": "a pedestrian", "bicycle": "a bicycle", "cargo_bike": "a cargo bike", "e_scooter": "an electric scooter",
    "car": "a car", "tram": "a tram", "traffic_sign": "a traffic sign", "traffic_light": "a traffic light",
}
WEIGHT = {"e_scooter": 6, "cargo_bike": 6, "bicycle": 2, "traffic_light": 2, "tram": 2, "traffic_sign": 1, "person": 1, "car": 0.5}
CUTOFF = {"e_scooter": 0.25, "cargo_bike": 0.25, "bicycle": 0.30, "traffic_light": 0.35, "tram": 0.30,
          "traffic_sign": 0.30, "person": 0.25, "car": 0.30}


def dhash(img, size=8) -> int:
    g = img.convert("L").resize((size + 1, size))
    px = list(g.getdata())
    bits = 0
    for r in range(size):
        for c in range(size):
            bits = (bits << 1) | (px[r * (size + 1) + c] > px[r * (size + 1) + c + 1])
    return bits


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def score(counts: dict, max_det: int):
    """Weighted count (each class capped at 3 so one crowded class does not dominate); None = drop."""
    if sum(counts.values()) > max_det:
        return None
    s = sum(WEIGHT.get(c, 1) * min(n, 3) for c, n in counts.items())
    return s if s > 0 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--dup-dist", type=int, default=6)
    ap.add_argument("--max-det", type=int, default=25)
    ap.add_argument("--min-side", type=int, default=600)
    ap.add_argument("--batch", type=int, default=250, help="images per upload folder (upload_batch_1, upload_batch_2, ...)")
    a = ap.parse_args()

    from PIL import Image
    from app.detector import HFOwlBackend, DetectorService

    conn = sqlite3.connect(DATA_DIR / "annotate.db")
    known = {r[0] for r in conn.execute("SELECT original_name FROM images")}
    raw = sorted(p for p in (DATA_DIR / "raw").iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png") and p.name not in known)
    print(f"{len(raw)} new files")

    keep, hashes = [], []
    for p in raw:
        try:
            im = Image.open(p)
            im.load()
        except Exception:
            print(f"  unreadable, skipped: {p.name}")
            continue
        if min(im.size) < a.min_side * 0.6 or max(im.size) < a.min_side:
            continue
        h = dhash(im)
        if any(hamming(h, o) <= a.dup_dist for o in hashes):
            continue
        hashes.append(h)
        keep.append(p)
    print(f"{len(keep)} after removing unreadable, tiny and near-duplicate files")

    svc = DetectorService(backend=HFOwlBackend())
    ids = {n: i for i, n in enumerate(TRIAGE_PROMPTS)}
    prompts = {i: TRIAGE_PROMPTS[n] for n, i in ids.items()}
    rows = []
    for k, p in enumerate(keep, 1):
        r = svc.detect(k, str(p), prompts, 0.0, max_det=200, offsets={ids[n]: c for n, c in CUTOFF.items()})
        counts = {}
        for d in r["detections"]:
            name = next(n for n, i in ids.items() if i == d["class_id"])
            counts[name] = counts.get(name, 0) + 1
        s = score(counts, a.max_det)
        rows.append((p, counts, s))
        print(f"\r  detecting {k}/{len(keep)}", end="", flush=True)
    print()
    good = sorted([r for r in rows if r[2] is not None], key=lambda r: -r[2])[: a.n]

    for i, (p, _, _) in enumerate(good):  # best images first -> batch 1
        out = DATA_DIR / f"upload_batch_{i // a.batch + 1}"
        out.mkdir(exist_ok=True)
        shutil.copy2(p, out / p.name)
    with open(DATA_DIR / "triage.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "score", "selected"] + list(WEIGHT))
        chosen = {p for p, _, _ in good}
        for p, c, s in rows:
            w.writerow([p.name, s, p in chosen] + [c.get(n, 0) for n in WEIGHT])
    tot = {n: sum(c.get(n, 0) for _, c, _ in good) for n in WEIGHT}
    print(f"selected {len(good)} images -> data/upload_batch_1 ... upload_batch_{(len(good) - 1) // a.batch + 1}")
    print("detected objects in the selection:", ", ".join(f"{n} {v}" for n, v in tot.items()))


if __name__ == "__main__":
    main()
