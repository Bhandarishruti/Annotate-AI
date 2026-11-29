#!/usr/bin/env python3
"""Does the AI help on DIFFERENT image types and NEW labels?  One row per project that has hand-labeled test images.

For every project the zero-shot detector gets only what the user typed in the app (label names, optional AI
prompts); nothing is tuned per domain. The test images (T) of the project are scored against the hand-drawn boxes.
A project that has a fine-tuned model can be scored with it too (--finetuned): the model that its pre-labeling uses.

    backend/.venv/bin/python eval/domains_report.py [--finetuned]
Writes eval/out/domains.md
"""
import argparse
import json
import math

from common import DATA_DIR, class_rows, connect, images_with_split, save  # noqa: E402
import metrics  # noqa: E402
from detector_eval import run_detector  # noqa: E402
from app.detector import DetectorService  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--finetuned", action="store_true", help="use each project's active fine-tuned model if it has one")
    ap.add_argument("--min-boxes", type=int, default=10)
    a = ap.parse_args()
    conn = connect()
    svc = DetectorService()
    rows, details = [], []
    for p in conn.execute("SELECT * FROM projects ORDER BY id").fetchall():
        imgs = [i for i in images_with_split(conn, p["id"]) if i["split"] == "gold"]
        classes, base_prompts = class_rows(conn, p["id"])
        gt = {}
        for i in imgs:
            gt[i["id"]] = [(r["class_id"], json.loads(r["bbox"])) for r in conn.execute(
                "SELECT class_id, bbox FROM annotations WHERE image_id=? AND status='accepted'", (i["id"],))]
        n_boxes = sum(len(v) for v in gt.values())
        if not imgs or n_boxes < a.min_boxes or not classes:
            print(f"skipping '{p['name']}': needs test images with at least {a.min_boxes} boxes")
            continue
        model = str(DATA_DIR / p["model_dir"]) if (a.finetuned and p["model_dir"]) else None
        print(f"\n== {p['name']} ({len(imgs)} test images, {n_boxes} boxes, model: {p['model_dir'] if model else 'zero-shot'})")
        dets, prompts = run_detector(imgs, classes, {}, service=svc, base_prompts=base_prompts, model_dir=model)
        res = metrics.evaluate(gt, dets, list(classes))
        per = {classes[c]: v for c, v in res["per_class"].items() if v["n_gt"]}
        rows.append(f"| {p['name']} | {len(classes)} | {len(imgs)} | {n_boxes} | {'fine-tuned' if model else 'zero-shot'} "
                    f"| {res['mAP50']:.3f} | {sum(v['ap30'] for v in per.values()) / len(per):.3f} |")
        for name, v in per.items():
            details.append(f"| {p['name']} | {name} | \"{prompts[next(c for c, n in classes.items() if n == name)]}\" "
                           f"| {v['n_gt']} | {v['ap50']:.2f} | {v['ap30']:.2f} |")
    if not rows:
        raise SystemExit("no project with enough hand-labeled test images")
    L = ["# Zero-shot AI assistance across image domains", "",
         "Test images are labeled completely by hand (no model help). The detector sees only the label names and optional "
         "AI prompts typed in the app; nothing is tuned per domain.", "",
         "| project | labels | test images | boxes | detector | mAP@0.5 | mAP@0.3 |", "|---|---|---|---|---|---|---|", *rows, "",
         "## Per label", "", "| project | label | prompt used | boxes | AP@0.5 | AP@0.3 |", "|---|---|---|---|---|---|", *details, ""]
    save("domains.md", "\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
