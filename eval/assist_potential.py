#!/usr/bin/env python3
"""What could pre-labeling save? Compare the model's proposals with YOUR final boxes on the assisted images.

    backend/.venv/bin/python eval/assist_potential.py [--iou 0.5] [--t-accept 1.5] [--t-reject 1.0]

A proposal that matches a final box (same class, IoU >= --iou) could be accepted with one key press.
Every other final box must still be drawn (manual cost) and every unmatched proposal rejected.
Simulated time = matched * t_accept + missed * t_manual + false_proposals * t_reject, where t_manual is the
MEASURED manual time per box on the gold images. t_accept / t_reject are assumptions (stated in the output).
Score cut-offs are chosen per class to maximise the time saved, on one half of the images, and applied to the
OTHER half (2-fold cross-validation), so the cut-offs never see the images they are scored on. A class whose
best net saving is <= 0 is switched off (all its boxes are drawn by hand).
"""
import argparse
import json
import random

from common import DATA_DIR, OUT_DIR, class_rows, connect, images_with_split, model_dir_for, project_id, save  # noqa: E402
import metrics  # noqa: E402


def simulate(gt_by_img, det_by_img, thr, iou, t_manual, t_accept, t_reject, classes):
    """-> dict with matched / missed / false counts and times (seconds)."""
    matched = missed = false = 0
    for img, g in gt_by_img.items():
        for cid in classes:
            gb = [b for c, b in g if c == cid]
            db = [(b, s) for c, b, s in det_by_img.get(img, []) if c == cid and s >= thr.get(cid, 0.3)]
            m = metrics.match(gb, db, iou)
            matched += sum(m)
            false += len(m) - sum(m)
            missed += len(gb) - sum(m)
    n = matched + missed
    t_assist = matched * t_accept + missed * t_manual + false * t_reject
    return {"boxes": n, "matched": matched, "missed": missed, "false": false,
            "t_manual_all": n * t_manual, "t_assist": t_assist,
            "saving": 1 - t_assist / (n * t_manual) if n else float("nan")}


CANDIDATES = [round(0.05 + 0.05 * i, 2) for i in range(19)]


def choose_thresholds(gt, dets, classes, iou, t_manual, t_accept, t_reject):
    """Per class: the score cut-off with the largest net time saving; 1.01 (= class off) if none is positive."""
    out = {}
    for cid in classes:
        best, best_net = 1.01, 0.0
        for th in CANDIDATES:
            r = simulate(gt, dets, {cid: th}, iou, t_manual, t_accept, t_reject, [cid])
            net = r["matched"] * (t_manual - t_accept) - r["false"] * t_reject
            if net > best_net:
                best, best_net = th, net
        out[cid] = best
    return out


def cross_validated(gt, dets, classes, iou, t_manual, t_accept, t_reject, seed=42):
    """2-fold: thresholds from one half, scored on the other. Returns per-class totals and the chosen cut-offs."""
    ids = sorted(gt)
    random.Random(seed).shuffle(ids)
    folds = [ids[::2], ids[1::2]]
    per = {c: {"boxes": 0, "matched": 0, "missed": 0, "false": 0, "thr": []} for c in classes}
    for k in range(2):
        tr, te = folds[1 - k], folds[k]
        thr = choose_thresholds({i: gt[i] for i in tr}, {i: dets.get(i, []) for i in tr}, classes, iou, t_manual, t_accept, t_reject)
        for c in classes:
            r = simulate({i: gt[i] for i in te}, {i: dets.get(i, []) for i in te}, thr, iou, t_manual, t_accept, t_reject, [c])
            for key in ("boxes", "matched", "missed", "false"):
                per[c][key] += r[key]
            per[c]["thr"].append(thr[c])
    return per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--split", default="assisted", choices=["assisted", "gold"],
                    help="use 'gold' to evaluate a model that was trained on the assisted images")
    ap.add_argument("--project", default=None)
    ap.add_argument("--model", default="", help="fine-tuned model folder in data/models (default: zero-shot)")
    ap.add_argument("--t-accept", type=float, default=1.5)
    ap.add_argument("--t-reject", type=float, default=1.0)
    a = ap.parse_args()

    import telemetry_report
    from detector_eval import run_detector

    conn = connect()
    rows = telemetry_report.build(conn)
    gold = [r for r in rows if r["split"] == "gold"]
    if not gold:
        raise SystemExit("no gold sessions in telemetry yet")
    t_manual = sum(r["seconds"] for r in gold) / sum(r["boxes"] for r in gold)

    pid = project_id(conn, a.project)
    imgs = [i for i in images_with_split(conn, pid) if i["split"] == a.split]
    classes, base_prompts = class_rows(conn, pid)
    gt = {}
    for i in imgs:
        gt[i["id"]] = [(r["class_id"], json.loads(r["bbox"])) for r in conn.execute(
            "SELECT class_id, bbox FROM annotations WHERE image_id=? AND status='accepted'", (i["id"],))]
    dets, _ = run_detector(imgs, classes, {}, base_prompts=base_prompts, model_dir=model_dir_for(a.model))

    per = cross_validated(gt, dets, list(classes), a.iou, t_manual, a.t_accept, a.t_reject)
    tot = {k: sum(v[k] for v in per.values()) for k in ("boxes", "matched", "missed", "false")}
    t_manual_all = tot["boxes"] * t_manual
    t_assist = tot["matched"] * a.t_accept + tot["missed"] * t_manual + tot["false"] * a.t_reject
    rows_md = []
    for cid, name in classes.items():
        v = per[cid]
        net = v["matched"] * (t_manual - a.t_accept) - v["false"] * a.t_reject
        thr = " / ".join("off" if t > 1 else f"{t:.2f}" for t in v["thr"])
        rows_md.append(f"| {name} | {v['boxes']} | {v['matched']} | {v['false']} | {net:+.0f} s | {thr} |")
    L = [f"# Potential of pre-labeling on the {a.split} images (2-fold cross-validated cut-offs)", "",
         f"- final boxes (your labels): {tot['boxes']}",
         f"- proposals accepted with one key (match a final box, IoU >= {a.iou}, same class): {tot['matched']} "
         f"({100 * tot['matched'] / max(tot['boxes'], 1):.0f}% of boxes)",
         f"- boxes still drawn by hand: {tot['missed']}",
         f"- wrong / extra proposals to reject: {tot['false']}", "",
         f"Measured manual time: {t_manual:.1f} s per box (gold images). Assumed: accept {a.t_accept} s, reject {a.t_reject} s.", "",
         f"**Simulated time: manual {t_manual_all:.0f} s -> assisted {t_assist:.0f} s "
         f"({100 * (1 - t_assist / t_manual_all):.0f}% saving).**", "",
         "## Per class (net = time saved by accepting matches minus time lost rejecting wrong proposals)", "",
         "| class | boxes | matched | wrong proposals | net | cut-off per fold |", "|---|---|---|---|---|---|", *rows_md, "",
         "Cut-offs are chosen on one half of the images and scored on the other half; 'off' = class not proposed. "
         "This is a simulation, not a measurement: it assumes the matched proposals are accepted unchanged."]
    save(f"assist_potential_{a.split}.md" if a.split != "assisted" else "assist_potential.md", "\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
