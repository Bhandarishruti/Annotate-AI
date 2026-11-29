#!/usr/bin/env python3
"""Score the pre-labeler (zero-shot OWLv2, or a fine-tuned model) against the hand-labeled TEST images of a project.

    backend/.venv/bin/python eval/detector_eval.py [--project NAME] [--model rtdetr_r50_b2]
    backend/.venv/bin/python eval/detector_eval.py --prompt person="a person" --tag person_a_person   # ablation

Writes eval/out/: detector_<tag>.md / .json (AP per class, mAP), thresholds.json (best-F1 score threshold
per class), pr_curves_<tag>.png (needs matplotlib), failure_cases_<tag>.csv (missed / wrong detections).
"""
import argparse
import json

from common import DATA_DIR, class_rows, connect, images_with_split, model_dir_for, project_id, save, OUT_DIR  # noqa: E402  (also sets sys.path)
import metrics  # noqa: E402

from app.detector import MIN_RAW_SCORE, DetectorService  # noqa: E402


def load_gold(conn, split="gold", pid=None):
    imgs = [i for i in images_with_split(conn, pid) if i["split"] == split]
    if not imgs:
        raise SystemExit("no test images in this project: mark hand-labeled images as test images (T) in the app")
    classes, _ = class_rows(conn, pid)
    gt = {}
    for i in imgs:
        rows = conn.execute("SELECT class_id, bbox FROM annotations WHERE image_id=? AND status='accepted'", (i["id"],))
        gt[i["id"]] = [(r["class_id"], json.loads(r["bbox"])) for r in rows]
    return imgs, classes, gt


def run_detector(imgs, classes, prompts_override, service=None, base_prompts=None, model_dir=None):
    """classes {id: name}; base_prompts {id: prompt} (from the labels); prompts_override {name: prompt}."""
    service = service or DetectorService()
    prompts = {cid: prompts_override.get(name, (base_prompts or {}).get(cid) or name.replace("_", " "))
               for cid, name in classes.items()}
    dets = {}
    for n, i in enumerate(imgs, 1):
        print(f"\r  detecting {n}/{len(imgs)}", end="", flush=True)
        r = service.detect(i["id"], str(DATA_DIR / "images" / i["filename"]), prompts, MIN_RAW_SCORE, max_det=300,
                           names=classes, model_dir=model_dir)
        dets[i["id"]] = [(d["class_id"], d["bbox"], d["score"]) for d in r["detections"]]
    print()
    return dets, prompts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", action="append", default=[], metavar="CLASS=TEXT", help="override a class prompt")
    ap.add_argument("--tag", default="default")
    ap.add_argument("--project", default=None, help="project id or name (default: the project with test images)")
    ap.add_argument("--model", default="", help="fine-tuned model folder name in data/models (default: zero-shot OWLv2)")
    ap.add_argument("--split", default="gold", choices=["gold", "assisted"],
                    help="use assisted for prompt tuning; gold is the final test only")
    a = ap.parse_args()
    override = dict(p.split("=", 1) for p in a.prompt)

    conn = connect()
    pid = project_id(conn, a.project)
    imgs, classes, gt = load_gold(conn, a.split, pid)
    base_prompts = class_rows(conn, pid)[1]
    n_boxes = sum(len(v) for v in gt.values())
    print(f"{len(imgs)} test images, {n_boxes} ground-truth boxes")
    if n_boxes == 0:
        raise SystemExit("the gold images have no accepted boxes yet: label them first")
    dets, prompts = run_detector(imgs, classes, override, base_prompts=base_prompts, model_dir=model_dir_for(a.model))

    res = metrics.evaluate(gt, dets, list(classes))
    thresholds, lines = {}, []
    lines += [f"# Detector vs gold ({len(imgs)} images, {n_boxes} boxes), tag: {a.tag}", "",
              "| class | prompt | GT boxes | AP@0.3 | AP@0.5 | AP@0.5:0.95 | best thr | P | R | F1 | gold/model box area |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    sweeps = {}
    for cid, name in classes.items():
        v = res["per_class"][cid]
        sweep = metrics.pr_sweep(gt, dets, cid)
        sweeps[name] = sweep
        best = max(sweep, key=lambda r: r["f1"]) if v["n_gt"] else None
        if best:
            thresholds[name] = best["threshold"]
        f = lambda x: "n/a" if x != x else f"{x:.3f}"  # noqa: E731
        ratio = metrics.size_ratio(gt, dets, cid, thresholds.get(name, 0.3))
        lines.append(f"| {name} | {prompts[cid]} | {v['n_gt']} | {f(v['ap30'])} | {f(v['ap50'])} | {f(v['ap'])} | "
                     f"{best['threshold'] if best else '-'} | {f(best['precision']) if best else '-'} | "
                     f"{f(best['recall']) if best else '-'} | {f(best['f1']) if best else '-'} | {f(ratio)} |")
    lines += ["", f"**mAP@0.5 = {res['mAP50']:.3f}**, mAP@0.5:0.95 = {res['mAP']:.3f} (classes with at least one GT box)", "",
              "Best thr = score threshold with the highest F1 at IoU 0.5 (use it as the per-class cut-off in the app).",
              "AP@0.3 is more forgiving about box tightness. 'gold/model box area' ~ 1 means the same box style; "
              "> 1 means your hand-drawn gold boxes are looser than the model's boxes."]
    save(f"detector_{a.tag}.md", "\n".join(lines) + "\n")
    save(f"detector_{a.tag}.json", json.dumps({"prompts": prompts, "per_class": {classes[c]: v for c, v in res["per_class"].items()},
                                               "mAP50": res["mAP50"], "mAP": res["mAP"], "sweeps": sweeps}, indent=1))
    if a.tag == "default" and a.split == "gold":
        save("thresholds.json", json.dumps(thresholds, indent=1))

    # failure cases: gold boxes with no detection >= best threshold, and confident detections with no gold match
    rows = ["image,kind,class,x,y,w,h,score"]
    names = {i["id"]: i["original_name"] for i in imgs}
    for img, g in gt.items():
        for cid, name in classes.items():
            th = thresholds.get(name, 0.3)
            gb = [b for c, b in g if c == cid]
            db = [(b, s) for c, b, s in dets[img] if c == cid and s >= th]
            m = metrics.match(gb, db, 0.5)
            for (b, s), ok in zip(db, m):
                if not ok:
                    rows.append(f"{names[img]},false_positive,{name},{','.join(map(str, b))},{s}")
            hit = [False] * len(gb)
            for (b, s), ok in zip(db, m):
                if ok:
                    j = max(range(len(gb)), key=lambda k: -1 if hit[k] else metrics.box_iou(gb[k], b))
                    hit[j] = True
            for b, h in zip(gb, hit):
                if not h:
                    rows.append(f"{names[img]},missed,{name},{','.join(map(str, b))},")
    save(f"failure_cases_{a.tag}.csv", "\n".join(rows) + "\n")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 5))
        for name, sw in sweeps.items():
            if any(r["tp"] + r["fn"] for r in sw):
                ax.plot([r["recall"] for r in sw], [r["precision"] for r in sw], marker=".", label=name)
        ax.set_xlabel("recall (IoU 0.5)"); ax.set_ylabel("precision"); ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.02)
        ax.legend(fontsize=8); ax.grid(alpha=.3); ax.set_title("Pre-labeler precision-recall on gold set")
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(OUT_DIR / f"pr_curves_{a.tag}.png", dpi=150, bbox_inches="tight")
        print(f"wrote eval/out/pr_curves_{a.tag}.png")
    except ImportError:
        print("(matplotlib not installed: skipped the plot; pip install matplotlib)")


if __name__ == "__main__":
    main()
