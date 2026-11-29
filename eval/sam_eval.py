#!/usr/bin/env python3
"""How good is SAM as an interactive segmenter in our app? Evaluated on a COCO val2017 subset.

    python3 eval/fetch_coco_subset.py            # once
    backend/.venv/bin/python eval/sam_eval.py

Simulated user (same prompts the app sends):
  * box prompt:   the instance's ground-truth box -> mask IoU
  * click prompts: click 1 = point deepest inside the object; every next click goes to the middle of the
    largest error region (green if the model missed part of the object, red if it leaked outside).
    NoC@85 / NoC@90 = number of clicks to reach 85 % / 90 % mask IoU (capped at --max-clicks, standard metric).
"""
import argparse
import json
import statistics as st
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from common import save  # noqa: E402

from app.geometry import mask_iou, polygon_to_mask  # noqa: E402


def gt_mask(item):
    m = np.zeros((item["height"], item["width"]), bool)
    for poly in item["segmentation"]:
        pts = [[poly[i], poly[i + 1]] for i in range(0, len(poly) - 1, 2)]
        if len(pts) >= 3:
            m |= polygon_to_mask(pts, item["height"], item["width"]).astype(bool)
    return m


def deepest_point(region: np.ndarray):
    """(x, y) of the pixel farthest from the region's border."""
    d = cv2.distanceTransform(np.pad(region.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    y, x = np.unravel_index(int(np.argmax(d)), d.shape)
    return [float(x), float(y)]


def simulate_clicks(decode, gt: np.ndarray, max_clicks=10):
    """decode(points, labels) -> bool mask. Returns IoU after each click."""
    pts, labels, ious = [deepest_point(gt)], [1], []
    for _ in range(max_clicks):
        pred = decode(pts, labels).astype(bool)
        ious.append(mask_iou(pred, gt))
        fn, fp = gt & ~pred, pred & ~gt
        if fn.sum() == 0 and fp.sum() == 0:
            break
        if fn.sum() >= fp.sum():
            pts.append(deepest_point(fn)); labels.append(1)
        else:
            pts.append(deepest_point(fp)); labels.append(0)
    return ious


def noc(ious, thr, max_clicks):
    for k, v in enumerate(ious, 1):
        if v >= thr:
            return k
    return max_clicks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default="eval/coco_subset")
    ap.add_argument("--max-clicks", type=int, default=10)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    sub = Path(a.subset)
    items = json.loads((sub / "subset.json").read_text())["items"]
    if a.limit:
        items = items[: a.limit]

    from app.sam import HFSamBackend
    be = HFSamBackend()
    rows = []
    for n, it in enumerate(items, 1):
        print(f"\r  {n}/{len(items)}", end="", flush=True)
        g = gt_mask(it)
        if g.sum() < 100:
            continue
        state = be.embed(Image.open(sub / "images" / it["image"]).convert("RGB"))
        x, y, w, h = it["bbox"]
        box_mask, _ = be.decode(state, [], [], [x, y, x + w, y + h])
        ious = simulate_clicks(lambda p, l: be.decode(state, p, l)[0], g, a.max_clicks)
        ious += [ious[-1]] * (a.max_clicks - len(ious))
        rows.append({"category": it["category"], "box_iou": mask_iou(np.asarray(box_mask).astype(bool), g),
                     "iou1": ious[0], "iou3": ious[min(2, len(ious) - 1)], "iou5": ious[min(4, len(ious) - 1)],
                     "noc85": noc(ious, .85, a.max_clicks), "noc90": noc(ious, .90, a.max_clicks)})
    print()
    f = lambda k, rs: st.fmean([r[k] for r in rs])  # noqa: E731
    L = [f"# SAM on COCO val2017 subset ({len(rows)} instances, model: sam-vit-base)", "",
         "| prompt | mean mask IoU |", "|---|---|",
         f"| box (ground-truth box) | {f('box_iou', rows):.3f} |",
         f"| 1 click | {f('iou1', rows):.3f} |", f"| 3 clicks | {f('iou3', rows):.3f} |", f"| 5 clicks | {f('iou5', rows):.3f} |",
         "", f"**NoC@85 = {f('noc85', rows):.2f}**, **NoC@90 = {f('noc90', rows):.2f}** clicks (cap {a.max_clicks}; lower is better)", "",
         "| category | n | box IoU | 1-click IoU | NoC@85 |", "|---|---|---|---|---|"]
    for c in sorted({r["category"] for r in rows}):
        rs = [r for r in rows if r["category"] == c]
        L.append(f"| {c} | {len(rs)} | {f('box_iou', rs):.3f} | {f('iou1', rs):.3f} | {f('noc85', rs):.2f} |")
    save("sam.md", "\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
