#!/usr/bin/env python3
"""Download a small, reproducible COCO val2017 subset (images + instance masks) for the SAM evaluation.

    python3 eval/fetch_coco_subset.py --n 150 --seed 42
Downloads the official annotation zip once (~240 MB), keeps only the chosen instances (eval/coco_subset/subset.json)
and downloads just the needed images (CC BY 2.0 Flickr images, COCO terms: https://cocodataset.org/#termsofuse).
Classes used (match our street scenes): person, bicycle, car, motorcycle, bus, traffic light, stop sign.
"""
import argparse
import io
import json
import random
import urllib.request
import zipfile
from pathlib import Path

ANN_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
IMG_URL = "http://images.cocodataset.org/val2017/{}"
CATS = {1: "person", 2: "bicycle", 3: "car", 4: "motorcycle", 6: "bus", 10: "traffic light", 13: "stop sign"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=150, help="number of instances")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-area", type=float, default=32 * 32 * 2, help="skip tiny objects (pixels)")
    ap.add_argument("--out", default="eval/coco_subset")
    a = ap.parse_args()
    out = Path(a.out)
    (out / "images").mkdir(parents=True, exist_ok=True)

    cache = out / "instances_val2017.json"
    if not cache.exists():
        print("downloading annotations (one-time, ~240 MB) ...")
        z = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(ANN_URL).read()))
        cache.write_bytes(z.read("annotations/instances_val2017.json"))
    coco = json.loads(cache.read_text())
    files = {i["id"]: i for i in coco["images"]}

    cand = [x for x in coco["annotations"]
            if x["category_id"] in CATS and not x["iscrowd"] and x["area"] >= a.min_area and isinstance(x["segmentation"], list)]
    rnd = random.Random(a.seed)
    rnd.shuffle(cand)
    by_cat = {}
    for x in cand:
        by_cat.setdefault(x["category_id"], []).append(x)
    seen, chosen = set(), []
    while len(chosen) < a.n and any(by_cat.values()):  # round-robin over categories -> balanced subset
        for cat in list(by_cat):
            while by_cat[cat]:
                x = by_cat[cat].pop()
                if x["image_id"] not in seen:  # at most one instance per image
                    seen.add(x["image_id"])
                    chosen.append(x)
                    break
            if len(chosen) >= a.n:
                break

    items = []
    for k, x in enumerate(chosen, 1):
        im = files[x["image_id"]]
        dst = out / "images" / im["file_name"]
        if not dst.exists():
            dst.write_bytes(urllib.request.urlopen(IMG_URL.format(im["file_name"])).read())
        items.append({"image": im["file_name"], "width": im["width"], "height": im["height"],
                      "category": CATS[x["category_id"]], "bbox": x["bbox"], "segmentation": x["segmentation"]})
        print(f"\r  images {k}/{len(chosen)}", end="", flush=True)
    (out / "subset.json").write_text(json.dumps({"seed": a.seed, "items": items}))
    print(f"\nwrote {out / 'subset.json'} with {len(items)} instances")


if __name__ == "__main__":
    main()
