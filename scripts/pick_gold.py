#!/usr/bin/env python3
"""Randomly split the images into a GOLD set (labeled fully by hand) and an ASSISTED set.

The gold set is the answer key: the models are scored against it and your manual labeling time is the
baseline. The rest is labeled with AI assistance. The split is stratified by image type (the `focus`
column of data/SOURCES.csv, e.g. tram / e_scooter / scene) and uses a fixed seed, so it is reproducible.

    python3 scripts/pick_gold.py              # 40 gold images, seed 42
    python3 scripts/pick_gold.py --n 36 --seed 7

Writes data/gold_split.json; the app then shows a G / A tag next to every image.
"""
import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40, help="number of gold images")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--sources", default="data/SOURCES.csv")
    ap.add_argument("--out", default="data/gold_split.json")
    args = ap.parse_args()

    on_disk = {p.name for p in Path(args.raw).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")}
    groups = defaultdict(list)
    for r in csv.DictReader(open(args.sources, newline="", encoding="utf-8")):
        if r["filename"] in on_disk:
            groups[r["focus"]].append(r["filename"])
    total = sum(len(v) for v in groups.values())
    if args.n >= total:
        raise SystemExit(f"--n ({args.n}) must be smaller than the number of images ({total})")

    rng = random.Random(args.seed)
    # proportional allocation per group (largest remainder), at least 1 per group
    quota = {g: max(1, round(args.n * len(v) / total)) for g, v in groups.items()}
    while sum(quota.values()) > args.n:
        quota[max(quota, key=lambda g: quota[g])] -= 1
    while sum(quota.values()) < args.n:
        quota[max(groups, key=lambda g: len(groups[g]) - quota[g])] += 1

    gold = []
    for g, files in sorted(groups.items()):
        gold += rng.sample(sorted(files), min(quota[g], len(files)))
    gold_set = set(gold)
    assisted = sorted(f for v in groups.values() for f in v if f not in gold_set)

    Path(args.out).write_text(json.dumps({"seed": args.seed, "gold": sorted(gold), "assisted": assisted}, indent=1))
    print(f"gold: {len(gold)}  assisted: {len(assisted)}  (seed {args.seed}) -> {args.out}")
    for g in sorted(groups):
        n_gold = sum(1 for f in gold if f in groups[g])
        print(f"  {g:14s} {n_gold:2d} gold / {len(groups[g]) - n_gold:2d} assisted")


if __name__ == "__main__":
    main()
