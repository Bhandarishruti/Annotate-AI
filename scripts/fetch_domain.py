#!/usr/bin/env python3
"""Download freely licensed photos of ANY subject from Wikimedia Commons into a folder of your choice, to make a
small evaluation project in the app (CC BY, CC BY-SA, CC0, public domain only). Run on your own machine.

    python3 scripts/fetch_domain.py --out data/domains/animals --query "dog park" --query "cat on sofa" --query "bird feeder" --per-query 10
    python3 scripts/fetch_domain.py --out data/domains/kitchen --query "fruit bowl" --query "kitchen table cup bottle" --per-query 10

Images go to --out, the attribution (source page, author, license) to <out>/SOURCES.csv. It reuses the search and
User-Agent of scripts/fetch_commons.py (so your contact e-mail there is used).
"""
import argparse
import csv
import hashlib
import re
import time
import urllib.request
from pathlib import Path

import fetch_commons as fc  # same folder


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--query", action="append", required=True, help="search text (repeat for several)")
    ap.add_argument("--per-query", type=int, default=10)
    ap.add_argument("--max-total", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    src = out / "SOURCES.csv"
    seen = {r["source_page"] for r in csv.DictReader(src.open())} if src.exists() else set()
    new = not src.exists()
    f = src.open("a", newline="")
    w = csv.writer(f)
    if new:
        w.writerow(["filename", "query", "source_page", "author", "license"])
    total = 0
    for q in a.query:
        hits = [h for h in fc.search(q, a.per_query) if h["page"] not in seen]
        print(f"'{q}': {len(hits)} usable new files")
        for h in hits:
            if a.max_total and total >= a.max_total:
                break
            seen.add(h["page"])
            stem = re.sub(r"[^A-Za-z0-9._-]+", "_", h["title"].removeprefix("File:").rsplit(".", 1)[0])[:60]
            name = f"{stem}_{hashlib.sha1(h['page'].encode()).hexdigest()[:6]}.jpg"
            if (out / name).exists():
                continue
            req = urllib.request.Request(h["url"], headers={"User-Agent": fc.UA})
            with urllib.request.urlopen(req, timeout=60) as r:
                (out / name).write_bytes(r.read())
            w.writerow([name, q, h["page"], h["author"], h["license"]])
            f.flush()
            total += 1
            time.sleep(1.0)  # be polite to Wikimedia
    f.close()
    print(f"\nDone: {total} images saved to {out}. Upload them into a NEW project in the app.")


if __name__ == "__main__":
    main()
