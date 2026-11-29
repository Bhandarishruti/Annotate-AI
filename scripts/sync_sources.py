#!/usr/bin/env python3
"""Keep data/SOURCES.csv in step with the images left in data/raw/.

Run after deleting unwanted images:

    python3 scripts/sync_sources.py

- drops rows whose image file no longer exists
- removes duplicate filenames (keeps the last row)
- shortens messy multi-line author fields
Writes data/SOURCES.csv in place (a backup is kept as data/SOURCES.backup.csv).
"""
import csv
import html
import re
import shutil
import sys
from pathlib import Path

def clean_author(raw: str) -> str:
    """Commons 'Artist' fields can contain whole paragraphs; keep just the name."""
    text = html.unescape(re.sub(r"<[^>]+>", "", raw or "")).strip()
    m = re.search(r"user (.+?)\. When", text)
    if m:
        return m.group(1).strip()
    text = text.split("(if there is an issue")[0]
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return "unknown"
    for ln in lines:
        if "User:" in ln:
            return ln.split("by")[-1].strip()[:100]
    return lines[0][:100]


RAW = Path("data/raw")
SRC = Path("data/SOURCES.csv")


def main():
    if not SRC.exists() or not RAW.exists():
        sys.exit("Run from the project root: data/raw and data/SOURCES.csv must exist.")
    on_disk = {p.name for p in RAW.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")}
    rows = list(csv.DictReader(SRC.open(newline="", encoding="utf-8")))
    shutil.copy(SRC, SRC.with_name("SOURCES.backup.csv"))

    kept = {}
    for r in rows:
        if r["filename"] in on_disk:
            r["author"] = clean_author(r["author"])
            kept[r["filename"]] = r  # last one wins (it is the file that is on disk)
    missing = sorted(on_disk - set(kept))

    with SRC.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["filename", "focus", "source_page", "author", "license"])
        w.writeheader()
        w.writerows(kept.values())

    print(f"{len(on_disk)} images on disk, {len(kept)} attribution rows written.")
    if missing:
        print(f"WARNING: {len(missing)} images have no attribution row (add them by hand):")
        for m in missing:
            print("  ", m)


if __name__ == "__main__":
    main()
