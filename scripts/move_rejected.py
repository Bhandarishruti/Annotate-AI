#!/usr/bin/env python3
"""Move the images listed in scripts/rejected_files.txt out of data/raw/ (reversible).

They go to data/raw_rejected/ -- nothing is deleted. Then run sync_sources.py.

    python3 scripts/move_rejected.py
"""
import shutil
from pathlib import Path

RAW, OUT = Path("data/raw"), Path("data/raw_rejected")
names = [n.strip() for n in Path("scripts/rejected_files.txt").read_text().splitlines() if n.strip()]
OUT.mkdir(parents=True, exist_ok=True)
moved = missing = 0
for n in names:
    src = RAW / n
    if src.exists():
        shutil.move(str(src), OUT / n)
        moved += 1
    else:
        missing += 1
print(f"moved {moved} files to {OUT} ({missing} already gone). {sum(1 for f in RAW.iterdir() if f.suffix.lower() in ('.jpg', '.jpeg', '.png'))} images left in {RAW}.")
