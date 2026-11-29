#!/usr/bin/env python3
"""Rebuild data/upload_batch_2 from triage.csv (COPIES files from data/raw; nothing is moved or deleted).

Takes every image that triage selected, that is not in the app yet, and that is not one of the junk images you
deleted. Run it from the project folder:   python3 scripts/restore_batch2.py
"""
import csv
import shutil
import sqlite3
from pathlib import Path

db = sqlite3.connect("data/annotate.db")
in_app = {r[0] for r in db.execute("SELECT original_name FROM images")}

# parts of file names of the junk images you deleted (old photos, postcards, museum shots, ...)
junk = ["spindler", "annotate-ai", "lombardsbr", "ispo", "wilsdruffer",
        "verkehrsmuseum", "643bd2", "32347a", "460543", "wagenhalle-trier",
        "leuchtreklame", "mehrfamilienhaus", "f28dc4", "altona-cropped",
        "aprilia", "kurf_rstendamm_007631b", "31a60a", "0813fd", "1da578",
        "cyclist_sidewalk", "emden", "freiburg-_fu", "plittersdorf"]

where = {p.name: p for p in Path("data/raw").rglob("*") if p.is_file()}
out = Path("data/upload_batch_2")
out.mkdir(exist_ok=True)

copied = skipped = missing = 0
for row in csv.DictReader(open("data/triage.csv")):
    if row["selected"] != "True":
        continue
    name = row["file"]
    if name in in_app:
        continue
    if any(j in name.lower() for j in junk):
        skipped += 1
        continue
    if name in where:
        shutil.copy2(where[name], out / name)
        copied += 1
    else:
        missing += 1
print(f"copied to data/upload_batch_2: {copied}   skipped as junk: {skipped}   not found in raw: {missing}")
