#!/usr/bin/env python3
"""Write README.md and SOURCES.csv for an exported dataset folder, crediting ONLY the exported images.

    python3 scripts/dataset_readme.py --project Animals --export export/Animals_coco

The export names every image by an internal hash (images/<hash>.jpg). This script maps each exported image back to
its original file name in the project, finds the author and licence in the SOURCES.csv files written by
scripts/fetch_domain.py (data/domains/*/SOURCES.csv), and writes them next to the export.
"""
import argparse
import csv
import json
import sqlite3
from collections import Counter
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--export", required=True, help="folder with images/ and annotations.json (unzipped COCO export)")
    ap.add_argument("--db", default="data/annotate.db")
    ap.add_argument("--sources", default="data/domains", help="folder with */SOURCES.csv")
    a = ap.parse_args()
    out = Path(a.export)
    coco = json.loads((out / "annotations.json").read_text())

    src = {}
    for f in Path(a.sources).glob("*/SOURCES.csv"):
        for r in csv.DictReader(f.open()):
            src[Path(r["filename"]).stem] = r

    con = sqlite3.connect(a.db)
    rows = con.execute(
        "SELECT i.filename, i.original_name, i.holdout FROM images i JOIN projects p ON p.id=i.project_id WHERE p.name=?",
        (a.project,),
    ).fetchall()
    by_file = {r[0]: r for r in rows}

    credited, missing = [], []
    for im in coco["images"]:
        fname = Path(im["file_name"]).name
        row = by_file.get(fname)
        orig = row[1] if row else ""
        s = src.get(Path(orig).stem)
        (credited if s else missing).append((fname, orig, s))
    with (out / "SOURCES.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "original_name", "source_page", "author", "license"])
        for fname, orig, s in credited:
            w.writerow([f"images/{fname}", orig, s["source_page"], s["author"], s["license"]])
    cats = {c["id"]: c["name"] for c in coco["categories"]}
    n = Counter(cats[x["category_id"]] for x in coco["annotations"])
    test = sum(1 for im in coco["images"] if by_file.get(Path(im["file_name"]).name, (0, 0, 0))[2])
    lic = Counter(s["license"] for _, _, s in credited)

    readme = f"""# {a.project} (COCO dataset)

Annotated with annotate-ai (AI-assisted image annotation, own project for the course).

- Images: {len(coco['images'])} ({test} of them are hand-labeled test images; the others were labeled with AI proposals that a human reviewed)
- Annotations: {len(coco['annotations'])} boxes (COCO bbox [x, y, w, h] in pixels, polygons where SAM was used)
- Categories: {', '.join(f'{cats[k]} ({n[cats[k]]})' for k in sorted(cats))}
- Files: `images/`, `annotations.json`, `SOURCES.csv`

## Image sources and licenses

All images come from Wikimedia Commons with a free license ({', '.join(f'{k}: {v}' for k, v in lic.most_common())}).
Author, source page and license of every image are in `SOURCES.csv`. When you reuse the images, follow those licenses
(attribution is required for CC BY and CC BY-SA; CC BY-SA also needs the same license for derivatives).
The annotations (boxes and masks) were made by the author of annotate-ai.
"""
    if missing:
        readme += f"\n{len(missing)} images have no source entry (see the list printed by the script); remove or credit them before publishing.\n"
        print("NO SOURCE FOR:", [m[1] or m[0] for m in missing])
    (out / "README.md").write_text(readme)
    print(f"{len(credited)} images credited, {len(missing)} without source. Wrote {out/'README.md'} and {out/'SOURCES.csv'}")


if __name__ == "__main__":
    main()
