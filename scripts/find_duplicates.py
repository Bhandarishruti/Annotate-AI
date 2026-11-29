#!/usr/bin/env python3
"""Find (and optionally remove) duplicate annotations: two accepted boxes of the SAME label on the SAME image that
cover the same object (IoU above a threshold). By default it only reports. Back up the database first and stop the
backend before using --apply.

    python3 scripts/find_duplicates.py --project Animals
    python3 scripts/find_duplicates.py --project Animals --apply

Of two duplicates the one with the higher priority is kept: drawn by hand, then corrected AI box, then SAM outline,
then plain AI box; on a tie the older one.
"""
import argparse
import json
import sqlite3
from collections import defaultdict

PRIORITY = {"manual": 0, "model_edited": 1, "sam": 2, "model": 3}


def iou(a, b):
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0.0, min(ax2, bx2) - max(a[0], b[0]))
    ih = max(0.0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--db", default="data/annotate.db")
    ap.add_argument("--iou", type=float, default=0.7)
    ap.add_argument("--apply", action="store_true", help="delete the lower-priority duplicates")
    a = ap.parse_args()
    con = sqlite3.connect(a.db)
    rows = con.execute(
        """SELECT an.id, an.image_id, an.class_id, an.bbox, an.source, i.original_name, i.holdout
           FROM annotations an JOIN images i ON i.id=an.image_id JOIN projects p ON p.id=i.project_id
           WHERE p.name=? AND an.status='accepted' ORDER BY an.id""",
        (a.project,),
    ).fetchall()
    groups = defaultdict(list)
    for r in rows:
        groups[(r[1], r[2])].append((r[0], json.loads(r[3]), r[4], r[5], r[6]))
    drop, per_image = set(), defaultdict(int)
    for items in groups.values():
        items.sort(key=lambda t: (PRIORITY.get(t[2], 9), t[0]))  # best first
        kept = []
        for t in items:
            if any(iou(t[1], k[1]) >= a.iou for k in kept):
                drop.add(t[0])
                per_image[(t[3], t[4])] += 1
            else:
                kept.append(t)
    print(f"{len(rows)} accepted boxes in '{a.project}', {len(drop)} duplicates (IoU >= {a.iou})")
    for (name, hold), n in sorted(per_image.items(), key=lambda kv: -kv[1])[:15]:
        print(f"  {n:4d}  {'TEST ' if hold else 'train'}  {name}")
    if a.apply and drop:
        con.executemany("DELETE FROM annotations WHERE id=?", [(i,) for i in drop])
        con.commit()
        print(f"deleted {len(drop)} duplicate annotations")
    elif drop:
        print("nothing deleted (add --apply to remove them)")


if __name__ == "__main__":
    main()
