#!/usr/bin/env python3
"""How much time does the assistance save? Reads the app's own telemetry (events table).

    backend/.venv/bin/python eval/telemetry_report.py

Compares GOLD images (labeled fully by hand) with ASSISTED images (pre-label + SAM + corrections).
Because the two groups contain different pictures, the fair number is seconds PER BOX.
"""
import json
import statistics as st
from collections import defaultdict

import common  # noqa: E402
from common import connect, images_with_split, project_id, save  # noqa: E402


def med(x):
    return st.median(x) if x else float("nan")


def mean(x):
    return st.fmean(x) if x else float("nan")


def cutoff():
    """Optional data/telemetry_cutoff.txt (unix time): sessions after it are ignored, so later clean-up
    edits of the labels do not count as labeling time. Create it with:  date +%s > data/telemetry_cutoff.txt"""
    f = common.DATA_DIR / "telemetry_cutoff.txt"
    return float(f.read_text().strip()) if f.exists() else float("inf")


def build(conn, pid=None):
    imgs = {i["id"]: i for i in images_with_split(conn, pid)}
    sessions = defaultdict(list)
    for r in conn.execute("SELECT image_id, payload FROM events WHERE kind='image_session' AND image_id IS NOT NULL AND ts < ?",
                          (cutoff(),)):
        sessions[r["image_id"]].append(json.loads(r["payload"]))
    boxes = {r["image_id"]: r["n"] for r in conn.execute(
        "SELECT image_id, COUNT(*) n FROM annotations WHERE status='accepted' GROUP BY image_id")}
    srcs = defaultdict(lambda: defaultdict(int))
    for r in conn.execute("SELECT image_id, source, COUNT(*) n FROM annotations WHERE status='accepted' GROUP BY image_id, source"):
        srcs[r["image_id"]][r["source"]] = r["n"]

    rows = []
    for iid, ss in sessions.items():
        im = imgs.get(iid)
        if not im or im["split"] is None or not boxes.get(iid):
            continue
        sec = sum(s.get("seconds", 0) for s in ss)
        prop = sum(s.get("proposals_shown", 0) for s in ss)
        rows.append({
            "image": im["original_name"], "split": im["split"], "seconds": sec, "boxes": boxes[iid],
            "sec_per_box": sec / boxes[iid],
            "proposals": prop, "accepted": sum(s.get("proposals_accepted", 0) for s in ss),
            "rejected": sum(s.get("proposals_rejected", 0) for s in ss),
            "edited": sum(s.get("proposals_edited", 0) for s in ss),
            "sam_clicks": sum(s.get("sam_clicks", 0) for s in ss),
            "drawn": sum(s.get("boxes_drawn", 0) for s in ss),
            "src": dict(srcs[iid]),
        })
    return rows


def report(rows):
    g = [r for r in rows if r["split"] == "gold"]
    a = [r for r in rows if r["split"] == "assisted"]
    L = ["# Labeling effort: manual (gold) vs assisted", "",
         "| | manual (gold) | assisted |", "|---|---|---|",
         f"| images | {len(g)} | {len(a)} |",
         f"| boxes | {sum(r['boxes'] for r in g)} | {sum(r['boxes'] for r in a)} |",
         f"| median seconds per image | {med([r['seconds'] for r in g]):.0f} | {med([r['seconds'] for r in a]):.0f} |",
         f"| mean seconds per image | {mean([r['seconds'] for r in g]):.0f} | {mean([r['seconds'] for r in a]):.0f} |",
         f"| median seconds per box | {med([r['sec_per_box'] for r in g]):.1f} | {med([r['sec_per_box'] for r in a]):.1f} |"]
    tg, ta = sum(r["seconds"] for r in g), sum(r["seconds"] for r in a)
    bg, ba = sum(r["boxes"] for r in g), sum(r["boxes"] for r in a)
    if g and a and bg and ba and ta:
        spb_g, spb_a = tg / bg, ta / ba
        ratio = spb_g / spb_a
        verdict = (f"{ratio:.1f}x faster, {100 * (1 - spb_a / spb_g):.0f}% less time" if ratio >= 1
                   else f"{1 / ratio:.1f}x SLOWER than manual")
        L += ["", f"**Time per box (total time / total boxes): manual {spb_g:.1f} s, assisted {spb_a:.1f} s -> {verdict}.**"]
    P = sum(r["proposals"] for r in a)
    if P:
        acc, edi, rej = (sum(r[k] for r in a) for k in ("accepted", "edited", "rejected"))
        L += ["", "## Model proposals (assisted images)", "",
              f"- shown: {P}",
              f"- accepted as proposed: {acc} ({100 * acc / P:.0f}%)",
              f"- corrected, then accepted: {edi} ({100 * edi / P:.0f}%)",
              f"- rejected: {rej} ({100 * rej / P:.0f}%)",
              f"- boxes still drawn by hand on assisted images: {sum(r['drawn'] for r in a)}",
              f"- SAM clicks: {sum(r['sam_clicks'] for r in a)}"]
    src = defaultdict(int)
    for r in a:
        for k, v in r["src"].items():
            src[k] += v
    if src:
        L += ["", "## Where the final assisted boxes came from", "", "| source | boxes |", "|---|---|"]
        L += [f"| {k} | {v} |" for k, v in sorted(src.items(), key=lambda kv: -kv[1])]
    L += ["", "Caveat: gold and assisted images are different pictures (random stratified split), "
              "so compare time per box, not time per image. One annotator; timer counts active time only (20 s idle cut-off)."]
    return "\n".join(L) + "\n"


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default=None, help="project id or name")
    a = ap.parse_args()
    conn = connect()
    rows = build(conn, project_id(conn, a.project))
    if not rows:
        raise SystemExit("no usable sessions yet: label some gold and assisted images first")
    save("telemetry.md", report(rows))
    save("telemetry_per_image.csv", "image,split,seconds,boxes,sec_per_box,proposals,accepted,edited,rejected,sam_clicks,drawn\n" +
         "\n".join(f"{r['image']},{r['split']},{r['seconds']:.1f},{r['boxes']},{r['sec_per_box']:.2f},{r['proposals']},"
                   f"{r['accepted']},{r['edited']},{r['rejected']},{r['sam_clicks']},{r['drawn']}" for r in rows) + "\n")
    print(report(rows))


if __name__ == "__main__":
    main()
