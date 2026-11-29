#!/usr/bin/env python3
"""Draw gold boxes (green) and model predictions (red, with score) on gold images, to audit labels and
to pick failure cases for the report.

    backend/.venv/bin/python eval/show_failures.py --cls traffic_sign --n 6 [--min-score 0.3]
    (add --model rtdetr_r50_b2 to use a fine-tuned model, --project NAME to choose the project)
Writes eval/out/gallery/<class>_<image>.png : open them in Finder / Preview.
"""
import argparse
import json

from PIL import Image, ImageDraw

from common import DATA_DIR, OUT_DIR, class_rows, connect, images_with_split, model_dir_for, project_id  # noqa: E402

from app.detector import MIN_RAW_SCORE, DetectorService  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cls", required=True)
    ap.add_argument("--n", type=int, default=6, help="how many images (those with most boxes of this class)")
    ap.add_argument("--min-score", type=float, default=0.3)
    ap.add_argument("--project", default=None)
    ap.add_argument("--model", default="", help="fine-tuned model folder in data/models (default: zero-shot)")
    a = ap.parse_args()
    conn = connect()
    pid = project_id(conn, a.project)
    classes, prompts = class_rows(conn, pid)
    cid = next((k for k, v in classes.items() if v == a.cls), None)
    if cid is None:
        raise SystemExit(f"unknown class {a.cls}; known: {list(classes.values())}")
    imgs = [i for i in images_with_split(conn, pid) if i["split"] == "gold"]
    gt = {i["id"]: [json.loads(r["bbox"]) for r in conn.execute(
        "SELECT bbox FROM annotations WHERE image_id=? AND class_id=? AND status='accepted'", (i["id"], cid))] for i in imgs}
    imgs = sorted([i for i in imgs if gt[i["id"]]], key=lambda i: -len(gt[i["id"]]))[: a.n]
    svc = DetectorService()
    model_dir = model_dir_for(a.model)
    out = OUT_DIR / "gallery"
    out.mkdir(parents=True, exist_ok=True)
    for i in imgs:
        path = str(DATA_DIR / "images" / i["filename"])
        dets = svc.detect(i["id"], path, prompts, max(a.min_score, MIN_RAW_SCORE), max_det=300,
                          names=classes, model_dir=model_dir)["detections"]
        im = Image.open(path).convert("RGB")
        d = ImageDraw.Draw(im)
        w = max(2, im.width // 400)
        for x, y, bw, bh in gt[i["id"]]:
            d.rectangle([x, y, x + bw, y + bh], outline=(0, 200, 0), width=w)
        for det in dets:
            if det["class_id"] == cid:
                x, y, bw, bh = det["bbox"]
                d.rectangle([x, y, x + bw, y + bh], outline=(230, 30, 30), width=w)
                d.text((x, max(0, y - 12)), f"{det['score']:.2f}", fill=(255, 255, 0))
        name = f"{a.cls}_{i['original_name'].rsplit('.', 1)[0][:40]}.png"
        im.save(out / name)
        print(f"{name}: {len(gt[i['id']])} gold (green), {sum(1 for x in dets if x['class_id'] == cid)} predicted (red)")
    print(f"open eval/out/gallery/  (green = your gold label, red = model)")


if __name__ == "__main__":
    main()
