"""Fine-tune a detector on ONE PROJECT's own labels (any label set, any image domain).

RT-DETR (Zhao et al. 2023; COCO-pretrained, Hugging Face transformers) gets a new classification head with one
class per label of the project; everything else starts from the pretrained weights. Only human-accepted boxes
are used. Images marked as test (hold-out) are never used. 10% of the remaining images are kept for
validation: after every epoch the validation loss is computed and the weights of the best epoch are saved.

    python -m app.train --project 1                    (from the backend folder; DATA_DIR selects the data)
    python -m app.train --project 1 --activate         (also make it the project's pre-labeling model)

Output: data/models/<name>/ (model + train_info.json). Used by the app via the project's `model_dir`.
"""
import argparse
import json
import random
import sqlite3
import sys
import time

from . import db


def load_samples(conn, project_id: int):
    """-> ([(image path, width, height, [(label name, [x, y, w, h])])], [label names]); no hold-out images."""
    names = [r["name"] for r in conn.execute("SELECT name FROM classes WHERE project_id=? ORDER BY id", (project_id,))]
    cls = {r["id"]: r["name"] for r in conn.execute("SELECT id, name FROM classes WHERE project_id=?", (project_id,))}
    out = []
    for im in conn.execute(
        "SELECT id, filename, width, height FROM images WHERE project_id=? AND holdout=0 ORDER BY id", (project_id,)
    ):
        boxes = [
            (cls[r["class_id"]], json.loads(r["bbox"]))
            for r in conn.execute(
                "SELECT class_id, bbox FROM annotations WHERE image_id=? AND status='accepted'", (im["id"],)
            )
            if r["class_id"] in cls
        ]
        if boxes:
            out.append((str(db.IMAGE_DIR / im["filename"]), im["width"], im["height"], boxes))
    return out, names


def hflip(boxes, width):
    """Mirror [x, y, w, h] boxes horizontally."""
    return [(c, [width - x - w, y, w, h]) for c, (x, y, w, h) in boxes]


def clip_box(b, W, H):
    x, y, w, h = b
    x1, y1, x2, y2 = max(0.0, x), max(0.0, y), min(float(W), x + w), min(float(H), y + h)
    return [x1, y1, x2 - x1, y2 - y1]


def coco_target(image_id, boxes, label2id, W, H):
    anns = []
    for c, b in boxes:
        b = clip_box(b, W, H)
        if b[2] >= 2 and b[3] >= 2:
            anns.append({"bbox": b, "category_id": label2id[c], "area": b[2] * b[3], "iscrowd": 0})
    return {"image_id": image_id, "annotations": anns}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default=None, help="project id or name")
    ap.add_argument("--base", default="auto", help="RT-DETR checkpoint (auto: r50 on a GPU, r18 on a CPU)")
    ap.add_argument("--n-train", type=int, default=0, help="use only N training images (0 = all), e.g. for a learning curve")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--size", type=int, default=640)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="")
    ap.add_argument("--name", default="", help="output folder name under data/models")
    ap.add_argument("--val-frac", type=float, default=0.1, help="share of the images held out for validation (0 = none)")
    ap.add_argument("--activate", action="store_true", help="set the result as the project's pre-labeling model")
    a = ap.parse_args(argv)

    import numpy as np
    import torch
    from PIL import Image, ImageEnhance
    from transformers import RTDetrForObjectDetection, RTDetrImageProcessor

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    conn = db.connect()
    pid = db.find_project(conn, a.project)
    samples, classes = load_samples(conn, pid)
    if not classes:
        sys.exit("this project has no labels")
    if len(samples) < 6:
        sys.exit(f"need at least 6 labeled images (with accepted boxes), found {len(samples)}")
    random.Random(a.seed).shuffle(samples)
    val_frac = a.val_frac if len(samples) >= 20 else 0.0  # too few images: no validation split
    n_val = int(round(len(samples) * val_frac))
    val_samples, samples = samples[:n_val], samples[n_val:]
    if a.n_train:
        samples = samples[: a.n_train]
    id2label = {i: n for i, n in enumerate(classes)}
    label2id = {n: i for i, n in id2label.items()}
    print(f"{len(samples)} training images, {sum(len(s[3]) for s in samples)} boxes, "
          f"{len(val_samples)} validation images, classes: {classes}", flush=True)

    device = a.device or ("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    base = a.base if a.base != "auto" else ("PekingU/rtdetr_r18vd" if device == "cpu" else "PekingU/rtdetr_r50vd")
    print(f"device {device}, base {base}", flush=True)
    processor = RTDetrImageProcessor.from_pretrained(base, size={"height": a.size, "width": a.size})
    model = RTDetrForObjectDetection.from_pretrained(
        base, id2label=id2label, label2id=label2id, ignore_mismatched_sizes=True).to(device)

    backbone = [p for n, p in model.named_parameters() if "backbone" in n and p.requires_grad]
    rest = [p for n, p in model.named_parameters() if "backbone" not in n and p.requires_grad]
    opt = torch.optim.AdamW([{"params": backbone, "lr": a.lr * 0.1}, {"params": rest, "lr": a.lr}], weight_decay=1e-4)
    steps = a.epochs * ((len(samples) + a.batch - 1) // a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[a.lr * 0.1, a.lr], total_steps=max(steps, 1), pct_start=0.1)

    def make_batch(items, augment=True):
        imgs, tgts = [], []
        for k, (path, W, H, boxes) in enumerate(items):
            im = Image.open(path).convert("RGB")
            if augment:
                if random.random() < 0.5:  # augmentation: mirror + light colour jitter
                    im = im.transpose(Image.FLIP_LEFT_RIGHT)
                    boxes = hflip(boxes, W)
                im = ImageEnhance.Brightness(im).enhance(random.uniform(0.8, 1.2))
                im = ImageEnhance.Contrast(im).enhance(random.uniform(0.8, 1.2))
            imgs.append(im)
            tgts.append(coco_target(k, boxes, label2id, W, H))
        enc = processor(images=imgs, annotations=tgts, return_tensors="pt")
        return enc["pixel_values"].to(device), [{k: v.to(device) for k, v in t.items()} for t in enc["labels"]]

    def val_loss():
        """Mean loss on the validation images: no augmentation, no gradient."""
        model.eval()
        tot, n = 0.0, 0
        saved = random.getstate()
        with torch.no_grad():
            for i in range(0, len(val_samples), a.batch):
                chunk = val_samples[i:i + a.batch]
                pv, labels = make_batch(chunk, augment=False)
                tot += float(model(pixel_values=pv, labels=labels).loss) * len(chunk)
                n += len(chunk)
        random.setstate(saved)
        model.train()
        return tot / max(1, n)

    best = {"loss": float("inf"), "epoch": 0, "state": None}
    t0 = time.time()
    model.train()
    for ep in range(1, a.epochs + 1):
        random.shuffle(samples)
        total = 0.0
        for i in range(0, len(samples), a.batch):
            pv, labels = make_batch(samples[i:i + a.batch])
            loss = model(pixel_values=pv, labels=labels).loss
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
            opt.step()
            sched.step()
            total += float(loss.detach())
        vl = None
        if val_samples:
            vl = val_loss()
            if vl < best["loss"]:  # keep the weights of the epoch with the lowest validation loss
                best.update(loss=vl, epoch=ep, state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        if ep == 1 or ep % 5 == 0 or ep == a.epochs:
            msg = f"epoch {ep:3d}/{a.epochs}  train loss {total / max(1, len(samples) / a.batch):.3f}"
            if vl is not None:
                msg += f"  val loss {vl:.3f}  (best {best['loss']:.3f} @ epoch {best['epoch']})"
            print(msg + f"  {time.time() - t0:.0f}s", flush=True)

    if best["state"] is not None:
        model.load_state_dict(best["state"])
        print(f"using the epoch with the lowest validation loss: epoch {best['epoch']} ({best['loss']:.3f})", flush=True)

    name = a.name or f"project{pid}_{time.strftime('%Y%m%d_%H%M%S')}"
    out = db.MODEL_DIR / name
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    processor.save_pretrained(out)
    (out / "train_info.json").write_text(json.dumps({
        "project_id": pid, "classes": classes, "base": base, "n_train": len(samples), "n_val": len(val_samples),
        "epochs": a.epochs, "best_epoch": best["epoch"] or a.epochs,
        "best_val_loss": None if best["state"] is None else round(best["loss"], 4),
        "batch": a.batch, "lr": a.lr, "size": a.size, "seed": a.seed, "seconds": round(time.time() - t0)}, indent=1))
    if a.activate:
        with conn:
            conn.execute("UPDATE projects SET model_dir=? WHERE id=?", (f"models/{name}", pid))
    print(f"saved {out}", flush=True)


if __name__ == "__main__":
    main()
