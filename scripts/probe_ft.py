#!/usr/bin/env python3
"""Print the top scores per class of a fine-tuned RT-DETR model for ONE image (diagnostic).

    backend/.venv/bin/python scripts/probe_ft.py data/images/<file> --model data/models/rtdetr_r50_b1
"""
import argparse

import torch
from PIL import Image
from transformers import RTDetrForObjectDetection, RTDetrImageProcessor

ap = argparse.ArgumentParser()
ap.add_argument("image")
ap.add_argument("--model", default="data/models/rtdetr_r50_b1")
ap.add_argument("--top", type=int, default=10)
a = ap.parse_args()

device = "mps" if torch.backends.mps.is_available() else "cpu"
proc = RTDetrImageProcessor.from_pretrained(a.model)
model = RTDetrForObjectDetection.from_pretrained(a.model).to(device).eval()
im = Image.open(a.image).convert("RGB")
with torch.no_grad():
    out = model(**proc(images=im, return_tensors="pt").to(device))
res = proc.post_process_object_detection(out, threshold=0.01, target_sizes=[(im.height, im.width)])[0]
names = model.config.id2label
for k in sorted(names):
    sc = sorted((float(s) for s, l in zip(res["scores"], res["labels"]) if int(l) == k), reverse=True)[: a.top]
    print(f"{names[k]:14s}", " ".join(f"{s:.2f}" for s in sc) or "-")
