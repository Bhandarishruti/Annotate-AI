"""Text-prompt object detection (open-vocabulary) with OWLv2.

OWLv2 (Minderer et al., 2023) is a pretrained vision-language detector from Hugging Face. You give it
text queries ("an electric scooter", "a tram") and it returns boxes + scores, so it can pre-label even
classes that standard detectors (COCO) do not know. It runs locally; no external API is called.

Raw detections are cached per (image, queries), so changing the score threshold in the UI is instant.
"""
import os
import re
import threading
import time
from collections import OrderedDict
from typing import Optional

import numpy as np
from PIL import Image

from . import geometry
from .sam import SamUnavailable, pick_device

DEFAULT_MODEL = os.environ.get("DETECTOR_MODEL", "google/owlv2-base-patch16-ensemble")
MIN_RAW_SCORE = 0.05  # anything below this is never useful and not cached

def prompt_for(label) -> str:
    """Text prompt for a label. `label` is a class row/dict (its own prompt if set, else its name in plain
    words) or just a name string. Nothing here depends on a particular label set."""
    prompt, name = "", label
    if hasattr(label, "keys"):
        prompt = (label["prompt"] if "prompt" in label.keys() and label["prompt"] else "").strip()
        name = label["name"]
    return prompt or re.sub(r"[_\-]+", " ", str(name)).strip()


class HFOwlBackend:
    def __init__(self, model_name: str = DEFAULT_MODEL, device: Optional[str] = None):
        try:
            import torch
            from transformers import Owlv2ForObjectDetection, Owlv2Processor
        except ImportError as e:
            raise SamUnavailable(f"PyTorch/transformers not installed: {e}") from e
        self.torch = torch
        self.model_name = model_name
        self.device = os.environ.get("DETECTOR_DEVICE") or device or pick_device(torch)
        self.processor = Owlv2Processor.from_pretrained(model_name)
        self.model = Owlv2ForObjectDetection.from_pretrained(model_name).to(self.device).eval()

    def detect(self, image: Image.Image, queries: list[str], names=None) -> dict:
        """Return raw per-patch detections: boxes [x, y, w, h] in pixels, scores, query index."""
        torch = self.torch
        W, H = image.size
        inputs = self.processor(text=[queries], images=image, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.model(**inputs)
        probs = out.logits[0].sigmoid().cpu().numpy()  # (patches, queries)
        boxes = out.pred_boxes[0].cpu().numpy()  # (patches, 4) cx, cy, w, h relative to the PADDED SQUARE image
        scores = probs.max(1)
        labels = probs.argmax(1)
        keep = scores >= MIN_RAW_SCORE
        boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
        S = float(max(W, H))  # OWLv2 pads the image to a square, so scale by the longest side
        cx, cy, bw, bh = (boxes * S).T
        x1 = np.clip(cx - bw / 2, 0, W)
        y1 = np.clip(cy - bh / 2, 0, H)
        x2 = np.clip(cx + bw / 2, 0, W)
        y2 = np.clip(cy + bh / 2, 0, H)
        xywh = np.stack([x1, y1, x2 - x1, y2 - y1], axis=1)
        return {"boxes": xywh, "scores": scores, "labels": labels}

    def info(self) -> dict:
        return {"model": self.model_name, "device": self.device}


class HFRtDetrBackend:
    """A closed-set RT-DETR detector fine-tuned on a project's own labels (scripts/finetune_detector.py).
    Same interface as the OWL backend. The model's class names are the project's label names, so `names`
    (label name per query) maps each model class to a query index. Classes the model was not trained on
    are simply not proposed."""

    def __init__(self, model_dir: str, device: Optional[str] = None):
        try:
            import torch
            from transformers import RTDetrForObjectDetection, RTDetrImageProcessor
        except ImportError as e:
            raise SamUnavailable(f"PyTorch/transformers not installed: {e}") from e
        self.torch = torch
        self.model_dir = model_dir
        self.device = os.environ.get("DETECTOR_DEVICE") or device or pick_device(torch)
        self.processor = RTDetrImageProcessor.from_pretrained(model_dir)
        self.model = RTDetrForObjectDetection.from_pretrained(model_dir).to(self.device).eval()
        self.names = {int(k): v for k, v in self.model.config.id2label.items()}

    def detect(self, image: Image.Image, queries: list[str], names=None) -> dict:
        torch = self.torch
        W, H = image.size
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.model(**inputs)
        res = self.processor.post_process_object_detection(out, threshold=MIN_RAW_SCORE, target_sizes=[(H, W)])[0]
        qi_of = {}  # model class index -> index of its prompt in `queries`
        by_name = {n: qi for qi, n in enumerate(names)} if names else {}
        for k, name in self.names.items():
            if name in by_name:
                qi_of[k] = by_name[name]
            elif not names and prompt_for(name) in queries:  # legacy call without names
                qi_of[k] = queries.index(prompt_for(name))
        boxes, scores, labels = [], [], []
        for b, sc, lb in zip(res["boxes"].cpu().numpy(), res["scores"].cpu().numpy(), res["labels"].cpu().numpy()):
            if int(lb) in qi_of:
                x1, y1, x2, y2 = np.clip(b, 0, [W, H, W, H])
                boxes.append([x1, y1, x2 - x1, y2 - y1])
                scores.append(float(sc))
                labels.append(qi_of[int(lb)])
        return {"boxes": np.array(boxes, dtype=float).reshape(-1, 4), "scores": np.array(scores), "labels": np.array(labels, dtype=int)}

    def info(self) -> dict:
        return {"model": f"rtdetr:{self.model_dir}", "device": self.device}


class DetectorService:
    """Runs the pre-labeling detector. Default: zero-shot OWLv2 (any label, from its text prompt). A project can
    select a fine-tuned RT-DETR (`model_dir`) trained on its own labels. Backends are loaded lazily and cached."""

    def __init__(self, backend=None, cache_size: int = 64):
        self._backend = backend  # default backend (None = decide from the environment on first use)
        self._extra: dict = {}  # model_dir -> backend
        self._cache: "OrderedDict[tuple, dict]" = OrderedDict()
        self._cache_size = cache_size
        self._lock = threading.Lock()
        self._error: Optional[str] = None

    def status(self) -> dict:
        from .sam import SamService

        info = self._backend.info() if self._backend is not None and hasattr(self._backend, "info") else {}
        return {
            "available": self._backend is not None or SamService.deps_installed(),
            "loaded": self._backend is not None,
            "model": info.get("model", DEFAULT_MODEL),
            "device": info.get("device"),
            "error": self._error,
        }

    def _get_backend(self, model_dir: Optional[str] = None):
        try:
            if model_dir:
                if model_dir not in self._extra:
                    self._extra[model_dir] = HFRtDetrBackend(model_dir)
                return self._extra[model_dir]
            if self._backend is None:
                if os.environ.get("DETECTOR_BACKEND") == "rtdetr":  # developer override (evaluation scripts)
                    self._backend = HFRtDetrBackend(os.environ["DETECTOR_MODEL_DIR"])
                else:
                    self._backend = HFOwlBackend()
            return self._backend
        except SamUnavailable as e:
            self._error = str(e)
            raise

    def detect(
        self,
        image_id: int,
        path: str,
        prompts: dict,
        threshold: float = 0.3,
        nms_iou: float = 0.5,
        cross_iou: float = 0.6,
        max_det: int = 100,
        min_size: float = 4.0,
        offsets: Optional[dict] = None,
        model_dir: Optional[str] = None,
        names: Optional[dict] = None,
    ) -> dict:
        """prompts: {class_id: text prompt}; names: {class_id: label name} (used by fine-tuned models);
        model_dir: fine-tuned model of the project, None = default backend. Returns {'detections': [{class_id, bbox, score}], 'ms', 'cached'}."""
        ids = list(prompts.keys())
        queries = [prompts[i] for i in ids]
        key = (image_id, tuple(queries), model_dir)
        t = time.perf_counter()
        with self._lock:
            cached = key in self._cache
            if cached:
                self._cache.move_to_end(key)
                raw = self._cache[key]
            else:
                raw = self._get_backend(model_dir).detect(
                    Image.open(path).convert("RGB"), queries, [(names or {}).get(i, "") for i in ids] if names else None)
                self._cache[key] = raw
                while len(self._cache) > self._cache_size:
                    self._cache.popitem(last=False)
        dets = []
        for qi, class_id in enumerate(ids):
            thr = max(MIN_RAW_SCORE, threshold + (offsets or {}).get(class_id, 0.0))
            sel = np.where((raw["labels"] == qi) & (raw["scores"] >= thr))[0]
            if not len(sel):
                continue
            boxes = [list(map(float, raw["boxes"][i])) for i in sel]
            scores = [float(raw["scores"][i]) for i in sel]
            for k in geometry.nms(boxes, scores, nms_iou):
                if boxes[k][2] >= min_size and boxes[k][3] >= min_size:
                    dets.append({"class_id": class_id, "bbox": [round(v, 1) for v in boxes[k]], "score": round(scores[k], 4)})
        dets.sort(key=lambda d: -d["score"])
        # cross-class suppression: the same spot must not carry two classes (keep the higher score)
        kept: list = []
        for d in dets:
            if any(k["class_id"] != d["class_id"] and geometry.box_iou(k["bbox"], d["bbox"]) > cross_iou for k in kept):
                continue
            kept.append(d)
        dets = kept
        return {"detections": dets[:max_det], "ms": round((time.perf_counter() - t) * 1000, 1), "cached": cached}
