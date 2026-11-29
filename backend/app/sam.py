"""Click-to-segment service built on Segment Anything (SAM, Kirillov et al. 2023).

The model weights are downloaded from Hugging Face on first use and run locally
(PyTorch: Apple MPS, CUDA or CPU). No external API is called.

Design:
  * The expensive part (image encoder) runs ONCE per image and is cached (LRU).
  * Every click only runs the tiny prompt decoder -> interactive latency.
  * The mask is converted to a simplified polygon + bounding box for the annotation.
"""
import importlib.util
import os
import threading
import time
from collections import OrderedDict
from typing import Optional

import numpy as np
from PIL import Image

from . import geometry

DEFAULT_MODEL = os.environ.get("SAM_MODEL", "facebook/sam-vit-base")


class SamUnavailable(RuntimeError):
    pass


def pick_device(torch) -> str:
    forced = os.environ.get("SAM_DEVICE")
    if forced:
        return forced
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


class HFSamBackend:
    """Thin wrapper around transformers.SamModel (original SAM, ViT-B by default)."""

    def __init__(self, model_name: str = DEFAULT_MODEL, device: Optional[str] = None):
        try:
            import torch
            from transformers import SamModel, SamProcessor
        except ImportError as e:  # torch / transformers not installed (e.g. light Docker image)
            raise SamUnavailable(f"PyTorch/transformers not installed: {e}") from e
        self.torch = torch
        self.model_name = model_name
        self.device = device or pick_device(torch)
        self.processor = SamProcessor.from_pretrained(model_name)
        self.model = SamModel.from_pretrained(model_name).to(self.device).eval()

    # -- image encoder (slow, once per image) --
    def embed(self, image: Image.Image) -> dict:
        torch = self.torch
        inputs = self.processor(image, return_tensors="pt")
        with torch.no_grad():
            emb = self.model.get_image_embeddings(inputs["pixel_values"].to(self.device))
        return {
            "emb": emb,
            "original_sizes": inputs["original_sizes"],  # (1, 2) -> h, w
            "reshaped_input_sizes": inputs["reshaped_input_sizes"],  # (1, 2) -> h', w'
        }

    # -- prompt decoder (fast, per click) --
    def decode(self, state: dict, points: list, labels: list, box: Optional[list] = None):
        torch = self.torch
        oh, ow = [int(v) for v in state["original_sizes"][0]]
        rh, rw = [int(v) for v in state["reshaped_input_sizes"][0]]
        sx, sy = rw / ow, rh / oh  # SAM resizes the longest side to 1024
        kwargs = {}
        if points:
            pts = torch.tensor([[[[x * sx, y * sy] for x, y in points]]], dtype=torch.float32, device=self.device)
            lab = torch.tensor([[labels]], dtype=torch.long, device=self.device)
            kwargs.update(input_points=pts, input_labels=lab)
        if box:
            x1, y1, x2, y2 = box
            kwargs["input_boxes"] = torch.tensor(
                [[[x1 * sx, y1 * sy, x2 * sx, y2 * sy]]], dtype=torch.float32, device=self.device
            )
        multimask = len(points) <= 1 and not box  # a single click is ambiguous -> 3 candidates
        with torch.no_grad():
            out = self.model(image_embeddings=state["emb"], multimask_output=multimask, **kwargs)
        masks = self.processor.image_processor.post_process_masks(
            out.pred_masks.cpu(), state["original_sizes"].cpu(), state["reshaped_input_sizes"].cpu()
        )[0][0]  # (n_masks, H, W) bool
        scores = out.iou_scores.cpu().reshape(-1)
        best = int(scores.argmax())
        return masks[best].numpy().astype(bool), float(scores[best])

    def info(self) -> dict:
        return {"model": self.model_name, "device": self.device}


class SamService:
    def __init__(self, backend=None, cache_size: int = 8):
        self._backend = backend
        self._cache: "OrderedDict[int, dict]" = OrderedDict()
        self._cache_size = cache_size
        self._lock = threading.Lock()
        self._error: Optional[str] = None

    # -- availability --
    @staticmethod
    def deps_installed() -> bool:
        return all(importlib.util.find_spec(m) is not None for m in ("torch", "transformers"))

    def status(self) -> dict:
        info = self._backend.info() if self._backend is not None and hasattr(self._backend, "info") else {}
        return {
            "available": self._backend is not None or self.deps_installed(),
            "loaded": self._backend is not None,
            "model": info.get("model", DEFAULT_MODEL),
            "device": info.get("device"),
            "error": self._error,
        }

    def _get_backend(self):
        if self._backend is None:
            try:
                self._backend = HFSamBackend()
            except SamUnavailable as e:
                self._error = str(e)
                raise
        return self._backend

    # -- API --
    def _state(self, image_id: int, path: str):
        """Return (embedding state, cached?, embed_ms)."""
        if image_id in self._cache:
            self._cache.move_to_end(image_id)
            return self._cache[image_id], True, 0.0
        t = time.perf_counter()
        state = self._get_backend().embed(Image.open(path).convert("RGB"))
        self._cache[image_id] = state
        while len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return state, False, (time.perf_counter() - t) * 1000

    def embed(self, image_id: int, path: str) -> dict:
        with self._lock:
            _, cached, ms = self._state(image_id, path)
        return {"cached": cached, "embed_ms": round(ms, 1)}

    def predict(self, image_id: int, path: str, points: list, labels: list, box: Optional[list] = None) -> dict:
        if len(points) != len(labels):
            raise ValueError("points and labels must have the same length")
        if not points and not box:
            raise ValueError("need at least one point or a box")
        with self._lock:
            state, cached, embed_ms = self._state(image_id, path)
            t = time.perf_counter()
            mask, score = self._get_backend().decode(state, points, labels, box)
            decode_ms = (time.perf_counter() - t) * 1000
        res = geometry.mask_to_polygon(mask)
        if res is None:
            return {"polygon": None, "bbox": None, "score": score, "cached": cached,
                    "embed_ms": round(embed_ms, 1), "decode_ms": round(decode_ms, 1)}
        polygon, bbox = res
        return {"polygon": polygon, "bbox": bbox, "score": round(score, 4), "cached": cached,
                "embed_ms": round(embed_ms, 1), "decode_ms": round(decode_ms, 1)}
