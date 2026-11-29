"""Mask <-> polygon helpers (numpy + OpenCV only, no deep-learning imports)."""
from typing import Optional

import cv2
import numpy as np


def mask_to_polygon(
    mask: np.ndarray, epsilon_frac: float = 0.002, min_area: float = 16.0
) -> Optional[tuple[list[list[float]], list[float]]]:
    """Largest outer contour of a boolean mask -> (polygon [[x, y], ...], bbox [x, y, w, h]).

    The contour is simplified (Douglas-Peucker) so annotations stay small and easy to edit.
    Returns None if the mask is empty / too small.
    """
    m = (np.asarray(mask) > 0).astype(np.uint8)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    if cv2.contourArea(c) < min_area:
        return None
    eps = epsilon_frac * cv2.arcLength(c, True)
    approx = cv2.approxPolyDP(c, eps, True).reshape(-1, 2)
    if len(approx) < 3:
        approx = c.reshape(-1, 2)
    x, y, w, h = cv2.boundingRect(c)
    poly = [[float(px), float(py)] for px, py in approx]
    return poly, [float(x), float(y), float(w), float(h)]


def polygon_to_mask(polygon: list[list[float]], height: int, width: int) -> np.ndarray:
    """Rasterize a polygon to a boolean mask (used by the evaluation scripts)."""
    m = np.zeros((height, width), np.uint8)
    pts = np.round(np.asarray(polygon, dtype=np.float64)).astype(np.int32).reshape(-1, 1, 2)
    cv2.fillPoly(m, [pts], 1)
    return m.astype(bool)


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter / union) if union else 0.0


def box_iou(a, b) -> float:
    """IoU of two boxes in [x, y, w, h] format."""
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0.0, min(ax2, bx2) - max(a[0], b[0]))
    ih = max(0.0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return float(inter / union) if union > 0 else 0.0


def nms(boxes, scores, iou_thr: float = 0.5) -> list[int]:
    """Greedy non-maximum suppression. boxes: [[x, y, w, h], ...]. Returns kept indices (best first)."""
    order = sorted(range(len(boxes)), key=lambda i: -scores[i])
    keep: list[int] = []
    for i in order:
        if all(box_iou(boxes[i], boxes[j]) <= iou_thr for j in keep):
            keep.append(i)
    return keep
