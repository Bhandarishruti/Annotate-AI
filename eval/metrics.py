"""Object-detection metrics (COCO style, boxes in [x, y, w, h]). Pure Python/NumPy, unit tested."""
import numpy as np

from app.geometry import box_iou

IOU_RANGE = [round(0.5 + 0.05 * i, 2) for i in range(10)]


def match(gts: list, dets: list, iou_thr: float) -> list[bool]:
    """gts: [box]; dets: [(box, score)]. Greedy matching by descending score. Returns tp flag per det (input order)."""
    order = sorted(range(len(dets)), key=lambda i: -dets[i][1])
    used = [False] * len(gts)
    tp = [False] * len(dets)
    for i in order:
        best, best_j = iou_thr, -1
        for j, g in enumerate(gts):
            if used[j]:
                continue
            v = box_iou(dets[i][0], g)
            if v >= best:
                best, best_j = v, j
        if best_j >= 0:
            used[best_j] = True
            tp[i] = True
    return tp


def _collect(gt_by_img, det_by_img, cls, iou_thr):
    """-> (scores, tp flags, n_gt) over all images for one class."""
    scores, flags, n_gt = [], [], 0
    for img in set(gt_by_img) | set(det_by_img):
        g = [b for c, b in gt_by_img.get(img, []) if c == cls]
        d = [(b, s) for c, b, s in det_by_img.get(img, []) if c == cls]
        n_gt += len(g)
        tp = match(g, d, iou_thr)
        scores += [s for _, s in d]
        flags += tp
    return np.array(scores), np.array(flags, dtype=bool), n_gt


def average_precision(scores, tp, n_gt) -> float:
    """101-point interpolated AP (as in COCO)."""
    if n_gt == 0:
        return float("nan")
    if len(scores) == 0:
        return 0.0
    o = np.argsort(-scores, kind="stable")
    tp = tp[o]
    ctp = np.cumsum(tp)
    cfp = np.cumsum(~tp)
    rec = ctp / n_gt
    prec = ctp / np.maximum(ctp + cfp, 1e-12)
    for i in range(len(prec) - 2, -1, -1):  # monotone envelope
        prec[i] = max(prec[i], prec[i + 1])
    ap = 0.0
    for r in np.linspace(0, 1, 101):
        k = np.searchsorted(rec, r, side="left")
        ap += prec[k] if k < len(prec) else 0.0
    return float(ap / 101)


def evaluate(gt_by_img: dict, det_by_img: dict, class_ids: list) -> dict:
    """gt_by_img: {img: [(cls, box)]}; det_by_img: {img: [(cls, box, score)]}.
    Returns {cls: {'n_gt', 'ap50', 'ap'}} plus 'mAP50' and 'mAP' (mean over classes that have ground truth)."""
    per = {}
    for c in class_ids:
        aps = []
        n_gt = 0
        for t in IOU_RANGE:
            s, f, n_gt = _collect(gt_by_img, det_by_img, c, t)
            aps.append(average_precision(s, f, n_gt))
        s30, f30, _ = _collect(gt_by_img, det_by_img, c, 0.3)
        per[c] = {"n_gt": n_gt, "ap50": aps[0], "ap": float(np.mean(aps)) if n_gt else float("nan"),
                  "ap30": average_precision(s30, f30, n_gt)}
    valid = [v for v in per.values() if v["n_gt"] > 0]
    return {"per_class": per,
            "mAP50": float(np.mean([v["ap50"] for v in valid])) if valid else float("nan"),
            "mAP": float(np.mean([v["ap"] for v in valid])) if valid else float("nan")}


def pr_sweep(gt_by_img, det_by_img, cls, iou_thr=0.5, thresholds=None):
    """Precision / recall / F1 for each score threshold (one class)."""
    thresholds = thresholds if thresholds is not None else [round(0.05 + 0.025 * i, 3) for i in range(38)]
    rows = []
    for th in thresholds:
        tp = fp = n_gt = 0
        for img in set(gt_by_img) | set(det_by_img):
            g = [b for c, b in gt_by_img.get(img, []) if c == cls]
            d = [(b, s) for c, b, s in det_by_img.get(img, []) if c == cls and s >= th]
            n_gt += len(g)
            m = match(g, d, iou_thr)
            tp += sum(m)
            fp += len(m) - sum(m)
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / n_gt if n_gt else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        rows.append({"threshold": th, "precision": p, "recall": r, "f1": f1, "tp": tp, "fp": fp, "fn": n_gt - tp})
    return rows


def size_ratio(gt_by_img, det_by_img, cls, min_score=0.3, min_iou=0.2):
    """Median (gold box area / model box area) over gold boxes that have a same-class detection with IoU >= min_iou.
    ~1.0 = same box style; > 1 = the gold boxes are looser than the model's."""
    ratios = []
    for img, g in gt_by_img.items():
        d = [b for c, b, s in det_by_img.get(img, []) if c == cls and s >= min_score]
        for c, gb in g:
            if c != cls:
                continue
            best = max(d, key=lambda b: box_iou(gb, b), default=None)
            if best is not None and box_iou(gb, best) >= min_iou and best[2] * best[3] > 0:
                ratios.append(gb[2] * gb[3] / (best[2] * best[3]))
    return float(np.median(ratios)) if ratios else float("nan")
