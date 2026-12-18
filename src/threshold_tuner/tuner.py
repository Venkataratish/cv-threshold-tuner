"""Small helpers for picking a confidence threshold.

I kept this plain on purpose. A detection is just a label, a confidence
score between 0 and 1, and a box. Ground truth is a label and a box.
"""

from dataclasses import dataclass


@dataclass
class Box:
    x1: float
    y1: float
    x2: float
    y2: float

    def area(self):
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)


@dataclass
class Detection:
    label: str
    confidence: float
    box: Box


@dataclass
class Truth:
    label: str
    box: Box


def iou(a, b):
    """Overlap between two boxes, 0 means no overlap, 1 means same box."""
    left = max(a.x1, b.x1)
    top = max(a.y1, b.y1)
    right = min(a.x2, b.x2)
    bottom = min(a.y2, b.y2)
    if right <= left or bottom <= top:
        return 0.0
    overlap = (right - left) * (bottom - top)
    union = a.area() + b.area() - overlap
    return overlap / union if union else 0.0


def keep_at(detections, threshold):
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between 0 and 1")
    return [d for d in detections if d.confidence >= threshold]


def score_at(detections, truths, threshold, min_iou=0.5):
    """Precision, recall and F1 at one threshold.

    Matching is greedy, highest confidence first. Each true box can be
    matched once, so a second box on the same object counts as wrong.
    That duplicate case is the one that surprised me while building this.
    """
    kept = sorted(keep_at(detections, threshold),
                  key=lambda d: d.confidence, reverse=True)
    matched = set()
    true_pos = 0
    for det in kept:
        best, best_iou = None, min_iou
        for i, truth in enumerate(truths):
            if i in matched or truth.label != det.label:
                continue
            overlap = iou(det.box, truth.box)
            if overlap >= best_iou:
                best, best_iou = i, overlap
        if best is not None:
            matched.add(best)
            true_pos += 1
    false_pos = len(kept) - true_pos
    false_neg = len(truths) - true_pos
    precision = true_pos / len(kept) if kept else 0.0
    recall = true_pos / len(truths) if truths else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if precision + recall else 0.0)
    return {
        "threshold": round(threshold, 2),
        "kept": len(kept),
        "true_pos": true_pos,
        "false_pos": false_pos,
        "false_neg": false_neg,
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "f1": round(f1, 3),
    }


def sweep(detections, truths, step=0.05):
    rows = []
    value = 0.0
    while value <= 1.0001:
        rows.append(score_at(detections, truths, round(value, 2)))
        value += step
    return rows


def best_threshold(detections, truths, step=0.05):
    rows = sweep(detections, truths, step)
    # ties go to the higher threshold, fewer boxes to check by hand
    return max(rows, key=lambda r: (r["f1"], r["threshold"]))
