"""Compute per-class 101-point average precision with annotation ignore regions."""
from __future__ import annotations

from bisect import bisect_left
from typing import Sequence


def overlap(a: Sequence[float], b: Sequence[float], detection_area: bool = False) -> float:
    """Return IoU, or the fraction of detection a covered by region b."""
    width = max(0., min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0., min(a[3], b[3]) - max(a[1], b[1]))
    intersection = width * height
    area = max(0., a[2] - a[0]) * max(0., a[3] - a[1])
    if not detection_area:
        area_b = max(0., b[2] - b[0]) * max(0., b[3] - b[1])
        area = area + area_b - intersection
    return intersection / max(area, 1e-12)


def _average_precision(decisions: list[tuple[float, int]], total: int) -> float | None:
    """Sample the precision envelope at recall 0, 0.01, ..., 1."""
    if not total:
        return None
    true_positives = 0
    recalls, precisions = [], []
    for rank, (_, hit) in enumerate(decisions, 1):
        true_positives += hit
        recalls.append(true_positives / total)
        precisions.append(true_positives / rank)
    for i in range(len(precisions) - 2, -1, -1):
        precisions[i] = max(precisions[i], precisions[i + 1])
    precisions.append(0.)  # Recall levels above the last hit contribute zero.
    return sum(precisions[bisect_left(recalls, r / 100)] for r in range(101)) / 101


def evaluate(records: Sequence[dict]) -> dict:
    """Match predictions (xyxy, score, class) to ground truth (xyxy, class)."""
    result = {}
    for category, name in enumerate(('bird', 'insect')):
        prepared = []
        total = 0
        for record in records:
            gt = [g[:4] for g in record['gt'] if int(g[4]) == category]
            # Both classes share the 100-detection limit per frame.
            ranked = sorted(record['pred'], key=lambda p: -p[4])[:100]
            predictions = [p for p in ranked if int(p[5]) == category]
            total += len(gt)
            frame = []
            for p in predictions:
                ious = [overlap(p, g) for g in gt]
                ignored = any(overlap(p, region, detection_area=True) >= .5 for region in record['ignore'])
                frame.append((p[4], ious, ignored))
            prepared.append(frame)

        aps = []
        for step in range(10):
            threshold = .5 + .05 * step
            decisions = []
            for frame in prepared:
                used = set()
                for score, ious, ignored in frame:
                    candidates = [(iou, j) for j, iou in enumerate(ious)
                                  if j not in used and iou >= threshold]
                    if candidates:
                        _, j = max(candidates)
                        used.add(j)
                        decisions.append((score, 1))
                    elif not ignored:
                        decisions.append((score, 0))
            decisions.sort(key=lambda item: -item[0])
            aps.append(_average_precision(decisions, total))
            if step == 0:
                selected = [hit for score, hit in decisions if score >= .25]
                recall25 = sum(selected) / total if total else None
                precision25 = sum(selected) / len(selected) if selected else 0.
        result[name] = dict(
            gt_boxes=total, AP50=aps[0], AP50_95=sum(aps) / len(aps) if total else None,
            recall_at_score025_iou050=recall25, precision_at_score025_iou050=precision25,
        )
    result['frames'] = len(records)
    result['protocol'] = '101-point IoU .50:.95; maxDets100/image; ignore unmatched IoA>=.5; no area filter'
    return result
