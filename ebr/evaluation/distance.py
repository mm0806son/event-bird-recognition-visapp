"""Transfer track IDs from the original recording to smaller scene scales.

Match annotations in half-resolution coordinates before adding the fixed
box margin. Each annotation can match at most one scaled box."""
from __future__ import annotations

import re
from typing import Sequence

ALPHA_PX = 8.0  # Annotation margin in sensor pixels
RECORD_WH = (640.0, 360.0)
RECORD_TO_FULL = 2.0
NAME = re.compile(r'(?:validation|test)_(k(\d\.\d\d)(_g3)?)_predictions\.json\.gz')
HALF_CENTRE = (320.0, 180.0)
TOLERANCE = 1e-3  # px; float32 GT storage, far below box separations


def map_box(box: Sequence[float], scale: float) -> list[float]:
    cx, cy = HALF_CENTRE
    return [scale * box[0] + (1 - scale) * cx, scale * box[1] + (1 - scale) * cy,
            scale * box[2] + (1 - scale) * cx, scale * box[3] + (1 - scale) * cy]


def transfer(k1: Sequence[dict], scaled: Sequence[dict], scale: float) -> list[dict]:
    """Assign each scaled annotation the identity of its matched original box."""
    if len(k1) != len(scaled):
        raise ValueError('Frame count differs between k=1 and shrunk records')
    out = []
    for a, b in zip(k1, scaled):
        if (a['sequence'], a['meta']['frame_index']) != (b['sequence'], b['meta']['frame_index']):
            raise ValueError('Frame order differs between k=1 and shrunk records')
        if len(a['gt']) != len(b['gt']):
            raise ValueError(f"GT count differs: {a['sequence']} {a['meta']['frame_index']}")
        used: set[int] = set()
        gt = []
        for g in b['gt']:
            match = None
            for j, source in enumerate(a['gt']):
                if j in used or int(source[4]) != int(g[4]):
                    continue
                if max(abs(u - v) for u, v in zip(map_box(source[:4], scale), g[:4])) <= TOLERANCE:
                    match = j
                    break
            if match is None:
                raise ValueError(f"No k=1 GT for shrunk box: {b['sequence']} {b['meta']['frame_index']}")
            used.add(match)
            gt.append(list(g[:5]) + [a['gt'][match][5]])
        out.append(dict(b, gt=gt))
    return out


def margin_box(box: Sequence[float], scale: float, alpha_px: float = ALPHA_PX) -> list[float]:
    """Widen a k-scaled record box (half resolution) so it keeps the absolute margin."""
    grow = (1.0 - scale) * alpha_px / RECORD_TO_FULL / 2.0
    x1, y1, x2, y2 = box[:4]
    out = [max(0.0, x1 - grow), max(0.0, y1 - grow), min(RECORD_WH[0], x2 + grow), min(RECORD_WH[1], y2 + grow)]
    return out + list(box[4:])


def margin_records(records: list[dict], scale: float, alpha_px: float = ALPHA_PX) -> list[dict]:
    if not 0.0 < scale <= 1.0:
        raise ValueError(f'Scale must be in (0, 1]: {scale}')
    if scale == 1.0:
        return records
    return [dict(r, gt=[margin_box(g, scale, alpha_px) for g in r['gt']]) for r in records]
