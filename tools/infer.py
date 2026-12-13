"""Run an EvRT-DETR frame detector and the online tracker on one event stream."""
from __future__ import annotations

from bisect import bisect_left
import json
import math
from pathlib import Path
import sys
from typing import Callable, Iterator

import numpy as np

from ebr.deployment.tensorrt_runtime import preprocess_sparse
from ebr.tracking.online_tracker import OnlineAlerts, OnlineSmoother
from ebr.data.dataset import WINDOW_US
from ebr.evaluation.export_predictions import load_model
from tools.train_evrtdetr import postprocess


def windows(events: np.ndarray) -> Iterator[tuple[int, np.ndarray]]:
    """Match the Jetson replay clock, including empty windows between events."""
    if events.ndim != 2 or events.shape[1] < 4 or not len(events):
        raise ValueError('Expected nonempty event rows [x, y, polarity, time_us]')
    times = events[:, 3]
    if not np.isfinite(times).all() or (times[1:] < times[:-1]).any():
        raise ValueError('Event timestamps must be finite and sorted')
    half = WINDOW_US / 2
    first = math.ceil((float(times[0]) + half) / WINDOW_US) * WINDOW_US
    last = math.floor((float(times[-1]) - half) / WINDOW_US) * WINDOW_US
    if first > last:
        raise ValueError('Recording has no complete 33,333 µs window on the replay clock')
    left = bisect_left(times, first - half)
    for reference in range(first, last + 1, WINDOW_US):
        right = bisect_left(times, reference + half, left)
        # Promote integer timestamps before subtracting fractional window boundaries.
        sensor = np.asarray(events[left:right, :4], dtype=np.float64)
        x, y, polarity = sensor[:, :3].T
        if not ((x >= 0) & (x < 1280) & (y >= 0) & (y < 720)
                & ((polarity == 0) | (polarity == 1))).all():
            raise ValueError(f'Invalid sensor coordinates or polarity at {reference} µs')
        yield reference, preprocess_sparse(sensor, reference - half)
        left = right


def predict_stream(events: np.ndarray, detect: Callable, tau: float) -> Iterator[dict]:
    smoother = OnlineSmoother(vectorized=True)
    tracker = OnlineAlerts(tau)
    for reference, tensor in windows(events):
        detections = detect(tensor)
        alerts = tracker.step(smoother.step(detections, reference))
        yield dict(reference_us=reference, detections=detections, alerts=alerts)


def infer(source: Path, output: Path, upstream: Path, checkpoint: Path,
          info: dict, epoch: int, tau: float) -> None:
    import torch

    events = np.load(source, mmap_mode='r', allow_pickle=False)
    sys.path.insert(0, str(upstream))
    config = info['config'] if info.get('format') == 'paper-v1' else None
    model, cfg, _ = load_model('evrt_frame', checkpoint, epoch, upstream,
                               expected_seed=info['seed'], paper_config=config)

    def detect(tensor: np.ndarray) -> list:
        outputs, _ = model(torch.from_numpy(tensor).cuda())
        return postprocess(model, outputs, cfg)

    output.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad(), output.open('x') as out:
        for record in predict_stream(events, detect, tau):
            out.write(json.dumps(record, allow_nan=False) + '\n')
    print(output)
