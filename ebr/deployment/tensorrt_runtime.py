"""TensorRT detector, event representation and Jetson board telemetry."""
from __future__ import annotations

import ctypes as ct
import ctypes.util
import json
from pathlib import Path
import re
import subprocess
import threading
import time
from typing import Any

import numpy as np

from ebr.data.dataset import WINDOW_US


def summarize(values: list[float]) -> dict[str, float]:
    a = np.asarray(values, dtype=float)
    if not len(a) or not np.isfinite(a).all():
        raise ValueError('Expected nonempty finite measurements')
    return dict(mean=float(a.mean()), p50=float(np.percentile(a, 50)),
                p95=float(np.percentile(a, 95)), p99=float(np.percentile(a, 99)),
                min=float(a.min()), max=float(a.max()))


def _event_bins(events: np.ndarray, begin_us: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map sensor events to half-resolution pixels and five time bins per polarity."""
    x = np.floor(events[:, 0] / 2).astype(np.int64)
    y = np.floor(events[:, 1] / 2).astype(np.int64)
    channels = events[:, 2].astype(np.int64) * 5
    channels += np.floor((events[:, 3] - begin_us) * 5 / WINDOW_US).astype(np.int64)
    return channels, y, x


def preprocess(events: np.ndarray, begin_us: float) -> np.ndarray:
    """Dense reference representation for comparison with sparse preprocessing."""
    channels, y, x = _event_bins(events, begin_us)
    counts = np.zeros((1, 10, 384, 640), dtype=np.uint32)
    np.add.at(counts[0], (channels, y, x), 1)
    return np.log1p(counts.astype(np.float32))


def preprocess_sparse(events: np.ndarray, begin_us: float) -> np.ndarray:
    """Compute log-counts only at occupied bins of the dense input tensor."""
    channels, y, x = _event_bins(events, begin_us)
    linear = (channels * 384 + y) * 640 + x
    occupied, counts = np.unique(linear, return_counts=True)
    result = np.zeros((1, 10, 384, 640), dtype=np.float32)
    result.reshape(-1)[occupied] = np.log1p(counts.astype(np.float32))
    return result


def postprocess(logits: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Clip the 300 highest-scoring queries and retain up to 100 detections."""
    scores = 1 / (1 + np.exp(-np.clip(logits.reshape(-1), -80, 80)))
    indices = np.argsort(-scores, kind='stable')[:300]
    labels = indices % 2
    b = boxes.reshape(-1, 4)[indices // 2]
    xyxy = np.concatenate((b[:, :2] - b[:, 2:] / 2,
                           b[:, :2] + b[:, 2:] / 2), axis=1)
    xyxy *= np.array([640, 384, 640, 384], dtype=np.float32)
    xyxy[:, 0::2] = np.clip(xyxy[:, 0::2], 0, 640)
    xyxy[:, 1::2] = np.clip(xyxy[:, 1::2], 0, 360)
    keep = ((scores[indices] >= .001) & (xyxy[:, 2] > xyxy[:, 0]) &
            (xyxy[:, 3] > xyxy[:, 1]))
    return np.column_stack((xyxy[keep], scores[indices][keep], labels[keep]))[:100]


def compare_predictions(pred: np.ndarray, ref: np.ndarray, threshold: float = .25) -> dict:
    """Match predictions independently of query order."""
    pred, ref = pred[pred[:, 4] >= threshold], ref[ref[:, 4] >= threshold]
    pairs = []
    for i, a in enumerate(pred):
        for j, b in enumerate(ref):
            if a[5] != b[5]:
                continue
            intersection = np.maximum(0, np.minimum(a[2:4], b[2:4]) -
                                      np.maximum(a[:2], b[:2])).prod()
            union = (a[2:4]-a[:2]).prod() + (b[2:4]-b[:2]).prod() - intersection
            iou = float(intersection / union) if union else 0.
            if iou >= .5:
                pairs.append((iou, i, j))
    used_pred, used_ref, matches = set(), set(), []
    for iou, i, j in sorted(pairs, reverse=True):
        if i in used_pred or j in used_ref:
            continue
        used_pred.add(i)
        used_ref.add(j)
        matches.append(dict(iou=iou, score_abs=float(abs(pred[i, 4]-ref[j, 4])),
                            box_max_abs_px=float(np.max(np.abs(pred[i, :4]-ref[j, :4])))))
    return dict(threshold=threshold, reference_count=len(ref), prediction_count=len(pred),
                matched=len(matches), matches=matches)


class Cuda:
    """CUDA runtime bindings for TensorRT buffers and streams."""

    def __init__(self) -> None:
        self.lib = ct.CDLL(ctypes.util.find_library('cudart') or
                          '/usr/local/cuda/lib64/libcudart.so')
        signatures = {
            'cudaMalloc': [ct.POINTER(ct.c_void_p), ct.c_size_t],
            'cudaFree': [ct.c_void_p],
            'cudaMemcpy': [ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.c_int],
            'cudaStreamCreate': [ct.POINTER(ct.c_void_p)],
            'cudaStreamSynchronize': [ct.c_void_p],
            'cudaStreamDestroy': [ct.c_void_p],
            'cudaEventCreate': [ct.POINTER(ct.c_void_p)],
            'cudaEventRecord': [ct.c_void_p, ct.c_void_p],
            'cudaEventElapsedTime': [ct.POINTER(ct.c_float), ct.c_void_p, ct.c_void_p],
            'cudaEventDestroy': [ct.c_void_p],
        }
        for name, args in signatures.items():
            func = getattr(self.lib, name)
            func.argtypes, func.restype = args, ct.c_int

    def call(self, name: str, *args: Any) -> None:
        code = getattr(self.lib, name)(*args)
        if code:
            raise RuntimeError(f'{name} returned CUDA error {code}')

    def handle(self, name: str) -> ct.c_void_p:
        pointer = ct.c_void_p()
        self.call(name, ct.byref(pointer))
        return pointer


class Runner:
    def __init__(self, path: Path) -> None:
        import tensorrt as trt
        self.trt = trt
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(path.read_bytes())
        if self.engine is None:
            raise RuntimeError('Engine deserialization failed')
        self.context = self.engine.create_execution_context()
        self.cuda = Cuda()
        self.stream = self.cuda.handle('cudaStreamCreate')
        self.start = self.cuda.handle('cudaEventCreate')
        self.end = self.cuda.handle('cudaEventCreate')
        self.buffers: dict[str, tuple[np.ndarray, ct.c_void_p]] = {}
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            shape = tuple(self.engine.get_tensor_shape(name))
            if any(d < 1 for d in shape):
                raise ValueError(f'Expected static shape: {name}: {shape}')
            host = np.empty(shape, dtype=trt.nptype(self.engine.get_tensor_dtype(name)))
            device = ct.c_void_p()
            self.cuda.call('cudaMalloc', ct.byref(device), host.nbytes)
            if not self.context.set_tensor_address(name, device.value):
                raise RuntimeError(f'Failed to bind {name}')
            self.buffers[name] = host, device
        if set(self.buffers) != {'events', 'logits', 'boxes'}:
            raise ValueError(f'Unexpected engine IO: {list(self.buffers)}')

    def infer(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        host, device = self.buffers['events']
        if x.shape != host.shape or x.dtype != host.dtype or not x.flags.c_contiguous:
            raise ValueError('Input shape, dtype or contiguity mismatch')
        self.cuda.call('cudaMemcpy', device, ct.c_void_p(x.ctypes.data), x.nbytes, 1)
        self.cuda.call('cudaEventRecord', self.start, self.stream)
        if not self.context.execute_async_v3(self.stream.value):
            raise RuntimeError('TensorRT execution failed')
        self.cuda.call('cudaEventRecord', self.end, self.stream)
        self.cuda.call('cudaStreamSynchronize', self.stream)
        elapsed = ct.c_float()
        self.cuda.call('cudaEventElapsedTime', ct.byref(elapsed), self.start, self.end)
        for name in ('logits', 'boxes'):
            host, device = self.buffers[name]
            self.cuda.call('cudaMemcpy', ct.c_void_p(host.ctypes.data), device, host.nbytes, 2)
        return self.buffers['logits'][0], self.buffers['boxes'][0], elapsed.value

    def close(self) -> None:
        self.cuda.call('cudaStreamSynchronize', self.stream)
        for _, device in self.buffers.values():
            self.cuda.call('cudaFree', device)
        for event in (self.start, self.end):
            self.cuda.call('cudaEventDestroy', event)
        self.cuda.call('cudaStreamDestroy', self.stream)


class PowerLog:
    def __init__(self, path: Path) -> None:
        self.rows: list[dict] = []
        self.path = path
        self.process = subprocess.Popen(['tegrastats', '--interval', '100'],
                                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                        text=True, bufsize=1)
        self.thread = threading.Thread(target=self.read, daemon=True)
        self.thread.start()

    def read(self) -> None:
        with self.path.open('x') as stream:
            for line in self.process.stdout:
                row = dict(monotonic_s=time.monotonic(), text=line.strip())
                clock_path = Path('/sys/class/devfreq/17000000.gpu/cur_freq')
                if clock_path.is_file():
                    row['gpu_clock_hz'] = int(clock_path.read_text().strip())
                match = re.search(r'VDD_IN (\d+)mW/', line)
                if match:
                    row['watts'] = int(match.group(1)) / 1000
                self.rows.append(row)
                stream.write(json.dumps(row) + '\n')
                stream.flush()

    def interval(self, start: float, end: float) -> dict:
        rows = [r for r in self.rows if start <= r['monotonic_s'] <= end and 'watts' in r]
        if len(rows) < 2:
            raise RuntimeError('Insufficient VDD_IN power samples')
        ts = np.array([r['monotonic_s'] for r in rows])
        watts = np.array([r['watts'] for r in rows])
        coverage = float(ts[-1] - ts[0])
        if coverage < (end - start) * .8:
            raise RuntimeError('Insufficient telemetry interval coverage')
        energy = float(np.trapz(watts, ts))
        return dict(rail='VDD_IN', start_monotonic_s=start, end_monotonic_s=end,
                    samples=len(rows), sampled_seconds=coverage,
                    mean_w=energy / coverage, energy_j_observed=energy,
                    sample_w=summarize(watts.tolist()), coverage_fraction=coverage / (end-start))

    def close(self) -> None:
        self.process.terminate()
        self.process.wait(timeout=5)
        self.thread.join(timeout=5)
