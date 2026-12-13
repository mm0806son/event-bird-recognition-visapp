"""Replay Jetson event windows using serial or concurrent detection and tracking."""
from __future__ import annotations

import argparse
from bisect import bisect_left
from contextlib import closing
import gzip
import json
import math
import multiprocessing as mp
from pathlib import Path
import queue
import time
import traceback
from typing import Any, Iterator

import numpy as np

from ebr.data.dataset import WINDOW_US
from ebr.deployment.tensorrt_runtime import PowerLog, Runner, postprocess, preprocess_sparse, summarize
from ebr.tracking.online_tracker import OnlineAlerts, OnlineSmoother

HALF_US = WINDOW_US / 2
PERIOD_S = WINDOW_US / 1e6
QUEUE_CAPACITY = 2


def alert_worker(inbox: Any, result: Any, root: str, tau: float) -> None:
    """Apply temporal updates in recording order on the CPU."""
    smoother, alerts = OnlineSmoother(vectorized=True), OnlineAlerts(tau)
    count, last_end = 0, 0.0
    try:
        with (Path(root) / 'alerts.jsonl').open('x') as output, \
                (Path(root) / 'timings.jsonl').open('x') as timings:
            result.put({'status': 'ready'})
            while True:
                item = inbox.get()
                if item is None:
                    break
                if item['index'] != count:
                    raise ValueError(f"Expected window {count}, received {item['index']}")
                taken = time.monotonic()
                smoothed = smoother.step(item.pop('pred'), item['reference_us'])
                smoothed_at = time.monotonic()
                emitted = alerts.step(smoothed)
                output.write(json.dumps(dict(reference_us=item['reference_us'], alerts=emitted)) + '\n')
                output.flush()
                last_end = time.monotonic()
                item.update(smooth_ms=(smoothed_at - taken) * 1000,
                            alert_ms=(last_end - smoothed_at) * 1000,
                            handoff_wait_ms=(taken - item['decoded_at']) * 1000,
                            processing_ms=(last_end - item['started_at']) * 1000,
                            output_ms=(last_end - item['available_at']) * 1000,
                            backlog_ms=(item['started_at'] - item['available_at']) * 1000,
                            cpu_started_at=taken, ended_at=last_end)
                timings.write(json.dumps(item) + '\n')
                count += 1
        result.put(dict(status='complete', frames=count, end=last_end))
    except BaseException:
        result.put(dict(status='error', traceback=traceback.format_exc()))
        raise


def put_checked(inbox: Any, worker: Any, item: Any) -> None:
    while True:
        if not worker.is_alive():
            raise RuntimeError(f'Alert worker exited early ({worker.exitcode})')
        try:
            inbox.put(item, timeout=.1)
            return
        except queue.Full:
            continue


def receive_checked(result: Any, worker: Any) -> dict:
    while True:
        try:
            value = result.get(timeout=.1)
            if value['status'] == 'error':
                raise RuntimeError(value['traceback'])
            return value
        except queue.Empty:
            if not worker.is_alive():
                raise RuntimeError(f'Alert worker exited without a result ({worker.exitcode})')


def load_recording(data: Path, number: int, limit: int | None) -> tuple[np.ndarray, range]:
    """Accept the EV-Flying directory layout or individual files copied to the device."""
    source = data / 'Train' / str(number) / f'{number}.npy'
    if not source.is_file():
        source = data / f'{number}.npy'
    events = np.load(source, mmap_mode='r', allow_pickle=False)
    if events.ndim != 2 or events.shape[1] < 4:
        raise ValueError(f'Expected event columns x, y, polarity, time_us in {source}')
    sensor = np.array(events[:, :4], copy=True)
    times = sensor[:, 3]
    if not len(times) or not np.isfinite(sensor).all() or (times[1:] < times[:-1]).any():
        raise ValueError(f'Invalid sensor stream in {source}')
    first = math.ceil((float(times[0]) + HALF_US) / WINDOW_US) * WINDOW_US
    last = math.floor((float(times[-1]) - HALF_US) / WINDOW_US) * WINDOW_US
    if first > last:
        raise ValueError(f'No complete event window in {source}')
    return sensor, range(first, last + 1, WINDOW_US)[:limit]


def warmup(runner: Runner, sensor: np.ndarray, first: int) -> None:
    times = sensor[:, 3]
    example = sensor[bisect_left(times, first - HALF_US):bisect_left(times, first + HALF_US)]
    for _ in range(300):
        runner.infer(preprocess_sparse(example, first - HALF_US))


def detect_windows(runner: Runner, sensor: np.ndarray, references: range,
                   origin: float, pace: str) -> Iterator[dict]:
    """In saturation mode all windows become available at the same instant."""
    times = sensor[:, 3]
    for index, reference in enumerate(references):
        available = origin if pace == 'saturated' else origin + index * PERIOD_S
        wait = available - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        started = time.monotonic()
        begin, cutoff = reference - HALF_US, reference + HALF_US
        lo, hi = bisect_left(times, begin), bisect_left(times, cutoff)
        x = preprocess_sparse(sensor[lo:hi], begin)
        prepared = time.monotonic()
        logits, boxes, gpu_ms = runner.infer(x)
        inferred = time.monotonic()
        # Copy predictions before the next inference reuses the host buffers.
        raw = postprocess(logits, boxes).tolist()
        decoded = time.monotonic()
        yield dict(index=index, reference_us=reference, event_count=hi - lo, pred=raw,
                   available_at=available, started_at=started, prepared_at=prepared,
                   inferred_at=inferred, decoded_at=decoded,
                   prepare_ms=(prepared - started) * 1000, infer_ms=(inferred - prepared) * 1000,
                   decode_ms=(decoded - inferred) * 1000, gpu_ms=gpu_ms)


def run_serial(args: argparse.Namespace, number: int, sensor: np.ndarray, references: range,
               runner: Runner, power: PowerLog) -> dict:
    warmup(runner, sensor, references[0])
    smoother, alerts = OnlineSmoother(vectorized=True), OnlineAlerts(args.tau)
    rows = []
    origin = time.monotonic() + .2
    with (args.output / f'{number}_alerts.jsonl').open('x') as stream:
        for item in detect_windows(runner, sensor, references, origin, args.pace):
            reference = item['reference_us']
            smoothed = smoother.step(item['pred'], reference)
            smoothed_at = time.monotonic()
            emitted = alerts.step(smoothed)
            stream.write(json.dumps(dict(reference_us=reference, alerts=emitted)) + '\n')
            stream.flush()
            end = time.monotonic()
            rows.append(dict(
                sequence=f'Train/{number}', reference_us=reference, event_count=item['event_count'],
                pred=item['pred'], smoothed=smoothed, alerts=emitted, gpu_ms=item['gpu_ms'],
                prepare_ms=item['prepare_ms'], infer_ms=item['infer_ms'], decode_ms=item['decode_ms'],
                smooth_ms=(smoothed_at - item['decoded_at']) * 1000,
                alert_ms=(end - smoothed_at) * 1000, service_ms=(end - item['started_at']) * 1000,
                output_ms=(end - item['available_at']) * 1000,
                backlog_ms=(item['started_at'] - item['available_at']) * 1000))
    finish = time.monotonic()
    telemetry = power.interval(origin, finish)
    with gzip.open(args.output / f'{number}_frames.json.gz', 'xt') as stream:
        json.dump(rows, stream)
    report = dict(sequence=f'Train/{number}', frames=len(rows), first_reference_us=references[0],
                  last_reference_us=references[-1], source_seconds=len(rows) * PERIOD_S,
                  wall_seconds=finish - origin, dropped=0, tau=args.tau, power=telemetry,
                  service_fps=1000 / np.mean([r['service_ms'] for r in rows]),
                  output_fps=len(rows) / (finish - origin),
                  late_by_one_period=sum(r['output_ms'] > WINDOW_US / 1000 for r in rows))
    for key in ('service_ms', 'output_ms', 'backlog_ms'):
        report[key] = summarize([row[key] for row in rows])
    return report


def run_pipeline(args: argparse.Namespace, number: int, sensor: np.ndarray, references: range,
                 runner: Runner, power: PowerLog) -> dict:
    root = args.output / str(number)
    root.mkdir()
    context = mp.get_context('spawn')
    inbox, result = context.Queue(maxsize=QUEUE_CAPACITY), context.Queue()
    worker = context.Process(target=alert_worker, args=(inbox, result, str(root), args.tau))
    worker.start()
    try:
        if receive_checked(result, worker)['status'] != 'ready':
            raise RuntimeError('Worker did not initialize')
        warmup(runner, sensor, references[0])
        origin = time.monotonic() + .2
        for item in detect_windows(runner, sensor, references, origin, args.pace):
            put_checked(inbox, worker, item)
        put_checked(inbox, worker, None)
        complete = receive_checked(result, worker)
        worker.join(timeout=10)
        if worker.is_alive() or worker.exitcode != 0 or complete['frames'] != len(references):
            raise RuntimeError('Incomplete alert processing')
        # End the measurement at the last alert write, before worker teardown.
        end = complete['end']
    finally:
        if worker.is_alive():
            worker.terminate()
            worker.join(timeout=10)
        inbox.cancel_join_thread()
        inbox.close()
        result.close()
    rows = [json.loads(line) for line in (root / 'timings.jsonl').read_text().splitlines()]
    if len(rows) != len(references):
        raise RuntimeError('Incomplete timing log')
    report = dict(sequence=f'Train/{number}', frames=len(rows), dropped=0,
                  source_seconds=len(rows) * PERIOD_S, wall_seconds=end - origin,
                  fps=len(rows) / (end - origin), origin=origin, end=end,
                  power=power.interval(origin, end))
    for key in ('prepare_ms', 'infer_ms', 'decode_ms', 'gpu_ms', 'smooth_ms',
                'alert_ms', 'handoff_wait_ms', 'processing_ms', 'output_ms', 'backlog_ms'):
        report[key] = summarize([row[key] for row in rows])
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--tau', type=float, default=.63)
    parser.add_argument('--pace', choices=('serial', 'realtime', 'saturated'), default='realtime',
                        help='serial or concurrent at 30 Hz, or concurrent at maximum throughput')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--recordings', type=int, nargs='+', default=[3, 11, 15, 22])
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    args.output.mkdir(parents=True, exist_ok=False)
    serial = args.pace == 'serial'
    replay = run_serial if serial else run_pipeline
    reports = []
    with closing(Runner(args.engine)) as runner, closing(PowerLog(args.output / 'power.jsonl')) as power:
        for number in args.recordings:
            sensor, references = load_recording(args.data, number, args.limit)
            report = replay(args, number, sensor, references, runner, power)
            reports.append(report)
            path = f'{number}_report.json' if serial else f'{number}/report.json'
            (args.output / path).write_text(json.dumps(report, indent=2))
            print(json.dumps(report), flush=True)
            del sensor
    summary = dict(status='Complete', engine=str(args.engine), tau=args.tau, pace=args.pace,
                   window_us=WINDOW_US, step_us=WINDOW_US, recordings=reports)
    if not serial:
        summary['queue_capacity'] = QUEUE_CAPACITY
    (args.output / 'report.json').write_text(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
