"""Summarize serial and concurrent Jetson replay timing and board telemetry."""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import json
import math
from pathlib import Path
import re
import statistics

STAGES = ('prepare_ms', 'infer_ms', 'decode_ms', 'smooth_ms', 'alert_ms')


def _percentile(ordered: list[float], fraction: float) -> float:
    position = (len(ordered) - 1) * fraction
    lower, upper = math.floor(position), math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def distribution(values: list[float], *, bounds: bool = False) -> dict:
    ordered = sorted(values)
    if not ordered or not all(math.isfinite(v) for v in ordered):
        raise ValueError('Expected finite measurements')
    result = dict(mean=statistics.mean(ordered), p50=_percentile(ordered, .5),
                  p95=_percentile(ordered, .95), p99=_percentile(ordered, .99))
    if bounds:
        result.update(n=len(ordered), min=ordered[0], max=ordered[-1])
    return result


def recording_rows(root: Path, recording: dict, serial: bool) -> list[dict]:
    number = recording['sequence'].split('/')[-1]
    if serial:
        with gzip.open(root / f'{number}_frames.json.gz', 'rt') as stream:
            rows = json.load(stream)
    else:
        with (root / number / 'timings.jsonl').open() as stream:
            rows = [json.loads(line) for line in stream]
        with (root / number / 'alerts.jsonl').open() as stream:
            if sum(1 for _ in stream) != len(rows):
                raise ValueError(f'Alert output count mismatch in recording {number}')
    if not rows or len(rows) != recording['frames']:
        raise ValueError(f'Frame count mismatch in recording {number}')
    return rows


def timing_samples(root: Path, report: dict, serial: bool) -> tuple[dict, list[float]]:
    stages = STAGES if serial else STAGES + ('handoff_wait_ms',)
    duration = 'service_ms' if serial else 'processing_ms'
    tolerance = 1e-6 if serial else 1e-5
    values = {k: [] for k in (*stages, 'gpu_ms', duration, 'output_ms', 'backlog_ms')}
    overlaps = []
    for recording in report['recordings']:
        rows = recording_rows(root, recording, serial)
        first = recording['first_reference_us'] if serial else rows[0]['reference_us']
        for index, row in enumerate(rows):
            if (not serial and row['index'] != index) or row['reference_us'] != first + index * report['step_us']:
                raise ValueError(f"Unexpected window in {recording['sequence']} at index {index}")
            if abs(sum(row[k] for k in stages) - row[duration]) > tolerance:
                raise ValueError('Stage durations do not sum to processing time')
            if abs(row['output_ms'] - row[duration] - row['backlog_ms']) > tolerance:
                raise ValueError('Processing time and backlog do not sum to output latency')
            for key, samples in values.items():
                samples.append(row[key])
            if not serial and index:
                # The CPU can still be tracking the previous window when inference starts.
                previous = rows[index - 1]
                start = max(row['prepared_at'], previous['cpu_started_at'])
                end = min(row['inferred_at'], previous['ended_at'])
                overlaps.append(max(0., end - start) * 1000)
    return values, overlaps


def telemetry(root: Path, recordings: list[dict], serial: bool) -> dict:
    intervals = [(r['power']['start_monotonic_s'], r['power']['end_monotonic_s'])
                 if serial else (r['origin'], r['end']) for r in recordings]
    clocks, cpu_clocks, watts, ram, temps = [], [], [], [], []
    with (root / 'power.jsonl').open() as stream:
        for line in stream:
            sample = json.loads(line)
            if not any(start <= sample['monotonic_s'] <= end for start, end in intervals):
                continue
            if 'gpu_clock_hz' in sample:
                clocks.append(sample['gpu_clock_hz'] / 1e6)
            if serial:
                if 'watts' in sample:
                    watts.append(sample['watts'])
                match = re.search(r'CPU \[([^]]+)\]', sample['text'])
                if match:
                    cpu_clocks.extend(float(v) for v in re.findall(r'@(\d+)', match.group(1)))
            else:
                if match := re.search(r'RAM (\d+)/', sample['text']):
                    ram.append(int(match.group(1)))
                if match := re.search(r'gpu@([0-9.]+)C', sample['text']):
                    temps.append(float(match.group(1)))
    result = dict(gpu_clock_mhz=distribution(clocks, bounds=serial))
    if serial:
        result.update(gpu_clock_histogram=dict(Counter(clocks)),
                      cpu_core_clock_mhz=distribution(cpu_clocks, bounds=True),
                      sampled_board_w=distribution(watts, bounds=True))
    else:
        result.update(gpu_clock_range_mhz=[min(clocks), max(clocks)],
                      device_ram_peak_mb=max(ram), gpu_temperature_c=[min(temps), max(temps)])
    return result


def summarize(root: Path) -> dict:
    report = json.loads((root / 'report.json').read_text())
    if report['status'] != 'Complete':
        raise ValueError(f'Incomplete Jetson run in {root}')
    # Serial reports from the paper predate the pace field.
    pace = report.get('pace', 'serial')
    serial = pace == 'serial'
    recordings = report['recordings']
    values, overlaps = timing_samples(root, report, serial)
    count = len(values['gpu_ms'])
    seconds = sum(r['wall_seconds'] for r in recordings)
    sampled = sum(r['power']['sampled_seconds'] for r in recordings)
    power = sum(r['power']['energy_j_observed'] for r in recordings) / sampled
    energy_mj = power * seconds / count * 1000
    timing = {k: distribution(v, bounds=serial) for k, v in values.items()}
    result = dict(status='Complete', recordings=recordings, timing=timing, board_power_w=power,
                  source_seconds=sum(r['source_seconds'] for r in recordings),
                  **telemetry(root, recordings, serial))
    if serial:
        result.update(windows=count, processing_wall_seconds=seconds, input_hz=1e6 / report['step_us'],
                      service_hz=count * 1000 / sum(values['service_ms']), delivered_hz=count / seconds,
                      dropped_windows=0, telemetry_coverage=sampled / seconds,
                      board_energy_per_window_mj=energy_mj)
        return result

    result.update(pace=pace, frames=count, wall_seconds=seconds, fps=count / seconds,
                  minimum_power_coverage=min(r['power']['coverage_fraction'] for r in recordings),
                  board_energy_mj_per_window=energy_mj, max_processing_ms=max(values['processing_ms']),
                  queue_capacity=report['queue_capacity'], tau=report['tau'],
                  adjacent_stage_overlap_ms=distribution(overlaps) if overlaps else None,
                  fraction_adjacent_frames_overlapping=(
                      sum(v > 0 for v in overlaps) / len(overlaps) if overlaps else None))
    if pace == 'realtime':
        result['max_output_ms'] = max(values['output_ms'])
        result['late_over_one_period'] = sum(v > report['step_us'] / 1000 for v in values['output_ms'])
    else:
        # Saturated replay has a common origin, so per-window input backlog is undefined.
        timing.pop('output_ms')
        timing.pop('backlog_ms')
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.run)
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'recordings'}, indent=2))


if __name__ == '__main__':
    main()
