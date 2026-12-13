"""Measure frame detection and confirmed alerts from one detector's predictions."""
from __future__ import annotations

import json
from pathlib import Path
from statistics import mean, median, stdev

from ebr.evaluation import monitoring as mon
from ebr.evaluation.detection import evaluate
from ebr.evaluation.distance import margin_records, transfer
from ebr.tracking.association import size_bin_ap, smooth


BUDGETS = (1, 5, 10)
SMALL_PX = 24


def thresholds(rows: list[dict]) -> dict[int, float]:
    """Break recall ties in favour of the higher validation threshold."""
    selected = {}
    for budget in BUDGETS:
        eligible = [r for r in rows if r['fa_total_per_min'] <= budget]
        if not eligible:
            raise ValueError(f'No validation threshold meets {budget} false alerts/min')
        selected[budget] = max(eligible, key=lambda r: (r['discovery'], r['tau']))['tau']
    return selected


def freeze(records: list[dict]) -> dict[int, float]:
    prepared = mon.prepare(smooth(records))
    rows = []
    for tau in mon.TAU_GRID:
        chains = mon.build_chains(prepared, tau)
        labels = mon.label_chains(prepared, chains)
        rows.append(mon.summarize(prepared, chains, labels, mon.PRIMARY_M, tau))
    return thresholds(rows)


def operating_point(records: list[dict], tau: float) -> dict:
    prepared = mon.prepare(records)
    chains = mon.build_chains(prepared, tau)
    labels = mon.label_chains(prepared, chains)
    row = mon.summarize(prepared, chains, labels, mon.PRIMARY_M, tau)
    _, _, first_hit, _ = mon.alert_outcomes(chains, labels, mon.PRIMARY_M)
    small = sorted(k for k, track in prepared.tracks.items() if track.size_px < SMALL_PX)
    found = [k for k in small if k in first_hit]
    row['small'] = dict(
        size_threshold_px=SMALL_PX, tracks=len(small), discovered=len(found),
        discovery=len(found) / len(small) if small else None,
        track_keys=[list(k) for k in small], discovered_keys=[list(k) for k in found],
    )
    keys = sorted(first_hit)
    times = mon.track_latencies(prepared, first_hit, keys)
    row['confirmation_ms'] = [[*key, ms] for key, ms in zip(keys, times)]
    row['frames'] = len(records)
    row['sequences'] = sorted({r['sequence'] for r in records})
    return row


def score(directory: Path, data: Path, split: Path, scales: list[float]) -> dict:
    """Freeze thresholds before opening test predictions. Keep one scale in memory."""
    def natural(role: str, prefix: str) -> list[dict]:
        frames = mon.annotation_frames(data, split, role)
        records = mon.load_records(directory / f'{prefix}_k1.00_predictions.json.gz')
        if {r['sequence'] for r in records} != set(frames) or len(records) != sum(map(len, frames.values())):
            raise ValueError(f'Incomplete {role} predictions in {directory}')
        return mon.attach_identities(records, frames)

    frozen = freeze(natural('validation', 'validation'))
    original = natural('test_final', 'test')
    results = {}
    for scale in scales:
        key = f'{scale:.2f}'
        raw = original
        if scale != 1:
            scaled = mon.load_records(directory / f'test_k{key}_predictions.json.gz')
            raw = transfer(original, scaled, scale)
        # Match identities in the export coordinate system before restoring box margins.
        detection = evaluate(margin_records(raw, scale))['bird']
        if scale == 0.5:
            # The exporter scores boxes before restoring the annotation margin.
            path = directory / f'test_k{key}_metrics.json'
            detection['AP50_uniform'] = json.loads(path.read_text())['metrics']['bird']['AP50']
        if scale == 1:
            for size in (24, 32):
                detection[f'AP50_lt{size}'] = size_bin_ap(raw, 0, size)
        monitored = margin_records(smooth(raw), scale)
        points = {str(b): operating_point(monitored, tau) for b, tau in frozen.items()}
        results[key] = dict(detection=detection, alerts=points)
        print(f'scale={key} AP50={detection["AP50"]:.4f} recall={points["5"]["discovery"]:.4f}',
              flush=True)
    return dict(thresholds=frozen, scales=results)


def aggregate(paths: list[Path]) -> dict:
    """Report percentages across the three training seeds, with sample SD for AP."""
    runs = [json.loads(p.read_text()) for p in paths]
    if len(runs) != 3 or {r['seed'] for r in runs} != {7, 11, 23}:
        raise ValueError('Expected seeds 7, 11 and 23 exactly once')
    first = runs[0]
    if any(r['method'] != first['method'] or r['scales'].keys() != first['scales'].keys()
           for r in runs):
        raise ValueError('Methods and evaluated scales must match')
    summary = {}
    for scale in first['scales']:
        rows = [r['scales'][scale] for r in runs]
        detection = {}
        for key in rows[0]['detection']:
            if key.startswith('AP'):
                scores = [100 * r['detection'][key] for r in rows]
                detection[key] = dict(mean=mean(scores), sd=stdev(scores))
        alerts = {}
        for budget in map(str, BUDGETS):
            points = [r['alerts'][budget] for r in rows]
            small = [p['small']['discovery'] for p in points]
            alerts[budget] = dict(recall=100 * mean(p['discovery'] for p in points),
                                  small_recall=None if None in small else 100 * mean(small),
                                  false_alerts_per_min=mean(p['fa_total_per_min'] for p in points))
        summary[scale] = dict(detection=detection, alerts=alerts)
    return dict(method=first['method'], scales=summary)


def paired_confirmation(root: Path, seeds: tuple[int, ...]) -> dict:
    """Compare the same tracks at twice the reference distance within each seed."""
    methods = ('baseline', 'augmented')
    rows = []
    for seed in seeds:
        times = {}
        for method in methods:
            path = root / method / f'seed-{seed}/metrics.json'
            run = json.loads(path.read_text())
            if run['method'] != method or run['seed'] != seed:
                raise ValueError(f'Unexpected run in {path}')
            point = run['scales']['0.50']['alerts']['5']
            times[method] = {tuple(key): ms for *key, ms in point['confirmation_ms']}
        shared = times['baseline'].keys() & times['augmented'].keys()
        if not shared:
            raise ValueError(f'No shared tracks for seed {seed}')
        medians = {m: median(times[m][k] for k in shared) for m in methods}
        rows.append(dict(seed=seed, tracks=len(shared), median_ms=medians))
    averages = {m: mean(row['median_ms'][m] for row in rows) for m in methods}
    return dict(per_seed=rows, mean_median_ms=averages)
