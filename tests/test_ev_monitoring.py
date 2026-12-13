"""Synthetic scenarios for the application-level bird monitoring metrics."""

import unittest

from ebr.evaluation.monitoring import (
    FRAME_US,
    TrackInfo,
    attach_identities,
    build_chains,
    label_chains,
    prepare,
    summarize,
)

BIRD_BOX = (100.0, 100.0, 110.0, 110.0)    # 20 px full resolution (far stratum <24)
INSECT_BOX = (300.0, 200.0, 308.0, 208.0)
EMPTY_BOX = (500.0, 50.0, 510.0, 60.0)


def record(index, preds=(), bird=None, insects=(), ignore=(), seq='Train/3', segment=0,
           reset=None, offset=0, track=1):
    """One frame; preds are (box, score, cls); bird is a GT bird box or None."""
    gt = [list(insect) + [1, 50 + k] for k, insect in enumerate(insects)]
    if bird is not None:
        gt.append(list(bird) + [0, track])
    return dict(sequence=seq,
                meta=dict(frame_index=index, reference_us=offset + index * FRAME_US,
                          reset_before=(index == 0) if reset is None else reset, segment_id=segment),
                pred=[list(box) + [score, cls] for box, score, cls in preds],
                gt=gt, ignore=[list(b) for b in ignore])


def run(records, m=2, tau=0.5):
    prepared = prepare(records)
    chains = build_chains(prepared, tau)
    return prepared, summarize(prepared, chains, label_chains(prepared, chains), m, tau)


class BirdDiscoveryTests(unittest.TestCase):
    def test_bird_found_late_has_latency_from_track_onset(self):
        records = [record(i, [(BIRD_BOX, .9, 0)] if i >= 5 else [], bird=BIRD_BOX) for i in range(10)]
        _, row = run(records, m=2)
        self.assertEqual((row['bird_tracks'], row['discovered'], row['discovery']), (1, 1, 1.0))
        # alert raised at frame 6 (second consecutive detection)
        self.assertAlmostEqual(row['latency_median_ms'], 6 * FRAME_US / 1000)
        self.assertEqual(row['discovery_100ms'], 0.0)
        self.assertEqual(row['discovery_200ms'], 1.0)
        self.assertEqual(row['discovery_330ms'], 1.0)
        _, first = run(records, m=1)
        self.assertAlmostEqual(first['latency_median_ms'], 5 * FRAME_US / 1000)
        self.assertEqual(first['alerts'], 1)
        self.assertEqual(first['fa_insect'] + first['fa_background'], 0)

    def test_undiscovered_bird_stays_in_denominator(self):
        records = [record(i, bird=BIRD_BOX) for i in range(6)]
        _, row = run(records)
        self.assertEqual((row['bird_tracks'], row['discovered'], row['discovery']), (1, 0, 0.0))
        self.assertIsNone(row['latency_median_ms'])

    def test_wrong_location_is_not_discovery_but_loose_center_criterion_is(self):
        # Box shifted so that IoU < 0.5 while the centre stays inside the GT box.
        shifted = (104.0, 100.0, 114.0, 110.0)
        records = [record(i, [(shifted, .9, 0)], bird=(100.0, 100.0, 110.0, 110.0)) for i in range(5)]
        _, row = run(records)
        self.assertEqual(row['discovered'], 0)
        self.assertEqual(row['discovered_loose'], 1)

    def test_track_shorter_than_m_cannot_be_discovered(self):
        records = [record(0, [(BIRD_BOX, .9, 0)], bird=BIRD_BOX), record(1, bird=None)]
        _, row = run(records, m=2)
        self.assertEqual((row['discovered'], row['tracks_shorter_than_m']), (0, 1))

    def test_score_threshold_filters_candidates(self):
        records = [record(i, [(BIRD_BOX, .3, 0)], bird=BIRD_BOX) for i in range(5)]
        self.assertEqual(run(records, tau=0.5)[1]['discovered'], 0)
        self.assertEqual(run(records, tau=0.25)[1]['discovered'], 1)

    def test_insect_class_predictions_never_alert(self):
        records = [record(i, [(BIRD_BOX, .9, 1)], bird=BIRD_BOX) for i in range(5)]
        _, row = run(records)
        self.assertEqual((row['alerts'], row['discovered']), (0, 0))


class FalseAlertTests(unittest.TestCase):
    def test_insect_false_alert_counts_once_per_episode(self):
        records = [record(i, [(INSECT_BOX, .9, 0)], insects=[INSECT_BOX]) for i in range(8)]
        prepared, row = run(records)
        self.assertEqual((row['alerts'], row['fa_insect'], row['fa_background']), (1, 1, 0))
        self.assertAlmostEqual(row['fa_insect_per_min'], 1 / (8 * FRAME_US / 6e7))
        self.assertEqual(prepared.minutes, 8 * FRAME_US / 6e7)

    def test_gap_within_tolerance_keeps_one_episode_longer_gap_splits(self):
        short_gap = [record(i, [(INSECT_BOX, .9, 0)] if i in (0, 1, 2, 5, 6, 7) else [], insects=[INSECT_BOX])
                     for i in range(8)]  # two missed frames (3, 4)
        long_gap = [record(i, [(INSECT_BOX, .9, 0)] if i in (0, 1, 2, 6, 7, 8) else [], insects=[INSECT_BOX])
                    for i in range(9)]  # three missed frames
        self.assertEqual(run(short_gap)[1]['fa_insect'], 1)
        self.assertEqual(run(long_gap)[1]['fa_insect'], 2)

    def test_background_and_insect_attribution(self):
        records = [record(i, [(INSECT_BOX, .9, 0), (EMPTY_BOX, .9, 0)], insects=[INSECT_BOX]) for i in range(5)]
        _, row = run(records)
        self.assertEqual((row['alerts'], row['fa_insect'], row['fa_background']), (2, 1, 1))
        self.assertAlmostEqual(row['fa_total_per_min'], 2 / (5 * FRAME_US / 6e7))

    def test_episode_class_follows_majority_of_alert_frames(self):
        # Alert drifts from background (3 frames) onto an insect (1 frame): background wins.
        near = (500.0, 50.0, 510.0, 60.0)
        records = [record(i, [(near, .9, 0)], insects=[near] if i == 3 else []) for i in range(4)]
        _, row = run(records, m=1)
        self.assertEqual((row['fa_insect'], row['fa_background']), (0, 1))

    def test_ignore_regions_are_excluded(self):
        records = [record(i, [(EMPTY_BOX, .9, 0)], ignore=[(495.0, 45.0, 520.0, 70.0)]) for i in range(5)]
        _, row = run(records)
        self.assertEqual((row['alerts'], row['fa_background'], row['fa_insect'], row['ignored_episodes']),
                         (1, 0, 0, 1))
        self.assertEqual(row['fa_total_per_min'], 0.0)

    def test_alert_on_bird_is_true_alert_not_false(self):
        records = [record(i, [(BIRD_BOX, .9, 0)], bird=BIRD_BOX) for i in range(5)]
        _, row = run(records)
        self.assertEqual((row['true_alerts'], row['fa_insect'], row['fa_background']), (1, 0, 0))

    def test_duplicate_overlapping_predictions_raise_one_alert(self):
        near = (101.0, 101.0, 111.0, 111.0)
        records = [record(i, [(BIRD_BOX, .9, 0), (near, .8, 0)]) for i in range(5)]
        self.assertEqual(run(records)[1]['alerts'], 1)


class ConsecutiveAndBoundaryTests(unittest.TestCase):
    def test_m_requires_consecutive_detections(self):
        records = [record(i, [(BIRD_BOX, .9, 0)] if i in (0, 2, 4) else [], bird=BIRD_BOX) for i in range(5)]
        self.assertEqual(run(records, m=1)[1]['alerts'], 1)   # one chain across single-frame gaps
        self.assertEqual(run(records, m=2)[1]['alerts'], 0)
        self.assertEqual(run(records, m=2)[1]['discovered'], 0)
        consecutive = [record(i, [(BIRD_BOX, .9, 0)] if i in (1, 2, 3) else [], bird=BIRD_BOX) for i in range(5)]
        self.assertEqual(run(consecutive, m=3)[1]['alerts'], 1)
        self.assertAlmostEqual(run(consecutive, m=3)[1]['latency_median_ms'], 3 * FRAME_US / 1000)
        self.assertEqual(run(consecutive, m=2)[1]['discovery'], 1.0)

    def test_run_resets_after_a_gap_but_alert_stays_open(self):
        # Detections 0,1 raise the alert (m=2); after a gap the same chain continues without a new episode.
        records = [record(i, [(BIRD_BOX, .9, 0)] if i in (0, 1, 3) else [], bird=BIRD_BOX) for i in range(4)]
        _, row = run(records, m=2)
        self.assertEqual(row['alerts'], 1)

    def test_reset_boundary_splits_alerts_and_blocks_chain(self):
        records = ([record(i, [(BIRD_BOX, .9, 0)], bird=BIRD_BOX) for i in range(2)] +
                   [record(i, [(BIRD_BOX, .9, 0)], bird=BIRD_BOX, segment=1, reset=(i == 2)) for i in range(2, 4)])
        self.assertEqual(run(records, m=2)[1]['alerts'], 2)
        self.assertEqual(run(records, m=3)[1]['alerts'], 0)
        self.assertEqual(run(records, m=1)[1]['alerts'], 2)
        # Two segments of the same identity are two GT tracks.
        self.assertEqual(run(records, m=2)[1]['bird_tracks'], 2)

    def test_timestamp_gap_acts_as_reset_even_without_flag(self):
        records = [record(0, [(BIRD_BOX, .9, 0)]), record(1, [(BIRD_BOX, .9, 0)], reset=False),
                   record(2, [(BIRD_BOX, .9, 0)], reset=False, offset=5 * FRAME_US),
                   record(3, [(BIRD_BOX, .9, 0)], reset=False, offset=5 * FRAME_US)]
        self.assertEqual(run(records, m=2)[1]['alerts'], 2)
        self.assertEqual(run(records, m=3)[1]['alerts'], 0)

    def test_recordings_are_independent(self):
        records = ([record(i, [(BIRD_BOX, .9, 0)], bird=BIRD_BOX, seq='Train/3') for i in range(3)] +
                   [record(i, [(BIRD_BOX, .9, 0)], bird=BIRD_BOX, seq='Train/11') for i in range(3)])
        prepared, row = run(records)
        self.assertEqual((row['alerts'], row['bird_tracks'], row['discovered']), (2, 2, 2))
        chains = build_chains(prepared, 0.5)
        part = summarize(prepared, chains, label_chains(prepared, chains), 2, 0.5, 'Train/11')
        self.assertEqual((part['alerts'], part['bird_tracks']), (1, 1))
        self.assertAlmostEqual(part['fa_total_per_min'], 0.0)


class SizeStrataTests(unittest.TestCase):
    def test_stratum_edges(self):
        def stratum(side):
            return TrackInfo('S', 0, 1, [side / 2]).stratum   # half-res side -> full-res size
        self.assertEqual([stratum(s) for s in (23.9, 24, 31.9, 32, 47.9, 48)],
                         ['<24', '24-32', '24-32', '32-48', '32-48', '>=48'])


class OperatingPointTests(unittest.TestCase):
    def test_external_track_ids_and_alert_score(self):
        records = []
        for i in range(4):
            rec = record(i, [(BIRD_BOX, .2, 0)], bird=BIRD_BOX)
            rec['alert_score'] = [0.9]
            rec['track_id'] = [7]
            records.append(rec)
        low = prepare(records, 'pred', 'internal')
        self.assertEqual(len(build_chains(low, 0.5)), 0)
        high = prepare(records, 'alert_score', 'external')
        chains = build_chains(high, 0.5)
        self.assertEqual(len(chains), 1)
        self.assertEqual(summarize(high, chains, label_chains(high, chains), 2, 0.5)['discovered'], 1)


class ConsistencyTests(unittest.TestCase):
    def test_attach_identities_from_annotations(self):
        annotation_frames = {'Train/3': [dict(reference_us=0, segment_id=0, rows=[
            dict(box=[200.0, 200.0, 220.0, 220.0], category=1, identity=9),
            dict(box=[600.0, 100.0, 616.0, 108.0], category=2, identity=4)])]}
        rec = dict(sequence='Train/3', meta=dict(frame_index=0, reference_us=0, segment_id=0, reset_before=True),
                   pred=[], gt=[[100.0, 100.0, 110.0, 110.0, 0], [300.0, 50.0, 308.0, 54.0, 1]], ignore=[])
        out = attach_identities([rec], annotation_frames)
        self.assertEqual([g[5] for g in out[0]['gt']], [9, 4])
        self.assertEqual(len(rec['gt'][0]), 5)   # input is not mutated
        bad = dict(rec, meta=dict(rec['meta'], reference_us=1))
        with self.assertRaises(ValueError):
            attach_identities([bad], annotation_frames)


class RecordEnvelopeTests(unittest.TestCase):
    def test_raw_and_exported_predictions_have_identical_metrics(self):
        import gzip
        import json
        import tempfile
        from pathlib import Path
        from ebr.evaluation.monitoring import load_records
        rows = [record(i, [(BIRD_BOX, 0.8, 0)], bird=BIRD_BOX) for i in range(3)]
        with tempfile.TemporaryDirectory() as folder:
            raw = Path(folder) / 'raw.json'
            wrapped = Path(folder) / 'export.json.gz'
            raw.write_text(json.dumps(rows))
            with gzip.open(wrapped, 'wt') as stream:
                json.dump({'metadata': {'source': 'test'}, 'records': rows}, stream)
            self.assertEqual(run(load_records(raw))[1],
                             run(load_records(wrapped))[1])


class SplitRoleTests(unittest.TestCase):
    def test_split_roles(self):
        from ebr.evaluation import monitoring as mon
        self.assertEqual(mon.SPLIT_ROLES, ('validation', 'test_final'))
        with self.assertRaises(ValueError):
            mon.annotation_frames('unused', 'unused', 'test')


if __name__ == '__main__':
    unittest.main()
