"""Check streaming equivalence and causality using the existing offline protocol."""
import unittest

from ebr.evaluation import monitoring as mon
from ebr.tracking import association, online_tracker as replay


class StreamingTests(unittest.TestCase):
    def records(self):
        rows = []
        for i in range(40):
            pred = [[i*.5, 10, i*.5+12, 22, .8 if i % 7 else .03, 0],
                    [i*.5, 10, i*.5+12, 22, .12, 1]] if i not in (8, 9, 21, 22, 23, 24) else []
            rows.append(dict(sequence='Train/3', meta=dict(reference_us=i*33333,
                        segment_id=0, reset_before=i == 0), pred=pred, gt=[], ignore=[]))
        return rows

    def test_smoothing_equivalence(self):
        rows = self.records()
        expected = association.smooth(rows)
        online = replay.OnlineSmoother()
        for record, want in zip(rows, expected):
            self.assertEqual(online.step(record['pred'], record['meta']['reference_us']), want['pred'])

    def test_alert_equivalence(self):
        rows = self.records()
        chains = mon.build_chains(mon.prepare(rows), .5)
        expected = []
        for chain in chains:
            fired = False
            for entry in chain.entries:
                trigger = not fired and entry.run >= 2
                fired |= trigger
                if fired:
                    expected.append((entry.pos, entry.box, trigger))
        online, actual = replay.OnlineAlerts(.5), []
        for pos, row in enumerate(rows):
            actual.extend((pos, tuple(a['box']), a['trigger']) for a in online.step(row['pred']))
        self.assertEqual(sorted(expected), sorted(actual))

    def test_prefix_causality(self):
        rows = self.records()
        def run(records):
            smoother, alerts = replay.OnlineSmoother(), replay.OnlineAlerts(.5)
            return [alerts.step(smoother.step(r['pred'], r['meta']['reference_us'])) for r in records]
        self.assertEqual(run(rows[:17]), run(rows)[:17])

    def test_vectorized_crowded_equivalence(self):
        try:
            import numpy  # noqa: F401
        except ImportError:
            self.skipTest('Requires NumPy')
        import random
        rng = random.Random(14)
        scalar, vector = replay.OnlineSmoother(), replay.OnlineSmoother(vectorized=True)
        for step in range(200):
            preds = []
            for _ in range(100):
                x, y = rng.randrange(10)*8+rng.random(), rng.randrange(5)*8+rng.random()
                preds.append([x, y, x+10, y+12, rng.random(), rng.randrange(2)])
            self.assertEqual(scalar.step(preds, step*33333), vector.step(preds, step*33333))

    def test_vectorized_boundary_equivalence(self):
        try:
            import numpy  # noqa: F401
        except ImportError:
            self.skipTest('Requires NumPy')
        scalar, vector = replay.OnlineSmoother(), replay.OnlineSmoother(vectorized=True)
        frames = [
            [[0, 0, 8, 8, .8, 0], [0, 0, 4, 8, .5, 1]],
            [[12, 0, 20, 8, .7, 0], [12, 0, 16, 8, .3, 1]],
            [[24.0000000001, 0, 32.0000000001, 8, .9, 0]],
            [],
            [[48, 0, 56, 8, .01, 0], [48, 0, 56, 8, .009999999999, 1]],
        ]
        for step, preds in enumerate(frames):
            self.assertEqual(scalar.step(preds, step*33333), vector.step(preds, step*33333))

    def test_no_single_frame_alert(self):
        alerts = replay.OnlineAlerts(.5)
        self.assertEqual(alerts.step([[0, 0, 12, 12, .9, 0]]), [])
        self.assertEqual(alerts.step([]), [])

if __name__ == '__main__':
    unittest.main()
