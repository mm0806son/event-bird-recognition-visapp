import unittest

from ebr.evaluation.detection import evaluate


class MetricsTest(unittest.TestCase):
    def record(self, pred, ignore=None):
        return dict(gt=[[0,0,10,10,0]], pred=pred, ignore=ignore or [])

    def test_perfect(self):
        self.assertEqual(evaluate([self.record([[0,0,10,10,.9,0]])])['bird']['AP50_95'], 1.)

    def test_empty_and_wrong_class(self):
        for predictions in ([], [[0,0,10,10,.9,1]]):
            self.assertEqual(evaluate([self.record(predictions)])['bird']['AP50'], 0.)

    def test_duplicate_before_second_object(self):
        rec = self.record([[0,0,10,10,.9,0],[0,0,10,10,.8,0],[20,20,30,30,.7,0]])
        rec['gt'].append([20,20,30,30,0])
        self.assertLess(evaluate([rec])['bird']['AP50'], 1.)

    def test_ignore_and_valid_priority(self):
        rec = self.record([[20,20,30,30,.99,0],[0,0,10,10,.9,0]], [[20,20,30,30],[0,0,10,10]])
        self.assertEqual(evaluate([rec])['bird']['AP50'], 1.)

    def test_nonoverlap_false_positive(self):
        rec = self.record([[20,20,30,30,.99,0],[0,0,10,10,.9,0]])
        self.assertEqual(evaluate([rec])['bird']['AP50'], .5)

    def test_shared_detection_limit(self):
        predictions = [[0, 0, 10, 10, .9, 1]] * 100 + [[0, 0, 10, 10, .8, 0]]
        metrics = evaluate([self.record(predictions)])
        self.assertEqual(metrics['bird']['AP50'], 0.)
        self.assertIsNone(metrics['insect']['AP50'])

    def test_half_recall_includes_both_endpoints(self):
        record = self.record([[0, 0, 10, 10, .9, 0]])
        record['gt'].append([20, 20, 30, 30, 0])
        self.assertEqual(evaluate([record])['bird']['AP50'], 51 / 101)


if __name__ == '__main__':
    unittest.main()
