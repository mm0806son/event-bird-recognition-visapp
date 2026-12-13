import unittest

from ebr.evaluation import distance as mg


class MarginGTTests(unittest.TestCase):
    def test_margin_box_keeps_absolute_margin(self):
        # k=0.5, alpha 8 px full res = 4 px half res: total growth (1-k)*4 = 2 px, 1 px per side.
        self.assertEqual(mg.margin_box([10.0, 20.0, 14.0, 26.0, 0, 3], 0.5), [9.0, 19.0, 15.0, 27.0, 0, 3])
        self.assertEqual(mg.margin_box([0.0, 0.0, 4.0, 4.0, 1], 0.5), [0.0, 0.0, 5.0, 5.0, 1])
        self.assertEqual(mg.margin_box([10.0, 20.0, 14.0, 26.0, 0], 0.5, 0.0), [10.0, 20.0, 14.0, 26.0, 0])

    def test_records_unchanged_at_k1(self):
        records = [dict(gt=[[1.0, 1.0, 2.0, 2.0, 0]], pred=[], ignore=[[0.0, 0.0, 1.0, 1.0]])]
        self.assertIs(mg.margin_records(records, 1.0), records)
        out = mg.margin_records(records, 0.5)
        self.assertEqual(out[0]['ignore'], records[0]['ignore'])
        self.assertEqual(records[0]['gt'][0], [1.0, 1.0, 2.0, 2.0, 0])
        with self.assertRaises(ValueError):
            mg.margin_records(records, 0.0)

    def test_label_pattern(self):
        self.assertEqual(mg.NAME.fullmatch('validation_k0.50_g3_predictions.json.gz').group(1, 2), ('k0.50_g3', '0.50'))
        self.assertEqual(mg.NAME.fullmatch('validation_k1.00_predictions.json.gz').group(1), 'k1.00')


if __name__ == '__main__':
    unittest.main()
