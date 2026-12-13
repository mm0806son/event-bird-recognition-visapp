import struct
import unittest

from ebr.evaluation import distance as asi


def rec(gt, frame=0):
    return dict(sequence='Train/3', meta=dict(frame_index=frame), pred=[[1, 1, 2, 2, 0.5, 0]], gt=gt)


class TransferTests(unittest.TestCase):
    def test_identity_follows_mapped_box(self):
        k1 = [rec([[100, 100, 110, 120, 0, 7], [300, 50, 310, 60, 1, 9]])]
        scaled = [rec([asi.map_box([300, 50, 310, 60], 0.5) + [1],
                       asi.map_box([100, 100, 110, 120], 0.5) + [0]])]
        out = asi.transfer(k1, scaled, 0.5)[0]
        self.assertEqual([g[5] for g in out['gt']], [9, 7])
        self.assertEqual(out['pred'], scaled[0]['pred'])
        self.assertEqual(asi.map_box([320, 180, 320, 180], 0.4), [320.0, 180.0, 320.0, 180.0])

    def test_float32_storage_accepted(self):
        def f32(values):
            return [struct.unpack('f', struct.pack('f', v))[0] for v in values]
        k1 = [rec([[246.0, 185.0, 263.5, 194.5, 1, 4]])]
        scaled = [rec([f32(asi.map_box([246.0, 185.0, 263.5, 194.5], 0.7)) + [1]])]
        self.assertGreater(abs(scaled[0]['gt'][0][0] - 268.2), 1e-6)
        self.assertEqual(asi.transfer(k1, scaled, 0.7)[0]['gt'][0][5], 4)
        with self.assertRaises(ValueError):
            shifted = [rec([[268.25, 183.5, 280.45, 190.15, 1]])]
            asi.transfer(k1, shifted, 0.7)

    def test_mismatch_rejected(self):
        k1 = [rec([[100, 100, 110, 120, 0, 7]])]
        with self.assertRaises(ValueError):
            asi.transfer(k1, [rec([[100, 100, 110, 120, 0]])], 0.5)
        with self.assertRaises(ValueError):
            asi.transfer(k1, [rec([asi.map_box([100, 100, 110, 120], 0.5) + [0]], frame=1)], 0.5)


if __name__ == '__main__':
    unittest.main()
