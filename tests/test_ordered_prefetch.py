"""Ordered CPU prefetch must preserve batches and finish before epoch mutation."""
import threading
import unittest

from ebr.utils.prefetch import ordered_prefetch


class OrderedPrefetchTest(unittest.TestCase):
    def test_same_order_one_producer_and_empty_input(self):
        for depth in (0, 1, 2, 8):
            calls, threads = [], set()

            def load(item):
                calls.append(item)
                threads.add(threading.get_ident())
                return [item, item * item]

            with ordered_prefetch([7, 2, 9, 1], load, depth) as batches:
                self.assertEqual(list(batches), [[7, 49], [2, 4], [9, 81], [1, 1]])
            self.assertEqual(calls, [7, 2, 9, 1])
            self.assertEqual(len(threads), 1)
            with ordered_prefetch([], load, depth) as batches:
                self.assertEqual(list(batches), [])

    def test_loader_error_reaches_consumer_at_correct_position(self):
        def load(item):
            if item == 2:
                raise RuntimeError('frame 2 failed')
            return item

        with ordered_prefetch(range(5), load, 2) as batches:
            self.assertEqual(next(batches), 0)
            self.assertEqual(next(batches), 1)
            with self.assertRaisesRegex(RuntimeError, 'frame 2 failed'):
                next(batches)

    def test_early_exit_waits_for_inflight_loader(self):
        entered, release, finished = threading.Event(), threading.Event(), threading.Event()

        def load(item):
            if item == 1:
                entered.set()
                if not release.wait(5):
                    raise RuntimeError('test release timed out')
                finished.set()
            return item

        def release_worker():
            entered.wait(5)
            release.set()

        helper = threading.Thread(target=release_worker)
        helper.start()
        with ordered_prefetch(range(3), load, 2) as batches:
            self.assertEqual(next(batches), 0)
            entered.wait(5)
        helper.join()
        self.assertTrue(finished.is_set())

    def test_invalid_depth(self):
        for depth in (-1, 9, True, 1.5):
            with self.assertRaises(ValueError):
                with ordered_prefetch([], lambda item: item, depth):
                    pass


if __name__ == '__main__':
    unittest.main()
