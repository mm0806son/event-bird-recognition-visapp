"""Bounded, ordered CPU loading alongside main-thread GPU work."""
from __future__ import annotations

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from typing import Callable, Iterable, Iterator, TypeVar

Item = TypeVar('Item')
Result = TypeVar('Result')


@contextmanager
def ordered_prefetch(items: Iterable[Item], load: Callable[[Item], Result],
                     depth: int = 0) -> Iterator[Iterator[Result]]:
    """Keep loading serial and deterministic; overlap it with consumer work.

    The loader must perform CPU data access only and must not use global RNGs.
    Closing the context waits for the active load before an epoch can change.
    Exceptions reach the consumer in item order. At most depth queued loads and
    the consumer's current result are retained.
    """
    if isinstance(depth, bool) or not isinstance(depth, int) or not 0 <= depth <= 8:
        raise ValueError('Prefetch depth must be an integer in [0, 8]')
    if depth == 0:
        yield (load(item) for item in items)
        return
    source = iter(items)
    pending: deque[Future] = deque()
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='event-data')

    def submit_one() -> None:
        try:
            item = next(source)
        except StopIteration:
            return
        pending.append(executor.submit(load, item))

    def results() -> Iterator[Result]:
        for _ in range(depth):
            submit_one()
        while pending:
            future = pending.popleft()
            result = future.result()
            submit_one()
            yield result

    iterator = results()
    try:
        yield iterator
    finally:
        iterator.close()
        for future in pending:
            future.cancel()
        executor.shutdown(wait=True, cancel_futures=True)
