"""EV-Flying annotation and split readers, plus streaming FBD-SV XML access."""
from __future__ import annotations

import ctypes as C
import ctypes.util
from decimal import Decimal
import math
from pathlib import Path
from typing import Iterable, Iterator


TRAIN_RECORDINGS = frozenset(
    f"Train/{i}" for i in (0, 1, 2, 3, 4, 6, 7, 8, 10, 11, 12, 14, 15, 17, 18, 19, 20, 21, 22, 25, 27)
)


def parse_annotations(stream: Iterable[str]) -> list[dict]:
    """Parse decimal seconds exactly so adjacent event windows share a boundary."""
    rows = []
    previous = -1
    for number, line in enumerate(stream, 1):
        if not line.strip():
            continue
        try:
            timestamp, values = line.split(":")
            exact_us = Decimal(timestamp.strip()) * 1000000
            if exact_us != exact_us.to_integral_value():
                raise ValueError("Sub-microsecond annotation timestamp")
            timestamp_us = int(exact_us)
            box = [float(value) for value in values.split(",")]
            if len(box) != 6 or not all(math.isfinite(value) for value in box):
                raise ValueError("Expected six finite annotation fields")
            if timestamp_us < previous or timestamp_us < 0:
                raise ValueError("Annotation timestamps decrease or are negative")
            if box[2] <= box[0] or box[3] <= box[1]:
                raise ValueError("Degenerate box")
            if not box[4].is_integer() or box[5] not in (-1, 1, 2):
                raise ValueError("Invalid identity or class")
        except (ValueError, ArithmeticError) as error:
            raise ValueError(f"Annotation line {number}: {error}") from error
        previous = timestamp_us
        rows.append(dict(reference_us=timestamp_us, box=box[:4],
                         identity=int(box[4]), category=int(box[5])))
    return rows


def time_protocol(reference_us: int) -> dict:
    return dict(box_reference_us=reference_us,
                observation_begin_us=reference_us - 16666.5,
                observation_cutoff_us=reference_us + 16666.5,
                output_wallclock_us=None, support_wait_us=16666.5,
                interval="[begin, cutoff)",
                interpretation="The observation window is centered on the annotation timestamp.")


def allowed_event(timestamp_us: float, protocol: dict) -> bool:
    return protocol["observation_begin_us"] <= timestamp_us < protocol["observation_cutoff_us"]


def validate_split(split: dict) -> tuple[list[str], list[str]]:
    train, validation = split["train_full"], split["validation"]
    if len(train) != 17 or len(validation) != 4 or set(train) & set(validation):
        raise ValueError("Expected disjoint fixed 17/4 split")
    if set(train + validation) != TRAIN_RECORDINGS:
        raise ValueError("Expected the 21 official training recordings")
    return train, validation


def archive_members(path: Path, prefix: str | None = None) -> Iterator[tuple[str, bytes]]:
    library = ctypes.util.find_library("archive")
    if not library:
        raise RuntimeError("System libarchive is required")
    lib = C.CDLL(library)
    signatures = {
        "archive_read_new": (C.c_void_p, []),
        "archive_read_support_filter_all": (C.c_int, [C.c_void_p]),
        "archive_read_support_format_all": (C.c_int, [C.c_void_p]),
        "archive_read_open_filename": (C.c_int, [C.c_void_p, C.c_char_p, C.c_size_t]),
        "archive_read_next_header": (C.c_int, [C.c_void_p, C.POINTER(C.c_void_p)]),
        "archive_entry_pathname": (C.c_char_p, [C.c_void_p]),
        "archive_read_data": (C.c_ssize_t, [C.c_void_p, C.c_void_p, C.c_size_t]),
        "archive_error_string": (C.c_char_p, [C.c_void_p]),
        "archive_read_free": (C.c_int, [C.c_void_p]),
    }
    for name, (result, arguments) in signatures.items():
        getattr(lib, name).restype = result
        getattr(lib, name).argtypes = arguments
    handle = lib.archive_read_new()
    if not handle:
        raise MemoryError("archive_read_new failed")

    def check(status):
        if status < 0:
            raise RuntimeError(lib.archive_error_string(handle))

    try:
        check(lib.archive_read_support_filter_all(handle))
        check(lib.archive_read_support_format_all(handle))
        check(lib.archive_read_open_filename(handle, bytes(path), 65536))
        entry = C.c_void_p()
        while True:
            status = lib.archive_read_next_header(handle, C.byref(entry))
            if status == 1:
                break
            check(status)
            name = lib.archive_entry_pathname(entry).decode("utf-8")
            if not name.endswith(".xml") or (prefix is not None and not name.startswith(prefix)):
                continue
            chunks = []
            buffer = C.create_string_buffer(65536)
            while True:
                size = lib.archive_read_data(handle, buffer, len(buffer))
                check(size)
                if size == 0:
                    break
                chunks.append(buffer.raw[:size])
                if sum(map(len, chunks)) > 1024 * 1024:
                    raise ValueError(f"Unexpected large XML: {name}")
            yield name, b"".join(chunks)
    finally:
        lib.archive_read_free(handle)
