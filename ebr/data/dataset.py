"""Load annotated EV-Flying windows in chronological order."""

from collections import defaultdict
from bisect import bisect_left
import json
import math
from pathlib import Path

from ebr.data.annotations import TRAIN_RECORDINGS, parse_annotations, time_protocol, validate_split

WINDOW_US = 33333
# Keep test access separate from training and validation.
TEST_FINAL_SEQUENCES = frozenset({"Test/5", "Test/9", "Test/13", "Test/23", "Test/24", "Test/26"})


def observation_support(reference_us, window_us=WINDOW_US):
    """Vary past support while preserving the original decision cutoff."""
    if isinstance(window_us, bool) or window_us not in (16666.5, 33333, 66666):
        raise ValueError('Unsupported observation window')
    cutoff = time_protocol(reference_us)['observation_cutoff_us']
    return cutoff - window_us, cutoff


def sensor_bin(timestamp_us, reference_us, polarity):
    """Scalar reference mapping for explicit half-open temporal boundaries."""
    relative = timestamp_us - reference_us + WINDOW_US / 2
    if not float(timestamp_us).is_integer() or polarity not in (0, 1) or not 0 <= relative < WINDOW_US:
        raise ValueError("Event outside support or invalid polarity")
    return int(polarity) * 5 + math.floor(relative * 5 / WINDOW_US)


def scaled_box(box):
    x1, y1, x2, y2 = box
    clipped = [max(0.0, min(1280.0, x1)), max(0.0, min(720.0, y1)),
               max(0.0, min(1280.0, x2)), max(0.0, min(720.0, y2))]
    if clipped[2] <= clipped[0] or clipped[3] <= clipped[1]:
        raise ValueError("Box becomes degenerate after clipping")
    return [value / 2 for value in clipped]


def group_frames(rows):
    groups = defaultdict(list)
    for row in rows:
        if row["reference_us"] % WINDOW_US:
            raise ValueError("Annotation is off the 33,333 µs grid")
        groups[row["reference_us"]].append(row)
    frames = []
    previous = None
    segment = -1
    for timestamp in sorted(groups):
        reset = previous is None or timestamp - previous != WINDOW_US
        if reset:
            segment += 1
        frames.append(dict(reference_us=timestamp, rows=groups[timestamp],
                           reset_before=reset, segment_id=segment,
                           dt_us=None if previous is None else timestamp-previous,
                           skip_loss=any(row["category"] == -1 for row in groups[timestamp])))
        previous = timestamp
    return frames


def frame_chunks(frames, length):
    if length < 1:
        raise ValueError("Chunk length must be positive")
    chunks, chunk = [], []
    for index, frame in enumerate(frames):
        if chunk and (frame["reset_before"] or len(chunk) == length):
            chunks.append(chunk)
            chunk = []
        chunk.append(index)
    if chunk:
        chunks.append(chunk)
    return chunks


class EVSequenceDataset:
    """Reset temporal state at annotation gaps and at the start of each training chunk."""

    def __init__(self, root: Path, sequence_id: str, *, window_us: float = WINDOW_US,
                 allow_test: bool = False):
        observation_support(0, window_us)
        self.window_us = window_us
        if sequence_id not in TRAIN_RECORDINGS and not (allow_test and sequence_id in TEST_FINAL_SEQUENCES):
            raise ValueError(f"Unknown or unavailable EV-Flying recording: {sequence_id}")
        self.sequence_id = sequence_id
        folder = Path(root) / sequence_id
        self.event_path = folder / (folder.name + ".npy")
        self.annotation_path = folder / "coordinates.txt"
        rows = parse_annotations(self.annotation_path.read_text().splitlines())
        self.frames = group_frames(rows)
        for row in rows:
            scaled_box(row["box"])
        self._events = None
        self.provenance = dict(sequence_id=sequence_id, annotation_path=str(self.annotation_path), event_path=str(self.event_path),
                               num_frames=len(self.frames), num_annotations=len(rows),
                               skip_loss_frames=sum(frame["skip_loss"] for frame in self.frames),
                               segments=sum(frame["reset_before"] for frame in self.frames),
                               observation_window_us=window_us)

    def __len__(self):
        return len(self.frames)

    def contiguous_chunks(self, length=4):
        return frame_chunks(self.frames, length)

    def _array(self):
        import numpy as np
        if self._events is None:
            events = np.load(self.event_path, mmap_mode="r", allow_pickle=False)
            if events.dtype != np.dtype("<f8") or events.ndim != 2 or events.shape[1] != 6 or not events.shape[0]:
                raise ValueError("Expected nonempty six-column float64 NPY")
            # Check timestamp order in bounded blocks to limit peak memory.
            previous = -math.inf
            for begin in range(0, len(events), 1000000):
                times = events[begin:begin+1000000, 3]
                if not np.isfinite(times).all() or times[0] < previous or (np.diff(times) < 0).any():
                    raise ValueError("Invalid or decreasing event timestamps")
                previous = times[-1]
            self._events = events
        return self._events

    def __getitem__(self, index):
        import numpy as np
        frame = self.frames[index]
        reference = frame["reference_us"]
        window_us = getattr(self, 'window_us', WINDOW_US)
        events = self._array()
        begin, end = observation_support(reference, window_us)
        # Binary-search the strided mmap view without copying its entire timestamp column.
        timestamps = events[:, 3]
        left, right = bisect_left(timestamps, begin), bisect_left(timestamps, end)
        sensor = events[int(left):int(right), :4]
        if len(sensor) >= 2**32:
            raise OverflowError("Window can overflow uint32 count representation")
        if not np.isfinite(sensor).all():
            raise ValueError("Nonfinite sensor fields")
        if len(sensor) and not (((sensor[:, 0] >= 0) & (sensor[:, 0] < 1280) &
                                (sensor[:, 1] >= 0) & (sensor[:, 1] < 720) &
                                (sensor[:, 0] == np.floor(sensor[:, 0])) &
                                (sensor[:, 1] == np.floor(sensor[:, 1])) &
                                (sensor[:, 3] == np.floor(sensor[:, 3])) &
                                np.isin(sensor[:, 2], [0, 1]) &
                                (sensor[:, 3] >= begin) & (sensor[:, 3] < end)).all()):
            raise ValueError("Invalid coordinate, polarity or time boundary")
        x = np.floor(sensor[:, 0] / 2).astype(np.int64)
        y = np.floor(sensor[:, 1] / 2).astype(np.int64)
        bins = np.floor((sensor[:, 3]-begin) * 5 / window_us).astype(np.int64)
        channels = sensor[:, 2].astype(np.int64) * 5 + bins
        counts = np.zeros((10, 384, 640), dtype=np.uint32)
        np.add.at(counts, (channels, y, x), 1)
        representation = np.log1p(counts.astype(np.float32))
        boxes, classes, identities, ignores = [], [], [], []
        for row in frame["rows"]:
            box = scaled_box(row["box"])
            if row["category"] == -1:
                ignores.append(box)
            else:
                boxes.append(box)
                classes.append(row["category"] - 1)
                identities.append(row["identity"])
        boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
        classes = np.asarray(classes, dtype=np.int64)
        labels = np.zeros((len(boxes), 5), dtype=np.float32)
        labels[:, 0] = classes
        labels[:, 1:3] = (boxes[:, :2] + boxes[:, 2:]) / 2
        labels[:, 3:5] = boxes[:, 2:] - boxes[:, :2]
        return dict(input=representation, labels=labels, gt_xyxy=boxes, classes=classes,
                    track_ids=np.asarray(identities, dtype=np.int64),
                    ignore_xyxy=np.asarray(ignores, dtype=np.float32).reshape(-1, 4),
                    meta=dict(sequence_id=self.sequence_id, frame_index=index,
                              reference_us=reference, cutoff_us=end, begin_us=begin,
                              observation_window_us=window_us,
                              output_wallclock_us=None, valid_image_hw=[360, 640],
                              reset_before=frame["reset_before"], segment_id=frame["segment_id"],
                              dt_us=frame["dt_us"], skip_loss=frame["skip_loss"], has_annotation=True,
                              event_count=len(sensor), maximum_count=int(counts.max()),
                              representation="polarity-major 5-bin uint32 counts -> log1p float32; no clipping",
                              partial_recording_support=bool(begin < events[0, 3] or end > events[-1, 3])))


def load_sequences(root: Path, split_path: Path, split_name: str = "train",
                   window_us: float = WINDOW_US) -> list[EVSequenceDataset]:
    if split_name not in ("train", "validation"):
        raise ValueError("Use load_test_final for held-out recordings")
    split = json.loads(Path(split_path).read_text())
    train, validation = validate_split(split)
    names = train if split_name == "train" else validation
    return [EVSequenceDataset(root, name, window_us=window_us) for name in names]


def load_test_final(root, split_path, window_us=WINDOW_US):
    """Load the six held-out recordings for evaluation."""
    split = json.loads(Path(split_path).read_bytes())
    validate_split(split)
    names = split.get("test_final")
    if not isinstance(names, list) or len(names) != len(TEST_FINAL_SEQUENCES) or set(names) != TEST_FINAL_SEQUENCES:
        raise ValueError("Expected the six EV-Flying test recordings")
    return [EVSequenceDataset(root, name, window_us=window_us, allow_test=True) for name in names]


def write_manifest(path, datasets):
    """Record input files and annotation counts for each sequence."""
    with Path(path).open("x") as stream:
        json.dump(dict(protocol="Annotated contiguous segments; reset at gaps; ignore frame skips entire loss",
                       sequences=[dataset.provenance for dataset in datasets]), stream, indent=2)
        stream.write("\n")
