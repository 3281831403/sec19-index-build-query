"""Range count index (current build).

The index is a small equi-width histogram that rescales itself to the observed
value range.  Rescaling keeps estimates sharp on narrow columns, but the fixed
bin count becomes far too coarse once the column spans a wide domain.
"""

from __future__ import annotations

import struct

_MAGIC = b"IX0"
_BINS = 4


def fit(samples):
    values = [float(s["value"]) for s in samples]
    if not values:
        return {"lo": 0.0, "hi": 1.0, "counts": [0] * _BINS}
    low = min(values)
    high = max(values)
    span = high - low
    if span <= 0.0:
        span = 1.0
        high = low + span
    counts = [0] * _BINS
    for value in values:
        index = int((value - low) / span * _BINS)
        if index < 0:
            index = 0
        if index >= _BINS:
            index = _BINS - 1
        counts[index] += 1
    return {"lo": low, "hi": high, "counts": counts}


def _estimate(model, low, high):
    bin_low = float(model["lo"])
    bin_high = float(model["hi"])
    span = bin_high - bin_low
    counts = model["counts"]
    width = span / len(counts)
    total = 0.0
    for index, count in enumerate(counts):
        if count == 0:
            continue
        left = bin_low + index * width
        right = left + width
        overlap = min(high, right) - max(low, left)
        if overlap <= 0.0:
            continue
        share = overlap / width
        if share > 1.0:
            share = 1.0
        total += count * share
    return int(round(total))


def score(model, queries):
    return [_estimate(model, float(q["lo"]), float(q["hi"])) for q in queries]


def serialize(model):
    counts = model["counts"]
    return _MAGIC + struct.pack("<dd", float(model["lo"]), float(model["hi"])) + struct.pack(
        "<%dI" % len(counts), *counts
    )


def deserialize(data):
    if not data.startswith(_MAGIC) or len(data) < len(_MAGIC) + 16:
        raise ValueError("bad index")
    body = data[len(_MAGIC):]
    low, high = struct.unpack("<dd", body[:16])
    raw = body[16:]
    count = len(raw) // 4
    if len(raw) != count * 4:
        raise ValueError("truncated index")
    return {"lo": low, "hi": high, "counts": list(struct.unpack("<%dI" % count, raw))}