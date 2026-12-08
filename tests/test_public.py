"""Public acceptance tests for the range count index.

The index is serialised and restored before any query is answered, so only the
shipped bytes can influence an estimate.
"""

from __future__ import annotations

import random

import pytest

import indexplan as mod

QUALITY_MIN = 0.88
SIZE_MAX = 144
CASES = [(81, 0), (82, 1), (83, 2), (84, 3), (85, 0)]
HIDDEN_CASES = [(901, 0), (902, 1), (903, 2), (904, 3), (905, 1)]
SCALES = {
    "small": {
        "dists": [2],
        "params": {
            "n_values": 150,
            "n_queries": 40,
            "domain": (400.0, 600.0),
            "qwidth": (0.5, 0.8),
        },
    },
    "large": {
        "dists": [0, 1, 2, 3],
        "params": {"n_values": 6000, "n_queries": 120, "qwidth": (0.02, 0.10)},
    },
}

LOW = 0.0
HIGH = 1000.0


def _clamp(value):
    if value < LOW:
        return LOW
    if value > HIGH:
        return HIGH - 1e-6
    return value


def _draw(rng, dist):
    if dist == 0:
        roll = rng.random()
        if roll < 0.5:
            return _clamp(rng.gauss(300.0, 60.0))
        if roll < 0.8:
            return _clamp(rng.gauss(600.0, 120.0))
        return _clamp(rng.gauss(850.0, 40.0))
    if dist == 1:
        if rng.random() < 0.7:
            return _clamp(rng.gauss(200.0, 30.0))
        return _clamp(rng.gauss(700.0, 150.0))
    if dist == 2:
        return _clamp(HIGH * rng.betavariate(0.4, 0.4))
    return _clamp(1000.0 * rng.betavariate(2.0, 5.0))


def make_workload(seed, dist=0, n_values=6000, n_queries=120, domain=(LOW, HIGH), qwidth=(0.02, 0.10)):
    rng = random.Random(seed)
    base = HIGH - LOW
    spread = domain[1] - domain[0]
    values = [domain[0] + (_draw(rng, dist) - LOW) / base * spread for _ in range(n_values)]
    samples = [{"value": value} for value in values]
    queries = []
    truth = []
    for _ in range(n_queries):
        low = domain[0] + rng.uniform(0.0, spread - 0.32 * spread)
        width = rng.uniform(qwidth[0] * spread, qwidth[1] * spread)
        high = min(domain[1], low + width)
        count = 0
        for value in values:
            if low <= value <= high:
                count += 1
        queries.append({"lo": low, "hi": high})
        truth.append(count)
    return {"samples": samples, "queries": queries, "truth": {"counts": truth, "n": n_values}}


def accuracy(preds, truth):
    counts = truth["counts"]
    n = truth["n"]
    total = 0.0
    for pred, actual in zip(preds, counts):
        denom = actual + 0.02 * n
        error = abs(pred - actual) / denom
        if error > 1.0:
            error = 1.0
        total += 1.0 - error
    return total / len(counts) if counts else 0.0


def _check_shape(preds, queries):
    assert isinstance(preds, list)
    assert len(preds) == len(queries)
    for value in preds:
        assert isinstance(value, int) and not isinstance(value, bool)
        assert value >= 0


def measure(module, seed, dist=0, n_values=6000, n_queries=120, domain=(LOW, HIGH), qwidth=(0.02, 0.10)):
    workload = make_workload(seed, dist, n_values, n_queries, domain, qwidth)
    model = module.fit(workload["samples"])
    data = module.serialize(model)
    restored = module.deserialize(data)
    preds = module.score(restored, workload["queries"])
    _check_shape(preds, workload["queries"])
    return accuracy(preds, workload["truth"]), len(data)


def _assert_balanced(seed, dist=0, n_values=6000, n_queries=120):
    quality, size = measure(mod, seed, dist, n_values, n_queries)
    assert quality >= QUALITY_MIN
    assert size <= SIZE_MAX


def test_mixture_column():
    _assert_balanced(81, 0)


def test_bimodal_column():
    _assert_balanced(82, 1)


def test_uniform_column():
    _assert_balanced(83, 2)


def test_skewed_column():
    _assert_balanced(84, 3)


def test_index_is_deterministic():
    first = measure(mod, 85, 0)
    second = measure(mod, 85, 0)
    assert first == second
    assert first[0] >= QUALITY_MIN
    assert first[1] <= SIZE_MAX


