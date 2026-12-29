"""Check the independent benchmark equations without importing external fuser code."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def duration(monkeypatch):
    # The benchmarks live in the checkout, outside the installed wheel.
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.handoff import duration as benchmark

    return benchmark


@pytest.mark.parametrize("n", (3, 5, 9))
def test_constant_velocity_spans_n_plus_one_intervals(duration, n):
    speed = np.array([-2.5, 0.125])
    history = np.arange(-2, 1)[:, None] * speed
    targets = np.arange(1, n + 4)[:, None] * speed
    actual = duration.quintic(history, targets, n, n + 1)
    by_count = duration.quintic(history, targets, n, n + 2)
    np.testing.assert_allclose(actual, targets, rtol=0, atol=1e-12)
    np.testing.assert_equal(by_count[n:], targets[n:])
    assert np.max(abs(by_count[:n] - targets[:n])) > 0.01


@pytest.mark.parametrize("n", (3, 5, 9))
@pytest.mark.parametrize("extra", (1, 2))
def test_known_polynomial_and_tail_blend(duration, n, extra):
    # Construct input samples whose finite differences reproduce the desired
    # endpoint derivatives of a nontrivial polynomial on [0, 1].
    p = np.polynomial.Polynomial([0.75, 3.0, -5.0, 0.125, 2.25, -0.75])
    ticks = n + extra
    v = p.deriv() / ticks
    a = p.deriv(2) / ticks**2
    history = np.array([p(0) - 2 * v(0) + a(0), p(0) - v(0), p(0)])[:, None]
    y = np.arange(n + 3, dtype=float)
    j = np.arange(-2, 3)
    y[n - 2 :] = p(1) + j * v(1) + 0.5 * j**2 * a(1)
    original = y.copy()
    observed = duration.quintic(history, y[:, None], n, ticks)
    expected = y.copy()
    for i in range(n):
        u = (i + 1) / (n + 1)
        beta = max(0, (10 * u - 7) / 3)
        expected[i] = p(u) * (1 - beta) + beta * y[i]
    np.testing.assert_allclose(observed[:, 0], expected, rtol=0, atol=1e-12)
    np.testing.assert_equal(observed[n:, 0], y[n:])
    np.testing.assert_equal(y, original)


@pytest.mark.parametrize("n,skip", [(5, 5), (3, 5), (9, 5), (5, 1), (5, 10)])
def test_all_aloha_switches_match_saved_baselines(duration, n, skip):
    # Check the published upstream medians using only the bundled ACT packets.
    evaluate = duration.replay
    with (evaluate.HERE / "duration.csv").open() as f:
        records = [
            row
            for row in csv.DictReader(f)
            if row["source"] == "aloha"
            and int(row["steps"]) == n
            and int(row["skip"]) == skip
            and row["candidate"] == row["base"] + "_refined"
        ]
    assert len(records) == 10
    original = json.loads((evaluate.HERE / "results.json").read_text())["aloha"]
    for key, ticks in (("published", n + 2), ("intervals", n + 1)):
        rows = []
        for _, _, old, new, _, _ in evaluate.pairs("aloha", steps=n, skip=skip):
            history, targets = old[22 + skip : 25 + skip], new[skip:]
            commands = duration.quintic(history, targets, n, ticks)
            rows.append(evaluate.metrics(history, commands, targets, None, n))
            for k, values in enumerate(evaluate.deltas(history, commands, n), 1):
                # All stencils touching one of the n editable rows, including
                # those spanning backward into history and forward into fixed rows.
                joined = np.vstack((history[-k:], commands[: n + k]))
                np.testing.assert_equal(values, np.diff(joined, k, axis=0))
        assert len(rows) == 15
        for record in records:
            if record["base"] != key:
                continue
            metric = record["metric"]
            value = np.median([r[metric] for r in rows])
            assert value == pytest.approx(float(record["base_median"]), abs=1e-12)
            if n == skip == 5 and key == "published":
                assert value == pytest.approx(
                    original["results"]["rail"][metric]["median"], abs=1e-12
                )


@pytest.mark.parametrize("n,skip", [(3, 5), (5, 10)])
def test_complete_windows_end_at_the_episode_boundary(duration, n, skip, tmp_path):
    length = 25 + skip + n + 3
    sizes = [length, length - 1, length]
    frames = np.concatenate([np.arange(k) for k in sizes])
    indices = np.repeat(np.arange(3), sizes)
    starts = np.flatnonzero(frames % 25 == 0)
    (tmp_path / "so").mkdir()
    np.savez(
        tmp_path / "so" / "predictions.npz",
        predictions=np.zeros((len(starts), 100, 6)),
        action=np.column_stack((indices, frames)),
        frames=frames,
        indices=indices,
        starts=starts,
    )
    rows = list(duration.replay.pairs("so", tmp_path, n, skip))
    # The middle episode lacks one trailing sample. Never use the next episode.
    assert [item[0] for item in rows] == [0, 2]
    for episode, tick, _, _, _, demo in rows:
        assert tick == 25
        np.testing.assert_equal(demo[:, 0], episode)
        np.testing.assert_equal(demo[:, 1], np.arange(25 + skip, length))
