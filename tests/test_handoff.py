"""Check queue edits in the caller's original units without the QP matrices."""

import importlib

import numpy as np
import pytest

from chunkservo import decode_actions, handoff, refine_handoff


def test_delta_is_integrated_before_trimming_and_relative_has_fixed_origin():
    x = [[[1, 10], [2, 20], [3, 30], [4, 40]]]
    np.testing.assert_equal(
        decode_actions(x, mode="relative", anchor=[10, -10], axes=[0]),
        [[11, 10], [12, 20], [13, 30], [14, 40]],
    )
    result = handoff(
        [[200, 0]] * 3,
        [[15, 0], [16, 0]],
        x,
        mode="delta",
        anchor=[10, -10],
        axes=[0],
        skip=2,
    )
    np.testing.assert_equal(result.targets, [[16, 30], [20, 40]])
    np.testing.assert_equal(result.commands[:, 1], [30, 40])
    assert result.steps == result.skipped == 2 and result.axes == (0,)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"mode": "delta"},
        {"mode": np.array(["absolute"])},
        {"mode": "relative", "anchor": [2]},
        {"mode": "relative", "anchor": [[1, 2], [3, 4]]},
        {"mode": "absolute", "anchor": [1, 2]},
        {"mode": "DELTA", "anchor": [1, 2]},
        {"mode": "relative", "anchor": [1, np.inf]},
        {"axes": [-1]},
        {"axes": [1, 1]},
        {"axes": []},
        {"axes": [True]},
    ],
)
def test_wrong_action_semantics_raise(kwargs):
    with pytest.raises(ValueError):
        decode_actions([[0, 1], [2, 3]], **kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"skip": 1},
        {"skip": -1},
        {"skip": False},
        {"steps": True},
        {"steps": 1.5},
        {"steps": 0},
        {"blend": "random"},
        {"blend": np.array(["equal"])},
        {"axes": [1]},
    ],
)
def test_invalid_handoff_options(kwargs):
    with pytest.raises(ValueError):
        handoff([0], [[1]], [[0]], **kwargs)


def test_improves_equal_step_without_shifting_deadline():
    result = handoff([[0]] * 3, [[0]] * 6, [[1]] * 8, blend="equal")
    np.testing.assert_array_equal(result.before.peaks[:, 0], [0.5, 0.5, 1])
    assert result.after.peaks[2, 0] <= 0.50001
    assert result.after.rmse[0] < 0.23
    np.testing.assert_array_equal(result.commands[5:], [[1.0]] * 3)
    assert not result.fallback_axes
    assert result.history_rows == 3
    assert result.steps == 5


def test_keeps_matching_rows_and_copies_input_even_with_nonbinary_values():
    rng = np.random.default_rng(17)
    x = rng.normal(size=(1, 20, 3))
    original = x[0].copy()
    y = handoff(x[:, :1], x, x, steps=20, blend="quintic")
    x.fill(0)
    np.testing.assert_equal(y.baseline, original)
    np.testing.assert_equal(y.commands, original)
    np.testing.assert_equal(y.targets, original)
    for v in [y.commands, y.targets, y.baseline, y.after.peaks]:
        with pytest.raises(ValueError):
            v[0] = 0


def independent_stats(history, path, n, cols):
    # Enumerate by the last row of each stencil. Negative rows are committed.
    before = len(history)
    data = np.concatenate([history, path])[:, cols]
    peaks, rows = [], []
    for k in range(1, min(4, len(data))):
        ends = range(max(0, k - before), min(len(path), n + k))
        change = []
        for stop in ends:
            a = data[before + stop - k : before + stop + 1]
            for _ in range(k):
                a = a[1:] - a[:-1]
            change.append(abs(a[0]))
        peaks.append(np.max(change, axis=0))
        rows.append(np.argmax(change, axis=0) + ends.start)
    return peaks, rows


def test_independent_bounds_stencil_indices_and_noneditable_channels():
    rng = np.random.default_rng(790)
    cols = (3, 1, 0)
    for past in (1, 2, 3, 5):
        for n in (1, 2, 5, 25, 32, 33, 66):
            for future in (0, 1, 2, 5):
                history = rng.normal(size=(past, 4))
                raw = rng.normal(size=(n + future, 4))
                blend = rng.normal(size=(n, 4))
                result = refine_handoff(history, blend, raw, axes=cols)
                q = result.commands
                np.testing.assert_equal(q[n:], raw[n:])
                np.testing.assert_equal(q[:n, 2], blend[:, 2])
                assert np.all(q[:n] <= np.maximum(blend, raw[:n]))
                assert np.all(q[:n] >= np.minimum(blend, raw[:n]))
                assert np.all(result.after.peaks <= result.before.peaks)
                for stats, arr in [(result.before, result.baseline), (result.after, q)]:
                    expected, rows = independent_stats(history, arr, n, cols)
                    np.testing.assert_equal(stats.peaks, expected)
                    np.testing.assert_equal(stats.peak_rows, rows)
                    expected_rmse = np.sqrt(np.mean((raw[:n, cols] - arr[:n, cols]) ** 2, axis=0))
                    np.testing.assert_allclose(stats.rmse, expected_rmse, atol=1e-14)


def test_only_available_differences_reported_when_history_and_future_are_short():
    x = handoff([0, 1], [[2, 3]], [[4, 5]])
    assert x.history_rows == 1
    assert x.before.peaks.shape == x.after.peaks.shape == (1, 2)
    np.testing.assert_equal(x.before.peak_rows, [[0, 0]])


@pytest.mark.parametrize("malicious", [False, True])
def test_no_worse_guard_rejects_faulty_or_failed_solver(monkeypatch, malicious):
    module = importlib.import_module("chunkservo.handoff")

    def solve(h, *args, **kwargs):
        # In-range after projection, but violates the original step bound.
        return np.ones(len(h)), 0, 1 if malicious else -1, {}

    monkeypatch.setattr(module.daqp, "solve", solve)
    x = handoff([0], [[0]] * 5, [[1]] * 9)
    assert x.fallback_axes == (0,)
    np.testing.assert_equal(x.commands, x.baseline)


def test_input_shape_validation_and_numerical_range():
    with pytest.raises(ValueError):
        handoff([0], [[1, 2]], [[3]])
    with pytest.raises(ValueError):
        refine_handoff([[1]], [[1], [1]], [[3]])
    with pytest.raises(ValueError):
        refine_handoff([[1]], [[1, 2]], [[2, 3]])
    with pytest.raises(ValueError):
        decode_actions([[1e308], [1e308]], mode="delta", anchor=[0])
    with pytest.raises(ValueError):
        refine_handoff([1e308], [[-1e308]], [[0]])
    with pytest.raises(ValueError):
        handoff([[0]], [[1]], [[np.nan]])
    with pytest.raises(ValueError):
        decode_actions(np.ma.array([[1]], mask=[[True]]))
    with pytest.raises(ValueError):
        refine_handoff([], [[1]], [[2]])


def test_optional_torch_inputs_including_bfloat16():
    torch = pytest.importorskip("torch")
    x = torch.tensor([[[1, 0], [2, 1], [3, 0]]], dtype=torch.bfloat16)
    h = torch.zeros((1, 3, 2))
    result = handoff(h, h, x, mode="relative", anchor=torch.tensor([[8, 8]]), axes=[0])
    np.testing.assert_equal(result.targets, [[9, 0], [10, 1], [11, 0]])


def test_float32_queue_rechecked_after_rounding_in_both_apis():
    rng = np.random.default_rng(8)
    found = False
    for _ in range(40):
        history = rng.normal(27, 0.01, (3, 3))
        queued = rng.normal(27, 0.01, (10, 3))
        raw = rng.normal(27, 0.03, (10, 3))
        default = handoff(history, queued, raw)
        cast = handoff(history, queued, raw, dtype="float32")
        repeated = refine_handoff(history, default.baseline[:5], raw, dtype=np.float32)
        np.testing.assert_equal(cast.commands, repeated.commands)
        for values in (cast.commands, cast.baseline, cast.targets):
            assert values.dtype == np.float32
        committed = history.astype(np.float32).astype(float)
        for positions, stats in [(cast.commands, cast.after), (cast.baseline, cast.before)]:
            peaks, _ = independent_stats(committed, positions.astype(float), 5, (0, 1, 2))
            np.testing.assert_equal(stats.peaks, peaks)
        assert np.all(cast.after.peaks <= cast.before.peaks)
        plain = default.commands.astype(np.float32).astype(float)
        bad, _ = independent_stats(committed, plain, 5, (0, 1, 2))
        found |= bool(np.any(bad > cast.before.peaks))
    assert found, "exercise at least one peak violation from a plain cast"


def test_refuse_unchecked_output_formats_and_float32_overflow():
    for dtype in (np.float16, "int32", object, "not a type"):
        with pytest.raises(ValueError, match="dtype"):
            handoff([1], [[0]], [[1]], dtype=dtype)
    with pytest.raises(ValueError, match="float32"):
        handoff([0], [[1]], [[1e100]], dtype=np.float32)
