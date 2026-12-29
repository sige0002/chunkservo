"""Independent checks of the opt-in, per-axis third-difference budget."""

from pathlib import Path

import numpy as np
import pytest

from chunkservo import handoff, refine_handoff


def test_energy_penalty_keeps_a_useful_partial_correction():
    h = [[0]] * 3
    b = [[-1], [0], [0]]
    y = [[-1], [0], [1], [0], [0], [0]]
    plain = refine_handoff(h, b, y)
    limited = refine_handoff(h, b, y, limit_rms_d3=True)
    again = refine_handoff(h, b, y, limit_rms_d3=False)
    # Running the weighted solve must not change the cached default Hessian.
    np.testing.assert_equal(plain.commands, again.commands)
    assert plain.commands[2, 0] == pytest.approx(1)
    np.testing.assert_equal(plain.before.peaks, plain.after.peaks)
    assert plain.after.rms_d3[0] > plain.before.rms_d3[0]
    # Only one coordinate t is free. All three peaks are constant. The extra
    # term gives (1 - t)^2 / 3 + (20 - 12 t + 20 t^2) / 20, minimized at 19/40.
    assert limited.commands[2, 0] == pytest.approx(19 / 40)
    assert limited.after.rms_d3[0] < limited.before.rms_d3[0]
    assert limited.after.rmse[0] < limited.before.rmse[0]
    assert not limited.fallback_axes
    with pytest.raises(ValueError):
        limited.after.rms_d3[0] = 0


def test_shorten_an_unsafe_direction_and_recheck_after_float32_rounding():
    history = [[0]] * 3
    base = [[-1], [1], [1]]
    raw = [[-1], [1], [2], [0], [0], [0]]
    double = refine_handoff(history, base, raw, limit_rms_d3=True)
    # Moving 1 -> 1 + t changes the squared sum from 48 to 48 - 2 t + 20 t^2.
    # The peak caps admit t = 1. The additional budget requires t <= 0.1.
    assert 1.09999 < double.commands[2, 0] <= 1.1
    assert not double.fallback_axes
    late_cast = double.commands.astype(np.float32).astype(float)
    d3 = np.diff(np.vstack((history, late_cast)), 3, axis=0)
    assert np.sum(d3**2) > 48
    single = refine_handoff(history, base, raw, dtype=np.float32, limit_rms_d3=True)
    # The nearest representable step back fits. Keep this partial edit.
    assert not single.fallback_axes
    assert single.commands[2, 0] == np.nextafter(np.float32(1.1), np.float32(1.0))
    d3 = np.diff(np.vstack((history, single.commands.astype(float))), 3, axis=0)
    assert np.sum(d3**2) <= 48


def test_invalid_axis_can_revert_without_changing_other_axes():
    history = np.zeros((3, 2))
    base = [[-1, -2], [0, -1], [0, 0]]
    raw = [[-1, -2], [0, -1], [1, 1], [0, 0], [0, 0], [0, 0]]
    limited = refine_handoff(history, base, raw, axes=(1, 0), limit_rms_d3=True)
    # For the second joint every positive correction increases the squared sum.
    assert limited.commands[2, 0] == pytest.approx(19 / 40)
    np.testing.assert_equal(limited.commands[:, 1], limited.baseline[:, 1])
    np.testing.assert_allclose(limited.before.rms_d3, np.sqrt(np.array([40, 20]) / 6))


def test_unchanged_large_peak_cannot_mask_a_worse_tail():
    # The first block is frozen. Even the full tail cost is below one ULP
    # of the first block's squared sum. Check the tail independently.
    h = np.zeros((3, 1))
    b = np.zeros((35, 1))
    b[0] = 2.0**40
    b[-3:, 0] = [-1, 1, 1]
    y = np.vstack((b, h))
    y[34] = 2
    result = refine_handoff(h, b, y, limit_rms_d3=True)
    np.testing.assert_equal(result.commands[:32], b[:32])
    assert np.sum(np.diff(result.commands[-9:], 3, axis=0) ** 2) <= 48


def test_tiny_change_on_a_large_offset_reverts_conservatively():
    step = 32 * np.finfo(float).eps
    h = np.ones((3, 1))
    b = np.array([[1 - step], [1], [1]])
    y = np.vstack((b, h))
    y[2] += step
    result = refine_handoff(h, b, y, limit_rms_d3=True)
    np.testing.assert_equal(result.commands, result.baseline)


@pytest.mark.parametrize("power", [-600, 600])
def test_avoid_underflow_or_overflow_when_squaring(power):
    scale = 2.0**power
    base = np.array([[-1], [1], [1]]) * scale
    raw = np.array([[-1], [1], [2], [0], [0], [0]]) * scale
    result = refine_handoff([[0]] * 3, base, raw, limit_rms_d3=True)
    assert result.before.rms_d3[0] / scale == pytest.approx(np.sqrt(48 / 6))
    assert result.after.rms_d3[0] <= result.before.rms_d3[0]
    assert 1.09999 < result.commands[2, 0] / scale <= 1.1


@pytest.mark.parametrize("flag", [1, "false", None, np.bool_(True)])
def test_limit_flag_needs_a_boolean(flag):
    with pytest.raises(ValueError, match="limit_rms_d3"):
        handoff([0], [[0]], [[1]], limit_rms_d3=flag)
    with pytest.raises(ValueError, match="limit_rms_d3"):
        refine_handoff([0], [[0]], [[1]], limit_rms_d3=flag)


def test_short_input_without_a_third_difference():
    result = handoff([0], [[0]], [[1]], limit_rms_d3=True)
    assert result.before.rms_d3 is result.after.rms_d3 is None
    np.testing.assert_equal(result.commands, handoff([0], [[0]], [[1]]).commands)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_independent_per_axis_checks_across_seams_and_blocks(dtype):
    rng = np.random.default_rng(2137)
    axes = (2, 0)
    for past in (1, 2, 3, 6):
        for n in (1, 3, 5, 32, 33, 65):
            for future in (0, 1, 3, 7):
                sent = rng.normal(size=(past, 3))
                pending = rng.normal(size=(n, 3))
                targets = rng.normal(size=(n + future, 3))
                r = handoff(
                    sent, pending, targets, steps=n, axes=axes, dtype=dtype, limit_rms_d3=True
                )
                q = r.commands.astype(float)
                b = r.baseline.astype(float)
                y = targets.astype(dtype).astype(float)
                np.testing.assert_equal(q[n:], y[n:])
                np.testing.assert_equal(q[:, 1], y[:, 1])
                assert np.all(np.minimum(b, y) <= q)
                assert np.all(np.maximum(b, y) >= q)
                assert np.all(r.after.rmse <= r.before.rmse)
                h = sent[-3:].astype(dtype).astype(float)
                # Every order-three stencil on this truncated path touches the edit.
                paths = [np.vstack((h, p[: n + 3]))[:, axes] for p in (b, q)]
                for k in range(1, min(4, len(paths[0]))):
                    diffs = [np.diff(p, k, axis=0)[max(0, len(h) - k) : len(h) + n] for p in paths]
                    assert np.all(abs(diffs[1]).max(axis=0) <= abs(diffs[0]).max(axis=0))
                    if k == 3:
                        first, second = [(d**2).sum(axis=0) for d in diffs]
                        assert np.all(second <= first)
                        for d, stats in zip(diffs, (r.before, r.after), strict=True):
                            np.testing.assert_allclose(stats.rms_d3, np.sqrt((d**2).mean(axis=0)))


@pytest.fixture
def benchmark(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.handoff import rms

    return rms


def test_squared_tracking_control_actually_solves_the_active_budget(benchmark):
    h = np.zeros((3, 1))
    base = np.array([0, 0, -1, 1, 1, 0, 0, 0], dtype=float)[:, None]
    y = base.copy()
    y[4, 0] = 3
    # Minimize 48 - 2t + 20t² + (2 - t)². The extra cap limits t to 0.1.
    controls = benchmark.replay.controls(h, base, y)
    assert controls["d3_track"][4, 0] == pytest.approx(1 + 3 / 21)
    bounded = benchmark.constrained_tracking(h, base, y, controls)
    assert bounded[4, 0] == pytest.approx(1.1, abs=1e-7)
    assert np.sum(np.diff(np.vstack((h, bounded)), 3, axis=0) ** 2) <= 48


@pytest.mark.parametrize("blend", ["linear", "intervals"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_bundled_predictions_exercise_the_rms_comparison(benchmark, blend, dtype):
    rows, _ = benchmark.measure("aloha", None, blend, dtype)
    summary = {r["method"]: r for r in benchmark.summarize(rows)}
    assert len(rows) == 15
    assert summary["default"]["increased_axes_1pct"] > 0
    for method in ("limited", "reject", "scaled"):
        assert summary[method]["increased_axes"] == 0
    if dtype == np.float64:
        assert summary["d3_track_scaled"]["increased_axes"] == 0
        assert summary["d3_track_constrained"]["increased_axes"] == 0
    limited = summary["limited"]
    assert limited["axes"] == 15 * 12
    assert limited["changed_axes"] > 0.75 * limited["axes"]
    assert limited["to_policy_pct"] < -5
    assert limited["rms_d3_pct"] < -5


def test_strict_weight_sweep_and_joint_peak_diagnostic(benchmark):
    rows, _ = benchmark.measure("aloha", None, "intervals", np.float64)
    for summary in benchmark.summarize(rows):
        if summary["method"].startswith("strict_"):
            assert summary["increased_axes"] == 0
    # Staggered movement can become simultaneous without violating individual peaks.
    h = np.zeros((3, 2))
    base = np.array([[1, 0], [1, 1], [1, 1], [1, 1], [1, 1], [1, 1], [1, 1], [1, 1]])
    q = base.copy()
    q[0, 1] = 1
    result = benchmark.score(h, base, q, None, "limited", q)
    assert result["vector_peak_ratios"][0] == pytest.approx(np.sqrt(2))


def test_hermite_basis_reproduces_the_same_mathematical_quintic(benchmark):
    from benchmarks.handoff import sensitivity

    rng = np.random.default_rng(331)
    h, y = rng.normal(size=(3, 12)), rng.normal(size=(8, 12))
    direct = benchmark.duration.quintic(h, y, 5, 6)
    np.testing.assert_allclose(sensitivity.hermite(h, y), direct[:5], rtol=0, atol=1e-12)


def test_equivalent_roundoff_on_bundled_aloha(benchmark):
    from benchmarks.handoff import sensitivity

    rows = list(sensitivity.measure("aloha", None, "intervals", np.float64, "hermite", True))
    assert len(rows) == 15
    summary = sensitivity.summarize(rows)
    assert summary["input_max"] < 1e-12
    assert summary["output_gt_1e_7"] == 0
