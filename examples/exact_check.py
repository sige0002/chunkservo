"""Cross-check Chunkservo's two clock verifiers using exact rational arithmetic.

Run with Python 3.10+ and an installed copy of Chunkservo. No optimizer, input
files or network access are needed. Each trial treats the generated binary64
inputs as exact. The checks cover scalar certificates with free endpoints.
"""

import json
import math
from collections import Counter
from fractions import Fraction as F
from itertools import pairwise

import numpy as np

# The public API under test.
from chunkservo import Limits, verify_curve, verify_time_scale

SEED = 450119
QUANTITIES = ("velocity", "acceleration", "jerk")


def de_boor(knots, controls, i, x):
    """Evaluate a cubic on span i using only affine combinations."""
    values = controls[i : i + 4]
    for r in range(1, 4):
        for j in range(3, r - 1, -1):
            a, b = knots[i + j], knots[i + j + 4 - r]
            values[j] = ((b - x) * values[j - 1] + (x - a) * values[j]) / (b - a)
    return values[-1]


def exact_extrema(controls, targets, times):
    """Recover each span by Newton interpolation through four rational points."""
    controls = [F(float(x)) for x in controls]
    knots = (
        [times[0] + j * (times[1] - times[0]) for j in (-3, -2, -1)]
        + times
        + [times[-1] + j * (times[-1] - times[-2]) for j in (1, 2, 3)]
    )
    error = F(0)
    peaks = [F(0)] * 3
    interior = 0
    for i, (left, right) in enumerate(pairwise(times)):
        h = right - left
        samples = [left + j * h / 3 for j in range(4)]
        x0, x1, x2, x3 = (de_boor(knots, controls, i, x) for x in samples)
        error = max(error, abs(x0 - F(targets[i])), abs(x3 - F(targets[i + 1])))
        d1 = x1 - x0
        d2 = x2 - 2 * x1 + x0
        d3 = x3 - 3 * x2 + 3 * x1 - x0
        # Derivatives at the left endpoint, using the cubic on this span.
        velocity = (3 * d1 - 3 * d2 / 2 + d3) / h
        acceleration = 9 * (d2 - d3) / h**2
        jerk = 27 * d3 / h**3
        points = [F(0), h]
        if jerk and 0 < -acceleration / jerk < h:
            points.append(-acceleration / jerk)
            interior += 1
        for x in points:
            peaks[0] = max(peaks[0], abs(velocity + acceleration * x + jerk * x**2 / 2))
            peaks[1] = max(peaks[1], abs(acceleration + jerk * x))
            peaks[2] = max(peaks[2], abs(jerk))
    return error, peaks, interior


def check_upward(value, exact):
    """Check the smallest binary64 upper bound, including zero."""
    if not F(math.nextafter(value, -math.inf)) < exact <= F(value):
        raise AssertionError(f"incorrect upward rounding of {exact} to {value}")


def check_curve(times, clock, controls, targets, caps):
    error, peaks, interior = exact_extrema(controls, targets, times)
    # Supply false metadata to ensure only the control points matter.
    curve = {
        "kind": "cubic_bspline",
        "controls": controls[:, None],
        "time_scale": 0,
        "peaks": [[-1, -1, -1]],
    }
    args = {
        "positions": targets[:, None],
        "curve": curve,
        "limits": Limits(*caps),
        **clock,
    }
    tol = math.nextafter(float(error), math.inf) if error else 0.0
    result = verify_curve(**args, tolerance=tol)
    if error:
        try:
            verify_curve(**args, tolerance=math.nextafter(float(error), 0.0))
        except ValueError:
            pass
        else:
            raise AssertionError("accepted a curve outside the position tolerance")
    check_upward(result["error"][0], error)
    scale = F(result["time_scale"])
    check_upward(result["duration"], (times[-1] - times[0]) * scale)
    previous = F(math.nextafter(float(scale), 0.0))
    previous_fits = True
    triples = zip(peaks, caps, result["peaks"][0], strict=True)
    for k, (peak, cap, value) in enumerate(triples, 1):
        check_upward(value, peak / scale**k)
        if peak > F(cap) * scale**k:
            raise AssertionError(f"order {k} exceeds its cap")
        previous_fits &= peak <= F(cap) * previous**k
    if any(peaks) and previous_fits:
        raise AssertionError("a smaller binary64 time factor works for this curve")
    if not any(peaks) and scale != 1:
        raise AssertionError("constant curve changed the input clock")
    return interior


def check_lower(rng, times, clock, targets, caps, tol, substeps, quantity):
    """Build a witness using successive divided differences of basis vectors."""
    knots = []
    for a, b in pairwise(times):
        knots.extend(a + (b - a) * j / substeps for j in range(substeps))
    knots.append(times[-1])
    n = len(knots)
    h = knots[1] - knots[0]
    rows = [[F(int(i == j)) for j in range(n)] for i in range(n)]
    coefficients = [F(0)] * n
    costs = [F(0)] * 3
    terms = []
    for k in range(1, min(n, 4)):
        differences = []
        for i, (lo, hi) in enumerate(pairwise(rows)):
            factor = k * h / (knots[i + k] - knots[i])
            differences.append([(b - a) * factor for a, b in zip(lo, hi, strict=True)])
        rows = differences
        if quantity != "error" and quantity != QUANTITIES[k - 1]:
            continue
        for i, row in enumerate(rows):
            if rng.random() < 0.5:
                continue
            weight = float(rng.integers(-7, 8)) / 7
            terms.append([k, i, weight])
            for j, entry in enumerate(row):
                coefficients[j] += F(weight) * entry
            costs[k - 1] += abs(F(weight)) * F(caps[k - 1]) * h**k

    # An intermediate position can differ from its nearest sample by the
    # sample error plus a velocity allowance over their time separation.
    center = radius = F(0)
    for i, coefficient in enumerate(coefficients):
        anchor = (i + substeps // 2) // substeps
        center += coefficient * F(targets[anchor])
        radius += abs(coefficient) * F(tol)
        elapsed = abs(knots[i] - knots[anchor * substeps])
        costs[0] += abs(coefficient) * F(caps[0]) * elapsed
    target = abs(center) - radius
    proof = {
        "axis": 0,
        "substeps": substeps,
        "quantity": quantity,
        "terms": terms,
        "minimum": 12345,
        "time_scale": math.inf,
    }
    scale = verify_time_scale(
        targets[:, None],
        proof,
        limits=Limits(*caps),
        tolerance=tol,
        **clock,
    )

    def cost(x):
        return sum(F(x) ** k * coefficient for k, coefficient in enumerate(costs, 1))

    if target > 0:
        if not cost(scale) <= target < cost(math.nextafter(scale, math.inf)):
            raise AssertionError("incorrect downward rounding of time factor")
    elif scale != 0:
        raise AssertionError("expected zero lower bound")
    return scale > 0


def main():
    rng = np.random.default_rng(SEED)
    counts = Counter()
    for trial in range(720):
        n = int(rng.integers(2, 10))
        amplitude = 2.0 ** int(rng.integers(-120, 120))
        controls = rng.uniform(-2, 2, n + 2) * amplitude
        if trial % 13 == 0:
            controls[:] = controls[0]
        if trial % 17 == 0:
            controls += 2**42 * amplitude
        targets = rng.uniform(-2, 2, n) * amplitude
        caps = [float(v) for v in np.exp2(rng.uniform(-60, 60, 3))]
        h = float(np.exp2(rng.uniform(-80, 80)))
        if trial % 2 == 0:
            clock = {"period": h}
            times = [i * F(h) for i in range(n)]
            counts["uniform_curves"] += 1
        else:
            stamps = np.cumsum(h * np.exp2(rng.uniform(-9, 9, n))) - h
            times = [F(float(x)) for x in stamps]
            clock = {"times": stamps}
            counts["irregular_curves"] += 1
        interior = check_curve(times, clock, controls, targets, caps)
        counts["interior_velocity_extrema"] += interior
        for quantity in ("error", QUANTITIES[trial % min(n - 1, 3)]):
            substeps = int(rng.integers(1, 5)) if quantity == "error" else 1
            counts["positive_lower_bounds"] += check_lower(
                rng, times, clock, targets, caps, amplitude * 0.001, substeps, quantity
            )
            counts["time_scale_checks"] += 1
    print(json.dumps({"seed": SEED, **counts}, sort_keys=True))


if __name__ == "__main__":
    main()
