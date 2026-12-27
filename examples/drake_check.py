"""Matched fixed-clock control using Drake's B-spline basis and mathematical program."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from multi_robot import ACCELERATION, JERK, VELOCITY, read
from pydrake.planning import KinematicTrajectoryOptimization
from pydrake.solvers import ClarabelSolver
from pydrake.trajectories import BsplineTrajectory
from verify_requirements import TABLES

from chunkservo import Limits, verify_curve


def model(n, period, caps, unit):
    duration = (n - 1) * period
    opt = KinematicTrajectoryOptimization(1, n + 2, 4, duration)
    opt.AddDurationConstraint(duration, duration)
    prog = opt.get_mutable_prog()
    c = opt.control_points()[0]
    b = opt.basis()
    assert len(b.knots()) == n + 6
    grid = np.asarray(b.knots()[3:-3])
    np.testing.assert_allclose(grid, np.linspace(0, 1, n))
    path = BsplineTrajectory(b, [np.zeros((1, 1))] * (n + 2))
    # At a fixed duration, bounding the derivative control points as in
    # AddVelocityBounds, AddAccelerationBounds and AddJerkBounds is linear.
    for order, cap in enumerate(caps, 1):
        d = path.AsLinearInControlPoints(order).T.tocsc() / (n - 1) ** order
        rhs = np.full(d.shape[0], cap * period**order / unit)
        prog.AddLinearConstraint(d, -rhs, rhs, c)
    sample = sp.csr_matrix(np.array([b.EvaluateLinearInControlPoints(s).reshape(-1) for s in grid]))
    slack = prog.NewContinuousVariables(1, "slack")
    prog.AddLinearCost(slack[0])
    matrix = sp.hstack([sp.vstack([sample, -sample]), -np.ones((2 * n, 1))], format="csc")
    lower = np.full(2 * n, -np.inf)
    bound = prog.AddLinearConstraint(matrix, lower, np.zeros(2 * n), np.r_[c, slack])
    solver = ClarabelSolver()

    def fit(y):
        base = (y.max() + y.min()) / 2
        value = (y - base) / unit
        bound.evaluator().UpdateUpperBound(np.r_[value, -value])
        result = solver.Solve(prog)
        if not result.is_success():
            raise RuntimeError(str(result.get_solution_result()))
        x = result.GetSolution(c)
        error = np.max(abs(sample @ x - value))
        np.testing.assert_allclose(error, result.get_optimal_cost(), rtol=1e-6, atol=1e-6)
        return x * unit + base, error * unit

    return fit


def extend(c):
    # Convert the two exterior control points at each clamped end into
    # controls on the extended uniform grid. Interior polynomial is unchanged.
    a = c.copy()
    for u, v in [(a, c), (a[::-1], c[::-1])]:
        u[1] = 1.5 * v[1] - 0.5 * v[2]
        u[0] = 6 * (v[0] - v[1]) + v[2]
    return a


def evaluate(source, i, raw, margin):
    q = raw[:, source.indices].astype(float)
    period = 1 / source.fps
    unit = 0.01 * source.scale
    caps = np.array([VELOCITY, ACCELERATION, JERK]) * source.scale
    solver = model(len(q), period, caps * (1 - margin), unit)
    answer = [solver(axis) for axis in q.T]
    controls = extend(np.column_stack([v[0] for v in answer]))
    error = max(v[1] for v in answer)
    # Independent of the optimization. Include small numeric residuals in the
    # reported error and time factor. The solver is not an infeasibility proof.
    curve = dict(kind="cubic_bspline", controls=controls)
    checked = verify_curve(
        q, curve, limits=Limits(*caps), period=period, tolerance=error + 1e-6 * (unit + error)
    )
    exact_error = max(checked["error"])
    np.testing.assert_allclose(error, exact_error, rtol=1e-6, atol=1e-6 * unit)
    return dict(
        source=source.name,
        episode=i,
        rows=len(q),
        axes=q.shape[1],
        tolerance=unit,
        error=exact_error,
        time_scale=checked["time_scale"],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--local", type=Path)
    p.add_argument("--source", choices=[s.name for s in TABLES])
    p.add_argument("--episode", type=int)
    p.add_argument(
        "--margin", type=float, default=0.0, help="fraction to reserve on each derivative cap"
    )
    args = p.parse_args()
    if not 0 <= args.margin < 1:
        p.error("margin must be in [0, 1)")
    writer = None
    for source in TABLES:
        if args.source and args.source != source.name:
            continue
        _, episodes = read(source, args.local)
        for i, raw in enumerate(episodes):
            if args.episode is not None and i != args.episode:
                continue
            row = evaluate(source, i, raw, args.margin)
            if writer is None:
                writer = csv.DictWriter(sys.stdout, list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            sys.stdout.flush()


if __name__ == "__main__":
    main()
