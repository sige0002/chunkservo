"""Cross-check the C++17 sampler against the public Python API."""

from __future__ import annotations

import io
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose

from chunkservo import Limits, Planner, get_include

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def binary(tmp_path_factory):
    cxx = os.environ.get("CXX", "c++")
    if not shutil.which(cxx):
        pytest.skip("C++17 compiler required for native checks")
    dest = tmp_path_factory.mktemp("cpp") / "sample"
    subprocess.run(
        [
            cxx,
            "-std=c++17",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
            get_include(),
            str(ROOT / "examples/sample.cpp"),
            "-o",
            str(dest),
        ],
        check=True,
    )
    return dest


def run(binary, p, t):
    text = f"{p.origin} {p.knot_dt} {p.first} {p.controls.size}\n"
    text += " ".join(map(str, p.controls.flat)) + "\n" + " ".join(map(str, t))
    out = subprocess.run([str(binary)], text=True, input=text, check=True, capture_output=True)
    return np.loadtxt(io.StringIO(out.stdout))


def test_native_agrees_on_knots_after_splice_and_while_holding(binary):
    rng = np.random.default_rng(500)
    for origin in [0.0, 12345.123]:
        planner = Planner([0.0, 0.0], Limits(2.0, 10.0, 135.0), start_time=origin)
        t = origin + np.linspace(0.0, 10.0, 10)
        assert_allclose(run(binary, planner.plan, t)[:, -1], 1.0)
        for index in range(8):
            obs = origin + 0.12 * index
            now = obs + 0.065
            u = planner.submit(
                rng.normal(size=(20, 2)), observed_at=obs, now=now, period=0.05, lead=0.005
            )
            assert u.accepted
            p = planner.plan
            ts = [
                p.start,
                u.splice,
                p.rest_at,
                p.rest_at + 1.0,
                *rng.uniform(p.start, p.rest_at, 100),
            ]
            ts.extend(
                p.origin + (p.first + i) / (1.0 / p.knot_dt) for i in range(len(p.controls) - 2)
            )
            values = []
            for t in ts:
                r = p.sample(t)
                values.append([*r.q, *r.v, *r.a, *r.jerk, float(r.holding)])
            assert_allclose(run(binary, p, ts), values, atol=1e-10)


@pytest.mark.parametrize(
    ("payload", "code"),
    [
        ("0 .1 0 6 0 0 0 0 1 0 1", 1),  # terminal controls differ
        ("0 .1 0 6 0 0 0 0 0 0 -1", 2),  # pre-start query
        ("0 .1 -1 6 0 0 0 0 0 0 1", 1),
        ("0 .1 0 3 0 0 0 1", 1),
        ("0 0 0 6 0 0 0 0 0 0 1", 1),
    ],
)
def test_native_rejects_invalid_data(binary, payload, code):
    result = subprocess.run([str(binary)], input=payload, text=True)
    assert result.returncode == code
