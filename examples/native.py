"""Emit a two-axis spline and sample times for examples/sample.cpp."""

import numpy as np

from chunkservo import Limits, Planner

p = Planner([0.0, 0.0], Limits(1.5, 8.0, 80.0))
t = np.arange(16) * 0.05
u = p.submit(np.column_stack((t, -t)), observed_at=0.0, now=0.024, period=0.05)
assert u.accepted, u.reason
s = p.plan
print(s.origin, s.knot_dt, s.first, s.controls.size)
print(*s.controls.ravel())
print(*np.arange(0.024, 0.8, 0.008))
