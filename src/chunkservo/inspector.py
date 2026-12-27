"""Render a self-contained, read-only position requirements report."""

from __future__ import annotations

import json
from pathlib import Path


def write_requirements(path, result, times, positions):
    """Embed time and joint values without embedding the input path."""
    payload = dict(report=result, times=times.tolist(), positions=positions.T.tolist())
    if "curve" in result:
        import numpy as np
        from scipy.interpolate import BSpline

        from .construct import _extend

        ticks = times if result["period"] is None else np.arange(len(times), dtype=float)
        spl = BSpline(_extend(ticks), result["curve"]["controls"], 3, extrapolate=False)
        payload["fit"] = dict(
            q=spl(ticks).T.tolist(),
            v=(spl(ticks, 1) / (result["period"] or 1)).T.tolist(),
        )
    data = json.dumps(payload, allow_nan=False, ensure_ascii=True, separators=(",", ":"))
    template = Path(__file__).with_name("requirements.html").read_text(encoding="utf-8")
    output = template.replace("<!--PAYLOAD-->", data.replace("<", r"\u003c"))
    with Path(path).open("x", encoding="utf-8") as f:
        f.write(output)
