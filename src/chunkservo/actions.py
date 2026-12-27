"""Select absolute joint coordinates from one postprocessed policy prediction."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from numbers import Integral

import numpy as np
from numpy.typing import NDArray

from .spline import _array


def _ordered(values: object, label: str) -> tuple:
    if (
        isinstance(values, (str, bytes, bytearray))
        or not isinstance(values, (Sequence, np.ndarray))
        or (isinstance(values, np.ndarray) and values.ndim != 1)
        or not len(values)
    ):
        raise ValueError(f"{label} must be a nonempty ordered sequence")
    return tuple(values)


def _index(value: object) -> bool:
    return isinstance(value, Integral) and not isinstance(value, (bool, np.timedelta64))


def _check_values(values: object, rank: int = 0) -> None:
    # Converting a list of masked arrays with np.asarray silently loses
    # the masks, and NumPy timedelta scalars count as real numbers.
    if np.ma.isMaskedArray(values) or isinstance(values, np.timedelta64):
        raise ValueError("resolve masks and time deltas before selecting joint positions")
    if isinstance(values, (tuple, list)):
        if rank >= 3:
            raise ValueError("expected a matrix or a singleton batch of matrices")
        for item in values:
            _check_values(item, rank + 1)


def _names(values: object, label: str) -> tuple[str, ...]:
    names = _ordered(values, label)
    if any(not isinstance(name, str) or not name.strip() for name in names):
        raise ValueError(f"{label} must contain nonempty names")
    if len(set(names)) != len(names):
        raise ValueError(f"{label} must contain distinct names")
    return names


def joint_positions(
    output: object,
    *,
    axes: Sequence[int] | Sequence[str] | np.ndarray,
    width: int | None = None,
    names: Sequence[str] | None = None,
    key: str | None = None,
) -> NDArray[np.float64]:
    """Copy one absolute joint prediction into planner order, preserving every row.

    Supply either zero-based axes and the expected source width or named
    axes and the full ordered source names. Mappings require an explicit
    key. Accept (T, D) and (1, T, D), including torch tensors.

    The caller must first apply the policy's own output transforms. No
    denormalization, delta integration, unit conversion or clock adjustment
    occurs here. Exclude discrete commands and non-joint coordinates.
    """
    if (width is None) == (names is None):
        raise ValueError("provide either width with column indices or names with joint names")
    if names is not None:
        source = _names(names, "names")
        wanted = _names(axes, "axes")
        lookup = {name: i for i, name in enumerate(source)}
        for name in wanted:
            if name not in lookup:
                raise ValueError(f"unknown joint name: {name}")
        columns = tuple(lookup[name] for name in wanted)
        width = len(source)
    else:
        if width is None or not _index(width) or width < 1:
            raise ValueError("width must be a positive integer")
        columns = _ordered(axes, "axes")
        if any(not _index(i) or not 0 <= i < width for i in columns):
            raise ValueError(f"axes must be integer indices in [0, {width})")
        if len(set(columns)) != len(columns):
            raise ValueError("axes must be distinct")

    if isinstance(output, Mapping):
        if not isinstance(key, str) or not key.strip() or key not in output:
            raise ValueError("mapping output needs an explicit, existing action key")
        output = output[key]
    elif key is not None:
        raise ValueError("key is only valid for a mapping output")

    detach = getattr(output, "detach", None)
    if callable(detach):
        # Keep torch optional. A detached CPU view avoids converting each
        # scalar through Python. bfloat16 may require the list fallback.
        try:
            cpu = detach().cpu()
            try:
                output = cpu.numpy()
            except (AttributeError, TypeError):
                output = cpu.tolist()
        except (AttributeError, RuntimeError, TypeError) as exc:
            raise ValueError("expected a dense tensor transferable to the CPU") from exc
    _check_values(output)
    chunk = _array(output, "action chunk")
    if chunk.ndim == 3 and chunk.shape[0] == 1:
        chunk = chunk[0]
    if chunk.ndim != 2 or not len(chunk) or chunk.shape[1] != width:
        raise ValueError(f"expected (T, {width}) or (1, T, {width}) with T > 0")
    return np.take(chunk, columns, axis=1)
