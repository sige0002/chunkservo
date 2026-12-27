"""Read selected absolute targets from a local LeRobot v3 episode."""

from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

import numpy as np

from .actions import joint_positions
from .requirements import _window

_PATTERN = "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
_COLUMNS = (
    "episode_index",
    "data/chunk_index",
    "data/file_index",
    "dataset_from_index",
    "dataset_to_index",
    "length",
)


def _natural(value, label):
    if type(value) is not int or value < 0:
        raise ValueError(f"expected a nonnegative integer for {label}")
    return value


def _info(root):
    info = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))
    if not isinstance(info, dict) or info.get("codebase_version") not in ("v3.0", "v3.1"):
        raise ValueError("expected a local LeRobot v3 dataset")
    if info.get("data_path") != _PATTERN:
        raise ValueError("expected standard LeRobot v3 data paths")
    features = info.get("features")
    action = features.get("action") if isinstance(features, dict) else None
    if not isinstance(action, dict):
        raise ValueError("expected an action feature")
    names = action.get("names")
    if (
        not isinstance(names, list)
        or not names
        or not all(isinstance(v, str) and v.strip() and v.isprintable() for v in names)
        or len(set(names)) != len(names)
        or action.get("shape") != [len(names)]
    ):
        raise ValueError("expected a vector action with unique names")
    fps = info.get("fps")
    if type(fps) not in (float, int) or not 0 < float(fps) < float("inf"):
        raise ValueError("invalid episode fps")
    return names, fps


def _episode(root, pq, episode):
    rows = []
    for path in sorted((root / "meta" / "episodes").glob("chunk-*/file-*.parquet")):
        table = pq.read_table(
            path, columns=list(_COLUMNS), filters=[("episode_index", "=", episode)]
        )
        rows.extend(table.to_pylist())
    if len(rows) != 1:
        raise ValueError("expected exactly one metadata row for the episode")
    record = rows[0]
    for label in _COLUMNS:
        _natural(record[label], label)
    start = record["dataset_from_index"]
    n = record["length"]
    if record["dataset_to_index"] != start + n or n < 2:
        raise ValueError("invalid episode length or index range")
    path = root / _PATTERN.format(
        chunk_index=record["data/chunk_index"], file_index=record["data/file_index"]
    )
    table = pq.read_table(
        path,
        columns=["episode_index", "frame_index", "index", "timestamp", "action"],
        filters=[("episode_index", "=", episode)],
    )
    if len(table) != n:
        raise ValueError("episode row count disagrees with metadata")
    for label, offset in [("frame_index", 0), ("index", start), ("episode_index", episode)]:
        values = table[label].to_numpy()
        expected = np.full(n, offset) if label == "episode_index" else np.arange(n) + offset
        if values.dtype.kind not in "ui" or not np.array_equal(values, expected):
            raise ValueError(f"unexpected {label} in the episode")
    return table


def read_episode(root: Path, episode, axes, start, stop):
    names, fps = _info(root)
    if not axes:
        raise ValueError(
            "select absolute joint positions with --axis. Available names include "
            + ", ".join(names[:32])
        )
    _natural(episode, "--episode")
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ValueError("install chunkservo[tables] for local LeRobot data") from exc
    table = _episode(root, pq, episode)
    nominal = np.arange(len(table), dtype=float) / fps
    time = table["timestamp"].to_numpy()
    if time.dtype.kind != "f" or not np.isfinite(time).all() or not np.all(time[1:] > time[:-1]):
        raise ValueError("expected finite increasing frame timestamps")
    if not np.all(
        np.abs(time - nominal)
        <= np.maximum(2e-6, 2 * np.abs(np.spacing(nominal.astype(time.dtype))))
    ):
        raise ValueError("timestamps disagree with the nominal clock. Supply explicit times in CSV")
    frequency = Fraction(str(fps))
    left, right = _window(range(len(table)), start, stop, frequency)
    action = table["action"].slice(left, right - left)
    if not (
        pa.types.is_fixed_size_list(action.type)
        or pa.types.is_list(action.type)
        or pa.types.is_large_list(action.type)
    ) or not pa.types.is_floating(action.type.value_type):
        raise ValueError("expected floating-point action vectors")
    q = joint_positions(action.to_pylist(), axes=axes, names=names)
    source = dict(
        kind="lerobot",
        episode=episode,
        fps=fps,
        first_row=left,
        last_row=right - 1,
        first_index=int(table["index"][left].as_py()),
    )
    return list(axes), str(float(left / frequency)), q, dict(period=float(1 / frequency)), source
