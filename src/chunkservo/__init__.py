"""Clock-aware, bounded joint-reference splines for action chunks."""

from pathlib import Path

from .actions import joint_positions
from .planner import Candidate, Planner, Update
from .replay import Timeline
from .spline import Envelope, Limits, Plan, Reference


def get_include() -> str:
    """Directory containing the dependency-free C++17 sampler header."""
    return str(Path(__file__).resolve().parent / "include")


__all__ = [
    "Candidate",
    "Envelope",
    "Limits",
    "Plan",
    "Planner",
    "Reference",
    "Timeline",
    "Update",
    "get_include",
    "joint_positions",
]
