"""Inspect, blend and plan joint references for action chunks."""

from pathlib import Path

from .actions import decode_actions, joint_positions
from .certificates import verify_bound, verify_time_scale
from .check import check_report
from .compare import DelayComparison
from .construct import checked_spline, verify_curve
from .handoff import Handoff, HandoffStats, handoff, refine_handoff
from .planner import Candidate, Planner, Update
from .replay import Timeline
from .requirements import motion_requirements
from .spline import Envelope, Limits, Plan, Reference


def get_include() -> str:
    """Directory containing the dependency-free C++17 sampler header."""
    return str(Path(__file__).resolve().parent / "include")


__all__ = [
    "Candidate",
    "DelayComparison",
    "Envelope",
    "Handoff",
    "HandoffStats",
    "Limits",
    "Plan",
    "Planner",
    "Reference",
    "Timeline",
    "Update",
    "check_report",
    "checked_spline",
    "decode_actions",
    "get_include",
    "handoff",
    "joint_positions",
    "motion_requirements",
    "refine_handoff",
    "verify_bound",
    "verify_curve",
    "verify_time_scale",
]
