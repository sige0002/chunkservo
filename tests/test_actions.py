"""Policy adapter checks without requiring model frameworks or downloaded inputs."""

import numpy as np
import pytest

from chunkservo import Limits, Planner, joint_positions


def test_named_projection_moves_left_first_and_drops_both_grippers():
    raw = np.arange(2 * 16, dtype=np.float32).reshape(1, 2, 16)
    joints = tuple(f"{side}_joint{i}" for side in ("left", "right") for i in range(7))
    source = (*joints[7:], "right_grip", *joints[:7], "left_grip")
    packet = {"action": raw, "prediction": {"ignored": True}}
    q = joint_positions(packet, key="action", names=source, axes=joints)
    assert q.shape == (2, 14)
    assert q.dtype == np.float64 and q.flags.c_contiguous
    expected = raw[0][:, [*range(8, 15), *range(7)]].copy()
    raw.fill(0)
    np.testing.assert_array_equal(q, expected)


def test_selection_preserves_single_row_single_axis_and_unwrapped_positions():
    for source in ([[725, 1]], np.array([[[725, 1]]])):
        np.testing.assert_array_equal(joint_positions(source, width=2, axes=[0]), [[725.0]])
    q = joint_positions(
        {"actions": [[-100, 0], [100, 1]]}, key="actions", width=2, axes=np.array([0])
    )
    np.testing.assert_array_equal(q, [[-100.0], [100.0]])


def test_explicit_key_picks_action_from_mixed_output_without_guessing():
    packet = {"action": [[1, 2]], "actions": [[3, 4]], "state": [[5, 6]]}
    for key, value in (("action", 1), ("actions", 3)):
        np.testing.assert_equal(joint_positions(packet, key=key, width=2, axes=range(1)), [[value]])
    for key in (None, "state.action", "", True):
        with pytest.raises(ValueError, match="key"):
            joint_positions(packet, key=key, width=2, axes=[0])
    with pytest.raises(ValueError, match="key"):
        joint_positions(packet["actions"], key="action", width=2, axes=[0])


@pytest.mark.parametrize(
    "bad",
    [
        np.zeros(3),
        np.zeros((0, 3)),
        np.zeros((2, 8, 3)),
        np.zeros((8, 1, 3)),
        np.zeros((1, 8, 1, 3)),
        np.zeros((1, 4)),
        np.zeros((2, 3), complex),
        [[0, 1, True]],
        [[0.0, 1.0, np.nan]],
        [[np.inf, 1, 0]],
        [[1, "2", 3]],
        [[0], [0, 1, 2]],
        np.ma.array([[1, 2, 3]], mask=[[False, True, False]]),
        [np.ma.array([1, 2, 3], mask=[False, True, False])],
        [[1, np.timedelta64(1, "s"), 0]],
        None,
    ],
)
def test_invalid_chunk_rejected_even_if_bad_column_is_excluded(bad):
    with pytest.raises(ValueError):
        joint_positions(bad, width=3, axes=[0])


@pytest.mark.parametrize(
    "axes",
    [
        [],
        [0, 0],
        [False],
        [np.bool_(True)],
        [np.timedelta64(1, "s")],
        [-1],
        [2],
        [1.0],
        ["1"],
        {0, 1},
        "x",
        np.array([[1]]),
    ],
)
def test_index_selector_catches_order_and_type_errors(axes):
    with pytest.raises(ValueError):
        joint_positions([[0.1, 0.2]], width=2, axes=axes)


@pytest.mark.parametrize(
    "schema",
    [
        {},
        {"width": True},
        {"width": np.timedelta64(2, "s")},
        {"width": 2.0},
        {"width": 0},
        {"width": 2, "names": ["x", "y"]},
        {"names": ["x", "x"]},
        {"names": ["x", " "]},
        {"names": ["x", 3]},
    ],
)
def test_one_unambiguous_schema_is_required(schema):
    with pytest.raises(ValueError):
        joint_positions([[0.1, 0.2]], axes=["x"], **schema)


def test_named_selectors_reject_unknown_duplicates_and_width_changes():
    for axes in (["unused"], ["x", "x"], [0]):
        with pytest.raises(ValueError):
            joint_positions([[0.1, 0.2]], names=["x", "y"], axes=axes)
    with pytest.raises(ValueError):
        joint_positions([[0, 0.1, 0.2]], names=["x", "y"], axes=["x"])


def test_tensor_protocol_without_a_torch_dependency():
    class Tensor:
        def __init__(self):
            self.calls = []

        def detach(self):
            self.calls.append("detach")
            return self

        def cpu(self):
            self.calls.append("cpu")
            return self

        def tolist(self):
            self.calls.append("tolist")
            return [[[1, 2], [3, 4]]]

    tensor = Tensor()
    result = joint_positions(tensor, width=2, axes=[1, 0])
    assert tensor.calls == ["detach", "cpu", "tolist"]
    np.testing.assert_equal(result, [[2, 1], [4, 3]])


def test_real_torch_cpu_when_available():
    torch = pytest.importorskip("torch")
    for dtype in (torch.float32, torch.bfloat16):
        values = torch.arange(18, dtype=dtype).reshape(1, 3, 6).requires_grad_()
        q = joint_positions(values, width=6, axes=range(5))
        np.testing.assert_equal(q, np.arange(18).reshape(3, 6)[:, :5])
        assert values.requires_grad
        with torch.no_grad():
            values.zero_()
        np.testing.assert_equal(q, np.arange(18).reshape(3, 6)[:, :5])
    with pytest.raises(ValueError):
        joint_positions(torch.ones((1, 3, 6), dtype=torch.bool), width=6, axes=[0])


def test_adapter_keeps_timing_and_gives_the_same_plan_as_manual_slicing():
    raw = np.zeros((1, 31, 3))
    raw[0, :, 0] = np.arange(31) % 2
    raw[0, :, 1:] = np.linspace([0, 0], [0.2, -0.1], 31)
    reference = raw[0][:, [2, 1]]
    actual = joint_positions({"actions": raw}, key="actions", width=3, axes=[2, 1])
    before = Planner([0, 0], Limits(2.0, 12.0, 160.0), terminal="target", knot_dt=0.02)
    after = Planner([0, 0], Limits(2.0, 12.0, 160.0), terminal="target", knot_dt=0.02)
    for planner, packet in ((before, reference), (after, actual)):
        update = planner.submit(packet, observed_at=0.2, now=0.3, period=0.02)
        assert update.accepted and update.skipped == 5 and update.used == 26
        assert planner.sample(0.8).holding
    np.testing.assert_array_equal(before.plan.controls, after.plan.controls)
    retained = after.plan
    with pytest.raises(ValueError):
        joint_positions(raw[0, :, :2], width=3, axes=[2, 1])
    assert after.plan is retained
