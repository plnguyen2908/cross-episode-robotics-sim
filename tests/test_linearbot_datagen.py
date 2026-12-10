"""Integration checks for semantics that differ despite identical initial scenes."""

import os

import numpy as np
import pytest

from cross_episode_sim.linearbot.families import make_episode


@pytest.fixture
def robot_dir():
    if not (directory := os.getenv("CES_LINEARBOT_DIR")):
        pytest.skip("Set CES_LINEARBOT_DIR to run the LinearBot physics checks")
    return directory


def test_distribution_and_restocking_plan_different_deliveries(robot_dir):
    from cross_episode_sim.linearbot.execution import StationSkills

    programs = []
    starts = []
    for family in ("distribution", "restocking"):
        sim = StationSkills(make_episode(family, 1, quantity=2), robot_dir)
        starts.append(sim.d.qpos.copy())
        programs.append([s["arguments"]["destination"] for s in sim.plan()])
        assert not sim.score()
    np.testing.assert_array_equal(*starts)
    assert programs == [["desk_a", "desk_a", "desk_b", "desk_b"], ["desk_a", "desk_b", "desk_b"]]


def test_cleaning_requires_brush_contact_and_physical_removal(robot_dir):
    from cross_episode_sim.linearbot.execution import StationSkills

    sim = StationSkills(make_episode("cleaning", 0), robot_dir)
    assert not sim.score()
    sim.execute()
    assert sim.score()
    sim.brushed.clear()
    assert not sim.score()
