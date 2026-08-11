import math

import numpy as np
import pytest

from simulation import (
    PursuitCommand,
    PursuitSimulation,
    SimulationConfig,
    command_to_wheel_speeds,
    pure_pursuit_command,
)


def test_command_to_wheel_speeds_for_straight_and_turn() -> None:
    straight = command_to_wheel_speeds(PursuitCommand(0.22, 0.0), 0.055, 0.28)
    np.testing.assert_allclose(straight, (-4.0, -4.0))

    left_turn = command_to_wheel_speeds(PursuitCommand(0.2, 1.0), 0.05, 0.20)
    assert left_turn[1] < left_turn[0] < 0.0


def test_pure_pursuit_straight_turn_stop_and_saturation() -> None:
    config = SimulationConfig()
    straight = pure_pursuit_command(np.asarray((1.0, 0.0)), 0.8, config)
    assert straight.linear == config.max_linear_speed
    assert straight.angular == 0.0

    left = pure_pursuit_command(np.asarray((0.3, 1.0)), 1.0, config)
    assert left.angular > 0.0
    assert left.angular <= config.max_angular_speed

    stand_off = pure_pursuit_command(np.asarray((0.5, 0.0)), 0.3, config)
    assert stand_off.linear == pytest.approx(0.0)
    assert stand_off.angular == pytest.approx(0.0)

    behind = pure_pursuit_command(np.asarray((-1.0, 0.2)), 0.8, config)
    assert behind == PursuitCommand(0.0, 0.0)


def test_oracle_episode_keeps_target_and_approaches_standoff() -> None:
    config = SimulationConfig(episode_seconds=8.0)
    simulation = PursuitSimulation(seed=11, config=config, noisy_tof=False)
    observation = simulation.reset()
    initial_error = abs(observation.surface_distance - config.standoff_distance)
    while not simulation.terminated:
        observation = simulation.step(observation.command)

    assert not observation.collision
    assert simulation.lost_steps < config.lost_timeout_steps
    assert simulation.step_count == config.max_episode_steps
    assert abs(observation.surface_distance - config.standoff_distance) < initial_error
    assert math.isfinite(observation.surface_distance)
