from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Literal

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from model import LearnedController, load_controller
from simulation import PursuitCommand, PursuitSimulation, SimulationConfig


@dataclass(frozen=True)
class EvaluationConfig:
    episodes: int = 30
    seed: int = 50_000
    distance_tolerance: float = 0.10


def run_episode(
    seed: int,
    simulation_config: SimulationConfig,
    mode: Literal["oracle", "learned"],
    controller: LearnedController | None = None,
    distance_tolerance: float = 0.10,
) -> dict[str, Any]:
    simulation = PursuitSimulation(
        seed=seed, config=simulation_config, noisy_tof=True
    )
    observation = simulation.reset()
    if controller is not None:
        controller.reset()
    distance_errors: list[float] = []
    command_errors: list[np.ndarray] = []

    while not simulation.terminated:
        oracle = observation.command
        if mode == "oracle":
            command = oracle
        else:
            assert controller is not None
            command = controller.command(observation.tof.distances)
        distance_errors.append(
            abs(observation.surface_distance - simulation_config.standoff_distance)
        )
        command_errors.append(command.as_array() - oracle.as_array())
        observation = simulation.step(command)

    errors = np.asarray(command_errors)
    distance_error_array = np.asarray(distance_errors)
    completed = simulation.step_count >= simulation_config.max_episode_steps
    lost_target = simulation.lost_steps >= simulation.config.lost_timeout_steps
    success = completed and not observation.collision and not lost_target
    return {
        "seed": seed,
        "steps": simulation.step_count,
        "duration_seconds": float(simulation.data.time),
        "success": success,
        "collision": bool(observation.collision),
        "lost_target": lost_target,
        "mean_distance_abs_error_m": float(np.mean(distance_error_array)),
        "tracking_time_ratio": float(
            np.mean(distance_error_array <= distance_tolerance)
        ),
        "linear_command_mae_m_s": float(np.mean(np.abs(errors[:, 0]))),
        "angular_command_mae_rad_s": float(np.mean(np.abs(errors[:, 1]))),
    }


def _aggregate(episodes: list[dict[str, Any]]) -> dict[str, float | int]:
    return {
        "episodes": len(episodes),
        "success_rate": float(np.mean([episode["success"] for episode in episodes])),
        "collision_rate": float(
            np.mean([episode["collision"] for episode in episodes])
        ),
        "lost_target_rate": float(
            np.mean([episode["lost_target"] for episode in episodes])
        ),
        "mean_distance_abs_error_m": float(
            np.mean([episode["mean_distance_abs_error_m"] for episode in episodes])
        ),
        "mean_tracking_time_ratio": float(
            np.mean([episode["tracking_time_ratio"] for episode in episodes])
        ),
        "linear_command_mae_m_s": float(
            np.mean([episode["linear_command_mae_m_s"] for episode in episodes])
        ),
        "angular_command_mae_rad_s": float(
            np.mean([episode["angular_command_mae_rad_s"] for episode in episodes])
        ),
    }


def _plot_comparison(summary: dict[str, Any], path: Path) -> None:
    metrics = (
        ("success_rate", "Success rate"),
        ("mean_tracking_time_ratio", "Tracking time ratio"),
        ("mean_distance_abs_error_m", "Distance MAE (m)"),
    )
    figure, axes = plt.subplots(1, 3, figsize=(10, 3.5), layout="constrained")
    for axis, (key, title) in zip(axes, metrics, strict=True):
        values = [summary[mode]["aggregate"][key] for mode in ("oracle", "learned")]
        axis.bar(("Pure Pursuit", "CNN"), values, color=("#3182bd", "#e6550d"))
        axis.set_title(title)
        if "rate" in key or "ratio" in key:
            axis.set_ylim(0.0, 1.0)
        axis.grid(axis="y", alpha=0.25)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def evaluate_checkpoint(
    checkpoint_path: Path,
    output_dir: Path,
    config: EvaluationConfig | None = None,
    device: str = "auto",
) -> dict[str, Any]:
    config = config or EvaluationConfig()
    model, simulation_config, torch_device = load_controller(checkpoint_path, device)
    controller = LearnedController(model, simulation_config, torch_device)
    seeds = [config.seed + index for index in range(config.episodes)]
    oracle_episodes = [
        run_episode(
            seed,
            simulation_config,
            "oracle",
            distance_tolerance=config.distance_tolerance,
        )
        for seed in seeds
    ]
    learned_episodes = [
        run_episode(
            seed,
            simulation_config,
            "learned",
            controller,
            config.distance_tolerance,
        )
        for seed in seeds
    ]
    summary: dict[str, Any] = {
        "checkpoint": str(checkpoint_path),
        "evaluation_config": {
            "episodes": config.episodes,
            "seed": config.seed,
            "distance_tolerance": config.distance_tolerance,
        },
        "oracle": {
            "aggregate": _aggregate(oracle_episodes),
            "episodes": oracle_episodes,
        },
        "learned": {
            "aggregate": _aggregate(learned_episodes),
            "episodes": learned_episodes,
        },
    }
    learned = summary["learned"]["aggregate"]
    summary["acceptance"] = {
        "success_rate_at_least_0_8": learned["success_rate"] >= 0.8,
        "distance_mae_at_most_0_1_m": learned["mean_distance_abs_error_m"] <= 0.1,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "evaluation.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    _plot_comparison(summary, output_dir / "comparison.png")
    return summary
