from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from simulation import PursuitCommand, PursuitSimulation, SimulationConfig


@dataclass(frozen=True)
class DatasetConfig:
    episodes: int = 200
    history_frames: int = 4
    seed: int = 2026
    train_fraction: float = 0.70
    validation_fraction: float = 0.15
    command_linear_noise_std: float = 0.02
    command_angular_noise_std: float = 0.05

    def __post_init__(self) -> None:
        if self.episodes < 3:
            raise ValueError("episodes must be at least three")
        if self.history_frames < 1:
            raise ValueError("history_frames must be positive")
        if self.train_fraction <= 0.0 or self.validation_fraction <= 0.0:
            raise ValueError("split fractions must be positive")
        if self.train_fraction + self.validation_fraction >= 1.0:
            raise ValueError("train and validation fractions must sum to less than one")


def episode_splits(config: DatasetConfig) -> dict[int, str]:
    rng = np.random.default_rng(config.seed)
    shuffled = rng.permutation(config.episodes)
    train_count = max(1, round(config.episodes * config.train_fraction))
    validation_count = max(1, round(config.episodes * config.validation_fraction))
    if train_count + validation_count > config.episodes - 1:
        train_count = config.episodes - validation_count - 1
    result: dict[int, str] = {}
    for rank, episode_id in enumerate(shuffled):
        if rank < train_count:
            split = "train"
        elif rank < train_count + validation_count:
            split = "validation"
        else:
            split = "test"
        result[int(episode_id)] = split
    return result


def _empty_episode(history_frames: int) -> dict[str, NDArray[Any]]:
    return {
        "tof": np.empty((0, history_frames, 8, 8), dtype=np.float32),
        "valid": np.empty((0, history_frames, 8, 8), dtype=np.bool_),
        "command": np.empty((0, 2), dtype=np.float32),
        "time": np.empty((0,), dtype=np.float64),
        "robot_pose": np.empty((0, 3), dtype=np.float64),
        "box_pose": np.empty((0, 3), dtype=np.float64),
        "target_relative": np.empty((0, 2), dtype=np.float32),
        "surface_distance": np.empty((0,), dtype=np.float32),
    }


def collect_episode(
    episode_id: int,
    dataset_config: DatasetConfig,
    simulation_config: SimulationConfig,
) -> tuple[dict[str, NDArray[Any]], dict[str, Any]]:
    episode_seed = dataset_config.seed + 10_000 + episode_id
    control_rng = np.random.default_rng(dataset_config.seed + 20_000 + episode_id)
    simulation = PursuitSimulation(
        seed=episode_seed, config=simulation_config, noisy_tof=True
    )
    observation = simulation.reset()
    history: deque[NDArray[np.float32]] = deque(
        maxlen=dataset_config.history_frames
    )
    records: dict[str, list[Any]] = {
        key: [] for key in _empty_episode(dataset_config.history_frames)
    }

    while not simulation.terminated:
        frame = observation.tof.distances.astype(np.float32)
        history.append(frame)
        if observation.target_visible:
            padded_history = [history[0]] * (
                dataset_config.history_frames - len(history)
            ) + list(history)
            stacked = np.stack(padded_history)
            records["tof"].append(stacked)
            records["valid"].append(np.isfinite(stacked))
            records["command"].append(observation.command.as_array())
            records["time"].append(observation.time)
            records["robot_pose"].append(observation.robot_pose.copy())
            records["box_pose"].append(observation.box_pose.copy())
            records["target_relative"].append(
                observation.target_relative.astype(np.float32)
            )
            records["surface_distance"].append(observation.surface_distance)

        teacher = observation.command
        perturbed = PursuitCommand(
            linear=float(
                np.clip(
                    teacher.linear
                    + control_rng.normal(0.0, dataset_config.command_linear_noise_std),
                    -0.20,
                    simulation_config.max_linear_speed,
                )
            ),
            angular=float(
                np.clip(
                    teacher.angular
                    + control_rng.normal(0.0, dataset_config.command_angular_noise_std),
                    -simulation_config.max_angular_speed,
                    simulation_config.max_angular_speed,
                )
            ),
        )
        observation = simulation.step(perturbed)

    if records["tof"]:
        arrays = {
            "tof": np.asarray(records["tof"], dtype=np.float32),
            "valid": np.asarray(records["valid"], dtype=np.bool_),
            "command": np.asarray(records["command"], dtype=np.float32),
            "time": np.asarray(records["time"], dtype=np.float64),
            "robot_pose": np.asarray(records["robot_pose"], dtype=np.float64),
            "box_pose": np.asarray(records["box_pose"], dtype=np.float64),
            "target_relative": np.asarray(
                records["target_relative"], dtype=np.float32
            ),
            "surface_distance": np.asarray(
                records["surface_distance"], dtype=np.float32
            ),
        }
    else:
        arrays = _empty_episode(dataset_config.history_frames)

    summary = {
        "episode_id": episode_id,
        "seed": episode_seed,
        "samples": int(arrays["tof"].shape[0]),
        "steps": simulation.step_count,
        "duration_seconds": float(simulation.data.time),
        "collision": bool(observation.collision),
        "lost_target": simulation.lost_steps >= simulation.config.lost_timeout_steps,
    }
    return arrays, summary


def generate_dataset(
    output_dir: Path,
    dataset_config: DatasetConfig | None = None,
    simulation_config: SimulationConfig | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    dataset_config = dataset_config or DatasetConfig()
    simulation_config = simulation_config or SimulationConfig()
    manifest_path = output_dir / "manifest.json"
    if manifest_path.exists() and not overwrite:
        raise FileExistsError(
            f"dataset already exists at {output_dir}; pass overwrite=True to replace files"
        )

    splits = episode_splits(dataset_config)
    for split in ("train", "validation", "test"):
        (output_dir / split).mkdir(parents=True, exist_ok=True)

    episodes: list[dict[str, Any]] = []
    for episode_id in range(dataset_config.episodes):
        arrays, summary = collect_episode(
            episode_id, dataset_config, simulation_config
        )
        split = splits[episode_id]
        relative_path = Path(split) / f"episode_{episode_id:05d}.npz"
        np.savez_compressed(output_dir / relative_path, **arrays)
        summary.update({"split": split, "file": str(relative_path)})
        episodes.append(summary)

    split_samples = {
        split: sum(
            episode["samples"] for episode in episodes if episode["split"] == split
        )
        for split in ("train", "validation", "test")
    }
    manifest: dict[str, Any] = {
        "format_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset_config": asdict(dataset_config),
        "simulation_config": simulation_config.to_dict(),
        "tof": {
            "rows": 8,
            "cols": 8,
            "diagonal_fov_deg": 65.0,
            "max_range_m": 4.0,
        },
        "split_samples": split_samples,
        "episodes": episodes,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest


def load_manifest(dataset_dir: Path) -> dict[str, Any]:
    return json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))


def load_split(
    dataset_dir: Path, split: str
) -> tuple[NDArray[np.float32], NDArray[np.bool_], NDArray[np.float32]]:
    manifest = load_manifest(dataset_dir)
    selected = [
        episode
        for episode in manifest["episodes"]
        if episode["split"] == split and episode["samples"] > 0
    ]
    if not selected:
        raise ValueError(f"split {split!r} contains no samples")
    tofs: list[NDArray[np.float32]] = []
    masks: list[NDArray[np.bool_]] = []
    commands: list[NDArray[np.float32]] = []
    for episode in selected:
        with np.load(dataset_dir / episode["file"]) as data:
            tofs.append(data["tof"])
            masks.append(data["valid"])
            commands.append(data["command"])
    return np.concatenate(tofs), np.concatenate(masks), np.concatenate(commands)
