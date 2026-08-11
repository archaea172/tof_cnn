from __future__ import annotations

import argparse
from pathlib import Path

from config_io import configured_path, load_pipeline_config
from dataset import DatasetConfig, generate_dataset
from simulation import SimulationConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate synchronized MuJoCo ToF data")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--seconds", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pipeline_config = load_pipeline_config(args.config)
    dataset_values = dict(pipeline_config.get("dataset", {}))
    simulation_values = dict(pipeline_config.get("simulation", {}))
    if args.episodes is not None:
        dataset_values["episodes"] = args.episodes
    if args.seed is not None:
        dataset_values["seed"] = args.seed
    if args.seconds is not None:
        simulation_values["episode_seconds"] = args.seconds
    output = configured_path(
        pipeline_config, "dataset", args.output, "artifacts/dataset"
    )
    manifest = generate_dataset(
        output,
        DatasetConfig(**dataset_values),
        SimulationConfig(**simulation_values),
        overwrite=args.overwrite,
    )
    print(f"dataset: {output}")
    for split, count in manifest["split_samples"].items():
        print(f"  {split}: {count} samples")


if __name__ == "__main__":
    main()
