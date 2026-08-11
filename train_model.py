from __future__ import annotations

import argparse
from pathlib import Path

from config_io import configured_path, load_pipeline_config
from model import TrainingConfig, train_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the ToF pursuit CNN")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pipeline_config = load_pipeline_config(args.config)
    training_values = dict(pipeline_config.get("training", {}))
    for argument, key in (
        (args.epochs, "epochs"),
        (args.batch_size, "batch_size"),
        (args.learning_rate, "learning_rate"),
        (args.seed, "seed"),
        (args.device, "device"),
    ):
        if argument is not None:
            training_values[key] = argument
    dataset_dir = configured_path(
        pipeline_config, "dataset", args.dataset, "artifacts/dataset"
    )
    output_dir = configured_path(
        pipeline_config, "model", args.output, "artifacts/model"
    )
    summary = train_model(
        dataset_dir,
        output_dir,
        TrainingConfig(**training_values),
    )
    print(f"best validation loss: {summary['best_validation_loss']:.6f}")
    print(f"beats zero baseline: {summary['beats_zero_baseline']}")
    print(f"test metrics: {summary['test']}")


if __name__ == "__main__":
    main()
