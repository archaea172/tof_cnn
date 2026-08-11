from __future__ import annotations

import argparse
from pathlib import Path

from config_io import configured_path, load_pipeline_config
from evaluate import EvaluationConfig, evaluate_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a ToF pursuit checkpoint")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pipeline_config = load_pipeline_config(args.config)
    evaluation_values = dict(pipeline_config.get("evaluation", {}))
    if args.episodes is not None:
        evaluation_values["episodes"] = args.episodes
    if args.seed is not None:
        evaluation_values["seed"] = args.seed
    checkpoint = configured_path(
        pipeline_config, "checkpoint", args.checkpoint, "artifacts/model/best.pt"
    )
    output = configured_path(
        pipeline_config, "evaluation", args.output, "artifacts/evaluation"
    )
    summary = evaluate_checkpoint(
        checkpoint,
        output,
        EvaluationConfig(**evaluation_values),
        args.device or pipeline_config.get("training", {}).get("device", "auto"),
    )
    print(f"Pure Pursuit: {summary['oracle']['aggregate']}")
    print(f"CNN: {summary['learned']['aggregate']}")
    print(f"acceptance: {summary['acceptance']}")


if __name__ == "__main__":
    main()
