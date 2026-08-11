from __future__ import annotations

import argparse
from pathlib import Path

from config_io import configured_path, load_pipeline_config
from onnx_export import OnnxExportConfig, export_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export and quantize the ToF controller for STM32N6"
    )
    parser.add_argument("--config", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--opset", type=int)
    parser.add_argument("--calibration-samples", type=int)
    parser.add_argument("--validation-samples", type=int)
    parser.add_argument("--closed-loop-episodes", type=int)
    parser.add_argument("--closed-loop-seed", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--stedgeai-analyze", action="store_true")
    parser.add_argument("--stedgeai-profile")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pipeline_config = load_pipeline_config(args.config)
    export_values = dict(pipeline_config.get("onnx", {}))
    for argument, key in (
        (args.opset, "opset"),
        (args.calibration_samples, "calibration_samples"),
        (args.validation_samples, "validation_samples"),
        (args.closed_loop_episodes, "closed_loop_episodes"),
        (args.closed_loop_seed, "closed_loop_seed"),
        (args.seed, "seed"),
        (args.stedgeai_profile, "stedgeai_profile"),
    ):
        if argument is not None:
            export_values[key] = argument
    if args.stedgeai_analyze:
        export_values["run_stedgeai_analyze"] = True
    checkpoint = configured_path(
        pipeline_config, "checkpoint", args.checkpoint, "artifacts/model/best.pt"
    )
    dataset = configured_path(
        pipeline_config, "dataset", args.dataset, "artifacts/dataset"
    )
    output = configured_path(
        pipeline_config, "onnx", args.output, "artifacts/model/onnx"
    )
    manifest = export_checkpoint(
        checkpoint, dataset, output, OnnxExportConfig(**export_values)
    )
    validation = manifest["validation"]
    print(f"ONNX artifacts: {output}")
    print(f"float parity: {validation['acceptance']['float_matches_pytorch_at_1e_5']}")
    print(f"INT8 added MAE: {validation['int8_added_mae']}")
    print(f"acceptance: {validation['acceptance']}")
    print(f"ST Edge AI: {manifest['stedgeai']['status']}")


if __name__ == "__main__":
    main()
