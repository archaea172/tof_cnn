from pathlib import Path
import json

import onnx
import numpy as np
import torch

from dataset import DatasetConfig, generate_dataset
from evaluate import EvaluationConfig, evaluate_checkpoint
from model import TrainingConfig, train_model
from onnx_export import OnnxLearnedController
from simulation import SimulationConfig


def test_generate_train_evaluate_pipeline_is_reproducible(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "dataset"
    generate_dataset(
        dataset_dir,
        DatasetConfig(episodes=3, seed=42),
        SimulationConfig(episode_seconds=1.0),
    )
    training_config = TrainingConfig(
        epochs=1, batch_size=16, seed=42, device="cpu"
    )
    first_dir = tmp_path / "first_model"
    second_dir = tmp_path / "second_model"
    train_model(dataset_dir, first_dir, training_config)
    train_model(dataset_dir, second_dir, training_config)

    first = torch.load(first_dir / "best.pt", map_location="cpu", weights_only=False)
    second = torch.load(second_dir / "best.pt", map_location="cpu", weights_only=False)
    for name, tensor in first["model_state"].items():
        torch.testing.assert_close(tensor, second["model_state"][name], rtol=0, atol=0)

    first_onnx = json.loads(
        (first_dir / "onnx" / "onnx_manifest.json").read_text()
    )
    second_onnx = json.loads(
        (second_dir / "onnx" / "onnx_manifest.json").read_text()
    )
    for model_name in ("reference_float", "stm32n6_float", "stm32n6_int8_qdq"):
        assert (
            first_onnx["models"][model_name]["sha256"]
            == second_onnx["models"][model_name]["sha256"]
        )
    assert all(
        first_onnx["validation"]["acceptance"][key]
        for key in (
            "float_matches_pytorch_at_1e_5",
            "int8_linear_added_mae_at_most_0_005",
            "int8_angular_added_mae_at_most_0_01",
        )
    )
    quantized = onnx.load(first_dir / "onnx" / "controller_n6_int8_qdq.onnx")
    node_types = {node.op_type for node in quantized.graph.node}
    assert {"QuantizeLinear", "DequantizeLinear"}.issubset(node_types)
    onnx_controller = OnnxLearnedController(
        first_dir / "onnx" / "controller_n6_int8_qdq.onnx",
        SimulationConfig(episode_seconds=1.0),
    )
    np.testing.assert_allclose(
        onnx_controller.command(np.full((8, 8), np.nan)).as_array(), (0.0, 0.0)
    )
    np.testing.assert_allclose(
        onnx_controller.command(np.full((8, 8), 0.1)).as_array(), (-0.2, 0.0)
    )

    evaluation_dir = tmp_path / "evaluation"
    summary = evaluate_checkpoint(
        first_dir / "best.pt",
        evaluation_dir,
        EvaluationConfig(episodes=1, seed=100),
        device="cpu",
    )
    assert summary["oracle"]["aggregate"]["episodes"] == 1
    assert summary["learned"]["aggregate"]["episodes"] == 1
    assert (evaluation_dir / "evaluation.json").is_file()
    assert (evaluation_dir / "comparison.png").is_file()
