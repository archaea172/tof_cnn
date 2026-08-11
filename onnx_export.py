from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from typing import Any, Iterator
import warnings

import numpy as np
from numpy.typing import NDArray
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process
import torch
from torch import Tensor, nn

from dataset import load_split
from model import (
    ToFControllerCNN,
    denormalize_commands,
    load_controller,
    preprocess_tof,
)
from simulation import PursuitCommand, PursuitSimulation, SimulationConfig


@dataclass(frozen=True)
class OnnxExportConfig:
    opset: int = 13
    calibration_samples: int = 512
    validation_samples: int = 0
    closed_loop_episodes: int = 30
    closed_loop_seed: int = 50_000
    seed: int = 2026
    run_stedgeai_analyze: bool = False
    stedgeai_profile: str | None = None

    def __post_init__(self) -> None:
        if self.opset < 13:
            raise ValueError("STM32N6 export requires ONNX opset 13 or newer")
        if self.calibration_samples <= 0:
            raise ValueError("calibration_samples must be positive")
        if self.validation_samples < 0:
            raise ValueError("validation_samples must be non-negative")
        if self.closed_loop_episodes < 0:
            raise ValueError("closed_loop_episodes must be non-negative")


class RawToFController(nn.Module):
    """Reference wrapper: raw ToF + validity mask to physical body velocities."""

    def __init__(self, model: ToFControllerCNN, config: SimulationConfig) -> None:
        super().__init__()
        self.model = model
        self.max_range = 4.0
        self.register_buffer(
            "output_scale",
            torch.tensor(
                (config.max_linear_speed, config.max_angular_speed),
                dtype=torch.float32,
            ),
        )
        self.max_linear_speed = config.max_linear_speed
        self.max_angular_speed = config.max_angular_speed

    def forward(self, tof: Tensor, valid: Tensor) -> Tensor:
        mask = valid > 0.5
        filled = torch.where(mask, tof, torch.full_like(tof, self.max_range))
        distances = torch.clamp(filled, 0.0, self.max_range) / self.max_range
        inputs = torch.cat((distances, mask.to(tof.dtype)), dim=1)
        physical = self.model(inputs) * self.output_scale
        linear = torch.clamp(
            physical[:, 0:1], -0.20, self.max_linear_speed
        )
        angular = torch.clamp(
            physical[:, 1:2],
            -self.max_angular_speed,
            self.max_angular_speed,
        )
        return torch.cat((linear, angular), dim=1)


class ArrayCalibrationReader(CalibrationDataReader):
    def __init__(self, inputs: NDArray[np.float32]) -> None:
        self.inputs = inputs
        self._iterator: Iterator[dict[str, NDArray[np.float32]]] | None = None

    def get_next(self) -> dict[str, NDArray[np.float32]] | None:
        if self._iterator is None:
            self._iterator = iter(
                {"input": sample[None].astype(np.float32)} for sample in self.inputs
            )
        return next(self._iterator, None)

    def rewind(self) -> None:
        self._iterator = None


class OnnxLearnedController:
    """Four-frame controller backed by the fixed-batch STM32N6 ONNX model."""

    def __init__(
        self, model_path: Path, simulation_config: SimulationConfig
    ) -> None:
        self.session = _session(model_path)
        self.simulation_config = simulation_config
        self.history: deque[NDArray[np.float32]] = deque(maxlen=4)

    def reset(self) -> None:
        self.history.clear()

    def command(self, distances: NDArray[np.float64]) -> PursuitCommand:
        frame = distances.astype(np.float32)
        valid_distances = frame[np.isfinite(frame)]
        if not valid_distances.size:
            self.history.clear()
            return PursuitCommand(0.0, 0.0)
        # A box closer than 0.20 m fills the 8x8 field of view and its lateral
        # center becomes unobservable.  Use a deterministic firmware-safe escape.
        if float(np.min(valid_distances)) < 0.20:
            return PursuitCommand(-0.20, 0.0)
        if not self.history:
            for _ in range(3):
                self.history.append(frame.copy())
        self.history.append(frame)
        stacked = np.stack(self.history)[None]
        inputs = preprocess_tof(stacked, np.isfinite(stacked))
        normalized = self.session.run(
            ["normalized_command"], {"input": inputs}
        )[0]
        command = denormalize_commands(normalized, self.simulation_config)[0]
        return PursuitCommand(
            linear=float(
                np.clip(
                    command[0], -0.20, self.simulation_config.max_linear_speed
                )
            ),
            angular=float(
                np.clip(
                    command[1],
                    -self.simulation_config.max_angular_speed,
                    self.simulation_config.max_angular_speed,
                )
            ),
        )


def _export_model(
    model: nn.Module,
    example_inputs: Tensor | tuple[Tensor, ...],
    output_path: Path,
    input_names: list[str],
    output_name: str,
    opset: int,
) -> None:
    model.eval()
    args = example_inputs if isinstance(example_inputs, tuple) else (example_inputs,)
    # The legacy exporter is intentional: the dynamo exporter in current PyTorch
    # emits opset 18 and cannot reliably downgrade this graph to STM32N6's opset 13.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        torch.onnx.export(
            model,
            args,
            output_path,
            input_names=input_names,
            output_names=[output_name],
            opset_version=opset,
            dynamo=False,
            external_data=False,
        )
    exported = onnx.load(output_path)
    onnx.checker.check_model(exported)
    versions = {entry.domain: entry.version for entry in exported.opset_import}
    if versions.get("", 0) != opset:
        raise RuntimeError(
            f"expected ONNX opset {opset}, got {versions.get('', 'missing')}"
        )


def _session(path: Path) -> ort.InferenceSession:
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def _keep_used_opset_imports(path: Path, opset: int) -> None:
    model = onnx.load(path)
    used_domains = {node.domain for node in model.graph.node}
    versions = {entry.domain: entry.version for entry in model.opset_import}
    model.ClearField("opset_import")
    model.opset_import.extend(
        onnx.helper.make_opsetid(domain, opset if domain == "" else versions[domain])
        for domain in sorted(used_domains)
    )
    onnx.save(model, path)
    onnx.checker.check_model(onnx.load(path))


def _batched_fixed_inference(
    session: ort.InferenceSession, inputs: NDArray[np.float32]
) -> NDArray[np.float32]:
    output_name = session.get_outputs()[0].name
    predictions = [
        session.run([output_name], {"input": sample[None]})[0][0]
        for sample in inputs
    ]
    return np.asarray(predictions, dtype=np.float32)


def _batched_raw_inference(
    session: ort.InferenceSession,
    tof: NDArray[np.float32],
    valid: NDArray[np.bool_],
) -> NDArray[np.float32]:
    predictions = [
        session.run(
            ["command"],
            {
                "tof": tof[index : index + 1].astype(np.float32),
                "valid": valid[index : index + 1].astype(np.float32),
            },
        )[0][0]
        for index in range(tof.shape[0])
    ]
    return np.asarray(predictions, dtype=np.float32)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _file_contract(path: Path) -> dict[str, Any]:
    model = onnx.load(path)
    session = _session(path)
    return {
        "file": path.name,
        "sha256": _sha256(path),
        "size_bytes": path.stat().st_size,
        "opset": {
            entry.domain or "ai.onnx": entry.version
            for entry in model.opset_import
        },
        "inputs": [
            {"name": item.name, "shape": item.shape, "type": item.type}
            for item in session.get_inputs()
        ],
        "outputs": [
            {"name": item.name, "shape": item.shape, "type": item.type}
            for item in session.get_outputs()
        ],
    }


def _qdq_input_quantization(path: Path) -> dict[str, int | float] | None:
    model = onnx.load(path)
    initializers = {
        item.name: onnx.numpy_helper.to_array(item)
        for item in model.graph.initializer
    }
    for node in model.graph.node:
        if node.op_type == "QuantizeLinear" and node.input[0] == "input":
            return {
                "scale": float(initializers[node.input[1]]),
                "zero_point": int(initializers[node.input[2]]),
            }
    return None


def _sample_indices(count: int, requested: int, seed: int) -> NDArray[np.int64]:
    rng = np.random.default_rng(seed)
    sample_count = min(count, requested) if requested else count
    return np.sort(rng.choice(count, size=sample_count, replace=False))


def _physical_metrics(
    predictions: NDArray[np.float32],
    targets: NDArray[np.float32],
    config: SimulationConfig,
) -> dict[str, float]:
    physical = denormalize_commands(predictions, config)
    physical[:, 0] = np.clip(
        physical[:, 0], -0.20, config.max_linear_speed
    )
    physical[:, 1] = np.clip(
        physical[:, 1], -config.max_angular_speed, config.max_angular_speed
    )
    errors = physical - targets
    return {
        "linear_mae_m_s": float(np.mean(np.abs(errors[:, 0]))),
        "angular_mae_rad_s": float(np.mean(np.abs(errors[:, 1]))),
    }


def _closed_loop_metrics(
    model_path: Path,
    simulation_config: SimulationConfig,
    episodes: int,
    seed: int,
) -> dict[str, Any]:
    if episodes == 0:
        return {"episodes": 0, "status": "not_requested"}
    controller = OnnxLearnedController(model_path, simulation_config)
    records: list[dict[str, float | bool]] = []
    for episode_index in range(episodes):
        simulation = PursuitSimulation(
            seed=seed + episode_index,
            config=simulation_config,
            noisy_tof=True,
        )
        observation = simulation.reset()
        controller.reset()
        distance_errors: list[float] = []
        while not simulation.terminated:
            distance_errors.append(
                abs(
                    observation.surface_distance
                    - simulation_config.standoff_distance
                )
            )
            observation = simulation.step(
                controller.command(observation.tof.distances)
            )
        lost = simulation.lost_steps >= simulation.config.lost_timeout_steps
        completed = simulation.step_count >= simulation.config.max_episode_steps
        records.append(
            {
                "success": completed and not observation.collision and not lost,
                "collision": bool(observation.collision),
                "lost_target": lost,
                "distance_mae": float(np.mean(distance_errors)),
            }
        )
    return {
        "episodes": episodes,
        "success_rate": float(np.mean([record["success"] for record in records])),
        "collision_rate": float(
            np.mean([record["collision"] for record in records])
        ),
        "lost_target_rate": float(
            np.mean([record["lost_target"] for record in records])
        ),
        "mean_distance_abs_error_m": float(
            np.mean([record["distance_mae"] for record in records])
        ),
    }


def _run_stedgeai(
    model_path: Path, profile: str | None
) -> dict[str, Any]:
    executable = shutil.which("stedgeai")
    if executable is None:
        return {
            "status": "unavailable",
            "message": "stedgeai is not installed; ONNX artifacts were still validated",
        }
    command = [
        executable,
        "analyze",
        "-m",
        str(model_path),
        "--target",
        "stm32n6",
    ]
    if profile:
        command.extend(("--st-neural-art", profile))
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    return {
        "status": "passed" if completed.returncode == 0 else "failed",
        "returncode": completed.returncode,
        "command": command,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
    }


def export_checkpoint(
    checkpoint_path: Path,
    dataset_dir: Path,
    output_dir: Path,
    config: OnnxExportConfig | None = None,
) -> dict[str, Any]:
    config = config or OnnxExportConfig()
    output_dir.mkdir(parents=True, exist_ok=True)
    model, simulation_config, _ = load_controller(checkpoint_path, "cpu")
    model.eval()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    history_frames = int(checkpoint["history_frames"])
    if history_frames != 4:
        raise ValueError("STM32N6 export contract currently requires four ToF frames")

    raw_path = output_dir / "controller_float.onnx"
    core_path = output_dir / "controller_n6_float.onnx"
    quantized_path = output_dir / "controller_n6_int8_qdq.onnx"
    example_tof = torch.full((1, history_frames, 8, 8), 4.0)
    example_valid = torch.ones_like(example_tof)
    _export_model(
        RawToFController(model, simulation_config),
        (example_tof, example_valid),
        raw_path,
        ["tof", "valid"],
        "command",
        config.opset,
    )

    temporary_core = output_dir / ".controller_n6_float_raw.onnx"
    _export_model(
        model,
        torch.ones((1, history_frames * 2, 8, 8), dtype=torch.float32),
        temporary_core,
        ["input"],
        "normalized_command",
        config.opset,
    )
    quant_pre_process(temporary_core, core_path)
    temporary_core.unlink()
    _keep_used_opset_imports(core_path, config.opset)

    train_tof, train_valid, _ = load_split(dataset_dir, "train")
    calibration_indices = _sample_indices(
        train_tof.shape[0], config.calibration_samples, config.seed
    )
    calibration_inputs = preprocess_tof(
        train_tof[calibration_indices], train_valid[calibration_indices]
    )
    quantize_static(
        core_path,
        quantized_path,
        ArrayCalibrationReader(calibration_inputs),
        quant_format=QuantFormat.QDQ,
        op_types_to_quantize=["Conv", "Gemm"],
        per_channel=True,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        calibrate_method=CalibrationMethod.MinMax,
        extra_options={"ActivationSymmetric": True, "WeightSymmetric": True},
    )
    _keep_used_opset_imports(quantized_path, config.opset)

    test_tof, test_valid, test_commands = load_split(dataset_dir, "test")
    validation_indices = _sample_indices(
        test_tof.shape[0], config.validation_samples, config.seed + 1
    )
    selected_tof = test_tof[validation_indices]
    selected_valid = test_valid[validation_indices]
    selected_commands = test_commands[validation_indices]
    prepared_inputs = preprocess_tof(selected_tof, selected_valid)

    with torch.no_grad():
        torch_normalized = model(torch.from_numpy(prepared_inputs)).numpy()
        torch_physical = RawToFController(model, simulation_config)(
            torch.from_numpy(selected_tof),
            torch.from_numpy(selected_valid.astype(np.float32)),
        ).numpy()
    raw_session = _session(raw_path)
    raw_onnx = _batched_raw_inference(
        raw_session, selected_tof, selected_valid
    )
    float_normalized = _batched_fixed_inference(_session(core_path), prepared_inputs)
    quantized_normalized = _batched_fixed_inference(
        _session(quantized_path), prepared_inputs
    )
    float_metrics = _physical_metrics(
        float_normalized, selected_commands, simulation_config
    )
    quantized_metrics = _physical_metrics(
        quantized_normalized, selected_commands, simulation_config
    )
    added_error = {
        key: quantized_metrics[key] - float_metrics[key]
        for key in float_metrics
    }
    closed_loop = _closed_loop_metrics(
        quantized_path,
        simulation_config,
        config.closed_loop_episodes,
        config.closed_loop_seed,
    )
    validation: dict[str, Any] = {
        "samples": int(validation_indices.size),
        "raw_float_max_abs_difference_from_pytorch": float(
            np.max(np.abs(raw_onnx - torch_physical))
        ),
        "n6_float_max_abs_difference_from_pytorch": float(
            np.max(np.abs(float_normalized - torch_normalized))
        ),
        "float_test_metrics": float_metrics,
        "int8_qdq_test_metrics": quantized_metrics,
        "int8_added_mae": added_error,
        "int8_closed_loop": closed_loop,
        "acceptance": {
            "float_matches_pytorch_at_1e_5": bool(
                np.max(np.abs(float_normalized - torch_normalized)) <= 1e-5
                and np.max(np.abs(raw_onnx - torch_physical)) <= 1e-5
            ),
            "int8_linear_added_mae_at_most_0_005": added_error[
                "linear_mae_m_s"
            ]
            <= 0.005,
            "int8_angular_added_mae_at_most_0_01": added_error[
                "angular_mae_rad_s"
            ]
            <= 0.01,
            "int8_closed_loop_success_at_least_0_8": bool(
                not config.closed_loop_episodes
                or closed_loop["success_rate"] >= 0.8
            ),
            "int8_closed_loop_distance_mae_at_most_0_1": bool(
                not config.closed_loop_episodes
                or closed_loop["mean_distance_abs_error_m"] <= 0.1
            ),
            "int8_closed_loop_collision_free": bool(
                not config.closed_loop_episodes
                or closed_loop["collision_rate"] == 0.0
            ),
        },
    }
    stedgeai = (
        _run_stedgeai(quantized_path, config.stedgeai_profile)
        if config.run_stedgeai_analyze
        else {"status": "not_requested"}
    )
    manifest: dict[str, Any] = {
        "format_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_checkpoint": str(checkpoint_path),
        "source_checkpoint_sha256": _sha256(checkpoint_path),
        "export_config": asdict(config),
        "runtime_versions": {
            "torch": torch.__version__,
            "onnx": onnx.__version__,
            "onnxruntime": ort.__version__,
        },
        "models": {
            "reference_float": _file_contract(raw_path),
            "stm32n6_float": _file_contract(core_path),
            "stm32n6_int8_qdq": _file_contract(quantized_path),
        },
        "stm32n6_contract": {
            "batch": 1,
            "layout": "NCHW",
            "input_shape": [1, 8, 8, 8],
            "input_channels": [
                "distance_t-3",
                "distance_t-2",
                "distance_t-1",
                "distance_t",
                "valid_t-3",
                "valid_t-2",
                "valid_t-1",
                "valid_t",
            ],
            "distance_preprocessing": "finite: clamp(distance_m, 0, 4) / 4; missing: 1.0",
            "mask_preprocessing": "valid return: 1.0; missing return: 0.0",
            "output_postprocessing": {
                "linear_m_s": "clip(output[0] * 0.4, -0.2, 0.4)",
                "angular_rad_s": "clip(output[1] * 1.5, -1.5, 1.5)",
                "all_zones_missing": "bypass inference and command (0, 0)",
                "emergency_near_target": (
                    "if minimum valid distance < 0.20 m, bypass inference and "
                    "command (-0.20 m/s, 0 rad/s)"
                ),
            },
            "stedgeai_analyze_command": (
                "stedgeai analyze -m controller_n6_int8_qdq.onnx --target stm32n6"
            ),
        },
        "calibration": {
            "split": "train",
            "samples": int(calibration_indices.size),
            "seed": config.seed,
            "method": "MinMax",
            "format": "QDQ",
            "activation_type": "QInt8",
            "weight_type": "QInt8",
            "per_channel": True,
            "qdq_input": _qdq_input_quantization(quantized_path),
        },
        "validation": validation,
        "stedgeai": stedgeai,
    }
    (output_dir / "onnx_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    (output_dir / "onnx_validation.json").write_text(
        json.dumps(validation, indent=2), encoding="utf-8"
    )
    return manifest
