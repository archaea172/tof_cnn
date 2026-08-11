from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import random
from typing import Any

import numpy as np
from numpy.typing import NDArray
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, TensorDataset

from dataset import load_manifest, load_split
from simulation import PursuitCommand, SimulationConfig


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 30
    batch_size: int = 128
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    angular_loss_weight: float = 4.0
    seed: int = 2026
    device: str = "auto"
    export_onnx: bool = True
    onnx_opset: int = 13
    onnx_calibration_samples: int = 512
    onnx_validation_samples: int = 0
    onnx_closed_loop_episodes: int = 30


class ToFControllerCNN(nn.Module):
    def __init__(self, history_frames: int = 4) -> None:
        super().__init__()
        input_channels = history_frames * 2
        self.features = nn.Sequential(
            nn.Conv2d(input_channels, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 2 * 2, 64),
            nn.ReLU(),
            nn.Linear(64, 2),
            nn.Tanh(),
        )

    def forward(self, inputs: Tensor) -> Tensor:
        return self.head(self.features(inputs))


def preprocess_tof(
    tof: NDArray[np.float32], valid: NDArray[np.bool_], max_range: float = 4.0
) -> NDArray[np.float32]:
    filled = np.nan_to_num(
        tof, nan=max_range, posinf=max_range, neginf=0.0
    ).astype(np.float32)
    distances = np.clip(filled, 0.0, max_range) / max_range
    return np.concatenate((distances, valid.astype(np.float32)), axis=-3)


def normalize_commands(
    commands: NDArray[np.float32], simulation_config: SimulationConfig
) -> NDArray[np.float32]:
    scales = np.asarray(
        (simulation_config.max_linear_speed, simulation_config.max_angular_speed),
        dtype=np.float32,
    )
    return commands / scales


def denormalize_commands(
    commands: NDArray[np.float32], simulation_config: SimulationConfig
) -> NDArray[np.float32]:
    scales = np.asarray(
        (simulation_config.max_linear_speed, simulation_config.max_angular_speed),
        dtype=np.float32,
    )
    return commands * scales


def _device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _loader(
    dataset_dir: Path,
    split: str,
    simulation_config: SimulationConfig,
    batch_size: int,
    shuffle: bool,
    seed: int,
) -> DataLoader[tuple[Tensor, Tensor]]:
    tof, valid, commands = load_split(dataset_dir, split)
    inputs = torch.from_numpy(preprocess_tof(tof, valid))
    targets = torch.from_numpy(normalize_commands(commands, simulation_config))
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        TensorDataset(inputs, targets),
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
    )


def _epoch(
    model: nn.Module,
    loader: DataLoader[tuple[Tensor, Tensor]],
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    angular_loss_weight: float,
) -> float:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_samples = 0
    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            predictions = model(inputs)
            squared_error = (predictions - targets) ** 2
            loss = torch.mean(
                squared_error[:, 0]
                + angular_loss_weight * squared_error[:, 1]
            )
            if optimizer is not None:
                loss.backward()
                optimizer.step()
        total_loss += float(loss.detach()) * inputs.shape[0]
        total_samples += inputs.shape[0]
    return total_loss / total_samples


@torch.no_grad()
def offline_metrics(
    model: nn.Module,
    loader: DataLoader[tuple[Tensor, Tensor]],
    device: torch.device,
    simulation_config: SimulationConfig,
) -> dict[str, float]:
    model.eval()
    predictions: list[NDArray[np.float32]] = []
    targets: list[NDArray[np.float32]] = []
    for inputs, batch_targets in loader:
        predictions.append(model(inputs.to(device)).cpu().numpy())
        targets.append(batch_targets.numpy())
    predicted = denormalize_commands(np.concatenate(predictions), simulation_config)
    expected = denormalize_commands(np.concatenate(targets), simulation_config)
    errors = predicted - expected
    return {
        "mse": float(np.mean(errors**2)),
        "linear_mae_m_s": float(np.mean(np.abs(errors[:, 0]))),
        "angular_mae_rad_s": float(np.mean(np.abs(errors[:, 1]))),
    }


def train_model(
    dataset_dir: Path,
    output_dir: Path,
    config: TrainingConfig | None = None,
) -> dict[str, Any]:
    config = config or TrainingConfig()
    manifest = load_manifest(dataset_dir)
    simulation_config = SimulationConfig(**manifest["simulation_config"])
    history_frames = int(manifest["dataset_config"]["history_frames"])
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)

    device = _device(config.device)
    train_loader = _loader(
        dataset_dir,
        "train",
        simulation_config,
        config.batch_size,
        True,
        config.seed,
    )
    validation_loader = _loader(
        dataset_dir,
        "validation",
        simulation_config,
        config.batch_size,
        False,
        config.seed,
    )
    test_loader = _loader(
        dataset_dir,
        "test",
        simulation_config,
        config.batch_size,
        False,
        config.seed,
    )

    model = ToFControllerCNN(history_frames).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    best_path = output_dir / "best.pt"
    history: list[dict[str, float | int]] = []
    best_validation = math.inf
    for epoch in range(1, config.epochs + 1):
        train_loss = _epoch(
            model, train_loader, device, optimizer, config.angular_loss_weight
        )
        validation_loss = _epoch(
            model, validation_loader, device, None, config.angular_loss_weight
        )
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "validation_loss": validation_loss,
            }
        )
        if validation_loss < best_validation:
            best_validation = validation_loss
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "history_frames": history_frames,
                    "simulation_config": simulation_config.to_dict(),
                    "training_config": asdict(config),
                    "epoch": epoch,
                    "validation_loss": validation_loss,
                },
                best_path,
            )

    torch.save(
        {
            "model_state": model.state_dict(),
            "history_frames": history_frames,
            "simulation_config": simulation_config.to_dict(),
            "training_config": asdict(config),
            "epoch": config.epochs,
            "validation_loss": history[-1]["validation_loss"],
        },
        output_dir / "last.pt",
    )
    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    test_metrics = offline_metrics(model, test_loader, device, simulation_config)

    _, _, validation_commands = load_split(dataset_dir, "validation")
    normalized_validation = normalize_commands(validation_commands, simulation_config)
    zero_baseline_loss = float(
        np.mean(
            normalized_validation[:, 0] ** 2
            + config.angular_loss_weight * normalized_validation[:, 1] ** 2
        )
    )
    summary: dict[str, Any] = {
        "device": str(device),
        "best_epoch": int(checkpoint["epoch"]),
        "best_validation_loss": float(checkpoint["validation_loss"]),
        "zero_baseline_validation_loss": zero_baseline_loss,
        "beats_zero_baseline": float(checkpoint["validation_loss"])
        < zero_baseline_loss,
        "test": test_metrics,
        "history": history,
    }
    if config.export_onnx:
        from onnx_export import OnnxExportConfig, export_checkpoint

        onnx_output = output_dir / "onnx"
        onnx_manifest = export_checkpoint(
            best_path,
            dataset_dir,
            onnx_output,
            OnnxExportConfig(
                opset=config.onnx_opset,
                calibration_samples=config.onnx_calibration_samples,
                validation_samples=config.onnx_validation_samples,
                closed_loop_episodes=config.onnx_closed_loop_episodes,
                seed=config.seed,
            ),
        )
        summary["onnx"] = {
            "output_dir": str(onnx_output),
            "models": onnx_manifest["models"],
            "validation": onnx_manifest["validation"],
        }
    (output_dir / "training_metrics.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def load_controller(
    checkpoint_path: Path, device_name: str = "auto"
) -> tuple[ToFControllerCNN, SimulationConfig, torch.device]:
    device = _device(device_name)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    simulation_config = SimulationConfig(**checkpoint["simulation_config"])
    model = ToFControllerCNN(int(checkpoint["history_frames"]))
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()
    return model, simulation_config, device


class LearnedController:
    def __init__(
        self,
        model: ToFControllerCNN,
        simulation_config: SimulationConfig,
        device: torch.device,
        history_frames: int = 4,
    ) -> None:
        self.model = model
        self.simulation_config = simulation_config
        self.device = device
        self.history_frames = history_frames
        self.history: deque[NDArray[np.float32]] = deque(maxlen=history_frames)

    def reset(self) -> None:
        self.history.clear()

    @torch.no_grad()
    def command(self, distances: NDArray[np.float64]) -> PursuitCommand:
        frame = distances.astype(np.float32)
        if not np.any(np.isfinite(frame)):
            self.history.clear()
            return PursuitCommand(0.0, 0.0)
        if not self.history:
            for _ in range(self.history_frames - 1):
                self.history.append(frame.copy())
        self.history.append(frame)
        stacked = np.stack(self.history)[None]
        valid = np.isfinite(stacked)
        inputs = torch.from_numpy(preprocess_tof(stacked, valid)).to(self.device)
        output = self.model(inputs).cpu().numpy()
        command = denormalize_commands(output, self.simulation_config)[0]
        return PursuitCommand(
            linear=float(np.clip(command[0], -0.20, self.simulation_config.max_linear_speed)),
            angular=float(
                np.clip(
                    command[1],
                    -self.simulation_config.max_angular_speed,
                    self.simulation_config.max_angular_speed,
                )
            ),
        )
