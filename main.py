from __future__ import annotations

import argparse
from pathlib import Path
import os
import sys

if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")
    if "microsoft" in Path("/proc/version").read_text().lower():
        os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")

import matplotlib

if "MPLBACKEND" not in os.environ and matplotlib.get_backend().lower() == "agg":
    matplotlib.use("WebAgg")
    matplotlib.rcParams["webagg.address"] = "127.0.0.1"
    matplotlib.rcParams["webagg.port"] = 8988
    matplotlib.rcParams["webagg.open_in_browser"] = False

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import mujoco
import numpy as np

from model import LearnedController, load_controller
from simulation import PursuitSimulation


FRAME_INTERVAL_MS = 100


class PursuitDemo:
    def __init__(self, checkpoint: Path | None = None) -> None:
        if checkpoint is None:
            self.simulation = PursuitSimulation(seed=123, noisy_tof=True)
            self.controller = None
            controller_name = "Pure Pursuit"
        else:
            model, config, device = load_controller(checkpoint)
            self.simulation = PursuitSimulation(seed=123, config=config, noisy_tof=True)
            self.controller = LearnedController(model, config, device)
            controller_name = "CNN"
        self.observation = self.simulation.reset()
        self.renderer = mujoco.Renderer(
            self.simulation.model, height=540, width=960
        )

        self.figure, (self.scene_axis, self.tof_axis) = plt.subplots(
            1, 2, figsize=(13, 5.5), layout="constrained"
        )
        self.figure.canvas.manager.set_window_title("MuJoCo ToF Box Pursuit")
        self.scene_artist = self.scene_axis.imshow(
            np.zeros((540, 960, 3), dtype=np.uint8)
        )
        self.scene_axis.set_title(f"Differential drive — {controller_name}")
        self.scene_axis.set_axis_off()

        color_map = plt.colormaps["viridis_r"].copy()
        color_map.set_bad("#666666")
        self.tof_artist = self.tof_axis.imshow(
            np.full((8, 8), np.nan),
            cmap=color_map,
            vmin=self.simulation.sensor.config.min_range,
            vmax=self.simulation.sensor.config.max_range,
            interpolation="nearest",
        )
        self.tof_axis.set_title("8 × 8 ToF distance (m)")
        self.tof_axis.set_xlabel("Zone column")
        self.tof_axis.set_ylabel("Zone row")
        self.tof_axis.set_xticks(range(8))
        self.tof_axis.set_yticks(range(8))
        self.figure.colorbar(self.tof_artist, ax=self.tof_axis, label="Distance (m)")
        self.status_text = self.tof_axis.text(
            0.0, -0.14, "", transform=self.tof_axis.transAxes, fontsize=9
        )
        self.animation = FuncAnimation(
            self.figure,
            self._update,
            interval=FRAME_INTERVAL_MS,
            blit=False,
            cache_frame_data=False,
        )

    def _update(self, _: int) -> tuple[object, ...]:
        if self.simulation.terminated:
            self.observation = self.simulation.reset()
            if self.controller is not None:
                self.controller.reset()
        command = (
            self.observation.command
            if self.controller is None
            else self.controller.command(self.observation.tof.distances)
        )
        self.observation = self.simulation.step(command)
        self.renderer.update_scene(self.simulation.data, camera="overview")
        self.scene_artist.set_data(self.renderer.render())
        distances = self.observation.tof.distances
        self.tof_artist.set_data(np.ma.masked_invalid(distances))
        self.status_text.set_text(
            f"t={self.observation.time:5.1f}s  distance={self.observation.surface_distance:.3f}m  "
            f"v={command.linear:+.3f}m/s  ω={command.angular:+.3f}rad/s"
        )
        return self.scene_artist, self.tof_artist, self.status_text

    def run(self) -> None:
        if matplotlib.get_backend().lower() == "webagg":
            print("Open the pursuit demo in a browser: http://127.0.0.1:8988")
        try:
            plt.show()
        finally:
            self.renderer.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize MuJoCo ToF pursuit")
    parser.add_argument("--checkpoint", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    PursuitDemo(args.checkpoint).run()


if __name__ == "__main__":
    main()
