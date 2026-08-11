from __future__ import annotations

from dataclasses import dataclass
import math

import mujoco
import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class ToFConfig:
    """Configuration for a rectangular multi-zone time-of-flight sensor."""

    rows: int = 8
    cols: int = 8
    diagonal_fov_deg: float = 65.0
    min_range: float = 0.02
    max_range: float = 4.0
    noise_base_std: float = 0.005
    noise_distance_scale: float = 0.005
    dropout_probability: float = 0.01
    seed: int | None = 0
    geom_group: tuple[bool, bool, bool, bool, bool, bool] | None = None

    def __post_init__(self) -> None:
        if self.rows <= 0 or self.cols <= 0:
            raise ValueError("rows and cols must be positive")
        if not 0.0 < self.diagonal_fov_deg < 180.0:
            raise ValueError("diagonal_fov_deg must be between 0 and 180")
        if self.min_range < 0.0 or self.max_range <= self.min_range:
            raise ValueError("range limits must satisfy 0 <= min_range < max_range")
        if self.noise_base_std < 0.0 or self.noise_distance_scale < 0.0:
            raise ValueError("noise parameters must be non-negative")
        if not 0.0 <= self.dropout_probability <= 1.0:
            raise ValueError("dropout_probability must be between 0 and 1")
        if self.geom_group is not None and len(self.geom_group) != 6:
            raise ValueError("geom_group must contain exactly six flags")


@dataclass(frozen=True)
class ToFMeasurement:
    """Distances and the MuJoCo geom IDs that produced each valid return."""

    distances: NDArray[np.float64]
    geom_ids: NDArray[np.int32]


class MultiZoneToFSensor:
    """MuJoCo ray-cast ToF sensor whose forward direction is the site's local +X."""

    def __init__(
        self,
        model: mujoco.MjModel,
        site_name: str,
        config: ToFConfig | None = None,
    ) -> None:
        self.config = config or ToFConfig()
        self.site_name = site_name
        self._model = model
        self.site_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_SITE, site_name
        )
        if self.site_id < 0:
            raise ValueError(f"unknown MuJoCo site: {site_name!r}")

        self.body_id = int(model.site_bodyid[self.site_id])
        self._local_directions = self._make_local_directions()
        self._rng = np.random.default_rng(self.config.seed)
        self._geom_group = (
            None
            if self.config.geom_group is None
            else np.asarray(self.config.geom_group, dtype=np.uint8)
        )

    @property
    def horizontal_fov_deg(self) -> float:
        return math.degrees(self._axis_half_angles()[0] * 2.0)

    @property
    def vertical_fov_deg(self) -> float:
        return math.degrees(self._axis_half_angles()[1] * 2.0)

    def read(self, data: mujoco.MjData) -> NDArray[np.float64]:
        """Return an (rows, cols) distance array in metres; misses are NaN."""

        return self.measure(data).distances

    def measure(self, data: mujoco.MjData) -> ToFMeasurement:
        """Return distances together with hit geom IDs using the same array shape."""

        rotation = data.site_xmat[self.site_id].reshape(3, 3)
        world_directions = np.ascontiguousarray(
            self._local_directions @ rotation.T, dtype=np.float64
        )
        origin = np.ascontiguousarray(data.site_xpos[self.site_id], dtype=np.float64)

        ray_count = self.config.rows * self.config.cols
        geom_ids = np.full(ray_count, -1, dtype=np.int32)
        distances = np.full(ray_count, -1.0, dtype=np.float64)
        mujoco.mj_multiRay(
            self._model,
            data,
            origin,
            world_directions.ravel(),
            self._geom_group,
            True,
            self.body_id,
            geom_ids,
            distances,
            None,
            ray_count,
            self.config.max_range,
        )

        valid = (distances >= self.config.min_range) & (
            distances <= self.config.max_range
        )
        result = np.full(ray_count, np.nan, dtype=np.float64)
        result[valid] = distances[valid]
        result_geom_ids = geom_ids.copy()
        result_geom_ids[~valid] = -1

        if np.any(valid):
            std = (
                self.config.noise_base_std
                + self.config.noise_distance_scale * result[valid]
            )
            if np.any(std):
                result[valid] += self._rng.normal(0.0, std)
                result[valid] = np.clip(
                    result[valid], self.config.min_range, self.config.max_range
                )

            if self.config.dropout_probability:
                valid_indices = np.flatnonzero(valid)
                dropped = self._rng.random(valid_indices.size) < (
                    self.config.dropout_probability
                )
                result[valid_indices[dropped]] = np.nan
                result_geom_ids[valid_indices[dropped]] = -1

        shape = (self.config.rows, self.config.cols)
        return ToFMeasurement(result.reshape(shape), result_geom_ids.reshape(shape))

    def _axis_half_angles(self) -> tuple[float, float]:
        diagonal_tangent = math.tan(math.radians(self.config.diagonal_fov_deg) / 2.0)
        aspect = self.config.cols / self.config.rows
        vertical_tangent = diagonal_tangent / math.sqrt(1.0 + aspect * aspect)
        horizontal_tangent = aspect * vertical_tangent
        return math.atan(horizontal_tangent), math.atan(vertical_tangent)

    def _make_local_directions(self) -> NDArray[np.float64]:
        horizontal_half_angle, vertical_half_angle = self._axis_half_angles()
        horizontal_extent = math.tan(horizontal_half_angle)
        vertical_extent = math.tan(vertical_half_angle)

        columns = (
            (np.arange(self.config.cols, dtype=np.float64) + 0.5)
            / self.config.cols
            * 2.0
            - 1.0
        ) * horizontal_extent
        rows = (
            1.0
            - (np.arange(self.config.rows, dtype=np.float64) + 0.5)
            / self.config.rows
            * 2.0
        ) * vertical_extent
        horizontal, vertical = np.meshgrid(columns, rows)
        directions = np.column_stack(
            (
                np.ones(horizontal.size),
                -horizontal.ravel(),
                vertical.ravel(),
            )
        )
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        return np.ascontiguousarray(directions, dtype=np.float64)
