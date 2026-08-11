from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path

import mujoco
import numpy as np
from numpy.typing import NDArray

from tof_sensor import MultiZoneToFSensor, ToFConfig, ToFMeasurement


ROOT = Path(__file__).parent
SCENE_PATH = ROOT / "scene.xml"


@dataclass(frozen=True)
class SimulationConfig:
    physics_dt: float = 0.01
    control_hz: float = 10.0
    episode_seconds: float = 30.0
    wheel_radius: float = 0.055
    track_width: float = 0.28
    max_linear_speed: float = 0.40
    max_angular_speed: float = 1.50
    max_box_speed: float = 0.25
    standoff_distance: float = 0.30
    speed_gain: float = 2.4
    lost_timeout_seconds: float = 1.0
    arena_half_extent: float = 2.4

    def __post_init__(self) -> None:
        ratio = self.control_period / self.physics_dt
        if not math.isclose(ratio, round(ratio), abs_tol=1e-9):
            raise ValueError("control period must be an integer multiple of physics_dt")

    @property
    def control_period(self) -> float:
        return 1.0 / self.control_hz

    @property
    def physics_steps_per_control(self) -> int:
        return round(self.control_period / self.physics_dt)

    @property
    def max_episode_steps(self) -> int:
        return round(self.episode_seconds * self.control_hz)

    @property
    def lost_timeout_steps(self) -> int:
        return round(self.lost_timeout_seconds * self.control_hz)

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True)
class PursuitCommand:
    linear: float
    angular: float

    def as_array(self) -> NDArray[np.float32]:
        return np.asarray((self.linear, self.angular), dtype=np.float32)


@dataclass(frozen=True)
class SimulationObservation:
    time: float
    tof: ToFMeasurement
    command: PursuitCommand
    robot_pose: NDArray[np.float64]
    box_pose: NDArray[np.float64]
    target_relative: NDArray[np.float64]
    surface_distance: float
    target_visible: bool
    collision: bool


def command_to_wheel_speeds(
    command: PursuitCommand, wheel_radius: float, track_width: float
) -> NDArray[np.float64]:
    """Convert body velocity to MuJoCo wheel joint velocities.

    The wheel joint axes point along +Y, so forward rolling has negative joint
    velocity in this model.
    """

    left_linear = command.linear - command.angular * track_width / 2.0
    right_linear = command.linear + command.angular * track_width / 2.0
    return -np.asarray((left_linear, right_linear), dtype=np.float64) / wheel_radius


def pure_pursuit_command(
    target_relative: NDArray[np.float64],
    surface_distance: float,
    config: SimulationConfig,
) -> PursuitCommand:
    """Compute a bounded pure-pursuit command for a target in robot coordinates."""

    x, y = float(target_relative[0]), float(target_relative[1])
    distance_squared = x * x + y * y
    if x <= 0.0 or distance_squared < 1e-9:
        return PursuitCommand(0.0, 0.0)

    error = surface_distance - config.standoff_distance
    linear = float(
        np.clip(config.speed_gain * error, -0.20, config.max_linear_speed)
    )
    curvature = 2.0 * y / distance_squared
    # Preserve steering authority at the stand-off distance.  Translational speed
    # may be zero while the robot still has to rotate to keep a moving box in view.
    steering_speed = max(linear, 0.30)
    angular = float(
        np.clip(
            steering_speed * curvature,
            -config.max_angular_speed,
            config.max_angular_speed,
        )
    )
    return PursuitCommand(linear, angular)


class RandomWaypointTrajectory:
    def __init__(
        self,
        rng: np.random.Generator,
        start: NDArray[np.float64],
        max_speed: float,
        arena_half_extent: float,
        initial_heading: float,
    ) -> None:
        self.rng = rng
        self.position = np.asarray(start, dtype=np.float64).copy()
        self.max_speed = max_speed
        self.arena_half_extent = arena_half_extent
        self.yaw = initial_heading
        self.speed = float(self.rng.uniform(0.08, self.max_speed))
        self.turn_rate = 0.0
        self.target_turn_rate = 0.0
        self.decision_time = 0.0

    def _choose_motion(self) -> None:
        self.target_turn_rate = float(self.rng.uniform(-0.30, 0.30))
        self.speed = float(self.rng.uniform(0.08, self.max_speed))
        self.decision_time = float(self.rng.uniform(1.0, 3.0))

    def step(self, dt: float) -> None:
        self.decision_time -= dt
        if self.decision_time <= 0.0:
            self._choose_motion()

        extent = self.arena_half_extent - 0.25
        lookahead = self.position + 0.6 * np.asarray(
            (math.cos(self.yaw), math.sin(self.yaw))
        )
        if np.any(np.abs(lookahead) > extent):
            desired = math.atan2(-float(self.position[1]), -float(self.position[0]))
            error = math.atan2(math.sin(desired - self.yaw), math.cos(desired - self.yaw))
            self.target_turn_rate = float(np.clip(1.4 * error, -0.75, 0.75))

        max_turn_acceleration = 0.6
        change = np.clip(
            self.target_turn_rate - self.turn_rate,
            -max_turn_acceleration * dt,
            max_turn_acceleration * dt,
        )
        self.turn_rate += float(change)
        self.yaw += self.turn_rate * dt
        self.position += self.speed * dt * np.asarray(
            (math.cos(self.yaw), math.sin(self.yaw))
        )


class PursuitSimulation:
    """MuJoCo differential-drive pursuit environment with synchronized ToF reads."""

    def __init__(
        self,
        seed: int = 0,
        config: SimulationConfig | None = None,
        noisy_tof: bool = True,
    ) -> None:
        self.config = config or SimulationConfig()
        self.rng = np.random.default_rng(seed)
        self.model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
        self.model.opt.timestep = self.config.physics_dt
        self.data = mujoco.MjData(self.model)
        tof_config = ToFConfig(
            noise_base_std=0.005 if noisy_tof else 0.0,
            noise_distance_scale=0.005 if noisy_tof else 0.0,
            dropout_probability=0.01 if noisy_tof else 0.0,
            seed=seed,
            geom_group=(True, False, False, False, False, False),
        )
        self.sensor = MultiZoneToFSensor(self.model, "tof_site", tof_config)

        self.robot_body_id = self._body_id("robot")
        self.target_body_id = self._body_id("target_box")
        self.target_geom_id = self._geom_id("target_box_geom")
        self.robot_geom_ids = {
            self._geom_id(name)
            for name in (
                "robot_base",
                "sensor_face",
                "left_wheel_geom",
                "right_wheel_geom",
                "rear_caster",
            )
        }
        self.robot_joint_qpos_address = int(
            self.model.jnt_qposadr[self._joint_id("robot_free")]
        )
        self.motor_ids = np.asarray(
            [self._actuator_id("left_wheel_motor"), self._actuator_id("right_wheel_motor")],
            dtype=np.int32,
        )
        self.wheel_qpos_addresses = np.asarray(
            [
                self.model.jnt_qposadr[self._joint_id("left_wheel_joint")],
                self.model.jnt_qposadr[self._joint_id("right_wheel_joint")],
            ],
            dtype=np.int32,
        )
        self.target_mocap_id = int(self.model.body_mocapid[self.target_body_id])
        self.trajectory: RandomWaypointTrajectory | None = None
        self.lost_steps = 0
        self.step_count = 0

    def _body_id(self, name: str) -> int:
        return mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)

    def _geom_id(self, name: str) -> int:
        return mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)

    def _joint_id(self, name: str) -> int:
        return mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)

    def _actuator_id(self, name: str) -> int:
        return mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)

    def reset(self) -> SimulationObservation:
        mujoco.mj_resetData(self.model, self.data)
        yaw = float(self.rng.uniform(-math.pi, math.pi))
        robot_xy = self.rng.uniform(-0.65, 0.65, size=2)
        qpos_address = self.robot_joint_qpos_address
        self.data.qpos[qpos_address : qpos_address + 3] = (
            float(robot_xy[0]),
            float(robot_xy[1]),
            0.065,
        )
        self.data.qpos[qpos_address + 3 : qpos_address + 7] = (
            math.cos(yaw / 2.0),
            0.0,
            0.0,
            math.sin(yaw / 2.0),
        )

        bearing = float(self.rng.uniform(-math.radians(18.0), math.radians(18.0)))
        distance = float(self.rng.uniform(0.75, 1.8))
        target_angle = yaw + bearing
        target_xy = robot_xy + distance * np.asarray(
            (math.cos(target_angle), math.sin(target_angle))
        )
        target_xy = np.clip(
            target_xy,
            -self.config.arena_half_extent + 0.25,
            self.config.arena_half_extent - 0.25,
        )
        self.trajectory = RandomWaypointTrajectory(
            self.rng,
            target_xy,
            self.config.max_box_speed,
            self.config.arena_half_extent,
            target_angle + float(self.rng.uniform(-0.35, 0.35)),
        )
        self._set_target_pose()
        self.data.ctrl[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        self.lost_steps = 0
        self.step_count = 0
        return self.observe()

    def _set_target_pose(self) -> None:
        assert self.trajectory is not None
        self.data.mocap_pos[self.target_mocap_id] = (
            float(self.trajectory.position[0]),
            float(self.trajectory.position[1]),
            0.18,
        )
        self.data.mocap_quat[self.target_mocap_id] = (
            math.cos(self.trajectory.yaw / 2.0),
            0.0,
            0.0,
            math.sin(self.trajectory.yaw / 2.0),
        )

    def robot_pose(self) -> NDArray[np.float64]:
        position = self.data.xpos[self.robot_body_id]
        rotation = self.data.xmat[self.robot_body_id].reshape(3, 3)
        yaw = math.atan2(float(rotation[1, 0]), float(rotation[0, 0]))
        return np.asarray((position[0], position[1], yaw), dtype=np.float64)

    def box_pose(self) -> NDArray[np.float64]:
        position = self.data.xpos[self.target_body_id]
        rotation = self.data.xmat[self.target_body_id].reshape(3, 3)
        yaw = math.atan2(float(rotation[1, 0]), float(rotation[0, 0]))
        return np.asarray((position[0], position[1], yaw), dtype=np.float64)

    def target_relative(self) -> NDArray[np.float64]:
        site_id = self.sensor.site_id
        delta = self.data.xpos[self.target_body_id] - self.data.site_xpos[site_id]
        rotation = self.data.site_xmat[site_id].reshape(3, 3)
        relative = rotation.T @ delta
        return np.asarray(relative[:2], dtype=np.float64)

    def surface_distance(self, target_relative: NDArray[np.float64]) -> float:
        center_distance = float(np.linalg.norm(target_relative))
        if center_distance < 1e-9:
            return 0.0
        box_yaw = float(self.box_pose()[2])
        robot_yaw = float(self.robot_pose()[2])
        direction_angle_box = math.atan2(
            -float(target_relative[1]), -float(target_relative[0])
        ) + robot_yaw - box_yaw
        support = 0.15 * (
            abs(math.cos(direction_angle_box)) + abs(math.sin(direction_angle_box))
        )
        return max(0.0, center_distance - support)

    def collision(self) -> bool:
        for index in range(self.data.ncon):
            contact = self.data.contact[index]
            pair = {int(contact.geom1), int(contact.geom2)}
            if self.target_geom_id in pair and pair.intersection(self.robot_geom_ids):
                return True
        return False

    def observe(self) -> SimulationObservation:
        measurement = self.sensor.measure(self.data)
        relative = self.target_relative()
        surface_distance = self.surface_distance(relative)
        visible = bool(np.any(measurement.geom_ids == self.target_geom_id))
        command = (
            pure_pursuit_command(relative, surface_distance, self.config)
            if visible
            else PursuitCommand(0.0, 0.0)
        )
        return SimulationObservation(
            time=float(self.data.time),
            tof=measurement,
            command=command,
            robot_pose=self.robot_pose(),
            box_pose=self.box_pose(),
            target_relative=relative,
            surface_distance=surface_distance,
            target_visible=visible,
            collision=self.collision(),
        )

    def step(self, command: PursuitCommand) -> SimulationObservation:
        wheel_speeds = command_to_wheel_speeds(
            command, self.config.wheel_radius, self.config.track_width
        )
        self.data.ctrl[self.motor_ids] = wheel_speeds
        assert self.trajectory is not None
        for _ in range(self.config.physics_steps_per_control):
            pose = self.robot_pose()
            yaw_midpoint = pose[2] + command.angular * self.config.physics_dt / 2.0
            pose[0] += command.linear * math.cos(yaw_midpoint) * self.config.physics_dt
            pose[1] += command.linear * math.sin(yaw_midpoint) * self.config.physics_dt
            pose[2] += command.angular * self.config.physics_dt
            qpos_address = self.robot_joint_qpos_address
            self.data.qpos[qpos_address : qpos_address + 3] = (pose[0], pose[1], 0.065)
            self.data.qpos[qpos_address + 3 : qpos_address + 7] = (
                math.cos(pose[2] / 2.0),
                0.0,
                0.0,
                math.sin(pose[2] / 2.0),
            )
            self.data.qpos[self.wheel_qpos_addresses] += (
                wheel_speeds * self.config.physics_dt
            )
            self.trajectory.step(self.config.physics_dt)
            self._set_target_pose()
            self.data.time += self.config.physics_dt
            mujoco.mj_forward(self.model, self.data)
        self.step_count += 1
        observation = self.observe()
        self.lost_steps = 0 if observation.target_visible else self.lost_steps + 1
        return observation

    @property
    def terminated(self) -> bool:
        return (
            self.step_count >= self.config.max_episode_steps
            or self.lost_steps >= self.config.lost_timeout_steps
            or self.collision()
        )

    def close(self) -> None:
        pass

    def __enter__(self) -> PursuitSimulation:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
