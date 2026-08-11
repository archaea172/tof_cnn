import math

import mujoco
import numpy as np
import pytest

from tof_sensor import MultiZoneToFSensor, ToFConfig


def make_model(target: str = "", site_attributes: str = "") -> tuple[mujoco.MjModel, mujoco.MjData]:
    xml = f"""
    <mujoco>
      <worldbody>
        <body name="mount">
          <geom type="box" size="0.2 0.2 0.2"/>
          <site name="tof" {site_attributes}/>
        </body>
        {target}
      </worldbody>
    </mujoco>
    """
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def ideal_config(**overrides: object) -> ToFConfig:
    values = {
        "rows": 1,
        "cols": 1,
        "noise_base_std": 0.0,
        "noise_distance_scale": 0.0,
        "dropout_probability": 0.0,
    }
    values.update(overrides)
    return ToFConfig(**values)


def test_returns_expected_shape_and_fov() -> None:
    target = '<geom type="box" pos="2 0 0" size="0.01 10 10"/>'
    model, data = make_model(target)
    sensor = MultiZoneToFSensor(
        model,
        "tof",
        ToFConfig(
            noise_base_std=0.0,
            noise_distance_scale=0.0,
            dropout_probability=0.0,
        ),
    )

    distances = sensor.read(data)

    assert distances.shape == (8, 8)
    assert distances.dtype == np.float64
    assert np.all(np.isfinite(distances))
    expected_axis_fov = math.degrees(
        2.0 * math.atan(math.tan(math.radians(65.0) / 2.0) / math.sqrt(2.0))
    )
    assert sensor.horizontal_fov_deg == pytest.approx(expected_axis_fov)
    assert sensor.vertical_fov_deg == pytest.approx(expected_axis_fov)


def test_center_ray_distance_and_mount_exclusion() -> None:
    target = '<geom type="box" pos="2 0 0" size="0.01 2 2"/>'
    model, data = make_model(target)
    sensor = MultiZoneToFSensor(model, "tof", ideal_config())

    distances = sensor.read(data)

    assert distances[0, 0] == pytest.approx(1.99)


def test_site_rotation_changes_ray_direction() -> None:
    target = '<geom type="box" pos="0 2 0" size="2 0.01 2"/>'
    model, data = make_model(target, 'euler="0 0 90"')
    sensor = MultiZoneToFSensor(model, "tof", ideal_config())

    assert sensor.read(data)[0, 0] == pytest.approx(1.99)


@pytest.mark.parametrize(
    "target",
    [
        "",
        '<geom type="box" pos="5 0 0" size="0.01 2 2"/>',
    ],
)
def test_miss_and_out_of_range_are_nan(target: str) -> None:
    model, data = make_model(target)
    sensor = MultiZoneToFSensor(model, "tof", ideal_config())

    assert np.isnan(sensor.read(data)[0, 0])


def test_noise_is_reproducible_for_same_seed() -> None:
    target = '<geom type="box" pos="2 0 0" size="0.01 2 2"/>'
    model, data = make_model(target)
    config = ToFConfig(dropout_probability=0.0, seed=1234)
    first = MultiZoneToFSensor(model, "tof", config)
    second = MultiZoneToFSensor(model, "tof", config)

    np.testing.assert_array_equal(first.read(data), second.read(data))


def test_full_dropout_returns_nan() -> None:
    target = '<geom type="box" pos="2 0 0" size="0.01 10 10"/>'
    model, data = make_model(target)
    sensor = MultiZoneToFSensor(
        model,
        "tof",
        ToFConfig(noise_base_std=0.0, noise_distance_scale=0.0, dropout_probability=1.0),
    )

    assert np.all(np.isnan(sensor.read(data)))


def test_measurement_returns_geom_ids_and_respects_geom_groups() -> None:
    target = """
      <geom name="ignored" group="1" type="box" pos="1 0 0" size="0.01 2 2"/>
      <geom name="target" group="0" type="box" pos="2 0 0" size="0.01 2 2"/>
    """
    model, data = make_model(target)
    sensor = MultiZoneToFSensor(
        model,
        "tof",
        ideal_config(geom_group=(True, False, False, False, False, False)),
    )

    measurement = sensor.measure(data)
    target_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "target")

    assert measurement.distances[0, 0] == pytest.approx(1.99)
    assert measurement.geom_ids[0, 0] == target_id
