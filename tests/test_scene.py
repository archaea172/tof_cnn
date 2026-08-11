from pathlib import Path

import mujoco
import numpy as np

from tof_sensor import MultiZoneToFSensor, ToFConfig


ROOT = Path(__file__).parents[1]


def test_demo_scene_simulates_and_renders() -> None:
    model = mujoco.MjModel.from_xml_path(str(ROOT / "scene.xml"))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    sensor = MultiZoneToFSensor(
        model,
        "tof_site",
        ToFConfig(
            noise_base_std=0.0,
            noise_distance_scale=0.0,
            dropout_probability=0.0,
        ),
    )

    distances = sensor.read(data)
    renderer = mujoco.Renderer(model, height=120, width=160)
    try:
        renderer.update_scene(data, camera="overview")
        pixels = renderer.render()
    finally:
        renderer.close()

    assert distances.shape == (8, 8)
    assert np.any(np.isfinite(distances))
    assert pixels.shape == (120, 160, 3)
    assert pixels.max() > pixels.min()
