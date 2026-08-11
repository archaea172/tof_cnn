from pathlib import Path

import numpy as np

from dataset import DatasetConfig, generate_dataset, load_split
from simulation import SimulationConfig


def test_dataset_is_synchronized_and_split_by_episode(tmp_path: Path) -> None:
    output = tmp_path / "dataset"
    manifest = generate_dataset(
        output,
        DatasetConfig(episodes=3, seed=5),
        SimulationConfig(episode_seconds=1.0),
    )

    split_episode_ids: dict[str, set[int]] = {}
    for split in ("train", "validation", "test"):
        episodes = {
            episode["episode_id"]
            for episode in manifest["episodes"]
            if episode["split"] == split
        }
        split_episode_ids[split] = episodes
        tof, valid, command = load_split(output, split)
        assert tof.ndim == 4 and tof.shape[1:] == (4, 8, 8)
        assert valid.shape == tof.shape
        assert command.shape == (tof.shape[0], 2)
        np.testing.assert_array_equal(valid, np.isfinite(tof))

    assert split_episode_ids["train"].isdisjoint(split_episode_ids["validation"])
    assert split_episode_ids["train"].isdisjoint(split_episode_ids["test"])
    assert split_episode_ids["validation"].isdisjoint(split_episode_ids["test"])
