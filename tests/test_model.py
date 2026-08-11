import numpy as np
import torch

from model import ToFControllerCNN, preprocess_tof


def test_preprocessing_preserves_missingness_as_mask() -> None:
    tof = np.full((2, 4, 8, 8), 2.0, dtype=np.float32)
    tof[0, 0, 0, 0] = np.nan
    valid = np.isfinite(tof)

    inputs = preprocess_tof(tof, valid)

    assert inputs.shape == (2, 8, 8, 8)
    assert inputs[0, 0, 0, 0] == 1.0
    assert inputs[0, 4, 0, 0] == 0.0
    assert inputs[1, 4, 0, 0] == 1.0


def test_cnn_output_shape_and_bounds() -> None:
    model = ToFControllerCNN(history_frames=4)
    output = model(torch.zeros((3, 8, 8, 8)))
    assert output.shape == (3, 2)
    assert torch.all(output >= -1.0)
    assert torch.all(output <= 1.0)
