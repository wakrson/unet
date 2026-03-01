from pathlib import Path
from typing import Tuple, Union, Optional

import onnx
import torch
import torch.nn as nn
import numpy as np
import numpy.typing as npt

def encode_labels(mask: npt.NDArray[np.uint8]):
    train_id_map = {
        7: 0,    # road
        8: 1,    # sidewalk
        11: 2,   # building
        12: 3,   # wall
        13: 4,   # fence
        17: 5,   # pole
        19: 6,   # traffic light
        20: 7,   # traffic sign
        21: 8,   # vegetation
        22: 9,   # terrain
        23: 10,  # sky
        24: 11,  # person
        25: 12,  # rider
        26: 13,  # car
        27: 14,  # truck
        28: 15,  # bus
        31: 16,  # train
        32: 17,  # motorcycle
        33: 18   # bicycle
    }

    # Start with ignore everywhere
    labels = 255 * np.ones(mask.shape, dtype=np.uint8)

    for k, v in train_id_map.items():
        labels[mask == k] = v

    return labels

def denormalize(
    tensor: torch.Tensor,
    mean: Optional[np.float32] = (0.485, 0.456, 0.406),
    std: Optional[npt.NDArray[np.float32]] = (0.229, 0.224, 0.225)
) -> torch.Tensor:
    """Undo Normalize() so the image is displayable."""
    t = tensor.clone()
    for c, (m, s) in enumerate(zip(mean, std)):
        t[c] = t[c] * s + m
    return t.clamp(0, 1)

def tensor_to_numpy(img_tensor: torch.Tensor) -> npt.NDArray[np.uint8]:
    """Convert tensor to numpy array"""
    img = denormalize(img_tensor)
    return (img.permute(1, 2, 0).numpy() * 255).astype(np.uint8)