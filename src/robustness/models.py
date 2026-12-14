"""Model builders & checkpoint loaders for official low3 LOTA and DualBitPlane defense."""

from __future__ import annotations

import os
import sys
from typing import Tuple

import torch
import torch.nn as nn

REPO_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

from model import model as OfficialLOTAModel  # noqa: E402


def safe_torch_load(path: str):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def build_lota_model(
    bit_plane_mode: str = "low3",
    *,
    pretrained_backbone: bool = False,
) -> nn.Module:
    """Build LOTA ResNet-50 classifier for 'low3', 'mid3' (3-ch), or 'dual6' (6-ch)."""
    net = OfficialLOTAModel(pretrain=pretrained_backbone)
    if bit_plane_mode in ("low3", "mid3"):
        return net
    if bit_plane_mode == "dual6":
        old_conv = net.disc.conv1
        new_conv = nn.Conv2d(
            6,
            old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=old_conv.bias is not None,
        )
        with torch.no_grad():
            # Split initial weights evenly across low3 and mid3 streams for stable warm-start
            new_conv.weight[:, :3] = old_conv.weight * 0.5
            new_conv.weight[:, 3:6] = old_conv.weight * 0.5
        net.disc.conv1 = new_conv
        return net
    raise ValueError(f"Unsupported bit_plane_mode: {bit_plane_mode!r}")


def load_lota_weights(
    net: nn.Module,
    weights_path: str,
    *,
    bit_plane_mode: str = "low3",
    allow_3ch_warmstart: bool = False,
) -> Tuple[nn.Module, dict]:
    """Load checkpoint state_dict into net. Supports 3-ch -> 6-ch warm-start when requested."""
    ckpt = safe_torch_load(weights_path)
    state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt

    if (
        bit_plane_mode == "dual6"
        and allow_3ch_warmstart
        and "disc.conv1.weight" in state
        and state["disc.conv1.weight"].shape[1] == 3
    ):
        w3 = state["disc.conv1.weight"]
        w6 = torch.cat([w3 * 0.5, w3 * 0.5], dim=1)
        state = dict(state)
        state["disc.conv1.weight"] = w6
        net.load_state_dict(state, strict=True)
        return net, {"warmstarted_3ch_to_6ch": True}

    net.load_state_dict(state, strict=True)
    return net, {"warmstarted_3ch_to_6ch": False}
