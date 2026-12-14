"""Model builders & checkpoint loaders for official low3 LOTA, DualBitPlane, and LOTA-Gate."""

from __future__ import annotations

import os
import sys
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

from model import model as OfficialLOTAModel  # noqa: E402


def safe_torch_load(path: str):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _extract_resnet_feat_and_logit(expert: nn.Module, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run OfficialLOTAModel ResNet-50 backbone returning (penultimate_feat [B,2048], logit [B])."""
    d = expert.disc
    h = d.conv1(x)
    h = d.bn1(h)
    h = d.relu(h)
    h = d.maxpool(h)
    h = d.layer1(h)
    h = d.layer2(h)
    h = d.layer3(h)
    h = d.layer4(h)
    h = d.avgpool(h)
    feat = h.view(h.size(0), -1)
    logit = d.fc(feat).squeeze(-1)
    return feat, logit


class BitIntegrityEncoder(nn.Module):
    """Differentiable low3/mid3 bit-plane integrity & cross-plane consistency encoder."""

    def __init__(self, out_dim: int = 64):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(6, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 48, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.GELU(),
            nn.Conv2d(48, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, out_dim, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_dim),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.stat_norm = nn.LayerNorm(24)

    @staticmethod
    def _explicit_bit_stats(x32: torch.Tensor) -> torch.Tensor:
        """Compute 24 differentiable explicit bit-plane integrity stats on [B, 6, 32, 32]."""
        xl = x32[:, :3]
        xm = x32[:, 3:6]

        mean_l = xl.mean(dim=(2, 3))
        mean_m = xm.mean(dim=(2, 3))
        var_l = xl.var(dim=(2, 3), unbiased=False)
        var_m = xm.var(dim=(2, 3), unbiased=False)
        std_l = torch.sqrt(var_l + 1e-6)
        std_m = torch.sqrt(var_m + 1e-6)

        tv_l = (xl[:, :, :, 1:] - xl[:, :, :, :-1]).abs().mean(dim=(2, 3)) + (
            xl[:, :, 1:, :] - xl[:, :, :-1, :]
        ).abs().mean(dim=(2, 3))
        tv_m = (xm[:, :, :, 1:] - xm[:, :, :, :-1]).abs().mean(dim=(2, 3)) + (
            xm[:, :, 1:, :] - xm[:, :, :-1, :]
        ).abs().mean(dim=(2, 3))

        xl_c = xl - mean_l[:, :, None, None]
        xm_c = xm - mean_m[:, :, None, None]
        corr = (xl_c * xm_c).mean(dim=(2, 3)) / (std_l * std_m + 1e-4)
        tv_ratio = torch.log((tv_l + 1e-3) / (tv_m + 1e-3))

        return torch.cat([mean_l, mean_m, std_l, std_m, tv_l, tv_m, corr, tv_ratio], dim=1)

    def forward(self, x_dual6: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # Recover native 32x32 patch resolution for accurate pixel-adjacent TV & 8x8 block cues
        x32 = F.interpolate(x_dual6, size=(32, 32), mode="area")
        stats = self.stat_norm(self._explicit_bit_stats(x32))
        emb = self.conv(x32).flatten(1)
        return stats, emb


class DualGateLOTA(nn.Module):
    """LOTA-Gate: Bit-Integrity Gated Dual-Expert Mixture-of-Experts.

    Combines:
      - Frozen clean specialist f_clean (3-ch low3 ResNet-50, ~99.8% clean ACC)
      - Frozen robust specialist f_robust (6-ch dual6 ResNet-50, strong under corruptions/LSB)
      - Lightweight trainable Bit-Integrity Gate g(x) in (0, 1) + Robust Calibration Refiner

    Probability-space calibrated fusion prevents high-magnitude overconfident clean logits from
    overriding the robust expert when low bit-planes are corrupted, while routing clean patches
    to f_clean for near-zero clean accuracy drop.
    """

    def __init__(self, pretrained_backbone: bool = False):
        super().__init__()
        self.clean_expert = build_lota_model("low3", pretrained_backbone=pretrained_backbone)
        self.robust_expert = build_lota_model("dual6", pretrained_backbone=pretrained_backbone)

        # Freeze both expert backbones permanently
        for p in self.clean_expert.parameters():
            p.requires_grad = False
        for p in self.robust_expert.parameters():
            p.requires_grad = False

        self.bit_encoder = BitIntegrityEncoder(out_dim=64)
        self.proj_clean = nn.Sequential(nn.Linear(2048, 64), nn.LayerNorm(64), nn.GELU())
        self.proj_robust = nn.Sequential(nn.Linear(2048, 64), nn.LayerNorm(64), nn.GELU())

        # Learnable calibration scalars for each expert
        self.clean_scale = nn.Parameter(torch.tensor(1.0))
        self.clean_bias = nn.Parameter(torch.tensor(0.0))
        self.robust_scale = nn.Parameter(torch.tensor(1.0))
        self.robust_bias = nn.Parameter(torch.tensor(0.0))

        # Bit-conditioned residual refiner for robust expert (zero-init output for stable start)
        self.robust_refiner = nn.Sequential(
            nn.Linear(2048 + 64 + 24, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(256, 1),
        )
        nn.init.zeros_(self.robust_refiner[-1].weight)
        nn.init.zeros_(self.robust_refiner[-1].bias)

        # Gate MLP: 24 (stats) + 64 (bit_emb) + 64 (e_clean) + 64 (e_robust) + 5 (prob/logit cues) = 221
        self.gate_mlp = nn.Sequential(
            nn.Linear(221, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

        self.clean_expert.eval()
        self.robust_expert.eval()

    def train(self, mode: bool = True):
        """Keep frozen experts strictly in eval() mode so BatchNorm running stats never drift."""
        super().train(mode)
        self.clean_expert.eval()
        self.robust_expert.eval()
        return self

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def load_experts(self, clean_weights_path: str, robust_weights_path: str) -> dict:
        self.clean_expert, info_c = load_lota_weights(
            self.clean_expert, clean_weights_path, bit_plane_mode="low3"
        )
        self.robust_expert, info_r = load_lota_weights(
            self.robust_expert, robust_weights_path, bit_plane_mode="dual6"
        )
        for p in self.clean_expert.parameters():
            p.requires_grad = False
        for p in self.robust_expert.parameters():
            p.requires_grad = False
        self.clean_expert.eval()
        self.robust_expert.eval()
        return {"clean_expert": info_c, "robust_expert": info_r}

    def forward(self, x_dual6: torch.Tensor, *, return_aux: bool = False):
        x_low3 = x_dual6[:, :3]

        # During standard training (x_dual6 does not require grad), skip autograd through frozen experts
        # for ~2.5x speed & VRAM savings. During white-box BPDA (x_dual6.requires_grad=True), keep
        # exact end-to-end autograd through BOTH experts and the gate.
        if not x_dual6.requires_grad:
            with torch.no_grad():
                h_clean, z_clean = _extract_resnet_feat_and_logit(self.clean_expert, x_low3)
                h_robust, z_robust = _extract_resnet_feat_and_logit(self.robust_expert, x_dual6)
        else:
            h_clean, z_clean = _extract_resnet_feat_and_logit(self.clean_expert, x_low3)
            h_robust, z_robust = _extract_resnet_feat_and_logit(self.robust_expert, x_dual6)

        # Run gate & fusion head strictly in fp32 (disabling autocast) so torch.logit never overflows in bf16/fp16
        amp_dev = "cuda" if x_dual6.is_cuda else "cpu"
        with torch.amp.autocast(device_type=amp_dev, enabled=False):
            h_clean = h_clean.float()
            h_robust = h_robust.float()
            z_clean = z_clean.float()
            z_robust = z_robust.float()

            bit_stats, bit_emb = self.bit_encoder(x_dual6.float())
            e_clean = self.proj_clean(h_clean)
            e_robust = self.proj_robust(h_robust)

            p_clean = torch.sigmoid(self.clean_scale * z_clean + self.clean_bias)
            p_robust_raw = torch.sigmoid(z_robust)

            delta_r = self.robust_refiner(torch.cat([h_robust, bit_emb, bit_stats], dim=1)).squeeze(-1)
            z_robust_cal = self.robust_scale * z_robust + self.robust_bias + delta_r
            p_robust = torch.sigmoid(z_robust_cal)

            cues = torch.stack(
                [
                    p_clean,
                    p_robust_raw,
                    (p_clean - p_robust_raw).abs(),
                    z_clean.clamp(-15.0, 15.0) / 15.0,
                    z_robust.clamp(-15.0, 15.0) / 15.0,
                ],
                dim=1,
            )
            gate_in = torch.cat([bit_stats, bit_emb, e_clean, e_robust, cues], dim=1)
            g_logit = self.gate_mlp(gate_in).squeeze(-1)
            g = torch.sigmoid(g_logit)

            p_final = (g * p_clean + (1.0 - g) * p_robust).clamp(1e-6, 1.0 - 1e-6)
            z_final = torch.logit(p_final)

        if return_aux:
            return z_final.unsqueeze(-1), {
                "g_logit": g_logit,
                "g": g,
                "z_clean": z_clean,
                "z_robust": z_robust,
                "z_robust_cal": z_robust_cal,
                "p_final": p_final,
            }
        return z_final.unsqueeze(-1)


def build_lota_model(
    bit_plane_mode: str = "low3",
    *,
    pretrained_backbone: bool = False,
) -> nn.Module:
    """Build LOTA ResNet-50 classifier for 'low3', 'mid3' (3-ch), 'dual6' (6-ch), or 'dual6_gate'."""
    if bit_plane_mode == "dual6_gate":
        return DualGateLOTA(pretrained_backbone=pretrained_backbone)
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
    """Load checkpoint state_dict into net. Supports 3-ch -> 6-ch warm-start and dual6_gate."""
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
    return net, {"warmstarted_3ch_to_6ch": False, "bit_plane_mode": bit_plane_mode}
