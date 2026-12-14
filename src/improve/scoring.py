"""Migrated & modularized LOTA candidate sampling, 5 patch scorings, top-k fusion, and metrics.

Preserves exact mathematical parity with prior AISafety_Work/MyCode/Improve/common/lota_common.py
and multi_patch/evaluate.py, while adding bit-plane mode parameterization for robustness defenses.
"""

from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from numbers import Integral
from pathlib import Path
from typing import Iterable, Mapping, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageFile
import torch
from torchvision import transforms

SCORE_NAMES = ("gradient", "laplacian_var", "local_entropy", "fft_hf_energy", "random")
SUPPORTED_KS = (1, 3, 5, 9)
AGGREGATIONS = ("mean", "vote")
PATCH_SIZE = 32
IMAGE_HEIGHT = 256
CANDIDATE_COUNT = 64

_NORMALIZE = transforms.Normalize(
    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
)
_TO_TENSOR = transforms.ToTensor()
_SD15_NAMES = {
    "stable_diffusion_v1.5",
    "stable_diffusion_v_1_5",
    "sdv5_imagenet",
    "sd1.5",
    "sdv5",
}


def read_rgb(path: str | Path) -> Image.Image:
    """Strictly decode an image into an RGB PIL.Image detached from its file handle."""
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    with Image.open(path) as image:
        image.load()
        rgb = image.convert("RGB")
        rgb.load()
    return rgb


def extract_bit_plane_image(
    rgb: np.ndarray,
    *,
    bit_plane_mode: str = "low3",
) -> np.ndarray:
    """Extract bit-plane representation from uint8 RGB array [H, W, 3].

    Supported modes:
      - 'low3': official LOTA scaling ((rgb & 0x07) * 36), bits 0..2 -> [H, W, 3] uint8
      - 'mid3': mid bit-planes (((rgb >> 3) & 0x07) * 36), bits 3..5 -> [H, W, 3] uint8
      - 'dual6': concatenate low3 (bits 0..2) and mid3 (bits 3..5) -> [H, W, 6] uint8
    """
    arr = np.asarray(rgb, dtype=np.uint8)
    if bit_plane_mode == "low3":
        return ((arr & np.uint8(0x07)) * np.uint8(255 // 7)).astype(np.uint8)
    if bit_plane_mode == "mid3":
        return (((arr >> np.uint8(3)) & np.uint8(0x07)) * np.uint8(255 // 7)).astype(np.uint8)
    if bit_plane_mode in ("dual6", "dual6_gate"):
        low3 = ((arr & np.uint8(0x07)) * np.uint8(255 // 7)).astype(np.uint8)
        mid3 = (((arr >> np.uint8(3)) & np.uint8(0x07)) * np.uint8(255 // 7)).astype(np.uint8)
        return np.concatenate([low3, mid3], axis=-1)
    raise ValueError(f"Unsupported bit_plane_mode: {bit_plane_mode!r}")


def generate_candidates(
    image: Image.Image,
    *,
    num_candidates: int = CANDIDATE_COUNT,
    patch_size: int = PATCH_SIZE,
    image_height: int = IMAGE_HEIGHT,
    bit_plane_mode: str = "low3",
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate candidate noise patches [N, P, P, C] and coordinates [N, 4] (top, left, h, w).

    When bit_plane_mode='low3' and rng is None, uses torch RandomCrop.get_params to preserve
    exact RNG stream parity with prior Improve/ evaluation. When bit_plane_mode='dual6',
    returns [N, P, P, 6] (first 3 channels = low3, last 3 channels = mid3).
    """
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    noise = extract_bit_plane_image(rgb, bit_plane_mode=bit_plane_mode)
    h, w, c = noise.shape

    if min(h, w) < patch_size:
        if c == 3:
            noise = np.asarray(
                transforms.Resize((image_height, image_height))(Image.fromarray(noise)),
                dtype=np.uint8,
            )
        else:
            ch_low = np.asarray(
                transforms.Resize((image_height, image_height))(Image.fromarray(noise[:, :, :3])),
                dtype=np.uint8,
            )
            ch_mid = np.asarray(
                transforms.Resize((image_height, image_height))(Image.fromarray(noise[:, :, 3:6])),
                dtype=np.uint8,
            )
            noise = np.concatenate([ch_low, ch_mid], axis=-1)
        h, w = image_height, image_height

    patches = np.empty((num_candidates, patch_size, patch_size, c), dtype=np.uint8)
    coordinates = np.empty((num_candidates, 4), dtype=np.int64)

    if rng is not None:
        tops = rng.integers(0, h - patch_size + 1, size=num_candidates)
        lefts = rng.integers(0, w - patch_size + 1, size=num_candidates)
        for idx in range(num_candidates):
            top = int(tops[idx])
            left = int(lefts[idx])
            coordinates[idx] = (top, left, patch_size, patch_size)
            patches[idx] = noise[top : top + patch_size, left : left + patch_size]
    else:
        dummy = Image.fromarray(noise[:, :, :3])
        for idx in range(num_candidates):
            top, left, height, width = transforms.RandomCrop.get_params(
                dummy, (patch_size, patch_size)
            )
            coordinates[idx] = (top, left, height, width)
            patches[idx] = noise[top : top + height, left : left + width]

    return patches, coordinates


def score_candidates(
    patches: np.ndarray,
    method: str,
    *,
    seed: int,
    image_path: str,
) -> np.ndarray:
    """Score uint8 candidate patches [N, H, W, C] (uses first 3 channels if C>3, or all for dual6 gradient)."""
    arr = np.asarray(patches)
    if arr.ndim != 4 or arr.shape[0] == 0 or arr.shape[-1] not in (3, 6):
        raise ValueError("patches must have shape [N, H, W, 3] or [N, H, W, 6]")
    if arr.dtype != np.uint8:
        raise TypeError("patches must be uint8")
    if method not in SCORE_NAMES:
        raise ValueError(f"Unknown score {method!r}; expected one of {SCORE_NAMES}")

    count = len(arr)
    if method == "random":
        seed_material = json.dumps(
            [int(seed), str(image_path).replace("\\", "/"), "random"],
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        local_seed = int.from_bytes(hashlib.sha256(seed_material).digest(), "big")
        return np.random.default_rng(local_seed).uniform(0.0, 1.0, count)

    if method == "gradient":
        values = arr.astype(np.int64)
        scores = (
            np.abs(values[:, :, :-1, :] - values[:, :, 1:, :]).sum(axis=(1, 2, 3))
            + np.abs(values[:, :-1, :, :] - values[:, 1:, :, :]).sum(axis=(1, 2, 3))
            + np.abs(values[:, :-1, :-1, :] - values[:, 1:, 1:, :]).sum(axis=(1, 2, 3))
            + np.abs(values[:, 1:, :-1, :] - values[:, :-1, 1:, :]).sum(axis=(1, 2, 3))
        )
        return scores.astype(np.float64)

    # For 3-channel OpenCV/entropy/FFT metrics, if dual6, average score across low3 & mid3
    ch_slices = [arr[:, :, :, :3]] if arr.shape[-1] == 3 else [arr[:, :, :, :3], arr[:, :, :, 3:6]]
    scores_total = np.zeros(count, dtype=np.float64)

    for sub in ch_slices:
        scores = np.empty(count, dtype=np.float64)
        if method == "laplacian_var":
            for index, patch in enumerate(sub):
                laplacian = cv2.Laplacian(
                    patch, cv2.CV_64F, ksize=1, borderType=cv2.BORDER_REFLECT_101
                )
                scores[index] = laplacian.var(axis=(0, 1), ddof=0).mean()
        elif method == "local_entropy":
            pixel_count = sub.shape[1] * sub.shape[2]
            for index, patch in enumerate(sub):
                entropies = []
                for channel in range(3):
                    counts = np.bincount(
                        (patch[:, :, channel].ravel() // 32), minlength=8
                    )
                    probabilities = counts[counts > 0].astype(np.float64) / pixel_count
                    entropies.append(-np.sum(probabilities * np.log2(probabilities)))
                scores[index] = np.mean(entropies)
        else:  # fft_hf_energy
            height, width = sub.shape[1:3]
            window = np.outer(np.hanning(height), np.hanning(width))
            fy, fx = np.fft.fftfreq(height), np.fft.fftfreq(width)
            high_frequency = fy[:, None] ** 2 + fx[None, :] ** 2 >= 0.25**2
            for index, patch in enumerate(sub):
                values = patch.astype(np.float64)
                values -= values.mean(axis=(0, 1), keepdims=True)
                spectrum = np.fft.fft2(
                    values * window[:, :, None], axes=(0, 1), norm="ortho"
                )
                power = np.abs(spectrum) ** 2
                scores[index] = power[high_frequency].mean() if high_frequency.any() else 0.0
        scores_total += scores

    return scores_total / len(ch_slices)


def rank_candidates(scores: np.ndarray) -> np.ndarray:
    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 1 or len(values) == 0 or not np.isfinite(values).all():
        raise ValueError("scores must be a nonempty finite 1D array")
    return np.argsort(-values, kind="stable")


def select_indices(scores, k: int) -> np.ndarray:
    values = np.asarray(scores, dtype=np.float64)
    if isinstance(k, (bool, np.bool_)) or not isinstance(k, Integral):
        raise TypeError("k must be an integer")
    k = int(k)
    if k not in SUPPORTED_KS:
        raise ValueError(f"k must be one of {SUPPORTED_KS}")
    if values.shape[-1] < k:
        raise ValueError(f"Cannot select k={k} from {values.shape[-1]} candidates")
    return np.argsort(-values, axis=-1, kind="stable")[..., :k].astype(np.int64, copy=False)


def aggregate_probabilities(prob_real, mode: str = "mean") -> np.ndarray:
    values = np.asarray(prob_real, dtype=np.float64)
    if values.ndim < 1 or not np.isfinite(values).all():
        raise ValueError("prob_real must be finite with ndim >= 1")
    if ((values < 0) | (values > 1)).any():
        raise ValueError("prob_real must lie in [0, 1]")
    if mode == "mean":
        return np.asarray(values.mean(axis=-1), dtype=np.float64)
    if mode != "vote":
        raise ValueError(f"mode must be one of {AGGREGATIONS}")
    real = (values > 0.5).sum(axis=-1)
    fake = (values < 0.5).sum(axis=-1)
    valid = real + fake
    output = np.full(np.shape(valid), 0.5, dtype=np.float64)
    np.divide(real, valid, out=output, where=valid != 0)
    return output


def patch_to_tensor(patch: np.ndarray, image_height: int = IMAGE_HEIGHT) -> torch.Tensor:
    """Convert uint8 patch [H, W, 3] or [H, W, 6] to normalized FP32 tensor [C, 256, 256]."""
    arr = np.asarray(patch)
    if arr.ndim != 3 or arr.shape[-1] not in (3, 6) or arr.dtype != np.uint8:
        raise ValueError("patch must be uint8 [H, W, 3] or [H, W, 6]")
    if arr.shape[-1] == 3:
        resized = cv2.resize(arr, (image_height, image_height))
        return _NORMALIZE(_TO_TENSOR(resized).to(dtype=torch.float32))
    low = cv2.resize(arr[:, :, :3], (image_height, image_height))
    mid = cv2.resize(arr[:, :, 3:6], (image_height, image_height))
    t_low = _NORMALIZE(_TO_TENSOR(low).to(dtype=torch.float32))
    t_mid = _NORMALIZE(_TO_TENSOR(mid).to(dtype=torch.float32))
    return torch.cat([t_low, t_mid], dim=0)


def _auroc(labels: np.ndarray, probabilities: np.ndarray) -> Optional[float]:
    positives = int(np.sum(labels == 1))
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        return None
    order = np.argsort(probabilities, kind="stable")
    sorted_probabilities = probabilities[order]
    ranks = np.empty(len(order), dtype=np.float64)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and sorted_probabilities[end] == sorted_probabilities[start]:
            end += 1
        ranks[start:end] = (start + 1 + end) / 2.0
        start = end
    positive_rank_sum = ranks[labels[order] == 1].sum()
    return float(
        (positive_rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives)
    )


def classification_metrics(labels, prob_real) -> dict:
    """Compute binary metrics with official strict threshold (>0.5 real, <0.5 fake, ==0.5 error)."""
    labels = np.asarray(labels)
    probabilities = np.asarray(prob_real, dtype=np.float64)
    if labels.ndim != 1 or probabilities.ndim != 1 or len(labels) != len(probabilities):
        raise ValueError("labels and prob_real must be equal-length 1D arrays")
    correct_mask = ((probabilities > 0.5) & (labels == 1)) | (
        (probabilities < 0.5) & (labels == 0)
    )
    count = len(labels)
    correct = int(correct_mask.sum())
    real_mask, fake_mask = labels == 1, labels == 0
    real_count, fake_count = int(real_mask.sum()), int(fake_mask.sum())
    real_recall = float(correct_mask[real_mask].mean()) if real_count else None
    fake_recall = float(correct_mask[fake_mask].mean()) if fake_count else None
    balanced_accuracy = (
        (real_recall + fake_recall) / 2.0
        if real_recall is not None and fake_recall is not None
        else None
    )
    return {
        "count": count,
        "correct": correct,
        "accuracy": correct / count if count else None,
        "real_recall": real_recall,
        "fake_recall": fake_recall,
        "balanced_accuracy": balanced_accuracy,
        "auroc": _auroc(labels, probabilities),
        "tie_count": int(np.sum(probabilities == 0.5)),
    }


def summarize_rows(rows: Iterable[Mapping]) -> dict:
    rows = list(rows)
    per_subset_rows = defaultdict(list)
    per_class_rows = {0: [], 1: []}
    for row in rows:
        per_subset_rows[str(row["subset"])].append(row)
        per_class_rows[int(row["true_label"])].append(row)

    def metrics(group):
        return classification_metrics(
            [row["true_label"] for row in group], [row["prob_real"] for row in group]
        )

    per_subset = {subset: metrics(group) for subset, group in per_subset_rows.items()}
    accuracies = [group["accuracy"] for group in per_subset.values()]
    cross_gen = [
        group["accuracy"]
        for subset, group in per_subset.items()
        if subset.lower().replace(" ", "_") not in _SD15_NAMES
    ]
    return {
        "overall": metrics(rows),
        "per_subset": per_subset,
        "per_class": {"fake": metrics(per_class_rows[0]), "real": metrics(per_class_rows[1])},
        "macro_accuracy": float(np.mean(accuracies)) if accuracies else None,
        "cross_generator_macro_accuracy": float(np.mean(cross_gen)) if cross_gen else None,
    }
