"""Tier-1 (common corruptions) and Tier-2 (bit-plane structural evasion) attack transforms.

Every stochastic transform derives a deterministic per-image RNG from (seed, image_path, attack_name)
so that every model / scoring / fusion variant is evaluated on the exact same perturbed images.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
from typing import Callable, Dict, List, Tuple

import numpy as np
from PIL import Image, ImageFilter


def _derive_rng(seed: int, image_path: str, attack_name: str) -> np.random.Generator:
    material = json.dumps(
        [int(seed), str(image_path).replace("\\", "/"), attack_name],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    digest = int.from_bytes(hashlib.sha256(material).digest(), "big")
    return np.random.default_rng(digest)


def compute_psnr(orig_rgb: np.ndarray, pert_rgb: np.ndarray) -> float:
    diff = orig_rgb.astype(np.float64) - pert_rgb.astype(np.float64)
    mse = float(np.mean(diff * diff))
    if mse <= 0.0:
        return float("inf")
    return 10.0 * math.log10((255.0 * 255.0) / mse)


def _jpeg(img: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    with Image.open(buf) as decoded:
        out = decoded.convert("RGB")
        out.load()
    return out


def _resize_roundtrip(img: Image.Image, scale: float) -> Image.Image:
    w, h = img.size
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    down = img.resize((nw, nh), resample=Image.BILINEAR)
    return down.resize((w, h), resample=Image.BILINEAR)


def _gaussian_noise(img: Image.Image, sigma: float, rng: np.random.Generator) -> Image.Image:
    arr = np.asarray(img, dtype=np.float32)
    noise = rng.normal(0.0, sigma, size=arr.shape).astype(np.float32)
    out = np.clip(np.rint(arr + noise), 0, 255).astype(np.uint8)
    return Image.fromarray(out)


def _gaussian_blur(img: Image.Image, radius: float) -> Image.Image:
    return img.filter(ImageFilter.GaussianBlur(radius=radius))


def _lsb_zero(img: Image.Image, num_bits: int) -> Image.Image:
    arr = np.asarray(img, dtype=np.uint8)
    mask = np.uint8((~((1 << num_bits) - 1)) & 0xFF)
    return Image.fromarray((arr & mask).astype(np.uint8))


def _lsb_random(img: Image.Image, num_bits: int, rng: np.random.Generator) -> Image.Image:
    arr = np.asarray(img, dtype=np.uint8)
    mask = np.uint8((~((1 << num_bits) - 1)) & 0xFF)
    rand_bits = rng.integers(0, 1 << num_bits, size=arr.shape, dtype=np.uint8)
    return Image.fromarray(((arr & mask) | rand_bits).astype(np.uint8))


ATTACK_SPECS: Dict[str, Dict] = {
    # Clean baseline
    "clean": {"tier": "clean", "desc": "Unperturbed original image"},
    # Tier 1: Common black-box corruptions / post-processing
    "jpeg_q100": {"tier": "corruption", "desc": "JPEG recompression Q=100"},
    "jpeg_q95": {"tier": "corruption", "desc": "JPEG recompression Q=95"},
    "jpeg_q90": {"tier": "corruption", "desc": "JPEG recompression Q=90"},
    "jpeg_q85": {"tier": "corruption", "desc": "JPEG recompression Q=85"},
    "jpeg_q75": {"tier": "corruption", "desc": "JPEG recompression Q=75"},
    "jpeg_q50": {"tier": "corruption", "desc": "JPEG recompression Q=50"},
    "resize_075": {"tier": "corruption", "desc": "Bilinear downsample 0.75x + upsample"},
    "resize_050": {"tier": "corruption", "desc": "Bilinear downsample 0.50x + upsample"},
    "gauss_noise_1": {"tier": "corruption", "desc": "Additive Gaussian noise sigma=1/255"},
    "gauss_noise_2": {"tier": "corruption", "desc": "Additive Gaussian noise sigma=2/255"},
    "gauss_noise_4": {"tier": "corruption", "desc": "Additive Gaussian noise sigma=4/255"},
    "gauss_noise_8": {"tier": "corruption", "desc": "Additive Gaussian noise sigma=8/255"},
    "gauss_blur_05": {"tier": "corruption", "desc": "Gaussian blur radius=0.5"},
    "gauss_blur_10": {"tier": "corruption", "desc": "Gaussian blur radius=1.0"},
    "gauss_blur_20": {"tier": "corruption", "desc": "Gaussian blur radius=2.0"},
    "gauss_blur_30": {"tier": "corruption", "desc": "Gaussian blur radius=3.0"},
    # Tier 2: Bit-plane structural evasion attacks (imperceptible gray-box)
    "lsb_zero_1": {"tier": "bitplane", "desc": "Zero lowest 1 bit-plane (bit 0)"},
    "lsb_zero_2": {"tier": "bitplane", "desc": "Zero lowest 2 bit-planes (bits 0..1)"},
    "lsb_zero_3": {"tier": "bitplane", "desc": "Zero lowest 3 bit-planes (bits 0..2)"},
    "lsb_rand_1": {"tier": "bitplane", "desc": "Randomize lowest 1 bit-plane (bit 0)"},
    "lsb_rand_2": {"tier": "bitplane", "desc": "Randomize lowest 2 bit-planes (bits 0..1)"},
    "lsb_rand_3": {"tier": "bitplane", "desc": "Randomize lowest 3 bit-planes (bits 0..2)"},
}

# Preserve original 19-condition default benchmark order for backward compatibility
DEFAULT_BENCHMARK_ATTACKS: List[str] = [
    k for k in ATTACK_SPECS.keys() if k not in ("jpeg_q100", "jpeg_q90", "gauss_blur_20", "gauss_blur_30")
]

# LOTA (ICCV 2025) Figure 6 degradation grid: blur sigma=0,1,2,3 and JPEG Q=100,95,90,85
FIG6_ATTACKS: List[str] = [
    "clean",
    "gauss_blur_10",
    "gauss_blur_20",
    "gauss_blur_30",
    "jpeg_q100",
    "jpeg_q95",
    "jpeg_q90",
    "jpeg_q85",
]


def apply_attack(
    img: Image.Image,
    attack_name: str,
    *,
    seed: int = 42,
    image_path: str = "",
) -> Tuple[Image.Image, float]:
    """Apply named attack to PIL RGB image. Returns (attacked_img, psnr_db)."""
    if attack_name not in ATTACK_SPECS:
        raise ValueError(f"Unknown attack {attack_name!r}; expected one of {list(ATTACK_SPECS)}")
    if attack_name == "clean":
        return img, float("inf")

    orig_np = np.asarray(img, dtype=np.uint8)
    if attack_name.startswith("jpeg_q"):
        q = int(attack_name.split("jpeg_q")[1])
        out = _jpeg(img, q)
    elif attack_name == "resize_075":
        out = _resize_roundtrip(img, 0.75)
    elif attack_name == "resize_050":
        out = _resize_roundtrip(img, 0.50)
    elif attack_name.startswith("gauss_noise_"):
        sigma = float(attack_name.split("gauss_noise_")[1])
        rng = _derive_rng(seed, image_path, attack_name)
        out = _gaussian_noise(img, sigma, rng)
    elif attack_name.startswith("gauss_blur_"):
        radius = int(attack_name.split("gauss_blur_")[1]) / 10.0
        out = _gaussian_blur(img, radius)
    elif attack_name.startswith("lsb_zero_"):
        b = int(attack_name.split("lsb_zero_")[1])
        out = _lsb_zero(img, b)
    elif attack_name.startswith("lsb_rand_"):
        b = int(attack_name.split("lsb_rand_")[1])
        rng = _derive_rng(seed, image_path, attack_name)
        out = _lsb_random(img, b, rng)
    else:
        raise ValueError(f"Unhandled attack: {attack_name}")

    psnr = compute_psnr(orig_np, np.asarray(out, dtype=np.uint8))
    return out, psnr
