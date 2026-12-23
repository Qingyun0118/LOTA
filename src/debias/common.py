"""Core JPEG quantization-table / subsampling inspection and matched compression utilities."""

from __future__ import annotations

import io
from typing import Optional, Tuple

import numpy as np
from PIL import Image, JpegImagePlugin

# Standard IJG luminance quantization table (Annex K of ITU-T T.81)
_STD_LUMA = np.array(
    [
        16, 11, 10, 16, 24, 40, 51, 61,
        12, 12, 14, 19, 26, 58, 60, 55,
        14, 13, 16, 24, 40, 57, 69, 56,
        14, 17, 22, 29, 51, 87, 80, 62,
        18, 22, 37, 56, 68, 109, 103, 77,
        24, 35, 55, 64, 81, 104, 113, 92,
        49, 64, 78, 87, 103, 121, 120, 101,
        72, 92, 95, 98, 112, 100, 103, 99,
    ],
    dtype=np.float32,
)


def ijg_luma_table(q: int) -> np.ndarray:
    q = max(1, min(100, int(q)))
    scale = 5000.0 / q if q < 50 else 200.0 - 2.0 * q
    table = np.floor((_STD_LUMA * scale + 50.0) / 100.0)
    return np.clip(table, 1.0, 255.0)


_IJG_TABLES = {q: ijg_luma_table(q) for q in range(1, 101)}


def inspect_jpeg_header(path: str) -> dict:
    """Read image format, dimensions, JPEG QF (IJG MSE match), and chroma subsampling without decoding pixels."""
    with Image.open(path) as im:
        fmt = im.format or ""
        w, h = im.size
        mode = im.mode
        qf: Optional[int] = None
        mse: Optional[float] = None
        sub: Optional[int] = None
        if fmt == "JPEG":
            try:
                sub = int(JpegImagePlugin.get_sampling(im))
            except Exception:
                sub = None
            qt = getattr(im, "quantization", None)
            if qt and 0 in qt:
                tbl = np.array(qt[0], dtype=np.float32)
                best_q, best_mse = None, float("inf")
                for q in range(100, 0, -1):
                    d = float(np.mean((_IJG_TABLES[q] - tbl) ** 2))
                    if d < best_mse:
                        best_mse = d
                        best_q = q
                        if d == 0.0:
                            break
                qf, mse = best_q, best_mse
    return {
        "format": fmt,
        "mode": mode,
        "width": int(w),
        "height": int(h),
        "qf": qf if qf is not None else -1,
        "qf_mse": round(mse, 6) if mse is not None else -1.0,
        "subsampling": sub if sub is not None else -9,
    }


def jpeg_compress(img: Image.Image, quality: int, *, subsampling: int = 0) -> Image.Image:
    """Re-encode PIL RGB image as JPEG in-memory.

    Default subsampling=0 (4:4:4) matches ImageNet QF=96 natural images (163/164 color samples
    in GenImage are 4:4:4; Pillow's default 4:2:0 introduces a chroma-subsampling leak).
    """
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=int(quality), subsampling=int(subsampling))
    buf.seek(0)
    with Image.open(buf) as dec:
        out = dec.convert("RGB")
        out.load()
    return out


def low3_blockiness_ratio(img_rgb: Image.Image) -> float:
    """Compute ratio of 8x8 block-boundary gradient to interior gradient on bits 0..2."""
    arr = np.asarray(img_rgb, dtype=np.uint8)
    low3 = (arr & 7).astype(np.float32)
    if low3.shape[0] < 16 or low3.shape[1] < 16:
        return 1.0
    dh = np.abs(low3[:, 1:, :] - low3[:, :-1, :])
    dv = np.abs(low3[1:, :, :] - low3[:-1, :, :])
    bx = np.arange(dh.shape[1]) % 8 == 7
    by = np.arange(dv.shape[0]) % 8 == 7
    b_grad = 0.5 * (dh[:, bx, :].mean() + dv[by, :, :].mean())
    i_grad = 0.5 * (dh[:, ~bx, :].mean() + dv[~by, :, :].mean())
    return float(b_grad / (i_grad + 1e-6))
