#!/usr/bin/env python3
"""Scan GenImage SD1.5 train + 8-subset val metadata and build strictly disjoint Unbiased-SD1.5 splits.

Implements Fake or JPEG? (Grommelt et al., arXiv:2403.17608) constraints while fixing the
chroma-subsampling mismatch discovered in UnbiasedGenImage/jpeg_augment.py:
  - nature: JPEG with IJG QF==96 (MSE==0.0) and subsampling==0 (4:4:4) [and optional 450<=w,h<=550]
  - ai:     matched count of PNG images (compressed once to QF=96, 4:4:4 during unbiased train/eval)
  - Splits train/val STRICTLY from Stable_Diffusion_v1.5/train (ZERO overlap with val/ test sets).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

REPO_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

from src.debias.common import inspect_jpeg_header  # noqa: E402

GENIMAGE_SUBSETS = (
    "BigGAN",
    "Midjourney",
    "Wukong",
    "Stable_Diffusion_v1.4",
    "Stable_Diffusion_v1.5",
    "ADM",
    "GLIDE",
    "VQDM",
)

FIELDNAMES = [
    "path",
    "rel_path",
    "subset",
    "split",
    "cls",
    "label",
    "format",
    "mode",
    "width",
    "height",
    "qf",
    "qf_mse",
    "subsampling",
]


def _scan_one(args: Tuple[str, str, str, str, str, int]) -> Dict:
    full_path, rel_path, subset, split, cls, label = args
    try:
        info = inspect_jpeg_header(full_path)
    except Exception:
        info = {
            "format": "ERROR",
            "mode": "",
            "width": -1,
            "height": -1,
            "qf": -1,
            "qf_mse": -1.0,
            "subsampling": -9,
        }
    return {
        "path": full_path,
        "rel_path": rel_path,
        "subset": subset,
        "split": split,
        "cls": cls,
        "label": label,
        **info,
    }


def scan_tasks(tasks: List[Tuple[str, str, str, str, str, int]], num_workers: int, desc: str) -> List[Dict]:
    t0 = time.time()
    print(f"[SCAN] {desc}: {len(tasks)} files using {num_workers} workers ...", flush=True)
    rows: List[Dict] = []
    chunk = max(64, len(tasks) // (num_workers * 16) + 1)
    with ProcessPoolExecutor(max_workers=num_workers) as ex:
        for i, r in enumerate(ex.map(_scan_one, tasks, chunksize=chunk), 1):
            rows.append(r)
            if i % 50000 == 0 or i == len(tasks):
                print(f"  {desc}: {i}/{len(tasks)} ({time.time() - t0:.1f}s)", flush=True)
    return rows


def write_csv(path: Path, rows: List[Dict]) -> None:
    tmp = str(path) + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDNAMES)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def _is_unbiased_nature(r: Dict, *, require_size: bool) -> bool:
    if r["format"] != "JPEG" or r["qf"] != 96 or r["qf_mse"] != 0.0:
        return False
    if r["subsampling"] != 0:
        return False
    if require_size and not (450 <= r["width"] <= 550 and 450 <= r["height"] <= 550):
        return False
    return True


def _build_balanced_splits(
    nat_pool: List[Dict],
    ai_pool: List[Dict],
    *,
    val_per_class: int,
    seed: int,
) -> Tuple[List[Dict], List[Dict]]:
    rng = np.random.default_rng(seed)
    n = min(len(nat_pool), len(ai_pool))
    nat_idx = np.sort(rng.choice(len(nat_pool), size=n, replace=False))
    ai_idx = np.sort(rng.choice(len(ai_pool), size=n, replace=False))
    nat_sel = [nat_pool[i] for i in nat_idx]
    ai_sel = [ai_pool[i] for i in ai_idx]

    perm_n = rng.permutation(n)
    perm_a = rng.permutation(n)
    vp = min(val_per_class, max(1, n // 20))
    val_rows = [nat_sel[i] for i in perm_n[:vp]] + [ai_sel[i] for i in perm_a[:vp]]
    train_rows = [nat_sel[i] for i in perm_n[vp:]] + [ai_sel[i] for i in perm_a[vp:]]
    return train_rows, val_rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Unbiased-GenImage metadata & disjoint SD1.5 splits")
    parser.add_argument("--image-root", type=Path, default=Path("/content/data/GenImage"))
    parser.add_argument("--out-dir", type=Path, default=Path("/content/data/unbiased_index"))
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--val-per-class", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-only", action="store_true", help="Only scan 8-subset val test set")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary: Dict = {"image_root": str(args.image_root), "seed": args.seed}

    # 1. Scan 8-subset validation/test set
    test_tasks = []
    for subset in GENIMAGE_SUBSETS:
        for cls, label in (("nature", 1), ("ai", 0)):
            d = args.image_root / subset / "val" / cls
            if not d.is_dir():
                continue
            for fn in sorted(os.listdir(d)):
                fp = d / fn
                if fp.is_file():
                    test_tasks.append((str(fp), f"{subset}/val/{cls}/{fn}", subset, "val", cls, label))
    test_rows = scan_tasks(test_tasks, args.num_workers, "8-subset test")
    write_csv(args.out_dir / "metadata_test_8sub.csv", test_rows)

    test_stats = {}
    for subset in GENIMAGE_SUBSETS:
        ns = [r for r in test_rows if r["subset"] == subset and r["cls"] == "nature"]
        ais = [r for r in test_rows if r["subset"] == subset and r["cls"] == "ai"]
        test_stats[subset] = {
            "nat_total": len(ns),
            "nat_qf96_444": sum(_is_unbiased_nature(r, require_size=False) for r in ns),
            "nat_qf96_444_size450_550": sum(_is_unbiased_nature(r, require_size=True) for r in ns),
            "nat_subsampling": dict(Counter(r["subsampling"] for r in ns)),
            "ai_total": len(ais),
            "ai_formats": dict(Counter(r["format"] for r in ais)),
        }
    summary["test_8sub"] = test_stats

    # 2. Scan SD1.5 training set and construct disjoint unbiased splits
    if not args.test_only:
        tr_tasks = []
        for cls, label in (("nature", 1), ("ai", 0)):
            d = args.image_root / "Stable_Diffusion_v1.5" / "train" / cls
            if not d.is_dir():
                raise FileNotFoundError(f"Missing directory: {d}")
            for fn in sorted(os.listdir(d)):
                fp = d / fn
                if fp.is_file():
                    tr_tasks.append(
                        (str(fp), f"Stable_Diffusion_v1.5/train/{cls}/{fn}", "Stable_Diffusion_v1.5", "train", cls, label)
                    )
        tr_rows = scan_tasks(tr_tasks, args.num_workers, "SD1.5 train")
        write_csv(args.out_dir / "metadata_sd15_train.csv", tr_rows)

        nat_all = [r for r in tr_rows if r["cls"] == "nature" and r["format"] != "ERROR"]
        ai_all = [r for r in tr_rows if r["cls"] == "ai" and r["format"] == "PNG"]
        nat_q96 = [r for r in nat_all if _is_unbiased_nature(r, require_size=False)]
        nat_q96_sz = [r for r in nat_all if _is_unbiased_nature(r, require_size=True)]
        ai_512 = [r for r in ai_all if r["width"] == 512 and r["height"] == 512]

        q96_sz_tr, q96_sz_va = _build_balanced_splits(
            nat_q96_sz, ai_512, val_per_class=args.val_per_class, seed=args.seed
        )
        q96_only_tr, q96_only_va = _build_balanced_splits(
            nat_q96, ai_all, val_per_class=args.val_per_class, seed=args.seed
        )

        write_csv(args.out_dir / "sd15_q96_size_train.csv", q96_sz_tr)
        write_csv(args.out_dir / "sd15_q96_size_val.csv", q96_sz_va)
        write_csv(args.out_dir / "sd15_q96_only_train.csv", q96_only_tr)
        write_csv(args.out_dir / "sd15_q96_only_val.csv", q96_only_va)

        summary["sd15_train"] = {
            "nat_total": len(nat_all),
            "nat_subsampling": dict(Counter(r["subsampling"] for r in nat_all)),
            "nat_qf_top10": Counter(r["qf"] for r in nat_all).most_common(10),
            "nat_qf96_444": len(nat_q96),
            "nat_qf96_444_size450_550": len(nat_q96_sz),
            "ai_total": len(ai_all),
            "ai_512": len(ai_512),
            "split_q96_size": {"train": len(q96_sz_tr), "val": len(q96_sz_va)},
            "split_q96_only": {"train": len(q96_only_tr), "val": len(q96_only_va)},
        }

    with open(args.out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[DONE] Saved index and summary to {args.out_dir}", flush=True)
    print(json.dumps(summary.get("sd15_train", summary["test_8sub"]), indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
