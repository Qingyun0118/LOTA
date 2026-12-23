#!/usr/bin/env python3
"""Evaluate LOTA models across biased & Unbiased-GenImage (QF=96, 4:4:4, size-matched) protocols.

Uses exact deterministic max-gradient patch selection (64 candidates) with k=1 and k=5 mean fusion,
and reports overall ACC, balanced ACC, real/fake recall, AUROC, per-subset breakdown, and
7-unseen-generator macro averages.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageFilter
from sklearn.metrics import roc_auc_score
import torch
from torch.utils.data import DataLoader, Dataset

REPO_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

from src.debias.common import jpeg_compress, low3_blockiness_ratio  # noqa: E402
from src.improve.scoring import (  # noqa: E402
    extract_bit_plane_image,
    generate_candidates,
    patch_to_tensor,
    read_rgb,
    score_candidates,
    select_indices,
)
from src.robustness.models import build_lota_model, load_lota_weights  # noqa: E402
from src.utils.manifest import (  # noqa: E402
    atomic_write_json,
    build_run_manifest,
    sync_files_to_drive,
    utc_now_iso,
)

PROTOCOLS = (
    "raw",
    "fakeorjpeg_420",
    "fakeorjpeg_444",
    "strict_q96_444",
    "strict_q96_size512",
    "both_j95_444",
    "both_j85_444",
    "both_j75_444",
    "q96_blur_10",
    "q96_blur_20",
)


def _sample_by_subset(rows: List[Dict], per_class: int, seed: int) -> List[Dict]:
    rng = np.random.default_rng(seed)
    by_key = defaultdict(list)
    for r in rows:
        by_key[(r["subset"], r["label"])].append(r)
    out = []
    for key in sorted(by_key.keys()):
        grp = sorted(by_key[key], key=lambda x: x["rel_path"])
        if per_class > 0 and len(grp) > per_class:
            idx = np.sort(rng.choice(len(grp), size=per_class, replace=False))
            grp = [grp[i] for i in idx]
        out.extend(grp)
    return out


class ProtocolDataset(Dataset):
    def __init__(self, rows: List[Dict], protocol: str, bit_plane_mode: str, max_k: int, seed: int):
        self.rows = rows
        self.protocol = protocol
        self.bit_plane_mode = bit_plane_mode
        self.max_k = max_k
        self.seed = seed

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        r = self.rows[idx]
        img = read_rgb(r["path"])
        is_ai = r["label"] == 0
        p = self.protocol
        if p == "fakeorjpeg_420" and is_ai:
            img = jpeg_compress(img, 96, subsampling=2)
        elif p in ("fakeorjpeg_444", "strict_q96_444", "strict_q96_size512") and is_ai:
            img = jpeg_compress(img, 96, subsampling=0)
        elif p == "both_j95_444":
            img = jpeg_compress(img, 95, subsampling=0)
        elif p == "both_j85_444":
            img = jpeg_compress(img, 85, subsampling=0)
        elif p == "both_j75_444":
            img = jpeg_compress(img, 75, subsampling=0)
        elif p == "q96_blur_10":
            if is_ai:
                img = jpeg_compress(img, 96, subsampling=0)
            img = img.filter(ImageFilter.GaussianBlur(radius=1.0))
        elif p == "q96_blur_20":
            if is_ai:
                img = jpeg_compress(img, 96, subsampling=0)
            img = img.filter(ImageFilter.GaussianBlur(radius=2.0))

        blk8 = low3_blockiness_ratio(img) if p in ("raw", "fakeorjpeg_444", "strict_q96_444", "strict_q96_size512") else -1.0
        cand_rng = np.random.default_rng((self.seed * 1_000_003 + idx * 9176 + 17) & 0xFFFFFFFFFFFFFFFF)
        patches, _ = generate_candidates(img, bit_plane_mode=self.bit_plane_mode, rng=cand_rng)
        scores = score_candidates(patches, "gradient", seed=self.seed, image_path=r["rel_path"])
        top_idx = select_indices(scores, self.max_k).tolist()
        tensors = torch.stack([patch_to_tensor(patches[i]) for i in top_idx], dim=0)
        return tensors, r["label"], r["subset"], blk8


def _summarize(labels: np.ndarray, probs: np.ndarray, subsets: List[str]) -> Dict:
    preds = (probs >= 0.5).astype(int)
    n_nat = int((labels == 1).sum())
    n_ai = int((labels == 0).sum())
    rrec = float((preds[labels == 1] == 1).mean()) if n_nat > 0 else float("nan")
    frec = float((preds[labels == 0] == 0).mean()) if n_ai > 0 else float("nan")
    bal = 0.5 * (rrec + frec) if (n_nat > 0 and n_ai > 0) else float("nan")
    acc = float((preds == labels).mean())
    auc = float(roc_auc_score(labels, probs)) if (n_nat > 0 and n_ai > 0) else float("nan")

    per_sub = {}
    for s in sorted(set(subsets)):
        m = np.array([x == s for x in subsets])
        ls, ps, prs = labels[m], probs[m], preds[m]
        rn = float((prs[ls == 1] == 1).mean()) if (ls == 1).any() else None
        fn = float((prs[ls == 0] == 0).mean()) if (ls == 0).any() else None
        au = float(roc_auc_score(ls, ps)) if ((ls == 1).any() and (ls == 0).any()) else None
        per_sub[s] = {
            "n_nat": int((ls == 1).sum()),
            "n_ai": int((ls == 0).sum()),
            "acc": round(float((prs == ls).mean()) * 100.0, 2),
            "bal_acc": round(0.5 * (rn + fn) * 100.0, 2) if (rn is not None and fn is not None) else None,
            "real_recall": round(rn * 100.0, 2) if rn is not None else None,
            "fake_recall": round(fn * 100.0, 2) if fn is not None else None,
            "auroc": round(au, 4) if au is not None else None,
        }
    unseen_vals = [v["bal_acc"] for k, v in per_sub.items() if k != "Stable_Diffusion_v1.5" and v["bal_acc"] is not None]
    unseen_aucs = [v["auroc"] for k, v in per_sub.items() if k != "Stable_Diffusion_v1.5" and v["auroc"] is not None]
    return {
        "n_nat": n_nat,
        "n_ai": n_ai,
        "acc": round(acc * 100.0, 2),
        "bal_acc": round(bal * 100.0, 2),
        "real_recall": round(rrec * 100.0, 2),
        "fake_recall": round(frec * 100.0, 2),
        "auroc": round(auc, 4),
        "unseen_7_macro_bal_acc": round(float(np.mean(unseen_vals)), 2) if unseen_vals else None,
        "unseen_7_macro_auroc": round(float(np.mean(unseen_aucs)), 4) if unseen_aucs else None,
        "per_subset": per_sub,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate LOTA across Unbiased-GenImage protocols")
    parser.add_argument("--test-csv", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--bit-plane-mode", choices=("low3", "mid3", "dual6", "dual6_gate"), default="low3")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--exp-id", type=str, default=None)
    parser.add_argument("--drive-backup-dir", type=str, default=None)
    parser.add_argument("--protocols", nargs="+", choices=PROTOCOLS, default=list(PROTOCOLS))
    parser.add_argument("--per-class", type=int, default=500)
    parser.add_argument("--max-k", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--amp", action="store_true", default=False)
    args = parser.parse_args()

    t0 = time.time()
    started_at = utc_now_iso()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    exp_id = args.exp_id or args.output_dir.name

    all_rows = []
    with open(args.test_csv, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["format"] == "ERROR":
                continue
            r["label"] = int(r["label"])
            r["width"] = int(r["width"])
            r["height"] = int(r["height"])
            r["qf"] = int(r["qf"])
            r["qf_mse"] = float(r["qf_mse"])
            r["subsampling"] = int(r["subsampling"])
            all_rows.append(r)

    nat_q96 = [r for r in all_rows if r["label"] == 1 and r["qf"] == 96 and r["qf_mse"] == 0.0 and r["subsampling"] == 0]
    nat_q96_sz = [r for r in nat_q96 if 450 <= r["width"] <= 550 and 450 <= r["height"] <= 550]
    ai_all = [r for r in all_rows if r["label"] == 0]
    ai_512 = [r for r in ai_all if r["subset"] in ("Stable_Diffusion_v1.4", "Stable_Diffusion_v1.5", "Wukong")]

    def rows_for(proto: str) -> List[Dict]:
        if proto in ("strict_q96_444", "q96_blur_10", "q96_blur_20"):
            return _sample_by_subset(nat_q96 + ai_all, args.per_class, args.seed)
        if proto == "strict_q96_size512":
            # Keep ALL matched nat_q96_sz (since size constraint shrinks pool sharply) + capped 512 AI
            return _sample_by_subset(nat_q96_sz, 0, args.seed) + _sample_by_subset(ai_512, args.per_class, args.seed)
        return _sample_by_subset(all_rows, args.per_class, args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(args.amp and device.type == "cuda")
    cc_major = torch.cuda.get_device_capability(0)[0] if device.type == "cuda" else 0
    amp_dtype = torch.bfloat16 if (use_amp and cc_major >= 8 and torch.cuda.is_bf16_supported()) else torch.float16

    model = build_lota_model(args.bit_plane_mode, pretrained_backbone=False)
    model, _ = load_lota_weights(model, str(args.weights), bit_plane_mode=args.bit_plane_mode)
    model.to(device).eval()

    results = {}
    csv_rows = []
    for proto in args.protocols:
        pt0 = time.time()
        sub_rows = rows_for(proto)
        ds = ProtocolDataset(sub_rows, proto, args.bit_plane_mode, args.max_k, args.seed)
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
        p_k1, p_k5, ys, subs, blk8s = [], [], [], [], []
        with torch.no_grad():
            for tensors, labs, sbs, b8 in loader:
                b, k, c, h, w = tensors.shape
                xb = tensors.view(b * k, c, h, w).to(device, non_blocking=True)
                if use_amp:
                    with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                        logits = model(xb).view(b, k)
                else:
                    logits = model(xb).view(b, k)
                probs = torch.sigmoid(logits.float()).cpu().numpy()
                p_k1.append(probs[:, 0])
                p_k5.append(probs.mean(axis=1))
                ys.append(labs.numpy())
                subs.extend(list(sbs))
                blk8s.append(b8.numpy())
        labels = np.concatenate(ys).astype(int)
        pk1 = np.concatenate(p_k1)
        pk5 = np.concatenate(p_k5)
        blk8 = np.concatenate(blk8s)
        blk8_auc = float(roc_auc_score(labels, blk8)) if (blk8 >= 0).all() and len(np.unique(labels)) == 2 else None

        m1 = _summarize(labels, pk1, subs)
        m5 = _summarize(labels, pk5, subs)
        results[proto] = {
            "k1": m1,
            "k5_mean": m5,
            "blk8_scalar_auroc": round(blk8_auc, 4) if blk8_auc is not None else None,
            "duration_sec": round(time.time() - pt0, 1),
        }
        print(
            f"[{proto:18s}] n={m1['n_nat']:4d}+{m1['n_ai']:4d} | k1 bal={m1['bal_acc']:5.2f}% (r={m1['real_recall']:5.1f} f={m1['fake_recall']:5.1f} auc={m1['auroc']:.3f}) | "
            f"k5 bal={m5['bal_acc']:5.2f}% (auc={m5['auroc']:.3f}, u7={m5['unseen_7_macro_bal_acc']}) | blk8_auc={results[proto]['blk8_scalar_auroc']}",
            flush=True,
        )
        for kn, mk in (("k1", m1), ("k5_mean", m5)):
            csv_rows.append(
                {
                    "protocol": proto,
                    "k": kn,
                    "n_nat": mk["n_nat"],
                    "n_ai": mk["n_ai"],
                    "acc": mk["acc"],
                    "bal_acc": mk["bal_acc"],
                    "real_recall": mk["real_recall"],
                    "fake_recall": mk["fake_recall"],
                    "auroc": mk["auroc"],
                    "unseen_7_macro_bal_acc": mk["unseen_7_macro_bal_acc"],
                    "unseen_7_macro_auroc": mk["unseen_7_macro_auroc"],
                    "blk8_scalar_auroc": results[proto]["blk8_scalar_auroc"],
                }
            )

    with open(args.output_dir / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)
    atomic_write_json(
        str(args.output_dir / "metrics.json"),
        {
            "exp_id": exp_id,
            "weights": str(args.weights),
            "bit_plane_mode": args.bit_plane_mode,
            "results": results,
            "duration_sec": round(time.time() - t0, 2),
            "success": True,
        },
    )
    atomic_write_json(
        str(args.output_dir / "run_manifest.json"),
        build_run_manifest(
            exp_id=exp_id,
            stage="debias_eval",
            repo_dir=REPO_DIR,
            config_dict={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            dataset_info={"test_csv": str(args.test_csv), "per_class": args.per_class},
            weights_path=str(args.weights),
            seeds=[args.seed],
            started_at=started_at,
            finished_at=utc_now_iso(),
            duration_sec=time.time() - t0,
            success=True,
        ),
    )
    sync_files_to_drive(str(args.output_dir), args.drive_backup_dir, ["run_manifest.json", "metrics.json", "summary.csv"])
    print(f"[DONE] Saved unbiased eval to {args.output_dir} ({(time.time()-t0)/60:.1f} min).", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
