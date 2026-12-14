#!/usr/bin/env python3
"""Evaluate LOTA (single-patch and multi-patch fusion) across Tier-1 corruptions & Tier-2 LSB attacks.

Uses a deterministic stratified GenImage test subset and shares a single batched GPU forward pass
across all (score, k, aggregation) combinations per attack condition.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

REPO_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

from src.improve.scoring import (  # noqa: E402
    AGGREGATIONS,
    SCORE_NAMES,
    SUPPORTED_KS,
    aggregate_probabilities,
    generate_candidates,
    patch_to_tensor,
    read_rgb,
    score_candidates,
    select_indices,
    summarize_rows,
)
from src.robustness.attacks import ATTACK_SPECS, DEFAULT_BENCHMARK_ATTACKS, apply_attack  # noqa: E402
from src.robustness.models import build_lota_model, load_lota_weights  # noqa: E402
from src.utils.manifest import (  # noqa: E402
    atomic_write_json,
    build_run_manifest,
    sync_files_to_drive,
    utc_now_iso,
)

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


def build_stratified_inventory(
    image_root: Path,
    *,
    per_class: int,
    seed: int,
    subsets: Tuple[str, ...] = GENIMAGE_SUBSETS,
) -> List[Dict]:
    """Deterministically sample up to `per_class` ai + `per_class` nature images per subset."""
    rng = np.random.default_rng(seed)
    items: List[Dict] = []
    for subset in subsets:
        for cls_name, label in (("ai", 0), ("nature", 1)):
            cls_dir = image_root / subset / "val" / cls_name
            if not cls_dir.is_dir():
                raise FileNotFoundError(f"Missing directory: {cls_dir}")
            files = sorted(f for f in os.listdir(cls_dir) if os.path.isfile(cls_dir / f))
            if per_class > 0 and len(files) > per_class:
                chosen_idx = np.sort(rng.choice(len(files), size=per_class, replace=False))
                files = [files[i] for i in chosen_idx]
            for fn in files:
                fp = cls_dir / fn
                items.append(
                    {
                        "image_path": str(fp),
                        "rel_path": f"{subset}/val/{cls_name}/{fn}",
                        "subset": subset,
                        "true_label": label,
                    }
                )
    return items


class AttackCandidateDataset(Dataset):
    """CPU worker dataset: decode -> apply attack -> sample 64 candidates -> score -> select unique patches."""

    def __init__(
        self,
        items: List[Dict],
        *,
        attack_name: str,
        seed: int,
        scores: List[str],
        max_k: int,
        bit_plane_mode: str,
    ):
        self.items = items
        self.attack_name = attack_name
        self.seed = seed
        self.scores = scores
        self.max_k = max_k
        self.bit_plane_mode = bit_plane_mode

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        item = self.items[idx]
        rel = item["rel_path"]
        img = read_rgb(item["image_path"])
        attacked_img, psnr = apply_attack(
            img, self.attack_name, seed=self.seed, image_path=rel
        )

        # Deterministic per-image candidate sampling RNG so every attack/worker sees reproducible crops
        cand_seed = (
            int(self.seed) * 1_000_003 + idx * 9176 + 17
        ) & 0xFFFFFFFFFFFFFFFF
        cand_rng = np.random.default_rng(cand_seed)
        patches, _ = generate_candidates(
            attacked_img,
            bit_plane_mode=self.bit_plane_mode,
            rng=cand_rng,
        )

        score_topk: Dict[str, List[int]] = {}
        unique_indices: List[int] = []
        seen = set()
        for sc in self.scores:
            vals = score_candidates(patches, sc, seed=self.seed, image_path=rel)
            top_idx = select_indices(vals, self.max_k).tolist()
            score_topk[sc] = top_idx
            for cand_i in top_idx:
                if cand_i not in seen:
                    seen.add(cand_i)
                    unique_indices.append(cand_i)

        tensors = torch.stack([patch_to_tensor(patches[i]) for i in unique_indices], dim=0)
        return {
            "idx": idx,
            "subset": item["subset"],
            "true_label": item["true_label"],
            "psnr": float(psnr) if np.isfinite(psnr) else -1.0,
            "unique_indices": unique_indices,
            "score_topk": score_topk,
            "tensors": tensors,
        }


def _collate_variable(batch):
    return batch


def evaluate_single_attack(
    model: torch.nn.Module,
    items: List[Dict],
    *,
    attack_name: str,
    seed: int,
    scores: List[str],
    ks: List[int],
    aggregations: List[str],
    bit_plane_mode: str,
    batch_size: int,
    micro_batch_size: int,
    num_workers: int,
    use_amp: bool,
    amp_dtype: torch.dtype,
    device: torch.device,
) -> Dict:
    t0 = time.time()
    max_k = max(ks)
    dataset = AttackCandidateDataset(
        items,
        attack_name=attack_name,
        seed=seed,
        scores=scores,
        max_k=max_k,
        bit_plane_mode=bit_plane_mode,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=_collate_variable,
        pin_memory=False,
    )

    combo_rows: Dict[Tuple[str, int, str], List[Dict]] = {
        (sc, k, agg): [] for sc in scores for k in ks for agg in aggregations
    }
    psnrs: List[float] = []

    model.eval()
    with torch.no_grad():
        for batch in loader:
            # Flatten all unique patches across the batch into a single GPU tensor
            counts = [sample["tensors"].shape[0] for sample in batch]
            all_tensors = torch.cat([sample["tensors"] for sample in batch], dim=0)
            probs_chunks = []
            for start in range(0, all_tensors.shape[0], micro_batch_size):
                mb = all_tensors[start : start + micro_batch_size].to(device, non_blocking=True)
                if use_amp:
                    with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                        logits = model(mb).ravel()
                else:
                    logits = model(mb).ravel()
                probs_chunks.append(torch.sigmoid(logits.float()).cpu().numpy())
            all_probs = np.concatenate(probs_chunks, axis=0)

            offset = 0
            for sample, cnt in zip(batch, counts):
                sample_probs = all_probs[offset : offset + cnt]
                offset += cnt
                idx_to_prob = {
                    cand_i: float(p)
                    for cand_i, p in zip(sample["unique_indices"], sample_probs)
                }
                if sample["psnr"] >= 0.0:
                    psnrs.append(sample["psnr"])

                for sc in scores:
                    ordered = sample["score_topk"][sc]
                    for k in ks:
                        member_probs = np.array([idx_to_prob[i] for i in ordered[:k]], dtype=np.float64)
                        for agg in aggregations:
                            fused = float(aggregate_probabilities(member_probs, mode=agg))
                            combo_rows[(sc, k, agg)].append(
                                {
                                    "subset": sample["subset"],
                                    "true_label": sample["true_label"],
                                    "prob_real": fused,
                                }
                            )

    combos_summary: Dict[str, Dict] = {}
    for (sc, k, agg), rows in combo_rows.items():
        key = f"{sc}__k{k}__{agg}"
        combos_summary[key] = {
            "score": sc,
            "k": k,
            "aggregation": agg,
            **summarize_rows(rows),
        }

    mean_psnr = float(np.mean(psnrs)) if psnrs else None
    elapsed = time.time() - t0
    return {
        "attack": attack_name,
        "tier": ATTACK_SPECS[attack_name]["tier"],
        "description": ATTACK_SPECS[attack_name]["desc"],
        "mean_psnr_db": round(mean_psnr, 2) if mean_psnr is not None else None,
        "duration_sec": round(elapsed, 2),
        "combinations": combos_summary,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate LOTA corruption & bit-plane attack robustness")
    parser.add_argument("--image-root", type=Path, default=Path("/content/data/GenImage"))
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--bit-plane-mode", choices=("low3", "mid3", "dual6", "dual6_gate"), default="low3")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--exp-id", type=str, default=None)
    parser.add_argument("--drive-backup-dir", type=str, default=None)
    parser.add_argument("--attacks", nargs="+", choices=list(ATTACK_SPECS.keys()), default=DEFAULT_BENCHMARK_ATTACKS)
    parser.add_argument("--scores", nargs="+", choices=SCORE_NAMES, default=["gradient", "local_entropy", "fft_hf_energy"])
    parser.add_argument("--ks", nargs="+", type=int, choices=SUPPORTED_KS, default=[1, 3, 5])
    parser.add_argument("--aggregations", nargs="+", choices=AGGREGATIONS, default=["mean", "vote"])
    parser.add_argument("--per-class", type=int, default=500, help="Images per class per subset (500 -> 8000 total; 0 -> full 100k)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--micro-batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--amp", action="store_true", default=False)
    parser.add_argument("--gpu-id", type=str, default="0")
    return parser.parse_args()


def write_summary_csv(path: Path, results_by_attack: Dict[str, Dict]) -> None:
    fieldnames = [
        "attack",
        "tier",
        "mean_psnr_db",
        "score",
        "k",
        "aggregation",
        "overall_acc",
        "macro_acc",
        "cross_gen_macro_acc",
        "real_recall",
        "fake_recall",
        "auroc",
    ]
    tmp = str(path) + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for atk, info in results_by_attack.items():
            for combo in info["combinations"].values():
                ov = combo["overall"]
                writer.writerow(
                    {
                        "attack": atk,
                        "tier": info["tier"],
                        "mean_psnr_db": info["mean_psnr_db"],
                        "score": combo["score"],
                        "k": combo["k"],
                        "aggregation": combo["aggregation"],
                        "overall_acc": round(ov["accuracy"] * 100, 4) if ov["accuracy"] is not None else "",
                        "macro_acc": round(combo["macro_accuracy"] * 100, 4) if combo["macro_accuracy"] is not None else "",
                        "cross_gen_macro_acc": round(combo["cross_generator_macro_accuracy"] * 100, 4) if combo["cross_generator_macro_accuracy"] is not None else "",
                        "real_recall": round(ov["real_recall"] * 100, 4) if ov["real_recall"] is not None else "",
                        "fake_recall": round(ov["fake_recall"] * 100, 4) if ov["fake_recall"] is not None else "",
                        "auroc": round(ov["auroc"], 6) if ov["auroc"] is not None else "",
                    }
                )
    os.replace(tmp, path)


def main() -> int:
    args = parse_args()
    if args.gpu_id:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)

    started_at = utc_now_iso()
    t_all = time.time()
    os.makedirs(args.output_dir, exist_ok=True)
    exp_id = args.exp_id or args.output_dir.name

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(args.amp and device.type == "cuda")
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    items = build_stratified_inventory(args.image_root, per_class=args.per_class, seed=args.seed)
    print(
        f"[INIT] exp_id={exp_id} | samples={len(items)} (per_class={args.per_class}) | "
        f"attacks={len(args.attacks)} | scores={args.scores} | ks={args.ks} | mode={args.bit_plane_mode}",
        flush=True,
    )

    model = build_lota_model(args.bit_plane_mode, pretrained_backbone=False)
    model, load_info = load_lota_weights(model, str(args.weights), bit_plane_mode=args.bit_plane_mode)
    model.to(device).eval()
    print(f"[MODEL] Loaded {args.weights} ({load_info})", flush=True)

    dataset_info = {
        "image_root": str(args.image_root),
        "num_samples": len(items),
        "per_class_per_subset": args.per_class,
        "subsets": list(GENIMAGE_SUBSETS),
    }

    metrics_path = args.output_dir / "metrics.json"
    summary_csv_path = args.output_dir / "summary.csv"
    manifest_path = args.output_dir / "run_manifest.json"

    results_by_attack: Dict[str, Dict] = {}
    for idx, atk in enumerate(args.attacks, 1):
        res = evaluate_single_attack(
            model,
            items,
            attack_name=atk,
            seed=args.seed,
            scores=args.scores,
            ks=args.ks,
            aggregations=args.aggregations,
            bit_plane_mode=args.bit_plane_mode,
            batch_size=args.batch_size,
            micro_batch_size=args.micro_batch_size,
            num_workers=args.num_workers,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
            device=device,
        )
        results_by_attack[atk] = res

        # Print concise headline for gradient k=1 and k=5 mean
        g1 = res["combinations"].get("gradient__k1__mean", {}).get("overall", {}).get("accuracy")
        g5 = res["combinations"].get("gradient__k5__mean", {}).get("overall", {}).get("accuracy")
        g1_s = f"{g1*100:.2f}%" if g1 is not None else "n/a"
        g5_s = f"{g5*100:.2f}%" if g5 is not None else "n/a"
        psnr_s = f"{res['mean_psnr_db']:.2f}dB" if res["mean_psnr_db"] is not None else "inf"
        print(
            f"[{idx:02d}/{len(args.attacks)}] {atk:15s} | PSNR={psnr_s:>8s} | grad-k1={g1_s} | grad-k5-mean={g5_s} | {res['duration_sec']:.1f}s",
            flush=True,
        )

        is_done = idx == len(args.attacks)
        atomic_write_json(
            str(metrics_path),
            {
                "exp_id": exp_id,
                "seed": args.seed,
                "bit_plane_mode": args.bit_plane_mode,
                "weights": str(args.weights),
                "dataset": dataset_info,
                "attacks_completed": idx,
                "total_attacks": len(args.attacks),
                "results": results_by_attack,
                "duration_sec": round(time.time() - t_all, 2),
                "success": is_done,
            },
        )
        write_summary_csv(summary_csv_path, results_by_attack)
        atomic_write_json(
            str(manifest_path),
            build_run_manifest(
                exp_id=exp_id,
                stage="atk",
                repo_dir=REPO_DIR,
                config_dict={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                dataset_info=dataset_info,
                weights_path=str(args.weights),
                seeds=[args.seed],
                started_at=started_at,
                finished_at=utc_now_iso() if is_done else None,
                duration_sec=time.time() - t_all,
                success=is_done,
            ),
        )
        sync_files_to_drive(
            str(args.output_dir),
            args.drive_backup_dir,
            ["run_manifest.json", "metrics.json", "summary.csv", "run.log"],
        )

    print(f"[DONE] Completed {len(args.attacks)} attacks in {(time.time()-t_all)/60:.1f} min.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
