#!/usr/bin/env python3
"""Tier-3 White-Box Gradient-Based Evasion Attacks (BPDA-FGSM & BPDA-PGD) against LOTA.

Because LOTA's bit-plane extraction B(x) = ((x & 7) * 36) / 255 is non-differentiable,
we employ Backward Pass Differentiable Approximation (BPDA) with a Straight-Through Estimator (STE):
  - Forward pass uses exact discrete uint8 bit-plane values of the clamped rounded adversarial image.
  - Backward pass passes smooth gradients through the scaled pixel-to-bit-plane proxy.

Evaluates BOTH:
  1. single_to_multi (Non-Adaptive): attacks only the top-1 gradient patch, then evaluates exact
     discrete LOTA inference for k=1, k=3, k=5 (measuring natural multi-patch resistance).
  2. adaptive_k5 (Adaptive Multi-Patch): jointly optimizes perturbations across all top-5 selected
     patches to fool the fused probability mean(sigmoid(logits_k)), then evaluates exact discrete
     inference for k=1, k=3, k=5.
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
import torch.nn.functional as F
from PIL import Image

REPO_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

from src.improve.scoring import (  # noqa: E402
    IMAGE_HEIGHT,
    PATCH_SIZE,
    aggregate_probabilities,
    classification_metrics,
    generate_candidates,
    patch_to_tensor,
    read_rgb,
    score_candidates,
    select_indices,
)
from src.robustness.attacks import compute_psnr  # noqa: E402
from src.robustness.eval_corruptions import GENIMAGE_SUBSETS, build_stratified_inventory  # noqa: E402
from src.robustness.models import build_lota_model, load_lota_weights  # noqa: E402
from src.utils.manifest import (  # noqa: E402
    atomic_write_json,
    build_run_manifest,
    sync_files_to_drive,
    utc_now_iso,
)

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def _ste_bit_plane_tensor(
    x_255: torch.Tensor,
    bit_plane_mode: str,
    mean_t: torch.Tensor,
    std_t: torch.Tensor,
) -> torch.Tensor:
    """Exact discrete bit-plane forward + differentiable BPDA-STE backward.

    x_255: [B, 3, P, P] float tensor in [0, 255].
    Returns normalized [B, C, 256, 256] tensor ready for ResNet-50.
    """
    with torch.no_grad():
        x_int = torch.clamp(torch.round(x_255), 0.0, 255.0).to(torch.int32)
        low3_exact = ((x_int & 7) * 36).to(torch.float32) / 255.0
        mid3_exact = (((x_int >> 3) & 7) * 36).to(torch.float32) / 255.0

    # Smooth proxy for BPDA backward pass:
    # A 1-unit change in pixel space changes low3 by 36/255 (~0.141) and mid3 by (36/255)/8
    proxy_low = x_255 * (36.0 / 255.0)
    proxy_mid = x_255 * (36.0 / (255.0 * 8.0))

    low3_ste = low3_exact + (proxy_low - proxy_low.detach())
    mid3_ste = mid3_exact + (proxy_mid - proxy_mid.detach())

    if bit_plane_mode == "low3":
        feat = low3_ste
        up = F.interpolate(feat, size=(IMAGE_HEIGHT, IMAGE_HEIGHT), mode="bilinear", align_corners=False)
        return (up - mean_t) / std_t
    if bit_plane_mode == "mid3":
        feat = mid3_ste
        up = F.interpolate(feat, size=(IMAGE_HEIGHT, IMAGE_HEIGHT), mode="bilinear", align_corners=False)
        return (up - mean_t) / std_t
    if bit_plane_mode in ("dual6", "dual6_gate"):
        up_low = (F.interpolate(low3_ste, size=(IMAGE_HEIGHT, IMAGE_HEIGHT), mode="bilinear", align_corners=False) - mean_t) / std_t
        up_mid = (F.interpolate(mid3_ste, size=(IMAGE_HEIGHT, IMAGE_HEIGHT), mode="bilinear", align_corners=False) - mean_t) / std_t
        return torch.cat([up_low, up_mid], dim=1)
    raise ValueError(f"Unsupported bit_plane_mode: {bit_plane_mode}")


def bpda_pgd_attack_patches(
    model: torch.nn.Module,
    orig_patches_255: torch.Tensor,
    labels: torch.Tensor,
    *,
    eps_255: float,
    steps: int,
    alpha_255: float,
    bit_plane_mode: str,
    k_per_img: int,
    mean_t: torch.Tensor,
    std_t: torch.Tensor,
) -> torch.Tensor:
    """Run BPDA-FGSM (steps=1) or BPDA-PGD (steps>1) on [B*k, 3, 32, 32] patches in [0, 255].

    Optimizes the fused per-image probability objective (mean over k patches) to maximize BCE loss.
    """
    x_orig = orig_patches_255.detach()
    if steps > 1:
        # Random start within [-eps, eps]
        delta = torch.empty_like(x_orig).uniform_(-eps_255, eps_255)
        x_adv = torch.clamp(x_orig + delta, 0.0, 255.0).detach()
    else:
        x_adv = x_orig.clone().detach()

    bsz = labels.shape[0]
    for _ in range(steps):
        x_adv.requires_grad_(True)
        inp = _ste_bit_plane_tensor(x_adv, bit_plane_mode, mean_t, std_t)
        logits = model(inp).view(bsz, k_per_img)
        if k_per_img == 1:
            loss = F.binary_cross_entropy_with_logits(logits.squeeze(1), labels)
        else:
            probs = torch.sigmoid(logits).mean(dim=1).clamp(1e-6, 1.0 - 1e-6)
            loss = F.binary_cross_entropy(probs, labels)
        grad = torch.autograd.grad(loss, x_adv)[0]
        with torch.no_grad():
            step_size = eps_255 if steps == 1 else alpha_255
            x_adv = x_adv + step_size * grad.sign()
            x_adv = torch.max(torch.min(x_adv, x_orig + eps_255), x_orig - eps_255)
            x_adv = torch.clamp(x_adv, 0.0, 255.0).detach()

    return torch.clamp(torch.round(x_adv), 0.0, 255.0).to(torch.uint8)


def evaluate_exact_discrete_multi_k(
    model: torch.nn.Module,
    rgb_images: List[np.ndarray],
    coords_list: List[np.ndarray],
    selected_idx_list: List[List[int]],
    *,
    ks: List[int],
    bit_plane_mode: str,
    device: torch.device,
) -> Dict[int, np.ndarray]:
    """Exact discrete inference using official cv2.resize + ImageNet normalize on full perturbed RGB images."""
    from src.improve.scoring import extract_bit_plane_image

    max_k = max(ks)
    tensors = []
    for rgb, coords, top_idx in zip(rgb_images, coords_list, selected_idx_list):
        noise = extract_bit_plane_image(rgb, bit_plane_mode=bit_plane_mode)
        for ci in top_idx[:max_k]:
            top, left, h, w = coords[ci]
            patch = noise[top : top + h, left : left + w]
            tensors.append(patch_to_tensor(patch))

    all_t = torch.stack(tensors, dim=0)
    probs_chunks = []
    with torch.no_grad():
        for start in range(0, all_t.shape[0], 128):
            logits = model(all_t[start : start + 128].to(device)).ravel()
            probs_chunks.append(torch.sigmoid(logits.float()).cpu().numpy())
    probs = np.concatenate(probs_chunks, axis=0).reshape(len(rgb_images), max_k)

    out: Dict[int, np.ndarray] = {}
    for k in ks:
        out[k] = np.array(
            [float(aggregate_probabilities(probs[i, :k], mode="mean")) for i in range(len(rgb_images))],
            dtype=np.float64,
        )
    return out


def compute_evasion_stats(labels: np.ndarray, clean_probs: np.ndarray, adv_probs: np.ndarray) -> Dict:
    clean_m = classification_metrics(labels, clean_probs)
    adv_m = classification_metrics(labels, adv_probs)
    clean_ok = ((clean_probs > 0.5) & (labels == 1)) | ((clean_probs < 0.5) & (labels == 0))
    adv_ok = ((adv_probs > 0.5) & (labels == 1)) | ((adv_probs < 0.5) & (labels == 0))

    flipped = clean_ok & (~adv_ok)
    asr_all = float(flipped.sum() / max(int(clean_ok.sum()), 1))
    fake_clean_ok = clean_ok & (labels == 0)
    real_clean_ok = clean_ok & (labels == 1)
    asr_fake_to_real = float((flipped & (labels == 0)).sum() / max(int(fake_clean_ok.sum()), 1))
    asr_real_to_fake = float((flipped & (labels == 1)).sum() / max(int(real_clean_ok.sum()), 1))
    return {
        "clean_acc": round(clean_m["accuracy"], 6),
        "adv_acc": round(adv_m["accuracy"], 6),
        "adv_real_recall": round(adv_m["real_recall"], 6),
        "adv_fake_recall": round(adv_m["fake_recall"], 6),
        "adv_auroc": round(adv_m["auroc"], 6) if adv_m["auroc"] is not None else None,
        "asr_overall": round(asr_all, 6),
        "asr_fake_to_real": round(asr_fake_to_real, 6),
        "asr_real_to_fake": round(asr_real_to_fake, 6),
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Tier-3 BPDA-FGSM & BPDA-PGD White-Box Evaluation")
    parser.add_argument("--image-root", type=Path, default=Path("/content/data/GenImage"))
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--bit-plane-mode", choices=("low3", "mid3", "dual6", "dual6_gate"), default="low3")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--exp-id", type=str, default=None)
    parser.add_argument("--drive-backup-dir", type=str, default=None)
    parser.add_argument("--per-class", type=int, default=100, help="Images per class per subset (100 -> 1600 total)")
    parser.add_argument("--eps-list", nargs="+", type=int, default=[2, 4, 8], help="L_inf budgets in /255")
    parser.add_argument("--pgd-steps", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpu-id", type=str, default="0")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.gpu_id:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)

    started_at = utc_now_iso()
    t_all = time.time()
    os.makedirs(args.output_dir, exist_ok=True)
    exp_id = args.exp_id or args.output_dir.name
    ks = [1, 3, 5]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mean_t = IMAGENET_MEAN.to(device)
    std_t = IMAGENET_STD.to(device)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    items = build_stratified_inventory(args.image_root, per_class=args.per_class, seed=args.seed)
    model = build_lota_model(args.bit_plane_mode, pretrained_backbone=False)
    model, _ = load_lota_weights(model, str(args.weights), bit_plane_mode=args.bit_plane_mode)
    model.to(device).eval()

    print(
        f"[INIT] White-box BPDA eval | exp_id={exp_id} | samples={len(items)} | "
        f"eps={args.eps_list} | pgd_steps={args.pgd_steps} | mode={args.bit_plane_mode}",
        flush=True,
    )

    # Pre-decode images, resize tiny images (<32) cleanly, generate deterministic 64 candidates & top-5 indices
    rgb_list: List[np.ndarray] = []
    coords_list: List[np.ndarray] = []
    top5_list: List[List[int]] = []
    labels = np.array([it["true_label"] for it in items], dtype=np.int64)

    for idx, it in enumerate(items):
        img = read_rgb(it["image_path"])
        w, h = img.size
        if min(h, w) < PATCH_SIZE:
            img = img.resize((IMAGE_HEIGHT, IMAGE_HEIGHT), resample=Image.BILINEAR)
        rgb = np.asarray(img, dtype=np.uint8)
        cand_rng = np.random.default_rng((args.seed * 1_000_003 + idx * 9176 + 17) & 0xFFFFFFFFFFFFFFFF)
        patches, coords = generate_candidates(img, bit_plane_mode=args.bit_plane_mode, rng=cand_rng)
        scores = score_candidates(patches, "gradient", seed=args.seed, image_path=it["rel_path"])
        top5 = select_indices(scores, 5).tolist()
        rgb_list.append(rgb)
        coords_list.append(coords)
        top5_list.append(top5)

    # Compute exact clean baseline probabilities for k=1,3,5
    clean_probs = {k: [] for k in ks}
    for start in range(0, len(items), args.batch_size):
        end = min(start + args.batch_size, len(items))
        res_b = evaluate_exact_discrete_multi_k(
            model,
            rgb_list[start:end],
            coords_list[start:end],
            top5_list[start:end],
            ks=ks,
            bit_plane_mode=args.bit_plane_mode,
            device=device,
        )
        for k in ks:
            clean_probs[k].append(res_b[k])
    clean_probs = {k: np.concatenate(v, axis=0) for k, v in clean_probs.items()}
    print(
        f"[CLEAN] k=1: {classification_metrics(labels, clean_probs[1])['accuracy']*100:.2f}% | "
        f"k=3: {classification_metrics(labels, clean_probs[3])['accuracy']*100:.2f}% | "
        f"k=5: {classification_metrics(labels, clean_probs[5])['accuracy']*100:.2f}%",
        flush=True,
    )

    # Define attack matrix: (attack_key, steps, target_mode)
    # target_mode='single' perturbs top-1 patch only; 'adaptive_k5' jointly perturbs all top-5 patches
    configs = []
    for eps in args.eps_list:
        configs.append((f"bpda_fgsm_eps{eps}_single", eps, 1, "single"))
        configs.append((f"bpda_pgd{args.pgd_steps}_eps{eps}_single", eps, args.pgd_steps, "single"))
        configs.append((f"bpda_pgd{args.pgd_steps}_eps{eps}_adaptive_k5", eps, args.pgd_steps, "adaptive_k5"))

    all_results: Dict[str, Dict] = {}
    csv_rows: List[Dict] = []

    for c_idx, (atk_name, eps, steps, mode) in enumerate(configs, 1):
        t0 = time.time()
        k_atk = 1 if mode == "single" else 5
        alpha = max(1.0, float(eps) / 4.0)
        adv_probs_fixed_coords = {k: [] for k in ks}
        adv_probs_reselect = {k: [] for k in ks}
        psnrs: List[float] = []
        linfs: List[float] = []

        for start in range(0, len(items), args.batch_size):
            end = min(start + args.batch_size, len(items))
            b_size = end - start
            patch_batch = []
            for i in range(start, end):
                rgb = rgb_list[i]
                for ci in top5_list[i][:k_atk]:
                    top, left, h, w = coords_list[i][ci]
                    patch_batch.append(rgb[top : top + h, left : left + w])
            # [B*k_atk, 3, 32, 32] float in [0, 255]
            p_np = np.stack(patch_batch, axis=0)
            p_t = torch.from_numpy(p_np).permute(0, 3, 1, 2).float().to(device)
            y_t = torch.from_numpy(labels[start:end]).float().to(device)

            adv_p_uint8 = bpda_pgd_attack_patches(
                model,
                p_t,
                y_t,
                eps_255=float(eps),
                steps=steps,
                alpha_255=alpha,
                bit_plane_mode=args.bit_plane_mode,
                k_per_img=k_atk,
                mean_t=mean_t,
                std_t=std_t,
            )
            adv_p_np = adv_p_uint8.permute(0, 2, 3, 1).cpu().numpy().reshape(b_size, k_atk, PATCH_SIZE, PATCH_SIZE, 3)

            # Paste perturbed patches back into full RGB images cleanly (handling overlaps by averaging or clipping within eps)
            adv_rgbs = []
            reselect_coords = []
            reselect_top5 = []
            for bi, i in enumerate(range(start, end)):
                orig = rgb_list[i]
                adv_img = orig.copy()
                # Paste in reverse priority so top-1 patch wins any overlap
                for pj in range(k_atk - 1, -1, -1):
                    ci = top5_list[i][pj]
                    top, left, h, w = coords_list[i][ci]
                    adv_img[top : top + h, left : left + w] = adv_p_np[bi, pj]
                # Enforce exact L_inf <= eps in full image space
                diff = np.clip(adv_img.astype(np.int16) - orig.astype(np.int16), -eps, eps)
                adv_img = np.clip(orig.astype(np.int16) + diff, 0, 255).astype(np.uint8)
                adv_rgbs.append(adv_img)
                psnrs.append(compute_psnr(orig, adv_img))
                linfs.append(float(np.max(np.abs(diff))))

                # Also re-score candidates on the perturbed image (defender re-runs full LOTA pipeline!)
                cand_rng = np.random.default_rng((args.seed * 1_000_003 + i * 9176 + 17) & 0xFFFFFFFFFFFFFFFF)
                p_new, c_new = generate_candidates(
                    Image.fromarray(adv_img), bit_plane_mode=args.bit_plane_mode, rng=cand_rng
                )
                s_new = score_candidates(p_new, "gradient", seed=args.seed, image_path=items[i]["rel_path"])
                reselect_coords.append(c_new)
                reselect_top5.append(select_indices(s_new, 5).tolist())

            res_fixed = evaluate_exact_discrete_multi_k(
                model,
                adv_rgbs,
                coords_list[start:end],
                top5_list[start:end],
                ks=ks,
                bit_plane_mode=args.bit_plane_mode,
                device=device,
            )
            res_resel = evaluate_exact_discrete_multi_k(
                model,
                adv_rgbs,
                reselect_coords,
                reselect_top5,
                ks=ks,
                bit_plane_mode=args.bit_plane_mode,
                device=device,
            )
            for k in ks:
                adv_probs_fixed_coords[k].append(res_fixed[k])
                adv_probs_reselect[k].append(res_resel[k])

        entry = {
            "attack": atk_name,
            "eps_255": eps,
            "steps": steps,
            "target_mode": mode,
            "mean_psnr_db": round(float(np.mean([p for p in psnrs if np.isfinite(p)])) if any(np.isfinite(p) for p in psnrs) else 99.0, 2),
            "mean_linf_255": round(float(np.mean(linfs)), 2),
            "duration_sec": round(time.time() - t0, 2),
            "eval_reselect": {},
            "eval_fixed_coords": {},
        }
        for k in ks:
            st_re = compute_evasion_stats(labels, clean_probs[k], np.concatenate(adv_probs_reselect[k], axis=0))
            st_fx = compute_evasion_stats(labels, clean_probs[k], np.concatenate(adv_probs_fixed_coords[k], axis=0))
            entry["eval_reselect"][f"k{k}"] = st_re
            entry["eval_fixed_coords"][f"k{k}"] = st_fx
            csv_rows.append(
                {
                    "attack": atk_name,
                    "eps_255": eps,
                    "steps": steps,
                    "target_mode": mode,
                    "k": k,
                    "mean_psnr_db": entry["mean_psnr_db"],
                    "clean_acc_pct": round(st_re["clean_acc"] * 100, 2),
                    "adv_acc_reselect_pct": round(st_re["adv_acc"] * 100, 2),
                    "asr_reselect_pct": round(st_re["asr_overall"] * 100, 2),
                    "asr_fake2real_reselect_pct": round(st_re["asr_fake_to_real"] * 100, 2),
                    "adv_acc_fixed_pct": round(st_fx["adv_acc"] * 100, 2),
                    "asr_fixed_pct": round(st_fx["asr_overall"] * 100, 2),
                }
            )
        all_results[atk_name] = entry
        print(
            f"[{c_idx:02d}/{len(configs)}] {atk_name:28s} | PSNR={entry['mean_psnr_db']:5.2f}dB | "
            f"reselect k1={entry['eval_reselect']['k1']['adv_acc']*100:5.2f}% (ASR {entry['eval_reselect']['k1']['asr_overall']*100:5.2f}%) | "
            f"k5={entry['eval_reselect']['k5']['adv_acc']*100:5.2f}% (ASR {entry['eval_reselect']['k5']['asr_overall']*100:5.2f}%) | "
            f"{entry['duration_sec']:.1f}s",
            flush=True,
        )

        is_done = c_idx == len(configs)
        atomic_write_json(
            str(args.output_dir / "metrics.json"),
            {
                "exp_id": exp_id,
                "seed": args.seed,
                "bit_plane_mode": args.bit_plane_mode,
                "weights": str(args.weights),
                "num_samples": len(items),
                "results": all_results,
                "duration_sec": round(time.time() - t_all, 2),
                "success": is_done,
            },
        )
        tmp_csv = str(args.output_dir / "summary.csv") + ".tmp"
        with open(tmp_csv, "w", newline="", encoding="utf-8") as cf:
            w = csv.DictWriter(cf, fieldnames=list(csv_rows[0].keys()))
            w.writeheader()
            w.writerows(csv_rows)
        os.replace(tmp_csv, args.output_dir / "summary.csv")
        atomic_write_json(
            str(args.output_dir / "run_manifest.json"),
            build_run_manifest(
                exp_id=exp_id,
                stage="atk",
                repo_dir=REPO_DIR,
                config_dict={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                dataset_info={"image_root": str(args.image_root), "num_samples": len(items), "per_class": args.per_class},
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

    print(f"[DONE] White-box BPDA evaluation complete in {(time.time()-t_all)/60:.1f} min.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
