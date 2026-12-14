#!/usr/bin/env python3
"""Train LOTA-Gate (Bit-Integrity Gated Dual-Expert MoE) on GenImage SD1.5.

Freezes both:
  - clean_expert  : Vanilla low3 LOTA (~99.8% clean ACC)
  - robust_expert : LOTA-DualPlane dual6 (~67.3% across 18 corruptions/LSB attacks)

Trains ONLY the lightweight BitIntegrityEncoder + GateMLP + RobustCalibrator (~0.7M params)
to preserve near-original clean accuracy while routing perturbed patches to the robust expert.
"""

from __future__ import annotations

import argparse
import io
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Tuple

import numpy as np
from PIL import Image, ImageFile, ImageFilter
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ImageFile.LOAD_TRUNCATED_IMAGES = True

REPO_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

import util as toolkit  # noqa: E402
from src.improve.scoring import IMAGE_HEIGHT, PATCH_SIZE, extract_bit_plane_image, patch_to_tensor  # noqa: E402
from src.robustness.models import DualGateLOTA, safe_torch_load  # noqa: E402
from src.utils.manifest import (  # noqa: E402
    atomic_write_json,
    build_run_manifest,
    sync_files_to_drive,
    utc_now_iso,
)


def _atomic_torch_save(obj, path: str) -> None:
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _apply_gate_aug(img: Image.Image) -> Tuple[Image.Image, float]:
    """Return (possibly_corrupted_image, is_clean_flag in {0.0, 1.0})."""
    r = random.random()
    if r < 0.40:
        return img, 1.0
    if r < 0.60:
        q = random.randint(50, 95)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=q)
        buf.seek(0)
        with Image.open(buf) as dec:
            out = dec.convert("RGB")
            out.load()
        return out, 0.0
    if r < 0.70:
        scale = random.uniform(0.5, 0.9)
        w, h = img.size
        down = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), resample=Image.BILINEAR)
        return down.resize((w, h), resample=Image.BILINEAR), 0.0
    if r < 0.80:
        arr = np.asarray(img, dtype=np.float32)
        sigma = random.uniform(0.5, 6.0)
        noise = np.random.normal(0.0, sigma, size=arr.shape).astype(np.float32)
        return Image.fromarray(np.clip(np.rint(arr + noise), 0, 255).astype(np.uint8)), 0.0
    if r < 0.86:
        return img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.3, 1.0))), 0.0

    # 14% LSB-1/2/3 zeroing or randomization
    arr = np.asarray(img, dtype=np.uint8)
    b = random.randint(1, 3)
    mask = np.uint8((~((1 << b) - 1)) & 0xFF)
    if random.random() < 0.5:
        return Image.fromarray((arr & mask).astype(np.uint8)), 0.0
    rand_bits = np.random.randint(0, 1 << b, size=arr.shape, dtype=np.uint8)
    return Image.fromarray(((arr & mask) | rand_bits).astype(np.uint8)), 0.0


class GateSD15Dataset(Dataset):
    def __init__(
        self,
        root_dir: Path,
        split: str,
        *,
        is_train: bool,
        max_per_class: int = 0,
        val_corruption: str = "clean",
    ):
        self.is_train = is_train
        self.val_corruption = val_corruption
        base = root_dir / "Stable_Diffusion_v1.5" / split
        nat = sorted(str(base / "nature" / f) for f in os.listdir(base / "nature"))
        ai = sorted(str(base / "ai" / f) for f in os.listdir(base / "ai"))
        if max_per_class > 0:
            nat = nat[:max_per_class]
            ai = ai[:max_per_class]
        self.paths = nat + ai
        self.labels = [1.0] * len(nat) + [0.0] * len(ai)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        try:
            with open(self.paths[idx], "rb") as f:
                img = Image.open(f).convert("RGB")
        except Exception:
            img = Image.new("RGB", (256, 256), (0, 0, 0))

        is_clean = 1.0
        if self.is_train:
            img, is_clean = _apply_gate_aug(img)
        elif self.val_corruption == "jpeg75":
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=75)
            buf.seek(0)
            img = Image.open(buf).convert("RGB")
            is_clean = 0.0
        elif self.val_corruption == "lsb_rand_3":
            arr = np.asarray(img, dtype=np.uint8)
            rng = np.random.default_rng(idx + 12345)
            rb = rng.integers(0, 8, size=arr.shape, dtype=np.uint8)
            img = Image.fromarray(((arr & np.uint8(0xF8)) | rb).astype(np.uint8))
            is_clean = 0.0
        elif self.val_corruption == "gauss_noise_2":
            arr = np.asarray(img, dtype=np.float32)
            rng = np.random.default_rng(idx + 54321)
            noise = rng.normal(0.0, 2.0, size=arr.shape).astype(np.float32)
            img = Image.fromarray(np.clip(np.rint(arr + noise), 0, 255).astype(np.uint8))
            is_clean = 0.0

        w, h = img.size
        if min(h, w) < PATCH_SIZE:
            img = img.resize((IMAGE_HEIGHT, IMAGE_HEIGHT), resample=Image.BILINEAR)
            w, h = IMAGE_HEIGHT, IMAGE_HEIGHT
        top = random.randint(0, h - PATCH_SIZE)
        left = random.randint(0, w - PATCH_SIZE)
        crop = img.crop((left, top, left + PATCH_SIZE, top + PATCH_SIZE))
        patch_bp = extract_bit_plane_image(np.asarray(crop, dtype=np.uint8), bit_plane_mode="dual6")
        tensor = patch_to_tensor(patch_bp, image_height=IMAGE_HEIGHT)
        return (
            tensor,
            torch.tensor(self.labels[idx], dtype=torch.float32),
            torch.tensor(is_clean, dtype=torch.float32),
        )


def eval_gate_loader(model: DualGateLOTA, loader, device, use_amp: bool, amp_dtype) -> Tuple[float, float]:
    model.eval()
    correct = total = 0
    g_sum = 0.0
    with torch.no_grad():
        for x, y, _ in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            if use_amp:
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                    logits, aux = model(x, return_aux=True)
            else:
                logits, aux = model(x, return_aux=True)
            probs = torch.sigmoid(logits.ravel().float())
            ok = ((probs > 0.5) & (y == 1)) | ((probs < 0.5) & (y == 0))
            correct += int(ok.sum().item())
            total += int(y.numel())
            g_sum += float(aux["g"].sum().item())
    return correct / max(total, 1), g_sum / max(total, 1)


def parse_args():
    p = argparse.ArgumentParser(description="Train LOTA-Gate Bit-Integrity Dual-Expert MoE")
    p.add_argument("--image-root", type=Path, default=Path("/content/data/GenImage"))
    p.add_argument("--clean-weights", type=Path, required=True, help="Frozen vanilla low3 LOTA weights")
    p.add_argument("--robust-weights", type=Path, required=True, help="Frozen DualPlane dual6 weights")
    p.add_argument("--save-path", type=Path, required=True)
    p.add_argument("--exp-id", type=str, default=None)
    p.add_argument("--drive-backup-dir", type=str, default=None)
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--clean-weight", type=float, default=2.0)
    p.add_argument("--gate-loss-weight", type=float, default=0.3)
    p.add_argument("--refiner-loss-weight", type=float, default=0.3)
    p.add_argument("--max-train-per-class", type=int, default=0, help="0 = full SD1.5 train")
    p.add_argument("--max-val-per-class", type=int, default=2000)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--amp", action="store_true", default=False)
    p.add_argument("--cudnn-benchmark", action="store_true", default=False)
    p.add_argument("--gpu-id", type=str, default="0")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args.gpu_id:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)

    started_at = utc_now_iso()
    t_all = time.time()
    os.makedirs(args.save_path, exist_ok=True)
    exp_id = args.exp_id or args.save_path.name

    torch.set_num_threads(2)
    toolkit.set_random_seed(args.seed)
    if args.cudnn_benchmark:
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(args.amp and device.type == "cuda")
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    model = DualGateLOTA(pretrained_backbone=False)
    load_info = model.load_experts(str(args.clean_weights), str(args.robust_weights))
    model.to(device)

    n_train_params = sum(p.numel() for p in model.trainable_parameters())
    n_total_params = sum(p.numel() for p in model.parameters())
    print(
        f"[LOTA-GATE] Loaded frozen experts ({load_info}) | trainable={n_train_params:,} / total={n_total_params:,}",
        flush=True,
    )

    train_ds = GateSD15Dataset(
        args.image_root, "train", is_train=True, max_per_class=args.max_train_per_class
    )
    val_clean_ds = GateSD15Dataset(
        args.image_root, "val", is_train=False, max_per_class=args.max_val_per_class, val_corruption="clean"
    )
    val_jpeg_ds = GateSD15Dataset(
        args.image_root, "val", is_train=False, max_per_class=args.max_val_per_class, val_corruption="jpeg75"
    )
    val_lsb3_ds = GateSD15Dataset(
        args.image_root, "val", is_train=False, max_per_class=args.max_val_per_class, val_corruption="lsb_rand_3"
    )
    val_noise_ds = GateSD15Dataset(
        args.image_root, "val", is_train=False, max_per_class=args.max_val_per_class, val_corruption="gauss_noise_2"
    )

    nw = args.num_workers
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=nw, pin_memory=True, persistent_workers=(nw > 0)
    )
    val_clean_loader = DataLoader(val_clean_ds, batch_size=args.batch_size, shuffle=False, num_workers=nw, pin_memory=True)
    val_jpeg_loader = DataLoader(val_jpeg_ds, batch_size=args.batch_size, shuffle=False, num_workers=nw, pin_memory=True)
    val_lsb3_loader = DataLoader(val_lsb3_ds, batch_size=args.batch_size, shuffle=False, num_workers=nw, pin_memory=True)
    val_noise_loader = DataLoader(val_noise_ds, batch_size=args.batch_size, shuffle=False, num_workers=nw, pin_memory=True)

    optimizer = torch.optim.AdamW(model.trainable_parameters(), lr=args.lr, weight_decay=1e-4)
    total_steps = max(len(train_loader) * args.epochs, 1)
    warmup_steps = min(200, max(total_steps // 10, 1))

    def _lr_at_step(step: int) -> float:
        if step < warmup_steps:
            return args.lr * float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        return args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0))))

    start_epoch = 1
    global_step = 0
    best_score = -1.0
    best_epoch = 0
    history = []

    if args.resume and args.resume.is_file():
        ckpt = safe_torch_load(str(args.resume))
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        global_step = int(ckpt.get("global_step", (start_epoch - 1) * len(train_loader)))
        best_score = float(ckpt.get("best_score", -1.0))
        best_epoch = int(ckpt.get("best_epoch", 0))
        history = list(ckpt.get("history", []))
        print(f"[RESUME] Resuming LOTA-Gate at epoch {start_epoch}/{args.epochs} (best_score={best_score:.4f})", flush=True)

    best_path = str(args.save_path / "Network_best.pth")
    last_path = str(args.save_path / "last_checkpoint.pth")

    for epoch in range(start_epoch, args.epochs + 1):
        ep_t0 = time.time()
        model.train()  # keeps frozen experts in eval()
        running_loss = 0.0
        n_batches = len(train_loader)

        for bi, (x, y, is_clean) in enumerate(train_loader, 1):
            lr_now = _lr_at_step(global_step)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now
            global_step += 1

            optimizer.zero_grad(set_to_none=True)
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            is_clean = is_clean.to(device, non_blocking=True)

            if use_amp:
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                    logits, aux = model(x, return_aux=True)
            else:
                logits, aux = model(x, return_aux=True)

            z_final = logits.ravel().float()
            sample_w = torch.where(is_clean > 0.5, args.clean_weight, 1.0)
            loss_cls = (F.binary_cross_entropy_with_logits(z_final, y, reduction="none") * sample_w).mean()
            loss_gate = F.binary_cross_entropy_with_logits(aux["g_logit"], is_clean)

            corr_mask = (is_clean < 0.5).float()
            loss_ref = (
                F.binary_cross_entropy_with_logits(aux["z_robust_cal"], y, reduction="none") * corr_mask
            ).sum() / corr_mask.sum().clamp_min(1.0)

            loss = loss_cls + args.gate_loss_weight * loss_gate + args.refiner_loss_weight * loss_ref
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), max_norm=2.0)
            optimizer.step()
            running_loss += float(loss.item())

            if bi == 1 or bi % 500 == 0 or bi == n_batches:
                print(
                    f"[LOTA-GATE] Ep {epoch:02d}/{args.epochs:02d} | Iter {bi:04d}/{n_batches:04d} | "
                    f"loss={loss.item():.4f} (cls={loss_cls.item():.4f}, gate={loss_gate.item():.4f}, ref={loss_ref.item():.4f}) | lr={lr_now:.2e}",
                    flush=True,
                )

        acc_clean, g_clean = eval_gate_loader(model, val_clean_loader, device, use_amp, amp_dtype)
        acc_jpeg, g_jpeg = eval_gate_loader(model, val_jpeg_loader, device, use_amp, amp_dtype)
        acc_lsb3, g_lsb3 = eval_gate_loader(model, val_lsb3_loader, device, use_amp, amp_dtype)
        acc_noise, g_noise = eval_gate_loader(model, val_noise_loader, device, use_amp, amp_dtype)

        rob_mean = (acc_jpeg + acc_lsb3 + acc_noise) / 3.0
        sel_score = 0.5 * acc_clean + 0.5 * rob_mean
        if sel_score > best_score:
            best_score = sel_score
            best_epoch = epoch
            _atomic_torch_save(model.state_dict(), best_path)

        rec = {
            "epoch": epoch,
            "train_avg_loss": round(running_loss / max(n_batches, 1), 6),
            "val_clean_acc": round(acc_clean, 6),
            "val_jpeg75_acc": round(acc_jpeg, 6),
            "val_lsb_rand_3_acc": round(acc_lsb3, 6),
            "val_gauss_noise_2_acc": round(acc_noise, 6),
            "val_mean_g_clean": round(g_clean, 4),
            "val_mean_g_jpeg75": round(g_jpeg, 4),
            "val_mean_g_lsb_rand_3": round(g_lsb3, 4),
            "val_mean_g_gauss_noise_2": round(g_noise, 4),
            "selection_score": round(sel_score, 6),
            "epoch_duration_sec": round(time.time() - ep_t0, 2),
        }
        history.append(rec)
        print(
            f"[VAL-GATE] Ep {epoch:02d} | clean={acc_clean*100:.2f}% (g={g_clean:.3f}) | "
            f"jpeg75={acc_jpeg*100:.2f}% (g={g_jpeg:.3f}) | lsb3={acc_lsb3*100:.2f}% (g={g_lsb3:.3f}) | "
            f"noise2={acc_noise*100:.2f}% (g={g_noise:.3f}) | score={sel_score*100:.2f}% (best Ep {best_epoch:02d}) | {rec['epoch_duration_sec']/60:.1f}m",
            flush=True,
        )

        _atomic_torch_save(
            {
                "epoch": epoch,
                "global_step": global_step,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_score": best_score,
                "best_epoch": best_epoch,
                "history": history,
            },
            last_path,
        )
        is_final = epoch == args.epochs
        atomic_write_json(
            str(args.save_path / "metrics.json"),
            {
                "exp_id": exp_id,
                "defense": "lota_gate",
                "bit_plane_mode": "dual6_gate",
                "trainable_params": n_train_params,
                "total_params": n_total_params,
                "best_epoch": best_epoch,
                "best_score": round(best_score, 6),
                "history": history,
                "success": is_final,
            },
        )
        atomic_write_json(
            str(args.save_path / "run_manifest.json"),
            build_run_manifest(
                exp_id=exp_id,
                stage="def",
                repo_dir=REPO_DIR,
                config_dict={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                dataset_info={
                    "image_root": str(args.image_root),
                    "train_samples": len(train_ds),
                    "val_samples": len(val_clean_ds),
                },
                weights_path=best_path,
                seeds=[args.seed],
                started_at=started_at,
                finished_at=utc_now_iso() if is_final else None,
                duration_sec=time.time() - t_all,
                success=is_final,
            ),
        )
        sync_files_to_drive(
            str(args.save_path),
            args.drive_backup_dir,
            ["run_manifest.json", "metrics.json", "Network_best.pth", "last_checkpoint.pth", "run.log"],
        )

    print(f"[DONE] LOTA-Gate training finished in {(time.time()-t_all)/60:.1f} min.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
