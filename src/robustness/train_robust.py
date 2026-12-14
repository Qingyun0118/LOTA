#!/usr/bin/env python3
"""Defense training for LOTA robustness on SD1.5:
  - aug_ft     : Corruption + LSB-jitter robust fine-tuning on standard low3 bit-planes.
  - dual_plane : Bit-Resilient Multi-Plane LOTA (low3 bits 0..2 + mid3 bits 3..5) with
                 corruption + full LSB-1/2/3 wipe/randomization augmentation.

Supports bf16 AMP, cudnn_benchmark, per-epoch checkpointing, --resume, and Drive cold mirroring.
"""

from __future__ import annotations

import argparse
import io
import os
import random
import sys
import time
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageFile, ImageFilter
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

ImageFile.LOAD_TRUNCATED_IMAGES = True

REPO_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

import util as toolkit  # noqa: E402
from src.improve.scoring import IMAGE_HEIGHT, PATCH_SIZE, extract_bit_plane_image, patch_to_tensor  # noqa: E402
from src.robustness.models import build_lota_model, load_lota_weights, safe_torch_load  # noqa: E402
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


def _apply_random_robust_aug(img: Image.Image, defense: str) -> Image.Image:
    """Stochastic defense augmentation covering clean, JPEG, resize, Gaussian noise/blur, and LSB attacks."""
    r = random.random()
    if r < 0.30:
        # 30% clean to preserve high clean accuracy
        return img
    if r < 0.55:
        # 25% JPEG Q in [50, 95]
        q = random.randint(50, 95)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=q)
        buf.seek(0)
        with Image.open(buf) as dec:
            out = dec.convert("RGB")
            out.load()
        return out
    if r < 0.70:
        # 15% resize roundtrip in [0.5, 0.9]
        scale = random.uniform(0.5, 0.9)
        w, h = img.size
        down = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), resample=Image.BILINEAR)
        return down.resize((w, h), resample=Image.BILINEAR)
    if r < 0.82:
        # 12% Gaussian noise sigma in [0.5, 6.0]
        arr = np.asarray(img, dtype=np.float32)
        sigma = random.uniform(0.5, 6.0)
        noise = np.random.normal(0.0, sigma, size=arr.shape).astype(np.float32)
        return Image.fromarray(np.clip(np.rint(arr + noise), 0, 255).astype(np.uint8))
    if r < 0.88:
        # 6% Gaussian blur radius in [0.3, 1.0]
        return img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.3, 1.0)))

    # 12% LSB structural perturbation:
    # For aug_ft (low3 only), only bits 1..2 jitter so signal isn't completely zeroed during training;
    # For dual_plane (low3 + mid3), include full 1..3 bit zeroing/randomization so mid3 learns to carry signal!
    arr = np.asarray(img, dtype=np.uint8)
    max_b = 3 if defense == "dual_plane" else 2
    b = random.randint(1, max_b)
    mask = np.uint8((~((1 << b) - 1)) & 0xFF)
    if random.random() < 0.5:
        return Image.fromarray((arr & mask).astype(np.uint8))
    rand_bits = np.random.randint(0, 1 << b, size=arr.shape, dtype=np.uint8)
    return Image.fromarray(((arr & mask) | rand_bits).astype(np.uint8))


class RobustSD15Dataset(Dataset):
    def __init__(
        self,
        root_dir: Path,
        split: str,
        *,
        bit_plane_mode: str,
        defense: str,
        is_train: bool,
        max_per_class: int = 0,
        val_corruption: str = "clean",
    ):
        self.bit_plane_mode = bit_plane_mode
        self.defense = defense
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

        if self.is_train:
            img = _apply_random_robust_aug(img, self.defense)
        elif self.val_corruption == "jpeg75":
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=75)
            buf.seek(0)
            img = Image.open(buf).convert("RGB")
        elif self.val_corruption == "lsb_rand_3":
            arr = np.asarray(img, dtype=np.uint8)
            rng = np.random.default_rng(idx + 12345)
            rb = rng.integers(0, 8, size=arr.shape, dtype=np.uint8)
            img = Image.fromarray(((arr & np.uint8(0xF8)) | rb).astype(np.uint8))

        # Fast mathematically equivalent random 32x32 crop before bit-plane extraction
        w, h = img.size
        if min(h, w) < PATCH_SIZE:
            img = img.resize((IMAGE_HEIGHT, IMAGE_HEIGHT), resample=Image.BILINEAR)
            w, h = IMAGE_HEIGHT, IMAGE_HEIGHT
        top = random.randint(0, h - PATCH_SIZE)
        left = random.randint(0, w - PATCH_SIZE)
        crop = img.crop((left, top, left + PATCH_SIZE, top + PATCH_SIZE))
        patch_bp = extract_bit_plane_image(np.asarray(crop, dtype=np.uint8), bit_plane_mode=self.bit_plane_mode)
        tensor = patch_to_tensor(patch_bp, image_height=IMAGE_HEIGHT)
        return tensor, torch.tensor(self.labels[idx], dtype=torch.float32)


def eval_loader(model, loader, device, use_amp, amp_dtype) -> float:
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            if use_amp:
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                    logits = model(x).ravel()
            else:
                logits = model(x).ravel()
            probs = torch.sigmoid(logits.float())
            ok = ((probs > 0.5) & (y == 1)) | ((probs < 0.5) & (y == 0))
            correct += int(ok.sum().item())
            total += int(y.numel())
    return correct / max(total, 1)


def parse_args():
    p = argparse.ArgumentParser(description="Robust defense training for LOTA")
    p.add_argument("--defense", choices=("aug_ft", "dual_plane"), required=True)
    p.add_argument("--image-root", type=Path, default=Path("/content/data/GenImage"))
    p.add_argument("--init-weights", type=Path, required=True)
    p.add_argument("--save-path", type=Path, required=True)
    p.add_argument("--exp-id", type=str, default=None)
    p.add_argument("--drive-backup-dir", type=str, default=None)
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=5e-5)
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
    bit_plane_mode = "dual6" if args.defense == "dual_plane" else "low3"

    torch.set_num_threads(2)
    toolkit.set_random_seed(args.seed)
    if args.cudnn_benchmark:
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(args.amp and device.type == "cuda")
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    model = build_lota_model(bit_plane_mode, pretrained_backbone=False)
    model, load_info = load_lota_weights(
        model, str(args.init_weights), bit_plane_mode=bit_plane_mode, allow_3ch_warmstart=True
    )
    model.to(device)
    print(f"[DEFENSE] {args.defense} ({bit_plane_mode}) warm-started from {args.init_weights} ({load_info})", flush=True)

    train_ds = RobustSD15Dataset(
        args.image_root, "train", bit_plane_mode=bit_plane_mode, defense=args.defense,
        is_train=True, max_per_class=args.max_train_per_class,
    )
    val_clean_ds = RobustSD15Dataset(
        args.image_root, "val", bit_plane_mode=bit_plane_mode, defense=args.defense,
        is_train=False, max_per_class=args.max_val_per_class, val_corruption="clean",
    )
    val_jpeg_ds = RobustSD15Dataset(
        args.image_root, "val", bit_plane_mode=bit_plane_mode, defense=args.defense,
        is_train=False, max_per_class=args.max_val_per_class, val_corruption="jpeg75",
    )
    val_lsb3_ds = RobustSD15Dataset(
        args.image_root, "val", bit_plane_mode=bit_plane_mode, defense=args.defense,
        is_train=False, max_per_class=args.max_val_per_class, val_corruption="lsb_rand_3",
    )

    nw = args.num_workers
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=nw, pin_memory=True, persistent_workers=(nw > 0))
    val_clean_loader = DataLoader(val_clean_ds, batch_size=args.batch_size, shuffle=False, num_workers=nw, pin_memory=True)
    val_jpeg_loader = DataLoader(val_jpeg_ds, batch_size=args.batch_size, shuffle=False, num_workers=nw, pin_memory=True)
    val_lsb3_loader = DataLoader(val_lsb3_ds, batch_size=args.batch_size, shuffle=False, num_workers=nw, pin_memory=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = toolkit.bceLoss()
    start_epoch = 1
    best_score = -1.0
    best_epoch = 0
    history = []

    if args.resume and args.resume.is_file():
        ckpt = safe_torch_load(str(args.resume))
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_score = float(ckpt.get("best_score", -1.0))
        best_epoch = int(ckpt.get("best_epoch", 0))
        history = list(ckpt.get("history", []))
        print(f"[RESUME] Resuming {args.defense} at epoch {start_epoch}/{args.epochs} (best_score={best_score:.4f})", flush=True)

    best_path = str(args.save_path / "Network_best.pth")
    last_path = str(args.save_path / "last_checkpoint.pth")

    for epoch in range(start_epoch, args.epochs + 1):
        ep_t0 = time.time()
        # Cosine / poly decay that doesn't drop to 0 on final epoch
        lr = args.lr * (1.0 - (epoch - 1) / max(args.epochs, 1)) ** 0.9
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        model.train()
        running_loss = 0.0
        n_batches = len(train_loader)
        for bi, (x, y) in enumerate(train_loader, 1):
            optimizer.zero_grad(set_to_none=True)
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            if use_amp:
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                    logits = model(x).ravel()
                    loss = loss_fn(logits, y)
            else:
                logits = model(x).ravel()
                loss = loss_fn(logits, y)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item())
            if bi == 1 or bi % 500 == 0 or bi == n_batches:
                print(
                    f"[DEF-{args.defense}] Ep {epoch:02d}/{args.epochs:02d} | Iter {bi:04d}/{n_batches:04d} | loss={loss.item():.5f}",
                    flush=True,
                )

        acc_clean = eval_loader(model, val_clean_loader, device, use_amp, amp_dtype)
        acc_jpeg = eval_loader(model, val_jpeg_loader, device, use_amp, amp_dtype)
        acc_lsb3 = eval_loader(model, val_lsb3_loader, device, use_amp, amp_dtype)
        # Selection score balances clean + JPEG75 (+ LSB3 for dual_plane)
        sel_score = (acc_clean + acc_jpeg + acc_lsb3) / 3.0 if args.defense == "dual_plane" else (acc_clean + acc_jpeg) / 2.0
        if sel_score > best_score:
            best_score = sel_score
            best_epoch = epoch
            _atomic_torch_save(model.state_dict(), best_path)

        rec = {
            "epoch": epoch,
            "lr": lr,
            "train_avg_loss": round(running_loss / max(n_batches, 1), 6),
            "val_clean_acc": round(acc_clean, 6),
            "val_jpeg75_acc": round(acc_jpeg, 6),
            "val_lsb_rand_3_acc": round(acc_lsb3, 6),
            "selection_score": round(sel_score, 6),
            "epoch_duration_sec": round(time.time() - ep_t0, 2),
        }
        history.append(rec)
        print(
            f"[VAL] Ep {epoch:02d} | clean={acc_clean*100:.2f}% | jpeg75={acc_jpeg*100:.2f}% | "
            f"lsb_rand_3={acc_lsb3*100:.2f}% | score={sel_score*100:.2f}% (best Ep {best_epoch:02d}) | {rec['epoch_duration_sec']/60:.1f}m",
            flush=True,
        )

        _atomic_torch_save(
            {
                "epoch": epoch,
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
                "defense": args.defense,
                "bit_plane_mode": bit_plane_mode,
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
                dataset_info={"image_root": str(args.image_root), "train_samples": len(train_ds), "val_samples": len(val_clean_ds)},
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

    print(f"[DONE] Defense training {args.defense} finished in {(time.time()-t_all)/60:.1f} min.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
