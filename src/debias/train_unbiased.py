#!/usr/bin/env python3
"""Train LOTA on Unbiased-GenImage SD1.5 splits (disjoint from all 8 test subsets).

Supports matched controlled comparison on the EXACT same image list:
  - format_mode='unbiased' : nature untouched (QF=96, 4:4:4), ai PNG compressed ONCE to JPEG Q=96 (4:4:4)
  - format_mode='biased'   : nature untouched (QF=96, 4:4:4), ai PNG untouched (pure format-bias control!)
  - format_mode='both_j96' : both classes compressed to JPEG Q=96 (4:4:4)
"""

from __future__ import annotations

import argparse
import csv
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
from PIL import Image, ImageFile
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

ImageFile.LOAD_TRUNCATED_IMAGES = True

REPO_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

import util as toolkit  # noqa: E402
from src.debias.common import jpeg_compress  # noqa: E402
from src.improve.scoring import IMAGE_HEIGHT, PATCH_SIZE, extract_bit_plane_image, patch_to_tensor  # noqa: E402
from src.robustness.models import build_lota_model, safe_torch_load  # noqa: E402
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


def _load_csv_rows(path: Path, max_per_class: int = 0) -> List[Dict]:
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({"path": r["path"], "label": int(r["label"]), "cls": r["cls"]})
    if max_per_class > 0:
        nat = [r for r in rows if r["label"] == 1][:max_per_class]
        ai = [r for r in rows if r["label"] == 0][:max_per_class]
        rows = nat + ai
    return rows


class UnbiasedSD15Dataset(Dataset):
    def __init__(
        self,
        rows: List[Dict],
        *,
        bit_plane_mode: str,
        format_mode: str,
        jpeg_quality: int,
        subsampling: int,
        is_train: bool,
        seed: int = 42,
    ):
        self.rows = rows
        self.bit_plane_mode = bit_plane_mode
        self.format_mode = format_mode
        self.jpeg_quality = jpeg_quality
        self.subsampling = subsampling
        self.is_train = is_train
        self.seed = seed
        self._norm = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

    def __len__(self) -> int:
        return len(self.rows)

    def _to_patch_tensor(self, img_rgb: Image.Image, idx: int) -> torch.Tensor:
        w, h = img_rgb.size
        if min(h, w) < PATCH_SIZE:
            img_rgb = img_rgb.resize((IMAGE_HEIGHT, IMAGE_HEIGHT), resample=Image.BILINEAR)
            w, h = img_rgb.size
        if self.is_train:
            top = random.randint(0, h - PATCH_SIZE)
            left = random.randint(0, w - PATCH_SIZE)
            crop = img_rgb.crop((left, top, left + PATCH_SIZE, top + PATCH_SIZE))
            bp = extract_bit_plane_image(np.asarray(crop, dtype=np.uint8), bit_plane_mode=self.bit_plane_mode)
            return patch_to_tensor(bp)
        # Deterministic max-gradient validation patch across 64 candidates
        rng = np.random.default_rng((self.seed * 1_000_003 + idx * 9176 + 17) & 0xFFFFFFFFFFFFFFFF)
        bp_full = extract_bit_plane_image(np.asarray(img_rgb, dtype=np.uint8), bit_plane_mode=self.bit_plane_mode)
        tops = rng.integers(0, h - PATCH_SIZE + 1, size=64)
        lefts = rng.integers(0, w - PATCH_SIZE + 1, size=64)
        best_score = -1
        best_patch = None
        for t, l in zip(tops, lefts):
            p = bp_full[int(t) : int(t) + PATCH_SIZE, int(l) : int(l) + PATCH_SIZE]
            v = p.astype(np.int64)
            sc = int(
                np.abs(v[:, :-1, :] - v[:, 1:, :]).sum()
                + np.abs(v[:-1, :, :] - v[1:, :, :]).sum()
                + np.abs(v[:-1, :-1, :] - v[1:, 1:, :]).sum()
                + np.abs(v[1:, :-1, :] - v[:-1, 1:, :]).sum()
            )
            if sc > best_score:
                best_score = sc
                best_patch = p
        return patch_to_tensor(best_patch)

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        try:
            with Image.open(row["path"]) as im:
                rgb = im.convert("RGB")
                rgb.load()
        except Exception:
            rgb = Image.new("RGB", (256, 256), (0, 0, 0))

        is_ai = row["label"] == 0
        if self.format_mode == "unbiased" and is_ai:
            rgb = jpeg_compress(rgb, self.jpeg_quality, subsampling=self.subsampling)
        elif self.format_mode == "both_j96":
            rgb = jpeg_compress(rgb, self.jpeg_quality, subsampling=self.subsampling)

        return self._to_patch_tensor(rgb, idx), torch.tensor(float(row["label"]), dtype=torch.float32)


def _evaluate(model: torch.nn.Module, loader: DataLoader, device: torch.device, use_amp: bool, amp_dtype: torch.dtype) -> Dict:
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            if use_amp:
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                    logits = model(xb).squeeze(-1)
            else:
                logits = model(xb).squeeze(-1)
            ps.append(torch.sigmoid(logits.float()).cpu().numpy())
            ys.append(yb.numpy())
    probs = np.concatenate(ps)
    labels = np.concatenate(ys)
    preds = (probs >= 0.5).astype(np.float32)
    rrec = float((preds[labels == 1] == 1).mean())
    frec = float((preds[labels == 0] == 0).mean())
    acc = float((preds == labels).mean())
    try:
        from sklearn.metrics import roc_auc_score
        auc = float(roc_auc_score(labels, probs))
    except Exception:
        auc = float("nan")
    return {"acc": acc * 100.0, "real_recall": rrec * 100.0, "fake_recall": frec * 100.0, "auroc": auc}


def main() -> int:
    parser = argparse.ArgumentParser(description="Train LOTA on Unbiased-GenImage SD1.5")
    parser.add_argument("--train-csv", type=Path, required=True)
    parser.add_argument("--val-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--exp-id", type=str, default=None)
    parser.add_argument("--drive-backup-dir", type=str, default=None)
    parser.add_argument("--bit-plane-mode", choices=("low3", "mid3", "dual6"), default="low3")
    parser.add_argument("--format-mode", choices=("unbiased", "biased", "both_j96"), default="unbiased")
    parser.add_argument("--jpeg-quality", type=int, default=96)
    parser.add_argument("--subsampling", type=int, default=0, help="0=4:4:4 (matches ImageNet QF=96), 2=4:2:0")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train-per-class", type=int, default=0)
    parser.add_argument("--max-val-per-class", type=int, default=0)
    parser.add_argument("--amp", action="store_true", default=False)
    parser.add_argument("--resume", type=Path, default=None)
    args = parser.parse_args()

    toolkit.set_random_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(args.amp and device.type == "cuda")
    # Prefer bf16 only on Ampere+ (SM>=8.0); use fp16 + GradScaler on T4 (SM 7.5)
    cc_major = torch.cuda.get_device_capability(0)[0] if device.type == "cuda" else 0
    amp_dtype = torch.bfloat16 if (use_amp and cc_major >= 8 and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    exp_id = args.exp_id or args.output_dir.name
    started_at = utc_now_iso()
    t0 = time.time()

    train_rows = _load_csv_rows(args.train_csv, max_per_class=args.max_train_per_class)
    val_rows = _load_csv_rows(args.val_csv, max_per_class=args.max_val_per_class)
    print(
        f"[INIT] exp_id={exp_id} | mode={args.bit_plane_mode} | format={args.format_mode} (Q={args.jpeg_quality}, sub={args.subsampling}) | "
        f"train={len(train_rows)} | val={len(val_rows)} | epochs={args.epochs} | amp={use_amp} ({amp_dtype})",
        flush=True,
    )

    train_ds = UnbiasedSD15Dataset(
        train_rows,
        bit_plane_mode=args.bit_plane_mode,
        format_mode=args.format_mode,
        jpeg_quality=args.jpeg_quality,
        subsampling=args.subsampling,
        is_train=True,
        seed=args.seed,
    )
    val_ds = UnbiasedSD15Dataset(
        val_rows,
        bit_plane_mode=args.bit_plane_mode,
        format_mode=args.format_mode,
        jpeg_quality=args.jpeg_quality,
        subsampling=args.subsampling,
        is_train=False,
        seed=args.seed,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=(args.num_workers > 0),
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=(args.num_workers > 0),
    )

    net = build_lota_model(args.bit_plane_mode, pretrained_backbone=True).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    criterion = torch.nn.BCEWithLogitsLoss()

    start_epoch = 0
    best_acc = -1.0
    best_epoch = -1
    history = []

    if args.resume and args.resume.is_file():
        ck = safe_torch_load(str(args.resume))
        net.load_state_dict(ck["model_state_dict"], strict=True)
        optimizer.load_state_dict(ck["optimizer_state_dict"])
        start_epoch = int(ck["epoch"]) + 1
        best_acc = float(ck.get("best_acc", -1.0))
        best_epoch = int(ck.get("best_epoch", -1))
        history = list(ck.get("history", []))
        print(f"[RESUME] Resumed from epoch {start_epoch} (best_acc={best_acc:.2f}% @ ep {best_epoch})", flush=True)

    dataset_info = {
        "train_csv": str(args.train_csv),
        "val_csv": str(args.val_csv),
        "train_samples": len(train_rows),
        "val_samples": len(val_rows),
        "format_mode": args.format_mode,
        "jpeg_quality": args.jpeg_quality,
        "subsampling": args.subsampling,
    }

    for ep in range(start_epoch, args.epochs):
        ep_t0 = time.time()
        net.train()
        loss_sum = 0.0
        n_steps = 0
        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            if use_amp:
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                    logits = net(xb).squeeze(-1)
                    loss = criterion(logits, yb)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = net(xb).squeeze(-1)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()
            loss_sum += float(loss.item())
            n_steps += 1

        val_m = _evaluate(net, val_loader, device, use_amp, amp_dtype)
        ep_sec = time.time() - ep_t0
        avg_loss = loss_sum / max(1, n_steps)
        rec = {"epoch": ep + 1, "train_loss": round(avg_loss, 5), **val_m, "epoch_sec": round(ep_sec, 1)}
        history.append(rec)
        is_best = val_m["acc"] >= best_acc
        if is_best:
            best_acc = val_m["acc"]
            best_epoch = ep + 1
            _atomic_torch_save(
                {"model_state_dict": net.state_dict(), "epoch": ep + 1, "best_acc": best_acc, "bit_plane_mode": args.bit_plane_mode, "format_mode": args.format_mode},
                str(args.output_dir / "best.pth"),
            )
        _atomic_torch_save(
            {
                "model_state_dict": net.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "epoch": ep,
                "best_acc": best_acc,
                "best_epoch": best_epoch,
                "history": history,
            },
            str(args.output_dir / "last_checkpoint.pth"),
        )
        print(
            f"[EP {ep+1:02d}/{args.epochs:02d}] loss={avg_loss:.4f} | val_acc={val_m['acc']:.2f}% "
            f"(r={val_m['real_recall']:.1f}%, f={val_m['fake_recall']:.1f}%, auc={val_m['auroc']:.4f}) | "
            f"best={best_acc:.2f}%@ep{best_epoch} | {ep_sec:.1f}s{' *BEST*' if is_best else ''}",
            flush=True,
        )

        is_done = (ep + 1) == args.epochs
        atomic_write_json(
            str(args.output_dir / "metrics.json"),
            {
                "exp_id": exp_id,
                "best_epoch": best_epoch,
                "best_val_acc": best_acc,
                "history": history,
                "duration_sec": round(time.time() - t0, 2),
                "success": is_done,
            },
        )
        atomic_write_json(
            str(args.output_dir / "run_manifest.json"),
            build_run_manifest(
                exp_id=exp_id,
                stage="train",
                repo_dir=REPO_DIR,
                config_dict={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                dataset_info=dataset_info,
                weights_path=str(args.output_dir / "best.pth"),
                seeds=[args.seed],
                started_at=started_at,
                finished_at=utc_now_iso() if is_done else None,
                duration_sec=time.time() - t0,
                success=is_done,
            ),
        )
        sync_files_to_drive(
            str(args.output_dir),
            args.drive_backup_dir,
            ["run_manifest.json", "metrics.json", "best.pth", "last_checkpoint.pth"],
        )

    print(f"[DONE] Best val_acc={best_acc:.2f}% at epoch {best_epoch} in {(time.time()-t0)/60:.1f} min.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
