#!/usr/bin/env python3
"""Unpack GenImage archives from Drive onto fast local SSD and build official LOTA symlink layout.

Official LOTA loader.py expects:
  <out_root>/<MODEL_NAME>/{train,val}/{ai,nature}/
where MODEL_NAME is one of:
  BigGAN, Midjourney, Wukong, Stable_Diffusion_v1.4, Stable_Diffusion_v1.5, ADM, GLIDE, VQDM.
"""

import argparse
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Optional

TEST_FOLDER_MAP = {
    "adm_imagenet": "ADM",
    "biggan_imagenet": "BigGAN",
    "glide_imagenet": "GLIDE",
    "midjourney_imagenet": "Midjourney",
    "sdv4_imagenet": "Stable_Diffusion_v1.4",
    "sdv5_imagenet": "Stable_Diffusion_v1.5",
    "vqdm_imagenet": "VQDM",
    "wukong_imagenet": "Wukong",
}


def _count_files(directory: Path) -> int:
    if not directory.is_dir():
        return 0
    return sum(1 for entry in os.scandir(directory) if entry.is_file())


def _safe_symlink(target: Path, link_path: Path) -> None:
    link_path.parent.mkdir(parents=True, exist_ok=True)
    if link_path.is_symlink() or link_path.exists():
        if link_path.is_symlink():
            link_path.unlink()
        elif link_path.is_dir():
            shutil.rmtree(link_path)
        else:
            link_path.unlink()
    os.symlink(str(target.resolve()), str(link_path))


def _find_subdir_by_name(root: Path, name: str) -> Path:
    direct = root / name
    if direct.is_dir():
        return direct
    for candidate in root.rglob(name):
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(f"Could not locate directory '{name}' under {root}")


def extract_test_zip(test_zip: Path, raw_test_dir: Path) -> None:
    marker = raw_test_dir / ".extracted_ok"
    if marker.is_file():
        print(f"[SKIP] Test set already extracted at {raw_test_dir}", flush=True)
        return
    if not test_zip.is_file():
        raise FileNotFoundError(f"Missing test archive: {test_zip}")
    raw_test_dir.mkdir(parents=True, exist_ok=True)
    print(f"[EXTRACT] Extracting {test_zip} -> {raw_test_dir} ...", flush=True)
    if shutil.which("unzip"):
        subprocess.check_call(["unzip", "-q", "-o", str(test_zip), "-d", str(raw_test_dir)])
    else:
        with zipfile.ZipFile(test_zip, "r") as zf:
            zf.extractall(raw_test_dir)
    marker.write_text("ok\n", encoding="utf-8")
    print(f"[OK] Test set extracted to {raw_test_dir}", flush=True)


def extract_sdv5_split_zip(sdv5_dir: Path, raw_sdv5_dir: Path) -> None:
    marker = raw_sdv5_dir / ".extracted_ok"
    if marker.is_file():
        print(f"[SKIP] SD1.5 train set already extracted at {raw_sdv5_dir}", flush=True)
        return
    main_zip = sdv5_dir / "imagenet_ai_0424_sdv5.zip"
    if not main_zip.is_file():
        raise FileNotFoundError(f"Missing main split zip: {main_zip}")

    raw_sdv5_dir.mkdir(parents=True, exist_ok=True)
    seven_z = shutil.which("7z") or shutil.which("7za")
    if not seven_z:
        print("[INFO] Installing p7zip-full for split-zip extraction without duplicating 98GB...", flush=True)
        subprocess.check_call(["apt-get", "-qq", "update"])
        subprocess.check_call(["apt-get", "-qq", "install", "-y", "p7zip-full"])
        seven_z = shutil.which("7z") or shutil.which("7za")
    if not seven_z:
        raise RuntimeError("7z binary unavailable; cannot extract split zip archive cleanly.")

    print(f"[EXTRACT] Extracting split archive {main_zip} -> {raw_sdv5_dir} via {seven_z} ...", flush=True)
    subprocess.check_call([seven_z, "x", "-y", "-bd", f"-o{raw_sdv5_dir}", str(main_zip)])
    marker.write_text("ok\n", encoding="utf-8")
    print(f"[OK] SD1.5 archive extracted to {raw_sdv5_dir}", flush=True)


def build_official_links(
    *,
    raw_test_dir: Path,
    raw_sdv5_dir: Optional[Path],
    out_root: Path,
) -> None:
    out_root.mkdir(parents=True, exist_ok=True)
    print(f"[LINK] Building official GenImage symlink tree at {out_root}", flush=True)
    total_val = 0
    for src_name, canonical in TEST_FOLDER_MAP.items():
        src_folder = _find_subdir_by_name(raw_test_dir, src_name)
        val_link = out_root / canonical / "val"
        _safe_symlink(src_folder, val_link)
        n_ai = _count_files(val_link / "ai")
        n_nat = _count_files(val_link / "nature")
        total_val += n_ai + n_nat
        print(f"  [VAL] {canonical:22s}: ai={n_ai:5d}, nature={n_nat:5d} -> {src_folder}", flush=True)
    print(f"  [VAL TOTAL] {total_val} images", flush=True)

    if raw_sdv5_dir is not None and raw_sdv5_dir.is_dir():
        train_src = _find_subdir_by_name(raw_sdv5_dir, "train")
        train_link = out_root / "Stable_Diffusion_v1.5" / "train"
        _safe_symlink(train_src, train_link)
        n_ai = _count_files(train_link / "ai")
        n_nat = _count_files(train_link / "nature")
        print(f"  [TRAIN] Stable_Diffusion_v1.5 : ai={n_ai:6d}, nature={n_nat:6d} -> {train_src}", flush=True)


def create_smoke_subset(genimage_root: Path, smoke_root: Path, per_class: int) -> None:
    if smoke_root.exists():
        shutil.rmtree(smoke_root)
    print(f"[SMOKE] Creating symlink smoke dataset ({per_class}/class) at {smoke_root}", flush=True)
    for canonical in TEST_FOLDER_MAP.values():
        for split in ("val", "train"):
            src_split = genimage_root / canonical / split
            if not src_split.is_dir():
                continue
            for cls in ("ai", "nature"):
                src_cls = src_split / cls
                if not src_cls.is_dir():
                    continue
                files = sorted(p for p in src_cls.iterdir() if p.is_file())[:per_class]
                dst_cls = smoke_root / canonical / split / cls
                dst_cls.mkdir(parents=True, exist_ok=True)
                for fp in files:
                    os.symlink(str(fp.resolve()), str(dst_cls / fp.name))
    print(f"[OK] Smoke dataset ready at {smoke_root}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare GenImage on Colab SSD for official LOTA")
    parser.add_argument(
        "--drive-datasets-dir",
        type=Path,
        default=Path("/content/drive/MyDrive/AISafety/LOTA/datasets"),
    )
    parser.add_argument("--work-dir", type=Path, default=Path("/content/data"))
    parser.add_argument("--test-only", action="store_true", help="Only extract and link 8-subset test set")
    parser.add_argument(
        "--create-smoke",
        type=int,
        default=0,
        help="If >0, also create /content/data/GenImage_smoke with N images per class",
    )
    args = parser.parse_args()

    raw_test_dir = args.work_dir / "raw_test"
    raw_sdv5_dir = args.work_dir / "raw_sdv5"
    out_root = args.work_dir / "GenImage"

    extract_test_zip(args.drive_datasets_dir / "genimage_test.zip", raw_test_dir)
    if not args.test_only:
        extract_sdv5_split_zip(args.drive_datasets_dir / "stable_diffusion_v_1_5", raw_sdv5_dir)
        build_official_links(raw_test_dir=raw_test_dir, raw_sdv5_dir=raw_sdv5_dir, out_root=out_root)
    else:
        build_official_links(raw_test_dir=raw_test_dir, raw_sdv5_dir=None, out_root=out_root)

    if args.create_smoke > 0:
        create_smoke_subset(out_root, args.work_dir / "GenImage_smoke", args.create_smoke)
    return 0


if __name__ == "__main__":
    sys.exit(main())
