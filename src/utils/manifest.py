import hashlib
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, Optional

import torch


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def get_git_info(repo_dir: str) -> Dict[str, Any]:
    def _run(args):
        return subprocess.check_output(
            ["git", "-C", repo_dir, *args],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()

    try:
        commit = _run(["rev-parse", "HEAD"])
    except Exception:
        commit = "unknown"
    try:
        branch = _run(["rev-parse", "--abbrev-ref", "HEAD"])
    except Exception:
        branch = "unknown"
    try:
        dirty = bool(_run(["status", "--porcelain"]))
    except Exception:
        dirty = None
    return {
        "git_commit": commit,
        "git_branch": branch,
        "git_dirty": dirty,
    }


def sha256_file(path: Optional[str]) -> Optional[str]:
    if not path or not os.path.isfile(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def get_hardware_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        try:
            props = torch.cuda.get_device_properties(0)
            info["gpu"] = props.name
            info["vram_mib"] = int(props.total_memory // (1024 * 1024))
            info["cuda_version"] = torch.version.cuda
        except Exception:
            pass
    return info


def atomic_write_json(path: str, payload: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


def build_run_manifest(
    *,
    exp_id: str,
    stage: str,
    repo_dir: str,
    command: Optional[str] = None,
    config_dict: Optional[Dict[str, Any]] = None,
    dataset_info: Optional[Dict[str, Any]] = None,
    weights_path: Optional[str] = None,
    seeds: Optional[Iterable[int]] = None,
    started_at: Optional[str] = None,
    finished_at: Optional[str] = None,
    duration_sec: Optional[float] = None,
    success: bool = False,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    manifest: Dict[str, Any] = {
        "exp_id": exp_id,
        "stage": stage,
        **get_git_info(repo_dir),
        "command": command if command is not None else " ".join(sys.argv),
        "seeds": list(seeds) if seeds is not None else [],
        "dataset": dataset_info or {},
        "weights": {
            "path": weights_path,
            "sha256": sha256_file(weights_path),
        }
        if weights_path
        else None,
        "hardware": get_hardware_info(),
        "started_at": started_at or utc_now_iso(),
        "finished_at": finished_at,
        "duration_sec": round(duration_sec, 2) if duration_sec is not None else None,
        "success": bool(success),
    }
    if config_dict is not None:
        manifest["config"] = config_dict
    if extra:
        manifest["extra"] = extra
    return manifest


def sync_files_to_drive(
    src_dir: str,
    drive_dir: Optional[str],
    filenames: Iterable[str],
) -> None:
    """Safely mirror lightweight artifacts/checkpoints to Google Drive."""
    if not drive_dir:
        return
    # Guard against writing into an unmounted /content/drive directory on Colab
    if drive_dir.startswith("/content/drive") and not os.path.ismount("/content/drive"):
        print(f"[WARN] Skipping Drive sync because /content/drive is not mounted: {drive_dir}", flush=True)
        return
    try:
        os.makedirs(drive_dir, exist_ok=True)
        for name in filenames:
            src_fp = os.path.join(src_dir, name)
            if not os.path.isfile(src_fp):
                continue
            dst_fp = os.path.join(drive_dir, name)
            tmp_fp = dst_fp + ".part"
            shutil.copy2(src_fp, tmp_fp)
            os.replace(tmp_fp, dst_fp)
        print(f"[SYNC] Mirrored artifacts to Drive: {drive_dir}", flush=True)
    except Exception as exc:
        print(f"[WARN] Drive sync failed (continuing run): {exc}", flush=True)
