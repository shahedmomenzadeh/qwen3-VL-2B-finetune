#!/usr/bin/env python3
"""
scripts/download_grpo_kaggle.py — Disk-safe streaming downloader for GRPO dataset ONLY.

Downloads one .zip chunk at a time from `shahedm2001/dataset_grpo` (never downloads dataset_sft),
extracts it into `--out`, and immediately deletes the .zip + cached blob so peak disk usage
stays within Kaggle's ~57 GB `/tmp` limit.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import List


def _default_out_dir() -> str:
    return "/tmp/dataset_grpo" if os.path.isdir("/kaggle") else "dataset_grpo"


def _is_ready(out_dir: Path) -> bool:
    for sub in ("Train", "Validation"):
        p = out_dir / sub
        if not (p.is_dir() and any(p.iterdir())):
            return False
    return True


def _extract_and_delete(zip_path: Path, out_dir: Path, verify_crc: bool = False) -> int:
    count = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        if verify_crc:
            bad = zf.testzip()
            if bad:
                raise RuntimeError(f"CRC check failed on {zip_path.name}: {bad}")
        for member in zf.infolist():
            zf.extract(member, path=out_dir)
            if not member.is_dir():
                count += 1
    return count


def main() -> None:
    ap = argparse.ArgumentParser(description="Stream-download & extract dataset_grpo ONLY (disk-safe for Kaggle).")
    ap.add_argument("--repo-id", type=str, default=os.environ.get("GRPO_HF_REPO", "shahedm2001/dataset_grpo"))
    ap.add_argument("--out", type=str, default=_default_out_dir(), help="Extraction destination (default: /tmp/dataset_grpo on Kaggle).")
    ap.add_argument("--skip-test", action="store_true", help="Skip test_*.zip (~3.2 GB saved) when running feasibility/train-only tests.")
    ap.add_argument("--max-train-zips", type=int, default=0, help="Optional cap on train_*.zip chunks for tiny quick tests (0 = all).")
    ap.add_argument("--verify-crc", action="store_true", help="Run CRC-32 check before deleting each zip.")
    ap.add_argument("--force", action="store_true", help="Re-download even if Train/ and Validation/ already exist.")
    args = ap.parse_args()

    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if not args.force and _is_ready(out_dir):
        print(f"[download_grpo_kaggle] Dataset already present at {out_dir} (Train + Validation). Nothing to do.")
        return

    token = os.environ.get("HF_TOKEN", "").strip() or None
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi(token=token)
    print(f"[download_grpo_kaggle] Listing zip chunks in {args.repo_id} ...")
    all_files = api.list_repo_files(repo_id=args.repo_id, repo_type="dataset")
    zips = sorted(f for f in all_files if f.endswith(".zip") and "__pycache__" not in f)

    selected: List[str] = []
    train_seen = 0
    for f in zips:
        name = os.path.basename(f).lower()
        if args.skip_test and name.startswith("test_"):
            continue
        if name.startswith("train_"):
            train_seen += 1
            if args.max_train_zips > 0 and train_seen > args.max_train_zips:
                continue
        selected.append(f)

    if not selected:
        sys.exit(f"ERROR: No matching .zip files found in {args.repo_id}")

    print(
        f"[download_grpo_kaggle] Streaming {len(selected)}/{len(zips)} zip chunk(s) -> {out_dir} "
        f"(one-by-one, deleting zips immediately after extraction)"
    )

    total_files = 0
    with tempfile.TemporaryDirectory(prefix="grpo_zip_stream_", dir=str(out_dir.parent)) as tmp_dir:
        tmp_path = Path(tmp_dir)
        for i, remote_file in enumerate(selected, 1):
            print(f"\n[{i}/{len(selected)}] Downloading {remote_file} ...", flush=True)
            local_zip = Path(
                hf_hub_download(
                    repo_id=args.repo_id,
                    filename=remote_file,
                    repo_type="dataset",
                    token=token,
                    local_dir=str(tmp_path),
                    force_download=False,
                )
            )
            sz_gb = local_zip.stat().st_size / (1024 ** 3)
            print(f"[{i}/{len(selected)}] Extracting {remote_file} ({sz_gb:.2f} GB) -> {out_dir} ...", flush=True)
            n = _extract_and_delete(local_zip, out_dir, verify_crc=args.verify_crc)
            total_files += n
            # Remove downloaded zip & any HF local_dir metadata immediately to reclaim disk
            try:
                local_zip.unlink(missing_ok=True)
            except OSError:
                pass
            hf_cache_dir = tmp_path / ".cache"
            if hf_cache_dir.exists():
                shutil.rmtree(hf_cache_dir, ignore_errors=True)
            print(f"[{i}/{len(selected)}] Done (+{n} files, zip deleted).", flush=True)

    if not _is_ready(out_dir):
        sys.exit(f"ERROR: Extraction finished, but {out_dir}/Train or {out_dir}/Validation is missing/empty.")

    print(f"\n[download_grpo_kaggle] SUCCESS: extracted {total_files} files into {out_dir} (zero zips left on disk).")


if __name__ == "__main__":
    main()
