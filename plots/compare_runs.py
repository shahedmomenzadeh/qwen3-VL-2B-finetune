#!/usr/bin/env python3
"""Incremental HF log sync, comparison plotter, and Markdown report generator for Kaggle 2x T4 RLVR runs.

Tracks:
  - full    : shahedm2001/qwen3-vl-2b-cataract-rlvr-kaggle-t4-runs
  - noluffy : shahedm2001/qwen3-vl-2b-cataract-rlvr-kaggle-t4-noluffy-runs
  - vanilla : shahedm2001/qwen3-vl-2b-cataract-rlvr-kaggle-t4-vanilla-runs
  - buggy   : shahedm2001/qwen3-vl-2b-cataract-rlvr-kaggle-t4-runs_with_bug (diagnostic only)

Only downloads from Hugging Face when a repo's remote commit SHA differs from the local
sync manifest (`plots/cache/sync_manifest.json`) or when `--force-sync` is passed.

Usage:
  .venv/bin/python plots/compare_runs.py
  .venv/bin/python plots/compare_runs.py --offline
  .venv/bin/python plots/compare_runs.py --force-sync
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# ── Run Registry ─────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class RunSpec:
    tag: str
    repo_id: str
    stage: str
    label: str
    short_label: str
    color: str
    linestyle: str = "-"
    diagnostic_only: bool = False


RUN_SPECS: Tuple[RunSpec, ...] = (
    RunSpec(
        tag="full",
        repo_id="shahedm2001/qwen3-vl-2b-cataract-rlvr-kaggle-t4-runs",
        stage="grpo_kaggle_2xt4",
        label="Full RLVR v2.1 (+LUFFY/SSR)",
        short_label="Full RLVR",
        color="#0072B2",
        linestyle="-",
    ),
    RunSpec(
        tag="noluffy",
        repo_id="shahedm2001/qwen3-vl-2b-cataract-rlvr-kaggle-t4-noluffy-runs",
        stage="grpo_kaggle_2xt4_noluffy",
        label="On-Policy RLVR (w/o LUFFY/SSR)",
        short_label="On-Policy (NoLUFFY)",
        color="#009E73",
        linestyle="-",
    ),
    RunSpec(
        tag="vanilla",
        repo_id="shahedm2001/qwen3-vl-2b-cataract-rlvr-kaggle-t4-vanilla-runs",
        stage="grpo_kaggle_2xt4_vanilla",
        label="Vanilla GRPO",
        short_label="Vanilla GRPO",
        color="#E69F00",
        linestyle="-",
    ),
    RunSpec(
        tag="buggy",
        repo_id="shahedm2001/qwen3-vl-2b-cataract-rlvr-kaggle-t4-runs_with_bug",
        stage="grpo_kaggle_2xt4",
        label="Pre-Fix Full RLVR (Buggy)",
        short_label="Pre-Fix (Buggy)",
        color="#D55E00",
        linestyle="--",
        diagnostic_only=True,
    ),
)

MAIN_TAGS = ("full", "noluffy", "vanilla")
EPOCH_SPLIT_STEP = 276
PHASES = [f"P{i:02d}" for i in range(1, 14)]
CJK_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")

# Verified SFT v2 full validation reference (grpo_val.json, n=589, 50 frames)
SFT_V2_FULL_VAL: Dict[str, Any] = {
    "n": 589,
    "json_parse_rate": 1.0,
    "avg_comp_tokens": 66.26,
    "mcq": {
        "n": 411,
        "acc": 0.7543,
        "visual_observation": 0.8394,
        "instrument_identification": 0.8248,
        "step_identification": 0.5985,
    },
    "phase": {
        "n": 105,
        "exact_acc": 0.1714,
        "dag_score": 0.2429,
    },
    "boundary_detection": {
        "n": 41,
        "exp_reward": 0.1871,
        "mae_sec": 3.8951,
    },
    "temporal_localization": {
        "n": 32,
        "avg_tiou": 0.3771,
        "tiou_at_05": 0.3750,
    },
}

# ── Helpers ──────────────────────────────────────────────────────────────────


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _safe_mean(values: Sequence[float]) -> Optional[float]:
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return float(np.mean(clean)) if clean else None


def _safe_max(values: Sequence[float]) -> Optional[float]:
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return float(np.max(clean)) if clean else None


def _rolling_mean(xs: Sequence[int], ys: Sequence[float], window: int) -> Tuple[np.ndarray, np.ndarray]:
    x_arr = np.asarray(xs, dtype=float)
    y_arr = np.asarray(ys, dtype=float)
    if len(y_arr) == 0 or window <= 1:
        return x_arr, y_arr
    w = min(window, len(y_arr))
    out = np.empty_like(y_arr)
    for i in range(len(y_arr)):
        lo = max(0, i - w + 1)
        out[i] = float(np.nanmean(y_arr[lo : i + 1]))
    return x_arr, out


def _fmt(val: Optional[float], digits: int = 4, pct: bool = False, suffix: str = "") -> str:
    if val is None or not math.isfinite(val):
        return "—"
    if pct:
        return f"{val * 100:.1f}%{suffix}"
    return f"{val:.{digits}f}{suffix}"


def _extract_ckpt_step(path: str) -> int:
    m = re.search(r"checkpoints/checkpoint-(\d+)/", path)
    return int(m.group(1)) if m else -1


def _configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "#FAFBFD",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.color": "#E2E8F0",
            "grid.linewidth": 0.7,
            "grid.linestyle": "-",
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.5,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#CBD5E1",
            "font.family": "DejaVu Sans",
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.14,
        }
    )


# ── Smart Incremental HF Sync ────────────────────────────────────────────────


def _load_manifest(manifest_path: Path) -> Dict[str, Any]:
    if not manifest_path.exists():
        return {}
    try:
        return json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_manifest(manifest_path: Path, manifest: Dict[str, Any]) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")


def sync_runs(cache_dir: Path, force_sync: bool = False, offline: bool = False) -> Dict[str, Any]:
    """Incrementally sync lightweight logs from HF Hub only when remote SHA changed."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = cache_dir / "sync_manifest.json"
    manifest = _load_manifest(manifest_path)

    if offline:
        print("[sync] --offline set: using local cache only.")
        return manifest

    try:
        from huggingface_hub import HfApi, hf_hub_download
    except ImportError:
        print("[sync] WARNING: huggingface_hub not available; falling back to local cache.", file=sys.stderr)
        return manifest

    api = HfApi()
    updated = False

    for spec in RUN_SPECS:
        run_dir = cache_dir / spec.tag
        entry = manifest.get(spec.tag, {})
        cached_files: List[str] = entry.get("files", [])
        all_cached_exist = bool(cached_files) and all((run_dir / f).exists() for f in cached_files)

        try:
            info = api.dataset_info(spec.repo_id)
            remote_sha = str(getattr(info, "sha", "") or "")
        except Exception as exc:
            if all_cached_exist:
                print(
                    f"[sync] WARNING: could not check {spec.tag} ({type(exc).__name__}); "
                    f"falling back to local cache ({entry.get('latest_checkpoint', 'unknown')})."
                )
                continue
            print(f"[sync] ERROR: could not reach {spec.repo_id} and no local cache exists: {exc}", file=sys.stderr)
            continue

        if (
            not force_sync
            and remote_sha
            and entry.get("remote_sha") == remote_sha
            and all_cached_exist
        ):
            print(
                f"[cache] {spec.tag:7s}: up-to-date "
                f"(sha={remote_sha[:8]}, ckpt={entry.get('latest_checkpoint', 'none')}, "
                f"eval_val={'yes' if entry.get('has_eval_val') else 'no'}) — skipping download"
            )
            continue

        try:
            repo_files = sorted(api.list_repo_files(spec.repo_id, repo_type="dataset"))
            ckpts = sorted(
                {
                    f.split("/")[2]
                    for f in repo_files
                    if f.startswith(f"{spec.stage}/checkpoints/checkpoint-")
                },
                key=lambda name: int(name.split("-")[1]),
            )
            latest_ckpt = ckpts[-1] if ckpts else ""

            wanted: List[str] = []
            for f in repo_files:
                if f.endswith(("metrics.jsonl", "latest_checkpoint.json", "launch_config.txt")):
                    wanted.append(f)
                elif f.endswith("eval_val/summary.json"):
                    wanted.append(f)
                elif latest_ckpt and f"/{latest_ckpt}/" in f and f.endswith(
                    ("trainer_state.json", "difficulty_cache.json")
                ):
                    wanted.append(f)

            run_dir.mkdir(parents=True, exist_ok=True)
            print(
                f"[sync]  {spec.tag:7s}: downloading {len(wanted)} files "
                f"(sha={remote_sha[:8]}, ckpt={latest_ckpt or 'none'})..."
            )
            for rel_f in wanted:
                hf_hub_download(
                    repo_id=spec.repo_id,
                    filename=rel_f,
                    repo_type="dataset",
                    local_dir=str(run_dir),
                    force_download=True,
                )

            manifest[spec.tag] = {
                "repo_id": spec.repo_id,
                "stage": spec.stage,
                "remote_sha": remote_sha,
                "latest_checkpoint": latest_ckpt,
                "has_eval_val": any(f.endswith("eval_val/summary.json") for f in wanted),
                "synced_utc": _utc_now(),
                "files": wanted,
            }
            updated = True
        except Exception as exc:
            if all_cached_exist:
                print(
                    f"[sync] WARNING: download failed for {spec.tag} ({exc}); "
                    f"keeping previous local cache."
                )
            else:
                print(f"[sync] ERROR: failed downloading {spec.tag}: {exc}", file=sys.stderr)

    if updated:
        _save_manifest(manifest_path, manifest)

    return manifest


# ── Data Loading ─────────────────────────────────────────────────────────────


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return rows


def _dedupe_by_step(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_step: Dict[int, Dict[str, Any]] = {}
    for row in rows:
        st = row.get("step")
        if st is None:
            continue
        by_step[int(st)] = row
    return [by_step[s] for s in sorted(by_step)]


def _parse_launch_config(path: Path) -> Dict[str, str]:
    cfg: Dict[str, str] = {}
    if not path.exists():
        return cfg
    for line in path.read_text(encoding="utf-8").splitlines():
        for tok in line.strip().split():
            if "=" in tok:
                k, v = tok.split("=", 1)
                cfg[k] = v
    return cfg


def load_run_data(spec: RunSpec, cache_dir: Path, manifest: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    run_dir = cache_dir / spec.tag
    stage_dir = run_dir / spec.stage
    if not stage_dir.exists():
        return None

    meta = manifest.get(spec.tag, {})
    latest_ckpt_file = stage_dir / "latest_checkpoint.json"
    latest_ckpt_info = {}
    if latest_ckpt_file.exists():
        latest_ckpt_info = json.loads(latest_ckpt_file.read_text(encoding="utf-8"))

    # Locate highest checkpoint available on disk
    ckpt_dir = stage_dir / "checkpoints"
    latest_ckpt_name = meta.get("latest_checkpoint", "")
    latest_ckpt_path: Optional[Path] = None
    if latest_ckpt_name and (ckpt_dir / latest_ckpt_name).exists():
        latest_ckpt_path = ckpt_dir / latest_ckpt_name
    elif ckpt_dir.exists():
        candidates = sorted(
            [p for p in ckpt_dir.iterdir() if p.is_dir() and p.name.startswith("checkpoint-")],
            key=lambda p: int(p.name.split("-")[1]),
        )
        if candidates:
            latest_ckpt_path = candidates[-1]
            latest_ckpt_name = latest_ckpt_path.name

    # Load trainer_state.json (preferred) with metrics.jsonl fallback
    log_rows: List[Dict[str, Any]] = []
    max_steps = 552
    if latest_ckpt_path and (latest_ckpt_path / "trainer_state.json").exists():
        ts = json.loads((latest_ckpt_path / "trainer_state.json").read_text(encoding="utf-8"))
        log_rows = ts.get("log_history", [])
        max_steps = int(ts.get("max_steps", 552) or 552)
    else:
        log_rows = _load_jsonl(stage_dir / "logs" / "metrics.jsonl")

    train_rows = _dedupe_by_step([r for r in log_rows if "loss" in r and "eval_loss" not in r])
    eval_rows = _dedupe_by_step([r for r in log_rows if "eval_reward_mean" in r])

    # Load difficulty cache
    dc_entries: Dict[str, Any] = {}
    ssr_cache: List[Any] = []
    cjk_count = 0
    phase_ssr_counts: Counter[str] = Counter()
    if latest_ckpt_path and (latest_ckpt_path / "difficulty_cache.json").exists():
        dc = json.loads((latest_ckpt_path / "difficulty_cache.json").read_text(encoding="utf-8"))
        dc_entries = dc.get("entries", {}) or {}
        ssr_raw = dc.get("ssr_cache", []) or []
        ssr_cache = ssr_raw if isinstance(ssr_raw, list) else list(ssr_raw.items())
        for item in ssr_cache:
            if CJK_RE.search(str(item)):
                cjk_count += 1
            payload = item[1] if isinstance(item, (list, tuple)) and len(item) >= 2 else item
            txt = payload.get("text", "") if isinstance(payload, dict) else str(payload)
            try:
                ans = json.loads(txt).get("answer")
                if isinstance(ans, dict) and ans.get("phase_id") in PHASES:
                    phase_ssr_counts[ans["phase_id"]] += 1
            except Exception:
                continue

    # Load full val summary if present
    eval_val_summary = None
    eval_val_path = stage_dir / "logs" / "eval_val" / "summary.json"
    if eval_val_path.exists():
        eval_val_summary = json.loads(eval_val_path.read_text(encoding="utf-8"))

    # Diagnostics
    nan_count = sum(
        1
        for r in train_rows
        for v in r.values()
        if isinstance(v, (int, float)) and not math.isfinite(float(v))
    )
    high_gn_steps = [
        (int(r["step"]), float(r["grad_norm"]))
        for r in train_rows
        if isinstance(r.get("grad_norm"), (int, float)) and float(r["grad_norm"]) > 1.0
    ]

    latest_step = int(train_rows[-1]["step"]) if train_rows else 0
    updated_utc = latest_ckpt_info.get("updated_utc") or meta.get("synced_utc") or "unknown"
    if spec.diagnostic_only:
        status = "Stopped (Diagnostic)"
    elif eval_val_summary is not None or latest_step >= max_steps:
        status = "Completed"
    else:
        status = "In Progress"

    # Optional pre-LUFFY pass rates
    on_policy_prs = [
        float(v["last_pass_rate"])
        for v in dc_entries.values()
        if isinstance(v, dict) and "last_pass_rate" in v
    ]

    return {
        "spec": spec,
        "meta": meta,
        "launch_cfg": _parse_launch_config(stage_dir / "logs" / "launch_config.txt"),
        "latest_ckpt": latest_ckpt_name or "none",
        "latest_step": latest_step,
        "max_steps": max_steps,
        "updated_utc": updated_utc,
        "status": status,
        "train": train_rows,
        "eval": eval_rows,
        "eval_val": eval_val_summary,
        "dc_tracked": len(dc_entries),
        "ssr_count": len(ssr_cache),
        "cjk_count": cjk_count,
        "phase_ssr_counts": dict(phase_ssr_counts),
        "on_policy_mean_pr": _safe_mean(on_policy_prs),
        "on_policy_all_fail_frac": (
            sum(1 for p in on_policy_prs if p <= 0.0) / len(on_policy_prs) if on_policy_prs else None
        ),
        "nan_count": nan_count,
        "high_gn_steps": high_gn_steps,
    }


# ── Plotting Functions ───────────────────────────────────────────────────────


def _add_epoch_line(ax: plt.Axes, max_step: int) -> None:
    if max_step > EPOCH_SPLIT_STEP:
        ax.axvline(EPOCH_SPLIT_STEP, color="#64748B", linestyle=":", linewidth=1.2, alpha=0.85)


def _series(rows: Sequence[Dict[str, Any]], key: str, max_step: Optional[int] = None) -> Tuple[List[int], List[float]]:
    xs: List[int] = []
    ys: List[float] = []
    for r in rows:
        st = int(r["step"])
        if max_step is not None and st > max_step:
            continue
        val = r.get(key)
        if isinstance(val, (int, float)) and math.isfinite(float(val)):
            xs.append(st)
            ys.append(float(val))
    return xs, ys


def plot_eval_progression(runs: Dict[str, Dict[str, Any]], out_path: Path, dpi: int) -> None:
    panels = [
        ("eval_reward_mean", "Eval Total Reward", None, None),
        ("eval_exact_acc", "Eval Exact Accuracy", None, None),
        ("eval_mcq_acc", "Eval MCQ Accuracy (n=42)", SFT_V2_FULL_VAL["mcq"]["acc"], "75.4%"),
        ("eval_phase_exact_acc", "Eval Phase Exact Acc (n=11)", SFT_V2_FULL_VAL["phase"]["exact_acc"], "17.1%"),
        ("eval_tiou_mean", "Eval Temporal tIoU (n=3)", SFT_V2_FULL_VAL["temporal_localization"]["avg_tiou"], "0.377"),
        ("eval_boundary_mae_sec", "Eval Boundary MAE (s, lower better)", SFT_V2_FULL_VAL["boundary_detection"]["mae_sec"], "3.90s"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.8))
    max_step = max((r["latest_step"] for tag, r in runs.items() if tag in MAIN_TAGS), default=552)

    for ax, (key, title, ref_val, ref_note) in zip(axes.flat, panels):
        for tag in MAIN_TAGS:
            if tag not in runs:
                continue
            r = runs[tag]
            spec = r["spec"]
            xs, ys = _series(r["eval"], key)
            if xs:
                ax.plot(xs, ys, marker="o", markersize=5.2, linewidth=2.0, color=spec.color, label=spec.short_label)
        if ref_val is not None:
            ax.axhline(ref_val, color="#475569", linestyle="--", linewidth=1.2, alpha=0.8, label="SFT v2 (full val ref)")
            if ref_note:
                ax.text(
                    0.99,
                    ref_val,
                    f" SFT: {ref_note} ",
                    transform=ax.get_yaxis_transform(),
                    ha="right",
                    va="bottom",
                    fontsize=7.3,
                    color="#334155",
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=0.6),
                )
        _add_epoch_line(ax, max_step)
        ax.set_title(title)
        ax.set_xlabel("Training Step")
        if max_step > EPOCH_SPLIT_STEP:
            ax.text(EPOCH_SPLIT_STEP + 4, ax.get_ylim()[1], "Ep 2", fontsize=7.5, color="#475569", va="top")

    handles, labels = axes[0, 2].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.02), frameon=True)
    fig.suptitle("Mid-Training Stratified Validation Progression (n=60) — Kaggle 2× T4", fontsize=14, fontweight="bold", y=1.07)
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def plot_training_stability(runs: Dict[str, Dict[str, Any]], out_path: Path, smooth_w: int, dpi: int) -> None:
    panels = [
        ("approx_kl", "KL Divergence (approx_kl)"),
        ("entropy_proxy", "Completion Token Entropy Proxy"),
        ("grad_norm", "Gradient Norm"),
        ("json_valid_frac", "JSON Validity Fraction"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.6))
    max_step = max((r["latest_step"] for tag, r in runs.items() if tag in MAIN_TAGS), default=552)

    for ax, (key, title) in zip(axes.flat, panels):
        for tag in MAIN_TAGS:
            if tag not in runs:
                continue
            r = runs[tag]
            spec = r["spec"]
            xs, ys = _series(r["train"], key)
            if xs:
                ax.plot(xs, ys, linewidth=0.7, alpha=0.22, color=spec.color)
                sx, sy = _rolling_mean(xs, ys, smooth_w)
                ax.plot(sx, sy, linewidth=2.1, color=spec.color, label=spec.short_label)
        _add_epoch_line(ax, max_step)
        ax.set_title(title)
        ax.set_xlabel("Training Step")
        if max_step > EPOCH_SPLIT_STEP:
            ax.text(EPOCH_SPLIT_STEP + 4, ax.get_ylim()[1], "Ep 2", fontsize=7.5, color="#475569", va="top")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle(f"Training Stability Diagnostics (Rolling Mean w={smooth_w}) — Kaggle 2× T4", fontsize=14, fontweight="bold", y=1.07)
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def plot_rlvr_mechanisms(runs: Dict[str, Dict[str, Any]], out_path: Path, smooth_w: int, dpi: int) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.6))
    max_step = max((r["latest_step"] for tag, r in runs.items() if tag in MAIN_TAGS), default=552)

    # Panel 1: Zero-std group fraction
    ax = axes[0, 0]
    for tag in MAIN_TAGS:
        if tag in runs:
            xs, ys = _series(runs[tag]["train"], "zero_std_group_fraction")
            if xs:
                sx, sy = _rolling_mean(xs, ys, smooth_w)
                ax.plot(sx, sy, linewidth=2.1, color=runs[tag]["spec"].color, label=runs[tag]["spec"].short_label)
    _add_epoch_line(ax, max_step)
    ax.set_title("Zero-Variance Group Fraction (lower = more signal)")
    ax.set_xlabel("Training Step")
    ax.legend()

    # Panel 2: LUFFY & SSR rescue fraction (Full RLVR)
    ax = axes[0, 1]
    if "full" in runs:
        xs_l, ys_l = _series(runs["full"]["train"], "luffy_rescue_frac")
        xs_s, ys_s = _series(runs["full"]["train"], "ssr_rescue_frac")
        if xs_l:
            sx, sy = _rolling_mean(xs_l, ys_l, smooth_w)
            ax.plot(sx, sy, linewidth=2.1, color="#0072B2", label="Full: LUFFY Template Rescue")
        if xs_s:
            sx, sy = _rolling_mean(xs_s, ys_s, smooth_w)
            ax.plot(sx, sy, linewidth=2.1, color="#56B4E9", linestyle="--", label="Full: SSR Self-Replay Rescue")
    _add_epoch_line(ax, max_step)
    ax.set_title("Off-Policy All-Fail Rescue Fraction (Full RLVR)")
    ax.set_xlabel("Training Step")
    ax.legend()

    # Panel 3: GRESO skipped fraction
    ax = axes[1, 0]
    for tag in ("full", "noluffy"):
        if tag in runs:
            xs, ys = _series(runs[tag]["train"], "greso_skipped_frac")
            if xs:
                sx, sy = _rolling_mean(xs, ys, smooth_w)
                ax.plot(sx, sy, linewidth=2.1, color=runs[tag]["spec"].color, label=runs[tag]["spec"].short_label)
    _add_epoch_line(ax, max_step)
    ax.set_title("GRESO Pre-Rollout Skip Fraction (Epoch 2+)")
    ax.set_xlabel("Training Step")
    ax.legend()

    # Panel 4: Selective T-GRPO bonus
    ax = axes[1, 1]
    for tag in MAIN_TAGS:
        if tag in runs:
            xs, ys = _series(runs[tag]["train"], "t_grpo_bonus")
            if xs:
                sx, sy = _rolling_mean(xs, ys, smooth_w)
                ax.plot(sx, sy, linewidth=2.1, color=runs[tag]["spec"].color, label=runs[tag]["spec"].short_label)
    _add_epoch_line(ax, max_step)
    ax.set_title("Selective T-GRPO Temporal Order Bonus")
    ax.set_xlabel("Training Step")
    ax.legend()

    fig.suptitle(f"RLVR Mechanism Activity (Rolling Mean w={smooth_w}) — Kaggle 2× T4", fontsize=14, fontweight="bold", y=1.03)
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def plot_training_rewards(runs: Dict[str, Dict[str, Any]], out_path: Path, smooth_w: int, dpi: int) -> None:
    panels = [
        ("reward_mean", "Training Total Reward (incl. rescued rows)"),
        ("is_correct_frac", "Training Exact-Match Fraction"),
        ("grpo_loss", "Policy Loss (grpo_loss)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.7))
    max_step = max((r["latest_step"] for tag, r in runs.items() if tag in MAIN_TAGS), default=552)

    for ax, (key, title) in zip(axes, panels):
        for tag in MAIN_TAGS:
            if tag not in runs:
                continue
            r = runs[tag]
            spec = r["spec"]
            xs, ys = _series(r["train"], key)
            if xs:
                ax.plot(xs, ys, linewidth=0.65, alpha=0.20, color=spec.color)
                sx, sy = _rolling_mean(xs, ys, smooth_w)
                ax.plot(sx, sy, linewidth=2.1, color=spec.color, label=spec.short_label)
        _add_epoch_line(ax, max_step)
        ax.set_title(title)
        ax.set_xlabel("Training Step")
        if key == "grpo_loss":
            ax.axhline(0.0, color="#64748B", linestyle="--", linewidth=0.9, alpha=0.7)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.04))
    fig.suptitle(f"Training Reward & Policy Loss Dynamics (Rolling Mean w={smooth_w})", fontsize=13.5, fontweight="bold", y=1.12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def plot_bugfix_ablation(runs: Dict[str, Dict[str, Any]], out_path: Path, smooth_w: int, dpi: int) -> None:
    if "buggy" not in runs or "full" not in runs:
        return
    cutoff = min(runs["buggy"]["latest_step"], runs["full"]["latest_step"], 135)
    panels = [
        ("approx_kl", "KL Divergence (approx_kl)"),
        ("entropy_proxy", "Token Entropy Proxy"),
        ("grpo_loss", "Policy Loss (grpo_loss)"),
        ("json_valid_frac", "JSON Validity Fraction"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.2))
    for ax, (key, title) in zip(axes.flat, panels):
        for tag in ("buggy", "full"):
            r = runs[tag]
            spec = r["spec"]
            xs, ys = _series(r["train"], key, max_step=cutoff)
            if xs:
                ax.plot(xs, ys, linewidth=0.8, alpha=0.24, color=spec.color)
                sx, sy = _rolling_mean(xs, ys, max(5, smooth_w // 2))
                ax.plot(sx, sy, linewidth=2.2, linestyle=spec.linestyle, color=spec.color, label=spec.label)
        if key == "grpo_loss":
            ax.axhline(0.0, color="#64748B", linestyle=":", linewidth=1.0)
        ax.set_title(title)
        ax.set_xlabel("Training Step")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle(
        f"LUFFY Stop-Grad & Negative-Advantage Fix Ablation (Steps 1–{cutoff})",
        fontsize=13.5,
        fontweight="bold",
        y=1.07,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def plot_full_val_comparison(runs: Dict[str, Dict[str, Any]], out_path: Path, dpi: int) -> None:
    models: List[Tuple[str, str, Dict[str, Any]]] = [("SFT v2 (50f base)", "#64748B", SFT_V2_FULL_VAL)]
    for tag in ("vanilla", "noluffy", "full"):
        if tag in runs and runs[tag]["eval_val"] is not None:
            ev = runs[tag]["eval_val"]
            pt = ev.get("per_task", {})
            models.append(
                (
                    f"{runs[tag]['spec'].short_label} (32f)",
                    runs[tag]["spec"].color,
                    {
                        "mcq": {
                            "acc": ev["mcq"]["acc"],
                            "step_identification": pt.get("step_identification", {}).get("exact_acc", 0.0),
                            "instrument_identification": pt.get("instrument_identification", {}).get("exact_acc", 0.0),
                            "visual_observation": pt.get("visual_observation", {}).get("exact_acc", 0.0),
                        },
                        "phase": ev["phase"],
                        "temporal_localization": ev["temporal_localization"],
                        "boundary_detection": ev["boundary_detection"],
                    },
                )
            )

    metrics = [
        ("MCQ\nOverall", lambda d: d["mcq"]["acc"]),
        ("MCQ\nStep ID", lambda d: d["mcq"]["step_identification"]),
        ("MCQ\nInstrument", lambda d: d["mcq"]["instrument_identification"]),
        ("MCQ\nVisual Obs", lambda d: d["mcq"]["visual_observation"]),
        ("Phase\nExact", lambda d: d["phase"]["exact_acc"]),
        ("Temporal\ntIoU", lambda d: d["temporal_localization"]["avg_tiou"]),
        ("Temporal\ntIoU@0.5", lambda d: d["temporal_localization"]["tiou_at_05"]),
        ("Boundary\nExp Reward", lambda d: d["boundary_detection"]["exp_reward"]),
    ]

    x = np.arange(len(metrics))
    n_models = len(models)
    width = min(0.76 / max(n_models, 1), 0.34)

    fig, ax = plt.subplots(figsize=(13.8, 5.8))
    for i, (label, color, data) in enumerate(models):
        vals = [fn(data) for _, fn in metrics]
        offsets = x + (i - (n_models - 1) / 2.0) * width
        bars = ax.bar(offsets, vals, width=width * 0.94, color=color, edgecolor="white", linewidth=0.7, label=label)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + 0.014,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold",
                color="#1E293B",
            )

    ax.set_xticks(x)
    ax.set_xticklabels([m[0] for m in metrics], fontsize=9.2)
    ax.set_ylim(0.0, 1.04)
    ax.set_ylabel("Score (0–1)")
    ax.set_title(
        f"Full Validation Comparison (grpo_val.json, n=589) — {n_models - 1}/3 Kaggle Runs Complete",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    ax.legend(loc="upper center", ncol=min(n_models, 4), bbox_to_anchor=(0.5, -0.14))
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def plot_per_phase_analysis(runs: Dict[str, Dict[str, Any]], out_path: Path, dpi: int) -> None:
    x = np.arange(len(PHASES))
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.2))

    # Panel A: Verified SSR phase counts from difficulty_cache.json
    ax = axes[0]
    present = [tag for tag in MAIN_TAGS if tag in runs]
    width = 0.78 / max(len(present), 1)
    for i, tag in enumerate(present):
        counts = [runs[tag]["phase_ssr_counts"].get(p, 0) for p in PHASES]
        offsets = x + (i - (len(present) - 1) / 2.0) * width
        ax.bar(offsets, counts, width=width * 0.94, color=runs[tag]["spec"].color, label=runs[tag]["spec"].short_label)
    ax.set_xticks(x)
    ax.set_xticklabels(PHASES, rotation=30, ha="right")
    ax.set_ylabel("Verified Correct Rollouts in SSR Cache")
    ax.set_title("Per-Phase Training Discovery (SSR Cache)")
    ax.legend()

    # Panel B: Full Val per-class phase recall (completed runs)
    ax = axes[1]
    ev_tags = [tag for tag in MAIN_TAGS if tag in runs and runs[tag]["eval_val"] is not None]
    if ev_tags:
        w2 = 0.76 / max(len(ev_tags), 1)
        for i, tag in enumerate(ev_tags):
            pcr = runs[tag]["eval_val"]["phase"].get("per_class_recall", {})
            recalls = [pcr.get(p, {}).get("recall", 0.0) for p in PHASES]
            offsets = x + (i - (len(ev_tags) - 1) / 2.0) * w2
            ax.bar(offsets, recalls, width=w2 * 0.94, color=runs[tag]["spec"].color, label=runs[tag]["spec"].short_label)
        ax.set_ylim(0.0, 1.0)
        ax.legend()
        ax.set_title(f"Full Val Per-Phase Recall (n=105, {len(ev_tags)}/3 Complete)")
    else:
        ax.text(0.5, 0.5, "No completed full-val summary.json yet", ha="center", va="center", transform=ax.transAxes)
        ax.set_title("Full Val Per-Phase Recall (Pending)")
    ax.set_xticks(x)
    ax.set_xticklabels(PHASES, rotation=30, ha="right")
    ax.set_ylabel("Recall")

    fig.suptitle("13-Phase Cataract Ontology Coverage & Recall Analysis", fontsize=13.5, fontweight="bold", y=1.03)
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


# ── Markdown Report Generation ───────────────────────────────────────────────


def _window_mean(rows: Sequence[Dict[str, Any]], key: str, lo: int, hi: int) -> Optional[float]:
    vals = [
        float(r[key])
        for r in rows
        if lo <= int(r["step"]) <= hi
        and isinstance(r.get(key), (int, float))
        and math.isfinite(float(r[key]))
    ]
    return _safe_mean(vals)


def _eval_at_step(run: Dict[str, Any], step: int) -> Optional[Dict[str, Any]]:
    for e in run["eval"]:
        if int(e["step"]) == step:
            return e
    return None


def generate_report(
    runs: Dict[str, Dict[str, Any]],
    manifest: Dict[str, Any],
    report_path: Path,
    figures_rel: str,
) -> None:
    lines: List[str] = []
    lines.append("# Kaggle 2× T4 RLVR v2.1 Experiment Comparison Report")
    lines.append("")
    lines.append(f"**Generated:** `{_utc_now()}` via [`plots/compare_runs.py`](compare_runs.py)  ")
    lines.append("**Base Model:** `shahedm2001/qwen3-vl-2b-cataract-sft-v2` | **Hardware:** 2× Tesla T4 (4-bit NF4 `fp16` QLoRA, DDP, `G=4`, `NFRAMES=32`, `BETA=0.04`, `LR=2e-5`, `EPOCHS=2` / `552` steps)")
    lines.append("")

    # 1. Status & Sync Metadata
    lines.append("## 1. Run Status, Health & Cache Sync Summary")
    lines.append("")
    lines.append("| Run | Progress | Status | Latest Ckpt | Remote SHA | Last Updated (UTC) | NaNs | `gn > 1.0` | CJK (SSR) | Phases in SSR | Full Val (`n=589`) |")
    lines.append("|---|---:|---|---|---|---:|---:|---:|---:|---:|---|")
    for spec in RUN_SPECS:
        if spec.tag not in runs:
            continue
        r = runs[spec.tag]
        sha = (manifest.get(spec.tag, {}).get("remote_sha") or "")[:8] or "—"
        fv = "Done" if r["eval_val"] is not None else "Pending"
        lines.append(
            f"| **{spec.label}** | `{r['latest_step']} / {r['max_steps']}` | {r['status']} | `{r['latest_ckpt']}` | "
            f"`{sha}` | `{r['updated_utc']}` | {r['nan_count']} | {len(r['high_gn_steps'])} | "
            f"`{r['cjk_count']}/{r['ssr_count']}` | `{len(r['phase_ssr_counts'])}/13` | {fv} |"
        )
    lines.append("")

    # 2. Apples-to-Apples Common Eval Step Comparison
    main_runs = [runs[t] for t in MAIN_TAGS if t in runs and runs[t]["eval"]]
    common_steps = sorted(
        set.intersection(*(set(int(e["step"]) for e in r["eval"]) for r in main_runs))
    ) if main_runs else []

    if common_steps:
        best_common = common_steps[-1]
        lines.append(f"## 2. Mid-Training Evaluation Comparison (Stratified Val, `n=60`)")
        lines.append("")
        lines.append(f"### 2.1 Latest Common Step Across All 3 Runs: **Step {best_common}**")
        lines.append("")
        lines.append("| Run | `eval_reward` | `exact_acc` | `mcq_acc` (`n=42`) | `phase_exact` (`n=11`) | `tiou_mean` (`n=3`) | `boundary_exp` (`n=4`) | `boundary_mae` | `json_valid` |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for tag in MAIN_TAGS:
            if tag not in runs:
                continue
            ev = _eval_at_step(runs[tag], best_common)
            if ev is None:
                continue
            lines.append(
                f"| **{runs[tag]['spec'].label}** | `{_fmt(ev.get('eval_reward_mean'))}` | "
                f"`{_fmt(ev.get('eval_exact_acc'), pct=True)}` | `{_fmt(ev.get('eval_mcq_acc'), pct=True)}` | "
                f"`{_fmt(ev.get('eval_phase_exact_acc'), pct=True)}` | `{_fmt(ev.get('eval_tiou_mean'))}` | "
                f"`{_fmt(ev.get('eval_boundary_exp_reward'))}` | `{_fmt(ev.get('eval_boundary_mae_sec'), digits=2, suffix='s')}` | "
                f"`{_fmt(ev.get('eval_json_parse_rate'), pct=True)}` |"
            )
        lines.append("")

        lines.append("### 2.2 Peak & Latest Mid-Training Eval Per Run")
        lines.append("")
        lines.append("| Run | Latest Eval Step | Latest Reward | Peak Reward (Step) | Peak MCQ (Step) | Peak Phase (Step) | Peak tIoU (Step) | Best Bnd MAE (Step) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for tag in MAIN_TAGS:
            if tag not in runs or not runs[tag]["eval"]:
                continue
            evs = runs[tag]["eval"]
            last = evs[-1]
            pk_r = max(evs, key=lambda e: e.get("eval_reward_mean", -1e9))
            pk_m = max(evs, key=lambda e: e.get("eval_mcq_acc", -1e9))
            pk_p = max(evs, key=lambda e: e.get("eval_phase_exact_acc", -1e9))
            pk_t = max(evs, key=lambda e: e.get("eval_tiou_mean", -1e9))
            pk_b = min(evs, key=lambda e: e.get("eval_boundary_mae_sec", 1e9))
            lines.append(
                f"| **{runs[tag]['spec'].short_label}** | {int(last['step'])} | `{_fmt(last.get('eval_reward_mean'))}` | "
                f"`{_fmt(pk_r.get('eval_reward_mean'))}` ({int(pk_r['step'])}) | "
                f"`{_fmt(pk_m.get('eval_mcq_acc'), pct=True)}` ({int(pk_m['step'])}) | "
                f"`{_fmt(pk_p.get('eval_phase_exact_acc'), pct=True)}` ({int(pk_p['step'])}) | "
                f"`{_fmt(pk_t.get('eval_tiou_mean'))}` ({int(pk_t['step'])}) | "
                f"`{_fmt(pk_b.get('eval_boundary_mae_sec'), digits=2, suffix='s')}` ({int(pk_b['step'])}) |"
            )
        lines.append("")
        lines.append(f"![Mid-Training Eval Progression]({figures_rel}/01_eval_progression.png)")
        lines.append("")

    # 3. Full Validation Comparison (n=589)
    lines.append("## 3. Full Validation Comparison (`grpo_val.json`, `n=589`)")
    lines.append("")
    lines.append("| Model | Frames | JSON | MCQ (`n=411`) | Step ID | Inst ID | Vis Obs | Phase Exact (`n=105`) | Phase DAG | Boundary Exp / MAE (`n=41`) | Temporal tIoU / @0.5 (`n=32`) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    lines.append(
        f"| **SFT v2 (Base)** | 50 | `100.0%` | `{_fmt(SFT_V2_FULL_VAL['mcq']['acc'], pct=True)}` | "
        f"`{_fmt(SFT_V2_FULL_VAL['mcq']['step_identification'], pct=True)}` | "
        f"`{_fmt(SFT_V2_FULL_VAL['mcq']['instrument_identification'], pct=True)}` | "
        f"`{_fmt(SFT_V2_FULL_VAL['mcq']['visual_observation'], pct=True)}` | "
        f"`{_fmt(SFT_V2_FULL_VAL['phase']['exact_acc'], pct=True)}` | "
        f"`{_fmt(SFT_V2_FULL_VAL['phase']['dag_score'])}` | "
        f"`{_fmt(SFT_V2_FULL_VAL['boundary_detection']['exp_reward'])}` / `{_fmt(SFT_V2_FULL_VAL['boundary_detection']['mae_sec'], digits=2, suffix='s')}` | "
        f"`{_fmt(SFT_V2_FULL_VAL['temporal_localization']['avg_tiou'])}` / `{_fmt(SFT_V2_FULL_VAL['temporal_localization']['tiou_at_05'], pct=True)}` |"
    )
    blind_ref = None
    pending_full_val: List[str] = []
    for tag in ("vanilla", "noluffy", "full"):
        if tag not in runs:
            continue
        ev = runs[tag]["eval_val"]
        if ev is None:
            pending_full_val.append(f"`{runs[tag]['spec'].short_label}` (at step {runs[tag]['latest_step']}/{runs[tag]['max_steps']})")
            continue
        blind_ref = ev.get("blind_temporal_baselines") or blind_ref
        pt = ev.get("per_task", {})
        lines.append(
            f"| **{runs[tag]['spec'].label}** | {ev.get('nframes', 32)} | `{_fmt(ev.get('json_parse_rate'), pct=True)}` | "
            f"`{_fmt(ev['mcq']['acc'], pct=True)}` | "
            f"`{_fmt(pt.get('step_identification', {}).get('exact_acc'), pct=True)}` | "
            f"`{_fmt(pt.get('instrument_identification', {}).get('exact_acc'), pct=True)}` | "
            f"`{_fmt(pt.get('visual_observation', {}).get('exact_acc'), pct=True)}` | "
            f"`{_fmt(ev['phase']['exact_acc'], pct=True)}` | "
            f"`{_fmt(ev['phase']['dag_score'])}` | "
            f"`{_fmt(ev['boundary_detection']['exp_reward'])}` / `{_fmt(ev['boundary_detection']['mae_sec'], digits=2, suffix='s')}` | "
            f"`{_fmt(ev['temporal_localization']['avg_tiou'])}` / `{_fmt(ev['temporal_localization']['tiou_at_05'], pct=True)}` |"
        )
    if blind_ref:
        lines.append(
            f"| *Duration-Blind Heuristic* | 0 | — | — | — | — | — | — | — | "
            f"`{_fmt(blind_ref.get('boundary_dur_blind_exp_reward'))}` / `{_fmt(blind_ref.get('boundary_dur_blind_mae_sec'), digits=2, suffix='s')}` | "
            f"`{_fmt(blind_ref.get('temporal_dur_blind_avg_tiou'))}` / `{_fmt(blind_ref.get('temporal_dur_blind_tiou_at_05'), pct=True)}` |"
        )
    lines.append("")
    if pending_full_val:
        lines.append(f"> **Pending full validation (`n=589`):** {', '.join(pending_full_val)}. Re-run `python plots/compare_runs.py` once finished to auto-populate.")
        lines.append("")
    lines.append(f"![Full Val Comparison]({figures_rel}/06_full_val_comparison.png)")
    lines.append("")

    # 4. Epoch 1 vs Epoch 2 Training Stability & RLVR Mechanisms
    lines.append("## 4. Training Stability & RLVR Mechanism Activity (Epoch 1 vs. Epoch 2)")
    lines.append("")
    lines.append("| Run | Epoch | Steps | `approx_kl` | `entropy_proxy` | `grad_norm` | `json_valid` | `zero_std_frac` | `luffy_frac` | `ssr_frac` | `greso_skip` | `t_grpo_bonus` |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for tag in MAIN_TAGS:
        if tag not in runs:
            continue
        tr = runs[tag]["train"]
        max_s = runs[tag]["latest_step"]
        for ep_name, lo, hi in (("Ep 1", 1, EPOCH_SPLIT_STEP), ("Ep 2", EPOCH_SPLIT_STEP + 1, max_s)):
            if lo > max_s:
                continue
            hi_eff = min(hi, max_s)
            lines.append(
                f"| **{runs[tag]['spec'].short_label}** | {ep_name} | {lo}–{hi_eff} | "
                f"`{_fmt(_window_mean(tr, 'approx_kl', lo, hi_eff))}` | "
                f"`{_fmt(_window_mean(tr, 'entropy_proxy', lo, hi_eff), digits=3)}` | "
                f"`{_fmt(_window_mean(tr, 'grad_norm', lo, hi_eff), digits=3)}` | "
                f"`{_fmt(_window_mean(tr, 'json_valid_frac', lo, hi_eff), pct=True)}` | "
                f"`{_fmt(_window_mean(tr, 'zero_std_group_fraction', lo, hi_eff), pct=True)}` | "
                f"`{_fmt(_window_mean(tr, 'luffy_rescue_frac', lo, hi_eff), pct=True)}` | "
                f"`{_fmt(_window_mean(tr, 'ssr_rescue_frac', lo, hi_eff), pct=True)}` | "
                f"`{_fmt(_window_mean(tr, 'greso_skipped_frac', lo, hi_eff), pct=True)}` | "
                f"`{_fmt(_window_mean(tr, 't_grpo_bonus', lo, hi_eff))}` |"
            )
    lines.append("")
    lines.append(f"![Training Stability]({figures_rel}/02_training_stability.png)")
    lines.append("")
    lines.append(f"![RLVR Mechanisms]({figures_rel}/03_rlvr_mechanisms.png)")
    lines.append("")
    lines.append(f"![Training Rewards]({figures_rel}/04_training_rewards.png)")
    lines.append("")

    # 5. Per-Phase Analysis
    lines.append("## 5. Per-Phase Coverage & Recall (`P01..P13`)")
    lines.append("")
    lines.append(f"![Per-Phase Analysis]({figures_rel}/07_per_phase_analysis.png)")
    lines.append("")

    # 6. LUFFY Bug-Fix Ablation (Steps 1-135)
    if "buggy" in runs and "full" in runs:
        cutoff = min(runs["buggy"]["latest_step"], runs["full"]["latest_step"], 135)
        b_tr = runs["buggy"]["train"]
        f_tr = runs["full"]["train"]
        lines.append(f"## 6. LUFFY Gradient Bug-Fix Ablation (Steps 1–{cutoff})")
        lines.append("")
        lines.append("Comparing the stopped pre-fix run (`BETA=0.015`, coupled LUFFY denominator, `1.0×` neg adv) against the fixed Full RLVR run (`BETA=0.04`, stop-grad denominator, `0.25×` neg adv on rescued groups):")
        lines.append("")
        lines.append("| Window | Metric | Pre-Fix (Buggy) | Fixed Full RLVR |")
        lines.append("|---|---|---:|---:|")
        for w_label, lo, hi in (("Steps 1–45", 1, 45), (f"Steps 91–{cutoff}", 91, cutoff)):
            if lo > cutoff:
                continue
            hi_eff = min(hi, cutoff)
            for key, nice, is_pct in (
                ("grpo_loss", "`grpo_loss`", False),
                ("approx_kl", "`approx_kl`", False),
                ("entropy_proxy", "`entropy_proxy`", False),
                ("json_valid_frac", "`json_valid_frac`", True),
                ("grad_norm", "`grad_norm`", False),
            ):
                lines.append(
                    f"| {w_label} | {nice} | `{_fmt(_window_mean(b_tr, key, lo, hi_eff), pct=is_pct)}` | "
                    f"`{_fmt(_window_mean(f_tr, key, lo, hi_eff), pct=is_pct)}` |"
                )
        lines.append("")
        lines.append(f"![LUFFY Bug-Fix Ablation]({figures_rel}/05_bugfix_ablation.png)")
        lines.append("")

    # 7. Auto-Computed Key Takeaways
    lines.append("## 7. Key Findings (Auto-Generated)")
    lines.append("")
    if common_steps:
        bc = common_steps[-1]
        ranked = sorted(
            [(tag, _eval_at_step(runs[tag], bc)) for tag in MAIN_TAGS if tag in runs and _eval_at_step(runs[tag], bc)],
            key=lambda x: x[1].get("eval_reward_mean", -1e9),
            reverse=True,
        )
        if ranked:
            order_str = " > ".join(
                f"**{runs[t]['spec'].short_label}** (`{e['eval_reward_mean']:.4f}`)"
                for t, e in ranked
            )
            lines.append(f"- **Step {bc} Common-Eval Ranking (`n=60`):** {order_str}.")
    if "full" in runs and "noluffy" in runs:
        f_zs = _window_mean(runs["full"]["train"], "zero_std_group_fraction", 1, runs["full"]["latest_step"])
        n_zs = _window_mean(runs["noluffy"]["train"], "zero_std_group_fraction", 1, runs["noluffy"]["latest_step"])
        lines.append(
            f"- **Zero-Variance Elimination (LUFFY + SSR):** Average `zero_std_group_fraction` dropped from "
            f"`{_fmt(n_zs, pct=True)}` (On-Policy `NoLuffy`) to `{_fmt(f_zs, pct=True)}` (Full RLVR)."
        )
    if "full" in runs and "vanilla" in runs:
        f_ep2 = _window_mean(runs["full"]["train"], "ssr_rescue_frac", EPOCH_SPLIT_STEP + 1, runs["full"]["latest_step"])
        if f_ep2 is not None:
            lines.append(
                f"- **Epoch-2 SSR & GRESO Activation:** In Epoch 2, Full RLVR ran SSR self-replay on `{_fmt(f_ep2, pct=True)}` "
                f"of steps and verified `{len(runs['full']['phase_ssr_counts'])}/13` surgical phases in its SSR cache."
            )
    if "vanilla" in runs and runs["vanilla"]["eval_val"] is not None:
        ve = runs["vanilla"]["eval_val"]
        lines.append(
            f"- **Completed Full Val (`n=589`) — Vanilla GRPO vs. SFT v2:** "
            f"MCQ `{SFT_V2_FULL_VAL['mcq']['acc']*100:.2f}% → {ve['mcq']['acc']*100:.2f}%`, "
            f"Temporal tIoU `{SFT_V2_FULL_VAL['temporal_localization']['avg_tiou']:.4f} → {ve['temporal_localization']['avg_tiou']:.4f}`, "
            f"Boundary MAE `{SFT_V2_FULL_VAL['boundary_detection']['mae_sec']:.2f}s → {ve['boundary_detection']['mae_sec']:.2f}s`, "
            f"Phase Exact `{SFT_V2_FULL_VAL['phase']['exact_acc']*100:.2f}% → {ve['phase']['exact_acc']*100:.2f}%`."
        )
    lines.append("")
    lines.append("---")
    lines.append("*Refresh anytime with `.venv/bin/python plots/compare_runs.py` (skips HF downloads automatically when cached SHA matches remote).*")
    lines.append("")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")


# ── Main ─────────────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync HF RLVR logs, generate comparison plots and REPORT.md.")
    base_dir = Path(__file__).resolve().parent
    parser.add_argument("--cache-dir", type=Path, default=base_dir / "cache")
    parser.add_argument("--figures-dir", type=Path, default=base_dir / "figures")
    parser.add_argument("--report-path", type=Path, default=base_dir / "REPORT.md")
    parser.add_argument("--force-sync", action="store_true", help="Force re-download even if remote HF SHA matches cache.")
    parser.add_argument("--offline", action="store_true", help="Skip HF network calls and render from local cache.")
    parser.add_argument("--smooth-window", type=int, default=15, help="Rolling mean window for training curves.")
    parser.add_argument("--dpi", type=int, default=300, help="Output PNG DPI.")
    args = parser.parse_args()

    _configure_matplotlib()
    manifest = sync_runs(args.cache_dir, force_sync=args.force_sync, offline=args.offline)

    runs: Dict[str, Dict[str, Any]] = {}
    for spec in RUN_SPECS:
        data = load_run_data(spec, args.cache_dir, manifest)
        if data is not None:
            runs[spec.tag] = data

    if not any(tag in runs for tag in MAIN_TAGS):
        print("[error] No run data available locally or from HF.", file=sys.stderr)
        sys.exit(1)

    args.figures_dir.mkdir(parents=True, exist_ok=True)
    plot_eval_progression(runs, args.figures_dir / "01_eval_progression.png", dpi=args.dpi)
    plot_training_stability(runs, args.figures_dir / "02_training_stability.png", smooth_w=args.smooth_window, dpi=args.dpi)
    plot_rlvr_mechanisms(runs, args.figures_dir / "03_rlvr_mechanisms.png", smooth_w=args.smooth_window, dpi=args.dpi)
    plot_training_rewards(runs, args.figures_dir / "04_training_rewards.png", smooth_w=args.smooth_window, dpi=args.dpi)
    plot_bugfix_ablation(runs, args.figures_dir / "05_bugfix_ablation.png", smooth_w=args.smooth_window, dpi=args.dpi)
    plot_full_val_comparison(runs, args.figures_dir / "06_full_val_comparison.png", dpi=args.dpi)
    plot_per_phase_analysis(runs, args.figures_dir / "07_per_phase_analysis.png", dpi=args.dpi)

    try:
        figures_rel = os.path.relpath(args.figures_dir, args.report_path.parent)
    except ValueError:
        figures_rel = str(args.figures_dir)

    generate_report(runs, manifest, args.report_path, figures_rel=figures_rel)

    print(f"[done] Figures saved to: {args.figures_dir}")
    print(f"[done] Report saved to : {args.report_path}")


if __name__ == "__main__":
    main()
