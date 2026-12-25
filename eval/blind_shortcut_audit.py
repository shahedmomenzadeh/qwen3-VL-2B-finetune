#!/usr/bin/env python3
"""
eval/blind_shortcut_audit.py — Blind-video (black-frame) shortcut detector for Qwen3-VL-2B.

Runs the exact same evaluation prompts twice:
  1. Normal video tensors (`V`)
  2. Zeroed/black video tensors (`V_black = zeros_like(V)`)

Measures the visual grounding gap (normal - blind) overall and per task, and flags specific
MCQ/phase questions solved accurately without seeing the video (text/length/prior shortcuts).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import torch
from transformers import AutoProcessor

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
EVAL_DIR = REPO_ROOT / "eval"
for p in (SRC_DIR, EVAL_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from dataset.data_utils import get_qwen_multimodal_settings, load_video_meta_cache
from evaluate_suite import _build_prompt_inputs
from model.load_model import load_qwen_vl_generation_model
from train.reward_funcs import compute_reward
from utils import resolve_torch_dtype


def main():
    ap = argparse.ArgumentParser(description="Audit visual grounding vs text/prior shortcuts using black-frame videos.")
    ap.add_argument("--model-path", type=str, required=True)
    ap.add_argument("--eval-json", type=str, required=True)
    ap.add_argument("--video-root", type=str, required=True)
    ap.add_argument("--output-dir", type=str, required=True)
    ap.add_argument("--nframes", type=int, default=50)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--video-min-pixels", type=int, default=102400)
    ap.add_argument("--video-max-pixels", type=int, default=262144)
    ap.add_argument("--video-meta-cache", type=str, default="")
    ap.add_argument("--dtype", type=str, default="bfloat16")
    ap.add_argument("--max-samples", type=int, default=0)
    ap.add_argument("--disable-flash-attn2", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    with open(args.eval_json, "r", encoding="utf-8") as f:
        samples = json.load(f)
    if args.max_samples > 0:
        samples = samples[: args.max_samples]

    cache_path = args.video_meta_cache or os.path.join(os.path.dirname(os.path.abspath(args.eval_json)), "video_meta_cache.json")
    meta_cache = load_video_meta_cache(cache_path)

    dtype = resolve_torch_dtype(args.dtype)
    attn_impl = "sdpa" if args.disable_flash_attn2 else "flash_attention_2"
    try:
        model = load_qwen_vl_generation_model(
            args.model_path,
            dtype=dtype,
            attn_implementation=attn_impl,
            device_map="auto" if torch.cuda.is_available() else {"": "cpu"},
        )
    except Exception:
        model = load_qwen_vl_generation_model(
            args.model_path,
            dtype=dtype,
            attn_implementation="sdpa",
            device_map="auto" if torch.cuda.is_available() else {"": "cpu"},
        )
    model.eval()
    model.config.use_cache = True
    processor = AutoProcessor.from_pretrained(args.model_path)
    tokenizer = processor.tokenizer
    model_type, patch_size, return_video_metadata = get_qwen_multimodal_settings(args.model_path)
    device = next(model.parameters()).device

    details: List[Dict[str, Any]] = []
    by_qt_norm = defaultdict(list)
    by_qt_blind = defaultdict(list)
    shortcut_ids = []

    details_path = os.path.join(args.output_dir, "blind_audit_details.jsonl")
    with open(details_path, "w", encoding="utf-8") as out_f:
        for i, sample in enumerate(samples):
            try:
                inputs, dur = _build_prompt_inputs(
                    sample=sample,
                    video_root=args.video_root,
                    processor=processor,
                    model_type=model_type,
                    patch_size=patch_size,
                    return_video_metadata=return_video_metadata,
                    nframes=args.nframes,
                    vmin=args.video_min_pixels,
                    vmax=args.video_max_pixels,
                    meta_cache=meta_cache,
                )
            except Exception as exc:
                print(f"[blind_audit] WARNING skipping {sample.get('id', i)}: {exc}")
                continue

            norm_in = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in inputs.items()}
            blind_in = dict(norm_in)
            if "pixel_values_videos" in blind_in:
                blind_in["pixel_values_videos"] = torch.zeros_like(blind_in["pixel_values_videos"])
            elif "pixel_values" in blind_in:
                blind_in["pixel_values"] = torch.zeros_like(blind_in["pixel_values"])

            prompt_len = norm_in["input_ids"].shape[1]
            with torch.no_grad():
                g_norm = model.generate(
                    **norm_in,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                    use_cache=True,
                )
                g_blind = model.generate(
                    **blind_in,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                    use_cache=True,
                )

            p_norm = tokenizer.decode(g_norm[0, prompt_len:], skip_special_tokens=True)
            p_blind = tokenizer.decode(g_blind[0, prompt_len:], skip_special_tokens=True)

            qt = sample.get("question_type", "unknown")
            gt = sample.get("correct_answer", "")
            r_norm = compute_reward(p_norm, qt, gt, duration_sec=dur)
            r_blind = compute_reward(p_blind, qt, gt, duration_sec=dur)

            by_qt_norm[qt].append(r_norm["task_reward"])
            by_qt_blind[qt].append(r_blind["task_reward"])
            is_shortcut = bool(r_blind["is_correct"])
            if is_shortcut:
                shortcut_ids.append(sample.get("id", f"s_{i}"))

            rec = {
                "id": sample.get("id", f"s_{i}"),
                "question_type": qt,
                "normal_task_reward": r_norm["task_reward"],
                "blind_task_reward": r_blind["task_reward"],
                "normal_correct": r_norm["is_correct"],
                "blind_correct": r_blind["is_correct"],
                "grounding_gap": round(r_norm["task_reward"] - r_blind["task_reward"], 4),
                "flagged_shortcut": is_shortcut,
            }
            details.append(rec)
            out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if (i + 1) % 25 == 0 or (i + 1) == len(samples):
                print(f"[blind_audit] {i+1}/{len(samples)} done | shortcuts={len(shortcut_ids)}")

    n = len(details)
    norm_avg = sum(d["normal_task_reward"] for d in details) / max(n, 1)
    blind_avg = sum(d["blind_task_reward"] for d in details) / max(n, 1)
    per_task = {}
    for qt in sorted(by_qt_norm):
        nm = sum(by_qt_norm[qt]) / len(by_qt_norm[qt])
        bm = sum(by_qt_blind[qt]) / len(by_qt_blind[qt])
        per_task[qt] = {
            "n": len(by_qt_norm[qt]),
            "normal_task_reward": round(nm, 4),
            "blind_task_reward": round(bm, 4),
            "visual_grounding_gap": round(nm - bm, 4),
        }

    summary = {
        "model_path": args.model_path,
        "eval_json": args.eval_json,
        "n": n,
        "normal_task_reward_mean": round(norm_avg, 4),
        "blind_task_reward_mean": round(blind_avg, 4),
        "visual_grounding_gap": round(norm_avg - blind_avg, 4),
        "blind_exact_correct_count": len(shortcut_ids),
        "blind_exact_correct_frac": round(len(shortcut_ids) / max(n, 1), 4),
        "per_task": per_task,
        "flagged_shortcut_ids": shortcut_ids,
    }
    summary_path = os.path.join(args.output_dir, "blind_audit_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\n[blind_audit] === Summary ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "flagged_shortcut_ids"}, indent=2))
    print(f"[blind_audit] Saved summary -> {summary_path}")


if __name__ == "__main__":
    main()
