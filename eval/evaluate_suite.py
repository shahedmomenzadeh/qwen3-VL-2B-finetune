#!/usr/bin/env python3
"""
eval/evaluate_suite.py — Standalone native-bf16 KV-cached evaluation suite for Qwen3-VL-2B.

Evaluates MCQ, Phase Recognition (P01..P13 + DAG score + per-class recall), Boundary Detection
(exp reward, MAE, median error), and Temporal Localization (avg tIoU, tIoU@0.5), plus blind
constant-guess temporal baselines and predicted A/B/C/D option balance.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from transformers import AutoProcessor

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from constants import (
    DEFAULT_IM_END_TOKEN,
    DEFAULT_IM_START_TOKEN,
    DEFAULT_VIDEO_TOKEN,
    SYSTEM_MESSAGE,
)
from dataset.data_utils import (
    get_mm_token_type_ids,
    get_qwen_multimodal_settings,
    get_video_info,
    llava_to_openai,
    load_video_meta_cache,
    lookup_video_meta,
    resolve_effective_nframes,
    use_default_system_message,
)
from model.load_model import load_qwen_vl_generation_model
from train.reward_funcs import (
    CATARACT_PHASE_DAG,
    compute_reward,
    normalize_phase,
    normalize_phase_name,
)
from utils import resolve_torch_dtype

MCQ_TASKS = {"step_identification", "visual_observation", "instrument_identification"}
PHASE_TASKS = {"timestamp_to_phase", "contextual_phase_recognition"}


def _build_prompt_inputs(
    sample: Dict[str, Any],
    video_root: str,
    processor,
    model_type: str,
    patch_size: int,
    return_video_metadata: bool,
    nframes: int,
    vmin: int,
    vmax: int,
    meta_cache: Dict[str, Dict[str, Any]],
):
    rel_video = sample["video"]
    video_path = rel_video if os.path.isabs(rel_video) else os.path.join(video_root, rel_video)
    qtype = str(sample.get("question_type", ""))
    is_phase = bool(sample.get("is_phase_task", False) or qtype.lower() in (PHASE_TASKS | {"boundary_detection", "temporal_localization"}))
    eff_nf = resolve_effective_nframes(
        nframes,
        source=str(sample.get("source", "")),
        question_type=qtype,
        is_phase_task=is_phase,
        min_phase_nframes=50 if is_phase else None,
        task_adaptive=True,
    )
    dur = sample.get("duration_sec")
    if dur is None:
        meta = lookup_video_meta(meta_cache, video_path, rel_path=rel_video, dataset_tag="grpo")
        if meta and meta.get("duration_sec", 0.0) > 0:
            dur = float(meta["duration_sec"])

    video_input, video_kwargs = get_video_info(
        video_path,
        vmin,
        vmax,
        None,
        None,
        None,
        eff_nf,
        patch_size,
        return_video_metadata=return_video_metadata,
        meta_cache=meta_cache,
        rel_path=rel_video,
        dataset_tag="grpo",
        enforce_qwen3_pixel_align=True,
    )
    convs = llava_to_openai(sample["conversations"], is_video=True)
    user_turn = convs[0]
    prefix = ""
    if SYSTEM_MESSAGE and use_default_system_message(model_type):
        prefix = f"{DEFAULT_IM_START_TOKEN}system\n{SYSTEM_MESSAGE}{DEFAULT_IM_END_TOKEN}\n"
    prompt_text = (
        f"{prefix}{DEFAULT_IM_START_TOKEN}{user_turn['role']}\n{user_turn['content']}{DEFAULT_IM_END_TOKEN}\n"
        f"{DEFAULT_IM_START_TOKEN}assistant\n"
    )
    if model_type in {"qwen3_vl", "qwen3_vl_moe", "qwen3_5", "qwen3_5_moe"}:
        vdata, vmeta = video_input
        inputs = processor(
            text=[prompt_text],
            images=None,
            videos=[vdata],
            padding=False,
            do_resize=False,
            return_tensors="pt",
            **video_kwargs,
            video_metadata=[vmeta],
        )
    else:
        inputs = processor(
            text=[prompt_text],
            images=None,
            videos=[video_input],
            padding=False,
            do_resize=False,
            return_tensors="pt",
            **video_kwargs,
        )
    inputs["mm_token_type_ids"] = get_mm_token_type_ids(inputs, inputs["input_ids"])
    return inputs, dur


def _compute_blind_temporal_baselines(records: List[Dict[str, Any]]) -> Dict[str, float]:
    b_ts = []
    b_pairs = []
    t_iv = []
    t_triples = []
    for r in records:
        qt = r["question_type"]
        gt = r["ground_truth"]
        dur = r.get("duration_sec")
        if qt == "boundary_detection" and isinstance(gt, dict) and "timestamp" in gt:
            gt_t = float(gt["timestamp"])
            b_ts.append(gt_t)
            if dur is not None and float(dur) > 0.0:
                b_pairs.append((gt_t, float(dur)))
        elif qt == "temporal_localization" and isinstance(gt, dict) and "start" in gt and "end" in gt:
            gs, ge = float(gt["start"]), float(gt["end"])
            t_iv.append((gs, ge))
            if dur is not None and float(dur) > 0.0:
                t_triples.append((gs, ge, float(dur)))
    out: Dict[str, float] = {}
    if b_ts:
        med = sorted(b_ts)[len(b_ts) // 2]
        out["boundary_median_ts"] = round(med, 3)
        out["boundary_blind_exp_reward"] = round(sum(math.exp(-abs(t - med) / 1.5) for t in b_ts) / len(b_ts), 4)
        out["boundary_blind_mae_sec"] = round(sum(abs(t - med) for t in b_ts) / len(b_ts), 4)
    if b_pairs:
        errs = [abs(0.34 * d - t) for t, d in b_pairs]
        out["boundary_dur_blind_exp_reward"] = round(sum(math.exp(-e / 1.5) for e in errs) / len(errs), 4)
        out["boundary_dur_blind_mae_sec"] = round(sum(errs) / len(errs), 4)
    if t_iv:
        ms = sorted(x[0] for x in t_iv)[len(t_iv) // 2]
        me = sorted(x[1] for x in t_iv)[len(t_iv) // 2]
        ious = []
        for gs, ge in t_iv:
            inter = max(0.0, min(me, ge) - max(ms, gs))
            union = (me - ms) + (ge - gs) - inter
            ious.append((inter / union) if union > 0 else 0.0)
        out["temporal_median_start"] = round(ms, 3)
        out["temporal_median_end"] = round(me, 3)
        out["temporal_blind_avg_tiou"] = round(sum(ious) / len(ious), 4)
    if t_triples:
        d_ious = []
        for gs, ge, d in t_triples:
            ps, pe = 8.4, max(9.4, d - 1.0)
            inter = max(0.0, min(pe, ge) - max(ps, gs))
            union = (pe - ps) + (ge - gs) - inter
            d_ious.append((inter / union) if union > 0 else 0.0)
        out["temporal_dur_blind_avg_tiou"] = round(sum(d_ious) / len(d_ious), 4)
        out["temporal_dur_blind_tiou_at_05"] = round(sum(1 for v in d_ious if v >= 0.5) / len(d_ious), 4)
    return out


def _phase_dag_item_score(r: Dict[str, Any]) -> float:
    """Always compute DAG score (1.0 exact, 0.3 adjacent, 0.0 else) for apples-to-apples reporting."""
    if r.get("is_correct"):
        return 1.0
    gt = r.get("ground_truth")
    gt_pid = (
        normalize_phase(gt.get("phase_id", gt.get("phase")))
        if isinstance(gt, dict)
        else normalize_phase(gt)
    )
    parsed = r.get("parsed")
    pred_pid = None
    if isinstance(parsed, dict):
        ans = parsed.get("answer")
        if isinstance(ans, dict):
            pred_pid = normalize_phase(ans.get("phase_id", ans.get("phase")))
            if pred_pid is None:
                pred_pid = normalize_phase_name(ans.get("phase_name", ""))
        elif isinstance(ans, str):
            pred_pid = normalize_phase(ans) or normalize_phase_name(ans)
    if gt_pid and pred_pid and pred_pid in CATARACT_PHASE_DAG.get(gt_pid, set()):
        return 0.3
    return 0.0


def summarize_predictions(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(results)
    if n == 0:
        return {"n": 0}

    summary: Dict[str, Any] = {
        "n": n,
        "avg_total_reward": round(sum(r["total_reward"] for r in results) / n, 4),
        "avg_task_reward": round(sum(r["task_reward"] for r in results) / n, 4),
        "exact_acc": round(sum(1 for r in results if r["is_correct"]) / n, 4),
        "json_parse_rate": round(sum(1 for r in results if r["json_valid"]) / n, 4),
        "avg_comp_tokens": round(sum(r["comp_tokens"] for r in results) / n, 2),
    }

    by_qt: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in results:
        by_qt[r["question_type"]].append(r)

    per_task = {}
    for qt, items in sorted(by_qt.items()):
        m = len(items)
        per_task[qt] = {
            "n": m,
            "exact_acc": round(sum(1 for r in items if r["is_correct"]) / m, 4),
            "avg_task_reward": round(sum(r["task_reward"] for r in items) / m, 4),
            "json_parse_rate": round(sum(1 for r in items if r["json_valid"]) / m, 4),
        }
    summary["per_task"] = per_task

    mcq_items = [r for qt, rs in by_qt.items() if qt in MCQ_TASKS for r in rs]
    if mcq_items:
        pred_dist = Counter()
        gold_dist = Counter()
        for r in mcq_items:
            gold_dist[str(r["ground_truth"]).strip().upper()[:1]] += 1
            parsed = r.get("parsed")
            if isinstance(parsed, dict) and isinstance(parsed.get("answer"), str):
                ch = parsed["answer"].strip().upper()[:1]
                pred_dist[ch if ch in "ABCD" else "OTHER"] += 1
            else:
                pred_dist["INVALID"] += 1
        summary["mcq"] = {
            "n": len(mcq_items),
            "acc": round(sum(1 for r in mcq_items if r["is_correct"]) / len(mcq_items), 4),
            "gold_dist": dict(sorted(gold_dist.items())),
            "pred_dist": dict(sorted(pred_dist.items())),
        }

    ph_items = [r for qt, rs in by_qt.items() if qt in PHASE_TASKS for r in rs]
    if ph_items:
        per_cls_tot = Counter()
        per_cls_hit = Counter()
        for r in ph_items:
            gt = r["ground_truth"]
            gt_pid = (
                normalize_phase(gt.get("phase_id", gt.get("phase")))
                if isinstance(gt, dict)
                else normalize_phase(gt)
            ) or "UNK"
            per_cls_tot[gt_pid] += 1
            if r["is_correct"]:
                per_cls_hit[gt_pid] += 1
        summary["phase"] = {
            "n": len(ph_items),
            "exact_acc": round(sum(1 for r in ph_items if r["is_correct"]) / len(ph_items), 4),
            "dag_score": round(sum(_phase_dag_item_score(r) for r in ph_items) / len(ph_items), 4),
            "per_class_recall": {
                pid: {
                    "correct": per_cls_hit[pid],
                    "total": per_cls_tot[pid],
                    "recall": round(per_cls_hit[pid] / per_cls_tot[pid], 4),
                }
                for pid in sorted(per_cls_tot)
            },
        }
        orig_ph = [r for r in ph_items if r.get("source") != "val_ph_supplement"]
        if orig_ph and len(orig_ph) != len(ph_items):
            summary["phase_orig_only"] = {
                "n": len(orig_ph),
                "exact_acc": round(sum(1 for r in orig_ph if r["is_correct"]) / len(orig_ph), 4),
                "dag_score": round(sum(_phase_dag_item_score(r) for r in orig_ph) / len(orig_ph), 4),
            }

    bd_items = by_qt.get("boundary_detection", [])
    if bd_items:
        errs = []
        for r in bd_items:
            parsed = r.get("parsed")
            if isinstance(parsed, dict) and isinstance(parsed.get("answer"), dict) and "timestamp" in parsed["answer"]:
                try:
                    errs.append(abs(float(parsed["answer"]["timestamp"]) - float(r["ground_truth"]["timestamp"])))
                except (TypeError, ValueError):
                    pass
        errs_sorted = sorted(errs)
        summary["boundary_detection"] = {
            "n": len(bd_items),
            "exp_reward": round(sum(r["task_reward"] for r in bd_items) / len(bd_items), 4),
            "mae_sec": round(sum(errs_sorted) / len(errs_sorted), 4) if errs_sorted else None,
            "median_err_sec": round(errs_sorted[len(errs_sorted) // 2], 4) if errs_sorted else None,
            "parsed_count": len(errs_sorted),
        }

    tl_items = by_qt.get("temporal_localization", [])
    if tl_items:
        summary["temporal_localization"] = {
            "n": len(tl_items),
            "avg_tiou": round(sum(r["task_reward"] for r in tl_items) / len(tl_items), 4),
            "tiou_at_05": round(sum(1 for r in tl_items if r["task_reward"] >= 0.5) / len(tl_items), 4),
        }

    summary["blind_temporal_baselines"] = _compute_blind_temporal_baselines(results)
    return summary


def main():
    ap = argparse.ArgumentParser(description="Standalone bf16 evaluation suite for Qwen3-VL-2B RLVR.")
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

    results: List[Dict[str, Any]] = []
    pred_path = os.path.join(args.output_dir, "predictions.jsonl")
    with open(pred_path, "w", encoding="utf-8") as out_f:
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
                print(f"[eval_suite] WARNING skipping sample {sample.get('id', i)}: {exc}")
                continue

            inputs = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in inputs.items()}
            prompt_len = inputs["input_ids"].shape[1]
            with torch.no_grad():
                gen_ids = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                    use_cache=True,
                )
            comp_ids = gen_ids[0, prompt_len:]
            pred_text = tokenizer.decode(comp_ids, skip_special_tokens=True)
            rd = compute_reward(
                prediction=pred_text,
                task_type=sample.get("question_type", ""),
                ground_truth=sample.get("correct_answer", ""),
                duration_sec=dur,
                comp_tokens=int(comp_ids.numel()),
                max_comp_tokens=args.max_new_tokens,
            )
            rec = {
                "id": sample.get("id", f"eval_{i}"),
                "question_type": sample.get("question_type", "unknown"),
                "source": sample.get("source", ""),
                "ground_truth": sample.get("correct_answer"),
                "duration_sec": dur,
                "prediction": pred_text,
                "comp_tokens": int(comp_ids.numel()),
                "total_reward": rd["total_reward"],
                "task_reward": rd["task_reward"],
                "format_reward": rd["format_reward"],
                "is_correct": rd["is_correct"],
                "json_valid": rd["json_valid"],
                "parsed": rd["parsed"],
            }
            results.append(rec)
            out_f.write(json.dumps({k: v for k, v in rec.items() if k != "parsed"}, ensure_ascii=False) + "\n")
            if (i + 1) % 25 == 0 or (i + 1) == len(samples):
                print(f"[eval_suite] {i+1}/{len(samples)} done | running_exact={sum(r['is_correct'] for r in results)/len(results):.3f}")

    summary = summarize_predictions(results)
    summary["model_path"] = args.model_path
    summary["eval_json"] = args.eval_json
    summary["nframes"] = args.nframes
    summary_path = os.path.join(args.output_dir, "summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\n[eval_suite] === Summary ({args.eval_json}) ===")
    print(json.dumps(summary, indent=2))
    print(f"[eval_suite] Saved summary -> {summary_path}")


if __name__ == "__main__":
    main()
