#!/usr/bin/env python3
"""
data/prepare_optimized_datasets.py — Clean, de-bias, split, and cache SFT & GRPO datasets.

Implements Phase 1 of the Qwen3-VL-2B surgical post-training optimization plan:
  1. Repairs malformed MCQ option prefixes (e.g. `0)`, `/B)`, `&D)`, `)D)`, `ed)`) and drops
     unrecoverable records / exact duplicate lines (`Train/Zj0hcokB5Lg/clip_01_sft.jsonl`).
  2. Uniformly balances MCQ option letters (A/B/C/D ~25% each) across SFT & GRPO splits,
     updating prose SFT answer text and replacing biased GRPO `"answer": "B"` prompt examples
     with a neutral unified JSON schema: {"observation", "reasoning", "answer"}.
  3. Breaks the 96.88% SFT <-> GRPO YouTube MCQ duplication by partitioning Train YouTube
     procedures into strictly disjoint SFT-only and GRPO-only pools (0% MCQ overlap).
  4. Closes the SFT -> GRPO cold-start cliff:
       - Converts balanced labeled SFT PH_* clips (all 13 phases P01..P13, incl. P13 Idle & P11)
         into the exact RL JSON schema.
       - Converts a slice of SFT-only YT MCQs into the exact RL JSON schema.
       - Moves a small disjoint slice of GRPO Train boundary_detection / temporal_localization
         items into SFT cold-start (removed from grpo_train.json -> 0% duplicate leakage).
  5. Balances rare/missing phase classes in Train (adds P13 Idle & extra P11 from PH_* metadata)
     and optionally supplements missing Validation contextual_phase_recognition classes
     (P01, P05, P11, P13) flagged with `"source": "val_ph_supplement"`. Test stays untouched
     except for MCQ syntax repair, option shuffling, and neutral JSON prompt formatting.
  6. Builds `video_meta_cache.json` (total_frames, fps, width, height, duration_sec) once so
     training never double-opens MP4 files.
  7. Emits `dataset_prep_report.json` with full before/after diagnostics and blind baselines.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

LETTERS = ("A", "B", "C", "D")

PHASE_ID_TO_NAME: Dict[str, str] = {
    "P01": "Incision",
    "P02": "Viscoelastic",
    "P03": "Capsulorhexis",
    "P04": "Hydrodissection",
    "P05": "Phacoemulsification",
    "P06": "Irrigation-Aspiration",
    "P07": "Capsule Polishing",
    "P08": "Lens Implantation",
    "P09": "Lens Positioning",
    "P10": "Viscoelastic Suction",
    "P11": "Anterior Chamber Flushing",
    "P12": "Tonifying-Antibiotics",
    "P13": "Idle",
}

PHASE_GLOSSARY_TEXT = (
    "The available surgical phases are:\n"
    "P01 - Incision: Initial corneal incision\n"
    "P02 - Viscoelastic: Injection of viscoelastic material\n"
    "P03 - Capsulorhexis: Continuous circular anterior capsulotomy\n"
    "P04 - Hydrodissection: Fluid separation and lens mobilization\n"
    "P05 - Phacoemulsification: Ultrasonic lens-nucleus fragmentation and removal\n"
    "P06 - Irrigation-Aspiration: Removal of cortex or residual lens material\n"
    "P07 - Capsule Polishing: Cleaning or polishing the lens capsule\n"
    "P08 - Lens Implantation: Insertion of the intraocular lens\n"
    "P09 - Lens Positioning: Adjusting or positioning the lens\n"
    "P10 - Viscoelastic Suction: Removal of viscoelastic material\n"
    "P11 - Anterior Chamber Flushing: Flushing the anterior chamber\n"
    "P12 - Tonifying-Antibiotics: Tonifying and antibiotic administration\n"
    "P13 - Idle: No target surgical action or inactive time"
)

# Regex capturing normal and corrupted MCQ option lines (e.g. A), 0), /B), &D), )D), ed))
_OPT_LINE_RE = re.compile(r"^\s*(?:[&/)]?([A-Da-d0])|ed)\)\s+(.+?)\s*$")
_SFT_ANS_RE = re.compile(
    r"(.*?)((?:Therefore|Thus|Hence)[,\s]+the\s+answer\s+is\s+)([A-D0])(?:\)\s*([^\n.]*))?\.?\s*$",
    re.DOTALL | re.IGNORECASE,
)


def _neutral_json_suffix(task_type: str, placeholder_letter: str = "C", placeholder_phase: str = "P04") -> str:
    """Unified neutral JSON prompt suffix matching {"observation", "reasoning", "answer"}."""
    if task_type in {"step_identification", "visual_observation", "instrument_identification"}:
        return (
            'Respond ONLY with a single JSON object with exactly three keys: '
            '"observation", "reasoning", and "answer". '
            '"observation" briefly describes the visible instruments, anatomy, and action in the video. '
            '"reasoning" explains how those observations support your choice (1-2 sentences). '
            '"answer" is a single uppercase letter (A, B, C, or D). '
            'No extra text, no markdown fences.'
        )
    if task_type == "boundary_detection":
        return (
            'Respond ONLY with a single JSON object with exactly three keys: '
            '"observation", "reasoning", and "answer". '
            '"observation" describes the visual transition from inactive to active phase (with approximate seconds). '
            '"reasoning" explains why the phase starts at that timestamp (1-2 sentences). '
            '"answer" is {"timestamp": <seconds_float>}. '
            'No extra text, no markdown fences.'
        )
    if task_type == "temporal_localization":
        return (
            'Respond ONLY with a single JSON object with exactly three keys: '
            '"observation", "reasoning", and "answer". '
            '"observation" describes when the target phase begins and ends in the clip. '
            '"reasoning" briefly justifies the start and end boundaries (1-2 sentences). '
            '"answer" is {"start": <seconds_float>, "end": <seconds_float>} with start < end. '
            'No extra text, no markdown fences.'
        )
    # Phase recognition tasks (timestamp_to_phase, contextual_phase_recognition)
    return (
        'Respond ONLY with a single JSON object with exactly three keys: '
        '"observation", "reasoning", and "answer". '
        '"observation" describes the visible instruments, anatomy, and surgical action at the queried moment. '
        '"reasoning" maps those visual cues to one surgical phase (1-2 sentences). '
        '"answer" is {"phase_id": "<P01..P13>", "phase_name": "<exact phase name>"}. '
        'No extra text, no markdown fences.'
    )


class BalancedLetterAllocator:
    """Deterministic bag-shuffled target letter allocator for exact ~25% A/B/C/D balance."""

    def __init__(self, rng: random.Random):
        self.rng = rng
        self._bag: List[str] = []

    def next_letter(self, num_options: int = 4) -> str:
        if num_options != 4:
            return LETTERS[self.rng.randrange(num_options)]
        if not self._bag:
            self._bag = list(LETTERS)
            self.rng.shuffle(self._bag)
        return self._bag.pop()


def parse_and_repair_mcq(
    text: str,
    raw_answer: str,
) -> Optional[Tuple[str, List[Tuple[str, str]], int, bool]]:
    """
    Parse an MCQ prompt into (stem, options[(orig_letter, option_text), ...], correct_idx, was_repaired).
    Repairs malformed option prefixes (`0)`, `/B)`, `&D)`, `)D)`, `ed)`).
    Returns None if unrecoverable.
    """
    lines = [ln.strip() for ln in str(text).splitlines()]
    # Strip trailing instruction lines ("Provide your reasoning...", "Respond ONLY with...")
    kept: List[str] = []
    for ln in lines:
        low = ln.lower()
        if low.startswith("provide your reasoning") or low.startswith("respond only with") or low.startswith("respond with a single json"):
            break
        if ln:
            kept.append(ln)

    if len(kept) < 3:
        return None

    stem_lines: List[str] = []
    raw_opts: List[Tuple[str, str, bool]] = []
    started_opts = False
    for ln in kept:
        m = _OPT_LINE_RE.match(ln)
        if m:
            started_opts = True
            raw_prefix = ln.split(")", 1)[0].strip()
            opt_text = m.group(2).strip()
            was_bad = raw_prefix not in LETTERS
            raw_opts.append((raw_prefix.upper(), opt_text, was_bad))
        elif not started_opts:
            stem_lines.append(ln)
        else:
            # Continuation line of previous option
            if raw_opts:
                p, ot, wb = raw_opts[-1]
                raw_opts[-1] = (p, f"{ot} {ln}".strip(), wb)

    if len(raw_opts) < 2 or len(raw_opts) > 4:
        return None

    stem = "\n".join(stem_lines).strip()
    if not stem:
        return None

    was_repaired = any(wb for _, _, wb in raw_opts)
    # Check sequential prefix validity
    expected = list(LETTERS[: len(raw_opts)])
    prefixes = [p for p, _, _ in raw_opts]
    if prefixes != expected:
        was_repaired = True

    # Resolve original correct answer index
    ans_clean = str(raw_answer or "").strip().upper()
    m_ans = re.match(r"^([A-D0])(?:\)|\.|\b|$)", ans_clean)
    if not m_ans:
        return None
    ans_char = m_ans.group(1)

    correct_idx: Optional[int] = None
    # First try exact match on original prefix (handles cases like A, B, D with ans=D)
    for idx, (orig_p, _, _) in enumerate(raw_opts):
        if orig_p == ans_char:
            correct_idx = idx
            break
    # Fallback: positional index for valid letter A..D
    if correct_idx is None and ans_char in LETTERS:
        pos = LETTERS.index(ans_char)
        if pos < len(raw_opts):
            correct_idx = pos
            was_repaired = True
    if correct_idx is None:
        return None

    repaired_opts = [(LETTERS[i], ot) for i, (_, ot, _) in enumerate(raw_opts)]
    return stem, repaired_opts, correct_idx, was_repaired


def shuffle_mcq(
    stem: str,
    options: List[Tuple[str, str]],
    correct_idx: int,
    allocator: BalancedLetterAllocator,
    rng: random.Random,
) -> Tuple[str, str, List[Tuple[str, str]]]:
    """
    Shuffle options so the correct option lands at a balanced target letter (~25% each for 4 opts).
    Returns (formatted_question_and_options, new_correct_letter, new_options).
    """
    n = len(options)
    correct_text = options[correct_idx][1]
    distractors = [ot for i, (_, ot) in enumerate(options) if i != correct_idx]
    rng.shuffle(distractors)

    target_letter = allocator.next_letter(n)
    target_idx = LETTERS.index(target_letter)

    arranged: List[str] = []
    d_iter = iter(distractors)
    for i in range(n):
        if i == target_idx:
            arranged.append(correct_text)
        else:
            arranged.append(next(d_iter))

    new_opts = [(LETTERS[i], arranged[i]) for i in range(n)]
    q_block = stem + "\n" + "\n".join(f"{l}) {t}" for l, t in new_opts)
    return q_block, target_letter, new_opts


def split_reasoning_and_answer_sft(asst_text: str) -> Tuple[str, Optional[str], Optional[str]]:
    """Extract (reasoning_prose, orig_letter, orig_opt_text) from SFT prose MCQ response."""
    txt = str(asst_text or "").strip()
    m = _SFT_ANS_RE.match(txt)
    if not m:
        return txt, None, None
    reasoning = m.group(1).strip()
    orig_letter = m.group(3).upper()
    orig_opt_text = (m.group(4) or "").strip()
    return reasoning, orig_letter, orig_opt_text


def make_obs_reasoning_from_prose(prose: str, fallback_obs: str = "") -> Tuple[str, str]:
    """Split a 1-3 sentence clinical prose explanation cleanly into (observation, reasoning)."""
    text = re.sub(r"\s+", " ", str(prose or "")).strip()
    if not text:
        return fallback_obs or "Cataract surgical field visible in the operating microscope view.", "Matches the observed surgical activity."
    # Split on sentence boundary while respecting decimals like "8.5 s"
    sents = re.split(r"(?<=[.!?])\s+(?=[A-Z])", text)
    sents = [s.strip() for s in sents if s.strip()]
    if len(sents) >= 2:
        obs = sents[0]
        reas = " ".join(sents[1:])
    else:
        obs = sents[0]
        reas = f"Based on these visual findings, this corresponds to the stated surgical answer."
    if len(obs) < 10:
        obs = (obs + " " + (fallback_obs or "Surgical instruments and ocular structures are visible.")).strip()
    if len(reas) < 10:
        reas = f"These visual cues directly identify the target surgical state."
    return obs, reas


def _build_json_answer_str(observation: str, reasoning: str, answer_obj: Any) -> str:
    return json.dumps(
        {
            "observation": observation,
            "reasoning": reasoning,
            "answer": answer_obj,
        },
        ensure_ascii=False,
    )


def _extract_prompt_text_from_grpo(record: Dict[str, Any]) -> Tuple[Optional[str], str]:
    video_rel = None
    texts = []
    for part in record["prompt"][0]["content"]:
        ptype = part.get("type")
        if ptype == "video":
            video_rel = part.get("video")
        elif ptype == "text":
            texts.append(part.get("text", ""))
    return video_rel, "\n".join(texts).strip()


def _extract_question_stem_for_phase(prompt_text: str) -> str:
    """Keep the task question and phase glossary, stripping legacy JSON formatting footer."""
    markers = [
        "\n\nRespond with a single JSON object",
        "\nRespond with a single JSON object",
        "\n\nRespond ONLY with a JSON object",
    ]
    base = prompt_text
    for mk in markers:
        idx = base.find(mk)
        if idx != -1:
            base = base[:idx].strip()
            break
    return base.strip()


def _probe_single_video(full_path: str) -> Optional[Dict[str, Any]]:
    if not os.path.exists(full_path):
        return None
    # Fast header read via OpenCV first (avoids full frame decode)
    try:
        import cv2

        cap = cv2.VideoCapture(full_path)
        if cap.isOpened():
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            cap.release()
            if total > 0 and fps > 0.0 and math.isfinite(fps):
                return {
                    "total_frames": total,
                    "fps": round(fps, 4),
                    "width": width,
                    "height": height,
                    "duration_sec": round(total / fps, 3),
                }
    except Exception:
        pass

    # Fallback: decord
    try:
        from decord import VideoReader, cpu

        vr = VideoReader(full_path, ctx=cpu(0))
        total = len(vr)
        fps = float(vr.get_avg_fps() or 0.0)
        h, w = vr[0].shape[:2] if total > 0 else (0, 0)
        if total > 0:
            dur = round(total / fps, 3) if fps > 0 else 0.0
            return {
                "total_frames": int(total),
                "fps": round(fps, 4) if fps > 0 else 0.0,
                "width": int(w),
                "height": int(h),
                "duration_sec": dur,
            }
    except Exception:
        pass
    return None


def build_video_meta_cache(
    requests: List[Tuple[str, str, str]],
    max_workers: int = 8,
    existing_cache: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Dict[str, Any]]:
    """
    Probe unique (tag, rel_path, full_path) entries in parallel.
    Reuses valid entries from `existing_cache` when available to avoid redundant probing.
    Saves both `f"{tag}::{rel_path}"` and (when unambiguous) `rel_path` keys.
    """
    seen_full: Dict[str, Tuple[str, str]] = {}
    unique_items: List[Tuple[str, str, str]] = []
    for tag, rel_p, full_p in requests:
        key = f"{tag}::{rel_p}"
        if key not in seen_full:
            seen_full[key] = (rel_p, full_p)
            unique_items.append((key, rel_p, full_p))

    cache: Dict[str, Dict[str, Any]] = dict(existing_cache) if existing_cache else {}
    rel_conflict: Dict[str, set] = defaultdict(set)
    full_cache: Dict[str, Optional[Dict[str, Any]]] = {}

    to_probe_fulls = set()
    reused = 0
    for tagged_key, rel_p, full_p in unique_items:
        cached = cache.get(tagged_key)
        if isinstance(cached, dict) and cached.get("total_frames", 0) > 0 and cached.get("duration_sec", 0) > 0:
            full_cache[full_p] = cached
            reused += 1
        else:
            to_probe_fulls.add(full_p)

    unique_fulls = sorted(to_probe_fulls)
    if unique_fulls:
        print(f"[prepare_opt] Probing metadata for {len(unique_fulls)} new video files ({reused} reused from cache, workers={max_workers})...")
        with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
            futs = {pool.submit(_probe_single_video, fp): fp for fp in unique_fulls}
            for i, fut in enumerate(as_completed(futs), 1):
                fp = futs[fut]
                try:
                    full_cache[fp] = fut.result()
                except Exception:
                    full_cache[fp] = None
                if i % 500 == 0 or i == len(unique_fulls):
                    print(f"  probed {i}/{len(unique_fulls)} files...")
    else:
        print(f"[prepare_opt] Reused all {reused} video metadata entries from existing cache (0 new probes).")

    for tagged_key, rel_p, full_p in unique_items:
        meta = full_cache.get(full_p)
        if meta is None:
            continue
        cache[tagged_key] = meta
        rel_conflict[rel_p].add((meta["total_frames"], meta["duration_sec"]))

    # Also store bare rel_path when identical across datasets for simpler lookup
    for tagged_key, rel_p, full_p in unique_items:
        meta = cache.get(tagged_key)
        if meta is not None and len(rel_conflict[rel_p]) == 1 and rel_p not in cache:
            cache[rel_p] = meta

    print(f"[prepare_opt] Video meta cache populated: {len(full_cache)} total, {sum(1 for v in full_cache.values() if v)} ok.")
    return cache


def load_ph_clip_metadata(sft_dir: str, split: str) -> List[Dict[str, Any]]:
    """
    Read labeled PH_* clip metadata (`clip_*.jsonl`, excluding `clip_*_sft.jsonl`).
    Also enriches missing `visual_description` from sibling `clip_*_sft.jsonl` so LUFFY
    rescues receive genuine critic-accepted visual descriptions instead of empty templates.
    """
    records: List[Dict[str, Any]] = []
    pattern = os.path.join(sft_dir, split, "PH_*", "clip_*.jsonl")
    for fp in sorted(glob.glob(pattern)):
        if fp.endswith("_sft.jsonl") or fp.endswith("_grpo.jsonl"):
            continue
        sibling_desc = ""
        sft_fp = fp[:-len(".jsonl")] + "_sft.jsonl"
        if os.path.isfile(sft_fp):
            try:
                with open(sft_fp, "r", encoding="utf-8") as sf:
                    s_line = sf.readline().strip()
                    if s_line:
                        sd = json.loads(s_line)
                        msgs = sd.get("messages") or []
                        if len(msgs) >= 2 and isinstance(msgs[1], dict):
                            sibling_desc = str(msgs[1].get("content", "")).strip()
            except Exception:
                sibling_desc = ""

        with open(fp, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                d = json.loads(line)
                pid = str(d.get("phase_id", "")).strip().upper()
                if pid not in PHASE_ID_TO_NAME:
                    continue
                vpath = str(d.get("video_path", "")).strip()
                if not vpath:
                    continue
                if not str(d.get("visual_description") or "").strip() and sibling_desc:
                    d["visual_description"] = sibling_desc
                rel = f"{split}/{vpath}"
                d["_rel_path"] = rel
                d["_split"] = split
                d["_proc_id"] = os.path.basename(os.path.dirname(fp))
                records.append(d)
    return records


def build_ph_json_coldstart_sample(
    meta: Dict[str, Any],
    task_type: str,
    rng: random.Random,
    sample_id_prefix: str = "cold_ph",
    for_grpo: bool = False,
) -> Dict[str, Any]:
    """Build a JSON-formatted phase recognition record from PH_* clip metadata."""
    pid = meta["phase_id"].strip().upper()
    pname = PHASE_ID_TO_NAME[pid]
    rel = meta["_rel_path"]
    proc_id = meta["_proc_id"]
    stem = os.path.splitext(os.path.basename(rel))[0]
    dur = float(meta.get("duration_sec") or meta.get("clip_duration_seconds") or 0.0)
    vis_desc = str(meta.get("visual_description") or "").strip()
    instruments = meta.get("instruments") or []
    anatomy = meta.get("anatomy") or []

    if task_type == "timestamp_to_phase" and dur >= 4.0:
        t_q = round(rng.uniform(0.25 * dur, 0.75 * dur), 1)
        q_head = f"At {t_q:.1f} seconds in this clip, what surgical phase is occurring?"
        obs_prefix = f"At {t_q:.1f} s into the clip, "
    else:
        task_type = "contextual_phase_recognition"
        q_head = "What surgical phase is primarily occurring throughout this clip?"
        obs_prefix = "Across this clip, "

    suffix = _neutral_json_suffix(task_type)
    prompt_val = f"<video>\n{q_head}\n\n{PHASE_GLOSSARY_TEXT}\n\n{suffix}"

    inst_str = ", ".join(str(x) for x in instruments[:4]) if instruments else ""
    anat_str = ", ".join(str(x) for x in anatomy[:4]) if anatomy else ""
    if vis_desc:
        obs, _ = make_obs_reasoning_from_prose(vis_desc)
        if task_type == "timestamp_to_phase" and not obs.lower().startswith("at "):
            obs = f"{obs_prefix}{obs[0].lower() + obs[1:]}" if len(obs) > 1 else f"{obs_prefix}{obs}"
    else:
        detail_bits = []
        if inst_str:
            detail_bits.append(f"visible instruments include {inst_str}")
        if anat_str:
            detail_bits.append(f"visible anatomy includes {anat_str}")
        prev_p = str(meta.get("previous_phase") or "").strip().upper()
        next_p = str(meta.get("next_phase") or "").strip().upper()
        ctx_b = str(meta.get("context_bucket") or "").strip().replace("_", " ")
        if prev_p in PHASE_ID_TO_NAME and next_p in PHASE_ID_TO_NAME:
            detail_bits.append(
                f"transition context goes from {PHASE_ID_TO_NAME[prev_p]} ({prev_p}) "
                f"through {pname} ({pid}) to {PHASE_ID_TO_NAME[next_p]} ({next_p})"
            )
        elif prev_p in PHASE_ID_TO_NAME:
            detail_bits.append(f"following {PHASE_ID_TO_NAME[prev_p]} ({prev_p})")
        elif next_p in PHASE_ID_TO_NAME:
            detail_bits.append(f"preceding {PHASE_ID_TO_NAME[next_p]} ({next_p})")
        if ctx_b and ctx_b != "unk":
            detail_bits.append(f"clip context: {ctx_b}")
        obs = obs_prefix + ("; ".join(detail_bits) + "." if detail_bits else f"the operative view shows {pname.lower()} activity.")

    reas = f"These visual cues match {pid} - {pname}."
    ans_obj = {"phase_id": pid, "phase_name": pname}
    sid = f"{sample_id_prefix}_{proc_id}_{stem}_{task_type}"

    if for_grpo:
        return {
            "id": sid,
            "video": rel,
            "conversations": [
                {"from": "human", "value": prompt_val},
                {"from": "gpt", "value": ""},
            ],
            "correct_answer": ans_obj,
            "question_type": task_type,
            "reference_reasoning": f"{obs} {reas}".strip(),
            "reward_type": "deterministic",
            "duration_sec": round(dur, 3) if dur > 0 else None,
            "source": "ph_clip_meta",
            "is_phase_task": True,
        }

    return {
        "id": sid,
        "video": rel,
        "conversations": [
            {"from": "human", "value": prompt_val},
            {"from": "gpt", "value": _build_json_answer_str(obs, reas, ans_obj)},
        ],
        "question_type": task_type,
        "source": "coldstart_ph_json",
    }


def _collect_grpo_split(
    grpo_dir: str,
    split: str,
    rng: random.Random,
    allocator: BalancedLetterAllocator,
    allowed_yt_procs: Optional[set] = None,
    stats: Optional[Dict[str, Any]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Load, repair, shuffle, and normalize one GRPO split. Returns (mcq_samples, phase_samples)."""
    mcq_samples: List[Dict[str, Any]] = []
    phase_samples: List[Dict[str, Any]] = []
    seen_lines = set()

    split_dir = os.path.join(grpo_dir, split)
    clip_files = sorted(glob.glob(os.path.join(split_dir, "*", "clip_*_grpo.jsonl")))
    phase_files = sorted(glob.glob(os.path.join(split_dir, "PH_*", "grpo_*_grpo.jsonl")))

    for fp in clip_files:
        proc_id = os.path.basename(os.path.dirname(fp))
        if allowed_yt_procs is not None and proc_id not in allowed_yt_procs:
            continue
        stem = os.path.splitext(os.path.basename(fp))[0]
        with open(fp, "r", encoding="utf-8") as f:
            for li, line in enumerate(f):
                s = line.strip()
                if not s:
                    continue
                dedup_key = (fp, s)
                if dedup_key in seen_lines:
                    if stats is not None:
                        stats["duplicates_dropped"] += 1
                    continue
                seen_lines.add(dedup_key)

                d = json.loads(s)
                video_rel, prompt_text = _extract_prompt_text_from_grpo(d)
                if not video_rel:
                    continue
                full_rel = f"{split}/{video_rel}"
                qtype = str(d.get("question_type", "step_identification")).strip()
                raw_ans = str(d.get("correct_answer", "")).strip().upper()
                ref_reas = str(d.get("reference_reasoning", "")).strip()

                if stats is not None:
                    stats["grpo_mcq_letters_before"][raw_ans[:1]] += 1

                parsed = parse_and_repair_mcq(prompt_text, raw_ans)
                if parsed is None:
                    if stats is not None:
                        stats["mcq_dropped_unrecoverable"] += 1
                    continue
                q_stem, opts, corr_idx, was_rep = parsed
                if was_rep and stats is not None:
                    stats["mcq_repaired"] += 1

                q_block, new_letter, _ = shuffle_mcq(q_stem, opts, corr_idx, allocator, rng)
                if stats is not None:
                    stats["grpo_mcq_letters_after"][new_letter] += 1

                # Keep rich neutral prompt
                prompt_val = f"<video>\n{q_block}\n\n{_neutral_json_suffix(qtype, new_letter)}"
                mcq_samples.append(
                    {
                        "id": f"grpo_{proc_id}_{stem}_{li}",
                        "video": full_rel,
                        "conversations": [
                            {"from": "human", "value": prompt_val},
                            {"from": "gpt", "value": ""},
                        ],
                        "correct_answer": new_letter,
                        "question_type": qtype,
                        "reference_reasoning": ref_reas,
                        "reward_type": "deterministic",
                        "source": "grpo_yt_mcq",
                        "is_phase_task": False,
                    }
                )

    for fp in phase_files:
        proc_id = os.path.basename(os.path.dirname(fp))
        stem = os.path.splitext(os.path.basename(fp))[0]
        with open(fp, "r", encoding="utf-8") as f:
            for li, line in enumerate(f):
                s = line.strip()
                if not s:
                    continue
                d = json.loads(s)
                video_rel, prompt_text = _extract_prompt_text_from_grpo(d)
                if not video_rel:
                    continue
                full_rel = f"{split}/{video_rel}"
                qtype = str(d.get("question_type", "")).strip()
                ans_obj = d.get("correct_answer")
                ref_reas = str(d.get("reference_reasoning", "")).strip()

                q_body = _extract_question_stem_for_phase(prompt_text)
                prompt_val = f"<video>\n{q_body}\n\n{_neutral_json_suffix(qtype)}"
                phase_samples.append(
                    {
                        "id": f"grpo_{proc_id}_{stem}_{li}",
                        "video": full_rel,
                        "conversations": [
                            {"from": "human", "value": prompt_val},
                            {"from": "gpt", "value": ""},
                        ],
                        "correct_answer": ans_obj,
                        "question_type": qtype,
                        "reference_reasoning": ref_reas,
                        "reward_type": "deterministic",
                        "source": "grpo_ph_orig",
                        "is_phase_task": True,
                    }
                )

    return mcq_samples, phase_samples


def _collect_sft_split(
    sft_dir: str,
    split: str,
    rng: random.Random,
    allocator: BalancedLetterAllocator,
    allowed_yt_procs: Optional[set] = None,
    convert_mcq_to_json_prob: float = 1.0,
    stats: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Collect cleaned SFT samples (prose descriptions, full videos, repaired/shuffled MCQs)."""
    samples: List[Dict[str, Any]] = []
    seen_lines = set()
    split_dir = os.path.join(sft_dir, split)

    clip_files = sorted(glob.glob(os.path.join(split_dir, "*", "clip_*_sft.jsonl")))
    full_files = sorted(glob.glob(os.path.join(split_dir, "*", "full_video_sft.jsonl")))

    for fp in clip_files:
        proc_id = os.path.basename(os.path.dirname(fp))
        is_ph = proc_id.startswith("PH_")
        if not is_ph and allowed_yt_procs is not None and proc_id not in allowed_yt_procs:
            continue
        stem = os.path.splitext(os.path.basename(fp))[0]

        with open(fp, "r", encoding="utf-8") as f:
            for li, line in enumerate(f):
                s = line.strip()
                if not s:
                    continue
                dedup_key = (fp, s)
                if dedup_key in seen_lines:
                    if stats is not None:
                        stats["duplicates_dropped"] += 1
                    continue
                seen_lines.add(dedup_key)

                d = json.loads(s)
                msgs = d["messages"]
                video_rel = None
                user_texts = []
                for part in msgs[0]["content"]:
                    if part.get("type") == "video":
                        video_rel = part.get("video")
                    elif part.get("type") == "text":
                        user_texts.append(part.get("text", ""))
                if not video_rel:
                    continue
                full_rel = f"{split}/{video_rel}"
                user_text = "\n".join(user_texts).strip()
                asst_text = str(msgs[1]["content"]).strip()

                # Detect MCQ records (YT clip lines 1..3 or matching option syntax)
                is_mcq = (not is_ph) and (
                    "Provide your reasoning" in user_text
                    or "\nA)" in user_text
                    or "\nB)" in user_text
                )
                if is_mcq:
                    reas_prose, orig_letter, _ = split_reasoning_and_answer_sft(asst_text)
                    if orig_letter is None:
                        # Fallback search
                        m = re.search(r"\b([A-D])\)", asst_text)
                        orig_letter = m.group(1) if m else ""
                    if stats is not None:
                        stats["sft_mcq_letters_before"][orig_letter[:1]] += 1

                    parsed = parse_and_repair_mcq(user_text, orig_letter)
                    if parsed is None:
                        if stats is not None:
                            stats["sft_mcq_dropped"] += 1
                        continue
                    q_stem, opts, corr_idx, was_rep = parsed
                    if was_rep and stats is not None:
                        stats["sft_mcq_repaired"] += 1

                    q_block, new_letter, new_opts = shuffle_mcq(q_stem, opts, corr_idx, allocator, rng)
                    if stats is not None:
                        stats["sft_mcq_letters_after"][new_letter] += 1

                    new_opt_text = dict(new_opts)[new_letter]
                    if rng.random() < convert_mcq_to_json_prob:
                        obs, reas = make_obs_reasoning_from_prose(reas_prose)
                        prompt_val = f"<video>\n{q_block}\n\n{_neutral_json_suffix('step_identification', new_letter)}"
                        gpt_val = _build_json_answer_str(obs, reas, new_letter)
                        src = "sft_yt_mcq_json"
                    else:
                        prompt_val = f"<video>\n{q_block}\n\nProvide your reasoning first, then state your answer."
                        gpt_val = f"{reas_prose} Therefore the answer is {new_letter}) {new_opt_text}."
                        src = "sft_yt_mcq_prose"

                    samples.append(
                        {
                            "id": f"{proc_id}_{stem}_{li}",
                            "video": full_rel,
                            "conversations": [
                                {"from": "human", "value": prompt_val},
                                {"from": "gpt", "value": gpt_val},
                            ],
                            "question_type": "mcq",
                            "source": src,
                        }
                    )
                else:
                    # Clip visual description (YT or PH)
                    samples.append(
                        {
                            "id": f"{proc_id}_{stem}_{li}",
                            "video": full_rel,
                            "conversations": [
                                {"from": "human", "value": f"<video>\n{user_text}"},
                                {"from": "gpt", "value": asst_text},
                            ],
                            "question_type": "ph_description" if is_ph else "yt_description",
                            "source": "sft_ph_desc" if is_ph else "sft_yt_desc",
                        }
                    )

    for fp in full_files:
        proc_id = os.path.basename(os.path.dirname(fp))
        if allowed_yt_procs is not None and proc_id not in allowed_yt_procs:
            continue
        stem = os.path.splitext(os.path.basename(fp))[0]
        with open(fp, "r", encoding="utf-8") as f:
            for li, line in enumerate(f):
                s = line.strip()
                if not s:
                    continue
                d = json.loads(s)
                msgs = d["messages"]
                video_rel = None
                user_texts = []
                for part in msgs[0]["content"]:
                    if part.get("type") == "video":
                        video_rel = part.get("video")
                    elif part.get("type") == "text":
                        user_texts.append(part.get("text", ""))
                if not video_rel:
                    continue
                samples.append(
                    {
                        "id": f"full_{proc_id}_{stem}_{li}",
                        "video": f"{split}/{video_rel}",
                        "conversations": [
                            {"from": "human", "value": f"<video>\n" + "\n".join(user_texts).strip()},
                            {"from": "gpt", "value": str(msgs[1]["content"]).strip()},
                        ],
                        "question_type": "full_video_narration",
                        "source": "sft_full_video",
                    }
                )

    return samples


def _convert_grpo_temporal_to_sft_coldstart(rec: Dict[str, Any]) -> Dict[str, Any]:
    """Convert a held-out GRPO Train temporal sample into an SFT JSON cold-start example."""
    ref = rec.get("reference_reasoning", "")
    ans = rec.get("correct_answer")
    qtype = rec.get("question_type", "boundary_detection")
    obs, reas = make_obs_reasoning_from_prose(ref)
    if qtype == "boundary_detection" and isinstance(ans, dict) and "timestamp" in ans:
        ts = float(ans["timestamp"])
        if f"{ts:.1f}" not in obs:
            obs = f"The inactive interval ends and the target phase begins around {ts:.1f} seconds. {obs}"
    elif qtype == "temporal_localization" and isinstance(ans, dict) and "start" in ans and "end" in ans:
        st, en = float(ans["start"]), float(ans["end"])
        if f"{st:.1f}" not in obs:
            obs = f"The target phase spans roughly from {st:.1f} to {en:.1f} seconds. {obs}"

    return {
        "id": f"cold_temporal_{rec['id']}",
        "video": rec["video"],
        "video_root_tag": "grpo",
        "conversations": [
            {"from": "human", "value": rec["conversations"][0]["value"]},
            {"from": "gpt", "value": _build_json_answer_str(obs, reas, ans)},
        ],
        "question_type": qtype,
        "source": f"coldstart_{qtype}",
    }


def _compute_blind_temporal_baselines(phase_samples: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    """Compute constant-guess and duration-aware blind baselines for boundary & temporal tasks."""
    b_ts: List[float] = []
    b_pairs: List[Tuple[float, float]] = []
    t_iv: List[Tuple[float, float]] = []
    t_triples: List[Tuple[float, float, float]] = []
    for r in phase_samples:
        qt = r.get("question_type")
        ans = r.get("correct_answer")
        dur = r.get("duration_sec")
        if qt == "boundary_detection" and isinstance(ans, dict) and "timestamp" in ans:
            gt_t = float(ans["timestamp"])
            b_ts.append(gt_t)
            if dur is not None and float(dur) > 0.0:
                b_pairs.append((gt_t, float(dur)))
        elif qt == "temporal_localization" and isinstance(ans, dict) and "start" in ans and "end" in ans:
            gs, ge = float(ans["start"]), float(ans["end"])
            t_iv.append((gs, ge))
            if dur is not None and float(dur) > 0.0:
                t_triples.append((gs, ge, float(dur)))

    out: Dict[str, float] = {}
    if b_ts:
        s_ts = sorted(b_ts)
        med = s_ts[len(s_ts) // 2]
        out["boundary_median_ts"] = round(med, 3)
        out["boundary_blind_exp_reward"] = round(
            sum(math.exp(-abs(t - med) / 1.5) for t in b_ts) / len(b_ts), 4
        )
    if b_pairs:
        errs = [abs(0.34 * d - t) for t, d in b_pairs]
        out["boundary_dur_blind_exp_reward"] = round(
            sum(math.exp(-e / 1.5) for e in errs) / len(errs), 4
        )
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
        out["temporal_dur_blind_tiou_at_05"] = round(
            sum(1 for v in d_ious if v >= 0.5) / len(d_ious), 4
        )
    return out


def _attach_durations(
    records: List[Dict[str, Any]],
    meta_cache: Dict[str, Dict[str, Any]],
    tag: str,
) -> int:
    attached = 0
    for r in records:
        rel = r.get("video")
        if not rel:
            continue
        meta = meta_cache.get(f"{tag}::{rel}") or meta_cache.get(rel)
        if meta and meta.get("duration_sec", 0.0) > 0:
            r["duration_sec"] = float(meta["duration_sec"])
            attached += 1
    return attached


def _phase_class_counts(records: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, int]]:
    out: Dict[str, Counter] = defaultdict(Counter)
    for r in records:
        qt = r.get("question_type", "unknown")
        ans = r.get("correct_answer")
        if qt in {"contextual_phase_recognition", "timestamp_to_phase"} and isinstance(ans, dict):
            pid = str(ans.get("phase_id", "UNK"))
            out[qt][pid] += 1
        elif qt in {"boundary_detection", "temporal_localization"}:
            out[qt]["_total"] += 1
    return {qt: dict(sorted(cnt.items())) for qt, cnt in sorted(out.items())}


def _write_json(path: str, data: Any) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def main():
    ap = argparse.ArgumentParser(description="Build cleaned, balanced, leak-free SFT & GRPO datasets + video metadata cache.")
    ap.add_argument("--sft-dir", type=str, default="", help="Path to raw dataset_sft root (optional; omit or pass --grpo-only for GRPO-only mode).")
    ap.add_argument("--grpo-dir", type=str, required=True, help="Path to raw dataset_grpo root.")
    ap.add_argument("--output-dir", type=str, default="data/optimized", help="Output directory.")
    ap.add_argument("--grpo-only", action="store_true", help="Build only grpo_train/val/test.json from --grpo-dir without reading --sft-dir.")
    ap.add_argument("--max-train-samples", type=int, default=0, help="Optional stratified cap on grpo_train.json (0 = full split).")
    ap.add_argument("--max-val-samples", type=int, default=0, help="Optional stratified cap on grpo_val.json (0 = full split).")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--yt-sft-ratio", type=float, default=0.5, help="Fraction of Train YT procedures assigned exclusively to SFT.")
    ap.add_argument("--coldstart-ph-per-phase", type=int, default=20, help="Max PH_* JSON cold-start clips per phase (P01..P13) added to SFT Train.")
    ap.add_argument("--coldstart-temporal-per-task", type=int, default=12, help="Disjoint GRPO Train boundary/temporal items moved to SFT Train for JSON schema cold-start.")
    ap.add_argument("--grpo-p13-add", type=int, default=16, help="Number of P13 Idle clips from PH_* metadata added to GRPO Train.")
    ap.add_argument("--grpo-p11-target", type=int, default=16, help="Target count of P11 clips in GRPO Train (supplemented from PH_* metadata).")
    ap.add_argument("--sft-mcq-json-prob", type=float, default=1.0, help="Probability of formatting SFT MCQs in unified RL JSON schema.")
    ap.add_argument("--supplement-val-missing-phases", action="store_true", default=True, help="Add missing P01/P05/P11/P13 Validation PH_* clips to grpo_val.json.")
    ap.add_argument("--no-supplement-val-missing-phases", dest="supplement_val_missing_phases", action="store_false")
    ap.add_argument("--grpo-expand-ph-clips", action="store_true", default=True, help="Expand GRPO Train with unused disjoint critic-accepted PH_* clips across P01..P13.")
    ap.add_argument("--no-grpo-expand-ph-clips", dest="grpo_expand_ph_clips", action="store_false")
    ap.add_argument("--grpo-ph-per-phase", type=int, default=55, help="Max non-SFT-reserved PH_* clips per phase added to GRPO Train.")
    ap.add_argument("--grpo-mcq-step-keep", type=float, default=0.60, help="Retention fraction for step_identification MCQs in GRPO Train.")
    ap.add_argument("--grpo-mcq-inst-keep", type=float, default=0.35, help="Retention fraction for instrument_identification MCQs in GRPO Train.")
    ap.add_argument("--grpo-mcq-vis-keep", type=float, default=0.35, help="Retention fraction for visual_observation MCQs in GRPO Train.")
    ap.add_argument("--skip-video-probe", action="store_true", help="Skip OpenCV/decord metadata probing.")
    ap.add_argument("--max-workers", type=int, default=8)
    args = ap.parse_args()

    grpo_dir = os.path.abspath(args.grpo_dir)
    out_dir = os.path.abspath(args.output_dir)
    os.makedirs(out_dir, exist_ok=True)

    if not os.path.isdir(grpo_dir):
        sys.exit(f"ERROR: --grpo-dir not found: {grpo_dir}")

    grpo_only = bool(args.grpo_only) or (not args.sft_dir) or (not os.path.isdir(args.sft_dir))
    sft_dir = "" if grpo_only else os.path.abspath(args.sft_dir)
    if grpo_only:
        print("[prepare_opt] GRPO-only mode enabled (no dataset_sft required).")

    rng = random.Random(args.seed)
    stats: Dict[str, Any] = {
        "seed": args.seed,
        "grpo_only": grpo_only,
        "duplicates_dropped": 0,
        "mcq_repaired": 0,
        "mcq_dropped_unrecoverable": 0,
        "sft_mcq_repaired": 0,
        "sft_mcq_dropped": 0,
        "grpo_mcq_letters_before": Counter(),
        "grpo_mcq_letters_after": Counter(),
        "sft_mcq_letters_before": Counter(),
        "sft_mcq_letters_after": Counter(),
    }

    # ── 1. Strictly Disjoint Train YouTube Procedure Partition (0% SFT<->GRPO MCQ Leak) ──
    sft_train_procs: List[str] = []
    if not grpo_only:
        sft_train_procs = sorted(
            d for d in os.listdir(os.path.join(sft_dir, "Train"))
            if os.path.isdir(os.path.join(sft_dir, "Train", d)) and not d.startswith("PH_")
        )
    grpo_train_procs = sorted(
        d for d in os.listdir(os.path.join(grpo_dir, "Train"))
        if os.path.isdir(os.path.join(grpo_dir, "Train", d)) and not d.startswith("PH_")
    )
    all_yt_train_procs = sorted(set(sft_train_procs) | set(grpo_train_procs))
    shuffled_yt = list(all_yt_train_procs)
    rng.shuffle(shuffled_yt)
    if len(shuffled_yt) >= 2:
        n_sft_yt = max(1, min(len(shuffled_yt) - 1, int(round(len(shuffled_yt) * args.yt_sft_ratio))))
        sft_yt_procs = set(shuffled_yt[:n_sft_yt])
        grpo_yt_procs = set(shuffled_yt[n_sft_yt:])
    else:
        sft_yt_procs = set()
        grpo_yt_procs = set(shuffled_yt)
    assert sft_yt_procs.isdisjoint(grpo_yt_procs)

    print(
        f"[prepare_opt] Train YT procedure partition: {len(sft_yt_procs)} SFT-only | "
        f"{len(grpo_yt_procs)} GRPO-only (0 overlap)"
    )

    # ── 2. Build Cleaned SFT Train & Val (skipped in GRPO-only mode) ─────────
    sft_train: List[Dict[str, Any]] = []
    sft_val: List[Dict[str, Any]] = []
    if not grpo_only:
        sft_alloc_tr = BalancedLetterAllocator(rng)
        sft_alloc_va = BalancedLetterAllocator(rng)
        sft_train = _collect_sft_split(
            sft_dir, "Train", rng, sft_alloc_tr,
            allowed_yt_procs=sft_yt_procs,
            convert_mcq_to_json_prob=args.sft_mcq_json_prob,
            stats=stats,
        )
        sft_val = _collect_sft_split(
            sft_dir, "Validation", rng, sft_alloc_va,
            allowed_yt_procs=None,
            convert_mcq_to_json_prob=args.sft_mcq_json_prob,
            stats=stats,
        )

    # ── 3. Build Cleaned GRPO Train, Val, Test ───────────────────────────────
    grpo_alloc_tr = BalancedLetterAllocator(rng)
    grpo_alloc_va = BalancedLetterAllocator(rng)
    grpo_alloc_te = BalancedLetterAllocator(rng)

    grpo_tr_mcq, grpo_tr_ph = _collect_grpo_split(
        grpo_dir, "Train", rng, grpo_alloc_tr, allowed_yt_procs=grpo_yt_procs, stats=stats
    )
    grpo_va_mcq, grpo_va_ph = _collect_grpo_split(
        grpo_dir, "Validation", rng, grpo_alloc_va, allowed_yt_procs=None, stats=stats
    )
    grpo_te_mcq, grpo_te_ph = _collect_grpo_split(
        grpo_dir, "Test", rng, grpo_alloc_te, allowed_yt_procs=None, stats=stats
    )

    # ── 4. Move small disjoint boundary/temporal slice from GRPO Train -> SFT Cold-Start ──
    coldstart_temporal_ids = set()
    coldstart_temporal_sft: List[Dict[str, Any]] = []
    for ttype in ("boundary_detection", "temporal_localization"):
        cands = [r for r in grpo_tr_ph if r["question_type"] == ttype]
        rng.shuffle(cands)
        take = min(args.coldstart_temporal_per_task, max(0, len(cands) // 5))
        for rec in cands[:take]:
            coldstart_temporal_ids.add(rec["id"])
            if not grpo_only:
                coldstart_temporal_sft.append(_convert_grpo_temporal_to_sft_coldstart(rec))
    grpo_tr_ph = [r for r in grpo_tr_ph if r["id"] not in coldstart_temporal_ids]
    if not grpo_only:
        sft_train.extend(coldstart_temporal_sft)

    # ── 5. Add Balanced P01..P13 PH_* JSON Cold-Start to SFT Train (incl. P13 & P11) ──
    meta_root = grpo_dir if grpo_only else sft_dir
    ph_meta_train = load_ph_clip_metadata(meta_root, "Train")
    by_phase_tr: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for m in ph_meta_train:
        by_phase_tr[m["phase_id"].strip().upper()].append(m)

    coldstart_ph_sft: List[Dict[str, Any]] = []
    grpo_ph_meta_reserved: set = set()
    for pid in sorted(PHASE_ID_TO_NAME):
        items = list(by_phase_tr.get(pid, []))
        rng.shuffle(items)
        # Reserve disjoint clips for GRPO P13/P11 supplementation where possible
        n_sft_take = min(args.coldstart_ph_per_phase, len(items))
        if pid == "P11" and len(items) > 8:
            n_sft_take = min(n_sft_take, len(items) // 2)
        if pid == "P13" and len(items) > args.grpo_p13_add:
            n_sft_take = min(n_sft_take, len(items) - args.grpo_p13_add)
        for idx, meta in enumerate(items[:n_sft_take]):
            if not grpo_only:
                tt = "timestamp_to_phase" if (idx % 2 == 1 and float(meta.get("duration_sec") or 0) >= 4.0) else "contextual_phase_recognition"
                coldstart_ph_sft.append(
                    build_ph_json_coldstart_sample(meta, tt, rng, sample_id_prefix="cold_ph", for_grpo=False)
                )
            grpo_ph_meta_reserved.add(meta["_rel_path"])

    if not grpo_only:
        sft_train.extend(coldstart_ph_sft)

    # ── 6. Supplement GRPO Train P13 (Idle) & Rare P11 from Disjoint PH_* Metadata ──
    grpo_ph_added: List[Dict[str, Any]] = []
    p13_pool = [
        m for m in by_phase_tr.get("P13", [])
        if m["_rel_path"] not in grpo_ph_meta_reserved
        and os.path.exists(os.path.join(grpo_dir, m["_rel_path"]))
    ]
    rng.shuffle(p13_pool)
    for m in p13_pool[: args.grpo_p13_add]:
        grpo_ph_added.append(
            build_ph_json_coldstart_sample(m, "contextual_phase_recognition", rng, sample_id_prefix="grpo_sup_ph", for_grpo=True)
        )

    existing_p11 = sum(
        1 for r in grpo_tr_ph
        if r["question_type"] in {"contextual_phase_recognition", "timestamp_to_phase"}
        and isinstance(r.get("correct_answer"), dict)
        and r["correct_answer"].get("phase_id") == "P11"
    )
    need_p11 = max(0, args.grpo_p11_target - existing_p11)
    if need_p11 > 0:
        p11_pool = [
            m for m in by_phase_tr.get("P11", [])
            if m["_rel_path"] not in grpo_ph_meta_reserved
            and os.path.exists(os.path.join(grpo_dir, m["_rel_path"]))
        ]
        if not p11_pool:
            p11_pool = [
                m for m in by_phase_tr.get("P11", [])
                if os.path.exists(os.path.join(grpo_dir, m["_rel_path"]))
            ]
        rng.shuffle(p11_pool)
        for idx, m in enumerate(p11_pool[:need_p11]):
            tt = "contextual_phase_recognition" if idx % 2 == 0 else "timestamp_to_phase"
            grpo_ph_added.append(
                build_ph_json_coldstart_sample(m, tt, rng, sample_id_prefix="grpo_sup_ph", for_grpo=True)
            )
    grpo_tr_ph.extend(grpo_ph_added)

    # ── 7. Supplement Missing Validation Phase Classes (Keep Test Untouched!) ──
    val_sup_added: List[Dict[str, Any]] = []
    if args.supplement_val_missing_phases:
        present_va_ctx = {
            r["correct_answer"]["phase_id"]
            for r in grpo_va_ph
            if r["question_type"] == "contextual_phase_recognition"
            and isinstance(r.get("correct_answer"), dict)
            and "phase_id" in r["correct_answer"]
        }
        missing_va_ctx = [pid for pid in sorted(PHASE_ID_TO_NAME) if pid not in present_va_ctx]
        if missing_va_ctx:
            ph_meta_val = load_ph_clip_metadata(meta_root, "Validation")
            by_phase_va: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
            for m in ph_meta_val:
                by_phase_va[m["phase_id"].strip().upper()].append(m)
            for pid in missing_va_ctx:
                cands = [
                    m for m in by_phase_va.get(pid, [])
                    if os.path.exists(os.path.join(grpo_dir, m["_rel_path"]))
                ]
                rng.shuffle(cands)
                for m in cands[:4]:
                    rec = build_ph_json_coldstart_sample(
                        m, "contextual_phase_recognition", rng,
                        sample_id_prefix="val_sup_ph", for_grpo=True
                    )
                    rec["source"] = "val_ph_supplement"
                    val_sup_added.append(rec)
        grpo_va_ph.extend(val_sup_added)

    # ── 7b. Rebalance GRPO Train with separate RNG (keeps SFT/Val/Test byte-for-byte identical!) ──
    rebal_rng = random.Random(args.seed + 1009)
    grpo_ph_expanded: List[Dict[str, Any]] = []
    if args.grpo_expand_ph_clips and args.grpo_ph_per_phase > 0:
        already_used_grpo_ph = set(grpo_ph_meta_reserved) | {
            r["video"] for r in grpo_tr_ph if r.get("video")
        }
        for pid in sorted(PHASE_ID_TO_NAME):
            cands = [
                m for m in by_phase_tr.get(pid, [])
                if m["_rel_path"] not in already_used_grpo_ph
                and os.path.exists(os.path.join(grpo_dir, m["_rel_path"]))
            ]
            rebal_rng.shuffle(cands)
            for idx, m in enumerate(cands[: args.grpo_ph_per_phase]):
                tt = (
                    "timestamp_to_phase"
                    if (idx % 2 == 1 and float(m.get("duration_sec") or 0.0) >= 4.0)
                    else "contextual_phase_recognition"
                )
                rec = build_ph_json_coldstart_sample(
                    m, tt, rebal_rng, sample_id_prefix="grpo_exp_ph", for_grpo=True
                )
                grpo_ph_expanded.append(rec)
                already_used_grpo_ph.add(m["_rel_path"])
        grpo_tr_ph.extend(grpo_ph_expanded)

    keep_fracs = {
        "step_identification": max(0.0, min(1.0, float(args.grpo_mcq_step_keep))),
        "instrument_identification": max(0.0, min(1.0, float(args.grpo_mcq_inst_keep))),
        "visual_observation": max(0.0, min(1.0, float(args.grpo_mcq_vis_keep))),
    }
    grpo_tr_mcq_before_ds = len(grpo_tr_mcq)
    if any(v < 1.0 for v in keep_fracs.values()):
        kept_mcq: List[Dict[str, Any]] = []
        by_qt_mcq: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in grpo_tr_mcq:
            by_qt_mcq[str(r.get("question_type", "unknown"))].append(r)
        for qt in sorted(by_qt_mcq):
            pool = list(by_qt_mcq[qt])
            rebal_rng.shuffle(pool)
            frac = keep_fracs.get(qt, 1.0)
            n_keep = int(round(len(pool) * frac))
            kept_mcq.extend(pool[:n_keep])
        grpo_tr_mcq = kept_mcq

    grpo_train = grpo_tr_mcq + grpo_tr_ph
    grpo_val = grpo_va_mcq + grpo_va_ph
    grpo_test = grpo_te_mcq + grpo_te_ph

    rng.shuffle(sft_train)
    rng.shuffle(grpo_train)

    # ── 8. Video File Verification & Metadata Cache (Single Probe Pass) ──────
    missing_sft = 0
    missing_grpo = 0
    valid_sft_train = []
    for r in sft_train:
        base_root = grpo_dir if r.get("video_root_tag") == "grpo" else sft_dir
        if os.path.exists(os.path.join(base_root, r["video"])):
            valid_sft_train.append(r)
        elif os.path.exists(os.path.join(sft_dir, r["video"])):
            valid_sft_train.append(r)
        else:
            missing_sft += 1
    sft_train = valid_sft_train

    valid_sft_val = []
    for r in sft_val:
        base_root = grpo_dir if r.get("video_root_tag") == "grpo" else sft_dir
        if os.path.exists(os.path.join(base_root, r["video"])):
            valid_sft_val.append(r)
        else:
            missing_sft += 1
    sft_val = valid_sft_val

    for name, lst in (("grpo_train", grpo_train), ("grpo_val", grpo_val), ("grpo_test", grpo_test)):
        kept = []
        for r in lst:
            if os.path.exists(os.path.join(grpo_dir, r["video"])):
                kept.append(r)
            else:
                missing_grpo += 1
        if name == "grpo_train":
            grpo_train = kept
        elif name == "grpo_val":
            grpo_val = kept
        else:
            grpo_test = kept

    meta_cache: Dict[str, Dict[str, Any]] = {}
    if not args.skip_video_probe:
        existing_cache: Dict[str, Dict[str, Any]] = {}
        existing_cache_path = os.path.join(out_dir, "video_meta_cache.json")
        if os.path.isfile(existing_cache_path):
            try:
                with open(existing_cache_path, "r", encoding="utf-8") as cf:
                    loaded = json.load(cf)
                if isinstance(loaded, dict):
                    existing_cache = loaded
            except Exception:
                existing_cache = {}
        probe_reqs: List[Tuple[str, str, str]] = []
        for r in sft_train + sft_val:
            if r.get("video_root_tag") == "grpo":
                probe_reqs.append(("grpo", r["video"], os.path.join(grpo_dir, r["video"])))
            else:
                probe_reqs.append(("sft", r["video"], os.path.join(sft_dir, r["video"])))
        for r in grpo_train + grpo_val + grpo_test:
            probe_reqs.append(("grpo", r["video"], os.path.join(grpo_dir, r["video"])))
        meta_cache = build_video_meta_cache(
            probe_reqs, max_workers=args.max_workers, existing_cache=existing_cache
        )
        _attach_durations(grpo_train, meta_cache, "grpo")
        _attach_durations(grpo_val, meta_cache, "grpo")
        _attach_durations(grpo_test, meta_cache, "grpo")

    # ── 9. Verify Zero Overlap Between SFT Train & GRPO Train YT Procedures ──
    sft_tr_yt_used = {
        r["video"].split("/")[1] for r in sft_train if len(r["video"].split("/")) >= 2 and not r["video"].split("/")[1].startswith("PH_")
    }
    grpo_tr_yt_used = {
        r["video"].split("/")[1] for r in grpo_train if len(r["video"].split("/")) >= 2 and not r["video"].split("/")[1].startswith("PH_")
    }
    yt_overlap = sorted(sft_tr_yt_used & grpo_tr_yt_used)

    # Also check exact prompt+video overlap across all SFT Train vs GRPO Train
    sft_keys = {(r["video"], r["conversations"][0]["value"]) for r in sft_train}
    exact_dup_sft_grpo = sum(1 for r in grpo_train if (r["video"], r["conversations"][0]["value"]) in sft_keys)

    def _stratified_cap(items: List[Dict[str, Any]], max_n: int, cap_rng: random.Random) -> List[Dict[str, Any]]:
        if max_n <= 0 or len(items) <= max_n:
            return items
        by_qt: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in items:
            by_qt[str(r.get("question_type", "unknown"))].append(r)
        picked: List[Dict[str, Any]] = []
        # Take at least 1 from each task type first, then allocate proportionally
        qts = sorted(by_qt)
        for qt in qts:
            cap_rng.shuffle(by_qt[qt])
        if max_n >= len(qts):
            for qt in qts:
                picked.append(by_qt[qt][0])
            rem = max_n - len(qts)
            if rem > 0:
                rest = [r for qt in qts for r in by_qt[qt][1:]]
                cap_rng.shuffle(rest)
                picked.extend(rest[:rem])
        else:
            pool = list(items)
            cap_rng.shuffle(pool)
            picked = pool[:max_n]
        cap_rng.shuffle(picked)
        return picked

    cap_rng = random.Random(args.seed + 2027)
    if args.max_train_samples > 0:
        grpo_train = _stratified_cap(grpo_train, args.max_train_samples, cap_rng)
    if args.max_val_samples > 0:
        grpo_val = _stratified_cap(grpo_val, args.max_val_samples, cap_rng)

    # ── 10. Save Outputs & Audit Report ──────────────────────────────────────
    if not grpo_only:
        _write_json(os.path.join(out_dir, "sft_train.json"), sft_train)
        _write_json(os.path.join(out_dir, "sft_val.json"), sft_val)
    _write_json(os.path.join(out_dir, "grpo_train.json"), grpo_train)
    _write_json(os.path.join(out_dir, "grpo_val.json"), grpo_val)
    _write_json(os.path.join(out_dir, "grpo_test.json"), grpo_test)
    _write_json(os.path.join(out_dir, "video_meta_cache.json"), meta_cache)

    report = {
        "args": vars(args),
        "counts": {
            "sft_train": len(sft_train),
            "sft_val": len(sft_val),
            "sft_train_by_source": dict(sorted(Counter(r["source"] for r in sft_train).items())),
            "sft_val_by_source": dict(sorted(Counter(r["source"] for r in sft_val).items())),
            "grpo_train": len(grpo_train),
            "grpo_val": len(grpo_val),
            "grpo_test": len(grpo_test),
            "grpo_train_by_qtype": dict(sorted(Counter(r["question_type"] for r in grpo_train).items())),
            "grpo_val_by_qtype": dict(sorted(Counter(r["question_type"] for r in grpo_val).items())),
            "grpo_test_by_qtype": dict(sorted(Counter(r["question_type"] for r in grpo_test).items())),
            "grpo_val_ph_supplement_added": len(val_sup_added),
            "grpo_train_ph_supplement_added": len(grpo_ph_added),
            "grpo_train_ph_expanded_added": len(grpo_ph_expanded),
            "grpo_train_mcq_before_downsample": grpo_tr_mcq_before_ds,
            "grpo_train_mcq_after_downsample": len(grpo_tr_mcq),
            "coldstart_temporal_moved_to_sft": len(coldstart_temporal_sft),
            "coldstart_ph_json_added_to_sft": len(coldstart_ph_sft),
        },
        "hygiene": {
            "sft_yt_train_procs": len(sft_tr_yt_used),
            "grpo_yt_train_procs": len(grpo_tr_yt_used),
            "sft_grpo_yt_proc_overlap": yt_overlap,
            "exact_prompt_video_dup_sft_grpo": exact_dup_sft_grpo,
            "missing_sft_videos_dropped": missing_sft,
            "missing_grpo_videos_dropped": missing_grpo,
            "duplicates_dropped": stats["duplicates_dropped"],
            "grpo_mcq_repaired": stats["mcq_repaired"],
            "grpo_mcq_dropped_unrecoverable": stats["mcq_dropped_unrecoverable"],
            "sft_mcq_repaired": stats["sft_mcq_repaired"],
            "sft_mcq_dropped": stats["sft_mcq_dropped"],
            "grpo_mcq_letters_before": dict(sorted(stats["grpo_mcq_letters_before"].items())),
            "grpo_mcq_letters_after": dict(sorted(stats["grpo_mcq_letters_after"].items())),
            "sft_mcq_letters_before": dict(sorted(stats["sft_mcq_letters_before"].items())),
            "sft_mcq_letters_after": dict(sorted(stats["sft_mcq_letters_after"].items())),
        },
        "phase_distributions": {
            "grpo_train": _phase_class_counts(grpo_train),
            "grpo_val": _phase_class_counts(grpo_val),
            "grpo_test": _phase_class_counts(grpo_test),
        },
        "blind_temporal_baselines": {
            "train": _compute_blind_temporal_baselines(grpo_train),
            "val": _compute_blind_temporal_baselines(grpo_val),
            "test": _compute_blind_temporal_baselines(grpo_test),
        },
        "video_meta_cache_entries": len(meta_cache),
    }
    report_path = os.path.join(out_dir, "dataset_prep_report.json")
    _write_json(report_path, report)

    print("\n[prepare_opt] === Summary ===")
    print(f"  SFT  Train: {len(sft_train)} (by source: {report['counts']['sft_train_by_source']})")
    print(f"  SFT  Val:   {len(sft_val)}")
    print(f"  GRPO Train: {len(grpo_train)} (by qtype: {report['counts']['grpo_train_by_qtype']})")
    print(f"  GRPO Val:   {len(grpo_val)} (+{len(val_sup_added)} missing-phase supplements)")
    print(f"  GRPO Test:  {len(grpo_test)} (untouched except MCQ repair/shuffle)")
    print(f"  SFT<->GRPO YT proc overlap: {len(yt_overlap)} | exact prompt+video dup: {exact_dup_sft_grpo}")
    print(f"  GRPO MCQ letters before: {report['hygiene']['grpo_mcq_letters_before']}")
    print(f"  GRPO MCQ letters after:  {report['hygiene']['grpo_mcq_letters_after']}")
    print(f"  SFT  MCQ letters after:  {report['hygiene']['sft_mcq_letters_after']}")
    print(f"  Repaired MCQs: GRPO={stats['mcq_repaired']} SFT={stats['sft_mcq_repaired']} | Dups dropped={stats['duplicates_dropped']}")
    print(f"  Blind temporal baselines (Test): {report['blind_temporal_baselines']['test']}")
    print(f"  Saved report -> {report_path}")


if __name__ == "__main__":
    main()
