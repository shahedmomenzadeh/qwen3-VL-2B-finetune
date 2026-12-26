#!/usr/bin/env bash
# lite_rlvr_v2_test.sh — Lightweight offline RTX 4060 (8 GB) smoke test for RLVR v2.1
#
# Uses the local base model snapshot in ./hf_cache and exactly 1 sample per GRPO task type
# (7 training prompts total across all 7 question types) from data/tiny_test/.
# Exercises:
#   - Native bf16 LoRA r=8 + SAPO + Dr. GRPO + exact KL anchor (BETA=0.015)
#   - One-sided PAPO margin hinge (PAPO_WEIGHT=0.01, PAPO_LOSS_MODE=margin)
#   - Strict exact phase reward (PHASE_DAG_PARTIAL_CREDIT=0.0) + CJK penalty
#   - GRESO (min_obs_before_skip=1 across 2 epochs), SSR + LUFFY rescue, NoisyRollout, T-GRPO
#   - Mid-training eval, checkpoint save, difficulty_cache.json persistence, and bf16 merge
#   - Auto-skips flash_attn (falls back cleanly to SDPA) when absent
#
# Usage:
#   bash lite_rlvr_v2_test.sh
#   PAPO_WEIGHT=0.0 bash lite_rlvr_v2_test.sh   # disable PAPO

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

log()  { echo -e "\033[1;34m[lite_rlvr_v2_test]\033[0m $1"; }
err()  { echo -e "\033[1;31m[lite_rlvr_v2_test] ERROR:\033[0m $1" >&2; exit 1; }

if [ -x "$SCRIPT_DIR/.venv/bin/python" ]; then
    PYTHON_BIN="$SCRIPT_DIR/.venv/bin/python"
else
    PYTHON_BIN="$(command -v python3 || true)"
    [ -n "$PYTHON_BIN" ] || err "No python interpreter found."
fi

# ── 1. Resolve Local Base Model Snapshot from hf_cache ───────────────────────
SNAP_ROOT="$SCRIPT_DIR/hf_cache/hub/models--Qwen--Qwen3-VL-2B-Instruct/snapshots"
MODEL_ID="${MODEL_ID:-}"
if [ -z "$MODEL_ID" ]; then
    if [ -d "$SNAP_ROOT" ]; then
        FIRST_SNAP="$(find "$SNAP_ROOT" -mindepth 1 -maxdepth 1 -type d | sort | head -n1 || true)"
        if [ -n "$FIRST_SNAP" ] && [ -f "$FIRST_SNAP/config.json" ]; then
            MODEL_ID="$FIRST_SNAP"
            export HF_HUB_OFFLINE=1
            export TRANSFORMERS_OFFLINE=1
            log "Using local hf_cache base model (offline): $MODEL_ID"
        fi
    fi
fi
[ -n "$MODEL_ID" ] || err "Local base model not found under $SNAP_ROOT. Pass MODEL_ID=/path/to/model."

# ── 2. Auto-Detect flash_attn (skip cleanly when not installed) ──────────────
DISABLE_FLASH_ATTN2=0
if ! "$PYTHON_BIN" -c "import flash_attn" 2>/dev/null; then
    log "flash_attn not installed — skipping (using SDPA fallback)."
    DISABLE_FLASH_ATTN2=1
else
    log "flash_attn detected."
fi

# ── 3. Build 7-Sample Subset (Exactly 1 Sample per GRPO Task Type) ───────────
OUT_DIR="${OUT_DIR:-$SCRIPT_DIR/output/smoke_rlvr_v2_1}"
SUB_DATA_DIR="$OUT_DIR/data"
rm -rf "$OUT_DIR"
mkdir -p "$SUB_DATA_DIR"

[ -f "$SCRIPT_DIR/data/tiny_test/grpo_train.json" ] || err "Missing data/tiny_test/grpo_train.json"
[ -f "$SCRIPT_DIR/data/tiny_test/grpo_val.json" ]   || err "Missing data/tiny_test/grpo_val.json"

"$PYTHON_BIN" -c "
import json, shutil
from pathlib import Path

src_dir = Path('data/tiny_test')
dst_dir = Path('$SUB_DATA_DIR')

wanted = [
    'step_identification',
    'visual_observation',
    'instrument_identification',
    'boundary_detection',
    'temporal_localization',
    'timestamp_to_phase',
    'contextual_phase_recognition',
]
rows = json.loads((src_dir / 'grpo_train.json').read_text(encoding='utf-8'))
picked = []
seen = set()
for qt in wanted:
    match = next((r for r in rows if r.get('question_type') == qt), None)
    if match is None:
        raise SystemExit(f'Missing question_type={qt} in data/tiny_test/grpo_train.json')
    picked.append(match)
    seen.add(qt)

(dst_dir / 'grpo_train.json').write_text(json.dumps(picked, indent=2, ensure_ascii=False), encoding='utf-8')
shutil.copy2(src_dir / 'grpo_val.json', dst_dir / 'grpo_val.json')
if (src_dir / 'video_meta_cache.json').is_file():
    shutil.copy2(src_dir / 'video_meta_cache.json', dst_dir / 'video_meta_cache.json')
print(f'[lite_rlvr_v2_test] Built 7-sample train subset ({len(picked)} tasks): {sorted(seen)}')
"

# ── 4. Run End-to-End RLVR v2.1 Smoke Training (2 Epochs, 8 GB Safe) ─────────
log "Launching RLVR v2.1 smoke test -> $OUT_DIR"
START_TS="$(date +%s)"

HF_TOKEN="" \
HF_HUB_REPO="" \
HF_RUNS_REPO="" \
AUTO_RESUME_HF=0 \
FORCE_REPREPARE=0 \
MODEL_ID="$MODEL_ID" \
OPT_DATA_DIR="$SUB_DATA_DIR" \
DATASET_GRPO_DIR="$SCRIPT_DIR/data/tiny_test/dataset_grpo" \
DATASET_SFT_DIR="$SCRIPT_DIR/data/tiny_test/dataset_sft" \
OUTPUT_DIR="$OUT_DIR" \
DISABLE_FLASH_ATTN2="$DISABLE_FLASH_ATTN2" \
GRPO_MODE=lora \
LORA_RANK=8 LORA_ALPHA=16 LORA_DROPOUT=0.0 \
RL_LOSS_TYPE=sapo \
ADVANTAGE_SCALE=none \
LR=2e-5 \
BETA=0.015 \
PAPO_WEIGHT="${PAPO_WEIGHT:-0.01}" \
PAPO_LOSS_MODE=margin \
PHASE_DAG_PARTIAL_CREDIT=0.0 \
ENABLE_GRESO=True \
GRESO_MIN_OBS_BEFORE_SKIP=1 \
ENABLE_LUFFY=True \
ENABLE_SSR=True \
T_GRPO_BONUS=0.25 \
NOISY_ROLLOUT_PROB=0.35 \
NUM_GENERATIONS=2 \
MAX_COMP=64 \
BS=1 GAS=2 GRPO_MICRO_PROMPTS=1 \
EPOCHS=2 \
NFRAMES=8 MIN_PHASE_NFRAMES=8 \
VIDEO_MIN=32768 VIDEO_MAX=65536 \
SAVE_STEPS=4 EVAL_STEPS=4 EVAL_MAX_SAMPLES=4 \
DATALOADER_WORKERS=0 \
REPORT_TO=none \
SKIP_POST_EVAL=1 \
bash "$SCRIPT_DIR/train_grpo_v2.sh"

END_TS="$(date +%s)"
log "Smoke test completed in $((END_TS - START_TS))s -> $OUT_DIR"
