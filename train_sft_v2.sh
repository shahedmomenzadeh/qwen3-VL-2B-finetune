#!/usr/bin/env bash
# train_sft_v2.sh — Reproducible A100 40 GB native bf16 Cold-Start SFT launcher
#
# Key upgrades over legacy train_sft.sh:
#   - Native bf16 (--bits 16 --bf16 True), zero 4-bit QLoRA dequantization overhead
#   - Supports SFT_MODE=lora (default: r=64, alpha=128 all-linear + unfrozen merger/DeepStack)
#     or SFT_MODE=full (full-parameter fine-tuning)
#   - Qwen3-VL 32x32 pixel alignment (VIDEO_MIN=102400, VIDEO_MAX=262144) & task-adaptive FPS
#   - Auto-runs data/prepare_optimized_datasets.py if data/optimized/sft_train.json is missing
#   - Disconnect-resilient HF Hub checkpoint + log auto-sync & auto-resume
#   - Live train.log capture via tee, bf16 merge, automated grpo_val.json evaluation, Hub upload
#
# Usage:
#   export HF_TOKEN=hf_xxxx
#   export HF_HUB_REPO=your-org/qwen3-vl-2b-cataract-sft-v2
#   export HF_RUNS_REPO=your-org/qwen3-vl-2b-cataract-runs
#   export DATASET_SFT_DIR=/path/to/dataset_sft
#   export DATASET_GRPO_DIR=/path/to/dataset_grpo
#   bash train_sft_v2.sh
#
#   # Full fine-tuning variant:
#   SFT_MODE=full bash train_sft_v2.sh

set -euo pipefail

log()  { echo -e "\033[1;32m[train_sft_v2]\033[0m $1"; }
warn() { echo -e "\033[1;33m[train_sft_v2]\033[0m $1"; }
err()  { echo -e "\033[1;31m[train_sft_v2] ERROR:\033[0m $1" >&2; exit 1; }

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

# ── 1. Environment & Runtime Defaults ────────────────────────────────────────
export HF_HOME="${HF_HOME:-$SCRIPT_DIR/hf_cache}"
export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export PYTHONPATH="src:${SCRIPT_DIR}:${PYTHONPATH:-}"

HF_TOKEN="${HF_TOKEN:-}"
[ -n "$HF_TOKEN" ] && export HF_TOKEN

# Resolve Python interpreter (.venv preferred, fallback to python3)
if [ -n "${VENV_PYTHON:-}" ] && [ -x "$VENV_PYTHON" ]; then
    PYTHON_BIN="$VENV_PYTHON"
elif [ -x "$SCRIPT_DIR/.venv/bin/python" ]; then
    PYTHON_BIN="$SCRIPT_DIR/.venv/bin/python"
else
    PYTHON_BIN="$(command -v python3 || true)"
    [ -n "$PYTHON_BIN" ] || err "No python3 or .venv/bin/python found."
    warn "Using system python3 ($PYTHON_BIN); create .venv via 'uv sync' for locked deps."
fi

# Auto-detect flash_attn; fallback cleanly to SDPA if absent
DISABLE_FLASH_ATTN2="${DISABLE_FLASH_ATTN2:-0}"
if [ "$DISABLE_FLASH_ATTN2" != "1" ]; then
    if ! "$PYTHON_BIN" -c "import flash_attn" 2>/dev/null; then
        warn "flash_attn not importable — falling back to SDPA (DISABLE_FLASH_ATTN2=1)."
        DISABLE_FLASH_ATTN2=1
    fi
fi

# ── 2. User-Configurable Parameters (Zero Hardcoded Personal Paths/Repos) ────
DATASET_SFT_DIR="${DATASET_SFT_DIR:-$SCRIPT_DIR/dataset_sft}"
DATASET_GRPO_DIR="${DATASET_GRPO_DIR:-$SCRIPT_DIR/dataset_grpo}"
OPT_DATA_DIR="${OPT_DATA_DIR:-$SCRIPT_DIR/data/optimized}"

MODEL_ID="${MODEL_ID:-Qwen/Qwen3-VL-2B-Instruct}"
OUTPUT_DIR="${OUTPUT_DIR:-$SCRIPT_DIR/output/sft_v2}"
SFT_STAGE_DIR="${SFT_STAGE_DIR:-$OUTPUT_DIR/checkpoints}"
SFT_MERGED_DIR="${SFT_MERGED_DIR:-$OUTPUT_DIR/sft_merged}"
LOG_DIR="${LOG_DIR:-$OUTPUT_DIR/logs}"

HF_HUB_REPO="${HF_HUB_REPO:-}"
HF_RUNS_REPO="${HF_RUNS_REPO:-$HF_HUB_REPO}"
HF_PRIVATE="${HF_PRIVATE:-0}"
HF_STAGE_NAME="${HF_STAGE_NAME:-sft_v2}"
AUTO_RESUME_HF="${AUTO_RESUME_HF:-1}"
HF_SYNC_EVERY_N_SAVES="${HF_SYNC_EVERY_N_SAVES:-1}"
HF_SYNC_LOGS_INTERVAL_STEPS="${HF_SYNC_LOGS_INTERVAL_STEPS:-20}"
HF_KEEP_REMOTE_CHECKPOINTS="${HF_KEEP_REMOTE_CHECKPOINTS:-3}"

SFT_MODE="${SFT_MODE:-lora}"  # lora | full
case "$SFT_MODE" in
    lora)
        LR="${LR:-1e-4}"
        LORA_RANK="${LORA_RANK:-64}"
        LORA_ALPHA="${LORA_ALPHA:-128}"
        LORA_DROPOUT="${LORA_DROPOUT:-0.05}"
        ;;
    full)
        LR="${LR:-2e-5}"
        LORA_RANK="${LORA_RANK:-64}"
        LORA_ALPHA="${LORA_ALPHA:-128}"
        LORA_DROPOUT="${LORA_DROPOUT:-0.0}"
        ;;
    *)
        err "Invalid SFT_MODE='$SFT_MODE' (expected 'lora' or 'full')."
        ;;
esac

MERGER_LR="${MERGER_LR:-2e-5}"
VISION_LR="${VISION_LR:-5e-6}"
FREEZE_VISION_TOWER="${FREEZE_VISION_TOWER:-False}"
EPOCHS="${EPOCHS:-1}"
BS="${BS:-2}"
GAS="${GAS:-8}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.05}"
WARMUP_RATIO="${WARMUP_RATIO:-0.05}"
LR_SCHEDULER="${LR_SCHEDULER:-cosine}"

# Qwen3-VL 32x32 pixel alignment: 100*1024 = 102400, 256*1024 = 262144
NFRAMES="${NFRAMES:-64}"
FULL_VIDEO_NFRAMES="${FULL_VIDEO_NFRAMES:-128}"
VIDEO_MIN="${VIDEO_MIN:-102400}"
VIDEO_MAX="${VIDEO_MAX:-262144}"
MAX_SEQ_LENGTH="${MAX_SEQ_LENGTH:-32768}"

SAVE_STEPS="${SAVE_STEPS:-100}"
EVAL_STEPS="${EVAL_STEPS:-100}"
SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-3}"
LOGGING_STEPS="${LOGGING_STEPS:-1}"
REPORT_TO="${REPORT_TO:-tensorboard}"
EVAL_NFRAMES="${EVAL_NFRAMES:-50}"
EVAL_MAX_NEW_TOKENS="${EVAL_MAX_NEW_TOKENS:-512}"
SKIP_POST_EVAL="${SKIP_POST_EVAL:-0}"
FORCE_REPREPARE="${FORCE_REPREPARE:-0}"
SEED="${SEED:-42}"

if [ -z "${DATALOADER_WORKERS:-}" ]; then
    _NPROC="$(nproc 2>/dev/null || echo 8)"
    DATALOADER_WORKERS=$((_NPROC > 4 ? 4 : _NPROC))
    [ "$DATALOADER_WORKERS" -lt 2 ] && DATALOADER_WORKERS=2
fi

# Determine whether HF Hub live sync & auto-resume are active
HF_SYNC_FLAG="False"
AUTO_RESUME_FLAG="False"
HF_PRIVATE_FLAG="False"
[ "$HF_PRIVATE" = "1" ] || [ "$HF_PRIVATE" = "True" ] || [ "$HF_PRIVATE" = "true" ] && HF_PRIVATE_FLAG="True"

if [ -n "$HF_TOKEN" ] && [ -n "$HF_RUNS_REPO" ]; then
    HF_SYNC_FLAG="True"
    if [ "$AUTO_RESUME_HF" = "1" ] || [ "$AUTO_RESUME_HF" = "True" ] || [ "$AUTO_RESUME_HF" = "true" ]; then
        AUTO_RESUME_FLAG="True"
    fi
else
    warn "HF_TOKEN or HF_RUNS_REPO not set — HF Hub checkpoint/log auto-sync disabled."
fi

# ── 3. Auto-Prepare Optimized Datasets If Missing ────────────────────────────
SFT_TRAIN_JSON="$OPT_DATA_DIR/sft_train.json"
SFT_VAL_JSON="$OPT_DATA_DIR/sft_val.json"
GRPO_VAL_JSON="$OPT_DATA_DIR/grpo_val.json"
VIDEO_META_CACHE="$OPT_DATA_DIR/video_meta_cache.json"

if [ ! -f "$SFT_TRAIN_JSON" ] || [ ! -f "$SFT_VAL_JSON" ] || [ "$FORCE_REPREPARE" = "1" ]; then
    log "Preparing optimized SFT/GRPO datasets into $OPT_DATA_DIR ..."
    [ -d "$DATASET_SFT_DIR" ] || err "DATASET_SFT_DIR not found: $DATASET_SFT_DIR"
    [ -d "$DATASET_GRPO_DIR" ] || err "DATASET_GRPO_DIR not found: $DATASET_GRPO_DIR"
    "$PYTHON_BIN" data/prepare_optimized_datasets.py \
        --sft-dir "$DATASET_SFT_DIR" \
        --grpo-dir "$DATASET_GRPO_DIR" \
        --output-dir "$OPT_DATA_DIR" \
        --seed "$SEED"
else
    log "Using existing optimized datasets in $OPT_DATA_DIR (set FORCE_REPREPARE=1 to rebuild)."
fi

mkdir -p "$SFT_STAGE_DIR" "$LOG_DIR"

log "=== SFT v2 Configuration (A100 40 GB Native bf16) ==="
log "  MODEL_ID=$MODEL_ID  SFT_MODE=$SFT_MODE  BITS=16 (bf16)"
log "  LR=$LR  MERGER_LR=$MERGER_LR  VISION_LR=$VISION_LR  FREEZE_VISION=$FREEZE_VISION_TOWER"
log "  EPOCHS=$EPOCHS  BS=$BS  GAS=$GAS (eff_bs=$((BS * GAS)))"
log "  NFRAMES=$NFRAMES  FULL_VIDEO_NFRAMES=$FULL_VIDEO_NFRAMES  VIDEO_MIN=$VIDEO_MIN  VIDEO_MAX=$VIDEO_MAX"
log "  SAVE_STEPS=$SAVE_STEPS  EVAL_STEPS=$EVAL_STEPS"
log "  OUTPUT_DIR=$OUTPUT_DIR  LOG_DIR=$LOG_DIR"
log "  HF_SYNC=$HF_SYNC_FLAG  AUTO_RESUME=$AUTO_RESUME_FLAG  RUNS_REPO=${HF_RUNS_REPO:-unset}  MODEL_REPO=${HF_HUB_REPO:-unset}"

# ── 4. Build Training Command & Launch ───────────────────────────────────────
MODE_ARGS=()
if [ "$SFT_MODE" = "lora" ]; then
    MODE_ARGS+=(
        --lora_enable True
        --vision_lora False
        --use_dora False
        --lora_rank "$LORA_RANK"
        --lora_alpha "$LORA_ALPHA"
        --lora_dropout "$LORA_DROPOUT"
        --num_lora_modules -1
        --lora_namespan_exclude "['lm_head', 'embed_tokens', 'merger', 'pos_embed']"
        --freeze_llm True
        --freeze_merger False
        --freeze_vision_tower "$FREEZE_VISION_TOWER"
    )
else
    MODE_ARGS+=(
        --lora_enable False
        --vision_lora False
        --freeze_llm False
        --freeze_merger False
        --freeze_vision_tower "$FREEZE_VISION_TOWER"
    )
fi

FLASH_FLAG="False"
[ "$DISABLE_FLASH_ATTN2" = "1" ] && FLASH_FLAG="True"

{
    echo "timestamp_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "stage=$HF_STAGE_NAME"
    echo "model_id=$MODEL_ID"
    echo "sft_mode=$SFT_MODE"
    echo "bits=16 bf16=True"
    echo "lora_rank=$LORA_RANK lora_alpha=$LORA_ALPHA lora_dropout=$LORA_DROPOUT"
    echo "lr=$LR merger_lr=$MERGER_LR vision_lr=$VISION_LR freeze_vision=$FREEZE_VISION_TOWER"
    echo "epochs=$EPOCHS bs=$BS gas=$GAS"
    echo "nframes=$NFRAMES full_video_nframes=$FULL_VIDEO_NFRAMES video_min=$VIDEO_MIN video_max=$VIDEO_MAX"
    echo "save_steps=$SAVE_STEPS eval_steps=$EVAL_STEPS"
    echo "train_json=$SFT_TRAIN_JSON val_json=$SFT_VAL_JSON"
} > "$LOG_DIR/launch_config.txt"

log "=== Launching SFT v2 Training (logging to $LOG_DIR/train.log) ==="
"$PYTHON_BIN" -u src/train/train_sft.py \
    --model_id "$MODEL_ID" \
    --data_path "$SFT_TRAIN_JSON" \
    --eval_path "$SFT_VAL_JSON" \
    --image_folder "$DATASET_SFT_DIR" \
    --secondary_video_folder "$DATASET_GRPO_DIR" \
    --output_dir "$SFT_STAGE_DIR" \
    --bits 16 \
    --bf16 True \
    --fp16 False \
    --tf32 True \
    --disable_flash_attn2 "$FLASH_FLAG" \
    --use_liger_kernel True \
    "${MODE_ARGS[@]}" \
    --num_train_epochs "$EPOCHS" \
    --per_device_train_batch_size "$BS" \
    --gradient_accumulation_steps "$GAS" \
    --learning_rate "$LR" \
    --merger_lr "$MERGER_LR" \
    --vision_lr "$VISION_LR" \
    --weight_decay "$WEIGHT_DECAY" \
    --warmup_ratio "$WARMUP_RATIO" \
    --lr_scheduler_type "$LR_SCHEDULER" \
    --nframes "$NFRAMES" \
    --full_video_nframes "$FULL_VIDEO_NFRAMES" \
    --video_min_pixels "$VIDEO_MIN" \
    --video_max_pixels "$VIDEO_MAX" \
    --enforce_qwen3_pixel_align True \
    --task_adaptive_fps True \
    --video_meta_cache_path "$VIDEO_META_CACHE" \
    --max_seq_length "$MAX_SEQ_LENGTH" \
    --gradient_checkpointing True \
    --lazy_preprocess True \
    --remove_unused_columns False \
    --dataloader_num_workers "$DATALOADER_WORKERS" \
    --dataloader_prefetch_factor 2 \
    --dataloader_persistent_workers True \
    --logging_steps "$LOGGING_STEPS" \
    --save_strategy steps \
    --save_steps "$SAVE_STEPS" \
    --save_total_limit "$SAVE_TOTAL_LIMIT" \
    --eval_strategy steps \
    --eval_steps "$EVAL_STEPS" \
    --per_device_eval_batch_size 1 \
    --generation_max_new_tokens "$EVAL_MAX_NEW_TOKENS" \
    --prediction_loss_only False \
    --report_to "$REPORT_TO" \
    --hf_sync_enable "$HF_SYNC_FLAG" \
    --hf_hub_repo "$HF_HUB_REPO" \
    --hf_runs_repo "$HF_RUNS_REPO" \
    --hf_hub_private "$HF_PRIVATE_FLAG" \
    --hf_stage_name "$HF_STAGE_NAME" \
    --hf_sync_every_n_saves "$HF_SYNC_EVERY_N_SAVES" \
    --hf_sync_logs_interval_steps "$HF_SYNC_LOGS_INTERVAL_STEPS" \
    --hf_keep_remote_checkpoints "$HF_KEEP_REMOTE_CHECKPOINTS" \
    --auto_resume_from_hub "$AUTO_RESUME_FLAG" \
    --run_log_dir "$LOG_DIR" \
    --seed "$SEED" \
    2>&1 | tee -a "$LOG_DIR/train.log"

log "SFT v2 training finished."

# ── 5. Merge Adapter in Native bf16 ──────────────────────────────────────────
log "=== Merging / Exporting Final bf16 Model -> $SFT_MERGED_DIR ==="
if [ "$SFT_MODE" = "lora" ] && [ -f "$SFT_STAGE_DIR/adapter_config.json" ]; then
    "$PYTHON_BIN" -u src/merge_lora.py \
        --model-path "$SFT_STAGE_DIR" \
        --model-base "$MODEL_ID" \
        --save-model-path "$SFT_MERGED_DIR" \
        --dtype bfloat16 \
        --safe-serialization \
        2>&1 | tee -a "$LOG_DIR/merge.log"
else
    log "Full-FT checkpoint detected (no adapter_config.json); using $SFT_STAGE_DIR directly as merged model."
    SFT_MERGED_DIR="$SFT_STAGE_DIR"
fi

# ── 6. Post-SFT Evaluation on grpo_val.json ──────────────────────────────────
if [ "$SKIP_POST_EVAL" != "1" ] && [ -f "$GRPO_VAL_JSON" ]; then
    log "=== Evaluating SFT v2 Model on $GRPO_VAL_JSON (NFRAMES=$EVAL_NFRAMES) ==="
    EVAL_OUT="$LOG_DIR/eval_val"
    mkdir -p "$EVAL_OUT"
    EVAL_FLASH_ARGS=()
    [ "$DISABLE_FLASH_ATTN2" = "1" ] && EVAL_FLASH_ARGS+=(--disable-flash-attn2)
    "$PYTHON_BIN" -u eval/evaluate_suite.py \
        --model-path "$SFT_MERGED_DIR" \
        --eval-json "$GRPO_VAL_JSON" \
        --video-root "$DATASET_GRPO_DIR" \
        --output-dir "$EVAL_OUT" \
        --nframes "$EVAL_NFRAMES" \
        --max-new-tokens "$EVAL_MAX_NEW_TOKENS" \
        --video-min-pixels "$VIDEO_MIN" \
        --video-max-pixels "$VIDEO_MAX" \
        "${EVAL_FLASH_ARGS[@]}" \
        2>&1 | tee -a "$LOG_DIR/eval_val.log"
else
    log "Skipping post-SFT evaluation (SKIP_POST_EVAL=$SKIP_POST_EVAL or $GRPO_VAL_JSON absent)."
fi

# ── 7. Upload Merged bf16 Model & Logs to HuggingFace Hub ────────────────────
if [ -n "$HF_TOKEN" ] && [ -n "$HF_HUB_REPO" ]; then
    log "=== Uploading Merged bf16 SFT Model & Logs to HF Hub ($HF_HUB_REPO) ==="
    SFT_MERGED_DIR="$SFT_MERGED_DIR" HF_HUB_REPO="$HF_HUB_REPO" HF_RUNS_REPO="$HF_RUNS_REPO" \
    HF_STAGE_NAME="$HF_STAGE_NAME" LOG_DIR="$LOG_DIR" SFT_STAGE_DIR="$SFT_STAGE_DIR" HF_PRIVATE_FLAG="$HF_PRIVATE_FLAG" \
    "$PYTHON_BIN" -u -c "
import os
from src.hf_sync import upload_merged_model, sync_logs_to_hub
private = os.environ.get('HF_PRIVATE_FLAG', 'False') == 'True'
token = os.environ.get('HF_TOKEN')
upload_merged_model(
    merged_dir=os.environ['SFT_MERGED_DIR'],
    model_repo=os.environ['HF_HUB_REPO'],
    log_dir=os.environ['LOG_DIR'],
    token=token,
    private=private,
)
runs_repo = os.environ.get('HF_RUNS_REPO')
if runs_repo:
    sync_logs_to_hub(
        runs_repo=runs_repo,
        stage_name=os.environ['HF_STAGE_NAME'],
        run_log_dir=os.environ['LOG_DIR'],
        tb_dir=os.path.join(os.environ['SFT_STAGE_DIR'], 'runs'),
        token=token,
        private=private,
    )
" 2>&1 | tee -a "$LOG_DIR/hub_upload.log"
    log "HF Hub upload complete: https://huggingface.co/$HF_HUB_REPO"
else
    log "Skipping final HF Hub upload (set HF_TOKEN and HF_HUB_REPO to enable)."
fi

log "=========================================="
log "SFT v2 Complete!"
log "  Merged bf16 model: $SFT_MERGED_DIR"
log "  Logs & evals:      $LOG_DIR"
log "=========================================="
