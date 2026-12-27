#!/usr/bin/env bash
# train_grpo_v2.sh — Reproducible A100 40 GB native bf16 SOTA RLVR Launcher
#
# Implements the 2025-2026 SOTA surgical video RLVR recipe for Qwen3-VL-2B:
#   - Native bf16 (--bits 16 --bf16 True), frozen ViT to prevent visual drift
#   - SAPO (or DAPO/GSPO/CISPO/GRPO via RL_LOSS_TYPE) + Dr. GRPO (--advantage_scale none)
#   - Layered zero-variance elimination: G=8, GRESO difficulty cache, LUFFY + SSR, NoisyRollout
#   - Visual & temporal anchoring: PAPO masked-video KL + Selective T-GRPO contrast bonus
#   - Exact 50-frame phase video budget (--nframes 50 --min_phase_nframes 50) & 32x32 alignment
#   - Disconnect-resilient HF Hub checkpoint + DifficultyCache + log auto-sync & auto-resume
#   - Final bf16 merge, Val + Test evaluation via eval/evaluate_suite.py, and HF Hub upload
#
# Usage:
#   export HF_TOKEN=hf_xxxx
#   export HF_HUB_REPO=your-org/qwen3-vl-2b-cataract-rlvr-v2
#   export HF_RUNS_REPO=your-org/qwen3-vl-2b-cataract-runs
#   export MODEL_ID=output/sft_v2/sft_merged   # or HF repo ID: your-org/qwen3-vl-2b-cataract-sft-v2
#   export DATASET_GRPO_DIR=/path/to/dataset_grpo
#   bash train_grpo_v2.sh
#
#   # Switch RL loss to DAPO / GSPO / CISPO:
#   RL_LOSS_TYPE=dapo bash train_grpo_v2.sh

set -euo pipefail

log()  { echo -e "\033[1;32m[train_grpo_v2]\033[0m $1"; }
warn() { echo -e "\033[1;33m[train_grpo_v2]\033[0m $1"; }
err()  { echo -e "\033[1;31m[train_grpo_v2] ERROR:\033[0m $1" >&2; exit 1; }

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

if [ -n "${VENV_PYTHON:-}" ] && [ -x "$VENV_PYTHON" ]; then
    PYTHON_BIN="$VENV_PYTHON"
elif [ -x "$SCRIPT_DIR/.venv/bin/python" ]; then
    PYTHON_BIN="$SCRIPT_DIR/.venv/bin/python"
else
    PYTHON_BIN="$(command -v python3 || true)"
    [ -n "$PYTHON_BIN" ] || err "No python3 or .venv/bin/python found."
    warn "Using system python3 ($PYTHON_BIN); create .venv via 'uv sync' for locked deps."
fi

DISABLE_FLASH_ATTN2="${DISABLE_FLASH_ATTN2:-0}"
if [ "$DISABLE_FLASH_ATTN2" != "1" ]; then
    if ! "$PYTHON_BIN" -c "import flash_attn" 2>/dev/null; then
        warn "flash_attn not importable — falling back to SDPA (DISABLE_FLASH_ATTN2=1)."
        DISABLE_FLASH_ATTN2=1
    fi
fi

# ── 2. Model Resolution (Local SFT Merged OR HF Repo ID) ─────────────────────
DEFAULT_SFT_MERGED="$SCRIPT_DIR/output/sft_v2/sft_merged"
if [ -n "${GRPO_BASE:-}" ]; then
    MODEL_ID="$GRPO_BASE"
elif [ -n "${MODEL_ID:-}" ]; then
    MODEL_ID="$MODEL_ID"
elif [ -f "$DEFAULT_SFT_MERGED/config.json" ]; then
    MODEL_ID="$DEFAULT_SFT_MERGED"
    log "Auto-detected SFT v2 merged bf16 model: $MODEL_ID"
else
    MODEL_ID="Qwen/Qwen3-VL-2B-Instruct"
    warn "No local SFT v2 merged model found at $DEFAULT_SFT_MERGED — defaulting to $MODEL_ID."
    warn "Pass MODEL_ID=/path/to/sft_merged or MODEL_ID=org/sft-repo to start from Cold-Start SFT."
fi

# ── 3. User-Configurable Parameters (1:1 with Interface Contract #14) ────────
DATASET_SFT_DIR="${DATASET_SFT_DIR:-$SCRIPT_DIR/dataset_sft}"
DATASET_GRPO_DIR="${DATASET_GRPO_DIR:-$SCRIPT_DIR/dataset_grpo}"
OPT_DATA_DIR="${OPT_DATA_DIR:-$SCRIPT_DIR/data/optimized}"

OUTPUT_DIR="${OUTPUT_DIR:-$SCRIPT_DIR/output/grpo_v2}"
GRPO_STAGE_DIR="${GRPO_STAGE_DIR:-$OUTPUT_DIR/checkpoints}"
GRPO_MERGED_DIR="${GRPO_MERGED_DIR:-$OUTPUT_DIR/grpo_merged}"
LOG_DIR="${LOG_DIR:-$OUTPUT_DIR/logs}"

HF_HUB_REPO="${HF_HUB_REPO:-}"
HF_RUNS_REPO="${HF_RUNS_REPO:-$HF_HUB_REPO}"
HF_PRIVATE="${HF_PRIVATE:-0}"
HF_STAGE_NAME="${HF_STAGE_NAME:-grpo_v2}"
AUTO_RESUME_HF="${AUTO_RESUME_HF:-1}"
HF_SYNC_EVERY_N_SAVES="${HF_SYNC_EVERY_N_SAVES:-1}"
HF_SYNC_LOGS_INTERVAL_STEPS="${HF_SYNC_LOGS_INTERVAL_STEPS:-20}"
HF_KEEP_REMOTE_CHECKPOINTS="${HF_KEEP_REMOTE_CHECKPOINTS:-3}"

# Adapter / Precision
GRPO_MODE="${GRPO_MODE:-lora}"  # lora | full
LORA_RANK="${LORA_RANK:-32}"
LORA_ALPHA="${LORA_ALPHA:-64}"
LORA_DROPOUT="${LORA_DROPOUT:-0.0}"

# Core RLVR Hyperparameters
RL_LOSS_TYPE="${RL_LOSS_TYPE:-sapo}"            # sapo | dapo | gspo | cispo | grpo
SAPO_TAU_POS="${SAPO_TAU_POS:-1.0}"
SAPO_TAU_NEG="${SAPO_TAU_NEG:-1.05}"
EPSILON_LOW="${EPSILON_LOW:-0.2}"
EPSILON_HIGH="${EPSILON_HIGH:-0.28}"
ADVANTAGE_SCALE="${ADVANTAGE_SCALE:-none}"      # none (Dr. GRPO) | batch | group
NUM_PPO_EPOCHS="${NUM_PPO_EPOCHS:-1}"
BETA="${BETA:-0.04}"
NUM_GENERATIONS="${NUM_GENERATIONS:-6}"
GRPO_MICRO_PROMPTS="${GRPO_MICRO_PROMPTS:-1}"
MAX_COMP="${MAX_COMP:-512}"
MASK_TRUNCATED="${MASK_TRUNCATED:-True}"
OVERLONG_BUFFER="${OVERLONG_BUFFER:-100}"
OVERLONG_PENALTY_MAX="${OVERLONG_PENALTY_MAX:-0.5}"
CLIP_COV_RATIO="${CLIP_COV_RATIO:-0.0}"
TEMPERATURE="${TEMPERATURE:-1.05}"
TOP_P="${TOP_P:-0.95}"
INVALID_FORMAT_PENALTY="${INVALID_FORMAT_PENALTY:--0.2}"
PHASE_DAG_PARTIAL_CREDIT="${PHASE_DAG_PARTIAL_CREDIT:-0.0}"
USE_VLLM="${USE_VLLM:-False}"

# Zero-Variance & Visual-Temporal Grounding Knobs
ENABLE_GRESO="${ENABLE_GRESO:-True}"
GRESO_EASY_REPLAY_PROB="${GRESO_EASY_REPLAY_PROB:-0.10}"
GRESO_EMA_ALPHA="${GRESO_EMA_ALPHA:-0.3}"
GRESO_MIN_OBS_BEFORE_SKIP="${GRESO_MIN_OBS_BEFORE_SKIP:-1}"
ENABLE_LUFFY="${ENABLE_LUFFY:-True}"
LUFFY_GAMMA="${LUFFY_GAMMA:-0.1}"
LUFFY_NEG_ADV_SCALE="${LUFFY_NEG_ADV_SCALE:-0.25}"
ENABLE_SSR="${ENABLE_SSR:-True}"
NOISY_ROLLOUT_PROB="${NOISY_ROLLOUT_PROB:-0.35}"
PAPO_WEIGHT="${PAPO_WEIGHT:-0.0}"
PAPO_LOSS_MODE="${PAPO_LOSS_MODE:-margin}"
PAPO_MASK_RATIO="${PAPO_MASK_RATIO:-0.6}"
T_GRPO_BONUS="${T_GRPO_BONUS:-0.25}"
T_GRPO_MU="${T_GRPO_MU:-0.8}"

# Batch / Schedule / Video
EPOCHS="${EPOCHS:-2}"
BS="${BS:-2}"
GAS="${GAS:-4}"
LR="${LR:-2e-5}"
LR_SCHEDULER="${LR_SCHEDULER:-cosine}"
WARMUP_RATIO="${WARMUP_RATIO:-0.05}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.0}"

NFRAMES="${NFRAMES:-50}"
MIN_PHASE_NFRAMES="${MIN_PHASE_NFRAMES:-50}"
VIDEO_MIN="${VIDEO_MIN:-102400}"     # 100 * 32 * 32
VIDEO_MAX="${VIDEO_MAX:-262144}"     # 256 * 32 * 32

EVAL_STEPS="${EVAL_STEPS:-100}"
EVAL_MAX_SAMPLES="${EVAL_MAX_SAMPLES:-120}"
SAVE_STEPS="${SAVE_STEPS:-25}"
SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-3}"
LOGGING_STEPS="${LOGGING_STEPS:-1}"
REPORT_TO="${REPORT_TO:-tensorboard}"
SKIP_POST_EVAL="${SKIP_POST_EVAL:-0}"
FORCE_REPREPARE="${FORCE_REPREPARE:-0}"
SEED="${SEED:-42}"

if [ -z "${DATALOADER_WORKERS:-}" ]; then
    _NPROC="$(nproc 2>/dev/null || echo 8)"
    DATALOADER_WORKERS=$((_NPROC > 4 ? 4 : _NPROC))
    [ "$DATALOADER_WORKERS" -lt 2 ] && DATALOADER_WORKERS=2
fi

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

# ── 4. Auto-Prepare Optimized Datasets If Missing ────────────────────────────
GRPO_TRAIN_JSON="$OPT_DATA_DIR/grpo_train.json"
GRPO_VAL_JSON="$OPT_DATA_DIR/grpo_val.json"
GRPO_TEST_JSON="$OPT_DATA_DIR/grpo_test.json"
VIDEO_META_CACHE="$OPT_DATA_DIR/video_meta_cache.json"

if [ ! -f "$GRPO_TRAIN_JSON" ] || [ ! -f "$GRPO_VAL_JSON" ] || [ "$FORCE_REPREPARE" = "1" ]; then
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

mkdir -p "$GRPO_STAGE_DIR" "$LOG_DIR"

log "=== GRPO v2 (SOTA RLVR) Configuration (A100 40 GB Native bf16) ==="
log "  MODEL_ID=$MODEL_ID  GRPO_MODE=$GRPO_MODE  BITS=16 (bf16)"
log "  LOSS=$RL_LOSS_TYPE  ADV_SCALE=$ADVANTAGE_SCALE  BETA=$BETA  G=$NUM_GENERATIONS  MAX_COMP=$MAX_COMP"
log "  GRESO=$ENABLE_GRESO (min_obs=$GRESO_MIN_OBS_BEFORE_SKIP)  LUFFY=$ENABLE_LUFFY  SSR=$ENABLE_SSR  NOISY=$NOISY_ROLLOUT_PROB"
log "  PAPO_W=$PAPO_WEIGHT (mode=$PAPO_LOSS_MODE, mask=$PAPO_MASK_RATIO)  PHASE_DAG=$PHASE_DAG_PARTIAL_CREDIT  T_GRPO=$T_GRPO_BONUS (mu=$T_GRPO_MU)"
log "  NFRAMES=$NFRAMES (min_phase=$MIN_PHASE_NFRAMES)  VIDEO_MIN=$VIDEO_MIN  VIDEO_MAX=$VIDEO_MAX"
log "  LR=$LR ($LR_SCHEDULER, warmup=$WARMUP_RATIO)  BS=$BS  GAS=$GAS  MICRO=$GRPO_MICRO_PROMPTS"
log "  SAVE_STEPS=$SAVE_STEPS  EVAL_STEPS=$EVAL_STEPS (max_samples=$EVAL_MAX_SAMPLES)"
log "  HF_SYNC=$HF_SYNC_FLAG  AUTO_RESUME=$AUTO_RESUME_FLAG  RUNS_REPO=${HF_RUNS_REPO:-unset}  MODEL_REPO=${HF_HUB_REPO:-unset}"

# ── 5. Build Training Command & Launch ───────────────────────────────────────
MODE_ARGS=()
if [ "$GRPO_MODE" = "lora" ]; then
    MODE_ARGS+=(
        --lora_enable True
        --vision_lora False
        --use_dora False
        --lora_rank "$LORA_RANK"
        --lora_alpha "$LORA_ALPHA"
        --lora_dropout "$LORA_DROPOUT"
        --num_lora_modules -1
        --lora_namespan_exclude "['lm_head', 'embed_tokens', 'pos_embed']"
        --freeze_vision_tower True
        --freeze_llm True
        --freeze_merger True
    )
elif [ "$GRPO_MODE" = "full" ]; then
    MODE_ARGS+=(
        --lora_enable False
        --vision_lora False
        --freeze_vision_tower True
        --freeze_llm False
        --freeze_merger False
    )
else
    err "Invalid GRPO_MODE='$GRPO_MODE' (expected 'lora' or 'full')."
fi

FLASH_FLAG="False"
[ "$DISABLE_FLASH_ATTN2" = "1" ] && FLASH_FLAG="True"

{
    echo "timestamp_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "stage=$HF_STAGE_NAME"
    echo "model_id=$MODEL_ID"
    echo "grpo_mode=$GRPO_MODE"
    echo "bits=16 bf16=True"
    echo "rl_loss_type=$RL_LOSS_TYPE advantage_scale=$ADVANTAGE_SCALE beta=$BETA"
    echo "num_generations=$NUM_GENERATIONS max_comp=$MAX_COMP temperature=$TEMPERATURE top_p=$TOP_P"
    echo "greso=$ENABLE_GRESO greso_min_obs_before_skip=$GRESO_MIN_OBS_BEFORE_SKIP luffy=$ENABLE_LUFFY ssr=$ENABLE_SSR noisy=$NOISY_ROLLOUT_PROB"
    echo "papo_weight=$PAPO_WEIGHT papo_loss_mode=$PAPO_LOSS_MODE phase_dag_partial_credit=$PHASE_DAG_PARTIAL_CREDIT t_grpo_bonus=$T_GRPO_BONUS clip_cov_ratio=$CLIP_COV_RATIO"
    echo "nframes=$NFRAMES min_phase_nframes=$MIN_PHASE_NFRAMES video_min=$VIDEO_MIN video_max=$VIDEO_MAX"
    echo "lr=$LR scheduler=$LR_SCHEDULER warmup_ratio=$WARMUP_RATIO bs=$BS gas=$GAS"
    echo "save_steps=$SAVE_STEPS eval_steps=$EVAL_STEPS"
} > "$LOG_DIR/launch_config.txt"

DL_ARGS=(--dataloader_num_workers "$DATALOADER_WORKERS")
if [ "$DATALOADER_WORKERS" -gt 0 ] 2>/dev/null; then
    DL_ARGS+=(--dataloader_prefetch_factor 2 --dataloader_persistent_workers True)
fi

log "=== Launching GRPO v2 RLVR Training (logging to $LOG_DIR/train.log) ==="
"$PYTHON_BIN" -u src/train/train_grpo.py \
    --model_id "$MODEL_ID" \
    --data_path "$GRPO_TRAIN_JSON" \
    --eval_path "$GRPO_VAL_JSON" \
    --image_folder "$DATASET_GRPO_DIR" \
    --output_dir "$GRPO_STAGE_DIR" \
    --bits 16 \
    --bf16 True \
    --fp16 False \
    --tf32 True \
    --disable_flash_attn2 "$FLASH_FLAG" \
    --use_liger_kernel False \
    "${MODE_ARGS[@]}" \
    --rl_loss_type "$RL_LOSS_TYPE" \
    --sapo_tau_pos "$SAPO_TAU_POS" \
    --sapo_tau_neg "$SAPO_TAU_NEG" \
    --epsilon_low "$EPSILON_LOW" \
    --epsilon_high "$EPSILON_HIGH" \
    --advantage_scale "$ADVANTAGE_SCALE" \
    --num_ppo_epochs "$NUM_PPO_EPOCHS" \
    --beta "$BETA" \
    --num_generations "$NUM_GENERATIONS" \
    --grpo_micro_prompts "$GRPO_MICRO_PROMPTS" \
    --max_completion_length "$MAX_COMP" \
    --mask_truncated_completions "$MASK_TRUNCATED" \
    --overlong_buffer_tokens "$OVERLONG_BUFFER" \
    --overlong_penalty_max "$OVERLONG_PENALTY_MAX" \
    --clip_cov_ratio "$CLIP_COV_RATIO" \
    --temperature "$TEMPERATURE" \
    --top_p "$TOP_P" \
    --enable_greso "$ENABLE_GRESO" \
    --greso_easy_replay_prob "$GRESO_EASY_REPLAY_PROB" \
    --greso_ema_alpha "$GRESO_EMA_ALPHA" \
    --greso_min_obs_before_skip "$GRESO_MIN_OBS_BEFORE_SKIP" \
    --enable_luffy "$ENABLE_LUFFY" \
    --luffy_gamma "$LUFFY_GAMMA" \
    --luffy_neg_adv_scale "$LUFFY_NEG_ADV_SCALE" \
    --enable_ssr "$ENABLE_SSR" \
    --noisy_rollout_prob "$NOISY_ROLLOUT_PROB" \
    --papo_weight "$PAPO_WEIGHT" \
    --papo_loss_mode "$PAPO_LOSS_MODE" \
    --papo_mask_ratio "$PAPO_MASK_RATIO" \
    --t_grpo_bonus "$T_GRPO_BONUS" \
    --t_grpo_mu "$T_GRPO_MU" \
    --invalid_format_penalty "$INVALID_FORMAT_PENALTY" \
    --phase_dag_partial_credit "$PHASE_DAG_PARTIAL_CREDIT" \
    --use_vllm "$USE_VLLM" \
    --num_train_epochs "$EPOCHS" \
    --per_device_train_batch_size "$BS" \
    --gradient_accumulation_steps "$GAS" \
    --learning_rate "$LR" \
    --lr_scheduler_type "$LR_SCHEDULER" \
    --warmup_ratio "$WARMUP_RATIO" \
    --weight_decay "$WEIGHT_DECAY" \
    --nframes "$NFRAMES" \
    --min_phase_nframes "$MIN_PHASE_NFRAMES" \
    --video_min_pixels "$VIDEO_MIN" \
    --video_max_pixels "$VIDEO_MAX" \
    --enforce_qwen3_pixel_align True \
    --task_adaptive_fps True \
    --video_meta_cache_path "$VIDEO_META_CACHE" \
    --gradient_checkpointing True \
    --lazy_preprocess True \
    --remove_unused_columns False \
    "${DL_ARGS[@]}" \
    --logging_steps "$LOGGING_STEPS" \
    --eval_strategy steps \
    --eval_steps "$EVAL_STEPS" \
    --eval_max_samples "$EVAL_MAX_SAMPLES" \
    --per_device_eval_batch_size 1 \
    --save_strategy steps \
    --save_steps "$SAVE_STEPS" \
    --save_total_limit "$SAVE_TOTAL_LIMIT" \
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

log "GRPO v2 training finished."

# ── 6. Merge GRPO Adapter in Native bf16 ─────────────────────────────────────
log "=== Merging / Exporting Final bf16 RLVR Model -> $GRPO_MERGED_DIR ==="
if [ "$GRPO_MODE" = "lora" ] && [ -f "$GRPO_STAGE_DIR/adapter_config.json" ]; then
    "$PYTHON_BIN" -u src/merge_lora.py \
        --model-path "$GRPO_STAGE_DIR" \
        --model-base "$MODEL_ID" \
        --save-model-path "$GRPO_MERGED_DIR" \
        --dtype bfloat16 \
        --safe-serialization \
        2>&1 | tee -a "$LOG_DIR/merge.log"
else
    log "Full-FT checkpoint detected (no adapter_config.json); using $GRPO_STAGE_DIR directly as merged model."
    GRPO_MERGED_DIR="$GRPO_STAGE_DIR"
fi

# ── 7. Final Evaluation on grpo_val.json & grpo_test.json ────────────────────
if [ "$SKIP_POST_EVAL" != "1" ]; then
    EVAL_FLASH_ARGS=()
    [ "$DISABLE_FLASH_ATTN2" = "1" ] && EVAL_FLASH_ARGS+=(--disable-flash-attn2)

    if [ -f "$GRPO_VAL_JSON" ]; then
        log "=== Evaluating Final RLVR Model on Validation ($GRPO_VAL_JSON) ==="
        mkdir -p "$LOG_DIR/eval_val"
        "$PYTHON_BIN" -u eval/evaluate_suite.py \
            --model-path "$GRPO_MERGED_DIR" \
            --eval-json "$GRPO_VAL_JSON" \
            --video-root "$DATASET_GRPO_DIR" \
            --output-dir "$LOG_DIR/eval_val" \
            --nframes "$NFRAMES" \
            --max-new-tokens "$MAX_COMP" \
            --video-min-pixels "$VIDEO_MIN" \
            --video-max-pixels "$VIDEO_MAX" \
            "${EVAL_FLASH_ARGS[@]}" \
            2>&1 | tee -a "$LOG_DIR/eval_val.log"
    fi

    if [ -f "$GRPO_TEST_JSON" ]; then
        log "=== Evaluating Final RLVR Model on Held-Out Test ($GRPO_TEST_JSON) ==="
        mkdir -p "$LOG_DIR/eval_test"
        "$PYTHON_BIN" -u eval/evaluate_suite.py \
            --model-path "$GRPO_MERGED_DIR" \
            --eval-json "$GRPO_TEST_JSON" \
            --video-root "$DATASET_GRPO_DIR" \
            --output-dir "$LOG_DIR/eval_test" \
            --nframes "$NFRAMES" \
            --max-new-tokens "$MAX_COMP" \
            --video-min-pixels "$VIDEO_MIN" \
            --video-max-pixels "$VIDEO_MAX" \
            "${EVAL_FLASH_ARGS[@]}" \
            2>&1 | tee -a "$LOG_DIR/eval_test.log"
    fi
else
    log "Skipping post-GRPO evaluation (SKIP_POST_EVAL=1)."
fi

# ── 8. Upload Final Merged bf16 Model & Logs to HuggingFace Hub ──────────────
if [ -n "$HF_TOKEN" ] && [ -n "$HF_HUB_REPO" ]; then
    log "=== Uploading Final bf16 RLVR Model & Logs to HF Hub ($HF_HUB_REPO) ==="
    GRPO_MERGED_DIR="$GRPO_MERGED_DIR" HF_HUB_REPO="$HF_HUB_REPO" HF_RUNS_REPO="$HF_RUNS_REPO" \
    HF_STAGE_NAME="$HF_STAGE_NAME" LOG_DIR="$LOG_DIR" GRPO_STAGE_DIR="$GRPO_STAGE_DIR" HF_PRIVATE_FLAG="$HF_PRIVATE_FLAG" \
    "$PYTHON_BIN" -u -c "
import os
from src.hf_sync import upload_merged_model, sync_logs_to_hub
private = os.environ.get('HF_PRIVATE_FLAG', 'False') == 'True'
token = os.environ.get('HF_TOKEN')
upload_merged_model(
    merged_dir=os.environ['GRPO_MERGED_DIR'],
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
        tb_dir=os.path.join(os.environ['GRPO_STAGE_DIR'], 'runs'),
        token=token,
        private=private,
    )
" 2>&1 | tee -a "$LOG_DIR/hub_upload.log"
    log "HF Hub upload complete: https://huggingface.co/$HF_HUB_REPO"
else
    log "Skipping final HF Hub upload (set HF_TOKEN and HF_HUB_REPO to enable)."
fi

log "=========================================="
log "GRPO v2 (RLVR) Complete!"
log "  Merged bf16 model: $GRPO_MERGED_DIR"
log "  Logs & evals:      $LOG_DIR"
log "=========================================="
