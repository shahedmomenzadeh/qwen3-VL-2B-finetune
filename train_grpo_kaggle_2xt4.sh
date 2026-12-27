#!/usr/bin/env bash
# train_grpo_kaggle_2xt4.sh — Kaggle 2x Tesla T4 (16 GB x 2) RLVR v2.1 Launcher
#
# Key adaptations for Tesla T4 (Turing sm_75, NO bf16, 16 GB VRAM/GPU):
#   - Pure python3 / torchrun (NO uv, NO venv required)
#   - 4-bit NF4 QLoRA + fp16 mixed precision + fp32 master LoRA weights + paged_adamw_8bit
#   - Multi-GPU DDP via torchrun with Kaggle-safe NCCL flags (NCCL_P2P_DISABLE=1, IB_DISABLE=1)
#   - GRPO-only dataset download (streams & deletes zip chunks into /tmp/dataset_grpo on Kaggle)
#   - Compact VRAM-safe video/rollout defaults (G=4, NFRAMES=32, MAX_COMP=256, BS=1 x 2 GPU x GAS=4)
#   - Auto-skips flash-attn & liger-kernel (unsupported on T4)
#   - Full HF Hub checkpoint/DifficultyCache/metrics.jsonl auto-sync & auto-resume across 12 h sessions
#
# Quick feasibility test (~10-15 min on Kaggle 2x T4):
#   MAX_TRAIN_SAMPLES=16 MAX_VAL_SAMPLES=8 SKIP_TEST_DOWNLOAD=1 bash train_grpo_kaggle_2xt4.sh
#
# Full Kaggle 2x T4 run:
#   export HF_TOKEN="hf_..."
#   export HF_HUB_REPO="shahedm2001/qwen3-vl-2b-cataract-rlvr-kaggle-t4"
#   export HF_RUNS_REPO="shahedm2001/qwen3-vl-2b-cataract-rlvr-kaggle-t4-runs"
#   export MODEL_ID="shahedm2001/qwen3-vl-2b-cataract-sft-v2"
#   bash train_grpo_kaggle_2xt4.sh

set -euo pipefail

log()  { echo -e "\033[1;36m[kaggle_2xt4]\033[0m $1"; }
warn() { echo -e "\033[1;33m[kaggle_2xt4]\033[0m $1"; }
err()  { echo -e "\033[1;31m[kaggle_2xt4] ERROR:\033[0m $1" >&2; exit 1; }

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

# ── 1. Environment & Pure-Python Resolution (No uv / No venv required) ───────
if [ -d "/kaggle" ]; then
    DEFAULT_TMP="/tmp"
    DEFAULT_OUT="/kaggle/working/output/grpo_kaggle_2xt4"
else
    DEFAULT_TMP="$SCRIPT_DIR"
    DEFAULT_OUT="$SCRIPT_DIR/output/grpo_kaggle_2xt4"
fi

PYTHON_BIN="${PYTHON_BIN:-$(command -v python3 || command -v python || true)}"
[ -n "$PYTHON_BIN" ] || err "No python3 interpreter found."

TORCHRUN_BIN="${TORCHRUN_BIN:-$(command -v torchrun || true)}"
if [ -z "$TORCHRUN_BIN" ]; then
    TORCHRUN_CMD=("$PYTHON_BIN" -m torch.distributed.run)
else
    TORCHRUN_CMD=("$TORCHRUN_BIN")
fi

# Kaggle T4 NCCL & CUDA memory safety flags
export HF_HOME="${HF_HOME:-$DEFAULT_TMP/hf_cache}"
export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING="${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}"
export DISABLE_HF_KERNELS="${DISABLE_HF_KERNELS:-1}"
export PYTHONPATH="src:${SCRIPT_DIR}:${PYTHONPATH:-}"

HF_TOKEN="${HF_TOKEN:-}"
[ -n "$HF_TOKEN" ] && export HF_TOKEN

# Auto-detect GPU count
if [ -z "${NUM_GPUS:-}" ]; then
    if command -v nvidia-smi &>/dev/null; then
        NUM_GPUS="$(nvidia-smi -L 2>/dev/null | wc -l | tr -d ' ' || echo 1)"
    else
        NUM_GPUS=1
    fi
fi
[ "${NUM_GPUS:-0}" -ge 1 ] || NUM_GPUS=1

# ── 2. Configurable Parameters (T4 16 GB x 2 Safe Defaults) ──────────────────
MODEL_ID="${MODEL_ID:-shahedm2001/qwen3-vl-2b-cataract-sft-v2}"
GRPO_HF_REPO="${GRPO_HF_REPO:-shahedm2001/dataset_grpo}"
DATASET_GRPO_DIR="${DATASET_GRPO_DIR:-$DEFAULT_TMP/dataset_grpo}"
OUTPUT_DIR="${OUTPUT_DIR:-$DEFAULT_OUT}"
OPT_DATA_DIR="${OPT_DATA_DIR:-$OUTPUT_DIR/data_grpo_only}"
GRPO_STAGE_DIR="${GRPO_STAGE_DIR:-$OUTPUT_DIR/checkpoints}"
GRPO_MERGED_DIR="${GRPO_MERGED_DIR:-$OUTPUT_DIR/grpo_merged}"
LOG_DIR="${LOG_DIR:-$OUTPUT_DIR/logs}"

SKIP_DOWNLOAD="${SKIP_DOWNLOAD:-0}"
SKIP_TEST_DOWNLOAD="${SKIP_TEST_DOWNLOAD:-0}"
MAX_TRAIN_ZIPS="${MAX_TRAIN_ZIPS:-0}"
MAX_TRAIN_SAMPLES="${MAX_TRAIN_SAMPLES:-0}"
MAX_VAL_SAMPLES="${MAX_VAL_SAMPLES:-0}"
FORCE_REPREPARE="${FORCE_REPREPARE:-0}"

HF_HUB_REPO="${HF_HUB_REPO:-}"
HF_RUNS_REPO="${HF_RUNS_REPO:-$HF_HUB_REPO}"
HF_PRIVATE="${HF_PRIVATE:-1}"
HF_STAGE_NAME="${HF_STAGE_NAME:-grpo_kaggle_2xt4}"
AUTO_RESUME_HF="${AUTO_RESUME_HF:-1}"
HF_SYNC_EVERY_N_SAVES="${HF_SYNC_EVERY_N_SAVES:-1}"
HF_SYNC_LOGS_INTERVAL_STEPS="${HF_SYNC_LOGS_INTERVAL_STEPS:-15}"
HF_KEEP_REMOTE_CHECKPOINTS="${HF_KEEP_REMOTE_CHECKPOINTS:-2}"

# 4-bit NF4 fp16 QLoRA (Turing T4 does NOT support bf16 or flash-attn)
BITS="${BITS:-4}"
FP16="${FP16:-True}"
BF16="${BF16:-False}"
OPTIM="${OPTIM:-paged_adamw_8bit}"
LORA_RANK="${LORA_RANK:-16}"
LORA_ALPHA="${LORA_ALPHA:-32}"
LORA_DROPOUT="${LORA_DROPOUT:-0.0}"

# Core RLVR v2.1 settings (tuned for 16 GB VRAM/GPU)
RL_LOSS_TYPE="${RL_LOSS_TYPE:-sapo}"
ADVANTAGE_SCALE="${ADVANTAGE_SCALE:-none}"
BETA="${BETA:-0.04}"
LR="${LR:-2e-5}"
LR_SCHEDULER="${LR_SCHEDULER:-cosine}"
WARMUP_RATIO="${WARMUP_RATIO:-0.05}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.0}"
NUM_PPO_EPOCHS="${NUM_PPO_EPOCHS:-1}"
NUM_GENERATIONS="${NUM_GENERATIONS:-4}"
BS="${BS:-1}"
GAS="${GAS:-4}"
GRPO_MICRO_PROMPTS="${GRPO_MICRO_PROMPTS:-1}"
MAX_COMP="${MAX_COMP:-256}"
OVERLONG_BUFFER="${OVERLONG_BUFFER:-64}"
OVERLONG_PENALTY_MAX="${OVERLONG_PENALTY_MAX:-0.5}"
TEMPERATURE="${TEMPERATURE:-1.05}"
TOP_P="${TOP_P:-0.95}"
INVALID_FORMAT_PENALTY="${INVALID_FORMAT_PENALTY:--0.2}"
PHASE_DAG_PARTIAL_CREDIT="${PHASE_DAG_PARTIAL_CREDIT:-0.0}"

ENABLE_GRESO="${ENABLE_GRESO:-True}"
GRESO_MIN_OBS_BEFORE_SKIP="${GRESO_MIN_OBS_BEFORE_SKIP:-1}"
GRESO_EASY_REPLAY_PROB="${GRESO_EASY_REPLAY_PROB:-0.10}"
GRESO_EMA_ALPHA="${GRESO_EMA_ALPHA:-0.3}"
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

# Reduced video budget for T4 16 GB VRAM
NFRAMES="${NFRAMES:-32}"
MIN_PHASE_NFRAMES="${MIN_PHASE_NFRAMES:-32}"
VIDEO_MIN="${VIDEO_MIN:-51200}"      # 50 * 32 * 32
VIDEO_MAX="${VIDEO_MAX:-131072}"     # 128 * 32 * 32

EPOCHS="${EPOCHS:-1}"
SAVE_STEPS="${SAVE_STEPS:-15}"
SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-2}"
EVAL_STEPS="${EVAL_STEPS:-50}"
EVAL_MAX_SAMPLES="${EVAL_MAX_SAMPLES:-60}"
LOGGING_STEPS="${LOGGING_STEPS:-1}"
REPORT_TO="${REPORT_TO:-tensorboard}"
DATALOADER_WORKERS="${DATALOADER_WORKERS:-2}"
SKIP_MERGE="${SKIP_MERGE:-0}"
SKIP_POST_EVAL="${SKIP_POST_EVAL:-1}"
SEED="${SEED:-42}"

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
    warn "HF_TOKEN or HF_RUNS_REPO unset — HF Hub checkpoint/log auto-sync disabled."
fi

# ── 3. Download GRPO Dataset ONLY (Disk-Safe Zip Streaming) ──────────────────
if [ "$SKIP_DOWNLOAD" != "1" ]; then
    DL_ARGS=(--repo-id "$GRPO_HF_REPO" --out "$DATASET_GRPO_DIR")
    [ "$SKIP_TEST_DOWNLOAD" = "1" ] && DL_ARGS+=(--skip-test)
    [ "$MAX_TRAIN_ZIPS" -gt 0 ] 2>/dev/null && DL_ARGS+=(--max-train-zips "$MAX_TRAIN_ZIPS")
    log "Ensuring GRPO-only dataset at $DATASET_GRPO_DIR ..."
    "$PYTHON_BIN" -u scripts/download_grpo_kaggle.py "${DL_ARGS[@]}"
fi

# ── 4. Build GRPO-Only Optimized Splits (Zero dataset_sft Dependency) ────────
GRPO_TRAIN_JSON="$OPT_DATA_DIR/grpo_train.json"
GRPO_VAL_JSON="$OPT_DATA_DIR/grpo_val.json"
GRPO_TEST_JSON="$OPT_DATA_DIR/grpo_test.json"
VIDEO_META_CACHE="$OPT_DATA_DIR/video_meta_cache.json"

if [ ! -f "$GRPO_TRAIN_JSON" ] || [ ! -f "$GRPO_VAL_JSON" ] || [ "$FORCE_REPREPARE" = "1" ]; then
    log "Preparing GRPO-only optimized datasets into $OPT_DATA_DIR ..."
    mkdir -p "$OPT_DATA_DIR"
    PREP_ARGS=(
        --grpo-only
        --grpo-dir "$DATASET_GRPO_DIR"
        --output-dir "$OPT_DATA_DIR"
        --seed "$SEED"
    )
    [ "$MAX_TRAIN_SAMPLES" -gt 0 ] 2>/dev/null && PREP_ARGS+=(--max-train-samples "$MAX_TRAIN_SAMPLES")
    [ "$MAX_VAL_SAMPLES" -gt 0 ] 2>/dev/null && PREP_ARGS+=(--max-val-samples "$MAX_VAL_SAMPLES")
    "$PYTHON_BIN" -u data/prepare_optimized_datasets.py "${PREP_ARGS[@]}"
else
    log "Using existing GRPO-only datasets in $OPT_DATA_DIR (FORCE_REPREPARE=1 to rebuild)."
fi

mkdir -p "$GRPO_STAGE_DIR" "$LOG_DIR"

DL_ARGS=(--dataloader_num_workers "$DATALOADER_WORKERS")
if [ "$DATALOADER_WORKERS" -gt 0 ] 2>/dev/null; then
    DL_ARGS+=(--dataloader_prefetch_factor 2 --dataloader_persistent_workers True)
fi

log "=== Kaggle 2x T4 RLVR v2.1 Configuration ==="
log "  PYTHON=$PYTHON_BIN  NUM_GPUS=$NUM_GPUS  BITS=$BITS (NF4)  FP16=$FP16  BF16=$BF16  OPTIM=$OPTIM"
log "  MODEL_ID=$MODEL_ID  LORA=r$LORA_RANK/a$LORA_ALPHA  BS=$BS x ${NUM_GPUS} GPU x GAS=$GAS (eff=$((BS * NUM_GPUS * GAS)))"
log "  LOSS=$RL_LOSS_TYPE  BETA=$BETA  LR=$LR  G=$NUM_GENERATIONS  MAX_COMP=$MAX_COMP"
log "  NFRAMES=$NFRAMES  VIDEO_MIN=$VIDEO_MIN  VIDEO_MAX=$VIDEO_MAX  EPOCHS=$EPOCHS"
log "  PAPO_W=$PAPO_WEIGHT ($PAPO_LOSS_MODE)  PHASE_DAG=$PHASE_DAG_PARTIAL_CREDIT  GRESO_MIN_OBS=$GRESO_MIN_OBS_BEFORE_SKIP  LUFFY_NEG_SCALE=$LUFFY_NEG_ADV_SCALE"
log "  DATA=$OPT_DATA_DIR (max_train=$MAX_TRAIN_SAMPLES, max_val=$MAX_VAL_SAMPLES)"
log "  OUTPUT=$OUTPUT_DIR  HF_SYNC=$HF_SYNC_FLAG  AUTO_RESUME=$AUTO_RESUME_FLAG"

{
    echo "timestamp_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "num_gpus=$NUM_GPUS bits=$BITS fp16=$FP16 bf16=$BF16 optim=$OPTIM"
    echo "model_id=$MODEL_ID lora_r=$LORA_RANK lora_a=$LORA_ALPHA"
    echo "rl_loss_type=$RL_LOSS_TYPE beta=$BETA lr=$LR num_generations=$NUM_GENERATIONS max_comp=$MAX_COMP"
    echo "bs=$BS gas=$GAS micro=$GRPO_MICRO_PROMPTS epochs=$EPOCHS"
    echo "nframes=$NFRAMES video_min=$VIDEO_MIN video_max=$VIDEO_MAX"
    echo "papo_weight=$PAPO_WEIGHT papo_loss_mode=$PAPO_LOSS_MODE phase_dag=$PHASE_DAG_PARTIAL_CREDIT luffy_neg_adv_scale=$LUFFY_NEG_ADV_SCALE"
    echo "max_train_samples=$MAX_TRAIN_SAMPLES max_val_samples=$MAX_VAL_SAMPLES"
} > "$LOG_DIR/launch_config.txt"

# ── 5. Build Launcher (torchrun for 2+ GPUs, python3 for 1 GPU) ──────────────
if [ "$NUM_GPUS" -gt 1 ]; then
    LAUNCH_CMD=("${TORCHRUN_CMD[@]}" --standalone --nproc_per_node="$NUM_GPUS" src/train/train_grpo.py)
    DDP_ARGS=(--ddp_find_unused_parameters False)
else
    LAUNCH_CMD=("$PYTHON_BIN" -u src/train/train_grpo.py)
    DDP_ARGS=()
fi

log "=== Launching RLVR v2.1 Training on $NUM_GPUS GPU(s) ==="
"${LAUNCH_CMD[@]}" \
    --model_id "$MODEL_ID" \
    --data_path "$GRPO_TRAIN_JSON" \
    --eval_path "$GRPO_VAL_JSON" \
    --image_folder "$DATASET_GRPO_DIR" \
    --output_dir "$GRPO_STAGE_DIR" \
    --bits "$BITS" \
    --double_quant True \
    --quant_type nf4 \
    --fp16 "$FP16" \
    --bf16 "$BF16" \
    --tf32 False \
    --optim "$OPTIM" \
    --disable_flash_attn2 True \
    --use_liger_kernel False \
    --lora_enable True \
    --vision_lora False \
    --use_dora False \
    --lora_rank "$LORA_RANK" \
    --lora_alpha "$LORA_ALPHA" \
    --lora_dropout "$LORA_DROPOUT" \
    --num_lora_modules -1 \
    --lora_namespan_exclude "['lm_head', 'embed_tokens', 'pos_embed']" \
    --freeze_vision_tower True \
    --freeze_llm True \
    --freeze_merger True \
    --rl_loss_type "$RL_LOSS_TYPE" \
    --advantage_scale "$ADVANTAGE_SCALE" \
    --num_ppo_epochs "$NUM_PPO_EPOCHS" \
    --beta "$BETA" \
    --num_generations "$NUM_GENERATIONS" \
    --grpo_micro_prompts "$GRPO_MICRO_PROMPTS" \
    --max_completion_length "$MAX_COMP" \
    --mask_truncated_completions True \
    --overlong_buffer_tokens "$OVERLONG_BUFFER" \
    --overlong_penalty_max "$OVERLONG_PENALTY_MAX" \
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
    --use_vllm False \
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
    "${DDP_ARGS[@]}" \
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

log "Kaggle 2x T4 RLVR training finished."

# ── 6. Optional Float16 CPU Merge (T4-Compatible) ────────────────────────────
if [ "$SKIP_MERGE" != "1" ] && [ -f "$GRPO_STAGE_DIR/adapter_config.json" ]; then
    log "=== Merging LoRA Adapter in float16 on CPU -> $GRPO_MERGED_DIR ==="
    "$PYTHON_BIN" -u src/merge_lora.py \
        --model-path "$GRPO_STAGE_DIR" \
        --model-base "$MODEL_ID" \
        --save-model-path "$GRPO_MERGED_DIR" \
        --dtype float16 \
        --device-map cpu \
        --safe-serialization \
        2>&1 | tee -a "$LOG_DIR/merge.log"
fi

# ── 7. Optional Post-Training Eval ───────────────────────────────────────────
if [ "$SKIP_POST_EVAL" != "1" ] && [ -d "$GRPO_MERGED_DIR" ] && [ -f "$GRPO_VAL_JSON" ]; then
    log "=== Evaluating Merged fp16 Model on Val ==="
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
        --dtype float16 \
        --disable-flash-attn2 \
        2>&1 | tee -a "$LOG_DIR/eval_val.log"
fi

# ── 8. Upload Merged Model & Logs to HF Hub ──────────────────────────────────
if [ -n "$HF_TOKEN" ] && [ -n "$HF_HUB_REPO" ] && [ -d "$GRPO_MERGED_DIR" ]; then
    log "=== Uploading Merged fp16 Model & Logs to HF Hub ($HF_HUB_REPO) ==="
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
fi

log "Done! Outputs in: $OUTPUT_DIR"
