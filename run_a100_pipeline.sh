#!/usr/bin/env bash
# run_a100_pipeline.sh — Top-level A100 40 GB Orchestrator (Prep -> SFT -> RLVR -> Eval)
#
# Usage:
#   STAGE=all  bash run_a100_pipeline.sh
#   STAGE=prep bash run_a100_pipeline.sh
#   STAGE=sft  bash run_a100_pipeline.sh
#   STAGE=grpo bash run_a100_pipeline.sh
#   STAGE=eval bash run_a100_pipeline.sh
#   # Positional shorthand also supported:
#   bash run_a100_pipeline.sh grpo
#
# Key environment variables:
#   HF_TOKEN             — HuggingFace write token (enables auto-sync & auto-resume)
#   HF_HUB_REPO          — Model repo for final RLVR model (or shared repo)
#   HF_SFT_HUB_REPO      — Optional dedicated model repo for SFT v2 merged checkpoint
#   HF_RUNS_REPO         — Dataset repo for resumable checkpoints + logs (defaults to HF_HUB_REPO)
#   HF_PRIVATE           — "1" for private repos (default "0")
#   DATASET_SFT_DIR      — Raw SFT dataset root (default ./dataset_sft)
#   DATASET_GRPO_DIR     — Raw GRPO dataset root (default ./dataset_grpo)
#   REQUIRE_HF_SYNC      — "1" to hard-fail if HF_TOKEN/HF_RUNS_REPO are missing (default "0")
#   RUN_BLIND_AUDIT      — "1" to also run eval/blind_shortcut_audit.py in eval stage (default "0")

set -euo pipefail

log()  { echo -e "\033[1;36m[a100_pipeline]\033[0m $1"; }
warn() { echo -e "\033[1;33m[a100_pipeline]\033[0m $1"; }
err()  { echo -e "\033[1;31m[a100_pipeline] ERROR:\033[0m $1" >&2; exit 1; }

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

STAGE="${1:-${STAGE:-all}}"
case "$STAGE" in
    prep|sft|grpo|eval|all) ;;
    *) err "Invalid STAGE='$STAGE'. Expected one of: prep | sft | grpo | eval | all" ;;
esac

# ── 1. Fast HF Transfers & Safe CUDA/CPU Env ─────────────────────────────────
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_HOME="${HF_HOME:-$SCRIPT_DIR/hf_cache}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export PYTHONPATH="src:${SCRIPT_DIR}:${PYTHONPATH:-}"

DATASET_SFT_DIR="${DATASET_SFT_DIR:-$SCRIPT_DIR/dataset_sft}"
DATASET_GRPO_DIR="${DATASET_GRPO_DIR:-$SCRIPT_DIR/dataset_grpo}"
OPT_DATA_DIR="${OPT_DATA_DIR:-$SCRIPT_DIR/data/optimized}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$SCRIPT_DIR/output}"

HF_TOKEN="${HF_TOKEN:-}"
HF_HUB_REPO="${HF_HUB_REPO:-}"
HF_SFT_HUB_REPO="${HF_SFT_HUB_REPO:-}"
HF_RUNS_REPO="${HF_RUNS_REPO:-$HF_HUB_REPO}"
REQUIRE_HF_SYNC="${REQUIRE_HF_SYNC:-0}"
SEED="${SEED:-42}"

if [ -n "${VENV_PYTHON:-}" ] && [ -x "$VENV_PYTHON" ]; then
    PYTHON_BIN="$VENV_PYTHON"
elif [ -x "$SCRIPT_DIR/.venv/bin/python" ]; then
    PYTHON_BIN="$SCRIPT_DIR/.venv/bin/python"
else
    PYTHON_BIN="$(command -v python3 || true)"
    [ -n "$PYTHON_BIN" ] || err "Neither .venv/bin/python nor python3 found."
fi

# ── 2. Upfront Preflight Validation (GPU VRAM, HF Credentials, Datasets) ─────
log "=== Preflight Checks (STAGE=$STAGE) ==="

if command -v nvidia-smi &>/dev/null; then
    GPU_INFO="$(nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader 2>/dev/null || true)"
    if [ -n "$GPU_INFO" ]; then
        log "Detected GPU(s): $GPU_INFO"
        FIRST_TOTAL_MIB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n1 | tr -d ' ' || echo 0)"
        if [ "${FIRST_TOTAL_MIB:-0}" -lt 36000 ] && [ "$STAGE" != "prep" ]; then
            warn "GPU VRAM is ${FIRST_TOTAL_MIB} MiB (< 36 GB). Default A100 40 GB settings (bf16, G=8, NFRAMES=50) may need BS=1 or NUM_GENERATIONS=4."
        fi
    else
        warn "nvidia-smi returned no GPU info."
    fi
else
    if [ "$STAGE" != "prep" ]; then
        warn "nvidia-smi not found — ensure CUDA GPU is available before running $STAGE."
    fi
fi

if [ -z "$HF_TOKEN" ] || [ -z "$HF_RUNS_REPO" ]; then
    if [ "$REQUIRE_HF_SYNC" = "1" ]; then
        err "REQUIRE_HF_SYNC=1 but HF_TOKEN or HF_RUNS_REPO is unset."
    fi
    warn "HF Hub auto-sync/resume is INACTIVE (HF_TOKEN=${HF_TOKEN:+set}${HF_TOKEN:-unset}, HF_HUB_REPO=${HF_HUB_REPO:-unset}, HF_RUNS_REPO=${HF_RUNS_REPO:-unset})."
    warn "For disconnect-safe A100 sessions, export HF_TOKEN, HF_HUB_REPO, and HF_RUNS_REPO."
else
    log "HF Hub sync verified: runs_repo=$HF_RUNS_REPO  model_repo=${HF_HUB_REPO:-unset}  hf_transfer=1"
fi

# ── 3. Stage Execution ───────────────────────────────────────────────────────
run_prep() {
    log "=== Stage: PREP (data/prepare_optimized_datasets.py) ==="
    [ -d "$DATASET_SFT_DIR" ] || err "DATASET_SFT_DIR missing: $DATASET_SFT_DIR"
    [ -d "$DATASET_GRPO_DIR" ] || err "DATASET_GRPO_DIR missing: $DATASET_GRPO_DIR"
    "$PYTHON_BIN" -u data/prepare_optimized_datasets.py \
        --sft-dir "$DATASET_SFT_DIR" \
        --grpo-dir "$DATASET_GRPO_DIR" \
        --output-dir "$OPT_DATA_DIR" \
        --seed "$SEED"
    log "PREP complete -> $OPT_DATA_DIR"
}

run_sft() {
    log "=== Stage: SFT v2 (Native bf16 Cold-Start SFT) ==="
    DATASET_SFT_DIR="$DATASET_SFT_DIR" \
    DATASET_GRPO_DIR="$DATASET_GRPO_DIR" \
    OPT_DATA_DIR="$OPT_DATA_DIR" \
    OUTPUT_DIR="${SFT_OUTPUT_DIR:-$OUTPUT_ROOT/sft_v2}" \
    HF_HUB_REPO="${HF_SFT_HUB_REPO:-$HF_HUB_REPO}" \
    HF_RUNS_REPO="$HF_RUNS_REPO" \
    bash "$SCRIPT_DIR/train_sft_v2.sh"
}

run_grpo() {
    log "=== Stage: GRPO v2 (Native bf16 SOTA RLVR) ==="
    local sft_merged="${SFT_OUTPUT_DIR:-$OUTPUT_ROOT/sft_v2}/sft_merged"
    local grpo_model="${MODEL_ID:-}"
    if [ -z "$grpo_model" ] && [ -f "$sft_merged/config.json" ]; then
        grpo_model="$sft_merged"
    fi
    DATASET_SFT_DIR="$DATASET_SFT_DIR" \
    DATASET_GRPO_DIR="$DATASET_GRPO_DIR" \
    OPT_DATA_DIR="$OPT_DATA_DIR" \
    MODEL_ID="$grpo_model" \
    OUTPUT_DIR="${GRPO_OUTPUT_DIR:-$OUTPUT_ROOT/grpo_v2}" \
    HF_HUB_REPO="$HF_HUB_REPO" \
    HF_RUNS_REPO="$HF_RUNS_REPO" \
    bash "$SCRIPT_DIR/train_grpo_v2.sh"
}

run_eval() {
    log "=== Stage: EVAL (eval/evaluate_suite.py) ==="
    local eval_model="${EVAL_MODEL_PATH:-${MODEL_ID:-$OUTPUT_ROOT/grpo_v2/grpo_merged}}"
    if [ ! -e "$eval_model" ] && [[ "$eval_model" != */* ]]; then
        err "EVAL_MODEL_PATH not found: $eval_model"
    fi
    local eval_out_root="${EVAL_OUTPUT_DIR:-$OUTPUT_ROOT/eval_final}"
    local nframes="${NFRAMES:-50}"
    local max_new="${MAX_COMP:-512}"
    local vmin="${VIDEO_MIN:-102400}"
    local vmax="${VIDEO_MAX:-262144}"

    local flash_args=()
    if [ "${DISABLE_FLASH_ATTN2:-0}" = "1" ] || ! "$PYTHON_BIN" -c "import flash_attn" 2>/dev/null; then
        flash_args+=(--disable-flash-attn2)
    fi

    for split_pair in "val:$OPT_DATA_DIR/grpo_val.json" "test:$OPT_DATA_DIR/grpo_test.json"; do
        local split_name="${split_pair%%:*}"
        local split_json="${split_pair#*:}"
        if [ -f "$split_json" ]; then
            log "Evaluating $eval_model on $split_name ($split_json) ..."
            mkdir -p "$eval_out_root/$split_name"
            "$PYTHON_BIN" -u eval/evaluate_suite.py \
                --model-path "$eval_model" \
                --eval-json "$split_json" \
                --video-root "$DATASET_GRPO_DIR" \
                --output-dir "$eval_out_root/$split_name" \
                --nframes "$nframes" \
                --max-new-tokens "$max_new" \
                --video-min-pixels "$vmin" \
                --video-max-pixels "$vmax" \
                "${flash_args[@]}"
        else
            warn "Skipping $split_name eval — file not found: $split_json"
        fi
    done

    if [ "${RUN_BLIND_AUDIT:-0}" = "1" ] && [ -f "$SCRIPT_DIR/eval/blind_shortcut_audit.py" ] && [ -f "$OPT_DATA_DIR/grpo_val.json" ]; then
        log "Running blind-video shortcut audit on $OPT_DATA_DIR/grpo_val.json ..."
        mkdir -p "$eval_out_root/blind_audit"
        "$PYTHON_BIN" -u eval/blind_shortcut_audit.py \
            --model-path "$eval_model" \
            --eval-json "$OPT_DATA_DIR/grpo_val.json" \
            --video-root "$DATASET_GRPO_DIR" \
            --output-dir "$eval_out_root/blind_audit" \
            --nframes "$nframes"
    fi
}

case "$STAGE" in
    prep) run_prep ;;
    sft)  run_sft ;;
    grpo) run_grpo ;;
    eval) run_eval ;;
    all)
        run_prep
        run_sft
        # train_grpo_v2.sh already evaluates both val and test unless SKIP_POST_EVAL=1
        run_grpo
        ;;
esac

log "Pipeline stage '$STAGE' finished successfully."
