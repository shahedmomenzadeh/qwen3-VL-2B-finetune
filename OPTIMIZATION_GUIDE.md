# A100 40 GB Optimization & Execution Guide (`Qwen3-VL-2B-Instruct`)

This runbook documents the **v2 native `bf16` SFT + SOTA RLVR pipeline** for surgical video understanding on a single **1× A100 40 GB** (~25-hour session, disconnect-resilient via Hugging Face Hub auto-sync & auto-resume).

---

## 1. What Changed in v2

| Component | Legacy v1 | Optimized v2 |
|---|---|---|
| Precision | 4-bit NF4 QLoRA + `fp16` merge bug | Native **`bf16`** (`--bits 16`, `--dtype bfloat16` merge) |
| Data Hygiene | 79.5% MCQ `B`-bias, 96.9% SFT↔GRPO YT leak, zero JSON cold-start | Uniform ~25% A/B/C/D shuffle, video-disjoint YT split, JSON `P01..P13` cold-start SFT |
| Video Pipeline | Double `decord` open, `NFRAMES=32/24` dropping phase frames | Cached metadata, **`32×32` pixel align** (`102400..262144`), **`NFRAMES=50`** exact phase budget |
| Rollout Speed | `use_cache=False` during `generate()` | **KV-cached `bf16` `generate()`** (10–30× faster rollouts) |
| RL Algorithm | Vanilla GRPO (`G=4`, `β=0.04`, 62.6% zero-var) | **SAPO** (or DAPO/GSPO/CISPO) + **Dr. GRPO** (`advantage_scale=none`), `G=8`, `β=0.0` |
| Zero-Variance & Grounding | Sparse 0/1 rewards, no visual anchoring | **Cataract DAG partial credit**, **GRESO**, **LUFFY + SSR**, **NoisyRollout**, **PAPO KL**, **Selective T-GRPO** |
| Disconnect Resilience | Manual local resume / hardcoded watchdog | Built-in **`HFCheckpointAndLogCallback`** + **`maybe_resume_from_hub()`** |

---

## 2. Quickstart: One-Time Environment & Exports

```bash
cd qwen3-VL-2B-finetune

# 1. Install locked dependencies (plus optional hf_transfer & flash-attn)
uv sync
uv pip install --python .venv/bin/python hf_transfer
uv pip install --python .venv/bin/python flash-attn --no-build-isolation || true

# 2. Configure credentials, repositories, and dataset paths (no hardcoded personal defaults)
export HF_TOKEN="hf_your_write_token"
export HF_HUB_REPO="your-org/qwen3-vl-2b-cataract-rlvr-v2"
export HF_SFT_HUB_REPO="your-org/qwen3-vl-2b-cataract-sft-v2"
export HF_RUNS_REPO="your-org/qwen3-vl-2b-cataract-runs"
export HF_PRIVATE=1                          # 1 = private repos, 0 = public
export HF_HUB_ENABLE_HF_TRANSFER=1

export DATASET_SFT_DIR="/path/to/dataset_sft"
export DATASET_GRPO_DIR="/path/to/dataset_grpo"
```

---

## 3. Running the Pipeline (All-in-One or Per Stage)

### Option A: Single Top-Level Orchestrator (`run_a100_pipeline.sh`)
```bash
# Full end-to-end pipeline: Prep -> SFT v2 -> GRPO v2 -> Val/Test Eval -> Hub Upload
STAGE=all bash run_a100_pipeline.sh

# Or run individual stages:
STAGE=prep bash run_a100_pipeline.sh
STAGE=sft  bash run_a100_pipeline.sh
STAGE=grpo bash run_a100_pipeline.sh
STAGE=eval EVAL_MODEL_PATH=output/grpo_v2/grpo_merged RUN_BLIND_AUDIT=1 bash run_a100_pipeline.sh
```

### Option B: Direct Stage Commands
```bash
# Stage 0 — Clean & split datasets + build video_meta_cache.json
.venv/bin/python data/prepare_optimized_datasets.py \
    --sft-dir "$DATASET_SFT_DIR" \
    --grpo-dir "$DATASET_GRPO_DIR" \
    --output-dir data/optimized

# Stage 1 — Cold-Start SFT v2 (bf16, r=64 all-linear LoRA + unfrozen merger/DeepStack)
HF_HUB_REPO="$HF_SFT_HUB_REPO" bash train_sft_v2.sh
# (Optional full fine-tuning instead of LoRA: SFT_MODE=full bash train_sft_v2.sh)

# Stage 2 — SOTA RLVR (bf16, SAPO + Dr. GRPO + GRESO/LUFFY/SSR/PAPO/T-GRPO/NoisyRollout)
MODEL_ID="output/sft_v2/sft_merged" bash train_grpo_v2.sh
# (Or initialize directly from an uploaded HF SFT model:)
# MODEL_ID="$HF_SFT_HUB_REPO" bash train_grpo_v2.sh

# Stage 3 — Standalone Evaluation Suite (Val / Held-Out Test)
.venv/bin/python eval/evaluate_suite.py \
    --model-path output/grpo_v2/grpo_merged \
    --eval-json data/optimized/grpo_test.json \
    --video-root "$DATASET_GRPO_DIR" \
    --output-dir output/eval_test \
    --nframes 50 \
    --max-new-tokens 512

# Optional — Blind-Video Shortcut Audit (checks text-only guessing vs real video accuracy)
.venv/bin/python eval/blind_shortcut_audit.py \
    --model-path output/grpo_v2/grpo_merged \
    --eval-json data/optimized/grpo_val.json \
    --video-root "$DATASET_GRPO_DIR" \
    --output-dir output/blind_audit \
    --nframes 50
```

---

## 4. Disconnect-Safe HF Hub Auto-Resume Workflow

Both `train_sft_v2.sh` and `train_grpo_v2.sh` enable `--hf_sync_enable True` and `--auto_resume_from_hub True` whenever `HF_TOKEN` and `HF_RUNS_REPO` are set:

1. **During training:**
   - Every `SAVE_STEPS` (`100` in SFT, `25` in GRPO), `HFCheckpointAndLogCallback` asynchronously uploads the full resumable `checkpoint-<step>/` (adapters, `non_lora_state_dict.bin`, optimizer/scheduler/RNG, `trainer_state.json`, and `difficulty_cache.json` for GRPO) to `<HF_RUNS_REPO>/<HF_STAGE_NAME>/checkpoints/checkpoint-<step>/` and atomically updates `latest_checkpoint.json`.
   - Remote storage stays bounded via `HF_KEEP_REMOTE_CHECKPOINTS=3`.
   - Logs (`train.log`, `metrics.jsonl`, `config.json`, `eval_*.jsonl`, TensorBoard events) sync every `20` steps, on every save, and on `SIGTERM`/`SIGINT`.
2. **Reconnecting on a brand-new A100 instance after a disconnect:**
   ```bash
   git clone <repo-url> && cd qwen3-VL-2B-finetune && git checkout training-optimization
   uv sync && uv pip install --python .venv/bin/python hf_transfer

   export HF_TOKEN="hf_your_write_token"
   export HF_HUB_REPO="your-org/qwen3-vl-2b-cataract-rlvr-v2"
   export HF_RUNS_REPO="your-org/qwen3-vl-2b-cataract-runs"
   export HF_HUB_ENABLE_HF_TRANSFER=1
   export DATASET_SFT_DIR="/path/to/dataset_sft"
   export DATASET_GRPO_DIR="/path/to/dataset_grpo"

   # Simply re-run the interrupted stage with the SAME HF_STAGE_NAME (default: sft_v2 or grpo_v2):
   MODEL_ID="your-org/qwen3-vl-2b-cataract-sft-v2" bash train_grpo_v2.sh
   ```
   `maybe_resume_from_hub()` automatically detects `latest_checkpoint.json` on `HF_RUNS_REPO`, downloads the latest checkpoint + `difficulty_cache.json` into `OUTPUT_DIR/checkpoints/`, restores optimizer/scheduler/RNG/`non_lora_state_dict.bin`, and resumes seamlessly from the exact saved step.

### Optional Portable Watchdog (`scripts/monitor_and_sync.py`)
```bash
MODEL_REPO="$HF_HUB_REPO" \
RUNS_REPO="$HF_RUNS_REPO" \
STAGE_NAME="grpo_v2" \
TELEGRAM_BOT_TOKEN="<optional>" \
TELEGRAM_CHAT_ID="<optional>" \
.venv/bin/python scripts/monitor_and_sync.py &
```

---

## 5. Expected A100 40 GB Runtime & VRAM Budget (~25 hr Session)

| Stage | Config Highlights | Peak VRAM | Est. Runtime |
|---|---|---|---|
| **Prep** | Clean MCQs, video-disjoint split, metadata cache | CPU only | ~2–5 min |
| **Cold-Start SFT v2** | 1 epoch, native `bf16`, `BS=2×GAS=8`, `NFRAMES=64/128`, Liger | ~22–30 GB | **~2–4 hr** |
| **RLVR (GRPO v2)** | Native `bf16`, `G=8`, `NFRAMES=50`, `MAX_COMP=512`, KV-cached rollouts | ~28–36 GB | **~18–21 hr** |
| **Final Eval (Val + Test)** | `bf16` KV-cached `evaluate_suite.py` (`NFRAMES=50`) | ~8–12 GB | ~15–25 min |

---

## 6. Key Algorithmic Knobs to Tune

| Env Variable | Default | When to Adjust |
|---|---|---|
| `RL_LOSS_TYPE` | `sapo` | Try `dapo` (Clip-Higher `[0.2, 0.28]`), `gspo` (sequence-level IS if long-CoT drift appears), or `cispo` |
| `ADVANTAGE_SCALE` | `none` | Dr. GRPO unbiased default (`r - mean`); try `batch` if reward scales vary heavily across tasks |
| `CLIP_COV_RATIO` | `0.0` | Set to `0.002` if policy entropy drops rapidly mid-GRPO |
| `PAPO_WEIGHT` | `0.05` | Raise to `0.08–0.10` if blind-video shortcut accuracy remains >35%; lower to `0.02` if reward climbs slowly |
| `T_GRPO_BONUS` | `0.25` | Temporal ordered-vs-shuffled contrast bonus on boundary/localization/contextual-phase tasks |
| `NOISY_ROLLOUT_PROB` | `0.5` | Visual perturbation annealing probability for robustness to smoke/blur/glare |
| `NUM_GENERATIONS` | `8` | Keep `8` for 13-class phase exploration; drop to `4` only if OOM on smaller GPUs |
| `SFT_MODE` | `lora` | Switch to `full` (`LR=2e-5`) for maximum visual-domain adaptation capacity in native `bf16` |
| `EVAL_MAX_SAMPLES` | `120` | Cap mid-training eval time; final post-training eval always runs the full Val & Test sets |
