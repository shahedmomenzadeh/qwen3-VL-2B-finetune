# Execution & Optimization Guide — v2.1 (`Qwen3-VL-2B-Instruct`)

This runbook documents the cleaned **v2.1 native `bf16` Cold-Start SFT + Hardened RLVR pipeline** for surgical video understanding on a single **RTX 4090 (48 GB)** or **A100 (40 / 80 GB)** GPU, with disconnect-resilient Hugging Face Hub auto-sync and auto-resume.

---

## 1. Evolution Across Pipeline Versions (v1 → v2 → v2.1)

| Component | Legacy v1 (`ebe4636`) | v2 (`87db603`) | Hardened v2.1 (`81a83cc` / `e43d3f7`) |
|---|---|---|---|
| **Precision & Merge** | 4-bit NF4 QLoRA + `fp16` merge bug | Native **`bf16`** (`--dtype bfloat16`) | Native **`bf16`**; clean model-repo uploads (excludes `checkpoint-*` & `optimizer.pt`) |
| **RL Policy & Anchor** | Vanilla GRPO (`G=4`, `β=0.04`) | SAPO + Dr. GRPO, `G=8`, `β=0.0`, `LR=5e-5` | SAPO + Dr. GRPO, **`G=6`**, **`β=0.015`** exact LoRA KL anchor, **`LR=2e-5`** |
| **PAPO Perception** | None | Two-sided `k3(lp_mask - lp_clean)`, `λ=0.05` *(caused CJK/gibberish drift)* | **One-sided hinge `margin` mode** (`lp_clean >= lp_mask + 1.0`), **`PAPO_WEIGHT=0.0`** default |
| **Phase Reward & Rescue** | Sparse 0/1 + substring hack | DAG `0.3` partial credit *(caused `P02` hub hack & blocked LUFFY)* | **`PHASE_DAG_PARTIAL_CREDIT=0.0`**, pruned `P02` hub edges, `is_correct`-gated coherence, **CJK penalty (`-0.1`)**, discrete LUFFY trigger (`not any(grp_flags)`) |
| **GRESO & Rollouts** | None (`use_cache=False`) | KV-cached rollouts; GRESO only ran when `BS=1`, `min_obs=2` | **Multi-prompt GRESO** for any `BS>=1`, **`min_obs_before_skip=1`** (active on Epoch 2!) |
| **GRPO Train Dataset** | `4,252` (96.9% YT leak, `B=50.4%`) | `2,515` (67% YT MCQ, 17% phase, 645+ `PH_*` unused) | **`2,205` balanced** (**49% phase `1,076`**, 33% MCQ `729`, 18% temporal `400`; `+645` critic-accepted `PH_*` clips w/ visual `reference_reasoning`, `0` leakage) |
| **HF Hub Sync** | Manual local scripts | `src/hf_sync.py` (overwrote `metrics.jsonl` on fresh resume) | Restores prior `metrics.jsonl` on Hub resume; ignores `checkpoint-*/**`, `**/optimizer.pt`, `runs/**` |
| **Repo Layout** | 37+ legacy v1 scripts/reports | Mixed v1 + v2 scripts | Clean v2.1 pipeline (37 legacy files archived locally to gitignored `archive_legacy/`) |

---

## 2. Quickstart: One-Time Environment & Exports

```bash
cd qwen3-VL-2B-finetune
git checkout training-optimization

# 1. Install locked dependencies (optional: prebuilt flash-attn cuts RLVR time by ~25%)
uv sync
uv pip install --python .venv/bin/python hf_transfer
uv pip install --python .venv/bin/python flash-attn --no-build-isolation || true

# 2. Configure credentials, repositories, and dataset paths
export HF_TOKEN="hf_your_write_token"
export HF_HUB_REPO="your-org/qwen3-vl-2b-cataract-rlvr-v2-1"
export HF_SFT_HUB_REPO="your-org/qwen3-vl-2b-cataract-sft-v2"
export HF_RUNS_REPO="your-org/qwen3-vl-2b-cataract-rlvr-v2-1-runs"
export HF_STAGE_NAME="grpo_v2_1"
export HF_PRIVATE=1
export AUTO_RESUME_HF=1

export DATASET_SFT_DIR="/path/to/dataset_sft"
export DATASET_GRPO_DIR="/path/to/dataset_grpo"
```

---

## 3. Running the Pipeline

### A. Local 8 GB Smoke Test (`lite_rlvr_v2_test.sh`)
Before renting a GPU, run an offline end-to-end check on your laptop GPU using the cached base model in `./hf_cache` and exactly **1 sample per GRPO task type** (`7` prompts, `2` epochs, auto-skips `flash_attn` if absent):
```bash
bash lite_rlvr_v2_test.sh
# In restricted sandboxes where /root/.triton is read-only:
TRITON_CACHE_DIR=/tmp/triton_cache bash lite_rlvr_v2_test.sh
```

### B. Full RLVR v2.1 Launch (RTX 4090 48 GB — Recommended)
If you already have the completed `shahedm2001/qwen3-vl-2b-cataract-sft-v2` checkpoint, **do not re-run SFT** — launch RLVR v2.1 directly with a **fresh** `HF_STAGE_NAME` so it doesn't auto-resume the old drifted v2 checkpoint:
```bash
MODEL_ID="shahedm2001/qwen3-vl-2b-cataract-sft-v2" \
DATASET_SFT_DIR="/path/to/dataset_sft" \
DATASET_GRPO_DIR="/path/to/dataset_grpo" \
bash train_grpo_v2.sh
```
All safe v2.1 / 4090 defaults are baked directly into `train_grpo_v2.sh`:
- `GRPO_MODE=lora`, `LORA_RANK=32`, `LORA_ALPHA=64`, `LORA_DROPOUT=0.0`
- `RL_LOSS_TYPE=sapo`, `ADVANTAGE_SCALE=none`, `LR=2e-5`, `BETA=0.015`
- `PAPO_WEIGHT=0.0`, `PAPO_LOSS_MODE=margin`, `PHASE_DAG_PARTIAL_CREDIT=0.0`
- `NUM_GENERATIONS=6`, `BS=2`, `GAS=4`, `GRPO_MICRO_PROMPTS=1`, `EPOCHS=2`
- `ENABLE_GRESO=True`, `GRESO_MIN_OBS_BEFORE_SKIP=1`, `ENABLE_LUFFY=True`, `ENABLE_SSR=True`
- `NOISY_ROLLOUT_PROB=0.35`, `T_GRPO_BONUS=0.25`, `SAVE_STEPS=25`, `EVAL_STEPS=100`, `EVAL_MAX_SAMPLES=120`

### C. Full Orchestrator (`run_a100_pipeline.sh`) & Individual Stages
```bash
# Full pipeline: Prep -> SFT v2 -> RLVR v2.1 -> Val/Test Eval -> Hub Upload
STAGE=all bash run_a100_pipeline.sh

# Individual stages:
STAGE=prep bash run_a100_pipeline.sh
STAGE=sft  bash run_a100_pipeline.sh
STAGE=grpo bash run_a100_pipeline.sh
STAGE=eval EVAL_MODEL_PATH=output/grpo_v2/grpo_merged RUN_BLIND_AUDIT=1 bash run_a100_pipeline.sh

# Standalone dataset prep (rebalances GRPO Train while keeping SFT/Val/Test leak-free):
.venv/bin/python data/prepare_optimized_datasets.py \
    --sft-dir "$DATASET_SFT_DIR" \
    --grpo-dir "$DATASET_GRPO_DIR" \
    --output-dir data/optimized

# Standalone evaluation & blind-video shortcut audit:
.venv/bin/python eval/evaluate_suite.py \
    --model-path output/grpo_v2/grpo_merged \
    --eval-json data/optimized/grpo_test.json \
    --video-root "$DATASET_GRPO_DIR" \
    --output-dir output/eval_test \
    --nframes 50 --max-new-tokens 512

.venv/bin/python eval/blind_shortcut_audit.py \
    --model-path output/grpo_v2/grpo_merged \
    --eval-json data/optimized/grpo_val.json \
    --video-root "$DATASET_GRPO_DIR" \
    --output-dir output/blind_audit \
    --nframes 50
```

---

## 4. Disconnect-Safe HF Hub Auto-Sync & Auto-Resume

Both `train_sft_v2.sh` and `train_grpo_v2.sh` enable `--hf_sync_enable True` and `--auto_resume_from_hub True` whenever `HF_TOKEN` and `HF_RUNS_REPO` are set (handled natively by `src/hf_sync.py`):

1. **During training:**
   - Every `SAVE_STEPS` (`100` SFT, `25` GRPO), `HFCheckpointAndLogCallback` asynchronously uploads `checkpoint-<step>/` (adapters, `non_lora_state_dict.bin`, optimizer/scheduler/RNG, `trainer_state.json`, and `difficulty_cache.json` for GRPO) to `<HF_RUNS_REPO>/<HF_STAGE_NAME>/checkpoints/` and atomically updates `latest_checkpoint.json` (retaining the latest `3` remote checkpoints).
   - Logs (`train.log`, `metrics.jsonl`, `config.json`, TensorBoard events) sync every `20` steps, on every save, and on `SIGTERM`/`SIGINT`.
   - Final `upload_merged_model()` automatically excludes `checkpoint-*`, `checkpoint-*/**`, `**/optimizer.pt`, `**/scheduler.pt`, `**/rng_state.pth`, and `runs/**` so full-FT uploads never bloat the model repo.
2. **Resuming on a fresh GPU instance:**
   ```bash
   git clone <repo-url> && cd qwen3-VL-2B-finetune && git checkout training-optimization
   uv sync && uv pip install --python .venv/bin/python hf_transfer
   # Export the SAME HF_TOKEN, HF_HUB_REPO, HF_RUNS_REPO, and HF_STAGE_NAME:
   MODEL_ID="shahedm2001/qwen3-vl-2b-cataract-sft-v2" bash train_grpo_v2.sh
   ```
   `maybe_resume_from_hub()` downloads the latest checkpoint, `difficulty_cache.json`, and prior `metrics.jsonl` (appending instead of overwriting), and resumes cleanly from the exact saved step.

---

## 5. Expected GPU-Hour & VRAM Budget (v2.1, `2,205` prompts = `276` steps/epoch)

Grounded in measured v2 A100 80 GB logs (`185 s/step` median, `~42.1 GB` peak VRAM at `GRPO_MICRO_PROMPTS=2, G=8`):

| Scope (RTX 4090 48 GB, `GRPO_MICRO_PROMPTS=1, G=6`) | SDPA (no `flash-attn`) | With `flash-attn` | Peak VRAM |
|---|---:|---:|---:|
| **Epoch 1** (`276` steps) | ~11.9 h *(10.5–13.5 h)* | ~9.2 h *(8.0–10.5 h)* | ~22–28 GB |
| **Epoch 2** (`276` steps, ~25% faster via GRESO skip) | ~8.9 h *(7.5–10.5 h)* | ~6.9 h *(5.8–8.0 h)* | ~22–28 GB |
| **Mid-training evals** (`5 × 120` samples @ `EVAL_STEPS=100`) | ~1.8 h | ~1.3 h | ~10–12 GB |
| **Final merge + Full Val (`589`) + Test (`696`)** | ~3.5–4.0 h | ~2.5–3.0 h | ~10–12 GB |
| **Total — 2 Epochs (default)** | **~26 h** *(budget 26–30 h)* | **~20 h** *(budget 20–23 h)* | **~22–28 GB** |
| **Total — 1 Epoch only** | **~17 h** *(budget 18–20 h)* | **~13 h** *(budget 14–15 h)* | **~22–28 GB** |

---

## 6. Key RLVR v2.1 Tuning Knobs (`train_grpo_v2.sh` Defaults)

| Env Variable | Default | Notes |
|---|---|---|
| `RL_LOSS_TYPE` | `sapo` | Alternatives: `dapo`, `gspo`, `cispo`, `grpo` |
| `ADVANTAGE_SCALE` | `none` | Dr. GRPO unbiased centering (`r - mean`); alternatives: `batch`, `group` |
| `LR` | `2e-5` | Lowered from `5e-5` to prevent MCQ forgetting and drift |
| `BETA` | `0.015` | Exact frozen LoRA KL anchor to SFT v2 (prevents CJK/gibberish drift) |
| `PAPO_WEIGHT` | `0.0` | Optional safe ablation: `0.005–0.01` with `PAPO_LOSS_MODE=margin` |
| `PAPO_LOSS_MODE` | `margin` | One-sided bounded hinge pushing `lp_clean >= lp_mask + 1.0` (`k3_legacy` kept only for ablation) |
| `PHASE_DAG_PARTIAL_CREDIT` | `0.0` | Strict exact phase match (eliminates `P02` hub reward hacking) |
| `NUM_GENERATIONS` | `6` | Raise to `8` on 80 GB GPUs if extra VRAM/budget available |
| `GRPO_MICRO_PROMPTS` | `1` | Keeps peak VRAM ~22–28 GB on RTX 4090 48 GB (`2` fits on A100 80 GB) |
| `EPOCHS` | `2` | Unlocks GRESO skipping & SSR replay on Epoch 2 |
| `GRESO_MIN_OBS_BEFORE_SKIP` | `1` | Allows saturated all-pass prompts from Epoch 1 to skip pre-rollout on Epoch 2 |
| `NOISY_ROLLOUT_PROB` | `0.35` | Annealed visual perturbation probability during rollout generation |
| `T_GRPO_BONUS` | `0.25` | Zero-rerollout temporal order contrast bonus on temporal tasks |
| `EVAL_STEPS` / `EVAL_MAX_SAMPLES` | `100` / `120` | Final post-training eval always runs the full Val (`589`) & Test (`696`) sets |
| `SFT_MODE` | `lora` | Use `full` (`LR=2e-5`) in `train_sft_v2.sh` on 80 GB GPUs |
