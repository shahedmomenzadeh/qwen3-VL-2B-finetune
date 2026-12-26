# Kaggle 2× Tesla T4 (16 GB × 2) RLVR v2.1 Guide (`kaggle-test`)

This branch adapts the **RLVR v2.1** pipeline to run on **Kaggle's free 2× Tesla T4 GPUs** (`sm_75`, Turing, **no `bf16`**, 16 GB VRAM each):

- **Pure `pip` install** — no `uv`, no virtual environment created (`kaggle_setup.sh`).
- **GRPO dataset only** — streams and extracts `shahedm2001/dataset_grpo` **one `.zip` chunk at a time** into `/tmp/dataset_grpo`, deleting each zip immediately after extraction to stay inside Kaggle's ~57 GB `/tmp` limit (`scripts/download_grpo_kaggle.py`). Never downloads `dataset_sft`.
- **4-bit NF4 QLoRA + `fp16` mixed precision + `fp32` master LoRA weights + `paged_adamw_8bit`** (auto-disables `bf16`/`tf32`, skips `flash-attn` & `liger-kernel`).
- **Deadlock-free 2-GPU DDP (`torchrun`)**:
  - `gradient_checkpointing_kwargs={"use_reentrant": False}` + `ddp_find_unused_parameters=False`.
  - `_zero_grad_dummy_loss` backward on GRESO / zero-variance skipped slices so both T4 ranks always participate in NCCL allreduce.
  - Unwrapped model used for all `no_grad` forwards (KL ref, T-GRPO, PAPO, eval).
  - Kaggle-safe NCCL env flags (`NCCL_P2P_DISABLE=1`, `NCCL_IB_DISABLE=1`).
  - `torch.cuda.empty_cache()` after `generate()` in 4-bit/8-bit mode to minimize allocator fragmentation.
  - `torch.distributed.all_gather_object` aggregates mid-training eval metrics across both GPUs.

---

## Notebook Cell 1 — Clone & Pure-`pip` Setup

```bash
!git clone -b kaggle-test https://github.com/shahedmomenzadeh/qwen3-VL-2B-finetune.git /kaggle/working/qwen3-VL-2B-finetune
%cd /kaggle/working/qwen3-VL-2B-finetune
!bash kaggle_setup.sh
```

## Notebook Cell 2 — Secrets (Optional for Auto-Resume Across 12 h Sessions)

```python
import os
from kaggle_secrets import UserSecretsClient

secrets = UserSecretsClient()
os.environ["HF_TOKEN"] = secrets.get_secret("HF_TOKEN")
os.environ["HF_HUB_REPO"] = "shahedm2001/qwen3-vl-2b-cataract-rlvr-kaggle-t4"
os.environ["HF_RUNS_REPO"] = "shahedm2001/qwen3-vl-2b-cataract-rlvr-kaggle-t4-runs"
os.environ["HF_STAGE_NAME"] = "grpo_kaggle_2xt4"
os.environ["HF_PRIVATE"] = "1"
os.environ["AUTO_RESUME_HF"] = "1"
os.environ["MODEL_ID"] = "shahedm2001/qwen3-vl-2b-cataract-sft-v2"
```

## Notebook Cell 3A — Fast Feasibility Test (~10–15 min, Downloads Only 1 Train Zip)

```bash
!SKIP_TEST_DOWNLOAD=1 \
 MAX_TRAIN_ZIPS=1 \
 MAX_TRAIN_SAMPLES=16 \
 MAX_VAL_SAMPLES=8 \
 NUM_GENERATIONS=2 \
 NFRAMES=16 MIN_PHASE_NFRAMES=16 \
 SAVE_STEPS=2 EVAL_STEPS=2 \
 SKIP_MERGE=1 SKIP_POST_EVAL=1 \
 bash train_grpo_kaggle_2xt4.sh
```

## Notebook Cell 3B — Full 2× T4 Training (Auto-Resumable Across 12 h Kaggle Sessions)

```bash
!SKIP_TEST_DOWNLOAD=1 \
 EPOCHS=1 \
 NUM_GENERATIONS=4 \
 MAX_COMP=256 \
 NFRAMES=32 MIN_PHASE_NFRAMES=32 \
 VIDEO_MIN=51200 VIDEO_MAX=131072 \
 BS=1 GAS=4 GRPO_MICRO_PROMPTS=1 \
 SAVE_STEPS=15 EVAL_STEPS=50 EVAL_MAX_SAMPLES=60 \
 bash train_grpo_kaggle_2xt4.sh
```

> **Tip:** To resume after a 12 h Kaggle session timeout, simply re-run Cell 1, Cell 2, and Cell 3B with the **exact same `HF_RUNS_REPO` and `HF_STAGE_NAME`**. Rank 0 downloads the latest checkpoint + `difficulty_cache.json` + `metrics.jsonl` and broadcasts it to rank 1 cleanly.

---

## Default 2× T4 Profile & Expectations

| Parameter | Kaggle 2× T4 Default | Why |
|---|---|---|
| Quantization / Dtype | `bits=4` NF4, `fp16=True`, `optim=paged_adamw_8bit` | T4 has no `bf16`; fits 2B model + LoRA + activations in 16 GB |
| LoRA | `r=16, alpha=32, dropout=0.0` (LLM only) | Fast, low VRAM; frozen ViT/merger enables exact `β=0.015` KL |
| Effective batch | `BS=1 × 2 GPUs × GAS=4 = 8` prompts/step | Matches A100/4090 effective batch size (`276` steps/epoch) |
| Rollouts & frames | `G=4, NFRAMES=32, VIDEO_MAX=131072, MAX_COMP=256` | Avoids 16 GB OOM during KV-cached rollouts |
| Est. VRAM / GPU | **~9–13 GB / 15 GB** | Leaves headroom for occasional long clips |
| Est. step speed | **~120–240 s/step** *(T4 fp16 SDPA, no flash-attn)* | **1 epoch (~276 steps) ≈ 9–18 h** (~1–2 Kaggle sessions) |
