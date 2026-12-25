# Qwen3-VL-2B Surgical Video Post-Training Optimization Report

> **Scope**: Read-only deep audit of [qwen3-VL-2B-finetune](file:///mnt/d/programming/Surgical_VLM_training/qwen3-VL-2B-finetune) (branch `training-optimization`, HEAD `ebe4636`), full quantitative audit of `dataset_sft` (7,080 records) and `dataset_grpo` (5,521 records), 2025–2026 SOTA RLVR & surgical video-VLM research synthesis, teacher VLM deployment guidance, and a prioritized Phase 1–3 upgrade blueprint.

---

## Executive Summary

The current pipeline stalls at **23.81% unseen test phase accuracy**, **0.1998 unseen test tIoU** (vs. 0.781 train), **4.80 s median boundary error** (vs. 0.85 s train), **62.6% zero-variance starvation**, and **~310 s/step** (~45+ hr) GRPO runtime. While replacing vanilla GRPO with modern RLVR algorithms (SAPO / DAPO + Dr. GRPO) is important, **three upstream failures dominate performance right now**:

1. **Both extremes of zero-variance are baked into the dataset**: **4,186 / 4,321 (96.88%)** of GRPO YouTube MCQs are character-for-character identical to SFT MCQs (80.5% of GRPO Train enters RL already memorized $\to$ ~100% pass $\to$ $\sigma=0$), while the remaining **19.5%** (828 phase/temporal prompts) have **never been seen in SFT** with `P01..P13` labels, JSON schemas, or temporal coordinates (~0% pass $\to$ $\sigma=0$).
2. **Severe unimodal & positional shortcut leaks**: MCQs carry a **79.5% `B`-bias** on `step_identification` and a **56.5% longest-option bias**. In `boundary_detection` and `temporal_localization`, blind constants score **`R_task = 0.432`** and **`avg tIoU = 0.576`** (nearly 3× Stage 4's real test tIoU).
3. **Six P0 codebase bugs actively slow or corrupt training**: KV cache is disabled during `model.generate()` (10×–30× rollout slowdown); std-normalization blows a `0.05` JSON bonus into a full positive advantage on **wrong** answers; merged checkpoints are silently downgraded `bf16 → fp16`; `visual.merger` drifts unregularized inside $\pi_{\text{ref}}$; phase recognition allows 1-character substring reward hacking; and SFT Stage 2 looping/resuming silently falls back or resets merger weights.

> [!IMPORTANT]
> Fixing **data hygiene + P0 bugs + KV-cache/vLLM + SFT cold-start alignment** will deliver a larger jump in both speed and unseen clinical accuracy than any single RL objective tweak alone.

```mermaid
flowchart LR
    A["Phase 1: Clean & Rebalance Data (Shuffle MCQs, Break Dup, Randomize Padding, NFRAMES>=50)"] --> B["Phase 2: Cold-Start SFT (<=1 ep, bf16, Unfrozen Merger/DeepStack, JSON Schema)"]
    T["Optional Teacher VLM (Offline CoT + LUFFY or Online OPD)"] -.-> B
    T -.-> C
    B --> C["Phase 3: SOTA RLVR (TRL/ms-swift + vLLM, Frozen ViT, SAPO/DAPO+Dr.GRPO, DAG/tIoU)"]
    C --> D["Anti-Collapse & Grounding (GRESO, LUFFY/SSR, NoisyRollout, PAPO + Selective T-GRPO)"]
    D --> E["Video-Disjoint Val & Test (Acc, tIoU, MAE, Entropy, Zero-Var)"]
```

---

## 1. Codebase Audit (`qwen3-VL-2B-finetune`)

### 1.1 Repository & Architecture Map

- **Active Entry Points (Shell is the real config source; `configs/sft_config.yaml` and `configs/grpo_config.yaml` are unused dead files with drifted values like `bits: 8`)**:
  - [train_sft.sh](file:///mnt/d/programming/Surgical_VLM_training/qwen3-VL-2B-finetune/train_sft.sh) $\to$ SFT Stage 1 & Stage 2 loop (`src/train/train_sft.py` $\to$ `src/merge_lora.py`)
  - [grpo_train.sh](file:///mnt/d/programming/Surgical_VLM_training/qwen3-VL-2B-finetune/grpo_train.sh) $\to$ GRPO Stage 1 / "Stage 3" (`src/train/train_grpo.py` $\to$ `src/merge_lora.py`)
  - [grpo_stage4_phase.sh](file:///mnt/d/programming/Surgical_VLM_training/qwen3-VL-2B-finetune/grpo_stage4_phase.sh) + [run_stage4_pipeline.sh](file:///mnt/d/programming/Surgical_VLM_training/qwen3-VL-2B-finetune/run_stage4_pipeline.sh) $\to$ GRPO Stage 2 / "Stage 4" (`src/train/train_grpo.py` $\to$ `scripts/merge_tensorboard.py` $\to$ `src/merge_lora.py`)
  - [train.sh](file:///mnt/d/programming/Surgical_VLM_training/qwen3-VL-2B-finetune/train.sh) $\to$ Legacy monolithic SFT→GRPO runner (diverged hyperparams)
- **Core Python Modules**:
  - [params.py](file:///mnt/d/programming/Surgical_VLM_training/qwen3-VL-2B-finetune/src/params.py): `ModelArguments`, `TrainingArguments(HFTrainingArguments)`, `GRPOArguments(TrainingArguments)` (imports `trl.GRPOConfig` at line 17 but **never uses it**), `DataArguments`.
  - [load_model.py](file:///mnt/d/programming/Surgical_VLM_training/qwen3-VL-2B-finetune/src/model/load_model.py): loads `AutoModelForImageTextToText` (`qwen3_vl`, patch size 16, `return_video_metadata=True`).
  - [sft_dataset.py](file:///mnt/d/programming/Surgical_VLM_training/qwen3-VL-2B-finetune/src/dataset/sft_dataset.py), [grpo_dataset.py](file:///mnt/d/programming/Surgical_VLM_training/qwen3-VL-2B-finetune/src/dataset/grpo_dataset.py), [data_utils.py](file:///mnt/d/programming/Surgical_VLM_training/qwen3-VL-2B-finetune/src/dataset/data_utils.py): custom PyTorch Datasets/Collators; on-the-fly video decoding via `qwen_vl_utils.process_vision_info` (`decord`) + `probe_total_frames`.
  - [train_sft.py](file:///mnt/d/programming/Surgical_VLM_training/qwen3-VL-2B-finetune/src/train/train_sft.py), [train_grpo.py](file:///mnt/d/programming/Surgical_VLM_training/qwen3-VL-2B-finetune/src/train/train_grpo.py), [train_utils.py](file:///mnt/d/programming/Surgical_VLM_training/qwen3-VL-2B-finetune/src/train/train_utils.py), [reward_funcs.py](file:///mnt/d/programming/Surgical_VLM_training/qwen3-VL-2B-finetune/src/train/reward_funcs.py): model/QLoRA/PEFT setup and deterministic JSON reward scorers.
  - [sft_trainer.py](file:///mnt/d/programming/Surgical_VLM_training/qwen3-VL-2B-finetune/src/trainer/sft_trainer.py), [grpo_trainer.py](file:///mnt/d/programming/Surgical_VLM_training/qwen3-VL-2B-finetune/src/trainer/grpo_trainer.py): both subclass **`transformers.Trainer` directly** (TRL `1.12.0` is locked in `uv.lock` but completely unused).
  - [merge_lora.py](file:///mnt/d/programming/Surgical_VLM_training/qwen3-VL-2B-finetune/src/merge_lora.py), [utils.py](file:///mnt/d/programming/Surgical_VLM_training/qwen3-VL-2B-finetune/src/utils.py): adapter merging (`load_pretrained_model`) and HF Hub utilities.
  - [build_epoch_subset.py](file:///mnt/d/programming/Surgical_VLM_training/qwen3-VL-2B-finetune/scripts/build_epoch_subset.py), [compute_metrics.py](file:///mnt/d/programming/Surgical_VLM_training/qwen3-VL-2B-finetune/eval/compute_metrics.py): stratified Stage 2 subset builder and basic unwired MCQ regex evaluator.
- **Locked Environment (`uv.lock`)**: `torch==2.14.0+cu130`, `transformers==5.17.0.dev0` (git main), `trl==1.12.0` (unused), `peft==0.19.1`, `bitsandbytes==0.49.2`, `accelerate==1.14.0`, `liger-kernel==0.8.0`, `qwen-vl-utils==0.0.14`, **no vLLM / SGLang**, and DeepSpeed monkey-patched off in [train_grpo.py](file:///mnt/d/programming/Surgical_VLM_training/qwen3-VL-2B-finetune/src/train/train_grpo.py#L9-L22).

### 1.2 Per-Stage Breakdown & Exact Equations

**Shared Model & Adaptation**
- **Base**: `Qwen/Qwen3-VL-2B-Instruct` (`qwen3_vl`, 24-block ViT patch=16 + 2×2 `visual.merger` + `deepstack_merger_list` + 28-layer LLM).
- **Quantization**: 4-bit NF4 QLoRA (`BITS=4`, `double_quant=True`, `bnb_4bit_compute_dtype=bf16`, `llm_int8_skip_modules=["visual", "lm_head"]`). Norm/`lm_head`/embed cast to `fp32` ([train_sft.py](file:///mnt/d/programming/Surgical_VLM_training/qwen3-VL-2B-finetune/src/train/train_sft.py#L198-L209), [train_grpo.py](file:///mnt/d/programming/Surgical_VLM_training/qwen3-VL-2B-finetune/src/train/train_grpo.py#L232-L248)); `LoraLayer` cast to `bf16`.
- **Trainable Modules**: LoRA on all `nn.Linear` (and `nn.Embedding` if not excluded) excluding `['lm_head', 'embed_tokens', 'merger', 'pos_embed']` $\to$ 292 LoRA modules (196 LLM + 96 ViT). `freeze_vision_tower=True`, `freeze_llm=True`, **`freeze_merger=False`** (`visual.merger` and `deepstack_merger_list` are **full-trainable non-LoRA** weights saved to `non_lora_state_dict.bin`).
- **Optimizer**: `adamw_torch` (fp32 AdamW, not fused/8-bit) with 3 LR groups: LLM (`learning_rate`), ViT LoRA (`vision_lr`), Merger (`merger_lr`).

| Stage | Script | LoRA / LR / Schedule | Batch / Epochs | Video Budget | Key Notes |
|---|---|---|---|---|---|
| **SFT Stage 1** | `train_sft.sh` | `r=16, α=32, drop=0.05`; `1e-4 / 2e-6 / 1e-5`; `wd=0.1`, `warmup=10`, `cosine` | `BS=1 × GAS=16 = 16`; `2 ep` | `NFRAMES=100`, `min=98,304`, `max=196,608` | Manual `<\|im_start\|>` template, prompt masked `-100`, no packing/truncation, Liger on, `EVAL=no` |
| **SFT Stage 2** | `train_sft.sh` | `r=8, α=16`; `5e-5 / 1e-6 / 5e-6` | `BS=4 × GAS=4 = 16`; `STAGE2_EPOCHS` × `1 ep` | `NFRAMES=64` | Fresh stratified subsets (657 samples/ep); **loop & resume broken** (P0-4) |
| **GRPO Stage 1 ("Stage 3")** | `grpo_train.sh` | `r=16, α=32, drop=0.0`; `1e-4 / 2e-6 / 1e-5`; **`constant`, `warmup=0`, `wd=0.0`** | `G=4`, `BS=2×GAS=4` (README: `1×8`); `1 ep`; `MAX_COMP=256` | `NFRAMES=60`, `min=131,072`, `max=262,144` | 1-update custom GRPO, HF `generate()`, `β=0.04`, `ε=0.2`, `T=0.9`, `top_p=1.0`, `EVAL=no` |
| **GRPO Stage 2 ("Stage 4")** | `grpo_stage4_phase.sh` | `4e-5`; **`constant`, `warmup=0`** | `G=8`, `BS=1×GAS=8` (~63 steps); `MAX_COMP=128` | **`NFRAMES=32`**, **`max=131,072`**, FA2 **off** | 506-sample subset (missing from repo); `β=0.05` |

**Exact GRPO Objective ([grpo_trainer.py](file:///mnt/d/programming/Surgical_VLM_training/qwen3-VL-2B-finetune/src/trainer/grpo_trainer.py#L520-L665))**
- Group advantage ($B \times G$, PyTorch unbiased `std` with $G-1$ denominator):
  $$A_{i,g} = \begin{cases} \dfrac{R_{i,g} - \mu_i}{\sigma_i + 10^{-4}}, & \sigma_i > 10^{-6} \\ 0, & \text{otherwise} \end{cases}$$
- Three forward passes with `logits_to_keep = comp_len + 1`: $\ell_{\text{old}}$ (`no_grad`, LoRA on), $\ell_{\text{ref}}$ (`no_grad`, `model.disable_adapter()`), and $\ell_\theta$ (`grad`, `model.train()`).
- Token-mean PPO clip + unbiased $k_3$ KL ($D = \sum M_{b,k}$, EOS+PAD masked, $\Delta = \text{clamp}(\ell_{\text{ref}} - \ell_\theta, -20, 20)$):
  $$\mathcal{L}_{\text{total}} = -\frac{1}{D}\sum_{b,k} M_{b,k}\min\!\big(r_{b,k} A_b,\ \text{clip}(r_{b,k}, 0.8, 1.2)A_b\big) + \beta \cdot \frac{1}{D}\sum_{b,k} M_{b,k}\big(\exp(\Delta) - \Delta - 1\big)$$
- Rewards ([reward_funcs.py](file:///mnt/d/programming/Surgical_VLM_training/qwen3-VL-2B-finetune/src/train/reward_funcs.py)): $R_{\text{total}} = R_{\text{task}} + 0.05 \cdot R_{\text{fmt}}$ (JSON-only, `allow_fallback=False`):
  - MCQ: `1.0` iff `keys=={"explanation","answer"}` and letter matches.
  - `boundary_detection`: $\exp(-|t_{\text{pred}} - t_{\text{gt}}| / 1.5)$.
  - `temporal_localization`: tIoU (silently swaps if `start > end`).
  - Phase (`timestamp_to_phase`, `contextual_phase_recognition`): `1.0` on normalized `P01..P13` **or substring match on `phase_name`**.

**What Stage 4 Actually Did for Zero-Variance**
> **Zero algorithmic zero-variance mitigation exists in [grpo_trainer.py](file:///mnt/d/programming/Surgical_VLM_training/qwen3-VL-2B-finetune/src/trainer/grpo_trainer.py#L521-L534).** It only zeroes advantages when `group_stds <= 1e-6`. No DAPO dynamic sampling/filtering, no Dr. GRPO std-removal, no Clip-Higher, no adaptive $G$, no DAG/partial phase reward, no replay buffer, and no skipping of zero-std backward passes.

Stage 4 instead (1) filtered offline to a 506-sample subset `data/grpo_train_stage4_phase.json` (**missing from repo**; 80% phase / 20% saturated MCQ replay), (2) raised $G: 4 \to 8$, and (3) gutted **`NFRAMES: 60 → 32`**, **`VIDEO_MAX_PIXELS: 262k → 131k`**, **`MAX_COMP: 256 → 128`**, and disabled FlashAttn2 to fit 24 GB VRAM. That truncated JSON mid-object (`R=0.0`, worsening zero-variance), burned rollouts on saturated MCQ replay, and crushed temporal resolution on long clips.

### 1.3 Prioritized Bugs, Flaws & Bottlenecks

#### P0 — Critical Correctness & Silent Corruption Bugs

| # | Issue | Location | Impact |
|---|---|---|---|
| **P0-1** | **Broken KL Reference Policy (Merger Drift)** | [grpo_trainer.py](file:///mnt/d/programming/Surgical_VLM_training/qwen3-VL-2B-finetune/src/trainer/grpo_trainer.py#L591-L614), [grpo_train.sh](file:///mnt/d/programming/Surgical_VLM_training/qwen3-VL-2B-finetune/grpo_train.sh#L244-L247) | `model.disable_adapter()` disables LoRA only — mutated non-LoRA `visual.merger` and `deepstack_merger_list` weights remain active in $\pi_{\text{ref}}$, so $\pi_{\text{ref}}$ drifts every step with zero KL penalty on the visual projector. |
| **P0-2** | **Merged Models Silently Downgraded `bf16 → fp16`** | [utils.py](file:///mnt/d/programming/Surgical_VLM_training/qwen3-VL-2B-finetune/src/utils.py#L26-L68), [merge_lora.py](file:///mnt/d/programming/Surgical_VLM_training/qwen3-VL-2B-finetune/src/merge_lora.py#L6-L15) | `load_pretrained_model` hardcodes `kwargs['torch_dtype'] = torch.float16`, downgrading `bf16` Qwen3-VL-2B + `bf16` adapters on every merge (risking overflow/precision loss). Also overwrites `**kwargs` (line 26) and crashes if `non_lora_state_dict.bin` is missing (line 68). |
| **P0-3** | **10×–30× Rollout Slowdown (`use_cache=False`)** | [train_grpo.py](file:///mnt/d/programming/Surgical_VLM_training/qwen3-VL-2B-finetune/src/train/train_grpo.py#L170), [grpo_trainer.py](file:///mnt/d/programming/Surgical_VLM_training/qwen3-VL-2B-finetune/src/trainer/grpo_trainer.py#L478-L497) | `model.config.use_cache = False` is never overridden to `True` in `generate()`. Every generated token recomputes the full 4k–7k multimodal prompt without KV cache — directly explaining ~310 s/step on a 2B model. |
| **P0-4** | **SFT Stage 2 Loop & Resume Broken** | [train_sft.sh](file:///mnt/d/programming/Surgical_VLM_training/qwen3-VL-2B-finetune/train_sft.sh#L188-L476), [train_sft.py](file:///mnt/d/programming/Surgical_VLM_training/qwen3-VL-2B-finetune/src/train/train_sft.py#L223-L226), [sft_trainer.py](file:///mnt/d/programming/Surgical_VLM_training/qwen3-VL-2B-finetune/src/trainer/sft_trainer.py#L147-L168) | `STAGE2_EPOCHS=1` fails `-gt 1` and silently runs Stage 1 defaults. `>1` resumes on `--num_train_epochs 1` and skips Epoch 2. Worse, `QwenSFTTrainer` lacks `_load_from_checkpoint`, silently resetting full-trainable `visual.merger` weights on any resume. |
| **P0-5** | **Std-Norm Amplifies WRONG Answers via `0.05` Format Bonus** | [grpo_trainer.py](file:///mnt/d/programming/Surgical_VLM_training/qwen3-VL-2B-finetune/src/trainer/grpo_trainer.py#L521-L531), [reward_funcs.py](file:///mnt/d/programming/Surgical_VLM_training/qwen3-VL-2B-finetune/src/train/reward_funcs.py#L319) | When all $G$ rollouts are **clinically wrong**, if 1 breaks JSON (`0.00`) and $G-1$ pass JSON (`0.05`), dividing by $\sigma$ inflates `0.05` into a full $+0.58$ advantage ($G=4$), reinforcing confident wrong answers at full gradient magnitude. |
| **P0-6** | **Phase Recognition Substring Reward Hacking** | [reward_funcs.py](file:///mnt/d/programming/Surgical_VLM_training/qwen3-VL-2B-finetune/src/train/reward_funcs.py#L258) | `gt_name in pred_name or pred_name in gt_name` awards `task_reward = 1.0` for a wrong `phase_id` paired with any 1-char substring like `"a"`. |

#### P1 — High-Impact Algorithmic, Pipeline & Evaluation Flaws

| # | Issue | Location | Impact |
|---|---|---|---|
| **P1-7** | **Severe SFT → GRPO Distribution Shift** | Pipeline-wide | SFT trains prose MCQs/narrations and never teaches JSON schemas, `P01..P13`, or temporal coordinates. |
| **P1-8** | **Wasted 33% Forward Compute / Dead Clipping** | [grpo_trainer.py](file:///mnt/d/programming/Surgical_VLM_training/qwen3-VL-2B-finetune/src/trainer/grpo_trainer.py#L569-L646) | In 1-update GRPO with `lora_dropout=0.0`, $\theta_{\text{current}} \equiv \theta_{\text{old}}$, so `old_outputs` yields `ratio == 1.0` everywhere and 0% clipping. |
| **P1-9** | **Zero-Variance Prompts Burn 100% Compute & Dilute LR** | [grpo_trainer.py](file:///mnt/d/programming/Surgical_VLM_training/qwen3-VL-2B-finetune/src/trainer/grpo_trainer.py#L364-L428) | Zero-std slices still execute 3 forwards + full backward just for drifting KL, while fixed `GRAD_ACCUM=8` scales informative gradients by `(1 - zero_std_frac)`. |
| **P1-10** | **Inconsistent Reward Schema Validation** | [reward_funcs.py](file:///mnt/d/programming/Surgical_VLM_training/qwen3-VL-2B-finetune/src/train/reward_funcs.py#L92-L240) | Boundary/temporal/phase scorers never check `"explanation"`; MCQ accepts empty `""`; temporal localization silently swaps reversed `start > end` and accepts negative/OOB timestamps. |
| **P1-11** | **4-Bit QLoRA Overhead on a 2B Model** | [train_sft.sh](file:///mnt/d/programming/Surgical_VLM_training/qwen3-VL-2B-finetune/train_sft.sh#L187), [grpo_train.sh](file:///mnt/d/programming/Surgical_VLM_training/qwen3-VL-2B-finetune/grpo_train.sh#L125) | Native `bf16` weights are only ~4 GB. NF4 saves ~2.5 GB while adding heavy dequantization latency, hurting capacity, and forcing `fp32` norm hacks. |
| **P1-12** | **Excessive GRPO LR & Constant Schedule** | [grpo_train.sh](file:///mnt/d/programming/Surgical_VLM_training/qwen3-VL-2B-finetune/grpo_train.sh#L159-L264), [grpo_stage4_phase.sh](file:///mnt/d/programming/Surgical_VLM_training/qwen3-VL-2B-finetune/grpo_stage4_phase.sh#L70-L120) | `1e-4` (Stage 3) / `4e-5` (Stage 4) constant with `warmup=0` is 5–20× above typical RLVR LRs (`1e-6`–`1e-5` full-FT / conservative cosine warmup). |
| **P1-13** | **Broken Mid-Training Evaluation & Dead Metrics** | [train_sft.sh](file:///mnt/d/programming/Surgical_VLM_training/qwen3-VL-2B-finetune/train_sft.sh#L146), [sft_trainer.py](file:///mnt/d/programming/Surgical_VLM_training/qwen3-VL-2B-finetune/src/trainer/sft_trainer.py#L224-L397), [grpo_trainer.py](file:///mnt/d/programming/Surgical_VLM_training/qwen3-VL-2B-finetune/src/trainer/grpo_trainer.py#L749-L807) | `SFT_COMPUTE_METRICS` unread; `QwenSFTTrainer.evaluation_loop` dead (and right-pads prompts); `QwenGRPOTrainer.prediction_step` lacks `autocast_ctx` (dtype crash) and returns only `1 - avg_reward`; `EVAL_STRATEGY=no` masked Stage 4 overfitting. |
| **P1-14** | **Duplicate Logging 8× Per Step** | [grpo_trainer.py](file:///mnt/d/programming/Surgical_VLM_training/qwen3-VL-2B-finetune/src/trainer/grpo_trainer.py#L718-L743) | Logs inside `compute_loss` per micro-slice (`8×` per optimizer step at identical `global_step`); logs raw `approx_kl` instead of `beta * approx_kl`. |

#### P2 — Performance Bottlenecks, Latent Bugs & Hygiene

- **Double video decoding** ([data_utils.py](file:///mnt/d/programming/Surgical_VLM_training/qwen3-VL-2B-finetune/src/dataset/data_utils.py#L160-L217)): `probe_total_frames` opens/closes every MP4 via `decord`, then `process_vision_info` decodes it again every epoch.
- **Uniform `NFRAMES` starves temporal tasks**: fixed `100 / 60 / 32 / 24` frames yields 0.14–0.5 FPS on long clips (vs. $\tau=1.5\text{s}$ boundary target) and train/eval mismatch (`32` vs `24`).
- **No vLLM, frequent `empty_cache()` stalls, FA2 disabled in Stage 4**: [grpo_trainer.py](file:///mnt/d/programming/Surgical_VLM_training/qwen3-VL-2B-finetune/src/trainer/grpo_trainer.py#L367-L425), [grpo_stage4_phase.sh](file:///mnt/d/programming/Surgical_VLM_training/qwen3-VL-2B-finetune/grpo_stage4_phase.sh#L104).
- **Unfixed bugs falsely marked FIXED in `ISSUES_REPORT.md`**: `lora_bias="lora_only"` crash ([train_utils.py](file:///mnt/d/programming/Surgical_VLM_training/qwen3-VL-2B-finetune/src/train/train_utils.py#L34-L36)), `use_dora` never passed to `LoraConfig` ([train_sft.py](file:///mnt/d/programming/Surgical_VLM_training/qwen3-VL-2B-finetune/src/train/train_sft.py#L165-L171)), `unfreeze_topk_layers` overwritten by `get_peft_model` ([train_sft.py](file:///mnt/d/programming/Surgical_VLM_training/qwen3-VL-2B-finetune/src/train/train_sft.py#L146-L160)), `top_k`/`min_p`/`repetition_penalty`/`max_prompt_length` parsed but ignored ([params.py](file:///mnt/d/programming/Surgical_VLM_training/qwen3-VL-2B-finetune/src/params.py#L124-L128)), and `truncate_sequence` commented out ([sft_dataset.py](file:///mnt/d/programming/Surgical_VLM_training/qwen3-VL-2B-finetune/src/dataset/sft_dataset.py#L271-L272)).
- **Non-reproducible Stage 4 & hardcoded paths**: missing `data/grpo_train_stage4_phase.json` & builder script; hardcoded `/workspace/...`, personal HF repos, and Telegram chat ID in [grpo_stage4_phase.sh](file:///mnt/d/programming/Surgical_VLM_training/qwen3-VL-2B-finetune/grpo_stage4_phase.sh#L142), [run_stage4_pipeline.sh](file:///mnt/d/programming/Surgical_VLM_training/qwen3-VL-2B-finetune/run_stage4_pipeline.sh#L10-L24), and `scripts/monitor_and_sync.py:30-86`; DeepSpeed monkey-patched off in `train_grpo.py:9-22`.

---

## 2. Dataset Audit (`dataset_sft` & `dataset_grpo`)

### 2.1 Inventory, Disk Footprint & Split Hygiene

Both corpora are **cataract surgery** datasets across the exact same **286 procedure folders** (`136 YouTube` + `150 Phase/PH_*`): `Train` (213: 108 YT, 105 PH), `Validation` (35: 13 YT, 22 PH), `Test` (38: 15 YT, 23 PH).

- **`dataset_sft`** (`/mnt/d/programming/archive/qwen3vl_2b_finetune/dataset_sft`): **8,182 files, 29.40 GB** (2,781 `.mp4`, 5,384 `.jsonl`, 21 unused complication `.mp4`s in `Candidate New Videos/` = 879.5 MB, plus anomaly CSVs: 251 anomalous clips & 44 YT full videos).
- **`dataset_grpo`** (`/mnt/d/programming/archive/qwen3vl_2b_finetune/dataset_grpo`): **9,270 files, 59.59 GB** (29.81 GB active across 3,960 `.mp4`s + 29.77 GB in 18 `.zip` archives under `dataset_zips/`). **Not hardlinked** to `dataset_sft` (`same_inode=False, nlink=1`) despite README claims.
- **Integrity**: **0 / 7,080** missing videos in SFT, **0 / 5,521** missing videos in GRPO, **0 procedure-folder overlap** across `Train`/`Validation`/`Test`. Zero Parquet files and zero pre-built `data/grpo_train_stage4_phase.json`.

### 2.2 Exact Sample Counts & Length Distributions

#### SFT Dataset (`7,080` records; `0` `"reasoning"` keys; rigid 1-template prompts)

| Split | Unique Videos | Total | YT Clip Desc | YT MCQ (`Step / Vis / Inst`) | PH Clip Desc | Full-Video Narration |
|---|---:|---:|---:|---:|---:|---:|
| **Train** | 2,174 | **5,597** | 1,143* | 3,421 (697 / 1,448 / 1,276) | 925 | 108 |
| **Validation** | 278 | **689** | 137 | 411 (81 / 174 / 156) | 128 | 13 |
| **Test** | 308 | **794** | 162 | 486 (114 / 194 / 178) | 131 | 15 |
| **Total** | **2,760** | **7,080** | **1,442** | **4,318** | **1,184** | **136** |

*\*1 duplicate line in `Train/Zj0hcokB5Lg/clip_01_sft.jsonl` + 1 malformed MCQ (`\n/B)`) misclassified.*
- **Response lengths (chars, ~tok = chars/4)**: `full_video_narration` p50 **2,783** (~696 tok, max 5,621 / ~1,405 tok); `ph_clip_description` p50 **398** (~100 tok, 100% `critic_accepted`); `yt_clip_description` p50 **208** (~52 tok); `yt_mcq` prose CoT p50 **223–269** (~56–67 tok, max 659). **Zero JSON training anywhere in SFT.**
- **SFT Stage 2 subset (`build_epoch_subset.py`)**: 549 clips (`275 YT + 274 PH`) + `108` full = **657 samples/epoch**.

#### GRPO Dataset (`5,521` records; `100% reward_type="deterministic"`)

| Split | Unique Videos | Total | YT MCQ (`step / vis / inst`) | `boundary_det` | `temp_loc` | `ts_to_phase` | `ctx_phase_rec` | Phase Subtotal |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Train** | 1,969 | **4,252** | **3,424** (1,142 / 1,141 / 1,141) | 210 | 214 | 203 | 201 | **828 (19.5%)** |
| **Validation** | 299 | **573** | **411** (137 / 137 / 137) | 41 | 32 | 50 | 39 | **162 (28.3%)** |
| **Test** | 372 | **696** | **486** (162 / 162 / 162) | 49 | 54 | 47 | 60 | **210 (30.2%)** |
| **Total** | **2,640** | **5,521** | **4,321 (78.3%)** | **300** | **300** | **300** | **300** | **1,200 (21.7%)** |

- **Prompt & `reference_reasoning` lengths**: YT MCQ prompts p50 530–640 chars (~135–160 tok), ref reasoning p50 167–193 chars. Phase prompts **1,339–1,385 chars** (~340 tok, embedding full `P01..P13` glossary + JSON example); ref reasoning 67–175 chars median (0 empty).

### 2.3 Video Technical Specifications & Codebase Mismatches

| Asset Pool | Count | Resolution | Native FPS | Duration (s) (min / p50 / p90 / max) | Native Frames | Size (MB) |
|---|---:|---|---|---|---:|---:|
| `SFT_YT_clip` (12 samp) | 1,440 | `1920×1080` (92%), `854×480` | **10.0** | 1 / 18 / 56 / 210 | 10–2,100 | med 4.3 |
| `SFT_YT_full` (**all 136**) | 136 | `1920×1080` (115), `854×480` (13), other (8) | **10.0** | **56.8 / 314.6 / 500.8 / 683.9** | **568–6,839** (p50 3,146) | med 102 |
| `SFT_PH_clip` (12 samp) | 1,184 | `640×480`, `853×480`, `654×480` | **5.0** | 3 / 20.2 / 64 / 530 | 15–2,650 | med 1.4 |
| `GRPO_PH_*` (**all 1,200**) | 1,200 | `640×480` (~73%), `853×480`, `654×480` | **1.33–3.75** (med ~2.0) | **11.1 / 25.6 / 32.5 / 41.2** | **EXACTLY 50** (1,200/1,200) | med 1.1 |

### 2.4 Five Critical Data Pathologies

> [!WARNING]
> **#1 — 96.88% Exact SFT ↔ GRPO YT MCQ Duplication**: **4,186 / 4,321 (96.88%)** of GRPO YouTube MCQs are character-for-character identical `(split, video, question+options, answer)` to SFT MCQs. Because YT MCQs are **80.5% (`3,424 / 4,252`)** of GRPO Train, the policy enters RL having already memorized ~80% of prompts ($\sigma=0$), while the remaining 19.5% (`828` phase prompts) hit the unseen-ontology cliff ($\sigma=0$).

1. **MCQ Option-Letter & Length Bias**: Overall GRPO YT MCQs (`4,321`): **A: 10.8%, B: 50.4%, C: 37.0%, D: 1.8%** (`B+C = 87.4%`; identical in SFT). On `step_identification`: **B = 79.5%**, **D = 0.07%** (1 / 1,441). **Longest option text** is correct in **2,427 / 4,293 (56.5%)** vs. 25% random chance.
2. **Temporal-Position Shortcuts**:
   - `boundary_detection` (300 clips, p50 25.6 s): ground-truth `timestamp` falls strictly in `4.2–14.1 s` (p50 **9.2 s**, `ts/dur ∈ [0.16, 0.50]`). Blind constant `{"timestamp": 9.2}` scores **`R_task = 0.432`**.
   - `temporal_localization` (300 clips, p50 25.5 s): **142 / 300 (47.3%)** end within ≤1.0 s of clip end (`p50 end/dur = 0.96`). Blind constant `{"start": 8.4, "end": 21.7}` scores **`avg tIoU = 0.576`** (vs. Stage 4 test tIoU `0.1998`).
3. **Frame-Budget Destruction**: All 1,200 GRPO phase clips are pre-subsampled to **exactly 50 frames**. Stage 4 `NFRAMES=32` drops 36% of frames; inference `24` drops >50%. Full videos (`p50=315 s, max=684 s`) under `NFRAMES=100/64` collapse to **0.13–0.32 FPS** despite 1–6 s narration segments.
4. **Phase Imbalance, Dead `P13` & Missing Val Classes**: Every phase prompt embeds `P01..P13` (~340 tok), yet **`P13: Idle` has 0 / 600 GT labels** (despite 102 `P13` clips in SFT PH metadata: 82 Tr / 8 Va / 12 Te). `P11: Anterior Chamber Flushing` has only **3 Tr / 0 Va / 2 Te** (`timestamp_to_phase`) and **2 Tr / 0 Va / 1 Te** (`contextual_phase_recognition`). Validation `contextual_phase_recognition` has **0 samples of `P01`, `P05`, or `P11`**. Meanwhile, 0 / 1,184 SFT PH descriptions mention any `P01..P13` code.
5. **File-Level Corruptions & Schema Drift**: **28 malformed MCQs** (`0)` instead of `C)/D)` or `/B)` instead of `B)`, e.g. `Test/M8c_NoP01_A/clip_01_grpo.jsonl:0`, `Train/0YJ24UtrPfo/clip_02_grpo.jsonl:0`), duplicate lines in `Train/Zj0hcokB5Lg/clip_01_{sft,grpo}.jsonl`, missing MCQs in `Train/kD28gc6oqV4/clip_05_sft.jsonl`, 11–14 repeated generic MCQ prompts across splits (different videos), and prompt vs. README vs. reward schema drift (`{"explanation", "answer": {...}}` vs flat JSON).

---

## 3. 2025–2026 SOTA Post-Training & Surgical Video-VLM Research

### 3.1 Policy Optimization Algorithms Beyond Vanilla GRPO

Vanilla GRPO ($A_i = (r_i - \mu_G)/(\sigma_G+\epsilon)$, $\frac{1}{|y_i|}$ avg, symmetric $\epsilon=0.2$, global KL) exhibits five pathologies: (1) zero-variance starvation, (2) $\sigma_G$-division difficulty bias, (3) $\frac{1}{|y_i|}$ length bloat on wrong outputs, (4) entropy collapse from symmetric clipping, and (5) token-level IS variance / vLLM↔trainer drift.

| Method | Citation | Key Mathematical Change vs. Vanilla GRPO | Fit for Qwen3-VL-2B |
|---|---|---|---|
| **DAPO** | Yu et al. (`arXiv:2503.14476`) | Clip-Higher ($\epsilon_{\text{low}}=0.2, \epsilon_{\text{high}}=0.28$), Dynamic Sampling ($0 < \|\text{correct}\| < G$), Token-Level PG ($\div \sum \|y_i\|$), Overlong Shaping + mask truncations, **$\beta=0$** | **Primary baseline**; highest verified gain/complexity ratio |
| **Dr. GRPO** | Liu et al. (`arXiv:2503.20783`) | Remove $\sigma_G$ division ($\hat{A}_i = r_i - \mu_G$) and use constant $\frac{1}{L_{\max}}$ | **Pair with DAPO** (`scale_rewards="none"` or `"batch"`); kills P0-5 bug |
| **SAPO** | Qwen Team (late 2025) | Smooth asymmetric sigmoid gate $g(r_t)=\sigma(\tau_{\pm}(r_t-1))\frac{4}{\tau_{\pm}}$, $\tau_+=1.0, \tau_-=1.05$ | **Top Qwen3-VL choice** (native in TRL `loss_type="sapo"` & `ms-swift`) |
| **GSPO** | Qwen Team (`arXiv:2507.18071`) | Sequence geometric-mean IS ratio $s_i(\theta)=(\pi_\theta(y_i\|x)/\pi_{\text{old}}(y_i\|x))^{1/\|y_i\|}$ | Strong stability upgrade for long CoTs / vLLM precision drift |
| **CISPO** | MiniMax-M1 (2025) | Clips IS weight inside `stop_grad`: $-\text{sg}(\text{clip}(r_t, 1-\epsilon_l, 1+\epsilon_h)) A_i \log \pi_\theta$ | Preserves gradients on rare pivotal reasoning tokens; pairs with replay |
| **Clip-Cov / KL-Cov** | Cui et al. (`arXiv:2505.22617`) | Detaches grad or adds targeted KL *only* on top high-$\text{Cov}(\log\pi, A)$ tokens | Best surgical fix if entropy collapses without global KL drag (`verl`) |
| **REINFORCE++ / RLOO** | Hu (`arXiv:2501.03262`) / Ahmadian (2024) | Batch-level standardization / leave-one-out $A_i = r_i - \frac{1}{G-1}\sum_{j\neq i} r_j$ | Clean fallbacks eliminating per-group $\sigma_G=0$ collapse |
| **GRPO-LEAD** | Zhang & Zuo (EMNLP 2025) | Length-dependent accuracy reward + explicit wrong penalty + difficulty reweighting | Curbs 2B verbosity while amplifying hard surgical clips |
| **VAPO** | ByteDance (`arXiv:2504.05118`) | Stabilized actor-critic PPO (decoupled/length-adaptive GAE) | 2× VRAM/critic overhead; usually unnecessary at 2B single-turn |

### 3.2 Six-Layer Zero-Variance Elimination Stack

1. **Pre-rollout difficulty caching (`GRESO`, NeurIPS 2025, `arXiv:2506.02177`; `SPEED-RL`, `arXiv:2506.09016`; EACL `arXiv:2504.03380`)**: Maintain per-prompt EMA pass rate $\hat{p}_q$; focus rollouts on the high-variance frontier **$p \in [0.2, 0.8]$**, defer `p=0` until checkpoint improves, and retain saturated `p=1` as a 5–10% anti-forgetting anchor (up to 2.4× rollout speedup).
2. **Continuous / ontology-aware deterministic rewards**: Replace sparse 0/1 outcomes with continuous `tIoU`, exponential boundary decay, and **procedural-DAG partial credit** for surgical phases (plus decomposed $\langle I, V, T \rangle$ F1 and CVS $k/3$ where applicable).
3. **Off-policy trajectory mixing (`LUFFY`, NeurIPS 2025, `arXiv:2504.14945`; `SSR`, `arXiv:2504.08837`)**: Rescue all-fail (`0/G`) prompts by injecting 1 verified teacher or cached historical trace using **policy shaping** $f(p) = \frac{p}{p+\gamma}$ ($\gamma=0.1$) to avoid raw SFT spike instability.
4. **Cross-prompt & historical EMA baselines (`PIPO`, James-Stein shrinkage, TRL `scale_rewards="batch"`)**: Blend local group mean with batch mean or per-prompt historical $\bar{r}_q$ so newly conquered all-pass groups still get bounded positive updates.
5. **Entropy-guided zero-variance extraction (`RL-ZVP`, ICLR 2026, `arXiv:2509.21880`)**: Weight zero-variance updates by token entropy when rollout compute is tight (up to +8.6 pts reported over vanilla GRPO).
6. **Adaptive $G$ + Visual/Sampling Diversity (`NoisyRollout`, NeurIPS 2025, `arXiv:2504.13055`)**: Start at $G=4$, expand to $G=8\text{–}16$ only on frontier prompts; sample at $T \in [1.0, 1.15]$ with mild annealed frame/smoke/blur perturbation on half the group to break ties and build surgical occlusion robustness.

### 3.3 SFT → RL Bridge, Capacity & Qwen3-VL-2B Specifics

- **Limit-of-RLVR** (Yue et al., NeurIPS 2025 Oral, `arXiv:2504.13837`): RLVR sharpens `pass@1` inside base `pass@k` support; at 2B scale, if `pass@16 ≈ 0` on fine-grained surgical semantics, **teacher distillation is mandatory to expand the ceiling**.
- **SFT Memorizes, RL Generalizes** (Chu et al., ICML 2025): Heavy multi-epoch SFT collapses token entropy and *worsens* RL zero-variance. Keep cold-start SFT lean (≤1 epoch, early-stopped by val loss + entropy).
- **LoRA Without Regret** (Thinking Machines Lab, 2025): In RL, low-rank **`all-linear` LoRA ($r=16\text{–}32$)** at ~10× FullFT LR matches FullFT (attention-only leaves a 5–15% gap). In SFT (injecting new surgical visual concepts), prefer **FullFT** or high-rank ($r=64\text{–}128$) `all-linear` LoRA with unfrozen merger/DeepStack.
- **Exact Qwen3-VL-2B Video Specs**:
  - `patch_size=16, spatial_merge_size=2` $\Rightarrow$ **`32×32` pixel alignment** (1024 px/token, **not** Qwen2.5-VL's `28×28`).
  - `temporal_patch_size=2`, **DeepStack** multi-depth ViT fusion (always train merger + DeepStack linears in SFT), and **Interleaved-MRoPE + native `<t.t seconds>` text timestamps** (always pass `video_metadata` to `Qwen3VLProcessor` to avoid silent `fps=24` fallback).
  - **Freezing policy**: **SFT** $\to$ unfreeze merger/DeepStack (+ ViT at $5\text{–}10\times$ lower LR if diverse frames exist, **merged** into base `bf16` before RL). **GRPO** $\to$ **freeze ViT** to prevent visual representation drift and keep vLLM fast.
  - **Overthinking control**: Keep `max_completion_length=512` (not math-scale 8k), apply DAPO soft overlong buffer ($L_{\text{cache}} \approx 0.2\text{–}0.25\,L_{\max}$) + difficulty-aware length shaping (`ALP` / `GRPO-LEAD`).
  - **Instruct vs. Thinking init**: `Qwen3-VL-2B-Instruct` avoids inherited overthinking loops for perception/MCQ + concise CoT; `Qwen3-VL-2B-Thinking` helps multi-step temporal/clinical reasoning.

### 3.4 Surgical Video-VLM & Anti-Shortcutting SOTA

- **Domain References**: **Surg-R1** (`arXiv:2603.12430`, 3-level hierarchy: *Perceptual Grounding $\to$ Relational Understanding $\to$ Clinical Reasoning*, high-entropy token focusing); **Surgery-R1** (`arXiv:2506.19469`, multimodal coherence reward); **SurgMind-R1** (anti-reasoning-collapse); **SurgCoT** (`arXiv:2604.20319`, CVPR 2026); **MedVLM-R1** (`arXiv:2502.19634`, MICCAI 2025, Qwen2-VL-2B GRPO OOD gains).
- **Video-RL Paradigms**: **Video-R1 (`T-GRPO`, `arXiv:2503.21776`)** contrasts ordered vs. shuffled frames (apply selectively to temporal queries to avoid 2× rollout cost everywhere); **Time-R1** (`arXiv:2503.13377` / `arXiv:2505.13508`, continuous `tIoU`); **VideoChat-R1 / R1.5** (`arXiv:2504.06958`, `arXiv:2509.21100`); **VideoRFT** (`arXiv:2505.12434`); **Video-RTS** (`arXiv:2507.06485`); **DeepVideo-R1** (`arXiv:2506.07464`).
- **Anti-Shortcutting (Crucial for 2B)**:
  - **PAPO (*Perception-Aware Policy Optimization*, 2025–2026)**: Zero external reward model. Evaluates rollout $o$ on intact video $V$ vs. ~60%-masked video $V_{\text{mask}}$ and maximizes Implicit Perception KL $D_{\text{KL}}(\pi_\theta(o\mid q,V) \parallel \pi_\theta(o\mid q,V_{\text{mask}}))$ with double entropy loss.
  - **Vision-SR1 `See-Think-Answer`**: `<observe> → <think> → <answer>`, optionally verifying `<observe>` suffices without video.
  - **Blind-Video Shortcut Filter**: Run SFT model with blank/black frames; rewrite or drop MCQs solved reliably above chance from text priors alone.
  - **Deterministic Verifiers > LLM-as-Judge**: Use 100% programmatic verifiers (canonicalized ontology, DAG adjacency, `tIoU`, entity consistency) for MCQs, phases, boundaries, and intervals; reserve LLM-as-judge strictly for open-ended prose/offline filtering.

### 3.5 Open-Source Engine Comparison

| Engine | Qwen3-VL + Video | Built-In SOTA Algos | Best Fit |
|---|---|---|---|
| **`ms-swift`** | Day-0 native (DeepStack, video templates, ViT/merger freezing) | GRPO, GSPO, DAPO, CISPO, SAPO, RLOO; vLLM/SGLang | **Lowest-friction production choice** (1–8 GPUs) |
| **TRL `GRPOTrainer`** (`1.12.0` already in `uv.lock`) | Strong VLM support + vLLM `colocate`/`server` | `dapo`, `dr_grpo`, `cispo`, `sapo`, GSPO, `scale_rewards`, `mask_truncated_completions` | **Best hackability** for custom surgical rewards, GRESO, LUFFY, PAPO |
| **EasyR1 / `verl`** | Native multimodal/Qwen3-VL + padding-free packing | DAPO, GSPO, RLOO, REINFORCE++, Clip-Cov/KL-Cov | Highest throughput on 4–8+ GPUs |
| **Unsloth** | Native Qwen3-VL + GRPO/GSPO | GRPO, GSPO (~60% less VRAM) | Single 16–24 GB consumer GPU prototyping |

---

## 4. Teacher VLM Guide: Should It Be Loaded During Training?

**Short answer: Usually NO.** For two of the three SOTA teacher methods, the teacher runs **completely offline** (one-time pre-generation or API call) and uses **zero VRAM during training**. Only **On-Policy Distillation (OPD)** requires loading the teacher live alongside Qwen3-VL-2B during training.

| Strategy | Loaded Live During Training? | Teacher Model Requirement | Extra Training VRAM | Key Advantage |
|---|---|---|---|---|
| **A. Offline Verification-Filtered CoT Distillation** (Cold-Start SFT) | **No** (1-time offline pre-gen) | Any strong VLM (API, `Qwen3-VL-32B/235B`, etc.) | **0 GB** | Raises 2B `pass@k` ceiling before RL; zero GPU contention; easy strict filtering (GT match + black-frame fail + ≤300 tok) |
| **B. Offline LUFFY Off-Policy Trajectory Injection** (inside GRPO) | **No** (uses pre-saved text traces!) | Any strong VLM (even from A!) | **0 GB** | Rescues all-fail (`0/G`) phase/temporal prompts during GRPO via $f(p)=\frac{p}{p+0.1}$ policy shaping — **no teacher logprobs needed** |
| **C. Online On-Policy Distillation (OPD)** | **Yes** (frozen, forward-only per rollout) | **Must share Qwen3-VL tokenizer** (e.g., `Qwen3-VL-8B` or `32B`) | **+16–20 GB** (8B bf16) or **+65 GB / 2nd GPU** (32B) | Dense per-token reverse-KL advantage ($-D_{\text{KL}}(\pi_{\text{student}} \| \pi_{\text{teacher}})$) on student's own rollouts; avoids SFT memorization; 10×+ denser signal than outcome-only RLVR |

> [!TIP]
> **Hardware-Based Recommendation**:
> - **Single 24–48 GB GPU (or API-only teacher)**: Use **A + B (100% offline)** — generate concise verified `<observe> → <think> → <answer>` traces once for cold-start SFT and reuse the verified traces as LUFFY off-policy rescues on all-fail GRPO groups.
> - **80 GB GPU or Multi-GPU (≥2×48/80 GB) with local `Qwen3-VL-8B`/`32B`**: Run **A (light cold-start) → C (OPD warm-start with frozen teacher on its own GPU or colocated bf16/FP8) → Phase 3 RLVR (SAPO/DAPO)**. Unload the teacher before the final RLVR pass to maximize rollout throughput.

---

## 5. Prioritized End-to-End Optimization Blueprint

### Phase 1 — Data Hygiene & Rebalancing (Highest ROI, Do First)
- [ ] **Uniformly shuffle MCQ options (`25%` A/B/C/D)** across Train/Val/Test; fix the 28 malformed `0)`/`/B)` MCQs, `Train/Zj0hcokB5Lg/clip_01` duplicates, and `Train/kD28gc6oqV4/clip_05` missing lines.
- [ ] **Run a blind-video (black-frame) shortcut audit** on all MCQs; rewrite or drop prompts solvable from text/length priors.
- [ ] **Break the 96.88% SFT ↔ GRPO MCQ duplication**: partition YouTube procedures/clips cleanly into SFT-only vs. RL-only pools, or construct fresh **single-slot hard-negative MCQs** (confusable instruments/adjacent phases) for GRPO.
- [ ] **Close the cold-start cliff**: convert a balanced slice of SFT's **925 labeled `PH_*` clips** (including the 82 Train `P13: Idle` clips!) into the exact RL schema (`<observe> → <think> → <answer>{JSON}</answer>`) covering `P01..P13`, boundaries, and intervals.
- [ ] **Destroy temporal-position shortcuts**: re-crop/randomize pre-inactive and post-target padding on `boundary_detection` and `temporal_localization` (remove `ts/dur ∈ [0.16, 0.50]` and 47.3% clip-end clustering).
- [ ] **Match frame budgets & rebalance Validation**: keep **`NFRAMES >= 50`** for all 50-frame GRPO phase clips across train & eval; populate missing Validation phases (`P01`, `P05`, `P11` in `contextual_phase_recognition`) and upsample rare `P11` (or mine additional clips from existing `PH_*` procedures). Deduplicate/archive unused 29.8 GB duplicate `.mp4`s or 29.8 GB `.zip`s only if disk space is needed.

### Phase 2 — Fix P0 Codebase Bugs & Modernize the Stack
- [ ] **Native `bf16` end-to-end**: drop 4-bit QLoRA (`BITS=16`/bf16) and fix [utils.py](file:///mnt/d/programming/Surgical_VLM_training/qwen3-VL-2B-finetune/src/utils.py#L42) so merges save `bf16` (never `fp16`), preserve `**kwargs`, and handle missing `non_lora_state_dict.bin`.
- [ ] **Migrate RLVR to `TRL GRPOTrainer` (`1.12.0` already installed) or `ms-swift` + vLLM** (colocate on 1 GPU, server on multi-GPU). *(Immediate patch if keeping custom trainer briefly: re-enable `use_cache=True` in `generate()`, remove redundant `old_outputs` pass, skip zero-std backwards, move logging out of `compute_loss`.)*
- [ ] **Harden deterministic rewards ([reward_funcs.py](file:///mnt/d/programming/Surgical_VLM_training/qwen3-VL-2B-finetune/src/train/reward_funcs.py))**:
  - Remove the 1-char substring hack (`line 258`).
  - Enforce non-empty grounded `<observe>`/`explanation` and entity/timestamp coherence with `<answer>`.
  - Reject reversed (`start > end`), negative, or OOB timestamps.
  - Upgrade binary phase accuracy to **cataract procedural-DAG partial credit** (e.g. `1.0` exact phase, `0.3` immediate adjacent transition phase, `0.0` otherwise).
  - Assign an explicit negative penalty (`-0.2`) for invalid JSON rather than letting valid-JSON wrong answers gain a relative advantage over broken-JSON wrong answers.
- [ ] **Fix video preprocessing & caching**: enforce `32×32` pixel multiples, retain `video_metadata` for native `<t.t seconds>` timestamps, remove double `decord` opens (cache metadata once), and use **task-adaptive dynamic FPS + `total_pixels`** (higher spatial res for fine instruments/incisions; denser temporal FPS for phase transitions & boundaries; higher frame count or sliding window for 5–11 min full videos).
- [ ] **Fix SFT Stage 2 / resume + wire live Validation**: add `_load_from_checkpoint` for merger weights if resuming; set `EVAL_STRATEGY=steps` on video-disjoint Validation logging per-task accuracy, `tIoU`, boundary MAE, JSON parse rate, policy entropy, and zero-variance rate.

### Phase 3 — SOTA Post-Training Recipe & Target Hyperparameters

| Knob | Cold-Start SFT | RLVR (SAPO / DAPO + Dr. GRPO) |
|---|---|---|
| **Precision** | Native `bf16` | Native `bf16` (+ vLLM bf16 rollouts) |
| **Trainable Modules** | FullFT (or `all-linear` LoRA `r=64`) + **unfrozen merger/DeepStack** (+ ViT at 5–10× lower LR), merged `bf16` | **Freeze ViT**; `all-linear` LoRA (`r=16–32`) + merger/DeepStack, or FullFT LLM |
| **LR / Schedule** | FullFT `1e-5–2e-5` (LoRA `1e-4`), cosine, 5% warmup | LoRA `5e-5–1e-4` (FullFT `5e-6–1e-5`), cosine, 5–10% warmup |
| **Epochs / Budget** | **≤1 epoch** (early-stop by val loss + entropy) | Dynamic difficulty-banded steps (`p ∈ [0.2, 0.8]`) |
| **Loss / Clipping** | Standard CE on `<observe>→<think>→<answer>` (≤300 tok CoT) | **SAPO** (`τ_pos=1.0, τ_neg=1.05`) **or DAPO+Dr.GRPO** (`ε_l=0.2, ε_h=0.28`, `scale_rewards="none"/"batch"`, token-level PG, `β=0.0` or targeted Clip-Cov) |
| **Generation** | — | `G=8` (adaptive 4→8/16), `T=1.0–1.15`, `top_p=0.95`, `max_comp=512`, `mask_truncated=True`, soft overlong `L_cache=100` |
| **Zero-Var & Grounding** | Verified teacher CoTs (black-frame filtered) | Continuous DAG/tIoU rewards + **GRESO** cache + **LUFFY/SSR** (`γ=0.1`) + **NoisyRollout** + **PAPO** masked-video KL + selective **T-GRPO** on temporal tasks |
| **Video Frames** | Dynamic FPS; `total_pixels` multiple of `32×32` | **`NFRAMES >= 50`** on 50-frame phase clips; match train & eval FPS/res |

### Key Open Decision Before Implementation

Provide your **target GPU hardware/VRAM** (e.g., 1×24 GB, 1×48 GB, 1×80 GB, or multi-GPU) and whether you have access to a larger teacher VLM (e.g., `Qwen3-VL-8B`/`32B` locally vs. API-only) to finalize:
1. `TRL GRPOTrainer` (maximum customizability for PAPO/GRESO/LUFFY) vs. `ms-swift` (fastest turnkey Qwen3-VL + SAPO/GSPO setup).
2. Offline teacher CoT + LUFFY (`0 GB` extra VRAM) vs. live Online OPD (`Qwen3-VL-8B/32B` frozen).
3. FullFT vs. `all-linear` LoRA for cold-start SFT and RLVR.
