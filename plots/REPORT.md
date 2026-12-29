# Kaggle 2× T4 RLVR v2.1 Experiment Comparison Report

**Generated:** `2026-12-29T15:39:56Z` via [`plots/compare_runs.py`](compare_runs.py)  
**Base Model:** `shahedm2001/qwen3-vl-2b-cataract-sft-v2` | **Hardware:** 2× Tesla T4 (4-bit NF4 `fp16` QLoRA, DDP, `G=4`, `NFRAMES=32`, `BETA=0.04`, `LR=2e-5`, `EPOCHS=2` / `552` steps)

## 1. Run Status, Health & Cache Sync Summary

| Run | Progress | Status | Latest Ckpt | Remote SHA | Last Updated (UTC) | NaNs | `gn > 1.0` | CJK (SSR) | Phases in SSR | Full Val (`n=589`) |
|---|---:|---|---|---|---:|---:|---:|---:|---:|---|
| **Full RLVR v2.1 (+LUFFY/SSR)** | `552 / 552` | Completed | `checkpoint-552` | `6441c644` | `2026-12-29T10:20:05Z` | 1 | 1 | `1/1068` | `13/13` | Done |
| **On-Policy RLVR (w/o LUFFY/SSR)** | `552 / 552` | Completed | `checkpoint-552` | `94804f61` | `2026-12-29T10:45:13Z` | 0 | 0 | `0/1041` | `12/13` | Done |
| **Vanilla GRPO** | `552 / 552` | Completed | `checkpoint-552` | `81dd098a` | `2026-12-29T02:30:36Z` | 0 | 0 | `0/1069` | `13/13` | Done |
| **Pre-Fix Full RLVR (Buggy)** | `135 / 552` | Stopped (Diagnostic) | `checkpoint-135` | `710efe85` | `2026-12-29T05:25:32Z` | 0 | 1 | `0/266` | `11/13` | Pending |

## 2. Mid-Training Evaluation Comparison (Stratified Val, `n=60`)

### 2.1 Latest Common Step Across All 3 Runs: **Step 552**

| Run | `eval_reward` | `exact_acc` | `mcq_acc` (`n=42`) | `phase_exact` (`n=11`) | `tiou_mean` (`n=3`) | `boundary_exp` (`n=4`) | `boundary_mae` | `json_valid` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Full RLVR v2.1 (+LUFFY/SSR)** | `0.7328` | `71.7%` | `85.7%` | `18.2%` | `0.8010` | `0.3668` | `1.70s` | `100.0%` |
| **On-Policy RLVR (w/o LUFFY/SSR)** | `0.7085` | `68.3%` | `88.1%` | `0.0%` | `0.7595` | `0.2948` | `3.20s` | `100.0%` |
| **Vanilla GRPO** | `0.6794` | `66.7%` | `76.2%` | `18.2%` | `0.8332` | `0.5659` | `1.10s` | `100.0%` |

### 2.2 Peak & Latest Mid-Training Eval Per Run

| Run | Latest Eval Step | Latest Reward | Peak Reward (Step) | Peak MCQ (Step) | Peak Phase (Step) | Peak tIoU (Step) | Best Bnd MAE (Step) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Full RLVR** | 552 | `0.7328` | `0.7503` (450) | `85.7%` (350) | `27.3%` (450) | `0.8118` (350) | `1.20s` (350) |
| **On-Policy (NoLUFFY)** | 552 | `0.7085` | `0.7201` (100) | `88.1%` (400) | `18.2%` (100) | `0.7694` (300) | `3.20s` (100) |
| **Vanilla GRPO** | 552 | `0.6794` | `0.7028` (200) | `85.7%` (100) | `18.2%` (200) | `0.8332` (500) | `1.10s` (400) |

![Mid-Training Eval Progression](figures/01_eval_progression.png)

## 3. Full Validation Comparison (`grpo_val.json`, `n=589`)

| Model | Frames | JSON | MCQ (`n=411`) | Step ID | Inst ID | Vis Obs | Phase Exact (`n=105`) | Phase DAG | Boundary Exp / MAE (`n=41`) | Temporal tIoU / @0.5 (`n=32`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **SFT v2 (Base)** | 50 | `100.0%` | `75.4%` | `59.9%` | `82.5%` | `83.9%` | `17.1%` | `0.2429` | `0.1871` / `3.90s` | `0.3771` / `37.5%` |
| **Vanilla GRPO** | 32 | `100.0%` | `80.3%` | `71.5%` | `83.9%` | `85.4%` | `12.4%` | `0.1638` | `0.3347` / `2.18s` | `0.6828` / `78.1%` |
| **On-Policy RLVR (w/o LUFFY/SSR)** | 32 | `100.0%` | `81.0%` | `73.0%` | `82.5%` | `87.6%` | `14.3%` | `0.1771` | `0.2382` / `3.22s` | `0.6296` / `68.8%` |
| **Full RLVR v2.1 (+LUFFY/SSR)** | 32 | `100.0%` | `81.0%` | `73.7%` | `81.8%` | `87.6%` | `15.2%` | `0.1981` | `0.2634` / `2.94s` | `0.6571` / `81.2%` |
| *Duration-Blind Heuristic* | 0 | — | — | — | — | — | — | — | `0.5231` / `1.16s` | `0.6563` / `68.8%` |

![Full Val Comparison](figures/06_full_val_comparison.png)

## 4. Training Stability & RLVR Mechanism Activity (Epoch 1 vs. Epoch 2)

| Run | Epoch | Steps | `approx_kl` | `entropy_proxy` | `grad_norm` | `json_valid` | `zero_std_frac` | `luffy_frac` | `ssr_frac` | `greso_skip` | `t_grpo_bonus` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Full RLVR** | Ep 1 | 1–276 | `0.0535` | `0.529` | `0.148` | `99.9%` | `16.3%` | `40.5%` | `0.0%` | `0.0%` | `0.0312` |
| **Full RLVR** | Ep 2 | 277–552 | `0.1360` | `0.473` | `0.158` | `100.0%` | `11.2%` | `33.6%` | `4.2%` | `9.1%` | `0.0374` |
| **On-Policy (NoLUFFY)** | Ep 1 | 1–276 | `0.0090` | `0.618` | `0.111` | `99.7%` | `49.1%` | `0.0%` | `0.0%` | `0.0%` | `0.0179` |
| **On-Policy (NoLUFFY)** | Ep 2 | 277–552 | `0.0103` | `0.590` | `0.087` | `99.9%` | `49.8%` | `0.0%` | `0.0%` | `8.7%` | `0.0222` |
| **Vanilla GRPO** | Ep 1 | 1–276 | `0.0196` | `0.613` | `0.255` | `99.8%` | `50.8%` | `0.0%` | `0.0%` | `—` | `0.0000` |
| **Vanilla GRPO** | Ep 2 | 277–552 | `0.0271` | `0.576` | `0.236` | `99.9%` | `52.8%` | `0.0%` | `0.0%` | `—` | `0.0000` |

![Training Stability](figures/02_training_stability.png)

![RLVR Mechanisms](figures/03_rlvr_mechanisms.png)

![Training Rewards](figures/04_training_rewards.png)

## 5. Per-Phase Coverage & Recall (`P01..P13`)

![Per-Phase Analysis](figures/07_per_phase_analysis.png)

## 6. LUFFY Gradient Bug-Fix Ablation (Steps 1–135)

Comparing the stopped pre-fix run (`BETA=0.015`, coupled LUFFY denominator, `1.0×` neg adv) against the fixed Full RLVR run (`BETA=0.04`, stop-grad denominator, `0.25×` neg adv on rescued groups):

| Window | Metric | Pre-Fix (Buggy) | Fixed Full RLVR |
|---|---|---:|---:|
| Steps 1–45 | `grpo_loss` | `0.0793` | `-0.0395` |
| Steps 1–45 | `approx_kl` | `0.0068` | `0.0074` |
| Steps 1–45 | `entropy_proxy` | `0.7520` | `0.6501` |
| Steps 1–45 | `json_valid_frac` | `99.6%` | `99.9%` |
| Steps 1–45 | `grad_norm` | `0.1316` | `0.1317` |
| Steps 91–135 | `grpo_loss` | `0.0052` | `-0.0541` |
| Steps 91–135 | `approx_kl` | `0.7019` | `0.0742` |
| Steps 91–135 | `entropy_proxy` | `2.3071` | `0.5122` |
| Steps 91–135 | `json_valid_frac` | `79.9%` | `99.9%` |
| Steps 91–135 | `grad_norm` | `0.4007` | `0.1580` |

![LUFFY Bug-Fix Ablation](figures/05_bugfix_ablation.png)

## 7. Key Findings (Auto-Generated)

- **Step 552 Common-Eval Ranking (`n=60`):** **Full RLVR** (`0.7328`) > **On-Policy (NoLUFFY)** (`0.7085`) > **Vanilla GRPO** (`0.6794`).
- **Zero-Variance Elimination (LUFFY + SSR):** Average `zero_std_group_fraction` dropped from `49.5%` (On-Policy `NoLuffy`) to `13.7%` (Full RLVR).
- **Epoch-2 SSR & GRESO Activation:** In Epoch 2, Full RLVR ran SSR self-replay on `4.2%` of steps and verified `13/13` surgical phases in its SSR cache.
- **Completed Full Val (`n=589`) — Vanilla GRPO vs. SFT v2:** MCQ `75.43% → 80.29%`, Temporal tIoU `0.3771 → 0.6828`, Boundary MAE `3.90s → 2.18s`, Phase Exact `17.14% → 12.38%`.

---
*Refresh anytime with `.venv/bin/python plots/compare_runs.py` (skips HF downloads automatically when cached SHA matches remote).*
